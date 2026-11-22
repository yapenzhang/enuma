"""The line list behind the opacity grids, line by line, and the offline line tables.

An opacity grid (``<opacity_dir>/<species>.hdf5``) is summed over the lines of its
species, so a single line cannot be rescaled or reshaped inside it. The fit adds every
line correction beside the grid instead (:mod:`enuma.model.lines`), from the line's own
cross-section. This module computes that cross-section exactly as the grid holds it.
For every line strong enough to matter it tabulates, once, what a fit needs to compute
it again (:func:`build_line_table`, the ``enuma build-lines`` command): the line's
parameters and its strength at every node of the grid, the one thing that needs the
whole line list (the merges below). A fit never reads the line list.

The grids were computed with pyROX from the ATM line list in HITRAN numbering
(``hitran_numbering_atm_*.par``), and the conventions of that run are fixed here:

* one isotopologue at a time, those the line list numbers with a single digit (0 to 9,
  as in ``molparam.csv``) and that have a partition sum file, the line strengths as
  listed (scaled by the terrestrial abundance), and the isotopologues summed;
* strengths scaled from 296 K with the partition sums ``q<global id>.txt``, linearly
  interpolated;
* Lorentz half-width ``(296/T)^n_air (P/atm) [γ_air (1 − x) + γ_self x] + A/4π``, with
  ``x`` the species' mixing ratio at that pressure in the mid-latitude reference
  atmosphere (``day.atm``); Doppler width ``√(2kT/m) ν₀/c`` with the isotopologue's
  mass; line centre shifted by ``δ_air P/atm``;
* lines of one isotopologue closer than a fifth of a grid step are merged: the weakest
  ones, up to a quarter of their summed strength, are added to the strongest;
* every line is cut off 25 cm⁻¹ from its centre and its strength raised by the lost
  fraction of a Lorentzian, ``1 / [(2/π) arctan(25 cm⁻¹ / γ_L)]``;
* Voigt profiles from the Faddeeva function, sampled at the grid points; the stored
  ``log10`` cross-sections are rounded to three decimals per isotopologue.

:func:`check_species` recomputes a stretch of a grid from the line list with these
conventions and compares it with the grid.
"""

import csv
import hashlib
import logging
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.special import erfcx, wofz

from enuma._paths import data_root
from enuma.constants import AMU, G_EARTH, K_B, MMW_DRY_AIR
from enuma.model.profile import read_atm

__all__ = [
    "T_REF",
    "ATM",
    "C_CGS",
    "WING_CUTOFF",
    "DEFAULT_PRIORS",
    "CORE_CLASSES",
    "LINE_TABLE_VERSION",
    "Isotopologue",
    "Lines",
    "NodeLines",
    "read_molparam",
    "read_lines",
    "read_partition",
    "reference_mixing",
    "collisional_width",
    "doppler_width",
    "wing_normalisation",
    "lines_at_node",
    "cross_section",
    "grid_axes",
    "check_species",
    "reference_column",
    "peak_optical_depth",
    "build_line_table",
    "line_table_path",
]

logger = logging.getLogger("enuma.model.linelist")

# ---------- Conventions of the pyROX run that made the opacity grids ----------
T_REF = 296.0                   # K, reference temperature of the listed strengths
ATM = 101325.0                  # Pa
C_CGS = 2.99792458e10           # cm/s
C2 = 1.4387768775039338         # cm K, the second radiation constant hc/k
WING_CUTOFF = 25.0              # cm^-1 from the line centre
_LOCAL_CUTOFF = 0.25            # fraction of a bin's strength merged into its strongest line
_LOCAL_SUBSAMPLING = 5          # bins per grid step
# pyROX's 1e-45, applied in its own units (s^-1 m^2): in cm^-1/(molecule cm^-2).
_GLOBAL_CUTOFF = 1e-47 / (C_CGS * 1e-4)
_LOG10_DECIMALS = 3
_RECORD = 161                   # bytes per line of the .par: 160 characters and the newline

# ---------- The line tables ----------
LINE_TABLE_VERSION = 2
#: Half-widths of a line's core window, in grid samples: a line takes the smallest
#: that holds ``_CORE_WIDTHS`` Lorentz half-widths at ``_CORE_NODE``.
CORE_CLASSES = (32, 64, 128, 256, 512, 1024)
_CORE_WIDTHS = 4.0
_CORE_NODE = (1.0e5, 260.0)     # (Pa, K): the widest lines of a real atmosphere
# The node at which a line merged into a stronger neighbour is left out of the table.
_MERGE_NODE = (74989.42093324558, 275.0)
#: Default prior σ of the corrections of a line: (ln strength, ln collisional width,
#: line shift in km/s). The ATM list carries no uncertainties, so these are per species.
DEFAULT_PRIORS = {
    "h2o": (0.10, 0.10, 0.1), "ch4": (0.10, 0.10, 0.1),
    "n2o": (0.05, 0.05, 0.1), "o3": (0.05, 0.05, 0.1),
    "co2": (0.03, 0.05, 0.1), "co": (0.03, 0.05, 0.1), "o2": (0.03, 0.05, 0.1),
}
_FALLBACK_PRIOR = (0.10, 0.10, 0.1)


# ---------------------------------------------------------------------------
# Reading the line list
# ---------------------------------------------------------------------------

class Isotopologue(NamedTuple):
    species: str        # lower-case molecule name, as the opacity grid's file
    molecule: int       # HITRAN molecule number
    local_id: int       # isotopologue number within the molecule, as the line list writes it
    global_id: int      # HITRAN global isotopologue number: its partition sums are q<global_id>.txt
    mass: float         # molar mass (g/mol)


class Lines(NamedTuple):
    """The transitions of one isotopologue, by increasing wavenumber."""
    row: np.ndarray         # row of the .par file
    nu: np.ndarray          # cm^-1, vacuum
    sw: np.ndarray          # cm^-1/(molecule cm^-2) at 296 K
    a: np.ndarray           # Einstein A (s^-1)
    gamma_air: np.ndarray   # cm^-1/atm at 296 K
    gamma_self: np.ndarray  # cm^-1/atm at 296 K
    elower: np.ndarray      # cm^-1
    n_air: np.ndarray       # temperature exponent of the collisional width
    delta_air: np.ndarray   # cm^-1/atm
    quanta: np.ndarray      # the 60 characters of quantum labels (bytes)

    def take(self, index) -> "Lines":
        return Lines(*(field[index] for field in self))


def read_molparam(path) -> Dict[str, Tuple[Isotopologue, ...]]:
    """The isotopologues of every molecule in a HITRAN ``molparam.csv``, by lower-case
    molecule name, in the file's order."""
    out: Dict[str, List[Isotopologue]] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            species = row["Molecule_Name"].lower()
            out.setdefault(species, []).append(Isotopologue(
                species, int(row["Molecule_Number"]), int(row["Local_ID"]),
                int(row["Global_ID"]), float(row["Molar_Mass_g_mol"])))
    return {species: tuple(isos) for species, isos in out.items()}


def _floats(records: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Columns ``start:stop`` of fixed-width records as floats; a blank field is NaN."""
    field = np.ascontiguousarray(records[:, start:stop])
    blank = np.all(field == 32, axis=1)
    out = np.full(field.shape[0], np.nan)
    out[~blank] = field[~blank].view(f"S{stop - start}")[:, 0].astype(np.float64)
    return out


def read_lines(par_path, molecule: int,
               nu_range: Optional[Tuple[float, float]] = None) -> Dict[int, Lines]:
    """The transitions of HITRAN molecule number ``molecule`` in a 160-column ``.par``
    file, by isotopologue digit (0–9; those written with a letter are not in the opacity
    grids), each sorted by wavenumber. ``nu_range`` keeps the lines within it (cm⁻¹)."""
    records = np.memmap(par_path, dtype=np.uint8, mode="r")
    if records.size % _RECORD:
        raise ValueError(f"{par_path} is not made of {_RECORD - 1}-character lines.")
    records = records.reshape(-1, _RECORD)
    tens, ones = np.asarray(records[:, 0], np.int16), np.asarray(records[:, 1], np.int16)
    number = np.where(tens == 32, 0, tens - 48) * 10 + (ones - 48)
    rows = np.flatnonzero(number == molecule)
    chosen = np.asarray(records[rows])
    nu = _floats(chosen, 3, 15)
    if nu_range is not None:
        keep = (nu >= nu_range[0]) & (nu <= nu_range[1])
        rows, chosen, nu = rows[keep], chosen[keep], nu[keep]
    iso = chosen[:, 2].astype(np.int16) - 48          # '0'..'9' -> 0..9
    fields = Lines(
        row=rows, nu=nu, sw=_floats(chosen, 15, 25), a=_floats(chosen, 25, 35),
        gamma_air=_floats(chosen, 35, 40), gamma_self=_floats(chosen, 40, 45),
        elower=_floats(chosen, 45, 55), n_air=_floats(chosen, 55, 59),
        delta_air=_floats(chosen, 59, 67),
        quanta=np.ascontiguousarray(chosen[:, 67:127]).view("S60")[:, 0])
    out = {}
    for local_id in range(10):
        index = np.flatnonzero(iso == local_id)
        if index.size:
            # A stable sort: lines at the same wavenumber keep the file's order.
            out[local_id] = fields.take(index[np.argsort(nu[index], kind="stable")])
    return out


def read_partition(path) -> Tuple[np.ndarray, np.ndarray]:
    """``(T, Q)`` of a HITRAN partition sum file ``q<global id>.txt``."""
    table = np.loadtxt(path)
    return table[:, 0], table[:, 1]


def reference_mixing(species: str) -> Tuple[np.ndarray, np.ndarray]:
    """``(log10 P [Pa], log10 VMR)`` of ``species`` in the mid-latitude reference
    atmosphere (``day.atm``), by increasing pressure: the mixing ratio that sets the
    self-broadened part of the collisional widths in the opacity grids."""
    atm = read_atm(str(data_root() / "day.atm"))
    name = "".join(part.lstrip("0123456789") for part in species.split("_")).lower()
    if name not in atm:
        raise ValueError(f"Species '{species}' is not in day.atm.")
    return np.log10(atm["pre"][::-1] * 1e2), np.log10(atm[name][::-1]) - 6.0


# ---------------------------------------------------------------------------
# A line as the opacity grid holds it
# ---------------------------------------------------------------------------

def collisional_width(lines: Lines, pressure: float, temperature: float,
                      mixing: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Collisional (air- and self-broadened) half-width of every line (cm⁻¹) at
    ``pressure`` (Pa) and ``temperature`` (K)."""
    x = 10.0 ** np.interp(np.log10(pressure), *mixing)
    return ((T_REF / temperature) ** lines.n_air * (pressure / ATM)
            * (lines.gamma_air * (1.0 - x) + lines.gamma_self * x))


def doppler_width(nu: np.ndarray, temperature: float, mass: float) -> np.ndarray:
    """Doppler 1/e half-width (cm⁻¹) of lines at ``nu`` (cm⁻¹) for a molar ``mass``."""
    return np.sqrt(2.0 * K_B * temperature / (mass * AMU)) / C_CGS * nu


def wing_normalisation(gamma_l: np.ndarray) -> np.ndarray:
    """The factor that restores to a line the strength its wings lose beyond
    ``WING_CUTOFF``, those of a Lorentzian of half-width ``gamma_l``."""
    return 1.0 / ((2.0 / np.pi) * np.arctan(WING_CUTOFF / gamma_l))


def _line_strength(lines: Lines, nu: np.ndarray, temperature: float,
                   partition: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Strength of every line at ``temperature``, from the listed one at 296 K."""
    t, q = partition
    ratio = np.interp(T_REF, t, q) / np.interp(temperature, t, q)
    boltzmann = np.exp(C2 * lines.elower * (1.0 / T_REF - 1.0 / temperature))
    stimulated = ((1.0 - np.exp(-C2 * nu / temperature))
                  / (1.0 - np.exp(-C2 * nu / T_REF)))
    return lines.sw * ratio * boltzmann * stimulated


def _local_cutoff(strength: np.ndarray, nu: np.ndarray, nu_grid: np.ndarray) -> np.ndarray:
    """pyROX's local cutoff, in place: the lines whose centres ``nu`` share a bin, a
    fifth of a grid step, are sorted by strength; the weakest, as long as they sum to
    less than a quarter of the bin's strength, are removed and their sum added to the
    strongest line.

    The bins are runs of the lines as they are ordered, between the first lines of
    successive bins, as pyROX forms them (so a line that the pressure shift moved past
    a neighbour may sit in two runs)."""
    j = np.clip(np.searchsorted(nu_grid, nu, side="right") - 1, 0, nu_grid.size - 2)
    frac = (nu - nu_grid[j]) / (nu_grid[j + 1] - nu_grid[j])
    bins = _LOCAL_SUBSAMPLING * j + np.ceil(_LOCAL_SUBSAMPLING * frac).astype(np.int64)
    _, first = np.unique(bins, return_index=True)
    first = np.append(first, bins.size)
    for k in np.flatnonzero(np.diff(first) >= 2):
        s = strength[first[k]:first[k + 1]]
        order = np.argsort(s)
        s_sorted = s[order]
        cumulative = np.cumsum(s_sorted)
        i = np.searchsorted(cumulative, cumulative[-1] * _LOCAL_CUTOFF)
        if i == 0:
            continue
        s[order[-1]] += cumulative[i - 1]
        s[s < s_sorted[i]] = 0.0
    return strength


class NodeLines(NamedTuple):
    """The lines of one isotopologue at one (P, T) node of the opacity grid."""
    nu: np.ndarray          # pressure-shifted centre (cm^-1)
    strength: np.ndarray    # after the cutoffs (0: dropped, or merged into a neighbour),
                            # before the wing normalisation
    gamma_l: np.ndarray     # Lorentz half-width (cm^-1)
    gamma_g: np.ndarray     # Doppler 1/e half-width (cm^-1)


def lines_at_node(lines: Lines, mass: float, partition: Tuple[np.ndarray, np.ndarray],
                  mixing: Tuple[np.ndarray, np.ndarray], pressure: float,
                  temperature: float, nu_grid: np.ndarray) -> NodeLines:
    """The lines of one isotopologue as the opacity grid holds them at the node
    (``pressure`` Pa, ``temperature`` K), on the grid's wavenumbers ``nu_grid``
    (increasing, cm⁻¹)."""
    gamma_l = (collisional_width(lines, pressure, temperature, mixing)
               + lines.a / (4.0 * np.pi * C_CGS))
    gamma_g = doppler_width(lines.nu, temperature, mass)
    nu = lines.nu + lines.delta_air * (pressure / ATM)
    inside = (nu > nu_grid[0]) & (nu < nu_grid[-1])
    kept = _line_strength(lines, nu, temperature, partition)[inside]
    kept = _local_cutoff(kept, nu[inside], nu_grid)
    kept[~(kept > _GLOBAL_CUTOFF)] = 0.0
    strength = np.zeros(nu.shape)
    strength[inside] = kept
    return NodeLines(nu, strength, gamma_l, gamma_g)


def cross_section(nu_grid: np.ndarray, lo: int, hi: int, node: NodeLines) -> np.ndarray:
    """Cross-section (cm² per molecule) of the lines ``node`` on ``nu_grid[lo:hi]``:
    every line a Voigt profile cut off ``WING_CUTOFF`` from its centre, as pyROX sums
    them."""
    out = np.zeros(hi - lo)
    present = np.flatnonzero(node.strength > 0.0)
    nu = node.nu[present]
    start = np.maximum(np.searchsorted(nu_grid, nu - WING_CUTOFF) - 1, lo)
    stop = np.minimum(np.searchsorted(nu_grid, nu + WING_CUTOFF), hi)
    scale = (node.strength[present] * wing_normalisation(node.gamma_l[present])
             / (node.gamma_g[present] * np.sqrt(np.pi)))
    for i in np.flatnonzero(start < stop):
        p = present[i]
        z = (nu_grid[start[i]:stop[i]] - nu[i]) / node.gamma_g[p] + 1j * (
            node.gamma_l[p] / node.gamma_g[p])
        out[start[i] - lo:stop[i] - lo] += scale[i] * wofz(z).real
    return out


def grid_axes(opacity_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(wavelength [m], pressure [Pa], temperature [K])`` axes of an opacity grid, as
    stored."""
    with h5py.File(opacity_path, "r") as f:
        return f["wave"][:], f["P"][:], f["T"][:]


def _isotopologues(species: str, input_dir: Path) -> Tuple[Isotopologue, ...]:
    """The isotopologues of ``species`` in the opacity grid: those of ``molparam.csv``
    numbered with a single digit that have a partition sum file."""
    molparam = read_molparam(input_dir / "molparam.csv")
    if species not in molparam:
        raise ValueError(f"'{species}' is not in {input_dir / 'molparam.csv'}.")
    return tuple(iso for iso in molparam[species]
                 if 0 <= iso.local_id <= 9 and (input_dir / f"q{iso.global_id}.txt").exists())


def _par_file(input_dir: Path, par_file: Optional[str]) -> Path:
    if par_file is not None:
        return Path(par_file) if Path(par_file).is_absolute() else input_dir / par_file
    found = sorted(input_dir.glob("hitran_numbering_atm_*.par"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected one hitran_numbering_atm_*.par in {input_dir}, found {len(found)}; "
            "name it with par_file.")
    return found[0]


# ---------------------------------------------------------------------------
# The grid recomputed from the line list
# ---------------------------------------------------------------------------

def check_species(species: str, input_dir, windows_nm: Sequence[Tuple[float, float]], *,
                  opacity_dir=None, par_file: Optional[str] = None,
                  nodes: Optional[Sequence[Tuple[int, int]]] = None) -> List[dict]:
    """Recompute the opacity grid of ``species`` from the line list over the
    ``windows_nm`` and compare it with the grid.

    The comparison is in ``log10`` of the cross-section, which the grid stores rounded to
    three decimals per isotopologue: the recomputed values are rounded the same way, so
    the two agree exactly, but for a rounding step (0.001) where a value falls on a
    rounding boundary. ``nodes`` are ``(pressure index, temperature index)`` pairs; by
    default every node.

    Returns one dict per window: ``max_abs`` (the largest difference in ``log10``),
    ``frac_exact`` (the fraction of values within 1e-6) and ``frac_step`` (within one
    rounding step), over the values the grid holds as finite.
    """
    input_dir = Path(input_dir)
    opacity_path = Path(opacity_dir) / f"{species}.hdf5" if opacity_dir else (
        data_root() / "opacities" / f"{species}.hdf5")
    wave, p_nodes, t_nodes = grid_axes(opacity_path)
    nu_grid = (1e-2 / wave)[::-1]
    isos = _isotopologues(species, input_dir)
    mixing = reference_mixing(species)
    par = _par_file(input_dir, par_file)
    if nodes is None:
        nodes = [(i, k) for i in range(p_nodes.size) for k in range(t_nodes.size)]
    results = []
    for w_lo, w_hi in windows_nm:
        k_lo, k_hi = np.searchsorted(wave, [w_lo * 1e-9, w_hi * 1e-9])
        lo, hi = wave.size - k_hi, wave.size - k_lo           # on the wavenumber grid
        margin = WING_CUTOFF + 1.0
        lines = read_lines(par, isos[0].molecule,
                           (nu_grid[lo] - margin, nu_grid[hi - 1] + margin))
        with h5py.File(opacity_path, "r") as f:
            stored = f["log10(xsec)"][k_lo:k_hi][::-1]         # (n, P, T), by wavenumber
        worst, exact, step, count = 0.0, 0, 0, 0
        for i, k in nodes:
            total = np.zeros(hi - lo)
            for iso in isos:
                if iso.local_id not in lines:
                    continue
                node = lines_at_node(lines[iso.local_id], iso.mass,
                                     read_partition(input_dir / f"q{iso.global_id}.txt"),
                                     mixing, p_nodes[i], t_nodes[k], nu_grid)
                sigma = cross_section(nu_grid, lo, hi, node) * 1e-4      # m^2
                with np.errstate(divide="ignore"):
                    total += 10.0 ** np.around(np.log10(sigma), _LOG10_DECIMALS)
            with np.errstate(divide="ignore"):
                diff = np.log10(total) - stored[:, i, k]
            finite = np.isfinite(stored[:, i, k]) & np.isfinite(diff)
            worst = max(worst, float(np.max(np.abs(diff[finite]), initial=0.0)))
            exact += int(np.sum(np.abs(diff[finite]) < 1e-6))
            step += int(np.sum(np.abs(diff[finite]) < 1.5 * 10.0 ** -_LOG10_DECIMALS))
            count += int(finite.sum())
        results.append(dict(window_nm=(float(w_lo), float(w_hi)), nodes=len(nodes),
                            values=count, max_abs=worst,
                            frac_exact=exact / max(count, 1), frac_step=step / max(count, 1)))
        logger.info("%s %.1f-%.1f nm: largest log10 difference %.2e; %.4f%% of %d values "
                    "exact, %.4f%% within a rounding step.", species, w_lo, w_hi, worst,
                    100.0 * exact / max(count, 1), count, 100.0 * step / max(count, 1))
    return results


# ---------------------------------------------------------------------------
# Which lines: the peak optical depth through a reference column
# ---------------------------------------------------------------------------

def reference_column(species: str, z_ref_km: float = 2.0
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pressure [Pa], temperature [K], column [molecules/cm²])`` of ``species`` in
    the layers of the mid-latitude reference atmosphere (``day.atm``) above
    ``z_ref_km``, looking at the zenith."""
    atm = read_atm(str(data_root() / "day.atm"))
    name = "".join(part.lstrip("0123456789") for part in species.split("_")).lower()
    if name not in atm:
        raise ValueError(f"Species '{species}' is not in day.atm.")
    keep = atm["hgt"] >= z_ref_km - 1e-9
    p, t, vmr = atm["pre"][keep] * 1e2, atm["tem"][keep], atm[name][keep] * 1e-6
    # dyne/cm^2 over the weight of a molecule of air: molecules of air per cm^2.
    air = (p[:-1] - p[1:]) * 10.0 / (MMW_DRY_AIR * G_EARTH)
    return np.sqrt(p[:-1] * p[1:]), 0.5 * (t[:-1] + t[1:]), np.sqrt(vmr[:-1] * vmr[1:]) * air


def peak_optical_depth(lines: Lines, mass: float, partition, mixing, column,
                       resolution: Optional[float] = 1e5) -> np.ndarray:
    """Optical depth of every line at its centre through the layers ``column``
    (:func:`reference_column`), each layer taken at its own line centre, as a
    spectrograph of resolving power ``resolution`` sees it: the optical depth convolved
    with a Gaussian of FWHM ``ν/resolution``. The Doppler cores of the upper layers,
    far narrower than that, then count for what they absorb. ``None`` gives the
    unconvolved peak."""
    tau = np.zeros(lines.nu.size)
    natural = lines.a / (4.0 * np.pi * C_CGS)
    # 1/e half-width of the instrument profile, added in quadrature to the Doppler one.
    instrument = 0.0 if resolution is None else lines.nu / (resolution * 2.0 * np.sqrt(np.log(2.0)))
    for pressure, temperature, n_col in zip(*column):
        gamma_l = collisional_width(lines, pressure, temperature, mixing) + natural
        gamma_g = np.hypot(doppler_width(lines.nu, temperature, mass), instrument)
        strength = _line_strength(lines, lines.nu, temperature, partition)
        tau += n_col * strength / (gamma_g * np.sqrt(np.pi)) * erfcx(gamma_l / gamma_g)
    return tau


# ---------------------------------------------------------------------------
# The line table
# ---------------------------------------------------------------------------

def line_table_path(species: str, line_dir=None) -> Path:
    """The line table of ``species``: ``<line_dir>/<species>.hdf5``, by default in
    ``lines/`` of the data directory."""
    return (Path(line_dir) if line_dir else data_root() / "lines") / f"{species}.hdf5"


def _sha256(path, limit: int = 1 << 26) -> str:
    """SHA-256 of the first and last ``limit`` bytes of a file and of its size: enough
    to tell two line lists or grids apart without reading gigabytes."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as fh:
        digest.update(fh.read(limit))
        if size > 2 * limit:
            fh.seek(size - limit)
            digest.update(fh.read(limit))
    return digest.hexdigest()


def build_line_table(species: str, input_dir, *, opacity_dir=None, line_dir=None,
                     par_file: Optional[str] = None, tau_min: float = 0.05,
                     wave_range_nm: Optional[Tuple[float, float]] = None,
                     z_ref_km: float = 2.0, resolution: float = 1e5) -> Path:
    """Tabulate the lines of ``species`` that matter and write its line table.

    A line is kept when its peak optical depth through the reference column
    (:func:`reference_column`, above ``z_ref_km`` at the zenith), seen at a resolving
    power ``resolution`` (:func:`peak_optical_depth`), reaches ``tau_min``, unless the
    opacity grid merged it into a stronger neighbour. For each one the table holds its
    parameters, its peak optical depth, the half-width of its core window, its prior σ
    and its strength at every (P, T) node of the opacity grid, after the grid's merges.
    A fit computes the line from these as the grid holds it
    (:func:`enuma.model.lines.node_cross_sections`), and in every layer when it
    computes the line exactly.

    Args:
        species: lower-case molecule name; its opacity grid must exist.
        input_dir: directory of the line list: the ``.par`` file, ``molparam.csv`` and
            the partition sums ``q<global id>.txt``.
        opacity_dir, line_dir: where the opacity grids are and where the table goes;
            by default ``opacities/`` and ``lines/`` of the data directory.
        par_file: name of the ``.par`` file in ``input_dir`` when it holds several.
        tau_min: smallest peak optical depth of the lines kept.
        wave_range_nm: only the lines within it, e.g. to build one band quickly.
        z_ref_km: bottom of the reference column.
        resolution: resolving power at which the peak optical depth is taken.

    Returns:
        The path of the table.

    Raises:
        LookupError: no line of ``species`` is strong enough.
    """
    t_start = time.perf_counter()
    input_dir = Path(input_dir)
    opacity_path = (Path(opacity_dir) if opacity_dir else data_root() / "opacities") / f"{species}.hdf5"
    wave, p_nodes, t_nodes = grid_axes(opacity_path)
    nu_grid = (1e-2 / wave)[::-1]
    step = float(np.median(np.diff(np.log(wave))))        # the grid is uniform in ln λ
    isos = _isotopologues(species, input_dir)
    mixing = reference_mixing(species)
    column = reference_column(species, z_ref_km)
    par = _par_file(input_dir, par_file)
    nu_range = None
    if wave_range_nm is not None:
        # The margin keeps every line that can merge with, or reach, a line in range.
        nu_range = (1e7 / wave_range_nm[1] - 1.0, 1e7 / wave_range_nm[0] + 1.0)
    lines = read_lines(par, isos[0].molecule, nu_range)
    isos = tuple(iso for iso in isos if iso.local_id in lines)
    partitions = {iso.local_id: read_partition(input_dir / f"q{iso.global_id}.txt")
                  for iso in isos}

    # Which lines: strong enough, not merged away, and their core inside the grid.
    chosen = {}                                     # local id -> indices into its Lines
    pieces = []
    for iso in isos:
        ls = lines[iso.local_id]
        tau = peak_optical_depth(ls, iso.mass, partitions[iso.local_id], mixing, column,
                                 resolution)
        merged = lines_at_node(ls, iso.mass, partitions[iso.local_id], mixing,
                               *_MERGE_NODE, nu_grid).strength <= 0.0
        gamma_ref = (collisional_width(ls, *_CORE_NODE, mixing)
                     + ls.a / (4.0 * np.pi * C_CGS))
        # Samples to hold the core, the largest pressure shift, and a margin.
        need = np.ceil((_CORE_WIDTHS * gamma_ref + np.abs(ls.delta_air)) / (ls.nu * step)) + 2
        half = np.asarray(CORE_CLASSES)[np.minimum(np.searchsorted(CORE_CLASSES, need),
                                                   len(CORE_CLASSES) - 1)]
        center = np.searchsorted(wave, 1e-2 / ls.nu)          # first sample at or beyond the centre
        keep = (tau >= tau_min) & ~merged & (center - half >= 0) & (center + half < wave.size)
        if wave_range_nm is not None:
            keep &= (1e7 / ls.nu >= wave_range_nm[0]) & (1e7 / ls.nu <= wave_range_nm[1])
        index = np.flatnonzero(keep)
        chosen[iso.local_id] = index
        pieces.append(dict(iso=np.full(index.size, iso.local_id), global_id=np.full(index.size, iso.global_id),
                           mass=np.full(index.size, iso.mass), tau=tau[index], half=half[index],
                           center=center[index], gamma_ref=gamma_ref[index], lines=ls.take(index)))
    n = sum(p["iso"].size for p in pieces)
    if n == 0:
        raise LookupError(f"no line of {species} reaches a peak optical depth of {tau_min}")
    merge = lambda key: np.concatenate([p[key] for p in pieces])
    listed = Lines(*(np.concatenate([getattr(p["lines"], f) for p in pieces]) for f in Lines._fields))
    order = np.argsort(-listed.nu, kind="stable")               # by increasing wavelength
    listed = listed.take(order)
    iso_of, global_of, mass_of = merge("iso")[order], merge("global_id")[order], merge("mass")[order]
    tau_of, half_of, center_of = merge("tau")[order], merge("half")[order], merge("center")[order]
    gamma_ref_of = merge("gamma_ref")[order]
    # Where each isotopologue's chosen lines went in the sorted table.
    place = np.empty(n, np.int64)
    place[order] = np.arange(n)
    offsets = np.cumsum([0] + [p["iso"].size for p in pieces])
    slot = {iso.local_id: place[offsets[a]:offsets[a + 1]] for a, iso in enumerate(isos)}

    # The strength of every line at every node, as the grid holds it: after the merges,
    # which only the whole line list can make. Everything else of a line at a node follows
    # from its parameters (enuma.model.lines.node_cross_sections).
    strength = np.zeros((n, p_nodes.size, t_nodes.size))
    for i, pressure in enumerate(p_nodes):
        for k, temperature in enumerate(t_nodes):
            for iso in isos:
                index = chosen[iso.local_id]
                if not index.size:
                    continue
                node = lines_at_node(lines[iso.local_id], iso.mass, partitions[iso.local_id],
                                     mixing, pressure, temperature, nu_grid)
                strength[slot[iso.local_id], i, k] = node.strength[index]
        logger.info("%s: %d lines at %d of %d pressures.", species, n, i + 1, p_nodes.size)

    priors = DEFAULT_PRIORS.get(species, _FALLBACK_PRIOR)
    out = line_table_path(species, line_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.attrs.update(version=LINE_TABLE_VERSION, species=species, tau_min=float(tau_min),
                       z_ref_km=float(z_ref_km), tau_resolution=float(resolution),
                       wing_cutoff=WING_CUTOFF,
                       core_widths=_CORE_WIDTHS, grid_step=step, grid_size=int(wave.size),
                       par_file=par.name, par_sha256=_sha256(par),
                       opacity_sha256=_sha256(opacity_path),
                       wave_range_nm=np.asarray(wave_range_nm if wave_range_nm else (np.nan, np.nan)))
        f["P"], f["T"] = p_nodes, t_nodes
        f["reference/log10_pressure"], f["reference/log10_vmr"] = mixing
        g = f.create_group("lines")
        g["wave_nm"] = 1e7 / listed.nu
        for name in ("nu", "sw", "a", "gamma_air", "gamma_self", "elower", "n_air", "delta_air",
                     "row", "quanta"):
            g[name] = getattr(listed, name)
        g["iso"], g["global_id"], g["mass"] = iso_of.astype(np.int8), global_of.astype(np.int16), mass_of
        g["tau_peak"], g["gamma_ref"] = tau_of.astype(np.float32), gamma_ref_of
        g["half"], g["center"] = half_of.astype(np.int32), center_of.astype(np.int64)
        g["strength"] = strength
        for name, value in zip(("prior_strength", "prior_width", "prior_shift"), priors):
            g[name] = np.full(n, value, np.float32)
    logger.info("%s: %d lines (peak optical depth >= %g) in %s, %.1f MB, %.1f s.", species, n,
                tau_min, out, out.stat().st_size / 1e6, time.perf_counter() - t_start)
    return out
