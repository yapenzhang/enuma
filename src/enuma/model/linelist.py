"""Offline build of the line tables ``data/lines/<species>.hdf5`` from the HITRAN-format
``.par`` line list behind the opacity grids, and a check of the grids against that list.
A fit never imports this module: it reads the tables with :mod:`enuma.model.lines`."""

import csv
import hashlib
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
from scipy.special import erfcx, wofz

from enuma._paths import data_root
from enuma.constants import ATM, C2, C_CGS
from enuma.model.atmosphere import dry_air_column, molecule_name, read_atm
from enuma.model.lines import (
    T_REF,
    WING_CUTOFF,
    doppler_width,
    line_table_path,
    lorentz_width,
    mixing_ratio,
    wing_normalisation,
)
from enuma.model.opacity import opacity_path

__all__ = [
    "DEFAULT_PRIORS",
    "Lines",
    "read_lines",
    "build_line_table",
    "check_opacity_grid",
]

logger = logging.getLogger(__name__)

# Conventions of the pyROX run that made the opacity grids.
_LOCAL_CUTOFF = 0.25            # fraction of a bin's strength merged into its strongest line
_LOCAL_SUBSAMPLING = 5          # bins per grid step
# pyROX's 1e-45, applied in its own units (s^-1 m^2): in cm^-1/(molecule cm^-2).
_GLOBAL_CUTOFF = 1e-47 / (C_CGS * 1e-4)
_LOG10_DECIMALS = 3             # decimals of the grids' log10 cross sections
_RECORD = 161                   # bytes per line of the .par: 160 characters and the newline

# The line tables. A line's core window takes the smallest of the half-widths
# _CORE_CLASSES (grid samples) that holds _CORE_WIDTHS Lorentz half-widths at _CORE_NODE.
_CORE_CLASSES = (32, 64, 128, 256, 512, 1024)
_CORE_WIDTHS = 4.0
_CORE_NODE = (1.0e5, 260.0)     # (Pa, K): the widest lines of a real atmosphere
# The node at which a line merged into a stronger neighbour is left out of the table.
_MERGE_NODE = (74989.42093324558, 275.0)
#: Default prior σ of the corrections of a line: (ln strength, ln collisional width,
#: line shift in km/s), per species as the ATM list carries no uncertainties; other species
#: take (0.10, 0.10, 0.1). :func:`build_line_table` writes them into the line tables; the
#: ``line_*`` fields of :class:`~enuma.priors.Priors` replace them in a fit.
DEFAULT_PRIORS = {
    "h2o": (0.10, 0.10, 0.1), "ch4": (0.10, 0.10, 0.1), "co2": (0.10, 0.10, 0.1),
    "n2o": (0.05, 0.05, 0.1), "o3": (0.05, 0.05, 0.1),
    "co": (0.05, 0.05, 0.1), "o2": (0.05, 0.05, 0.1),
}

# Units. The grid files hold wavelengths in m and cross sections in m²; day.atm holds
# pressures in hPa and mixing ratios in ppmv.
_NM_PER_CM = 1e7                # λ (nm) = 1e7 / ν (cm^-1)
_M_PER_CM = 1e-2                # λ (m) = 1e-2 / ν (cm^-1)
_M_PER_NM = 1e-9
_M2_PER_CM2 = 1e-4
_PA_PER_HPA = 1e2
_BA_PER_PA = 10.0               # 1 Pa = 10 Ba (dyn/cm²)
_VMR_PER_PPMV = 1e-6
_LOG10_PPMV_PER_VMR = 6.0       # log10 of the 1e6 ppmv in a unit VMR


# ---------------------------------------------------------------------------
# The reference atmosphere
# ---------------------------------------------------------------------------

def _reference_atmosphere(species: str, *, z_ref_km: float = 2.0):
    """``(mixing, column)`` of ``species`` in the mid-latitude reference atmosphere
    (``day.atm``).

    ``mixing`` is ``(log10 P [Pa], log10 VMR)``, by increasing pressure: the mixing ratio
    that sets the self-broadened part of the collisional widths in the opacity grids.
    ``column`` is ``(pressure [Pa], temperature [K], column [molecules/cm²])`` in the
    layers above ``z_ref_km``, looking at the zenith: what a line's peak optical depth is
    taken through.
    """
    atm = read_atm(str(data_root() / "day.atm"))
    name = molecule_name(species)
    if name not in atm:
        raise ValueError(f"Species '{species}' is not in day.atm.")
    mixing = (np.log10(atm["pre"][::-1] * _PA_PER_HPA),
              np.log10(atm[name][::-1]) - _LOG10_PPMV_PER_VMR)
    keep = atm["hgt"] >= z_ref_km - 1e-9                            # the level at z_ref_km too
    p, t = atm["pre"][keep] * _PA_PER_HPA, atm["tem"][keep]
    vmr = atm[name][keep] * _VMR_PER_PPMV
    air = dry_air_column(p * _BA_PER_PA)                           # molecules of air per cm²
    return mixing, (np.sqrt(p[:-1] * p[1:]), 0.5 * (t[:-1] + t[1:]),
                    np.sqrt(vmr[:-1] * vmr[1:]) * air)


# ---------------------------------------------------------------------------
# Reading the line list
# ---------------------------------------------------------------------------

class _Isotopologue(NamedTuple):
    """An isotopologue of ``molparam.csv``."""
    species: str        # lower-case molecule name, as the opacity grid's file
    molecule: int       # HITRAN molecule number
    local_id: int       # isotopologue number within the molecule, as the line list writes it
    global_id: int      # HITRAN global isotopologue number, of the partition sums q<id>.txt
    mass: float         # molar mass (g/mol)


class Lines(NamedTuple):
    """The transitions of one isotopologue, by increasing wavenumber."""

    #: Row of the ``.par`` file.
    row: np.ndarray
    #: Wavenumber (cm⁻¹, vacuum).
    nu: np.ndarray
    #: Strength at 296 K (cm⁻¹/(molecule cm⁻²)).
    sw: np.ndarray
    #: Einstein A coefficient (s⁻¹).
    a: np.ndarray
    #: Air-broadened half-width at 296 K (cm⁻¹/atm).
    gamma_air: np.ndarray
    #: Self-broadened half-width at 296 K (cm⁻¹/atm).
    gamma_self: np.ndarray
    #: Lower-state energy (cm⁻¹).
    elower: np.ndarray
    #: Temperature exponent of the collisional width.
    n_air: np.ndarray
    #: Pressure shift (cm⁻¹/atm).
    delta_air: np.ndarray

    def take(self, index) -> "Lines":
        """The lines ``index``."""
        return Lines(*(field[index] for field in self))

    @property
    def gamma_nat(self) -> np.ndarray:
        """Natural half-width ``A/4πc`` (cm⁻¹)."""
        return self.a / (4.0 * np.pi * C_CGS)


def read_lines(par_path: str | Path, molecule: int, *,
               nu_range: tuple[float, float] | None = None) -> dict[int, Lines]:
    """The transitions of HITRAN molecule number ``molecule`` in a 160-column ``.par`` file,
    within ``nu_range`` (cm⁻¹) if given.

    Returns:
        The lines of each isotopologue digit (0–9; those written with a letter are not in
        the opacity grids), each sorted by wavenumber.
    """
    def floats(records, start, stop):
        """Columns ``start:stop`` of the records as floats; a blank field is NaN."""
        field = np.ascontiguousarray(records[:, start:stop])
        blank = np.all(field == ord(" "), axis=1)
        out = np.full(field.shape[0], np.nan)
        out[~blank] = field[~blank].view(f"S{stop - start}")[:, 0].astype(np.float64)
        return out

    records = np.memmap(par_path, dtype=np.uint8, mode="r")
    if records.size % _RECORD:
        raise ValueError(f"{par_path} is not made of {_RECORD - 1}-character lines.")
    records = records.reshape(-1, _RECORD)
    tens, ones = np.asarray(records[:, 0], np.int16), np.asarray(records[:, 1], np.int16)
    number = np.where(tens == ord(" "), 0, tens - ord("0")) * 10 + (ones - ord("0"))
    rows = np.flatnonzero(number == molecule)
    chosen = np.asarray(records[rows])
    nu = floats(chosen, 3, 15)
    if nu_range is not None:
        keep = (nu >= nu_range[0]) & (nu <= nu_range[1])
        rows, chosen, nu = rows[keep], chosen[keep], nu[keep]
    iso = chosen[:, 2].astype(np.int16) - ord("0")
    fields = Lines(
        row=rows, nu=nu, sw=floats(chosen, 15, 25), a=floats(chosen, 25, 35),
        gamma_air=floats(chosen, 35, 40), gamma_self=floats(chosen, 40, 45),
        elower=floats(chosen, 45, 55), n_air=floats(chosen, 55, 59),
        delta_air=floats(chosen, 59, 67))
    out = {}
    for local_id in range(10):
        index = np.flatnonzero(iso == local_id)
        if index.size:
            # A stable sort: lines at the same wavenumber keep the file's order.
            out[local_id] = fields.take(index[np.argsort(nu[index], kind="stable")])
    return out


def _line_list(species: str, input_dir: Path, par_file: str | None):
    """``(par, isotopologues)``: the ``.par`` file of the line list in ``input_dir`` (its one
    ``hitran_numbering_atm_*.par``, or ``par_file``), and the isotopologues of ``species``
    in the opacity grid, each with its partition sums ``(T, Q)``: those of
    ``molparam.csv``, in its order, numbered with a single digit and with a partition sum
    file ``q<global id>.txt``."""
    if par_file is not None:
        par = Path(par_file) if Path(par_file).is_absolute() else input_dir / par_file
    else:
        found = sorted(input_dir.glob("hitran_numbering_atm_*.par"))
        if len(found) != 1:
            raise FileNotFoundError(
                f"Expected one hitran_numbering_atm_*.par in {input_dir}, found {len(found)}; "
                "name it with par_file.")
        par = found[0]
    isotopologues = []
    with open(input_dir / "molparam.csv", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            iso = _Isotopologue(row["Molecule_Name"].lower(), int(row["Molecule_Number"]),
                                int(row["Local_ID"]), int(row["Global_ID"]),
                                float(row["Molar_Mass_g_mol"]))
            q = input_dir / f"q{iso.global_id}.txt"
            if iso.species == species and 0 <= iso.local_id <= 9 and q.exists():
                table = np.loadtxt(q)
                isotopologues.append((iso, (table[:, 0], table[:, 1])))
    if not isotopologues:
        raise ValueError(f"No isotopologue of '{species}' with partition sums in {input_dir}.")
    return par, tuple(isotopologues)


# ---------------------------------------------------------------------------
# A line as the opacity grid holds it
# ---------------------------------------------------------------------------

class _NodeLines(NamedTuple):
    """The lines of one isotopologue at one (P, T) node of the opacity grid."""
    nu: np.ndarray          # pressure-shifted centre (cm^-1)
    strength: np.ndarray    # after the cutoffs (0: dropped, or merged into a neighbour),
                            # before the wing normalisation
    gamma_l: np.ndarray     # Lorentz half-width (cm^-1)
    gamma_g: np.ndarray     # Doppler 1/e half-width (cm^-1)


def _line_strength(lines: Lines, nu: np.ndarray, temperature: float,
                   partition: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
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


def _lines_at_node(lines: Lines, mass: float, partition: tuple[np.ndarray, np.ndarray],
                   mixing: tuple[np.ndarray, np.ndarray], pressure: float,
                   temperature: float, nu_grid: np.ndarray) -> _NodeLines:
    """The lines of one isotopologue as the opacity grid holds them at the node
    (``pressure`` Pa, ``temperature`` K), on the grid's wavenumbers ``nu_grid``
    (increasing, cm⁻¹)."""
    gamma_l = lorentz_width(lines, pressure / ATM, temperature, mixing_ratio(mixing, pressure))
    gamma_g = doppler_width(lines.nu, temperature, mass)
    nu = lines.nu + lines.delta_air * (pressure / ATM)
    inside = (nu > nu_grid[0]) & (nu < nu_grid[-1])
    kept = _line_strength(lines, nu, temperature, partition)[inside]
    kept = _local_cutoff(kept, nu[inside], nu_grid)
    kept[~(kept > _GLOBAL_CUTOFF)] = 0.0
    strength = np.zeros(nu.shape)
    strength[inside] = kept
    return _NodeLines(nu, strength, gamma_l, gamma_g)


def _cross_section(nu_grid: np.ndarray, lo: int, hi: int, node: _NodeLines) -> np.ndarray:
    """Cross section (cm² per molecule) of the lines ``node`` on ``nu_grid[lo:hi]``: every
    line a Voigt profile cut off ``WING_CUTOFF`` from its centre, as pyROX sums them."""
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


# ---------------------------------------------------------------------------
# The grid recomputed from the line list
# ---------------------------------------------------------------------------

def check_opacity_grid(species: str, input_dir: str | Path,
                       windows_nm: Sequence[tuple[float, float]], *,
                       opacity_dir: str | None = None, par_file: str | None = None,
                       nodes: Sequence[tuple[int, int]] | None = None) -> list[dict]:
    """Recompute the opacity grid of ``species`` from the line list over the
    ``windows_nm`` and compare it with the grid.

    The comparison is in ``log10`` of the cross section, which the grid stores rounded to
    three decimals per isotopologue: the recomputed values are rounded the same way, so the
    two agree exactly but for a rounding step (0.001) where a value falls on a rounding
    boundary.

    Args:
        species: lower-case molecule name.
        input_dir: directory of the line list (see :func:`build_line_table`).
        windows_nm: ``(start, end)`` of each wavelength window (nm).
        opacity_dir: where the opacity grids are; by default ``opacities/`` of the data
            directory.
        par_file: name of the ``.par`` file in ``input_dir`` when it holds several.
        nodes: ``(pressure index, temperature index)`` pairs; by default every node.

    Returns:
        One dict per window, over the values the grid holds as finite: ``values``, their
        number; ``max_abs``, the largest difference in ``log10``; ``frac_exact``, the
        fraction within 1e-6; ``frac_step``, the fraction within one rounding step.
    """
    input_dir = Path(input_dir)
    grid_path = opacity_path(species, opacity_dir=opacity_dir)
    with h5py.File(grid_path, "r") as f:
        wave, p_nodes, t_nodes = f["wave"][:], f["P"][:], f["T"][:]       # m, Pa, K
    nu_grid = (_M_PER_CM / wave)[::-1]
    par, isos = _line_list(species, input_dir, par_file)
    mixing, _ = _reference_atmosphere(species)
    if nodes is None:
        nodes = [(i, k) for i in range(p_nodes.size) for k in range(t_nodes.size)]
    results = []
    for w_lo, w_hi in windows_nm:
        k_lo, k_hi = np.searchsorted(wave, [w_lo * _M_PER_NM, w_hi * _M_PER_NM])
        lo, hi = wave.size - k_hi, wave.size - k_lo           # on the wavenumber grid
        margin = WING_CUTOFF + 1.0
        lines = read_lines(par, isos[0][0].molecule,
                           nu_range=(nu_grid[lo] - margin, nu_grid[hi - 1] + margin))
        with h5py.File(grid_path, "r") as f:
            stored = f["log10(xsec)"][k_lo:k_hi][::-1]         # (n, P, T), by wavenumber
        worst, n_exact, n_step, n_values = 0.0, 0, 0, 0
        for i, k in nodes:
            total = np.zeros(hi - lo)
            for iso, partition in isos:
                if iso.local_id not in lines:
                    continue
                node = _lines_at_node(lines[iso.local_id], iso.mass, partition, mixing,
                                      p_nodes[i], t_nodes[k], nu_grid)
                sigma = _cross_section(nu_grid, lo, hi, node) * _M2_PER_CM2
                with np.errstate(divide="ignore"):
                    total += 10.0 ** np.around(np.log10(sigma), _LOG10_DECIMALS)
            with np.errstate(divide="ignore"):
                diff = np.log10(total) - stored[:, i, k]
            finite = np.isfinite(stored[:, i, k]) & np.isfinite(diff)
            worst = max(worst, float(np.max(np.abs(diff[finite]), initial=0.0)))
            n_exact += int(np.sum(np.abs(diff[finite]) < 1e-6))
            n_step += int(np.sum(np.abs(diff[finite]) < 1.5 * 10.0 ** -_LOG10_DECIMALS))
            n_values += int(finite.sum())
        frac_exact, frac_step = n_exact / max(n_values, 1), n_step / max(n_values, 1)
        results.append(dict(window_nm=(float(w_lo), float(w_hi)), nodes=len(nodes),
                            values=n_values, max_abs=worst,
                            frac_exact=frac_exact, frac_step=frac_step))
        logger.info("%s %.1f-%.1f nm: largest log10 difference %.2e; %.4f%% of %d values "
                    "exact, %.4f%% within a rounding step.", species, w_lo, w_hi, worst,
                    100.0 * frac_exact, n_values, 100.0 * frac_step)
    return results


# ---------------------------------------------------------------------------
# Which lines: the peak optical depth through a reference column
# ---------------------------------------------------------------------------

def _peak_optical_depth(lines: Lines, mass: float, partition, mixing, column, *,
                        resolution: float) -> np.ndarray:
    """Optical depth of every line at its centre through the layers ``column`` of the
    reference atmosphere, each layer taken at its own line centre, as a spectrograph of
    resolving power ``resolution`` sees it: the optical depth convolved with a Gaussian of
    FWHM ``ν/resolution``. The Doppler cores of the upper layers, far narrower than that,
    then count for what they absorb."""
    tau = np.zeros(lines.nu.size)
    # 1/e half-width of the instrument profile, added in quadrature to the Doppler one.
    instrument = lines.nu / (resolution * 2.0 * np.sqrt(np.log(2.0)))
    for pressure, temperature, n_col in zip(*column):
        gamma_l = lorentz_width(lines, pressure / ATM, temperature, mixing_ratio(mixing, pressure))
        gamma_g = np.hypot(doppler_width(lines.nu, temperature, mass), instrument)
        strength = _line_strength(lines, lines.nu, temperature, partition)
        tau += n_col * strength / (gamma_g * np.sqrt(np.pi)) * erfcx(gamma_l / gamma_g)
    return tau


# ---------------------------------------------------------------------------
# The line table
# ---------------------------------------------------------------------------

def _sha256(path, *, limit: int = 1 << 26) -> str:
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


def build_line_table(species: str, input_dir: str | Path, *, opacity_dir: str | None = None,
                     line_dir: str | None = None, par_file: str | None = None,
                     tau_min: float = 0.05, wave_range_nm: tuple[float, float] | None = None,
                     z_ref_km: float = 2.0, resolution: float = 1e5) -> Path:
    """Tabulate the lines of ``species`` that matter and write its line table.

    A line is kept when its peak optical depth through the reference column (above
    ``z_ref_km`` at the zenith), seen at a resolving power ``resolution``, reaches
    ``tau_min``, unless the opacity grid merged it into a stronger neighbour. For each one
    the table holds its parameters, its peak optical depth, the half-width of its core
    window, its prior σ and its strength at every (P, T) node of the opacity grid, after
    the grid's merges. A fit computes the line from these as the grid holds it, and in
    every layer when it computes the line exactly
    (:func:`~enuma.model.lines.load_line_tables`).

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
    grid_path = opacity_path(species, opacity_dir=opacity_dir)
    with h5py.File(grid_path, "r") as f:
        wave, p_nodes, t_nodes = f["wave"][:], f["P"][:], f["T"][:]       # m, Pa, K
    nu_grid = (_M_PER_CM / wave)[::-1]
    step = float(np.median(np.diff(np.log(wave))))        # the grid is uniform in ln λ
    par, isos = _line_list(species, input_dir, par_file)
    mixing, column = _reference_atmosphere(species, z_ref_km=z_ref_km)
    nu_range = None
    if wave_range_nm is not None:
        # The margin keeps every line that can merge with, or reach, a line in range.
        nu_range = (_NM_PER_CM / wave_range_nm[1] - 1.0, _NM_PER_CM / wave_range_nm[0] + 1.0)
    lines = read_lines(par, isos[0][0].molecule, nu_range=nu_range)
    x_core = mixing_ratio(mixing, _CORE_NODE[0])

    # Which lines: strong enough, not merged away, and their core inside the grid; and
    # their strength at every node, as the grid holds it: after the merges, which only the
    # whole line list can make. Everything else of a line at a node follows from its
    # parameters (load_line_tables).
    pieces = []
    for iso, partition in isos:
        if iso.local_id not in lines:
            continue
        iso_lines = lines[iso.local_id]
        tau = _peak_optical_depth(iso_lines, iso.mass, partition, mixing, column,
                                  resolution=resolution)
        merged = _lines_at_node(iso_lines, iso.mass, partition, mixing, *_MERGE_NODE,
                                nu_grid).strength <= 0.0
        gamma_ref = lorentz_width(iso_lines, _CORE_NODE[0] / ATM, _CORE_NODE[1], x_core)
        # Samples to hold the core, the largest pressure shift, and a margin.
        need = np.ceil((_CORE_WIDTHS * gamma_ref + np.abs(iso_lines.delta_air))
                       / (iso_lines.nu * step)) + 2
        half = np.asarray(_CORE_CLASSES)[np.minimum(np.searchsorted(_CORE_CLASSES, need),
                                                    len(_CORE_CLASSES) - 1)]
        # The first sample at or beyond the line centre.
        center = np.searchsorted(wave, _M_PER_CM / iso_lines.nu)
        keep = (tau >= tau_min) & ~merged & (center - half >= 0) & (center + half < wave.size)
        if wave_range_nm is not None:
            line_wave = _NM_PER_CM / iso_lines.nu
            keep &= (line_wave >= wave_range_nm[0]) & (line_wave <= wave_range_nm[1])
        index = np.flatnonzero(keep)
        if not index.size:
            continue
        strength = np.stack([_lines_at_node(iso_lines, iso.mass, partition, mixing, p, t,
                                            nu_grid).strength[index]
                             for p in p_nodes for t in t_nodes], axis=1)
        pieces.append(dict(iso_lines.take(index)._asdict(),
                           iso=np.full(index.size, iso.local_id),
                           global_id=np.full(index.size, iso.global_id),
                           mass=np.full(index.size, iso.mass), tau_peak=tau[index],
                           gamma_ref=gamma_ref[index], half=half[index], center=center[index],
                           strength=strength.reshape(index.size, p_nodes.size, t_nodes.size)))
        logger.info("%s: %d lines of isotopologue %d at %d nodes.", species, index.size,
                    iso.local_id, p_nodes.size * t_nodes.size)
    if not pieces:
        raise LookupError(f"no line of {species} reaches a peak optical depth of {tau_min}")
    # One table, by increasing wavelength.
    order = np.argsort(-np.concatenate([p["nu"] for p in pieces]), kind="stable")
    table = {key: np.concatenate([p[key] for p in pieces])[order] for key in pieces[0]}
    n = order.size

    priors = DEFAULT_PRIORS.get(species, (0.10, 0.10, 0.1))
    out = line_table_path(species, line_dir=line_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.attrs.update(species=species, tau_min=float(tau_min),
                       z_ref_km=float(z_ref_km), tau_resolution=float(resolution),
                       wing_cutoff=WING_CUTOFF,
                       core_widths=_CORE_WIDTHS, grid_step=step, grid_size=int(wave.size),
                       par_file=par.name, par_sha256=_sha256(par),
                       opacity_sha256=_sha256(grid_path),
                       wave_range_nm=np.asarray(wave_range_nm if wave_range_nm
                                                else (np.nan, np.nan)))
        f["P"], f["T"] = p_nodes, t_nodes
        f["reference/log10_pressure"], f["reference/log10_vmr"] = mixing
        g = f.create_group("lines")
        g["wave_nm"] = _NM_PER_CM / table["nu"]
        for name in ("nu", "sw", "a", "gamma_air", "gamma_self", "elower", "n_air", "delta_air",
                     "row", "mass", "gamma_ref", "strength"):
            g[name] = table[name]
        g["iso"] = table["iso"].astype(np.int8)
        g["global_id"] = table["global_id"].astype(np.int16)
        g["tau_peak"] = table["tau_peak"].astype(np.float32)
        g["half"], g["center"] = table["half"].astype(np.int32), table["center"].astype(np.int64)
        for name, value in zip(("prior_strength", "prior_width", "prior_shift"), priors):
            g[name] = np.full(n, value, np.float32)
    logger.info("%s: %d lines (peak optical depth >= %g) in %s, %.1f MB, %.1f s.", species, n,
                tau_min, out, out.stat().st_size / 1e6, time.perf_counter() - t_start)
    return out
