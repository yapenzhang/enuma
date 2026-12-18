"""Offline build of the line tables ``data/lines/<species>.hdf5`` from the HITRAN-format
``.par`` line list behind the opacity grids, and a check of the grids against it. A fit never
imports this module: it reads the tables with :mod:`enuma.model.lines`."""

import csv
import hashlib
import logging
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.special import erfcx

from enuma._paths import data_root
from enuma.constants import ATM, C2, C_CGS
from enuma.model.atmosphere import dry_air_column, molecule_name, read_atm
from enuma.model.lines import (
    T_REF,
    WING_CUTOFF,
    NodeLines,
    cross_section,
    doppler_width,
    line_table_path,
    lorentz_width,
    mixing_ratio,
    natural_width,
)
from enuma.model.opacity import opacity_path

__all__ = [
    "CORE_CLASSES",
    "DEFAULT_PRIORS",
    "reference_atmosphere",
    "Isotopologue",
    "Lines",
    "read_lines",
    "lines_at_node",
    "check_species",
    "peak_optical_depth",
    "build_line_table",
]

logger = logging.getLogger(__name__)

# ---------- Conventions of the pyROX run that made the opacity grids ----------
_LOCAL_CUTOFF = 0.25            # fraction of a bin's strength merged into its strongest line
_LOCAL_SUBSAMPLING = 5          # bins per grid step
# pyROX's 1e-45, applied in its own units (s^-1 m^2): in cm^-1/(molecule cm^-2).
_GLOBAL_CUTOFF = 1e-47 / (C_CGS * 1e-4)
_LOG10_DECIMALS = 3
_RECORD = 161                   # bytes per line of the .par: 160 characters and the newline

# ---------- The line tables ----------
#: Half-widths of a line's core window, in grid samples: a line takes the smallest
#: that holds ``_CORE_WIDTHS`` Lorentz half-widths at ``_CORE_NODE``.
CORE_CLASSES = (32, 64, 128, 256, 512, 1024)
_CORE_WIDTHS = 4.0
_CORE_NODE = (1.0e5, 260.0)     # (Pa, K): the widest lines of a real atmosphere
# The node at which a line merged into a stronger neighbour is left out of the table.
_MERGE_NODE = (74989.42093324558, 275.0)
#: Default prior σ of the corrections of a line: (ln strength, ln collisional width,
#: line shift in km/s). The ATM list carries no uncertainties, so these are per species.
#: :func:`build_line_table` writes them into the line tables; the ``line_*`` fields of
#: :class:`~enuma.priors.Priors` replace them in a fit.
DEFAULT_PRIORS = {
    "h2o": (0.10, 0.10, 0.1), "ch4": (0.10, 0.10, 0.1), "co2": (0.10, 0.10, 0.1), 
    "n2o": (0.05, 0.05, 0.1), "o3": (0.05, 0.05, 0.1),
    "co": (0.05, 0.05, 0.1), "o2": (0.05, 0.05, 0.1),
}
_FALLBACK_PRIOR = (0.10, 0.10, 0.1)


# ---------------------------------------------------------------------------
# The grids' formulas, once: NumPy for the tables, JAX in the fit
# ---------------------------------------------------------------------------

def reference_atmosphere(species: str, z_ref_km: float = 2.0):
    """``(mixing, column)`` of ``species`` in the mid-latitude reference atmosphere
    (``day.atm``). ``mixing`` is ``(log10 P [Pa], log10 VMR)``, by increasing pressure: the
    mixing ratio that sets the self-broadened part of the collisional widths in the
    opacity grids (:func:`~enuma.model.lines.mixing_ratio`). ``column`` is
    ``(pressure [Pa], temperature [K],
    column [molecules/cm²])`` in the layers above ``z_ref_km``, looking at the zenith:
    what a line's peak optical depth is taken through (:func:`peak_optical_depth`)."""
    atm = read_atm(str(data_root() / "day.atm"))
    name = molecule_name(species)
    if name not in atm:
        raise ValueError(f"Species '{species}' is not in day.atm.")
    mixing = np.log10(atm["pre"][::-1] * 1e2), np.log10(atm[name][::-1]) - 6.0
    keep = atm["hgt"] >= z_ref_km - 1e-9
    p, t, vmr = atm["pre"][keep] * 1e2, atm["tem"][keep], atm[name][keep] * 1e-6
    air = dry_air_column(p * 10.0)                          # Pa -> Ba; molecules of air per cm^2
    return mixing, (np.sqrt(p[:-1] * p[1:]), 0.5 * (t[:-1] + t[1:]),
                    np.sqrt(vmr[:-1] * vmr[1:]) * air)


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

    def take(self, index) -> "Lines":
        return Lines(*(field[index] for field in self))

    @property
    def gamma_nat(self) -> np.ndarray:
        """Natural half-width ``A/4πc`` (cm⁻¹)."""
        return natural_width(self.a)


def read_lines(par_path, molecule: int,
               nu_range: Optional[Tuple[float, float]] = None) -> Dict[int, Lines]:
    """The transitions of HITRAN molecule number ``molecule`` in a 160-column ``.par``
    file, by isotopologue digit (0–9; those written with a letter are not in the opacity
    grids), each sorted by wavenumber. ``nu_range`` keeps the lines within it (cm⁻¹)."""
    def floats(records, start, stop):
        """Columns ``start:stop`` of the records as floats; a blank field is NaN."""
        field = np.ascontiguousarray(records[:, start:stop])
        blank = np.all(field == 32, axis=1)
        out = np.full(field.shape[0], np.nan)
        out[~blank] = field[~blank].view(f"S{stop - start}")[:, 0].astype(np.float64)
        return out

    records = np.memmap(par_path, dtype=np.uint8, mode="r")
    if records.size % _RECORD:
        raise ValueError(f"{par_path} is not made of {_RECORD - 1}-character lines.")
    records = records.reshape(-1, _RECORD)
    tens, ones = np.asarray(records[:, 0], np.int16), np.asarray(records[:, 1], np.int16)
    number = np.where(tens == 32, 0, tens - 48) * 10 + (ones - 48)
    rows = np.flatnonzero(number == molecule)
    chosen = np.asarray(records[rows])
    nu = floats(chosen, 3, 15)
    if nu_range is not None:
        keep = (nu >= nu_range[0]) & (nu <= nu_range[1])
        rows, chosen, nu = rows[keep], chosen[keep], nu[keep]
    iso = chosen[:, 2].astype(np.int16) - 48          # '0'..'9' -> 0..9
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


def _line_list(species: str, input_dir: Path, par_file: Optional[str]):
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
            iso = Isotopologue(row["Molecule_Name"].lower(), int(row["Molecule_Number"]),
                               int(row["Local_ID"]), int(row["Global_ID"]),
                               float(row["Molar_Mass_g_mol"]))
            q = input_dir / f"q{iso.global_id}.txt"
            if iso.species == species and 0 <= iso.local_id <= 9 and q.exists():
                table = np.loadtxt(q)
                isotopologues.append((iso, (table[:, 0], table[:, 1])))
    if not isotopologues:
        raise ValueError(f"No isotopologue of '{species}' with partition sums in {input_dir}.")
    return par, tuple(isotopologues)


def _opacity_grid(species: str, opacity_dir=None):
    """``(path, wavelength [m], pressure [Pa], temperature [K])``: the opacity grid of
    ``species``, ``<opacity_dir>/<species>.hdf5`` (by default in ``opacities/`` of the data
    directory), and its axes as stored."""
    path = opacity_path(species, opacity_dir)
    with h5py.File(path, "r") as f:
        return path, f["wave"][:], f["P"][:], f["T"][:]


# ---------------------------------------------------------------------------
# A line as the opacity grid holds it
# ---------------------------------------------------------------------------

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


def lines_at_node(lines: Lines, mass: float, partition: Tuple[np.ndarray, np.ndarray],
                  mixing: Tuple[np.ndarray, np.ndarray], pressure: float,
                  temperature: float, nu_grid: np.ndarray) -> NodeLines:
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
    return NodeLines(nu, strength, gamma_l, gamma_g)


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
    opacity_path, wave, p_nodes, t_nodes = _opacity_grid(species, opacity_dir)
    nu_grid = (1e-2 / wave)[::-1]
    par, isos = _line_list(species, input_dir, par_file)
    mixing, _ = reference_atmosphere(species)
    if nodes is None:
        nodes = [(i, k) for i in range(p_nodes.size) for k in range(t_nodes.size)]
    results = []
    for w_lo, w_hi in windows_nm:
        k_lo, k_hi = np.searchsorted(wave, [w_lo * 1e-9, w_hi * 1e-9])
        lo, hi = wave.size - k_hi, wave.size - k_lo           # on the wavenumber grid
        margin = WING_CUTOFF + 1.0
        lines = read_lines(par, isos[0][0].molecule,
                           (nu_grid[lo] - margin, nu_grid[hi - 1] + margin))
        with h5py.File(opacity_path, "r") as f:
            stored = f["log10(xsec)"][k_lo:k_hi][::-1]         # (n, P, T), by wavenumber
        worst, exact, step, count = 0.0, 0, 0, 0
        for i, k in nodes:
            total = np.zeros(hi - lo)
            for iso, partition in isos:
                if iso.local_id not in lines:
                    continue
                node = lines_at_node(lines[iso.local_id], iso.mass, partition, mixing,
                                     p_nodes[i], t_nodes[k], nu_grid)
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

def peak_optical_depth(lines: Lines, mass: float, partition, mixing, column,
                       resolution: float = 1e5) -> np.ndarray:
    """Optical depth of every line at its centre through the layers ``column``
    (:func:`reference_atmosphere`), each layer taken at its own line centre, as a
    spectrograph of resolving power ``resolution`` sees it: the optical depth convolved
    with a Gaussian of FWHM ``ν/resolution``. The Doppler cores of the upper layers,
    far narrower than that, then count for what they absorb."""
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
    (:func:`reference_atmosphere`, above ``z_ref_km`` at the zenith), seen at a resolving
    power ``resolution`` (:func:`peak_optical_depth`), reaches ``tau_min``, unless the
    opacity grid merged it into a stronger neighbour. For each one the table holds its
    parameters, its peak optical depth, the half-width of its core window, its prior σ
    and its strength at every (P, T) node of the opacity grid, after the grid's merges.
    A fit computes the line from these as the grid holds it, and in every layer when it
    computes the line exactly (:func:`~enuma.model.lines.load_line_tables`).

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
    opacity_path, wave, p_nodes, t_nodes = _opacity_grid(species, opacity_dir)
    nu_grid = (1e-2 / wave)[::-1]
    step = float(np.median(np.diff(np.log(wave))))        # the grid is uniform in ln λ
    par, isos = _line_list(species, input_dir, par_file)
    mixing, column = reference_atmosphere(species, z_ref_km)
    nu_range = None
    if wave_range_nm is not None:
        # The margin keeps every line that can merge with, or reach, a line in range.
        nu_range = (1e7 / wave_range_nm[1] - 1.0, 1e7 / wave_range_nm[0] + 1.0)
    lines = read_lines(par, isos[0][0].molecule, nu_range)
    x_core = mixing_ratio(mixing, _CORE_NODE[0])

    # Which lines: strong enough, not merged away, and their core inside the grid; and
    # their strength at every node, as the grid holds it: after the merges, which only the
    # whole line list can make. Everything else of a line at a node follows from its
    # parameters (load_line_tables).
    pieces = []
    for iso, partition in isos:
        if iso.local_id not in lines:
            continue
        ls = lines[iso.local_id]
        tau = peak_optical_depth(ls, iso.mass, partition, mixing, column, resolution)
        merged = lines_at_node(ls, iso.mass, partition, mixing, *_MERGE_NODE,
                               nu_grid).strength <= 0.0
        gamma_ref = lorentz_width(ls, _CORE_NODE[0] / ATM, _CORE_NODE[1], x_core)
        # Samples to hold the core, the largest pressure shift, and a margin.
        need = np.ceil((_CORE_WIDTHS * gamma_ref + np.abs(ls.delta_air)) / (ls.nu * step)) + 2
        half = np.asarray(CORE_CLASSES)[np.minimum(np.searchsorted(CORE_CLASSES, need),
                                                   len(CORE_CLASSES) - 1)]
        center = np.searchsorted(wave, 1e-2 / ls.nu)          # first sample at or beyond the centre
        keep = (tau >= tau_min) & ~merged & (center - half >= 0) & (center + half < wave.size)
        if wave_range_nm is not None:
            keep &= (1e7 / ls.nu >= wave_range_nm[0]) & (1e7 / ls.nu <= wave_range_nm[1])
        index = np.flatnonzero(keep)
        if not index.size:
            continue
        strength = np.stack([lines_at_node(ls, iso.mass, partition, mixing, p, t,
                                           nu_grid).strength[index]
                             for p in p_nodes for t in t_nodes], axis=1)
        pieces.append(dict(ls.take(index)._asdict(), iso=np.full(index.size, iso.local_id),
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

    priors = DEFAULT_PRIORS.get(species, _FALLBACK_PRIOR)
    out = line_table_path(species, line_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.attrs.update(species=species, tau_min=float(tau_min),
                       z_ref_km=float(z_ref_km), tau_resolution=float(resolution),
                       wing_cutoff=WING_CUTOFF,
                       core_widths=_CORE_WIDTHS, grid_step=step, grid_size=int(wave.size),
                       par_file=par.name, par_sha256=_sha256(par),
                       opacity_sha256=_sha256(opacity_path),
                       wave_range_nm=np.asarray(wave_range_nm if wave_range_nm else (np.nan, np.nan)))
        f["P"], f["T"] = p_nodes, t_nodes
        f["reference/log10_pressure"], f["reference/log10_vmr"] = mixing
        g = f.create_group("lines")
        g["wave_nm"] = 1e7 / table["nu"]
        for name in ("nu", "sw", "a", "gamma_air", "gamma_self", "elower", "n_air", "delta_air",
                     "row", "mass", "gamma_ref", "strength"):
            g[name] = table[name]
        g["iso"], g["global_id"] = table["iso"].astype(np.int8), table["global_id"].astype(np.int16)
        g["tau_peak"] = table["tau_peak"].astype(np.float32)
        g["half"], g["center"] = table["half"].astype(np.int32), table["center"].astype(np.int64)
        for name, value in zip(("prior_strength", "prior_width", "prior_shift"), priors):
            g[name] = np.full(n, value, np.float32)
    logger.info("%s: %d lines (peak optical depth >= %g) in %s, %.1f MB, %.1f s.", species, n,
                tau_min, out, out.stat().st_size / 1e6, time.perf_counter() - t_start)
    return out
