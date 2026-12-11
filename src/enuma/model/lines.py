import csv
import hashlib
import logging
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import device_put
from scipy.special import erfcx, wofz

from enuma._paths import data_root
from enuma.constants import AMU, ATM, C2, C_CGS, C_KMS, K_B, MATMUL_PRECISION
from enuma.model.opacity import MeshPosition, OpacityGridInfo, opacity_path, opacity_wave_grid
from enuma.model.profile import dry_air_column, molecule_name, read_atm
from enuma.model.voigt import hjert
from enuma.priors import Priors

__all__ = [
    "CorrectedLines",
    "LineTables",
    "load_line_tables",
    "subset_lines",
    "line_optical_depth",
    "build_line_table",
    "check_species",
]

logger = logging.getLogger("enuma.model.lines")

# ---------- Conventions of the pyROX run that made the opacity grids ----------
T_REF = 296.0                   # K, reference temperature of the listed strengths
WING_CUTOFF = 25.0              # cm^-1 from the line centre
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

#: Far wings are evaluated in chunks of this many consecutive wave channels.
_WING_CHUNK = 128



# ---------------------------------------------------------------------------
# The grids' formulas, once: NumPy for the tables, JAX in the fit
# ---------------------------------------------------------------------------

def natural_width(a):
    """Natural half-width ``A/4πc`` (cm⁻¹) of lines of Einstein coefficient ``a`` (s⁻¹)."""
    return a / (4.0 * np.pi * C_CGS)


def lorentz_width(lines, p_atm, t, x, scale=1.0):
    """Lorentz half-width (cm⁻¹) of ``lines`` at pressure ``p_atm`` (atm) and temperature
    ``t`` (K), their species at mixing ratio ``x``, the collisional part scaled by
    ``scale``: ``(296/T)^n_air P [γ_air (1 − x) + γ_self x] scale + A/4πc``. The lines'
    columns broadcast against the other arguments."""
    return ((T_REF / t) ** lines.n_air * p_atm
            * (lines.gamma_air * (1.0 - x) + lines.gamma_self * x) * scale + lines.gamma_nat)


def doppler_width(nu: np.ndarray, temperature: float, mass: float) -> np.ndarray:
    """Doppler 1/e half-width (cm⁻¹) of lines at ``nu`` (cm⁻¹) for a molar ``mass``."""
    return np.sqrt(2.0 * K_B * temperature / (mass * AMU)) / C_CGS * nu


def wing_normalisation(gamma_l):
    """The factor that restores to a line the strength its wings lose beyond
    ``WING_CUTOFF``, those of a Lorentzian of half-width ``gamma_l``."""
    arctan = jnp.arctan if isinstance(gamma_l, jax.Array) else np.arctan   # traced or not
    return 1.0 / ((2.0 / np.pi) * arctan(WING_CUTOFF / gamma_l))


def _width_columns(lines):
    """``lines`` with the parameters of their Lorentz width as ``(n, 1)`` columns, to
    broadcast against ``(n, m)`` points (:func:`lorentz_width`)."""
    return lines._replace(**{name: getattr(lines, name)[:, None]
                             for name in ("n_air", "gamma_air", "gamma_self", "gamma_nat")})


def _voigt_parameters(lines, p_atm, t, x):
    """``(centre, γ_L, γ_G)``, each ``(n, m)``: the Voigt parameters of the n ``lines`` at
    m points of pressure ``p_atm`` (atm) and temperature ``t`` (K), the species at mixing
    ratio ``x`` ``(n, m)``."""
    sqrt = jnp.sqrt if isinstance(t, jax.Array) else np.sqrt
    return (lines.nu[:, None] + lines.delta_air[:, None] * p_atm,
            lorentz_width(_width_columns(lines), p_atm, t, x),
            lines.doppler[:, None] * sqrt(t))


def _voigt(nu, centre, gamma_l, gamma_g, strength):
    """``(amplitude, H)``: lines of ``strength`` (its part beyond the cut-off restored) are
    the Voigt profiles ``amplitude[..., None] * H`` over ``nu`` ``(..., W)`` (cm² per
    molecule), with ``H`` from :func:`enuma.model.voigt.hjert`; the other arguments, and
    ``amplitude``, are ``(...)``."""
    x = (nu - centre[..., None]) / gamma_g[..., None]
    return strength / (gamma_g * np.sqrt(np.pi)), hjert(x, (gamma_l / gamma_g)[..., None])


def _wing_terms(strength, gamma_l, gamma_g, shift):
    """``(A, B, C, D)`` of a far wing: ``S γ_L``, ``S γ_L γ_G²``, ``S γ_L³`` and the
    pressure shift ``S γ_L δ``, from the ``strength`` with its part beyond the cut-off
    restored (see :class:`WingChunks`)."""
    weight = strength * gamma_l
    return weight, weight * gamma_g ** 2, weight * gamma_l ** 2, weight * shift


def reference_atmosphere(species: str, z_ref_km: float = 2.0):
    """``(mixing, column)`` of ``species`` in the mid-latitude reference atmosphere
    (``day.atm``). ``mixing`` is ``(log10 P [Pa], log10 VMR)``, by increasing pressure: the
    mixing ratio that sets the self-broadened part of the collisional widths in the
    opacity grids (:func:`mixing_ratio`). ``column`` is ``(pressure [Pa], temperature [K],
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


def mixing_ratio(reference: Tuple[np.ndarray, np.ndarray], pressure) -> np.ndarray:
    """The mixing ratio at ``pressure`` (Pa) in a ``mixing`` of
    :func:`reference_atmosphere`."""
    return 10.0 ** np.interp(np.log10(pressure), *reference)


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
                       resolution: Optional[float] = 1e5) -> np.ndarray:
    """Optical depth of every line at its centre through the layers ``column``
    (:func:`reference_atmosphere`), each layer taken at its own line centre, as a
    spectrograph of resolving power ``resolution`` sees it: the optical depth convolved
    with a Gaussian of FWHM ``ν/resolution``. The Doppler cores of the upper layers,
    far narrower than that, then count for what they absorb. ``None`` gives the
    unconvolved peak."""
    tau = np.zeros(lines.nu.size)
    # 1/e half-width of the instrument profile, added in quadrature to the Doppler one.
    instrument = 0.0 if resolution is None else lines.nu / (resolution * 2.0 * np.sqrt(np.log(2.0)))
    for pressure, temperature, n_col in zip(*column):
        gamma_l = lorentz_width(lines, pressure / ATM, temperature, mixing_ratio(mixing, pressure))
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
    (:func:`reference_atmosphere`, above ``z_ref_km`` at the zenith), seen at a resolving
    power ``resolution`` (:func:`peak_optical_depth`), reaches ``tau_min``, unless the
    opacity grid merged it into a stronger neighbour. For each one the table holds its
    parameters, its peak optical depth, the half-width of its core window, its prior σ
    and its strength at every (P, T) node of the opacity grid, after the grid's merges.
    A fit computes the line from these as the grid holds it, and in every layer when it
    computes the line exactly (:func:`load_line_tables`).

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


# ---------------------------------------------------------------------------
# The lines of a fit
# ---------------------------------------------------------------------------

class CorrectedLines(NamedTuple):
    """The lines a fit corrects, one row each, the species one after the other, each by
    increasing wavelength; on the device in :class:`LineTables`, which refers to them by
    row."""
    species: jnp.ndarray     # (n,) index of the line's species among the fit's, by sorted name
    iso: jnp.ndarray         # (n,) isotopologue digit
    row: jnp.ndarray         # (n,) row of the .par line list
    nu: jnp.ndarray          # (n,) line centre (cm^-1, vacuum)
    sw: jnp.ndarray          # (n,) listed strength at 296 K
    tau_peak: jnp.ndarray    # (n,) peak optical depth through the reference column
    prior: jnp.ndarray       # (n, 3) prior σ: ln strength, ln width, shift (km/s)
    center: jnp.ndarray      # (n,) model-grid sample at the line centre
    extent: jnp.ndarray      # (n,) samples either side of it that the line changes
    gamma_air: jnp.ndarray   # (n,) cm^-1/atm at 296 K
    gamma_self: jnp.ndarray  # (n,) cm^-1/atm at 296 K
    n_air: jnp.ndarray       # (n,) temperature exponent of the collisional width
    delta_air: jnp.ndarray   # (n,) pressure shift (cm^-1/atm)
    gamma_nat: jnp.ndarray   # (n,) natural half-width A/4πc (cm^-1)
    doppler: jnp.ndarray     # (n,) Doppler 1/e half-width over √T (cm^-1 K^-½)
    strength: jnp.ndarray    # (n, n_PT) strength at every node, as the grids hold it
    wing: Optional[jnp.ndarray] = None
    # (n, 4, n_PT) A, B, C and D of the far wing at every node (:func:`_wing_terms`);

    def take(self, rows) -> "CorrectedLines":
        return CorrectedLines(*(column[rows] for column in self))

    @property
    def window(self) -> np.ndarray:
        """``(n, 2)``: the wave channels ``[start, stop)`` that each line changes, its
        core and far wings."""
        center, extent = np.asarray(self.center), np.asarray(self.extent)
        return np.stack([center - extent, center + extent + 1], axis=1)


class CoreWindows(NamedTuple):
    """The cores of lines that share one window width: which lines, the wave channels of
    each core, and the lines' cross-sections there at every node as the grids hold them
    (none for the cores of the shape lines, which are computed in every layer)."""
    rows: jnp.ndarray                            # (n,) rows of LineTables.lines
    channels: jnp.ndarray                        # (n, W) the line centre in the middle
    cross_section: Optional[jnp.ndarray] = None  # (n, n_PT, W) float32 (cm²)


class WingChunks(NamedTuple):
    """The far wings of lines, each cut into chunks of ``_WING_CHUNK`` consecutive wave
    channels from the edge of the line's core outward (a line's outermost chunk can reach
    past its extent or off the grid, and adds nothing there).
    Beyond its core a line is, ``d`` cm⁻¹ from its centre,
    ``A/(π d²) + (3/2 B − C)/(π d⁴)``: with ``A = S γ_L``,
    ``B = S γ_L γ_G²`` and ``C = S γ_L³`` summed over the column, the Voigt profile to
    second order in the widths over ``d``, about the line's centre moved by the pressure
    shift averaged with the weights ``A`` (``D = S γ_L δP``). """
    rows: jnp.ndarray   # (m,) the line of each chunk: its row of LineTables.lines
    start: jnp.ndarray  # (m,) its first wave channel on the model grid (negative: off it)


class LineTables(NamedTuple):
    """The lines a fit corrects, on the device. Every line has a strength correction:
    ``line_log_strength`` has one element per line, in row order. The shape lines also have
    a width and a shift correction, ``line_log_width`` and ``line_shift_kms`` one element
    per row of ``shape_rows``, and are computed in every layer instead of from the grids."""
    lines: CorrectedLines                 # every corrected line
    shape_rows: jnp.ndarray               # (n_w,) the line of each width and shift correction
    cores: Tuple[CoreWindows, ...]        # every line's core as the grids hold it, one entry per window width
    wings: WingChunks                     # every line's far wing as the grids hold it
    shape_cores: Tuple[CoreWindows, ...]  # the shape lines' cores, computed in every layer
    shape_wings: WingChunks               # the shape lines' far wings, computed in every layer
    self_mixing: jnp.ndarray              # (n_species, n_layers) mixing ratio that self-broadens each layer

    @property
    def prior_strength(self) -> jnp.ndarray:
        """``(n,)`` prior σ of ln strength."""
        return self.lines.prior[:, 0]

    @property
    def prior_width(self) -> jnp.ndarray:
        """``(n_w,)`` prior σ of ln width."""
        return self.lines.prior[self.shape_rows, 1]

    @property
    def prior_shift(self) -> jnp.ndarray:
        """``(n_w,)`` prior σ of the shift (km/s)."""
        return self.lines.prior[self.shape_rows, 2]

    @property
    def shape_lines(self) -> CorrectedLines:
        """The line of each width and shift element."""
        return self.lines.take(self.shape_rows)


def _read_line_tables(species: Sequence[str], model_wave: np.ndarray, tau_min: float,
                      line_dir, opacity_dir):
    """Read the line tables of ``species`` over the model grid ``model_wave`` (nm).
    Select the lines with a peak optical depth of at least ``tau_min`` whose core
    window lies on the grid."""
    full = opacity_wave_grid(list(species), opacity_dir)
    offset = int(np.searchsorted(full, model_wave[0]))
    columns, reference, axes = [], {}, None
    for s_index, name in enumerate(species):
        path = line_table_path(name, line_dir)
        if not path.exists():
            # logger.info("No line table for %s (%s): its lines are not corrected.", name, path)
            continue
        with h5py.File(path, "r") as f:
            if int(f.attrs["grid_size"]) != full.size:
                raise ValueError(f"The line table {path} was built for another opacity grid; "
                                 "rebuild it (enuma.model.lines.build_line_table).")
            p_nodes, t_nodes = f["P"][:], f["T"][:]
            if axes is None:
                axes = (p_nodes, t_nodes)
            elif not (np.array_equal(axes[0], p_nodes) and np.array_equal(axes[1], t_nodes)):
                raise ValueError(f"The line table {path} has other (P, T) nodes than the others.")
            g = f["lines"]
            center = g["center"][:] - offset
            half = g["half"][:].astype(np.int64)
            keep = ((center - half >= 0) & (center + half < model_wave.size)
                    & (g["tau_peak"][:] >= tau_min))
            rows = np.flatnonzero(keep)
            if not rows.size:
                continue
            lo, hi = int(rows[0]), int(rows[-1]) + 1
            inside = keep[lo:hi]
            read = lambda key: g[key][lo:hi][inside]
            nu = read("nu")
            columns.append(dict(
                species=np.full(rows.size, s_index), iso=read("iso").astype(np.int64),
                row=read("row").astype(np.int64), nu=nu, sw=read("sw"),
                tau_peak=read("tau_peak").astype(np.float64),
                prior=np.stack([read(k).astype(np.float64)
                                for k in ("prior_strength", "prior_width", "prior_shift")], axis=1),
                center=center[rows], half=half[rows], gamma_ref=read("gamma_ref"),
                gamma_air=read("gamma_air"), gamma_self=read("gamma_self"), n_air=read("n_air"),
                delta_air=read("delta_air"), gamma_nat=natural_width(read("a")),
                doppler=doppler_width(nu, 1.0, read("mass")),
                strength=read("strength").reshape(rows.size, p_nodes.size * t_nodes.size)))
            reference[s_index] = (f["reference/log10_pressure"][:], f["reference/log10_vmr"][:])
    if not columns:
        raise ValueError("No line of the line tables lies on the model grid: build them "
                         "(enuma.model.lines.build_line_table) or turn the line "
                         "corrections off.")
    return ({key: np.concatenate([c[key] for c in columns]) for key in columns[0]},
            reference, *axes)


@jax.jit
def _core_cross_sections(nu_window, centre, gamma_l, gamma_g, strength):
    """The cross-section of n lines at every (P,T) node over the nu window.
    The output has the shape ``(n, n_PT, W)``, where ``W`` is the window size."""
    amplitude, profile = _voigt(nu_window[:, None, :], centre, gamma_l, gamma_g, strength)
    return (amplitude[..., None] * profile).astype(jnp.float32)


def load_line_tables(species: Sequence[str], model_wave: np.ndarray, p_layers: np.ndarray,
                     mesh: OpacityGridInfo, *, strength_tau_min: float,
                     shape_tau_min: Optional[float] = None, priors: Optional[Priors] = None,
                     line_dir=None, opacity_dir=None) -> LineTables:
    """Put on the device the lines a fit corrects: those with a peak optical depth of at
    least ``strength_tau_min`` get a strength, those of at least ``shape_tau_min`` also a
    width and a shift, and are computed in every layer. The line tables must hold their
    cross sections on the (P, T) ``mesh`` of the opacity grids, which places the layers
    among the nodes for both.

    Each correction has the prior σ of its line table, unless the ``line_strength``,
    ``line_width`` or ``line_shift`` of ``priors`` sets one for its species."""
    if shape_tau_min is not None and shape_tau_min < strength_tau_min:
        raise ValueError(f"shape_tau_min ({shape_tau_min}) is below strength_tau_min "
                         f"({strength_tau_min}): a line's width and shift are corrected only "
                         "with its strength.")
    model_wave = np.asarray(model_wave)
    nu_grid = 1e7 / model_wave
    columns, reference, p_nodes, t_nodes = _read_line_tables(
        species, model_wave, strength_tau_min, line_dir, opacity_dir)
    if not (p_nodes.shape == mesh.logP_nodes.shape and t_nodes.shape == mesh.T_nodes.shape
            and np.allclose(np.log10(p_nodes * 10.0), mesh.logP_nodes)     # Pa -> dyne/cm²
            and np.allclose(t_nodes, mesh.T_nodes)):
        raise ValueError("The line tables have other (P, T) nodes than the opacity grids; "
                         "rebuild them (enuma.model.lines.build_line_table).")
    shape_rows = (np.flatnonzero(columns["tau_peak"] >= shape_tau_min)
                  if shape_tau_min is not None else np.zeros(0, np.int64))

    # A line's optical depth falls off like a Lorentzian, τ(d) ~ τ_peak (γ/d)². 
    # A strength correction of 30% seen at airmass 2 changes that by 0.3 × 2 × τ(d). 
    # Ask the wing to extend to the point where the change is below _WING_FLOOR = 1e-4.
    half, gamma_ref = columns.pop("half"), columns.pop("gamma_ref")
    reach = np.minimum(WING_CUTOFF, gamma_ref * np.sqrt(0.3 * 2.0 / 1e-4 * columns["tau_peak"]))
    step = float(np.median(np.diff(np.log(model_wave))))
    extent = np.maximum(half, np.ceil(reach / (columns["nu"] * step)).astype(np.int64))
    # The priors' σ replace the tables' for the species they name.
    for s_index, name in enumerate(species):
        rows = columns["species"] == s_index
        for k, correction in enumerate(("strength", "width", "shift")):
            sigma = None if priors is None else priors.line_sigma_for(correction, name)
            if sigma is not None:
                columns["prior"][rows, k] = sigma
    lines = CorrectedLines(**columns, extent=extent)

    # The species' mixing ratios at every node (iP n_T + iT), then in every layer; 0 for a
    # species without a line table.
    p, t = np.repeat(p_nodes, t_nodes.size), np.tile(t_nodes, p_nodes.size)
    pressure = np.concatenate([p, np.asarray(p_layers) / 10.0])           # Pa
    mixing = np.zeros((len(species), pressure.size))
    for s_index, ref in reference.items():
        mixing[s_index] = mixing_ratio(ref, pressure)

    # evaluate Voigt parameters of each line at evry node.
    centre, gamma_l, gamma_g = _voigt_parameters(lines, p / ATM, t,
                                                 mixing[lines.species, :p.size])
    restored = lines.strength * wing_normalisation(gamma_l)
    # parameters for line wing terms 
    lines = lines._replace(wing=np.stack(
        _wing_terms(restored, gamma_l, gamma_g, centre - lines.nu[:, None]), axis=1))

    def cores(rows, cross_sections=True):
        """The core windows of the lines ``rows``, one entry per window width (grouped by
        ``half``), with the lines' cross-sections as the grids hold them unless
        ``cross_sections`` is False."""
        out = []
        for h in np.unique(half[rows]):
            r = rows[half[rows] == h]
            channels = lines.center[r, None] + np.arange(-h, h + 1)
            sigma = (_core_cross_sections(nu_grid[channels], centre[r], gamma_l[r], gamma_g[r],
                                          restored[r]) if cross_sections else None)
            out.append(CoreWindows(r, channels.astype(np.int32), sigma))
        return tuple(out)

    def wings(rows):
        """The far wings of the lines ``rows``: the samples beyond their core out to their
        extent, on the grid, in chunks of ``_WING_CHUNK`` from the core outward."""
        rows = rows[extent[rows] > half[rows]]
        c, h, e = lines.center[rows], half[rows], extent[rows]
        start = np.concatenate([np.maximum(c - e, 0), c + h + 1])       # the blue and red wings
        stop = np.concatenate([c - h, np.minimum(c + e + 1, nu_grid.size)])
        line = np.concatenate([rows, rows])
        n_chunks = -(-(stop - start) // _WING_CHUNK)                       # chunks of each run
        run = np.repeat(np.arange(start.size), n_chunks)
        within = np.arange(run.size) - np.repeat(np.cumsum(n_chunks) - n_chunks, n_chunks)
        # From the core outward: the chunks of a blue wing end at its stop, those of a red
        # wing begin at its start, so that only a wing's outermost chunk reaches past it.
        blue = run < rows.size
        first = np.where(blue, stop[run] - _WING_CHUNK * (within + 1),
                         start[run] + _WING_CHUNK * within)
        return WingChunks(line[run].astype(np.int32), first.astype(np.int32))

    every = np.arange(lines.nu.size)
    return device_put(LineTables(
        lines=lines, shape_rows=shape_rows, cores=cores(every), wings=wings(every),
        shape_cores=cores(shape_rows, cross_sections=False), shape_wings=wings(shape_rows),
        self_mixing=mixing[:, p.size:]))


def subset_lines(tables: LineTables, keep_strength: np.ndarray, keep_shape: np.ndarray
                 ) -> LineTables:
    """ A subset of lines which are kept for the fit, returning
    a table with only the strengths ``keep_strength`` and the widths and shifts
    ``keep_shape`` still corrected. It re-indexes the lines to match the new table.
    """
    kept = np.asarray(keep_strength, bool)
    shape = np.asarray(tables.shape_rows)[np.asarray(keep_shape, bool)]
    if not kept[shape].all():
        raise ValueError("A line keeps its width and shift only with its strength.")
    has_shape = np.zeros(kept.size, bool)
    has_shape[shape] = True
    new = np.cumsum(kept) - 1                  # old row index -> new index

    def select(part, mask):
        """``part`` with only the items of the lines in ``mask``, renumbered."""
        rows = np.asarray(part.rows)
        m = mask[rows]
        return type(part)(new[rows[m]], *(None if column is None else column[m]
                                          for column in part[1:]))

    nonempty = lambda parts: tuple(part for part in parts if part.rows.size)
    return device_put(tables._replace(
        lines=tables.lines.take(kept), shape_rows=new[shape],
        cores=nonempty(select(part, kept) for part in tables.cores),
        wings=select(tables.wings, kept),
        shape_cores=nonempty(select(part, has_shape) for part in tables.shape_cores),
        shape_wings=select(tables.shape_wings, has_shape)))


# ---------------------------------------------------------------------------
# Δτ
# ---------------------------------------------------------------------------

def line_optical_depth(tables: LineTables, nu_grid: jnp.ndarray, log_strength: jnp.ndarray,
                       log_width: jnp.ndarray, shift_kms: jnp.ndarray, weighted_cols: jnp.ndarray,
                       columns: jnp.ndarray, p_centers: jnp.ndarray, t_centers: jnp.ndarray,
                       position: MeshPosition) -> jnp.ndarray:
    """``Δτ`` on the model grid.

    Args:
        tables: the lines.
        nu_grid: ``(n_model,)`` wavenumbers of the model grid (cm⁻¹), ``1e7 / model_wave``.
        log_strength, log_width, shift_kms: the line sites.
        weighted_cols ``W``: ``(n_species, n_PT)`` weighted column of each species at every 
            node of the opacity grids.
        columns: ``(n_species, n_layers)`` air column of each species in every layer, ``N``.
        p_centers, t_centers: ``(n_layers,)`` layer pressures (dyne/cm²) and temperatures.
        position: where the layers sit in the (P, T) mesh of the opacity grids, which
            the line tables share.
    """
    lines = tables.lines
    n_grid = nu_grid.shape[0]
    node_columns = weighted_cols[lines.species]               # (n, n_PT)

    def grid_core(cores):
        """``τ_i`` over line core windows: the node cross-sections contracted with the node
        columns of each line's species, in their float32 as the grids are."""
        sigma = cores.cross_section
        return jnp.einsum("np,npw->nw", node_columns[cores.rows].astype(sigma.dtype), sigma,
                          precision=MATMUL_PRECISION).astype(nu_grid.dtype)

    def add_far_wing(tau, chunks, centre, c1, c2):
        """``tau`` plus ``c1/d² + c2/d⁴`` over the channels of ``chunks`` within their line's
        extent and on the grid, ``d`` from ``centre`` and the coefficients those of each
        chunk's line."""
        r = chunks.rows
        channel = chunks.start[:, None] + jnp.arange(_WING_CHUNK)         # (m, _WING_CHUNK)
        valid = ((jnp.abs(channel - lines.center[r][:, None]) <= lines.extent[r][:, None])
                 & (channel >= 0) & (channel < n_grid))
        d = nu_grid[jnp.clip(channel, 0, n_grid - 1)] - centre[r][:, None]
        near = valid & (jnp.abs(d) <= WING_CUTOFF)
        d2 = jnp.where(near, d * d, 1.0)
        wing = jnp.where(near, (c1[r][:, None] + c2[r][:, None] / d2) / d2, 0.0)
        # Each chunk is added as one window, into a τ with a chunk's room on either side of
        # the grid: an outermost chunk can start before the grid or end after it.
        windows = jax.lax.ScatterDimensionNumbers(update_window_dims=(1,),
                                                  inserted_window_dims=(),
                                                  scatter_dims_to_operand_dims=(0,))
        padded = jax.lax.scatter_add(jnp.zeros(n_grid + 2 * _WING_CHUNK, tau.dtype),
                                     chunks.start[:, None] + _WING_CHUNK, wing, windows)
        return tau + padded[_WING_CHUNK:-_WING_CHUNK]

    # Every line as the grids hold it, core and far wing, times c = e^ln(S/S_ref) − 1.
    a = log_strength
    c = jnp.expm1(a).at[tables.shape_rows].set(-1.0)
    tau = jnp.zeros(n_grid, nu_grid.dtype)
    for cores in tables.cores:
        tau = tau.at[cores.channels].add(c[cores.rows][:, None] * grid_core(cores))
    A, B, C, D = jnp.einsum("np,nkp->kn", node_columns, lines.wing, precision=MATMUL_PRECISION)
    tau = add_far_wing(tau, tables.wings, lines.nu + D / jnp.maximum(A, 1e-300),
                       c * A / jnp.pi, c * (1.5 * B - C) / jnp.pi)
    if tables.shape_rows.shape[0] == 0:
        return tau

    # The shape lines: the corrected line in every atm layer (not on the 99 [P, T] grid).
    on_lines = lambda values: jnp.zeros(lines.nu.shape[0], nu_grid.dtype).at[
        tables.shape_rows].set(values)
    scale = jnp.exp(a)
    width = jnp.exp(on_lines(log_width))
    shifts = lines.nu * on_lines(shift_kms) / C_KMS                          # cm^-1, to the red
    p = p_centers / 10.0                                                    # dyne/cm^2 -> Pa
    x = tables.self_mixing[lines.species]
    centre, gamma_0, gamma_g = _voigt_parameters(lines, p / ATM, t_centers, x)   # (n, L)
    gamma_l = lorentz_width(_width_columns(lines), p / ATM, t_centers, x, width[:, None])
    # A line's strength in a layer comes from the nodes about it, as the grids' cross
    # sections do: linear in log P, but with ln S linear in 1/T (the Boltzmann factor).
    corner, f_p, t_lo, t_hi = position
    t = jnp.clip(t_centers, t_lo, t_hi)
    f_t = (1.0 / t - 1.0 / t_lo) / (1.0 / t_hi - 1.0 / t_lo)
    weight = jnp.stack([(1 - f_p) * (1 - f_t), (1 - f_p) * f_t, f_p * (1 - f_t), f_p * f_t])
    strength = lines.strength
    log_s = jnp.einsum("cl,ncl->nl", weight,
                       jnp.log(jnp.where(strength > 0.0, strength, 1.0))[:, corner])
    linear = jnp.einsum("cl,ncl->nl", weight, strength[:, corner])
    column = columns[lines.species] * jnp.where(jnp.all(strength > 0.0, axis=1)[:, None],
                                                jnp.exp(log_s), linear)    # N S, (n, L)

    for cores in tables.shape_cores:
        r = cores.rows
        amplitude, profile = _voigt(nu_grid[cores.channels][:, None, :],
                                    centre[r] - shifts[r][:, None], gamma_l[r], gamma_g[r],
                                    column[r] * wing_normalisation(gamma_l[r]))
        own = jnp.einsum("nl,nlw->nw", amplitude, profile,
                         precision=MATMUL_PRECISION)                        # over the layers
        tau = tau.at[cores.channels].add(scale[r][:, None] * own)

    # Their far wings: the sums over the layers, the width scaling γ_L whole.
    A, B, C, D = (term.sum(axis=1) for term in _wing_terms(
        column * wing_normalisation(gamma_0), gamma_0, gamma_g, centre - lines.nu[:, None]))
    tau = add_far_wing(tau, tables.shape_wings, lines.nu + D / jnp.maximum(A, 1e-300) - shifts,
                       scale * width * A / jnp.pi,
                       scale * (1.5 * width * B - width ** 3 * C) / jnp.pi)
    return tau
