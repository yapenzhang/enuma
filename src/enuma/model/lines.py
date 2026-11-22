"""Per-line corrections of the line list, added beside the opacity grids.

The optical depth of the grids is summed over every line, so the fit cannot rescale or
reshape a line inside them. It adds the difference instead::

    τ = τ_grids + Δτ_S + Δτ_E

Both terms start from a line's cross-section ``σ_i(λ; n)`` as the grids hold it at
their (P, T) nodes. :func:`build_line_tables` generates it when the fit is set up,
from the line's parameters and its strength at the nodes, which the line tables keep
(:mod:`enuma.model.linelist`), with the conventions of the grids.

**Strength, on the lines of the grids.** With ``a = ln(S / S_list)``, a line's
cross-section is ``e^a`` times the listed one at every node, and the grids already hold
it once::

    Δτ_S(λ) = Σ_i (e^{a_i} − 1) τ_i(λ),     τ_i(λ) = Σ_nodes W[s, n] σ_i(λ; n)

``W[s, n]`` is the column of species ``s`` that the bilinear (log P, T) interpolation
assigns to node ``n``, the same weights that contract the grids. No line profile is
computed during the fit.

**Exact lines.** The lines whose width and shift the fit corrects are taken out of the
grids and computed in every layer at its own pressure and temperature, with their
corrections::

    Δτ_E(λ) = Σ_i [e^{a_i} Σ_l N[s, l] σ_i(λ; P_l, T_l; g_i, s_i) − τ_i(λ)]

with ``g = ln(γ / γ_list)`` on the collisional half-width, ``s`` a shift of the line
centre (km/s, positive towards longer wavelengths) and ``N[s, l]`` the column of the
line's species in layer ``l``. The profiles are Voigt profiles
(:func:`enuma.model.voigt.hjert`). A line's strength in a layer comes from its nodes,
linear in log P and with ``ln S`` linear in ``1/T``, as the Boltzmann factor has it. At
``a = g = s = 0`` this replaces the grids' mix of the line's profiles at their nodes by
the line itself; for a saturated line the mix's far wings are 1–2 % too strong.

A line's *core* is a window of about four of its widest Lorentz half-widths on either
side. Beyond it the line is its far wing, in closed form (:class:`WingGroup`), out to
where the grids cut it off.

:func:`load_line_pool` reads the line tables over the model grid,
:func:`build_line_tables` puts the lines a fit needs on the device
(:class:`LineTables`), and :func:`line_optical_depth` is ``Δτ_S + Δτ_E``.
"""

import logging
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import device_put

from enuma.constants import AMU, C_KMS, K_B, MATMUL_PRECISION
from enuma.model.linelist import (
    ATM,
    C_CGS,
    LINE_TABLE_VERSION,
    T_REF,
    WING_CUTOFF,
    line_table_path,
    wing_normalisation,
)
from enuma.model.opacity import opacity_wave_grid
from enuma.model.voigt import hjert

__all__ = [
    "WING_CLASSES",
    "LinePool",
    "CoreGroup",
    "ExactLines",
    "ExactGroup",
    "WingGroup",
    "LineCatalog",
    "LineTables",
    "load_line_pool",
    "node_cross_sections",
    "build_line_tables",
    "subset_lines",
    "without_wings",
    "line_optical_depth",
]

logger = logging.getLogger("enuma.model.lines")

_ATM_BA = ATM * 10.0            # one atmosphere in dyne/cm^2, the model's pressure unit
_SQRT_PI = float(np.sqrt(np.pi))
#: Half-widths of a line's far-wing window, in grid samples: a line takes the smallest
#: that reaches where a 30 % strength correction, at airmass 2, changes the optical
#: depth by less than ``_WING_FLOOR``.
WING_CLASSES = (128, 256, 512, 1024, 2048, 4096, 8192)
_WING_FLOOR = 1e-4
_WING_GAIN = 0.3 * 2.0 / _WING_FLOOR
#: Node cross-sections generated at once: lines × nodes × samples, at most.
_BLOCK = 1 << 22


# ---------------------------------------------------------------------------
# The line tables over a model grid (host)
# ---------------------------------------------------------------------------

class LinePool(NamedTuple):
    """The lines of the line tables whose core lies on a model grid: NumPy arrays, one
    row per line, the species one after the other, each by increasing wavelength."""
    species: Tuple[str, ...]    # the fit's species, sorted; ``species_index`` points into it
    species_index: np.ndarray   # (N,)
    iso: np.ndarray             # (N,) isotopologue digit
    row: np.ndarray             # (N,) row of the .par line list
    nu: np.ndarray              # (N,) line centre (cm^-1, vacuum)
    sw: np.ndarray              # (N,) listed strength at 296 K
    gamma_air: np.ndarray       # (N,) cm^-1/atm
    gamma_self: np.ndarray      # (N,) cm^-1/atm
    n_air: np.ndarray           # (N,)
    delta_air: np.ndarray       # (N,) cm^-1/atm
    gamma_nat: np.ndarray       # (N,) natural half-width A/4πc (cm^-1)
    doppler: np.ndarray         # (N,) Doppler 1/e half-width over √T (cm^-1 K^-½)
    tau_peak: np.ndarray        # (N,) peak optical depth through the reference column
    gamma_ref: np.ndarray       # (N,) Lorentz half-width at 1 bar, 260 K (cm^-1)
    half: np.ndarray            # (N,) half-width of the core window (grid samples)
    center: np.ndarray          # (N,) model-grid sample at the line centre
    strength: np.ndarray        # (N, n_PT) strength at every node, as the grids hold it
    prior: np.ndarray           # (N, 3) prior σ: ln strength, ln width, shift (km/s)
    reference: Dict[int, Tuple[np.ndarray, np.ndarray]]  # species index -> (log10 P [Pa], log10 VMR)
    p_nodes: np.ndarray         # (n_P,) pressures of the grids' nodes (Pa)
    t_nodes: np.ndarray         # (n_T,) temperatures of the grids' nodes (K)


def load_line_pool(species: Sequence[str], model_wave: np.ndarray, *, line_dir=None,
                   opacity_dir=None, tau_min: float = 0.0) -> LinePool:
    """Read the line tables of ``species`` over the model grid ``model_wave`` (nm), a
    slice of the opacity grids' wavelength axis: the lines with a peak optical depth of
    at least ``tau_min`` whose core window lies on the grid. A species without a table
    has no lines."""
    model_wave = np.asarray(model_wave)
    full = opacity_wave_grid(list(species), opacity_dir)
    offset = int(np.searchsorted(full, model_wave[0]))
    if (offset + model_wave.size > full.size
            or not np.allclose(full[offset:offset + model_wave.size:model_wave.size - 1],
                               model_wave[::model_wave.size - 1], rtol=1e-12, atol=0.0)):
        raise ValueError("The model grid is not a slice of the opacity grids' wavelength axis.")
    columns: Dict[str, list] = {name: [] for name in LinePool._fields
                                if name not in ("species", "reference", "p_nodes", "t_nodes")}
    reference, axes = {}, None
    n_total = 0
    for s_index, name in enumerate(species):
        path = line_table_path(name, line_dir)
        if not path.exists():
            logger.info("No line table for %s (%s): its lines are not corrected.", name, path)
            continue
        with h5py.File(path, "r") as f:
            if int(f.attrs["version"]) != LINE_TABLE_VERSION or int(f.attrs["grid_size"]) != full.size:
                raise ValueError(f"The line table {path} was built for another version of "
                                 "enuma or another opacity grid; rebuild it (enuma build-lines).")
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
            nu, mass = read("nu"), read("mass")
            columns["species_index"].append(np.full(rows.size, s_index))
            columns["iso"].append(read("iso").astype(np.int64))
            columns["row"].append(read("row").astype(np.int64))
            columns["nu"].append(nu)
            for key in ("sw", "gamma_air", "gamma_self", "n_air", "delta_air", "gamma_ref"):
                columns[key].append(read(key))
            columns["gamma_nat"].append(read("a") / (4.0 * np.pi * C_CGS))
            columns["doppler"].append(np.sqrt(2.0 * K_B / (mass * AMU)) / C_CGS * nu)
            columns["tau_peak"].append(read("tau_peak").astype(np.float64))
            columns["half"].append(half[rows])
            columns["center"].append(center[rows])
            columns["strength"].append(read("strength").reshape(rows.size, p_nodes.size * t_nodes.size))
            columns["prior"].append(np.stack(
                [read(k).astype(np.float64) for k in ("prior_strength", "prior_width", "prior_shift")],
                axis=1))
            reference[s_index] = (f["reference/log10_pressure"][:], f["reference/log10_vmr"][:])
            n_total += rows.size
    if n_total == 0:
        raise ValueError("No line of the line tables lies on the model grid: build them "
                         "(enuma build-lines) or turn the line corrections off.")
    return LinePool(species=tuple(species),
                    **{name: np.concatenate(parts) for name, parts in columns.items()},
                    reference=reference, p_nodes=axes[0], t_nodes=axes[1])


def _node_lines(pool: LinePool, rows: np.ndarray):
    """``(centre, γ_L, γ_G, S R)`` of the lines ``rows`` at every node ``(n, n_PT)``, the
    node index ``iP n_T + iT``, as :func:`enuma.model.linelist.lines_at_node` gives them
    to the grids; ``R`` the strength restored beyond the wing cut-off."""
    p = np.repeat(pool.p_nodes, pool.t_nodes.size)
    t = np.tile(pool.t_nodes, pool.p_nodes.size)
    by_species = np.zeros((len(pool.species), p.size))
    for s_index, (ref_p, ref_vmr) in pool.reference.items():
        by_species[s_index] = 10.0 ** np.interp(np.log10(p), ref_p, ref_vmr)
    x = by_species[pool.species_index[rows]]
    gamma_l = ((T_REF / t)[None, :] ** pool.n_air[rows, None] * (p / ATM)[None, :]
               * (pool.gamma_air[rows, None] * (1.0 - x) + pool.gamma_self[rows, None] * x)
               + pool.gamma_nat[rows, None])
    gamma_g = pool.doppler[rows, None] * np.sqrt(t)[None, :]
    centre = pool.nu[rows, None] + pool.delta_air[rows, None] * (p / ATM)[None, :]
    return centre, gamma_l, gamma_g, pool.strength[rows] * wing_normalisation(gamma_l)


@jax.jit
def _core_block(nu_window, centre, gamma_l, gamma_g, norm):
    x = (nu_window[:, None, :] - centre[:, :, None]) / gamma_g[:, :, None]
    profile = hjert(x, (gamma_l / gamma_g)[:, :, None])
    return ((norm / (gamma_g * _SQRT_PI))[:, :, None] * profile).astype(jnp.float32)


def node_cross_sections(pool: LinePool, rows, half: int, nu_grid) -> jnp.ndarray:
    """The lines ``rows`` of ``pool`` as the grids hold them: their cross-sections (cm²
    per molecule, float32, on the device) ``(n, n_PT, 2 half + 1)`` at every node, over
    ``half`` samples either side of their centre on the model grid of wavenumbers
    ``nu_grid`` (cm⁻¹). Computed with :func:`enuma.model.voigt.hjert`, in blocks of a
    few fixed shapes so that each compiles once."""
    rows = np.asarray(rows, np.int64)
    centre, gamma_l, gamma_g, norm = _node_lines(pool, rows)
    nu_window = np.asarray(nu_grid)[pool.center[rows, None] + np.arange(-half, half + 1)[None, :]]
    width, n = 2 * half + 1, rows.size
    block = max(1, _BLOCK // (centre.shape[1] * width))
    block = 1 << (block.bit_length() - 1)
    size = block if n > block else 1 << (n - 1).bit_length()
    out = []
    for start in range(0, n, size):
        stop = min(start + size, n)
        pad = size - (stop - start)
        part = lambda a, fill: np.concatenate([a[start:stop], np.broadcast_to(fill, (pad,) + a.shape[1:])])
        out.append(_core_block(part(nu_window, nu_window[:1]), part(centre, centre[:1]),
                               part(gamma_l, 1.0), part(gamma_g, 1.0), part(norm, 0.0))[:stop - start])
    return jnp.concatenate(out) if len(out) > 1 else out[0]


def _node_wings(pool: LinePool, rows: np.ndarray) -> np.ndarray:
    """``(n, 4, n_PT)``: ``A = S γ_L``, ``B = S γ_L γ_G²``, ``C = S γ_L³`` and the
    pressure shift ``D = S γ_L δP`` of the lines ``rows`` at every node (see
    :class:`WingGroup`), ``S`` with its wing normalisation."""
    centre, gamma_l, gamma_g, norm = _node_lines(pool, rows)
    return np.stack([norm * gamma_l, norm * gamma_l * gamma_g ** 2, norm * gamma_l ** 3,
                     norm * gamma_l * (centre - pool.nu[rows, None])], axis=1)


# ---------------------------------------------------------------------------
# The lines of a fit (device)
# ---------------------------------------------------------------------------

class CoreGroup(NamedTuple):
    """Strength corrections of lines left in the grids, of one window size: the lines as
    the grids hold them, at every node."""
    sigma: jnp.ndarray      # (n, n_PT, W) float32 cross-section at every node
    start: jnp.ndarray      # (n,) first model-grid sample of the window
    species: jnp.ndarray    # (n,) index of the line's species among the sorted species
    a_param: jnp.ndarray    # (n,) the line's element of ``line_log_strength``


class ExactLines(NamedTuple):
    """The lines computed in every layer instead of from the grids: what a line's
    profile in a layer needs, one row per line."""
    nu: jnp.ndarray            # (n,) line centre (cm^-1)
    delta_air: jnp.ndarray     # (n,) pressure shift (cm^-1/atm)
    gamma_air: jnp.ndarray     # (n,) cm^-1/atm at 296 K
    gamma_self: jnp.ndarray
    n_air: jnp.ndarray         # (n,) temperature exponent
    gamma_nat: jnp.ndarray     # (n,) natural half-width (cm^-1)
    doppler: jnp.ndarray       # (n,) Doppler 1/e half-width over √T
    strength: jnp.ndarray      # (n, n_PT) strength at every node
    log_strength: jnp.ndarray  # (n, n_PT) its logarithm, 0 where it is 0
    positive: jnp.ndarray      # (n,) every node strength is positive: ln S is interpolated
    species: jnp.ndarray       # (n,) index of the line's species among the sorted species
    a_param: jnp.ndarray       # (n,) element of ``line_log_strength``; its size when the line has none
    g_param: jnp.ndarray       # (n,) element of ``line_log_width`` and ``line_shift_kms``; likewise


class ExactGroup(NamedTuple):
    """The cores of the exact lines of one window size."""
    line: jnp.ndarray       # (n,) row of :class:`ExactLines`
    sigma: jnp.ndarray      # (n, n_PT, W) float32: the line as the grids hold it, taken out
    start: jnp.ndarray      # (n,) first model-grid sample of the window
    offsets: jnp.ndarray    # (W,) 0 … W − 1


class WingGroup(NamedTuple):
    """Far wings of the lines of one reach: beyond its core a line is, for ``d`` cm⁻¹
    from its centre, ``A/(π d²) + (3/2 B − C)/(π d⁴)`` with ``A = S γ_L``,
    ``B = S γ_L γ_G²`` and ``C = S γ_L³`` summed over the column, the Voigt profile to
    second order in the widths over ``d``. The centre is the line's, moved by the
    pressure shift averaged with the weights ``A`` (``D = S γ_L δP``). The grids' version
    of a line sums ``coef``, its values at the nodes, with the node columns; an exact
    line sums its layers. A fitted width scales ``γ_L`` whole, its natural part too
    (10⁻⁹ of it or less for the lines of the atmosphere), and a shift moves the centre."""
    coef: jnp.ndarray       # (n, 4, n_PT): A, B, C, D at every node
    nu: jnp.ndarray         # (n,)
    center: jnp.ndarray     # (n,) model-grid sample at the line centre
    core_half: jnp.ndarray  # (n,) the samples either side of it that the core covers
    offsets: jnp.ndarray    # (W,) −half … half
    species: jnp.ndarray
    a_param: jnp.ndarray    # (n,) a line of the grids: its element of ``line_log_strength``
    line: jnp.ndarray       # (n,) an exact line: its row of :class:`ExactLines`


class LineCatalog(NamedTuple):
    """Which line each element of a line site is."""
    species: np.ndarray     # index of the species among the sorted species of the fit
    iso: np.ndarray         # isotopologue digit
    row: np.ndarray         # row of the .par line list
    nu: np.ndarray          # line centre (cm^-1, vacuum)
    sw: np.ndarray          # listed strength at 296 K
    tau_peak: np.ndarray    # peak optical depth through the reference column
    window: np.ndarray      # (n, 2) the model-grid samples [start, stop) it changes:
                            # its core and, where it has them, its far wings


class LineTables(NamedTuple):
    """The lines a fit corrects, on the device. ``line_log_strength`` has one element per
    line of ``strength_lines``, ``line_log_width`` and ``line_shift_kms`` one per line of
    ``shape_lines``, the exact lines."""
    cores: Tuple[CoreGroup, ...]        # strength corrections of lines left in the grids
    wings: Tuple[WingGroup, ...]        # and their far wings
    exact: Optional[ExactLines]         # the lines computed in every layer; None without any
    exact_cores: Tuple[ExactGroup, ...]
    exact_wings: Tuple[WingGroup, ...]
    nu_grid: jnp.ndarray                # (n_model,) wavenumbers of the model grid (cm^-1)
    self_mixing: jnp.ndarray            # (n_species, n_layers) mixing ratio that self-broadens each layer
    log_p_nodes: jnp.ndarray            # (n_P,) log10 pressures of the grids' nodes (dyne/cm^2)
    t_nodes: jnp.ndarray                # (n_T,) temperatures of the grids' nodes (K)
    prior_strength: jnp.ndarray         # (n_s,) prior σ of ln strength
    prior_width: jnp.ndarray            # (n_w,) prior σ of ln width
    prior_shift: jnp.ndarray            # (n_w,) prior σ of the shift (km/s)
    strength_lines: LineCatalog
    shape_lines: LineCatalog


def _catalog(pool: LinePool, rows: np.ndarray, extent: np.ndarray) -> LineCatalog:
    """The lines ``rows`` of the pool, each changing ``extent`` samples either side of
    its centre."""
    start = pool.center[rows] - extent[rows]
    return LineCatalog(pool.species_index[rows], pool.iso[rows], pool.row[rows], pool.nu[rows],
                       pool.sw[rows], pool.tau_peak[rows],
                       np.stack([start, start + 2 * extent[rows] + 1], axis=1))


def build_line_tables(pool: LinePool, strength_rows: np.ndarray, shape_rows: np.ndarray,
                      model_wave: np.ndarray, p_layers: np.ndarray,
                      prior_scale: float = 1.0) -> LineTables:
    """Put on the device the lines of ``pool`` a fit corrects: ``strength_rows`` (rows of
    the pool) get a strength, ``shape_rows`` a width and a shift, and are computed in
    every layer instead of from the grids. ``p_layers`` are the layer pressures
    (dyne/cm²), which set the self-broadening of each layer."""
    strength_rows = np.unique(np.asarray(strength_rows, np.int64))
    shape_rows = np.unique(np.asarray(shape_rows, np.int64))
    exact_rows = shape_rows
    n = pool.nu.size
    n_s, n_w, n_e = strength_rows.size, shape_rows.size, exact_rows.size
    a_param = np.full(n, n_s)
    a_param[strength_rows] = np.arange(n_s)
    g_param = np.full(n, n_w)
    g_param[shape_rows] = np.arange(n_w)
    exact_of = np.full(n, -1)
    exact_of[exact_rows] = np.arange(n_e)
    grid_rows = strength_rows[exact_of[strength_rows] < 0]   # corrected inside the grids
    i32 = lambda x: np.asarray(x, np.int32)
    model_wave = np.asarray(model_wave)
    nu_grid = 1e7 / model_wave

    cores, exact_cores = [], []
    for half in np.unique(pool.half[np.concatenate([grid_rows, exact_rows])]):
        half = int(half)
        rows = grid_rows[pool.half[grid_rows] == half]
        if rows.size:
            cores.append(CoreGroup(
                sigma=node_cross_sections(pool, rows, half, nu_grid),
                start=i32(pool.center[rows] - half), species=i32(pool.species_index[rows]),
                a_param=i32(a_param[rows])))
        rows = exact_rows[pool.half[exact_rows] == half]
        if rows.size:
            exact_cores.append(ExactGroup(
                line=i32(exact_of[rows]), sigma=node_cross_sections(pool, rows, half, nu_grid),
                start=i32(pool.center[rows] - half), offsets=i32(np.arange(2 * half + 1))))

    # Far wings, for every such line whose wing matters beyond its core.
    step = float(np.median(np.diff(np.log(model_wave))))
    taken = np.concatenate([grid_rows, exact_rows])
    reach_cm = np.minimum(WING_CUTOFF, pool.gamma_ref[taken]
                          * np.sqrt(_WING_GAIN * pool.tau_peak[taken]))
    reach = np.ceil(reach_cm / (pool.nu[taken] * step))
    size = np.asarray(WING_CLASSES)[np.minimum(np.searchsorted(WING_CLASSES, reach),
                                               len(WING_CLASSES) - 1)]
    wings, exact_wings = [], []
    extent = pool.half.copy()                 # samples either side that a line changes
    for half in WING_CLASSES:
        rows = taken[(size == half) & (reach > pool.half[taken])]
        extent[rows] = np.maximum(extent[rows], half)
        for out, chosen in ((wings, rows[exact_of[rows] < 0]), (exact_wings, rows[exact_of[rows] >= 0])):
            if chosen.size:
                out.append(WingGroup(
                    coef=_node_wings(pool, chosen), nu=pool.nu[chosen],
                    center=i32(pool.center[chosen]), core_half=i32(pool.half[chosen]),
                    offsets=i32(np.arange(-half, half + 1)),
                    species=i32(pool.species_index[chosen]), a_param=i32(a_param[chosen]),
                    line=i32(np.maximum(exact_of[chosen], 0))))

    exact = None
    if n_e:
        strength = pool.strength[exact_rows]
        exact = ExactLines(
            nu=pool.nu[exact_rows], delta_air=pool.delta_air[exact_rows],
            gamma_air=pool.gamma_air[exact_rows], gamma_self=pool.gamma_self[exact_rows],
            n_air=pool.n_air[exact_rows], gamma_nat=pool.gamma_nat[exact_rows],
            doppler=pool.doppler[exact_rows], strength=strength,
            log_strength=np.log(np.where(strength > 0.0, strength, 1.0)),
            positive=np.all(strength > 0.0, axis=1),
            species=i32(pool.species_index[exact_rows]), a_param=i32(a_param[exact_rows]),
            g_param=i32(g_param[exact_rows]))

    log_p = np.log10(np.asarray(p_layers) / 10.0)                 # Pa
    self_mixing = np.zeros((len(pool.species), log_p.size))
    for s_index, (ref_p, ref_vmr) in pool.reference.items():
        self_mixing[s_index] = 10.0 ** np.interp(log_p, ref_p, ref_vmr)

    device = device_put(dict(
        cores=tuple(cores), wings=tuple(wings), exact=exact, exact_cores=tuple(exact_cores),
        exact_wings=tuple(exact_wings), nu_grid=nu_grid, self_mixing=self_mixing,
        log_p_nodes=np.log10(pool.p_nodes * 10.0), t_nodes=np.asarray(pool.t_nodes, float),
        prior_strength=prior_scale * pool.prior[strength_rows, 0],
        prior_width=prior_scale * pool.prior[shape_rows, 1],
        prior_shift=prior_scale * pool.prior[shape_rows, 2]))
    return LineTables(**device, strength_lines=_catalog(pool, strength_rows, extent),
                      shape_lines=_catalog(pool, shape_rows, extent))


def subset_lines(tables: LineTables, keep_strength: np.ndarray, keep_shape: np.ndarray
                 ) -> LineTables:
    """``tables`` with only the strengths ``keep_strength`` and the widths and shifts
    ``keep_shape`` (boolean, one per element of the sites) still corrected. A line that
    keeps no correction goes back to the grids; one that loses its width and shift but
    keeps its strength goes back to the grids with its strength."""
    keep_s, keep_w = np.asarray(keep_strength, bool), np.asarray(keep_shape, bool)
    n_s, n_w = int(keep_s.sum()), int(keep_w.sum())
    # Where every old element goes; a dropped one, like a line without one, to the end.
    new_a = np.append(np.where(keep_s, np.cumsum(keep_s) - 1, n_s), n_s).astype(np.int32)
    new_g = np.append(np.where(keep_w, np.cumsum(keep_w) - 1, n_w), n_w).astype(np.int32)

    def pick(group, kept, **remapped):
        if not kept.any():
            return None
        index = np.flatnonzero(kept)
        fields = {name: (value if name == "offsets" else value[index])
                  for name, value in group._asdict().items()}
        fields.update({name: jnp.asarray(value[index]) for name, value in remapped.items()})
        return type(group)(**fields)

    cores, wings = [], []
    for group in tables.cores:
        a = new_a[np.asarray(group.a_param)]
        cores.append(pick(group, a < n_s, a_param=a))
    for group in tables.wings:
        a = new_a[np.asarray(group.a_param)]
        wings.append(pick(group, a < n_s, a_param=a))

    exact, exact_cores, exact_wings = None, [], []
    if tables.exact is not None:
        lines = tables.exact
        a = new_a[np.asarray(lines.a_param)]
        g = new_g[np.asarray(lines.g_param)]
        stays = g < n_w                                  # still with a width and a shift
        row = (np.cumsum(stays) - 1).astype(np.int32)    # its row among the exact lines left
        back = ~stays & (a < n_s)                        # back to the grids, with its strength
        for group in tables.exact_cores:
            line = np.asarray(group.line)
            exact_cores.append(pick(group, stays[line], line=row[line]))
            index = np.flatnonzero(back[line])
            if index.size:
                cores.append(CoreGroup(
                    sigma=group.sigma[index], start=group.start[index],
                    species=jnp.asarray(np.asarray(lines.species)[line[index]]),
                    a_param=jnp.asarray(a[line[index]])))
        for group in tables.exact_wings:
            line = np.asarray(group.line)
            exact_wings.append(pick(group, stays[line], line=row[line]))
            wings.append(pick(group, back[line], a_param=a[line],
                              line=np.zeros(line.size, np.int32)))
        if stays.any():
            keep = np.flatnonzero(stays)
            exact = ExactLines(**{name: jnp.asarray(np.asarray(value)[keep])
                                  for name, value in lines._asdict().items()})
            exact = exact._replace(a_param=jnp.asarray(a[keep]), g_param=jnp.asarray(g[keep]))

    take = lambda catalog, kept: LineCatalog(*(np.asarray(field)[kept] for field in catalog))
    return tables._replace(
        cores=tuple(group for group in cores if group is not None),
        wings=tuple(group for group in wings if group is not None),
        exact=exact,
        exact_cores=tuple(group for group in exact_cores if group is not None),
        exact_wings=tuple(group for group in exact_wings if group is not None),
        prior_strength=tables.prior_strength[np.flatnonzero(keep_s)],
        prior_width=tables.prior_width[np.flatnonzero(keep_w)],
        prior_shift=tables.prior_shift[np.flatnonzero(keep_w)],
        strength_lines=take(tables.strength_lines, keep_s),
        shape_lines=take(tables.shape_lines, keep_w))


def without_wings(tables: LineTables) -> LineTables:
    """``tables`` with every line cut at its core."""
    return tables._replace(wings=(), exact_wings=())


# ---------------------------------------------------------------------------
# Δτ
# ---------------------------------------------------------------------------

def _wing_normalisation(gamma_l: jnp.ndarray) -> jnp.ndarray:
    """:func:`enuma.model.linelist.wing_normalisation`, traced."""
    return 1.0 / ((2.0 / jnp.pi) * jnp.arctan(WING_CUTOFF / gamma_l))


def _grid_core(sigma: jnp.ndarray, weights: jnp.ndarray, dtype) -> jnp.ndarray:
    """``τ_i`` over the core windows: the node cross-sections contracted with the node
    columns, in their float32 as the grids are."""
    return jnp.einsum("np,npw->nw", weights.astype(sigma.dtype), sigma,
                      precision=MATMUL_PRECISION).astype(dtype)


def _grid_wing(group: WingGroup, weighted_cols: jnp.ndarray):
    """``(A, B, C, centre)`` of the far wings of ``group`` as the grids hold them."""
    weights = weighted_cols[group.species]
    A, B, C, D = (jnp.einsum("np,np->n", weights, group.coef[:, k], precision=MATMUL_PRECISION)
                  for k in range(4))
    return A, B, C, group.nu + D / jnp.maximum(A, 1e-300)


def _wing(d, A, B, C, e1, e3):
    """The far wing at ``d`` from the centre, the widths scaled by ``e1``."""
    d2 = d * d
    return ((e1 * A)[:, None] / (jnp.pi * d2)
            + (1.5 * e1 * B - e3 * C)[:, None] / (jnp.pi * d2 * d2))


def _wing_samples(group: WingGroup, centre: jnp.ndarray, nu_grid: jnp.ndarray):
    """``(index, d, taken)``: the samples of the far-wing windows, their distance from
    ``centre`` and whether the wing is taken there: beyond the core and within the
    cut-off. Where it is not, ``d`` is 1, so no gradient is lost to a division by 0."""
    n_model = nu_grid.shape[0]
    index = group.center[:, None] + group.offsets[None, :]
    taken = ((index >= 0) & (index < n_model)
             & (jnp.abs(group.offsets)[None, :] > group.core_half[:, None]))
    index = jnp.clip(index, 0, n_model - 1)
    d = nu_grid[index] - centre[:, None]
    taken = taken & (jnp.abs(d) <= WING_CUTOFF)
    return index, jnp.where(taken, d, 1.0), taken


def _layer_strength(lines: ExactLines, tables: LineTables, p_centers, t_centers):
    """``(n, n_layers)`` strength of the exact lines in every layer: from the nodes about
    it, linear in log P and with ``ln S`` linear in ``1/T`` (the Boltzmann factor), or
    linear for a line the grids drop at some node."""
    log_p_nodes, t_nodes = tables.log_p_nodes, tables.t_nodes
    n_p, n_t = log_p_nodes.shape[0], t_nodes.shape[0]
    lp = jnp.clip(jnp.log10(p_centers), log_p_nodes[0], log_p_nodes[-1])
    i_p = jnp.clip(jnp.searchsorted(log_p_nodes, lp, side="right") - 1, 0, n_p - 2)
    f_p = (lp - log_p_nodes[i_p]) / (log_p_nodes[i_p + 1] - log_p_nodes[i_p])
    t = jnp.clip(t_centers, t_nodes[0], t_nodes[-1])
    i_t = jnp.clip(jnp.searchsorted(t_nodes, t, side="right") - 1, 0, n_t - 2)
    u = (1.0 / t - 1.0 / t_nodes[i_t]) / (1.0 / t_nodes[i_t + 1] - 1.0 / t_nodes[i_t])
    corner = jnp.stack([i_p * n_t + i_t, i_p * n_t + i_t + 1,
                        (i_p + 1) * n_t + i_t, (i_p + 1) * n_t + i_t + 1])        # (4, L)
    weight = jnp.stack([(1 - f_p) * (1 - u), (1 - f_p) * u, f_p * (1 - u), f_p * u])
    log_s = jnp.einsum("cl,ncl->nl", weight, lines.log_strength[:, corner])
    linear = jnp.einsum("cl,ncl->nl", weight, lines.strength[:, corner])
    return jnp.where(lines.positive[:, None], jnp.exp(log_s), linear)


def line_optical_depth(tables: LineTables, log_strength: jnp.ndarray, log_width: jnp.ndarray,
                       shift_kms: jnp.ndarray, weighted_cols: jnp.ndarray, columns: jnp.ndarray,
                       corner_idx: jnp.ndarray, corner_weights: jnp.ndarray,
                       p_centers: jnp.ndarray, t_centers: jnp.ndarray) -> jnp.ndarray:
    """``Δτ_S + Δτ_E`` on the model grid (see the module docstring).

    Args:
        log_strength, log_width, shift_kms: the line sites.
        weighted_cols: ``(n_species, n_PT)`` column of each species at every node of the
            opacity grids, ``W`` (float64), the species by sorted name.
        columns: ``(n_species, n_layers)`` column of each species in every layer, ``N``.
        corner_idx, corner_weights: ``(4, n_layers)`` nodes about each layer and their
            bilinear weights (the node columns ``W`` hold them already).
        p_centers, t_centers: ``(n_layers,)`` layer pressures (dyne/cm²) and temperatures.
    """
    nu_grid = tables.nu_grid
    zero = jnp.zeros(1, nu_grid.dtype)
    # A line without an element reads the zero appended to the site.
    a = jnp.concatenate([log_strength, zero])
    g = jnp.concatenate([log_width, zero])
    s = jnp.concatenate([shift_kms, zero])
    tau = jnp.zeros(nu_grid.shape[0], nu_grid.dtype)

    # Lines of the grids: (e^a − 1) times the line as the grids hold it, core and far wing.
    for group in tables.cores:
        own = _grid_core(group.sigma, weighted_cols[group.species], tau.dtype)
        index = group.start[:, None] + jnp.arange(group.sigma.shape[-1])[None, :]
        tau = tau.at[index].add(jnp.expm1(a[group.a_param])[:, None] * own)
    for group in tables.wings:
        A, B, C, centre = _grid_wing(group, weighted_cols)
        index, d, taken = _wing_samples(group, centre, nu_grid)
        ones = jnp.ones_like(A)
        tau = tau.at[index].add(jnp.where(
            taken, jnp.expm1(a[group.a_param])[:, None] * _wing(d, A, B, C, ones, ones), 0.0))

    if tables.exact is None:
        return tau

    # Exact lines: the corrected line in every layer, in place of the grids' version.
    lines = tables.exact
    p_atm = p_centers / _ATM_BA
    mixing = tables.self_mixing[lines.species]                                   # (n, L)
    collisional = ((T_REF / t_centers)[None, :] ** lines.n_air[:, None] * p_atm[None, :]
                   * (lines.gamma_air[:, None] * (1.0 - mixing)
                      + lines.gamma_self[:, None] * mixing))
    gamma_g = lines.doppler[:, None] * jnp.sqrt(t_centers)[None, :]
    centre = lines.nu[:, None] + lines.delta_air[:, None] * p_atm[None, :]
    column = columns[lines.species] * _layer_strength(lines, tables, p_centers, t_centers)
    scale = jnp.exp(a[lines.a_param])
    width = jnp.exp(g[lines.g_param])
    moved = lines.nu * s[lines.g_param] / C_KMS                     # (n,) cm^-1, to the red

    for group in tables.exact_cores:
        r = group.line
        index = group.start[:, None] + group.offsets[None, :]
        gamma_l = collisional[r] * width[r][:, None] + lines.gamma_nat[r][:, None]
        x = ((nu_grid[index][:, None, :] - (centre[r] - moved[r][:, None])[:, :, None])
             / gamma_g[r][:, :, None])
        profile = hjert(x, (gamma_l / gamma_g[r])[:, :, None])
        amplitude = column[r] * _wing_normalisation(gamma_l) / (gamma_g[r] * _SQRT_PI)
        own = jnp.einsum("nl,nlw->nw", amplitude, profile, precision=MATMUL_PRECISION)
        grid = _grid_core(group.sigma, weighted_cols[lines.species[r]], tau.dtype)
        tau = tau.at[index].add(scale[r][:, None] * own - grid)

    for group in tables.exact_wings:
        r = group.line
        A_n, B_n, C_n, centre_n = _grid_wing(group, weighted_cols)
        gamma_0 = collisional[r] + lines.gamma_nat[r][:, None]
        weight = column[r] * _wing_normalisation(gamma_0) * gamma_0            # N S R γ_L
        A = jnp.sum(weight, axis=1)
        B = jnp.sum(weight * gamma_g[r] ** 2, axis=1)
        C = jnp.sum(weight * gamma_0 ** 2, axis=1)
        centre_l = lines.nu[r] + (jnp.sum(weight * (centre[r] - lines.nu[r][:, None]), axis=1)
                                  / jnp.maximum(A, 1e-300))
        index, d, taken = _wing_samples(group, centre_l - moved[r], nu_grid)
        _, d_n, taken_n = _wing_samples(group, centre_n, nu_grid)
        e1 = width[r]
        ones = jnp.ones_like(e1)
        change = (jnp.where(taken, scale[r][:, None] * _wing(d, A, B, C, e1, e1 ** 3), 0.0)
                  - jnp.where(taken_n, _wing(d_n, A_n, B_n, C_n, ones, ones), 0.0))
        tau = tau.at[index].add(change)
    return tau
