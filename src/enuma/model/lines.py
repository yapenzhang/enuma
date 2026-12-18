from pathlib import Path
from typing import NamedTuple, Optional, Sequence, Tuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import device_put
from scipy.special import wofz

from enuma._paths import data_root
from enuma.backend import MATMUL_PRECISION
from enuma.constants import AMU, ATM, C_CGS, C_KMS, K_B
from enuma.model.opacity import MeshPosition, OpacityGridInfo, opacity_wave_grid
from enuma.model.voigt import hjert
from enuma.priors import Priors

__all__ = [
    "CorrectedLines",
    "LineTables",
    "load_line_tables",
    "subset_lines",
    "line_optical_depth",
]

# ---------- Conventions of the pyROX run that made the opacity grids ----------
T_REF = 296.0                   # K, reference temperature of the listed strengths
WING_CUTOFF = 25.0              # cm^-1 from the line centre

# ---------- The line tables ----------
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


def mixing_ratio(reference: Tuple[np.ndarray, np.ndarray], pressure) -> np.ndarray:
    """The mixing ratio at ``pressure`` (Pa) in a ``mixing`` of
    :func:`~enuma.model.linelist.reference_atmosphere`."""
    return 10.0 ** np.interp(np.log10(pressure), *reference)


# ---------------------------------------------------------------------------
# A line as the opacity grid holds it
# ---------------------------------------------------------------------------

class NodeLines(NamedTuple):
    """The lines of one isotopologue at one (P, T) node of the opacity grid."""
    nu: np.ndarray          # pressure-shifted centre (cm^-1)
    strength: np.ndarray    # after the cutoffs (0: dropped, or merged into a neighbour),
                            # before the wing normalisation
    gamma_l: np.ndarray     # Lorentz half-width (cm^-1)
    gamma_g: np.ndarray     # Doppler 1/e half-width (cm^-1)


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
# The line table
# ---------------------------------------------------------------------------

def line_table_path(species: str, line_dir=None) -> Path:
    """The line table of ``species``: ``<line_dir>/<species>.hdf5``, by default in
    ``lines/`` of the data directory."""
    return (Path(line_dir) if line_dir else data_root() / "lines") / f"{species}.hdf5"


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
    # A line's strength in a layer comes from the four nodes about it: linear in log P,
    # and ln S linear in 1/T, as the Boltzmann factor is.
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
