"""Line corrections at run time: the lines a fit corrects and the optical depth they add on
the model grid.

The line tables, built offline by :mod:`enuma.model.linelist`, hold the parameters of the
strong lines and their strength at every (P, T) node of the opacity grids. A strength
correction scales a line's core, computed once at the nodes, and its far wing, the Voigt
profile to second order in the widths. The lines whose width and shift are corrected too
(the shape lines) are computed in every layer instead. The formulas of the grids are
written here once, for NumPy (the tables) and JAX (the fit).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from enuma._paths import data_root
from enuma.backend import MATMUL_PRECISION
from enuma.constants import AMU, ATM, BA_PER_PA, C_CGS, C_KMS, K_B, NM_PER_CM
from enuma.model.opacity import MeshPosition, OpacityMesh, opacity_wave_grid
from enuma.model.voigt import hjert
from enuma.priors import Priors

__all__ = [
    "T_REF",
    "WING_CUTOFF",
    "lorentz_width",
    "doppler_width",
    "wing_normalisation",
    "mixing_ratio",
    "CorrectedLines",
    "CoreWindows",
    "WingChunks",
    "LineTables",
    "line_table_path",
    "load_line_tables",
    "subset_lines",
    "line_optical_depth",
]

# Conventions of the pyROX run that made the opacity grids.
#: Reference temperature of the listed line strengths (K).
T_REF = 296.0
#: Distance from a line's centre at which the grids cut off its wings (cm⁻¹).
WING_CUTOFF = 25.0

_WING_CHUNK = 128               # far wings are evaluated in chunks of this many samples
# A line's far wing reaches to where a strength correction of _WING_CORRECTION, seen at
# airmass _WING_AIRMASS, changes its optical depth by less than _WING_FLOOR.
_WING_CORRECTION = 0.3
_WING_AIRMASS = 2.0
_WING_FLOOR = 1e-4


# ---------------------------------------------------------------------------
# The grids' formulas, once: NumPy for the tables, JAX in the fit
# ---------------------------------------------------------------------------

def lorentz_width(lines, p_atm, t, x, *, scale=1.0):
    """Lorentz half-width (cm⁻¹) of ``lines`` at pressure ``p_atm`` (atm), temperature ``t``
    (K) and mixing ratio ``x`` of their species, the collisional part scaled by ``scale``:
    ``(296/T)^n_air P [γ_air (1 − x) + γ_self x] scale + A/4πc``. The lines' columns
    broadcast against the other arguments."""
    return ((T_REF / t) ** lines.n_air * p_atm
            * (lines.gamma_air * (1.0 - x) + lines.gamma_self * x) * scale + lines.gamma_nat)


def doppler_width(nu: np.ndarray, temperature: float, mass: float | np.ndarray) -> np.ndarray:
    """Doppler 1/e half-width (cm⁻¹) of lines at ``nu`` (cm⁻¹) for a molar ``mass``
    (g/mol)."""
    return np.sqrt(2.0 * K_B * temperature / (mass * AMU)) / C_CGS * nu


def wing_normalisation(gamma_l):
    """The factor that restores to a line the strength its wings lose beyond
    ``WING_CUTOFF``, those of a Lorentzian of half-width ``gamma_l``. NumPy or JAX."""
    arctan = jnp.arctan if isinstance(gamma_l, jax.Array) else np.arctan   # traced or not
    return 1.0 / ((2.0 / np.pi) * arctan(WING_CUTOFF / gamma_l))


def mixing_ratio(reference: tuple[np.ndarray, np.ndarray], pressure) -> np.ndarray:
    """The mixing ratio at ``pressure`` (Pa) of a ``reference`` profile ``(log10 P [Pa],
    log10 VMR)``, by increasing pressure."""
    return 10.0 ** np.interp(np.log10(pressure), *reference)


def _voigt_parameters(lines, p_atm, t, x, *, scale=1.0):
    """``(nu_center, γ_L, γ_G)``, each ``(n, m)``: the Voigt parameters of the n ``lines`` at m
    points of pressure ``p_atm`` (atm) and temperature ``t`` (K), the species at mixing
    ratio ``x`` ``(n, m)``, the collisional width scaled by ``scale``."""
    sqrt = jnp.sqrt if isinstance(t, jax.Array) else np.sqrt
    columns = lines._replace(**{name: getattr(lines, name)[:, None]
                                for name in ("n_air", "gamma_air", "gamma_self", "gamma_nat")})
    return (lines.nu[:, None] + lines.delta_air[:, None] * p_atm,
            lorentz_width(columns, p_atm, t, x, scale=scale),
            lines.doppler[:, None] * sqrt(t))


def _voigt(nu, nu_center, gamma_l, gamma_g, strength):
    """``(amplitude, H)``: lines of ``strength`` (its part beyond the cut-off restored) are
    the Voigt profiles ``amplitude[..., None] * H`` over ``nu`` ``(..., W)`` (cm² per
    molecule); the other arguments, and ``amplitude``, are ``(...)``."""
    x = (nu - nu_center[..., None]) / gamma_g[..., None]
    return strength / (gamma_g * np.sqrt(np.pi)), hjert(x, (gamma_l / gamma_g)[..., None])


def _wing_terms(strength, gamma_l, gamma_g, shift):
    """``(A, B, C, D)`` of a far wing (:class:`WingChunks`): ``S γ_L``, ``S γ_L γ_G²``,
    ``S γ_L³`` and ``S γ_L δ``, from the ``strength`` with its part beyond the cut-off
    restored and the pressure ``shift`` δ."""
    weight = strength * gamma_l
    return weight, weight * gamma_g ** 2, weight * gamma_l ** 2, weight * shift


# ---------------------------------------------------------------------------
# The lines of a fit
# ---------------------------------------------------------------------------

class CorrectedLines(NamedTuple):
    """The lines a fit corrects, one row each: the species one after the other, each by
    increasing wavelength."""

    #: ``(n,)`` index of the line's species among the fit's, by sorted name.
    species: jnp.ndarray
    #: ``(n,)`` isotopologue digit.
    iso: jnp.ndarray
    #: ``(n,)`` row of the ``.par`` line list that the species' table was built from.
    row: jnp.ndarray
    #: ``(n,)`` line centre (cm⁻¹, vacuum).
    nu: jnp.ndarray
    #: ``(n,)`` listed strength at 296 K, cm⁻¹/(molecule cm⁻²).
    sw: jnp.ndarray
    #: ``(n,)`` peak optical depth through the reference column.
    tau_peak: jnp.ndarray
    #: ``(n, 3)`` prior σ of the corrections ln strength, ln width and shift (km/s).
    prior: jnp.ndarray
    #: ``(n,)`` model-grid sample at the line centre.
    center: jnp.ndarray
    #: ``(n,)`` samples either side of it that the line changes.
    extent: jnp.ndarray
    #: ``(n,)`` air-broadened half-width at 296 K (cm⁻¹/atm).
    gamma_air: jnp.ndarray
    #: ``(n,)`` self-broadened half-width at 296 K (cm⁻¹/atm).
    gamma_self: jnp.ndarray
    #: ``(n,)`` temperature exponent of the collisional width.
    n_air: jnp.ndarray
    #: ``(n,)`` pressure shift (cm⁻¹/atm).
    delta_air: jnp.ndarray
    #: ``(n,)`` natural half-width A/4πc (cm⁻¹).
    gamma_nat: jnp.ndarray
    #: ``(n,)`` Doppler 1/e half-width over √T (cm⁻¹ K^-½).
    doppler: jnp.ndarray
    #: ``(n, n_PT)`` strength at every (P, T) node, as the grids hold it.
    strength: jnp.ndarray
    #: ``(n, 4, n_PT)`` A, B, C and D of the far wing (:class:`WingChunks`) at every node.
    wing: jnp.ndarray | None = None

    def take(self, rows) -> "CorrectedLines":
        """The lines ``rows`` (indices or a mask)."""
        return CorrectedLines(*(column[rows] for column in self))

    @property
    def key(self) -> np.ndarray:
        """``(n,)`` records (species, row) that identify the lines; the row alone does not,
        as the tables of two species can come from two line lists."""
        return np.rec.fromarrays([self.species, self.row], names=["species", "row"])

    @property
    def window(self) -> np.ndarray:
        """``(n, 2)`` model-grid samples ``[start, stop)`` that each line changes, its core
        and far wings."""
        center, extent = np.asarray(self.center), np.asarray(self.extent)
        return np.stack([center - extent, center + extent + 1], axis=1)


class CoreWindows(NamedTuple):
    """The cores of lines that share one window width: which lines, the samples of each
    core, and the lines' cross sections there at every node as the grids hold them (None
    in ``LineTables.shape_cores``, which are computed in every layer)."""

    #: ``(n,)`` rows of ``LineTables.lines``.
    rows: jnp.ndarray
    #: ``(n, W)`` model-grid samples, the line centre in the middle.
    channels: jnp.ndarray
    #: ``(n, n_PT, W)`` float32 cross sections (cm²), or None.
    cross_section: jnp.ndarray | None = None


class WingChunks(NamedTuple):
    """The far wings of lines, each cut into chunks of consecutive samples from the edge
    of the line's core outward (a line's outermost chunk can reach past its extent or off
    the grid, and adds nothing there).

    Beyond its core, ``d`` cm⁻¹ from its centre, a line is
    ``A/(π d²) + (3/2 B − C)/(π d⁴)``: the Voigt profile to second order in the widths over
    ``d``, with ``A = S γ_L``, ``B = S γ_L γ_G²`` and ``C = S γ_L³`` summed over the
    column, about the line's centre moved by the pressure shift averaged with the weights
    ``A`` (``D = S γ_L δP``).
    """

    #: ``(m,)`` the line of each chunk, its row of ``LineTables.lines``.
    rows: jnp.ndarray
    #: ``(m,)`` the chunk's first sample on the model grid (negative when off it).
    start: jnp.ndarray


class LineTables(NamedTuple):
    """The lines a fit corrects, on the device.

    Every line has a strength correction: ``line_log_strength`` has one element per line,
    in row order. The shape lines also have a width and a shift correction,
    ``line_log_width`` and ``line_shift_kms`` one element per row of ``shape_rows``, and
    are computed in every layer instead of from the grids.
    """

    #: Every corrected line.
    lines: CorrectedLines
    #: ``(n_w,)`` the line of each width and shift correction.
    shape_rows: jnp.ndarray
    #: Every line's core as the grids hold it, one entry per window width.
    cores: tuple[CoreWindows, ...]
    #: Every line's far wing as the grids hold it.
    wings: WingChunks
    #: The shape lines' cores, computed in every layer.
    shape_cores: tuple[CoreWindows, ...]
    #: The shape lines' far wings, computed in every layer.
    shape_wings: WingChunks
    #: ``(n_species, n_layers)`` the mixing ratio of each species in the reference atmosphere of
    #: the grids, not the fit's, which self-broadens its lines.
    self_mixing: jnp.ndarray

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


def line_table_path(species: str, *, line_dir: str | None = None) -> Path:
    """The line table of ``species``, ``<line_dir>/<species>.hdf5``; by default in
    ``lines/`` of the data directory."""
    return (Path(line_dir).expanduser() if line_dir else data_root() / "lines") / f"{species}.hdf5"


def _read_line_tables(species: Sequence[str], model_wave: np.ndarray, tau_min: float,
                      line_dir: str | None, opacity_dir: str | None):
    """``(columns, reference, p_nodes, t_nodes)``: the lines of the line tables of
    ``species`` with a peak optical depth of at least ``tau_min`` whose core lies on the
    model grid ``model_wave`` (nm), as columns by name; the reference mixing ratio of each
    species with a table, by index; and the tables' (P, T) nodes (Pa, K)."""
    full = opacity_wave_grid(list(species), opacity_dir=opacity_dir)
    offset = int(np.searchsorted(full, model_wave[0]))
    columns, reference, axes = [], {}, None
    for s_index, name in enumerate(species):
        path = line_table_path(name, line_dir=line_dir)
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            if int(f.attrs["grid_size"]) != full.size:
                raise ValueError(f"The line table {path} was built for another opacity grid; "
                                 "rebuild it (enuma.model.linelist.build_line_table).")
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
            n = int(keep.sum())
            if n == 0:
                continue

            def read(key):
                """Column ``key`` of the lines kept."""
                return g[key][:][keep]

            nu = read("nu")
            columns.append(dict(
                species=np.full(n, s_index), iso=read("iso").astype(np.int64),
                row=read("row").astype(np.int64), nu=nu, sw=read("sw"),
                tau_peak=read("tau_peak").astype(np.float64),
                prior=np.stack([read(k).astype(np.float64)
                                for k in ("prior_strength", "prior_width", "prior_shift")],
                               axis=1),
                center=center[keep], half=half[keep], gamma_ref=read("gamma_ref"),
                gamma_air=read("gamma_air"), gamma_self=read("gamma_self"), n_air=read("n_air"),
                delta_air=read("delta_air"), gamma_nat=read("a") / (4.0 * np.pi * C_CGS),
                doppler=doppler_width(nu, 1.0, read("mass")),
                strength=read("strength").reshape(n, p_nodes.size * t_nodes.size)))
            reference[s_index] = (f["reference/log10_pressure"][:], f["reference/log10_vmr"][:])
    if axes is None:
        raise FileNotFoundError(
            f"No line table ({', '.join(species)}) in "
            f"{line_table_path('*', line_dir=line_dir).parent}: "
            "set $ENUMA_DATA_DIR or FitConfig.line_dir to where they are, build them "
            "(enuma.model.linelist.build_line_table), or turn the line corrections off.")
    if not columns:
        raise ValueError("No line of the line tables on the model grid has a peak optical depth "
                         f"of {tau_min} or more: build the tables "
                         "(enuma.model.linelist.build_line_table), lower "
                         "line_strength_tau_min or turn the line corrections off.")
    return ({key: np.concatenate([c[key] for c in columns]) for key in columns[0]},
            reference, *axes)


@jax.jit
def _core_cross_sections(nu_window, nu_center, gamma_l, gamma_g, strength):
    """``(n, n_PT, W)`` float32: the cross sections (cm²) of n lines at every (P, T) node
    over their windows ``nu_window`` ``(n, W)`` (cm⁻¹)."""
    amplitude, profile = _voigt(nu_window[:, None, :], nu_center, gamma_l, gamma_g, strength)
    return (amplitude[..., None] * profile).astype(jnp.float32)


def load_line_tables(species: Sequence[str], model_wave: np.ndarray, p_layers: np.ndarray,
                     mesh: OpacityMesh, *, strength_tau_min: float,
                     shape_tau_min: float | None = None, priors: Priors = Priors(),
                     line_dir: str | None = None, opacity_dir: str | None = None
                     ) -> LineTables:
    """Put on the device the lines a fit corrects.

    Args:
        species: the fit's species, by sorted name.
        model_wave: ``(n_model,)`` the model grid (nm).
        p_layers: ``(n_layers,)`` the layer pressures (Ba).
        mesh: the (P, T) mesh of the opacity grids, which the line tables must share.
        strength_tau_min: the smallest peak optical depth of a line with a strength
            correction; the tables hold no line below their ``tau_min``.
        shape_tau_min: the smallest peak optical depth of a line that also has a width and
            a shift correction, and is computed in every layer; None for no such line.
        priors: its ``line_strength``, ``line_width`` and ``line_shift`` replace the prior
            σ of the line tables, for every species or for those they name.
        line_dir, opacity_dir: where the line tables and the opacity grids are; by default
            ``lines/`` and ``opacities/`` of the data directory.
    """
    model_wave = np.asarray(model_wave)
    nu_grid = NM_PER_CM / model_wave
    columns, reference, p_nodes, t_nodes = _read_line_tables(
        species, model_wave, strength_tau_min, line_dir, opacity_dir)
    if not (p_nodes.shape == mesh.log_p.shape and t_nodes.shape == mesh.t.shape
            and np.allclose(np.log10(p_nodes * BA_PER_PA), mesh.log_p)
            and np.allclose(t_nodes, mesh.t)):
        raise ValueError("The line tables have other (P, T) nodes than the opacity grids; "
                         "rebuild them (enuma.model.linelist.build_line_table).")
    shape_rows = (np.flatnonzero(columns["tau_peak"] >= shape_tau_min)
                  if shape_tau_min is not None else np.zeros(0, np.int64))

    # A line's optical depth falls off like a Lorentzian, τ(d) ~ τ_peak (γ/d)², and a
    # strength correction changes it in proportion.
    half, gamma_ref = columns.pop("half"), columns.pop("gamma_ref")
    reach = np.minimum(WING_CUTOFF, gamma_ref * np.sqrt(
        _WING_CORRECTION * _WING_AIRMASS / _WING_FLOOR * columns["tau_peak"]))
    step = float(np.median(np.diff(np.log(model_wave))))
    extent = np.maximum(half, np.ceil(reach / (columns["nu"] * step)).astype(np.int64))
    # The priors' σ replace the tables' where they are given.
    for s_index, name in enumerate(species):
        rows = columns["species"] == s_index
        for k, correction in enumerate(("strength", "width", "shift")):
            sigma = priors.line_sigma_for(correction, name)
            if sigma is not None:
                columns["prior"][rows, k] = sigma
    lines = CorrectedLines(**columns, extent=extent)

    # The species' mixing ratios at every node (iP n_T + iT), then in every layer; 0 for a
    # species without a line table.
    p, t = np.repeat(p_nodes, t_nodes.size), np.tile(t_nodes, p_nodes.size)
    pressure = np.concatenate([p, np.asarray(p_layers) / BA_PER_PA])      # Pa
    mixing = np.zeros((len(species), pressure.size))
    for s_index, ref in reference.items():
        mixing[s_index] = mixing_ratio(ref, pressure)

    # Every line at every node: its Voigt parameters and its far-wing terms.
    nu_center, gamma_l, gamma_g = _voigt_parameters(lines, p / ATM, t,
                                                    mixing[lines.species, :p.size])
    restored = lines.strength * wing_normalisation(gamma_l)
    lines = lines._replace(wing=np.stack(
        _wing_terms(restored, gamma_l, gamma_g, nu_center - lines.nu[:, None]), axis=1))

    def cores(rows, *, cross_sections=True):
        """The core windows of the lines ``rows``, one entry per window width, with the
        lines' cross sections as the grids hold them unless ``cross_sections`` is False."""
        out = []
        for h in np.unique(half[rows]):
            r = rows[half[rows] == h]
            channels = lines.center[r, None] + np.arange(-h, h + 1)
            cross_section = (_core_cross_sections(nu_grid[channels], nu_center[r], gamma_l[r],
                                                  gamma_g[r], restored[r])
                             if cross_sections else None)
            out.append(CoreWindows(r, channels.astype(np.int32), cross_section))
        return tuple(out)

    def wings(rows):
        """The far wings of the lines ``rows``: the samples beyond their core out to their
        extent, on the grid, in chunks of ``_WING_CHUNK`` from the core outward."""
        rows = rows[extent[rows] > half[rows]]
        c, h, e = lines.center[rows], half[rows], extent[rows]
        start = np.concatenate([np.maximum(c - e, 0), c + h + 1])       # the blue and red wings
        stop = np.concatenate([c - h, np.minimum(c + e + 1, nu_grid.size)])
        line = np.concatenate([rows, rows])
        n_chunks = -(-(stop - start) // _WING_CHUNK)                   # chunks of each run
        run = np.repeat(np.arange(start.size), n_chunks)               # the run of each chunk
        within = np.arange(run.size) - np.repeat(np.cumsum(n_chunks) - n_chunks, n_chunks)
        # From the core outward: the chunks of a blue wing end at its stop, those of a red
        # wing begin at its start, so that only a wing's outermost chunk reaches past it.
        blue = run < rows.size
        first = np.where(blue, stop[run] - _WING_CHUNK * (within + 1),
                         start[run] + _WING_CHUNK * within)
        return WingChunks(line[run].astype(np.int32), first.astype(np.int32))

    every = np.arange(lines.nu.size)
    return jax.device_put(LineTables(
        lines=lines, shape_rows=shape_rows, cores=cores(every), wings=wings(every),
        shape_cores=cores(shape_rows, cross_sections=False), shape_wings=wings(shape_rows),
        self_mixing=mixing[:, p.size:]))


def subset_lines(tables: LineTables, keep_strength: np.ndarray, keep_shape: np.ndarray
                 ) -> LineTables:
    """``tables`` with only the strength corrections ``keep_strength`` ``(n,)`` and the
    width and shift corrections ``keep_shape`` ``(n_w,)`` (booleans), the lines
    renumbered."""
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

    def nonempty(parts):
        """The ``parts`` that hold a line."""
        return tuple(part for part in parts if part.rows.size)

    return jax.device_put(tables._replace(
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
    """The change of the optical depth on the model grid by the line corrections.

    Args:
        tables: the lines.
        nu_grid: ``(n_model,)`` wavenumbers of the model grid (cm⁻¹).
        log_strength, log_width, shift_kms: the line sites.
        weighted_cols: ``(n_species, n_PT)`` the weighted column of each species at every
            node of the opacity grids.
        columns: ``(n_species, n_layers)`` the column of each species in every layer.
        p_centers, t_centers: ``(n_layers,)`` the layer pressures (Ba) and temperatures (K).
        position: where the layers sit in the (P, T) mesh of the opacity grids, which the
            line tables share.

    Returns:
        ``(n_model,)`` Δτ.
    """
    lines = tables.lines
    n_grid = nu_grid.shape[0]
    node_columns = weighted_cols[lines.species]               # (n, n_PT)

    def add_far_wing(tau, chunks, nu_center, c1, c2):
        """``tau`` plus ``c1/d² + c2/d⁴`` over the samples of ``chunks`` within their line's
        extent and on the grid, ``d`` from ``nu_center`` and the coefficients those of each
        chunk's line."""
        r = chunks.rows
        channel = chunks.start[:, None] + jnp.arange(_WING_CHUNK)         # (m, _WING_CHUNK)
        valid = ((jnp.abs(channel - lines.center[r][:, None]) <= lines.extent[r][:, None])
                 & (channel >= 0) & (channel < n_grid))
        d = nu_grid[jnp.clip(channel, 0, n_grid - 1)] - nu_center[r][:, None]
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

    # Every line as the grids hold it, core and far wing, times c = S/S_list − 1; c = −1
    # takes the shape lines out of the grids' optical depth, to be added below as
    # corrected. A core is the node cross sections, float32 as the grids, contracted with
    # the node columns of the line's species.
    c = jnp.expm1(log_strength).at[tables.shape_rows].set(-1.0)
    tau = jnp.zeros(n_grid, nu_grid.dtype)
    for cores in tables.cores:
        cross_section = cores.cross_section
        core = jnp.einsum("np,npw->nw", node_columns[cores.rows].astype(cross_section.dtype),
                          cross_section, precision=MATMUL_PRECISION).astype(nu_grid.dtype)
        tau = tau.at[cores.channels].add(c[cores.rows][:, None] * core)
    A, B, C, D = jnp.einsum("np,nkp->kn", node_columns, lines.wing)
    tau = add_far_wing(tau, tables.wings, lines.nu + D / jnp.maximum(A, 1e-300),
                       c * A / jnp.pi, c * (1.5 * B - C) / jnp.pi)
    if tables.shape_rows.shape[0] == 0:
        return tau

    # The shape lines: the corrected line in every layer, not from the grids' nodes. Their
    # width and shift corrections on every line, 0 on the others.
    on_lines = jnp.zeros(lines.nu.shape[0], nu_grid.dtype)
    strength_ratio = jnp.exp(log_strength)                                  # S / S_list
    width_ratio = jnp.exp(on_lines.at[tables.shape_rows].set(log_width))    # γ / γ_list
    shifts = lines.nu * on_lines.at[tables.shape_rows].set(shift_kms) / C_KMS   # cm⁻¹, red
    p = p_centers / BA_PER_PA                                               # Pa
    x = tables.self_mixing[lines.species]
    nu_center, gamma_0, gamma_g = _voigt_parameters(lines, p / ATM, t_centers, x)   # (n, L)
    _, gamma_l, _ = _voigt_parameters(lines, p / ATM, t_centers, x, scale=width_ratio[:, None])
    # A line's strength in a layer is interpolated between the four nodes about it,
    # linearly in log P and in 1/T: ln S, as the Boltzmann factor is an exponential of 1/T,
    # or S itself for a line that the grid lacks at some node (dropped, or merged into a
    # neighbour).
    corner, f_p, t_lo, t_hi = position
    t = jnp.clip(t_centers, t_lo, t_hi)
    f_t = (1.0 / t - 1.0 / t_lo) / (1.0 / t_hi - 1.0 / t_lo)
    weight = jnp.stack([(1 - f_p) * (1 - f_t), (1 - f_p) * f_t, f_p * (1 - f_t), f_p * f_t])
    strength = lines.strength
    log_s = jnp.einsum("cl,ncl->nl", weight,
                       jnp.log(jnp.where(strength > 0.0, strength, 1.0))[:, corner])
    linear = jnp.einsum("cl,ncl->nl", weight, strength[:, corner])
    column_strength = columns[lines.species] * jnp.where(
        jnp.all(strength > 0.0, axis=1)[:, None], jnp.exp(log_s), linear)   # N S, (n, L)

    for cores in tables.shape_cores:
        r = cores.rows
        amplitude, profile = _voigt(nu_grid[cores.channels][:, None, :],
                                    nu_center[r] - shifts[r][:, None], gamma_l[r], gamma_g[r],
                                    column_strength[r] * wing_normalisation(gamma_l[r]))
        own = jnp.einsum("nl,nlw->nw", amplitude, profile)                  # over the layers
        tau = tau.at[cores.channels].add(strength_ratio[r][:, None] * own)

    # Their far wings: the sums over the layers, the width scaling γ_L whole.
    A, B, C, D = (term.sum(axis=1) for term in _wing_terms(
        column_strength * wing_normalisation(gamma_0), gamma_0, gamma_g,
        nu_center - lines.nu[:, None]))
    tau = add_far_wing(tau, tables.shape_wings, lines.nu + D / jnp.maximum(A, 1e-300) - shifts,
                       strength_ratio * width_ratio * A / jnp.pi,
                       strength_ratio * (1.5 * width_ratio * B - width_ratio ** 3 * C) / jnp.pi)
    return tau
