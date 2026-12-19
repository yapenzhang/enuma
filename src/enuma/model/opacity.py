"""The cross-section grids that pyROX computed, one HDF5 file per species: reading them over
the span of an observation, and their interpolation between the nodes of the (P, T) mesh."""
import itertools
import os
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import NamedTuple

import h5py
import jax.numpy as jnp
import numpy as np
from h5py import h5z
from jax import device_put
from scipy.interpolate import CubicSpline

from enuma._paths import DATA_ENV_VAR, data_root
from enuma.state import ModelContext

__all__ = [
    "OpacityMesh",
    "Opacities",
    "MeshSplines",
    "MeshPosition",
    "mesh_splines",
    "mesh_weights",
    "opacity_path",
    "load_opacities",
    "slice_opacities",
    "opacity_wave_grid",
]

# The grid files hold wavelengths in m, pressures in Pa and log10 of the cross sections in m².
_NM_PER_M = 1e9
_BA_PER_PA = 10.0               # 1 Pa = 10 Ba (dyn/cm²)
_LOG10_CM2_PER_M2 = 4.0         # 1 m² = 1e4 cm²
# Each end of an observation's span moves out by this fraction of its wavelength.
_WAVE_PAD = 0.01


class OpacityMesh(NamedTuple):
    """The (P, T) mesh of the cross-section grids, which every species shares: ascending
    nodes, uniformly spaced in T, not necessarily in P."""

    #: log10 of the pressure nodes (P in Ba = dyn/cm²), ``(n_P,)``.
    log_p: np.ndarray
    #: The temperature nodes (K), ``(n_T,)``.
    t: np.ndarray


class Opacities(NamedTuple):
    """The cross-section grids of the species on one wavelength grid and one (P, T) mesh."""

    #: The cross sections (cm²) of each species, ``(n_P, n_T, n_wave)`` float32, by species.
    grids: dict[str, jnp.ndarray]
    #: Their (P, T) mesh.
    mesh: OpacityMesh
    #: Their wavelengths (nm), ``(n_wave,)``.
    wave: np.ndarray


class MeshSplines(NamedTuple):
    """The not-a-knot cubic splines in log P and in T through the nodes of the (P, T) mesh,
    which interpolate the cross sections between the nodes (:func:`mesh_splines`).

    A spline is linear in the values at the nodes, so it is held as the weight of every
    node: ``c[m, i, j]`` is the coefficient of power ``3 - m`` of the distance from node
    ``i``, in node ``j``'s weight between nodes ``i`` and ``i + 1`` (the coefficients of
    :class:`scipy.interpolate.PPoly`).
    """

    #: The spline in log10 P, ``(4, n_P - 1, n_P)``.
    log_p: np.ndarray
    #: The spline in T, ``(4, n_T - 1, n_T)``.
    t: np.ndarray


class MeshPosition(NamedTuple):
    """Where the layers sit in the (P, T) mesh of the opacity grids, clipped to it."""

    #: The four nodes about each layer, flat indices ``iP·n_T + iT``, ``(4, n_layers)``.
    corners: jnp.ndarray
    #: The weight of the upper pressure node, linear in log P, ``(n_layers,)``.
    frac_p: jnp.ndarray
    #: The temperature node below each layer (K), ``(n_layers,)``.
    t_lo: jnp.ndarray
    #: The temperature node above each layer (K), ``(n_layers,)``.
    t_hi: jnp.ndarray


def mesh_splines(mesh: OpacityMesh) -> MeshSplines:
    """The splines of the (P, T) ``mesh``: the spline through the identity, one column per
    node, is each node's weight."""
    def weights(nodes):
        return CubicSpline(nodes, np.eye(nodes.size), bc_type="not-a-knot").c
    return MeshSplines(weights(mesh.log_p), weights(mesh.t))


def mesh_weights(ctx: ModelContext, p_centers: jnp.ndarray, t_centers: jnp.ndarray
                 ) -> tuple[MeshPosition, tuple[jnp.ndarray, jnp.ndarray]]:
    """Where the layers sit in the (P, T) mesh of the opacity grids, and the weights of the
    mesh's nodes in the layers' cross sections.

    The cross sections are interpolated with the splines ``ctx.opacity_splines``
    (:class:`MeshSplines`): a layer's cross section is the sum of
    ``w_P[iP] · w_T[iT] · σ[iP, iT]`` over the nodes, with the weights ``w_P``
    ``(n_layers, n_P)`` and ``w_T`` ``(n_layers, n_T)`` returned. The position places the
    layers for the line corrections (:func:`~enuma.model.lines.line_optical_depth`).
    """
    log_p_nodes, t_nodes = ctx.opacity_mesh
    n_p, n_t = log_p_nodes.shape[0], t_nodes.shape[0]
    log_p = jnp.clip(jnp.log10(p_centers), log_p_nodes[0], log_p_nodes[-1])

    # Each node's weight is a cubic in the distance from the node below the layer.
    weights = []
    for nodes, spline, x in ((log_p_nodes, ctx.opacity_splines.log_p, log_p),
                             (t_nodes, ctx.opacity_splines.t, t_centers)):
        x = jnp.clip(x, nodes[0], nodes[-1])
        i = jnp.clip(jnp.searchsorted(nodes, x, side="right") - 1, 0, nodes.shape[0] - 2)
        dx = (x - nodes[i])[:, None]
        c3, c2, c1, c0 = spline[:, i]                               # each (n_layers, n)
        weights.append(((c3 * dx + c2) * dx + c1) * dx + c0)

    # Pressure nodes may be non-uniform (searched); temperature nodes are uniform.
    idx_p = jnp.clip(jnp.searchsorted(log_p_nodes, log_p, side="right") - 1, 0, n_p - 2)
    coord_t = jnp.clip((t_centers - t_nodes[0]) / (t_nodes[1] - t_nodes[0]), 0.0, n_t - 1.0)
    idx_t = jnp.minimum(jnp.floor(coord_t).astype(jnp.int32), n_t - 2)
    frac_p = (log_p - log_p_nodes[idx_p]) / (log_p_nodes[idx_p + 1] - log_p_nodes[idx_p])
    corners = jnp.array([
        idx_p * n_t + idx_t, idx_p * n_t + idx_t + 1,
        (idx_p + 1) * n_t + idx_t, (idx_p + 1) * n_t + idx_t + 1,
    ])
    position = MeshPosition(corners, frac_p, t_nodes[idx_t], t_nodes[idx_t + 1])
    return position, tuple(weights)


def opacity_path(species: str, *, opacity_dir: str | None = None) -> Path:
    """The cross-section grid of ``species``, ``<opacity_dir>/<species>.hdf5``; by default
    in ``opacities/`` of the data directory."""
    return (Path(opacity_dir) if opacity_dir else data_root() / "opacities") / f"{species}.hdf5"


def _decode_threads() -> int:
    """Threads that decompress the grids' chunks: ``$NPROC`` when it is set, else one per
    CPU."""
    return max(1, int(os.environ.get("NPROC") or os.cpu_count() or 1))


def _read_rows(dataset: h5py.Dataset, start: int, stop: int, pool: ThreadPoolExecutor,
               put: Callable[[np.ndarray, tuple[int, ...], int], None]) -> None:
    """Hand the rows ``start:stop`` (first axis) of ``dataset`` to ``put(block, corner,
    row)``, block by block: ``block`` the rows of one chunk, ``corner`` the chunk's first
    index along the other axes, and ``row`` its first row counted from ``start``.

    h5py decompresses on one thread. A chunked dataset whose only filter is deflate is
    read here as raw chunks instead, which ``pool`` decompresses and hands to ``put`` in
    parallel (zlib and NumPy release the GIL), so ``put`` must write every block to its
    own place. Any other layout, or a chunk h5py cannot hand over raw, is read by h5py in
    one block.
    """
    chunks, shape, dtype = dataset.chunks, dataset.shape, dataset.dtype
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    if chunks is None or filters not in ([], [h5z.FILTER_DEFLATE]) or dtype.kind != "f":
        put(dataset[start:stop], (0,) * (len(shape) - 1), 0)
        return

    def decode(mask, raw, corner):
        # Bit 0 of the mask marks a chunk stored as it is, the filter skipped.
        block = np.frombuffer(raw if mask & 1 or not filters else zlib.decompress(raw),
                              dtype).reshape(chunks)
        lo, hi = max(start, corner[0]) - corner[0], min(stop, corner[0] + chunks[0]) - corner[0]
        # A chunk past the end of an axis is stored whole.
        inner = tuple(slice(0, min(c, n - k)) for c, n, k in zip(chunks[1:], shape[1:], corner[1:]))
        put(block[(slice(lo, hi),) + inner], corner[1:], corner[0] + lo - start)

    futures = []
    try:
        for corner in itertools.product(range(start - start % chunks[0], stop, chunks[0]),
                                        *(range(0, n, c) for n, c in zip(shape[1:], chunks[1:]))):
            futures.append(pool.submit(decode, *dataset.id.read_direct_chunk(corner), corner))
    except Exception:
        # Such as a chunk never written, which h5py reads as the fill value.
        wait(futures)
        put(dataset[start:stop], (0,) * (len(shape) - 1), 0)
        return
    for future in futures:
        future.result()


def _read_all(dataset: h5py.Dataset, pool: ThreadPoolExecutor) -> np.ndarray:
    """``dataset[:]``, its chunks decompressed in ``pool``."""
    out = np.empty(dataset.shape, dataset.dtype)

    def put(block, corner, row):
        out[(slice(row, row + block.shape[0]),)
            + tuple(slice(k, k + n) for k, n in zip(corner, block.shape[1:]))] = block

    _read_rows(dataset, 0, dataset.shape[0], pool, put)
    return out


def _load_grid(path: Path, wave_min: float, wave_max: float, pool: ThreadPoolExecutor
               ) -> tuple[jnp.ndarray, OpacityMesh, np.ndarray]:
    """The grid in the file ``path`` over ``[wave_min, wave_max]`` (nm), as ``(cross
    sections, mesh, wavelengths)``: the cross sections ``(n_P, n_T, n_wave)`` float32 in
    cm². Only that span is read, its chunks decompressed in ``pool``."""
    with h5py.File(path, "r") as f:
        t_nodes = f["T"][:]
        p_nodes = f["P"][:] * _BA_PER_PA
        wave = _read_all(f["wave"], pool) * _NM_PER_M
        lo = int(np.searchsorted(wave, wave_min))
        hi = int(np.searchsorted(wave, wave_max, side="right"))
        if lo >= hi:
            raise ValueError(f"No opacity data in {path} over {wave_min}-{wave_max} nm.")

        # The file's log10 σ (n_wave, n_P, n_T), chunk by chunk, into σ (n_P, n_T, n_wave)
        # in cm², float32. The power is taken in float64 and rounded once: an exponent of
        # −18 to −37 rounded to float32 first would put 2–4e-6 of relative error in σ,
        # against 6e-8 for the rounding.
        log_xsec = f["log10(xsec)"]
        xsec = np.empty(log_xsec.shape[1:] + (hi - lo,), np.float32)

        def put(block, corner, row):
            (p, t), (n_wave, n_p, n_t) = corner, block.shape
            np.power(10.0, block.transpose(1, 2, 0) + _LOG10_CM2_PER_M2,
                     out=xsec[p:p + n_p, t:t + n_t, row:row + n_wave])

        _read_rows(log_xsec, lo, hi, pool, put)

    # The pressure nodes need not be uniform, but must ascend for the lookup.
    if np.any(np.diff(p_nodes) < 0):
        order = np.argsort(p_nodes)
        p_nodes, xsec = p_nodes[order], xsec[order]
    if not np.allclose(np.diff(t_nodes), t_nodes[1] - t_nodes[0]):
        raise ValueError(f"The temperature nodes of {path} are not uniformly spaced.")
    mesh = OpacityMesh(np.log10(p_nodes), np.asarray(t_nodes, np.float64))
    # On the CPU the device array aliases the float32 buffer rather than copying it.
    return device_put(xsec), mesh, wave[lo:hi]


def _padded_span(obs_wave: np.ndarray) -> tuple[float, float]:
    """The span (nm) of the observed wavelengths ``(n_orders, n_pixels)``, from the first
    pixel to the last, widened by ``_WAVE_PAD`` of each end."""
    return (float(obs_wave[0, 0]) * (1.0 - _WAVE_PAD),
            float(obs_wave[-1, -1]) * (1.0 + _WAVE_PAD))


def load_opacities(species: Sequence[str], *obs_waves: np.ndarray,
                   opacity_dir: str | None = None) -> Opacities:
    """The cross-section grids of ``species`` over the span of one or several observed
    wavelength grids ``(n_orders, n_pixels)`` (nm), such as the nights of a joint fit,
    which then share one set. The species must share one wavelength grid and one (P, T)
    mesh."""
    lo, hi = zip(*(_padded_span(w) for w in obs_waves))
    wave_min, wave_max = min(lo), max(hi)
    grids, mesh, wave = {}, None, None
    with ThreadPoolExecutor(_decode_threads()) as pool:
        for name in species:
            path = opacity_path(name, opacity_dir=opacity_dir)
            if not path.exists():
                raise FileNotFoundError(
                    f"Opacity grid for '{name}' not found at {path}. "
                    f"Set ${DATA_ENV_VAR} or FitConfig.opacity_dir to the data directory.")
            grid, grid_mesh, grid_wave = _load_grid(path, wave_min, wave_max, pool)
            if wave is None:
                mesh, wave = grid_mesh, grid_wave
            elif not (grid_wave.shape == wave.shape and np.allclose(grid_wave, wave, atol=1e-5)):
                raise ValueError(f"The wavelength grid of {name} differs from that of "
                                 f"{species[0]}.")
            elif not all(a.shape == b.shape and np.allclose(a, b)
                         for a, b in zip(grid_mesh, mesh)):
                raise ValueError(f"The (P, T) mesh of {name} differs from that of "
                                 f"{species[0]}.")
            grids[name] = grid
    return Opacities(grids, mesh, wave)


def slice_opacities(opacities: Opacities, obs_wave: np.ndarray) -> Opacities:
    """``opacities`` (:func:`load_opacities`) over the span of the observed wavelengths
    ``obs_wave`` (nm) alone."""
    w_lo, w_hi = _padded_span(obs_wave)
    i0 = int(np.searchsorted(opacities.wave, w_lo))
    i1 = int(np.searchsorted(opacities.wave, w_hi, side="right"))
    if i0 >= i1:
        raise ValueError(f"No prebuilt opacity data in range {w_lo:.3f}-{w_hi:.3f} nm.")
    grids = {s: g[..., i0:i1] for s, g in opacities.grids.items()}
    return Opacities(grids, opacities.mesh, opacities.wave[i0:i1])


def opacity_wave_grid(species: Sequence[str], *, opacity_dir: str | None = None) -> np.ndarray:
    """The wavelengths (nm) of the cross-section grids, read from the first species' grid
    found, without its cross sections."""
    for name in species:
        path = opacity_path(name, opacity_dir=opacity_dir)
        if path.exists():
            with h5py.File(path, "r") as f, ThreadPoolExecutor(_decode_threads()) as pool:
                return _read_all(f["wave"], pool) * _NM_PER_M
    raise FileNotFoundError(f"No opacity grid for {list(species)} "
                            f"({opacity_path('<species>', opacity_dir=opacity_dir)}). "
                            f"Set ${DATA_ENV_VAR} or FitConfig.opacity_dir to the data "
                            "directory.")
