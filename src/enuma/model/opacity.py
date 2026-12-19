import itertools
import logging
import os
import zlib
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Tuple

import h5py
import jax.numpy as jnp
import numpy as np
from h5py import h5z
from jax import device_put
from scipy.interpolate import CubicSpline

from enuma._paths import DATA_ENV_VAR, data_root
from enuma.config import FitConfig
from enuma.state import ModelContext

__all__ = [
    "OpacityGridInfo",
    "MeshSplines",
    "mesh_splines",
    "MeshPosition",
    "mesh_weights",
    "opacity_path",
    "load_pyrox_opacity",
    "get_opacities",
    "load_opacities",
    "opacities_for",
    "opacity_wave_grid",
]

logger = logging.getLogger("enuma.model.opacity")


class OpacityGridInfo(NamedTuple):
    """The (P, T) mesh of the cross-section grids, which every species shares.

    The mesh is uniform in T but may be non-uniform in pressure; the forward model
    locates each layer in it to interpolate the cross sections.
    """
    logP_nodes: np.ndarray   # (N_P,) ascending log10 P [dyne/cm^2]
    T_nodes: np.ndarray      # (N_T,) ascending, uniformly spaced T [K]


class MeshSplines(NamedTuple):
    """The not-a-knot cubic splines through the nodes of the (P, T) mesh, in log P and in
    T, that interpolate the cross sections between the nodes (:func:`mesh_splines`).

    A spline is linear in the values at the nodes, so it is held as the weight of every
    node: ``c[m, i, j]`` is the coefficient of power ``3 - m`` of the distance from node
    ``i``, in node ``j``'s weight between nodes ``i`` and ``i + 1`` (the coefficients of
    :class:`scipy.interpolate.PPoly`).
    """
    log_p: np.ndarray        # (4, N_P - 1, N_P) in log10 P
    t: np.ndarray            # (4, N_T - 1, N_T) in T


def mesh_splines(mesh: OpacityGridInfo) -> MeshSplines:
    """The splines of the (P, T) ``mesh`` (:class:`MeshSplines`): the spline through the
    identity, one column per node, is each node's weight."""
    def weights(nodes):
        return CubicSpline(nodes, np.eye(nodes.size), bc_type="not-a-knot").c
    return MeshSplines(weights(mesh.logP_nodes), weights(mesh.T_nodes))


class MeshPosition(NamedTuple):
    """Where the layers sit in the (P, T) mesh of the opacity grids, clipped to it."""
    corners: jnp.ndarray     # (4, L) the nodes about each layer, flat indices iP·N_T + iT
    frac_p: jnp.ndarray      # (L,) weight of the upper pressure node, linear in log P
    t_lo: jnp.ndarray        # (L,) the temperature node below the layer [K]
    t_hi: jnp.ndarray        # (L,) the temperature node above it [K]


def _spline_weights(nodes: jnp.ndarray, spline: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """The weights ``(len(x), n)`` of the ``n`` nodes in a cubic spline through them, at
    ``x`` clipped to the nodes: each node's weight is a cubic in the distance from the
    node below ``x``, of coefficients ``spline[:, i]``
    (:class:`~enuma.model.opacity.MeshSplines`)."""
    x = jnp.clip(x, nodes[0], nodes[-1])
    i = jnp.clip(jnp.searchsorted(nodes, x, side="right") - 1, 0, nodes.shape[0] - 2)
    dx = (x - nodes[i])[:, None]
    c3, c2, c1, c0 = spline[:, i]                               # each (len(x), n)
    return ((c3 * dx + c2) * dx + c1) * dx + c0


def mesh_weights(ctx: ModelContext, p_centers: jnp.ndarray, t_centers: jnp.ndarray
                 ) -> Tuple[MeshPosition, Tuple[jnp.ndarray, jnp.ndarray]]:
    """Where every layer sits in the (P, T) mesh of the opacity grids, and the weights of
    the mesh's nodes in its cross sections.

    The cross sections are interpolated with not-a-knot cubic splines in log P and in T
    (:func:`~enuma.model.opacity.mesh_splines`): a layer's cross section is the sum of
    ``w_P[iP] · w_T[iT] · σ[iP, iT]`` over the nodes, with the weights ``w_P``
    ``(n_layers, n_P)`` and ``w_T`` ``(n_layers, n_T)`` returned. The position, the four
    nodes about each layer (:class:`~enuma.model.opacity.MeshPosition`), places the
    layers for the line corrections (:func:`enuma.model.lines.line_optical_depth`).
    """
    log_p_nodes, t_nodes = ctx.opacity_mesh
    n_P, n_T = log_p_nodes.shape[0], t_nodes.shape[0]
    log_p = jnp.clip(jnp.log10(p_centers), log_p_nodes[0], log_p_nodes[-1])
    weights = (_spline_weights(log_p_nodes, ctx.opacity_splines.log_p, log_p),
               _spline_weights(t_nodes, ctx.opacity_splines.t, t_centers))

    # Pressure nodes may be non-uniform (searched); temperature nodes are uniform.
    idx_P = jnp.clip(jnp.searchsorted(log_p_nodes, log_p, side="right") - 1, 0, n_P - 2)
    coord_T = jnp.clip((t_centers - t_nodes[0]) / (t_nodes[1] - t_nodes[0]), 0.0, n_T - 1.0)
    idx_T = jnp.minimum(jnp.floor(coord_T).astype(jnp.int32), n_T - 2)
    frac_P = (log_p - log_p_nodes[idx_P]) / (log_p_nodes[idx_P + 1] - log_p_nodes[idx_P])
    corner_idx = jnp.array([
        idx_P * n_T + idx_T, idx_P * n_T + idx_T + 1,
        (idx_P + 1) * n_T + idx_T, (idx_P + 1) * n_T + idx_T + 1,
    ])
    position = MeshPosition(corner_idx, frac_P, t_nodes[idx_T], t_nodes[idx_T + 1])
    return position, weights


def opacity_path(species: str, opacity_dir: Optional[str] = None) -> Path:
    """The opacity grid of ``species``, ``<opacity_dir>/<species>.hdf5``; by default in
    ``opacities/`` of the data directory."""
    return (Path(opacity_dir) if opacity_dir else data_root() / "opacities") / f"{species}.hdf5"


def _decode_threads() -> int:
    """Threads that decompress opacity chunks: ``$NPROC`` when it is set, else one per
    CPU."""
    return max(1, int(os.environ.get("NPROC") or os.cpu_count() or 1))


def _read_rows(dataset: h5py.Dataset, start: int, stop: int, pool: ThreadPoolExecutor,
               put: Callable[[np.ndarray, Tuple[int, ...], int], None]) -> None:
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
    """``dataset[:]``, its chunks decompressed in ``pool`` (:func:`_read_rows`)."""
    out = np.empty(dataset.shape, dataset.dtype)

    def put(block, corner, row):
        out[(slice(row, row + block.shape[0]),)
            + tuple(slice(k, k + n) for k, n in zip(corner, block.shape[1:]))] = block

    _read_rows(dataset, 0, dataset.shape[0], pool, put)
    return out


def load_pyrox_opacity(
    filepath: str,
    species_name: str,
    wave_min: float = None,
    wave_max: float = None,
    *,
    pool: ThreadPoolExecutor,
) -> Tuple[jnp.ndarray, OpacityGridInfo, jnp.ndarray]:
    """Load one pyROX opacity grid, slicing the wavelength axis on disk.

    The compressed chunks are decompressed in parallel (:func:`_read_rows`), in ``pool``,
    as :func:`get_opacities` shares one between the species.
    """
    with h5py.File(filepath, 'r') as f:
        T_grid = f['T'][:]
        P_grid = f['P'][:] * 10.0          # Pa -> dyne/cm^2
        wave_grid_full = _read_all(f['wave'], pool) * 1e9  # m -> nm (1D, small; load fully)

        # Slice the (N_lambda, N_P, N_T) cross-section on disk so only the
        # requested wavelength chunk is read into RAM.
        idx_start, idx_end = 0, wave_grid_full.size
        if wave_min is not None and wave_max is not None:
            idx_start = int(np.searchsorted(wave_grid_full, wave_min))
            idx_end = int(np.searchsorted(wave_grid_full, wave_max, side='right'))
            if idx_start >= idx_end:
                raise ValueError(f"No opacity data in range {wave_min}-{wave_max} nm")
        wave_grid = wave_grid_full[idx_start:idx_end]

        # (N_lambda, N_P, N_T) -> (N_P, N_T, N_lambda), then to linear cgs in float32,
        # chunk by chunk. +4 converts log10 sigma from SI (m²) to cgs (cm²). The power is
        # taken in float64 and rounded once: an exponent of −18 to −37 rounded to float32
        # first would put 2–4e-6 of relative error in sigma, against 6e-8 for the rounding.
        xsec = f['log10(xsec)']
        sigma_linear_cgs = np.empty(xsec.shape[1:] + (idx_end - idx_start,), np.float32)

        def put(block, corner, row):
            (p, t), (n_lambda, n_p, n_t) = corner, block.shape
            np.power(10.0, block.transpose(1, 2, 0) + 4.0,
                     out=sigma_linear_cgs[p:p + n_p, t:t + n_t, row:row + n_lambda])

        _read_rows(xsec, idx_start, idx_end, pool, put)

    # Pressure nodes may be non-uniform but must be ascending for the lookup.
    if np.any(np.diff(P_grid) < 0):
        p_order = np.argsort(P_grid)
        P_grid, sigma_linear_cgs = P_grid[p_order], sigma_linear_cgs[p_order]

    if not np.allclose(np.diff(T_grid), T_grid[1] - T_grid[0]):
        raise ValueError(f"Temperature grid of {species_name} is not uniformly spaced.")

    grid_info = OpacityGridInfo(logP_nodes=np.log10(P_grid),
                                T_nodes=np.asarray(T_grid, np.float64))

    # On the CPU the array aliases the float32 buffer rather than copying it.
    grid_values = device_put(sigma_linear_cgs)
    return grid_values, grid_info, wave_grid


def get_opacities(species_list: list, wave_range: tuple, opacity_dir: Optional[str] = None
                  ) -> Tuple[Dict[str, jnp.ndarray], OpacityGridInfo, np.ndarray]:
    """Load several species and verify they share one wavelength grid and one (P, T)
    mesh. Returns ``({species: grid_values}, mesh, common_wave_grid)``.
    """
    opacity_grids = {}
    common_wave_grid = common_info = None
    with ThreadPoolExecutor(_decode_threads()) as pool:
        for species in species_list:
            path = opacity_path(species, opacity_dir)
            if not path.exists():
                raise FileNotFoundError(
                    f"Opacity grid for '{species}' not found at {path}. "
                    f"Set ${DATA_ENV_VAR} or FitConfig.opacity_dir to the data directory.")
            try:
                grid, info, wave = load_pyrox_opacity(str(path), species, *wave_range, pool=pool)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", species, exc)
                continue

            if common_wave_grid is None:
                common_wave_grid, common_info = wave, info
            elif not (wave.shape == common_wave_grid.shape
                      and np.allclose(wave, common_wave_grid, atol=1e-5)):
                raise ValueError(f"Wavelength grid for {species} does not match previous species!")
            # forward_model uses one (P, T) mesh for all species.
            elif not all(a.shape == b.shape and np.allclose(a, b)
                         for a, b in zip(info, common_info)):
                raise ValueError(f"(P, T) grid for {species} does not match previous species!")
            opacity_grids[species] = grid

    return opacity_grids, common_info, common_wave_grid


def _opacity_wave_range(obs_wave) -> Tuple[float, float]:
    """Padded (min, max) wavelength span to load opacities over."""
    OPACITY_WAVE_PAD_FRAC = 0.01
    return (float(obs_wave[0, 0]) * (1.0 - OPACITY_WAVE_PAD_FRAC),
            float(obs_wave[-1, -1]) * (1.0 + OPACITY_WAVE_PAD_FRAC))


def load_opacities(fit_config: FitConfig, *obs_waves) -> Tuple[dict, OpacityGridInfo, np.ndarray]:
    """The opacity grids over the padded span of an observed wavelength grid, or of
    several, such as the nights of :func:`~enuma.inference.fit.fit_nights`, which
    then share one set: ``({species: grid}, mesh, wave)``, as
    :func:`~enuma.model.opacity.get_opacities` returns them."""
    lo, hi = zip(*(_opacity_wave_range(w) for w in obs_waves))
    return get_opacities(list(fit_config.species), (min(lo), max(hi)),
                         opacity_dir=fit_config.opacity_dir)


def _slice_opacities(opacities: Tuple[dict, OpacityGridInfo, np.ndarray],
                     wave_range: Tuple[float, float]) -> Tuple[dict, OpacityGridInfo, np.ndarray]:
    """Slice prebuilt opacity grids (from :func:`load_opacities`) to ``wave_range``.
    """
    full_grids, mesh, full_wave = opacities
    w_lo, w_hi = wave_range
    i0 = int(np.searchsorted(full_wave, w_lo))
    i1 = int(np.searchsorted(full_wave, w_hi, side="right"))
    if i0 >= i1:
        raise ValueError(f"No prebuilt opacity data in range {w_lo:.3f}-{w_hi:.3f} nm.")
    sub_wave = full_wave[i0:i1]
    sub_grids = {s: g[..., i0:i1] for s, g in full_grids.items()}
    return sub_grids, mesh, sub_wave


def opacities_for(opacities: Tuple[dict, OpacityGridInfo, np.ndarray],
                  obs_wave) -> Tuple[dict, OpacityGridInfo, np.ndarray]:
    """The grids of :func:`load_opacities` over the padded span of ``obs_wave``, the
    model grid of :func:`~enuma.model.setup.setup_model`."""
    return _slice_opacities(opacities, _opacity_wave_range(obs_wave))


def opacity_wave_grid(species_list: list, opacity_dir: Optional[str] = None) -> np.ndarray:
    """The opacity grids' wavelength grid (nm), read from the first species file
    found without loading its cross-sections."""
    for species in species_list:
        path = opacity_path(species, opacity_dir)
        if path.exists():
            with h5py.File(path, "r") as f, ThreadPoolExecutor(_decode_threads()) as pool:
                return _read_all(f["wave"], pool) * 1e9   # m -> nm
    raise FileNotFoundError(f"No opacity grid for {list(species_list)} "
                            f"({opacity_path('<species>', opacity_dir)}). "
                            f"Set ${DATA_ENV_VAR} or FitConfig.opacity_dir to the data "
                            "directory.")
