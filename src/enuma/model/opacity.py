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

from enuma._paths import ENV_VAR, data_root

__all__ = [
    "OpacityGridInfo",
    "MeshSplines",
    "mesh_splines",
    "MeshPosition",
    "opacity_path",
    "load_pyrox_opacity",
    "get_opacities",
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
    pool: Optional[ThreadPoolExecutor] = None,
) -> Tuple[jnp.ndarray, OpacityGridInfo, jnp.ndarray]:
    """Load one pyROX opacity grid, slicing the wavelength axis on disk.

    The compressed chunks are decompressed in parallel (:func:`_read_rows`), in ``pool``
    when given, as :func:`get_opacities` shares one between the species.
    """
    if pool is None:
        with ThreadPoolExecutor(_decode_threads()) as pool:
            return load_pyrox_opacity(filepath, species_name, wave_min, wave_max, pool=pool)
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
                    f"Set ${ENV_VAR} or FitConfig.opacity_dir to the data directory.")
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
                            f"Set ${ENV_VAR} or FitConfig.opacity_dir to the data directory.")
