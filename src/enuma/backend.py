import logging
import os
from pathlib import Path
from typing import Optional

from enuma._paths import cache_root

__all__ = [
    "enable_compilation_cache",
    "set_device",
    "set_num_threads",
]

_THREADS_ENV_VAR = "ENUMA_NUM_THREADS"
_JAX_CACHE_ENV_VAR = "ENUMA_JAX_CACHE"
_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS")


def _export_thread_limit(n: int):
    # XLA sizes its CPU thread pool from NPROC when the backend initializes;
    # BLAS reads its variables when numpy is first imported.
    os.environ["NPROC"] = str(n)
    for var in _BLAS_THREAD_VARS:
        os.environ.setdefault(var, str(n))


# Applied before jax/numpy are imported so the BLAS limits bind as well.
if os.environ.get(_THREADS_ENV_VAR):
    _export_thread_limit(int(os.environ[_THREADS_ENV_VAR]))

import jax  # noqa: E402
import numpyro  # noqa: E402

# Backend discovery logs a TPU/GPU probe failure at INFO on every CPU-only run.
logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)


def set_device(device: str = "cpu"):
    """Globally configure JAX and NumPyro to use 'cpu' or 'cuda'.

    Must be called BEFORE any JAX arrays are created or compiled.
    """
    device = device.lower()
    if device not in ('cpu', 'cuda'):
        raise ValueError("Device must be 'cpu' or 'cuda'")

    jax.config.update("jax_platform_name", device)
    numpyro.set_platform(device)
    print(f"Configured to use platform: {jax.default_backend().upper()}")


def enable_compilation_cache(path: Optional[str] = None, *, min_compile_time_secs: float = 0.05,
                             max_size_bytes: int = 2 ** 30) -> Optional[str]:
    """Keep the programs JAX compiles on disk, so that a later run (another process) with
    the same shapes loads them instead of compiling them again: the forward model, the
    loss and the weighting functions of a fit, about a second.

    ``path`` defaults to ``$ENUMA_JAX_CACHE``, else ``jax`` in enuma's cache
    (``$ENUMA_CACHE``, else ``~/.cache/enuma``); ``ENUMA_JAX_CACHE=0`` turns the cache
    off. Compiles shorter than ``min_compile_time_secs`` are not kept. With the
    ``filelock`` package installed, the least recently used entries go once the cache
    exceeds ``max_size_bytes``; without it the cache is unbounded (JAX refuses a size
    limit then, and keeps nothing). Programs compiled before the call are not kept.
    Returns the cache directory, or None when off.
    """
    env = os.environ.get(_JAX_CACHE_ENV_VAR, "")
    if env.lower() in ("0", "off", "false", "no"):
        return None
    root = Path(path or env).expanduser() if (path or env) else cache_root(subdir="jax")
    root.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(root))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
    try:
        import filelock  # noqa: F401
    except ImportError:
        pass
    else:
        jax.config.update("jax_compilation_cache_max_size", int(max_size_bytes))
    return str(root)


def set_num_threads(n: int):
    """Cap the number of CPU threads JAX/XLA uses (the ``top`` CPU% ceiling is ``100*n``).

    Must be called BEFORE the first JAX computation; importing ``enuma`` is fine.
    Alternatively export ``ENUMA_NUM_THREADS=n`` before starting Python, which
    also caps numpy's BLAS threads.
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    from jax._src import xla_bridge
    if getattr(xla_bridge, "_backends", None):
        raise RuntimeError(
            "set_num_threads() must be called before the first JAX computation; "
            f"export {_THREADS_ENV_VAR}={n} before starting Python instead.")
    _export_thread_limit(n)
