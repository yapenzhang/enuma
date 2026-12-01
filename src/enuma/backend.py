import logging
import os
from typing import Union

__all__ = [
    "set_device",
    "set_log_level",
]

logger = logging.getLogger("enuma.backend")

_LOG_HANDLER = "enuma"
_THREADS_ENV_VAR = "ENUMA_NUM_THREADS"
_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS")


def _export_thread_limit(n: int):
    # XLA sizes its CPU thread pool from NPROC when the backend initializes;
    # BLAS reads its variables when numpy is first imported.
    os.environ["NPROC"] = str(n)
    for var in _BLAS_THREAD_VARS:
        os.environ.setdefault(var, str(n))


# ENUMA_NUM_THREADS=n, exported before starting Python, caps the CPU threads of XLA
# and of numpy's BLAS (the ``top`` CPU% ceiling is 100*n). Applied before jax/numpy
# are imported so that both limits bind.
if os.environ.get(_THREADS_ENV_VAR):
    _export_thread_limit(int(os.environ[_THREADS_ENV_VAR]))

import jax  # noqa: E402
import numpyro  # noqa: E402

# enuma computes in float64, except the opacity grids and their contraction into the
# optical depth, which stay float32 (enuma.model.forward._optical_depth).
jax.config.update("jax_enable_x64", True)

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
    logger.info("JAX set to run on %s.", device.upper())


def set_log_level(level: Union[str, int] = "INFO"):
    """Set which of enuma's messages are printed: ``"DEBUG"``, ``"INFO"`` (the
    default from import on), ``"WARNING"`` or ``"ERROR"``, or a ``logging`` level.

    The messages go to standard error with the time and the module, through a handler
    of the ``enuma`` logger. They do not reach the root logger's handlers, so a
    ``logging.basicConfig`` of your own neither repeats them nor changes their level.
    """
    package_logger = logging.getLogger("enuma")
    if not any(h.get_name() == _LOG_HANDLER for h in package_logger.handlers):
        handler = logging.StreamHandler()
        handler.set_name(_LOG_HANDLER)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s %(message)s", datefmt="%H:%M:%S"))
        package_logger.addHandler(handler)
        package_logger.propagate = False
    package_logger.setLevel(level.upper() if isinstance(level, str) else level)


# enuma reports its progress unless told otherwise.
set_log_level("INFO")
