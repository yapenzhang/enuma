"""JAX settings (float64, matmul precision, device placement) and enuma's log output."""

import logging

import jax
import jax.numpy as jnp

__all__ = [
    "MATMUL_PRECISION",
    "on_device",
    "set_device",
    "set_log_level",
]

logger = logging.getLogger(__name__)

# enuma computes in float64, except the opacity grids and their contraction into the
# optical depth, which stay float32.
jax.config.update("jax_enable_x64", True)

# Backend discovery logs a TPU/GPU probe failure at INFO on every CPU-only run.
logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)

#: Precision of the float32 matmuls of the optical depth, the operands' full precision.
#: JAX's GPU default (TF32 on Ampere, ~3 significant digits) roughens the loss surface
#: enough to stall the fit; on the CPU, and for float64 operands, it changes nothing.
MATMUL_PRECISION = "highest"

# The name of the handler set_log_level gives the "enuma" logger.
_LOG_HANDLER = "enuma"


def on_device(tree):
    """A copy of ``tree``, an array or a pytree of arrays, committed to the first JAX
    device; it shares no memory with a NumPy input."""
    return jax.device_put(jax.tree.map(jnp.asarray, tree), jax.devices()[0])


def set_device(device: str = "cpu") -> None:
    """Run JAX on ``"cpu"`` or ``"cuda"``; call it before any JAX array is created."""
    device = device.lower()
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda'; got {device!r}.")
    jax.config.update("jax_platforms", device)
    logger.info("JAX set to run on %s.", device.upper())


def set_log_level(level: str | int = "INFO") -> None:
    """Set which of enuma's messages are printed: ``"DEBUG"``, ``"INFO"`` (the default),
    ``"WARNING"`` or ``"ERROR"``, or a ``logging`` level.

    The messages go to standard error with the time and the module, through a handler of
    the ``enuma`` logger. They do not reach the root logger's handlers, so a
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
