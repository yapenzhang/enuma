"""AutoDelta SVI optimisation runner.

``run_svi`` drives a NumPyro generative model (the unified ``telluric_model``) with
an AutoDelta guide + Adam, with optional windowed-loss early stopping. It is
deliberately model-agnostic: it takes the model and its full positional argument
tuple, so the same runner serves the single-exposure and time-series fits.
"""

import logging
import sys
from typing import Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import optax
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta
from numpyro.infer.initialization import init_to_value
from tqdm import tqdm

__all__ = [
    "run_svi",
]

logger = logging.getLogger("enuma.inference.optimizer")

# Every convergence stall divides all steps by this, down to _MIN_STEP_FACTOR of
# their starting size. Once Adam's second moments forget the large early gradients,
# a fixed step leaves the parameters oscillating about the optimum.
_STALL_STEP_CUT = 3.0
_MIN_STEP_FACTOR = 0.1


def _strip_auto_loc(sites: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Drop the ``_auto_loc`` suffix NumPyro's AutoDelta appends to guide sites.

    Applied once, at the SVI boundary (here), so every downstream consumer — the
    params bridge, plotting — sees plain site names.
    """
    return {(k[:-len("_auto_loc")] if k.endswith("_auto_loc") else k): v
            for k, v in sites.items()}


def _is_static(value) -> bool:
    """Hashable model inputs (configs, layouts, name tuples, ``None``) are
    compile-time constants of the SVI step; arrays, and containers of them, are
    traced."""
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _svi_step(svi: SVI, model_kwargs: dict):
    """The jitted SVI update ``step(state, inputs)``, and the ``inputs`` to call it
    with: the model's array inputs (context, data, pinned sites).

    These go in as arguments rather than closed over. ``jax.jit`` embeds closed-over
    arrays in the program as constants, and XLA then evaluates at compile time
    whatever depends on them alone, such as the rotational broadening of the
    stellar template when vsini is pinned, which is slow to fold.
    """
    static = {k: v for k, v in model_kwargs.items() if _is_static(v)}
    inputs = {k: v for k, v in model_kwargs.items() if k not in static}

    @jax.jit
    def step(state, inputs):
        return svi.update(state, **static, **inputs)

    return step, inputs


class _StepFactor(NamedTuple):
    """Optimiser state: the factor every step is multiplied by."""
    factor: jnp.ndarray


def _scale_steps(scales: Dict[str, jnp.ndarray]) -> optax.GradientTransformation:
    """Multiply each guide site's update by its entry of ``scales`` (1 for the others)
    and all of them by the factor in the state, which the run cuts on stalls."""
    def init(params):
        return _StepFactor(jnp.ones((), jnp.float32))

    def update(updates, state, params=None):
        return {k: u * state.factor * scales.get(k, 1.0) for k, u in updates.items()}, state

    return optax.GradientTransformation(init, update)


def _with_step_factor(svi_state, factor: float):
    """``svi_state`` with the step factor of :func:`_scale_steps` set to ``factor``, on
    the device of the old one: an uncommitted array would recompile the SVI step."""
    i, (params, (adam_state, old)) = svi_state.optim_state
    new = jax.device_put(np.float32(factor), old.factor.sharding)
    return svi_state._replace(optim_state=(i, (params, (adam_state, _StepFactor(new)))))


class _ConvergenceTracker:
    """Windowed-loss plateau detector for SVI early stopping.

    Every ``check_every`` steps it compares the mean loss of the last window with
    the previous window's; once the relative improvement stays below ``ftol`` for
    ``patience`` consecutive windows (and at least ``min_steps`` have run),
    :meth:`should_stop` returns True. ``ftol <= 0`` disables it (it never stops).
    The knobs come straight from the ``convergence_*`` fields of
    :class:`enuma.config.FitConfig`.

    ``stalled`` tells whether the window just checked was such a stall; with
    ``ftol <= 0``, whether its mean loss failed to improve at all.
    """

    def __init__(self, ftol: float, patience: int, check_every: int, min_steps: int):
        self.enabled = ftol > 0
        self.ftol = ftol
        self.patience = patience
        self.check_every = check_every
        self.min_steps = min_steps
        self.stalled = False
        self._prev_window: Optional[float] = None
        self._stall = 0

    def should_stop(self, step: int, losses: List[float]) -> bool:
        """Call once per (0-based) step; True when the plateau criterion is met."""
        self.stalled = False
        if step + 1 < self.min_steps or (step + 1) % self.check_every != 0:
            return False
        window = float(np.mean(losses[-self.check_every:]))
        stop = False
        if self._prev_window is not None:
            rel = (self._prev_window - window) / (abs(window) + 1e-12)
            self.stalled = rel < self.ftol if self.enabled else rel <= 0.0
            self._stall = self._stall + 1 if self.stalled else 0
            stop = self.enabled and self._stall >= self.patience
        self._prev_window = window
        return stop


def run_svi(model,
            model_kwargs,
            *,
            init_values: Optional[Dict[str, jnp.ndarray]] = None,
            max_steps: int = 1000,
            learning_rate: float = 3e-3,
            convergence_ftol: float = 0.0,
            convergence_patience: int = 5,
            convergence_check_every: int = 50,
            convergence_min_steps: int = 200,
            step_scale: Optional[Dict[str, jnp.ndarray]] = None,
            print_freq: int = 50,
            rng_seed: int = 42) -> Tuple[Dict[str, jnp.ndarray], List[float],
                                         Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Run AutoDelta SVI on ``model``; return (optimised site dict, loss history,
    param history). Site keys are returned with AutoDelta's ``_auto_loc`` suffix
    already stripped, so the result feeds :func:`enuma.state.sites_to_params`
    directly.

    ``max_steps`` is the maximum number of Adam steps. When ``convergence_ftol > 0``
    optimisation stops early once the windowed-loss plateau criterion is met (the
    ``convergence_*`` knobs; see :class:`enuma.config.FitConfig`); otherwise it
    always runs the full ``max_steps``. Each stall of that criterion also divides
    every step by ``_STALL_STEP_CUT``, down to ``_MIN_STEP_FACTOR`` of its starting
    size; with ``convergence_ftol <= 0`` a window that does not improve counts as one.

    ``step_scale`` multiplies the learning rate per site, ``{site_name: array
    broadcastable to the site}`` (:func:`enuma.inference.sites.step_scales`).

    The param history is ``(recorded_steps, {site_name: trace})`` where each
    trace has shape ``(n_recorded, *param_shape)``; it feeds the convergence plot.
    """
    init_values = init_values or {}

    guide = AutoDelta(model, init_loc_fn=init_to_value(values=init_values))
    scales = {f"{k}_auto_loc": jnp.asarray(v, jnp.float32) for k, v in (step_scale or {}).items()}
    optimizer = numpyro.optim.optax_to_numpyro(
        optax.chain(optax.adam(learning_rate), _scale_steps(scales)))
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    # Committed to the device like the data (``fit._load_observation``), so that the
    # state the first step returns matches the one it was called with: otherwise the
    # second step compiles the SVI step again.
    svi_state = jax.device_put(svi.init(jax.random.PRNGKey(rng_seed), **model_kwargs),
                               jax.devices()[0])
    step, inputs = _svi_step(svi, model_kwargs)

    losses: List[float] = []
    # Snapshot the MAP point every ~max_steps/200 iterations for the convergence
    # plot (flat trace = converged; a trace that keeps drifting flags a
    # poorly-constrained direction). get_params just unpacks the optimiser state.
    trace_every = max(1, max_steps // 200)
    rec_steps: List[int] = []
    snaps: List[Dict[str, np.ndarray]] = []

    def snapshot(i):
        rec_steps.append(i)
        snaps.append({k: np.asarray(v)
                      for k, v in _strip_auto_loc(svi.get_params(svi_state)).items()})

    tracker = _ConvergenceTracker(convergence_ftol, convergence_patience,
                                  convergence_check_every, convergence_min_steps)
    step_factor = 1.0

    logger.info("NumPyro SVI optimisation (max %d steps%s)...", max_steps,
                ", adaptive stop" if tracker.enabled else "")
    # The bar redraws in place with '\r', which is only meaningful on a terminal;
    # when stderr is redirected to a file (e.g. a batch job log) it would dump
    # every redraw as clutter, so disable it there.
    with tqdm(total=max_steps, disable=not sys.stderr.isatty()) as pbar:
        for i in range(max_steps):
            svi_state, loss = step(svi_state, inputs)
            losses.append(float(loss))
            last = (i == max_steps - 1)
            if i % trace_every == 0 or last:
                snapshot(i)
            if i % print_freq == 0:
                pbar.set_description(f"ELBO: {loss:.2f}")
            pbar.update(1)

            if tracker.should_stop(i, losses):
                if rec_steps[-1] != i:
                    snapshot(i)
                break
            if tracker.stalled and step_factor > _MIN_STEP_FACTOR:
                step_factor = max(step_factor / _STALL_STEP_CUT, _MIN_STEP_FACTOR)
                svi_state = _with_step_factor(svi_state, step_factor)
    logger.info("SVI finished after %d steps, final ELBO loss %.2f.",
                len(losses), losses[-1])

    param_history = (
        np.asarray(rec_steps),
        {k: np.stack([s[k] for s in snaps]) for k in snaps[0]} if snaps else {},
    )
    # Strip AutoDelta's ``_auto_loc`` suffix once here so every downstream consumer
    # (the params bridge, plotting) sees plain site names.
    return _strip_auto_loc(svi.get_params(svi_state)), losses, param_history
