"""Maximum a posteriori fit of a NumPyro model by Levenberg-Marquardt.

:func:`run_map` maximises the posterior density of a NumPyro model over its latent
sites ``x``: it minimises ``L = −ln p(y, x)`` up to a constant, which NumPyro evaluates
from the model (:func:`numpyro.infer.util.log_density`), in unconstrained coordinates
``u``, every site ``x = T(u)`` through the bijection onto the support of its prior (the
identity for a site on the real line). It takes the Levenberg-Marquardt steps of
optimal estimation (Rodgers 2000, eq. 5.36)::

    (Kᵀ S_ε⁻¹ K + (1 + γ) S_a⁻¹) δ = −∇L

with ``K`` the weighting functions at the current point, recomputed after every step
that is kept, and ``∇L`` the gradient of the loss from autodiff. Damping by ``S_a⁻¹``
holds the first steps to a fraction of each parameter's prior width, so the fit leaves
the a priori gradually rather than jumping to the minimum of the first linearisation,
which for these spectra can lie in a worse basin. ``γ`` then follows Nielsen's rule: a
step that lowers the loss is kept, and ``γ`` shrinks by up to a factor 3 when the
quadratic model predicted the decrease well; a step that does not is discarded, and
``γ`` grows, from at least 1, by a factor that doubles with every failure in a row.
The loss falls at every iteration.

The fit stops when a full Gauss-Newton step would lower the loss by less than
``tolerance``, i.e. when the Newton decrement ``½ ∇Lᵀ H⁻¹ ∇L`` falls below it (χ² by
twice as much), or when a step predicted to gain less than ``tolerance`` fails to lower
the loss at all: the loss is then at its rounding noise floor.

It is model-agnostic: the caller supplies ``Kᵀ S_ε⁻¹ K`` exposure by exposure, and the
prior precisions and supports of the free sites, so the same runner serves the
single-exposure and time-series fits.
"""

import logging
import time
from functools import partial
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.distributions.constraints import Constraint
from numpyro.distributions.transforms import IdentityTransform, biject_to
from numpyro.infer.util import log_density

__all__ = [
    "run_map",
]

logger = logging.getLogger("enuma.inference.optimizer")

# Damping of the first step, Rodgers's γ: the prior precision weighs 11 times more.
_INITIAL_DAMPING = 10.0
# Steps in a row that fail to lower the loss before the fit gives up: by then the
# damping has grown 2⁵⁵-fold over the prior precision.
_MAX_REJECTIONS = 10


def _split_kwargs(model_kwargs: dict) -> Tuple[tuple, dict]:
    """``model_kwargs`` as :func:`_loss_and_grad` takes them: the hashable ones (configs,
    layouts, name tuples, None), compile-time constants of the loss, as sorted ``(name,
    value)`` pairs; and the arrays, and containers of them, its traced arguments.

    The arrays go in as arguments rather than closed over. ``jax.jit`` embeds closed-over
    arrays in the program as constants, and XLA then evaluates at compile time whatever
    depends on them alone, such as the rotational broadening of the stellar template
    when vsini is pinned, which is slow to fold.
    """
    static, inputs = [], {}
    for k, v in model_kwargs.items():
        try:
            hash(v)
        except TypeError:
            inputs[k] = v
        else:
            static.append((k, v))
    return tuple(sorted(static)), inputs


@partial(jax.jit, static_argnames=("model", "static"))
def _loss_and_grad(x: Dict[str, jnp.ndarray], inputs: dict, *, model, static: tuple):
    """``L = −ln p(y, x)`` of ``model`` at the values ``x`` of its free sites, and
    ``∂L/∂x``, for the model arguments :func:`_split_kwargs` splits into ``static`` and
    ``inputs``. Compiled once per model, constants and shapes: every later fit of the
    same shapes, as each telluric step of a multi-night fit, reuses it."""
    kwargs = {**dict(static), **inputs}
    return jax.value_and_grad(lambda x: -log_density(model, (), kwargs, x)[0])(x)


class _Own(NamedTuple):
    """One exposure's own elements in :class:`_NormalEquations`."""
    index: np.ndarray       # their places in the flat vector
    half: np.ndarray        # D^-½ on them
    lam: np.ndarray         # eigenvalues of D^-½ H_oo D^-½
    V: np.ndarray           # and its eigenvectors
    B: np.ndarray           # H_so, rows the shared elements in order
    W: np.ndarray           # H_so D^-½ V


class _NormalEquations:
    """The Gauss-Newton normal equations about one point, in the fit's unconstrained
    coordinates: ``H = J (Kᵀ S_ε⁻¹ K + S_a⁻¹) J`` with ``J`` the (diagonal) derivative
    of the constrained values, and the damping ``D = J S_a⁻¹ J``.

    With several exposures ``H`` is an arrowhead: the elements every exposure sees
    (shared) couple to each exposure's own elements, and those of two exposures do not.
    :meth:`solve` eliminates the own blocks, each diagonalised once in prior-whitened
    coordinates so that every damping costs a few matrix products.
    """

    def __init__(self,
                 blocks: Sequence[Tuple[np.ndarray, Union[np.ndarray, Callable[[], np.ndarray]]]],
                 prior_precision: np.ndarray, jacobian: np.ndarray):
        n = prior_precision.size
        self.D = prior_precision * jacobian ** 2
        counts = np.bincount(np.concatenate([index for index, _ in blocks]), minlength=n)
        shared = counts == len(blocks)
        if not np.all(shared | (counts == 1)):
            raise ValueError("Every element must belong to every exposure or to one alone.")
        self.shared = np.flatnonzero(shared)
        place = np.cumsum(shared) - 1                    # an element's place among the shared
        self.H_ss = np.diag(self.D[self.shared])
        self.own: List[_Own] = []
        for index, KtSeK in blocks:
            if callable(KtSeK):                          # computed now, dropped after use
                KtSeK = KtSeK()
            KtSeK = jacobian[index][:, None] * KtSeK * jacobian[index][None, :]
            s = shared[index]
            rows = place[index[s]]
            self.H_ss[np.ix_(rows, rows)] += KtSeK[np.ix_(s, s)]
            if s.all():
                continue
            o = ~s
            half = self.D[index[o]] ** -0.5
            lam, V = np.linalg.eigh(half[:, None] * KtSeK[np.ix_(o, o)] * half[None, :])
            B = np.zeros((self.shared.size, int(o.sum())))
            B[rows] = KtSeK[np.ix_(s, o)]
            # The prior adds D to H_oo: the identity in whitened coordinates.
            self.own.append(_Own(index[o], half, lam + 1.0, V, B, (B * half[None, :]) @ V))

    def solve(self, g: np.ndarray, damping: float) -> np.ndarray:
        """``(H + damping D)⁻¹ g``."""
        out = np.empty_like(g)
        S = self.H_ss + damping * np.diag(self.D[self.shared])
        rhs = g[self.shared].copy()
        inner = []
        for blk in self.own:
            r = 1.0 / (blk.lam + damping)
            t = blk.half * (blk.V @ (r * (blk.V.T @ (blk.half * g[blk.index]))))
            S -= (blk.W * r) @ blk.W.T
            rhs -= blk.B @ t
            inner.append((blk, r, t))
        z = np.linalg.solve(S, rhs) if rhs.size else rhs
        out[self.shared] = z
        for blk, r, t in inner:
            out[blk.index] = t - blk.half * (blk.V @ (r * (blk.V.T @ (blk.half * (blk.B.T @ z)))))
        return out

    def decrement(self, g: np.ndarray) -> float:
        """``½ gᵀ H⁻¹ g``: what a full Gauss-Newton step would lower the loss by."""
        return 0.5 * float(g @ self.solve(g, 0.0))

    def predicted(self, g: np.ndarray, step: np.ndarray, damping: float) -> float:
        """The decrease of the quadratic model along ``−step = −(H + damping D)⁻¹ g``,
        ``gᵀ step − ½ stepᵀ H step = ½ (gᵀ step + damping stepᵀ D step)``."""
        return 0.5 * float(g @ step + damping * step @ (self.D * step))


def run_map(model, model_kwargs: dict, *, init_values: Dict[str, jnp.ndarray],
            supports: Dict[str, Constraint], prior_precision: Dict[str, np.ndarray],
            normal_equations: Callable[[Dict[str, jnp.ndarray]],
                                       Sequence[Tuple[np.ndarray, np.ndarray]]],
            max_iterations: int = 100, tolerance: float = 1.0
            ) -> Tuple[Dict[str, jnp.ndarray], List[float],
                       Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Fit ``model`` by maximum a posteriori; return (best-fit site dict, loss history,
    parameter history).

    ``init_values`` holds the starting value of every free site, in the order of the
    flat parameter vector, and ``supports`` the support of each site's prior, which sets
    the coordinates the fit steps in. ``prior_precision`` gives the diagonal ``S_a⁻¹`` of
    each free site, with the site's shape, and ``normal_equations(sites)`` the data term
    of the Gauss-Newton normal equations at the free-site values ``sites``: one
    ``(index, Kᵀ S_ε⁻¹ K)`` per exposure, ``index`` locating its elements in the flat
    vector of the sites in ``init_values`` order, and ``Kᵀ S_ε⁻¹ K`` the matrix or a
    function that returns it
    (:func:`~enuma.inference.profile_modes.gauss_newton_blocks`).

    The loss history holds the loss at the start and after every iteration, and the
    parameter history ``(iterations, {site_name: trace})`` the free-site values at the
    same points, for the convergence plot.
    """
    t_start = time.perf_counter()
    names = tuple(init_values)
    shapes = [np.shape(init_values[name]) for name in names]
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])
    spans = {name: slice(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    transforms = {name: biject_to(supports[name]) for name in names}
    # A site on the real line is its own coordinate; the others go through their bijection.
    bounded = [name for name in names if not isinstance(transforms[name], IdentityTransform)]
    static, inputs = _split_kwargs(model_kwargs)

    def unflat(u: np.ndarray) -> Dict[str, jnp.ndarray]:
        return {k: jnp.asarray(u[spans[k]].reshape(s)) for k, s in zip(names, shapes)}

    def flat(tree) -> np.ndarray:
        return np.concatenate([np.ravel(tree[k]) for k in names])

    def evaluate(u):
        """The loss at ``u`` and its gradient in ``u``; the free sites' values ``x(u)``,
        and ``dx/du``, the diagonal of the bijections' Jacobian, flattened."""
        x, slope = unflat(u), np.ones(u.size)
        for name in bounded:
            x[name], dx = jax.jvp(transforms[name], (x[name],), (jnp.ones_like(x[name]),))
            slope[spans[name]] = np.ravel(dx)
        loss, grad = _loss_and_grad(x, inputs, model=model, static=static)
        return float(loss), flat(grad) * slope, x, slope

    precision = np.concatenate([
        np.ravel(np.broadcast_to(prior_precision[name], np.shape(init_values[name])))
        for name in init_values])

    def values(x) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in x.items()}

    u = flat({name: transforms[name].inv(jnp.asarray(init_values[name]))
              if name in bounded else init_values[name] for name in names})
    loss, g, x, slope = evaluate(u)
    if not (np.isfinite(loss) and np.all(np.isfinite(g))):
        raise FloatingPointError(
            f"The loss ({loss}) or its gradient is not finite at the starting point: check "
            "the unmasked flux and errors for NaN, infinite or zero values, and that every "
            "starting value lies in the support of its prior.")
    equations = _NormalEquations(normal_equations(x), precision, slope)
    gain = equations.decrement(g)
    losses, snaps = [loss], [values(x)]
    damping, growth, rejected = _INITIAL_DAMPING, 2.0, 0
    t_loop = time.perf_counter()
    logger.info("Levenberg-Marquardt fit of %d free parameters (set up in %.2f s): loss %.2f; "
                "a full step would gain %.3g.", u.size, t_loop - t_start, loss, gain)
    stop = "the iteration cap"
    while len(losses) <= max_iterations:
        if gain < tolerance:
            stop = "converged"
            break
        step = equations.solve(g, damping)
        predicted = equations.predicted(g, step, damping)
        new_loss, new_g, new_x, new_slope = evaluate(u - step)
        if not new_loss < loss:                         # NaN included
            if predicted < tolerance:                   # within the loss's rounding noise
                stop = "converged to the noise of the loss"
                break
            # The damping still lets the step overshoot: raise it from at least the
            # prior precision, by a factor that doubles with every failure in a row.
            damping, growth, rejected = max(damping, 1.0) * growth, growth * 2.0, rejected + 1
            if rejected == _MAX_REJECTIONS:
                stop = "no step lowers the loss any more"
                break
            continue
        damping *= max(1.0 / 3.0, 1.0 - (2.0 * (loss - new_loss) / predicted - 1.0) ** 3)
        growth, rejected = 2.0, 0
        u, loss, g, x, slope = u - step, new_loss, new_g, new_x, new_slope
        equations = _NormalEquations(normal_equations(x), precision, slope)
        gain = equations.decrement(g)
        losses.append(loss)
        snaps.append(values(x))
        logger.info("Iteration %d: loss %.2f; a full step would gain %.3g more.",
                    len(losses) - 1, loss, gain)
    elapsed = time.perf_counter() - t_loop
    logger.info("Fit finished after %d iterations (%s) in %.2f s, %.3f s per iteration: "
                "loss %.2f.", len(losses) - 1, stop, elapsed, elapsed / max(len(losses) - 1, 1),
                loss)

    history = (np.arange(len(snaps)), {k: np.stack([s[k] for s in snaps]) for k in snaps[0]})
    return {k: jnp.asarray(v) for k, v in snaps[-1].items()}, losses, history
