"""Maximum a posteriori fit by optimal estimation (Rodgers 2000, *Inverse Methods for
Atmospheric Sounding: Theory and Practice*, ch. 5), derived in ``docs/method.rst``. In
Rodgers's notation::

    x, x_a   state vector (the free sites, each flattened, in order), a priori state
    S_a      a priori covariance, diagonal: the profiles enter x as their mode
             amplitudes, of prior N(0, I) (Sa_inv is the diagonal of S_a⁻¹)
    K_i      weighting functions ∂F/∂x at the iterate x_i (KtSeK is K_iᵀ S_ε⁻¹ K_i)
    Ŝ_i⁻¹    K_iᵀ S_ε⁻¹ K_i + S_a⁻¹ (Shat_inv)
    c        the loss −ln P(x|y) up to a constant,
             ½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)] + ½ [x − x_a]ᵀ S_a⁻¹ [x − x_a]
    g        its gradient at x_i

The Levenberg-Marquardt step of eq. 5.36 solves ``(Ŝ_i⁻¹ + γ_i S_a⁻¹) dx = −g``. A step
that lowers ``c`` is kept and the damping ``γ`` (10 at first) shrinks as the linearised
model predicted the decrease well; one that does not is discarded and ``γ`` grows. Once
the Gauss-Newton step (``γ = 0``) would lower ``c`` by less than ``tolerance``,
``d_i² = gᵀ Ŝ_i g < 2 tolerance`` (eq. 5.29), the fit takes that step and stops.
"""

import logging
import math
import time
from collections.abc import Callable, Sequence

import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

__all__ = [
    "optimize",
]

logger = logging.getLogger(__name__)

# Steps in a row that fail to lower the loss before the fit gives up.
_MAX_REJECTIONS = 10


class _ShatInv:
    """``Ŝ_i⁻¹`` at the iterate ``x_i``, in blocks, so that :meth:`solve` gives the step of
    eq. 5.36 without forming the whole matrix.

    The exposures of a night have independent noise, so
    ``K_iᵀ S_ε⁻¹ K_i = Σ_e K_eᵀ S_ε,e⁻¹ K_e``, with ``K_e`` the weighting functions of
    exposure ``e``. With ``x_s`` the elements every exposure depends on (the sites a night
    shares) and ``x_e`` those of exposure ``e`` alone, ``Ŝ_i⁻¹`` couples ``x_s`` to every
    ``x_e`` but no ``x_e`` to another::

                x_s       x_1       x_2     …
        x_s  [ Ŝ⁻¹_ss    Ŝ⁻¹_s1    Ŝ⁻¹_s2    … ]
        x_1  [ Ŝ⁻¹_1s    Ŝ⁻¹_11    0           ]
        x_2  [ Ŝ⁻¹_2s    0         Ŝ⁻¹_22      ]
        …

    A single exposure has no ``x_e``: all of ``x`` is ``x_s``.
    """

    def __init__(self, blocks: Sequence[tuple[np.ndarray, Callable[[], np.ndarray]]],
                 Sa_inv: np.ndarray):
        """``blocks`` holds one ``(index, KtSeK)`` per exposure: ``index`` places in ``x`` the
        elements its spectrum depends on, and ``KtSeK()`` computes its
        ``K_eᵀ S_ε,e⁻¹ K_e`` over them. ``Sa_inv`` is the diagonal of ``S_a⁻¹``."""
        self.Sa_inv = Sa_inv
        # x_s: the elements in the index of every exposure. Any other must be in one alone.
        n_exposures = np.bincount(np.concatenate([index for index, _ in blocks]),
                                  minlength=Sa_inv.size)
        in_s = n_exposures == len(blocks)
        if not np.all(in_s | (n_exposures == 1)):
            raise ValueError("Every element must belong to every exposure or to one alone.")
        self.shared = np.flatnonzero(in_s)              # the places of x_s in x
        place_in_s = np.cumsum(in_s) - 1                # an element's place in x_s
        # S_a,s⁻¹, to which each exposure adds its term.
        self.Shat_inv_ss = np.diag(Sa_inv[self.shared])
        # Per exposure with an x_e: the places of x_e in x, Ŝ⁻¹_ee and Ŝ⁻¹_se.
        self.own = []
        for index, compute_KtSeK in blocks:
            KtSeK_e = compute_KtSeK()                   # dropped after use
            is_s = in_s[index]                          # its elements in x_s; the others are x_e
            is_e = ~is_s
            rows = place_in_s[index[is_s]]
            self.Shat_inv_ss[np.ix_(rows, rows)] += KtSeK_e[np.ix_(is_s, is_s)]
            if not is_e.any():                          # one exposure, or nothing per exposure
                continue
            Shat_inv_ee = KtSeK_e[np.ix_(is_e, is_e)] + np.diag(Sa_inv[index[is_e]])
            Shat_inv_se = np.zeros((self.shared.size, int(is_e.sum())))   # rows in x_s's order
            Shat_inv_se[rows] = KtSeK_e[np.ix_(is_s, is_e)]
            self.own.append((index[is_e], Shat_inv_ee, Shat_inv_se))

    def solve(self, r: np.ndarray, damping: float) -> np.ndarray:
        """``dx = (Ŝ_i⁻¹ + γ S_a⁻¹)⁻¹ r``, ``γ`` the ``damping``."""
        # With A = Ŝ_i⁻¹ + γ S_a⁻¹, whose damping adds to the diagonal blocks alone
        # (A_se = Ŝ⁻¹_se), the rows of x_e in A dx = r give
        #     dx_e = A_ee⁻¹ r_e − A_ee⁻¹ A_es dx_s,                              (1)
        # and, with dx_e substituted, the rows of x_s
        #     [A_ss − Σ_e A_se A_ee⁻¹ A_es] dx_s = r_s − Σ_e A_se A_ee⁻¹ r_e.     (2)
        A_ss = self.Shat_inv_ss + damping * np.diag(self.Sa_inv[self.shared])
        r_s = r[self.shared]                                # a copy
        eliminated = []
        for index, Shat_inv_ee, Shat_inv_se in self.own:
            A_ee = Shat_inv_ee + damping * np.diag(self.Sa_inv[index])
            A_ee_factor = cho_factor(A_ee)                      # A_ee is positive definite
            Aee_inv_r = cho_solve(A_ee_factor, r[index])        # A_ee⁻¹ r_e
            Aee_inv_Aes = cho_solve(A_ee_factor, Shat_inv_se.T)  # A_ee⁻¹ A_es
            A_ss -= Shat_inv_se @ Aee_inv_Aes                   # the sums in (2)
            r_s -= Shat_inv_se @ Aee_inv_r
            eliminated.append((index, Aee_inv_r, Aee_inv_Aes))
        dx = np.empty_like(r)
        dx_s = np.linalg.solve(A_ss, r_s)                   # (2)
        dx[self.shared] = dx_s
        for index, Aee_inv_r, Aee_inv_Aes in eliminated:
            dx[index] = Aee_inv_r - Aee_inv_Aes @ dx_s          # (1)
        return dx


def optimize(misfit: Callable[[dict[str, jnp.ndarray]],
                              tuple[jnp.ndarray, dict[str, jnp.ndarray]]],
             *, x_0: dict[str, jnp.ndarray], x_a: dict[str, np.ndarray],
             Sa_inv: dict[str, np.ndarray],
             KtSeK: Callable[[dict[str, jnp.ndarray]],
                             Sequence[tuple[np.ndarray, Callable[[], np.ndarray]]]],
             max_iterations: int, tolerance: float
             ) -> tuple[dict[str, jnp.ndarray], list[float], dict[str, np.ndarray], bool]:
    """Fit by maximum a posteriori.

    Args:
        misfit: ``misfit(sites)``, the misfit ``½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)]`` at the
            state ``sites`` and its gradient ``{site: ∂/∂site}``.
        x_0: the first guess, ``{site: value}`` for every free site in the order of ``x``.
        x_a: the a priori state by site, each broadcastable to its site's shape.
        Sa_inv: the diagonal of ``S_a⁻¹`` by site, likewise.
        KtSeK: ``KtSeK(sites)``, ``K_iᵀ S_ε⁻¹ K_i`` at the state ``sites`` as one
            ``(index, function returning the matrix)`` per exposure (:class:`_ShatInv`).
        max_iterations: the most steps the fit keeps.
        tolerance: the decrease of the loss below which the Gauss-Newton step ends the fit.

    Returns:
        ``(x̂, losses, history, converged)``: the best fit ``{site: value}``, the loss at
        ``x_0`` and after every iteration, the iterates at the same points,
        ``{site: trace}``, and whether the fit converged.
    """
    t_start = time.perf_counter()
    names = tuple(x_0)
    shapes = [np.shape(x_0[name]) for name in names]
    edges = np.cumsum([0] + [math.prod(s) for s in shapes])
    spans = {name: slice(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}

    def vector(by_site):
        """``{site: value}`` as a vector in the order of ``x``."""
        return np.concatenate([np.ravel(np.broadcast_to(by_site[name], shape))
                               for name, shape in zip(names, shapes)])

    x, x_a, Sa_inv = vector(x_0), vector(x_a), vector(Sa_inv)

    def evaluate(x):
        """The loss ``c`` and its gradient ``g`` at the state vector ``x``, and ``x`` as
        ``{site: value}``."""
        sites = {name: jnp.asarray(x[spans[name]].reshape(shape))
                 for name, shape in zip(names, shapes)}
        value, grad = misfit(sites)
        Sa_inv_dx_a = Sa_inv * (x - x_a)                # S_a⁻¹ [x − x_a]
        loss = float(value) + 0.5 * float((x - x_a) @ Sa_inv_dx_a)
        g = np.concatenate([np.ravel(grad[name]) for name in names]) + Sa_inv_dx_a
        return loss, g, sites

    loss, g, sites = evaluate(x)
    if not (np.isfinite(loss) and np.all(np.isfinite(g))):
        raise FloatingPointError(
            f"The loss ({loss}) or its gradient is not finite at the first guess: check "
            "the unmasked flux and errors for NaN, infinite or zero values.")
    losses, iterates = [loss], [sites]
    damping, growth, rejected = 10.0, 2.0, 0
    stop = "the iteration cap"
    while len(losses) <= max_iterations:
        if rejected == 0:
            # A new iterate x_i (the first guess, or the last step was kept): Ŝ_i⁻¹
            # with K_i, the Gauss-Newton step dx = −Ŝ_i g and its d_i² (eq. 5.29),
            # dxᵀ Ŝ_i⁻¹ dx = −gᵀ dx.
            Shat_inv = _ShatInv(KtSeK(sites), Sa_inv)
            dx_gauss_newton = Shat_inv.solve(-g, 0.0)
            d2 = float(-g @ dx_gauss_newton)
        final = d2 < 2.0 * tolerance
        if final:
            damping = 0.0
        dx = dx_gauss_newton if final else Shat_inv.solve(-g, damping)    # eq. 5.36
        # The decrease of c that the linearised model predicts for dx,
        # −gᵀ dx − ½ dxᵀ Ŝ_i⁻¹ dx = ½ (−gᵀ dx + γ dxᵀ S_a⁻¹ dx) by eq. 5.36.
        predicted = 0.5 * float(-g @ dx + damping * dx @ (Sa_inv * dx))
        x_new = x + dx
        loss_new, g_new, sites_new = evaluate(x_new)
        if not loss_new < loss:                         # NaN included
            if final:
                stop = "converged"
                break
            # Discard the step, x_{i+1} = x_i, and raise γ from at least 1 by a factor
            # that doubles with every failure in a row.
            damping, growth, rejected = max(damping, 1.0) * growth, growth * 2.0, rejected + 1
            if rejected == _MAX_REJECTIONS:
                stop = f"{_MAX_REJECTIONS} rejected steps in a row"
                break
            continue
        # Keep the step. rho is the actual decrease of c over the predicted one; γ
        # shrinks by up to a factor 3 as rho → 1, holds at rho = ½ and grows below
        # (Nielsen 1999).
        rho = (loss - loss_new) / predicted
        damping *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
        growth, rejected = 2.0, 0
        x, loss, g, sites = x_new, loss_new, g_new, sites_new
        losses.append(loss)
        iterates.append(sites)
        if final:
            stop = "converged"
            logger.info("Iteration %d: loss %.2f after the Gauss-Newton step, d² = %.3g.",
                        len(losses) - 1, loss, d2)
            break
        logger.info("Iteration %d: loss %.2f.", len(losses) - 1, loss)
    logger.info("Fit finished after %d iterations in %.2f s; %s.",
                len(losses) - 1, time.perf_counter() - t_start, stop)

    history = {name: np.stack([s[name] for s in iterates]) for name in names}
    return sites, losses, history, stop == "converged"
