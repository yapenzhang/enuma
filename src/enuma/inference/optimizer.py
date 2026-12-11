"""Maximum a posteriori fit by optimal estimation: Rodgers (2000), *Inverse Methods for
Atmospheric Sounding: Theory and Practice*.

The notation is Rodgers's::

    x       state vector: the free sites of the model, each flattened, in order
    x_i     the i-th iterate, x_0 the first guess
    x_a     a priori state, S_a its covariance (diagonal, see below)
    y       the observed spectra, S_ε their noise covariance (diagonal)
    F(x)    forward model; K_i = ∂F/∂x at x_i, its weighting functions
    Ŝ_i     retrieval covariance at x_i: Ŝ_i⁻¹ = K_iᵀ S_ε⁻¹ K_i + S_a⁻¹
    γ_i     Levenberg-Marquardt damping of step i
    d_i²    convergence measure of step i (eq. 5.29)

In the code ``KtSeK`` is ``Kᵀ S_ε⁻¹ K`` (as in :mod:`enuma.inference.profile_modes`),
``Sa_inv`` is the diagonal of ``S_a⁻¹``, ``Shat_inv`` is ``Ŝ⁻¹``, ``damping`` is ``γ`` and
``d2`` is ``d²``.

The fit minimises the loss::

    c(x) = ½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)] + ½ [x − x_a]ᵀ S_a⁻¹ [x − x_a],

which is ``−ln P(x|y)`` up to a constant, half of Rodgers's ``−2 ln P(x|y)``. The caller
gives the first term, the misfit to the data, and its gradient by automatic
differentiation; the fit adds the prior term. The gradient is::

    g = ∇ₓ c = −K_iᵀ S_ε⁻¹ [y − F(x_i)] + S_a⁻¹ [x_i − x_a],

which is minus the term in braces of eq. 5.36. As
``(1 + γ_i) S_a⁻¹ + K_iᵀ S_ε⁻¹ K_i = Ŝ_i⁻¹ + γ_i S_a⁻¹``, the step of eq. 5.36 is::

    x_{i+1} = x_i + dx,    (Ŝ_i⁻¹ + γ_i S_a⁻¹) dx = −g.

``S_a`` is diagonal. Every free site has an independent Normal prior on the whole real
line (vsini is fitted as ln vsini), so the fit steps in the sites themselves. The
Gaussian-process prior of the T and H2O profiles correlates their layers, but the
profiles enter ``x`` as the amplitudes ``w`` of their modes
(:mod:`enuma.inference.profile_modes`): ``x_p − x_a,p = S_a,p^½ V_k w``, with ``V_k``
leading right singular vectors of the prewhitened ``K̃ = S_ε^-½ K_p S_a,p^½``
(Rodgers ch. 2). Then ``[x_p − x_a,p]ᵀ S_a,p⁻¹ [x_p − x_a,p] = wᵀ w``: the prior of ``w``
is ``N(0, I)``, and the layer correlations are in its weighting functions,
``K_p S_a,p^½ V_k``.

The damping starts at ``γ_0 = 10``: ``S_a⁻¹`` weighs 11 times more in the first step,
which holds it to a fraction of each element's prior width. A step that lowers ``c``
is kept, and ``γ`` shrinks by up to a factor 3 when the linearised model predicted the
decrease well. A step that does not is discarded (``x_{i+1} = x_i``), and ``γ`` grows,
from at least 1, by a factor that doubles with every failure in a row. ``c`` falls at
every iteration.

Convergence follows §5.6.3: eq. 5.29 measures the step against the retrieval error,
``d_i² = (x_i − x_{i+1})ᵀ Ŝ_i⁻¹ (x_i − x_{i+1})``. For the Gauss-Newton step (§5.3,
``γ_i = 0``), ``dx = −Ŝ_i g`` and ``d_i² = gᵀ Ŝ_i g``, the decrease of ``−2 ln P`` that
the linearised model predicts for that step. As in pyOptimalEstimation, only the
Gauss-Newton step can end the fit: a damped step is shorter, and its ``d_i²`` would
understate how far ``x_i`` still is from the minimum. Once ``d_i² < 2 tolerance`` (the
Gauss-Newton step would lower ``c`` by less than ``tolerance``), the fit takes that step
with ``γ_i = 0`` and stops.
"""

import logging
import time
from typing import Callable, Dict, List, Sequence, Tuple, Union

import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

__all__ = [
    "optimize",
]

logger = logging.getLogger("enuma.inference.optimizer")

# Steps in a row that fail to lower the loss before the fit gives up.
_MAX_REJECTIONS = 10


class _ShatInv:
    """``Ŝ_i⁻¹ = K_iᵀ S_ε⁻¹ K_i + S_a⁻¹`` at the iterate ``x_i``, kept in blocks so that
    :meth:`solve` gives the step of eq. 5.36, ``dx = (Ŝ_i⁻¹ + γ S_a⁻¹)⁻¹ r``, without
    forming the whole matrix.

    The exposures of a night have independent noise. So ``S_ε`` is block-diagonal and
    ``K_iᵀ S_ε⁻¹ K_i = Σ_e K_eᵀ S_ε,e⁻¹ K_e``, where ``K_e`` holds the weighting functions
    of exposure ``e``'s spectrum. Split ``x`` into ``x_s``, the elements every spectrum
    depends on (the sites a night shares), and ``x_1, …, x_E``, the elements of one
    exposure alone. ``K_e`` is zero outside the columns of ``x_s`` and ``x_e``, and ``S_a``
    is diagonal. So ``Ŝ_i⁻¹`` couples ``x_s`` to every ``x_e`` but no ``x_e`` to
    another::

                x_s       x_1       x_2     …
        x_s  [ Ŝ⁻¹_ss    Ŝ⁻¹_s1    Ŝ⁻¹_s2    … ]
        x_1  [ Ŝ⁻¹_1s    Ŝ⁻¹_11    0           ]
        x_2  [ Ŝ⁻¹_2s    0         Ŝ⁻¹_22      ]
        …

    with ``Ŝ⁻¹_ss = S_a,s⁻¹ + Σ_e (K_eᵀ S_ε,e⁻¹ K_e)_ss``,
    ``Ŝ⁻¹_se = (K_eᵀ S_ε,e⁻¹ K_e)_se`` and ``Ŝ⁻¹_ee = (K_eᵀ S_ε,e⁻¹ K_e)_ee + S_a,e⁻¹``.
    A single exposure has no ``x_e``: all of ``x`` is ``x_s``.
    """

    def __init__(self,
                 KtSeK: Sequence[Tuple[np.ndarray, Union[np.ndarray, Callable[[], np.ndarray]]]],
                 Sa_inv: np.ndarray):
        """``KtSeK`` holds one ``(index, K_eᵀ S_ε,e⁻¹ K_e)`` per exposure ``e``. ``index``
        gives the places in ``x`` of the elements its spectrum depends on, and the matrix
        is over them (or a function that returns the matrix). ``Sa_inv`` is the diagonal
        of ``S_a⁻¹``."""
        self.Sa_inv = Sa_inv
        # x_s: the elements in the index of every exposure. Any other must be in one alone.
        n_exposures = np.bincount(np.concatenate([index for index, _ in KtSeK]),
                                  minlength=Sa_inv.size)
        in_s = n_exposures == len(KtSeK)
        if not np.all(in_s | (n_exposures == 1)):
            raise ValueError("Every element must belong to every exposure or to one alone.")
        self.s = np.flatnonzero(in_s)                   # the places of shared params x_s in x
        place_in_s = np.cumsum(in_s) - 1                # an element's place in x_s
        self.Shat_inv_ss = np.diag(Sa_inv[self.s])      # S_a,s⁻¹; each exposure adds its term
        # Per exposure with an x_e: the places of x_e in x, Ŝ⁻¹_ee and Ŝ⁻¹_se.
        self.own = []
        for index, KtSeK_e in KtSeK:
            if callable(KtSeK_e):                       # computed now, dropped after use
                KtSeK_e = KtSeK_e()
            is_s = in_s[index]                          # its elements in x_s; the others are x_e
            is_e = ~is_s
            rows = place_in_s[index[is_s]]
            self.Shat_inv_ss[np.ix_(rows, rows)] += KtSeK_e[np.ix_(is_s, is_s)]
            if not is_e.any():                          # a single exposure
                continue
            Shat_inv_ee = KtSeK_e[np.ix_(is_e, is_e)] + np.diag(Sa_inv[index[is_e]])
            Shat_inv_se = np.zeros((self.s.size, int(is_e.sum())))   # rows in the order of x_s
            Shat_inv_se[rows] = KtSeK_e[np.ix_(is_s, is_e)]
            self.own.append((index[is_e], Shat_inv_ee, Shat_inv_se))

    def solve(self, r: np.ndarray, damping: float) -> np.ndarray:
        """``dx = (Ŝ_i⁻¹ + γ S_a⁻¹)⁻¹ r``."""
        # Write A = Ŝ_i⁻¹ + γ S_a⁻¹. The damping term adds to the diagonal blocks alone, so
        # A_se = Ŝ⁻¹_se. The rows of x_e in A dx = r give
        #     dx_e = A_ee⁻¹ r_e − A_ee⁻¹ A_es dx_s,                              (1)
        # substitute dx_e into the rows of x_s:
        #     [A_ss − Σ_e A_se A_ee⁻¹ A_es] dx_s = r_s − Σ_e A_se A_ee⁻¹ r_e.     (2)
        # We then solve the system for dx_s, then back-substitute into (1) for dx_e.
        A_ss = self.Shat_inv_ss + damping * np.diag(self.Sa_inv[self.s])
        r_s = r[self.s].copy()
        eliminated = []
        for index, Shat_inv_ee, Shat_inv_se in self.own:
            A_ee = Shat_inv_ee + damping * np.diag(self.Sa_inv[index])
            A_ee_factor = cho_factor(A_ee)                      # A_ee is positive definite
            Aee_inv_r = cho_solve(A_ee_factor, r[index])        # A_ee⁻¹ r_e
            Aee_inv_Aes = cho_solve(A_ee_factor, Shat_inv_se.T) # A_ee⁻¹ A_es
            A_ss -= Shat_inv_se @ Aee_inv_Aes                   # the sums in (2)
            r_s -= Shat_inv_se @ Aee_inv_r
            eliminated.append((index, Aee_inv_r, Aee_inv_Aes))
        dx = np.empty_like(r)
        dx_s = np.linalg.solve(A_ss, r_s) if r_s.size else r_s   # (2)
        dx[self.s] = dx_s
        for index, Aee_inv_r, Aee_inv_Aes in eliminated:
            dx[index] = Aee_inv_r - Aee_inv_Aes @ dx_s          # (1)
        return dx


def optimize(misfit: Callable[[Dict[str, jnp.ndarray]],
                              Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]],
             *, x_0: Dict[str, jnp.ndarray], x_a: Dict[str, np.ndarray],
             Sa_inv: Dict[str, np.ndarray],
             KtSeK: Callable[[Dict[str, jnp.ndarray]], Sequence[Tuple[np.ndarray, np.ndarray]]],
             max_iterations: int, tolerance: float
             ) -> Tuple[Dict[str, jnp.ndarray], List[float], Dict[str, np.ndarray]]:
    """Fit by maximum a posteriori. Return the best fit ``x̂`` as ``{site: value}``, the
    loss history and the iterate history.

    ``misfit(sites)`` gives the misfit to the data at the state ``sites``,
    ``½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)]``, and its gradient ``{site: ∂/∂site}``. ``x_0`` is
    the first guess, ``{site: value}`` for every free site in the order of ``x``. ``x_a``
    and ``Sa_inv`` are the a priori state and the diagonal of ``S_a⁻¹`` by site, each
    with its site's shape or broadcastable to it. ``KtSeK(sites)`` gives
    ``K_iᵀ S_ε⁻¹ K_i`` at the state ``sites``:
    one ``(index, K_eᵀ S_ε,e⁻¹ K_e)`` per exposure, the matrix possibly as a function
    that returns it (see :class:`_ShatInv` and
    :func:`~enuma.inference.profile_modes.gauss_newton_blocks`). The fit stops once the
    Gauss-Newton step would lower the loss by less than ``tolerance``
    (``d_i² < 2 tolerance``), or after ``max_iterations``.

    The loss history holds ``c`` at ``x_0`` and after every iteration. The iterate history
    ``{site: trace}`` holds the iterates at the same points, for the convergence plot.
    """
    t_start = time.perf_counter()
    names = tuple(x_0)
    shapes = [np.shape(x_0[name]) for name in names]
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])
    spans = {name: slice(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}

    # x_0, x_a and the diagonal of S_a⁻¹ as vectors in the order of x
    def vector(by_site):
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
    Shat_inv = _ShatInv(KtSeK(sites), Sa_inv)
    # The Gauss-Newton step from x_i, dx = −Ŝ_i g, and its d_i² (eq. 5.29),
    # dxᵀ Ŝ_i⁻¹ dx = −gᵀ dx.
    dx_gauss_newton = Shat_inv.solve(-g, 0.0)
    d2 = float(-g @ dx_gauss_newton)
    losses, iterates = [loss], [sites]
    damping, growth, rejected = 10.0, 2.0, 0
    # t_loop = time.perf_counter()
    # logger.info("Levenberg-Marquardt fit of %d free parameters (set up in %.2f s)",
    #             x.size, t_loop - t_start)
    stop = "the iteration cap"
    while len(losses) <= max_iterations:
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
                stop = "%d rejected steps in a row" % _MAX_REJECTIONS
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
        Shat_inv = _ShatInv(KtSeK(sites), Sa_inv)       # with K_{i+1}
        dx_gauss_newton = Shat_inv.solve(-g, 0.0)
        d2 = float(-g @ dx_gauss_newton)
        logger.info("Iteration %d: loss %.2f.", len(losses) - 1, loss)
    elapsed = time.perf_counter() - t_start
    logger.info("Fit finished after %d iterations in %.2f s; %s."
                , len(losses) - 1, elapsed, stop)

    history = {name: np.stack([s[name] for s in iterates]) for name in names}
    return sites, losses, history
