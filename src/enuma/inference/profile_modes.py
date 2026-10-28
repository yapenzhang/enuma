"""Profile modes: the directions of the T and H2O profiles that a spectrum measures.

The notation is that of Rodgers (2000), *Inverse Methods for Atmospheric Sounding:
Theory and Practice*, linearised about a parameter point::

    x      state vector: the per-layer T and H2O deviations x_p, then the
           elements x_b they trade with (dry-species column offsets, LSF)
    S_a    a priori covariance: the GP priors on x_p
           (enuma.model.profile.build_profile_priors), diagonal on x_b
    y      the observed spectrum, S_ε its noise covariance (diagonal, err²)
    F(x)   the forward model, K = ∂F/∂x its weighting functions (Jacobian)
    Ŝ      retrieval covariance (Kᵀ S_ε⁻¹ K + S_a⁻¹)⁻¹
    A      averaging kernel Ŝ Kᵀ S_ε⁻¹ K
    K̃      pre-whitened weighting functions S_ε^-½ K S_a^½ = U Λ Vᵀ
    λ_i    singular values of K̃
    d_s    degrees of freedom for signal (DOFS), tr A = Σ λ_i² / (1 + λ_i²)

In the code ``KtSeK`` is ``Kᵀ S_ε⁻¹ K``, ``Sa_sqrt`` is ``S_a^½`` (the Cholesky factor
``*_prior_chol``; any square root gives the same ``λ_i`` and modes), ``Shat`` is
``Ŝ`` and ``lam`` is ``λ``.

In prior-whitened coordinates, ``x_p = S_a^½ z``, the spectrum measures the component
of ``z`` along ``v_i`` (column ``i`` of ``V``) ``λ_i²`` times as precisely as the prior
knows it: its retrieval variance is ``1 / (1 + λ_i²)``, its averaging-kernel
eigenvalue ``λ_i² / (1 + λ_i²)``.
The fit retrieves each profile on the reduced state vector of the *modes* with
``λ_i ≥ profile_min_singular_value``, ``x_p = S_a^½ V_k w`` (:func:`fit_profile_modes`);
the other components, which the spectrum barely sees, stay at the a priori. Each
``w_i`` is then rescaled for Adam, which moves a parameter by about the learning rate
per step: in its units a step moves the mode by its retrieval σ, but by at least 1/30
of its prior σ (:func:`latent_scale`). A profile then cannot drift where the spectrum
carries no information, and the profile block of the Hessian, diagonal in ``w`` at
the starting point, loses the ill-conditioning of per-layer coordinates.

Each profile is retrieved jointly with the other profile and with ``x_b``, so its
``Kᵀ S_ε⁻¹ K`` is the Schur complement with those eliminated under their priors.
:func:`profile_posterior` evaluates ``Ŝ`` and ``A`` at a best fit (per-layer σ,
averaging kernels, DOFS, σ of the dry columns), and :func:`profile_evidence` the
linearised evidence of other GP hyperparameters.
"""

import logging
from functools import partial
from typing import Dict, FrozenSet, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.inference.sites import iter_sites, partition_sites
from enuma.model.forward import _exposure_inputs, _exposure_slice, expand_tp_profiles, forward_model
from enuma.model.profile import _prior_chol
from enuma.state import (
    Layout,
    ModelConfig,
    ModelContext,
    ModelParameters,
    params_to_sites,
    sites_to_params,
)

__all__ = [
    "ProfileInfo",
    "latent_scale",
    "profile_basis",
    "fit_profile_modes",
    "profile_posterior",
    "profile_evidence",
]

logger = logging.getLogger("enuma.inference.profile_modes")

# Exposures of a night whose mean Kᵀ S_ε⁻¹ K sets the modes, evenly spaced.
_MAX_EXPOSURES = 3
# Columns of K pushed through the linearised model at once.
_JVP_BATCH = 16
# A mode latent crosses one prior σ in at most this many optimiser steps.
_MAX_STEPS_PER_PRIOR_SIGMA = 30.0
# Sites of x_b besides the dry-species columns.
_NUISANCE_SITES = ("resolution_coeffs", "lsf_gamma_ratio")
# (label, site) of the two profiles, in the order of x_p.
_PROFILES = (("T", "t_latent"), ("H2O", "h2o_latent"))


class ProfileInfo(NamedTuple):
    """What the spectrum measures of the atmosphere about a best fit: the T and H2O
    profiles and the dry-species columns.

    The linearised retrieval with the full GP prior ``S_a``: per exposure for
    parameters fitted per exposure, over the night for shared ones. A profile the fit
    pins has its prior σ, ``λ = 0`` and no modes. The dry-species σ are from the same
    ``Ŝ``, with the profiles and the LSF retrieved jointly.
    """
    z_km: np.ndarray                    # (n_layers,) layer-centre altitudes
    temp_sigma_prior_k: np.ndarray      # (n_layers,) prior σ of T, √diag S_a (K)
    temp_sigma_k: np.ndarray            # (n_layers,) retrieval σ of T, √diag Ŝ (K)
    temp_averaging_kernel: np.ndarray   # (n_layers,) diagonal of A
    temp_singular_values: np.ndarray    # (n_layers,) λ, descending
    temp_dofs: float                    # d_s = Σ λ² / (1 + λ²)
    temp_modes: int                     # modes fitted
    h2o_sigma_prior_dex: np.ndarray     # the same for the H2O deviation (dex)
    h2o_sigma_dex: np.ndarray
    h2o_averaging_kernel: np.ndarray
    h2o_singular_values: np.ndarray
    h2o_dofs: float
    h2o_modes: int
    dry_sigma_dex: Dict[str, float] = {}        # retrieval σ of each free column offset (dex)
    dry_sigma_prior_dex: Dict[str, float] = {}  # its prior σ (dex)


# ---------------------------------------------------------------------------
# Kᵀ S_ε⁻¹ K on the per-layer deviations
# ---------------------------------------------------------------------------

def _nuisance(ctx: ModelContext, config: ModelConfig, free: FrozenSet[str],
              dry_species: Tuple[str, ...]) -> Dict[str, np.ndarray]:
    """``S_a⁻¹`` (diagonal) of the free sites in ``x_b``, by site name."""
    return {site.name: 1.0 / np.asarray(site.prior(ctx, config, Layout()).variance, np.float64)
            for site in iter_sites(dry_species)
            if site.name in free
            and (site.name.startswith("dry_vmr_") or site.name in _NUISANCE_SITES)}


@partial(jax.jit, static_argnames=("config", "names", "shapes", "dry_species"))
def _weighting_functions(x, sites, ctx, config, names, shapes, dry_species):
    """``F(x)`` and the weighting functions ``K``, one row per element of ``x`` (that
    is ``Kᵀ``, with the model's shape per row): the per-layer T and H2O deviations,
    then the ``names`` sites, flattened. ``ctx`` has identity bases, so the deviations
    enter as the profile latents. Compiled once per setup and reused for every
    exposure."""
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])

    def forward(x):
        vals = [x[a:b].reshape(s) for a, b, s in zip(edges[:-1], edges[1:], shapes)]
        flat = {**sites, "t_latent": vals[0], "h2o_latent": vals[1], **dict(zip(names, vals[2:]))}
        return forward_model(sites_to_params(flat, dry_species), ctx, config)

    fx, k_jvp = jax.linearize(forward, x)
    return fx, jax.lax.map(k_jvp, jnp.eye(x.shape[0], dtype=x.dtype), batch_size=_JVP_BATCH)


def _measurement_terms(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                       err, mask, names: Tuple[str, ...], *, flux=None,
                       noise_floor: float = 0.0):
    """One exposure's ``Kᵀ S_ε⁻¹ K`` on ``x = [T layers, H2O layers, the names sites]``
    (flattened) at ``params``, the shapes of the ``names`` sites, and, given the
    observed ``flux`` ``y``, ``Kᵀ S_ε⁻¹ (y − F(x))`` and the χ².

    ``noise_floor`` adds an error ``noise_floor × (1 − F(x))`` in quadrature to ``err``.
    """
    n = ctx.z_centers.shape[0]
    dev_t, _, dev_h = expand_tp_profiles(ctx, params)
    # The latents (and their σ) are replaced by the layer deviations, so leave them out:
    # their shapes change once the modes are chosen and would recompile K.
    sites = {k: v for k, v in params_to_sites(params).items()
             if k not in ("t_latent", "h2o_latent")}
    pieces = [dev_t, dev_h] + [jnp.asarray(sites[k], jnp.float32) for k in names]
    shapes = tuple(tuple(np.shape(p)) for p in pieces)
    x = jnp.concatenate([jnp.ravel(p) for p in pieces])
    eye, ones = jnp.eye(n, dtype=jnp.float32), jnp.ones(n, dtype=jnp.float32)
    ctx_layers = ctx._replace(temp_basis=eye, h2o_basis=eye, temp_latent_sd=ones,
                              h2o_latent_sd=ones)
    fx, kt = _weighting_functions(x, sites, ctx_layers, config, names, shapes,
                                  tuple(params.dry_vmr_scalars))

    use = np.asarray(mask, bool).ravel()
    fx = np.asarray(fx, np.float64).ravel()[use]
    sigma_e = np.sqrt(np.asarray(err, np.float64).ravel()[use] ** 2
                      + (noise_floor * (1.0 - fx)) ** 2)                      # √diag S_ε
    k_w = np.asarray(kt, np.float64).reshape(x.shape[0], -1)[:, use].T / sigma_e[:, None]
    KtSeK = k_w.T @ k_w                                                       # k_w = S_ε^-½ K
    if flux is None:
        return KtSeK, shapes[2:], None, None
    dy_w = (np.asarray(flux, np.float64).ravel()[use] - fx) / sigma_e         # S_ε^-½ (y − F)
    return KtSeK, shapes[2:], k_w.T @ dy_w, float(dy_w @ dy_w)


def _prior_precisions(nuisance: Dict[str, np.ndarray], shapes) -> np.ndarray:
    """``diag S_a⁻¹`` of the ``nuisance`` sites, flattened in their order."""
    if not nuisance:
        return np.zeros(0)
    return np.concatenate([np.broadcast_to(prec, shape).ravel()
                           for prec, shape in zip(nuisance.values(), shapes)])


def _eliminate_nuisance(KtSeK: np.ndarray, n: int, Sa_inv_b: np.ndarray) -> np.ndarray:
    """``Kᵀ S_ε⁻¹ K`` on the profile layers ``x_p`` ``(2n, 2n)``, with ``x_b`` retrieved
    jointly: ``(KᵀS_ε⁻¹K)_pp − (KᵀS_ε⁻¹K)_pb [(KᵀS_ε⁻¹K)_bb + S_a,b⁻¹]⁻¹ (KᵀS_ε⁻¹K)_bp``,
    so that ``Ŝ_pp = (that + S_a,p⁻¹)⁻¹``."""
    k = 2 * n
    if not Sa_inv_b.size:
        return KtSeK[:k, :k]
    KtSeK_pb = KtSeK[:k, k:]
    return KtSeK[:k, :k] - KtSeK_pb @ np.linalg.solve(KtSeK[k:, k:] + np.diag(Sa_inv_b),
                                                      KtSeK_pb.T)


def _eliminate_profiles(KtSeK: np.ndarray, Sa_sqrt: Sequence[np.ndarray],
                        is_free: Sequence[bool]) -> np.ndarray:
    """``Kᵀ S_ε⁻¹ K`` on ``x_b``, with the free profiles retrieved jointly under their
    GP priors; pinned ones are held at their values. With ``L = S_a,p^½``,
    ``[(KᵀS_ε⁻¹K)_pp + S_a,p⁻¹]⁻¹ = L (I + Lᵀ (KᵀS_ε⁻¹K)_pp L)⁻¹ Lᵀ``."""
    n = Sa_sqrt[0].shape[0]
    KtSeK_bb = KtSeK[2 * n:, 2 * n:]
    cols = [(np.arange(n) + a * n, root) for a, root in enumerate(Sa_sqrt) if is_free[a]]
    if not cols or not KtSeK_bb.size:
        return KtSeK_bb
    p = np.concatenate([idx for idx, _ in cols])
    L = np.zeros((p.size, p.size))
    for i, (_, root) in enumerate(cols):
        L[i * n:(i + 1) * n, i * n:(i + 1) * n] = root
    cross = KtSeK[2 * n:, p] @ L
    whitened = np.eye(p.size) + L.T @ KtSeK[np.ix_(p, p)] @ L          # I + K̃_pᵀ K̃_p
    return KtSeK_bb - cross @ np.linalg.solve(whitened, cross.T)


def _profile_terms(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                   err, mask, nuisance: Dict[str, np.ndarray], *, flux=None,
                   noise_floor: float = 0.0):
    """One exposure's ``Kᵀ S_ε⁻¹ K`` on the per-layer T and H2O deviations ``x_p`` (T
    layers first, ``(2n, 2n)``) with the ``nuisance`` sites (name → ``S_a⁻¹``) retrieved
    jointly, and, given the observed ``flux`` ``y``, ``Kᵀ S_ε⁻¹ (y − F(x))`` on ``x_p``
    ``(2n,)`` and the χ² at ``params``."""
    n = ctx.z_centers.shape[0]
    KtSeK, shapes, KtSe_dy, chi2 = _measurement_terms(params, ctx, config, err, mask,
                                                      tuple(nuisance), flux=flux,
                                                      noise_floor=noise_floor)
    # At the best fit x_b is stationary, so eliminating it leaves the gradient on x_p
    # unchanged.
    return (_eliminate_nuisance(KtSeK, n, _prior_precisions(nuisance, shapes)),
            None if KtSe_dy is None else KtSe_dy[:2 * n], chi2)


def _exposures(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
               layout: Layout, err, mask):
    """``(params, ctx, err, mask)`` of the single exposure, or of up to
    ``_MAX_EXPOSURES`` evenly spaced exposures of a night."""
    if not layout.n_exp:
        return [(params, ctx, err, mask)]
    mapped = _exposure_inputs(params, ctx, config, layout)
    picks = np.unique(np.round(np.linspace(0, layout.n_exp - 1,
                                           min(layout.n_exp, _MAX_EXPOSURES))).astype(int))
    out = []
    for i in picks:
        p_i, c_i = _exposure_slice(params, ctx, config,
                                   jax.tree_util.tree_map(lambda a: a[i], mapped))
        out.append((p_i, c_i, err[i], mask[i]))
    return out


class _Terms(NamedTuple):
    """One exposure's ``Kᵀ S_ε⁻¹ K`` (the mean over the sampled exposures of a night)
    on the profiles and on the nuisance, each with the other retrieved jointly."""
    pp: np.ndarray                  # (2n, 2n) on x_p (T, H2O layers), x_b eliminated
    bb: np.ndarray                  # (m, m) on x_b (flattened sites), free profiles eliminated
    names: Tuple[str, ...]          # the sites of x_b, in order
    shapes: Tuple[tuple, ...]       # their shapes
    Sa_inv_b: np.ndarray            # (m,) diag S_a⁻¹ of x_b


def _mean_terms(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                layout: Layout, err, mask, free: FrozenSet[str],
                dry_species: Tuple[str, ...], is_free: Sequence[bool]) -> _Terms:
    """``Kᵀ S_ε⁻¹ K`` of one exposure (the mean over the sampled exposures of a night),
    with each exposure's ``x_b``, or its free profiles, eliminated."""
    nuisance = _nuisance(ctx, config, free, dry_species)
    names = tuple(nuisance)
    Sa_sqrt = (np.asarray(ctx.temp_prior_chol, np.float64), np.asarray(ctx.h2o_prior_chol, np.float64))
    n = Sa_sqrt[0].shape[0]
    pp, bb, shapes = [], [], ()
    for p, c, e, m in _exposures(params, ctx, config, layout, err, mask):
        KtSeK, shapes, _, _ = _measurement_terms(p, c, config, e, m, names)
        pp.append(_eliminate_nuisance(KtSeK, n, _prior_precisions(nuisance, shapes)))
        bb.append(_eliminate_profiles(KtSeK, Sa_sqrt, is_free))
    return _Terms(np.mean(pp, axis=0), np.mean(bb, axis=0), names, shapes,
                  _prior_precisions(nuisance, shapes))


def _spans(terms: _Terms) -> Dict[str, np.ndarray]:
    """Indices of each nuisance site's flattened entries."""
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in terms.shapes])
    return {name: np.arange(a, b) for name, a, b in zip(terms.names, edges[:-1], edges[1:])}


def _nuisance_sigma(terms: _Terms, layout: Layout) -> Dict[str, np.ndarray]:
    """Retrieval σ, ``√diag Ŝ``, of every nuisance site (its flattened entries), from
    one exposure's ``Kᵀ S_ε⁻¹ K`` on them and their priors.

    In a night ``Ŝ⁻¹`` has the arrowhead form of N copies of the per-exposure sites
    ``e`` about the shared ones ``s``: the shared sites see all N exposures with every
    exposure's own sites eliminated, and one exposure's sites see the shared ones as
    constrained by the other N − 1 exposures.
    """
    if not terms.names:
        return {}
    span = _spans(terms)
    own = [name for name in terms.names if layout.n_exp and name in layout.per_exposure]
    e = np.concatenate([span[k] for k in own]) if own else np.zeros(0, int)
    s = np.setdiff1d(np.arange(terms.Sa_inv_b.size), e)
    KtSeK, Sa_inv = terms.bb, np.diag(terms.Sa_inv_b)
    n_exp = max(layout.n_exp, 1)
    var = np.empty(terms.Sa_inv_b.size)
    Shat_inv_ee = KtSeK[np.ix_(e, e)] + Sa_inv[np.ix_(e, e)]          # one exposure's block of Ŝ⁻¹
    KtSeK_se = KtSeK[np.ix_(s, e)]
    # What eliminating one exposure's own sites takes from the shared block.
    elim = (KtSeK_se @ np.linalg.solve(Shat_inv_ee, KtSeK_se.T) if e.size
            else np.zeros((s.size, s.size)))
    if s.size:
        var[s] = np.diag(np.linalg.inv(n_exp * (KtSeK[np.ix_(s, s)] - elim)
                                       + Sa_inv[np.ix_(s, s)]))
    if e.size:
        others = n_exp * KtSeK[np.ix_(s, s)] + Sa_inv[np.ix_(s, s)] - (n_exp - 1) * elim
        own_inv = Shat_inv_ee - (KtSeK_se.T @ np.linalg.solve(others, KtSeK_se) if s.size else 0.0)
        var[e] = np.diag(np.linalg.inv(own_inv))
    return {name: np.sqrt(var[span[name]]) for name in terms.names}


def _per_profile(KtSeK_pp: np.ndarray, Sa_sqrt: Sequence[np.ndarray], is_free: Sequence[bool],
                 layout: Layout) -> Tuple[np.ndarray, np.ndarray]:
    """``Kᵀ S_ε⁻¹ K`` on the T and on the H2O deviation, each with the other profile
    retrieved jointly under its prior when that one is free, and multiplied by the
    number of exposures that share the profile.

    The elimination is per exposure, as if both profiles were fitted per exposure;
    for a shared profile this slightly understates what the night measures.
    """
    n = Sa_sqrt[0].shape[0]
    blocks = (slice(0, n), slice(n, 2 * n))
    out = []
    for a, (_, site) in enumerate(_PROFILES):
        b = 1 - a
        KtSeK = KtSeK_pp[blocks[a], blocks[a]]
        if is_free[b]:
            cross = KtSeK_pp[blocks[a], blocks[b]] @ Sa_sqrt[b]
            whitened = np.eye(n) + Sa_sqrt[b].T @ KtSeK_pp[blocks[b], blocks[b]] @ Sa_sqrt[b]
            KtSeK = KtSeK - cross @ np.linalg.solve(whitened, cross.T)
        shared = layout.n_exp and site not in layout.per_exposure
        out.append(KtSeK * (layout.n_exp if shared else 1))
    return out[0], out[1]


def _prewhitened_svd(KtSeK: np.ndarray, Sa_sqrt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Singular values ``λ`` (descending) and right singular vectors ``V`` of
    ``K̃ = S_ε^-½ K S_a^½``, from ``K̃ᵀ K̃ = S_a^½ᵀ Kᵀ S_ε⁻¹ K S_a^½ = V Λ² Vᵀ``."""
    KtK_tilde = Sa_sqrt.T @ KtSeK @ Sa_sqrt
    lam2, V = np.linalg.eigh(0.5 * (KtK_tilde + KtK_tilde.T))
    return np.sqrt(np.clip(lam2[::-1], 0.0, None)), V[:, ::-1]


def _dofs(lam: np.ndarray) -> float:
    """Degrees of freedom for signal, ``d_s = Σ λ² / (1 + λ²)``."""
    lam2 = np.asarray(lam, np.float64) ** 2
    return float(np.sum(lam2 / (1.0 + lam2)))


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def latent_scale(lam: np.ndarray, learning_rate: float) -> np.ndarray:
    """Prior σ of each mode latent for the optimiser, ``learning_rate · min(√(1 + λ²), 30)``.

    Adam moves a parameter by about the learning rate per step, whatever its
    curvature. In these units a step moves a mode by its retrieval σ, ``1/√(1 + λ²)``
    prior σ, but by at least 1/30 of its prior σ: a mode crosses one prior σ in at
    most 30 steps, and the weakly constrained ones are resolved to their posterior.
    On the CRIRES+ example this reaches the per-layer GP's final loss in 40 % of its
    steps; coarser steps (1/10) leave the modes still moving when the fit stops.
    """
    lam = np.asarray(lam, np.float64)
    return learning_rate * np.minimum(_MAX_STEPS_PER_PRIOR_SIGMA, np.sqrt(1.0 + lam ** 2))


def profile_basis(KtSeK: np.ndarray, Sa_sqrt: np.ndarray,
                  min_singular_value: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Profile modes of one profile from ``Kᵀ S_ε⁻¹ K`` on its per-layer deviation and
    the square root ``S_a^½`` of its prior covariance.

    Returns ``(S_a^½ V_k, λ)``: the basis ``(n_layers, k)`` of the modes with
    ``λ ≥ min_singular_value`` (at least one; every mode when it is None), each mode
    signed so its largest layer entry is positive, and all the singular values in
    descending order.
    """
    lam, V = _prewhitened_svd(KtSeK, Sa_sqrt)
    k = (V.shape[1] if min_singular_value is None
         else max(1, int(np.sum(lam >= min_singular_value))))
    basis = Sa_sqrt @ V[:, :k]
    peak = basis[np.argmax(np.abs(basis), axis=0), np.arange(k)]
    return basis * np.sign(peak), lam


def _log_modes(label: str, k: int, lam: np.ndarray, n_shown: int = 6) -> None:
    shown = ", ".join(f"{x:.3g}" for x in lam[:min(k, n_shown)]) + (", …" if k > n_shown else "")
    nxt = f"; next {lam[k]:.2g}" if k < lam.size else ""
    logger.info("%s profile: %d of %d modes fitted (singular values %s%s), DOFS %.2f of %.2f.",
                label, k, lam.size, shown, nxt, _dofs(lam[:k]), _dofs(lam))


def fit_profile_modes(ctx: ModelContext, config: ModelConfig, layout: Layout, obs_err, obs_mask,
                      fit_config: FitConfig, dry_species: Tuple[str, ...]) -> ModelContext:
    """``ctx`` with the bases of the free profiles restricted to the modes the data
    measure (``fit_config.profile_min_singular_value``), each mode's latent scaled for
    the optimiser (:func:`latent_scale`).

    ``K`` is taken at the starting point of the fit, the a priori profiles (the
    reference atmosphere) with every other parameter at its initial value, so the
    modes depend on the data only through the noise and the pixel mask. A pinned
    profile keeps ``S_a^½`` as its basis (its latents stay zero).
    """
    fixed, init = partition_sites(ctx, config, fit_config, dry_species, layout)
    free = frozenset(init)
    is_free = tuple(site in free for _, site in _PROFILES)
    if not any(is_free):
        return ctx
    params = sites_to_params({**fixed, **init}, dry_species)
    Sa_sqrt = (np.asarray(ctx.temp_prior_chol, np.float64), np.asarray(ctx.h2o_prior_chol, np.float64))
    terms = _mean_terms(params, ctx, config, layout, obs_err, obs_mask, free, dry_species,
                        is_free)
    bases = [ctx.temp_basis, ctx.h2o_basis]
    scales = [ctx.temp_latent_sd, ctx.h2o_latent_sd]
    for a, KtSeK in enumerate(_per_profile(terms.pp, Sa_sqrt, is_free, layout)):
        if not is_free[a]:
            continue
        basis, lam = profile_basis(KtSeK, Sa_sqrt[a], fit_config.profile_min_singular_value)
        k = basis.shape[1]
        scale = latent_scale(lam[:k], fit_config.learning_rate)
        bases[a] = jnp.asarray(basis / scale, jnp.float32)          # x_p = (S_a^½ V_k / s) (s w)
        scales[a] = jnp.asarray(scale, jnp.float32)
        _log_modes(_PROFILES[a][0], k, lam)
    return ctx._replace(temp_basis=bases[0], h2o_basis=bases[1],
                        temp_latent_sd=scales[0], h2o_latent_sd=scales[1])


# ---------------------------------------------------------------------------
# Diagnostics of a best fit
# ---------------------------------------------------------------------------

def _free_sites(result) -> FrozenSet[str]:
    _, init = partition_sites(result.context, result.config, result.fit_config,
                              result.dry_species, result.layout)
    return frozenset(init)


def profile_posterior(result) -> ProfileInfo:
    """What a :class:`~enuma.inference.fit.FitResult` measures of the atmosphere: the
    linearised retrieval about its best fit, with the full GP prior ``S_a`` on the T
    and H2O profiles.

    With ``K`` re-evaluated at the best fit, a profile's retrieval covariance is
    ``Ŝ = S_a^½ V (I + Λ²)⁻¹ Vᵀ S_a^½ᵀ``, its averaging kernel ``A = Ŝ Kᵀ S_ε⁻¹ K`` and
    its DOFS ``tr A``, with the other profile and ``x_b`` retrieved jointly. Modes the
    fit pins at the reference keep about their prior σ there, since the spectrum
    barely measures them. The dry-species column offsets get their σ from the same
    ``Ŝ``.
    """
    ctx = result.context
    free = _free_sites(result)
    is_free = tuple(site in free for _, site in _PROFILES)
    Sa_sqrt = (np.asarray(ctx.temp_prior_chol, np.float64), np.asarray(ctx.h2o_prior_chol, np.float64))
    n = Sa_sqrt[0].shape[0]
    KtSeK = (np.zeros((n, n)), np.zeros((n, n)))
    dry, dry_prior = {}, {}
    if any(is_free) or any(site.startswith("dry_vmr_") for site in free):
        terms = _mean_terms(result.params, ctx, result.config, result.layout,
                            jnp.asarray(result.data["err"]), result.obs_mask, free,
                            result.dry_species, is_free)
        KtSeK = _per_profile(terms.pp, Sa_sqrt, is_free, result.layout)
        sigma, span = _nuisance_sigma(terms, result.layout), _spans(terms)
        for name in terms.names:
            if name.startswith("dry_vmr_"):
                species = name[len("dry_vmr_"):]
                dry[species] = float(sigma[name][0])
                dry_prior[species] = float(1.0 / np.sqrt(terms.Sa_inv_b[span[name][0]]))
    t_ref = np.asarray(ctx.t_ref_centers, np.float64)
    fields = {}
    for a, (prefix, unit, to_unit) in enumerate((("temp", "k", t_ref), ("h2o", "dex", 1.0))):
        lam, V = _prewhitened_svd(KtSeK[a], Sa_sqrt[a])
        Shat_sqrt = Sa_sqrt[a] @ V / np.sqrt(1.0 + lam ** 2)
        Shat = Shat_sqrt @ Shat_sqrt.T
        basis = ctx.temp_basis if a == 0 else ctx.h2o_basis
        fields.update({
            f"{prefix}_sigma_prior_{unit}": np.sqrt(np.sum(Sa_sqrt[a] ** 2, axis=1)) * to_unit,
            f"{prefix}_sigma_{unit}": np.sqrt(np.diag(Shat)) * to_unit,
            f"{prefix}_averaging_kernel": np.diag(Shat @ KtSeK[a]),
            f"{prefix}_singular_values": lam,
            f"{prefix}_dofs": _dofs(lam),
            f"{prefix}_modes": int(np.shape(basis)[1]) if is_free[a] else 0,
        })
    return ProfileInfo(z_km=np.asarray(ctx.z_centers, np.float64) / 1e5, **fields,
                       dry_sigma_dex=dry, dry_sigma_prior_dex=dry_prior)


def profile_evidence(result, profile: str, sigmas: Sequence[float],
                     length_scales: Sequence[float], *, noise_floor: float = 0.0) -> np.ndarray:
    """Linearised evidence of other GP hyperparameters for one profile of a
    single-exposure fit, relative to the fit's own prior.

    The forward model is linearised about the best fit ``x̂``, the other profile keeps
    its prior, and ``x_b`` is retrieved jointly. For every ``(σ, ℓ)`` of the grid (σ in
    K for ``profile="t"``, in dex for ``"h2o"``; ℓ in km) it returns
    ``−2 ln Z(σ, ℓ) + 2 ln Z(fit prior)``, shape ``(len(sigmas), len(length_scales))``;
    negative entries are preferred by the data. In prior-whitened coordinates
    ``z = S_a^-½ x_p``, ``−2 ln Z = min_z [χ²(z) + zᵀz] + ln det(I + K̃ᵀK̃)`` up to a
constant.
    ``noise_floor`` adds an error ``noise_floor × (1 − F(x̂))`` in quadrature to the
    noise, to show how much of a preference comes from model error in the line cores.

    The evidence of a single spectrum tends to favour wider priors that absorb such
    model error, so read it as a diagnostic of the model, not as an estimator of the
    hyperparameters.
    """
    if result.layout.n_exp:
        raise NotImplementedError("profile_evidence takes a single-exposure fit.")
    labels = {"t": 0, "h2o": 1}
    if profile not in labels:
        raise ValueError(f"profile must be 't' or 'h2o'; got {profile!r}.")
    a = labels[profile]
    ctx, fc = result.context, result.fit_config
    free = _free_sites(result)
    if _PROFILES[a][1] not in free:
        raise ValueError(f"The {_PROFILES[a][0]} profile is pinned in this fit.")
    nuisance = _nuisance(ctx, result.config, free, result.dry_species)
    KtSeK, KtSe_dy, chi2 = _profile_terms(result.params, ctx, result.config,
                                          jnp.asarray(result.data["err"]), result.obs_mask,
                                          nuisance, flux=jnp.asarray(result.data["flux"]),
                                          noise_floor=noise_floor)
    n = ctx.z_centers.shape[0]
    dev_t, _, dev_h = expand_tp_profiles(ctx, result.params)
    x_hat = np.concatenate([np.asarray(dev_t, np.float64), np.asarray(dev_h, np.float64)])
    keep = np.concatenate([np.arange(n) + b * n for b, (_, site) in enumerate(_PROFILES)
                           if site in free])
    KtSeK, KtSe_dy, x_hat = KtSeK[np.ix_(keep, keep)], KtSe_dy[keep], x_hat[keep]
    Sa_sqrt = [np.asarray(ctx.temp_prior_chol, np.float64), np.asarray(ctx.h2o_prior_chol, np.float64)]

    def neg2_lnz(root: np.ndarray) -> float:
        roots = [root if b == a else Sa_sqrt[b] for b, (_, site) in enumerate(_PROFILES)
                 if site in free]
        L = np.zeros((keep.size, keep.size))
        for i, c in enumerate(roots):
            L[i * n:(i + 1) * n, i * n:(i + 1) * n] = c
        KtK_tilde = L.T @ KtSeK @ L
        z_hat = np.linalg.solve(L, x_hat)                    # the fit, prior-whitened
        g = L.T @ KtSe_dy
        z = np.linalg.solve(np.eye(keep.size) + KtK_tilde, KtK_tilde @ z_hat + g)
        d = z - z_hat
        return (chi2 - 2.0 * g @ d + d @ KtK_tilde @ d + z @ z
                + np.linalg.slogdet(np.eye(keep.size) + KtK_tilde)[1])

    z_km = np.asarray(ctx.z_centers, np.float64) / 1e5
    t_ref = np.asarray(ctx.t_ref_centers, np.float64)
    kernel = fc.temp_gp_kernel if a == 0 else fc.h2o_gp_kernel
    ref = neg2_lnz(Sa_sqrt[a])
    out = np.empty((len(sigmas), len(length_scales)))
    for i, sigma in enumerate(sigmas):
        for j, ell in enumerate(length_scales):
            layer_sigma = sigma / t_ref if a == 0 else sigma
            out[i, j] = neg2_lnz(_prior_chol(z_km, kernel, layer_sigma, ell)) - ref
    return out
