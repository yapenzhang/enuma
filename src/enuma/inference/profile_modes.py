"""Profile modes: the directions of the T and H2O profiles that a spectrum measures.

The notation is that of Rodgers (2000), *Inverse Methods for Atmospheric Sounding:
Theory and Practice*, linearised about a parameter point::

    x      state vector: every free element of the fit, the per-layer T and H2O
           deviations x_p first, then the other free parameters x_b (dry-species
           column offsets, LSF, wavelength solution, continuum, stellar RV, vsini)
    S_a    a priori covariance: the GP priors on x_p
           (:func:`enuma.model.profile.build_profile_priors`), diagonal on x_b
    y      the observed spectrum, S_ε its noise covariance (diagonal, err²)
    F(x)   the forward model, K = ∂F/∂x its weighting functions (Jacobian)
    Ŝ      retrieval covariance (Kᵀ S_ε⁻¹ K + S_a⁻¹)⁻¹
    A      averaging kernel Ŝ Kᵀ S_ε⁻¹ K
    K̃      pre-whitened weighting functions S_ε^-½ K S_a^½ = U Λ Vᵀ
    λ_i    singular values of K̃
    d_s    degrees of freedom for signal (DOFS), tr A = Σ λ_i² / (1 + λ_i²)

In the code ``KtSeK`` is ``Kᵀ S_ε⁻¹ K``, ``Sa_sqrt`` is ``S_a^½`` (for a profile the
Cholesky factor ``*_prior_chol``; any square root gives the same ``λ_i`` and modes),
``Shat`` is ``Ŝ`` and ``lam`` is ``λ``.

Everything here is a block of the one ``Ŝ`` of the whole state. The block of the
elements ``k`` (one profile, say), with every other free element ``r`` retrieved
jointly, is::

    Ŝ_kk = (K_kᵀ S_y⁻¹ K_k + S_a,k⁻¹)⁻¹,    S_y = S_ε + K_r S_a,r K_rᵀ

The others' prior uncertainty enters as extra noise, correlated across pixels
(Rodgers's forward-model parameters ``b``), so each profile is a retrieval of the
standard form with ``S_ε`` replaced by ``S_y``: below, ``K̃`` and ``λ_i`` are those of
``S_y^-½ K_k S_a,k^½``.

In prior-whitened coordinates, ``x_p = S_a^½ z``, the spectrum measures the component
of ``z`` along ``v_i`` (column ``i`` of ``V``) ``λ_i²`` times as precisely as the prior
knows it: its retrieval variance is ``1 / (1 + λ_i²)``, its averaging-kernel
eigenvalue ``λ_i² / (1 + λ_i²)``.
The fit retrieves each profile on the reduced state vector of the *modes* with
``λ_i ≥ profile_min_singular_value``, ``x_p = S_a^½ V_k w`` with ``w ~ N(0, I)``
(:func:`fit_profile_modes`); the other components, which the spectrum barely sees,
stay at the a priori, so a profile cannot drift where the spectrum carries no
information.

:func:`profile_posterior` evaluates ``Ŝ`` and ``A`` at a best fit (per-layer σ,
averaging kernels, DOFS, σ of the dry columns), and :func:`profile_evidence` the
linearised evidence of other GP hyperparameters. :func:`gauss_newton_blocks` gives
the same ``Kᵀ S_ε⁻¹ K`` along the fit's own coordinates, the mode amplitudes ``w``,
for the Gauss-Newton steps of the fit (:mod:`enuma.inference.optimizer`).
"""

import logging
from functools import partial
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.inference.sites import PER_ORDER_SITES, iter_sites, partition_sites
from enuma.model.forward import exposures, forward_model
from enuma.model.profile import prior_chol
from enuma.state import (
    DRY_PREFIX,
    Layout,
    ModelConfig,
    ModelContext,
    ModelParameters,
    params_to_sites,
    sites_to_params,
)

__all__ = [
    "ProfileInfo",
    "profile_basis",
    "fit_profile_modes",
    "gauss_newton_blocks",
    "profile_posterior",
    "profile_evidence",
]

logger = logging.getLogger("enuma.inference.profile_modes")

# Exposures of a night whose mean Kᵀ S_ε⁻¹ K sets the modes, evenly spaced.
_MAX_EXPOSURES = 3
# Columns of K pushed through the linearised model at once.
_JVP_BATCH = 16
# (label, site) of the two profiles, in the order of x_p.
_PROFILES = (("T", "t_latent"), ("H2O", "h2o_latent"))
# Sites that act through the stellar template alone.
_STELLAR = ("rv_systemic", "vsini")


# ---------------------------------------------------------------------------
# The state vector x and its prior S_a
# ---------------------------------------------------------------------------

def _profile_roots(ctx: ModelContext) -> Tuple[np.ndarray, np.ndarray]:
    """``S_a^½`` of the T and of the H2O deviation, in the order of ``_PROFILES``."""
    return (np.asarray(ctx.temp_prior_chol, np.float64),
            np.asarray(ctx.h2o_prior_chol, np.float64))


class _State(NamedTuple):
    """The free elements of ``x`` at one exposure: the free sites in order, each
    flattened, the profiles as their per-layer deviations."""
    names: Tuple[str, ...]          # the free sites, in the order of iter_sites
    spans: Dict[str, np.ndarray]    # each site's elements, as a mask over x
    Sa_sqrt: np.ndarray             # (m, m) S_a^½: the GP factors on x_p, the prior σ on x_b
    shared: np.ndarray              # (m,) whether a night shares the element (else one per exposure)


def _state(ctx: ModelContext, config: ModelConfig, layout: Layout, free: FrozenSet[str],
           dry_species: Tuple[str, ...]) -> _State:
    """The ``free`` sites as the elements of ``x``, with their prior ``S_a^½``."""
    roots = dict(zip((site for _, site in _PROFILES), _profile_roots(ctx)))
    names, blocks, shared = [], [], []
    for site in iter_sites(dry_species):
        if site.name not in free:
            continue
        if site.name in roots:
            root = roots[site.name]
        else:
            _, sd = site.normal(ctx, config)
            root = np.diag(np.broadcast_to(sd, np.shape(site.init(ctx, config, Layout()))).ravel())
        names.append(site.name)
        blocks.append(root)
        shared.append(np.full(root.shape[0], not (layout.n_exp and site.name in layout.per_exposure)))
    index = np.arange(sum(root.shape[0] for root in blocks))
    Sa_sqrt, spans, start = np.zeros((index.size, index.size)), {}, 0
    for name, root in zip(names, blocks):
        end = start + root.shape[0]
        Sa_sqrt[start:end, start:end] = root
        spans[name] = (index >= start) & (index < end)
        start = end
    return _State(tuple(names), spans, Sa_sqrt, np.concatenate(shared) if shared else np.zeros(0, bool))


# ---------------------------------------------------------------------------
# Kᵀ S_ε⁻¹ K on the free elements
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("config", "names", "shapes", "dry_species"))
def _weighting_functions(x, tangents, sites, ctx, config, names, shapes, dry_species):
    """``F(x)`` and its derivatives along the rows of ``tangents``, each with the
    model's shape: ``x`` is the ``names`` sites, flattened, with the other sites at
    their values in ``sites``. ``ctx`` has identity bases, so the profile sites are the
    per-layer deviations. Compiled once per setup and reused for every exposure."""
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])

    def forward(x):
        vals = [x[a:b].reshape(s) for a, b, s in zip(edges[:-1], edges[1:], shapes)]
        return forward_model(sites_to_params({**sites, **dict(zip(names, vals))}, dry_species),
                             ctx, config)

    fx, k_jvp = jax.linearize(forward, x)
    return fx, jax.lax.map(k_jvp, tangents, batch_size=_JVP_BATCH)


def _site_columns(sites: Dict[str, jnp.ndarray], names: Tuple[str, ...], ctx_layers: ModelContext,
                  config: ModelConfig, dry_species: Tuple[str, ...]):
    """``F`` and the columns of ``K`` along the ``names`` sites, by site: one per element
    of a site that acts on every order; one per coefficient of a per-order site, its
    derivative along that coefficient of every order at once."""
    pieces = [np.asarray(sites[name], np.float32) for name in names]
    blocks = [np.tile(np.eye(p.shape[1]), (1, p.shape[0])) if name in PER_ORDER_SITES
              else np.eye(p.size) for name, p in zip(names, pieces)]
    tangents = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)))
    row = col = 0
    for b in blocks:
        tangents[row:row + b.shape[0], col:col + b.shape[1]] = b
        row, col = row + b.shape[0], col + b.shape[1]
    # Committed to the device and strongly typed, as the fit's results are and its
    # initial values are not: otherwise K compiles again for the posterior. Converted
    # by NumPy, which compiles nothing.
    x, tangents, held = jax.device_put(
        (np.concatenate([p.ravel() for p in pieces]), tangents.astype(np.float32),
         {k: np.asarray(v, np.float32) for k, v in sites.items() if k not in names}),
        jax.devices()[0])
    fx, kt = _weighting_functions(x, tangents, held, ctx_layers, config, names,
                                  tuple(p.shape for p in pieces), dry_species)
    split = np.cumsum([b.shape[0] for b in blocks])[:-1]
    return np.asarray(fx, np.float64), dict(zip(names, np.split(np.asarray(kt, np.float64), split)))


def _measurement_terms(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                       err, mask, names: Tuple[str, ...], *, flux=None,
                       noise_floor: float = 0.0, layers: bool = True):
    """One exposure's ``Kᵀ S_ε⁻¹ K`` on ``x`` = the ``names`` sites, flattened in order,
    at ``params``, the profiles as their per-layer deviations (``layers``) or as the
    fit's mode latents; and, given the observed ``flux`` ``y``,
    ``Kᵀ S_ε⁻¹ (y − F(x))`` and the χ².

    A per-order site's element ``(o, k)`` acts on order ``o`` alone, so ``K`` is block
    sparse: one JVP along coefficient ``k`` of every order gives that coefficient's
    columns for all orders. The continuum's columns are in closed form, ``X ⊙ B`` per
    order, the model being ``F = X ⊙ (B c)`` with ``B`` the continuum's B-spline basis
    and ``c`` its weights. The stellar RV and vsini get their own linearisation, so the
    other columns do not carry the stellar template's tangents.
    ``noise_floor`` adds an error ``noise_floor × (1 − F(x))`` in quadrature to ``err``.
    """
    sites, ctx_k = params_to_sites(params), ctx
    if layers:
        n = ctx.z_centers.shape[0]
        # The latents (and their σ) are replaced by the layer deviations: their shapes
        # change once the modes are chosen and would recompile K. ``basis @ latent`` as
        # the model forms them (expand_tp_profiles), in NumPy.
        dev = lambda basis, latent: np.asarray(basis, np.float64) @ np.asarray(latent, np.float64)
        sites = {**sites, "t_latent": dev(ctx.temp_basis, params.t_latent),
                 "h2o_latent": dev(ctx.h2o_basis, params.h2o_latent)}
        eye, ones = jnp.asarray(np.eye(n, dtype=np.float32)), jnp.asarray(np.ones(n, np.float32))
        ctx_k = ctx._replace(temp_basis=eye, h2o_basis=eye, temp_latent_sd=ones,
                             h2o_latent_sd=ones)
    fx, columns = None, {}
    for group in ([k for k in names if k not in _STELLAR and k != "continuum_coeffs"],
                  [k for k in names if k in _STELLAR]):
        if group:
            f, cols = _site_columns(sites, tuple(group), ctx_k, config,
                                    tuple(params.dry_vmr_scalars))
            fx = f if fx is None else fx
            columns.update(cols)
    if fx is None:                                  # only the continuum is free
        fx = np.asarray(forward_model(params, ctx, config), np.float64)
    if "continuum_coeffs" in names:
        basis = np.asarray(ctx.cont_bspline_matrix, np.float64)               # (pixels, K)
        X = fx / (np.asarray(sites["continuum_coeffs"], np.float64) @ basis.T)
        columns["continuum_coeffs"] = X[None] * basis.T[:, None, :]           # (K, orders, pixels)

    use = np.asarray(mask, bool)
    sigma_e = np.sqrt(np.asarray(err, np.float64)[use] ** 2
                      + (noise_floor * (1.0 - fx[use])) ** 2)                 # √diag S_ε
    k_w = {name: c.reshape(len(c), -1)[:, use.ravel()] / sigma_e               # S_ε^-½ K, transposed
           for name, c in columns.items()}
    dy_w = (None if flux is None
            else (np.asarray(flux, np.float64)[use] - fx[use]) / sigma_e)     # S_ε^-½ (y − F)
    edges = np.cumsum([0] + [int(np.size(sites[name])) for name in names])
    span = {name: np.arange(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    every = [name for name in names if name not in PER_ORDER_SITES]
    local = [name for name in names if name in PER_ORDER_SITES]
    g = np.concatenate([span[name] for name in every] + [np.zeros(0, int)])
    G = np.concatenate([k_w[name] for name in every] + [np.zeros((0, sigma_e.size))])
    KtSeK, KtSe_dy = np.zeros((edges[-1], edges[-1])), np.zeros(edges[-1])
    KtSeK[np.ix_(g, g)] = G @ G.T
    if dy_w is not None:
        KtSe_dy[g] = G @ dy_w
    order = np.nonzero(use)[0]
    for o in range(use.shape[0] if local else 0):
        rows = order == o
        cols = np.concatenate([span[name].reshape(use.shape[0], -1)[o] for name in local])
        L = np.concatenate([k_w[name][:, rows] for name in local])            # order o's columns
        KtSeK[np.ix_(cols, cols)] = L @ L.T
        KtSeK[np.ix_(cols, g)] = L @ G[:, rows].T
        KtSeK[np.ix_(g, cols)] = KtSeK[np.ix_(cols, g)].T
        if dy_w is not None:
            KtSe_dy[cols] = L @ dy_w[rows]
    if dy_w is None:
        return KtSeK, None, None
    return KtSeK, KtSe_dy, float(dy_w @ dy_w)


def _exposures(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
               layout: Layout, err, mask):
    """``(params, ctx, err, mask)`` of the single exposure, or of up to
    ``_MAX_EXPOSURES`` evenly spaced exposures of a night."""
    if not layout.n_exp:
        return [(params, ctx, err, mask)]
    picks = np.unique(np.round(np.linspace(0, layout.n_exp - 1,
                                           min(layout.n_exp, _MAX_EXPOSURES))).astype(int))
    return [(p_i, c_i, err[i], mask[i])
            for i, (p_i, c_i) in zip(picks, exposures(params, ctx, config, layout, picks))]


class _Terms(NamedTuple):
    """``Kᵀ S_ε⁻¹ K`` of one exposure on every free element (the mean over the sampled
    exposures of a night)."""
    state: _State
    KtSeK: np.ndarray               # (m, m)
    n_exp: int                      # exposures sharing the shared elements; 1 for one exposure


def _mean_terms(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                layout: Layout, err, mask, free: FrozenSet[str],
                dry_species: Tuple[str, ...]) -> _Terms:
    """``Kᵀ S_ε⁻¹ K`` of one exposure on the ``free`` sites (the mean over the sampled
    exposures of a night)."""
    state = _state(ctx, config, layout, free, dry_species)
    KtSeK = np.mean([_measurement_terms(p, c, config, e, m, state.names)[0]
                     for p, c, e, m in _exposures(params, ctx, config, layout, err, mask)],
                    axis=0)
    return _Terms(state, KtSeK, max(layout.n_exp, 1))


def gauss_newton_blocks(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                        layout: Layout, err, mask, names: Tuple[str, ...]
                        ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``Kᵀ S_ε⁻¹ K`` of every exposure on the ``names`` sites at ``params``, along the
    fit's own coordinates: the profiles' mode latents, the other sites as they are.

    Returns one ``(index, KᵀS_ε⁻¹K)`` per exposure, ``index`` locating its elements in
    the vector of all the ``names`` sites, each flattened with its full shape: a
    per-exposure site's leading exposure axis included, so a night's elements shared
    by every exposure appear in every block and an exposure's own ones in its block
    alone.
    """
    if not layout.n_exp:
        KtSeK = _measurement_terms(params, ctx, config, err, mask, names, layers=False)[0]
        return [(np.arange(KtSeK.shape[0]), KtSeK)]
    sites = params_to_sites(params)
    own = [name in layout.per_exposure for name in names]
    size = [int(np.size(sites[name])) // (layout.n_exp if o else 1) for name, o in zip(names, own)]
    start = np.cumsum([0] + [n * (layout.n_exp if o else 1) for n, o in zip(size, own)])
    blocks = []
    for i, (p_i, c_i) in enumerate(exposures(params, ctx, config, layout)):
        KtSeK = _measurement_terms(p_i, c_i, config, err[i], mask[i], names, layers=False)[0]
        index = np.concatenate([a + (i * n if o else 0) + np.arange(n)
                                for a, n, o in zip(start[:-1], size, own)])
        blocks.append((index, KtSeK))
    return blocks


# ---------------------------------------------------------------------------
# One block of Ŝ, with the other free elements retrieved jointly
# ---------------------------------------------------------------------------

def _retrieved_jointly(KtSeK: np.ndarray, Sa_sqrt: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``K_kᵀ S_y⁻¹ K_k`` on the elements ``keep`` (a mask over ``x``) with every other
    element ``r`` retrieved jointly under its prior, ``S_y = S_ε + K_r S_a,r K_rᵀ``.
    With ``S_a,k⁻¹`` added it is the inverse of the ``keep`` block of ``Ŝ``.

    By Woodbury, with ``L = S_a,r^½`` (so a GP's badly conditioned ``S_a⁻¹`` is never
    formed), ``K_kᵀS_ε⁻¹K_k − K_kᵀS_ε⁻¹K_r L (I + Lᵀ K_rᵀS_ε⁻¹K_r L)⁻¹ Lᵀ K_rᵀS_ε⁻¹K_k``.
    """
    rest = ~keep
    KtSeK_kk = KtSeK[np.ix_(keep, keep)]
    if not rest.any():
        return KtSeK_kk
    L = Sa_sqrt[np.ix_(rest, rest)]
    cross = KtSeK[np.ix_(keep, rest)] @ L
    return KtSeK_kk - cross @ np.linalg.solve(
        np.eye(L.shape[0]) + L.T @ KtSeK[np.ix_(rest, rest)] @ L, cross.T)


def _information_on(terms: _Terms, site: str) -> np.ndarray:
    """``K_kᵀ S_y⁻¹ K_k`` of the whole fit on the elements of ``site``, with every other
    free element of the fit retrieved jointly (:func:`_retrieved_jointly`).

    A night has N copies of one exposure's ``Kᵀ S_ε⁻¹ K``. A site the night shares sees
    all N, each with that exposure's own sites retrieved jointly; one exposure's own
    site sees the shared sites as the other N − 1 exposures constrain them too.
    """
    state, KtSeK, n_exp = terms.state, terms.KtSeK, terms.n_exp
    keep, shared = state.spans[site], state.shared
    if not shared.any():                    # every site per exposure: independent exposures
        return _retrieved_jointly(KtSeK, state.Sa_sqrt, keep)
    if shared.all():                        # a single exposure, or nothing per exposure
        return _retrieved_jointly(n_exp * KtSeK, state.Sa_sqrt, keep)
    on_shared = _retrieved_jointly(KtSeK, state.Sa_sqrt, shared)
    if shared[keep].all():
        s = np.flatnonzero(shared)
        return _retrieved_jointly(n_exp * on_shared, state.Sa_sqrt[np.ix_(s, s)], keep[s])
    KtSeK = KtSeK.copy()
    KtSeK[np.ix_(shared, shared)] += (n_exp - 1) * on_shared
    return _retrieved_jointly(KtSeK, state.Sa_sqrt, keep)


def _prewhitened_svd(KtSeK: np.ndarray, Sa_sqrt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Singular values ``λ`` (descending) and right singular vectors ``V`` of
    ``K̃ = S_ε^-½ K S_a^½``, from ``K̃ᵀ K̃ = S_a^½ᵀ Kᵀ S_ε⁻¹ K S_a^½ = V Λ² Vᵀ``.

    ``K̃`` itself is never formed: it has a row per pixel, and the ``Kᵀ S_ε⁻¹ K`` passed
    here, with the other elements retrieved jointly (``K_kᵀ S_y⁻¹ K_k``), is no single
    ``K``'s. Squaring the condition number loses only ``λ`` below about 1e-8 ``λ_max``.
    """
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


def fit_profile_modes(ctx: ModelContext, config: ModelConfig, layout: Layout, obs_err, obs_mask,
                      fit_config: FitConfig, dry_species: Tuple[str, ...]) -> ModelContext:
    """``ctx`` with the bases of the free profiles restricted to the modes the data
    measure (``fit_config.profile_min_singular_value``), their latents the mode
    amplitudes ``w ~ N(0, I)``.

    ``K`` is taken at the starting point of the fit, the a priori profiles (the
    reference atmosphere) with every other parameter at its initial value, so the
    modes depend on the data only through the noise and the pixel mask. A pinned
    profile keeps ``S_a^½`` as its basis (its latents stay zero).
    """
    fixed, init = partition_sites(ctx, config, fit_config, dry_species, layout)
    free = frozenset(init)
    if not any(site in free for _, site in _PROFILES):
        return ctx
    params = sites_to_params({**fixed, **init}, dry_species)
    terms = _mean_terms(params, ctx, config, layout, obs_err, obs_mask, free, dry_species)
    bases = [ctx.temp_basis, ctx.h2o_basis]
    scales = [ctx.temp_latent_sd, ctx.h2o_latent_sd]
    for a, ((label, site), Sa_sqrt) in enumerate(zip(_PROFILES, _profile_roots(ctx))):
        if site not in free:
            continue
        basis, lam = profile_basis(_information_on(terms, site), Sa_sqrt,
                                   fit_config.profile_min_singular_value)
        k = basis.shape[1]
        bases[a] = jnp.asarray(np.asarray(basis, np.float32))
        scales[a] = jnp.asarray(np.ones(k, np.float32))
        shown = ", ".join(f"{x:.3g}" for x in lam[:min(k, 6)]) + (", …" if k > 6 else "")
        nxt = f"; next {lam[k]:.2g}" if k < lam.size else ""
        logger.info("%s profile: %d of %d modes fitted (singular values %s%s), DOFS %.2f of %.2f.",
                    label, k, lam.size, shown, nxt, _dofs(lam[:k]), _dofs(lam))
    return ctx._replace(temp_basis=bases[0], h2o_basis=bases[1],
                        temp_latent_sd=scales[0], h2o_latent_sd=scales[1])


# ---------------------------------------------------------------------------
# Diagnostics of a best fit
# ---------------------------------------------------------------------------

class ProfileInfo(NamedTuple):
    """What the spectrum measures of the atmosphere about a best fit: the T and H2O
    profiles and the dry-species columns.

    The linearised retrieval with the full GP prior ``S_a``: per exposure for
    parameters fitted per exposure, over the night for shared ones. A profile the fit
    pins has its prior σ, ``λ = 0`` and no modes. The dry-species σ are from the same
    ``Ŝ``, with every other free parameter retrieved jointly.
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


def _free_sites(result) -> FrozenSet[str]:
    _, init = partition_sites(result.context, result.config, result.fit_config,
                              result.dry_species, result.layout)
    return frozenset(init)


def profile_posterior(result) -> ProfileInfo:
    """What a :class:`~enuma.inference.fit.FitResult` measures of the atmosphere: the
    linearised retrieval about its best fit, with the full GP prior ``S_a`` on the T
    and H2O profiles.

    With ``K`` re-evaluated at the best fit, a profile's retrieval covariance is
    ``Ŝ = S_a^½ V (I + Λ²)⁻¹ Vᵀ S_a^½ᵀ``, its averaging kernel ``A = Ŝ Kᵀ S_y⁻¹ K`` and
    its DOFS ``tr A``, with every other free parameter retrieved jointly. Modes the
    fit pins at the reference keep about their prior σ there, since the spectrum
    barely measures them. The dry-species column offsets get their σ from the same
    ``Ŝ``.
    """
    ctx = result.context
    free = _free_sites(result)
    roots = _profile_roots(ctx)
    n = roots[0].shape[0]
    KtSeK = [np.zeros((n, n)), np.zeros((n, n))]
    dry, dry_prior = {}, {}
    if (any(site in free for _, site in _PROFILES)
            or any(site.startswith(DRY_PREFIX) for site in free)):
        terms = _mean_terms(result.params, ctx, result.config, result.layout,
                            jnp.asarray(result.data["err"]), result.obs_mask, free,
                            result.dry_species)
        for a, (_, site) in enumerate(_PROFILES):
            if site in free:
                KtSeK[a] = _information_on(terms, site)
        for name in terms.state.names:
            if name.startswith(DRY_PREFIX):
                sd = float(np.diag(terms.state.Sa_sqrt)[terms.state.spans[name]][0])
                species = name[len(DRY_PREFIX):]
                dry[species] = float(1.0 / np.sqrt(_information_on(terms, name)[0, 0] + sd ** -2))
                dry_prior[species] = sd
    t_ref = np.asarray(ctx.t_ref_centers, np.float64)
    fields = {}
    for a, (prefix, unit, to_unit) in enumerate((("temp", "k", t_ref), ("h2o", "dex", 1.0))):
        lam, V = _prewhitened_svd(KtSeK[a], roots[a])
        Shat_sqrt = roots[a] @ V / np.sqrt(1.0 + lam ** 2)
        Shat = Shat_sqrt @ Shat_sqrt.T
        basis = ctx.temp_basis if a == 0 else ctx.h2o_basis
        fields.update({
            f"{prefix}_sigma_prior_{unit}": np.sqrt(np.sum(roots[a] ** 2, axis=1)) * to_unit,
            f"{prefix}_sigma_{unit}": np.sqrt(np.diag(Shat)) * to_unit,
            f"{prefix}_averaging_kernel": np.diag(Shat @ KtSeK[a]),
            f"{prefix}_singular_values": lam,
            f"{prefix}_dofs": _dofs(lam),
            f"{prefix}_modes": int(np.shape(basis)[1]) if _PROFILES[a][1] in free else 0,
        })
    return ProfileInfo(z_km=np.asarray(ctx.z_centers, np.float64) / 1e5, **fields,
                       dry_sigma_dex=dry, dry_sigma_prior_dex=dry_prior)


def profile_evidence(result, profile: str, sigmas: Sequence[float],
                     length_scales: Sequence[float], *, noise_floor: float = 0.0) -> np.ndarray:
    """Linearised evidence of other GP hyperparameters for one profile of a
    single-exposure fit, relative to the fit's own prior.

    The forward model is linearised about the best fit ``x̂``, the other profile keeps
    its prior, and every other free parameter is retrieved jointly. For every
    ``(σ, ℓ)`` of the grid (σ in K for ``profile="t"``, in dex for ``"h2o"``; ℓ in km)
    it returns ``−2 ln Z(σ, ℓ) + 2 ln Z(fit prior)``, shape
    ``(len(sigmas), len(length_scales))``; negative entries are preferred by the data.
    In prior-whitened coordinates ``z = S_a^-½ x_p``,
    ``−2 ln Z = min_z [χ²(z) + zᵀz] + ln det(I + K̃ᵀK̃)`` up to a constant.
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
    state = _state(ctx, result.config, result.layout, free, result.dry_species)
    KtSeK, KtSe_dy, chi2 = _measurement_terms(result.params, ctx, result.config,
                                              jnp.asarray(result.data["err"]), result.obs_mask,
                                              state.names, flux=jnp.asarray(result.data["flux"]),
                                              noise_floor=noise_floor)
    fitted = [b for b, (_, site) in enumerate(_PROFILES) if site in free]
    keep = np.any([state.spans[_PROFILES[b][1]] for b in fitted], axis=0)
    # At the best fit the other parameters are stationary, so retrieving them jointly
    # leaves the gradient on the profiles unchanged.
    KtSeK, KtSe_dy = _retrieved_jointly(KtSeK, state.Sa_sqrt, keep), KtSe_dy[keep]
    n = ctx.z_centers.shape[0]
    deviations = [np.asarray(ctx.temp_basis, np.float64) @ np.asarray(result.params.t_latent, np.float64),
                  np.asarray(ctx.h2o_basis, np.float64) @ np.asarray(result.params.h2o_latent, np.float64)]
    x_hat = np.concatenate([deviations[b] for b in fitted])
    roots = _profile_roots(ctx)

    def neg2_lnz(root: np.ndarray) -> float:
        L = np.zeros(KtSeK.shape)
        for i, b in enumerate(fitted):
            L[i * n:(i + 1) * n, i * n:(i + 1) * n] = root if b == a else roots[b]
        KtK_tilde = L.T @ KtSeK @ L
        z_hat = np.linalg.solve(L, x_hat)                    # the fit, prior-whitened
        g = L.T @ KtSe_dy
        z = np.linalg.solve(np.eye(L.shape[0]) + KtK_tilde, KtK_tilde @ z_hat + g)
        d = z - z_hat
        return (chi2 - 2.0 * g @ d + d @ KtK_tilde @ d + z @ z
                + np.linalg.slogdet(np.eye(L.shape[0]) + KtK_tilde)[1])

    z_km = np.asarray(ctx.z_centers, np.float64) / 1e5
    t_ref = np.asarray(ctx.t_ref_centers, np.float64)
    kernel = fc.temp_gp_kernel if a == 0 else fc.h2o_gp_kernel
    ref = neg2_lnz(roots[a])
    out = np.empty((len(sigmas), len(length_scales)))
    for i, sigma in enumerate(sigmas):
        for j, ell in enumerate(length_scales):
            layer_sigma = sigma / t_ref if a == 0 else sigma
            out[i, j] = neg2_lnz(prior_chol(z_km, kernel, layer_sigma, ell)) - ref
    return out
