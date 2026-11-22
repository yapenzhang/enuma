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
from scipy import sparse

from enuma.config import FitConfig
from enuma.inference.sites import LINE_SITES, PER_ORDER_SITES, iter_sites, partition_sites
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
    return np.asarray(ctx.temp_prior_chol), np.asarray(ctx.h2o_prior_chol)


class _StateVector(NamedTuple):
    """The free elements of ``x`` at one exposure: the free sites in order, each
    flattened, the profiles as their per-layer deviations."""
    names: Tuple[str, ...]          # the free sites, in the order of iter_sites
    spans: Dict[str, np.ndarray]    # each site's elements, as a mask over x
    Sa_sqrt: np.ndarray             # (m, m) S_a^½: the GP factors on x_p, the prior σ on x_b
    shared: np.ndarray              # (m,) whether a night shares the element (else one per exposure)
    n_exp: int                      # exposures sharing the shared elements; 1 for one exposure


def _build_state_vector(ctx: ModelContext, config: ModelConfig, layout: Layout,
                        free: FrozenSet[str], dry_species: Tuple[str, ...]) -> _StateVector:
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
    return _StateVector(tuple(names), spans, Sa_sqrt,
                        np.concatenate(shared) if shared else np.zeros(0, bool),
                        max(layout.n_exp, 1))


# ---------------------------------------------------------------------------
# Kᵀ S_ε⁻¹ K on the free elements
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("config", "names", "shapes", "dry_species"))
def _weighting_functions(x, tangents, held, ctx, config, names, shapes, dry_species):
    """``F(x)`` and its derivatives along the rows of ``tangents``, each with the
    model's shape: ``x`` is the ``names`` sites, flattened, with the other sites at
    their values in ``held``. ``ctx`` has identity bases, so the profile sites are the
    per-layer deviations. Compiled once per setup and reused for every exposure."""
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])

    def forward(x):
        vals = [x[a:b].reshape(s) for a, b, s in zip(edges[:-1], edges[1:], shapes)]
        return forward_model(sites_to_params({**held, **dict(zip(names, vals))}, dry_species),
                             ctx, config)

    fx, k_jvp = jax.linearize(forward, x)
    return fx, jax.lax.map(k_jvp, tangents, batch_size=_JVP_BATCH)


def _site_columns_K(sites: Dict[str, jnp.ndarray], names: Tuple[str, ...],
                    ctx_layers: ModelContext, config: ModelConfig, dry_species: Tuple[str, ...]):
    """``F`` and the columns of ``K`` along the ``names`` sites, by site: one per element
    of a site that acts on every order; one per coefficient of a per-order site, its
    derivative along that coefficient of every order at once."""
    # form the state vector of the free sites
    pieces = [np.asarray(sites[name]) for name in names]
    # the directions to differentiate along. The per-order sites are block-diagonal, one per coefficient of every order.
    blocks = [np.tile(np.eye(p.shape[1]), (1, p.shape[0])) if name in PER_ORDER_SITES
              else np.eye(p.size) for name, p in zip(names, pieces)]
    # put the block of each site together along the diagnal of a big matrix
    tangents = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)))
    row = col = 0
    for b in blocks:
        tangents[row:row + b.shape[0], col:col + b.shape[1]] = b
        row, col = row + b.shape[0], col + b.shape[1]
    # put to the device to avoid recompling
    x, tangents, held = jax.device_put(
        (np.concatenate([p.ravel() for p in pieces]), tangents,
         {k: np.asarray(v) for k, v in sites.items() if k not in names}),
        jax.devices()[0])
    # compute F(x) and jacobians
    fx, kt = _weighting_functions(x, tangents, held, ctx_layers, config, names,
                                  tuple(p.shape for p in pieces), dry_species)
    # split K at the block boundaries of the sites
    split = np.cumsum([b.shape[0] for b in blocks])[:-1]
    return np.asarray(fx), dict(zip(names, np.split(np.asarray(kt), split)))


def _line_tangents(ctx: ModelContext, config: ModelConfig, names: Tuple[str, ...]):
    """The directions that give the columns of ``K`` of the line sites ``names``, a
    group of lines at a time, and where each column lies.

    A line correction changes the model grid only within the line's core window and
    as far as its wings are taken (``LineCatalog.window``), a stretch that the LSF
    kernel widens and the wavelength solution may shift by its bounds. Elements whose
    stretches of the grid, so widened, do not overlap share no pixel: they are given
    one colour, and one JVP along the sum of their directions holds the column of
    each, apart. The elements of one line (its strength, width and shift) overlap and
    get different colours, and so does a strong line and every line under its wings.

    Returns ``(tangents, colour, rows, cols)``: ``tangents`` ``(n_colours, n)``, one
    direction per colour over the ``n`` elements of ``names``; ``colour`` ``(n,)``; and
    the nonzero entries of ``K``, element ``rows[k]`` at pixel ``cols[k]`` of the
    flattened spectrum.
    """
    tables = ctx.line_tables
    window = np.concatenate([np.asarray(tables.strength_lines.window if name == LINE_SITES[0]
                                        else tables.shape_lines.window) for name in names])
    wave, obs = np.asarray(ctx.model_wave), np.asarray(ctx.obs_wave)
    n_orders, n_pix = obs.shape
    kernel = (np.shape(ctx.lsf_kernel)[0] if config.lsf_profile == "custom"
              else config.lsf_kernel_width) // 2
    # Pixels either side that the wavelength solution may bring in, and one for the bin.
    margin = int(np.ceil(sum(config.wave_prior_pix))) + 2
    lo = np.clip(window[:, 0] - kernel, 0, wave.size - 1)
    hi = np.clip(window[:, 1] + kernel, 1, wave.size)                 # model samples [lo, hi)

    rows, cols = [], []
    step = np.abs(np.asarray(ctx.obs_d_wave))
    for o in range(n_orders):
        reach = margin * step[o].max()
        inside = (wave[hi - 1] >= obs[o, 0] - reach) & (wave[lo] <= obs[o, -1] + reach)
        first = np.maximum(np.searchsorted(obs[o], wave[lo]) - margin, 0)
        last = np.minimum(np.searchsorted(obs[o], wave[hi - 1], side="right") + margin, n_pix)
        length = np.where(inside, np.maximum(last - first, 0), 0)
        total = int(length.sum())
        within = np.arange(total) - np.repeat(np.cumsum(length) - length, length)
        rows.append(np.repeat(np.arange(window.shape[0]), length))
        cols.append(o * n_pix + np.repeat(first, length) + within)
    rows, cols = np.concatenate(rows), np.concatenate(cols)

    # Colours: a stretch of the grid takes the first colour that is free where it starts.
    # The stretches are widened by the pixel margin, in model samples.
    samples = int(np.ceil(margin * np.max(step / np.asarray(ctx.order_d_wave)[:, None]))) + 1
    start, stop = lo - samples, hi + samples
    colour, ends = np.empty(window.shape[0], np.int64), []
    for j in np.argsort(start, kind="stable"):
        for c, end in enumerate(ends):
            if end <= start[j]:
                ends[c], colour[j] = stop[j], c
                break
        else:
            ends.append(stop[j])
            colour[j] = len(ends) - 1
    tangents = (colour[None, :] == np.arange(len(ends))[:, None]).astype(float)
    return tangents, colour, rows, cols


def _line_columns_K(sites: Dict[str, jnp.ndarray], names: Tuple[str, ...], ctx: ModelContext,
                    config: ModelConfig, dry_species: Tuple[str, ...]) -> sparse.csr_matrix:
    """The columns of ``K`` along the line sites ``names``, as the rows of a sparse
    ``(elements, pixels)`` matrix over the flattened spectrum: one JVP per colour of
    :func:`_line_tangents`, in a linearisation of their own, with every other site
    held, so that no tangent passes through the opacity grids."""
    tangents, colour, rows, cols = _line_tangents(ctx, config, names)
    pieces = [np.asarray(sites[name]) for name in names]
    x, directions, held = jax.device_put(
        (np.concatenate([p.ravel() for p in pieces]), tangents,
         {k: np.asarray(v) for k, v in sites.items() if k not in names}),
        jax.devices()[0])
    _, kt = _weighting_functions(x, directions, held, ctx, config, names,
                                 tuple(p.shape for p in pieces), dry_species)
    kt = np.asarray(kt).reshape(tangents.shape[0], -1)
    return sparse.csr_matrix((kt[colour[rows], cols], (rows, cols)),
                             shape=(tangents.shape[1], kt.shape[1]))


def _normal_equations(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                      err, mask, names: Tuple[str, ...], *, flux=None,
                      noise_floor: float = 0.0, layers: bool = True):
    """One exposure's normal equations ``(Kᵀ S_ε⁻¹ K, Kᵀ S_ε⁻¹ (y − F(x)), χ²)`` on
    ``x`` = the ``names`` sites, flattened in order, at ``params``, the profiles as their
    per-layer deviations (``layers``) or as the fit's mode latents. Without the
    observed ``flux`` ``y``, the last two are None.

    A per-order site's element ``(o, k)`` acts on order ``o`` alone, so ``K`` is block
    sparse: one JVP along coefficient ``k`` of every order gives that coefficient's
    columns for all orders. The continuum's columns are in closed form, ``X ⊙ B`` per
    order, the model being ``F = X ⊙ (B c)`` with ``B`` the continuum's B-spline basis
    and ``c`` its weights. The stellar RV and vsini get their own linearisation, so the
    other columns do not carry the stellar template's tangents. So do the line
    corrections, whose columns are local to their line and kept sparse
    (:func:`_line_columns_K`).
    ``noise_floor`` adds an error ``noise_floor × (1 − F(x))`` in quadrature to ``err``.
    """
    sites, ctx_k = params_to_sites(params), ctx
    if layers:
        n = ctx.z_centers.shape[0]
        # The latents (and their σ) are replaced by the layer deviations. ``basis @ latent`` as
        # the model forms them (expand_tp_profiles).
        dev = lambda basis, latent: np.asarray(basis) @ np.asarray(latent)
        sites = {**sites, "t_latent": dev(ctx.temp_basis, params.t_latent),
                 "h2o_latent": dev(ctx.h2o_basis, params.h2o_latent)}
        eye, ones = jnp.asarray(np.eye(n)), jnp.asarray(np.ones(n))
        ctx_k = ctx._replace(temp_basis=eye, h2o_basis=eye, temp_latent_sd=ones,
                             h2o_latent_sd=ones)
    fx, columns = None, {}
    lines = tuple(k for k in names if k in LINE_SITES)
    for group in ([k for k in names if k not in _STELLAR + LINE_SITES and k != "continuum_coeffs"],
                  [k for k in names if k in _STELLAR]):
        if group:
            f, cols = _site_columns_K(sites, tuple(group), ctx_k, config,
                                      tuple(params.dry_vmr_scalars))
            fx = f if fx is None else fx
            columns.update(cols)
    if fx is None:                                  # only the continuum is free
        fx = np.asarray(forward_model(params, ctx, config))
    if "continuum_coeffs" in names:
        # closed form for the continuum's columns, F = X (B c) with B the B-spline basis and c its weights
        # ∂F/∂c = X B
        basis = np.asarray(ctx.cont_bspline_matrix)                           # (pixels, K)
        X = fx / (np.asarray(sites["continuum_coeffs"]) @ basis.T)
        columns["continuum_coeffs"] = X[None] * basis.T[:, None, :]           # (K, orders, pixels)

    use = np.asarray(mask, bool)
    sigma_e = np.sqrt(np.asarray(err)[use] ** 2
                      + (noise_floor * (1.0 - fx[use])) ** 2)                 # √diag S_ε
    k_w = {name: c.reshape(len(c), -1)[:, use.ravel()] / sigma_e               # S_ε^-½ K, transposed
           for name, c in columns.items()}
    dy_w = (None if flux is None
            else (np.asarray(flux)[use] - fx[use]) / sigma_e)                 # S_ε^-½ (y − F)
    edges = np.cumsum([0] + [int(np.size(sites[name])) for name in names])
    span = {name: np.arange(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    # sites: profiles and dry-species columns
    every = [name for name in names if name not in PER_ORDER_SITES and name not in lines]
    # per-prder sites: wavelength solution, LSF, continuum, stellar RV and vsini, etc.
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
    if lines:
        # The line corrections: sparse columns, against themselves, the sites that act
        # on every order, and each order's own.
        K_l = _line_columns_K(sites, lines, ctx_k, config, tuple(params.dry_vmr_scalars))
        K_l = (K_l.tocsc()[:, np.flatnonzero(use.ravel())] @ sparse.diags(1.0 / sigma_e)).tocsr()
        l = np.concatenate([span[name] for name in lines])
        KtSeK[np.ix_(l, l)] = (K_l @ K_l.T).toarray()
        KtSeK[np.ix_(l, g)] = K_l @ G.T
        KtSeK[np.ix_(g, l)] = KtSeK[np.ix_(l, g)].T
        if local:
            by_order = K_l.tocsc()
            for o in range(use.shape[0]):
                rows = np.flatnonzero(order == o)
                cols = np.concatenate([span[name].reshape(use.shape[0], -1)[o] for name in local])
                L = np.concatenate([k_w[name][:, rows] for name in local])
                KtSeK[np.ix_(l, cols)] = by_order[:, rows] @ L.T
                KtSeK[np.ix_(cols, l)] = KtSeK[np.ix_(l, cols)].T
        if dy_w is not None:
            KtSe_dy[l] = K_l @ dy_w
    if dy_w is None:
        return KtSeK, None, None
    return KtSeK, KtSe_dy, float(dy_w @ dy_w)


def _middle_exposure(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                     layout: Layout, err, mask):
    """``(params, ctx, err, mask)`` of the single exposure, or of the middle exposure of
    a night, whose ``Kᵀ S_ε⁻¹ K`` stands in for that of every exposure."""
    if not layout.n_exp:
        return params, ctx, err, mask
    i = layout.n_exp // 2
    p_i, c_i = next(exposures(params, ctx, config, layout, [i]))
    return p_i, c_i, err[i], mask[i]


def gauss_newton_blocks(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                        layout: Layout, err, mask, names: Tuple[str, ...]
                        ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``Kᵀ S_ε⁻¹ K`` of every exposure on the ``names`` sites at ``params``, along the
    fit's own coordinates: the profiles' mode latents, the other sites as they are.

    Returns one ``(index, KᵀS_ε⁻¹K)`` per exposure, ``index`` locating its elements in
    the vector of all the ``names`` sites, each flattened with its full shape: a
    per-exposure site's leading exposure axis included, so a night's elements shared
    by every exposure appear in every block and an exposure's own ones in its block
    alone. For a night each ``KᵀS_ε⁻¹K`` is a function to call for the matrix, so that
    the matrices of the exposures need not all be held at once.
    """
    if not layout.n_exp:
        KtSeK = _normal_equations(params, ctx, config, err, mask, names, layers=False)[0]
        return [(np.arange(KtSeK.shape[0]), KtSeK)]
    sites = params_to_sites(params)
    own = [name in layout.per_exposure for name in names]
    size = [int(np.size(sites[name])) // (layout.n_exp if o else 1) for name, o in zip(names, own)]
    start = np.cumsum([0] + [n * (layout.n_exp if o else 1) for n, o in zip(size, own)])
    blocks = []
    for i, (p_i, c_i) in enumerate(exposures(params, ctx, config, layout)):
        index = np.concatenate([a + (i * n if o else 0) + np.arange(n)
                                for a, n, o in zip(start[:-1], size, own)])
        blocks.append((index, partial(
            lambda p, c, e, m: _normal_equations(p, c, config, e, m, names, layers=False)[0],
            p_i, c_i, err[i], mask[i])))
    return blocks


# ---------------------------------------------------------------------------
# One block of Ŝ, with the other free elements retrieved jointly
# ---------------------------------------------------------------------------

def _marginal_information(KtSeK: np.ndarray, Sa_sqrt: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``K_kᵀ S_y⁻¹ K_k``, the information on the elements ``keep`` (a mask over ``x``)
    with every other element ``r`` marginalised over its prior (retrieved jointly),
    ``S_y = S_ε + K_r S_a,r K_rᵀ``. With ``S_a,k⁻¹`` added it is the inverse of the
    ``keep`` block of ``Ŝ``.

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


def _site_information(KtSeK: np.ndarray, state: _StateVector, site: str) -> np.ndarray:
    """``K_kᵀ S_y⁻¹ K_k`` of the whole fit on the elements of ``site``, with every other
    free element of the fit marginalised (:func:`_marginal_information`), from one
    exposure's ``Kᵀ S_ε⁻¹ K`` on the elements of ``state`` (for a night, that of its
    middle exposure).

    A night has N copies of one exposure's ``Kᵀ S_ε⁻¹ K``. A site the night shares sees
    all N, each with that exposure's own sites retrieved jointly; one exposure's own
    site sees the shared sites as the other N − 1 exposures constrain them too.
    """
    keep, shared, n_exp = state.spans[site], state.shared, state.n_exp
    if not shared.any():                    # every site per exposure: independent exposures
        return _marginal_information(KtSeK, state.Sa_sqrt, keep)
    if shared.all():                        # a single exposure, or nothing per exposure
        return _marginal_information(n_exp * KtSeK, state.Sa_sqrt, keep)
    on_shared = _marginal_information(KtSeK, state.Sa_sqrt, shared)
    if shared[keep].all():
        s = np.flatnonzero(shared)
        return _marginal_information(n_exp * on_shared, state.Sa_sqrt[np.ix_(s, s)], keep[s])
    KtSeK = KtSeK.copy()
    KtSeK[np.ix_(shared, shared)] += (n_exp - 1) * on_shared
    return _marginal_information(KtSeK, state.Sa_sqrt, keep)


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
    lam2 = np.asarray(lam) ** 2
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
    modes depend on the data only through the noise and the pixel mask. For a night it
    is the middle exposure's. A pinned profile keeps ``S_a^½`` as its basis (its
    latents stay zero).
    """
    fixed, init = partition_sites(ctx, config, fit_config, dry_species, layout)
    free = frozenset(init)
    if not any(site in free for _, site in _PROFILES):
        return ctx
    params = sites_to_params({**fixed, **init}, dry_species)
    state = _build_state_vector(ctx, config, layout, free, dry_species)
    p, c, e, m = _middle_exposure(params, ctx, config, layout, obs_err, obs_mask)
    KtSeK = _normal_equations(p, c, config, e, m, state.names)[0]
    bases = [ctx.temp_basis, ctx.h2o_basis]
    scales = [ctx.temp_latent_sd, ctx.h2o_latent_sd]
    for a, ((label, site), Sa_sqrt) in enumerate(zip(_PROFILES, _profile_roots(ctx))):
        if site not in free:
            continue
        basis, lam = profile_basis(_site_information(KtSeK, state, site), Sa_sqrt,
                                   fit_config.profile_min_singular_value)
        k = basis.shape[1]
        bases[a] = jnp.asarray(basis)
        scales[a] = jnp.asarray(np.ones(k))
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
    ``Ŝ``. For a night, ``K`` is that of its middle exposure.
    """
    ctx = result.context
    free = _free_sites(result)
    roots = _profile_roots(ctx)
    n = roots[0].shape[0]
    KtSyK = [np.zeros((n, n)), np.zeros((n, n))]  # K_kᵀ S_y⁻¹ K_k of each profile
    dry, dry_prior = {}, {}
    if (any(site in free for _, site in _PROFILES)
            or any(site.startswith(DRY_PREFIX) for site in free)):
        state = _build_state_vector(ctx, result.config, result.layout, free, result.dry_species)
        p, c, e, m = _middle_exposure(result.params, ctx, result.config, result.layout,
                                      jnp.asarray(result.data["err"]), result.obs_mask)
        KtSeK = _normal_equations(p, c, result.config, e, m, state.names)[0]
        for a, (_, site) in enumerate(_PROFILES):
            if site in free:
                KtSyK[a] = _site_information(KtSeK, state, site)
        for name in state.names:
            if name.startswith(DRY_PREFIX):
                sd = float(np.diag(state.Sa_sqrt)[state.spans[name]][0])
                species = name[len(DRY_PREFIX):]
                dry[species] = float(1.0 / np.sqrt(_site_information(KtSeK, state, name)[0, 0]
                                                   + sd ** -2))
                dry_prior[species] = sd
    t_ref = np.asarray(ctx.t_ref_centers)
    fields = {}
    for a, (prefix, unit, to_unit) in enumerate((("temp", "k", t_ref), ("h2o", "dex", 1.0))):
        lam, V = _prewhitened_svd(KtSyK[a], roots[a])
        Shat_sqrt = roots[a] @ V / np.sqrt(1.0 + lam ** 2)
        Shat = Shat_sqrt @ Shat_sqrt.T
        basis = ctx.temp_basis if a == 0 else ctx.h2o_basis
        fields.update({
            f"{prefix}_sigma_prior_{unit}": np.sqrt(np.sum(roots[a] ** 2, axis=1)) * to_unit,
            f"{prefix}_sigma_{unit}": np.sqrt(np.diag(Shat)) * to_unit,
            f"{prefix}_averaging_kernel": np.diag(Shat @ KtSyK[a]),
            f"{prefix}_singular_values": lam,
            f"{prefix}_dofs": _dofs(lam),
            f"{prefix}_modes": int(np.shape(basis)[1]) if _PROFILES[a][1] in free else 0,
        })
    return ProfileInfo(z_km=np.asarray(ctx.z_centers) / 1e5, **fields,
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
    state = _build_state_vector(ctx, result.config, result.layout, free, result.dry_species)
    KtSeK, KtSe_dy, chi2 = _normal_equations(
        result.params, ctx, result.config, jnp.asarray(result.data["err"]), result.obs_mask,
        state.names, flux=jnp.asarray(result.data["flux"]), noise_floor=noise_floor)
    fitted = [b for b, (_, site) in enumerate(_PROFILES) if site in free]
    keep = np.any([state.spans[_PROFILES[b][1]] for b in fitted], axis=0)
    # At the best fit the other parameters are stationary, so retrieving them jointly
    # leaves the gradient on the profiles unchanged.
    KtSeK, KtSe_dy = _marginal_information(KtSeK, state.Sa_sqrt, keep), KtSe_dy[keep]
    n = ctx.z_centers.shape[0]
    deviations = [np.asarray(ctx.temp_basis) @ np.asarray(result.params.t_latent),
                  np.asarray(ctx.h2o_basis) @ np.asarray(result.params.h2o_latent)]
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

    z_km = np.asarray(ctx.z_centers) / 1e5
    t_ref = np.asarray(ctx.t_ref_centers)
    kernel = fc.temp_gp_kernel if a == 0 else fc.h2o_gp_kernel
    ref = neg2_lnz(roots[a])
    out = np.empty((len(sigmas), len(length_scales)))
    for i, sigma in enumerate(sigmas):
        for j, ell in enumerate(length_scales):
            layer_sigma = sigma / t_ref if a == 0 else sigma
            out[i, j] = neg2_lnz(prior_chol(z_km, kernel, layer_sigma, ell)) - ref
    return out
