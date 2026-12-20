"""The linearisation of the forward model about a fit: the columns of its Jacobian ``K``,
the information ``Kᵀ S_ε⁻¹ K`` and the marginal information of each site.

The notation is that of Rodgers (2000), *Inverse Methods for Atmospheric Sounding:
Theory and Practice*, linearised about a parameter point::

    x      state vector: every free element of the fit, the per-layer T and H2O
           deviations x_p first, then the other free parameters x_b (dry-species
           column offsets, LSF, wavelength solution, continuum, stellar RV, ln vsini)
    S_a    a priori covariance: the GP priors on x_p
           (:meth:`enuma.priors.GaussianProcess.cholesky`), diagonal on x_b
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
"""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.linalg import block_diag

from enuma.backend import on_device
from enuma.constants import C_KMS
from enuma.inference.sites import (
    LINE_SITES,
    LINE_STRENGTH,
    PER_ORDER_SITES,
    STELLAR_SITES,
    registry,
)
from enuma.model.forward import forward_model, profile_deviations
from enuma.state import (
    ModelConfig,
    ModelContext,
    ModelParameters,
    exposures,
    params_to_sites,
    sites_to_params,
)

__all__ = [
    "PROFILES",
    "Information",
    "information",
    "information_matrix",
    "line_columns",
    "middle_exposure",
    "gauss_newton_blocks",
    "best_fit_information",
]

#: The T and H2O profiles, in the order of ``x_p``: ``(label, site, prefix)``, the prefix
#: that of the context's ``<prefix>_basis`` and ``<prefix>_prior_chol``.
PROFILES = (("T", "t_latent", "temp"), ("H2O", "h2o_latent", "h2o"))
# Columns of K pushed through the linearised model at once.
_JVP_BATCH = 16


# ---------------------------------------------------------------------------
# The state vector x, its prior S_a and the information on it
# ---------------------------------------------------------------------------

def _marginal_information(KtSeK: np.ndarray, Sa_sqrt: np.ndarray, keep: np.ndarray
                          ) -> np.ndarray:
    """The information on the elements ``keep`` (a mask over ``x``), every other element
    ``r`` marginalised over its prior: by Woodbury, with ``L = S_a,r^½`` (so that a GP's
    badly conditioned ``S_a⁻¹`` is never formed),
    ``KtSeK_kk − KtSeK_kr L (I + Lᵀ KtSeK_rr L)⁻¹ Lᵀ KtSeK_rk``."""
    rest = ~keep
    KtSeK_kk = KtSeK[np.ix_(keep, keep)]
    if not rest.any():
        return KtSeK_kk
    L = Sa_sqrt[np.ix_(rest, rest)]
    cross = KtSeK[np.ix_(keep, rest)] @ L
    return KtSeK_kk - cross @ np.linalg.solve(
        np.eye(L.shape[0]) + L.T @ KtSeK[np.ix_(rest, rest)] @ L, cross.T)


class Information(NamedTuple):
    """The linearisation of a fit at one exposure: ``Kᵀ S_ε⁻¹ K`` on ``x``, the free sites
    in order, each flattened, the profiles as their per-layer deviations, and the prior
    ``S_a^½`` of every element."""

    #: The free sites, in the order of ``x``.
    names: tuple[str, ...]
    #: Each site's elements, a mask over ``x``.
    spans: dict[str, np.ndarray]
    #: ``(m, m)`` ``S_a^½``: the GP factors on ``x_p``, the prior σ on ``x_b``.
    Sa_sqrt: np.ndarray
    #: ``(m,)`` whether a night shares the element (else it has one per exposure).
    shared: np.ndarray
    #: The exposures that share the shared elements; 1 for a single exposure.
    n_exp: int
    #: ``(m, m)`` ``Kᵀ S_ε⁻¹ K`` of one exposure, for a night that of its middle exposure.
    KtSeK: np.ndarray

    def marginal(self, site: str) -> np.ndarray:
        """``K_kᵀ S_y⁻¹ K_k``, the information of the whole fit on the elements ``k`` of
        ``site``, every other free element ``r`` retrieved jointly:
        ``S_y = S_ε + K_r S_a,r K_rᵀ``, and ``Ŝ_kk⁻¹ = K_kᵀ S_y⁻¹ K_k + S_a,k⁻¹``.

        A night has N copies of one exposure's ``Kᵀ S_ε⁻¹ K``. A site the night shares sees
        all N, each with that exposure's own sites retrieved jointly; one exposure's own
        site sees the shared sites as the other N − 1 exposures constrain them too.
        """
        keep, shared, n_exp = self.spans[site], self.shared, self.n_exp
        if not shared.any():                    # every site per exposure: independent exposures
            return _marginal_information(self.KtSeK, self.Sa_sqrt, keep)
        if shared.all():                        # a single exposure, or nothing per exposure
            return _marginal_information(n_exp * self.KtSeK, self.Sa_sqrt, keep)
        on_shared = _marginal_information(self.KtSeK, self.Sa_sqrt, shared)
        if shared[keep].all():
            s = np.flatnonzero(shared)
            return _marginal_information(n_exp * on_shared, self.Sa_sqrt[np.ix_(s, s)], keep[s])
        KtSeK = self.KtSeK.copy()
        KtSeK[np.ix_(shared, shared)] += (n_exp - 1) * on_shared
        return _marginal_information(KtSeK, self.Sa_sqrt, keep)

    def posterior_sigma(self, site: str) -> np.ndarray:
        """``√diag Ŝ_kk``, the retrieval σ of each element of ``site``, every other free
        element retrieved jointly; for a site with an independent prior on each element
        (the profiles' are in :func:`~enuma.inference.profile_modes.profile_posterior`)."""
        prior = np.diag(self.Sa_sqrt)[self.spans[site]]
        return np.sqrt(np.diag(np.linalg.inv(self.marginal(site) + np.diag(prior ** -2.0))))


def information(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                err: np.ndarray, mask: np.ndarray, names: tuple[str, ...]) -> Information:
    """The :class:`Information` on the sites ``names``, in the order of ``x``, at ``params``:
    ``Kᵀ S_ε⁻¹ K`` of a single exposure or of the middle exposure of a night
    (:func:`middle_exposure`), with the noise σ ``err`` and the pixels ``mask`` of the
    likelihood."""
    sites = registry(tuple(params.dry_vmr_scalars))     # the fit's dry species are params'
    roots = {site: np.asarray(getattr(ctx, f"{prefix}_prior_chol"))
             for _, site, prefix in PROFILES}
    one = config._replace(n_exp=0)                      # the sites' shapes at one exposure
    blocks = []
    for name in names:
        if name in roots:
            blocks.append(roots[name])
        else:
            _, scale = sites[name].normal(ctx, one)
            blocks.append(np.diag(np.broadcast_to(scale, sites[name].shape(ctx, one)).ravel()))
    edges = np.cumsum([0] + [block.shape[0] for block in blocks])
    index = np.arange(edges[-1])
    spans = {name: (index >= a) & (index < b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    # Whether a night shares each element (else it has one per exposure).
    shared = np.repeat([not config.lead(name) for name in names], np.diff(edges))
    p, c, e, m = middle_exposure(params, ctx, config, err, mask)
    return Information(names, spans, block_diag(*blocks), shared, max(config.n_exp, 1),
                       information_matrix(p, c, config, e, m, names))


# ---------------------------------------------------------------------------
# The columns of K and Kᵀ S_ε⁻¹ K
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("config", "names", "shapes"))
def _weighting_functions(x, tangents, held, ctx, config, names, shapes):
    """``F(x)`` and its derivatives along the rows of ``tangents``, each shaped like the
    model: ``x`` holds the ``names`` sites, flattened, the other sites at their values in
    ``held``. Compiled once per setup and reused for every exposure."""
    edges = np.cumsum([0] + [int(np.prod(s, dtype=int)) for s in shapes])

    def forward(x):
        vals = [x[a:b].reshape(s) for a, b, s in zip(edges[:-1], edges[1:], shapes)]
        return forward_model(sites_to_params({**held, **dict(zip(names, vals))}), ctx, config)

    fx, k_jvp = jax.linearize(forward, x)
    return fx, jax.lax.map(k_jvp, tangents, batch_size=_JVP_BATCH)


def _jvp_columns(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                 names: tuple[str, ...], tangents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``F`` and its derivatives along the rows of ``tangents``, directions over the
    ``names`` sites at ``params`` flattened in order, every other site held."""
    sites = params_to_sites(params)
    pieces = [np.asarray(sites[name]) for name in names]
    x, tangents, held = on_device(
        (np.concatenate([p.ravel() for p in pieces]), tangents,
         {k: np.asarray(v) for k, v in sites.items() if k not in names}))
    fx, kt = _weighting_functions(x, tangents, held, ctx, config, names,
                                  tuple(p.shape for p in pieces))
    return np.asarray(fx), np.asarray(kt)


def _line_tangents(ctx: ModelContext, config: ModelConfig, names: tuple[str, ...]):
    """The directions whose JVPs give the columns of ``K`` along the line sites ``names``,
    and where those columns are nonzero.

    A line element changes the model only on its stretch of the grid
    (``CorrectedLines.window``), widened by the LSF kernel and by the most the wavelength
    solution shifts it with every coefficient within ``POLYNOMIAL_N_SIGMA`` σ of its prior
    mean. Elements whose widened stretches do not overlap share no pixel: they get one
    colour, and one JVP along the sum of their directions gives the column of each apart.

    Returns ``(tangents, colour, rows, cols)``: the ``(n_colours, n)`` directions over the
    ``n`` elements of ``names``, the ``(n,)`` colour of each, and the nonzero entries of
    ``K``, element ``rows[k]`` at pixel ``cols[k]`` of the flattened spectrum.
    """
    tables = ctx.line_tables
    window = np.concatenate([np.asarray(tables.lines.window if name == LINE_STRENGTH
                                        else tables.shape_lines.window) for name in names])
    wave, obs = np.asarray(ctx.model_wave), np.asarray(ctx.obs_wave)
    n_orders, n_pix = obs.shape
    kernel = (np.shape(ctx.lsf_kernel)[0] if config.lsf_profile == "custom"
              else config.lsf_kernel_width) // 2
    # Pixels either side that the wavelength solution may bring in (the fit warns of
    # coefficients further out than this allows), and one for the bin.
    margin = int(np.ceil(config.priors.wave_shift.polynomial_bound(config.n_wave_coeffs))) + 2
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
    # The stretches are widened by the pixel margin, in model samples, each c/dv in λ/Δλ.
    samples = int(np.ceil(margin * np.max(step / obs) * C_KMS / float(ctx.model_dv_kms))) + 1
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


def line_columns(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                 names: tuple[str, ...]) -> sparse.csr_matrix:
    """The columns of ``K`` along the line sites ``names`` at ``params``, as the rows of a
    sparse ``(elements, pixels)`` matrix over the flattened spectrum: one JVP per colour of
    elements that share no pixel, in a linearisation of their own, every other site held,
    so that no tangent passes through the opacity grids."""
    tangents, colour, rows, cols = _line_tangents(ctx, config, names)
    _, kt = _jvp_columns(params, ctx, config, names, tangents)
    kt = kt.reshape(tangents.shape[0], -1)
    return sparse.csr_matrix((kt[colour[rows], cols], (rows, cols)),
                             shape=(tangents.shape[1], kt.shape[1]))


def information_matrix(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                       err: np.ndarray, mask: np.ndarray, names: tuple[str, ...], *,
                       layers: bool = True) -> np.ndarray:
    """One exposure's ``Kᵀ S_ε⁻¹ K`` on ``x``, the ``names`` sites at ``params`` flattened in
    order, the profiles as their per-layer deviations (``layers``) or as the fit's mode
    latents; ``err`` and ``mask`` are the noise σ and the pixels of the likelihood.

    A per-order site's element ``(o, k)`` acts on order ``o`` alone, so one JVP along
    coefficient ``k`` of every order gives its columns for all orders. The continuum's
    columns are in closed form, ``∂F/∂c = X ⊙ B`` per order, the model being
    ``F = X ⊙ (B c)`` with ``B`` the B-spline basis and ``c`` its weights. The stellar RV
    and vsini get a linearisation of their own, so that the other columns do not carry the
    template's tangents, and so do the line corrections (:func:`line_columns`).
    """
    params_k, ctx_k = params, ctx
    if layers:
        # The latents are replaced by the layer deviations, as the model forms them.
        t_dev, _, h2o_dex = profile_deviations(params, ctx)
        params_k = params._replace(t_latent=np.asarray(t_dev), h2o_latent=np.asarray(h2o_dex))
        eye = jnp.asarray(np.eye(ctx.z_centers.shape[0]))
        ctx_k = ctx._replace(temp_basis=eye, h2o_basis=eye)
    sites = params_to_sites(params_k)
    lines = tuple(name for name in names if name in LINE_SITES)
    dense = tuple(name for name in names if name not in STELLAR_SITES + LINE_SITES
                  and name != "continuum_coeffs")
    stellar = tuple(name for name in names if name in STELLAR_SITES)
    fx, columns = None, {}
    for group in (dense, stellar):
        if not group:
            continue
        # One direction per element of a site that acts on every order; one per coefficient
        # of a per-order site, along that coefficient of every order.
        pieces = [np.asarray(sites[name]) for name in group]
        blocks = [np.tile(np.eye(p.shape[1]), (1, p.shape[0])) if name in PER_ORDER_SITES
                  else np.eye(p.size) for name, p in zip(group, pieces)]
        f, kt = _jvp_columns(params_k, ctx_k, config, group, block_diag(*blocks))
        fx = f if fx is None else fx
        # Split K at the block boundaries of the sites.
        split = np.cumsum([b.shape[0] for b in blocks])[:-1]
        columns.update(zip(group, np.split(kt, split)))
    if fx is None:                                  # only the continuum and the lines are free
        fx = np.asarray(forward_model(params, ctx, config))
    if "continuum_coeffs" in names:
        basis = np.asarray(ctx.cont_bspline_matrix)                           # (pixels, K)
        X = fx / (np.asarray(sites["continuum_coeffs"]) @ basis.T)
        columns["continuum_coeffs"] = X[None] * basis.T[:, None, :]           # (K, orders, pixels)

    use = np.asarray(mask, bool)
    sigma_e = np.asarray(err)[use]                                            # √diag S_ε
    # (S_ε^-½ K)ᵀ of each site on the pixels used.
    k_w = {name: c.reshape(len(c), -1)[:, use.ravel()] / sigma_e for name, c in columns.items()}
    edges = np.cumsum([0] + [int(np.size(sites[name])) for name in names])
    span = {name: np.arange(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    # The sites that act on every order (g, G), and those that act per order.
    every = [name for name in names if name not in PER_ORDER_SITES and name not in lines]
    local = [name for name in names if name in PER_ORDER_SITES]
    g = np.concatenate([span[name] for name in every] + [np.zeros(0, int)])
    G = np.concatenate([k_w[name] for name in every] + [np.zeros((0, sigma_e.size))])
    KtSeK = np.zeros((edges[-1], edges[-1]))
    KtSeK[np.ix_(g, g)] = G @ G.T
    order = np.nonzero(use)[0]
    # Every order's pixels, the elements of the per-order sites that act on it, and
    # their columns there.
    per_order = []
    for o in range(use.shape[0] if local else 0):
        rows = np.flatnonzero(order == o)
        cols = np.concatenate([span[name].reshape(use.shape[0], -1)[o] for name in local])
        L = np.concatenate([k_w[name][:, rows] for name in local])            # order o's columns
        per_order.append((rows, cols, L))
        KtSeK[np.ix_(cols, cols)] = L @ L.T
        KtSeK[np.ix_(cols, g)] = L @ G[:, rows].T
        KtSeK[np.ix_(g, cols)] = KtSeK[np.ix_(cols, g)].T
    if lines:
        # The line corrections: sparse columns, against themselves, the sites that act
        # on every order, and each order's own.
        K_l = line_columns(params_k, ctx_k, config, lines)
        K_l = (K_l.tocsc()[:, np.flatnonzero(use.ravel())] @ sparse.diags(1.0 / sigma_e)).tocsr()
        at_lines = np.concatenate([span[name] for name in lines])
        KtSeK[np.ix_(at_lines, at_lines)] = (K_l @ K_l.T).toarray()
        KtSeK[np.ix_(at_lines, g)] = K_l @ G.T
        KtSeK[np.ix_(g, at_lines)] = KtSeK[np.ix_(at_lines, g)].T
        if per_order:
            by_order = K_l.tocsc()
            for rows, cols, L in per_order:
                KtSeK[np.ix_(at_lines, cols)] = by_order[:, rows] @ L.T
                KtSeK[np.ix_(cols, at_lines)] = KtSeK[np.ix_(at_lines, cols)].T
    return KtSeK


def middle_exposure(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                    err: np.ndarray, mask: np.ndarray
                    ) -> tuple[ModelParameters, ModelContext, np.ndarray, np.ndarray]:
    """``(params, ctx, err, mask)`` of a single exposure as given, or of the middle exposure
    of a night, whose ``Kᵀ S_ε⁻¹ K`` stands in for that of every exposure."""
    if not config.n_exp:
        return params, ctx, err, mask
    i = config.n_exp // 2
    p_i, c_i = next(exposures(params, ctx, config, indices=[i]))
    return p_i, c_i, err[i], mask[i]


def gauss_newton_blocks(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                        err: np.ndarray, mask: np.ndarray, names: tuple[str, ...]
                        ) -> list[tuple[np.ndarray, Callable[[], np.ndarray]]]:
    """``Kᵀ S_ε⁻¹ K`` of every exposure on the ``names`` sites at ``params``, along the fit's
    own coordinates: the profiles' mode latents, the other sites as they are.

    Returns one ``(index, KtSeK)`` per exposure. ``index`` locates the exposure's elements in
    the vector of all the ``names`` sites, each flattened with its full shape, a
    per-exposure site's leading axis included; ``KtSeK()`` computes the matrix over them, so
    that the matrices of a night's exposures need not all be held at once.
    """
    sites = params_to_sites(params)
    own = [bool(config.lead(name)) for name in names]   # whether it has one value per exposure
    size = [int(np.size(sites[name])) // (config.n_exp if o else 1) for name, o in zip(names, own)]
    start = np.cumsum([0] + [n * (config.n_exp if o else 1) for n, o in zip(size, own)])
    if config.n_exp:
        exposure_data = [(p, c, err[i], mask[i])
                         for i, (p, c) in enumerate(exposures(params, ctx, config))]
    else:
        exposure_data = [(params, ctx, err, mask)]
    blocks = []
    for i, (p, c, e, m) in enumerate(exposure_data):
        index = np.concatenate([a + (i * n if o else 0) + np.arange(n)
                                for a, n, o in zip(start[:-1], size, own)])
        blocks.append((index, partial(information_matrix, p, c, config, e, m, names,
                                      layers=False)))
    return blocks


def best_fit_information(result) -> Information:
    """The :class:`Information` about the best fit of a
    :class:`~enuma.inference.result.FitResult` on its free sites, ``K`` re-evaluated there,
    for a night at its middle exposure."""
    return information(result.params, result.context, result.config, result.obs_err,
                       result.obs_mask, result.free_sites)
