"""Which line corrections a fit makes, and what it measures of them.

The line tables (:mod:`enuma.model.linelist`) hold every line strong enough to matter
somewhere; a given spectrum measures only some of them. As for the T and H2O profile
modes (:mod:`enuma.inference.profile_modes`), the fit frees a correction only when the
spectrum measures it at least as well as its prior knows it, in Rodgers's notation when
its singular value ``λ`` reaches ``line_min_singular_value``::

    λ_i = σ_a,i · √(k_iᵀ S_ε⁻¹ k_i)

with ``k_i`` the correction's weighting function (the column of ``K``) and ``σ_a,i`` its
prior σ: the change of the spectrum when the correction moves by its prior σ, in units of
the noise, summed in quadrature over the pixels. Its retrieval σ would be
``σ_a,i / √(1 + λ_i²)``. ``k_i`` is taken at the starting point of the fit, so the
selection depends on the data only through the noise and the pixel mask.

For a width, ``λ`` is that of the part of its weighting function which the line's own
strength cannot mimic: a width and a strength both deepen or weaken the wings of a
saturated line, and only the rest tells them apart.

:func:`select_lines` makes the selection, :func:`line_posterior` gives the retrieval σ
of every correction about a best fit (:class:`LineInfo`), and :func:`line_table` lists
the corrections of a fit, line by line.
"""

import logging
from typing import Dict, NamedTuple, Tuple

import numpy as np
from scipy import sparse

from enuma.config import FitConfig
from enuma.inference.profile_modes import (
    _build_state_vector,
    _free_sites,
    _line_columns_K,
    _middle_exposure,
    _normal_equations,
    _site_information,
)
from enuma.inference.sites import LINE_SITES, partition_sites
from enuma.model.lines import LineCatalog, subset_lines
from enuma.state import Layout, ModelConfig, ModelContext, ModelParameters, params_to_sites, sites_to_params

__all__ = [
    "LineInfo",
    "line_singular_values",
    "select_lines",
    "line_posterior",
    "line_table",
]

logger = logging.getLogger("enuma.inference.lines")

_STRENGTH, _WIDTH, _SHIFT = LINE_SITES


def line_singular_values(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                         err, mask, names: Tuple[str, ...], n_exp: int = 1
                         ) -> Dict[str, np.ndarray]:
    """Singular value ``λ`` of every element of the line sites ``names`` at ``params``
    (see the module docstring), for ``n_exp`` exposures like this one sharing the
    corrections."""
    tables = ctx.line_tables
    K = _line_columns_K(params_to_sites(params), names, ctx, config,
                        tuple(params.dry_vmr_scalars))
    use = np.asarray(mask, bool).ravel()
    weight = np.zeros(use.size)
    weight[use] = 1.0 / np.asarray(err).ravel()[use]
    K = (K @ sparse.diags(weight)).tocsr()                        # S_ε^-½ K, transposed
    info = n_exp * np.asarray(K.multiply(K).sum(axis=1)).ravel()  # diag Kᵀ S_ε⁻¹ K
    sizes = {_STRENGTH: tables.prior_strength.shape[0], _WIDTH: tables.prior_width.shape[0],
             _SHIFT: tables.prior_shift.shape[0]}
    edges = np.cumsum([0] + [sizes[name] for name in names])
    span = {name: slice(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    lam = {}
    if _STRENGTH in names:
        lam[_STRENGTH] = np.sqrt(info[span[_STRENGTH]]) * np.asarray(tables.prior_strength)
    if _WIDTH in names:
        info_g = info[span[_WIDTH]].copy()
        if _STRENGTH in names and sizes[_STRENGTH]:
            # Take out what the line's own strength, retrieved with it, accounts for.
            rows_a = np.asarray(tables.strength_lines.row)
            order = np.argsort(rows_a)
            at = np.searchsorted(rows_a[order], np.asarray(tables.shape_lines.row))
            at = np.minimum(at, order.size - 1)
            own = order[at]
            has = rows_a[own] == np.asarray(tables.shape_lines.row)
            K_a, K_g = K[span[_STRENGTH]], K[span[_WIDTH]]
            cross = n_exp * np.asarray(K_g.multiply(K_a[own]).sum(axis=1)).ravel()
            prior = np.asarray(tables.prior_strength)[own] ** -2.0
            info_g -= np.where(has, cross ** 2 / (info[span[_STRENGTH]][own] + prior), 0.0)
        lam[_WIDTH] = np.sqrt(np.clip(info_g, 0.0, None)) * np.asarray(tables.prior_width)
    if _SHIFT in names:
        lam[_SHIFT] = np.sqrt(info[span[_SHIFT]]) * np.asarray(tables.prior_shift)
    return lam


def select_lines(ctx: ModelContext, config: ModelConfig, layout: Layout, obs_err, obs_mask,
                 fit_config: FitConfig, dry_species: Tuple[str, ...]
                 ) -> Tuple[ModelContext, ModelConfig]:
    """``(ctx, config)`` with only the line corrections the data measure: those with
    ``λ ≥ fit_config.line_min_singular_value`` (every one when it is None), the best
    measured ``line_max_parameters`` of them at most.

    A line keeps its width and its shift together, when either is measured. ``K`` is
    taken at the starting point of the fit, for a night at its middle exposure, like
    the profile modes (:func:`~enuma.inference.profile_modes.fit_profile_modes`).
    """
    tables = ctx.line_tables
    if tables is None:
        return ctx, config
    fixed, init = partition_sites(ctx, config, fit_config, dry_species, layout)
    names = tuple(name for name in LINE_SITES if name in init)
    n_s, n_w = tables.prior_strength.shape[0], tables.prior_width.shape[0]
    keep_s = np.full(n_s, _STRENGTH in names)
    keep_w = np.full(n_w, _WIDTH in names or _SHIFT in names)
    shape_sites = sum(name in names for name in (_WIDTH, _SHIFT))
    lam_min, cap = fit_config.line_min_singular_value, fit_config.line_max_parameters
    if names and (lam_min is not None or keep_s.sum() + shape_sites * keep_w.sum() > cap):
        params = sites_to_params({**fixed, **init}, dry_species)
        p, c, e, m = _middle_exposure(params, ctx, config, layout, obs_err, obs_mask)
        lam = line_singular_values(p, c, config, e, m, names, max(layout.n_exp, 1))
        lam_s = lam.get(_STRENGTH, np.zeros(n_s))
        lam_w = np.maximum(lam.get(_WIDTH, np.zeros(n_w)), lam.get(_SHIFT, np.zeros(n_w)))
        if lam_min is not None:
            keep_s &= lam_s >= lam_min
            keep_w &= lam_w >= lam_min
        if keep_s.sum() + shape_sites * keep_w.sum() > cap:
            # The best measured first, a line's width and shift counted together.
            score = np.concatenate([np.where(keep_s, lam_s, -1.0), np.where(keep_w, lam_w, -1.0)])
            cost = np.concatenate([np.ones(n_s, int), np.full(n_w, shape_sites)])
            order = np.argsort(-score, kind="stable")
            kept = order[(np.cumsum(cost[order]) <= cap) & (score[order] >= 0.0)]
            chosen = np.zeros(n_s + n_w, bool)
            chosen[kept] = True
            keep_s, keep_w = chosen[:n_s], chosen[n_s:]
        shown = lambda x, keep: (f"{np.min(x[keep]):.2g}–{np.max(x[keep]):.3g}" if keep.any() else "–")
        logger.info("Line corrections: %d of %d strengths (singular values %s) and %d of %d "
                    "widths/shifts (%s) fitted.", keep_s.sum(), n_s, shown(lam_s, keep_s),
                    keep_w.sum(), n_w, shown(lam_w, keep_w))
    if not (keep_s.any() or keep_w.any()):
        logger.info("No line correction is measured: the lines stay as listed.")
        return ctx._replace(line_tables=None), config._replace(line_corrections=False)
    if keep_s.all() and keep_w.all():
        return ctx, config
    return ctx._replace(line_tables=subset_lines(tables, keep_s, keep_w)), config


class LineInfo(NamedTuple):
    """What a fit measures of its line corrections: the linearised retrieval about the
    best fit, every other free parameter retrieved jointly (for a night, from its middle
    exposure). A site the fit pins has no entries."""
    strength_sigma: np.ndarray          # (n_s,) retrieval σ of ln(S / S_list)
    strength_sigma_prior: np.ndarray    # (n_s,) its prior σ
    width_sigma: np.ndarray             # (n_w,) retrieval σ of ln(γ / γ_list)
    width_sigma_prior: np.ndarray
    shift_sigma: np.ndarray             # (n_w,) retrieval σ of the line shift (km/s)
    shift_sigma_prior: np.ndarray


def line_posterior(result) -> LineInfo:
    """What a :class:`~enuma.inference.fit.FitResult` measures of its line corrections:
    the retrieval σ of each, ``√diag Ŝ`` with ``Ŝ = (Kᵀ S_y⁻¹ K + S_a⁻¹)⁻¹`` and ``K``
    re-evaluated at the best fit, every other free parameter retrieved jointly
    (:func:`~enuma.inference.profile_modes.profile_posterior` does the same for the
    profiles)."""
    ctx = result.context
    free = _free_sites(result)
    names = [name for name in LINE_SITES if name in free]
    out = {name: (np.zeros(0), np.zeros(0)) for name in LINE_SITES}
    if names:
        state = _build_state_vector(ctx, result.config, result.layout, free, result.dry_species)
        p, c, e, m = _middle_exposure(result.params, ctx, result.config, result.layout,
                                      np.asarray(result.data["err"]), result.obs_mask)
        KtSeK = _normal_equations(p, c, result.config, e, m, state.names)[0]
        for name in names:
            prior = np.diag(state.Sa_sqrt)[state.spans[name]]
            info = _site_information(KtSeK, state, name)
            sigma = np.sqrt(np.diag(np.linalg.inv(info + np.diag(prior ** -2.0))))
            out[name] = (sigma, prior)
    return LineInfo(*out[_STRENGTH], *out[_WIDTH], *out[_SHIFT])


def line_table(result) -> Dict[str, np.ndarray]:
    """The line corrections of a :class:`~enuma.inference.fit.FitResult`, one row per
    corrected line, as columns by name: the line (``species``, ``iso``, ``nu`` in cm⁻¹,
    ``wave_nm``, the listed strength ``sw``, its ``row`` in the line list and its peak
    optical depth ``tau_peak``), and each correction with its retrieval σ
    (``log_strength``, ``log_width``, ``shift_kms`` and ``*_sigma``; NaN where the line
    has none). Empty without line corrections."""
    tables = result.context.line_tables
    columns = ("species", "iso", "row", "nu", "wave_nm", "sw", "tau_peak", "log_strength",
               "log_strength_sigma", "log_width", "log_width_sigma", "shift_kms",
               "shift_kms_sigma")
    if tables is None:
        return {name: np.zeros(0) for name in columns}
    info = result.line_info if result.line_info is not None else line_posterior(result)
    species = np.asarray(sorted(result.context.opacity_grids))
    strength, shape = tables.strength_lines, tables.shape_lines
    rows = np.unique(np.concatenate([np.asarray(strength.row), np.asarray(shape.row)]))
    n = rows.size
    out = {name: np.full(n, np.nan) for name in columns}
    out["species"] = np.full(n, "", dtype=object)

    def fill(catalog: LineCatalog, values: Dict[str, np.ndarray]):
        at = np.searchsorted(rows, np.asarray(catalog.row))
        out["species"][at] = species[np.asarray(catalog.species)]
        for name in ("iso", "row", "nu", "sw", "tau_peak"):
            out[name][at] = np.asarray(getattr(catalog, name))
        for name, value in values.items():
            if np.size(value) == at.size:
                out[name][at] = np.asarray(value)

    fill(strength, dict(log_strength=result.params.line_log_strength,
                        log_strength_sigma=info.strength_sigma))
    fill(shape, dict(log_width=result.params.line_log_width, log_width_sigma=info.width_sigma,
                     shift_kms=result.params.line_shift_kms, shift_kms_sigma=info.shift_sigma))
    out["wave_nm"] = 1e7 / out["nu"]
    order = np.argsort(out["wave_nm"])
    return {name: value[order] for name, value in out.items()}
