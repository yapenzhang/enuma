"""Which line corrections a fit makes, and what it measures of them.

As for the profile modes (:mod:`enuma.inference.profile_modes`), the fit frees a correction
only when the spectrum measures it at least as well as its prior knows it: when its singular
value ``λ`` reaches ``line_min_singular_value``. In the notation of
:mod:`enuma.inference.information`::

    λ_i = σ_a,i · √(k_iᵀ S_ε⁻¹ k_i)

with ``k_i`` the correction's column of ``K`` and ``σ_a,i`` its prior σ; its retrieval σ
would be ``σ_a,i / √(1 + λ_i²)``. For a width, ``λ`` is that of the part of its column that
the line's own strength cannot mimic: both deepen the wings of a saturated line. ``k_i`` is
taken at the start of the fit, so the selection depends on the data only through the noise
and the pixel mask.
"""

import logging
from typing import NamedTuple

import numpy as np
from scipy import sparse

from enuma.config import FitConfig
from enuma.inference.information import (
    Information,
    best_fit_information,
    line_columns,
    middle_exposure,
)
from enuma.inference.sites import (
    LINE_SHIFT,
    LINE_SITES,
    LINE_STRENGTH,
    LINE_WIDTH,
    partition_sites,
)
from enuma.model.lines import CorrectedLines, subset_lines
from enuma.state import ModelConfig, ModelContext, ModelParameters, sites_to_params

__all__ = [
    "LineInfo",
    "select_lines",
    "line_posterior",
    "line_table",
]

logger = logging.getLogger(__name__)

# Nanometres per centimetre: a wavenumber ν (cm⁻¹) has the wavelength 1e7 / ν (nm).
_NM_PER_CM = 1e7


def _line_singular_values(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                          err: np.ndarray, mask: np.ndarray, names: tuple[str, ...], *,
                          n_exp: int) -> dict[str, np.ndarray]:
    """The singular value ``λ`` of every element of the line sites ``names`` at ``params``
    (see the module docstring), for ``n_exp`` exposures like this one sharing the
    corrections."""
    tables = ctx.line_tables
    prior = {LINE_STRENGTH: np.asarray(tables.prior_strength),
             LINE_WIDTH: np.asarray(tables.prior_width),
             LINE_SHIFT: np.asarray(tables.prior_shift)}
    use = np.asarray(mask, bool).ravel()
    weight = np.zeros(use.size)
    weight[use] = 1.0 / np.asarray(err).ravel()[use]
    K = (line_columns(params, ctx, config, names) @ sparse.diags(weight)).tocsr()  # S_ε^-½ K
    info = n_exp * np.asarray(K.multiply(K).sum(axis=1)).ravel()  # diag Kᵀ S_ε⁻¹ K
    edges = np.cumsum([0] + [prior[name].size for name in names])
    span = {name: slice(a, b) for name, a, b in zip(names, edges[:-1], edges[1:])}
    lam = {}
    for name in names:
        info_k = info[span[name]]
        if name == LINE_WIDTH and LINE_STRENGTH in names:
            # Take out what the line's own strength, retrieved with it, accounts for.
            own = np.asarray(tables.shape_rows)
            K_s, K_w = K[span[LINE_STRENGTH]], K[span[LINE_WIDTH]]
            cross = n_exp * np.asarray(K_w.multiply(K_s[own]).sum(axis=1)).ravel()
            info_k = info_k - cross ** 2 / (info[span[LINE_STRENGTH]][own]
                                            + prior[LINE_STRENGTH][own] ** -2.0)
        lam[name] = np.sqrt(np.clip(info_k, 0.0, None)) * prior[name]
    return lam


def select_lines(ctx: ModelContext, config: ModelConfig, err: np.ndarray, mask: np.ndarray,
                 fit_config: FitConfig) -> ModelContext:
    """``ctx`` with only the line corrections the data measure: those with
    ``λ ≥ fit_config.line_min_singular_value`` (every one when it is None), the best measured
    ``line_max_parameters`` of them at most.

    A line keeps its width and its shift together, when either is measured, and only when
    it keeps its strength too. ``K`` is taken at the start of the fit (for a night at its
    middle exposure), with the noise ``err`` and the pixel ``mask``.
    """
    tables = ctx.line_tables
    if tables is None:
        return ctx
    fixed, free = partition_sites(ctx, config, fit_config)
    names = tuple(name for name in LINE_SITES if name in free)
    n_s, n_w = tables.prior_strength.shape[0], tables.prior_width.shape[0]
    keep_s = np.full(n_s, LINE_STRENGTH in names)
    keep_w = np.full(n_w, LINE_WIDTH in names or LINE_SHIFT in names)
    shape_sites = sum(name in names for name in (LINE_WIDTH, LINE_SHIFT))
    lam_min, cap = fit_config.line_min_singular_value, fit_config.line_max_parameters
    if names and (lam_min is not None or keep_s.sum() + shape_sites * keep_w.sum() > cap):
        p, c, e, m = middle_exposure(sites_to_params({**fixed, **free}), ctx, config, err, mask)
        lam = _line_singular_values(p, c, config, e, m, names, n_exp=max(config.n_exp, 1))
        lam_s = lam.get(LINE_STRENGTH, np.zeros(n_s))
        lam_w = np.maximum(lam.get(LINE_WIDTH, np.zeros(n_w)), lam.get(LINE_SHIFT, np.zeros(n_w)))
        # A line's width and shift only with its strength: they count as measured no better
        # than it, so the threshold drops them with it and the cap takes them after it.
        lam_w = np.minimum(lam_w, lam_s[np.asarray(tables.shape_rows)])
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
        strength_range, shape_range = (
            f"{np.min(lam_k[keep]):.2g}–{np.max(lam_k[keep]):.3g}" if keep.any() else "–"
            for lam_k, keep in ((lam_s, keep_s), (lam_w, keep_w)))
        logger.info("Line corrections: %d of %d strengths (singular values %s) and %d of %d "
                    "widths/shifts (%s) fitted.", keep_s.sum(), n_s, strength_range,
                    keep_w.sum(), n_w, shape_range)
    if not (keep_s.any() or keep_w.any()):
        logger.info("No line correction is measured: the lines stay as listed.")
        return ctx._replace(line_tables=None)
    if keep_s.all() and keep_w.all():
        return ctx
    return ctx._replace(line_tables=subset_lines(tables, keep_s, keep_w))


class LineInfo(NamedTuple):
    """What a best fit measures of its line corrections (:func:`line_posterior`); a site
    the fit pins has no entries. The prior σ of every correction is that of
    ``context.line_tables``."""

    #: ``(n_s,)`` retrieval σ of ln(S / S_list).
    strength_sigma: np.ndarray
    #: ``(n_w,)`` retrieval σ of ln(γ / γ_list).
    width_sigma: np.ndarray
    #: ``(n_w,)`` retrieval σ of the line shift (km/s).
    shift_sigma: np.ndarray


def line_posterior(result, *, information: Information | None = None) -> LineInfo:
    """What a :class:`~enuma.inference.result.FitResult` measures of its line corrections:
    the retrieval σ of each, ``√diag Ŝ``, with ``K`` re-evaluated at the best fit (for a
    night at its middle exposure) and every other free parameter retrieved jointly.
    ``information`` is :func:`~enuma.inference.information.best_fit_information` of
    ``result``, when already computed."""
    free = result.free_sites
    names = [name for name in LINE_SITES if name in free]
    sigma = {name: np.zeros(0) for name in LINE_SITES}
    if names:
        info = best_fit_information(result) if information is None else information
        for name in names:
            sigma[name] = info.posterior_sigma(name)
    return LineInfo(sigma[LINE_STRENGTH], sigma[LINE_WIDTH], sigma[LINE_SHIFT])


def line_table(result) -> dict[str, np.ndarray]:
    """The line corrections of a :class:`~enuma.inference.result.FitResult`, one row per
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
    strength, shape = tables.lines, tables.shape_lines
    rows = np.unique(np.asarray(strength.row))
    n = rows.size
    out = {name: np.full(n, np.nan) for name in columns}
    out["species"] = np.full(n, "", dtype=object)

    def fill(catalog: CorrectedLines, values: dict[str, np.ndarray]):
        """The columns of the lines of ``catalog``, and their corrections ``values``."""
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
    out["wave_nm"] = _NM_PER_CM / out["nu"]
    order = np.argsort(out["wave_nm"])
    return {name: value[order] for name, value in out.items()}
