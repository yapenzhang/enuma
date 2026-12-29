"""The fits: :class:`FitProblem`, one fit of a single exposure or of a night; the windowed
fit and the checks after a fit; and the entry points :func:`fit_spectrum`,
:func:`fit_timeseries` and :func:`fit_nights`."""

import itertools
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.backend import on_device
from enuma.config import FitConfig
from enuma.constants import C_KMS, FWHM_PER_SIGMA, R_UNIT
from enuma.inference.files import save_fit
from enuma.inference.information import best_fit_information, gauss_newton_blocks
from enuma.inference.lines import line_posterior, select_lines
from enuma.inference.optimizer import optimize
from enuma.inference.profile_modes import profile_posterior, select_profile_modes
from enuma.inference.result import FitResult, MultiNightResult, likelihood_mask
from enuma.inference.sites import PER_ORDER_SITES, SCALAR_SITES, partition_sites, registry
from enuma.inference.stellar import TemplateSolver, mask_order_overlaps
from enuma.model.forward import model_flux
from enuma.model.instrument import resolving_power
from enuma.model.opacity import Opacities, load_opacities
from enuma.model.setup import setup_model
from enuma.observation import Spectra, prepare_spectra
from enuma.priors import POLYNOMIAL_N_SIGMA, LogNormal, Normal
from enuma.state import ModelConfig, ModelContext, sites_to_params

__all__ = [
    "FitProblem",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
]

logger = logging.getLogger(__name__)

# Seed fits of fit_nights whose systemic RVs spread wider than this (km/s) are reported.
_RV_SPREAD_KMS = 0.5


@partial(jax.jit, static_argnames=("config",))
def _misfit(free: dict[str, jnp.ndarray], fixed: dict[str, jnp.ndarray], ctx: ModelContext,
            config: ModelConfig, obs_flux: jnp.ndarray, obs_err: jnp.ndarray,
            obs_mask: jnp.ndarray) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """``½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)]`` over the unmasked pixels at the free sites
    ``free``, with ``fixed`` pinned, and its gradient ``{site: ∂/∂site}``."""
    err = jnp.where(obs_mask, obs_err, 1.0)

    def misfit(free):
        flux = model_flux(sites_to_params({**fixed, **free}), ctx, config)
        r = jnp.where(obs_mask, (obs_flux - flux) / err, 0.0)        # S_ε^-½ [y − F(x)]
        return 0.5 * jnp.sum(r * r)

    return jax.value_and_grad(misfit)(free)


def _solve_continuum(sites: dict[str, jnp.ndarray], ctx: ModelContext, config: ModelConfig,
                     obs_flux: jnp.ndarray, obs_err: jnp.ndarray,
                     obs_mask: jnp.ndarray) -> jnp.ndarray:
    """The continuum weights that best fit the data, with the other sites at ``sites``.

    The model is ``c · g``, with ``g`` the model at unit weights (the B-splines sum to 1)
    and ``c`` the B-splines times the weights, so every exposure and order is a small
    weighted linear least-squares problem, solved under the weights' Normal prior. Returns
    the weights in the shape of ``sites["continuum_coeffs"]``.
    """
    shape = np.shape(sites["continuum_coeffs"])
    params = sites_to_params({**sites, "continuum_coeffs": jnp.ones(shape)})
    model = model_flux(params, ctx, config)
    basis = np.asarray(ctx.cont_bspline_matrix)       # (P, continuum_n_nodes)
    model = np.asarray(model).reshape(-1, basis.shape[0])
    mask = np.asarray(obs_mask, bool).reshape(model.shape)
    flux = np.where(mask, np.asarray(obs_flux).reshape(model.shape), 0.0)
    weight = np.where(mask, 1.0 / np.asarray(obs_err).reshape(model.shape) ** 2, 0.0)
    loc, scale = registry(())["continuum_coeffs"].normal(ctx, config)
    prec = np.broadcast_to(scale ** -2, shape).reshape(model.shape[0], -1)
    mean = np.broadcast_to(loc, shape).reshape(prec.shape)
    out = np.empty(prec.shape)
    for r in range(model.shape[0]):
        design = model[r][:, None] * basis
        lhs = design.T @ (weight[r][:, None] * design) + np.diag(prec[r])
        out[r] = np.linalg.solve(lhs, design.T @ (weight[r] * flux[r]) + prec[r] * mean[r])
    return jnp.asarray(out.reshape(shape))


def _template_noise(ctx: ModelContext, config: ModelConfig, fit_config: FitConfig,
                    obs_flux: jnp.ndarray, obs_err: jnp.ndarray, obs_mask: jnp.ndarray, *,
                    pinned: dict[str, jnp.ndarray] | None = None) -> jnp.ndarray:
    """``obs_err`` with the NewEra template's error added in quadrature.

    Each σ becomes ``√(σ² + (f |F(x) − F₀(x)|)²)``, with ``f`` the
    ``fit_config.stellar_template_error`` and ``F₀`` the model without the star, so that
    ``|F − F₀|`` is what the template changes. ``x`` is the start of the fit: every site at
    its default, those of ``pinned`` at theirs, and the continuum fitted to the data. The
    stellar lines stay where the prior RV and vsini put them, which the fit refines by much
    less than a line width. The line tables are left out: at zero corrections they change
    ``F`` and ``F₀`` alike.
    """
    t_start = time.perf_counter()
    ctx = ctx._replace(line_tables=None)
    fixed, init = partition_sites(ctx, config, fit_config)
    sites = {**fixed, **init, **(pinned or {})}
    if "continuum_coeffs" in init:
        sites["continuum_coeffs"] = _solve_continuum(sites, ctx, config, obs_flux, obs_err,
                                                     obs_mask)
    params = sites_to_params(sites)
    star = model_flux(params, ctx, config)
    bare = model_flux(params, ctx, config._replace(stellar_enabled=False))
    sigma = fit_config.stellar_template_error * jnp.abs(star - bare)
    err = jnp.sqrt(obs_err ** 2 + sigma ** 2)
    mask = np.asarray(obs_mask, bool)
    ratio = np.asarray(sigma)[mask] / np.asarray(obs_err)[mask]
    logger.info("Stellar template error, %g times what the template changes in each "
                "pixel, added to the noise: above it in %.0f%% of the pixels, at most %.0f "
                "times it (%.2f s).",
                fit_config.stellar_template_error, 100.0 * np.mean(ratio > 1.0),
                float(ratio.max(initial=0.0)), time.perf_counter() - t_start)
    return err


def _with_bases(ctx: ModelContext, source: ModelContext) -> ModelContext:
    """``ctx`` with the profile bases, line tables and ln R references of ``source``, so
    that values fitted with ``source`` keep their meaning."""
    return ctx._replace(temp_basis=source.temp_basis, h2o_basis=source.h2o_basis,
                        line_tables=source.line_tables, res_ref=source.res_ref)


class FitProblem(NamedTuple):
    """One fit of a single exposure or of a night: the observation on the device, the
    model and the point the fit starts from. :meth:`build` sets it up, :meth:`solve` fits
    it."""

    #: The observed flux, ``(O, P)`` or ``(N, O, P)``.
    obs_flux: jnp.ndarray
    #: The noise σ of every pixel in ``S_ε``
    #: (:attr:`FitResult.obs_err <enuma.inference.result.FitResult.obs_err>`).
    obs_err: jnp.ndarray
    #: The pixels the likelihood uses (:func:`~enuma.inference.result.likelihood_mask`).
    obs_mask: jnp.ndarray
    #: The model context.
    context: ModelContext
    #: The static model configuration.
    config: ModelConfig
    #: Every pinned site at its value.
    fixed_values: dict[str, jnp.ndarray]
    #: Every free site at its starting value, in the order of
    #: :func:`~enuma.inference.sites.registry`.
    init_values: dict[str, jnp.ndarray]
    #: The spectra the fit was set up from.
    data: Spectra
    #: The fit configuration.
    fit_config: FitConfig

    @classmethod
    def build(cls, data: Spectra, fit_config: FitConfig, *,
              opacities: Opacities | None = None, template_rv: float | None = None,
              profile_ctx: ModelContext | None = None,
              pinned: dict[str, jnp.ndarray] | None = None) -> "FitProblem":
        """Set up the fit of ``data``, the prepared spectra of one exposure or of a night.

        The fit corrects the lines and retrieves the T and H2O profile modes that the data
        measure (:func:`~enuma.inference.lines.select_lines`,
        :func:`~enuma.inference.profile_modes.select_profile_modes`), unless
        ``profile_ctx`` is given.

        Args:
            opacities: opacity grids that several fits share.
            template_rv: with the learned template of :func:`fit_nights` in place of
                NewEra, the RV (km/s) that Doppler-shifts it: a rest-frame spectrum,
                already broadened, that the solver puts in the context later.
                ``fit_config`` then leaves ``stellar_enabled`` off, so that the RV and
                vsini stay pinned.
            profile_ctx: a context whose profile bases and lines the fit takes, so that
                values fitted with it stay valid as a start.
            pinned: sites held at these values, whether ``fit_config`` frees them or not.
        """
        t_start = time.perf_counter()
        obs_flux, obs_err = on_device(data.flux), on_device(data.err)
        obs_mask = on_device(likelihood_mask(data, fit_config))
        if profile_ctx is None and not obs_mask.any():
            raise ValueError("No pixel is left to fit: those of the fitted orders are masked, "
                             "without a valid error or below saturation_mask_threshold.")
        context, config = setup_model(data, fit_config, opacities=opacities)
        t_setup = time.perf_counter()
        if profile_ctx is not None:
            context = _with_bases(context, profile_ctx)
        # The NewEra template's error joins the noise before anything weighs the data; the
        # learned template (template_rv) carries its own. With profile_ctx it is taken at
        # the pinned sites.
        if (template_rv is None and config.stellar_enabled
                and fit_config.stellar_template_error > 0):
            obs_err = _template_noise(context, config, fit_config, obs_flux, obs_err,
                                      obs_mask, pinned=None if profile_ctx is None else pinned)
        # The lines first, so that the modes count them as retrieved jointly; both before
        # the template mode below, whose template the solver supplies later.
        if profile_ctx is None:
            context = select_lines(context, config, obs_err, obs_mask, fit_config)
            context = select_profile_modes(context, config, obs_err, obs_mask, fit_config)
        t_modes = time.perf_counter()
        if template_rv is not None:
            # The RV pinned at template_rv, vsini at 0 (no rotation), as the stellar
            # sites, not free here, sit at their prior means.
            priors = replace(
                config.priors, rv=Normal(float(template_rv), config.priors.rv.sigma),
                vsini=LogNormal(0.0, config.priors.vsini.sigma))
            config = config._replace(stellar_enabled=True, stellar_rot_half_width=0,
                                     priors=priors)
        fixed_values, init_values = partition_sites(context, config, fit_config)
        for name, value in (pinned or {}).items():
            init_values.pop(name, None)
            fixed_values[name] = value
        # Not with the learned template, which the solver puts in the context later.
        if template_rv is None and "continuum_coeffs" in init_values:
            init_values["continuum_coeffs"] = _solve_continuum(
                {**fixed_values, **init_values}, context, config, obs_flux, obs_err, obs_mask)
        t_end = time.perf_counter()
        logger.info("Fit prepared in %.2f s: model set up in %.2f s; noise, line selection and "
                    "profile modes in %.2f s; continuum start in %.2f s.", t_end - t_start,
                    t_setup - t_start, t_modes - t_setup, t_end - t_modes)
        return cls(obs_flux, obs_err, obs_mask, context, config, fixed_values, init_values,
                   data, fit_config)

    def solve(self) -> FitResult:
        """Fit by Levenberg-Marquardt (:func:`~enuma.inference.optimizer.optimize`) from
        ``init_values``, with ``fixed_values`` pinned and the free sites' Normal priors."""
        names = tuple(self.init_values)
        if not names:
            raise ValueError("fit_config leaves nothing to fit: turn on one of its fit_* "
                             "switches, or name a species in fit_species.")
        sites = registry(self.fit_config.dry_species)
        prior = {name: sites[name].normal(self.context, self.config) for name in names}

        def misfit(free):
            return _misfit(free, self.fixed_values, self.context, self.config,
                           self.obs_flux, self.obs_err, self.obs_mask)

        def KtSeK(free):
            params = sites_to_params({**self.fixed_values, **free})
            return gauss_newton_blocks(params, self.context, self.config,
                                       self.obs_err, self.obs_mask, names)

        opt_sites, losses, param_history, converged = optimize(
            misfit, x_0=self.init_values,
            x_a={name: loc for name, (loc, _) in prior.items()},
            Sa_inv={name: scale ** -2.0 for name, (_, scale) in prior.items()},
            KtSeK=KtSeK, max_iterations=self.fit_config.max_iterations,
            tolerance=self.fit_config.convergence_tol)
        return FitResult(
            params=sites_to_params({**opt_sites, **self.fixed_values}), losses=losses,
            data=self.data, context=self.context, config=self.config,
            fit_config=self.fit_config, obs_err=np.asarray(self.obs_err),
            converged=converged, param_history=param_history)


def _with_errors(result: FitResult) -> FitResult:
    """``result`` with what it measures of the atmosphere, the line corrections and the scalar
    sites, all from one linearisation about its best fit."""
    information = best_fit_information(result)
    return result._replace(
        profile_info=profile_posterior(result, information=information),
        line_info=(None if result.context.line_tables is None
                   else line_posterior(result, information=information)),
        scalar_sigma={name: float(information.posterior_sigma(name)[0])
                      for name in result.free_sites if name in SCALAR_SITES})


def _fit_windowed(data: Spectra, fit_config: FitConfig) -> FitResult:
    """Fit the orders that overlap ``fit_config.fit_windows``, then the others.

    Stage 1 fits the full model on the window orders; stage 2 fits the per-order sites of the
    other orders (the continuum, the wavelength solution and, with
    ``fit_resolution_per_order``, their departures in R) and holds every other site. What the
    fit measures of the atmosphere and of R₀ (``profile_info``, ``scalar_sigma``) is what
    stage 1 does.
    """
    o_min, o_max = data.wave.min(axis=-1), data.wave.max(axis=-1)      # (O,)
    in_window = np.zeros(o_min.size, dtype=bool)
    for a, b in fit_config.fit_windows:
        in_window |= (o_max >= a) & (o_min <= b)
    if not in_window.any():
        raise ValueError(f"fit_windows {fit_config.fit_windows} overlap none of the loaded "
                         f"orders (spanning {float(data.wave.min()):.1f}-"
                         f"{float(data.wave.max()):.1f} nm).")
    if in_window.all():
        return FitProblem.build(data, fit_config).solve()
    order_idx, rest_idx = np.flatnonzero(in_window), np.flatnonzero(~in_window)
    opacities = load_opacities(fit_config.species, data.wave,
                               opacity_dir=fit_config.opacity_dir)

    logger.info("Stage 1: fit windows %s, %d/%d orders.",
                list(fit_config.fit_windows), order_idx.size, in_window.size)
    stage1 = _with_errors(FitProblem.build(data.take_orders(order_idx), fit_config,
                                           opacities=opacities).solve())

    # Stage 2 starts from stage 1's sites on every order, the per-order sites of the other
    # orders at their defaults.
    context, config = setup_model(data, fit_config, opacities=opacities)
    context = _with_bases(context, stage1.context)
    fixed, free = partition_sites(context, config, fit_config)
    fitted = stage1.sites
    sites = {}
    for name, default in {**fixed, **free}.items():
        sites[name] = (default.at[..., order_idx, :].set(fitted[name])
                       if name in PER_ORDER_SITES else fitted[name])

    logger.info("Stage 2: fit the per-order sites of the remaining %d orders, every other "
                "site held.", rest_idx.size)
    rest = FitProblem.build(data.take_orders(rest_idx), fit_config, opacities=opacities,
                            profile_ctx=stage1.context,
                            pinned={name: value for name, value in sites.items()
                                    if name not in PER_ORDER_SITES})
    converged = stage1.converged
    if rest.init_values:
        stage2 = rest.solve()
        fitted, converged = stage2.sites, converged and stage2.converged
        for name in rest.init_values:               # the per-order sites: the others are pinned
            sites[name] = sites[name].at[..., rest_idx, :].set(fitted[name])

    obs_err = np.empty(data.err.shape)
    obs_err[..., order_idx, :] = stage1.obs_err
    obs_err[..., rest_idx, :] = np.asarray(rest.obs_err)
    return FitResult(
        params=sites_to_params(sites), losses=stage1.losses, data=data, context=context,
        config=config, fit_config=fit_config, obs_err=obs_err, converged=converged,
        param_history=stage1.param_history, profile_info=stage1.profile_info,
        scalar_sigma=stage1.scalar_sigma)


# The per-order instrument coefficients checked against their priors after a fit: each
# site, the field of Priors that holds its prior, and what the site is.
_INSTRUMENT_PRIORS = (
    ("wave_coeffs", "wave_shift", "wave_coeffs"),
    ("resolution_coeffs", "resolution_scatter",
     "resolution_coeffs (each order's departure from the instrument's ln R model)"),
)


def _warn_outlying_instrument(result: FitResult) -> None:
    """Warn of instrument coefficients and an R₀ more than
    :data:`~enuma.priors.POLYNOMIAL_N_SIGMA` prior σ from their prior means.

    Nothing bounds them: a coefficient that far out has usually taken up a misfit the model
    leaves in its order, such as that of a mismatched stellar template.
    """
    sites = registry(())
    star = (" (raise stellar_template_error if that is it)"
            if result.config.stellar_enabled and result.stellar is None else "")
    for name, field, what in _INSTRUMENT_PRIORS:
        loc, scale = sites[name].normal(result.context, result.config)
        z = (np.asarray(getattr(result.params, name)) - loc) / scale
        z = z.reshape((-1,) + z.shape[-2:])               # (exposures or 1, O, k)
        far = np.abs(z) > POLYNOMIAL_N_SIGMA
        notes = []
        for o in np.flatnonzero(far.any(axis=(0, 2))):
            n, k = np.unravel_index(np.argmax(np.abs(z[:, o])), z[:, o].shape)
            note = f"order {o} (degree {k} at {z[n, o, k]:+.1f}σ"
            if z.shape[0] > 1:
                note += f", in {int(far[:, o].any(axis=-1).sum())}/{z.shape[0]} exposures"
            notes.append(note + ")")
        if notes:
            logger.warning(
                "%s lie more than %gσ from their prior means (priors.%s) in %d order%s: "
                "%s. A coefficient this far out has usually taken up a misfit the model "
                "leaves in its order, such as that of a mismatched stellar template%s, "
                "rather than measured the instrument; check the order, or widen "
                "priors.%s if the instrument does vary this much.",
                what, POLYNOMIAL_N_SIGMA, field, len(notes), "s" * (len(notes) > 1),
                "; ".join(notes), star, field)

    loc, scale = sites["resolution_level"].normal(result.context, result.config)
    z = np.ravel((np.asarray(result.params.resolution_level) - loc) / scale)
    if np.any(np.abs(z) > POLYNOMIAL_N_SIGMA):
        n = int(np.argmax(np.abs(z)))
        logger.warning(
            "resolution_level, the instrument's ln R₀, lies %+.1fσ from its prior mean "
            "(priors.resolution)%s. Set the median of priors.resolution closer to the "
            "instrument's resolving power, or widen it.",
            z[n], f" in exposure {n}" if z.size > 1 else "")


def _warn_cut_kernels(result: FitResult) -> None:
    """Warn when the fitted LSF or rotation is wider than its kernel, whose extent the priors
    of R and vsini set."""
    params, ctx, config = result.params, result.context, result.config
    dv_kms = float(ctx.model_dv_kms)
    # The lowest of the orders' median R: past an order's ends, and across a gap between its
    # pixels, the ln R model runs on without data.
    r = np.asarray(resolving_power(params, ctx))
    past_ends = np.broadcast_to(np.abs(np.asarray(ctx.res_x)) > 1, r.shape)
    r_min = float(np.ma.median(np.ma.array(r, mask=past_ends), axis=-1).min())
    reach = config.lsf_kernel_width // 2 * dv_kms
    if config.lsf_profile != "custom" and reach < 3 * C_KMS / (FWHM_PER_SIGMA * r_min):
        logger.warning("The kernel cuts off the wings of the LSF of R = %s at ±%.0f km/s, which "
                       "biases the fit: set the median of priors.resolution near the "
                       "instrument's R, which widens it.", f"{r_min:,.0f}", reach)
    vsini, reach = float(np.exp(params.ln_vsini)), config.stellar_rot_half_width * dv_kms
    if config.stellar_enabled and 0 < reach < vsini:
        logger.warning("The kernel cuts off the rotation of vsini = %.0f km/s at ±%.0f km/s, "
                       "which biases the fit: set the median of priors.vsini near the star's "
                       "vsini, which widens it.", vsini, reach)


def _assess(result: FitResult) -> FitResult:
    """``result`` with what it measures (:func:`_with_errors`); logs its summary and
    resolving power and checks its instrument coefficients."""
    if result.profile_info is None:                 # a windowed fit has that of its stage 1
        result = _with_errors(result)
    logger.info("Best fit: %s", result.summary())
    if result.config.lsf_profile != "custom":
        # The ln R model (enuma.model.instrument.resolving_power).
        p = result.params
        ln_wave_ref, d_ref = np.asarray(result.context.res_ref)
        r0 = R_UNIT * np.exp(np.ravel(np.asarray(p.resolution_level)))
        b = float(p.resolution_curvature)
        logger.info("Resolving power R₀ = %s at %.1f nm, an LSF %.1f pixels wide (FWHM); "
                    "κ = %.2f of ln R follows the pixel dispersion; b = %+.3f puts R at the "
                    "ends of the orders %.0f %% %s their centres beyond the dispersion.",
                    " / ".join(f"{r:,.0f}" for r in r0[:3]) + (" …" if r0.size > 3 else ""),
                    float(np.exp(ln_wave_ref)), float(np.exp(d_ref) / np.median(r0)),
                    float(p.resolution_dispersion), b,
                    100 * abs(np.expm1(1.5 * b)), "below" if b < 0 else "above")
    _warn_outlying_instrument(result)
    _warn_cut_kernels(result)
    return result


def _fit(data: Spectra, fit_config: FitConfig) -> FitResult:
    """Fit one exposure or a night, in two stages when ``fit_config.fit_windows`` is set,
    and assess the best fit."""
    if fit_config.fit_windows:
        return _assess(_fit_windowed(data, fit_config))
    return _assess(FitProblem.build(data, fit_config).solve())


def fit_spectrum(data: Spectra, fit_config: FitConfig, *,
                 output_dir: str | os.PathLike | None = None, suffix: str = "") -> FitResult:
    """Fit the telluric model to a single multi-order exposure.

    Args:
        data: the spectra of one exposure (:func:`~enuma.observation.load_fits_spectra`);
            the fit masks and normalises them (:func:`~enuma.observation.prepare_spectra`).
        fit_config: what to fit, the priors and the optimiser settings.
        output_dir: directory, created if needed, for the fit with its spectra (``fit.npz``,
            which :func:`~enuma.inference.files.load_fit` reads) and the diagnostic plots
            (:func:`~enuma.inference.files.save_fit`); ``None`` writes nothing.
        suffix: ends every file name, before the extension: ``suffix="zetCMa"`` writes
            ``fit_zetCMa.npz``, so that several fits can share one directory.

    Returns:
        The :class:`~enuma.inference.result.FitResult`.
    """
    if fit_config.stellar_model == "gp":
        raise ValueError("stellar_model='gp' learns the stellar spectrum from a time "
                         "series; use fit_timeseries (one night) or fit_nights (several).")
    data = prepare_spectra(data)
    if data.n_exp:
        raise ValueError("fit_spectrum fits one exposure, flux (O, P); got "
                         f"{data.flux.shape}. Fit N exposures with fit_timeseries.")
    logger.info("species=%s, fit_species=%s, backend=%s", list(fit_config.species),
                list(fit_config.free_species), jax.default_backend().upper())
    result = _fit(data, fit_config)
    if output_dir is not None:
        save_fit(result, output_dir, suffix=suffix)
    return result


def fit_timeseries(data: Spectra, fit_config: FitConfig, *,
                   output_dir: str | os.PathLike | None = None, suffix: str = "") -> FitResult:
    """Fit the exposures of one night jointly, in one likelihood.

    The continuum is fitted per exposure; the T and H2O profiles, the dry-species columns,
    the resolution and the wavelength solution per exposure or shared over the night, as
    the ``*_per_exposure`` fields of ``fit_config`` set. Shared dry-species columns are
    constrained by the change of airmass over the night. With
    ``fit_config.stellar_model="gp"`` the stellar spectrum is learned from the data
    (:func:`fit_nights` with one night).

    Args:
        data: the spectra of a night, flux ``(N, O, P)``, with ``meta.airmass`` and,
            optionally, ``meta.mjd`` and ``meta.baryrv`` ``(N,)``; without ``baryrv`` the
            barycentric RV comes from the target's coordinates, the times and the
            observatory.
        fit_config: the fit configuration.
        output_dir: directory for the outputs, as for :func:`fit_spectrum`; the plots are
            those of a time series.
        suffix: ends every file name, as for :func:`fit_spectrum`.

    Returns:
        The :class:`~enuma.inference.result.FitResult`; the per-exposure sites
        (``result.config.per_exposure``) carry a leading ``(N,)`` axis.
    """
    if fit_config.stellar_model == "gp":
        result = fit_nights([data], fit_config).nights[0]      # prepares and checks the data
    else:
        data = prepare_spectra(data)
        if not data.n_exp:
            raise ValueError("fit_timeseries fits N exposures, flux (N, O, P); got "
                             f"{data.flux.shape}. Fit one exposure with fit_spectrum.")
        airmass = data.meta.airmass
        if airmass is not None:                          # setup_model raises without it
            logger.info("%d exposures, airmass %.2f–%.2f, dry_vmr_per_exposure=%s, "
                        "temperature_per_exposure=%s, h2o_per_exposure=%s, stellar_enabled=%s",
                        data.n_exp, float(np.min(airmass)), float(np.max(airmass)),
                        fit_config.dry_vmr_per_exposure, fit_config.temperature_per_exposure,
                        fit_config.h2o_per_exposure, fit_config.stellar_enabled)
        result = _fit(data, fit_config)
    if output_dir is not None:
        save_fit(result, output_dir, suffix=suffix)
    return result


def _rest_frame(initial: Sequence[FitResult], fit_config: FitConfig) -> tuple[float, float]:
    """``(rv, vsini)`` (km/s): the systemic RV that defines the template's rest frame and
    the rotation of a NewEra reference, the medians of the seed fits when they fitted the
    star, else the mean of ``priors.rv`` and the median of ``priors.vsini``. A seed with a
    learned template counts with the rotation of its reference."""
    seeded_star = all(r.config.stellar_enabled for r in initial)
    rv = float(fit_config.priors.rv.mean)
    if seeded_star and fit_config.fit_rv:
        rvs = [float(r.params.rv_systemic) for r in initial]
        rv = float(np.median(rvs))
        if np.ptp(rvs) > _RV_SPREAD_KMS:
            logger.warning("Seed fits disagree on the systemic RV (%s km/s); using %.2f.",
                           ", ".join(f"{x:.2f}" for x in rvs), rv)
    vsini = (float(np.median([np.exp(r.params.ln_vsini) if r.stellar is None
                              else r.stellar.vsini_kms for r in initial]))
             if seeded_star else float(fit_config.priors.vsini.median))
    return rv, vsini


def _template_problems(datasets: Sequence[Spectra], initial: Sequence[FitResult],
                       fit_config: FitConfig, opacities: Opacities, rv: float
                       ) -> tuple[list[FitProblem], list[dict[str, jnp.ndarray]]]:
    """The nights with the learned template, Doppler-shifted by ``rv``, in place of
    NewEra, and the sites each starts from: every free site from its seed fit where the
    shapes agree."""
    template_config = replace(fit_config, stellar_enabled=False)
    problems, sites = [], []
    for data, seed in zip(datasets, initial):
        problem = FitProblem.build(data, template_config, opacities=opacities,
                                   template_rv=rv, profile_ctx=seed.context)
        seeded = seed.sites
        start = {k: jnp.asarray(seeded[k]) for k, v in problem.init_values.items()
                 if k in seeded and np.shape(seeded[k]) == np.shape(v)}
        fresh = [k for k in problem.init_values if k not in start]
        if fresh:
            logger.info("Seed fit has no matching value for %s; starting from the defaults.",
                        fresh)
        problems.append(problem)
        sites.append({**problem.fixed_values, **problem.init_values, **start})
    return problems, sites


def fit_nights(datasets: Sequence[Spectra], fit_config: FitConfig, *,
               initial: Sequence[FitResult] | None = None) -> MultiNightResult:
    """Learn the stellar spectrum and the tellurics from one or several nights.

    The nights observe the same star with the same instrument setting. Each keeps its own
    telluric and instrument parameters; the stellar spectrum is one template in the star's
    rest frame, about a fixed reference spectrum (its prior mean). The nights are prepared
    and their overlapping orders masked apart
    (:func:`~enuma.inference.stellar.mask_order_overlaps`). Then:

    0. Every night is fitted with the fixed NewEra template (unless ``initial`` is given),
       which gives the tellurics and the RV that defines the template's rest frame; without
       ``stellar_teff`` and ``stellar_logg``, the tellurics alone are fitted and the RV is
       the mean of ``priors.rv``.
    1. Star step (:class:`~enuma.inference.stellar.TemplateSolver`), tellurics fixed: the
       hyperparameters by the evidence, the template, then the continuum.
    2. Telluric step, template fixed: every night refitted from the previous round.
    3. After ``stellar_em_iterations`` rounds of 1 and 2, a last star step also gives the
       template's error bars.

    Args:
        datasets: the spectra of every night, as for :func:`fit_timeseries`.
        fit_config: the fit configuration; ``priors.stellar_template`` and the
            ``stellar_*`` fields apply, but for ``stellar_enabled`` and ``stellar_model``,
            which the results give as ``"gp"``.
        initial: seed fits, one per night, such as NewEra :func:`fit_timeseries` results.

    Returns:
        The :class:`~enuma.inference.result.MultiNightResult`; each entry of its ``history``
        is one star step: ``round``, ``neg2_lnz`` (−2 ln evidence without the data-only
        constant), ``chi2``, ``penalty``, ``logdet_post``, ``logdet_prior``, the
        hyperparameters ``sigma``, ``alpha`` and ``ell_kms`` (per order) and, one entry per
        night, the dry-species columns ``dry`` and, but for the last star step, the final losses
        ``mstep_loss`` of the telluric step that follows.
    """
    if fit_config.fit_windows:
        raise NotImplementedError("fit_windows is not supported with the learned template.")
    # FitConfig then checks at once that a NewEra reference has its Teff and log g.
    fit_config = replace(fit_config, stellar_model="gp")
    datasets = [prepare_spectra(d) for d in datasets]
    for i, d in enumerate(datasets):
        if not d.n_exp:
            raise ValueError(f"Night {i} must hold N exposures, flux (N, O, P); got "
                             f"{d.flux.shape}. Fit one exposure with fit_spectrum.")
        if d.meta.airmass is None or not np.all(np.isfinite(d.meta.airmass)):
            raise ValueError(f"Night {i} needs the airmass of every exposure "
                             f"(ObsMetaData.airmass, shape (N,)); got {d.meta.airmass}.")
    if initial is not None and len(initial) != len(datasets):
        raise ValueError("Pass one initial fit per night.")
    if fit_config.dry_vmr_per_exposure or fit_config.temperature_per_exposure:
        logger.warning(
            "stellar_model='gp' with dry_vmr_per_exposure=%s / temperature_per_exposure=%s: "
            "anything fitted per exposure can trade exactly with the template within a "
            "night. Sharing them over the night is recommended.",
            fit_config.dry_vmr_per_exposure, fit_config.temperature_per_exposure)

    # One set of opacity grids serves every night. Every order gets its own template
    # nodes: overlapping orders are masked apart first, so that the seed fits see the
    # same pixels.
    opacities = load_opacities(fit_config.species, *(d.wave for d in datasets),
                               opacity_dir=fit_config.opacity_dir)
    datasets = mask_order_overlaps(datasets, fit_config, model_wave=opacities.wave)

    # 0. Seed fits with the fixed template: the tellurics, and the stellar rest frame.
    if initial is None:
        newera = fit_config.stellar_teff is not None and fit_config.stellar_logg is not None
        logger.info("Seed fits with the %s.", "NewEra template" if newera
                    else "tellurics only (no stellar_teff/logg)")
        seed_config = replace(fit_config, stellar_model="newera", stellar_enabled=newera)
        initial = [FitProblem.build(d, seed_config, opacities=opacities).solve()
                   for d in datasets]
    initial = tuple(initial)
    rv, vsini = _rest_frame(initial, fit_config)
    problems, sites = _template_problems(datasets, initial, fit_config, opacities, rv)
    solver = TemplateSolver(problems, [sites_to_params(s) for s in sites], fit_config,
                            rv_kms=rv, vsini_kms=vsini)

    history: list[dict] = []
    traces = [None] * len(problems)              # param_history of the latest telluric step
    losses: list[list[float]] = [[] for _ in problems]
    converged = [True] * len(problems)           # and whether that step converged
    n_rounds = fit_config.stellar_em_iterations
    for r in itertools.count():
        final = r >= n_rounds
        # 1. Star step at the current tellurics and continuum, which the seed fit or the
        #    last telluric step fitted together for the current template.
        params = [sites_to_params(s) for s in sites]
        history.append(dict(
            round=r, **solver.solve(params, final=final),
            dry=[{species: np.ravel(dex).tolist() for species, dex in p.dry_vmr_scalars.items()}
                 for p in params]))
        # The template changed: refit the continuum for it, so that the telluric step
        # starts from it and the results carry it.
        for i, problem in enumerate(problems):
            if "continuum_coeffs" in problem.init_values:
                sites[i]["continuum_coeffs"] = _solve_continuum(
                    sites[i], solver.context(i), problem.config, problem.obs_flux,
                    problem.obs_err, problem.obs_mask)
        if final:
            break
        if fit_config.stellar_em_tol > 0 and r > 0:
            prev = history[-2]["neg2_lnz"]
            if abs(prev - history[-1]["neg2_lnz"]) <= fit_config.stellar_em_tol * abs(prev):
                n_rounds = r + 1          # converged: one more telluric step, then finish

        # 2. Telluric step with the template fixed.
        mstep_loss = []
        for i, problem in enumerate(problems):
            res = problem._replace(
                context=solver.context(i),
                init_values={k: sites[i][k] for k in problem.init_values}).solve()
            sites[i], traces[i], converged[i] = res.sites, res.param_history, res.converged
            losses[i].extend(res.losses)
            mstep_loss.append(float(res.losses[-1]))
        history[-1]["mstep_loss"] = mstep_loss

    # The final template goes with the final sites, whose continuum was refitted for it.
    stellar = solver.result()
    nights = []
    for i, problem in enumerate(problems):
        nights.append(_assess(FitResult(
            params=sites_to_params(sites[i]), losses=losses[i], data=datasets[i],
            context=solver.context(i), config=problem.config, fit_config=fit_config,
            obs_err=np.asarray(problem.obs_err), converged=converged[i], param_history=traces[i],
            stellar=stellar._replace(dofs=float(solver.dofs[i])), stellar_history=history)))
    return MultiNightResult(nights=tuple(nights), stellar=stellar, history=history,
                            initial=initial)
