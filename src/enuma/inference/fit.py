import dataclasses
import itertools
import logging
import time
from functools import partial
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma._paths import output_paths
from enuma.model.setup import load_opacities, setup_model
from enuma.model.forward import model_flux, telluric_flux
from enuma.config import FitConfig
from enuma.io.data_loader import prepare_spectra
from enuma.io.results import save_best_fit_spectrum, save_model_params
from enuma.inference.sites import (
    LINE_SITES,
    PER_ORDER_SITES,
    partition_sites,
    registry,
    resolve_fit_species,
)
from enuma.inference.lines import LineInfo, line_posterior, select_lines
from enuma.inference.optimizer import optimize
from enuma.inference.profile_modes import (
    ProfileInfo,
    best_fit_information,
    fit_profile_modes,
    gauss_newton_blocks,
    profile_posterior,
)
from enuma.inference.stellar import StellarTemplate, TemplateSolver, mask_order_overlaps
from enuma.observation import Spectra
from enuma.priors import POLYNOMIAL_N_SIGMA, LogNormal, Normal
from enuma.state import (
    DRY_PREFIX,
    ModelConfig,
    ModelContext,
    ModelParameters,
    params_to_sites,
    sites_to_params,
)

__all__ = [
    "FitResult",
    "MultiNightResult",
    "FitProblem",
    "likelihood_mask",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
]

logger = logging.getLogger("enuma.inference.fit")


class FitResult(NamedTuple):
    """Everything produced by :func:`fit_spectrum` or :func:`fit_timeseries`.

    Pass ``params``, ``context`` and ``config`` to
    :func:`~enuma.model.forward.forward_model` (single exposure) or
    :func:`~enuma.model.forward.forward_model_batched` (time series) to regenerate the
    best-fit model.
    """
    #: Best-fit (MAP) parameters, free and pinned, as a
    #: :class:`~enuma.state.ModelParameters`.
    params: ModelParameters
    #: Loss (−ln posterior up to a constant) at the start and after every iteration.
    losses: List[float]
    #: The spectra the fit used: the input as
    #: :func:`~enuma.io.data_loader.prepare_spectra` returns them, masked and normalised.
    data: Spectra
    #: Model context (grids, opacities, reference atmosphere, GP factors, airmass).
    context: ModelContext
    #: Static model configuration derived from ``fit_config``, with ``n_exp`` (0 for a
    #: single exposure) and ``per_exposure``, the names of the parameters that carry a
    #: leading per-exposure axis.
    config: ModelConfig
    #: The :class:`~enuma.config.FitConfig` used for the fit.
    fit_config: "FitConfig"
    #: Parameter traces ``{site_name: trace}`` of the fit's free sites, each at the
    #: start and after every iteration, or ``None`` when the result is rebuilt from a
    #: saved best fit.
    param_history: Optional[Dict[str, np.ndarray]] = None
    #: The learned stellar template (``stellar_model="gp"``), a
    #: :class:`~enuma.inference.stellar.StellarTemplate`; ``None`` otherwise.
    stellar: Optional[StellarTemplate] = None
    #: One dict per round of the template fit (``stellar_model="gp"``); ``None``
    #: otherwise. See :func:`fit_nights`.
    stellar_history: Optional[list] = None
    #: What the spectrum constrains of the T and H2O profiles about the best fit
    #: (posterior σ per layer, averaging kernels, DOFS), a
    #: :class:`~enuma.inference.profile_modes.ProfileInfo`.
    profile_info: Optional[ProfileInfo] = None
    #: The noise σ of every pixel in ``S_ε`` when it is not ``data.err``: ``data.err``
    #: with the NewEra template's error added in quadrature
    #: (``FitConfig.stellar_template_error``). ``None`` when the fit weighed the data
    #: by ``data.err`` alone. :attr:`likelihood_err` gives either.
    obs_err: Optional[np.ndarray] = None
    #: What the spectrum constrains of the line corrections about the best fit (the
    #: retrieval σ of each), a :class:`~enuma.inference.lines.LineInfo`; ``None``
    #: without line corrections. :func:`~enuma.inference.lines.line_table` lists the
    #: corrections line by line.
    line_info: Optional[LineInfo] = None

    @property
    def sites(self) -> Dict[str, jnp.ndarray]:
        """``params`` as a flat ``{site_name: array}`` dict (e.g. ``"t_latent"``,
        ``"dry_vmr_co2"``), free and pinned sites alike."""
        return params_to_sites(self.params)

    @property
    def obs_mask(self) -> np.ndarray:
        """Boolean pixel mask the likelihood used, :func:`likelihood_mask`: the data's
        mask with saturated pixels (``saturation_mask_threshold``) removed."""
        return likelihood_mask(self.data, self.fit_config)

    @property
    def likelihood_err(self) -> np.ndarray:
        """The noise σ of every pixel the likelihood used, the diagonal of ``S_ε^½``:
        :attr:`obs_err`, or ``data.err`` when the fit added nothing to it."""
        return self.data.err if self.obs_err is None else self.obs_err

    @property
    def dry_species(self) -> Tuple[str, ...]:
        """Dry (non-H2O) species with a free or pinned column-offset parameter."""
        return self.fit_config.dry_species

    def plot(self, output_dir: str = ".", suffix: str = "", *, model=None,
             telluric=None) -> None:
        """Write the standard diagnostic plots into ``output_dir``, created if needed.

        A ``suffix`` ends every file name, before the extension:
        ``fit_instrument_<suffix>.png``. The plots of several fits can then share one
        directory. ``model`` and ``telluric`` are the best-fit model and telluric
        transmission (:func:`~enuma.model.forward.model_flux`,
        :func:`~enuma.model.forward.telluric_flux`), when already computed.
        """
        path = output_paths(output_dir, suffix)
        if self.config.n_exp:
            from enuma.plotting import plot_timeseries_diagnostics
            plot_timeseries_diagnostics(self, output_dir, suffix, model=model)
            if self.stellar is not None:
                from enuma.plotting import plot_stellar_diagnostics
                plot_stellar_diagnostics(self, output_dir, suffix, model=model)
            return

        from enuma.plotting import (
            plot_fit_results,
            plot_instrument_diagnostics,
            plot_loss_history,
            plot_param_convergence,
        )
        obs_flux = self.data.flux
        plot_fit_results(
            self.params, self.context, self.config, obs_flux, self.obs_mask,
            fit_species=self.fit_config.fit_species,
            output_path=path("best_fit_spectrum.png"),
            profile_output_path=path("fit_atm_profile.png"),
            profile_info=self.profile_info, model=model, telluric=telluric,
        )
        plot_instrument_diagnostics(
            self.params, self.context, self.config,
            output_path=path("fit_instrument.png"),
        )
        # plot_residuals_diagnostic(
        #     self.params, self.context, self.config, obs_flux, self.obs_mask,
        #     output_path=path("fit_residuals_diagnostic.png"),
        # )
        plot_loss_history(self.losses, output_path=path("fit_loss_history.png"))
        plot_param_convergence(self.param_history, output_path=path("fit_param_convergence.png"))

    def reduced_chi2(self) -> Tuple[float, int, int]:
        """``(reduced chi-square, pixels, free parameters)`` of the best fit: the
        chi-square over the pixels the likelihood used (``obs_mask``), with their noise
        in ``S_ε`` (:attr:`likelihood_err`), divided by the pixels minus the free
        parameters."""
        model = np.asarray(model_flux(self.params, self.context, self.config))
        mask = np.asarray(self.obs_mask, bool)
        resid = (self.data.flux[mask] - model[mask]) / np.asarray(self.likelihood_err)[mask]
        chi2 = float(resid @ resid)
        n_pix = int(mask.sum())
        _, free = partition_sites(self.context, self.config, self.fit_config)
        n_free = sum(int(np.size(v)) for v in free.values())
        return chi2 / max(n_pix - n_free, 1), n_pix, n_free


class MultiNightResult(NamedTuple):
    """Result of :func:`fit_nights`."""
    #: Final fit of every night: the learned template is in ``context`` (so
    #: ``forward_model_batched`` reproduces the model) and in ``stellar``.
    nights: Tuple[FitResult, ...]
    #: The learned template with error bars and hyperparameters.
    stellar: StellarTemplate
    #: One dict per star step (round), see :func:`fit_nights`.
    history: List[dict]
    #: The fixed-template fits that seeded the loop, one per night.
    initial: Tuple[FitResult, ...]



def likelihood_mask(data: Spectra, fit_config: FitConfig) -> np.ndarray:
    """The pixels the likelihood uses: the mask of the prepared spectra
    (:func:`~enuma.io.data_loader.prepare_spectra`) without the saturated pixels,
    whose flux is below ``fit_config.saturation_mask_threshold``."""
    return data.mask & (data.flux >= fit_config.saturation_mask_threshold)


def _on_device(a) -> jnp.ndarray:
    """``a`` committed to the JAX device, as every array of the observation is."""
    return jax.device_put(jnp.asarray(a), jax.devices()[0])


@partial(jax.jit, static_argnames=("config",))
def _misfit(free: Dict[str, jnp.ndarray], fixed: Dict[str, jnp.ndarray],
            context: ModelContext, config: ModelConfig, obs_flux: jnp.ndarray,
            obs_err: jnp.ndarray, obs_mask: jnp.ndarray
            ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """``½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)]`` over the unmasked pixels at the free sites
    ``free``, with ``fixed`` pinned, and its gradient ``{site: ∂/∂site}``."""
    err = jnp.where(obs_mask, obs_err, 1.0)

    def misfit(free):
        flux = model_flux(sites_to_params({**fixed, **free}), context, config)
        r = jnp.where(obs_mask, (obs_flux - flux) / err, 0.0)        # S_ε^-½ [y − F(x)]
        return 0.5 * jnp.sum(r * r)

    return jax.value_and_grad(misfit)(free)


def _solve_continuum(sites: Dict[str, jnp.ndarray], context: ModelContext,
                     config: ModelConfig, obs_flux, obs_err, obs_mask,
                     dry_species: Tuple[str, ...]) -> jnp.ndarray:
    """The continuum weights that best fit the data given the rest of ``sites``.

    The model is ``c · g``, with ``g`` the model at unit continuum weights (a
    continuum of 1: the B-splines sum to 1) and ``c`` the B-splines times the
    weights, so every exposure and order is a small weighted linear least-squares
    problem, solved under the weights' Normal prior. Returns the weights in the
    shape of ``sites["continuum_coeffs"]``.
    """
    shape = np.shape(sites["continuum_coeffs"])
    params = sites_to_params({**sites, "continuum_coeffs": jnp.ones(shape)})
    model = model_flux(params, context, config)
    basis = np.asarray(context.cont_bspline_matrix)       # (P, K)
    model = np.asarray(model).reshape(-1, basis.shape[0])
    mask = np.asarray(obs_mask, bool).reshape(model.shape)
    flux = np.where(mask, np.asarray(obs_flux).reshape(model.shape), 0.0)
    weight = np.where(mask, 1.0 / np.asarray(obs_err).reshape(model.shape) ** 2, 0.0)
    mean, sd = registry(dry_species)["continuum_coeffs"].normal(context, config)
    prec = np.broadcast_to(sd ** -2, shape).reshape(model.shape[0], -1)
    mean = np.broadcast_to(mean, shape).reshape(prec.shape)
    out = np.empty(prec.shape)
    for r in range(model.shape[0]):
        design = model[r][:, None] * basis
        lhs = design.T @ (weight[r][:, None] * design) + np.diag(prec[r])
        out[r] = np.linalg.solve(lhs, design.T @ (weight[r] * flux[r]) + prec[r] * mean[r])
    return jnp.asarray(out.reshape(shape))


def _template_error(context: ModelContext, config: ModelConfig, fit_config: FitConfig,
                    obs_flux, obs_err, obs_mask,
                    at: Optional[Dict[str, jnp.ndarray]] = None) -> jnp.ndarray:
    """``obs_err`` with the NewEra template's error added in quadrature, the noise σ
    of ``S_ε``: ``σ² + (f |F(x) − F₀(x)|)²``, with ``f`` the
    ``fit_config.stellar_template_error``, ``F`` the model and ``F₀`` the model without
    the star, so ``|F − F₀|`` is what the template changes in each pixel.

    ``x`` is the start of the fit: every site at its default, those of ``at`` (the
    sites a stage pins) at theirs, and the continuum fitted to the data. ``S_ε`` stays
    one matrix through the fit, its stellar lines where the prior RV and vsini put
    them; the fit refines those by much less than a line width. The line tables are
    left out: at zero corrections they change ``F`` and ``F₀`` alike.
    """
    t_start = time.perf_counter()
    context = context._replace(line_tables=None)
    fixed, init = partition_sites(context, config, fit_config)
    sites = {**fixed, **init,
             **{k: v for k, v in (at or {}).items() if k not in LINE_SITES}}
    if "continuum_coeffs" in init:
        sites["continuum_coeffs"] = _solve_continuum(sites, context, config, obs_flux,
                                                     obs_err, obs_mask,
                                                     fit_config.dry_species)
    params = sites_to_params(sites)
    star = model_flux(params, context, config)
    bare = model_flux(params, context, config._replace(stellar_enabled=False))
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


class FitProblem(NamedTuple):
    """One fit, set up for a single exposure or a night: the observation on the
    device, the model, and the point the fit starts from. :meth:`build` sets it up from
    the spectra, and :meth:`solve` fits it.

    ``fixed_values`` holds every pinned site and ``init_values`` the starting value of
    every free site, in the order of :func:`~enuma.inference.sites.iter_sites`.
    """
    obs_flux: jnp.ndarray
    obs_err: jnp.ndarray
    obs_mask: jnp.ndarray
    context: ModelContext
    config: ModelConfig
    fixed_values: Dict[str, jnp.ndarray]
    init_values: Dict[str, jnp.ndarray]
    #: The spectra and the configuration the fit was set up from.
    data: Spectra
    fit_config: FitConfig

    @property
    def dry_species(self) -> Tuple[str, ...]:
        """Dry (non-H2O) species with a free or pinned column-offset parameter."""
        return self.fit_config.dry_species

    @classmethod
    def build(cls, data: Spectra, fit_config: FitConfig, *, opacities=None,
              template_rv: Optional[float] = None, profile_ctx: Optional[ModelContext] = None,
              pinned: Optional[Dict[str, jnp.ndarray]] = None) -> "FitProblem":
        """Load the observation, build the context, choose the profile modes and
        partition the sites, for one exposure or a night (``data.n_exp``). ``data`` are
        the spectra as :func:`~enuma.io.data_loader.prepare_spectra` returns them.

        The T and H2O profiles are fitted on the modes the data constrain
        (:func:`~enuma.inference.profile_modes.fit_profile_modes`), and the line
        corrections are those the data measure
        (:func:`~enuma.inference.lines.select_lines`), chosen first so that the modes
        count them as retrieved jointly; unless ``profile_ctx`` is given: its bases
        and its lines are then used, so values fitted with it stay valid as a warm
        start.

        With ``template_rv`` the model takes the learned stellar template of
        :func:`fit_nights` in place of NewEra: a spectrum on the model grid in the stellar
        rest frame (the solver puts it in the context), Doppler-shifted by the RV pinned
        at ``template_rv`` and not rotated, as it is the broadened spectrum already.
        ``fit_config`` then leaves ``stellar_enabled`` off, so that no NewEra template is
        loaded and the RV and vsini stay pinned.

        ``pinned`` holds sites at the given values, whether ``fit_config`` frees them
        or not, as the second stage of a windowed fit holds the atmosphere."""
        t_start = time.perf_counter()
        obs_flux, obs_err = _on_device(data.flux), _on_device(data.err)
        obs_mask = _on_device(likelihood_mask(data, fit_config))
        context, config = setup_model(fit_config, data.wave, data.meta, n_exp=data.n_exp,
                                      opacities=opacities)
        t_setup = time.perf_counter()
        # The NewEra template's error joins the noise before anything weighs the data;
        # the learned template (template_rv) carries its own.
        template_error = (template_rv is None and config.stellar_enabled
                          and fit_config.stellar_template_error > 0)
        # Before the template mode below, whose template the solver supplies later.
        if profile_ctx is None:
            if template_error:
                obs_err = _template_error(context, config, fit_config, obs_flux, obs_err,
                                          obs_mask)
            context = select_lines(context, config, obs_err, obs_mask, fit_config)
            context = fit_profile_modes(context, config, obs_err, obs_mask, fit_config)
        else:
            context = _with_bases(context, profile_ctx)
            if template_error:
                obs_err = _template_error(context, config, fit_config, obs_flux, obs_err,
                                          obs_mask, at=pinned)
        t_modes = time.perf_counter()
        if template_rv is not None:
            # The RV pinned at template_rv, vsini at 0 (no rotation), as the stellar
            # sites, not free here, sit at their prior means.
            priors = dataclasses.replace(
                config.priors, rv=Normal(float(template_rv), config.priors.rv.sigma),
                vsini=LogNormal(0.0, config.priors.vsini.sigma))
            config = config._replace(stellar_enabled=True, stellar_rot_half_width=0,
                                     priors=priors)
        fixed_values, init_values = partition_sites(context, config, fit_config)
        for name, value in (pinned or {}).items():
            init_values.pop(name, None)
            fixed_values[name] = value
        problem = cls(obs_flux, obs_err, obs_mask, context, config, fixed_values,
                      init_values, data, fit_config)
        # Not with the learned template, which the solver puts in the context later.
        if template_rv is None and "continuum_coeffs" in init_values:
            init_values["continuum_coeffs"] = problem.solve_continuum({**fixed_values, **init_values})
        t_end = time.perf_counter()
        logger.info("Fit prepared in %.2f s: model set up in %.2f s, profile modes in %.2f s, "
                    "continuum start in %.2f s.", t_end - t_start, t_setup - t_start,
                    t_modes - t_setup, t_end - t_modes)
        return problem

    def misfit(self, free: Dict[str, jnp.ndarray]
               ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        """The misfit to the data at the free sites ``free``, with ``fixed_values``
        pinned: ``½ [y − F(x)]ᵀ S_ε⁻¹ [y − F(x)]`` over the unmasked pixels, and its
        gradient ``{site: ∂/∂site}``."""
        return _misfit(free, self.fixed_values, self.context, self.config,
                       self.obs_flux, self.obs_err, self.obs_mask)

    def solve_continuum(self, sites: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """The continuum weights that best fit the data given the rest of ``sites``
        (:func:`_solve_continuum`), in the shape of ``sites["continuum_coeffs"]``,
        which they replace."""
        return _solve_continuum(sites, self.context, self.config, self.obs_flux,
                                self.obs_err, self.obs_mask, self.dry_species)

    def solve(self) -> FitResult:
        """Fit from ``init_values`` with ``fixed_values`` pinned, by Levenberg-Marquardt
        (:func:`~enuma.inference.optimizer.optimize`): the misfit to the data from
        :meth:`misfit`, ``K_iᵀ S_ε⁻¹ K_i`` from the weighting functions of every exposure
        (:func:`~enuma.inference.profile_modes.gauss_newton_blocks`), ``x_a`` and
        ``S_a⁻¹`` from the free sites' Normal priors, and the stopping knobs from
        ``fit_config``."""
        names = tuple(self.init_values)
        sites = registry(self.dry_species)
        prior = {name: sites[name].normal(self.context, self.config) for name in names}

        def KtSeK(free):
            params = sites_to_params({**self.fixed_values, **free})
            return gauss_newton_blocks(params, self.context, self.config,
                                       self.obs_err, self.obs_mask, names)

        opt_sites, losses, param_history = optimize(
            self.misfit, x_0=self.init_values,
            x_a={name: x_a for name, (x_a, _) in prior.items()},
            Sa_inv={name: sd ** -2.0 for name, (_, sd) in prior.items()},
            KtSeK=KtSeK, max_iterations=self.fit_config.max_iterations,
            tolerance=self.fit_config.convergence_tol)
        all_sites = {**opt_sites, **self.fixed_values}
        return FitResult(
            params=sites_to_params(all_sites), losses=losses, data=self.data,
            context=self.context, config=self.config, fit_config=self.fit_config,
            param_history=param_history, obs_err=self.added_noise(),
        )

    def added_noise(self) -> Optional[np.ndarray]:
        """``obs_err`` when the fit added to the noise of the data (the template's
        error), else ``None``: :attr:`FitResult.obs_err`."""
        err = np.asarray(self.obs_err)
        return None if np.array_equal(err, np.asarray(self.data.err)) else err


def _set_orders(base: jnp.ndarray, order_idx: np.ndarray, rows: jnp.ndarray) -> jnp.ndarray:
    """``base`` with its order-axis (-2) entries at ``order_idx`` replaced by ``rows``."""
    sl = (slice(None),) * (base.ndim - 2) + (jnp.asarray(order_idx),)
    return base.at[sl].set(rows)


def _slice_observation_orders(data: Spectra, fit_windows: Tuple[Tuple[float, float], ...]):
    """``(order_idx, fit_data)`` for the loaded orders overlapping any ``fit_windows``
    span, with ``fit_data`` the spectra of those orders."""
    wave = data.wave                             # (O, P)
    o_min, o_max = wave.min(axis=-1), wave.max(axis=-1)   # (O,)
    keep = np.zeros(wave.shape[0], dtype=bool)
    for a, b in fit_windows:
        keep |= (o_max >= a) & (o_min <= b)
    order_idx = np.nonzero(keep)[0]
    if order_idx.size == 0:
        raise ValueError(f"fit_windows {fit_windows} overlap none of the loaded orders "
                         f"(spanning {float(wave.min()):.1f}-{float(wave.max()):.1f} nm).")
    return order_idx, data.take_orders(order_idx)


def _scatter_to_full(sub_params: ModelParameters, full_context: ModelContext,
                     full_config: ModelConfig, fit_config: FitConfig,
                     order_idx: np.ndarray) -> ModelParameters:
    """Lift the windowed stage-1 params onto the full order set (the stage-2 seed):
    global (atmosphere) sites pass through; per-order sites take their full-order
    default with the fitted ``order_idx`` rows spliced in."""
    full_fixed, full_free = partition_sites(full_context, full_config, fit_config)
    full_default = {**full_fixed, **full_free}
    sub_sites = params_to_sites(sub_params)
    out: Dict[str, jnp.ndarray] = {}
    for name, default_val in full_default.items():
        out[name] = (_set_orders(default_val, order_idx, sub_sites[name])
                     if name in PER_ORDER_SITES else sub_sites[name])
    return sites_to_params(out)


def _with_bases(ctx: ModelContext, source: ModelContext) -> ModelContext:
    """``ctx`` with the T and H2O profile bases of ``source``, which latents fitted in
    ``source`` expand with, with its corrected lines, and with the references of its
    log-resolution model, which the resolution fitted in ``source`` is relative to."""
    return ctx._replace(temp_basis=source.temp_basis, h2o_basis=source.h2o_basis,
                        line_tables=source.line_tables, res_ref=source.res_ref)


def _refit_nuisance(seeded_params: ModelParameters, data: Spectra, rest_idx: np.ndarray,
                    fit_config: FitConfig, profile_ctx: ModelContext, *,
                    opacities=None) -> Tuple[ModelParameters, Optional[np.ndarray]]:
    """Stage 2: fit only the per-order continuum/LSF/wave for the ``rest_idx`` orders
    (the ones stage 1 skipped), holding the seeded atmosphere frozen, and splice the
    fitted rows back into ``seeded_params``. ``profile_ctx`` carries the profile bases
    the seeded latents expand with. Returns the parameters and the noise of those
    orders in ``S_ε`` when the fit added to it (:meth:`FitProblem.added_noise`)."""
    seeded_sites = params_to_sites(seeded_params)
    rest = FitProblem.build(data.take_orders(rest_idx), fit_config, opacities=opacities,
                            profile_ctx=profile_ctx,
                            pinned={name: value for name, value in seeded_sites.items()
                                    if name not in PER_ORDER_SITES})   # frozen stage-1 atmosphere
    if not rest.init_values:
        return seeded_params, rest.added_noise()

    fitted = rest.solve().sites
    for name in PER_ORDER_SITES:
        if name in rest.init_values:
            seeded_sites[name] = _set_orders(seeded_sites[name], rest_idx, fitted[name])
    return sites_to_params(seeded_sites), rest.added_noise()


def _fit_windowed(data: Spectra, fit_config: FitConfig) -> FitResult:
    """Two-stage windowed fit. Stage 1 fits the full model on the orders overlapping
    ``fit_config.fit_windows``; stage 2 freezes that atmosphere and fits the per-order
    continuum/LSF/wave for the remaining orders, so the result spans every order."""
    order_idx, fit_data = _slice_observation_orders(data, fit_config.fit_windows)
    n_total = data.wave.shape[0]
    if order_idx.size >= n_total:   # windows already cover every order
        return FitProblem.build(data, fit_config).solve()

    opacities = load_opacities(fit_config, data.wave)

    logger.info("Stage 1: fit windows %s, %d/%d orders.",
                list(fit_config.fit_windows), order_idx.size, n_total)
    sub = FitProblem.build(fit_data, fit_config, opacities=opacities).solve()

    full_context, full_config = setup_model(fit_config, data.wave, data.meta,
                                            n_exp=data.n_exp, opacities=opacities)
    full_context = _with_bases(full_context, sub.context)
    seeded = _scatter_to_full(sub.params, full_context, full_config, fit_config, order_idx)

    rest_idx = np.setdiff1d(np.arange(n_total), order_idx)
    logger.info("Stage 2: fit continuum/LSF/wave for the remaining %d orders, "
                "atmosphere frozen.", rest_idx.size)
    full_params, rest_err = _refit_nuisance(seeded, data, rest_idx, fit_config,
                                            sub.context, opacities=opacities)

    # The noise each stage weighed its orders by, where it added to data.err.
    obs_err = None
    if sub.obs_err is not None or rest_err is not None:
        obs_err = np.array(data.err, dtype=float)
        for idx, err in ((order_idx, sub.obs_err), (rest_idx, rest_err)):
            if err is not None:
                obs_err[..., idx, :] = err
    return FitResult(
        params=full_params, losses=sub.losses, data=data, context=full_context,
        config=full_config, fit_config=fit_config, param_history=sub.param_history,
        obs_err=obs_err,
    )


# The per-order instrument polynomials checked against their priors after a fit: each
# site with the field of Priors that holds its prior, and what the site is.
_INSTRUMENT_PRIORS = (
    ("wave_coeffs", "wave_shift", "wave_coeffs"),
    ("resolution_coeffs", "resolution_scatter",
     "resolution_coeffs (each order's departure from the instrument's ln R model)"),
)


def _warn_outlying_instrument(result: FitResult) -> None:
    """Warn of the orders whose wavelength-shift coefficients, or whose departures
    from the instrument's ln R model, ended more than
    :data:`~enuma.priors.POLYNOMIAL_N_SIGMA` prior σ from their prior means, naming,
    for each, the coefficient furthest out (and, per exposure, how many exposures
    have one out); and of an instrument's R₀ that far from its own prior. Nothing
    bounds these coefficients: one that far out has usually taken up a misfit the
    model leaves in its order, such as that of a mismatched stellar template."""
    sites = registry(result.dry_species)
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


def _log_resolution(result: FitResult) -> None:
    """Log the instrument's fitted log-resolution model: R₀ at the reference wavelength
    and the FWHM in pixels it gives there, κ and b
    (:func:`~enuma.model.forward.order_ln_resolution`)."""
    if result.config.lsf_profile == "custom":
        return
    p = result.params
    ln_wave_ref, d_ref = np.asarray(result.context.res_ref)
    r0 = 1e5 * np.exp(np.ravel(np.asarray(p.resolution_level)))
    b = float(p.resolution_curvature)
    logger.info("Resolving power R₀ = %s at %.1f nm, an LSF %.1f pixels wide (FWHM); "
                "κ = %.2f of ln R follows the pixel dispersion; b = %+.3f puts R at the "
                "ends of the orders %.0f %% %s their centres beyond the dispersion.",
                " / ".join(f"{r:,.0f}" for r in r0[:3]) + (" …" if r0.size > 3 else ""),
                float(np.exp(ln_wave_ref)), float(np.exp(d_ref) / np.median(r0)),
                float(p.resolution_dispersion), b,
                100 * abs(np.expm1(1.5 * b)), "below" if b < 0 else "above")


def _finish(result: FitResult) -> FitResult:
    """``result`` with what the spectrum measures of the T and H2O profiles
    (:func:`~enuma.inference.profile_modes.profile_posterior`) and of the line
    corrections (:func:`~enuma.inference.lines.line_posterior`), its quality logged and
    its instrument coefficients checked against their priors
    (:func:`_warn_outlying_instrument`)."""
    # With line corrections both take the one linearisation about the best fit.
    information = (best_fit_information(result) if result.context.line_tables is not None
                   else None)
    result = result._replace(profile_info=profile_posterior(result, information))
    if information is not None:
        result = result._replace(line_info=line_posterior(result, information))
    red_chi2, n_pix, n_free = result.reduced_chi2()
    logger.info("Best fit: reduced chi2 = %.3f (%d pixels, %d free parameters).",
                red_chi2, n_pix, n_free)
    _log_resolution(result)
    _warn_outlying_instrument(result)
    return result


def _fit(data: Spectra, fit_config: FitConfig) -> FitResult:
    """Fit one exposure or a night of exposures, in two stages when
    ``fit_config.fit_windows`` is set, and assess the best fit."""
    if fit_config.fit_windows:
        result = _fit_windowed(data, fit_config)
    else:
        result = FitProblem.build(data, fit_config).solve()
    return _finish(result)


def _save_outputs(result: FitResult, output_dir: str, suffix: str) -> None:
    """Write the best fit, the best-fit spectrum and the diagnostic plots of ``result``
    into ``output_dir``, every file name ending in ``_<suffix>`` when ``suffix`` is
    given. The best-fit model and telluric transmission are computed once for both."""
    path = output_paths(output_dir, suffix)
    model = np.asarray(model_flux(result.params, result.context, result.config))
    telluric = np.asarray(telluric_flux(result.params, result.context, result.config))
    save_model_params(result, path("model_params.pkl"))
    save_best_fit_spectrum(result, path("best_fit.npz"), model=model, telluric=telluric)
    result.plot(output_dir, suffix, model=model, telluric=telluric)


def fit_spectrum(
    data: Spectra,
    fit_config: FitConfig = FitConfig(),
    *,
    output_dir: Optional[str] = None,
    suffix: str = "",
) -> FitResult:
    """Fit a telluric model to a single multi-order exposure.

    Args:
        data: the :class:`~enuma.observation.Spectra` of one exposure, from
            :func:`~enuma.io.data_loader.load_fits_spectra` or built by hand. The fit
            masks and normalises them with :func:`~enuma.io.data_loader.prepare_spectra`.
        fit_config: controls species, what to fit, the priors
            (:class:`~enuma.priors.Priors`), polynomial degrees and optimiser
            settings.
        output_dir: directory, created if needed, that receives
            ``model_params.pkl`` (the best fit; see
            :func:`~enuma.io.results.save_model_params`), ``best_fit.npz`` (the
            best-fit spectrum; see :func:`~enuma.io.results.save_best_fit_spectrum`)
            and the diagnostic plots. ``None`` (the default) writes nothing.
        suffix: ends every file name in ``output_dir``, before the extension:
            ``suffix="zetCMa"`` writes ``model_params_zetCMa.pkl``,
            ``best_fit_zetCMa.npz`` and plots such as ``fit_instrument_zetCMa.png``.
            The fits of several spectra can then share one directory. Empty (the
            default) adds nothing.

    Returns:
        A :class:`FitResult`.
    """
    if fit_config.stellar_model == "gp":
        raise ValueError("stellar_model='gp' learns the stellar spectrum from a time "
                         "series; use fit_timeseries (one night) or fit_nights (several).")
    data = prepare_spectra(data)
    if data.n_exp:
        raise ValueError("fit_spectrum fits one exposure, flux (O, P); got "
                         f"{data.flux.shape}. Fit N exposures with fit_timeseries.")
    logger.info(
        "species=%s, fit_species=%s, backend=%s",
        list(fit_config.species), list(resolve_fit_species(fit_config)),
        jax.default_backend().upper()
    )
    result = _fit(data, fit_config)

    if output_dir is not None:
        _save_outputs(result, output_dir, suffix)
    return result


def fit_timeseries(data: Spectra,
                   fit_config: FitConfig = FitConfig(),
                   output_dir: Optional[str] = None,
                   suffix: str = "",
                   ) -> FitResult:
    """Jointly fit one night of multi-exposure spectra.

    All exposures are fitted together in one likelihood. The continuum is always
    fitted per exposure. The temperature and H2O profiles, dry-species columns,
    resolution and wavelength solution are each per exposure or shared across
    the night, set by the ``*_per_exposure`` flags of ``fit_config``. Sharing the
    dry-species columns lets the airmass variation over the night constrain them.

    Args:
        data: the :class:`~enuma.observation.Spectra` of a night, from
            :func:`~enuma.io.data_loader.load_fits_spectra` (3-D flux) or built by
            hand: ``flux``/``err`` and the optional ``mask`` ``(N, O, P)``, and
            ``meta``, whose ``airmass`` and, optionally, ``mjd`` and ``baryrv`` are
            ``(N,)``. Without ``baryrv``, the barycentric RV is derived from the
            target coordinates, the MJDs and the observatory. The fit masks and
            normalises them with :func:`~enuma.io.data_loader.prepare_spectra`.
        fit_config: fit configuration; see :class:`~enuma.config.FitConfig`.
        output_dir: directory, created if needed, that receives
            ``model_params.pkl`` (the best fit; see
            :func:`~enuma.io.results.save_model_params`), ``best_fit.npz`` (the
            best-fit spectra; see :func:`~enuma.io.results.save_best_fit_spectrum`)
            and the time-series diagnostic plots. ``None`` (the default) writes
            nothing.
        suffix: ends every file name in ``output_dir``, before the extension, as
            for :func:`fit_spectrum`: ``suffix="night1"`` writes
            ``model_params_night1.pkl``, ``best_fit_night1.npz`` and plots such as
            ``residuals_night1.pdf``.

    Returns:
        A :class:`FitResult` whose per-exposure parameters carry a leading ``(N,)``
        axis (listed in ``result.config.per_exposure``).

    Note:
        With ``fit_config.stellar_model="gp"`` the stellar spectrum is learned from
        the data (:func:`fit_nights` with one night); the result then also carries
        ``stellar`` and ``stellar_history``.
    """
    if fit_config.stellar_model == "gp":
        result = fit_nights([data], fit_config).nights[0]      # prepares and checks the data
    else:
        data = prepare_spectra(data)
        if not data.n_exp:
            raise ValueError("fit_timeseries fits N exposures, flux (N, O, P); got "
                             f"{data.flux.shape}. Fit one exposure with fit_spectrum.")
        airmass = data.meta.airmass
        _pe = lambda flag: "per-exposure" if flag else "shared"
        logger.info(
            "%d exposures, airmass %.2f–%.2f, per_exposure_dry=%s, per_exposure_temperature=%s, per_exposure_h2o=%s, stellar=%s",
            data.n_exp, float(np.min(airmass)), float(np.max(airmass)),
            _pe(fit_config.dry_vmr_per_exposure), _pe(fit_config.temperature_per_exposure),
            _pe(fit_config.h2o_per_exposure), fit_config.stellar_enabled,
        )
        result = _fit(data, fit_config)

    if output_dir is not None:
        _save_outputs(result, output_dir, suffix)
    return result


def _seed_fits(datasets: Sequence[Spectra], fc: FitConfig, opacities) -> Tuple[FitResult, ...]:
    """Step 0 of :func:`fit_nights`: every night fitted with the fixed template, NewEra
    when ``fc`` gives the star's Teff and log g, else the tellurics alone."""
    newera = fc.stellar_teff is not None and fc.stellar_logg is not None
    logger.info("Seed fits with the %s.", "NewEra template" if newera
                else "tellurics only (no stellar_teff/logg)")
    fc_seed = dataclasses.replace(fc, stellar_model="newera", stellar_enabled=newera)
    return tuple(FitProblem.build(d, fc_seed, opacities=opacities).solve() for d in datasets)


def _rest_frame(initial: Sequence[FitResult], fc: FitConfig) -> Tuple[float, float]:
    """``(rv, vsini)`` (km/s): the systemic RV that defines the template's rest frame and
    the rotation of a NewEra reference, the medians of the seed fits when they fitted
    the star, else the means of ``fc``'s priors."""
    seeded_star = all(r.config.stellar_enabled for r in initial)
    rv = float(fc.priors.rv.mean)
    if seeded_star and fc.fit_rv:
        rvs = [float(np.asarray(r.sites["rv_systemic"])) for r in initial]
        rv = float(np.median(rvs))
        if np.ptp(rvs) > 0.5:
            logger.warning("Seed fits disagree on the systemic RV (%s km/s); using %.2f.",
                           ", ".join(f"{x:.2f}" for x in rvs), rv)
    vsini = (float(np.median([np.exp(np.asarray(r.sites["ln_vsini"])) for r in initial]))
             if seeded_star else float(fc.priors.vsini.median))
    return rv, vsini


def _template_problems(datasets: Sequence[Spectra], initial: Sequence[FitResult],
                       fc: FitConfig, opacities, rv: float
                       ) -> Tuple[List[FitProblem], List[dict]]:
    """The nights with the learned template in place of NewEra, Doppler-shifted by
    ``rv``, and the sites each starts from: every free site from its seed fit where the
    shapes agree."""
    fc_gp = dataclasses.replace(fc, stellar_enabled=False)
    problems, sites = [], []
    for data, seed in zip(datasets, initial):
        problem = FitProblem.build(data, fc_gp, opacities=opacities, template_rv=rv,
                                   profile_ctx=seed.context)
        start = {k: jnp.asarray(seed.sites[k]) for k, v in problem.init_values.items()
                 if k in seed.sites and np.shape(seed.sites[k]) == np.shape(v)}
        fresh = [k for k in problem.init_values if k not in start]
        if fresh:
            logger.info("Seed fit has no matching value for %s; starting from the defaults.",
                        fresh)
        problems.append(problem)
        sites.append({**problem.fixed_values, **problem.init_values, **start})
    return problems, sites


def fit_nights(datasets: Sequence[Spectra], fit_config: FitConfig = FitConfig(), *,
               initial: Optional[Sequence[FitResult]] = None) -> MultiNightResult:
    """Learn the stellar spectrum and the tellurics from one or several nights.

    All nights must observe the same star with the same instrument setting. Each
    night keeps its own telluric and instrument parameters; the stellar spectrum
    is one template, in the star's rest frame, shared by every night. Every night is
    first masked and normalised (:func:`~enuma.io.data_loader.prepare_spectra`), and
    orders that overlap in wavelength are masked apart with
    :func:`~enuma.inference.stellar.mask_order_overlaps`, and the results carry that
    mask. The fit then runs the loop of ``docs/stellar.rst``:

    0. Fit every night with the fixed NewEra template, unless ``initial`` is given.
       This gives the tellurics and the stellar RV, which then defines the
       template's rest frame.
    1. **Star step** (:class:`~enuma.inference.stellar.TemplateSolver`), with the
       tellurics fixed: refit the prior's hyperparameters by the evidence and solve
       for the template, shared by every night. Then refit the continuum, which is
       linear given the template.
    2. **Telluric step**, with the template fixed: refit every night, warm-started
       from the previous round.
    3. Repeat ``stellar_em_iterations`` times; finish with a star step at the final
       tellurics, which also gives the template's error bars.

    The prior mean, the reference spectrum (NewEra, flat, or a file), stays fixed in
    every round; only the template, the tellurics and the hyperparameters change.

    Args:
        datasets: the spectra of every night, as for :func:`fit_timeseries`.
        fit_config: the fit configuration; the template's prior
            (``priors.stellar_template``: the reference spectrum and the starting
            hyperparameters) and the ``stellar_*`` knobs of the learned template
            (``stellar_node_kms``, ``stellar_em_iterations``, ``stellar_em_tol``)
            apply. ``stellar_model`` itself is not consulted.
        initial: optional seed fits, one per night (e.g. earlier
            ``fit_timeseries`` results with the NewEra template). Without them every
            night is first fitted with the fixed template.

    Returns:
        A :class:`MultiNightResult`. Each entry of ``history`` describes one star
        step: ``round``, ``neg2_lnz`` (−2 ln evidence without the data-only
        constant), ``chi2``, ``penalty``, ``logdet_post``, ``logdet_prior``, the
        hyperparameters (``sigma``, ``alpha`` and ``ell_kms``, per order),
        the dry-species columns per night (``dry``), and, after the
        telluric step, ``mstep_loss`` (final loss per night).
    """
    fc = fit_config
    if fc.fit_windows:
        raise NotImplementedError("fit_windows is not supported with the learned template.")
    datasets = [prepare_spectra(d) for d in datasets]
    for i, d in enumerate(datasets):
        if not d.n_exp:
            raise ValueError(f"Night {i} must hold N exposures, flux (N, O, P); got "
                             f"{d.flux.shape}. Fit one exposure with fit_spectrum.")
    if initial is not None and len(initial) != len(datasets):
        raise ValueError("Pass one initial fit per night.")

    # One set of opacity grids serves every night. Every order gets its own template
    # nodes: overlapping orders are masked apart first, so that the seed fits see the
    # same pixels.
    opacities = load_opacities(fc, *(d.wave for d in datasets))
    datasets = mask_order_overlaps(datasets, fc, model_wave=opacities[-1])

    # 0. Seed fits with the fixed template: the tellurics, and the stellar rest frame.
    initial = _seed_fits(datasets, fc, opacities) if initial is None else tuple(initial)
    rv, vsini = _rest_frame(initial, fc)
    problems, sites = _template_problems(datasets, initial, fc, opacities, rv)
    solver = TemplateSolver(problems, [sites_to_params(s) for s in sites], fc,
                            rv_kms=rv, vsini_kms=vsini)

    history: List[dict] = []
    last: List[Optional[FitResult]] = [None] * len(problems)  # the latest telluric step
    losses: List[List[float]] = [[] for _ in problems]
    n_rounds = fc.stellar_em_iterations
    for r in itertools.count():
        final = r >= n_rounds
        # 1. Star step at the current tellurics and continuum, which the seed fit or the
        #    last telluric step fitted together for the current template.
        params = [sites_to_params(s) for s in sites]
        history.append(dict(
            round=r, **solver.solve(params, final=final),
            dry=[{k[len(DRY_PREFIX):]: np.asarray(v).ravel().tolist()
                  for k, v in s.items() if k.startswith(DRY_PREFIX)} for s in sites]))
        # The template changed: refit the continuum for it, so the telluric step starts
        # from it and the results carry it.
        for i, problem in enumerate(problems):
            if "continuum_coeffs" in problem.init_values:
                sites[i]["continuum_coeffs"] = problem._replace(
                    context=solver.context(i)).solve_continuum(sites[i])
        if final:
            break
        if fc.stellar_em_tol > 0 and r > 0:
            prev = history[-2]["neg2_lnz"]
            if abs(prev - history[-1]["neg2_lnz"]) <= fc.stellar_em_tol * abs(prev):
                n_rounds = r + 1          # converged: one more telluric step, then finish

        # 2. Telluric step with the template fixed.
        mstep_loss = []
        for i, problem in enumerate(problems):
            res = problem._replace(context=solver.context(i),
                                   init_values={k: sites[i][k] for k in problem.init_values}).solve()
            last[i], sites[i] = res, dict(res.sites)
            losses[i].extend(res.losses)
            mstep_loss.append(float(res.losses[-1]))
        history[-1]["mstep_loss"] = mstep_loss

    # The final template goes with the final sites, whose continuum was refitted for it.
    stellar = solver.result()
    nights = []
    for i, problem in enumerate(problems):
        nights.append(_finish(FitResult(
            params=sites_to_params(sites[i]), losses=losses[i], data=datasets[i],
            context=solver.context(i), config=problem.config, fit_config=fc,
            param_history=None if last[i] is None else last[i].param_history,
            stellar=stellar, stellar_history=history)))
    return MultiNightResult(nights=tuple(nights), stellar=stellar, history=history,
                            initial=initial)