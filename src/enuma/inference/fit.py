import dataclasses
import itertools
import logging
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.handlers as handlers

from enuma.model.setup import load_opacities, setup_model
from enuma.model.forward import lsf_gamma_ratio, model_flux
from enuma.config import FitConfig
from enuma.io.data_loader import prepare_spectra
from enuma.io.results import save_best_fit_spectrum, save_model_params
from enuma.inference.sites import (
    PER_ORDER_SITES,
    draw_sites,
    dry_species_of,
    partition_sites,
    per_exposure_sites,
    registry,
    resolve_fit_species,
)
from enuma.inference.lines import LineInfo, line_posterior, select_lines
from enuma.inference.optimizer import run_map
from enuma.inference.profile_modes import (
    ProfileInfo,
    fit_profile_modes,
    gauss_newton_blocks,
    profile_posterior,
)
from enuma.inference.stellar import StellarTemplate, TemplateSolver, mask_order_overlaps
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
    "FitResult",
    "MultiNightResult",
    "FitProblem",
    "likelihood_mask",
    "telluric_model",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
]

logger = logging.getLogger("enuma.inference.fit")


class FitResult(NamedTuple):
    """Everything produced by :func:`fit_spectrum` or :func:`fit_timeseries`.

    Pass ``params``, ``context`` and ``config`` to
    :func:`~enuma.model.forward.forward_model` (single exposure) or
    :func:`~enuma.model.forward.forward_model_batched` (time series, with
    ``layout``) to regenerate the best-fit model.
    """
    #: Best-fit (MAP) parameters, free and pinned, as a
    #: :class:`~enuma.state.ModelParameters`.
    params: ModelParameters
    #: The same values as a flat ``{site_name: array}`` dict (e.g. ``"t_latent"``,
    #: ``"dry_vmr_co2"``), free and pinned sites alike.
    sites: Dict[str, jnp.ndarray]
    #: Loss (−ln posterior up to a constant) at the start and after every iteration.
    losses: List[float]
    #: The data dict the fit used: the input as
    #: :func:`~enuma.io.data_loader.prepare_spectra` returns it, masked and normalised.
    data: dict
    #: Boolean pixel mask actually used in the likelihood, i.e. the data's mask
    #: with saturated pixels (``saturation_mask_threshold``) removed.
    obs_mask: jnp.ndarray
    #: Model context (grids, opacities, reference atmosphere, GP factors, airmass).
    context: ModelContext
    #: Static model configuration derived from ``fit_config``.
    config: ModelConfig
    #: The :class:`~enuma.config.FitConfig` used for the fit.
    fit_config: "FitConfig"
    #: Dry (non-H2O) species with a free or pinned column-offset parameter.
    dry_species: Tuple[str, ...]
    #: Per-exposure layout, holding ``n_exp`` (0 for a single exposure) and the
    #: names of the parameters that carry a leading per-exposure axis.
    layout: Layout = Layout()
    #: Parameter traces ``(iterations, {site_name: trace})`` of the fit, at the start
    #: and after every iteration, or ``None`` when the result is rebuilt from a saved
    #: best fit.
    param_history: Optional[tuple] = None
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
    #: What the spectrum constrains of the line corrections about the best fit (the
    #: retrieval σ of each), a :class:`~enuma.inference.lines.LineInfo`; ``None``
    #: without line corrections. :func:`~enuma.inference.lines.line_table` lists the
    #: corrections line by line.
    line_info: Optional[LineInfo] = None

    def plot(self, output_dir: str = ".") -> None:
        """Write the standard diagnostic plots into ``output_dir``.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.layout.n_exp:
            from enuma.plotting import plot_timeseries_diagnostics
            plot_timeseries_diagnostics(self, str(out))
            if self.stellar is not None:
                from enuma.plotting import plot_stellar_diagnostics
                plot_stellar_diagnostics(self, str(out))
            return

        from enuma.plotting import (
            plot_fit_results,
            plot_instrument_diagnostics,
            plot_loss_history,
            plot_param_convergence,
            plot_residuals_diagnostic,
        )
        obs_flux = jnp.asarray(self.data["flux"])
        plot_fit_results(
            self.params, self.context, self.config, obs_flux, self.obs_mask,
            fit_species=self.fit_config.fit_species,
            output_path=str(out / "best_fit_spectrum.png"),
            profile_output_path=str(out / "fit_atm_profile.png"),
            profile_info=self.profile_info,
        )
        plot_instrument_diagnostics(
            self.params, self.context, self.config,
            output_path=str(out / "fit_instrument.png"),
        )
        # plot_residuals_diagnostic(
        #     self.params, self.context, self.config, obs_flux, self.obs_mask,
        #     output_path=str(out / "fit_residuals_diagnostic.png"),
        # )
        if self.losses:
            plot_loss_history(self.losses, output_path=str(out / "fit_loss_history.png"))
        if self.param_history is not None:
            plot_param_convergence(self.param_history,
                                   output_path=str(out / "fit_param_convergence.png"))

    def reduced_chi2(self) -> Tuple[float, int, int]:
        """``(reduced chi-square, pixels, free parameters)`` of the best fit: the
        chi-square over the pixels the likelihood used (``obs_mask``), divided by
        the pixels minus the free parameters."""
        model = np.asarray(model_flux(self.params, self.context, self.config, self.layout))
        mask = np.asarray(self.obs_mask, bool)
        resid = ((np.asarray(self.data["flux"])[mask] - model[mask])
                 / np.asarray(self.data["err"])[mask])
        chi2 = float(resid @ resid)
        n_pix = int(mask.sum())
        _, free = partition_sites(self.context, self.config, self.fit_config,
                                  self.dry_species, self.layout)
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



def likelihood_mask(data: dict, fit_config: FitConfig) -> np.ndarray:
    """The pixels the likelihood uses: the mask of the prepared data
    (:func:`~enuma.io.data_loader.prepare_spectra`) without the saturated pixels,
    whose flux is below ``fit_config.saturation_mask_threshold``."""
    return np.asarray(data["mask"]) & (data["flux"] >= fit_config.saturation_mask_threshold)


def _on_device(a) -> jnp.ndarray:
    """``a`` committed to the JAX device, as every array of the observation is."""
    return jax.device_put(jnp.asarray(a), jax.devices()[0])


def telluric_model(*, context: ModelContext, config: ModelConfig,
                   obs_flux: jnp.ndarray, obs_err: jnp.ndarray, obs_mask: jnp.ndarray,
                   dry_species: Tuple[str, ...], layout: Layout,
                   fixed_values: Dict[str, jnp.ndarray]):
    """NumPyro model"""
    fixed_values = fixed_values or {}
    sites = draw_sites(layout, context, config, dry_species, fixed_values)
    params = sites_to_params(sites, dry_species)

    flux = model_flux(params, context, config, layout)
    scale = obs_err if obs_err is not None else 0.01
    with handlers.mask(mask=obs_mask if obs_mask is not None else True):
        numpyro.sample("obs", dist.Normal(flux, scale), obs=obs_flux)


class FitProblem(NamedTuple):
    """One fit, set up for a single exposure or a night: the observation on the
    device, the model, and the point the fit starts from. :meth:`build` sets it up from
    a data dict, and :meth:`solve` fits it.

    ``fixed_values`` holds every pinned site and ``init_values`` the starting value of
    every free site, in the order of :func:`~enuma.inference.sites.iter_sites`; with the
    observation they are the arguments of :func:`telluric_model` (:meth:`model_kwargs`).
    """
    obs_flux: jnp.ndarray
    obs_err: jnp.ndarray
    obs_mask: jnp.ndarray
    context: ModelContext
    config: ModelConfig
    dry_species: Tuple[str, ...]
    layout: Layout
    fixed_values: Dict[str, jnp.ndarray]
    init_values: Dict[str, jnp.ndarray]
    #: The data dict and the configuration the fit was set up from.
    data: dict
    fit_config: FitConfig

    @classmethod
    def build(cls, data: dict, fit_config: FitConfig, n_exp: int, *, opacities=None,
              template_rv: Optional[float] = None, profile_ctx: Optional[ModelContext] = None,
              pinned: Optional[Dict[str, jnp.ndarray]] = None) -> "FitProblem":
        """Load the observation, build the context, choose the profile modes and
        partition the sites. ``data`` is a dict as
        :func:`~enuma.io.data_loader.prepare_spectra` returns it.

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
        obs_flux, obs_err = _on_device(data["flux"]), _on_device(data["err"])
        obs_mask = _on_device(likelihood_mask(data, fit_config))
        context, config = setup_model(fit_config, data["wave"], data["observation"], n_exp=n_exp,
                                      opacities=opacities)
        t_setup = time.perf_counter()
        dry_species = dry_species_of(context, tuple(fit_config.species))
        per_exp = per_exposure_sites(fit_config, dry_species) if n_exp else frozenset()
        layout = Layout(n_exp=n_exp, per_exposure=per_exp)
        # Before the template mode below, whose template the solver supplies later.
        if profile_ctx is None:
            context, config = select_lines(context, config, layout, obs_err, obs_mask,
                                           fit_config, dry_species)
            context = fit_profile_modes(context, config, layout, obs_err, obs_mask, fit_config,
                                        dry_species)
        else:
            context = _with_bases(context, profile_ctx)
            config = config._replace(line_corrections=context.line_tables is not None)
        t_modes = time.perf_counter()
        if template_rv is not None:
            config = config._replace(stellar_enabled=True, stellar_rot_half_width=0,
                                     stellar_rv_init=float(template_rv), stellar_vsini_init=0.0)
            context = context._replace(stellar_dv_kms=context.model_dv_kms)
        fixed_values, init_values = partition_sites(context, config, fit_config, dry_species, layout)
        for name, value in (pinned or {}).items():
            init_values.pop(name, None)
            fixed_values[name] = value
        problem = cls(obs_flux, obs_err, obs_mask, context, config, dry_species, layout,
                      fixed_values, init_values, data, fit_config)
        # Not with the learned template, which the solver puts in the context later.
        if template_rv is None and "continuum_coeffs" in init_values:
            init_values["continuum_coeffs"] = problem.continuum_start({**fixed_values, **init_values})
        t_end = time.perf_counter()
        logger.info("Fit prepared in %.2f s: model set up in %.2f s, profile modes in %.2f s, "
                    "continuum start in %.2f s.", t_end - t_start, t_setup - t_start,
                    t_modes - t_setup, t_end - t_modes)
        return problem

    def model_kwargs(self) -> dict:
        """The keyword arguments of :func:`telluric_model` for this fit."""
        return dict(context=self.context, config=self.config, obs_flux=self.obs_flux,
                    obs_err=self.obs_err, obs_mask=self.obs_mask, dry_species=self.dry_species,
                    layout=self.layout, fixed_values=self.fixed_values)

    def continuum_start(self, sites: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Solve for the continuum that best fits the data given the transmission
        spectrum of ``sites``: the weighted linear least-squares solution per order,
        under the weights' prior.
        """
        params = sites_to_params(sites, self.dry_species)
        model = model_flux(params, self.context, self.config, self.layout)
        basis = np.asarray(self.context.cont_bspline_matrix)       # (P, K)
        model = np.asarray(model).reshape(-1, basis.shape[0])
        flux = np.asarray(self.obs_flux).reshape(model.shape)
        weight = np.where(np.asarray(self.obs_mask, bool),
                          1.0 / np.asarray(self.obs_err) ** 2, 0.0).reshape(model.shape)
        shape = np.shape(sites["continuum_coeffs"])
        mean, sd = registry(self.dry_species)["continuum_coeffs"].normal(
            self.context, self.config, self.layout)
        prec = np.broadcast_to(sd ** -2, shape).reshape(model.shape[0], -1)
        mean = np.broadcast_to(mean, shape).reshape(prec.shape)
        out = np.empty(prec.shape)
        for r in range(model.shape[0]):
            design = model[r][:, None] * basis
            lhs = design.T @ (weight[r][:, None] * design) + np.diag(prec[r])
            out[r] = np.linalg.solve(lhs, design.T @ (weight[r] * flux[r]) + prec[r] * mean[r])
        return jnp.asarray(out.reshape(shape))

    def solve(self) -> FitResult:
        """Fit from ``init_values`` with ``fixed_values`` pinned, by Levenberg-Marquardt
        (:func:`~enuma.inference.optimizer.run_map`): the Gauss-Newton terms from the
        weighting functions of every exposure
        (:func:`~enuma.inference.profile_modes.gauss_newton_blocks`), the prior
        precisions and supports from the free sites' priors, and the stopping knobs from
        ``fit_config``."""
        names = tuple(self.init_values)
        sites = registry(self.dry_species)
        precision = {name: sites[name].normal(self.context, self.config, self.layout)[1] ** -2.0
                     for name in names}
        supports = {name: sites[name].prior(self.context, self.config, self.layout).support
                    for name in names}

        def normal_equations(free):
            params = sites_to_params({**self.fixed_values, **free}, self.dry_species)
            return gauss_newton_blocks(params, self.context, self.config, self.layout,
                                       self.obs_err, self.obs_mask, names)

        opt_sites, losses, param_history = run_map(
            telluric_model, self.model_kwargs(), init_values=self.init_values,
            supports=supports, prior_precision=precision, normal_equations=normal_equations,
            max_iterations=self.fit_config.max_iterations,
            tolerance=self.fit_config.convergence_tol)
        all_sites = {**opt_sites, **self.fixed_values}
        return FitResult(
            params=sites_to_params(all_sites, self.dry_species), sites=all_sites, losses=losses,
            data=self.data, obs_mask=self.obs_mask, context=self.context, config=self.config,
            fit_config=self.fit_config, dry_species=self.dry_species, layout=self.layout,
            param_history=param_history,
        )


def _take_orders(data: dict, order_idx: np.ndarray) -> dict:
    """Shallow copy of ``data`` with the per-order arrays (wave/flux/err/mask) sliced
    to ``order_idx`` along the order axis (-2); other entries pass through."""
    out = dict(data)
    for key in ("wave", "flux", "err", "mask"):
        if key in out:
            out[key] = np.take(np.asarray(out[key]), order_idx, axis=-2)
    return out


def _set_orders(base: jnp.ndarray, order_idx: np.ndarray, rows: jnp.ndarray) -> jnp.ndarray:
    """``base`` with its order-axis (-2) entries at ``order_idx`` replaced by ``rows``."""
    sl = (slice(None),) * (base.ndim - 2) + (jnp.asarray(order_idx),)
    return base.at[sl].set(rows)


def _slice_observation_orders(data: dict, fit_windows: Tuple[Tuple[float, float], ...]):
    """``(order_idx, fit_data)`` for the loaded orders overlapping any ``fit_windows``
    span, with ``fit_data`` sliced down to those orders."""
    wave = np.asarray(data["wave"])              # (O, P); order axis = -2
    o_min, o_max = wave.min(axis=-1), wave.max(axis=-1)   # (O,)
    keep = np.zeros(wave.shape[-2], dtype=bool)
    for a, b in fit_windows:
        keep |= (o_max >= a) & (o_min <= b)
    order_idx = np.nonzero(keep)[0]
    if order_idx.size == 0:
        raise ValueError(f"fit_windows {fit_windows} overlap none of the loaded orders "
                         f"(spanning {float(wave.min()):.1f}-{float(wave.max()):.1f} nm).")
    return order_idx, _take_orders(data, order_idx)


def _scatter_to_full(sub_params: ModelParameters, full_context: ModelContext,
                     full_config: ModelConfig, fit_config: FitConfig,
                     dry_species: Tuple[str, ...], layout: Layout,
                     order_idx: np.ndarray) -> ModelParameters:
    """Lift the windowed stage-1 params onto the full order set (the stage-2 seed):
    global (atmosphere) sites pass through; per-order sites take their full-order
    default with the fitted ``order_idx`` rows spliced in."""
    full_fixed, full_free = partition_sites(full_context, full_config, fit_config,
                                            dry_species, layout)
    full_default = {**full_fixed, **full_free}
    sub_sites = params_to_sites(sub_params)
    out: Dict[str, jnp.ndarray] = {}
    for name, default_val in full_default.items():
        out[name] = (_set_orders(default_val, order_idx, sub_sites[name])
                     if name in PER_ORDER_SITES else sub_sites[name])
    return sites_to_params(out, dry_species)


def _with_bases(ctx: ModelContext, source: ModelContext) -> ModelContext:
    """``ctx`` with the T and H2O profile bases (and latent priors) of ``source``,
    which latents fitted in ``source`` expand with, and with its corrected lines."""
    return ctx._replace(temp_basis=source.temp_basis, h2o_basis=source.h2o_basis,
                        temp_latent_sd=source.temp_latent_sd, h2o_latent_sd=source.h2o_latent_sd,
                        line_tables=source.line_tables)


def _refit_nuisance(seeded_params: ModelParameters, data: dict, rest_idx: np.ndarray,
                    fit_config: FitConfig, n_exp: int, profile_ctx: ModelContext, *,
                    opacities=None) -> ModelParameters:
    """Stage 2: fit only the per-order continuum/LSF/wave for the ``rest_idx`` orders
    (the ones stage 1 skipped), holding the seeded atmosphere frozen, and splice the
    fitted rows back into ``seeded_params``. ``profile_ctx`` carries the profile bases
    the seeded latents expand with."""
    if rest_idx.size == 0:
        return seeded_params

    seeded_sites = params_to_sites(seeded_params)
    rest = FitProblem.build(_take_orders(data, rest_idx), fit_config, n_exp, opacities=opacities,
                            profile_ctx=profile_ctx,
                            pinned={name: value for name, value in seeded_sites.items()
                                    if name not in PER_ORDER_SITES})   # frozen stage-1 atmosphere
    if not rest.init_values:
        return seeded_params

    fitted = rest.solve().sites
    for name in PER_ORDER_SITES:
        if name in rest.init_values:
            seeded_sites[name] = _set_orders(seeded_sites[name], rest_idx, fitted[name])
    return sites_to_params(seeded_sites, rest.dry_species)


def _fit_windowed(data: dict, fit_config: FitConfig, n_exp: int) -> FitResult:
    """Two-stage windowed fit. Stage 1 fits the full model on the orders overlapping
    ``fit_config.fit_windows``; stage 2 freezes that atmosphere and fits the per-order
    continuum/LSF/wave for the remaining orders, so the result spans every order."""
    order_idx, fit_data = _slice_observation_orders(data, fit_config.fit_windows)
    n_total = int(np.asarray(data["wave"]).shape[-2])
    if order_idx.size >= n_total:   # windows already cover every order
        return FitProblem.build(data, fit_config, n_exp).solve()

    opacities = load_opacities(fit_config, np.asarray(data["wave"]))

    logger.info("Stage 1: fit windows %s, %d/%d orders.",
                list(fit_config.fit_windows), order_idx.size, n_total)
    sub = FitProblem.build(fit_data, fit_config, n_exp, opacities=opacities).solve()

    full_mask = _on_device(likelihood_mask(data, fit_config))
    full_context, full_config = setup_model(fit_config, data["wave"], data["observation"],
                                            n_exp=n_exp, opacities=opacities)
    full_context = _with_bases(full_context, sub.context)
    dry_species = dry_species_of(full_context, tuple(fit_config.species))
    seeded = _scatter_to_full(sub.params, full_context, full_config, fit_config,
                              dry_species, sub.layout, order_idx)

    rest_idx = np.setdiff1d(np.arange(n_total), order_idx)
    logger.info("Stage 2: fit continuum/LSF/wave for the remaining %d orders, "
                "atmosphere frozen.", rest_idx.size)
    full_params = _refit_nuisance(seeded, data, rest_idx, fit_config, n_exp, sub.context,
                                  opacities=opacities)

    return FitResult(
        params=full_params, sites=params_to_sites(full_params), losses=sub.losses,
        data=data, obs_mask=full_mask, context=full_context, config=full_config,
        fit_config=fit_config, dry_species=dry_species, layout=sub.layout,
        param_history=sub.param_history,
    )


def _finish(result: FitResult) -> FitResult:
    """``result`` with what the spectrum measures of the T and H2O profiles
    (:func:`~enuma.inference.profile_modes.profile_posterior`) and of the line
    corrections (:func:`~enuma.inference.lines.line_posterior`), its quality logged."""
    result = result._replace(profile_info=profile_posterior(result))
    if result.context.line_tables is not None:
        result = result._replace(line_info=line_posterior(result))
    red_chi2, n_pix, n_free = result.reduced_chi2()
    logger.info("Best fit: reduced chi2 = %.3f (%d pixels, %d free parameters).",
                red_chi2, n_pix, n_free)
    # if result.config.lsf_profile == "voigt":
    #     logger.info("Voigt LSF: Lorentzian HWHM = %.3f x Gaussian sigma.",
    #                 float(lsf_gamma_ratio(result.params)))
    # info = result.profile_info
    # if info is None:
    #     return
    # low = info.z_km < 10.0
    # for label, unit, prefix, suffix in (("T", "K", "temp", "k"), ("H2O", "dex", "h2o", "dex")):
    #     modes = getattr(info, f"{prefix}_modes")
    #     if not modes:
    #         continue
    #     post = getattr(info, f"{prefix}_sigma_{suffix}")
    #     prior = getattr(info, f"{prefix}_sigma_prior_{suffix}")
    #     logger.info("%s profile: %d modes fitted, DOFS %.2f; posterior sigma %.3g %s at the "
    #                 "site, median %.3g %s below 10 km (prior %.3g %s).", label, modes,
    #                 getattr(info, f"{prefix}_dofs"), post[0], unit, float(np.median(post[low])),
    #                 unit, float(np.median(prior[low])), unit)
    # if info.dry_sigma_dex:
    #     cols = []
    #     for species, sigma in info.dry_sigma_dex.items():
    #         value = np.asarray(result.params.dry_vmr_scalars[species]).ravel()
    #         cols.append(f"{species} {float(value[0]):+.4f} ± {sigma:.4f}" if value.size == 1
    #                     else f"{species} ±{sigma:.4f} per exposure")
    #     logger.info("Dry columns, log10 offset from the reference (dex): %s.", ", ".join(cols))
    return result


def _fit(data: dict, fit_config: FitConfig, n_exp: int) -> FitResult:
    """Fit one exposure (``n_exp=0``) or a night of ``n_exp`` exposures, in two stages
    when ``fit_config.fit_windows`` is set, and assess the best fit."""
    if fit_config.fit_windows:
        result = _fit_windowed(data, fit_config, n_exp)
    else:
        result = FitProblem.build(data, fit_config, n_exp).solve()
    return _finish(result)


def fit_spectrum(
    data: dict,
    fit_config: FitConfig = FitConfig(),
    *,
    output_dir: Optional[str] = None,
) -> FitResult:
    """Fit a telluric model to a single multi-order exposure.

    Args:
        data: dict from :func:`~enuma.io.data_loader.load_fits_spectra`, or built by
            hand: ``wave``, ``flux`` and ``err`` ``(O, P)``, an optional ``mask`` and
            the ``observation``. The fit masks and normalises it with
            :func:`~enuma.io.data_loader.prepare_spectra`.
        fit_config: controls species, what to fit, polynomial degrees, GP
            priors, and optimiser settings.
        output_dir: directory, created if needed, that receives
            ``model_params.pkl`` (the best fit; see
            :func:`~enuma.io.results.save_model_params`), ``best_fit.npz`` (the
            best-fit spectrum; see :func:`~enuma.io.results.save_best_fit_spectrum`)
            and the diagnostic plots. ``None`` (the default) writes nothing.

    Returns:
        A :class:`FitResult`.
    """
    if fit_config.stellar_model == "gp":
        raise ValueError("stellar_model='gp' learns the stellar spectrum from a time "
                         "series; use fit_timeseries (one night) or fit_nights (several).")
    data = prepare_spectra(data)
    if data["flux"].ndim != 2:
        raise ValueError("fit_spectrum fits one exposure, 'flux' (O, P); got "
                         f"{data['flux'].shape}. Fit N exposures with fit_timeseries.")
    logger.info(
        "species=%s, fit_species=%s, backend=%s",
        list(fit_config.species), list(resolve_fit_species(fit_config)),
        jax.default_backend().upper()
    )
    result = _fit(data, fit_config, 0)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_model_params(result, out / "model_params.pkl")
        save_best_fit_spectrum(result, out / "best_fit.npz")
        result.plot(output_dir)
    return result


def fit_timeseries(data: dict, 
                   fit_config: FitConfig = FitConfig(),
                   output_dir: Optional[str] = None,
                   ) -> FitResult:
    """Jointly fit one night of multi-exposure spectra.

    All exposures are fitted together in one likelihood. The continuum is always
    fitted per exposure. The temperature and H2O profiles, dry-species columns,
    resolution and wavelength solution are each per exposure or shared across
    the night, set by the ``*_per_exposure`` flags of ``fit_config``. Sharing the
    dry-species columns lets the airmass variation over the night constrain them.

    Args:
        data: night dict from :func:`~enuma.io.data_loader.load_fits_spectra` (3-D
            flux), or built by hand: ``wave`` ``(O, P)`` shared by all exposures;
            ``flux``/``err`` and the optional ``mask`` ``(N, O, P)``; ``observation``,
            whose ``airmass`` and, optionally, ``mjd`` and ``baryrv`` are ``(N,)``.
            Without ``baryrv``, the barycentric RV is derived from the target
            coordinates, the MJDs and the observatory. The fit masks and normalises
            it with :func:`~enuma.io.data_loader.prepare_spectra`.
        fit_config: fit configuration; see :class:`~enuma.config.FitConfig`.
        output_dir: directory, created if needed, that receives
            ``model_params.pkl`` (the best fit; see
            :func:`~enuma.io.results.save_model_params`), ``best_fit.npz`` (the
            best-fit spectra; see :func:`~enuma.io.results.save_best_fit_spectrum`)
            and the time-series diagnostic plots. ``None`` (the default) writes
            nothing.

    Returns:
        A :class:`FitResult` whose per-exposure parameters carry a leading ``(N,)``
        axis (listed in ``result.layout.per_exposure``).

    Note:
        With ``fit_config.stellar_model="gp"`` the stellar spectrum is learned from
        the data (:func:`fit_nights` with one night); the result then also carries
        ``stellar`` and ``stellar_history``.
    """
    if fit_config.stellar_model == "gp":
        result = fit_nights([data], fit_config).nights[0]      # prepares and checks the data
    else:
        data = prepare_spectra(data)
        if data["flux"].ndim != 3:
            raise ValueError("fit_timeseries fits N exposures, 'flux' (N, O, P); got "
                             f"{data['flux'].shape}. Fit one exposure with fit_spectrum.")
        n_exp = int(np.asarray(data["flux"]).shape[0])
        airmass = data["observation"].airmass
        _pe = lambda flag: "per-exposure" if flag else "shared"
        logger.info(
            "%d exposures, airmass %.2f–%.2f, per_exposure_dry=%s, per_exposure_temperature=%s, per_exposure_h2o=%s, stellar=%s",
            n_exp, float(np.min(airmass)), float(np.max(airmass)),
            _pe(fit_config.dry_vmr_per_exposure), _pe(fit_config.temperature_per_exposure),
            _pe(fit_config.h2o_per_exposure), fit_config.stellar_enabled,
        )
        result = _fit(data, fit_config, n_exp)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_model_params(result, out / "model_params.pkl")
        save_best_fit_spectrum(result, out / "best_fit.npz")
        result.plot(output_dir)
    return result


def _seed_fits(datasets: Sequence[dict], fc: FitConfig, opacities) -> Tuple[FitResult, ...]:
    """Step 0 of :func:`fit_nights`: every night fitted with the fixed template, NewEra
    when ``fc`` gives the star's Teff and log g, else the tellurics alone."""
    newera = fc.stellar_teff is not None and fc.stellar_logg is not None
    logger.info("Seed fits with the %s.", "NewEra template" if newera
                else "tellurics only (no stellar_teff/logg)")
    fc_seed = dataclasses.replace(fc, stellar_model="newera", stellar_enabled=newera)
    return tuple(FitProblem.build(d, fc_seed, int(np.shape(d["flux"])[0]),
                                  opacities=opacities).solve() for d in datasets)


def _rest_frame(initial: Sequence[FitResult], fc: FitConfig) -> Tuple[float, float]:
    """``(rv, vsini)`` (km/s): the systemic RV that defines the template's rest frame and
    the rotation of a NewEra reference, the medians of the seed fits when they fitted
    the star, else ``fc``'s values."""
    seeded_star = all(r.config.stellar_enabled for r in initial)
    rv = float(fc.rv_kms)
    if seeded_star and fc.fit_rv:
        rvs = [float(np.asarray(r.sites["rv_systemic"])) for r in initial]
        rv = float(np.median(rvs))
        if np.ptp(rvs) > 0.5:
            logger.warning("Seed fits disagree on the systemic RV (%s km/s); using %.2f.",
                           ", ".join(f"{x:.2f}" for x in rvs), rv)
    vsini = (float(np.median([np.asarray(r.sites["vsini"]) for r in initial]))
             if seeded_star else float(fc.vsini))
    return rv, vsini


def _template_problems(datasets: Sequence[dict], initial: Sequence[FitResult], fc: FitConfig,
                       opacities, rv: float) -> Tuple[List[FitProblem], List[dict]]:
    """The nights with the learned template in place of NewEra, Doppler-shifted by
    ``rv``, and the sites each starts from: every free site from its seed fit where the
    shapes agree."""
    fc_gp = dataclasses.replace(fc, stellar_enabled=False)
    problems, sites = [], []
    for data, seed in zip(datasets, initial):
        problem = FitProblem.build(data, fc_gp, int(np.shape(data["flux"])[0]),
                                   opacities=opacities, template_rv=rv, profile_ctx=seed.context)
        start = {k: jnp.asarray(seed.sites[k]) for k, v in problem.init_values.items()
                 if k in seed.sites and np.shape(seed.sites[k]) == np.shape(v)}
        fresh = [k for k in problem.init_values if k not in start]
        if fresh:
            logger.info("Seed fit has no matching value for %s; starting from the defaults.",
                        fresh)
        problems.append(problem)
        sites.append({**problem.fixed_values, **problem.init_values, **start})
    return problems, sites


def fit_nights(datasets: Sequence[dict], fit_config: FitConfig = FitConfig(), *,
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
        datasets: night dicts, as for :func:`fit_timeseries`.
        fit_config: the fit configuration; the ``stellar_*`` knobs of the learned
            template (``stellar_reference``, ``stellar_node_kms``,
            ``stellar_gp_length_kms``, ``stellar_gp_sigma``,
            ``stellar_em_iterations``, ``stellar_em_tol``) apply. ``stellar_model``
            itself is not consulted.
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
        if d["flux"].ndim != 3:
            raise ValueError(f"Night {i} must hold N exposures, 'flux' (N, O, P); got "
                             f"{d['flux'].shape}. Fit one exposure with fit_spectrum.")
    if initial is not None and len(initial) != len(datasets):
        raise ValueError("Pass one initial fit per night.")

    # One set of opacity grids serves every night. Every order gets its own template
    # nodes: overlapping orders are masked apart first, so that the seed fits see the
    # same pixels.
    opacities = load_opacities(fc, *(np.asarray(d["wave"]) for d in datasets))
    datasets = mask_order_overlaps(datasets, fc, model_wave=opacities[1])

    # 0. Seed fits with the fixed template: the tellurics, and the stellar rest frame.
    initial = _seed_fits(datasets, fc, opacities) if initial is None else tuple(initial)
    rv, vsini = _rest_frame(initial, fc)
    problems, sites = _template_problems(datasets, initial, fc, opacities, rv)
    solver = TemplateSolver(problems, [d["wave"] for d in datasets],
                            [sites_to_params(s, p.dry_species) for s, p in zip(sites, problems)],
                            fc, opacities=opacities, rv_kms=rv, vsini_kms=vsini)

    history: List[dict] = []
    last: List[Optional[FitResult]] = [None] * len(problems)  # the latest telluric step
    losses: List[List[float]] = [[] for _ in problems]
    n_rounds = fc.stellar_em_iterations
    for r in itertools.count():
        final = r >= n_rounds
        # 1. Star step at the current tellurics and continuum, which the seed fit or the
        #    last telluric step fitted together for the current template.
        params = [sites_to_params(s, p.dry_species) for s, p in zip(sites, problems)]
        history.append(dict(
            round=r, **solver.solve(params, final=final),
            dry=[{k[len(DRY_PREFIX):]: np.asarray(v).ravel().tolist()
                  for k, v in s.items() if k.startswith(DRY_PREFIX)} for s in sites]))
        # The template changed: refit the continuum for it, so the telluric step starts
        # from it and the results carry it.
        for i, problem in enumerate(problems):
            if "continuum_coeffs" in problem.init_values:
                sites[i]["continuum_coeffs"] = solver.continuum(i, params[i])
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
            params=sites_to_params(sites[i], problem.dry_species), sites=sites[i],
            losses=losses[i], data=datasets[i], obs_mask=problem.obs_mask,
            context=solver.context(i), config=problem.config, fit_config=fc,
            dry_species=problem.dry_species, layout=problem.layout,
            param_history=None if last[i] is None else last[i].param_history,
            stellar=stellar, stellar_history=history)))
    return MultiNightResult(nights=tuple(nights), stellar=stellar, history=history,
                            initial=initial)