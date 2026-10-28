"""Every fit entry point: :func:`fit_spectrum` (one exposure), :func:`fit_timeseries`
(one night) and :func:`fit_nights` (one or several nights with the learned stellar
template), and the NumPyro model they share (:func:`telluric_model`)."""

import dataclasses
import itertools
import logging
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.handlers as handlers

from enuma.model.setup import build_context, load_opacities
from enuma.model.forward import forward_model, forward_model_batched, lsf_gamma_ratio
from enuma.config import FitConfig
from enuma.io.results import save_best_fit_params_json, save_best_fit_spectrum_txt
from enuma.inference.sites import (
    draw_sites,
    dry_species_of,
    iter_sites,
    partition_sites,
    per_exposure_sites,
    resolve_fit_species,
    step_scales,
    _normal_prior,
)
from enuma.inference.optimizer import run_svi
from enuma.inference.profile_modes import ProfileInfo, fit_profile_modes, profile_posterior
from enuma.inference.stellar import StellarTemplate, TemplateSolver, mask_order_overlaps
from enuma.state import (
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
    #: Loss (negative ELBO) at every SVI step.
    losses: List[float]
    #: The input data dict, as passed to the fit.
    data: dict
    #: Boolean pixel mask actually used in the likelihood, i.e. the loader mask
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
    #: Parameter traces ``(recorded_steps, {site_name: trace})`` from the SVI run,
    #: or ``None`` when the result is rebuilt from a saved best fit.
    param_history: Optional[tuple] = None
    #: The learned stellar template (``stellar_model="gp"``), a
    #: :class:`~enuma.inference.stellar.StellarTemplate`; ``None`` otherwise.
    stellar: Optional[StellarTemplate] = None
    #: One dict per round of the template fit (``stellar_model="gp"``); ``None``
    #: otherwise. See :func:`fit_nights`.
    stellar_history: Optional[list] = None
    #: What the spectrum constrains of the T and H2O profiles about the best fit
    #: (posterior σ per layer, averaging kernels, DOFS), a
    #: :class:`~enuma.inference.profile_modes.ProfileInfo`; ``None`` when the result
    #: is rebuilt from a saved best fit.
    profile_info: Optional[ProfileInfo] = None

    def plot(self, output_dir: str = ".", *,
             comparison_fits: Optional[str] = None) -> None:
        """Write the standard diagnostic PDF set into ``output_dir``.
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
            output_path=str(out / "fit_results.png"),
            fit_species=self.fit_config.fit_species,
            comparison_fits=comparison_fits,
            profile_info=self.profile_info,
        )
        plot_instrument_diagnostics(
            self.params, self.context, self.config,
            output_path=str(out / "fit_instrument.png"),
        )
        plot_residuals_diagnostic(
            self.params, self.context, self.config, obs_flux, self.obs_mask,
            output_path=str(out / "fit_residuals_diagnostic.png"),
            comparison_fits=comparison_fits,
        )
        if self.losses:
            plot_loss_history(self.losses, output_path=str(out / "fit_loss_history.png"))
        if self.param_history is not None:
            plot_param_convergence(self.param_history,
                                   output_path=str(out / "fit_param_convergence.png"))

    def reduced_chi2(self) -> Tuple[float, int, int]:
        """``(reduced chi-square, pixels, free parameters)`` of the best fit: the
        chi-square over the pixels the likelihood used (``obs_mask``), divided by
        the pixels minus the free parameters."""
        if self.layout.n_exp:
            model = forward_model_batched(self.params, self.context, self.config, self.layout)
        else:
            model = forward_model(self.params, self.context, self.config)
        resid = (jnp.asarray(self.data["flux"]) - model) / jnp.asarray(self.data["err"])
        mask = jnp.asarray(self.obs_mask)
        chi2 = float(jnp.sum(jnp.where(mask, resid * resid, 0.0)))
        n_pix = int(jnp.sum(mask))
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


def _log_fit_quality(result: FitResult) -> None:
    """Log the reduced chi-square of a best fit, the fitted Voigt LSF width, and the
    constraints on the T and H2O profiles."""
    red_chi2, n_pix, n_free = result.reduced_chi2()
    logger.info("Best fit: reduced chi2 = %.3f (%d pixels, %d free parameters).",
                red_chi2, n_pix, n_free)
    if result.config.lsf_profile == "voigt":
        logger.info("Voigt LSF: Lorentzian HWHM = %.3f x Gaussian sigma.",
                    float(lsf_gamma_ratio(result.params)))
    info = result.profile_info
    if info is None:
        return
    low = info.z_km < 10.0
    for label, unit, prefix, suffix in (("T", "K", "temp", "k"), ("H2O", "dex", "h2o", "dex")):
        modes = getattr(info, f"{prefix}_modes")
        if not modes:
            continue
        post = getattr(info, f"{prefix}_sigma_{suffix}")
        prior = getattr(info, f"{prefix}_sigma_prior_{suffix}")
        logger.info("%s profile: %d modes fitted, DOFS %.2f; posterior sigma %.3g %s at the "
                    "site, median %.3g %s below 10 km (prior %.3g %s).", label, modes,
                    getattr(info, f"{prefix}_dofs"), post[0], unit, float(np.median(post[low])),
                    unit, float(np.median(prior[low])), unit)
    if info.dry_sigma_dex:
        cols = []
        for species, sigma in info.dry_sigma_dex.items():
            value = np.asarray(result.params.dry_vmr_scalars[species]).ravel()
            cols.append(f"{species} {float(value[0]):+.4f} ± {sigma:.4f}" if value.size == 1
                        else f"{species} ±{sigma:.4f} per exposure")
        logger.info("Dry columns, log10 offset from the reference (dex): %s.", ", ".join(cols))


def _load_observation(data: dict, fit_config: FitConfig):
    """Load the observation arrays and put them on the JAX device."""
    device = jax.devices()[0]
    put = lambda a: jax.device_put(jnp.asarray(a), device)
    obs_flux, obs_err = put(data["flux"]), put(data["err"])
    sat_mask = data["flux"] >= fit_config.saturation_mask_threshold
    obs_mask = put(np.asarray(data["mask"]) & sat_mask)
    return obs_flux, obs_err, obs_mask


def telluric_model(*, context: ModelContext, config: ModelConfig,
                   obs_flux: jnp.ndarray, obs_err: jnp.ndarray, obs_mask: jnp.ndarray,
                   dry_species: Tuple[str, ...], layout: Layout,
                   fixed_values: Dict[str, jnp.ndarray]):
    """NumPyro model"""
    fixed_values = fixed_values or {}
    sites = draw_sites(layout, context, config, dry_species, fixed_values)
    params = sites_to_params(sites, dry_species)

    # Continuum smoothness: soft prior on adjacent-node differences. 
    # cont = params.continuum_coeffs
    # numpyro.sample(
    #     "cont_smoothness",
    #     dist.Normal(0.0, 0.05).expand(list(cont.shape[:-1]) + [cont.shape[-1] - 1]),
    #     obs=jnp.diff(cont, axis=-1),
    # )

    model_flux = (forward_model(params, context, config) if layout.n_exp == 0
                  else forward_model_batched(params, context, config, layout))
    scale = obs_err if obs_err is not None else 0.01
    with handlers.mask(mask=obs_mask if obs_mask is not None else True):
        numpyro.sample("obs", dist.Normal(model_flux, scale), obs=obs_flux)


def _run_svi(model_kwargs: dict, init_values: Dict[str, jnp.ndarray],
             fit_config: FitConfig, *, print_freq: int, rng_seed: int):
    """``run_svi`` with the optimiser + convergence knobs taken from ``fit_config``,
    and the per-site steps of :func:`~enuma.inference.sites.step_scales`."""
    return run_svi(
        telluric_model, model_kwargs, init_values=init_values,
        max_steps=fit_config.max_steps, learning_rate=fit_config.learning_rate,
        convergence_ftol=fit_config.convergence_ftol,
        convergence_patience=fit_config.convergence_patience,
        convergence_check_every=fit_config.convergence_check_every,
        convergence_min_steps=fit_config.convergence_min_steps,
        step_scale=step_scales(model_kwargs["context"], model_kwargs["config"], fit_config,
                               model_kwargs["dry_species"], model_kwargs["layout"]),
        print_freq=print_freq, rng_seed=rng_seed,
    )


def _continuum_start(sites: Dict[str, jnp.ndarray], context: ModelContext, config: ModelConfig,
                     dry_species: Tuple[str, ...], layout: Layout, obs_flux, obs_err,
                     obs_mask) -> jnp.ndarray:
    """The continuum weights that best fit the data given the transmission of
    ``sites``: the weighted linear least-squares solution with their prior, per order
    (and exposure).

    ``sites`` must hold the continuum weights at 1: the B-splines sum to 1, so the
    model is then the transmission. Starting from these weights rather than from 1
    keeps the residuals of the first steps, and with them Adam's second moments,
    from being swamped by a continuum many per cent off.
    """
    params = sites_to_params(sites, dry_species)
    model = (forward_model(params, context, config) if not layout.n_exp
             else forward_model_batched(params, context, config, layout))
    basis = np.asarray(context.cont_bspline_matrix, np.float64)            # (P, K)
    model = np.asarray(model, np.float64).reshape(-1, basis.shape[0])
    flux = np.asarray(obs_flux, np.float64).reshape(model.shape)
    weight = np.where(np.asarray(obs_mask, bool), 1.0 / np.asarray(obs_err, np.float64) ** 2,
                      0.0).reshape(model.shape)
    shape = np.shape(sites["continuum_coeffs"])
    site = next(s for s in iter_sites(dry_species) if s.name == "continuum_coeffs")
    mean, sd = _normal_prior(site, context, config, layout)
    prec = np.broadcast_to(sd ** -2, shape).reshape(model.shape[0], -1)
    mean = np.broadcast_to(mean, shape).reshape(prec.shape)
    out = np.empty(prec.shape)
    for r in range(model.shape[0]):
        design = model[r][:, None] * basis
        lhs = design.T @ (weight[r][:, None] * design) + np.diag(prec[r])
        out[r] = np.linalg.solve(lhs, design.T @ (weight[r] * flux[r]) + prec[r] * mean[r])
    return jnp.asarray(out.reshape(shape), jnp.float32)


_PER_ORDER_SITES = ("resolution_coeffs", "wave_coeffs", "continuum_coeffs")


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
                     if name in _PER_ORDER_SITES else sub_sites[name])
    return sites_to_params(out, dry_species)


def _with_bases(ctx: ModelContext, source: ModelContext) -> ModelContext:
    """``ctx`` with the T and H2O profile bases (and latent priors) of ``source``,
    which latents fitted in ``source`` expand with."""
    return ctx._replace(temp_basis=source.temp_basis, h2o_basis=source.h2o_basis,
                        temp_latent_sd=source.temp_latent_sd, h2o_latent_sd=source.h2o_latent_sd)


def _refit_nuisance(seeded_params: ModelParameters, data: dict, rest_idx: np.ndarray,
                    fit_config: FitConfig, dry_species: Tuple[str, ...], layout: Layout,
                    profile_ctx: ModelContext, *, print_freq: int, rng_seed: int,
                    opacities=None) -> ModelParameters:
    """Stage 2: fit only the per-order continuum/LSF/wave for the ``rest_idx`` orders
    (the ones stage 1 skipped), holding the seeded atmosphere frozen, and splice the
    fitted rows back into ``seeded_params``. ``profile_ctx`` carries the profile bases
    the seeded latents expand with."""
    if rest_idx.size == 0:
        return seeded_params

    rest_data = _take_orders(data, rest_idx)
    obs_flux, obs_err, obs_mask = _load_observation(rest_data, fit_config)
    rest_ctx, rest_cfg = build_context(rest_data, fit_config, layout, opacities=opacities)
    rest_ctx = _with_bases(rest_ctx, profile_ctx)

    seeded_sites = params_to_sites(seeded_params)
    rest_fixed, rest_free = partition_sites(rest_ctx, rest_cfg, fit_config, dry_species, layout)
    fixed_values, init_values = {}, {}
    for site in iter_sites(dry_species):
        name = site.name
        if name not in _PER_ORDER_SITES:
            fixed_values[name] = seeded_sites[name]        # frozen stage-1 atmosphere
        elif site.is_free(fit_config):
            init_values[name] = rest_free[name]            # nuisance to fit
        else:
            fixed_values[name] = rest_fixed[name]          # pinned nuisance
    if not init_values:
        return seeded_params
    if "continuum_coeffs" in init_values:
        init_values["continuum_coeffs"] = _continuum_start(
            {**fixed_values, **init_values}, rest_ctx, rest_cfg, dry_species, layout,
            obs_flux, obs_err, obs_mask)

    opt_sites, _, _ = _run_svi(
        dict(context=rest_ctx, config=rest_cfg, obs_flux=obs_flux, obs_err=obs_err,
             obs_mask=obs_mask, dry_species=dry_species, layout=layout,
             fixed_values=fixed_values),
        init_values, fit_config, print_freq=print_freq, rng_seed=rng_seed)

    for name in _PER_ORDER_SITES:
        if name in opt_sites:
            seeded_sites[name] = _set_orders(seeded_sites[name], rest_idx, opt_sites[name])
    return sites_to_params(seeded_sites, dry_species)


class _Prepared(NamedTuple):
    """Everything one SVI pass needs for a single exposure or a night."""
    obs_flux: jnp.ndarray
    obs_err: jnp.ndarray
    obs_mask: jnp.ndarray
    context: ModelContext
    config: ModelConfig
    dry_species: Tuple[str, ...]
    layout: Layout
    fixed_values: Dict[str, jnp.ndarray]
    init_values: Dict[str, jnp.ndarray]


def _prepare(data: dict, fit_config: FitConfig, n_exp: int, *,
             opacities=None, template_rv: Optional[float] = None,
             profile_ctx: Optional[ModelContext] = None) -> _Prepared:
    """Load the observation, build the context, choose the profile modes and
    partition the sites.

    The T and H2O profiles are fitted on the modes the data constrain
    (:func:`~enuma.inference.profile_modes.fit_profile_modes`), unless
    ``profile_ctx`` is given: its bases are then used, so latents fitted with it
    stay valid as a warm start.

    With ``template_rv`` the model takes the learned stellar template of
    :func:`fit_nights` in place of NewEra: a spectrum on the model grid in the stellar
    rest frame (the solver puts it in the context), Doppler-shifted by the RV pinned
    at ``template_rv`` and not rotated, as it is the broadened spectrum already.
    ``fit_config`` then leaves ``stellar_enabled`` off, so that no NewEra template is
    loaded and the RV and vsini stay pinned."""
    obs_flux, obs_err, obs_mask = _load_observation(data, fit_config)
    context, config = build_context(data, fit_config, Layout(n_exp=n_exp), opacities=opacities)
    dry_species = dry_species_of(context, tuple(fit_config.species))
    per_exp = per_exposure_sites(fit_config, dry_species) if n_exp else frozenset()
    layout = Layout(n_exp=n_exp, per_exposure=per_exp)
    # Before the template mode below, whose template the solver supplies later.
    if profile_ctx is None:
        context = fit_profile_modes(context, config, layout, obs_err, obs_mask, fit_config,
                                    dry_species)
    else:
        context = _with_bases(context, profile_ctx)
    if template_rv is not None:
        config = config._replace(stellar_enabled=True, stellar_rot_half_width=0,
                                 stellar_rv_init=float(template_rv), stellar_vsini_init=0.0)
        context = context._replace(stellar_dv_kms=context.model_dv_kms)
    fixed_values, init_values = partition_sites(context, config, fit_config, dry_species, layout)
    # Not with the learned template, which the solver puts in the context later.
    if template_rv is None and "continuum_coeffs" in init_values:
        init_values["continuum_coeffs"] = _continuum_start(
            {**fixed_values, **init_values}, context, config, dry_species, layout,
            obs_flux, obs_err, obs_mask)
    return _Prepared(obs_flux, obs_err, obs_mask, context, config, dry_species, layout,
                     fixed_values, init_values)


def _optimize(prep: _Prepared, data: dict, fit_config: FitConfig, *,
              print_freq: int, rng_seed: int) -> FitResult:
    """Run SVI from ``prep.init_values`` with ``prep.fixed_values`` pinned, and
    reassemble the result."""
    opt_sites, losses, param_history = _run_svi(
        dict(context=prep.context, config=prep.config, obs_flux=prep.obs_flux,
             obs_err=prep.obs_err, obs_mask=prep.obs_mask, dry_species=prep.dry_species,
             layout=prep.layout, fixed_values=prep.fixed_values),
        prep.init_values, fit_config, print_freq=print_freq, rng_seed=rng_seed)

    all_sites = {**opt_sites, **prep.fixed_values}
    return FitResult(
        params=sites_to_params(all_sites, prep.dry_species), sites=all_sites, losses=losses,
        data=data, obs_mask=prep.obs_mask, context=prep.context, config=prep.config,
        fit_config=fit_config, dry_species=prep.dry_species, layout=prep.layout,
        param_history=param_history,
    )


def _fit_full(data: dict, fit_config: FitConfig, n_exp: int, *,
              print_freq: int, rng_seed: int, opacities=None) -> FitResult:
    """Single-pass fit core: load → build context → partition sites → SVI → reassemble."""
    prep = _prepare(data, fit_config, n_exp, opacities=opacities)
    return _optimize(prep, data, fit_config, print_freq=print_freq, rng_seed=rng_seed)


def _fit_windowed(data: dict, fit_config: FitConfig, n_exp: int, *,
                  print_freq: int, rng_seed: int) -> FitResult:
    """Two-stage windowed fit. Stage 1 fits the full model on the orders overlapping
    ``fit_config.fit_windows``; stage 2 freezes that atmosphere and fits the per-order
    continuum/LSF/wave for the remaining orders, so the result spans every order."""
    order_idx, fit_data = _slice_observation_orders(data, fit_config.fit_windows)
    n_total = int(np.asarray(data["wave"]).shape[-2])
    if order_idx.size >= n_total:   # windows already cover every order
        return _fit_full(data, fit_config, n_exp, print_freq=print_freq, rng_seed=rng_seed)

    opacities = load_opacities(fit_config, np.asarray(data["wave"], dtype=np.float64))

    logger.info("Stage 1: fit windows %s, %d/%d orders.",
                list(fit_config.fit_windows), order_idx.size, n_total)
    sub = _fit_full(fit_data, fit_config, n_exp, print_freq=print_freq, rng_seed=rng_seed,
                    opacities=opacities)

    _, _, full_mask = _load_observation(data, fit_config)
    full_context, full_config = build_context(data, fit_config, Layout(n_exp=n_exp),
                                              opacities=opacities)
    full_context = _with_bases(full_context, sub.context)
    dry_species = dry_species_of(full_context, tuple(fit_config.species))
    seeded = _scatter_to_full(sub.params, full_context, full_config, fit_config,
                              dry_species, sub.layout, order_idx)

    rest_idx = np.setdiff1d(np.arange(n_total), order_idx)
    logger.info("Stage 2: fit continuum/LSF/wave for the remaining %d orders, "
                "atmosphere frozen.", rest_idx.size)
    full_params = _refit_nuisance(seeded, data, rest_idx, fit_config, dry_species,
                                  sub.layout, sub.context, print_freq=print_freq,
                                  rng_seed=rng_seed, opacities=opacities)

    return FitResult(
        params=full_params, sites=params_to_sites(full_params), losses=sub.losses,
        data=data, obs_mask=full_mask, context=full_context, config=full_config,
        fit_config=fit_config, dry_species=dry_species, layout=sub.layout,
        param_history=sub.param_history,
    )


def _run_fit(data: dict, fit_config: FitConfig, n_exp: int, *,
             print_freq: int, rng_seed: int) -> FitResult:
    if fit_config.fit_windows:
        result = _fit_windowed(data, fit_config, n_exp,
                               print_freq=print_freq, rng_seed=rng_seed)
    else:
        result = _fit_full(data, fit_config, n_exp, print_freq=print_freq, rng_seed=rng_seed)
    result = result._replace(profile_info=profile_posterior(result))
    _log_fit_quality(result)
    return result


def fit_spectrum(
    data: dict,
    fit_config: FitConfig = FitConfig(),
    *,
    print_freq: int = 50,
    rng_seed: int = 42,
    save_params_json_path: str = "best_fit.json",
    save_spectrum_txt_path: str = "best_fit.txt",
) -> FitResult:
    """Fit a telluric model to a single multi-order exposure.

    Args:
        data: dict from ``load_fits_spectra`` (wave, flux, err, mask, airmass).
        fit_config: controls species, what to fit, polynomial degrees, GP
            priors, and optimiser settings.
        print_freq: progress-bar update cadence (cosmetic).
        rng_seed: PRNG seed for SVI initialisation.
        save_params_json_path: where the best-fit parameters are written (JSON;
            see :func:`~enuma.io.results.save_best_fit_params_json`).
        save_spectrum_txt_path: where the best-fit spectrum is written (text
            columns ``wavelength_nm flux_model flux_telluric``; see
            :func:`~enuma.io.results.save_best_fit_spectrum_txt`).

    Returns:
        A :class:`FitResult`; call ``result.plot(output_dir)`` to write the PDFs.
    """
    if fit_config.stellar_model == "gp":
        raise ValueError("stellar_model='gp' learns the stellar spectrum from a time "
                         "series; use fit_timeseries (one night) or fit_nights (several).")
    logger.info(
        "species=%s, fit_species=%s, steps=%d, backend=%s",
        list(fit_config.species), list(resolve_fit_species(fit_config)),
        fit_config.max_steps, jax.default_backend().upper()
    )
    result = _run_fit(data, fit_config, 0, print_freq=print_freq, rng_seed=rng_seed)
    
    save_best_fit_params_json(result.params, save_params_json_path, species=fit_config.species,
                              context=result.context, profile_info=result.profile_info)
    save_best_fit_spectrum_txt(result.params, result.context, result.config,
                                   save_spectrum_txt_path)
    return result


def fit_timeseries(data: dict, fit_config: FitConfig = FitConfig(), *,
                   print_freq: int = 10, rng_seed: int = 42) -> FitResult:
    """Jointly fit one night of multi-exposure spectra.

    All exposures are fitted together in one likelihood. The continuum is always
    fitted per exposure. The temperature and H2O profiles, dry-species columns,
    resolution and wavelength solution are each per exposure or shared across
    the night, set by the ``*_per_exposure`` flags of ``fit_config``. Sharing the
    dry-species columns lets the airmass variation over the night constrain them.

    Args:
        data: night dict from :func:`~enuma.io.data_loader.load_h5_spectra` or
            :func:`~enuma.io.data_loader.load_fits_spectra` (3-D flux): ``wave``
            ``(O, P)`` shared by all exposures; ``flux``/``err``/``mask``
            ``(N, O, P)``; ``airmass`` ``(N,)``; optionally ``mjd`` and ``baryrv``
            ``(N,)``. Without ``baryrv``, the barycentric RV is derived from the
            target RA/DEC, the MJDs and ``fit_config.observatory``.
        fit_config: fit configuration; see :class:`~enuma.config.FitConfig`.
        print_freq: progress-bar update cadence (cosmetic).
        rng_seed: PRNG seed for SVI initialisation.

    Returns:
        A :class:`FitResult` whose per-exposure parameters carry a leading ``(N,)``
        axis (listed in ``result.layout.per_exposure``). Call
        ``result.plot(output_dir)`` for the time-series diagnostics.

    Note:
        Unlike :func:`fit_spectrum`, nothing is written to disk. Save
        ``result.sites`` yourself, and regenerate the model cube with
        :func:`~enuma.model.forward.forward_model_batched`.

        With ``fit_config.stellar_model="gp"`` the stellar spectrum is learned from
        the data (:func:`fit_nights` with one night); the result then also carries
        ``stellar`` and ``stellar_history``.
    """
    if fit_config.stellar_model == "gp":
        return fit_nights([data], fit_config, print_freq=print_freq,
                          rng_seed=rng_seed).nights[0]

    n_exp = int(np.asarray(data["flux"]).shape[0])
    _pe = lambda flag: "per-exposure" if flag else "shared"
    logger.info(
        "%d exposures, airmass %.2f–%.2f, per_exposure_dry=%s, per_exposure_temperature=%s, per_exposure_h2o=%s, stellar=%s",
        n_exp, float(np.min(data["airmass"])), float(np.max(data["airmass"])),
        _pe(fit_config.dry_vmr_per_exposure), _pe(fit_config.temperature_per_exposure),
        _pe(fit_config.h2o_per_exposure), fit_config.stellar_enabled,
    )

    result = _run_fit(data, fit_config, n_exp, print_freq=print_freq, rng_seed=rng_seed)

    #TODO: save best-fit params and models

    return result


def fit_nights(datasets: Sequence[dict], fit_config: FitConfig = FitConfig(), *,
               initial: Optional[Sequence[FitResult]] = None,
               print_freq: int = 10, rng_seed: int = 42) -> MultiNightResult:
    """Learn the stellar spectrum and the tellurics from one or several nights.

    All nights must observe the same star with the same instrument setting. Each
    night keeps its own telluric and instrument parameters; the stellar spectrum
    is one template, in the star's rest frame, shared by every night. Orders that
    overlap in wavelength are first masked apart with
    :func:`~enuma.inference.stellar.mask_order_overlaps`, and the results carry that
    mask. The fit then runs the loop of ``docs/stellar.rst``:

    0. Fit every night with the fixed NewEra template, unless ``initial`` is given.
       This gives the tellurics and the stellar RV, which then defines the
       template's rest frame.
    1. **Star step** (:class:`~enuma.inference.stellar.TemplateSolver`), with the
       tellurics fixed: refit the prior's hyperparameters by the evidence and solve
       for the template, shared by every night. Then refit the continuum, which is
       linear given the template.
    2. **Telluric step**, with the template fixed: refit every night with the SVI,
       warm-started from the previous round.
    3. Repeat ``stellar_em_iterations`` times; finish with a star step at the final
       tellurics, which also gives the template's error bars.

    The prior mean, the reference spectrum (NewEra, flat, or a file), stays fixed in
    every round; only the template, the tellurics and the hyperparameters change.

    Args:
        datasets: night dicts, as for :func:`fit_timeseries`.
        fit_config: the fit configuration; the ``stellar_*`` knobs of the learned
            template (``stellar_reference``, ``stellar_node_kms``,
            ``stellar_gp_length_kms``, ``stellar_gp_sigma``,
            ``stellar_em_iterations``, ``stellar_mstep_steps``, ``stellar_em_tol``)
            apply. ``stellar_model`` itself is not consulted.
        initial: optional seed fits, one per night (e.g. earlier
            ``fit_timeseries`` results with the NewEra template). Without them every
            night is first fitted with the fixed template.
        print_freq: progress-bar update cadence (cosmetic).
        rng_seed: PRNG seed for the SVI runs.

    Returns:
        A :class:`MultiNightResult`. Each entry of ``history`` describes one star
        step: ``round``, ``neg2_lnz`` (−2 ln evidence without the data-only
        constant), ``chi2``, ``penalty``, ``logdet_post``, ``logdet_prior``, the
        hyperparameters (``sigma``, ``alpha`` and ``ell_kms``, per order),
        the dry-species columns per night (``dry``), and, after the
        telluric step, ``mstep_loss`` (final SVI loss per night).
    """
    fc = fit_config
    if fc.fit_windows:
        raise NotImplementedError("fit_windows is not supported with the learned template.")
    datasets = list(datasets)
    if initial is not None and len(initial) != len(datasets):
        raise ValueError("Pass one initial fit per night.")

    # One set of opacity grids serves every night. Every order gets its own template
    # nodes: overlapping orders are masked apart first, so that the seed fits see the
    # same pixels.
    opacities = load_opacities(fc, *(np.asarray(d["wave"], np.float64) for d in datasets))
    datasets = mask_order_overlaps(datasets, fc, model_wave=opacities[1])

    # 0. Seed fits with the fixed template: the tellurics, and the stellar rest frame.
    if initial is None:
        newera = fc.stellar_teff is not None and fc.stellar_logg is not None
        logger.info("Seed fits with the %s.", "NewEra template" if newera
                    else "tellurics only (no stellar_teff/logg)")
        fc_seed = dataclasses.replace(fc, stellar_model="newera", stellar_enabled=newera)
        initial = [_fit_full(d, fc_seed, int(np.shape(d["flux"])[0]), print_freq=print_freq,
                             rng_seed=rng_seed, opacities=opacities) for d in datasets]
    initial = tuple(initial)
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

    # The nights with the learned template in place of NewEra. Every free site starts
    # from the seed fit where the shapes agree.
    fc_gp = dataclasses.replace(fc, stellar_enabled=False)
    preps, sites = [], []
    for data, seed in zip(datasets, initial):
        prep = _prepare(data, fc_gp, int(np.shape(data["flux"])[0]), opacities=opacities,
                        template_rv=rv, profile_ctx=seed.context)
        start = {k: jnp.asarray(seed.sites[k]) for k, v in prep.init_values.items()
                 if k in seed.sites and np.shape(seed.sites[k]) == np.shape(v)}
        fresh = [k for k in prep.init_values if k not in start]
        if fresh:
            logger.info("Seed fit has no matching value for %s; starting from the defaults.",
                        fresh)
        preps.append(prep)
        sites.append({**prep.fixed_values, **prep.init_values, **start})
    solver = TemplateSolver(preps, [d["wave"] for d in datasets],
                            [sites_to_params(s, p.dry_species) for s, p in zip(sites, preps)],
                            fc, opacities=opacities, rv_kms=rv, vsini_kms=vsini)

    fc_m = dataclasses.replace(fc_gp, max_steps=fc.stellar_mstep_steps)
    history: List[dict] = []
    last: List[Optional[FitResult]] = [None] * len(preps)     # the latest telluric step
    losses: List[List[float]] = [[] for _ in preps]
    n_rounds = fc.stellar_em_iterations
    for r in itertools.count():
        final = r >= n_rounds
        # 1. Star step at the current tellurics and continuum, which the seed fit or the
        #    last telluric step fitted together for the current template.
        params = [sites_to_params(s, p.dry_species) for s, p in zip(sites, preps)]
        history.append(dict(
            round=r, **solver.solve(params, final=final),
            dry=[{k[len("dry_vmr_"):]: np.asarray(v).ravel().tolist()
                  for k, v in s.items() if k.startswith("dry_vmr_")} for s in sites]))
        # The template changed: refit the continuum for it, so the telluric step starts
        # from it and the results carry it.
        for i, prep in enumerate(preps):
            if "continuum_coeffs" in prep.init_values:
                sites[i]["continuum_coeffs"] = solver.continuum(i, params[i])
        if final:
            break
        if fc.stellar_em_tol > 0 and r > 0:
            prev = history[-2]["neg2_lnz"]
            if abs(prev - history[-1]["neg2_lnz"]) <= fc.stellar_em_tol * abs(prev):
                n_rounds = r + 1          # converged: one more telluric step, then finish

        # 2. Telluric step with the template fixed.
        mstep_loss = []
        for i, prep in enumerate(preps):
            res = _optimize(prep._replace(context=solver.context(i),
                                          init_values={k: sites[i][k] for k in prep.init_values}),
                            datasets[i], fc_m, print_freq=print_freq, rng_seed=rng_seed)
            last[i], sites[i] = res, dict(res.sites)
            losses[i].extend(res.losses)
            mstep_loss.append(float(res.losses[-1]))
        history[-1]["mstep_loss"] = mstep_loss

    # The final template goes with the final sites, whose continuum was refitted for it.
    stellar = solver.result()
    nights = []
    for i, prep in enumerate(preps):
        night = FitResult(
            params=sites_to_params(sites[i], prep.dry_species), sites=sites[i],
            losses=losses[i], data=datasets[i], obs_mask=prep.obs_mask,
            context=solver.context(i), config=prep.config, fit_config=fc,
            dry_species=prep.dry_species, layout=prep.layout,
            param_history=None if last[i] is None else last[i].param_history,
            stellar=stellar, stellar_history=history)
        nights.append(night._replace(profile_info=profile_posterior(night)))
        _log_fit_quality(nights[-1])
    return MultiNightResult(nights=tuple(nights), stellar=stellar, history=history,
                            initial=initial)