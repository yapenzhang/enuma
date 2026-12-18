"""Fit results and their persistence: :class:`FitResult` and :class:`MultiNightResult`,
the pixels the likelihood uses, and saving and loading a best fit."""

import dataclasses
import logging
import os
import pickle
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from enuma._paths import output_paths
from enuma.config import FitConfig
from enuma.inference.lines import LineInfo
from enuma.inference.profile_modes import ProfileInfo
from enuma.inference.sites import partition_sites
from enuma.inference.stellar import StellarTemplate
from enuma.model.forward import integrated_water_vapour, model_flux, telluric_flux, telluric_only
from enuma.model.instrument import corrected_wave
from enuma.observation import Spectra, prepare_spectra
from enuma.state import ModelConfig, ModelContext, ModelParameters, params_to_sites

__all__ = [
    "FitResult",
    "MultiNightResult",
    "likelihood_mask",
    "save_model_params",
    "load_model_params",
    "save_best_fit_spectrum",
    "telluric_at_airmass",
]

logger = logging.getLogger(__name__)


class FitResult(NamedTuple):
    """Everything produced by :func:`~enuma.inference.fit.fit_spectrum` or
    :func:`~enuma.inference.fit.fit_timeseries`.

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
    #: :func:`~enuma.observation.prepare_spectra` returns them, masked and normalised.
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
    #: otherwise. See :func:`~enuma.inference.fit.fit_nights`.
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
    """Result of :func:`~enuma.inference.fit.fit_nights`."""
    #: Final fit of every night: the learned template is in ``context`` (so
    #: ``forward_model_batched`` reproduces the model) and in ``stellar``.
    nights: Tuple[FitResult, ...]
    #: The learned template with error bars and hyperparameters.
    stellar: StellarTemplate
    #: One dict per star step (round), see :func:`~enuma.inference.fit.fit_nights`.
    history: List[dict]
    #: The fixed-template fits that seeded the loop, one per night.
    initial: Tuple[FitResult, ...]


def likelihood_mask(data: Spectra, fit_config: FitConfig) -> np.ndarray:
    """The pixels the likelihood uses: the mask of the prepared spectra
    (:func:`~enuma.observation.prepare_spectra`) without the saturated pixels,
    whose flux is below ``fit_config.saturation_mask_threshold``."""
    return data.mask & (data.flux >= fit_config.saturation_mask_threshold)


# The context fields the fit chose from the data, the ones save_model_params keeps.
_SAVED_CONTEXT = ("temp_basis", "h2o_basis", "baryrv", "stellar_template", "res_ref")


def save_model_params(result, path: Union[str, os.PathLike]) -> None:
    """Save the best fit of a :class:`~enuma.inference.result.FitResult`, of one exposure
    or of N, as a pickle file from which :func:`load_model_params` rebuilds the
    result. 

    Args:
        result: the fit's result.
        path: the path to the saved pickle file.
    """
    ctx, tables = result.context, result.context.line_tables
    arrays = jax.device_get({
        "params": result.params._asdict(),
        "context": {k: getattr(ctx, k) for k in _SAVED_CONTEXT},
        "line_rows": (None if tables is None
                      else (tables.lines.row, tables.shape_lines.row))})
    with open(path, "wb") as f:
        pickle.dump({**arrays, "losses": list(result.losses),
                     "config": result.config,
                     "fit_config": result.fit_config, "stellar": result.stellar,
                     "stellar_history": result.stellar_history,
                     "profile_info": result.profile_info, "line_info": result.line_info,
                     "obs_err": result.obs_err}, f)


def load_model_params(path: Union[str, os.PathLike], data: Spectra) -> "FitResult":
    """The :class:`~enuma.inference.result.FitResult` of the best fit saved by
    :func:`save_model_params`, with the data it was fitted to.

    Args:
        path: the fit's ``model_params.pkl``.
        data: the spectra the fit was given, as
            :func:`~enuma.observation.load_fits_spectra` returns them or built by
            hand.

    Returns:
        The fit's result. Its model is set up again for the data's wavelengths and
        metadata with the saved fit configuration, which loads the opacity grids
        (and the line tables, with line corrections) and the reference atmosphere.
    """
    from enuma.inference.stellar import mask_order_overlaps
    from enuma.model.lines import subset_lines
    from enuma.model.setup import setup_model

    with open(path, "rb") as f:
        saved = pickle.load(f)
    data = prepare_spectra(data)
    fitted = np.shape(saved["params"]["continuum_coeffs"])[:-1]   # (O,), or (N, O) for N exposures
    if data.flux.shape[:-1] != fitted:
        raise ValueError(f"data are not the spectra fitted in {path}: their flux is "
                         f"{data.flux.shape}, not ({', '.join(map(str, fitted))}, P). "
                         "Load them as for the fit, from the same file with the same "
                         "wave_range.")
    fit_config = saved["fit_config"]

    # Without the star: the saved template replaces the one setup would load.
    context, _ = setup_model(dataclasses.replace(fit_config, stellar_enabled=False),
                             data.wave, data.meta, n_exp=data.n_exp)
    if saved["stellar"] is not None:     # fit_nights masked where orders overlap
        data = mask_order_overlaps(data, fit_config, model_wave=np.asarray(context.model_wave))
    # The lines the fit corrected, of those the line tables hold; none when it
    # corrected none.
    tables = None
    if saved["line_rows"] is not None:
        rows_s, rows_w = saved["line_rows"]
        keep_s = np.isin(np.asarray(context.line_tables.lines.row), rows_s)
        keep_w = np.isin(np.asarray(context.line_tables.shape_lines.row), rows_w)
        if keep_s.sum() != rows_s.size or keep_w.sum() != rows_w.size:
            raise ValueError(f"The lines corrected in {path} are not all in the line "
                             "tables: they changed since the fit.")
        tables = subset_lines(context.line_tables, keep_s, keep_w)
    context = context._replace(line_tables=tables, **jax.device_put(saved["context"]))

    # JAX's tree functions sort dict keys: the dry species go back in the fit's order.
    params = ModelParameters(**saved["params"])
    params = jax.device_put(params)
    params = params._replace(dry_vmr_scalars={s: params.dry_vmr_scalars[s]
                                              for s in fit_config.dry_species})
    return FitResult(
        params=params, losses=saved["losses"], data=data, context=context,
        config=saved["config"], fit_config=fit_config, stellar=saved["stellar"],
        stellar_history=saved["stellar_history"], profile_info=saved["profile_info"],
        line_info=saved["line_info"], obs_err=saved["obs_err"])


def save_best_fit_spectrum(result, path: Union[str, os.PathLike], *, model=None,
                           telluric=None) -> None:
    """Save the best-fit spectrum of one exposure or of N, as an ``.npz`` file:
    * ``wave``, the pixels' wavelengths under the fitted wavelength solution 
        (:func:`~enuma.model.instrument.corrected_wave`)
    * ``flux``, the observed flux the fit used, normalised
      (:func:`~enuma.observation.prepare_spectra`);
    * ``model``, the full model: telluric x continuum, x stellar when enabled
      (:func:`~enuma.model.forward.model_flux`);
    * ``telluric``, the telluric transmission alone: no continuum, stellar disabled
      (:func:`~enuma.model.forward.telluric_flux`);
    * ``mask``, the pixels the likelihood used

    ``model`` and ``telluric`` are computed unless given.
    """
    params, ctx, config = result.params, result.context, result.config
    if model is None:
        model = model_flux(params, ctx, config)
    if telluric is None:
        telluric = telluric_flux(params, ctx, config)
    np.savez(path, wave=corrected_wave(params, ctx),
             flux=result.data.flux, model=np.asarray(model),
             telluric=np.asarray(telluric), mask=np.asarray(result.obs_mask, bool))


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


def telluric_at_airmass(result, airmass, *, iwv_mm=None) -> np.ndarray:
    """The telluric transmission of a best fit at other airmasses, such as those of a
    science target observed in the same night and instrument setting as the fitted
    telluric standard star.

    Args:
        result: the :class:`~enuma.inference.result.FitResult` of a single exposure,
            from :func:`~enuma.inference.fit.fit_spectrum`, or from
            :func:`~enuma.inference.result.load_model_params` for a saved fit.
        airmass: the airmass, a scalar or an array.
        iwv_mm: the zenith integrated water vapour (mm) to scale the fitted H2O profile
            to, by one factor that keeps its shape: a scalar, or an array that
            broadcasts with ``airmass``, such as the IWV the science headers record
            (``ObsMetaData.iwv_mm``). It is on the scale of
            :func:`~enuma.model.forward.integrated_water_vapour`, which gives the IWV of the fitted
            profile. ``None`` keeps the fitted profile.

    Returns:
        The transmission on the pixels of the fitted spectrum (``data.wave``):
        ``(O, P)`` for a scalar ``airmass`` and ``iwv_mm``, else with their broadcast
        shape in front, e.g. ``(M, O, P)`` for ``M`` airmasses.
    """
    if result.config.n_exp:
        raise ValueError("telluric_at_airmass takes the fit of a single exposure; this "
                         f"is a series of {result.config.n_exp} exposures.")
    params, context, config = result.params, result.context, result.config

    airmass = np.asarray(airmass, dtype=float)
    if not np.all(np.isfinite(airmass) & (airmass > 0)):
        raise ValueError(f"airmass must be positive and finite; got {airmass}.")
    shape, h2o_scale = airmass.shape, None
    if iwv_mm is not None:
        iwv = np.asarray(iwv_mm, dtype=float)
        if not np.all(np.isfinite(iwv) & (iwv >= 0)):
            raise ValueError(f"iwv_mm must be non-negative and finite; got {iwv}.")
        fitted_iwv = integrated_water_vapour(context, params)
        if not fitted_iwv > 0:
            raise ValueError("The fitted H2O profile holds no water to scale.")
        logger.info("Fitted H2O profile: IWV %.3f mm; scaling it to iwv_mm.", fitted_iwv)
        shape = np.broadcast_shapes(shape, iwv.shape)
        h2o_scale = np.broadcast_to(iwv / fitted_iwv, shape)
        h2o_ref = np.asarray(context.vmr_ref_centers["h2o"])
    if config.wind_enabled:
        logger.warning("The line-of-sight winds stay those of the fitted pointing.")

    # The new values replace the context's with arrays of their shape and type, so that
    # the jitted model compiled for the fit serves every airmass.
    airmass = np.broadcast_to(airmass, shape)
    fit_airmass = np.asarray(context.airmass)
    out = np.empty(shape + np.shape(context.obs_wave))
    for idx in np.ndindex(shape):
        changes = {"airmass": jax.device_put(
            np.full(fit_airmass.shape, airmass[idx], fit_airmass.dtype))}
        if h2o_scale is not None:
            changes["vmr_ref_centers"] = {**context.vmr_ref_centers,
                                          "h2o": jax.device_put(h2o_ref * h2o_scale[idx])}
        out[idx] = np.asarray(telluric_only(params, context._replace(**changes), config))
    return out
