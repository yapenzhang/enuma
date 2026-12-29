"""Fit results: :class:`FitResult` and :class:`MultiNightResult`, the spectra corrected for
the tellurics, the pixels the likelihood uses, and the telluric transmission of a fit at
other airmasses."""

import logging
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.inference.lines import LineInfo
from enuma.inference.profile_modes import ProfileInfo
from enuma.inference.sites import partition_sites
from enuma.inference.stellar import StellarTemplate
from enuma.inference.summary import FitSummary, summarise
from enuma.model.forward import integrated_water_vapour, model_flux, telluric_flux, telluric_only
from enuma.model.instrument import corrected_wave
from enuma.model.setup import on_pixels
from enuma.observation import Spectra, prepare_spectra
from enuma.state import ModelConfig, ModelContext, ModelParameters, params_to_sites

__all__ = [
    "CorrectedSpectra",
    "FitResult",
    "MultiNightResult",
    "likelihood_mask",
    "telluric_at_airmass",
]

logger = logging.getLogger(__name__)


class CorrectedSpectra(NamedTuple):
    """Spectra with the telluric absorption divided out (:meth:`FitResult.corrected`), each
    array ``(O, P)`` for one exposure or ``(N, O, P)`` for N."""

    #: Vacuum wavelength (nm) of every pixel under the fitted wavelength solution.
    wave: np.ndarray
    #: Corrected flux, in the unit of the input; NaN where the input has none.
    flux: np.ndarray
    #: Its 1σ error from the noise; ``inf`` for an invalid pixel.
    err: np.ndarray
    #: ``True`` for the pixels to use.
    mask: np.ndarray
    #: The telluric transmission.
    telluric: np.ndarray


class FitResult(NamedTuple):
    """The result of the fit of one exposure or of a night.

    It comes from :func:`~enuma.inference.fit.fit_spectrum`,
    :func:`~enuma.inference.fit.fit_timeseries` or :func:`~enuma.inference.fit.fit_nights`,
    or from the file of a fit (:func:`~enuma.inference.files.load_fit`);
    ``model_flux(params, context, config)`` (:func:`~enuma.model.forward.model_flux`)
    regenerates its best-fit model. ``print`` shows its :meth:`summary`.
    """

    #: Best-fit (MAP) parameters, free and pinned.
    params: ModelParameters
    #: Loss (−ln posterior up to a constant) at the start and after every iteration, of stage 1
    #: in a windowed fit, of every telluric step in turn with the learned template.
    losses: list[float]
    #: The spectra the fit used, masked and normalised
    #: (:func:`~enuma.observation.prepare_spectra`).
    data: Spectra
    #: Model context (grids, opacities, reference atmosphere, GP factors, airmass).
    context: ModelContext
    #: Static model configuration; ``n_exp`` is 0 for a single exposure, and
    #: ``per_exposure`` names the sites with a leading ``(N,)`` axis.
    config: ModelConfig
    #: The fit configuration.
    fit_config: FitConfig
    #: The noise σ of every pixel in ``S_ε``, ``data.err`` with the NewEra template's error
    #: added in quadrature when the fit adds it (``FitConfig.stellar_template_error``).
    obs_err: np.ndarray
    #: Whether the optimiser converged, rather than stop at ``FitConfig.max_iterations`` or
    #: after rejected steps: in both stages of a windowed fit, in the last telluric step with
    #: the learned template.
    converged: bool = True
    #: Traces ``{site: trace}`` of the free sites at the start and after every iteration, of
    #: stage 1 in a windowed fit, of the last telluric step with the learned template (``None``
    #: without one); ``None`` for a loaded fit.
    param_history: dict[str, np.ndarray] | None = None
    #: The learned stellar template (``stellar_model="gp"``); ``None`` otherwise.
    stellar: StellarTemplate | None = None
    #: One dict per star step of the template fit (:func:`~enuma.inference.fit.fit_nights`);
    #: ``None`` otherwise.
    stellar_history: list[dict] | None = None
    #: What the spectrum measures of the T and H2O profiles and the dry-species columns.
    profile_info: ProfileInfo | None = None
    #: What the spectrum measures of the line corrections
    #: (:func:`~enuma.inference.lines.line_table` lists them); ``None`` without them.
    line_info: LineInfo | None = None
    #: Retrieval σ of each free site of a single number, by site (``"resolution_level"``,
    #: ``"rv_systemic"``, …), for a night's per-exposure one that of the middle exposure.
    scalar_sigma: dict[str, float] | None = None

    @property
    def sites(self) -> dict[str, jnp.ndarray]:
        """``params`` as a flat ``{site: value}`` dict (e.g. ``"t_latent"``,
        ``"dry_vmr_co2"``), free and pinned sites alike."""
        return params_to_sites(self.params)

    @property
    def free_sites(self) -> tuple[str, ...]:
        """The sites the fit freed, in the order of its state vector."""
        _, free = partition_sites(self.context, self.config, self.fit_config)
        return tuple(free)

    @property
    def obs_mask(self) -> np.ndarray:
        """The pixels the likelihood used (:func:`likelihood_mask`)."""
        return likelihood_mask(self.data, self.fit_config)

    def __repr__(self) -> str:
        shape = " x ".join(map(str, self.data.flux.shape))
        return (f"FitResult(flux {shape}, loss {self.losses[-1]:.2f} after "
                f"{len(self.losses) - 1} iterations; print() shows the best fit)")

    def __str__(self) -> str:
        return str(self.summary())

    def summary(self) -> FitSummary:
        """The best fit in physical units with its errors, which a fit logs at its end and
        ``print`` shows as text."""
        return summarise(self)

    def corrected(self, companion: Spectra | None = None, *, divide_by: str = "telluric",
                  min_transmission: float = 0.3) -> CorrectedSpectra:
        """The spectra with the fitted telluric transmission divided out, on the fitted
        wavelengths and in the unit of the input.

        Their error is the noise of the data divided likewise, so that it grows as 1/T; the
        errors of the transmission itself, such as those of the line list, are not in it.
        They show in the deep lines, which the mask leaves out.

        Args:
            companion: the spectra of another object in the slit, such as a companion of the
                star fitted, to correct instead: the same exposures and orders, on pixels
                that may have other wavelengths. The wavelength shift and the LSF are those
                fitted to the star.
            divide_by: ``"telluric"``, or ``"model"`` for the whole model, star and continuum
                included, which leaves 1 but for what the model does not hold, such as the
                lines of a planet.
            min_transmission: the transmission below which the mask leaves a pixel out,
                besides those that the mask of the data does.
        """
        if divide_by not in ("telluric", "model"):
            raise ValueError(f"divide_by must be 'telluric' or 'model'; got {divide_by!r}.")
        params, ctx, config, data = self.params, self.context, self.config, self.data
        if companion is not None:
            if divide_by == "model":
                raise ValueError("divide_by='model' takes no companion: the model holds the "
                                 "star that was fitted.")
            data = prepare_spectra(companion)
            _check_companion(data, self)
            ctx, config = on_pixels(ctx, config, data.wave)
        telluric = np.asarray(telluric_flux(params, ctx, config))
        divisor = (telluric / data.norm if divide_by == "telluric"
                   else np.asarray(model_flux(params, ctx, config)))
        divisor = np.where(divisor > 0, divisor, np.nan)
        # prepare_spectra set a flux that is not finite to 0 and its error to inf.
        flux = np.where((data.flux == 0) & np.isinf(data.err), np.nan, data.flux)
        wave = np.array(np.broadcast_to(corrected_wave(params, ctx), flux.shape))
        return CorrectedSpectra(wave, flux / divisor, data.err / divisor,
                                data.mask & (telluric >= min_transmission) & (divisor > 0),
                                telluric)

    def plot(self, output_dir: str | os.PathLike = ".", *, suffix: str = "",
             model: np.ndarray | None = None, telluric: np.ndarray | None = None) -> None:
        """Write the diagnostic figures into ``output_dir``, created if needed: those of a
        single exposure, or those of a night and of its learned template if any
        (``enuma.plotting``).

        A ``suffix`` ends every file name, before the extension
        (``fit_instrument_<suffix>.png``), so that the figures of several fits can share one
        directory. ``model`` and ``telluric`` are the best-fit model and telluric
        transmission (:func:`~enuma.model.forward.model_flux`,
        :func:`~enuma.model.forward.telluric_flux`) when already computed.
        """
        from enuma import plotting      # imported here: enuma.plotting imports this module

        if not self.config.n_exp:
            plotting.plot_spectrum_diagnostics(self, output_dir, suffix=suffix, model=model,
                                               telluric=telluric)
            return
        plotting.plot_timeseries_diagnostics(self, output_dir, suffix=suffix, model=model)
        if self.stellar is not None:
            plotting.plot_stellar_diagnostics(self, output_dir, suffix=suffix, model=model)

    def reduced_chi2(self) -> tuple[float, int, float]:
        """``(reduced chi-square, pixels, free parameters)`` of the best fit: the chi-square
        over the pixels the likelihood used, with their noise ``obs_err``, over the pixels
        minus the free parameters. A learned template counts with its effective number of
        parameters, the DOFS ``stellar.dofs``."""
        model = np.asarray(model_flux(self.params, self.context, self.config))
        mask = self.obs_mask
        resid = (self.data.flux[mask] - model[mask]) / self.obs_err[mask]
        chi2 = float(resid @ resid)
        n_pix = int(mask.sum())
        sites = self.sites
        n_free = sum(int(np.size(sites[name])) for name in self.free_sites)
        if self.stellar is not None:
            n_free += self.stellar.dofs
        return chi2 / max(n_pix - n_free, 1), n_pix, n_free


class MultiNightResult(NamedTuple):
    """The result of :func:`~enuma.inference.fit.fit_nights`."""

    #: The final fit of every night, with the learned template in ``context`` (so that
    #: ``model_flux`` reproduces the model) and in ``stellar``.
    nights: tuple[FitResult, ...]
    #: The learned template, with its error bars and hyperparameters.
    stellar: StellarTemplate
    #: One dict per star step (:func:`~enuma.inference.fit.fit_nights`).
    history: list[dict]
    #: The fixed-template fits that seeded the loop, one per night.
    initial: tuple[FitResult, ...]


def likelihood_mask(data: Spectra, fit_config: FitConfig) -> np.ndarray:
    """The pixels the likelihood uses: the mask of the prepared spectra without the
    saturated pixels, whose flux is below ``fit_config.saturation_mask_threshold``."""
    return data.mask & (data.flux >= fit_config.saturation_mask_threshold)


def _check_companion(data: Spectra, result: FitResult) -> None:
    """Raise unless ``data`` has the exposures, by their airmass, and the orders of the spectra
    ``result`` fitted, in the same sequence, on wavelengths that its model covers."""
    fitted, model_wave = result.data, np.asarray(result.context.model_wave)
    if data.flux.shape[:-1] != fitted.flux.shape[:-1]:
        raise ValueError("The companion must have the exposures and orders of the fit, flux "
                         f"{fitted.flux.shape[:-1] + ('P',)}; got {data.flux.shape}.")
    if data.meta.airmass is not None and fitted.meta.airmass is not None:
        airmass, fit_airmass = np.ravel(data.meta.airmass), np.ravel(fitted.meta.airmass)
        i = np.argmax(np.abs(airmass - fit_airmass))
        if abs(airmass[i] - fit_airmass[i]) > 0.01:
            raise ValueError("The companion must come from the exposures fitted: its airmass is "
                             f"{airmass[i]:.3f}, that of the fit {fit_airmass[i]:.3f}. For the "
                             "spectrum of another exposure, use telluric_at_airmass.")
    middle = data.wave.mean(axis=1)
    wrong = np.flatnonzero(
        (middle < fitted.wave[:, 0]) | (middle > fitted.wave[:, -1])
        | (data.wave[:, 0] < model_wave[0]) | (data.wave[:, -1] > model_wave[-1]))
    if wrong.size:
        spans = [f"{wave[wrong[0], 0]:.1f}-{wave[wrong[0], -1]:.1f} nm"
                 for wave in (data.wave, fitted.wave)]
        raise ValueError("The companion must have the orders of the fit in the same sequence: "
                         f"its order {wrong[0]} spans {spans[0]}, that of the fit {spans[1]}.")


def telluric_at_airmass(result: FitResult, airmass: float | np.ndarray, *,
                        iwv_mm: float | np.ndarray | None = None) -> np.ndarray:
    """The telluric transmission of the best fit of a single exposure at other airmasses.

    These can be the airmasses of a science target observed in the same night and
    instrument setting as the fitted star.

    Args:
        result: the fit (:func:`~enuma.inference.fit.fit_spectrum`, or
            :func:`~enuma.inference.files.load_fit` for a saved one).
        airmass: the airmass, a scalar or an array.
        iwv_mm: the zenith integrated water vapour (mm) to scale the fitted H2O profile to,
            keeping its shape: a scalar or an array that broadcasts with ``airmass``, such
            as the science frames' ``ObsMetaData.iwv_mm``, on the scale of
            :func:`~enuma.model.forward.integrated_water_vapour`. ``None`` keeps the fitted
            profile, with a warning: water changes within the hour.

    Returns:
        The transmission on the fitted pixels, ``(O, P)``, with the broadcast shape of
        ``airmass`` and ``iwv_mm`` in front: ``(M, O, P)`` for ``M`` airmasses.
    """
    if result.config.n_exp:
        raise ValueError("telluric_at_airmass takes the fit of a single exposure; this "
                         f"is a series of {result.config.n_exp} exposures.")
    params, ctx, config = result.params, result.context, result.config

    airmass = np.asarray(airmass, dtype=float)
    if not np.all(np.isfinite(airmass) & (airmass > 0)):
        raise ValueError(f"airmass must be positive and finite; got {airmass}.")
    shape, h2o_scale = airmass.shape, None
    if iwv_mm is not None:
        iwv = np.asarray(iwv_mm, dtype=float)
        if not np.all(np.isfinite(iwv) & (iwv >= 0)):
            raise ValueError(f"iwv_mm must be non-negative and finite; got {iwv}.")
        fitted_iwv = integrated_water_vapour(params, ctx)
        if not fitted_iwv > 0:
            raise ValueError("The fitted H2O profile holds no water to scale.")
        logger.info("Fitted H2O profile: IWV %.3f mm; scaling it to iwv_mm.", fitted_iwv)
        shape = np.broadcast_shapes(shape, iwv.shape)
        h2o_scale = np.broadcast_to(iwv / fitted_iwv, shape)
        h2o_ref = np.asarray(ctx.vmr_ref_centers["h2o"])
    elif "h2o" in ctx.vmr_ref_centers:
        logger.warning("The water column stays that of the fitted exposure, %.2f mm. It changes "
                       "within the hour: give iwv_mm, that of the science exposure.",
                       integrated_water_vapour(params, ctx))
    if config.wind_enabled:
        logger.warning("The line-of-sight winds stay those of the fitted pointing.")

    # The new values replace the context's with arrays of their shape and type, so that
    # the model, compiled once, serves every airmass.
    airmass = np.broadcast_to(airmass, shape)
    fit_airmass = np.asarray(ctx.airmass)
    out = np.empty(shape + np.shape(ctx.obs_wave))
    for idx in np.ndindex(shape):
        changes = {"airmass": jax.device_put(
            np.full(fit_airmass.shape, airmass[idx], fit_airmass.dtype))}
        if h2o_scale is not None:
            changes["vmr_ref_centers"] = {**ctx.vmr_ref_centers,
                                          "h2o": jax.device_put(h2o_ref * h2o_scale[idx])}
        out[idx] = np.asarray(telluric_only(params, ctx._replace(**changes), config))
    return out
