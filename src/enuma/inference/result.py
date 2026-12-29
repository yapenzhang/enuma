"""Fit results and their persistence: :class:`FitResult` and :class:`MultiNightResult`, the
pixels the likelihood uses, saving and loading a best fit, and the telluric transmission of
a fit at other airmasses."""

import logging
import os
import pickle
from dataclasses import replace
from typing import NamedTuple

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
from enuma.model.lines import subset_lines
from enuma.model.setup import setup_model
from enuma.observation import Spectra, prepare_spectra
from enuma.state import ModelConfig, ModelContext, ModelParameters, params_to_sites

__all__ = [
    "FitResult",
    "MultiNightResult",
    "likelihood_mask",
    "save_model_params",
    "load_model_params",
    "save_best_fit_spectrum",
    "save_fit",
    "telluric_at_airmass",
]

logger = logging.getLogger(__name__)


class FitResult(NamedTuple):
    """The result of the fit of one exposure or of a night.

    It comes from :func:`~enuma.inference.fit.fit_spectrum`,
    :func:`~enuma.inference.fit.fit_timeseries` or :func:`~enuma.inference.fit.fit_nights`;
    ``model_flux(params, context, config)`` (:func:`~enuma.model.forward.model_flux`)
    regenerates its best-fit model.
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


# The context fields that load_model_params, which sets the model up without the star, may not
# give back: the profile modes, the star's template, the barycentric RV of a single exposure
# and, after a windowed fit, the ln R references of its stage 1.
_SAVED_CONTEXT = ("temp_basis", "h2o_basis", "baryrv", "stellar_template", "res_ref")
# The fields of FitResult that save_model_params keeps as they are.
_SAVED_FIELDS = ("losses", "config", "fit_config", "stellar", "stellar_history",
                 "profile_info", "line_info", "obs_err")


def save_model_params(result: FitResult, path: str | os.PathLike) -> None:
    """Save the best fit of ``result``, of one exposure or of N, as a pickle file from
    which :func:`load_model_params` rebuilds the result."""
    ctx, tables = result.context, result.context.line_tables
    arrays = jax.device_get({
        "params": result.params._asdict(),
        "context": {name: getattr(ctx, name) for name in _SAVED_CONTEXT},
        "line_keys": (None if tables is None
                      else (tables.lines.key, tables.shape_lines.key))})
    with open(os.path.expanduser(path), "wb") as f:
        pickle.dump({**arrays, "mask": result.data.mask,
                     **{name: getattr(result, name) for name in _SAVED_FIELDS}}, f)


def load_model_params(path: str | os.PathLike, data: Spectra) -> FitResult:
    """The :class:`FitResult` of the best fit saved by :func:`save_model_params`.

    Args:
        path: the fit's ``model_params.pkl``.
        data: the spectra the fit was given, as
            :func:`~enuma.observation.load_fits_spectra` returns them or built by hand;
            they are prepared again and take the mask the fit used.

    Returns:
        The fit's result, its model set up again for ``data`` with the saved fit
        configuration, which loads the opacity grids, the line tables and the reference
        atmosphere.
    """
    with open(os.path.expanduser(path), "rb") as f:
        saved = pickle.load(f)
    # Files from before the refactor hold no mask. In later ones n_layers counted the layer
    # boundaries, one more than the profile modes have rows.
    if "mask" not in saved or len(saved["context"]["temp_basis"]) != saved["fit_config"].n_layers:
        raise ValueError(f"{path} was saved by an older version of enuma, whose files can no "
                         "longer be loaded: run the fit again.")
    data = prepare_spectra(data)
    if data.flux.shape != saved["mask"].shape:
        raise ValueError(f"data are not the spectra fitted in {path}: their flux is "
                         f"{data.flux.shape}, not {saved['mask'].shape}. Load them as for "
                         "the fit, from the same file with the same wave_range.")
    data = replace(data, mask=saved["mask"])
    fit_config = saved["fit_config"]

    # Without the star: the saved template replaces the one setup would load.
    context, _ = setup_model(data, replace(fit_config, stellar_enabled=False))
    # The lines the fit corrected, of those the line tables hold; none when it corrected
    # none.
    tables = None
    if saved["line_keys"] is not None:
        keys_s, keys_w = saved["line_keys"]
        keep_s = np.isin(context.line_tables.lines.key, keys_s)
        keep_w = np.isin(context.line_tables.shape_lines.key, keys_w)
        if keep_s.sum() != keys_s.size or keep_w.sum() != keys_w.size:
            raise ValueError(f"The lines corrected in {path} are not all in the line "
                             "tables: they changed since the fit.")
        tables = subset_lines(context.line_tables, keep_s, keep_w)
    context = context._replace(line_tables=tables, **jax.device_put(saved["context"]))

    # JAX's tree functions sort dict keys: the dry species go back in the fit's order.
    params = jax.device_put(ModelParameters(**saved["params"]))
    params = params._replace(dry_vmr_scalars={s: params.dry_vmr_scalars[s]
                                              for s in fit_config.dry_species})
    return FitResult(params=params, data=data, context=context,
                     **{name: saved[name] for name in _SAVED_FIELDS})


def save_best_fit_spectrum(result: FitResult, path: str | os.PathLike, *,
                           model: np.ndarray | None = None,
                           telluric: np.ndarray | None = None) -> None:
    """Save the best-fit spectrum of one exposure or of N as an ``.npz`` file.

    Its arrays are ``wave``, the pixels' wavelengths under the fitted wavelength solution
    (:func:`~enuma.model.instrument.corrected_wave`); ``flux``, the normalised flux the fit
    used; ``model``, the full model (:func:`~enuma.model.forward.model_flux`);
    ``telluric``, the telluric transmission alone
    (:func:`~enuma.model.forward.telluric_flux`); and ``mask``, the pixels the likelihood
    used. ``model`` and ``telluric`` are computed unless given.
    """
    params, ctx, config = result.params, result.context, result.config
    if model is None:
        model = model_flux(params, ctx, config)
    if telluric is None:
        telluric = telluric_flux(params, ctx, config)
    np.savez(os.path.expanduser(path), wave=corrected_wave(params, ctx), flux=result.data.flux,
             model=model, telluric=telluric, mask=result.obs_mask)


def save_fit(result: FitResult, output_dir: str | os.PathLike, *, suffix: str = "") -> None:
    """Write the outputs of a fit into ``output_dir``, created if needed.

    They are the best fit (``model_params.pkl``), the best-fit spectrum (``best_fit.npz``),
    the learned template if any (``stellar_template.npz``) and the diagnostic plots, every
    file name ending in ``_<suffix>`` when ``suffix`` is given.
    """
    path = output_paths(output_dir, suffix)
    model = np.asarray(model_flux(result.params, result.context, result.config))
    telluric = np.asarray(telluric_flux(result.params, result.context, result.config))
    save_model_params(result, path("model_params.pkl"))
    save_best_fit_spectrum(result, path("best_fit.npz"), model=model, telluric=telluric)
    if result.stellar is not None:
        result.stellar.save(path("stellar_template.npz"))
    result.plot(output_dir, suffix=suffix, model=model, telluric=telluric)


def telluric_at_airmass(result: FitResult, airmass: float | np.ndarray, *,
                        iwv_mm: float | np.ndarray | None = None) -> np.ndarray:
    """The telluric transmission of the best fit of a single exposure at other airmasses.

    These can be the airmasses of a science target observed in the same night and
    instrument setting as the fitted star.

    Args:
        result: the fit (:func:`~enuma.inference.fit.fit_spectrum`, or
            :func:`load_model_params` for a saved one).
        airmass: the airmass, a scalar or an array.
        iwv_mm: the zenith integrated water vapour (mm) to scale the fitted H2O profile to,
            keeping its shape: a scalar or an array that broadcasts with ``airmass``, such
            as the science frames' ``ObsMetaData.iwv_mm``, on the scale of
            :func:`~enuma.model.forward.integrated_water_vapour`. ``None`` keeps the fitted
            profile.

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
