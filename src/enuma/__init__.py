"""enuma: a JAX forward model and fitter for telluric absorption.

A typical fit::

    from enuma import FitConfig, LogNormal, Priors, fit_spectrum, load_fits_spectra

    data = load_fits_spectra("path/to/spectrum.fits", observatory="paranal",
                             wave_range=(2050, 2500))
    fit_config = FitConfig(fit_species=("h2o", "co2"),
                           priors=Priors(resolution=LogNormal(60_000)))
    result = fit_spectrum(data, fit_config)
    print(result)                               # the best fit with its errors
    corrected = result.corrected()              # .wave, .flux, .err, .mask
    result.plot()

The forward model and its setup are in ``enuma.model``, the fits in ``enuma.inference``
and the figures in ``enuma.plotting``.
"""

from enuma.backend import set_device, set_log_level
from enuma.config import FitConfig
from enuma.inference.files import load_fit, save_fit
from enuma.inference.fit import fit_nights, fit_spectrum, fit_timeseries
from enuma.inference.result import FitResult, MultiNightResult, telluric_at_airmass
from enuma.model.forward import forward_model, model_flux, telluric_flux
from enuma.model.setup import setup_model
from enuma.observation import ObsMetaData, Spectra, load_fits_spectra, prepare_spectra
from enuma.priors import GaussianProcess, LogNormal, Normal, Priors, TemplatePrior
from enuma.state import ModelConfig, ModelContext, ModelParameters

__all__ = [
    "set_device",
    "set_log_level",
    "load_fits_spectra",
    "prepare_spectra",
    "Spectra",
    "ObsMetaData",
    "FitConfig",
    # The priors of the free parameters (FitConfig.priors)
    "Priors",
    "Normal",
    "LogNormal",
    "GaussianProcess",
    "TemplatePrior",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
    "FitResult",
    "MultiNightResult",
    "save_fit",
    "load_fit",
    "telluric_at_airmass",
    # Lower level
    "setup_model",
    "forward_model",
    "model_flux",
    "telluric_flux",
    "ModelParameters",
    "ModelContext",
    "ModelConfig",
]
