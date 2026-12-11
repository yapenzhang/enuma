"""enuma: JAX-based forward model and fitter for telluric absorption.

Public API (typical user workflow):

    from enuma import load_fits_spectra, FitConfig, LogNormal, Priors, fit_spectrum

    data = load_fits_spectra("path/to/spectrum.fits", observatory="paranal",
                             wave_range=(2050, 2500))
    fc = FitConfig(fit_species=("h2o", "co2"),
                   priors=Priors(resolution=LogNormal(60_000)))
    result = fit_spectrum(data, fc)
    result.plot()

Lower-level building blocks live in role-based subpackages and can be imported
directly: ``enuma.model`` (forward model + setup, opacities, atmosphere),
``enuma.inference`` (sites, MAP optimiser, fits, learned stellar
template), ``enuma.io`` (loading + persistence), plus the top-level
``enuma.state``, ``enuma.config``, ``enuma.priors``, ``enuma.observation``,
``enuma.constants``, and ``enuma.plotting``.
"""

from enuma.backend import set_device, set_log_level
from enuma.io.data_loader import (
    load_fits_spectra,
    prepare_spectra,
)
from enuma.model.setup import setup_model
from enuma.observation import ObsMetaData, Spectra, get_observatory
from enuma.config import FitConfig
from enuma.priors import GaussianProcess, LogNormal, Normal, Priors, TemplatePrior
from enuma.inference.fit import (
    FitResult,
    MultiNightResult,
    fit_nights,
    fit_spectrum,
    fit_timeseries,
)
from enuma.inference.stellar import mask_order_overlaps
from enuma.model.forward import forward_model, forward_model_batched, telluric_at_airmass
from enuma.io.results import load_model_params, save_best_fit_spectrum, save_model_params
from enuma.state import ModelConfig, ModelContext, ModelParameters
from enuma.model.stellar import (
    build_stellar_template,
    fetch_phoenix_spectrum,
    normalize_template,
)

__all__ = [
    # High-level
    "set_device",
    "set_log_level",
    "load_fits_spectra",
    "prepare_spectra",
    "Spectra",
    "ObsMetaData",
    "FitConfig",
    # Priors of the free parameters (FitConfig.priors)
    "Priors",
    "Normal",
    "LogNormal",
    "GaussianProcess",
    "TemplatePrior",
    "FitResult",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
    "mask_order_overlaps",
    "MultiNightResult",
    "save_model_params",
    "load_model_params",
    "save_best_fit_spectrum",
    "telluric_at_airmass",
    # Stellar templates
    "fetch_phoenix_spectrum",
    "normalize_template",
    "build_stellar_template",
    # Observatory resolution (astropy site registry)
    "get_observatory",
    # Lower-level
    "setup_model",
    "forward_model",
    "forward_model_batched",
    "ModelParameters",
    "ModelContext",
    "ModelConfig",
    "plot_fit_results",
    "plot_residuals_diagnostic",
    "plot_instrument_diagnostics",
    "plot_loss_history",
    "plot_timeseries_residuals",
    "plot_timeseries_profiles",
    "plot_timeseries_parameters",
    "plot_timeseries_diagnostics",
    "plot_stellar_diagnostics",
]

# The plotting functions import matplotlib, slow to import: on first use only.
_PLOTTING = frozenset(name for name in __all__ if name.startswith("plot_"))


def __getattr__(name):
    if name in _PLOTTING:
        import enuma.plotting
        return getattr(enuma.plotting, name)
    raise AttributeError(f"module 'enuma' has no attribute {name!r}")
