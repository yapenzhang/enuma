"""enuma: JAX-based forward model and fitter for telluric absorption.

Public API (typical user workflow):

    from enuma import load_fits_spectra, FitConfig, fit_spectrum

    data = load_fits_spectra("path/to/spectrum.fits", observatory="paranal",
                             wave_range=(2050, 2500))
    result = fit_spectrum(data, FitConfig(fit_species=("h2o", "co2")))
    result.plot()

Lower-level building blocks live in role-based subpackages and can be imported
directly: ``enuma.model`` (forward model + setup, opacities, atmosphere),
``enuma.inference`` (sites, NumPyro model, MAP optimiser, fits, learned stellar
template), ``enuma.io`` (loading + persistence), plus the top-level
``enuma.state``, ``enuma.config``, ``enuma.observation``, ``enuma.constants``, and
``enuma.plotting``.
"""

from enuma.backend import set_device, set_num_threads
from enuma.io.data_loader import (
    load_fits_spectra,
    load_h5_spectra,
)
from enuma.model.setup import setup_model
from enuma.observation import Observation, get_observatory
from enuma.config import FitConfig
from enuma.inference.fit import (
    FitResult,
    MultiNightResult,
    fit_nights,
    fit_spectrum,
    fit_timeseries,
)
from enuma.inference.stellar import mask_order_overlaps
from enuma.model.forward import forward_model, forward_model_batched
from enuma.io.results import (
    apply_saved_lines,
    apply_saved_profile_bases,
    generate_best_fit_spectrum,
    load_best_fit_params_json,
    load_timeseries_sites_npz,
    save_best_fit_params_json,
    save_best_fit_spectrum_txt,
    save_line_corrections_csv,
    save_timeseries_model_npz,
    save_timeseries_sites_npz,
)
from enuma.state import Layout, ModelConfig, ModelContext, ModelParameters
from enuma.model.stellar import (
    build_stellar_template,
    fetch_phoenix_spectrum,
    normalize_template,
)

__all__ = [
    # High-level
    "set_device",
    "set_num_threads",
    "load_fits_spectra",
    "load_h5_spectra",
    "Observation",
    "FitConfig",
    "FitResult",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
    "mask_order_overlaps",
    "MultiNightResult",
    "save_best_fit_params_json",
    "load_best_fit_params_json",
    "apply_saved_profile_bases",
    "apply_saved_lines",
    "save_line_corrections_csv",
    "save_best_fit_spectrum_txt",
    "save_timeseries_sites_npz",
    "load_timeseries_sites_npz",
    "save_timeseries_model_npz",
    "generate_best_fit_spectrum",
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
    "Layout",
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
