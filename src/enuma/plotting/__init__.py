"""The figures of a fit (:meth:`~enuma.inference.result.FitResult.plot` writes them), by module:

- ``spectrum``: a single exposure, and the instrument, loss and convergence of any fit;
- ``timeseries``: a night;
- ``stellar``: the learned stellar template.
"""

from enuma.plotting.spectrum import (
    STYLE,
    plot_instrument_diagnostics,
    plot_loss_history,
    plot_param_convergence,
    plot_profiles,
    plot_spectrum,
    plot_spectrum_diagnostics,
)
from enuma.plotting.stellar import (
    plot_static_residuals,
    plot_stellar_diagnostics,
    plot_stellar_history,
    plot_stellar_template,
)
from enuma.plotting.timeseries import (
    plot_timeseries_diagnostics,
    plot_timeseries_parameters,
    plot_timeseries_profiles,
    plot_timeseries_residuals,
)

__all__ = [
    "STYLE",
    "plot_spectrum",
    "plot_profiles",
    "plot_instrument_diagnostics",
    "plot_loss_history",
    "plot_param_convergence",
    "plot_spectrum_diagnostics",
    "plot_timeseries_residuals",
    "plot_timeseries_profiles",
    "plot_timeseries_parameters",
    "plot_timeseries_diagnostics",
    "plot_stellar_template",
    "plot_static_residuals",
    "plot_stellar_history",
    "plot_stellar_diagnostics",
]
