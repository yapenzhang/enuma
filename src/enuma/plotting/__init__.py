"""Figures of fits: ``spectrum`` for a single exposure (with the instrument, loss and
convergence figures every fit shares), ``timeseries`` for a night and ``stellar`` for the
learned stellar template. :meth:`~enuma.inference.result.FitResult.plot` writes those of a
fit."""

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
