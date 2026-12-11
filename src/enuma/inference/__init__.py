"""The fitting layer: parameter registry, MAP optimiser, and the high-level fit entry
points.

``sites`` is the registry of fittable quantities and their Normal priors;
``optimizer`` finds the MAP by Levenberg-Marquardt; ``fit`` sets up a fit
(:class:`FitProblem`, whose misfit to the data the optimiser minimises with the
priors) and holds every fit entry point: :func:`fit_spectrum`,
:func:`fit_timeseries` and :func:`fit_nights`. ``stellar`` is the learned stellar
template, whose star step :func:`fit_nights` alternates with the telluric fit; it solves
with the block-tridiagonal algebra of ``banded``. ``lines`` chooses the corrections of
single lines of the line list that a spectrum measures, and reports them.
"""

from enuma.inference.sites import (
    LINE_SITES,
    PER_ORDER_SITES,
    Param,
    default_params,
    iter_sites,
    partition_sites,
    registry,
    resolve_fit_species,
)
from enuma.inference.optimizer import optimize
from enuma.inference.fit import (
    FitProblem,
    FitResult,
    MultiNightResult,
    fit_nights,
    fit_spectrum,
    fit_timeseries,
    likelihood_mask,
)
from enuma.inference.lines import LineInfo, line_posterior, line_table, select_lines
from enuma.inference.stellar import StellarTemplate, mask_order_overlaps

__all__ = [
    "Param",
    "PER_ORDER_SITES",
    "LINE_SITES",
    "registry",
    "default_params",
    "iter_sites",
    "partition_sites",
    "resolve_fit_species",
    "optimize",
    "FitProblem",
    "FitResult",
    "likelihood_mask",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
    "mask_order_overlaps",
    "MultiNightResult",
    "StellarTemplate",
    "LineInfo",
    "select_lines",
    "line_posterior",
    "line_table",
]
