"""The fitting layer: parameter registry, NumPyro model, MAP optimiser, and the
high-level fit entry points.

``sites`` is the registry of fittable quantities (and samples them via
``draw_sites``); ``optimizer`` finds the MAP by Levenberg-Marquardt; ``fit`` defines the generative
model (``telluric_model``) and every fit entry point: :func:`fit_spectrum`,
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
    draw_sites,
    dry_species_of,
    iter_sites,
    partition_sites,
    per_exposure_sites,
    registry,
    resolve_fit_species,
)
from enuma.inference.optimizer import run_map
from enuma.inference.fit import (
    FitProblem,
    FitResult,
    MultiNightResult,
    fit_nights,
    fit_spectrum,
    fit_timeseries,
    likelihood_mask,
    telluric_model,
)
from enuma.inference.lines import LineInfo, line_posterior, line_table, select_lines
from enuma.inference.stellar import StellarTemplate, mask_order_overlaps

__all__ = [
    "Param",
    "PER_ORDER_SITES",
    "LINE_SITES",
    "registry",
    "default_params",
    "dry_species_of",
    "iter_sites",
    "partition_sites",
    "per_exposure_sites",
    "resolve_fit_species",
    "draw_sites",
    "telluric_model",
    "run_map",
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
