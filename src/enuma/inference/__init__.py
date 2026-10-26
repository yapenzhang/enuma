"""The fitting layer: parameter registry, NumPyro model, SVI runner, and the
high-level fit entry points.

``sites`` is the registry of fittable quantities (and samples them via
``draw_sites``); ``optimizer`` runs AutoDelta SVI; ``fit`` defines the generative
model (``telluric_model``) and every fit entry point: :func:`fit_spectrum`,
:func:`fit_timeseries` and :func:`fit_nights`. ``stellar`` is the learned stellar
template, whose star step :func:`fit_nights` alternates with the SVI; it solves
with the block-tridiagonal algebra of ``banded``.
"""

from enuma.inference.sites import (
    Param,
    default_params,
    draw_sites,
    dry_species_of,
    iter_sites,
    partition_sites,
    per_exposure_sites,
    resolve_fit_species,
)
from enuma.inference.optimizer import run_svi
from enuma.inference.fit import (
    FitResult,
    MultiNightResult,
    fit_nights,
    fit_spectrum,
    fit_timeseries,
    telluric_model,
)
from enuma.inference.stellar import StellarTemplate, mask_order_overlaps

__all__ = [
    "Param",
    "default_params",
    "dry_species_of",
    "iter_sites",
    "partition_sites",
    "per_exposure_sites",
    "resolve_fit_species",
    "draw_sites",
    "telluric_model",
    "run_svi",
    "FitResult",
    "fit_spectrum",
    "fit_timeseries",
    "fit_nights",
    "mask_order_overlaps",
    "MultiNightResult",
    "StellarTemplate",
]
