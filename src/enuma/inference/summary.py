"""The best fit in physical units with its errors: :class:`FitSummary`."""

from typing import NamedTuple

import numpy as np

from enuma.constants import R_UNIT
from enuma.model.forward import integrated_water_vapour
from enuma.state import DRY_PREFIX, exposures

__all__ = [
    "FitSummary",
    "summarise",
]

# A species counts as not measured when its σ is above this fraction of its prior's.
_UNMEASURED = 0.9


class FitSummary(NamedTuple):
    """The best fit in physical units
    (:meth:`FitResult.summary <enuma.inference.result.FitResult.summary>`); ``print`` shows it
    as text.

    A quantity is ``(value, sigma)``, or ``None`` when the model has none. ``sigma`` is the 1σ
    error that the noise gives it, every other free parameter retrieved jointly, and 0 when
    the fit held it. A value that a night has per exposure is ``(N,)``, its ``sigma`` that of
    the middle exposure.
    """

    #: Reduced chi-square, and the pixels and the free parameters it counts.
    reduced_chi2: float
    n_pixels: int
    n_free: float
    #: Whether the fit converged.
    converged: bool
    #: The fractions of all pixels that the fit left out: masked or invalid ones, and saturated
    #: ones (``FitConfig.saturation_mask_threshold``).
    bad_fraction: float
    saturated_fraction: float
    #: The instrument's resolving power R₀.
    resolving_power: tuple | None
    #: Zenith water column (mm).
    iwv_mm: tuple | None
    #: Column of every free dry species relative to its reference (%), by species.
    dry_percent: dict[str, tuple]
    #: The free dry species that the spectrum does not measure: their σ is that of the prior.
    unmeasured: tuple[str, ...]
    #: Systemic RV of the star (km/s).
    rv_kms: tuple | None
    #: Projected rotation of the star (km/s).
    vsini_kms: tuple | None

    def __str__(self) -> str:
        rows = [("R0", self.resolving_power, ",.0f"), ("water column (mm)", self.iwv_mm, ".3f"),
                *((f"{species.upper()} vs reference (%)", quantity, "+.2f",
                   *(["(not measured)"] if species in self.unmeasured else []))
                  for species, quantity in self.dry_percent.items()),
                ("RV (km/s)", self.rv_kms, ".3f"), ("vsini (km/s)", self.vsini_kms, ".2f")]
        lines = [f"reduced chi2 {self.reduced_chi2:.3f} ({self.n_pixels:,} pixels, "
                 f"{self.n_free:,.0f} free parameters), "
                 f"{'converged' if self.converged else 'NOT CONVERGED'}, "
                 f"{100 * self.bad_fraction:.1f} % of the pixels bad and "
                 f"{100 * self.saturated_fraction:.1f} % saturated"]
        for name, quantity, form, *note in rows:
            if quantity is None:
                continue
            value, sigma = quantity
            text = f"{np.median(value):{form}}"
            if np.size(value) > 1:
                text += f" [{np.min(value):{form}}, {np.max(value):{form}}]"
            error = f"± {sigma:{form.lstrip('+')}}" if sigma else "(held)"
            lines.append(" ".join([f"  {name:24s} {text} {error}", *note]))
        lines.append("  (errors from the noise; those of the line list count only for lines the "
                     "fit corrects)")
        return "\n".join(lines)

    __repr__ = __str__


def summarise(result) -> FitSummary:
    """The :class:`FitSummary` of a :class:`~enuma.inference.result.FitResult`; its errors are
    NaN before the fit has assessed them."""
    p, ctx, config, free = result.params, result.context, result.config, result.free_sites
    info, scalar_sigma = result.profile_info, result.scalar_sigma or {}

    def scalar(site, value, slope):
        """``value`` and its σ, ``slope`` times that of its scalar site."""
        sigma = scalar_sigma.get(site, np.nan) if site in free else 0.0
        return value, float(slope * sigma)

    resolving_power = iwv = rv = vsini = None
    if config.lsf_profile != "custom":
        r0 = R_UNIT * np.exp(np.asarray(p.resolution_level))
        resolving_power = scalar("resolution_level", r0, np.median(r0))
    if "h2o" in ctx.vmr_ref_centers:
        each = exposures(p, ctx, config) if config.lead("h2o_latent") else [(p, ctx)]
        iwv = (np.squeeze([integrated_water_vapour(*e) for e in each])[()],
               0.0 if "h2o_latent" not in free else np.nan if info is None else info.iwv_sigma_mm)
    dry, unmeasured = {}, []
    for species, dex in p.dry_vmr_scalars.items():
        if f"{DRY_PREFIX}{species}" in free:
            ratio = 10.0 ** np.asarray(dex)[..., 0]
            sigma_dex = np.nan if info is None else info.dry_sigma_dex[species]
            dry[species] = (100.0 * (ratio - 1.0),
                            float(100.0 * np.log(10.0) * np.median(ratio) * sigma_dex))
            if sigma_dex > _UNMEASURED * config.priors.dry_vmr_for(species).sigma:
                unmeasured.append(species)
    if config.stellar_enabled:
        rv = scalar("rv_systemic", float(p.rv_systemic), 1.0)
        if result.stellar is None:                  # the learned template is broadened already
            v = float(np.exp(p.ln_vsini))
            vsini = scalar("ln_vsini", v, v)
    red_chi2, n_pixels, n_free = result.reduced_chi2()
    good = result.data.mask
    return FitSummary(red_chi2, n_pixels, n_free, result.converged, float(np.mean(~good)),
                      float(np.mean(good & ~result.obs_mask)), resolving_power, iwv, dry,
                      tuple(unmeasured), rv, vsini)
