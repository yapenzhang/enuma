"""The registry of the fit's sites: every parameter of the model the fit can free, with
its shape, its Normal prior and its ``fit_*`` toggle.

Every prior comes from ``config.priors``, the :class:`~enuma.priors.Priors` of
:attr:`FitConfig.priors <enuma.config.FitConfig.priors>`, directly or, for the T and H2O
profiles and the line corrections, through the context the setup built from it. A line
correction takes the default σ of its species where the priors give none.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.constants import R_UNIT
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext

__all__ = [
    "Param",
    "LINE_STRENGTH",
    "LINE_WIDTH",
    "LINE_SHIFT",
    "LINE_SITES",
    "STELLAR_SITES",
    "SCALAR_SITES",
    "PER_ORDER_SITES",
    "registry",
    "partition_sites",
]


@dataclass(frozen=True)
class Param:
    """A site of the fit: a parameter of the model with an independent Normal prior
    ``N(loc, scale²)`` on each of its elements, on the whole real line.

    ``shape`` and ``prior`` are functions of ``(ctx, config)``, where ``config.lead(name)``
    prepends the per-exposure ``(N,)`` axis of the sites that carry one. The fit starts
    from the prior mean (:meth:`init`), but for a free continuum, which it first fits to the
    data.
    """

    #: The name, a field of :class:`~enuma.state.ModelParameters` or ``dry_vmr_<species>``.
    name: str
    #: ``shape(ctx, config)``, the site's shape.
    shape: Callable[[ModelContext, ModelConfig], tuple[int, ...]]
    #: ``prior(ctx, config)``, the prior's ``(loc, scale)``, which broadcast to the shape.
    prior: Callable[[ModelContext, ModelConfig], tuple]
    #: ``is_free(fit_config)``, whether the fit frees the site.
    is_free: Callable[[FitConfig], bool]
    #: Whether the shape is (orders, coefficients), the element (o, k) acting on order o alone.
    per_order: bool = False

    def init(self, ctx: ModelContext, config: ModelConfig) -> jnp.ndarray:
        """The prior mean over the site's shape, on the device; a scalar site keeps the
        Python float of the configuration, weakly typed."""
        (loc, _), shape = self.prior(ctx, config), self.shape(ctx, config)
        if shape == ():
            return jnp.asarray(loc)
        # Broadcast by NumPy: jnp.full and the like compile an op for every new shape.
        return jnp.asarray(np.broadcast_to(loc, shape))

    def normal(self, ctx: ModelContext, config: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
        """The prior's ``(loc, scale)`` as NumPy arrays, which broadcast to the site's shape."""
        loc, scale = self.prior(ctx, config)
        return np.asarray(loc), np.asarray(scale)


def _scalar(name: str, prior_field: str, is_free: Callable[[FitConfig], bool]) -> Param:
    """A site of one element under ``config.priors.<prior_field>``: a
    :class:`~enuma.priors.Normal`, or the :class:`~enuma.priors.LogNormal` of the parameter
    whose ln the site is."""
    def prior(ctx, config):
        distribution = getattr(config.priors, prior_field)
        return distribution.loc, distribution.sigma

    return Param(name, shape=lambda ctx, config: (), prior=prior, is_free=is_free)


def _line_site(name: str, prior_field: str, is_free: Callable[[FitConfig], bool]) -> Param:
    """A line correction: one element per corrected line of ``ctx.line_tables``, under the
    line's own prior σ, the tables' ``prior_field``; empty without line tables."""
    def scale(ctx, config):
        return np.zeros(0) if ctx.line_tables is None else getattr(ctx.line_tables, prior_field)

    return Param(name, shape=lambda ctx, config: np.shape(scale(ctx, config)),
                 prior=lambda ctx, config: (0.0, scale(ctx, config)), is_free=is_free)


def _dry_site(species: str) -> Param:
    """The column offset (dex) of a dry species, ``(1,)`` or ``(N, 1)`` when fitted per
    exposure, under its ``priors.dry_vmr``."""
    name = f"{DRY_PREFIX}{species}"

    def prior(ctx, config):
        normal = config.priors.dry_vmr_for(species)
        return normal.loc, normal.sigma

    return Param(name, shape=lambda ctx, config: config.lead(name) + (1,), prior=prior,
                 is_free=lambda fit_config: species in fit_config.free_species)


# The T and H2O profiles: x − x_a = basis @ latent, the basis S_a^½ (or S_a^½ V_k once
# enuma.inference.profile_modes keeps the measured modes), so the latents are N(0, I).
# The GP priors (priors.temperature, priors.h2o) are in the basis, built by the setup.
_T_LATENT = Param(
    "t_latent",
    shape=lambda ctx, config: config.lead("t_latent") + (ctx.temp_basis.shape[1],),
    prior=lambda ctx, config: (0.0, 1.0),
    is_free=lambda fit_config: fit_config.fit_temperature,
)
_H2O_LATENT = Param(
    "h2o_latent",
    shape=lambda ctx, config: config.lead("h2o_latent") + (ctx.h2o_basis.shape[1],),
    prior=lambda ctx, config: (0.0, 1.0),
    is_free=lambda fit_config: "h2o" in fit_config.free_species,
)
# The resolving power of every order (instrument.resolving_power): the instrument's model,
# ln(R / R_UNIT) = level + κ (D − D_ref) + b P₂(x), with the level ln(R₀ / R_UNIT), plus each
# order's departure, a Legendre series across it. A custom LSF kernel is applied as measured:
# R does not enter the model.
_RESOLUTION_LEVEL = Param(
    "resolution_level",
    shape=lambda ctx, config: config.lead("resolution_level"),
    prior=lambda ctx, config: (float(np.log(config.priors.resolution.median / R_UNIT)),
                               config.priors.resolution.sigma),
    is_free=lambda fit_config: fit_config.fit_resolution and fit_config.lsf_profile != "custom",
)
_RESOLUTION_DISPERSION = _scalar(
    "resolution_dispersion", "resolution_dispersion",
    lambda fit_config: (fit_config.fit_resolution and fit_config.fit_resolution_dispersion
                        and fit_config.lsf_profile != "custom"))
_RESOLUTION_CURVATURE = _scalar(
    "resolution_curvature", "resolution_curvature",
    lambda fit_config: (fit_config.fit_resolution and fit_config.fit_resolution_curvature
                        and fit_config.lsf_profile != "custom"))
_RESOLUTION = Param(
    "resolution_coeffs",
    shape=lambda ctx, config: (config.lead("resolution_coeffs")
                               + (ctx.obs_wave.shape[0], config.n_resolution_coeffs)),
    prior=lambda ctx, config: config.priors.resolution_scatter.coefficients(
        config.n_resolution_coeffs),
    is_free=lambda fit_config: (fit_config.fit_resolution and fit_config.fit_resolution_per_order
                                and fit_config.lsf_profile != "custom"),
    per_order=True,
)
# The shape of the Voigt and of the top-hat LSF, one instrument-wide ratio each, fitted with
# the resolution as its log: the Lorentzian HWHM, or the full width of the top hat, over the
# σ of the Gaussian.
_LSF_GAMMA = _scalar(
    "ln_lsf_gamma_ratio", "lsf_gamma_ratio",
    lambda fit_config: fit_config.lsf_profile == "voigt" and fit_config.fit_resolution)
_LSF_TOPHAT = _scalar(
    "ln_lsf_tophat_ratio", "lsf_tophat_ratio",
    lambda fit_config: fit_config.lsf_profile == "tophat" and fit_config.fit_resolution)
_WAVE = Param(
    "wave_coeffs",
    shape=lambda ctx, config: (config.lead("wave_coeffs")
                               + (ctx.obs_wave.shape[0], config.n_wave_coeffs)),
    prior=lambda ctx, config: config.priors.wave_shift.coefficients(config.n_wave_coeffs),
    is_free=lambda fit_config: fit_config.fit_wave_solution,
    per_order=True,
)
_CONTINUUM = Param(
    "continuum_coeffs",
    shape=lambda ctx, config: (config.lead("continuum_coeffs")
                               + (ctx.obs_wave.shape[0], ctx.cont_bspline_matrix.shape[1])),
    prior=lambda ctx, config: (config.priors.continuum.loc, config.priors.continuum.sigma),
    is_free=lambda fit_config: fit_config.fit_continuum,
    per_order=True,
)
# The star's systemic RV and ln vsini, free only with the NewEra template on: the RV defines
# the rest frame of the learned template, which is already broadened. The model shifts the
# template by rv_systemic + context.baryrv, so a single exposure and a night share one
# systemic site; a vsini median of 0 (fit_nights' unrotated template) pins ln vsini at −inf.
_RV_SYSTEMIC = _scalar(
    "rv_systemic", "rv",
    lambda fit_config: (fit_config.stellar_enabled and fit_config.stellar_model == "newera"
                        and fit_config.fit_rv))
_LN_VSINI = _scalar(
    "ln_vsini", "vsini",
    lambda fit_config: (fit_config.stellar_enabled and fit_config.stellar_model == "newera"
                        and fit_config.fit_stellar_vsini))
#: The sites that act through the stellar template alone.
STELLAR_SITES = (_RV_SYSTEMIC.name, _LN_VSINI.name)
#: The sites of a single number: the instrument's ln R model, the shape of its LSF and the
#: star's RV and ln vsini.
SCALAR_SITES = (*(site.name for site in (_RESOLUTION_LEVEL, _RESOLUTION_DISPERSION,
                                         _RESOLUTION_CURVATURE, _LSF_GAMMA, _LSF_TOPHAT)),
                *STELLAR_SITES)

#: The sites of the line corrections ln(S / S_list), ln(γ / γ_list) and the line shift
#: (km/s), shared by every exposure of a night.
LINE_STRENGTH, LINE_WIDTH, LINE_SHIFT = "line_log_strength", "line_log_width", "line_shift_kms"
#: The sites of the line corrections, whose weighting functions are local to a line.
LINE_SITES = (LINE_STRENGTH, LINE_WIDTH, LINE_SHIFT)
_LINE_PARAMS = (
    _line_site(LINE_STRENGTH, "prior_strength", lambda fit_config: fit_config.fit_line_strengths),
    _line_site(LINE_WIDTH, "prior_width", lambda fit_config: fit_config.fit_line_widths),
    _line_site(LINE_SHIFT, "prior_shift", lambda fit_config: fit_config.fit_line_shifts),
)


def registry(dry_species: tuple[str, ...]) -> dict[str, Param]:
    """Every site by name, in the order of the fit's state vector, with the column offset
    of each of ``dry_species`` (``FitConfig.dry_species``)."""
    sites = (_T_LATENT, _H2O_LATENT, *(_dry_site(s) for s in dry_species),
             _RESOLUTION_LEVEL, _RESOLUTION_DISPERSION, _RESOLUTION_CURVATURE,
             _RESOLUTION, _LSF_GAMMA, _LSF_TOPHAT, _WAVE, _CONTINUUM,
             _RV_SYSTEMIC, _LN_VSINI, *_LINE_PARAMS)
    return {site.name: site for site in sites}


#: The sites of shape (orders, coefficients) whose element (o, k) acts on order o alone.
PER_ORDER_SITES = tuple(name for name, site in registry(()).items() if site.per_order)


def partition_sites(ctx: ModelContext, config: ModelConfig, fit_config: FitConfig
                    ) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    """``(fixed, free)``: every site at its prior mean, by whether ``fit_config`` frees it,
    in the order of :func:`registry`. ``config`` gives the per-exposure sites of a night
    their leading ``(N,)`` axis."""
    fixed, free = {}, {}
    for name, site in registry(fit_config.dry_species).items():
        init = site.init(ctx, config)
        # A site without elements (no line to correct) has nothing to fit.
        target = free if site.is_free(fit_config) and np.size(init) else fixed
        target[name] = init
    return fixed, free
