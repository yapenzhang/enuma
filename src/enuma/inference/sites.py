"""The registry of the fit's sites: every parameter of the model the fit can free, with
its shape, its Normal prior and its ``fit_*`` toggle.

Every prior comes from ``config.priors``, the :class:`~enuma.priors.Priors` of
:attr:`FitConfig.priors <enuma.config.FitConfig.priors>`, directly or, for the T and H2O
profiles and the line corrections, through the context the setup built from it.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.constants import R_UNIT
from enuma.state import (
    DRY_PREFIX,
    ModelConfig,
    ModelContext,
)

__all__ = [
    "Param",
    "PER_ORDER_SITES",
    "LINE_SITES",
    "resolve_fit_species",
    "iter_sites",
    "registry",
    "partition_sites",
]


@dataclass(frozen=True)
class Param:
    """A site of the fit: a parameter of the model with an independent Normal prior
    ``N(loc, scale²)`` on each of its elements, on the whole real line.

    ``shape`` and ``prior`` are lazy in ``(context, config)``: ``config.lead(name)``
    prepends the per-exposure ``(N,)`` axis to the shape of the sites that carry one,
    and ``prior`` gives ``(loc, scale)``, which broadcast to the shape, from
    ``config.priors``. The fit starts from the prior mean (:meth:`init`).
    """
    name: str
    shape: Callable[[ModelContext, ModelConfig], Tuple[int, ...]]
    prior: Callable[[ModelContext, ModelConfig], Tuple[object, object]]   # (mean, σ)
    is_free: Callable[[FitConfig], bool]                                   # FitConfig toggle
    # Shape (orders, coefficients), the element (o, k) acting on order o alone.
    per_order: bool = False

    def init(self, context: ModelContext, config: ModelConfig) -> jnp.ndarray:
        """The default guess: the prior mean over the site's shape. A scalar site keeps
        the Python float of the configuration, weakly typed on the device."""
        (loc, _), shape = self.prior(context, config), self.shape(context, config)
        return jnp.asarray(loc) if shape == () else _filled(loc, shape)

    def normal(self, context: ModelContext,
               config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and σ of the prior, NumPy arrays that broadcast to the site's shape."""
        loc, scale = self.prior(context, config)
        return np.asarray(loc), np.asarray(scale)


def _filled(value, shape) -> jnp.ndarray:
    """An array of ``shape`` filled with ``value`` (broadcast), built by NumPy and moved
    to the device: ``jnp.zeros`` and the like compile an op for every new shape."""
    return jnp.asarray(np.broadcast_to(value, shape))


def resolve_fit_species(fit_config: FitConfig) -> Tuple[str, ...]:
    """Species whose columns are free (``fit_species`` or, if None, all of ``species``)."""
    if fit_config.fit_species is None:
        return tuple(fit_config.species)
    return tuple(fit_config.fit_species)




def _normal(prior) -> Tuple[float, float]:
    """``(loc, scale)`` of a scalar prior of :class:`~enuma.priors.Priors`: the Normal on
    the fitted coordinate, ``ln x`` for a :class:`~enuma.priors.LogNormal`."""
    return prior.loc, prior.sigma


def wave_shift_prior(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Prior mean and σ (pixels) of the wavelength-shift coefficients, constant term
    first, from ``config.priors.wave_shift``. NumPy constants, so that building them
    compiles nothing."""
    return config.priors.wave_shift.coefficients(config.n_wave_coeffs)


def resolution_prior(config: ModelConfig) -> Tuple[float, float]:
    """Prior mean and σ of ``ModelParameters.resolution_level``, ln(R₀ / 1e5), from
    ``config.priors.resolution``: about the log of its median over 1e5."""
    prior = config.priors.resolution
    return float(np.log(prior.median / R_UNIT)), float(prior.sigma)


def resolution_scatter_prior(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Prior mean and σ of each order's departure from the instrument's log-resolution
    model (``ModelParameters.resolution_coeffs``), constant term first: about 0, with
    the widths of ``config.priors.resolution_scatter``."""
    n = config.n_resolution_coeffs
    return np.zeros(n), config.priors.resolution_scatter_widths(n)


# The T and H2O profiles: x − x_a = basis @ latent, the basis S_a^½ (or S_a^½ V_k once
# enuma.inference.profile_modes keeps the measured modes), so the latents are N(0, I).
# The GP priors (priors.temperature, priors.h2o) are in the basis, built by the setup.
_T_LATENT = Param(
    "t_latent",
    shape=lambda c, cfg: cfg.lead("t_latent") + (c.temp_basis.shape[1],),
    prior=lambda c, cfg: (0.0, 1.0),
    is_free=lambda f: f.fit_temperature,
)
_H2O_LATENT = Param(
    "h2o_latent",
    shape=lambda c, cfg: cfg.lead("h2o_latent") + (c.h2o_basis.shape[1],),
    prior=lambda c, cfg: (0.0, 1.0),
    is_free=lambda f: "h2o" in resolve_fit_species(f),
)
# The resolving power of every order (instrument.order_ln_resolution): the instrument's
# model, ln R = level + κ (D − D_ref) + b P₂(x) with D = ln(λ / (dλ/dpix)) from the
# wavelength grid, plus the order's departure, a Legendre series across it. The level
# (priors.resolution, how well the instrument's R is known), κ
# (priors.resolution_dispersion) and b (priors.resolution_curvature) are the
# instrument's; the departures (priors.resolution_scatter) let the orders differ. A
# custom LSF kernel is applied as measured: R(λ) does not enter the model.
_RESOLUTION_LEVEL = Param(
    "resolution_level",
    shape=lambda c, cfg: cfg.lead("resolution_level"),
    prior=lambda c, cfg: resolution_prior(cfg),
    is_free=lambda f: f.fit_resolution and f.lsf_profile != "custom",
)
_RESOLUTION_DISPERSION = Param(
    "resolution_dispersion",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.resolution_dispersion),
    is_free=lambda f: (f.fit_resolution and f.fit_resolution_dispersion
                       and f.lsf_profile != "custom"),
)
_RESOLUTION_CURVATURE = Param(
    "resolution_curvature",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.resolution_curvature),
    is_free=lambda f: (f.fit_resolution and f.fit_resolution_curvature
                       and f.lsf_profile != "custom"),
)
_RESOLUTION = Param(
    "resolution_coeffs",
    shape=lambda c, cfg: (cfg.lead("resolution_coeffs")
                          + (c.obs_wave.shape[0], cfg.n_resolution_coeffs)),
    prior=lambda c, cfg: resolution_scatter_prior(cfg),
    is_free=lambda f: (f.fit_resolution and f.fit_resolution_per_order
                       and f.lsf_profile != "custom"),
    per_order=True,
)
# Lorentzian HWHM of the Voigt LSF over its Gaussian sigma: one instrument-wide
# value, fitted with the resolution. The site is its log, under the LogNormal
# priors.lsf_gamma_ratio, so the ratio the model uses, its exponential, is positive.
_LSF_GAMMA = Param(
    "ln_lsf_gamma_ratio",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.lsf_gamma_ratio),
    is_free=lambda f: f.lsf_profile == "voigt" and f.fit_resolution,
)
# Full width of the top hat of the top-hat LSF over the sigma of its Gaussian: one
# instrument-wide value, fitted with the resolution as its log, under the LogNormal
# priors.lsf_tophat_ratio.
_LSF_TOPHAT = Param(
    "ln_lsf_tophat_ratio",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.lsf_tophat_ratio),
    is_free=lambda f: f.lsf_profile == "tophat" and f.fit_resolution,
)
_WAVE = Param(
    "wave_coeffs",
    shape=lambda c, cfg: cfg.lead("wave_coeffs") + (c.obs_wave.shape[0], cfg.n_wave_coeffs),
    prior=lambda c, cfg: wave_shift_prior(cfg),
    is_free=lambda f: f.fit_wave_solution,
    per_order=True,
)
_CONTINUUM = Param(
    "continuum_coeffs",
    shape=lambda c, cfg: (cfg.lead("continuum_coeffs")
                          + (c.obs_wave.shape[0], c.cont_bspline_matrix.shape[1])),
    prior=lambda c, cfg: _normal(cfg.priors.continuum),
    is_free=lambda f: f.fit_continuum,
    per_order=True,
)

# Stellar Doppler shift + rotation. Free only when the stellar template is on
# (``stellar_enabled``); pinned at their prior means otherwise, which the forward model
# ignores. The free site is the *systemic* velocity; the barycentric term rides on
# ``context.baryrv`` and the forward model forms the net shift ``rv_systemic + baryrv``
# (see :func:`enuma.model.forward.forward_model`), so a single exposure and a night
# share one systemic site. vsini is fitted as ln vsini, whose Normal prior, like every
# other site's, covers the whole real line; a median of 0, the unrotated template of
# :func:`~enuma.inference.fit.fit_nights`, pins it at −inf.
_RV_SYSTEMIC = Param(
    "rv_systemic",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.rv),
    is_free=lambda f: f.stellar_enabled and f.fit_rv,
)
_LN_VSINI = Param(
    "ln_vsini",
    shape=lambda c, cfg: (),
    prior=lambda c, cfg: _normal(cfg.priors.vsini),
    is_free=lambda f: f.stellar_enabled and f.fit_stellar_vsini,
)


# Per-line corrections of the line list (:mod:`enuma.model.lines`): one element per
# corrected line of ``context.line_tables``, with the line's own prior σ (that of its
# line table, or of priors.line_*), shared by every exposure of a night. Without line
# tables the sites are empty.
def _line_site(name: str, sigma: str, is_free) -> Param:
    def scale(c, cfg):
        return np.zeros(0) if c.line_tables is None else getattr(c.line_tables, sigma)

    return Param(
        name,
        shape=lambda c, cfg: np.shape(scale(c, cfg)),
        prior=lambda c, cfg: (0.0, scale(c, cfg)),
        is_free=is_free,
    )


_LINE_STRENGTH = _line_site("line_log_strength", "prior_strength", lambda f: f.fit_line_strengths)
_LINE_WIDTH = _line_site("line_log_width", "prior_width", lambda f: f.fit_line_widths)
_LINE_SHIFT = _line_site("line_shift_kms", "prior_shift", lambda f: f.fit_line_shifts)
#: The sites of the line corrections, whose weighting functions are local to a line.
LINE_SITES = (_LINE_STRENGTH.name, _LINE_WIDTH.name, _LINE_SHIFT.name)


def _dry_site(species: str) -> Param:
    """A dry-species scalar log10 column-offset site (``(1,)``, or ``(N, 1)`` when
    fit per exposure), under ``priors.dry_vmr`` of its species."""
    name = f"{DRY_PREFIX}{species}"
    return Param(
        name,
        shape=lambda c, cfg: cfg.lead(name) + (1,),
        prior=lambda c, cfg: _normal(cfg.priors.dry_vmr_for(species)),
        is_free=lambda f, s=species: s in resolve_fit_species(f),
    )


def iter_sites(dry_species: Tuple[str, ...]) -> Tuple[Param, ...]:
    """The full ordered site spec, with the dry-column family of ``dry_species``
    (``FitConfig.dry_species``) spliced in."""
    return (_T_LATENT, _H2O_LATENT, *(_dry_site(s) for s in dry_species),
            _RESOLUTION_LEVEL, _RESOLUTION_DISPERSION, _RESOLUTION_CURVATURE,
            _RESOLUTION, _LSF_GAMMA, _LSF_TOPHAT, _WAVE, _CONTINUUM,
            _RV_SYSTEMIC, _LN_VSINI, _LINE_STRENGTH, _LINE_WIDTH, _LINE_SHIFT)


def registry(dry_species: Tuple[str, ...]) -> Dict[str, Param]:
    """The sites of :func:`iter_sites` by name."""
    return {site.name: site for site in iter_sites(dry_species)}


#: The sites of shape (orders, coefficients) whose element (o, k) acts on order o alone.
PER_ORDER_SITES = frozenset(site.name for site in iter_sites(()) if site.per_order)


def partition_sites(
    context: ModelContext, config: ModelConfig, fit_config: FitConfig,
) -> Tuple[Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
    """Split the registry sites into (fixed constants, free-site initialisers).

    Each site's init value comes from ``Param.init(context, config)`` and the
    free/fixed decision from ``Param.is_free`` — so the policy lives in one place
    (:func:`iter_sites`) and the same partitioner serves a single exposure and a night,
    whose ``config`` gives the per-exposure sites their leading ``(N,)`` axis.
    """
    fixed, free_init = {}, {}
    for site in iter_sites(fit_config.dry_species):
        init = site.init(context, config)
        # A site without elements (no line to correct) has nothing to fit.
        target = free_init if site.is_free(fit_config) and np.size(init) else fixed
        target[site.name] = init
    return fixed, free_init
