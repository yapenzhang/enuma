from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from enuma.config import FitConfig
from enuma.model.forward import resolution_loc
from enuma.state import (
    DRY_PREFIX,
    ModelConfig,
    ModelContext,
    ModelParameters,
    sites_to_params,
)

__all__ = [
    "Param",
    "PER_ORDER_SITES",
    "LINE_SITES",
    "resolve_fit_species",
    "dry_species_of",
    "iter_sites",
    "registry",
    "default_params",
    "partition_sites",
    "draw_sites",
]


@dataclass(frozen=True)
class Param:
    name: str
    # ``init``/``prior`` are lazy in ``(context, config)``: ``config.lead(name)``
    # prepends the per-exposure ``(N,)`` axis for the sites that carry one.
    init: Callable[[ModelContext, ModelConfig], jnp.ndarray]      # default guess
    prior: Callable[[ModelContext, ModelConfig], dist.Distribution]
    is_free: Callable[[FitConfig], bool]                         # FitConfig toggle
    # Shape (orders, coefficients), the element (o, k) acting on order o alone.
    per_order: bool = False

    def normal(self, context: ModelContext,
               config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and σ of the (possibly expanded) normal prior, read off its parameters
        in NumPy: the distribution's ``variance`` would compile JAX ops for every shape."""
        prior = self.prior(context, config)
        base = getattr(prior, "base_dist", prior)
        return np.asarray(base.loc), np.asarray(base.scale)


def _filled(value, shape) -> jnp.ndarray:
    """An array of ``shape`` filled with ``value`` (broadcast), built by NumPy and moved
    to the device: ``jnp.zeros`` and the like compile an op for every new shape."""
    return jnp.asarray(np.broadcast_to(value, shape))


def resolve_fit_species(fit_config: FitConfig) -> Tuple[str, ...]:
    """Species whose columns are free (``fit_species`` or, if None, all of ``species``)."""
    if fit_config.fit_species is None:
        return tuple(fit_config.species)
    return tuple(fit_config.fit_species)




_T_LATENT = Param(
    "t_latent",
    init=lambda c, cfg: _filled(0.0, cfg.lead("t_latent") + (c.temp_basis.shape[1],)),
    prior=lambda c, cfg: dist.Normal(0.0, c.temp_latent_sd).expand(
        list(cfg.lead("t_latent") + (c.temp_basis.shape[1],))),
    is_free=lambda f: f.fit_temperature,
)
_H2O_LATENT = Param(
    "h2o_latent",
    init=lambda c, cfg: _filled(0.0, cfg.lead("h2o_latent") + (c.h2o_basis.shape[1],)),
    prior=lambda c, cfg: dist.Normal(0.0, c.h2o_latent_sd).expand(
        list(cfg.lead("h2o_latent") + (c.h2o_basis.shape[1],))),
    is_free=lambda f: "h2o" in resolve_fit_species(f),
)
_RESOLUTION = Param(
    "resolution_coeffs",
    init=lambda c, cfg: _filled(
        resolution_loc(cfg),
        cfg.lead("resolution_coeffs") + (c.obs_wave.shape[0], cfg.n_resolution_coeffs)),
    prior=lambda c, cfg: dist.Normal(
        resolution_loc(cfg), np.asarray(cfg.resolution_prior)).expand(
        list(cfg.lead("resolution_coeffs") + (c.obs_wave.shape[0], cfg.n_resolution_coeffs))),
    is_free=lambda f: f.fit_resolution,
    per_order=True,
)
# Lorentzian HWHM of the Voigt LSF over its Gaussian sigma: one instrument-wide
# value, fitted with the resolution. The site is unconstrained and the model uses
# its absolute value (``forward.lsf_gamma_ratio``): a positive-support prior would
# make the fit optimise its log, which is far from linear between the small seed
# and the 0.1-0.5 the CRIRES+ data prefer.
_LSF_GAMMA_PRIOR_SIGMA = 0.5
_LSF_GAMMA = Param(
    "lsf_gamma_ratio",
    init=lambda c, cfg: jnp.asarray(cfg.lsf_voigt_gamma_ratio),
    prior=lambda c, cfg: dist.Normal(cfg.lsf_voigt_gamma_ratio, _LSF_GAMMA_PRIOR_SIGMA),
    is_free=lambda f: f.lsf_profile == "voigt" and f.fit_resolution,
)
_WAVE = Param(
    "wave_coeffs",
    init=lambda c, cfg: _filled(0.0, cfg.lead("wave_coeffs") + (c.obs_wave.shape[0], cfg.n_wave_coeffs)),
    prior=lambda c, cfg: dist.Normal(0.0, np.asarray(cfg.wave_prior_pix)).expand(
        list(cfg.lead("wave_coeffs") + (c.obs_wave.shape[0], cfg.n_wave_coeffs))),
    is_free=lambda f: f.fit_wave_solution,
    per_order=True,
)
_CONTINUUM = Param(
    "continuum_coeffs",
    init=lambda c, cfg: _filled(
        1.0, cfg.lead("continuum_coeffs") + (c.obs_wave.shape[0], c.cont_bspline_matrix.shape[1])),
    prior=lambda c, cfg: dist.Normal(1.0, 0.1).expand(
        list(cfg.lead("continuum_coeffs") + (c.obs_wave.shape[0], c.cont_bspline_matrix.shape[1]))),
    is_free=lambda f: f.fit_continuum,
    per_order=True,
)

# Stellar Doppler shift + rotation. Free only when the stellar template is on
# (``stellar_enabled``); the init/prior mean come from the config (the systemic-RV
# seed and the vsini seed). They are pinned constants the forward model ignores
# when stellar is off. The free site is the *systemic* velocity; the barycentric
# term rides on ``context.baryrv`` and the forward model forms the net shift
# ``rv_systemic + baryrv`` (see :func:`enuma.model.forward.forward_model`), so a single
# exposure and a night share one systemic site.
_RV_PRIOR_SIGMA_KMS = 10.0       # rv prior width about the seed
_VSINI_PRIOR_SIGMA_KMS = 10.0    # vsini prior width about the seed
_RV_SYSTEMIC = Param(
    "rv_systemic",
    init=lambda c, cfg: jnp.asarray(cfg.stellar_rv_init),
    prior=lambda c, cfg: dist.Normal(cfg.stellar_rv_init, _RV_PRIOR_SIGMA_KMS),
    is_free=lambda f: f.stellar_enabled and f.fit_rv,
)
_VSINI = Param(
    "vsini",
    init=lambda c, cfg: jnp.asarray(cfg.stellar_vsini_init),
    prior=lambda c, cfg: dist.TruncatedNormal(
        cfg.stellar_vsini_init, _VSINI_PRIOR_SIGMA_KMS, low=0.0),
    is_free=lambda f: f.stellar_enabled and f.fit_vsini,
)


# Per-line corrections of the line list (:mod:`enuma.model.lines`): one element per
# corrected line of ``context.line_tables``, with the line's own prior σ, shared by
# every exposure of a night. Without line tables the sites are empty.
def _line_site(name: str, sigma: str, is_free) -> Param:
    def scale(c):
        return np.zeros(0) if c.line_tables is None else getattr(c.line_tables, sigma)

    return Param(
        name,
        init=lambda c, cfg: _filled(0.0, np.shape(scale(c))),
        prior=lambda c, cfg: dist.Normal(0.0, scale(c)),
        is_free=is_free,
    )


_LINE_STRENGTH = _line_site("line_log_strength", "prior_strength", lambda f: f.fit_line_strengths)
_LINE_WIDTH = _line_site("line_log_width", "prior_width", lambda f: f.fit_line_widths)
_LINE_SHIFT = _line_site("line_shift_kms", "prior_shift", lambda f: f.fit_line_shifts)
#: The sites of the line corrections, whose weighting functions are local to a line.
LINE_SITES = (_LINE_STRENGTH.name, _LINE_WIDTH.name, _LINE_SHIFT.name)


def _dry_site(species: str) -> Param:
    """A dry-species scalar log10 column-offset site (``(1,)``, or ``(N, 1)`` when
    fit per exposure)."""
    name = f"{DRY_PREFIX}{species}"
    return Param(
        name,
        init=lambda c, cfg: _filled(0.0, cfg.lead(name) + (1,)),
        prior=lambda c, cfg: dist.Normal(0.0, 0.05).expand(list(cfg.lead(name) + (1,))),
        is_free=lambda f, s=species: s in resolve_fit_species(f),
    )


def dry_species_of(context: ModelContext,
                   fit_vmr_species: Optional[Tuple[str, ...]]) -> Tuple[str, ...]:
    """Dry species (H2O excluded) to give free columns to."""
    species = fit_vmr_species if fit_vmr_species is not None else tuple(context.vmr_ref_centers)
    return tuple(s for s in species if s != "h2o")


def iter_sites(dry_species: Tuple[str, ...]) -> Tuple[Param, ...]:
    """The full ordered site spec, with the dry-column family spliced in."""
    return (_T_LATENT, _H2O_LATENT, *(_dry_site(s) for s in dry_species),
            _RESOLUTION, _LSF_GAMMA, _WAVE, _CONTINUUM, _RV_SYSTEMIC, _VSINI,
            _LINE_STRENGTH, _LINE_WIDTH, _LINE_SHIFT)


def registry(dry_species: Tuple[str, ...]) -> Dict[str, Param]:
    """The sites of :func:`iter_sites` by name."""
    return {site.name: site for site in iter_sites(dry_species)}


#: The sites of shape (orders, coefficients) whose element (o, k) acts on order o alone.
PER_ORDER_SITES = frozenset(site.name for site in iter_sites(()) if site.per_order)


def default_params(context: ModelContext, config: ModelConfig,
                   dry_species: Tuple[str, ...]) -> ModelParameters:
    """The initial-guess parameters (each site at its default init value), shaped for
    ``config``: one exposure, or a night with ``config.per_exposure`` per exposure."""
    sites = {s.name: s.init(context, config) for s in iter_sites(dry_species)}
    return sites_to_params(sites)


def partition_sites(
    context: ModelContext, config: ModelConfig, fit_config: FitConfig,
    dry_species: Tuple[str, ...],
) -> Tuple[Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
    """Split the registry sites into (fixed constants, free-site initialisers).

    Each site's init value comes from ``Param.init(context, config)`` and the
    free/fixed decision from ``Param.is_free`` — so the policy lives in one place
    (:func:`iter_sites`) and the same partitioner serves a single exposure and a night,
    whose ``config`` gives the per-exposure sites their leading ``(N,)`` axis.
    """
    fixed, free_init = {}, {}
    for site in iter_sites(dry_species):
        init = site.init(context, config)
        # A site without elements (no line to correct) has nothing to fit.
        target = free_init if site.is_free(fit_config) and np.size(init) else fixed
        target[site.name] = init
    return fixed, free_init


def draw_sites(context: ModelContext, config: ModelConfig, dry_species: Tuple[str, ...],
               fixed_values: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Sample (or pin) every registry site.

    A site in ``fixed_values`` is pinned to its constant (so FitConfig toggles map
    to constants the fit never sees); otherwise it is sampled from its prior. The
    ``config`` decides per-site shape, so the single-exposure and time-series
    models share this one drawing loop. Returns ``{site_name: value}``.
    """
    return {s.name: (fixed_values[s.name] if s.name in fixed_values
                     else numpyro.sample(s.name, s.prior(context, config)))
            for s in iter_sites(dry_species)}
