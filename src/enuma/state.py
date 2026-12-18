"""
The model's data structures, including :class:`~enuma.state.ModelParameters` 
that the optimiser differentiates through, :class:`~enuma.state.ModelContext` 
fixed per setup but JAX-traced (grids, opacities), and :class:`~enuma.state.ModelConfig` 
for static configuration.
"""
from typing import Dict, Iterator, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

from enuma.priors import Priors

__all__ = [
    "DRY_PREFIX",
    "ModelParameters",
    "params_to_sites",
    "sites_to_params",
    "ModelContext",
    "ModelConfig",
    "exposure_inputs",
    "exposure_slice",
    "exposures",
]

DRY_PREFIX = "dry_vmr_"

class ModelParameters(NamedTuple):
    """Everything the fit optimises (JAX differentiates through these)."""
    #: (n_modes,) amplitudes of the T profile modes
    t_latent: jnp.ndarray             
    #: (n_modes,) amplitudes of the H2O profile modes       
    h2o_latent: jnp.ndarray                  
    #: per-species scalar VMR offsets in dex
    dry_vmr_scalars: Dict[str, jnp.ndarray]  
    #: wavelength solution Legendre coefficients (n_orders, n_wave_coeffs), constant
    #: term first
    wave_coeffs: jnp.ndarray
    #: each order's departure from the instrument's log-resolution model, a Legendre
    #: series across the order in its own coordinate (``ModelContext.res_x``),
    #: (n_orders, n_resolution_coeffs), constant term first; the order's ln R is
    #: :func:`~enuma.model.instrument.order_ln_resolution`
    resolution_coeffs: jnp.ndarray
    #: continuum spline coefficients (n_orders, n_cont_nodes)
    continuum_coeffs: jnp.ndarray
    #: stellar systemic velocity (km/s); only used when ``ModelConfig.stellar_enabled``.
    rv_systemic: jnp.ndarray
    #: ln of the stellar vsini (km/s); only used when ``ModelConfig.stellar_enabled``.
    ln_vsini: jnp.ndarray
    #: ln of the Lorentzian HWHM of the Voigt LSF in units of its Gaussian sigma;
    #: only used when ``ModelConfig.lsf_profile == "voigt"``.
    ln_lsf_gamma_ratio: jnp.ndarray
    #: Per-line strength corrections of the line list; (n_s,) ln(S / S_list);
    #: only used when ``ModelContext.line_tables`` is set (:mod:`enuma.model.lines`).
    line_log_strength: jnp.ndarray
    #: Per-line width corrections of the line list; (n_w,) ln(γ / γ_list)
    line_log_width: jnp.ndarray
    #: Per-line center shift corrections of the line list;
    #: (n_w,) line-centre shift (km/s) 
    line_shift_kms: jnp.ndarray
    #: ln(R₀ / 10⁵), R₀ the instrument's resolving power at the reference D_ref of
    #: ``ModelContext.res_ref``; () or (N,).
    resolution_level: jnp.ndarray
    #: ln of the full width of the top hat of the top-hat LSF in units of the sigma
    #: of its Gaussian; only used when ``ModelConfig.lsf_profile == "tophat"``.
    ln_lsf_tophat_ratio: jnp.ndarray
    #: κ, the share of ln R that follows the pixel dispersion D = ln(λ / (dλ/dpix))
    #: (``ModelContext.res_disp``)
    resolution_dispersion: jnp.ndarray
    #: b, the curvature of ln R that every order shares, the coefficient of
    #: P₂(x) = (3x² − 1) / 2 in the order's coordinate (``ModelContext.res_x``)
    resolution_curvature: jnp.ndarray


def params_to_sites(params: ModelParameters) -> Dict[str, jnp.ndarray]:
    """Flatten parameters into a ``{site_name: value}`` dict.

    The inverse of :func:`sites_to_params`; together they are the bridge
    between ``ModelParameters`` and the flat site dicts used by the optimiser
    and ``FitResult.sites``.
    """
    sites: Dict[str, jnp.ndarray] = {}
    for field, value in params._asdict().items():
        if field == "dry_vmr_scalars":
            for species, v in value.items():
                sites[f"{DRY_PREFIX}{species}"] = v
        else:
            sites[field] = value
    return sites


def sites_to_params(sites: Dict[str, jnp.ndarray]) -> ModelParameters:
    """Rebuild ``ModelParameters`` from a flat site dict (inverse of
    :func:`params_to_sites`): the ``dry_vmr_<species>`` sites make up
    ``dry_vmr_scalars``, in the order of ``sites``; every other site fills the field
    of its name.
    """
    kwargs = {field: sites[field] for field in ModelParameters._fields if field in sites}
    kwargs["dry_vmr_scalars"] = {name[len(DRY_PREFIX):]: value for name, value in sites.items()
                          if name.startswith(DRY_PREFIX)}
    return ModelParameters(**kwargs)


class ModelContext(NamedTuple):
    """Fixed-but-traced context data consumed by ``forward_model``."""
    #: Layer-centre grid (altitudes in cm)
    z_centers: jnp.ndarray
    #: Layer reference temprature (K)
    t_ref_centers: jnp.ndarray
    #: Layer reference pressure (Ba = dyn/cm², 10× Pa)
    p_ref_centers: jnp.ndarray
    #: Layer reference pressure (Ba) at the boundaries
    p_ref_boundaries: jnp.ndarray
    #: Layer reference molecular volume mixing ratio
    vmr_ref_centers: Dict[str, jnp.ndarray]

    #: Opacities: species name -> its cross sections on the (P, T) mesh and the model
    #: grid, ``(n_P, n_T, n_model)`` float32.
    opacity_grids: Dict[str, jnp.ndarray]
    #: The (P, T) mesh of every opacity grid, an
    #: :class:`~enuma.model.opacity.OpacityGridInfo`.
    opacity_mesh: tuple
    #: The cubic splines that interpolate the grids between the mesh's nodes, in log P
    #: and in T, a :class:`~enuma.model.opacity.MeshSplines`.
    opacity_splines: tuple

    #: model wavelength grid
    model_wave: jnp.ndarray
    #: observation wavelength grid (n_orders, n_pixels)
    obs_wave: jnp.ndarray      
    #: per-order [-1, 1] coordinate for the wavelength solution correction polynomial     
    obs_wave_norm: jnp.ndarray 
    #: wavelength step on obs grid 
    obs_d_wave: jnp.ndarray         
    #: (n_orders,) start index of each order on the model grid
    order_start_idx: jnp.ndarray    
    #: (n_orders, order_size) model grid − the order's centre wavelength
    model_wave_off: jnp.ndarray     
    #: (n_orders, n_pixels) obs grid − the order's centre wavelength
    obs_wave_off: jnp.ndarray       
    #: (n_orders, order_size) each order's own [-1, 1] coordinate, that of
    #: ``obs_wave_norm``, on its model chunk: the coordinate of its ln R departures
    res_x: jnp.ndarray
    #: (n_orders, order_size) D = ln(λ / (dλ/dpix)) of the order's pixels on its model
    #: chunk: the ln R, up to a constant, of an LSF of fixed width in pixels
    res_disp: jnp.ndarray
    #: (2,) the references of the log-resolution model, ln λ_ref and D_ref: the means
    #: of ln λ and D over the observed pixels (those of the first stage of a windowed
    #: fit, which every stage shares)
    res_ref: jnp.ndarray
    #: (n_pixels, n_cont_nodes) B spline design matrix for the continuum
    cont_bspline_matrix: jnp.ndarray  

    #: (n_layers, n_modes) temperatur profile deviation modes
    #: ``deviation = temp_basis @ t_latent`
    temp_basis: jnp.ndarray         
    #: (n_layers, n_modes) H2O profile deviation modes
    h2o_basis: jnp.ndarray   
    #: (n_layers, n_layers) Cholesky factor of the GP prior covariance over the layers
    temp_prior_chol: jnp.ndarray   
    #: (n_layers, n_layers) Cholesky factor of the GP prior covariance over the layers
    h2o_prior_chol: jnp.ndarray    

    #: airmass per-exposure observation (N,) or (1,).
    airmass: jnp.ndarray   
    #: barycentric RV term (km/s) 
    baryrv: jnp.ndarray               

    #: line-of-sight GDAS wind velocity (km/s): (n_layers,) or (N, n_layers); zeros
    #: unless ``ModelConfig.wind_enabled``
    wind_v_los: jnp.ndarray

    #: The grid's representative per-pixel velocity step (scalar, km/s).
    model_dv_kms: jnp.ndarray

    #: (len(model_wave),) Normalized Stellar template on the model grid; ``zeros(1)``
    #: without one
    stellar_template: jnp.ndarray

    #: Empirical instrument LSF when ``ModelConfig.lsf_profile == "custom"``, else
    #: ``zeros(1)``.
    lsf_kernel: jnp.ndarray

    #: The line list whose strength, width or shift the fit corrects
    #: (:class:`enuma.model.lines.LineTables`); ``None`` without line corrections.
    line_tables: Optional[tuple]


class ModelConfig(NamedTuple):
    """Static configuration; must be a static argument to ``jax.jit``."""
    #: The LSF profile to use in the forward model.
    lsf_profile: str
    #: LSF kernel width in model-grid pixels; must be odd.
    lsf_kernel_width: int
    #: Constant-sigma chunks the variable-sigma LSF splits each order into.
    lsf_n_chunks: int
    #: The extent of each order in the model grid (in pixels).
    order_size: int
    #: Coefficients of the wavelength-shift polynomial.
    n_wave_coeffs: int
    #: Coefficients of the log-resolution polynomial.
    n_resolution_coeffs: int

    #: The prior of every parameter (:class:`~enuma.priors.Priors`): the sites' Normal
    #: priors and starting values (:mod:`enuma.inference.sites`). The T and H2O profiles
    #: and the line corrections have theirs in the context, built from these by the
    #: setup.
    priors: Priors

    #: switch for including stellar template
    stellar_enabled: bool
    #: rotation-kernel half-width for stellar template in model pixels
    stellar_rot_half_width: int
    #: linear limb-darkening coeff for vsini braadening of stellar template
    stellar_epsilon: float
    #: switch for per-layer atmospheric wind Doppler shift (first-order).
    wind_enabled: bool
    #: ``n_exp`` for a time-series, 0 for a single exposure
    n_exp: int
    #: sites with one value per exposure
    per_exposure: frozenset

    def lead(self, name: str) -> Tuple[int, ...]:
        """The leading axis of site ``name``: ``(n_exp,)`` when it has one value per
        exposure, else ``()``."""
        return (self.n_exp,) if (self.n_exp and name in self.per_exposure) else ()


# The fields of a night that differ between exposures: the parameters it may fit per
# exposure (rv_systemic / ln_vsini are always shared), and the context's per-exposure
# geometry (wind_v_los only with winds).
_EXPOSURE_PARAMS = ("t_latent", "h2o_latent", "continuum_coeffs", "wave_coeffs",
                    "resolution_coeffs", "resolution_level", "dry_vmr_scalars")
_EXPOSURE_CTX = ("airmass", "baryrv", "wind_v_los")


def exposure_inputs(params: ModelParameters, ctx: ModelContext,
                    config: ModelConfig) -> dict:
    """The per-exposure fields of a night by name, each with a leading ``(N,)`` axis,
    for :func:`jax.lax.map` / :func:`jax.lax.scan` over exposures."""
    def stack(value, site_name):
        """Pass a per-exposure leaf through; broadcast a shared leaf to ``(N, …)``."""
        v = jnp.asarray(value)
        return v if site_name in config.per_exposure else jnp.broadcast_to(v, (config.n_exp,) + v.shape)

    mapped = {name: stack(getattr(params, name), name) for name in _EXPOSURE_PARAMS[:-1]}
    mapped["dry_vmr_scalars"] = {s: stack(v, f"{DRY_PREFIX}{s}") for s, v in params.dry_vmr_scalars.items()}
    mapped.update(airmass=ctx.airmass, baryrv=ctx.baryrv)
    if config.wind_enabled:
        mapped["wind_v_los"] = ctx.wind_v_los                  # (N, n_layers)
    return mapped


def exposure_slice(params: ModelParameters, ctx: ModelContext,
                   ex: dict) -> Tuple[ModelParameters, ModelContext]:
    """Single-exposure ``(params, ctx)`` from one slice of :func:`exposure_inputs`
    (other keys of ``ex`` are ignored)."""
    return (params._replace(**{name: ex[name] for name in _EXPOSURE_PARAMS}),
            ctx._replace(**{name: ex[name] for name in _EXPOSURE_CTX if name in ex}))


def exposures(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
              indices: Optional[Sequence[int]] = None
              ) -> Iterator[Tuple[ModelParameters, ModelContext]]:
    """Single-exposure ``(params, ctx)`` of every exposure of a night, or of those at
    ``indices``, one after the other: for loops on the host."""
    mapped = exposure_inputs(params, ctx, config)
    for i in range(config.n_exp) if indices is None else indices:
        yield exposure_slice(params, ctx, jax.tree_util.tree_map(lambda a: a[i], mapped))
