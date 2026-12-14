"""
The model's data structures, including :class:`~enuma.state.ModelParameters` 
that the optimiser differentiates through, :class:`~enuma.state.ModelContext` 
fixed per setup but JAX-traced (grids, opacities), and :class:`~enuma.state.ModelConfig` 
for static configuration.
"""
from typing import Dict, NamedTuple, Optional, Tuple

import jax.numpy as jnp
import numpy as np

from enuma.priors import Priors

__all__ = [
    "DRY_PREFIX",
    "ModelParameters",
    "params_to_sites",
    "sites_to_params",
    "ModelContext",
    "ModelConfig",
]

DRY_PREFIX = "dry_vmr_"

class ModelParameters(NamedTuple):
    """Everything the fit optimises (JAX differentiates through these).

    :func:`~enuma.io.results.save_model_params` saves them by name; fits saved before
    were pickled by position, which :func:`~enuma.io.results.load_model_params` reads by
    the fields they had."""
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
    #: :func:`~enuma.model.forward.order_ln_resolution`
    resolution_coeffs: jnp.ndarray
    #: continuum spline coefficients (n_orders, n_cont_nodes)
    continuum_coeffs: jnp.ndarray
    #: stellar systemic velocity (km/s); only used when ``ModelConfig.stellar_enabled``.
    rv_systemic: jnp.ndarray = np.array(0.0) 
    #: ln of the stellar vsini (km/s); only used when ``ModelConfig.stellar_enabled``.
    ln_vsini: jnp.ndarray = np.array(0.0)
    #: ln of the Lorentzian HWHM of the Voigt LSF in units of its Gaussian sigma;
    #: only used when ``ModelConfig.lsf_profile == "voigt"``.
    ln_lsf_gamma_ratio: jnp.ndarray = np.array(np.log(0.1))
    #: Per-line strength corrections of the line list; (n_s,) ln(S / S_list);
    #: only used when ``ModelContext.line_tables`` is set (:mod:`enuma.model.lines`).
    line_log_strength: jnp.ndarray = np.zeros(0) 
    #: Per-line width corrections of the line list; (n_w,) ln(γ / γ_list)
    line_log_width: jnp.ndarray = np.zeros(0)   
    #: Per-line center shift corrections of the line list;
    #: (n_w,) line-centre shift (km/s) 
    line_shift_kms: jnp.ndarray = np.zeros(0)      
    #: ln(R₀ / 10⁵), R₀ the instrument's resolving power at the reference D_ref of
    #: ``ModelContext.res_ref``; () or (N,). Zero, with ``resolution_dispersion`` and
    #: ``resolution_curvature`` zero, leaves each order's ln R to ``resolution_coeffs``
    #: alone, as :func:`~enuma.io.results.load_model_params` converts fits saved before
    #: the instrument's model.
    resolution_level: jnp.ndarray = np.array(0.0)
    #: ln of the full width of the top hat of the top-hat LSF in units of the sigma
    #: of its Gaussian; only used when ``ModelConfig.lsf_profile == "tophat"``.
    ln_lsf_tophat_ratio: jnp.ndarray = np.array(np.log(2.0))
    #: κ, the share of ln R that follows the pixel dispersion D = ln(λ / (dλ/dpix))
    #: (``ModelContext.res_disp``)
    resolution_dispersion: jnp.ndarray = np.array(0.0)
    #: b, the curvature of ln R that every order shares, the coefficient of
    #: P₂(x) = (3x² − 1) / 2 in the order's coordinate (``ModelContext.res_x``)
    resolution_curvature: jnp.ndarray = np.array(0.0)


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
