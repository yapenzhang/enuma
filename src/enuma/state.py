"""
The model's data structures, including :class:`~enuma.state.ModelParameters` 
that the optimiser differentiates through, :class:`~enuma.state.ModelContext` 
fixed per setup but JAX-traced (grids, opacities), and :class:`~enuma.state.ModelConfig` 
for static configuration.
"""
from typing import Dict, NamedTuple, Optional, Tuple

import jax.numpy as jnp
import numpy as np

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
    """Everything the fit optimises (JAX differentiates through these)."""
    #: (n_modes,) amplitudes of the T profile modes
    t_latent: jnp.ndarray             
    #: (n_modes,) amplitudes of the H2O profile modes       
    h2o_latent: jnp.ndarray                  
    #: per-species scalar VMR offsets in dex
    dry_vmr_scalars: Dict[str, jnp.ndarray]  
    #: wavelength solution polynomial coefficients (n_orders, n_wave_coeffs)
    wave_coeffs: jnp.ndarray
    #: spectral resolution polynomial coefficients (n_orders, n_resolution_coeffs)                 
    resolution_coeffs: jnp.ndarray        
    #: continuum spline coefficients (n_orders, n_cont_nodes)   
    continuum_coeffs: jnp.ndarray            
    #: stellar systemic velocity (km/s); only used when ``ModelConfig.stellar_enabled``.
    rv_systemic: jnp.ndarray = np.array(0.0) 
    #: stellar vsini (km/s); only used when ``ModelConfig.stellar_enabled``.
    vsini: jnp.ndarray = np.array(1.0)        
    #: the Lorentzian HWHM of the LSF in units of its Gaussian sigma; 
    #: only used when ``ModelConfig.lsf_profile == "voigt"``.
    lsf_gamma_ratio: jnp.ndarray = np.array(0.01)
    #: Per-line strength corrections of the line list; (n_s,) ln(S / S_list);
    #: only used when ``ModelConfig.line_corrections`` (:mod:`enuma.model.lines`).
    line_log_strength: jnp.ndarray = np.zeros(0) 
    #: Per-line width corrections of the line list; (n_w,) ln(γ / γ_list)
    line_log_width: jnp.ndarray = np.zeros(0)   
    #: Per-line center shift corrections of the line list;
    #: (n_w,) line-centre shift (km/s) 
    line_shift_kms: jnp.ndarray = np.zeros(0)      


def params_to_sites(params: ModelParameters) -> Dict[str, jnp.ndarray]:
    """Flatten parameters into a ``{numpyro_site_name: value}`` dict.

    The inverse of :func:`sites_to_params`; together they are the bridge
    between ``ModelParameters`` and the flat site dicts used by NumPyro, the
    optimiser and ``FitResult.sites``.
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
    #: Layer grid (altitudes in cm)
    z_boundaries: jnp.ndarray
    #: Layer-centre grid (altitudes in cm)
    z_centers: jnp.ndarray
    #: Layer reference temprature (K)
    t_ref_centers: jnp.ndarray
    #: Layer reference pressure (Pa)
    p_ref_centers: jnp.ndarray
    #: Layer reference pressure (Pa) at the boundaries
    p_ref_boundaries: jnp.ndarray
    #: Layer reference molecular volume mixing ratio
    vmr_ref_centers: Dict[str, jnp.ndarray]

    #: Opacities: species name -> (grid_values, OpacityGridInfo).
    opacity_grids: Dict[str, Tuple[jnp.ndarray, tuple]]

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
    #: (n_orders,) median pixel spacing on model grid for LSF
    order_d_wave: jnp.ndarray       
    #: (n_orders,) per-order centre wavelength
    order_ref_wave: jnp.ndarray
    #: (n_orders, order_size) model grid − ref
    model_wave_off: jnp.ndarray     
    #: (n_orders, n_pixels) obs grid − ref
    obs_wave_off: jnp.ndarray       
    #: (n_pixels, n_cont_nodes) B spline design matrix for the continuum
    cont_bspline_matrix: jnp.ndarray  

    #: (n_layers, n_modes) temperatur profile deviation modes
    #: ``deviation = temp_basis @ t_latent`
    temp_basis: jnp.ndarray         
    #: (n_layers, n_modes) H2O profile deviation modes
    h2o_basis: jnp.ndarray   
    #: (n_modes,) prior σ of each T latent
    temp_latent_sd: jnp.ndarray     
    #: (n_modes,) prior σ of each H2O latent
    h2o_latent_sd: jnp.ndarray   
    #: (n_layers, n_layers) Cholesky factor of the GP prior covariance over the layers
    temp_prior_chol: jnp.ndarray   
    #: (n_layers, n_layers) Cholesky factor of the GP prior covariance over the layers
    h2o_prior_chol: jnp.ndarray    

    #: airmass per-exposure observation (N,) or (1,).
    airmass: jnp.ndarray   
    #: barycentric RV term (km/s) 
    baryrv: jnp.ndarray               

    #: GDAS atmospheric winds: eastward u (n_layers,) m/s 
    wind_u_centers: jnp.ndarray = np.zeros(1)   
    #: GDAS atmospheric winds: northward v (n_layers,) m/s 
    wind_v_centers: jnp.ndarray = np.zeros(1)    
    #: derived line of sight wind velocity: (n_layers,) or (N, n_layers) km/s 
    wind_v_los: jnp.ndarray = np.zeros(1)       

    #: The grid's representative per-pixel velocity step (scalar, km/s).
    model_dv_kms: jnp.ndarray = np.array(0.0)

    #: (len(model_wave),) Normalized Stellar template on the model grid
    stellar_template: jnp.ndarray = np.zeros(1)    

    #: Empirical instrument LSF when ``ModelConfig.lsf_profile == "custom"``.
    lsf_kernel: jnp.ndarray = np.zeros(1)

    #: The line list whose strength, width or shift the fit corrects
    #: (:class:`enuma.model.lines.LineTables`).
    line_tables: Optional[tuple] = None


class ModelConfig(NamedTuple):
    """Static configuration; must be a static argument to ``jax.jit``."""
    #: The LSF profile to use in the forward model.
    lsf_profile: str = "gaussian"
    #: The ratio of the Lorentzian HWHM to the Gaussian sigma in the Voigt LSF.
    lsf_voigt_gamma_ratio: float = 0.01  
    #: LSF kernel width in model-grid pixels; must be odd.
    lsf_kernel_width: int = 101
    #: Constant-sigma chunks the variable-sigma LSF splits each order into.
    lsf_n_chunks: int = 20
    #: The extent of each order in the model grid (in pixels).
    order_size: int = 20000  
    #: Wavelength solution polynomial coefficient counts
    n_wave_coeffs: int = 3
    #: Wavelength-dependent resolution polynomial coefficient counts
    n_resolution_coeffs: int = 2
    #: initial guess of the spectral resolution in units of 1e5,
    resolution_init: float = 1.0

    #: Prior widths of the wavelength polynomial shifts in pixels 
    #: (highest degree first, as ``wave_coeffs``)
    wave_prior_pix: Tuple[float, ...] = (0.3, 0.3, 0.5)
    #: Prior widths of the log-resolution polynomial coefficients 
    #: (highest degree first, as ``resolution_coeffs``) 
    resolution_prior: Tuple[float, ...] = (0.025, 0.05)

    #: switch for including stellar template
    stellar_enabled: bool = False
    #: rotation-kernel half-width for stellar template in model pixels
    stellar_rot_half_width: int = 151  
    #: linear limb-darkening coeff for vsini braadening of stellar template
    stellar_epsilon: float = 0.6       
    #: stellar systemic velocity: prior mean + fit seed (km/s)
    stellar_rv_init: float = 0.0      
    #: vsini prior mean + fit seed (km/s)
    stellar_vsini_init: float = 1.0   
    #: switch for per-layer atmospheric wind Doppler shift (first-order).
    wind_enabled: bool = False
    #: switch for per-line corrections of the line list
    line_corrections: bool = False
    #: ``n_exp`` for a time-series, 0 for a single exposure
    n_exp: int = 0
    #: sites with one value per exposure
    per_exposure: frozenset = frozenset()

    def lead(self, name: str) -> Tuple[int, ...]:
        """The leading axis of site ``name``: ``(n_exp,)`` when it has one value per
        exposure, else ``()``."""
        return (self.n_exp,) if (self.n_exp and name in self.per_exposure) else ()
