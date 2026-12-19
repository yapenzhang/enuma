"""The forward model: the layers of the atmosphere, their optical depth on the model grid,
the transmission at the airmass and the modelled flux on the detector pixels (the
instrument's part is in :mod:`enuma.model.instrument`)."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from enuma.backend import MATMUL_PRECISION
from enuma.constants import MMW_DRY_AIR, MMW_H2O
from enuma.model.atmosphere import dry_air_column, zenith_iwv_mm
from enuma.model.instrument import observe
from enuma.model.lines import line_optical_depth
from enuma.model.opacity import mesh_weights
from enuma.model.stellar import apply_stellar
from enuma.state import ModelConfig, ModelContext, ModelParameters, exposure_inputs, exposure_slice

__all__ = [
    "profile_deviations",
    "layer_properties",
    "integrated_water_vapour",
    "forward_model",
    "telluric_only",
    "continuum_flux",
    "model_flux",
    "telluric_flux",
]

# Nanometres per centimetre: a wavelength λ (nm) has the wavenumber 1e7 / λ (cm⁻¹).
_NM_PER_CM = 1e7


def profile_deviations(params: ModelParameters, ctx: ModelContext
                       ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The profiles that the latents give the layers, ``(n_layers,)`` each: the relative
    deviation of the temperature from the reference, the temperature (K) and the deviation
    of H2O (dex), each deviation a basis of profile modes times its latents."""
    t_dev = jnp.matmul(ctx.temp_basis, params.t_latent, precision=MATMUL_PRECISION)
    h2o_dex = jnp.matmul(ctx.h2o_basis, params.h2o_latent, precision=MATMUL_PRECISION)
    return t_dev, ctx.t_ref_centers * (1.0 + t_dev), h2o_dex


def layer_properties(params: ModelParameters, ctx: ModelContext
                     ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    """The pressure (Ba), temperature (K) and air column (molecules/cm²) of the layers,
    ``(n_layers,)`` each, and the VMR of every species in them.

    The pressures are the reference atmosphere's (no hydrostatic re-integration); the air
    column takes the mean molecular weight of moist air with the model's H2O."""
    _, t_centers, h2o_dex = profile_deviations(params, ctx)

    gas_mixing = {}
    for species, vmr in ctx.vmr_ref_centers.items():
        dex = (h2o_dex if species == "h2o"
               else params.dry_vmr_scalars.get(species, jnp.array([0.0])))
        gas_mixing[species] = vmr * (10.0 ** dex)

    vmr_h2o = gas_mixing.get("h2o", jnp.zeros_like(t_centers))
    m_ratio = 1.0 - vmr_h2o * (1.0 - MMW_H2O / MMW_DRY_AIR)
    total_air_column = dry_air_column(ctx.p_ref_boundaries) / m_ratio
    return ctx.p_ref_centers, t_centers, total_air_column, gas_mixing


def integrated_water_vapour(params: ModelParameters, ctx: ModelContext) -> float:
    """The zenith integrated water vapour (mm) of the model's H2O profile, of a single
    exposure, on the scale of :attr:`ObsMetaData.iwv_mm
    <enuma.observation.ObsMetaData.iwv_mm>`, to which the setup scales the reference
    profile. NumPy, on the host."""
    if "h2o" not in ctx.vmr_ref_centers:
        raise ValueError("The model has no H2O; add 'h2o' to FitConfig.species.")
    _, _, _, gas_mixing = layer_properties(params, ctx)
    return zenith_iwv_mm(np.asarray(gas_mixing["h2o"]), np.asarray(ctx.p_ref_boundaries))


def _optical_depth(params: ModelParameters, ctx: ModelContext,
                   config: ModelConfig) -> jnp.ndarray:
    """The zenith optical depth on the model grid, ``(n_model,)``.

    Each species' cross sections are interpolated to the layers by cubic splines in log P
    and T (:func:`~enuma.model.opacity.mesh_weights`) and weighted by its column. With
    ``config.wind_enabled`` the line-of-sight wind of each layer Doppler-shifts its
    opacity, to first order: ``τ ≈ A − (1/Δv) dB/ds``, with ``A`` the optical depth at
    rest, ``B`` the optical depth weighted by the wind (km/s) and ``s`` the sample of the
    velocity-uniform grid, of step ``Δv``. With ``ctx.line_tables`` the changes of
    strength, width and shift of the corrected lines are added
    (:func:`~enuma.model.lines.line_optical_depth`).
    """
    p_centers, t_centers, n_col_air, gas_mixing = layer_properties(params, ctx)
    position, (w_p, w_t) = mesh_weights(ctx, p_centers, t_centers)
    grid0 = ctx.opacity_grids[next(iter(ctx.opacity_grids))]
    n_pt = grid0.shape[0] * grid0.shape[1]

    def on_nodes(column):
        """A column per layer spread over the (P, T) nodes by the layers' weights,
        ``(n_pt,)`` in the nodes' order of the grids, ``iP·n_T + iT``."""
        return jnp.einsum("l,lp,lt->pt", column, w_p, w_t).reshape(n_pt)

    # The contraction runs in the grids' float32: each weighted column is rounded to
    # float32 and the optical depth summed over the species in float32, then cast once,
    # at ~1e-7 of the continuum. Reading the grids, most of the forward model's work,
    # then moves half the bytes of float64.
    tau32 = jnp.zeros(ctx.model_wave.shape, grid0.dtype)
    if config.wind_enabled:
        tau32_wind = jnp.zeros(ctx.model_wave.shape, grid0.dtype)  # weighted by the wind (B)
    columns, weighted_cols = {}, {}          # of every species, for the line corrections
    for species, grid_values in ctx.opacity_grids.items():
        col_density = gas_mixing[species] * n_col_air                       # (n_layers,)
        grid_flat = grid_values.reshape(n_pt, -1)
        weighted_col = on_nodes(col_density)
        tau32 += jnp.matmul(weighted_col.astype(grid_flat.dtype), grid_flat,
                            precision=MATMUL_PRECISION)
        columns[species] = col_density
        weighted_cols[species] = weighted_col
        if config.wind_enabled:
            weighted_col_wind = on_nodes(col_density * ctx.wind_v_los)
            tau32_wind += jnp.matmul(weighted_col_wind.astype(grid_flat.dtype), grid_flat,
                                     precision=MATMUL_PRECISION)
    tau = tau32.astype(ctx.model_wave.dtype)

    if config.wind_enabled:
        tau = tau - jnp.gradient(tau32_wind.astype(tau.dtype)) / ctx.model_dv_kms

    if ctx.line_tables is not None:
        # The line tables number the species by sorted name: the order of the grids here
        # is not fixed, since jit hands a dict back with its keys sorted.
        order = sorted(ctx.opacity_grids)
        tau = tau + line_optical_depth(
            ctx.line_tables, _NM_PER_CM / ctx.model_wave, params.line_log_strength,
            params.line_log_width, params.line_shift_kms,
            jnp.stack([weighted_cols[s] for s in order]),
            jnp.stack([columns[s] for s in order]), p_centers, t_centers, position)
    return tau


def _transmission(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """The transmission at the airmass, times the stellar spectrum when enabled, as the
    instrument records it, ``(n_orders, n_pixels)``: the model without the continuum."""
    tau = _optical_depth(params, ctx, config)
    transmission = jnp.exp(-tau * ctx.airmass)
    if config.stellar_enabled:
        transmission = transmission * apply_stellar(
            ctx.stellar_template, ctx.model_dv_kms, params.rv_systemic + ctx.baryrv,
            jnp.exp(params.ln_vsini), half_width=config.stellar_rot_half_width,
            epsilon=config.stellar_epsilon)
    return observe(params, ctx, config, transmission)


@partial(jax.jit, static_argnums=(2,))
def forward_model(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """The modelled flux of a single exposure, ``(n_orders, n_pixels)``: the transmission,
    times the stellar spectrum when enabled, times the continuum."""
    continuum = continuum_flux(params, ctx)
    return _transmission(params, ctx, config) * continuum


@partial(jax.jit, static_argnums=(2,))
def telluric_only(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """The telluric transmission of a single exposure, ``(n_orders, n_pixels)``: the model
    without the continuum and the star."""
    return _transmission(params, ctx, config._replace(stellar_enabled=False))


def continuum_flux(params: ModelParameters, ctx: ModelContext) -> jnp.ndarray:
    """The continuum of a single exposure, ``(n_orders, n_pixels)``: the B-spline basis
    times each order's weights."""
    return jax.vmap(lambda w: jnp.matmul(ctx.cont_bspline_matrix, w,
                                         precision=MATMUL_PRECISION))(params.continuum_coeffs)


def _over_exposures(fn, params: ModelParameters, ctx: ModelContext,
                    config: ModelConfig) -> jnp.ndarray:
    """``fn(params, ctx, config)`` of a single exposure, or of every exposure of a night
    stacked, ``(N, n_orders, n_pixels)``: mapped with :func:`jax.lax.map`, so that the
    memory stays one exposure's."""
    if not config.n_exp:
        return fn(params, ctx, config)

    def one(ex):
        return fn(*exposure_slice(params, ctx, ex), config)

    return jax.lax.map(one, exposure_inputs(params, ctx, config))


def model_flux(params: ModelParameters, ctx: ModelContext, config: ModelConfig) -> jnp.ndarray:
    """The modelled flux (:func:`forward_model`) of a single exposure, or of every exposure
    of a night, ``(N, n_orders, n_pixels)``."""
    return _over_exposures(forward_model, params, ctx, config)


def telluric_flux(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """The telluric transmission (:func:`telluric_only`) of a single exposure, or of every
    exposure of a night, ``(N, n_orders, n_pixels)``."""
    return _over_exposures(telluric_only, params, ctx, config)
