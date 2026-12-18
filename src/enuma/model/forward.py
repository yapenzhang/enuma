import logging
from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.backend import MATMUL_PRECISION
from enuma.constants import MMW_DRY_AIR, MMW_H2O
from enuma.model.atmosphere import dry_air_column, zenith_iwv_mm
from enuma.model.instrument import _process_order, order_ln_resolution
from enuma.model.lines import line_optical_depth
from enuma.model.opacity import mesh_weights
from enuma.model.stellar import apply_stellar
from enuma.state import ModelConfig, ModelContext, ModelParameters, exposure_inputs, exposure_slice

__all__ = [
    "expand_tp_profiles",
    "profile_deviations",
    "net_stellar_rv",
    "get_layer_properties",
    "integrated_water_vapour",
    "forward_model",
    "telluric_only",
    "continuum_flux",
    "forward_model_batched",
    "model_flux",
    "telluric_flux",
]

logger = logging.getLogger("enuma.model.forward")


def profile_deviations(ctx: ModelContext, params: ModelParameters
                       ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """The layer deviations of the profile-mode latents, each basis times its latents:
    the relative temperature deviation and the H2O deviation (dex)."""
    return (jnp.matmul(ctx.temp_basis, params.t_latent, precision=MATMUL_PRECISION),
            jnp.matmul(ctx.h2o_basis, params.h2o_latent, precision=MATMUL_PRECISION))


def expand_tp_profiles(ctx: ModelContext, params: ModelParameters
                       ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Expand the profile-mode latents into per-layer corrections
    (:func:`profile_deviations`): the relative T deviation, the temperature (K), and the
    H2O deviation (dex).
    """
    t_dev, h2o_dex = profile_deviations(ctx, params)
    return t_dev, ctx.t_ref_centers * (1.0 + t_dev), h2o_dex


def net_stellar_rv(ctx: ModelContext, params: ModelParameters) -> jnp.ndarray:
    return params.rv_systemic + ctx.baryrv


def get_layer_properties(ctx: ModelContext, params: ModelParameters
                         ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Per-layer (pressure, temperature, air column, gas mixing ratios).

    The height-pressure relation is fixed to the reference standard atmosphere
    (no per-call hydrostatic re-integration); the moist mean molecular weight
    uses the perturbed H2O VMR so the air column reflects the water burden.
    """
    _, t_centers, h2o_dex_layers = expand_tp_profiles(ctx, params)

    gas_mixing = {}
    for s, vmr in ctx.vmr_ref_centers.items():
        dex = h2o_dex_layers if s == "h2o" else params.dry_vmr_scalars.get(s, jnp.array([0.0]))
        gas_mixing[s] = vmr * (10.0 ** dex)

    vmr_h2o = gas_mixing.get("h2o", jnp.zeros_like(t_centers))
    m_ratio = 1.0 - vmr_h2o * (1.0 - MMW_H2O / MMW_DRY_AIR)
    total_air_column = dry_air_column(ctx.p_ref_boundaries) / m_ratio

    return ctx.p_ref_centers, t_centers, total_air_column, gas_mixing


def integrated_water_vapour(ctx: ModelContext, params: ModelParameters) -> float:
    """Zenith integrated water vapour (IWV) of the model's H2O profile
    (:func:`get_layer_properties`), in mm. It is integrated over the layers as the
    reference profile is scaled to
    :attr:`ObsMetaData.iwv_mm <enuma.observation.ObsMetaData.iwv_mm>` at setup, so the two
    compare directly. A single exposure; NumPy, on the host."""
    if "h2o" not in ctx.vmr_ref_centers:
        raise ValueError("The model has no H2O; add 'h2o' to FitConfig.species.")
    _, _, _, gas_mixing = get_layer_properties(ctx, params)
    return zenith_iwv_mm(np.asarray(gas_mixing["h2o"]), np.asarray(ctx.p_ref_boundaries))


def _optical_depth(ctx: ModelContext, params: ModelParameters,
                   config: ModelConfig) -> jnp.ndarray:
    """Telluric transmission on the model grid: cubic-spline (log P, T) interpolation
    (:func:`~enuma.model.opacity.mesh_weights`) of each species' opacity into the optical
    depth, then ``exp(-tau·airmass)``.

    With ``ctx.line_tables`` the optical depth of the corrected lines' changes
    of strength, width and shift is added to that of the grids, the lines with a width
    and a shift computed in every layer in place of the grids' version
    (:func:`enuma.model.lines.line_optical_depth`).

    When ``config.wind_enabled`` the per-layer GDAS line-of-sight wind Doppler-
    shifts each layer's opacity before the column is summed, applied to first
    order as ``tau ≈ A − (1/Δv)·dB/ds`` (see ``enuma.model.atmosphere`` /
    ``ObsMetaData.wind_los_kms`` for the wind profile and projection).
    """
    p_centers, t_centers, n_col_air, gas_mixing = get_layer_properties(ctx, params)
    position, (w_p, w_t) = mesh_weights(ctx, p_centers, t_centers)
    grid0 = ctx.opacity_grids[next(iter(ctx.opacity_grids))]
    n_PT = grid0.shape[0] * grid0.shape[1]

    def on_nodes(column):
        """A column per layer spread over the (P, T) nodes by the layers' weights,
        ``(n_PT,)`` in the nodes' order of the grids, ``iP·n_T + iT``."""
        return jnp.einsum("l,lp,lt->pt", column, w_p, w_t).reshape(n_PT)

    # The contraction runs in the grids' float32: each weighted column is rounded to
    # float32 and the optical depth summed over the species in float32, then cast once.
    # That costs ~1e-7 of the continuum, and reading the grids, most of the forward
    # model's time, stays at half the bytes of float64. A cast per species instead
    # made the forward model 3× slower.
    tau32 = jnp.zeros(ctx.model_wave.shape, grid0.dtype)
    if config.wind_enabled:
        tau32_wind = jnp.zeros(ctx.model_wave.shape, grid0.dtype)  # velocity-weighted column (B)
    columns, weighted_cols = {}, {}          # of every species, for the line corrections
    for species, grid_values in ctx.opacity_grids.items():
        col_density = gas_mixing[species] * n_col_air                       # (n_layers,)
        grid_flat = grid_values.reshape(n_PT, -1)
        weighted_col = on_nodes(col_density)
        tau32 += jnp.matmul(weighted_col.astype(grid_flat.dtype), grid_flat,
                            precision=MATMUL_PRECISION)
        columns[species] = col_density
        weighted_cols[species] = weighted_col
        if config.wind_enabled:
            weighted_col_wind = on_nodes(col_density * ctx.wind_v_los)
            tau32_wind += jnp.matmul(weighted_col_wind.astype(grid_flat.dtype), grid_flat,
                                     precision=MATMUL_PRECISION)
    total_tau = tau32.astype(ctx.model_wave.dtype)

    if config.wind_enabled:
        # First-order per-layer wind Doppler shift on the velocity-uniform grid:
        # tau(s) ≈ A(s) − (1/Δv)·dB/ds, with B the velocity-weighted optical depth.
        total_tau = total_tau - jnp.gradient(tau32_wind.astype(total_tau.dtype)) / ctx.model_dv_kms

    if ctx.line_tables is not None:
        # Per-line corrections of strength, width and shift (enuma.model.lines). The
        # line tables number the species by sorted name: the order of the grids here
        # is not fixed, since jit hands a dict back with its keys sorted.
        order = sorted(ctx.opacity_grids)
        total_tau = total_tau + line_optical_depth(
            ctx.line_tables, 1e7 / ctx.model_wave, params.line_log_strength, params.line_log_width,
            params.line_shift_kms, jnp.stack([weighted_cols[s] for s in order]),
            jnp.stack([columns[s] for s in order]), p_centers, t_centers, position)

    return jnp.exp(-total_tau * ctx.airmass)


def _transmission(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """Telluric (x stellar when enabled) transmission on the observed grid, before
    continuum: optical depth → LSF convolution → wave-solution shift → flux-conserving
    resample, per order. ``forward_model`` multiplies this by the continuum;
    ``telluric_only`` exposes it with the stellar branch disabled.
    """
    y_trans = _optical_depth(ctx, params, config)

    if config.stellar_enabled:
        stellar = apply_stellar(
            ctx.stellar_template, ctx.model_dv_kms,
            net_stellar_rv(ctx, params), jnp.exp(params.ln_vsini),
            half_width=config.stellar_rot_half_width,
            epsilon=config.stellar_epsilon,
        )
        y_trans = y_trans * stellar

    # The shape of the LSF: the Voigt's gamma over sigma, or the top hat's width over
    # sigma.
    ln_ratio = (params.ln_lsf_tophat_ratio if config.lsf_profile == "tophat"
                else params.ln_lsf_gamma_ratio)
    process = partial(_process_order, y_trans=y_trans, config=config,
                      lsf_kernel=ctx.lsf_kernel, shape_ratio=jnp.exp(ln_ratio),
                      dv_kms=ctx.model_dv_kms)
    return jax.vmap(process)(
        params.wave_coeffs, order_ln_resolution(params, ctx), ctx.obs_d_wave, ctx.order_start_idx,
        ctx.obs_wave_norm, ctx.model_wave_off, ctx.obs_wave_off,
    )


@partial(jax.jit, static_argnums=(2,))
def forward_model(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """Full modelled flux on the observed grid: the telluric (x stellar) transmission
    times the per-order continuum (:func:`continuum_flux`)."""
    continuum = continuum_flux(params, ctx)
    return _transmission(params, ctx, config) * continuum


@partial(jax.jit, static_argnums=(2,))
def telluric_only(params: ModelParameters, ctx: ModelContext,
                  config: ModelConfig) -> jnp.ndarray:
    """Telluric transmission alone on the observed grid — LSF-convolved, wave-shifted
    and resampled, with NO continuum and the stellar template disabled.
    """
    return _transmission(params, ctx, config._replace(stellar_enabled=False))


def continuum_flux(params: ModelParameters, ctx: ModelContext) -> jnp.ndarray:
    """The per-order continuum of a single exposure on the observed grid, ``(n_orders,
    n_pixels)``: the B-spline basis times each order's weights."""
    return jax.vmap(lambda w: jnp.matmul(ctx.cont_bspline_matrix, w,
                                         precision=MATMUL_PRECISION))(params.continuum_coeffs)


def forward_model_batched(params: ModelParameters, ctx: ModelContext,
                          config: ModelConfig) -> jnp.ndarray:
    """Modelled flux for a timeseries, ``(N, n_orders, n_pixels)``.

    Reuses the single-exposure :func:`forward_model` unchanged, mapped over the N
    exposures with :func:`jax.lax.map` so peak memory stays at one exposure's worth.
    """
    def one(ex):
        return forward_model(*exposure_slice(params, ctx, ex), config)

    return jax.lax.map(one, exposure_inputs(params, ctx, config))


def model_flux(params: ModelParameters, ctx: ModelContext, config: ModelConfig) -> jnp.ndarray:
    """Modelled flux of a single exposure (``config.n_exp == 0``: :func:`forward_model`)
    or of a night (:func:`forward_model_batched`)."""
    if config.n_exp:
        return forward_model_batched(params, ctx, config)
    return forward_model(params, ctx, config)


def telluric_flux(params: ModelParameters, ctx: ModelContext, config: ModelConfig) -> jnp.ndarray:
    """Telluric transmission alone (:func:`telluric_only`) of a single exposure, or of
    every exposure of a night, ``(N, n_orders, n_pixels)``, mapped as
    :func:`forward_model_batched` maps the model."""
    if config.n_exp:
        return jax.lax.map(lambda ex: telluric_only(*exposure_slice(params, ctx, ex), config),
                           exposure_inputs(params, ctx, config))
    return telluric_only(params, ctx, config)
