import logging
from functools import partial
from typing import Dict, Iterator, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

from enuma.constants import C_KMS, LSF_FWHM_TO_SIGMA, MATMUL_PRECISION, MMW_DRY_AIR, MMW_H2O
from enuma.model.lines import line_optical_depth
from enuma.model.opacity import MeshPosition
from enuma.model.profile import _iwv_mm, dry_air_column
from enuma.model.stellar import apply_stellar
from enuma.model.voigt import voigt_profile
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext, ModelParameters

__all__ = [
    "apply_variable_lsf",
    "apply_custom_lsf",
    "legendre_polyval",
    "wave_shift_prior",
    "resolution_prior",
    "resolution_scatter_prior",
    "order_ln_resolution",
    "resolving_power",
    "corrected_wave",
    "pixel_shift",
    "expand_tp_profiles",
    "profile_deviations",
    "net_stellar_rv",
    "get_layer_properties",
    "integrated_water_vapour",
    "forward_model",
    "telluric_only",
    "continuum_flux",
    "exposure_inputs",
    "exposure_slice",
    "exposures",
    "forward_model_batched",
    "model_flux",
    "telluric_flux",
    "telluric_at_airmass",
]

logger = logging.getLogger("enuma.model.forward")

# ---------------------------------------------------------------------------
# Instrument LSF: variable-width chunked convolution (Gaussian, Voigt or top-hat
# kernel), or a fixed user-supplied empirical kernel ("custom"; see
# ``apply_custom_lsf``).
# ---------------------------------------------------------------------------
# OPACITY_GRID_R = 1e6


def _convolve_valid(x: jnp.ndarray, kernel: jnp.ndarray) -> jnp.ndarray:
    """``jnp.convolve(x, kernel, mode='valid')`` as a running sum of shifted copies of
    ``x``, one per tap: faster on CPU than XLA's batched convolution, which in float64
    has no fast kernel at all."""
    k = kernel.shape[0]
    n = x.shape[0] - k + 1

    def tap(j, acc):
        return acc + kernel[k - 1 - j] * jax.lax.dynamic_slice(x, (j,), (n,))

    return jax.lax.fori_loop(0, k, tap, jnp.zeros(n, jnp.result_type(x, kernel)))


def _tophat_fwhm(ratio):
    """FWHM, in units of the Gaussian σ, of a top hat of full width ``ratio`` σ
    convolved with that Gaussian.

    In units of σ the profile is ``erf((x + a)/√2) − erf((x − a)/√2)``, with
    ``a = ratio/2``. Its half maximum has no closed form, so four Newton steps solve
    for it, starting from the root-sum-square of the two half widths; that reaches
    machine precision for every ratio from 1e-3 up.
    """
    a = ratio / 2
    half_peak = erf(a / np.sqrt(2))
    v = jnp.sqrt(a ** 2 + (LSF_FWHM_TO_SIGMA / 2) ** 2)    # the half width at half maximum
    for _ in range(4):
        excess = erf((v + a) / np.sqrt(2)) - erf((v - a) / np.sqrt(2)) - half_peak
        slope = np.sqrt(2 / np.pi) * (jnp.exp(-0.5 * (v + a) ** 2)
                                      - jnp.exp(-0.5 * (v - a) ** 2))
        v = v - excess / slope
    return 2 * v


@partial(jax.jit, static_argnames=("n_chunks", "kernel_width", "profile"))
def apply_variable_lsf(model_flux: jnp.ndarray,
                       sigma_pix: jnp.ndarray,
                       n_chunks: int,
                       kernel_width: int,
                       profile: str,
                       shape_ratio: float) -> jnp.ndarray:
    """Variable-width instrument LSF via chunk-wise constant-kernel convolution.

    Splits the input into `n_chunks` contiguous segments and convolves each
    with a constant-width kernel sampled at the chunk centre. 

    Args:
        model_flux: (n,) flux on the high-res model grid.
        sigma_pix:  (n,) LSF width at each sample as a Gaussian sigma in pixels,
            i.e. FWHM / 2.355. A Voigt or top-hat profile keeps this FWHM: its
            Gaussian core narrows as the Lorentzian wings or the top hat grow.
        n_chunks: number of constant-width chunks per order (static). Increase for
            steeper width gradients; 20 suits ≤10 % width variation across the
            input (``FitConfig.lsf_n_chunks``).
        kernel_width: odd integer, total kernel extent in pixels.
        profile: "gaussian", "voigt" or "tophat" (static).
        shape_ratio: the shape of the profile at a given FWHM. For the Voigt, the
            Lorentzian HWHM over the Gaussian core sigma; for the top hat, its full
            width over the sigma of the Gaussian it is convolved with. Ignored for
            the Gaussian.

    Returns:
        Convolved flux, same shape as `model_flux`.
    """
    n = model_flux.shape[0]
    chunk = (n + n_chunks - 1) // n_chunks       # ceil — n is static under JIT
    pad_extra = chunk * n_chunks - n             # tail padding to align chunks
    pad_k = kernel_width // 2

    # Pad flux on both sides for kernel reach + tail padding for chunk alignment.
    flux_p = jnp.pad(model_flux, (pad_k, pad_k + pad_extra), mode='edge')
    sigma_p = jnp.pad(sigma_pix, (0, pad_extra), mode='edge')

    starts = jnp.arange(n_chunks) * chunk        # chunk start indices in flux_p
    chunk_sigmas = sigma_p[starts + chunk // 2]  # σ at each chunk's centre

    # Build all n_chunks kernels in one broadcasted vectorised call.
    x = jnp.arange(kernel_width) - pad_k
    safe_s = jnp.maximum(chunk_sigmas[:, None], 1e-5)
    if profile == "gaussian":
        kernels = jnp.exp(-0.5 * (x[None, :] / safe_s) ** 2)
    elif profile == "voigt":
        # Hold the FWHM at the resolution's and let the ratio set only the shape:
        # with the Olivero & Longbothum (1977) FWHM, a core sigma s and HWHM
        # gamma = ratio * s give FWHM = s * (1.0692 ratio + sqrt(0.8664 ratio^2 +
        # 2.355^2)). Otherwise wider wings would also widen the core, and the fit
        # could not trade the ratio against R.
        ratio = shape_ratio
        core = safe_s * LSF_FWHM_TO_SIGMA / (
            1.0692 * ratio + jnp.sqrt(0.8664 * ratio ** 2 + LSF_FWHM_TO_SIGMA ** 2))
        gamma = jnp.maximum(ratio * core, 1e-8)
        kernels = voigt_profile(x[None, :], core, gamma)
    elif profile == "tophat":
        # A top hat convolved with a Gaussian
        ratio = jnp.maximum(shape_ratio, 1e-3)
        core = safe_s * LSF_FWHM_TO_SIGMA / _tophat_fwhm(ratio)
        half = 0.5 * ratio * core
        kernels = (erf((x[None, :] + half) / (np.sqrt(2) * core))
                   - erf((x[None, :] - half) / (np.sqrt(2) * core)))
    else:
        raise ValueError(f"apply_variable_lsf takes profile 'gaussian', 'voigt' or "
                         f"'tophat'; got {profile!r}.")
    kernels = kernels / jnp.sum(kernels, axis=1, keepdims=True)

    def conv(start, kernel):
        cp = jax.lax.dynamic_slice(flux_p, (start,), (chunk + 2 * pad_k,))
        return _convolve_valid(cp, kernel)          # output size = chunk

    out = jax.vmap(conv)(starts, kernels)        # (n_chunks, chunk)
    return out.flatten()[:n]


@jax.jit
def apply_custom_lsf(model_flux: jnp.ndarray, kernel: jnp.ndarray) -> jnp.ndarray:
    """Convolve flux with a fixed, user-supplied empirical LSF kernel.

    Unlike :func:`apply_variable_lsf`, the kernel is constant across the order — an
    empirical LSF has a measured width and shape, so it is applied as-is rather than
    re-scaled by a fitted resolution. The kernel must already be normalised and
    sampled on the model grid (odd length, centred at zero offset); this is done once
    at setup (``enuma.model.setup``) so the per-call cost is a single convolution.

    Args:
        model_flux: (n,) flux on the high-res model grid.
        kernel: (k,) normalised kernel on the model grid; ``k`` odd, centred.

    Returns:
        Convolved flux, same shape as ``model_flux``.
    """
    pad = kernel.shape[0] // 2
    flux_p = jnp.pad(model_flux, (pad, pad), mode='edge')
    return _convolve_valid(flux_p, kernel)


# ---------------------------------------------------------------------------
# Instrument polynomials: the wavelength shift and ln R are Legendre series on an
# intra-order coordinate in [-1, 1].
# ---------------------------------------------------------------------------

def legendre_polyval(coeffs, x):
    """``Σ_k c_k P_k(x)`` over the Legendre polynomials ``P_k``, with ``coeffs``
    ordered by degree, constant term first (as ``numpy.polynomial.legendre.legval``),
    the order of the per-degree prior widths (:class:`~enuma.priors.Priors`).

    Elementwise arithmetic only, so it takes NumPy or JAX arrays and traces under
    ``jit`` (the number of coefficients is static).
    """
    p_prev, p = 1.0, x                                      # P_0, P_1
    out = coeffs[0] + 0.0 * x
    for k in range(1, len(coeffs)):
        if k > 1:                                           # Bonnet's recursion
            p_prev, p = p, ((2 * k - 1) * x * p - (k - 1) * p_prev) / k
        out = out + coeffs[k] * p
    return out


# The unit of the log-resolution model: R = 1e5 exp(order_ln_resolution).
_R_UNIT = 1e5


def wave_shift_prior(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Prior mean and σ (pixels) of the wavelength-shift coefficients, constant term
    first, from ``config.priors.wave_shift``. NumPy constants, so that building them
    compiles nothing."""
    return config.priors.wave_shift.coefficients(config.n_wave_coeffs)


def resolution_prior(config: ModelConfig) -> Tuple[float, float]:
    """Prior mean and σ of ``ModelParameters.resolution_level``, ln(R₀ / 1e5), from
    ``config.priors.resolution``: about the log of its median over 1e5. A configuration
    saved before the instrument's model may give one width per degree; the level's is
    the first."""
    prior = config.priors.resolution
    return float(np.log(prior.median / _R_UNIT)), float(np.ravel(prior.sigma)[0])


def resolution_scatter_prior(config: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Prior mean and σ of each order's departure from the instrument's log-resolution
    model (``ModelParameters.resolution_coeffs``), constant term first: about 0, with
    the widths of ``config.priors.resolution_scatter``."""
    n = config.n_resolution_coeffs
    return np.zeros(n), config.priors.resolution_scatter_widths(n)


def order_ln_resolution(params: ModelParameters, ctx: ModelContext):
    """ln(R / 1e5) on every order's model chunk, ``([N,] O, order_size)``.

    The instrument's model, ``level + κ (D − D_ref) + b P₂(x)``, with
    ``D = ln(λ / (dλ/dpix))`` of the order's pixels (``ctx.res_disp``), its reference
    D_ref (``ctx.res_ref[1]``) and the order's own coordinate x (``ctx.res_x``); plus
    the order's departure, the Legendre series ``params.resolution_coeffs`` in x. κ is
    ``params.resolution_dispersion``, b ``params.resolution_curvature``, the level
    ``params.resolution_level``.
    """
    level = jnp.asarray(params.resolution_level)[..., None, None]
    model = (level + params.resolution_dispersion * (ctx.res_disp - ctx.res_ref[1])
             + params.resolution_curvature * 0.5 * (3.0 * ctx.res_x ** 2 - 1.0))
    coeffs = jnp.moveaxis(jnp.asarray(params.resolution_coeffs), -1, 0)[..., None]
    return model + legendre_polyval(coeffs, ctx.res_x)


def resolving_power(params: ModelParameters, ctx: ModelContext):
    """The resolving power R on every order's model chunk, ``([N,] O, order_size)``
    (:func:`order_ln_resolution`)."""
    return _R_UNIT * jnp.exp(order_ln_resolution(params, ctx))


def corrected_wave(params: ModelParameters, ctx: ModelContext) -> np.ndarray:
    """Wavelengths (nm) of the observed pixels under the fitted wavelength solution,
    ``(n_orders, n_pixels)``: each pixel's observed wavelength shifted by the
    wave-shift polynomial (pixels) times its width, the grid the model is resampled
    onto. With a leading ``(N,)`` axis when ``wave_coeffs`` carries one (a night fitted
    with ``wave_per_exposure``). NumPy, on the host."""
    shift_pix = pixel_shift(np.asarray(params.wave_coeffs), np.asarray(ctx.obs_wave_norm))
    return np.asarray(ctx.obs_wave) + shift_pix * np.asarray(ctx.obs_d_wave)


def pixel_shift(wave_coeffs, obs_wave_norm):
    """The wave-shift polynomial (pixels) at every observed pixel, ``([N,] O, P)``,
    from the coefficients ``wave_coeffs`` (``ModelParameters.wave_coeffs``,
    ``([N,] O, k)``) and the orders' coordinates ``obs_wave_norm`` (``(O, P)``).
    NumPy or JAX, like :func:`legendre_polyval`."""
    axes = (wave_coeffs.ndim - 1,) + tuple(range(wave_coeffs.ndim - 1))
    return legendre_polyval(wave_coeffs.transpose(axes)[..., None], obs_wave_norm)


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
    return _iwv_mm(np.asarray(gas_mixing["h2o"]), np.asarray(ctx.p_ref_boundaries))


def _spline_weights(nodes: jnp.ndarray, spline: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """The weights ``(len(x), n)`` of the ``n`` nodes in a cubic spline through them, at
    ``x`` clipped to the nodes: each node's weight is a cubic in the distance from the
    node below ``x``, of coefficients ``spline[:, i]``
    (:class:`~enuma.model.opacity.MeshSplines`)."""
    x = jnp.clip(x, nodes[0], nodes[-1])
    i = jnp.clip(jnp.searchsorted(nodes, x, side="right") - 1, 0, nodes.shape[0] - 2)
    dx = (x - nodes[i])[:, None]
    c3, c2, c1, c0 = spline[:, i]                               # each (len(x), n)
    return ((c3 * dx + c2) * dx + c1) * dx + c0


def _mesh_weights(ctx: ModelContext, p_centers: jnp.ndarray, t_centers: jnp.ndarray
                  ) -> Tuple[MeshPosition, Tuple[jnp.ndarray, jnp.ndarray]]:
    """Where every layer sits in the (P, T) mesh of the opacity grids, and the weights of
    the mesh's nodes in its cross sections.

    The cross sections are interpolated with not-a-knot cubic splines in log P and in T
    (:func:`~enuma.model.opacity.mesh_splines`): a layer's cross section is the sum of
    ``w_P[iP] · w_T[iT] · σ[iP, iT]`` over the nodes, with the weights ``w_P``
    ``(n_layers, n_P)`` and ``w_T`` ``(n_layers, n_T)`` returned. The position, the four
    nodes about each layer (:class:`~enuma.model.opacity.MeshPosition`), places the
    layers for the line corrections (:func:`enuma.model.lines.line_optical_depth`).
    """
    log_p_nodes, t_nodes = ctx.opacity_mesh
    n_P, n_T = log_p_nodes.shape[0], t_nodes.shape[0]
    log_p = jnp.clip(jnp.log10(p_centers), log_p_nodes[0], log_p_nodes[-1])
    weights = (_spline_weights(log_p_nodes, ctx.opacity_splines.log_p, log_p),
               _spline_weights(t_nodes, ctx.opacity_splines.t, t_centers))

    # Pressure nodes may be non-uniform (searched); temperature nodes are uniform.
    idx_P = jnp.clip(jnp.searchsorted(log_p_nodes, log_p, side="right") - 1, 0, n_P - 2)
    coord_T = jnp.clip((t_centers - t_nodes[0]) / (t_nodes[1] - t_nodes[0]), 0.0, n_T - 1.0)
    idx_T = jnp.minimum(jnp.floor(coord_T).astype(jnp.int32), n_T - 2)
    frac_P = (log_p - log_p_nodes[idx_P]) / (log_p_nodes[idx_P + 1] - log_p_nodes[idx_P])
    corner_idx = jnp.array([
        idx_P * n_T + idx_T, idx_P * n_T + idx_T + 1,
        (idx_P + 1) * n_T + idx_T, (idx_P + 1) * n_T + idx_T + 1,
    ])
    position = MeshPosition(corner_idx, frac_P, t_nodes[idx_T], t_nodes[idx_T + 1])
    return position, weights


def _optical_depth(ctx: ModelContext, params: ModelParameters,
                   config: ModelConfig) -> jnp.ndarray:
    """Telluric transmission on the model grid: cubic-spline (log P, T) interpolation
    (:func:`_mesh_weights`) of each species' opacity into the optical depth, then
    ``exp(-tau·airmass)``.

    With ``ctx.line_tables`` the optical depth of the corrected lines' changes
    of strength, width and shift is added to that of the grids, the lines with a width
    and a shift computed in every layer in place of the grids' version
    (:func:`enuma.model.lines.line_optical_depth`).

    When ``config.wind_enabled`` the per-layer GDAS line-of-sight wind Doppler-
    shifts each layer's opacity before the column is summed, applied to first
    order as ``tau ≈ A − (1/Δv)·dB/ds`` (see ``enuma.model.profile`` /
    ``ObsMetaData.wind_los_kms`` for the wind profile and projection).
    """
    p_centers, t_centers, n_col_air, gas_mixing = get_layer_properties(ctx, params)
    position, (w_p, w_t) = _mesh_weights(ctx, p_centers, t_centers)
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


def _process_order(wave_coeffs, ln_res, pixel_dwave, start_idx, obs_wave_norm, m_off,
                   obs_off, *, y_trans, config, lsf_kernel, shape_ratio, dv_kms):
    """Resample one order's slice of the model transmission onto the observed grid.

    LSF-convolution, wave-solution shift, and flux-conserving resample. The continuum
    is applied separately (see ``forward_model``). ``forward_model`` vmaps this over
    orders. ``ln_res`` is ln(R / 1e5) on the order's model chunk
    (:func:`order_ln_resolution`). The model grid is uniform in ln λ, ``dv_kms`` a
    step, so the LSF's σ in model samples is ``c / (dv_kms · R)`` over the FWHM-to-σ
    factor.
    """
    m_flux = jax.lax.dynamic_slice(y_trans, (start_idx,), (config.order_size,))

    if config.lsf_profile == "custom":
        # Fixed empirical kernel (shared across orders); the fitted R(λ) is unused.
        conv_flux = apply_custom_lsf(m_flux, lsf_kernel)
    else:
        R = _R_UNIT * jnp.exp(ln_res)
        sigma_pix = (
            C_KMS / (LSF_FWHM_TO_SIGMA * dv_kms) / R
            # * jnp.sqrt(1.0 / R ** 2 - 1.0 / OPACITY_GRID_R ** 2)
        )
        conv_flux = apply_variable_lsf(
            m_flux, sigma_pix,
            n_chunks=config.lsf_n_chunks,
            kernel_width=config.lsf_kernel_width,
            profile=config.lsf_profile,
            shape_ratio=shape_ratio,
        )

    # Wave solution: shift the observed grid (in offset space) by the pixel polynomial.
    obs_off_shifted = obs_off + legendre_polyval(wave_coeffs, obs_wave_norm) * pixel_dwave

    # Resample onto the observed grid conserving cumulative flux.
    edges = jnp.concatenate([
        obs_off_shifted[:1] - 0.5 * (obs_off_shifted[1] - obs_off_shifted[0]),
        0.5 * (obs_off_shifted[1:] + obs_off_shifted[:-1]),
        obs_off_shifted[-1:] + 0.5 * (obs_off_shifted[-1] - obs_off_shifted[-2]),
    ])

    dm = jnp.diff(m_off)
    # The running integral is taken about the order's mean level, so it stays small
    # and differencing it at the edges keeps its precision. The level adds back
    # exactly, so no gradient flows through it.
    level = jax.lax.stop_gradient(jnp.mean(conv_flux))
    resid = conv_flux - level
    cum = jnp.concatenate(
        [jnp.zeros(1), jnp.cumsum(0.5 * (resid[1:] + resid[:-1]) * dm)]
    )

    # The integral at each edge: from the model sample below it, along the linear
    # interpolation of resid (one searchsorted over the shared edges).
    k = jnp.clip(jnp.searchsorted(m_off, edges) - 1, 0, m_off.shape[0] - 2)
    t = edges - m_off[k]
    slope = (resid[k + 1] - resid[k]) / dm[k]
    cum_edges = cum[k] + resid[k] * t + 0.5 * slope * t * t
    res_flux = level + jnp.diff(cum_edges) / jnp.diff(edges)
    return res_flux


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


def telluric_at_airmass(result, airmass, *, iwv_mm=None) -> np.ndarray:
    """The telluric transmission of a best fit at other airmasses, such as those of a
    science target observed in the same night and instrument setting as the fitted
    telluric standard star.

    Args:
        result: the :class:`~enuma.inference.fit.FitResult` of a single exposure,
            from :func:`~enuma.inference.fit.fit_spectrum`, or from
            :func:`~enuma.io.results.load_model_params` for a saved fit.
        airmass: the airmass, a scalar or an array.
        iwv_mm: the zenith integrated water vapour (mm) to scale the fitted H2O profile
            to, by one factor that keeps its shape: a scalar, or an array that
            broadcasts with ``airmass``, such as the IWV the science headers record
            (``ObsMetaData.iwv_mm``). It is on the scale of
            :func:`integrated_water_vapour`, which gives the IWV of the fitted
            profile. ``None`` keeps the fitted profile.

    Returns:
        The transmission on the pixels of the fitted spectrum (``data.wave``):
        ``(O, P)`` for a scalar ``airmass`` and ``iwv_mm``, else with their broadcast
        shape in front, e.g. ``(M, O, P)`` for ``M`` airmasses.
    """
    if result.config.n_exp:
        raise ValueError("telluric_at_airmass takes the fit of a single exposure; this "
                         f"is a series of {result.config.n_exp} exposures.")
    params, context, config = result.params, result.context, result.config

    airmass = np.asarray(airmass, dtype=float)
    if not np.all(np.isfinite(airmass) & (airmass > 0)):
        raise ValueError(f"airmass must be positive and finite; got {airmass}.")
    shape, h2o_scale = airmass.shape, None
    if iwv_mm is not None:
        iwv = np.asarray(iwv_mm, dtype=float)
        if not np.all(np.isfinite(iwv) & (iwv >= 0)):
            raise ValueError(f"iwv_mm must be non-negative and finite; got {iwv}.")
        fitted_iwv = integrated_water_vapour(context, params)
        if not fitted_iwv > 0:
            raise ValueError("The fitted H2O profile holds no water to scale.")
        logger.info("Fitted H2O profile: IWV %.3f mm; scaling it to iwv_mm.", fitted_iwv)
        shape = np.broadcast_shapes(shape, iwv.shape)
        h2o_scale = np.broadcast_to(iwv / fitted_iwv, shape)
        h2o_ref = np.asarray(context.vmr_ref_centers["h2o"])
    if config.wind_enabled:
        logger.warning("The line-of-sight winds stay those of the fitted pointing.")

    # The new values replace the context's with arrays of their shape and type, so that
    # the jitted model compiled for the fit serves every airmass.
    airmass = np.broadcast_to(airmass, shape)
    fit_airmass = np.asarray(context.airmass)
    out = np.empty(shape + np.shape(context.obs_wave))
    for idx in np.ndindex(shape):
        changes = {"airmass": jax.device_put(
            np.full(fit_airmass.shape, airmass[idx], fit_airmass.dtype))}
        if h2o_scale is not None:
            changes["vmr_ref_centers"] = {**context.vmr_ref_centers,
                                          "h2o": jax.device_put(h2o_ref * h2o_scale[idx])}
        out[idx] = np.asarray(telluric_only(params, context._replace(**changes), config))
    return out
