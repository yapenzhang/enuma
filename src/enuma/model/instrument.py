"""The instrument's response: the line-spread function (LSF), the resolving power, the
wavelength solution and the flux-conserving rebinning onto the detector pixels."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

from enuma.constants import C_KMS, FWHM_PER_SIGMA, R_UNIT
from enuma.model.voigt import voigt_profile
from enuma.state import ModelConfig, ModelContext, ModelParameters

__all__ = [
    "apply_variable_lsf",
    "legendre_polyval",
    "resolving_power",
    "corrected_wave",
    "observe",
]


def _convolve_valid(x: jnp.ndarray, kernel: jnp.ndarray) -> jnp.ndarray:
    """``jnp.convolve(x, kernel, mode="valid")`` as a running sum of shifted copies of
    ``x``, one per tap: XLA's convolution has no fast float64 kernel on the CPU, and it
    sums in another order."""
    k = kernel.shape[0]
    n = x.shape[0] - k + 1

    def tap(j, acc):
        return acc + kernel[k - 1 - j] * jax.lax.dynamic_slice(x, (j,), (n,))

    return jax.lax.fori_loop(0, k, tap, jnp.zeros(n, jnp.result_type(x, kernel)))


def _tophat_fwhm(ratio):
    """The FWHM, in units of σ, of a top hat ``ratio`` σ wide convolved with a Gaussian of
    width σ.

    In units of σ the profile is ``erf((x + a)/√2) − erf((x − a)/√2)``, ``a = ratio/2``.
    Its half maximum has no closed form: four Newton steps from the root-sum-square of the
    two half widths reach it to machine precision for every ratio from 1e-3 up.
    """
    a = ratio / 2
    half_peak = erf(a / np.sqrt(2))
    v = jnp.sqrt(a ** 2 + (FWHM_PER_SIGMA / 2) ** 2)    # the half width at half maximum
    for _ in range(4):
        excess = erf((v + a) / np.sqrt(2)) - erf((v - a) / np.sqrt(2)) - half_peak
        slope = np.sqrt(2 / np.pi) * (jnp.exp(-0.5 * (v + a) ** 2)
                                      - jnp.exp(-0.5 * (v - a) ** 2))
        v = v - excess / slope
    return 2 * v


@partial(jax.jit, static_argnames=("n_chunks", "kernel_width", "profile"))
def apply_variable_lsf(flux: jnp.ndarray, sigma_samples: jnp.ndarray, *, n_chunks: int,
                       kernel_width: int, profile: str, shape_ratio: float) -> jnp.ndarray:
    """Convolve ``flux`` with an LSF whose width varies along it: the kernels are those of
    the widths at the ends of ``n_chunks`` equal chunks, and run linearly between them.

    Args:
        flux: ``(n,)`` flux on the model grid.
        sigma_samples: ``(n,)`` the LSF's FWHM over ``FWHM_PER_SIGMA`` at every sample, in
            samples. The Voigt and top-hat profiles keep this FWHM: their Gaussian core
            narrows as the Lorentzian wings or the top hat widen.
        n_chunks: the number of chunks.
        kernel_width: the kernel's extent in samples, odd.
        profile: ``"gaussian"``, ``"voigt"`` or ``"tophat"``.
        shape_ratio: the profile's shape at a given FWHM: the Voigt's Lorentzian HWHM
            over its core σ, or the top hat's full width over the σ of the Gaussian it is
            convolved with; unused for the Gaussian.

    Returns:
        The convolved flux, ``(n,)``.
    """
    n = flux.shape[0]
    chunk = -(-n // n_chunks)                    # rounded up: the last ones are padded
    reach = kernel_width // 2
    flux_p = jnp.pad(flux, (reach, reach + n_chunks * chunk - n), mode="edge")

    # The kernels at the ends of all the chunks at once, from their middle outward, as they
    # are symmetric.
    ends = jnp.interp(jnp.arange(n_chunks + 1) * chunk, jnp.arange(n), sigma_samples,
                      right="extrapolate")
    safe_s = jnp.maximum(ends[:, None], 1e-5)
    x = jnp.arange(reach + 1)
    if profile == "gaussian":
        kernels = jnp.exp(-0.5 * (x[None, :] / safe_s) ** 2)
    elif profile == "voigt":
        # The FWHM stays the resolution's and the ratio sets only the shape: by Olivero &
        # Longbothum (1977), a core σ s and a HWHM γ = ratio·s give the FWHM
        # s (1.0692 ratio + √(0.8664 ratio² + 2.355²)). Otherwise wider wings would raise
        # the FWHM too, and the ratio would trade against R.
        ratio = shape_ratio
        core = safe_s * FWHM_PER_SIGMA / (
            1.0692 * ratio + jnp.sqrt(0.8664 * ratio ** 2 + FWHM_PER_SIGMA ** 2))
        gamma = jnp.maximum(ratio * core, 1e-8)
        kernels = voigt_profile(x[None, :], core, gamma)
    elif profile == "tophat":
        # A top hat convolved with a Gaussian, at the FWHM of the resolution.
        ratio = jnp.maximum(shape_ratio, 1e-3)
        core = safe_s * FWHM_PER_SIGMA / _tophat_fwhm(ratio)
        half = 0.5 * ratio * core
        kernels = (erf((x[None, :] + half) / (np.sqrt(2) * core))
                   - erf((x[None, :] - half) / (np.sqrt(2) * core)))
    else:
        raise ValueError(f"apply_variable_lsf takes profile 'gaussian', 'voigt' or "
                         f"'tophat'; got {profile!r}.")
    kernels = kernels / (2 * jnp.sum(kernels, axis=1, keepdims=True) - kernels[:, :1])
    along = jnp.arange(chunk) / chunk            # 0 to 1 from a chunk's start to its end

    def shifted(start):
        return jax.lax.dynamic_slice(flux_p, (start,), (n_chunks * chunk,)).reshape(-1, chunk)

    def add(j, total, pair):
        weight = kernels[:-1, j, None] + (kernels[1:, j, None] - kernels[:-1, j, None]) * along
        return total + weight * pair

    # A running sum of shifted copies of the flux, as in _convolve_valid: the samples j before
    # and j after share one weight.
    total = jax.lax.fori_loop(
        1, reach + 1, lambda j, total: add(j, total, shifted(reach - j) + shifted(reach + j)),
        add(0, 0.0, shifted(reach)))
    return total.ravel()[:n]


def legendre_polyval(coeffs, x):
    """The Legendre series ``Σ_k c_k P_k(x)`` of the coefficients ``coeffs`` ``(..., n)``,
    constant term first, at the points along the last axis of ``x``: ``coeffs`` without
    its last axis broadcasts against ``x`` without its last, e.g. ``(N, O, n)`` against
    ``(O, P)`` gives ``(N, O, P)``. NumPy or JAX arrays."""
    p_prev, p = 1.0, x                                      # P_0, P_1
    out = coeffs[..., 0, None] + 0.0 * x
    for k in range(1, coeffs.shape[-1]):
        if k > 1:                                           # Bonnet's recursion
            p_prev, p = p, ((2 * k - 1) * x * p - (k - 1) * p_prev) / k
        out = out + coeffs[..., k, None] * p
    return out


def resolving_power(params: ModelParameters, ctx: ModelContext) -> jnp.ndarray:
    """The resolving power R on every order's model chunk, ``([N,] O, order_size)``.

    ``ln(R / R_UNIT) = level + κ (D − D_ref) + b P₂(x)`` plus the order's departure, the
    Legendre series ``params.resolution_coeffs`` in x: D is ``ln(λ / (dλ/dpix))`` of the
    order's pixels (``ctx.res_disp``), D_ref its reference (``ctx.res_ref[1]``), x the
    order's coordinate (``ctx.res_x``), and the level, κ and b are
    ``params.resolution_level``, ``resolution_dispersion`` and ``resolution_curvature``.
    """
    level = jnp.asarray(params.resolution_level)[..., None, None]
    model = (level + params.resolution_dispersion * (ctx.res_disp - ctx.res_ref[1])
             + params.resolution_curvature * 0.5 * (3.0 * ctx.res_x ** 2 - 1.0))
    departure = legendre_polyval(jnp.asarray(params.resolution_coeffs), ctx.res_x)
    return R_UNIT * jnp.exp(model + departure)


def corrected_wave(params: ModelParameters, ctx: ModelContext) -> np.ndarray:
    """The wavelengths (nm) of the observed pixels under the fitted wavelength solution,
    ``([N,] O, P)``: each pixel moved by the shift polynomial ``params.wave_coeffs``
    (pixels) times its width. NumPy, on the host."""
    shift_pix = legendre_polyval(np.asarray(params.wave_coeffs), np.asarray(ctx.obs_wave_norm))
    return np.asarray(ctx.obs_wave) + shift_pix * np.asarray(ctx.obs_d_wave)


def observe(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
            transmission: jnp.ndarray) -> jnp.ndarray:
    """``transmission`` ``(n_model,)`` on the model grid as the instrument records it on the
    detector pixels, ``(O, P)``: every order convolved with the LSF, shifted by the
    wavelength solution and rebinned onto the pixels, conserving flux."""
    # The shape of the LSF: the Voigt's γ over σ, or the top hat's width over σ.
    ln_ratio = (params.ln_lsf_tophat_ratio if config.lsf_profile == "tophat"
                else params.ln_lsf_gamma_ratio)
    one_order = partial(_observe_order, transmission=transmission, config=config,
                        lsf_kernel=ctx.lsf_kernel, shape_ratio=jnp.exp(ln_ratio),
                        model_dv_kms=ctx.model_dv_kms)
    return jax.vmap(one_order)(
        params.wave_coeffs, resolving_power(params, ctx), ctx.obs_d_wave, ctx.order_start_idx,
        ctx.obs_wave_norm, ctx.model_wave_off, ctx.obs_wave_off,
    )


def _observe_order(wave_coeffs, resolution, obs_d_wave, order_start_idx, obs_wave_norm,
                   model_wave_off, obs_wave_off, *, transmission, config, lsf_kernel,
                   shape_ratio, model_dv_kms):
    """One order of :func:`observe`, ``(P,)``, from its row of the context's fields: its
    chunk of ``transmission`` convolved with the LSF of resolving power ``resolution``
    ``(order_size,)``, then averaged over each pixel, the pixels moved by the shift
    polynomial ``wave_coeffs`` (pixels) times their widths ``obs_d_wave``."""
    m_flux = jax.lax.dynamic_slice(transmission, (order_start_idx,), (config.order_size,))

    if config.lsf_profile == "custom":
        # The measured kernel, which the setup normalised and centred on the model grid,
        # the same for every order: R does not enter.
        pad = lsf_kernel.shape[0] // 2
        conv_flux = _convolve_valid(jnp.pad(m_flux, (pad, pad), mode="edge"), lsf_kernel)
    else:
        # The model grid is uniform in ln λ, a step of model_dv_kms: the LSF's σ in samples.
        sigma_samples = C_KMS / (FWHM_PER_SIGMA * model_dv_kms) / resolution
        conv_flux = apply_variable_lsf(m_flux, sigma_samples, n_chunks=config.lsf_n_chunks,
                                       kernel_width=config.lsf_kernel_width,
                                       profile=config.lsf_profile, shape_ratio=shape_ratio)

    # Wave solution: shift the observed grid (in offset space) by the pixel polynomial.
    shifted = obs_wave_off + legendre_polyval(wave_coeffs, obs_wave_norm) * obs_d_wave

    # Resample onto the observed grid conserving cumulative flux.
    edges = jnp.concatenate([
        shifted[:1] - 0.5 * (shifted[1] - shifted[0]),
        0.5 * (shifted[1:] + shifted[:-1]),
        shifted[-1:] + 0.5 * (shifted[-1] - shifted[-2]),
    ])

    dm = jnp.diff(model_wave_off)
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
    k = jnp.clip(jnp.searchsorted(model_wave_off, edges) - 1, 0, model_wave_off.shape[0] - 2)
    t = edges - model_wave_off[k]
    slope = (resid[k + 1] - resid[k]) / dm[k]
    cum_edges = cum[k] + resid[k] * t + 0.5 * slope * t * t
    return level + jnp.diff(cum_edges) / jnp.diff(edges)
