"""The instrument's response: the line-spread function, the resolving power, the
wavelength solution and the resampling onto the detector pixels."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

from enuma.constants import C_KMS, LSF_FWHM_TO_SIGMA, R_UNIT
from enuma.model.voigt import voigt_profile
from enuma.state import ModelContext, ModelParameters

__all__ = [
    "apply_variable_lsf",
    "apply_custom_lsf",
    "legendre_polyval",
    "order_ln_resolution",
    "resolving_power",
    "corrected_wave",
    "pixel_shift",
]

# ---------------------------------------------------------------------------
# Instrument LSF: variable-width chunked convolution (Gaussian, Voigt or top-hat
# kernel), or a fixed user-supplied empirical kernel ("custom"; see
# ``apply_custom_lsf``).
# ---------------------------------------------------------------------------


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
    return R_UNIT * jnp.exp(order_ln_resolution(params, ctx))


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
        R = R_UNIT * jnp.exp(ln_res)
        sigma_pix = (
            C_KMS / (LSF_FWHM_TO_SIGMA * dv_kms) / R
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
