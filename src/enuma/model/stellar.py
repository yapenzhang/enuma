"""PHOENIX-NewEra stellar template: fetch + cache + normalise, plus the
JAX-differentiable rotational broadening and RV shift applied at run time.
"""

import logging
import pathlib
import shutil
import urllib.error
import urllib.request

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.constants import C_KMS
from enuma._paths import cache_root

__all__ = [
    "fetch_phoenix_spectrum",
    "fetch_star_spectrum",
    "normalize_template",
    "build_stellar_template",
    "build_stellar_from_config",
    "rotational_kernel",
    "apply_stellar",
]

logger = logging.getLogger("enuma.model.stellar")

# Hamburg FDR records hosting the PHOENIX-NewEra HSR HDF5 files. ``fetch_phoenix_spectrum``
# tries the V3 record for Teff >= 5000 K (the first record otherwise), then the
# "additional" record.
_NEWERA_FDR = "https://www.fdr.uni-hamburg.de/record/16738/files/"
_NEWERA_FDR_V3 = "https://www.fdr.uni-hamburg.de/record/17670/files/"
_NEWERA_FDR_ADD = "https://www.fdr.uni-hamburg.de/record/17936/files/"
_NEWERA_SUFFIX = ".PHOENIX-NewEra-ACES-COND-2023.HSR.h5"

# Grid node spacing used to snap requested stellar parameters to the nearest
# available model (NewEra: Teff 2300-12000 K, logg 0-6, [M/H] -4..+0.5).
_TEFF_STEP = 100.0
_LOGG_STEP = 0.5
_FEH_STEP = 0.5


# ---------------------------------------------------------------------------
# Fetch + cache (setup time)
# ---------------------------------------------------------------------------

def _snap(value: float, step: float) -> float:
    """``value`` at the nearest grid node, a multiple of ``step``: how a Teff, log g or
    [M/H] request is snapped ([α/Fe] is used as given)."""
    return round(value / step) * step


def _download(url: str, dest: pathlib.Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "enuma"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 20)
            tmp.replace(dest)
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def fetch_phoenix_spectrum(teff: float, logg: float, feh: float = 0.0,
                           alpha: float = 0.0, *,
                           wave_min_nm: float = None, wave_max_nm: float = None,
                           cache_dir: str = None, force_refresh: bool = False):
    """Fetch (and cache) one PHOENIX-NewEra HSR spectrum, sliced to a wave range."""
    t, g, z, a = _snap(teff, _TEFF_STEP), _snap(logg, _LOGG_STEP), _snap(feh, _FEH_STEP), alpha
    if (t, g, z) != (teff, logg, feh):
        logger.info("Snapped stellar params to NewEra grid node: "
                    "Teff %.0f→%.0f, logg %.2f→%.2f, [M/H] %.2f→%.2f.",
                    teff, t, logg, g, feh, z)
    filename = f"lte{t:0=5.0f}{-g:3.2f}"
    filename += f"{z:0=+4.1f}" if z != 0.0 else "-" + f"{z:0=3.1f}"
    if a != 0.0:
        filename += ".alpha=" + f"{a:0=+3.1f}"
    filename += _NEWERA_SUFFIX
    dest = cache_root(cache_dir, subdir="phoenix-newera") / filename

    if not dest.exists() or force_refresh:
        primary = _NEWERA_FDR_V3 if t >= 5000.0 else _NEWERA_FDR
        urls = [primary + filename + "?download=1", _NEWERA_FDR_ADD + filename + "?download=1"]
        logger.info("Fetching PHOENIX-NewEra %s ...", filename)
        if not any(_download(url, dest) for url in urls):
            raise FileNotFoundError(
                f"PHOENIX-NewEra model '{filename}' not found "
                f"(tried {len(urls)} records). Check that the (Teff, logg, [M/H], "
                f"[alpha/Fe]) node exists.")
        logger.info("  → %s  (%.1f MB)", dest, dest.stat().st_size / 1e6)
    else:
        logger.debug("PHOENIX-NewEra cache hit: %s", dest)

    with h5py.File(dest, "r") as f:
        spec = f["PHOENIX_SPECTRUM"]
        wl_ang = spec["wl"][:]                       # vacuum Ångström (monotonic)
        if wave_min_nm is not None and wave_max_nm is not None:
            lo = int(np.searchsorted(wl_ang, wave_min_nm * 10.0))
            hi = int(np.searchsorted(wl_ang, wave_max_nm * 10.0, side="right"))
            if lo >= hi:
                raise ValueError(
                    f"No NewEra coverage in {wave_min_nm}-{wave_max_nm} nm.")
            sl = slice(lo, hi)
        else:
            sl = slice(None)
        log_flux = spec["flux"][sl]                  # log10(F_lambda) [erg/s/cm²/cm]
        wave_nm = wl_ang[sl] * 0.1                    # Ångström → nm

    flux = np.power(10.0, log_flux)
    return wave_nm, flux


def fetch_star_spectrum(fc: FitConfig, wave_min_nm: float, wave_max_nm: float):
    """``(wave_nm, flux)``: the PHOENIX-NewEra spectrum of the star of ``fc``
    (``stellar_teff``, ``stellar_logg``, ``stellar_feh``, ``stellar_alpha``) from
    :func:`fetch_phoenix_spectrum`, over ``wave_min_nm``–``wave_max_nm`` padded by 1 %
    of that span on either side."""
    pad = 0.01 * (wave_max_nm - wave_min_nm)
    return fetch_phoenix_spectrum(
        fc.stellar_teff, fc.stellar_logg, fc.stellar_feh, fc.stellar_alpha,
        wave_min_nm=wave_min_nm - pad, wave_max_nm=wave_max_nm + pad, cache_dir=fc.cache_dir)


# ---------------------------------------------------------------------------
# Normalise + resample onto the model grid (setup time)
# ---------------------------------------------------------------------------

def normalize_template(wave_nm: np.ndarray, flux: np.ndarray,
                       bin_size: float = 5.0,
                       percentile: float = 99.0) -> np.ndarray:
    """Normalize the flux by taking a high percentile in segments ``bin_size`` wide 
    (same units as ``wave_nm``, i.e. nm), and linearly interpolate the continuum 
    back onto every pixel. 
    """
    n = flux.shape[0]
    span = float(np.ptp(wave_nm))
    n_bins = max(1, int(round(span / bin_size)))
    if n < n_bins * 4:
        cont = np.full_like(flux, np.percentile(flux, percentile))
        return flux / np.maximum(cont, 1e-30)

    edges = np.linspace(0, n, n_bins + 1).astype(int)
    centers = 0.5 * (wave_nm[edges[:-1]] + wave_nm[np.clip(edges[1:], 0, n - 1)])
    node_vals = np.array([np.percentile(flux[edges[i]:edges[i + 1]], percentile)
                          for i in range(n_bins)])
    cont = np.interp(wave_nm, centers, node_vals)
    
    return flux / np.maximum(cont, 1e-30)


def build_stellar_template(wave_nm: np.ndarray, flux: np.ndarray,
                           model_wave) -> jnp.ndarray:
    """Resample the normalised template onto the model grid ``model_wave``."""
    flux_norm = normalize_template(wave_nm, flux)
    template = np.interp(np.asarray(model_wave), wave_nm, flux_norm, left=1.0, right=1.0)
    return jnp.asarray(template)


def build_stellar_from_config(fc: FitConfig, model_wave):
    """Fetch + resample the PHOENIX-NewEra template selected by ``fc`` onto
    ``model_wave``; a placeholder ``np.zeros(1)`` when stellar is off.
    """
    if not fc.stellar_enabled:
        return np.zeros(1)
    if fc.stellar_teff is None or fc.stellar_logg is None:
        raise ValueError("stellar_enabled=True requires stellar_teff and stellar_logg.")
    mw = np.asarray(model_wave)
    s_wave, s_flux = fetch_star_spectrum(fc, float(mw[0]), float(mw[-1]))
    stellar_template = build_stellar_template(s_wave, s_flux, model_wave)
    logger.info("Stellar template: PHOENIX NewEra Teff=%.0f logg=%.2f [M/H]=%.2f",
                fc.stellar_teff, fc.stellar_logg, fc.stellar_feh)
    return stellar_template


# ---------------------------------------------------------------------------
# Rotational broadening + RV shift (run time, differentiable)
# ---------------------------------------------------------------------------

@jax.custom_jvp
def _disk_moment(u):
    """``A(u)``, the second antiderivative of the uniform disk's profile ``2√(1 − u²)``
    (0 beyond ``|u| = 1``), even in ``u``: ``u arcsin u + √(1 − u²)(2 + u²)/3`` inside,
    ``π|u|/2`` beyond, where the profile adds nothing."""
    inside = jnp.abs(u) < 1.0
    s = jnp.where(inside, u, 0.0)        # no NaN from arcsin or √ beyond the edge
    a = s * jnp.arcsin(s) + jnp.sqrt(1.0 - s * s) * (2.0 + s * s) / 3.0
    return jnp.where(inside, a, 0.5 * jnp.pi * jnp.abs(u))


@_disk_moment.defjvp
def _disk_moment_jvp(primals, tangents):
    # A′(u) = u√(1 − u²) + arcsin u, ±π/2 beyond the edge. Autodiff of A itself would sum
    # terms in ±1/√(1 − u²), which cancel badly as |u| → 1.
    (u,), (du,) = primals, tangents
    inside = jnp.abs(u) < 1.0
    s = jnp.where(inside, u, 0.0)
    slope = jnp.where(inside, s * jnp.sqrt(1.0 - s * s) + jnp.arcsin(s),
                      0.5 * jnp.pi * jnp.sign(u))
    return _disk_moment(u), slope * du


def _limb_moment(u):
    """``B(u)``, the second antiderivative of the limb-darkening term's profile
    ``(π/2)(1 − u²)`` (0 beyond ``|u| = 1``), even in ``u``: ``(π/24) u²(6 − u²)``
    inside, ``π|u|/3 − π/8`` beyond."""
    return jnp.where(jnp.abs(u) < 1.0, (jnp.pi / 24.0) * u * u * (6.0 - u * u),
                     jnp.pi * jnp.abs(u) / 3.0 - jnp.pi / 8.0)


def rotational_kernel(vsini_kms, dv_kms, half_width: int, epsilon: float = 0.6):
    """Normalised Gray (2005) rotational broadening kernel on a velocity grid.

    The rotation profile with linear limb darkening ``ε``, in ``u = Δv / vsini``,
    ``G(u) ∝ 2(1 − ε)√(1 − u²) + (πε/2)(1 − u²)`` for ``|u| < 1`` and 0 beyond, is
    integrated against the linear-interpolation hat ``Λ(Δv / dv − k)`` of each pixel
    offset ``k = −half_width … half_width`` (``half_width`` static so the kernel shape
    is jit-friendly), then normalised to unit sum. This convolves the template, linearly
    interpolated between pixels, with ``G`` exactly. With ``M = (1 − ε) A + ε B`` the
    second antiderivative of ``G`` and ``u_k = k·dv / vsini``, tap ``k`` is proportional
    to ``M(u_{k+1}) − 2 M(u_k) + M(u_{k−1})``.

    The taps are twice continuously differentiable in vsini, so the model is as well, as
    the Gauss–Newton steps of the fit assume. Sampling ``G`` at ``u_k`` instead would
    switch taps ``±k`` on with an infinite slope as vsini passes ``k·dv``, since ``G``
    grows like ``√(1 − u²)`` from its edges, and a fit could stop on such a vsini. The
    hat broadens the profile by a variance of ``dv²/6`` (``(0.12 km/s)²`` on the
    0.3 km/s pixels of the model grid), small next to the instrument profile. A fitted
    vsini takes that broadening up and comes out low, by the same amount at every RV:
    for a 6300 K star at R = 85,000, by 0.0075 km/s at vsini = 3.7 km/s and by
    0.003 km/s at 7.1 km/s, roughly in inverse proportion to vsini. As
    vsini → 0 the kernel tends to the central tap alone. Taps beyond
    ``|k| = ⌈vsini / dv⌉`` are zero, so ``half_width`` must reach that for the whole
    profile.
    """
    k = jnp.arange(-half_width - 1, half_width + 2)
    u = (k * dv_kms) / jnp.maximum(vsini_kms, 1e-6)
    m = (1.0 - epsilon) * _disk_moment(u) + epsilon * _limb_moment(u)
    taps = m[2:] - 2.0 * m[1:-1] + m[:-2]
    return taps / jnp.sum(taps)


def apply_stellar(template, dv_kms, rv_kms, vsini_kms,
                  half_width: int, epsilon: float = 0.6):
    """Rotationally broaden and Doppler-shift the stellar template.

    The model grid is uniform in ``ln λ``, a step of ``dv_kms`` in velocity. So the
    rotation is a convolution with :func:`rotational_kernel`, and the velocity
    ``rv_kms`` moves every sample by the same ``s = c ln(1 + v/c) / dv_kms`` samples.
    Both act on the depth below the continuum, ``template − 1``, zero-padded, through
    one FFT of length ``N``:

    * The rotation multiplies the depth's transform by the kernel's
      (``half_width = 0``: no rotation).
    * ``s`` splits into the nearest whole number of samples and a fraction ``s_frac``
      (``|s_frac| ≤ ½``). The fraction multiplies the transform by
      ``exp(−2πi k s_frac / N)``, which delays every sine wave the samples are made
      of by ``s_frac`` samples; the whole number then moves the samples themselves.

    The samples describe one smooth spectrum, the only one through them with no
    detail finer than two samples, and the phase ramp shifts that spectrum exactly.
    The NewEra template is that smooth: it is sampled natively at about 0.1 km/s and
    its lines are several km/s wide, against the 0.3 km/s of the model grid. A learned
    template (``half_width = 0``), straight lines between nodes two samples apart, is
    shifted as the smooth spectrum through its samples.

    Linear interpolation between the two neighbouring samples, the shift used before,
    is exact only at whole samples. A fraction ``f`` of a sample past one, it made two
    errors:

    * It blurred the spectrum by a variance of ``f (1 − f) dv²``, up to
      ``(0.15 km/s)²`` at ``f = ½``. A fitted vsini took up the blur. For a 6300 K
      star at R = 85,000, vsini came out low by up to 0.005 km/s at 7.1 km/s and by up
      to 0.011 km/s at 3.7 km/s.
    * It moved the spectrum along a straight line from one whole-sample copy to the
      next, not along the curve a real shift follows, so the model's slope in the RV
      jumped at every whole sample. When the template did not match the star exactly,
      the jumps pulled the fitted RV away from whole samples. On the GHOST spectrum the
      pull reached 0.011 km/s (0.7σ).

    Both errors depended on where the RV put the shift within a sample. The phase ramp
    makes neither, and the model is smooth in the RV.

    Beyond its ends the template is continuum, depth 0.
    """
    n = template.shape[0]
    # Net shift on the log-uniform grid. Positive rv ⇒ redshift ⇒ each sample takes the
    # template from a bluer (lower-index) one.
    s = C_KMS * jnp.log1p(rv_kms / C_KMS) / dv_kms
    s_int = jnp.round(s)
    s_frac = s - s_int                        # in [−½, ½]; s_int carries no gradient

    # The broadened depth is n + 2·half_width long; a power of two above that leaves
    # zeros past it, into which the fraction of the shift moves it.
    size = 1 << (n + 2 * half_width).bit_length()
    k = jnp.arange(size // 2 + 1)
    spectrum = jnp.fft.rfft(template - 1.0, size) * jnp.exp(-2j * jnp.pi * s_frac * k / size)
    if half_width > 0:
        kernel = rotational_kernel(vsini_kms, dv_kms, half_width, epsilon)
        spectrum = spectrum * jnp.fft.rfft(kernel, size)
    # Sample j + half_width of the broadened, partly shifted depth is template sample j.
    full = jnp.fft.irfft(spectrum, size)
    idx = jnp.arange(n) + half_width - s_int.astype(jnp.int32)
    return 1.0 + jnp.take(full, idx, mode="fill", fill_value=0.0)
