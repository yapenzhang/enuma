"""The PHOENIX-NewEra stellar template, fetched, cached and normalised at setup, and its
rotational broadening and Doppler shift, differentiable, at run time."""

import logging
import math
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from enuma._paths import cache_root, written_whole
from enuma.constants import C_KMS

__all__ = [
    "fetch_phoenix_spectrum",
    "normalize_template",
    "newera_template",
    "rotational_kernel",
    "apply_stellar",
]

logger = logging.getLogger(__name__)

# The Hamburg FDR records of the PHOENIX-NewEra HSR HDF5 files: _NEWERA_FDR_V3 for
# Teff >= _NEWERA_V3_MIN_TEFF, else _NEWERA_FDR, then the "additional" record.
_NEWERA_FDR = "https://www.fdr.uni-hamburg.de/record/16738/files/"
_NEWERA_FDR_V3 = "https://www.fdr.uni-hamburg.de/record/17670/files/"
_NEWERA_FDR_ADD = "https://www.fdr.uni-hamburg.de/record/17936/files/"
_NEWERA_SUFFIX = ".PHOENIX-NewEra-ACES-COND-2023.HSR.h5"
_NEWERA_V3_MIN_TEFF = 5000.0

# The node spacing of the NewEra grid (Teff 2300-12000 K, log g 0-6, [M/H] -4 to +0.5), to
# which a requested Teff, log g and [M/H] are snapped; [α/Fe] is used as given.
_TEFF_STEP = 100.0
_LOGG_STEP = 0.5
_FEH_STEP = 0.5

_NM_PER_ANGSTROM = 0.1
_ANGSTROM_PER_NM = 10.0
# The spectrum is fetched over the span asked for, widened by this fraction of it on
# either side.
_WAVE_PAD = 0.01


def _download(url: str, dest: Path) -> bool:
    """Download ``url`` to ``dest``; False when the server has no such file (HTTP 404)."""
    req = urllib.request.Request(url, headers={"User-Agent": "enuma"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, written_whole(dest) as part:
            with open(part, "wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 20)
            # urllib does not tell when the connection drops.
            size, expected = part.stat().st_size, resp.headers["Content-Length"]
            if expected is not None and size != int(expected):
                raise ConnectionError(f"The download of {url} stopped after {size} of "
                                      f"{expected} bytes; run the fit again.")
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def fetch_phoenix_spectrum(teff: float, logg: float, *, feh: float = 0.0, alpha: float = 0.0,
                           wave_min_nm: float | None = None, wave_max_nm: float | None = None,
                           cache_dir: str | None = None, force_refresh: bool = False
                           ) -> tuple[np.ndarray, np.ndarray]:
    """The PHOENIX-NewEra HSR spectrum of the grid node nearest ``(teff, logg, feh)``,
    downloaded once and cached, as ``(wave_nm, flux)``: vacuum wavelengths (nm) and F_λ
    (erg/s/cm²/cm), over ``wave_min_nm``–``wave_max_nm`` when both are given."""
    t = round(teff / _TEFF_STEP) * _TEFF_STEP
    g = round(logg / _LOGG_STEP) * _LOGG_STEP
    z = round(feh / _FEH_STEP) * _FEH_STEP
    if (t, g, z) != (teff, logg, feh):
        logger.info("Snapped stellar params to NewEra grid node: "
                    "Teff %.0f→%.0f, logg %.2f→%.2f, [M/H] %.2f→%.2f.",
                    teff, t, logg, g, feh, z)
    filename = f"lte{t:05.0f}{-g:.2f}" + (f"{z:+.1f}" if z != 0.0 else "-0.0")
    if alpha != 0.0:
        filename += f".alpha={alpha:+.1f}"
    filename += _NEWERA_SUFFIX
    dest = cache_root("phoenix-newera", cache_dir=cache_dir) / filename

    if not dest.exists() or force_refresh:
        primary = _NEWERA_FDR_V3 if t >= _NEWERA_V3_MIN_TEFF else _NEWERA_FDR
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
            lo = int(np.searchsorted(wl_ang, wave_min_nm * _ANGSTROM_PER_NM))
            hi = int(np.searchsorted(wl_ang, wave_max_nm * _ANGSTROM_PER_NM, side="right"))
            if lo >= hi:
                raise ValueError(
                    f"No NewEra coverage in {wave_min_nm}-{wave_max_nm} nm.")
            sl = slice(lo, hi)
        else:
            sl = slice(None)
        log_flux = spec["flux"][sl]                  # log10(F_lambda) [erg/s/cm²/cm]
        wave_nm = wl_ang[sl] * _NM_PER_ANGSTROM

    flux = np.power(10.0, log_flux)
    return wave_nm, flux


def normalize_template(wave_nm: np.ndarray, flux: np.ndarray, *, bin_size: float = 5.0,
                       percentile: float = 99.0) -> np.ndarray:
    """The flux over its continuum: the ``percentile`` of the flux in each of the segments
    about ``bin_size`` wide (in the unit of ``wave_nm``), interpolated linearly between the
    segments' centres; one percentile of all the flux when the segments would hold fewer
    than four samples."""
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


def newera_template(teff: float, logg: float, feh: float, alpha: float, wave_min: float,
                    wave_max: float, *, cache_dir: str | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """The continuum-normalised PHOENIX-NewEra spectrum of the star, ``(wave_nm, flux)``
    (:func:`fetch_phoenix_spectrum`, :func:`normalize_template`), over ``wave_min`` to
    ``wave_max`` (nm) widened by 1 % of that span on either side. Beyond its ends the star
    is continuum: interpolate it with ``left=1.0, right=1.0``."""
    pad = _WAVE_PAD * (wave_max - wave_min)
    wave_nm, flux = fetch_phoenix_spectrum(teff, logg, feh=feh, alpha=alpha,
                                           wave_min_nm=wave_min - pad,
                                           wave_max_nm=wave_max + pad, cache_dir=cache_dir)
    return wave_nm, normalize_template(wave_nm, flux)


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


def rotation_half_width(vsini_kms: float, dv_kms: float) -> int:
    """The half-width (samples of ``dv_kms``) of a rotation kernel that holds rotations up
    to ``vsini_kms``, at least 151 (±45 km/s on the opacity grids) and at most 1000 km/s,
    faster than any star: a wide prior would ask for a kernel that fills the memory."""
    return max(151, math.ceil(min(vsini_kms, 1000.0) / dv_kms) + 1)


def rotational_kernel(vsini_kms, dv_kms, *, half_width: int, epsilon: float) -> jnp.ndarray:
    """Gray's (2005) rotational broadening kernel, normalised to unit sum, on the sample
    offsets ``k = −half_width … half_width`` (static) of a grid of step ``dv_kms`` (km/s).

    The rotation profile with linear limb darkening ``ε`` is, in ``u = Δv / vsini``,
    ``G(u) ∝ 2(1 − ε)√(1 − u²) + (πε/2)(1 − u²)`` for ``|u| < 1``, 0 beyond. Tap
    ``k`` is ``G`` integrated over the linear-interpolation hat of offset ``k``, ∝
    ``M(u_{k+1}) − 2 M(u_k) + M(u_{k−1})`` with ``u_k = k dv / vsini`` and ``M`` the second
    antiderivative of ``G``: the kernel convolves the template, linear between samples, with
    ``G`` exactly, and its taps are twice continuously differentiable in vsini, where
    samples of ``G`` would switch on with an infinite slope. The hat adds a variance of
    ``dv²/6``, which a fitted vsini takes up. ``half_width`` must reach ``vsini / dv``.
    """
    k = jnp.arange(-half_width - 1, half_width + 2)
    u = (k * dv_kms) / jnp.maximum(vsini_kms, 1e-6)
    disk_term = (1.0 - epsilon) * _disk_moment(u)
    # B(u), the second antiderivative of the limb-darkening term's (π/2)(1 − u²), even in
    # u: (π/24) u²(6 − u²) inside, π|u|/3 − π/8 beyond.
    limb_moment = jnp.where(jnp.abs(u) < 1.0, (jnp.pi / 24.0) * u * u * (6.0 - u * u),
                            jnp.pi * jnp.abs(u) / 3.0 - jnp.pi / 8.0)
    m = disk_term + epsilon * limb_moment
    taps = m[2:] - 2.0 * m[1:-1] + m[:-2]
    return taps / jnp.sum(taps)


def apply_stellar(template, dv_kms, rv_kms, vsini_kms, *, half_width: int,
                  epsilon: float) -> jnp.ndarray:
    """The stellar template broadened by the rotation (:func:`rotational_kernel`; none for
    ``half_width = 0``) and Doppler-shifted by ``rv_kms``, on its grid uniform in ln λ of
    step ``dv_kms`` (km/s).

    Both act through one FFT of length ``N`` on the depth ``template − 1``, zero-padded:
    beyond its ends the template is continuum. The rotation multiplies the depth's
    transform by the kernel's. The RV moves every sample by ``s = c ln(1 + v/c) / dv_kms``
    samples: the nearest whole number of them moves the samples, and the fraction ``f``
    left (``|f| ≤ ½``) multiplies the transform by the phase ramp ``exp(−2πi k f / N)``,
    which shifts exactly the smooth spectrum through the samples (no detail finer than two
    samples), so that the model is smooth in the RV.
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
        kernel = rotational_kernel(vsini_kms, dv_kms, half_width=half_width, epsilon=epsilon)
        spectrum = spectrum * jnp.fft.rfft(kernel, size)
    # Sample j + half_width of the broadened, partly shifted depth is template sample j.
    full = jnp.fft.irfft(spectrum, size)
    idx = jnp.arange(n) + half_width - s_int.astype(jnp.int32)
    return 1.0 + jnp.take(full, idx, mode="fill", fill_value=0.0)
