import logging
from typing import NamedTuple, Optional, Tuple

import jax
import numpy as np

from enuma.config import FitConfig
from enuma.constants import C_KMS
from enuma.model.forward import LSF_PROFILE_CHOICES
from enuma.model.lines import load_line_tables
from enuma.model.opacity import get_opacities
from enuma.model.profile import (
    build_altitude_grid,
    build_profile_priors,
    build_reference_atmosphere,
    mean_pressure_centres,
)
from enuma.model.stellar import build_stellar_from_config
from enuma.observation import ObsMetaData
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext

__all__ = [
    "load_opacities",
    "opacities_for",
    "per_coefficient",
    "setup_model",
]

logger = logging.getLogger("enuma.model.setup")


class _OrderMeta(NamedTuple):
    """Per-order geometry for the jitted resampler (precomputed once)."""
    order_size: int
    order_start_idx: np.ndarray         # (n_orders,) model-grid start of each chunk
    order_d_wave: np.ndarray            # (n_orders,) representative model Δλ for LSF
    obs_wave_norm: np.ndarray           # (n_orders, n_pix) [-1, 1] wave-shift coord
    obs_d_wave: np.ndarray              # (n_orders, n_pix) exact per-pixel Δλ
    order_ref_wave: np.ndarray          # (n_orders,) per-order reference wavelength
    model_wave_off: np.ndarray          # (n_orders, order_size) model λ − ref
    obs_wave_off: np.ndarray            # (n_orders, n_pix) obs λ − ref


def _order_metadata(model_wave, obs_wave) -> _OrderMeta:
    """Per-order chunk size, start index, pixel spacing, and wavelength offsets.
    Precomputed once so the jitted forward model carries no searchsorted work.
    """
    model_wave_np = np.asarray(model_wave)
    obs_wave_np = np.asarray(obs_wave)

    obs_len = obs_wave_np[:, -1] - obs_wave_np[:, 0]
    obs_center = (obs_wave_np[:, -1] + obs_wave_np[:, 0]) / 2.0
    model_dwave = np.interp(obs_center, model_wave_np[:-1], np.diff(model_wave_np))
    order_size = int((obs_len / model_dwave).max() * 1.2)

    max_start = max(model_wave_np.shape[0] - order_size, 0)
    order_start_idx = np.clip(
        np.searchsorted(model_wave_np, obs_wave_np[:, 0] - 1.0), 0, max_start,
    ).astype(np.int32)

    order_d_wave = np.array([
        np.median(np.diff(model_wave_np[s: s + order_size])) for s in order_start_idx
    ])

    # Per-order model chunk and its midpoint reference. The model and obs grids are
    # both stored as offsets from this same reference so the resampler's coordinates
    # (edges, bin offsets, the cumulative integral's abscissa) stay near zero, where
    # rounding them costs the least.
    model_chunks = np.stack([model_wave_np[s: s + order_size] for s in order_start_idx])
    order_ref_wave = 0.5 * (model_chunks[:, 0] + model_chunks[:, -1])
    model_wave_off = model_chunks - order_ref_wave[:, None]
    obs_wave_off = obs_wave_np - order_ref_wave[:, None]

    # Per-order [-1, 1] coordinate for the wave-shift polynomial.
    obs_centered = obs_wave_np - obs_wave_np.mean(axis=1, keepdims=True)
    obs_wave_norm = obs_centered / np.abs(obs_centered).max(axis=1, keepdims=True)

    d = np.diff(obs_wave_np, axis=1)
    obs_d_wave = np.concatenate([d, d[:, -1:]], axis=1)

    return _OrderMeta(
        order_size=order_size,
        order_start_idx=order_start_idx,
        order_d_wave=order_d_wave,
        obs_wave_norm=obs_wave_norm,
        obs_d_wave=obs_d_wave,
        order_ref_wave=order_ref_wave,
        model_wave_off=model_wave_off,
        obs_wave_off=obs_wave_off,
    )


def per_coefficient(widths, n: int) -> Tuple[float, ...]:
    """Prior widths of an ``n``-coefficient polynomial in coefficient order (highest
    degree first, as ``jnp.polyval``), from ``widths`` given per degree from the
    constant up, with the last value repeated."""
    return tuple(float(widths[min(k, len(widths) - 1)]) for k in reversed(range(n)))


def _opacity_wave_range(obs_wave) -> Tuple[float, float]:
    """Padded (min, max) wavelength span to load opacities over."""
    OPACITY_WAVE_PAD_FRAC = 0.01
    return (float(obs_wave[0, 0]) * (1.0 - OPACITY_WAVE_PAD_FRAC),
            float(obs_wave[-1, -1]) * (1.0 + OPACITY_WAVE_PAD_FRAC))


def load_opacities(fit_config: FitConfig, *obs_waves) -> Tuple[dict, np.ndarray]:
    """The opacity grids over the padded span of an observed wavelength grid, or of
    several, such as the nights of :func:`~enuma.inference.fit.fit_nights`, which
    then share one set."""
    lo, hi = zip(*(_opacity_wave_range(w) for w in obs_waves))
    return get_opacities(list(fit_config.species), (min(lo), max(hi)),
                         opacity_dir=fit_config.opacity_dir)


def _slice_opacities(opacities: Tuple[dict, np.ndarray],
                     wave_range: Tuple[float, float]) -> Tuple[dict, np.ndarray]:
    """Slice prebuilt opacity grids (from :func:`load_opacities`) to ``wave_range``.
    """
    full_grids, full_wave = opacities
    w_lo, w_hi = wave_range
    i0 = int(np.searchsorted(full_wave, w_lo))
    i1 = int(np.searchsorted(full_wave, w_hi, side="right"))
    if i0 >= i1:
        raise ValueError(f"No prebuilt opacity data in range {w_lo:.3f}-{w_hi:.3f} nm.")
    sub_wave = full_wave[i0:i1]
    sub_grids = {s: (g[..., i0:i1], info) for s, (g, info) in full_grids.items()}
    return sub_grids, sub_wave


def opacities_for(opacities: Tuple[dict, np.ndarray], obs_wave) -> Tuple[dict, np.ndarray]:
    """The grids of :func:`load_opacities` over the padded span of ``obs_wave``, the
    model grid of :func:`setup_model`."""
    return _slice_opacities(opacities, _opacity_wave_range(obs_wave))


def _bspline_basis(x, knots, degree: int) -> np.ndarray:
    """The B-spline basis of ``degree`` on ``knots`` at the points ``x``, ``(len(x),
    len(knots) - degree - 1)``, by the Cox-de Boor recursion: what
    ``scipy.interpolate.BSpline.design_matrix`` gives, without importing scipy's
    interpolate package."""
    t, x = np.asarray(knots, float), np.asarray(x, float)
    # Degree 0: the knot span holding each point; the last point closes the last non-empty span.
    basis = ((t[:-1] <= x[:, None]) & (x[:, None] < t[1:])).astype(float)
    basis[x == t[-1], np.flatnonzero(t[:-1] < t[1:])[-1]] = 1.0
    for k in range(1, degree + 1):
        left, right = t[k:-1] - t[:-k - 1], t[k + 1:] - t[1:-k]
        a = np.divide(x[:, None] - t[:-k - 1], left, out=np.zeros((x.size, left.size)), where=left > 0)
        b = np.divide(t[k + 1:] - x[:, None], right, out=np.zeros((x.size, right.size)), where=right > 0)
        basis = a * basis[:, :-1] + b * basis[:, 1:]
    return basis


def _load_lsf_kernel(path: str, model_dv_kms: float) -> np.ndarray:
    """Load an empirical LSF from a text file and resample it onto the model grid.

    The file is two whitespace-separated columns — velocity offset (km/s) and kernel
    amplitude (``#`` comment lines allowed). Velocity is the instrument-natural,
    wavelength-independent unit, and the model grid is uniform in velocity
    (``model_dv_kms``), so the kernel maps onto integer model-grid offsets exactly.
    The result is centred at zero offset, odd-length, and normalised to unit sum.
    """
    raw = np.loadtxt(path, comments="#")
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"LSF kernel file {path!r} must have two columns and multiple "
                         "rows (velocity[km/s], amplitude).")
    v_kms, amp = raw[:, 0], raw[:, 1]
    order = np.argsort(v_kms)
    v_kms, amp = v_kms[order], amp[order]

    half = max(int(np.ceil(np.max(np.abs(v_kms)) / float(model_dv_kms))), 1)
    offsets = np.arange(-half, half + 1) * float(model_dv_kms)   # odd, centred at 0
    kernel = np.interp(offsets, v_kms, amp, left=0.0, right=0.0)

    total = kernel.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"LSF kernel from {path!r} sums to {total}; expected a "
                         "positive profile spanning the velocity grid.")
    return kernel / total


def _airmass(obs_meta: ObsMetaData, n_exp: int) -> np.ndarray:
    """The context's airmass: ``(N,)`` for a night, which needs one per exposure;
    ``(1,)`` for a single exposure, 1.0 (with a warning) when unknown."""
    if n_exp:
        if obs_meta.airmass is None:
            raise ValueError("A night needs the airmass of every exposure "
                             "(ObsMetaData.airmass, shape (N,)).")
        return np.asarray(obs_meta.airmass)
    if obs_meta.airmass is None:
        logger.warning("No airmass in the observation metadata; using 1.0.")
        return np.array([1.0])
    return np.array([float(obs_meta.airmass)])


def _per_exposure_sites(fit_config: FitConfig) -> frozenset:
    """The sites with one value per exposure in a night: the continuum always; the T and
    H2O profiles, the dry-species columns, the resolution and the wavelength solution as
    the ``*_per_exposure`` knobs of ``fit_config`` say."""
    fc = fit_config
    names = {"continuum_coeffs"}
    if fc.temperature_per_exposure:
        names.add("t_latent")
    if fc.h2o_per_exposure:
        names.add("h2o_latent")
    if fc.dry_vmr_per_exposure:
        names |= {f"{DRY_PREFIX}{s}" for s in fc.species if s != "h2o"}
    if fc.resolution_per_exposure:
        names.add("resolution_coeffs")
    if fc.wave_per_exposure:
        names.add("wave_coeffs")
    return frozenset(names)


def setup_model(fit_config: FitConfig, obs_wave, obs_meta: ObsMetaData, *,
                n_exp: int = 0, opacities: Optional[Tuple[dict, np.ndarray]] = None,
                ) -> Tuple[ModelContext, ModelConfig]:
    """Build the (context, config) pair consumed by ``forward_model``, for a single
    exposure (``n_exp=0``) or a night of ``n_exp`` exposures on the ``obs_wave`` grid.

    The reference atmosphere is that of the site, time and conditions of
    ``obs_meta``. The per-exposure terms (airmass, barycentric RV, line-of-sight winds)
    carry a leading ``(N,)`` axis for a night, as do the parameters
    ``config.per_exposure`` names (the ``*_per_exposure`` knobs of ``fit_config``).
    ``opacities`` are grids from :func:`load_opacities` that several setups share,
    sliced to ``obs_wave``; without them, the grids for ``obs_wave`` are loaded.

    Everything is computed with NumPy (the reference atmosphere in float64) and put on
    the device at once at the end: run op by op, JAX would compile each operation on
    its first call.
    """
    fc = fit_config
    if fc.lsf_profile not in LSF_PROFILE_CHOICES:
        raise ValueError(f"Unknown lsf_profile {fc.lsf_profile!r}. Choices: {LSF_PROFILE_CHOICES}.")
    if fc.wind_enabled and fc.reference_profile_source != "gdas":
        raise ValueError("wind_enabled=True requires reference_profile_source='gdas' "
                         "(winds are read from the GDAS analysis).")
    site = obs_meta.site()
    if site is None:
        raise ValueError(
            "Observatory location is unavailable. Set the observatory of the ObsMetaData "
            "(e.g. load_fits_spectra(..., observatory='paranal')) to a site name astropy can "
            "resolve, an EarthLocation, or (lat_deg, lon_deg, alt_m).")

    obs_wave = np.asarray(obs_wave)
    if opacities is None:
        opacity_grids, model_wave = load_opacities(fc, obs_wave)
    else:
        opacity_grids, model_wave = opacities_for(opacities, obs_wave)
    missing = [s for s in fc.species if s not in opacity_grids]
    if missing:
        raise ValueError(f"Missing opacity grids for species: {missing}.")

    meta = _order_metadata(model_wave, obs_wave)
    order_size = meta.order_size

    z_boundaries = build_altitude_grid(fc, site.alt_m)
    z_centers = mean_pressure_centres(fc, z_boundaries, obs_meta)
    t_ref_centers, p_ref_centers, p_ref_boundaries, vmr_ref_centers, winds = build_reference_atmosphere(
        fc, z_centers, z_boundaries, obs_meta)
    temp_prior_chol, h2o_prior_chol = build_profile_priors(fc, z_centers, t_ref_centers)

    # Model grid velocity step (the opacity grid is uniform in velocity) and the
    # GDAS winds on the layer grid (zeros when winds are unavailable).
    model_dv_kms = float(np.median(np.diff(np.log(model_wave))) * C_KMS)
    wind_u_centers, wind_v_centers = (
        winds if winds is not None else (np.zeros_like(z_centers), np.zeros_like(z_centers)))

    # Empirical LSF: resample the measured kernel onto the (velocity-uniform) model
    # grid once; the analytic profiles leave the sentinel in place.
    lsf_kernel = (_load_lsf_kernel(fc.lsf_kernel_file, model_dv_kms)
                  if fc.lsf_profile == "custom" else np.zeros(1))

    # Continuum basis: clamped cubic B-splines on per-pixel x in [0, 1], one per weight
    # (FitConfig keeps continuum_n_nodes >= 4).
    knots = np.concatenate(([0.0] * 3, np.linspace(0.0, 1.0, fc.continuum_n_nodes - 2), [1.0] * 3))
    cont_bspline_matrix = _bspline_basis(np.linspace(0.0, 1.0, obs_wave.shape[1]), knots, 3)

    stellar_template = build_stellar_from_config(fc, model_wave, fc.cache_dir)

    # The lines the fit may correct: those of the line tables on the model grid that are
    # strong enough; the lines with a width and a shift are computed in every layer. The
    # fit then keeps the corrections the data measure (enuma.inference.lines.select_lines).
    line_tables = None
    if fc.line_corrections:
        # The species by sorted name, as forward._optical_depth stacks their columns.
        line_tables = load_line_tables(
            sorted(opacity_grids), model_wave, p_ref_centers,
            strength_tau_min=fc.line_strength_tau_min,
            shape_tau_min=(fc.line_width_tau_min
                           if fc.fit_line_widths or fc.fit_line_shifts else None),
            prior_scale=fc.line_prior_scale, line_dir=fc.line_dir, opacity_dir=fc.opacity_dir)

    # The per-exposure terms. A night always carries its barycentric RV: the learned
    # template of fit_nights is shifted by it with stellar_enabled off.
    airmass = _airmass(obs_meta, n_exp)
    baryrv = (obs_meta.barycentric_rv(n_exp)
              if n_exp or fc.stellar_enabled else np.zeros_like(airmass))
    wind_v_los = (obs_meta.wind_los_kms(wind_u_centers, wind_v_centers, n_exp)
                  if fc.wind_enabled else np.zeros_like(z_centers))

    # Every array in float64 (the order starts int32, the opacity grids float32), the
    # velocity step a weakly typed scalar, as a Python float put on the device.
    context = ModelContext(opacity_grids=opacity_grids, line_tables=line_tables, **jax.device_put(dict(
        z_boundaries=z_boundaries,
        z_centers=z_centers,
        t_ref_centers=t_ref_centers,
        p_ref_centers=p_ref_centers,
        p_ref_boundaries=p_ref_boundaries,
        vmr_ref_centers=vmr_ref_centers,
        model_wave=model_wave,
        obs_wave=obs_wave,
        obs_wave_norm=meta.obs_wave_norm,
        obs_d_wave=meta.obs_d_wave,
        order_start_idx=np.asarray(meta.order_start_idx, dtype=np.int32),
        order_d_wave=meta.order_d_wave,
        order_ref_wave=meta.order_ref_wave,
        model_wave_off=meta.model_wave_off,
        obs_wave_off=meta.obs_wave_off,
        temp_basis=temp_prior_chol,
        h2o_basis=h2o_prior_chol,
        temp_latent_sd=np.ones(temp_prior_chol.shape[1]),
        h2o_latent_sd=np.ones(h2o_prior_chol.shape[1]),
        temp_prior_chol=temp_prior_chol,
        h2o_prior_chol=h2o_prior_chol,
        cont_bspline_matrix=cont_bspline_matrix,
        airmass=airmass,
        baryrv=baryrv,
        stellar_template=stellar_template,
        wind_u_centers=wind_u_centers,
        wind_v_centers=wind_v_centers,
        wind_v_los=wind_v_los,
        model_dv_kms=model_dv_kms,
        lsf_kernel=lsf_kernel,
    )))
    config = ModelConfig(
        lsf_kernel_width=int(fc.lsf_kernel_width),
        lsf_n_chunks=int(fc.lsf_n_chunks),
        order_size=order_size,
        n_resolution_coeffs=int(fc.n_resolution_coeffs),
        n_wave_coeffs=int(fc.n_wave_coeffs),
        resolution_init=float(fc.resolution),
        wave_prior_pix=per_coefficient(fc.wave_prior_pix, fc.n_wave_coeffs),
        resolution_prior=per_coefficient(fc.resolution_prior, fc.n_resolution_coeffs),
        lsf_profile=fc.lsf_profile.lower(),
        lsf_voigt_gamma_ratio=float(fc.lsf_voigt_gamma_ratio),
        stellar_enabled=bool(fc.stellar_enabled),
        stellar_rot_half_width=int(fc.stellar_rot_half_width),
        stellar_epsilon=float(fc.stellar_epsilon),
        stellar_rv_init=float(fc.rv_kms) if fc.stellar_enabled else 0.0,
        stellar_vsini_init=float(fc.vsini),
        wind_enabled=bool(fc.wind_enabled),
        line_corrections=line_tables is not None,
        n_exp=int(n_exp),
        per_exposure=_per_exposure_sites(fc) if n_exp else frozenset(),
    )
    return context, config
