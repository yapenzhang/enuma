"""The setup of the forward model: :func:`setup_model` turns the spectra and a
:class:`~enuma.config.FitConfig` into the model's context and configuration."""

import logging
import math
import os

import jax
import numpy as np
from scipy.interpolate import BSpline

from enuma.config import FitConfig
from enuma.constants import C_KMS, CM_PER_KM, FWHM_PER_SIGMA
from enuma.model.atmosphere import ReferenceAtmosphere, reference_atmosphere
from enuma.model.gdas import fetch_gdas_profile, read_gdas_profile
from enuma.model.lines import load_line_tables
from enuma.model.opacity import Opacities, load_opacities, mesh_splines, slice_opacities
from enuma.model.stellar import newera_template, rotation_half_width
from enuma.observation import ObsMetaData, Spectra
from enuma.priors import POLYNOMIAL_N_SIGMA
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext

__all__ = [
    "lsf_kernel",
    "on_pixels",
    "setup_model",
]

logger = logging.getLogger(__name__)

_CM_PER_M = 100.0
# The LSF kernel reaches this many σ of the LSF to each side at the prior's median R, and at
# least so many model-grid samples (±15 km/s).
_LSF_REACH = 7.0
_MIN_LSF_HALF_WIDTH = 50


def _order_geometry(model_wave: np.ndarray, obs_wave: np.ndarray, kernel_width: int,
                    shift_pix: float, *, fitted_wave: np.ndarray | None = None
                    ) -> tuple[int, dict]:
    """``(order_size, fields)``: the extent of every order on the model grid (samples), and
    the per-order fields of :class:`~enuma.state.ModelContext` by name.

    An order's chunk of the model grid reaches past its first and last pixel by half the
    LSF kernel, ``kernel_width`` samples wide, and by the largest expected wavelength shift,
    ``shift_pix`` pixels, with two more for the ends of the pixels. The star's Doppler shift
    needs no room here: it acts on the whole grid before the chunks are cut.

    The fitted wavelength shift and ln R model are functions of the detector's pixels: those
    of ``fitted_wave`` when ``obs_wave`` are other pixels than the fit's.
    """
    fitted_wave = obs_wave if fitted_wave is None else fitted_wave
    # The widest pixel at the ends of the orders, in samples.
    pixel = (max(np.diff(np.log(wave), axis=1)[:, [0, -1]].max()
                 for wave in (obs_wave, fitted_wave))
             / np.diff(np.log(model_wave)).mean())
    margin = kernel_width // 2 + math.ceil((shift_pix + 2) * pixel)
    first = np.searchsorted(model_wave, obs_wave[:, 0]) - margin
    last = np.searchsorted(model_wave, obs_wave[:, -1]) + margin
    # The longest order sets the extent of all; each chunk has its order in the middle, but
    # at the ends of the grid.
    order_size = min(int(np.max(last - first)), model_wave.size)
    order_start_idx = np.clip((first + last - order_size) // 2, 0,
                              model_wave.size - order_size).astype(np.int32)

    # Per-order model chunk and its midpoint reference. The model and obs grids are
    # both stored as offsets from this same reference so the resampler's coordinates
    # (edges, bin offsets, the cumulative integral's abscissa) stay near zero, where
    # rounding them costs the least.
    model_chunks = np.stack([model_wave[s: s + order_size] for s in order_start_idx])
    order_ref_wave = 0.5 * (model_chunks[:, 0] + model_chunks[:, -1])
    model_wave_off = model_chunks - order_ref_wave[:, None]
    obs_wave_off = obs_wave - order_ref_wave[:, None]

    # Per-order [-1, 1] coordinate for the wave-shift polynomial.
    mean = fitted_wave.mean(axis=1, keepdims=True)
    half = np.abs(fitted_wave - mean).max(axis=1, keepdims=True)
    obs_wave_norm = (obs_wave - mean) / half

    # The terms of the log-resolution model on each order's model chunk
    # (instrument.resolving_power): the order's own coordinate, as obs_wave_norm's, and
    # D = ln(λ / (dλ/dpix)) of its pixels, constant past its ends. The references are
    # the means of ln λ (where R₀ is quoted) and D over the observed pixels.
    disp = np.log(fitted_wave / np.abs(np.gradient(fitted_wave, axis=1)))
    res_disp = np.stack([np.interp(chunk, wave, d)
                         for chunk, wave, d in zip(model_chunks, fitted_wave, disp)])

    # The width of the detector's pixels, the unit of the wavelength shift.
    d = np.diff(fitted_wave, axis=1)
    d = np.concatenate([d, d[:, -1:]], axis=1)
    obs_d_wave = np.stack([np.interp(*order) for order in zip(obs_wave, fitted_wave, d)])

    return order_size, dict(
        order_start_idx=order_start_idx, obs_wave_norm=obs_wave_norm, obs_d_wave=obs_d_wave,
        model_wave_off=model_wave_off, obs_wave_off=obs_wave_off,
        res_x=(model_chunks - mean) / half, res_disp=res_disp,
        res_ref=np.array([np.log(fitted_wave).mean(), disp.mean()]))


def on_pixels(ctx: ModelContext, config: ModelConfig, obs_wave: np.ndarray
              ) -> tuple[ModelContext, ModelConfig]:
    """``(ctx, config)`` with the orders on the pixels of wavelengths ``obs_wave`` (nm),
    ``(O, P)``, such as those of another object in the slit, for the telluric transmission
    there (:func:`~enuma.model.forward.telluric_flux`): the wavelength shift and the LSF stay
    those of the pixels fitted, and so do the continuum's B-splines."""
    order_size, fields = _order_geometry(
        np.asarray(ctx.model_wave), obs_wave, config.lsf_kernel_width,
        config.priors.wave_shift.polynomial_bound(config.n_wave_coeffs),
        fitted_wave=np.asarray(ctx.obs_wave))
    fields.update(obs_wave=obs_wave, res_ref=ctx.res_ref)
    return ctx._replace(**jax.device_put(fields)), config._replace(order_size=order_size)


def lsf_kernel(fit_config: FitConfig, model_dv_kms: float) -> tuple[np.ndarray, int]:
    """``(kernel, width)`` of the LSF on a model grid of step ``model_dv_kms`` (km/s): the
    measured kernel of ``fit_config.lsf_kernel_file`` and its extent in samples or, for an
    analytic profile, a placeholder and the odd extent that ``priors.resolution`` asks for."""
    if fit_config.lsf_profile == "custom":
        kernel = _load_lsf_kernel(fit_config.lsf_kernel_file, model_dv_kms)
        return kernel, kernel.size
    sigma = C_KMS / (FWHM_PER_SIGMA * model_dv_kms * fit_config.priors.resolution.median)
    return np.zeros(1), 2 * max(_MIN_LSF_HALF_WIDTH, math.ceil(_LSF_REACH * sigma)) + 1


def _load_lsf_kernel(path: str, model_dv_kms: float) -> np.ndarray:
    """An empirical LSF from a text file, resampled onto the model grid.

    The file has two whitespace-separated columns, velocity offset (km/s) and amplitude
    (``#`` comment lines allowed). The model grid is uniform in velocity, of step
    ``model_dv_kms``, so the kernel maps onto whole model-grid offsets. The result is
    centred at zero offset, odd-length and normalised to unit sum.
    """
    raw = np.loadtxt(os.path.expanduser(path), comments="#")
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"LSF kernel file {path!r} must have two columns and multiple "
                         "rows (velocity[km/s], amplitude).")
    v_kms, amp = raw[np.argsort(raw[:, 0]), :2].T

    half = max(int(np.ceil(np.max(np.abs(v_kms)) / float(model_dv_kms))), 1)
    offsets = np.arange(-half, half + 1) * float(model_dv_kms)   # odd, centred at 0
    kernel = np.interp(offsets, v_kms, amp, left=0.0, right=0.0)

    total = kernel.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"LSF kernel from {path!r} sums to {total}; expected a "
                         "positive profile spanning the velocity grid.")
    return kernel / total


def _per_exposure_sites(fit_config: FitConfig) -> frozenset[str]:
    """The sites with one value per exposure in a night: the continuum always; the T and
    H2O profiles, the dry-species columns, the resolution and the wavelength solution as
    the ``*_per_exposure`` fields of ``fit_config`` say."""
    names = {"continuum_coeffs"}
    if fit_config.temperature_per_exposure:
        names.add("t_latent")
    if fit_config.h2o_per_exposure:
        names.add("h2o_latent")
    if fit_config.dry_vmr_per_exposure:
        names |= {f"{DRY_PREFIX}{s}" for s in fit_config.dry_species}
    if fit_config.resolution_per_exposure:
        names |= {"resolution_level", "resolution_coeffs"}
    if fit_config.wave_per_exposure:
        names.add("wave_coeffs")
    return frozenset(names)


def _own_atmosphere(meta: ObsMetaData, fit_config: FitConfig) -> ReferenceAtmosphere:
    """The reference atmosphere at the time and under the conditions of ``meta``, with the
    GDAS column of that time and the observatory unless one is given."""
    location = meta.location
    # The layer boundaries from the observatory up to z_top_km, packed by the power law near
    # the surface, where most of the absorbing mass sits.
    z_surface = location.height.to_value("m") * _CM_PER_M
    z_top = fit_config.z_top_km * CM_PER_KM
    s = np.linspace(0.0, 1.0, fit_config.n_layers + 1) ** fit_config.z_sampling_exponent
    z_boundaries = z_surface + s * (z_top - z_surface)

    gdas = None
    if fit_config.reference_profile_source == "gdas":
        path = fit_config.reference_profile_nc_path
        if path is None:
            if meta.mjd is None:
                raise ValueError("reference_profile_source='gdas' requires either "
                                 "reference_profile_nc_path or the observation's MJD and "
                                 "observatory.")
            path = fetch_gdas_profile(meta.mjd, location.lat.deg, location.lon.deg,
                                      cache_dir=fit_config.cache_dir)
        gdas = read_gdas_profile(path)
    return reference_atmosphere(fit_config.species, z_boundaries, meta, gdas=gdas)


def setup_model(data: Spectra, fit_config: FitConfig, *, opacities: Opacities | None = None,
                atmosphere: ReferenceAtmosphere | None = None
                ) -> tuple[ModelContext, ModelConfig]:
    """The context and configuration of the forward model for ``data``, the spectra of one
    exposure or of a night (``data.n_exp``), as ``fit_config`` sets it up.

    The reference atmosphere is that of the observatory, time and conditions of
    ``data.meta``, a night's median ones, unless ``atmosphere`` is given. A night's
    per-exposure terms (airmass, barycentric RV, line-of-sight winds) and the sites
    ``config.per_exposure`` names carry a leading ``(N,)`` axis. ``opacities`` are grids that
    several setups share (:func:`~enuma.model.opacity.load_opacities`); without them, the
    grids for ``data.wave`` are loaded. Everything but the grids and the line tables, which
    are put on the device as they are loaded, is computed with NumPy and put there at once at
    the end: run op by op, JAX would compile each operation on its first call.
    """
    obs_wave, meta, n_exp = data.wave, data.meta, data.n_exp
    if atmosphere is None and meta.location is None:
        raise ValueError(
            "Observatory location is unavailable. Set the observatory of the ObsMetaData "
            "(e.g. load_fits_spectra(..., observatory='paranal')) to a site name astropy can "
            "resolve, an EarthLocation, or (lat_deg, lon_deg, alt_m).")

    if opacities is None:
        opacities = load_opacities(fit_config.species, obs_wave,
                                   opacity_dir=fit_config.opacity_dir)
    else:
        opacities = slice_opacities(opacities, obs_wave)
    opacity_grids, opacity_mesh, model_wave = opacities
    missing = [s for s in fit_config.species if s not in opacity_grids]
    if missing:
        raise ValueError(f"Missing opacity grids for species: {missing}.")
    beyond = data.mask & ((obs_wave < model_wave[0]) | (obs_wave > model_wave[-1]))
    if beyond.any():
        orders = np.unique(np.nonzero(beyond)[-2])
        raise ValueError(
            f"Order {', '.join(map(str, orders))} reaches past the opacity grids, which cover "
            f"{model_wave[0]:.1f}-{model_wave[-1]:.1f} nm around these spectra: mask the pixels "
            "beyond (wave_mask_range of load_fits_spectra, or data.mask), or leave the order out.")

    if atmosphere is None:
        atmosphere = _own_atmosphere(meta.median(), fit_config)

    # The Cholesky factors S_a^½ of the GP priors of the T and H2O deviations. The model
    # perturbs T relatively, T = T_ref (1 + δ), but the prior's sigma is in kelvin (about
    # a GDAS analysis's error, nearly the same at every height), so δ has σ sigma / T_ref.
    z_km = atmosphere.z_centers / CM_PER_KM
    t_prior = fit_config.priors.temperature
    temp_prior_chol = t_prior.cholesky(z_km, sigma=t_prior.sigma / atmosphere.t_ref_centers)
    h2o_prior_chol = fit_config.priors.h2o.cholesky(z_km)

    # The velocity step of the model grid, which the opacity grids make uniform in velocity.
    model_dv_kms = float(np.median(np.diff(np.log(model_wave))) * C_KMS)

    # The extents of the kernels: static, so set by the priors, not by the fitted values.
    kernel, kernel_width = lsf_kernel(fit_config, model_dv_kms)
    vsini = fit_config.priors.vsini
    vsini_max = vsini.median * (math.exp(POLYNOMIAL_N_SIGMA * vsini.sigma)
                                if fit_config.fit_stellar_vsini else 1.0)
    order_size, order_fields = _order_geometry(
        model_wave, obs_wave, kernel_width,
        fit_config.priors.wave_shift.polynomial_bound(fit_config.n_wave_coeffs))

    # Continuum basis: clamped cubic B-splines on per-pixel x in [0, 1], one per weight
    # (FitConfig keeps continuum_n_nodes >= 4).
    knots = np.concatenate(([0.0] * 3, np.linspace(0.0, 1.0, fit_config.continuum_n_nodes - 2),
                            [1.0] * 3))
    cont_bspline_matrix = BSpline.design_matrix(
        np.linspace(0.0, 1.0, obs_wave.shape[1]), knots, 3).toarray()

    # The NewEra template of the star on the model grid; a placeholder without the star.
    stellar_template = np.zeros(1)
    if fit_config.stellar_enabled:
        # FitConfig checks this only for stellar_model="newera", not for a "gp"
        # configuration passed to setup_model directly.
        if fit_config.stellar_teff is None or fit_config.stellar_logg is None:
            raise ValueError("stellar_enabled=True requires stellar_teff and stellar_logg.")
        star_wave, star_flux = newera_template(
            fit_config.stellar_teff, fit_config.stellar_logg, fit_config.stellar_feh,
            fit_config.stellar_alpha, float(model_wave[0]), float(model_wave[-1]),
            cache_dir=fit_config.cache_dir)
        stellar_template = np.interp(model_wave, star_wave, star_flux, left=1.0, right=1.0)
        logger.info("Stellar template: PHOENIX NewEra Teff=%.0f logg=%.2f [M/H]=%.2f",
                    fit_config.stellar_teff, fit_config.stellar_logg, fit_config.stellar_feh)

    # The lines the fit may correct: those of the line tables on the model grid that are
    # strong enough; the lines with a width and a shift are computed in every layer. The
    # fit then keeps the corrections the data measure (enuma.inference.lines.select_lines).
    line_tables = None
    if fit_config.fit_line_strengths:
        # The species by sorted name, as the forward model stacks their columns.
        line_tables = load_line_tables(
            sorted(opacity_grids), model_wave, atmosphere.p_ref_centers, opacity_mesh,
            strength_tau_min=fit_config.line_strength_tau_min,
            shape_tau_min=(fit_config.line_width_tau_min
                           if fit_config.fit_line_widths or fit_config.fit_line_shifts
                           else None),
            priors=fit_config.priors, line_dir=fit_config.line_dir,
            opacity_dir=fit_config.opacity_dir)

    # The per-exposure terms. A night needs the airmass of every exposure; a single
    # exposure without one is taken at airmass 1. A night always carries its barycentric
    # RV: the learned template of fit_nights is shifted by it with stellar_enabled off.
    if meta.airmass is not None:
        airmass = np.atleast_1d(meta.airmass)
        if not np.all(np.isfinite(airmass)):
            raise ValueError(f"The airmass (ObsMetaData.airmass) must be finite; got {airmass}.")
    elif n_exp:
        raise ValueError("A night needs the airmass of every exposure "
                         "(ObsMetaData.airmass, shape (N,)).")
    else:
        logger.warning("No airmass in the observation metadata; using 1.0.")
        airmass = np.array([1.0])
    baryrv = (meta.barycentric_rv(n_exp=n_exp)
              if n_exp or fit_config.stellar_enabled else np.zeros_like(airmass))
    # Each layer's line-of-sight wind (km/s): zeros without wind_enabled, and calm air where
    # the GDAS column has no winds.
    no_wind = np.zeros_like(atmosphere.z_centers)
    wind_v_los = no_wind
    if fit_config.wind_enabled:
        u_ms, v_ms = (no_wind, no_wind) if atmosphere.winds is None else atmosphere.winds
        wind_v_los = meta.wind_los_kms(u_ms, v_ms, n_exp=n_exp)

    # Every array in float64 (the order starts int32), the velocity step a weakly typed
    # scalar, as a Python float put on the device.
    arrays = jax.device_put(dict(
        z_centers=atmosphere.z_centers,
        t_ref_centers=atmosphere.t_ref_centers,
        p_ref_centers=atmosphere.p_ref_centers,
        p_ref_boundaries=atmosphere.p_ref_boundaries,
        vmr_ref_centers=atmosphere.vmr_ref_centers,
        opacity_mesh=opacity_mesh,
        opacity_splines=mesh_splines(opacity_mesh),
        model_wave=model_wave,
        obs_wave=obs_wave,
        **order_fields,
        temp_basis=temp_prior_chol,
        h2o_basis=h2o_prior_chol,
        temp_prior_chol=temp_prior_chol,
        h2o_prior_chol=h2o_prior_chol,
        cont_bspline_matrix=cont_bspline_matrix,
        airmass=airmass,
        baryrv=baryrv,
        stellar_template=stellar_template,
        wind_v_los=wind_v_los,
        model_dv_kms=model_dv_kms,
        lsf_kernel=kernel,
    ))
    context = ModelContext(opacity_grids=opacity_grids, line_tables=line_tables, **arrays)
    config = ModelConfig(
        lsf_kernel_width=kernel_width,
        lsf_n_chunks=int(fit_config.lsf_n_chunks),
        order_size=order_size,
        n_wave_coeffs=int(fit_config.n_wave_coeffs),
        n_resolution_coeffs=int(fit_config.n_resolution_coeffs),
        priors=fit_config.priors,
        lsf_profile=fit_config.lsf_profile,
        stellar_enabled=bool(fit_config.stellar_enabled),
        stellar_rot_half_width=rotation_half_width(vsini_max, model_dv_kms),
        stellar_epsilon=float(fit_config.stellar_epsilon),
        wind_enabled=bool(fit_config.wind_enabled),
        n_exp=int(n_exp),
        per_exposure=_per_exposure_sites(fit_config) if n_exp else frozenset(),
    )
    return context, config
