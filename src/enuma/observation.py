"""The spectra to fit and their observation metadata: read from a FITS file or built by
hand, and prepared for a fit."""

import logging
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time

from enuma.constants import METRES_PER_KM, ZERO_CELSIUS_K

__all__ = [
    "ObsMetaData",
    "Spectra",
    "load_fits_spectra",
    "prepare_spectra",
]

logger = logging.getLogger(__name__)

# The ObsMetaData fields with one value per exposure, (N,) for a night.
_PER_EXPOSURE_FIELDS = ("mjd", "airmass", "baryrv", "iwv_mm", "rh_pct", "ambient_temp_k")


@dataclass(frozen=True, eq=False)
class ObsMetaData:
    """The observation parameters of one exposure or of N exposures.

    Every field but ``observatory``, ``ra`` and ``dec`` is per exposure: a float for one
    exposure, an ``(N,)`` array for N. Change a value with ``dataclasses.replace``, e.g.
    ``dataclasses.replace(meta, airmass=1.4)``.
    """

    #: An astropy site name (``EarthLocation.get_site_names()``, e.g. ``"paranal"``), an
    #: ``EarthLocation`` or ``(lat_deg, lon_deg, alt_m)``. Required: it sets the surface
    #: altitude of the model atmosphere, the barycentric RV and the GDAS column.
    observatory: str | EarthLocation | tuple[float, float, float] | None = None
    #: Target right ascension (ICRS, deg).
    ra: float | None = None
    #: Target declination (ICRS, deg).
    dec: float | None = None
    #: Observation time (MJD, UTC); it selects the GDAS profile and gives the barycentric RV.
    mjd: float | np.ndarray | None = None
    #: Airmass. A single exposure without one is fitted at airmass 1, with a warning.
    airmass: float | np.ndarray | None = None
    #: Barycentric RV term ``-v_bary`` (km/s); derived from ``ra``, ``dec``, ``mjd`` and
    #: the observatory when ``None``.
    baryrv: float | np.ndarray | None = None
    #: Integrated water vapour (IWV) above the observatory (mm), which the reference H2O
    #: profile is scaled to.
    iwv_mm: float | np.ndarray | None = None
    #: Relative humidity at the observatory (%), which scales the reference H2O profile when
    #: there is no IWV.
    rh_pct: float | np.ndarray | None = None
    #: Ambient temperature at the observatory (K); the reference temperature when ``None``.
    ambient_temp_k: float | np.ndarray | None = None

    def __post_init__(self):
        """Convert the fields to floats and float arrays."""
        for name in _PER_EXPOSURE_FIELDS:
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                object.__setattr__(self, name, float(value) if value.ndim == 0 else value)
        for name in ("ra", "dec"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))
        if isinstance(self.observatory, (tuple, list)) and len(self.observatory) != 3:
            raise ValueError("An observatory given by its coordinates is (lat_deg, lon_deg, "
                             f"alt_m); got {self.observatory}.")

    def exposure(self, i: int) -> "ObsMetaData":
        """The metadata of exposure ``i`` of a time series."""
        return replace(self, **{name: np.asarray(getattr(self, name))[i]
                                for name in _PER_EXPOSURE_FIELDS
                                if getattr(self, name) is not None})

    def median(self) -> "ObsMetaData":
        """The median metadata of a time series: the time and conditions its reference
        atmosphere is built for."""
        return replace(self, **{name: np.median(getattr(self, name))
                                for name in _PER_EXPOSURE_FIELDS
                                if getattr(self, name) is not None})

    @property
    def location(self) -> EarthLocation | None:
        """The observatory as an astropy ``EarthLocation``; ``None`` when it is not set or
        astropy cannot resolve its name (with a warning)."""
        observatory = self.observatory
        if observatory is None or isinstance(observatory, EarthLocation):
            return observatory
        if isinstance(observatory, (tuple, list)):
            lat, lon, alt = observatory
            return EarthLocation.from_geodetic(lon, lat, alt)
        try:
            return EarthLocation.of_site(str(observatory))
        except Exception as exc:
            logger.warning("Could not resolve observatory %r via astropy (%s); use a name "
                           "from EarthLocation.get_site_names(), an EarthLocation, or "
                           "(lat_deg, lon_deg, alt_m). Continuing without it.", observatory, exc)
            return None

    def _pointing(self) -> tuple[SkyCoord, Time, EarthLocation]:
        """The target, the time of each exposure and the observatory.

        Raises:
            ValueError: ``ra``, ``dec`` or ``mjd`` is missing, or the observatory is not set
                or cannot be resolved.
        """
        location = self.location
        if self.ra is None or self.dec is None or self.mjd is None or location is None:
            raise ValueError("missing target coordinates or time, or unresolved observatory "
                             f"{self.observatory!r}")
        target = SkyCoord(ra=self.ra * u.deg, dec=self.dec * u.deg, frame="icrs")
        time = Time(np.asarray(self.mjd, float), format="mjd", scale="utc")
        return target, time, location

    def barycentric_rv(self, *, n_exp: int = 0) -> np.ndarray:
        """The barycentric RV term ``-v_bary`` (km/s): ``baryrv`` when given, else derived
        from ``ra``, ``dec``, ``mjd`` and the observatory, else 0 (with a warning).

        A scalar for one exposure (``n_exp=0``), else ``(n_exp,)``. The star's net shift is
        ``baryrv + rv_systemic``.
        """
        if self.baryrv is not None:
            return np.asarray(self.baryrv)
        try:
            target, time, location = self._pointing()
            v_bary = target.radial_velocity_correction(
                "barycentric", obstime=time, location=location).to(u.km / u.s).value
        except Exception as exc:
            logger.warning("No barycentric correction (%s); the barycentric RV term is set "
                           "to 0.", exc)
            return np.zeros(int(n_exp)) if n_exp else np.zeros(())
        return np.asarray(-v_bary)

    def wind_los_kms(self, u_ms, v_ms, *, n_exp: int = 0) -> np.ndarray:
        """The line-of-sight velocity (km/s) of the horizontal wind of each layer.

        The winds ``u_ms`` (eastward) and ``v_ms`` (northward), ``(n_layers,)`` in m/s, are
        projected on the line of sight, ``v_los = sin(z) (u sin A + v cos A)``, with the
        target's azimuth ``A`` and zenith angle ``z`` at each exposure; positive away from
        the observer. ``(n_layers,)`` for one exposure (``n_exp=0``), else
        ``(n_exp, n_layers)``; zeros (with a warning) without ``ra``, ``dec``, ``mjd`` or a
        resolved observatory. The overall sign, which depends on the GDAS wind and azimuth
        conventions, is not yet verified.
        """
        u_ms = np.asarray(u_ms, dtype=float)
        v_ms = np.asarray(v_ms, dtype=float)
        try:
            target, time, location = self._pointing()
            altaz = target.transform_to(AltAz(obstime=time, location=location))
            az = np.atleast_1d(altaz.az.to_value(u.rad))
            zen = np.atleast_1d((np.pi / 2.0) - altaz.alt.to_value(u.rad))
        except Exception as exc:
            logger.warning("No AltAz transform (%s); the line-of-sight wind is set to 0.", exc)
            n_layers = u_ms.shape[0]
            return np.zeros((int(n_exp), n_layers)) if n_exp else np.zeros(n_layers)
        # (n_exp, n_layers): each exposure's geometry times each layer's wind, in km/s.
        v_los = (np.sin(zen)[:, None]
                 * (u_ms[None, :] * np.sin(az)[:, None] + v_ms[None, :] * np.cos(az)[:, None])
                 ) / METRES_PER_KM
        return v_los if n_exp else v_los[0]


@dataclass(frozen=True, eq=False)
class Spectra:
    """The spectra of one exposure or of N exposures, with their :class:`ObsMetaData`.

    The shapes of the arrays are checked against each other and against the per-exposure
    fields of ``meta``. Derive variants with ``dataclasses.replace``, e.g.
    ``dataclasses.replace(spectra, mask=mask)``.
    """

    #: Vacuum wavelength (nm) of each pixel, ``(O, P)`` for ``O`` orders of ``P`` pixels,
    #: shared by every exposure.
    wave: np.ndarray
    #: Flux, in any unit, ``(O, P)`` for one exposure or ``(N, O, P)`` for N.
    flux: np.ndarray
    #: Flux uncertainty, in the unit and of the shape of ``flux``.
    err: np.ndarray
    #: Where, when and what was observed, and the conditions at the observatory.
    meta: ObsMetaData
    #: ``True`` for the pixels to fit, of the shape of ``flux``; every pixel when ``None``.
    mask: np.ndarray | None = None

    def __post_init__(self):
        """Convert the arrays, and check that they and ``meta`` describe the same orders,
        pixels and exposures."""
        for name in ("wave", "flux", "err"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        wave, flux = self.wave.shape, self.flux.shape
        if len(wave) != 2 or len(flux) not in (2, 3) or flux[-2:] != wave:
            raise ValueError("wave must be (O, P), and flux (O, P) for one exposure or "
                             f"(N, O, P) for N; got wave {wave} and flux {flux}.")
        object.__setattr__(self, "mask", np.ones(flux, bool) if self.mask is None
                           else np.asarray(self.mask, dtype=bool))
        for name in ("err", "mask"):
            if getattr(self, name).shape != flux:
                raise ValueError(f"{name} {getattr(self, name).shape} must match flux {flux}.")
        if not isinstance(self.meta, ObsMetaData):
            raise TypeError(f"meta must be an ObsMetaData; got {type(self.meta).__name__}.")
        for name in _PER_EXPOSURE_FIELDS:
            value = getattr(self.meta, name)
            if value is None:
                continue
            if not self.n_exp and np.size(value) != 1:
                raise ValueError(f"meta.{name} must be a scalar value for one exposure; got "
                                 f"shape {np.shape(value)}.")
            if self.n_exp and np.shape(value) != (self.n_exp,):
                raise ValueError(f"meta.{name} {np.shape(value)} must be (N,) = "
                                 f"({self.n_exp},).")

    @property
    def n_exp(self) -> int:
        """The number of exposures of a time series; 0 for a single exposure."""
        return self.flux.shape[0] if self.flux.ndim == 3 else 0

    def exposure(self, i: int) -> "Spectra":
        """Exposure ``i`` of a time series, with its metadata, to fit it on its own."""
        if not self.n_exp:
            raise ValueError("These are the spectra of one exposure, not of a time series.")
        return replace(self, flux=self.flux[i], err=self.err[i], mask=self.mask[i],
                       meta=self.meta.exposure(i))

    def take_orders(self, order_idx) -> "Spectra":
        """The spectra of the orders at the indices ``order_idx`` (an array) only."""
        return replace(self, **{name: np.take(getattr(self, name), order_idx, axis=-2)
                                for name in ("wave", "flux", "err", "mask")})


def _header_mean(header, *keys) -> float | None:
    """The mean of the header cards ``keys`` (one card, or e.g. an ESO START/END pair) that
    hold a number; ``None`` when none does."""
    values = []
    for key in keys:
        try:
            values.append(float(header[key]))
        except (KeyError, TypeError, ValueError):    # missing, or e.g. '20:31:26.40'
            continue
    return sum(values) / len(values) if values else None


def _read_header_radec(header) -> tuple[float | None, float | None]:
    """The target's ``(ra, dec)`` (ICRS, deg) from the ``RA`` and ``DEC`` cards, or
    ``(None, None)``.

    Numeric cards are in degrees (ESO, e.g. ``RA = 95.077239``). String cards are
    sexagesimal, Dec in degrees and RA in hours unless the RA card's comment says degrees
    (Keck, e.g. ``'20:31:26.40'`` and ``'+39:56:20.0'``).
    """
    if "RA" not in header or "DEC" not in header:
        return None, None
    ra, dec = _header_mean(header, "RA"), _header_mean(header, "DEC")
    try:
        if ra is not None and dec is not None:
            target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        else:
            ra_unit = u.deg if "deg" in str(header.comments["RA"]).lower() else u.hourangle
            target = SkyCoord(ra=str(header["RA"]), dec=str(header["DEC"]),
                              unit=(ra_unit, u.deg), frame="icrs")
        return float(target.ra.deg), float(target.dec.deg)
    except Exception as exc:
        logger.warning("Could not parse RA/DEC (%r, %r): %s", header["RA"], header["DEC"], exc)
        return None, None


def load_fits_spectra(path: str | os.PathLike, *,
                      wave_range: tuple[float, float] | None = None,
                      wave_mask_range: Sequence[tuple[float, float]] | None = None,
                      ext_flux: int | str = "FLUX", ext_err: int | str = "FLUX_ERR",
                      ext_wave: int | str = "WAVE", **meta) -> Spectra:
    """Read the spectra of one exposure or of N exposures from a FITS file with ESO headers.

    The primary header gives the target (``RA``, ``DEC``), the conditions at the observatory
    (``ESO TEL AMBI``) and, for one exposure, its ``MJD-OBS`` and airmass. Extensions named
    after the per-exposure fields of :class:`ObsMetaData` (``MJD``, ``AIRMASS``, ``BARYRV``,
    ...), one value per exposure, take precedence over it; the times and airmasses of N
    exposures come only from them or from ``meta``.

    Args:
        path: the FITS file.
        wave_range: ``(min, max)`` (nm): only the orders that lie fully inside it are kept.
        wave_mask_range: ``(min, max)`` intervals (nm) to leave out of the fit: ``mask`` is
            ``False`` there.
        ext_flux, ext_err, ext_wave: the extensions (index or name) of the flux, its error
            and the wavelengths.
        **meta: :class:`ObsMetaData` fields that add to or override what the file records,
            e.g. ``observatory``, or ``airmass`` when the file lacks or misstates it.

    Returns:
        The :class:`Spectra`: ``wave`` ``(O, P)``, and ``flux``, ``err`` and ``mask``
        ``(O, P)`` for one exposure or ``(N, O, P)`` for N.
    """
    with fits.open(path) as hdul:
        header = hdul[0].header
        flux = np.asarray(hdul[ext_flux].data, dtype=float)
        wave = np.asarray(hdul[ext_wave].data, dtype=float)            # (O, P), shared
        err = np.asarray(hdul[ext_err].data, dtype=float)
        series = flux.ndim == 3

        ra, dec = _read_header_radec(header)
        ambient_temp_c = _header_mean(header, "HIERARCH ESO TEL AMBI TEMP")
        recorded = {
            "ra": ra,
            "dec": dec,
            "iwv_mm": _header_mean(header, "HIERARCH ESO TEL AMBI IWV START",
                                   "HIERARCH ESO TEL AMBI IWV END"),
            "rh_pct": _header_mean(header, "HIERARCH ESO TEL AMBI RHUM"),
            "ambient_temp_k": (None if ambient_temp_c is None
                               else ambient_temp_c + ZERO_CELSIUS_K),
        }
        if not series:    # one exposure: the ESO airmass START/END mean and MJD-OBS
            recorded["airmass"] = _header_mean(header, "HIERARCH ESO TEL AIRM START",
                                               "HIERARCH ESO TEL AIRM END")
            recorded["mjd"] = _header_mean(header, "MJD-OBS")

        # Extensions named after a per-exposure field (MJD, AIRMASS, BARYRV, ...), one
        # value per exposure (a single value for one exposure); they take precedence
        # over the header.
        extensions = {name: np.asarray(hdul[name].data, dtype=float).squeeze()
                      for name in _PER_EXPOSURE_FIELDS
                      if name in hdul and hdul[name].data is not None}
    if extensions:
        logger.info("Read %s from the extensions.", ", ".join(n.upper() for n in extensions))

    # The keywords override the file. In a series, a single value of a per-exposure
    # field (a header card, or a keyword) holds for every exposure.
    values = {**recorded, **extensions, **{k: v for k, v in meta.items() if v is not None}}
    if series:
        values.update({k: np.full(flux.shape[0], v) for k, v in values.items()
                       if k in _PER_EXPOSURE_FIELDS and v is not None and np.ndim(v) == 0})
    obs_meta = ObsMetaData(**values)
    if obs_meta.mjd is None:
        logger.warning("No MJD in the file; observation time unavailable.")

    # mask: False inside the wave_mask_range intervals, for every exposure.
    keep_px = np.ones(wave.shape, dtype=bool)
    for w_min, w_max in wave_mask_range or ():
        keep_px &= ~((wave >= w_min) & (wave <= w_max))
    spectra = Spectra(wave=wave, flux=flux, err=err, meta=obs_meta,
                      mask=np.broadcast_to(keep_px, flux.shape).copy())
    if wave_range is None:
        return spectra
    inside = (wave[:, 0] >= wave_range[0]) & (wave[:, -1] <= wave_range[1])
    if not inside.any():
        raise ValueError(f"No orders fully inside wave_range {wave_range} nm; widen it.")
    return spectra.take_orders(np.flatnonzero(inside))


def prepare_spectra(data: Spectra, *, min_err: float = 1e-10) -> Spectra:
    """Prepare the spectra, of one exposure or of N, for a fit.

    1. Mask the pixels whose flux or error is not finite, or whose error is not above
       ``min_err``, besides those ``data.mask`` leaves out.
    2. Normalise each order of each exposure, flux and error alike, by the 95th
       percentile of its valid flux, so that the continuum is about 1.
    3. Set a flux that is not finite to 0, and the error of an invalid pixel to ``inf``.

    Returns:
        New :class:`Spectra` with the same ``wave`` and ``meta``.
    """
    flux, err = data.flux, data.err
    valid = np.isfinite(flux) & np.isfinite(err) & (err > min_err)
    mask = valid & data.mask

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # an order with no valid pixel
        norm = np.nanquantile(np.where(valid, flux, np.nan), 0.95, axis=-1, keepdims=True)
    norm = np.where(norm > 0, norm, 1.0)

    n_orders = data.wave.shape[0]
    scope = f"{data.n_exp} exposures x {n_orders}" if data.n_exp else f"{n_orders}"
    n_masked = int(mask.size - mask.sum())
    logger.info("Prepared %s orders: %d of %d pixels (%.1f%%) masked.",
                scope, n_masked, mask.size, 100 * n_masked / mask.size)
    return replace(data, flux=np.where(np.isfinite(flux), flux / norm, 0.0),
                   err=np.where(valid, err / norm, np.inf), mask=mask)
