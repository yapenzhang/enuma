"""
Observation metadata and spectra classes.
"""
import dataclasses
import logging
import os
import warnings
from typing import NamedTuple, Optional, Sequence, Tuple, Union

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time

__all__ = [
    "ObsMetaData",
    "Spectra",
    "SiteLocation",
    "get_observatory",
    "load_fits_spectra",
    "prepare_spectra",
]

logger = logging.getLogger("enuma.observation")

class SiteLocation(NamedTuple):
    """Geodetic location of the observatory (:meth:`ObsMetaData.site`)."""
    #: Latitude (deg) of the observatory.
    lat_deg: float
    #: Longitude (deg) of the observatory.
    lon_deg: float
    #: Altitude (m) of the observatory.
    alt_m: float


def get_observatory(observatory) -> Optional[EarthLocation]:
    """An observatory as an astropy ``EarthLocation``.

    Args:
        ``observatory``: a site name astropy can resolve (see ``EarthLocation.get_site_names()``), 
        an ``EarthLocation``, or ``(lat_deg, lon_deg, alt_m)``.
    """
    if observatory is None:
        return None
    if isinstance(observatory, EarthLocation):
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


#: The :class:`ObsMetaData` fields with one value per exposure: ``(N,)`` for a night.
PER_EXPOSURE_FIELDS = ("mjd", "airmass", "baryrv", "iwv_mm", "rh_pct", "ambient_temp_k")

@dataclasses.dataclass(frozen=True, eq=False)
class ObsMetaData:
    """The observation parameters of one exposure or N exposures.

    Every field but ``observatory``, ``ra`` and ``dec`` is per exposure: an ``(N,)`` array.
    The reference atmosphere of a time-series is built for its :meth:`median` values. 
    Change values with ``dataclasses.replace``, e.g. to correct a header value: 
    ``dataclasses.replace(meta, airmass=1.4)``.
    """

    #: Observatory: an astropy site name (``EarthLocation.get_site_names()``, e.g.
    #: ``"paranal"``, ``"keck"``), an ``EarthLocation``, or ``(lat_deg, lon_deg,
    #: alt_m)`` when astropy cannot resolve the site (e.g. offline). Required: it sets
    #: the surface altitude of the model atmosphere, the barycentric RV, and the
    #: location of the GDAS atmospheric profile.
    observatory: object = None
    #: Target right ascension (ICRS, deg).
    ra: Optional[float] = None
    #: Target declination (ICRS, deg).
    dec: Optional[float] = None
    #: Observation time (MJD, UTC). It selects the GDAS profile and gives the barycentric RV.
    mjd: object = None
    #: Airmass. A single exposure without one is fitted at airmass 1, with a warning.
    airmass: object = None
    #: Barycentric RV term ``-v_bary`` (km/s); when ``None``, it is derived from
    #: ``ra``, ``dec``, ``mjd`` and the observatory.
    baryrv: object = None
    #: Integrated water vapour (IWV) at the site (mm), which the reference H2O
    #: profile is scaled to.
    iwv_mm: object = None
    #: Relative humidity at the site (%). It scales the reference H2O profile 
    #: in the absence of IWV.
    rh_pct: object = None
    #: Ambient temperature at the site (K); if ``None``, the reference temperature is used.
    ambient_temp_k: object = None

    def __post_init__(self):
        """Convert the fields to float arrays."""
        _set = object.__setattr__
        for name in PER_EXPOSURE_FIELDS:
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                _set(self, name, float(value) if value.ndim == 0 else value)
        for name in ["ra", "dec"]:
            value = getattr(self, name)
            if value is not None:
                _set(self, name, float(value))
        if isinstance(self.observatory, (tuple, list)) and len(self.observatory) != 3:
            raise ValueError("An observatory given by its coordinates is (lat_deg, lon_deg, "
                             f"alt_m); got {self.observatory}.")

    def exposure(self, i: int) -> "ObsMetaData":
        """The metadata of exposure ``i`` of a time-series."""
        return dataclasses.replace(self, **{name: np.asarray(getattr(self, name))[i]
                                            for name in PER_EXPOSURE_FIELDS
                                            if getattr(self, name) is not None})

    def median(self) -> "ObsMetaData":
        """The median metadata over the time-series: the time and conditions the reference
        atmosphere is built for."""
        return dataclasses.replace(self, **{name: np.median(getattr(self, name))
                                            for name in PER_EXPOSURE_FIELDS
                                            if getattr(self, name) is not None})

    def site(self) -> Optional[SiteLocation]:
        """The geodetic location of the observatory; ``None`` when it is not set or
        astropy cannot resolve it."""
        loc = get_observatory(self.observatory)
        if loc is None:
            return None
        return SiteLocation(lat_deg=float(loc.lat.to_value("deg")),
                            lon_deg=float(loc.lon.to_value("deg")),
                            alt_m=float(loc.height.to_value("m")))

    def barycentric_rv(self, n_exp: int = 0) -> np.ndarray:
        """The barycentric RV term ``-v_bary`` (km/s): ``baryrv`` when given, else
        derived from ``ra``, ``dec``, ``mjd`` and the observatory, else zero (with a
        warning). A scalar for a single exposure (``n_exp=0``), else ``(n_exp,)``. 
        The net stellar shift is ``baryrv + rv_systemic``.
        """
        if self.baryrv is not None:
            return np.asarray(self.baryrv)
        zero = np.zeros(()) if not n_exp else np.zeros(int(n_exp))
        loc = get_observatory(self.observatory)
        if self.ra is None or self.dec is None or self.mjd is None or loc is None:
            logger.warning("Missing target coords/time or unresolved observatory %r; "
                           "barycentric RV term set to 0.", self.observatory)
            return zero
        try:
            sc = SkyCoord(ra=self.ra * u.deg, dec=self.dec * u.deg, frame="icrs")
            t = Time(np.asarray(self.mjd, float), format="mjd", scale="utc")
            vbary = sc.radial_velocity_correction(
                "barycentric", obstime=t, location=loc).to(u.km / u.s).value
        except Exception as exc:
            logger.warning("Barycentric correction failed (%s); barycentric RV term set to 0.", exc)
            return zero
        return np.asarray(-vbary)

    def wind_los_kms(self, u_centers, v_centers, n_exp: int = 0) -> np.ndarray:
        """Per-layer line-of-sight wind velocity (km/s) from horizontal GDAS winds.

        Projects (u eastward, v northward) winds (m/s) onto the line of sight,
        ``v_los = sin(z)·(u·sin A + v·cos A)``, with azimuth ``A`` and zenith angle
        ``z`` from an astropy AltAz transform of the target at the observation
        time(s). Positive = motion away from the observer (redshift). Shape
        ``(n_layers,)`` for a single exposure (``n_exp=0``), else ``(n_exp,
        n_layers)``. Zeros without ``ra``, ``dec``, ``mjd`` or a resolved
        observatory.

        NOTE: the overall sign depends on the GDAS wind / azimuth conventions and is
        not yet verified (cf. the systemic-RV sign).
        """
        u_ms = np.asarray(u_centers, dtype=float)
        v_ms = np.asarray(v_centers, dtype=float)
        n_layers = u_ms.shape[0]
        zero = np.zeros(n_layers) if not n_exp else np.zeros((int(n_exp), n_layers))
        loc = get_observatory(self.observatory)
        if self.ra is None or self.dec is None or self.mjd is None or loc is None:
            logger.warning("Missing target coords/time or unresolved observatory %r; "
                           "wind LOS set to 0.", self.observatory)
            return zero
        try:
            sc = SkyCoord(ra=self.ra * u.deg, dec=self.dec * u.deg, frame="icrs")
            t = Time(np.asarray(self.mjd, float), format="mjd", scale="utc")
            altaz = sc.transform_to(AltAz(obstime=t, location=loc))
            az = np.atleast_1d(altaz.az.to_value(u.rad))
            zen = np.atleast_1d((np.pi / 2.0) - altaz.alt.to_value(u.rad))
        except Exception as exc:
            logger.warning("AltAz transform failed (%s); wind LOS set to 0.", exc)
            return zero

        # (n_exp, n_layers): per-exposure geometry × per-layer winds, m/s → km/s.
        v_los = (np.sin(zen)[:, None]
                 * (u_ms[None, :] * np.sin(az)[:, None] + v_ms[None, :] * np.cos(az)[:, None])
                 ) / 1000.0
        return v_los if n_exp else v_los[0]


@dataclasses.dataclass(frozen=True, eq=False)
class Spectra:
    """The spectra of one exposure or of ``N`` exposures, with their :class:`ObsMetaData`.
    ``wave``, ``flux`` and ``err`` are float arrays and ``mask`` a bool
    array, and their shapes are checked against each other and against the
    per-exposure fields of ``meta``. Derive variants with ``dataclasses.replace``, e.g.
    ``dataclasses.replace(spectra, mask=mask)``.
    """

    #: Wavelength (nm, vacuum) of each pixel, ``(O, P)``, shared by every exposure.
    #: ``O`` is the number of orders and ``P`` the number of pixels per order. 
    wave: np.ndarray
    #: Flux, in any units: ``(O, P)`` for one exposure, ``(N, O, P)`` for a time-series.
    flux: np.ndarray
    #: Flux uncertainty, on the scale and of the shape of ``flux``.
    err: np.ndarray
    #: Where, when and what was observed, and the conditions at the site.
    meta: ObsMetaData
    #: ``True`` for the pixels to fit, of the shape of ``flux``; every pixel when ``None``.
    mask: Optional[np.ndarray] = None

    def __post_init__(self):
        """Convert the arrays in place, and check that they and ``meta`` describe the same
        orders, pixels and exposures."""
        _set = object.__setattr__
        for name in ("wave", "flux", "err"):
            _set(self, name, np.asarray(getattr(self, name), dtype=float))
        wave, flux = self.wave.shape, self.flux.shape
        if len(wave) != 2 or len(flux) not in (2, 3) or flux[-2:] != wave:
            raise ValueError("wave must be (O, P), and flux (O, P) for one exposure or "
                             f"(N, O, P) for N; got wave {wave} and flux {flux}.")
        _set(self, "mask", np.ones(flux, bool) if self.mask is None
             else np.asarray(self.mask, dtype=bool))
        for name in ("err", "mask"):
            if getattr(self, name).shape != flux:
                raise ValueError(f"{name} {getattr(self, name).shape} must match flux {flux}.")
        if not isinstance(self.meta, ObsMetaData):
            raise TypeError(f"meta must be an ObsMetaData; got {type(self.meta).__name__}.")
        for name in PER_EXPOSURE_FIELDS:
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
        """The number of exposures of a time-series; 0 for a single exposure."""
        return self.flux.shape[0] if self.flux.ndim == 3 else 0

    def exposure(self, i: int) -> "Spectra":
        """Exposure ``i`` of a time-series, with its metadata, to fit it on its own."""
        if not self.n_exp:
            raise ValueError("These are the spectra of one exposure, not of a time-series.")
        return dataclasses.replace(self, flux=self.flux[i], err=self.err[i],
                                   mask=self.mask[i], meta=self.meta.exposure(i))

    def take_orders(self, order_idx) -> "Spectra":
        """The spectra of the orders at the indices ``order_idx`` (an array) only."""
        return dataclasses.replace(self, **{
            name: np.take(getattr(self, name), order_idx, axis=-2)
            for name in ("wave", "flux", "err", "mask")})


def _to_float(value) -> Optional[float]:
    """``float(value)`` or None (e.g. a sexagesimal string like '20:31:26.40')."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _header_float(header, *keys) -> Optional[float]:
    """First of ``keys`` present in the header that parses as a float, else None."""
    for key in keys:
        if key in header:
            val = _to_float(header[key])
            if val is not None:
                return val
    return None


def _header_pair_mean(header, start_key, end_key) -> Optional[float]:
    """Mean of a START/END header pair (e.g. ESO ambient cards), the one present when
    the other is missing, or None."""
    values = [v for v in (_header_float(header, start_key), _header_float(header, end_key))
              if v is not None]
    return sum(values) / len(values) if values else None


def _read_header_radec(header) -> Tuple[Optional[float], Optional[float]]:
    """(ra_deg, dec_deg) of the target in ICRS degrees from the ``RA``/``DEC``
    cards, or ``(None, None)``.

    Numeric cards are decimal degrees (e.g. ESO ``RA = 95.077239``). String cards
    are sexagesimal with RA in *hours* and Dec in degrees (e.g. Keck
    ``'20:31:26.40'`` / ``'+39:56:20.0'``); the ``[h]``/``[deg]`` comment on the RA
    card is used as a tie-breaker. Parsing goes through ``astropy.SkyCoord`` so the
    units are handled correctly.
    """
    if "RA" not in header or "DEC" not in header:
        return None, None
    ra_val, dec_val = header["RA"], header["DEC"]
    try:
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        ra_num, dec_num = _to_float(ra_val), _to_float(dec_val)
        if ra_num is not None and dec_num is not None:
            sc = SkyCoord(ra=ra_num * u.deg, dec=dec_num * u.deg, frame="icrs")
        else:
            # Sexagesimal strings: RA in hours unless the comment flags degrees.
            ra_comment = str(header.comments["RA"]).lower()
            ra_unit = u.deg if "deg" in ra_comment else u.hourangle
            sc = SkyCoord(ra=str(ra_val), dec=str(dec_val),
                          unit=(ra_unit, u.deg), frame="icrs")
        return float(sc.ra.deg), float(sc.dec.deg)
    except Exception as exc:
        logger.warning("Could not parse RA/DEC (%r, %r): %s", ra_val, dec_val, exc)
        return None, None


def load_fits_spectra(
        file_path: Union[str, os.PathLike],
        wave_range: Optional[Tuple[float, float]] = None,
        wave_mask_range: Optional[Sequence[Tuple[float, float]]] = None,
        ext_flux: Union[int, str] = "FLUX",
        ext_err: Union[int, str] = "FLUX_ERR",
        ext_wave: Union[int, str] = "WAVE",
        **meta,
    ) -> Spectra:
    """Load multi-order spectra from a FITS file assuming ESO FITS headers.

    Args:
        file_path: Path to the FITS file.
        wave_range: Optional (min, max) nm; keeps only orders fully inside it.
        wave_mask_range: Optional list of (min, max) nm intervals to leave out of the fit:
            ``mask`` is ``False`` there.
        ext_flux / ext_err / ext_wave: FLUX/ERR/WAVE extensions (index or name).
        **meta: :class:`~enuma.observation.ObsMetaData` fields that add to or
            override what the file records: e.g., ``observatory``, ``airmass``, or
            ``iwv_mm`` when the file lacks or misstates them.

    Returns:
        The :class:`~enuma.observation.Spectra`: ``wave`` ``(O, P)``,
        ``flux``/``err``/``mask`` ``(O, P)`` for one exposure or ``(N, O, P)`` for N,
        and their ``meta``.
    """
    with fits.open(file_path) as hdul:
        header = hdul[0].header
        raw_flux = np.asarray(hdul[ext_flux].data, dtype=float)
        raw_wave = np.asarray(hdul[ext_wave].data, dtype=float)        # (O, P), shared
        raw_err = np.asarray(hdul[ext_err].data, dtype=float)
        series = raw_flux.ndim == 3

        ra, dec = _read_header_radec(header)
        rh_pct = _header_float(header, "HIERARCH ESO TEL AMBI RHUM")
        ambient_temp = _header_float(header, "HIERARCH ESO TEL AMBI TEMP")
        iwv_mm = _header_pair_mean(header, "HIERARCH ESO TEL AMBI IWV START",
                                   "HIERARCH ESO TEL AMBI IWV END")

        recorded = {"ra": ra, "dec": dec, "iwv_mm": iwv_mm, "rh_pct": rh_pct,
                    "ambient_temp_k": ambient_temp + 273.15 if ambient_temp is not None else None}
        if not series:    # one exposure: the ESO airmass START/END mean and MJD-OBS
            recorded["airmass"] = _header_pair_mean(header, "HIERARCH ESO TEL AIRM START",
                                                    "HIERARCH ESO TEL AIRM END")
            recorded["mjd"] = _header_float(header, "MJD-OBS")

        # Extensions named after a per-exposure field (MJD, AIRMASS, BARYRV, ...), one
        # value per exposure (a single value for one exposure); they take precedence
        # over the header.
        extensions = {name: np.asarray(hdul[name].data, dtype=float).squeeze()
                      for name in PER_EXPOSURE_FIELDS
                      if name in hdul and hdul[name].data is not None}
    if extensions:
        logger.info("Read %s from the extensions.", ", ".join(n.upper() for n in extensions))

    # The keywords override the file. In a series, a single value of a per-exposure
    # field (a header card, or a keyword) holds for every exposure.
    values = {**recorded, **extensions, **{k: v for k, v in meta.items() if v is not None}}
    if series:
        values.update({k: np.full(raw_flux.shape[0], v) for k, v in values.items()
                       if k in PER_EXPOSURE_FIELDS and v is not None and np.ndim(v) == 0})
    obs_meta = ObsMetaData(**values)
    if obs_meta.mjd is None:
        logger.warning("No MJD in the file; observation time unavailable.")

    # Order axis is -2 in both the (O, P) and (N, O, P) layouts.
    if wave_range is not None:
        keep = np.where((raw_wave[:, 0] >= wave_range[0]) & (raw_wave[:, -1] <= wave_range[1]))[0]
        if keep.size == 0:
            raise ValueError(f"No orders fully inside wave_range {wave_range} nm; widen it.")
        raw_wave = raw_wave[keep]
        raw_flux, raw_err = np.take(raw_flux, keep, axis=-2), np.take(raw_err, keep, axis=-2)

    # mask: False inside the wave_mask_range intervals, for every exposure.
    keep_px = np.ones(raw_wave.shape, dtype=bool)
    for w_min, w_max in wave_mask_range or ():
        keep_px &= ~((raw_wave >= w_min) & (raw_wave <= w_max))
    return Spectra(wave=raw_wave, flux=raw_flux, err=raw_err, meta=obs_meta,
                   mask=np.broadcast_to(keep_px, raw_flux.shape).copy())


def prepare_spectra(data: Spectra, min_err: float = 1e-10) -> Spectra:
    """Prepare the spectra, of one exposure or of N, for fitting:

    1. mask the pixels whose flux or error is not finite, or whose error is not above
       ``min_err``, besides those ``data.mask`` leaves out;
    2. normalise each order of each exposure, flux and error alike, by the 95th
       percentile of its valid flux, so that the continuum is about 1;
    3. set a flux that is not finite to 0, and the error of an invalid pixel to
       ``inf``.

    Args:
        data: the spectra, as :func:`load_fits_spectra` returns them or built by hand
            (:ref:`input-data`).
        min_err: the value a pixel's error must exceed for the pixel to be valid.

    Returns:
        New :class:`~enuma.observation.Spectra` with the same ``wave`` and ``meta``.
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
    return dataclasses.replace(data, flux=np.where(np.isfinite(flux), flux / norm, 0.0),
                               err=np.where(valid, err / norm, np.inf), mask=mask)
