"""What was observed, when, and from where.

:class:`Observation` holds every observation parameter of one exposure or one night:
the observatory, the target, the time, the airmass, the conditions at the site and the
barycentric RV. The loaders of :mod:`enuma.io.data_loader` read it from the file into
``data["observation"]``; build one yourself for other formats. Its methods derive the
rest with astropy: the observatory's location, the barycentric RV, and the
line-of-sight winds.
"""

import dataclasses
import logging
from typing import NamedTuple, Optional

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

__all__ = [
    "PER_EXPOSURE_FIELDS",
    "Observation",
    "SiteLocation",
    "get_observatory",
]

logger = logging.getLogger("enuma.observation")

#: The :class:`Observation` fields with one value per exposure: ``(N,)`` for a night.
PER_EXPOSURE_FIELDS = ("mjd", "airmass", "baryrv", "pwv_mm", "rh_pct", "ambient_temp_k", "phase")
_SCALAR_FIELDS = ("ra", "dec")


class SiteLocation(NamedTuple):
    """Geodetic location of the observatory (:meth:`Observation.site`)."""
    lat_deg: float
    lon_deg: float
    alt_m: float


def get_observatory(observatory) -> Optional[EarthLocation]:
    """An observatory as an astropy ``EarthLocation``.

    ``observatory`` is a site name astropy can resolve (see
    ``EarthLocation.get_site_names()``), an ``EarthLocation``, or ``(lat_deg, lon_deg,
    alt_m)``, such as a :class:`SiteLocation`. ``None``, or a name astropy cannot
    resolve, gives ``None``, the latter with a warning.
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


@dataclasses.dataclass(frozen=True, eq=False)
class Observation:
    """The observation parameters of one exposure or one night; ``None`` where unknown.

    Every field but ``observatory``, ``ra`` and ``dec`` is per exposure
    (:data:`PER_EXPOSURE_FIELDS`): one value for a single exposure, an ``(N,)`` array
    for a night of ``N`` exposures. The reference atmosphere of a night is built for
    its :meth:`median` values. Derive variants with ``dataclasses.replace``, e.g. to
    correct a header value: ``dataclasses.replace(observation, airmass=1.4)``.
    """

    #: Observatory: an astropy site name (``EarthLocation.get_site_names()``, e.g.
    #: ``"paranal"``, ``"keck"``), an ``EarthLocation``, or ``(lat_deg, lon_deg,
    #: alt_m)`` when astropy cannot resolve the site (e.g. offline). Required: it sets
    #: the surface altitude of the model atmosphere, the barycentric RV, and the
    #: location of the ``gdas`` profile.
    observatory: object = None
    #: Target right ascension (ICRS, deg).
    ra: Optional[float] = None
    #: Target declination (ICRS, deg).
    dec: Optional[float] = None
    #: Observation time (MJD, UTC). It selects the GDAS profile, dates the CO2, CH4
    #: and N2O abundances, and gives the barycentric RV.
    mjd: object = None
    #: Airmass. A single exposure without one is fitted at airmass 1, with a warning.
    airmass: object = None
    #: Barycentric RV term ``-v_bary`` (km/s); when ``None``, it is derived from
    #: ``ra``, ``dec``, ``mjd`` and the observatory.
    baryrv: object = None
    #: Precipitable water vapour at the site (mm), which the reference H2O profile is
    #: scaled to.
    pwv_mm: object = None
    #: Relative humidity at the site (%). Without ``pwv_mm`` it scales the reference
    #: H2O profile, at ``ambient_temp_k``.
    rh_pct: object = None
    #: Air temperature at the site (K); the reference temperature when ``None``.
    ambient_temp_k: object = None
    #: Orbital phase, carried through (unused).
    phase: object = None

    def __post_init__(self):
        """Canonicalise in place: the per-exposure values to float64 arrays (a float for
        a single exposure), the coordinates to floats."""
        _set = object.__setattr__
        for name in PER_EXPOSURE_FIELDS:
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=np.float64)
                _set(self, name, float(value) if value.ndim == 0 else value)
        for name in _SCALAR_FIELDS:
            value = getattr(self, name)
            if value is not None:
                _set(self, name, float(value))
        if isinstance(self.observatory, (tuple, list)) and len(self.observatory) != 3:
            raise ValueError("An observatory given by its coordinates is (lat_deg, lon_deg, "
                             f"alt_m); got {self.observatory}.")

    def exposure(self, i: int) -> "Observation":
        """The observation of exposure ``i`` of a night, to fit it on its own."""
        return dataclasses.replace(self, **{name: np.asarray(getattr(self, name))[i]
                                            for name in PER_EXPOSURE_FIELDS
                                            if getattr(self, name) is not None})

    def median(self) -> "Observation":
        """The night as a single exposure, each per-exposure value its median over the
        night (a single exposure as it is): the time and conditions the reference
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
        warning).

        A scalar for a single exposure (``n_exp=0``), else ``(n_exp,)``. The net
        stellar shift is ``baryrv + rv_systemic`` (formed in
        :func:`enuma.model.forward.forward_model`).
        """
        if self.baryrv is not None:
            return np.asarray(self.baryrv, dtype=np.float64)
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
