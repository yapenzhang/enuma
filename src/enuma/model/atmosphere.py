"""The reference atmosphere: the temperature, pressure and mixing ratios of the model's
layers, about which the fit perturbs the profiles.

The bundled MIPAS ``.atm`` file gives every species, with CO2, CH4 and N2O brought to the
date of the observation by the NOAA global means; a GDAS analysis column of the date and
site (:mod:`enuma.model.gdas`) can give T, P, H2O and O3 instead. H2O is then scaled to the
observation's integrated water vapour (IWV), or failing that to its relative humidity at
the site.
"""
import logging
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from enuma._paths import DATA_ENV_VAR, data_root
from enuma.constants import G_EARTH, MMW_DRY_AIR, MMW_H2O
from enuma.observation import ObsMetaData

__all__ = [
    "read_atm",
    "molecule_name",
    "standard_atmosphere",
    "ReferenceAtmosphere",
    "reference_atmosphere",
    "dry_air_column",
    "zenith_iwv_mm",
    "saturation_vapour_pressure",
]

logger = logging.getLogger(__name__)

_CM_PER_KM = 1e5
_BA_PER_HPA = 1e3               # 1 hPa = 100 Pa = 1000 Ba (dyn/cm²)
_PA_PER_BA = 0.1
_LOG10_PPMV_PER_VMR = 6.0       # log10 of the 1e6 ppmv in a unit VMR
# A column of 1 g/cm² of water is a layer of 10 mm.
_MM_PER_G_CM2 = 10.0
# MJD of 2000-01-01 0h UTC, and the days of a year.
_MJD_2000 = 51544.0
_DAYS_PER_YEAR = 365.25
# Samples of the pressure profile between the lowest and the highest layer boundary (a few
# metres apart) from which the layer centres are found.
_PROFILE_SAMPLES = 8001

# NOAA GML global annual means from the marine surface sites, as dry-air mole fractions,
# from https://gml.noaa.gov/ccgg/trends/ ({co2,ch4,n2o}_annmean_gl.txt).
# https://doi.org/10.15138/9N0H-ZH07
# Append a row each year; NOAA revises the latest year for a few months.
_NOAA_GLOBAL_ANNUAL_MEANS = np.array([
    # year  CO2 ppm  CH4 ppb  N2O ppb
    (2001, 370.57, 1771.29, 316.36),
    (2002, 372.58, 1772.68, 316.94),
    (2003, 375.14, 1777.33, 317.63),
    (2004, 376.95, 1777.13, 318.25),
    (2005, 378.98, 1774.25, 318.91),
    (2006, 381.15, 1774.94, 319.82),
    (2007, 382.90, 1781.33, 320.44),
    (2008, 385.02, 1787.01, 321.50),
    (2009, 386.50, 1793.54, 322.27),
    (2010, 388.75, 1798.89, 323.18),
    (2011, 390.62, 1803.04, 324.21),
    (2012, 392.65, 1808.07, 325.05),
    (2013, 395.40, 1813.43, 325.94),
    (2014, 397.34, 1822.59, 327.09),
    (2015, 399.65, 1834.19, 328.17),
    (2016, 403.07, 1843.18, 328.95),
    (2017, 405.22, 1849.62, 329.74),
    (2018, 407.61, 1857.34, 330.90),
    (2019, 410.07, 1866.62, 331.88),
    (2020, 412.45, 1878.78, 333.01),
    (2021, 414.70, 1894.87, 334.29),
    (2022, 417.08, 1911.01, 335.63),
    (2023, 419.35, 1921.46, 336.70),
    (2024, 422.79, 1929.47, 337.72),
    (2025, 425.62, 1936.03, 338.86),
])
# gas: (its column in the table above, its tropospheric value in the bundled MIPAS
# profiles in the unit of that column). The MIPAS values (CH4 from equ.atm) are the NOAA
# means of about 2000-2002.
_NOAA_GASES = {"co2": (1, 368.5), "ch4": (2, 1773.0), "n2o": (3, 317.0)}


def read_atm(filename: str) -> dict:
    """The profiles of an RFM ``.atm`` file
    (http://eodg.atm.ox.ac.uk/RFM/sum/atmfil.html): ``"nlev"``, the number of levels, and
    each profile by its lower-case label, an ``(nlev,)`` array."""
    with open(filename) as f:
        rec = "!"
        while rec[0] == "!":
            rec = f.readline()  # skip initial comments
        nlev = int(rec.split()[0])
        atm = {"nlev": nlev}
        rec = f.readline()
        while rec[0:4].lower() != "*end":
            if rec[0] == "!":
                rec = f.readline()
                continue
            key = rec.split()[0][1:].lower()  # strip '*', lower-case
            atm[key] = np.fromfile(f, sep=" ", count=nlev)
            rec = f.readline()
            if rec == "":
                break
    return atm


def molecule_name(species: str) -> str:
    """The molecule of ``species`` as the ``.atm`` files name it: lower-case, the isotope
    numbers of every part stripped."""
    return "".join(part.lstrip("0123456789") for part in species.split("_")).lower()


def _read_mipas(model_name: str, species: Sequence[str]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """The MIPAS profiles of the data file ``<model_name>.atm``, by increasing altitude:
    altitude (cm), pressure (Ba), temperature (K) and log10 of each species' VMR."""
    path = data_root() / f"{model_name}.atm"
    if not path.exists():
        raise FileNotFoundError(
            f"Reference atmosphere '{model_name}.atm' not found at {path}. "
            f"Set ${DATA_ENV_VAR} to the data directory.")
    atm = read_atm(str(path))
    log_vmr = {}
    for name in species:
        molecule = molecule_name(name)
        if molecule not in atm:
            raise ValueError(f"Species '{molecule}' not found in {model_name}.atm")
        log_vmr[name] = np.log10(atm[molecule]) - _LOG10_PPMV_PER_VMR
    return atm["hgt"] * _CM_PER_KM, atm["pre"] * _BA_PER_HPA, atm["tem"], log_vmr


def standard_atmosphere(species: Sequence[str], *, gdas: tuple | None = None,
                        mipas_model: str = "equ", obs_mjd: float | None = None) -> Callable:
    """The reference atmosphere as a function of altitude, read once: ``at(z)`` returns
    the temperature (K), the pressure (Ba), the VMR of each species and the eastward and
    northward winds (m/s; None without them) at the altitudes ``z`` (cm).

    Every profile comes from the MIPAS file ``<mipas_model>.atm``, unless the GDAS column
    ``gdas`` (a :class:`~enuma.model.gdas.GdasColumn`) is given: T, P, H2O and O3 then come
    from it up to its top level (1 hPa, ~48 km, before 2021), above which they are MIPAS's,
    the pressure scaled to be continuous; the winds come from it alone. CO2, CH4 and N2O
    are scaled from their MIPAS abundances of ~2000 to the NOAA global means at
    ``obs_mjd``, each profile keeping its shape; without ``obs_mjd`` they keep the MIPAS
    abundances, with a warning.
    """
    mipas_height, mipas_press, mipas_temp, mipas_log_vmr = _read_mipas(mipas_model, species)
    gases = [gas for gas in _NOAA_GASES if gas in mipas_log_vmr]
    if gases and obs_mjd is None:
        logger.warning("No observation time; %s keep the MIPAS abundances of ~2000.",
                       "/".join(gas.upper() for gas in gases))
    elif gases:
        # Each gas's NOAA mean at the decimal year of the observation: its annual means v,
        # placed at mid-year t, interpolated linearly, and beyond them extrapolated along the
        # trend of the five years at that end.
        year = 2000.0 + (float(obs_mjd) - _MJD_2000) / _DAYS_PER_YEAR
        t = _NOAA_GLOBAL_ANNUAL_MEANS[:, 0] + 0.5
        for gas in gases:
            column, mipas_value = _NOAA_GASES[gas]
            v = _NOAA_GLOBAL_ANNUAL_MEANS[:, column]
            if year > t[-1]:
                mean = float(v[-1] + (v[-1] - v[-6]) / (t[-1] - t[-6]) * (year - t[-1]))
            elif year < t[0]:
                mean = float(v[0] + (v[5] - v[0]) / (t[5] - t[0]) * (year - t[0]))
            else:
                mean = float(np.interp(year, t, v))
            mipas_log_vmr[gas] = mipas_log_vmr[gas] + np.log10(mean / mipas_value)

    mipas_log_p = np.log10(mipas_press)
    if gdas is not None:
        gdas_z = gdas.z_km * _CM_PER_KM
        gdas_log_p = np.log10(gdas.p_hpa * _BA_PER_HPA)
        log_p_offset = gdas_log_p[-1] - np.interp(gdas_z[-1], mipas_height, mipas_log_p)

    def at(z):
        t = np.interp(z, mipas_height, mipas_temp)
        log_p = np.interp(z, mipas_height, mipas_log_p)
        log_vmr = {name: np.interp(z, mipas_height, mipas_log_vmr[name]) for name in species}
        winds = None
        if gdas is not None:
            above = z > gdas_z[-1]
            t = np.where(above, t, np.interp(z, gdas_z, gdas.t_k))
            log_p = np.where(above, log_p + log_p_offset, np.interp(z, gdas_z, gdas_log_p))
            for name, vmr in (("h2o", gdas.vmr_h2o), ("o3", gdas.vmr_o3)):
                if name in log_vmr:
                    log_vmr[name] = np.where(above, log_vmr[name],
                                             np.interp(z, gdas_z, np.log10(vmr)))
            if gdas.u_ms is not None and gdas.v_ms is not None:
                winds = (np.interp(z, gdas_z, gdas.u_ms), np.interp(z, gdas_z, gdas.v_ms))
        return t, 10.0 ** log_p, {name: 10.0 ** v for name, v in log_vmr.items()}, winds

    return at


class ReferenceAtmosphere(NamedTuple):
    """The reference atmosphere of an observation on the model's layers
    (:func:`reference_atmosphere`)."""

    #: Altitude of the layer centres (cm), ``(n,)`` for ``n`` layers.
    z_centers: np.ndarray
    #: Temperature of the layers (K).
    t_ref_centers: np.ndarray
    #: Pressure of the layers (Ba).
    p_ref_centers: np.ndarray
    #: Pressure at the layer boundaries (Ba), ``(n + 1,)``.
    p_ref_boundaries: np.ndarray
    #: VMR of each species in the layers, by species.
    vmr_ref_centers: dict[str, np.ndarray]
    #: Eastward and northward wind of the layers (m/s); None without GDAS winds.
    winds: tuple[np.ndarray, np.ndarray] | None


def reference_atmosphere(species: Sequence[str], z_boundaries: np.ndarray, meta: ObsMetaData,
                         *, gdas: tuple | None = None) -> ReferenceAtmosphere:
    """The reference atmosphere of an observation on the layers bounded by the ascending
    altitudes ``z_boundaries`` (cm).

    The profiles are those of :func:`standard_atmosphere` at the time of ``meta``, the
    metadata of one exposure (for a night, its
    :meth:`~enuma.observation.ObsMetaData.median`), with the GDAS column ``gdas`` when
    given. Every layer is centred at the altitude of its mean pressure, the mean of its
    boundary pressures: its column is ``ΔP / (m g)`` and the far wing of a
    pressure-broadened line ∝ P, so the layer holds the far wings of every line as the
    continuous atmosphere does. H2O is scaled to the observation's IWV or, failing that,
    to its relative humidity at the site.
    """
    atmosphere = standard_atmosphere(species, gdas=gdas, obs_mjd=meta.mjd)

    # The centres, with ln P linear in z between samples of the profile. Half-way up, at
    # about the geometric mean of its boundary pressures, a layer would fall short of the
    # far wings by (1 + r) / (2 √r) − 1 for a pressure ratio r across it: 1 % at r = 1.33.
    z_b = np.asarray(z_boundaries, float)
    z = np.unique(np.concatenate([z_b, np.linspace(z_b[0], z_b[-1], _PROFILE_SAMPLES)]))
    log_p = np.log(atmosphere(z)[1])
    p_b = np.exp(np.interp(z_b, z, log_p))
    p_mean = 0.5 * (p_b[:-1] + p_b[1:])
    z_centers = np.interp(-np.log(p_mean), -log_p, z)

    n = len(z_centers)
    t, p, vmr, winds = atmosphere(np.concatenate([z_centers, z_b]))
    vmr_centers = {name: v[:n] for name, v in vmr.items()}
    if meta.iwv_mm is None and meta.rh_pct is None:
        logger.warning("No IWV or relative humidity in the observation; skipping H2O "
                       "scaling.")
    elif "h2o" in vmr:
        vmr_centers["h2o"] = vmr_centers["h2o"] * _h2o_scale(
            meta, vmr_centers["h2o"], p[n:], t[n], vmr["h2o"][n])
    if winds is not None:
        winds = (winds[0][:n], winds[1][:n])
    return ReferenceAtmosphere(z_centers, t[:n], p[:n], p[n:], vmr_centers, winds)


def _h2o_scale(meta: ObsMetaData, vmr_h2o: np.ndarray, p_boundaries: np.ndarray,
               t_site: float, vmr_site: float) -> float:
    """The factor that brings the reference H2O VMR of the layers, ``vmr_h2o``, to the IWV
    of ``meta`` or, without one, to its relative humidity at the site; 1 where it skips.

    The relative humidity and the air temperature (``meta.ambient_temp_k``, else the
    reference temperature at the site ``t_site``) give the vapour pressure
    ``e = RH e_s(T)``, over liquid water as weather stations report it. The profile is
    scaled so that its VMR at the site, ``vmr_site``, becomes ``e / (p − e)``, the dry-air
    ratio of the GDAS column, at the reference pressure ``p`` at the site.
    """
    iwv_ref_mm = zenith_iwv_mm(vmr_h2o, p_boundaries)
    if meta.iwv_mm is not None:
        if iwv_ref_mm <= 0:
            logger.warning("Reference H2O column integrates to IWV=%.3g mm — skipping "
                           "scaling.", iwv_ref_mm)
            return 1.0
        scale = meta.iwv_mm / iwv_ref_mm
        logger.info("Scaled H2O reference by %.3f: reference IWV=%.3f mm → target "
                    "IWV=%.3f mm.", scale, iwv_ref_mm, meta.iwv_mm)
        return scale
    rh_pct = float(meta.rh_pct)
    if not 0.0 < rh_pct <= 100.0:
        logger.warning("Relative humidity %.3g%% is outside (0, 100] — skipping H2O "
                       "scaling.", rh_pct)
        return 1.0

    temp_k = meta.ambient_temp_k
    t_k = float(t_site) if temp_k is None else float(temp_k)
    p_pa = float(p_boundaries[0]) * _PA_PER_BA
    e_pa = rh_pct / 100.0 * saturation_vapour_pressure(t_k)
    scale = e_pa / (p_pa - e_pa) / float(vmr_site)
    logger.info("Scaled H2O reference by %.3f to match surface RH=%.1f%% at T=%.1f K%s: "
                "reference IWV=%.3f mm → %.3f mm.", scale, rh_pct, t_k,
                " (reference T)" if temp_k is None else "", iwv_ref_mm, iwv_ref_mm * scale)
    return scale


def dry_air_column(p_boundaries):
    """The dry-air column (molecules/cm²) of every layer between the pressures
    ``p_boundaries`` (Ba), ``|ΔP| / (m_air g)``; NumPy or JAX arrays alike."""
    return abs(p_boundaries[:-1] - p_boundaries[1:]) / (MMW_DRY_AIR * G_EARTH)


def zenith_iwv_mm(vmr_h2o, p_boundaries) -> float:
    """The zenith IWV (mm) of the H2O VMR ``vmr_h2o`` of the layers between the pressures
    ``p_boundaries`` (Ba), on the dry-air column of the forward model."""
    air_column = dry_air_column(np.asarray(p_boundaries))
    return float(np.sum(np.asarray(vmr_h2o) * air_column)) * MMW_H2O * _MM_PER_G_CM2


def saturation_vapour_pressure(t_k):
    """The saturation vapour pressure over liquid water (Pa) at the temperature ``t_k``
    (K), Buck (1981)."""
    return 611.21 * np.exp(17.502 * (t_k - 273.16) / (t_k - 32.19))
