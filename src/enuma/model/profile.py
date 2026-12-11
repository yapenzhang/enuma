"""Reference atmosphere: RFM-format .atm files + optional NOAA GDAS columns.

``standard_atmosphere`` reads the reference profiles once and interpolates T, P, and
per-species VMR onto a target altitude grid (``get_standard_atmosphere`` for one grid). Dry species always come from the bundled MIPAS .atm file, with
CO2/CH4/N2O brought to the observation date; T, P, and H2O can instead come from
a date/site-specific GDAS analysis column (auto-fetched and cached from the
public AWS mirror).

The ``FitConfig``-driven builders ``setup_model`` consumes also live here: the
layer grid (``build_altitude_grid``), the layer centres and the reference
T/P/VMR on it for the observation (``build_reference_atmosphere``, with H2O scaled
to its IWV or, failing that, to its relative humidity at the site), which is the a
priori profile of the fit, and the GP prior covariance of the T and H2O deviations
about it (``build_profile_priors``).
"""

import datetime as dt
import logging
import os
import tempfile
from typing import Optional

import h5py
import numpy as np

from enuma._paths import ENV_VAR, cache_root, data_root
from enuma.config import FitConfig
from enuma.constants import G_EARTH, M_DRY_AIR, M_H2O, M_O3, MMW_DRY_AIR, MMW_H2O
from enuma.observation import ObsMetaData
from enuma.priors import GP_KERNEL_CHOICES

__all__ = [
    "REFERENCE_PROFILE_CHOICES",
    "fetch_gdas_profile",
    "read_atm",
    "molecule_name",
    "standard_atmosphere",
    "get_standard_atmosphere",
    "dry_air_column",
    "build_altitude_grid",
    "mean_pressure_altitudes",
    "build_reference_atmosphere",
    "GP_KERNEL_CHOICES",
    "prior_chol",
    "build_profile_priors",
]

logger = logging.getLogger("enuma.model.profile")

REFERENCE_PROFILE_CHOICES = ("mipas", "gdas")


# ---------------------------------------------------------------------------
# GDAS fetch + cache (public AWS mirror noaa-gfs-bdp-pds; 2017 onward)
# ---------------------------------------------------------------------------

def fetch_gdas_profile(mjd: float, lat: float, lon: float,
                       cache_dir: str = None, force_refresh: bool = False) -> str:
    """Fetch and cache a GDAS analysis column for (MJD, lat, lon).

    The observation time (MJD, UTC) is snapped to the nearest analysis cycle
    (00/06/12/18 UTC) and (lat, lon) to the 0.25° grid; the profile is cached  
    under ``$ENUMA_CACHE/gdas`` (or ``~/.cache/enuma/gdas``).
    Returns the NetCDF path
    """
    from astropy.time import Time
    date_utc = Time(float(mjd), format="mjd", scale="utc").to_datetime(timezone=dt.timezone.utc)
    # Snap to the nearest analysis cycle (lon folded into [0, 360)).
    cycle = min(
        (date_utc.replace(hour=h, minute=0, second=0, microsecond=0) + off
         for h in (0, 6, 12, 18)
         for off in (-dt.timedelta(days=1), dt.timedelta(0), dt.timedelta(days=1))),
        key=lambda c: abs((c - date_utc).total_seconds()),
    )
    lat_cell, lon_cell = round(lat * 4) / 4.0, round((lon % 360.0) * 4) / 4.0

    out_path = cache_root(cache_dir, subdir="gdas") / f"gdas_{cycle:%Y%m%d_%H}_lat{lat_cell:+06.2f}_lon{lon_cell:06.2f}.nc"
    if out_path.exists() and not force_refresh:
        logger.debug("GDAS cache hit: %s", out_path)
        return str(out_path)

    logger.info("Fetching GDAS for cycle %s at lat=%.4f lon=%.4f (cell %.2f, %.2f) -> %s",
                cycle.strftime("%Y-%m-%d %H:%M UTC"), lat, lon, lat_cell, lon_cell, out_path)

    # Download the GRIB to a temp file, extract the column, cache the NetCDF.
    with tempfile.TemporaryDirectory() as tmp:
        grib_path = os.path.join(tmp, "gdas.grb2")
        _download_gdas_grib(grib_path, cycle)
        profile = _extract_gdas_column(grib_path, lat, lon).squeeze(drop=True)
        keep = [v for v in ("t", "q", "gh", "o3mr", "u", "v") if v in profile.data_vars]
        try:
            profile[keep].to_netcdf(str(out_path), engine="h5netcdf")
        except (ImportError, ValueError):
            profile[keep].to_netcdf(str(out_path))
    return str(out_path)


# Bucket layout of the 0.25° analysis per GFS era, newest first. The prefix
# changed with the v14 (2017-07) and v16 (2021-03) upgrades.
_GDAS_KEY_TEMPLATES = (
    "gdas.{c:%Y%m%d}/{c:%H}/atmos/gdas.t{c:%H}z.pgrb2.0p25.f000",   # GFS v16+
    "gdas.{c:%Y%m%d}/{c:%H}/gdas.t{c:%H}z.pgrb2.0p25.f000",         # GFS v14-v15
    "gdas.{c:%Y%m%d}/{c:%H}/gdas1.t{c:%H}z.pgrb2.0p25.f000",        # GFS v13
)
_GDAS_BUCKET = "noaa-gfs-bdp-pds"


def _download_gdas_grib(local_path: str, cycle: dt.datetime) -> None:
    """Download a cycle's GDAS GRIB2 analysis from the public AWS mirror."""
    try:
        import s3fs
    except ImportError:
        raise ImportError("s3fs is required to fetch GDAS analyses. Install with: pip install s3fs")
    fs = s3fs.S3FileSystem(anon=True)
    tried = [f"{_GDAS_BUCKET}/{t.format(c=cycle)}" for t in _GDAS_KEY_TEMPLATES]
    src = next((k for k in tried if fs.exists(k)), None)
    if src is None:
        raise FileNotFoundError(
            f"No GDAS 0.25° analysis for cycle {cycle:%Y-%m-%d %H} UTC on the AWS mirror "
            f"(covers 2017 onward, with gaps). Tried: " + ", ".join(f"s3://{k}" for k in tried))
    logger.info("Downloading s3://%s ...", src)
    fs.get(src, local_path)
    logger.info("  → %s  (%.1f MB)", local_path, os.path.getsize(local_path) / 1e6)


def _es_water_pa(t_k):
    """Saturation vapour pressure over liquid water (Pa), Buck (1981)."""
    return 611.21 * np.exp(17.502 * (t_k - 273.16) / (t_k - 32.19))


def _q_from_rh(rh_pct, t_k, p_hpa):
    """Specific humidity (kg/kg) from relative humidity (%).
    """
    es_water = _es_water_pa(t_k)
    es_ice = 611.21 * np.exp(22.587 * (t_k - 273.16) / (t_k + 0.7))      # Pa
    w = np.clip((t_k - 253.16) / 20.0, 0.0, 1.0)
    e = rh_pct / 100.0 * (w * es_water + (1.0 - w) * es_ice)
    eps = M_H2O / M_DRY_AIR
    q = eps * e / (p_hpa * 100.0 - (1.0 - eps) * e)
    upper = p_hpa < 10.0
    if upper.any() and not upper.all():
        q = np.where(upper, q[~upper][np.argmin(p_hpa[~upper])], q)
    return np.maximum(q, 1e-6)


def _extract_gdas_column(grib_path: str, lat: float, lon: float):
    """Select the column nearest the telescope as an xarray Dataset of t, q, gh,
    o3mr (+ u, v) on descending ``isobaricInhPa``.

    Each variable is read on its own because the level sets differ between
    variables and eras: v16+ files add 8 sub-hPa ``isobaricInPa`` levels, while
    pre-v16 files stop at 1 hPa, give ozone only from 400 hPa up, and carry RH
    instead of q (converted with :func:`_q_from_rh`). The column keeps the levels
    where T, gh, and humidity all exist; o3mr/u/v are interpolated onto them in
    log p (held constant beyond their own range).
    """
    try:
        import xarray as xr
    except ImportError:
        raise ImportError("xarray + cfgrib are required to read GDAS GRIB2 files. "
                          "Install with: pip install xarray cfgrib")

    def _read(short_name):
        """Return (p_hPa, values) for one variable over both level types, or None."""
        p, vals = [], []
        for level_type, to_hpa in (("isobaricInhPa", 1.0), ("isobaricInPa", 0.01)):
            ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={
                "filter_by_keys": {"typeOfLevel": level_type, "shortName": short_name}})
            if short_name not in ds.data_vars:
                continue
            col = ds[short_name].sel(latitude=lat, longitude=lon % 360.0, method="nearest")
            p.append(np.atleast_1d(col[level_type].values) * to_hpa)
            vals.append(np.atleast_1d(col.values))
        if not p:
            return None
        p, vals = np.concatenate(p), np.concatenate(vals)
        order = np.argsort(p)[::-1]
        return p[order], vals[order].astype(float)

    fields = {name: _read(name) for name in ("t", "gh", "q", "r", "o3mr", "u", "v")}
    humidity = "q" if fields["q"] is not None else "r"
    for name in ("t", "gh", humidity, "o3mr"):
        if fields[name] is None:
            raise ValueError(f"GDAS file {grib_path} has no '{name}' on isobaric levels.")

    # Common levels of T, gh and humidity (descending pressure).
    p = fields["t"][0]
    for name in ("gh", humidity):
        p = p[np.isin(p, fields[name][0])]

    def _on_levels(name):
        # Exact on shared levels; np.interp wants ascending x, so flip.
        src_p, src_v = fields[name]
        return np.interp(np.log(p)[::-1], np.log(src_p)[::-1], src_v[::-1])[::-1]

    t = _on_levels("t")
    q = _on_levels("q") if humidity == "q" else _q_from_rh(_on_levels("r"), t, p)
    data = {"t": t, "q": q, "gh": _on_levels("gh"), "o3mr": _on_levels("o3mr")}
    if fields["u"] is not None and fields["v"] is not None:
        data["u"], data["v"] = _on_levels("u"), _on_levels("v")

    return xr.Dataset({k: ("isobaricInhPa", v) for k, v in data.items()},
                      coords={"isobaricInhPa": p})


_GDAS_VARIABLES = ("isobaricInhPa", "t", "q", "o3mr", "gh", "u", "v")


def _read_gdas_h5(path) -> Optional[dict]:
    """The variables of a GDAS column file as float arrays, read by h5py: the columns
    :func:`fetch_gdas_profile` caches are NetCDF4, i.e. HDF5. Fill values become NaN, as
    xarray decodes them. None for a file h5py cannot read or a packed variable
    (``scale_factor`` / ``add_offset``), which xarray then reads."""
    try:
        with h5py.File(path, "r") as f:
            columns = {}
            for name in _GDAS_VARIABLES:
                if name not in f:
                    continue
                var = f[name]
                if "scale_factor" in var.attrs or "add_offset" in var.attrs:
                    return None
                values = np.asarray(var[()], dtype=float).squeeze()
                for attr in ("_FillValue", "missing_value"):
                    if attr in var.attrs:
                        fill = np.asarray(var.attrs[attr], dtype=float).ravel()
                        values = np.where(np.isin(values, fill[np.isfinite(fill)]), np.nan, values)
                columns[name] = values
            return columns
    except OSError:
        return None


def _read_gdas_xarray(path) -> Optional[dict]:
    """The variables of any GDAS column file xarray reads, as float arrays; None, with a
    warning, when it cannot."""
    try:
        import xarray as xr
    except ImportError as exc:
        logger.warning("xarray missing — cannot read GDAS profile: %s", exc)
        return None
    try:
        try:
            ds = xr.open_dataset(path, engine="h5netcdf")
        except (ImportError, ValueError):
            ds = xr.open_dataset(path)
    except (FileNotFoundError, OSError) as exc:
        logger.warning("Could not read GDAS profile '%s': %s", path, exc)
        return None
    ds = ds.squeeze(drop=True)
    return {name: np.asarray(ds[name].values, dtype=float) for name in _GDAS_VARIABLES
            if name in ds.data_vars or name in ds.coords}


def _load_gdas_profile(path):
    """Load a GDAS column NetCDF; return (z_km, p_hPa, T_K, vmr_h2o, vmr_o3,
    u_ms, v_ms) sorted by ascending altitude, or None if unreadable. ``gh`` is
    geopotential height in metres; ``q`` follows the ECMWF moist-air convention.
    ``u`` (eastward) / ``v`` (northward) winds are None when the column lacks them.

    h5py reads the columns :func:`fetch_gdas_profile` caches, which spares importing
    xarray and pandas; xarray reads any other file."""
    columns = _read_gdas_h5(path)
    if columns is None:
        columns = _read_gdas_xarray(path)
        if columns is None:
            return None
    try:
        p, t, q, o3mr, gh = (columns[name] for name in ("isobaricInhPa", "t", "q", "o3mr", "gh"))
    except KeyError as exc:
        logger.warning("GDAS profile '%s' missing variable %s", path, exc)
        return None

    f_dry = 1.0 - q
    z_km = gh / 1000.0
    vmr_h2o = (q / f_dry) * (M_DRY_AIR / M_H2O)
    vmr_o3 = (o3mr / f_dry) * (M_DRY_AIR / M_O3)
    u = columns.get("u")                                # eastward m/s
    v = columns.get("v")                                # northward m/s

    order = np.argsort(z_km)
    u = u[order] if u is not None else None
    v = v[order] if v is not None else None
    return z_km[order], p[order], t[order], vmr_h2o[order], vmr_o3[order], u, v


# ---------------------------------------------------------------------------
# MIPAS .atm reader
# ---------------------------------------------------------------------------

def read_atm(filename):
    """Return the contents of an RFM .atm file as a dict.

    Always contains ``'nlev'`` (number of profile levels) plus one key per
    profile (lower-cased label) holding an ``nlev``-length numpy array. See
    http://eodg.atm.ox.ac.uk/RFM/sum/atmfil.html for the format.
    """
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


def _read_standard_atmosphere(model_name, species_list):
    """Read a MIPAS .atm scenario. Returns (height cm, pressure Ba, temp K,
    {species: log10(VMR)}) in natural order (increasing altitude)."""
    path = data_root() / f"{model_name}.atm"
    if not path.exists():
        raise FileNotFoundError(
            f"Reference atmosphere '{model_name}.atm' not found at {path}. "
            f"Set ${ENV_VAR} to the data directory.")
    atm = read_atm(str(path))
    height = atm["hgt"] * 1e5      # km → cm (increasing)
    press = atm["pre"] * 1e3       # hPa → Ba (decreasing)
    temp = atm["tem"]              # K

    vmr_log = {}
    for species in species_list:
        name = molecule_name(species)
        if name not in atm.keys():
            raise ValueError(f"Species '{name}' not found in {model_name}.atm")
        vmr_log[species] = np.log10(atm[name]) - 6.0  # ppm → log10(VMR)

    return height, press, temp, vmr_log


# NOAA GML global annual means from the marine surface sites, as dry-air mole
# fractions, from https://gml.noaa.gov/ccgg/trends/ ({co2,ch4,n2o}_annmean_gl.txt).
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
# gas: (column above, unit, tropospheric value of the bundled MIPAS profiles in that
# unit). The MIPAS values (CH4 from equ.atm) are the NOAA means of about 2000-2002.
_NOAA_GASES = {"co2": (1, "ppm", 368.5), "ch4": (2, "ppb", 1773.0), "n2o": (3, "ppb", 317.0)}


def _noaa_global_mean(gas: str, year: float) -> float:
    """NOAA global mean of ``gas`` at the decimal ``year``: the annual means, placed
    at mid-year, interpolated linearly."""
    t = _NOAA_GLOBAL_ANNUAL_MEANS[:, 0] + 0.5
    v = _NOAA_GLOBAL_ANNUAL_MEANS[:, _NOAA_GASES[gas][0]]
    if year > t[-1]:
        return float(v[-1] + (v[-1] - v[-6]) / (t[-1] - t[-6]) * (year - t[-1]))
    if year < t[0]:
        return float(v[0] + (v[5] - v[0]) / (t[5] - t[0]) * (year - t[0]))
    return float(np.interp(year, t, v))


def standard_atmosphere(
    species_list,
    *,
    source: str = "mipas",
    profile_nc_path: str = None,
    mipas_model: str = "equ",
    obs_mjd: Optional[float] = None,
):
    """The reference atmosphere as a function of altitude: ``at(z_grid)`` returns its
    (T, P, VMR-by-species, winds) on ``z_grid`` (cm). The profiles are read once.

    ``source`` controls where T, P, and H2O profiles come from:

    * ``"mipas"``: T, P, H2O from the MIPAS ``mipas_model`` .atm file.
      Dry species always come from the MIPAS file.
    * ``"gdas"``: override T, P, H2O, O3 with the GDAS column at ``profile_nc_path``.
      Above the column's top level (1 hPa, ~48 km, before 2021) T, H2O, and O3 switch
      to MIPAS.

    CO2, CH4 and N2O are rescaled from their MIPAS abundances of ~2000 to the NOAA
    global means at ``obs_mjd``, each profile keeping its shape. Without ``obs_mjd``
    they keep the MIPAS abundances (with a warning).
    """
    if source not in REFERENCE_PROFILE_CHOICES:
        raise ValueError(f"Unknown reference-profile source '{source}'. Choices: {REFERENCE_PROFILE_CHOICES}")

    # MIPAS is always loaded: canonical dry-species VMRs (+ T/P/H2O for "mipas").
    mipas_height, mipas_press, mipas_temp, mipas_vmr_log = \
        _read_standard_atmosphere(mipas_model, species_list)

    gases = [g for g in _NOAA_GASES if g in mipas_vmr_log]
    if gases and obs_mjd is None:
        logger.warning("No observation time; %s keep the MIPAS abundances of ~2000.",
                       "/".join(g.upper() for g in gases))
    elif gases:
        year = 2000.0 + (float(obs_mjd) - 51544.0) / 365.25          # MJD 51544 = 2000-01-01
        # first, last = _NOAA_GLOBAL_ANNUAL_MEANS[[0, -1], 0]
        # if not first <= year < last + 1:
        #     logger.warning("Observation at %.2f lies outside the NOAA table (%d-%d); extrapolating "
        #                    "the CO2/CH4/N2O trend. Append the newer annual means to "
        #                    "_NOAA_GLOBAL_ANNUAL_MEANS.", year, first, last)
        # notes = []
        for gas in gases:
            _, unit, mipas = _NOAA_GASES[gas]
            mean = _noaa_global_mean(gas, year)
            mipas_vmr_log[gas] = mipas_vmr_log[gas] + np.log10(mean / mipas)
            # notes.append(f"{gas.upper()} {mean:.1f} {unit} (x{mean / mipas:.3f})")
        # logger.info("Scaled MIPAS gases to the NOAA global means at %.2f: %s.", year, ", ".join(notes))

    if source == "mipas":
        def mipas_at(z_grid):
            tp = np.interp(z_grid, mipas_height, mipas_temp)
            p_ref = 10.0 ** np.interp(z_grid, mipas_height, np.log10(mipas_press))
            vmr_dict = {s: 10.0 ** np.interp(z_grid, mipas_height, mipas_vmr_log[s])
                        for s in species_list}
            return tp, p_ref, vmr_dict, None
        return mipas_at

    # GDAS path: T, P, H2O, O3 from the NetCDF column; other species from MIPAS.
    if profile_nc_path is None:
        raise ValueError(f"source='{source}' requires `profile_nc_path` to a column NetCDF.")
    loaded = _load_gdas_profile(profile_nc_path)
    if loaded is None:
        raise ValueError(f"Could not read {source.upper()} profile from {profile_nc_path!r}. "
                        #  "Run tests/test_gdas_opendata.py first."
                         )
    z_obs_km, p_obs_hpa, t_obs, vmr_h2o_obs, vmr_o3_obs, u_obs, v_obs = loaded
    xp_obs = z_obs_km * 1e5                          # km → cm
    log_p_obs_ba = np.log10(p_obs_hpa * 1e3)         # hPa → Ba (log space)

    def gdas_at(z_grid):
        # Above the GDAS top, switch to MIPAS (P rescaled to be continuous there).
        above = z_grid > xp_obs[-1]
        log_p_mipas = np.log10(mipas_press)
        log_p_offset = log_p_obs_ba[-1] - np.interp(xp_obs[-1], mipas_height, log_p_mipas)

        tp = np.where(above, np.interp(z_grid, mipas_height, mipas_temp),
                      np.interp(z_grid, xp_obs, t_obs))
        p_ref = 10.0 ** np.where(above, np.interp(z_grid, mipas_height, log_p_mipas) + log_p_offset,
                                 np.interp(z_grid, xp_obs, log_p_obs_ba))

        vmr_dict = {}
        for species in species_list:
            log_vmr_mipas = np.interp(z_grid, mipas_height, mipas_vmr_log[species])
            if species == "h2o":
                log_vmr = np.where(above, log_vmr_mipas, np.interp(z_grid, xp_obs, np.log10(vmr_h2o_obs)))
            elif species == "o3":
                log_vmr = np.where(above, log_vmr_mipas, np.interp(z_grid, xp_obs, np.log10(vmr_o3_obs)))
            else:
                log_vmr = log_vmr_mipas
            vmr_dict[species] = 10.0 ** log_vmr

        winds = None
        if u_obs is not None and v_obs is not None:
            winds = (np.interp(z_grid, xp_obs, u_obs), np.interp(z_grid, xp_obs, v_obs))
        return tp, p_ref, vmr_dict, winds
    return gdas_at


def get_standard_atmosphere(z_grid, species_list, *, source: str = "mipas",
                            profile_nc_path: str = None, mipas_model: str = "equ",
                            obs_mjd: Optional[float] = None):
    """Return a (T, P, VMR-by-species, winds) reference atmosphere on ``z_grid``: that
    of :func:`standard_atmosphere`, whose arguments the others are."""
    return standard_atmosphere(species_list, source=source, profile_nc_path=profile_nc_path,
                               mipas_model=mipas_model, obs_mjd=obs_mjd)(z_grid)


# ---------------------------------------------------------------------------
# Layer grid + reference atmosphere (FitConfig-driven; consumed by setup_model)
# ---------------------------------------------------------------------------

def build_altitude_grid(fc: FitConfig, obs_alt_m: float) -> np.ndarray:
    """The layer boundaries in cm, from the site up to ``z_top_km``. The power-law
    sampling (``z_sampling_exponent``) packs layers near the surface where most of the
    absorbing mass sits. :func:`build_reference_atmosphere` places the layers in them.
    """
    z_surface = obs_alt_m * 100.0          # m → cm
    z_top_cm = fc.z_top_km * 1e5           # km → cm
    s = np.linspace(0.0, 1.0, fc.n_layers) ** fc.z_sampling_exponent
    return z_surface + s * (z_top_cm - z_surface)


def mean_pressure_altitudes(z_profile, p_profile, z_boundaries) -> np.ndarray:
    """The altitude in every layer bounded by ``z_boundaries`` at which the pressure of
    the profile ``(z_profile, p_profile)``, ln P linear in z between its points, is the
    layer's column-weighted mean, the mean of its boundary pressures.

    A layer's column is ``ΔP / (m g)`` and the far wing of a pressure-broadened line is
    proportional to ``P``, so a layer taken at this pressure holds the far wings of
    every line as the continuous atmosphere does. Half-way up, at about the geometric
    mean of its boundary pressures, it falls short by ``(1 + r) / (2 √r) − 1`` for a
    pressure ratio ``r`` across it: 1 % at ``r = 1.33``.
    """
    z, log_p = np.asarray(z_profile, float), np.log(np.asarray(p_profile, float))
    p_b = np.exp(np.interp(z_boundaries, z, log_p))
    p_mean = 0.5 * (p_b[:-1] + p_b[1:])
    return np.interp(-np.log(p_mean), -log_p, z)


def dry_air_column(p_boundaries):
    """Dry-air column (molecules/cm²) of every layer between the pressures
    ``p_boundaries`` (Ba), ``|ΔP| / (m_air g)``; NumPy or JAX arrays alike."""
    return abs(p_boundaries[:-1] - p_boundaries[1:]) / (MMW_DRY_AIR * G_EARTH)


def _iwv_mm(vmr_h2o, p_ref_boundaries) -> float:
    """Zenith IWV (mm) of a layer H2O VMR profile, integrated with the same
    dry-air-column formula the forward model uses."""
    air_column = dry_air_column(np.asarray(p_ref_boundaries))
    return float(np.sum(np.asarray(vmr_h2o) * air_column)) * MMW_H2O * 10.0  # molec/cm² → mm


def _scale_h2o_to_iwv(vmr_ref_centers, p_ref_boundaries, iwv_mm):
    """Return ``vmr_ref_centers`` with H2O rescaled to a target IWV.
    No-op if IWV is None or H2O is absent.
    """
    if iwv_mm is None or "h2o" not in vmr_ref_centers:
        return vmr_ref_centers

    vmr_h2o = np.asarray(vmr_ref_centers["h2o"])
    iwv_ref_mm = _iwv_mm(vmr_h2o, p_ref_boundaries)
    if iwv_ref_mm <= 0:
        logger.warning("Reference H2O column integrates to IWV=%.3g mm — skipping scaling.", iwv_ref_mm)
        return vmr_ref_centers

    scale = iwv_mm / iwv_ref_mm
    logger.info("Scaled H2O reference by %.3f: reference IWV=%.3f mm → target IWV=%.3f mm.",
                scale, iwv_ref_mm, iwv_mm)
    return {**vmr_ref_centers, "h2o": vmr_h2o * scale}


def _scale_h2o_to_rh(vmr_ref_centers, t_ref_boundaries, p_ref_boundaries, vmr_ref_boundaries,
                     rh_pct, temp_k=None):
    """Return ``vmr_ref_centers`` with H2O rescaled to the relative humidity
    measured at the site, the fallback when no IWV is available.

    RH and the air temperature ``temp_k`` (the reference temperature at the site
    when None) give the water-vapour pressure ``e = RH * e_s(T)``, with saturation
    over liquid water as weather stations report it. The whole profile is scaled
    so its VMR at the site (the bottom boundary) becomes ``e / (p - e)``, the
    dry-air ratio of the GDAS column, at the reference surface pressure ``p``.
    No-op if RH is None or H2O is absent.
    """
    if rh_pct is None or "h2o" not in vmr_ref_centers:
        return vmr_ref_centers
    rh_pct = float(rh_pct)
    if not 0.0 < rh_pct <= 100.0:
        logger.warning("Relative humidity %.3g%% is outside (0, 100] — skipping H2O scaling.", rh_pct)
        return vmr_ref_centers

    t_k = float(t_ref_boundaries[0]) if temp_k is None else float(temp_k)
    p_pa = float(p_ref_boundaries[0]) * 0.1                         # Ba → Pa
    e_pa = rh_pct / 100.0 * _es_water_pa(t_k)
    scale = e_pa / (p_pa - e_pa) / float(vmr_ref_boundaries["h2o"][0])

    vmr_h2o = np.asarray(vmr_ref_centers["h2o"])
    iwv_ref_mm = _iwv_mm(vmr_h2o, p_ref_boundaries)
    logger.info("Scaled H2O reference by %.3f to match surface RH=%.1f%% at T=%.1f K%s: "
                "reference IWV=%.3f mm → %.3f mm.", scale, rh_pct, t_k,
                " (reference T)" if temp_k is None else "", iwv_ref_mm, iwv_ref_mm * scale)
    return {**vmr_ref_centers, "h2o": vmr_h2o * scale}


def _reference_profile_path(fc: FitConfig, obs_meta: ObsMetaData):
    """The profile file of a date/site-specific source: ``reference_profile_nc_path``,
    else auto-fetched for the time and site of a single-exposure observation."""
    source, nc_path = fc.reference_profile_source, fc.reference_profile_nc_path
    if source == "mipas" or nc_path is not None:
        return nc_path
    site = obs_meta.site()
    if obs_meta.mjd is None or site is None:
        raise ValueError(
            f"reference_profile_source='{source}' requires either "
            "reference_profile_nc_path or the observation's MJD and observatory.")
    if source == "gdas":
        return fetch_gdas_profile(obs_meta.mjd, site.lat_deg, site.lon_deg,
                                  cache_dir=fc.cache_dir)
    raise NotImplementedError(f"Auto-fetch for source='{source}' is not implemented.")


def build_reference_atmosphere(fc: FitConfig, z_boundaries, obs_meta: ObsMetaData):
    """The reference atmosphere of an observation on the layers bounded by
    ``z_boundaries`` (cm), ``(z_centers, T, P, P at the boundaries, VMRs, winds)``, from
    the profiles of its time and site (:func:`standard_atmosphere`). Every layer is
    centred at its mean pressure (:func:`mean_pressure_altitudes`, the profile's pressure
    taken every few metres), and H2O is scaled to the observation's IWV, or failing that
    to its relative humidity at the site. A night's is that of its median time and
    conditions (:meth:`~enuma.observation.ObsMetaData.median`)."""
    ref = obs_meta.median()
    atmosphere = standard_atmosphere(fc.species, source=fc.reference_profile_source,
                                     profile_nc_path=_reference_profile_path(fc, ref),
                                     obs_mjd=ref.mjd)
    z_b = np.asarray(z_boundaries, float)
    z = np.unique(np.concatenate([z_b, np.linspace(z_b[0], z_b[-1], 8001)]))
    z_centers = mean_pressure_altitudes(z, atmosphere(z)[1], z_b)
    n = len(z_centers)
    t_ref, p_ref, vmr_ref, winds = atmosphere(np.concatenate([z_centers, z_boundaries]))
    t_ref_centers, t_ref_boundaries = t_ref[:n], t_ref[n:]
    p_ref_centers, p_ref_boundaries = p_ref[:n], p_ref[n:]
    vmr_ref_centers = {s: v[:n] for s, v in vmr_ref.items()}
    vmr_ref_boundaries = {s: v[n:] for s, v in vmr_ref.items()}
    if winds is not None:
        winds = (winds[0][:n], winds[1][:n])
    if ref.iwv_mm is not None:
        vmr_ref_centers = _scale_h2o_to_iwv(vmr_ref_centers, p_ref_boundaries, ref.iwv_mm)
    else:
        if ref.rh_pct is None:
            logger.warning("No IWV or relative humidity in the observation; skipping H2O scaling.")
        vmr_ref_centers = _scale_h2o_to_rh(vmr_ref_centers, t_ref_boundaries, p_ref_boundaries,
                                           vmr_ref_boundaries, ref.rh_pct, ref.ambient_temp_k)
    return z_centers, t_ref_centers, p_ref_centers, p_ref_boundaries, vmr_ref_centers, winds


# ---------------------------------------------------------------------------
# A priori covariance S_a: GP priors on the T and H2O profile deviations
# ---------------------------------------------------------------------------

def _kernel_matrix(z_grid_km, kernel_name: str, length_scale) -> np.ndarray:
    """Unit-amplitude covariance ``K[i,j] = k(|z_i - z_j| / length_scale)`` in float64.

    ``z_grid_km`` is the 1-D vector of layer-centre altitudes (km).
    """
    z = np.asarray(z_grid_km)
    diff = z[:, None] - z[None, :]                          # (n, n)
    if kernel_name == "matern52":
        arg = np.sqrt(5.0) * np.abs(diff) / length_scale
        return (1.0 + arg + arg ** 2 / 3.0) * np.exp(-arg)
    if kernel_name == "matern32":
        arg = np.sqrt(3.0) * np.abs(diff) / length_scale
        return (1.0 + arg) * np.exp(-arg)
    if kernel_name == "rbf":                                # ExpSquared / RBF
        return np.exp(-0.5 * (diff / length_scale) ** 2)
    if kernel_name == "rq":                                 # RationalQuadratic, alpha = 2
        return (1.0 + 0.25 * (diff / length_scale) ** 2) ** -2.0
    raise ValueError(f"Unknown GP kernel '{kernel_name}'. Choices: {GP_KERNEL_CHOICES}")


def prior_chol(z_grid_km, kernel_name: str, sigma, length_scale) -> np.ndarray:
    """Cholesky factor (float64) of the covariance ``σ_i σ_j k(|z_i − z_j| / ℓ)`` over
    every layer, with ``sigma`` a scalar or one value per layer."""
    # Diagonal jitter of a prior covariance, relative to each layer's variance.
    _PRIOR_JITTER = 1e-6
    sigma = np.broadcast_to(sigma, np.shape(z_grid_km))
    cov = sigma[:, None] * _kernel_matrix(z_grid_km, kernel_name, length_scale) * sigma[None, :]
    return np.linalg.cholesky(cov + np.diag(_PRIOR_JITTER * sigma ** 2))


def build_profile_priors(fc: FitConfig, z_centers, t_ref_centers):
    """Cholesky factors ``S_a^½`` of the GP prior covariances ``S_a`` of the T and H2O
    deviations over every layer ``(n_layers, n_layers)``, from ``fc.priors.temperature``
    and ``fc.priors.h2o`` (:class:`~enuma.priors.GaussianProcess`).

    The model perturbs T relatively, ``T = T_ref (1 + δ)``, but the prior is set in
    kelvin: its σ is about the temperature error of a GDAS analysis, nearly the same at
    every height, so ``δ`` has σ ``sigma / T_ref``. The H2O deviation is in dex. The fit
    projects these priors onto the modes the spectrum constrains
    (:func:`enuma.inference.profile_modes.fit_profile_modes`).
    """
    z_km = np.asarray(z_centers) / 1e5
    t_ref = np.asarray(t_ref_centers)
    t_gp, h2o_gp = fc.priors.temperature, fc.priors.h2o
    temp = prior_chol(z_km, t_gp.kernel, t_gp.sigma / t_ref, t_gp.length_scale_km)
    h2o = prior_chol(z_km, h2o_gp.kernel, h2o_gp.sigma, h2o_gp.length_scale_km)
    return temp, h2o
