"""NOAA GDAS analysis columns: the download from NOAA's public AWS bucket, the extraction
of the site's column from the GRIB file, and the reading of the cached column."""

import datetime as dt
import logging
import os
import tempfile
from typing import Optional

import h5py
import numpy as np

from enuma._paths import cache_root
from enuma.constants import M_DRY_AIR, M_H2O, M_O3

__all__ = [
    "fetch_gdas_profile",
    "saturation_vapour_pressure",
    "read_gdas_profile",
]

logger = logging.getLogger(__name__)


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

    out_path = cache_root("gdas", cache_dir=cache_dir) / (
        f"gdas_{cycle:%Y%m%d_%H}_lat{lat_cell:+06.2f}_lon{lon_cell:06.2f}.nc")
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
        profile[keep].to_netcdf(str(out_path), engine="h5netcdf")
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
    import s3fs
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


def saturation_vapour_pressure(t_k):
    """Saturation vapour pressure over liquid water (Pa), Buck (1981)."""
    return 611.21 * np.exp(17.502 * (t_k - 273.16) / (t_k - 32.19))


def _q_from_rh(rh_pct, t_k, p_hpa):
    """Specific humidity (kg/kg) from relative humidity (%).
    """
    es_water = saturation_vapour_pressure(t_k)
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
    import xarray as xr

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
    :func:`fetch_gdas_profile` caches are NetCDF4, i.e. HDF5. None for a file h5py
    cannot read; a packed variable (``scale_factor`` / ``add_offset``) raises."""
    try:
        with h5py.File(path, "r") as f:
            columns = {}
            for name in _GDAS_VARIABLES:
                if name not in f:
                    continue
                var = f[name]
                if "scale_factor" in var.attrs or "add_offset" in var.attrs:
                    raise ValueError(f"GDAS file {path}: packed variable {name!r} "
                                     "(scale_factor/add_offset) is not supported.")
                values = np.asarray(var[()], dtype=float).squeeze()
                columns[name] = values
            return columns
    except OSError:
        return None


def read_gdas_profile(path):
    """Load a GDAS column NetCDF; return (z_km, p_hPa, T_K, vmr_h2o, vmr_o3,
    u_ms, v_ms) sorted by ascending altitude, or None if unreadable. ``gh`` is
    geopotential height in metres; ``q`` follows the ECMWF moist-air convention.
    ``u`` (eastward) / ``v`` (northward) winds are None when the column lacks them.

    h5py reads the columns :func:`fetch_gdas_profile` caches, which spares importing
    xarray and pandas."""
    columns = _read_gdas_h5(path)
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
