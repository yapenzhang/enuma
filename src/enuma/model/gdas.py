"""NOAA GDAS analysis columns: the download from NOAA's public AWS bucket, the extraction
of the observatory's column from the GRIB file, and the reading of the cached column."""

import datetime as dt
import logging
import os
import tempfile
from typing import NamedTuple

import h5py
import numpy as np
from astropy.time import Time

from enuma._paths import cache_root, written_whole
from enuma.constants import M_DRY_AIR, M_H2O, M_O3, METRES_PER_KM, PA_PER_HPA
from enuma.model.atmosphere import saturation_vapour_pressure

__all__ = [
    "GdasColumn",
    "fetch_gdas_profile",
    "read_gdas_profile",
]

logger = logging.getLogger(__name__)

# The variables of a cached column, on its pressure levels ("isobaricInhPa", hPa):
# temperature (K), specific humidity (kg/kg of moist air), geopotential height (m), ozone
# mass mixing ratio (kg/kg) and the eastward and northward winds (m/s), which may be absent.
_GDAS_VARIABLES = ("t", "q", "gh", "o3mr", "u", "v")

# Bucket layout of the 0.25° analysis per GFS era, newest first. The prefix
# changed with the v14 (2017-07) and v16 (2021-03) upgrades.
_GDAS_KEY_TEMPLATES = (
    "gdas.{c:%Y%m%d}/{c:%H}/atmos/gdas.t{c:%H}z.pgrb2.0p25.f000",   # GFS v16+
    "gdas.{c:%Y%m%d}/{c:%H}/gdas.t{c:%H}z.pgrb2.0p25.f000",         # GFS v14-v15
    "gdas.{c:%Y%m%d}/{c:%H}/gdas1.t{c:%H}z.pgrb2.0p25.f000",        # GFS v13
)
_GDAS_BUCKET = "noaa-gfs-bdp-pds"
# Cells of the analysis grid per degree of latitude and longitude.
_CELLS_PER_DEGREE = 4


class GdasColumn(NamedTuple):
    """A GDAS analysis column (:func:`read_gdas_profile`), by ascending altitude."""

    #: Geopotential height of the levels (km).
    z_km: np.ndarray
    #: Pressure (hPa).
    p_hpa: np.ndarray
    #: Temperature (K).
    t_k: np.ndarray
    #: H2O volume mixing ratio, per molecule of dry air.
    vmr_h2o: np.ndarray
    #: O3 volume mixing ratio, per molecule of dry air.
    vmr_o3: np.ndarray
    #: Eastward wind (m/s); None when the file has none.
    u_ms: np.ndarray | None
    #: Northward wind (m/s); None when the file has none.
    v_ms: np.ndarray | None


def fetch_gdas_profile(mjd: float, lat: float, lon: float, *, cache_dir: str | None = None,
                       force_refresh: bool = False) -> str:
    """The path of the GDAS analysis column nearest the time ``mjd`` (MJD, UTC) and the
    observatory at ``(lat, lon)`` (deg), downloaded once and cached.

    The time is snapped to the nearest analysis cycle (00/06/12/18 UTC) and the
    observatory to the 0.25° grid; the column is cached as NetCDF in ``gdas/`` of the cache
    directory (``cache_dir``, else ``$ENUMA_CACHE``, else ``~/.cache/enuma``).
    """
    date_utc = Time(float(mjd), format="mjd", scale="utc").to_datetime(timezone=dt.timezone.utc)
    cycle = min(
        (date_utc.replace(hour=h, minute=0, second=0, microsecond=0) + off
         for h in (0, 6, 12, 18)
         for off in (-dt.timedelta(days=1), dt.timedelta(0), dt.timedelta(days=1))),
        key=lambda c: abs((c - date_utc).total_seconds()),
    )
    # The nearest grid cell, its longitude folded into [0, 360).
    lat_cell = round(lat * _CELLS_PER_DEGREE) / _CELLS_PER_DEGREE
    lon_cell = round(lon * _CELLS_PER_DEGREE) / _CELLS_PER_DEGREE % 360.0

    out_path = cache_root("gdas", cache_dir=cache_dir) / (
        f"gdas_{cycle:%Y%m%d_%H}_lat{lat_cell:+06.2f}_lon{lon_cell:06.2f}.nc")
    if out_path.exists() and not force_refresh:
        try:
            read_gdas_profile(str(out_path))
            logger.debug("GDAS cache hit: %s", out_path)
            return str(out_path)
        except ValueError as exc:
            logger.warning("%s Fetching it again.", exc)

    logger.info("Fetching GDAS for cycle %s at lat=%.4f lon=%.4f (cell %.2f, %.2f) -> %s",
                cycle.strftime("%Y-%m-%d %H:%M UTC"), lat, lon, lat_cell, lon_cell, out_path)
    with tempfile.TemporaryDirectory() as tmp, written_whole(out_path) as part:
        grib_path = os.path.join(tmp, "gdas.grb2")
        _download_gdas_grib(grib_path, cycle)
        _extract_gdas_column(grib_path, lat_cell, lon_cell).to_netcdf(str(part),
                                                                      engine="h5netcdf")
    return str(out_path)


def _download_gdas_grib(local_path: str, cycle: dt.datetime) -> None:
    """Download a cycle's GDAS GRIB2 analysis from the public AWS mirror."""
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    tried = [f"{_GDAS_BUCKET}/{t.format(c=cycle)}" for t in _GDAS_KEY_TEMPLATES]
    src = next((k for k in tried if fs.exists(k)), None)
    if src is None:
        raise FileNotFoundError(
            f"No GDAS 0.25° analysis for cycle {cycle:%Y-%m-%d %H} UTC on the AWS mirror "
            "(covers 2015-06-22 onward, with gaps). Tried: "
            + ", ".join(f"s3://{k}" for k in tried))
    logger.info("Downloading s3://%s ...", src)
    fs.get(src, local_path)
    logger.info("  → %s  (%.1f MB)", local_path, os.path.getsize(local_path) / 1e6)


def _q_from_rh(rh_pct, t_k, p_hpa):
    """Specific humidity (kg/kg) from relative humidity (%): over water above 0 °C, over ice
    below −20 °C, mixed between. Levels at less than 10 hPa take the value of the highest
    level below them; the humidity is at least 1e-6 kg/kg."""
    es_water = saturation_vapour_pressure(t_k)
    es_ice = 611.21 * np.exp(22.587 * (t_k - 273.16) / (t_k + 0.7))      # Pa
    w = np.clip((t_k - 253.16) / 20.0, 0.0, 1.0)
    e = rh_pct / 100.0 * (w * es_water + (1.0 - w) * es_ice)
    eps = M_H2O / M_DRY_AIR
    q = eps * e / (p_hpa * PA_PER_HPA - (1.0 - eps) * e)
    upper = p_hpa < 10.0
    if upper.any() and not upper.all():
        q = np.where(upper, q[~upper][np.argmin(p_hpa[~upper])], q)
    return np.maximum(q, 1e-6)


def _extract_gdas_column(grib_path: str, lat: float, lon: float):
    """The column of the grid cell at ``(lat, lon)`` (deg, the longitude in [0, 360)) in a
    GDAS GRIB file, an xarray Dataset of ``_GDAS_VARIABLES`` on descending
    ``isobaricInhPa``.

    Each variable is read on its own because the level sets differ between variables and
    eras: v16+ files add 8 sub-hPa ``isobaricInPa`` levels, while pre-v16 files stop at
    1 hPa, give ozone only from 400 hPa up, and carry the relative humidity ``r`` instead
    of q. The column keeps the levels where T, gh and humidity all exist; o3mr, u and v
    are interpolated onto them in log p (held constant beyond their own range).
    """
    import xarray as xr

    def read(short_name):
        """``(p_hPa, values)`` of one variable over both level types, or None."""
        p, vals = [], []
        for level_type, to_hpa in (("isobaricInhPa", 1.0), ("isobaricInPa", 0.01)):
            ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={
                "filter_by_keys": {"typeOfLevel": level_type, "shortName": short_name}})
            if short_name not in ds.data_vars:
                continue
            col = ds[short_name].sel(latitude=lat, longitude=lon, method="nearest")
            p.append(np.atleast_1d(col[level_type].values) * to_hpa)
            vals.append(np.atleast_1d(col.values))
        if not p:
            return None
        p, vals = np.concatenate(p), np.concatenate(vals)
        descending = np.argsort(p)[::-1]
        return p[descending], vals[descending].astype(float)

    fields = {name: read(name) for name in _GDAS_VARIABLES + ("r",)}
    humidity = "q" if fields["q"] is not None else "r"
    for name in ("t", "gh", humidity, "o3mr"):
        if fields[name] is None:
            raise ValueError(f"GDAS file {grib_path} has no '{name}' on isobaric levels.")

    # Common levels of T, gh and humidity (descending pressure).
    p = fields["t"][0]
    for name in ("gh", humidity):
        p = p[np.isin(p, fields[name][0])]

    def on_levels(name):
        # Exact on shared levels; np.interp wants ascending x, so flip.
        src_p, src_v = fields[name]
        return np.interp(np.log(p)[::-1], np.log(src_p)[::-1], src_v[::-1])[::-1]

    t = on_levels("t")
    q = on_levels("q") if humidity == "q" else _q_from_rh(on_levels("r"), t, p)
    data = {"t": t, "q": q, "gh": on_levels("gh"), "o3mr": on_levels("o3mr")}
    if fields["u"] is not None and fields["v"] is not None:
        data["u"], data["v"] = on_levels("u"), on_levels("v")

    return xr.Dataset({k: ("isobaricInhPa", v) for k, v in data.items()},
                      coords={"isobaricInhPa": p})


def read_gdas_profile(path: str | os.PathLike) -> GdasColumn:
    """The GDAS column in the NetCDF4 file ``path``, as :func:`fetch_gdas_profile` caches it.

    h5py reads it, which spares importing xarray and pandas; fill values become NaN and
    packed variables (``scale_factor``, ``add_offset``) are unpacked, as xarray does.

    Raises:
        ValueError: h5py cannot read the file, or the levels, T, q, gh or o3mr are missing.
    """
    columns = {}
    try:
        with h5py.File(os.path.expanduser(path), "r") as f:
            for name in ("isobaricInhPa",) + _GDAS_VARIABLES:
                if name not in f:
                    continue
                attrs = f[name].attrs
                values = np.asarray(f[name][()], dtype=float).squeeze()
                for fill in ("_FillValue", "missing_value"):
                    values[np.isin(values, attrs.get(fill, np.nan))] = np.nan
                columns[name] = (values * attrs.get("scale_factor", 1.0)
                                 + attrs.get("add_offset", 0.0))
    except OSError as exc:
        raise ValueError(f"Could not read the GDAS column {path!r}: {exc}") from exc
    try:
        p, t, q, gh, o3mr = (columns[name] for name in ("isobaricInhPa", "t", "q", "gh", "o3mr"))
    except KeyError as exc:
        raise ValueError(f"The GDAS column {path!r} has no {exc}.") from None

    f_dry = 1.0 - q
    z_km = gh / METRES_PER_KM
    vmr_h2o = (q / f_dry) * (M_DRY_AIR / M_H2O)
    vmr_o3 = (o3mr / f_dry) * (M_DRY_AIR / M_O3)
    u, v = columns.get("u"), columns.get("v")
    by_height = np.argsort(z_km)
    return GdasColumn(z_km[by_height], p[by_height], t[by_height], vmr_h2o[by_height],
                      vmr_o3[by_height], None if u is None else u[by_height],
                      None if v is None else v[by_height])
