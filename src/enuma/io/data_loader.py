import logging
import os
import warnings
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from astropy.io import fits

from enuma.observation import PER_EXPOSURE_FIELDS, Observation

__all__ = [
    "load_fits_spectra",
    "prepare_spectra",
]

logger = logging.getLogger("enuma.io.data_loader")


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
        **observation,
    ) -> Dict[str, np.ndarray]:
    """Load multi-order spectra from a FITS file assuming ESO FITS headers.

    Args:
        file_path: Path to the FITS file.
        wave_range: Optional (min, max) nm; keeps only orders fully inside it.
        wave_mask_range: Optional list of (min, max) nm intervals to leave out of the fit:
            ``mask`` is ``False`` there.
        ext_flux / ext_err / ext_wave: FLUX/ERR/WAVE extensions (index or name).
        **observation: :class:`~enuma.observation.Observation` fields that add to or
            override what the file records: e.g., ``observatory``, ``airmass``, or
            ``iwv_mm`` when the file lacks or misstates them.

    Returns:
        Dict of ``wave`` ``(O, P)``, ``flux``/``err``/``mask`` ``(O, P)`` for one
        exposure or ``(N, O, P)`` for N, and ``observation``, the
        :class:`~enuma.observation.Observation`.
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
        # value per exposure; they take precedence over the header.
        extensions = {name: np.asarray(hdul[name].data, dtype=float)
                      for name in PER_EXPOSURE_FIELDS
                      if name in hdul and hdul[name].data is not None}

    if not series:        # one exposure: a value, not a 1-element array
        extensions = {name: value.squeeze() for name, value in extensions.items()}
    if extensions:
        logger.info("Read %s from the extensions.", ", ".join(n.upper() for n in extensions))
    # The keywords override the file. With N exposures, a single value of a per-exposure
    # field (a header card, or a keyword) is repeated for every exposure.
    values = {**recorded, **extensions,
              **{k: v for k, v in observation.items() if v is not None}}
    if series:
        values.update({k: np.full(raw_flux.shape[0], v) for k, v in values.items()
                       if k in PER_EXPOSURE_FIELDS and v is not None and np.ndim(v) == 0})
    obs = Observation(**values)
    if obs.mjd is None:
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
    return {"wave": raw_wave, "flux": raw_flux, "err": raw_err,
            "mask": np.broadcast_to(keep_px, raw_flux.shape).copy(), "observation": obs}


def _check_shapes(data: dict) -> None:
    """Raise a ValueError unless ``data`` holds ``wave`` ``(O, P)``, every wavelength
    finite; ``flux``, ``err`` and the optional ``mask`` ``(O, P)`` for one exposure or
    ``(N, O, P)`` for N; and, in the ``observation``, one value per exposure of each
    per-exposure field."""
    missing = [key for key in ("wave", "flux", "err") if key not in data]
    if missing:
        raise ValueError(f"The data dict has no {', '.join(map(repr, missing))}.")
    wave, flux = np.shape(data["wave"]), np.shape(data["flux"])
    if len(wave) != 2 or len(flux) not in (2, 3) or flux[-2:] != wave:
        raise ValueError("'wave' must be (O, P), and 'flux' (O, P) for one exposure or "
                         f"(N, O, P) for N; got 'wave' {wave} and 'flux' {flux}.")
    for key in ("err", "mask"):
        if key in data and np.shape(data[key]) != flux:
            raise ValueError(f"'{key}' {np.shape(data[key])} must match 'flux' {flux}.")
    if not np.all(np.isfinite(data["wave"])):
        raise ValueError("'wave' has non-finite values: the model needs every pixel's "
                         "wavelength.")

    observation = data.get("observation")
    n_exp = flux[0] if len(flux) == 3 else None
    for name in PER_EXPOSURE_FIELDS if observation is not None else ():
        value = getattr(observation, name)
        if value is None:
            continue
        if n_exp is None and np.size(value) != 1:
            raise ValueError(f"Observation '{name}' must be one value for one exposure; "
                             f"got shape {np.shape(value)}.")
        if n_exp is not None and np.shape(value) != (n_exp,):
            raise ValueError(f"Observation '{name}' {np.shape(value)} must be "
                             f"(N,) = ({n_exp},).")


def prepare_spectra(data: dict, min_err: float = 1e-10) -> dict:
    """Prepare a spectrum, of one exposure or of N, for fitting:

    1. check the shapes: ``wave`` ``(O, P)`` with every wavelength finite; ``flux``,
       ``err`` and the optional ``mask`` ``(O, P)`` for one exposure or
       ``(N, O, P)`` for N; one value per exposure of each per-exposure field of the
       ``observation``;
    2. mask the pixels whose flux or error is not finite, or whose error is not above
       ``min_err``, besides those ``data["mask"]`` leaves out;
    3. normalise each order of each exposure, flux and error alike, by the 95th
       percentile of its valid flux, so that the continuum is about 1;
    4. set a flux that is not finite to 0, and the error of an invalid pixel to
       ``inf``.

    Args:
        data: ``wave``, ``flux``, ``err`` and, optionally, ``mask`` (``True`` to keep a
            pixel), as described in :ref:`input-data`. Other entries, such as the
            ``observation``, pass through.
        min_err: the value a pixel's error must exceed for the pixel to be valid.

    Returns:
        A new dict with float ``wave``, ``flux`` and ``err`` and a bool ``mask``.
    """
    _check_shapes(data)
    wave = np.asarray(data["wave"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)
    err = np.asarray(data["err"], dtype=float)
    valid = np.isfinite(flux) & np.isfinite(err) & (err > min_err)
    mask = valid & np.asarray(data.get("mask", True), dtype=bool)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # an order with no valid pixel
        norm = np.nanquantile(np.where(valid, flux, np.nan), 0.95, axis=-1, keepdims=True)
    norm = np.where(norm > 0, norm, 1.0)

    scope = f"{flux.shape[0]} exposures x {wave.shape[0]}" if flux.ndim == 3 else f"{wave.shape[0]}"
    n_masked = int(mask.size - mask.sum())
    logger.info("Prepared %s orders: %d of %d pixels (%.1f%%) masked.",
                scope, n_masked, mask.size, 100 * n_masked / mask.size)
    return {**data, "wave": wave,
            "flux": np.where(np.isfinite(flux), flux / norm, 0.0),
            "err": np.where(valid, err / norm, np.inf),
            "mask": mask}
