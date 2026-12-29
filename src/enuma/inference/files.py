"""The files of a fit: its figures and ``fit.npz``, one file of plain arrays and JSON text,
which ``np.load`` reads and from which :func:`load_fit` rebuilds the result.

Its arrays on the pixels, ``(O, P)`` for one exposure or ``(N, O, P)`` for N, are

- ``wave``: vacuum wavelength (nm) under the fitted wavelength solution, ``(O, P)`` for N
  exposures that share it;
- ``corrected``, ``corrected_err``, ``corrected_mask``: the spectra corrected for the tellurics,
  in the unit of the input (:meth:`FitResult.corrected
  <enuma.inference.result.FitResult.corrected>`);
- ``flux``, ``err``, ``mask``: the spectra fitted, normalised (times ``norm``, in the unit of the
  input), and the pixels the likelihood used;
- ``model``, ``telluric``, ``continuum``: the best-fit model, its telluric transmission and its
  continuum.

``params/<site>`` holds the best-fit parameters and ``info``, as JSON, the best fit in physical
units (``summary``), the fit configuration, the metadata and the versions of enuma and of the
file. The other arrays are what :func:`load_fit` needs besides.
"""

import dataclasses
import json
import logging
import os
import zipfile
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import jax
import numpy as np
from astropy.coordinates import EarthLocation

from enuma._paths import output_paths, written_whole
from enuma.config import FitConfig
from enuma.inference.information import middle_exposure
from enuma.inference.lines import LineInfo
from enuma.inference.profile_modes import ProfileInfo
from enuma.inference.result import FitResult
from enuma.inference.stellar import StellarTemplate
from enuma.model.atmosphere import ReferenceAtmosphere
from enuma.model.forward import continuum_flux, forward_model, model_flux
from enuma.model.instrument import corrected_wave
from enuma.model.lines import subset_lines
from enuma.model.setup import on_pixels, setup_model
from enuma.observation import ObsMetaData, Spectra
from enuma.priors import Normal, Priors
from enuma.state import ModelConfig, exposures, sites_to_params

__all__ = [
    "save_fit",
    "load_fit",
]

logger = logging.getLogger(__name__)

# The version of the file's layout, raised when a name or a meaning in it changes.
_FORMAT = 1
# The context fields that a setup from the saved atmosphere, without the star, the winds and a
# custom LSF, does not give back.
_CONTEXT = ("temp_basis", "h2o_basis", "baryrv", "stellar_template", "res_ref", "wind_v_los",
            "lsf_kernel")
_ATMOSPHERE = ("z_centers", "t_ref_centers", "p_ref_centers", "p_ref_boundaries")
# The fields of FitResult that are NamedTuples of arrays.
_INFO = {"profile_info": ProfileInfo, "line_info": LineInfo, "stellar": StellarTemplate}
# A model rebuilt with the same grids comes back to about 1e-7 of the continuum.
_SAME_MODEL = 1e-5


# ---------------------------------------------------------------------------
# The configuration as JSON, NamedTuples as arrays
# ---------------------------------------------------------------------------

def _plain(value):
    """``value`` as something JSON holds."""
    if dataclasses.is_dataclass(value):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, EarthLocation):
        return value.lat.deg, value.lon.deg, value.height.to_value("m")
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return dict(value) if isinstance(value, Mapping) else sorted(value)


def _known(names, values: dict, what: str) -> dict:
    """The entries of ``values`` that ``names`` has; warns of the others."""
    if unknown := sorted(set(values) - set(names)):
        logger.warning("This version of enuma has no %s in its %s; left out.",
                       ", ".join(unknown), what)
    return {name: value for name, value in values.items() if name in names}


def _priors(values: dict) -> Priors:
    """The :class:`~enuma.priors.Priors` of its JSON form; one added since keeps its default."""
    defaults, priors = _plain(Priors()), {}
    for name, value in _known(defaults, values, "Priors").items():
        if name == "dry_vmr" and not {"mean", "sigma"} >= set(value):
            value = {species: Normal(**prior) for species, prior in value.items()}
        elif dataclasses.is_dataclass(defaults[name]):
            value = type(defaults[name])(**value)
        priors[name] = value
    return Priors(**priors)


def _fit_config(values: dict) -> FitConfig:
    """The :class:`~enuma.config.FitConfig` of its JSON form; a field added since keeps its
    default."""
    values = _known({f.name for f in dataclasses.fields(FitConfig)}, values, "FitConfig")
    values["priors"] = _priors(values["priors"])
    if values["fit_windows"]:
        values["fit_windows"] = tuple(map(tuple, values["fit_windows"]))
    for name in ("opacity_dir", "line_dir"):
        folder = values[name]
        if folder is not None and not os.path.isdir(os.path.expanduser(folder)):
            values[name] = None                 # a folder of another computer: this one's default
    return FitConfig(**values)


def _flat(prefix: str, value) -> dict:
    """The fields of the NamedTuple ``value`` as ``{prefix/field: array}``, those of a dict
    among them as ``prefix/field/key``; empty for ``None``."""
    out = {}
    for name, item in ({} if value is None else value._asdict()).items():
        if isinstance(item, dict):
            out.update({f"{prefix}/{name}/{key}": v for key, v in item.items()})
        else:
            out[f"{prefix}/{name}"] = item
    return out


def _nested(cls, prefix: str, arrays: dict):
    """The NamedTuple ``cls`` of the ``prefix/…`` entries of ``arrays``, ``None`` without any;
    the inverse of :func:`_flat`."""
    fields = {}
    for key, value in arrays.items():
        head, _, name = key.partition("/")
        if head == prefix:
            name, _, item = name.partition("/")
            value = value.item() if value.ndim == 0 else value
            if item:
                fields.setdefault(name, {})[item] = value
            else:
                fields[name] = value
    # A dict without entries leaves no trace in the file.
    return cls(**{name: fields.get(name, {}) for name in cls._fields}) if fields else None


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

def save_fit(result: FitResult, output_dir: str | os.PathLike, *, suffix: str = "") -> None:
    """Write the outputs of a fit, of one exposure or of N, into ``output_dir``, created if
    needed: ``fit.npz``, which :func:`load_fit` and ``np.load`` read, and the diagnostic plots.
    Every file name ends in ``_<suffix>`` when ``suffix`` is given."""
    path = output_paths(output_dir, suffix)("fit.npz")
    model, telluric = _write(result, path)
    logger.info("Wrote the fit, with the corrected spectra, to %s.", path)
    result.plot(output_dir, suffix=suffix, model=model, telluric=telluric)


def _write(result: FitResult, path: str) -> tuple[np.ndarray, np.ndarray]:
    """Write ``result`` to the ``.npz`` file ``path``; returns its best-fit model and telluric
    transmission."""
    params, ctx, config, data = result.params, result.context, result.config, result.data
    corrected = result.corrected()
    model = np.asarray(model_flux(params, ctx, config))
    each = exposures(params, ctx, config) if config.n_exp else [(params, ctx)]
    continuum = np.reshape([continuum_flux(*e) for e in each], model.shape)
    try:
        package = version("enuma")
    except PackageNotFoundError:
        package = "unknown"
    # The observatory by its coordinates: astropy looks its name up on the network.
    location = data.meta.location
    meta = data.meta if location is None else dataclasses.replace(data.meta, observatory=location)
    info = {"format": _FORMAT, "enuma": package, "summary": str(result.summary()),
            "converged": result.converged, "fit_config": result.fit_config, "meta": meta,
            "model_config": config._asdict(), "stellar_history": result.stellar_history}
    tables = ctx.line_tables
    lines = {} if tables is None else {
        "lines/strength": np.array(tables.lines.key.tolist()),
        "lines/width": np.array(tables.shape_lines.key.tolist()).reshape(-1, 2)}
    measured = {}
    for name in _INFO:
        measured.update(_flat(name, getattr(result, name)))
    arrays = dict(
        info=json.dumps(info, default=_plain), wave=corrected_wave(params, ctx),
        corrected=corrected.flux, corrected_err=corrected.err, corrected_mask=corrected.mask,
        flux=data.flux, err=data.err, norm=data.norm, mask=result.obs_mask, model=model,
        telluric=corrected.telluric, continuum=continuum, input_wave=data.wave,
        input_mask=data.mask, noise=result.obs_err, losses=result.losses,
        **{f"params/{name}": value for name, value in result.sites.items()},
        **{f"scalar_sigma/{name}": value for name, value in (result.scalar_sigma or {}).items()},
        **{f"atmosphere/{name}": getattr(ctx, name) for name in _ATMOSPHERE},
        **{f"atmosphere/vmr/{name}": value for name, value in ctx.vmr_ref_centers.items()},
        **{f"context/{name}": getattr(ctx, name) for name in _CONTEXT}, **lines, **measured)
    # An earlier file stays until the new one is complete.
    with written_whole(Path(path)) as part, open(part, "wb") as file:
        np.savez(file, **arrays)
    return model, corrected.telluric


def load_fit(path: str | os.PathLike) -> FitResult:
    """The :class:`~enuma.inference.result.FitResult` that a fit wrote to ``path``, its
    ``fit.npz`` (:func:`save_fit`), but for the traces of the optimiser (``param_history``).

    It needs the opacity grids and, for a fit with line corrections, the line tables, but not
    the spectra, the GDAS column, the stellar model or the file of a custom LSF. ``np.load``
    reads the arrays without any of them.
    """
    path = os.path.expanduser(path)
    try:
        with np.load(path) as file:
            arrays = dict(file)
        info = json.loads(str(arrays.pop("info")))
    except (KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path} is not a fit.npz, or not a complete one. The model_params.pkl "
                         "and best_fit.npz of older versions can no longer be loaded: run the "
                         "fit again.") from error
    if info["format"] > _FORMAT:
        raise ValueError(f"{path} was written by a newer version of enuma ({info['enuma']}): "
                         "update enuma, or read its arrays with np.load.")

    def group(prefix):
        """The entries ``prefix/<name>`` of the file, by name."""
        return {key.removeprefix(prefix): value for key, value in arrays.items()
                if key.startswith(prefix)}

    fit_config = _fit_config(info["fit_config"])
    meta = {name: np.array(value) if isinstance(value, list) and name != "observatory" else value
            for name, value in info["meta"].items()}
    data = Spectra(arrays["input_wave"], arrays["flux"], arrays["err"], ObsMetaData(**meta),
                   mask=arrays["input_mask"], norm=arrays["norm"])
    vmr = group("atmosphere/vmr/")
    atmosphere = ReferenceAtmosphere(*(arrays[f"atmosphere/{name}"] for name in _ATMOSPHERE),
                                     {name: vmr[name] for name in fit_config.species}, winds=None)
    # Without what would read a file, which the saved context and configuration then give back.
    context, config = setup_model(
        data, dataclasses.replace(fit_config, stellar_enabled=False, wind_enabled=False,
                                  lsf_profile="gaussian", lsf_kernel_file=None),
        atmosphere=atmosphere)
    tables = context.line_tables
    if tables is not None:
        # The lines the fit corrected, if any.
        kept = {name: np.rec.fromarrays(key.T, dtype=tables.lines.key.dtype)
                for name, key in group("lines/").items()}
        tables = subset_lines(tables, np.isin(tables.lines.key, kept["strength"]),
                              np.isin(tables.shape_lines.key, kept["width"])) if kept else None
    context = context._replace(line_tables=tables, **jax.device_put(group("context/")))
    saved = _known(ModelConfig._fields, info["model_config"], "ModelConfig")
    saved.update(priors=_priors(saved["priors"]), per_exposure=frozenset(saved["per_exposure"]))
    # The extent of the orders follows from that of the LSF kernel, which may be a custom one.
    context, config = on_pixels(context, config._replace(**saved), data.wave)

    params = sites_to_params(jax.device_put(group("params/")))
    # JAX sorts the keys of a dict: the dry species go back in the fit's order.
    params = params._replace(dry_vmr_scalars={name: params.dry_vmr_scalars[name]
                                              for name in fit_config.dry_species})
    result = FitResult(
        params=params, losses=arrays["losses"].tolist(), data=data, context=context,
        config=config, fit_config=fit_config, obs_err=arrays["noise"],
        converged=info["converged"], stellar_history=info["stellar_history"],
        scalar_sigma={name: float(sigma) for name, sigma in group("scalar_sigma/").items()},
        **{name: _nested(cls, name, arrays) for name, cls in _INFO.items()})

    # The model of one exposure against the saved one, over the pixels fitted.
    p, c, model, mask = middle_exposure(params, context, config, arrays["model"], arrays["mask"])
    change = np.abs(np.asarray(forward_model(p, c, config)) - model).max(where=mask, initial=0.0)
    if change > _SAME_MODEL:
        logger.warning("The model rebuilt from %s differs from the one saved in it by up to %.2g "
                       "of the continuum: the opacity grids, the line tables or enuma (then %s) "
                       "changed since the fit.", path, change, info["enuma"])
    return result
