import dataclasses
import os
import pickle
from typing import TYPE_CHECKING, Union

import jax
import numpy as np

from enuma.io.data_loader import prepare_spectra
from enuma.model.forward import corrected_wave, model_flux, telluric_flux
from enuma.observation import Spectra
from enuma.state import ModelParameters

if TYPE_CHECKING:
    from enuma.inference.fit import FitResult

__all__ = [
    "save_model_params",
    "load_model_params",
    "save_best_fit_spectrum",
]

# The context fields the fit chose from the data, the ones save_model_params keeps.
_SAVED_CONTEXT = ("temp_basis", "h2o_basis", "baryrv", "stellar_template", "res_ref")

# The version of the saved pickle, which load_model_params reads back to the model of
# today. 1 (no "format" key): each order's ln R a Legendre series over its model chunk,
# plus, in later fits, a series every order shared. 2: the instrument's model with κ, a
# power law in λ and a curvature (enuma.model.forward.order_ln_resolution), plus each
# order's departure in its own coordinate. 3: the same without the power law; the
# parameters saved by name. Formats 1 and 2 pickled ModelParameters by position.
_FORMAT = 3

# The fields of ModelParameters in the order formats 1 and 2 pickled them; a fit saved
# before a field existed has fewer.
_BY_POSITION = ("t_latent", "h2o_latent", "dry_vmr_scalars", "wave_coeffs",
                "resolution_coeffs", "continuum_coeffs", "rv_systemic", "ln_vsini",
                "ln_lsf_gamma_ratio", "line_log_strength", "line_log_width",
                "line_shift_kms")
_FIELDS_BY_FORMAT = {
    1: _BY_POSITION + ("resolution_common", "ln_lsf_tophat_ratio"),
    2: _BY_POSITION + ("resolution_level", "ln_lsf_tophat_ratio", "resolution_dispersion",
                       "resolution_trend", "resolution_curvature"),
}


class _Positional(tuple):
    """The values of a ModelParameters pickled by position (formats 1 and 2)."""

    def __new__(cls, *values):
        return super().__new__(cls, values)


class _Unpickler(pickle.Unpickler):
    """Reads a ModelParameters pickled by position as :class:`_Positional`, whose values
    :func:`load_model_params` names by the fields of the format that saved them."""

    def find_class(self, module, name):
        if (module, name) == ("enuma.state", "ModelParameters"):
            return _Positional
        return super().find_class(module, name)


def save_model_params(result, path: Union[str, os.PathLike]) -> None:
    """Save the best fit of a :class:`~enuma.inference.fit.FitResult`, of one exposure
    or of N, as a pickle file from which :func:`load_model_params` rebuilds the
    result. 

    Args:
        result: the fit's result.
        path: the path to the saved pickle file.
    """
    ctx, tables = result.context, result.context.line_tables
    arrays = jax.device_get({
        "params": result.params._asdict(),
        "context": {k: getattr(ctx, k) for k in _SAVED_CONTEXT},
        "line_rows": (None if tables is None
                      else (tables.lines.row, tables.shape_lines.row))})
    with open(path, "wb") as f:
        pickle.dump({**arrays, "format": _FORMAT, "losses": list(result.losses),
                     "config": result.config,
                     "fit_config": result.fit_config, "stellar": result.stellar,
                     "stellar_history": result.stellar_history,
                     "profile_info": result.profile_info, "line_info": result.line_info,
                     "obs_err": result.obs_err}, f)


def load_model_params(path: Union[str, os.PathLike], data: Spectra) -> "FitResult":
    """The :class:`~enuma.inference.fit.FitResult` of the best fit saved by
    :func:`save_model_params`, with the data it was fitted to.

    Args:
        path: the fit's ``model_params.pkl``.
        data: the spectra the fit was given, as
            :func:`~enuma.io.data_loader.load_fits_spectra` returns them or built by
            hand.

    Returns:
        The fit's result. Its model is set up again for the data's wavelengths and
        metadata with the saved fit configuration, which loads the opacity grids
        (and the line tables, with line corrections) and the reference atmosphere.
    """
    from enuma.inference.fit import FitResult
    from enuma.inference.stellar import mask_order_overlaps
    from enuma.model.lines import subset_lines
    from enuma.model.setup import setup_model

    with open(path, "rb") as f:
        saved = _Unpickler(f).load()
    version = saved.get("format", 1)
    if version > _FORMAT:
        raise ValueError(f"{path} was saved by a newer enuma (format {version}); update "
                         "enuma to load it.")
    fields = (dict(saved["params"]) if version >= 3
              else dict(zip(_FIELDS_BY_FORMAT[version], saved["params"])))
    data = prepare_spectra(data)
    fitted = np.shape(fields["continuum_coeffs"])[:-1]   # (O,), or (N, O) for N exposures
    if data.flux.shape[:-1] != fitted:
        raise ValueError(f"data are not the spectra fitted in {path}: their flux is "
                         f"{data.flux.shape}, not ({', '.join(map(str, fitted))}, P). "
                         "Load them as for the fit, from the same file with the same "
                         "wave_range.")
    fit_config = saved["fit_config"]

    # Without the star: the saved template replaces the one setup would load.
    context, _ = setup_model(dataclasses.replace(fit_config, stellar_enabled=False),
                             data.wave, data.meta, n_exp=data.n_exp)
    if saved["stellar"] is not None:     # fit_nights masked where orders overlap
        data = mask_order_overlaps(data, fit_config, model_wave=np.asarray(context.model_wave))
    # The lines the fit corrected, of those the line tables hold; none when it
    # corrected none.
    tables = None
    if saved["line_rows"] is not None:
        rows_s, rows_w = saved["line_rows"]
        keep_s = np.isin(np.asarray(context.line_tables.lines.row), rows_s)
        keep_w = np.isin(np.asarray(context.line_tables.shape_lines.row), rows_w)
        if keep_s.sum() != rows_s.size or keep_w.sum() != rows_w.size:
            raise ValueError(f"The lines corrected in {path} are not all in the line "
                             "tables: they changed since the fit.")
        tables = subset_lines(context.line_tables, keep_s, keep_w)
    context = context._replace(line_tables=tables, **jax.device_put(
        {k: v for k, v in saved["context"].items() if k in _SAVED_CONTEXT}))

    # JAX's tree functions sort dict keys: the dry species go back in the fit's order.
    params = _resolution_of_today(fields, version, context)
    params = jax.device_put(params)
    params = params._replace(dry_vmr_scalars={s: params.dry_vmr_scalars[s]
                                              for s in fit_config.dry_species})
    return FitResult(
        params=params, losses=saved["losses"], data=data, context=context,
        config=saved["config"], fit_config=fit_config, stellar=saved["stellar"],
        stellar_history=saved["stellar_history"], profile_info=saved["profile_info"],
        line_info=saved["line_info"], obs_err=saved.get("obs_err"))


def _resolution_of_today(fields, version, context) -> ModelParameters:
    """The saved parameters ``fields`` (by name) as ModelParameters, with the R that
    format ``version`` gave in the terms of today's model.

    Format 1 had each order's ln R as a Legendre series over its model chunk, x from −1
    to 1 across its samples, plus, in later fits, a series every order shared
    (``resolution_common``); format 2 had a power law in λ, R ∝ λ^a
    (``resolution_trend``). That R is refitted, order by order over the observed span,
    as the order's departure from today's model with the saved level, κ and curvature
    (zero for format 1): the departure's Legendre series in the order's own coordinate
    takes up what the model no longer has. A format-2 R comes back to 10⁻⁴; a format-1
    one moves by a fraction of a percent where its series was steep, as its coordinate
    was linear in ln λ and the order's own is linear in λ.
    """
    from numpy.polynomial import legendre

    from enuma.model.forward import legendre_polyval

    params = ModelParameters(**{k: v for k, v in fields.items()
                                if k in ModelParameters._fields})
    if version >= 3:
        return params
    coeffs = np.array(fields["resolution_coeffs"], dtype=float)      # ([N,] O, k)
    x = np.asarray(context.res_x)                                    # (O, S)
    if version == 1:
        shared = np.asarray(fields.get("resolution_common", 0.0), dtype=float)
        if shared.ndim:                                              # ([N,] k') shared
            k = min(shared.shape[-1], coeffs.shape[-1])
            coeffs[..., :k] += shared[..., None, :k]
        x_old = np.linspace(-1.0, 1.0, x.shape[-1])
        old = legendre_polyval(np.moveaxis(coeffs, -1, 0)[..., None], x_old)
    else:
        start = np.asarray(context.order_start_idx)
        wave = np.asarray(context.model_wave)
        ln_wave = np.log(np.stack([wave[i:i + x.shape[-1]] for i in start]))
        trend = float(np.asarray(fields.get("resolution_trend", 0.0)))
        old = (legendre_polyval(np.moveaxis(coeffs, -1, 0)[..., None], x)
               + trend * (ln_wave - float(np.asarray(context.res_ref)[0])))
    flat = np.asarray(old).reshape((-1,) + x.shape)                  # (N or 1, O, S)
    out = np.empty(flat.shape[:2] + coeffs.shape[-1:])
    for o, xo in enumerate(x):
        inside = np.abs(xo) <= 1.0
        out[:, o] = legendre.legfit(xo[inside], flat[:, o, inside].T,
                                    coeffs.shape[-1] - 1).T
    return params._replace(resolution_coeffs=out.reshape(coeffs.shape))


def save_best_fit_spectrum(result, path: Union[str, os.PathLike], *, model=None,
                           telluric=None) -> None:
    """Save the best-fit spectrum of one exposure or of N, as an ``.npz`` file:
    * ``wave``, the pixels' wavelengths under the fitted wavelength solution 
        (:func:`~enuma.model.forward.corrected_wave`)
    * ``flux``, the observed flux the fit used, normalised
      (:func:`~enuma.io.data_loader.prepare_spectra`);
    * ``model``, the full model: telluric x continuum, x stellar when enabled
      (:func:`~enuma.model.forward.model_flux`);
    * ``telluric``, the telluric transmission alone: no continuum, stellar disabled
      (:func:`~enuma.model.forward.telluric_flux`);
    * ``mask``, the pixels the likelihood used

    ``model`` and ``telluric`` are computed unless given.
    """
    params, ctx, config = result.params, result.context, result.config
    if model is None:
        model = model_flux(params, ctx, config)
    if telluric is None:
        telluric = telluric_flux(params, ctx, config)
    np.savez(path, wave=corrected_wave(params, ctx),
             flux=result.data.flux, model=np.asarray(model),
             telluric=np.asarray(telluric), mask=np.asarray(result.obs_mask, bool))
