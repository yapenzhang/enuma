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
        pickle.dump({**arrays, "losses": list(result.losses),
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
        saved = pickle.load(f)
    data = prepare_spectra(data)
    fitted = np.shape(saved["params"]["continuum_coeffs"])[:-1]   # (O,), or (N, O) for N exposures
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
    context = context._replace(line_tables=tables, **jax.device_put(saved["context"]))

    # JAX's tree functions sort dict keys: the dry species go back in the fit's order.
    params = ModelParameters(**saved["params"])
    params = jax.device_put(params)
    params = params._replace(dry_vmr_scalars={s: params.dry_vmr_scalars[s]
                                              for s in fit_config.dry_species})
    return FitResult(
        params=params, losses=saved["losses"], data=data, context=context,
        config=saved["config"], fit_config=fit_config, stellar=saved["stellar"],
        stellar_history=saved["stellar_history"], profile_info=saved["profile_info"],
        line_info=saved["line_info"], obs_err=saved["obs_err"])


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
