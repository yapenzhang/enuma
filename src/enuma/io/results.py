import dataclasses
import os
import pickle
from typing import TYPE_CHECKING, Union

import jax
import numpy as np

from enuma.io.data_loader import prepare_spectra
from enuma.model.forward import (
    corrected_wave,
    exposure_inputs,
    exposure_slice,
    model_flux,
    telluric_only,
)

if TYPE_CHECKING:
    from enuma.inference.fit import FitResult

__all__ = [
    "save_model_params",
    "load_model_params",
    "save_best_fit_spectrum",
]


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
        "params": result.params,
        "context": {k: getattr(ctx, k) for k in ("temp_basis", "h2o_basis", "temp_latent_sd",
                                                 "h2o_latent_sd", "baryrv",
                                                 "stellar_template", "stellar_dv_kms")},
        "line_rows": (None if tables is None
                      else (tables.lines.row, tables.shape_lines.row))})
    with open(path, "wb") as f:
        pickle.dump({**arrays, "losses": list(result.losses), "config": result.config,
                     "layout": result.layout, "fit_config": result.fit_config,
                     "dry_species": result.dry_species, "stellar": result.stellar,
                     "stellar_history": result.stellar_history,
                     "profile_info": result.profile_info, "line_info": result.line_info}, f)


def load_model_params(path: Union[str, os.PathLike], data: dict) -> "FitResult":
    """The :class:`~enuma.inference.fit.FitResult` of the best fit saved by
    :func:`save_model_params`, with the data it was fitted to.

    Args:
        path: the fit's ``model_params.pkl``.
        data: the spectrum the fit was given, with its ``observation``, 
            as :func:`~enuma.io.data_loader.load_fits_spectra` returns it or
            built by hand. 

    Returns:
        The fit's result. Its model is set up again for the data's wavelengths and
        observation with the saved fit configuration, which loads the opacity grids
        (and the line tables, with line corrections) and the reference atmosphere.
    """
    from enuma.inference.fit import FitResult, likelihood_mask
    from enuma.inference.stellar import mask_order_overlaps
    from enuma.model.lines import subset_lines
    from enuma.model.setup import setup_model
    from enuma.state import params_to_sites

    with open(path, "rb") as f:
        saved = pickle.load(f)
    data = prepare_spectra(data)
    fitted = np.shape(saved["params"].continuum_coeffs)[:-1]   # (O,), or (N, O) for N exposures
    if np.shape(data["flux"])[:-1] != fitted:
        raise ValueError(f"data is not the spectrum fitted in {path}: its 'flux' is "
                         f"{np.shape(data['flux'])}, not ({', '.join(map(str, fitted))}, P). "
                         "Load it as for the fit, from the same file with the same wave_range.")
    fit_config = saved["fit_config"]

    # Without the star: the saved template replaces the one setup would load.
    context, _ = setup_model(dataclasses.replace(fit_config, stellar_enabled=False),
                             data["wave"], data["observation"], n_exp=saved["layout"].n_exp)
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
    params = jax.device_put(saved["params"])
    params = params._replace(dry_vmr_scalars={s: params.dry_vmr_scalars[s]
                                              for s in saved["dry_species"]})
    return FitResult(
        params=params, sites=params_to_sites(params), losses=saved["losses"], data=data,
        obs_mask=jax.device_put(likelihood_mask(data, fit_config)), context=context,
        config=saved["config"], fit_config=fit_config, dry_species=saved["dry_species"],
        layout=saved["layout"], stellar=saved["stellar"],
        stellar_history=saved["stellar_history"], profile_info=saved["profile_info"],
        line_info=saved["line_info"])


def save_best_fit_spectrum(result, path: Union[str, os.PathLike]) -> None:
    """Save the best-fit spectrum of one exposure or of N, as an ``.npz`` file:
    * ``wave``, the pixels' wavelengths under the fitted wavelength solution 
        (:func:`~enuma.model.forward.corrected_wave`)
    * ``flux``, the observed flux the fit used, normalised
      (:func:`~enuma.io.data_loader.prepare_spectra`);
    * ``model``, the full model: telluric x continuum, x stellar when enabled;
    * ``telluric``, the telluric transmission alone: no continuum, stellar disabled;
    * ``mask``, the pixels the likelihood used
    """
    params, ctx, config, layout = result.params, result.context, result.config, result.layout
    if layout.n_exp:
        telluric = jax.lax.map(lambda ex: telluric_only(*exposure_slice(params, ctx, ex), config),
                               exposure_inputs(params, ctx, config, layout))
    else:
        telluric = telluric_only(params, ctx, config)
    np.savez(path, wave=corrected_wave(params, ctx, config),
             flux=np.asarray(result.data["flux"]),
             model=np.asarray(model_flux(params, ctx, config, layout)),
             telluric=np.asarray(telluric), mask=np.asarray(result.obs_mask, bool))
