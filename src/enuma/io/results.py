import json
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.model.forward import expand_tp_profiles, forward_model, telluric_only
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext, ModelParameters, sites_to_params

__all__ = [
    "save_best_fit_params_json",
    "load_best_fit_params_json",
    "apply_saved_profile_bases",
    "save_best_fit_spectrum_txt",
    "generate_best_fit_spectrum",
]


def _jsonify(value):
    """Recursively convert jnp/np arrays + scalars to JSON-serialisable values."""
    if isinstance(value, (jnp.ndarray, np.ndarray)):
        return np.asarray(jax.device_get(value)).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    return value


def save_best_fit_params_json(
    params: ModelParameters,
    path: str,
    *,
    species: Optional[Tuple[str, ...]] = None,
    metadata: Optional[Dict[str, str]] = None,
    context: Optional[ModelContext] = None,
    profile_info=None,
) -> None:
    """Save best-fit parameters to a human-readable JSON file.

    With the fit's ``context``, a ``profiles`` entry also holds the T and H2O profile
    bases that ``t_latent`` and ``h2o_latent`` expand with (restored by
    :func:`apply_saved_profile_bases`), and, for a single exposure, the fitted
    deviations per layer: ``delta_t_k`` (K) and ``delta_h2o_dex`` at ``z_km``. With the
    fit's ``profile_info`` (:class:`~enuma.inference.profile_modes.ProfileInfo`), a
    ``posterior`` entry holds the posterior σ of each fitted dry-species column offset
    (``dry_vmr_sigma_dex``) and of every layer's T (``t_sigma_k``) and H2O
    (``h2o_sigma_dex``).
    """
    if species is None:
        species = ("h2o", *params.dry_vmr_scalars.keys())
    payload = {"species": list(species), "params": _jsonify(params._asdict())}
    if context is not None:
        profiles = {"z_km": np.asarray(jax.device_get(context.z_centers)) / 1e5,
                    "temp_basis": context.temp_basis, "h2o_basis": context.h2o_basis,
                    "temp_latent_sd": context.temp_latent_sd,
                    "h2o_latent_sd": context.h2o_latent_sd}
        if np.ndim(params.t_latent) == 1 and np.ndim(params.h2o_latent) == 1:
            _, t_k, h2o_dex = expand_tp_profiles(context, params)
            profiles.update(delta_t_k=t_k - context.t_ref_centers, delta_h2o_dex=h2o_dex)
        payload["profiles"] = _jsonify(profiles)
    if profile_info is not None:
        payload["posterior"] = _jsonify({"dry_vmr_sigma_dex": dict(profile_info.dry_sigma_dex),
                                         "t_sigma_k": profile_info.temp_sigma_k,
                                         "h2o_sigma_dex": profile_info.h2o_sigma_dex})
    if metadata:
        payload["metadata"] = {k: str(v) for k, v in metadata.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_best_fit_params_json(
    path: str,
    *,
    species: Optional[Tuple[str, ...]] = None,
) -> ModelParameters:
    """Load best-fit parameters saved by :func:`save_best_fit_params_json`."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if species is None:
        species = tuple(payload.get("species", ()))
    if not species:
        raise ValueError("Missing 'species' in JSON; pass species explicitly.")

    raw = payload["params"]
    sites = {k: jnp.asarray(v) for k, v in raw.items() if k != "dry_vmr_scalars"}
    for s, v in raw.get("dry_vmr_scalars", {}).items():
        sites[f"{DRY_PREFIX}{s}"] = jnp.asarray(v)
    return sites_to_params(sites, tuple(species))


def apply_saved_profile_bases(context: ModelContext, path: str) -> ModelContext:
    """``context`` with the T and H2O profile bases saved in the best-fit JSON at
    ``path``: the bases its ``t_latent`` and ``h2o_latent`` expand with, which a freshly
    built context does not have (they are chosen from the data during the fit)."""
    with open(path, "r", encoding="utf-8") as f:
        profiles = json.load(f).get("profiles") or {}
    if "temp_basis" not in profiles or "h2o_basis" not in profiles:
        raise ValueError(f"{path} holds no profile bases (saved without the fit's context, or "
                         "before enuma fitted profile modes), so its latents cannot be expanded; "
                         "refit the spectrum.")
    temp = jnp.asarray(profiles["temp_basis"], dtype=jnp.float32)
    h2o = jnp.asarray(profiles["h2o_basis"], dtype=jnp.float32)
    n_layers = context.z_centers.shape[0]
    if temp.shape[0] != n_layers or h2o.shape[0] != n_layers:
        raise ValueError(f"{path} was fitted on {temp.shape[0]} layers; this context has "
                         f"{n_layers}. Use the fit's n_layers / z_top_km settings.")
    sd = {name: jnp.asarray(profiles.get(name, np.ones(basis.shape[1])), dtype=jnp.float32)
          for name, basis in (("temp_latent_sd", temp), ("h2o_latent_sd", h2o))}
    return context._replace(temp_basis=temp, h2o_basis=h2o, **sd)


def save_best_fit_spectrum_txt(
    params: ModelParameters,
    context: ModelContext,
    config: ModelConfig,
    path: str,
) -> None:
    """Save the best-fit spectrum as a text file with the telluric transmission split out.

    Columns: ``wavelength_nm``, ``flux_model`` (the full model = telluric x continuum,
    x stellar when enabled), and ``flux_telluric`` (the telluric transmission alone —
    no continuum, stellar disabled). Dividing the observation by ``flux_telluric``
    removes the tellurics.
    """
    model_flux = np.asarray(jax.device_get(forward_model(params, context, config)))
    telluric_flux = np.asarray(jax.device_get(telluric_only(params, context, config)))
    wave = np.asarray(jax.device_get(context.obs_wave))
    data = np.column_stack((wave.ravel(), model_flux.ravel(), telluric_flux.ravel()))
    np.savetxt(path, data, fmt="%.10e",
               header="wavelength_nm flux_model flux_telluric", comments="")


def generate_best_fit_spectrum(
    params: ModelParameters,
    context: ModelContext,
    config: ModelConfig,
    *,
    obs_flux: Optional[jnp.ndarray] = None,
    obs_mask: Optional[jnp.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Generate the best-fit model spectrum (and optionally attach obs/mask)."""
    model_flux = np.asarray(jax.device_get(forward_model(params, context, config)))
    result = {"wave": context.obs_wave, "flux_model": model_flux}
    if obs_flux is not None:
        result["flux_data"] = obs_flux
    if obs_mask is not None:
        result["mask"] = obs_mask
    return result
