import dataclasses
import json
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from enuma.model.forward import (
    corrected_wave,
    expand_tp_profiles,
    exposure_inputs,
    exposure_slice,
    forward_model,
    forward_model_batched,
    telluric_only,
)
from enuma.state import (
    DRY_PREFIX,
    Layout,
    ModelConfig,
    ModelContext,
    ModelParameters,
    sites_to_params,
)

__all__ = [
    "save_best_fit_params_json",
    "load_best_fit_params_json",
    "apply_saved_profile_bases",
    "apply_saved_lines",
    "save_line_corrections_csv",
    "save_best_fit_spectrum_txt",
    "save_timeseries_sites_npz",
    "load_timeseries_sites_npz",
    "save_timeseries_model_npz",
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
    (``h2o_sigma_dex``). When the fit corrected lines of the line list, a ``lines``
    entry holds which ones, by their row in the line list, in the order of the elements
    of ``line_log_strength`` (``strength_rows``) and of ``line_log_width`` and
    ``line_shift_kms`` (``shape_rows``); :func:`apply_saved_lines` restores them.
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
        if context.line_tables is not None:
            payload["lines"] = _jsonify({
                "strength_rows": np.asarray(context.line_tables.strength_lines.row),
                "shape_rows": np.asarray(context.line_tables.shape_lines.row)})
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
    return _with_profile_bases(context, profiles, path)


def _with_profile_bases(context: ModelContext, profiles, path) -> ModelContext:
    """``context`` with the T and H2O profile bases, and their latents' prior σ, of the
    mapping ``profiles`` saved at ``path``."""
    if "temp_basis" not in profiles or "h2o_basis" not in profiles:
        raise ValueError(f"{path} holds no profile bases (saved without the fit's context, or "
                         "before enuma fitted profile modes), so its latents cannot be expanded; "
                         "refit the spectrum.")
    temp = jnp.asarray(profiles["temp_basis"])
    h2o = jnp.asarray(profiles["h2o_basis"])
    n_layers = context.z_centers.shape[0]
    if temp.shape[0] != n_layers or h2o.shape[0] != n_layers:
        raise ValueError(f"{path} was fitted on {temp.shape[0]} layers; this context has "
                         f"{n_layers}. Use the fit's n_layers / z_top_km settings.")
    sd = {name: jnp.asarray(profiles[name] if name in profiles else np.ones(basis.shape[1]))
          for name, basis in (("temp_latent_sd", temp), ("h2o_latent_sd", h2o))}
    return context._replace(temp_basis=temp, h2o_basis=h2o, **sd)


def apply_saved_lines(context: ModelContext, config: ModelConfig, path: str
                      ) -> Tuple[ModelContext, ModelConfig]:
    """``(context, config)`` with the line corrections of the best-fit JSON at ``path``:
    the lines its ``line_log_strength``, ``line_log_width`` and ``line_shift_kms`` belong
    to, which a freshly built context does not know (they are chosen from the data
    during the fit). ``context`` must come from the fit's settings, the ``fit_line_*``
    toggles among them; a fit without line corrections leaves the model without them."""
    with open(path, "r", encoding="utf-8") as f:
        lines = json.load(f).get("lines")
    return _with_lines(context, config, lines, path)


def _with_lines(context: ModelContext, config: ModelConfig, lines, path
                ) -> Tuple[ModelContext, ModelConfig]:
    """``(context, config)`` with the corrected lines of ``lines``, the rows of the line
    list in ``strength_rows`` and ``shape_rows``, saved at ``path``; without line
    corrections when ``lines`` is ``None``."""
    from enuma.model.lines import subset_lines

    if lines is None:
        return context._replace(line_tables=None), config._replace(line_corrections=False)
    tables = context.line_tables
    if tables is None:
        raise ValueError(f"{path} holds line corrections, but the model was set up without "
                         "them: use the fit's fit_line_* settings.")
    keep_s = np.isin(np.asarray(tables.strength_lines.row), lines["strength_rows"])
    keep_w = np.isin(np.asarray(tables.shape_lines.row), lines["shape_rows"])
    if keep_s.sum() != len(lines["strength_rows"]) or keep_w.sum() != len(lines["shape_rows"]):
        raise ValueError(f"The lines corrected in {path} are not all in the model: use the "
                         "fit's line tables and its line_*_tau_min settings.")
    return context._replace(line_tables=subset_lines(tables, keep_s, keep_w)), config


def save_line_corrections_csv(result, path: str) -> None:
    """Save the line corrections of a :class:`~enuma.inference.fit.FitResult` as a CSV
    file, one row per corrected line (:func:`~enuma.inference.lines.line_table`): the
    line (``species``, ``iso``, its ``row`` in the line list, ``nu`` in cm⁻¹,
    ``wave_nm``, the listed strength ``sw`` and its peak optical depth ``tau_peak``),
    then ``log_strength = ln(S / S_list)``, ``log_width = ln(γ / γ_list)`` and
    ``shift_kms``, each with its retrieval σ; empty where the line has no such
    correction."""
    from enuma.inference.lines import line_table

    table = line_table(result)
    names = list(table)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(names) + "\n")
        for i in range(len(table["species"])):
            cells = []
            for name in names:
                value = table[name][i]
                if name == "species":
                    cells.append(str(value))
                elif name in ("iso", "row"):
                    cells.append(str(int(value)))
                else:
                    cells.append("" if np.isnan(value) else f"{value:.8g}")
            f.write(",".join(cells) + "\n")


def save_best_fit_spectrum_txt(
    params: ModelParameters,
    context: ModelContext,
    config: ModelConfig,
    path: str,
    *,
    mask,
) -> None:
    """Save the best-fit spectrum as a text file with the telluric transmission split out.

    Columns: ``wavelength_nm`` (the pixels' wavelengths under the fitted wavelength
    solution, :func:`~enuma.model.forward.corrected_wave`), ``flux_model`` (the full
    model = telluric x continuum, x stellar when enabled), ``flux_telluric`` (the
    telluric transmission alone — no continuum, stellar disabled) and ``mask`` (1 for
    the pixels the likelihood used, ``mask`` ``(O, P)``, e.g. the fit's ``obs_mask``;
    else 0). Dividing the observation by ``flux_telluric`` removes the tellurics.
    """
    model_flux = np.asarray(jax.device_get(forward_model(params, context, config)))
    telluric_flux = np.asarray(jax.device_get(telluric_only(params, context, config)))
    wave = corrected_wave(params, context, config)
    used = np.asarray(jax.device_get(mask), bool)
    data = np.column_stack((wave.ravel(), model_flux.ravel(), telluric_flux.ravel(),
                            used.ravel()))
    np.savetxt(path, data, fmt=["%.10e", "%.10e", "%.10e", "%d"],
               header="wavelength_nm flux_model flux_telluric mask", comments="")


def _tuples(value):
    """``value`` read back from JSON with its lists as tuples, as the configs hold them."""
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    if isinstance(value, dict):
        return {k: _tuples(v) for k, v in value.items()}
    return value


def _observation_fields(observation) -> dict:
    """The fields of an :class:`~enuma.observation.Observation`, JSON-serialisable: an
    ``EarthLocation`` observatory as ``(lat_deg, lon_deg, alt_m)``."""
    fields = {f.name: getattr(observation, f.name) for f in dataclasses.fields(observation)}
    if not isinstance(fields["observatory"], (str, tuple, list, type(None))):
        site = observation.site()
        fields["observatory"] = None if site is None else (site.lat_deg, site.lon_deg, site.alt_m)
    return _jsonify(fields)


def save_timeseries_sites_npz(result, path) -> None:
    """Save the best fit of a time-series :class:`~enuma.inference.fit.FitResult` as an
    ``.npz`` file that holds everything :func:`load_timeseries_sites_npz` needs to
    rebuild the model cube:

    * one array per site (``result.sites``, free and pinned; those fitted per exposure
      carry a leading ``(N,)`` axis), and ``baryrv``, each exposure's barycentric RV
      term the model used (km/s);
    * ``obs_wave``, the observed wavelength grid ``(O, P)`` the model was set up on;
    * what the fit chose beyond :func:`~enuma.model.setup.setup_model`: the T and H2O
      profile bases (``temp_basis``, ``h2o_basis``) and their latents' prior σ
      (``temp_latent_sd``, ``h2o_latent_sd``); the rows of the line list of the
      corrected lines (``line_strength_rows``, ``line_shape_rows``), when the fit
      corrected any; and the stellar template on the model grid
      (``stellar_template``, ``stellar_dv_kms``), when the model has one (NewEra, or
      the template learned with ``stellar_model="gp"``);
    * ``meta``, a JSON string: the :class:`~enuma.config.FitConfig`, the
      :class:`~enuma.observation.Observation`, the
      :class:`~enuma.state.ModelConfig`, the layout (``n_exp``, ``per_exposure``), the
      dry species and the site names.
    """
    ctx, config = result.context, result.config
    get = lambda v: np.asarray(jax.device_get(v))
    arrays = {k: get(v) for k, v in result.sites.items()}
    arrays.update(baryrv=get(ctx.baryrv), obs_wave=get(ctx.obs_wave),
                  temp_basis=get(ctx.temp_basis), h2o_basis=get(ctx.h2o_basis),
                  temp_latent_sd=get(ctx.temp_latent_sd), h2o_latent_sd=get(ctx.h2o_latent_sd))
    if ctx.line_tables is not None:
        arrays.update(line_strength_rows=get(ctx.line_tables.strength_lines.row),
                      line_shape_rows=get(ctx.line_tables.shape_lines.row))
    if config.stellar_enabled:
        arrays.update(stellar_template=get(ctx.stellar_template),
                      stellar_dv_kms=get(ctx.stellar_dv_kms))
    meta = {"fit_config": _jsonify(dataclasses.asdict(result.fit_config)),
            "observation": _observation_fields(result.data["observation"]),
            "model_config": _jsonify(config._asdict()),
            "n_exp": int(result.layout.n_exp),
            "per_exposure": sorted(result.layout.per_exposure),
            "dry_species": list(result.dry_species),
            "sites": list(result.sites)}
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def load_timeseries_sites_npz(path) -> Tuple[ModelParameters, ModelContext, ModelConfig, Layout]:
    """``(params, context, config, layout)`` of the best fit saved by
    :func:`save_timeseries_sites_npz`, to pass to
    :func:`~enuma.model.forward.forward_model_batched`. The model is set up again from
    the saved fit configuration, observation and wavelength grid, which loads the
    opacity grids (and the line tables, with line corrections) and the reference
    atmosphere as the fit did, and then takes what the fit chose from the file."""
    from enuma.config import FitConfig
    from enuma.model.setup import setup_model
    from enuma.observation import Observation

    with np.load(path) as f:
        saved = {k: f[k] for k in f.files}
    meta = json.loads(str(saved["meta"]))
    fit_config = FitConfig(**_tuples(meta["fit_config"]))
    observation = Observation(**_tuples(meta["observation"]))
    # Without the star: the saved template replaces the one setup would load.
    context, _ = setup_model(dataclasses.replace(fit_config, stellar_enabled=False),
                             saved["obs_wave"], observation, n_exp=meta["n_exp"])
    config = ModelConfig(**_tuples(meta["model_config"]))
    context = _with_profile_bases(context, saved, path)
    lines = ({"strength_rows": saved["line_strength_rows"], "shape_rows": saved["line_shape_rows"]}
             if "line_strength_rows" in saved else None)
    context, _ = _with_lines(context, config, lines, path)
    context = context._replace(baryrv=jnp.asarray(saved["baryrv"]))
    if "stellar_template" in saved:
        context = context._replace(stellar_template=jnp.asarray(saved["stellar_template"]),
                                   stellar_dv_kms=jax.device_put(float(saved["stellar_dv_kms"])))
    layout = Layout(n_exp=meta["n_exp"], per_exposure=frozenset(meta["per_exposure"]))
    params = sites_to_params({k: jnp.asarray(saved[k]) for k in meta["sites"]},
                             tuple(meta["dry_species"]))
    return params, context, config, layout


def save_timeseries_model_npz(result, path) -> None:
    """Save the best-fit model of a time-series :class:`~enuma.inference.fit.FitResult`
    as an ``.npz`` file: ``wave``, the pixels' wavelengths under the fitted wavelength
    solution (:func:`~enuma.model.forward.corrected_wave`), ``(N, O, P)`` when it is
    fitted per exposure, else ``(O, P)``; ``obs`` (the observed flux), ``full`` (the
    full model: telluric x continuum, x stellar when enabled), ``telluric`` (the
    telluric transmission alone: no continuum, stellar disabled) and ``mask`` (the
    pixels the likelihood used), each ``(N, O, P)``; and ``airmass`` ``(N,)``. Dividing
    ``obs`` by ``telluric`` removes the tellurics, as for ``flux_telluric`` of
    :func:`save_best_fit_spectrum_txt`."""
    params, ctx, config, layout = result.params, result.context, result.config, result.layout
    full = forward_model_batched(params, ctx, config, layout)
    telluric = jax.lax.map(lambda ex: telluric_only(*exposure_slice(params, ctx, ex), config),
                           exposure_inputs(params, ctx, config, layout))
    np.savez(path, wave=corrected_wave(params, ctx, config),
             full_model=np.asarray(jax.device_get(full)),
             telluric_only=np.asarray(jax.device_get(telluric)),
             mask=np.asarray(jax.device_get(result.obs_mask)),
             )


def generate_best_fit_spectrum(
    params: ModelParameters,
    context: ModelContext,
    config: ModelConfig,
    *,
    obs_flux: Optional[jnp.ndarray] = None,
    obs_mask: Optional[jnp.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Generate the best-fit model spectrum (and optionally attach obs/mask), on the
    pixels' wavelengths under the fitted wavelength solution
    (:func:`~enuma.model.forward.corrected_wave`)."""
    model_flux = np.asarray(jax.device_get(forward_model(params, context, config)))
    result = {"wave": corrected_wave(params, context, config), "flux_model": model_flux}
    if obs_flux is not None:
        result["flux_data"] = obs_flux
    if obs_mask is not None:
        result["mask"] = obs_mask
    return result
