"""Figures of a time-series fit: the residual image, the profiles of every exposure and the
fitted parameters against time."""

import logging
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np

from enuma._paths import add_suffix, output_paths
from enuma.constants import CM_PER_KM
from enuma.inference.result import FitResult
from enuma.model.forward import model_flux, profile_deviations
from enuma.model.instrument import corrected_wave, resolving_power
from enuma.plotting.spectrum import (
    plot_instrument_diagnostics,
    plot_loss_history,
    plot_param_convergence,
)
from enuma.state import DRY_PREFIX, exposures

__all__ = [
    "plot_timeseries_residuals",
    "plot_timeseries_profiles",
    "plot_timeseries_parameters",
    "plot_timeseries_diagnostics",
]

logger = logging.getLogger(__name__)

_HOURS_PER_DAY = 24.0


def plot_timeseries_residuals(result: FitResult, path: str | os.PathLike, *,
                              std_path: str | os.PathLike | None = None,
                              model: np.ndarray | None = None) -> None:
    """Plot the residual image of every order of a time-series fit, exposure against wavelength.

    The image shows ``resid_n``: ``obs / model`` divided by its mean over the exposures,
    minus 1. Masked pixels are grey.

    A second figure, ``std_path`` (by default ``path`` with ``_std`` before the extension),
    plots the standard deviation of ``resid_n`` over each pixel's unmasked exposures against
    wavelength. ``model`` is the best-fit model (:func:`~enuma.model.forward.model_flux`)
    when already computed.
    """
    if std_path is None:
        std_path = add_suffix(path, "std")
    wave = corrected_wave(result.params, result.context)
    if wave.ndim == 3:                            # a wavelength solution per exposure
        wave = wave.mean(axis=0)
    obs, mask = result.data.flux, result.obs_mask                       # (N, O, P)
    full = np.asarray(model if model is not None
                      else model_flux(result.params, result.context, result.config))
    n_exp, n_orders, _ = obs.shape
    # Masked and zero-model pixels are NaN, and a pixel masked in every exposure has an
    # empty mean and standard deviation: the NaN-aware plotting handles both.
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(mask & (full != 0), obs / full, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid_n = resid / np.nanmean(resid, axis=0, keepdims=True) - 1.0
        resid_std = np.nanstd(resid_n, axis=0)                              # (O, P)

    # A robust colour scale, symmetric about zero and shared by the orders.
    vmax = np.nanpercentile(np.abs(resid_n), 95)
    if not np.isfinite(vmax) or vmax == 0:
        vmax = float(np.nanmax(np.abs(resid_n)) or 1e-3)

    fig, axes = plt.subplots(nrows=n_orders, ncols=1, figsize=(13, max(3.0, 2.6 * n_orders)),
                             sharex=False, constrained_layout=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")
    for o, ax in enumerate(axes):
        image = ax.imshow(resid_n[:, o], aspect="auto", origin="lower", cmap=cmap,
                          vmin=-vmax, vmax=vmax, interpolation="nearest",
                          extent=[float(wave[o][0]), float(wave[o][-1]), -0.5, n_exp - 0.5])
        ax.set_ylabel("Exposure")
        ax.set_title(f"Order {o}")
        ax.grid(False)
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.colorbar(image, ax=axes, pad=0.01).set_label("resid_n")
    fig.savefig(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4), constrained_layout=True)
    ax.plot(wave.T, resid_std.T, color="k", lw=1.2)                 # a line per order
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Residual stddev")
    fig.savefig(std_path)
    plt.close(fig)


def _exposure_profiles(result: FitResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ΔT / T_ref, T (K) and the H2O offset (dex) of every exposure of a time-series fit,
    ``(n_layers, N)`` each (:func:`~enuma.model.forward.profile_deviations`)."""
    profiles = [profile_deviations(p, c)
                for p, c in exposures(result.params, result.context, result.config)]
    return tuple(np.stack(values, axis=1) for values in zip(*profiles))


def _time_axis(result: FitResult) -> tuple[np.ndarray, str]:
    """The exposures' coordinate ``(N,)`` and its label: the hours since the first exposure
    when the MJDs are known, else the exposure index."""
    mjd = result.data.meta.mjd
    if mjd is None:
        return np.arange(result.config.n_exp, dtype=float), "Exposure index"
    return (mjd - mjd[0]) * _HOURS_PER_DAY, "Time since first exp. [hr]"


def _cell_edges(centers: np.ndarray) -> np.ndarray:
    """The edges of the ``pcolormesh`` cells around ``centers``. A lone exposure gets a cell of
    width 1; ``shading="nearest"`` would give it none."""
    if centers.size == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])
    mid = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate([[centers[0] - (mid[0] - centers[0])], mid,
                           [centers[-1] + (centers[-1] - mid[-1])]])


def plot_timeseries_profiles(result: FitResult, path: str | os.PathLike, *,
                             altitude_band_km: tuple[float, float] = (2.0, 40.0)) -> None:
    """Plot the T and H2O profiles of every exposure of a time-series fit.

    Top: the profile of every exposure, coloured by time, and the reference (dashed).
    Bottom: the departures from the reference, ΔT / T_ref (%) and the H2O offset (dex), as
    maps of altitude against time over ``altitude_band_km`` (km), outside which the spectrum
    barely constrains the profiles. A model without H2O has the T panels only.
    """
    ctx = result.context
    t_dev, t_profile, h2o_dex = _exposure_profiles(result)
    z_km = np.asarray(ctx.z_centers) / CM_PER_KM
    x, xlabel = _time_axis(result)
    n_exp = x.size

    norm = plt.Normalize(vmin=float(np.min(x)), vmax=float(np.max(x)))
    cmap = plt.get_cmap("viridis")
    colors = cmap(norm(x))

    # A column for T and, when the model has it, one for H2O.
    has_h2o = "h2o" in ctx.vmr_ref_centers
    n_cols = 2 if has_h2o else 1
    fig, (top, bottom) = plt.subplots(2, n_cols, figsize=(6.5 * n_cols, 9.5), squeeze=False,
                                      constrained_layout=True)

    # Top: a curve per exposure, coloured by time.
    top[0].set(xlim=(190, 300), xlabel="Temperature (K)", ylabel="Altitude (km)",
               title="Temperature profiles")
    profiles = [(t_profile, np.asarray(ctx.t_ref_centers))]
    if has_h2o:
        top[1].set(xscale="log", xlim=(8e-9, 1e0), xlabel="H2O Volume Mixing Ratio",
                   title="H2O VMR profiles")
        vmr_ref = np.asarray(ctx.vmr_ref_centers["h2o"])
        profiles.append((vmr_ref[:, None] * 10.0 ** h2o_dex, vmr_ref))
    for ax, (profile, ref) in zip(top, profiles):
        for i in range(n_exp):
            ax.plot(profile[:, i], z_km, color=colors[i], alpha=0.7, lw=1)
        ax.plot(ref, z_km, "k--", lw=1.6, alpha=0.8, label="Reference", zorder=6)
        ax.set(yscale="log", ylim=(2, 70))
        ax.legend(fontsize="small", loc="upper right")
        ax.grid(True, alpha=0.3, which="both")
        ax.minorticks_on()
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=top, pad=0.01,
                 location="right").set_label(xlabel)

    # Bottom: the departures from the reference, altitude against time.
    band = (z_km >= altitude_band_km[0]) & (z_km <= altitude_band_km[1])
    x_edges, z_edges = _cell_edges(x), _cell_edges(z_km[band])
    departures = [(100.0 * t_dev[band], "Temperature deviation [%]", "ΔT / T_ref [%]")]
    if has_h2o:
        departures.append((h2o_dex[band], "H2O log10 VMR offset", "H2O dex"))
    for ax, (values, title, label) in zip(bottom, departures):
        vmax = float(np.nanpercentile(np.abs(values), 95)) or 1e-3
        image = ax.pcolormesh(x_edges, z_edges, values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                              shading="flat")
        ax.set(yscale="log", xlabel=xlabel, title=title)
        fig.colorbar(image, ax=ax, pad=0.01).set_label(label)
    bottom[0].set_ylabel("Altitude (km)")

    fig.suptitle(f"Time-series atmospheric profiles ({n_exp} exposures)", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries_parameters(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the fitted parameters of a time-series fit against time.

    The panels show the columns of the free dry species relative to the reference, with
    their ±1σ posterior bands; the mean H2O ratio to the reference, when the model has H2O;
    and the mean ΔT / T_ref (%), both means over the layers the profile modes move. The
    dry-species and H2O panels also show the airmass (dotted). The title gives the shared
    vsini and systemic RV and the mean R.
    """
    params, ctx, config = result.params, result.context, result.config
    x, xlabel = _time_axis(result)
    t_dev, _, h2o_dex = _exposure_profiles(result)
    has_h2o = "h2o" in ctx.vmr_ref_centers
    # The layers the fitted profile modes move, those at 5 % or more of a basis's largest
    # layer amplitude; the others stay near the reference and would dilute the means.
    amp_t = np.linalg.norm(np.asarray(ctx.temp_basis), axis=1)
    active = amp_t >= 0.05 * amp_t.max()
    if has_h2o:
        amp_h = np.linalg.norm(np.asarray(ctx.h2o_basis), axis=1)
        active |= amp_h >= 0.05 * amp_h.max()
    t_col = 100.0 * np.nanmean(t_dev[active], axis=0)          # (N,) percent

    n_panels = 3 if has_h2o else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4), sharex=True,
                             constrained_layout=True)

    # The free dry species only: the others stay at the reference, flat at 1.
    free = result.fit_config.free_species
    dry_sigma = {} if result.profile_info is None else result.profile_info.dry_sigma_dex
    for i, species in enumerate(s for s in result.fit_config.dry_species if s in free):
        color = f"C{i}"
        value = np.ravel(params.dry_vmr_scalars[species])
        per_exp = f"{DRY_PREFIX}{species}" in config.per_exposure
        rel = 10.0 ** value
        band = 10.0 ** dry_sigma.get(species, 0.0)
        if per_exp:
            axes[0].plot(x, rel, ".-", color=color, lw=1.2, label=species)
            if species in dry_sigma:
                axes[0].fill_between(x, rel / band, rel * band, color=color, alpha=0.2, lw=0)
        else:
            axes[0].axhline(float(rel[0]), color=color, ls="--", lw=1.2,
                            label=f"{species} (shared)")
            if species in dry_sigma:
                axes[0].axhspan(float(rel[0]) / band, float(rel[0]) * band, color=color,
                                alpha=0.15, lw=0)
    axes[0].set(ylabel="Dry column / reference", title="Dry-species relative columns")
    axes[0].legend(fontsize="x-small", ncol=2)

    if has_h2o:
        h2o_col = np.nanmean(10.0 ** h2o_dex[active], axis=0)      # (N,) ratio
        axes[1].plot(x, h2o_col, "C0.-", lw=1.2)
        axes[1].set(ylabel="Mean H2O / reference", title="H2O column")

    # The airmass on a twin axis of the dry-species and H2O panels.
    for ax in axes[:-1]:
        twin = ax.twinx()
        twin.plot(x, ctx.airmass, color="0.5", ls=":", lw=1.2, alpha=0.8)
        twin.set_ylabel("airmass", color="0.5", fontsize="small")
        twin.tick_params(axis="y", labelcolor="0.5", labelsize="small")

    axes[-1].plot(x, t_col, "C3.-", lw=1.2)
    axes[-1].set(ylabel=r"Mean $\Delta T/T_{\rm ref}$ [%]", title="Temperature")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        ax.set_xlabel(xlabel)

    # R over the observed span of every order (and exposure), averaged.
    inside = np.abs(np.asarray(ctx.res_x)) <= 1.0
    mean_r = float(np.mean(np.asarray(resolving_power(params, ctx))[..., inside]))
    fig.suptitle(f"Time-series parameters — shared: vsini={np.exp(params.ln_vsini):.2f} km/s, "
                 f"systemic RV={params.rv_systemic:.2f} km/s, mean R≈{mean_r:,.0f}", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries_diagnostics(result: FitResult, output_dir: str | os.PathLike, *,
                                suffix: str = "", model: np.ndarray | None = None) -> None:
    """Write the figures of a time-series fit into ``output_dir``, created if needed: the
    residual image and its spread, the profiles, the parameters, the instrument, the loss
    history and the parameter traces.

    Every file name ends in ``_<suffix>`` when ``suffix`` is given
    (``residuals_<suffix>.pdf``). ``model`` is the best-fit model when already computed.
    """
    path = output_paths(output_dir, suffix)
    plot_timeseries_residuals(result, path("residuals.pdf"),
                              std_path=path("residuals_std.pdf"), model=model)
    plot_timeseries_profiles(result, path("profiles.pdf"))
    plot_timeseries_parameters(result, path("parameters.pdf"))
    plot_instrument_diagnostics(result, path("instrument.pdf"))
    plot_loss_history(result, path("loss_history.pdf"))
    plot_param_convergence(result, path("param_convergence.pdf"))
    logger.info("Saved time-series diagnostics → %s", output_dir)
