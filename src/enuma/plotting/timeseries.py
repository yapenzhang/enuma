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
    plots the standard deviation of ``resid_n`` over the exposures against wavelength.
    ``model`` is the best-fit model (:func:`~enuma.model.forward.model_flux`) when already
    computed.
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
    # empty mean: the NaN-aware plotting handles both.
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(mask & (full != 0), obs / full, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid_n = resid / np.nanmean(resid, axis=0, keepdims=True) - 1.0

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
    ax.plot(wave.ravel(), np.std(resid_n, axis=0).ravel(), color="k", lw=1.2)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Residual stddev")
    fig.savefig(std_path)
    plt.close(fig)
    logger.info("Saved time-series residual diagnostic → %s, %s", path, std_path)


def _timeseries_profiles(result: FitResult) -> dict[str, np.ndarray]:
    """The T and H2O profiles of every exposure of a time-series fit, as the forward model
    expands them (:func:`~enuma.model.forward.profile_deviations`).

    Returns NumPy arrays by name: ``z_km``, ``t_ref`` and ``vmr_ref_h2o``, ``(n_layers,)``;
    ``t_dev`` (ΔT / T_ref), ``t_profile``, ``h2o_dex`` and ``h2o_vmr``, ``(n_layers, N)``;
    and ``active``, the layers the fitted profile modes move.
    """
    ctx = result.context
    z_km = np.asarray(ctx.z_centers) / CM_PER_KM
    t_ref = np.asarray(ctx.t_ref_centers)
    vmr_ref_h2o = np.asarray(ctx.vmr_ref_centers["h2o"])

    expanded = [profile_deviations(p, c) for p, c in exposures(result.params, ctx, result.config)]
    # (n_layers, N) each: the T deviation, the T profile and the H2O deviation (dex).
    t_dev, t_profile, h2o_dex = (np.stack([np.asarray(e[k]) for e in expanded], axis=1)
                                 for k in range(3))
    h2o_vmr = vmr_ref_h2o[:, None] * (10.0 ** h2o_dex)

    # The layers the fitted profile modes move, those at 5 % or more of a basis's largest
    # layer amplitude; the others stay near the reference and would dilute the means.
    amp_t = np.linalg.norm(np.asarray(ctx.temp_basis), axis=1)
    amp_h = np.linalg.norm(np.asarray(ctx.h2o_basis), axis=1)
    active = (amp_t >= 0.05 * amp_t.max()) | (amp_h >= 0.05 * amp_h.max())
    return dict(z_km=z_km, t_ref=t_ref, vmr_ref_h2o=vmr_ref_h2o, t_dev=t_dev,
                t_profile=t_profile, h2o_dex=h2o_dex, h2o_vmr=h2o_vmr, active=active)


def _time_axis(result: FitResult) -> tuple[np.ndarray, str]:
    """The exposures' coordinate ``(N,)`` and its label: the hours since the first exposure
    when the MJDs are known, else the exposure index."""
    n_exp = result.config.n_exp
    mjd = result.data.meta.mjd
    if mjd is not None and np.asarray(mjd).size == n_exp:
        mjd = np.asarray(mjd, dtype=float)
        return (mjd - mjd[0]) * _HOURS_PER_DAY, "Time since first exp. [hr]"
    return np.arange(n_exp, dtype=float), "Exposure index"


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
    barely constrains the profiles.
    """
    prof = _timeseries_profiles(result)
    x, xlabel = _time_axis(result)
    z_km = prof["z_km"]
    n_exp = prof["t_profile"].shape[1]

    norm = plt.Normalize(vmin=float(np.min(x)), vmax=float(np.max(x)))
    cmap = plt.get_cmap("viridis")
    colors = cmap(norm(x))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)

    # Top: a curve per exposure, coloured by time.
    ax_t = axes[0, 0]
    for i in range(n_exp):
        ax_t.plot(prof["t_profile"][:, i], z_km, color=colors[i], alpha=0.7, lw=1)
    ax_t.plot(prof["t_ref"], z_km, "k--", lw=1.6, alpha=0.8, label="Reference", zorder=6)
    ax_t.set(xlim=(190, 300), yscale="log", ylim=(2, 70), xlabel="Temperature (K)",
             ylabel="Altitude (km)", title="Temperature profiles")
    ax_t.legend(fontsize="small", loc="upper right")
    ax_t.grid(True, alpha=0.3, which="both")
    ax_t.minorticks_on()

    ax_h = axes[0, 1]
    for i in range(n_exp):
        ax_h.plot(prof["h2o_vmr"][:, i], z_km, color=colors[i], alpha=0.7, lw=1)
    ax_h.plot(prof["vmr_ref_h2o"], z_km, "k--", lw=1.6, alpha=0.8, label="Reference", zorder=6)
    ax_h.set(xscale="log", yscale="log", xlim=(8e-9, 1e0), ylim=(2, 70),
             xlabel="H2O Volume Mixing Ratio", title="H2O VMR profiles")
    ax_h.legend(fontsize="small", loc="upper right")
    ax_h.grid(True, alpha=0.3, which="both")
    ax_h.minorticks_on()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=[axes[0, 0], axes[0, 1]], pad=0.01, location="right").set_label(xlabel)

    # Bottom: the departures from the reference, altitude against time.
    band = (z_km >= altitude_band_km[0]) & (z_km <= altitude_band_km[1])
    x_edges, z_edges = _cell_edges(x), _cell_edges(z_km[band])
    tdev_pct = 100.0 * prof["t_dev"][band, :]
    vmax_t = float(np.nanpercentile(np.abs(tdev_pct), 95)) or 1e-3
    im_t = axes[1, 0].pcolormesh(x_edges, z_edges, tdev_pct, cmap="RdBu_r",
                                 vmin=-vmax_t, vmax=vmax_t, shading="flat")
    axes[1, 0].set(yscale="log", xlabel=xlabel, ylabel="Altitude (km)",
                   title="Temperature deviation [%]")
    fig.colorbar(im_t, ax=axes[1, 0], pad=0.01).set_label("ΔT / T_ref [%]")

    hdex = prof["h2o_dex"][band, :]
    vmax_h = float(np.nanpercentile(np.abs(hdex), 95)) or 1e-3
    im_h = axes[1, 1].pcolormesh(x_edges, z_edges, hdex, cmap="RdBu_r",
                                 vmin=-vmax_h, vmax=vmax_h, shading="flat")
    axes[1, 1].set(yscale="log", xlabel=xlabel, title="H2O log10 VMR offset")
    fig.colorbar(im_h, ax=axes[1, 1], pad=0.01).set_label("H2O dex")

    fig.suptitle(f"Time-series atmospheric profiles ({n_exp} exposures)", fontsize=12)
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved time-series profiles → %s", path)


def plot_timeseries_parameters(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the fitted parameters of a time-series fit against time.

    The panels show the columns of the free dry species relative to the reference, with
    their ±1σ posterior bands; the mean H2O ratio to the reference; and the mean ΔT / T_ref
    (%), both means over the layers the profile modes move. The first two panels also show
    the airmass (dotted). The title gives the shared vsini and systemic RV and the mean R.
    """
    params, ctx, config = result.params, result.context, result.config
    x, xlabel = _time_axis(result)
    prof = _timeseries_profiles(result)
    active = prof["active"]

    airmass = np.asarray(ctx.airmass).reshape(-1)
    h2o_col = np.nanmean(10.0 ** prof["h2o_dex"][active, :], axis=0)  # (N,) ratio
    t_col = 100.0 * np.nanmean(prof["t_dev"][active, :], axis=0)      # (N,) percent

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, constrained_layout=True)

    # The free dry species only: the others stay at the reference, flat at 1.
    free = result.fit_config.free_species
    dry_sigma = {} if result.profile_info is None else result.profile_info.dry_sigma_dex
    for i, species in enumerate(s for s in result.fit_config.dry_species if s in free):
        color = f"C{i % 10}"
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

    axes[1].plot(x, h2o_col, "C0.-", lw=1.2)
    axes[1].set(ylabel="Mean H2O / reference", title="H2O column")

    # The airmass on a twin axis of the dry-species and H2O panels.
    for ax in axes[:2]:
        twin = ax.twinx()
        twin.plot(x, airmass, color="0.5", ls=":", lw=1.2, alpha=0.8)
        twin.set_ylabel("airmass", color="0.5", fontsize="small")
        twin.tick_params(axis="y", labelcolor="0.5", labelsize="small")

    axes[2].plot(x, t_col, "C3.-", lw=1.2)
    axes[2].set(ylabel=r"Mean $\Delta T/T_{\rm ref}$ [%]", title="Temperature")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        ax.set_xlabel(xlabel)

    vsini = float(np.exp(np.asarray(params.ln_vsini)))
    rv_sys = float(np.ravel(params.rv_systemic)[0])
    # R over the observed span of every order (and exposure), averaged.
    inside = np.abs(np.asarray(ctx.res_x)) <= 1.0
    mean_r = float(np.mean(np.asarray(resolving_power(params, ctx))[..., inside]))
    fig.suptitle(f"Time-series parameters — shared: vsini={vsini:.2f} km/s, "
                 f"systemic RV={rv_sys:.2f} km/s, mean R≈{mean_r:,.0f}", fontsize=12)
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved time-series parameter timelines → %s", path)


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
