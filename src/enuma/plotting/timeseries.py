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
from enuma.model.atmosphere import dry_air_column, zenith_iwv_mm
from enuma.model.forward import integrated_water_vapour, model_flux, profile_deviations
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
    plots the standard deviation of ``resid_n`` over each pixel's unmasked exposures, two at
    least, against wavelength. ``model`` is the best-fit model
    (:func:`~enuma.model.forward.model_flux`) when already computed.
    """
    if std_path is None:
        std_path = add_suffix(path, "std")
    wave = corrected_wave(result.params, result.context)
    if wave.ndim == 3:                            # a wavelength solution per exposure
        wave = wave.mean(axis=0)
    obs, mask = result.data.flux, result.obs_mask                       # (N, O, P)
    model = np.asarray(model if model is not None
                       else model_flux(result.params, result.context, result.config))
    n_exp, n_orders, _ = obs.shape
    # Masked and zero-model pixels are NaN, and a pixel masked in every exposure has an
    # empty mean and standard deviation: the NaN-aware plotting handles both.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid = np.where(mask & (model != 0), obs / model, np.nan)
        resid_n = resid / np.nanmean(resid, axis=0, keepdims=True) - 1.0
        resid_std = np.nanstd(resid_n, axis=0)                              # (O, P)
    resid_std[np.isfinite(resid_n).sum(axis=0) < 2] = np.nan      # one exposure has no scatter

    # A robust colour scale, symmetric about zero and shared by the orders.
    vmax = float(np.nanpercentile(np.abs(resid_n), 95)) or 1e-3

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
    """Plot the fitted parameters of a time-series fit against time, a panel for each of the
    three that the fit frees.

    The panels show the columns of the free dry species relative to the reference, with
    their ±1σ posterior bands; the zenith IWV (mm) of the H2O profile, with that of the
    reference (dashed); and the mean ΔT / T_ref (%), the layers weighted by their air column.
    The dry-species and H2O panels also show the airmass (dotted). The title gives the
    vsini, the systemic RV and the mean R when they are fitted.
    """
    params, ctx, config = result.params, result.context, result.config
    x, xlabel = _time_axis(result)
    free = result.free_sites
    dry = [s for s in result.fit_config.dry_species if f"{DRY_PREFIX}{s}" in free]
    panels = [name for name, fitted in (("dry", dry), ("h2o", "h2o_latent" in free),
                                        ("temperature", "t_latent" in free)) if fitted]
    if not panels:
        logger.info("No free parameter of the atmosphere to plot — skipping %s.", path)
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), sharex=True,
                             squeeze=False, constrained_layout=True)
    axes = dict(zip(panels, axes[0]))

    if "dry" in axes:
        ax = axes["dry"]
        dry_sigma = {} if result.profile_info is None else result.profile_info.dry_sigma_dex
        for i, species in enumerate(dry):
            color = f"C{i}"
            rel = 10.0 ** np.ravel(params.dry_vmr_scalars[species])
            band = 10.0 ** dry_sigma.get(species, 0.0)
            if f"{DRY_PREFIX}{species}" in config.per_exposure:
                ax.plot(x, rel, ".-", color=color, lw=1.2, label=species)
                if species in dry_sigma:
                    ax.fill_between(x, rel / band, rel * band, color=color, alpha=0.2, lw=0)
            else:
                ax.axhline(float(rel[0]), color=color, ls="--", lw=1.2,
                           label=f"{species} (shared)")
                if species in dry_sigma:
                    ax.axhspan(float(rel[0]) / band, float(rel[0]) * band, color=color,
                               alpha=0.15, lw=0)
        ax.set(ylabel="Dry column / reference", title="Dry-species relative columns")
        ax.legend(fontsize="x-small", ncol=2)

    if "h2o" in axes:
        ax = axes["h2o"]
        ax.plot(x, [integrated_water_vapour(p, c) for p, c in exposures(params, ctx, config)],
                "C0.-", lw=1.2)
        ax.axhline(zenith_iwv_mm(ctx.vmr_ref_centers["h2o"], ctx.p_ref_boundaries),
                   color="k", ls="--", lw=1.2, alpha=0.6, label="Reference")
        ax.set(ylabel="Zenith IWV (mm)", title="H2O column")
        ax.legend(fontsize="x-small")

    # The airmass on a twin axis of the dry-species and H2O panels.
    for name in ("dry", "h2o"):
        if name in axes:
            twin = axes[name].twinx()
            twin.plot(x, ctx.airmass, color="0.5", ls=":", lw=1.2, alpha=0.8)
            twin.set_ylabel("airmass", color="0.5", fontsize="small")
            twin.tick_params(axis="y", labelcolor="0.5", labelsize="small")

    if "temperature" in axes:
        t_dev, _, _ = _exposure_profiles(result)
        t_mean = 100.0 * np.average(t_dev, axis=0,
                                    weights=dry_air_column(np.asarray(ctx.p_ref_boundaries)))
        axes["temperature"].plot(x, t_mean, "C3.-", lw=1.2)
        axes["temperature"].set(ylabel=r"Mean $\Delta T/T_{\rm ref}$ [%]", title="Temperature")

    for ax in axes.values():
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        ax.set_xlabel(xlabel)

    fitted = []
    if "ln_vsini" in free:
        fitted.append(f"vsini={np.exp(params.ln_vsini):.2f} km/s")
    if "rv_systemic" in free:
        fitted.append(f"systemic RV={params.rv_systemic:.2f} km/s")
    if "resolution_level" in free:
        # R over the observed span of every order (and exposure), averaged.
        inside = np.abs(np.asarray(ctx.res_x)) <= 1.0
        mean_r = float(np.mean(np.asarray(resolving_power(params, ctx))[..., inside]))
        fitted.append(f"mean R≈{mean_r:,.0f}")
    fig.suptitle("Time-series parameters" + (" — " + ", ".join(fitted) if fitted else ""),
                 fontsize=12)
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
