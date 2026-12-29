"""Figures of a single-exposure fit, and the instrument, loss and convergence figures that
the time-series diagnostics share."""

import logging
import math
import os

import matplotlib.pyplot as plt
import numpy as np

from enuma._paths import output_paths
from enuma.constants import CM_PER_KM
from enuma.inference.result import FitResult
from enuma.model.forward import continuum_flux, model_flux, profile_deviations, telluric_flux
from enuma.model.instrument import corrected_wave, legendre_polyval, resolving_power

__all__ = [
    "STYLE",
    "plot_spectrum",
    "plot_profiles",
    "plot_instrument_diagnostics",
    "plot_loss_history",
    "plot_param_convergence",
    "plot_spectrum_diagnostics",
]

logger = logging.getLogger(__name__)

#: The rcParams of the single-exposure figures, for ``plt.style.context(STYLE, after_reset=True)``.
STYLE = {
    "font.size": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "ytick.right": True,
    "xtick.top": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "lines.linewidth": 1.0,
    "image.origin": "lower",
    "image.cmap": "magma",
    "savefig.dpi": 300,
}


@plt.style.context(STYLE, after_reset=True)
def plot_spectrum(result: FitResult, path: str | os.PathLike, *,
                  model: np.ndarray | None = None,
                  telluric: np.ndarray | None = None) -> None:
    """Plot the spectrum of a single-exposure fit and its residuals, three orders per row.

    The flux panels show the observed flux, the best-fit model, the telluric transmission
    and the continuum; the residual panels show observed − model on the pixels the
    likelihood used, with the RMS of each order. ``model`` and ``telluric`` are the
    best-fit model and telluric transmission (:func:`~enuma.model.forward.model_flux`,
    :func:`~enuma.model.forward.telluric_flux`) when already computed.
    """
    params, ctx, config = result.params, result.context, result.config
    model = np.asarray(model if model is not None else model_flux(params, ctx, config))
    telluric = np.asarray(telluric if telluric is not None
                          else telluric_flux(params, ctx, config))
    wave = corrected_wave(params, ctx)
    continuum = np.asarray(continuum_flux(params, ctx))
    obs, mask = result.data.flux, result.obs_mask
    residuals = np.where(mask, obs - model, np.nan)                         # (O, P)

    n_orders = obs.shape[0]
    orders_per_row = 3
    n_rows = math.ceil(n_orders / orders_per_row)
    fig, axes = plt.subplots(n_rows * 2, 1, figsize=(14, 3.0 * n_rows), constrained_layout=True)
    for row, (fx, rx) in enumerate(axes.reshape(n_rows, 2)):
        rx.sharex(fx)
        orders = range(row * orders_per_row, min(n_orders, (row + 1) * orders_per_row))
        blue, red = min(wave[o][0] for o in orders), max(wave[o][-1] for o in orders)
        level = {}                      # the line of each order's RMS label, from the top
        for i in orders:
            # Labels on the first order only, so that the legend lists every curve once.
            lab_obs, lab_model, lab_tell, lab_cont = (
                ("Observed Data", "Optimized Model", "Telluric Transmission", "Fitted Continuum")
                if i == 0 else (None,) * 4)
            fx.plot(wave[i], obs[i], "k-", label=lab_obs, alpha=0.9, linewidth=1)
            fx.plot(wave[i], model[i], "C1-", label=lab_model, alpha=0.9, linewidth=1)
            fx.plot(wave[i], telluric[i], "C0-", label=lab_tell, alpha=0.7, linewidth=1)
            rx.plot(wave[i], residuals[i], "C1-", alpha=0.8, linewidth=1)
            fx.plot(wave[i], continuum[i], "C2:", label=lab_cont, alpha=0.8, linewidth=1)
            label = (f"RMS: {np.sqrt(np.nanmean(residuals[i] ** 2)) * 100:.2f}%"
                     if mask[i].any() else "all pixels masked")
            # Each label starts at the blue end of its order, below those that start nearby.
            level[i] = 1 + max((level[j] for j in level
                                if abs(wave[j][0] - wave[i][0]) < 0.15 * (red - blue)), default=-1)
            rx.annotate(label, (wave[i][0], 0.85 - 0.15 * level[i]),
                        xycoords=("data", "axes fraction"),
                        xytext=(20, 0), textcoords="offset points", fontsize="small", color="k")

        rx.set_xlim(float(blue), float(red))
        if mask[orders].any():
            ymax = np.nanquantile(np.abs(residuals[orders]), 0.99) * 2.0
            rx.set_ylim(-ymax, ymax)
        fx.set_ylabel("Flux")
        fx.tick_params(labelbottom=False)
        rx.set_ylabel("Obs. - Mod.")
        for ax in (fx, rx):
            ax.grid(True, alpha=0.25)
            ax.minorticks_on()
        if row == 0:
            fx.legend(fontsize="small")

    axes[-1].set_xlabel("Wavelength (nm)")
    fig.savefig(path)
    plt.close(fig)


@plt.style.context(STYLE, after_reset=True)
def plot_profiles(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the VMR profiles (left) and the temperature profile (right) of a single-exposure
    fit: the reference (dashed) and the fitted profile (solid) of every free species.

    The fitted profiles are those of the forward model
    (:func:`~enuma.model.forward.profile_deviations`). With ``result.profile_info``, bands
    show the ±1σ prior about the reference (light) and the ±1σ posterior about the fit
    (dark), and the legend gives the change of each fitted dry-species column from the
    reference, with its posterior σ, in percent.
    """
    params, ctx, profile_info = result.params, result.context, result.profile_info
    z_km = np.asarray(ctx.z_centers) / CM_PER_KM
    _, t_fit, h2o_dex = profile_deviations(params, ctx)

    fig, (ax_vmr, ax_t) = plt.subplots(1, 2, figsize=(10, 5))
    ax_t.sharey(ax_vmr)

    # VMR: H2O with its offset (dex) per layer, the dry species with their scalar offset.
    offsets = {"h2o": h2o_dex, **params.dry_vmr_scalars}
    curves = [(s, dex) for s, dex in offsets.items() if s in result.fit_config.free_species]
    dry_sigma = {} if profile_info is None else profile_info.dry_sigma_dex
    for i, (species, dex) in enumerate(curves):
        color = f"C{i}"
        ref = np.asarray(ctx.vmr_ref_centers[species])
        fit = ref * 10.0 ** np.asarray(dex)
        label = species
        if species in dry_sigma:
            # The column relative to the reference, 10^δ, as a change in percent ± σ.
            ratio = 10.0 ** float(np.ravel(dex)[0])
            label = (f"{species} {100.0 * (ratio - 1.0):+.2f} ± "
                     f"{100.0 * np.log(10.0) * ratio * dry_sigma[species]:.2f}%")
            ax_vmr.fill_betweenx(z_km, fit * 10 ** -dry_sigma[species],
                                 fit * 10 ** dry_sigma[species], color=color, alpha=0.35,
                                 linewidth=0)
        ax_vmr.plot(fit, z_km, color=color, linestyle="-", linewidth=1, label=label)
        ax_vmr.plot(ref, z_km, color=color, linestyle="--", alpha=0.6)
        if species == "h2o" and profile_info is not None:
            prior, post = profile_info.h2o_sigma_prior_dex, profile_info.h2o_sigma_dex
            ax_vmr.fill_betweenx(z_km, ref * 10 ** -prior, ref * 10 ** prior, color=color,
                                 alpha=0.12, linewidth=0)
            ax_vmr.fill_betweenx(z_km, fit * 10 ** -post, fit * 10 ** post, color=color,
                                 alpha=0.35, linewidth=0)
    ax_vmr.plot([], [], color="0.4", linestyle="--", label="initial")
    ax_vmr.set(xscale="log", yscale="log", xlim=(8e-9, 1e0), ylim=(2, 70),
               xlabel="Volume Mixing Ratio", ylabel="Altitude (km)",
               title="Vertical VMR Profiles")
    ax_vmr.legend(loc="upper right", fontsize="small")
    ax_vmr.grid(True, alpha=0.3, which="both")
    ax_vmr.minorticks_on()

    # Temperature.
    t_ref, t_fit = np.asarray(ctx.t_ref_centers), np.asarray(t_fit)
    ax_t.plot(t_fit, z_km, color="k", linestyle="-", linewidth=1, label="Fitted")
    ax_t.plot(t_ref, z_km, color="k", linestyle="--", linewidth=1, alpha=0.6, label="Initial")
    if profile_info is not None:
        prior, post = profile_info.temp_sigma_prior_k, profile_info.temp_sigma_k
        ax_t.fill_betweenx(z_km, t_ref - prior, t_ref + prior, color="k", alpha=0.08,
                           linewidth=0, label="Prior ±1σ")
        ax_t.fill_betweenx(z_km, t_fit - post, t_fit + post, color="k", alpha=0.3,
                           linewidth=0, label="Posterior ±1σ")
    ax_t.set(xlim=(190, 300), yscale="log", xlabel="Temperature (K)",
             title="Temperature Profile")
    ax_t.legend(loc="upper right", fontsize="small")
    ax_t.grid(True, alpha=0.3, which="both")
    ax_t.minorticks_on()

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_instrument_diagnostics(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the fitted resolving power R and the wavelength shift of every order against
    pixel; for a night, those of the night-mean coefficients."""
    params, ctx, config = result.params, result.context, result.config
    # The night mean of the coefficients fitted per exposure.
    params = params._replace(**{
        name: np.asarray(getattr(params, name)).mean(axis=0)
        for name in ("resolution_level", "resolution_coeffs", "wave_coeffs")
        if name in config.per_exposure})
    n_orders, n_pixels = ctx.obs_wave.shape

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    pixels = np.arange(n_pixels)
    model_wave = np.asarray(ctx.model_wave)
    wave = corrected_wave(params, ctx)
    order_start = np.asarray(ctx.order_start_idx)
    # The shift of the wavelength solution (pixels), on every order's pixels.
    shift = legendre_polyval(np.asarray(params.wave_coeffs), np.asarray(ctx.obs_wave_norm))
    # R on every order's model chunk.
    resolution = np.asarray(resolving_power(params, ctx))
    for i in range(n_orders):
        # R mapped from the order's model chunk onto its pixels.
        start = int(order_start[i])
        chunk = model_wave[start: start + config.order_size]
        color = plt.cm.viridis(i / max(1, n_orders - 1))
        ax1.plot(pixels, np.interp(wave[i], chunk, resolution[i]), color=color, alpha=0.8,
                 label=f"Order {i}")
        ax2.plot(pixels, shift[i], color=color, alpha=0.8)

    ax1.set_ylabel("Spectral Resolution ($R$)")
    ax1.set_title("Fitted Spectral Resolution per Order")
    ax1.grid(True, alpha=0.3)
    ax1.minorticks_on()
    if n_orders <= 10:
        ax1.legend(fontsize="small", ncol=2, loc="best")
    else:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis,
                                   norm=plt.Normalize(vmin=0, vmax=n_orders - 1))
        fig.colorbar(sm, ax=[ax1, ax2], pad=0.02).set_label("Order index")

    ax2.set_xlabel("Pixel Number")
    ax2.set_ylabel("Wavelength Shift (pixels)")
    ax2.set_title("Wavelength Solution Shift")
    ax2.grid(True, alpha=0.3)
    ax2.minorticks_on()

    fig.savefig(path)
    plt.close(fig)


def plot_param_convergence(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the value of every free site against iteration, a panel per site and a line per
    scalar component; a converged fit has flat tails. A loaded fit has no traces to plot."""
    history = result.param_history
    if not history:
        logger.info("No parameter history to plot — skipping %s.", path)
        return

    names = list(history)
    ncols = min(3, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 2.6 * nrows), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        trace = np.asarray(history[name])
        flat = trace.reshape(trace.shape[0], -1)
        ax.plot(flat, lw=0.7, alpha=0.7, marker=".", ms=3)
        ax.set_title(f"{name}  (n={flat.shape[1]})", fontsize=9)
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Parameter convergence traces", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss_history(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the loss above its final value against iteration, on a log scale, so that the
    early drop does not hide the convergence."""
    losses = np.asarray(result.losses, dtype=float)
    if losses.size == 0:
        logger.info("No loss history to plot — skipping %s.", path)
        return

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    above = losses - losses[-1]
    shown = above > 0
    ax.plot(np.arange(losses.size)[shown], above[shown], color="tab:blue", lw=1.2,
            marker="o", ms=3)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss − final loss")
    ax.set_title(f"final loss = {losses[-1]:.7g}  ({losses.size - 1} iterations)")
    ax.grid(True, alpha=0.3, which="both")
    ax.minorticks_on()

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_spectrum_diagnostics(result: FitResult, output_dir: str | os.PathLike, *,
                              suffix: str = "", model: np.ndarray | None = None,
                              telluric: np.ndarray | None = None) -> None:
    """Write the figures of a single-exposure fit into ``output_dir``, created if needed, in
    the style ``STYLE``: the spectrum, the profiles, the instrument, the loss history and the
    parameter traces.

    Every file name ends in ``_<suffix>`` when ``suffix`` is given
    (``fit_instrument_<suffix>.png``). ``model`` and ``telluric`` go to
    :func:`plot_spectrum`.
    """
    path = output_paths(output_dir, suffix)
    plot_spectrum(result, path("best_fit_spectrum.png"), model=model, telluric=telluric)
    plot_profiles(result, path("fit_atm_profile.png"))
    with plt.style.context(STYLE, after_reset=True):
        plot_instrument_diagnostics(result, path("fit_instrument.png"))
        plot_loss_history(result, path("fit_loss_history.png"))
        plot_param_convergence(result, path("fit_param_convergence.png"))
    logger.info("Saved single-exposure diagnostics → %s", output_dir)
