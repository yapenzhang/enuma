"""Figures of the learned stellar template (``stellar_model="gp"``): the template, the
night-mean residual and the history of the template fit."""

import logging
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np

from enuma._paths import output_paths
from enuma.inference.result import FitResult
from enuma.model.forward import model_flux
from enuma.model.instrument import corrected_wave

__all__ = [
    "plot_stellar_template",
    "plot_static_residuals",
    "plot_stellar_history",
    "plot_stellar_diagnostics",
]

logger = logging.getLogger(__name__)


def plot_stellar_template(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the learned stellar template of every order, in the stellar rest frame.

    Each panel shows the posterior mean with its ±1σ band and the reference spectrum, the
    prior mean. Grey bands mark the nodes the data barely constrain (posterior σ above half
    the prior σ), e.g. under saturated telluric lines, where the template falls back to the
    reference.
    """
    template = result.stellar
    n_orders = template.wave.shape[0]
    fig, axes = plt.subplots(n_orders, 1, figsize=(13, max(3.0, 2.4 * n_orders)),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for o, ax in enumerate(axes):
        ok = np.isfinite(template.wave[o])
        w, f, s = template.wave[o][ok], template.flux[o][ok], template.sigma[o][ok]
        ax.plot(w, template.reference[o][ok], "--", color="C1", lw=0.8,
                label="reference (prior mean)")
        ax.fill_between(w, f - s, f + s, color="C0", alpha=0.35, lw=0)
        ax.plot(w, f, color="C0", lw=0.9, label="learned template")
        weak = np.isfinite(s) & (s > 0.5 * template.prior_sigma[o][ok])
        ax.fill_between(w, 0, 1, where=weak, transform=ax.get_xaxis_transform(),
                        color="0.85", alpha=0.6, lw=0)
        if w.size:                          # an all-masked order may have no nodes
            ax.set_xlim(w[0], w[-1])
        ax.set_ylabel("Normalised flux")
        ax.set_title(f"Order {o}: prior σ = {template.hyper['sigma'][o]:.3f}, "
                     f"α = {template.hyper['alpha'][o]:.2f}, "
                     f"ℓ = {template.hyper['ell_kms'][o]:.2f} km/s", fontsize="medium")
    axes[0].legend(fontsize="small", ncol=2, loc="lower left")
    axes[-1].set_xlabel("Rest-frame wavelength (nm)")
    fig.suptitle(f"Learned stellar template (RV = {template.rv_kms:.2f} km/s)", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_static_residuals(result: FitResult, path: str | os.PathLike, *,
                          model: np.ndarray | None = None) -> None:
    """Plot the night-mean residual ``obs / model − 1`` of every order of a time-series fit,
    with the noise of the mean (``median σ / √N``).

    A model that fits to the noise leaves a mean residual at that noise; a mismatched
    stellar template leaves line-shaped structure. The time-series residual image divides
    this mean out. ``model`` is the best-fit model (:func:`~enuma.model.forward.model_flux`)
    when already computed.
    """
    wave = corrected_wave(result.params, result.context)
    if wave.ndim == 3:                            # a wavelength solution per exposure
        wave = wave.mean(axis=0)
    obs, err, mask = result.data.flux, result.data.err, result.obs_mask    # (N, O, P)
    model = np.asarray(model if model is not None
                       else model_flux(result.params, result.context, result.config))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid = np.where(mask & (model != 0), obs / model - 1.0, np.nan)
        mean = np.nanmean(resid, axis=0)                                    # (O, P)
        n_ok = np.sum(np.isfinite(resid), axis=0)
        noise = np.nanmedian(np.where(mask, err / np.abs(model), np.nan), axis=0) / np.sqrt(
            np.maximum(n_ok, 1))

    n_orders = wave.shape[0]
    fig, axes = plt.subplots(n_orders, 1, figsize=(13, max(3.0, 2.0 * n_orders)),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for o, ax in enumerate(axes):
        ax.plot(wave[o], mean[o], color="k", lw=0.7)
        ax.fill_between(wave[o], -noise[o], noise[o], color="C0", alpha=0.3, lw=0)
        ax.axhline(0.0, color="0.5", lw=0.6)
        ax.set_ylabel("⟨obs/model⟩ − 1")
        if mask[:, o].any():
            rms = float(np.sqrt(np.nanmean(mean[o] ** 2)))
            ax.set_title(f"Order {o}: static rms {100 * rms:.2f} %, noise of the mean "
                         f"{100 * float(np.nanmedian(noise[o])):.2f} %", fontsize="medium")
        else:
            ax.set_xlim(wave[o][0], wave[o][-1])        # no curve to set the limits
            ax.set_title(f"Order {o}: all pixels masked", fontsize="medium")
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.savefig(path)
    plt.close(fig)


def plot_stellar_history(result: FitResult, path: str | os.PathLike) -> None:
    """Plot the star steps of the template fit: the evidence, the medians over the orders of
    the prior's ℓ and σ, and the dry-species columns of every night."""
    history = result.stellar_history
    rounds = np.array([h["round"] for h in history])
    neg2 = np.array([h["neg2_lnz"] for h in history])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)

    axes[0].plot(rounds, neg2 - neg2.min(), "o-", color="C0")
    axes[0].set(xlabel="Star step", ylabel="−2 ln Z − min", title="Evidence")

    axes[1].plot(rounds, [np.median(h["ell_kms"]) for h in history], "o-", color="C1")
    axes[1].set(xlabel="Star step", ylabel="median ℓ (km/s)", title="Prior hyperparameters")
    twin = axes[1].twinx()
    twin.plot(rounds, [np.median(h["sigma"]) for h in history], "s--", color="C2")
    twin.set_ylabel("median prior σ", color="C2")

    for night, columns in enumerate(history[0]["dry"]):
        for j, species in enumerate(columns):
            values = [10.0 ** np.mean(h["dry"][night][species]) for h in history]
            axes[2].plot(rounds, values, "o", color=f"C{j}",
                         ls="-" if night == 0 else ":", label=f"{species} (night {night})")
    axes[2].set(xlabel="Star step", ylabel=r"Dry column $10^{\rm dex}$",
                title="Dry-species columns")
    axes[2].legend(fontsize="x-small", ncol=2)
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_stellar_diagnostics(result: FitResult, output_dir: str | os.PathLike, *,
                             suffix: str = "", model: np.ndarray | None = None) -> None:
    """Write the figures of a fit with a learned template into ``output_dir``, created if
    needed: the template, the night-mean residual and, when there is one, the history.

    Every file name ends in ``_<suffix>`` when ``suffix`` is given
    (``stellar_template_<suffix>.pdf``). ``model`` is the best-fit model when already
    computed.
    """
    path = output_paths(output_dir, suffix)
    plot_stellar_template(result, path("stellar_template.pdf"))
    plot_static_residuals(result, path("static_residuals.pdf"), model=model)
    if result.stellar_history:
        plot_stellar_history(result, path("stellar_history.pdf"))
    logger.info("Saved learned-template diagnostics → %s", output_dir)
