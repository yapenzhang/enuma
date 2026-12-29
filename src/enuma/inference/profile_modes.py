"""Profile modes: the directions of the T and H2O profiles that a spectrum measures.

In the notation of :mod:`enuma.inference.information`, a profile ``k`` retrieved jointly
with every other free element ``r`` has ``K̃ = S_y^-½ K_k S_a,k^½ = U Λ Vᵀ``, with
``S_y = S_ε + K_r S_a,r K_rᵀ``. In prior-whitened coordinates, ``x_p = S_a^½ z``, the
spectrum measures the component of ``z`` along ``v_i`` ``λ_i²`` times as precisely as the
prior knows it: its retrieval variance is ``1 / (1 + λ_i²)``. The fit retrieves each profile
on its modes with ``λ_i ≥ profile_min_singular_value``, ``x_p = S_a^½ V_k w`` with
``w ~ N(0, I)`` (:func:`select_profile_modes`); the other components stay at the a priori,
so that a profile cannot drift where the spectrum carries no information.
"""

import logging
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.constants import CM_PER_KM
from enuma.inference.information import (
    PROFILES,
    Information,
    best_fit_information,
    information_at,
    middle_exposure,
)
from enuma.inference.sites import partition_sites
from enuma.model.atmosphere import zenith_iwv_mm
from enuma.model.forward import layer_properties
from enuma.state import DRY_PREFIX, ModelConfig, ModelContext, sites_to_params

__all__ = [
    "ProfileInfo",
    "select_profile_modes",
    "profile_posterior",
]

logger = logging.getLogger(__name__)


def _prewhitened_svd(KtSeK: np.ndarray, Sa_sqrt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Singular values ``λ`` (descending) and right singular vectors ``V`` of
    ``K̃ = S_ε^-½ K S_a^½``, from the eigenvectors of
    ``K̃ᵀ K̃ = S_a^½ᵀ Kᵀ S_ε⁻¹ K S_a^½ = V Λ² Vᵀ``.

    ``K̃``, a row per pixel, is never formed, and the ``Kᵀ S_ε⁻¹ K`` given may be a
    marginal one, ``K_kᵀ S_y⁻¹ K_k``. Squaring the condition number loses only ``λ`` below
    about 1e-8 ``λ_max``.
    """
    KtK_tilde = Sa_sqrt.T @ KtSeK @ Sa_sqrt
    lam2, V = np.linalg.eigh(0.5 * (KtK_tilde + KtK_tilde.T))
    return np.sqrt(np.clip(lam2[::-1], 0.0, None)), V[:, ::-1]


def select_profile_modes(ctx: ModelContext, config: ModelConfig, err: np.ndarray,
                         mask: np.ndarray, fit_config: FitConfig) -> ModelContext:
    """``ctx`` with the basis of each free profile restricted to the modes the data measure,
    ``λ ≥ fit_config.profile_min_singular_value`` (at least one; every mode when it is
    None), each signed so that its largest layer entry is positive.

    ``K`` is taken with every site at its prior mean (for a night at its middle exposure),
    so the modes depend on the data only through the noise ``err`` and the pixel ``mask``.
    A pinned profile keeps ``S_a^½`` as its basis.
    """
    fixed, free = partition_sites(ctx, config, fit_config)
    if not any(site in free for _, site, _ in PROFILES):
        return ctx
    info = information_at(sites_to_params({**fixed, **free}), ctx, config, err, mask,
                          tuple(free))
    min_singular_value = fit_config.profile_min_singular_value
    bases = {}
    for label, site, prefix in PROFILES:
        if site not in free:
            continue
        Sa_sqrt = np.asarray(getattr(ctx, f"{prefix}_prior_chol"))
        lam, V = _prewhitened_svd(info.marginal(site), Sa_sqrt)
        k = (V.shape[1] if min_singular_value is None
             else max(1, int(np.sum(lam >= min_singular_value))))
        basis = Sa_sqrt @ V[:, :k]
        peak = basis[np.argmax(np.abs(basis), axis=0), np.arange(k)]
        bases[f"{prefix}_basis"] = jnp.asarray(basis * np.sign(peak))
        lam2 = lam ** 2
        dofs = lam2 / (1.0 + lam2)                      # each mode's share of d_s
        shown = ", ".join(f"{x:.3g}" for x in lam[:min(k, 6)]) + (", …" if k > 6 else "")
        nxt = f"; next {lam[k]:.2g}" if k < lam.size else ""
        logger.info("%s profile: %d of %d modes fitted (singular values %s%s), DOFS %.2f "
                    "of %.2f.", label, k, lam.size, shown, nxt, dofs[:k].sum(), dofs.sum())
    return ctx._replace(**bases)


class ProfileInfo(NamedTuple):
    """What a best fit measures of the atmosphere (:func:`profile_posterior`): the T and H2O
    profiles and the dry-species columns, per exposure for what the fit fits per exposure,
    over the night for what it shares. A profile the fit pins has its prior σ, ``λ = 0``
    and no modes."""

    #: ``(n_layers,)`` altitudes of the layer centres (km).
    z_km: np.ndarray
    #: ``(n_layers,)`` prior σ of T, ``√diag S_a`` (K).
    temp_sigma_prior_k: np.ndarray
    #: ``(n_layers,)`` retrieval σ of T, ``√diag Ŝ`` (K).
    temp_sigma_k: np.ndarray
    #: ``(n_layers,)`` diagonal of the averaging kernel ``A`` of T.
    temp_averaging_kernel: np.ndarray
    #: ``(n_layers,)`` singular values ``λ`` of T, descending.
    temp_singular_values: np.ndarray
    #: The DOFS of T, ``d_s = Σ λ² / (1 + λ²)``.
    temp_dofs: float
    #: The number of modes of T the fit retrieved.
    temp_modes: int
    #: ``(n_layers,)`` prior σ of the H2O deviation (dex).
    h2o_sigma_prior_dex: np.ndarray
    #: ``(n_layers,)`` retrieval σ of the H2O deviation (dex).
    h2o_sigma_dex: np.ndarray
    #: ``(n_layers,)`` diagonal of the averaging kernel ``A`` of H2O.
    h2o_averaging_kernel: np.ndarray
    #: ``(n_layers,)`` singular values ``λ`` of H2O, descending.
    h2o_singular_values: np.ndarray
    #: The DOFS of H2O.
    h2o_dofs: float
    #: The number of modes of H2O the fit retrieved.
    h2o_modes: int
    #: Retrieval σ of the water column (mm), for a night that of its middle exposure; NaN
    #: without H2O in the model.
    iwv_sigma_mm: float
    #: Retrieval σ (dex) of each free dry-species column offset, by species.
    dry_sigma_dex: dict[str, float]
    #: Prior σ (dex) of each free dry-species column offset, by species.
    dry_sigma_prior_dex: dict[str, float]


def profile_posterior(result, *, information: Information | None = None) -> ProfileInfo:
    """What a :class:`~enuma.inference.result.FitResult` measures of the atmosphere: the
    linearised retrieval about its best fit, with the full GP prior ``S_a`` on the T and
    H2O profiles and every other free parameter retrieved jointly.

    A profile's retrieval covariance is ``Ŝ = S_a^½ V (I + Λ²)⁻¹ Vᵀ S_a^½ᵀ``, its
    averaging kernel ``A = Ŝ K_kᵀ S_y⁻¹ K_k`` and its DOFS ``tr A``; the modes the fit pins
    keep about their prior σ. ``information`` is
    :func:`~enuma.inference.information.best_fit_information` of ``result``, when already
    computed.
    """
    ctx, free = result.context, result.free_sites
    dry = [name.removeprefix(DRY_PREFIX) for name in free if name.startswith(DRY_PREFIX)]
    info = information
    if info is None and (dry or any(site in free for _, site, _ in PROFILES)):
        info = best_fit_information(result)
    t_ref = np.asarray(ctx.t_ref_centers)
    fields = {"iwv_sigma_mm": np.nan}
    for _, site, prefix in PROFILES:
        Sa_sqrt = np.asarray(getattr(ctx, f"{prefix}_prior_chol"))
        # K_kᵀ S_y⁻¹ K_k, none for a pinned profile.
        KtSyK = info.marginal(site) if site in free else np.zeros(Sa_sqrt.shape)
        lam, V = _prewhitened_svd(KtSyK, Sa_sqrt)
        lam2 = lam ** 2
        Shat_sqrt = Sa_sqrt @ V / np.sqrt(1.0 + lam2)
        Shat = Shat_sqrt @ Shat_sqrt.T
        # T deviates relatively, ΔT/T, so its σ times T_ref are in K; H2O deviates in dex.
        unit, to_unit = ("k", t_ref) if prefix == "temp" else ("dex", 1.0)
        fields.update({
            f"{prefix}_sigma_prior_{unit}": np.sqrt(np.sum(Sa_sqrt ** 2, axis=1)) * to_unit,
            f"{prefix}_sigma_{unit}": np.sqrt(np.diag(Shat)) * to_unit,
            f"{prefix}_averaging_kernel": np.diag(Shat @ KtSyK),
            f"{prefix}_singular_values": lam,
            f"{prefix}_dofs": float(np.sum(lam2 / (1.0 + lam2))),
            f"{prefix}_modes": np.shape(getattr(ctx, f"{prefix}_basis"))[1] if site in free else 0,
        })
        if prefix == "h2o" and "h2o" in ctx.vmr_ref_centers:
            # The water column is linear in the VMRs, which change by ln 10 per dex.
            p, c, _, _ = middle_exposure(result.params, ctx, result.config, result.obs_err,
                                         result.obs_mask)
            vmr = np.asarray(layer_properties(p, c)[3]["h2o"])
            fields["iwv_sigma_mm"] = float(np.log(10.0) * np.linalg.norm(
                [zenith_iwv_mm(vmr * column, c.p_ref_boundaries) for column in Shat_sqrt.T]))
    return ProfileInfo(
        z_km=np.asarray(ctx.z_centers) / CM_PER_KM, **fields,
        dry_sigma_dex={s: float(info.posterior_sigma(f"{DRY_PREFIX}{s}")[0]) for s in dry},
        dry_sigma_prior_dex={s: result.config.priors.dry_vmr_for(s).sigma for s in dry})
