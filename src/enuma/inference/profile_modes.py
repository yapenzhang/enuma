"""Profile modes: the directions of the T and H2O profiles that a spectrum measures.

The notation is that of :mod:`enuma.inference.information`; ``K̃`` and ``λ_i`` of a
profile ``k`` are those of ``S_y^-½ K_k S_a,k^½``, with every other free element
retrieved jointly.

In prior-whitened coordinates, ``x_p = S_a^½ z``, the spectrum measures the component
of ``z`` along ``v_i`` (column ``i`` of ``V``) ``λ_i²`` times as precisely as the prior
knows it: its retrieval variance is ``1 / (1 + λ_i²)``, its averaging-kernel
eigenvalue ``λ_i² / (1 + λ_i²)``.
The fit retrieves each profile on the reduced state vector of the *modes* with
``λ_i ≥ profile_min_singular_value``, ``x_p = S_a^½ V_k w`` with ``w ~ N(0, I)``
(:func:`fit_profile_modes`); the other components, which the spectrum barely sees,
stay at the a priori, so a profile cannot drift where the spectrum carries no
information.

:func:`profile_posterior` evaluates ``Ŝ`` and ``A`` at a best fit (per-layer σ,
averaging kernels, DOFS, σ of the dry columns), from the linearisation
:func:`~enuma.inference.information.best_fit_information` gives.
"""

import logging
from typing import Dict, NamedTuple, Optional, Tuple

import jax.numpy as jnp
import numpy as np

from enuma.config import FitConfig
from enuma.inference.information import (
    _PROFILES,
    _StateVector,
    _build_state_vector,
    _free_sites,
    _middle_exposure,
    _normal_equations,
    _profile_roots,
    _site_information,
    best_fit_information,
)
from enuma.inference.sites import partition_sites
from enuma.state import (
    DRY_PREFIX,
    ModelConfig,
    ModelContext,
    sites_to_params,
)

__all__ = [
    "ProfileInfo",
    "profile_basis",
    "fit_profile_modes",
    "profile_posterior",
]

logger = logging.getLogger("enuma.inference.profile_modes")


# ---------------------------------------------------------------------------
# One block of Ŝ, with the other free elements retrieved jointly
# ---------------------------------------------------------------------------

def _prewhitened_svd(KtSeK: np.ndarray, Sa_sqrt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Singular values ``λ`` (descending) and right singular vectors ``V`` of
    ``K̃ = S_ε^-½ K S_a^½``, from ``K̃ᵀ K̃ = S_a^½ᵀ Kᵀ S_ε⁻¹ K S_a^½ = V Λ² Vᵀ``.

    ``K̃`` itself is never formed: it has a row per pixel, and the ``Kᵀ S_ε⁻¹ K`` passed
    here, with the other elements retrieved jointly (``K_kᵀ S_y⁻¹ K_k``), is no single
    ``K``'s. Squaring the condition number loses only ``λ`` below about 1e-8 ``λ_max``.
    """
    KtK_tilde = Sa_sqrt.T @ KtSeK @ Sa_sqrt
    lam2, V = np.linalg.eigh(0.5 * (KtK_tilde + KtK_tilde.T))
    return np.sqrt(np.clip(lam2[::-1], 0.0, None)), V[:, ::-1]


def _dofs(lam: np.ndarray) -> float:
    """Degrees of freedom for signal, ``d_s = Σ λ² / (1 + λ²)``."""
    lam2 = np.asarray(lam) ** 2
    return float(np.sum(lam2 / (1.0 + lam2)))


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def profile_basis(KtSeK: np.ndarray, Sa_sqrt: np.ndarray,
                  min_singular_value: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Profile modes of one profile from ``Kᵀ S_ε⁻¹ K`` on its per-layer deviation and
    the square root ``S_a^½`` of its prior covariance.

    Returns ``(S_a^½ V_k, λ)``: the basis ``(n_layers, k)`` of the modes with
    ``λ ≥ min_singular_value`` (at least one; every mode when it is None), each mode
    signed so its largest layer entry is positive, and all the singular values in
    descending order.
    """
    lam, V = _prewhitened_svd(KtSeK, Sa_sqrt)
    k = (V.shape[1] if min_singular_value is None
         else max(1, int(np.sum(lam >= min_singular_value))))
    basis = Sa_sqrt @ V[:, :k]
    peak = basis[np.argmax(np.abs(basis), axis=0), np.arange(k)]
    return basis * np.sign(peak), lam


def fit_profile_modes(ctx: ModelContext, config: ModelConfig, obs_err, obs_mask,
                      fit_config: FitConfig) -> ModelContext:
    """``ctx`` with the bases of the free profiles restricted to the modes the data
    measure (``fit_config.profile_min_singular_value``), their latents the mode
    amplitudes ``w ~ N(0, I)``.

    ``K`` is taken at the starting point of the fit, the a priori profiles (the
    reference atmosphere) with every other parameter at its initial value, so the
    modes depend on the data only through the noise and the pixel mask. For a night it
    is the middle exposure's. A pinned profile keeps ``S_a^½`` as its basis (its
    latents stay zero).
    """
    fixed, init = partition_sites(ctx, config, fit_config)
    free = frozenset(init)
    if not any(site in free for _, site in _PROFILES):
        return ctx
    params = sites_to_params({**fixed, **init})
    state = _build_state_vector(ctx, config, free, fit_config.dry_species)
    p, c, e, m = _middle_exposure(params, ctx, config, obs_err, obs_mask)
    KtSeK = _normal_equations(p, c, config, e, m, state.names)
    bases = [ctx.temp_basis, ctx.h2o_basis]
    for a, ((label, site), Sa_sqrt) in enumerate(zip(_PROFILES, _profile_roots(ctx))):
        if site not in free:
            continue
        basis, lam = profile_basis(_site_information(KtSeK, state, site), Sa_sqrt,
                                   fit_config.profile_min_singular_value)
        k = basis.shape[1]
        bases[a] = jnp.asarray(basis)
        shown = ", ".join(f"{x:.3g}" for x in lam[:min(k, 6)]) + (", …" if k > 6 else "")
        nxt = f"; next {lam[k]:.2g}" if k < lam.size else ""
        logger.info("%s profile: %d of %d modes fitted (singular values %s%s), DOFS %.2f of %.2f.",
                    label, k, lam.size, shown, nxt, _dofs(lam[:k]), _dofs(lam))
    return ctx._replace(temp_basis=bases[0], h2o_basis=bases[1])


# ---------------------------------------------------------------------------
# Diagnostics of a best fit
# ---------------------------------------------------------------------------

class ProfileInfo(NamedTuple):
    """What the spectrum measures of the atmosphere about a best fit: the T and H2O
    profiles and the dry-species columns.

    The linearised retrieval with the full GP prior ``S_a``: per exposure for
    parameters fitted per exposure, over the night for shared ones. A profile the fit
    pins has its prior σ, ``λ = 0`` and no modes. The dry-species σ are from the same
    ``Ŝ``, with every other free parameter retrieved jointly.
    """
    z_km: np.ndarray                    # (n_layers,) layer-centre altitudes
    temp_sigma_prior_k: np.ndarray      # (n_layers,) prior σ of T, √diag S_a (K)
    temp_sigma_k: np.ndarray            # (n_layers,) retrieval σ of T, √diag Ŝ (K)
    temp_averaging_kernel: np.ndarray   # (n_layers,) diagonal of A
    temp_singular_values: np.ndarray    # (n_layers,) λ, descending
    temp_dofs: float                    # d_s = Σ λ² / (1 + λ²)
    temp_modes: int                     # modes fitted
    h2o_sigma_prior_dex: np.ndarray     # the same for the H2O deviation (dex)
    h2o_sigma_dex: np.ndarray
    h2o_averaging_kernel: np.ndarray
    h2o_singular_values: np.ndarray
    h2o_dofs: float
    h2o_modes: int
    dry_sigma_dex: Dict[str, float]        # retrieval σ of each free column offset (dex)
    dry_sigma_prior_dex: Dict[str, float]  # its prior σ (dex)


def profile_posterior(result, information: Optional[Tuple[_StateVector, np.ndarray]] = None
                      ) -> ProfileInfo:
    """What a :class:`~enuma.inference.result.FitResult` measures of the atmosphere: the
    linearised retrieval about its best fit, with the full GP prior ``S_a`` on the T
    and H2O profiles.

    With ``K`` re-evaluated at the best fit, a profile's retrieval covariance is
    ``Ŝ = S_a^½ V (I + Λ²)⁻¹ Vᵀ S_a^½ᵀ``, its averaging kernel ``A = Ŝ Kᵀ S_y⁻¹ K`` and
    its DOFS ``tr A``, with every other free parameter retrieved jointly. Modes the
    fit pins at the reference keep about their prior σ there, since the spectrum
    barely measures them. The dry-species column offsets get their σ from the same
    ``Ŝ``. For a night, ``K`` is that of its middle exposure. ``information`` is
    :func:`~enuma.inference.information.best_fit_information` of ``result``, when already computed.
    """
    ctx = result.context
    free = _free_sites(result)
    roots = _profile_roots(ctx)
    n = roots[0].shape[0]
    KtSyK = [np.zeros((n, n)), np.zeros((n, n))]  # K_kᵀ S_y⁻¹ K_k of each profile
    dry, dry_prior = {}, {}
    if (any(site in free for _, site in _PROFILES)
            or any(site.startswith(DRY_PREFIX) for site in free)):
        state, KtSeK = (information if information is not None
                        else best_fit_information(result))
        for a, (_, site) in enumerate(_PROFILES):
            if site in free:
                KtSyK[a] = _site_information(KtSeK, state, site)
        for name in state.names:
            if name.startswith(DRY_PREFIX):
                sd = float(np.diag(state.Sa_sqrt)[state.spans[name]][0])
                species = name[len(DRY_PREFIX):]
                dry[species] = float(1.0 / np.sqrt(_site_information(KtSeK, state, name)[0, 0]
                                                   + sd ** -2))
                dry_prior[species] = sd
    t_ref = np.asarray(ctx.t_ref_centers)
    fields = {}
    for a, (prefix, unit, to_unit) in enumerate((("temp", "k", t_ref), ("h2o", "dex", 1.0))):
        lam, V = _prewhitened_svd(KtSyK[a], roots[a])
        Shat_sqrt = roots[a] @ V / np.sqrt(1.0 + lam ** 2)
        Shat = Shat_sqrt @ Shat_sqrt.T
        basis = ctx.temp_basis if a == 0 else ctx.h2o_basis
        fields.update({
            f"{prefix}_sigma_prior_{unit}": np.sqrt(np.sum(roots[a] ** 2, axis=1)) * to_unit,
            f"{prefix}_sigma_{unit}": np.sqrt(np.diag(Shat)) * to_unit,
            f"{prefix}_averaging_kernel": np.diag(Shat @ KtSyK[a]),
            f"{prefix}_singular_values": lam,
            f"{prefix}_dofs": _dofs(lam),
            f"{prefix}_modes": int(np.shape(basis)[1]) if _PROFILES[a][1] in free else 0,
        })
    return ProfileInfo(z_km=np.asarray(ctx.z_centers) / 1e5, **fields,
                       dry_sigma_dex=dry, dry_sigma_prior_dex=dry_prior)
