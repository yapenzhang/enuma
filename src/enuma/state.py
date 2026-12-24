"""The model's three NamedTuples: :class:`ModelParameters`, which the fit optimises;
:class:`ModelContext`, the arrays the setup fixes and JAX traces; and :class:`ModelConfig`,
the static configuration. Also the parameters as sites, the named parameters of the
optimiser, and the slicing of a night into its exposures.

In the shapes, ``O`` is the number of orders, ``P`` that of pixels per order, ``N`` that of
the exposures of a night and ``n_layers`` that of the layers, one less than
``FitConfig.n_layers``, which counts their boundaries."""

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from enuma.priors import Priors

__all__ = [
    "DRY_PREFIX",
    "ModelParameters",
    "params_to_sites",
    "sites_to_params",
    "ModelContext",
    "ModelConfig",
    "exposure_inputs",
    "exposure_slice",
    "exposures",
]

#: Prefix of the site of a dry species' column offset, ``dry_vmr_<species>``.
DRY_PREFIX = "dry_vmr_"


class ModelParameters(NamedTuple):
    """Everything the fit optimises; JAX differentiates the model through these. The shapes
    are those of one exposure (a scalar where none is given): in a night, the sites that
    ``ModelConfig.per_exposure`` names have a leading ``(N,)`` axis."""

    #: Amplitudes of the temperature profile modes, ``(n_modes,)``.
    t_latent: jnp.ndarray
    #: Amplitudes of the H2O profile modes, ``(n_modes,)``.
    h2o_latent: jnp.ndarray
    #: The column offset (dex) of each dry species, ``(1,)``, by species.
    dry_vmr_scalars: dict[str, jnp.ndarray]
    #: Legendre coefficients (pixels) of each order's wavelength shift,
    #: ``(O, n_wave_coeffs)``, constant term first.
    wave_coeffs: jnp.ndarray
    #: Each order's departure from the instrument's ln R model, a Legendre series in the
    #: order's coordinate (``ModelContext.res_x``), ``(O, n_resolution_coeffs)``, constant
    #: term first.
    resolution_coeffs: jnp.ndarray
    #: B-spline weights of the continuum, ``(O, continuum_n_nodes)``.
    continuum_coeffs: jnp.ndarray
    #: Systemic RV of the star (km/s); used only when ``ModelConfig.stellar_enabled``.
    rv_systemic: jnp.ndarray
    #: ln of the star's vsini (km/s); used only when ``ModelConfig.stellar_enabled``.
    ln_vsini: jnp.ndarray
    #: ln of the Lorentzian HWHM of the Voigt LSF in units of its Gaussian σ; used only
    #: when ``ModelConfig.lsf_profile == "voigt"``.
    ln_lsf_gamma_ratio: jnp.ndarray
    #: Line strength corrections ln(S / S_list), ``(n_s,)``; used only when
    #: ``ModelContext.line_tables`` is set.
    line_log_strength: jnp.ndarray
    #: Line width corrections ln(γ / γ_list), ``(n_w,)``.
    line_log_width: jnp.ndarray
    #: Line-centre shifts (km/s), ``(n_w,)``.
    line_shift_kms: jnp.ndarray
    #: ln(R₀ / R_UNIT), R₀ the instrument's resolving power at the reference dispersion
    #: D_ref (``ModelContext.res_ref``).
    resolution_level: jnp.ndarray
    #: ln of the full width of the top-hat LSF's top hat in units of its Gaussian σ; used
    #: only when ``ModelConfig.lsf_profile == "tophat"``.
    ln_lsf_tophat_ratio: jnp.ndarray
    #: κ, the share of ln R that follows the pixel dispersion D = ln(λ / (dλ/dpix))
    #: (``ModelContext.res_disp``).
    resolution_dispersion: jnp.ndarray
    #: b, the curvature of ln R that every order shares, the coefficient of
    #: P₂(x) = (3x² − 1) / 2 in the order's coordinate x (``ModelContext.res_x``).
    resolution_curvature: jnp.ndarray


def params_to_sites(params: ModelParameters) -> dict[str, jnp.ndarray]:
    """The parameters as ``{site: value}``, with a ``dry_vmr_<species>`` site per species;
    the inverse of :func:`sites_to_params`."""
    sites = {}
    for field, value in params._asdict().items():
        if field == "dry_vmr_scalars":
            for species, v in value.items():
                sites[f"{DRY_PREFIX}{species}"] = v
        else:
            sites[field] = value
    return sites


def sites_to_params(sites: dict[str, jnp.ndarray]) -> ModelParameters:
    """The parameters of a ``{site: value}`` dict; the inverse of :func:`params_to_sites`.

    The ``dry_vmr_<species>`` sites make up ``dry_vmr_scalars``, in their order in
    ``sites``; every other site fills the field of its name.
    """
    kwargs = {field: sites[field] for field in ModelParameters._fields if field in sites}
    kwargs["dry_vmr_scalars"] = {name.removeprefix(DRY_PREFIX): value
                                 for name, value in sites.items()
                                 if name.startswith(DRY_PREFIX)}
    return ModelParameters(**kwargs)


class ModelContext(NamedTuple):
    """The arrays the setup fixes for the forward model; JAX traces them."""

    #: Altitudes of the layer centres (cm), ``(n_layers,)``.
    z_centers: jnp.ndarray
    #: Reference temperature of the layers (K), ``(n_layers,)``.
    t_ref_centers: jnp.ndarray
    #: Reference pressure of the layers (Ba = dyn/cm² = 0.1 Pa), ``(n_layers,)``.
    p_ref_centers: jnp.ndarray
    #: Reference pressure at the layer boundaries (Ba), ``(n_layers + 1,)``.
    p_ref_boundaries: jnp.ndarray
    #: Reference volume mixing ratio of each species, ``(n_layers,)``, by species.
    vmr_ref_centers: dict[str, jnp.ndarray]

    #: Cross sections of each species on the (P, T) mesh and the model grid,
    #: ``(n_P, n_T, n_model)`` float32, by species.
    opacity_grids: dict[str, jnp.ndarray]
    #: The (P, T) mesh of the opacity grids, an :class:`~enuma.model.opacity.OpacityMesh`.
    opacity_mesh: tuple
    #: The cubic splines in log P and in T that interpolate the grids between the mesh's
    #: nodes, a :class:`~enuma.model.opacity.MeshSplines`.
    opacity_splines: tuple

    #: Model wavelength grid (nm), uniform in velocity, ``(n_model,)``.
    model_wave: jnp.ndarray
    #: Observed wavelengths (nm), ``(O, P)``.
    obs_wave: jnp.ndarray
    #: Each order's [-1, 1] coordinate of the wavelength-solution correction, ``(O, P)``.
    obs_wave_norm: jnp.ndarray
    #: Wavelength step of the observed pixels (nm), ``(O, P)``.
    obs_d_wave: jnp.ndarray
    #: Index of each order's first sample on the model grid, ``(O,)``.
    order_start_idx: jnp.ndarray
    #: Model wavelengths of each order's chunk minus the chunk's midpoint (nm),
    #: ``(O, order_size)``.
    model_wave_off: jnp.ndarray
    #: Observed wavelengths minus the midpoint of the order's model chunk (nm), ``(O, P)``.
    obs_wave_off: jnp.ndarray
    #: Each order's [-1, 1] coordinate (that of ``obs_wave_norm``) on its model chunk, the
    #: coordinate of its ln R departures, ``(O, order_size)``.
    res_x: jnp.ndarray
    #: D = ln(λ / (dλ/dpix)) of the order's pixels on its model chunk, the ln R (up to a
    #: constant) of an LSF of fixed width in pixels, ``(O, order_size)``.
    res_disp: jnp.ndarray
    #: The references ``(ln λ_ref, D_ref)`` of the ln R model, the means of ln λ and D over
    #: the observed pixels (of the first stage of a windowed fit, which every stage shares).
    res_ref: jnp.ndarray
    #: B-spline design matrix of the continuum, ``(P, continuum_n_nodes)``.
    cont_bspline_matrix: jnp.ndarray

    #: Temperature profile modes, ``(n_layers, n_modes)``; ``temp_basis @ t_latent`` is the
    #: profile's relative deviation from the reference, T / T_ref − 1.
    temp_basis: jnp.ndarray
    #: H2O profile modes, ``(n_layers, n_modes)``; ``h2o_basis @ h2o_latent`` is the profile's
    #: deviation from the reference (dex).
    h2o_basis: jnp.ndarray
    #: Cholesky factor of the GP prior covariance of the relative temperature deviation,
    #: ``(n_layers, n_layers)``.
    temp_prior_chol: jnp.ndarray
    #: Cholesky factor of the GP prior covariance of the H2O deviation (dex),
    #: ``(n_layers, n_layers)``.
    h2o_prior_chol: jnp.ndarray

    #: Airmass of each exposure, ``(N,)``; ``(1,)`` for one exposure.
    airmass: jnp.ndarray
    #: Barycentric RV term (km/s), one per exposure.
    baryrv: jnp.ndarray
    #: Line-of-sight GDAS wind (km/s), ``(n_layers,)`` or ``(N, n_layers)``; zeros unless
    #: ``ModelConfig.wind_enabled``.
    wind_v_los: jnp.ndarray
    #: Velocity step of the model grid (km/s), a scalar.
    model_dv_kms: jnp.ndarray
    #: Normalised stellar template on the model grid, ``(n_model,)``; ``zeros(1)`` without
    #: one.
    stellar_template: jnp.ndarray
    #: Empirical LSF kernel when ``ModelConfig.lsf_profile == "custom"``, else ``zeros(1)``.
    lsf_kernel: jnp.ndarray
    #: The lines whose strength, width or shift the fit corrects, a
    #: :class:`~enuma.model.lines.LineTables`; ``None`` without line corrections.
    line_tables: tuple | None


class ModelConfig(NamedTuple):
    """The static configuration of the forward model, a static argument of ``jax.jit``."""

    #: The LSF profile, ``"gaussian"``, ``"voigt"``, ``"tophat"`` or ``"custom"``.
    lsf_profile: str
    #: Width of the LSF kernel (model-grid samples); odd.
    lsf_kernel_width: int
    #: Number of chunks of constant σ the variable LSF splits each order into.
    lsf_n_chunks: int
    #: Extent of each order on the model grid (samples).
    order_size: int
    #: Number of coefficients of the wavelength-solution polynomial.
    n_wave_coeffs: int
    #: Number of coefficients of each order's departure from the instrument's ln R model.
    n_resolution_coeffs: int
    #: The priors and starting values of the sites; the profiles' and the line
    #: corrections' priors are in the context, built from these by the setup.
    priors: Priors
    #: Whether the model includes the stellar template.
    stellar_enabled: bool
    #: Half width of the stellar rotation kernel (model-grid samples).
    stellar_rot_half_width: int
    #: Linear limb-darkening coefficient of the stellar rotation kernel.
    stellar_epsilon: float
    #: Whether each layer's wind Doppler-shifts its absorption (to first order).
    wind_enabled: bool
    #: Number of exposures of a night; 0 for a single exposure.
    n_exp: int
    #: The sites with one value per exposure.
    per_exposure: frozenset[str]

    def lead(self, name: str) -> tuple[int, ...]:
        """The leading axis of site ``name``: ``(n_exp,)`` when it has one value per
        exposure, else ``()``."""
        return (self.n_exp,) if (self.n_exp and name in self.per_exposure) else ()


# The fields of a night that differ between exposures: the parameters it may fit per
# exposure (the others are always shared) and the context's per-exposure geometry
# (wind_v_los only with winds).
_EXPOSURE_PARAMS = ("t_latent", "h2o_latent", "continuum_coeffs", "wave_coeffs",
                    "resolution_coeffs", "resolution_level", "dry_vmr_scalars")
_EXPOSURE_CTX = ("airmass", "baryrv", "wind_v_los")


def exposure_inputs(params: ModelParameters, ctx: ModelContext,
                    config: ModelConfig) -> dict:
    """The per-exposure fields of a night by name, each with a leading ``(N,)`` axis, to
    map over the exposures with :func:`jax.lax.map` or :func:`jax.lax.scan`."""
    def stack(value, site):
        """A per-exposure leaf as it is; a shared leaf broadcast to ``(N, ...)``."""
        value = jnp.asarray(value)
        if site in config.per_exposure:
            return value
        return jnp.broadcast_to(value, (config.n_exp,) + value.shape)

    mapped = {name: stack(getattr(params, name), name)
              for name in _EXPOSURE_PARAMS if name != "dry_vmr_scalars"}
    mapped["dry_vmr_scalars"] = {species: stack(value, f"{DRY_PREFIX}{species}")
                                 for species, value in params.dry_vmr_scalars.items()}
    mapped.update(airmass=ctx.airmass, baryrv=ctx.baryrv)
    if config.wind_enabled:
        mapped["wind_v_los"] = ctx.wind_v_los                  # (N, n_layers)
    return mapped


def exposure_slice(params: ModelParameters, ctx: ModelContext,
                   ex: dict) -> tuple[ModelParameters, ModelContext]:
    """The single-exposure ``(params, ctx)`` of one slice ``ex`` of
    :func:`exposure_inputs`; other keys of ``ex`` are ignored."""
    return (params._replace(**{name: ex[name] for name in _EXPOSURE_PARAMS}),
            ctx._replace(**{name: ex[name] for name in _EXPOSURE_CTX if name in ex}))


def exposures(params: ModelParameters, ctx: ModelContext, config: ModelConfig, *,
              indices: Sequence[int] | None = None
              ) -> Iterator[tuple[ModelParameters, ModelContext]]:
    """The single-exposure ``(params, ctx)`` of every exposure of a night, or of those at
    ``indices``, one after the other, for loops on the host."""
    mapped = exposure_inputs(params, ctx, config)
    for i in range(config.n_exp) if indices is None else indices:
        yield exposure_slice(params, ctx, jax.tree.map(lambda a: a[i], mapped))
