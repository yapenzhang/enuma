"""
Configuration entry point for every user knob.
"""
import dataclasses
from dataclasses import dataclass
from typing import Optional, Tuple

from enuma.priors import Priors

__all__ = ["FitConfig", "LSF_PROFILE_CHOICES"]

#: The instrument LSF shapes (``FitConfig.lsf_profile``).
LSF_PROFILE_CHOICES = ("gaussian", "voigt", "tophat", "custom")

#: Former FitConfig fields that set a prior, by the :class:`~enuma.priors.Priors`
#: argument that replaces each, for the error that points there.
_MOVED_TO_PRIORS = {
    "resolution": "resolution=LogNormal(<R>), with R itself (60_000, not 0.6)",
    "resolution_prior": "resolution=LogNormal(sigma=<width of ln R>)",
    "wave_prior_pix": "wave_shift=Normal(sigma=<pixels per degree>)",
    "lsf_voigt_gamma_ratio": "lsf_gamma_ratio=LogNormal(<ratio>)",
    "rv_kms": "rv=Normal(<km/s>)",
    "stellar_vsini": "vsini=LogNormal(<km/s>)",
    "temp_gp_kernel": "temperature=GaussianProcess(kernel=...)",
    "temp_gp_sigma_k": "temperature=GaussianProcess(sigma=<K>)",
    "temp_gp_length_scale_km": "temperature=GaussianProcess(length_scale_km=...)",
    "h2o_gp_kernel": "h2o=GaussianProcess(kernel=...)",
    "h2o_gp_sigma_dex": "h2o=GaussianProcess(sigma=<dex>)",
    "h2o_gp_length_scale_km": "h2o=GaussianProcess(length_scale_km=...)",
    "stellar_reference": "stellar_template=TemplatePrior(reference=...)",
    "stellar_gp_sigma": "stellar_template=TemplatePrior(sigma=...)",
    "stellar_gp_length_kms": "stellar_template=TemplatePrior(length_scale_kms=...)",
    "line_prior_scale": "line_strength= / line_width= / line_shift=, each a σ",
}


@dataclass(frozen=True)
class FitConfig:
    """Configuration for a telluric fit. Build one with keyword arguments and derive
    variants with ``dataclasses.replace(fc, fit_continuum=False)``, for example, or
    :meth:`with_priors` for the priors. The fields fall into these groups:

    * **Species and free parameters**: ``species``, ``fit_species``, and the
      ``fit_*`` toggles that make each parameter group free or pinned.
    * **Priors**: ``priors``, the :class:`~enuma.priors.Priors` of every free
      parameter, where each starts, and where a pinned one stays.
    * **Time series**: the ``*_per_exposure`` flags, which choose whether a parameter
      is fitted per exposure or shared across a night
      (:func:`~enuma.inference.fit.fit_timeseries` only).
    * **Model sizes**: polynomial degrees and continuum B-spline nodes.
    * **Atmosphere**: profile modes, layer grid, and the reference-profile source
      (``mipas`` / ``gdas``).
    * **Instrument LSF**: profile shape, and an optional empirical kernel file.
    * **Optimiser**: iteration cap, convergence tolerance, saturation mask.
    * **Data locations**: opacity directory and download cache.
    * **Stellar template**: PHOENIX-NewEra template selection, the stellar RV /
      rotation toggles, and the template's error in the noise.
    * **Learned stellar template**: ``stellar_model="gp"`` and its ``stellar_*``
      knobs, which learn the stellar spectrum from the data.
    * **Line corrections**: the ``fit_line_*`` toggles and ``line_*`` knobs, which
      correct the strength, width and position of single lines of the line list.
    """

    def __new__(cls, *args, **kwargs):
        # The prior fields moved to Priors: say where, rather than "unexpected keyword".
        moved = [name for name in kwargs if name in _MOVED_TO_PRIORS]
        if moved:
            raise TypeError(
                f"FitConfig no longer takes {', '.join(moved)}: every prior is set with "
                "FitConfig(priors=Priors(...)) (enuma.priors). Use "
                + "; ".join(f"Priors({_MOVED_TO_PRIORS[name]})" for name in moved) + ".")
        return super().__new__(cls)

    # ---- Species and free parameters ----
    #: Species included in the forward model. Each needs an opacity grid
    #: ``<opacity_dir>/<species>.hdf5``.
    species: Tuple[str, ...] = ("h2o", "co2", "n2o", "ch4", "co", "o3", "o2", "no")
    #: Subset of ``species`` whose columns are FREE in the fit. ``None`` fits every
    #: species; an empty tuple fits no columns (all pinned at the reference VMR).
    fit_species: Optional[Tuple[str, ...]] = None

    #: Fit the instrument resolution R(λ): the resolving power R₀
    #: (``priors.resolution``); how R follows the pixel dispersion and curves across the
    #: orders (κ and b, as ``fit_resolution_dispersion`` and ``fit_resolution_curvature``
    #: say); and each order's departure (``fit_resolution_per_order``). Else R is held at
    #: the priors' means. For the Voigt and top-hat LSFs, also fit their shape ratio.
    fit_resolution: bool = True
    #: With ``fit_resolution``, fit κ, the share of ln R that follows the pixel
    #: dispersion ``D = ln(λ / (dλ/dpix))``; else hold it at the mean of
    #: ``priors.resolution_dispersion``. Held at 1 (``Normal(1.0)``), the LSF has a
    #: fixed width in pixels.
    fit_resolution_dispersion: bool = False
    #: With ``fit_resolution``, fit b, the curvature of ln R that every order shares;
    #: else hold it at the mean of ``priors.resolution_curvature``.
    fit_resolution_curvature: bool = False
    #: With ``fit_resolution``, fit each order's departure from the instrument's ln R
    #: model (``n_resolution_coeffs`` terms, ``priors.resolution_scatter``); else every
    #: order follows the model.
    fit_resolution_per_order: bool = False
    #: Fit the per-order wavelength-solution correction (else held at the mean of
    #: ``priors.wave_shift``, no shift by default).
    fit_wave_solution: bool = True
    #: Fit the per-order B-spline continuum (else held at the mean of
    #: ``priors.continuum``, 1 by default).
    fit_continuum: bool = True
    #: Fit the temperature-profile deviation (else the reference T profile is used).
    fit_temperature: bool = True

    #: Optional ``((min_nm, max_nm), ...)`` windows that restrict the full fit to the
    #: orders overlapping them. A second stage then freezes the fitted atmosphere
    #: and fits only the per-order continuum / LSF / wavelength solution of the
    #: REMAINING orders. ``None`` fits every loaded order in one stage.
    fit_windows: Optional[Tuple[Tuple[float, float], ...]] = None

    # ---- Priors ----
    #: The prior of every free parameter (:class:`~enuma.priors.Priors`): each parameter
    #: starts at its prior mean, and stays there when its ``fit_*`` toggle pins it. For
    #: example ``priors=Priors(rv=Normal(20.9, 2.0), resolution=LogNormal(60_000))``.
    priors: Priors = Priors()

    # ---- Time-series only ----
    #: Fit the dry-species columns per exposure (``True``) or share one set across
    #: the night (``False``); time series only.
    dry_vmr_per_exposure: bool = True
    #: Fit the temperature profile per exposure, or share it; time series only.
    temperature_per_exposure: bool = True
    #: Fit the H2O profile per exposure, or share it; time series only.
    h2o_per_exposure: bool = True
    #: Fit the resolution per exposure (R₀ and each order's departures; κ and a stay
    #: shared), or share it; time series only.
    resolution_per_exposure: bool = False
    #: Fit the wavelength solution per exposure, or share it; time series only.
    wave_per_exposure: bool = True

    # ---- Polynomial degrees / sizes ----
    #: Number of coefficients of each order's departure from the instrument's ln R
    #: model, a Legendre series across the order (1 = a constant factor, 2 = + linear in
    #: λ); ``priors.resolution_scatter`` gives their widths. The curvature every order
    #: shares is the model's (b, ``priors.resolution_curvature``).
    n_resolution_coeffs: int = 2
    #: Number of coefficients of the per-order wavelength-shift polynomial, a
    #: Legendre series (1 = constant shift, 2 = + linear, 3 = + quadratic);
    #: ``priors.wave_shift`` gives their widths.
    n_wave_coeffs: int = 3
    #: Number of cubic B-spline weights in the per-order continuum.
    continuum_n_nodes: int = 20

    # ---- Profile modes of the T and H2O profiles (priors.temperature / priors.h2o) ----
    #: Fit only the profile modes the spectrum measures: those whose singular value λ
    #: of the pre-whitened weighting functions ``K̃ = S_ε^-½ K S_a^½`` (Rodgers 2000)
    #: reaches this value (1: measured at least as well as the prior knows them), and
    #: at least the best-measured one. The other modes stay at the reference profile.
    #: ``None`` fits every mode, the full GP.
    profile_min_singular_value: Optional[float] = 1.0

    # ---- Atmosphere structure ----
    #: Number of altitude-grid boundaries; the model has ``n_layers - 1`` layers.
    n_layers: int = 50
    #: Top of the model atmosphere (km).
    z_top_km: float = 80.0
    #: Power-law exponent of the altitude sampling; > 1 packs layers near the
    #: surface, where most of the absorbing mass sits.
    z_sampling_exponent: float = 2.0

    # ---- Instrument LSF (resolving power: priors.resolution) ----
    #: LSF shape, one of ``"gaussian"``, ``"voigt"`` (Lorentzian wings of fitted
    #: width, ``priors.lsf_gamma_ratio``), ``"tophat"`` (a top hat, the slit's image,
    #: convolved with a Gaussian; the ratio of their widths is fitted,
    #: ``priors.lsf_tophat_ratio``), or ``"custom"`` (set implicitly by
    #: ``lsf_kernel_file``).
    lsf_profile: str = "gaussian"
    #: Odd pixel extent of the per-chunk LSF kernel on the model grid.
    lsf_kernel_width: int = 101
    #: Number of constant-σ chunks per order used to apply the variable-width LSF.
    lsf_n_chunks: int = 20
    #: Path to an empirical instrument LSF measured from real data, a whitespace-
    #: separated text file with two columns, velocity offset (km/s) and kernel
    #: amplitude (``#`` comment lines allowed). Setting it forces
    #: ``lsf_profile="custom"``: the kernel is resampled onto the velocity-uniform
    #: model grid and applied as-is, so the fitted R(λ) is bypassed and
    #: ``fit_resolution`` has no effect.
    lsf_kernel_file: Optional[str] = None

    # ---- Optimiser ----
    #: Cap on Levenberg-Marquardt iterations; a fit usually converges in 5-20.
    max_iterations: int = 100
    #: Once the Gauss-Newton step would lower the cost −ln P(x|y) by less than this,
    #: i.e. Rodgers's d² (the predicted decrease of −2 ln P) below twice it, the fit
    #: takes that step undamped and stops.
    convergence_tol: float = 1
    #: Pixels whose normalised flux is below this value (saturated line cores) are
    #: masked out of the likelihood.
    saturation_mask_threshold: float = 0.05

    # ---- Reference atmosphere (T, P, H2O source; dry species always MIPAS) ----
    #: Source of the reference T, P and H2O (and O3) profiles. ``"gdas"`` (the
    #: default) uses the NOAA GDAS analysis column for the observing date and site,
    #: read from ``reference_profile_nc_path`` or auto-fetched for the observation's
    #: MJD and observatory. ``"mipas"`` uses the bundled MIPAS ``.atm`` file. Dry
    #: species always come from MIPAS.
    reference_profile_source: str = "gdas"
    #: Path to a pre-fetched GDAS column NetCDF; ``None`` auto-fetches it.
    reference_profile_nc_path: Optional[str] = None

    # ---- Atmospheric winds (per-layer Doppler shift; requires GDAS source) ----
    #: Doppler-shift each layer's opacity by the GDAS line-of-sight wind before the
    #: column is summed (first-order approximation; see
    #: :mod:`enuma.model.forward`). Requires ``reference_profile_source="gdas"``.
    wind_enabled: bool = False

    #: Opacity-grid directory. ``None`` uses ``$ENUMA_DATA_DIR/opacities``, else
    #: ``data/opacities`` in the repository.
    opacity_dir: Optional[str] = None
    #: Cache directory for downloaded GDAS / stellar data. ``None`` uses
    #: ``$ENUMA_CACHE``, else ``~/.cache/enuma``.
    cache_dir: Optional[str] = None

    # ---- Stellar template ----
    #: Multiply the transmission by a normalised PHOENIX-NewEra stellar spectrum,
    #: selected by ``stellar_teff`` / ``stellar_logg`` / ``stellar_feh`` /
    #: ``stellar_alpha`` (fixed inputs; Teff, log g and [M/H] are snapped to the
    #: nearest grid node, [α/Fe] is used as given).
    stellar_enabled: bool = False
    #: Stellar effective temperature (K); required when ``stellar_enabled``.
    stellar_teff: Optional[float] = None
    #: Stellar surface gravity log g (cgs); required when ``stellar_enabled``.
    stellar_logg: Optional[float] = None
    #: Stellar metallicity [M/H].
    stellar_feh: float = 0.0
    #: Stellar alpha enhancement [α/Fe].
    stellar_alpha: float = 0.0
    #: Fit the systemic RV, under ``priors.rv`` (else held at its mean). The
    #: barycentric correction is added on top automatically.
    fit_rv: bool = True
    #: Fit vsini, in ln vsini under ``priors.vsini`` (else held at its median).
    fit_stellar_vsini: bool = True
    #: Half-width of the rotation kernel in model pixels; increase it for fast
    #: rotators so the kernel covers ±vsini.
    stellar_rot_half_width: int = 151
    #: Linear limb-darkening coefficient of the rotation kernel.
    stellar_epsilon: float = 0.6
    #: Fractional error of the NewEra template's line depths, added to the noise of
    #: every pixel (``S_ε``) in quadrature: this many times the change the template
    #: makes to the model there, taken at the start of the fit. A synthetic spectrum
    #: misses lines, has lines the star lacks and misplaces some; left out of
    #: ``S_ε``, these errors outweigh the priors, and the resolution and the other
    #: per-order parameters bend to fit them. The default, 1, trusts where the
    #: template puts its lines but not how deep they are; it brought the reduced χ²
    #: of a GHOST fit of a 6300 K dwarf from 30 to 1.2. ``0`` weighs the template as
    #: exact. The learned template (``stellar_model="gp"``) carries its own error and
    #: ignores this.
    stellar_template_error: float = 1.0

    # ---- Learned stellar template (stellar_model="gp"; prior: priors.stellar_template) ----
    #: ``"newera"`` multiplies the fixed PHOENIX-NewEra template (when
    #: ``stellar_enabled``). ``"gp"`` learns the stellar spectrum from the data, in
    #: one or several nights (:func:`~enuma.inference.fit.fit_nights`); it
    #: needs a time series.
    stellar_model: str = "newera"
    #: Spacing of the template nodes (km/s); rounded to a whole number of
    #: model-grid samples.
    stellar_node_kms: float = 0.6
    #: Rounds of (star step, telluric step) after the initial NewEra fit.
    stellar_em_iterations: int = 5
    #: Stop early when the relative change of −2 ln(evidence) between rounds falls
    #: below this; ``0`` always runs ``stellar_em_iterations`` rounds.
    stellar_em_tol: float = 0.0

    # ---- Per-line corrections of the line list ----
    #: Fit a strength correction ``ln(S / S_list)`` for every line of the line tables
    #: that is strong enough (``line_strength_tau_min``) and that the spectrum measures
    #: (``line_min_singular_value``). The tables are built once, with
    #: :func:`~enuma.model.lines.build_line_table`.
    fit_line_strengths: bool = False
    #: Fit a correction ``ln(γ / γ_list)`` of the collisional half-width of the strong
    #: lines (``line_width_tau_min``), with their strength: needs ``fit_line_strengths``.
    fit_line_widths: bool = False
    #: Fit a shift of the line centre (km/s, positive towards longer wavelengths) of
    #: the same lines; it stands for an error of the line position or of its pressure
    #: shift.
    fit_line_shifts: bool = False
    #: Line-table directory. ``None`` uses ``$ENUMA_DATA_DIR/lines``, else
    #: ``data/lines`` in the repository.
    line_dir: Optional[str] = None
    #: A line gets a strength correction when its peak optical depth through the
    #: reference column of the line tables reaches this.
    line_strength_tau_min: float = 0.05
    #: A line gets a width and a shift correction when its peak optical depth reaches
    #: this: only the wings of a strong line show its width. At least
    #: ``line_strength_tau_min``.
    line_width_tau_min: float = 0.05
    #: Fit only the line corrections the spectrum measures: those that change it, when
    #: moved by their prior σ, by at least this many times its noise, summed in
    #: quadrature over the pixels (1: measured at least as well as the prior knows
    #: them; the rule of ``profile_min_singular_value``). The other lines stay as
    #: listed. ``None`` fits every line that is strong enough.
    line_min_singular_value: Optional[float] = 1.0
    #: Cap on the number of line corrections of a fit, the best measured ones first:
    #: the memory and the time of a fit grow with their number.
    line_max_parameters: int = 3000

    @property
    def dry_species(self) -> Tuple[str, ...]:
        """The species of ``species`` other than H2O, each with a column-offset site,
        free when it is in ``fit_species``."""
        return tuple(s for s in self.species if s != "h2o")

    def with_priors(self, **changes) -> "FitConfig":
        """A copy with the ``changes``, keyword arguments of
        :class:`~enuma.priors.Priors`, made to ``priors``; the other priors stay:
        ``fc.with_priors(rv=Normal(20.9, 2.0))``."""
        return dataclasses.replace(self, priors=dataclasses.replace(self.priors, **changes))

    def __post_init__(self):
        """Canonicalise (lower-case names, tuple-convert sequences) and validate the
        config-only invariants in place.
        """
        _set = object.__setattr__
        _set(self, "species", tuple(x.lower() for x in self.species))
        if self.fit_species is not None:
            _set(self, "fit_species", tuple(x.lower() for x in self.fit_species))
            unknown = set(self.fit_species) - set(self.species)
            if unknown:
                raise ValueError(f"fit_species {sorted(unknown)} not in species {list(self.species)}.")
        if not isinstance(self.priors, Priors):
            raise TypeError("priors must be a Priors (enuma.priors), e.g. "
                            f"priors=Priors(rv=Normal(20.0, 5.0)); got {self.priors!r}.")
        unknown = set(self.priors.species()) - set(self.species)
        if unknown:
            raise ValueError(f"The priors name species {sorted(unknown)} not in species "
                             f"{list(self.species)}.")
        _set(self, "lsf_profile", self.lsf_profile.lower())
        # A kernel file selects the empirical LSF; the two stay consistent so
        # downstream code only has to test ``lsf_profile == "custom"``.
        if self.lsf_kernel_file is not None:
            _set(self, "lsf_profile", "custom")
        elif self.lsf_profile == "custom":
            raise ValueError("lsf_profile='custom' requires lsf_kernel_file (a 2-column "
                             "velocity[km/s], amplitude text file).")
        if self.lsf_profile not in LSF_PROFILE_CHOICES:
            raise ValueError(f"Unknown lsf_profile {self.lsf_profile!r}. "
                             f"Choices: {LSF_PROFILE_CHOICES}.")
        _set(self, "reference_profile_source", self.reference_profile_source.lower())
        _set(self, "stellar_model", self.stellar_model.lower())
        if self.stellar_model not in ("newera", "gp"):
            raise ValueError(f"stellar_model must be 'newera' or 'gp'; got {self.stellar_model!r}.")
        if self.stellar_enabled and self.fit_stellar_vsini and self.priors.vsini.median <= 0:
            raise ValueError(f"priors.vsini must have a positive median to be fitted, which "
                             f"is in ln vsini; got {self.priors.vsini.median}.")
        if self.stellar_template_error < 0:
            raise ValueError("stellar_template_error must be non-negative; got "
                             f"{self.stellar_template_error}.")
        if self.stellar_node_kms <= 0:
            raise ValueError(f"stellar_node_kms must be positive; got {self.stellar_node_kms}.")
        for name, value, low in (("n_layers", self.n_layers, 4),
                                 ("continuum_n_nodes", self.continuum_n_nodes, 4),
                                 ("n_wave_coeffs", self.n_wave_coeffs, 1),
                                 ("n_resolution_coeffs", self.n_resolution_coeffs, 1),
                                 ("max_iterations", self.max_iterations, 0)):
            if value < low:
                raise ValueError(f"{name} must be >= {low}; got {value}.")
        if self.convergence_tol <= 0:
            raise ValueError(f"convergence_tol must be positive; got {self.convergence_tol}.")
        if self.profile_min_singular_value is not None and self.profile_min_singular_value < 0:
            raise ValueError("profile_min_singular_value must be non-negative or None.")
        if self.line_min_singular_value is not None and self.line_min_singular_value < 0:
            raise ValueError("line_min_singular_value must be non-negative or None.")
        for name in ("line_strength_tau_min", "line_width_tau_min"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative; got {getattr(self, name)}.")
        if (self.fit_line_widths or self.fit_line_shifts) and not self.fit_line_strengths:
            raise ValueError("fit_line_widths and fit_line_shifts need fit_line_strengths: a "
                             "line's width and shift are fitted only with its strength.")
        if self.line_max_parameters < 1:
            raise ValueError(f"line_max_parameters must be >= 1; got {self.line_max_parameters}.")
        # Widths and shifts come with strengths (above): fit_line_strengths says whether
        # the fit corrects any line.
        if self.fit_line_strengths and self.wind_enabled:
            raise NotImplementedError("Line corrections are not supported with wind_enabled.")
        if self.fit_line_strengths and self.fit_windows:
            raise NotImplementedError("Line corrections are not supported with fit_windows.")
