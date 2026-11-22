from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "FitConfig",
    "LAYER_CENTRE_CHOICES",
]

#: Where a layer's pressure and temperature are taken (``FitConfig.layer_centre``).
LAYER_CENTRE_CHOICES = ("mean_pressure", "mid_altitude")


@dataclass(frozen=True)
class FitConfig:
    """Configuration for a telluric fit: the single entry point for every user knob.

    ``FitConfig`` is a frozen dataclass; build one with keyword arguments and derive
    variants with ``dataclasses.replace(fc, fit_continuum=False)``. The fields fall into
    these groups:

    * **Species and free parameters**: ``species``, ``fit_species``, and the
      ``fit_*`` toggles that make each parameter group free or pinned.
    * **Time series**: the ``*_per_exposure`` flags, which choose whether a parameter
      group is fitted per exposure or shared across a night
      (:func:`~enuma.inference.fit.fit_timeseries` only).
    * **Model sizes**: polynomial degrees and continuum B-spline nodes.
    * **Instrument priors**: widths of the wavelength-shift and resolution
      coefficients, which also set their bounds.
    * **Atmosphere**: layer grid, GP priors on the T / H2O profiles, and the
      reference-profile source (``mipas`` / ``gdas``).
    * **Instrument LSF**: resolution seed, profile shape, and an optional empirical
      kernel file.
    * **Optimiser**: iteration cap, convergence tolerance, saturation mask.
    * **Data locations**: opacity directory and download cache.
    * **Stellar template**: PHOENIX-NewEra template selection and the stellar RV /
      rotation.
    * **Learned stellar template**: ``stellar_model="gp"`` and its ``stellar_*``
      knobs, which learn the stellar spectrum from the data.
    * **Line corrections**: the ``fit_line_*`` toggles and ``line_*`` knobs, which
      correct the strength, width and position of single lines of the line list.

    Names are case-insensitive (canonicalised to lower case), and sequences are
    converted to tuples on construction.

    What was observed (the observatory, the target, the time, the airmass and the
    conditions at the site) is not configuration: it travels with the data as its
    :class:`~enuma.observation.Observation`.
    """

    # ---- Species and free parameters ----
    #: Species included in the forward model. Each needs an opacity grid
    #: ``<opacity_dir>/<species>.hdf5``.
    species: Tuple[str, ...] = ("h2o", "co2", "n2o", "ch4", "co", "o3", "o2", "no")
    #: Subset of ``species`` whose columns are FREE in the fit. ``None`` fits every
    #: species; an empty tuple fits no columns (all pinned at the reference VMR).
    fit_species: Optional[Tuple[str, ...]] = None

    #: Fit the instrument resolution R(λ) per order (else pinned at ``resolution``),
    #: and, for the Voigt LSF, its Lorentzian width.
    fit_resolution: bool = True
    #: Fit the per-order wavelength-solution correction (else no shift).
    fit_wave_solution: bool = True
    #: Fit the per-order B-spline continuum (else pinned at 1).
    fit_continuum: bool = True
    #: Fit the temperature-profile deviation (else the reference T profile is used).
    fit_temperature: bool = True

    #: Optional ``((min_nm, max_nm), ...)`` windows that restrict the full fit to the
    #: orders overlapping them. A second stage then freezes the fitted atmosphere
    #: and fits only the per-order continuum / LSF / wavelength solution of the
    #: REMAINING orders. ``None`` fits every loaded order in one stage.
    fit_windows: Optional[Tuple[Tuple[float, float], ...]] = None

    # ---- Time-series only ----
    #: Fit the dry-species columns per exposure (``True``) or share one set across
    #: the night (``False``); time series only.
    dry_vmr_per_exposure: bool = True
    #: Fit the temperature profile per exposure, or share it; time series only.
    temperature_per_exposure: bool = True
    #: Fit the H2O profile per exposure, or share it; time series only.
    h2o_per_exposure: bool = True
    #: Fit the resolution R(λ) per exposure, or share it; time series only.
    resolution_per_exposure: bool = False
    #: Fit the wavelength solution per exposure, or share it; time series only.
    wave_per_exposure: bool = True

    # ---- Polynomial degrees / sizes ----
    #: Number of coefficients of the per-order log-resolution polynomial, a
    #: Legendre series (1 = constant R, 2 = linear in λ).
    n_resolution_coeffs: int = 2
    #: Number of coefficients of the per-order wavelength-shift polynomial, a
    #: Legendre series (1 = constant shift, 2 = + linear, 3 = + quadratic).
    n_wave_coeffs: int = 3
    #: Number of cubic B-spline weights in the per-order continuum.
    continuum_n_nodes: int = 20

    # ---- Instrument priors ----
    #: Prior widths (pixels) of the wavelength-shift Legendre coefficients, one per
    #: degree (constant, linear, quadratic, …); the last value repeats for higher
    #: degrees. Every wavelength-shift and resolution coefficient is bounded at its
    #: prior width.
    wave_prior_pix: Tuple[float, ...] = (2, 0.5, 0.5)
    #: Prior widths of the log-resolution Legendre coefficients, one per degree
    #: (constant, about ln ``resolution``; slope; …); the last value repeats.
    resolution_prior: Tuple[float, ...] = (0.5, 0.1)

    # ---- GP priors on the T and H2O profile deviations ----
    #: GP kernel for the temperature deviation, one of ``"matern52"``,
    #: ``"matern32"``, ``"rbf"`` or ``"rq"`` (rational quadratic).
    temp_gp_kernel: str = "matern52"
    #: GP kernel for the H2O log10-VMR deviation.
    h2o_gp_kernel: str = "matern52"
    #: Prior σ of the temperature deviation from the reference profile (K), about the
    #: temperature error of a GDAS analysis in the troposphere.
    temp_gp_sigma_k: float = 1.5
    #: GP length scale of the temperature deviation (km).
    temp_gp_length_scale_km: float = 2.0
    #: Prior σ of the H2O deviation (dex); 0.2 dex is a factor of 1.6, about the
    #: humidity error of a GDAS analysis.
    h2o_gp_sigma_dex: float = 0.2
    #: GP length scale of the H2O deviation (km).
    h2o_gp_length_scale_km: float = 1.0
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
    #: Where a layer's pressure, temperature and mixing ratios are taken:
    #: ``"mean_pressure"``, at its column-weighted mean pressure, the mean of its
    #: boundary pressures, which the far wings of the pressure-broadened lines (∝ P)
    #: integrate exactly; or ``"mid_altitude"``, half-way up the layer. The first halves
    #: the error of the layer sum at a given ``n_layers``.
    layer_centre: str = "mean_pressure"

    # ---- Instrument LSF ----
    #: Initial guess and prior mean of the resolving power, in units of 1e5
    #: (e.g. ``1.0`` = R 100 000).
    resolution: float = 1.0
    #: LSF shape, one of ``"gaussian"``, ``"voigt"`` (Lorentzian wings of fitted
    #: width), or ``"custom"`` (set implicitly by ``lsf_kernel_file``).
    lsf_profile: str = "gaussian"
    #: Lorentzian HWHM as a fraction of the Gaussian σ (Voigt profile only): the
    #: initial guess and prior mean of the width fitted with the resolution, one
    #: value for all orders; the fixed width when ``fit_resolution=False``.
    lsf_voigt_gamma_ratio: float = 0.01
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
    #: The fit stops once a full Gauss-Newton step would lower the loss (−ln
    #: posterior) by less than this, i.e. χ² by less than twice it.
    convergence_tol: float = 0.1
    #: Pixels whose normalised flux is below this value (saturated line cores) are
    #: masked out of the likelihood.
    saturation_mask_threshold: float = 0.05

    # ---- Reference atmosphere (T, P, H2O source; dry species always MIPAS) ----
    #: Source of the reference T, P and H2O (and O3) profiles. ``"mipas"`` (default)
    #: uses the bundled MIPAS ``.atm`` file. ``"gdas"`` uses the NOAA GDAS
    #: analysis column for the observing date and site, read from
    #: ``reference_profile_nc_path`` or auto-fetched for the observation's MJD and
    #: observatory. Dry species always come from MIPAS.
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
    #: ``stellar_alpha`` (fixed inputs, snapped to the nearest grid node).
    stellar_enabled: bool = False
    #: Stellar model grid; only ``"phoenix-newera"`` is available.
    stellar_grid: str = "phoenix-newera"
    #: Stellar effective temperature (K); required when ``stellar_enabled``.
    stellar_teff: Optional[float] = None
    #: Stellar surface gravity log g (cgs); required when ``stellar_enabled``.
    stellar_logg: Optional[float] = None
    #: Stellar metallicity [M/H].
    stellar_feh: float = 0.0
    #: Stellar alpha enhancement [α/Fe].
    stellar_alpha: float = 0.0
    #: Projected rotation velocity vsini (km/s), the initial guess and prior mean.
    vsini: float = 1.0
    #: Systemic radial velocity (km/s, barycentric frame), the initial guess and
    #: prior mean. The barycentric correction is added on top automatically.
    rv_kms: float = 0.0
    #: Fit the systemic RV (else fixed at ``rv_kms``).
    fit_rv: bool = True
    #: Fit vsini (else fixed at ``vsini``).
    fit_vsini: bool = True
    #: Half-width of the rotation kernel in model pixels; increase it for fast
    #: rotators so the kernel covers ±vsini.
    stellar_rot_half_width: int = 151
    #: Linear limb-darkening coefficient of the rotation kernel.
    stellar_epsilon: float = 0.6

    # ---- Learned stellar template (stellar_model="gp") ----
    #: ``"newera"`` multiplies the fixed PHOENIX-NewEra template (when
    #: ``stellar_enabled``). ``"gp"`` learns the stellar spectrum from the data, in
    #: one or several nights (:func:`~enuma.inference.fit.fit_nights`); it
    #: needs a time series.
    stellar_model: str = "newera"
    #: Mean of the learned template's prior: ``"newera"`` (the template selected by
    #: ``stellar_teff`` / ``stellar_logg`` / …, rotated by the fitted vsini),
    #: ``"flat"``, or a path to a two-column text file (rest-frame wavelength in
    #: nm, continuum-normalised flux).
    stellar_reference: str = "newera"
    #: Spacing of the template nodes (km/s); rounded to a whole number of
    #: model-grid samples.
    stellar_node_kms: float = 0.6
    #: Starting correlation length of the template prior (km/s), about a stellar
    #: line width; refined by the evidence.
    stellar_gp_length_kms: float = 3.0
    #: Starting amplitude of the template prior (relative flux); refined by the
    #: evidence, per order.
    stellar_gp_sigma: float = 0.05
    #: Rounds of (star step, telluric step) after the initial NewEra fit.
    stellar_em_iterations: int = 5
    #: Stop early when the relative change of −2 ln(evidence) between rounds falls
    #: below this; ``0`` always runs ``stellar_em_iterations`` rounds.
    stellar_em_tol: float = 0.0

    # ---- Per-line corrections of the line list ----
    #: Fit a strength correction ``ln(S / S_list)`` for every line of the line tables
    #: that is strong enough (``line_strength_tau_min``) and that the spectrum measures
    #: (``line_min_singular_value``). The tables are built once, with
    #: ``enuma build-lines``.
    fit_line_strengths: bool = False
    #: Fit a correction ``ln(γ / γ_list)`` of the collisional half-width of the strong
    #: lines (``line_width_tau_min``).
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
    #: this: only the wings of a strong line show its width.
    line_width_tau_min: float = 1.0
    #: Fit only the line corrections the spectrum measures: those that change it, when
    #: moved by their prior σ, by at least this many times its noise, summed in
    #: quadrature over the pixels (1: measured at least as well as the prior knows
    #: them; the rule of ``profile_min_singular_value``). The other lines stay as
    #: listed. ``None`` fits every line that is strong enough.
    line_min_singular_value: Optional[float] = 1.0
    #: Cap on the number of line corrections of a fit, the best measured ones first:
    #: the memory and the time of a fit grow with their number.
    line_max_parameters: int = 3000
    #: Multiplies the prior σ of every line correction (those of the line tables).
    line_prior_scale: float = 1.0

    @property
    def line_corrections(self) -> bool:
        """Whether the fit corrects any line of the line list."""
        return self.fit_line_strengths or self.fit_line_widths or self.fit_line_shifts

    def __post_init__(self):
        """Canonicalise (lower-case names, tuple-convert sequences) and validate the
        config-only invariants in place, so every ``FitConfig`` is canonical once
        constructed. Model-layer choice membership (GP kernel, LSF profile,
        reference-profile source) is checked in ``setup_model``.
        """
        _set = object.__setattr__
        _set(self, "species", tuple(x.lower() for x in self.species))
        if self.fit_species is not None:
            _set(self, "fit_species", tuple(x.lower() for x in self.fit_species))
            unknown = set(self.fit_species) - set(self.species)
            if unknown:
                raise ValueError(f"fit_species {sorted(unknown)} not in species {list(self.species)}.")
        _set(self, "temp_gp_kernel", self.temp_gp_kernel.lower())
        _set(self, "h2o_gp_kernel", self.h2o_gp_kernel.lower())
        _set(self, "lsf_profile", self.lsf_profile.lower())
        # A kernel file selects the empirical LSF; the two stay consistent so
        # downstream code only has to test ``lsf_profile == "custom"``.
        if self.lsf_kernel_file is not None:
            _set(self, "lsf_profile", "custom")
        elif self.lsf_profile == "custom":
            raise ValueError("lsf_profile='custom' requires lsf_kernel_file (a 2-column "
                             "velocity[km/s], amplitude text file).")
        _set(self, "reference_profile_source", self.reference_profile_source.lower())
        _set(self, "stellar_grid", self.stellar_grid.lower())
        _set(self, "stellar_model", self.stellar_model.lower())
        if self.stellar_model not in ("newera", "gp"):
            raise ValueError(f"stellar_model must be 'newera' or 'gp'; got {self.stellar_model!r}.")
        if self.stellar_reference.lower() in ("newera", "flat"):
            _set(self, "stellar_reference", self.stellar_reference.lower())
        for name, value in (("stellar_node_kms", self.stellar_node_kms),
                            ("stellar_gp_length_kms", self.stellar_gp_length_kms),
                            ("stellar_gp_sigma", self.stellar_gp_sigma),
                            ("temp_gp_sigma_k", self.temp_gp_sigma_k),
                            ("temp_gp_length_scale_km", self.temp_gp_length_scale_km),
                            ("h2o_gp_sigma_dex", self.h2o_gp_sigma_dex),
                            ("h2o_gp_length_scale_km", self.h2o_gp_length_scale_km)):
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value}.")
        for name in ("wave_prior_pix", "resolution_prior"):
            widths = tuple(float(x) for x in getattr(self, name))
            if not widths or min(widths) <= 0:
                raise ValueError(f"{name} must be a non-empty sequence of positive widths; "
                                 f"got {getattr(self, name)}.")
            _set(self, name, widths)
        for name, value, low in (("n_layers", self.n_layers, 4),
                                 ("continuum_n_nodes", self.continuum_n_nodes, 4),
                                 ("n_wave_coeffs", self.n_wave_coeffs, 1),
                                 ("n_resolution_coeffs", self.n_resolution_coeffs, 1),
                                 ("max_iterations", self.max_iterations, 0)):
            if value < low:
                raise ValueError(f"{name} must be >= {low}; got {value}.")
        if self.lsf_voigt_gamma_ratio < 0:
            raise ValueError("lsf_voigt_gamma_ratio must be non-negative.")
        if self.convergence_tol <= 0:
            raise ValueError(f"convergence_tol must be positive; got {self.convergence_tol}.")
        if self.profile_min_singular_value is not None and self.profile_min_singular_value < 0:
            raise ValueError("profile_min_singular_value must be non-negative or None.")
        if self.line_min_singular_value is not None and self.line_min_singular_value < 0:
            raise ValueError("line_min_singular_value must be non-negative or None.")
        for name in ("line_strength_tau_min", "line_width_tau_min"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative; got {getattr(self, name)}.")
        if self.line_prior_scale <= 0:
            raise ValueError(f"line_prior_scale must be positive; got {self.line_prior_scale}.")
        if self.line_max_parameters < 1:
            raise ValueError(f"line_max_parameters must be >= 1; got {self.line_max_parameters}.")
        if self.line_corrections and self.wind_enabled:
            raise NotImplementedError("Line corrections are not supported with wind_enabled.")
        if self.line_corrections and self.fit_windows:
            raise NotImplementedError("Line corrections are not supported with fit_windows.")
        _set(self, "layer_centre", self.layer_centre.lower())
        if self.layer_centre not in LAYER_CENTRE_CHOICES:
            raise ValueError(f"Unknown layer_centre {self.layer_centre!r}. "
                             f"Choices: {LAYER_CENTRE_CHOICES}.")
