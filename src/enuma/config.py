"""The fit configuration, :class:`FitConfig`, and the choices of its string fields."""

from dataclasses import dataclass, replace

from enuma.priors import Priors

__all__ = [
    "FitConfig",
    "LSF_PROFILE_CHOICES",
    "REFERENCE_PROFILE_CHOICES",
    "STELLAR_MODEL_CHOICES",
]

#: The instrument LSF shapes (:attr:`FitConfig.lsf_profile`).
LSF_PROFILE_CHOICES = ("gaussian", "voigt", "tophat", "custom")
#: The sources of the reference T, P, H2O and O3 profiles
#: (:attr:`FitConfig.reference_profile_source`).
REFERENCE_PROFILE_CHOICES = ("mipas", "gdas")
#: The stellar models (:attr:`FitConfig.stellar_model`).
STELLAR_MODEL_CHOICES = ("newera", "gp")


@dataclass(frozen=True, kw_only=True)
class FitConfig:
    """The configuration of a telluric fit, checked when it is built. Derive a variant with
    ``dataclasses.replace(fit_config, fit_continuum=False)``, or with :meth:`with_priors`
    for the priors."""

    # ---- Species ----
    #: Species in the forward model; each needs an opacity grid
    #: ``<opacity_dir>/<species>.hdf5``.
    species: tuple[str, ...] = ("h2o", "co2", "n2o", "ch4", "co", "o3", "o2", "no")
    #: The species of ``species`` to fit, H2O by its profile and the others by their column;
    #: ``None`` fits every one, an empty tuple none (all held at their prior means).
    fit_species: tuple[str, ...] | None = None

    # ---- Priors ----
    #: The prior of every free parameter (:class:`~enuma.priors.Priors`), e.g.
    #: ``priors=Priors(rv=Normal(20.9, 2.0), resolution=LogNormal(60_000))``. A parameter
    #: starts at its prior mean (a free continuum at its best fit to the data) and stays
    #: there when its ``fit_*`` toggle is off.
    priors: Priors = Priors()

    # ---- Atmosphere ----
    #: Fit the deviation of the temperature profile from the reference
    #: (``priors.temperature``).
    fit_temperature: bool = True
    #: Fit only the T and H2O profile modes the spectrum measures, those whose singular value
    #: of ``S_ε^-½ K S_a^½`` (Rodgers 2000) reaches this (1: as well as the prior knows them),
    #: and at least the best measured; the others stay at the reference. ``None`` fits all.
    profile_min_singular_value: float | None = 1.0
    #: Source of the reference T, P, H2O and O3 profiles, either ``"gdas"``, the NOAA GDAS
    #: column of the date and observatory, or ``"mipas"``, the bundled MIPAS ``.atm`` file,
    #: which always gives the other species.
    reference_profile_source: str = "gdas"
    #: Doppler-shift each layer's opacity by the GDAS line-of-sight wind (to first order);
    #: needs ``reference_profile_source="gdas"``.
    wind_enabled: bool = False
    #: Number of layers of the model atmosphere.
    n_layers: int = 49
    #: Top of the model atmosphere (km), from 30 to 120.
    z_top_km: float = 80.0
    #: Power-law exponent of the altitude sampling, at least 1 (equal steps); > 1 packs the
    #: layers near the surface, where most of the absorbing mass sits.
    z_sampling_exponent: float = 2.0

    # ---- Instrument resolution and LSF ----
    #: Fit the resolving power R₀ (``priors.resolution``), the shape ratio of the Voigt and
    #: top-hat LSFs, and κ, b and each order's departure as the toggles below say; else R
    #: stays at the priors' means.
    fit_resolution: bool = True
    #: With ``fit_resolution``, fit κ, the share of ln R that follows the pixel dispersion
    #: ``ln(λ / (dλ/dpix))`` (``priors.resolution_dispersion``); held at 1, the LSF has a
    #: fixed width in pixels.
    fit_resolution_dispersion: bool = False
    #: With ``fit_resolution``, fit b, the curvature of ln R that every order shares
    #: (``priors.resolution_curvature``).
    fit_resolution_curvature: bool = False
    #: With ``fit_resolution``, fit each order's departure from the instrument's ln R
    #: model (``priors.resolution_scatter``); else every order follows the model.
    fit_resolution_per_order: bool = False
    #: Number of coefficients of each order's departure, a Legendre series across the
    #: order (1: a constant factor, 2: + linear in λ).
    n_resolution_coeffs: int = 2
    #: LSF shape, ``"gaussian"``, ``"voigt"`` (``priors.lsf_gamma_ratio``), ``"tophat"``
    #: (the slit's image convolved with a Gaussian, ``priors.lsf_tophat_ratio``) or
    #: ``"custom"``, which ``lsf_kernel_file`` sets.
    lsf_profile: str = "gaussian"
    #: Number of chunks per order for the LSF, whose width varies along the order: its kernel
    #: runs linearly from one end of a chunk to the other.
    lsf_n_chunks: int = 80

    # ---- Wavelength solution and continuum ----
    #: Fit each order's wavelength-solution correction (``priors.wave_shift``); else it
    #: stays at the prior mean, no shift by default.
    fit_wave_solution: bool = True
    #: Number of coefficients of each order's wavelength shift, a Legendre series
    #: (1: a constant shift, 2: + linear, 3: + quadratic).
    n_wave_coeffs: int = 3
    #: Fit each order's B-spline continuum (``priors.continuum``); else it stays at the
    #: prior mean, 1 by default.
    fit_continuum: bool = True
    #: Number of cubic B-spline weights of each order's continuum.
    continuum_n_nodes: int = 20

    # ---- Star: the PHOENIX-NewEra template ----
    #: Multiply the transmission by the normalised PHOENIX-NewEra spectrum of the star,
    #: its Teff, log g and [M/H] snapped to the nearest grid node, [α/Fe] used as given.
    stellar_enabled: bool = False
    #: Stellar effective temperature (K), for the NewEra template.
    stellar_teff: float | None = None
    #: Stellar surface gravity log g (cgs), for the NewEra template.
    stellar_logg: float | None = None
    #: Stellar metallicity [M/H].
    stellar_feh: float = 0.0
    #: Stellar alpha enhancement [α/Fe].
    stellar_alpha: float = 0.0
    #: Fit the systemic RV (``priors.rv``); the barycentric correction is added to it.
    fit_rv: bool = True
    #: Fit vsini, as ln vsini (``priors.vsini``).
    fit_stellar_vsini: bool = True
    #: Linear limb-darkening coefficient of the rotation kernel.
    stellar_epsilon: float = 0.6
    #: Error of the NewEra template's line depths, added to every pixel's noise in
    #: quadrature: this many times the change the template makes to the model there at the
    #: start. 1 trusts where its lines are, not how deep; 0 takes it as exact.
    stellar_template_error: float = 1.0

    # ---- Learned stellar template ----
    #: ``"newera"`` multiplies the fixed NewEra template (with ``stellar_enabled``);
    #: ``"gp"`` learns the stellar spectrum (``priors.stellar_template``) from a time series
    #: of one or several nights (:func:`~enuma.inference.fit.fit_nights`).
    stellar_model: str = "newera"
    #: Spacing of the template nodes (km/s), rounded to whole model-grid samples.
    stellar_node_kms: float = 0.6
    #: Rounds of (star step, telluric step) after the initial NewEra fit.
    stellar_em_iterations: int = 5
    #: Stop once −2 ln(evidence) changes by less than this fraction between rounds; 0
    #: always runs ``stellar_em_iterations`` rounds.
    stellar_em_tol: float = 0.0

    # ---- Line corrections (their σ: priors.line_strength, line_width, line_shift) ----
    #: Fit a strength correction ``ln(S / S_list)`` of every line of the line tables that is
    #: strong enough (``line_strength_tau_min``) and measured (``line_min_singular_value``);
    #: the tables are built by :func:`~enuma.model.linelist.build_line_table`.
    fit_line_strengths: bool = False
    #: Fit a correction ``ln(γ / γ_list)`` of the collisional half-width of the strong
    #: lines (``line_width_tau_min``), with their strength.
    fit_line_widths: bool = False
    #: Fit a shift of the centre (km/s, positive to the red) of the same lines, for an
    #: error of the line position or of its pressure shift.
    fit_line_shifts: bool = False
    #: A line gets a strength correction when its peak optical depth through the
    #: reference column of the line tables reaches this. The tables hold no line below
    #: their own ``tau_min`` (0.05), so a lower value adds none.
    line_strength_tau_min: float = 0.05
    #: A line gets a width and a shift correction when its peak optical depth reaches this
    #: (only a strong line's wings show its width); at least ``line_strength_tau_min``.
    line_width_tau_min: float = 0.05
    #: Fit only the line corrections that, moved by their prior σ, change the spectrum by
    #: at least this many times its noise (in quadrature over the pixels), the rule of
    #: ``profile_min_singular_value``. ``None`` fits every strong line.
    line_min_singular_value: float | None = 1.0
    #: Cap on the number of line corrections, the best measured first; a fit's memory and
    #: time grow with it.
    line_max_parameters: int = 3000

    # ---- Time series (fit_timeseries, fit_nights) ----
    #: Fit the dry-species columns per exposure (True) or share them across the night.
    dry_vmr_per_exposure: bool = True
    #: Fit the temperature profile per exposure (True) or share it across the night.
    temperature_per_exposure: bool = True
    #: Fit the H2O profile per exposure (True) or share it across the night.
    h2o_per_exposure: bool = True
    #: Fit R₀ and each order's departures per exposure (True) or share them across the
    #: night; κ and b are always shared.
    resolution_per_exposure: bool = False
    #: Fit the wavelength solution per exposure (True) or share it across the night.
    wave_per_exposure: bool = True

    # ---- Data selection ----
    #: Optional ``((min_nm, max_nm), ...)`` windows; the full fit runs on the orders they
    #: overlap, then the other orders get their continuum, their wavelength solution and,
    #: with ``fit_resolution_per_order``, their departure in R, everything else held.
    #: ``None`` fits every order at once.
    fit_windows: tuple[tuple[float, float], ...] | None = None
    #: Pixels whose normalised flux is below this (saturated line cores) are masked out
    #: of the likelihood.
    saturation_mask_threshold: float = 0.05

    # ---- Optimiser ----
    #: Cap on the Levenberg-Marquardt iterations; a fit usually converges in 5-20.
    max_iterations: int = 100
    #: Once the Gauss-Newton step would lower the loss −ln P(x|y) by less than this
    #: (Rodgers's d² below twice it), the fit takes that step undamped and stops.
    convergence_tol: float = 1.0

    # ---- Files ----
    #: Opacity-grid directory; ``None`` uses ``$ENUMA_DATA_DIR/opacities``, else
    #: ``data/opacities`` in the repository.
    opacity_dir: str | None = None
    #: Line-table directory; ``None`` uses ``$ENUMA_DATA_DIR/lines``, else ``data/lines``
    #: in the repository.
    line_dir: str | None = None
    #: Cache of the downloaded GDAS and stellar data; ``None`` uses ``$ENUMA_CACHE``, else
    #: ``~/.cache/enuma``.
    cache_dir: str | None = None
    #: A pre-fetched GDAS column file for ``reference_profile_source="gdas"``; ``None``
    #: fetches the one of the observation's date and observatory.
    reference_profile_nc_path: str | None = None
    #: An empirical LSF, a two-column text file of velocity offset (km/s) and amplitude.
    #: It sets ``lsf_profile="custom"``: the kernel is applied as measured, and the fitted
    #: R(λ) and ``fit_resolution`` do nothing.
    lsf_kernel_file: str | None = None

    @property
    def free_species(self) -> tuple[str, ...]:
        """The species that are fitted, ``fit_species`` or every species when it is None."""
        return self.species if self.fit_species is None else self.fit_species

    @property
    def dry_species(self) -> tuple[str, ...]:
        """The species other than H2O, each with a column offset, free when it is in
        :attr:`free_species`."""
        return tuple(s for s in self.species if s != "h2o")

    def with_priors(self, **changes) -> "FitConfig":
        """A copy with the :class:`~enuma.priors.Priors` fields ``changes`` changed and
        the other priors kept: ``fit_config.with_priors(rv=Normal(20.9, 2.0))``."""
        return replace(self, priors=replace(self.priors, **changes))

    def __post_init__(self):
        for name in ("species", "fit_species"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"{name} takes a sequence of species, e.g. ({value!r},); got "
                                f"the string {value!r}.")
            if value is not None:
                object.__setattr__(self, name, tuple(s.lower() for s in value))
        for name, choices in (("lsf_profile", LSF_PROFILE_CHOICES),
                              ("reference_profile_source", REFERENCE_PROFILE_CHOICES),
                              ("stellar_model", STELLAR_MODEL_CHOICES)):
            value = getattr(self, name).lower()
            if value not in choices:
                raise ValueError(f"Unknown {name} {value!r}. Choices: {choices}.")
            object.__setattr__(self, name, value)
        # A kernel file selects the empirical LSF, so that the model only has to test
        # lsf_profile == "custom".
        if self.lsf_kernel_file is not None:
            object.__setattr__(self, "lsf_profile", "custom")
        elif self.lsf_profile == "custom":
            raise ValueError("lsf_profile='custom' requires lsf_kernel_file (a 2-column "
                             "velocity[km/s], amplitude text file).")
        for name, minimum in (("n_layers", 3), ("continuum_n_nodes", 4), ("n_wave_coeffs", 1),
                              ("n_resolution_coeffs", 1), ("max_iterations", 0),
                              ("z_sampling_exponent", 1), ("lsf_n_chunks", 1),
                              ("line_max_parameters", 1), ("stellar_template_error", 0),
                              ("line_strength_tau_min", 0), ("line_width_tau_min", 0)):
            value = getattr(self, name)
            if not value >= minimum:
                raise ValueError(f"{name} must be >= {minimum}; got {value}.")
        # Up to 30 km lies 98 % of the air above an observatory; the MIPAS file ends at 120 km.
        if not 30 <= self.z_top_km <= 120:
            raise ValueError(f"z_top_km must be between 30 and 120 (km); got {self.z_top_km}.")
        if not self.saturation_mask_threshold < 1:
            raise ValueError("saturation_mask_threshold must be below 1, the level of the "
                             f"normalised continuum; got {self.saturation_mask_threshold}.")
        for name in ("profile_min_singular_value", "line_min_singular_value"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative or None; got {value}.")
        for name in ("convergence_tol", "stellar_node_kms"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value}.")

        unknown = set(self.fit_species or ()) - set(self.species)
        if unknown:
            raise ValueError(f"fit_species {sorted(unknown)} not in species {list(self.species)}.")
        if not isinstance(self.priors, Priors):
            raise TypeError("priors must be a Priors (enuma.priors), e.g. "
                            f"priors=Priors(rv=Normal(20.0, 5.0)); got {self.priors!r}.")
        unknown = set(self.priors.named_species()) - set(self.species)
        if unknown:
            raise ValueError(f"The priors name species {sorted(unknown)} not in species "
                             f"{list(self.species)}.")

        if self.wind_enabled and self.reference_profile_source != "gdas":
            raise ValueError("wind_enabled=True requires reference_profile_source='gdas' "
                             "(winds are read from the GDAS analysis).")
        no_star = self.stellar_teff is None or self.stellar_logg is None
        if no_star and self.stellar_enabled and self.stellar_model == "newera":
            raise ValueError("stellar_enabled=True requires stellar_teff and stellar_logg.")
        if (no_star and self.stellar_model == "gp"
                and self.priors.stellar_template.reference == "newera"):
            raise ValueError("The 'newera' reference of priors.stellar_template needs "
                             "stellar_teff and stellar_logg (or use "
                             "TemplatePrior(reference='flat')).")
        if self.stellar_enabled and self.fit_stellar_vsini and self.priors.vsini.median <= 0:
            raise ValueError(f"priors.vsini must have a positive median to be fitted, which "
                             f"is in ln vsini; got {self.priors.vsini.median}.")

        fit_line_shapes = self.fit_line_widths or self.fit_line_shifts
        if fit_line_shapes and not self.fit_line_strengths:
            raise ValueError("fit_line_widths and fit_line_shifts need fit_line_strengths: a "
                             "line's width and shift are fitted only with its strength.")
        if fit_line_shapes and self.line_width_tau_min < self.line_strength_tau_min:
            raise ValueError(f"line_width_tau_min ({self.line_width_tau_min}) is below "
                             f"line_strength_tau_min ({self.line_strength_tau_min}): a line's "
                             "width and shift are corrected only with its strength.")
        # fit_line_strengths says whether the fit corrects any line (widths and shifts
        # come with strengths).
        if self.fit_line_strengths and self.wind_enabled:
            raise NotImplementedError("Line corrections are not supported with wind_enabled.")
        if self.fit_line_strengths and self.fit_windows:
            raise NotImplementedError("Line corrections are not supported with fit_windows.")
