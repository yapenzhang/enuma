"""The priors of a fit's free parameters: the prior classes and :class:`Priors`, the
``priors`` of :class:`~enuma.config.FitConfig`. An argument left out of a prior keeps the
default of its :class:`Priors` field: ``Normal(20.9)`` sets a mean and keeps the width."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

import numpy as np

__all__ = [
    "GP_KERNEL_CHOICES",
    "POLYNOMIAL_N_SIGMA",
    "Normal",
    "LogNormal",
    "GaussianProcess",
    "TemplatePrior",
    "Priors",
]

#: The GP kernels of the profile priors (:attr:`GaussianProcess.kernel`).
GP_KERNEL_CHOICES = ("matern52", "matern32", "rbf", "rq")

#: How many prior σ from its mean a coefficient of a polynomial parameter
#: (:attr:`Priors.wave_shift`, :attr:`Priors.resolution_scatter`), or the instrument's
#: resolving power (:attr:`Priors.resolution`), is expected to stay; a fit warns of those
#: further out.
POLYNOMIAL_N_SIGMA = 3.0


def _float(value, where: str, *, positive: bool = False) -> float | None:
    """``value`` as a finite float, positive if ``positive``; None stays None."""
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where} must be finite; got {value}.")
    if positive and value <= 0:
        raise ValueError(f"{where} must be positive; got {value}.")
    return value


@dataclass(frozen=True)
class Normal:
    """A Normal prior ``N(mean, sigma²)``.

    For a polynomial parameter (:attr:`Priors.wave_shift`, :attr:`Priors.resolution_scatter`),
    ``sigma`` may give one width per Legendre degree, from the constant term up, the last
    repeating for the higher degrees; ``mean`` is then the constant term's, the others'
    being 0. An argument left out (None) keeps the default of its :class:`Priors` field.
    """

    #: Prior mean, the parameter's start (but for a free continuum, which starts at its best
    #: fit to the data), and its value when the fit holds it fixed.
    mean: float | None = None
    #: Prior σ, one value or one per Legendre degree for a polynomial parameter.
    sigma: float | tuple[float, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "mean", _float(self.mean, "Normal.mean"))
        if self.sigma is not None:
            widths = tuple(float(s) for s in np.ravel(self.sigma))
            if not widths or not all(math.isfinite(w) and w > 0 for w in widths):
                raise ValueError("Normal.sigma must be positive and finite, or a non-empty "
                                 f"sequence of such widths; got {self.sigma!r}.")
            object.__setattr__(self, "sigma", widths if np.ndim(self.sigma) > 0 else widths[0])

    @property
    def loc(self) -> float:
        """The mean of the Normal on the fitted coordinate, ``mean``."""
        return self.mean

    def coefficients(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, sigma)`` of each coefficient of an ``n``-coefficient Legendre series,
        constant term first: the constant term about ``mean``, the others about 0."""
        loc = np.zeros(n)
        loc[0] = self.mean
        widths = self.sigma if isinstance(self.sigma, tuple) else (self.sigma,)
        return loc, np.array([widths[min(k, len(widths) - 1)] for k in range(n)])

    def polynomial_bound(self, n: int) -> float:
        """The largest ``|value|`` an ``n``-coefficient Legendre series takes on
        ``[-1, 1]`` with every coefficient within :data:`POLYNOMIAL_N_SIGMA` prior σ of its
        mean: ``|mean| + POLYNOMIAL_N_SIGMA Σ sigma_k``."""
        loc, scale = self.coefficients(n)
        return float(np.sum(np.abs(loc)) + POLYNOMIAL_N_SIGMA * np.sum(scale))


@dataclass(frozen=True)
class LogNormal:
    """A Normal prior on the natural log of a positive parameter,
    ``ln x ~ N(ln median, sigma²)``: ``x`` lies within a factor ``e^sigma`` of ``median``
    at 1σ. The fit steps in ``ln x``. An argument left out (None) keeps the default of its
    :class:`Priors` field."""

    #: Prior median, the parameter's start, and its value when the fit holds it fixed.
    median: float | None = None
    #: Prior σ of ``ln x``.
    sigma: float | None = None

    def __post_init__(self):
        median = _float(self.median, "LogNormal.median")
        if median is not None and median < 0:
            raise ValueError(f"LogNormal.median must be non-negative; got {median}.")
        object.__setattr__(self, "median", median)
        if np.ndim(self.sigma) != 0:
            raise ValueError(f"LogNormal.sigma must be one positive number; got "
                             f"{self.sigma!r}.")
        object.__setattr__(self, "sigma", _float(self.sigma, "LogNormal.sigma", positive=True))

    @property
    def loc(self) -> float:
        """The mean of the Normal on the fitted coordinate, ``ln median``; −inf for a
        median of 0, a parameter held at zero."""
        return math.log(self.median) if self.median > 0 else -math.inf


# The diagonal jitter of a GP prior covariance, relative to each layer's variance.
_PRIOR_JITTER = 1e-6


@dataclass(frozen=True)
class GaussianProcess:
    """A zero-mean Gaussian-process prior over altitude on the deviation of an
    atmospheric profile from its reference: the deviations of layers ``i`` and ``j``
    have covariance ``sigma² k(|z_i − z_j| / length_scale_km)``. An argument left out
    (None) keeps the default of its :class:`Priors` field."""

    #: Prior σ of the deviation in every layer, in the unit of its :class:`Priors` field.
    sigma: float | None = None
    #: Length scale (km) over which the deviations of the layers are correlated.
    length_scale_km: float | None = None
    #: The kernel ``k``, ``"matern52"``, ``"matern32"``, ``"rbf"`` or ``"rq"`` (rational
    #: quadratic).
    kernel: str | None = None

    def __post_init__(self):
        for name in ("sigma", "length_scale_km"):
            object.__setattr__(self, name, _float(getattr(self, name),
                                                  f"GaussianProcess.{name}", positive=True))
        if self.kernel is not None:
            object.__setattr__(self, "kernel", str(self.kernel).lower())
            if self.kernel not in GP_KERNEL_CHOICES:
                raise ValueError(f"GaussianProcess: unknown kernel {self.kernel!r}. "
                                 f"Choices: {GP_KERNEL_CHOICES}.")

    def cholesky(self, z_km: np.ndarray, *, sigma: float | np.ndarray | None = None
                 ) -> np.ndarray:
        """The Cholesky factor (float64) of the prior covariance of the deviations at the
        altitudes ``z_km`` (km), ``σ_i σ_j k(|z_i − z_j| / length_scale_km)``, with
        ``1e-6 σ_i²`` added on the diagonal. ``sigma``, one value or one per altitude,
        replaces :attr:`sigma`."""
        z = np.asarray(z_km)
        diff = z[:, None] - z[None, :]                          # (n, n)
        if self.kernel == "matern52":
            arg = np.sqrt(5.0) * np.abs(diff) / self.length_scale_km
            corr = (1.0 + arg + arg ** 2 / 3.0) * np.exp(-arg)
        elif self.kernel == "matern32":
            arg = np.sqrt(3.0) * np.abs(diff) / self.length_scale_km
            corr = (1.0 + arg) * np.exp(-arg)
        elif self.kernel == "rbf":                              # ExpSquared / RBF
            corr = np.exp(-0.5 * (diff / self.length_scale_km) ** 2)
        elif self.kernel == "rq":                               # RationalQuadratic, alpha = 2
            corr = (1.0 + 0.25 * (diff / self.length_scale_km) ** 2) ** -2.0
        else:
            raise ValueError(f"Unknown GP kernel '{self.kernel}'. Choices: {GP_KERNEL_CHOICES}")
        sigma = np.broadcast_to(self.sigma if sigma is None else sigma, np.shape(z_km))
        cov = sigma[:, None] * corr * sigma[None, :]
        return np.linalg.cholesky(cov + np.diag(_PRIOR_JITTER * sigma ** 2))


@dataclass(frozen=True)
class TemplatePrior:
    """The prior of the learned stellar template (``stellar_model="gp"``): a smooth
    Gaussian field about the ``reference`` spectrum, of amplitude ``sigma`` and
    correlation length ``length_scale_kms``, its amplitude following the reference's line
    depths. The evidence refines the amplitude and the length of every order from these
    starting values."""

    #: The prior mean, ``"newera"`` (the template ``stellar_teff`` / ``stellar_logg`` /
    #: … select, rotated by the fitted vsini), ``"flat"``, or a path to a two-column text
    #: file of rest-frame wavelength (nm) and continuum-normalised flux.
    reference: str = "newera"
    #: Starting amplitude (relative flux).
    sigma: float = 0.05
    #: Starting correlation length (km/s), about a stellar line width.
    length_scale_kms: float = 3.0

    def __post_init__(self):
        reference = str(self.reference)
        if reference.lower() in ("newera", "flat"):
            reference = reference.lower()
        object.__setattr__(self, "reference", reference)
        for name in ("sigma", "length_scale_kms"):
            object.__setattr__(self, name, _float(getattr(self, name),
                                                  f"TemplatePrior.{name}", positive=True))


class _SpeciesMap(Mapping):
    """An immutable ``{species: value}`` mapping that hashes and pickles, so that a
    :class:`Priors` holding one does too."""

    def __init__(self, items):
        self._items = dict(items)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __hash__(self):
        return hash(frozenset(self._items.items()))

    def __repr__(self):
        return repr(self._items)


# The column-offset prior of a dry species that Priors.dry_vmr leaves out.
_DEFAULT_DRY_VMR = Normal(0.0, 0.05)

#: A line-correction σ, one value for every line, ``{species: σ}``, or None for the
#: default of each species.
LineSigma = float | Mapping | None

_LINE_CORRECTIONS = ("strength", "width", "shift")
# The default σ of the line corrections (ln strength, ln width, shift in km/s), for want of
# errors in the line list: of these species, and of every other one.
_LINE_SIGMA = dict.fromkeys(("n2o", "o3", "co", "o2"), (0.05, 0.05, 0.1))
_DEFAULT_LINE_SIGMA = (0.10, 0.10, 0.1)


@dataclass(frozen=True, kw_only=True)
class Priors:
    """The prior of every free parameter of a fit; a parameter held fixed sits at its
    prior mean. A field left out keeps its default, and an argument left out of a prior
    (``Normal(20.9)``, ``GaussianProcess(sigma=3.0)``) keeps the default of its field."""

    # ---- Atmosphere ----
    #: Deviation of the temperature profile from the reference, ``sigma`` in K; 1.5 K is
    #: about the temperature error of a GDAS analysis in the troposphere. The model
    #: perturbs T relatively, so ΔT/T has σ ``sigma / T_ref`` in each layer.
    temperature: GaussianProcess = GaussianProcess(sigma=1.5, length_scale_km=2.0,
                                                   kernel="matern52")
    #: Deviation of the H2O profile from the reference, ``sigma`` in dex; 0.2 dex, a
    #: factor 1.6, is about the humidity error of a GDAS analysis.
    h2o: GaussianProcess = GaussianProcess(sigma=0.2, length_scale_km=1.0,
                                           kernel="matern52")
    #: Column offset (dex) of each dry species, which scales its whole reference profile:
    #: a :class:`Normal` for every species, or a ``{species: Normal}`` mapping, whose
    #: unlisted species keep ``Normal(0.0, 0.05)``.
    dry_vmr: Normal | Mapping = _DEFAULT_DRY_VMR

    # ---- Instrument ----
    #: Resolving power R₀ of the instrument's model
    #: ``ln R = ln R₀ + κ (D − D_ref) + b P₂(x)``, to which each order adds its departure
    #: (:attr:`resolution_scatter`); D is ``ln(λ / (dλ/dpix))`` and D_ref its mean over the
    #: observed pixels, so R₀ is about R in the middle of the spectrum. Set ``median``
    #: close to the instrument's R.
    resolution: LogNormal = LogNormal(100_000.0, 0.5)
    #: Each order's departure from the instrument's ln R model, a Legendre series across
    #: the order (its mean ln R, its slope, …): ``mean`` is the constant term's, and
    #: ``sigma`` gives each degree's width, the last repeating. The default lets an order's
    #: mean R, and its change from the centre of the order to an end, differ from the
    #: model's by about 5 % at 1σ.
    resolution_scatter: Normal = Normal(0.0, (0.05, 0.05))
    #: κ, the share of ln R that follows the pixel dispersion, R ∝ (λ / (dλ/dpix))^κ; 1 for
    #: an LSF of fixed width in pixels (the camera's and detector's blur), 0 for one of
    #: fixed resolving power (the slit image of an echelle); 0.5 ± 0.5 covers both. On a
    #: grid of equal steps of ln λ, κ does nothing.
    resolution_dispersion: Normal = Normal(0.5, 0.5)
    #: b, the curvature of ln R across every order beyond the dispersion's, the coefficient
    #: of ``P₂(x) = (3x² − 1) / 2`` in the order's coordinate x from −1 to 1: below 0, R
    #: peaks inside the orders. 0 ± 0.1 keeps R at the ends of an order within about 15 %
    #: of its centre's.
    resolution_curvature: Normal = Normal(0.0, 0.1)
    #: Lorentzian HWHM over the Gaussian σ of the Voigt LSF (``lsf_profile="voigt"``), one
    #: value for every order, fitted in its log with the resolution; the default knows it
    #: within a factor e^1.5 ≈ 4.5 of 0.1.
    lsf_gamma_ratio: LogNormal = LogNormal(0.1, 1.5)
    #: Full width of the top hat over the Gaussian σ of the top-hat LSF
    #: (``lsf_profile="tophat"``), fitted in its log with the resolution. Near 0 it changes
    #: the profile only as its fourth power, so the default starts it at 2, a top hat about
    #: as wide as the Gaussian's FWHM, within a factor e.
    lsf_tophat_ratio: LogNormal = LogNormal(2.0, 1.0)
    #: Wavelength-solution correction of each order, a shift in pixels; ``sigma`` gives
    #: the width of each Legendre degree (constant, linear, quadratic, …; the last repeats).
    wave_shift: Normal = Normal(0.0, (2.0, 0.5, 0.5))
    #: Weights of the B-spline continuum of each order, in normalised flux.
    continuum: Normal = Normal(1.0, 0.1)

    # ---- Star ----
    #: Systemic radial velocity of the star (km/s), in the barycentric frame; the
    #: barycentric correction is added to it.
    rv: Normal = Normal(0.0, 1.0)
    #: Projected rotation velocity vsini of the star (km/s).
    vsini: LogNormal = LogNormal(1.0, 1.0)
    #: The learned stellar template (``stellar_model="gp"``).
    stellar_template: TemplatePrior = TemplatePrior()

    # ---- Line corrections ----
    #: σ of the line-strength corrections ln(S / S_list), one value for every line, a
    #: ``{species: sigma}`` mapping, or None. A species left out takes the default,
    #: 0.05 for N2O, O3, CO and O2 and 0.10 for every other.
    line_strength: LineSigma = None
    #: σ of the line-width corrections ln(γ / γ_list), set as ``line_strength``, with
    #: the same defaults.
    line_width: LineSigma = None
    #: σ of the line-centre shifts (km/s), set as ``line_strength``; by default
    #: 0.1 km/s.
    line_shift: LineSigma = None

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.default is None:                       # a line-correction σ
                if isinstance(value, Mapping):
                    value = _SpeciesMap({str(s).lower(): _line_sigma(v, f"{f.name}[{s!r}]")
                                         for s, v in value.items()})
                elif value is not None:
                    value = _line_sigma(value, f.name)
            elif f.name == "dry_vmr" and isinstance(value, Mapping):
                value = _SpeciesMap({str(s).lower(): _with_defaults(v, f.default,
                                                                    f"dry_vmr[{s!r}]")
                                     for s, v in value.items()})
            else:
                value = _with_defaults(value, f.default, f.name)
            object.__setattr__(self, f.name, value)
        if isinstance(self.dry_vmr, Mapping) and "h2o" in self.dry_vmr:
            raise ValueError("Priors.dry_vmr names h2o, whose profile has its own prior, "
                             "Priors.h2o.")
        for name in ("resolution", "lsf_gamma_ratio", "lsf_tophat_ratio"):
            if getattr(self, name).median <= 0:
                raise ValueError(f"Priors.{name}: the median must be positive, as the fit "
                                 f"steps in its log; got {getattr(self, name).median}.")
        if self.resolution.median < 1000:
            raise ValueError("Priors.resolution: the median is the resolving power R itself, "
                             "e.g. LogNormal(60_000), and must be at least 1000; got "
                             f"{self.resolution.median}.")

    def dry_vmr_for(self, species: str) -> Normal:
        """The prior of the column offset (dex) of the dry species ``species``."""
        if isinstance(self.dry_vmr, Mapping):
            return self.dry_vmr.get(species, _DEFAULT_DRY_VMR)
        return self.dry_vmr

    def line_sigma_for(self, correction: str, species: str) -> float:
        """The prior σ of the ``correction`` (``"strength"``, ``"width"`` or
        ``"shift"``) of the lines of ``species``."""
        if correction not in _LINE_CORRECTIONS:
            raise ValueError(f"correction must be one of {_LINE_CORRECTIONS}; got "
                             f"{correction!r}.")
        sigma = getattr(self, f"line_{correction}")
        if isinstance(sigma, Mapping):
            sigma = sigma.get(species)
        if sigma is None:
            sigma = _LINE_SIGMA.get(species, _DEFAULT_LINE_SIGMA)[
                _LINE_CORRECTIONS.index(correction)]
        return sigma

    def named_species(self) -> tuple[str, ...]:
        """The species that ``dry_vmr`` and the line corrections name, when given as
        ``{species: …}`` mappings."""
        names = []
        for value in (self.dry_vmr, self.line_strength, self.line_width, self.line_shift):
            if isinstance(value, Mapping):
                names.extend(s for s in value if s not in names)
        return tuple(names)


def _with_defaults(prior, default, name: str):
    """``prior`` with every argument it leaves out (None) taken from ``default``, the
    default of its :class:`Priors` field. ``prior`` must have the type of ``default``, and
    one width where ``default`` has one."""
    if not isinstance(prior, type(default)):
        raise TypeError(f"Priors.{name} must be a {type(default).__name__}, e.g. "
                        f"{default!r}; got {prior!r}.")
    if isinstance(prior.sigma, tuple) and not isinstance(default.sigma, tuple):
        raise ValueError(f"Priors.{name}: sigma must be a single width; got {prior.sigma}.")
    unset = {f.name: getattr(default, f.name) for f in fields(prior)
             if getattr(prior, f.name) is None}
    return replace(prior, **unset) if unset else prior


def _line_sigma(value, name: str) -> float:
    """A line-correction σ, a positive number."""
    if isinstance(value, (Normal, LogNormal)) or np.ndim(value) != 0:
        raise TypeError(f"Priors.{name} takes a σ, a positive number; got {value!r}.")
    return _float(value, f"Priors.{name}", positive=True)
