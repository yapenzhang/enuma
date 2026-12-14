"""
The priors of the fit's free parameters, all set in one place: :class:`Priors`, the
``priors`` field of :class:`~enuma.config.FitConfig`.

Each field of :class:`Priors` names a free parameter and holds its prior, one of

* :class:`Normal`, ``N(mean, sigma²)``;
* :class:`LogNormal`, a Normal on the natural log of a positive parameter, which the fit
  steps in: the parameter is known to within a factor;
* :class:`GaussianProcess`, for the deviation of an atmospheric profile from its
  reference, smooth over altitude;
* :class:`TemplatePrior`, the prior of the learned stellar template.

Every parameter starts at its prior mean (the median of a :class:`LogNormal`), and stays
there when its ``fit_*`` toggle of :class:`~enuma.config.FitConfig` holds it fixed; the
continuum starts at its least-squares fit to the data instead. An argument left out of a
prior keeps the default of its :class:`Priors` field, so ``Normal(20.9)`` sets a mean and
keeps the default width::

    from enuma import FitConfig, LogNormal, Normal, Priors

    fc = FitConfig(
        stellar_enabled=True, stellar_teff=3200, stellar_logg=5.0,
        priors=Priors(
            rv=Normal(20.9, 2.0),                     # km/s
            vsini=LogNormal(3.0, 0.5),                # km/s, within a factor e^0.5
            resolution=LogNormal(60_000),             # R; the default width
            dry_vmr={"co2": Normal(sigma=0.01)},      # dex; other species N(0, 0.05)
        ),
    )

A variant changes some priors and keeps the others:
``fc.with_priors(rv=Normal(15.0, 2.0))``.
"""
import dataclasses
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Tuple, Union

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
#: resolving power (:attr:`Priors.resolution`), is expected to stay. The fit warns of
#: those that end further out.
POLYNOMIAL_N_SIGMA = 3.0

#: A width: one value, or one per Legendre degree of a polynomial parameter.
Sigma = Union[float, Tuple[float, ...]]

logger = logging.getLogger("enuma.priors")

# The per-degree widths of Priors.resolution already warned of, so a Priors rebuilt
# from the same arguments (FitConfig.with_priors) warns once.
_WARNED_RESOLUTION_WIDTHS = set()


def _set(obj, name: str, value) -> None:
    """Set a field of a frozen dataclass in its ``__post_init__``."""
    object.__setattr__(obj, name, value)


def _widths(sigma, owner: str) -> Optional[Sigma]:
    """``sigma`` as a float, or as a tuple of floats when it gives one width per degree,
    each positive and finite; None stays None."""
    if sigma is None:
        return None
    many = np.ndim(sigma) > 0
    widths = tuple(float(s) for s in np.ravel(sigma))
    if not widths or not all(math.isfinite(w) and w > 0 for w in widths):
        raise ValueError(f"{owner}: sigma must be positive and finite, or a non-empty "
                         f"sequence of such widths; got {sigma!r}.")
    return widths if many else widths[0]


def _finite(value, owner: str, name: str) -> Optional[float]:
    """``value`` as a finite float; None stays None."""
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{owner}: {name} must be finite; got {value}.")
    return value


def _positive(value, owner: str, name: str) -> Optional[float]:
    """``value`` as a positive finite float; None stays None."""
    value = _finite(value, owner, name)
    if value is not None and value <= 0:
        raise ValueError(f"{owner}: {name} must be positive; got {value}.")
    return value


def _per_degree(sigma: Sigma, n: int) -> np.ndarray:
    """The widths of an ``n``-coefficient Legendre series in coefficient order, constant
    term first, from ``sigma`` given per degree from the constant up, the last value
    repeating for the higher degrees."""
    widths = sigma if isinstance(sigma, tuple) else (sigma,)
    return np.array([widths[min(k, len(widths) - 1)] for k in range(n)])


def _need(prior, *names: str) -> None:
    """Raise unless the fields ``names`` of ``prior`` are set."""
    unset = [name for name in names if getattr(prior, name) is None]
    if unset:
        raise ValueError(f"{prior!r} leaves {' and '.join(unset)} unset: set "
                         f"{'it' if len(unset) == 1 else 'them'}, or pass the prior to "
                         "Priors, which fills in its defaults.")


@dataclass(frozen=True)
class Normal:
    """A Normal prior ``N(mean, sigma²)``.

    For a polynomial parameter (:attr:`Priors.wave_shift`), ``sigma`` may give one width
    per Legendre degree, from the constant term up, the last repeating for the higher
    degrees; ``mean`` is then the constant term's, the others' being 0. A fit warns of
    the orders whose coefficients end more than :data:`POLYNOMIAL_N_SIGMA` σ from
    their means.

    An argument left out (None) keeps the default of the :class:`Priors` field the prior
    is given to.
    """
    #: Prior mean, the parameter's start, and its value when the fit holds it fixed.
    mean: Optional[float] = None
    #: Prior σ: one value, or one per Legendre degree for a polynomial parameter.
    sigma: Optional[Sigma] = None

    def __post_init__(self):
        _set(self, "mean", _finite(self.mean, "Normal", "mean"))
        _set(self, "sigma", _widths(self.sigma, "Normal"))

    @property
    def loc(self) -> float:
        """The mean of the Normal on the fitted coordinate: ``mean``."""
        _need(self, "mean")
        return self.mean

    def coefficients(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(mean, sigma)`` of each coefficient of an ``n``-coefficient Legendre series,
        constant term first: the constant term about ``mean``; the others about 0."""
        _need(self, "mean", "sigma")
        loc = np.zeros(n)
        loc[0] = self.mean
        return loc, _per_degree(self.sigma, n)

    def polynomial_bound(self, n: int, n_sigma: float = POLYNOMIAL_N_SIGMA) -> float:
        """The largest ``|value|`` an ``n``-coefficient Legendre series takes on
        ``[-1, 1]`` with every coefficient within ``n_sigma`` prior widths of its
        mean: ``|mean| + n_sigma Σ sigma_k``."""
        loc, scale = self.coefficients(n)
        return float(np.sum(np.abs(loc)) + n_sigma * np.sum(scale))


@dataclass(frozen=True)
class LogNormal:
    """A Normal prior on the natural log of a positive parameter,
    ``ln x ~ N(ln median, sigma²)``: ``x`` lies within a factor ``e^sigma`` of ``median``
    at 1σ. The fit steps in ``ln x``.

    For a polynomial parameter (a Legendre series in ``ln x``), ``sigma`` may give one
    width per Legendre degree, from the constant term
    up, the last repeating for the higher degrees; ``median`` is then the constant
    term's, the others' being 0. A fit warns of the orders whose coefficients end more
    than :data:`POLYNOMIAL_N_SIGMA` σ from their means.

    An argument left out (None) keeps the default of the :class:`Priors` field the prior
    is given to.
    """
    #: Prior median, the parameter's start, and its value when the fit holds it fixed.
    median: Optional[float] = None
    #: Prior σ of ``ln x``: one value, or one per Legendre degree.
    sigma: Optional[Sigma] = None

    def __post_init__(self):
        median = _finite(self.median, "LogNormal", "median")
        if median is not None and median < 0:
            raise ValueError(f"LogNormal: median must be non-negative; got {median}.")
        _set(self, "median", median)
        _set(self, "sigma", _widths(self.sigma, "LogNormal"))

    @property
    def loc(self) -> float:
        """The mean of the Normal on the fitted coordinate, ``ln median``; −inf for a
        median of 0, a parameter held at zero."""
        _need(self, "median")
        return math.log(self.median) if self.median > 0 else -math.inf

    def coefficients(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(mean, sigma)`` of each coefficient of an ``n``-coefficient Legendre series
        in ``ln x``, constant term first: the constant term about ``ln median``; the
        others about 0."""
        _need(self, "median", "sigma")
        loc = np.zeros(n)
        loc[0] = self.loc
        return loc, _per_degree(self.sigma, n)


@dataclass(frozen=True)
class GaussianProcess:
    """A zero-mean Gaussian-process prior over altitude on the deviation of an
    atmospheric profile from its reference: the deviations of layers ``i`` and ``j``
    have covariance ``sigma² k(|z_i − z_j| / length_scale_km)``.

    An argument left out (None) keeps the default of the :class:`Priors` field the prior
    is given to.
    """
    #: Prior σ of the deviation in every layer, in the unit of its :class:`Priors` field.
    sigma: Optional[float] = None
    #: Length scale (km) over which the deviations of the layers are correlated.
    length_scale_km: Optional[float] = None
    #: The kernel ``k``: ``"matern52"``, ``"matern32"``, ``"rbf"`` or ``"rq"`` (rational
    #: quadratic).
    kernel: Optional[str] = None

    def __post_init__(self):
        _set(self, "sigma", _positive(self.sigma, "GaussianProcess", "sigma"))
        _set(self, "length_scale_km", _positive(self.length_scale_km, "GaussianProcess",
                                                "length_scale_km"))
        if self.kernel is not None:
            _set(self, "kernel", str(self.kernel).lower())
            if self.kernel not in GP_KERNEL_CHOICES:
                raise ValueError(f"GaussianProcess: unknown kernel {self.kernel!r}. "
                                 f"Choices: {GP_KERNEL_CHOICES}.")


@dataclass(frozen=True)
class TemplatePrior:
    """The prior of the learned stellar template (``stellar_model="gp"``, see
    :ref:`stellar-learned`): a smooth Gaussian field about the ``reference`` spectrum,
    of amplitude ``sigma`` and correlation length ``length_scale_kms``, its amplitude
    following the reference's line depths. The evidence refines the amplitude and the
    length of every order, from these starting values."""
    #: The prior mean: ``"newera"`` (the template ``stellar_teff`` / ``stellar_logg`` /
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
        _set(self, "reference", reference)
        _set(self, "sigma", _positive(self.sigma, "TemplatePrior", "sigma"))
        _set(self, "length_scale_kms", _positive(self.length_scale_kms, "TemplatePrior",
                                                 "length_scale_kms"))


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


#: The column-offset prior of a dry species that :attr:`Priors.dry_vmr` leaves out.
DEFAULT_DRY_VMR = Normal(0.0, 0.05)

#: A line-correction σ: one value for every line, ``{species: σ}``, or None for the
#: line tables' own.
LineSigma = Union[None, float, Mapping]

_LINE_CORRECTIONS = ("strength", "width", "shift")


def _for_species(value, species: str, default):
    """``value`` for ``species``: ``value`` itself unless it is a mapping; else its entry
    for ``species``, or ``default`` when it has none."""
    if isinstance(value, Mapping):
        return value.get(species, default)
    return value


@dataclass(frozen=True)
class Priors:
    """The prior of every free parameter of a fit. A prior applies when its parameter is
    free; a parameter held fixed sits at its prior mean.

    Build one with keyword arguments; every field left out keeps its default, and every
    argument left out of a prior (``Normal(20.9)``, ``GaussianProcess(sigma=3.0)``)
    keeps the default of its field. :meth:`~enuma.config.FitConfig.with_priors` derives
    a configuration with some priors changed.
    """

    # ---- Atmosphere ----
    #: Deviation of the temperature profile from the reference, ``sigma`` in kelvin: 1.5 K
    #: is about the temperature error of a GDAS analysis in the troposphere. The model
    #: perturbs T relatively, so ΔT/T has σ ``sigma / T_ref`` in each layer.
    temperature: GaussianProcess = GaussianProcess(sigma=1.5, length_scale_km=2.0,
                                                   kernel="matern52")
    #: Deviation of the H2O profile from the reference, ``sigma`` in dex: 0.2 dex, a
    #: factor 1.6, is about the humidity error of a GDAS analysis.
    h2o: GaussianProcess = GaussianProcess(sigma=0.2, length_scale_km=1.0,
                                           kernel="matern52")
    #: Column offset of each dry species (dex), which scales its whole reference profile:
    #: a :class:`Normal` for every species, or a ``{species: Normal}`` mapping, whose
    #: unlisted species keep ``Normal(0.0, 0.05)``.
    dry_vmr: Union[Normal, Mapping] = DEFAULT_DRY_VMR

    # ---- Instrument ----
    #: Resolving power R = λ/Δλ of the instrument, R₀ of its model
    #: ``ln R = ln R₀ + κ (D − D_ref) + b P₂(x)``, to which each order adds its departure
    #: (:attr:`resolution_scatter`). ``D = ln(λ / (dλ/dpix))`` comes from the wavelength
    #: grid; κ and b have the priors :attr:`resolution_dispersion` and
    #: :attr:`resolution_curvature`; D_ref is the mean of D over the observed pixels, so
    #: R₀ is about the instrument's R in the middle of the spectrum. ``median`` is R₀
    #: (e.g. 60 000) and ``sigma`` the width of ln R₀: R₀ lies within a factor
    #: ``e^sigma`` of ``median`` at 1σ. Set ``median`` close to the instrument's
    #: resolving power.
    resolution: LogNormal = LogNormal(100_000.0, 0.5)
    #: How far the ln R of each order departs from the instrument's model of
    #: :attr:`resolution`: σ of each degree of a Legendre series across the order (its
    #: mean ln R, its slope, its curvature, …; the last repeats), about 0. The default
    #: lets the mean R of an order, and its change across the order, differ from the
    #: model's by about 5 % at 1σ.
    resolution_scatter: Sigma = (0.05, 0.05)
    #: κ, the share of ln R that follows the pixel dispersion: ln R changes by κ times
    #: the change of D = ln(λ / (dλ/dpix)), R ∝ (λ / (dλ/dpix))^κ. 1 for an LSF of fixed
    #: width in pixels (the camera's and detector's blur), 0 for one of fixed resolving
    #: power (the slit image of an echelle); the default, 0.5 ± 0.5, covers both. On a
    #: grid of equal steps of λ, D is ln λ plus a constant and R ∝ λ^κ; on one resampled
    #: to equal steps of ln λ, D is constant and κ does nothing.
    resolution_dispersion: Normal = Normal(0.5, 0.5)
    #: b, the curvature of ln R across every order beyond the dispersion's, the
    #: coefficient of the Legendre polynomial ``P₂(x) = (3x² − 1) / 2`` in the order's
    #: coordinate x from −1 to 1: below 0, R peaks inside the orders, as when the
    #: camera's focus worsens toward the edges of its field. 0 ± 0.1 by default: R at the
    #: ends of an order within about 15 % of its centre's.
    resolution_curvature: Normal = Normal(0.0, 0.1)
    #: Lorentzian HWHM over the Gaussian σ of the Voigt LSF (``lsf_profile="voigt"``),
    #: one value for every order, fitted with the resolution. The fit steps in its log,
    #: so the ratio stays positive; the default knows it within a factor e^1.5 ≈ 4.5
    #: of 0.1.
    lsf_gamma_ratio: LogNormal = LogNormal(0.1, 1.5)
    #: Full width of the top hat over the σ of the Gaussian of the top-hat LSF
    #: (``lsf_profile="tophat"``), one value for every order, fitted with the
    #: resolution. The fit steps in its log. Near 0 the ratio changes the profile only
    #: as its fourth power, so the fit cannot move it away from there: the default
    #: starts it at 2, a top hat about as wide as the Gaussian's FWHM, and knows it
    #: within a factor e of that.
    lsf_tophat_ratio: LogNormal = LogNormal(2.0, 1.0)
    #: Wavelength-solution correction of each order, a shift in pixels: ``sigma`` gives
    #: the width of each Legendre degree (constant, linear, quadratic, …; the last
    #: repeats).
    wave_shift: Normal = Normal(0.0, (2.0, 0.5, 0.5))
    #: Weights of the B-spline continuum of each order, in normalised flux.
    continuum: Normal = Normal(1.0, 0.1)

    # ---- Star ----
    #: Systemic radial velocity of the star (km/s), in the barycentric frame; the
    #: barycentric correction is added on top.
    rv: Normal = Normal(0.0, 1.0)
    #: Projected rotation velocity vsini of the star (km/s)
    vsini: LogNormal = LogNormal(1.0, 1.0)
    #: The learned stellar template (``stellar_model="gp"``).
    stellar_template: TemplatePrior = TemplatePrior()

    # ---- Line corrections ----
    #: σ of the line-strength corrections ln(S / S_list): one value for every line, a
    #: ``{species: sigma}`` mapping, or None. A species left out keeps the σ of its line
    #: table: 0.10 for H2O, CO2 and CH4, 0.05 for N2O, O3, CO and O2.
    line_strength: LineSigma = None
    #: σ of the line-width corrections ln(γ / γ_list), set as ``line_strength``; the line
    #: tables give the same σ as for the strength.
    line_width: LineSigma = None
    #: σ of the line-centre shifts (km/s), set as ``line_strength``; the line tables give
    #: 0.1 km/s.
    line_shift: LineSigma = None

    def __post_init__(self):
        defaults = {f.name: f.default for f in dataclasses.fields(self)}
        for name, kind in (("temperature", GaussianProcess), ("h2o", GaussianProcess),
                           ("resolution", LogNormal), ("lsf_gamma_ratio", LogNormal),
                           ("lsf_tophat_ratio", LogNormal),
                           ("resolution_dispersion", Normal), ("resolution_curvature", Normal),
                           ("wave_shift", Normal), ("continuum", Normal), ("rv", Normal),
                           ("vsini", LogNormal), ("stellar_template", TemplatePrior)):
            _set(self, name, _filled(getattr(self, name), defaults[name], kind, name))
        for name in ("lsf_gamma_ratio", "lsf_tophat_ratio", "continuum", "rv", "vsini",
                     "resolution_dispersion", "resolution_curvature"):
            _scalar_sigma(getattr(self, name), name)
        if self.resolution.median is not None and self.resolution.median <= 0:
            raise ValueError("Priors.resolution: the median must be positive, a resolving "
                             f"power; got {self.resolution.median}.")
        if isinstance(self.resolution.sigma, tuple):
            # One width per degree set the common ln R series before the instrument's
            # model; the level keeps the first, and the orders' departures have theirs.
            widths = self.resolution.sigma
            if len(widths) > 1 and widths not in _WARNED_RESOLUTION_WIDTHS:
                _WARNED_RESOLUTION_WIDTHS.add(widths)
                logger.warning(
                    "Priors.resolution takes one width now, that of ln R₀; using %g of "
                    "%s. The change of R across each order is the model's (κ and b, "
                    "priors.resolution_dispersion and priors.resolution_curvature) plus "
                    "each order's departure, whose widths are priors.resolution_scatter.",
                    widths[0], widths)
            _set(self, "resolution", dataclasses.replace(self.resolution, sigma=widths[0]))
        if isinstance(self.resolution_scatter, (Normal, LogNormal)):
            raise TypeError("Priors.resolution_scatter takes the σ of each degree, a "
                            "number or a sequence of numbers, e.g. (0.05, 0.05); got "
                            f"{self.resolution_scatter!r}.")
        _set(self, "resolution_scatter", _widths(self.resolution_scatter,
                                                 "Priors.resolution_scatter"))
        for name in ("lsf_gamma_ratio", "lsf_tophat_ratio"):
            if getattr(self, name).median <= 0:
                raise ValueError(f"Priors.{name}: the median must be positive, as the "
                                 f"fit steps in the log of the ratio; got "
                                 f"{getattr(self, name).median}.")

        if isinstance(self.dry_vmr, Mapping):
            entries = {}
            for species, prior in self.dry_vmr.items():
                key = f"dry_vmr[{species!r}]"
                entries[str(species).lower()] = _scalar_sigma(
                    _filled(prior, DEFAULT_DRY_VMR, Normal, key), key)
            if "h2o" in entries:
                raise ValueError("Priors.dry_vmr names h2o, whose profile has its own "
                                 "prior, Priors.h2o.")
            _set(self, "dry_vmr", _SpeciesMap(entries))
        else:
            _set(self, "dry_vmr", _scalar_sigma(
                _filled(self.dry_vmr, DEFAULT_DRY_VMR, Normal, "dry_vmr"), "dry_vmr"))

        for correction in _LINE_CORRECTIONS:
            name = f"line_{correction}"
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = _SpeciesMap({str(s).lower(): _line_sigma(v, f"{name}[{s!r}]")
                                     for s, v in value.items()})
            elif value is not None:
                value = _line_sigma(value, name)
            _set(self, name, value)

    def resolution_scatter_widths(self, n: int) -> np.ndarray:
        """σ of each coefficient of an order's departure from the instrument's ln R
        model, a series of ``n`` coefficients, constant term first
        (:attr:`resolution_scatter`)."""
        return _per_degree(self.resolution_scatter, n)

    def dry_vmr_for(self, species: str) -> Normal:
        """The prior of the column offset (dex) of the dry species ``species``."""
        return _for_species(self.dry_vmr, species, DEFAULT_DRY_VMR)

    def line_sigma_for(self, correction: str, species: str) -> Optional[float]:
        """The prior σ of the ``correction`` (``"strength"``, ``"width"`` or
        ``"shift"``) of the lines of ``species``; None leaves those of its line table."""
        if correction not in _LINE_CORRECTIONS:
            raise ValueError(f"correction must be one of {_LINE_CORRECTIONS}; got "
                             f"{correction!r}.")
        return _for_species(getattr(self, f"line_{correction}"), species, None)

    def species(self) -> Tuple[str, ...]:
        """The species the per-species priors name (``dry_vmr`` and the line
        corrections, given as mappings)."""
        names = []
        for value in (self.dry_vmr, self.line_strength, self.line_width, self.line_shift):
            if isinstance(value, Mapping):
                names.extend(s for s in value if s not in names)
        return tuple(names)


def _filled(prior, default, kind, name: str):
    """``prior``, of type ``kind``, with every field it leaves unset (None) taken from
    ``default``."""
    if not isinstance(prior, kind):
        raise TypeError(f"Priors.{name} must be a {kind.__name__}, e.g. {default!r}; "
                        f"got {prior!r}.")
    unset = {f.name: getattr(default, f.name) for f in dataclasses.fields(prior)
             if getattr(prior, f.name) is None}
    return dataclasses.replace(prior, **unset) if unset else prior


def _scalar_sigma(prior, name: str):
    """``prior``, after checking that it has a single width, not one per degree."""
    if isinstance(prior.sigma, tuple):
        raise ValueError(f"Priors.{name}: sigma must be a single width; got "
                         f"{prior.sigma}.")
    return prior


def _line_sigma(value, name: str) -> float:
    """A line-correction σ, a positive number."""
    if isinstance(value, (Normal, LogNormal)) or np.ndim(value) != 0:
        raise TypeError(f"Priors.{name} takes a σ, a positive number; got {value!r}.")
    return _positive(value, "Priors", name)
