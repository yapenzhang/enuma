.. _method:

How *enuma* works
#################

This page summarises the physical model and the fitting procedure. The
:ref:`api` documents the individual functions.

The forward model maps a set of parameters to the observed spectrum in four
steps:

1. **Atmosphere**: a layered model atmosphere with free temperature and H2O
   profiles and free column scalings of the other species.
2. **Radiative transfer**: line-by-line transmission through the layers at a
   resolving power of 10\ :sup:`6`.
3. **Instrument**: convolution with the line-spread function, wavelength-solution
   correction, and resampling onto the detector pixels.
4. **Continuum**: multiplication by a per-order spline continuum, and optional 
    multiplication by a stellar template spectrum.

Every step is written in JAX, so the whole model is differentiable and runs on
CPU or GPU.


Atmosphere
**********

Layer grid
----------

The atmosphere is divided into ``n_layers − 1`` layers between the observatory
altitude and ``z_top_km`` (80 km by default). Layer boundaries follow a power law,
``z = z_site + s^k (z_top − z_site)`` with ``s`` uniform in [0, 1] and
``k = z_sampling_exponent`` (default 2), which places more layers near the
ground, where most of the absorbing mass sits.

Reference atmosphere
--------------------

Each layer starts from a *reference* temperature, pressure and volume mixing
ratio (VMR) per species (see :ref:`reference-atmosphere`):

* temperature, pressure and H2O come from the MIPAS climatology or the GDAS
  analysis for the night and site; above the top GDAS level the profile
  switches to MIPAS, with the MIPAS pressure rescaled to match at that level;
* the dry species always start from MIPAS, with CO2, CH4 and N2O rescaled to
  the NOAA global mean at the observation date;
* the H2O profile is optionally rescaled to a measured precipitable water vapour.

The pressure of each layer is held at its reference value; the fit does not
re-integrate hydrostatic equilibrium. The air column of each layer follows from
its pressure difference, accounting for the water-vapour content (moist air).

Free atmospheric parameters
---------------------------

**Temperature profile.** The fit perturbs the reference temperature by a
relative deviation, ``T = T_ref · (1 + ΔT/T)``.

**H2O profile.** The H2O VMR is perturbed in log space,
``VMR = VMR_ref · 10^Δ``, with Δ in dex per layer.

**Prior.** Both deviations are smooth functions of altitude with Gaussian-process
(GP) priors over every layer (the a priori covariance ``S_a`` below), which say how
far the true atmosphere may plausibly be from the reference. The kernel
(``temp_gp_kernel`` / ``h2o_gp_kernel``: Matérn-5/2 by default, or Matérn-3/2, RBF,
rational quadratic) and the length scales
(``temp_gp_length_scale_km`` = 2 km, ``h2o_gp_length_scale_km`` = 1 km) set the
shape. The amplitudes are about the errors of a GDAS analysis:
``temp_gp_sigma_k`` = 1.5 K at every height, and ``h2o_gp_sigma_dex`` = 0.2 dex,
a factor of 1.6.

**Profile modes.** A spectrum measures only a few combinations of the layers. In
the notation of Rodgers (2000, *Inverse Methods for Atmospheric Sounding*),
linearised about the starting point:

.. code-block:: text

    x    the per-layer deviations, with a priori covariance S_a (the GP prior)
    y    the spectrum, with noise covariance S_ε (diagonal)
    K    the weighting functions ∂F/∂x (the Jacobian of the forward model F)
    K̃    the pre-whitened weighting functions, S_ε^-½ K S_a^½ = U Λ Vᵀ

The columns ``v_i`` of ``V`` give the profile *modes*, ``S_a^½ v_i``. The spectrum
measures mode ``i`` ``λ_i²`` times as precisely as the prior knows it: its posterior
variance is ``1 / (1 + λ_i²)`` of its prior variance, and it carries
``λ_i² / (1 + λ_i²)`` degrees of freedom for signal (DOFS).

Each profile is retrieved jointly with every other free parameter: the other
profile, the dry-species columns, the LSF, the wavelength solution, the continuum
and, when fitted, the stellar RV and vsini. Their uncertainty acts on the profile as
extra noise, correlated across pixels: with ``K_b`` their weighting functions and
``S_b`` their prior covariance, ``S_ε`` becomes ``S_y = S_ε + K_b S_b K_bᵀ`` and
``K̃ = S_y^-½ K S_a^½``. This is exactly the profile's block of the retrieval
covariance ``Ŝ`` of all the free parameters together.

The fit keeps the modes with ``λ_i ≥ profile_min_singular_value`` (1 by default: the
spectrum measures them at least as well as the prior knows them) and leaves the
rest at the reference. It optimises their amplitudes (``t_latent``,
``h2o_latent``), which the basis ``S_a^½ V_k`` maps to the deviations. In the
CRIRES+ K-band example (S/N ≈ 600) each profile gets three modes, with about 3 DOFS
each. The H2O modes fade out between 12 and 16 km, above almost all of the water
column. The T modes reach about 20 km through the CO2, CH4, N2O and CO lines. The
fit log lists the modes with their singular values. The result carries the
posterior σ of every layer, ``√diag Ŝ`` with ``Ŝ = (Kᵀ S_y⁻¹ K + S_a⁻¹)⁻¹``
re-evaluated at the best fit (``FitResult.profile_info``).

This has two effects:

* A layer the spectrum does not see cannot drift: with every layer free, the
  upper-tropospheric H2O moved from fit to fit as the noise and the model errors
  pushed it.
* The fit works on a few well-conditioned directions: in these coordinates the
  profile block of the Hessian is diagonal at the starting point, while in
  per-layer coordinates its condition number reached 10\ :sup:`8`.

``profile_min_singular_value=None`` fits every mode, the full GP.

The GP amplitudes and length scales are not fitted. The evidence of a single spectrum,
:func:`~enuma.inference.profile_modes.profile_evidence`, favours wider priors that
let T and H2O absorb small errors of the line shapes: 10 K and more for T in the
CRIRES+ example. That is far beyond the uncertainty of the reference, so it is a
diagnostic of the model rather than an estimate of the atmosphere.

**Other species.** Each dry species in ``fit_species`` gets a single scalar
offset δ (in dex) that scales its whole profile, ``VMR = VMR_ref · 10^δ``. The
profile shape stays that of the reference. Its posterior σ is its element of the
same ``Ŝ``, with every other free parameter retrieved jointly
(``FitResult.profile_info.dry_sigma_dex``).


Radiative transfer
******************

For each species, the absorption cross-section of each layer is interpolated
bilinearly in (log pressure, temperature) from precomputed opacity grids
(see :ref:`data`), which are sampled uniformly in velocity at R ≈ 10\ :sup:`6`. The
optical depth sums cross-section × VMR × air column over all layers and species,
and the transmission is

.. math::

   \mathcal{T}(\lambda) = \exp\left[-\,\tau(\lambda)\cdot X\right],

with ``X`` the airmass.

**Winds (optional).** With ``wind_enabled=True`` and GDAS profiles, each layer's
absorption is Doppler-shifted by the line-of-sight component of the GDAS wind
before the layers are summed, to first order in velocity.


Instrument
**********

Line-spread function
--------------------

The high-resolution spectrum of each order is convolved with the instrument
line-spread function (LSF). Its width follows from a resolving power that may vary
across the order, ``R(x) = 10^5 · exp(leg(x))``, with ``leg(x)`` a Legendre series
(see `Instrument polynomials`_) in ``x`` from −1 to 1 across the order and
``n_resolution_coeffs`` coefficients (1 gives a constant R; the
default, 2, lets R vary linearly across the order). 
Three LSF shapes are available through ``lsf_profile``:

``"gaussian"`` (default)
    A Gaussian with FWHM = λ / R.

``"voigt"``
    A Voigt profile with FWHM = λ / R whose Lorentzian wings have a half-width
    of γ times its Gaussian core σ; the core narrows as γ grows, so γ changes
    the shape of the profile but not its width. The ratio γ is fitted together
    with R (``lsf_gamma_ratio``; one value for all orders), starting from
    ``lsf_voigt_gamma_ratio``, and stays fixed there when
    ``fit_resolution=False``. Use it when the instrument profile has extended
    wings.

``"custom"``
    An **empirical LSF** measured for the instrument by passing the text file to ``lsf_kernel_file``:

    .. code-block:: text

        # velocity_kms  amplitude
        -6.0  0.0002
        -5.5  0.0010
        ...
         0.0  1.0000
        ...
         6.0  0.0002

    The kernel is resampled onto the model grid, normalised, and applied
    unchanged to every order. The resolution is then not fitted
    (``fit_resolution`` has no effect). The CLI flag is ``--lsf-kernel``.

Wavelength solution and resampling
----------------------------------

The fit can optionally correct the wavelength solution of each order with a shift in
pixels, a Legendre series ``leg(x)`` with ``n_wave_coeffs`` coefficients (3 by default,
up to quadratic).
The convolved model is then resampled to the wavelengths of the observed spectrum.

Instrument polynomials
----------------------

The log resolution and the wavelength shift are Legendre series in ``x``:

.. code-block:: text

    leg(x) = Σ_k c_k P_k(x),    P_0 = 1,  P_1 = x,  P_2 = (3x² − 1) / 2,  …

The Legendre polynomials are orthogonal on [−1, 1], so ``c_0`` is the shift (or
ln R) averaged over ``x``, and the higher terms change its shape about that mean. Up
to degree 1 the series is the plain polynomial ``c_0 + c_1 x``. The coefficients are
stored highest degree first, as for ``numpy.polyval``, and
:func:`~enuma.model.forward.legendre_polyval` evaluates them.

Each coefficient has a Normal prior of width ``σ`` about its mean ``μ`` (0, or
``ln(resolution)`` for the constant ln R term), and the model uses the fitted value
``u`` bounded at that width:

.. code-block:: text

    c = μ + σ · tanh((u − μ) / σ)

* Well inside the bound, ``c ≈ u``: the optimiser moves the coefficients in their
  physical units.
* ``c`` never moves further than ``σ`` from ``μ``. Orders with few telluric lines
  take their instrument largely from the stellar lines, where an imperfect stellar
  template could otherwise drive R or the shift to unphysical values.

The widths are given per degree, from the constant term up; the last value repeats
for higher degrees:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Coefficients
     - Widths = bounds (default)
     - Field
   * - wavelength shift (pixels)
     - 2, 0.5, 0.5
     - ``wave_prior_pix``
   * - ln R
     - 0.2, 0.08
     - ``resolution_prior``

Since ``|P_k(x)| ≤ 1`` on [−1, 1], the shift never exceeds the sum of its bounds
(3 pixels with the defaults). The mean R of an order stays within
``exp(±0.2) ≈ 0.82–1.22`` of ``resolution``, so set ``resolution`` close to the
instrument's resolving power.

Continuum
---------

Each order (and, in a time series, each exposure) is multiplied by a smooth
continuum: a cubic B-spline across the order with ``continuum_n_nodes`` weights
(20 by default). This absorbs the residual blaze, continuum absorption, throughput variations and
normalisation errors.


**Stellar template (optional).** With ``stellar_enabled=True``, the transmission
is multiplied by a normalised PHOENIX-NewEra spectrum on the same high-resolution
grid before instrument convolution. The template is rotationally broadened (vsini, linear limb darkening
``stellar_epsilon``) and shifted by the systemic plus barycentric velocity. See
:ref:`stellar`. With ``stellar_model="gp"`` the stellar spectrum is instead learned
from the data; see :ref:`stellar-learned`.



.. _method-inference:

Inference
*********

The model is written in `NumPyro <https://num.pyro.ai>`_. The fit minimises the
negative log posterior density, ``L = −ln p(y, x)`` up to a constant, as NumPyro
evaluates it from the model: the result is the **maximum a posteriori (MAP)**
estimate. A parameter with a bounded prior, vsini ≥ 0, is fitted in the unconstrained
coordinate of that bound, ln vsini. *enuma* does not return posterior samples; the linearised uncertainties of
the T and H2O profiles and of the dry-species columns are in
``FitResult.profile_info``.

The fit starts from the reference atmosphere and the instrument initial guesses,
with the continuum at its linear least-squares fit to the data given that starting
transmission, and takes the Levenberg–Marquardt steps of optimal estimation (Rodgers
2000, eq. 5.36)::

    (Kᵢᵀ S_ε⁻¹ Kᵢ + (1 + γᵢ) S_a⁻¹) δᵢ = −∇L(xᵢ),     xᵢ₊₁ = xᵢ + δᵢ

``K`` is recomputed after every step along the fit's own coordinates: the profile
mode amplitudes, the columns, the LSF, the wavelength solution, the continuum and the
stellar RV and vsini. For a night it has one block per exposure, coupled only through
the parameters the exposures share, and the normal equations are solved by
eliminating each exposure's own parameters. ``∇L`` comes from autodiff.

The damping ``γ`` starts at 10, which holds the first steps to a fraction of each
parameter's prior width. Undamped, the first Gauss–Newton step from the reference
atmosphere lands in a worse local minimum: on the CRIRES+ example it moves H2O by 4
prior σ and the continuum by 7. A step is kept only if it lowers the loss, so the loss
falls at every iteration, and ``γ`` follows Nielsen's rule: it shrinks when the
quadratic model predicted the decrease well and grows after a rejected step.

The fit stops once a full Gauss–Newton step would lower the loss by less than
``convergence_tol`` (default 1, χ² by 2), i.e. when the Newton decrement
``½ ∇Lᵀ H⁻¹ ∇L``, with ``H = Kᵀ S_ε⁻¹ K + S_a⁻¹``, falls below it; or when a step
predicted to gain less than that fails to lower the loss at all, at its float32 noise
floor. ``max_iterations`` caps the iterations. The CRIRES+ K-band example converges
in 12–13 iterations, a 10-exposure CRIRES+ night in about 25.

A first-order optimiser does not suit this problem. Adam moves every parameter by
about a fixed step: steps large enough to cross the prior widths quickly oscillate
about the optimum in the best-measured parameters, the continuum weights and the CO2
and CH4 columns, whose posterior σ are 250–400 times below their prior σ; steps small
enough to settle there take hundreds of iterations. On the CRIRES+ example Adam
stopped after 320 steps with χ² still 530 above the minimum's.

The forward model runs in single precision (float32) for speed and memory efficiency.

