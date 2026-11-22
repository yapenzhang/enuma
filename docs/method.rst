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
   resolving power of 10\ :sup:`6`, optionally with the strong lines of the line
   list corrected one by one.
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

Each layer is taken at one pressure and temperature (``layer_centre``). By default
that is its column-weighted mean pressure, the mean of its two boundary pressures,
where the reference atmosphere has it. A layer's column is ``ΔP / (m g)`` and the far
wing of a pressure-broadened line grows as ``P``, so at that pressure the layer holds
every line's far wings as the continuous atmosphere does. Half-way up the layer
(``layer_centre="mid_altitude"``), at about the geometric mean of its boundary
pressures, it falls short by ``(1 + r) / (2 √r) − 1`` for a pressure ratio ``r`` across
it.

The layers are the steps of a sum, and its error falls as ``1/n_layers²``. Against
2000 layers, for the saturated lines of the K band at R = 45,000 (the 90th
percentile of the largest transmission error):

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Layers
     - Half-way up
     - Mean pressure
   * - 25
     - 0.46 %
     - 0.26 %
   * - 49 (default)
     - 0.12 %
     - 0.07 %

On the CRIRES+ example, 49 layers fit within 0.05 % of 300 layers (0.007 times the
noise, RMS), and PWV within 0.05 % from 20 layers on. The fit takes 5–10 s with 10 to
300 layers: the opacity grids are contracted over their nodes, not the layers. Choose
``n_layers`` by such a convergence test, not by χ²: other model errors dominate χ², and
it does not fall steadily with the number of layers.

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

**Line-list corrections (optional).** The fit can correct the strength, width and
position of the strong lines one by one; see `Line-list corrections`_.


.. _method-lines:

Line-list corrections
*********************

The opacity grids hold every line as the line list gives it. A line whose strength,
collisional width or pressure shift is off by a few per cent leaves the same residual
in every spectrum. With ``fit_line_strengths``, ``fit_line_widths`` and
``fit_line_shifts`` (each off by default) the fit corrects the strong lines one by one.

Corrections
-----------

Each corrected line gets up to three parameters, each with a Normal prior about 0 (the
line as listed):

.. code-block:: text

    a = ln(S / S_list)     strength S
    g = ln(γ / γ_list)     collisional half-width γ
    s                      shift of the line centre (km/s, positive to the red)

A prior σ of 0.1 on ``a`` lets the strength move by about 10 % before the data must
pay for it. The ATM line list behind the grids carries no uncertainties, so the prior
σ are set per species. ``line_prior_scale`` multiplies them all:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Species
     - ``a``
     - ``g``
     - ``s`` (km/s)
   * - H2O, CH4
     - 0.10
     - 0.10
     - 0.1
   * - N2O, O3
     - 0.05
     - 0.05
     - 0.1
   * - CO2, CO, O2
     - 0.03
     - 0.05
     - 0.1

A grid is a sum over all of its species' lines, so one line cannot be changed inside
it. The fit adds the change beside the grids instead:

.. code-block:: text

    τ = τ_grids + Δτ_S + Δτ_E

Both terms start from a line's cross-section as the grids hold it, ``σ_i(λ; n)`` at
each of their 99 (P, T) nodes. The fit computes it when it is set up, with the
conventions of the grids, from the line's parameters and its strength at the nodes
(see `Line tables`_): about 1 s for the K band.

**Strength.** Each layer's cross-section is a weighted mix of its four surrounding
nodes. Collecting those weights over the layers gives ``W[s, n]``, the column of
species ``s`` assigned to node ``n``, and ``τ_s(λ) = Σ_n W[s, n] σ_s(λ; n)``. A
line's cross-section is ``S × profile``, so a strength ``e^a S`` scales it by ``e^a``
at every node. The grids already hold it once:

.. code-block:: text

    Δτ_S(λ) = Σ_i (e^{a_i} − 1) τ_i(λ),     τ_i(λ) = Σ_n W[s, n] σ_i(λ; n)

``τ_i`` is the line's optical depth exactly as the grids hold it: ``a = ln 1.05`` adds
5 % of it. No line profile is computed during the fit, and the temperature and water
profiles act on ``τ_i`` through ``W``, as on the grids.

**Exact strong lines.** A wider line is not a scaled copy of the line: its peak drops
and its wings rise. The lines whose width and shift the fit corrects are therefore
taken out of the grids and computed in every layer, at the layer's own pressure and
temperature, with the Voigt profile (:func:`~enuma.model.voigt.hjert`):

.. code-block:: text

    Δτ_E(λ) = Σ_i [e^{a_i} Σ_l N[s, l] σ_i(λ; P_l, T_l; g_i, s_i) − τ_i(λ)]

with ``N[s, l]`` the column of the line's species in layer ``l``, the width
``γ(P, T) e^g`` and the centre moved by ``s``. A line's strength in a layer comes from
its nodes, linear in log P and with ``ln S`` linear in ``1/T``, as the Boltzmann factor
has it: within 0.12 % of the line list for the K-band lines, where the grids' T
steps, linear in S, are off by up to 5 %.

At ``a = g = s = 0`` the line is no longer the grids' version of it. A layer between
two pressure nodes mixes the line's profiles at both nodes, and for a saturated line
the mix's far wings are 1–2 % too strong: +2.2 % for CO2 and CH4 and +1.2 % for H2O,
beyond 0.3 cm⁻¹. With the line list exact, a fit of the grids' version would report
that error as corrections: +3.3 % in strength and −5.6 % in width for the strongest
CO2 lines of the K band, one prior σ, leaving under 0.05 % of the continuum. Computed
in every layer, the line carries no such error, and its corrections refer to the line
list. Only the lines whose width and shift the fit frees are computed so (see `Which
lines are fitted`_); a line whose width and shift are not measured stays in the grids,
with its strength correction if it has one.

**Far wings.** A line's core is a window of about four of its Lorentz half-widths at
1 bar on either side of the centre. Beyond the core, out to the 25 cm⁻¹ at which the
grids cut every line, the fit takes the Voigt profile's far wing in closed form,
``A/(π d²) + (3/2 B − C)/(π d⁴)`` at ``d`` from the centre, with ``A = S γ_L``,
``B = S γ_L γ_G²`` and ``C = S γ_L³``. For a line of the grids they are summed over the
nodes with ``W``; for an exact line over its layers. The far wings matter: a strength
change of a saturated line changes the optical depth across tens of cm⁻¹. Against
Voigt profiles computed with the Faddeeva function over the whole ±25 cm⁻¹, the
corrections agree to 5·10⁻⁵ of their peak (``tests/test_lines.py``).

With the switches off, nothing of this is computed and the model is unchanged. With
strength corrections alone at zero, it is unchanged too; with widths and shifts at zero,
their lines change it by the grids' error at them.

Line tables
-----------

What a fit needs to compute a line is tabulated once, offline, from the line list
behind the grids:

.. code-block:: console

    $ python -m enuma build-lines --input-dir /path/to/input_data

``--input-dir`` holds the line list in HITRAN format (``hitran_numbering_atm_*.par``),
``molparam.csv`` and the partition sums ``q<id>.txt``. The command writes
``data/lines/<species>.hdf5`` (``--line-dir``) for H2O, CO2, CH4, N2O, CO, O3 and O2
(``--species``). For each line it holds the line's parameters, its peak optical depth,
its prior σ and its strength at every node of the grid. The strength needs the whole
line list, since the grid merges weak lines into a stronger neighbour; the rest of the
line at a node follows from its parameters. The command applies the conventions of
the pyROX run that made the grids, fixed in :mod:`enuma.model.linelist`:

* each isotopologue on its own (those numbered 0 to 9), with the listed strengths,
  scaled from 296 K with the partition sums;
* Lorentz half-width ``(296/T)^n_air (P/atm) [γ_air (1 − x) + γ_self x] + A/4πc``,
  with ``x`` the species' mixing ratio in the reference atmosphere ``day.atm``;
  Doppler width ``√(2kT/m) ν₀/c``; centre shifted by ``δ_air P/atm``;
* weak lines within a fifth of a grid step of a stronger one merged into it;
* every line cut off 25 cm⁻¹ from its centre and its strength raised by the Lorentzian
  wing lost beyond.

``--check MIN,MAX`` first recomputes the grids from the line list over that window (nm)
and stops if they disagree. They agree exactly, up to the grids' rounding of
``log10 σ`` to 0.001. The cross-sections the fit computes from the tables agree with
the grids' to 1.2·10⁻⁴ of their peak, the accuracy of its Voigt profile.

A line is tabulated when its peak optical depth reaches ``--tau-min`` (0.05), taken
through the reference atmosphere above 2 km at the zenith, at a resolving power of
10\ :sup:`5`. Over 300–5200 nm the seven tables hold about 23,000 lines, take 25 MB
and are built in about 25 s, so a lower ``--tau-min`` costs little. A fit reads only
the lines in its wavelength range. The tables belong to their opacity grids: rebuild
them when the grids change.

Which lines are fitted
----------------------

Lines with a peak optical depth of at least ``line_strength_tau_min`` (0.05) get a
strength, those of at least ``line_width_tau_min`` (1) a width and a shift. Of those,
the fit frees only the corrections the spectrum measures, by the rule of the profile
modes. For correction ``i`` with weighting function ``k_i`` (its column of ``K``) and
prior σ ``σ_a,i``:

.. code-block:: text

    λ_i = σ_a,i · √(k_iᵀ S_ε⁻¹ k_i)

This is the change of the spectrum when the correction moves by its prior σ, in units
of the noise, summed in quadrature over the pixels. A correction is fitted when
``λ_i ≥ line_min_singular_value`` (1 by default); its posterior σ is then at most
``1/√2`` of its prior σ. For a width, ``λ`` counts only what the line's own strength
cannot mimic: both deepen the wings of a saturated line. ``K`` is taken at the starting
point of the fit, so the choice depends on the data only through the noise and the
mask. The rest of the lines stay as listed, in the grids: a line computed in every layer
for the choice whose width and shift are not freed goes back to the grids, with its
strength correction if that is freed. ``line_max_parameters`` (3000) caps the
corrections, the best measured kept first, a width and a shift counting together.
``line_min_singular_value=None`` frees every line in range.

Fitting them
------------

The corrections are fitted jointly with every other free parameter, one value per line
shared by the exposures of a night. A correction changes the spectrum only around its
line: its core and far wings, widened by the LSF and by the bounds of the wavelength
solution. The fit computes their columns of ``K`` a group of lines at a time, with one
JVP along the sum of the corrections whose lines share no pixel, and keeps them sparse.
These columns are linear in the line corrections alone, so no tangent passes through
the opacity grids. On the CRIRES+ example the 1831 corrections take 29 JVPs.

The CRIRES+ K-band example (:example:`quick_start.py`), without and with corrections:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * -
     - Off
     - Strengths
     - All three
   * - Corrections fitted
     - –
     - 695 of 1501
     - 695 + 2 × 65 of 165
   * - Reduced χ²
     - 1.66
     - 1.22
     - 1.13
   * - Residual RMS
     - 0.0021
     - 0.0018
     - 0.0018
   * - Iterations
     - 18
     - 13
     - 12
   * - Time per iteration
     - 0.13 s
     - 0.35 s
     - 0.48 s

Computed in every layer, the saturated CO2 and H2O lines need stronger wings than
their listed widths give; the grids' interpolation error supplies part of that to
their version of the lines. The fitted widths carry it: the CO2 lines come out 2.8 %
wider and 3.3 % weaker on average, the H2O lines 5.6 % wider and 4.4 % stronger.
Fitted on the grids' version, part of these corrections would be the grids' error
instead.

The fit's corrections and their posterior σ, with every other free parameter retrieved
jointly, are in ``FitResult.line_info``; :func:`~enuma.inference.lines.line_table`
lists them line by line, and :func:`~enuma.inference.fit.fit_spectrum` writes that list
to ``best_fit_lines.csv``.

What one spectrum can tell apart is limited:

* the wings of a saturated line, whose core is masked, measure strength × width; the
  two separate only through the shape of the line and changes of airmass or water;
* a width trades against the H2O profile, the LSF and the continuum; a shift against
  the wavelength solution, through its mean over each order;
* the corrections also absorb errors of the model that are not the line list's, from
  the temperature and water profiles to the LSF. They correct the model for this
  spectrum and are not a calibrated line list.

Line corrections do not yet combine with ``wind_enabled`` or ``fit_windows``.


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
``FitResult.profile_info``, those of the line corrections in ``FitResult.line_info``.

The fit starts from the reference atmosphere and the instrument initial guesses,
with the continuum at its linear least-squares fit to the data given that starting
transmission, and takes the Levenberg–Marquardt steps of optimal estimation (Rodgers
2000, eq. 5.36)::

    (Kᵢᵀ S_ε⁻¹ Kᵢ + (1 + γᵢ) S_a⁻¹) δᵢ = −∇L(xᵢ),     xᵢ₊₁ = xᵢ + δᵢ

``K`` is recomputed after every step along the fit's own coordinates: the profile
mode amplitudes, the columns, the LSF, the wavelength solution, the continuum, the
stellar RV and vsini, and the line corrections. For a night it has one block per exposure, coupled only through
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
predicted to gain less than that fails to lower the loss at all, at its rounding noise
floor. ``max_iterations`` caps the iterations. The CRIRES+ K-band example converges
in 12–13 iterations, a 10-exposure CRIRES+ night in about 25.

A first-order optimiser does not suit this problem. Adam moves every parameter by
about a fixed step: steps large enough to cross the prior widths quickly oscillate
about the optimum in the best-measured parameters, the continuum weights and the CO2
and CH4 columns, whose posterior σ are 250–400 times below their prior σ; steps small
enough to settle there take hundreds of iterations. On the CRIRES+ example Adam
stopped after 320 steps with χ² still 530 above the minimum's.

The forward model computes in double precision (float64), except the opacity grids and
their contraction into the optical depth, which stay in single precision (float32).
Reading the grids (0.6 GB for eight species over the K band) is most of the forward
model's time, and float32 halves the bytes read; its rounding costs at most 1.5e-7 of
the continuum. In float32 throughout, the flux-conserving resample's rounding reached
3e-5 of the continuum in the deep H2O orders, and the loss of a night was noisy on the
scale of ``convergence_tol``. The CRIRES+ example fit takes about 9% longer than in
float32 throughout, a quarter more per iteration.

