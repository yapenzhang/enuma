.. _method:

How *enuma* works
#################

This page summarises the physical model and the fitting procedure. The
:ref:`api` documents the individual functions.

The forward model maps a set of parameters to the observed spectrum in the following
steps:

1. **Atmosphere**: a layered model atmosphere with free temperature and H2O
   profiles and free column scalings of the other species.
2. **Radiative transfer**: line-by-line transmission through the layers at a spectral
   resolving power of 10\ :sup:`6`.
3. **Instrument**: convolution with the line-spread function, wavelength-solution
   correction, resampling onto the observed wavelength grid, and multiplication by 
   a per-order spline continuum.
4. **Stellar**: optional multiplication by a stellar template spectrum.

The forward model is fully differentiable. It is written in JAX and runs on CPU or GPU.


Atmosphere
**********

Reference atmosphere
--------------------

The atmosphere is divided into ``n_layers - 1`` layers between the observatory
altitude and ``z_top_km`` (80 km by default). The spacing of the layers is set 
by the power law index ``z_sampling_exponent`` (2 by default), which places more layers 
near the ground, where most of the absorbing mass sits. Each layer is taken at its
column-weighted mean pressure, the mean of its boundary pressures, so that the far
wings of the pressure-broadened lines (∝ P) add up as in the continuous atmosphere.

Each layer initialises from a *reference* temperature, pressure and volume mixing
ratio (VMR) per species. Two sources are available for the reference atmosphere:
`MIPAS <https://eodg.atm.ox.ac.uk/RFM/atm/>`_ climatology (not specific to the 
night or observatory site), and GDAS meterological data (specific to the night 
and site, recommended). 

The NOAA GDAS analysis data closest to the observation is fetched automatically 
given the observation MJD and the observatory, and cached (see :ref:`data`).
Above the top GDAS level, the T, P, H2O and O3 switch back to MIPAS.
Dry species (CO2, CH4, N2O, CO, O2, …) always use MIPAS 2001 profiles, with CO2, 
CH4 and N2O rescaled to the NOAA global mean at the observation date to account 
for the climate change. With the GDAS source, the line-of-sight wind speed can 
be optionally included in the model with per-layer Doppler shifts.

If the observation provides the integrated water vapour (IWV) or relative humidity 
measured at the site, the reference H2O profile is rescaled to match it.



Free atmospheric profiles
-------------------------

The fit perturbs the reference temperature by a relative deviation, ``T = T_ref · (1 + ΔT/T)``.
The reference H2O VMR is perturbed in dex per layer, ``VMR = VMR_ref · 10^δ``. 
Both deviations are smooth functions of altitude with Gaussian-process
(GP) priors over every layer (the a priori covariance ``S_a``). The GP kernel 
hyperparameters (length scales and amplitudes) are fixed at:
``temp_gp_length_scale_km`` = 2 km, ``h2o_gp_length_scale_km`` = 1 km, 
``temp_gp_sigma_k`` = 1.5 K, and ``h2o_gp_sigma_dex`` = 0.2 dex.

Not every atmospheric layer can be probed by the spectrum. The fit therefore 
retrieves only the well-measured modes of the profiles. We can obtain the 
profile modes (eigenvectors) and their singular values by decomposing the 
Jacobian of the forward model. Then the fit only retrieves the modes with 
singular values above the threshold ``profile_min_singular_value`` (=1 by 
default: the spectrum measures them at least as well as the prior knows them)
and leaves the rest modes at the reference.

For other species than H2O, the model fixes the shape of the VMR to their 
reference profiles. Each dry species in ``fit_species`` gets a single scalar 
offset that scales its whole profile. 

.. Rodgers (2000, *Inverse Methods for Atmospheric Sounding*)


Radiative transfer
******************


Line-by-line transmission
-------------------------

For each species, the absorption cross-section of each layer is interpolated
bilinearly in (log pressure, temperature) from precomputed opacity grids.
The opacity tables of a dozen major species have been precomputed using 
`pyROX <https://github.com/samderegt/pyROX>`_ at a resolution of R = 10\ :sup:`6` 
from a custom line list curated by Geoffrey Toon, and is available for 
download (see :ref:`data`). 

The optical depth ``τ`` sums cross-section × VMR × air column over all layers 
and species, and then the transmission is ``T = exp(-τ * airmass)``.

The forward model computes in double precision (float64), except the opacity grids and
their contraction into the optical depth, which stay in single precision (float32).
Reading the grids is most of the forward
model's time, and float32 halves the bytes read; its rounding costs at most 2e-7 of
the continuum. In float32 throughout, the flux-conserving resample's rounding reached
3e-5 of the continuum in the deep H2O orders, and the loss of a night was noisy. 


.. _method-lines:

Line-list corrections
---------------------

The adopted custom line list already outperforms the HITRAN 2024 database in our test, 
but it is not perfect. The fit can optionally perturb the strength, width and
position of the strong lines with ``fit_line_strengths``, ``fit_line_widths`` and
``fit_line_shifts`` (off by default). The interpolation error of the opacity grid 
can be absorbed in line's corrections.

As the line strength correction on the optical depth is linear (``Δτ = (S'/S - 1) τ_i``), 
the fit only need to compute the cross-section of strong lines at the (P, T) grid
once at set up and scale it by the correction factors. 
For line shape corrections, the model has to compute the line's Voigt profile in 
every layer.

Regrading the cross-section calculation, a line is described by two regions: 
the line core and the far wing.
A line's core is a window of about four of its Lorentz half-widths at
1 bar around the centre. Beyond the core, out to the 25 cm⁻¹, 
the model approximates the Voigt profile's far wing with polynomial expansions.
.. ``A/(π d²) + (3/2 B − C)/(π d⁴)`` at ``d`` from the centre, with ``A = S γ_L``,
.. ``B = S γ_L γ_G²`` and ``C = S γ_L³``.

Lines with a peak optical depth of at least ``line_strength_tau_min`` (0.05 by default) get a
strength, those of at least ``line_width_tau_min`` a width and a shift. Of those,
the fit frees only the corrections of lines that the spectrum measures (i.e., 
with singular values above ``line_min_singular_value``). 

The prior on the corrections are set about 10% for H2O, CO2, and CH4, and 5% for 
N2O, O3, CO and O2. 
The config parameter ``line_prior_scale`` scales these prior together.


The fit's corrections and their posterior σ, with every other free parameter retrieved
jointly, are in ``FitResult.line_info``; :func:`~enuma.inference.lines.line_table`
lists them line by line.

Line corrections do not yet combine with ``wind_enabled`` or ``fit_windows``.

.. What one spectrum can tell apart is limited:
.. * the wings of a saturated line, whose core is masked, measure strength × width; the
..   two separate only through the shape of the line and changes of airmass or water;
.. * a width trades against the H2O profile, the LSF and the continuum; a shift against
..   the wavelength solution, through its mean over each order;
.. * the corrections also absorb errors of the model that are not the line list's, from
..   the temperature and water profiles to the LSF. They correct the model for this
..   spectrum and are not a calibrated line list.


.. Line tables
.. -----------

.. What a fit needs to compute a line is tabulated once, offline, from the line list
.. behind the grids:

.. .. code-block:: python

..     from enuma.model.lines import build_line_table

..     for species in ("h2o", "co2", "ch4", "n2o", "co", "o3", "o2"):
..         build_line_table(species, "/path/to/input_data")

.. The input directory holds the line list in HITRAN format
.. (``hitran_numbering_atm_*.par``), ``molparam.csv`` and the partition sums
.. ``q<id>.txt``. :func:`~enuma.model.lines.build_line_table` writes
.. ``data/lines/<species>.hdf5`` (``line_dir``) for H2O, CO2, CH4, N2O, CO, O3 and O2.
.. For each line it holds the line's parameters, its peak optical depth,
.. its prior σ and its strength at every node of the grid. The strength needs the whole
.. line list, since the grid merges weak lines into a stronger neighbour; the rest of the
.. line at a node follows from its parameters. It applies the conventions of
.. the pyROX run that made the grids, fixed in :mod:`enuma.model.lines`:

.. * each isotopologue on its own (those numbered 0 to 9), with the listed strengths,
..   scaled from 296 K with the partition sums;
.. * Lorentz half-width ``(296/T)^n_air (P/atm) [γ_air (1 − x) + γ_self x] + A/4πc``,
..   with ``x`` the species' mixing ratio in the reference atmosphere ``day.atm``;
..   Doppler width ``√(2kT/m) ν₀/c``; centre shifted by ``δ_air P/atm``;
.. * weak lines within a fifth of a grid step of a stronger one merged into it;
.. * every line cut off 25 cm⁻¹ from its centre and its strength raised by the Lorentzian
..   wing lost beyond.

.. ``--check MIN,MAX`` first recomputes the grids from the line list over that window (nm)
.. and stops if they disagree. They agree exactly, up to the grids' rounding of
.. ``log10 σ`` to 0.001. The cross-sections the fit computes from the tables agree with
.. the grids' to 1.2·10⁻⁴ of their peak, the accuracy of its Voigt profile.

.. A line is tabulated when its peak optical depth reaches ``--tau-min`` (0.05), taken
.. through the reference atmosphere above 2 km at the zenith, at a resolving power of
.. 10\ :sup:`5`. Over 300–5200 nm the seven tables hold about 23,000 lines, take 25 MB
.. and are built in about 25 s, so a lower ``--tau-min`` costs little. A fit reads only
.. the lines in its wavelength range. The tables belong to their opacity grids: rebuild
.. them when the grids change.




Instrument
**********

Line-spread function
--------------------

The high-resolution spectrum of each order is convolved with the instrument
line-spread function (LSF). Its width follows from a resolving power that may vary
across the order, ``R(x) = 10^5 · exp(L(x))``, with ``L(x)`` a Legendre series in 
``x`` from −1 to 1 across the order and
``n_resolution_coeffs`` coefficients (1 gives a constant R; 2 lets R vary 
linearly across the order). 
Three LSF shapes are available through ``lsf_profile``:

``"gaussian"`` (default)
    A Gaussian with FWHM = λ / R. The prior on the LSF parameters is a bounded Normal 
    distribution with width ``σ`` about its mean (configured as ``resolution``).
    The mean R of an order stays within ``exp(±0.2) ≈ 0.82–1.22`` of ``resolution``, 
    so set ``resolution`` close to the instrument's resolving power.

``"voigt"``
    A Voigt profile with FWHM = λ / R whose Lorentzian wings have a half-width
    of γ times its Gaussian core σ; the core narrows as γ grows, so γ changes
    the shape of the profile but not its width. The ratio γ is fitted together
    with R starting from ``lsf_voigt_gamma_ratio``. 

``"custom"``
    An empirical LSF measured for the instrument by passing the text file 
    to ``lsf_kernel_file``. The file must have two columns: the first is the 
    velocity in km/s from the line centre, and the second is the normalised 
    amplitude of the kernel.


Wavelength solution and resampling
----------------------------------

The fit can optionally correct the wavelength solution of each order with a 
polynomial shift in pixels, a Legendre series ``L(x)`` with ``n_wave_coeffs`` 
coefficients (3 by default, up to quadratic).
The convolved model is then resampled to the wavelengths of the observed spectrum.


Continuum
---------

Each order (and each exposure in a time series) is multiplied by a smooth
continuum: a cubic B-spline across the order with ``continuum_n_nodes`` weights
(20 by default). This absorbs the residual blaze, continuum absorption, throughput 
variations and normalisation errors.


Stellar spectrum
****************

With ``stellar_enabled=True``, the telluric transmission is multiplied by 
a normalised PHOENIX-NewEra spectrum on the same high-resolution
grid before instrument convolution. 
The PHOENIX-NewEra spectra are fetched automatically from the 
`NewEra archive <https://www.fdr.uni-hamburg.de/record/16738/>`_ and cached.
The template is rotationally broadened and shifted by the systemic plus barycentric velocity. 

The physical stellar models are the dominant source of uncertainty in spectral fitting, 
especially for late-type stars in the near-infrared. Given time-series observations, 
the fit can optionally learn the stellar spectrum from the data with ``stellar_model="gp"``, 
see :ref:`stellar-learned`.



.. _method-inference:

Inference
*********

The model is written in NumPyro. The fit minimises the negative log posterior density, 
``L = −ln p(y, x)`` to obtain the maximum a posteriori (MAP) estimate. 
*enuma* does not return posterior samples; the linearised uncertainties of
the temperature and H2O profiles and of the dry-species columns are in
``FitResult.profile_info``, those of the line corrections in ``FitResult.line_info``.

The fit starts from the reference atmosphere and the instrument initial guesses,
with the continuum at its linear least-squares fit to the data given that starting
transmission, and takes the Levenberg-Marquardt steps of optimal estimation (Rodgers
2000, eq. 5.36):

.. code-block:: text

    (Kᵢᵀ S_ε⁻¹ Kᵢ + (1 + γᵢ) S_a⁻¹) δᵢ = −∇L(xᵢ),     xᵢ₊₁ = xᵢ + δᵢ

The Jacobian ``K`` is recomputed after every step along the fit's parameters: 
the profile mode amplitudes, the VMRs, the LSF, the wavelength solution, 
the continuum, the stellar RV and vsini, and the line corrections. 
``∇L`` comes from autodiff.
The damping ``γ`` starts at 10, which holds the first steps to a fraction of each
parameter's prior width. A step is kept only if it lowers the loss, so the loss
falls at every iteration, and ``γ`` follows Nielsen's rule: it shrinks when the
quadratic model predicted the decrease well and grows after a rejected step.

The fit stops once a full Gauss–Newton step would lower the loss by less than
``convergence_tol`` (default 1, χ² by 2), i.e. when the Newton decrement
``½ ∇Lᵀ H⁻¹ ∇L``, with ``H = Kᵀ S_ε⁻¹ K + S_a⁻¹``, falls below it; or when a step
predicted to gain less than that fails to lower the loss at all, at its rounding noise
floor. ``max_iterations`` caps the iterations. Typically, the fit converges
in tens of iterations.

