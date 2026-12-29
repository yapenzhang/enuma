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
3. **Stellar**: optional multiplication by a stellar template spectrum.
4. **Instrument**: convolution with the line-spread function, wavelength-solution
   correction, resampling onto the observed wavelength grid, and multiplication by 
   a per-order spline continuum.

The forward model is fully differentiable. It is written in JAX and runs on CPU or GPU.


Atmosphere
**********

Reference atmosphere
--------------------

The atmosphere is divided into ``n_layers`` layers between the observatory
altitude and ``z_top_km`` (80 km by default). The spacing of the layers is set 
by the power law index ``z_sampling_exponent`` (2 by default), which places more layers 
near the ground, where most of the absorbing mass sits. Each layer is taken at its
column-weighted mean pressure, the mean of its boundary pressures, so that the far
wings of the pressure-broadened lines (∝ P) add up as in the continuous atmosphere.

Each layer initialises from a *reference* temperature, pressure and volume mixing
ratio (VMR) per species. Two sources are available for the reference atmosphere:
`MIPAS <https://eodg.atm.ox.ac.uk/RFM/atm/>`_ climatology (stored in ``data/``, 
e.g., ``equ.atm``, ``day.atm``, ``ngt.atm``; not specific to the night or 
observatory site), and GDAS meteorological data (specific to the night and site,
recommended). 

The NOAA GDAS analysis data closest to the observation (6-hourly cycle and 0.25° 
grid cell) is fetched automatically given the observation MJD and the observatory, 
and cached (see :ref:`data`).
Above the top GDAS level, the T, P, H2O and O3 switch back to MIPAS.
The other species (CO2, CH4, N2O, CO, O2, …) always use MIPAS 2001 profiles, with CO2, 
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
hyperparameters stay fixed during the fit. By default the kernels are Matérn-5/2, with
amplitudes of 1.5 K for the temperature and 0.2 dex for H2O, and length scales of 2 km
and 1 km; ``priors.temperature`` and ``priors.h2o`` set them (:ref:`priors`).

Not every atmospheric layer can be probed by the spectrum. The fit therefore 
retrieves only the well-measured modes of the profiles. We can obtain the 
profile modes (eigenvectors) and their singular values by decomposing the 
Jacobian of the forward model. Then the fit only retrieves the modes with 
singular values above the threshold ``profile_min_singular_value`` (=1 by 
default: the spectrum measures them at least as well as the prior knows them)
and leaves the other modes at the reference.

For other species than H2O, the model fixes the shape of the VMR to their 
reference profiles. Each dry species in ``fit_species`` gets a single scalar 
offset that scales its whole profile. 



Radiative transfer
******************


Line-by-line transmission
-------------------------

For each species, the absorption cross-section of each layer is interpolated from
precomputed opacity grids with cubic splines in log pressure and in temperature.
The opacity tables of a dozen major species have been precomputed using
`pyROX <https://github.com/samderegt/pyROX>`_ at a resolution of R = 10\ :sup:`6`
from a custom line list curated by Geoffrey Toon (JPL), and are available for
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
can be absorbed in the lines' corrections.

As the line strength correction on the optical depth is linear (``Δτ = (S'/S - 1) τ_i``), 
the fit only needs to compute the cross-section of strong lines at the (P, T) grid
once at set up and scale it by the correction factors. 
For line shape corrections, the model has to compute the line's Voigt profile in 
every layer.

Regarding the cross-section calculation, a line is described by two regions: 
the line core and the far wing.
A line's core is a window of at least four of its Lorentz half-widths at
1 bar around the centre. Beyond the core, out to 25 cm⁻¹, 
the model approximates the Voigt profile's far wing with polynomial expansions.

.. ``A/(π d²) + (3/2 B − C)/(π d⁴)`` at ``d`` from the centre, with ``A = S γ_L``,
.. ``B = S γ_L γ_G²`` and ``C = S γ_L³``.

Lines with a peak optical depth of at least ``line_strength_tau_min`` (0.05 by default) get a
strength, those of at least ``line_width_tau_min`` a width and a shift. Of those,
the fit frees only the corrections of lines that the spectrum measures (i.e., 
with singular values above ``line_min_singular_value``). 

The line tables carry the priors of the corrections: σ = 0.10 in ln S and ln γ (about
10%) for H2O, CO2 and CH4, 0.05 for N2O, O3, CO and O2, and 0.1 km/s for the shifts.
``priors.line_strength``, ``priors.line_width`` and ``priors.line_shift`` override
them, for every species or species by species (:ref:`priors`).


The fit's corrections are in ``FitResult.params`` and their posterior σ, with every other
free parameter retrieved jointly, in ``FitResult.line_info``;
:func:`~enuma.inference.lines.line_table` lists them line by line.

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

..     from enuma.model.linelist import build_line_table

..     for species in ("h2o", "co2", "ch4", "n2o", "co", "o3", "o2"):
..         build_line_table(species, "/path/to/input_data")

.. The input directory holds the line list in HITRAN format
.. (``hitran_numbering_atm_*.par``), ``molparam.csv`` and the partition sums
.. ``q<id>.txt``. :func:`~enuma.model.linelist.build_line_table` writes
.. ``data/lines/<species>.hdf5`` (``line_dir``) for H2O, CO2, CH4, N2O, CO, O3 and O2.
.. For each line it holds the line's parameters, its peak optical depth,
.. its prior σ and its strength at every node of the grid. The strength needs the whole
.. line list, since the grid merges weak lines into a stronger neighbour; the rest of the
.. line at a node follows from its parameters. It applies the conventions of
.. the pyROX run that made the grids, fixed in :mod:`enuma.model.lines` and
.. :mod:`enuma.model.linelist`:

.. * each isotopologue on its own (those numbered 0 to 9), with the listed strengths,
..   scaled from 296 K with the partition sums;
.. * Lorentz half-width ``(296/T)^n_air (P/atm) [γ_air (1 − x) + γ_self x] + A/4πc``,
..   with ``x`` the species' mixing ratio in the reference atmosphere ``day.atm``;
..   Doppler width ``√(2kT/m) ν₀/c``; centre shifted by ``δ_air P/atm``;
.. * weak lines within a fifth of a grid step of a stronger one merged into it;
.. * every line cut off 25 cm⁻¹ from its centre and its strength raised by the Lorentzian
..   wing lost beyond.

.. :func:`~enuma.model.linelist.check_opacity_grid` recomputes the grids from the line
.. list over given windows (nm) and compares them.
.. They agree exactly, up to the grids' rounding of
.. ``log10 σ`` to 0.001. The cross-sections the fit computes from the tables agree with
.. the grids' to 1.2·10⁻⁴ of their peak, the accuracy of its Voigt profile.

.. A line is tabulated when its peak optical depth reaches ``tau_min`` (0.05), taken
.. through the reference atmosphere above 2 km at the zenith, at a resolving power of
.. 10\ :sup:`5`. Over 300–5200 nm the seven tables hold about 23,000 lines, take 25 MB
.. and are built in about 25 s, so a lower ``tau_min`` costs little. A fit reads only
.. the lines in its wavelength range. The tables belong to their opacity grids: rebuild
.. them when the grids change.




Instrument
**********

Line-spread function
--------------------

The high-resolution spectrum of each order is convolved with the instrument
line-spread function (LSF), of FWHM λ / R. The observed wavelengths give the resolving
power of one pixel, :math:`R_\mathrm{pix} = \lambda / (d\lambda/d\mathrm{pix})`: an LSF
s pixels wide has R = R\ :sub:`pix` / s. The instrument's model lets that width change
across the spectrum, and each order adds its own departure:

.. math::

   R = R_0 \left(\frac{R_\mathrm{pix}}{\bar R_\mathrm{pix}}\right)^{\kappa}
       e^{\,b\,P_2(x)}\; e^{\,c_{0,o} + c_{1,o}\,x},

with x from −1 to 1 across the order. In logs, with :math:`D = \ln R_\mathrm{pix}`,
:math:`\ln R = \ln R_0 + \kappa\,(D - D_\mathrm{ref}) + b\,P_2(x) + c_{0,o} + c_{1,o}\,x`.

* R₀ is the instrument's R at :math:`\bar R_\mathrm{pix} = e^{D_\mathrm{ref}}`, D\ :sub:`ref`
  the mean of D over the observed pixels: about its R in the middle of the spectrum.
* κ is the share of ln R that follows the pixel's own resolving power. 
* b, the coefficient of :math:`P_2(x) = (3x^2 - 1)/2`, is a curvature every order shares
  beyond the dispersion's.
* :math:`c_{0,o} + c_{1,o}\,x` is each order's departure, a Legendre series of
  ``n_resolution_coeffs`` coefficients (2 by default, a factor and a slope).

Four LSF shapes are available through ``lsf_profile``:

``"gaussian"`` (default)
    A Gaussian with FWHM = λ / R.

``"voigt"``
    A Voigt profile with FWHM = λ / R whose Lorentzian wings have a half-width
    of γ times its Gaussian core σ; the core narrows as γ grows, so γ changes
    the shape of the profile but not its width. The ratio γ, one for all orders,
    is fitted together with R as ln γ, so it stays positive, with the LogNormal
    prior ``priors.lsf_gamma_ratio``.

``"tophat"``
    A top hat convolved with a Gaussian. It suits a slit
    spectrograph used without adaptive optics, where the star's seeing disc is
    wider than the slit. The full width of the top hat over the σ of the Gaussian,
    one ratio for all orders. The
    Gaussian narrows as the top hat widens, so the FWHM stays λ / R. The ratio is
    fitted with R as its log, with the LogNormal prior ``priors.lsf_tophat_ratio``. 

``"custom"``
    An empirical LSF measured for the instrument by passing the text file 
    to ``lsf_kernel_file``. The file must have two columns: the first is the 
    velocity in km/s from the line centre, and the second is the normalised 
    amplitude of the kernel.


Wavelength solution and resampling
----------------------------------

The fit can optionally correct the wavelength solution of each order with a 
polynomial shift in pixels, a Legendre series ``L(x)`` with ``n_wave_coeffs`` 
coefficients (3 by default, up to quadratic). Its prior ``priors.wave_shift`` gives a
width per Legendre degree, ``Normal(0.0, (2.0, 0.5, 0.5))`` pixels by default.
The convolved model is then resampled to the wavelengths of the observed spectrum.

Neither instrument polynomial is bounded: its coefficients keep their Normal priors over
the whole real line, as optimal estimation assumes (:ref:`method-inference`). A
coefficient that ends more than 3σ from its prior mean
(``enuma.priors.POLYNOMIAL_N_SIGMA``) has usually taken up a misfit the model leaves in
its order, such as that of a mismatched stellar template, so the fit warns of it and
names the order. Where the fit must know beforehand how far the wavelength solution may
move, in the Jacobian of the line corrections and in the gaps between overlapping orders
that a learned stellar template needs, it leaves room for the shift with every
coefficient within 3σ of its prior mean.


Continuum
---------

Each order (and each exposure in a time series) is multiplied by a smooth
continuum: a cubic B-spline across the order with ``continuum_n_nodes`` weights
(20 by default). This absorbs the residual blaze, continuum absorption, throughput 
variations and normalisation errors. The weights have the prior ``priors.continuum``,
``Normal(1.0, 0.1)`` by default.


.. _stellar-learned:

Stellar spectrum
****************

With ``stellar_enabled=True``, the telluric transmission is multiplied by 
a normalised PHOENIX-NewEra spectrum on the same high-resolution
grid before instrument convolution. 
The PHOENIX-NewEra spectra are fetched automatically from the 
`NewEra archive <https://www.fdr.uni-hamburg.de/record/16738/>`_ and cached.
The template is rotationally broadened and shifted by the systemic plus barycentric velocity. 

.. The rotation kernel is the Gray (2005) profile with linear limb darkening
.. (``stellar_epsilon``), integrated over the linear-interpolation hat of each model pixel
.. rather than sampled at the pixel centres: the model then changes smoothly with vsini,
.. at the cost of an extra broadening of variance :math:`\Delta v^2/6` for model pixels
.. :math:`\Delta v` wide, :math:`(0.12\ \mathrm{km\,s^{-1}})^2` for the 0.3 km/s pixels.
..
.. The shift moves the template by a whole number of model pixels plus a fraction
.. :math:`f` of one. The fraction multiplies the template's Fourier transform by a phase
.. ramp, in the FFT that applies the rotation kernel, which moves the smooth spectrum
.. through the samples without blurring it. Linear interpolation between neighbouring
.. pixels, used before, blurred it by a variance :math:`f(1-f)\,\Delta v^2`, up to
.. :math:`(0.15\ \mathrm{km\,s^{-1}})^2`, and the fitted vsini absorbed the blur. It
.. also made the model's slope in the RV jump at every whole pixel. When the template
.. did not match the star, the jumps pulled the fitted RV away from whole pixels. Both
.. errors depended on :math:`f`, and so on the RV itself.

The physical stellar models are the dominant source of uncertainty in spectral fitting, 
especially for late-type stars in the near-infrared. 
The fit counts this error as noise: it adds to the noise σ of every pixel, in
quadrature, ``stellar_template_error`` (1 by default) times the change
:math:`|\mathbf{F} - \mathbf{F}_0|` the template makes to the model there,
:math:`\mathbf{F}_0` being the model without the star, both taken at the start of the
fit. 
``stellar_template_error=0`` weighs the template as exact. Given time-series observations, 
the fit can optionally learn the stellar spectrum from the data with ``stellar_model="gp"``,
under development.

.. see :ref:`stellar-learned`.



.. _method-inference:

Inference
*********

The fit uses optimal estimation following Rodgers (2000, *Inverse Methods for Atmospheric Sounding*).
It minimises twice the negative log posterior density, :math:`\mathcal{L} = -2 \ln
P(\mathbf{x} \mid \mathbf{y})` up to a constant, to obtain the maximum a posteriori (MAP)
estimate. With Gaussian noise and the Normal priors of the fitted parameters it is the
:math:`\chi^2` plus the prior penalty,

.. math::

    \mathcal{L} = \left[ \mathbf{y} - \mathbf{F}(\mathbf{x}) \right]^\top
    \mathbf{S}_\epsilon^{-1} \left[ \mathbf{y} - \mathbf{F}(\mathbf{x}) \right]
    + (\mathbf{x} - \mathbf{x}_a)^\top \mathbf{S}_a^{-1} (\mathbf{x} - \mathbf{x}_a).


The fit starts from the a priori state :math:`\mathbf{x}_a`, with the continuum fitted
to the data, then takes the 
Levenberg-Marquardt steps of optimal estimation (Rodgers 2000, eq. 5.36):

.. math::

    \mathbf{x}_{i+1} = \mathbf{x}_i
    + \left[ (1 + \gamma_i)\, \mathbf{S}_a^{-1}
             + \mathbf{K}_i^\top \mathbf{S}_\epsilon^{-1} \mathbf{K}_i \right]^{-1}
      \left\{ \mathbf{K}_i^\top \mathbf{S}_\epsilon^{-1}
              \left[ \mathbf{y} - \mathbf{F}(\mathbf{x}_i) \right]
              - \mathbf{S}_a^{-1} \left[ \mathbf{x}_i - \mathbf{x}_a \right] \right\}

with :math:`\mathbf{y}` the observed spectra, :math:`\mathbf{F}` the forward model,
:math:`\mathbf{x}_a` the a priori state, :math:`\mathbf{S}_a` the a priori covariance, 
and :math:`\mathbf{S}_\epsilon` the noise covariance: diagonal, the variance of each
pixel's flux plus the stellar template's error (when NewEra template enabled).
The Jacobian :math:`\mathbf{K}_i` is recomputed after every step along the fit's
parameters: the profile mode amplitudes, the VMRs, the LSF, the wavelength solution,
the continuum, the stellar RV and ln vsini, and the line corrections.
The term in braces is :math:`-\tfrac{1}{2} \nabla\mathcal{L}(\mathbf{x}_i)`, which comes
from autodiff.
The damping :math:`\gamma_i` starts at 10, which holds the first steps to a fraction of each
parameter's prior width. A step is kept only if it lowers the loss, and :math:`\gamma_i` 
grows after a rejected step and shrinks when the quadratic model predicted the decrease well.

Convergence is tested as in Rodgers (2000, §5.6.3). 
The test measures the change to :math:`\mathcal{L}` that a step can make:

.. math::

    d_i^2 = (\mathbf{x}_i - \mathbf{x}_{i+1})^\top \hat{\mathbf{S}}_i^{-1} (\mathbf{x}_i - \mathbf{x}_{i+1}),

where :math:`\hat{\mathbf{S}}_i^{-1}` is the inverse retrieval error covariance at :math:`\mathbf{x}_i`:

.. math::

    \hat{\mathbf{S}}_i^{-1} = \mathbf{K}_i^\top \mathbf{S}_\epsilon^{-1} \mathbf{K}_i + \mathbf{S}_a^{-1}.

For the Gauss–Newton step,
:math:`\mathbf{x}_{i+1} - \mathbf{x}_i = -\tfrac{1}{2} \hat{\mathbf{S}}_i \nabla\mathcal{L}(\mathbf{x}_i)`,
so that

.. math::

    d_i^2 = \tfrac{1}{4}\, \nabla\mathcal{L}(\mathbf{x}_i)^\top \hat{\mathbf{S}}_i \nabla\mathcal{L}(\mathbf{x}_i). 

The fit stops when :math:`d_i^2` is below twice the threshold ``convergence_tol`` (1 by default).
``max_iterations`` caps the iterations. Typically, the fit converges in tens of iterations.
