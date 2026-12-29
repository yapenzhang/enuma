.. _getstarted:

Quick start
###########

The example script :example:`quick_start.py` runs a simple fit end-to-end on a CRIRES+ 
K-band spectrum of a standard star.

.. code-block:: python

    from enuma import FitConfig, LogNormal, Priors, fit_spectrum, load_fits_spectra

    data = load_fits_spectra("input_spectrum.fits", wave_range=(2050, 2500),
                             observatory="paranal")

    fc = FitConfig(
            species=("h2o", "co2", "ch4", "co", "n2o"),
            fit_species=("h2o", "co2", "ch4", "co"),  # fit VMR of these species only
            reference_profile_source="gdas",   # auto-fetched from MJD + site
            priors=Priors(resolution=LogNormal(60_000)),  # prior median of R(λ)
          )
    result = fit_spectrum(data, fc,
          output_dir="fit_out",   # where the best fit results and plots are saved
    )


Step-by-step
############

*enuma* fits telluric absorption in high-resolution spectra by optimising a
differentiable physical model. The typical workflow is: load observations to a 
:class:`~enuma.observation.Spectra` object, build a configuration
:class:`~enuma.config.FitConfig`, run :func:`~enuma.inference.fit.fit_spectrum` 
for single exposure or :func:`~enuma.inference.fit.fit_timeseries` for a sequence 
of exposures, and inspect the resulting :class:`~enuma.inference.result.FitResult`.


.. _input-data:

Input data
**********

Every fit takes a :class:`~enuma.observation.Spectra`, which holds the
spectra as NumPy arrays plus an :class:`~enuma.observation.ObsMetaData`
``meta`` describing the observation. The vacuum wavelengths ``wave`` 
(nm) have shape ``(O, P)``, with ``O`` spectral orders of ``P``
pixels each. The ``flux``, its uncertainty ``err`` and the optional boolean 
``mask`` (``True`` for pixels to fit) have shape ``(O, P)`` for a single exposure,
or ``(N, O, P)`` for a time series of ``N`` exposures.

The :class:`~enuma.observation.ObsMetaData` holds observation metadata of
the spectra, including:

* observatory site ``observatory`` - Astropy site name, ``EarthLocation`` or ``(lat_deg, lon_deg, alt_m)``;
* target ICRS coordinates ``ra`` and ``dec`` in degrees;
* observation time ``mjd``;
* airmass ``airmass``;
* barycentric velocity (km/s) ``baryrv``, which is derived from the coordinates, MJD and observatory if absent;
* (optional) onsite integrated water vapour (mm) ``iwv_mm``;
* (optional) relative humidity (%) ``rh_pct``;
* (optional) air temperature (K) ``ambient_temp_k``.

The reference GDAS atmosphere profile is built on the metadata.


Loading data
------------

To build the input data :class:`~enuma.observation.Spectra` by hand:

.. code-block:: python

    from enuma import ObsMetaData, Spectra

    data = Spectra(
              wave=wave, flux=flux, err=err, mask=mask,                        
              meta=ObsMetaData(
                  ra=ra_deg, dec=dec_deg,
                  observatory="gemini_south",
                  airmass=airmass,             
                  mjd=mjd,                      
                  rh_pct=rh_pct,
              ),
    )

Alternatively, :func:`~enuma.observation.load_fits_spectra` reads the spectra from 
a FITS file with ``FLUX``, ``FLUX_ERR`` and ``WAVE`` extensions (names configurable with
``ext_flux``/``ext_err``/``ext_wave``). Pass the metadata through the FITS header (ESO keywords), 
FITS extensions, or keyword arguments.


.. _preparing-data:

Preprocessing data
------------------

Once loaded, the data will be passed through :func:`~enuma.observation.prepare_spectra`, 
which

* masks the pixels whose flux or error is not finite, besides those ``mask`` leaves out;
* normalises each order of each exposure by the 95th
  percentile of its valid flux, so that the continuum is about 1, as the
  continuum prior and the saturation mask assume.



.. _reference-atmosphere:


Configuring the fit
*******************

See API reference :class:`~enuma.config.FitConfig` for details on each configuration field.
Below are some useful configuration options.


.. _priors:

Setting the priors
------------------

The priors of free parameters are set in a :class:`~enuma.priors.Priors` and 
passed to the ``priors`` field of :class:`~enuma.config.FitConfig`. 
The prior types include:

* :class:`~enuma.priors.Normal` ``(mean, sigma)``, a Gaussian ``N(mean, sigma)``;
* :class:`~enuma.priors.LogNormal` ``(median, sigma)``, a Gaussian on the natural log
  of a positive parameter;
* :class:`~enuma.priors.GaussianProcess` ``(sigma, length_scale_km, kernel)``, for the
  smooth deviation of an atmospheric profile from its reference over altitude;
* :class:`~enuma.priors.TemplatePrior`, for the learned stellar template.

.. code-block:: python

    from enuma import FitConfig, GaussianProcess, LogNormal, Normal, Priors

    fc = FitConfig(
        fit_species=("h2o", "co2", "n2o", "ch4", "co"),
        priors=Priors(
            resolution=LogNormal(60_000),              # R₀, with the default width
            rv=Normal(20.3, 2.0),                      # km/s
            vsini=LogNormal(3.0, 0.5),                 # km/s, within a factor e^0.5
            temperature=GaussianProcess(sigma=3.0),    # K; default length scale and kernel
            dry_vmr={"co2": Normal(sigma=0.01)},       # dex; other species keep N(0, 0.05)
        ),
    )

    # to replace the prior of a parameter
    fc_rv = fc.with_priors(rv=Normal(15.0, 2.0))

The default priors of the free parameters are listed in the table below. 
The default values are used if no specific prior is set. When a parameter is 
not fitted (i.e., its ``fit_*`` is ``False``), it will be kept at its prior mean.

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - ``Priors`` field
     - Default
     - Parameter
   * - ``temperature``
     - ``GaussianProcess(1.5, 2.0, "matern52")``
     - deviation of the temperature profile from its reference: sigma in K, length
       scale in km, kernel
   * - ``h2o``
     - ``GaussianProcess(0.2, 1.0, "matern52")``
     - deviation of the H2O profile from its reference, sigma in dex, length
       scale in km, kernel
   * - ``dry_vmr``
     - ``Normal(0.0, 0.05)``
     - VMR offset of each dry species (dex); a ``{species: Normal}`` mapping sets
       the species one by one
   * - ``resolution``
     - ``LogNormal(100_000, 0.5)``
     - resolving power R₀ of the instrument in the middle of the spectrum; sigma of
       ln R₀
   * - ``resolution_dispersion``
     - ``Normal(0.5, 0.5)``
     - κ, the share of ln R that follows the pixel dispersion: 1 for an LSF of fixed
       width in pixels, 0 for one of fixed R
   * - ``resolution_curvature``
     - ``Normal(0.0, 0.1)``
     - b, the curvature of ln R that every order shares (below 0: R peaks inside the
       orders)
   * - ``resolution_scatter``
     - ``Normal(0.0, (0.05, 0.05))``
     - sigma per polynomial degree of each order's departure from the instrument's
       ln R model
   * - ``lsf_gamma_ratio``
     - ``LogNormal(0.1, 1.5)``
     - Lorentzian half-width over the Gaussian width of the Voigt LSF
   * - ``lsf_tophat_ratio``
     - ``LogNormal(2.0, 1.0)``
     - full width of the top hat over the Gaussian σ of the top-hat LSF
   * - ``wave_shift``
     - ``Normal(0.0, (2.0, 0.5, 0.5))``
     - wavelength-solution correction (pixels); sigma per polynomial
       degree
   * - ``continuum``
     - ``Normal(1.0, 0.1)``
     - B-spline weights of the continuum
   * - ``rv``
     - ``Normal(0.0, 1.0)``
     - systemic RV of the star (km/s)
   * - ``vsini``
     - ``LogNormal(1.0, 1.0)``
     - vsini of the star (km/s)
   * - ``stellar_template``
     - ``TemplatePrior("newera", 0.05, 3.0)``
     - learned stellar template: reference spectrum, starting amplitude and
       correlation length (km/s)
   * - ``line_strength``, ``line_width``, ``line_shift``
     - ``None``
     - σ of the line corrections (ln S, ln γ, km/s): a ``{species: σ}`` mapping



.. _fit-windows:

Restricting the fit to wavelength windows
-----------------------------------------

:attr:`~enuma.config.FitConfig.fit_windows` restricts the atmospheric fit to spectral
orders overlapping specific wavelength windows, then extends the solution to all orders.

.. code-block:: python

    fc = FitConfig(
        species=("h2o", "o2"),
        fit_windows=((688, 690), (720, 725), (755, 770), (815, 820),),
    )

The fit then runs in two stages:

1. **Stage 1** fits the full model (atmosphere, instrument, continuum) on the
   orders that overlap any window. 
2. **Stage 2** freezes the fitted atmosphere and fits only the per-order
   continuum, resolution (with ``fit_resolution_per_order``) and wavelength solution of
   the remaining orders.

The returned :class:`~enuma.inference.result.FitResult` covers every loaded order. Its
``losses`` and ``param_history`` describe stage 1.


.. _stellar:

Including a stellar template
----------------------------

For cool stars, or any target with lots of stellar lines in the fitted range, 
a stellar template can be included in the fit with
:attr:`~enuma.config.FitConfig.stellar_enabled` ``=True``. The telluric
transmission is multiplied by a normalised  
`PHOENIX-NewEra spectrum <https://www.fdr.uni-hamburg.de/record/18108>`_, which is
Doppler-shifted and rotationally broadened:

.. code-block:: python

    from enuma import FitConfig, Normal, Priors

    fc = FitConfig(
        fit_species=("h2o", "co2", "n2o", "ch4", "co"),
        reference_profile_source="gdas",
        stellar_enabled=True,
        stellar_teff=3200,     # (K)
        stellar_logg=5.0,      # (cgs)
        fit_rv=True,             # fit systemic RV
        fit_stellar_vsini=True,  # fit vsini
        priors=Priors(rv=Normal(20.27, 2)),  # systemic RV (km/s), default σ of 1 km/s
    )

* The stellar parameters, including ``stellar_teff``, ``stellar_logg``, ``stellar_feh`` 
  and ``stellar_alpha``, are fixed. They are only used to determine the appropriate
  node of the PHOENIX-NewEra grid. The template is downloaded on first use and cached (see
  :ref:`data`).
* The systemic velocity and vsini can be fitted, starting from their prior means
  ``priors.rv`` and ``priors.vsini`` (:ref:`priors`). The velocity has a Gaussian
  prior, ``Normal(0.0, 1.0)`` km/s by default. vsini is fitted as its natural log,
  with a ``LogNormal(1.0, 1.0)`` prior by default: σ = 1 in ln vsini knows vsini to
  within a factor e ≈ 2.7 a priori. Set ``fit_rv=False`` / ``fit_stellar_vsini=False``
  to hold them at their prior means.
* The barycentric correction is added to the systemic velocity automatically
  (computed from the coordinates, MJD and observatory).
* The rotation kernel covers at least ±45 km/s, and more when ``priors.vsini`` allows
  a faster rotation; for fast rotators, set its median near the star's vsini.
* The template's own errors (missing, extra and misplaced lines) count as noise:
  ``stellar_template_error`` (1 by default) times the change the template makes to
  the model is added to each pixel's noise in quadrature. It is taken at the start of
  the fit, where ``priors.rv`` and ``priors.vsini`` put the stellar lines, so give the
  RV to better than a line width. Without it, a mismatched template outweighs the
  priors of the per-order parameters, the resolution first (see :ref:`method`);
  ``stellar_template_error=0`` weighs the template as exact.



.. _timeseries:

Fitting a time series
---------------------

For high-resolution time-series observations, e.g. a transit or a phase curve, 
:func:`~enuma.inference.fit.fit_timeseries` fits all exposures in one
joint likelihood. Parameters that do not change much during the night can then
be shared by all exposures. For example, sharing the dry-species columns (CO2,
CH4, O2, …) lets the change in airmass over the night constrain them.


.. code-block:: python

    from enuma import FitConfig, fit_timeseries, load_fits_spectra

    data = load_fits_spectra("timeseries.fits", wave_range=(685.0, 773.0),
                             observatory="keck")

    fc = FitConfig(
        species=("h2o", "o2"), fit_species=("h2o", "o2"),
        reference_profile_source="gdas",
        dry_vmr_per_exposure=False,      # share one O2 column for the night
        temperature_per_exposure=False,  # one temperature profile for the night
        h2o_per_exposure=True,           # allow H2O to vary per exposure
        resolution_per_exposure=False,   # one R(λ) for the night
        wave_per_exposure=False,         # one wavelength solution for the night
    )
    res = fit_timeseries(data, fc, output_dir="fit_out")

All flags default to ``True`` except ``resolution_per_exposure``. With all ``True`` the
exposures still share the reference atmosphere, κ, b and the shape of the LSF, the stellar
RV and vsini, and the line corrections.


The fit result
**************

Both :func:`~enuma.inference.fit.fit_spectrum` and :func:`~enuma.inference.fit.fit_timeseries`
return a :class:`~enuma.inference.result.FitResult`. ``print(result)`` shows the best fit in
physical units with its errors, which :meth:`~enuma.inference.result.FitResult.summary` gives
as numbers, and which the fit logs at its end:

.. code-block:: text

    reduced chi2 1.885 (30,056 pixels, 355 free parameters), converged, 0.0 % of the pixels bad and 1.2 % saturated
      R0                       63,914 ± 25
      water column (mm)        4.071 ± 0.001
      CO2 vs reference (%)     -1.71 ± 0.02
      CH4 vs reference (%)     -0.93 ± 0.03
      CO vs reference (%)      -8.02 ± 0.76
      (errors from the noise; those of the line list count only for lines the fit corrects)

The errors are those that the noise of the spectrum gives each parameter, with all others
fitted jointly. The errors of the line list come on top, except those of the lines that the
fit corrects (:ref:`method-lines`). A species marked "(not measured)" has the error of its
prior: its value says nothing about the atmosphere.

:meth:`~enuma.inference.result.FitResult.corrected` gives the spectra corrected for the
tellurics (:ref:`correcting`). The result has the following fields:


.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Content
   * - ``params``
     - Best-fit parameters as a :class:`~enuma.state.ModelParameters` (see below).
   * - ``sites``
     - ``params`` as a flat dict, e.g. ``{"t_latent": ..., "dry_vmr_co2":
       ..., "wave_coeffs": ...}``. 
   * - ``losses``
     - Loss (i.e. negative log-posterior) history.
   * - ``data``, ``obs_mask``
     - The :class:`~enuma.observation.Spectra` the fit used, masked and normalised by
       :func:`~enuma.observation.prepare_spectra`, and the pixel mask the
       likelihood used (:func:`~enuma.inference.result.likelihood_mask`).
   * - ``obs_err``
     - The noise σ the likelihood used: the errors of ``data``, with the error of the
       NewEra template added in quadrature when the fit adds it.
   * - ``context``, ``config``
     - Model context (opacities, reference atmosphere) and static model configuration. 
       Pass them with ``params`` to :func:`~enuma.model.forward.model_flux` to 
       recompute the model.
   * - ``fit_config``
     - The :class:`~enuma.config.FitConfig` used.
   * - ``converged``
     - Whether the optimiser converged, rather than stop at ``FitConfig.max_iterations``.
   * - ``param_history``
     - The free parameters over the optimisation, ``{site: trace}``, each trace the
       site of every iteration; used by the convergence plot.
   * - ``profile_info``
     - What the spectrum constrains of the atmosphere, a
       :class:`~enuma.inference.profile_modes.ProfileInfo`: the prior and posterior
       σ of every layer (``temp_sigma_k``, ``h2o_sigma_dex``), the averaging-kernel
       diagonals, the singular values λ of the pre-whitened weighting functions
       (``temp_singular_values``, ``h2o_singular_values``), the degrees of freedom (DOFS) 
       and the number of modes fitted for T and H2O, and the posterior σ of each 
       fitted dry-species column offset (``dry_sigma_dex``, in dex).
   * - ``scalar_sigma``
     - The posterior σ of each fitted parameter that is a single number, by its name in
       ``sites``, e.g. ``{"resolution_level": ..., "rv_systemic": ...}``.
   * - ``line_info``
     - With line corrections (:ref:`method-lines`), the retrieval σ of every corrected
       line's strength, width and shift, a :class:`~enuma.inference.lines.LineInfo`;
       :func:`~enuma.inference.lines.line_table` lists them line by line. ``None``
       without line corrections.
   * - ``stellar``, ``stellar_history``
     - With the learned stellar template (``stellar_model="gp"``), the template, a
       :class:`~enuma.inference.stellar.StellarTemplate`, and one dict per star step of
       its fit (see :func:`~enuma.inference.fit.fit_nights`); ``None`` otherwise.


Fitted parameters
-----------------

``result.params`` holds the following fields:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Field
     - Shape
     - Meaning
   * - ``t_latent``
     - ``(n_modes,)``
     - Amplitudes of the temperature-profile modes the spectrum constrains (see
       :ref:`method`), in units of their prior σ.
   * - ``h2o_latent``
     - ``(n_modes,)``
     - Amplitudes of the H2O-profile modes.
   * - ``dry_vmr_scalars``
     - ``{species: (1,)}``
     - log10 offset of each dry species' VMR profile from its reference. 
       Its marginalised posterior σ is ``result.profile_info.dry_sigma_dex[species]``. 
   * - ``wave_coeffs``
     - ``(O, n_wave_coeffs)``
     - Per-order Legendre series (constant term first) for the wavelength-solution
       correction, in pixels, with x from −1 to 1 across the order.
       :func:`~enuma.model.instrument.legendre_polyval` evaluates the shift at every pixel.
   * - ``resolution_level``
     - scalar
     - ln(R₀ / 10\ :sup:`5`), the instrument's resolving power in the middle of the
       spectrum (see :ref:`method`).
   * - ``resolution_dispersion``
     - scalar
     - κ, the share of ln R that follows the pixel dispersion.
   * - ``resolution_curvature``
     - scalar
     - b, the curvature of ln R that every order shares, the coefficient of
       P₂(x) = (3x² − 1)/2.
   * - ``resolution_coeffs``
     - ``(O, n_resolution_coeffs)``
     - Each order's departure from the instrument's ln R model, a Legendre series
       (constant term first) with x from −1 to 1 across the order.
       :func:`~enuma.model.instrument.resolving_power` gives R on the model grid.
   * - ``ln_lsf_gamma_ratio``
     - scalar
     - Natural log of the Lorentzian half-width of the Voigt LSF in units of its
       Gaussian σ; used only with ``lsf_profile="voigt"``.
   * - ``ln_lsf_tophat_ratio``
     - scalar
     - Natural log of the full width of the top hat of the top-hat LSF in units of
       its Gaussian σ; used only with ``lsf_profile="tophat"``.
   * - ``continuum_coeffs``
     - ``(O, continuum_n_nodes)``
     - Weights of the per-order cubic B-spline continuum.
   * - ``rv_systemic``
     - scalar
     - Systemic radial velocity of the star (km/s); used only with a stellar
       template.
   * - ``ln_vsini``
     - scalar
     - Natural log of the star's projected rotation velocity vsini (km/s); used only
       with a stellar template.


Saved files and plots
---------------------

Given an ``output_dir``, both :func:`~enuma.inference.fit.fit_spectrum` and 
:func:`~enuma.inference.fit.fit_timeseries` functions write the following files and 
diagnostic plots into it (the plots below are from ``fit_spectrum``):

``fit.npz``
    The best fit with its spectra.
    :func:`~enuma.inference.files.load_fit` rebuilds the ``FitResult`` from it, without the
    observed spectra:

    .. code-block:: python

        from enuma import load_fit

        result = load_fit("fit_out/fit.npz")

    ``np.load`` reads its arrays, among them the best-fit spectrum. 
    ``corrected``, ``corrected_err``, ``corrected_mask``: the spectra corrected for the
    tellurics (:ref:`correcting`), in the unit of the input;
    ``flux``: the observed flux the
    fit used (normalised); ``model``: the full model (telluric × continuum, × star if
    enabled); ``telluric``: the telluric transmission alone; ``mask``: the pixels
    the likelihood used;
    ``wave``: the pixels' wavelengths under the **corrected** wavelength solution, i.e.
    the observed wavelength grid shifted by the fitted wave-shift polynomial 
    (``wave_coeffs``, in pixels) times the pixel's width.

    .. To recompute the best-fit model from the instance of :class:`~enuma.inference.result.FitResult`:

    .. .. code-block:: python

    ..     from enuma import forward_model, model_flux
    ..     from enuma.model.forward import telluric_only

    ..     # for single exposure: (O, P)
    ..     model = forward_model(result.params, result.context, result.config)          
    ..     transmission = telluric_only(result.params, result.context, result.config)

    ..     # for time series: (N, O, P)
    ..     model = model_flux(result.params, result.context, result.config)


``best_fit_spectrum.png``
    The spectrum and residuals of every order. The flux panels
    overlay the observation, the full model, the telluric transmission, and the fitted
    continuum. The residual panels show the observation minus the model spectrum.

.. figure:: _static/plots/best_fit_spectrum.png
   :width: 100%
   :alt: Observed and model spectra and residuals.

``fit_atm_profile.png``
    The initial (dashed) and fitted (solid)
    VMR and temperature profiles versus altitude, with their prior and posterior envelopes.

.. figure:: _static/plots/fit_atm_profile.png
   :width: 100%
   :alt: Initial and fitted VMR and temperature profiles.

``fit_instrument.png``
    The fitted resolving power R and the wavelength
    shift (in pixels) across each order. 

.. figure:: _static/plots/fit_instrument.png
   :width: 80%
   :alt: Fitted resolving power and wavelength shift per order.



.. _correcting:

Correcting the spectra for the tellurics
****************************************

:meth:`~enuma.inference.result.FitResult.corrected` divides the spectra that were fitted by
the fitted telluric transmission:

.. code-block:: python

    spec = result.corrected()
    spec.wave, spec.flux, spec.err, spec.mask, spec.telluric

    import matplotlib.pyplot as plt
    import numpy as np
    # order 0 without the deep lines
    plt.plot(spec.wave[0], np.where(spec.mask[0], spec.flux[0], np.nan))

The wavelengths are those of the fitted wavelength solution; the flux and its error are in
the unit of the input. The error is the noise of the data divided by the transmission. It
does not include the errors of the transmission itself, such as those of the line list, which
show in the deep lines: ``mask`` leaves out the pixels with a transmission below 0.3
(``min_transmission``), besides the bad ones. With ``divide_by="model"`` the spectra are divided
by the whole model, star and continuum included, which leaves what the model does not hold,
such as the lines of a planet.

The fit of a star also corrects another object in the same slit, such as a companion of the
star. Its spectra need the same exposures and orders; their wavelengths may differ. The
wavelength shift and the LSF are those fitted to the star. For the spectrum of another
exposure, see the next section.

.. code-block:: python

    companion = load_fits_spectra("companion.fits", wave_range=(2050, 2500),
                                  observatory="paranal")
    spec_b = result.corrected(companion)


.. _standard-star:

Correcting a science target with a telluric standard
****************************************************

If the science spectrum itself has enough signal, fit it directly and correct it as above. In a
test with CRIRES+ K-band spectra of a standard star and a science target, this was the better
correction down to a S/N of about 5 per pixel.

A telluric standard star, observed before or after the science target in the same
instrument setting, measures the atmosphere of the night. Fit the standard, then
evaluate its telluric model at the airmass of each science exposure with
:func:`~enuma.inference.result.telluric_at_airmass`:

.. code-block:: python

    from enuma import FitConfig, fit_spectrum, load_fits_spectra, telluric_at_airmass

    std = load_fits_spectra("standard.fits", observatory="paranal", wave_range=(2050, 2500))
    sci = load_fits_spectra("science.fits", observatory="paranal", wave_range=(2050, 2500))
    fit = fit_spectrum(std, FitConfig(fit_species=("h2o", "co2", "n2o", "ch4", "co")),
                       output_dir="std_fit")
    
    # airmass can be scalars or arrays
    # output shape: (O, P) for one airmass; (N, O, P) for N of them
    transmission = telluric_at_airmass(fit, sci.meta.airmass)
    corrected = sci.flux / transmission

The fitted atmosphere and instrument stay as fitted; only the airmass changes. The
forward model runs again at each airmass: ``exp(-τ·X)`` before the LSF convolution.
The result is the telluric transmission alone on the pixels of the standard's spectrum
(``std.wave``) under its fitted wavelength solution. So three conditions have to hold:

* the same slit for both, since the LSF is that of the standard star's spectrum;
* the water vapour of the science exposure, given as ``iwv_mm`` (see below). In the test above,
  the transmission in the lines was wrong by 17 % without it and by 4 % with it;
* wavelengths that are stable to about 0.1 pixel from one spectrum to the other, since the
  wavelength solution is that of the standard star's spectrum.

**Water vapour.** Water changes within minutes. Pass ``iwv_mm`` to scale the fitted
H2O profile to a different zenith integrated water vapour (IWV, mm), such as the 
IWV the science header records. However, we note the IWV of the fitted profile for 
the standard star is not necessarily the same as the recorded IWV value in the header.
Without ``iwv_mm`` the fitted water is kept, with a warning.

.. code-block:: python

    from enuma.model.forward import integrated_water_vapour

    iwv_fit = integrated_water_vapour(fit.params, fit.context)
    # iwv_fit may not equal std.meta.iwv_mm, so maybe scale it to the science header
    iwv_sci = iwv_fit * sci.meta.iwv_mm / std.meta.iwv_mm
    transmission = telluric_at_airmass(fit, sci.meta.airmass, iwv_mm=iwv_sci)
