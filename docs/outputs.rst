.. _outputs:

Interpreting the outputs
########################

Both :func:`~enuma.inference.fit.fit_spectrum` and :func:`~enuma.inference.fit.fit_timeseries` return a
:class:`~enuma.inference.fit.FitResult`. This page explains what it contains, what the fitted
parameters mean, the files written to disk, and how to read the diagnostic plots.


The fit result
**************

:class:`~enuma.inference.fit.FitResult` is a named tuple with these fields:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Content
   * - ``params``
     - Best-fit parameters as a :class:`~enuma.state.ModelParameters` (see below).
   * - ``sites``
     - ``params`` as a flat dict, e.g. ``{"t_latent": ..., "dry_vmr_co2":
       ..., "wave_coeffs": ...}``, computed from it. Convenient for saving
       with ``np.savez``.
   * - ``losses``
     - Loss (−ln posterior up to a constant) at the start and after every iteration.
   * - ``data``, ``obs_mask``
     - The :class:`~enuma.observation.Spectra` the fit used, masked and normalised by
       :func:`~enuma.io.data_loader.prepare_spectra`, and the pixel mask actually
       used (its mask minus saturated pixels).
   * - ``context``, ``config``
     - Model context (grids, opacities, reference atmosphere) and static model
       configuration. Pass them with ``params`` to
       :func:`~enuma.model.forward.forward_model` to recompute the model.
       ``config.n_exp`` is the number of exposures (0 for a single exposure), and
       ``config.per_exposure`` lists the parameters fitted per exposure.
   * - ``fit_config``
     - The :class:`~enuma.config.FitConfig` used.
   * - ``dry_species``
     - Dry species with a column parameter.
   * - ``param_history``
     - Parameter traces over the optimisation, used by the convergence plot.
   * - ``profile_info``
     - What the spectrum constrains of the atmosphere, a
       :class:`~enuma.inference.profile_modes.ProfileInfo`: the prior and posterior
       σ of every layer (``temp_sigma_k``, ``h2o_sigma_dex``), the averaging-kernel
       diagonals, the singular values λ of the pre-whitened weighting functions
       (``temp_singular_values``, ``h2o_singular_values``), the DOFS and the number
       of modes fitted for T and H2O, and the posterior σ of each fitted dry-species column
       offset (``dry_sigma_dex``, in dex).

To recompute the best-fit model:

.. code-block:: python

    from enuma import forward_model, forward_model_batched
    from enuma.model.forward import telluric_only

    # for single exposure: (O, P)
    model = forward_model(result.params, result.context, result.config)          
    transmission = telluric_only(result.params, result.context, result.config)

    # for time series: (N, O, P)
    model = forward_model_batched(result.params, result.context, result.config)

``telluric_only`` returns the pure telluric transmission (no continuum, no star).
Dividing the observed spectrum by it gives the telluric-corrected spectrum.
:func:`~enuma.model.forward.telluric_at_airmass` evaluates the same transmission at other
airmasses and water columns, such as those of a science target (:ref:`standard-star`).


Fitted parameters
*****************

``result.params`` holds the following fields. For a single exposure the shapes are
as listed; in a time series, parameters fitted per exposure carry an extra
leading ``(N,)`` axis.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Field
     - Shape
     - Meaning
   * - ``t_latent``
     - ``(n_modes,)``
     - Amplitudes of the temperature-profile modes the spectrum constrains (see
       :ref:`method`), in units of their prior σ. Not physical by themselves;
       expand them with the fit's context as shown below.
   * - ``h2o_latent``
     - ``(n_modes,)``
     - Amplitudes of the H2O-profile modes.
   * - ``dry_vmr_scalars``
     - ``{species: (1,)}``
     - log10 offset of each dry species' VMR profile from its reference (MIPAS,
       with CO2, CH4 and N2O at the observation date). A value of 0.05 means the
       column is 10\ :sup:`0.05` ≈ 1.12 times the reference. Its posterior σ is
       ``result.profile_info.dry_sigma_dex[species]``, marginalised over every other
       free parameter (the T and H2O profiles, the LSF, the wavelength solution and
       the continuum); the fit log lists every offset with its σ. The σ
       are statistical: they take the noise model at face value, so when the reduced
       χ² is well above 1, scale them by its square root at least.
   * - ``resolution_coeffs``
     - ``(O, n_resolution_coeffs)``
     - Per-order Legendre series (highest degree first) for the resolving power,
       R(x) = 10\ :sup:`5` · exp(leg(x)), with x running from −1 to 1 across the
       order.
   * - ``wave_coeffs``
     - ``(O, n_wave_coeffs)``
     - Per-order Legendre series (highest degree first) for the wavelength-solution
       correction, in **pixels**, with x from −1 to 1 across the order.

       The model uses each wavelength-shift and resolution coefficient bounded about
       its prior mean (see :ref:`method`); the saved values are the fitted ones
       before the bound. :func:`~enuma.model.forward.instrument_coeffs` gives the
       bounded ones, and :func:`~enuma.model.forward.legendre_polyval` evaluates
       either series.
   * - ``lsf_gamma_ratio``
     - scalar
     - Lorentzian half-width of the Voigt LSF in units of its Gaussian σ, as an
       absolute value (:func:`~enuma.model.forward.lsf_gamma_ratio`); used only
       with ``lsf_profile="voigt"``.
   * - ``continuum_coeffs``
     - ``(O, continuum_n_nodes)``
     - Weights of the per-order cubic B-spline continuum (about 1 for normalised
       data).
   * - ``rv_systemic``
     - scalar
     - Systemic radial velocity of the star (km/s); used only with a stellar
       template.
   * - ``vsini``
     - scalar
     - Projected rotation velocity of the star (km/s); used only with a stellar
       template.

Physical atmospheric profiles
-----------------------------

The temperature and water-vapour profiles are encoded as the amplitudes of their
modes, whose shapes (``context.temp_basis``, ``context.h2o_basis``) were chosen
from the data, so the latents expand only with the fit's own context. To get the
physical profiles on the model's layer grid, use
:func:`~enuma.model.forward.expand_tp_profiles` and
:func:`~enuma.model.forward.get_layer_properties`:

.. code-block:: python

    import numpy as np
    from enuma.model.forward import (expand_tp_profiles, get_layer_properties,
                                     integrated_water_vapour)

    ctx, p = result.context, result.params
    z_km = np.asarray(ctx.z_centers) / 1e5                  # layer altitudes (km)

    # dT_rel = ΔT/T_ref; t_K = T_ref·(1 + ΔT/T_ref); h2o_dex = log10 VMR offset
    dT_rel, t_K, h2o_dex = expand_tp_profiles(ctx, p)

    # pressure (Ba), temperature (K), air column (molecules/cm²), {species: VMR}
    pressure, t_K, air_col, vmr = get_layer_properties(ctx, p)

    # zenith integrated water vapour of the fitted H2O profile (mm)
    iwv_mm = integrated_water_vapour(ctx, p)

For a time series with per-exposure profiles, select one exposure first, e.g.
``p = res.params._replace(t_latent=res.params.t_latent[i],
h2o_latent=res.params.h2o_latent[i])``.

Their uncertainties are in ``result.profile_info``: ``temp_sigma_k`` and
``h2o_sigma_dex`` are the posterior σ of every layer (``√diag Ŝ``), to compare with
the prior σ (``temp_sigma_prior_k``, ``h2o_sigma_prior_dex``, ``√diag S_a``). Where
the two agree, the spectrum carries no information and the fit keeps the reference.


Saved files
***********

Given an ``output_dir``, both fits write the same two files into it, with the
diagnostic plots; by default they write nothing. To save a result later, call
:func:`~enuma.io.results.save_model_params`,
:func:`~enuma.io.results.save_best_fit_spectrum` and ``result.plot(output_dir)``.

To keep the fits of several spectra in one directory, give each fit a ``suffix``. It
ends every file name, before the extension: ``suffix="zetCMa"`` writes
``model_params_zetCMa.pkl``, ``best_fit_zetCMa.npz`` and plots such as
``fit_instrument_zetCMa.png``. ``result.plot(output_dir, suffix)`` takes one too.

.. code-block:: python

    from enuma import FitConfig, fit_spectrum, load_fits_spectra

    fc = FitConfig(fit_species=("h2o", "co2", "ch4", "co"))
    for star in ("zetCMa", "betCMa"):
        data = load_fits_spectra(f"{star}.fits", wave_range=(2050, 2500),
                                 observatory="paranal")
        fit_spectrum(data, fc, output_dir="fit_out", suffix=star)

``model_params.pkl``
    The best fit: the fields of the ``FitResult`` as a pickled dict, its arrays NumPy
    arrays, except:

    * the data;
    * most of the context. Only what the fit chose from the data is kept
      (``context``): the T and H2O mode bases (``temp_basis``, ``h2o_basis``) and
      their latents' prior σ (``temp_latent_sd``, ``h2o_latent_sd``), each
      exposure's barycentric RV term (``baryrv``, km/s) and the stellar template on
      the model grid (``stellar_template``); and, with line
      corrections (:ref:`method-lines`), the rows in the line list of the corrected
      lines (``line_rows``). The opacity grids and line tables are large and are
      loaded again;
    * ``obs_mask``, which follows from the data, and ``param_history``.

    :func:`~enuma.io.results.load_model_params` rebuilds the ``FitResult`` from it and
    the data the fit was given, loaded as for the fit: with the same ``wave_range``
    and metadata keywords. It prepares and masks the data as the fit did, checks
    that it has the fit's exposures and orders, and sets the model up again for its
    wavelengths and metadata, loading the opacity grids, line tables and
    reference atmosphere as the fit did (a pickle runs code as it loads: load only
    files you trust):

    .. code-block:: python

        from enuma import load_fits_spectra, load_model_params

        data = load_fits_spectra("zetCMa.fits", wave_range=(2050, 2500),
                                 observatory="paranal")
        result = load_model_params("fit_out/model_params.pkl", data)

    The result is the fit's, with its posterior σ (``profile_info``, ``line_info``),
    but without ``param_history``: ``result.plot()``,
    :func:`~enuma.inference.lines.line_table` and
    :func:`~enuma.model.forward.telluric_at_airmass` work on it as on the fit's own.

    A fit with the learned template (:func:`~enuma.inference.fit.fit_nights`) also
    masked where orders overlap, weighing the S/N of every night. The loader masks
    the night again on its own, which gives the fit's mask for a fit of one night;
    for a fit of several, pass each night as
    :func:`~enuma.inference.stellar.mask_order_overlaps` of all the nights returns it.

``best_fit.npz``
    The best-fit spectrum, to load with ``np.load``: ``flux``, the observed flux the
    fit used (normalised); ``model``, the full model (telluric × continuum, × star if
    enabled); ``telluric``, the telluric transmission alone; and ``mask``, the pixels
    the likelihood used: each ``(O, P)`` for one exposure, ``(N, O, P)`` for N.
    ``wave`` holds the pixels' wavelengths under the fitted wavelength solution:
    ``(N, O, P)`` when it is fitted per exposure (``wave_per_exposure=True``), else
    ``(O, P)``. Dividing ``flux`` by ``telluric`` removes the tellurics.

The wavelengths of ``best_fit.npz`` are those of
:func:`~enuma.model.forward.corrected_wave`: each pixel's observed wavelength shifted
by the fitted wave-shift polynomial (``wave_coeffs``, in pixels) times the pixel's
width, the grid the model is resampled onto. The observed grid itself is
``data.wave``.


Diagnostic plots
****************

``result.plot(output_dir)`` writes a set of PDFs. The figures below come from
fits of the example data: the CRIRES+ spectrum of :example:`quick_start.py` for a
single exposure, and the KELT-9 night of :example:`fit_kelt9_timeseries.py` for a
time series (here with the O2 column fitted per exposure).

Single exposure fit
-------------------

**fit_results.png**: the spectrum and residuals of every order. The flux panels
overlay the observation, the full model, the telluric transmission, the fitted
continuum, and the observation - model residuals.

.. figure:: _static/plots/fit_results.png
   :width: 100%
   :alt: Observed and model spectra with residuals for several CRIRES+ orders.

**fit_results_profiles.png**: the initial (dashed) and fitted (solid)
VMR and temperature profiles versus altitude.

.. figure:: _static/plots/fit_results_profiles.png
   :width: 75%
   :alt: Initial and fitted VMR and temperature profiles.

**fit_instrument.png**: the fitted resolving power R and the wavelength
shift (in pixels) across each order. A smooth, consistent R across orders and
sub-pixel shifts are expected; large excursions usually come from orders with
few lines.

.. figure:: _static/plots/fit_instrument.png
   :width: 75%
   :alt: Fitted resolving power and wavelength shift per order.

**fit_residuals_diagnostic.png**: the RMS of the relative residuals
(observed / model − 1) binned by model flux, from deep lines on the left to the
continuum on the right. The dashed line is the photon-noise scaling
∝ F\ :sup:`−1/2`, anchored at the continuum. Residuals following it mean the fit
is noise-limited. A uniform excess at all depths points to noise, continuum or
wavelength-solution errors. Pass ``result.plot(out,
comparison_fits="other_model.fits")`` to compare against another model (e.g. molecfit)
as the black curve.

.. figure:: _static/plots/fit_residuals_diagnostic.png
   :width: 50%
   :alt: Residual RMS versus model flux.

**fit_loss_history.png**: the loss above its final value at every iteration, on a
log scale. It falls at every iteration; the fit log says whether the fit
converged or stopped at ``max_iterations``.

.. figure:: _static/plots/fit_loss_history.png
   :width: 60%
   :alt: Loss versus iteration.

**fit_param_convergence.png**: one panel per fitted parameter group, one line
per component. Converged components have flat tails. A component that keeps
drifting (e.g. the wavelength zero point of a line-poor order) is poorly
constrained; consider pinning it or reducing the polynomial degree.

.. figure:: _static/plots/fit_param_convergence.png
   :width: 100%
   :alt: Parameter traces versus iteration.

Time series fit
---------------

**residuals.png**: for each order, an image of the residuals with exposures
on the vertical axis and wavelength on the horizontal axis. Each pixel shows
the observed / model ratio over the night. 

.. figure:: _static/plots/series_residuals.jpg
   :width: 70%
   :alt: Residual images per order, exposure versus wavelength.

**residuals_std.png**: the standard deviation of those residuals over the
night, versus wavelength.

.. figure:: _static/plots/series_residuals_std.png
   :width: 100%
   :alt: Standard deviation of the residuals over the night versus wavelength.

**profiles.png**: top, the fitted temperature and H2O profiles of every
exposure (coloured by time) with the reference (dashed). Bottom, the deviation
from the reference (ΔT/T in %, H2O in dex) as altitude × time maps, up to the
GP cut-off altitude.

.. figure:: _static/plots/series_profiles.jpg
   :width: 100%
   :alt: Temperature and H2O profiles and their deviations versus time.

**parameters.png**: key parameters versus time. The panels show the dry-species
column scale factors, a water-vapour proxy (mean H2O dex offset in the sensitive
layers) and a temperature proxy (mean ΔT/T), with airmass overlaid (dotted).

.. figure:: _static/plots/series_parameters.jpg
   :width: 100%
   :alt: Dry-species columns, H2O and temperature proxies versus time.

