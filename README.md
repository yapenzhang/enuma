# enuma

*enuma* is a JAX-based forward model and fitter for telluric transmission in
high-resolution spectra. The forward model compute the line-by-line transmission spectrum 
through a layered atmosphere with flexible temperature and mixing ratio profiles informed by meterological data. 
The model is end-to-end differentiable; it is fitted to the maximum a posteriori by a Levenberg-Marquardt iteration.

The package contains mostly AI-generated code.

## Install

```bash
git clone https://github.com/yapenzhang/enuma
cd enuma
pip install -e .
```

Precomputed opacity files can be downloaded from [KEEPER](https://keeper.mpdl.mpg.de/d/923d6a75180046e68e6e/)
and placed in ``data/opacities/<species>.hdf5`` (e.g. ``h2o.hdf5``, ``co2.hdf5``, …). 

### GPU Support

To run the model on a GPU, you must manually install the CUDA-enabled version of JAX corresponding to your system's CUDA version (e.g., CUDA 13):

```bash
pip install -U "jax[cuda13]"
```


## Quick start

```python
from enuma import FitConfig, fit_spectrum, load_fits_spectra

data = load_fits_spectra("zetCMa.fits", wave_range=(2050, 2500),
                         observatory="paranal")   # required: an astropy site name

fc = FitConfig(
    species=("h2o", "co2", "ch4", "co", "n2o"),
    fit_species=("h2o", "co2", "ch4", "co"),  # fit columns of these only
)

# writes model_params.pkl, best_fit.npz and the diagnostic plots into fit_out/
result = fit_spectrum(data, fc, output_dir="fit_out")
```

The best fit is saved to `model_params.pkl` and the best-fit spectrum to
`best_fit.npz` (the observed flux, the model and the telluric transmission alone),
the same two files as for N exposures. Without `output_dir`, nothing is written.
In a new session, `load_model_params` gives the fit's `FitResult` back from
`model_params.pkl` and the data it was fitted to, loaded the same way:

```python
from enuma import load_fits_spectra, load_model_params

data = load_fits_spectra("zetCMa.fits", wave_range=(2050, 2500), observatory="paranal")
result = load_model_params("fit_out/model_params.pkl", data)
result.plot("replot")
```

To correct a science target with the fit of a telluric standard star, evaluate the
fitted telluric model at the science airmasses, optionally with the water vapour
scaled to a given integrated water vapour (IWV, mm):

```python
from enuma import telluric_at_airmass

# telluric transmission only (no continuum or star), shape (2, O, P)
transmission = telluric_at_airmass(result, [1.15, 1.32], iwv_mm=2.1)
```

See [`examples/quick_start.py`](examples/quick_start.py) for a worked example. To fit a
whole night of exposures jointly, use `fit_timeseries`; see
[`examples/fit_kelt9_timeseries.py`](examples/fit_kelt9_timeseries.py) and the
documentation.

## CLI

The package ships a small `argparse`-based CLI for running.

```bash
# Run a fit and write model_params.pkl + best_fit.npz + the diagnostic PDFs.
python -m enuma fit zetCMa.fits \
    --observatory paranal \
    --species h2o,co2,ch4,co \
    --fit-species h2o,co2,ch4 \
    --out-dir ./fit_out

# Regenerate the plots from a saved best fit.
python -m enuma plot zetCMa.fits --observatory paranal --params fit_out/model_params.pkl --out-dir ./fit_out
```

A YAML config mirrors `FitConfig` field-for-field, plus the `Observation` fields
(`observatory`, `airmass`, ...), which add to or override the FITS header; CLI flags
override the YAML:

```yaml
# config.yaml
species: ["h2o", "co2", "ch4"]
fit_species: ["h2o", "co2"]
observatory: paranal
airmass: 1.4              # override a missing header value
```

```bash
python -m enuma fit zetCMa.fits --config config.yaml --out-dir ./fit_out
```

<!-- Verbosity: `-v` for INFO, `-vv` for DEBUG (default WARNING). Add `--device gpu`
to force GPU. The package computes in float64, the opacity grids in float32. -->
<!-- 
## What `FitConfig` controls

| Field | Meaning |
|---|---|
| `species` | All species included in the forward model (must have opacity files). |
| `fit_species` | Subset of `species` whose columns are FREE during the fit; others held at the reference VMR. `None` = fit all. |
| `fit_temperature` / `fit_resolution` / `fit_wave_solution` / `fit_continuum` | Boolean toggles for each parameter group. `False` pins at initial value. |
| `n_resolution_coeffs` / `n_wave_coeffs` | Polynomial degrees + 1. |
| `continuum_n_nodes` | Number of B-spline nodes per order. |
| `lsf_profile` / `lsf_voigt_gamma_ratio` | Instrument profile: `"gaussian"` or `"voigt"`; Voigt Lorentzian HWHM is `ratio × sigma_pix`. |
| `n_layers`, `*_gp_*`, `obs_alt_m`, … | Atmosphere / GP-prior hyperparameters. |
| `max_iterations`, `convergence_tol`, `saturation_mask_threshold` | Optimiser / data-prep settings. |

Pinned parameters are substituted as constants inside the NumPyro model, so they
neither appear in the AutoDelta latent space nor drift during the fit. -->

