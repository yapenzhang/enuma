# enuma

*enuma* is a JAX-based forward model and fitter for telluric transmission in
high-resolution spectra. The forward model computes the line-by-line transmission spectrum 
through a layered atmosphere with flexible temperature and mixing ratio profiles informed by meteorological data. 
The model is end-to-end differentiable; it is fitted to the maximum a posteriori by a Levenberg-Marquardt iteration.
The detailed documentation can be found at this [link](https://enuma.readthedocs.io).

The package contains mostly AI-generated code, but has been reviewed by a human.

## Install

```bash
git clone https://github.com/yapenzhang/enuma
cd enuma
pip install -e .
```

Precomputed opacity files can be downloaded from [KEEPER](https://keeper.mpdl.mpg.de/d/923d6a75180046e68e6e/)
and placed in ``data/opacities/<species>.hdf5`` (e.g. ``h2o.hdf5``, ``co2.hdf5``, …). 

### GPU Support

To run the model on a GPU, manually install the CUDA-enabled version of JAX corresponding to the system's CUDA version (e.g., CUDA 13):

```bash
pip install -U "jax[cuda13]"
```


## Quick start

See [`examples/quick_start.py`](examples/quick_start.py) for a worked example. 

```python
from enuma import FitConfig, fit_spectrum, load_fits_spectra

data = load_fits_spectra("input_spectrum.fits", wave_range=(2050, 2500), observatory="paranal")

fc = FitConfig(
    species=("h2o", "co2", "ch4", "co", "n2o"),
    fit_species=("h2o", "co2", "ch4"),
)

result = fit_spectrum(data, fc, output_dir="fit_out")
```

`print(result)` shows the best fit with its errors, and `result.corrected()` gives the
spectrum with the telluric absorption divided out:

```python
spec = result.corrected()      # spec.wave, spec.flux, spec.err, spec.mask, spec.telluric
```

The model parameters and the best-fit spectrum are saved to `fit.npz`, including the 
corrected spectrum, the (corrected) wavelength solution, the observed 
flux, the full model, the telluric transmission alone, and the mask used in the fit. 
`load_fit` can load the `fit.npz` and return `FitResult`:

```python
from enuma import load_fit

result = load_fit("fit_out/fit.npz")
```

To correct a science target with the fit of a telluric standard star, evaluate the
fitted telluric model at the science airmasses, optionally with the water vapour
scaled to a given integrated water vapour (IWV):

```python
from enuma import telluric_at_airmass

transmission = telluric_at_airmass(result, [1.15, 1.32], iwv_mm=2.1)
```
