"""End-to-end single-exposure telluric fit on a CRIRES+ standard-star spectrum.

The canonical smoke run of the high-level ``fit_spectrum`` API: load the FITS,
build a ``FitConfig``, run the fit, and write the standard diagnostic PDFs plus
the best fit (model_params.pkl) and spectrum (best_fit.npz) into an output directory.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from enuma import FitConfig, fit_spectrum, load_fits_spectra
from enuma.cli import _setup_logging

_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "tests"

# import enuma
# enuma.set_device("cpu")
# enuma.set_num_threads(1)

def main() -> int:
    _setup_logging(1)
    out = pathlib.Path("bench_fit_out")
    out.mkdir(parents=True, exist_ok=True)

    data = load_fits_spectra(str(_DATA_DIR / "zetCMa_PRIMARY_CRIRES_SPEC1D.fits"),
                             observatory="paranal", wave_range=(2050, 2500))
    fit_config = FitConfig(
        fit_species=("h2o", "co2", "n2o", "ch4", "co"),
        reference_profile_source="gdas",
        fit_temperature=True,
        fit_wave_solution=True,
        resolution=0.6,
        fit_line_strengths=True,
        # fit_line_widths=True,
        # fit_line_shifts=True,
    )
    result = fit_spectrum(
        data, fit_config,
        output_dir=str(out)
    )
    # result.plot()
    print(f"final ELBO loss = {result.losses[-1]:.1f}; outputs written to {out.resolve()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
