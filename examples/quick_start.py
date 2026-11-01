"""End-to-end single-exposure telluric fit on a CRIRES+ standard-star spectrum.

The canonical smoke run of the high-level ``fit_spectrum`` API: load the FITS,
build a ``FitConfig``, run the fit, and write the standard diagnostic PDFs plus
the best-fit JSON/TXT into an output directory. 
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from enuma import FitConfig, enable_compilation_cache, fit_spectrum, load_fits_spectra
from enuma.cli import _setup_logging

_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "tests"

# import enuma
# enuma.set_device("cpu")
# enuma.set_num_threads(1)

def main() -> int:
    _setup_logging(1)
    enable_compilation_cache()      # later runs load the compiled programs instead of compiling them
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
    )
    result = fit_spectrum(
        data, fit_config,
        save_params_json_path=str(out / "best_fit.json"),
        save_spectrum_txt_path=str(out / "best_fit.txt"),
    )
    result.plot(str(out))
    print(f"final ELBO loss = {result.losses[-1]:.1f}; outputs written to {out.resolve()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
