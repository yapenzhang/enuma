"""End-to-end single-exposure telluric fit on a CRIRES+ standard-star spectrum.

The canonical smoke run of the high-level ``fit_spectrum`` API: load the FITS,
build a ``FitConfig``, run the fit, and write the standard diagnostic PNGs plus
the best fit (model_params.pkl) and spectrum (best_fit.npz) into an output directory.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from enuma import FitConfig, LogNormal, Priors, fit_spectrum, load_fits_spectra

_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "tests"


def main() -> int:
    out = pathlib.Path("bench_fit_out")
    out.mkdir(parents=True, exist_ok=True)

    data = load_fits_spectra(str(_DATA_DIR / "zetCMa_PRIMARY_CRIRES_SPEC1D.fits"),
                             observatory="paranal", 
                             wave_range=(2050, 2500)
                             )
    fit_config = FitConfig(
        fit_species=("h2o", "co2", "n2o", "ch4", "co"),
        reference_profile_source="gdas",
        fit_temperature=True,
        fit_wave_solution=True,
        priors=Priors(resolution=LogNormal(60_000)),  # prior median of R
        fit_line_strengths=True,
        fit_line_widths=True,
        # lsf_profile="tophat",
    )
    result = fit_spectrum(
        data, fit_config,
        output_dir=str(out)
    )

    print(f"outputs written to {out.resolve()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
