"""Wrong inputs stop with a message that says what is wrong, and the LSF is right (no fit, no
downloads).

Run them with ``pytest tests``, or as ``python test_inputs.py``.
"""

import contextlib
import dataclasses
import io
import logging
import pathlib
import pickle
import tempfile

import numpy as np
from astropy.io import fits

import enuma
from enuma import (FitConfig, LogNormal, ObsMetaData, Priors, Spectra, load_fit,
                   load_fits_spectra, prepare_spectra)

enuma.set_log_level("ERROR")


def _raises(kind, text, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except kind as exc:
        assert text in str(exc), f"{exc!r} does not say {text!r}"
    else:
        raise AssertionError(f"no {kind.__name__}")


@contextlib.contextmanager
def _messages(level="INFO"):
    """The messages that reach a handler of the root logger, as a script or pytest sets one."""
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    root, handler = logging.getLogger(), Keep()
    root.addHandler(handler)
    enuma.set_log_level(level)
    try:
        yield records
    finally:
        enuma.set_log_level("ERROR")
        root.removeHandler(handler)


def _spectra(**changes) -> Spectra:
    wave = np.stack([np.linspace(2185, 2193, 100), np.linspace(2205, 2213, 100)])
    fields = {"wave": wave, "flux": np.full(wave.shape, 5.0), "err": np.full(wave.shape, 0.05),
              "meta": ObsMetaData(airmass=1.3, mjd=60000.0), **changes}
    return Spectra(**fields)


def test_flux_in_physical_units():
    data = prepare_spectra(_spectra(flux=np.full((2, 100), 5e-14), err=np.full((2, 100), 5e-16)))
    assert data.mask.all() and abs(data.flux.max() - 1) < 1e-9


def test_no_pixel_left():
    _raises(ValueError, "No pixel is left", prepare_spectra, _spectra(err=np.zeros((2, 100))))
    _raises(ValueError, "No pixel is left", prepare_spectra,
            _spectra(mask=np.zeros((2, 100), bool)))
    from enuma.inference.fit import FitProblem
    saturated = prepare_spectra(_spectra(flux=np.full((2, 100), -5.0)))
    _raises(ValueError, "No pixel is left", FitProblem.build, saturated, FitConfig())


def test_wavelengths():
    good = _spectra().wave
    red_to_blue, missing, zero = good.copy(), good.copy(), good.copy()
    red_to_blue[1] = red_to_blue[1, ::-1]
    missing[0, 5] = np.nan
    zero[1, :3] = 0.0
    _raises(ValueError, "order 1 run from red to blue", prepare_spectra, _spectra(wave=red_to_blue))
    _raises(ValueError, "order 0 are NaN", prepare_spectra, _spectra(wave=missing))
    _raises(ValueError, "order 1 are NaN", prepare_spectra, _spectra(wave=zero))
    joined = good.copy()
    joined[1, 50:] += 1.0
    with _messages("WARNING") as said:
        prepare_spectra(_spectra(wave=joined))
        prepare_spectra(_spectra())
    assert len(said) == 1 and "order 1 jump over a gap" in said[0], said


def test_metadata_ranges():
    for name, wrong in (("airmass", 0.0), ("airmass", np.nan), ("airmass", [1.1, 0.0]),
                        ("iwv_mm", 0.0), ("iwv_mm", -1.0), ("ambient_temp_k", 12.0),
                        ("mjd", 2460000.5), ("baryrv", -25000.0)):
        _raises(ValueError, name, ObsMetaData, **{name: wrong})
    ObsMetaData(airmass=0.9997, iwv_mm=0.2, ambient_temp_k=285.0, mjd=60000.0, baryrv=30.7)
    night = ObsMetaData(airmass=[1.2, 1.3, 1.4], rh_pct=[20, np.nan, 22], iwv_mm=[2, np.nan, 4])
    assert night.median().rh_pct == 21.0 and night.median().iwv_mm == 3.0
    assert night.exposure(1).iwv_mm is None and night.exposure(2).iwv_mm == 4.0


def test_header_and_extensions():
    """What is out of range in a file is left out: one card of a pair, one exposure of a night."""
    card = "HIERARCH ESO TEL "
    header = fits.Header({"MJD-OBS": 60000.0, card + "AIRM START": 1.2, card + "AIRM END": 0.0,
                          card + "AMBI IWV START": 0.0, card + "AMBI IWV END": 3.2})
    data = _spectra()

    def load(shape, **extensions):
        hdus = [fits.PrimaryHDU(header=header), fits.ImageHDU(data.wave, name="WAVE"),
                fits.ImageHDU(np.ones(shape), name="FLUX"),
                fits.ImageHDU(np.full(shape, 0.01), name="FLUX_ERR")]
        hdus += [fits.ImageHDU(np.array(v), name=name) for name, v in extensions.items()]
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "spectra.fits"
            fits.HDUList(hdus).writeto(path)
            loaded = load_fits_spectra(path, observatory=(-24.6, -70.4, 2635.0),
                                       wave_mask_range=[(2186, 2188)])
        left_out = (data.wave >= 2186) & (data.wave <= 2188)
        assert np.array_equal(loaded.mask, np.broadcast_to(~left_out, shape))
        return loaded.meta

    one = load(data.wave.shape)
    assert (one.airmass, one.iwv_mm) == (1.2, 3.2)
    night = load((3, *data.wave.shape), MJD=[6e4, 6e4, 6e4], AIRMASS=[1.1, 1.2, 1.3],
                 IWV_MM=[2.0, 0.0, 4.0])
    assert night.median().iwv_mm == 3.0
    _raises(ValueError, "airmass", load, (3, *data.wave.shape), AIRMASS=[1.1, 0.0, 1.3])


def test_config_ranges():
    for name, wrong in (("z_top_km", 1.0), ("z_top_km", 80_000.0), ("z_sampling_exponent", 0.0),
                        ("lsf_n_chunks", 0), ("saturation_mask_threshold", 5.0)):
        _raises(ValueError, name, FitConfig, **{name: wrong})
    _raises(ValueError, "resolution", Priors, resolution=LogNormal(60))             # R in thousands


def test_kernel_widths_follow_the_priors():
    from enuma.model.setup import lsf_kernel
    from enuma.model.stellar import rotation_half_width
    widths = [lsf_kernel(FitConfig(priors=Priors(resolution=LogNormal(r))), 0.3)[1]
              for r in (100_000, 25_000, 10_000)]
    assert all(w % 2 for w in widths) and widths[0] < widths[1] < widths[2], widths
    assert rotation_half_width(1.0, 0.3) < rotation_half_width(200.0, 0.3)
    assert rotation_half_width(1e9, 0.3) < 4000, "a wide prior of vsini fills the memory"


def test_result_files_of_older_versions():
    with tempfile.TemporaryDirectory() as folder:
        pickled, spectrum = pathlib.Path(folder, "model_params.pkl"), pathlib.Path(folder, "b.npz")
        pickled.write_bytes(pickle.dumps({"params": np.zeros(3)}))
        np.savez(spectrum, wave=np.zeros(3), model=np.zeros(3))
        cut = pathlib.Path(folder, "cut.npz")
        cut.write_bytes(spectrum.read_bytes()[:200])
        for path in (pickled, spectrum, cut):
            _raises(ValueError, "run the fit again", load_fit, path)


def test_spectra_keep_their_unit():
    raw = _spectra(flux=np.full((2, 100), 5e-14), err=np.full((2, 100), 5e-16))
    data = prepare_spectra(raw)
    twice = prepare_spectra(data)                               # as a fit does with prepared ones
    for prepared in (data, twice, data.take_orders([1])):
        assert np.allclose(prepared.flux * prepared.norm, 5e-14, rtol=1e-12, atol=0)
    _raises(ValueError, "norm", dataclasses.replace, data, flux=np.ones((3, 2, 100)),
            err=np.ones((3, 2, 100)), mask=None)


def test_lsf_width_varies_smoothly():
    """Against a convolution with a kernel of its own for every sample."""
    from enuma.model.instrument import apply_variable_lsf
    n, reach = 5000, 50
    x, offset = np.linspace(-1, 1, n), np.arange(-reach, reach + 1)
    sigma = 6 * np.exp(0.2 * x - 0.1 * (1.5 * x ** 2 - 0.5))                            # samples
    flux = 1 - 0.8 * (np.abs(np.arange(n) % 97 - 48) < 4)                          # square lines
    kernels = np.exp(-0.5 * (offset / sigma[:, None]) ** 2)
    kernels /= kernels.sum(axis=1, keepdims=True)
    near = np.lib.stride_tricks.sliding_window_view(np.pad(flux, reach, mode="edge"), offset.size)
    model = apply_variable_lsf(flux, sigma, n_chunks=FitConfig().lsf_n_chunks, shape_ratio=1.0,
                               kernel_width=offset.size, profile="gaussian")
    error = np.abs(np.asarray(model) - (near * kernels).sum(axis=1)).max()
    assert error < 3e-5, error


def test_messages_reach_the_users_log():
    own, = logging.getLogger("enuma").handlers
    printed = io.StringIO()
    stream = own.setStream(printed)
    try:
        with _messages() as said:
            prepare_spectra(_spectra())
    finally:
        own.setStream(stream)
    assert len([m for m in said if "Prepared" in m]) == 1, said
    assert not printed.getvalue(), "printed a second time"


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, test in [(n, t) for n, t in list(globals().items()) if n.startswith("test_")]:
        try:
            test()
            print("ok     ", name)
        except Exception:
            failed += 1
            print("FAILED ", name, "\n", traceback.format_exc())
    raise SystemExit(failed)
