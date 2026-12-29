"""Fits of simulated spectra with a known answer, on small opacity grids written here.

They need no downloads, no opacity grids and no observed spectra: run them with ``pytest tests``,
or as ``python test_synthetic.py [part of a test's name]``.
"""

import atexit
import dataclasses
import functools
import json
import logging
import os
import pathlib
import shutil
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")

import h5py
import jax.numpy as jnp
import numpy as np
from scipy.special import voigt_profile

import enuma
from enuma import (FitConfig, LogNormal, ObsMetaData, Priors, Spectra, TemplatePrior,
                   fit_nights, fit_spectrum, fit_timeseries, load_fit, model_flux, save_fit,
                   setup_model, telluric_at_airmass, telluric_flux)
from enuma.inference.files import _write
from enuma.inference.information import best_fit_information
from enuma.inference.sites import partition_sites
from enuma.model.atmosphere import zenith_iwv_mm
from enuma.model.forward import integrated_water_vapour, layer_properties
from enuma.state import sites_to_params

SNR, CO2_DEX, R, SHIFT_PIX = 300, 0.02, 70_000, 0.4             # the truth of the simulated spectra
WAVE = np.stack([np.linspace(2185, 2193, 700), np.linspace(2205, 2213, 700)])         # nm


def _folder() -> pathlib.Path:
    """A new folder, removed at the end."""
    folder = pathlib.Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _write_grid(path, seed, n_lines, strength):
    """An opacity grid in the package's format: Voigt lines at random places, of a width that
    grows with the pressure and a strength with a Boltzmann factor."""
    rng = np.random.default_rng(seed)
    wave = np.exp(np.arange(np.log(2150.0), np.log(2260.0), 1e-6))                    # nm
    pressure, temperature = np.logspace(0, 5, 11), np.linspace(185, 305, 9)           # Pa, K
    nu, nu0 = 1e7 / wave, rng.uniform(1e7 / 2235, 1e7 / 2175, n_lines)                # cm⁻¹
    s0, e_low = strength * 10 ** rng.uniform(-1.5, 0, n_lines), rng.uniform(0, 1500, n_lines)
    xsec = np.full((wave.size, pressure.size, temperature.size), 1e-40)
    for k in range(n_lines):
        near = np.abs(nu - nu0[k]) < 10
        for j, t in enumerate(temperature):
            s = s0[k] * np.exp(-1.4388 * e_low[k] * (1 / t - 1 / 296))
            sigma = nu0[k] * 3.6e-7 * np.sqrt(t / 18) / np.sqrt(2 * np.log(2))
            for i, p in enumerate(pressure):
                gamma = 0.07 * p / 101325 * (296 / t) ** 0.7
                xsec[near, i, j] += s * voigt_profile(nu[near] - nu0[k], sigma, gamma) * 1e-4
    with h5py.File(path, "w") as f:
        f["P"], f["T"], f["wave"], f["log10(xsec)"] = (pressure, temperature, wave * 1e-9,
                                                       np.log10(xsec))


@functools.cache
def _config() -> FitConfig:
    enuma.set_log_level("WARNING")
    folder = _folder()
    _write_grid(folder / "h2o.hdf5", 1, 25, 3e-23)
    _write_grid(folder / "co2.hdf5", 2, 25, 6e-24)
    return FitConfig(species=("h2o", "co2"), reference_profile_source="mipas",
                     opacity_dir=str(folder), priors=Priors(resolution=LogNormal(80_000)))


@functools.cache
def _night_config() -> FitConfig:
    return dataclasses.replace(_config(), dry_vmr_per_exposure=False,
                               temperature_per_exposure=False)


def _simulate(fit_config: FitConfig, n_exp: int = 0, star: bool = False,
              wave: np.ndarray = WAVE) -> Spectra:
    """Noisy spectra of the model with CO2 up by CO2_DEX, a resolving power R, every order
    shifted by SHIFT_PIX pixels and ten bad pixels in each, which the mask names: one exposure,
    or a night of ``n_exp``, of a ``star`` with lines 40 % deep if asked."""
    shape = ((n_exp,) if n_exp else ()) + wave.shape
    meta = ObsMetaData(
        observatory=(-24.6, -70.4, 2635.0),              # no pointing: the airmass is made up
        airmass=np.linspace(1.1, 1.9, n_exp) if n_exp else 1.3,
        mjd=60000.0 + np.arange(n_exp) / 48 if n_exp else 60000.0,
        baryrv=np.linspace(-15, 15, n_exp) if n_exp else 0.0)
    data = Spectra(wave=wave, flux=np.ones(shape), err=np.full(shape, 1 / SNR), meta=meta)
    ctx, config = setup_model(data, fit_config)
    fixed, free = partition_sites(ctx, config, fit_config)
    sites = {**fixed, **free}
    sites["dry_vmr_co2"] = jnp.full_like(sites["dry_vmr_co2"], CO2_DEX)
    sites["resolution_level"] = jnp.full_like(sites["resolution_level"], np.log(R / 1e5))
    sites["wave_coeffs"] = sites["wave_coeffs"].at[..., 0].set(SHIFT_PIX)
    if star:
        lines = sum(np.exp(-0.5 * ((np.asarray(ctx.model_wave) - c) / 0.03) ** 2)
                    for c in np.arange(2184, 2215, 0.9))
        ctx = ctx._replace(stellar_template=jnp.asarray(1 - 0.4 * lines))
        config = config._replace(stellar_enabled=True, stellar_rot_half_width=0)
    flux = np.asarray(model_flux(sites_to_params(sites), ctx, config))
    flux = flux + np.random.default_rng(n_exp).normal(0, 1 / SNR, shape)
    mask = np.ones(shape, bool)
    flux[..., 300:310], mask[..., 300:310] = 0.5, False
    return dataclasses.replace(data, flux=flux, mask=mask)


@functools.cache
def _one_exposure():
    data, folder = _simulate(_config()), _folder()
    return data, fit_spectrum(data, _config(), output_dir=folder), folder


@functools.cache
def _night():
    data, folder = _simulate(_night_config(), 4), _folder()
    return data, fit_timeseries(data, _night_config(), output_dir=folder), folder


def _check_co2(result):
    co2 = float(np.ravel(result.params.dry_vmr_scalars["co2"])[0])
    sigma = float(np.ravel(result.profile_info.dry_sigma_dex["co2"])[0])
    assert abs(co2 - CO2_DEX) < 4 * sigma, f"CO2 {co2:+.4f} ± {sigma:.4f} dex, true {CO2_DEX:+}"


def _check_truth(result):
    """The fit finds the truth within its errors, and leaves residuals like the noise."""
    x = result.params
    _check_co2(result)
    r0 = 1e5 * np.exp(float(np.ravel(x.resolution_level)[0]))
    assert abs(r0 / R - 1) < 0.04, f"R₀ {r0:,.0f}, true {R:,}"                      # σ is 0.01
    shift = np.asarray(x.wave_coeffs)[..., 0]
    assert np.abs(shift - SHIFT_PIX).max() < 0.05, f"shift {shift} pixels, true {SHIFT_PIX}"
    assert 0.9 < result.reduced_chi2()[0] < 1.1


def test_one_exposure():
    result = _one_exposure()[1]
    _check_truth(result)
    sigma = float(np.ravel(result.profile_info.dry_sigma_dex["co2"])[0])
    assert abs(sigma / 0.0130 - 1) < 0.1, sigma       # of the full covariance, every layer free


def test_night():
    data, result, _ = _night()
    _check_truth(result)
    depth = 1 - data.flux.mean(axis=(1, 2))
    assert np.all(np.diff(depth) > 0.003), f"the lines do not deepen with the airmass: {depth}"


def test_corrected_spectra():
    """The corrected spectra have the level and the unit of the input, their errors are its
    noise, and N exposures come out the same."""
    data, result, _ = _one_exposure()
    unit = 3e-14
    scaled = fit_spectrum(dataclasses.replace(data, flux=unit * data.flux, err=unit * data.err),
                          _config())
    for fit, level in ((result, 1.0), (scaled, unit), (_night()[1], 1.0)):
        c = fit.corrected()
        assert c.wave.shape == c.flux.shape == c.err.shape == c.mask.shape == c.telluric.shape
        assert not c.mask[..., 300:310].any() and not c.mask[c.telluric < 0.3].any()
        pull = ((c.flux - level) / c.err)[c.mask]
        assert abs(pull.mean()) < 0.15 and abs(pull.std() - 1) < 0.1, (pull.mean(), pull.std())
        shift = (c.wave - WAVE) / np.gradient(WAVE, axis=-1)
        assert np.abs(shift - SHIFT_PIX).max() < 0.2, "not on the fitted wavelengths"
        flat = fit.corrected(divide_by="model", min_transmission=0.5)
        assert abs(flat.flux[flat.mask].mean() - 1) < 0.001
        assert np.array_equal(flat.mask, c.mask & (c.telluric >= 0.5))


def test_companion():
    """Another object in the slit, on other pixels than the star fitted."""
    data, result, _ = _one_exposure()
    own = result.corrected()
    same = result.corrected(dataclasses.replace(data, flux=1e-3 * data.flux, err=1e-3 * data.err))
    assert np.array_equal(same.telluric, own.telluric) and np.array_equal(same.wave, own.wave)
    assert np.allclose(1e3 * same.flux, own.flux, rtol=1e-12, equal_nan=True)
    # Half a pixel away, and without the first 150 pixels of every order.
    step = np.gradient(WAVE, axis=-1)
    wave = (WAVE + 0.5 * step)[:, 150:]
    other = _simulate(_config(), wave=wave)
    c = result.corrected(other)
    pull = ((c.flux - 1) / c.err)[c.mask]
    assert abs(pull.mean()) < 0.15 and abs(pull.std() - 1) < 0.1, (pull.mean(), pull.std())
    assert np.allclose(c.wave, own.wave[:, 150:] + 0.5 * step[:, 150:], atol=1e-5)
    # A shift that varies along the order belongs to the detector, not to the pixels given.
    bent = result._replace(params=result.params._replace(
        wave_coeffs=jnp.tile(jnp.array([0.3, 2.0, -1.0]), (len(WAVE), 1))))
    shift = np.array([np.interp(*o) for o in zip(wave, WAVE, bent.corrected().wave - WAVE)])
    off = np.abs(bent.corrected(other).wave - wave - shift)[:, :-1]   # the last is off the detector
    assert off.max() < 1e-6, off.max()
    exposures = _night()[1].corrected(_simulate(_night_config(), 4, wave=wave))
    pull = ((exposures.flux - 1) / exposures.err)[exposures.mask]
    assert abs(pull.std() - 1) < 0.1, pull.std()
    later = dataclasses.replace(other, meta=dataclasses.replace(other.meta, airmass=1.6))
    try:
        result.corrected(later)
    except ValueError as error:
        assert "airmass is 1.600, that of the fit 1.300" in str(error), error
    else:
        raise AssertionError("the spectrum of another exposure was corrected")


def test_summary():
    data, result, _ = _one_exposure()
    s = result.summary()
    assert s.converged and s.reduced_chi2 == result.reduced_chi2()[0]
    r0, sigma = s.resolving_power
    assert abs(r0 - R) < 4 * sigma and abs(sigma / 760 - 1) < 0.1, s.resolving_power
    co2, sigma = s.dry_percent["co2"]
    assert abs(co2 - 100 * (10 ** CO2_DEX - 1)) < 4 * sigma
    water, sigma = s.iwv_mm
    assert water == integrated_water_vapour(result.params, result.context)
    # The error of the water from the covariance of the whole state vector, gᵀ Ŝ g, with g the
    # change of the water by a deviation (dex) of each layer.
    info = best_fit_information(result)
    vmr = np.asarray(layer_properties(result.params, result.context)[3]["h2o"])
    g = np.zeros(len(info.KtSeK))
    g[info.spans["h2o_latent"]] = np.log(10) * np.array(
        [zenith_iwv_mm(vmr * one, result.context.p_ref_boundaries) for one in np.eye(vmr.size)])
    half = info.Sa_sqrt.T @ g
    full = half @ np.linalg.solve(
        np.eye(g.size) + info.Sa_sqrt.T @ info.KtSeK @ info.Sa_sqrt, half)
    assert abs(sigma / np.sqrt(full) - 1) < 1e-6, (sigma, np.sqrt(full))
    assert str(s) == str(result) and "water column" in str(s) and len(repr(result)) < 200
    held = fit_spectrum(data, dataclasses.replace(_config(), fit_species=("h2o",),
                                                  fit_resolution=False, max_iterations=0))
    text = str(held)
    assert "NOT CONVERGED" in text and "80,000 (held)" in text and "CO2" not in text, text
    weak = result._replace(profile_info=result.profile_info._replace(dry_sigma_dex={"co2": 0.049}))
    assert weak.summary().unmeasured == ("co2",) and "(not measured)" in str(weak), str(weak)
    night = _night()[1].summary()
    assert night.iwv_mm[0].shape == (4,) and night.iwv_mm[1] > 0 and "[" in str(night)


@functools.cache
def _windowed():
    return fit_spectrum(_one_exposure()[0],
                        dataclasses.replace(_config(), fit_windows=((2184, 2194),)))


@functools.cache
def _voigt():
    return fit_spectrum(_one_exposure()[0], dataclasses.replace(
        _config(), lsf_profile="voigt", fit_resolution_dispersion=True,
        fit_resolution_curvature=True, fit_resolution_per_order=True))


def _measured_lsf():
    """A fit with a measured LSF, wider than the prior of R would have it, whose file is gone."""
    path, v = _folder() / "lsf.txt", np.linspace(-40, 40, 801)
    np.savetxt(path, np.stack([v, np.exp(-0.5 * (v / (299_792 / 2.355 / R)) ** 2)], axis=1))
    result = fit_spectrum(_one_exposure()[0], dataclasses.replace(
        _config(), lsf_kernel_file=str(path)))
    path.unlink()
    return result


def _equal(a, b) -> bool:
    """Whether two results, or parts of them, hold the same numbers."""
    if isinstance(a, dict):
        return list(a) == list(b) and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(_equal, a, b))
    return a is b or a == b if a is None or isinstance(a, (str, bool)) else np.array_equal(
        a, b, equal_nan=True)


def test_every_fit_comes_back_from_its_file():
    """The file alone gives back the same fit, to correct spectra with and to plot."""
    fits = {"one exposure": _one_exposure()[1], "night": _night()[1], "windowed": _windowed(),
            "voigt": _voigt(), "measured LSF": _measured_lsf(), "learned": _learned_night()}
    for name, fit in fits.items():
        path = _folder() / "fit.npz"
        _write(fit, str(path))
        again = load_fit(path)
        assert again.config == fit.config and again.fit_config == fit.fit_config, name
        for part in ("sites", "losses", "obs_err", "converged", "profile_info", "scalar_sigma",
                     "stellar", "free_sites", "obs_mask"):
            assert _equal(getattr(again, part), getattr(fit, part)), (name, part)
        assert _equal(again.corrected(), fit.corrected()) and str(again) == str(fit), name
        assert _equal(again.corrected(divide_by="model"), fit.corrected(divide_by="model")), name
        file = np.load(path)
        assert np.array_equal(file["corrected"], fit.corrected().flux, equal_nan=True), name
        assert json.loads(str(file["info"]))["summary"] == str(fit), name
        if fit.config.n_exp:
            again.plot(path.parent)
            assert any(path.parent.glob("*.p[dn][fg]")), name


def test_output_files():
    for _, _, folder in (_one_exposure(), _night()):
        assert (folder / "fit.npz").exists() and any(folder.glob("*.p[dn][fg]"))
    # A run that stops while it writes leaves the earlier file as it is.
    _, result, folder = _one_exposure()
    before = (folder / "fit.npz").read_bytes()
    savez = np.savez

    def stopped(file, **arrays):
        file.write(b"a part")
        raise KeyboardInterrupt

    np.savez = stopped
    try:
        save_fit(result, folder)
    except KeyboardInterrupt:
        pass
    finally:
        np.savez = savez
    assert (folder / "fit.npz").read_bytes() == before and not any(folder.glob("*.part"))


def test_other_airmass():
    data, result, _ = _one_exposure()
    low, high = telluric_at_airmass(result, [1.1, 1.7])
    own = np.asarray(telluric_flux(result.params, result.context, result.config))
    assert np.all(high <= low + 1e-6) and high.min() < low.min() - 0.01
    assert np.all(own <= low + 1e-6) and np.all(high <= own + 1e-6)         # airmass 1.3
    drier = telluric_at_airmass(result, 1.3, iwv_mm=0.5)
    wetter = telluric_at_airmass(result, 1.3, iwv_mm=5.0)
    assert np.all(wetter <= drier + 1e-6) and wetter.min() < drier.min()
    ctx = result.context
    h2o = ctx.vmr_ref_centers["h2o"] * 5.0 / integrated_water_vapour(result.params, ctx)
    ctx = ctx._replace(vmr_ref_centers={**ctx.vmr_ref_centers, "h2o": h2o})
    assert np.allclose(wetter, telluric_flux(result.params, ctx, result.config), atol=1e-6)


def test_other_airmass_warns_without_the_water():
    records, handler = [], logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logging.getLogger("enuma").addHandler(handler)
    try:
        telluric_at_airmass(_one_exposure()[1], 1.3, iwv_mm=2.0)
        assert not records, records
        telluric_at_airmass(_one_exposure()[1], 1.3)
        assert len(records) == 1 and "iwv_mm" in records[0], records
    finally:
        logging.getLogger("enuma").removeHandler(handler)


def test_prior_holds_its_site():
    """A prior narrower than what the spectrum measures keeps its site."""
    result = fit_spectrum(_one_exposure()[0], dataclasses.replace(
        _config(), priors=Priors(resolution=LogNormal(60_000, 0.001))))
    assert abs(1e5 * np.exp(float(result.params.resolution_level)) / 60_000 - 1) < 0.005


def test_windowed_fit():
    result = _windowed()
    _check_co2(result)                                                       # from the window
    assert 0.9 < result.reduced_chi2()[0] < 1.1                              # of both orders


def test_voigt_and_free_resolution_terms():
    result = _voigt()
    assert 0.9 < result.reduced_chi2()[0] < 1.1
    assert set(result.scalar_sigma) == {"resolution_level", "resolution_dispersion",
                                        "resolution_curvature", "ln_lsf_gamma_ratio"}


def _learned(rounds: int) -> FitConfig:
    return dataclasses.replace(
        _night_config(), stellar_model="gp", stellar_em_iterations=rounds,
        priors=dataclasses.replace(_config().priors,
                                   stellar_template=TemplatePrior(reference="flat")))


@functools.cache
def _learned_night():
    return fit_nights([_simulate(_night_config(), 4, star=True)], _learned(1),
                      initial=[_night()[1]]).nights[0]


def test_learned_template():
    result = _learned_night()
    _check_co2(result)
    assert result.stellar is not None and 0.5 < result.reduced_chi2()[0] < 1.2


def test_two_nights():
    nights = [_simulate(_night_config(), n) for n in (3, 4)]
    result = fit_nights(nights, _learned(1))
    assert len(result.nights) == 2
    for night in result.nights:
        assert 0.9 < night.reduced_chi2()[0] < 1.1, night.reduced_chi2()


if __name__ == "__main__":
    import time
    import traceback
    failed = 0
    for name, test in [(n, t) for n, t in list(globals().items()) if n.startswith("test_")]:
        if any(part in name for part in sys.argv[1:] or [""]):
            t0 = time.time()
            try:
                test()
                print(f"{time.time() - t0:6.1f} s  ok      {name}")
            except Exception:
                failed += 1
                print(f"{time.time() - t0:6.1f} s  FAILED  {name}\n{traceback.format_exc()}")
    raise SystemExit(failed)
