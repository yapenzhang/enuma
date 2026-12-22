"""The differentiable forward model and its setup, by module:

- ``setup``: the context and the configuration of the model, from the spectra and a FitConfig;
- ``forward``: the layers, their optical depth, the transmission and the modelled flux;
- ``instrument``: the LSF, the resolving power, the wavelength solution and the rebinning;
- ``opacity``: the cross-section grids and their interpolation in pressure and temperature;
- ``atmosphere``: the reference atmosphere, about which the fit perturbs the profiles;
- ``gdas``: the GDAS analysis columns, downloaded and cached;
- ``stellar``: the PHOENIX-NewEra template, its rotation and its Doppler shift;
- ``lines``: the lines a fit corrects and the optical depth their corrections add;
- ``linelist``: the offline build of the line tables that ``lines`` reads;
- ``voigt``: the Voigt profile.
"""
