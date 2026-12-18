"""The differentiable forward model and its construction.

``forward`` evaluates the radiative transfer + instrument model (incl. the LSF
convolution); ``setup`` assembles the precomputed ``ModelContext`` /
``ModelConfig`` it consumes; ``voigt``/``stellar`` are the Voigt-profile and
stellar building blocks; ``opacity`` and ``profile`` load the reference data
(opacity grids, atmosphere) the setup consumes. ``lines`` tabulates the lines of the
line list behind the opacity grids, once, and adds their corrections of strength, width
and shift to the optical depth.
"""
