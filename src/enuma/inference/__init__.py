"""The fits and what they measure, by module:

- ``fit``: the fits of a spectrum, of a night and of several nights;
- ``result``: their results, with the spectra corrected for the tellurics;
- ``summary``: the best fit in physical units with its errors;
- ``files``: the file of a fit, written and read;
- ``sites``: the registry of the parameters a fit can free, with their Normal priors;
- ``optimizer``: the Levenberg-Marquardt MAP fit;
- ``information``: the Jacobian ``K`` and the information ``Kᵀ S_ε⁻¹ K`` about a fit;
- ``profile_modes``: the modes of the T and H2O profiles that the data measure;
- ``lines``: the line corrections that the data measure;
- ``stellar``: the learned stellar template;
- ``banded``: the block-tridiagonal linear algebra the template is solved with.
"""
