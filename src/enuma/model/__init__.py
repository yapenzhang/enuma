"""The differentiable forward model and its construction.

``forward`` evaluates the radiative transfer + instrument model (incl. the LSF
convolution); ``setup`` assembles the precomputed ``ModelContext`` /
``ModelConfig`` it consumes; ``voigt``/``stellar`` are the Voigt-profile and
stellar building blocks; ``opacity`` and ``profile`` load the reference data
(opacity grids, atmosphere) the setup consumes. ``lines`` tabulates the lines of the
line list behind the opacity grids, once, and adds their corrections of strength, width
and shift to the optical depth.
"""

from enuma.model.forward import (
    LSF_PROFILE_CHOICES,
    apply_custom_lsf,
    apply_variable_lsf,
    forward_model,
    forward_model_batched,
    get_layer_properties,
    integrated_water_vapour,
    corrected_wave,
    instrument_coeffs,
    legendre_polyval,
    telluric_at_airmass,
    telluric_only,
)
from enuma.model.lines import LineTables, build_line_table, check_species, line_optical_depth
from enuma.model.opacity import OpacityGridInfo, get_opacities, load_pyrox_opacity
from enuma.model.profile import (
    GP_KERNEL_CHOICES,
    REFERENCE_PROFILE_CHOICES,
    fetch_gdas_profile,
    get_standard_atmosphere,
)
from enuma.model.setup import setup_model
from enuma.model.stellar import (
    STELLAR_GRID_CHOICES,
    apply_stellar,
    build_stellar_template,
    fetch_phoenix_spectrum,
    normalize_template,
)
from enuma.model.voigt import voigt_profile

__all__ = [
    "forward_model",
    "forward_model_batched",
    "get_layer_properties",
    "integrated_water_vapour",
    "telluric_only",
    "telluric_at_airmass",
    "instrument_coeffs",
    "corrected_wave",
    "legendre_polyval",
    "LSF_PROFILE_CHOICES",
    "apply_custom_lsf",
    "apply_variable_lsf",
    "build_line_table",
    "check_species",
    "LineTables",
    "line_optical_depth",
    "OpacityGridInfo",
    "get_opacities",
    "load_pyrox_opacity",
    "REFERENCE_PROFILE_CHOICES",
    "fetch_gdas_profile",
    "get_standard_atmosphere",
    "GP_KERNEL_CHOICES",
    "setup_model",
    "STELLAR_GRID_CHOICES",
    "apply_stellar",
    "build_stellar_template",
    "fetch_phoenix_spectrum",
    "normalize_template",
    "voigt_profile",
]
