"""Physical constants and unit conversions; each comment gives the unit."""

__all__ = [
    "K_B",
    "G_EARTH",
    "AMU",
    "C_CGS",
    "C2",
    "ATM",
    "M_DRY_AIR",
    "M_H2O",
    "M_O3",
    "MMW_DRY_AIR",
    "MMW_H2O",
    "C_KMS",
    "FWHM_PER_SIGMA",
    "R_UNIT",
    "ZERO_CELSIUS_K",
    "METRES_PER_KM",
    "CM_PER_KM",
    "NM_PER_CM",
    "PA_PER_HPA",
    "BA_PER_PA",
    "LOG10_PPMV_PER_VMR",
]

#: Boltzmann constant (erg/K).
K_B = 1.380649e-16
#: Standard gravity (cm/s²).
G_EARTH = 980.665
#: Atomic mass unit (g).
AMU = 1.66053906660e-24
#: Speed of light (cm/s).
C_CGS = 2.99792458e10
#: Second radiation constant hc/k (cm K).
C2 = 1.4387768775039338
#: Standard atmosphere (Pa).
ATM = 101325.0

#: Mean molar mass of dry air (g/mol).
M_DRY_AIR = 28.9647
#: Molar mass of water vapour (g/mol).
M_H2O = 18.01528
#: Molar mass of ozone, ¹⁶O₃ (g/mol).
M_O3 = 47.984745

#: Mean mass of a dry-air molecule (g).
MMW_DRY_AIR = M_DRY_AIR * AMU
#: Mass of a water-vapour molecule (g).
MMW_H2O = M_H2O * AMU

#: Speed of light (km/s).
C_KMS = 299792.458
#: FWHM of a Gaussian in units of its σ, 2√(2 ln 2) (dimensionless).
FWHM_PER_SIGMA = 2.35482
#: Unit of the resolving power (dimensionless); ``resolution_level`` is ln(R₀ / R_UNIT).
R_UNIT = 1e5
#: 0 °C in kelvin (K).
ZERO_CELSIUS_K = 273.15
#: Metres in a kilometre (m/km).
METRES_PER_KM = 1000.0
#: Centimetres in a kilometre (cm/km).
CM_PER_KM = 1e5
#: Nanometres in a centimetre (nm/cm), so λ (nm) = NM_PER_CM / ν (cm⁻¹).
NM_PER_CM = 1e7
#: Pascals in a hectopascal (Pa/hPa).
PA_PER_HPA = 100.0
#: Baryes (dyn/cm²) in a pascal (Ba/Pa).
BA_PER_PA = 10.0
#: log10 of the parts per million by volume in a unit volume mixing ratio (dex).
LOG10_PPMV_PER_VMR = 6.0
