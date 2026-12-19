"""The Voigt profile, from the Voigt–Hjerting function of Hui, Armstrong & Wray (1978)."""
import jax.numpy as jnp
from jax import custom_jvp, jit

__all__ = [
    "hjert",
    "voigt_profile",
]

# Hui, Armstrong & Wray (1978, JQSRT 19, 509), p = 6: the Faddeeva function w(z) as one
# rational function P(t)/Q(t) of t = −iz over the whole upper half-plane, coefficients
# highest degree first.
_P = (0.564189583562615, 5.912626209773153, 30.180142196210589, 93.155580458138441,
      181.928533092181549, 214.382388694706425, 122.607931777104326)
_Q = (1.0, 10.479857114260399, 53.992906912940207, 170.354001821091472,
      348.703917719495792, 457.334478783897737, 352.730625110963558, 122.60793177387535)


def _polyval(coefficients, t_re, t_im):
    """``(Re, Im)`` of the polynomial with real ``coefficients``, highest degree first, at
    ``t = t_re + i·t_im``. It divides the polynomial by the real quadratic
    ``(u − t)(u − t̄) = u² − 2 t_re u + |t|²`` and evaluates the linear remainder at ``t``:
    two real multiply-adds per coefficient, where complex Horner takes four (Knuth, TAOCP
    vol. 2, §4.6.4)."""
    r, s = 2.0 * t_re, t_re * t_re + t_im * t_im
    b1, b0 = 0.0, coefficients[0]
    for c in coefficients[1:-1]:
        b1, b0 = b0, c + r * b0 - s * b1
    return coefficients[-1] + t_re * b0 - s * b1, t_im * b0


@jit
def _wofz(x, y):
    """``(Re w, Im w)`` of the Faddeeva function ``w(x + iy)``, ``y ≥ 0``."""
    p_re, p_im = _polyval(_P, y, -x)            # t = y − ix
    q_re, q_im = _polyval(_Q, y, -x)
    # w = P Q̄ / |Q|²; |Q|² overflows beyond |t| ~ 1e22 in float64 (~560 in float32).
    norm = 1.0 / (q_re * q_re + q_im * q_im)
    return (p_re * q_re + p_im * q_im) * norm, (p_im * q_re - p_re * q_im) * norm


@custom_jvp
def hjert(x, a):
    """The Voigt–Hjerting function ``H(x, a) = Re w(x + ia)``, ``a ≥ 0``."""
    re, _ = _wofz(x, a)
    return re


@hjert.defjvp
def _hjert_jvp(primals, tangents):
    """``H`` and its derivatives from one evaluation of ``w``: ``∂H/∂x = 2 (a Im w − x H)``
    and ``∂H/∂a = 2 (x Im w + a H) − 2/√π``."""
    x, a = primals
    x_dot, a_dot = tangents
    h_re, h_im = _wofz(x, a)
    dh_dx = 2.0 * a * h_im - 2.0 * x * h_re
    dh_da = 2.0 * x * h_im + 2.0 * a * h_re - 2.0 / jnp.sqrt(jnp.pi)
    return h_re, dh_dx * x_dot + dh_da * a_dot


@jit
def voigt_profile(nu, sigma_d, gamma_l):
    """The area-normalised Voigt profile of a line centred at 0, from ``hjert``.

    Args:
        nu: offset from the line centre (frequency or wavenumber).
        sigma_d: σ of the Gaussian (Doppler) part, in the units of ``nu``.
        gamma_l: half-width of the Lorentzian (pressure) part, in the units of ``nu``.
    """
    sfac = 1.0 / (jnp.sqrt(2.0) * sigma_d)
    return sfac * hjert(sfac * nu, sfac * gamma_l) / jnp.sqrt(jnp.pi)
