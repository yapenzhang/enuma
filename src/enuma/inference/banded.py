"""Block-tridiagonal symmetric positive-definite linear algebra in JAX.

A symmetric ``(K·B) × (K·B)`` matrix ``M`` whose nonzero entries lie within ``B − 1`` of
the diagonal is block-tridiagonal with ``B × B`` blocks. It is stored as ``diag``
``(K, B, B)``, the diagonal blocks ``M[k, k]``, and ``sub`` ``(K − 1, B, B)``, the
sub-diagonal blocks ``M[k + 1, k]`` (the super-diagonal ones are their transposes);
:func:`band_to_blocks` converts upper-band storage to this form. The Cholesky factor
``M = L Lᵀ`` is block lower-bidiagonal, stored the same way: ``Ld`` ``(K, B, B)``, the
lower-triangular blocks ``L[k, k]``, and ``Ls`` ``(K − 1, B, B)``, the blocks
``L[k + 1, k]``.

Every function is jit-compatible and differentiable, and batched over leading axes with
``jax.vmap``. The factorisation, the solve and the diagonal of the inverse are
``lax.scan`` loops over the K blocks, at most ``O(K·B³)``. The learned stellar template
(:mod:`enuma.inference.stellar`) solves its normal equations with it.
"""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

__all__ = [
    "band_to_blocks",
    "block_cholesky",
    "block_solve",
    "block_logdet",
    "block_inverse_diag",
    "block_matvec",
    "jacobi_scale",
]


def band_to_blocks(band: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Upper-band storage ``(K·B, B)``, ``band[i, d] = M[i, i + d]``, as the block-tridiagonal
    ``(diag, sub)``."""
    n_pad, B = band.shape
    K = n_pad // B
    i = jnp.arange(B)[:, None]
    j = jnp.arange(B)[None, :]
    k = jnp.arange(K)[:, None, None]
    diag = band[k * B + jnp.minimum(i, j), jnp.abs(i - j)]
    # M[(k+1)B + i, kB + j] = band[kB + j, B + i − j], nonzero only when i < j.
    ks = jnp.arange(K - 1)[:, None, None]
    sub = jnp.where(i < j, band[ks * B + j, jnp.minimum(B + i - j, B - 1)], 0.0)
    return diag, sub


def block_cholesky(diag: jnp.ndarray, sub: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The Cholesky factor ``(Ld, Ls)`` of a block-tridiagonal SPD matrix, by the
    recurrence::

        L[k, k − 1] = M[k, k − 1] · L[k − 1, k − 1]⁻ᵀ
        L[k, k]     = chol( M[k, k] − L[k, k − 1] · L[k, k − 1]ᵀ )
    """
    B = diag.shape[-1]

    def step(Ld_prev, inputs):
        D_k, E_k = inputs
        Ls_k = solve_triangular(Ld_prev, E_k.T, lower=True).T
        Ld_k = jnp.linalg.cholesky(D_k - Ls_k @ Ls_k.T)
        return Ld_k, (Ld_k, Ls_k)

    # Step k takes M[k, k − 1], a zero block for k = 0.
    _, (Ld, Ls_all) = jax.lax.scan(step, jnp.eye(B, dtype=diag.dtype),
                                   (diag, jnp.concatenate([jnp.zeros_like(diag[:1]), sub])))
    return Ld, Ls_all[1:]


def block_solve(Ld: jnp.ndarray, Ls: jnp.ndarray, rhs: jnp.ndarray) -> jnp.ndarray:
    """Solve ``M x = rhs``, ``rhs`` ``(K, B)``, from the factor of :func:`block_cholesky`:
    forward substitution ``L y = rhs``, then backward substitution ``Lᵀ x = y``."""
    def forward(y_prev, inputs):
        Ld_k, Lprev_k, r_k = inputs
        y_k = solve_triangular(Ld_k, r_k - Lprev_k @ y_prev, lower=True)
        return y_k, y_k

    # Step k takes L[k, k − 1], a zero block for k = 0.
    _, y = jax.lax.scan(forward, jnp.zeros_like(rhs[0]),
                        (Ld, jnp.concatenate([jnp.zeros_like(Ld[:1]), Ls]), rhs))

    def backward(x_next, inputs):
        Ld_k, Lnext_k, y_k = inputs
        x_k = solve_triangular(Ld_k, y_k - Lnext_k.T @ x_next, lower=True, trans="T")
        return x_k, x_k

    # Step k takes L[k + 1, k], a zero block for the last k.
    _, x = jax.lax.scan(backward, jnp.zeros_like(rhs[0]),
                        (Ld, jnp.concatenate([Ls, jnp.zeros_like(Ld[:1])]), y), reverse=True)
    return x


def block_logdet(Ld: jnp.ndarray) -> jnp.ndarray:
    """``ln det M = 2 Σ ln diag(L)`` from the factor of :func:`block_cholesky`."""
    return 2.0 * jnp.sum(jnp.log(jnp.diagonal(Ld, axis1=-2, axis2=-1)))


def block_inverse_diag(Ld: jnp.ndarray, Ls: jnp.ndarray) -> jnp.ndarray:
    """The diagonal of ``M⁻¹``, ``(K, B)``, from the factor of :func:`block_cholesky`.

    A block Takahashi recursion, a reverse scan that forms only the block-tridiagonal part
    ``Σ`` of the inverse::

        Σ[k + 1, k] = −Σ[k + 1, k + 1] · L[k + 1, k] · L[k, k]⁻¹
        Σ[k, k]     = L[k, k]⁻ᵀ ( L[k, k]⁻¹ − L[k + 1, k]ᵀ · Σ[k + 1, k] )
    """
    B = Ld.shape[-1]
    eye = jnp.eye(B, dtype=Ld.dtype)

    def step(S_next, inputs):
        Ld_k, Lnext_k = inputs
        Linv = solve_triangular(Ld_k, eye, lower=True)
        S_off = -(S_next @ Lnext_k @ Linv)
        S_kk = Linv.T @ (Linv - Lnext_k.T @ S_off)
        return S_kk, jnp.diagonal(S_kk)

    # Step k takes L[k + 1, k], a zero block for the last k.
    _, d = jax.lax.scan(step, jnp.zeros_like(Ld[0]),
                        (Ld, jnp.concatenate([Ls, jnp.zeros_like(Ld[:1])])), reverse=True)
    return d


def block_matvec(diag: jnp.ndarray, sub: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """``M x`` for ``x`` of shape ``(K, B)``."""
    y = jnp.einsum("kij,kj->ki", diag, x)
    y = y.at[1:].add(jnp.einsum("kij,kj->ki", sub, x[:-1]))
    return y.at[:-1].add(jnp.einsum("kji,kj->ki", sub, x[1:]))


def jacobi_scale(diag: jnp.ndarray, sub: jnp.ndarray
                 ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The symmetric scaling ``M̃ = S M S``, ``S = diag(1/√M_jj)``, which gives ``M̃`` a unit
    diagonal (better conditioned): ``(diag̃, sub̃, s)``, with ``s`` ``(K, B)`` the diagonal of
    ``S``. ``M x = r`` is ``M̃ x̃ = s · r`` with ``x = s · x̃``,
    ``ln det M = ln det M̃ − 2 Σ ln s`` and ``diag(M⁻¹) = s² · diag(M̃⁻¹)``."""
    s = 1.0 / jnp.sqrt(jnp.diagonal(diag, axis1=-2, axis2=-1))
    diag_s = s[:, :, None] * diag * s[:, None, :]
    sub_s = s[1:, :, None] * sub * s[:-1, None, :]
    return diag_s, sub_s, s
