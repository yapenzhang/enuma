"""The learned stellar template (``stellar_model="gp"``): a Gaussian-process spectrum,
integrated out exactly.

The stellar spectrum is a list of node values ``β`` in the stellar rest frame,
joined by straight lines (:class:`StellarGrid`). With the telluric and instrument
parameters fixed, the forward model is affine in ``β``::

    model_n(β) = model_n(β⁰) + A_n (β − β⁰)

A Gaussian prior ``β ~ N(β_ref, Q⁻¹)`` — a Matérn-3/2 field about the reference
spectrum ``β_ref``, written as a banded precision ``Q`` (:class:`StellarPrior`) —
makes the template's posterior Gaussian. Its mean ``m`` solves one banded linear
system::

    (G + Q)(m − β⁰) = b + Q(β_ref − β⁰),   G = Σ_n A_nᵀ W_n A_n,   b = Σ_n A_nᵀ W_n r_n

with ``W_n`` the inverse noise variances and ``r_n`` the residuals at ``β⁰``. The
evidence, the probability of the data with the template integrated out, is::

    −2 ln Z = χ²(m) + (m − β_ref)ᵀ Q (m − β_ref) + ln det(G + Q) − ln det Q + Σ ln 2πσ²

and sets the prior's hyperparameters (:func:`fit_hyperparameters`).

``A_n`` is read off the forward model exactly with one JVP per node group, group
``c`` being the nodes ``c, c + B, c + 2B, …`` for block size ``B``. A pixel sees
fewer than ``B`` consecutive nodes, so at most one of each group, and the ``B``
JVPs recover every row (:func:`normal_equations`). Everything after the one-off
geometry setup is JAX — jit-compiled, differentiable, and runs on GPU, with every
product in full float32 (``MATMUL_PRECISION``; TF32, the GPU default, makes the
evidence too noisy to optimise). The equations are derived in
``docs/stellar.rst``.

:class:`TemplateSolver` runs the star step of
:func:`~enuma.inference.fit.fit_nights`, which alternates it with the fit of the
tellurics. Since every order has its own row of nodes, overlapping orders are first
masked apart (:func:`mask_order_overlaps`).
"""

import logging
import math
import time
from functools import partial
from typing import NamedTuple, Optional, Sequence, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax

from enuma.config import FitConfig
from enuma.constants import C_KMS, MATMUL_PRECISION
from enuma.inference.banded import (
    band_to_blocks,
    block_cholesky,
    block_inverse_diag,
    block_logdet,
    block_matvec,
    block_solve,
    jacobi_scale,
)
from enuma.model.forward import (
    bounded,
    exposure_inputs,
    exposure_slice,
    forward_model,
    forward_model_batched,
    instrument_coeffs,
    legendre_polyval,
)
from enuma.model.opacity import opacity_wave_grid
from enuma.model.setup import opacities_for, per_coefficient
from enuma.model.stellar import apply_stellar, fetch_phoenix_spectrum, normalize_template
from enuma.state import Layout, ModelConfig, ModelContext, ModelParameters

__all__ = [
    "StellarGrid",
    "NightGeometry",
    "ProbeSpec",
    "StellarPrior",
    "Hyper",
    "Posterior",
    "TemplateSolver",
    "StellarTemplate",
    "build_stellar_grid",
    "mask_order_overlaps",
    "nodes_to_grid",
    "hyper_values",
    "normal_equations",
    "refit_continuum",
    "posterior",
    "fit_hyperparameters",
]

logger = logging.getLogger("enuma.inference.stellar")

# Pixels per chunk when accumulating G (each chunk is one small dense product).
_CHUNK_PIXELS = 32
# Default margin for the fitted wavelength-solution shift (pixels) when sizing node ranges.
_WAVE_SHIFT_MARGIN_PIX = 16
# Quadrature points for the Matérn normalisation integral.
_N_QUAD = 4096
# Bounds that keep the hyperparameters in a sane range during optimisation.
_SIGMA_BOUNDS = (1e-4, 2.0)
_ALPHA_BOUNDS = (1e-4, 10.0)
# ℓ below ~1 km/s (the thermal width of stellar lines) stops being line-like; above
# ~10 km/s the template would start to take over continuum-scale structure.
_ELL_BOUNDS_KMS = (1.0, 10.0)
# Below this |star − observatory| velocity, stellar and telluric lines of the same
# molecule overlap within ~1 LSF width.
_LOW_VELOCITY_KMS = 3.0


# ---------------------------------------------------------------------------
# The node grid, and the order overlaps it cannot hold
# ---------------------------------------------------------------------------

class StellarGrid(NamedTuple):
    """Rest-frame template nodes, one padded row per order.

    Node ``j`` of order ``o`` sits at the global model-lattice index
    ``stride·(node_lo[o] + j)``, i.e. at rest-frame
    ``ln λ = lnlam0 + stride·(node_lo[o] + j)·dlnlam``. Every order's row is padded
    to ``n_pad`` nodes, a whole number of blocks; padded nodes see no data and carry
    a unit prior, so they drop out of every result.
    """
    lnlam0: float          # ln λ (nm) of global lattice index 0
    dlnlam: float          # model-grid step in ln λ
    stride: int            # model-grid samples per node
    node_lo: np.ndarray    # (O,) global node index of each order's first node
    n_nodes: np.ndarray    # (O,) real nodes per order
    block: int             # block size = number of node groups (one JVP each)
    n_pad: int             # nodes per order row, a multiple of the block size
    h_kms: float           # node spacing (km/s)
    wave: np.ndarray       # (O, n_pad) rest-frame node wavelengths (nm), NaN on padded nodes
    real: np.ndarray       # (O, n_pad) real (unpadded) nodes


def _node_sizes(model_wave: np.ndarray, obs_waves: Sequence[np.ndarray], node_kms: float,
                lsf_kernel_width: int):
    """Sizes of template nodes ``node_kms`` apart on the model lattice ``model_wave``,
    for the pixels ``obs_waves`` (one ``(O, P)`` grid per night), as
    :func:`build_stellar_grid` and :func:`mask_order_overlaps` both need them:
    ``(dlnlam, stride, pix_samples, block, room)``. These are the lattice step in
    ln λ, the model samples per node, the widest pixel in model samples, the block
    size (the number of node groups), and the nodes a split between two orders
    leaves beyond each one's outermost pixel (half a probe window, plus 2)."""
    mw = np.asarray(model_wave, np.float64)
    dlnlam = float((np.log(mw[-1]) - np.log(mw[0])) / (mw.size - 1))
    stride = max(1, int(round(node_kms / (dlnlam * C_KMS))))
    pix_samples = max(float(np.max(np.diff(np.log(np.asarray(w, np.float64)), axis=1)))
                      for w in obs_waves) / dlnlam
    support = lsf_kernel_width + math.ceil(pix_samples) + 4     # model samples a pixel sees
    block = 8 * math.ceil((math.ceil(support / stride) + 6) / 8)
    return dlnlam, stride, pix_samples, block, block // 2 + 2


def build_stellar_grid(model_waves: Sequence[np.ndarray], obs_waves: Sequence[np.ndarray],
                       velocities: Sequence[np.ndarray], *, node_kms: float,
                       lsf_kernel_width: int,
                       wave_shift_pix: float = _WAVE_SHIFT_MARGIN_PIX,
                       obs_valid: Optional[Sequence[np.ndarray]] = None) -> StellarGrid:
    """Size the rest-frame node grid for one or several nights of the same setting.

    Args:
        model_waves: per night, the float64 model wavelength grid (nm). All nights
            must be slices of the same opacity lattice (uniform in ln λ).
        obs_waves: per night, the observed ``(O, P)`` wavelengths (nm).
        velocities: per night, the ``(N,)`` stellar velocities relative to the
            observatory, systemic RV + barycentric term (km/s).
        node_kms: requested node spacing; rounded to whole model samples.
        lsf_kernel_width: LSF kernel extent in model samples (sets the block size).
        wave_shift_pix: largest wavelength-solution shift (pixels) the node ranges
            must absorb on top of the observed span.
        obs_valid: optional, per night, the valid pixels (``(O, P)``, or the
            ``(N, O, P)`` mask; valid in any exposure counts). Two orders whose pixels
            lie too close for each to have its own nodes, such as overlapping orders,
            are then split between their valid pixels instead, so masking the overlap
            in one of them separates them (:func:`mask_order_overlaps`). Other order
            edges keep their full pixel span.
    """
    shapes = {np.shape(w) for w in obs_waves}
    if len(shapes) != 1:
        raise NotImplementedError("All nights must share the instrument setting (same "
                                  f"order/pixel layout); got shapes {sorted(shapes)}.")
    # The widest pixel sets the block size and the node margins.
    dlnlam, stride, pix_samples, block, room = _node_sizes(model_waves[0], obs_waves,
                                                           node_kms, lsf_kernel_width)
    lnlam0 = float(np.log(np.asarray(model_waves[0], np.float64)[0]))
    starts = [(np.log(np.asarray(mw, np.float64)[0]) - lnlam0) / dlnlam for mw in model_waves]
    if any(abs(g - round(g)) > 1e-3 for g in starts):
        raise ValueError("The nights' model grids are not slices of one opacity lattice.")
    h_ln, h_kms = stride * dlnlam, stride * dlnlam * C_KMS
    margin = room + math.ceil(wave_shift_pix * pix_samples / stride)

    # Every order's rest-frame span over every night and exposure, in node units from
    # lnlam0: of all its pixels (t), and of its valid ones (v), which an order without
    # valid pixels takes from t.
    t_lo, t_hi, v_lo, v_hi = [], [], [], []
    for i, (w, v) in enumerate(zip(obs_waves, velocities)):
        lnw = np.log(np.asarray(w, np.float64))                    # (O, P)
        u = np.log1p(np.asarray(v, np.float64) / C_KMS)            # (N,)
        ok = (np.ones(lnw.shape, bool) if obs_valid is None
              else np.asarray(obs_valid[i], bool).reshape((-1,) + lnw.shape).any(axis=0))
        t_lo.append((lnw.min(axis=1) - u.max() - lnlam0) / h_ln)
        t_hi.append((lnw.max(axis=1) - u.min() - lnlam0) / h_ln)
        v_lo.append((np.where(ok, lnw, np.inf).min(axis=1) - u.max() - lnlam0) / h_ln)
        v_hi.append((np.where(ok, lnw, -np.inf).max(axis=1) - u.min() - lnlam0) / h_ln)
    t_min, t_max = np.min(t_lo, axis=0), np.max(t_hi, axis=0)
    v_min, v_max = np.min(v_lo, axis=0), np.max(v_hi, axis=0)
    v_min = np.where(np.isfinite(v_min), v_min, t_min)
    v_max = np.where(np.isfinite(v_max), v_max, t_max)
    node_lo = (np.floor(t_min) - margin).astype(np.int64)
    node_hi = (np.ceil(t_max) + margin).astype(np.int64)

    # Neighbouring orders (e.g. adjacent detectors) whose margins overlap split the
    # gap at the midpoint between their pixels: no pixel sees that far. Two orders can
    # each have their own nodes if their margins don't meet, or if that midpoint leaves
    # `room` nodes on both sides. Orders too close for that, overlapping ones say, are
    # tried again with their valid pixels only.
    order = np.argsort(t_min)
    for a, b in zip(order[:-1], order[1:]):
        for valid_only, (hi, lo) in enumerate(((t_max[a], t_min[b]), (v_max[a], v_min[b]))):
            mid = np.floor(0.5 * (hi + lo))
            if (np.ceil(hi) + margin < np.floor(lo) - margin
                    or (mid - hi >= room and lo - mid >= room)):
                break
        else:
            where = (f"overlap by {(hi - lo) * h_kms:.0f} km/s" if lo < hi
                     else f"are {(lo - hi) * h_kms:.0f} km/s apart")
            raise NotImplementedError(
                f"Orders {a} and {b} {where} in the stellar rest frame; the learned "
                f"template needs about {(2 * room + 2) * h_kms:.0f} km/s between their "
                "unmasked pixels. Mask the overlap in one of them, as "
                "enuma.mask_order_overlaps does (fit_nights applies it).")
        if valid_only:
            node_hi[a] = int(np.ceil(hi)) + margin
            node_lo[b] = int(np.floor(lo)) - margin
        if node_hi[a] >= node_lo[b]:
            node_hi[a], node_lo[b] = int(mid) - 1, int(mid)
    by_start = np.argsort(node_lo)
    clash = np.nonzero(node_hi[by_start[:-1]] >= node_lo[by_start[1:]])[0]
    if clash.size:
        a, b = by_start[clash[0]], by_start[clash[0] + 1]
        raise NotImplementedError(f"The template nodes of orders {a} and {b} overlap: an "
                                  "order overlapping more than its neighbours is not supported.")
    n_nodes = (node_hi - node_lo + 1).astype(np.int64)
    for g0, mw in zip(starts, model_waves):
        if (np.any(stride * node_lo < round(g0))
                or np.any(stride * node_hi > round(g0) + np.asarray(mw).size - 1)):
            raise ValueError("Template nodes fall outside the model grid; the orders are "
                             "too close to the edge of the loaded opacity range.")

    n_pad = block * int(math.ceil(n_nodes.max() / block))
    j = np.arange(n_pad)[None, :]
    real = j < n_nodes[:, None]
    wave = np.where(real, np.exp(lnlam0 + stride * (node_lo[:, None] + j) * dlnlam), np.nan)
    logger.info("Stellar template: %d orders × ≤%d nodes at %.3f km/s, blocks of %d.",
                n_nodes.size, int(n_nodes.max()), h_kms, block)
    return StellarGrid(lnlam0, dlnlam, stride, node_lo, n_nodes, block, n_pad, h_kms,
                       wave, real)


def mask_order_overlaps(datasets: Union[dict, Sequence[dict]],
                        fit_config: FitConfig = FitConfig(), *,
                        model_wave: Optional[np.ndarray] = None):
    """Mask where orders overlap, so the learned template can give each order its own
    nodes.

    The template keeps one row of nodes per order: two orders cannot both have
    unmasked pixels at one wavelength, nor closer together than the template needs to
    split its nodes between them. For every pair of neighbouring orders that close,
    this masks, in every exposure:

    1. the overlap in the order with less S/N there (``Σ (flux/err)²`` over all
       exposures and nights);
    2. then, if the two orders' unmasked pixels are still too close, the last pixels
       of the bluer order or the first ones of the redder order, whichever carry less
       S/N.

    The gap the template needs is half a probe window plus the largest wavelength
    shift the fit allows (the sum of the ``wave_prior_pix`` bounds) on each side,
    widened by the spread of the barycentric velocities, so that it holds in the
    stellar rest frame. Order pairs the template separates already are left alone.
    Whole wavelength ranges are masked, whatever their flux, so no saturation
    threshold of the fit can bring a pixel back. What is masked is logged.

    :func:`~enuma.inference.fit.fit_nights` (and so
    :func:`~enuma.inference.fit.fit_timeseries` with ``stellar_model="gp"``) applies
    this itself, with its own configuration; call it to see or reuse the mask.
    Applying it twice changes nothing.

    Args:
        datasets: a night dict, or a sequence of them as for
            :func:`~enuma.inference.fit.fit_nights`. All nights are masked at the same
            wavelengths, since they share the template.
        fit_config: the fit's configuration. Its node spacing, LSF kernel,
            wavelength-shift bounds and RV apply.
        model_wave: the opacity wavelength grid (nm); read from the opacity files
            when omitted.

    Returns:
        Copies of the nights, as one dict or a list like ``datasets``, with the extra
        pixels masked in ``mask``.
    """
    fc = fit_config
    single = isinstance(datasets, dict)
    nights = [datasets] if single else list(datasets)
    shapes = {np.shape(d["wave"]) for d in nights}
    if len(shapes) != 1:
        raise NotImplementedError("All nights must share the instrument setting (same "
                                  f"order/pixel layout); got shapes {sorted(shapes)}.")
    waves = [np.asarray(d["wave"], np.float64) for d in nights]
    lnw = np.stack([np.log(w) for w in waves])                    # (nights, O, P)
    O, P = lnw.shape[1:]

    # Any pixel the data keep counts: whatever else the fit masks only moves the
    # orders' unmasked edges further apart. The barycentric term is the one the fit
    # will use: stored, else from the target coordinates and times, else zero.
    valid = np.zeros(lnw.shape, bool)          # kept in any exposure
    snr2 = np.zeros(lnw.shape)                 # Σ (flux/err)² over the exposures
    u = []                                     # ln(1 + v/c) of every exposure
    for i, d in enumerate(nights):
        flux = np.asarray(d["flux"], np.float64).reshape(-1, O, P)
        err = np.asarray(d["err"], np.float64).reshape(-1, O, P)
        mask = np.asarray(d.get("mask", np.ones(flux.shape, bool)), bool).reshape(-1, O, P)
        ok = mask & np.isfinite(flux) & np.isfinite(err) & (err > 0)
        valid[i] = ok.any(axis=0)
        snr2[i] = (np.where(ok, np.where(ok, flux, 0.0) / np.where(ok, err, 1.0), 0.0)
                   ** 2).sum(axis=0)
        bary = np.atleast_1d(d["observation"].barycentric_rv(len(flux)))
        u.append(np.log1p((fc.rv_kms + bary) / C_KMS))

    # Sizes as in build_stellar_grid. The gap the template needs leaves room for the
    # bounded wavelength shift on each side, and the velocity spread widens every gap.
    if model_wave is None:
        model_wave = opacity_wave_grid(fc.species, fc.opacity_dir)
    dlnlam, stride, pix_samples, _, room = _node_sizes(model_wave, waves, fc.stellar_node_kms,
                                                       fc.lsf_kernel_width)
    h_ln = stride * dlnlam
    shift_pix = (sum(per_coefficient(fc.wave_prior_pix, fc.n_wave_coeffs))
                 if fc.fit_wave_solution else 0.0)
    spread = float(np.ptp(np.concatenate(u)))
    close = (2 * room + 2) * h_ln + spread    # closer: the grid needs the mask
    need = 2 * (room + math.ceil(shift_pix * pix_samples / stride) + 1) * h_ln + spread
    total = float(snr2.sum()) or 1.0
    cut = np.zeros(lnw.shape, bool)

    n_pairs = 0
    order = np.argsort(lnw.min(axis=(0, 2)))                   # by their bluest pixel
    for a, b in zip(order[:-1], order[1:]):
        if lnw[:, b].min() - lnw[:, a].max() >= close:
            continue                       # far enough apart for their own nodes
        head, notes = None, []
        # Stage 1 masks the overlap of the unmasked pixels, if any; stage 2 widens the
        # gap between them, if it is still too narrow.
        for stage in (1, 2):
            keep = valid & ~cut
            hi = np.max(lnw[:, a], where=keep[:, a], initial=-np.inf)    # a's last unmasked
            lo = np.min(lnw[:, b], where=keep[:, b], initial=np.inf)     # b's first unmasked
            if np.isinf(hi) or np.isinf(lo):
                if stage == 2:
                    logger.warning("%s: one of them has no unmasked pixels left.", head)
                break
            if stage == 1:
                head = (f"Orders {a}/{b} overlap by {(hi - lo) * C_KMS:.0f} km/s" if hi >= lo
                        else f"Orders {a}/{b} are {(lo - hi) * C_KMS:.0f} km/s apart")
                if hi < lo:
                    continue
                sel = {a: lnw[:, a] >= lo, b: lnw[:, b] <= hi}
            else:
                short = need - (lo - hi)
                if short <= 0:
                    break
                sel = {a: lnw[:, a] >= hi - short, b: lnw[:, b] <= lo + short}
            # The side with less S/N goes; a tie takes order b in stage 1, a in stage 2.
            snr = {o: float(snr2[:, o][s & ~cut[:, o]].sum()) for o, s in sel.items()}
            o = (b if snr[b] <= snr[a] else a) if stage == 1 else (a if snr[a] <= snr[b] else b)
            n = int((sel[o] & keep[:, o]).sum(axis=-1).max())    # pixels per exposure
            cut[:, o] |= sel[o]
            share = 100 * snr[o] / total
            notes.append(f"masked order {o} there ({n} px, {share:.2f}% of the S/N²)"
                         if stage == 1 else
                         f"masked order {o}'s {'last' if o == a else 'first'} {n} px "
                         f"({share:.2f}% of the S/N²) to leave the {need * C_KMS:.0f} km/s "
                         "the template needs")
        if notes:
            n_pairs += 1
            logger.info("%s: %s.", head, "; ".join(notes))
        elif head is not None:
            logger.debug("%s: their unmasked pixels already leave the %.0f km/s the "
                         "template needs.", head, need * C_KMS)

    if n_pairs:
        logger.info("Masked %d pixels per exposure at %d order boundaries (%.1f%% of the "
                    "S/N²) to give each order its own template nodes.",
                    int((cut & valid).sum(axis=(1, 2)).max()), n_pairs,
                    100 * float(snr2[cut].sum()) / total)
    out = []
    for d, c in zip(nights, cut):
        mask = np.asarray(d.get("mask", np.ones(np.shape(d["flux"]), bool)), bool)
        out.append({**d, "mask": mask & ~c.reshape((1,) * (mask.ndim - 2) + c.shape)})
    return out[0] if single else out


# ---------------------------------------------------------------------------
# A night on the grid
# ---------------------------------------------------------------------------

class NightGeometry(NamedTuple):
    """Per-night arrays (JAX) linking template nodes, the model grid and pixels."""
    phi_q: jnp.ndarray            # (M,) model-grid samples covered by template nodes
    phi_o: jnp.ndarray            # (M,) their order
    phi_j: jnp.ndarray            # (M,) left node (row index)
    phi_w: jnp.ndarray            # (M,) weight of the right node
    lam_node0: jnp.ndarray        # (O,) λ (nm) of each order's first node
    ref_minus_node0: jnp.ndarray  # (O,) order reference wavelength − lam_node0 (nm)
    n_nodes: jnp.ndarray          # (O,) real nodes of each order's row


class ProbeSpec(NamedTuple):
    """Static sizes for :func:`normal_equations` (hashable, a jit static argument)."""
    block: int      # block size = node groups = JVPs per exposure
    chunk: int      # pixels per chunk
    window: int     # nodes spanned by one chunk's rows
    n_pad: int      # nodes per order row
    n_model: int    # model-grid samples of the night
    h_ln: float     # node spacing in ln λ


def nodes_to_grid(beta: jnp.ndarray, geom: NightGeometry, n_model: int) -> jnp.ndarray:
    """Template on the night's model grid (rest frame) from the ``(O, n_pad)`` nodes;
    samples outside every order's node range are 1."""
    vals = ((1.0 - geom.phi_w) * beta[geom.phi_o, geom.phi_j]
            + geom.phi_w * beta[geom.phi_o, geom.phi_j + 1])
    return jnp.ones(n_model, beta.dtype).at[geom.phi_q].set(vals)


# ---------------------------------------------------------------------------
# The prior
# ---------------------------------------------------------------------------

class StellarPrior(NamedTuple):
    """Fixed inputs of the template prior (JAX arrays)."""
    beta_ref: jnp.ndarray   # (O, n_pad) reference spectrum, the prior mean (1 on padded nodes)
    envelope: jnp.ndarray   # (O, n_pad) reference line-depth envelope (0 on padded nodes)
    real: jnp.ndarray       # (O, n_pad) real (unpadded) nodes
    h_kms: jnp.ndarray      # () node spacing (km/s)


class Hyper(NamedTuple):
    """Unconstrained hyperparameters of the template prior (an optax pytree)."""
    log_sigma: jnp.ndarray  # (O,) log amplitude per order
    log_alpha: jnp.ndarray  # (O,) log weight of the reference envelope per order
    log_ell: jnp.ndarray    # (O,) log correlation length per order (km/s)


def hyper_values(hyper: Hyper) -> dict:
    """Physical (bounded) values, each ``(O,)``: ``sigma``, ``alpha``, ``ell_kms``."""
    clip_log = lambda v, b: jnp.exp(jnp.clip(v, math.log(b[0]), math.log(b[1])))
    return dict(sigma=clip_log(hyper.log_sigma, _SIGMA_BOUNDS),
                alpha=clip_log(hyper.log_alpha, _ALPHA_BOUNDS),
                ell_kms=clip_log(hyper.log_ell, _ELL_BOUNDS_KMS))


def _matern_band(real: jnp.ndarray, h: jnp.ndarray, ell: jnp.ndarray, block: int):
    """Unit-variance Matérn-3/2 precision of one order row in upper-band storage
    ``(n_pad, block)``: ``Q_ℓ = τ² h LᵀL`` with ``L = κ² − Δ_h`` truncated at the
    row's real nodes; padded nodes get an identity row. ``τ²``, which gives the unit
    marginal variance, integrates the lattice spectrum by quadrature."""
    kappa = jnp.sqrt(3.0) / ell
    theta = (jnp.arange(_N_QUAD) + 0.5) * (2.0 * jnp.pi / _N_QUAD) - jnp.pi
    sym = kappa ** 2 + (4.0 / h ** 2) * jnp.sin(theta / 2.0) ** 2
    c = jnp.sum(1.0 / sym ** 2) / (h * _N_QUAD) * h
    a = kappa ** 2 + 2.0 / h ** 2
    r = real.astype(jnp.float32)
    r1 = jnp.concatenate([r[1:], jnp.zeros(1)])           # node j + 1 real
    r2 = jnp.concatenate([r[2:], jnp.zeros(2)])           # node j + 2 real
    rm1 = jnp.concatenate([jnp.zeros(1), r[:-1]])         # node j − 1 real
    main = jnp.where(real, c * (a ** 2 + (r1 + rm1) / h ** 4), 1.0)
    off1 = r * r1 * c * (-2.0 * a / h ** 2)
    off2 = r * r2 * c / h ** 4
    band = jnp.zeros((real.shape[0], block))
    return band.at[:, 0].set(main).at[:, 1].set(off1).at[:, 2].set(off2)


# ---------------------------------------------------------------------------
# Normal equations: A_n read off the forward model, one JVP per node group
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("config", "layout", "spec"))
def normal_equations(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                     layout: Layout, obs_flux: jnp.ndarray, obs_w: jnp.ndarray,
                     beta0: jnp.ndarray, geom: NightGeometry, spec: ProbeSpec):
    """Accumulate one night's normal equations at the expansion point ``beta0``.

    For every exposure, ``jax.linearize`` the forward model in the template nodes
    and push one tangent per node group through it: group ``c`` switches on every
    node whose row index is ``c`` modulo the block size, and each pixel sees at most
    one of them, so the JVPs hold every row of ``A_n`` exactly. Pixels are then cut
    into chunks whose rows span a short node window, and each chunk adds its dense
    ``Aᵀ W A`` into banded storage.

    Args:
        obs_flux, obs_w: ``(N, O, P)`` data and inverse-variance weights (0 = masked).
        beta0: ``(O, n_pad)`` expansion point (the current template).

    Returns:
        ``(G_band (O, n_pad, block), b (O, n_pad), chi2, overflow)`` with
        ``G_band[o, i, d] = G[i, i + d]``, ``b = Σ Aᵀ W r`` and ``chi2 = Σ rᵀ W r``
        at ``beta0``. ``overflow`` flags an unmasked pixel whose window leaves its
        order's nodes or its chunk, which would invalidate the geometry (callers
        raise on it).
    """
    O, P = obs_flux.shape[1:]
    B, C, Wn = spec.block, spec.chunk, spec.window
    n_chunk = -(-P // C)
    pad = n_chunk * C - P
    u = jnp.arange(B)
    tangents = jnp.broadcast_to(
        (jnp.arange(spec.n_pad)[None, :] % B == u[:, None]).astype(beta0.dtype)[:, None, :],
        (B, O, spec.n_pad))
    a_idx = jnp.arange(Wn)[:, None]
    d_idx = jnp.arange(B)[None, :]
    in_window = (a_idx + d_idx) < Wn                               # (Wn, B)
    take_b = jnp.minimum(a_idx + d_idx, Wn - 1)
    oi4 = jnp.arange(O)[:, None, None, None]
    ci4 = jnp.arange(n_chunk)[None, :, None, None]
    pi4 = jnp.arange(C)[None, None, :, None]

    mapped = exposure_inputs(params, ctx, config, layout)
    mapped["obs"] = obs_flux
    mapped["w"] = obs_w

    def body(carry, ex):
        band, b, chi2, overflow = carry
        params_n, ctx_n = exposure_slice(params, ctx, ex)

        def model_of(beta):
            template = nodes_to_grid(beta, geom, spec.n_model)
            return forward_model(params_n, ctx_n._replace(stellar_template=template), config)

        m0, f_jvp = jax.linearize(model_of, beta0)
        Y = jax.vmap(f_jvp)(tangents)                               # (B, O, P)
        w = ex["w"]
        r0 = jnp.where(w > 0, ex["obs"] - m0, 0.0)
        chi2 = chi2 + jnp.sum(w * r0 * r0)

        # Each pixel's probe window starts half a block before the node nearest the
        # pixel's rest-frame centre.
        wave_coeffs, _ = instrument_coeffs(params_n, config)
        shift = jax.vmap(lambda c, x, dw: legendre_polyval(c, x) * dw)(
            wave_coeffs, ctx_n.obs_wave_norm, ctx_n.obs_d_wave)
        lam_off = ctx_n.obs_wave_off + shift + geom.ref_minus_node0[:, None]
        x = (jnp.log1p(lam_off / geom.lam_node0[:, None])
             - jnp.log1p((params_n.rv_systemic + ctx_n.baryrv) / C_KMS))
        s = jnp.round(x / spec.h_ln).astype(jnp.int32) - B // 2     # (O, P)
        R = jnp.take_along_axis(Y, (s[None] + u[:, None, None]) % B, axis=0)
        R = jnp.moveaxis(R, 0, -1)                                  # (O, P, B): A[o, p, s + u]

        R = jnp.pad(R, ((0, 0), (0, pad), (0, 0))).reshape(O, n_chunk, C, B)
        wc = jnp.pad(w, ((0, 0), (0, pad))).reshape(O, n_chunk, C)
        rc = jnp.pad(r0, ((0, 0), (0, pad))).reshape(O, n_chunk, C)
        sc = jnp.pad(s, ((0, 0), (0, pad)), mode="edge").reshape(O, n_chunk, C)
        s0 = sc[..., 0]                                              # (O, n_chunk)
        off = sc - s0[..., None]
        # Every unmasked pixel's window must lie within its order's nodes and within
        # its chunk's window. Masked pixels add nothing, so theirs may fall anywhere,
        # e.g. past a row that ends before a masked overlap.
        overflow = (overflow
                    | jnp.any((w > 0) & ((s < 0) | (s + B > geom.n_nodes[:, None])))
                    | jnp.any((wc > 0) & ((off < 0) | (off > Wn - B))))

        D = jnp.zeros((O, n_chunk, C, Wn), R.dtype).at[
            oi4, ci4, pi4, jnp.clip(off[..., None] + u, 0, Wn - 1)].set(R)
        Gc = jnp.einsum("ocpa,ocp,ocpb->ocab", D, wc, D,
                        precision=MATMUL_PRECISION)                  # (O, n_chunk, Wn, Wn)
        bc = jnp.einsum("ocpa,ocp->oca", D, wc * rc,
                        precision=MATMUL_PRECISION)                  # (O, n_chunk, Wn)

        vals = jnp.take_along_axis(Gc, jnp.broadcast_to(take_b, Gc.shape[:2] + take_b.shape),
                                   axis=3)
        vals = jnp.where(in_window, vals, 0.0)                       # Gc[a, a + d]
        # A chunk's window may reach past its row; those entries are zero. Send them
        # past the end to be dropped (negative indices would wrap around).
        in_row = lambda i: jnp.where((i >= 0) & (i < spec.n_pad), i, spec.n_pad)
        rows = in_row(s0[..., None, None] + a_idx)                   # (O, n_chunk, Wn, 1)
        band = band.at[oi4, rows, d_idx].add(vals, mode="drop")
        b = b.at[oi4[..., 0], in_row(s0[..., None] + jnp.arange(Wn))].add(bc, mode="drop")
        return (band, b, chi2, overflow), None

    init = (jnp.zeros((O, spec.n_pad, B), beta0.dtype), jnp.zeros((O, spec.n_pad), beta0.dtype),
            jnp.zeros((), beta0.dtype), jnp.array(False))
    (band, b, chi2, overflow), _ = jax.lax.scan(body, init, mapped)
    return band, b, chi2, overflow


@partial(jax.jit, static_argnames=("config", "layout"))
def refit_continuum(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                    layout: Layout, obs_flux: jnp.ndarray, obs_w: jnp.ndarray,
                    prior_sigma: float = 0.1) -> jnp.ndarray:
    """MAP per-exposure continuum weights with everything else fixed.

    The model is ``c · g`` with ``g`` the model at unit continuum and ``c = B·w``
    linear in the B-spline weights ``w``, so each exposure and order is a small
    linear least-squares problem, with the fit's ``N(1, prior_sigma)`` prior on
    ``w``. The star step runs it whenever the template changes, so the telluric step
    starts from, and the results carry, the continuum that matches the template.
    Returns ``(N, O, n_weights)``.
    """
    ones = jnp.ones_like(params.continuum_coeffs)
    g = forward_model_batched(params._replace(continuum_coeffs=ones), ctx, config, layout)
    Bm = ctx.cont_bspline_matrix                                     # (P, k)
    lam = 1.0 / prior_sigma ** 2
    M = jnp.einsum("pk,nop,pl->nokl", Bm, obs_w * g * g, Bm,
                   precision=MATMUL_PRECISION) + lam * jnp.eye(Bm.shape[1])
    rhs = jnp.einsum("pk,nop->nok", Bm, obs_w * g * obs_flux, precision=MATMUL_PRECISION) + lam
    return jnp.linalg.solve(M, rhs[..., None])[..., 0]


# ---------------------------------------------------------------------------
# Posterior, evidence, hyperparameters
# ---------------------------------------------------------------------------

class Posterior(NamedTuple):
    """Template posterior at fixed tellurics (JAX arrays)."""
    mean: jnp.ndarray            # (O, n_pad) posterior mean m
    sigma: jnp.ndarray           # (O, n_pad) posterior std (NaN when not computed)
    prior_sigma: jnp.ndarray     # (O, n_pad) prior std, d (1 on padded nodes)
    neg2_lnz: jnp.ndarray        # () −2 ln Z, without the data-only Σ ln 2πσ²
    neg2_lnz_order: jnp.ndarray  # (O,) per-order −2 ln Z without the χ² at β⁰
    chi2: jnp.ndarray            # () χ² at m
    penalty: jnp.ndarray         # () (m − β_ref)ᵀ Q (m − β_ref)
    logdet_post: jnp.ndarray     # () ln det(G + Q)
    logdet_prior: jnp.ndarray    # () ln det Q


@partial(jax.jit, static_argnames=("with_variance",))
def posterior(G_band: jnp.ndarray, b: jnp.ndarray, chi2_0: jnp.ndarray, beta0: jnp.ndarray,
              prior: StellarPrior, hyper: Hyper, with_variance: bool = False) -> Posterior:
    """Template posterior and evidence from the accumulated normal equations.

    ``G_band``, ``b`` and ``chi2_0`` come from :func:`normal_equations` (summed over
    nights) at the expansion point ``beta0``. No pixel sees two orders, so every
    order is its own block-tridiagonal system (:mod:`~enuma.inference.banded`).
    """
    def one_order(G_band, b, beta0, beta_ref, envelope, real, sigma, alpha, ell):
        n_pad, B = G_band.shape
        K = n_pad // B
        h = prior.h_kms
        d = jnp.where(real, jnp.sqrt(sigma ** 2 + (alpha * envelope) ** 2), 1.0)

        # Q = D⁻¹ Q_ℓ D⁻¹, band by band.
        q_ell = _matern_band(real, h, ell, B)
        d1 = jnp.concatenate([d[1:], jnp.ones(1)])
        d2 = jnp.concatenate([d[2:], jnp.ones(2)])
        q_band = q_ell.at[:, 0].divide(d * d).at[:, 1].divide(d * d1).at[:, 2].divide(d * d2)
        Qd, Qs = band_to_blocks(q_band)
        Gd, Gs = band_to_blocks(G_band)

        # ln det Q = ln det Q_ℓ − 2 Σ ln d (Q_ℓ factored after Jacobi scaling).
        Ed, Es, es = jacobi_scale(*band_to_blocks(q_ell))
        logdet_prior = (block_logdet(block_cholesky(Ed, Es)[0]) - 2.0 * jnp.sum(jnp.log(es))
                        - 2.0 * jnp.sum(jnp.log(d)))

        Pd, Ps, ps = jacobi_scale(Gd + Qd, Gs + Qs)
        Ld, Ls = block_cholesky(Pd, Ps)
        rhs = b.reshape(K, B) + block_matvec(Qd, Qs, (beta_ref - beta0).reshape(K, B))
        delta = ps * block_solve(Ld, Ls, ps * rhs)                  # (K, B)
        chi2_shift = (-2.0 * jnp.sum(delta * b.reshape(K, B))
                      + jnp.sum(delta * block_matvec(Gd, Gs, delta)))
        mean = beta0 + delta.reshape(-1)
        dm = (mean - beta_ref).reshape(K, B)
        penalty = jnp.sum(dm * block_matvec(Qd, Qs, dm))
        logdet_post = block_logdet(Ld) - 2.0 * jnp.sum(jnp.log(ps))
        if with_variance:
            var = (ps ** 2 * block_inverse_diag(Ld, Ls)).reshape(-1)
            sigma_post = jnp.where(real, jnp.sqrt(var), jnp.nan)
        else:
            sigma_post = jnp.full(n_pad, jnp.nan)
        return mean, sigma_post, d, chi2_shift, penalty, logdet_post, logdet_prior

    hv = hyper_values(hyper)
    mean, sig, d, chi2_shift, pen, ld_post, ld_prior = jax.vmap(one_order)(
        G_band, b, beta0, prior.beta_ref, prior.envelope, prior.real,
        hv["sigma"], hv["alpha"], hv["ell_kms"])
    per_order = chi2_shift + pen + ld_post - ld_prior
    return Posterior(mean=mean, sigma=sig, prior_sigma=d, neg2_lnz=chi2_0 + jnp.sum(per_order),
                     neg2_lnz_order=per_order, chi2=chi2_0 + jnp.sum(chi2_shift),
                     penalty=jnp.sum(pen), logdet_post=jnp.sum(ld_post),
                     logdet_prior=jnp.sum(ld_prior))


@partial(jax.jit, static_argnames=("n_iter",))
def fit_hyperparameters(G_band: jnp.ndarray, b: jnp.ndarray, beta0: jnp.ndarray,
                        prior: StellarPrior, hyper0: Hyper, n_iter: int = 20):
    """Maximise the evidence over the prior's hyperparameters with L-BFGS.

    The objective is the :func:`posterior`'s −2 ln Z without the χ² at ``beta0``, so
    it never re-runs the forward model. A backtracking line search keeps each
    iteration to a few objective values and one gradient. Returns
    ``(hyper, objective trace (n_iter,))``.
    """
    loss = lambda h: posterior(G_band, b, 0.0, beta0, prior, h).neg2_lnz
    # atol absorbs float32 rounding of the ~10⁵–10⁶ objective near the optimum.
    solver = optax.lbfgs(linesearch=optax.scale_by_backtracking_linesearch(
        max_backtracking_steps=15, atol=0.1, store_grad=True))
    value_and_grad = optax.value_and_grad_from_state(loss)

    def step(carry, _):
        h, state = carry
        value, grad = value_and_grad(h, state=state)
        updates, state = solver.update(grad, state, h, value=value, grad=grad, value_fn=loss)
        return (optax.apply_updates(h, updates), state), value

    (hyper, _), trace = jax.lax.scan(step, (hyper0, solver.init(hyper0)), None, length=n_iter)
    return hyper, trace


# ---------------------------------------------------------------------------
# The star step
# ---------------------------------------------------------------------------

class _Night(NamedTuple):
    """One night as the star step uses it."""
    context: ModelContext     # template mode, without the template
    config: ModelConfig
    layout: Layout
    flux: jnp.ndarray         # (N, O, P) observed flux, 0 where masked
    w: jnp.ndarray            # (N, O, P) inverse variances, 0 where masked
    geom: NightGeometry
    spec: ProbeSpec


def _max_wave_shift_pix(wave_coeffs, ctx: ModelContext, config: ModelConfig) -> float:
    """Largest wavelength-solution shift (pixels) of ``wave_coeffs`` (``(O, k)``, or
    ``(N, O, k)`` per exposure), with the coefficients bounded as the model uses them."""
    coeffs = np.asarray(bounded(jnp.asarray(wave_coeffs), 0.0, jnp.asarray(config.wave_prior_pix)))
    coeffs = coeffs.reshape((-1,) + coeffs.shape[-2:])
    x = np.asarray(ctx.obs_wave_norm)                              # (O, P)
    shifts = [legendre_polyval(c, x[o]) for exp in coeffs for o, c in enumerate(exp)]
    return float(np.max(np.abs(shifts)))


def _night_on_grid(problem, wave: np.ndarray, model_wave: np.ndarray, flux: jnp.ndarray,
                   w: jnp.ndarray, grid: StellarGrid) -> _Night:
    """One night on the node grid: the two nodes every model-grid sample interpolates,
    where each order's nodes start, and the static sizes of its normal equations.
    ``problem`` is the night's :class:`~enuma.inference.fit.FitProblem`, ``wave`` its
    observed and ``model_wave`` its model grid, ``flux`` and ``w`` its data and weights."""
    h_ln = grid.stride * grid.dlnlam
    lam_node0 = np.exp(grid.lnlam0 + grid.stride * grid.node_lo * grid.dlnlam)
    g0 = int(round((np.log(model_wave[0]) - grid.lnlam0) / grid.dlnlam))
    qs, os_, js, ws = [], [], [], []
    for o in range(grid.node_lo.size):
        g = np.arange(grid.stride * grid.node_lo[o],
                      grid.stride * (grid.node_lo[o] + grid.n_nodes[o] - 1) + 1)
        t = (g - grid.stride * grid.node_lo[o]) / grid.stride
        j = np.minimum(np.floor(t).astype(np.int64), grid.n_nodes[o] - 2)
        qs.append(g - g0)
        os_.append(np.full(g.size, o))
        js.append(j)
        ws.append(t - j)
    # Each order's reference wavelength, as the setup computes it.
    starts = np.asarray(problem.context.order_start_idx, np.int64)
    order_ref = 0.5 * (model_wave[starts] + model_wave[starts + int(problem.config.order_size) - 1])
    geom = NightGeometry(
        phi_q=jnp.asarray(np.concatenate(qs), jnp.int32),
        phi_o=jnp.asarray(np.concatenate(os_), jnp.int32),
        phi_j=jnp.asarray(np.concatenate(js), jnp.int32),
        phi_w=jnp.asarray(np.concatenate(ws), jnp.float32),
        lam_node0=jnp.asarray(lam_node0, jnp.float32),
        ref_minus_node0=jnp.asarray(order_ref - lam_node0, jnp.float32),
        n_nodes=jnp.asarray(grid.n_nodes, jnp.int32))
    step = float(np.max(np.diff(np.log(wave), axis=1))) / h_ln   # widest pixel, in nodes
    window = 8 * math.ceil((grid.block + (_CHUNK_PIXELS - 1) * step * 1.25 + 8) / 8)
    spec = ProbeSpec(block=grid.block, chunk=_CHUNK_PIXELS, window=window,
                     n_pad=grid.n_pad, n_model=int(model_wave.size), h_ln=float(h_ln))
    return _Night(problem.context, problem.config, problem.layout, flux, w, geom, spec)


def _reference_on_nodes(fc: FitConfig, grid: StellarGrid, vsini_kms: float) -> np.ndarray:
    """The prior's mean, the reference spectrum on the nodes (``stellar_reference``:
    "flat", "newera", normalised like the fixed template and rotated by ``vsini_kms``,
    or a two-column file of rest-frame wavelength (nm) and normalised flux); 1 on the
    padded nodes."""
    ref = fc.stellar_reference
    beta_ref = np.ones(grid.real.shape)
    if ref == "newera":
        if fc.stellar_teff is None or fc.stellar_logg is None:
            raise ValueError("stellar_reference='newera' needs stellar_teff and stellar_logg "
                             "(or use stellar_reference='flat').")
        pad = 0.01 * (np.nanmax(grid.wave) - np.nanmin(grid.wave))
        s_wave, s_flux = fetch_phoenix_spectrum(
            fc.stellar_teff, fc.stellar_logg, fc.stellar_feh, fc.stellar_alpha,
            grid=fc.stellar_grid, wave_min_nm=float(np.nanmin(grid.wave)) - pad,
            wave_max_nm=float(np.nanmax(grid.wave)) + pad, cache_dir=fc.cache_dir)
        s_norm = normalize_template(s_wave, s_flux)
        half = int(fc.stellar_rot_half_width)
        for o in range(grid.node_lo.size):
            # A fine lattice around the order's nodes, rotated like the fixed template.
            g = np.arange(grid.stride * grid.node_lo[o] - half - 2,
                          grid.stride * (grid.node_lo[o] + grid.n_nodes[o]) + half + 3)
            fine = np.interp(np.exp(grid.lnlam0 + g * grid.dlnlam), s_wave, s_norm,
                             left=1.0, right=1.0)
            fine = np.asarray(apply_stellar(jnp.asarray(fine, jnp.float32),
                                            grid.dlnlam * C_KMS, 0.0,
                                            max(float(vsini_kms), 1e-3), half_width=half,
                                            epsilon=fc.stellar_epsilon))
            idx = grid.stride * (grid.node_lo[o] + np.arange(grid.n_nodes[o])) - g[0]
            beta_ref[o, :grid.n_nodes[o]] = fine[idx]
    elif ref != "flat":
        table = np.loadtxt(ref, comments="#", dtype=np.float64)
        for o in range(grid.node_lo.size):
            n = grid.n_nodes[o]
            beta_ref[o, :n] = np.interp(grid.wave[o, :n], table[:, 0], table[:, 1],
                                        left=1.0, right=1.0)
    return beta_ref


def _envelope(beta_ref: np.ndarray, grid: StellarGrid, fc: FitConfig) -> np.ndarray:
    """The prior's line-depth envelope: ``|1 − β_ref|`` on the real nodes, smoothed over
    the prior's length scale ``stellar_gp_length_kms``."""
    sigma_nodes = fc.stellar_gp_length_kms / grid.h_kms
    width = max(1, int(math.ceil(4 * sigma_nodes)))
    kernel = np.exp(-0.5 * (np.arange(-width, width + 1) / sigma_nodes) ** 2)
    kernel /= kernel.sum()
    return np.stack([np.convolve(row, kernel, mode="same")
                     for row in np.abs(1.0 - beta_ref) * grid.real])


class TemplateSolver:
    """The learned template over the rounds of :func:`~enuma.inference.fit.fit_nights`.

    Setting it up lays the node grid over every night's pixels, links each night's
    model grid to the nodes, and builds the prior about the reference spectrum. Each
    round then calls :meth:`solve` for the star step, :meth:`continuum` to refit a
    night's continuum to the new template, and :meth:`context` for the model context
    that carries the template into the telluric step. :meth:`result` returns the
    learned template.

    Args:
        problems: per night, the :class:`~enuma.inference.fit.FitProblem` in template
            mode, of which the solver uses ``context``, ``config``, ``layout``,
            ``obs_flux``, ``obs_err`` and ``obs_mask``, as
            :func:`~enuma.inference.fit.fit_nights` builds them.
        waves: per night, the observed ``(O, P)`` wavelengths (nm).
        params: per night, the starting tellurics; their wavelength-solution shifts
            set the node margins.
        fit_config: the fit configuration; its ``stellar_*`` knobs apply.
        opacities: the opacity grids the contexts were built from.
        rv_kms: the systemic RV that defines the template's rest frame.
        vsini_kms: the rotation of a NewEra reference spectrum (km/s).
    """

    def __init__(self, problems: Sequence, waves: Sequence[np.ndarray],
                 params: Sequence[ModelParameters], fit_config: FitConfig, *, opacities,
                 rv_kms: float, vsini_kms: float):
        fc = fit_config
        self.rv_kms = float(rv_kms)
        self.n_steps = 0
        waves = [np.asarray(w, np.float64) for w in waves]
        model_waves = [opacities_for(opacities, w)[1] for w in waves]
        velocities = [self.rv_kms + np.asarray(p.context.baryrv, np.float64) for p in problems]

        if fc.dry_vmr_per_exposure or fc.temperature_per_exposure:
            logger.warning(
                "stellar_model='gp' with dry_vmr_per_exposure=%s / temperature_per_exposure=%s: "
                "anything fitted per exposure can trade exactly with the template within a "
                "night (see 'Learning the stellar spectrum' in the docs). Sharing them over the "
                "night is recommended.", fc.dry_vmr_per_exposure, fc.temperature_per_exposure)
        v_min = min(float(np.min(np.abs(v))) for v in velocities)
        if v_min < _LOW_VELOCITY_KMS:
            logger.warning("The star moves only %.1f km/s relative to the observatory; stellar "
                           "and telluric lines of the same molecules overlap, which weakens "
                           "their separation.", v_min)

        # The data: finite flux and inverse-variance weights, 0 where masked or invalid.
        obs = []
        for p in problems:
            ok = p.obs_mask & jnp.isfinite(p.obs_flux) & jnp.isfinite(p.obs_err) & (p.obs_err > 0)
            w = jnp.where(ok, 1.0 / jnp.where(ok, p.obs_err, 1.0) ** 2, 0.0).astype(jnp.float32)
            obs.append((jnp.where(ok, p.obs_flux, 0.0).astype(jnp.float32), w))

        # The node grid. Its margins absorb the starting wavelength-solution shifts, with
        # room for the refits.
        shift = max(_max_wave_shift_pix(q.wave_coeffs, p.context, p.config)
                    for q, p in zip(params, problems))
        self.margin_pix = max(16.0, 1.5 * shift + 8.0)
        self.grid = grid = build_stellar_grid(
            model_waves, waves, velocities, node_kms=fc.stellar_node_kms,
            lsf_kernel_width=problems[0].config.lsf_kernel_width, wave_shift_pix=self.margin_pix,
            obs_valid=[np.asarray(w) > 0 for _, w in obs])

        self.nights = [_night_on_grid(p, wave, mw, flux, w, grid)
                       for p, wave, mw, (flux, w) in zip(problems, waves, model_waves, obs)]

        # The prior about the reference spectrum, with its line-depth envelope.
        real = grid.real
        beta_ref = _reference_on_nodes(fc, grid, vsini_kms)
        envelope = _envelope(beta_ref, grid, fc)
        self.prior = StellarPrior(jnp.asarray(np.where(real, beta_ref, 1.0), jnp.float32),
                                  jnp.asarray(np.where(real, envelope, 0.0), jnp.float32),
                                  jnp.asarray(real), jnp.asarray(grid.h_kms, jnp.float32))

        # The hyperparameters start from the stellar_* knobs, with envelope weight 1, and
        # the template at the reference.
        n_orders = grid.node_lo.size
        self.hyper = Hyper(log_sigma=jnp.full(n_orders, math.log(fc.stellar_gp_sigma), jnp.float32),
                           log_alpha=jnp.zeros(n_orders, jnp.float32),
                           log_ell=jnp.full(n_orders, math.log(fc.stellar_gp_length_kms),
                                            jnp.float32))
        self.beta = self.prior.beta_ref
        self.post: Optional[Posterior] = None

    def solve(self, params: Sequence[ModelParameters], *, final: bool = False) -> dict:
        """A star step at the tellurics ``params``, one per night.

        Accumulates every night's normal equations at the current template, refits
        the hyperparameters by the evidence and moves the template to the posterior
        mean; ``final`` also computes its error bars. Returns the evidence terms
        (``neg2_lnz``, ``chi2``, ``penalty``, ``logdet_post``, ``logdet_prior``) and
        the hyperparameters (``sigma``, ``alpha``, ``ell_kms``, per order).
        """
        t0 = time.time()
        G = b = chi2_0 = None
        for night, p in zip(self.nights, params):
            Gn, bn, cn, overflow = normal_equations(p, night.context, night.config, night.layout,
                                                    night.flux, night.w, self.beta,
                                                    night.geom, night.spec)
            if bool(overflow):
                shift = _max_wave_shift_pix(p.wave_coeffs, night.context, night.config)
                raise RuntimeError(
                    "An unmasked pixel's template window fell outside its order's nodes: "
                    f"the fitted wavelength-solution shifts (up to {shift:.1f} pixels) "
                    f"outgrew the template's node margins ({self.margin_pix:.0f} pixels, less "
                    "where neighbouring orders split the nodes between them).")
            G, b, chi2_0 = (Gn, bn, cn) if G is None else (G + Gn, b + bn, chi2_0 + cn)
        t1 = time.time()
        # The hyperparameters follow the tellurics: refit them in every star step.
        hyper0 = self.hyper
        self.hyper, _ = fit_hyperparameters(G, b, self.beta, self.prior, hyper0)
        post = posterior(G, b, chi2_0, self.beta, self.prior, self.hyper, with_variance=final)

        if not (np.isfinite(float(post.neg2_lnz)) and bool(jnp.all(jnp.isfinite(post.mean)))):
            # Stop here and name where the NaN starts: left alone, it would surface only
            # in the next telluric step, as an invalid model flux.
            def bad(*arrays):              # orders with a non-finite entry in any array
                ok = [np.isfinite(np.asarray(a)).reshape(len(a), -1).all(axis=1) for a in arrays]
                return np.flatnonzero(~np.all(ok, axis=0)).tolist()

            if bad(G, b) or not np.isfinite(float(chi2_0)):
                where = f"the normal equations (orders {bad(G, b)}, χ² {float(chi2_0)})"
            elif bad(*self.hyper):
                start = bad(posterior(G, b, chi2_0, self.beta, self.prior, hyper0).neg2_lnz_order)
                where = (f"the evidence fit, already at its starting point in orders {start}"
                         if start else
                         "the evidence fit, which stepped from finite hyperparameters to NaN")
            else:
                where = f"the posterior (orders {bad(post.mean, post.neg2_lnz_order)})"
            raise FloatingPointError(f"Star step {self.n_steps}: the template is not finite; "
                                     f"the NaN starts in {where}.")
        t2 = time.time()

        hv = {k: np.asarray(v) for k, v in hyper_values(self.hyper).items()}
        logger.info("Star step %d: -2lnZ = %.1f, chi2 = %.1f; median over orders: "
                    "ell = %.2f km/s, sigma = %.3f, alpha = %.2f (normal equations %.0f s, "
                    "evidence and solve %.0f s).", self.n_steps, float(post.neg2_lnz),
                    float(post.chi2), float(np.median(hv["ell_kms"])),
                    float(np.median(hv["sigma"])), float(np.median(hv["alpha"])),
                    t1 - t0, t2 - t1)
        self.beta, self.post = post.mean, post
        self.n_steps += 1
        return dict(neg2_lnz=float(post.neg2_lnz), chi2=float(post.chi2),
                    penalty=float(post.penalty), logdet_post=float(post.logdet_post),
                    logdet_prior=float(post.logdet_prior), **hv)

    def continuum(self, i: int, params: ModelParameters) -> jnp.ndarray:
        """Night ``i``'s continuum weights refitted to the current template, which they
        enter linearly (:func:`refit_continuum`)."""
        night = self.nights[i]
        return refit_continuum(params, self.context(i), night.config, night.layout,
                               night.flux, night.w)

    def context(self, i: int) -> ModelContext:
        """Night ``i``'s model context, carrying the current template on its model grid."""
        night = self.nights[i]
        return night.context._replace(
            stellar_template=nodes_to_grid(self.beta, night.geom, night.spec.n_model))

    def result(self) -> "StellarTemplate":
        """The template of the last star step, with error bars if that step had them."""
        post, real = self.post, self.grid.real
        nan = lambda x: np.where(real, np.asarray(x), np.nan)
        return StellarTemplate(
            wave=self.grid.wave, flux=nan(post.mean), sigma=nan(post.sigma),
            prior_sigma=nan(post.prior_sigma), reference=nan(self.prior.beta_ref),
            hyper={k: np.asarray(v) for k, v in hyper_values(self.hyper).items()},
            neg2_lnz=float(post.neg2_lnz), neg2_lnz_order=np.asarray(post.neg2_lnz_order),
            rv_kms=self.rv_kms)


class StellarTemplate(NamedTuple):
    """The learned stellar spectrum on its rest-frame nodes (one row per order).

    Padded nodes carry NaN wavelengths; mask them with ``np.isfinite(wave)``.
    """
    wave: np.ndarray           # (O, n_pad) rest-frame wavelength (nm)
    flux: np.ndarray           # (O, n_pad) posterior mean
    sigma: np.ndarray          # (O, n_pad) posterior standard deviation
    prior_sigma: np.ndarray    # (O, n_pad) prior standard deviation
    reference: np.ndarray      # (O, n_pad) reference spectrum, the prior mean
    hyper: dict                # sigma, alpha, ell_kms, each (O,)
    neg2_lnz: float            # −2 ln Z, without the data-only Σ ln 2πσ²
    neg2_lnz_order: np.ndarray  # (O,) per-order part (without χ² at the expansion point)
    rv_kms: float              # systemic RV defining the rest frame

    def save(self, path: str) -> None:
        """Write every field to an ``.npz`` file."""
        np.savez(path, wave=self.wave, flux=self.flux, sigma=self.sigma,
                 prior_sigma=self.prior_sigma, reference=self.reference,
                 neg2_lnz=self.neg2_lnz, neg2_lnz_order=self.neg2_lnz_order,
                 rv_kms=self.rv_kms, **{f"hyper_{k}": np.asarray(v) for k, v in self.hyper.items()})
