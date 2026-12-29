"""The learned stellar template (``stellar_model="gp"``): a Gaussian-process spectrum,
integrated out exactly.

The template is a row of node values ``β`` per order in the stellar rest frame, joined by
straight lines. At fixed tellurics the model of exposure ``n`` is affine in ``β``:
``model_n(β) = model_n(β⁰) + A_n (β − β⁰)``. Under the prior ``β ~ N(β_ref, Q⁻¹)``, a
Matérn-3/2 field about the reference spectrum with a banded precision ``Q``, the
posterior mean ``m`` solves::

    (G + Q)(m − β⁰) = b + Q(β_ref − β⁰),
    G = Σ_n A_nᵀ W_n A_n,   b = Σ_n A_nᵀ W_n r_n

with ``W_n`` the inverse noise variances and ``r_n`` the residuals at ``β⁰``. The
evidence, ``−2 ln Z = χ²(m) + (m − β_ref)ᵀ Q (m − β_ref) + ln det(G + Q) − ln det Q``
up to a data-only constant, sets the prior's hyperparameters. :class:`TemplateSolver`
runs the star step of :func:`~enuma.inference.fit.fit_nights`.
"""

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.ndimage import gaussian_filter1d

from enuma.config import FitConfig
from enuma.constants import C_KMS
from enuma.inference.banded import (
    band_to_blocks,
    block_cholesky,
    block_inverse_diag,
    block_logdet,
    block_matvec,
    block_solve,
    jacobi_scale,
)
from enuma.model.forward import forward_model
from enuma.model.instrument import legendre_polyval
from enuma.model.opacity import opacity_wave_grid
from enuma.model.setup import lsf_kernel
from enuma.model.stellar import apply_stellar, newera_template, rotation_half_width
from enuma.observation import Spectra
from enuma.state import ModelConfig, ModelContext, ModelParameters, exposure_inputs, exposure_slice

__all__ = [
    "StellarTemplate",
    "TemplateSolver",
    "mask_order_overlaps",
]

logger = logging.getLogger(__name__)

# Pixels per chunk when accumulating G (each chunk is one small dense product).
_CHUNK_PIXELS = 32
# Least margin (pixels) the nodes leave for the fitted wavelength-solution shift.
_WAVE_SHIFT_MARGIN_PIX = 16.0
# Quadrature points for the Matérn normalisation integral.
_N_QUAD = 4096
# L-BFGS iterations of the evidence fit.
_HYPER_ITERATIONS = 20
# Bounds that keep the hyperparameters in a sane range during their fit, in the order of
# the fields of Hyper. ℓ below ~1 km/s (the thermal width of stellar lines) stops being
# line-like; above ~10 km/s the template would start to take over continuum-scale structure.
_HYPER_BOUNDS = {"sigma": (1e-4, 2.0), "alpha": (1e-4, 10.0), "ell_kms": (1.0, 10.0)}
# Below this |star − observatory| velocity, stellar and telluric lines of the same
# molecule overlap within ~1 LSF width.
_LOW_VELOCITY_KMS = 3.0


# ---------------------------------------------------------------------------
# The template nodes, and the order overlaps they cannot hold
# ---------------------------------------------------------------------------

class TemplateNodes(NamedTuple):
    """The template's rest-frame nodes, one row per order padded to ``n_pad`` nodes.

    Node ``j`` of order ``o`` sits at index ``stride·(node_lo[o] + j)`` of the model's
    lattice, uniform in ln λ: ``ln λ = lnlam0 + stride·(node_lo[o] + j)·dlnlam``. Padded
    nodes see no data and carry a unit prior, so they drop out of every result.
    """

    #: ln λ (nm) of lattice index 0.
    lnlam0: float
    #: Lattice step in ln λ.
    dlnlam: float
    #: Lattice samples per node.
    stride: int
    #: ``(O,)`` lattice node index of each order's first node.
    node_lo: np.ndarray
    #: ``(O,)`` real nodes per order.
    n_nodes: np.ndarray
    #: Block size, the number of node groups (one JVP each).
    block: int
    #: Nodes per order row, a multiple of ``block``.
    n_pad: int
    #: Node spacing (km/s).
    h_kms: float
    #: ``(O, n_pad)`` rest-frame node wavelengths (nm), NaN on padded nodes.
    wave: np.ndarray
    #: ``(O, n_pad)`` real (unpadded) nodes.
    real: np.ndarray


def _node_sizes(model_wave: np.ndarray, obs_waves: Sequence[np.ndarray], node_kms: float,
                lsf_kernel_width: int) -> tuple[float, int, float, int, int]:
    """The sizes of nodes ``node_kms`` apart on the ln λ lattice of ``model_wave`` (nm), for
    the pixels ``obs_waves`` (one ``(O, P)`` array per night): ``(dlnlam, stride,
    pix_samples, block, room)``, the lattice step in ln λ, the lattice samples per node, the
    widest pixel in lattice samples, the block size, and the nodes a split between two
    orders leaves beyond the outermost pixel of each (half a probe window, plus 2)."""
    mw = np.asarray(model_wave)
    dlnlam = float((np.log(mw[-1]) - np.log(mw[0])) / (mw.size - 1))
    stride = max(1, int(round(node_kms / (dlnlam * C_KMS))))
    pix_samples = max(float(np.max(np.diff(np.log(w), axis=1)))
                      for w in obs_waves) / dlnlam
    support = lsf_kernel_width + math.ceil(pix_samples) + 4     # model samples a pixel sees
    # The nodes a pixel sees, with 6 to spare, in multiples of 8.
    block = 8 * math.ceil((math.ceil(support / stride) + 6) / 8)
    return dlnlam, stride, pix_samples, block, block // 2 + 2


def template_nodes(model_waves: Sequence[np.ndarray], obs_waves: Sequence[np.ndarray],
                   velocities: Sequence[np.ndarray], *, node_kms: float,
                   lsf_kernel_width: int, wave_shift_pix: float,
                   obs_valid: Sequence[np.ndarray]) -> TemplateNodes:
    """The rest-frame nodes for one or several nights of the same instrument setting.

    Args:
        model_waves: per night, the model wavelengths (nm), slices of one opacity lattice
            uniform in ln λ.
        obs_waves: per night, the ``(O, P)`` observed wavelengths (nm).
        velocities: per night, the ``(N,)`` stellar velocities relative to the
            observatory, systemic RV plus barycentric term (km/s).
        node_kms: the node spacing, rounded to whole lattice samples.
        lsf_kernel_width: the LSF kernel's extent in lattice samples (sets the block size).
        wave_shift_pix: the largest wavelength-solution shift (pixels) the nodes must
            reach beyond the observed span.
        obs_valid: per night, the ``(O, P)`` or ``(N, O, P)`` valid pixels (valid in any
            exposure counts). Two orders too close for each to have its own nodes, such
            as overlapping orders, are split between their valid pixels instead
            (:func:`mask_order_overlaps` masks them apart); other order edges keep their
            full pixel span. An order without valid pixels gets the nodes that the others
            leave of its span, if any.
    """
    # The widest pixel sets the block size and the node margins.
    dlnlam, stride, pix_samples, block, room = _node_sizes(model_waves[0], obs_waves,
                                                           node_kms, lsf_kernel_width)
    lnlam0 = float(np.log(np.asarray(model_waves[0])[0]))
    starts = [(np.log(np.asarray(mw)[0]) - lnlam0) / dlnlam for mw in model_waves]
    if any(abs(g - round(g)) > 1e-3 for g in starts):
        raise ValueError("The nights' model grids are not slices of one opacity lattice.")
    h_ln, h_kms = stride * dlnlam, stride * dlnlam * C_KMS
    margin = room + math.ceil(wave_shift_pix * pix_samples / stride)

    # Every order's rest-frame span over every night and exposure, in node units from
    # lnlam0: of all its pixels (t), and of its valid ones (v), infinite when it has none.
    t_lo, t_hi, v_lo, v_hi = [], [], [], []
    for w, v, valid in zip(obs_waves, velocities, obs_valid):
        lnw = np.log(w)                        # (O, P)
        u = np.log1p(np.asarray(v) / C_KMS)    # (N,)
        ok = np.asarray(valid, bool).reshape((-1,) + lnw.shape).any(axis=0)
        t_lo.append((lnw.min(axis=1) - u.max() - lnlam0) / h_ln)
        t_hi.append((lnw.max(axis=1) - u.min() - lnlam0) / h_ln)
        v_lo.append((np.where(ok, lnw, np.inf).min(axis=1) - u.max() - lnlam0) / h_ln)
        v_hi.append((np.where(ok, lnw, -np.inf).max(axis=1) - u.min() - lnlam0) / h_ln)
    t_min, t_max = np.min(t_lo, axis=0), np.max(t_hi, axis=0)
    v_min, v_max = np.min(v_lo, axis=0), np.max(v_hi, axis=0)
    node_lo = (np.floor(t_min) - margin).astype(np.int64)
    node_hi = (np.ceil(t_max) + margin).astype(np.int64)

    # Neighbouring orders (e.g. adjacent detectors) whose margins overlap split the
    # gap at the midpoint between their pixels: no pixel sees that far. Two orders can
    # each have their own nodes if their margins don't meet, or if that midpoint leaves
    # `room` nodes on both sides. Orders too close for that, overlapping ones say, are
    # tried again with their valid pixels only.
    order = np.argsort(t_min)
    order = order[np.isfinite(v_min[order])]              # the orders with valid pixels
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
                "enuma.inference.stellar.mask_order_overlaps does (fit_nights applies it).")
        if valid_only:
            node_hi[a] = int(np.ceil(hi)) + margin
            node_lo[b] = int(np.floor(lo)) - margin
        if node_hi[a] >= node_lo[b]:
            node_hi[a], node_lo[b] = int(mid) - 1, int(mid)
    by_start = order[np.argsort(node_lo[order])]
    clash = np.nonzero(node_hi[by_start[:-1]] >= node_lo[by_start[1:]])[0]
    if clash.size:
        a, b = by_start[clash[0]], by_start[clash[0] + 1]
        raise NotImplementedError(f"The template nodes of orders {a} and {b} overlap: an "
                                  "order overlapping more than its neighbours is not supported.")
    # No pixel needs the nodes of the other orders: each keeps those that the orders placed
    # before it leave of its span, and reads their template in the rest.
    placed = list(order)
    for o in np.flatnonzero(~np.isfinite(v_min)):
        for a in placed:
            if node_lo[a] > node_lo[o]:
                node_hi[o] = min(node_hi[o], node_lo[a] - 1)
            else:
                node_lo[o] = max(node_lo[o], node_hi[a] + 1)
        if node_hi[o] > node_lo[o]:
            placed.append(o)
        else:
            node_hi[o] = node_lo[o] - 1                    # none
    n_nodes = node_hi - node_lo + 1
    for g0, mw in zip(starts, model_waves):
        if (np.any(stride * node_lo < round(g0))
                or np.any(stride * node_hi > round(g0) + np.asarray(mw).size - 1)):
            raise ValueError("Template nodes fall outside the model grid; the orders are "
                             "too close to the edge of the loaded opacity range.")

    n_pad = block * math.ceil(n_nodes.max() / block)
    j = np.arange(n_pad)[None, :]
    real = j < n_nodes[:, None]
    wave = np.where(real, np.exp(lnlam0 + stride * (node_lo[:, None] + j) * dlnlam), np.nan)
    logger.info("Stellar template: %d orders × ≤%d nodes at %.3f km/s, blocks of %d.",
                n_nodes.size, int(n_nodes.max()), h_kms, block)
    return TemplateNodes(lnlam0, dlnlam, stride, node_lo, n_nodes, block, n_pad, h_kms,
                         wave, real)


def mask_order_overlaps(datasets: Spectra | Sequence[Spectra], fit_config: FitConfig, *,
                        model_wave: np.ndarray | None = None) -> Spectra | list[Spectra]:
    """Mask where orders overlap, so that the learned template can give each order its own
    nodes.

    For every pair of neighbouring orders too close for that, it masks in every exposure
    the overlap in the order with less S/N there (``Σ (flux/err)²`` over all exposures and
    nights), then, if their unmasked pixels are still too close, the last pixels of the
    bluer order or the first of the redder one, whichever carry less S/N. The gap the
    template needs allows for the largest wavelength shift with every coefficient within
    :data:`~enuma.priors.POLYNOMIAL_N_SIGMA` σ of its ``priors.wave_shift`` mean, and for
    the spread of the barycentric velocities. Whole wavelength ranges are masked, whatever
    their flux, and what is masked is logged. :func:`~enuma.inference.fit.fit_nights`
    applies this itself; applying it twice changes nothing.

    Args:
        datasets: the :class:`~enuma.observation.Spectra` of a night, or a list of
            nights, which are all masked at the same wavelengths.
        fit_config: the fit's configuration: its node spacing, LSF kernel, and
            wavelength-shift and RV priors apply.
        model_wave: the opacity wavelength grid (nm); read from the opacity files when
            omitted.

    Returns:
        Copies of the nights, one ``Spectra`` or a list like ``datasets``, with the extra
        pixels masked in ``mask``.
    """
    single = isinstance(datasets, Spectra)
    nights = [datasets] if single else list(datasets)
    shapes = {d.wave.shape for d in nights}
    if len(shapes) != 1:
        raise NotImplementedError("All nights must share the instrument setting (same "
                                  f"order/pixel layout); got shapes {sorted(shapes)}.")
    waves = [d.wave for d in nights]
    lnw = np.stack([np.log(w) for w in waves])                    # (nights, O, P)
    O, P = lnw.shape[1:]
    # The nights list the same orders in the same sequence: the centre of each lies in its
    # span of the first night.
    centre = 0.5 * (lnw.min(axis=2) + lnw.max(axis=2))            # (nights, O)
    moved = np.argwhere((centre < lnw[0].min(axis=1)) | (centre > lnw[0].max(axis=1)))
    if moved.size:
        i, o = moved[0]
        raise ValueError(
            f"Order {o} of night {i} spans {waves[i][o].min():.0f}–{waves[i][o].max():.0f} nm, "
            f"that of night 0 {waves[0][o].min():.0f}–{waves[0][o].max():.0f} nm: every night "
            "must list the same orders in the same sequence (Spectra.take_orders reorders "
            "them).")

    # Any pixel the data keep counts: whatever else the fit masks only moves the
    # orders' unmasked edges further apart. The barycentric term is the one the fit
    # will use: stored, else from the target coordinates and times, else zero.
    valid = np.zeros(lnw.shape, bool)          # kept in any exposure
    snr2 = np.zeros(lnw.shape)                 # Σ (flux/err)² over the exposures
    u = []                                     # ln(1 + v/c) of every exposure
    for i, d in enumerate(nights):
        flux = d.flux.reshape(-1, O, P)
        err = d.err.reshape(-1, O, P)
        mask = d.mask.reshape(-1, O, P)
        ok = mask & np.isfinite(flux) & np.isfinite(err) & (err > 0)
        valid[i] = ok.any(axis=0)
        snr2[i] = ((np.where(ok, flux, 0.0) / np.where(ok, err, 1.0)) ** 2).sum(axis=0)
        bary = np.atleast_1d(d.meta.barycentric_rv(n_exp=len(flux)))
        u.append(np.log1p((fit_config.priors.rv.mean + bary) / C_KMS))

    # Sizes as in template_nodes. The gap the template needs leaves room for the
    # wavelength shift on each side, and the velocity spread widens every gap.
    if model_wave is None:
        model_wave = opacity_wave_grid(fit_config.species, opacity_dir=fit_config.opacity_dir)
    dv_kms = float(np.median(np.diff(np.log(model_wave))) * C_KMS)
    dlnlam, stride, pix_samples, _, room = _node_sizes(model_wave, waves,
                                                       fit_config.stellar_node_kms,
                                                       lsf_kernel(fit_config, dv_kms)[1])
    h_ln = stride * dlnlam
    shift_pix = (fit_config.priors.wave_shift.polynomial_bound(fit_config.n_wave_coeffs)
                 if fit_config.fit_wave_solution else 0.0)
    spread = float(np.ptp(np.concatenate(u)))
    close = (2 * room + 2) * h_ln + spread    # closer: the nodes need the mask
    need = 2 * (room + math.ceil(shift_pix * pix_samples / stride) + 1) * h_ln + spread
    total = float(snr2.sum()) or 1.0
    cut = np.zeros(lnw.shape, bool)

    def unmasked_edges(a, b):
        """ln λ of the last unmasked pixel of order ``a`` and of the first of order ``b``."""
        keep = valid & ~cut
        return (np.max(lnw[:, a], where=keep[:, a], initial=-np.inf),
                np.min(lnw[:, b], where=keep[:, b], initial=np.inf))

    def mask_weaker(sel):
        """Mask ``sel``, ``{order: pixels}`` of two orders, in the order with less S/N there
        (the first on a tie): ``(order, pixels per exposure, % of the S/N²)``."""
        snr = {o: float(snr2[:, o][s & ~cut[:, o]].sum()) for o, s in sel.items()}
        o = min(snr, key=snr.get)
        n = int((sel[o] & valid[:, o] & ~cut[:, o]).sum(axis=-1).max())
        cut[:, o] |= sel[o]
        return o, n, 100 * snr[o] / total

    n_pairs = 0
    order = np.argsort(lnw.min(axis=(0, 2)))                   # by their bluest pixel
    for a, b in zip(order[:-1], order[1:]):
        if lnw[:, b].min() - lnw[:, a].max() >= close:
            continue                       # far enough apart for their own nodes
        hi, lo = unmasked_edges(a, b)
        if np.isinf(hi) or np.isinf(lo):
            continue
        head, notes = f"Orders {a}/{b} are {(lo - hi) * C_KMS:.0f} km/s apart", []
        if hi >= lo:                       # mask the overlap
            head = f"Orders {a}/{b} overlap by {(hi - lo) * C_KMS:.0f} km/s"
            o, n, share = mask_weaker({b: lnw[:, b] <= hi, a: lnw[:, a] >= lo})
            notes.append(f"masked order {o} there ({n} px, {share:.2f}% of the S/N²)")
            hi, lo = unmasked_edges(a, b)
        short = need - (lo - hi)
        if np.isinf(hi) or np.isinf(lo):
            logger.warning("%s: one of them has no unmasked pixels left.", head)
        elif short > 0:                    # widen the gap
            o, n, share = mask_weaker({a: lnw[:, a] >= hi - short, b: lnw[:, b] <= lo + short})
            notes.append(f"masked order {o}'s {'last' if o == a else 'first'} {n} px "
                         f"({share:.2f}% of the S/N²) to leave the {need * C_KMS:.0f} km/s "
                         "the template needs")
        if notes:
            n_pairs += 1
            logger.info("%s: %s.", head, "; ".join(notes))
        else:
            logger.debug("%s: their unmasked pixels already leave the %.0f km/s the "
                         "template needs.", head, need * C_KMS)

    if n_pairs:
        logger.info("Masked %d pixels per exposure at %d order boundaries (%.1f%% of the "
                    "S/N²) to give each order its own template nodes.",
                    int((cut & valid).sum(axis=(1, 2)).max()), n_pairs,
                    100 * float(snr2[cut].sum()) / total)
    out = [replace(d, mask=d.mask & ~c.reshape((1,) * (d.mask.ndim - 2) + c.shape))
           for d, c in zip(nights, cut)]
    return out[0] if single else out


# ---------------------------------------------------------------------------
# A night on the nodes
# ---------------------------------------------------------------------------

class NodeLayout(NamedTuple):
    """How a night's model grid and pixels meet the nodes (JAX arrays)."""

    #: ``(M,)`` the model-grid samples within an order's nodes.
    phi_q: jnp.ndarray
    #: ``(M,)`` their order.
    phi_o: jnp.ndarray
    #: ``(M,)`` their left node (row index).
    phi_j: jnp.ndarray
    #: ``(M,)`` the weight of their right node.
    phi_w: jnp.ndarray
    #: ``(O,)`` λ (nm) of each order's first node.
    lam_node0: jnp.ndarray
    #: ``(O,)`` each order's reference wavelength minus ``lam_node0`` (nm).
    ref_minus_node0: jnp.ndarray
    #: ``(O,)`` real nodes in each order's row.
    n_nodes: jnp.ndarray


class EquationSizes(NamedTuple):
    """The static sizes of a night's :func:`normal_equations` (hashable: a jit static
    argument)."""

    #: Block size, the number of node groups (one JVP per exposure each).
    block: int
    #: Pixels per chunk.
    chunk: int
    #: Nodes spanned by one chunk's rows.
    window: int
    #: Nodes per order row.
    n_pad: int
    #: Model-grid samples of the night.
    n_model: int
    #: Node spacing in ln λ.
    h_ln: float


def nodes_to_grid(beta: jnp.ndarray, layout: NodeLayout, n_model: int) -> jnp.ndarray:
    """The template on the night's model grid (rest frame) from its ``(O, n_pad)`` node
    values ``beta``; 1 outside every order's nodes."""
    vals = ((1.0 - layout.phi_w) * beta[layout.phi_o, layout.phi_j]
            + layout.phi_w * beta[layout.phi_o, layout.phi_j + 1])
    return jnp.ones(n_model, beta.dtype).at[layout.phi_q].set(vals)


# ---------------------------------------------------------------------------
# The prior
# ---------------------------------------------------------------------------

class NodePrior(NamedTuple):
    """The fixed inputs of the template prior, on the nodes (JAX arrays)."""

    #: ``(O, n_pad)`` reference spectrum, the prior mean (1 on padded nodes).
    beta_ref: jnp.ndarray
    #: ``(O, n_pad)`` line-depth envelope of the reference (0 on padded nodes).
    envelope: jnp.ndarray
    #: ``(O, n_pad)`` real (unpadded) nodes.
    real: jnp.ndarray
    #: ``()`` node spacing (km/s).
    h_kms: jnp.ndarray


def _template_prior(nodes: TemplateNodes, fit_config: FitConfig,
                    vsini_kms: float) -> NodePrior:
    """The template prior about the reference spectrum on the nodes.

    The reference, ``priors.stellar_template.reference``, is "flat", "newera" (normalised
    like the fixed template and rotated by ``vsini_kms``), or a two-column file of
    rest-frame wavelength (nm) and normalised flux. Its line-depth envelope is
    ``|1 − β_ref|`` smoothed over the starting length scale,
    ``priors.stellar_template.length_scale_kms``.
    """
    ref = fit_config.priors.stellar_template.reference
    beta_ref = np.ones(nodes.real.shape)
    if ref == "newera":
        # FitConfig checks this only for stellar_model="gp", which TemplateSolver does not read.
        if fit_config.stellar_teff is None or fit_config.stellar_logg is None:
            raise ValueError("The 'newera' reference of priors.stellar_template needs "
                             "stellar_teff and stellar_logg (or use "
                             "TemplatePrior(reference='flat')).")
        s_wave, s_norm = newera_template(fit_config.stellar_teff, fit_config.stellar_logg,
                                         fit_config.stellar_feh, fit_config.stellar_alpha,
                                         float(np.nanmin(nodes.wave)),
                                         float(np.nanmax(nodes.wave)),
                                         cache_dir=fit_config.cache_dir)
        half = rotation_half_width(vsini_kms, nodes.dlnlam * C_KMS)
        for o in range(nodes.node_lo.size):
            # A fine lattice around the order's nodes, rotated like the fixed template.
            g = np.arange(nodes.stride * nodes.node_lo[o] - half - 2,
                          nodes.stride * (nodes.node_lo[o] + nodes.n_nodes[o]) + half + 3)
            fine = np.interp(np.exp(nodes.lnlam0 + g * nodes.dlnlam), s_wave, s_norm,
                             left=1.0, right=1.0)
            fine = np.asarray(apply_stellar(jnp.asarray(fine),
                                            nodes.dlnlam * C_KMS, 0.0,
                                            max(float(vsini_kms), 1e-3), half_width=half,
                                            epsilon=fit_config.stellar_epsilon))
            idx = nodes.stride * (nodes.node_lo[o] + np.arange(nodes.n_nodes[o])) - g[0]
            beta_ref[o, :nodes.n_nodes[o]] = fine[idx]
    elif ref != "flat":
        ref_wave, ref_flux = np.loadtxt(os.path.expanduser(ref), comments="#",
                                        usecols=(0, 1), unpack=True)
        by_wave = np.argsort(ref_wave)
        ref_wave, ref_flux = ref_wave[by_wave], ref_flux[by_wave]
        for o in np.flatnonzero(nodes.n_nodes):
            wave = nodes.wave[o, :nodes.n_nodes[o]]
            if not np.any((ref_wave >= wave[0]) & (ref_wave <= wave[-1])):
                raise ValueError(
                    f"The reference spectrum {ref} has no wavelength within order {o}, "
                    f"{wave[0]:.0f}–{wave[-1]:.0f} nm; its first column, the rest-frame "
                    f"wavelength in nm, spans {ref_wave[0]:g}–{ref_wave[-1]:g}.")
            beta_ref[o, :wave.size] = np.interp(wave, ref_wave, ref_flux, left=1.0, right=1.0)

    # The envelope: |1 − β_ref| on the real nodes, smoothed by a Gaussian of σ = ℓ.
    sigma_nodes = fit_config.priors.stellar_template.length_scale_kms / nodes.h_kms
    envelope = gaussian_filter1d(np.abs(1.0 - beta_ref) * nodes.real, sigma_nodes, axis=-1,
                                 mode="constant", radius=max(1, math.ceil(4 * sigma_nodes)))
    return NodePrior(jnp.asarray(np.where(nodes.real, beta_ref, 1.0)),
                     jnp.asarray(np.where(nodes.real, envelope, 0.0)),
                     jnp.asarray(nodes.real), jnp.asarray(nodes.h_kms))


class Hyper(NamedTuple):
    """The hyperparameters of the template prior, unconstrained (an optax pytree)."""

    #: ``(O,)`` log amplitude.
    log_sigma: jnp.ndarray
    #: ``(O,)`` log weight of the reference's envelope.
    log_alpha: jnp.ndarray
    #: ``(O,)`` log correlation length (km/s).
    log_ell: jnp.ndarray


def _within_bounds(hyper: Hyper) -> Hyper:
    """``hyper`` with every value beyond a bound on that bound."""
    return Hyper(*(jnp.clip(log_value, math.log(lo), math.log(hi))
                   for log_value, (lo, hi) in zip(hyper, _HYPER_BOUNDS.values())))


def hyper_values(hyper: Hyper) -> dict[str, jnp.ndarray]:
    """The physical (bounded) values, each ``(O,)``: ``sigma``, ``alpha``, ``ell_kms``."""
    return dict(zip(_HYPER_BOUNDS, map(jnp.exp, _within_bounds(hyper))))


def _matern_band(real: jnp.ndarray, h: jnp.ndarray, ell: jnp.ndarray,
                 block: int) -> jnp.ndarray:
    """The unit-variance Matérn-3/2 precision of one order row in upper-band storage
    ``(n_pad, block)``: ``Q_ℓ = τ² h LᵀL`` with ``L = κ² − Δ_h`` truncated at the
    row's real nodes, and an identity row on each padded node. ``τ²``, which gives the
    unit marginal variance, integrates the lattice spectrum by quadrature."""
    kappa = jnp.sqrt(3.0) / ell
    theta = (jnp.arange(_N_QUAD) + 0.5) * (2.0 * jnp.pi / _N_QUAD) - jnp.pi
    sym = kappa ** 2 + (4.0 / h ** 2) * jnp.sin(theta / 2.0) ** 2
    tau2 = jnp.sum(1.0 / sym ** 2) / (h * _N_QUAD)
    c = tau2 * h
    a = kappa ** 2 + 2.0 / h ** 2
    r = real.astype(float)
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

@partial(jax.jit, static_argnames=("config", "sizes"))
def normal_equations(params: ModelParameters, ctx: ModelContext, config: ModelConfig,
                     obs_flux: jnp.ndarray, obs_w: jnp.ndarray, beta0: jnp.ndarray,
                     layout: NodeLayout, sizes: EquationSizes
                     ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One night's normal equations at the expansion point ``beta0``.

    Each exposure's forward model is linearised in the nodes, and one tangent per node
    group (the nodes whose row index is ``c`` modulo the block size) gives every row of
    ``A_n``, since a pixel sees at most one node of each group. The Doppler shift's phase
    ramp reaches further, with weights that the LSF averages away: the banded ``A_n`` holds
    to about 1e-7. Each chunk of pixels then adds its dense ``Aᵀ W A`` to the band.

    Args:
        obs_flux, obs_w: ``(N, O, P)`` data and inverse-variance weights (0 where masked).
        beta0: ``(O, n_pad)`` expansion point.

    Returns:
        ``(G_band, b, chi2, overflow)``: ``G_band`` ``(O, n_pad, block)`` holds
        ``G_band[o, i, d] = G[i, i + d]``; ``b = Σ Aᵀ W r`` and ``chi2 = Σ rᵀ W r`` at
        ``beta0``; ``overflow`` flags an unmasked pixel whose window leaves its order's
        nodes or its chunk, which makes them wrong (the caller raises on it).
    """
    O, P = obs_flux.shape[1:]
    B, C, Wn = sizes.block, sizes.chunk, sizes.window
    n_chunk = -(-P // C)
    pad = n_chunk * C - P
    u = jnp.arange(B)
    tangents = jnp.broadcast_to(
        (jnp.arange(sizes.n_pad)[None, :] % B == u[:, None]).astype(beta0.dtype)[:, None, :],
        (B, O, sizes.n_pad))
    a_idx = jnp.arange(Wn)[:, None]
    d_idx = jnp.arange(B)[None, :]
    in_window = (a_idx + d_idx) < Wn                               # (Wn, B)
    take_b = jnp.minimum(a_idx + d_idx, Wn - 1)
    oi4 = jnp.arange(O)[:, None, None, None]
    ci4 = jnp.arange(n_chunk)[None, :, None, None]
    pi4 = jnp.arange(C)[None, None, :, None]

    mapped = exposure_inputs(params, ctx, config)
    mapped["obs"] = obs_flux
    mapped["w"] = obs_w

    def body(carry, ex):
        band, b, chi2, overflow = carry
        params_n, ctx_n = exposure_slice(params, ctx, ex)

        def model_of(beta):
            template = nodes_to_grid(beta, layout, sizes.n_model)
            return forward_model(params_n, ctx_n._replace(stellar_template=template), config)

        m0, f_jvp = jax.linearize(model_of, beta0)
        Y = jax.vmap(f_jvp)(tangents)                               # (B, O, P)
        w = ex["w"]
        r0 = jnp.where(w > 0, ex["obs"] - m0, 0.0)
        chi2 = chi2 + jnp.sum(w * r0 * r0)

        # Each pixel's probe window starts half a block before the node nearest the
        # pixel's rest-frame centre.
        shift = legendre_polyval(params_n.wave_coeffs, ctx_n.obs_wave_norm) * ctx_n.obs_d_wave
        lam_off = ctx_n.obs_wave_off + shift + layout.ref_minus_node0[:, None]
        x = (jnp.log1p(lam_off / layout.lam_node0[:, None])
             - jnp.log1p((params_n.rv_systemic + ctx_n.baryrv) / C_KMS))
        s = jnp.round(x / sizes.h_ln).astype(jnp.int32) - B // 2     # (O, P)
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
                    | jnp.any((w > 0) & ((s < 0) | (s + B > layout.n_nodes[:, None])))
                    | jnp.any((wc > 0) & ((off < 0) | (off > Wn - B))))

        D = jnp.zeros((O, n_chunk, C, Wn), R.dtype).at[
            oi4, ci4, pi4, jnp.clip(off[..., None] + u, 0, Wn - 1)].set(R)
        Gc = jnp.einsum("ocpa,ocp,ocpb->ocab", D, wc, D)            # (O, n_chunk, Wn, Wn)
        bc = jnp.einsum("ocpa,ocp->oca", D, wc * rc)                # (O, n_chunk, Wn)

        vals = jnp.take_along_axis(Gc, jnp.broadcast_to(take_b, Gc.shape[:2] + take_b.shape),
                                   axis=3)
        vals = jnp.where(in_window, vals, 0.0)                       # Gc[a, a + d]

        # A chunk's window may reach past its row; those entries are zero. Send them
        # past the end to be dropped (negative indices would wrap around).
        def in_row(i):
            return jnp.where((i >= 0) & (i < sizes.n_pad), i, sizes.n_pad)

        rows = in_row(s0[..., None, None] + a_idx)                   # (O, n_chunk, Wn, 1)
        band = band.at[oi4, rows, d_idx].add(vals, mode="drop")
        b = b.at[oi4[..., 0], in_row(s0[..., None] + jnp.arange(Wn))].add(bc, mode="drop")
        return (band, b, chi2, overflow), None

    init = (jnp.zeros((O, sizes.n_pad, B), beta0.dtype), jnp.zeros((O, sizes.n_pad), beta0.dtype),
            jnp.zeros((), beta0.dtype), jnp.array(False))
    (band, b, chi2, overflow), _ = jax.lax.scan(body, init, mapped)
    return band, b, chi2, overflow


# ---------------------------------------------------------------------------
# Posterior, evidence, hyperparameters
# ---------------------------------------------------------------------------

class Posterior(NamedTuple):
    """The template posterior at fixed tellurics (JAX arrays)."""

    #: ``(O, n_pad)`` posterior mean ``m``.
    mean: jnp.ndarray
    #: ``(O, n_pad)`` posterior standard deviation (NaN when not computed).
    sigma: jnp.ndarray
    #: ``(O, n_pad)`` prior standard deviation ``d`` (1 on padded nodes).
    prior_sigma: jnp.ndarray
    #: ``()`` −2 ln Z, without the data-only Σ ln 2πσ².
    neg2_lnz: jnp.ndarray
    #: ``(O,)`` per-order −2 ln Z, without the χ² at ``β⁰``.
    neg2_lnz_order: jnp.ndarray
    #: ``()`` χ² at ``m``.
    chi2: jnp.ndarray
    #: ``()`` the prior's penalty ``(m − β_ref)ᵀ Q (m − β_ref)``.
    penalty: jnp.ndarray
    #: ``()`` ln det(G + Q).
    logdet_post: jnp.ndarray
    #: ``()`` ln det Q.
    logdet_prior: jnp.ndarray


@partial(jax.jit, static_argnames=("with_variance",))
def posterior(G_band: jnp.ndarray, b: jnp.ndarray, chi2_0: jnp.ndarray, beta0: jnp.ndarray,
              prior: NodePrior, hyper: Hyper, *, with_variance: bool = False) -> Posterior:
    """The template posterior and evidence from the :func:`normal_equations` summed over
    the nights, at the expansion point ``beta0``. No pixel sees two orders, so every order
    is its own block-tridiagonal system."""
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


@jax.jit
def template_dofs(G_nights: list[jnp.ndarray], prior: NodePrior, hyper: Hyper) -> jnp.ndarray:
    """The degrees of freedom for signal (DOFS) that every night's pixels spend on the
    template, ``(n_nights,)``: ``tr[G_n (G + Q)⁻¹]`` with ``G = Σ_n G_n``, the derivative of
    ``ln det(Σ_n t_n G_n + Q)`` with respect to ``t_n`` at 1. A night's χ² falls short of its
    pixels by as much."""
    def logdet(t):
        G_band = sum(t_n * G_n for t_n, G_n in zip(t, G_nights))
        zero = jnp.zeros_like(prior.beta_ref)          # ln det depends on neither b nor β⁰
        return posterior(G_band, zero, 0.0, zero, prior, hyper).logdet_post

    return jax.grad(logdet)(jnp.ones(len(G_nights)))


@jax.jit
def fit_hyperparameters(G_band: jnp.ndarray, b: jnp.ndarray, beta0: jnp.ndarray,
                        prior: NodePrior, hyper0: Hyper) -> Hyper:
    """The hyperparameters that maximise the evidence: L-BFGS on the :func:`posterior`'s
    −2 ln Z without the χ² at ``beta0``, which needs no forward model. A backtracking line
    search keeps each iteration to a few objective values and one gradient."""
    def loss(h):
        return posterior(G_band, b, 0.0, beta0, prior, h).neg2_lnz

    # atol accepts a step that raises the ~10⁵–10⁶ objective by less than 0.1, so that the
    # search does not backtrack over its rounding near the optimum.
    solver = optax.lbfgs(linesearch=optax.scale_by_backtracking_linesearch(
        max_backtracking_steps=15, atol=0.1, store_grad=True))
    value_and_grad = optax.value_and_grad_from_state(loss)

    def step(carry, _):
        h, state = carry
        value, grad = value_and_grad(h, state=state)
        updates, state = solver.update(grad, state, h, value=value, grad=grad, value_fn=loss)
        return (optax.apply_updates(h, updates), state), None

    (hyper, _), _ = jax.lax.scan(step, (hyper0, solver.init(hyper0)), None,
                                 length=_HYPER_ITERATIONS)
    return hyper


# ---------------------------------------------------------------------------
# The star step
# ---------------------------------------------------------------------------

class _Night(NamedTuple):
    """One night as the star step uses it."""

    #: The night's model context in template mode, without the template.
    context: ModelContext
    #: The night's static model configuration.
    config: ModelConfig
    #: ``(N, O, P)`` observed flux, 0 where masked.
    flux: jnp.ndarray
    #: ``(N, O, P)`` inverse variances, 0 where masked.
    w: jnp.ndarray
    #: How the night's model grid and pixels meet the nodes.
    layout: NodeLayout
    #: The static sizes of the night's normal equations.
    sizes: EquationSizes


def _max_wave_shift_pix(params: ModelParameters, ctx: ModelContext) -> float:
    """The largest wavelength-solution shift (pixels) of ``params`` in any exposure."""
    shift = legendre_polyval(np.asarray(params.wave_coeffs), np.asarray(ctx.obs_wave_norm))
    return float(np.max(np.abs(shift)))


def _night_on_nodes(problem, nodes: TemplateNodes) -> _Night:
    """One night on the nodes, from its :class:`~enuma.inference.fit.FitProblem`: its data
    and weights, the two nodes every model-grid sample interpolates, where each order's
    nodes start, and the static sizes of its normal equations."""
    wave = problem.data.wave
    model_wave = np.asarray(problem.context.model_wave)
    h_ln = nodes.stride * nodes.dlnlam
    lam_node0 = np.exp(nodes.lnlam0 + nodes.stride * nodes.node_lo * nodes.dlnlam)
    g0 = int(round((np.log(model_wave[0]) - nodes.lnlam0) / nodes.dlnlam))
    qs, os_, js, ws = [], [], [], []
    for o, (lo, n) in enumerate(zip(nodes.node_lo, nodes.n_nodes)):
        k = np.arange(nodes.stride * (n - 1) + 1)          # lattice samples from node 0
        j = np.minimum(k // nodes.stride, n - 2)
        qs.append(nodes.stride * lo + k - g0)
        os_.append(np.full(k.size, o))
        js.append(j)
        ws.append(k / nodes.stride - j)
    # Each order's reference wavelength, as the setup computes it.
    starts = np.asarray(problem.context.order_start_idx, np.int64)
    order_ref = 0.5 * (model_wave[starts]
                       + model_wave[starts + int(problem.config.order_size) - 1])
    layout = NodeLayout(
        phi_q=jnp.asarray(np.concatenate(qs), jnp.int32),
        phi_o=jnp.asarray(np.concatenate(os_), jnp.int32),
        phi_j=jnp.asarray(np.concatenate(js), jnp.int32),
        phi_w=jnp.asarray(np.concatenate(ws)),
        lam_node0=jnp.asarray(lam_node0),
        ref_minus_node0=jnp.asarray(order_ref - lam_node0),
        n_nodes=jnp.asarray(nodes.n_nodes, jnp.int32))
    step = float(np.max(np.diff(np.log(wave), axis=1))) / h_ln   # widest pixel, in nodes
    # The nodes a chunk's pixels see: a block for the first and a step for each other one,
    # with a quarter and 8 nodes to spare (normal_equations flags an overflow), in multiples
    # of 8.
    window = 8 * math.ceil((nodes.block + (_CHUNK_PIXELS - 1) * step * 1.25 + 8) / 8)
    sizes = EquationSizes(block=nodes.block, chunk=_CHUNK_PIXELS, window=window,
                          n_pad=nodes.n_pad, n_model=int(model_wave.size), h_ln=float(h_ln))
    # The data and their inverse variances, 0 where masked. Where the mask of the prepared
    # spectra holds, flux and error are finite and the error positive.
    flux = jnp.where(problem.obs_mask, problem.obs_flux, 0.0)
    w = jnp.where(problem.obs_mask, 1.0 / problem.obs_err ** 2, 0.0)
    return _Night(problem.context, problem.config, flux, w, layout, sizes)


class StellarTemplate(NamedTuple):
    """The learned stellar spectrum on its rest-frame nodes, one row per order. Padded nodes
    have NaN wavelengths: mask them with ``np.isfinite(wave)``."""

    #: ``(O, n_pad)`` rest-frame wavelength (nm).
    wave: np.ndarray
    #: ``(O, n_pad)`` posterior mean.
    flux: np.ndarray
    #: ``(O, n_pad)`` posterior standard deviation.
    sigma: np.ndarray
    #: ``(O, n_pad)`` prior standard deviation.
    prior_sigma: np.ndarray
    #: ``(O, n_pad)`` reference spectrum, the prior mean.
    reference: np.ndarray
    #: The prior's hyperparameters ``sigma``, ``alpha`` and ``ell_kms``, each ``(O,)``.
    hyper: dict[str, np.ndarray]
    #: −2 ln Z, without the data-only Σ ln 2πσ².
    neg2_lnz: float
    #: ``(O,)`` per-order part of −2 ln Z, without the χ² at the expansion point.
    neg2_lnz_order: np.ndarray
    #: The systemic RV that defines the rest frame (km/s).
    rv_kms: float
    #: The rotation of a NewEra reference (km/s).
    vsini_kms: float
    #: The degrees of freedom for signal (DOFS) that the pixels spend on the template, its
    #: effective number of parameters: over every night in ``MultiNightResult.stellar``, of
    #: the fit's own night in ``FitResult.stellar``.
    dofs: float

    def save(self, path: str | os.PathLike) -> None:
        """Write every field to an ``.npz`` file, the hyperparameters as ``hyper_<name>``."""
        fields = self._asdict()
        hyper = fields.pop("hyper")
        np.savez(os.path.expanduser(path), **fields,
                 **{f"hyper_{name}": value for name, value in hyper.items()})


class TemplateSolver:
    """The learned template over the rounds of :func:`~enuma.inference.fit.fit_nights`.

    Setting it up lays the nodes over every night's pixels and builds the prior about the
    reference spectrum. Each round then calls :meth:`solve` for the star step and
    :meth:`context` for the model context that carries the template; :meth:`result`
    returns the learned template.

    Args:
        problems: per night, the :class:`~enuma.inference.fit.FitProblem` in template
            mode; the solver reads its ``context``, ``config``, ``obs_flux``,
            ``obs_err``, ``obs_mask`` and ``data.wave``.
        params: per night, the starting tellurics; their wavelength-solution shifts set
            the node margins.
        fit_config: the fit configuration; its ``priors.stellar_template`` and
            ``stellar_*`` settings apply.
        rv_kms: the systemic RV that defines the template's rest frame.
        vsini_kms: the rotation of a NewEra reference spectrum (km/s).
    """

    def __init__(self, problems: Sequence, params: Sequence[ModelParameters],
                 fit_config: FitConfig, *, rv_kms: float, vsini_kms: float):
        self.rv_kms, self.vsini_kms = float(rv_kms), float(vsini_kms)
        self.n_steps = 0
        velocities = [self.rv_kms + np.asarray(p.context.baryrv) for p in problems]
        v_min = min(float(np.min(np.abs(v))) for v in velocities)
        if v_min < _LOW_VELOCITY_KMS:
            logger.warning("The star moves only %.1f km/s relative to the observatory; stellar "
                           "and telluric lines of the same molecules overlap, which weakens "
                           "their separation.", v_min)

        # The node margins absorb the starting wavelength-solution shifts, with room for
        # the refits.
        shift = max(_max_wave_shift_pix(q, p.context) for q, p in zip(params, problems))
        self.margin_pix = max(_WAVE_SHIFT_MARGIN_PIX, 1.5 * shift + 8.0)
        self.nodes = nodes = template_nodes(
            [np.asarray(p.context.model_wave) for p in problems],
            [p.data.wave for p in problems], velocities, node_kms=fit_config.stellar_node_kms,
            lsf_kernel_width=problems[0].config.lsf_kernel_width,
            wave_shift_pix=self.margin_pix, obs_valid=[np.asarray(p.obs_mask) for p in problems])
        self.nights = [_night_on_nodes(p, nodes) for p in problems]
        self.prior = _template_prior(nodes, fit_config, vsini_kms)

        # The hyperparameters start from priors.stellar_template, with envelope weight 1,
        # and the template at the reference.
        n_orders = nodes.node_lo.size
        start = fit_config.priors.stellar_template
        self.hyper = Hyper(log_sigma=math.log(start.sigma) * jnp.ones(n_orders),
                           log_alpha=jnp.zeros(n_orders),
                           log_ell=math.log(start.length_scale_kms) * jnp.ones(n_orders))
        self.beta = self.prior.beta_ref
        self.post: Posterior | None = None
        self.dofs: np.ndarray | None = None         # per night, of the final star step

    def solve(self, params: Sequence[ModelParameters], *,
              final: bool = False) -> dict[str, float | np.ndarray]:
        """A star step at the tellurics ``params``, one per night.

        Accumulates the normal equations at the current template, refits the
        hyperparameters by the evidence and moves the template to the posterior mean;
        ``final`` also computes its error bars and its DOFS. Returns the evidence terms
        (``neg2_lnz``, ``chi2``, ``penalty``, ``logdet_post``, ``logdet_prior``) and the
        hyperparameters (``sigma``, ``alpha``, ``ell_kms``, per order).
        """
        t0 = time.perf_counter()
        G_nights, b, chi2_0 = [], 0.0, 0.0
        for night, p in zip(self.nights, params):
            Gn, bn, cn, overflow = normal_equations(p, night.context, night.config,
                                                    night.flux, night.w, self.beta,
                                                    night.layout, night.sizes)
            if bool(overflow):
                shift = _max_wave_shift_pix(p, night.context)
                raise RuntimeError(
                    "An unmasked pixel's template window fell outside its order's nodes: "
                    f"the fitted wavelength-solution shifts (up to {shift:.1f} pixels) "
                    f"outgrew the template's node margins ({self.margin_pix:.0f} pixels, less "
                    "where neighbouring orders split the nodes between them).")
            G_nights.append(Gn)
            b, chi2_0 = b + bn, chi2_0 + cn
        G = sum(G_nights)
        t1 = time.perf_counter()
        # The hyperparameters follow the tellurics: refit them in every star step, from within
        # their bounds, since beyond a bound the evidence has no gradient to bring them back.
        hyper0 = _within_bounds(self.hyper)
        self.hyper = fit_hyperparameters(G, b, self.beta, self.prior, hyper0)
        post = posterior(G, b, chi2_0, self.beta, self.prior, self.hyper, with_variance=final)
        if not (np.isfinite(float(post.neg2_lnz)) and bool(jnp.all(jnp.isfinite(post.mean)))):
            # Stop here: left alone, the NaN would surface only in the next telluric step,
            # as an invalid model flux.
            raise FloatingPointError(
                f"Star step {self.n_steps}: the template is not finite; the NaN starts in "
                f"{self._nan_origin(G, b, chi2_0, hyper0, post)}.")
        if final:
            self.dofs = np.asarray(template_dofs(G_nights, self.prior, self.hyper))
        t2 = time.perf_counter()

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

    def _nan_origin(self, G: jnp.ndarray, b: jnp.ndarray, chi2_0: jnp.ndarray, hyper0: Hyper,
                    post: Posterior) -> str:
        """Where the NaN of a star step's template starts: in its normal equations ``G``,
        ``b``, ``chi2_0`` at the template ``self.beta``, in the evidence fit from ``hyper0``
        to ``self.hyper``, or in the posterior ``post``; with the orders it is in."""
        def bad(*arrays):
            """The orders with a non-finite entry in any of ``arrays``."""
            ok = [np.isfinite(np.asarray(a)).reshape(len(a), -1).all(axis=1) for a in arrays]
            return np.flatnonzero(~np.all(ok, axis=0)).tolist()

        if bad(G, b) or not np.isfinite(float(chi2_0)):
            return f"the normal equations (orders {bad(G, b)}, χ² {float(chi2_0)})"
        if bad(*self.hyper):
            start = bad(posterior(G, b, chi2_0, self.beta, self.prior, hyper0).neg2_lnz_order)
            return (f"the evidence fit, already at its starting point in orders {start}"
                    if start else
                    "the evidence fit, which stepped from finite hyperparameters to NaN")
        return f"the posterior (orders {bad(post.mean, post.neg2_lnz_order)})"

    def context(self, i: int) -> ModelContext:
        """Night ``i``'s model context, carrying the current template on its model grid."""
        night = self.nights[i]
        return night.context._replace(
            stellar_template=nodes_to_grid(self.beta, night.layout, night.sizes.n_model))

    def result(self) -> StellarTemplate:
        """The template of the final star step."""
        post, real = self.post, self.nodes.real

        def on_real(x):
            """``x`` on the real nodes, NaN on the padded ones."""
            return np.where(real, np.asarray(x), np.nan)

        return StellarTemplate(
            wave=self.nodes.wave, flux=on_real(post.mean), sigma=on_real(post.sigma),
            prior_sigma=on_real(post.prior_sigma), reference=on_real(self.prior.beta_ref),
            hyper={k: np.asarray(v) for k, v in hyper_values(self.hyper).items()},
            neg2_lnz=float(post.neg2_lnz), neg2_lnz_order=np.asarray(post.neg2_lnz_order),
            rv_kms=self.rv_kms, vsini_kms=self.vsini_kms, dofs=float(self.dofs.sum()))
