"""
Discontinuity-preserving normal integration with auxiliary edges.

Kim, Jung & Lee, "Discontinuity-preserving Normal Integration with Auxiliary
Edges" (CVPR 2024 / arXiv:2404.03138).

Each foreground pixel owns a quadrilateral of four depth vertices (edges
``E_v`` carry the projected input gradient). Neighbouring quads are bridged
by auxiliary edges ``E_a`` that explicitly store jump edits ``g'``. Depth and
discontinuities are optimized by Algorithm 1: WLS depth solve, IRLS
reweighting (Eq. 9), and local-max jump filtering (Eqs. 10–14) under the
soft/hard ``λ`` schedule.

Also exposes ``estimate_aux_discontinuity_pockets`` for the zombie (WoSt)
boundary-cutting path.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import cg

from photometric_stereo.normals_to_depth.bini_weights import pocket_binary
from photometric_stereo.normals_to_depth.dct_poisson import _normals_to_gradients

# Vertex layout inside a pixel quad (row-major image coords, v down / u right):
#   0 (NW) ---- 1 (NE)
#    |           |
#   2 (SW) ---- 3 (SE)
_NW, _NE, _SW, _SE = 0, 1, 2, 3


def _append_edge_rows(
    rows: list[np.ndarray],
    cols: list[np.ndarray],
    vals: list[np.ndarray],
    rhs: list[np.ndarray],
    row0: int,
    a: NDArray,
    b: NDArray,
    scale: NDArray,
    target: NDArray,
) -> int:
    """Append difference constraints ``scale * (x_b - x_a) ≈ scale * target``."""
    keep = (a >= 0) & (b >= 0) & np.isfinite(scale) & (scale != 0.0)
    if not np.any(keep):
        return row0
    a = a[keep]
    b = b[keep]
    scale = scale[keep]
    target = target[keep]
    n = a.size
    ridx = np.arange(row0, row0 + n, dtype=np.int64)
    rows.append(np.concatenate([ridx, ridx]))
    cols.append(np.concatenate([a, b]))
    vals.append(np.concatenate([-scale, scale]))
    rhs.append(scale * target)
    return row0 + n


def _pixel_vertex_index(
    base: NDArray,
    corner: int,
) -> NDArray:
    """Map pixel base indices → vertex indices for one quad corner."""
    out = np.full(base.shape, -1, dtype=np.int64)
    valid = base >= 0
    out[valid] = base[valid] + corner
    return out


def _build_aux_state(
    mask: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Allocate ``g'`` / weight maps for the two parallel aux edges per link.

    Horizontal maps are shaped ``(H, W-1, 2)`` (top / bottom).
    Vertical maps are shaped ``(H-1, W, 2)`` (left / right).
    """
    H, W = mask.shape
    g_u = np.zeros((H, max(W - 1, 0), 2), dtype=np.float64)
    g_v = np.zeros((max(H - 1, 0), W, 2), dtype=np.float64)
    w_u = np.ones_like(g_u)
    w_v = np.ones_like(g_v)
    return g_u, g_v, w_u, w_v


def _aux_jumps_from_vertices(
    x: NDArray,
    base: NDArray,
    mask: NDArray,
) -> tuple[NDArray, NDArray]:
    """Directional derivatives ``D_e d`` on auxiliary edges."""
    m = mask.astype(bool)
    H, W = m.shape
    du = np.zeros((H, max(W - 1, 0), 2), dtype=np.float64)
    dv = np.zeros((max(H - 1, 0), W, 2), dtype=np.float64)

    if W > 1:
        both_h = m[:, :-1] & m[:, 1:]
        b_l = base[:, :-1]
        b_r = base[:, 1:]
        # Top: NE(left) → NW(right); bottom: SE(left) → SW(right).
        for k, (c_l, c_r) in enumerate(((_NE, _NW), (_SE, _SW))):
            a = _pixel_vertex_index(b_l, c_l)
            b = _pixel_vertex_index(b_r, c_r)
            keep = both_h & (a >= 0) & (b >= 0)
            du[..., k][keep] = x[b[keep]] - x[a[keep]]

    if H > 1:
        both_v = m[:-1, :] & m[1:, :]
        b_t = base[:-1, :]
        b_b = base[1:, :]
        # Left: SW(top) → NW(bottom); right: SE(top) → NE(bottom).
        for k, (c_t, c_b) in enumerate(((_SW, _NW), (_SE, _NE))):
            a = _pixel_vertex_index(b_t, c_t)
            b = _pixel_vertex_index(b_b, c_b)
            keep = both_v & (a >= 0) & (b >= 0)
            dv[..., k][keep] = x[b[keep]] - x[a[keep]]

    return du, dv


def _reweight_aux(du: NDArray, dv: NDArray) -> tuple[NDArray, NDArray]:
    """IRLS weights on auxiliary edges (paper Eq. 9)."""
    wu = np.minimum(1.0 / np.maximum(du * du, 1e-12), 1.0)
    wv = np.minimum(1.0 / np.maximum(dv * dv, 1e-12), 1.0)
    return wu, wv


def _filter_aux_jumps(
    du: NDArray,
    dv: NDArray,
    nz: NDArray,
    mask: NDArray,
    *,
    k: float = 1000.0,
    tau: float = 1e-2,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Sparse jump editing ``g'`` and filter response ``f`` (Eqs. 10–14)."""
    m = mask.astype(bool)
    H, W = m.shape
    g_u = np.zeros_like(du)
    g_v = np.zeros_like(dv)
    f_u = np.zeros_like(du)
    f_v = np.zeros_like(dv)

    if W > 1:
        edge_h = m[:, :-1] & m[:, 1:]
        s_u = (nz[:, 1:] - nz[:, :-1]) ** 2 + tau
        for t in range(du.shape[-1]):
            G = np.zeros(du.shape[:2], dtype=np.float64)
            G[edge_h] = s_u[edge_h] * du[..., t][edge_h]
            G2 = G * G
            has_left = np.zeros_like(edge_h)
            has_right = np.zeros_like(edge_h)
            has_left[:, 1:] = edge_h[:, :-1]
            has_right[:, :-1] = edge_h[:, 1:]
            G2_left = np.zeros_like(G2)
            G2_right = np.zeros_like(G2)
            G2_left[:, 1:] = G2[:, :-1]
            G2_right[:, :-1] = G2[:, 1:]
            L = 2.0 * G2 - G2_left - G2_right
            active = edge_h & has_left & has_right & (L > 1e-12)
            f = np.zeros_like(G)
            f[active] = 1.0 / (1.0 + np.exp(-k * L[active]))
            f_u[..., t] = f
            g_u[..., t][edge_h] = f[edge_h] * du[..., t][edge_h]

    if H > 1:
        edge_v = m[:-1, :] & m[1:, :]
        s_v = (nz[1:, :] - nz[:-1, :]) ** 2 + tau
        for t in range(dv.shape[-1]):
            G = np.zeros(dv.shape[:2], dtype=np.float64)
            G[edge_v] = s_v[edge_v] * dv[..., t][edge_v]
            G2 = G * G
            has_up = np.zeros_like(edge_v)
            has_down = np.zeros_like(edge_v)
            has_up[1:, :] = edge_v[:-1, :]
            has_down[:-1, :] = edge_v[1:, :]
            G2_up = np.zeros_like(G2)
            G2_down = np.zeros_like(G2)
            G2_up[1:, :] = G2[:-1, :]
            G2_down[:-1, :] = G2[1:, :]
            L = 2.0 * G2 - G2_up - G2_down
            active = edge_v & has_up & has_down & (L > 1e-12)
            f = np.zeros_like(G)
            f[active] = 1.0 / (1.0 + np.exp(-k * L[active]))
            f_v[..., t] = f
            g_v[..., t][edge_v] = f[edge_v] * dv[..., t][edge_v]

    return g_u, g_v, f_u, f_v


def _discontinuity_score(
    f_u: NDArray,
    f_v: NDArray,
    mask: NDArray,
) -> NDArray:
    """Per-pixel discontinuity strength in [0, 1] from filter responses."""
    score = np.zeros(mask.shape, dtype=np.float64)
    if f_u.size:
        fu = np.max(f_u, axis=-1) if f_u.ndim == 3 else f_u
        score[:, :-1] = np.maximum(score[:, :-1], fu)
        score[:, 1:] = np.maximum(score[:, 1:], fu)
    if f_v.size:
        fv = np.max(f_v, axis=-1) if f_v.ndim == 3 else f_v
        score[:-1, :] = np.maximum(score[:-1, :], fv)
        score[1:, :] = np.maximum(score[1:, :], fv)
    return np.where(mask, score, 0.0)


def _solve_depth_quad_aux(
    p: NDArray,
    q: NDArray,
    nz: NDArray,
    mask: NDArray,
    g_u: NDArray,
    g_v: NDArray,
    w_u: NDArray,
    w_v: NDArray,
    lambda_disc: float,
    *,
    cg_maxiter: int = 500,
    cg_tol: float = 1e-5,
    x0: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """WLS depth on the quad + auxiliary-edge graph: ``E_v + λ E_disc``."""
    m = mask.astype(bool)
    H, W = m.shape
    ys, xs = np.where(m)
    n_pix = len(ys)
    if n_pix == 0:
        empty = np.zeros((H, W), dtype=np.float64)
        return empty, np.zeros(0, dtype=np.float64), np.full((H, W), -1, dtype=np.int64)

    base = np.full((H, W), -1, dtype=np.int64)
    base[ys, xs] = np.arange(n_pix, dtype=np.int64) * 4
    n_vert = n_pix * 4

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs: list[np.ndarray] = []
    r = 0

    # --- E_v: four edges per pixel quad ---
    bpix = base[ys, xs]
    nz_pix = nz[ys, xs]
    p_pix = p[ys, xs]
    q_pix = q[ys, xs]
    v0 = bpix + _NW
    v1 = bpix + _NE
    v2 = bpix + _SW
    v3 = bpix + _SE

    r = _append_edge_rows(rows, cols, vals, rhs, r, v0, v1, nz_pix, p_pix)
    r = _append_edge_rows(rows, cols, vals, rhs, r, v2, v3, nz_pix, p_pix)
    r = _append_edge_rows(rows, cols, vals, rhs, r, v0, v2, nz_pix, q_pix)
    r = _append_edge_rows(rows, cols, vals, rhs, r, v1, v3, nz_pix, q_pix)

    # --- E_disc: auxiliary edges between neighbouring quads ---
    if lambda_disc > 0.0 and W > 1:
        both_h = m[:, :-1] & m[:, 1:]
        b_l = base[:, :-1]
        b_r = base[:, 1:]
        for t, (c_l, c_r) in enumerate(((_NE, _NW), (_SE, _SW))):
            a = _pixel_vertex_index(b_l, c_l)
            b = _pixel_vertex_index(b_r, c_r)
            scale = np.sqrt(lambda_disc * np.maximum(w_u[..., t], 0.0))
            # Broadcast scale onto the (H, W-1) edge grid.
            r = _append_edge_rows(
                rows, cols, vals, rhs, r,
                a[both_h], b[both_h], scale[both_h], g_u[..., t][both_h],
            )

    if lambda_disc > 0.0 and H > 1:
        both_v = m[:-1, :] & m[1:, :]
        b_t = base[:-1, :]
        b_b = base[1:, :]
        for t, (c_t, c_b) in enumerate(((_SW, _NW), (_SE, _NE))):
            a = _pixel_vertex_index(b_t, c_t)
            b = _pixel_vertex_index(b_b, c_b)
            scale = np.sqrt(lambda_disc * np.maximum(w_v[..., t], 0.0))
            r = _append_edge_rows(
                rows, cols, vals, rhs, r,
                a[both_v], b[both_v], scale[both_v], g_v[..., t][both_v],
            )

    # Pin gauge: first vertex ≈ 0.
    rows.append(np.array([r], dtype=np.int64))
    cols.append(np.array([0], dtype=np.int64))
    vals.append(np.array([1.0], dtype=np.float64))
    rhs.append(np.array([0.0], dtype=np.float64))
    r += 1

    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(r, n_vert),
    ).tocsr()
    bvec = np.concatenate(rhs)
    ata = (A.T @ A).tocsr()
    atb = A.T @ bvec

    x_init = None
    if x0 is not None and x0.size == n_vert:
        x_init = np.asarray(x0, dtype=np.float64)

    x, _info = cg(ata, atb, x0=x_init, rtol=cg_tol, maxiter=cg_maxiter)

    depth = np.zeros((H, W), dtype=np.float64)
    depth[ys, xs] = 0.25 * (
        x[bpix + _NW] + x[bpix + _NE] + x[bpix + _SW] + x[bpix + _SE]
    )
    return depth, x, base


def integrate_aux(
    normals: NDArray,
    mask: NDArray,
    *,
    lambda_soft: float = 0.2,
    lambda_hard: float = 1.2,
    max_iter: int = 200,
    filter_k: float = 1000.0,
    tau: float = 1e-2,
    cg_maxiter: int = 500,
    cg_tol: float = 1e-5,
    depth_tol: float = 1e-5,
    return_aux: bool = False,
) -> NDArray | tuple[NDArray, NDArray, NDArray, NDArray]:
    """Orthographic auxiliary-edge normal integration (paper Algorithm 1).

    Parameters
    ----------
    max_iter
        Number of ``(λ, reweight, filter)`` steps. Paper uses up to 5000;
        ~200–1300 is typically enough (supplementary). Each soft/c/hard/c
        cycle consumes 4 steps.
    return_aux
        If True, also return ``(score, g_u_mean, g_v_mean)`` discontinuity maps.

    Returns
    -------
    depth
        Per-pixel depth (quad-vertex average), zero outside ``mask``.
    """
    m = mask.astype(bool)
    nz = np.where(m, normals[..., 2].astype(np.float64), 0.0)
    p, q = _normals_to_gradients(normals, m)

    g_u, g_v, w_u, w_v = _build_aux_state(m)
    lambda_c = 0.5 * (lambda_soft + lambda_hard)
    schedule = (lambda_soft, lambda_c, lambda_hard, lambda_c)

    depth = np.zeros(m.shape, dtype=np.float64)
    x_verts: NDArray | None = None
    base: NDArray | None = None
    f_u = np.zeros_like(g_u)
    f_v = np.zeros_like(g_v)

    stopped = False
    n = 0
    # Require a few full soft/c/hard/c cycles before early-stopping; otherwise
    # the first soft→soft delta can look tiny while g' is still near zero.
    min_iters_before_stop = max(4 * len(schedule), 16)
    while n < int(max_iter) and not stopped:
        for lam in schedule:
            if n >= int(max_iter):
                break
            depth_prev = depth
            depth, x_verts, base = _solve_depth_quad_aux(
                p, q, nz, m, g_u, g_v, w_u, w_v, lam,
                cg_maxiter=cg_maxiter,
                cg_tol=cg_tol,
                x0=x_verts,
            )
            du, dv = _aux_jumps_from_vertices(x_verts, base, m)
            w_u, w_v = _reweight_aux(du, dv)
            g_u, g_v, f_u, f_v = _filter_aux_jumps(
                du, dv, nz, m, k=filter_k, tau=tau,
            )
            n += 1
            if (
                depth_tol > 0.0
                and np.any(m)
                and n >= min_iters_before_stop
            ):
                delta = float(np.max(np.abs(depth[m] - depth_prev[m])))
                if delta < depth_tol:
                    stopped = True
                    break

    depth = np.where(m, depth, 0.0)
    if not return_aux:
        return depth

    score = _discontinuity_score(f_u, f_v, m)
    gu = np.mean(g_u, axis=-1) if g_u.size else np.zeros(m.shape, dtype=np.float64)
    gv = np.mean(g_v, axis=-1) if g_v.size else np.zeros(m.shape, dtype=np.float64)
    # Pad jump maps to HxW for downstream consumers (zombie / debug).
    gu_full = np.zeros(m.shape, dtype=np.float64)
    gv_full = np.zeros(m.shape, dtype=np.float64)
    if gu.size:
        gu_full[:, :-1] = gu
    if gv.size:
        gv_full[:-1, :] = gv
    return depth, score, gu_full, gv_full


def estimate_aux_discontinuity_pockets(
    normals: NDArray,
    mask: NDArray,
    *,
    depth: NDArray | None = None,
    threshold: float = 0.35,
    dilate: int = 1,
    filter_k: float = 1000.0,
    tau: float = 1e-2,
    lambda_soft: float = 0.2,
    lambda_hard: float = 1.2,
    max_outer: int = 0,
    cg_maxiter: int = 200,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Locate discontinuity pockets via auxiliary-edge sparsity optimization.

    Default (``max_outer=0``): use ``depth`` (or a DCT hint) + one
    reweight/filter pass — fast pocket detection for WoSt boundary cuts.
    Set ``max_outer>0`` to run Algorithm 1 (``max_outer`` soft/c/hard/c
    cycles) and take pockets from the optimized filter response.

    Returns
    -------
    pocket_binary, score_map, g_u, g_v
    """
    m = mask.astype(bool)
    nz = np.where(m, normals[..., 2].astype(np.float64), 0.0)

    if max_outer > 0:
        _depth, score, gu, gv = integrate_aux(
            normals,
            m,
            lambda_soft=lambda_soft,
            lambda_hard=lambda_hard,
            max_iter=int(max_outer) * 4,
            filter_k=filter_k,
            tau=tau,
            cg_maxiter=cg_maxiter,
            return_aux=True,
        )
        del _depth
        pockets = pocket_binary(score, m, threshold=threshold, dilate=dilate)
        return pockets, score, gu, gv

    # Fast path: single filter on a depth hint (pixel-neighbour jumps).
    if depth is None:
        from photometric_stereo.normals_to_depth.dct_poisson import estimate_height_map

        depth = estimate_height_map(normals, m, raw_values=True)
    else:
        depth = np.where(m, np.asarray(depth, dtype=np.float64), 0.0)

    H, W = m.shape
    both_h = m[:, :-1] & m[:, 1:] if W > 1 else np.zeros((H, 0), dtype=bool)
    both_v = m[:-1, :] & m[1:, :] if H > 1 else np.zeros((0, W), dtype=bool)
    du_e = np.zeros((H, max(W - 1, 0), 2), dtype=np.float64)
    dv_e = np.zeros((max(H - 1, 0), W, 2), dtype=np.float64)
    if W > 1:
        jump_h = np.zeros((H, W - 1), dtype=np.float64)
        jump_h[both_h] = depth[:, 1:][both_h] - depth[:, :-1][both_h]
        du_e[..., 0] = jump_h
        du_e[..., 1] = jump_h
    if H > 1:
        jump_v = np.zeros((H - 1, W), dtype=np.float64)
        jump_v[both_v] = depth[1:, :][both_v] - depth[:-1, :][both_v]
        dv_e[..., 0] = jump_v
        dv_e[..., 1] = jump_v

    g_u, g_v, f_u, f_v = _filter_aux_jumps(
        du_e, dv_e, nz, m, k=filter_k, tau=tau,
    )
    score = _discontinuity_score(f_u, f_v, m)
    gu_full = np.zeros(m.shape, dtype=np.float64)
    gv_full = np.zeros(m.shape, dtype=np.float64)
    if g_u.size:
        gu_full[:, :-1] = np.mean(g_u, axis=-1)
    if g_v.size:
        gv_full[:-1, :] = np.mean(g_v, axis=-1)
    pockets = pocket_binary(score, m, threshold=threshold, dilate=dilate)
    return pockets, score, gu_full, gv_full
