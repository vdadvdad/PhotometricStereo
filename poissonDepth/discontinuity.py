"""Discontinuity-aware normal integration by occlusion-signed component
decomposition -- the method that reached corr 0.816 on the quindrant
(BiNI k=2: 0.763; smooth masked solve: 0.594).

Three stages, all grid-based sparse linear algebra (runs in seconds; no walks
are involved -- the WoDS hybrid becomes relevant when the pipeline is iterated
with local cut updates):

  1. DETECT cut edges from normals + mask only:
       - normal-angle discontinuity between edge endpoints  (> ang_deg)
       - grazing rims (min nz < nz_graze -- internal silhouettes)
       - top-residual edges of a plain smooth solve          (> res_pct)
  2. DECOMPOSE: remove cut edges entirely and solve every connected component
     as an independent clean smooth problem (no jump can contaminate an
     interior -- this is why the output has no BiNI-style spikes).
  3. PLACE: solve one offset per component under occlusion-ordering sign
     constraints: at an internal silhouette the grazing side is the OCCLUDER
     and therefore nearer. Weak pull-to-zero-jump everywhere else; violated
     sign constraints are pushed back with a large penalty weight.

Do NOT merge small components (measured: -0.09 corr; tiny fragments are real
parts whose offsets matter). Known limitation: component placement is the
binding constraint -- with oracle offsets this pipeline reaches corr 0.950
(oracle detection + offsets: 0.996), so improved placement, not detection, is
the route to 0.9+. See README "Discontinuity pipeline".

Run the quindrant demo:

    .venv/bin/python -m poissonDepth.discontinuity
    .venv/bin/python -m poissonDepth.discontinuity --res 256 --res-pct 98
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


# --------------------------------------------------------------------------- #
# configuration (single source of truth for every hyperparameter)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DiscontinuityConfig:
    """Hyperparameters of the pipeline. Defaults are the quindrant-192 values;
    they have NOT yet been validated on held-out objects (open task)."""
    ang_deg: float = 45.0       # normal-angle threshold for cut candidates
    nz_graze: float = 0.25      # grazing-rim threshold (internal silhouettes)
    res_pct: float = 98.0       # residual percentile for coverage-repair cuts
    sign_gap: float = 0.3       # nz asymmetry that fixes the occlusion sign
    w_occ: float = 0.002        # weak pull-to-zero on sign-constrained seams
    w_other: float = 0.02       # weak pull-to-zero on unclassified seams
    w_violation: float = 10.0   # penalty for violated occlusion ordering
    max_iters: int = 100        # offset-solve penalty iterations


@dataclass
class EdgeSystem:
    """The in-mask 4-neighbor edge system. Every edge e has an equation
    z[V[e]] - z[U[e]] = b[e] plus the normal-geometry features used for
    detection (endpoint normal agreement and nz values)."""
    A: csr_matrix              # (E, N) signed incidence
    b: FloatArray              # (E,) target gradients
    U: IntArray                # (E,) source pixel index (into masked pixels)
    V: IntArray                # (E,) destination pixel index
    cosang: FloatArray         # (E,) cos(angle between endpoint normals)
    nz_u: FloatArray           # (E,) nz at U
    nz_v: FloatArray           # (E,) nz at V
    ys: IntArray               # (N,) pixel rows
    xs: IntArray               # (N,) pixel cols


@dataclass
class DiscontinuityResult:
    depth: FloatArray          # (H, W) integrated depth, NaN outside the mask
    components: IntArray       # (H, W) component id, -1 outside the mask
    n_components: int
    n_cut_edges: int
    n_sign_constrained: int


def build_edge_system(normals: FloatArray, mask: BoolArray, scale: float) -> EdgeSystem:
    from poissonDepth.baselines import _slopes
    H, W = mask.shape
    p, q = _slopes(normals, scale)
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.where(mask)
    idx[ys, xs] = np.arange(ys.size)
    U, V, b, cosang, nz_u, nz_v = [], [], [], [], [], []
    for i, j in zip(ys.tolist(), xs.tolist()):
        if j + 1 < W and mask[i, j + 1]:
            U.append(idx[i, j]); V.append(idx[i, j + 1]); b.append(p[i, j])
            cosang.append(float(normals[i, j] @ normals[i, j + 1]))
            nz_u.append(normals[i, j, 2]); nz_v.append(normals[i, j + 1, 2])
        if i + 1 < H and mask[i + 1, j]:
            U.append(idx[i, j]); V.append(idx[i + 1, j]); b.append(q[i, j])
            cosang.append(float(normals[i, j] @ normals[i + 1, j]))
            nz_u.append(normals[i, j, 2]); nz_v.append(normals[i + 1, j, 2])
    Ua = np.asarray(U); Va = np.asarray(V)
    E, N = len(b), ys.size
    A = coo_matrix((np.concatenate([np.ones(E), -np.ones(E)]),
                    (np.concatenate([np.arange(E), np.arange(E)]),
                     np.concatenate([Va, Ua]))), shape=(E, N)).tocsr()
    return EdgeSystem(A=A, b=np.asarray(b), U=Ua, V=Va,
                      cosang=np.asarray(cosang), nz_u=np.asarray(nz_u),
                      nz_v=np.asarray(nz_v), ys=ys, xs=xs)


def detect_cuts(es: EdgeSystem, cfg: DiscontinuityConfig
                ) -> tuple[BoolArray, FloatArray]:
    """Cut candidates + occlusion signs. Sign convention for edge equation
    z_V - z_U = b + jump: sgn = -1 means U is the occluder (nearer, jump <= 0),
    sgn = +1 means V is the occluder (jump >= 0), 0 = unconstrained."""
    N = es.A.shape[1]
    r0 = es.A @ splu((es.A.T @ es.A + 1e-9 * eye(N, format="csc")).tocsc()) \
        .solve(es.A.T @ es.b) - es.b
    cand = (es.cosang < np.cos(np.radians(cfg.ang_deg))) \
        | (np.minimum(es.nz_u, es.nz_v) < cfg.nz_graze)
    cand |= np.abs(r0) > np.percentile(np.abs(r0), cfg.res_pct)
    sgn = np.zeros(len(es.b))
    sgn[(es.nz_v - es.nz_u) > cfg.sign_gap] = -1.0
    sgn[(es.nz_u - es.nz_v) > cfg.sign_gap] = +1.0
    return cand, sgn


def integrate_components_signs(normals: FloatArray, mask: BoolArray, scale: float,
                               cfg: DiscontinuityConfig = DiscontinuityConfig()
                               ) -> DiscontinuityResult:
    """Full pipeline: detect -> decompose -> place. See module docstring."""
    H, W = mask.shape
    es = build_edge_system(normals, mask, scale)
    N = es.A.shape[1]
    cand, sgn = detect_cuts(es, cfg)

    # decompose: solve with cut edges removed (per-component clean solves)
    w = (~cand).astype(float)
    zA = splu((es.A.T @ diags(w) @ es.A + 1e-8 * eye(N, format="csc")).tocsc()) \
        .solve(es.A.T @ (w * es.b))
    keep = ~cand
    Adj = csr_matrix((np.ones(int(keep.sum())), (es.U[keep], es.V[keep])),
                     shape=(N, N))
    nc, comp = connected_components(Adj + Adj.T, directed=False)

    # place: one offset per component, occlusion-sign constrained
    ce = np.where(cand & (comp[es.U] != comp[es.V]))[0]
    d = (zA[es.V[ce]] - zA[es.U[ce]]) - es.b[ce]
    cu, cv, se = comp[es.U[ce]], comp[es.V[ce]], sgn[ce]
    root = int(np.argmax(np.bincount(comp)))
    o = np.zeros(nc)
    for _ in range(cfg.max_iters):
        jump = d + o[cv] - o[cu]
        wgt = np.full(len(ce), cfg.w_other)
        occ = se != 0
        wgt[occ] = cfg.w_occ
        wgt[occ & (se * jump < 0)] = cfg.w_violation
        M = np.zeros((nc, nc))
        rhs = np.zeros(nc)
        np.add.at(M, (cv, cv), wgt); np.add.at(M, (cu, cu), wgt)
        np.add.at(M, (cv, cu), -wgt); np.add.at(M, (cu, cv), -wgt)
        np.add.at(rhs, cv, -wgt * d); np.add.at(rhs, cu, wgt * d)
        M += np.eye(nc) * 1e-6
        M[root] = 0.0
        M[root, root] = 1.0
        rhs[root] = 0.0
        o_new = np.linalg.solve(M, rhs)
        if np.max(np.abs(o_new - o)) < 1e-10:
            o = o_new
            break
        o = o_new

    z = zA + o[comp]
    depth = np.full((H, W), np.nan)
    depth[es.ys, es.xs] = z
    comp_map = np.full((H, W), -1, dtype=np.int64)
    comp_map[es.ys, es.xs] = comp
    return DiscontinuityResult(depth=depth, components=comp_map, n_components=nc,
                               n_cut_edges=int(cand.sum()),
                               n_sign_constrained=int((sgn[cand & (sgn != 0)] != 0).sum()))


def main() -> None:
    from poissonDepth.meshToDepth.orthographic_proj import rasterize_orthographic
    from poissonDepth.main import QUINTANT_OBJ, align_depth, metrics, pick_view

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", type=int, default=192)
    ap.add_argument("--ang-deg", type=float, default=DiscontinuityConfig.ang_deg)
    ap.add_argument("--nz-graze", type=float, default=DiscontinuityConfig.nz_graze)
    ap.add_argument("--res-pct", type=float, default=DiscontinuityConfig.res_pct)
    ap.add_argument("--sign-gap", type=float, default=DiscontinuityConfig.sign_gap)
    ap.add_argument("--w-occ", type=float, default=DiscontinuityConfig.w_occ)
    ap.add_argument("--w-other", type=float, default=DiscontinuityConfig.w_other)
    args = ap.parse_args()
    cfg = DiscontinuityConfig(ang_deg=args.ang_deg, nz_graze=args.nz_graze,
                              res_pct=args.res_pct, sign_gap=args.sign_gap,
                              w_occ=args.w_occ, w_other=args.w_other)

    name, R = pick_view(QUINTANT_OBJ)
    r = rasterize_orthographic(QUINTANT_OBJ, args.res, args.res,
                               extrinsic=(R, np.zeros(3)))
    out = integrate_components_signs(r.normals, r.mask, r.intrinsics.scale, cfg)
    valid = r.mask & np.isfinite(out.depth)
    za, _ = align_depth(out.depth, r.depth, valid)
    m = metrics(za, r.depth, valid)
    amp = float(np.std(za[valid]) / np.std(r.depth[valid]))
    print(f"quindrant {name} {args.res}px: corr={m['corr']:.4f} "
          f"relRMSE={m['rel_rmse_affine'] * 100:.2f}% amp={amp:.3f} | "
          f"{out.n_components} components, {out.n_cut_edges} cut edges, "
          f"{out.n_sign_constrained} sign-constrained")


if __name__ == "__main__":
    main()
