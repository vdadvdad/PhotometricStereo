"""Ground-truth extraction and evaluation, kept separate from every solver.

- render_gt():   orthographic GT (depth, normals, mask) for any mesh, with
                 automatic or named view selection.
- evaluate():    gauge-aligned corr / affine-relRMSE / amplitude ratio.
- chamfer():     symmetric 3D Chamfer distance (% of GT bbox diagonal) --
                 the geometry-first metric (correlation is affine-invariant
                 and blind to magnitude blow-ups; Chamfer is not).
- run_bench():   all baselines + ours on one mesh, one table.

Run:
    .venv/bin/python -m poissonDepth.evaluation                      # quindrant
    .venv/bin/python -m poissonDepth.evaluation --mesh fence.obj --res 256
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from poissonDepth.meshToDepth.orthographic_proj import OrthoRender, rasterize_orthographic
from poissonDepth.main import QUINTANT_OBJ, align_depth, integrate_dct, metrics, pick_view

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass
class EvalResult:
    corr: float
    rel_rmse_affine: float
    amplitude_ratio: float
    chamfer_pct: float | None = None


def render_gt(mesh_path: str, res: int, view: str | None = None) -> OrthoRender:
    """Rasterize the mesh orthographically; pick the densest principal view
    unless one is named (+Z, -Z, +X, -X, +Y, -Y)."""
    from poissonDepth.main import VIEWS
    if view is not None and view in VIEWS:
        R = VIEWS[view]
    else:
        _, R = pick_view(mesh_path)
    return rasterize_orthographic(mesh_path, res, res, extrinsic=(R, np.zeros(3)))


def evaluate(pred: FloatArray, gt: FloatArray, mask: BoolArray,
             with_chamfer: bool = False, render: OrthoRender | None = None
             ) -> EvalResult:
    """Gauge-align pred to gt on the valid mask, then score."""
    valid = mask & np.isfinite(pred) & np.isfinite(gt)
    aligned, _ = align_depth(pred, gt, valid)
    m = metrics(aligned, gt, valid)
    amp = float(np.std(aligned[valid]) / (np.std(gt[valid]) + 1e-12))
    ch = None
    if with_chamfer:
        assert render is not None, "chamfer needs the render for intrinsics"
        ch = chamfer(aligned, gt, mask, render)
    return EvalResult(corr=float(m["corr"]),
                      rel_rmse_affine=float(m["rel_rmse_affine"]),
                      amplitude_ratio=amp, chamfer_pct=ch)


def chamfer(pred_aligned: FloatArray, gt: FloatArray, mask: BoolArray,
            render: OrthoRender, trim: float = 0.0) -> float:
    """Symmetric mean nearest-neighbor distance between the two 3D clouds,
    as % of the GT bbox diagonal. ``trim`` drops the worst fraction of NN
    distances on each side (robust variant)."""
    intr = render.intrinsics
    H, W = mask.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    X = (u - intr.cx) / intr.scale
    Y = -(v - intr.cy) / intr.scale
    gtp = np.stack([X[mask], Y[mask], gt[mask]], axis=1)
    diag = float(np.linalg.norm(gtp.max(0) - gtp.min(0)))
    pp = np.stack([X[mask], Y[mask], pred_aligned[mask]], axis=1)
    pp = pp[np.isfinite(pp[:, 2])]
    d1 = cKDTree(gtp).query(pp)[0]
    d2 = cKDTree(pp).query(gtp)[0]
    if trim > 0:
        d1 = np.sort(d1)[:int(len(d1) * (1 - trim))]
        d2 = np.sort(d2)[:int(len(d2) * (1 - trim))]
    return float((d1.mean() + d2.mean()) / 2 / diag * 100)


def _load_bini_fn():
    from poissonDepth.compare_sota import _load_bini
    return _load_bini()


def run_bench(mesh_path: str, res: int, view: str | None = None,
              with_chamfer: bool = True, include_wost: bool = False) -> None:
    """One mesh, every method, one table. WoSt (screened, slow, known-biased)
    is opt-in; the hybrid tile-walk solver is exercised via hybrid_solver's
    own check instead of here (it converges to masked-CG by construction)."""
    from poissonDepth.baselines import integrate_masked_poisson
    from poissonDepth.compare_sota import _flip_front
    from poissonDepth.discontinuity import integrate_components_signs

    r = render_gt(mesh_path, res, view)
    gt, mask, scale = r.depth, r.mask, r.intrinsics.scale
    print(f"{mesh_path} @ {res}px: {int(mask.sum())} mask px, "
          f"depth range {float(np.nanmax(gt[mask]) - np.nanmin(gt[mask])):.4f}")

    preds: dict[str, FloatArray] = {}
    preds["DCT"] = integrate_dct(r.normals, mask, scale)
    preds["masked-CG"] = integrate_masked_poisson(r.normals, mask, scale)
    bini = _load_bini_fn()
    nb = _flip_front(r.normals)
    for k in (0, 2):
        out = bini(nb, mask, k=k, max_iter=(2 if k == 0 else 100), tol=1e-5)
        dep = out[0] if isinstance(out, tuple) else out
        dm = np.full(mask.shape, np.nan)
        dm[mask] = dep[mask] if dep.shape == mask.shape else dep
        preds[f"BiNI-k{k}"] = dm
    preds["ours"] = integrate_components_signs(r.normals, mask, scale).depth
    if include_wost:
        from poissonDepth.wost_integrate import integrate_wost
        preds["WoSt-screened"] = integrate_wost(r.normals, mask, scale,
                                                n_walks=512, sigma=2e-3, subsample=2)

    hdr = f"  {'method':<16}{'corr':>8}{'relRMSE':>10}{'amp':>7}"
    if with_chamfer:
        hdr += f"{'chamfer%':>10}"
    print(hdr)
    for tag, pred in preds.items():
        e = evaluate(pred, gt, mask, with_chamfer=with_chamfer, render=r)
        row = f"  {tag:<16}{e.corr:>8.4f}{e.rel_rmse_affine * 100:>9.2f}%{e.amplitude_ratio:>7.3f}"
        if with_chamfer and e.chamfer_pct is not None:
            row += f"{e.chamfer_pct:>10.3f}"
        print(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", default=QUINTANT_OBJ,
                    help="mesh path (default: the astronomical quintant)")
    ap.add_argument("--res", type=int, default=192)
    ap.add_argument("--view", default=None, help="+Z/-Z/+X/-X/+Y/-Y (default: auto)")
    ap.add_argument("--no-chamfer", action="store_true")
    ap.add_argument("--wost", action="store_true", help="include screened WoSt (slow)")
    args = ap.parse_args()
    run_bench(args.mesh, args.res, args.view,
              with_chamfer=not args.no_chamfer, include_wost=args.wost)


if __name__ == "__main__":
    main()
