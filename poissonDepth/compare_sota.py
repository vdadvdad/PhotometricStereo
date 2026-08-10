"""
The decisive comparison: smooth integration (DCT, masked-CG, and BiNI k=0)
vs discontinuity-aware SOTA (BiNI k>0) on the quintant.

This isolates WHERE faithful reconstruction comes from. Walk on Spheres and
masked-CG both solve the smooth Poisson model -> they share BiNI's k=0 result
(~the 0.54 ceiling). Only the discontinuity-aware weighting (k>0) breaks it.
So the lever is the FORMULATION (discontinuity-awareness), not the solver
(grid vs grid-free). BiNI is the official ECCV'22 SOTA implementation
(external/bini, git-ignored).

Run:  uv run python -m poissonDepth.compare_sota --res 256
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
import time
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from poissonDepth.main import OUT_DIR, QUINTANT_OBJ, VIEWS, align_depth, integrate_dct, metrics, pick_view
from poissonDepth.baselines import integrate_masked_poisson
from poissonDepth.meshToDepth.orthographic_proj import rasterize_orthographic

_BINI = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "external", "bini")


def _load_bini():
    """Import BiNI's simple CPU solver, stubbing pyvista/tqdm (we only need depth)."""
    pv = types.ModuleType("pyvista"); pv.PolyData = lambda *a, **k: None
    sys.modules.setdefault("pyvista", pv)
    tq = types.ModuleType("tqdm"); tqa = types.ModuleType("tqdm.auto")
    tqa.tqdm = lambda it=None, *a, **k: (it if it is not None else [])
    tq.auto = tqa; sys.modules.setdefault("tqdm", tq); sys.modules.setdefault("tqdm.auto", tqa)
    if _BINI not in sys.path:
        sys.path.insert(0, _BINI)
    import bilateral_normal_integration_simple as b
    return b.bilateral_normal_integration


def _flip_front(normals):
    n = normals.copy(); f = n[..., 2] < 0; n[f] = -n[f]
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--view", default=None)
    ap.add_argument("--ks", type=float, nargs="+", default=[0.0, 2.0, 4.0])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    name, R = (args.view, VIEWS[args.view]) if args.view in VIEWS else pick_view(QUINTANT_OBJ)
    r = rasterize_orthographic(QUINTANT_OBJ, args.res, args.res, extrinsic=(R, np.zeros(3)))
    mask, true, scale = r.mask, r.depth, r.intrinsics.scale
    rng = float(true[mask].max() - true[mask].min())
    print(f"quintant view {name} {args.res}px, {int(mask.sum())} px, depth range {rng:.3f}")

    results = {}
    dct, _ = align_depth(integrate_dct(r.normals, mask, scale), true, mask)
    results["DCT (smooth)"] = (dct, metrics(dct, true, mask))
    msk, _ = align_depth(integrate_masked_poisson(r.normals, mask, scale), true, mask)
    results["masked-CG (smooth)"] = (msk, metrics(msk, true, mask))

    bini = _load_bini()
    nmap = _flip_front(r.normals)
    for k in args.ks:
        t = time.time()
        depth, *_ = bini(nmap, mask, k=k, max_iter=(2 if k == 0 else 100), tol=1e-5)
        dm = np.full_like(true, np.nan); dm[mask] = depth[mask] if depth.shape == true.shape else depth
        dm, _ = align_depth(dm, true, mask)
        tag = f"BiNI k={k:g}" + (" (smooth)" if k == 0 else " (discont.)")
        results[tag] = (dm, metrics(dm, true, mask))
        print(f"  {tag:<22} {time.time()-t:5.1f}s")

    print(f"\n  {'method':<22}{'corr':>7}{'relRMSE':>9}{'affine-relRMSE':>16}")
    for tag, (_, m) in results.items():
        print(f"  {tag:<22}{m['corr']:>7.3f}{m['rel_rmse']*100:>8.1f}%{m['rel_rmse_affine']*100:>15.1f}%")

    cols = len(results) + 1
    fig, ax = plt.subplots(1, cols, figsize=(3.6 * cols, 4))
    im = ax[0].imshow(np.where(mask, true, np.nan)); ax[0].set_title("True depth"); ax[0].axis("off")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    for a, (tag, (dm, m)) in zip(ax[1:], results.items()):
        im = a.imshow(np.where(mask, dm, np.nan)); a.axis("off")
        a.set_title(f"{tag}\ncorr {m['corr']:.2f}", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"Quintant {name} {args.res}px: smooth integration vs discontinuity-aware SOTA (BiNI)")
    fig.tight_layout()
    out = osp.join(OUT_DIR, f"compare_sota_{name}_{args.res}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"\n  figure -> {out}")


if __name__ == "__main__":
    main()
