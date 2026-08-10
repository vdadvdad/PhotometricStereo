"""
The decisive comparison: smooth integration (DCT, masked-CG, and BiNI k=0)
vs discontinuity-aware SOTA (BiNI k>0) on the quintant.

This isolates WHERE faithful reconstruction comes from. Walk on Spheres and
masked-CG both solve the smooth Poisson model -> they share BiNI's k=0 result
(~the 0.54 ceiling). Only the discontinuity-aware weighting (k>0) breaks it.
So the lever is the FORMULATION (discontinuity-awareness), not the solver
(grid vs grid-free). BiNI is the official ECCV'22 SOTA implementation
(external/bini, git-ignored).

Run:  uv run python solvers/bini.py --res 256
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

from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl
from photometric_stereo.examples_and_comparisons.gt_depth_checker import align_depth, metrics
from photometric_stereo.normals_to_depth.dct_poisson import integrate_dct
from photometric_stereo.normals_to_depth.dni_poisson import integrate_masked_poisson
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
OUT_DIR = osp.join(_ROOT, "solutions", "compare_sota")

VIEWS: dict[str, np.ndarray | None] = {"fit": None}

_BINI = osp.join(_ROOT, "external", "bini")


def pick_view(obj_path: str) -> tuple[str, np.ndarray | None]:
    """Default to fit-to-image orthographic rasterization."""
    del obj_path
    return "fit", None


def _load_bini():
    """Import BiNI's simple CPU solver, stubbing pyvista/tqdm (we only need depth)."""
    mod_path = osp.join(_BINI, "bilateral_normal_integration_simple.py")
    if not osp.isfile(mod_path):
        raise ModuleNotFoundError(
            "bilateral_normal_integration_simple not found. Clone BiNI into external/bini:\n"
            "  git clone https://github.com/hoshino042/bilateral_normal_integration.git external/bini"
        )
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


def main(
    object_name="camshaftBox.obj",
    res=512,
    angle_x=0.0,
    angle_y=45.0,
    angle_z=0.0,
    view=None,
    ks=None,
):
    QUINTANT_OBJ = osp.join(_ROOT, object_name)
    OBJECT_TYPE = osp.splitext(osp.basename(QUINTANT_OBJ))[0]
    if ks is None:
        ks = [4.0]
    os.makedirs(OUT_DIR, exist_ok=True)

    name, extrinsic = (
        (view, VIEWS[view])
        if view in VIEWS
        else pick_view(QUINTANT_OBJ)
    )
    if extrinsic is not None:
        r = rasterize_stl(
            QUINTANT_OBJ, res, res, extrinsic=(extrinsic, np.zeros(3)),
            angle_x=angle_x, angle_y=angle_y, angle_z=angle_z,
        )
    else:
        r = rasterize_stl(
            QUINTANT_OBJ, res, res,
            angle_x=angle_x, angle_y=angle_y, angle_z=angle_z,
        )
    normals, true, mask, world_x, world_y = r
    scale = 1.0
    rng = float(true[mask].max() - true[mask].min())
    print(f"quintant view {name} {res}px, {int(mask.sum())} px, depth range {rng:.3f}")

    results = {}
    dct, _ = align_depth(integrate_dct(normals, mask, scale), true, mask)
    results["DCT (smooth)"] = (dct, metrics(dct, true, mask))
    msk, _ = align_depth(integrate_masked_poisson(normals, mask, scale), true, mask)
    results["masked-CG (smooth)"] = (msk, metrics(msk, true, mask))

    mesh_writer = MeshFromSolution(OBJECT_TYPE)
    bini = _load_bini()
    nmap = _flip_front(normals)
    for k in ks:
        t = time.time()
        depth, *_ = bini(nmap, mask, k=k, max_iter=(2 if k == 0 else 100), tol=1e-5)
        dm = np.full_like(true, np.nan); dm[mask] = depth[mask] if depth.shape == true.shape else depth
        ply_name = f"bini_k{k:g}.ply"
        mesh_writer.save_mesh(depth=dm, mask=mask, name=ply_name, remove_statistical_outliers=False, outlier_nb_neighbors=20, outlier_std_ratio=3.0)
        print(f"  mesh -> solutions/{OBJECT_TYPE}/{ply_name}")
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
    fig.suptitle(f"Quintant {name} {res}px: smooth integration vs discontinuity-aware SOTA (BiNI)")
    fig.tight_layout()
    out = osp.join(OUT_DIR, f"compare_sota_{QUINTANT_OBJ.split('/')[-1]}_{res}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"\n  figure -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", default="quindrant.obj")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--view", default=None)
    ap.add_argument("--ks", type=float, nargs="+", default=[4.0])
    ap.add_argument("--angle-x", type=float, default=90.0)
    ap.add_argument("--angle-y", type=float, default=0.0)
    ap.add_argument("--angle-z", type=float, default=0.0)
    cli = ap.parse_args()
    main(
        object_name=cli.object,
        res=cli.res,
        view=cli.view,
        ks=cli.ks,
        angle_x=cli.angle_x,
        angle_y=cli.angle_y,
        angle_z=cli.angle_z,
    )
