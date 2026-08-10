"""
Depth-from-normals, phase 1: orthographic projection -> DCT Poisson integration.

End-to-end, self-contained chain (one script):

  1. Orthographic projection of a mesh -> (true depth, surface normals, mask)
     via ``rasterize_orthographic`` (trimesh ray casting).
  2. DCT / Neumann-BC Poisson integration of the normal field -> estimated depth.
     The DCT math is inlined here on purpose: importing ``solver_abstract`` drags
     in meshlib and ``solver`` drags in the (uninstalled) open3d.
  3. Align away the integration ambiguities (additive constant + sign) and
     compare estimated vs. true depth (RMSE / MAE / correlation + figures).

The chain is FIRST validated on a unit sphere -- a closed-form heightfield --
so a convention/sign bug in the integrator is separated from "the quintant is
just a hard, self-occluding object". Walk on Stars is NOT used or needed here;
DCT is the baseline this phase delivers.

Run:
    uv run python -m poissonDepth.main                 # sphere check + quintant
    uv run python -m poissonDepth.main --res 192       # smaller/faster
    uv run python -m poissonDepth.main --skip-quintant # sphere only
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
import tempfile
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless: save figures, never open a window
import matplotlib.pyplot as plt

# Make ``poissonDepth`` importable whether run as a module or a bare script.
_REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from poissonDepth.meshToDepth.orthographic_proj import (  # noqa: E402
    OrthoRender,
    rasterize_orthographic,
)

QUINTANT_OBJ = osp.join(
    _REPO_ROOT,
    "astronomical-quintant/source/4103_103_V_Kwintant_astronomiczny",
    "4103_103_V_Kwintant_astronomiczny.obj",
)
OUT_DIR = osp.join(_REPO_ROOT, "results", "poisson")


# --------------------------------------------------------------------------- #
# DCT Poisson integration (inlined; Neumann boundary conditions)
# --------------------------------------------------------------------------- #
def integrate_dct(
    normals: np.ndarray,
    mask: np.ndarray,
    scale: float,
    max_slope: float = 50.0,
    nz_floor: float = 1e-3,
) -> np.ndarray:
    """Integrate a normal field to depth (world z-units) by DCT Poisson solve.

    The rasterizer returns world/camera-frame normals; visible front-facing
    surfaces must point toward the camera (+Z), so we flip any face wound the
    other way. For a heightfield ``z = f(x, y)`` the outward normal is
    ``(-f_x, -f_y, 1)`` (unnormalized), giving slopes ``f_x = -nx/nz`` and
    ``f_y = -ny/nz``.

    Pixel grid vs. world (see ``orthographic_proj``): ``x = (j - cx)/scale`` and
    ``y = -(i - cy)/scale`` (rows flip y). Hence the per-pixel depth gradients
        p = dZ/dj = f_x / scale      = (-nx/nz) / scale
        q = dZ/di = -f_y / scale     = ( ny/nz) / scale
    Integrating ``div(p, q)`` recovers Z directly in world z-units.
    """
    from scipy.fft import dctn, idctn

    n = normals.copy()
    # Flip inward-wound faces so all visible normals face the camera (nz >= 0).
    flip = n[..., 2] < 0
    n[flip] = -n[flip]
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    nz_safe = np.where(np.abs(nz) < nz_floor, nz_floor, nz)

    slope_x = np.clip(-nx / nz_safe, -max_slope, max_slope)  # f_x
    slope_y = np.clip(ny / nz_safe, -max_slope, max_slope)   # -f_y already
    p = slope_x / scale
    q = slope_y / scale

    # Outside the silhouette there is no surface; zero the gradients there.
    p[~mask] = 0.0
    q[~mask] = 0.0

    H, W = mask.shape
    div = np.zeros((H, W), dtype=np.float64)
    div[:, 1:-1] += 0.5 * (p[:, 2:] - p[:, :-2])
    div[1:-1, :] += 0.5 * (q[2:, :] - q[:-2, :])

    F = dctn(div, type=2, norm="ortho")
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    denom = 2.0 * (np.cos(np.pi * ii / H) + np.cos(np.pi * jj / W) - 2.0)
    denom[0, 0] = 1.0
    Z = F / denom
    Z[0, 0] = 0.0  # depth defined up to an additive constant
    return idctn(Z, type=2, norm="ortho")


# --------------------------------------------------------------------------- #
# Alignment + metrics (depth is recovered up to offset and possibly sign)
# --------------------------------------------------------------------------- #
def align_depth(est: np.ndarray, true: np.ndarray, mask: np.ndarray):
    """Resolve the offset/sign ambiguity of the integrated depth.

    Returns ``(est_aligned, flipped)``. A triggered flip is a smell that the
    sign convention is off, so we surface it to the caller.
    """
    e, t = est[mask], true[mask]
    flipped = False
    if np.corrcoef(e, t)[0, 1] < 0:
        est = -est
        e = -e
        flipped = True
    est = est - e.mean() + t.mean()
    return est, flipped


def metrics(est: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict:
    e, t = est[mask], true[mask]
    diff = e - t
    rng = float(t.max() - t.min())
    rmse = float(np.sqrt(np.mean(diff**2)))
    # Best-case shape match: optimal affine (scale + offset) fit of est -> true.
    A = np.column_stack([e, np.ones_like(e)])
    (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
    rmse_affine = float(np.sqrt(np.mean((a * e + b - t) ** 2)))
    return {
        "rmse": rmse,
        "mae": float(np.mean(np.abs(diff))),
        "corr": float(np.corrcoef(e, t)[0, 1]),
        "depth_range": rng,
        "rel_rmse": rmse / rng if rng > 0 else float("nan"),
        "rmse_affine": rmse_affine,
        "rel_rmse_affine": rmse_affine / rng if rng > 0 else float("nan"),
    }


def _fmt(m: dict) -> str:
    return (
        f"corr={m['corr']:.4f}  RMSE={m['rmse']:.5f}  MAE={m['mae']:.5f}  "
        f"rel_RMSE={m['rel_rmse']*100:.1f}%  "
        f"(affine-fit rel_RMSE={m['rel_rmse_affine']*100:.1f}%)"
    )


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save_comparison(
    render: OrthoRender, est: np.ndarray, title: str, path: str
) -> None:
    mask = render.mask
    true = render.depth.copy()
    err = np.abs(est - true)
    bg = np.nan
    true_v = np.where(mask, true, bg)
    est_v = np.where(mask, est, bg)
    err_v = np.where(mask, err, bg)
    rgb = (np.clip(render.normals * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    rgb[~mask] = 0

    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    for a in ax:
        a.axis("off")
    im0 = ax[0].imshow(true_v); ax[0].set_title("True depth (z)")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].imshow(est_v); ax[1].set_title("DCT-estimated depth")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    im2 = ax[2].imshow(err_v, cmap="magma"); ax[2].set_title("|error|")
    fig.colorbar(im2, ax=ax[2], fraction=0.046)
    ax[3].imshow(rgb); ax[3].set_title("Surface normals")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Step 1+2+3 on the unit sphere (validation gate)
# --------------------------------------------------------------------------- #
def validate_sphere(res: int) -> bool:
    import trimesh

    print(f"\n=== SPHERE VALIDATION ({res}x{res}) ===")
    sphere = trimesh.primitives.Sphere(radius=1.0, subdivisions=5)
    with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as f:
        sphere.export(f.name)
        render = rasterize_orthographic(f.name, height=res, width=res)
    os.unlink(f.name)

    # Closed-form check of the rasterizer itself (interior only; facets graze
    # at the silhouette).
    H, W = render.depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - render.intrinsics.cx) / render.intrinsics.scale
    y = -(v - render.intrinsics.cy) / render.intrinsics.scale
    r2 = x * x + y * y
    interior = (r2 < 0.81) & render.mask
    z_true = np.sqrt(np.clip(1.0 - r2, 0.0, None))
    depth_err = float(np.abs(render.depth[interior] - z_true[interior]).max())
    print(f"rasterizer: max|depth err| (r<0.9) = {depth_err:.4f}")

    est = integrate_dct(render.normals, render.mask, render.intrinsics.scale)
    est_a, flipped = align_depth(est, render.depth, render.mask)
    m_all = metrics(est_a, render.depth, render.mask)
    # Interior metrics avoid silhouette facet noise -> the real quality signal.
    est_i, _ = align_depth(est, render.depth, interior)
    m_in = metrics(est_i, render.depth, interior)
    print(f"DCT vs true  (full mask): {_fmt(m_all)}  flip={flipped}")
    print(f"DCT vs true  (interior) : {_fmt(m_in)}")

    save_comparison(render, est_a, f"Sphere ({res}px) DCT integration",
                    osp.join(OUT_DIR, "sphere_dct.png"))

    ok = (m_in["corr"] > 0.99) and not flipped and (depth_err < 0.05)
    print("RESULT:", "PASS" if ok else "FAIL",
          "(interior corr>0.99, no sign flip, rasterizer accurate)")
    return ok


# --------------------------------------------------------------------------- #
# Pick the most face-on principal-axis view (best heightfield for DCT)
# --------------------------------------------------------------------------- #
def _rot_y(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0],
                     [-np.sin(t), 0, np.cos(t)]])


def _rot_x(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)],
                     [0, np.sin(t), np.cos(t)]])


VIEWS = {
    "+Z": np.eye(3),
    "+X": _rot_y(-90),
    "-X": _rot_y(90),
    "+Y": _rot_x(90),
    "-Y": _rot_x(-90),
}


def pick_view(mesh_path: str, coarse: int = 56) -> tuple[str, np.ndarray]:
    """Rasterize each principal-axis view coarsely; keep the densest silhouette
    (most visible surface == most heightfield-like front to integrate)."""
    print(f"\n=== CHOOSING ORTHOGRAPHIC VIEW (coarse {coarse}x{coarse}) ===")
    best, best_hits = None, -1
    t0 = np.zeros(3)
    for name, R in VIEWS.items():
        r = rasterize_orthographic(mesh_path, coarse, coarse, extrinsic=(R, t0))
        hits = int(r.mask.sum())
        frac = hits / (coarse * coarse)
        print(f"  view {name}: {hits:5d} hits ({frac*100:4.1f}% of frame)")
        if hits > best_hits:
            best, best_hits, name_best = R, hits, name
    print(f"  -> chose view {name_best}")
    return name_best, best


# --------------------------------------------------------------------------- #
# Step 1+2+3 on the quintant
# --------------------------------------------------------------------------- #
def run_quintant(res: int, view: str | None) -> None:
    if not osp.exists(QUINTANT_OBJ):
        print(f"\n[skip] quintant OBJ not found at {QUINTANT_OBJ}")
        return
    print(f"\n=== ASTRONOMICAL QUINTANT ({res}x{res}) ===")
    if view and view in VIEWS:
        name, R = view, VIEWS[view]
        print(f"using requested view {name}")
    else:
        name, R = pick_view(QUINTANT_OBJ)

    t = time.time()
    render = rasterize_orthographic(QUINTANT_OBJ, res, res,
                                    extrinsic=(R, np.zeros(3)))
    print(f"rasterized in {time.time()-t:.1f}s  "
          f"({int(render.mask.sum())} valid px, "
          f"{render.mask.mean()*100:.1f}% of frame)")

    est = integrate_dct(render.normals, render.mask, render.intrinsics.scale)
    est_a, flipped = align_depth(est, render.depth, render.mask)
    m = metrics(est_a, render.depth, render.mask)
    print(f"DCT vs true depth: {_fmt(m)}  sign_flip={flipped}")

    out = osp.join(OUT_DIR, f"quintant_{name}_{res}.png")
    save_comparison(render, est_a, f"Quintant view {name} ({res}px) DCT", out)
    print(f"figure -> {out}")
    print("note: DCT integrates a single rectangular heightfield, so error "
          "concentrates at self-occlusions / silhouette gaps (expected).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", type=int, default=256, help="output resolution")
    ap.add_argument("--sphere-res", type=int, default=192)
    ap.add_argument("--view", default=None,
                    help="force a view (+Z/-X/...); default auto-picks densest")
    ap.add_argument("--skip-sphere", action="store_true")
    ap.add_argument("--skip-quintant", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if not args.skip_sphere:
        ok = validate_sphere(args.sphere_res)
        if not ok:
            print("\n** sphere validation FAILED -- not trusting quintant "
                  "numbers; fix conventions first. **")
    if not args.skip_quintant:
        run_quintant(args.res, args.view)


if __name__ == "__main__":
    main()
