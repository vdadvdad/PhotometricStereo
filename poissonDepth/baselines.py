"""
Grid-based normal-integration baselines for depth-from-normals.

These complement the DCT (Frankot-Chellappa) baseline in ``main.py``:

  * ``integrate_dct``              -- full-rectangle DCT / Neumann solve. IGNORES
                                      the mask (zeros gradients in the background),
                                      so depth leaks across the silhouette and the
                                      amplitude gets compressed.  [defined in main]
  * ``integrate_masked_poisson``  -- least-squares Poisson on the MASKED domain
                                      only, with the natural Neumann BC at the true
                                      silhouette. Direct sparse solve of the normal
                                      equations (no iterative-convergence ambiguity).

Why a second baseline: respecting the silhouette recovers depth AMPLITUDE that the
full-rectangle DCT flattens. Its *accuracy ceiling* on intricate objects is then set
not by the linear solver but by the NON-INTEGRABILITY of the normal-derived gradient
field -- the curl that appears at occlusion boundaries and sub-pixel structures.
That is reported here as the relative gradient residual ``||A z - b|| / ||b||``:
a smooth Poisson model (grid-based OR grid-free, e.g. Walk on Stars) cannot drive it
below the non-integrable fraction, so all such methods share the same ceiling.

Run:
    uv run python -m poissonDepth.baselines              # sphere + quintant
    uv run python -m poissonDepth.baselines --res 192
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve

from poissonDepth.main import (
    OUT_DIR,
    QUINTANT_OBJ,
    VIEWS,
    align_depth,
    integrate_dct,
    metrics,
    pick_view,
)
from poissonDepth.meshToDepth.orthographic_proj import (
    OrthoRender,
    rasterize_orthographic,
)


def _slopes(normals, scale, max_slope=50.0, nz_floor=1e-3):
    """Per-pixel depth gradients (p = dZ/dj, q = dZ/di) in world z-units, using
    the exact same convention as ``integrate_dct`` (front-facing flip included)."""
    n = normals.copy()
    flip = n[..., 2] < 0
    n[flip] = -n[flip]
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    nzs = np.where(np.abs(nz) < nz_floor, nz_floor, nz)
    p = np.clip(-nx / nzs, -max_slope, max_slope) / scale
    q = np.clip(ny / nzs, -max_slope, max_slope) / scale
    return p, q


def integrate_masked_poisson(
    normals, mask, scale, max_slope=50.0, nz_floor=1e-3, return_residual=False
):
    """Least-squares depth on the masked domain (natural Neumann BC at the
    silhouette). Solves ``min_z ||A z - b||`` where each in-mask edge contributes
    one equation ``z[n1] - z[n0] = gradient``, via the normal equations.

    Returns the depth map (NaN outside the mask). If ``return_residual``, also
    returns ``||A z - b|| / ||b||`` -- the non-integrable fraction of the field.
    """
    H, W = mask.shape
    p, q = _slopes(normals, scale, max_slope, nz_floor)
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.where(mask)
    idx[ys, xs] = np.arange(ys.size)
    N = ys.size

    rows, cols, vals, b = [], [], [], []
    eq = 0
    for i, j in zip(ys.tolist(), xs.tolist()):
        if j + 1 < W and mask[i, j + 1]:
            rows += [eq, eq]; cols += [idx[i, j + 1], idx[i, j]]; vals += [1.0, -1.0]
            b.append(p[i, j]); eq += 1
        if i + 1 < H and mask[i + 1, j]:
            rows += [eq, eq]; cols += [idx[i + 1, j], idx[i, j]]; vals += [1.0, -1.0]
            b.append(q[i, j]); eq += 1
    A = coo_matrix((vals, (rows, cols)), shape=(eq, N)).tocsr()
    b = np.asarray(b)
    # AtA is the masked graph-Laplacian (singular: +const nullspace) -> tiny ridge.
    z = spsolve((A.T @ A + 1e-9 * eye(N, format="csc")).tocsc(), A.T @ b)

    depth = np.full((H, W), np.nan)
    depth[ys, xs] = z
    if return_residual:
        res = float(np.linalg.norm(A @ z - b) / max(np.linalg.norm(b), 1e-12))
        return depth, res
    return depth


def _panel(ax, img, title, mask=None, cmap=None):
    v = img if mask is None else np.where(mask, img, np.nan)
    im = ax.imshow(v, cmap=cmap)
    ax.set_title(title, fontsize=10); ax.axis("off")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)


def compare(render: OrthoRender, name: str, out_path: str) -> dict:
    """Run DCT + masked-Poisson on one render, print a metrics table, save a figure."""
    mask, true, scale = render.mask, render.depth, render.intrinsics.scale
    rng = float(true[mask].max() - true[mask].min())

    dct = integrate_dct(render.normals, mask, scale)
    msk, residual = integrate_masked_poisson(render.normals, mask, scale, return_residual=True)
    dct, _ = align_depth(dct, true, mask)
    msk, _ = align_depth(msk, true, mask)

    md, mm = metrics(dct, true, mask), metrics(msk, true, mask)
    def er(z): return float(np.nanmax(z[mask]) - np.nanmin(z[mask]))
    print(f"\n[{name}]  true depth range = {rng:.3f}   "
          f"non-integrable gradient fraction = {residual*100:.0f}%")
    print(f"  {'method':<16}{'corr':>7}{'relRMSE':>9}{'est-range':>11}")
    print(f"  {'DCT (full-rect)':<16}{md['corr']:>7.3f}{md['rel_rmse']*100:>8.1f}%{er(dct):>11.3f}")
    print(f"  {'masked Poisson':<16}{mm['corr']:>7.3f}{mm['rel_rmse']*100:>8.1f}%{er(msk):>11.3f}")

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    _panel(ax[0, 0], true, "True depth", mask)
    _panel(ax[0, 1], dct, f"DCT  (corr {md['corr']:.2f})", mask)
    _panel(ax[0, 2], msk, f"Masked Poisson  (corr {mm['corr']:.2f})", mask)
    rgb = (np.clip(render.normals * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8); rgb[~mask] = 0
    ax[1, 0].imshow(rgb); ax[1, 0].set_title("Normals", fontsize=10); ax[1, 0].axis("off")
    _panel(ax[1, 1], np.abs(dct - true), "DCT |error|", mask, cmap="magma")
    _panel(ax[1, 2], np.abs(msk - true), "Masked |error|", mask, cmap="magma")
    fig.suptitle(f"{name}: grid-based normal-integration baselines "
                 f"(non-integrable fraction {residual*100:.0f}%)")
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)
    print(f"  figure -> {out_path}")
    return {"dct": md, "masked": mm, "residual": residual, "range": rng}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--view", default=None)
    ap.add_argument("--skip-quintant", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if not args.skip_quintant and osp.exists(QUINTANT_OBJ):
        name, R = (args.view, VIEWS[args.view]) if args.view in VIEWS else pick_view(QUINTANT_OBJ)
        t = time.time()
        render = rasterize_orthographic(QUINTANT_OBJ, args.res, args.res, extrinsic=(R, np.zeros(3)))
        print(f"rasterized quintant view {name} in {time.time()-t:.1f}s "
              f"({int(render.mask.sum())} px)")
        compare(render, f"quintant-{name}", osp.join(OUT_DIR, f"baselines_quintant_{name}_{args.res}.png"))


if __name__ == "__main__":
    main()
