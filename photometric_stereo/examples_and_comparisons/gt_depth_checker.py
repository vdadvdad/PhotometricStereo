"""
Ground-truth depth checker.

Given a reconstructed depth (a ``.ply``/``.obj`` mesh produced by
``MeshFromSolution``, or a raw ``.npy`` / ``.pfm`` depth grid) and the source
mesh used to generate the ground truth, this tool:

  * rasterizes the ground-truth depth from the mesh (orthographic, same path as
    ``rasterize_stl``),
  * aligns the reconstruction to the GT grid (orientation + sign + affine, since
    a Poisson/WoSt height is only defined up to scale and offset),
  * reports the overall Pearson correlation (and affine-matched RMSE), and
  * saves a blue-white-red (coolwarm) difference map alongside the GT and
    reconstruction for context.

Correlation is invariant to the affine alignment, so it measures pure shape
agreement; the difference map is shown after affine matching so the colors
reflect relative shape error, not an arbitrary scale/offset.

Usage:
    python -m photometric_stereo.examples_and_comparisons.gt_depth_checker \
        --recon solutions/quindrant/wost_zombie_no_smoothing.ply \
        --obj quindrant.obj --angle-x 90 --raster-res 256 \
        --out solutions/quindrant/gt_diff.png
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from numpy.typing import NDArray

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl


# ---------------------------------------------------------------------------
# Reconstruction loaders
# ---------------------------------------------------------------------------
def _load_pfm(path: str) -> NDArray:
    """Minimal PFM reader (grayscale or color, returns 2D float array)."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Not a PFM file: {path}")
        color = header == "PF"
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):
            dims = f.readline().decode("ascii").strip()
        width, height = (int(x) for x in dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        n = width * height * (3 if color else 1)
        data = np.fromfile(f, endian + "f", n)
    data = data.reshape((height, width, 3) if color else (height, width))
    data = np.flipud(data)  # PFM is stored bottom-to-top
    if color:
        data = data[..., 0]
    return data.astype(np.float64)


def _is_mesh(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".ply", ".obj", ".stl", ".off")


def infer_mesh_resolution(path: str) -> int:
    """Infer the square grid resolution a ``save_mesh`` mesh was built on.

    Vertices are ``(col, -row, z)`` on an HxH grid, so the resolution is
    ``max(max_col, max_row) + 1``.
    """
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    max_col = float(verts[:, 0].max())
    max_row = float((-verts[:, 1]).max())
    return int(round(max(max_col, max_row))) + 1


def _mesh_to_depth_grid(path: str, shape: tuple[int, int]) -> NDArray:
    """Rebuild a depth grid from a mesh saved by ``MeshFromSolution.save_mesh``.

    ``save_mesh`` writes one vertex per foreground pixel as
    ``(x, y, z) = (col, -row, depth)``, plus optional non-integer ribbon
    vertices for thin structures. Only near-integer pixel-center vertices are
    scattered back onto the (H, W) grid; uncovered cells are NaN.
    """
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    H, W = shape
    col_f = verts[:, 0]
    row_f = -verts[:, 1]
    # Ignore thin-ribbon helper verts (half-pixel offsets).
    pixel = (np.abs(col_f - np.rint(col_f)) < 1e-6) & (np.abs(row_f - np.rint(row_f)) < 1e-6)
    col = np.rint(col_f[pixel]).astype(int)
    row = np.rint(row_f[pixel]).astype(int)
    z = verts[pixel, 2]
    grid = np.full((H, W), np.nan, dtype=np.float64)
    inside = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    grid[row[inside], col[inside]] = z[inside]
    return grid


def load_reconstruction(path: str, shape: tuple[int, int]) -> NDArray:
    """Load a reconstruction as a 2D depth grid matching ``shape`` (H, W)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".ply", ".obj", ".stl", ".off"):
        return _mesh_to_depth_grid(path, shape)
    if ext == ".npy":
        arr = np.load(path).astype(np.float64)
    elif ext == ".pfm":
        arr = _load_pfm(path)
    else:
        raise ValueError(f"Unsupported reconstruction format: {ext}")
    if arr.ndim != 2:
        arr = np.squeeze(arr)
    if arr.shape != shape:
        raise ValueError(
            f"Reconstruction grid {arr.shape} does not match GT {shape}; "
            "pass --raster-res to match the reconstruction resolution."
        )
    return arr


# ---------------------------------------------------------------------------
# Alignment + metrics
# ---------------------------------------------------------------------------
_ORIENTATIONS = {
    "id": lambda a: a,
    "flipud": lambda a: a[::-1, :],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
    "T": lambda a: a.T,
    "Tflipud": lambda a: a.T[::-1, :],
    "Tfliplr": lambda a: a.T[:, ::-1],
    "Trot180": lambda a: a.T[::-1, ::-1],
}


def _corr(a: NDArray, b: NDArray) -> float:
    if a.size < 2 or a.std() < 1e-30 or b.std() < 1e-30:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def best_orientation(recon: NDArray, gt: NDArray, mask: NDArray, auto: bool):
    """Pick the orientation of ``recon`` that best matches ``gt`` over ``mask``.

    Returns (key, oriented_recon, oriented_mask, corr).
    """
    keys = list(_ORIENTATIONS) if auto else ["id"]
    best = None
    for k in keys:
        ro = _ORIENTATIONS[k](recon)
        mo = _ORIENTATIONS[k](mask)
        if ro.shape != gt.shape:
            continue
        m = mo & np.isfinite(ro) & np.isfinite(gt)
        c = _corr(ro[m], gt[m])
        if best is None or abs(c) > abs(best[3]):
            best = (k, ro, mo, c)
    if best is None:
        raise ValueError("No compatible orientation found (shape mismatch).")
    return best


def affine_match(recon: NDArray, gt: NDArray, m: NDArray) -> NDArray:
    """Map recon onto GT scale via least-squares ``recon ~ a*gt + b`` inversion."""
    if int(np.asarray(m).sum()) < 2:
        return recon.copy()
    a, b = np.polyfit(gt[m], recon[m], 1)
    if abs(a) < 1e-30:
        return recon.copy()
    return (recon - b) / a


def align_depth(
    recon: NDArray,
    true: NDArray,
    mask: NDArray,
    *,
    auto_orient: bool = False,
) -> tuple[NDArray, str]:
    """Affine-align ``recon`` to ``true`` over ``mask``. Returns (aligned, orientation_key)."""
    gt_mask = np.asarray(mask, dtype=bool)
    gt = np.where(gt_mask, np.asarray(true, dtype=np.float64), np.nan)
    recon = np.asarray(recon, dtype=np.float64)
    key, recon_o, _, _ = best_orientation(recon, gt, gt_mask, auto_orient)
    m = gt_mask & np.isfinite(recon_o) & np.isfinite(gt)
    if int(m.sum()) < 2:
        return recon_o, key
    if _corr(recon_o[m], gt[m]) < 0:
        recon_o = -recon_o
    return affine_match(recon_o, gt, m), key


def metrics(recon: NDArray, true: NDArray, mask: NDArray) -> dict:
    """Pearson correlation and relative RMSE before/after affine alignment."""
    gt_mask = np.asarray(mask, dtype=bool)
    gt = np.where(gt_mask, np.asarray(true, dtype=np.float64), np.nan)
    recon = np.asarray(recon, dtype=np.float64)
    m = gt_mask & np.isfinite(recon) & np.isfinite(gt)
    if not m.any():
        return {"corr": 0.0, "rel_rmse": float("nan"), "rel_rmse_affine": float("nan")}
    corr = _corr(recon[m], gt[m])
    gt_span = float(gt[m].max() - gt[m].min())
    denom = max(gt_span, 1e-30)
    rel_rmse = float(np.sqrt(np.mean((recon[m] - gt[m]) ** 2))) / denom
    aligned = affine_match(recon, gt, m)
    rel_rmse_affine = float(np.sqrt(np.mean((aligned[m] - gt[m]) ** 2))) / denom
    return {"corr": corr, "rel_rmse": rel_rmse, "rel_rmse_affine": rel_rmse_affine}


def fill_to_mask(recon: NDArray, gt_mask: NDArray) -> NDArray:
    """Nearest-fill recon NaNs onto ``gt_mask`` for a complete display panel.

    recon and the GT raster are aligned on the same grid, but recon's silhouette
    (the inside/outside test in ``create_grid_values``) sits ~1px off at thin
    structures, so those GT line pixels are NaN in recon even though the line's
    depth exists one pixel away (visible in ``wost_no_smoothing``). Filling each
    GT pixel from the nearest finite recon value restores those lines for the
    visualization. This is for display only; metrics use the strict overlap.
    """
    valid = np.isfinite(recon)
    if not valid.any():
        return recon
    _, idx = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    filled = recon[tuple(idx)]
    out = recon.copy()
    fill = gt_mask & ~valid
    out[fill] = filled[fill]
    return out


# ---------------------------------------------------------------------------
# Core evaluation (arrays in, metrics + figure out)
# ---------------------------------------------------------------------------
def evaluate_depth(
    recon: NDArray,
    gt_depth: NDArray,
    gt_mask: NDArray,
    out_path: str,
    title: str = "",
    auto_orient: bool = True,
    fill_display: bool = True,
    inlier_threshold_frac: float = 0.01,
) -> dict:
    """Align ``recon`` to ``gt_depth`` over ``gt_mask``, report corr/MAE/inliers, save a figure.

    ``recon`` and ``gt_depth`` are (H, W) arrays (NaN or background outside the
    object); ``gt_mask`` is the boolean foreground. The reconstruction is
    aligned by orientation (optional), then a global sign and affine fit before
    the difference map, since the height is only defined up to scale and offset.

    Metrics are computed on the strict overlap where both recon and GT have
    data: Pearson correlation, affine-matched MAE, and the percentage of
    overlap pixels whose absolute error is within ``inlier_threshold_frac`` of
    the GT depth span. ``fill_display`` (default True) nearest-fills the recon
    onto the full GT mask *for the figure only*; it does not affect metrics.
    """
    gt_mask = np.asarray(gt_mask, dtype=bool)
    gt = np.where(gt_mask, np.asarray(gt_depth, dtype=np.float64), np.nan)
    recon = np.asarray(recon, dtype=np.float64)

    key, recon_o, mask_o, _ = best_orientation(recon, gt, gt_mask, auto_orient)
    m = mask_o & np.isfinite(recon_o) & np.isfinite(gt)
    if _corr(recon_o[m], gt[m]) < 0:
        recon_o = -recon_o
    corr = _corr(recon_o[m], gt[m])

    # metrics on the strict overlap, after affine matching
    recon_aligned = affine_match(recon_o, gt, m)
    resid = recon_aligned[m] - gt[m]
    gt_span = float(np.nanmax(gt[m]) - np.nanmin(gt[m])) if m.any() else 0.0
    threshold = inlier_threshold_frac * gt_span
    if m.any():
        abs_err = np.abs(resid)
        mae = float(np.mean(abs_err))
        inlier_pct = float(np.mean(abs_err <= threshold) * 100.0)
    else:
        mae = float("nan")
        inlier_pct = float("nan")

    print(f"overlap pixels : {int(m.sum())} / {int(gt_mask.sum())} GT (metrics use overlap)")
    print(f"orientation    : {key}")
    print(f"CORRELATION    : {corr:+.4f}")
    print(f"MAE            : {mae:.5f}  ({100.0 * mae / max(gt_span, 1e-30):.1f}% of GT span)")
    print(
        f"inliers        : {inlier_pct:.1f}% of overlap within {threshold:.5f} "
        f"({100.0 * inlier_threshold_frac:.1f}% of GT span)"
    )

    # ---- figure: GT (full) | recon (aligned) | diff (blue-white-red) ----
    # display recon over the full mask (nearest-filled) so thin lines show
    rec_full = fill_to_mask(recon_aligned, mask_o) if fill_display else recon_aligned
    diff = np.where(mask_o, rec_full - gt, np.nan)
    gt_disp = np.where(gt_mask, gt, np.nan)
    rec_disp = np.where(mask_o, rec_full, np.nan)
    vlo, vhi = np.nanpercentile(gt_disp, [1, 99]) if gt_mask.any() else (0.0, 1.0)
    dmax = np.nanpercentile(np.abs(diff), 99) if np.isfinite(diff).any() else 1.0
    dmax = dmax if dmax > 0 else 1.0

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    i0 = ax[0].imshow(gt_disp, cmap="turbo", vmin=vlo, vmax=vhi)
    ax[0].set_title("ground-truth depth")
    plt.colorbar(i0, ax=ax[0], fraction=0.046)
    i1 = ax[1].imshow(rec_disp, cmap="turbo", vmin=vlo, vmax=vhi)
    ax[1].set_title("reconstruction (affine-matched)")
    plt.colorbar(i1, ax=ax[1], fraction=0.046)
    i2 = ax[2].imshow(diff, cmap="bwr", vmin=-dmax, vmax=dmax)
    ax[2].set_title(
        f"difference (recon - GT)   corr={corr:+.3f}  "
        f"MAE={mae:.4f}  inliers={inlier_pct:.0f}%"
    )
    plt.colorbar(i2, ax=ax[2], fraction=0.046)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"saved diff map : {out_path}")

    return {
        "correlation": corr,
        "mae": mae,
        "inlier_pct": inlier_pct,
        "inlier_threshold": threshold,
        "orientation": key,
        "out_path": out_path,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def check(
    recon_path: str,
    obj_path: str,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
    angle_z: float = 0.0,
    raster_res: int | None = None,
    out_path: str | None = None,
    auto_orient: bool = True,
    fill_display: bool = True,
) -> dict:
    # For meshes, the grid resolution is encoded in the vertices; use it so the
    # GT is rasterized to match (overridable only matters for raw .npy/.pfm).
    if _is_mesh(recon_path):
        inferred = infer_mesh_resolution(recon_path)
        if raster_res is not None and raster_res != inferred:
            print(f"note: overriding --raster-res {raster_res} with mesh resolution {inferred}")
        raster_res = inferred
    elif raster_res is None:
        raster_res = 256

    _, gt_depth, gt_mask, _, _ = rasterize_stl(
        obj_path, img_h=raster_res, img_w=raster_res,
        angle_x=angle_x, angle_y=angle_y, angle_z=angle_z,
    )

    recon = load_reconstruction(recon_path, (raster_res, raster_res))

    if out_path is None:
        out_path = f"{os.path.splitext(recon_path)[0]}_gt_diff.png"

    print(f"reconstruction : {recon_path}")
    print(f"ground truth   : {obj_path} (angles {angle_x},{angle_y},{angle_z}; res {raster_res})")
    return evaluate_depth(
        recon, gt_depth, gt_mask, out_path,
        title=os.path.basename(recon_path), auto_orient=auto_orient,
        fill_display=fill_display,
    )


def check_solver(solver, solution=None, out_path: str | None = None,
                 auto_orient: bool = False, fill_display: bool = True, object_type: str | None = None) -> dict:
    """Evaluate a solver's reconstruction against its in-memory ground truth.

    Call this right after ``zombie_pipeline()``::

        sol = solver.zombie_pipeline()
        check_solver(solver, sol)

    It uses the solver's rasterized GT depth (``_raster_depth``) and ``mask`` so
    nothing is re-rasterized. ``solution`` is the WoSt sample vector, a 2D depth
    grid (DCT/pinv), or omitted to use ``denoised_grid_values``. Orientation
    search defaults off because the solver grid and GT share the same frame.
    """
    gt_depth = getattr(solver, "_raster_depth", None)
    gt_mask = getattr(solver, "mask", None)
    if gt_depth is None or gt_mask is None:
        raise ValueError(
            "Solver has no rasterized ground truth (_raster_depth/mask); "
            "this only works for the from_obj / rasterized path."
        )

    grid_values = getattr(solver, "grid_values", None)
    sol = np.asarray(solution) if solution is not None else None
    if sol is not None and sol.ndim == 2:
        # Already an image-frame depth grid (e.g. DCT / pinv estimate_height_map).
        recon = sol.astype(np.float64, copy=False)
    elif grid_values is not None:
        # Pipeline output, already post-processed and warped to the image frame.
        recon = np.asarray(grid_values, dtype=np.float64)
    elif sol is not None and hasattr(solver, "create_grid_values"):
        recon = solver.create_grid_values(sol)
        if hasattr(solver, "output_grid_to_image_frame"):
            # create_grid_values grids live in the bbox frame; warp so that
            # recon[r, c] and mask[r, c] refer to the same world point.
            recon = solver.output_grid_to_image_frame(recon)
    elif getattr(solver, "denoised_grid_values", None) is not None:
        recon = np.asarray(solver.denoised_grid_values)
    else:
        raise ValueError("Pass the solution returned by zombie_pipeline().")

    if out_path is None:
        obj = getattr(solver, "object_type", "object")
        out_path = f"solutions/{obj}/gt_diff.png"

    print(f"reconstruction : <live solver: {getattr(solver, 'object_type', '?')}>")
    return evaluate_depth(
        recon, gt_depth, np.asarray(gt_mask, dtype=bool), out_path,
        title=f"{getattr(solver, 'object_type', '')} (live)", auto_orient=auto_orient,
        fill_display=fill_display,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Correlate a reconstructed depth to GT and map the difference.")
    p.add_argument("--recon", required=True, help="Reconstruction file (.ply/.obj/.npy/.pfm).")
    p.add_argument("--obj", required=True, help="Source mesh used to rasterize the ground truth.")
    p.add_argument("--angle-x", type=float, default=0.0)
    p.add_argument("--angle-y", type=float, default=0.0)
    p.add_argument("--angle-z", type=float, default=0.0)
    p.add_argument("--raster-res", type=int, default=None, help="GT raster resolution for .npy/.pfm inputs (auto-detected for meshes).")
    p.add_argument("--out", default=None, help="Output PNG path for the diff map.")
    p.add_argument("--no-auto-orient", action="store_true", help="Disable automatic orientation search (assume identity).")
    p.add_argument("--no-fill", action="store_true", help="Do not nearest-fill thin lines in the display panels.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    check(
        recon_path=args.recon,
        obj_path=args.obj,
        angle_x=args.angle_x,
        angle_y=args.angle_y,
        angle_z=args.angle_z,
        raster_res=args.raster_res,
        out_path=args.out,
        auto_orient=not args.no_auto_orient,
        fill_display=not args.no_fill,
    )
