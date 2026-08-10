"""
Orthographic rasterization of a triangle mesh into (depth, normals, mask).

Two modes:
  * Calibrated   — caller supplies extrinsic (R, t) and OrthoIntrinsics.
                   Use this to align a world-frame mesh to a known camera.
  * Fit-to-image — both are None; mesh is centered and scaled so its
                   robust XY percentiles fill (H, W) with the given padding.
                   Useful for one-off STL/PLY previews; ignores outlier verts
                   that would inflate a raw AABB fit.

Conventions:
  * Camera looks along -Z. Pixel rows go top-to-bottom (V flips vs world Y).
  * `depth[i, j]` is the z-coordinate of the hit in the camera frame.
    Larger z = closer to the camera. Background = NaN.
  * `normals[i, j]` is the hit triangle's face normal as stored on the mesh.
    No re-orientation is applied — pass a mesh with consistent outward
    winding (use `mesh.fix_normals()` upstream if unsure).
    Background = (0, 0, 1).
  * `mask[i, j]` is True iff a ray hit the mesh.
"""


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray
from PIL import Image


@dataclass
class OrthoIntrinsics:
    """Orthographic camera intrinsics in pixel units.

    Pixel (u, v) maps to camera (x, y) via
        x = (u - cx) / scale
        y = -(v - cy) / scale
    """

    cx: float
    cy: float
    scale: float


@dataclass
class OrthoRender:
    depth: NDArray[np.float64]      # (H, W),    NaN background
    normals: NDArray[np.float64]    # (H, W, 3), (0, 0, 1) background
    mask: NDArray[np.bool_]         # (H, W)
    intrinsics: OrthoIntrinsics


def _load_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{mesh_path} did not load as a non-empty triangle mesh")
    return mesh


def _apply_extrinsic(
    mesh: trimesh.Trimesh,
    R: NDArray,
    t: NDArray,
) -> trimesh.Trimesh:
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if R.shape != (3, 3) or t.shape != (3,):
        raise ValueError(f"R must be (3,3) and t (3,); got {R.shape}, {t.shape}")
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    out = mesh.copy()
    out.apply_transform(T)
    return out


def _robust_xy_bounds(
    mesh: trimesh.Trimesh,
    *,
    low: float = 1.0,
    high: float = 99.0,
    expand: float = 0.02,
) -> tuple[float, float, float, float]:
    """Percentile XY box so outlier verts do not shrink the orthographic fit."""
    xy = np.asarray(mesh.vertices, dtype=np.float64)[:, :2]
    lo = np.percentile(xy, low, axis=0)
    hi = np.percentile(xy, high, axis=0)
    span = hi - lo
    if not np.all(np.isfinite(span)) or not np.all(span > 1e-12):
        (xmin, ymin, _), (xmax, ymax, _) = mesh.bounds
        return float(xmin), float(ymin), float(xmax), float(ymax)
    pad = expand * span
    lo = lo - pad
    hi = hi + pad
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _fit_intrinsics(
    mesh: trimesh.Trimesh,
    height: int,
    width: int,
    padding: float,
    *,
    fit_percentile: tuple[float, float] = (1.0, 99.0),
) -> OrthoIntrinsics:
    low_p, high_p = fit_percentile
    if low_p <= 0.0 and high_p >= 100.0:
        (xmin, ymin, _), (xmax, ymax, _) = mesh.bounds
    else:
        xmin, ymin, xmax, ymax = _robust_xy_bounds(mesh, low=low_p, high=high_p)
    rng_x, rng_y = xmax - xmin, ymax - ymin
    if rng_x <= 0 or rng_y <= 0:
        raise ValueError(f"degenerate mesh xy-bounds: x={rng_x}, y={rng_y}")
    scale = padding * min(width / rng_x, height / rng_y)
    center_x = 0.5 * (xmin + xmax)
    center_y = 0.5 * (ymin + ymax)
    cx = 0.5 * width - scale * center_x
    cy = 0.5 * height + scale * center_y
    return OrthoIntrinsics(cx=cx, cy=cy, scale=scale)


def _ray_grid(
    height: int, width: int, intr: OrthoIntrinsics, z_origin: float
) -> tuple[NDArray, NDArray]:
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    world_x = (u - intr.cx) / intr.scale
    world_y = -(v - intr.cy) / intr.scale
    origins = np.column_stack(
        [world_x.ravel(), world_y.ravel(), np.full(height * width, z_origin)]
    )
    directions = np.broadcast_to([0.0, 0.0, -1.0], origins.shape)
    return origins, np.ascontiguousarray(directions)


def _intersector(mesh: trimesh.Trimesh):
    if trimesh.ray.has_embree:
        return trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    return mesh.ray


def rasterize_orthographic(
    mesh_path: str | Path,
    height: int,
    width: int,
    extrinsic: tuple[NDArray, NDArray] | None = None,
    intrinsics: OrthoIntrinsics | None = None,
    padding: float = 0.95,
    fit_percentile: tuple[float, float] = (1.0, 99.0),
) -> OrthoRender:
    """Cast a regular pixel grid of -Z rays through a mesh.

    Args:
        mesh_path: PLY/STL/OBJ file.
        height, width: output image size in pixels.
        extrinsic: optional (R, t). Vertices are mapped via v_cam = R @ v + t
            before rasterization. Pass when the mesh is in a world frame and
            you have the camera's pose.
        intrinsics: orthographic intrinsics in the camera frame. If None,
            they are fit from the mesh's xy-bounds (`padding`).
        padding: fraction of the image to fill in fit mode. Ignored when
            `intrinsics` is given.
        fit_percentile: ``(low, high)`` percentiles for fit-mode XY bounds.
            Mitigates outlier-inflated AABBs; pass ``(0, 100)`` for full AABB.

    Returns:
        OrthoRender(depth, normals, mask, intrinsics_used).
    """
    mesh = _load_mesh(mesh_path)
    if extrinsic is not None:
        mesh = _apply_extrinsic(mesh, *extrinsic)

    intr = intrinsics or _fit_intrinsics(
        mesh, height, width, padding, fit_percentile=fit_percentile,
    )
    z_origin = float(mesh.bounds[1, 2]) + 1.0
    origins, directions = _ray_grid(height, width, intr, z_origin)

    locations, ray_idx, face_idx = _intersector(mesh).intersects_location(
        origins, directions, multiple_hits=False
    )

    depth = np.full((height, width), np.nan, dtype=np.float64)
    normals = np.zeros((height, width, 3), dtype=np.float64)
    normals[..., 2] = 1.0
    mask = np.zeros((height, width), dtype=bool)

    if len(ray_idx) > 0:
        rows, cols = np.divmod(ray_idx, width)
        depth[rows, cols] = locations[:, 2]
        normals[rows, cols] = mesh.face_normals[face_idx]
        mask[rows, cols] = True

    return OrthoRender(depth=depth, normals=normals, mask=mask, intrinsics=intr)


if __name__ == "__main__":
    # Smoke test against a unit sphere: depth and normals have closed form,
    # so we can check the rasterizer without any external data.
    import tempfile

    sphere = trimesh.primitives.Sphere(radius=1.0, subdivisions=4)
    with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as f:
        sphere.export(f.name)
        out = rasterize_orthographic(f.name, height=256, width=256)

    H, W = out.depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - out.intrinsics.cx) / out.intrinsics.scale
    y = -(v - out.intrinsics.cy) / out.intrinsics.scale
    r2 = x * x + y * y
    # Restrict to pixels well inside the silhouette: an icosphere is faceted,
    # so silhouette-grazing rays produce per-facet artifacts that aren't
    # rasterizer bugs.
    valid = (r2 < 0.9 * 0.9) & out.mask

    z_true = np.sqrt(np.clip(1.0 - r2, 0.0, None))
    n_true = np.stack([x, y, z_true], axis=-1)

    depth_err = np.abs(out.depth[valid] - z_true[valid]).max()
    cos = (out.normals[valid] * n_true[valid]).sum(-1)
    angle_err_deg = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max()

    print(f"hits      : {out.mask.sum()} / {H * W}")
    print(f"validated : {valid.sum()} pixels (r < 0.9)")
    print(f"max |depth error|     : {depth_err:.4f}")
    print(f"max normal angle err  : {angle_err_deg:.2f} deg")