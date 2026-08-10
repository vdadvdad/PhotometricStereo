"""
Load an STL mesh and rasterize ground-truth normals and depth via orthographic projection.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from loguru import logger
import trimesh
import matplotlib.pyplot as plt
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution


def robust_xy_bounds(
    vertices: NDArray,
    *,
    low: float = 1.0,
    high: float = 99.0,
    expand: float = 0.02,
) -> tuple[NDArray, NDArray]:
    """Percentile XY bounds so outlier verts do not shrink the raster fit.

    Returns ``(xy_min, xy_max)`` each shaped ``(2,)``. A small ``expand`` fraction
    of the robust span is added so legitimate silhouette verts near the
    percentile tips are not clipped. Falls back to the full AABB if the
    percentile span is degenerate.
    """
    xy = np.asarray(vertices, dtype=np.float64)[:, :2]
    if xy.shape[0] == 0:
        raise ValueError("mesh has no vertices")

    lo = np.percentile(xy, low, axis=0)
    hi = np.percentile(xy, high, axis=0)
    span = hi - lo
    if not np.all(np.isfinite(span)) or not np.all(span > 1e-12):
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        span = hi - lo
    if not np.all(span > 1e-12):
        raise ValueError(f"degenerate mesh xy-bounds: {span}")

    pad = expand * span
    return lo - pad, hi + pad


def rasterize_stl(
    stl_path: str,
    img_h: int = 512,
    img_w: int = 512,
    padding: float = 0.9,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
    angle_z: float = 0.0,
    *,
    fit_percentile: tuple[float, float] = (1.0, 99.0),
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Load an STL file and rasterize it with an orthographic camera.

    The mesh is centered, then rotated so the front face (assumed -Y in
    a Z-up print orientation) points toward +Z (the camera direction).

    Args:
        stl_path: Path to the STL file.
        img_h: Output image height in pixels.
        img_w: Output image width in pixels.
        padding: Fraction of the image to fill (0.9 = 10% border).
        angle_x: Rotation angle around X axis in degrees.
        angle_y: Rotation angle around Y axis in degrees.
        angle_z: Rotation angle around Z axis in degrees.
        fit_percentile: ``(low, high)`` percentiles for the XY fit box.
            Ignores outlier verts that would otherwise inflate the AABB and
            make the object appear too small in-frame. Pass ``(0, 100)`` for
            the legacy full-AABB fit.
    Returns:
        normals:  (H, W, 3) unit surface normals.  Background = [0, 0, 1].
        depth:    (H, W) raw Z-coordinate of each hit.  Background = 0.
        mask:     (H, W) boolean foreground mask.
        world_x:  (H, W) world X coordinate per pixel.
        world_y:  (H, W) world Y coordinate per pixel.
    """
    if trimesh is None:
        raise ImportError("trimesh is required for STL rasterization: uv add trimesh")

    logger.info(f"Loading STL: {stl_path}")
    mesh = trimesh.load(stl_path, force="mesh", process=False)
    logger.info(
        f"Loaded mesh: {len(mesh.vertices):,} vertices, "  # type: ignore
        f"{len(mesh.faces):,} faces"  # type: ignore
    )

    # Center at origin
    mesh.vertices -= mesh.vertices.mean(axis=0)  # type: ignore

    # Rotate so front face (-Y in Z-up print) points toward +Z (camera)
    R_x = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    mesh.apply_transform(R_x)

    # Rotate around X, Y, Z axes given by angle_x, angle_y, angle_z
    R_x = trimesh.transformations.rotation_matrix(np.radians(angle_x), [1, 0, 0])
    mesh.apply_transform(R_x)
    R_y = trimesh.transformations.rotation_matrix(np.radians(angle_y), [0, 1, 0])
    mesh.apply_transform(R_y)
    R_z = trimesh.transformations.rotation_matrix(np.radians(angle_z), [0, 0, 1])
    mesh.apply_transform(R_z)

    # Cat STL needs an additional 90° clockwise rotation around Z
    if "cat" in stl_path.lower():
        R_z = trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
        mesh.apply_transform(R_z)
        logger.info("Applied 90° CW rotation for cat STL")

    # Tiger STL needs an additional 90° rotation around X
    if "tiger" in stl_path.lower():
        R_fix = trimesh.transformations.rotation_matrix(-np.pi / 2, [-1, 0, 0])
        mesh.apply_transform(R_fix)
        logger.info("Applied 90° X-axis rotation for tiger STL")

    # Spot STL needs an additional 180° rotation around y
    if "spot" in stl_path.lower():
        R_fix = trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0])
        mesh.apply_transform(R_fix)
        logger.info("Applied 180° Y-axis rotation for spot STL")

    logger.debug(f"Mesh extents after rotation (X, Y, Z): {mesh.extents}")

    # Fit mesh into image with padding. Use robust XY percentiles so a few
    # outlier verts cannot dominate scale (legacy AABB fit via (0, 100)).
    bounds = mesh.bounds  # Z still uses the full AABB for rays / depth zero.
    low_p, high_p = fit_percentile
    if low_p <= 0.0 and high_p >= 100.0:
        xy_min = bounds[0, :2].copy()
        xy_max = bounds[1, :2].copy()
    else:
        xy_min, xy_max = robust_xy_bounds(
            mesh.vertices, low=low_p, high=high_p,
        )
        aabb_span = bounds[1, :2] - bounds[0, :2]
        robust_span = xy_max - xy_min
        shrink = robust_span / np.maximum(aabb_span, 1e-12)
        if float(np.min(shrink)) < 0.85:
            logger.info(
                f"Robust XY fit: AABB span {aabb_span}, "
                f"p{low_p:g}–p{high_p:g} span {robust_span} "
                f"(scale ×{1.0 / float(np.min(shrink)):.2f} vs AABB)"
            )
    xy_range = xy_max - xy_min
    scale = padding * min(img_w / xy_range[0], img_h / xy_range[1])

    # Pixel grid → world XY
    uu, vv = np.meshgrid(np.arange(img_w), np.arange(img_h))
    cx, cy = (xy_min + xy_max) / 2.0
    world_x = (uu - img_w / 2.0) / scale + cx
    world_y = -(vv - img_h / 2.0) / scale + cy  # flip: row-down → world-up

    # Cast rays along -Z
    n_rays = img_h * img_w
    ray_origins = np.zeros((n_rays, 3))
    ray_origins[:, 0] = world_x.ravel()
    ray_origins[:, 1] = world_y.ravel()
    ray_origins[:, 2] = bounds[1, 2] + 1.0
    ray_directions = np.tile([0.0, 0.0, -1.0], (n_rays, 1))

    logger.info(f"Casting {n_rays:,} rays...")
    intersector = (
        trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
        if trimesh.ray.has_embree
        else mesh.ray
    )
    try:
        hit_faces, hit_ray_idx, hit_locations = intersector.intersects_id(
            ray_origins,
            ray_directions,
            multiple_hits=False,
            return_locations=True,
        )
    except Exception:
        hit_faces, hit_ray_idx, hit_locations = mesh.ray.intersects_id(
            ray_origins,
            ray_directions,
            multiple_hits=False,
            return_locations=True,
        )
    logger.info(f"Hits: {len(hit_ray_idx):,} / {n_rays:,}")

    # Build output images
    gt_depth = np.zeros((img_h, img_w), dtype=np.float64)
    gt_normals = np.zeros((img_h, img_w, 3), dtype=np.float64)
    gt_normals[..., 2] = 1.0  # background = flat facing camera
    mask = np.zeros((img_h, img_w), dtype=bool)

    rows = hit_ray_idx // img_w
    cols = hit_ray_idx % img_w

    gt_depth[rows, cols] = hit_locations[:, 2] - bounds[0, 2]

    face_normals = mesh.face_normals[hit_faces]  # type: ignore
    flip = face_normals[:, 2] < 0
    face_normals[flip] *= -1
    gt_normals[rows, cols] = face_normals
    mask[rows, cols] = True

    logger.info(f"Foreground pixels: {mask.sum():,}")
    return gt_normals, gt_depth, mask, world_x, world_y


if __name__ == "__main__":
    normals, depth, mask, world_x, world_y = rasterize_stl("quindrant.obj")
    MeshFromSolution("quindrant").save_mesh(
        depth=depth, mask=mask, name="quindrant_real.ply"
    )