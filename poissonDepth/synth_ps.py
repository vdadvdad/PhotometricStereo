"""Synthetic photometric stereo from a mesh (the project's original pipeline).

The August-deck experiments did NOT integrate clean rasterized normals: they
rendered the OBJ under directional lights and estimated per-pixel normals by
least squares, then integrated THOSE. Cast shadows (ray-occlusion), attached
shadows (the max(0, n.l) clip), and silhouette-adjacent pixels all violate the
linear Lambertian model, so the estimated normal map is corrupted exactly where
thin geometry lives. This module reproduces that data-generating process so
integrators can be compared on realistic inputs.

Usage:
    render = rasterize_orthographic(mesh_cam_path, H, W)      # mesh in cam frame
    imgs, L = render_ps_images(mesh_cam, render, light_dirs)
    n_est, albedo = estimate_normals(imgs, L, render.mask)
"""
from __future__ import annotations

import numpy as np
import trimesh


def default_lights(n_az: int = 12, elev_deg: float = 45.0, add_frontal: bool = True):
    """Ring of directional lights at fixed elevation (camera-side), cam frame."""
    e = np.radians(elev_deg)
    az = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
    L = np.stack([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az),
                  np.full(n_az, np.sin(e))], axis=1)
    if add_frontal:
        L = np.vstack([L, [0.0, 0.0, 1.0]])
    return L


def render_ps_images(mesh_cam: trimesh.Trimesh, render, light_dirs: np.ndarray,
                     shadow_eps: float = 1e-3):
    """Lambertian images I = max(0, n.l) * visibility, with cast shadows via
    ray occlusion (embree). `render` is an OrthoRender of the SAME cam-frame
    mesh; hit positions are reconstructed from its depth map and intrinsics.
    Returns (imgs (L,H,W), light_dirs)."""
    mask, depth, nrm = render.mask, render.depth, render.normals
    intr = render.intrinsics
    H, W = mask.shape
    ii, jj = np.nonzero(mask)
    x = (jj - intr.cx) / intr.scale
    y = -(ii - intr.cy) / intr.scale
    z = depth[ii, jj]
    pts = np.stack([x, y, z], axis=1)
    n = nrm[ii, jj]
    diag = float(np.linalg.norm(mesh_cam.extents))
    imgs = np.zeros((len(light_dirs), H, W))
    for k, l in enumerate(light_dirs):
        shade = np.maximum(n @ l, 0.0)
        lit = shade > 0
        vis = np.zeros(len(pts), dtype=bool)
        if lit.any():
            orig = pts[lit] + l * (shadow_eps * diag)
            occ = mesh_cam.ray.intersects_any(orig, np.tile(l, (int(lit.sum()), 1)))
            vis[lit] = ~occ
        img = np.zeros(H * W)
        img[ii * W + jj] = shade * vis
        imgs[k] = img.reshape(H, W)
    return imgs, np.asarray(light_dirs, float)


def estimate_normals(imgs: np.ndarray, light_dirs: np.ndarray, mask: np.ndarray):
    """Classic least-squares photometric stereo: per pixel solve L g = I,
    albedo = |g|, n = g/|g|. No shadow handling -- deliberately, to match the
    original pipeline. Background gets (0,0,1)."""
    Lm = np.asarray(light_dirs, float)
    pinv = np.linalg.pinv(Lm)                       # (3, L)
    I = imgs.reshape(len(Lm), -1)                   # (L, HW)
    g = (pinv @ I).T                                # (HW, 3)
    alb = np.linalg.norm(g, axis=1)
    n = np.divide(g, np.maximum(alb, 1e-12)[:, None])
    H, W = mask.shape
    n = n.reshape(H, W, 3)
    alb = alb.reshape(H, W)
    n[~mask] = (0.0, 0.0, 1.0)
    # keep normals front-facing (the estimator can flip under heavy shadowing)
    flip = n[..., 2] < 0
    n[flip] = -n[flip]
    return n, alb


def angular_error_deg(n_est: np.ndarray, n_gt: np.ndarray, mask: np.ndarray):
    d = np.clip(np.abs((n_est * n_gt).sum(axis=2)), -1.0, 1.0)
    ae = np.degrees(np.arccos(d))
    return float(np.mean(ae[mask])), float(np.median(ae[mask]))
