"""
Export the camera-facing ground-truth surface as a PLY mesh.

Uses the same orthographic rasterization as the solvers (``rasterize_stl``),
then writes depth on the masked silhouette via ``MeshFromSolution`` so the
PLY lands next to reconstructed meshes under ``solutions/<object>/``.

Run:  uv run python solvers/ground_truth.py --object camshaftBox.obj --res 512
"""
from __future__ import annotations

import argparse
import os.path as osp

import numpy as np

from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def save_ground_truth_mesh(
    object_path: str,
    *,
    res: int = 512,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
    angle_z: float = 0.0,
    name: str = "ground_truth.ply",
    scale_for_display: bool = True,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize the camera-facing part of an OBJ/STL and export a PLY.

    Parameters
    ----------
    object_path:
        Path to a triangle mesh (``.obj``, ``.stl``, …). Relative paths are
        resolved against the repo root.
    res:
        Orthographic raster resolution (``res × res``).
    angle_x, angle_y, angle_z:
        Extra rotations in degrees (same convention as the solvers).
    name:
        Output PLY filename under ``solutions/<object_stem>/``.
    scale_for_display:
        Match solver meshes (default True): gauge-fix + Z rescale for
        visible relief in pixel-XY units.

    Returns
    -------
    out_path, depth, mask, normals
        Relative PLY path, rasterized depth, foreground mask, and normals.
    """
    path = object_path if osp.isabs(object_path) else osp.join(_ROOT, object_path)
    if not osp.isfile(path):
        raise FileNotFoundError(f"mesh not found: {path}")

    object_type = osp.splitext(osp.basename(path))[0]
    normals, depth, mask, _world_x, _world_y = rasterize_stl(
        path,
        img_h=res,
        img_w=res,
        angle_x=angle_x,
        angle_y=angle_y,
        angle_z=angle_z,
    )

    # Background is 0 in the raster; treat only masked hits as valid depth.
    depth_out = np.where(mask, depth, np.nan)
    MeshFromSolution(object_type).save_mesh(
        depth=depth_out,
        mask=mask,
        name=name,
        scale_for_display=scale_for_display,
        remove_statistical_outliers=False,
    )
    out_path = osp.join("solutions", object_type, name)
    return out_path, depth_out, mask, normals


def main(
    object_name: str = "camshaftBox.obj",
    res: int = 512,
    angle_x: float = 0.0,
    angle_y: float = 45.0,
    angle_z: float = 0.0,
    name: str = "ground_truth.ply",
) -> None:
    out_path, depth, mask, _normals = save_ground_truth_mesh(
        object_name,
        res=res,
        angle_x=angle_x,
        angle_y=angle_y,
        angle_z=angle_z,
        name=name,
    )
    rng = float(depth[mask].max() - depth[mask].min())
    print(
        f"{osp.splitext(osp.basename(object_name))[0]} {res}px, "
        f"{int(mask.sum())} px, depth range {rng:.3f}"
    )
    print(f"  mesh -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", default="fence.obj")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--angle-x", type=float, default=90.0)
    ap.add_argument("--angle-y", type=float, default=0.0)
    ap.add_argument("--angle-z", type=float, default=0.0)
    ap.add_argument("--name", default="ground_truth.ply")
    cli = ap.parse_args()
    main(
        object_name=cli.object,
        res=cli.res,
        angle_x=cli.angle_x,
        angle_y=cli.angle_y,
        angle_z=cli.angle_z,
        name=cli.name,
    )
