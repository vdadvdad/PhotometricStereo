"""
Auxiliary-edge discontinuity-preserving normal integration (Kim et al. CVPR'24).

Mirrors ``solvers/bini.py``: rasterize a mesh, run AUX Algorithm 1, compare
against smooth baselines (DCT / masked-CG), write a mesh + comparison figure.

Paper: https://arxiv.org/abs/2404.03138
Run:  uv run python solvers/solver_aux.py --res 128 --max-iter 80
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

from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl
from photometric_stereo.examples_and_comparisons.gt_depth_checker import align_depth, metrics
from photometric_stereo.normals_to_depth.aux_edges import integrate_aux
from photometric_stereo.normals_to_depth.dct_poisson import integrate_dct
from photometric_stereo.normals_to_depth.dni_poisson import integrate_masked_poisson
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
OUT_DIR = osp.join(_ROOT, "solutions", "compare_aux")

VIEWS: dict[str, np.ndarray | None] = {"fit": None}


class SolverAux:
    """Orthographic AUX normal integrator over a rasterized mesh or normal map."""

    def __init__(self):
        self.object_type: str | None = None
        self.normals: np.ndarray | None = None
        self.ground_truth: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self._raster_depth: np.ndarray | None = None
        self._world_x: np.ndarray | None = None
        self._world_y: np.ndarray | None = None
        self.depth: np.ndarray | None = None
        self.score: np.ndarray | None = None
        self._mesh_path: str | None = None
        self._mesh_angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._raster_res: int | None = None

    @classmethod
    def from_obj(
        cls,
        file_path: str,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        raster_res: int = 512,
    ) -> "SolverAux":
        solver = cls()
        solver._apply_mesh_raster(
            file_path,
            raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
        )
        return solver

    def _apply_mesh_raster(
        self,
        file_path: str,
        raster_res: int,
        *,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        extrinsic: np.ndarray | None = None,
    ) -> np.ndarray:
        if extrinsic is not None:
            normals, depth, mask, world_x, world_y = rasterize_stl(
                file_path,
                img_h=raster_res,
                img_w=raster_res,
                extrinsic=(extrinsic, np.zeros(3)),
                angle_x=angle_x,
                angle_y=angle_y,
                angle_z=angle_z,
            )
        else:
            normals, depth, mask, world_x, world_y = rasterize_stl(
                file_path,
                img_h=raster_res,
                img_w=raster_res,
                angle_x=angle_x,
                angle_y=angle_y,
                angle_z=angle_z,
            )
        self.object_type = osp.splitext(osp.basename(file_path))[0]
        self.normals = normals
        self.ground_truth = normals
        self.mask = mask
        self._raster_depth = depth
        self._world_x = world_x
        self._world_y = world_y
        self._mesh_path = file_path
        self._mesh_angles = (angle_x, angle_y, angle_z)
        self._raster_res = raster_res
        return normals

    def integrate(
        self,
        *,
        lambda_soft: float = 0.2,
        lambda_hard: float = 1.2,
        max_iter: int = 200,
        filter_k: float = 1000.0,
        tau: float = 1e-2,
        cg_maxiter: int = 500,
    ) -> np.ndarray:
        """Run Algorithm 1; stores depth + discontinuity score on ``self``."""
        if self.normals is None or self.mask is None:
            raise ValueError("Call from_obj() (or set normals/mask) before integrate()")
        depth, score, _gu, _gv = integrate_aux(
            self.normals,
            self.mask,
            lambda_soft=lambda_soft,
            lambda_hard=lambda_hard,
            max_iter=max_iter,
            filter_k=filter_k,
            tau=tau,
            cg_maxiter=cg_maxiter,
            return_aux=True,
        )
        self.depth = depth
        self.score = score
        return depth

    def save_mesh(self, name: str | None = None) -> str:
        if self.depth is None or self.mask is None or self.object_type is None:
            raise ValueError("Call integrate() first")
        if name is None:
            name = "aux.ply"
        MeshFromSolution(self.object_type).save_mesh(
            depth=self.depth,
            mask=self.mask,
            name=name,
            remove_statistical_outliers=False,
        )
        return osp.join("solutions", self.object_type, name)

    def save_disc_map(self, image_file: str | None = None) -> str | None:
        if self.score is None or self.mask is None or self.object_type is None:
            return None
        if image_file is None:
            out_dir = osp.join(_ROOT, "solutions", self.object_type)
            os.makedirs(out_dir, exist_ok=True)
            image_file = osp.join(out_dir, "aux_disc_map.png")
        out_dir = osp.dirname(image_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        score_vis = np.where(self.mask, self.score, np.nan)
        h, w = self.score.shape
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(w / 100.0, h / 100.0), dpi=100)
            im = ax.imshow(score_vis, cmap="turbo", vmin=0.0, vmax=1.0)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.savefig(image_file, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
        return image_file


def pick_view(obj_path: str) -> tuple[str, np.ndarray | None]:
    del obj_path
    return "fit", None


def main(
    object_name: str = "quindrant.obj",
    res: int = 256,
    angle_x: float = 90.0,
    angle_y: float = 0.0,
    angle_z: float = 0.0,
    view: str | None = None,
    max_iter: int = 200,
    lambda_soft: float = 0.2,
    lambda_hard: float = 1.2,
):
    obj_path = osp.join(_ROOT, object_name)
    object_type = osp.splitext(osp.basename(obj_path))[0]
    os.makedirs(OUT_DIR, exist_ok=True)

    name, extrinsic = (
        (view, VIEWS[view])
        if view in VIEWS
        else pick_view(obj_path)
    )
    solver = SolverAux()
    if extrinsic is not None:
        solver._apply_mesh_raster(
            obj_path, res, extrinsic=extrinsic,
            angle_x=angle_x, angle_y=angle_y, angle_z=angle_z,
        )
    else:
        solver._apply_mesh_raster(
            obj_path, res,
            angle_x=angle_x, angle_y=angle_y, angle_z=angle_z,
        )

    normals = solver.normals
    true = solver._raster_depth
    mask = solver.mask
    assert normals is not None and true is not None and mask is not None

    rng = float(true[mask].max() - true[mask].min())
    print(f"{object_type} view {name} {res}px, {int(mask.sum())} px, depth range {rng:.3f}")

    results: dict[str, tuple[np.ndarray, dict]] = {}

    dct, _ = align_depth(integrate_dct(normals, mask), true, mask)
    results["DCT (smooth)"] = (dct, metrics(dct, true, mask))

    msk, _ = align_depth(integrate_masked_poisson(normals, mask), true, mask)
    results["masked-CG (smooth)"] = (msk, metrics(msk, true, mask))

    t0 = time.time()
    depth = solver.integrate(
        lambda_soft=lambda_soft,
        lambda_hard=lambda_hard,
        max_iter=max_iter,
    )
    elapsed = time.time() - t0
    ply_name = f"aux_iter{max_iter}.ply"
    mesh_path = solver.save_mesh(name=ply_name)
    solver.save_disc_map()
    print(f"  mesh -> {mesh_path}")
    print(f"  AUX disc map -> solutions/{object_type}/aux_disc_map.png")

    dm, _ = align_depth(depth, true, mask)
    tag = f"AUX (iter={max_iter})"
    results[tag] = (dm, metrics(dm, true, mask))
    print(f"  {tag:<28} {elapsed:5.1f}s")

    print(f"\n  {'method':<28}{'corr':>7}{'relRMSE':>9}{'affine-relRMSE':>16}")
    for tag, (_, m) in results.items():
        print(
            f"  {tag:<28}{m['corr']:>7.3f}"
            f"{m['rel_rmse']*100:>8.1f}%{m['rel_rmse_affine']*100:>15.1f}%"
        )

    cols = len(results) + 1
    fig, ax = plt.subplots(1, cols, figsize=(3.6 * cols, 4))
    im = ax[0].imshow(np.where(mask, true, np.nan))
    ax[0].set_title("True depth")
    ax[0].axis("off")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    for a, (tag, (dm, m)) in zip(ax[1:], results.items()):
        im = a.imshow(np.where(mask, dm, np.nan))
        a.axis("off")
        a.set_title(f"{tag}\ncorr {m['corr']:.2f}", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(
        f"{object_type} {name} {res}px: smooth integration vs AUX (Kim et al. CVPR'24)"
    )
    fig.tight_layout()
    out = osp.join(OUT_DIR, f"compare_aux_{object_type}_{res}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"\n  figure -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", default="crown.obj")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--view", default=None)
    ap.add_argument("--max-iter", type=int, default=200,
                    help="Algorithm-1 λ-steps (paper: up to 5000; ~200–1300 typical)")
    ap.add_argument("--lambda-soft", type=float, default=0.2)
    ap.add_argument("--lambda-hard", type=float, default=1.2)
    ap.add_argument("--angle-x", type=float, default=0.0)
    ap.add_argument("--angle-y", type=float, default=0.0)
    ap.add_argument("--angle-z", type=float, default=0.0)

    """
    angle_list = {
        "quindrant.obj": (90.0, 0.0, 0.0),
        "fence.obj": (90.0, 0.0, 0.0),
        "jewel.obj": (90.0, 0.0, 0.0),
        "camshaftBox.obj": (0.0, 45.0, 0.0),
        "crown.obj": (0.0, 0.0, 0.0),
    }
    """
    cli = ap.parse_args()
    main(
        object_name=cli.object,
        res=cli.res,
        view=cli.view,
        max_iter=cli.max_iter,
        lambda_soft=cli.lambda_soft,
        lambda_hard=cli.lambda_hard,
        angle_x=cli.angle_x,
        angle_y=cli.angle_y,
        angle_z=cli.angle_z,
    )
