# solver for photometric stereo.
from photometric_stereo.photometric_tools.load_file import LoadFile
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution
from photometric_stereo.normals_to_depth.dct_poisson import estimate_height_map
import matplotlib.pyplot as plt
import json
import numpy as np
from solver_abstract import SolverAbstract
import os
from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl


class SolverPInv(SolverAbstract):
    def __init__(self, object_type: str, n: int):
        loader = LoadFile()
        self.data = loader.load_file(object_type, n)
        self.light_directions = loader.load_light_directions(object_type)
        self.light_intensities = loader.load_light_intensities(object_type)
        self.ground_truth = LoadFile().load_ground_truth_normals(object_type)
        self.mask = LoadFile().load_mask(object_type)
        self.object_type = object_type
        self.solution = None
        self.albedo = None

    @classmethod
    def from_obj(
        cls,
        file_path: str,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        raster_res: int = 512,
    ) -> "SolverPInv":
        object_type = os.path.splitext(os.path.basename(file_path))[0]
        solver = cls.__new__(cls)
        solver.object_type = object_type
        solver.data = None
        solver.light_directions = None
        solver.light_intensities = None
        solver.ground_truth = None
        solver.solution = None
        solver.albedo = None
        solver._apply_mesh_raster(
            file_path,
            raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            object_type=object_type,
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
        object_type: str | None = None,
    ) -> np.ndarray:
        """Rasterize a mesh at ``raster_res`` and refresh normals + mask."""
        normals, depth, mask, world_x, world_y = rasterize_stl(
            file_path,
            img_h=raster_res,
            img_w=raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
        )
        if object_type is None:
            object_type = os.path.splitext(os.path.basename(file_path))[0]

        self.object_type = object_type
        self.normals = normals
        self.solution = normals
        self.ground_truth = normals
        self.mask = mask
        self._raster_depth = depth
        self._world_x = world_x
        self._world_y = world_y
        self._mesh_path = file_path
        self._mesh_angles = (angle_x, angle_y, angle_z)
        self._raster_res = raster_res
        return normals

    def set_raster_res(self, raster_res: int) -> None:
        """Re-rasterize a custom mesh when the target resolution changes."""
        self._raster_res = raster_res
        self._ensure_raster_matches_grid()

    def _ensure_raster_matches_grid(self) -> None:
        mesh_path = getattr(self, "_mesh_path", None)
        if mesh_path is None:
            return
        target = getattr(self, "_raster_res", None)
        if target is None:
            return
        h, w = self.mask.shape
        if h == target and w == target:
            return
        angle_x, angle_y, angle_z = self._mesh_angles
        self._apply_mesh_raster(
            mesh_path,
            target,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            object_type=self.object_type,
        )

    def get_surface_normals(self) -> np.ndarray:
        """Computes surface normals using Pseudo-Inverse Method.

        Args:
            None

        Returns:
            np.ndarray: array of surface normals.
        """
        imgs = np.stack(self.data, axis=0).astype(np.float64)
        directions = self.light_directions
        intensities = self.light_intensities
        if imgs.ndim == 3:
            N, H, W = imgs.shape
            I = imgs.reshape(N, H * W)
            L = intensities * directions
        else:
            N, H, W, _ = imgs.shape
            I = imgs.transpose(0, 3, 1, 2).reshape(N * 3, H * W)
            L = np.empty((N * 3, 3), dtype=np.float64)
            for k in range(N):
                for c in range(3):
                    L[3 * k + c] = intensities[k, c] * directions[k]
        G = np.linalg.pinv(L) @ I
        albedo = np.linalg.norm(G, axis=0)
        albedo_safe = np.where(albedo < 1e-8, 1.0, albedo)
        normals = (G / albedo_safe).T.reshape(H, W, 3)
        self.solution = normals
        self.albedo = albedo.reshape(H, W)
        return normals
    
    def load_custom_mesh(
        self,
        file_path: str,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        raster_res: int = 512,
    ) -> np.ndarray:
        """Rasterize a mesh for DCT integration (normals + mask only)."""
        return self._apply_mesh_raster(
            file_path,
            raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
        )

if __name__ == "__main__":
    config = json.loads(open("config.json").read())
    # solver = Solver(config["object_type"], config["number_of_images"])
    # ans = solver.get_surface_normals()
    # error = solver.compute_error()
    #print(f"Surface normals: {ans.shape}")
    #print(f"Average angular error: {error[solver.mask].mean():.2f}°")
    grid_res = 512
    solver = SolverPInv.from_obj(
        "quindrant.obj",
        angle_x=90.0,
        angle_y=0.0,
        angle_z=0.0,
        raster_res=grid_res,
    )
    depth = estimate_height_map(solver.solution, solver.mask, raw_values=True)
    MeshFromSolution(solver.object_type).save_mesh(
        depth=depth, mask=solver.mask, name=f"{solver.object_type}_pinv.ply"
    )
    from photometric_stereo.examples_and_comparisons.gt_depth_checker import check_solver
    check_solver(solver, depth)

    #solver.show_normal_map()
    """
    for object_type in config["object_list"]:
        os.makedirs(f"results/{object_type}", exist_ok=True)
        errors = []
        for n in range(3, 96):
            _solver = SolverPInv(object_type, n)
            _ans = _solver.get_surface_normals()
            _error = _solver.compute_error()
            _error = np.where(_error > 90, 180 - _error, _error)
            errors.append(_error[_solver.mask].mean())
            _solver.save_albedo_map(f"results/{object_type}/albedo_pinv_{n:03d}.png")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(range(3, 96), errors)
        ax.set_xlabel("Number of images")
        ax.set_ylabel("Average angular error")
        ax.set_title(f"Average angular error vs. number of images for {object_type}")
        fig.savefig(f"results/{object_type}/average_angular_error_vs_number_of_images_pinv.png")
    """