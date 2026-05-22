# solver for photometric stereo.
from load_file import LoadFile
import matplotlib.pyplot as plt
import json
import numpy as np
import open3d as o3d
from scipy.fft import dctn, idctn
from solver_abstract import SolverAbstract
class Solver(SolverAbstract):
    def __init__(self, object_type: str, n: int):
        loader = LoadFile()
        self.data = loader.load_file(object_type, n)
        self.light_directions = loader.load_light_directions(object_type)
        self.light_intensities = loader.load_light_intensities(object_type)
        self.ground_truth = LoadFile().load_ground_truth_normals(object_type)
        self.mask = LoadFile().load_mask(object_type)
        self.solution = None
        self.albedo = None

    def get_surface_normals(self) -> np.ndarray:
        """Computes surface normals using Least Squares Method.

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
            e = intensities.mean(axis=1, keepdims=True)
            L = e * directions
        else:
            N, H, W, _ = imgs.shape
            I = imgs.transpose(0, 3, 1, 2).reshape(N * 3, H * W)
            L = np.empty((N * 3, 3), dtype=np.float64)
            for k in range(N):
                for c in range(3):
                    L[3 * k + c] = intensities[k, c] * directions[k]
        G, *_ = np.linalg.lstsq(L, I, rcond=None)
        albedo = np.linalg.norm(G, axis=0)
        albedo_safe = np.where(albedo < 1e-8, 1.0, albedo)
        normals = (G / albedo_safe).T.reshape(H, W, 3)
        self.solution = normals
        self.albedo = albedo.reshape(H, W)
        return normals
    

    def compute_error(self) -> np.ndarray:
        """Computes the angular error between the estimated normal and the ground truth normal.

        Args:
            None
        Raises:
            ValueError: If the solution is not computed yet.
        Returns:
            np.ndarray: array of angular errors in degrees.
        """
        if self.solution is None:
            raise ValueError("Solution is not computed yet")
        dot = np.sum(self.solution * self.ground_truth, axis=2)
        dot = np.clip(dot, -1.0, 1.0)
        return np.degrees(np.arccos(dot))

    # ----------------------------- display -----------------------------
    def _integrate_normals(self, max_slope: float = 10.0) -> np.ndarray:
        """DCT-based Poisson integration (Neumann BC) of the normal field."""
        nx = self.solution[..., 0]
        ny = self.solution[..., 1]
        nz = self.solution[..., 2]
        nz_safe = np.where(nz < 0.05, 0.05, nz)
        p = -nx / nz_safe        # ∂z/∂u
        q =  ny / nz_safe        # ∂z/∂v   (DiLiGenT y-up convention)
        p = np.clip(p, -max_slope, max_slope)
        q = np.clip(q, -max_slope, max_slope)
        if hasattr(self, "mask"):
            p[~self.mask] = 0
            q[~self.mask] = 0
        H, W = nz.shape
        div = np.zeros_like(p)
        div[:, 1:-1] += 0.5 * (p[:, 2:] - p[:, :-2])
        div[1:-1, :] += 0.5 * (q[2:, :] - q[:-2, :])
        F = dctn(div, type=2, norm="ortho")
        ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        denom = 2.0 * (np.cos(np.pi * ii / H) + np.cos(np.pi * jj / W) - 2.0)
        denom[0, 0] = 1.0
        Z = F / denom
        Z[0, 0] = 0.0
        return idctn(Z, type=2, norm="ortho")

    def _normal_to_rgb(self, normals: np.ndarray) -> np.ndarray:
        """Encode an (H, W, 3) float normal field to a uint8 RGB image,
        matching DiLiGenT's Normal_gt.png convention."""
        rgb = ((normals * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
        if hasattr(self, "mask"):
            rgb[~self.mask] = 0
        return rgb

    def show_normal_map(self, side_by_side: bool = True) -> None:
        """Display the estimated normal map (and optionally the GT) the same
        way DiLiGenT's Normal_gt.png is drawn."""
        if self.solution is None:
            raise ValueError("Call get_surface_normals() first")
        est = self._normal_to_rgb(self.solution)
        if side_by_side and self.ground_truth is not None:
            gt = self._normal_to_rgb(self.ground_truth)
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            ax[0].imshow(est); ax[0].set_title("Estimated"); ax[0].axis("off")
            ax[1].imshow(gt);  ax[1].set_title("Ground truth"); ax[1].axis("off")
        else:
            plt.imshow(est); plt.axis("off")
        plt.show()

    def show_normal_map_o3d(self) -> None:
        """Same visualization, but rendered in an Open3D image window."""
        if self.solution is None:
            raise ValueError("Call get_surface_normals() first")
        rgb = self._normal_to_rgb(self.solution)
        img = o3d.geometry.Image(np.ascontiguousarray(rgb))
        o3d.visualization.draw_geometries([img])

    def save_normal_map(self, path: str = "normal_est.png") -> None:
        """Write the estimated normal map to disk as a PNG."""
        if self.solution is None:
            raise ValueError("Call get_surface_normals() first")
        import PIL.Image as image
        rgb = self._normal_to_rgb(self.solution)
        image.fromarray(rgb).save(path)

    def show_point_cloud(self) -> None:
        if self.solution is None:
            raise ValueError("Call get_surface_normals() first")
        depth = self._integrate_normals()
        H, W = depth.shape
        if hasattr(self, "mask"):
            m = self.mask
            ys, xs = np.where(m)
            A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
            coef, *_ = np.linalg.lstsq(A, depth[m], rcond=None)
            yy, xx = np.mgrid[0:H, 0:W]
            depth = depth - (coef[0] * xx + coef[1] * yy + coef[2])
            d_in = depth[m]
            d_range = d_in.max() - d_in.min()
            xy_range = max(xs.max() - xs.min(), ys.max() - ys.min())
            if d_range > 1e-6:
                depth = depth * (0.5 * xy_range / d_range)
            depth = depth - depth[m].mean()
            print(f"[show] mask box: {xs.max()-xs.min()} x {ys.max()-ys.min()} px, "
                  f"depth span: {depth[m].max()-depth[m].min():.1f}")
        v, u = np.mgrid[0:H, 0:W]
        pts = np.stack([u, -v, depth], axis=-1).reshape(-1, 3)
        nrm = self.solution.reshape(-1, 3)
        if hasattr(self, "mask"):
            keep = self.mask.reshape(-1)
            pts, nrm = pts[keep], nrm[keep]
        pcd = o3d.geometry.PointCloud()
        pcd.points  = o3d.utility.Vector3dVector(pts)
        pcd.normals = o3d.utility.Vector3dVector(nrm)
        if hasattr(self, "albedo"):
            a = np.clip(self.albedo / max(self.albedo.max(), 1e-8), 0, 1)
            a = a.reshape(-1)
            if hasattr(self, "mask"):
                a = a[self.mask.reshape(-1)]
            pcd.colors = o3d.utility.Vector3dVector(np.stack([a, a, a], axis=-1))
        o3d.visualization.draw_geometries([pcd])


if __name__ == "__main__":
    config = json.loads(open("config.json").read())
    # solver = Solver(config["object_type"], config["number_of_images"])
    # ans = solver.get_surface_normals()
    # error = solver.compute_error()
    #print(f"Surface normals: {ans.shape}")
    #print(f"Average angular error: {error[solver.mask].mean():.2f}°")
    """
    errors = []
    for i in range(3, 96):
        _solver = Solver(config["object_type"], i)
        _ans = _solver.get_surface_normals()
        _error = _solver.compute_error()
        _error = np.where(_error > 90, 180 - _error, _error)
        errors.append(_error[_solver.mask].mean())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(3, 96), errors)
    ax.set_xlabel("Number of images")
    ax.set_ylabel("Average angular error")
    ax.set_title("Average angular error vs. number of images")
    fig.savefig("average_angular_error_vs_number_of_images.png")
    fig.show()
    #solver.show_normal_map()
    """
    for object_type in config["object_list"]:
        errors = []
        for n in range(3, 96):
            _solver = Solver(object_type, n)
            _ans = _solver.get_surface_normals()
            _error = _solver.compute_error()
            _error = np.where(_error > 90, 180 - _error, _error)
            errors.append(_error[_solver.mask].mean())
            _solver.save_albedo_map(f"{object_type}/albedo_{n:03d}.png")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(range(3, 96), errors)
        ax.set_xlabel("Number of images")
        ax.set_ylabel("Average angular error")
        ax.set_title(f"Average angular error vs. number of images for {object_type}")
        fig.savefig(f"average_angular_error_vs_number_of_images_{object_type}.png")