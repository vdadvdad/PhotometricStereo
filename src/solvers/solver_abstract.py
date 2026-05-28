from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
import meshlib as ml
from scipy.fft import dctn, idctn

class SolverAbstract(ABC):
    @abstractmethod
    def get_surface_normals(self) -> np.ndarray:
        pass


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

    def save_normal_map(self, path: str = "normal_est.png") -> None:
        """Write the estimated normal map to disk as a PNG."""
        if self.solution is None:
            raise ValueError("Call get_surface_normals() first")
        import PIL.Image as image
        rgb = self._normal_to_rgb(self.solution)
        image.fromarray(rgb).save(path)

    def save_albedo_map(self, path: str = "albedo_est.png") -> None:
        """Write the estimated scalar albedo as an 8-bit grayscale PNG."""
        if self.albedo is None:
            raise ValueError("Call get_surface_normals() first")
        import PIL.Image as image

        a = np.asarray(self.albedo, dtype=np.float64).copy()
        if hasattr(self, "mask"):
            a[~self.mask] = 0.0
        scale = float(np.max(a))
        if scale <= 0:
            scale = 1.0
        gray = (np.clip(a / scale, 0.0, 1.0) * 255.0).astype(np.uint8)
        image.fromarray(gray, mode="L").save(path)

    def show_point_cloud(self) -> None:
        # TODO: old version was in open3d, change to meshlib
        pass