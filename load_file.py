import numpy as np
import os
import scipy.io as sio
import PIL.Image as image
import random
from mesh_to_depth import mesh_to_depth


class LoadFile:
    """Load DiLiGenT-MV data from ``DiLiGenT-MV/mvpmsData/{name}PNG/view_XX/``."""

    MV_ROOT = "DiLiGenT-MV/mvpmsData"

    def _mv_view_path(self, name: str, view: int = 1) -> str:
        return f"{self.MV_ROOT}/{name}PNG/view_{view:02d}"

    def load_file(self, name: str, n: int = 5, view: int = 1) -> np.ndarray:
        """Load the first *n* photometric images for a DiLiGenT-MV view."""
        data_path = self._mv_view_path(name, view)
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data path {data_path} not found")
        if not os.path.exists(f"{data_path}/{(n):03d}.png"):
            raise FileNotFoundError(f"File {data_path}/{(n):03d}.png not found")
        data = []
        random.seed(42)
        image_sample = random.sample(list(range(1, 96)), n)
        for i in image_sample:
            file_path = f"{data_path}/{i:03d}.png"
            data.append(np.asarray(image.open(file_path), dtype=np.float64))
        return np.array(data)

    def load_light_intensities(self, name: str, view: int = 1) -> np.ndarray:
        path = f"{self._mv_view_path(name, view)}/light_intensities.txt"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Light intensities not found: {path}")
        return np.loadtxt(path)

    def load_light_directions(self, name: str, view: int = 1) -> np.ndarray:
        path = f"{self._mv_view_path(name, view)}/light_directions.txt"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Light directions not found: {path}")
        return np.loadtxt(path)

    def load_mask(self, name: str, view: int = 1) -> np.ndarray:
        path = f"{self._mv_view_path(name, view)}/mask.png"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Mask not found: {path}")
        m = np.asarray(image.open(path))
        if m.ndim == 3:
            m = m[..., 0]
        return m > 0

    def load_ground_truth(
        self,
        name: str,
        view: int = 1,
        mesh_path: str | None = None,
    ) -> np.ndarray:
        """Load ground-truth depth by orthographic projection of ``mesh_Gt.ply``.

        Returns:
            (H, W) depth map aligned to the given view's ``mask.png``.
        """
        return self._load_ground_truth_depth(name, view=view, mesh_path=mesh_path)

    def load_ground_truth_normals(self, name: str, view: int = 1) -> np.ndarray:
        """Load per-pixel surface normals from ``Normal_gt.mat``."""
        path = f"{self._mv_view_path(name, view)}/Normal_gt.mat"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Normal_gt.mat not found: {path}")
        ground_truth = sio.loadmat(path)
        return np.array(ground_truth["Normal_gt"])

    def _resolve_mesh_path(self, name: str, view: int, mesh_path: str | None) -> str:
        if mesh_path is not None:
            if not os.path.exists(mesh_path):
                raise FileNotFoundError(f"Mesh not found: {mesh_path}")
            return mesh_path

        candidates = [
            f"{self.MV_ROOT}/{name}PNG/mesh_Gt.ply",
            f"{self._mv_view_path(name, view)}/mesh_Gt.ply",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            f"mesh_Gt.ply not found for {name} (view {view:02d}); "
            "pass mesh_path explicitly"
        )

    def _load_ground_truth_depth(
        self,
        name: str,
        view: int = 1,
        mesh_path: str | None = None,
    ) -> np.ndarray:
        mesh = self._resolve_mesh_path(name, view, mesh_path)
        mask = f"{self._mv_view_path(name, view)}/mask.png"
        return mesh_to_depth(mesh, mask_path=mask)

    # ----------------------------- getters -----------------------------

    def get_data(self) -> np.ndarray:
        return self.data

    def get_light_directions(self) -> np.ndarray:
        return self.light_directions

    def get_light_intensities(self) -> np.ndarray:
        return self.light_intensities

    def get_ground_truth(self) -> np.ndarray:
        return self.ground_truth


if __name__ == "__main__":
    lf = LoadFile()
    name, view = "bear", 1
    images = lf.load_file(name, n=5, view=view)
    depth = lf.load_ground_truth(name, view=view)
    normals = lf.load_ground_truth_normals(name, view=view)
    mask = lf.load_mask(name, view=view)
    print(f"images {images.shape}, depth {depth.shape}, normals {normals.shape}")
    print(f"depth valid pixels {np.isfinite(depth).sum()}, mask pixels {mask.sum()}")
