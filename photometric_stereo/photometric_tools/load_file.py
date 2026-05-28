import numpy as np
import os
import scipy.io as sio
import PIL.Image as image
import random
from photometric_stereo.photometric_tools.mesh_to_depth import MeshToDepth


class LoadFile:
    """Load DiLiGenT-MV data from ``DiLiGenT-MV/mvpmsData/{name}PNG/view_XX/``."""

    MV_ROOT = "DiLiGenT-MV/mvpmsData"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.image_indices: np.ndarray | None = None

    def _mv_view_path(self, name: str, view: int = 1) -> str:
        return f"{self.MV_ROOT}/{name}PNG/view_{view:02d}"

    def sample_indices(self, n: int) -> np.ndarray:
        """Pick *n* light/image indices in [1, 95] (reproducible with ``self.seed``)."""
        rng = random.Random(self.seed)
        indices = np.array(rng.sample(range(1, 96), n), dtype=np.int64)
        self.image_indices = indices
        return indices

    def load_file(self, name: str, n: int = 5, view: int = 1) -> np.ndarray:
        """Load photometric images; row *k* uses light/image index ``image_indices[k]``."""
        data_path = self._mv_view_path(name, view)
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data path {data_path} not found")

        indices = self.sample_indices(n)
        #print("Image indices:", indices.tolist())

        data = []
        for i in indices:
            file_path = f"{data_path}/{int(i):03d}.png"
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File {file_path} not found")
            data.append(np.asarray(image.open(file_path), dtype=np.float64))
        return np.array(data)

    def load_light_intensities(
        self, name: str, view: int = 1, indices: np.ndarray | None = None
    ) -> np.ndarray:
        path = f"{self._mv_view_path(name, view)}/light_intensities.txt"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Light intensities not found: {path}")
        all_li = np.loadtxt(path)
        idx = self._resolve_indices(indices, all_li.shape[0])
        return np.asarray(all_li[idx - 1], dtype=np.float64)

    def load_light_directions(
        self, name: str, view: int = 1, indices: np.ndarray | None = None
    ) -> np.ndarray:
        path = f"{self._mv_view_path(name, view)}/light_directions.txt"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Light directions not found: {path}")
        all_ld = np.loadtxt(path)
        idx = self._resolve_indices(indices, all_ld.shape[0])
        return np.asarray(all_ld[idx - 1], dtype=np.float64)

    def _resolve_indices(
        self, indices: np.ndarray | None, n_lights: int
    ) -> np.ndarray:
        if indices is not None:
            idx = np.asarray(indices, dtype=np.int64)
        elif self.image_indices is not None:
            idx = self.image_indices
        else:
            raise ValueError(
                "Call load_file() first or pass indices so lights match images"
            )
        if np.any(idx < 1) or np.any(idx > n_lights):
            raise ValueError(f"Light indices out of range 1..{n_lights}: {idx}")
        return idx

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
        return MeshToDepth(mesh, mask_path=mask).get_depth()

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
    images = lf.load_file(name, n=10, view=view)
    li = lf.load_light_intensities(name, view=view)
    ld = lf.load_light_directions(name, view=view)
    depth = lf.load_ground_truth(name, view=view)
    normals = lf.load_ground_truth_normals(name, view=view)
    mask = lf.load_mask(name, view=view)
    print(f"images {images.shape}, lights {ld.shape}, intensities {li.shape}")
    print(f"depth {depth.shape}, normals {normals.shape}")
    print(f"depth valid pixels {np.isfinite(depth).sum()}, mask pixels {mask.sum()}")
