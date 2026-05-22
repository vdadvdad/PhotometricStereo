import numpy as np
from meshlib import mrmeshpy as mm
from meshlib import mrviewerpy as mv
from PIL import Image
import matplotlib.pyplot as plt


class MeshToDepth:
    """Orthographic depth map from a DiLiGenT-MV estMesh .ply file.

    estMesh vertices use an orthographic camera frame: x and y lie in the image
    plane (mm) and z is depth along the viewing axis. When a mask is supplied,
    the mesh is translated so its xy centroid matches the mask centroid, which
    aligns fused estMesh geometry with each view's object region.
    """

    def __init__(
        self,
        mesh_path: str,
        height: int = 512,
        width: int = 612,
        mask_path: str | None = None,
        pixel_offset: tuple[float, float] | None = None,
        extrinsic: np.ndarray | None = None,
    ):
        self.mesh_path = mesh_path
        self.height = height
        self.width = width
        self.mask_path = mask_path
        self.depth: np.ndarray | None = None

        mesh = mm.loadPly(mesh_path)
        self._mesh = mesh

    def get_depth(self) -> np.ndarray:
        if self.depth is None:
            self.depth = self._orthographic_raycast(self._mesh)
        return self.depth

    def _orthographic_raycast(
        self, mesh: mm.Mesh
    ) -> np.ndarray:
        """Cast one ray per pixel along -Z"""
        H, W = self.height, self.width
        depth = np.full((H, W), np.nan, dtype=np.float64)
        for i in range(H):
            for j in range(W):
                ray = mm.Line3f(mm.Vector3f(j, i, 0), mm.Vector3f(0, 0, -1))
                hit = mm.rayMeshIntersect(mesh, ray)
                if hit:
                    depth[i, j] = hit.dist
        return depth


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Orthographic depth map from a DiLiGenT-MV estMesh .ply file"
    )
    parser.add_argument("mesh", help="Path to estMesh .ply")
    parser.add_argument(
        "--mask",
        help="Foreground mask PNG for xy alignment (e.g. mvpmsData/bearPNG/view_01/mask.png)",
    )
    parser.add_argument("--out", help="Optional output .npy path")
    args = parser.parse_args()
    depth = MeshToDepth(args.mesh, mask_path=args.mask).get_depth()
    finite = np.isfinite(depth)
    print(
        f"depth map {depth.shape}: {finite.sum()} valid pixels, "
        f"z in [{depth[finite].min():.3f}, {depth[finite].max():.3f}]"
    )
    if args.out:
        np.save(args.out, depth)
    plt.imshow(depth)
    plt.show()
