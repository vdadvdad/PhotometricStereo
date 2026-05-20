import numpy as np
import open3d as o3d
from PIL import Image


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
        self.pixel_offset = pixel_offset
        self.extrinsic = extrinsic
        self.depth: np.ndarray | None = None

        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if mesh.is_empty():
            raise ValueError(f"Could not read mesh from {mesh_path}")
        if not mesh.has_triangles():
            raise ValueError(f"Mesh has no triangles: {mesh_path}")
        self._mesh = mesh

    def compute(self) -> np.ndarray:
        """Rasterize the mesh with an orthographic z-buffer (via ray casting)."""
        vertices = np.asarray(self._mesh.vertices, dtype=np.float64)
        if self.extrinsic is not None:
            R = np.asarray(self.extrinsic, dtype=np.float64)
            if R.shape == (4, 4):
                homog = np.concatenate(
                    [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
                )
                vertices = (R @ homog.T).T[:, :3]
            elif R.shape == (3, 4):
                homog = np.concatenate(
                    [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
                )
                vertices = (R @ homog.T).T
            else:
                raise ValueError("extrinsic must be 4x4 or 3x4")

        offset = self._pixel_offset(vertices)
        vertices = vertices.copy()
        vertices[:, 0] += offset[0]
        vertices[:, 1] += offset[1]

        mesh = o3d.geometry.TriangleMesh(self._mesh)
        mesh.vertices = o3d.utility.Vector3dVector(vertices)

        z_far = float(vertices[:, 2].max() + 1.0)
        depth = self._orthographic_raycast(mesh, z_far)
        self.depth = depth
        return depth

    def get_depth(self) -> np.ndarray:
        if self.depth is None:
            self.compute()
        return self.depth

    def _pixel_offset(self, vertices: np.ndarray) -> np.ndarray:
        if self.pixel_offset is not None:
            return np.asarray(self.pixel_offset, dtype=np.float64)
        if self.mask_path is None:
            return np.zeros(2, dtype=np.float64)

        mask = np.asarray(Image.open(self.mask_path))
        if mask.ndim == 3:
            mask = mask[..., 0]
        foreground = mask > 0
        if not foreground.any():
            raise ValueError(f"Mask has no foreground pixels: {self.mask_path}")

        ys, xs = np.where(foreground)
        mask_center = np.array([xs.mean(), ys.mean()], dtype=np.float64)
        mesh_center = vertices[:, :2].mean(axis=0)
        return mask_center - mesh_center

    def _orthographic_raycast(
        self, mesh: o3d.geometry.TriangleMesh, z_far: float
    ) -> np.ndarray:
        """Cast one ray per pixel along -Z; depth is the hit distance from z_far."""
        H, W = self.height, self.width
        tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tmesh)

        uu, vv = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            indexing="xy",
        )
        origins = np.stack(
            [uu, vv, np.full((H, W), z_far, dtype=np.float32)], axis=-1
        ).reshape(-1, 3)
        directions = np.tile(
            np.array([0.0, 0.0, -1.0], dtype=np.float32), (H * W, 1)
        )
        rays = np.concatenate([origins, directions], axis=-1).astype(np.float32)

        hits = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = hits["t_hit"].numpy().reshape(H, W)

        depth = np.full((H, W), np.nan, dtype=np.float64)
        valid = np.isfinite(t_hit)
        depth[valid] = z_far - t_hit[valid]
        return depth


def mesh_to_depth(
    mesh_path: str,
    mask_path: str | None = None,
    height: int = 512,
    width: int = 612,
    pixel_offset: tuple[float, float] | None = None,
    extrinsic: np.ndarray | None = None,
) -> np.ndarray:
    """Convenience wrapper around :class:`MeshToDepth`."""
    return MeshToDepth(
        mesh_path,
        height=height,
        width=width,
        mask_path=mask_path,
        pixel_offset=pixel_offset,
        extrinsic=extrinsic,
    ).get_depth()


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

    depth = mesh_to_depth(args.mesh, mask_path=args.mask)
    finite = np.isfinite(depth)
    print(
        f"depth map {depth.shape}: {finite.sum()} valid pixels, "
        f"z in [{depth[finite].min():.3f}, {depth[finite].max():.3f}]"
    )
    if args.out:
        np.save(args.out, depth)
