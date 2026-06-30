import numpy as np
import trimesh
import os

class MeshFromSolution:
    def __init__(self, object_type: str):
        self.object_type = object_type

    def _prepare_depth_for_mesh(
        self,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        xy_scale: float = 0.5,
    ) -> np.ndarray:
        """Remove gauge freedom and scale Z so relief is visible in 3D.

        Poisson / walk-on-stars height is only defined up to an additive constant
        and linear tilt; values also sit in normalized PDE units (~1e-2) while
        mesh XY uses pixel indices (~1e2). Without scaling, Z looks flat.
        """
        out = depth.astype(np.float64, copy=True)
        if mask is None:
            mask = np.isfinite(out)
        else:
            mask = mask & np.isfinite(out)
        if not np.any(mask):
            return out

        rows, cols = np.where(mask)
        plane_coef, *_ = np.linalg.lstsq(
            np.stack([cols, rows, np.ones_like(cols)], axis=1),
            out[mask],
            rcond=None,
        )
        rr, cc = np.mgrid[0 : out.shape[0], 0 : out.shape[1]]
        out = out - (plane_coef[0] * cc + plane_coef[1] * rr + plane_coef[2])

        z_span = out[mask].max() - out[mask].min()
        xy_span = max(cols.max() - cols.min(), rows.max() - rows.min())
        # Scale Z to the XY extent so relief is visible. Use a scale-invariant
        # guard (only skip a genuinely flat field); an absolute threshold like
        # 1e-6 would wrongly skip valid relief once gradients carry the
        # world-per-pixel factor, leaving the mesh flat at high resolution.
        if z_span > 0 and xy_span > 0:
            out = out * (xy_scale * xy_span / z_span)
        out = out - out[mask].mean()
        return np.where(mask, out, np.nan)

    def save_mesh(
        self,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        scale_for_display: bool = True,
        name: str = "wost.ply",
    ) -> trimesh.Trimesh:
        if scale_for_display:
            depth = self._prepare_depth_for_mesh(depth, mask=mask)
        H, W = depth.shape
        mask = np.isfinite(depth) if mask is None else (mask & np.isfinite(depth))
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        z = depth
        # map each pixel to a vertex index (-1 = invalid)
        vert_idx = np.full((H, W), -1, dtype=np.int64)
        flat = mask.ravel()
        vert_idx.ravel()[flat] = np.arange(flat.sum())
        vertices = np.stack([u[mask], -v[mask], z[mask]], axis=1)
        faces = []
        for i in range(H - 1):
            for j in range(W - 1):
                a, b, c, d = vert_idx[i, j], vert_idx[i, j + 1], vert_idx[i + 1, j], vert_idx[i + 1, j + 1]
                if min(a, b, c, d) >= 0:
                    faces.append([a, b, c])
                    faces.append([b, d, c])
        t = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)
        out_path = f"solutions/{self.object_type}/{name}"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        t.export(out_path)
        return t