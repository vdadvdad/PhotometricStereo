import numpy as np
import trimesh
import os
from scipy.spatial import cKDTree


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

    @staticmethod
    def _statistical_outlier_mask(
        points: np.ndarray,
        *,
        nb_neighbors: int = 20,
        std_ratio: float = 2.0,
    ) -> np.ndarray:
        """Open3D-style statistical outlier keep-mask on an ``(N, 3)`` point set.

        For each point, compute the mean distance to its ``nb_neighbors`` nearest
        neighbours. Points whose mean distance exceeds
        ``global_mean + std_ratio * global_std`` are marked outliers.
        """
        pts = np.asarray(points, dtype=np.float64)
        n = pts.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool)
        k = int(min(max(nb_neighbors, 1), n - 1)) if n > 1 else 0
        if k <= 0:
            return np.ones(n, dtype=bool)

        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k + 1)  # includes self at index 0
        mean_dist = np.mean(dists[:, 1:], axis=1)
        mu = float(mean_dist.mean())
        sigma = float(mean_dist.std())
        if sigma <= 0.0:
            return np.ones(n, dtype=bool)
        return mean_dist <= (mu + float(std_ratio) * sigma)

    def _apply_statistical_outlier_filter(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        *,
        nb_neighbors: int = 20,
        std_ratio: float = 2.0,
    ) -> np.ndarray:
        """Drop foreground pixels that are statistical outliers in (u, v, z)."""
        m = np.asarray(mask, dtype=bool) & np.isfinite(depth)
        if not np.any(m):
            return m
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        pts = np.stack([u[m], v[m], depth[m]], axis=1)
        keep = self._statistical_outlier_mask(
            pts, nb_neighbors=nb_neighbors, std_ratio=std_ratio,
        )
        out = np.zeros_like(m)
        out[m] = keep
        return out

    @staticmethod
    def _triangulate_mask(
        vert_idx: np.ndarray,
        vertices: np.ndarray,
        *,
        ribbon_half_width: float = 0.45,
        splat_half_width: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build faces from a masked vertex grid.

        Thin orthographic silhouettes (fence wires) are often only
        *diagonally* 8-connected, so requiring a full 2x2 quad — or even only
        4-connected ribbons — leaves disconnected dots. Strategy:
          - 4 valid corners → 2 surface triangles
          - 3 valid corners → 1 surface triangle
          - 2 valid corners (edge or diagonal) → thin ribbon using those verts
          - remaining unused pixels → small XY splat so isolates stay visible
        """
        H, W = vert_idx.shape
        n_pix = int(vertices.shape[0])
        faces: list[list[int]] = []
        covered: set[tuple[int, int]] = set()
        used = np.zeros(n_pix, dtype=bool)
        extra: list[np.ndarray] = []
        hw = float(ribbon_half_width)

        def _edge(i: int, j: int) -> tuple[int, int]:
            return (i, j) if i < j else (j, i)

        def _add_tri(i0: int, i1: int, i2: int) -> None:
            faces.append([i0, i1, i2])
            covered.add(_edge(i0, i1))
            covered.add(_edge(i1, i2))
            covered.add(_edge(i2, i0))
            used[i0] = used[i1] = used[i2] = True

        def _add_ribbon(va: int, vb: int) -> None:
            """Ribbon along va--vb with width in XY; keeps pixel verts on spine."""
            if va < 0 or vb < 0 or _edge(va, vb) in covered:
                return
            pa = vertices[va]
            pb = vertices[vb]
            dxy = np.array([pb[0] - pa[0], pb[1] - pa[1], 0.0], dtype=np.float64)
            nrm = float(np.linalg.norm(dxy[:2]))
            if nrm < 1e-12:
                return
            # Perpendicular in mesh XY (u, v).
            perp = np.array([-dxy[1], dxy[0], 0.0], dtype=np.float64) * (hw / nrm)
            base = n_pix + len(extra)
            # Two-sided strip with pixel verts on the spine so wires stay continuous
            # in both face and point views.
            extra.extend([pb + perp, pa + perp, pb - perp, pa - perp])
            faces.append([va, vb, base + 0])
            faces.append([va, base + 0, base + 1])
            faces.append([va, base + 3, vb])
            faces.append([vb, base + 3, base + 2])
            covered.add(_edge(va, vb))
            used[va] = used[vb] = True

        for i in range(H - 1):
            for j in range(W - 1):
                a = int(vert_idx[i, j])
                b = int(vert_idx[i, j + 1])
                c = int(vert_idx[i + 1, j])
                d = int(vert_idx[i + 1, j + 1])
                # a--b
                # |  |
                # c--d
                ids = (a, b, c, d)
                valid = [v for v in ids if v >= 0]
                n = len(valid)
                if n == 4:
                    _add_tri(a, b, c)
                    _add_tri(b, d, c)
                elif n == 3:
                    _add_tri(valid[0], valid[1], valid[2])
                elif n == 2:
                    # Edge or diagonal pair inside this 2x2 — includes staircase wires.
                    _add_ribbon(valid[0], valid[1])

        # Splats for true isolates (no 8-neighbor pair produced geometry).
        shw = float(splat_half_width)
        for vi in np.where(~used)[0]:
            p = vertices[int(vi)]
            base = n_pix + len(extra)
            extra.extend(
                [
                    p + np.array([-shw, -shw, 0.0]),
                    p + np.array([shw, -shw, 0.0]),
                    p + np.array([shw, shw, 0.0]),
                    p + np.array([-shw, shw, 0.0]),
                ]
            )
            faces.append([base + 0, base + 1, base + 3])
            faces.append([base + 1, base + 2, base + 3])
            used[int(vi)] = True

        if extra:
            vertices = np.vstack([vertices, np.stack(extra, axis=0)])
        face_arr = (
            np.asarray(faces, dtype=np.int64)
            if faces
            else np.zeros((0, 3), dtype=np.int64)
        )
        return vertices, face_arr

    def save_mesh(
        self,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        scale_for_display: bool = True,
        name: str = "wost.ply",
        *,
        remove_statistical_outliers: bool = False,
        outlier_nb_neighbors: int = 20,
        outlier_std_ratio: float = 2.0,
    ) -> trimesh.Trimesh:
        """Export a depth map as a triangle mesh PLY.

        Parameters
        ----------
        remove_statistical_outliers:
            If True, drop foreground pixels whose mean distance to
            ``outlier_nb_neighbors`` nearest ``(u, v, z)`` neighbours exceeds
            ``mean + outlier_std_ratio * std`` (Open3D-style). Applied after
            optional display scaling, before triangulation.
        """
        if scale_for_display:
            depth = self._prepare_depth_for_mesh(depth, mask=mask)
        H, W = depth.shape
        mask = np.isfinite(depth) if mask is None else (mask & np.isfinite(depth))
        if remove_statistical_outliers:
            mask = self._apply_statistical_outlier_filter(
                depth,
                mask,
                nb_neighbors=outlier_nb_neighbors,
                std_ratio=outlier_std_ratio,
            )
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        z = depth
        # map each pixel to a vertex index (-1 = invalid)
        vert_idx = np.full((H, W), -1, dtype=np.int64)
        flat = mask.ravel()
        vert_idx.ravel()[flat] = np.arange(flat.sum())
        vertices = np.stack([u[mask], -v[mask], z[mask]], axis=1)
        vertices, faces = self._triangulate_mask(vert_idx, vertices)
        t = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        out_path = f"solutions/{self.object_type}/{name}"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        t.export(out_path)
        return t
