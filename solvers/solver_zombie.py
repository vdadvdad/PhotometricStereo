import zombie
from photometric_stereo.photometric_tools.load_file import LoadFile
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt
from scipy.signal import savgol_filter
import trimesh
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution
from photometric_stereo.normals_to_depth.bini_weights import estimate_discontinuity_pockets
from photometric_stereo.normals_to_depth.aux_edges import estimate_aux_discontinuity_pockets
from photometric_stereo.examples_and_comparisons.gt_depth_checker import check_solver

class SolverZombie():

    @classmethod
    def from_obj(
        cls,
        file_path: str,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        ignoreDivForBoundary: bool = False,
        raster_res: int = 512,
        gradientSmoothing: float = 0.0,
        discontinuityBoundary: str = "div",
        biniK: float = 2.0,
        biniThreshold: float = 0.35,
        refineBiniBoundary: bool = False,
    ) -> "SolverZombie":
        object_type = os.path.splitext(os.path.basename(file_path))[0]

        solver = cls.__new__(cls)
        solver.albedo = None
        solver.positions, solver.indices, solver.bounding_box = None, None, None
        solver.pde = None
        solver.geometric_queries = None
        solver.solve_locations = None
        solver.solver_type = None
        solver.solver_config = None
        solver.output_config = None
        solver.sample_statistics = None
        solver.variance_map = None
        solver.denoised_grid_values = None
        solver.source_value_file = "source_values.png"
        solver.absorbing_boundary_value_file = "empty.png"
        solver.reflecting_boundary_value_file = "empty.png"
        solver.is_reflecting_boundary_file = "white.png"
        # Gaussian sigma (pixels) for smoothing the gradient field (p, q) before
        # taking divergence. Divergence amplifies high-frequency content in the
        # normals; pre-smoothing the gradients attacks that texture floor at the
        # source while keeping the WoSt solve unbiased. 0 disables it.
        solver._gradient_smoothing = float(gradientSmoothing)
        solver._init_discontinuity_boundary_config(
            discontinuityBoundary, biniK, biniThreshold, refineBiniBoundary
        )

        solver._apply_mesh_raster(
            file_path,
            raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            object_type=object_type,
            ignore_div_for_boundary=ignoreDivForBoundary,
        )
        return solver

    @classmethod
    def from_dilitgen(
        cls,
        object_type: str,
        n: int,
        gradientSmoothing: float = 0.0,
        discontinuityBoundary: str = "div",
        biniK: float = 2.0,
        biniThreshold: float = 0.35,
        refineBiniBoundary: bool = False,
    ) -> "SolverZombie":
        loader = LoadFile()
        solver = cls.__new__(cls)
        solver.object_type = object_type
        solver.data = loader.load_file(object_type, n)
        solver.light_directions = loader.load_light_directions(object_type)
        solver.light_intensities = loader.load_light_intensities(object_type)
        solver.ground_truth = LoadFile().load_ground_truth_normals(object_type)
        solver.mask = LoadFile().load_mask(object_type)
        solver.normals = None
        solver.albedo = None
        solver.positions, solver.indices, solver.bounding_box = None, None, None
        solver.pde = None
        solver.geometric_queries = None
        solver.solve_locations = None
        solver.solver_type = None
        solver.solver_config = None
        solver.output_config = None
        solver.sample_statistics = None
        solver.variance_map = None
        solver.denoised_grid_values = None
        solver.source_value_file = "source_values.png"
        solver.absorbing_boundary_value_file = "empty.png"
        solver.reflecting_boundary_value_file = "empty.png"
        solver.is_reflecting_boundary_file = "white.png"
        solver._gradient_smoothing = float(gradientSmoothing)
        solver._init_discontinuity_boundary_config(
            discontinuityBoundary, biniK, biniThreshold, refineBiniBoundary
        )

        solver.normal_to_grayscale(solver.ground_truth)
        solver._div_field = solver.compute_source()
        solver.geometry = solver.get_geometry(object_type)
        return solver

    def _init_discontinuity_boundary_config(
        self,
        mode: str,
        k: float,
        threshold: float,
        refine: bool,
    ) -> None:
        """Configure discontinuity cuts for the WoSt boundary mesh.

        Modes:
          - ``div``: high-|div| pockets
          - ``bini``: BiNI bilateral weights
          - ``aux``: auxiliary-edge IRLS + jump filter (Kim et al. CVPR'24)
          - ``both``: union of ``div`` and ``bini``
          - ``none``: silhouette only
        """
        allowed = {"div", "bini", "aux", "both", "none"}
        if mode not in allowed:
            raise ValueError(f"discontinuityBoundary must be one of {allowed}, got {mode!r}")
        self._discontinuity_boundary_mode = mode
        self._bini_k = float(k)
        self._bini_threshold = float(threshold)
        self.refineBiniBoundary = bool(refine)
        self._bini_score_map = None
        self._bini_wu_map = None
        self._bini_wv_map = None
        self._aux_score_map = None
        self._aux_gu_map = None
        self._aux_gv_map = None
        self._boundary_pocket_binary = None
    
    def _source_meta_path(self, image_file: str) -> str:
        base, _ = os.path.splitext(image_file)
        return f"{base}.meta.npz"

    def _compute_divergence(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Backward finite-difference divergence, matching dct_poisson."""
        div = np.zeros_like(p)
        div[:, 0] = p[:, 0]
        div[:, 1:] += p[:, 1:] - p[:, :-1]
        div[0, :] += q[0, :]
        div[1:, :] += q[1:, :] - q[:-1, :]
        return div

    def _save_offset_encoded_source(self, div: np.ndarray, mask: np.ndarray, image_file: str) -> None:
        """Save div(p, q) as uint8 PNG with min/max sidecar for lossless decode."""
        div = np.where(mask, div, 0.0)
        foreground = div[mask]
        min_v = float(foreground.min())
        max_v = float(foreground.max())
        if max_v == min_v:
            max_v = min_v + 1.0

        encoded = np.zeros(div.shape, dtype=np.uint8)
        encoded[mask] = np.round(
            (div[mask] - min_v) / (max_v - min_v) * 255.0
        ).astype(np.uint8)

        Image.fromarray(encoded).save(image_file)
        np.savez(self._source_meta_path(image_file), min=min_v, max=max_v, mask=mask)

    def save_div_map(self, div: np.ndarray, image_file: str | None = None) -> str:
        """Save div(p, q) as a turbo heatmap PNG (signed, symmetric scale)."""
        if image_file is None:
            out_dir = f"solutions/{self.object_type}"
            os.makedirs(out_dir, exist_ok=True)
            image_file = f"{out_dir}/div_map.png"

        out_dir = os.path.dirname(image_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        div_vis = np.where(self.mask, div, np.nan)
        vmax = float(np.nanmax(np.abs(div_vis)))
        if vmax == 0.0:
            vmax = 1.0

        h, w = div.shape
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(w / 100.0, h / 100.0), dpi=100)
            im = ax.imshow(div_vis, cmap="turbo", vmin=-vmax, vmax=vmax)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.savefig(image_file, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
        return image_file

    def compute_source(self):
        """Compute div(p, q) from normals and save a heatmap preview."""
        self._p, self._q = self._normals_to_gradients(self.ground_truth, self.mask)
        sigma = getattr(self, "_gradient_smoothing", 0.0)
        if sigma and sigma > 0.0:
            self._p, self._q = self._smooth_gradients(self._p, self._q, self.mask, sigma)
        # Pockets are selected by |div| > threshold. Now that gradients carry a
        # world-per-pixel scale, scale the threshold by the same factor so the
        # selected high-divergence contours are identical to the unscaled 0.5.
        self._div_pocket_threshold = 0.5 * self._grad_pixel_scale()
        div = self._compute_divergence(self._p, self._q)
        self.save_div_map(div)
        return div

    def normal_to_grayscale(self, normals: np.ndarray) -> np.ndarray:
        """Converts surface normals to grayscale image.

        Args:
            normals: array of surface normals.

        Returns:
            np.ndarray: array of grayscale image.
        """
        grayscale = np.where(normals[..., 2] > 0, (normals[..., 2] * 0.5 + 0.5) * 255.0, 0).astype(np.uint8)
        Image.fromarray(grayscale, mode="L").save("normal_grayscale.png")
    
    #########################################################
    

    def get_geometry(self, object_type: str) -> str:
        """Builds a 2D boundary-mesh OBJ from the foreground mask and discontinuity pockets."""
        mask = np.where(self.mask > 0, 255, 0).astype(np.uint8)

        obj_path = f"geometry/{object_type}.obj"
        pocket_binary = self._pocket_binary_for_boundary()
        self._mask_to_obj(mask, obj_path, pocket_binary=pocket_binary)
        self.save_bini_disc_map()
        self.save_aux_disc_map()
        return obj_path

    def _pocket_binary_for_boundary(
        self,
        depth_hint: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Union of div- / BiNI- / aux-edge discontinuity pockets for boundary cuts."""
        mode = getattr(self, "_discontinuity_boundary_mode", "div")
        if mode == "none":
            return None

        mask_bool = self.mask > 0
        pocket = np.zeros(self.mask.shape, dtype=np.uint8)
        skip_div = getattr(self, "ignoreDivForBoundary", False)

        if mode in ("div", "both") and not skip_div:
            threshold = getattr(self, "_div_pocket_threshold", 0.5)
            pocket |= (
                (np.abs(self._div_field) > threshold) & mask_bool
            ).astype(np.uint8)

        if mode in ("bini", "both"):
            bini_pocket, score, wu, wv = estimate_discontinuity_pockets(
                self.ground_truth,
                mask_bool,
                depth=depth_hint,
                k=getattr(self, "_bini_k", 2.0),
                threshold=getattr(self, "_bini_threshold", 0.35),
            )
            self._bini_score_map = score
            self._bini_wu_map = wu
            self._bini_wv_map = wv
            pocket |= bini_pocket

        if mode == "aux":
            aux_pocket, score, gu, gv = estimate_aux_discontinuity_pockets(
                self.ground_truth,
                mask_bool,
                depth=depth_hint,
                threshold=getattr(self, "_bini_threshold", 0.35),
            )
            self._aux_score_map = score
            self._aux_gu_map = gu
            self._aux_gv_map = gv
            pocket |= aux_pocket

        return pocket if pocket.any() else None

    def save_bini_disc_map(self, image_file: str | None = None) -> str | None:
        """Save bilateral discontinuity score as a turbo heatmap PNG."""
        score = getattr(self, "_bini_score_map", None)
        if score is None:
            return None

        if image_file is None:
            out_dir = f"solutions/{self.object_type}"
            os.makedirs(out_dir, exist_ok=True)
            image_file = f"{out_dir}/bini_disc_map.png"

        out_dir = os.path.dirname(image_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        score_vis = np.where(self.mask, score, np.nan)
        h, w = score.shape
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(w / 100.0, h / 100.0), dpi=100)
            im = ax.imshow(score_vis, cmap="turbo", vmin=0.0, vmax=1.0)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.savefig(image_file, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
        return image_file

    def save_aux_disc_map(self, image_file: str | None = None) -> str | None:
        """Save auxiliary-edge discontinuity score as a turbo heatmap PNG."""
        score = getattr(self, "_aux_score_map", None)
        if score is None:
            return None

        if image_file is None:
            out_dir = f"solutions/{self.object_type}"
            os.makedirs(out_dir, exist_ok=True)
            image_file = f"{out_dir}/aux_disc_map.png"

        out_dir = os.path.dirname(image_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        score_vis = np.where(self.mask, score, np.nan)
        h, w = score.shape
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(w / 100.0, h / 100.0), dpi=100)
            im = ax.imshow(score_vis, cmap="turbo", vmin=0.0, vmax=1.0)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.savefig(image_file, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
        return image_file

    def _rebuild_boundary_geometry(self, depth_hint: np.ndarray | None = None) -> str:
        """Rebuild the boundary OBJ after a depth estimate refines discontinuity cuts."""
        obj_path = f"geometry/{self.object_type}.obj"
        mask = np.where(self.mask > 0, 255, 0).astype(np.uint8)
        pocket_binary = self._pocket_binary_for_boundary(depth_hint=depth_hint)
        self.geometry = self._mask_to_obj(mask, obj_path, pocket_binary=pocket_binary)
        self.save_bini_disc_map()
        self.save_aux_disc_map()
        return self.geometry

    def signed_area(self, points: np.ndarray) -> float:
        x, y = points[:, 0], points[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    def _orient_contour_loop(
        self,
        contour: np.ndarray,
        h: int,
        *,
        is_hole: bool = False,
    ) -> np.ndarray | None:
        """Convert an OpenCV contour to an oriented loop in image-up coordinates."""
        pts = contour.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            return None

        pts[:, 1] = (h - 1) - pts[:, 1]
        want_ccw = not is_hole
        if (self.signed_area(pts) > 0) != want_ccw:
            pts = pts[::-1]
        return pts

    def _loop_coverage(self, loops: list[np.ndarray], binary: np.ndarray) -> float:
        """Fraction of foreground pixels enclosed by extracted loops."""
        if not loops or not binary.any():
            return 0.0

        h, w = binary.shape
        filled = np.zeros((h, w), dtype=np.uint8)
        for pts in loops:
            contour = pts.copy()
            contour[:, 1] = (h - 1) - contour[:, 1]
            cv2.drawContours(
                filled,
                [contour.reshape(-1, 1, 2).astype(np.int32)],
                -1,
                1,
                -1,
            )
        return float((filled & binary).sum()) / float(binary.sum())

    def _contour_loops_from_components(self, binary: np.ndarray) -> list[np.ndarray]:
        """One outer loop per connected component; bbox fallback for 1–2 px fragments."""
        h, w = binary.shape
        num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        loops: list[np.ndarray] = []

        for label in range(1, num_labels):
            component = (labels == label).astype(np.uint8)
            contours, _ = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            contour = contours[0] if contours else None
            if contour is None or len(contour) < 3:
                ys, xs = np.where(component)
                if len(xs) == 0:
                    continue
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                contour = np.array(
                    [[x0, y0], [x1 + 1, y0], [x1 + 1, y1 + 1], [x0, y1 + 1]],
                    dtype=np.float64,
                ).reshape(-1, 1, 2)

            pts = self._orient_contour_loop(contour, h, is_hole=False)
            if pts is not None:
                loops.append(pts)
        return loops

    def _contour_loops_from_binary(self, binary: np.ndarray) -> list[np.ndarray]:
        """Extract oriented polygon loops from a binary image (OpenCV row-down coords)."""
        if not binary.any():
            return []

        h, w = binary.shape
        min_area = 1e-6 * h * w
        min_perimeter = 4.0

        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )[-2:]
        hierarchy = hierarchy[0] if hierarchy is not None else None

        loops: list[np.ndarray] = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_area and cv2.arcLength(contour, True) < min_perimeter:
                continue

            is_hole = hierarchy is not None and hierarchy[idx][3] != -1
            pts = self._orient_contour_loop(contour, h, is_hole=is_hole)
            if pts is not None:
                loops.append(pts)

        if self._loop_coverage(loops, binary) < 0.99:
            loops = self._contour_loops_from_components(binary)

        return loops

    def _mask_to_obj(
        self,
        mask: np.ndarray,
        obj_path: str,
        pocket_binary: np.ndarray | None = None,
        *,
        div_field: np.ndarray | None = None,
    ) -> str:
        """Write an OBJ line mesh with mask silhouette loops and discontinuity pockets.

        ``pocket_binary`` marks regions where Neumann walls are inserted to stop
        WoSt from bridging depth gaps (BiNI-style cuts and/or high-|div| zones).
        ``div_field`` is deprecated; kept for backward compatibility.
        """
        if pocket_binary is None and div_field is not None:
            mask_binary = (mask > 0).astype(np.uint8)
            threshold = getattr(self, "_div_pocket_threshold", 0.5)
            pocket_binary = (
                (np.abs(div_field) > threshold) & (mask_binary > 0)
            ).astype(np.uint8)

        mask_binary = (mask > 0).astype(np.uint8)
        loops = self._contour_loops_from_binary(mask_binary)

        if pocket_binary is not None and pocket_binary.any():
            loops.extend(self._contour_loops_from_binary(pocket_binary.astype(np.uint8)))

        if not loops:
            raise ValueError("No contour above min_area_frac in mask or div field")

        if pocket_binary is not None and pocket_binary.any():
            self._boundary_pocket_binary = pocket_binary.astype(np.uint8)
        else:
            self._boundary_pocket_binary = None

        os.makedirs(os.path.dirname(obj_path) or ".", exist_ok=True)
        with open(obj_path, "w") as obj_file:
            vertex_offset = 0
            for pts in loops:
                for x, y in pts:
                    obj_file.write(f"v {x} {y} 0\n")
                n = len(pts)
                for i in range(n):
                    a = vertex_offset + i + 1
                    b = vertex_offset + (i + 1) % n + 1
                    obj_file.write(f"l {a} {b}\n")
                vertex_offset += n

        return obj_path
    
    #########################################################


    def get_surface_normals(self) -> np.ndarray:
        self.normals = self.ground_truth

    def _apply_mesh_raster(
        self,
        file_path: str,
        raster_res: int,
        *,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        object_type: str | None = None,
        ignore_div_for_boundary: bool = False,
    ) -> np.ndarray:
        """Rasterize a mesh at ``raster_res`` and refresh mask, source, and boundary OBJ."""
        from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl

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
        self.ground_truth = normals
        self.normals = normals
        self.mask = mask
        self._raster_depth = depth
        self._world_x = world_x
        self._world_y = world_y
        self._mesh_path = file_path
        self._mesh_angles = (angle_x, angle_y, angle_z)
        self.ignoreDivForBoundary = ignore_div_for_boundary

        self.normal_to_grayscale(self.ground_truth)
        self._div_field = self.compute_source()

        obj_path = f"geometry/{object_type}.obj"
        pocket_binary = self._pocket_binary_for_boundary()
        self.geometry = self._mask_to_obj(
            mask.astype(np.uint8) * 255, obj_path, pocket_binary=pocket_binary
        )
        self.save_bini_disc_map()
        self.save_aux_disc_map()
        return normals

    def _ensure_raster_matches_grid(self) -> None:
        """Re-rasterize custom meshes when ``gridRes`` differs from the mask size."""
        mesh_path = getattr(self, "_mesh_path", None)
        if mesh_path is None:
            return

        target = self._grid_res()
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
            ignore_div_for_boundary=self.ignoreDivForBoundary,
        )

    def load_custom_mesh(
        self,
        file_path: str,
        object_type: str | None = None,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        angle_z: float = 0.0,
        raster_res: int = 512,
        ignoreDivForBoundary: bool = False,
    ) -> np.ndarray:
        """Rasterize a mesh and wire all zombie inputs to that object.

        Updates normals, mask, boundary geometry (.obj contour), and the PDE
        source div(p, q). Must be called before zombie_pipeline / bvc_pipeline
        when not using a DiLiGenT object from __init__.
        """
        return self._apply_mesh_raster(
            file_path,
            raster_res,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            object_type=object_type,
            ignore_div_for_boundary=ignoreDivForBoundary,
        )

    def _grid_res(self) -> int:
        if self.output_config and "gridRes" in self.output_config:
            return int(self.output_config["gridRes"])
        return 256

    def _pixel_aligned_grid(self) -> bool:
        """Whether solve locations sit on image pixel centers.

        The default bbox lattice has ~1.1 px spacing with an arbitrary
        sub-pixel offset, which aliases features thinner than ~2 px into
        dashes/dots. Pixel-aligned sampling gives every mask pixel exactly one
        sample and makes the output grid identical to the image frame.
        """
        return bool((self.output_config or {}).get("pixelAlignedGrid", False))

    def _compute_normalize_params(self) -> tuple[np.ndarray, float]:
        """Match zombie.Utils.normalize: center mesh, scale to unit radius."""
        raw = []
        with open(self.geometry) as obj_file:
            for line in obj_file:
                if line.startswith("v "):
                    parts = line.split()
                    raw.append([float(parts[1]), float(parts[2])])
        raw = np.asarray(raw, dtype=np.float64)
        cm = raw.mean(axis=0)
        radius = float(np.max(np.linalg.norm(raw - cm, axis=1)))
        if radius == 0.0:
            radius = 1.0
        return cm, radius

    def _world_to_image_coords(self, world: np.ndarray) -> tuple[float, float]:
        """Map normalized domain coordinates back to image (row, col)."""
        raw = world * self._normalize_radius + self._normalize_cm
        h = self.mask.shape[0]
        return (h - 1) - raw[1], raw[0]

    def _point_in_mask(self, world: np.ndarray) -> bool:
        row, col = self._world_to_image_coords(world)
        h, w = self.mask.shape
        r = int(round(row))
        c = int(round(col))
        if r < 0 or c < 0 or r >= h or c >= w:
            return False
        return bool(self.mask[r, c])

    def _zero_mean_source_per_component(
        self,
        div: np.ndarray,
        mask: np.ndarray,
        pocket_binary: np.ndarray | None,
    ) -> np.ndarray:
        """Subtract mean div over each Neumann-isolated region.

        Pure-Neumann Poisson requires zero mean source per connected component
        separated by reflecting (pocket) walls; otherwise walks trapped inside
        enclosed pockets accumulate unbounded source contributions.
        """
        solve = mask > 0
        if not np.any(solve):
            return div.copy()

        out = np.array(div, dtype=np.float64, copy=True)
        has_pockets = (
            pocket_binary is not None
            and pocket_binary.any()
        )

        def zero_mean_components(binary: np.ndarray) -> None:
            num_labels, labels = cv2.connectedComponents(
                binary.astype(np.uint8), connectivity=8
            )
            for lbl in range(1, num_labels):
                sel = labels == lbl
                if np.any(sel):
                    out[sel] -= out[sel].mean()

        if has_pockets:
            pockets = pocket_binary.astype(bool)
            outer = (solve & ~pockets).astype(np.uint8)
            if outer.any():
                zero_mean_components(outer)
            zero_mean_components(pockets.astype(np.uint8))
        else:
            zero_mean_components(solve.astype(np.uint8))

        return out.astype(div.dtype, copy=False)

    def _build_bbox_aligned_source_buffer(self, div: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resample div(p, q) onto the solve grid (``gridRes`` × ``gridRes``)."""
        grid_res = self._grid_res()
        h_src, w_src = div.shape
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rows = np.arange(grid_res, dtype=np.float64)
        cols = np.arange(grid_res, dtype=np.float64)
        ii, jj = np.meshgrid(rows, cols, indexing="ij")
        world_x = bmin[0] + (ii + 0.5) / grid_res * extent[0]
        world_y = bmin[1] + (jj + 0.5) / grid_res * extent[1]

        raw_x = world_x * self._normalize_radius + self._normalize_cm[0]
        raw_y = world_y * self._normalize_radius + self._normalize_cm[1]
        img_row = (h_src - 1) - raw_y
        img_col = raw_x

        sampled = map_coordinates(div, [img_row, img_col], order=1, mode="constant", cval=0.0)
        sampled_mask = map_coordinates(
            mask.astype(np.float64), [img_row, img_col], order=0, mode="constant", cval=0.0
        ) > 0.5
        sampled = np.where(sampled_mask, sampled, 0.0)

        # Jacobian for the change of variables pixel -> normalized domain.
        # div is a per-pixel² Laplacian, but WoSt solves on the geometry
        # normalized to unit radius (R = _normalize_radius pixels), where
        # Δ_norm u = R² · Δ_px z. Without R² the solution is R² times too
        # small (~1e5 at 1024²) and sits near float32 quantization noise.
        sampled = sampled * (self._normalize_radius ** 2)

        image_shape = np.array([grid_res, grid_res], dtype=np.int32)
        return sampled.flatten().astype(np.float32), image_shape

    def _build_bbox_aligned_mask_buffer(self) -> tuple[np.ndarray, np.ndarray]:
        """Resample foreground mask onto the solve grid (``gridRes`` × ``gridRes``)."""
        grid_res = self._grid_res()
        h_src, w_src = self.mask.shape
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rows = np.arange(grid_res, dtype=np.float64)
        cols = np.arange(grid_res, dtype=np.float64)
        ii, jj = np.meshgrid(rows, cols, indexing="ij")
        world_x = bmin[0] + (ii + 0.5) / grid_res * extent[0]
        world_y = bmin[1] + (jj + 0.5) / grid_res * extent[1]

        raw_x = world_x * self._normalize_radius + self._normalize_cm[0]
        raw_y = world_y * self._normalize_radius + self._normalize_cm[1]
        img_row = (h_src - 1) - raw_y
        img_col = raw_x

        sampled_mask = map_coordinates(
            self.mask.astype(np.float64), [img_row, img_col], order=0, mode="constant", cval=0.0
        ) > 0.5

        image_shape = np.array([grid_res, grid_res], dtype=np.int32)
        return sampled_mask.flatten().astype(np.bool_), image_shape

    def _mask_domain_volume(self) -> float:
        """Foreground area in normalized domain coordinates (matches ``_point_in_mask``)."""
        bmin = np.asarray(self.geometric_queries.domain_min, dtype=np.float64)
        bmax = np.asarray(self.geometric_queries.domain_max, dtype=np.float64)
        extent = bmax - bmin
        h, w = self.mask.shape
        return float(self.mask.sum()) / (h * w) * extent[0] * extent[1]

    def load_boundary_mesh(self):
        """Loads the boundary mesh from the .obj file and processes it.

        Args:
            None

        Returns:
            tuple[zombie.FloatNList, zombie.IntNList, zombie.BoundingBox]: positions, indices, and bounding box.
        """
        obj_file = self.geometry
        self._normalize_cm, self._normalize_radius = self._compute_normalize_params()

        # load obj file, and optionally normalize and flip mesh orientation
        positions = zombie.FloatNList(dim=2)
        indices = zombie.IntNList(dim=2)
        zombie.Utils.load_boundary_mesh(obj_file, positions, indices, dim=2)
        zombie.Utils.normalize(positions, dim=2)
        zombie.Utils.flip_orientation(indices, dim=2)

        # compute the bounding box for the domain
        bounding_box = zombie.Utils.compute_bounding_box(positions, True, 1.0, dim=2)

        return positions, indices, bounding_box
    
    def load_image_buffer(self, image_file: str) -> tuple[np.ndarray, np.ndarray]:
        """Loads the image buffer from the file.

        PNGs with a sibling ``.meta.npz`` (min, max, mask) are decoded from
        offset encoding back to physical source values; other images are scaled
        to [0, 1] by dividing uint8 values by 255.

        Args:
            image_file: path to the image file.

        Returns:
            tuple[np.ndarray, np.ndarray]: image buffer and shape.
        """
        image = Image.open(image_file)
        image_shape = np.array([image.height, image.width], dtype=np.int32)
        pixels = np.array(image.convert("L"), dtype=np.float32)

        meta_file = self._source_meta_path(image_file)
        if os.path.exists(meta_file):
            meta = np.load(meta_file)
            min_v = float(meta["min"])
            max_v = float(meta["max"])
            mask = meta["mask"].astype(bool)
            decoded = pixels / 255.0 * (max_v - min_v) + min_v
            decoded[~mask] = 0.0
            buffer = decoded.flatten().astype(np.float32)
        else:
            buffer = (pixels.flatten() / 255.0).astype(np.float32)

        return buffer, image_shape

    def setup_pde(self) -> zombie.Core.PDE_float_2d:
        """Sets up the PDE for the problem.

        Various assumptions are made in this function:
        - Absorbing boundary value is a placeholder.
        - Robin coefficient is 0.0.
        - Robin conditions are pure Neumann.
        - Exactly 1 channel.
        - No reflecting boundary conditions.

        Args:
            None

        Returns:
            Core.PDE_float_2d: the PDE.
        """
        # load the model problem configuration
        #source_value_buffer, _ = self.load_image_buffer(self.source_value_file)
        div = self._div_field.reshape(self.mask.shape)
        # Pure-Neumann solvability workaround: subtract the mean source per
        # Neumann-isolated component. Disable to feed the raw divergence.
        if bool((self.solver_config or {}).get("zeroMeanSourcePerComponent", True)):
            div = self._zero_mean_source_per_component(
                div,
                self.mask,
                getattr(self, "_boundary_pocket_binary", None),
            )
        source_value_buffer, source_value_shape = self._build_bbox_aligned_source_buffer(
            div, self.mask
        )
        absorbing_boundary_value_buffer, absorbing_boundary_value_shape =\
            self.load_image_buffer(self.absorbing_boundary_value_file)
        reflecting_boundary_value_buffer, reflecting_boundary_value_shape =\
            self.load_image_buffer(self.reflecting_boundary_value_file)
        is_reflecting_boundary_buffer = None
        is_reflecting_boundary_shape = None
        is_reflecting_boundary_buffer, is_reflecting_boundary_shape =\
            self.load_image_buffer(self.is_reflecting_boundary_file)
        domain_min = self.bounding_box[0]
        domain_max = self.bounding_box[1]

        # setup the PDE
        pde = zombie.Core.PDE(dim=2, channels=1)
        pde.source = zombie.Utils.get_dense_grid_source_callback(
            source_value_buffer, source_value_shape,
            domain_min, domain_max, dim=2, channels=1)
        pde.dirichlet = zombie.Utils.get_dense_grid_dirichlet_callback(
            absorbing_boundary_value_buffer, absorbing_boundary_value_shape,
            domain_min, domain_max, dim=2, channels=1)
        pde.robin = zombie.Utils.get_dense_grid_robin_callback(
            reflecting_boundary_value_buffer, reflecting_boundary_value_shape,
            domain_min, domain_max, dim=2, channels=1)
        pde.has_reflecting_boundary_conditions = zombie.Utils.get_dense_grid_indicator_callback(
            is_reflecting_boundary_buffer, is_reflecting_boundary_shape,
            domain_min, domain_max, dim=2)
        pde.robin_coeff = zombie.Core.get_constant_robin_coefficient_callback(0.1, dim=2) # TODO: tried 0.01
        pde.absorption_coeff = 0.0
        pde.are_robin_conditions_pure_neumann = False
        pde.are_robin_coeffs_nonnegative = True

        return pde

    def partition_boundary_mesh(self) -> tuple[zombie.FloatNList, zombie.IntNList, zombie.FloatNList, zombie.IntNList]:
        """Partitions the boundary mesh into absorbing and reflecting boundary elements.

        Args:
            None

        Returns:
            tuple[zombie.FloatNList, zombie.IntNList, zombie.FloatNList, zombie.IntNList]: absorbing boundary positions, absorbing boundary indices, reflecting boundary positions, reflecting boundary indices.
        """
        # use Zombie's default partitioning function, which assumes the boundary discretization
        # is perfectly adapted to the boundary conditions; this isn't always a correct assumption
        # and the user might want to override this function for their specific problem
        absorbing_boundary_positions = zombie.FloatNList(dim=2)
        absorbing_boundary_indices = zombie.IntNList(dim=2)
        reflecting_boundary_positions = zombie.FloatNList(dim=2)
        reflecting_boundary_indices = zombie.IntNList(dim=2)
        zombie.Utils.partition_boundary_mesh(self.pde.has_reflecting_boundary_conditions,
                                            self.positions, self.indices,
                                            absorbing_boundary_positions, absorbing_boundary_indices,
                                            reflecting_boundary_positions, reflecting_boundary_indices,
                                            dim=2)

        return absorbing_boundary_positions, absorbing_boundary_indices,\
            reflecting_boundary_positions, reflecting_boundary_indices
    
    def setup_geometric_queries(self, bounding_box,
                            absorbing_boundary_positions, absorbing_boundary_indices,
                            reflecting_boundary_positions, reflecting_boundary_indices,
                            min_robin_coeff_values, max_robin_coeff_values,
                            are_robin_conditions_pure_neumann, solve_double_sided):
        use_sdf_for_absorbing_boundary = False
        sdf_grid_resolution = self._grid_res()

        # Pure-Neumann on every boundary (default): the Dirichlet handler is
        # built from the (empty) absorbing set only, so distance-to-absorbing
        # queries return inf and walks are never terminated at walls; they
        # reflect off the Neumann handler instead. Unbiased but high-variance:
        # every walk runs to maxWalkLength.
        #
        # solver_config["terminateWalksAtWalls"] = True restores the previous
        # workaround: the reflecting mesh is also registered on the Dirichlet
        # handler, so WoSt kills walks inside the absorbing epsilon shell with
        # zero contribution. That effectively solves a homogeneous-Dirichlet
        # problem (z clamped to 0 at the silhouette) - biased toward an
        # over-smooth bowl, but fast and low-variance.
        pure_neumann = len(reflecting_boundary_indices) > 0 and len(absorbing_boundary_indices) == 0
        domain_is_watertight = not pure_neumann
        terminate_walks_at_walls = bool(
            (self.solver_config or {}).get("terminateWalksAtWalls", False)
        )

        domain_min = bounding_box[0]
        domain_max = bounding_box[1]
        geometric_queries = zombie.Core.GeometricQueries(domain_is_watertight, domain_min, domain_max, dim=2)

        dist_query_positions = absorbing_boundary_positions
        dist_query_indices = absorbing_boundary_indices
        if pure_neumann and terminate_walks_at_walls:
            dist_query_positions = reflecting_boundary_positions
            dist_query_indices = reflecting_boundary_indices

        dirichlet_boundary_handler = zombie.Utils.FcpwDirichletBoundaryHandler(dim=2)
        dirichlet_boundary_handler.build_acceleration_structure(dist_query_positions,
                                                                dist_query_indices)
        zombie.Utils.populate_geometric_queries_for_dirichlet_boundary(dirichlet_boundary_handler,
                                                                    geometric_queries, dim=2)

        sdf_grid_for_dirichlet_boundary = None
        if not solve_double_sided and use_sdf_for_absorbing_boundary:
            # override distance queries to use an SDF grid. The user can also use Zombie to build
            # an SDF hierarchy for double-sided problems (ommited here for simplicity)
            sdf_grid_for_dirichlet_boundary = zombie.Utils.SDFGrid(domain_min, domain_max, dim=2)
            sdf_grid_shape = np.array([sdf_grid_resolution] * 2, dtype=np.int32)
            zombie.Utils.populate_sdf_grid(dirichlet_boundary_handler,
                                        sdf_grid_for_dirichlet_boundary,
                                        sdf_grid_shape, dim=2)
            zombie.Utils.populate_geometric_queries_for_dirichlet_boundary(sdf_grid_for_dirichlet_boundary,
                                                                        geometric_queries, dim=2)

        # use a reflecting boundary handler to populate geometric queries for the reflecting boundary
        ignore_candidate_silhouette = zombie.Utils.get_ignore_candidate_silhouette_callback(solve_double_sided)
        branch_traversal_weight = zombie.Utils.get_branch_traversal_weight_callback()

        if are_robin_conditions_pure_neumann:
            neumann_boundary_handler = zombie.Utils.FcpwNeumannBoundaryHandler(dim=2)
            neumann_boundary_handler.build_acceleration_structure(reflecting_boundary_positions,
                                                                reflecting_boundary_indices,
                                                                ignore_candidate_silhouette)
            zombie.Utils.populate_geometric_queries_for_neumann_boundary(neumann_boundary_handler,
                                                                        branch_traversal_weight,
                                                                        geometric_queries, dim=2)

            return geometric_queries, sdf_grid_for_dirichlet_boundary,\
                dirichlet_boundary_handler, neumann_boundary_handler

        else:
            robin_boundary_handler = zombie.Utils.FcpwRobinBoundaryHandler(dim=2)
            robin_boundary_handler.build_acceleration_structure(reflecting_boundary_positions,
                                                                reflecting_boundary_indices,
                                                                ignore_candidate_silhouette,
                                                                min_robin_coeff_values,
                                                                max_robin_coeff_values)
            zombie.Utils.populate_geometric_queries_for_robin_boundary(robin_boundary_handler,
                                                                    branch_traversal_weight,
                                                                    geometric_queries, dim=2)

            return geometric_queries, sdf_grid_for_dirichlet_boundary,\
                dirichlet_boundary_handler, robin_boundary_handler
        
    def create_grid_points(self):
        if self._pixel_aligned_grid():
            return self._create_pixel_aligned_grid_points()

        grid_res = self._grid_res()
        grid_min = self.bounding_box[0]
        grid_max = self.bounding_box[1]
        grid_points = np.zeros((grid_res * grid_res, 2))
        extent = grid_max - grid_min

        for i in range(grid_res):
            for j in range(grid_res):
                index = i * grid_res + j
                grid_points[index][0] = (i / float(grid_res)) * extent[0] + grid_min[0]
                grid_points[index][1] = (j / float(grid_res)) * extent[1] + grid_min[1]

        return grid_points

    def _create_pixel_aligned_grid_points(self) -> np.ndarray:
        """One solve location per image pixel center, in row-major (r, c) order.

        Inverts ``_world_to_image_coords`` exactly, so ``_point_in_mask`` on
        point ``r * w + c`` reads ``mask[r, c]`` and thin mask features are
        sampled without aliasing.
        """
        h, w = self.mask.shape
        rr, cc = np.meshgrid(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            indexing="ij",
        )
        raw_x = cc
        raw_y = (h - 1) - rr
        world_x = (raw_x - self._normalize_cm[0]) / self._normalize_radius
        world_y = (raw_y - self._normalize_cm[1]) / self._normalize_radius
        return np.stack([world_x.ravel(), world_y.ravel()], axis=1)

    def compute_distance_info(self, geometric_queries):
        # compute distance to absorbing and reflecting boundaries
        dist_to_absorbing_boundary = zombie.FloatList()
        dist_to_reflecting_boundary = zombie.FloatList()
        zombie.Utils.compute_dist_to_boundary(self.geometric_queries, self.solve_locations,
                                            dist_to_absorbing_boundary,
                                            dist_to_reflecting_boundary, dim=2)

        # determine solve locations in the valid solve region
        distance_info = [None] * len(self.solve_locations)

        for i in range(len(self.solve_locations)):
            pt = self.solve_locations[i]
            in_valid_solve_region = self._point_in_mask(pt)

            distance_info[i] = (in_valid_solve_region,
                                dist_to_absorbing_boundary[i],
                                dist_to_reflecting_boundary[i])

        return distance_info
    
    def create_sample_points(self):
        """Creates sample points.

        Args:
            None

        Returns:
            np.ndarray: array of sample points.
        """
        sample_points = [None] * len(self.solve_locations)

        for i in range(len(self.solve_locations)):
            pt = self.solve_locations[i]
            normal = np.zeros(2)
            sample_type = zombie.Solvers.SampleType.InDomain
            in_valid_solve_region = self.distance_info[i][0]
            estimation_quantity = zombie.Solvers.EstimationQuantity.Solution\
                                    if in_valid_solve_region else zombie.Solvers.EstimationQuantity.Skip
            pdf = 1.0
            dist_to_absorbing_boundary = self.distance_info[i][1]
            dist_to_reflecting_boundary = self.distance_info[i][2]

            sample_points[i] = zombie.Solvers.SamplePoint(pt, normal, sample_type,
                                                        estimation_quantity, pdf,
                                                        dist_to_absorbing_boundary,
                                                        dist_to_reflecting_boundary,
                                                        dim=2, channels=1)

        return zombie.Solvers.SamplePointList(sample_points, dim=2, channels=1)

    def run_walk_on_stars(self, sample_pts):
        """Runs walk on stars.

        Args:
            None

        Returns:
            np.ndarray: array of sample statistics.
        """

        # load config settings
        epsilon_shell_for_absorbing_boundary = self.solver_config["epsilonShellForAbsorbingBoundary"]
        epsilon_shell_for_reflecting_boundary = self.solver_config["epsilonShellForReflectingBoundary"]
        silhouette_precision = self.solver_config["silhouettePrecision"]
        russian_roulette_threshold = self.solver_config["russianRouletteThreshold"]
        splitting_threshold = self.solver_config["splittingThreshold"]

        n_walks = self.solver_config["nWalks"]
        max_walk_length = self.solver_config["maxWalkLength"]
        steps_before_applying_tikhonov = 0
        steps_before_using_maximal_spheres = max_walk_length

        disable_gradient_control_variates = False
        disable_gradient_antithetic_variates = False
        use_cosine_sampling_for_directional_derivatives = False
        ignore_absorbing_boundary_contribution = self.solver_config["ignoreAbsorbingBoundaryContribution"]
        ignore_reflecting_boundary_contribution = self.solver_config["ignoreReflectingBoundaryContribution"]
        ignore_source_contribution = self.solver_config["ignoreSourceContribution"]
        print_logs = False
        run_single_threaded = False

        # initialize solver and estimate solution
        n_samples = len(sample_pts)
        progress_bar = zombie.Utils.ProgressBar(n_samples)
        report_progress = zombie.Utils.get_report_progress_callback(progress_bar)

        walk_settings = zombie.Solvers.WalkSettings(epsilon_shell_for_absorbing_boundary,
                                                    epsilon_shell_for_reflecting_boundary,
                                                    silhouette_precision,
                                                    russian_roulette_threshold,
                                                    splitting_threshold, max_walk_length,
                                                    steps_before_applying_tikhonov,
                                                    steps_before_using_maximal_spheres,
                                                    False,
                                                    not disable_gradient_control_variates,
                                                    not disable_gradient_antithetic_variates,
                                                    use_cosine_sampling_for_directional_derivatives,
                                                    ignore_absorbing_boundary_contribution,
                                                    ignore_reflecting_boundary_contribution,
                                                    ignore_source_contribution, print_logs)
        n_walks_list = zombie.IntList([n_walks] * n_samples)
        sample_statistics = zombie.Solvers.create_sample_statistics_list(n_samples, dim=2, channels=1)
        walk_on_stars = zombie.Solvers.WalkOnStars(self.geometric_queries, dim=2, channels=1)
        walk_on_stars.solve(self.pde, walk_settings, n_walks_list, sample_pts, sample_statistics,
                            run_single_threaded, report_progress)
        progress_bar.finish()

        return sample_statistics

    def get_solution_from_sample_points(self, sample_statistics):
        solution = np.zeros(len(sample_statistics))

        for i in range(len(sample_statistics)):
            solution[i] = sample_statistics[i].get_estimated_solution()

        return solution

    def get_variance_from_sample_points(self, sample_statistics) -> np.ndarray:
        """Per-grid-point WoSt solution variance (MC sample variance across walks)."""
        variance = np.zeros(len(sample_statistics), dtype=np.float64)
        for i in range(len(sample_statistics)):
            variance[i] = sample_statistics[i].get_estimated_solution_variance()
        return variance

    def build_variance_map(self, sample_statistics=None) -> np.ndarray:
        """Map per-point variance to a 2D grid; stores result in ``self.variance_map``."""
        if sample_statistics is None:
            sample_statistics = self.sample_statistics
        if sample_statistics is None:
            raise ValueError("No sample statistics available; run WoSt first.")
        if self.distance_info is None:
            raise ValueError("distance_info is not set; create grid points first.")

        variance = self.get_variance_from_sample_points(sample_statistics)
        self.variance_map = self.create_grid_values(variance)
        return self.variance_map

    def _savgol_filter_2d(
        self,
        grid_values: np.ndarray,
        window_length: int,
        polyorder: int,
    ) -> np.ndarray:
        """Separable Savitzky-Golay filter; invalid pixels are filled for filtering then restored."""
        valid = np.isfinite(grid_values)
        if not np.any(valid):
            return grid_values.copy()

        window_length = int(window_length)
        if window_length % 2 == 0:
            window_length += 1
        max_window = min(grid_values.shape)
        if window_length > max_window:
            window_length = max_window if max_window % 2 == 1 else max_window - 1
        if window_length <= polyorder:
            return grid_values.copy()

        filled = grid_values.astype(np.float64, copy=True)
        filled[~valid] = np.nanmean(filled[valid])

        smoothed = savgol_filter(filled, window_length, polyorder, axis=0, mode="nearest")
        smoothed = savgol_filter(smoothed, window_length, polyorder, axis=1, mode="nearest")
        smoothed[~valid] = np.nan
        return smoothed

    def _savgol_blend_map(
        self,
        variance_map: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Build a per-pixel Savitzky-Golay blend weight from variance and walk count."""
        cfg = self.output_config or {}
        n_walks = int((self.solver_config or {}).get("nWalks", 4096))
        walk_ref = float(cfg.get("savgolWalkReference", 8192))

        # MC variance ~ 1/N: allow more filtering as walks increase, cap it at low walks.
        global_strength = np.sqrt(n_walks / walk_ref)
        global_strength = np.clip(
            global_strength,
            float(cfg.get("savgolMinGlobalStrength", 0.15)),
            float(cfg.get("savgolMaxGlobalStrength", 0.95)),
        )

        variance = variance_map.astype(np.float64, copy=False)
        v_valid = variance[valid]

        # Local weight: excess over a robust spatial baseline. Unlike min-max, this
        # does not treat uniformly high (few walks) or uniformly low (many walks)
        # variance as a reason to smooth or skip everything.
        var_median = np.nanmedian(v_valid)
        var_mad = np.nanmedian(np.abs(v_valid - var_median))
        mad_scale = max(float(cfg.get("savgolMadScale", 3.0)) * var_mad, 1e-12)

        local = np.zeros_like(variance, dtype=np.float64)
        local[valid] = np.clip((variance[valid] - var_median) / mad_scale, 0.0, 1.0)

        uniform_frac = float(cfg.get("savgolUniformFraction", 0.45))
        blend = global_strength * (uniform_frac + (1.0 - uniform_frac) * local)
        blend = np.clip(blend, 0.0, float(cfg.get("savgolMaxBlend", 0.95)))
        blend[~valid] = 0.0
        return blend

    def _savgol_window_for_walks(self, window_length: int, polyorder: int, grid_shape: tuple[int, int]) -> int:
        """Optionally widen the Savitzky-Golay window at higher walk counts."""
        cfg = self.output_config or {}
        if not cfg.get("savgolScaleWindowWithWalks", True):
            return window_length

        n_walks = int((self.solver_config or {}).get("nWalks", 4096))
        walk_ref = float(cfg.get("savgolWalkReference", 8192))
        walk_ratio = max(n_walks / walk_ref, 1.0)
        extra = int(2 * np.log2(walk_ratio))

        window_length = int(window_length) + extra
        if window_length % 2 == 0:
            window_length += 1

        max_window = min(grid_shape)
        if max_window % 2 == 0:
            max_window -= 1
        window_length = min(window_length, max_window)
        if window_length <= polyorder:
            window_length = polyorder + 3
            if window_length % 2 == 0:
                window_length += 1
        return window_length

    def apply_variance_guided_savgol(
        self,
        grid_values: np.ndarray,
        variance_map: np.ndarray | None = None,
        window_length: int | None = None,
        polyorder: int | None = None,
    ) -> np.ndarray:
        """Denoise a depth grid with Savitzky-Golay, blending by variance and walk count.

        Global smoothing strength grows with ``nWalks`` (where MC estimates are
        trustworthy). Local excess variance targets speckle without flattening
        uniformly noisy low-walk results.
        """
        if variance_map is None:
            variance_map = self.variance_map
        if variance_map is None:
            raise ValueError("No variance map available; run WoSt first.")

        cfg = self.output_config or {}
        window_length = window_length if window_length is not None else cfg.get("savgolWindowLength", 7)
        polyorder = polyorder if polyorder is not None else cfg.get("savgolPolyOrder", 2)

        valid = np.isfinite(grid_values) & np.isfinite(variance_map)
        if not np.any(valid):
            self.denoised_grid_values = grid_values.copy()
            return self.denoised_grid_values

        window_length = self._savgol_window_for_walks(
            window_length, polyorder, grid_values.shape
        )
        smoothed = self._savgol_filter_2d(grid_values, window_length, polyorder)
        blend = self._savgol_blend_map(variance_map, valid)

        out = grid_values.astype(np.float64, copy=True)
        out[valid] = (
            blend[valid] * smoothed[valid]
            + (1.0 - blend[valid]) * grid_values[valid]
        )
        out[~valid] = np.nan

        self.denoised_grid_values = out
        return out
    
    def run_solver(self):
        """Runs the solver. Walk on stars only.

        Args:
            None

        Returns:
            np.ndarray: array of solution.
        """
        # create sample points to estimate solution at
        sample_pts = self.create_sample_points()

        # run walk on stars
        sample_statistics = self.run_walk_on_stars(sample_pts)
        self.sample_statistics = sample_statistics
        self.build_variance_map(sample_statistics)

        # extract solution from sample points
        return self.get_solution_from_sample_points(sample_statistics)

    def create_grid_values(self, values):
        boundary_dist_mask = self.output_config.get("boundaryDistanceMask", 1e-2)\
            if self.output_config else 1e-2

        if self._pixel_aligned_grid():
            # Points were created row-major over image pixels: the reshaped
            # array is already in the image frame, no transpose/flip needed.
            h, w = self.mask.shape
            info = np.asarray(self.distance_info, dtype=np.float64)
            in_region = info[:, 0] > 0.5
            dist = np.minimum(info[:, 1], info[:, 2])
            vals = np.asarray(values, dtype=np.float64)
            flat = np.where(in_region & (dist > boundary_dist_mask), vals, np.nan)
            return flat.reshape(h, w)

        grid_res = self._grid_res()
        grid_values = np.zeros((grid_res, grid_res))

        for i in range(grid_res):
            for j in range(grid_res):
                index = i * grid_res + j
                in_valid_solve_region = self.distance_info[index][0]
                dist_to_boundary = min(self.distance_info[index][1], self.distance_info[index][2])

                if in_valid_solve_region and dist_to_boundary > boundary_dist_mask:
                    grid_values[j][i] = values[index]
                else:
                    grid_values[j][i] = np.nan
        
        grid_values = grid_values[::-1, :]
        return grid_values

    def _gauge_fix_grid_values(self, grid_values: np.ndarray) -> np.ndarray:
        """Remove additive constant and linear tilt from a depth grid.

        Poisson solutions (and source-only BVC convolutions) have gauge freedom:
        an arbitrary plane can appear in the raw values. Per-image min-max then
        turns that spurious tilt into a false left/right brightness gradient.
        """
        out = grid_values.astype(np.float64, copy=True)
        valid = np.isfinite(out)
        if not np.any(valid):
            return out

        rows, cols = np.where(valid)
        fg = out[valid]
        plane_coef, *_ = np.linalg.lstsq(
            np.column_stack([cols, rows, np.ones(len(rows))]),
            fg,
            rcond=None,
        )
        rr, cc = np.mgrid[0 : out.shape[0], 0 : out.shape[1]]
        plane = plane_coef[0] * cc + plane_coef[1] * rr + plane_coef[2]
        out[valid] = fg - plane[valid]
        out[valid] -= out[valid].mean()
        return out

    def _resample_to_output_grid(
        self,
        field: np.ndarray,
        *,
        order: int = 1,
    ) -> np.ndarray:
        """Resample a mask-resolution field onto the WoSt output grid layout."""
        if self._pixel_aligned_grid():
            # Output grid == image frame: no resampling needed.
            return np.asarray(field, dtype=np.float64).copy()

        grid_res = self._grid_res()
        h_src, w_src = field.shape[:2]
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rows = np.arange(grid_res, dtype=np.float64)
        cols = np.arange(grid_res, dtype=np.float64)
        ii, jj = np.meshgrid(rows, cols, indexing="ij")
        world_x = bmin[0] + (ii + 0.5) / grid_res * extent[0]
        world_y = bmin[1] + (jj + 0.5) / grid_res * extent[1]

        raw_x = world_x * self._normalize_radius + self._normalize_cm[0]
        raw_y = world_y * self._normalize_radius + self._normalize_cm[1]
        img_row = (h_src - 1) - raw_y
        img_col = raw_x

        sampled = map_coordinates(
            np.asarray(field, dtype=np.float64),
            [img_row, img_col],
            order=order,
            mode="constant",
            cval=0.0,
        )
        return sampled.T[::-1, :]

    def _solve_grid_component_labels(self) -> np.ndarray:
        """Label WoSt solve regions separated by Neumann pocket walls.

        Pocket voxels are reflecting walls, not independent depth regions, so
        they are excluded (label 0) from component stitching.
        """
        mask_grid = self._resample_to_output_grid(self.mask > 0, order=0) > 0.5
        pocket_binary = getattr(self, "_boundary_pocket_binary", None)
        if pocket_binary is not None and pocket_binary.any():
            pocket_grid = self._resample_to_output_grid(
                pocket_binary.astype(np.uint8), order=0
            ) > 0.5
        else:
            pocket_grid = np.zeros_like(mask_grid, dtype=bool)

        solve_mask = (mask_grid & ~pocket_grid).astype(np.uint8)
        labels = np.zeros(mask_grid.shape, dtype=np.int32)
        if solve_mask.any():
            _, labels = cv2.connectedComponents(solve_mask, connectivity=8)
        return labels

    def _mask_pocket_pixels(self, grid_values: np.ndarray) -> np.ndarray:
        """NaN out solve-grid pixels inside pocket walls.

        Pocket interiors are enclosed by reflecting walls: walks starting there
        are trapped in a tiny Neumann cell and produce meaningless values that
        would otherwise contaminate saved outputs and metrics.
        """
        pocket_binary = getattr(self, "_boundary_pocket_binary", None)
        if pocket_binary is None or not pocket_binary.any():
            return grid_values
        pocket_grid = self._resample_to_output_grid(
            pocket_binary.astype(np.uint8), order=0
        ) > 0.5
        out = np.array(grid_values, dtype=np.float64, copy=True)
        out[pocket_grid] = np.nan
        return out

    def output_grid_to_image_frame(self, grid_values: np.ndarray) -> np.ndarray:
        """Warp a bbox-aligned output grid onto the image pixel frame.

        ``create_grid_values`` grids cover the tight square bounding box of the
        normalized boundary mesh, not the image: with 10% raster padding the
        two frames differ by a ~10% zoom plus offset, so comparing them
        pixel-to-pixel against mask-resolution fields (GT depth, mask) is
        misregistered (measured silhouette IoU ~0.5). This inverts the
        ``create_grid_points`` layout so out[r, c] and mask[r, c] refer to the
        same world point.
        """
        if self._pixel_aligned_grid():
            # Grid already lives in the image frame; just apply the mask.
            out = np.asarray(grid_values, dtype=np.float64)
            return np.where(self.mask > 0, out, np.nan)

        grid_res = self._grid_res()
        h, w = self.mask.shape
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rr, cc = np.meshgrid(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            indexing="ij",
        )
        raw_x = cc
        raw_y = (h - 1) - rr
        world_x = (raw_x - self._normalize_cm[0]) / self._normalize_radius
        world_y = (raw_y - self._normalize_cm[1]) / self._normalize_radius

        # create_grid_values layout: G[N-1-j, i] holds the value at world
        # (bmin_x + i/N * ext_x, bmin_y + j/N * ext_y) (cell corners).
        gi = (world_x - bmin[0]) / extent[0] * grid_res
        gj = (world_y - bmin[1]) / extent[1] * grid_res
        g_row = (grid_res - 1) - gj
        g_col = gi

        valid = np.isfinite(grid_values)
        filled = np.array(grid_values, dtype=np.float64, copy=True)
        if valid.any() and (~valid).any():
            # nearest-fill NaNs so bilinear sampling near the silhouette does
            # not erode valid pixels; validity is warped separately below.
            _, idx = distance_transform_edt(
                ~valid, return_distances=True, return_indices=True
            )
            filled = filled[tuple(idx)]

        sampled = map_coordinates(
            filled, [g_row, g_col], order=1, mode="constant", cval=np.nan
        )
        sampled_valid = map_coordinates(
            valid.astype(np.float64), [g_row, g_col],
            order=0, mode="constant", cval=0.0,
        ) > 0.5
        return np.where(sampled_valid & (self.mask > 0), sampled, np.nan)

    def _component_interior_mask(
        self,
        component_mask: np.ndarray,
        ring_width: int,
    ) -> np.ndarray:
        """Return component pixels at least ``ring_width`` away from its edge."""
        comp = component_mask.astype(np.uint8)
        if ring_width <= 0:
            return component_mask.astype(bool)
        k = 2 * ring_width + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(comp, kernel, iterations=1)
        return eroded.astype(bool)

    def _dct_depth_hint_grid(self) -> np.ndarray:
        """DCT-Poisson depth hint, resampled to WoSt output grid."""
        from photometric_stereo.normals_to_depth.dct_poisson import estimate_height_map

        hint = estimate_height_map(
            self.ground_truth,
            self.mask > 0,
            raw_values=True,
        )
        scale = self._grad_pixel_scale()
        if scale != 1.0:
            hint = hint * scale
        return self._resample_to_output_grid(hint, order=1)

    def apply_component_hint_offsets(
        self,
        grid_values: np.ndarray,
        depth_hint: np.ndarray | None = None,
        *,
        ring_width: int = 2,
        min_ring_samples: int = 8,
    ) -> np.ndarray:
        """Shift component means to a hint using robust ring-median offsets.

        The largest component is anchored (unchanged). All other components get
        one constant additive offset only; no smoothing or spatial blending.
        """
        labels = self._solve_grid_component_labels()
        n_components = int(labels.max())
        if n_components == 0:
            return grid_values.copy()

        if depth_hint is None:
            depth_hint = self._dct_depth_hint_grid()
        hint = np.asarray(depth_hint, dtype=np.float64)

        out = np.array(grid_values, dtype=np.float64, copy=True)
        valid = np.isfinite(out) & (labels > 0) & np.isfinite(hint)
        if not np.any(valid):
            return out

        sizes = np.bincount(labels[valid].ravel(), minlength=n_components + 1)
        anchor_id = int(np.argmax(sizes[1:]) + 1)
        offsets: dict[int, float] = {anchor_id: 0.0}

        # DCT and WoSt can differ by global sign/scale/offset depending on the
        # gradient convention and integration gauge. Keep dct_poisson unchanged,
        # but align the hint to WoSt on the anchor component before stitching.
        anchor_valid = (labels == anchor_id) & valid
        if np.any(anchor_valid):
            h_anchor = hint[anchor_valid]
            z_anchor = out[anchor_valid]

            # Test both sign conventions and keep the one with higher |corr|.
            candidates = (h_anchor, -h_anchor)
            best_idx = 0
            best_score = -np.inf
            for idx, cand in enumerate(candidates):
                if cand.size < 2 or np.std(cand) < 1e-12 or np.std(z_anchor) < 1e-12:
                    score = 0.0
                else:
                    score = abs(float(np.corrcoef(cand, z_anchor)[0, 1]))
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx == 1:
                hint = -hint
                h_anchor = -h_anchor

            # Affine fit hint->WoSt on anchor only: z ≈ a * hint + b
            if h_anchor.size >= 2:
                h_std = float(np.std(h_anchor))
                z_std = float(np.std(z_anchor))
                if h_std > 1e-12 and z_std > 1e-12:
                    a, b = np.polyfit(h_anchor, z_anchor, 1)
                else:
                    a, b = 1.0, float(np.median(z_anchor - h_anchor))
                if np.isfinite(a) and np.isfinite(b) and abs(a) > 1e-12:
                    hint = a * hint + b

        for comp_id in range(1, n_components + 1):
            if comp_id == anchor_id:
                continue

            comp = labels == comp_id
            comp_valid = comp & valid
            if not np.any(comp_valid):
                offsets[comp_id] = 0.0
                continue

            # Sample away from pocket walls when possible; fall back to the full
            # component. Gauge offsets are constant per region, so interior
            # medians are more reliable than boundary rings.
            interior = self._component_interior_mask(comp, ring_width) & comp_valid
            if int(interior.sum()) < min_ring_samples:
                interior = comp_valid

            diff = hint[interior] - out[interior]
            diff = diff[np.isfinite(diff)]
            offset = float(np.median(diff)) if diff.size else 0.0
            out[comp_valid] += offset
            offsets[comp_id] = offset

        self._component_hint_offsets = offsets
        return out

    def save_image_buffer(self, image_file, image_buffer):
        """Saves the image buffer to disk.

        Args:
            None

        Returns:
            None
        """
        # load the output configuration
        colormap = self.output_config["colormap"]
        colormap_min_val = self.output_config["colormapMinVal"]
        colormap_max_val = self.output_config["colormapMaxVal"]
        save_colormapped = self.output_config["saveColormapped"]

        # PIL does not support pfm files, so default to png
        if image_file.endswith(".pfm"):
            image_file = image_file.replace(".pfm", ".png")

        output_directory = os.path.dirname(image_file)
        if output_directory:
            os.makedirs(output_directory, exist_ok=True)

        # save image (min-max normalize valid pixels; MC depths are not in [0, 1])
        valid = np.isfinite(image_buffer)
        if np.any(valid):
            vmin = float(np.nanmin(image_buffer))
            vmax = float(np.nanmax(image_buffer))
            if vmax > vmin:
                image = (image_buffer - vmin) / (vmax - vmin)
            else:
                image = np.zeros_like(image_buffer)
            image = np.where(valid, image, 0.0)
        else:
            image = np.zeros_like(image_buffer)
        output_image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        output_image = Image.fromarray(output_image)
        output_image.save(image_file)

        # save colormapped image
        if save_colormapped:
            if np.any(valid):
                cmap_min = vmin if vmax > vmin else 0.0
                cmap_max = vmax if vmax > vmin else 1.0
            else:
                cmap_min = colormap_min_val
                cmap_max = colormap_max_val
            image = np.clip((image_buffer - cmap_min) / (cmap_max - cmap_min), 0.0, 1.0)
            cmap = plt.get_cmap(colormap)
            colormapped_image = cmap(image, bytes=True)
            colormapped_image = np.clip(colormapped_image[:, :, :3].astype(np.uint8), 0, 255)
            colormapped_image = Image.fromarray(colormapped_image)
            base, ext = os.path.splitext(image_file)
            colormap_file = f"{base}_color{ext}"
            colormapped_image.save(colormap_file)

    def normals_to_depth(self) -> np.ndarray:
        """Converts surface normals to depth map.

        Args:
            None

        Returns:
            np.ndarray: array of depth map.
        """
        depth = np.zeros(shape=(self.normals.shape[0], self.normals.shape[1]), dtype=np.float32)
        return depth

    def _setup_and_run_wost(self) -> np.ndarray:
        """Load boundary geometry, build PDE queries, and run Walk on Stars."""
        self.positions, self.indices, self.bounding_box = self.load_boundary_mesh()
        self.pde = self.setup_pde()
        absorbing_boundary_positions, absorbing_boundary_indices,\
            reflecting_boundary_positions, reflecting_boundary_indices =\
                self.partition_boundary_mesh()
        min_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))
        max_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))

        solve_double_sided = False
        self.geometric_queries, self.sdf_grid_for_absorbing_boundary,\
            self.absorbing_boundary_handler, self.reflecting_boundary_handler =\
                self.setup_geometric_queries(self.bounding_box,
                                        absorbing_boundary_positions, absorbing_boundary_indices,
                                        reflecting_boundary_positions, reflecting_boundary_indices,
                                        min_robin_coeff_values, max_robin_coeff_values,
                                        self.pde.are_robin_conditions_pure_neumann, solve_double_sided)

        self.solve_locations = self.create_grid_points()
        self.distance_info = self.compute_distance_info(self.geometric_queries)
        return self.run_solver()

    def zombie_pipeline(self) -> np.ndarray:
        """Runs the zombie pipeline, similar to the demo.

        Args:
            None

        Returns:
            np.ndarray: array of depth map.
        """
        self._ensure_raster_matches_grid()
        solution = self._setup_and_run_wost()

        refine = getattr(self, "refineBiniBoundary", False)
        mode = getattr(self, "_discontinuity_boundary_mode", "div")
        if refine and mode in ("bini", "aux", "both"):
            grid_values = self.create_grid_values(solution)
            depth_hint = np.where(np.isfinite(grid_values), grid_values, 0.0)
            self._rebuild_boundary_geometry(depth_hint=depth_hint)
            solution = self._setup_and_run_wost()

        # save the solution to disk
        grid_values = self.create_grid_values(solution)
        cfg = self.output_config or {}
        # Optionally NaN out cells enclosed by pocket walls. Off by default:
        # pocket interiors are solved like any other region, even though walks
        # there are confined by the surrounding Neumann walls.
        if bool(cfg.get("maskPocketPixels", False)):
            grid_values = self._mask_pocket_pixels(grid_values)
        # Per-component constant depth shifts toward the DCT hint (stitching).
        if bool(cfg.get("componentOffsetFromHint", False)):
            grid_values = self.apply_component_hint_offsets(
                grid_values,
                ring_width=int(cfg.get("componentOffsetRingWidth", 2)),
                min_ring_samples=int(cfg.get("componentOffsetMinRingSamples", 8)),
            )
            offsets = getattr(self, "_component_hint_offsets", {})
            n_shifted = sum(1 for v in offsets.values() if abs(v) > 1e-6)
            max_offset = max((abs(v) for v in offsets.values()), default=0.0)
            print(
                f"componentOffsetFromHint: {int(self._solve_grid_component_labels().max())} "
                f"components, {n_shifted} shifted, max_offset={max_offset:.6g}"
            )
        # Everything downstream (saved images, meshes, GT checks) works in the
        # image pixel frame; the bbox-aligned grid is an internal artifact.
        # Disable only to inspect the raw solve-grid layout.
        if bool(cfg.get("warpOutputToImageFrame", True)):
            grid_values = self.output_grid_to_image_frame(grid_values)
        self.grid_values = grid_values
        self.save_image_buffer(self.output_config["solutionFileNoSmoothing"], grid_values)
        # Mesh XY uses pixel indices while the solution z is in world units;
        # divide by the world-per-pixel factor so z is in pixel units too and
        # the relief aspect ratio is metric without display rescaling.
        MeshFromSolution(self.object_type).save_mesh(
            depth=grid_values / self._grad_pixel_scale(),
            name="wost_zombie_no_smoothing.ply",
            scale_for_display=bool(cfg.get("meshScaleForDisplay", True)),
            remove_statistical_outliers=bool(
                cfg.get("meshRemoveStatisticalOutliers", False)
            ),
            outlier_nb_neighbors=int(cfg.get("meshOutlierNbNeighbors", 20)),
            outlier_std_ratio=float(cfg.get("meshOutlierStdRatio", 2.0)),
        )
        """
        grid_values = self.apply_variance_guided_savgol(grid_values, self.variance_map)
        solution_file = self.output_config["solutionFile"]
        self.save_image_buffer(solution_file, grid_values)
        MeshFromSolution(self.object_type).save_mesh(depth=grid_values, name="wost_zombie.ply")
        """
        return solution

    def set_solver_config(self, config: dict):
        self.solver_type = "wost" # walk on stars
        self.solver_config = config

    def set_output_config(self, config: dict):
        self.output_config = config


    def _normals_to_gradients(self, normals: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert unit normals to surface gradients in IMAGE coordinates.

        Image coordinate system:
            u = column index, increases RIGHT
            v = row index, increases DOWN
            z = height, increases TOWARD CAMERA

        Normal convention (standard photometric stereo):
            n_x: positive = right
            n_y: positive = up  (OPPOSITE to row direction)
            n_z: positive = toward camera

        Therefore:
            dz/du = -n_x / n_z   (same axis direction)
            dz/dv = +n_y / n_z   (flipped axis: row-down vs world-up)
        """
        n_x = normals[..., 0]
        n_y = normals[..., 1]
        n_z = normals[..., 2]
        # Tikhonov-clamped gradients: replaces the hard ``-n_x / max(n_z, eps)``
        # form with ``-n_x · n_z / (n_z² + eps²)``. Both agree to ~1% inside the
        # foreground (n_z ≈ 1) and both bound the magnitude at the silhouette
        # (n_z → 0), but the Tikhonov form is smooth and bounded everywhere
        # (max value at n_z = ±eps is 1/(2·eps)) instead of having a hard
        # clamp discontinuity. This stabilises the Poisson integration at
        # silhouette pixels where the original `np.maximum` clamp produced
        # large `p, q` plateaus that biased the height map. eps matched to
        # Attempt 28 boundary-fix study.
        eps = 0.1
        denom = n_z * n_z + eps * eps
        # ``n_x / n_z`` is a dimensionless world slope (rise/run in world units),
        # but the Poisson integration runs on the pixel grid, so it must be a
        # per-pixel gradient: dz/dpixel = slope * (world units spanned per pixel).
        # Without this factor the relief is ~1/world_per_pixel too steep (the
        # "stretched toward the camera" artifact). The sign convention below is
        # validated end-to-end against the rasterized ground-truth depth.
        scale = self._grad_pixel_scale()
        p = np.where(mask, scale * n_x * n_z / denom, 0.0)  # dz/du (horizontal)
        q = np.where(mask, -scale * n_y * n_z / denom, 0.0)   # dz/dv (vertical, sign-flipped)
        return p, q

    def _smooth_gradients(
        self, p: np.ndarray, q: np.ndarray, mask: np.ndarray, sigma: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mask-aware Gaussian smoothing of the gradient field before divergence.

        A plain Gaussian would bleed the zeros outside the silhouette into the
        boundary gradients. Instead we smooth ``a * mask`` and divide by the
        smoothed mask (normalized convolution), so only valid gradients are
        averaged and the silhouette edge is respected. Smoothing (p, q) rather
        than the depth keeps the WoSt solve unbiased: it only low-pass-filters
        the source, removing the high-frequency texture that divergence amplifies
        from the normals.
        """
        m = (mask > 0).astype(np.float64)
        wm = gaussian_filter(m, sigma, mode="constant")
        wm_safe = np.where(wm > 1e-8, wm, 1.0)

        def smooth(a: np.ndarray) -> np.ndarray:
            s = gaussian_filter(a * m, sigma, mode="constant")
            return np.where(m > 0, s / wm_safe, 0.0)

        return smooth(p), smooth(q)

    def _grad_pixel_scale(self) -> float:
        """World distance spanned per pixel, used to put gradients in per-pixel units.

        Returns 1.0 when raster world coordinates are unavailable (e.g. the
        DiLiGenT path), which leaves the gradients dimensionless as before.
        """
        world_x = getattr(self, "_world_x", None)
        world_y = getattr(self, "_world_y", None)
        if world_x is None or world_y is None:
            return 1.0
        h, w = self.mask.shape
        sx = (float(np.nanmax(world_x)) - float(np.nanmin(world_x))) / max(w - 1, 1)
        sy = (float(np.nanmax(world_y)) - float(np.nanmin(world_y))) / max(h - 1, 1)
        scale = 0.5 * (sx + sy)
        return scale if scale > 0.0 else 1.0


if __name__ == "__main__":
    # quindrant and fence need angle_x=90.0, angle_y=0.0, angle_z=0.0
    # For disconnected / multi-depth surfaces use discontinuityBoundary="bini",
    # "aux", or "both", optionally with refineBiniBoundary=True for a second
    # WoSt pass that re-cuts pockets from the first-pass depth.
    # object_list = ["camshaftBox.obj", "quindrant.obj", "jewel.obj"]
    #object_list = ["quindrant.obj", "jewel.obj", "camshaftBox.obj", "crown.obj"]
    object_list = ["quindrant.obj"]
    angle_list = {
        "quindrant.obj": (90.0, 0.0, 0.0),
        "fence.obj": (90.0, 0.0, 0.0),
        "jewel.obj": (90.0, 0.0, 0.0),
        "camshaftBox.obj": (0.0, 45.0, 0.0),
        "crown.obj": (0.0, 0.0, 0.0),
    }
    
    grid_res = 512 # minimum is 512, object-dependent 
    for object_type in object_list:
        if angle_list.get(object_type) is not None:
            angle_x, angle_y, angle_z = angle_list[object_type]
        else:
            angle_x, angle_y, angle_z = 0.0, 0.0, 0.0
        solver = SolverZombie.from_obj(
            object_type,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            ignoreDivForBoundary=False,
            raster_res=grid_res,
            gradientSmoothing=0.0,
            discontinuityBoundary="none",
            biniK=2.0,
            biniThreshold=0.35,
            refineBiniBoundary=False,
        )
        #solver.load_custom_mesh("quindrant.obj", angle_x=90.0, angle_y=0.0, angle_z=0.0)
        solver.set_solver_config({
                "nWalks": 65536, #128 by default
                "maxWalkLength": 1024, #1024 by default
                "epsilonShellForAbsorbingBoundary": 1e-6,
                "epsilonShellForReflectingBoundary": 1e-6,
                "silhouettePrecision": 1e-3, #default is 1e-3
                "russianRouletteThreshold": 0.99,
                "splittingThreshold": 1.5,
                "ignoreAbsorbingBoundaryContribution": True,
                "ignoreReflectingBoundaryContribution": False,
                "ignoreSourceContribution": False,
                "terminateWalksAtWalls": True,
                "zeroMeanSourcePerComponent": False,

            })
        solver.set_output_config({
                "solutionFile": f"solutions/{solver.object_type}/wost.pfm",
                "solutionFileNoSmoothing": f"solutions/{solver.object_type}/wost_no_smoothing.pfm",
                "gridRes": grid_res,
                "boundaryDistanceMask": 1e-6, # default is 1e-2
                # Solve at image pixel centers instead of the bbox lattice:
                # no aliasing on thin features, output is already registered
                # to the image frame (warpOutputToImageFrame becomes a no-op).
                "pixelAlignedGrid": False,
                "saveDebug": False,
                "saveColormapped": True,
                "colormap": "turbo",
                "colormapMinVal": 0.0,
                "colormapMaxVal": 1.1,
                "componentOffsetFromHint": False,
                "maskPocketPixels": False,
                "warpOutputToImageFrame": True,
                "meshScaleForDisplay": False,
            })
        sol = solver.zombie_pipeline()
        check_solver(solver, sol)
