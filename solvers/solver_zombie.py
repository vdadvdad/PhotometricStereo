import zombie
from photometric_stereo.photometric_tools.load_file import LoadFile
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.signal import savgol_filter
import trimesh
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution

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
    def from_dilitgen(cls, object_type: str, n: int, gradientSmoothing: float = 0.0) -> "SolverZombie":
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

        solver.normal_to_grayscale(solver.ground_truth)
        solver._div_field = solver.compute_source()
        solver.geometry = solver.get_geometry(object_type)
        return solver
    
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
        """Builds a 2D boundary-mesh OBJ from the foreground mask and div contours."""
        mask = np.where(self.mask > 0, 255, 0).astype(np.uint8)

        obj_path = f"geometry/{object_type}.obj"
        self._mask_to_obj(mask, obj_path, div_field=self._div_field)
        return obj_path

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
        div_field: np.ndarray | None = None,
    ) -> str:
        """Write an OBJ line mesh with mask silhouette loops and div>0.5 region loops."""

        mask_binary = (mask > 0).astype(np.uint8)
        loops = self._contour_loops_from_binary(mask_binary)

        if div_field is not None:
            threshold = getattr(self, "_div_pocket_threshold", 0.5)
            div_binary = ((abs(div_field) > threshold) & (mask_binary > 0)).astype(np.uint8)
            loops.extend(self._contour_loops_from_binary(div_binary))

        if not loops:
            raise ValueError("No contour above min_area_frac in mask or div field")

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
        div_for_boundary = None if ignore_div_for_boundary else self._div_field
        self.geometry = self._mask_to_obj(
            mask.astype(np.uint8) * 255, obj_path, div_field=div_for_boundary
        )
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
        - Source value is a placeholder.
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
        source_value_buffer = self._div_field
        div = source_value_buffer.reshape(self.mask.shape)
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
        pde.robin_coeff = zombie.Core.get_constant_robin_coefficient_callback(0.0, dim=2)
        pde.absorption_coeff = 0.0
        pde.are_robin_conditions_pure_neumann = True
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

        # Pure-Neumann: no Dirichlet segments. WoSt needs silhouette distance (not bbox
        # distance) for star radii. Register the reflecting mesh on the Dirichlet handler
        # for distance queries only; keep ignoreAbsorbingBoundaryContribution=True.
        # The duplicate mesh breaks watertight parity ray tests, so disable those here.
        pure_neumann = len(reflecting_boundary_indices) > 0 and len(absorbing_boundary_indices) == 0
        domain_is_watertight = not pure_neumann

        domain_min = bounding_box[0]
        domain_max = bounding_box[1]
        geometric_queries = zombie.Core.GeometricQueries(domain_is_watertight, domain_min, domain_max, dim=2)

        dist_query_positions = absorbing_boundary_positions
        dist_query_indices = absorbing_boundary_indices
        if pure_neumann:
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
        silhouette_precision = 1e-3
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
        grid_res = self._grid_res()
        boundary_dist_mask = self.output_config.get("boundaryDistanceMask", 1e-2)\
            if self.output_config else 1e-2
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

    def zombie_pipeline(self) -> np.ndarray:
        """Runs the zombie pipeline, similar to the demo.

        Args:
            None

        Returns:
            np.ndarray: array of depth map.
        """
        self._ensure_raster_matches_grid()
        self.positions, self.indices, self.bounding_box = self.load_boundary_mesh() #load and process the .obj file
        self.pde = self.setup_pde()
        # partition the boundary mesh into absorbing and reflecting boundary elements
        absorbing_boundary_positions, absorbing_boundary_indices,\
            reflecting_boundary_positions, reflecting_boundary_indices =\
                self.partition_boundary_mesh()
        min_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))
        max_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))

        # set up the geometric queries for the absorbing and reflecting boundary
        solve_double_sided = False
        # Handlers must outlive geometric_queries; their BVH backs the distance callbacks.
        self.geometric_queries, self.sdf_grid_for_absorbing_boundary,\
            self.absorbing_boundary_handler, self.reflecting_boundary_handler =\
                self.setup_geometric_queries(self.bounding_box,
                                        absorbing_boundary_positions, absorbing_boundary_indices,
                                        reflecting_boundary_positions, reflecting_boundary_indices,
                                        min_robin_coeff_values, max_robin_coeff_values,
                                        self.pde.are_robin_conditions_pure_neumann, solve_double_sided)

        # create solve locations on a grid for this demo
        self.solve_locations = self.create_grid_points()
        self.distance_info = self.compute_distance_info(self.geometric_queries)

        
        solution = self.run_solver()
        
        # save the solution to disk
        grid_values = self.create_grid_values(solution)
        self.save_image_buffer(self.output_config["solutionFileNoSmoothing"], grid_values)
        MeshFromSolution(self.object_type).save_mesh(depth=grid_values, name="wost_zombie_no_smoothing.ply")
        """
        grid_values = self.apply_variance_guided_savgol(grid_values, self.variance_map)
        solution_file = self.output_config["solutionFile"]
        self.save_image_buffer(solution_file, grid_values)
        MeshFromSolution(self.object_type).save_mesh(depth=grid_values, name="wost_zombie.ply")
        """
        return solution

    def set_solver_config(self, config: dict):
        # run the solver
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
    #quindrant and fence needs angle_x=90.0, angle_y=0.0, angle_z=0.0
    grid_res = 512
    solver = SolverZombie.from_obj(
        "quindrant.obj",
        angle_x=90.0,
        angle_y=0.0,
        angle_z=0.0,
        ignoreDivForBoundary=True,
        raster_res=grid_res,
        gradientSmoothing=4.0,
    )
    #solver.load_custom_mesh("quindrant.obj", angle_x=90.0, angle_y=0.0, angle_z=0.0)
    solver.set_solver_config({
            "nWalks": 16384, #128 by default
            "maxWalkLength": 1024,
            "epsilonShellForAbsorbingBoundary": 1e-3,
            "epsilonShellForReflectingBoundary": 1e-3,
            "russianRouletteThreshold": 0.99,
            "splittingThreshold": 1.5,
            "ignoreAbsorbingBoundaryContribution": True,
            "ignoreReflectingBoundaryContribution": False,
            "ignoreSourceContribution": False,
        })
    solver.set_output_config({
            "solutionFile": f"solutions/{solver.object_type}/wost.pfm",
            "solutionFileNoSmoothing": f"solutions/{solver.object_type}/wost_no_smoothing.pfm",
            "gridRes": grid_res,
            "boundaryDistanceMask": 1e-6, # default is 1e-2
            "saveDebug": False,
            "saveColormapped": True,
            "colormap": "turbo",
            "colormapMinVal": 0.0,
            "colormapMaxVal": 1.1
        })
    sol = solver.zombie_pipeline()
    from photometric_stereo.examples_and_comparisons.gt_depth_checker import check_solver
    check_solver(solver, sol)
