import zombie
from photometric_stereo.photometric_tools.load_file import LoadFile
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter
import trimesh
from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution

class SolverZombie:
    def __init__(self, object_type: str, n: int):
        loader = LoadFile()
        self.object_type = object_type
        self.data = loader.load_file(object_type, n)
        self.light_directions = loader.load_light_directions(object_type)
        self.light_intensities = loader.load_light_intensities(object_type)
        self.ground_truth = LoadFile().load_ground_truth_normals(object_type)
        self.mask = LoadFile().load_mask(object_type)
        self.normals = None
        self.albedo = None
        self.geometry = self.get_geometry(object_type)
        self.positions, self.indices, self.bounding_box = None, None, None
        self.pde = None
        self.geometric_queries = None
        self.solve_locations = None
        self.solver_type = None
        self.solver_config = None
        self.output_config = None
        self.sample_statistics = None
        self.variance_map = None
        self.denoised_grid_values = None
        #self.source_value_file = "zombie/demo/model_problems/engine/data/source_value.png"
        self.source_value_file = "source_values.png"
        self.normal_to_grayscale(self.ground_truth)
        self.compute_source_png()
        self.absorbing_boundary_value_file = "empty.png"
        self.reflecting_boundary_value_file = "empty.png"
        self.is_reflecting_boundary_file = "white.png"
    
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

    def compute_source_png(self):
        """Computes the source PNG from the ground truth normals.
        The source is div(p, q), or f (right side) in the PDE.
        Values are offset-encoded to uint8 with a .meta.npz sidecar so signed
        divergence is preserved through load_image_buffer.
        """
        p, q = self._normals_to_gradients(self.ground_truth, self.mask)
        div = self._compute_divergence(p, q)
        self._div_field = div
        self._save_offset_encoded_source(div, self.mask, self.source_value_file)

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
        """Builds a 2D boundary-mesh OBJ from the object's mask PNG.

        Args:
            object_type: name of the object in DiLiGenT-MV.s

        Returns:
            str: path to the generated .obj file.
        """
        img = Image.open(f"DiLiGenT-MV/mvpmsData/{object_type}PNG/view_01/mask.png")
        mask = np.array(img.convert("L"))

        obj_path = f"geometry/{object_type}.obj"
        self._mask_to_obj(mask, obj_path)

        return obj_path

    def signed_area(self, points: np.ndarray) -> float:
        x, y = points[:, 0], points[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    def _mask_to_obj(self, mask: np.ndarray, obj_path: str) -> str:
        binary = (mask > 30).astype(np.uint8)

        # RETR_CCOMP gives a 2-level hierarchy: outer contours and their holes.
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP,
                                                cv2.CHAIN_APPROX_NONE)[-2:]
        if not contours:
            raise ValueError("No foreground contour found in mask")

        h, w = binary.shape
        min_area = 1e-3 * h * w
        hierarchy = hierarchy[0] if hierarchy is not None else None

        loops = []
        for idx, contour in enumerate(contours):
            if cv2.contourArea(contour) < min_area:
                continue

            pts = contour.reshape(-1, 2).astype(np.float64)
            if len(pts) < 3:
                continue

            pts[:, 1] = (h - 1) - pts[:, 1]

            # outer contour (no parent) -> CCW, hole -> CW
            is_hole = hierarchy is not None and hierarchy[idx][3] != -1
            want_ccw = not is_hole
            if (self.signed_area(pts) > 0) != want_ccw:
                pts = pts[::-1]

            loops.append(pts)

        if not loops:
            raise ValueError("No contour above min_area_frac in mask")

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

    def load_custom_mesh(self, file_path: str, object_type: str | None = None) -> np.ndarray:
        """Rasterize a mesh and wire all zombie inputs to that object.

        Updates normals, mask, boundary geometry (.obj contour), and the PDE
        source div(p, q). Must be called before zombie_pipeline / bvc_pipeline
        when not using a DiLiGenT object from __init__.
        """
        from photometric_stereo.examples_and_comparisons.ortho_proj_example import rasterize_stl

        normals, depth, mask, world_x, world_y = rasterize_stl(file_path)
        if object_type is None:
            object_type = os.path.splitext(os.path.basename(file_path))[0]

        self.object_type = object_type
        self.ground_truth = normals
        self.normals = normals
        self.mask = mask
        self._raster_depth = depth
        self._world_x = world_x
        self._world_y = world_y

        obj_path = f"geometry/{object_type}.obj"
        self._mask_to_obj(mask.astype(np.uint8) * 255, obj_path)
        self.geometry = obj_path
        self.compute_source_png()
        return normals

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
        if row < 0.0 or col < 0.0 or row >= h - 1 or col >= w - 1:
            return False
        return bool(self.mask[int(row), int(col)])

    def _build_bbox_aligned_source_buffer(self, div: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resample div(p, q) so dense-grid texels match normalized domain coordinates."""
        h, w = div.shape
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rows = np.arange(h, dtype=np.float64)
        cols = np.arange(w, dtype=np.float64)
        ii, jj = np.meshgrid(rows, cols, indexing="ij")
        world_x = bmin[0] + (ii + 0.5) / h * extent[0]
        world_y = bmin[1] + (jj + 0.5) / w * extent[1]

        raw_x = world_x * self._normalize_radius + self._normalize_cm[0]
        raw_y = world_y * self._normalize_radius + self._normalize_cm[1]
        img_row = (h - 1) - raw_y
        img_col = raw_x

        sampled = map_coordinates(div, [img_row, img_col], order=1, mode="constant", cval=0.0)
        sampled_mask = map_coordinates(
            mask.astype(np.float64), [img_row, img_col], order=0, mode="constant", cval=0.0
        ) > 0.5
        sampled = np.where(sampled_mask, sampled, 0.0)

        image_shape = np.array([h, w], dtype=np.int32)
        return sampled.flatten().astype(np.float32), image_shape

    def _build_bbox_aligned_mask_buffer(self) -> tuple[np.ndarray, np.ndarray]:
        """Resample foreground mask to the bbox-aligned dense grid."""
        h, w = self.mask.shape
        bmin = np.asarray(self.bounding_box[0], dtype=np.float64)
        bmax = np.asarray(self.bounding_box[1], dtype=np.float64)
        extent = bmax - bmin

        rows = np.arange(h, dtype=np.float64)
        cols = np.arange(w, dtype=np.float64)
        ii, jj = np.meshgrid(rows, cols, indexing="ij")
        world_x = bmin[0] + (ii + 0.5) / h * extent[0]
        world_y = bmin[1] + (jj + 0.5) / w * extent[1]

        raw_x = world_x * self._normalize_radius + self._normalize_cm[0]
        raw_y = world_y * self._normalize_radius + self._normalize_cm[1]
        img_row = (h - 1) - raw_y
        img_col = raw_x

        sampled_mask = map_coordinates(
            self.mask.astype(np.float64), [img_row, img_col], order=0, mode="constant", cval=0.0
        ) > 0.5

        image_shape = np.array([h, w], dtype=np.int32)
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
        if hasattr(self, "_div_field"):
            div = self._div_field
        else:
            source_value_buffer, _ = self.load_image_buffer(self.source_value_file)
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
        sdf_grid_resolution = 128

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
        colormap = "turbo"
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
        self.output_config = {
            "solutionFile": f"solutions/{self.object_type}/wost.pfm",
            "solutionFileNoSmoothing": f"solutions/{self.object_type}/wost_no_smoothing.pfm",
            "gridRes": 512,
            "boundaryDistanceMask": 1e-4, # default is 1e-2
            "saveDebug": False,
            "saveColormapped": True,
            "colormap": "turbo",
            "colormapMinVal": 0.0,
            "colormapMaxVal": 1.1
        }
        self.solve_locations = self.create_grid_points()
        self.distance_info = self.compute_distance_info(self.geometric_queries)

        
        solution = self.run_solver()
        
        # save the solution to disk
        grid_values = self.create_grid_values(solution)
        self.save_image_buffer(self.output_config["solutionFileNoSmoothing"], grid_values)
        MeshFromSolution(self.object_type).save_mesh(depth=grid_values, name="wost_zombie_no_smoothing.ply")
        grid_values = self.apply_variance_guided_savgol(grid_values, self.variance_map)
        solution_file = self.output_config["solutionFile"]
        self.save_image_buffer(solution_file, grid_values)
        MeshFromSolution(self.object_type).save_mesh(depth=grid_values, name="wost_zombie.ply")
        return solution

    def set_config(self, config: dict):
        # run the solver
        self.solver_type = "wost" # walk on stars
        self.solver_config = config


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
        p = np.where(mask, -n_x * n_z / denom, 0.0)  # dz/du (horizontal)
        q = np.where(mask, n_y * n_z / denom, 0.0)   # dz/dv (vertical, sign-flipped)
        return p, q


if __name__ == "__main__":
    solver = SolverZombie("pot2", 1)
    solver.load_custom_mesh("quindrant.obj")
    solver.set_config({
            "nWalks": 262144, #128 by default
            "maxWalkLength": 1024,
            "epsilonShellForAbsorbingBoundary": 1e-3,
            "epsilonShellForReflectingBoundary": 1e-3,
            "russianRouletteThreshold": 0.99,
            "splittingThreshold": 1.5,
            "ignoreAbsorbingBoundaryContribution": True,
            "ignoreReflectingBoundaryContribution": False,
            "ignoreSourceContribution": False
        })
    solver.zombie_pipeline()
