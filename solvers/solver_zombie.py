import zombie
from photometric_stereo.photometric_tools.load_file import LoadFile
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import map_coordinates
import trimesh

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
        grid_res = 256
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

        # extract solution from sample points
        return self.get_solution_from_sample_points(sample_statistics)

    def create_grid_values(self, values):
        grid_res = 256
        boundary_dist_mask = 1e-2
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
            "gridRes": 256,
            "boundaryDistanceMask": 1e-2,
            "saveDebug": False,
            "saveColormapped": True,
            "colormap": "turbo",
            "colormapMinVal": 0.0,
            "colormapMaxVal": 1.1
        }
        self.solve_locations = self.create_grid_points()
        self.distance_info = self.compute_distance_info(self.geometric_queries)

        # run the solver
        self.solver_type = "wost" # walk on stars
        self.solver_config = {
            "nWalks": 16384, #128 by default
            "maxWalkLength": 1024,
            "epsilonShellForAbsorbingBoundary": 1e-3,
            "epsilonShellForReflectingBoundary": 1e-3,
            "russianRouletteThreshold": 0.99,
            "splittingThreshold": 1.5,
            "ignoreAbsorbingBoundaryContribution": True,
            "ignoreReflectingBoundaryContribution": False,
            "ignoreSourceContribution": False
        }
        solution = self.run_solver()
        
        # save the solution to disk
        grid_values = self.create_grid_values(solution)
        solution_file = self.output_config["solutionFile"]
        self.save_image_buffer(solution_file, grid_values)
        self.depth_to_trimesh(grid_values)

        return solution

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
        if z_span > 1e-6 and xy_span > 0:
            out = out * (xy_scale * xy_span / z_span)
        out = out - out[mask].mean()
        return np.where(mask, out, np.nan)

    def depth_to_trimesh(
        self,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        scale_for_display: bool = True,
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
        out_path = f"solutions/{self.object_type}/wost.ply"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        t.export(out_path)
        return t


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
    solver.get_surface_normals()
    solver.zombie_pipeline()
