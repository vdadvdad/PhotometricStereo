from photometric_stereo.photometric_tools.mesh_from_solution import MeshFromSolution
from solver_zombie import SolverZombie
import numpy as np
import zombie
class SolverZombieBVC(SolverZombie):
    def __init__(self, object_type: str, n: int):
        super().__init__(object_type, n)
        self.solver_type = "bvc"
        self.solver_config = {
            "nWalks": 16384, #128 by default
            "maxWalkLength": 1024,
            "epsilonShellForAbsorbingBoundary": 1e-3,
            "epsilonShellForReflectingBoundary": 1e-3,
            "russianRouletteThreshold": 0.99,
            "splittingThreshold": 1.5,
            "ignoreAbsorbingBoundaryContribution": True,
            "ignoreReflectingBoundaryContribution": True,
            "ignoreSourceContribution": False
        }
    
    def create_domain_sampler(self):
        """Uniform sampler over the bear silhouette (mask-aligned dense grid)."""
        solve_region_min = np.asarray(self.geometric_queries.domain_min, dtype=np.float32)
        solve_region_max = np.asarray(self.geometric_queries.domain_max, dtype=np.float32)
        mask_buffer, mask_shape = self._build_bbox_aligned_mask_buffer()
        # Volume must match the indicator grid, not raw image pixel count.
        solve_region_volume = float(
            mask_buffer.sum() / mask_buffer.size
            * (solve_region_max[0] - solve_region_min[0])
            * (solve_region_max[1] - solve_region_min[1])
        )
        if solve_region_volume <= 0:
            raise ValueError("Mask domain volume is zero; check mask.png")

        inside_solve_region = zombie.Utils.get_dense_grid_indicator_callback(
            mask_buffer, mask_shape, solve_region_min, solve_region_max, dim=2)

        return zombie.Samplers.create_uniform_domain_sampler(
            inside_solve_region, solve_region_min, solve_region_max,
            solve_region_volume, dim=2, channels=1)
    
    def create_boundary_sampler(self, positions, indices, geometric_queries, normal_offset_for_boundary, solve_double_sided, dim, channels):
        boundary_sampler = zombie.Samplers.create_uniform_line_segment_boundary_sampler(
                            positions, indices, geometric_queries.inside_bounding_domain,
                            dim=dim, channels=channels)
        
        boundary_sampler.initialize(normal_offset_for_boundary, solve_double_sided)

        return boundary_sampler

    def create_bvc_evaluation_points(self):
        evaluation_points = [None] * len(self.solve_locations)

        for i in range(len(self.solve_locations)):
            pt = self.solve_locations[i]
            normal = np.zeros(2)
            sample_type = zombie.Solvers.SampleType.InDomain
            dist_to_absorbing_boundary = self.distance_info[i][1]
            dist_to_reflecting_boundary = self.distance_info[i][2]

            evaluation_points[i] = zombie.Solvers.BVCEvaluationPoint(pt, normal, sample_type,
                                                                    dist_to_absorbing_boundary,
                                                                    dist_to_reflecting_boundary,
                                                                    dim=2, channels=1)

        return zombie.Solvers.BVCEvaluationPointList(evaluation_points, dim=2, channels=1)
    
    def run_boundary_value_caching(self, evaluation_pts, absorbing_boundary_positions, absorbing_boundary_indices, reflecting_boundary_positions, reflecting_boundary_indices):
        # load config settings for walk on stars
        epsilon_shell_for_absorbing_boundary = self.solver_config["epsilonShellForAbsorbingBoundary"]\
            if "epsilonShellForAbsorbingBoundary" in self.solver_config else 1e-3
        epsilon_shell_for_reflecting_boundary = self.solver_config["epsilonShellForReflectingBoundary"]\
            if "epsilonShellForReflectingBoundary" in self.solver_config else 1e-3
        silhouette_precision = self.solver_config["silhouettePrecision"]\
            if "silhouettePrecision" in self.solver_config else 1e-3
        russian_roulette_threshold = self.solver_config["russianRouletteThreshold"]\
            if "russianRouletteThreshold" in self.solver_config else 0.0
        splitting_threshold = self.solver_config["splittingThreshold"]\
            if "splittingThreshold" in self.solver_config else np.inf
        
        max_walk_length = self.solver_config["maxWalkLength"]\
            if "maxWalkLength" in self.solver_config else 1024
        steps_before_applying_tikhonov = self.solver_config["stepsBeforeApplyingTikhonov"]\
            if "stepsBeforeApplyingTikhonov" in self.solver_config else 0
        steps_before_using_maximal_spheres = self.solver_config["stepsBeforeUsingMaximalSpheres"]\
            if "stepsBeforeUsingMaximalSpheres" in self.solver_config else max_walk_length

        disable_gradient_control_variates = self.solver_config["disableGradientControlVariates"]\
            if "disableGradientControlVariates" in self.solver_config else False
        disable_gradient_antithetic_variates = self.solver_config["disableGradientAntitheticVariates"]\
            if "disableGradientAntitheticVariates" in self.solver_config else False
        use_cosine_sampling_for_directional_derivatives = self.solver_config["useCosineSamplingForDirectionalDerivatives"]\
            if "useCosineSamplingForDirectionalDerivatives" in self.solver_config else False
        ignore_absorbing_boundary_contribution = self.solver_config["ignoreAbsorbingBoundaryContribution"]\
            if "ignoreAbsorbingBoundaryContribution" in self.solver_config else False
        ignore_reflecting_boundary_contribution = self.solver_config["ignoreReflectingBoundaryContribution"]\
            if "ignoreReflectingBoundaryContribution" in self.solver_config else False
        ignore_source_contribution = self.solver_config["ignoreSourceContribution"]\
            if "ignoreSourceContribution" in self.solver_config else False
        print_logs = self.solver_config["printLogs"]\
            if "printLogs" in self.solver_config else False
        run_single_threaded = self.solver_config["runSingleThreaded"]\
            if "runSingleThreaded" in self.solver_config else False

        # load config settings for boundary value caching
        n_walks_for_cached_solution_estimates = self.solver_config["nWalksForCachedSolutionEstimates"]\
            if "nWalksForCachedSolutionEstimates" in self.solver_config else 128
        n_walks_for_cached_gradient_estimates = self.solver_config["nWalksForCachedGradientEstimates"]\
            if "nWalksForCachedGradientEstimates" in self.solver_config else 640
        absorbing_boundary_cache_size = self.solver_config["absorbingBoundaryCacheSize"]\
            if "absorbingBoundaryCacheSize" in self.solver_config else 1024
        reflecting_boundary_cache_size = self.solver_config["reflectingBoundaryCacheSize"]\
            if "reflectingBoundaryCacheSize" in self.solver_config else 1024
        domain_cache_size = self.solver_config["domainCacheSize"]\
            if "domainCacheSize" in self.solver_config else 1024

        use_finite_differences_for_boundary_derivatives = self.solver_config["useFiniteDifferencesForBoundaryDerivatives"]\
            if "useFiniteDifferencesForBoundaryDerivatives" in self.solver_config else False

        robin_coeff_cutoff_for_normal_derivative = self.solver_config["robinCoeffCutoffForNormalDerivative"]\
            if "robinCoeffCutoffForNormalDerivative" in self.solver_config else np.inf
        normal_offset_for_absorbing_boundary = self.solver_config["normalOffsetForAbsorbingBoundary"]\
            if "normalOffsetForAbsorbingBoundary" in self.solver_config else 5.0 * epsilon_shell_for_absorbing_boundary
        normal_offset_for_reflecting_boundary = self.solver_config["normalOffsetForReflectingBoundary"]\
            if "normalOffsetForReflectingBoundary" in self.solver_config else 0.0
        radius_clamp_for_kernels = self.solver_config["radiusClampForKernels"]\
            if "radiusClampForKernels" in self.solver_config else 0.0
        regularization_for_kernels = self.solver_config["regularizationForKernels"]\
            if "regularizationForKernels" in self.solver_config else 0.0

        # initialize boundary samplers
        absorbing_boundary_sampler = self.create_boundary_sampler(
            absorbing_boundary_positions, absorbing_boundary_indices, self.geometric_queries,
            normal_offset_for_absorbing_boundary, False, 2, 1)
        reflecting_boundary_sampler = self.create_boundary_sampler(
            reflecting_boundary_positions, reflecting_boundary_indices, self.geometric_queries,
            normal_offset_for_reflecting_boundary, False, 2, 1)

        # initialize domain sampler
        domain_sampler = self.create_domain_sampler()
        if ignore_source_contribution:
            domain_cache_size = 0
        if ignore_reflecting_boundary_contribution:
            reflecting_boundary_cache_size = 0
        if ignore_absorbing_boundary_contribution:
            absorbing_boundary_cache_size = 0

        total_work = 2 * (absorbing_boundary_cache_size + reflecting_boundary_cache_size) + domain_cache_size
        progress_bar = zombie.Utils.ProgressBar(total_work)
        report_progress = zombie.Utils.get_report_progress_callback(progress_bar)

        boundary_value_caching = zombie.Solvers.BoundaryValueCaching(
            self.geometric_queries, absorbing_boundary_sampler, reflecting_boundary_sampler,
            domain_sampler, dim=2, channels=1)

        # generate boundary and domain samples
        boundary_value_caching.generate_samples(absorbing_boundary_cache_size, reflecting_boundary_cache_size,
                                                domain_cache_size, normal_offset_for_absorbing_boundary,
                                                normal_offset_for_reflecting_boundary, False)

        # compute sample estimates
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
        boundary_value_caching.compute_sample_estimates(self.pde, walk_settings,
                                                        n_walks_for_cached_solution_estimates,
                                                        n_walks_for_cached_gradient_estimates,
                                                        robin_coeff_cutoff_for_normal_derivative,
                                                        use_finite_differences_for_boundary_derivatives,
                                                        run_single_threaded, report_progress)

        # Splat with zero cutoffs so interior points are not skipped; PNG masking
        # handles the silhouette band via boundaryDistanceMask.
        boundary_value_caching.splat(self.pde, radius_clamp_for_kernels,
                                    regularization_for_kernels,
                                    robin_coeff_cutoff_for_normal_derivative,
                                    0.0, 0.0,
                                    evaluation_pts, report_progress)

        progress_bar.finish()

    def get_solution_from_bvc_evaluation_points(self, evaluation_pts):
        solution = np.zeros(len(evaluation_pts))

        for i in range(len(evaluation_pts)):
            solution[i] = evaluation_pts[i].get_estimated_solution()

        return solution
    
    def run_solver(self, absorbing_boundary_positions, absorbing_boundary_indices, reflecting_boundary_positions, reflecting_boundary_indices):
        # create evaluation points to estimate solution at
        evaluation_pts = self.create_bvc_evaluation_points()

        # run boundary value caching
        self.run_boundary_value_caching(evaluation_pts,
                                   absorbing_boundary_positions, absorbing_boundary_indices,
                                   reflecting_boundary_positions, reflecting_boundary_indices)

        # extract solution from evaluation points
        return self.get_solution_from_bvc_evaluation_points(evaluation_pts)

    def _setup_and_run_bvc(self) -> np.ndarray:
        """Load boundary geometry, build PDE queries, and run boundary value caching."""
        self.positions, self.indices, self.bounding_box = self.load_boundary_mesh()
        self.pde = self.setup_pde()
        absorbing_boundary_positions, absorbing_boundary_indices,\
            reflecting_boundary_positions, reflecting_boundary_indices =\
                self.partition_boundary_mesh()
        min_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))
        max_robin_coeff_values = zombie.FloatList([0] * len(reflecting_boundary_indices))

        solve_double_sided = False
        # Handlers must outlive geometric_queries; their BVH backs the distance callbacks.
        self.geometric_queries, self.sdf_grid_for_absorbing_boundary,\
            self.absorbing_boundary_handler, self.reflecting_boundary_handler =\
                self.setup_geometric_queries(self.bounding_box,
                                        absorbing_boundary_positions, absorbing_boundary_indices,
                                        reflecting_boundary_positions, reflecting_boundary_indices,
                                        min_robin_coeff_values, max_robin_coeff_values,
                                        self.pde.are_robin_conditions_pure_neumann, solve_double_sided)

        self.solve_locations = self.create_grid_points()
        self.distance_info = self.compute_distance_info(self.geometric_queries)
        return self.run_solver(absorbing_boundary_positions, absorbing_boundary_indices,
                               reflecting_boundary_positions, reflecting_boundary_indices)

    def set_solver_config(self, config: dict):
        self.solver_type = "bvc"
        self.solver_config = config

    def set_output_config(self, config: dict):
        self.output_config = config

    def bvc_pipeline(self) -> np.ndarray:
        """Runs the BVC pipeline, mirroring the WoSt post-processing path.

        Args:
            None

        Returns:
            np.ndarray: array of depth map.
        """
        self._ensure_raster_matches_grid()
        solution = self._setup_and_run_bvc()

        cfg = self.output_config or {}
        grid_values = self.create_grid_values(solution)
        if bool(cfg.get("maskPocketPixels", False)):
            grid_values = self._mask_pocket_pixels(grid_values)
        # BVC source-only splats retain an additive plane gauge; remove it before
        # display so min-max does not invent a false left/right gradient.
        grid_values = self._gauge_fix_grid_values(grid_values)
        if bool(cfg.get("warpOutputToImageFrame", True)):
            grid_values = self.output_grid_to_image_frame(grid_values)
        self.grid_values = grid_values
        solution_file = cfg["solutionFile"]
        self.save_image_buffer(solution_file, grid_values)
        mesh_mask = np.isfinite(grid_values)
        # Mesh XY uses pixel indices while the solution z is in world units;
        # divide by the world-per-pixel factor so z is in pixel units too and
        # the relief aspect ratio is metric without display rescaling.
        MeshFromSolution(self.object_type).save_mesh(
            depth=grid_values / self._grad_pixel_scale(),
            mask=mesh_mask,
            name="bvc_zombie.ply",
            scale_for_display=bool(cfg.get("meshScaleForDisplay", True)),
        )
        return solution

if __name__ == "__main__":
    from photometric_stereo.examples_and_comparisons.gt_depth_checker import check_solver

    object_list = ["crown.obj"]
    angle_list = {
        "quindrant.obj": (90.0, 0.0, 0.0),
        "fence.obj": (90.0, 0.0, 0.0),
        "jewel.obj": (90.0, 0.0, 0.0),
        "camshaftBox.obj": (0.0, 45.0, 0.0),
        "crown.obj": (0.0, 0.0, 0.0),
    }

    grid_res = 512
    for object_type in object_list:
        if angle_list.get(object_type) is not None:
            angle_x, angle_y, angle_z = angle_list[object_type]
        else:
            angle_x, angle_y, angle_z = 0.0, 0.0, 0.0
        solver = SolverZombieBVC.from_obj(
            object_type,
            angle_x=angle_x,
            angle_y=angle_y,
            angle_z=angle_z,
            ignoreDivForBoundary=False,
            raster_res=grid_res,
            gradientSmoothing=0.0,
            discontinuityBoundary="none",
        )
        solver.set_solver_config({
            "maxWalkLength": 1024,
            "epsilonShellForAbsorbingBoundary": 1e-6,
            "epsilonShellForReflectingBoundary": 1e-6,
            "silhouettePrecision": 1e-3,
            "russianRouletteThreshold": 0.99,
            "splittingThreshold": 1.5,
            "ignoreAbsorbingBoundaryContribution": True,
            # Match WoSt: Neumann boundary walks supply the harmonic complement that
            # source-only free-space splats miss (without this, the raw field is
            # nearly flat and min-max display invents a left/right gradient).
            "ignoreReflectingBoundaryContribution": False,
            "ignoreSourceContribution": False,
            "terminateWalksAtWalls": True,
            "zeroMeanSourcePerComponent": False,
            "nWalksForCachedSolutionEstimates": 128 * 8,
            "nWalksForCachedGradientEstimates": 640 * 8,
            "domainCacheSize": 65536 * 8,
            "absorbingBoundaryCacheSize": 0,
            "reflectingBoundaryCacheSize": 8192 * 8,
            "regularizationForKernels": 0.0,
        })
        solver.set_output_config({
            "solutionFile": f"solutions/{solver.object_type}/bvc.pfm",
            "gridRes": grid_res,
            "boundaryDistanceMask": 1e-6,
            "pixelAlignedGrid": False,
            "saveDebug": False,
            "saveColormapped": True,
            "colormap": "turbo",
            "colormapMinVal": 0.0,
            "colormapMaxVal": 1.1,
            "maskPocketPixels": False,
            "warpOutputToImageFrame": True,
            "meshScaleForDisplay": False,
        })
        sol = solver.bvc_pipeline()
        check_solver(solver, sol)
