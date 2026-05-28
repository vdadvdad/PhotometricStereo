from zombie import Core
from zombie import Solvers
from photometric_stereo.photometric_tools.load_file import LoadFile
import numpy as np

class SolverZombie:
    def __init__(self, object_type: str, n: int):
        loader = LoadFile()
        self.data = loader.load_file(object_type, n)
        self.light_directions = loader.load_light_directions(object_type)
        self.light_intensities = loader.load_light_intensities(object_type)
        self.ground_truth = LoadFile().load_ground_truth_normals(object_type)
        self.mask = LoadFile().load_mask(object_type)
        self.normals = None
        self.albedo = None

    def get_surface_normals(self) -> np.ndarray:
        self.normals = self.ground_truth


    def normals_to_depth(self) -> np.ndarray:
        """Converts surface normals to depth map.

        Args:
            None

        Returns:
            np.ndarray: array of depth map.
        """
        query = Core.GeometricQueries(dim=2)
        pde = Core.PDE_float_2d()
        pde.dirichlet = Core.get_constant_dirichlet_callback(0, dim=3, channels=1)
        pde.are_robin_conditions_pure_neumann = True
        # fix after this
        """
        walk_settings = Solvers.WalkSettings(
            1e-3,   # epsilon_shell_for_absorbing_boundary
            1e-3,   # epsilon_shell_for_reflecting_boundary
            1e-3,   # silhouette_precision
            0.99,   # russian_roulette_threshold
            1.5,    # splitting_threshold
            1000,   # max_walk_length
            100,    # steps_before_applying_tikhonov
            100,    # steps_before_using_maximal_spheres
            True,   # solve_double_sided
            True,   # use_gradient_control_variates
            True,   # use_gradient_antithetic_variates
            False,  # use_cosine_sampling_for_derivatives
            False,  # ignore_absorbing_boundary_contribution
            False,  # ignore_reflecting_boundary_contribution
            False,  # ignore_source_contribution
            True,   # print_logs
        )
        """
        walk_settings = Solvers.WalkSettings(1e-3, 1e-3, 1000, True)
        n_walks_list = Solvers.IntList([1000] * len(self.normals))
        sample_statistics = Solvers.create_sample_statistics_list(len(self.normals), dim=3, channels=1)
        walk_on_stars = Solvers.WalkOnStars(query, dim=3, channels=1)
        walk_on_stars.solve(pde, walk_settings, n_walks_list, sample_statistics, run_single_threaded=True, report_progress=True)
        print(walk_on_stars.sample_statistics)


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
    solver = SolverZombie("bear", 1)
    solver.get_surface_normals()
    solver.normals_to_depth()