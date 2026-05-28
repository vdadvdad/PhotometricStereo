from zombie import Core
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
        depth = Core.PDE_float16_2d()
        print(depth)


if __name__ == "__main__":
    solver = SolverZombie("bear", 1)
    solver.get_surface_normals()
    solver.normals_to_depth()