import dct_poisson
import dni_poisson
from load_file import LoadFile
import matplotlib.pyplot as plt
import numpy as np

eps = np.finfo(float).eps # epsilon for avoiding zero division

def integration_comp(normal_map, mask):
    p = -normal_map[..., 0] / (normal_map[..., 2]+eps) #avoid zero devision
    q = normal_map[..., 1] / (normal_map[..., 2]+eps) #avoid zero devision


    dni_depth = dni_poisson.PoissonOperator(np.dstack([p, q]), mask.astype(np.int8)).run()
    dct_depth = dct_poisson.estimate_height_map(normal_map, mask, raw_values=True)
    dni_depth = -dni_depth
    dni_depth = dni_poisson._remove_tilt(dni_depth, mask)
    """
    dni_depth = (dni_depth - np.nanmin(dni_depth)) / (np.nanmax(dni_depth) - np.nanmin(dni_depth) + 1e-12)
    dni_depth[mask] = dni_depth[mask] * 65535
    """
    return dct_depth, dni_depth

if __name__ == "__main__":
    normal_map = LoadFile().load_ground_truth_normals("bear", 1)
    mask = LoadFile().load_mask("bear", 1)
    dct_depth, dni_depth = integration_comp(normal_map, mask)
    diff = dct_depth - dni_depth
    diff[~mask] = np.nan
    diff = diff.clip(-100, 100)
    plt.set_cmap("bwr")
    plt.imshow(diff)
    plt.colorbar()
    plt.title("Difference between DCT and DNI")
    plt.show()