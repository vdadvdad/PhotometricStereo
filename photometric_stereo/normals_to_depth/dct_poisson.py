"""
Uses DCT-based Poisson integration (as per http://ubee.enseeiht.fr/photometricstereo/#WLSIntegration)

The Discrete Cosine Transform is used to solve the Poisson equation with
Neumann (zero-gradient) boundary conditions instead of periodic ones.
This avoids the wrap-around artifacts that plague standard FC when the
object doesn't fill the entire image.

Usage in pipeline.py — change only the import:
    from stereo.normals_to_depth_fc import estimate_height_map
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from scipy.fft import dctn, idctn
import matplotlib.pyplot as plt
from photometric_stereo.photometric_tools.load_file import LoadFile


def _normals_to_gradients(normals: NDArray, mask: NDArray) -> tuple[NDArray, NDArray]:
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
#pybindings
#"zombie" library

def _poisson_dct(p: NDArray, q: NDArray) -> NDArray:
    f"""
    Solve the Poisson equation nabla^2 z = div(p, q) with Neumann boundary
    conditions using the Discrete Cosine Transform.

    This is the Simchony, Chellappa & Shao (1990) improvement over
    standard Frankot-Chellappa. Neumann BCs (dz/dn = 0 at boundary)
    avoid the periodic wrap-around artifacts of the DFT-based method.

    Args:
        p: (H, W) horizontal gradient dz/du
        q: (H, W) vertical gradient dz/dv

    Returns:
        z: (H, W) integrated height map (zero-mean)
    """
    H, W = p.shape

    # Divergence via backward finite differences:
    #   div = dp/du + dq/dv
    div = np.zeros_like(p)

    # dp/du: backward difference along columns
    div[:, 0] = p[:, 0]
    div[:, 1:] += p[:, 1:] - p[:, :-1]

    # dq/dv: backward difference along rows
    div[0, :] += q[0, :]
    div[1:, :] += q[1:, :] - q[:-1, :]

    # DCT-II of divergence
    div_dct = dctn(div, type=2, norm="ortho")

    # Eigenvalues of the discrete Laplacian with Neumann BCs
    row_idx = np.arange(H).reshape(H, 1)
    col_idx = np.arange(W).reshape(1, W)
    denom = 2.0 * (np.cos(np.pi * row_idx / H) + np.cos(np.pi * col_idx / W) - 2.0)

    # DC component: set to 1 to avoid division by zero, then zero it out
    denom[0, 0] = 1.0

    z_dct = div_dct / denom
    z_dct[0, 0] = 0.0  # zero-mean solution

    # Inverse DCT-II
    z = idctn(z_dct, type=2, norm="ortho")
    return z


def _remove_tilt(depth: NDArray, mask: NDArray) -> NDArray:
    """Remove linear tilt from depth via least-squares plane fitting.

    The Poisson solution has gauge freedom — it can include arbitrary linear
    tilts (ax + by + c) that don't affect the gradient field.  Subtracting
    the best-fit plane leaves only actual surface relief.
    """
    H, W = depth.shape
    rows, cols = np.where(mask)
    fg_vals = depth[rows, cols]
    finite = np.isfinite(fg_vals)
    if int(finite.sum()) < 3:
        return depth
    A = np.column_stack([cols[finite], rows[finite], np.ones(int(finite.sum()), dtype=np.float64)])
    coeffs, _, _, _ = np.linalg.lstsq(A, fg_vals[finite], rcond=None)
    col_grid, row_grid = np.meshgrid(np.arange(W), np.arange(H))
    plane = coeffs[0] * col_grid + coeffs[1] * row_grid + coeffs[2]
    return depth - plane


def estimate_height_map(
    normal_map: NDArray,
    mask: NDArray | None = None,
    height_divisor: float = 1,
    raw_values: bool = False,
) -> NDArray:
    """
    Drop-in replacement for the original estimate_height_map.
    Same function signature — extra params are accepted for compatibility.
    """
    # Decode uint8 -> float normals [-1, 1]
    if normal_map.dtype == np.uint8:
        if normal_map.shape[2] == 4:
            normals = (normal_map[..., :3].astype(np.float64) / 255.0) * 2.0 - 1.0
        else:
            normals = (normal_map.astype(np.float64) / 255.0) * 2.0 - 1.0
    else:
        normals = normal_map.astype(np.float64)

    # Build foreground mask from n_z
    if mask is None:
        mask = normals[..., 2] > 0.1

    # Normals -> gradients (image coordinates, y-axis flipped)
    p, q = _normals_to_gradients(normals, mask)

    # Poisson integration with Neumann BCs
    depth = _poisson_dct(p, q)

    # Remove linear tilt (gauge freedom artifact)
    depth = _remove_tilt(depth, mask)

    # Zero out background
    depth = np.where(mask, depth, 0.0)

    if raw_values:
        return depth

    # Quantize to uint16
    depth /= height_divisor
    fg = depth[mask]
    d_min, d_max = fg.min(), fg.max()
    depth_norm = (depth - d_min) / max(d_max - d_min, 1e-10)
    depth_u16 = (depth_norm * (2**16 - 1)).clip(0, 2**16 - 1).astype(np.uint16)
    return depth_u16


def integrate_dct(
    normals: NDArray,
    mask: NDArray,
    scale: float = 1.0,
) -> NDArray:
    """DCT Poisson integration (smooth baseline). ``scale`` is accepted for API compatibility."""
    del scale
    return estimate_height_map(normals, mask, raw_values=True)

if __name__ == "__main__":
    normal_map = LoadFile().load_ground_truth_normals("bear", 1)
    mask = LoadFile().load_mask("bear", 1)
    depth = estimate_height_map(normal_map, mask)
    plt.imshow(depth)
    plt.show()