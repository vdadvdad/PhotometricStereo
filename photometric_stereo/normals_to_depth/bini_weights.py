"""
Bilateral discontinuity detection for the zombie (WoSt) pipeline.

Implements the weight functions from Cao et al., "Bilateral Normal Integration"
(ECCV 2022) — used here only to locate depth discontinuities and cut the WoSt
boundary mesh, not to replace the Monte Carlo integrator.

Paper: https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136610545.pdf
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _sigmoid(k: float, x: NDArray) -> NDArray:
    return 1.0 / (1.0 + np.exp(-k * x))


def one_sided_continuity_diffs(
    depth: NDArray,
    nz: NDArray,
    mask: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Discrete one-sided continuity gaps (BiNI Eq. 17).

    Differences are scaled by ``nz`` so gaps are measured along the surface
    normal rather than in raw depth units.
    """
    z = np.where(mask, depth, 0.0)
    nz_m = np.where(mask, nz, 0.0)

    z_right = np.zeros_like(z)
    z_right[:, :-1] = z[:, 1:]
    dup = nz_m * (z - z_right)
    dup[:, -1] = 0.0

    z_left = np.zeros_like(z)
    z_left[:, 1:] = z[:, :-1]
    dun = nz_m * (z - z_left)
    dun[:, 0] = 0.0

    z_down = np.zeros_like(z)
    z_down[:-1, :] = z[1:, :]
    dvp = nz_m * (z - z_down)
    dvp[-1, :] = 0.0

    z_up = np.zeros_like(z)
    z_up[1:, :] = z[:-1, :]
    dvn = nz_m * (z - z_up)
    dvn[0, :] = 0.0

    return dup, dun, dvp, dvn


def bilateral_weights(
    depth: NDArray,
    normals: NDArray,
    mask: NDArray,
    *,
    k: float = 2.0,
) -> tuple[NDArray, NDArray]:
    """Horizontal and vertical bilateral weights in [0, 1] (BiNI Eq. 15/18).

    Weights are neutral (0.5) wherever either one-sided neighbor lies outside
    the mask: with only one side observable, one-sidedness cannot be detected.
    Without this, ``z - 0`` gaps against the zero-filled background mark the
    entire silhouette rim as a discontinuity, fragmenting the WoSt domain.
    """
    nz = normals[..., 2]
    dup, dun, dvp, dvn = one_sided_continuity_diffs(depth, nz, mask)
    wu = _sigmoid(k, dun**2 - dup**2)
    wv = _sigmoid(k, dvn**2 - dvp**2)

    m = mask.astype(bool)
    has_right = np.zeros_like(m)
    has_right[:, :-1] = m[:, 1:]
    has_left = np.zeros_like(m)
    has_left[:, 1:] = m[:, :-1]
    has_down = np.zeros_like(m)
    has_down[:-1, :] = m[1:, :]
    has_up = np.zeros_like(m)
    has_up[1:, :] = m[:-1, :]

    wu = np.where(m & has_left & has_right, wu, 0.5)
    wv = np.where(m & has_up & has_down, wv, 0.5)
    return wu, wv


def discontinuity_score(
    wu: NDArray,
    wv: NDArray,
    mask: NDArray,
) -> NDArray:
    """Per-pixel discontinuity strength in [0, 1].

    Values near 0 indicate smooth (both sides agree, w ≈ 0.5).
    Values near 1 indicate a strong one-sided discontinuity.
    """
    score = np.maximum(np.abs(wu - 0.5), np.abs(wv - 0.5)) * 2.0
    return np.where(mask, score, 0.0)


def pocket_binary(
    score: NDArray,
    mask: NDArray,
    *,
    threshold: float = 0.35,
    dilate: int = 1,
    edge_margin: int = 2,
) -> NDArray:
    """Binary mask of discontinuity pockets for boundary-mesh contour extraction.

    ``edge_margin`` keeps pockets away from the silhouette rim: jumps at the
    silhouette are already isolated by the silhouette wall itself, and the
    depth hint is least reliable there (n_z -> 0 gradient clamping), so rim
    detections are mostly artifacts that fragment the solve domain.
    """
    import cv2

    binary = ((score > threshold) & mask).astype(np.uint8)
    if dilate > 0 and binary.any():
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)
        )
        binary = cv2.dilate(binary, kernel, iterations=1)
        binary &= mask.astype(np.uint8)
    if edge_margin > 0 and binary.any():
        k = 2 * edge_margin + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        interior = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        binary &= interior
    return binary


def estimate_discontinuity_pockets(
    normals: NDArray,
    mask: NDArray,
    *,
    depth: NDArray | None = None,
    k: float = 2.0,
    threshold: float = 0.35,
    dilate: int = 1,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Locate discontinuity pockets from normals and an optional depth hint.

    When ``depth`` is omitted, a fast DCT Poisson estimate supplies the depth
    hint needed for bilateral weighting (BiNI IRLS iteration 1 equivalent).

    Returns
    -------
    pocket_binary, score_map, wu, wv
    """
    if depth is None:
        from photometric_stereo.normals_to_depth.dct_poisson import estimate_height_map

        depth = estimate_height_map(normals, mask, raw_values=True)

    wu, wv = bilateral_weights(depth, normals, mask, k=k)
    score = discontinuity_score(wu, wv, mask)
    pockets = pocket_binary(score, mask, threshold=threshold, dilate=dilate)
    return pockets, score, wu, wv
