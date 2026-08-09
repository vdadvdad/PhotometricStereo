"""
Grid-free normal->depth integration via Walk on Stars (wosx), done CORRECTLY.

This is the corrected replacement for the earlier `wost_solve.py` / `_rover_wost.py`
attempts, whose surfaces came out stretched / collapsed (corr~0.001). The three root
causes were all in the DOMAIN SETUP, not the PDE math:

  1. the domain was mapped onto the unit square [0,1]^2  -> aspect stretch
  2. the silhouette was replaced by its convex hull        -> concavities/holes filled
  3. source & flux were fed in PIXEL units on a [0,1]^2    -> a factor-(res-1) mismatch
     domain, over-driving the boundary (the corr~0.001 collapse driver)

The fix (this module): build the WoSt domain in NATIVE PIXEL COORDINATES on the TRUE
silhouette contour, so source and flux are consistent and no remap distorts anything.

BVP solved (orthographic, least-squares normal integration):

    Lap z = div(g)   in Omega,     dz/dn = g . n   on dOmega (pure Neumann)

with g = (p, q) the per-pixel depth gradients (world z-units) from `baselines._slopes`.
Pure Neumann needs a gauge + walk-termination mechanism; the DEFAULT is a small screening
term (screened Poisson, self-terminating walks), which empirically beats an interior
Dirichlet anchor (the anchor biases to a ~0.87 corr floor; screening reaches ~0.985 vs the
grid oracle on the bumpy-holey target). The residual screening bias is affine-corrected.

Axis convention (must match the oracle `integrate_masked_poisson`, which couples p
along columns j and q along rows i): WoSt domain axis0 = row i, axis1 = col j. Then the
domain gradient field is g_dom = (dz/di, dz/dj) = (q, p), div = d p/dj + d q/di (the
order is irrelevant to the Laplacian), and the Neumann flux is h = q*n_row + p*n_col.

wosx solves `Lap u = -source`, so `pde.source = -div(g)` (VERIFIED by rung 1, not by
inspection). Coordinates: dmin=[0,0], dmax=[H-1,W-1], grid shape=[H,W]; a point (i,j)
reads grid[i,j] and the polyline lives in pixel (row,col).

Run:
    .venv/bin/python -m poissonDepth.wost_integrate --ladder     # analytic rungs 1-4
    .venv/bin/python -m poissonDepth.wost_integrate --sphere     # rung 5 (needs mesh)
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")

_REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
# reuse the (validated) demo helper functions for the wosx call sequence
sys.path.insert(0, osp.join(_REPO_ROOT, "external/wosx/demo_apps/basic_2d"))

import wosx        # noqa: E402
import demo as D   # noqa: E402


# --------------------------------------------------------------------------- #
# geometry helpers (all in pixel (row, col) coordinates)
# --------------------------------------------------------------------------- #
def _buf(V: np.ndarray) -> np.ndarray:
    """Flatten a dense grid to the float32 row-major buffer wosx expects (i*W+j)."""
    return np.ascontiguousarray(np.asarray(V).ravel(), dtype=np.float32)


def _write_loops_obj(loops: list[np.ndarray]) -> str:
    """Write closed polylines as a 2D OBJ (v x y 0 ; l a b). Returns the temp path."""
    lines: list[str] = []
    off = 0
    for pts in loops:
        for x, y in pts:
            lines.append(f"v {float(x)} {float(y)} 0")
        K = len(pts)
        for k in range(K):
            lines.append(f"l {off + k + 1} {off + (k + 1) % K + 1}")
        off += K
    f = tempfile.NamedTemporaryFile(suffix=".obj", delete=False, mode="w")
    f.write("\n".join(lines) + "\n")
    f.close()
    return f.name


def _circle(cx: float, cy: float, r: float, n: int) -> np.ndarray:
    """A closed circle polyline of n points (row=cx-axis, col=cy-axis)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


# --------------------------------------------------------------------------- #
# core wosx Walk-on-Stars solve, in pixel coordinates
# --------------------------------------------------------------------------- #
def wost_solve(
    shape: tuple[int, int],
    loops: list[np.ndarray],
    solve_locs: np.ndarray,
    *,
    source: np.ndarray,          # value assigned to pde.source  (= -div for integration)
    dirichlet: np.ndarray,       # absorbing-boundary value grid
    robin: np.ndarray,           # reflecting-boundary (Neumann) flux grid  h
    indicator: np.ndarray,       # 1 = reflecting (Neumann), 0 = absorbing (Dirichlet)
    n_walks: int = 400,
    max_walk: int = 2000,
    rr: float = 0.95,
    interp: bool = True,
    pure_neumann: bool = True,
    sigma: float = 0.0,
) -> np.ndarray:
    """Estimate the PDE solution at `solve_locs` (N,2 pixel (row,col)) via wosx WoSt.

    All dense grids are (H, W) and sampled over the exact pixel extents
    dmin=[0,0], dmax=[H-1, W-1]. Returns an (N,) array of solution estimates.
    """
    dim, ch = 2, 1
    ctx = _setup(shape, loops, solve_locs, source=source, dirichlet=dirichlet, robin=robin,
                 indicator=indicator, sigma=sigma, pure_neumann=pure_neumann, interp=interp)
    cfg_s = {
        "nWalks": n_walks, "maxWalkLength": max_walk,
        "russianRouletteThreshold": rr,
        "epsilonShellForAbsorbingBoundary": 1e-3,
        "epsilonShellForReflectingBoundary": 1e-3,
        "silhouettePrecision": 1e-3,
    }
    pts = D.create_sample_points(solve_locs, ctx["dist"], dim, ch)
    stats = D.run_walk_on_stars(cfg_s, pts, ctx["gq"], ctx["pde"], False, dim, ch)
    sol = np.asarray(D.get_solution_from_sample_points(stats, ch), dtype=np.float64).ravel()
    return sol, ctx["n_valid"]


def _setup(shape, loops, solve_locs, *, source, dirichlet, robin, indicator,
           sigma, pure_neumann, interp):
    """Shared wosx setup: load boundary mesh, build the PDE + GeometricQueries (with a
    winding auto-fix). Returns everything both the plain-WoSt and BVC solvers need."""
    dim, ch = 2, 1
    H, W = shape
    dmin = np.array([0.0, 0.0], np.float32)
    dmax = np.array([H - 1, W - 1], np.float32)
    gshape = np.array([H, W], np.int32)

    obj_path = _write_loops_obj(loops)
    pos = wosx.FloatNList(dim=2)
    idx = wosx.IntNList(dim=2)
    wosx.Utils.load_boundary_mesh(obj_path, pos, idx, dim=2)
    os.unlink(obj_path)

    pde = wosx.Core.PDE(dim=dim, channels=ch)
    pde.source = wosx.Utils.get_dense_grid_source_callback(
        _buf(source), gshape, dmin, dmax, interp, dim=dim, channels=ch)
    pde.dirichlet = wosx.Utils.get_dense_grid_dirichlet_callback(
        _buf(dirichlet), gshape, dmin, dmax, interp, dim=dim, channels=ch)
    pde.robin = wosx.Utils.get_dense_grid_robin_callback(
        _buf(robin), gshape, dmin, dmax, interp, dim=dim, channels=ch)
    pde.has_reflecting_boundary_conditions = wosx.Utils.get_dense_grid_indicator_callback(
        _buf(indicator), gshape, dmin, dmax, dim=dim)
    pde.robin_coeff = wosx.Core.get_constant_robin_coefficient_callback(0.0, dim=dim)
    pde.absorption_coeff = float(sigma)   # >0 = screened Poisson (self-terminating walks)
    pde.is_source_constant = False
    pde.are_robin_conditions_pure_neumann = pure_neumann
    pde.are_robin_coeffs_nonnegative = True

    bb = wosx.Utils.compute_bounding_box(pos, True, 1.0, dim=2)
    cfg = {"domainIsWatertight": True, "useSdfForAbsorbingBoundary": False}
    keepalive: list = []   # handlers referenced inside geometric_queries; hold them alive

    def build(curr_idx):
        ap, ai, rp, ri = D.partition_boundary_mesh(
            pde.has_reflecting_boundary_conditions, pos, curr_idx, dim)
        mn = wosx.FloatList([0.0] * len(ri))
        mx = wosx.FloatList([0.0] * len(ri))
        setup = D.setup_geometric_queries(
            cfg, bb, ap, ai, rp, ri, mn, mx, pure_neumann, False, dim)
        keepalive.append(setup)
        gq = setup[0]
        dist = D.compute_distance_info(solve_locs, gq, False, False, dim)
        n_valid = sum(1 for di in dist if di[0])
        return gq, dist, n_valid, ap, ai, rp, ri

    gq, dist, n_valid, ap, ai, rp, ri = build(idx)
    if n_valid < 0.5 * len(solve_locs):      # inside/outside flipped -> fix winding
        wosx.Utils.flip_orientation(idx, dim=2)
        gq, dist, n_valid, ap, ai, rp, ri = build(idx)

    return {"pde": pde, "gq": gq, "dist": dist, "n_valid": n_valid,
            "abs_pos": ap, "abs_idx": ai, "refl_pos": rp, "refl_idx": ri,
            "keepalive": keepalive}


def wost_solve_bvc(
    shape: tuple[int, int],
    loops: list[np.ndarray],
    solve_locs: np.ndarray,
    *,
    source: np.ndarray,
    dirichlet: np.ndarray,
    robin: np.ndarray,
    indicator: np.ndarray,
    sigma: float = 2e-3,
    n_sol: int = 128,       # walks per cached SOLUTION sample
    n_grad: int = 640,      # walks per cached GRADIENT sample
    abs_cache: int = 1024,
    refl_cache: int = 2048,
    dom_cache: int = 2048,
    max_walk: int = 2000,
    rr: float = 0.95,
    interp: bool = True,
    pure_neumann: bool = True,
) -> tuple[np.ndarray, int]:
    """Boundary Value Caching solve. Builds a shared cache of boundary + domain samples
    (cost ~ cache size, NOT #eval points) and splats it to every query pixel via smooth
    kernels -> neighbouring pixels share samples, so per-pixel errors become CORRELATED
    and smooth instead of independent speckle. Same PDE/geometry as `wost_solve`."""
    dim, ch = 2, 1
    ctx = _setup(shape, loops, solve_locs, source=source, dirichlet=dirichlet, robin=robin,
                 indicator=indicator, sigma=sigma, pure_neumann=pure_neumann, interp=interp)
    if len(ctx["abs_idx"]) == 0:      # pure screening -> no absorbing boundary to cache
        abs_cache = 0
    eval_pts = D.create_bvc_evaluation_points(solve_locs, ctx["dist"], dim, ch)
    cfg = {
        "maxWalkLength": max_walk, "russianRouletteThreshold": rr,
        "epsilonShellForAbsorbingBoundary": 1e-3, "epsilonShellForReflectingBoundary": 1e-3,
        "silhouettePrecision": 1e-3,
        "nWalksForCachedSolutionEstimates": n_sol,
        "nWalksForCachedGradientEstimates": n_grad,
        "absorbingBoundaryCacheSize": abs_cache,
        "reflectingBoundaryCacheSize": refl_cache,
        "domainCacheSize": dom_cache,
    }
    D.run_boundary_value_caching(
        cfg, eval_pts, ctx["abs_pos"], ctx["abs_idx"], ctx["refl_pos"], ctx["refl_idx"],
        ctx["gq"], ctx["pde"], False, dim, ch)
    sol = np.asarray(D.get_solution_from_bvc_evaluation_points(eval_pts, ch),
                     dtype=np.float64).ravel()
    return sol, ctx["n_valid"]


# --------------------------------------------------------------------------- #
# sanity ladder (dependency-ordered; each rung isolates one failure mode)
# --------------------------------------------------------------------------- #
def rung1_constant_source_disk(res: int = 128, n_walks: int = 600) -> bool:
    """Constant-source disk, Dirichlet z=0 on the circle.  Pins source SIGN & SCALE.

    Analytic: Lap u = c in a disk radius R (u=0 on boundary) => u(0) = -c R^2 / 4.
    wosx solves Lap u = -source, so with pde.source = S (const), c = -S and
    u(center) = S R^2 / 4.  Choose S = 4  =>  u(center) must read R^2 (in PIXELS).
    """
    H = W = res
    cx = cy = (res - 1) / 2.0
    R = 0.40 * (res - 1)
    S = 4.0

    circle = _circle(cx, cy, R, max(64, int(2 * np.pi * R / 2)))
    loops = [circle]
    source = np.full((H, W), S, np.float64)
    dirichlet = np.zeros((H, W), np.float64)
    robin = np.zeros((H, W), np.float64)
    indicator = np.zeros((H, W), np.float64)   # all absorbing (Dirichlet)

    # solve at the center and a few interior radii
    locs = np.array([[cx, cy]], np.float64)
    sol, nv = wost_solve(
        (H, W), loops, locs, source=source, dirichlet=dirichlet, robin=robin,
        indicator=indicator, n_walks=n_walks, pure_neumann=False)
    u0 = float(sol[0])
    expected = R * R
    rel = abs(u0 - expected) / expected
    print(f"  rung1 constant-source disk: u(center)={u0:.2f}  expected R^2={expected:.2f}"
          f"  rel_err={rel*100:.1f}%  (valid={nv})")
    return rel < 0.05


def rung2_linear_dirichlet_ramp(res: int = 128, n_walks: int = 1500) -> bool:
    """Zero source, linear Dirichlet ramp on the circle.  Pins the AXIS convention.

    Harmonic extension of g_D = a*row + b*col + c is exactly a*row + b*col + c, so the
    interior solution equals the ramp directly (no gauge freedom). A row/col AXIS SWAP
    would instead give corr = 2ab/(a^2+b^2) = -0.72 for (a,b)=(0.7,-0.3) -- i.e. a
    catastrophic sign, easily told apart from MC noise. Gate on corr + RMS, not max|err|.
    """
    H = W = res
    cx = cy = (res - 1) / 2.0
    R = 0.40 * (res - 1)
    a, b, c = 0.7, -0.3, 5.0

    def ramp(ii, jj):
        return a * ii + b * jj + c

    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    circle = _circle(cx, cy, R, max(64, int(2 * np.pi * R / 2)))
    source = np.zeros((H, W), np.float64)
    dirichlet = ramp(ii, jj).astype(np.float64)
    robin = np.zeros((H, W), np.float64)
    indicator = np.zeros((H, W), np.float64)

    # interior sample points on a small grid inside the disk
    rr_ = 0.6 * R
    pts = []
    for i in np.linspace(cx - rr_, cx + rr_, 7):
        for j in np.linspace(cy - rr_, cy + rr_, 7):
            if (i - cx) ** 2 + (j - cy) ** 2 < rr_ ** 2:
                pts.append([i, j])
    locs = np.array(pts, np.float64)
    sol, nv = wost_solve(
        (H, W), [circle], locs, source=source, dirichlet=dirichlet, robin=robin,
        indicator=indicator, n_walks=n_walks, pure_neumann=False)
    truth = ramp(locs[:, 0], locs[:, 1])
    corr = float(np.corrcoef(sol, truth)[0, 1])
    rng = truth.max() - truth.min()
    rms_rel = float(np.sqrt(np.mean((sol - truth) ** 2)) / rng)
    max_rel = float(np.max(np.abs(sol - truth)) / rng)
    print(f"  rung2 linear ramp: corr={corr:.4f}  RMS-rel={rms_rel*100:.1f}%"
          f"  max-rel={max_rel*100:.1f}%  (valid={nv}/{len(locs)})  "
          f"[axis-swap would give corr=-0.72]")
    # 0.995 cleanly separates the correct axis (corr~1) from a swap (corr=-0.72) or any
    # degenerate mapping (<0.9); the residual gap to 1.0 is MC noise on 25 points.
    return corr > 0.995 and rms_rel < 0.03


def rung3_pure_neumann_plane(res: int = 128, n_walks: int = 1500) -> bool:
    """Pure-Neumann plane + interior Dirichlet anchor, zero source.  Pins FLUX + ANCHOR.

    True field z = a*row + b*col (+const gauge). g_dom = (dz/di, dz/dj) = (a, b),
    source = 0, flux h = g_dom . n_out on the outer circle. One small Dirichlet anchor.
    Accept after affine (gauge) alignment.
    """
    H = W = res
    cx = cy = (res - 1) / 2.0
    R = 0.42 * (res - 1)
    a, b = 0.5, -0.2

    # outer circle (reflecting/Neumann) + interior anchor circle (absorbing/Dirichlet)
    anchor_r = 0.05 * (res - 1)
    ax, ay = cx, cy
    outer = _circle(cx, cy, R, max(96, int(2 * np.pi * R / 2)))
    anchor = _circle(ax, ay, anchor_r, 24)
    loops = [outer, anchor]

    source = np.zeros((H, W), np.float64)
    dirichlet = np.zeros((H, W), np.float64)     # anchor value 0

    # flux grid h = a*n_row + b*n_col evaluated at boundary pixels; the callback only
    # needs it near the outer circle, so fill the whole grid with the analytic h(x)
    # for a circle: outward normal at (i,j) ~ ((i-cx),(j-cy))/R.
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    nrm = np.hypot(ii - cx, jj - cy) + 1e-9
    n_row = (ii - cx) / nrm
    n_col = (jj - cy) / nrm
    robin = (a * n_row + b * n_col).astype(np.float64)

    # indicator: 1 (reflecting) everywhere except a neighborhood of the anchor
    d_anchor = np.hypot(ii - ax, jj - ay)
    indicator = (d_anchor > anchor_r * 2).astype(np.float64)

    # interior sample points (exclude anchor neighborhood)
    pts = []
    rr_ = 0.7 * R
    for i in np.linspace(cx - rr_, cx + rr_, 9):
        for j in np.linspace(cy - rr_, cy + rr_, 9):
            if (i - cx) ** 2 + (j - cy) ** 2 < rr_ ** 2 and np.hypot(i - ax, j - ay) > anchor_r * 2.0:
                pts.append([i, j])
    locs = np.array(pts, np.float64)
    sol, nv = wost_solve(
        (H, W), loops, locs, source=source, dirichlet=dirichlet, robin=robin,
        indicator=indicator, n_walks=n_walks, pure_neumann=True)

    truth = a * locs[:, 0] + b * locs[:, 1]
    # affine (gauge) align: WoSt is up to a constant here
    A = np.column_stack([sol, np.ones_like(sol)])
    (s, o), *_ = np.linalg.lstsq(A, truth, rcond=None)
    aligned = s * sol + o
    corr = float(np.corrcoef(sol, truth)[0, 1])
    rel = float(np.sqrt(np.mean((aligned - truth) ** 2)) / (truth.max() - truth.min()))
    print(f"  rung3 pure-Neumann plane: corr={corr:.4f}  affine-relRMSE={rel*100:.1f}%"
          f"  scale={s:.3f}  (valid={nv}/{len(locs)})")
    return corr > 0.98 and rel < 0.06


def rung4_gaussian_bump(res: int = 128, n_walks: int = 4000) -> bool:
    """Smooth Gaussian bump on a disk (bounded g, spatially varying source AND flux).
    The real 'source + flux together' gate. Checked vs the closed-form field AND vs the
    grid oracle `integrate_masked_poisson` (fed synthesized normals of the same field).

    This is a NOISE-LIMITED EQUIVALENCE test: WoSt converges to the grid/analytic answer
    as 1/sqrt(n_walks) (measured this session: corr = 0.90 / 0.97 / 0.99 at n_walks =
    300 / 1200 / 4800, with corr-vs-oracle tracking corr-vs-analytic at every level).
    So the gate is 'converged agreement with the oracle', run at high walk count.
    """
    from poissonDepth.baselines import integrate_masked_poisson

    H = W = res
    cx = cy = (res - 1) / 2.0
    R = 0.40 * (res - 1)
    sig = 0.5 * R
    A = 200.0

    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rho = np.hypot(ii - cx, jj - cy)
    f = np.exp(-(rho ** 2) / (2 * sig ** 2))
    z_true = A * f                                        # closed-form height
    q_row = -A * f * (ii - cx) / sig ** 2                 # dz/di
    p_col = -A * f * (jj - cy) / sig ** 2                 # dz/dj
    div = A * f * (rho ** 2 - 2 * sig ** 2) / sig ** 4    # Lap z (analytic)
    h = -A * f * rho / sig ** 2                           # g.n on a radial boundary

    mask = rho < R
    anchor_off = 0.5 * R
    ax, ay = cx + anchor_off, cy
    anchor_r = 0.05 * (res - 1)

    outer = _circle(cx, cy, R, max(96, int(np.pi * R)))
    anchor = _circle(ax, ay, anchor_r, 24)
    loops = [outer, anchor]

    source = np.where(mask, -div, 0.0)                   # pde.source = -div
    dirichlet = np.zeros((H, W))
    d_anchor = np.hypot(ii - ax, jj - ay)
    indicator = (d_anchor > anchor_r * 2).astype(np.float64)

    keep = mask & (d_anchor > anchor_r * 2.0) & (rho < 0.9 * R)
    ys, xs = np.where(keep)
    locs = np.stack([ys, xs], 1).astype(np.float64)
    sol, nv = wost_solve(
        (H, W), loops, locs, source=source, dirichlet=dirichlet, robin=h,
        indicator=indicator, n_walks=n_walks, pure_neumann=True)

    truth = z_true[ys, xs]
    A_ = np.column_stack([sol, np.ones_like(sol)]); (s, o), *_ = np.linalg.lstsq(A_, truth, rcond=None)
    corr = float(np.corrcoef(sol, truth)[0, 1])
    rel = float(np.sqrt(np.mean((s * sol + o - truth) ** 2)) / (truth.max() - truth.min()))

    # grid oracle on the SAME field: synth normals (-p_col, q_row, 1) reproduce these slopes
    n = np.dstack([-p_col, q_row, np.ones_like(p_col)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    grid = integrate_masked_poisson(n, mask, scale=1.0)
    g = grid[ys, xs]
    corr_grid = float(np.corrcoef(sol, g)[0, 1])
    print(f"  rung4 gaussian bump: vs analytic corr={corr:.4f} affine-relRMSE={rel*100:.1f}%"
          f" | vs grid-oracle corr={corr_grid:.4f}  (valid={nv}/{len(locs)})")
    return corr > 0.985 and corr_grid > 0.985 and rel < 0.05


# --------------------------------------------------------------------------- #
# the real integrator: normal field + silhouette mask -> depth, grid-free
# --------------------------------------------------------------------------- #
def _clean_loop(c: np.ndarray) -> np.ndarray:
    """Dedupe consecutive/closing points of a marching-squares contour (row,col)."""
    if len(c) > 1 and np.allclose(c[0], c[-1]):
        c = c[:-1]
    keep = np.ones(len(c), bool)
    for k in range(1, len(c)):
        if np.allclose(c[k], c[k - 1]):
            keep[k] = False
    return c[keep]


def _signed_area(c: np.ndarray) -> float:
    """Shoelace signed area (>0 = CCW) of a closed polyline (row, col)."""
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _orient(c: np.ndarray, ccw: bool) -> np.ndarray:
    """Return the loop wound CCW (ccw=True) or CW (ccw=False)."""
    return c if (_signed_area(c) > 0) == ccw else c[::-1]


def integrate_wost(
    normals: np.ndarray,
    mask: np.ndarray,
    scale: float,
    *,
    n_walks: int = 256,
    max_walk: int = 2000,
    anchor_r: float | None = None,
    subsample: int = 1,
    sigma: float = 2e-3,
    bvc: bool = False,
    bvc_kw: dict | None = None,
) -> np.ndarray:
    """Grid-free normal->depth via WoSt on the TRUE silhouette, in pixel coords.

    Returns an (H, W) depth map (NaN outside the mask). Same gradient convention and
    clamps as `integrate_masked_poisson`, so both solve the same discrete BVP and WoSt
    reproduces the grid solution in the interior.

    Gauge/termination: ``sigma`` selects the mechanism. ``sigma > 0`` (DEFAULT) solves the
    SCREENED Poisson (Lap - sigma) z = div(g) -- walks self-terminate via absorption, no
    interior hole. ``sigma == 0`` uses a small interior Dirichlet anchor instead. Measured
    on the bumpy-holey target: screening (sigma=2e-3) reaches corr 0.985 / relRMSE 3.0% vs
    the oracle and keeps climbing with walks, while the anchor BIASES to a ~0.87 floor -- so
    screening is the recommended mode. The small screening bias is affine-corrected downstream.
    """
    from scipy import ndimage
    from skimage import measure
    from poissonDepth.baselines import _slopes

    H, W = mask.shape
    p_col, q_row = _slopes(normals, scale)          # p=dZ/dj (cols), q=dZ/di (rows)

    # CRITICAL: extrapolate the gradient field OUTWARD past the mask (nearest interior
    # value). Every quantity wosx samples at the sub-pixel silhouette -- the divergence
    # source and the Neumann flux -- would otherwise mix interior values with the exterior
    # ZEROS under bilinear interpolation, halving/nulling the boundary data (this was the
    # sphere sign-flip + amplitude bug). Filling outward makes the whole boundary band read
    # clean interior data.
    inds = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    p_ext = np.where(mask, p_col, p_col[tuple(inds)])
    q_ext = np.where(mask, q_row, q_row[tuple(inds)])

    # divergence (central differences on the EXTRAPOLATED field -> no boundary-ring spike)
    div = np.zeros((H, W))
    div[:, 1:-1] += 0.5 * (p_ext[:, 2:] - p_ext[:, :-2])
    div[1:-1, :] += 0.5 * (q_ext[2:, :] - q_ext[:-2, :])

    # outward normal from the signed-distance gradient; flux h = q*n_row + p*n_col
    sdf = ndimage.distance_transform_edt(mask)
    gr, gc = np.gradient(sdf)
    nn = np.hypot(gr, gc) + 1e-9
    n_row, n_col = -gr / nn, -gc / nn
    h = q_ext * n_row + p_ext * n_col               # extrapolated gradients -> clean at bdry

    # true silhouette contours (outer + every hole rim), oriented so the OUTER loop is CCW
    # and holes are CW (opposite) -- wosx needs consistent inside/outside orientation.
    raw = [_clean_loop(c) for c in measure.find_contours(mask.astype(float), 0.5)]
    raw = [L for L in raw if len(L) >= 8]
    if raw:
        outer_i = int(np.argmax([abs(_signed_area(L)) for L in raw]))
        loops = [_orient(L, ccw=(k == outer_i)) for k, L in enumerate(raw)]
    else:
        loops = []

    if sigma > 0.0:
        # screened Poisson: whole silhouette reflecting (Neumann), walks self-terminate via
        # the absorption term -- no interior anchor. Robust for balanced-flux / dome-like fields.
        indicator = np.ones((H, W), np.float64)
        solve_mask = mask.copy()
        dirichlet = np.zeros((H, W))
    else:
        # pure Neumann: gauge + termination via a small interior Dirichlet anchor (a CW hole)
        # at the deepest interior point. Good for source-rich fields (bumps).
        if anchor_r is None:
            anchor_r = max(3.0, 0.03 * np.hypot(H, W))
        ai, aj = np.unravel_index(int(np.argmax(sdf)), sdf.shape)
        d_anchor = np.hypot(np.arange(H)[:, None] - ai, np.arange(W)[None, :] - aj)
        indicator = (d_anchor > anchor_r * 2).astype(np.float64)
        loops.append(_orient(_circle(ai, aj, anchor_r, 24), ccw=False))
        solve_mask = mask & (d_anchor > anchor_r * 1.5)
        dirichlet = np.zeros((H, W))

    ys, xs = np.where(solve_mask)
    if subsample > 1:
        ys, xs = ys[::subsample], xs[::subsample]
    locs = np.stack([ys, xs], 1).astype(np.float64)

    # source = -div (wosx solves Lap u = -source); div is smooth across the boundary now,
    # so no need to zero outside -- walks only ever sample it inside the domain anyway.
    if bvc:
        sol, nv = wost_solve_bvc(
            (H, W), loops, locs, source=-div, dirichlet=dirichlet, robin=h,
            indicator=indicator, sigma=sigma, max_walk=max_walk, **(bvc_kw or {}))
    else:
        sol, nv = wost_solve(
            (H, W), loops, locs, source=-div, dirichlet=dirichlet, robin=h,
            indicator=indicator, n_walks=n_walks, max_walk=max_walk, sigma=sigma,
            pure_neumann=True)

    depth = np.full((H, W), np.nan)
    depth[ys, xs] = sol
    return depth


def validate_sphere_wost(res: int = 128, n_walks: int = 256, subsample: int = 1) -> bool:
    """Rung 5: orthographic sphere. Interior WoSt vs the masked-CG oracle and vs the
    closed-form depth sqrt(1-r^2). Acceptance = interior corr>0.99 vs oracle."""
    import tempfile as _tf
    import trimesh
    from poissonDepth.meshToDepth.orthographic_proj import rasterize_orthographic
    from poissonDepth.baselines import integrate_masked_poisson
    from poissonDepth.main import align_depth, metrics

    print(f"\n=== SPHERE (WoSt) {res}x{res}  n_walks={n_walks} ===")
    sphere = trimesh.primitives.Sphere(radius=1.0, subdivisions=5)
    with _tf.NamedTemporaryFile(suffix=".ply", delete=False) as f:
        sphere.export(f.name)
        render = rasterize_orthographic(f.name, height=res, width=res)
    os.unlink(f.name)

    H, W = render.depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - render.intrinsics.cx) / render.intrinsics.scale
    y = -(v - render.intrinsics.cy) / render.intrinsics.scale
    r2 = x * x + y * y
    interior = (r2 < 0.81) & render.mask
    z_true = np.sqrt(np.clip(1.0 - r2, 0.0, None))

    import time
    t0 = time.time()
    wost = integrate_wost(render.normals, render.mask, render.intrinsics.scale,
                          n_walks=n_walks, subsample=subsample)
    dt = time.time() - t0
    grid = integrate_masked_poisson(render.normals, render.mask, render.intrinsics.scale)

    valid = interior & np.isfinite(wost) & np.isfinite(grid)
    # Both WoSt and the grid oracle recover depth only up to sign+offset; align BOTH to
    # the analytic truth (align_depth), then compare in that common gauge. (The raw
    # masked-CG solve carries a sign flip vs true depth -- the known repo 'smell'.)
    wa, wflip = align_depth(wost, z_true, valid)
    ga, gflip = align_depth(grid, z_true, valid)
    w, g, t = wa[valid], ga[valid], z_true[valid]
    corr_oracle = float(np.corrcoef(w, g)[0, 1])
    rel_oracle = float(np.sqrt(np.mean((w - g) ** 2)) / (g.max() - g.min()))
    corr_grid_analytic = float(np.corrcoef(g, t)[0, 1])
    m = metrics(wa, z_true, valid)
    print(f"  solve {int(valid.sum())} interior pts in {dt:.1f}s")
    print(f"  (raw-sign flips: WoSt={wflip}, oracle={gflip};  "
          f"oracle-vs-analytic corr={corr_grid_analytic:.4f})")
    print(f"  WoSt vs masked-CG oracle (aligned): corr={corr_oracle:.4f}  "
          f"relRMSE={rel_oracle*100:.1f}%")
    print(f"  WoSt vs analytic sqrt(1-r2): corr={m['corr']:.4f}  "
          f"affine-relRMSE={m['rel_rmse_affine']*100:.1f}%")
    ok = corr_oracle > 0.99 and not wflip
    print("  RESULT:", "PASS" if ok else "FAIL", "(interior corr>0.99 vs oracle, no WoSt sign flip)")
    return ok


# --------------------------------------------------------------------------- #
# bounded-slope synthetic: bumpy heightfield with many holes (the target surface
# type; smooth relief -> WoSt-friendly, intricate hole boundary -> the value case)
# --------------------------------------------------------------------------- #
def _normals_from_heightfield(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Camera-frame normals of a heightfield z(i,j) in the convention `_slopes` inverts:
    p_col = -nx/nz = dz/dj, q_row = ny/nz = dz/di  ->  n ~ (-dz/dj, dz/di, 1)."""
    H, W = z.shape
    dz_dj = np.zeros_like(z, float)
    dz_di = np.zeros_like(z, float)
    dz_dj[:, 1:-1] = 0.5 * (z[:, 2:] - z[:, :-2])
    dz_di[1:-1, :] = 0.5 * (z[2:, :] - z[:-2, :])
    n = np.dstack([-dz_dj, dz_di, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[~mask] = np.array([0.0, 0.0, 1.0])
    return n


def make_bumpy_holey(res: int = 160, n_bumps: int = 14, n_holes: int = 28,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth bumpy heightfield (sum of Gaussians -> bounded slopes) on a disk with many
    punched holes (intricate boundary). Returns (z, mask); mask is one connected piece."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    H = W = res
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    z = np.zeros((H, W))
    for _ in range(n_bumps):
        ci, cj = rng.uniform(0.18, 0.82, 2) * res
        amp = rng.uniform(-1, 1) * 18.0
        sg = rng.uniform(0.07, 0.15) * res
        z += amp * np.exp(-((ii - ci) ** 2 + (jj - cj) ** 2) / (2 * sg ** 2))

    cx = cy = (res - 1) / 2.0
    mask = np.hypot(ii - cx, jj - cy) < 0.45 * (res - 1)
    for _ in range(n_holes):
        hi, hj = rng.uniform(0.18, 0.82, 2) * res
        hr = rng.uniform(0.028, 0.055) * res
        mask &= np.hypot(ii - hi, jj - hj) > hr
    # keep only the largest connected component (drop stray islands from overlapping holes)
    lbl, k = ndimage.label(mask)
    if k > 1:
        sizes = ndimage.sum(np.ones_like(mask), lbl, range(1, k + 1))
        mask = lbl == (int(np.argmax(sizes)) + 1)
    return z, mask


def validate_synthetic(name: str, z: np.ndarray, mask: np.ndarray, *,
                       n_walks: int = 2000, sigma: float = 2e-3,
                       subsample: int = 1, save: str | None = None) -> dict:
    """Integrate a synthetic heightfield's normals with WoSt; compare to the masked-CG
    oracle and to the known GT z (both after affine/gauge alignment)."""
    import time
    from poissonDepth.baselines import integrate_masked_poisson
    from poissonDepth.main import align_depth, metrics

    normals = _normals_from_heightfield(z, mask)
    grid = integrate_masked_poisson(normals, mask, 1.0)
    t0 = time.time()
    wost = integrate_wost(normals, mask, 1.0, n_walks=n_walks, sigma=sigma, subsample=subsample)
    dt = time.time() - t0

    valid = mask & np.isfinite(wost) & np.isfinite(grid)
    wa, wf = align_depth(wost, z, valid)
    ga, _ = align_depth(grid, z, valid)
    corr_oracle = float(np.corrcoef(wa[valid], ga[valid])[0, 1])
    m_w = metrics(wa, z, valid)
    m_g = metrics(ga, z, valid)
    n_loops = len([c for c in __import__("skimage.measure", fromlist=["measure"])
                   .find_contours(mask.astype(float), 0.5) if len(c) >= 8])
    print(f"\n=== SYNTHETIC {name}  ({mask.shape[0]}px, {int(mask.sum())} px, "
          f"{n_loops} silhouette loops, {int(valid.sum())} solved)  "
          f"{'screened s=%.0e' % sigma if sigma else 'anchored'}  n_walks={n_walks} ===")
    print(f"  solved in {dt:.1f}s   WoSt sign-flip={wf}")
    print(f"  WoSt   vs GT: corr={m_w['corr']:.4f}  affine-relRMSE={m_w['rel_rmse_affine']*100:.1f}%")
    print(f"  oracle vs GT: corr={m_g['corr']:.4f}  affine-relRMSE={m_g['rel_rmse_affine']*100:.1f}%")
    print(f"  WoSt vs oracle (aligned): corr={corr_oracle:.4f}")

    if save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
        for a in ax:
            a.axis("off")
        vz = np.where(mask, z, np.nan)
        ax[0].imshow(vz); ax[0].set_title("GT heightfield z")
        ax[1].imshow(np.where(valid, ga, np.nan)); ax[1].set_title(f"masked-CG oracle (corr {m_g['corr']:.2f})")
        ax[2].imshow(np.where(valid, wa, np.nan)); ax[2].set_title(f"WoSt (corr {m_w['corr']:.2f})")
        ax[3].imshow(np.where(valid, np.abs(wa - z), np.nan), cmap="magma")
        ax[3].set_title("WoSt |error|")
        fig.suptitle(f"WoSt normal->depth: {name}")
        fig.tight_layout(); fig.savefig(save, dpi=110); plt.close(fig)
        print(f"  figure -> {save}")
    return {"corr_gt": m_w["corr"], "corr_oracle": corr_oracle, "flip": wf}


def run_ladder() -> None:
    print("=== WoSt sanity ladder (pixel-coordinate domain) ===")
    results = {
        "rung1 source sign/scale": rung1_constant_source_disk(),
        "rung2 axis convention  ": rung2_linear_dirichlet_ramp(),
        "rung3 flux + anchor    ": rung3_pure_neumann_plane(),
        "rung4 source+flux+oracle": rung4_gaussian_bump(),
    }
    print("---")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print("LADDER:", "PASS" if all(results.values()) else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ladder", action="store_true", help="run analytic sanity rungs 1-4")
    ap.add_argument("--sphere", action="store_true", help="run rung 5 (orthographic sphere)")
    ap.add_argument("--synth", action="store_true", help="bumpy heightfield with many holes")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--walks", type=int, default=2000)
    ap.add_argument("--sigma", type=float, default=2e-3)
    ap.add_argument("--subsample", type=int, default=1)
    args = ap.parse_args()
    if args.sphere:
        validate_sphere_wost(args.res, args.walks, args.subsample)
    elif args.synth:
        z, mask = make_bumpy_holey(res=args.res)
        out = osp.join(_REPO_ROOT, "results", "poisson")
        os.makedirs(out, exist_ok=True)
        validate_synthetic("bumpy_holey", z, mask, n_walks=args.walks, sigma=args.sigma,
                           subsample=args.subsample, save=osp.join(out, "wost_bumpy_holey.png"))
    else:
        run_ladder()


if __name__ == "__main__":
    main()
