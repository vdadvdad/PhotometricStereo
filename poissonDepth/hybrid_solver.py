"""Raster-domain hybrid solvers: the WoDS tile/interface architecture applied
to the masked pixel grid (the domain photometric-stereo data actually lives on).

Two solvers for the SAME masked least-squares Poisson system that
``baselines.integrate_masked_poisson`` solves directly (L z = rhs with
L = A^T A + ridge, A = in-mask edge differences):

  solve_tile_schur   -- exact per-tile elimination (Schur complement) +
                        pinned interface solve. Mathematically identical to
                        the direct solve; validates the tiling/indexing and
                        the pure-Neumann (singular) interface handling.
                        [session name: "Stage 0"]
  solve_tile_walks   -- interface relations tabulated by random walks on the
                        masked pixel graph (the discrete analog of WoDS
                        co-edge tabulation), exact interior back-substitution.
                        Error falls ~ 1/sqrt(walks) with NO bias floor and no
                        flattening -- the risk that killed screened WoSt does
                        not occur here.  [session name: "Stage 1"]

Run the built-in checks (dome + fence synthetics):

    .venv/bin/python -m poissonDepth.hybrid_solver
    .venv/bin/python -m poissonDepth.hybrid_solver --walks 1024
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix, csc_matrix, eye
from scipy.sparse.linalg import splu, spsolve

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def build_masked_system(p: FloatArray, q: FloatArray, mask: BoolArray,
                        ridge: float = 1e-9):
    """The masked least-squares Poisson system (identical construction to
    ``baselines.integrate_masked_poisson``): every in-mask 4-neighbor edge
    contributes one equation z_j - z_i = gradient. Returns (L, rhs, idx,
    (ys, xs)) with L = A^T A + ridge*I over the masked pixels."""
    H, W = mask.shape
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.where(mask)
    idx[ys, xs] = np.arange(ys.size)
    N = ys.size
    rows, cols, vals, b = [], [], [], []
    eq = 0
    for i, j in zip(ys.tolist(), xs.tolist()):
        if j + 1 < W and mask[i, j + 1]:
            rows += [eq, eq]; cols += [idx[i, j + 1], idx[i, j]]; vals += [1.0, -1.0]
            b.append(p[i, j]); eq += 1
        if i + 1 < H and mask[i + 1, j]:
            rows += [eq, eq]; cols += [idx[i + 1, j], idx[i, j]]; vals += [1.0, -1.0]
            b.append(q[i, j]); eq += 1
    A = coo_matrix((vals, (rows, cols)), shape=(eq, N)).tocsr()
    rhs = A.T @ np.asarray(b)
    L = (A.T @ A + ridge * eye(N, format="csc")).tocsc()
    return L, rhs, idx, (ys, xs)


def solve_tile_schur(p: FloatArray, q: FloatArray, mask: BoolArray,
                     tile: int = 12, verbose: bool = True
                     ) -> tuple[FloatArray, float]:
    """Tile/Schur route through the masked system: eliminate per-tile interiors
    with local LU factorizations, solve the (ridge-pinned, pure-Neumann
    singular) interface system once, back-substitute. Returns (depth map,
    max deviation from the direct solve / range) -- the deviation should be
    at machine-precision level (~1e-9)."""
    H, W = mask.shape
    L, rhs, _, (ys, xs) = build_masked_system(p, q, mask)
    N = len(ys)
    z_direct = spsolve(L, rhs)

    interface = (ys % tile == 0) | (xs % tile == 0)
    tile_id = (ys // tile) * ((W + tile - 1) // tile) + (xs // tile)
    tile_id = np.where(interface, -1, tile_id)
    gi = np.where(interface)[0]
    S = L[np.ix_(gi, gi)].toarray()
    S_g = rhs[interface].copy()
    for t in np.unique(tile_id[tile_id >= 0]):
        ii = np.where(tile_id == t)[0]
        lu = splu(csc_matrix(L[np.ix_(ii, ii)]))
        LIg = L[np.ix_(ii, gi)]
        cols = np.unique(LIg.nonzero()[1])
        X = lu.solve(LIg[:, cols].toarray())
        S[np.ix_(cols, cols)] -= LIg[:, cols].toarray().T @ X
        S_g[cols] -= LIg[:, cols].toarray().T @ lu.solve(rhs[ii])
    zg = np.linalg.solve(S, S_g)
    z = np.empty(N)
    z[gi] = zg
    for t in np.unique(tile_id[tile_id >= 0]):
        ii = np.where(tile_id == t)[0]
        LIg = L[np.ix_(ii, gi)]
        z[ii] = splu(csc_matrix(L[np.ix_(ii, ii)])).solve(rhs[ii] - LIg @ zg)

    dev = float(np.max(np.abs(z - z_direct)) / (np.ptp(z_direct) + 1e-12))
    if verbose:
        print(f"  tile-Schur: N={N}, {len(gi)} interface px | "
              f"max|z - z_direct|/range = {dev:.2e}")
    zmap = np.full((H, W), np.nan)
    zmap[ys, xs] = z
    return zmap, dev


def solve_tile_walks(p: FloatArray, q: FloatArray, mask: BoolArray,
                     tile: int = 12, n_walks: int = 256, seed: int = 0,
                     verbose: bool = True) -> tuple[FloatArray, float]:
    """Interface relations tabulated by random walks on the masked pixel graph.

    From each interface pixel i: step to a uniform in-mask neighbor, run until
    the first interface pixel is hit (binning exits into Q's row i), collecting
    rhs/deg pickups along the way (row i of r). Rows of (I - Q) sum to exactly
    0 (pure-Neumann singularity); the solve appends a mean-zero row. Interiors
    back-substitute exactly per tile. Returns (depth map, relRMSE vs the
    direct solve) -- decreasing ~ 1/sqrt(n_walks), no bias floor."""
    H, W = mask.shape
    rng = np.random.default_rng(seed)
    L, rhs, idx, (ys, xs) = build_masked_system(p, q, mask)
    N = len(ys)
    z_direct = spsolve(L, rhs)

    nbrs = np.full((N, 4), -1, dtype=np.int64)
    for k, (di, dj) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
        ii, jj = ys + di, xs + dj
        ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
        ok[ok] &= mask[ii[ok], jj[ok]]
        nbrs[ok, k] = idx[ii[ok], jj[ok]]
    deg = (nbrs >= 0).sum(axis=1).astype(np.float64)
    nb_sorted = np.sort(nbrs, axis=1)[:, ::-1]          # valid entries first

    isG = (ys % tile == 0) | (xs % tile == 0)
    gi = np.where(isG)[0]
    gmap = -np.ones(N, dtype=np.int64)
    gmap[gi] = np.arange(len(gi))
    nG = len(gi)

    t0 = time.time()
    starts = np.repeat(gi, n_walks)
    acc = rhs[starts] / deg[starts]
    k0 = (rng.random(len(starts)) * deg[starts]).astype(np.int64)
    pos = nb_sorted[starts, k0]
    walker_row = np.repeat(np.arange(nG), n_walks)
    Q = np.zeros((nG, nG))
    r = np.zeros(nG)
    alive = np.ones(len(starts), dtype=bool)
    for _ in range(200 * tile * tile):
        a = np.where(alive)[0]
        if len(a) == 0:
            break
        hit = isG[pos[a]]
        if hit.any():
            h_idx = a[hit]
            np.add.at(Q, (walker_row[h_idx], gmap[pos[h_idx]]), 1.0)
            np.add.at(r, walker_row[h_idx], acc[h_idx])
            alive[h_idx] = False
            a = a[~hit]
        if len(a) == 0:
            continue
        acc[a] += rhs[pos[a]] / deg[pos[a]]
        k = (rng.random(len(a)) * deg[pos[a]]).astype(np.int64)
        pos[a] = nb_sorted[pos[a], k]
    Q /= n_walks
    r /= n_walks

    M = np.vstack([np.eye(nG) - Q, np.ones((1, nG)) / nG])
    zg, *_ = np.linalg.lstsq(M, np.concatenate([r, [0.0]]), rcond=None)

    tile_id = (ys // tile) * ((W + tile - 1) // tile) + (xs // tile)
    tile_id = np.where(isG, -1, tile_id)
    z = np.empty(N)
    z[gi] = zg
    for t in np.unique(tile_id[tile_id >= 0]):
        ii = np.where(tile_id == t)[0]
        LIg = L[np.ix_(ii, gi)]
        z[ii] = splu(csc_matrix(L[np.ix_(ii, ii)])).solve(rhs[ii] - LIg @ zg)

    z -= z.mean()
    zd = z_direct - z_direct.mean()
    dev = float(np.sqrt(np.mean((z - zd) ** 2)) / (np.ptp(zd) + 1e-12))
    if verbose:
        print(f"  tile-walks: {nG} interface px, {n_walks} walks "
              f"({time.time() - t0:.1f}s) | relRMSE vs direct = {dev * 100:.2f}%")
    zmap = np.full((H, W), np.nan)
    zmap[ys, xs] = z
    return zmap, dev


# --------------------------------------------------------------------------- #
# synthetic checks
# --------------------------------------------------------------------------- #
def make_dome(res: int = 80) -> tuple[FloatArray, BoolArray]:
    """Spherical cap on a disk mask (the shape screened WoSt flattens)."""
    ii, jj = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    c = (res - 1) / 2.0
    R = 0.42 * (res - 1)
    rho = np.hypot(ii - c, jj - c)
    z = 0.35 * R * np.sqrt(np.clip(1 - (rho / R) ** 2, 0, None))
    return z, rho < R


def make_fence_dome(res: int = 96) -> tuple[FloatArray, BoolArray]:
    """Half-cylinder wire lattice on a dome (thin Neumann corridors + curved
    global shape -- both classic WoSt failure modes)."""
    period, bar_w, rw = 12, 3, 1.5
    ii, jj = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    m = ((ii % period) < bar_w) | ((jj % period) < bar_w)
    pad = (res - 84) // 2
    m &= (ii >= pad) & (ii < res - pad) & (jj >= pad) & (jj < res - pad)
    lbl, k = ndimage.label(m)
    if k > 1:
        sizes = ndimage.sum(np.ones_like(m), lbl, range(1, k + 1))
        m = lbl == (int(np.argmax(sizes)) + 1)
    ci = (ii % period) - (bar_w - 1) / 2.0
    cj = (jj % period) - (bar_w - 1) / 2.0
    zi = np.where((ii % period) < bar_w, np.sqrt(np.clip(rw ** 2 - ci ** 2, 0, None)), 0.0)
    zj = np.where((jj % period) < bar_w, np.sqrt(np.clip(rw ** 2 - cj ** 2, 0, None)), 0.0)
    z = np.maximum(zi, zj)
    c = (res - 1) / 2.0
    R = 0.45 * (res - 1)
    rr = np.hypot(ii - c, jj - c)
    return z + 14.0 * np.sqrt(np.clip(1 - (rr / R) ** 2, 0, None)), m


def main() -> None:
    from poissonDepth.baselines import _slopes
    from poissonDepth.main import align_depth, metrics
    from poissonDepth.wost_integrate import _normals_from_heightfield

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tile", type=int, default=12)
    ap.add_argument("--walks", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for name, (z, m) in (("dome", make_dome()), ("fence_dome", make_fence_dome())):
        n = _normals_from_heightfield(z, m)
        p, q = _slopes(n, 1.0)
        print(f"[{name}] ({int(m.sum())} px)")
        zs, dev = solve_tile_schur(p, q, m, tile=args.tile)
        assert dev < 1e-6, "tile-Schur must reproduce the direct solve"
        zw, _ = solve_tile_walks(p, q, m, tile=args.tile,
                                 n_walks=args.walks, seed=args.seed)
        for tag, zm in (("schur", zs), ("walks", zw)):
            valid = m & np.isfinite(zm)
            za, _ = align_depth(zm, z, valid)
            met = metrics(za, z, valid)
            amp = float(np.std(za[valid]) / np.std(z[valid]))
            print(f"  {tag}: corr={met['corr']:.4f} "
                  f"relRMSE={met['rel_rmse_affine'] * 100:.2f}% amp={amp:.3f}")


if __name__ == "__main__":
    main()
