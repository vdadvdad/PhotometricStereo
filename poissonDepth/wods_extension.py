"""Our extension of WoDS to the normal-integration BVP: Poisson source terms
and inhomogeneous PURE-Neumann boundary flux -- neither supported by the
published method (its formulation is f = 0, h = 0; the authors list both as
future work).

    Lap z = f   in Omega (disk, analytic -- geometry is never rasterized)
    dz/dn = h   on the circle (reflecting wall, prescribed flux)

Changes relative to wods_core (each was validated by a dedicated diagnostic;
see HANDOFF.md "Stage 1b debugging"):

  1. Walker: convex-domain Walk on Stars step. Rays reflect off the circle
     (chord marching, exact for a convex boundary); the ball radius is the
     distance to the ABSORBING tile-interface rectangle only.
  2. Source pickup: -|B| G_B(x,y) f(y), y uniform in the ball, rejected
     outside the domain (sign: u = P u + G h - G f; matches wosx's
     `source = -div g` convention). Two samples per step.
  3. Flux pickup: + |arc| G_B(x,z) h(z) over the circle arc inside the ball,
     four stratified samples per step.
  4. alpha = 1/2 on the wall: hemisphere-flipped direction sampling handles
     the recursive term; BOTH pickups get an extra factor 2 for wall-resident
     walkers.
  5. Pure-Neumann gauge: rows of Q sum to exactly 1 (every walk exits through
     an interface panel), so (I - Q) is exactly singular. The solve appends a
     mean-zero row and uses least squares -- deterministic, bias-free gauge
     fixing (this replaces the screening/anchor hacks whose bias plagued plain
     WoSt).

Headline result (dome, T=6, B=24): corr 0.9988 / relRMSE 1.28% / amp 1.000 at
8192 tabulation walks -- beating the pixel-grid masked solve (3.56%) via exact
silhouette geometry and analytic data.

Run:
    .venv/bin/python -m poissonDepth.wods_extension                # all three problems
    .venv/bin/python -m poissonDepth.wods_extension --kind dome --walks 8192
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from numpy.typing import NDArray

from poissonDepth.wods_core import Domain, Tiling, coedge_rect

FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- #
# analytic pure-Neumann Poisson problems on an inset disk
# --------------------------------------------------------------------------- #
class DiskProblem:
    """Analytic test problems. The domain is a disk of radius R = Rz - 0.5
    (inset half a pixel from the height field's own radius Rz) so that slopes,
    source and flux stay smooth closed forms:

      'linear': z = e.(x - c)      f = 0,      h = e.n      (pure flux)
      'quad'  : z = rho^2 / 4      f = 1,      h = R / 2    (constant source)
      'dome'  : z = A sqrt(1 - (rho/Rz)^2)                  (the target shape)
    """

    def __init__(self, S: float = 80.0, kind: str = "dome") -> None:
        assert kind in ("linear", "quad", "dome")
        self.S, self.kind = float(S), kind
        self.c = np.array([S / 2.0, S / 2.0])
        self.Rz = 0.42 * self.S
        self.R = self.Rz - 0.5
        self.A = 0.35 * self.Rz
        self.e = np.array([0.7, -0.3])

    def _u(self, rho: FloatArray) -> FloatArray:
        return np.clip(1.0 - (rho / self.Rz) ** 2, 1e-12, None)

    def z_true(self, x: FloatArray) -> FloatArray:
        v = x - self.c
        rho = np.linalg.norm(v, axis=-1)
        if self.kind == "linear":
            return v @ self.e
        if self.kind == "quad":
            return rho ** 2 / 4.0
        return self.A * np.sqrt(np.clip(1.0 - (rho / self.Rz) ** 2, 0.0, None))

    def slope(self, x: FloatArray) -> FloatArray:
        """Analytic gradient of z (rows: d/d row, d/d col)."""
        v = x - self.c
        rho = np.linalg.norm(v, axis=-1)
        if self.kind == "linear":
            return np.broadcast_to(self.e, x.shape).copy()
        if self.kind == "quad":
            return v / 2.0
        zr = -(self.A / self.Rz ** 2) * rho / np.sqrt(self._u(rho))
        d = np.where(rho > 1e-9, rho, 1.0)
        return zr[..., None] * v / d[..., None]

    def f(self, x: FloatArray) -> FloatArray:
        """Source f = Lap z."""
        rho = np.linalg.norm(x - self.c, axis=-1)
        if self.kind == "linear":
            return np.zeros(x.shape[:-1])
        if self.kind == "quad":
            return np.ones(x.shape[:-1])
        u = self._u(rho)
        return -(self.A / self.Rz ** 2) * (2.0 / np.sqrt(u)
                                           + (rho ** 2 / self.Rz ** 2) * u ** -1.5)

    def h(self, x: FloatArray) -> FloatArray:
        """Outward flux dz/dn on the circle rho = R."""
        v = x - self.c
        n = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        if self.kind == "linear":
            return n @ self.e
        if self.kind == "quad":
            return np.full(x.shape[:-1], self.R / 2.0)
        rho = np.full(x.shape[:-1], self.R)
        return -(self.A / self.Rz ** 2) * self.R / np.sqrt(self._u(rho))


# --------------------------------------------------------------------------- #
# convex-domain WoSt walker with source + flux pickups
# --------------------------------------------------------------------------- #
def walk_neumann_union(starts: FloatArray, rect: tuple[float, float, float, float],
                       prob: DiskProblem, eps: float, rng: np.random.Generator,
                       max_steps: int = 4000) -> tuple[FloatArray, FloatArray, int]:
    """Batched walk inside (rect intersect disk): absorb on the rectangle
    (tile-interface) walls, reflect on the circle collecting Green-weighted
    flux, collect the source along the way. Returns (exits, pickups, n_capped).
    """
    r0, r1, c0, c1 = rect
    C, R = prob.c, prob.R
    pos = starts.copy()
    acc = np.zeros(len(pos))
    alive = np.ones(len(pos), dtype=bool)
    exits = np.zeros_like(pos)
    for _ in range(max_steps):
        a = np.where(alive)[0]
        if len(a) == 0:
            break
        x = pos[a]
        rr = np.minimum.reduce([x[:, 0] - r0, r1 - x[:, 0],
                                x[:, 1] - c0, c1 - x[:, 1]])
        hit = rr < eps
        if hit.any():
            xh = x[hit]
            cand = np.stack([np.abs(xh[:, 0] - r0), np.abs(r1 - xh[:, 0]),
                             np.abs(xh[:, 1] - c0), np.abs(c1 - xh[:, 1])], axis=1)
            side = np.argmin(cand, axis=1)
            ph = xh.copy()
            ph[side == 0, 0] = r0
            ph[side == 1, 0] = r1
            ph[side == 2, 1] = c0
            ph[side == 3, 1] = c1
            exits[a[hit]] = ph
            alive[a[hit]] = False
            a = a[~hit]
            if len(a) == 0:
                continue
            x = pos[a]
            rr = rr[~hit]
        v = x - C
        d = np.linalg.norm(v, axis=1)
        on_wall = d > R - 1e-6 * prob.S
        alpha_inv = np.where(on_wall, 2.0, 1.0)      # alpha = 1/2 on the wall
        # source pickup (sign: u = P u + G h - G f), 2 samples per step
        for _k in range(2):
            psi = rng.uniform(0, 2 * np.pi, len(a))
            rad = rr * np.sqrt(rng.random(len(a)))
            y = x + np.stack([np.cos(psi), np.sin(psi)], axis=1) * rad[:, None]
            yin = np.linalg.norm(y - C, axis=1) < R
            gb = np.log(np.maximum(rr / np.maximum(rad, 1e-9), 1.0)) / (2 * np.pi)
            acc[a[yin]] -= 0.5 * alpha_inv[yin] * (np.pi * rr[yin] ** 2) \
                * gb[yin] * prob.f(y[yin])
        # flux pickup over the circle arc inside the ball, 4 stratified samples
        touches = (d + rr > R) & (d < R + 1e-9)
        if touches.any():
            t = np.where(touches)[0]
            cosD = (R ** 2 + d[t] ** 2 - rr[t] ** 2) / (2 * R * np.maximum(d[t], 1e-9))
            D = np.arccos(np.clip(cosD, -1.0, 1.0))
            thx = np.arctan2(v[t, 1], v[t, 0])
            for _k in range(4):
                xi = rng.random(len(t))
                phi = thx + (-1.0 + (_k + xi) * 0.5) * D
                zpt = C + R * np.stack([np.cos(phi), np.sin(phi)], axis=1)
                szz = np.maximum(np.linalg.norm(zpt - x[t], axis=1), 1e-3)
                gbz = np.log(np.maximum(rr[t] / szz, 1.0)) / (2 * np.pi)
                acc[a[t]] += 0.25 * alpha_inv[t] * (2 * D * R) * gbz * prob.h(zpt)
        # direction sampling (hemisphere-flip on the wall); march to circle/sphere
        th = rng.uniform(0, 2 * np.pi, len(a))
        w = np.stack([np.cos(th), np.sin(th)], axis=1)
        flip = on_wall & ((w * v).sum(axis=1) > 0)
        w[flip] = -w[flip]
        bdot = (w * v).sum(axis=1)
        disc = bdot ** 2 + R ** 2 - np.minimum(d, R - 1e-12) ** 2
        t_circ = -bdot + np.sqrt(np.maximum(disc, 0.0))
        step = np.minimum(t_circ, rr)
        nxt = x + w * step[:, None]
        hitc = t_circ <= rr
        if hitc.any():                                # snap exactly onto the circle
            vv = nxt[hitc] - C
            nxt[hitc] = C + vv / np.linalg.norm(vv, axis=1, keepdims=True) * R
        pos[a] = nxt
    if alive.any():                                   # step-capped: current position
        exits[alive] = pos[alive]
    return exits, acc, int(alive.sum())


# --------------------------------------------------------------------------- #
# full extension solve on one analytic problem
# --------------------------------------------------------------------------- #
def solve_extension(prob: DiskProblem, T: int = 6, B: int = 24,
                    tab_walks: int = 2048, interior_walks: int = 512,
                    seed: int = 0) -> tuple[FloatArray, FloatArray, "Tiling"]:
    """Tabulate co-edge operators with the Neumann walker, solve the pinned
    singular interface system, recover interiors. Returns (depth map on the
    integer pixel grid with NaN outside, mask of evaluated pixels, tiling)."""
    dom = Domain(prob.S, None, "disk", R=prob.R)
    s = prob.S / T
    tl = Tiling(T, s, B, dom, partial_panels=True)
    eps = 1e-3 * prob.S
    rng = np.random.default_rng(seed)
    vi = np.where(tl.valid)[0]
    nV = len(vi)
    vmap = -np.ones(tl.n, dtype=np.int64)
    vmap[vi] = np.arange(nV)

    Q = np.zeros((nV, nV))
    r = np.zeros(nV)
    for k, (o, a, b) in enumerate(tl.edges):
        sel = np.where(tl.valid & (tl.owner == k))[0]
        if len(sel) == 0:
            continue
        rect = coedge_rect(tl, o, a, b)
        starts = np.repeat(tl.pts[sel], tab_walks, axis=0)
        exits, acc, _ = walk_neumann_union(starts, rect, prob, eps, rng)
        p0, p1, w1 = tl.interp_panel_weights(exits)
        pv0 = np.where(p0 >= 0, vmap[np.clip(p0, 0, tl.n - 1)], -1)
        pv1 = np.where(p1 >= 0, vmap[np.clip(p1, 0, tl.n - 1)], -1)
        bad = pv0 < 0
        if bad.any():
            d2 = ((exits[bad][:, None, :] - tl.pts[vi][None, :, :]) ** 2).sum(-1)
            pv0[bad] = np.argmin(d2, axis=1)
            w1[bad] = 0.0
        w1 = np.where(pv1 >= 0, w1, 0.0)
        pv1 = np.where(pv1 >= 0, pv1, 0)
        for m, gidx in enumerate(sel):
            sl = slice(m * tab_walks, (m + 1) * tab_walks)
            np.add.at(Q[vmap[gidx]], pv0[sl], (1.0 - w1[sl]) / tab_walks)
            np.add.at(Q[vmap[gidx]], pv1[sl], w1[sl] / tab_walks)
            r[vmap[gidx]] = acc[sl].mean()

    # pure Neumann: rows of Q sum to 1 -> (I - Q) singular; pin the mean
    M = np.vstack([np.eye(nV) - Q, np.ones((1, nV)) / nV])
    u, *_ = np.linalg.lstsq(M, np.concatenate([r, [0.0]]), rcond=None)

    # interior recovery at integer pixel centers
    n_px = int(prob.S)
    ii, jj = np.meshgrid(np.arange(n_px), np.arange(n_px), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(float)
    inside = (np.linalg.norm(pix - prob.c, axis=1) < prob.R - 2 * eps).reshape(ii.shape)
    uq = np.full(ii.shape, np.nan)
    ti = (pix[:, 0] // s).astype(int).reshape(ii.shape)
    tj = (pix[:, 1] // s).astype(int).reshape(ii.shape)
    for a in range(T):
        for bb in range(T):
            m = inside & (ti == a) & (tj == bb)
            if not m.any():
                continue
            rect = (a * s, (a + 1) * s, bb * s, (bb + 1) * s)
            starts = np.repeat(pix.reshape(ii.shape + (2,))[m], interior_walks, axis=0)
            exits, acc, _ = walk_neumann_union(starts, rect, prob, eps, rng)
            p0, p1, w1 = tl.interp_panel_weights(exits)
            pv0 = np.where(p0 >= 0, vmap[np.clip(p0, 0, tl.n - 1)], -1)
            pv1 = np.where(p1 >= 0, vmap[np.clip(p1, 0, tl.n - 1)], -1)
            bad = pv0 < 0
            if bad.any():
                d2 = ((exits[bad][:, None, :] - tl.pts[vi][None, :, :]) ** 2).sum(-1)
                pv0[bad] = np.argmin(d2, axis=1)
                w1[bad] = 0.0
            w1 = np.where(pv1 >= 0, w1, 0.0)
            pv1 = np.where(pv1 >= 0, pv1, 0)
            uval = (1.0 - w1) * u[pv0] + w1 * u[pv1]
            uq[m] = (uval + acc).reshape(-1, interior_walks).mean(axis=1)
    return uq, inside, tl


def run_problem(kind: str, tab_walks: int, interior_walks: int, seed: int = 0) -> None:
    from poissonDepth.main import align_depth, metrics
    prob = DiskProblem(S=80.0, kind=kind)
    t0 = time.time()
    uq, inside, _ = solve_extension(prob, tab_walks=tab_walks,
                                    interior_walks=interior_walks, seed=seed)
    n_px = int(prob.S)
    ii, jj = np.meshgrid(np.arange(n_px), np.arange(n_px), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(float)
    zt = prob.z_true(pix).reshape(ii.shape)
    valid = inside & np.isfinite(uq)
    za, _ = align_depth(uq, zt, valid)
    m = metrics(za, zt, valid)
    amp = float(np.std(za[valid]) / np.std(zt[valid]))
    print(f"RESULT {kind} tab-walks={tab_walks}: corr={m['corr']:.4f} "
          f"relRMSE={m['rel_rmse_affine'] * 100:.2f}% amp={amp:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["linear", "quad", "dome", "all"], default="all")
    ap.add_argument("--walks", type=int, default=2048, help="tabulation walks per point")
    ap.add_argument("--walks-interior", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    kinds = ["linear", "quad", "dome"] if args.kind == "all" else [args.kind]
    for k in kinds:
        run_problem(k, args.walks, args.walks_interior, args.seed)


if __name__ == "__main__":
    main()
