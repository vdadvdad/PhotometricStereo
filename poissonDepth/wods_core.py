"""Walk on Decomposed Subdomains (WoDS) -- 2D reimplementation of the
published method [Jambon, Nabizadeh, Konakovic Lukovic, SIGGRAPH 2026].

Scope of THIS module (kept deliberately identical to the paper): Laplace
equation, Dirichlet boundary data, zero source. The domain is tiled T x T;
walks inside each two-tile "co-edge" union estimate the exit distribution over
interface panels (transition matrix Q) and the Dirichlet data collected on
physical-boundary exits (right-hand side r). Interface values then solve the
deterministic sparse system (I - Q) u = r, and interiors are recovered by
walks that stop at their own tile edge (reading u) or the physical boundary
(reading g). See theory.md sections 5-6 for the full narrative.

Our extensions (Poisson source, inhomogeneous pure-Neumann flux, reflecting
walls) live in wods_extension.py and import the geometry helpers from here.

Self-contained: numpy + scipy only. Validate with:

    .venv/bin/python -m poissonDepth.wods_core            # V1-V3 analytic tests
    .venv/bin/python -m poissonDepth.wods_core --walks 2048
"""
from __future__ import annotations

import argparse
import time
from typing import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


# --------------------------------------------------------------------------- #
# domain: physical geometry with an all-Dirichlet boundary
# --------------------------------------------------------------------------- #
class Domain:
    """Physical domain inside [0, S]^2 with Dirichlet data ``g`` on its boundary.

    kind='square': the outer square is the boundary.
    kind='disk'  : a disk (center S/2, radius R) is the domain; tiles are cut
                   by the circle, exercising WoDS's sub-tile geometry handling.
    """

    def __init__(self, S: float, g: Callable[[FloatArray], FloatArray] | None,
                 kind: str = "square", R: float | None = None) -> None:
        self.S = float(S)
        self.g = g
        self.kind = kind
        self.R = float(R) if R is not None else 0.42 * self.S
        self.c = np.array([self.S / 2.0, self.S / 2.0])

    def inside(self, x: FloatArray) -> BoolArray:
        if self.kind == "square":
            return np.all((x > 0) & (x < self.S), axis=-1)
        return np.linalg.norm(x - self.c, axis=-1) < self.R

    def phys_dist(self, x: FloatArray) -> FloatArray:
        """Distance from interior points to the physical boundary."""
        if self.kind == "square":
            d = np.minimum(x, self.S - x)
            return np.minimum(d[..., 0], d[..., 1])
        return self.R - np.linalg.norm(x - self.c, axis=-1)

    def phys_project(self, x: FloatArray) -> FloatArray:
        """Project points onto the nearest physical-boundary point."""
        if self.kind == "square":
            p = x.copy()
            d0, d1 = np.minimum(x, self.S - x).T
            side0 = d0 <= d1
            p[side0, 0] = np.where(x[side0, 0] < self.S / 2, 0.0, self.S)
            p[~side0, 1] = np.where(x[~side0, 1] < self.S / 2, 0.0, self.S)
            return p
        v = x - self.c
        n = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
        return self.c + v / n * self.R


# --------------------------------------------------------------------------- #
# tiling: T x T tiles, B panels per interface edge, collocation points
# --------------------------------------------------------------------------- #
class Tiling:
    """Square tiling of [0, S]^2 with panelized interface edges.

    Interface edges are the interior tile boundaries. Each edge is split into
    B panels; a collocation point (one unknown) sits on each panel. With
    ``partial_panels`` (paper App. E) a panel whose segment is only partially
    inside the domain stays valid, collocated at its inside-portion centroid --
    without this, exits near clipped rims get remapped far away and bias the
    solve (the decisive bug of the 2026-08-06 session).

    Edge tuples are ``(orient, a, b)``: orient 'v' -> vertical edge at col b*s
    spanning rows a*s..(a+1)*s; orient 'h' -> horizontal edge at row b*s
    spanning cols a*s..(a+1)*s.
    """

    def __init__(self, T: int, s: float, B: int, dom: Domain,
                 partial_panels: bool = False) -> None:
        self.T, self.s, self.B, self.dom = T, s, B, dom
        self.S = T * s
        edges: list[tuple[str, int, int]] = []
        for a in range(T):
            for b in range(1, T):
                edges.append(("v", a, b))
                edges.append(("h", a, b))
        self.edges = edges
        pts, owner = [], []
        for k, (o, a, b) in enumerate(edges):
            t = (np.arange(B) + 0.5) / B * s
            if o == "v":
                p = np.stack([a * s + t, np.full(B, b * s)], axis=1)
            else:
                p = np.stack([np.full(B, b * s), a * s + t], axis=1)
            pts.append(p)
            owner += [k] * B
        self.pts: FloatArray = np.concatenate(pts, axis=0)     # (E*B, 2) (row, col)
        self.owner: IntArray = np.asarray(owner)
        if not partial_panels:
            self.valid: BoolArray = dom.inside(self.pts) & (dom.phys_dist(self.pts) > 1e-9)
        else:
            plen = s / B
            self.valid = np.zeros(len(self.pts), dtype=bool)
            for i in range(len(self.pts)):
                o = self.edges[self.owner[i]][0]
                ts = np.linspace(-0.5, 0.5, 9) * plen
                seg = np.repeat(self.pts[i][None, :], 9, axis=0)
                seg[:, 0 if o == "v" else 1] += ts
                ins = dom.inside(seg) & (dom.phys_dist(seg) > 1e-9)
                if ins.any():
                    self.valid[i] = True
                    self.pts[i] = seg[ins].mean(axis=0)
        self.n = len(self.pts)

    def locate_panel(self, x: FloatArray) -> IntArray:
        """Map points on tile-boundary lines to global panel indices (-1: none)."""
        s, B = self.s, self.B
        out = np.full(len(x), -1, dtype=np.int64)
        for k, (o, a, b) in enumerate(self.edges):
            if o == "v":
                on = (np.abs(x[:, 1] - b * s) < 1e-6) & \
                     (x[:, 0] >= a * s) & (x[:, 0] < (a + 1) * s)
                t = x[on, 0] - a * s
            else:
                on = (np.abs(x[:, 0] - b * s) < 1e-6) & \
                     (x[:, 1] >= a * s) & (x[:, 1] < (a + 1) * s)
                t = x[on, 1] - a * s
            out[on] = k * B + np.clip((t / s * B).astype(np.int64), 0, B - 1)
        return out

    def interp_panel_weights(self, exits: FloatArray) -> tuple[IntArray, IntArray, FloatArray]:
        """Linear interpolation between the two nearest VALID panels along the
        exit's edge, using ACTUAL collocation positions (partial panels move
        theirs). Returns (i0, i1, w1): global indices (i1 = -1 -> single panel)
        and the weight on i1. A gap wider than 3 panel lengths (the domain
        boundary cutting the edge) disables interpolation across it."""
        s, B = self.s, self.B
        n = len(exits)
        i0 = np.full(n, -1, np.int64)
        i1 = np.full(n, -1, np.int64)
        w1 = np.zeros(n)
        gap_max = 3.0 * s / B
        for k, (o, a, b) in enumerate(self.edges):
            if o == "v":
                on = (np.abs(exits[:, 1] - b * s) < 1e-6) & \
                     (exits[:, 0] >= a * s - 1e-9) & (exits[:, 0] <= (a + 1) * s + 1e-9)
                t = exits[on, 0]
            else:
                on = (np.abs(exits[:, 0] - b * s) < 1e-6) & \
                     (exits[:, 1] >= a * s - 1e-9) & (exits[:, 1] <= (a + 1) * s + 1e-9)
                t = exits[on, 1]
            if not on.any():
                continue
            loc = np.arange(k * B, (k + 1) * B)
            lv = loc[self.valid[loc]]
            if len(lv) == 0:
                continue
            tv = self.pts[lv, 0 if o == "v" else 1]
            order = np.argsort(tv)
            lv, tv = lv[order], tv[order]
            j = np.searchsorted(tv, t)
            j0 = np.clip(j - 1, 0, len(lv) - 1)
            j1 = np.clip(j, 0, len(lv) - 1)
            gap = tv[j1] - tv[j0]
            w = np.where(j1 == j0, 0.0,
                         np.clip((t - tv[j0]) / np.maximum(gap, 1e-9), 0, 1))
            wide = gap > gap_max
            nearer1 = w > 0.5
            a0 = np.where(wide & nearer1, lv[j1], lv[j0])
            i0[on] = a0
            i1[on] = np.where((j1 != j0) & ~wide, lv[j1], -1)
            w1[on] = np.where(wide, 0.0, w)
        return i0, i1, w1


def coedge_rect(tl: Tiling, o: str, a: int, b: int) -> tuple[float, float, float, float]:
    """Bounding rectangle (r0, r1, c0, c1) of the two-tile co-edge union."""
    s = tl.s
    if o == "v":
        return a * s, (a + 1) * s, (b - 1) * s, (b + 1) * s
    return (b - 1) * s, (b + 1) * s, a * s, (a + 1) * s


# --------------------------------------------------------------------------- #
# Walk on Spheres with a single absorbing distance field
# --------------------------------------------------------------------------- #
def wos_absorbing(x0: FloatArray,
                  absorb_dist: Callable[[FloatArray], FloatArray],
                  absorb_project: Callable[[FloatArray], FloatArray],
                  eps: float, rng: np.random.Generator,
                  max_steps: int = 600) -> FloatArray:
    """Vectorized WoS: jump to a uniform point on the largest sphere inside the
    absorbing geometry; stop within the eps-shell; return projected exits."""
    x = x0.copy()
    alive = np.ones(len(x), dtype=bool)
    for _ in range(max_steps):
        d = absorb_dist(x[alive])
        hit = d < eps
        if hit.any():
            ai = np.where(alive)[0]
            alive[ai[hit]] = False
        if not alive.any():
            break
        d2 = absorb_dist(x[alive])
        th = rng.uniform(0.0, 2 * np.pi, size=int(alive.sum()))
        x[alive] += np.stack([np.cos(th), np.sin(th)], axis=1) * d2[:, None]
    return absorb_project(x)


def _rect_dist(x: FloatArray, r0: float, r1: float, c0: float, c1: float) -> FloatArray:
    return np.minimum.reduce([x[:, 0] - r0, r1 - x[:, 0], x[:, 1] - c0, c1 - x[:, 1]])


def _rect_project(x: FloatArray, r0: float, r1: float, c0: float, c1: float) -> FloatArray:
    cand = np.stack([np.abs(x[:, 0] - r0), np.abs(r1 - x[:, 0]),
                     np.abs(x[:, 1] - c0), np.abs(c1 - x[:, 1])], axis=1)
    side = np.argmin(cand, axis=1)
    p = x.copy()
    p[side == 0, 0] = r0
    p[side == 1, 0] = r1
    p[side == 2, 1] = c0
    p[side == 3, 1] = c1
    return p


# --------------------------------------------------------------------------- #
# the WoDS pipeline (published scope)
# --------------------------------------------------------------------------- #
def wods_laplace_dirichlet(dom: Domain, T: int, B: int = 8,
                           n_walks: int = 512, n_walks_int: int = 128,
                           query_pts: FloatArray | None = None,
                           seed: int = 0, eps_frac: float = 1e-3,
                           ) -> tuple[FloatArray | None, FloatArray, Tiling, BoolArray | None]:
    """Tabulate interface operators with walks, solve (I-Q) u = r, recover
    interiors. Returns (u_at_query | None, interface_u, tiling, query_valid)."""
    rng = np.random.default_rng(seed)
    s = dom.S / T
    tl = Tiling(T, s, B, dom)
    eps = eps_frac * dom.S
    nP = tl.n
    assert dom.g is not None, "Dirichlet data g is required"

    Q = np.zeros((nP, nP))
    r = np.zeros(nP)
    for k, (o, a, b) in enumerate(tl.edges):
        sel = np.where(tl.valid & (tl.owner == k))[0]
        if len(sel) == 0:
            continue
        r0, r1, c0, c1 = coedge_rect(tl, o, a, b)

        def adist(x: FloatArray) -> FloatArray:
            return np.minimum(_rect_dist(x, r0, r1, c0, c1), dom.phys_dist(x))

        def aproj(x: FloatArray) -> FloatArray:
            use_rect = _rect_dist(x, r0, r1, c0, c1) <= dom.phys_dist(x)
            p = x.copy()
            p[use_rect] = _rect_project(x[use_rect], r0, r1, c0, c1)
            p[~use_rect] = dom.phys_project(x[~use_rect])
            return p

        starts = np.repeat(tl.pts[sel], n_walks, axis=0)
        exits = wos_absorbing(starts, adist, aproj, eps, rng)
        on_phys = dom.phys_dist(exits) < \
            np.minimum(_rect_dist(exits, r0, r1, c0, c1), 3 * eps) + 1e-9
        panel = np.full(len(exits), -1, dtype=np.int64)
        panel[~on_phys] = tl.locate_panel(exits[~on_phys])
        stray = (~on_phys) & (panel < 0)     # rect side on the outer square
        gval = np.zeros(len(exits))
        gtake = on_phys | stray
        if gtake.any():
            gval[gtake] = dom.g(dom.phys_project(exits[gtake]))
        for m, gi in enumerate(sel):
            sl = slice(m * n_walks, (m + 1) * n_walks)
            pn = panel[sl]
            r[gi] = gval[sl][gtake[sl]].sum() / n_walks
            Q[gi] = np.bincount(pn[pn >= 0], minlength=nP).astype(float) / n_walks

    vi = np.where(tl.valid)[0]
    u_v = np.linalg.solve(np.eye(len(vi)) - Q[np.ix_(vi, vi)], r[vi])
    u = np.zeros(nP)
    u[vi] = u_v
    if query_pts is None:
        return None, u, tl, None

    q = query_pts
    qin = dom.inside(q) & (dom.phys_dist(q) > eps)
    uq = np.full(len(q), np.nan)
    ti = np.clip((q[:, 0] // s).astype(int), 0, T - 1)
    tj = np.clip((q[:, 1] // s).astype(int), 0, T - 1)
    for a in range(T):
        for b in range(T):
            m = qin & (ti == a) & (tj == b)
            if not m.any():
                continue
            r0, r1, c0, c1 = a * s, (a + 1) * s, b * s, (b + 1) * s

            def adist(x: FloatArray) -> FloatArray:
                return np.minimum(_rect_dist(x, r0, r1, c0, c1), dom.phys_dist(x))

            def aproj(x: FloatArray) -> FloatArray:
                use_rect = _rect_dist(x, r0, r1, c0, c1) <= dom.phys_dist(x)
                p = x.copy()
                p[use_rect] = _rect_project(x[use_rect], r0, r1, c0, c1)
                p[~use_rect] = dom.phys_project(x[~use_rect])
                return p

            starts = np.repeat(q[m], n_walks_int, axis=0)
            exits = wos_absorbing(starts, adist, aproj, eps, rng)
            on_phys = dom.phys_dist(exits) < \
                np.minimum(_rect_dist(exits, r0, r1, c0, c1), 3 * eps) + 1e-9
            val = np.zeros(len(exits))
            pn = np.full(len(exits), -1, dtype=np.int64)
            pn[~on_phys] = tl.locate_panel(exits[~on_phys])
            ok = pn >= 0
            val[ok] = u[pn[ok]]
            rest = ~ok
            if rest.any():
                val[rest] = dom.g(dom.phys_project(exits[rest]))
            uq[np.where(m)[0]] = val.reshape(-1, n_walks_int).mean(axis=1)
    return uq, u, tl, qin


# --------------------------------------------------------------------------- #
# analytic validation (V1 ramp, V2 saddle, V3 disk cut by coarse tiles)
# --------------------------------------------------------------------------- #
def _grid_query(S: float, n: int = 48, margin: float = 0.06) -> FloatArray:
    t = np.linspace(margin * S, (1 - margin) * S, n)
    a, b = np.meshgrid(t, t, indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1)


def run_validation(n_walks: int = 512, n_walks_int: int = 128) -> bool:
    print("=== WoDS core validation (Laplace/Dirichlet, MC tabulation) ===")
    S = 96.0
    q = _grid_query(S)
    ok = True

    def check(tag: str, dom: Domain, truth_fn: Callable[[FloatArray], FloatArray],
              gate: float, rng_norm: float | None = None) -> None:
        nonlocal ok
        t0 = time.time()
        uq, _, _, qin = wods_laplace_dirichlet(dom, T=6, B=8, n_walks=n_walks,
                                               n_walks_int=n_walks_int, query_pts=q)
        assert uq is not None and qin is not None
        truth = truth_fn(q)
        rng_ = rng_norm if rng_norm else float(truth[qin].max() - truth[qin].min())
        err = float(np.mean(np.abs(uq[qin] - truth[qin])) / rng_)
        print(f"  {tag}: mean|err|/range = {err * 100:.2f}%  "
              f"(gate < {gate * 100:.1f}%, {time.time() - t0:.1f}s)")
        ok &= err < gate

    g1 = lambda x: 0.7 * x[:, 0] - 0.3 * x[:, 1] + 5.0
    check("V1 harmonic ramp     ", Domain(S, g1, "square"), g1, 0.015)
    g2 = lambda x: (x[:, 0] ** 2 - x[:, 1] ** 2) / S
    check("V2 saddle x^2-y^2    ", Domain(S, g2, "square"), g2, 0.02)

    c = S / 2.0
    def g3(x: FloatArray) -> FloatArray:
        return (x[:, 0] - c) / np.maximum(np.linalg.norm(x - np.array([c, c]), axis=1), 1e-9)
    dom3 = Domain(S, g3, "disk", R=0.42 * S)
    check("V3 disk / coarse tiles", dom3, lambda x: (x[:, 0] - c) / dom3.R, 0.025, rng_norm=2.0)

    print("CORE VALIDATION:", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--walks", type=int, default=512, help="walks per interface point")
    ap.add_argument("--walks-interior", type=int, default=128, help="walks per query point")
    args = ap.parse_args()
    run_validation(n_walks=args.walks, n_walks_int=args.walks_interior)


if __name__ == "__main__":
    main()
