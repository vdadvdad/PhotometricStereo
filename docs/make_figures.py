"""Generate the small pedagogical figures embedded in docs/theory.md.

Run:  .venv/bin/python docs/make_figures.py     (writes docs/figures/*.png)

Every figure is intentionally minimal: one idea per image, no real data.
"""
from __future__ import annotations

import os
import os.path as osp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle

OUT = osp.join(osp.dirname(osp.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 110})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(osp.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def solve_1d(f, u0, u1, n=101):
    """Solve u'' = -f on [0,1] with Dirichlet ends (simple tridiagonal)."""
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = 1, -2, 1
        b[i] = -f(x[i]) * h * h
    A[0, 0] = A[-1, -1] = 1
    b[0], b[-1] = u0, u1
    return x, np.linalg.solve(A, b)


# fig1 — Laplace vs Poisson in 1D: the membrane and the load
def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True)
    x, u = solve_1d(lambda t: 0.0, 0.0, 1.0)
    axs[0].plot(x, u, "b-")
    axs[0].set_title("Laplace  u'' = 0\n(no source: straight/smoothest)")
    x, u = solve_1d(lambda t: 25.0 * np.exp(-((t - 0.45) / 0.08) ** 2), 0.0, 1.0)
    axs[1].plot(x, u, "b-")
    axs[1].plot(x, x, "k--", lw=0.8, label="no-source solution")
    axs[1].annotate("source f pushes\nthe membrane up", xy=(0.45, 1.05),
                    xytext=(0.05, 1.15), arrowprops=dict(arrowstyle="->"))
    axs[1].set_title("Poisson  u'' = -f\n(a load bulges it)")
    axs[1].legend(loc="lower right", fontsize=9)
    for a in axs:
        a.plot([0, 1], [0, 1], "ko", ms=5)
        a.set_xlabel("x")
    axs[0].set_ylabel("u")
    save(fig, "fig1_laplace_vs_poisson.png")


# fig2 — the boundary-condition menu on a heated rod
def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
    f = lambda t: 4.0  # gentle uniform heating so curves are interesting
    x, u = solve_1d(f, 1.0, 0.2)
    axs[0].plot(x, u, "b-")
    axs[0].plot([0, 1], [1.0, 0.2], "rs", ms=8)
    axs[0].set_title("Dirichlet: u = g\nends PINNED to known values")
    # Neumann at left end: u'(0) = 0 (insulated). Solve with ghost condition.
    n = 101
    xx = np.linspace(0, 1, n)
    h = xx[1] - xx[0]
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = 1, -2, 1
        b[i] = -f(xx[i]) * h * h
    A[0, 0], A[0, 1] = -1, 1  # u'(0)=0
    b[0] = 0.0
    A[-1, -1] = 1
    b[-1] = 0.2
    u = np.linalg.solve(A, b)
    axs[1].plot(xx, u, "b-")
    axs[1].plot([1], [0.2], "rs", ms=8)
    axs[1].annotate("slope fixed here (u' = h);\nthe VALUE is free",
                    xy=(0.0, u[0]), xytext=(0.22, 1.0),
                    arrowprops=dict(arrowstyle="->"))
    axs[1].set_title("Neumann: u' = h\nSLOPE prescribed, value free")
    # Robin at left: u'(0) = a (u(0) - 0.5): leaky wall toward outside temp 0.5
    a = 3.0
    A[0, 0], A[0, 1] = -(1 + a * h), 1
    b[0] = -a * h * 0.5
    u = np.linalg.solve(A, b)
    axs[2].plot(xx, u, "b-")
    axs[2].plot([1], [0.2], "rs", ms=8)
    axs[2].axhline(0.5, color="gray", ls=":", lw=1)
    axs[2].annotate("wall leaks toward\noutside temp (gray)",
                    xy=(0.0, u[0]), xytext=(0.28, u[0] + 0.14),
                    arrowprops=dict(arrowstyle="->"))
    axs[2].set_title("Robin: a·u + b·u' = h\na LEAKY wall (mix of both)")
    for ax in axs:
        ax.set_xlabel("x")
    axs[0].set_ylabel("temperature u")
    save(fig, "fig2_boundary_conditions.png")


# fig3 — the mean value property (the bridge to random walks)
def fig3():
    n = 240
    lin = np.linspace(-1.2, 1.2, n)
    X, Y = np.meshgrid(lin, lin)
    U = X * X - Y * Y  # harmonic
    cx, cy, r = 0.25, 0.15, 0.6
    th = np.linspace(0, 2 * np.pi, 720)
    ring = (cx + r * np.cos(th)) ** 2 - (cy + r * np.sin(th)) ** 2
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(U, extent=[-1.2, 1.2, -1.2, 1.2], origin="lower",
                   cmap="coolwarm")
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), "k-")
    ax.plot([cx], [cy], "ko")
    ax.set_title(f"harmonic u = x²−y²:  u(center) = {cx**2 - cy**2:.4f}\n"
                 f"average of u on the circle = {ring.mean():.4f}")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig3_mean_value.png")


# fig4 — Walk on Spheres: jump on the largest empty circle, repeat
def fig4():
    th = np.linspace(0, 2 * np.pi, 400)
    bx = np.cos(th) * (1 + 0.25 * np.cos(3 * th))
    by = np.sin(th) * (1 + 0.25 * np.cos(3 * th))
    bpts = np.stack([bx, by], 1)

    def dist(p):
        return np.min(np.linalg.norm(bpts - p, axis=1))

    def walk(seed):
        rng = np.random.default_rng(seed)
        p = np.array([0.15, -0.1])
        pts, radii = [p.copy()], []
        for _ in range(12):
            r = dist(p) * 0.92  # stay strictly inside for a clean picture
            if r < 0.05:
                break
            radii.append(r)
            ang = rng.uniform(0, 2 * np.pi)
            p = p + r * np.array([np.cos(ang), np.sin(ang)])
            pts.append(p.copy())
        return np.array(pts), radii

    path, radii = next((pr for pr in (walk(s) for s in range(200))
                        if len(pr[0]) >= 6))
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot(bx, by, "k-", lw=2)
    for c, r in zip(path[:-1], radii):
        ax.add_patch(Circle(c, r, fill=False, color="tab:blue", lw=0.9,
                            alpha=0.7))
    ax.plot(path[:, 0], path[:, 1], "o-", color="tab:red", ms=4, lw=1.4)
    ax.plot(path[0, 0], path[0, 1], "ks", ms=8)
    ax.annotate("start x\n(where we want u)", xy=path[0],
                xytext=(-1.45, 1.05), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("walk reaches the ε-shell:\nread the boundary value there",
                xy=path[-1], xytext=(0.15, -1.5), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(-1.65, 1.5)
    ax.set_title("Walk on Spheres: hop to a random point on the\n"
                 "LARGEST circle that fits — no grid anywhere")
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig4_walk_on_spheres.png")


# fig5 — Walk on Stars: Neumann walls are mirrors
def fig5():
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.add_patch(Rectangle((0, 0), 4, 2.2, fill=False, lw=2))
    ax.plot([0, 4], [0, 0], color="tab:blue", lw=5)
    ax.plot([0, 0, 4], [2.2, 0, 0][:2] + [0], lw=0)  # noop keep-axis
    for x0, x1, y in ((0, 4, 2.2),):
        ax.plot([x0, x1], [y, y], color="tab:red", lw=5)
    ax.plot([0, 0], [0, 2.2], color="tab:red", lw=5)
    ax.plot([4, 4], [0, 2.2], color="tab:red", lw=5)
    pts = np.array([[1.0, 1.4], [1.6, 0.55], [2.1, 0.0], [2.5, 0.75],
                    [3.1, 0.0], [3.4, 0.9], [3.75, 2.2]])
    ax.plot(pts[:, 0], pts[:, 1], "o-", color="black", ms=4)
    ax.plot(pts[0, 0], pts[0, 1], "ks", ms=8)
    for i in (2, 4):
        ax.annotate("bounce (mirror)\n+ collect flux h", xy=pts[i],
                    xytext=(pts[i, 0] - 0.55, pts[i, 1] - 0.62), fontsize=9,
                    arrowprops=dict(arrowstyle="->"))
    ax.annotate("absorbed: read value", xy=pts[-1],
                xytext=(2.0, 2.45), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.text(2.0, -0.28, "Neumann wall (blue): REFLECTS the walker",
            color="tab:blue", ha="center")
    ax.text(2.0, 2.75, "Dirichlet wall (red): ABSORBS the walker",
            color="tab:red", ha="center")
    ax.set_xlim(-0.4, 4.4)
    ax.set_ylim(-0.6, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Walk on Stars: mixed walls")
    save(fig, "fig5_walk_on_stars.png")


# fig6 — WoDS: tiles, doors, and the reusable exit table
def fig6():
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for i in range(3):
        for j in range(2):
            ax.add_patch(Rectangle((i * 2, j * 2), 2, 2, fill=False, lw=1.5))
    ax.add_patch(Rectangle((2, 0), 2, 2, color="tab:blue", alpha=0.10))
    # panels: tick marks on the shared edges
    for x in (2, 4):
        for y in np.linspace(0, 2, 5):
            ax.plot([x - 0.06, x + 0.06], [y, y], "k-", lw=1)
    for y in (2,):
        for x in np.linspace(2, 4, 5):
            ax.plot([x, x], [y - 0.06, y + 0.06], "k-", lw=1)
    start = np.array([2.0, 1.0])
    ax.plot(*start, "ks", ms=9)
    for end, p_lbl, off in (((4.0, 1.4), "0.55", (0.1, 0.05)),
                            ((3.2, 2.0), "0.30", (0.05, 0.14)),
                            ((2.0, 0.35), "0.15", (-0.5, -0.05))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                     mutation_scale=16, color="tab:red",
                                     lw=1.6,
                                     connectionstyle="arc3,rad=-0.25"))
        ax.text(end[0] + off[0], end[1] + off[1], p_lbl, color="tab:red",
                fontsize=10)
    ax.text(3.0, -0.5, "walker enters at a door panel;\n"
            "the table records WHERE it exits", ha="center", fontsize=9)
    ax.text(3.0, 4.35, "WoDS: measure each tile's door→door exit table ONCE"
            " (with short walks),\nthen solving the whole domain = one small"
            " deterministic system on the doors", ha="center", fontsize=10)
    ax.set_xlim(-0.3, 6.3)
    ax.set_ylim(-0.7, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig6_wods_tiles.png")


# fig7 — screening: keeps detail, crushes broad shape
def fig7():
    n = 401
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]

    def solve(sig):
        A = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(1, n - 1):
            A[i, i - 1], A[i, i + 1] = 1, 1
            A[i, i] = -2 - sig * h * h
            b[i] = 0.0
        mid = n // 2
        b[mid] = -1.0  # point source
        A[0, 0] = A[-1, -1] = 1
        return np.linalg.solve(A, b)

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for sig, c, lbl in ((0.0, "tab:blue", "σ = 0 (true Poisson)"),
                        (2000.0, "tab:red", "σ > 0 (screened)")):
        u = solve(sig)
        axs[0].plot(x, u / u.max(), c, label=lbl)
    axs[0].set_title("response to one point source")
    axs[0].legend(fontsize=9)
    k = np.linspace(0.1, 12, 300)
    for sig, c in ((0.0, "tab:blue"), (9.0, "tab:red")):
        axs[1].plot(k, k**2 / (k**2 + sig), c)
    axs[1].set_title("gain  k²/(k²+σ):  broad shapes (small k)\n"
                     "are CRUSHED — screening is a high-pass filter")
    axs[1].set_xlabel("spatial frequency k")
    axs[1].set_ylim(0, 1.05)
    save(fig, "fig7_screening.png")


if __name__ == "__main__":
    fig1(), fig2(), fig3(), fig4(), fig5(), fig6(), fig7()
