"""Export every integrator's quindrant reconstruction as an inspectable mesh.

Standalone: run with the venv python directly (avoids uv pruning wosx):

    .venv/bin/python -m poissonDepth.export_meshes            # all fast methods
    .venv/bin/python -m poissonDepth.export_meshes --res 256
    .venv/bin/python -m poissonDepth.export_meshes --wost     # adds screened WoSt (slow)

Outputs into results/poisson/meshes/:
  quindrant_<method>.ply      gauge-aligned heightfield meshes (drop them all in
                              one MeshLab/Blender session; same frame and scale)
  quindrant_ours_components_colored.ply   our result, vertex-colored by component
  meshes_contact_sheet.png    3D renders of every method, two viewpoints

Triangulation is TEAR-AWARE: triangles whose edges span a depth jump larger
than --tear (default: 8x median in-mask depth step) are dropped, so genuine
discontinuities show as tears rather than rubber-sheet webbing.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

import numpy as np

_REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trimesh

from poissonDepth.meshToDepth.orthographic_proj import rasterize_orthographic
from poissonDepth.baselines import integrate_masked_poisson
from poissonDepth.main import align_depth, metrics, integrate_dct, QUINTANT_OBJ, pick_view
from poissonDepth.compare_sota import _load_bini, _flip_front
from poissonDepth.discontinuity import integrate_components_signs

OUT = osp.join(_REPO, "results", "poisson", "meshes")


# --------------------------------------------------------------------------- #
# heightfield -> tear-aware mesh
# --------------------------------------------------------------------------- #
def heightfield_mesh(depth, mask, intr, tear, vertex_colors=None):
    H, W = mask.shape
    ok = mask & np.isfinite(depth)
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.where(ok)
    idx[ys, xs] = np.arange(ys.size)
    X = (xs - intr.cx) / intr.scale
    Y = -(ys - intr.cy) / intr.scale
    Z = depth[ys, xs]
    verts = np.stack([X, Y, Z], axis=1)
    faces = []
    for i in range(H - 1):
        for j in range(W - 1):
            a, b_, c, d_ = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            if a >= 0 and b_ >= 0 and c >= 0:
                z3 = (verts[a, 2], verts[b_, 2], verts[c, 2])
                if max(z3) - min(z3) < tear:
                    faces.append((a, c, b_))
            if b_ >= 0 and c >= 0 and d_ >= 0:
                z3 = (verts[b_, 2], verts[c, 2], verts[d_, 2])
                if max(z3) - min(z3) < tear:
                    faces.append((b_, c, d_))
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)
    if vertex_colors is not None:
        m.visual.vertex_colors = vertex_colors[ys, xs]
    return m


def render_meshes(entries, path):
    n = len(entries)
    fig = plt.figure(figsize=(7.2 * 2, 3.6 * n))
    for row, (name, mesh, corr) in enumerate(entries):
        v, f = mesh.vertices, mesh.faces
        for col, (elev, azim) in enumerate(((28, -55), (12, -115))):
            ax = fig.add_subplot(n, 2, row * 2 + col + 1, projection="3d")
            ax.plot_trisurf(v[:, 0], v[:, 1], f, v[:, 2], cmap="viridis",
                            linewidth=0, antialiased=False, shade=True)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            zr = float(v[:, 2].max() - v[:, 2].min())
            xr = float(v[:, 0].max() - v[:, 0].min())
            try:
                ax.set_box_aspect((xr, float(v[:, 1].max() - v[:, 1].min()), max(zr, 0.15 * xr)))
            except Exception:
                pass
            if col == 0:
                t = name if corr is None else f"{name}  (corr {corr:.3f})"
                ax.set_title(t, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", type=int, default=192)
    ap.add_argument("--wost", action="store_true", help="also run screened WoSt (slow)")
    ap.add_argument("--tear", type=float, default=None,
                    help="depth-jump threshold for dropping triangles (world units)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    name, Rv = pick_view(QUINTANT_OBJ)
    r = rasterize_orthographic(QUINTANT_OBJ, args.res, args.res, extrinsic=(Rv, np.zeros(3)))
    gt, mask, scale, intr = r.depth, r.mask, r.intrinsics.scale, r.intrinsics
    dz = []
    for sh in ((0, 1), (1, 0)):
        a = gt[:-sh[0] or None, :-sh[1] or None]
        b_ = gt[sh[0]:, sh[1]:]
        m2 = mask[:-sh[0] or None, :-sh[1] or None] & mask[sh[0]:, sh[1]:]
        dz.append(np.abs(a - b_)[m2])
    tear = args.tear if args.tear else 8.0 * float(np.median(np.concatenate(dz)))
    print(f"view {name} res={args.res} tear-threshold={tear:.4f} world units")

    results = {}
    results["GT"] = (gt, None, None)

    d = integrate_dct(r.normals, mask, scale)
    results["DCT"] = (d, None, None)
    d = integrate_masked_poisson(r.normals, mask, scale)
    results["masked-CG"] = (d, None, None)
    bini = _load_bini()
    nb = _flip_front(r.normals)
    for k in (0, 2):
        out = bini(nb, mask, k=k, max_iter=(2 if k == 0 else 100), tol=1e-5)
        dep = out[0] if isinstance(out, tuple) else out
        dm = np.full(mask.shape, np.nan)
        dm[mask] = dep[mask] if dep.shape == mask.shape else dep
        results[f"BiNI-k{k}"] = (dm, None, None)
    res_ours = integrate_components_signs(r.normals, mask, scale)
    results["ours-components-signs"] = (res_ours.depth, res_ours.components, None)
    if args.wost:
        from poissonDepth.wost_integrate import integrate_wost
        results["WoSt-screened"] = (integrate_wost(r.normals, mask, scale,
                                                   n_walks=512, sigma=2e-3, subsample=2), None, None)

    # extra: BiNI-k2 clipped to the GT depth range (its raw output is needle-
    # scaled; the clipped variant makes its surface body inspectable)
    results["BiNI-k2-clipped"] = (results["BiNI-k2"][0], None, "clip")

    entries = []
    for tag, (depth, cmap_, flag) in results.items():
        if tag == "GT":
            za, corr = gt, None
        else:
            valid = mask & np.isfinite(depth)
            za, _f = align_depth(depth, gt, valid)
            if flag == "clip":
                za = np.clip(za, float(np.nanmin(gt[mask])), float(np.nanmax(gt[mask])))
            corr = metrics(za, gt, valid)["corr"]
        # per-method tear: a wildly-scaled output (e.g. BiNI) still gets an
        # inspectable surface, torn relative to its OWN depth-step statistics
        dzs = []
        for sh in ((0, 1), (1, 0)):
            a = za[:-sh[0] or None, :-sh[1] or None]
            b2 = za[sh[0]:, sh[1]:]
            m2 = mask[:-sh[0] or None, :-sh[1] or None] & mask[sh[0]:, sh[1]:]
            dzs.append(np.abs(a - b2)[m2])
        dzs = np.concatenate(dzs)
        tear_m = max(tear, 8.0 * float(np.median(dzs[np.isfinite(dzs)])))
        mesh = heightfield_mesh(za, mask, intr, tear_m)
        path = osp.join(OUT, f"quindrant_{tag}.ply")
        mesh.export(path)
        print(f"  {tag:<22} corr={'---' if corr is None else f'{corr:.4f}'}  "
              f"verts={len(mesh.vertices)} faces={len(mesh.faces)} -> {path}")
        entries.append((tag, mesh, corr))
        if cmap_ is not None:
            rng = np.random.default_rng(0)
            palette = rng.integers(60, 255, size=(int(cmap_.max()) + 2, 3))
            colors = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
            colors[..., :3] = palette[np.clip(cmap_, 0, None)]
            colors[..., 3] = 255
            cm = heightfield_mesh(za, mask, intr, tear, vertex_colors=colors)
            cpath = osp.join(OUT, "quindrant_ours_components_colored.ply")
            cm.export(cpath)
            print(f"  {'ours (colored comps)':<22} -> {cpath}")

    sheet = osp.join(OUT, "meshes_contact_sheet.png")
    render_meshes(entries, sheet)
    print(f"contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
