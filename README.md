# Photometric Stereo — depth from normals via decomposed solvers

Research code for recovering surface **depth from surface-normal maps**
(normal integration, the last step of photometric stereo), with two coupled
contributions:

1. **Solver:** an extension of *Walk on Decomposed Subdomains* (WoDS,
   2026) from its published scope (Laplace, Dirichlet, zero source)
   to the normal-integration BVP — **Poisson source + inhomogeneous pure-Neumann
   flux** — removing the two failure modes of classical Walk on Stars on this
   problem (screening bias that flattens curved shape; anchor-mode variance).
2. **Model:** **discontinuity-aware integration by occlusion-signed component
   decomposition** — detect cut edges from normals alone, solve each component
   cleanly, then place components under occlusion-ordering sign constraints.

New readers: start with [`docs/theory.md`](docs/theory.md) — a beginner's
guide to every concept used here (PDEs, Poisson equations, boundary
conditions, random-walk solvers, subdomains, WoDS), with generated figures
(`docs/make_figures.py`), ending in a symbol → code cheat sheet.

## Headline results (astronomical quindrant, 192 px, GT normals, view +Z)

| method | corr | affine-relRMSE | Chamfer (% bbox diag) |
|---|---|---|---|
| **ours (components + signs)** | **0.816** | **10.1%** | **1.96** |
| BiNI k=2 (2022) | 0.763 | 11.1% | 665 (spikes; 10.1 clipped) |
| masked-CG (smooth model) | 0.594 | 13.9% | 3.47 |
| DCT / Frankot-Chellappa | 0.534 | 14.6% | 4.09 |
| WoSt screened σ=2e-3, 2000 walks | 0.165 | 17.0% | — (575 s) |
| WoSt anchored, 2000 walks | 0.121 | 17.6% | — (1859 s) |

Solver track (analytic dome, geometry never rasterized): the WoDS extension
reaches corr 0.9988 / relRMSE 1.28% / amplitude 1.000 at 8192 tabulation
walks — **beating the pixel-grid masked solve (3.56%)** via exact silhouette
geometry, with no screening anywhere. The tile-walk hybrid solves the
quindrant's smooth model to corr 0.60 in 6 s where classical WoSt needs
10+ minutes to reach 0.17.

Oracle decomposition of our discontinuity pipeline (what remains): with
oracle component *offsets* it reaches corr **0.950**; with oracle detection
too, **0.996**. Component *placement*, not detection, is the road to 0.9+.

**Caveats, disclosed:** single object/view; hyperparameters tuned on it
(held-out validation is the next task); orthographic projection throughout;
Auxiliary Edges (2024) not yet benchmarked (no public run here yet).

## Repository map

Current work (all typed, each module runs standalone):

| module | contents |
|---|---|
| `poissonDepth/wods_core.py` | WoDS as published: tiling, panels, WoS walker, co-edge tabulation, deterministic interface solve. Analytic validation V1–V3. |
| `poissonDepth/wods_extension.py` | **Our solver extension**: Poisson source + pure-Neumann flux; convex-Neumann walker (reflection, Green-weighted source/flux pickups, α=½ wall handling); pinned singular solve. Linear/quad/dome analytic problems. |
| `poissonDepth/hybrid_solver.py` | The tile architecture on the masked pixel grid: exact tile-Schur (validates plumbing to ~1e-9) and walk-tabulated interfaces (error ~ 1/√walks, no bias floor). |
| `poissonDepth/discontinuity.py` | **Our model contribution**: detect → decompose → place with occlusion signs. `DiscontinuityConfig` holds every hyperparameter. |
| `poissonDepth/evaluation.py` | GT extraction (orthographic raycast of any mesh) + metrics (corr, affine-relRMSE, amplitude, Chamfer) + one-command baseline table. |
| `poissonDepth/synth_ps.py` | Synthetic photometric stereo (lit renders with cast shadows → LS normal estimation) — the *realistic-input* protocol; naive and shadow-rejected estimators. |
| `poissonDepth/export_meshes.py` | Every method's reconstruction as gauge-aligned, tear-aware PLY meshes + a 3D contact sheet. |
| `poissonDepth/wost_integrate.py` | Classical screened/anchored WoSt via wosx (the baseline our solver work supersedes; kept for comparisons). |
| `poissonDepth/baselines.py`, `poissonDepth/main.py`, `poissonDepth/compare_sota.py` | DCT + masked-CG baselines, metrics/alignment helpers, BiNI loader (`external/bini`). |
| `poissonDepth/meshToDepth/orthographic_proj.py` | Orthographic rasterizer (embree): depth + face normals + mask from a mesh. |

Legacy DiLiGenT-era code at the repo top level (`solver*.py`, `load_file.py`,
`mesh_to_depth.py`) is unchanged; see `CLAUDE.md`.

## Running things

Use the venv python directly — `uv sync`/`uv run` prune the manually-installed
`wosx` package (see CLAUDE.md gotchas):

```bash
# solver track
.venv/bin/python -m poissonDepth.wods_core                 # WoDS core validation (V1–V3)
.venv/bin/python -m poissonDepth.wods_extension            # extension on linear/quad/dome
.venv/bin/python -m poissonDepth.wods_extension --kind dome --walks 8192
.venv/bin/python -m poissonDepth.hybrid_solver             # tile-Schur + tile-walk checks

# model track
.venv/bin/python -m poissonDepth.discontinuity             # quindrant demo (corr ≈ 0.816)
.venv/bin/python -m poissonDepth.evaluation                # full baseline table + Chamfer
.venv/bin/python -m poissonDepth.evaluation --mesh fence.obj --res 256
.venv/bin/python -m poissonDepth.export_meshes             # PLY meshes for inspection
```

## Evaluation protocol notes (hard-won)

- **Two input protocols matter.** Clean rasterized GT normals isolate the
  integrator (the literature standard); PS-estimated normals from lit renders
  (`synth_ps.py`) reproduce the original pipeline, where cast shadows corrupt
  thin structures — method rankings can *invert* between the two (measured on
  the fence). Report both; a naive-LS-only protocol is not defensible — one
  line of shadow rejection collapses its corruption (15.2° → 0.1° mean error).
- **Correlation alone is misleading** on jump-rich objects: it is affine-
  invariant and outlier-tolerant, so magnitude blow-ups go unpunished (BiNI:
  corr 0.76 with 98% of pixels >0.5 units wrong). Always pair it with Chamfer
  (and inspect the exported meshes).
- **Gauge:** depth from normals is recoverable only up to a constant (pure
  Neumann); all metrics gauge-align first, identically for every method.

## Open threads (priority order)

1. **Robin extension of WoDS** — the next milestone. Robin walls
   (`a·u + b·∂u/∂n = h`) complete the boundary-condition family at the
   tabulated-operator level (pointwise Robin walkers exist — "Walkin' Robin",
   2024 — operator-level Robin does not). First experiment: analytic
   Robin solutions on the disk harness in `wods_extension.py`.
2. Differentiability of the tabulated operators (derivatives w.r.t. boundary
   data are the operator itself; the content is ∂/∂(a,b) and shape
   derivatives), then simulation demos: implicit-Euler diffusion time-stepping
   = a screened solve per step on fixed geometry — tabulate once, step cheap.
3. Held-out validation of the single-view method: more views + new objects,
   hyperparameters frozen; then an intricate-object benchmark with all
   baselines incl. Auxiliary Edges.
4. Component placement toward the 0.95 oracle bound (five attempts plateau at
   ~0.81 — see CLAUDE.md for what was tried).
