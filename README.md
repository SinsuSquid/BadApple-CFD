# BadApple-CFD

Computational Fluid Dynamics (CFD) vorticity visualizations of [BadApple.mp4](BadApple.mp4), featuring both a **fast continuous 2D C++/OpenMP Lattice Boltzmann solver** and a **3D OpenCFD OpenFOAM pipeline**.

| 2D C++/OpenMP LBM (`run_2d.py`) | 3D OpenFOAM (`run_pipeline.py`) |
|---|---|
| ![2D LBM Vorticity](prototype/2d_previews/preview_002.png) | ![3D OpenFOAM Vorticity](prototype/renders/vort_00000.png) |
| ![2D LBM Apple Wake](prototype/2d_previews/preview_005.png) | ![2D LBM Vortex Street](prototype/2d_previews/preview_008.png) |

---

## 1. Fast 2D C++/OpenMP LBM Solver (`run_2d.py`) — Recommended

Streams raw grayscale frames from `ffmpeg` directly into a custom **D2Q9 Two-Relaxation-Time (TRT) + Smagorinsky LES** Lattice Boltzmann solver ([src/badapple_lbm.cpp](src/badapple_lbm.cpp)) and streams rendered RGB24 signed vorticity ($\omega_z$) directly back to `ffmpeg` (~14 FPS at `960x720` on 12 CPU threads; full 6,572-frame video in ~8 minutes).

- **Physics**: Continuous in-plane `+x` wind tunnel (`624x488` padded grid with free-slip top/bottom boundaries and convective outflow), smooth temporal Noble-Torczynski partial bounce-back obstacles (`substeps=18`), and signed vorticity $\omega_z = \partial_x v - \partial_y u$.
- **Colormaps**: `icefire` (cyan/blue counter-clockwise vs fiery orange/gold clockwise vortices) or `inferno` (`|\omega_z|`).

```bash
# 10-second prototype with 1-fps preview PNGs
python3 run_2d.py --start-frame 270 --num-frames 300 --out output/proto_2d_10s.mp4 --preview-dir cfd_work/preview_2d

# Full 6,572-frame render with audio
python3 run_2d.py --out output/badapple_2d_vorticity.mp4
```

---

## 2. 3D OpenCFD OpenFOAM Pipeline (`run_pipeline.py`)

Per-frame 3D wind-tunnel simulation using OpenCFD OpenFOAM (`blockMesh` + `subsetMesh` + `pimpleFoam`/`simpleFoam` + `postProcess -func vorticity`):

- **Geometry**: Each `480x360` frame is mapped onto `x in [-2.0, 2.0]`, `y in [-1.5, 1.5]` with `margin_xy = 0.75` (`slip` outer walls). Black pixels (`< 128`) become solid no-slip prisms of **1.0 unit z-depth** (`z in [0.0, 1.0]`) in `+z` wind (`z in [-1.5, 5.5]`).
- **OpenFOAM Runtime Auto-Detection**: Detects native OpenFOAM on `PATH`, via `--openfoam-bashrc` / `FOAM_BASHRC`, or standard install directories (`/usr/lib/openfoam/*`, `/opt/openfoam*`, `~/OpenFOAM/*`), falling back to `podman` / `docker` (`docker.io/opencfd/openfoam-run:latest`).
- **Renderer**: Compiled C++ OpenMP renderer ([src/render_vorticity.cpp](src/render_vorticity.cpp)) computes wake projection (`z in [1.0, 3.0]`) or single `z`-slice (`slice_z`), overlays crisp silhouette edges (`--no-overlay` to disable), and encodes MP4 via `ffmpeg`.

```bash
# Prepare a 5-frame prototype clip without running OpenFOAM
python3 run_pipeline.py prepare --start-frame 300 --num-frames 5 --work-dir proto_work

# Solve & render via OpenCFD OpenFOAM (native or Podman)
python3 run_pipeline.py run --start-frame 300 --num-frames 5 --work-dir proto_work --workers 4

# Encode MP4 with original audio
python3 run_pipeline.py encode --work-dir proto_work --start-frame 300 --out output/proto_vorticity.mp4
```

---

## Tests

```bash
python3 -m unittest discover -s tests -v
```
