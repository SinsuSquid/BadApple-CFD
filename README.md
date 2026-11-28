# BadApple-CFD (OpenCFD / OpenFOAM)

Per-frame 3D wind-tunnel CFD simulation and vorticity visualization for [BadApple.mp4](BadApple.mp4).

![BadApple OpenFOAM Vorticity Prototype](prototype/renders/vort_00000.png)

## Physics & Coordinate System

- **2D Obstacle Plane**: Each video frame (`480x360`, 4:3) is mapped onto `x in [-2.0, 2.0]`, `y in [-1.5, 1.5]`.
- **Solid vs Fluid**: White pixels (`>= 128`) are open air; black pixels (`< 128`) are extruded as solid no-slip prisms of **1.0 unit z-depth** (`z in [0.0, 1.0]`).
- **Wind Direction**: Uniform wind `U = (0, 0, 1)` enters at `z = -1.5` and blows in the **`+z`** direction past the obstacle toward the outlet (`z = 5.5`), with open-air lateral margin (`margin_xy = 0.75`) and `slip` tunnel walls so even 100%-black frames never choke the incompressible domain.
- **OpenFOAM Representation**:
  - Single-block structured hexahedral `blockMesh` (zero non-orthogonality / zero skewness).
  - Exact per-frame obstacle carving via `constant/polyMesh/sets/fluidCells` + `subsetMesh fluidCells -patch obstacleWall -overwrite`.
  - Solvable with transient `pimpleFoam` (vortex shedding) or steady `simpleFoam`, followed by `postProcess -func vorticity` and `postProcess -func writeCellCentres`.
- **OpenFOAM Runtime Auto-Detection**: Automatically detects native OpenFOAM on `PATH`, via `--openfoam-bashrc` / `FOAM_BASHRC`, or standard install paths (`/usr/lib/openfoam/*`, `/opt/openfoam*`, `~/OpenFOAM/*`), and falls back to `podman` / `docker` (`docker.io/opencfd/openfoam-run:latest`).
- **Vorticity Rendering**: Compiled C++ OpenMP renderer (`src/render_vorticity.cpp`) computes `|omega|` (or signed `omega_z`) across either a downstream wake projection (`z in [1.0, 3.0]`) or a `z`-slice (`z = 1.25`), overlays crisp silhouette edges (disable with `--no-overlay`), and encodes MP4 with original audio via `ffmpeg`.

## Quick Start

```bash
# 1. Verify unit tests & C++ renderer
python3 -m unittest discover -s tests -v

# 2. Prepare a 5-frame prototype clip (around frame 300) without running OpenFOAM
python3 run_pipeline.py prepare --start-frame 300 --num-frames 5 --work-dir proto_work

# 3. Run the prototype clip using OpenCFD OpenFOAM (native or Podman, e.g. docker.io/opencfd/openfoam-run:latest)
python3 run_pipeline.py run --start-frame 300 --num-frames 5 --work-dir proto_work --workers 4

# 4. Assemble prototype MP4 with audio
python3 run_pipeline.py encode --work-dir proto_work --start-frame 300 --out output/proto_vorticity.mp4
```

## Full 6,572-Frame Run

```bash
python3 run_pipeline.py run --workers 6 --nx 80 --ny 60 --nz 70 --work-dir full_work
python3 run_pipeline.py encode --work-dir full_work --out output/badapple_vorticity.mp4
```
