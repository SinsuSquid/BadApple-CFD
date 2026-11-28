# BadApple-CFD

Real-time **2D C++/OpenMP Lattice Boltzmann (LBM) CFD solver** & signed vorticity visualizer for [BadApple.mp4](BadApple.mp4).

| Reimu Silhouette & Shear Layer | Tumbling Apple Turbulent Wake | Vortex Street (`+x` Wind) |
|---|---|---|
| ![2D LBM Vorticity](prototype/2d_previews/preview_002.png) | ![2D LBM Apple Wake](prototype/2d_previews/preview_005.png) | ![2D LBM Vortex Street](prototype/2d_previews/preview_008.png) |

## How It Works

[run_2d.py](run_2d.py) streams raw grayscale frames from `ffmpeg` directly into [src/badapple_lbm.cpp](src/badapple_lbm.cpp) and pipes rendered RGB24 frames back to `ffmpeg` with zero intermediate disk frames (~14 FPS at `960x720` on 12 CPU threads):

- **Solver**: D2Q9 Two-Relaxation-Time (TRT, $\Lambda = 1/4$) Lattice Boltzmann with Smagorinsky LES subgrid viscosity (`tau = 0.518`, `smag_c = 0.16`).
- **Moving Obstacles**: Smooth temporal Noble-Torczynski partial bounce-back (`substeps = 18` per video frame) converts black pixels (`< 128`) into solid no-slip obstacles while white pixels remain open fluid.
- **Boundary Conditions**: `+x` uniform wind inlet (`u_wind = 0.085`), convective outflow, and free-slip top/bottom margins (`624x488` padded tunnel cropped cleanly to `480x360` -> upscaled `2x` to `960x720`).
- **Vorticity Plot**: Computes signed $\omega_z = \partial_x v - \partial_y u$ with `icefire` (cyan/blue CCW vs fiery orange/gold CW) or `inferno` (`|\omega_z|`) colormaps.

## Usage

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# 10-second prototype with 1-fps preview PNGs
python3 run_2d.py --start-frame 270 --num-frames 300 --out output/proto_2d_10s.mp4 --preview-dir cfd_work/preview_2d

# Full 6,572-frame render with audio (~8 min)
python3 run_2d.py --out output/badapple_2d_vorticity.mp4
```
