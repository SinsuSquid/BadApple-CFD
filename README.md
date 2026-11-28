# BadApple-CFD

*Rule #86: If it exists, it runs Bad Apple!!* — now inside a real-time **2D C++/OpenMP Lattice Boltzmann (LBM) Computational Fluid Dynamics wind tunnel**, plotting signed vorticity ($\omega_z$).

| Reimu Silhouette & Shear Layer | Tumbling Apple Turbulent Wake | Vortex Street (`+x` Wind) |
|---|---|---|
| ![2D LBM Vorticity](prototype/2d_previews/preview_002.png) | ![2D LBM Apple Wake](prototype/2d_previews/preview_005.png) | ![2D LBM Vortex Street](prototype/2d_previews/preview_008.png) |

## Features

- **Zero-dependency streaming pipeline**: [run_2d.py](run_2d.py) streams raw grayscale frames from `ffmpeg` directly into [src/badapple_lbm.cpp](src/badapple_lbm.cpp) and pipes rendered RGB24 frames back to `ffmpeg` (with original AAC audio), leaving zero temporary frame files on disk.
- **D2Q9 TRT + Smagorinsky LES solver**: Two-Relaxation-Time collision ($\Lambda = 1/4$) with Smagorinsky subgrid turbulence model (`tau = 0.518`, `smag_c = 0.16`) for high-Reynolds-number stability without checkerboard artifacts.
- **Smooth morphing obstacles**: Temporal Noble-Torczynski partial bounce-back (`substeps = 18` per video frame) treats black pixels (`< 128`) as solid no-slip obstacles and white pixels as open fluid.
- **Open-channel wind tunnel**: `+x` uniform inflow (`u_wind = 0.085`), convective outflow, and free-slip top/bottom boundaries on a padded `624x488` grid cropped cleanly to `480x360` and upscaled `2x` to `960x720`.
- **Signed vorticity colormaps**: Computes $\omega_z = \partial_x v - \partial_y u$ with `icefire` (cyan/blue CCW vs fiery orange/gold CW) or `inferno` (`|\omega_z|`).

## Requirements

- `g++` with C++17 & OpenMP support (`-fopenmp`)
- `ffmpeg`
- Python 3 (standard library only — no `pip` packages required)
- Source video placed at `BadApple.mp4` (`480x360`, 30 fps) or passed via `--video`

## Usage

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# 10-second preview clip + 1-fps preview PNGs
python3 run_2d.py --start-frame 270 --num-frames 300 --out output/proto_2d_10s.mp4 --preview-dir cfd_work/preview_2d

# Full 6,572-frame render with audio
python3 run_2d.py --out output/badapple_2d_vorticity.mp4
```

### Key Options

| Flag | Default | Description |
|---|---|---|
| `--scale` | `2` | Output upscale factor (`2` -> `960x720`) |
| `--substeps` | `18` | LBM substeps per video frame |
| `--tau` | `0.518` | Base BGK/TRT relaxation time (controls viscosity / Re) |
| `--u-wind` | `0.085` | In-plane `+x` wind velocity (lattice units) |
| `--v-wind` | `0.0` | In-plane `y` wind velocity (lattice units) |
| `--cmap` | `icefire` | Colormap: `icefire` (signed $\omega_z$) or `inferno` ($\|\omega_z\|$) |
| `--vort-scale` | `0.030` | Vorticity saturation scale |
| `--gamma` | `0.60` | Colormap gamma curve |
| `--no-silhouette` | off | Render pure fluid vorticity without dark solid silhouette overlay |

## License

MIT — see [LICENSE](LICENSE).
