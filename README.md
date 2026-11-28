# BadApple-CFD

*Rule #86: If it exists, it runs Bad Apple!!* — now inside a real-time **2D C++/OpenMP Lattice Boltzmann (LBM) Computational Fluid Dynamics wind tunnel**, plotting signed vorticity ($\omega_z$).

**[Watch the full render on YouTube](https://youtu.be/ljF01uqiWvA)**

| Reimu Silhouette & Shear Layer | Tumbling Apple Turbulent Wake | Vortex Street (`+x` Wind) |
|---|---|---|
| ![2D LBM Vorticity](prototype/2d_previews/preview_002.png) | ![2D LBM Apple Wake](prototype/2d_previews/preview_005.png) | ![2D LBM Vortex Street](prototype/2d_previews/preview_008.png) |

## Physical Simulation Model

[src/badapple_lbm.cpp](src/badapple_lbm.cpp) solves the weakly compressible 2D Navier–Stokes equations continuously across all video frames using the **D2Q9 Lattice Boltzmann Method** ($\Delta x = \Delta t = 1$, speed of sound $c_s^2 = 1/3$):

1. **Equilibrium & Reynolds Number**:
   - Standard D2Q9 equilibrium:
     $$f_q^{\text{eq}}(\rho, \mathbf{u}) = w_q \rho \left(1 + 3(\mathbf{c}_q \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_q \cdot \mathbf{u})^2 - \frac{3}{2}|\mathbf{u}|^2\right)$$
   - Base kinematic viscosity $\nu_0 = c_s^2(\tau_0 - \tfrac{1}{2}) = 0.006$ lattice units (`tau = 0.518`), giving $\mathrm{Re} = U L / \nu_0 \approx 1400\text{–}3000$ at `u_wind = 0.085` for typical silhouette feature sizes $L \approx 100\text{–}200\text{ px}$.

2. **Two-Relaxation-Time (TRT) + Smagorinsky LES**:
   - Distributions are split into symmetric ($f_q^+$) and antisymmetric ($f_q^-$) modes with magic parameter $\Lambda = (\tau^+ - \tfrac{1}{2})(\tau^- - \tfrac{1}{2}) = \frac{1}{4}$ to suppress odd–even checkerboard oscillations at pixelated boundaries.
   - Local **Smagorinsky LES** eddy viscosity stabilizes high-Re shear layers from the non-equilibrium stress tensor magnitude $|\Pi|$ (`smag_c = 0.16`):
     $$\tau_{\text{eff}} = \frac{1}{2}\left(\tau_0 + \sqrt{\tau_0^2 + 18 C_s^2 |\Pi| / \rho}\right)$$

3. **Morphing Solid Obstacles (Noble–Torczynski Partial Bounce-Back)**:
   - Frame luminance maps smoothly to solid fraction $B \in [0, 1]$ (`0` = white open fluid, `1` = black solid obstacle) and linearly interpolates $B(\alpha) = (1 - \alpha)B_{t-1} + \alpha B_t$ across `substeps = 18` substeps per video frame so fast silhouette transitions stir fluid smoothly without pressure shockwaves.
   - Collision blends fluid TRT relaxation and bounce-back via $B_w = \frac{B(\tau_{\text{eff}} - 0.5)}{(1 - B) + (\tau_{\text{eff}} - 0.5)}$.

4. **Wind Tunnel Domain & Boundary Conditions**:
   - The `480x360` video plane is embedded in a padded `624x488` channel (`64` px upstream, `80` px downstream, `64` px top/bottom open bypass margins so 100%-black frames never choke the flow):
     - **Inlet (`x = 0`)**: Uniform equilibrium wind $\mathbf{u} = (0.085, 0)$
     - **Outlet (`x = nx - 1`)**: Zero-gradient convective outflow
     - **Top / Bottom (`y = 0, ny - 1`)**: Free-slip specular reflection
   - Output is cropped to the central `480x360` viewport and bilinearly upscaled `2x` to `960x720`.

5. **Vorticity Calculation**:
   - Out-of-plane vorticity is computed by central finite differences $\omega_z = \frac{\partial u_y}{\partial x} - \frac{\partial u_x}{\partial y}$ and mapped to `icefire` (cyan/blue counter-clockwise vs. fiery orange/gold clockwise) or `inferno` ($|\omega_z|$).

## Pipeline & Performance

- **Zero-dependency streaming**: [run_2d.py](run_2d.py) pipes raw grayscale frames from `ffmpeg` into `build/badapple_lbm` and streams rendered RGB24 frames straight back to `ffmpeg` (muxed with original AAC audio) with zero intermediate frame files on disk.
- **Measured full-video benchmark** (12-thread AMD Ryzen 5 7535U, `960x720` @ 30 fps): all **6,572 frames** solved and encoded in **540.33s** (`12.16 FPS`).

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
