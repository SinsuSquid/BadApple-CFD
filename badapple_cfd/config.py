"""Configuration for the BadApple OpenFOAM (OpenCFD) vorticity pipeline."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class SimConfig:
    video_path: str = "BadApple.mp4"
    work_dir: str = "cfd_work"

    # Frame coordinate plane (4:3 aspect ratio matching 480x360 BadApple.mp4)
    # Each black pixel in the 2D frame becomes a solid prism of z-depth = 1.0 unit
    # spanning z in [0.0, z_depth]. Wind blows in +z.
    frame_width: float = 4.0
    frame_height: float = 3.0
    z_depth: float = 1.0

    # Open-air margin around the frame plane so 100%-black frames never choke the duct
    margin_xy: float = 0.75
    z_upstream: float = 1.5
    z_downstream: float = 4.5

    # Structured blockMesh grid resolution across the full tunnel domain
    nx: int = 80
    ny: int = 60
    nz: int = 70

    # Threshold [0..255]: pixel < threshold => black (filled solid), >= threshold => white (blank)
    black_threshold: int = 128

    # Physics & solver settings
    solver: str = "pimpleFoam"  # "pimpleFoam" (transient) or "simpleFoam" (steady)
    u_inlet: float = 1.0
    nu: float = 0.005  # Kinematic viscosity -> Re ~ 200..600

    # pimpleFoam settings
    end_time: float = 3.0
    delta_t: float = 0.025
    max_co: float = 0.85

    # simpleFoam settings
    simple_iters: int = 150

    # Vorticity rendering settings
    render_mode: str = "wake_projection"  # "wake_projection" or "slice"
    slice_z: float = 1.25
    proj_z_min: float = 1.0
    proj_z_max: float = 3.0
    field_component: str = "mag"  # "mag" (|omega|) or "z" (signed omega_z)
    colormap: str = "inferno"  # "inferno", "viridis", "plasma", "coolwarm"
    vmax: float = 12.0  # Colorbar saturation value (auto-scaled if <= 0)
    gamma: float = 0.65
    overlay_silhouette: bool = True
    out_width: int = 960
    out_height: int = 720

    # Execution settings
    workers: int = 6
    keep_cases: bool = False
    openfoam_image: str = "docker.io/opencfd/openfoam-run:latest"
    openfoam_bashrc: str | None = None

    @property
    def x_min(self) -> float:
        return -0.5 * self.frame_width - self.margin_xy

    @property
    def x_max(self) -> float:
        return 0.5 * self.frame_width + self.margin_xy

    @property
    def y_min(self) -> float:
        return -0.5 * self.frame_height - self.margin_xy

    @property
    def y_max(self) -> float:
        return 0.5 * self.frame_height + self.margin_xy

    @property
    def z_min(self) -> float:
        return -self.z_upstream

    @property
    def z_max(self) -> float:
        return self.z_depth + self.z_downstream

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.ny

    @property
    def dz(self) -> float:
        return (self.z_max - self.z_min) / self.nz

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "SimConfig":
        return cls(**json.loads(path.read_text()))
