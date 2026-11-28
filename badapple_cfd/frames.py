"""Video frame extraction and 2D black/white obstacle mask sampling."""

from pathlib import Path
import subprocess
from PIL import Image

from .config import SimConfig


def extract_frames(
    video_path: Path,
    out_dir: Path,
    start_frame: int = 0,
    num_frames: int | None = None,
    stride: int = 1,
) -> list[Path]:
    """Extract PNG frames from video_path using ffmpeg.

    Frames are numbered 0-based (frame_00000.png, ...).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    filters = []
    if start_frame > 0 or num_frames is not None or stride > 1:
        cond_parts = [f"gte(n,{start_frame})"]
        if num_frames is not None:
            end_exclusive = start_frame + num_frames * stride
            cond_parts.append(f"lt(n,{end_exclusive})")
        if stride > 1:
            cond_parts.append(f"eq(mod(n-{start_frame},{stride}),0)")
        expr = "*".join(cond_parts)
        filters.append(f"select='{expr}'")

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_path)]
    if filters:
        cmd.extend(["-vf", ",".join(filters), "-fps_mode", "passthrough"])
    cmd.extend(["-start_number", "0", str(out_dir / "frame_%05d.png")])

    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("frame_*.png"))


def load_cell_mask(frame_path: Path, cfg: SimConfig) -> tuple[list[int], list[list[bool]]]:
    """Compute which mesh cells are fluid (not inside black silhouette) for a frame.

    Returns:
        fluid_cell_ids: List of OpenFOAM blockMesh cell indices (i + nx*(j + ny*k))
                        that are fluid. Black pixels inside z in [0, z_depth] are removed.
        solid_xy:       [ny][nx] boolean grid (True = solid black obstacle at that (x,y)).
    """
    im = Image.open(frame_path).convert("L")
    w_img, h_img = im.size
    raw = im.tobytes()

    nx, ny, nz = cfg.nx, cfg.ny, cfg.nz
    x0, dx = cfg.x_min, cfg.dx
    y0, dy = cfg.y_min, cfg.dy
    z0, dz = cfg.z_min, cfg.dz

    half_fw = 0.5 * cfg.frame_width
    half_fh = 0.5 * cfg.frame_height
    thresh = cfg.black_threshold

    # Precompute 2D (x, y) obstacle occupancy in image plane.
    # Image y=0 is top (+half_fh), y=h_img-1 is bottom (-half_fh).
    solid_xy: list[list[bool]] = [[False] * nx for _ in range(ny)]
    for j in range(ny):
        yc = y0 + (j + 0.5) * dy
        if yc < -half_fh or yc > half_fh:
            continue
        v_norm = (half_fh - yc) / cfg.frame_height  # 0 at top, 1 at bottom
        py = min(h_img - 1, max(0, int(v_norm * h_img)))
        row_off = py * w_img
        row = solid_xy[j]
        for i in range(nx):
            xc = x0 + (i + 0.5) * dx
            if xc < -half_fw or xc > half_fw:
                continue
            u_norm = (xc + half_fw) / cfg.frame_width
            px = min(w_img - 1, max(0, int(u_norm * w_img)))
            if raw[row_off + px] < thresh:
                row[i] = True

    # Determine k-layers inside z in [0, z_depth]
    solid_k = [
        (0.0 <= (z0 + (k + 0.5) * dz) <= cfg.z_depth)
        for k in range(nz)
    ]

    fluid_cell_ids: list[int] = []
    # blockMesh cell ordering: i fastest, then j, then k
    for k in range(nz):
        k_off = k * nx * ny
        if not solid_k[k]:
            fluid_cell_ids.extend(range(k_off, k_off + nx * ny))
        else:
            for j in range(ny):
                row = solid_xy[j]
                jk_off = k_off + j * nx
                for i in range(nx):
                    if not row[i]:
                        fluid_cell_ids.append(jk_off + i)

    return fluid_cell_ids, solid_xy
