"""End-to-end orchestration for BadApple OpenFOAM (OpenCFD) vorticity simulation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import glob
import os
import shutil
import subprocess
import time
from PIL import Image, ImageChops

from .config import SimConfig
from .frames import extract_frames
from .openfoam_case import create_base_case, prepare_frame_case


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CPP_SRC = PROJECT_ROOT / "src" / "render_vorticity.cpp"
CPP_BIN = PROJECT_ROOT / "build" / "render_vorticity"

OPENFOAM_BASHRC_PATTERNS = (
    "/usr/lib/openfoam/openfoam*/etc/bashrc",
    "/opt/openfoam*/etc/bashrc",
    "/opt/OpenFOAM/OpenFOAM-*/etc/bashrc",
    "/usr/local/openfoam*/etc/bashrc",
    "~/OpenFOAM/OpenFOAM-*/etc/bashrc",
    "~/OpenFOAM/openfoam*/etc/bashrc",
)


def ensure_renderer_built() -> Path:
    """Compile C++ OpenMP vorticity renderer if needed."""
    CPP_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not CPP_BIN.exists() or CPP_SRC.stat().st_mtime > CPP_BIN.stat().st_mtime:
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            str(CPP_SRC),
            "-o",
            str(CPP_BIN),
        ]
        subprocess.run(cmd, check=True)
    return CPP_BIN


def _verify_bashrc_provides_openfoam(bashrc: Path) -> bool:
    if not bashrc.is_file():
        return False
    probe = subprocess.run(
        ["bash", "-c", f'set +u; source "{bashrc}" >/dev/null 2>&1 && command -v blockMesh >/dev/null'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return probe.returncode == 0


def find_openfoam_bashrc(
    explicit_bashrc: str | None = None,
    search_patterns: tuple[str, ...] = OPENFOAM_BASHRC_PATTERNS,
    verify: bool = True,
) -> Path | None:
    """Locate a host OpenFOAM etc/bashrc file from explicit path, env, or standard directories."""
    candidates: list[Path] = []
    if explicit_bashrc:
        candidates.append(Path(explicit_bashrc).expanduser())
    env_bashrc = os.environ.get("FOAM_BASHRC")
    if env_bashrc:
        candidates.append(Path(env_bashrc).expanduser())
    wm_dir = os.environ.get("WM_PROJECT_DIR")
    if wm_dir:
        candidates.append(Path(wm_dir).expanduser() / "etc" / "bashrc")

    for pattern in search_patterns:
        matches = sorted(glob.glob(str(Path(pattern).expanduser())), reverse=True)
        candidates.extend(Path(m) for m in matches)

    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve() if cand.exists() else cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if not cand.is_file():
            continue
        if not verify or _verify_bashrc_provides_openfoam(cand):
            return cand
    return None


def detect_runtime(
    runtime: str = "auto",
    explicit_bashrc: str | None = None,
) -> tuple[str, Path | None]:
    """Detect whether to run OpenFOAM natively (on PATH or via etc/bashrc) or in a container."""
    if runtime in ("auto", "native"):
        if shutil.which("blockMesh") and (shutil.which("pimpleFoam") or shutil.which("simpleFoam")):
            return "native", None
        bashrc = find_openfoam_bashrc(explicit_bashrc)
        if bashrc is not None:
            return "native", bashrc
        if runtime == "native":
            raise RuntimeError(
                "Requested native OpenFOAM runtime, but neither blockMesh/pimpleFoam on PATH "
                "nor a valid OpenFOAM etc/bashrc installation was found."
            )

    if runtime in ("auto", "podman") and shutil.which("podman"):
        return "podman", None

    if runtime in ("auto", "docker") and shutil.which("docker"):
        return "docker", None

    raise RuntimeError(
        "No OpenFOAM runtime found. Install OpenFOAM natively (or pass --openfoam-bashrc), "
        "or install podman/docker."
    )


def run_openfoam_script(
    script_path: Path,
    work_root: Path,
    runtime: str,
    image: str,
    bashrc: Path | None = None,
) -> None:
    """Execute an OpenFOAM bash script natively or inside an OpenCFD container."""
    abs_root = work_root.resolve()
    rel_script = script_path.resolve().relative_to(abs_root)

    if runtime == "native":
        if bashrc is not None:
            cmd = ["bash", "-c", f'set +u; source "{bashrc}"; set -u; bash "{script_path.resolve()}"']
            subprocess.run(cmd, check=True)
        else:
            subprocess.run(["bash", str(script_path)], check=True)
        return

    if runtime in ("podman", "docker"):
        mount_opt = f"{abs_root}:/work:z" if runtime == "podman" else f"{abs_root}:/work"
        inner_cmd = (
            "for f in /usr/lib/openfoam/openfoam*/etc/bashrc /opt/openfoam*/etc/bashrc; do "
            '[ -f "$f" ] && set +u && source "$f" && set -u && break; '
            "done; "
            f'bash "/work/{rel_script.as_posix()}"'
        )
        cmd = [
            runtime,
            "run",
            "--rm",
            "-v",
            mount_opt,
            "-w",
            "/work",
            image,
            "bash",
            "-c",
            inner_cmd,
        ]
        subprocess.run(cmd, check=True)
        return

    raise ValueError(f"Unknown runtime: {runtime}")


def find_latest_result_dir(case_dir: Path) -> Path:
    """Find the latest non-zero OpenFOAM time directory containing vorticity and C."""
    candidates: list[tuple[float, Path]] = []
    for p in case_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            tval = float(p.name)
        except ValueError:
            continue
        if tval > 0.0 and (p / "vorticity").exists() and (p / "C").exists():
            candidates.append((tval, p))
    if not candidates:
        raise FileNotFoundError(f"No solved time directory with 'vorticity' and 'C' found in {case_dir}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _overlay_crisp_silhouette_edge(
    vort_img: Image.Image,
    frame_path: Path,
    threshold: int,
) -> Image.Image:
    """Composite a sharp 1px silhouette outline from the original video frame."""
    with Image.open(frame_path) as src:
        gray = src.convert("L")
        binary = gray.point(lambda p: 255 if p < threshold else 0)
        # Resize binary mask cleanly before extracting a crisp 1px boundary
        scaled = binary.resize(vort_img.size, Image.Resampling.BILINEAR).point(
            lambda p: 255 if p >= 128 else 0
        )

    w, h = scaled.size
    px_up = ImageChops.offset(scaled, 0, -1)
    px_dn = ImageChops.offset(scaled, 0, 1)
    px_lt = ImageChops.offset(scaled, -1, 0)
    px_rt = ImageChops.offset(scaled, 1, 0)

    neighbors = ImageChops.lighter(
        ImageChops.lighter(px_up, px_dn),
        ImageChops.lighter(px_lt, px_rt),
    )
    # Boundary of white-on-black mask = dilated minus original (1px crisp exterior edge)
    edge_mask = ImageChops.subtract(neighbors, scaled)
    # Also ensure borders don't wrap around from ImageChops.offset
    edge_bytes = bytearray(edge_mask.tobytes())
    for x in range(w):
        edge_bytes[x] = 0
        edge_bytes[(h - 1) * w + x] = 0
    for y in range(h):
        edge_bytes[y * w] = 0
        edge_bytes[y * w + (w - 1)] = 0
    edge_mask = Image.frombytes("L", (w, h), bytes(edge_bytes)).point(lambda p: int(p * 0.72))

    highlight = Image.new("RGB", vort_img.size, (240, 248, 255))
    return Image.composite(highlight, vort_img.convert("RGB"), edge_mask)


def render_case_vorticity(
    case_dir: Path,
    out_png: Path,
    cfg: SimConfig,
    frame_path: Path | None = None,
) -> None:
    """Render vorticity from a solved OpenFOAM case directory into out_png."""
    bin_path = ensure_renderer_built()
    time_dir = find_latest_result_dir(case_dir)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ppm_path = out_png.with_suffix(".ppm")

    use_cpp_overlay = cfg.overlay_silhouette and (frame_path is None or not frame_path.exists())

    cmd = [
        str(bin_path),
        str(time_dir / "C"),
        str(time_dir / "vorticity"),
        str(ppm_path),
        str(cfg.nx),
        str(cfg.ny),
        str(cfg.nz),
        str(cfg.x_min),
        str(cfg.x_max),
        str(cfg.y_min),
        str(cfg.y_max),
        str(cfg.z_min),
        str(cfg.z_max),
        str(cfg.frame_width),
        str(cfg.frame_height),
        cfg.render_mode,
        str(cfg.slice_z),
        str(cfg.proj_z_min),
        str(cfg.proj_z_max),
        cfg.field_component,
        cfg.colormap,
        str(cfg.vmax),
        str(cfg.gamma),
        str(cfg.out_width),
        str(cfg.out_height),
        "1" if use_cpp_overlay else "0",
    ]
    subprocess.run(cmd, check=True)
    with Image.open(ppm_path) as im:
        final_img = im.convert("RGB")
        if cfg.overlay_silhouette and frame_path is not None and frame_path.exists():
            final_img = _overlay_crisp_silhouette_edge(final_img, frame_path, cfg.black_threshold)
        final_img.save(out_png)
    ppm_path.unlink(missing_ok=True)


def select_video_encoder(ffmpeg_encoders_output: str | None = None) -> list[str]:
    """Choose the best available MP4-compatible ffmpeg video encoder flags."""
    if ffmpeg_encoders_output is None:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=True,
        )
        ffmpeg_encoders_output = res.stdout

    candidates = [
        ("libx264", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16"]),
        ("libopenh264", ["-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-b:v", "8M"]),
        ("libsvtav1", ["-c:v", "libsvtav1", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "6"]),
        ("libvpx-vp9", ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "20", "-b:v", "0"]),
        ("mpeg4", ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "2"]),
    ]
    for name, flags in candidates:
        if f" {name} " in ffmpeg_encoders_output:
            return flags
    raise RuntimeError("No supported video encoder found in ffmpeg output.")


def encode_video(
    renders_dir: Path,
    source_video: Path,
    out_video: Path,
    fps: float,
    start_frame: int = 0,
    with_audio: bool = True,
) -> None:
    """Assemble rendered vorticity PNG frames + optional original audio into an MP4."""
    pngs = sorted(renders_dir.glob("vort_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No vort_*.png frames found in {renders_dir}")

    out_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-framerate",
        f"{fps:.6g}",
        "-start_number",
        "0",
        "-i",
        str(renders_dir / "vort_%05d.png"),
    ]

    if with_audio and source_video.exists():
        ss = start_frame / 30.0
        dur = len(pngs) / fps
        cmd.extend(["-ss", f"{ss:.6f}", "-t", f"{dur:.6f}", "-i", str(source_video)])
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"])

    cmd.extend(select_video_encoder())
    cmd.append(str(out_video))
    subprocess.run(cmd, check=True)


def run_batch(
    cfg: SimConfig,
    runtime: str,
    start_frame: int = 0,
    num_frames: int | None = None,
    stride: int = 1,
    resume: bool = True,
    prepare_only: bool = False,
) -> None:
    work = Path(cfg.work_dir)
    frames_dir = work / "frames"
    base_dir = work / "base_case"
    cases_dir = work / "cases"
    renders_dir = work / "renders"

    cfg.save(work / "config.json")
    ensure_renderer_built()

    print(f"[1/4] Extracting frames from {cfg.video_path} (start={start_frame}, count={num_frames}, stride={stride})...")
    frame_paths = extract_frames(Path(cfg.video_path), frames_dir, start_frame, num_frames, stride)
    print(f"      Extracted {len(frame_paths)} frames.")

    print("[2/4] Generating OpenFOAM base_case...")
    create_base_case(base_dir, cfg)

    if prepare_only:
        print("[3/4] Prepare-only mode: generating per-frame cases (without running OpenFOAM)...")
        for idx, fpath in enumerate(frame_paths):
            case_dir = cases_dir / f"frame_{idx:05d}"
            prepare_frame_case(fpath, case_dir, base_dir, cfg)
        print(f"      Prepared {len(frame_paths)} OpenFOAM cases in {cases_dir}")
        return

    rt, bashrc = detect_runtime(runtime, cfg.openfoam_bashrc)
    if rt == "native":
        src_desc = f"bashrc={bashrc}" if bashrc else "already on PATH"
        print(f"[3/4] Detected native OpenFOAM ({src_desc}). Running blockMesh...")
    else:
        print(f"[3/4] Detected container runtime={rt} (image={cfg.openfoam_image}). Running blockMesh...")
    run_openfoam_script(base_dir / "Allrun.base", work, rt, cfg.openfoam_image, bashrc=bashrc)

    print(f"[4/4] Solving & rendering {len(frame_paths)} frames with {cfg.workers} worker(s)...")
    t0 = time.monotonic()

    def process_one(idx: int, fpath: Path) -> tuple[int, float]:
        out_png = renders_dir / f"vort_{idx:05d}.png"
        if resume and out_png.exists():
            return idx, 0.0
        t_start = time.monotonic()
        case_dir = cases_dir / f"frame_{idx:05d}"
        prepare_frame_case(fpath, case_dir, base_dir, cfg)
        run_openfoam_script(case_dir / "Allrun", work, rt, cfg.openfoam_image, bashrc=bashrc)
        render_case_vorticity(case_dir, out_png, cfg, frame_path=fpath)
        if not cfg.keep_cases:
            shutil.rmtree(case_dir, ignore_errors=True)
        return idx, time.monotonic() - t_start

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = [pool.submit(process_one, idx, fp) for idx, fp in enumerate(frame_paths)]
        for fut in as_completed(futures):
            idx, elapsed = fut.result()
            done += 1
            if done % 10 == 0 or done == len(frame_paths):
                total_dt = time.monotonic() - t0
                print(f"      [{done}/{len(frame_paths)}] frame_{idx:05d} ({elapsed:.2f}s) | wall={total_dt:.1f}s")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BadApple OpenCFD (OpenFOAM) 3D Vorticity Pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--video", default="BadApple.mp4")
        sp.add_argument("--work-dir", default="cfd_work")
        sp.add_argument("--nx", type=int, default=80)
        sp.add_argument("--ny", type=int, default=60)
        sp.add_argument("--nz", type=int, default=70)
        sp.add_argument("--solver", choices=["pimpleFoam", "simpleFoam"], default="pimpleFoam")
        sp.add_argument("--nu", type=float, default=0.005)
        sp.add_argument("--end-time", type=float, default=3.0)
        sp.add_argument("--simple-iters", type=int, default=150)
        sp.add_argument("--render-mode", choices=["wake_projection", "slice"], default="wake_projection")
        sp.add_argument("--slice-z", type=float, default=1.25)
        sp.add_argument("--component", choices=["mag", "z"], default="mag")
        sp.add_argument("--colormap", choices=["inferno", "plasma", "viridis", "coolwarm"], default="inferno")
        sp.add_argument("--vmax", type=float, default=12.0)
        sp.add_argument("--no-overlay", action="store_true")
        sp.add_argument("--workers", type=int, default=6)
        sp.add_argument("--keep-cases", action="store_true")
        sp.add_argument("--runtime", choices=["auto", "native", "podman", "docker"], default="auto")
        sp.add_argument("--openfoam-bashrc", default=None)
        sp.add_argument("--image", default="docker.io/opencfd/openfoam-run:latest")

    for name in ("prepare", "run"):
        sp = sub.add_parser(name)
        add_common(sp)
        sp.add_argument("--start-frame", type=int, default=0)
        sp.add_argument("--num-frames", type=int, default=None)
        sp.add_argument("--stride", type=int, default=1)
        sp.add_argument("--no-resume", action="store_true")

    sp_ren = sub.add_parser("render")
    add_common(sp_ren)

    sp_enc = sub.add_parser("encode")
    sp_enc.add_argument("--video", default="BadApple.mp4")
    sp_enc.add_argument("--work-dir", default="cfd_work")
    sp_enc.add_argument("--out", default="output/badapple_vorticity.mp4")
    sp_enc.add_argument("--fps", type=float, default=30.0)
    sp_enc.add_argument("--start-frame", type=int, default=0)
    sp_enc.add_argument("--no-audio", action="store_true")

    return p


def cfg_from_args(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        video_path=args.video,
        work_dir=args.work_dir,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        solver=args.solver,
        nu=args.nu,
        end_time=args.end_time,
        simple_iters=args.simple_iters,
        render_mode=args.render_mode,
        slice_z=args.slice_z,
        field_component=args.component,
        colormap=args.colormap,
        vmax=args.vmax,
        overlay_silhouette=not args.no_overlay,
        workers=args.workers,
        keep_cases=args.keep_cases,
        openfoam_image=args.image,
        openfoam_bashrc=args.openfoam_bashrc,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        cfg = cfg_from_args(args)
        run_batch(
            cfg,
            runtime=args.runtime,
            start_frame=args.start_frame,
            num_frames=args.num_frames,
            stride=args.stride,
            resume=not args.no_resume,
            prepare_only=True,
        )
    elif args.command == "run":
        cfg = cfg_from_args(args)
        run_batch(
            cfg,
            runtime=args.runtime,
            start_frame=args.start_frame,
            num_frames=args.num_frames,
            stride=args.stride,
            resume=not args.no_resume,
            prepare_only=False,
        )
    elif args.command == "render":
        cfg = cfg_from_args(args)
        work = Path(cfg.work_dir)
        cases = sorted((work / "cases").glob("frame_*"))
        renders_dir = work / "renders"
        frames_dir = work / "frames"
        for case_dir in cases:
            idx = case_dir.name.split("_")[-1]
            frame_path = frames_dir / f"frame_{idx}.png"
            render_case_vorticity(case_dir, renders_dir / f"vort_{idx}.png", cfg, frame_path=frame_path)
        print(f"Rendered {len(cases)} cases to {renders_dir}")
    elif args.command == "encode":
        work = Path(args.work_dir)
        encode_video(
            renders_dir=work / "renders",
            source_video=Path(args.video),
            out_video=Path(args.out),
            fps=args.fps,
            start_frame=args.start_frame,
            with_audio=not args.no_audio,
        )
        print(f"Encoded video to {args.out}")
