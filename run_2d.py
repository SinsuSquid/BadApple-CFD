#!/usr/bin/env python3
"""Streaming 2D C++/OpenMP Lattice Boltzmann CFD runner for BadApple (or any video)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
LBM_SRC = ROOT / "src" / "badapple_lbm.cpp"
LBM_BIN = ROOT / "build" / "badapple_lbm"


def _require_tool(name: str, env_override: str | None = None) -> str:
    candidate = os.environ.get(env_override, name) if env_override else name
    resolved = shutil.which(candidate)
    if resolved is None:
        raise FileNotFoundError(f"Required executable '{candidate}' was not found on PATH.")
    return resolved


def ensure_lbm_built() -> Path:
    LBM_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not LBM_BIN.exists() or LBM_SRC.stat().st_mtime > LBM_BIN.stat().st_mtime:
        cxx = _require_tool("g++", env_override="CXX")
        subprocess.run(
            [
                cxx,
                "-O3",
                "-march=native",
                "-Wall",
                "-Wextra",
                "-std=c++17",
                "-fopenmp",
                str(LBM_SRC),
                "-o",
                str(LBM_BIN),
            ],
            check=True,
        )
    return LBM_BIN


def resolve_video_path(video_arg: str) -> Path:
    path = Path(video_arg)
    if path.exists():
        return path
    repo_fallback = ROOT / video_arg
    if not path.is_absolute() and repo_fallback.exists():
        return repo_fallback
    raise FileNotFoundError(f"Input video not found: {video_arg}")


def parse_video_probe(ffprobe_json: str) -> tuple[int, int, float]:
    """Parse (width, height, fps) from ffprobe JSON output."""
    data = json.loads(ffprobe_json)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("No video stream found in input file.")
    st = streams[0]
    w = int(st["width"])
    h = int(st["height"])
    rate_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1"
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / float(den) if float(den) != 0.0 else 30.0
    else:
        fps = float(rate_str)
    if fps <= 0.0:
        fps = 30.0
    return w, h, fps


def probe_video_stream(video_path: Path) -> tuple[int, int, float]:
    ffprobe = _require_tool("ffprobe")
    res = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return parse_video_probe(res.stdout)


def select_video_encoder(ffmpeg_encoders_output: str | None = None) -> list[str]:
    """Choose the best available MP4-compatible ffmpeg video encoder flags."""
    if ffmpeg_encoders_output is None:
        ffmpeg = _require_tool("ffmpeg")
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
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


def run_2d_pipeline(args: argparse.Namespace) -> None:
    ffmpeg = _require_tool("ffmpeg")
    bin_path = ensure_lbm_built()
    video_path = resolve_video_path(args.video)
    out_video = Path(args.out)
    out_video.parent.mkdir(parents=True, exist_ok=True)

    in_w, in_h, fps = probe_video_stream(video_path)
    out_w = in_w * args.scale
    out_h = in_h * args.scale

    dec_cmd = [ffmpeg, "-v", "error"]
    if args.start_frame > 0:
        dec_cmd.extend(["-ss", f"{args.start_frame / fps:.6f}"])
    dec_cmd.extend(["-i", str(video_path)])
    if args.num_frames is not None:
        dec_cmd.extend(["-frames:v", str(args.num_frames)])
    dec_cmd.extend(["-f", "rawvideo", "-pix_fmt", "gray", "-"])

    lbm_cmd = [
        str(bin_path),
        "--in-w", str(in_w),
        "--in-h", str(in_h),
        "--scale", str(args.scale),
        "--substeps", str(args.substeps),
        "--tau", str(args.tau),
        "--u-wind", str(args.u_wind),
        "--v-wind", str(args.v_wind),
        "--vort-scale", str(args.vort_scale),
        "--gamma", str(args.gamma),
        "--cmap", args.cmap,
    ]
    if args.no_silhouette:
        lbm_cmd.append("--no-silhouette")

    enc_cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-video_size", f"{out_w}x{out_h}",
        "-framerate", f"{fps:.6g}",
        "-i", "-",
    ]
    if not args.no_audio:
        if args.start_frame > 0:
            enc_cmd.extend(["-ss", f"{args.start_frame / fps:.6f}"])
        if args.num_frames is not None:
            enc_cmd.extend(["-t", f"{args.num_frames / fps:.6f}"])
        enc_cmd.extend(["-i", str(video_path), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"])

    enc_cmd.extend(select_video_encoder())
    enc_cmd.append(str(out_video))

    t0 = time.monotonic()
    p_dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    p_lbm = subprocess.Popen(lbm_cmd, stdin=p_dec.stdout, stdout=subprocess.PIPE)
    assert p_dec.stdout is not None
    p_dec.stdout.close()
    p_enc = subprocess.Popen(enc_cmd, stdin=p_lbm.stdout)
    assert p_lbm.stdout is not None
    p_lbm.stdout.close()

    rc_enc = p_enc.wait()
    rc_lbm = p_lbm.wait()
    rc_dec = p_dec.wait()
    dt = time.monotonic() - t0

    if rc_dec != 0 or rc_lbm != 0 or rc_enc != 0:
        raise RuntimeError(f"Pipeline failed: dec={rc_dec}, lbm={rc_lbm}, enc={rc_enc}")

    print(f"Finished 2D LBM simulation ({in_w}x{in_h} @ {fps:.3g}fps) -> {out_video} in {dt:.2f}s")

    if args.preview_dir:
        pdir = Path(args.preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(out_video),
                "-vf", "fps=1",
                str(pdir / "preview_%03d.png"),
            ],
            check=True,
        )
        print(f"Saved 1-fps preview PNGs in {pdir}")


def main() -> None:
    p = argparse.ArgumentParser(description="2D C++/OpenMP LBM Vorticity Solver for BadApple.mp4")
    p.add_argument("--video", default="BadApple.mp4")
    p.add_argument("--out", default="output/badapple_2d_vorticity.mp4")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--substeps", type=int, default=18)
    p.add_argument("--tau", type=float, default=0.518)
    p.add_argument("--u-wind", type=float, default=0.085)
    p.add_argument("--v-wind", type=float, default=0.0)
    p.add_argument("--vort-scale", type=float, default=0.030)
    p.add_argument("--gamma", type=float, default=0.60)
    p.add_argument("--cmap", choices=["icefire", "inferno"], default="icefire")
    p.add_argument("--no-silhouette", action="store_true")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--preview-dir", default=None)
    args = p.parse_args()
    run_2d_pipeline(args)


if __name__ == "__main__":
    main()
