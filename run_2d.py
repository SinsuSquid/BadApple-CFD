#!/usr/bin/env python3
"""Streaming 2D C++/OpenMP Lattice Boltzmann CFD runner for BadApple.mp4."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
LBM_SRC = ROOT / "src" / "badapple_lbm.cpp"
LBM_BIN = ROOT / "build" / "badapple_lbm"


def ensure_lbm_built() -> Path:
    LBM_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not LBM_BIN.exists() or LBM_SRC.stat().st_mtime > LBM_BIN.stat().st_mtime:
        subprocess.run(
            [
                "g++",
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


def run_2d_pipeline(args: argparse.Namespace) -> None:
    bin_path = ensure_lbm_built()
    out_video = Path(args.out)
    out_video.parent.mkdir(parents=True, exist_ok=True)

    in_w, in_h = 480, 360
    out_w = in_w * args.scale
    out_h = in_h * args.scale

    dec_cmd = ["ffmpeg", "-v", "error"]
    if args.start_frame > 0:
        dec_cmd.extend(["-ss", f"{args.start_frame / 30.0:.6f}"])
    dec_cmd.extend(["-i", args.video])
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
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-video_size", f"{out_w}x{out_h}",
        "-framerate", "30",
        "-i", "-",
    ]
    if not args.no_audio and Path(args.video).exists():
        if args.start_frame > 0:
            enc_cmd.extend(["-ss", f"{args.start_frame / 30.0:.6f}"])
        if args.num_frames is not None:
            enc_cmd.extend(["-t", f"{args.num_frames / 30.0:.6f}"])
        enc_cmd.extend(["-i", args.video, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"])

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

    print(f"Finished 2D LBM simulation + encode -> {out_video} in {dt:.2f}s")

    if args.preview_dir:
        pdir = Path(args.preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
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
