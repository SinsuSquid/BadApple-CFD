"""Tests for the 2D C++/OpenMP Lattice Boltzmann vorticity solver and runner."""

from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_2d import ensure_lbm_built, parse_video_probe, select_video_encoder


class Lbm2dTests(unittest.TestCase):
    def test_lbm_cylinder_vortex_shedding_and_output(self) -> None:
        bin_path = ensure_lbm_built()
        w, h = 120, 90
        n_frames = 12
        # White background (255), black disk obstacle (0) on left-center
        frame = bytearray([255] * (w * h))
        cx, cy, r2 = 40, 45, 12 * 12
        for y in range(h):
            for x in range(w):
                if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2:
                    frame[y * w + x] = 0

        stdin_bytes = bytes(frame) * n_frames
        res = subprocess.run(
            [
                str(bin_path),
                "--in-w", str(w),
                "--in-h", str(h),
                "--scale", "1",
                "--substeps", "20",
                "--max-frames", str(n_frames),
            ],
            input=stdin_bytes,
            capture_output=True,
            check=True,
        )
        expected_len = n_frames * w * h * 3
        self.assertEqual(len(res.stdout), expected_len)

        # Ensure obstacle center is dark and wake downstream has vorticity colors
        last = res.stdout[(n_frames - 1) * w * h * 3:]
        obs_off = (cy * w + cx) * 3
        wake_vals = [
            last[(y * w + x) * 3] + last[(y * w + x) * 3 + 1] + last[(y * w + x) * 3 + 2]
            for y in range(cy - 18, cy + 19)
            for x in range(cx + 15, cx + 45)
        ]
        obs_sum = last[obs_off] + last[obs_off + 1] + last[obs_off + 2]
        self.assertLess(obs_sum, 80)
        self.assertGreater(max(wake_vals), 120)

    def test_video_encoder_selection(self) -> None:
        self.assertEqual(
            select_video_encoder(" V....D libopenh264  OpenH264\n V..... libsvtav1  SVT-AV1\n")[1],
            "libopenh264",
        )
        self.assertEqual(
            select_video_encoder(" V....D libx264  x264\n V....D libopenh264  OpenH264\n")[1],
            "libx264",
        )

    def test_video_probe_parsing(self) -> None:
        w, h, fps = parse_video_probe(
            '{"streams": [{"width": 640, "height": 480, "avg_frame_rate": "60000/1001"}]}'
        )
        self.assertEqual((w, h), (640, 480))
        self.assertAlmostEqual(fps, 59.9400599, places=4)


if __name__ == "__main__":
    unittest.main()
