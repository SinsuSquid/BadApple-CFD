"""Verification tests for frame masking, OpenFOAM case generation, and vorticity rendering."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from badapple_cfd.config import SimConfig
from badapple_cfd.frames import load_cell_mask
from badapple_cfd.openfoam_case import create_base_case, prepare_frame_case
from badapple_cfd.pipeline import (
    detect_runtime,
    ensure_renderer_built,
    find_openfoam_bashrc,
    render_case_vorticity,
    select_video_encoder,
)


def write_mock_vector_field(path: Path, obj_name: str, vectors: list[tuple[float, float, float]]) -> None:
    lines = [
        "FoamFile",
        "{",
        "    version 2.0;",
        "    format ascii;",
        "    class volVectorField;",
        f"    object {obj_name};",
        "}",
        "dimensions [0 0 0 0 0 0 0];",
        f"internalField nonuniform List<vector>",
        f"{len(vectors)}",
        "(",
    ]
    lines.extend(f"({vx:.6g} {vy:.6g} {vz:.6g})" for vx, vy, vz in vectors)
    lines.append(");")
    lines.append("boundaryField {}")
    path.write_text("\n".join(lines) + "\n")


class PipelineTests(unittest.TestCase):
    def test_mask_and_case_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Create a 40x30 image with a centered black square
            img = Image.new("L", (40, 30), 255)
            for y in range(10, 20):
                for x in range(15, 25):
                    img.putpixel((x, y), 0)
            frame_png = tmp_path / "frame.png"
            img.save(frame_png)

            cfg = SimConfig(work_dir=str(tmp_path / "work"), nx=24, ny=18, nz=14)
            fluid_ids, solid_xy = load_cell_mask(frame_png, cfg)
            total = cfg.nx * cfg.ny * cfg.nz
            self.assertLess(len(fluid_ids), total)
            self.assertTrue(any(any(row) for row in solid_xy))

            base_dir = tmp_path / "base"
            create_base_case(base_dir, cfg)
            self.assertTrue((base_dir / "system" / "blockMeshDict").exists())
            self.assertTrue((base_dir / "system" / "controlDict").exists())

            case_dir = tmp_path / "case_0"
            has_obs, _ = prepare_frame_case(frame_png, case_dir, base_dir, cfg)
            self.assertTrue(has_obs)
            self.assertTrue((case_dir / "constant" / "polyMesh" / "sets" / "fluidCells").exists())
            self.assertIn("obstacleWall", (case_dir / "0.orig" / "U").read_text())
            self.assertIn("subsetMesh", (case_dir / "Allrun").read_text())

    def test_all_white_frame_skips_subset_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img = Image.new("L", (40, 30), 255)
            frame_png = tmp_path / "white.png"
            img.save(frame_png)

            cfg = SimConfig(work_dir=str(tmp_path / "work"), nx=16, ny=12, nz=10)
            base_dir = tmp_path / "base"
            create_base_case(base_dir, cfg)
            case_dir = tmp_path / "case_white"
            has_obs, _ = prepare_frame_case(frame_png, case_dir, base_dir, cfg)
            self.assertFalse(has_obs)
            self.assertNotIn("obstacleWall", (case_dir / "0" / "U").read_text())
            self.assertNotIn("subsetMesh", (case_dir / "Allrun").read_text())

    def test_cpp_renderer_on_mock_openfoam_field(self) -> None:
        ensure_renderer_built()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = SimConfig(
                nx=16,
                ny=12,
                nz=14,
                out_width=160,
                out_height=120,
                vmax=5.0,
            )
            case_dir = tmp_path / "case"
            time_dir = case_dir / "1.5"
            time_dir.mkdir(parents=True)

            centres = []
            vorts = []
            dx, dy, dz = cfg.dx, cfg.dy, cfg.dz
            for k in range(cfg.nz):
                cz = cfg.z_min + (k + 0.5) * dz
                for j in range(cfg.ny):
                    cy = cfg.y_min + (j + 0.5) * dy
                    for i in range(cfg.nx):
                        cx = cfg.x_min + (i + 0.5) * dx
                        # Carve out a central square obstacle in z in [0, 1]
                        if 0.0 <= cz <= 1.0 and abs(cx) < 0.7 and abs(cy) < 0.5:
                            continue
                        centres.append((cx, cy, cz))
                        # Synthetic trailing vortex ring behind the square
                        r = (cx * cx + cy * cy) ** 0.5
                        wake = max(0.0, 5.0 * (1.0 - abs(r - 0.8))) if cz > 1.0 else 0.2
                        vorts.append((wake, 0.5 * wake, 0.2 * wake))

            write_mock_vector_field(time_dir / "C", "C", centres)
            write_mock_vector_field(time_dir / "vorticity", "vorticity", vorts)

            out_png = tmp_path / "vort.png"
            render_case_vorticity(case_dir, out_png, cfg)
            self.assertTrue(out_png.exists())
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (160, 120))
                extrema = im.getextrema()
                # Ensure non-uniform rendered output
                self.assertTrue(any(hi > lo for lo, hi in extrema))

    def test_openfoam_bashrc_and_encoder_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_rc = tmp_path / "openfoam2512" / "etc" / "bashrc"
            fake_rc.parent.mkdir(parents=True)
            fake_rc.write_text("# mock bashrc\n")

            found = find_openfoam_bashrc(
                search_patterns=(str(tmp_path / "openfoam*" / "etc" / "bashrc"),),
                verify=False,
            )
            self.assertEqual(found, fake_rc)

        # Should always find either native or container runtime on this host
        rt, _ = detect_runtime("auto")
        self.assertIn(rt, ("native", "podman", "docker"))

        self.assertEqual(
            select_video_encoder(" V....D libopenh264  OpenH264\n V..... libsvtav1  SVT-AV1\n")[1],
            "libopenh264",
        )
        self.assertEqual(
            select_video_encoder(" V....D libx264  x264\n V....D libopenh264  OpenH264\n")[1],
            "libx264",
        )


if __name__ == "__main__":
    unittest.main()
