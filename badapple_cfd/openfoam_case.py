"""OpenCFD OpenFOAM case generator (blockMesh + subsetMesh + pimpleFoam/simpleFoam)."""

from pathlib import Path
import shutil

from .config import SimConfig
from .frames import load_cell_mask


FOAM_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2406 (OpenCFD)                       |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
"""


def _foam_file_header(obj_class: str, obj_name: str, location: str | None = None) -> str:
    loc_line = f'    location    "{location}";\n' if location else ""
    return (
        FOAM_HEADER
        + "FoamFile\n{\n"
        + "    version     2.0;\n"
        + "    format      ascii;\n"
        + f"    class       {obj_class};\n"
        + loc_line
        + f"    object      {obj_name};\n"
        + "}\n"
        + "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def render_block_mesh_dict(cfg: SimConfig) -> str:
    x0, x1 = cfg.x_min, cfg.x_max
    y0, y1 = cfg.y_min, cfg.y_max
    z0, z1 = cfg.z_min, cfg.z_max

    return (
        _foam_file_header("dictionary", "blockMeshDict", "system")
        + "scale 1;\n\n"
        + "vertices\n(\n"
        + f"    ({x0:.6g} {y0:.6g} {z0:.6g}) // 0\n"
        + f"    ({x1:.6g} {y0:.6g} {z0:.6g}) // 1\n"
        + f"    ({x1:.6g} {y1:.6g} {z0:.6g}) // 2\n"
        + f"    ({x0:.6g} {y1:.6g} {z0:.6g}) // 3\n"
        + f"    ({x0:.6g} {y0:.6g} {z1:.6g}) // 4\n"
        + f"    ({x1:.6g} {y0:.6g} {z1:.6g}) // 5\n"
        + f"    ({x1:.6g} {y1:.6g} {z1:.6g}) // 6\n"
        + f"    ({x0:.6g} {y1:.6g} {z1:.6g}) // 7\n"
        + ");\n\n"
        + "blocks\n(\n"
        + f"    hex (0 1 2 3 4 5 6 7) ({cfg.nx} {cfg.ny} {cfg.nz}) simpleGrading (1 1 1)\n"
        + ");\n\n"
        + "edges\n(\n);\n\n"
        + "boundary\n(\n"
        + "    inlet\n    {\n        type patch;\n        faces\n        (\n            (0 3 2 1)\n        );\n    }\n"
        + "    outlet\n    {\n        type patch;\n        faces\n        (\n            (4 5 6 7)\n        );\n    }\n"
        + "    sides\n    {\n        type patch;\n        faces\n        (\n            (0 4 7 3)\n            (1 2 6 5)\n            (0 1 5 4)\n            (3 7 6 2)\n        );\n    }\n"
        + ");\n\n"
        + "mergePatchPairs\n(\n);\n"
        + "// ************************************************************************* //\n"
    )


def render_control_dict(cfg: SimConfig) -> str:
    if cfg.solver == "simpleFoam":
        body = (
            "application     simpleFoam;\n\n"
            "startFrom       startTime;\n"
            "startTime       0;\n"
            "stopAt          endTime;\n"
            f"endTime         {cfg.simple_iters};\n"
            "deltaT          1;\n"
            "writeControl    timeStep;\n"
            f"writeInterval   {cfg.simple_iters};\n"
            "purgeWrite      1;\n"
        )
    else:
        body = (
            "application     pimpleFoam;\n\n"
            "startFrom       startTime;\n"
            "startTime       0;\n"
            "stopAt          endTime;\n"
            f"endTime         {cfg.end_time:.6g};\n"
            f"deltaT          {cfg.delta_t:.6g};\n"
            "adjustTimeStep  yes;\n"
            f"maxCo           {cfg.max_co:.6g};\n"
            "maxDeltaT       0.1;\n"
            "writeControl    adjustableRunTime;\n"
            f"writeInterval   {cfg.end_time:.6g};\n"
            "purgeWrite      1;\n"
        )

    tail = (
        "writeFormat     ascii;\n"
        "writePrecision  6;\n"
        "writeCompression off;\n"
        "timeFormat      general;\n"
        "timePrecision   6;\n"
        "runTimeModifiable true;\n"
        "// ************************************************************************* //\n"
    )
    return _foam_file_header("dictionary", "controlDict", "system") + body + tail


def render_fv_schemes(cfg: SimConfig) -> str:
    if cfg.solver == "simpleFoam":
        ddt = "steadyState"
        div_u = "bounded Gauss linearUpwind grad(U)"
    else:
        ddt = "Euler"
        div_u = "Gauss linearUpwind grad(U)"

    return (
        _foam_file_header("dictionary", "fvSchemes", "system")
        + f"ddtSchemes\n{{\n    default         {ddt};\n}}\n\n"
        + "gradSchemes\n{\n    default         Gauss linear;\n}\n\n"
        + "divSchemes\n{\n"
        + "    default         none;\n"
        + f"    div(phi,U)      {div_u};\n"
        + "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n"
        + "}\n\n"
        + "laplacianSchemes\n{\n    default         Gauss linear orthogonal;\n}\n\n"
        + "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        + "snGradSchemes\n{\n    default         orthogonal;\n}\n\n"
        + "// ************************************************************************* //\n"
    )


def render_fv_solution(cfg: SimConfig) -> str:
    solvers = (
        "solvers\n{\n"
        "    p\n    {\n"
        "        solver          GAMG;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-6;\n"
        "        relTol          0.05;\n"
        "    }\n\n"
        "    pFinal\n    {\n"
        "        $p;\n"
        "        relTol          0;\n"
        "    }\n\n"
        "    U\n    {\n"
        "        solver          smoothSolver;\n"
        "        smoother        symGaussSeidel;\n"
        "        tolerance       1e-6;\n"
        "        relTol          0.1;\n"
        "    }\n\n"
        "    UFinal\n    {\n"
        "        $U;\n"
        "        relTol          0;\n"
        "    }\n"
        "}\n\n"
    )

    if cfg.solver == "simpleFoam":
        algo = (
            "SIMPLE\n{\n"
            "    nNonOrthogonalCorrectors 0;\n"
            "    residualControl\n    {\n"
            "        p               1e-4;\n"
            "        U               1e-4;\n"
            "    }\n"
            "}\n\n"
            "relaxationFactors\n{\n"
            "    fields\n    {\n"
            "        p               0.3;\n"
            "    }\n"
            "    equations\n    {\n"
            "        U               0.7;\n"
            "    }\n"
            "}\n"
        )
    else:
        algo = (
            "PIMPLE\n{\n"
            "    nOuterCorrectors 1;\n"
            "    nCorrectors      2;\n"
            "    nNonOrthogonalCorrectors 0;\n"
            "}\n"
        )

    return (
        _foam_file_header("dictionary", "fvSolution", "system")
        + solvers
        + algo
        + "// ************************************************************************* //\n"
    )


def render_transport_properties(cfg: SimConfig) -> str:
    return (
        _foam_file_header("dictionary", "transportProperties", "constant")
        + "transportModel  Newtonian;\n\n"
        + f"nu              [0 2 -1 0 0 0 0] {cfg.nu:.6g};\n\n"
        + "// ************************************************************************* //\n"
    )


def render_turbulence_properties() -> str:
    return (
        _foam_file_header("dictionary", "turbulenceProperties", "constant")
        + "simulationType  laminar;\n\n"
        + "// ************************************************************************* //\n"
    )


def render_u_field(cfg: SimConfig, has_obstacle: bool) -> str:
    u = cfg.u_inlet
    obstacle_patch = (
        "    obstacleWall\n    {\n        type            noSlip;\n    }\n"
        if has_obstacle
        else ""
    )
    return (
        _foam_file_header("volVectorField", "U", "0")
        + "dimensions      [0 1 -1 0 0 0 0];\n\n"
        + f"internalField   uniform (0 0 {u:.6g});\n\n"
        + "boundaryField\n{\n"
        + f"    inlet\n    {{\n        type            fixedValue;\n        value           uniform (0 0 {u:.6g});\n    }}\n"
        + f"    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform (0 0 0);\n        value           uniform (0 0 {u:.6g});\n    }}\n"
        + "    sides\n    {\n        type            slip;\n    }\n"
        + obstacle_patch
        + "}\n\n"
        + "// ************************************************************************* //\n"
    )


def render_p_field(has_obstacle: bool) -> str:
    obstacle_patch = (
        "    obstacleWall\n    {\n        type            zeroGradient;\n    }\n"
        if has_obstacle
        else ""
    )
    return (
        _foam_file_header("volScalarField", "p", "0")
        + "dimensions      [0 2 -2 0 0 0 0];\n\n"
        + "internalField   uniform 0;\n\n"
        + "boundaryField\n{\n"
        + "    inlet\n    {\n        type            zeroGradient;\n    }\n"
        + "    outlet\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }\n"
        + "    sides\n    {\n        type            zeroGradient;\n    }\n"
        + obstacle_patch
        + "}\n\n"
        + "// ************************************************************************* //\n"
    )


def write_cell_set(path: Path, cell_ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _foam_file_header("cellSet", path.name, "constant/polyMesh/sets")
    body = "\n".join(str(cid) for cid in cell_ids)
    path.write_text(f"{header}{len(cell_ids)}\n(\n{body}\n)\n\n// ************************************************************************* //\n")


def create_base_case(base_dir: Path, cfg: SimConfig) -> None:
    """Create the master OpenFOAM base case template (ready for blockMesh)."""
    for sub in ("system", "constant", "0.with_obstacle", "0.no_obstacle"):
        (base_dir / sub).mkdir(parents=True, exist_ok=True)

    (base_dir / "system" / "blockMeshDict").write_text(render_block_mesh_dict(cfg))
    (base_dir / "system" / "controlDict").write_text(render_control_dict(cfg))
    (base_dir / "system" / "fvSchemes").write_text(render_fv_schemes(cfg))
    (base_dir / "system" / "fvSolution").write_text(render_fv_solution(cfg))

    (base_dir / "constant" / "transportProperties").write_text(render_transport_properties(cfg))
    (base_dir / "constant" / "turbulenceProperties").write_text(render_turbulence_properties())

    (base_dir / "0.with_obstacle" / "U").write_text(render_u_field(cfg, has_obstacle=True))
    (base_dir / "0.with_obstacle" / "p").write_text(render_p_field(has_obstacle=True))

    (base_dir / "0.no_obstacle" / "U").write_text(render_u_field(cfg, has_obstacle=False))
    (base_dir / "0.no_obstacle" / "p").write_text(render_p_field(has_obstacle=False))

    run_base = base_dir / "Allrun.base"
    run_base.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        "blockMesh > log.blockMesh 2>&1\n"
    )
    run_base.chmod(0o755)


def prepare_frame_case(
    frame_path: Path,
    case_dir: Path,
    base_dir: Path,
    cfg: SimConfig,
) -> tuple[bool, list[list[bool]]]:
    """Create an individual OpenFOAM frame case from the meshed base_case.

    Returns:
        (has_obstacle, solid_xy)
    """
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Copy system & constant (including pre-generated polyMesh if present)
    shutil.copytree(base_dir / "system", case_dir / "system")
    shutil.copytree(base_dir / "constant", case_dir / "constant")

    fluid_ids, solid_xy = load_cell_mask(frame_path, cfg)
    total_cells = cfg.nx * cfg.ny * cfg.nz
    has_obstacle = len(fluid_ids) < total_cells

    zero_src = base_dir / ("0.with_obstacle" if has_obstacle else "0.no_obstacle")

    if has_obstacle:
        shutil.copytree(zero_src, case_dir / "0.orig")
        write_cell_set(case_dir / "constant" / "polyMesh" / "sets" / "fluidCells", fluid_ids)
        prep_cmd = (
            "subsetMesh fluidCells -patch obstacleWall -overwrite > log.subsetMesh 2>&1\n"
            "sed -i '/obstacleWall/,/}/ { s/type[[:space:]]*empty;/type            wall;/; "
            "s/inGroups[[:space:]]*1(empty);/inGroups        1(wall);/; }' constant/polyMesh/boundary\n"
            "rm -rf 0 && cp -r 0.orig 0\n"
        )
    else:
        shutil.copytree(zero_src, case_dir / "0")
        prep_cmd = ""

    run_script = case_dir / "Allrun"
    run_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        f"{prep_cmd}"
        f"{cfg.solver} > log.{cfg.solver} 2>&1\n"
        "postProcess -func vorticity -latestTime > log.vorticity 2>&1\n"
        "postProcess -func writeCellCentres -latestTime > log.cellCentres 2>&1\n"
    )
    run_script.chmod(0o755)

    return has_obstacle, solid_xy
