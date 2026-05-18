"""
nurec_export.py
───────────────
Export a real-world scene captured with NVIDIA Omniverse NuRec into a
Universal Scene Description (USD) file for use in Isaac Sim.

NuRec is an Omniverse extension that reconstructs 3-D scenes from a
monocular video stream using neural representations (NeRF / Gaussian
splatting) and exports the result as USD with embedded geometry and
materials.

This script automates the headless NuRec → USD pipeline:
  1. Start a headless Omniverse SimulationApp.
  2. Enable the NuRec Omniverse extension.
  3. Load the NuRec reconstruction data from --input_nurec_path.
  4. Save the populated USD stage to --output_usd_path.

Run this with Isaac Sim's bundled Python interpreter, NOT system Python:
    # Linux
    ~/.local/share/ov/pkg/isaac_sim-*/python.sh real2sim/nurec_export.py \\
        --input_nurec_path /data/nurec_capture \\
        --output_usd_path  /data/scene.usd

    # Windows
    "C:/Users/<user>/AppData/Local/ov/pkg/isaac_sim-*/python.bat" \\
        real2sim/nurec_export.py \\
        --input_nurec_path C:/data/nurec_capture \\
        --output_usd_path  C:/data/scene.usd
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── CLI (parsed before SimulationApp to avoid kit argument conflicts) ───────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export an Omniverse NuRec capture to a USD file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # TODO: Set --input_nurec_path to the directory produced by the NuRec extension
    #       (usually contains a .nurec project file and/or mesh/point-cloud data).
    p.add_argument("--input_nurec_path", required=True,
                   help="Path to the NuRec project directory or .nurec file.")
    # TODO: Set --output_usd_path to the desired location of the exported USD.
    p.add_argument("--output_usd_path", required=True,
                   help="Destination path for the exported USD file (e.g. scene.usd).")
    # TODO: Verify the extension name against your Omniverse / NuRec version.
    #       Use the Omniverse Extension Manager UI to find the correct name.
    p.add_argument("--nurec_extension", default="omni.nurec",
                   help="Omniverse kit extension ID for NuRec.")
    p.add_argument("--headless", action="store_true", default=True,
                   help="Run SimulationApp without a GUI (recommended for automation).")
    p.add_argument("--up_axis", default="Y", choices=["Y", "Z"],
                   help="USD stage up-axis (Y for most DCC tools, Z for robotics).")
    return p


# ── Omniverse pipeline ─────────────────────────────────────────────────────

def run_export(args: argparse.Namespace) -> None:
    """Full Omniverse pipeline. Must run inside the Isaac Sim Python env."""

    # ── 1. Launch SimulationApp ───────────────────────────────────────────
    log.info("Starting Omniverse SimulationApp …")
    from omni.isaac.kit import SimulationApp  # type: ignore

    sim_app = SimulationApp({"headless": args.headless, "anti_aliasing": 0})

    # After SimulationApp is constructed, kit extensions become available.
    import omni.usd                                          # type: ignore
    import omni.kit.app                                      # noqa: F401

    # ── 2. Enable the NuRec extension ────────────────────────────────────
    log.info(f"Enabling extension: {args.nurec_extension}")
    from omni.isaac.core.utils.extensions import enable_extension  # type: ignore

    try:
        enable_extension(args.nurec_extension)
    except Exception as exc:
        log.error(
            f"Could not enable '{args.nurec_extension}': {exc}\n"
            "TODO: Update --nurec_extension to the correct kit extension ID.\n"
            "      Open the Omniverse Extension Manager to find the right name."
        )
        sim_app.close()
        sys.exit(1)

    # ── 3. Create a fresh USD stage ───────────────────────────────────────
    log.info("Creating new USD stage …")
    ctx   = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()

    # Set stage metadata
    from pxr import UsdGeom  # type: ignore
    UsdGeom.SetStageUpAxis(stage, args.up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)   # SI units (metres)

    # ── 4. Load NuRec reconstruction ──────────────────────────────────────
    input_path = Path(args.input_nurec_path).resolve()
    log.info(f"Loading NuRec data from: {input_path}")

    # TODO: Implement the data-loading step for your NuRec version.
    #       Three common patterns are shown below — uncomment the one that
    #       matches your workflow.
    #
    # ── Pattern A: NuRec Python API (preferred when available) ────────────
    #   import omni.nurec as nurec
    #   project_file = str(next(input_path.glob("*.nurec")))
    #   nurec.load_project(project_file)
    #   nurec.export_to_stage(stage, prim_path="/World/NuRecScene")
    #
    # ── Pattern B: Reference a USD that NuRec already exported ────────────
    #   from omni.isaac.core.utils.stage import add_reference_to_stage
    #   nurec_usd = input_path / "scene.usd"
    #   if not nurec_usd.exists():
    #       raise FileNotFoundError(f"NuRec USD not found: {nurec_usd}")
    #   add_reference_to_stage(str(nurec_usd), prim_path="/World/NuRecScene")
    #
    # ── Pattern C: Import OBJ / PLY mesh exported manually from NuRec ─────
    #   from omni.kit.commands import execute
    #   mesh_file = str(next(input_path.glob("*.obj")))
    #   execute("CreateReferenceCommand",
    #           usd_context=ctx,
    #           path_to=mesh_file,
    #           asset_path=mesh_file,
    #           prim_path="/World/NuRecMesh")

    raise NotImplementedError(
        "TODO: Uncomment and adapt one of the NuRec loading patterns above "
        "(see nurec_export.py lines 90-110)."
    )

    # ── 5. Save the populated stage ───────────────────────────────────────
    output_path = Path(args.output_usd_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Saving USD stage to: {output_path}")
    ctx.save_as_stage(str(output_path))
    log.info("USD export complete.")

    sim_app.close()


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()

    input_path = Path(args.input_nurec_path)
    if not input_path.exists():
        log.error(f"NuRec input path not found: {input_path}")
        sys.exit(1)

    output_path = Path(args.output_usd_path)
    if output_path.suffix.lower() not in {".usd", ".usda", ".usdc", ".usdz"}:
        log.warning(f"Output path does not have a USD extension: {output_path}")

    try:
        run_export(args)
    except NotImplementedError as exc:
        log.error(str(exc))
        sys.exit(1)
    except Exception as exc:
        log.exception(f"Unexpected error during NuRec export: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
