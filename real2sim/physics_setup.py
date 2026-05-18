"""
physics_setup.py
────────────────
Import the NuRec-exported USD scene into Isaac Sim, apply physics collision
APIs to all mesh primitives, add a ground plane, set physics scene properties,
and spawn the robot model at the Real2Sim-calibrated pose.

The resulting USD is saved to --output_usd and can be loaded directly by an
Isaac Sim training environment or the IsaacGym / OmniIsaacGymEnvs pipeline.

Run with Isaac Sim's bundled Python interpreter:
    # Linux
    ~/.local/share/ov/pkg/isaac_sim-*/python.sh real2sim/physics_setup.py \\
        --scene_usd  /data/scene.usd \\
        --robot_usd  /path/to/franka/franka.usd \\
        --output_usd /data/physics_scene.usd

    # Windows
    "C:/Users/<user>/AppData/Local/ov/pkg/isaac_sim-*/python.bat" \\
        real2sim/physics_setup.py ...

Isaac Sim robot asset library (local Nucleus):
    omniverse://localhost/NVIDIA/Assets/Isaac/4.0/Isaac/Robots/
    e.g. Franka/franka.usd, UniversalRobots/ur5e/ur5e.usd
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

try:
    from omni.isaac.kit import SimulationApp  # type: ignore
    _ISAAC_AVAILABLE = True
except ImportError:
    _ISAAC_AVAILABLE = False
    log.warning(
        "omni.isaac.kit not found. "
        "Run this script using Isaac Sim's python.sh / python.bat."
    )


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Add physics colliders and spawn robot in Isaac Sim.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # TODO: Update these paths to your actual USD files.
    p.add_argument("--scene_usd", required=True,
                   help="Path to the NuRec-exported environment USD.")
    p.add_argument("--robot_usd", required=True,
                   help="Path to the robot USD asset.")
    p.add_argument("--output_usd", required=True,
                   help="Destination path for the physics-enabled combined USD.")

    # Robot pose from Real2Sim calibration.
    # TODO: Replace defaults with the translation/rotation from your calibration.
    p.add_argument("--robot_pos", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                   metavar=("X", "Y", "Z"),
                   help="Robot base position in world frame (metres).")
    p.add_argument("--robot_rot", nargs=4, type=float, default=[1.0, 0.0, 0.0, 0.0],
                   metavar=("W", "X", "Y", "Z"),
                   help="Robot base orientation as quaternion (w, x, y, z).")
    p.add_argument("--robot_prim_path", default="/World/Robot",
                   help="USD prim path where the robot asset will be referenced.")

    # Physics scene properties
    p.add_argument("--gravity", type=float, default=-9.81,
                   help="Gravitational acceleration in the -Z direction (m/s²).")
    p.add_argument("--physics_dt", type=float, default=1.0 / 60.0,
                   help="Physics simulation time-step (seconds).")
    p.add_argument("--no_ground_plane", action="store_true",
                   help="Do not add a default ground plane.")

    # Collision approximation
    # TODO: Use 'convexDecomposition' for complex concave meshes.
    p.add_argument("--collision_approx", default="convexHull",
                   choices=["convexHull", "convexDecomposition", "boundingCube", "none"],
                   help="Mesh collision approximation method.")
    return p


# ── Isaac Sim pipeline ─────────────────────────────────────────────────────

def run_physics_setup(args: argparse.Namespace) -> None:
    """Full pipeline. Must be called from the Isaac Sim Python environment."""
    log.info("Starting Isaac Sim (headless) …")
    sim_app = SimulationApp({"headless": True, "anti_aliasing": 0})

    # Late imports are only valid after SimulationApp is constructed.
    import omni.usd                                                         # type: ignore
    from omni.isaac.core import World                                       # type: ignore
    from omni.isaac.core.utils.stage import (                              # type: ignore
        add_reference_to_stage,
        open_stage,
        save_stage,
    )
    from pxr import Gf, UsdGeom, UsdPhysics                               # type: ignore

    # ── 1. Open the environment USD ───────────────────────────────────────
    log.info(f"Opening scene: {args.scene_usd}")
    open_stage(args.scene_usd)
    stage = omni.usd.get_context().get_stage()

    # ── 2. Initialise World (creates /physicsScene prim automatically) ────
    world = World(physics_dt=args.physics_dt)
    world.reset()

    # Configure gravity direction and magnitude.
    physics_scene_prim = stage.GetPrimAtPath("/physicsScene")
    if physics_scene_prim.IsValid():
        scene = UsdPhysics.Scene(physics_scene_prim)
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(abs(args.gravity))
        log.info(f"Gravity: {abs(args.gravity):.2f} m/s² (Z-down)")
    else:
        log.warning("PhysicsScene prim not found; gravity not configured.")

    # ── 3. Apply CollisionAPI to all scene meshes ─────────────────────────
    log.info(f"Adding CollisionAPI ({args.collision_approx}) to scene meshes …")
    n_colliders = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdPhysics.CollisionAPI.Get(stage, prim.GetPath()):
            continue  # Already has collision – skip.
        UsdPhysics.CollisionAPI.Apply(prim)
        if args.collision_approx != "none":
            mesh_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mesh_api.CreateApproximationAttr().Set(args.collision_approx)
        n_colliders += 1
    log.info(f"Applied CollisionAPI to {n_colliders} mesh prim(s).")

    # ── 4. Ground plane ───────────────────────────────────────────────────
    if not args.no_ground_plane:
        world.scene.add_default_ground_plane()
        log.info("Default ground plane added at Z = 0.")

    # ── 5. Spawn robot ────────────────────────────────────────────────────
    log.info(f"Spawning robot from: {args.robot_usd}")
    add_reference_to_stage(usd_path=args.robot_usd, prim_path=args.robot_prim_path)

    robot_prim = stage.GetPrimAtPath(args.robot_prim_path)
    if robot_prim.IsValid():
        xformable = UsdGeom.Xformable(robot_prim)
        xformable.ClearXformOpOrder()

        tx, ty, tz = args.robot_pos
        xformable.AddTranslateOp().Set(Gf.Vec3d(tx, ty, tz))

        qw, qx, qy, qz = args.robot_rot
        xformable.AddOrientOp().Set(Gf.Quatd(qw, qx, qy, qz))

        log.info(
            f"Robot placed at pos=({tx:.3f}, {ty:.3f}, {tz:.3f})  "
            f"quat=({qw:.3f}, {qx:.3f}, {qy:.3f}, {qz:.3f})"
        )
    else:
        log.warning(
            f"Robot prim not found at '{args.robot_prim_path}' – pose not applied."
        )

    # ── 6. Save the combined, physics-enabled USD ─────────────────────────
    output_path = Path(args.output_usd).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Saving physics-enabled USD to: {output_path}")
    save_stage(str(output_path))
    log.info("Physics setup complete.")

    sim_app.close()


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()

    if not _ISAAC_AVAILABLE:
        log.error("Isaac Sim Python environment is required. Exiting.")
        sys.exit(1)

    for path_arg, label in [(args.scene_usd, "scene_usd"),
                             (args.robot_usd, "robot_usd")]:
        if not Path(path_arg).exists():
            log.error(f"--{label} path not found: {path_arg}")
            sys.exit(1)

    try:
        run_physics_setup(args)
    except Exception as exc:
        log.exception(f"Error during physics setup: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
