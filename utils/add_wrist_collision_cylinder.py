import argparse
from pathlib import Path
import shutil

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRIPPERS_DIR = (
    REPO_ROOT
    / "ext"
    / "gripper_descriptions"
    / "gripper_descriptions"
    / "assets"
    / "x_grippers"
)


def add_wrist_cylinder(
    gripper_dir: Path,
    radius: float = 0.04,
    height: float = 0.15,
    z_offset: float = 0.0,
    sections: int = 32,
    include_camera: bool = False,
    camera_radius: float = 0.015,
    camera_length: float = 0.09,
    camera_x_offset: float = 0.0,
    camera_y_offset: float = -0.06,
    camera_z_offset: float = 0.0,
    include_visual: bool = False,
):
    """Append a wrist collision cylinder (and optional camera cylinder) to coll_mesh.obj."""
    coll_path = gripper_dir / "coll_mesh.obj"
    base_backup_path = gripper_dir / "coll_mesh_base.obj"

    if not base_backup_path.exists():
        if not coll_path.exists():
            raise FileNotFoundError(f"Collision mesh not found: {coll_path}")
        shutil.copy2(coll_path, base_backup_path)

    base_mesh = trimesh.load(base_backup_path, force="mesh")
    z_base_top = float(base_mesh.bounds[0, 2]) + z_offset

    # Gripper +Z points from base toward fingertips, so above the base is -Z.
    cylinder = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    cylinder.apply_translation([0.0, 0.0, z_base_top - height / 2.0])
    extra_meshes = [cylinder]

    if include_camera:
        # Camera cylinder oriented along X, centered at (camera_x_offset, camera_y_offset, z_base_top + camera_z_offset)
        camera_cyl = trimesh.creation.cylinder(
            radius=camera_radius, height=camera_length, sections=sections
        )
        camera_cyl.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
        )
        camera_cyl.apply_translation(
            [camera_x_offset, camera_y_offset, z_base_top + camera_z_offset]
        )
        extra_meshes.append(camera_cyl)

    merged_coll = trimesh.util.concatenate([base_mesh, *extra_meshes])
    merged_coll.export(coll_path)

    print(f"Updated collision mesh: {coll_path}")
    print(f"  Wrist cylinder: radius={radius:.4f} m, height={height:.4f} m, Z range=[{z_base_top - height:.4f}, {z_base_top:.4f}] m")
    if include_camera:
        print(
            f"  Camera cylinder: radius={camera_radius:.4f} m, length={camera_length:.4f} m (along X), "
            f"center=[{camera_x_offset:.4f}, {camera_y_offset:.4f}, {z_base_top + camera_z_offset:.4f}] m"
        )
    print(f"  New coll_mesh bounds: {np.round(merged_coll.bounds, 4).tolist()}")

    if include_visual:
        vis_path = gripper_dir / "vis_mesh.obj"
        vis_backup_path = gripper_dir / "vis_mesh_base.obj"
        if not vis_backup_path.exists() and vis_path.exists():
            shutil.copy2(vis_path, vis_backup_path)
        if vis_backup_path.exists():
            vis_base = trimesh.load(vis_backup_path, force="mesh")
            merged_vis = trimesh.util.concatenate([vis_base, *extra_meshes])
            merged_vis.export(vis_path)
            print(f"Updated visual mesh: {vis_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add a wrist/forearm collision cylinder (and optional camera cylinder) to a gripper mesh."
    )
    parser.add_argument("--gripper", default="robotiq_hande_ext", help="Gripper directory name under x_grippers.")
    parser.add_argument("--grippers-dir", type=Path, default=DEFAULT_GRIPPERS_DIR, help="Path to x_grippers directory.")
    parser.add_argument("--radius", type=float, default=0.04, help="Wrist cylinder radius in meters (default: 0.04 m).")
    parser.add_argument("--height", type=float, default=0.15, help="Wrist cylinder height in meters extending in -Z (default: 0.15 m).")
    parser.add_argument("--z-offset", type=float, default=0.0, help="Optional Z offset from base min-Z in meters.")
    parser.add_argument("--sections", type=int, default=32, help="Number of radial segments for the cylinders.")
    parser.add_argument("--include-camera", action="store_true", help="Also add a collision cylinder for the flange-mounted camera.")
    parser.add_argument("--camera-radius", type=float, default=0.015, help="Camera cylinder radius in meters (default: 0.015 m).")
    parser.add_argument("--camera-length", type=float, default=0.09, help="Camera cylinder length along X in meters (default: 0.09 m).")
    parser.add_argument("--camera-x-offset", type=float, default=0.0, help="Camera center X offset in meters (default: 0.0 m).")
    parser.add_argument("--camera-y-offset", type=float, default=-0.06, help="Camera center Y offset in meters (default: -0.06 m).")
    parser.add_argument("--camera-z-offset", type=float, default=0.0, help="Camera center Z offset from flange in meters (default: 0.0 m).")
    parser.add_argument("--include-visual", action="store_true", help="Also append the cylinders to vis_mesh.obj.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    add_wrist_cylinder(
        gripper_dir=args.grippers_dir / args.gripper,
        radius=args.radius,
        height=args.height,
        z_offset=args.z_offset,
        sections=args.sections,
        include_camera=args.include_camera,
        camera_radius=args.camera_radius,
        camera_length=args.camera_length,
        camera_x_offset=args.camera_x_offset,
        camera_y_offset=args.camera_y_offset,
        camera_z_offset=args.camera_z_offset,
        include_visual=args.include_visual,
    )
