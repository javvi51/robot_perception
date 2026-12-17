"""Visualize OBJ meshes in assets/hoses/ using Open3D.

Usage:
    uv run python tools/view_obj.py                          # all assets/hoses/*.obj
    uv run python tools/view_obj.py assets/hoses/part_c.obj
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOSES_DIR = REPO_ROOT / "assets" / "hoses"

PART_COLORS = [
    (0.18, 0.55, 0.85),
    (0.90, 0.45, 0.20),
    (0.20, 0.72, 0.48),
    (0.75, 0.35, 0.80),
]


def is_git_lfs_pointer(path: Path) -> bool:
    """Return True if the file is an un-fetched Git LFS pointer."""
    try:
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        return first_line == "version https://git-lfs.github.com/spec/v1"
    except UnicodeDecodeError:
        return False


def load_obj_mesh(path: Path, color=(0.18, 0.55, 0.85), offset=np.zeros(3, dtype=np.float64)):
    """Load an OBJ mesh into Open3D, compute normals, color if untextured, and translate."""
    if is_git_lfs_pointer(path):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the actual mesh data. "
            "Run `git lfs pull` (or copy the real .obj file) first."
        )

    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=True)
    if mesh.is_empty():
        raise RuntimeError(f"Failed to load non-empty mesh from {path}")

    mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors() and not mesh.has_textures():
        mesh.paint_uniform_color(color)
    if np.any(offset != 0):
        mesh.translate(offset)
    return mesh


def main():
    parser = argparse.ArgumentParser(description="Display OBJ meshes in Open3D.")
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="One or more .obj files (defaults to all .obj files in assets/hoses/).",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=0.25,
        help="Horizontal X spacing (m) between meshes when displaying multiple files.",
    )
    parser.add_argument(
        "--wireframe",
        action="store_true",
        help="Render meshes in wireframe mode.",
    )
    args = parser.parse_args()

    files = args.files if args.files else sorted(DEFAULT_HOSES_DIR.glob("*.obj"))
    if not files:
        raise FileNotFoundError(f"No .obj files found in {DEFAULT_HOSES_DIR}")

    scene_objs = [o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)]
    for i, path in enumerate(files):
        offset = np.array([i * args.spacing, 0.0, 0.0], dtype=np.float64)
        color = PART_COLORS[i % len(PART_COLORS)]
        mesh = load_obj_mesh(path, color=color, offset=offset)
        scene_objs.append(mesh)
        print(
            f"Loaded {path.name}: {len(mesh.vertices)} verts, {len(mesh.triangles)} tris "
            f"(offset x={offset[0]:.2f} m)"
        )

    o3d.visualization.draw_geometries(
        scene_objs,
        window_name="Hose OBJ Viewer (Open3D)",
        width=1280,
        height=720,
        mesh_show_wireframe=args.wireframe,
    )


if __name__ == "__main__":
    main()
