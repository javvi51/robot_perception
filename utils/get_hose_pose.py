"""Segment cylindrical hoses from Fast-FoundationStereo depth and estimate 3D poses.

Uses the Intel RealSense + Fast-FoundationStereo pipeline from
``utils/test_foundstereo.py`` and ``utils/scene_filters.py`` to capture a
metric depth image, then segments individual hoses using geometric rules:

1. Compute surface normals and mean curvature from Sobel/Laplacian gradients.
2. Mask out depth discontinuities and high-negative-curvature boundary valleys.
3. Keep smooth cylindrical ridge regions consistent with the known hose diameter.
4. Thin the ridge mask to 1D centerlines (Zhang-Suen thinning) and split into
   connected hose instances.
5. Dilate each 1D centerline back by the projected hose radius ``(fx * R / Z)``.
6. Back-project each segmented hose + centerline to 3D and visualize in viser.
"""

import argparse
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import viser

UTILS_DIR = Path(__file__).resolve().parent
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from scene_filters import (
    FastFoundationStereo,
    apply_table_filter,
    depth_to_point_cloud,
    ffs_depth_from_stereo,
)
from test_foundstereo import RealSenseStereoCamera

HOSE_PALETTE = [
    (230, 57, 70),
    (42, 157, 143),
    (233, 196, 106),
    (69, 123, 157),
    (244, 162, 97),
    (155, 93, 229),
    (0, 187, 249),
    (241, 91, 181),
]


# region Geometry & Curvature
def compute_normals_and_curvature(depth_m: np.ndarray, intrinsics, smooth_ksize: int = 5):
    """Compute depth gradient magnitude, unit surface normals, and metric mean curvature.

    Returns:
        grad_mag: (H, W) float32 depth gradient magnitude (m/px).
        normals: (H, W, 3) float32 unit surface normals pointing toward the camera.
        mean_curvature: (H, W) float32 mean curvature H in 1/m (positive on ridges,
            strongly negative in valleys).
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if smooth_ksize >= 3:
        depth_smooth = cv2.GaussianBlur(depth, (smooth_ksize, smooth_ksize), 0.0)
    else:
        depth_smooth = depth

    # Sobel 3x3 has sum-of-weights 8, so dividing by 8 yields m/px.
    dz_du = cv2.Sobel(depth_smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dz_dv = cv2.Sobel(depth_smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_mag = np.hypot(dz_du, dz_dv)

    safe_z = np.where(depth_smooth > 1e-4, depth_smooth, 1.0)
    fx = float(intrinsics.fx)
    fy = float(intrinsics.fy)

    # Surface normal n ~ (dz/dx, dz/dy, -1) normalized.
    nx = dz_du * (fx / safe_z)
    ny = dz_dv * (fy / safe_z)
    nz = np.full_like(safe_z, -1.0)
    norm = np.sqrt(nx * nx + ny * ny + 1.0)
    nx /= norm
    ny /= norm
    nz /= norm
    normals = np.stack((nx, ny, nz), axis=-1)

    # Mean curvature H = 0.5 * div(n) in metric coordinates (1/m).
    # For a cylinder of radius R, the spine ridge has H ~ +0.5 / R,
    # whereas valleys between touching hoses have H << 0.
    dnx_du = cv2.Sobel(nx, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dny_dv = cv2.Sobel(ny, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    du_m = safe_z / fx
    dv_m = safe_z / fy
    mean_curvature = 0.5 * ((dnx_du / du_m) + (dny_dv / dv_m))

    # Blend with Laplacian sign check to suppress noisy single-pixel spikes.
    lap = cv2.Laplacian(depth_smooth, cv2.CV_32F, ksize=3)
    mean_curvature = np.where(np.isfinite(lap), mean_curvature, 0.0)

    return grad_mag, normals, mean_curvature


# endregion


# region Hose Segmentation
def segment_hoses_from_depth(
    depth_m: np.ndarray,
    intrinsics,
    hose_diameter_m: float = 0.025,
    z_min: float = 0.15,
    z_max: float = 1.50,
    depth_jump_thresh: float = 0.008,
    valley_curvature_factor: float = -0.35,
    min_ridge_curvature_factor: float = 0.12,
    min_centerline_px: int = 25,
    valid_mask: np.ndarray | None = None,
):
    """Segment a metric depth map into individual cylindrical hoses.

    Args:
        depth_m: (H, W) metric depth map in meters.
        intrinsics: Camera intrinsics with fx, fy, ppx, ppy, width, height.
        hose_diameter_m: Known outer diameter of the hoses in meters.
        z_min: Minimum valid depth (m).
        z_max: Maximum valid depth (m).
        depth_jump_thresh: Sobel depth gradient threshold (m/px) for boundaries.
        valley_curvature_factor: Threshold multiplier on (1 / R) below which
            negative mean curvature is treated as a boundary valley.
        min_ridge_curvature_factor: Threshold multiplier on (1 / R) above which
            positive mean curvature is kept as a cylindrical spine ridge.
        min_centerline_px: Minimum number of pixels for a valid 1D centerline.

    Returns:
        instances: List of dicts, each with ``id``, ``mask``, ``centerline``,
            ``radius_px``, and ``median_depth_m``.
        debug: Dict with intermediate maps (``grad_mag``, ``mean_curvature``,
            ``ridge_mask``, ``skeleton``).
    """
    hose_radius_m = max(hose_diameter_m * 0.5, 1e-4)
    valid = np.isfinite(depth_m) & (depth_m > z_min) & (depth_m < z_max)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)

    grad_mag, normals, mean_curvature = compute_normals_and_curvature(depth_m, intrinsics)

    valley_thresh = valley_curvature_factor / hose_radius_m
    ridge_thresh = min_ridge_curvature_factor / hose_radius_m

    # 1. Remove depth discontinuities and high-curvature valleys.
    non_boundary = valid & (grad_mag <= depth_jump_thresh) & (mean_curvature >= valley_thresh)

    # 2. Keep smooth cylindrical ridges (suppresses flat background planes where H ~ 0).
    ridge_mask = non_boundary & (mean_curvature >= ridge_thresh)

    # Morphological cleanup before thinning so centerlines are clean 1D curves.
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ridge_u8 = cv2.morphologyEx(ridge_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel_clean)
    ridge_u8 = cv2.morphologyEx(ridge_u8, cv2.MORPH_CLOSE, kernel_clean)

    # 3. Extract 1D centerlines via Zhang-Suen thinning.
    skeleton = cv2.ximgproc.thinning(ridge_u8, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)

    # 4. Label connected centerline components and dilate each back by projected hose radius.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton, connectivity=8)
    f_avg = 0.5 * (float(intrinsics.fx) + float(intrinsics.fy))

    raw_instances = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_centerline_px:
            continue

        centerline = labels == label_id
        median_z = float(np.median(depth_m[centerline]))
        radius_px = max(1, int(round((f_avg * hose_radius_m) / max(median_z, 1e-3))))

        ksize = 2 * radius_px + 1
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(centerline.astype(np.uint8) * 255, kernel_dilate) > 0
        # Keep dilated mask constrained to valid depth pixels near the hose.
        hose_mask = dilated & valid

        raw_instances.append(
            {
                "id": len(raw_instances),
                "mask": hose_mask,
                "centerline": centerline,
                "radius_px": radius_px,
                "median_depth_m": median_z,
                "normals": normals,
            }
        )

    debug = {
        "grad_mag": grad_mag,
        "mean_curvature": mean_curvature,
        "ridge_mask": ridge_u8 > 0,
        "skeleton": skeleton > 0,
    }
    return raw_instances, debug


# endregion


# region 3D Pose Estimation
def estimate_hose_pose_3d(depth_m: np.ndarray, instance: dict, intrinsics):
    """Back-project a segmented hose mask and centerline, and compute a 4x4 grasp pose.

    The pose origin is placed at the midpoint of the 3D centerline, with:
    - X axis: tangent along the hose centerline
    - Z axis: pointing into the hose (away from camera, aligned with approach direction)
    - Y axis: Z x X
    """
    mask_depth = np.where(instance["mask"], depth_m, 0.0).astype(np.float32)
    hose_points, _, _, _ = depth_to_point_cloud(mask_depth, intrinsics, depth_scale=1.0)

    cl_depth = np.where(instance["centerline"], depth_m, 0.0).astype(np.float32)
    cl_points, _, _, _ = depth_to_point_cloud(cl_depth, intrinsics, depth_scale=1.0)

    if len(cl_points) < 3 or len(hose_points) < 3:
        return None

    # Sort centerline points along its dominant PCA axis to find the midpoint.
    cl_mean = cl_points.mean(axis=0)
    centered = cl_points - cl_mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    tangent = vt[0]
    if tangent[0] < 0:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent)

    proj = centered @ tangent
    mid_idx = int(np.argmin(np.abs(proj - np.median(proj))))
    origin = cl_points[mid_idx]

    # Approach Z-axis: average inward normal (pointing +Z away from camera).
    mean_normal = instance["normals"][instance["centerline"]].mean(axis=0)
    z_axis = -mean_normal  # normals point toward camera (-Z), flip to approach into hose (+Z)
    if np.dot(z_axis, np.array([0.0, 0.0, 1.0])) < 0:
        z_axis = -z_axis
    z_axis = z_axis - np.dot(z_axis, tangent) * tangent
    z_norm = np.linalg.norm(z_axis)
    z_axis = z_axis / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    y_axis = np.cross(z_axis, tangent)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    pose[:3, 3] = origin

    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    xyzrxryrz = np.concatenate((origin, rvec.reshape(3))).tolist()

    return {
        "id": instance["id"],
        "hose_points": hose_points,
        "centerline_points": cl_points,
        "pose_camera": pose,
        "xyzrxryrz": xyzrxryrz,
        "radius_px": instance["radius_px"],
        "median_depth_m": instance["median_depth_m"],
    }


# endregion


def make_table_plane_mesh(origin: np.ndarray, normal: np.ndarray, size: float = 1.0):
    """Build a 2-triangle quad mesh centered at ``origin`` orthogonal to ``normal``."""
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    n = np.asarray(normal, dtype=np.float32).reshape(3)
    n /= max(float(np.linalg.norm(n)), 1e-8)

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(n, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    half = 0.5 * float(size)
    vertices = np.stack(
        [
            origin - half * u - half * v,
            origin + half * u - half * v,
            origin + half * u + half * v,
            origin - half * u + half * v,
        ],
        axis=0,
    ).astype(np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return vertices, faces


def run(args):
    print("Loading Fast-FoundationStereo (first inference is slow)...")
    model = FastFoundationStereo()
    camera = RealSenseStereoCamera(args.width, args.height, args.fps, args.emitter)

    server = viser.ViserServer(port=args.viser_port)
    server.scene.set_up_direction("-y")
    server.scene.add_frame("/camera", axes_length=0.05, axes_radius=0.002)
    print(f"Viser running at http://localhost:{args.viser_port}")

    with server.gui.add_folder("Hose Segmentation"):
        show_scene = server.gui.add_checkbox("Scene Point Cloud", initial_value=True)
        show_table = server.gui.add_checkbox("Table Plane", initial_value=True)
        show_hoses = server.gui.add_checkbox("Segmented Hoses", initial_value=True)
        show_centerlines = server.gui.add_checkbox("1D Centerlines", initial_value=True)
        point_size = server.gui.add_slider(
            "Point size", min=0.0005, max=0.01, step=0.0005, initial_value=0.002
        )
        recapture = server.gui.add_button("Recapture")

    with server.gui.add_folder("Segmentation Parameters"):
        depth_jump_slider = server.gui.add_slider(
            "Depth jump thresh (m/px)",
            min=0.001,
            max=0.01,
            step=0.0005,
            initial_value=min(max(args.depth_jump_thresh, 0.001), 0.01),
        )
        ridge_slider = server.gui.add_slider(
            "Min ridge curvature factor",
            min=0.0,
            max=1.0,
            step=0.02,
            initial_value=args.min_ridge_curvature_factor,
        )
        recompute_btn = server.gui.add_button("Recompute Segmentation")

    state = {
        "depth_m": None,
        "table_keep_mask": None,
        "scene": None,
        "table_plane": None,
        "hoses": [],
    }
    capture_requested = threading.Event()
    resegment_requested = threading.Event()
    capture_requested.set()

    def redraw(_=None):
        if state["scene"] is not None:
            pts, cols = state["scene"]
            server.scene.add_point_cloud(
                "/scene",
                points=pts,
                colors=cols,
                point_size=point_size.value,
                point_shape="rounded",
                visible=show_scene.value,
            )

        if state["table_plane"] is not None:
            t_origin, t_normal = state["table_plane"]
            t_verts, t_faces = make_table_plane_mesh(t_origin, t_normal, size=1.0)
            server.scene.add_mesh_simple(
                "/table_plane",
                vertices=t_verts,
                faces=t_faces,
                color=(90, 200, 255),
                opacity=0.35,
                side="double",
                visible=show_table.value,
            )
        else:
            try:
                server.scene.remove_by_name("/table_plane")
            except Exception:
                pass

        # Clear previous hose nodes up to a safe cap
        for i in range(32):
            for prefix in ("/hoses/hose_", "/centerlines/cl_", "/poses/hose_"):
                try:
                    server.scene.remove_by_name(f"{prefix}{i}")
                except Exception:
                    pass

        for hose in state["hoses"]:
            idx = hose["id"]
            color = HOSE_PALETTE[idx % len(HOSE_PALETTE)]
            server.scene.add_point_cloud(
                f"/hoses/hose_{idx}",
                points=hose["hose_points"],
                colors=color,
                point_size=point_size.value * 1.3,
                point_shape="rounded",
                visible=show_hoses.value,
            )
            server.scene.add_point_cloud(
                f"/centerlines/cl_{idx}",
                points=hose["centerline_points"],
                colors=(255, 255, 255),
                point_size=point_size.value * 2.0,
                point_shape="rounded",
                visible=show_centerlines.value,
            )
            pose = hose["pose_camera"]
            # Convert rotation matrix to wxyz quaternion via trace/eigen or viser.transforms
            R = pose[:3, :3]
            wxyz = viser.transforms.SO3.from_matrix(R).wxyz
            server.scene.add_frame(
                f"/poses/hose_{idx}",
                wxyz=wxyz,
                position=pose[:3, 3],
                axes_length=0.04,
                axes_radius=0.002,
            )

    for handle in (show_scene, show_table, show_hoses, show_centerlines, point_size):
        handle.on_update(redraw)
    recompute_btn.on_click(lambda _: resegment_requested.set())
    recapture.on_click(lambda _: capture_requested.set())

    try:
        while True:
            if capture_requested.is_set():
                capture_requested.clear()
                recapture.disabled = True
                print("Capturing stereo IR frame...")
                left_ir, right_ir, _ = camera.capture()

                t0 = time.perf_counter()
                depth_m = ffs_depth_from_stereo(
                    model, left_ir, right_ir, camera.intrinsics, camera.baseline_m
                )
                print(f"Fast-FoundationStereo depth: {(time.perf_counter() - t0) * 1000.0:.0f} ms")

                # Crop to [z_min, z_max] and optionally segment out the dominant table plane
                cropped_depth = np.where(
                    (depth_m > args.z_min) & (depth_m < args.z_max), depth_m, 0.0
                ).astype(np.float32)

                table_keep_mask = None
                table_plane = None
                scene_depth = cropped_depth
                if args.table_mode:
                    _, scene_depth, table_keep_mask, table_plane = apply_table_filter(
                        left_ir,
                        cropped_depth,
                        camera.intrinsics,
                        depth_scale=1.0,
                        ransac_thres=args.ransac_thres,
                    )
                    print(
                        f"Table filter: kept {int(np.count_nonzero(table_keep_mask))} foreground pixels."
                    )
                state["depth_m"] = depth_m
                state["table_keep_mask"] = table_keep_mask
                state["table_plane"] = table_plane

                scene_pts, rows, cols, _ = depth_to_point_cloud(
                    scene_depth,
                    camera.intrinsics,
                    depth_scale=1.0,
                )
                scene_colors = np.repeat(left_ir[rows, cols][:, None], 3, axis=1)
                state["scene"] = (scene_pts, scene_colors)

                resegment_requested.set()
                recapture.disabled = False

            if resegment_requested.is_set() and state["depth_m"] is not None:
                resegment_requested.clear()
                recompute_btn.disabled = True
                depth_m = state["depth_m"]
                instances, _ = segment_hoses_from_depth(
                    depth_m,
                    camera.intrinsics,
                    hose_diameter_m=args.hose_diameter,
                    z_min=args.z_min,
                    z_max=args.z_max,
                    depth_jump_thresh=depth_jump_slider.value,
                    min_ridge_curvature_factor=ridge_slider.value,
                    min_centerline_px=args.min_centerline_px,
                    valid_mask=state["table_keep_mask"],
                )
                hoses = []
                for inst in instances:
                    pose_info = estimate_hose_pose_3d(depth_m, inst, camera.intrinsics)
                    if pose_info is not None:
                        hoses.append(pose_info)
                state["hoses"] = hoses
                print(
                    f"Segmented {len(hoses)} hose(s) "
                    f"(jump={depth_jump_slider.value:.4f}, "
                    f"ridge={ridge_slider.value:.2f})."
                )
                redraw()
                recompute_btn.disabled = False

            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segment cylindrical hoses from Fast-FoundationStereo depth and estimate 3D poses."
    )
    parser.add_argument("--width", type=int, default=848, help="RealSense stream width.")
    parser.add_argument("--height", type=int, default=480, help="RealSense stream height.")
    parser.add_argument("--fps", type=int, default=15, help="RealSense stream framerate.")
    parser.add_argument(
        "--emitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the IR dot projector.",
    )
    parser.add_argument("--hose-diameter", type=float, default=0.015, help="Known hose diameter (m).")
    parser.add_argument("--z-min", type=float, default=0.15, help="Min valid depth (m).")
    parser.add_argument("--z-max", type=float, default=1.50, help="Max valid depth (m).")
    parser.add_argument(
        "--depth-jump-thresh",
        type=float,
        default=0.006,
        help="Sobel depth gradient threshold (m/px) for depth discontinuities.",
    )
    parser.add_argument(
        "--min-ridge-curvature-factor",
        type=float,
        default=0.12,
        help="Minimum mean curvature factor (multiplied by 1/R) for cylindrical ridges.",
    )
    parser.add_argument(
        "--min-centerline-px",
        type=int,
        default=25,
        help="Minimum thinned centerline length in pixels.",
    )
    parser.add_argument(
        "--table-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit and segment out the dominant table plane so only foreground hoses remain.",
    )
    parser.add_argument(
        "--ransac-thres",
        type=float,
        default=0.005,
        help="Height threshold (m) above the fitted table plane to keep foreground points.",
    )
    parser.add_argument("--viser-port", type=int, default=8080, help="Viser server port.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
