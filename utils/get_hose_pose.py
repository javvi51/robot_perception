"""Segment cylindrical hoses from depth, generate parallel-gripper grasps around
each hose centerline, and visualize them in viser.

Supports both ``bin`` mode (default, matching ``realsense_demo.py``) and
``table`` mode, as well as RealSense native depth (``--depth intel``) or
Fast-FoundationStereo depth (``--depth nvidia``).
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import trimesh
import viser
import yaml

UTILS_DIR = Path(__file__).resolve().parent
REPO_ROOT = UTILS_DIR.parent
for _p in (str(REPO_ROOT), str(UTILS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graspgenx.utils.collision_filter import filter_colliding_grasps
from graspgenx.x_grippers import resolve_gripper_info
from realsense_demo import (
    DEFAULT_COLLISION_THRESHOLD_M,
    DEFAULT_MAX_APPROACH_ANGLE_DEG,
    DEFAULT_MAX_SCENE_POINTS,
    DEFAULT_NUM_BIN_POINTS,
    DEFAULT_NUM_COLLISION_SAMPLES,
    camera_to_planner_transform,
    filter_grasps_from_above,
    sample_bin_collision_points,
    transform_point_cloud,
)
from scene_filters import (
    FastFoundationStereo,
    align_depth_to_color,
    apply_table_filter,
    camera_y_dist_to_tag,
    depth_to_point_cloud,
    detect_bin_walls,
    ffs_depth_from_stereo,
    inset_bin_roi_mask,
)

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


# region RealSense Capture
def capture_realsense_frame(
    depth_source: str,
    width: int,
    height: int,
    fps: int,
    emitter: bool,
    ffs_model=None,
    warmup_frames: int = 30,
    serial: str | None = "233522074894",
):
    """Capture aligned color (BGR) and metric depth (m) frames from RealSense.

    Matches ``realsense_demo.py``:
    - ``intel``: aligns native depth to color with temporal + hole-filling filters.
    - ``nvidia``: computes Fast-FoundationStereo depth from stereo IR and aligns to color.
    """
    pipeline, config = rs.pipeline(), rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)

    if depth_source == "intel":
        config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 10)
        temporal_filter = rs.temporal_filter()
        temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)
        hole_filling_filter = rs.hole_filling_filter()
        hole_filling_filter.set_option(rs.option.holes_fill, 2)
        align = rs.align(rs.stream.color)

        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)
        raw_depth_scale = depth_sensor.get_depth_scale()
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

        try:
            for _ in range(warmup_frames):
                aligned_frames = align.process(pipeline.wait_for_frames())
                d_frame = aligned_frames.get_depth_frame()
                if d_frame:
                    d_frame = temporal_filter.process(d_frame)
                    hole_filling_filter.process(d_frame)

            aligned_frames = align.process(pipeline.wait_for_frames())
            c_frame = aligned_frames.get_color_frame()
            d_frame = aligned_frames.get_depth_frame()
            if not c_frame or not d_frame:
                raise RuntimeError("RealSense camera failed to return aligned color + depth frames.")

            d_frame = hole_filling_filter.process(temporal_filter.process(d_frame))
            color_image = np.asanyarray(c_frame.get_data()).copy()
            depth_m = np.asanyarray(d_frame.get_data()).astype(np.float32) * float(raw_depth_scale)
        finally:
            pipeline.stop()
    else:
        config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 10)
        config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 10)

        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        ir_intrinsics = ir1_profile.get_intrinsics()
        ir_to_color_extr = ir1_profile.get_extrinsics_to(color_profile)
        baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])

        try:
            for _ in range(warmup_frames):
                pipeline.wait_for_frames()

            frames = pipeline.wait_for_frames()
            c_frame = frames.get_color_frame()
            ir1_frame, ir2_frame = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
            if not c_frame or not ir1_frame or not ir2_frame:
                raise RuntimeError("RealSense camera failed to return complete color + stereo IR frames.")

            color_image = np.asanyarray(c_frame.get_data()).copy()
            left_ir = np.asanyarray(ir1_frame.get_data()).copy()
            right_ir = np.asanyarray(ir2_frame.get_data()).copy()
            ir_depth = ffs_depth_from_stereo(ffs_model, left_ir, right_ir, ir_intrinsics, baseline_m)
            depth_m = align_depth_to_color(ir_depth, ir_intrinsics, intrinsics, ir_to_color_extr)
            depth_m = fill_depth_holes(depth_m, ksize=5)
        finally:
            pipeline.stop()

    return color_image, depth_m, intrinsics


def fill_depth_holes(depth_m: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Fill small zero holes (e.g. from IR-to-color forward splatting) via normalized blur."""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 1e-4)
    num = cv2.GaussianBlur(np.where(valid, depth, 0.0).astype(np.float32), (ksize, ksize), 0.0)
    den = cv2.GaussianBlur(valid.astype(np.float32), (ksize, ksize), 0.0)
    filled = depth.copy()
    holes = (~valid) & (den > 0.1)
    filled[holes] = num[holes] / den[holes]
    return filled


# endregion


# region Geometry & Curvature
def compute_normals_and_curvature(depth_m: np.ndarray, intrinsics, smooth_ksize: int = 5):
    """Compute depth gradient magnitude, unit surface normals, and metric mean curvature."""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 1e-4)
    if smooth_ksize >= 3:
        num = cv2.GaussianBlur(np.where(valid, depth, 0.0).astype(np.float32), (smooth_ksize, smooth_ksize), 0.0)
        den = cv2.GaussianBlur(valid.astype(np.float32), (smooth_ksize, smooth_ksize), 0.0)
        depth_smooth = np.where(den > 1e-4, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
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
    dnx_du = cv2.Sobel(nx, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dny_dv = cv2.Sobel(ny, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    du_m = safe_z / fx
    dv_m = safe_z / fy
    mean_curvature = 0.5 * ((dnx_du / du_m) + (dny_dv / dv_m))

    lap = cv2.Laplacian(depth_smooth, cv2.CV_32F, ksize=3)
    mean_curvature = np.where(np.isfinite(lap), mean_curvature, 0.0)

    return grad_mag, normals, mean_curvature


# endregion


# region Hose Segmentation
def segment_hoses_from_depth(
    depth_m: np.ndarray,
    intrinsics,
    hose_diameter_m: float = 0.015,
    z_min: float = 0.15,
    z_max: float = 1.50,
    depth_jump_thresh: float = 0.006,
    valley_curvature_factor: float = -0.35,
    min_ridge_curvature_factor: float = 0.22,
    min_centerline_px: int = 45,
    valid_mask: np.ndarray | None = None,
):
    """Segment a metric depth map into individual cylindrical hoses."""
    hose_radius_m = max(hose_diameter_m * 0.5, 1e-4)
    valid = np.isfinite(depth_m) & (depth_m > z_min) & (depth_m < z_max)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)

    grad_mag, normals, mean_curvature = compute_normals_and_curvature(depth_m, intrinsics)

    valley_thresh = valley_curvature_factor / hose_radius_m
    ridge_thresh = min_ridge_curvature_factor / hose_radius_m

    non_boundary = valid & (grad_mag <= depth_jump_thresh) & (mean_curvature >= valley_thresh)
    ridge_mask = non_boundary & (mean_curvature >= ridge_thresh)

    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ridge_u8 = cv2.morphologyEx(ridge_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel_clean)
    ridge_u8 = cv2.morphologyEx(ridge_u8, cv2.MORPH_CLOSE, kernel_clean)

    skeleton = cv2.ximgproc.thinning(ridge_u8, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)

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


# region 3D Pose & Parallel-Gripper Grasp Generation
def estimate_hose_pose_3d(
    depth_m: np.ndarray,
    instance: dict,
    intrinsics,
    hose_diameter_m: float = 0.0,
):
    """Back-project a segmented hose mask and centerline, and compute its center pose.

    Parallel-gripper aligned base frame at the hose centerline midpoint:
    - Y axis: tangent along the hose centerline (parallel to gripper blades)
    - Z axis: pointing into the hose away from the camera (approach direction)
    - X axis: Y x Z (closing direction across the hose diameter)
    """
    mask_depth = np.where(instance["mask"], depth_m, 0.0).astype(np.float32)
    hose_points, _, _, _ = depth_to_point_cloud(mask_depth, intrinsics, depth_scale=1.0)

    cl_depth = np.where(instance["centerline"], depth_m, 0.0).astype(np.float32)
    cl_points, cl_rows, cl_cols, _ = depth_to_point_cloud(cl_depth, intrinsics, depth_scale=1.0)

    if len(cl_points) < 3 or len(hose_points) < 3:
        return None

    hose_radius_m = max(float(hose_diameter_m) * 0.5, 0.0)
    cl_normals = instance["normals"][cl_rows, cl_cols]
    axis_points = (cl_points - hose_radius_m * cl_normals).astype(np.float32)

    # Principal tangent along the centerline
    cl_mean = cl_points.mean(axis=0)
    centered = cl_points - cl_mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    tangent = vt[0].astype(np.float64)
    if tangent[0] < 0:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent)

    proj = centered @ tangent
    mid_idx = int(np.argmin(np.abs(proj - np.median(proj))))
    origin = axis_points[mid_idx].astype(np.float64) if hose_radius_m > 0 else cl_points[mid_idx].astype(np.float64)

    # Base approach Z-axis: average inward normal (pointing +Z away from camera), orthogonal to tangent
    mean_normal = cl_normals.mean(axis=0).astype(np.float64)
    z_axis = -mean_normal
    if np.dot(z_axis, np.array([0.0, 0.0, 1.0])) < 0:
        z_axis = -z_axis
    z_axis = z_axis - np.dot(z_axis, tangent) * tangent
    z_norm = np.linalg.norm(z_axis)
    z_axis = z_axis / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    y_axis = tangent
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    pose[:3, 3] = origin

    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    xyzrxryrz = np.concatenate((origin, rvec.reshape(3))).tolist()

    return {
        "id": instance["id"],
        "hose_points": hose_points,
        "centerline_points": cl_points,
        "axis_points": axis_points,
        "pose_camera": pose,
        "xyzrxryrz": xyzrxryrz,
        "radius_px": instance["radius_px"],
        "median_depth_m": instance["median_depth_m"],
    }


def generate_hose_grasps(
    pose_info: dict,
    num_angles: int = 9,
    max_roll_deg: float = 75.0,
    num_yaw_angles: int = 5,
    max_yaw_deg: float = 20.0,
    include_symmetric: bool = True,
    z_offset_m: float = 0.0,
) -> np.ndarray:
    """Generate parallel-gripper grasp poses at the hose center.

    Sweeps roll angles around the hose centerline (Y), sweeps yaw angles around
    each grasp's local Z (approach) axis relative to the center grasp point, and
    (when ``include_symmetric=True``) pairs each pose with its 180-deg-around-Z
    symmetric twin so both gripper/camera orientations are collision-checked and
    available for robot IK.

    Each pose has:
    - Origin at ``hose_center + z_offset_m * z_rot`` (negative ``z_offset_m`` pulls back along
      the approach axis for a shallower bite; positive pushes deeper)
    - Z axis perpendicular to the centerline (approach direction, rotated by roll around Y)
    - X/Y axes rotated by yaw (and optionally +180 deg) around local Z

    Returns:
        grasps: (K, 4, 4) float64 homogeneous grasp matrices ordered by
            (|roll|, |yaw|) ascending so nominal 0-deg alignment comes first.
    """
    base_pose = np.asarray(pose_info["pose_camera"], dtype=np.float64)
    x0 = base_pose[:3, 0]
    y0 = base_pose[:3, 1]  # centerline tangent
    z0 = base_pose[:3, 2]  # base approach (into hose)
    origin = base_pose[:3, 3]
    z_off = float(z_offset_m)

    if num_angles <= 1 or max_roll_deg <= 0.0:
        roll_angles_deg = [0.0]
    else:
        roll_angles_deg = np.linspace(-max_roll_deg, max_roll_deg, num_angles).tolist()
        roll_angles_deg.sort(key=lambda a: (abs(a), a))

    if num_yaw_angles <= 1 or max_yaw_deg <= 0.0:
        yaw_angles_deg = [0.0]
    else:
        yaw_angles_deg = np.linspace(-max_yaw_deg, max_yaw_deg, num_yaw_angles).tolist()
        yaw_angles_deg.sort(key=lambda a: (abs(a), a))

    mult = 2 if include_symmetric else 1
    grasps = np.empty((len(roll_angles_deg) * len(yaw_angles_deg) * mult, 4, 4), dtype=np.float64)
    idx = 0
    for roll_deg in roll_angles_deg:
        roll_rad = np.deg2rad(roll_deg)
        cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))
        z_rot = cr * z0 + sr * x0
        x_rot = -sr * z0 + cr * x0
        grasp_origin = origin + z_off * z_rot

        for yaw_deg in yaw_angles_deg:
            yaw_rad = np.deg2rad(yaw_deg)
            cy, sy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
            x_final = cy * x_rot + sy * y0
            y_final = -sy * x_rot + cy * y0

            T = np.eye(4, dtype=np.float64)
            T[:3, 0] = x_final
            T[:3, 1] = y_final
            T[:3, 2] = z_rot
            T[:3, 3] = grasp_origin
            grasps[idx] = T
            idx += 1

            if include_symmetric:
                T_sym = np.eye(4, dtype=np.float64)
                T_sym[:3, 0] = -x_final
                T_sym[:3, 1] = -y_final
                T_sym[:3, 2] = z_rot
                T_sym[:3, 3] = grasp_origin
                grasps[idx] = T_sym
                idx += 1

    return grasps


def _point_to_triangle_distances(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from (N, 3) points to a single 3D triangle (3, 3)."""
    a, b, c = tri[0], tri[1], tri[2]
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = ap @ ab
    d2 = ap @ ac
    bp = points - b
    d3 = bp @ ab
    d4 = bp @ ac
    cp = points - c
    d5 = cp @ ab
    d6 = cp @ ac

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    closest = np.empty_like(points)
    assigned = np.zeros(len(points), dtype=bool)

    # Vertex A
    m = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m] = a
    assigned |= m

    # Vertex B
    m = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[m] = b
    assigned |= m

    # Edge AB
    m = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        v = d1[m] / np.maximum(d1[m] - d3[m], 1e-12)
        closest[m] = a + v[:, None] * ab
        assigned |= m

    # Vertex C
    m = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[m] = c
    assigned |= m

    # Edge AC
    m = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        w = d2[m] / np.maximum(d2[m] - d6[m], 1e-12)
        closest[m] = a + w[:, None] * ac
        assigned |= m

    # Edge BC
    m = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        denom = (d4[m] - d3[m]) + (d5[m] - d6[m])
        w = (d4[m] - d3[m]) / np.maximum(denom, 1e-12)
        closest[m] = b + w[:, None] * (c - b)
        assigned |= m

    # Inside face region
    m = ~assigned
    if np.any(m):
        denom = np.maximum(va[m] + vb[m] + vc[m], 1e-12)
        v = vb[m] / denom
        w = vc[m] / denom
        closest[m] = a + v[:, None] * ab + w[:, None] * ac

    return np.linalg.norm(points - closest, axis=1)


def min_distance_to_mesh(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the minimum 3D Euclidean distance from each point in (N, 3) to a triangle mesh."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = verts[np.asarray(faces, dtype=np.int64)]
    min_d = np.full(len(pts), np.inf, dtype=np.float64)
    for tri in tris:
        d = _point_to_triangle_distances(pts, tri)
        min_d = np.minimum(min_d, d)
    return min_d


def compute_robust_obb_extents(points: np.ndarray) -> np.ndarray:
    """Return sorted descending 3D PCA bounding-box extents (2nd-98th percentile) in meters."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        return np.zeros(3, dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    lo = np.percentile(proj, 2.0, axis=0)
    hi = np.percentile(proj, 98.0, axis=0)
    return np.sort(hi - lo)[::-1]


def filter_hose_candidates(
    hoses: list,
    bin_geometry: dict | None = None,
    bin_wall_margin_m: float = 0.02,
    min_hose_length_m: float = 0.04,
) -> list:
    """Discard hose candidates lying on the synthetic bin mesh (±margin) or with tiny 3D OBBs."""
    has_bin_mesh = (
        isinstance(bin_geometry, dict)
        and "vertices_camera" in bin_geometry
        and "faces" in bin_geometry
    )
    if has_bin_mesh:
        b_verts = bin_geometry["vertices_camera"]
        b_faces = bin_geometry["faces"]

    kept = []
    for hose in hoses:
        # 1. Discard small bounding-box blobs (even if the 1D skeleton loops/circles inside)
        extents = compute_robust_obb_extents(hose["centerline_points"])
        max_extent = float(extents[0])
        if max_extent < min_hose_length_m:
            print(
                f"Discarding hose {hose['id']}: small 3D OBB extent "
                f"{max_extent * 1000.0:.1f} mm < {min_hose_length_m * 1000.0:.1f} mm."
            )
            continue

        # 2. Discard objects within ±bin_wall_margin_m of the synthetic bin walls/floor
        if has_bin_mesh and bin_wall_margin_m > 0.0:
            cl_dists = min_distance_to_mesh(hose["centerline_points"], b_verts, b_faces)
            center_dist = float(min_distance_to_mesh(hose["pose_camera"][:3, 3][None, :], b_verts, b_faces)[0])
            median_dist = float(np.median(cl_dists))
            if center_dist <= bin_wall_margin_m or median_dist <= bin_wall_margin_m:
                print(
                    f"Discarding hose {hose['id']}: on synthetic bin region "
                    f"(center_dist={center_dist * 1000.0:.1f} mm, "
                    f"median_dist={median_dist * 1000.0:.1f} mm <= {bin_wall_margin_m * 1000.0:.1f} mm)."
                )
                continue

        kept.append(hose)

    return kept


def sort_hoses_by_center(hoses: list, bin_geometry: dict | None = None, camera_to_planner: np.ndarray | None = None) -> list:
    """Sort hose candidates with the most centered hose first.

    - When ``bin_geometry`` provides synthetic bin vertices (bin mode), ranks by
      2D horizontal distance to the bin center (perpendicular to bin Z-up), with
      height/camera-Z as a tie-breaker.
    - Otherwise (table mode), ranks by 2D radial distance to the camera optical axis.
    """
    if len(hoses) <= 1:
        return list(hoses)

    if isinstance(bin_geometry, dict) and "vertices_camera" in bin_geometry:
        vertices = np.asarray(bin_geometry["vertices_camera"], dtype=np.float64)
        if camera_to_planner is not None:
            R = np.asarray(camera_to_planner[:3, :3], dtype=np.float64)
            t = np.asarray(camera_to_planner[:3, 3], dtype=np.float64)
            bin_pts = (vertices[:8] @ R.T) + t
            center_xy = bin_pts[:, :2].mean(axis=0)

            def _key(item):
                pos_p = R @ np.asarray(item["pose_camera"][:3, 3], dtype=np.float64) + t
                return (float(np.linalg.norm(pos_p[:2] - center_xy)), float(item["pose_camera"][2, 3]))
        else:
            center_cam = vertices[:8].mean(axis=0)
            z_axis = np.asarray(bin_geometry.get("z_axis_camera", [0.0, 0.0, 1.0]), dtype=np.float64)
            z_norm = float(np.linalg.norm(z_axis))
            z_axis = z_axis / z_norm if z_norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

            def _key(item):
                delta = np.asarray(item["pose_camera"][:3, 3], dtype=np.float64) - center_cam
                delta_xy = delta - float(np.dot(delta, z_axis)) * z_axis
                return (float(np.linalg.norm(delta_xy)), float(item["pose_camera"][2, 3]))
    else:
        def _key(item):
            pos = np.asarray(item["pose_camera"][:3, 3], dtype=np.float64)
            return (float(np.hypot(pos[0], pos[1])), float(pos[2]))

    return sorted(hoses, key=_key)


# endregion


# region Viser Geometry Helpers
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


def build_parallel_gripper_segments(
    grasp_pose: np.ndarray,
    width: float = 0.05,
    finger_length: float = 0.055,
    stem_length: float = 0.035,
) -> np.ndarray:
    """Build (4, 2, 3) line segments for a parallel-jaw gripper whose fingertips meet at ``grasp_pose``."""
    hw = 0.5 * float(width)
    # Local points: fingertips at z=0, palm crossbar at z=-finger_length, wrist stem back to z=-(finger+stem)
    local_segs = np.array(
        [
            [[0.0, 0.0, -(finger_length + stem_length)], [0.0, 0.0, -finger_length]],
            [[-hw, 0.0, -finger_length], [hw, 0.0, -finger_length]],
            [[-hw, 0.0, -finger_length], [-hw, 0.0, 0.0]],
            [[hw, 0.0, -finger_length], [hw, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    R = grasp_pose[:3, :3]
    t = grasp_pose[:3, 3]
    world_segs = np.einsum("ij,knj->kni", R, local_segs) + t[None, None, :]
    return world_segs.astype(np.float32)


# endregion


def run_sequential_hose_collision_check(
    hoses: list,
    scene_depth: np.ndarray,
    intrinsics,
    camera_to_planner: np.ndarray,
    gripper,
    bin_collision_points: np.ndarray | None,
    collision_threshold: float = DEFAULT_COLLISION_THRESHOLD_M,
    num_collision_samples: int = DEFAULT_NUM_COLLISION_SAMPLES,
    max_scene_points: int = DEFAULT_MAX_SCENE_POINTS,
    max_approach_angle_deg: float = DEFAULT_MAX_APPROACH_ANGLE_DEG,
):
    """Run GraspGenX collision detection sequentially per hose center (most centered first)
    and stop at the first hose with a collision-free grasp.

    Surviving grasps are ranked with the most vertical top-down grasp first
    (smallest approach Z in the Z-up planner frame).
    """
    if not hoses:
        return None, None

    sampled_surface, _ = trimesh.sample.sample_surface(
        gripper.collision_mesh, num_collision_samples
    )
    gripper_surface_points = np.asarray(sampled_surface, dtype=np.float32)
    tool_tcp = getattr(gripper, "tool_tcp_transform", None)
    tcp_to_base = (
        np.eye(4, dtype=np.float64)
        if tool_tcp is None
        else np.linalg.inv(np.asarray(tool_tcp, dtype=np.float64))
    )

    scene_pts_cam, _, _, _ = depth_to_point_cloud(scene_depth, intrinsics, depth_scale=1.0)
    collision_scene = transform_point_cloud(scene_pts_cam, camera_to_planner)
    if len(collision_scene) > max_scene_points:
        collision_scene = collision_scene[
            np.random.choice(len(collision_scene), max_scene_points, replace=False)
        ]
    if bin_collision_points is not None and len(bin_collision_points) > 0:
        collision_scene = np.concatenate((collision_scene, bin_collision_points), axis=0)

    selected_rank = None
    for rank, hose in enumerate(hoses):
        grasps_tcp_cam = np.asarray(hose.get("grasps", []), dtype=np.float64)
        if len(grasps_tcp_cam) == 0:
            hose["valid_grasps"] = np.empty((0, 4, 4), dtype=np.float64)
            hose["rejected_grasps"] = np.empty((0, 4, 4), dtype=np.float64)
            continue

        # Convert TCP grasps in camera frame -> gripper-base grasps in Z-up planner frame
        grasps_base_cam = grasps_tcp_cam @ tcp_to_base
        grasps_base_planner = np.einsum("ij,kjl->kil", camera_to_planner, grasps_base_cam)

        # Rank most vertical top-down grasps first (in Z-up planner frame, approach Z closest to -1).
        # Use stable sort so among equal-tilt Z-yaw variants, nominal 0-deg alignment stays first.
        vert_order = np.argsort(grasps_base_planner[:, 2, 2], kind="stable")
        grasps_tcp_cam = grasps_tcp_cam[vert_order]
        grasps_base_cam = grasps_base_cam[vert_order]
        grasps_base_planner = grasps_base_planner[vert_order]

        from_above = filter_grasps_from_above(
            grasps_base_planner, max_approach_angle_deg=max_approach_angle_deg
        )

        # Include dense target-hose points in the collision scene (matching realsense_demo.py)
        hose_pc_planner = transform_point_cloud(hose["hose_points"], camera_to_planner)
        max_obj_coll = max(1, max_scene_points // 2)
        if len(hose_pc_planner) > max_obj_coll:
            hose_pc_planner = hose_pc_planner[
                np.random.choice(len(hose_pc_planner), max_obj_coll, replace=False)
            ]
        obj_collision_scene = np.concatenate((collision_scene, hose_pc_planner), axis=0)

        collision_free = np.zeros((len(grasps_base_planner),), dtype=bool)
        if np.any(from_above):
            collision_free[from_above] = filter_colliding_grasps(
                scene_pc=obj_collision_scene,
                grasp_poses=grasps_base_planner[from_above].astype(np.float32),
                collision_threshold=collision_threshold,
                gripper_surface_points=gripper_surface_points,
            )

        valid_mask = from_above & collision_free
        rejected_mask = from_above & ~collision_free
        hose["valid_grasps"] = grasps_tcp_cam[valid_mask]
        hose["valid_grasps_base"] = grasps_base_cam[valid_mask]
        hose["rejected_grasps"] = grasps_tcp_cam[rejected_mask]

        print(
            f"Hose rank {rank} (id={hose['id']}, z={hose['pose_camera'][2, 3]:.3f}m): "
            f"{int(valid_mask.sum())}/{int(from_above.sum())} collision-free grasps."
        )
        if np.any(valid_mask):
            selected_rank = rank
            best_approach_deg = float(
                np.rad2deg(np.arccos(np.clip(-grasps_base_planner[valid_mask][0, 2, 2], -1.0, 1.0)))
            )
            print(
                f"  -> Selected hose rank {rank} with most vertical collision-free grasp "
                f"(tilt={best_approach_deg:.1f} deg from vertical)."
            )
            break

    return selected_rank, tcp_to_base


def run(args):
    print(f"Scene mode: {args.scene_mode} | Depth source: {args.depth} | Gripper: {args.gripper_name}")
    gripper = resolve_gripper_info(args.gripper_name, assets_dir=str(args.assets_dir))
    ffs_model = None
    if args.depth == "nvidia":
        print("Loading Fast-FoundationStereo (first inference is slow)...")
        ffs_model = FastFoundationStereo(onnx_path=args.ffs_model)

    # 1. Capture one aligned color + metric depth frame
    print("Capturing RealSense frame...")
    t0 = time.perf_counter()
    color_image, depth_m, intrinsics = capture_realsense_frame(
        depth_source=args.depth,
        width=args.width,
        height=args.height,
        fps=args.fps,
        emitter=args.emitter,
        ffs_model=ffs_model,
        serial=args.serial,
    )
    print(f"Captured ({args.depth}) in {(time.perf_counter() - t0) * 1000.0:.0f} ms")

    # 2. Filter scene (bin or table mode)
    cropped_depth = np.where(
        (depth_m > args.z_min) & (depth_m < args.z_max), depth_m, 0.0
    ).astype(np.float32)

    keep_mask = None
    table_plane = None
    bin_geometry = None
    scene_depth = cropped_depth

    if args.scene_mode == "bin":
        _, scene_depth, bin_keep, geom = detect_bin_walls(
            color_image, cropped_depth, intrinsics, part_name=args.part
        )
        if not isinstance(geom, dict) or "vertices_camera" not in geom:
            target_desc = f" for part '{args.part}'" if args.part else ""
            print(f"WARNING: Bin AprilTag{target_desc} not detected; using unmasked depth.")
        else:
            bin_geometry = geom
            keep_mask = bin_keep & inset_bin_roi_mask(
                bin_keep.shape, intrinsics, geom, rim_inset_m=args.rim_inset
            )
            print(
                f"Bin '{geom.get('bin_name')}' (tag={geom.get('tag_id')}): "
                f"kept {int(np.count_nonzero(keep_mask))} interior pixels."
            )
    else:
        _, scene_depth, keep_mask, table_plane = apply_table_filter(
            color_image,
            cropped_depth,
            intrinsics,
            depth_scale=1.0,
            ransac_thres=args.ransac_thres,
        )
        print(f"Table filter: kept {int(np.count_nonzero(keep_mask))} foreground pixels.")

    # 3. Segment hoses, generate parallel-gripper grasps, and order closest to camera first
    instances, _ = segment_hoses_from_depth(
        depth_m,
        intrinsics,
        hose_diameter_m=args.hose_diameter,
        z_min=args.z_min,
        z_max=args.z_max,
        depth_jump_thresh=args.depth_jump_thresh,
        min_ridge_curvature_factor=args.min_ridge_curvature_factor,
        min_centerline_px=args.min_centerline_px,
        valid_mask=keep_mask,
    )
    hoses = []
    for inst in instances:
        pose_info = estimate_hose_pose_3d(
            depth_m,
            inst,
            intrinsics,
            hose_diameter_m=args.hose_diameter,
        )
        if pose_info is not None:
            pose_info["grasps"] = generate_hose_grasps(
                pose_info,
                num_angles=args.num_grasp_angles,
                max_roll_deg=args.max_grasp_roll_deg,
                num_yaw_angles=args.num_grasp_yaws,
                max_yaw_deg=args.max_grasp_yaw_deg,
                z_offset_m=args.grasp_z_offset,
            )
            hoses.append(pose_info)

    hoses = filter_hose_candidates(
        hoses,
        bin_geometry=bin_geometry,
        bin_wall_margin_m=args.bin_wall_margin,
        min_hose_length_m=args.min_hose_length,
    )
    scene_geometry = bin_geometry if args.scene_mode == "bin" else table_plane
    if scene_geometry is not None:
        camera_to_planner = camera_to_planner_transform(args.scene_mode, scene_geometry)
    else:
        camera_to_planner = np.diag([1.0, -1.0, -1.0, 1.0])

    hoses = sort_hoses_by_center(hoses, bin_geometry=bin_geometry, camera_to_planner=camera_to_planner)
    total_grasps = sum(len(h["grasps"]) for h in hoses)
    print(f"Segmented {len(hoses)} hose(s), generated {total_grasps} candidate grasp(s).")

    # 3b. Run GraspGenX collision detection sequentially per hose center (most centered first, stop at first valid)

    bin_collision_points = (
        sample_bin_collision_points(bin_geometry, camera_to_planner, args.num_bin_points)
        if args.scene_mode == "bin" and isinstance(bin_geometry, dict) and "faces" in bin_geometry
        else None
    )
    selected_rank, _ = run_sequential_hose_collision_check(
        hoses,
        scene_depth=scene_depth,
        intrinsics=intrinsics,
        camera_to_planner=camera_to_planner,
        gripper=gripper,
        bin_collision_points=bin_collision_points,
        collision_threshold=args.collision_threshold,
        num_collision_samples=args.num_collision_samples,
        max_scene_points=args.max_scene_points,
        max_approach_angle_deg=args.max_approach_angle_deg,
    )

    if selected_rank is not None and isinstance(bin_geometry, dict) and bin_geometry.get("tag_pose_camera") is not None:
        extrinsics_path = getattr(args, "extrinsics", None)
        if extrinsics_path is not None and Path(extrinsics_path).exists():
            with Path(extrinsics_path).open("r", encoding="utf-8") as handle:
                camera_to_tcp = np.asarray(yaml.safe_load(handle)["camera_to_tcp"]["T"], dtype=np.float64)
            valid_grasps_cam = hoses[selected_rank]["valid_grasps"]
            if len(valid_grasps_cam) > 1:
                y_dists = camera_y_dist_to_tag(valid_grasps_cam, camera_to_tcp, bin_geometry["tag_pose_camera"])
                approach_z = np.einsum("j,kj->k", camera_to_planner[2, :3], valid_grasps_cam[:, :3, 2])
                order = np.lexsort((y_dists, np.round(approach_z, 5)))
                hoses[selected_rank]["valid_grasps"] = valid_grasps_cam[order]
                if "valid_grasps_base" in hoses[selected_rank]:
                    hoses[selected_rank]["valid_grasps_base"] = hoses[selected_rank]["valid_grasps_base"][order]

    # 4. Visualize scene, hoses, centerlines, and grasps in viser
    server = viser.ViserServer(port=args.viser_port)
    server.scene.set_up_direction("-y")
    server.scene.add_frame("/camera", axes_length=0.05, axes_radius=0.002)

    point_size = 0.002
    scene_pts, rows, cols, _ = depth_to_point_cloud(scene_depth, intrinsics, depth_scale=1.0)
    scene_colors = color_image[rows, cols][:, ::-1]  # BGR -> RGB
    server.scene.add_point_cloud(
        "/scene",
        points=scene_pts,
        colors=scene_colors,
        point_size=point_size,
        point_shape="rounded",
    )

    if table_plane is not None:
        t_verts, t_faces = make_table_plane_mesh(table_plane[0], table_plane[1], size=1.0)
        server.scene.add_mesh_simple(
            "/table_plane",
            vertices=t_verts,
            faces=t_faces,
            color=(90, 200, 255),
            opacity=0.35,
            side="double",
        )

    if bin_geometry is not None and "faces" in bin_geometry:
        b_verts = np.asarray(bin_geometry["vertices_camera"], dtype=np.float32)
        b_faces = np.asarray(bin_geometry["faces"], dtype=np.int32)
        server.scene.add_mesh_simple(
            "/bin_mesh",
            vertices=b_verts,
            faces=b_faces,
            color=(40, 170, 255),
            opacity=0.25,
            side="double",
        )

    best_segs = None
    best_base_pose = None
    cand_segs = []
    rej_segs = []
    for rank, hose in enumerate(hoses):
        color = HOSE_PALETTE[rank % len(HOSE_PALETTE)]
        server.scene.add_point_cloud(
            f"/hoses/hose_{rank}",
            points=hose["hose_points"],
            colors=color,
            point_size=point_size * 1.3,
            point_shape="rounded",
        )
        server.scene.add_point_cloud(
            f"/centerlines/cl_{rank}",
            points=hose["centerline_points"],
            colors=(255, 255, 255),
            point_size=point_size * 2.0,
            point_shape="rounded",
        )
        pose = hose["pose_camera"]
        wxyz = viser.transforms.SO3.from_matrix(pose[:3, :3]).wxyz
        server.scene.add_frame(
            f"/poses/hose_{rank}",
            wxyz=wxyz,
            position=pose[:3, 3],
            axes_length=0.04,
            axes_radius=0.002,
        )

        for g_idx, g_pose in enumerate(hose.get("valid_grasps", [])):
            segs = build_parallel_gripper_segments(g_pose, width=args.gripper_width)
            if rank == selected_rank and g_idx == 0:
                best_segs = segs
                best_base_pose = hose["valid_grasps_base"][0]
            else:
                cand_segs.append(segs)

        for g_pose in hose.get("rejected_grasps", []):
            rej_segs.append(build_parallel_gripper_segments(g_pose, width=args.gripper_width))

    if rej_segs:
        server.scene.add_line_segments(
            "/grasps/rejected",
            points=np.concatenate(rej_segs, axis=0),
            colors=(230, 50, 50),
            line_width=1.2,
        )
    if cand_segs:
        server.scene.add_line_segments(
            "/grasps/valid_candidates",
            points=np.concatenate(cand_segs, axis=0),
            colors=(60, 220, 120),
            line_width=1.8,
        )
    if best_segs is not None:
        server.scene.add_line_segments(
            "/grasps/best",
            points=best_segs,
            colors=(0, 140, 255),
            line_width=4.0,
        )
    if best_base_pose is not None and getattr(gripper, "collision_mesh", None) is not None:
        mesh_verts = np.asarray(gripper.collision_mesh.vertices, dtype=np.float64)
        mesh_verts = (mesh_verts @ best_base_pose[:3, :3].T + best_base_pose[:3, 3]).astype(np.float32)
        mesh_faces = np.asarray(gripper.collision_mesh.faces, dtype=np.int32)
        server.scene.add_mesh_simple(
            "/grasps/best_gripper_mesh",
            vertices=mesh_verts,
            faces=mesh_faces,
            color=(0, 110, 255),
            opacity=0.65,
        )

    print(f"Viser running at http://localhost:{args.viser_port}. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segment cylindrical hoses from depth, generate parallel-gripper grasps, and display in viser."
    )
    parser.add_argument(
        "--serial",
        type=str,
        default="233522074894",
        help="Intel RealSense camera serial number.",
    )
    parser.add_argument(
        "--scene-mode",
        choices=("bin", "table"),
        default="bin",
        help="Scene filter mode (default: bin, matching realsense_demo.py).",
    )
    parser.add_argument(
        "--part",
        default=None,
        help="Optional part name in bins.yaml to select its AprilTagged bin.",
    )
    parser.add_argument(
        "--rim-inset",
        type=float,
        default=0.02,
        help="Inward inset (m) from the bin rim to exclude bin walls from hose segmentation.",
    )
    parser.add_argument(
        "--bin-wall-margin",
        type=float,
        default=0.01,
        help="Discard segmented objects within +/- this 3D distance (m) of the synthetic bin walls/floor.",
    )
    parser.add_argument(
        "--min-hose-length",
        type=float,
        default=0.04,
        help="Minimum 3D OBB longest extent (m) for a valid hose segment (rejects small looping blobs).",
    )
    parser.add_argument(
        "--depth",
        choices=("nvidia", "intel"),
        default="nvidia",
        help="Depth source: 'nvidia' (Fast-FoundationStereo) or 'intel' (RealSense native depth).",
    )
    parser.add_argument(
        "--ffs-model",
        type=Path,
        default=None,
        help="Optional Fast-FoundationStereo ONNX path.",
    )
    parser.add_argument("--width", type=int, default=1280, help="RealSense stream width.")
    parser.add_argument("--height", type=int, default=720, help="RealSense stream height.")
    parser.add_argument("--fps", type=int, default=15, help="RealSense stream framerate.")
    parser.add_argument(
        "--emitter",
        action=argparse.BooleanOptionalAction,
        default=False,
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
        default=0.22,
        help="Minimum mean curvature factor (multiplied by 1/R) for cylindrical ridges.",
    )
    parser.add_argument(
        "--min-centerline-px",
        type=int,
        default=45,
        help="Minimum thinned centerline length in pixels.",
    )
    parser.add_argument(
        "--num-grasp-angles",
        type=int,
        default=9,
        help="Number of candidate parallel-gripper grasp angles rotated around each hose centerline.",
    )
    parser.add_argument(
        "--max-grasp-roll-deg",
        type=float,
        default=75.0,
        help="Max rotation angle (deg) around the hose centerline on each side of the base approach.",
    )
    parser.add_argument(
        "--num-grasp-yaws",
        type=int,
        default=5,
        help="Number of yaw rotations around local Z per roll angle to tolerate centerline misalignment.",
    )
    parser.add_argument(
        "--max-grasp-yaw-deg",
        type=float,
        default=20.0,
        help="Max yaw rotation angle (deg) around each grasp's local Z axis relative to the hose center.",
    )
    parser.add_argument(
        "--grasp-z-offset",
        type=float,
        default=-0.015,
        help="Offset (m) along each grasp's local +Z approach axis (negative pulls back for a shallower bite).",
    )
    parser.add_argument(
        "--gripper-name",
        default="robotiq_hande_ext",
        help="Gripper asset name for GraspGenX collision checking.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=REPO_ROOT / "assets",
        help="Assets root directory.",
    )
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=Path(__file__).resolve().parent / "calibrated_extrinsics.yaml",
        help="YAML containing camera-to-TCP extrinsics for AprilTag Y-proximity symmetric tie-breaking.",
    )
    parser.add_argument(
        "--collision-threshold",
        type=float,
        default=DEFAULT_COLLISION_THRESHOLD_M,
        help="Min gripper-to-scene distance (m) for collision-free grasps.",
    )
    parser.add_argument(
        "--num-collision-samples",
        type=int,
        default=DEFAULT_NUM_COLLISION_SAMPLES,
        help="Number of surface samples on the gripper collision mesh.",
    )
    parser.add_argument(
        "--max-scene-points",
        type=int,
        default=DEFAULT_MAX_SCENE_POINTS,
        help="Max scene points used for collision checking.",
    )
    parser.add_argument(
        "--num-bin-points",
        type=int,
        default=DEFAULT_NUM_BIN_POINTS,
        help="Number of synthetic bin collision points sampled on bin faces.",
    )
    parser.add_argument(
        "--max-approach-angle-deg",
        type=float,
        default=DEFAULT_MAX_APPROACH_ANGLE_DEG,
        help="Max angle (deg) from vertical top-down approach.",
    )
    parser.add_argument(
        "--gripper-width",
        type=float,
        default=0.05,
        help="Parallel gripper jaw opening width (m) for viser visualization.",
    )
    parser.add_argument(
        "--ransac-thres",
        type=float,
        default=0.005,
        help="Height threshold (m) above the fitted table plane (table mode only).",
    )
    parser.add_argument("--viser-port", type=int, default=8085, help="Viser server port.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
