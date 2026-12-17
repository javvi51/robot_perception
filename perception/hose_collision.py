"""Stream an Intel RealSense camera by serial number and detect AprilTag 36h11 (ID 0, 20 mm)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial import cKDTree
import trimesh
import viser

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perception.scene_filters import (
    FastFoundationStereo,
    align_depth_to_color,
    depth_to_point_cloud,
    detect_apriltag_poses,
    ffs_depth_from_stereo,
)

DEFAULT_TAG_ID = 14
DEFAULT_TAG_SIZE_M = 0.020  # 20 mm
DEFAULT_ENTANGLEMENT_VOXEL_M = 0.005  # 5 mm voxels
DEFAULT_MAX_HELD_VOXELS = 800
DEFAULT_MIN_POINTS_PER_VOXEL = 4
DEFAULT_MIN_VOXEL_NEIGHBORS = 3
DEFAULT_VOXEL_NEIGHBOR_RADIUS_M = 0.06


def count_occupied_voxels(points_3d: np.ndarray, voxel_size_m: float = DEFAULT_ENTANGLEMENT_VOXEL_M) -> int:
    """Count unique occupied 3D voxels (distance-invariant physical surface proxy)."""
    pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or voxel_size_m <= 0.0:
        return 0
    coords = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    return int(len(np.unique(coords, axis=0)))


def list_connected_realsense_devices() -> list[tuple[str, str]]:
    """Return a list of (serial_number, device_name) for all connected RealSense cameras."""
    ctx = rs.context()
    devices = []
    for dev in ctx.query_devices():
        serial = dev.get_info(rs.camera_info.serial_number)
        name = dev.get_info(rs.camera_info.name)
        devices.append((serial, name))
    return devices


def resolve_camera_serial(requested_serial: str | None) -> str:
    """Validate requested serial or auto-select when a single RealSense camera is connected."""
    devices = list_connected_realsense_devices()
    if not devices:
        raise RuntimeError("No Intel RealSense cameras detected.")

    available_serials = {serial for serial, _ in devices}
    if requested_serial is not None:
        if requested_serial not in available_serials:
            listing = ", ".join(f"{s} ({n})" for s, n in devices)
            raise RuntimeError(
                f"RealSense serial '{requested_serial}' not found. Connected: {listing}"
            )
        return requested_serial

    if len(devices) == 1:
        serial, name = devices[0]
        print(f"Auto-selected sole RealSense camera: {name} (serial: {serial})")
        return serial

    listing = "\n  ".join(f"{s}  ({n})" for s, n in devices)
    raise RuntimeError(
        f"Multiple RealSense cameras connected; pass --serial <ID>:\n  {listing}"
    )


def find_target_tag(color_image: np.ndarray, K: np.ndarray, dist: np.ndarray, tag_id: int, tag_size_m: float):
    """Detect AprilTag 36h11 markers and return the requested tag_id dict (with 4x4 pose) or None."""
    tags = detect_apriltag_poses(color_image, K, dist, tag_size_m=tag_size_m)
    matches = [t for t in tags if int(t["id"]) == int(tag_id)]
    if not matches:
        return None

    tag = max(matches, key=lambda t: cv2.contourArea(np.asarray(t["corners"], dtype=np.float32)))
    R, _ = cv2.Rodrigues(tag["rvec"])
    tvec = np.asarray(tag["tvec"], dtype=np.float64).reshape(3)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = R
    pose[:3, 3] = tvec
    return {**tag, "pose_camera": pose}


def _fill_splat_holes(depth_m: np.ndarray, max_neighbor_spread_m: float = 0.03) -> np.ndarray:
    """Fill 1-2 px IR->color forward-splatting holes without smearing across depth discontinuities."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 1e-4)
    k = np.ones((3, 3), dtype=np.uint8)
    d_max = cv2.dilate(np.where(valid, d, 0.0), k)
    d_min = cv2.erode(np.where(valid, d, 1e6), k)
    has_neighbor = cv2.dilate(valid.astype(np.uint8), k) > 0
    safe_hole = (~valid) & has_neighbor & ((d_max - d_min) <= float(max_neighbor_spread_m))
    out = d.copy()
    out[safe_hole] = 0.5 * (d_max[safe_hole] + d_min[safe_hole])
    return out


def _filter_dense_voxels(
    pts: np.ndarray,
    voxel_size_m: float = 0.005,
    min_points_per_voxel: int = DEFAULT_MIN_POINTS_PER_VOXEL,
    min_voxel_neighbors: int = DEFAULT_MIN_VOXEL_NEIGHBORS,
    neighbor_radius_m: float = DEFAULT_VOXEL_NEIGHBOR_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Voxelize 3D points and mark dense, non-isolated voxels.

    1. Removes voxels containing fewer than ``min_points_per_voxel`` 3D points.
    2. Removes isolated voxels with fewer than ``min_voxel_neighbors`` dense voxels
       (including self) within ``neighbor_radius_m``.

    Returns:
        (vox_centers, inv, dense_vox_mask, dense_pt_mask)
    """
    n = len(pts)
    if n == 0:
        empty_centers = np.empty((0, 3), dtype=np.float64)
        empty_inv = np.empty((0,), dtype=np.int64)
        empty_bool = np.zeros((0,), dtype=bool)
        return empty_centers, empty_inv, empty_bool, empty_bool

    vox = float(voxel_size_m)
    vox_coords, inv, vox_counts = np.unique(
        np.floor(pts / vox).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    vox_centers = (vox_coords.astype(np.float64) + 0.5) * vox

    # 1. Per-voxel minimum point density
    dense = vox_counts >= max(1, int(min_points_per_voxel))
    if not np.any(dense):
        return vox_centers, inv, dense, np.zeros(n, dtype=bool)

    # 2. 3D radius outlier removal on dense voxels
    if int(min_voxel_neighbors) > 1 and float(neighbor_radius_m) > 0.0:
        dense_idx = np.flatnonzero(dense)
        dense_tree = cKDTree(vox_centers[dense_idx])
        nb_counts = dense_tree.query_ball_point(
            vox_centers[dense_idx], r=float(neighbor_radius_m), return_length=True
        )
        dense[dense_idx] = nb_counts >= int(min_voxel_neighbors)

    return vox_centers, inv, dense, dense[inv]


def _grow_3d_voxel_cluster(
    pts_tag: np.ndarray,
    seed_mask: np.ndarray,
    cluster_radius_m: float,
    voxel_size_m: float = 0.005,
    min_points_per_voxel: int = DEFAULT_MIN_POINTS_PER_VOXEL,
    min_voxel_neighbors: int = DEFAULT_MIN_VOXEL_NEIGHBORS,
    neighbor_radius_m: float = DEFAULT_VOXEL_NEIGHBOR_RADIUS_M,
) -> np.ndarray:
    """Run 3D Euclidean BFS over dense voxelized points starting from voxels overlapping ``seed_mask``."""
    n = len(pts_tag)
    if n == 0 or not np.any(seed_mask):
        return np.zeros(n, dtype=bool)

    vox_centers, inv, dense, _ = _filter_dense_voxels(
        pts_tag,
        voxel_size_m=voxel_size_m,
        min_points_per_voxel=min_points_per_voxel,
        min_voxel_neighbors=min_voxel_neighbors,
        neighbor_radius_m=neighbor_radius_m,
    )
    if not np.any(dense):
        return np.zeros(n, dtype=bool)

    seed_voxels = np.unique(inv[seed_mask])
    seed_voxels = seed_voxels[dense[seed_voxels]]
    if len(seed_voxels) == 0:
        return np.zeros(n, dtype=bool)

    # 3. 3D BFS restricted strictly to dense voxels
    dense_idx = np.flatnonzero(dense)
    full_to_dense = np.full(len(vox_centers), -1, dtype=np.int64)
    full_to_dense[dense_idx] = np.arange(len(dense_idx), dtype=np.int64)
    dense_centers = vox_centers[dense_idx]
    tree = cKDTree(dense_centers)

    visited_dense = np.zeros(len(dense_idx), dtype=bool)
    queue = deque()
    for s_full in seed_voxels.tolist():
        s_d = int(full_to_dense[s_full])
        if s_d >= 0 and not visited_dense[s_d]:
            visited_dense[s_d] = True
            queue.append(s_d)

    radius = float(cluster_radius_m)
    while queue:
        u = queue.popleft()
        for nb in tree.query_ball_point(dense_centers[u], r=radius):
            if not visited_dense[nb]:
                visited_dense[nb] = True
                queue.append(nb)

    visited_full = np.zeros(len(vox_centers), dtype=bool)
    visited_full[dense_idx[visited_dense]] = True
    return visited_full[inv]


def compute_gripper_exclusion_mask(
    depth_m: np.ndarray,
    intrinsics,
    tag: dict,
    max_y_tag_m: float = 0.02,
    gripper_width_x_m: float = 0.10,
    max_dist_from_tag_m: float = 0.30,
    robot_cluster_radius_m: float = 0.02,
    voxel_size_m: float = 0.005,
    min_points_per_voxel: int = DEFAULT_MIN_POINTS_PER_VOXEL,
    min_voxel_neighbors: int = DEFAULT_MIN_VOXEL_NEIGHBORS,
):
    """Segment out the robot gripper/arm above ``max_y_tag_m`` via 3D Euclidean region growing.

    Restricts candidate robot points to ``y_tag > max_y_tag_m`` (within ``max_dist_from_tag_m``),
    seeds from the gripper zone centered on the AprilTag (``|x_tag| <= gripper_width_x_m / 2``
    just above ``max_y_tag_m``), and grows in 3D through connected dense robot/wrist/arm voxels so
    angled arms are cleanly removed without touching separate hose ends curling upward nearby.
    """
    pts_cam, rows, cols, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    robot_mask = np.zeros(depth_m.shape, dtype=bool)
    empty = np.empty((0, 3), dtype=np.float32)
    if len(pts_cam) == 0:
        return robot_mask, empty, empty

    t_tag = np.asarray(tag["pose_camera"][:3, 3], dtype=np.float64)
    T_cam_to_tag = np.linalg.inv(np.asarray(tag["pose_camera"], dtype=np.float64))
    pts_tag_all = (
        pts_cam.astype(np.float64) @ T_cam_to_tag[:3, :3].T + T_cam_to_tag[:3, 3]
    ).astype(np.float32)

    # Use camera-vertical (-Y_cam) and camera-horizontal (+X_cam) relative to t_tag so noisy
    # solvePnP pitch/roll on small AprilTags never tilts the max_y_tag_m cut down into the hose.
    rel_cam = pts_cam.astype(np.float64) - t_tag.reshape(1, 3)
    dist_from_tag = np.linalg.norm(rel_cam, axis=1)
    right_from_tag = rel_cam[:, 0]
    up_from_tag = -rel_cam[:, 1]

    above_cut = (dist_from_tag <= float(max_dist_from_tag_m)) & (up_from_tag > float(max_y_tag_m))
    if not np.any(above_cut):
        return robot_mask, empty, empty

    above_rows = rows[above_cut]
    above_cols = cols[above_cut]
    above_pts_cam = pts_cam[above_cut]
    above_pts_tag = pts_tag_all[above_cut]
    above_right = right_from_tag[above_cut]
    above_up = up_from_tag[above_cut]

    # Seed from the gripper zone directly above max_y_tag_m centered on the AprilTag in X
    half_gripper_x = 0.5 * float(gripper_width_x_m)
    seed_mask = (np.abs(above_right) <= half_gripper_x) & (
        above_up <= float(max_y_tag_m) + 0.08
    )
    if not np.any(seed_mask):
        # Fallback: seed from any point inside the gripper X band above max_y_tag_m
        seed_mask = np.abs(above_right) <= half_gripper_x
    if not np.any(seed_mask):
        return robot_mask, empty, empty

    is_robot = _grow_3d_voxel_cluster(
        above_pts_cam,
        seed_mask,
        cluster_radius_m=robot_cluster_radius_m,
        voxel_size_m=voxel_size_m,
        min_points_per_voxel=min_points_per_voxel,
        min_voxel_neighbors=min_voxel_neighbors,
    )
    if not np.any(is_robot):
        return robot_mask, empty, empty

    # Absorb fringe/edge points above max_y_tag_m within 1 cm of the robot cluster so no
    # boundary halo leaks into the remaining hose points.
    robot_tree = cKDTree(above_pts_cam[is_robot])
    robot_margin_m = max(0.01, float(voxel_size_m) * 2.0)
    non_robot_idx = np.flatnonzero(~is_robot)
    if len(non_robot_idx) > 0:
        dists, _ = robot_tree.query(above_pts_cam[non_robot_idx], k=1, distance_upper_bound=robot_margin_m)
        is_robot[non_robot_idx[np.isfinite(dists)]] = True

    robot_mask[above_rows[is_robot], above_cols[is_robot]] = True
    return robot_mask, above_pts_cam[is_robot], above_pts_tag[is_robot]


def segment_held_object(
    depth_m: np.ndarray,
    intrinsics,
    tag: dict,
    depth_window_m: float = 0.30,
    max_dist_from_tag_m: float = 0.30,
    max_y_tag_m: float = 0.02,
    gripper_width_x_m: float = 0.10,
    min_y_tag_m: float = -0.50,
    max_roi_y_tag_m: float = 0.40,
    max_x_tag_m: float = 0.40,
    cluster_radius_m: float = 0.045,
    seed_radius_m: float = 0.05,
    voxel_size_m: float = 0.005,
    robot_cluster_radius_m: float = 0.02,
    min_points_per_voxel: int = DEFAULT_MIN_POINTS_PER_VOXEL,
    min_voxel_neighbors: int = DEFAULT_MIN_VOXEL_NEIGHBORS,
    depth_jump_thresh_m: float | None = None,
):
    """Mask the single object held by the gripper relative to the blade AprilTag using 3D region growing.

    1. Segments out the robot gripper/arm above ``max_y_tag_m`` using dense 3D Euclidean region growing
       seeded at the gripper zone above the AprilTag (``compute_gripper_exclusion_mask``).
    2. Applies the 3D ROI around the tag (trimming points further than ``max_dist_from_tag_m``)
       excluding the segmented robot mask so separate hose ends curling upward remain intact.
    3. Runs permissive dense 3D Euclidean region growing (radius ``cluster_radius_m``, default 4.5 cm)
       seeded near the blade AprilTag so self-occluded hose jumps stay connected while sparse
       flying-pixel noise and disconnected background artifacts are rejected.

    Returns:
        held_mask: (H, W) bool mask of the held object.
        held_pts_cam: (M, 3) float32 3D points of the held object in camera frame.
        held_pts_tag: (M, 3) float32 3D points of the held object in AprilTag frame.
    """
    pts_cam, rows, cols, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    held_mask = np.zeros(depth_m.shape, dtype=bool)
    empty = np.empty((0, 3), dtype=np.float32)
    if len(pts_cam) == 0:
        return held_mask, empty, empty

    z_tag = float(tag["pose_camera"][2, 3])
    T_cam_to_tag = np.linalg.inv(np.asarray(tag["pose_camera"], dtype=np.float64))
    pts_tag_all = (
        pts_cam.astype(np.float64) @ T_cam_to_tag[:3, :3].T + T_cam_to_tag[:3, 3]
    ).astype(np.float32)

    # 1. Segment out the robot gripper/arm above max_y_tag_m via dense 3D region growing
    robot_mask, _, _ = compute_gripper_exclusion_mask(
        depth_m,
        intrinsics,
        tag,
        max_y_tag_m=max_y_tag_m,
        gripper_width_x_m=gripper_width_x_m,
        max_dist_from_tag_m=max_dist_from_tag_m,
        robot_cluster_radius_m=robot_cluster_radius_m,
        voxel_size_m=voxel_size_m,
        min_points_per_voxel=min_points_per_voxel,
        min_voxel_neighbors=min_voxel_neighbors,
    )

    # 2. Trim points further than max_dist_from_tag_m from the AprilTag and exclude the robot cluster
    t_tag = np.asarray(tag["pose_camera"][:3, 3], dtype=np.float64)
    rel_cam = pts_cam.astype(np.float64) - t_tag.reshape(1, 3)
    dist_from_tag = np.linalg.norm(rel_cam, axis=1)
    right_from_tag = rel_cam[:, 0]
    up_from_tag = -rel_cam[:, 1]
    in_robot = robot_mask[rows, cols]
    in_3d_roi = (
        (dist_from_tag <= float(max_dist_from_tag_m))
        & (~in_robot)
        & (np.abs(pts_cam[:, 2] - z_tag) <= float(depth_window_m))
        & (up_from_tag <= float(max_roi_y_tag_m))
        & (up_from_tag >= float(min_y_tag_m))
        & (np.abs(right_from_tag) <= float(max_x_tag_m))
    )
    if not np.any(in_3d_roi):
        return held_mask, empty, empty

    roi_rows = rows[in_3d_roi]
    roi_cols = cols[in_3d_roi]
    roi_pts_cam = pts_cam[in_3d_roi]
    roi_pts_tag = pts_tag_all[in_3d_roi]

    # 3. Seed from points within seed_radius_m of the AprilTag origin OR overlapping the tag polygon
    h, w = depth_m.shape
    tag_poly = np.zeros((h, w), dtype=np.uint8)
    corners = np.rint(np.asarray(tag["corners"], dtype=np.float32)).astype(np.int32).reshape(-1, 2)
    cv2.fillConvexPoly(tag_poly, corners, 1)
    tag_poly = cv2.dilate(tag_poly, np.ones((5, 5), dtype=np.uint8), iterations=1)

    seed_mask = (np.linalg.norm(roi_pts_cam - t_tag.reshape(1, 3), axis=1) <= float(seed_radius_m)) | (
        tag_poly[roi_rows, roi_cols] > 0
    )
    keep = _grow_3d_voxel_cluster(
        roi_pts_cam,
        seed_mask,
        cluster_radius_m=cluster_radius_m,
        voxel_size_m=voxel_size_m,
        min_points_per_voxel=min_points_per_voxel,
        min_voxel_neighbors=min_voxel_neighbors,
    )
    if not np.any(keep):
        return held_mask, empty, empty

    held_mask[roi_rows[keep], roi_cols[keep]] = True
    return held_mask, roi_pts_cam[keep], roi_pts_tag[keep]


def _pick_on_mask_center_at_x(pts_cam: np.ndarray, pts_tag: np.ndarray, target_x: float, k_slice: int = 50):
    """Pick an in-mask 3D point near ``target_x`` in the AprilTag frame (never floating off curved masks)."""
    x_dist = np.abs(pts_tag[:, 0] - target_x)
    k = min(k_slice, len(pts_tag))
    slice_idx = np.argpartition(x_dist, k - 1)[:k]
    slice_tag = pts_tag[slice_idx]
    med_tag = np.median(slice_tag, axis=0)
    # Snap to the nearest actual mask point in the slice so the center stays strictly on the hose
    best_local = int(np.argmin(np.linalg.norm(slice_tag - med_tag, axis=1)))
    best_idx = int(slice_idx[best_local])
    return pts_cam[best_idx].astype(np.float64), pts_tag[best_idx].astype(np.float64)


def generate_hose_cuboids(
    held_pts_cam: np.ndarray,
    held_pts_tag: np.ndarray,
    tag_pose_camera: np.ndarray,
    cuboid_size_m: float = 0.025,
) -> list[dict]:
    """Generate 3 cuboids of size ``cuboid_size_m`` strictly on the hose mask:
    at the two furthest X extremes (min-X and max-X in the AprilTag frame) and at the middle X.
    """
    if len(held_pts_tag) < 3:
        return []

    x_vals = held_pts_tag[:, 0]
    x_min = float(np.percentile(x_vals, 2.0))
    x_max = float(np.percentile(x_vals, 98.0))
    x_mid = 0.5 * (x_min + x_max)

    R_tag_cam = np.asarray(tag_pose_camera[:3, :3], dtype=np.float64)
    size = [float(cuboid_size_m)] * 3

    cuboids = []
    for label, target_x in (("x_min", x_min), ("x_mid", x_mid), ("x_max", x_max)):
        center_cam, center_tag = _pick_on_mask_center_at_x(held_pts_cam, held_pts_tag, target_x)
        pose_cam = np.eye(4, dtype=np.float64)
        pose_cam[:3, :3] = R_tag_cam
        pose_cam[:3, 3] = center_cam
        cuboids.append(
            {
                "label": label,
                "center_camera": center_cam,
                "center_tag": center_tag,
                "pose_camera": pose_cam,
                "size": size,
            }
        )
    return cuboids


def draw_cuboid_3d(
    image: np.ndarray,
    pose_camera: np.ndarray,
    size: list[float],
    K: np.ndarray,
    dist: np.ndarray,
    color=(0, 165, 255),
    thickness: int = 2,
):
    """Project and draw a 3D wireframe cuboid onto an OpenCV image."""
    hx, hy, hz = (0.5 * float(s) for s in size)
    local_corners = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    corners_cam = local_corners @ pose_camera[:3, :3].T + pose_camera[:3, 3]
    if np.any(corners_cam[:, 2] <= 1e-4):
        return
    proj, _ = cv2.projectPoints(corners_cam, np.zeros(3), np.zeros(3), K, dist)
    pts = np.rint(proj.reshape(-1, 2)).astype(np.int32)

    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for a, b in edges:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, thickness)

    center_proj, _ = cv2.projectPoints(
        pose_camera[:3, 3].reshape(1, 3), np.zeros(3), np.zeros(3), K, dist
    )
    c_pt = tuple(np.rint(center_proj.reshape(2)).astype(np.int32))
    cv2.circle(image, c_pt, 4, color, -1)


def run(args):
    if args.list_cameras:
        devices = list_connected_realsense_devices()
        if not devices:
            print("No Intel RealSense cameras connected.")
        else:
            print("Connected Intel RealSense cameras:")
            for serial, name in devices:
                print(f"  {serial}  ({name})")
        return

    serial = resolve_camera_serial(args.serial)

    print("Loading Fast-FoundationStereo...")
    ffs_model = FastFoundationStereo(onnx_path=args.ffs_model)

    pipeline = rs.pipeline()
    profile = None
    last_exc = None
    # Try USB 3.x (15 fps IR) first, then USB 2.x (10 fps IR)
    for color_fps, ir_fps in ((15, 15), (15, 10), (6, 6)):
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, color_fps)
        config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, ir_fps)
        config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, ir_fps)
        try:
            profile = pipeline.start(config)
            print(
                f"RealSense {serial} started: color 1280x720@{color_fps}fps, "
                f"stereo IR 848x480@{ir_fps}fps."
            )
            break
        except RuntimeError as exc:
            last_exc = exc
    if profile is None:
        raise RuntimeError(f"Failed to start RealSense {serial}: {last_exc}")

    depth_sensor = profile.get_device().first_depth_sensor()
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if args.emitter else 0.0)

    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    intrinsics = color_profile.get_intrinsics()
    ir_intrinsics = ir1_profile.get_intrinsics()
    ir_to_color_extr = ir1_profile.get_extrinsics_to(color_profile)
    baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])
    K = np.array(
        [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.asarray(intrinsics.coeffs, dtype=np.float64).reshape(-1)

    print(
        f"Waiting for AprilTag 36h11 ID={args.tag_id} ({args.tag_size * 1000.0:.1f} mm) "
        f"on camera {serial}..."
    )

    color_image = None
    left_ir = None
    right_ir = None
    tag = None
    try:
        for _ in range(15):
            pipeline.wait_for_frames()

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            ir1_frame = frames.get_infrared_frame(1)
            ir2_frame = frames.get_infrared_frame(2)
            if not color_frame or not ir1_frame or not ir2_frame:
                continue

            color_candidate = np.asanyarray(color_frame.get_data()).copy()
            tag = find_target_tag(
                color_candidate, K, dist, tag_id=args.tag_id, tag_size_m=args.tag_size
            )
            if tag is not None:
                color_image = color_candidate
                left_ir = np.asanyarray(ir1_frame.get_data()).copy()
                right_ir = np.asanyarray(ir2_frame.get_data()).copy()
                break
    except KeyboardInterrupt:
        return
    finally:
        pipeline.stop()

    t_ffs = time.perf_counter()
    ir_depth = ffs_depth_from_stereo(ffs_model, left_ir, right_ir, ir_intrinsics, baseline_m)
    depth_m = align_depth_to_color(ir_depth, ir_intrinsics, intrinsics, ir_to_color_extr)
    depth_m = _fill_splat_holes(depth_m)
    ffs_ms = (time.perf_counter() - t_ffs) * 1000.0

    held_mask, held_pts_cam, held_pts_tag = segment_held_object(
        depth_m,
        intrinsics,
        tag,
        depth_window_m=args.depth_window,
        max_dist_from_tag_m=args.max_dist_from_tag,
        max_y_tag_m=args.max_y_tag,
        gripper_width_x_m=args.gripper_width_x,
        min_y_tag_m=args.min_y_tag,
        max_x_tag_m=args.max_x_tag,
        cluster_radius_m=args.cluster_radius,
        min_points_per_voxel=args.min_points_per_voxel,
        min_voxel_neighbors=args.min_voxel_neighbors,
    )
    num_held_voxels = count_occupied_voxels(held_pts_tag, voxel_size_m=args.entanglement_voxel_size)
    entangled = num_held_voxels > int(args.max_held_voxels)
    accepted = not entangled
    cuboids = (
        []
        if entangled
        else generate_hose_cuboids(
            held_pts_cam,
            held_pts_tag,
            tag["pose_camera"],
            cuboid_size_m=args.cuboid_size,
        )
    )

    tvec = tag["pose_camera"][:3, 3]
    status_txt = (
        f"REJECTED (entanglement: {num_held_voxels} > {args.max_held_voxels} voxels, {len(held_pts_tag)} pts)"
        if entangled
        else f"ACCEPTED ({num_held_voxels} <= {args.max_held_voxels} voxels, {len(held_pts_tag)} pts)"
    )
    print(
        f"Detected AprilTag ID {tag['id']} at z={tvec[2]:.3f}m | "
        f"FFS depth: {ffs_ms:.1f} ms | {status_txt} | cuboids: {len(cuboids)}"
    )
    for cuboid in cuboids:
        c_tag = cuboid["center_tag"]
        print(
            f"  {cuboid['label']}: size={cuboid['size']} "
            f"center_tag=[{c_tag[0]:+.4f}, {c_tag[1]:+.4f}, {c_tag[2]:+.4f}]"
        )

    if args.no_display:
        return

    # Visualize in Viser
    gripper_mask, gripper_pts_cam, _ = compute_gripper_exclusion_mask(
        depth_m,
        intrinsics,
        tag,
        max_y_tag_m=args.max_y_tag,
        gripper_width_x_m=args.gripper_width_x,
        max_dist_from_tag_m=args.max_dist_from_tag,
        min_points_per_voxel=args.min_points_per_voxel,
        min_voxel_neighbors=args.min_voxel_neighbors,
    )
    server = viser.ViserServer(port=args.viser_port)
    scene_pts, rows, cols, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    if len(scene_pts) > 0:
        valid_vis = scene_pts[:, 2] <= float(args.max_vis_depth)
        scene_pts_vis = scene_pts[valid_vis]
        rows_vis, cols_vis = rows[valid_vis], cols[valid_vis]
        scene_rgb = color_image[rows_vis, cols_vis, ::-1]
        server.scene.add_point_cloud(
            "/scene",
            points=scene_pts_vis,
            colors=scene_rgb,
            point_size=0.002,
            point_shape="rounded",
        )
    if len(gripper_pts_cam) > 0:
        server.scene.add_point_cloud(
            "/gripper_exclusion",
            points=gripper_pts_cam,
            colors=(220, 60, 60),
            point_size=0.003,
            point_shape="rounded",
        )

    if len(held_pts_cam) > 0:
        server.scene.add_point_cloud(
            "/held_object",
            points=held_pts_cam,
            colors=(255, 160, 0) if entangled else (0, 255, 100),
            point_size=0.003,
            point_shape="rounded",
        )

    tag_pose = tag["pose_camera"]
    server.scene.add_frame(
        "/apriltag",
        wxyz=viser.transforms.SO3.from_matrix(tag_pose[:3, :3]).wxyz,
        position=tag_pose[:3, 3],
        axes_length=0.04,
        axes_radius=0.002,
    )

    cuboid_rgb = ((255, 165, 0), (255, 255, 0), (255, 0, 255))
    for c_idx, (cuboid, col) in enumerate(zip(cuboids, cuboid_rgb)):
        box = trimesh.creation.box(extents=cuboid["size"])
        pose = cuboid["pose_camera"]
        verts = (np.asarray(box.vertices, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
        faces = np.asarray(box.faces, dtype=np.int32)
        server.scene.add_mesh_simple(
            f"/cuboids/{cuboid['label']}_{c_idx}",
            vertices=verts,
            faces=faces,
            color=col,
            opacity=0.65,
        )

    # 2D annotated overlay in Viser GUI panel (green = held hose, red = hardcoded gripper exclusion mask)
    preview = color_image.copy()
    overlay = preview.copy()
    if np.any(gripper_mask):
        overlay[gripper_mask] = (0, 0, 220)
    if np.any(held_mask):
        overlay[held_mask] = (0, 165, 255) if entangled else (0, 255, 100)
    if np.any(gripper_mask) or np.any(held_mask):
        preview = cv2.addWeighted(preview, 0.6, overlay, 0.4, 0.0)
    cuboid_bgr = ((0, 165, 255), (0, 255, 255), (255, 0, 255))
    for cuboid, col in zip(cuboids, cuboid_bgr):
        draw_cuboid_3d(preview, cuboid["pose_camera"], cuboid["size"], K, dist, color=col)
    corners = np.rint(tag["corners"]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(preview, [corners], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.drawFrameAxes(preview, K, dist, tag["rvec"], tag["tvec"], args.tag_size * 0.75, 2)
    h, w = preview.shape[:2]
    if w > 640:
        preview = cv2.resize(preview, (640, int(round(h * 640.0 / w))), interpolation=cv2.INTER_AREA)
    with server.gui.add_folder("Hose Collision", expand_by_default=True):
        server.gui.add_markdown(
            f"**Tag ID:** `{tag['id']}` (z={tvec[2]:.3f}m)\n\n"
            f"**Entanglement test:** `{'REJECTED' if entangled else 'ACCEPTED'}` "
            f"(`{num_held_voxels}` / `{args.max_held_voxels}` voxels @ {args.entanglement_voxel_size * 1000:.0f}mm, "
            f"`{len(held_pts_tag)}` pts)\n\n"
            f"**Cuboids:** `{len(cuboids)}`"
        )
        server.gui.add_image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            label="Held Object Overlay",
            format="jpeg",
            jpeg_quality=85,
        )

    print(f"Viser running at http://localhost:{args.viser_port}. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Access an Intel RealSense camera by serial ID and detect AprilTag 36h11."
    )
    parser.add_argument(
        "--serial",
        type=str,
        default="337322073853",
        help="Intel RealSense camera serial number (required when multiple cameras are connected).",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List connected RealSense camera serial numbers and exit.",
    )
    parser.add_argument("--tag-id", type=int, default=DEFAULT_TAG_ID, help="AprilTag 36h11 ID (default: 0).")
    parser.add_argument("--tag-size", type=float, default=DEFAULT_TAG_SIZE_M, help="AprilTag side length in meters (default: 0.020).")
    parser.add_argument(
        "--depth-window",
        type=float,
        default=0.30,
        help="Keep pixels within +/- this depth (m) of the AprilTag depth (default: 0.30).",
    )
    parser.add_argument(
        "--max-dist-from-tag",
        type=float,
        default=0.30,
        help="Trim every 3D point further than this distance (m) from the AprilTag center (default: 0.30).",
    )
    parser.add_argument(
        "--max-y-tag",
        type=float,
        default=0.02,
        help="Lower Y edge (m) of the gripper exclusion rectangle above the AprilTag (default: 0.02).",
    )
    parser.add_argument(
        "--gripper-width-x",
        type=float,
        default=0.10,
        help="X width (m) of the gripper exclusion rectangle centered on the AprilTag above --max-y-tag (default: 0.10).",
    )
    parser.add_argument(
        "--min-y-tag",
        type=float,
        default=-0.50,
        help="Min Y coordinate (m) in the AprilTag frame; discards table/floor below hose (default: -0.50).",
    )
    parser.add_argument(
        "--max-x-tag",
        type=float,
        default=0.40,
        help="Max |X| coordinate (m) in the AprilTag frame around the gripper (default: 0.40).",
    )
    parser.add_argument(
        "--cluster-radius",
        type=float,
        default=0.045,
        help="3D Euclidean region-growing radius (m) linking adjacent/self-occluded hose voxels (default: 0.045).",
    )
    parser.add_argument(
        "--cuboid-size",
        type=float,
        default=0.025,
        help="Side length (m) of the 3 collision cuboids placed on the hose mask (default: 0.025).",
    )
    parser.add_argument(
        "--max-held-voxels",
        type=int,
        default=DEFAULT_MAX_HELD_VOXELS,
        help="Reject pick as entangled if occupied 3D voxels exceed this count (default: 550).",
    )
    parser.add_argument(
        "--entanglement-voxel-size",
        type=float,
        default=DEFAULT_ENTANGLEMENT_VOXEL_M,
        help="3D voxel size (m) used for distance-invariant entanglement voxel counting (default: 0.005).",
    )
    parser.add_argument(
        "--min-points-per-voxel",
        type=int,
        default=DEFAULT_MIN_POINTS_PER_VOXEL,
        help="Min 3D points required inside a 5mm voxel to keep it as dense (drops flying-pixel noise, default: 4).",
    )
    parser.add_argument(
        "--min-voxel-neighbors",
        type=int,
        default=DEFAULT_MIN_VOXEL_NEIGHBORS,
        help="Min neighboring dense voxels within 1.2cm (including self) to keep a voxel before region growing (default: 3).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Color & depth stream width.")
    parser.add_argument("--height", type=int, default=720, help="Color & depth stream height.")
    parser.add_argument("--fps", type=int, default=15, help="Stream framerate.")
    parser.add_argument(
        "--emitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the RealSense IR projector.",
    )
    parser.add_argument(
        "--max-vis-depth",
        type=float,
        default=2.0,
        help="Max depth (m) for depth colormap display.",
    )
    parser.add_argument(
        "--ffs-model",
        type=Path,
        default=None,
        help="Optional Fast-FoundationStereo ONNX path.",
    )
    parser.add_argument("--viser-port", type=int, default=8085, help="Viser server port (default: 8085).")
    parser.add_argument("--no-display", action="store_true", help="Disable Viser visualization and print detections to stdout.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
