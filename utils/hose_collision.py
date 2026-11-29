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

UTILS_DIR = Path(__file__).resolve().parent
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from scene_filters import (
    FastFoundationStereo,
    align_depth_to_color,
    depth_to_point_cloud,
    detect_apriltag_poses,
    ffs_depth_from_stereo,
)

DEFAULT_TAG_ID = 14
DEFAULT_TAG_SIZE_M = 0.020  # 20 mm
DEFAULT_MAX_HELD_POINTS = 4000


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
    depth_jump_thresh_m: float | None = None,
):
    """Mask the single object held by the gripper relative to the blade AprilTag using 3D region growing.

    1. Transforms valid depth points into the AprilTag frame and applies a 3D crop:
       - trims every point further than ``max_dist_from_tag_m`` (default 0.30 m) from the AprilTag,
       - excludes ONLY the gripper rectangle directly above the AprilTag
         (``y_tag > max_y_tag_m`` and ``|x_tag| <= gripper_width_x_m / 2``) so hose ends
         curling upward to the left/right of the gripper are preserved,
       - keeps points within ``[min_y_tag_m, max_roi_y_tag_m]`` vertically,
         ``+/- max_x_tag_m`` horizontally, and ``+/- depth_window_m`` in depth.
    2. Quantizes surviving 3D points onto a ``voxel_size_m`` grid and runs permissive 3D
       Euclidean region growing (radius ``cluster_radius_m``, default 4.5 cm) seeded from points
       near the blade AprilTag so self-occluded hose jumps stay connected.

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

    # 1. Trim points further than max_dist_from_tag_m from the AprilTag and exclude the gripper rectangle
    dist_from_tag = np.linalg.norm(pts_tag_all, axis=1)
    half_gripper_x = 0.5 * float(gripper_width_x_m)
    in_gripper_rect = (pts_tag_all[:, 1] > float(max_y_tag_m)) & (
        np.abs(pts_tag_all[:, 0]) <= half_gripper_x
    )
    in_3d_roi = (
        (dist_from_tag <= float(max_dist_from_tag_m))
        & (~in_gripper_rect)
        & (np.abs(pts_cam[:, 2] - z_tag) <= float(depth_window_m))
        & (pts_tag_all[:, 1] <= float(max_roi_y_tag_m))
        & (pts_tag_all[:, 1] >= float(min_y_tag_m))
        & (np.abs(pts_tag_all[:, 0]) <= float(max_x_tag_m))
    )
    if not np.any(in_3d_roi):
        return held_mask, empty, empty

    roi_rows = rows[in_3d_roi]
    roi_cols = cols[in_3d_roi]
    roi_pts_cam = pts_cam[in_3d_roi]
    roi_pts_tag = pts_tag_all[in_3d_roi]

    # 2. Voxelize surviving 3D points for fast 3D Euclidean region growing
    vox = float(voxel_size_m)
    vox_coords, inv = np.unique(
        np.floor(roi_pts_tag / vox).astype(np.int64), axis=0, return_inverse=True
    )
    vox_centers = (vox_coords.astype(np.float64) + 0.5) * vox

    # Seed from voxels within seed_radius_m of the AprilTag origin OR overlapping the tag polygon
    h, w = depth_m.shape
    tag_poly = np.zeros((h, w), dtype=np.uint8)
    corners = np.rint(np.asarray(tag["corners"], dtype=np.float32)).astype(np.int32).reshape(-1, 2)
    cv2.fillConvexPoly(tag_poly, corners, 1)
    tag_poly = cv2.dilate(tag_poly, np.ones((5, 5), dtype=np.uint8), iterations=1)

    seed_voxels = set(np.flatnonzero(np.linalg.norm(vox_centers, axis=1) <= float(seed_radius_m)).tolist())
    on_tag_pix = tag_poly[roi_rows, roi_cols] > 0
    if np.any(on_tag_pix):
        seed_voxels.update(np.unique(inv[on_tag_pix]).tolist())
    if not seed_voxels:
        return held_mask, empty, empty

    # 3. 3D BFS over cKDTree within cluster_radius_m
    tree = cKDTree(vox_centers)
    visited = np.zeros(len(vox_centers), dtype=bool)
    queue = deque()
    for s_idx in seed_voxels:
        visited[s_idx] = True
        queue.append(s_idx)

    radius = float(cluster_radius_m)
    while queue:
        u = queue.popleft()
        for nb in tree.query_ball_point(vox_centers[u], r=radius):
            if not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    keep = visited[inv]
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
    )
    entangled = len(held_pts_tag) > int(args.max_held_points)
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
        f"REJECTED (entanglement: {len(held_pts_tag)} > {args.max_held_points} pts)"
        if entangled
        else f"ACCEPTED ({len(held_pts_tag)} <= {args.max_held_points} pts)"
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
    server = viser.ViserServer(port=args.viser_port)
    scene_pts, rows, cols, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    if len(scene_pts) > 0:
        valid_vis = scene_pts[:, 2] <= float(args.max_vis_depth)
        scene_pts = scene_pts[valid_vis]
        scene_rgb = color_image[rows[valid_vis], cols[valid_vis], ::-1]
        server.scene.add_point_cloud(
            "/scene",
            points=scene_pts,
            colors=scene_rgb,
            point_size=0.002,
            point_shape="rounded",
        )

    if len(held_pts_cam) > 0:
        server.scene.add_point_cloud(
            "/held_object",
            points=held_pts_cam,
            colors=(255, 60, 60) if entangled else (0, 255, 100),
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

    # 2D annotated overlay in Viser GUI panel
    preview = color_image.copy()
    if np.any(held_mask):
        overlay = preview.copy()
        overlay[held_mask] = (0, 60, 255) if entangled else (0, 255, 100)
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
            f"(`{len(held_pts_tag)}` / `{args.max_held_points}` pts)\n\n"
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
        "--max-held-points",
        type=int,
        default=DEFAULT_MAX_HELD_POINTS,
        help="Reject pick as entangled if segmented held-hose point cloud exceeds this count (default: 15000).",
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
