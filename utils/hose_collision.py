"""Stream an Intel RealSense camera by serial number and detect AprilTag 36h11 (ID 0, 20 mm)."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

UTILS_DIR = Path(__file__).resolve().parent
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from scene_filters import depth_to_point_cloud, detect_apriltag_poses

DEFAULT_TAG_ID = 0
DEFAULT_TAG_SIZE_M = 0.020  # 20 mm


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


def segment_held_object(
    depth_m: np.ndarray,
    intrinsics,
    tag: dict,
    depth_window_m: float = 0.20,
    max_y_tag_m: float = 0.0,
):
    """Mask the single object held by the gripper relative to the blade AprilTag.

    1. Keeps pixels whose camera depth is within ``+/- depth_window_m`` of the AprilTag depth.
    2. Selects only the connected component containing the AprilTag.
    3. Discards the robot gripper in ``+Y`` of the AprilTag frame (keeps ``y_tag <= max_y_tag_m``).

    Returns:
        held_mask: (H, W) bool mask of the held object.
        held_pts_cam: (M, 3) float32 3D points of the held object in camera frame.
        held_pts_tag: (M, 3) float32 3D points of the held object in AprilTag frame.
    """
    pts_cam, rows, cols, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    held_mask = np.zeros(depth_m.shape, dtype=bool)
    if len(pts_cam) == 0:
        return held_mask, np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    z_tag = float(tag["pose_camera"][2, 3])

    # 1. Compare camera depth against AprilTag depth
    near_tag_depth = np.abs(pts_cam[:, 2] - z_tag) <= float(depth_window_m)
    if not np.any(near_tag_depth):
        return held_mask, np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    depth_mask = np.zeros(depth_m.shape, dtype=np.uint8)
    depth_mask[rows[near_tag_depth], cols[near_tag_depth]] = 1

    # 2. Keep only the single connected component containing the AprilTag
    h, w = depth_m.shape
    tag_poly = np.zeros((h, w), dtype=np.uint8)
    corners = np.rint(np.asarray(tag["corners"], dtype=np.float32)).astype(np.int32).reshape(-1, 2)
    cv2.fillConvexPoly(tag_poly, corners, 1)

    # Seed the tag polygon into the connected-component mask so small depth holes on the tag don't disconnect it
    cc_input = (depth_mask | tag_poly).astype(np.uint8)
    _, labels = cv2.connectedComponents(cc_input, connectivity=8)
    tag_labels = labels[tag_poly > 0]
    tag_labels = tag_labels[tag_labels > 0]
    if len(tag_labels) == 0:
        return held_mask, np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    target_label = int(np.bincount(tag_labels).argmax())
    tag_component = (labels == target_label) & (depth_mask > 0)

    # 3. Transform surviving points into AprilTag frame and discard robot gripper (+Y up)
    sub_mask = near_tag_depth & tag_component[rows, cols]
    if not np.any(sub_mask):
        return held_mask, np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    sub_pts_cam = pts_cam[sub_mask]
    sub_rows = rows[sub_mask]
    sub_cols = cols[sub_mask]

    T_cam_to_tag = np.linalg.inv(np.asarray(tag["pose_camera"], dtype=np.float64))
    pts_tag = (
        sub_pts_cam.astype(np.float64) @ T_cam_to_tag[:3, :3].T + T_cam_to_tag[:3, 3]
    ).astype(np.float32)
    keep = pts_tag[:, 1] <= float(max_y_tag_m)

    held_mask[sub_rows[keep], sub_cols[keep]] = True
    return held_mask, sub_pts_cam[keep], pts_tag[keep]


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

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    temporal_filter = rs.temporal_filter()
    temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
    temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)
    hole_filling_filter = rs.hole_filling_filter()
    hole_filling_filter.set_option(rs.option.holes_fill, 2)
    align = rs.align(rs.stream.color)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = float(depth_sensor.get_depth_scale())
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if args.emitter else 0.0)

    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color_profile.get_intrinsics()
    K = np.array(
        [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.asarray(intrinsics.coeffs, dtype=np.float64).reshape(-1)

    print(
        f"Streaming RGB + Depth on camera serial={serial} ({intrinsics.width}x{intrinsics.height} @ {args.fps} FPS). "
        f"Searching for AprilTag 36h11 ID={args.tag_id} ({args.tag_size * 1000.0:.1f} mm). Press 'q' to quit."
    )

    try:
        while True:
            aligned_frames = align.process(pipeline.wait_for_frames())
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            depth_frame = hole_filling_filter.process(temporal_filter.process(depth_frame))
            color_image = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            tag = find_target_tag(color_image, K, dist, tag_id=args.tag_id, tag_size_m=args.tag_size)

            vis = color_image.copy()
            held_mask = np.zeros(depth_m.shape, dtype=bool)
            held_pts_cam = np.empty((0, 3), dtype=np.float32)
            held_pts_tag = np.empty((0, 3), dtype=np.float32)
            cuboids = []
            if tag is not None:
                held_mask, held_pts_cam, held_pts_tag = segment_held_object(
                    depth_m,
                    intrinsics,
                    tag,
                    depth_window_m=args.depth_window,
                    max_y_tag_m=args.max_y_tag,
                )
                cuboids = generate_hose_cuboids(
                    held_pts_cam,
                    held_pts_tag,
                    tag["pose_camera"],
                    cuboid_size_m=args.cuboid_size,
                )
                # Highlight the masked held object in green on the RGB preview
                if np.any(held_mask):
                    overlay = vis.copy()
                    overlay[held_mask] = (0, 255, 100)
                    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0.0)

                cuboid_colors = ((0, 165, 255), (255, 255, 0), (255, 0, 255))
                for cuboid, col in zip(cuboids, cuboid_colors):
                    draw_cuboid_3d(vis, cuboid["pose_camera"], cuboid["size"], K, dist, color=col)

                corners = np.rint(tag["corners"]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [corners], isClosed=True, color=(0, 255, 0), thickness=2)
                cv2.drawFrameAxes(vis, K, dist, tag["rvec"], tag["tvec"], args.tag_size * 0.75, 2)
                tvec = tag["pose_camera"][:3, 3]
                label = (
                    f"ID {tag['id']} | z={tvec[2]:.3f}m | held pts: {len(held_pts_tag)} | cuboids: {len(cuboids)}"
                )
                cv2.putText(vis, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(
                    vis,
                    f"AprilTag 36h11 ID {args.tag_id} not detected",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            if not args.no_display:
                masked_depth = np.where(held_mask, depth_m, 0.0) if tag is not None else depth_m
                depth_u8 = (np.clip(masked_depth / args.max_vis_depth, 0.0, 1.0) * 255.0).astype(np.uint8)
                depth_colormap = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
                depth_colormap[masked_depth <= 0] = 0
                combined = np.hstack((vis, depth_colormap))
                cv2.imshow(f"RealSense {serial} - Held Object Mask (AprilTag {args.tag_id})", combined)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif tag is not None:
                tvec = tag["pose_camera"][:3, 3]
                print(f"Detected ID {tag['id']}: z={tvec[2]:.3f}m, held_pts={len(held_pts_tag)}")
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        if not args.no_display:
            cv2.destroyAllWindows()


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
        default=0.05,
        help="Keep pixels within +/- this depth (m) of the AprilTag depth (default: 0.05).",
    )
    parser.add_argument(
        "--max-y-tag",
        type=float,
        default=0.02,
        help="Max Y coordinate (m) in the AprilTag frame; discards gripper above (+Y) (default: 0.02).",
    )
    parser.add_argument(
        "--cuboid-size",
        type=float,
        default=0.025,
        help="Side length (m) of the 3 collision cuboids placed on the hose mask (default: 0.025).",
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
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV window and print detections to stdout.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
