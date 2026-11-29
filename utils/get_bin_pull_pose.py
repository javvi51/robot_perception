import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scene_filters import detect_bin_latch_pose, remove_bottom_region

BOTTOM_CROP_FRACTION = 0.20
DEFAULT_EXTRINSICS = SCRIPT_DIR / "calibrated_extrinsics.yaml"
DEFAULT_POSE_OUTPUT = SCRIPT_DIR / "bin_pull_pose.yaml"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def matrix_to_xyzrxryrz(pose_matrix):
    """Convert a 4x4 homogeneous pose matrix into [x, y, z, rx, ry, rz] (Rodrigues rotation vector)."""
    rotation_vector, _ = cv2.Rodrigues(np.asarray(pose_matrix[:3, :3], dtype=np.float64))
    translation = np.asarray(pose_matrix[:3, 3], dtype=np.float64)
    return np.concatenate((translation, rotation_vector.reshape(3))).tolist()


def load_camera_to_tcp(extrinsics_path):
    """Load and validate the calibrated camera-to-TCP homogeneous transform."""
    with Path(extrinsics_path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
        return np.asarray(data["camera_to_tcp"]["T"], dtype=np.float64)


def compute_bin_center_pose_camera(scene_geometry):
    """Return the 4x4 bin center pose in the camera frame."""
    if isinstance(scene_geometry, dict) and scene_geometry.get("bin_center_pose_camera") is not None:
        return np.asarray(scene_geometry["bin_center_pose_camera"], dtype=np.float64)

    vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
    bottom_center_cam = vertices[4:8].mean(axis=0)

    x_axis = ((vertices[5] - vertices[4]) + (vertices[6] - vertices[7])) * 0.5
    x_axis /= np.linalg.norm(x_axis)

    z_axis = np.asarray(scene_geometry["z_axis_camera"], dtype=np.float64)
    if np.dot(z_axis, vertices[:4].mean(axis=0) - bottom_center_cam) < 0:
        z_axis = -z_axis
    z_axis /= np.linalg.norm(z_axis)

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    bin_pose_camera = np.eye(4, dtype=np.float64)
    bin_pose_camera[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    bin_pose_camera[:3, 3] = bottom_center_cam
    return bin_pose_camera


def format_latch_pose_record(latch_info, camera_to_tcp):
    """Build a dictionary with camera and TCP latching and bin center poses for YAML export or logging."""
    latch_cam = np.asarray(latch_info["latch_pose_camera"], dtype=np.float64)
    tag_cam = np.asarray(latch_info["tag_pose_camera"], dtype=np.float64)
    bin_center_cam = compute_bin_center_pose_camera(latch_info)
    latch_tcp = camera_to_tcp @ latch_cam
    tag_tcp = camera_to_tcp @ tag_cam
    bin_center_tcp = camera_to_tcp @ bin_center_cam

    return {
        "part": latch_info.get("part", ""),
        "bin_name": latch_info.get("bin_name", ""),
        "tag_id": int(latch_info["tag_id"]),
        "side_tag_id": int(latch_info["side_tag_id"]),
        "latch_point_camera_m": latch_cam[:3, 3].tolist(),
        "latch_pose_camera_xyzrxryrz": matrix_to_xyzrxryrz(latch_cam),
        "bin_center_camera_m": bin_center_cam[:3, 3].tolist(),
        "bin_center_pose_camera_xyzrxryrz": matrix_to_xyzrxryrz(bin_center_cam),
        "tag_pose_camera_xyzrxryrz": matrix_to_xyzrxryrz(tag_cam),
        "latch_pose_tcp_xyzrxryrz": matrix_to_xyzrxryrz(latch_tcp),
        "bin_center_pose_tcp_xyzrxryrz": matrix_to_xyzrxryrz(bin_center_tcp),
        "tag_pose_tcp_xyzrxryrz": matrix_to_xyzrxryrz(tag_tcp),
    }


def save_latch_pose(output_path, latch_info, camera_to_tcp):
    """Write the detected bin-pulling latch pose to YAML."""
    record = format_latch_pose_record(latch_info, camera_to_tcp)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(record, handle, sort_keys=False)
    return record


# ----------------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------------

def draw_camera_frame_axes(image, frame_pose, K, dist_coeffs=None, axis_len=0.05):
    """Project and draw 3D coordinate axes (X=red, Y=green, Z=blue) on the image."""
    pose = np.asarray(frame_pose, dtype=np.float64)
    origin = pose[:3, 3]
    R = pose[:3, :3]
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1) if dist_coeffs is not None else None

    axis_pts = np.vstack([origin, origin + R.T * axis_len])
    pixels, _ = cv2.projectPoints(axis_pts, np.zeros(3), np.zeros(3), K, dist)
    pixels = np.rint(pixels.reshape(-1, 2)).astype(np.int32)

    origin_px = tuple(pixels[0])
    for pt, color, label in zip(pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("X", "Y", "Z")):
        cv2.arrowedLine(image, origin_px, tuple(pt), color, 2, tipLength=0.2)
        cv2.putText(image, label, (pt[0] + 3, pt[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return origin_px


def draw_synthetic_bin_wireframe(image, vertices_camera, K, dist_coeffs=None, color=(255, 200, 0)):
    """Project and draw the wireframe edges of the synthetic 3D bin mesh."""
    v_cam = np.asarray(vertices_camera, dtype=np.float64)
    if v_cam.ndim != 2 or len(v_cam) < 8 or not np.all(v_cam[:, 2] > 1e-6):
        return

    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1) if dist_coeffs is not None else None
    proj, _ = cv2.projectPoints(v_cam, np.zeros(3), np.zeros(3), K, dist)
    pts = np.rint(proj.reshape(-1, 2)).astype(np.int32)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Top rim
        (4, 5), (5, 6), (6, 7), (7, 4),  # Bottom floor
        (0, 4), (1, 5), (2, 6), (3, 7),  # Vertical pillars
    ]
    if len(pts) >= 10:
        edges.extend([(8, 9), (8, 5), (9, 6)])  # Cutout rim

    for i, j in edges:
        cv2.line(image, tuple(pts[i]), tuple(pts[j]), color, 2, cv2.LINE_AA)


def visualize_bin_pull(color_image, depth_image, intrinsics, latch_info=None, requested_part=None):
    """Render side-by-side RGB (with AprilTag, latching pose, synthetic bin mask) and masked depth."""
    rgb = color_image.copy()
    masked_depth = depth_image.copy()

    K = np.array(
        [[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]],
        dtype=np.float64,
    )
    dist = getattr(intrinsics, "coeffs", None)

    if latch_info is not None:
        bin_mask = np.asarray(latch_info["bin_mask"], dtype=bool)
        overlay = np.zeros_like(rgb)
        overlay[bin_mask] = (0, 220, 120)
        rgb = cv2.addWeighted(rgb, 0.70, overlay, 0.30, 0)
        masked_depth[~bin_mask] = 0

        draw_synthetic_bin_wireframe(rgb, latch_info["vertices_camera"], K, dist)

        tag_pose_cam = latch_info["tag_pose_camera"]
        latch_pose_cam = latch_info["latch_pose_camera"]
        bin_center_pose_cam = compute_bin_center_pose_camera(latch_info)

        tag_px = draw_camera_frame_axes(rgb, tag_pose_cam, K, dist, axis_len=0.04)
        latch_px = draw_camera_frame_axes(rgb, latch_pose_cam, K, dist, axis_len=0.06)
        center_px = draw_camera_frame_axes(rgb, bin_center_pose_cam, K, dist, axis_len=0.05)

        cv2.line(rgb, tag_px, latch_px, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(rgb, latch_px, 6, (0, 165, 255), -1)
        cv2.circle(rgb, latch_px, 8, (255, 255, 255), 2)
        cv2.circle(rgb, center_px, 5, (255, 0, 255), -1)

        tag_label = f"Side Tag {latch_info['side_tag_id']} ({latch_info['bin_name']}, part={latch_info['part']})"
        cv2.putText(rgb, tag_label, (tag_px[0] + 10, tag_px[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        latch_xyz = latch_pose_cam[:3, 3]
        latch_xyzrxryrz = matrix_to_xyzrxryrz(latch_pose_cam)
        bin_center_xyz = bin_center_pose_cam[:3, 3]
        latch_label = f"Latch cam [m]: [{latch_xyz[0]:+.3f}, {latch_xyz[1]:+.3f}, {latch_xyz[2]:+.3f}]"
        cv2.putText(rgb, latch_label, (latch_px[0] + 10, latch_px[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        center_label = f"Bin center cam [m]: [{bin_center_xyz[0]:+.3f}, {bin_center_xyz[1]:+.3f}, {bin_center_xyz[2]:+.3f}]"
        cv2.putText(rgb, center_label, (center_px[0] + 10, center_px[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 255), 2)

        hud_lines = [
            f"Detected: {latch_info['bin_name']} | part: '{latch_info['part']}' | side_tag_id: {latch_info['side_tag_id']} (bin tag_id: {latch_info['tag_id']})",
            f"Latch Point (Camera) [m]:   X={latch_xyz[0]:+.4f}  Y={latch_xyz[1]:+.4f}  Z={latch_xyz[2]:+.4f}",
            f"Latch RotVec (Camera) [rad]: rX={latch_xyzrxryrz[3]:+.3f} rY={latch_xyzrxryrz[4]:+.3f} rZ={latch_xyzrxryrz[5]:+.3f}",
            f"Bin Center (Camera) [m]:    X={bin_center_xyz[0]:+.4f}  Y={bin_center_xyz[1]:+.4f}  Z={bin_center_xyz[2]:+.4f}",
        ]
        for idx, line in enumerate(hud_lines):
            cv2.putText(rgb, line, (12, 60 + idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        masked_depth[:] = 0
        part_str = f"part='{requested_part}'" if requested_part else "any configured part"
        cv2.putText(
            rgb,
            f"Searching for side AprilTag ({part_str})...",
            (12, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 100, 255),
            2,
        )

    depth_cm = cv2.applyColorMap(cv2.convertScaleAbs(masked_depth, alpha=0.03), cv2.COLORMAP_JET)
    depth_cm[masked_depth == 0] = 0

    cv2.putText(rgb, "RGB - AprilTag, Latching Point & Synthetic Bin Mask", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(depth_cm, "Depth Masked by Synthetic Bin", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    combined = np.hstack((rgb, depth_cm))
    cv2.imshow("RealSense - Bin Pulling (Latch Point | Synthetic Bin Mask)", cv2.resize(combined, None, fx=0.5, fy=0.5))
    return cv2.waitKey(1) & 0xFF


# ----------------------------------------------------------------------------
# Main live stream loop
# ----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Live RealSense demo for testing bin-pulling AprilTag, latching point, and synthetic bin mask.")
    parser.add_argument(
        "part_pos",
        nargs="?",
        default=None,
        help="Part name associated with the bin to pull (e.g. part_a, part_b).",
    )
    parser.add_argument(
        "--part",
        "-p",
        dest="part_opt",
        default=None,
        help="Part name associated with the bin to pull (e.g. part_a, part_b).",
    )
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=DEFAULT_EXTRINSICS,
        help="YAML containing the camera-to-TCP transform.",
    )
    parser.add_argument(
        "--pose-output",
        type=Path,
        default=DEFAULT_POSE_OUTPUT,
        help="YAML path for recorded bin-pulling latch pose.",
    )
    parser.add_argument(
        "--serial",
        type=str,
        default="233522074894",
        help="Intel RealSense camera serial number.",
    )
    parser.add_argument(
        "--record-pose",
        action="store_true",
        help="Record the detected bin-pulling latch pose from one frame and exit.",
    )
    args = parser.parse_args()
    args.part = args.part_opt if args.part_opt is not None else args.part_pos
    return args


def main(part, record_pose=False, extrinsics_path=DEFAULT_EXTRINSICS, pose_output=DEFAULT_POSE_OUTPUT, serial="233522074894"):
    pose_output = Path(pose_output).expanduser().resolve()
    camera_to_tcp = load_camera_to_tcp(Path(extrinsics_path).expanduser().resolve())

    # 1. RealSense Filters
    temporal_filter = rs.temporal_filter()
    temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
    temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)
    hole_filling_filter = rs.hole_filling_filter()
    hole_filling_filter.set_option(rs.option.holes_fill, 2)

    # 2. Pipeline Configuration
    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 10)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)

    pipeline.start(config)
    align = rs.align(rs.stream.color)

    # 3. Warmup Loop
    for _ in range(30):
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        if depth_frame:
            depth_frame = temporal_filter.process(depth_frame)
            hole_filling_filter.process(depth_frame)

    print(f"Streaming camera for bin pulling (requested part: {part or 'any'}). Press 'q' or ESC to quit.")
    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            filtered_depth = hole_filling_filter.process(temporal_filter.process(depth_frame))
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(filtered_depth.get_data())
            intr = color_frame.get_profile().as_video_stream_profile().get_intrinsics()

            cropped_color, cropped_depth = remove_bottom_region(color_image, depth_image, BOTTOM_CROP_FRACTION)

            try:
                latch_info = detect_bin_latch_pose(cropped_color, intr, part_name=part)
            except RuntimeError:
                latch_info = None

            if record_pose and latch_info is not None:
                record = save_latch_pose(pose_output, latch_info, camera_to_tcp)
                print(f"Saved bin-pulling latch pose to {pose_output}:")
                print(yaml.safe_dump(record, sort_keys=False))
                break

            key = visualize_bin_pull(color_image, cropped_depth, intr, latch_info=latch_info, requested_part=part)
            if key in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    cli_args = parse_args()
    main(
        cli_args.part,
        record_pose=cli_args.record_pose,
        extrinsics_path=cli_args.extrinsics,
        pose_output=cli_args.pose_output,
        serial=cli_args.serial,
    )
