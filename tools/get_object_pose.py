import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import yaml
from ultralytics import FastSAM

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perception.scene_filters import apply_table_filter, detect_bin_walls, remove_bottom_region, segment_valid_objects

SCENE_MODES = ("table", "bin")
RANSAC_DISTANCE_THRESHOLD_M = 0.005
BOTTOM_CROP_FRACTION = 0.20
FASTSAM_DEFAULT_MODEL = "FastSAM.pt"
FASTSAM_IMGSZ = 1024
FASTSAM_CONF = 0.5
FASTSAM_IOU = 0.9
FASTSAM_MIN_SEED_OVERLAP = 0.20
DEFAULT_EXTRINSICS = REPO_ROOT / "config" / "calibrated_extrinsics.yaml"
DEFAULT_POSE_OUTPUT = REPO_ROOT / "config" / "object_poses.yaml"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

# region Pose Estimation

def matrix_to_xyzrxryrz(pose_matrix):
    rotation_vector, _ = cv2.Rodrigues(pose_matrix[:3, :3])
    translation = pose_matrix[:3, 3]
    return np.concatenate((translation, rotation_vector.reshape(3))).tolist()

def load_camera_to_tcp(extrinsics_path):
    """Load and validate the calibrated camera-to-TCP homogeneous transform."""
    with extrinsics_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
        return np.asarray(data["camera_to_tcp"]["T"], dtype=np.float64)

def estimate_object_pose(object_geometry, camera_to_tcp):
    """Transform the 2D box's mid-depth pose from camera coordinates to TCP."""
    camera_pose = np.eye(4, dtype=np.float64)
    camera_pose[:3, :3] = object_geometry["obb_rotation"]
    camera_pose[:3, 3] = object_geometry["obb_center"]
    tcp_pose = camera_to_tcp @ camera_pose
    center_point_camera = camera_pose[:3, 3]
    center_pixel = object_geometry["center_pixel"]

    return {
        "center_pixel": [int(center_pixel[0]), int(center_pixel[1])],
        "camera_point": center_point_camera.tolist(),
        "tcp_pose": matrix_to_xyzrxryrz(tcp_pose)}

def save_object_poses(output_path, object_geometry, camera_to_tcp):
    """Write the highest-confidence valid object pose to YAML."""
    highest_confidence_object = max(object_geometry, key=lambda item: item["confidence"])
    pose = estimate_object_pose(highest_confidence_object, camera_to_tcp)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(pose, handle, sort_keys=False)
    return 1

# endregion

def compute_object_centers_and_2d_obbs(object_masks, depth_image, intrinsics, depth_scale, min_points=8,object_confidences=None):
    """Return image-plane oriented boxes and their mid-depth camera poses."""
    object_geometry = []
    for object_id, object_mask in enumerate(object_masks):
        object_mask = np.asarray(object_mask, dtype=bool)
        valid_object_mask = object_mask & (depth_image > 0)
        rows, columns = np.nonzero(valid_object_mask)
        if len(rows) < min_points:
            continue

        z = depth_image[rows, columns].astype(np.float32) * depth_scale
        valid_depths = z[np.isfinite(z) & (z > 0)]
        if len(valid_depths) < min_points:
            continue

        contours, _ = cv2.findContours(object_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        rectangle = cv2.minAreaRect(contour)
        corners_2d = cv2.boxPoints(rectangle)
        center_x, center_y = rectangle[0]

        edges = np.roll(corners_2d, -1, axis=0) - corners_2d
        long_edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
        if long_edge[0] < 0:
            long_edge = -long_edge
        y_axis_camera = np.array([-long_edge[0] / intrinsics.fx, -long_edge[1] / intrinsics.fy, 0.0], dtype=np.float64)
        y_axis_camera /= np.linalg.norm(y_axis_camera)
        z_axis_camera = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis_camera = np.cross(y_axis_camera, z_axis_camera)
        x_axis_camera /= np.linalg.norm(x_axis_camera)
        rotation = np.column_stack((x_axis_camera, y_axis_camera, z_axis_camera))

        center_depth = (float(valid_depths.min()) + float(valid_depths.max())) / 2.0
        obb_center = np.array(
            [(center_x - intrinsics.ppx) * center_depth / intrinsics.fx,
            (center_y - intrinsics.ppy) * center_depth / intrinsics.fy,
            center_depth], dtype=np.float32)
        center_pixel = (int(round(center_x)), int(round(center_y)))
        object_geometry.append(
            {"object_id": object_id,
            "obb_center": obb_center,
            "obb_rotation": rotation.astype(np.float32),
            "obb_corners_2d": corners_2d.astype(np.float32),
            "mask": object_mask,
            "center_pixel": center_pixel,
            "confidence": (float(object_confidences[object_id]))})

    return object_geometry

# region Visualization

def draw_pose_axes(image, origin_camera, tcp_pose, camera_to_tcp, camera_matrix):
    R_obj, _ = cv2.Rodrigues(np.asarray(tcp_pose[3:6], dtype=float))
    R_cam = np.linalg.inv(camera_to_tcp)[:3, :3] @ R_obj
    axis_pts = np.vstack([origin_camera, origin_camera + R_cam * 0.08])
    
    pixels, _ = cv2.projectPoints(axis_pts, np.zeros(3), np.zeros(3), camera_matrix, None)
    h, w = image.shape[:2]
    pixels = np.clip(np.rint(pixels.reshape(-1, 2)), [0, 0], [w - 1, h - 1]).astype(np.int32)
    
    origin = tuple(pixels[0])
    for pt, color in zip(pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.arrowedLine(image, origin, tuple(pt), color, 2, tipLength=0.2)

def draw_camera_frame_axes(image, frame_pose, K, dist_coeffs=None, axis_len=0.06):
    pose = np.asarray(frame_pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError("Frame pose must be a 4x4 transform.")
        
    origin = pose[:3, 3]
    R = pose[:3, :3]
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1) if dist_coeffs is not None else None
    
    axis_pts = np.vstack([origin, origin + R * axis_len])
    pixels, _ = cv2.projectPoints(axis_pts, np.zeros(3), np.zeros(3), K, dist)
    pixels = np.rint(pixels.reshape(-1, 2)).astype(np.int32)
    
    origin_px = tuple(pixels[0])
    for pt, color, label in zip(pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("X", "Y", "Z")):
        cv2.arrowedLine(image, origin_px, tuple(pt), color, 2, tipLength=0.2)
        cv2.putText(image, label, (pt[0] + 3, pt[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return origin_px

def annotate_frame(image, contour, center, camera_point, tcp_pose, K, label):
    output = image.copy()
    cv2.drawContours(output, [contour], -1, (0, 255, 255), 2)
    cv2.circle(output, center, 5, (0, 0, 255), -1)
    draw_pose_axes(output, camera_point, tcp_pose, np.eye(4, dtype=np.float64), K)
    cv2.putText(output, label, (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return output

def visualize_filtered(color_image, depth_image, object_geometry, intrinsics, tag_pose_camera=None, tag_id=None):
    depth_cm = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
    depth_cm[depth_image == 0] = 0

    rgb = color_image.copy()
    overlay = np.zeros_like(rgb)
    valid_depth = np.isfinite(depth_image) & (depth_image > 0)
    
    for item in object_geometry:
        overlay[np.asarray(item["mask"], dtype=bool) & valid_depth] = (0, 255, 0)
    rgb = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)

    K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]], dtype=np.float64)

    if tag_pose_camera is not None:
        origin_px = draw_camera_frame_axes(rgb, tag_pose_camera, K, getattr(intrinsics, "coeffs", None))
        tag_label = "AprilTag" if tag_id is None else f"AprilTag {tag_id}"
        cv2.putText(rgb, tag_label, (origin_px[0] + 8, origin_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    for item in object_geometry:
        contours, _ = cv2.findContours((np.asarray(item["mask"], dtype=bool) & valid_depth).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: 
            continue
        cam_pose = np.eye(4, dtype=np.float64)
        cam_pose[:3, :3], cam_pose[:3, 3] = item["obb_rotation"], item["obb_center"]
        rgb = annotate_frame(rgb, max(contours, key=cv2.contourArea), tuple(item["center_pixel"]), item["obb_center"], matrix_to_xyzrxryrz(cam_pose), K, f"object {item['object_id']}")

    cv2.putText(rgb, "RGB - detected objects", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(depth_cm, "Filtered depth", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    combined = np.hstack((rgb, depth_cm))
    cv2.imshow("RealSense - Objects | Filtered depth", cv2.resize(combined, None, fx=0.5, fy=0.5))
    return cv2.waitKey(1) & 0xFF

# endregion

# ----------------------------------------------------------------------------
# Main live stream loop
# ----------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Live RealSense point-cloud demo.")
    parser.add_argument("--scene-mode", choices=SCENE_MODES, default="bin",
        help="Scene pass-through filter to apply before segmentation.")
    parser.add_argument("--fastsam-model", default=FASTSAM_DEFAULT_MODEL,
        help="FastSAM checkpoint path or model name.")
    parser.add_argument( "--extrinsics", type=Path, default=DEFAULT_EXTRINSICS,
        help="YAML containing the camera-to-TCP transform.")
    parser.add_argument("--pose-output", type=Path, default=DEFAULT_POSE_OUTPUT,
        help="YAML path for recorded object poses.")
    parser.add_argument("--serial", type=str, default="233522074894",
        help="Intel RealSense camera serial number.")
    parser.add_argument("--record-pose", action="store_true",
        help="Record object poses from one frame and exit.")
    return parser.parse_args()

def main(scene_mode, fastsam_model, record_pose, extrinsics_path, pose_output, serial="233522074894"):
    model = FastSAM(fastsam_model)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"FastSAM device: {device}")
    pose_output = Path(pose_output).expanduser().resolve()
    camera_to_tcp = load_camera_to_tcp(Path(extrinsics_path).expanduser().resolve())

    # 1. RealSense Filters (tuned for static scene stability)
    temporal_filter = rs.temporal_filter()
    temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)  # Lower = stronger temporal smoothing (0.2-0.5)
    temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)  # Reset history if depth jump > 20mm
    hole_filling_filter = rs.hole_filling_filter()
    hole_filling_filter.set_option(rs.option.holes_fill, 2)#modes: 0 = Fill from left, 1 = Farthest from around, 2 = Nearest from around

    # 2. Pipeline Configuration
    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 10)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()

    align_to = rs.stream.color
    align = rs.align(align_to)

    # 3. Warmup Loop (Feeds history buffer so frame #0 has fully settled temporal values)
    for _ in range(30):
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        if depth_frame:
            depth_frame = temporal_filter.process(depth_frame)
            depth_frame = hole_filling_filter.process(depth_frame)

    scene_geometry = None
    frame_idx = 0
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        filtered_depth = temporal_filter.process(depth_frame)
        filtered_depth = hole_filling_filter.process(filtered_depth)

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(filtered_depth.get_data())
        intr = color_frame.get_profile().as_video_stream_profile().get_intrinsics()
        #1. Remove bottom region to avoid robot arm interference
        cropped_color_image, cropped_depth_image = remove_bottom_region(color_image, depth_image, BOTTOM_CROP_FRACTION)

        #2. Apply scene-specific filtering to remove irrelevant geometry
        if scene_mode == "table":
            filtered_color_image, filtered_depth_image, keep_mask, scene_geometry = (
                apply_table_filter(cropped_color_image, cropped_depth_image, intr, depth_scale, scene_geometry, 
                                   ransac_thres=RANSAC_DISTANCE_THRESHOLD_M)
            )
        elif scene_mode == "bin":
            filtered_color_image, filtered_depth_image, keep_mask, scene_geometry = (
                detect_bin_walls(cropped_color_image, cropped_depth_image, intr, scene_geometry)
            )
        else:
            raise ValueError(f"Unsupported scene mode: {scene_mode}")
        #3. Segment valid objects and compute their 2D oriented bounding boxes and mid-depth camera poses
        object_masks, object_confidences = segment_valid_objects(model, color_image, keep_mask, device, 
                                                                 min_seed_overlap=FASTSAM_MIN_SEED_OVERLAP, 
                                                                 imgsz=FASTSAM_IMGSZ, conf=FASTSAM_CONF, iou=FASTSAM_IOU)
        object_geometry = compute_object_centers_and_2d_obbs(object_masks, filtered_depth_image, intr,
                                                             depth_scale, object_confidences=object_confidences)

        if record_pose:
            if not object_geometry:
                print(f"No object with valid depth in frame; " "continuing to wait.")
                frame_idx += 1
                continue
            num_saved = save_object_poses(pose_output, object_geometry, camera_to_tcp)
            print(f"Saved {num_saved} object pose(s) to {pose_output}")
            break

        tag_pose_camera = (
            scene_geometry.get("tag_pose_camera")
            if isinstance(scene_geometry, dict)
            else None
        )
        tag_id = scene_geometry.get("tag_id") if isinstance(scene_geometry, dict) else None
        key = visualize_filtered(
            color_image,
            filtered_depth_image,
            object_geometry,
            intr,
            tag_pose_camera=tag_pose_camera,
            tag_id=tag_id,
        )
        if key in (ord("q"), 27):
            break

    pipeline.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    args = parse_args()
    main(
        args.scene_mode,
        args.fastsam_model,
        args.record_pose,
        args.extrinsics,
        args.pose_output,
        serial=args.serial,
    )
