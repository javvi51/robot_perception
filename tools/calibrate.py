#!/usr/bin/env python3
"""
Eye-in-hand extrinsic calibration for a RealSense D435i mounted on a robot TCP.

This script:
  1) Loads a YAML dataset containing image paths and robot TCP poses.
  2) Reads camera intrinsics from the Intel RealSense device (or uses explicit values).
  3) Detects a Charuco board in each image and estimates the board pose in the camera.
  4) Solves the hand-eye calibration using OpenCV's calibrateHandEye.
  5) Saves the resulting camera-to-TCP transform to YAML.

Expected YAML format (flexible):
    - index: 0
      image_root: /path/to/image_0.png
      robot_pose: [x, y, z, rx, ry, rz]

or:
    records:
      - image_root: /path/to/image_0.png
        robot_pose: [x, y, z, rx, ry, rz]

The robot pose is assumed to be the UR RTDE TCP pose returned by:
    rtde_r.getActualTCPPose()
which is a 6-element vector [x, y, z, rx, ry, rz].

Example:
    python calibrate.py --yaml /path/to/calib_data.yaml --serial <realsense_serial>

If the camera is not reachable, you can provide intrinsic values directly:
    python calibrate.py --yaml /path/to/calib_data.yaml --camera-matrix "[... ]" --dist-coeffs "[...]"
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation as Rot

REPO_ROOT = Path(__file__).resolve().parent.parent

BOARD = cv2.aruco.CharucoBoard(
        size=(6, 8),
        squareLength=0.03,
        markerLength=0.02,
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250),
    )

CHARUCO_DETECTOR = cv2.aruco.CharucoDetector(BOARD)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eye-in-hand camera extrinsic calibration using a Charuco board.")
    parser.add_argument("--yaml", required=True, help="Path to the YAML file containing image paths and robot poses.")
    parser.add_argument("--width", type=int, default=640, help="Color stream width used for intrinsics retrieval.")
    parser.add_argument("--height", type=int, default=480, help="Color stream height used for intrinsics retrieval.")
    parser.add_argument("--fps", type=int, default=30, help="Color stream FPS used for intrinsics retrieval.")
    parser.add_argument("--output", default=str(REPO_ROOT / "config" / "calibrated_extrinsics.yaml"), help="Output YAML file path")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum number of valid samples needed for calibration.")
    parser.add_argument("--method", default="TSAI", choices=["TSAI", "HORAUD", "ANDREFF", "DANIILIDIS"],
        help="Hand-eye calibration method to use with OpenCV calibrateHandEye.")
    return parser.parse_args()

def load_yaml_records(yaml_path: Path) -> List[Dict[str, Any]]:
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ValueError(f"YAML file is empty: {yaml_path}")

    records: List[Dict[str, Any]] = []

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        if isinstance(data.get("samples"), list):
            records = data["samples"]
        else:
            # one single record
            records = [data]
    else:
        raise ValueError(f"Unsupported YAML structure in {yaml_path}")

    if not isinstance(records, list):
        raise ValueError(f"Expected list-like records in {yaml_path}")

    cleaned: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Entry {idx} in YAML is not a dictionary.")
        cleaned.append(rec)

    return cleaned


def resolve_image_path(entry: Dict[str, Any], yaml_dir: Path) -> Path:
    for key in ("host_image_path", "container_image_path", "image_root", "image_path", "image", "img", "path"):
        if key in entry and entry[key] is not None:
            p = Path(str(entry[key]))
            if p.is_absolute():
                return p

            candidates = [
                yaml_dir / p,
                yaml_dir.parent / p,
                yaml_dir.parent.parent / p,
                yaml_dir.parent.parent.parent / p,
                Path.cwd() / p,
            ]
            for candidate in candidates:
                if candidate.exists():
                    return candidate

            return candidates[0]
    raise ValueError(f"No image path found in YAML entry: {entry}")


def parse_robot_pose(entry: Dict[str, Any]) -> np.ndarray:
    for key in ("robot_pose", "tcp_pose", "tcp_pose_xyzrxryrz", "pose", "robot_tcp_pose"):
        if key in entry and entry[key] is not None:
            pose = np.asarray(entry[key], dtype=float)
            if pose.shape != (6,):
                raise ValueError(f"Expected a 6-vector robot pose in entry, got shape {pose.shape}: {entry}")
            return pose
    raise ValueError(f"No robot pose found in entry: {entry}")


def pose_vector_to_matrix(pose: Sequence[float]) -> np.ndarray:
    x, y, z, rx, ry, rz = [float(v) for v in pose]
    rotvec = np.array([rx, ry, rz], dtype=float)
    R, _ = cv2.Rodrigues(rotvec)
    t = np.array([x, y, z], dtype=float)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def check_rotation_diversity(robot_poses):
    axes = []
    for pose in robot_poses:
        rotvec = np.array(pose[3:6])
        angle = np.linalg.norm(rotvec)
        if angle > 1e-6:
            axes.append(rotvec / angle)
    axes = np.array(axes)

    # SVD of the axis directions - singular values tell you how
    # spread out the rotation axes are in 3D
    _, s, _ = np.linalg.svd(axes - axes.mean(axis=0))
    print("Rotation axis spread (singular values):", s)
    print("Ratio smallest/largest:", s[-1] / s[0])
    # A ratio near 0 means your rotations are all clustered around
    # one axis (e.g. pure yaw) -> ill-conditioned for hand-eye calib.
    # You want this ratio to be reasonably large (>0.3-0.4 ideally).

def get_realsense_intrinsics(width: int, height: int, fps: int) -> Tuple[np.ndarray, np.ndarray]:

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    pipeline.start(config)

    for _ in range(10):
        pipeline.wait_for_frames(timeout_ms=1000)

    frames = pipeline.wait_for_frames(timeout_ms=5000)
    color_frame = frames.get_color_frame()
    if not color_frame:
        raise RuntimeError("Failed to capture a RealSense color frame.")

    intrinsics = color_frame.get_profile().as_video_stream_profile().get_intrinsics()
    camera_matrix = np.array(
        [[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]],
        dtype=float,
    )
    dist_coeffs = np.asarray(intrinsics.coeffs, dtype=float).reshape(-1)
    if dist_coeffs.size == 0:
        raise RuntimeError("RealSense intrinsics did not include any distortion coefficients.")

    pipeline.stop()
    return camera_matrix, dist_coeffs


def detect_charuco_pose(
    image: np.ndarray,
    board: cv2.aruco.CharucoBoard,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    charuco_corners, charuco_ids, markers_, markers_ids = cv2.aruco.CharucoDetector(board).detectBoard(gray)

    if charuco_corners is None or charuco_ids is None or len(charuco_ids) < 5:
        return None

    charuco_ids = np.asarray(charuco_ids).reshape(-1)
    obj_points = board.getChessboardCorners()[charuco_ids]
    img_points = np.asarray(charuco_corners).reshape(-1, 2)
    obj_points = obj_points.reshape(-1, 1, 3)

    success, rvec, tvec = cv2.solvePnP(
        obj_points,
        img_points.reshape(-1, 1, 2),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if success:
        R, _ = cv2.Rodrigues(rvec)
        display2 = cv2.aruco.drawDetectedCornersCharuco(image, charuco_corners, charuco_ids)
        #display2 = cv2.aruco.drawDetectedDiamonds(display2, charuco_corners, charuco_ids)
        display2 = cv2.aruco.drawDetectedMarkers(display2, markers_, markers_ids)
        '''cv2.imshow("Charuco Detection", display2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()'''
        return R, np.asarray(tvec, dtype=float).reshape(3)
    
    return None


def build_target2cam_list(
    records: List[Dict[str, Any]],
    yaml_dir: Path,
    board: cv2.aruco.CharucoBoard,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Path], List[np.ndarray]]:
    R_target2cam_list: List[np.ndarray] = []
    t_target2cam_list: List[np.ndarray] = []
    valid_paths: List[Path] = []
    robot_pose_list: List[np.ndarray] = []

    for rec in records:
        image_path = resolve_image_path(rec, yaml_dir)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to load image: {image_path}")

        detected = detect_charuco_pose(image, board, camera_matrix, dist_coeffs)
        if detected is None:
            print(f"[skip] Could not detect Charuco board in {image_path}")
            continue

        R_target2cam, t_target2cam = detected
        R_target2cam_list.append(R_target2cam)
        t_target2cam_list.append(t_target2cam)
        valid_paths.append(image_path)
        robot_pose_list.append(parse_robot_pose(rec))

    if len(R_target2cam_list) < 1:
        raise RuntimeError("No valid Charuco detections were found in the input images.")

    return R_target2cam_list, t_target2cam_list, valid_paths, robot_pose_list


def calibrate_hand_eye(
    robot_poses: List[np.ndarray],
    R_target2cam_list: List[np.ndarray],
    t_target2cam_list: List[np.ndarray],
    method_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    method_map = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    if method_name not in method_map:
        raise ValueError(f"Unsupported method: {method_name}")

    R_gripper2base = []
    t_gripper2base = []
    for pose in robot_poses:
        T = pose_vector_to_matrix(pose)
        R_gripper2base.append(T[:3, :3])
        t_gripper2base.append(T[:3, 3].reshape(3, 1))

    R_target2cam = [R for R in R_target2cam_list]
    t_target2cam = [np.asarray(t, dtype=float).reshape(3, 1) for t in t_target2cam_list]

    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=method_map[method_name],
    )

    return R_cam2gripper, t_cam2gripper


def save_results(output_path: Path, R_cam2gripper: np.ndarray, t_cam2gripper: np.ndarray, args: argparse.Namespace, num_samples: int) -> None:
    t_cam2gripper = np.asarray(t_cam2gripper, dtype=float).reshape(3)

    T_cam2gripper = np.eye(4, dtype=float)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper

    result = {
        "num_valid_samples": int(num_samples),
        "method": args.method,
        "camera_to_tcp": {
            "R": R_cam2gripper.tolist(),
            "t": t_cam2gripper.tolist(),
            "T": T_cam2gripper.tolist(),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(result, f, sort_keys=False)

    print(f"[done] Saved camera-to-TCP transform to {output_path}")

def main() -> int:
    args = parse_args()

    yaml_path = Path(args.yaml).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")

    records = load_yaml_records(yaml_path)
    if len(records) == 0:
        raise RuntimeError(f"No records found in {yaml_path}")

    camera_matrix, dist_coeffs = get_realsense_intrinsics(args.width, args.height, args.fps)

    if camera_matrix is None or dist_coeffs is None:
        raise RuntimeError("Could not obtain camera intrinsics.")

    R_target2cam_list, t_target2cam_list, valid_paths, robot_pose_list = build_target2cam_list(
        records,
        yaml_path.parent,
        BOARD,
        camera_matrix,
        dist_coeffs,
    )

    check_rotation_diversity(robot_pose_list)

    if len(robot_pose_list) < args.min_samples:
        raise RuntimeError(
            f"Only {len(robot_pose_list)} valid samples were found; minimum required is {args.min_samples}."
        )

    print(f"[info] Using {len(robot_pose_list)} valid samples from {len(records)} YAML entries.")

    R_cam2gripper, t_cam2gripper = calibrate_hand_eye(
        robot_pose_list,
        R_target2cam_list,
        t_target2cam_list,
        args.method,
    )

    save_results(output_path, R_cam2gripper, t_cam2gripper, args, len(robot_pose_list))

    print("[info] Camera-to-TCP rotation matrix:")
    print(R_cam2gripper)
    print("[info] Camera-to-TCP translation vector:")
    print(np.asarray(t_cam2gripper, dtype=float).reshape(3))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())