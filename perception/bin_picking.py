import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import trimesh
from ultralytics import FastSAM
import yaml

from graspgenx import get_checkpoints_version_dir
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_batch
from graspgenx.utils.checkpoint_io import load_model_cfg
from graspgenx.utils.collision_filter import filter_colliding_grasps
from graspgenx.utils.viser_utils import (
    create_visualizer,
    get_color_from_score,
    visualize_bbox,
    visualize_mesh,
    visualize_pointcloud,
    visualize_x_grasp,
)
from perception.scene_filters import (
    FastFoundationStereo,
    align_depth_to_color,
    apply_table_filter,
    camera_y_dist_to_tag,
    detect_bin_walls,
    ffs_depth_from_stereo,
    filter_bin_background_objects,
    lift_grounded_object_points,
    project_unsegmented_to_bin_floor,
    remove_bottom_region,
    segment_valid_objects,
)

SCENE_MODES = ("table", "bin")
BOTTOM_CROP_FRACTION = 0.21
RANSAC_DISTANCE_THRESHOLD_M = 0.005
FASTSAM_DEFAULT_MODEL = "FastSAM.pt"
FASTSAM_IMAGE_SIZE = 1024
FASTSAM_CONFIDENCE = 0.5
FASTSAM_IOU = 0.9
FASTSAM_MIN_SEED_OVERLAP = 0.20
DEFAULT_NUM_GRASPS = 300
DEFAULT_GRASP_THRESHOLD = 0.2
MIN_OBJECT_POINTS = 100
DEFAULT_COLLISION_THRESHOLD_M = 0.004
DEFAULT_NUM_COLLISION_SAMPLES = 2000
DEFAULT_MAX_SCENE_POINTS = 8192
DEFAULT_LOCAL_COLLISION_MARGIN_M = 0.08
DEFAULT_LOCAL_COLLISION_VOXEL_M = 0.002
DEFAULT_MAX_LOCAL_SCENE_POINTS = 16384
DEFAULT_NUM_BIN_POINTS = 12000
DEFAULT_MIN_GRASP_OBJECT_POINTS = 100
DEFAULT_GRASP_BLADE_MARGIN_M = 0.005
DEFAULT_MAX_APPROACH_ANGLE_DEG = 45
FLATTEN_HEIGHT=0.03

def parse_args():
    """Parse command line arguments for FastSAM and GraspGenX execution."""
    parser = argparse.ArgumentParser(description="Run FastSAM and GraspGenX once on a RealSense frame.")
    
    # 1. Core Model & Scene Configuration
    parser.add_argument("--serial", type=str, default="233522074894", help="Intel RealSense camera serial number.")
    parser.add_argument("--scene-mode", choices=SCENE_MODES, default="bin", help="Scene filter before segmentation.")
    parser.add_argument("--part", default=None, help="Optional part name in bins.yaml to select the matching bin AprilTag.")
    parser.add_argument("--fastsam-model", default=FASTSAM_DEFAULT_MODEL, help="FastSAM model name or path.")
    parser.add_argument("--depth", choices=("nvidia", "intel"), default="nvidia", help="Depth source: 'nvidia' (Fast-FoundationStereo) or 'intel' (RealSense native depth).")
    parser.add_argument("--ffs-model", type=Path, default=None, help="Optional Fast-FoundationStereo ONNX path.")
    parser.add_argument("--emitter", action=argparse.BooleanOptionalAction, default=True, help="Enable RealSense IR emitter.")
    parser.add_argument("--gripper-name", default="robotiq_hande_ext", help="Gripper asset name.")
    parser.add_argument("--checkpoints", type=Path, default=None, help="Checkpoint root directory.")
    parser.add_argument("--gen-pth", default=None, help="Generator checkpoint filename.")
    parser.add_argument("--dis-pth", default=None, help="Discriminator checkpoint filename.")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets", help="Assets root path.")
    parser.add_argument("--extrinsics", type=Path, default=REPO_ROOT / "config" / "calibrated_extrinsics.yaml", help="YAML containing camera-to-TCP extrinsics for AprilTag Y-proximity grasp ranking.")

    # 2. Grasp Planner & Sampling Parameters
    parser.add_argument("--planner", choices=("diffusion", "graspmoe"), default="graspmoe", help="GraspGenX planner.")
    parser.add_argument("--grasp-threshold", type=float, default=DEFAULT_GRASP_THRESHOLD)
    parser.add_argument("--num-grasps", type=int, default=DEFAULT_NUM_GRASPS)
    parser.add_argument("--topk-num-grasps", type=int, default=-1)
    parser.add_argument("--moe-num-yaws", type=int, default=18)
    parser.add_argument("--moe-z-offsets-cm", default="-4,-3,-2,-1")
    parser.add_argument("--moe-outlier-threshold", type=float, default=0.014)
    parser.add_argument("--moe-obb-mode", choices=("advanced", "pca"), default="advanced")
    parser.add_argument("--moe-skip-obb-rule", choices=("auto", "never"), default="never")
    parser.add_argument("--moe-obb-density", choices=("sparse", "dense", "dense-topandside"), default="sparse")
    parser.add_argument("--moe-obb-position-spacing-cm", type=float, default=2.2)
    parser.add_argument(
        "--max-approach-angle-deg",
        type=float,
        default=DEFAULT_MAX_APPROACH_ANGLE_DEG,
        help="Max grasp approach tilt angle from vertical top-down in degrees (default: 60).",
    )
    parser.add_argument(
        "--min-grasp-object-points",
        type=int,
        default=DEFAULT_MIN_GRASP_OBJECT_POINTS,
        help="Min target-object points required strictly between the open gripper blades (default: 30).",
    )

    # 3. Collision Filtering & Scene Point Limits
    parser.add_argument("--collision-threshold", type=float, default=DEFAULT_COLLISION_THRESHOLD_M, help="Min gripper-to-scene distance (m).")
    parser.add_argument("--num-collision-samples", type=int, default=DEFAULT_NUM_COLLISION_SAMPLES, help="Gripper surface sample count.")
    parser.add_argument("--max-scene-points", type=int, default=DEFAULT_MAX_SCENE_POINTS, help="Max global filtered depth scene points per check.")
    parser.add_argument("--local-collision-margin", type=float, default=DEFAULT_LOCAL_COLLISION_MARGIN_M, help="3D margin (m) around the target object kept at dense resolution for collision checking.")
    parser.add_argument("--local-collision-voxel", type=float, default=DEFAULT_LOCAL_COLLISION_VOXEL_M, help="Uniform voxel spacing (m) for the dense local collision cloud around the grasped object.")
    parser.add_argument("--max-local-scene-points", type=int, default=DEFAULT_MAX_LOCAL_SCENE_POINTS, help="Max dense local scene points around the target object for collision checking.")
    parser.add_argument("--num-bin-points", type=int, default=DEFAULT_NUM_BIN_POINTS, help="Synthetic bin surface sample count (separate from --max-scene-points).")
    parser.add_argument("--min-object-points", type=int, default=MIN_OBJECT_POINTS, help="Min valid depth points per object.")

    # 4. Acceleration, Visualization & Execution Flags
    parser.add_argument("--tensorrt", action="store_true", help="Enable TensorRT acceleration.")
    parser.add_argument("--tensorrt-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--viser-port", type=int, default=8085, help="Viser web server port.")
    parser.add_argument("--max-visualized-grasps", type=int, default=50, help="Max top grasps to render per object.")
    parser.add_argument("--no-visualization", action="store_true", help="Skip Viser server visualization.")
    
    return parser.parse_args()

def depth_mask_to_point_cloud(depth_image, mask, intrinsics, depth_scale):
    """Back-project masked aligned depth pixels into camera-frame XYZ points."""
    depth_image = np.asarray(depth_image)
    mask = np.asarray(mask, dtype=bool)
    if depth_image.ndim != 2 or mask.shape != depth_image.shape:
        raise ValueError("Depth image and mask must have matching 2D shapes.")
    if depth_scale <= 0 or intrinsics.fx <= 0 or intrinsics.fy <= 0:
        raise ValueError("Depth scale and camera focal lengths must be positive.")

    valid_mask = mask & np.isfinite(depth_image) & (depth_image > 0)
    rows, columns = np.nonzero(valid_mask)
    z = depth_image[rows, columns].astype(np.float32) * depth_scale
    x = (columns - intrinsics.ppx) * z / intrinsics.fx
    y = (rows - intrinsics.ppy) * z / intrinsics.fy
    return np.column_stack((x, y, z)).astype(np.float32)

def transform_point_cloud(point_cloud, transform):
    """Apply a homogeneous transform to an Nx3 point cloud."""
    return (np.asarray(point_cloud) @ transform[:3, :3].T + transform[:3, 3]).astype(
        np.float32
    )


#region Scene Filtering and Segmentation
def filter_scene_frame(color_image, depth_image, intrinsics, depth_scale, scene_mode, scene_geometry=None, part_name=None):
    """Apply the selected scene pre-filter before object segmentation."""
    
    # 1. Handle flat table workspace mode
    if scene_mode == "table":
        cropped_color, cropped_depth = remove_bottom_region(color_image, depth_image, BOTTOM_CROP_FRACTION)
        return apply_table_filter(
            cropped_color, cropped_depth, intrinsics, depth_scale,
            table_plane=scene_geometry, ransac_thres=RANSAC_DISTANCE_THRESHOLD_M
        )
        
    # 2. Handle structured bin workspace mode
    if scene_mode == "bin":
        f_color, f_depth, keep_mask, geom = detect_bin_walls(
            color_image, depth_image, intrinsics, bin_geometry=scene_geometry, part_name=part_name
        )
        f_color, f_depth = remove_bottom_region(f_color, f_depth, BOTTOM_CROP_FRACTION)
        keep_mask &= f_depth > 0
        return f_color, f_depth, keep_mask, geom

    raise ValueError(f"Unsupported scene mode: {scene_mode}")

def camera_to_planner_transform(scene_mode, scene_geometry):
    """Return a camera-to-Z-up transform anchored to the support surface."""
    
    # 1. Extract origin and vertical axis based on scene mode
    if scene_mode == "table":
        if not isinstance(scene_geometry, (tuple, list)) or len(scene_geometry) != 2:
            raise ValueError("Table mode requires a fitted table plane.")
        origin, z_axis = (np.asarray(v, dtype=np.float64) for v in scene_geometry)
        
    elif scene_mode == "bin":
        if not isinstance(scene_geometry, dict) or not {"vertices_camera", "z_axis_camera"}.issubset(scene_geometry):
            raise ValueError("Bin mode requires detected AprilTag pose and bin vertices.")
        vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[0] < 8 or vertices.shape[1] != 3:
            raise ValueError("Detected bin geometry must contain eight 3D vertices.")
            
        origin = vertices[4:8].mean(axis=0)  # Floor center
        z_axis = np.asarray(scene_geometry["z_axis_camera"], dtype=np.float64)
        if np.dot(z_axis, vertices[:4].mean(axis=0) - origin) < 0:
            z_axis = -z_axis
    else:
        raise ValueError(f"Unsupported scene mode: {scene_mode}")

    # 2. Validate geometry vectors
    z_norm = np.linalg.norm(z_axis)
    if origin.shape != (3,) or z_axis.shape != (3,) or not np.isfinite(origin).all() or z_norm < 1e-8:
        raise ValueError("Support-surface geometry does not define a valid vertical axis.")
    z_axis /= z_norm

    # 3. Construct orthonormal basis (Gram-Schmidt orthogonalization)
    x_axis = np.array([1.0, 0.0, 0.0]) - np.dot([1.0, 0.0, 0.0], z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-8:
        x_axis = np.array([0.0, 1.0, 0.0]) - np.dot([0.0, 1.0, 0.0], z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    # 4. Assemble the final 4x4 rigid transformation matrix
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.stack((x_axis, y_axis, z_axis))
    transform[:3, 3] = -transform[:3, :3] @ origin
    return transform

def _object_bbox_size(point_cloud):
    """Return robust 3D bounding-box diagonal (m) for sorting objects smallest-first."""
    pts = np.asarray(point_cloud, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0:
        return float("inf")
    extents = np.percentile(pts, 98.0, axis=0) - np.percentile(pts, 2.0, axis=0)
    return float(np.linalg.norm(extents))


def segment_frame_to_point_clouds(
    model, color_image, filtered_depth, keep_mask, intrinsics, depth_scale, device, min_points
):
    """Run SAM and extract filtered 3D point clouds for valid objects, sorted by ascending bounding-box size."""
    masks, confs = segment_valid_objects(
        model, color_image, keep_mask, device,
        min_seed_overlap=FASTSAM_MIN_SEED_OVERLAP,
        imgsz=FASTSAM_IMAGE_SIZE, conf=FASTSAM_CONFIDENCE, iou=FASTSAM_IOU,
    )

    pcs, scores, accepted = [], [], []
    for mask, conf in zip(masks, confs):
        obj_mask = np.asarray(mask, dtype=bool) & keep_mask
        pc = depth_mask_to_point_cloud(filtered_depth, obj_mask, intrinsics, depth_scale)
        if len(pc) >= min_points:
            pcs.append(pc)
            scores.append(float(conf))
            accepted.append(obj_mask)

    order = np.argsort([_object_bbox_size(pc) for pc in pcs])
    return [pcs[i] for i in order], [scores[i] for i in order], [accepted[i] for i in order]

#endregion

#region Grasp Estimation
def sample_bin_collision_points(scene_geometry, camera_to_planner, num_points=DEFAULT_NUM_BIN_POINTS):
    """Sample modeled bin mesh faces in planner coordinates for collision checking."""
    vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
    faces = np.asarray(scene_geometry["faces"], dtype=np.int64)
    
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("Detected bin mesh must contain valid triangle faces.")
    if num_points < len(faces):
        raise ValueError("--num-bin-points must be at least the number of bin mesh faces.")

    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) * 0.5
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Detected bin mesh contains non-degenerate triangle faces.")

    # Proportionally allocate sample points across mesh faces based on area
    point_count = num_points
    proportional_counts = (point_count - len(faces)) * areas / areas.sum()
    face_counts = np.floor(proportional_counts).astype(np.int64)
    
    remainder = (point_count - len(faces)) - int(face_counts.sum())
    if remainder:
        face_counts[np.argsort(proportional_counts - face_counts)[-remainder:]] += 1

    points = [triangles.mean(axis=1)]
    for triangle, count in zip(triangles, face_counts):
        if count == 0: continue
        r = np.random.random((count, 2))
        root = np.sqrt(r[:, 0])
        weights = np.column_stack((1.0 - root, root * (1.0 - r[:, 1]), root * r[:, 1]))
        points.append(weights @ triangle)

    return transform_point_cloud(np.concatenate(points, axis=0), camera_to_planner)

def transform_poses(poses, transform):
    """Apply a homogeneous transform to a batch of 4x4 poses."""
    return np.einsum("ij,kjl->kil", transform, poses)

def transform_obb(obb, transform):
    """Apply a homogeneous transform to an OBB while retaining extents."""
    if obb is None: return None
    return {**obb, "center": transform[:3, :3] @ obb["center"] + transform[:3, 3], "R": transform[:3, :3] @ obb["R"]}


def filter_grasps_containing_object(
    object_pc,
    grasp_poses,
    grasp_volume,
    min_points=DEFAULT_MIN_GRASP_OBJECT_POINTS,
    blade_margin_m=DEFAULT_GRASP_BLADE_MARGIN_M,
):
    """Return a boolean mask of grasps whose inner open-finger core (inset from blades along X) contains at least min_points of object_pc."""
    n_grasps = len(grasp_poses)
    if n_grasps == 0:
        return np.zeros((0,), dtype=bool)
    if grasp_volume is None or len(object_pc) == 0 or min_points <= 0:
        return np.ones((n_grasps,), dtype=bool)

    vmin = np.asarray(grasp_volume[0], dtype=np.float32).copy()
    vmax = np.asarray(grasp_volume[1], dtype=np.float32).copy()
    # Shrink X (closing axis) inward away from the finger blades so points grazing/penetrating blades don't count
    x_span = float(vmax[0] - vmin[0])
    inset = min(float(blade_margin_m), max(0.0, 0.25 * x_span))
    vmin[0] += inset
    vmax[0] -= inset
    vmin = vmin.reshape(1, 1, 3)
    vmax = vmax.reshape(1, 1, 3)

    pts = np.asarray(object_pc, dtype=np.float32)
    poses = np.asarray(grasp_poses, dtype=np.float32)
    required = min(int(min_points), len(pts))

    keep = np.zeros((n_grasps,), dtype=bool)
    chunk_size = 64
    for start in range(0, n_grasps, chunk_size):
        end = min(start + chunk_size, n_grasps)
        R = poses[start:end, :3, :3]          # (B, 3, 3)
        t = poses[start:end, :3, 3][:, None, :]  # (B, 1, 3)
        # Transform planner-frame object points into each grasp's local gripper base frame
        local_pts = np.einsum("bni,bij->bnj", pts[None, :, :] - t, R)
        in_box = np.all((local_pts >= vmin) & (local_pts <= vmax), axis=-1)
        keep[start:end] = in_box.sum(axis=-1) >= required
    return keep


def filter_grasps_from_above(grasp_poses, max_approach_angle_deg=DEFAULT_MAX_APPROACH_ANGLE_DEG):
    """Keep grasps within max_approach_angle_deg of vertical top-down (in Z-up planner frame, approach Z <= -cos(angle))."""
    if len(grasp_poses) == 0:
        return np.zeros((0,), dtype=bool)
    max_approach_z = -float(np.cos(np.deg2rad(float(max_approach_angle_deg))))
    approach_z = np.asarray(grasp_poses, dtype=np.float32)[:, 2, 2]
    return approach_z <= max_approach_z

def create_grasp_sampler(args):
    """Load GraspGenX checkpoints, assets, and gripper configuration."""
    ckpt_root = args.checkpoints or get_checkpoints_version_dir()
    assets_dir = args.assets_dir or (REPO_ROOT / "assets")
    
    model_cfg = load_model_cfg(str(ckpt_root / "gen"), str(ckpt_root / "dis"), args.gen_pth, args.dis_pth)
    print(f"Loading gripper: {args.gripper_name}")
    return GraspGenXSampler(model_cfg, args.gripper_name, assets_dir=str(assets_dir), use_tensorrt=args.tensorrt, tensorrt_precision=args.tensorrt_precision)

def _voxel_downsample_points(points, voxel_size_m):
    """Uniformly deduplicate an (N, 3) point cloud on a 3D voxel grid."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0 or voxel_size_m <= 0.0:
        return pts
    coords = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    shifted = coords - coords.min(axis=0)
    dims = shifted.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < (1 << 62):
        keys = (shifted[:, 0] * dims[1] + shifted[:, 1]) * dims[2] + shifted[:, 2]
        _, unique_idx = np.unique(keys, return_index=True)
    else:
        _, unique_idx = np.unique(coords, axis=0, return_index=True)
    return pts[unique_idx]


def build_dense_local_collision_cloud(
    full_scene_planner,
    object_pc_planner,
    margin_m=DEFAULT_LOCAL_COLLISION_MARGIN_M,
    voxel_size_m=DEFAULT_LOCAL_COLLISION_VOXEL_M,
    max_points=DEFAULT_MAX_LOCAL_SCENE_POINTS,
):
    """Build a dense, uniformly spaced collision point cloud around the target object.

    Extracts all full-resolution scene depth points within ``margin_m`` of the target
    object's 3D bounding box (covering the grasped part, its mask boundary, and any
    adjacent/touching obstacles), combines them with the target object cloud, and
    uniformly voxel-deduplicates at ``voxel_size_m`` so tiny protrusions and edges
    are not lost to global random downsampling.
    """
    obj_pts = np.asarray(object_pc_planner, dtype=np.float32).reshape(-1, 3)
    if len(obj_pts) == 0:
        return np.empty((0, 3), dtype=np.float32)

    if full_scene_planner is not None and len(full_scene_planner) > 0:
        scene_pts = np.asarray(full_scene_planner, dtype=np.float32).reshape(-1, 3)
        lo = obj_pts.min(axis=0) - float(margin_m)
        hi = obj_pts.max(axis=0) + float(margin_m)
        in_box = np.all((scene_pts >= lo) & (scene_pts <= hi), axis=1)
        local_pts = np.concatenate((obj_pts, scene_pts[in_box]), axis=0) if np.any(in_box) else obj_pts
    else:
        local_pts = obj_pts

    local_pts = _voxel_downsample_points(local_pts, voxel_size_m)
    if max_points > 0 and len(local_pts) > max_points:
        local_pts = local_pts[np.random.choice(len(local_pts), max_points, replace=False)]
    return local_pts.astype(np.float32, copy=False)


def prepare_grasp_batch(
    object_point_clouds,
    filtered_depth,
    intrinsics,
    depth_scale,
    camera_to_planner,
    grasp_sampler,
    args,
    bin_collision_points=None,
    gripper_surface_points=None,
):
    """Batch-predict grasps for all objects, apply geometric pre-filters, and return reusable state."""
    if not object_point_clouds:
        print("No segmented objects had enough valid depth points.")
        return None

    # 1. Prepare gripper collision surface and static scene/bin points once for all candidate objects
    gripper = grasp_sampler.get_gripper_info()
    tool_tcp = getattr(gripper, "tool_tcp_transform", None)
    tool_tcp = np.eye(4, dtype=np.float32) if tool_tcp is None else np.asarray(tool_tcp, dtype=np.float32)
    if gripper_surface_points is None:
        sampled_surface, _ = trimesh.sample.sample_surface(gripper.collision_mesh, args.num_collision_samples)
        gripper_surface_points = np.asarray(sampled_surface, dtype=np.float32)
    grasp_volume = getattr(gripper, "grasp_volume", None)

    filtered_valid_mask = np.isfinite(filtered_depth) & (filtered_depth > 0)
    if bin_collision_points is None:
        bin_collision_points = np.empty((0, 3), dtype=np.float32)
    full_scene_planner = depth_mask_to_point_cloud(filtered_depth, filtered_valid_mask, intrinsics, depth_scale)
    full_scene_planner = transform_point_cloud(full_scene_planner, camera_to_planner)
    collision_scene = full_scene_planner
    if len(collision_scene) > args.max_scene_points:
        collision_scene = collision_scene[np.random.choice(len(collision_scene), args.max_scene_points, replace=False)]
    collision_scene = np.concatenate((collision_scene, bin_collision_points), axis=0)

    camera_from_planner = np.linalg.inv(camera_to_planner)

    # 2. Batch-predict grasps for every segmented object in one GPU call
    object_pcs_planner = [transform_point_cloud(pc, camera_to_planner) for pc in object_point_clouds]
    batch_predictions = run_planner_on_batch(
        object_pcs_planner,
        grasp_sampler, planner=args.planner, grasp_threshold=args.grasp_threshold,
        num_grasps=args.num_grasps, topk_num_grasps=args.topk_num_grasps,
        moe_num_yaws=args.moe_num_yaws, moe_z_offsets_cm=tuple(float(v) for v in args.moe_z_offsets_cm.split(",")),
        moe_outlier_threshold=args.moe_outlier_threshold, moe_obb_mode=args.moe_obb_mode,
        moe_skip_obb_rule=args.moe_skip_obb_rule, moe_obb_density=args.moe_obb_density,
        moe_obb_position_spacing_cm=args.moe_obb_position_spacing_cm,
    )

    # 3. Run cheap geometric pre-filters on every object and rank by descending surviving grasp count
    max_approach_angle = float(getattr(args, "max_approach_angle_deg", DEFAULT_MAX_APPROACH_ANGLE_DEG))
    min_grasp_pts = int(getattr(args, "min_grasp_object_points", DEFAULT_MIN_GRASP_OBJECT_POINTS))
    prefilters = []
    prefilter_counts = []
    for object_pc_planner, (grasps, _scores, _tags, _obb) in zip(object_pcs_planner, batch_predictions):
        from_above = filter_grasps_from_above(grasps, max_approach_angle_deg=max_approach_angle)
        contains_object = filter_grasps_containing_object(
            object_pc_planner, grasps, grasp_volume, min_points=min_grasp_pts
        )
        prefilter = from_above & contains_object
        prefilters.append(prefilter)
        prefilter_counts.append(int(np.count_nonzero(prefilter)))

    order = np.argsort(-np.asarray(prefilter_counts, dtype=np.int64), kind="stable")

    return {
        "object_pcs_planner": object_pcs_planner,
        "batch_predictions": batch_predictions,
        "prefilters": prefilters,
        "prefilter_counts": prefilter_counts,
        "order": order,
        "next_cursor": 0,
        "full_scene_planner": full_scene_planner,
        "collision_scene": collision_scene,
        "gripper_surface_points": gripper_surface_points,
        "tool_tcp": tool_tcp,
        "camera_from_planner": camera_from_planner,
    }


def append_collision_free_symmetric_grasps(
    grasps,
    scores,
    tags,
    collision_scene,
    collision_threshold,
    gripper_surface_points,
    pos_tol_m=0.002,
    rot_trace_tol=2.98,
):
    """Generate 180-deg-around-Z symmetric twins for confirmed collision-free grasps,
    deduplicate against existing grasps, re-run collision checking, and append survivors."""
    if len(grasps) == 0:
        return grasps, scores, tags

    flip_z = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(grasps.dtype)
    sym_candidates = grasps @ flip_z

    # Deduplicate against existing grasps and against earlier symmetric candidates
    existing = list(grasps)
    novel_indices = []
    for i, cand in enumerate(sym_candidates):
        cand_t = cand[:3, 3]
        cand_R = cand[:3, :3]
        is_dup = False
        for ref in existing:
            if float(np.linalg.norm(cand_t - ref[:3, 3])) <= pos_tol_m:
                if float(np.trace(cand_R.T @ ref[:3, :3])) >= rot_trace_tol:
                    is_dup = True
                    break
        if not is_dup:
            novel_indices.append(i)
            existing.append(cand)

    if not novel_indices:
        return grasps, scores, tags

    novel_sym = sym_candidates[novel_indices]
    sym_free = filter_colliding_grasps(
        scene_pc=collision_scene,
        grasp_poses=novel_sym,
        collision_threshold=collision_threshold,
        gripper_surface_points=gripper_surface_points,
    )
    if not np.any(sym_free):
        return grasps, scores, tags

    kept_idx = [novel_indices[j] for j, ok in enumerate(sym_free) if ok]
    sym_grasps = sym_candidates[kept_idx]
    sym_scores = scores[kept_idx]
    sym_tags = [f"{tags[k]}_sym" for k in kept_idx]

    return (
        np.concatenate((grasps, sym_grasps), axis=0),
        np.concatenate((scores, sym_scores), axis=0),
        list(tags) + sym_tags,
    )


def select_next_collision_free_object(batch_state, args):
    """Run collision checks starting from batch_state['next_cursor'] and stop at the first object with valid grasps."""
    object_pcs_planner = batch_state["object_pcs_planner"]
    batch_predictions = batch_state["batch_predictions"]
    prefilters = batch_state["prefilters"]
    prefilter_counts = batch_state["prefilter_counts"]
    order = batch_state["order"]
    full_scene_planner = batch_state.get("full_scene_planner")
    collision_scene = batch_state["collision_scene"]
    gripper_surface_points = batch_state["gripper_surface_points"]
    tool_tcp = batch_state["tool_tcp"]
    camera_from_planner = batch_state["camera_from_planner"]

    local_margin_m = float(getattr(args, "local_collision_margin", DEFAULT_LOCAL_COLLISION_MARGIN_M))
    local_voxel_m = float(getattr(args, "local_collision_voxel", DEFAULT_LOCAL_COLLISION_VOXEL_M))
    max_local_pts = int(getattr(args, "max_local_scene_points", DEFAULT_MAX_LOCAL_SCENE_POINTS))

    empty_entry = (np.empty((0, 4, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), [], None)
    results = [empty_entry for _ in object_pcs_planner]

    cursor = int(batch_state.get("next_cursor", 0))
    while cursor < len(order):
        idx = int(order[cursor])
        cursor += 1
        if prefilter_counts[idx] == 0:
            cursor = len(order)
            break

        object_pc_planner = object_pcs_planner[idx]
        grasps, scores, tags, obb = batch_predictions[idx]
        prefilter = prefilters[idx]

        # Build a dense, uniformly voxelized point cloud around the target part and its
        # immediate neighborhood so tiny features and adjacent parts aren't lost to downsampling
        local_dense_pts = build_dense_local_collision_cloud(
            full_scene_planner,
            object_pc_planner,
            margin_m=local_margin_m,
            voxel_size_m=local_voxel_m,
            max_points=max_local_pts,
        )
        obj_collision_scene = np.concatenate((collision_scene, local_dense_pts), axis=0)

        collision_free = np.zeros((len(grasps),), dtype=bool)
        collision_free[prefilter] = filter_colliding_grasps(
            scene_pc=obj_collision_scene,
            grasp_poses=grasps[prefilter],
            collision_threshold=args.collision_threshold,
            gripper_surface_points=gripper_surface_points,
        )
        valid_grasps = prefilter & collision_free
        collision_rejected = prefilter & ~collision_free

        rejected_grasps, rejected_scores = grasps[collision_rejected], scores[collision_rejected]
        grasps, scores = grasps[valid_grasps], scores[valid_grasps]
        tags = [t for t, keep in zip(tags, valid_grasps) if keep]
        if len(grasps) > 0:
            grasps, scores, tags = append_collision_free_symmetric_grasps(
                grasps,
                scores,
                tags,
                collision_scene=obj_collision_scene,
                collision_threshold=args.collision_threshold,
                gripper_surface_points=gripper_surface_points,
            )
        camera_grasps = transform_poses(grasps @ tool_tcp, camera_from_planner)
        camera_rejected_grasps = transform_poses(rejected_grasps @ tool_tcp, camera_from_planner)
        results[idx] = (
            camera_grasps,
            scores,
            tags,
            transform_obb(obb, camera_from_planner),
            camera_rejected_grasps,
            rejected_scores,
        )

        if len(grasps) > 0:
            break

    batch_state["next_cursor"] = cursor
    return results


def run_grasp_estimation(object_point_clouds, object_masks, filtered_depth, intrinsics, depth_scale, camera_to_planner, grasp_sampler, args, bin_collision_points=None, object_scores=None, gripper_surface_points=None, out_batch_state=None):
    """Batch-predict grasps for all objects, order objects by descending count of
    geometrically prefiltered grasps, and collision-check one by one until a valid grasp is found."""
    batch_state = prepare_grasp_batch(
        object_point_clouds,
        filtered_depth,
        intrinsics,
        depth_scale,
        camera_to_planner,
        grasp_sampler,
        args,
        bin_collision_points=bin_collision_points,
        gripper_surface_points=gripper_surface_points,
    )
    if batch_state is None:
        return []
    results = select_next_collision_free_object(batch_state, args)
    if isinstance(out_batch_state, dict):
        out_batch_state["batch_state"] = batch_state
    return results

#endregion

def visualize_frame_and_grasps(
    vis,
    color_image,
    unfiltered_depth,
    intrinsics,
    depth_scale,
    camera_to_planner,
    object_point_clouds,
    grasp_results,
    gripper,
    max_visualized_grasps=50,
    bin_collision_points=None,
    scene_geometry=None,
    camera_to_tcp=None,
):
    """Render the scene, sampled synthetic bin points, segmented clouds, and grasps."""
    valid_scene_mask = np.isfinite(unfiltered_depth) & (unfiltered_depth > 0)
    scene_pc = depth_mask_to_point_cloud(
        unfiltered_depth, valid_scene_mask, intrinsics, depth_scale
    )
    scene_rgb = np.asarray(color_image)[valid_scene_mask][:, ::-1]
    visualize_pointcloud(
        vis,
        "scene/unfiltered",
        scene_pc,
        scene_rgb,
        transform=camera_to_planner,
        size=0.0025,
    )

    if bin_collision_points is not None and len(bin_collision_points) > 0:
        # Points are already in planner coordinates: render exactly what the collision checker sees.
        visualize_pointcloud(
            vis,
            "scene/synthetic_bin_points",
            np.asarray(bin_collision_points),
            [40, 170, 255],
            size=0.0015,
        )

    object_colors = (
        [255, 80, 80],
        [80, 220, 100],
        [80, 140, 255],
        [255, 200, 60],
        [200, 100, 255],
        [60, 220, 220],
    )
    for object_index, (object_pc, result) in enumerate(
        zip(object_point_clouds, grasp_results)
    ):
        grasps, scores, _, obb = result[:4]
        rejected_grasps = result[4] if len(result) > 4 else np.empty((0, 4, 4), dtype=np.float32)
        rejected_scores = result[5] if len(result) > 5 else np.empty((0,), dtype=np.float32)
        prefix = f"objects/{object_index}"
        visualize_pointcloud(
            vis,
            f"{prefix}/point_cloud",
            object_pc,
            object_colors[object_index % len(object_colors)],
            transform=camera_to_planner,
            size=0.004,
        )
        if obb is not None:
            obb_transform = np.eye(4)
            obb_transform[:3, :3] = obb["R"]
            obb_transform[:3, 3] = obb["center"]
            obb_transform = camera_to_planner @ obb_transform
            visualize_bbox(
                vis,
                f"{prefix}/obb",
                2.0 * obb["half_extent"],
                T=obb_transform,
                color=[255, 130, 0],
            )
        tool_tcp = getattr(gripper, "tool_tcp_transform", None)
        tcp_to_base = np.eye(4) if tool_tcp is None else np.linalg.inv(np.asarray(tool_tcp, dtype=np.float64))

        if len(grasps) > 0:
            scores = np.asarray(scores)
            neg_scores = -np.nan_to_num(scores, nan=-np.inf)
            tag_pose_cam = scene_geometry.get("tag_pose_camera") if isinstance(scene_geometry, dict) else None
            if tag_pose_cam is not None and camera_to_tcp is not None:
                y_dists = camera_y_dist_to_tag(grasps, camera_to_tcp, tag_pose_cam)
                order = np.lexsort((neg_scores, y_dists))
            else:
                order = np.argsort(neg_scores, kind="stable")
            order = order[:max_visualized_grasps]
            score_colors = get_color_from_score(scores, use_255_scale=True)
            for rank, grasp_index in enumerate(order):
                grasp_base_planner = camera_to_planner @ grasps[grasp_index] @ tcp_to_base
                visualize_x_grasp(
                    vis,
                    f"{prefix}/grasps/{rank:03d}",
                    grasp_base_planner,
                    color=(
                        [0, 100, 255] if rank == 0 else score_colors[grasp_index].tolist()
                    ),
                    gripper_info=gripper,
                    linewidth=4.0 if rank == 0 else 1.5,
                )
                if rank == 0 and getattr(gripper, "collision_mesh", None) is not None:
                    visualize_mesh(
                        vis,
                        f"{prefix}/selected_grasp_mesh",
                        gripper.collision_mesh,
                        color=[0, 100, 255],
                        transform=grasp_base_planner,
                    )

        if len(rejected_grasps) > 0:
            rejected_scores = np.asarray(rejected_scores)
            rej_order = np.argsort(np.nan_to_num(rejected_scores, nan=-np.inf))[::-1]
            rej_order = rej_order[:max_visualized_grasps]
            for rank, grasp_index in enumerate(rej_order):
                visualize_x_grasp(
                    vis,
                    f"{prefix}/rejected_grasps/{rank:03d}",
                    camera_to_planner @ rejected_grasps[grasp_index] @ tcp_to_base,
                    color=[255, 0, 0],
                    gripper_info=gripper,
                    linewidth=1.5,
                )

def main(args=None):
    args = parse_args() if args is None else args
    
    # 1. Validate configuration arguments
    if args.num_grasps < 1 or args.min_object_points < 1 or args.num_collision_samples < 1 or args.max_scene_points < 1 or args.num_bin_points < 1:
        raise ValueError("Grasp, object point, and sample count parameters must be positive integers.")
    if args.collision_threshold < 0:
        raise ValueError("--collision-threshold must be nonnegative.")

    # 2. Initialize models and device
    depth_source = getattr(args, "depth", "nvidia")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"FastSAM device: {device} | Depth source: {depth_source}")
    sam_model = FastSAM(args.fastsam_model)
    ffs_model = FastFoundationStereo(onnx_path=getattr(args, "ffs_model", None)) if depth_source == "nvidia" else None
    grasp_sampler = create_grasp_sampler(args)

    # 3. Configure RealSense pipeline and capture metric depth (m)
    t0 = time.perf_counter()
    pipeline, config = rs.pipeline(), rs.config()
    if getattr(args, "serial", None):
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    depth_scale = 1.0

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
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if getattr(args, "emitter", True) else 0.0)
        raw_depth_scale = depth_sensor.get_depth_scale()
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

        try:
            for _ in range(30):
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
            depth_image = np.asanyarray(d_frame.get_data()).astype(np.float32) * float(raw_depth_scale)
        finally:
            pipeline.stop()
    else:
        config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 10)
        config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 10)

        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if getattr(args, "emitter", True) else 0.0)

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        ir_intrinsics = ir1_profile.get_intrinsics()
        ir_to_color_extr = ir1_profile.get_extrinsics_to(color_profile)
        baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])

        try:
            for _ in range(30):
                pipeline.wait_for_frames()

            frames = pipeline.wait_for_frames()
            c_frame = frames.get_color_frame()
            ir1_frame, ir2_frame = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
            if not c_frame or not ir1_frame or not ir2_frame:
                raise RuntimeError("RealSense camera failed to return a complete color + stereo IR frame.")

            color_image = np.asanyarray(c_frame.get_data()).copy()
            left_ir = np.asanyarray(ir1_frame.get_data()).copy()
            right_ir = np.asanyarray(ir2_frame.get_data()).copy()
            ir_depth = ffs_depth_from_stereo(ffs_model, left_ir, right_ir, ir_intrinsics, baseline_m)
            depth_image = align_depth_to_color(ir_depth, ir_intrinsics, intrinsics, ir_to_color_extr)
        finally:
            pipeline.stop()
    capture_ms = (time.perf_counter() - t0) * 1000.0

    # 5. Scene filtering and object segmentation
    t_sam = time.perf_counter()
    filtered_color, filtered_depth, keep_mask, scene_geometry = filter_scene_frame(
        color_image, depth_image, intrinsics, depth_scale, args.scene_mode,
        part_name=getattr(args, "part", None),
    )
    cam_to_planner = camera_to_planner_transform(args.scene_mode, scene_geometry)
    
    obj_pcs, obj_scores, obj_masks = segment_frame_to_point_clouds(
        sam_model, color_image, filtered_depth, keep_mask, intrinsics, depth_scale, device, args.min_object_points
    )
    if args.scene_mode == "bin":
        obj_pcs, obj_scores, obj_masks = filter_bin_background_objects(
            obj_pcs, obj_scores, obj_masks, scene_geometry, keep_mask, cam_to_planner
        )
        filtered_depth = project_unsegmented_to_bin_floor(
                filtered_depth, obj_masks, scene_geometry, intrinsics, depth_scale,FLATTEN_HEIGHT
            )
        filtered_depth, obj_pcs = lift_grounded_object_points(
                    filtered_depth, obj_pcs, obj_masks, scene_geometry, intrinsics, depth_scale
                )
        
    sam_ms = (time.perf_counter() - t_sam) * 1000.0

    # 6. Grasp estimation pipeline execution (collisions against filtered depth + sampled bin)
    t_grasp = time.perf_counter()
    bin_collision_points = (
        sample_bin_collision_points(scene_geometry, cam_to_planner, args.num_bin_points)
        if args.scene_mode == "bin" and isinstance(scene_geometry, dict) and "faces" in scene_geometry
        else None
    )
    grasp_results = run_grasp_estimation(
        obj_pcs, obj_masks, filtered_depth, intrinsics, depth_scale, cam_to_planner, grasp_sampler, args,
        bin_collision_points=bin_collision_points, object_scores=obj_scores
    )
    camera_to_tcp = None
    extrinsics_path = getattr(args, "extrinsics", None)
    if extrinsics_path is not None and Path(extrinsics_path).exists():
        with Path(extrinsics_path).open("r", encoding="utf-8") as handle:
            camera_to_tcp = np.asarray(yaml.safe_load(handle)["camera_to_tcp"]["T"], dtype=np.float64)
    tag_pose_cam = scene_geometry.get("tag_pose_camera") if isinstance(scene_geometry, dict) else None
    if tag_pose_cam is not None and camera_to_tcp is not None:
        reordered = []
        for res in grasp_results:
            g_arr, s_arr, t_list, obb_val = res[:4]
            if len(g_arr) > 1:
                y_dists = camera_y_dist_to_tag(g_arr, camera_to_tcp, tag_pose_cam)
                order = np.lexsort((-np.nan_to_num(s_arr, nan=-np.inf), y_dists))
                g_arr = g_arr[order]
                s_arr = s_arr[order]
                t_list = [t_list[i] for i in order]
            reordered.append((g_arr, s_arr, t_list, obb_val, *res[4:]))
        grasp_results = reordered
    grasp_ms = (time.perf_counter() - t_grasp) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Timing [ms] — capture: {capture_ms:.1f} | filter+fastsam: {sam_ms:.1f} | "
        f"graspgenx: {grasp_ms:.1f} | total: {total_ms:.1f}"
    )

    # 7. Optional Viser visualization server loop
    if not args.no_visualization:
        if not (1 <= args.viser_port <= 65535) or args.max_visualized_grasps < 1:
            raise ValueError("Invalid viser port or max-visualized-grasps setting.")
        
        vis = create_visualizer(port=args.viser_port)
        display_depth = np.where(keep_mask, filtered_depth, depth_image) if args.scene_mode == "bin" else depth_image
        visualize_frame_and_grasps(
            vis, color_image, display_depth, intrinsics, depth_scale, cam_to_planner,
            obj_pcs, grasp_results, grasp_sampler.get_gripper_info(), args.max_visualized_grasps,
            bin_collision_points=bin_collision_points,
            scene_geometry=scene_geometry,
            camera_to_tcp=camera_to_tcp,
        )
        print("Press Ctrl+C to stop the Viser server.")
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt: pass

    return grasp_results


if __name__ == "__main__":
    main()