import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import trimesh
from ultralytics import FastSAM
import yaml
import zmq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graspgenx.utils.viser_utils import (
    create_visualizer,
    visualize_mesh,
    visualize_pointcloud,
    visualize_x_grasp,
)
from perception.bin_picking import (
    DEFAULT_COLLISION_THRESHOLD_M,
    DEFAULT_GRASP_THRESHOLD,
    DEFAULT_MAX_APPROACH_ANGLE_DEG,
    DEFAULT_MAX_SCENE_POINTS,
    DEFAULT_MIN_GRASP_OBJECT_POINTS,
    DEFAULT_NUM_BIN_POINTS,
    DEFAULT_NUM_COLLISION_SAMPLES,
    DEFAULT_NUM_GRASPS,
    FASTSAM_DEFAULT_MODEL,
    MIN_OBJECT_POINTS,
    FLATTEN_HEIGHT,
    camera_to_planner_transform,
    create_grasp_sampler,
    depth_mask_to_point_cloud,
    filter_scene_frame,
    run_grasp_estimation,
    sample_bin_collision_points,
    segment_frame_to_point_clouds,
    select_next_collision_free_object,
    transform_poses,
    visualize_frame_and_grasps,
)
from perception.hose_picking import (
    estimate_hose_pose_3d,
    fill_depth_holes,
    filter_hose_candidates,
    generate_hose_grasps,
    run_sequential_hose_collision_check,
    segment_hoses_from_depth,
    sort_hoses_by_center,
)
from perception.hose_collision import (
    DEFAULT_ENTANGLEMENT_VOXEL_M as DEFAULT_HOSE_ENTANGLEMENT_VOXEL_M,
    DEFAULT_MAX_HELD_VOXELS as DEFAULT_HOSE_MAX_HELD_VOXELS,
    DEFAULT_MIN_POINTS_PER_VOXEL as DEFAULT_HOSE_MIN_POINTS_PER_VOXEL,
    DEFAULT_MIN_VOXEL_NEIGHBORS as DEFAULT_HOSE_MIN_VOXEL_NEIGHBORS,
    DEFAULT_TAG_ID as DEFAULT_HOSE_TAG_ID,
    DEFAULT_TAG_SIZE_M as DEFAULT_HOSE_TAG_SIZE_M,
    _fill_splat_holes,
    compute_gripper_exclusion_mask,
    count_occupied_voxels,
    draw_cuboid_3d,
    find_target_tag,
    generate_hose_cuboids,
    segment_held_object,
)
from perception.scene_filters import (
    FastFoundationStereo,
    align_depth_to_color,
    camera_y_dist_to_tag,
    detect_bin_latch_pose,
    ffs_depth_from_stereo,
    filter_bin_background_objects,
    inset_bin_roi_mask,
    lift_grounded_object_points,
    project_unsegmented_to_bin_floor,
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5556
DEFAULT_VISER_PORT = 8085
DEFAULT_MAX_VISUALIZED_GRASPS = 50
DEFAULT_EXTRINSICS = REPO_ROOT / "config" / "calibrated_extrinsics.yaml"
DUMMY_WIDTH = 640
DUMMY_HEIGHT = 480
DUMMY_BASELINE_M = 0.05

# Fixed transform from blade AprilTag frame to robot TCP frame (t = [0, 0, 0],
# AprilTag +Z -> TCP +X, AprilTag +X -> TCP -Y, AprilTag +Y -> TCP -Z; det = +1).
HOSE_TAG_TO_TCP = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def load_camera_to_tcp(extrinsics_path):
    """Load the calibrated 4x4 camera-to-TCP homogeneous transform from YAML."""
    with Path(extrinsics_path).expanduser().resolve().open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
        return np.asarray(data["camera_to_tcp"]["T"], dtype=np.float64)


def matrix_to_xyzrxryrz(pose_matrix):
    """Convert a 4x4 homogeneous pose matrix into [x, y, z, rx, ry, rz] (Rodrigues rotation vector)."""
    rotation_vector, _ = cv2.Rodrigues(np.asarray(pose_matrix[:3, :3], dtype=np.float64))
    translation = np.asarray(pose_matrix[:3, 3], dtype=np.float64)
    return np.concatenate((translation, rotation_vector.reshape(3))).tolist()


def compute_bin_center_pose_tcp(scene_geometry, camera_to_tcp):
    """Return the bin center pose (4x4 matrix and xyzrxryrz) in the TCP frame."""
    if isinstance(scene_geometry, dict) and scene_geometry.get("bin_center_pose_camera") is not None:
        bin_pose_camera = np.asarray(scene_geometry["bin_center_pose_camera"], dtype=np.float64)
        bin_pose_tcp = camera_to_tcp @ bin_pose_camera
        return bin_pose_tcp, matrix_to_xyzrxryrz(bin_pose_tcp)

    vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
    bottom_center_cam = vertices[4:8].mean(axis=0)

    # Extract bin axes from the 4 bottom-plane corners:
    # floor_bot = [back-left(4), front-left(5), front-right(6), back-right(7)]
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

    bin_pose_tcp = camera_to_tcp @ bin_pose_camera
    return bin_pose_tcp, matrix_to_xyzrxryrz(bin_pose_tcp)


def _draw_camera_axes_2d(image, frame_pose, intrinsics, axis_len=0.05):
    """Project and draw 3D coordinate axes (X=red, Y=green, Z=blue) onto a BGR image."""
    pose = np.asarray(frame_pose, dtype=np.float64)
    origin = pose[:3, 3]
    if origin[2] <= 1e-6:
        return None
    R = pose[:3, :3]
    K = np.array(
        [[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]],
        dtype=np.float64,
    )
    coeffs = getattr(intrinsics, "coeffs", None)
    dist = np.asarray(coeffs, dtype=np.float64).reshape(-1) if coeffs is not None else None
    axis_pts = np.vstack([origin, origin + R.T * axis_len])
    pixels, _ = cv2.projectPoints(axis_pts, np.zeros(3), np.zeros(3), K, dist)
    pixels = np.rint(pixels.reshape(-1, 2)).astype(np.int32)
    origin_px = tuple(pixels[0])
    for pt, color, label in zip(pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("X", "Y", "Z")):
        cv2.arrowedLine(image, origin_px, tuple(pt), color, 2, tipLength=0.2)
        cv2.putText(image, label, (pt[0] + 3, pt[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return origin_px


def render_segmentation_overlay(
    color_image,
    object_masks=None,
    object_scores=None,
    selected_idx=None,
    scene_geometry=None,
    intrinsics=None,
    title=None,
    max_width=640,
):
    """Render a get_object_pose-style segmentation overlay as an RGB uint8 image for Viser's GUI."""
    bgr = np.asarray(color_image, dtype=np.uint8).copy()
    overlay = np.zeros_like(bgr)

    if isinstance(scene_geometry, dict) and scene_geometry.get("bin_mask") is not None:
        overlay[np.asarray(scene_geometry["bin_mask"], dtype=bool)] = (0, 220, 120)

    masks = object_masks or []
    for idx, mask in enumerate(masks):
        m = np.asarray(mask, dtype=bool)
        overlay[m] = (255, 160, 0) if idx == selected_idx else (0, 255, 0)

    if np.any(overlay):
        bgr = cv2.addWeighted(bgr, 0.65, overlay, 0.35, 0)

    for idx, mask in enumerate(masks):
        m_u8 = np.asarray(mask, dtype=np.uint8)
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        is_selected = idx == selected_idx
        contour_color = (255, 120, 0) if is_selected else (0, 255, 255)
        cv2.drawContours(bgr, [contour], -1, contour_color, 3 if is_selected else 2)
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx, cy = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
        else:
            cx, cy = int(contour[0, 0, 0]), int(contour[0, 0, 1])
        cv2.circle(bgr, (cx, cy), 5, (0, 0, 255), -1)
        score_txt = f" ({object_scores[idx]:.2f})" if object_scores is not None and idx < len(object_scores) else ""
        sel_txt = " [SEL]" if is_selected else ""
        cv2.putText(
            bgr,
            f"obj {idx}{score_txt}{sel_txt}",
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            contour_color,
            2,
        )

    if isinstance(scene_geometry, dict) and intrinsics is not None:
        tag_pose = scene_geometry.get("tag_pose_camera")
        tag_px = _draw_camera_axes_2d(bgr, tag_pose, intrinsics, axis_len=0.05) if tag_pose is not None else None
        if tag_px is not None:
            tag_id = scene_geometry.get("side_tag_id", scene_geometry.get("tag_id"))
            tag_label = "AprilTag" if tag_id is None else f"AprilTag {tag_id}"
            cv2.putText(bgr, tag_label, (tag_px[0] + 8, tag_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        latch_pose = scene_geometry.get("latch_pose_camera")
        latch_px = _draw_camera_axes_2d(bgr, latch_pose, intrinsics, axis_len=0.06) if latch_pose is not None else None
        if latch_px is not None:
            if tag_px is not None:
                cv2.line(bgr, tag_px, latch_px, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(bgr, latch_px, 6, (0, 165, 255), -1)
            cv2.putText(bgr, "Latch", (latch_px[0] + 8, latch_px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if title:
        cv2.putText(bgr, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    h, w = bgr.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# region Dummy Warm-up Data
def make_dummy_warmup_inputs(width=DUMMY_WIDTH, height=DUMMY_HEIGHT):
    """Create synthetic RGB, stereo IR, and table+object depth inputs for table-mode warm-up."""
    intrinsics = SimpleNamespace(
        width=width,
        height=height,
        fx=600.0,
        fy=600.0,
        ppx=width / 2.0,
        ppy=height / 2.0,
        coeffs=[0.0] * 5,
    )
    depth_scale = 1.0

    color_image = np.full((height, width, 3), 40, dtype=np.uint8)
    color_image[160:280, 240:380] = (0, 200, 255)

    left_ir = np.full((height, width), 100, dtype=np.uint8)
    right_ir = np.full((height, width), 100, dtype=np.uint8)
    left_ir[160:280, 240:380] = 220
    right_ir[160:280, 224:364] = 220

    # Synthetic table plane at z = 0.60m with a raised box object at z = 0.50m
    depth_image = np.full((height, width), 0.60, dtype=np.float32)
    depth_image[160:280, 240:380] = 0.50

    return color_image, left_ir, right_ir, depth_image, intrinsics, depth_scale, DUMMY_BASELINE_M
# endregion


# region Perception Service
class PerceptionService:
    """ZMQ listener exposing perception pipeline services (starting with warm-up)."""

    def __init__(self, args):
        self.args = args
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.fastsam_model = None
        self.ffs_model = None
        self.grasp_sampler = None
        self.gripper_surface_points = None
        self.camera_to_tcp = None
        self.warmed_up = False
        self.vis = None
        self._status_md = None
        self._seg_image_handle = None
        self._vis_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viser-worker")
        self._rs_pipeline = None
        self._rs_depth_source = None
        self._rs_intrinsics = None
        self._rs_ir_intrinsics = None
        self._rs_ir_to_color_extr = None
        self._rs_baseline_m = None
        self._rs_raw_depth_scale = None
        self._rs_align = None
        self._rs_temporal_filter = None
        self._rs_hole_filling_filter = None
        self._hose_cam_pipeline = None
        self._hose_cam_intrinsics = None
        self._hose_cam_depth_scale = None
        self._hose_cam_align = None
        self._hose_cam_temporal_filter = None
        self._hose_cam_hole_filling_filter = None
        self._bin_picking_cache = None

    def init_visualizer(self):
        """Start the Viser web server (default localhost:8085) with live status and segmentation corner panel."""
        if getattr(self.args, "no_visualization", False) or self.vis is not None:
            return
        port = int(getattr(self.args, "viser_port", DEFAULT_VISER_PORT))
        self.vis = create_visualizer(port=port)
        with self.vis.gui.add_folder("Perception Monitor", expand_by_default=True):
            self._status_md = self.vis.gui.add_markdown("**State:** Idle — waiting for request")
            placeholder = np.full((180, 320, 3), 30, dtype=np.uint8)
            cv2.putText(
                placeholder,
                "Waiting for frame...",
                (36, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2,
            )
            self._seg_image_handle = self.vis.gui.add_image(
                placeholder,
                label="Segmentation",
                format="jpeg",
                jpeg_quality=85,
            )
        print(f"Viser live monitor started at http://localhost:{port}")

    def _set_state(self, state, detail=None):
        """Print the current pipeline state to stdout and mirror it in the Viser status panel."""
        msg = f"{state} — {detail}" if detail else state
        print(f"[Perception] {msg}", flush=True)
        if self._status_md is not None:
            self._status_md.content = f"**State:** `{state}`" + (f"\n\n{detail}" if detail else "")

    def _update_seg_image(self, rgb_image):
        """Update the corner segmentation preview image in Viser."""
        if self._seg_image_handle is not None and rgb_image is not None:
            self._seg_image_handle.image = np.ascontiguousarray(rgb_image, dtype=np.uint8)

    def _submit_vis(self, fn):
        """Run a Viser update asynchronously so it never blocks the ZMQ reply."""
        if self.vis is None:
            return
        if getattr(self.args, "sync_visualization", False):
            fn()
            return

        def _safe_run():
            try:
                fn()
            except Exception as exc:
                print(f"[Perception] Warning: background Viser update failed: {exc}", flush=True)

        self._vis_executor.submit(_safe_run)

    def load_models(self):
        """Load FastSAM, Fast-FoundationStereo, GraspGenX, and camera-to-TCP extrinsics if not already loaded."""
        if self.camera_to_tcp is None:
            extrinsics_path = getattr(self.args, "extrinsics", None) or DEFAULT_EXTRINSICS
            self.camera_to_tcp = load_camera_to_tcp(extrinsics_path)

        if self.fastsam_model is None:
            fastsam_path = Path(self.args.fastsam_model)
            if not fastsam_path.is_absolute() and (REPO_ROOT / fastsam_path).exists():
                fastsam_path = REPO_ROOT / fastsam_path
            self._set_state("loading-fastsam", f"{fastsam_path} on {self.device}")
            self.fastsam_model = FastSAM(str(fastsam_path))

        if getattr(self.args, "depth", "nvidia") == "nvidia" and self.ffs_model is None:
            self._set_state("loading-fastfoundation-stereo")
            self.ffs_model = FastFoundationStereo(onnx_path=self.args.ffs_model, warmup=False)

        if self.grasp_sampler is None:
            self._set_state("loading-graspgenx")
            self.grasp_sampler = create_grasp_sampler(self.args)

        if self.gripper_surface_points is None and self.grasp_sampler is not None:
            gripper = self.grasp_sampler.get_gripper_info()
            num_samples = int(getattr(self.args, "num_collision_samples", DEFAULT_NUM_COLLISION_SAMPLES))
            sampled, _ = trimesh.sample.sample_surface(gripper.collision_mesh, num_samples)
            self.gripper_surface_points = np.asarray(sampled, dtype=np.float32)

    def warmup(self):
        """Warm up depth estimation (if nvidia), table filtering + FastSAM, and GraspGenX in table mode."""
        t0 = time.perf_counter()
        self._set_state("warm-up", "Loading models...")
        self.load_models()

        color_image, left_ir, right_ir, depth_image, intrinsics, depth_scale, baseline_m = (
            make_dummy_warmup_inputs()
        )

        # 1. Warm up Fast-FoundationStereo (only when --depth nvidia)
        if getattr(self.args, "depth", "nvidia") == "nvidia":
            self._set_state("warm-up: fastfoundation-stereo")
            t_ffs = time.perf_counter()
            ffs_depth = ffs_depth_from_stereo(self.ffs_model, left_ir, right_ir, intrinsics, baseline_m)
            ffs_ms = (time.perf_counter() - t_ffs) * 1000.0
        else:
            ffs_depth = depth_image
            ffs_ms = 0.0

        # 2. Warm up table filter + FastSAM segmentation from scene_filters
        self._set_state("warm-up: fastsam")
        t_sam = time.perf_counter()
        _, filtered_depth, keep_mask, scene_geometry = filter_scene_frame(
            color_image, depth_image, intrinsics, depth_scale, scene_mode="table"
        )
        camera_to_planner = camera_to_planner_transform("table", scene_geometry)
        object_pcs, object_scores, object_masks = segment_frame_to_point_clouds(
            self.fastsam_model,
            color_image,
            filtered_depth,
            keep_mask,
            intrinsics,
            depth_scale,
            self.device,
            self.args.min_object_points,
        )
        fastsam_ms = (time.perf_counter() - t_sam) * 1000.0

        # Fallback to the synthetic foreground mask if FastSAM finds no mask on the dummy image
        if not object_pcs:
            fallback_mask = keep_mask.copy()
            fallback_pc = depth_mask_to_point_cloud(filtered_depth, fallback_mask, intrinsics, depth_scale)
            object_pcs = [fallback_pc]
            object_scores = [1.0]
            object_masks = [fallback_mask]

        # 3. Warm up GraspGenX + collision filter in table mode
        self._set_state("warm-up: graspgenx")
        t_grasp = time.perf_counter()
        grasp_results = run_grasp_estimation(
            object_pcs,
            object_masks,
            filtered_depth,
            intrinsics,
            depth_scale,
            camera_to_planner,
            self.grasp_sampler,
            self.args,
            object_scores=object_scores,
            gripper_surface_points=self.gripper_surface_points,
        )
        graspgenx_ms = (time.perf_counter() - t_grasp) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        self.warmed_up = True
        self._set_state("idle", f"Warm-up complete ({total_ms:.0f} ms)")
        print(
            f"[Timing] warm-up [ms] — ffs: {ffs_ms:.1f} | fastsam: {fastsam_ms:.1f} | "
            f"graspgenx: {graspgenx_ms:.1f} | total: {total_ms:.1f}",
            flush=True,
        )
        return {
            "status": "ok",
            "service": "warm-up",
            "scene_mode": "table",
            "ffs_depth_shape": list(ffs_depth.shape),
            "num_objects": len(object_pcs),
            "num_grasp_batches": len(grasp_results),
            "timing_ms": {
                "fast_foundation_stereo": round(ffs_ms, 2),
                "fastsam_table_filter": round(fastsam_ms, 2),
                "graspgenx": round(graspgenx_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def _ensure_camera_started(self):
        """Start and warm up a single persistent RealSense pipeline once (reused across all requests)."""
        depth_source = getattr(self.args, "depth", "nvidia")
        if self._rs_pipeline is not None and self._rs_depth_source == depth_source:
            return
        self.close_camera()

        pipeline = rs.pipeline()
        serial = getattr(self.args, "serial", "233522074894")
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
        if depth_source == "intel":
            config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 10)
        else:
            config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 10)
            config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 10)
        try:
            profile = pipeline.start(config)
            print(
                f"[Perception] Persistent RealSense stream started ({depth_source}, color 1280x720@15, depth/ir 848x480@10)",
                flush=True,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Failed to start RealSense pipeline: {exc}") from exc

        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if getattr(self.args, "emitter", True) else 0.0)

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self._rs_intrinsics = color_profile.get_intrinsics()
        self._rs_depth_source = depth_source
        self._rs_pipeline = pipeline

        if depth_source == "intel":
            self._rs_raw_depth_scale = float(depth_sensor.get_depth_scale())
            self._rs_align = rs.align(rs.stream.color)
            self._rs_temporal_filter = rs.temporal_filter()
            self._rs_temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
            self._rs_temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)
            self._rs_hole_filling_filter = rs.hole_filling_filter()
            self._rs_hole_filling_filter.set_option(rs.option.holes_fill, 2)
            for _ in range(30):
                aligned_frames = self._rs_align.process(pipeline.wait_for_frames())
                d_frame = aligned_frames.get_depth_frame()
                if d_frame:
                    d_frame = self._rs_temporal_filter.process(d_frame)
                    self._rs_hole_filling_filter.process(d_frame)
        else:
            ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
            ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
            self._rs_ir_intrinsics = ir1_profile.get_intrinsics()
            self._rs_ir_to_color_extr = ir1_profile.get_extrinsics_to(color_profile)
            self._rs_baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])
            for _ in range(30):
                pipeline.wait_for_frames()

    def _grab_fresh_frames(self, settle_frames=2):
        """Flush any queued stale frames and return a freshly captured frameset."""
        while self._rs_pipeline.poll_for_frames():
            pass
        frames = None
        for _ in range(max(1, int(settle_frames))):
            frames = self._rs_pipeline.wait_for_frames()
            if self._rs_depth_source == "intel" and self._rs_align is not None:
                aligned = self._rs_align.process(frames)
                d_frame = aligned.get_depth_frame()
                if d_frame:
                    d_frame = self._rs_temporal_filter.process(d_frame)
                    self._rs_hole_filling_filter.process(d_frame)
                frames = aligned
        return frames

    def close_camera(self):
        """Stop all persistent RealSense pipelines if currently running."""
        if self._rs_pipeline is not None:
            try:
                self._rs_pipeline.stop()
            except Exception:
                pass
            self._rs_pipeline = None
            self._rs_depth_source = None
        if self._hose_cam_pipeline is not None:
            try:
                self._hose_cam_pipeline.stop()
            except Exception:
                pass
            self._hose_cam_pipeline = None
            self._hose_cam_intrinsics = None
            self._hose_cam_depth_scale = None

    def _ensure_hose_camera_started(self):
        """Start and warm up the secondary RealSense camera used for post-pick hose cuboid segmentation."""
        if self._hose_cam_pipeline is not None:
            return
        serial = getattr(self.args, "hose_camera_serial", "337322073853")
        pipeline = rs.pipeline()
        profile = None
        last_exc = None
        # Match hose_collision.py exactly: 1280x720 RGB + 848x480 stereo IR for FFS depth
        for cw, ch, color_fps, ir_fps in (
            (1280, 720, 15, 15),
            (1280, 720, 15, 10),
            (1280, 720, 6, 6),
        ):
            config = rs.config()
            if serial:
                config.enable_device(serial)
            config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, color_fps)
            config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, ir_fps)
            config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, ir_fps)
            try:
                profile = pipeline.start(config)
                print(
                    f"[Perception] Hose inspection RealSense started (serial={serial}, "
                    f"color {cw}x{ch}@{color_fps}fps, stereo IR 848x480@{ir_fps}fps)",
                    flush=True,
                )
                break
            except RuntimeError as exc:
                last_exc = exc
        if profile is None:
            raise RuntimeError(f"Failed to start hose inspection RealSense {serial}: {last_exc}")

        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if getattr(self.args, "emitter", True) else 0.0)

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self._hose_cam_intrinsics = color_profile.get_intrinsics()
        self._hose_cam_ir_intrinsics = ir1_profile.get_intrinsics()
        self._hose_cam_ir_to_color_extr = ir1_profile.get_extrinsics_to(color_profile)
        self._hose_cam_color_to_ir_extr = color_profile.get_extrinsics_to(ir1_profile)
        self._hose_cam_baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])
        self._hose_cam_pipeline = pipeline

        for _ in range(30):
            pipeline.wait_for_frames()

    def capture_hose_camera_frame_with_tag(self, tag_id, tag_size_m, timeout_s=10.0):
        """Wait at full camera FPS for the blade AprilTag on 1280x720 RGB, then compute aligned FFS depth.

        Matches hose_collision.py exactly: runs Fast-FoundationStereo on 848x480 stereo IR, aligns
        depth to the 1280x720 color frame, and fills 1-2 px splatting holes.
        """
        if self.ffs_model is None:
            self.load_models()
        self._ensure_hose_camera_started()
        while self._hose_cam_pipeline.poll_for_frames():
            pass

        color_intr = self._hose_cam_intrinsics
        K_color = np.array(
            [[color_intr.fx, 0.0, color_intr.ppx], [0.0, color_intr.fy, color_intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        coeffs = getattr(color_intr, "coeffs", None)
        dist_color = np.asarray(coeffs, dtype=np.float64).reshape(-1) if coeffs is not None else np.zeros(5, dtype=np.float64)

        deadline = time.perf_counter() + float(timeout_s)
        attempts = 0
        last_color = None
        last_vis_push = 0.0
        left_ir = right_ir = tag_color = None
        while True:
            frames = self._hose_cam_pipeline.wait_for_frames()
            c_frame = frames.get_color_frame()
            ir1_frame = frames.get_infrared_frame(1)
            ir2_frame = frames.get_infrared_frame(2)
            if not c_frame or not ir1_frame or not ir2_frame:
                continue
            attempts += 1
            color_candidate = np.asanyarray(c_frame.get_data()).copy()
            last_color = color_candidate
            tag_color = find_target_tag(color_candidate, K_color, dist_color, tag_id=tag_id, tag_size_m=tag_size_m)
            if tag_color is not None:
                left_ir = np.asanyarray(ir1_frame.get_data()).copy()
                right_ir = np.asanyarray(ir2_frame.get_data()).copy()
                break
            now = time.perf_counter()
            if self.vis is not None and (now - last_vis_push) >= 0.5:
                last_vis_push = now
                preview = color_candidate.copy()
                cv2.putText(
                    preview,
                    f"Searching for AprilTag ID {tag_id} (frame {attempts})...",
                    (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 165, 255),
                    2,
                )
                h, w = preview.shape[:2]
                if w > 640:
                    preview = cv2.resize(preview, (640, int(round(h * 640.0 / w))), interpolation=cv2.INTER_AREA)
                self._update_seg_image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
            if now >= deadline:
                if self.vis is not None and last_color is not None:
                    preview = last_color.copy()
                    cv2.putText(
                        preview,
                        f"AprilTag ID {tag_id} NOT DETECTED ({attempts} frames)",
                        (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 0, 255),
                        2,
                    )
                    h, w = preview.shape[:2]
                    if w > 640:
                        preview = cv2.resize(preview, (640, int(round(h * 640.0 / w))), interpolation=cv2.INTER_AREA)
                    self._update_seg_image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
                raise RuntimeError(
                    f"AprilTag 36h11 ID {tag_id} was not detected within {timeout_s:.1f}s ({attempts} frame(s))."
                )

        # Match hose_collision.py exactly: FFS stereo depth aligned to 1280x720 color + splat hole fill
        ir_intr = self._hose_cam_ir_intrinsics
        ir_depth = ffs_depth_from_stereo(
            self.ffs_model, left_ir, right_ir, ir_intr, self._hose_cam_baseline_m
        )
        depth_m = align_depth_to_color(ir_depth, ir_intr, color_intr, self._hose_cam_ir_to_color_extr)
        depth_m = _fill_splat_holes(depth_m)
        return last_color, depth_m, color_intr, tag_color

    def capture_hose_camera_frame(self):
        """Capture color (1280x720) + Fast-FoundationStereo depth (m) from the secondary hose inspection camera."""
        if self.ffs_model is None:
            self.load_models()
        self._ensure_hose_camera_started()
        while self._hose_cam_pipeline.poll_for_frames():
            pass
        frames = self._hose_cam_pipeline.wait_for_frames()
        c_frame = frames.get_color_frame()
        ir1_frame = frames.get_infrared_frame(1)
        ir2_frame = frames.get_infrared_frame(2)
        if not c_frame or not ir1_frame or not ir2_frame:
            raise RuntimeError("Hose inspection RealSense camera failed to return color + stereo IR frames.")
        color_image = np.asanyarray(c_frame.get_data()).copy()
        left_ir = np.asanyarray(ir1_frame.get_data()).copy()
        right_ir = np.asanyarray(ir2_frame.get_data()).copy()
        ir_depth = ffs_depth_from_stereo(
            self.ffs_model, left_ir, right_ir, self._hose_cam_ir_intrinsics, self._hose_cam_baseline_m
        )
        depth_m = align_depth_to_color(
            ir_depth, self._hose_cam_ir_intrinsics, self._hose_cam_intrinsics, self._hose_cam_ir_to_color_extr
        )
        depth_m = _fill_splat_holes(depth_m)
        return color_image, depth_m, self._hose_cam_intrinsics

    def capture_stereo_frame(self):
        """Capture color + metric depth (m) from the persistent RealSense pipeline ('nvidia' or 'intel')."""
        self._ensure_camera_started()
        if self._rs_depth_source == "intel":
            self._set_state("intel-realsense-depth", "Capturing aligned RealSense depth...")
            aligned_frames = self._grab_fresh_frames(settle_frames=3)
            c_frame = aligned_frames.get_color_frame()
            d_frame = aligned_frames.get_depth_frame()
            if not c_frame or not d_frame:
                raise RuntimeError("RealSense camera failed to return aligned color + depth frames.")
            d_frame = self._rs_hole_filling_filter.process(self._rs_temporal_filter.process(d_frame))
            color_image = np.asanyarray(c_frame.get_data()).copy()
            depth_image = np.asanyarray(d_frame.get_data()).astype(np.float32) * self._rs_raw_depth_scale
            return color_image, depth_image, self._rs_intrinsics, 1.0

        frames = self._grab_fresh_frames(settle_frames=2)
        c_frame = frames.get_color_frame()
        ir1_frame, ir2_frame = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
        if not c_frame or not ir1_frame or not ir2_frame:
            raise RuntimeError("RealSense camera failed to return a complete color + stereo IR frame.")

        color_image = np.asanyarray(c_frame.get_data()).copy()
        left_ir = np.asanyarray(ir1_frame.get_data()).copy()
        right_ir = np.asanyarray(ir2_frame.get_data()).copy()
        self._set_state("fastfoundation-stereo", "Running stereo depth estimation...")
        ir_depth = ffs_depth_from_stereo(
            self.ffs_model, left_ir, right_ir, self._rs_ir_intrinsics, self._rs_baseline_m
        )
        depth_image = align_depth_to_color(
            ir_depth, self._rs_ir_intrinsics, self._rs_intrinsics, self._rs_ir_to_color_extr
        )
        return color_image, depth_image, self._rs_intrinsics, 1.0

    def capture_color_frame(self):
        """Capture a single fresh RGB color frame and its camera intrinsics from the persistent RealSense pipeline."""
        self._ensure_camera_started()
        frames = self._grab_fresh_frames(settle_frames=2)
        c_frame = frames.get_color_frame()
        if not c_frame:
            raise RuntimeError("RealSense camera failed to return a color frame.")
        return np.asanyarray(c_frame.get_data()).copy(), self._rs_intrinsics

    def pull_bin(self, part=None):
        """Detect the side AprilTag for the requested bin/part and return the hook latching pose in the TCP frame."""
        t0 = time.perf_counter()
        if self.camera_to_tcp is None:
            extrinsics_path = getattr(self.args, "extrinsics", None) or DEFAULT_EXTRINSICS
            self.camera_to_tcp = load_camera_to_tcp(extrinsics_path)

        self._set_state("pull_bin: capture", f"Capturing RGB frame (part={part or 'any'})...")
        t_capture = time.perf_counter()
        color_image, intrinsics = self.capture_color_frame()
        capture_ms = (time.perf_counter() - t_capture) * 1000.0

        self._set_state("pull_bin: apriltag", f"Detecting side AprilTag (part={part or 'any'})...")
        t_detect = time.perf_counter()
        latch_info = detect_bin_latch_pose(color_image, intrinsics, part_name=part)
        if latch_info is None:
            target_desc = f" for part '{part}'" if part else ""
            raise RuntimeError(f"Requested bin side AprilTag{target_desc} was not detected in the frame.")
        detect_ms = (time.perf_counter() - t_detect) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        latch_pose_tcp = self.camera_to_tcp @ latch_info["latch_pose_camera"]
        tag_pose_tcp = self.camera_to_tcp @ latch_info["tag_pose_camera"]
        bin_center_pose, bin_center_xyzrxryrz = compute_bin_center_pose_tcp(
            latch_info, self.camera_to_tcp
        )

        if self.vis is not None:
            def _vis_pull_bin():
                seg_rgb = render_segmentation_overlay(
                    color_image,
                    scene_geometry=latch_info,
                    intrinsics=intrinsics,
                    title=f"pull_bin: {latch_info['bin_name']} (tag {latch_info['side_tag_id']})",
                )
                self._update_seg_image(seg_rgb)
            self._submit_vis(_vis_pull_bin)
        self._set_state(
            "idle",
            f"pull_bin complete ({latch_info['bin_name']}, side_tag={latch_info['side_tag_id']}, {total_ms:.0f} ms)",
        )
        print(
            f"[Timing] pull_bin [ms] — capture: {capture_ms:.1f} | apriltag: {detect_ms:.1f} | total: {total_ms:.1f}",
            flush=True,
        )

        return {
            "status": "ok",
            "service": "pull_bin",
            "frame": "tcp",
            "part": latch_info.get("part") or part,
            "tag_id": latch_info["tag_id"],
            "side_tag_id": latch_info["side_tag_id"],
            "bin_name": latch_info["bin_name"],
            "bin_center_pose": bin_center_pose.tolist(),
            "bin_center_xyzrxryrz": bin_center_xyzrxryrz,
            "latch_pose": latch_pose_tcp.tolist(),
            "latch_xyzrxryrz": matrix_to_xyzrxryrz(latch_pose_tcp),
            "tag_pose": tag_pose_tcp.tolist(),
            "tag_xyzrxryrz": matrix_to_xyzrxryrz(tag_pose_tcp),
            "timing_ms": {
                "capture_color": round(capture_ms, 2),
                "apriltag_detect": round(detect_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def _format_bin_picking_response(
        self,
        *,
        part,
        scene_geometry,
        object_pcs,
        object_scores,
        object_masks,
        grasp_results,
        color_image,
        depth_image,
        filtered_depth,
        keep_mask,
        intrinsics,
        depth_scale,
        camera_to_planner,
        bin_collision_points,
        capture_ffs_ms,
        fastsam_ms,
        graspgenx_ms,
        total_ms,
        reused_cache=False,
        exhausted_cached_objects=False,
    ):
        """Extract top object grasps, trigger async Viser update, and build the bin-picking JSON response."""
        bin_center_pose, bin_center_xyzrxryrz = compute_bin_center_pose_tcp(
            scene_geometry, self.camera_to_tcp
        )

        selected_object_idx = None
        selected_fastsam_score = None
        best_grasp_pose = None
        best_grasp_xyzrxryrz = None
        best_grasp_score = None
        obb_pose = None
        obb_xyzrxryrzlwh = None
        ranked_grasps = []
        ranked_xyzrxryrz = []
        ranked_scores = []

        for idx, result in enumerate(grasp_results):
            grasps, scores = result[0], result[1]
            obb = result[3] if len(result) > 3 else None
            if len(grasps) > 0:
                selected_object_idx = idx
                selected_fastsam_score = float(object_scores[idx])
                neg_scores = -np.nan_to_num(scores, nan=-np.inf)
                tag_pose_cam = scene_geometry.get("tag_pose_camera") if isinstance(scene_geometry, dict) else None
                if tag_pose_cam is not None:
                    # Override confidence ordering: prefer grasp whose mounted camera is closest to AprilTag Y=0
                    y_dists = camera_y_dist_to_tag(grasps, self.camera_to_tcp, tag_pose_cam)
                    order = np.lexsort((neg_scores, y_dists))
                else:
                    order = np.argsort(neg_scores, kind="stable")
                tcp_grasps = transform_poses(grasps[order], self.camera_to_tcp)
                ranked_grasps = tcp_grasps.tolist()
                ranked_xyzrxryrz = [matrix_to_xyzrxryrz(pose) for pose in tcp_grasps]
                ranked_scores = scores[order].tolist()
                best_grasp_pose = ranked_grasps[0]
                best_grasp_xyzrxryrz = ranked_xyzrxryrz[0]
                best_grasp_score = float(ranked_scores[0])
                if obb is not None:
                    obb_pose_camera = np.eye(4, dtype=np.float64)
                    obb_pose_camera[:3, :3] = obb["R"]
                    obb_pose_camera[:3, 3] = obb["center"]
                    obb_pose_tcp = self.camera_to_tcp @ obb_pose_camera
                    obb_pose = obb_pose_tcp.tolist()
                    lwh = (2.0 * np.asarray(obb["half_extent"], dtype=np.float64)).tolist()
                    obb_xyzrxryrzlwh = matrix_to_xyzrxryrz(obb_pose_tcp) + lwh
                break

        if self.vis is not None:
            max_vis = int(getattr(self.args, "max_visualized_grasps", DEFAULT_MAX_VISUALIZED_GRASPS))
            display_depth = np.where(keep_mask, filtered_depth, depth_image)
            gripper_info = self.grasp_sampler.get_gripper_info()
            num_ranked = len(ranked_grasps)

            def _vis_bin_picking():
                self.vis.scene.reset()
                visualize_frame_and_grasps(
                    self.vis,
                    color_image,
                    display_depth,
                    intrinsics,
                    depth_scale,
                    camera_to_planner,
                    object_pcs,
                    grasp_results,
                    gripper_info,
                    max_vis,
                    bin_collision_points=bin_collision_points,
                    scene_geometry=scene_geometry,
                    camera_to_tcp=self.camera_to_tcp,
                )
                seg_rgb = render_segmentation_overlay(
                    color_image,
                    object_masks=object_masks,
                    object_scores=object_scores,
                    selected_idx=selected_object_idx,
                    scene_geometry=scene_geometry,
                    intrinsics=intrinsics,
                    title=f"bin-picking: {num_ranked} grasp(s) | obj={selected_object_idx}",
                )
                self._update_seg_image(seg_rgb)

            self._submit_vis(_vis_bin_picking)

        mode_tag = "bin-picking (cached next obj)" if reused_cache else "bin-picking"
        self._set_state(
            "idle",
            f"{mode_tag} done: {len(ranked_grasps)} grasp(s), obj={selected_object_idx} ({total_ms:.0f} ms)",
        )
        print(
            f"[Timing] {mode_tag} [ms] — capture: {capture_ffs_ms:.1f} | filter+fastsam: {fastsam_ms:.1f} | "
            f"graspgenx: {graspgenx_ms:.1f} | total: {total_ms:.1f}",
            flush=True,
        )

        return {
            "status": "ok",
            "service": "bin-picking",
            "scene_mode": "bin",
            "frame": "tcp",
            "part": scene_geometry.get("part", part),
            "tag_id": scene_geometry.get("tag_id"),
            "bin_name": scene_geometry.get("bin_name"),
            "reused_cache": bool(reused_cache),
            "exhausted_cached_objects": bool(exhausted_cached_objects),
            "bin_center_pose": bin_center_pose.tolist(),
            "bin_center_xyzrxryrz": bin_center_xyzrxryrz,
            "num_segmented_objects": len(object_pcs),
            "selected_object_index": selected_object_idx,
            "selected_object_fastsam_score": selected_fastsam_score,
            "obb_pose": obb_pose,
            "obb_xyzrxryrzlwh": obb_xyzrxryrzlwh,
            "num_grasps": len(ranked_grasps),
            "best_grasp_pose": best_grasp_pose,
            "best_grasp_xyzrxryrz": best_grasp_xyzrxryrz,
            "best_grasp_score": best_grasp_score,
            "grasps": ranked_grasps,
            "grasps_xyzrxryrz": ranked_xyzrxryrz,
            "grasp_scores": ranked_scores,
            "timing_ms": {
                "capture_and_ffs": round(capture_ffs_ms, 2),
                "fastsam_bin_filter": round(fastsam_ms, 2),
                "graspgenx": round(graspgenx_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def bin_picking(self, part=None, success=True):
        """Run bin-picking. When success=False, reuse the cached batch and collision-check the next untried object."""
        t0 = time.perf_counter()
        self.load_models()

        if not success:
            cache = self._bin_picking_cache
            part_matches = (
                cache is not None
                and (part is None or cache["requested_part"] == part or cache["scene_geometry"].get("part") == part)
            )
            if not part_matches or cache["batch_state"] is None:
                self._bin_picking_cache = None
                total_ms = (time.perf_counter() - t0) * 1000.0
                self._set_state("idle", f"bin-picking retry: no cached objects left ({total_ms:.0f} ms)")
                return {
                    "status": "ok",
                    "service": "bin-picking",
                    "scene_mode": "bin",
                    "frame": "tcp",
                    "part": part,
                    "tag_id": None,
                    "bin_name": None,
                    "reused_cache": True,
                    "exhausted_cached_objects": True,
                    "bin_center_pose": None,
                    "bin_center_xyzrxryrz": None,
                    "num_segmented_objects": 0,
                    "selected_object_index": None,
                    "selected_object_fastsam_score": None,
                    "obb_pose": None,
                    "obb_xyzrxryrzlwh": None,
                    "num_grasps": 0,
                    "best_grasp_pose": None,
                    "best_grasp_xyzrxryrz": None,
                    "best_grasp_score": None,
                    "grasps": [],
                    "grasps_xyzrxryrz": [],
                    "grasp_scores": [],
                    "timing_ms": {
                        "capture_and_ffs": 0.0,
                        "fastsam_bin_filter": 0.0,
                        "graspgenx": 0.0,
                        "total": round(total_ms, 2),
                    },
                }

            self._set_state("bin-picking: retry-next-object", "Checking collisions on next cached object...")
            t_coll = time.perf_counter()
            grasp_results = select_next_collision_free_object(cache["batch_state"], self.args)
            coll_ms = (time.perf_counter() - t_coll) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0
            exhausted = not any(len(r[0]) > 0 for r in grasp_results)
            if exhausted:
                self._bin_picking_cache = None

            return self._format_bin_picking_response(
                part=part,
                scene_geometry=cache["scene_geometry"],
                object_pcs=cache["object_pcs"],
                object_scores=cache["object_scores"],
                object_masks=cache["object_masks"],
                grasp_results=grasp_results,
                color_image=cache["color_image"],
                depth_image=cache["depth_image"],
                filtered_depth=cache["filtered_depth"],
                keep_mask=cache["keep_mask"],
                intrinsics=cache["intrinsics"],
                depth_scale=cache["depth_scale"],
                camera_to_planner=cache["camera_to_planner"],
                bin_collision_points=cache["bin_collision_points"],
                capture_ffs_ms=0.0,
                fastsam_ms=0.0,
                graspgenx_ms=coll_ms,
                total_ms=total_ms,
                reused_cache=True,
                exhausted_cached_objects=exhausted,
            )

        self._bin_picking_cache = None

        # 1. Capture stereo IR frame and predict Fast-FoundationStereo depth
        self._set_state("bin-picking: fastfoundation-stereo", f"Capturing stereo IR (part={part or 'any'})...")
        t_capture = time.perf_counter()
        color_image, depth_image, intrinsics, depth_scale = self.capture_stereo_frame()
        capture_ffs_ms = (time.perf_counter() - t_capture) * 1000.0

        # 2. Filter scene in bin mode (matching requested part if provided) and segment objects with FastSAM
        self._set_state("bin-picking: bin-filter", f"Detecting bin AprilTag (part={part or 'any'})...")
        t_sam = time.perf_counter()
        _, filtered_depth, keep_mask, scene_geometry = filter_scene_frame(
            color_image, depth_image, intrinsics, depth_scale, scene_mode="bin", part_name=part
        )
        if not isinstance(scene_geometry, dict) or not {"vertices_camera", "z_axis_camera"}.issubset(scene_geometry):
            target_desc = f" for part '{part}'" if part else ""
            raise RuntimeError(f"Requested bin AprilTag{target_desc} was not detected in the frame.")
        camera_to_planner = camera_to_planner_transform("bin", scene_geometry)

        self._set_state("bin-picking: fastsam", "Segmenting objects inside bin...")
        object_pcs, object_scores, object_masks = segment_frame_to_point_clouds(
            self.fastsam_model,
            color_image,
            filtered_depth,
            keep_mask,
            intrinsics,
            depth_scale,
            self.device,
            self.args.min_object_points,
        )
        object_pcs, object_scores, object_masks = filter_bin_background_objects(
            object_pcs,
            object_scores,
            object_masks,
            scene_geometry,
            keep_mask,
            camera_to_planner,
        )
        if getattr(self.args, "depth", "nvidia") == "nvidia":
            filtered_depth, object_pcs = lift_grounded_object_points(
                filtered_depth,
                object_pcs,
                object_masks,
                scene_geometry,
                intrinsics,
                depth_scale,
            )
        filtered_depth = project_unsegmented_to_bin_floor(
            filtered_depth,
            object_masks,
            scene_geometry,
            intrinsics,
            depth_scale,
            FLATTEN_HEIGHT
        )
        fastsam_ms = (time.perf_counter() - t_sam) * 1000.0

        if self.vis is not None:
            seg_rgb = render_segmentation_overlay(
                color_image,
                object_masks=object_masks,
                object_scores=object_scores,
                scene_geometry=scene_geometry,
                intrinsics=intrinsics,
                title=f"FastSAM: {len(object_pcs)} object(s)",
            )
            self._update_seg_image(seg_rgb)

        # 3. Sample synthetic bin points and estimate grasps (batched across objects, caching state for retries)
        self._set_state("bin-picking: graspgenx", f"Estimating grasps for {len(object_pcs)} object(s)...")
        t_grasp = time.perf_counter()
        bin_collision_points = (
            sample_bin_collision_points(scene_geometry, camera_to_planner, self.args.num_bin_points)
            if isinstance(scene_geometry, dict) and "faces" in scene_geometry
            else None
        )
        batch_holder = {}
        grasp_results = run_grasp_estimation(
            object_pcs,
            object_masks,
            filtered_depth,
            intrinsics,
            depth_scale,
            camera_to_planner,
            self.grasp_sampler,
            self.args,
            bin_collision_points=bin_collision_points,
            object_scores=object_scores,
            gripper_surface_points=self.gripper_surface_points,
            out_batch_state=batch_holder,
        )
        graspgenx_ms = (time.perf_counter() - t_grasp) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        if "batch_state" in batch_holder:
            self._bin_picking_cache = {
                "requested_part": part,
                "scene_geometry": scene_geometry,
                "object_pcs": object_pcs,
                "object_scores": object_scores,
                "object_masks": object_masks,
                "color_image": color_image,
                "depth_image": depth_image,
                "filtered_depth": filtered_depth,
                "keep_mask": keep_mask,
                "intrinsics": intrinsics,
                "depth_scale": depth_scale,
                "camera_to_planner": camera_to_planner,
                "bin_collision_points": bin_collision_points,
                "batch_state": batch_holder["batch_state"],
            }

        return self._format_bin_picking_response(
            part=part,
            scene_geometry=scene_geometry,
            object_pcs=object_pcs,
            object_scores=object_scores,
            object_masks=object_masks,
            grasp_results=grasp_results,
            color_image=color_image,
            depth_image=depth_image,
            filtered_depth=filtered_depth,
            keep_mask=keep_mask,
            intrinsics=intrinsics,
            depth_scale=depth_scale,
            camera_to_planner=camera_to_planner,
            bin_collision_points=bin_collision_points,
            capture_ffs_ms=capture_ffs_ms,
            fastsam_ms=fastsam_ms,
            graspgenx_ms=graspgenx_ms,
            total_ms=total_ms,
            reused_cache=False,
            exhausted_cached_objects=False,
        )

    def hose_picking(self, part=None):
        """Run the hose-picking pipeline (scene_mode='bin') with sequential GraspGenX collision checking."""
        t0 = time.perf_counter()
        self.load_models()

        # 1. Capture color + metric depth (fill sparse IR->color splatting holes for nvidia depth)
        self._set_state("hose-picking: capture", f"Capturing frame (part={part or 'any'})...")
        t_capture = time.perf_counter()
        color_image, depth_image, intrinsics, depth_scale = self.capture_stereo_frame()
        hose_depth = fill_depth_holes(depth_image, ksize=5)
        capture_ffs_ms = (time.perf_counter() - t_capture) * 1000.0

        # 2. Filter scene in bin mode (matching requested part if provided)
        self._set_state("hose-picking: bin-filter", f"Detecting bin AprilTag (part={part or 'any'})...")
        t_seg = time.perf_counter()
        _, filtered_depth, keep_mask, scene_geometry = filter_scene_frame(
            color_image, hose_depth, intrinsics, depth_scale, scene_mode="bin", part_name=part
        )
        if not isinstance(scene_geometry, dict) or not {"vertices_camera", "z_axis_camera"}.issubset(scene_geometry):
            target_desc = f" for part '{part}'" if part else ""
            raise RuntimeError(f"Requested bin AprilTag{target_desc} was not detected in the frame.")
        camera_to_planner = camera_to_planner_transform("bin", scene_geometry)

        # 3. Exclude bin rim, segment hoses, generate parallel-gripper grasps, and filter candidates
        self._set_state("hose-picking: hose-segmentation", "Segmenting hoses from depth...")
        rim_inset_m = float(getattr(self.args, "rim_inset", 0.02))
        hose_keep_mask = keep_mask & inset_bin_roi_mask(
            keep_mask.shape, intrinsics, scene_geometry, rim_inset_m=rim_inset_m
        )
        hose_diameter_m = float(getattr(self.args, "hose_diameter", 0.015))
        depth_jump_thresh = float(getattr(self.args, "depth_jump_thresh", 0.006))
        min_ridge_curvature_factor = float(getattr(self.args, "min_ridge_curvature_factor", 0.22))
        min_centerline_px = int(getattr(self.args, "min_centerline_px", 45))
        num_grasp_angles = int(getattr(self.args, "num_grasp_angles", 9))
        max_grasp_roll_deg = float(getattr(self.args, "max_grasp_roll_deg", 75.0))
        hose_grasp_z_offset = float(getattr(self.args, "hose_grasp_z_offset", 0.0))
        bin_wall_margin_m = float(getattr(self.args, "bin_wall_margin", 0.02))
        min_hose_length_m = float(getattr(self.args, "min_hose_length", 0.04))

        instances, _ = segment_hoses_from_depth(
            hose_depth,
            intrinsics,
            hose_diameter_m=hose_diameter_m,
            depth_jump_thresh=depth_jump_thresh,
            min_ridge_curvature_factor=min_ridge_curvature_factor,
            min_centerline_px=min_centerline_px,
            valid_mask=hose_keep_mask,
        )

        hose_poses = []
        for inst in instances:
            pose_info = estimate_hose_pose_3d(
                hose_depth, inst, intrinsics, hose_diameter_m=hose_diameter_m
            )
            if pose_info is not None:
                pose_info["mask"] = inst["mask"]
                pose_info["grasps"] = generate_hose_grasps(
                    pose_info,
                    num_angles=num_grasp_angles,
                    max_roll_deg=max_grasp_roll_deg,
                    z_offset_m=hose_grasp_z_offset,
                )
                hose_poses.append(pose_info)

        hose_poses = filter_hose_candidates(
            hose_poses,
            bin_geometry=scene_geometry,
            bin_wall_margin_m=bin_wall_margin_m,
            min_hose_length_m=min_hose_length_m,
        )
        # Order hoses by horizontal distance to bin center (most centered first)
        hose_poses = sort_hoses_by_center(
            hose_poses, bin_geometry=scene_geometry, camera_to_planner=camera_to_planner
        )
        hose_seg_ms = (time.perf_counter() - t_seg) * 1000.0

        # 4. Run GraspGenX collision check sequentially per hose center (most vertical first, stop at first valid)
        self._set_state("hose-picking: collision-check", "Checking hose grasps for collisions...")
        t_coll = time.perf_counter()
        bin_collision_points = (
            sample_bin_collision_points(scene_geometry, camera_to_planner, self.args.num_bin_points)
            if "faces" in scene_geometry
            else None
        )
        gripper = self.grasp_sampler.get_gripper_info()
        selected_rank, _ = run_sequential_hose_collision_check(
            hose_poses,
            scene_depth=filtered_depth,
            intrinsics=intrinsics,
            camera_to_planner=camera_to_planner,
            gripper=gripper,
            bin_collision_points=bin_collision_points,
            collision_threshold=self.args.collision_threshold,
            num_collision_samples=self.args.num_collision_samples,
            max_scene_points=self.args.max_scene_points,
            max_approach_angle_deg=self.args.max_approach_angle_deg,
        )
        coll_ms = (time.perf_counter() - t_coll) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        bin_center_pose, bin_center_xyzrxryrz = compute_bin_center_pose_tcp(
            scene_geometry, self.camera_to_tcp
        )

        ranked_grasps = []
        ranked_xyzrxryrz = []
        if selected_rank is not None:
            valid_grasps_cam = hose_poses[selected_rank]["valid_grasps"]
            tag_pose_cam = scene_geometry.get("tag_pose_camera") if isinstance(scene_geometry, dict) else None
            if len(valid_grasps_cam) > 1 and tag_pose_cam is not None:
                # Primary: most vertical approach (smallest planner Z); tie-breaker (e.g. 0/180-deg symmetric twins):
                # smallest |y| distance from mounted camera position to AprilTag local Y=0
                y_dists = camera_y_dist_to_tag(valid_grasps_cam, self.camera_to_tcp, tag_pose_cam)
                approach_z = np.einsum("j,kj->k", camera_to_planner[2, :3], valid_grasps_cam[:, :3, 2])
                order = np.lexsort((y_dists, np.round(approach_z, 5)))
                valid_grasps_cam = valid_grasps_cam[order]
                hose_poses[selected_rank]["valid_grasps"] = valid_grasps_cam
                if "valid_grasps_base" in hose_poses[selected_rank]:
                    hose_poses[selected_rank]["valid_grasps_base"] = hose_poses[selected_rank]["valid_grasps_base"][order]
            tcp_grasps = transform_poses(valid_grasps_cam, self.camera_to_tcp)
            ranked_grasps = tcp_grasps.tolist()
            ranked_xyzrxryrz = [matrix_to_xyzrxryrz(pose) for pose in tcp_grasps]

        best_grasp_pose = ranked_grasps[0] if ranked_grasps else None
        best_grasp_xyzrxryrz = ranked_xyzrxryrz[0] if ranked_xyzrxryrz else None

        if self.vis is not None:
            num_hoses = len(hose_poses)
            num_valid = len(ranked_grasps)

            def _vis_hose_picking():
                self.vis.scene.reset()
                valid_scene_mask = np.isfinite(hose_depth) & (hose_depth > 0)
                scene_pc = depth_mask_to_point_cloud(hose_depth, valid_scene_mask, intrinsics, depth_scale)
                scene_rgb = np.asarray(color_image)[valid_scene_mask][:, ::-1]
                visualize_pointcloud(
                    self.vis, "scene/unfiltered", scene_pc, scene_rgb, transform=camera_to_planner, size=0.0025
                )
                if bin_collision_points is not None and len(bin_collision_points) > 0:
                    visualize_pointcloud(
                        self.vis, "scene/synthetic_bin_points", np.asarray(bin_collision_points), [40, 170, 255], size=0.0015
                    )

                tool_tcp = getattr(gripper, "tool_tcp_transform", None)
                tcp_to_base = np.eye(4) if tool_tcp is None else np.linalg.inv(np.asarray(tool_tcp, dtype=np.float64))
                for rank, pose_info in enumerate(hose_poses):
                    for g_idx, g_pose in enumerate(pose_info.get("valid_grasps", [])):
                        grasp_base_planner = camera_to_planner @ g_pose @ tcp_to_base
                        is_best = (rank == selected_rank and g_idx == 0)
                        visualize_x_grasp(
                            self.vis,
                            f"hoses/{rank}/valid_{g_idx:03d}",
                            grasp_base_planner,
                            color=[0, 100, 255] if is_best else [0, 220, 120],
                            gripper_info=gripper,
                            linewidth=4.0 if is_best else 1.5,
                        )
                        if is_best and getattr(gripper, "collision_mesh", None) is not None:
                            visualize_mesh(
                                self.vis,
                                "hoses/selected_grasp_mesh",
                                gripper.collision_mesh,
                                color=[0, 100, 255],
                                transform=grasp_base_planner,
                            )
                    for r_idx, g_pose in enumerate(pose_info.get("rejected_grasps", [])):
                        grasp_base_planner = camera_to_planner @ g_pose @ tcp_to_base
                        visualize_x_grasp(
                            self.vis,
                            f"hoses/{rank}/rejected_{r_idx:03d}",
                            grasp_base_planner,
                            color=[255, 0, 0],
                            gripper_info=gripper,
                            linewidth=1.5,
                        )

                hose_masks = [h["mask"] for h in hose_poses if "mask" in h]
                seg_rgb = render_segmentation_overlay(
                    color_image,
                    object_masks=hose_masks,
                    selected_idx=selected_rank,
                    scene_geometry=scene_geometry,
                    intrinsics=intrinsics,
                    title=f"hose-picking: {num_hoses} hose(s), {num_valid} valid grasp(s)",
                )
                self._update_seg_image(seg_rgb)

            self._submit_vis(_vis_hose_picking)

        self._set_state(
            "idle",
            f"hose-picking done: {len(hose_poses)} hose(s), {len(ranked_grasps)} valid grasp(s) ({total_ms:.0f} ms)",
        )
        print(
            f"[Timing] hose-picking [ms] — capture: {capture_ffs_ms:.1f} | bin_filter+hose_seg: {hose_seg_ms:.1f} | "
            f"collision: {coll_ms:.1f} | total: {total_ms:.1f}",
            flush=True,
        )

        return {
            "status": "ok",
            "service": "hose-picking",
            "scene_mode": "bin",
            "frame": "tcp",
            "part": scene_geometry.get("part", part),
            "tag_id": scene_geometry.get("tag_id"),
            "bin_name": scene_geometry.get("bin_name"),
            "bin_center_pose": bin_center_pose.tolist(),
            "bin_center_xyzrxryrz": bin_center_xyzrxryrz,
            "num_segmented_hoses": len(hose_poses),
            "selected_hose_index": selected_rank,
            "num_grasps": len(ranked_grasps),
            "best_grasp_pose": best_grasp_pose,
            "best_grasp_xyzrxryrz": best_grasp_xyzrxryrz,
            "grasps": ranked_grasps,
            "grasps_xyzrxryrz": ranked_xyzrxryrz,
            "timing_ms": {
                "capture_and_ffs": round(capture_ffs_ms, 2),
                "bin_filter_and_hose_seg": round(hose_seg_ms, 2),
                "collision_check": round(coll_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def get_hose_cuboids(self):
        """Segment the held hose after hose_picking and return collision cuboids in the blade AprilTag frame."""
        t0 = time.perf_counter()
        tag_id = int(getattr(self.args, "hose_tag_id", DEFAULT_HOSE_TAG_ID))
        tag_size_m = float(getattr(self.args, "hose_tag_size", DEFAULT_HOSE_TAG_SIZE_M))
        depth_window_m = float(getattr(self.args, "hose_depth_window", 0.30))
        max_dist_from_tag_m = float(getattr(self.args, "hose_max_dist_from_tag", 0.30))
        max_y_tag_m = float(getattr(self.args, "hose_max_y_tag", 0.02))
        gripper_width_x_m = float(getattr(self.args, "hose_gripper_width_x", 0.10))
        cluster_radius_m = float(getattr(self.args, "hose_cluster_radius", 0.045))
        cuboid_size_m = float(getattr(self.args, "hose_cuboid_size", 0.025))
        max_held_voxels = int(getattr(self.args, "hose_max_held_voxels", DEFAULT_HOSE_MAX_HELD_VOXELS))
        entanglement_voxel_m = float(
            getattr(self.args, "hose_entanglement_voxel_size", DEFAULT_HOSE_ENTANGLEMENT_VOXEL_M)
        )
        min_points_per_voxel = int(
            getattr(self.args, "hose_min_points_per_voxel", DEFAULT_HOSE_MIN_POINTS_PER_VOXEL)
        )
        min_voxel_neighbors = int(
            getattr(self.args, "hose_min_voxel_neighbors", DEFAULT_HOSE_MIN_VOXEL_NEIGHBORS)
        )

        # 1. Wait until the blade AprilTag is detected on the hose inspection camera
        tag_timeout_s = float(getattr(self.args, "hose_tag_timeout", 10.0))
        self._set_state("get_hose_cuboids: capture", f"Waiting for blade AprilTag ID {tag_id}...")
        t_cap = time.perf_counter()
        if "capture_hose_camera_frame" not in self.__dict__:
            color_image, depth_m, intrinsics, tag = self.capture_hose_camera_frame_with_tag(
                tag_id=tag_id, tag_size_m=tag_size_m, timeout_s=tag_timeout_s
            )
            K = np.array(
                [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            coeffs = getattr(intrinsics, "coeffs", None)
            dist = np.asarray(coeffs, dtype=np.float64).reshape(-1) if coeffs is not None else np.zeros(5, dtype=np.float64)
        else:
            deadline = t_cap + tag_timeout_s
            tag = None
            attempts = 0
            while True:
                attempts += 1
                color_image, depth_m, intrinsics = self.capture_hose_camera_frame()
                K = np.array(
                    [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                coeffs = getattr(intrinsics, "coeffs", None)
                dist = np.asarray(coeffs, dtype=np.float64).reshape(-1) if coeffs is not None else np.zeros(5, dtype=np.float64)
                tag = find_target_tag(color_image, K, dist, tag_id=tag_id, tag_size_m=tag_size_m)
                if tag is not None:
                    break
                if time.perf_counter() >= deadline:
                    raise RuntimeError(
                        f"AprilTag 36h11 ID {tag_id} was not detected within {tag_timeout_s:.1f}s ({attempts} frame(s))."
                    )
        capture_ms = (time.perf_counter() - t_cap) * 1000.0

        # 2. Segment held hose and generate collision cuboids
        self._set_state("get_hose_cuboids: segment", "Segmenting held hose and generating cuboids...")
        t_seg = time.perf_counter()

        held_mask, held_pts_cam, held_pts_tag = segment_held_object(
            depth_m,
            intrinsics,
            tag,
            depth_window_m=depth_window_m,
            max_dist_from_tag_m=max_dist_from_tag_m,
            max_y_tag_m=max_y_tag_m,
            gripper_width_x_m=gripper_width_x_m,
            cluster_radius_m=cluster_radius_m,
            min_points_per_voxel=min_points_per_voxel,
            min_voxel_neighbors=min_voxel_neighbors,
        )
        num_held_points = int(len(held_pts_tag))
        num_held_voxels = count_occupied_voxels(held_pts_tag, voxel_size_m=entanglement_voxel_m)
        entangled = num_held_voxels > max_held_voxels
        accepted = not entangled
        cuboids = (
            []
            if entangled
            else generate_hose_cuboids(
                held_pts_cam,
                held_pts_tag,
                tag["pose_camera"],
                cuboid_size_m=cuboid_size_m,
            )
        )
        seg_ms = (time.perf_counter() - t_seg) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        formatted_cuboids = []
        for cuboid in cuboids:
            length, width, depth = (float(s) for s in cuboid["size"])
            pose_tag = np.eye(4, dtype=np.float64)
            pose_tag[:3, 3] = np.asarray(cuboid["center_tag"], dtype=np.float64)
            pose_tcp = HOSE_TAG_TO_TCP @ pose_tag
            formatted_cuboids.append(
                {
                    "label": cuboid["label"],
                    "length": length,
                    "width": width,
                    "depth": depth,
                    "xyzrxryrz": matrix_to_xyzrxryrz(pose_tcp),
                }
            )

        if self.vis is not None:
            def _vis_hose_cuboids():
                self.vis.scene.reset()
                gripper_mask, _, gripper_pts_tag = compute_gripper_exclusion_mask(
                    depth_m,
                    intrinsics,
                    tag,
                    max_y_tag_m=max_y_tag_m,
                    gripper_width_x_m=gripper_width_x_m,
                    max_dist_from_tag_m=max_dist_from_tag_m,
                    min_points_per_voxel=min_points_per_voxel,
                    min_voxel_neighbors=min_voxel_neighbors,
                )
                if len(gripper_pts_tag) > 0:
                    visualize_pointcloud(
                        self.vis,
                        "hose_cuboids/gripper_exclusion",
                        gripper_pts_tag,
                        [220, 60, 60],
                        size=0.0025,
                    )
                if len(held_pts_tag) > 0:
                    visualize_pointcloud(
                        self.vis,
                        "hose_cuboids/held_points",
                        held_pts_tag,
                        [255, 160, 0] if entangled else [0, 255, 100],
                        size=0.0025,
                    )
                cuboid_rgb = ((255, 165, 0), (255, 255, 0), (255, 0, 255))
                for c_idx, (cuboid, col) in enumerate(zip(cuboids, cuboid_rgb)):
                    box_mesh = trimesh.creation.box(extents=cuboid["size"])
                    pose_tag = np.eye(4, dtype=np.float64)
                    pose_tag[:3, 3] = np.asarray(cuboid["center_tag"], dtype=np.float64)
                    visualize_mesh(
                        self.vis,
                        f"hose_cuboids/cuboid_{c_idx}",
                        box_mesh,
                        color=list(col),
                        transform=pose_tag,
                    )

                preview = np.asarray(color_image, dtype=np.uint8).copy()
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
                cv2.drawFrameAxes(preview, K, dist, tag["rvec"], tag["tvec"], tag_size_m * 0.75, 2)
                status_label = "ENTANGLED (REJECTED)" if entangled else f"{len(formatted_cuboids)} cuboid(s)"
                cv2.putText(
                    preview,
                    f"get_hose_cuboids: {status_label}, {num_held_voxels}/{max_held_voxels} vox",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 60, 255) if entangled else (255, 255, 255),
                    2,
                )
                h, w = preview.shape[:2]
                if w > 640:
                    scale = 640.0 / float(w)
                    preview = cv2.resize(preview, (640, int(round(h * scale))), interpolation=cv2.INTER_AREA)
                self._update_seg_image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))

            self._submit_vis(_vis_hose_cuboids)

        self._set_state(
            "idle",
            f"get_hose_cuboids done: {'REJECTED (entangled)' if entangled else 'ACCEPTED'}, "
            f"{len(formatted_cuboids)} cuboid(s), {num_held_voxels} voxels ({total_ms:.0f} ms)",
        )
        print(
            f"[Timing] get_hose_cuboids [ms] — capture: {capture_ms:.1f} | seg+cuboids: {seg_ms:.1f} | "
            f"total: {total_ms:.1f} | accepted={accepted} ({num_held_voxels}/{max_held_voxels} voxels, {num_held_points} pts)",
            flush=True,
        )

        return {
            "status": "ok",
            "service": "get_hose_cuboids",
            "accepted": accepted,
            "cuboids": formatted_cuboids,
            "timing_ms": {
                "capture": round(capture_ms, 2),
                "segment_and_cuboids": round(seg_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def handle_request(self, request):
        """Dispatch an incoming JSON request dictionary to the requested perception service."""
        part = None
        success = True
        if isinstance(request, str):
            service = request.strip().lower()
        elif isinstance(request, dict):
            service = str(request.get("service") or request.get("command") or request.get("action") or "").strip().lower()
            raw_part = request.get("part") or request.get("part_name")
            if raw_part is not None and str(raw_part).strip():
                part = str(raw_part).strip()
            if "success" in request and request["success"] is not None:
                raw_success = request["success"]
                if isinstance(raw_success, bool):
                    success = raw_success
                elif isinstance(raw_success, str):
                    success = raw_success.strip().lower() not in ("false", "0", "no")
                else:
                    success = bool(raw_success)
        else:
            return {"status": "error", "message": f"Invalid request format: {type(request).__name__}"}

        if service in ("bin-picking", "bin_picking", "binpicking"):
            return self.bin_picking(part=part, success=success)
        if service in ("hose-picking", "hose_picking", "hosepicking"):
            return self.hose_picking(part=part)
        if service in ("get_hose_cuboids", "get-hose-cuboids", "gethosecuboids"):
            return self.get_hose_cuboids()
        if service in ("pull_bin", "pull-bin", "pullbin"):
            return self.pull_bin(part=part)

        return {"status": "error", "message": f"Unknown service: '{service}'"}

    def serve_forever(self):
        """Start the ZMQ REP listener loop and serve incoming JSON requests."""
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REP)
        bind_addr = f"tcp://{self.args.host}:{self.args.port}"
        sock.bind(bind_addr)
        print(f"Perception ZMQ listener bound to {bind_addr}. Waiting for requests...")

        try:
            while True:
                request = sock.recv_json()
                print(f"Received request: {request}")
                try:
                    response = self.handle_request(request)
                except Exception as exc:
                    self._set_state("error", str(exc))
                    response = {"status": "error", "message": str(exc)}
                sock.send_json(response)
        except KeyboardInterrupt:
            print("\nShutting down Perception ZMQ listener.")
        finally:
            self.close_camera()
            self._vis_executor.shutdown(wait=False)
            sock.close()
# endregion

def parse_args():
    """Parse CLI arguments for the perception ZMQ listener."""
    parser = argparse.ArgumentParser(description="Perception pipeline ZMQ listener service.")

    # ZMQ Server Configuration
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ bind host address.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ bind port.")

    # Model Paths & Configuration
    parser.add_argument("--serial", type=str, default="233522074894", help="Intel RealSense camera serial number.")
    parser.add_argument("--hose-camera-serial", type=str, default="337322073853", help="Secondary RealSense camera serial for get_hose_cuboids.")
    parser.add_argument("--hose-tag-id", type=int, default=DEFAULT_HOSE_TAG_ID, help=f"Blade AprilTag 36h11 ID for get_hose_cuboids (default: {DEFAULT_HOSE_TAG_ID}).")
    parser.add_argument("--hose-tag-size", type=float, default=DEFAULT_HOSE_TAG_SIZE_M, help="Blade AprilTag size in meters for get_hose_cuboids (default: 0.020).")
    parser.add_argument("--hose-depth-window", type=float, default=0.30, help="Depth window (m) around blade AprilTag for held hose segmentation.")
    parser.add_argument("--hose-max-dist-from-tag", type=float, default=0.30, help="Trim 3D points further than this distance (m) from the blade AprilTag (default: 0.30).")
    parser.add_argument("--hose-max-y-tag", type=float, default=0.02, help="Lower Y edge (m) of the gripper exclusion rectangle above blade AprilTag.")
    parser.add_argument("--hose-gripper-width-x", type=float, default=0.10, help="X width (m) of the gripper exclusion rectangle above blade AprilTag (default: 0.10).")
    parser.add_argument("--hose-cluster-radius", type=float, default=0.045, help="3D region-growing radius (m) linking self-occluded hose segments (default: 0.045).")
    parser.add_argument("--hose-cuboid-size", type=float, default=0.025, help="Side length (m) of each hose collision cuboid.")
    parser.add_argument("--hose-max-held-voxels", type=int, default=DEFAULT_HOSE_MAX_HELD_VOXELS, help=f"Reject pick as entangled if occupied 3D voxels exceed this count (default: {DEFAULT_HOSE_MAX_HELD_VOXELS}).")
    parser.add_argument("--hose-entanglement-voxel-size", type=float, default=DEFAULT_HOSE_ENTANGLEMENT_VOXEL_M, help="3D voxel size (m) for hose entanglement voxel counting (default: 0.005).")
    parser.add_argument("--hose-min-points-per-voxel", type=int, default=DEFAULT_HOSE_MIN_POINTS_PER_VOXEL, help=f"Min 3D points per 5mm voxel to reject flying-pixel noise (default: {DEFAULT_HOSE_MIN_POINTS_PER_VOXEL}).")
    parser.add_argument("--hose-min-voxel-neighbors", type=int, default=DEFAULT_HOSE_MIN_VOXEL_NEIGHBORS, help=f"Min neighboring dense voxels to keep a voxel (default: {DEFAULT_HOSE_MIN_VOXEL_NEIGHBORS}).")
    parser.add_argument("--hose-tag-timeout", type=float, default=10.0, help="Max seconds to wait for blade AprilTag detection in get_hose_cuboids (default: 10.0).")
    parser.add_argument("--fastsam-model", default=FASTSAM_DEFAULT_MODEL, help="FastSAM checkpoint path.")
    parser.add_argument("--depth", choices=("nvidia", "intel"), default="nvidia", help="Depth source: 'nvidia' (Fast-FoundationStereo) or 'intel' (RealSense native depth).")
    parser.add_argument("--ffs-model", type=Path, default=None, help="Optional local ONNX path for Fast-FoundationStereo.")
    parser.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSICS, help="YAML containing the camera-to-TCP transform.")
    parser.add_argument("--emitter", action=argparse.BooleanOptionalAction, default=False, help="Enable RealSense IR emitter.")
    parser.add_argument("--hose-diameter", type=float, default=0.015, help="Known hose diameter (m) for hose-picking.")
    parser.add_argument("--depth-jump-thresh", type=float, default=0.006, help="Sobel depth gradient threshold (m/px) for hose-picking.")
    parser.add_argument("--min-ridge-curvature-factor", type=float, default=0.22, help="Min mean curvature factor for hose-picking.")
    parser.add_argument("--min-centerline-px", type=int, default=45, help="Minimum thinned centerline length (px) for hose-picking.")
    parser.add_argument("--rim-inset", type=float, default=0.02, help="Inward inset (m) from the bin rim for hose-picking.")
    parser.add_argument("--bin-wall-margin", type=float, default=0.02, help="3D margin (m) around synthetic bin walls/floor to discard hose candidates.")
    parser.add_argument("--min-hose-length", type=float, default=0.04, help="Minimum 3D OBB longest extent (m) for a valid hose segment.")
    parser.add_argument("--num-grasp-angles", type=int, default=9, help="Number of rotated parallel-gripper grasp angles per hose center.")
    parser.add_argument("--max-grasp-roll-deg", type=float, default=75.0, help="Max roll angle (deg) around each hose centerline.")
    parser.add_argument("--hose-grasp-z-offset", type=float, default=-0.005, help="Offset (m) along each hose grasp's local +Z approach axis (negative pulls back for a shallower bite).")
    parser.add_argument("--gripper-name", default="robotiq_hande_ext", help="Gripper asset name.")
    parser.add_argument("--checkpoints", type=Path, default=None, help="GraspGenX checkpoint root directory.")
    parser.add_argument("--gen-pth", default=None, help="Generator checkpoint filename.")
    parser.add_argument("--dis-pth", default=None, help="Discriminator checkpoint filename.")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets", help="Assets root path.")

    # GraspGenX Planner & Collision Parameters
    parser.add_argument("--planner", choices=("diffusion", "graspmoe"), default="graspmoe")
    parser.add_argument("--grasp-threshold", type=float, default=DEFAULT_GRASP_THRESHOLD)
    parser.add_argument("--num-grasps", type=int, default=DEFAULT_NUM_GRASPS)
    parser.add_argument("--topk-num-grasps", type=int, default=-1)
    parser.add_argument("--moe-num-yaws", type=int, default=36)
    parser.add_argument("--moe-z-offsets-cm", default="-3,-2")
    parser.add_argument("--moe-outlier-threshold", type=float, default=0.014)
    parser.add_argument("--moe-obb-mode", choices=("advanced", "pca"), default="advanced")
    parser.add_argument("--moe-skip-obb-rule", choices=("auto", "never"), default="never")
    parser.add_argument("--moe-obb-density", choices=("sparse", "dense", "dense-topandside"), default="sparse")
    parser.add_argument("--moe-obb-position-spacing-cm", type=float, default=2.0)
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
    parser.add_argument("--collision-threshold", type=float, default=DEFAULT_COLLISION_THRESHOLD_M)
    parser.add_argument("--num-collision-samples", type=int, default=DEFAULT_NUM_COLLISION_SAMPLES)
    parser.add_argument("--max-scene-points", type=int, default=DEFAULT_MAX_SCENE_POINTS)
    parser.add_argument("--num-bin-points", type=int, default=DEFAULT_NUM_BIN_POINTS)
    parser.add_argument("--min-object-points", type=int, default=MIN_OBJECT_POINTS)
    parser.add_argument("--tensorrt", action="store_true")
    parser.add_argument("--tensorrt-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--viser-port", type=int, default=DEFAULT_VISER_PORT, help="Viser live monitor port (default: 8085).")
    parser.add_argument("--max-visualized-grasps", type=int, default=DEFAULT_MAX_VISUALIZED_GRASPS, help="Max top grasps to render per object in Viser.")
    parser.add_argument("--no-visualization", action="store_true", help="Disable the Viser live monitor server.")

    return parser.parse_args()

def main():
    args = parse_args()
    service = PerceptionService(args)
    service.init_visualizer()
    print("Running startup warm-up...")
    service.warmup()
    service.serve_forever()


if __name__ == "__main__":
    main()
