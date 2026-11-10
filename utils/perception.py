import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pyrealsense2 as rs
import torch
from ultralytics import FastSAM
import zmq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from realsense_demo import (
    DEFAULT_COLLISION_THRESHOLD_M,
    DEFAULT_GRASP_THRESHOLD,
    DEFAULT_MAX_SCENE_POINTS,
    DEFAULT_NUM_BIN_POINTS,
    DEFAULT_NUM_COLLISION_SAMPLES,
    DEFAULT_NUM_GRASPS,
    FASTSAM_DEFAULT_MODEL,
    MIN_OBJECT_POINTS,
    camera_to_planner_transform,
    create_grasp_sampler,
    depth_mask_to_point_cloud,
    filter_scene_frame,
    run_grasp_estimation,
    sample_bin_collision_points,
    segment_frame_to_point_clouds,
)
from utils.scene_filters import FastFoundationStereo, ffs_depth_from_stereo

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5556
DUMMY_WIDTH = 640
DUMMY_HEIGHT = 480
DUMMY_BASELINE_M = 0.05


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
        self.warmed_up = False

    def load_models(self):
        """Load FastSAM, Fast-FoundationStereo, and GraspGenX models if not already loaded."""
        if self.fastsam_model is None:
            fastsam_path = Path(self.args.fastsam_model)
            if not fastsam_path.is_absolute() and (REPO_ROOT / fastsam_path).exists():
                fastsam_path = REPO_ROOT / fastsam_path
            print(f"Loading FastSAM ({fastsam_path}) on {self.device}...")
            self.fastsam_model = FastSAM(str(fastsam_path))

        if self.ffs_model is None:
            print("Loading Fast-FoundationStereo...")
            self.ffs_model = FastFoundationStereo(onnx_path=self.args.ffs_model, warmup=False)

        if self.grasp_sampler is None:
            print("Loading GraspGenX...")
            self.grasp_sampler = create_grasp_sampler(self.args)

    def warmup(self):
        """Warm up Fast-FoundationStereo, table filtering + FastSAM, and GraspGenX in table mode."""
        t0 = time.perf_counter()
        self.load_models()

        color_image, left_ir, right_ir, depth_image, intrinsics, depth_scale, baseline_m = (
            make_dummy_warmup_inputs()
        )

        # 1. Warm up Fast-FoundationStereo
        t_ffs = time.perf_counter()
        ffs_depth = ffs_depth_from_stereo(self.ffs_model, left_ir, right_ir, intrinsics, baseline_m)
        ffs_ms = (time.perf_counter() - t_ffs) * 1000.0

        # 2. Warm up table filter + FastSAM segmentation from scene_filters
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
        )
        graspgenx_ms = (time.perf_counter() - t_grasp) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        self.warmed_up = True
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

    def capture_stereo_frame(self):
        """Capture a stereo IR pair from RealSense and predict metric depth with Fast-FoundationStereo."""
        pipeline, config = rs.pipeline(), rs.config()
        config.enable_stream(rs.stream.infrared, 1, 1280, 720, rs.format.y8, 15)
        config.enable_stream(rs.stream.infrared, 2, 1280, 720, rs.format.y8, 15)

        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if getattr(self.args, "emitter", True) else 0.0)

        ir1_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        intrinsics = ir1_profile.get_intrinsics()
        baseline_m = abs(ir1_profile.get_extrinsics_to(ir2_profile).translation[0])
        depth_scale = 1.0

        try:
            for _ in range(30):
                pipeline.wait_for_frames()

            frames = pipeline.wait_for_frames()
            ir1_frame, ir2_frame = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
            if not ir1_frame or not ir2_frame:
                raise RuntimeError("RealSense camera failed to return a complete stereo IR frame.")

            left_ir = np.asanyarray(ir1_frame.get_data()).copy()
            right_ir = np.asanyarray(ir2_frame.get_data()).copy()
            color_image = np.repeat(left_ir[:, :, None], 3, axis=2)
            depth_image = ffs_depth_from_stereo(self.ffs_model, left_ir, right_ir, intrinsics, baseline_m)
        finally:
            pipeline.stop()

        return color_image, depth_image, intrinsics, depth_scale

    def bin_picking(self):
        """Run the bin-picking perception pipeline (scene_mode='bin') and return grasps for the top FastSAM object."""
        t0 = time.perf_counter()
        self.load_models()

        # 1. Capture stereo IR frame and predict Fast-FoundationStereo depth
        t_capture = time.perf_counter()
        color_image, depth_image, intrinsics, depth_scale = self.capture_stereo_frame()
        capture_ffs_ms = (time.perf_counter() - t_capture) * 1000.0

        # 2. Filter scene in bin mode and segment objects with FastSAM
        t_sam = time.perf_counter()
        _, filtered_depth, keep_mask, scene_geometry = filter_scene_frame(
            color_image, depth_image, intrinsics, depth_scale, scene_mode="bin"
        )
        camera_to_planner = camera_to_planner_transform("bin", scene_geometry)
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

        # 3. Sample synthetic bin points and estimate grasps (highest-confidence object with fallback)
        t_grasp = time.perf_counter()
        bin_collision_points = (
            sample_bin_collision_points(scene_geometry, camera_to_planner, self.args.num_bin_points)
            if isinstance(scene_geometry, dict) and "faces" in scene_geometry
            else None
        )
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
        )
        graspgenx_ms = (time.perf_counter() - t_grasp) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        selected_object_idx = None
        selected_fastsam_score = None
        best_grasp_pose = None
        best_grasp_score = None
        ranked_grasps = []
        ranked_scores = []

        for idx, (grasps, scores, _, _) in enumerate(grasp_results):
            if len(grasps) > 0:
                selected_object_idx = idx
                selected_fastsam_score = float(object_scores[idx])
                order = np.argsort(np.nan_to_num(scores, nan=-np.inf))[::-1]
                ranked_grasps = grasps[order].tolist()
                ranked_scores = scores[order].tolist()
                best_grasp_pose = ranked_grasps[0]
                best_grasp_score = float(ranked_scores[0])
                break

        return {
            "status": "ok",
            "service": "bin-picking",
            "scene_mode": "bin",
            "num_segmented_objects": len(object_pcs),
            "selected_object_index": selected_object_idx,
            "selected_object_fastsam_score": selected_fastsam_score,
            "num_grasps": len(ranked_grasps),
            "best_grasp_pose_camera": best_grasp_pose,
            "best_grasp_score": best_grasp_score,
            "grasps_camera": ranked_grasps,
            "grasp_scores": ranked_scores,
            "timing_ms": {
                "capture_and_ffs": round(capture_ffs_ms, 2),
                "fastsam_bin_filter": round(fastsam_ms, 2),
                "graspgenx": round(graspgenx_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    def handle_request(self, request):
        """Dispatch an incoming JSON request dictionary to the requested perception service."""
        if isinstance(request, str):
            service = request.strip().lower()
        elif isinstance(request, dict):
            service = str(request.get("service") or request.get("command") or request.get("action") or "").strip().lower()
        else:
            return {"status": "error", "message": f"Invalid request format: {type(request).__name__}"}

        if service in ("warm-up", "warmup", "warm_up"):
            return self.warmup()
        if service in ("bin-picking", "bin_picking", "binpicking"):
            return self.bin_picking()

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
                    response = {"status": "error", "message": str(exc)}
                sock.send_json(response)
        except KeyboardInterrupt:
            print("\nShutting down Perception ZMQ listener.")
        finally:
            sock.close()
# endregion


def parse_args():
    """Parse CLI arguments for the perception ZMQ listener."""
    parser = argparse.ArgumentParser(description="Perception pipeline ZMQ listener service.")

    # ZMQ Server Configuration
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ bind host address.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ bind port.")
    parser.add_argument("--warmup-on-start", action="store_true", help="Run warm-up immediately on startup.")

    # Model Paths & Configuration
    parser.add_argument("--fastsam-model", default=FASTSAM_DEFAULT_MODEL, help="FastSAM checkpoint path.")
    parser.add_argument("--ffs-model", type=Path, default=None, help="Optional local ONNX path for Fast-FoundationStereo.")
    parser.add_argument("--emitter", action=argparse.BooleanOptionalAction, default=True, help="Enable RealSense IR emitter.")
    parser.add_argument("--gripper-name", default="robotiq_hande", help="Gripper asset name.")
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
    parser.add_argument("--moe-z-offsets-cm", default="-2,0")
    parser.add_argument("--moe-outlier-threshold", type=float, default=0.014)
    parser.add_argument("--moe-obb-mode", choices=("advanced", "pca"), default="advanced")
    parser.add_argument("--moe-skip-obb-rule", choices=("auto", "never"), default="auto")
    parser.add_argument("--moe-obb-density", choices=("sparse", "dense", "dense-topandside"), default="dense-topandside")
    parser.add_argument("--moe-obb-position-spacing-cm", type=float, default=1.0)
    parser.add_argument("--collision-threshold", type=float, default=DEFAULT_COLLISION_THRESHOLD_M)
    parser.add_argument("--num-collision-samples", type=int, default=DEFAULT_NUM_COLLISION_SAMPLES)
    parser.add_argument("--max-scene-points", type=int, default=DEFAULT_MAX_SCENE_POINTS)
    parser.add_argument("--num-bin-points", type=int, default=DEFAULT_NUM_BIN_POINTS)
    parser.add_argument("--min-object-points", type=int, default=MIN_OBJECT_POINTS)
    parser.add_argument("--tensorrt", action="store_true")
    parser.add_argument("--tensorrt-precision", choices=("fp32", "fp16"), default="fp32")

    return parser.parse_args()


def main():
    args = parse_args()
    service = PerceptionService(args)
    if args.warmup_on_start:
        print("Running initial warm-up...")
        result = service.warmup()
        print(f"Warm-up complete: {result}")
    service.serve_forever()


if __name__ == "__main__":
    main()
