"""Compare RealSense native depth against Fast-FoundationStereo depth in viser.

Captures one synchronized frameset (depth + left/right infrared) from an Intel
RealSense D400 camera, then builds two point clouds in the left-IR camera frame:

1. RealSense: ``rs.pointcloud`` computed from the on-device stereo depth.
2. Fast-FoundationStereo: depth predicted on the GPU (ONNX Runtime CUDA) from
   the rectified IR pair, via ``perception.scene_filters.ffs_point_cloud``.

Both clouds are shown in a viser server; use the GUI to toggle them, change the
point size, or recapture a new frame.
"""

import argparse
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pyrealsense2 as rs
import viser

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perception.scene_filters import FastFoundationStereo, ffs_point_cloud

REALSENSE_COLOR = (66, 135, 245)  # blue
FFS_COLOR = (245, 120, 66)  # orange


# region RealSense
class RealSenseStereoCamera:
    """RealSense D400 streaming depth + left/right IR at the same resolution."""

    def __init__(self, width: int, height: int, fps: int, emitter: bool):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 10)
        config.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 10)
        config.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 10)
        profile = self.pipeline.start(config)

        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)

        ir1 = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2 = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        # On D400 cameras the depth stream is expressed in the left IR (IR1) frame,
        # so both point clouds end up in the same coordinate frame.
        self.intrinsics = ir1.get_intrinsics()
        self.baseline_m = abs(ir1.get_extrinsics_to(ir2).translation[0])
        self.pc = rs.pointcloud()

        print(f"Camera: {device.get_info(rs.camera_info.name)}")
        print(
            f"IR intrinsics ({self.intrinsics.width}x{self.intrinsics.height}): "
            f"fx={self.intrinsics.fx:.2f} fy={self.intrinsics.fy:.2f} "
            f"ppx={self.intrinsics.ppx:.2f} ppy={self.intrinsics.ppy:.2f}"
        )
        print(f"Stereo baseline: {self.baseline_m * 1000.0:.2f} mm")
        print(f"IR emitter: {'ON' if emitter else 'OFF'}")

    def capture(self, warmup_frames: int = 30):
        """Grab one frameset after letting auto-exposure settle.

        Returns (left_ir, right_ir, realsense_points (H*W, 3)).
        """
        for _ in range(warmup_frames):
            self.pipeline.wait_for_frames()
        frames = self.pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        left_ir = np.asanyarray(frames.get_infrared_frame(1).get_data()).copy()
        right_ir = np.asanyarray(frames.get_infrared_frame(2).get_data()).copy()

        points = self.pc.calculate(depth_frame)
        vertices = (
            np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3).copy()
        )
        return left_ir, right_ir, vertices

    def stop(self):
        self.pipeline.stop()


# endregion


def crop_by_depth(points, colors, z_min, z_max):
    keep = (points[:, 2] > z_min) & (points[:, 2] < z_max)
    return points[keep], colors[keep]


def compute_point_clouds(camera, model, z_min, z_max):
    """Capture a frame and return both point clouds (points, colors) in the IR1 frame."""
    left_ir, right_ir, rs_vertices = camera.capture()
    gray_colors = np.repeat(left_ir.reshape(-1, 1), 3, axis=1)

    # RealSense native point cloud (rs.pointcloud); invalid pixels have z == 0.
    rs_points, rs_colors = crop_by_depth(rs_vertices, gray_colors, z_min, z_max)

    # Fast-FoundationStereo point cloud from GPU-predicted depth.
    
    t0 = time.perf_counter()
    ffs_points, rows, columns, _ = ffs_point_cloud(
        model, left_ir, right_ir, camera.intrinsics, camera.baseline_m
    )
    print(f"Fast-FoundationStereo: {(time.perf_counter() - t0) * 1000.0:.0f} ms")
    ffs_colors = np.repeat(left_ir[rows, columns][:, None], 3, axis=1)
    ffs_points, ffs_colors = crop_by_depth(ffs_points, ffs_colors, z_min, z_max)

    print(f"RealSense points: {len(rs_points)} | Fast-FoundationStereo points: {len(ffs_points)}")
    return (rs_points, rs_colors), (ffs_points, ffs_colors)


def run(args):
    print("Loading Fast-FoundationStereo (first inference is slow)...")
    model = FastFoundationStereo()
    camera = RealSenseStereoCamera(args.width, args.height, args.fps, args.emitter)

    server = viser.ViserServer(port=args.viser_port)
    # Camera frame convention: x right, y down, z forward.
    server.scene.set_up_direction("-y")
    server.scene.add_frame("/camera", axes_length=0.05, axes_radius=0.002)
    print(f"Viser running at http://localhost:{args.viser_port}")

    with server.gui.add_folder("Point clouds"):
        show_rs = server.gui.add_checkbox("RealSense (rs.pointcloud)", initial_value=True)
        show_ffs = server.gui.add_checkbox("Fast-FoundationStereo", initial_value=True)
        solid_colors = server.gui.add_checkbox(
            "Solid colors (RS blue / FFS orange)", initial_value=False
        )
        point_size = server.gui.add_slider(
            "Point size", min=0.0005, max=0.01, step=0.0005, initial_value=0.002
        )
        recapture = server.gui.add_button("Recapture")

    state = {"rs": None, "ffs": None}
    capture_requested = threading.Event()
    capture_requested.set()

    def redraw(_=None):
        for key, label, visible, solid in (
            ("rs", "/realsense", show_rs.value, REALSENSE_COLOR),
            ("ffs", "/ffs", show_ffs.value, FFS_COLOR),
        ):
            if state[key] is None:
                continue
            points, colors = state[key]
            server.scene.add_point_cloud(
                label,
                points=points,
                colors=solid if solid_colors.value else colors,
                point_size=point_size.value,
                point_shape="rounded",
                visible=visible,
            )

    for handle in (show_rs, show_ffs, solid_colors, point_size):
        handle.on_update(redraw)
    recapture.on_click(lambda _: capture_requested.set())

    try:
        while True:
            if capture_requested.is_set():
                capture_requested.clear()
                recapture.disabled = True
                print("Capturing frame...")
                state["rs"], state["ffs"] = compute_point_clouds(
                    camera, model, args.z_min, args.z_max
                )
                redraw()
                recapture.disabled = False
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare RealSense depth with Fast-FoundationStereo point clouds in viser."
    )
    parser.add_argument("--width", type=int, default=848, help="Stream width.")
    parser.add_argument("--height", type=int, default=480, help="Stream height.")
    parser.add_argument("--fps", type=int, default=15, help="Stream framerate.")
    parser.add_argument(
        "--emitter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the IR dot projector (helps RealSense depth on textureless surfaces).",
    )
    parser.add_argument("--z-min", type=float, default=0.1, help="Min depth to keep (m).")
    parser.add_argument("--z-max", type=float, default=2.0, help="Max depth to keep (m).")
    parser.add_argument("--viser-port", type=int, default=8085, help="Viser server port.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
