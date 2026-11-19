import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import realsense_demo
from realsense_demo import depth_mask_to_point_cloud
from utils.scene_filters import _mesh_for_detected_bin


def test_depth_mask_to_point_cloud_projects_only_masked_valid_depth():
    depth = np.array([[1000, 0], [2000, 3000]], dtype=np.uint16)
    mask = np.array([[True, True], [False, True]])
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)

    point_cloud = depth_mask_to_point_cloud(depth, mask, intrinsics, 0.001)

    np.testing.assert_allclose(
        point_cloud,
        [
            [0.0, 0.0, 1.0],
            [0.03, 0.03, 3.0],
        ],
        atol=1e-6,
    )


def test_depth_mask_to_point_cloud_rejects_mismatched_mask():
    depth = np.ones((2, 2), dtype=np.uint16)
    mask = np.ones((2, 1), dtype=bool)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)

    try:
        depth_mask_to_point_cloud(depth, mask, intrinsics, 0.001)
    except ValueError as exc:
        assert "matching 2D shapes" in str(exc)
    else:
        raise AssertionError("Mismatched depth and mask shapes should be rejected.")


def test_camera_to_planner_transform_aligns_support_normal_with_positive_z():
    plane_origin = np.array([0.3, -0.1, 0.8])
    plane_normal = np.array([0.0, -0.8, -0.6])

    transform = realsense_demo.camera_to_planner_transform(
        "table", (plane_origin, plane_normal)
    )
    transformed_plane_origin = realsense_demo.transform_point_cloud(
        plane_origin[None, :], transform
    )
    transformed_point_above_table = realsense_demo.transform_point_cloud(
        (plane_origin + plane_normal * 0.25)[None, :], transform
    )

    np.testing.assert_allclose(transformed_plane_origin, [[0.0, 0.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(
        transformed_point_above_table, [[0.0, 0.0, 0.25]], atol=1e-6
    )
    np.testing.assert_allclose(
        transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-6
    )
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1.0)


def test_camera_to_planner_transform_uses_bin_floor_as_z_zero():
    vertices = np.zeros((8, 3), dtype=np.float64)
    vertices[:4] = [0.0, 0.0, 1.0]
    vertices[4:8] = [0.0, 0.0, 1.2]

    transform = realsense_demo.camera_to_planner_transform(
        "bin", {"vertices_camera": vertices, "z_axis_camera": [0.0, 0.0, -1.0]}
    )
    transformed_floor = realsense_demo.transform_point_cloud(vertices[4:8], transform)
    transformed_rim = realsense_demo.transform_point_cloud(vertices[:4], transform)

    np.testing.assert_allclose(transformed_floor, np.zeros((4, 3)), atol=1e-6)
    np.testing.assert_allclose(transformed_rim[:, 2], np.full(4, 0.2), atol=1e-6)


def test_bin_transform_uses_apriltag_z_axis_instead_of_mesh_vertex_order():
    vertices = np.zeros((8, 3), dtype=np.float64)
    vertices[:4] = [0.0, 0.0, 1.2]
    vertices[4:8] = [0.0, 0.0, 1.0]
    tag_z_axis_camera = np.array([0.0, 0.0, 1.0])

    transform = realsense_demo.camera_to_planner_transform(
        "bin",
        {"vertices_camera": vertices, "z_axis_camera": tag_z_axis_camera},
    )
    transformed_rim = realsense_demo.transform_point_cloud(vertices[:4], transform)

    np.testing.assert_allclose(transformed_rim[:, 2], np.full(4, 0.2), atol=1e-6)


def test_bin_transform_corrects_apriltag_z_axis_sign_against_bin_model():
    vertices = np.zeros((8, 3), dtype=np.float64)
    vertices[:4] = [0.0, 0.0, 1.2]
    vertices[4:8] = [0.0, 0.0, 1.0]

    transform = realsense_demo.camera_to_planner_transform(
        "bin", {"vertices_camera": vertices, "z_axis_camera": [0.0, 0.0, -1.0]}
    )
    transformed_rim = realsense_demo.transform_point_cloud(vertices[:4], transform)

    np.testing.assert_allclose(transformed_rim[:, 2], np.full(4, 0.2), atol=1e-6)


def test_bin_mesh_vertical_axis_comes_from_apriltag_pose():
    tag = {
        "rvec": np.array([[np.pi / 2], [0.0], [0.0]]),
        "tvec": np.array([[0.0], [0.0], [1.0]]),
    }
    bin_config = {
        "tag_id": 0,
        "dimensions": {"length": 0.2, "width": 0.3, "height": 0.15},
    }

    _, _, z_axis_camera = _mesh_for_detected_bin(tag, bin_config)

    np.testing.assert_allclose(z_axis_camera, [0.0, -1.0, 0.0], atol=1e-6)


def test_default_bin_mesh_is_below_apriltag_plane():
    tag = {
        "rvec": np.zeros((3, 1)),
        "tvec": np.array([[0.0], [0.0], [1.0]]),
    }
    bin_config = {
        "tag_id": 0,
        "dimensions": {"length": 0.2, "width": 0.3, "height": 0.15},
    }

    vertices_camera, _, z_axis_camera = _mesh_for_detected_bin(tag, bin_config)

    np.testing.assert_allclose(vertices_camera[:4, 2], np.full(4, 1.0), atol=1e-6)
    np.testing.assert_allclose(vertices_camera[4:8, 2], np.full(4, 0.85), atol=1e-6)
    np.testing.assert_allclose(z_axis_camera, [0.0, 0.0, 1.0], atol=1e-6)


def test_default_bin_mesh_axes_match_apriltag_orientation():
    tag = {"rvec": np.zeros((3, 1)), "tvec": np.zeros((3, 1))}
    bin_config = {
        "tag_id": 0,
        "dimensions": {"length": 0.2, "width": 0.3, "height": 0.15},
    }

    vertices_camera, _, _ = _mesh_for_detected_bin(tag, bin_config)
    rim = vertices_camera[:4]

    np.testing.assert_allclose(rim[1] - rim[0], [0.0, -0.2, 0.0], atol=1e-6)
    np.testing.assert_allclose(rim[3] - rim[0], [0.3, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vertices_camera[4:8, 2], np.full(4, -0.15))


@pytest.mark.parametrize("scene_mode", ["table", "bin"])
def test_filter_scene_frame_applies_selected_filter_before_segmentation(
    monkeypatch, scene_mode
):
    color_image = np.ones((4, 3, 3), dtype=np.uint8)
    depth_image = np.ones((4, 3), dtype=np.uint16)
    filtered_color = np.full_like(color_image, 7)
    filtered_depth = np.full_like(depth_image, 9)
    keep_mask = np.ones((4, 3), dtype=bool)
    expected_geometry = object()
    calls = []

    def remove_bottom(color, depth, fraction):
        calls.append(("crop", fraction))
        cropped_color = color.copy()
        cropped_depth = depth.copy()
        cutoff = int(color.shape[0] * (1.0 - fraction))
        cropped_color[cutoff:] = 0
        cropped_depth[cutoff:] = 0
        return cropped_color, cropped_depth

    def table_filter(color, depth, intrinsics, depth_scale, **kwargs):
        calls.append(("table", kwargs["ransac_thres"]))
        return filtered_color, filtered_depth, keep_mask, expected_geometry

    def bin_filter(color, depth, intrinsics, **kwargs):
        calls.append(("bin", kwargs["bin_geometry"]))
        return filtered_color, filtered_depth, keep_mask, expected_geometry

    monkeypatch.setattr(realsense_demo, "remove_bottom_region", remove_bottom)
    monkeypatch.setattr(realsense_demo, "apply_table_filter", table_filter)
    monkeypatch.setattr(realsense_demo, "detect_bin_walls", bin_filter)

    result = realsense_demo.filter_scene_frame(
        color_image,
        depth_image,
        intrinsics=object(),
        depth_scale=0.001,
        scene_mode=scene_mode,
    )

    assert result[3] is expected_geometry
    if scene_mode == "table":
        assert result[0] is filtered_color
        assert result[1] is filtered_depth
        assert result[2] is keep_mask
        assert [call[0] for call in calls] == ["crop", "table"]
    else:
        np.testing.assert_array_equal(result[0][:3], filtered_color[:3])
        np.testing.assert_array_equal(result[1][:3], filtered_depth[:3])
        assert not result[0][-1].any()
        assert not result[1][-1].any()
        assert not result[2][-1].any()
        assert [call[0] for call in calls] == ["bin", "crop"]


def test_visualize_frame_and_grasps_renders_camera_clouds_and_ranked_grasps(
    monkeypatch,
):
    point_clouds = []
    grasps = []
    meshes = []
    monkeypatch.setattr(
        realsense_demo,
        "visualize_pointcloud",
        lambda vis, name, pc, color, **kwargs: point_clouds.append(
            (name, np.asarray(pc), np.asarray(color))
        ),
    )
    monkeypatch.setattr(
        realsense_demo,
        "visualize_x_grasp",
        lambda vis, name, transform, **kwargs: grasps.append(
            (name, transform, kwargs["color"])
        ),
    )
    monkeypatch.setattr(
        realsense_demo,
        "visualize_mesh",
        lambda vis, name, mesh, **kwargs: meshes.append((name, mesh, kwargs)),
    )
    monkeypatch.setattr(
        realsense_demo,
        "get_color_from_score",
        lambda scores, use_255_scale: np.array([[30, 40, 50], [60, 70, 80]]),
    )

    color_image = np.array(
        [[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]],
        dtype=np.uint8,
    )
    depth_image = np.array([[1000, 0], [2000, 3000]], dtype=np.uint16)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)
    object_pc = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    grasp_poses = np.stack([np.eye(4), np.eye(4) * 2])
    rejected_poses = np.stack([np.eye(4) * 3])

    realsense_demo.visualize_frame_and_grasps(
        object(),
        color_image,
        depth_image,
        intrinsics,
        0.001,
        np.eye(4),
        [object_pc],
        [(grasp_poses, np.array([0.2, 0.9]), ["diff", "diff"], None, rejected_poses, np.array([0.85]))],
        object(),
        max_visualized_grasps=2,
        bin_collision_points=np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32
        ),
    )

    assert meshes == []
    assert point_clouds[0][0] == "scene/unfiltered"
    np.testing.assert_allclose(
        point_clouds[0][1],
        [[0.0, 0.0, 1.0], [0.0, 0.02, 2.0], [0.03, 0.03, 3.0]],
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        point_clouds[0][2], [[30, 20, 10], [90, 80, 70], [120, 110, 100]]
    )
    assert point_clouds[1][0] == "scene/synthetic_bin_points"
    np.testing.assert_array_equal(
        point_clouds[1][1], [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    )
    np.testing.assert_array_equal(point_clouds[1][2], [40, 170, 255])
    assert point_clouds[2][0] == "objects/0/point_cloud"
    assert [name for name, _, _ in grasps] == [
        "objects/0/grasps/000",
        "objects/0/grasps/001",
        "objects/0/rejected_grasps/000",
    ]
    np.testing.assert_array_equal(grasps[0][1], grasp_poses[1])
    assert grasps[0][2] == [0, 100, 255]
    np.testing.assert_array_equal(grasps[2][1], rejected_poses[0])
    assert grasps[2][2] == [255, 0, 0]


def test_run_grasp_estimation_checks_collisions_against_filtered_scene_and_bin_points(monkeypatch):
    grasp_poses = np.stack([np.eye(4), np.eye(4) * 2])
    grasp_scores = np.array([0.9, 0.8])
    collision_scenes = []
    collision_mesh = object()
    gripper = SimpleNamespace(collision_mesh=collision_mesh)
    args = SimpleNamespace(
        planner="graspmoe",
        grasp_threshold=0.7,
        num_grasps=2,
        topk_num_grasps=-1,
        moe_num_yaws=36,
        moe_z_offsets_cm="-2,0",
        moe_outlier_threshold=0.014,
        moe_obb_mode="advanced",
        moe_skip_obb_rule="auto",
        moe_obb_density="dense-topandside",
        moe_obb_position_spacing_cm=1.0,
        num_collision_samples=10,
        max_scene_points=100,
        collision_threshold=0.02,
    )

    monkeypatch.setattr(
        realsense_demo,
        "run_planner_on_batch",
        lambda *args, **kwargs: [
            (grasp_poses.copy(), grasp_scores.copy(), ["diff", "diff"], None)
        ],
    )
    monkeypatch.setattr(
        realsense_demo,
        "filter_colliding_grasps",
        lambda **kwargs: (
            collision_scenes.append(kwargs["scene_pc"].copy())
            or np.array([True, False])
        ),
    )
    monkeypatch.setattr(
        realsense_demo.trimesh.sample,
        "sample_surface",
        lambda mesh, count: (np.zeros((count, 3)), None),
    )

    filtered_depth = np.array([[1000, 2000], [3000, 0]], dtype=np.uint16)
    object_mask = np.array([[True, False], [False, False]])
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)
    bin_points = np.array([[0.5, 0.5, 0.5], [0.6, 0.6, 0.6]], dtype=np.float32)

    results = realsense_demo.run_grasp_estimation(
        [np.array([[0.0, 0.0, 1.0]], dtype=np.float32)],
        [object_mask],
        filtered_depth,
        intrinsics,
        0.001,
        np.eye(4),
        SimpleNamespace(get_gripper_info=lambda: gripper),
        args,
        bin_collision_points=bin_points,
    )

    # Only filtered-depth pixels outside the object mask, then the bin points.
    np.testing.assert_allclose(
        collision_scenes[0],
        [[0.02, 0.0, 2.0], [0.0, 0.03, 3.0], [0.5, 0.5, 0.5], [0.6, 0.6, 0.6]],
        atol=1e-6,
    )
    np.testing.assert_array_equal(results[0][0], grasp_poses[:1])
    np.testing.assert_array_equal(results[0][1], grasp_scores[:1])
    assert results[0][2] == ["diff"]


def test_synthetic_bin_points_are_used_by_collision_filter():
    scene_geometry = {
        "vertices_camera": np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        ),
        "faces": np.array(
            [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        ),
    }
    bin_points = realsense_demo.sample_bin_collision_points(
        scene_geometry, np.eye(4), num_points=8
    )
    assert len(bin_points) == 8
    grasp_poses = np.repeat(np.eye(4)[None, :, :], 2, axis=0)
    grasp_poses[1, 0, 3] = 5.0
    gripper_surface_points = np.array([[1 / 3, 1 / 3, 0.0]], dtype=np.float32)

    collision_free = realsense_demo.filter_colliding_grasps(
        scene_pc=bin_points,
        grasp_poses=grasp_poses,
        collision_threshold=0.01,
        gripper_surface_points=gripper_surface_points,
        device="cpu",
    )

    np.testing.assert_array_equal(collision_free, [False, True])


def test_run_grasp_estimation_starts_with_highest_confidence_and_falls_back(monkeypatch):
    grasp_poses = np.stack([np.eye(4)])
    grasp_scores = np.array([0.95])
    planned_clouds = []
    collision_calls = []
    gripper = SimpleNamespace(collision_mesh=object())
    args = SimpleNamespace(
        planner="graspmoe",
        grasp_threshold=0.7,
        num_grasps=1,
        topk_num_grasps=-1,
        moe_num_yaws=36,
        moe_z_offsets_cm="-2,0",
        moe_outlier_threshold=0.014,
        moe_obb_mode="advanced",
        moe_skip_obb_rule="auto",
        moe_obb_density="dense-topandside",
        moe_obb_position_spacing_cm=1.0,
        num_collision_samples=10,
        max_scene_points=100,
        collision_threshold=0.02,
    )

    def fake_planner(clouds, *p_args, **p_kwargs):
        planned_clouds.append(clouds[0].copy())
        return [(grasp_poses.copy(), grasp_scores.copy(), ["diff"], None)]

    def fake_collision_filter(**kwargs):
        collision_calls.append(len(collision_calls))
        # First (highest-confidence) object has all grasps colliding; second succeeds.
        if len(collision_calls) == 1:
            return np.array([False])
        return np.array([True])

    monkeypatch.setattr(realsense_demo, "run_planner_on_batch", fake_planner)
    monkeypatch.setattr(realsense_demo, "filter_colliding_grasps", fake_collision_filter)
    monkeypatch.setattr(
        realsense_demo.trimesh.sample,
        "sample_surface",
        lambda mesh, count: (np.zeros((count, 3)), None),
    )

    pc_low = np.array([[1.0, 0.0, 1.0]], dtype=np.float32)
    pc_high = np.array([[2.0, 0.0, 1.0]], dtype=np.float32)
    pc_mid = np.array([[3.0, 0.0, 1.0]], dtype=np.float32)
    mask = np.array([[True, False], [False, False]])
    filtered_depth = np.array([[1000, 2000], [3000, 0]], dtype=np.uint16)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)

    results = realsense_demo.run_grasp_estimation(
        [pc_low, pc_high, pc_mid],
        [mask, mask, mask],
        filtered_depth,
        intrinsics,
        0.001,
        np.eye(4),
        SimpleNamespace(get_gripper_info=lambda: gripper),
        args,
        object_scores=[0.4, 0.95, 0.8],
    )

    # Should try pc_high (0.95) first, fail, fallback to pc_mid (0.8), succeed, and skip pc_low (0.4).
    assert len(planned_clouds) == 2
    np.testing.assert_array_equal(planned_clouds[0], pc_high)
    np.testing.assert_array_equal(planned_clouds[1], pc_mid)
    assert len(results[0][0]) == 0
    assert len(results[1][0]) == 0
    assert len(results[2][0]) == 1


def test_perception_service_bin_picking_dispatches_and_returns_top_object_grasps(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import utils.perception as perception

    args = SimpleNamespace(
        fastsam_model="FastSAM-s.pt",
        ffs_model=None,
        emitter=True,
        min_object_points=10,
        num_bin_points=8,
    )
    service = perception.PerceptionService(args)
    camera_to_tcp = np.eye(4, dtype=np.float64)
    camera_to_tcp[:3, 3] = [0.1, -0.2, 0.3]
    service.camera_to_tcp = camera_to_tcp
    monkeypatch.setattr(service, "load_models", lambda: None)

    color = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.ones((4, 4), dtype=np.float32)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=2.0, ppy=2.0)
    monkeypatch.setattr(
        service,
        "capture_stereo_frame",
        lambda: (color, depth, intrinsics, 1.0),
    )

    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.4, 0.0, 0.5],
            [0.4, 0.2, 0.5],
            [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7],
            [0.4, 0.0, 0.7],
            [0.4, 0.2, 0.7],
            [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    scene_geometry = {
        "tag_id": 2,
        "bin_name": "Husqvarna",
        "part": "part_b",
        "vertices_camera": vertices_camera,
        "faces": np.array([[0, 1, 2]]),
        "z_axis_camera": np.array([0.0, 0.0, -1.0]),
    }
    filter_calls = []
    monkeypatch.setattr(
        perception,
        "filter_scene_frame",
        lambda *a, **kw: (
            filter_calls.append(kw.get("part_name"))
            or (color, depth, np.ones((4, 4), dtype=bool), scene_geometry)
        ),
    )
    monkeypatch.setattr(perception, "camera_to_planner_transform", lambda *a, **kw: np.eye(4))
    obj_mask = np.zeros((4, 4), dtype=bool)
    obj_mask[0, :2] = True
    monkeypatch.setattr(
        perception,
        "segment_frame_to_point_clouds",
        lambda *a, **kw: (
            [np.ones((10, 3), dtype=np.float32), np.ones((10, 3), dtype=np.float32) * 2],
            [0.92, 0.75],
            [obj_mask, obj_mask],
        ),
    )
    monkeypatch.setattr(
        perception,
        "sample_bin_collision_points",
        lambda *a, **kw: np.zeros((8, 3), dtype=np.float32),
    )

    pose_low = np.eye(4, dtype=np.float32)
    pose_high = np.eye(4, dtype=np.float32)
    pose_high[:3, 3] = [1.0, 2.0, 3.0]
    monkeypatch.setattr(
        perception,
        "run_grasp_estimation",
        lambda *a, **kw: [
            (np.stack([pose_low, pose_high]), np.array([0.6, 0.95], dtype=np.float32), ["moe", "moe"], None),
            (np.empty((0, 4, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), [], None),
        ],
    )

    response = service.handle_request({"service": "bin-picking", "part": "part_b"})

    assert filter_calls == ["part_b"]
    assert response["status"] == "ok"
    assert response["service"] == "bin-picking"
    assert response["scene_mode"] == "bin"
    assert response["frame"] == "tcp"
    assert response["part"] == "part_b"
    assert response["tag_id"] == 2
    assert response["bin_name"] == "Husqvarna"
    assert response["selected_object_index"] == 0
    assert response["selected_object_fastsam_score"] == pytest.approx(0.92)
    assert response["num_grasps"] == 2
    assert response["best_grasp_score"] == pytest.approx(0.95)
    np.testing.assert_allclose(response["best_grasp_pose"], camera_to_tcp @ pose_high)
    np.testing.assert_allclose(response["best_grasp_xyzrxryrz"][:3], [1.1, 1.8, 3.3], atol=1e-6)
    # Bottom plane center in camera is [0.2, 0.1, 0.7] -> in TCP is [0.3, -0.1, 1.0]
    np.testing.assert_allclose(response["bin_center_xyzrxryrz"][:3], [0.3, -0.1, 1.0], atol=1e-6)
    bin_R_tcp = np.asarray(response["bin_center_pose"])[:3, :3]
    np.testing.assert_allclose(bin_R_tcp, np.diag([1.0, -1.0, -1.0]), atol=1e-6)


def test_align_depth_to_color_reprojects_ir_depth_into_color_camera_frame():
    from utils.scene_filters import align_depth_to_color

    src_intr = SimpleNamespace(width=3, height=3, fx=1.0, fy=1.0, ppx=1.0, ppy=1.0)
    dst_intr = SimpleNamespace(width=3, height=3, fx=1.0, fy=1.0, ppx=1.0, ppy=1.0)
    extr = SimpleNamespace(
        rotation=np.eye(3, dtype=np.float32).ravel().tolist(),
        translation=[1.0, 0.0, 0.25],
    )
    ir_depth = np.zeros((3, 3), dtype=np.float32)
    ir_depth[1, 0] = 1.0  # x = -1, y = 0, z = 1 in IR frame -> x = 0, y = 0, z = 1.25 in color frame

    aligned = align_depth_to_color(ir_depth, src_intr, dst_intr, extr)

    assert aligned.shape == (3, 3)
    assert aligned[1, 1] == pytest.approx(1.25)
    assert np.count_nonzero(aligned) == 1


def test_run_grasp_estimation_applies_gripper_tool_tcp_transform(monkeypatch):
    base_grasp = np.eye(4, dtype=np.float32)
    base_grasp[:3, 3] = [0.0, 0.0, 0.57]
    tool_tcp = np.eye(4, dtype=np.float32)
    tool_tcp[2, 3] = 0.133  # fingertip offset along local +Z
    gripper = SimpleNamespace(collision_mesh=object(), tool_tcp_transform=tool_tcp)
    args = SimpleNamespace(
        planner="graspmoe",
        grasp_threshold=0.7,
        num_grasps=1,
        topk_num_grasps=-1,
        moe_num_yaws=36,
        moe_z_offsets_cm="-2,0",
        moe_outlier_threshold=0.014,
        moe_obb_mode="advanced",
        moe_skip_obb_rule="auto",
        moe_obb_density="dense-topandside",
        moe_obb_position_spacing_cm=1.0,
        num_collision_samples=10,
        max_scene_points=100,
        collision_threshold=0.02,
    )

    monkeypatch.setattr(
        realsense_demo,
        "run_planner_on_batch",
        lambda *a, **kw: [(base_grasp[None, ...].copy(), np.array([0.9], dtype=np.float32), ["obb"], None)],
    )
    monkeypatch.setattr(realsense_demo, "filter_colliding_grasps", lambda **kw: np.array([True]))
    monkeypatch.setattr(
        realsense_demo.trimesh.sample,
        "sample_surface",
        lambda mesh, count: (np.zeros((count, 3)), None),
    )

    filtered_depth = np.array([[1000, 2000], [3000, 0]], dtype=np.uint16)
    object_mask = np.array([[True, False], [False, False]])
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)

    results = realsense_demo.run_grasp_estimation(
        [np.array([[0.0, 0.0, 0.70]], dtype=np.float32)],
        [object_mask],
        filtered_depth,
        intrinsics,
        0.001,
        np.eye(4),
        SimpleNamespace(get_gripper_info=lambda: gripper),
        args,
    )

    np.testing.assert_allclose(results[0][0][0, :3, 3], [0.0, 0.0, 0.703], atol=1e-6)


def test_detect_bin_walls_selects_tag_matching_requested_part(monkeypatch):
    import utils.scene_filters as scene_filters

    color = np.zeros((10, 10, 3), dtype=np.uint8)
    depth = np.ones((10, 10), dtype=np.float32)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=5.0, ppy=5.0, coeffs=[0.0] * 5)

    # Tag 0 has a larger contour area (part_a), Tag 2 has a smaller contour area (part_b)
    fake_tags = [
        {
            "id": 0,
            "rvec": np.zeros((3, 1), dtype=np.float64),
            "tvec": np.array([[0.0], [0.0], [1.0]], dtype=np.float64),
            "corners": np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32),
        },
        {
            "id": 2,
            "rvec": np.zeros((3, 1), dtype=np.float64),
            "tvec": np.array([[0.1], [0.0], [1.0]], dtype=np.float64),
            "corners": np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32),
        },
    ]
    monkeypatch.setattr(scene_filters, "detect_apriltag_poses", lambda *a, **kw: fake_tags)

    _, _, _, geom = scene_filters.detect_bin_walls(color, depth, intrinsics, part_name="part_b")

    assert geom["tag_detected"] is True
    assert geom["tag_id"] == 2
    assert geom["part"] == "part_b"
    assert geom["bin_name"] == "Husqvarna"


def test_detect_bin_latch_pose_selects_odd_side_tag_for_part_and_applies_offset(monkeypatch):
    import utils.scene_filters as scene_filters

    color = np.zeros((10, 10, 3), dtype=np.uint8)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=5.0, ppy=5.0, coeffs=[0.0] * 5)

    # Side tag 1 (part_a) and side tag 3 (part_b)
    fake_tags = [
        {
            "id": 1,
            "rvec": np.zeros((3, 1), dtype=np.float64),
            "tvec": np.array([[0.0], [0.0], [0.6]], dtype=np.float64),
            "corners": np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32),
        },
        {
            "id": 3,
            "rvec": np.zeros((3, 1), dtype=np.float64),
            "tvec": np.array([[0.1], [-0.05], [0.5]], dtype=np.float64),
            "corners": np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=np.float32),
        },
    ]
    monkeypatch.setattr(scene_filters, "detect_apriltag_poses", lambda *a, **kw: fake_tags)

    info = scene_filters.detect_bin_latch_pose(color, intrinsics, part_name="part_b")

    assert info is not None
    assert info["tag_id"] == 2
    assert info["side_tag_id"] == 3
    assert info["part"] == "part_b"
    assert info["bin_name"] == "Husqvarna"
    # With identity tag rotation, latch_offset_in_tag_m = [0, 0.049, 0.004] shifts Y by +0.049, Z by +0.004
    np.testing.assert_allclose(info["latch_pose_camera"][:3, 3], [0.1, -0.001, 0.504], atol=1e-6)
    # Approach (+Z_latch) points strictly perpendicular into the tag (-Z_tag = [0, 0, -1])
    np.testing.assert_allclose(info["latch_pose_camera"][:3, :3], np.diag([-1.0, 1.0, -1.0]), atol=1e-6)
    assert info["bin_mask"].shape == (10, 10)
    assert info["vertices_camera"].shape[1] == 3


def test_perception_service_pull_bin_returns_tcp_latch_pose(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import utils.perception as perception

    args = SimpleNamespace(extrinsics=None)
    service = perception.PerceptionService(args)
    camera_to_tcp = np.eye(4, dtype=np.float64)
    camera_to_tcp[:3, 3] = [0.1, -0.2, 0.3]
    service.camera_to_tcp = camera_to_tcp

    color = np.zeros((4, 4, 3), dtype=np.uint8)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=2.0, ppy=2.0)
    monkeypatch.setattr(service, "capture_color_frame", lambda: (color, intrinsics))

    latch_pose_cam = np.eye(4, dtype=np.float64)
    latch_pose_cam[:3, 3] = [0.05, 0.08, 0.50]
    tag_pose_cam = np.eye(4, dtype=np.float64)
    tag_pose_cam[:3, 3] = [0.05, 0.0, 0.50]
    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.4, 0.0, 0.5],
            [0.4, 0.2, 0.5],
            [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7],
            [0.4, 0.0, 0.7],
            [0.4, 0.2, 0.7],
            [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )

    monkeypatch.setattr(
        perception,
        "detect_bin_latch_pose",
        lambda c, intr, part_name=None: {
            "tag_id": 0,
            "side_tag_id": 1,
            "bin_name": "KLT standard",
            "part": part_name,
            "latch_pose_camera": latch_pose_cam,
            "tag_pose_camera": tag_pose_cam,
            "vertices_camera": vertices_camera,
            "z_axis_camera": np.array([0.0, 0.0, -1.0], dtype=np.float64),
        },
    )

    response = service.handle_request({"action": "pull_bin", "part": "part_a"})

    assert response["status"] == "ok"
    assert response["service"] == "pull_bin"
    assert response["frame"] == "tcp"
    assert response["part"] == "part_a"
    assert response["tag_id"] == 0
    assert response["side_tag_id"] == 1
    assert response["bin_name"] == "KLT standard"
    np.testing.assert_allclose(response["latch_xyzrxryrz"][:3], [0.15, -0.12, 0.80], atol=1e-6)
    np.testing.assert_allclose(response["tag_xyzrxryrz"][:3], [0.15, -0.20, 0.80], atol=1e-6)
    np.testing.assert_allclose(response["bin_center_xyzrxryrz"][:3], [0.3, -0.1, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(response["bin_center_pose"])[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-6)


def test_realsense_demo_bin_mode_filters_bin_background_objects(monkeypatch):
    from unittest.mock import MagicMock

    args = SimpleNamespace(
        scene_mode="bin",
        part=None,
        fastsam_model="FastSAM-s.pt",
        ffs_model=None,
        emitter=True,
        num_grasps=10,
        min_object_points=10,
        num_collision_samples=10,
        max_scene_points=100,
        num_bin_points=8,
        collision_threshold=0.02,
        no_visualization=True,
    )

    monkeypatch.setattr(realsense_demo, "FastSAM", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(realsense_demo, "FastFoundationStereo", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(realsense_demo, "create_grasp_sampler", lambda *a, **kw: MagicMock())

    fake_intr = SimpleNamespace(width=4, height=4, fx=100.0, fy=100.0, ppx=2.0, ppy=2.0, coeffs=[0.0] * 5)
    fake_profile = MagicMock()
    fake_profile.get_device.return_value.first_depth_sensor.return_value.supports.return_value = False
    fake_profile.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value = fake_intr
    fake_profile.get_stream.return_value.as_video_stream_profile.return_value.get_extrinsics_to.return_value = SimpleNamespace(
        rotation=np.eye(3, dtype=np.float32).ravel().tolist(),
        translation=[0.05, 0.0, 0.0],
    )
    fake_frames = MagicMock()
    fake_frames.get_color_frame.return_value.get_data.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    fake_frames.get_infrared_frame.return_value.get_data.return_value = np.zeros((4, 4), dtype=np.uint8)
    fake_pipeline = MagicMock()
    fake_pipeline.start.return_value = fake_profile
    fake_pipeline.wait_for_frames.return_value = fake_frames
    monkeypatch.setattr(realsense_demo.rs, "pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(realsense_demo.rs, "config", lambda: MagicMock())
    monkeypatch.setattr(realsense_demo, "ffs_depth_from_stereo", lambda *a, **kw: np.ones((4, 4), dtype=np.float32))
    monkeypatch.setattr(realsense_demo, "align_depth_to_color", lambda *a, **kw: np.ones((4, 4), dtype=np.float32))

    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.4, 0.0, 0.5],
            [0.4, 0.2, 0.5],
            [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7],
            [0.4, 0.0, 0.7],
            [0.4, 0.2, 0.7],
            [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    scene_geometry = {
        "vertices_camera": vertices_camera,
        "faces": np.array([[0, 1, 2]]),
        "z_axis_camera": np.array([0.0, 0.0, -1.0]),
    }
    keep_mask = np.ones((4, 4), dtype=bool)
    monkeypatch.setattr(
        realsense_demo,
        "filter_scene_frame",
        lambda *a, **kw: (np.zeros((4, 4, 3), dtype=np.uint8), np.ones((4, 4), dtype=np.float32), keep_mask, scene_geometry),
    )

    bg_mask = np.ones((4, 4), dtype=bool)
    part_mask = np.zeros((4, 4), dtype=bool)
    part_mask[0, :2] = True
    monkeypatch.setattr(
        realsense_demo,
        "segment_frame_to_point_clouds",
        lambda *a, **kw: (
            [np.ones((10, 3), dtype=np.float32), np.ones((10, 3), dtype=np.float32) * 0.1],
            [0.95, 0.85],
            [bg_mask, part_mask],
        ),
    )
    monkeypatch.setattr(realsense_demo, "sample_bin_collision_points", lambda *a, **kw: np.zeros((8, 3), dtype=np.float32))

    passed_pcs = []
    monkeypatch.setattr(
        realsense_demo,
        "run_grasp_estimation",
        lambda obj_pcs, *a, **kw: (passed_pcs.extend(obj_pcs) or []),
    )

    realsense_demo.main(args)

    assert len(passed_pcs) == 1
    np.testing.assert_allclose(passed_pcs[0], np.ones((10, 3), dtype=np.float32) * 0.1)







