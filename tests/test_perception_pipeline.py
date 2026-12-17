import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception import bin_picking as realsense_demo
from perception.bin_picking import depth_mask_to_point_cloud
from perception.scene_filters import _mesh_for_detected_bin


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
    top_down = np.diag([1.0, -1.0, -1.0, 1.0])
    grasp_poses = np.stack([top_down, top_down * 2])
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
            or (np.array([True, False]) if len(kwargs["grasp_poses"]) == 2 else np.ones((len(kwargs["grasp_poses"]),), dtype=bool))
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

    # All valid filtered-depth pixels, bin points, plus guaranteed dense target-object points.
    np.testing.assert_allclose(
        collision_scenes[0],
        [[0.0, 0.0, 1.0], [0.02, 0.0, 2.0], [0.0, 0.03, 3.0], [0.5, 0.5, 0.5], [0.6, 0.6, 0.6], [0.0, 0.0, 1.0]],
        atol=1e-6,
    )
    # Original surviving grasp + its 180-deg-around-Z collision-free symmetric twin
    flip_z = np.diag([-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_array_equal(results[0][0], np.stack([grasp_poses[0], grasp_poses[0] @ flip_z]))
    np.testing.assert_array_equal(results[0][1], np.array([0.9, 0.9]))
    assert results[0][2] == ["diff", "diff_sym"]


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
    top_down = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    from_below = np.eye(4, dtype=np.float32)
    planner_batch_sizes = []
    collision_grasp_counts = []
    gripper = SimpleNamespace(collision_mesh=object())
    args = SimpleNamespace(
        planner="graspmoe",
        grasp_threshold=0.7,
        num_grasps=4,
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

    # Object 0: 1 top-down grasp (plus 2 from_below) -> 1 prefiltered grasp
    # Object 1: 3 top-down grasps -> 3 prefiltered grasps (collision-checked FIRST)
    # Object 2: 2 top-down grasps -> 2 prefiltered grasps (collision-checked SECOND)
    def fake_planner(clouds, *p_args, **p_kwargs):
        planner_batch_sizes.append(len(clouds))
        return [
            (np.stack([top_down, from_below, from_below]), np.array([0.9, 0.8, 0.7]), ["diff"] * 3, None),
            (np.stack([top_down, top_down, top_down]), np.array([0.95, 0.9, 0.85]), ["diff"] * 3, None),
            (np.stack([top_down, top_down]), np.array([0.88, 0.82]), ["diff"] * 2, None),
        ]

    def fake_collision_filter(**kwargs):
        n = len(kwargs["grasp_poses"])
        collision_grasp_counts.append(n)
        # First checked object (obj 1, 3 grasps) all collide; second checked (obj 2, 2 grasps) succeeds.
        if len(collision_grasp_counts) == 1:
            return np.zeros((n,), dtype=bool)
        if n == 2:
            return np.array([True, False], dtype=bool)
        return np.ones((n,), dtype=bool)

    monkeypatch.setattr(realsense_demo, "run_planner_on_batch", fake_planner)
    monkeypatch.setattr(realsense_demo, "filter_colliding_grasps", fake_collision_filter)
    monkeypatch.setattr(
        realsense_demo.trimesh.sample,
        "sample_surface",
        lambda mesh, count: (np.zeros((count, 3)), None),
    )

    pc_0 = np.array([[0.0, 0.0, 1.0], [0.20, 0.20, 1.0]], dtype=np.float32)
    pc_1 = np.array([[0.0, 0.0, 1.0], [0.03, 0.03, 1.0]], dtype=np.float32)
    pc_2 = np.array([[0.0, 0.0, 1.0], [0.08, 0.08, 1.0]], dtype=np.float32)
    mask = np.array([[True, False], [False, False]])
    filtered_depth = np.array([[1000, 2000], [3000, 0]], dtype=np.uint16)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=0.0, ppy=0.0)

    results = realsense_demo.run_grasp_estimation(
        [pc_0, pc_1, pc_2],
        [mask, mask, mask],
        filtered_depth,
        intrinsics,
        0.001,
        np.eye(4),
        SimpleNamespace(get_gripper_info=lambda: gripper),
        args,
        object_scores=[0.95, 0.4, 0.8],
    )

    # All 3 objects predicted in a single batched planner call
    assert planner_batch_sizes == [3]
    # Collision checks run descending by prefiltered grasp count: obj 1 (3), obj 2 (2) + symmetric twin (1), skipping obj 0
    assert collision_grasp_counts == [3, 2, 1]
    assert len(results[0][0]) == 0
    assert len(results[1][0]) == 0
    assert len(results[2][0]) == 2


def test_perception_service_bin_picking_dispatches_and_returns_top_object_grasps(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import perception.service as perception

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
    from perception.scene_filters import align_depth_to_color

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
    base_grasp = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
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

    # Top-down grasp (local +Z points along -Z_planner): 0.57 - 0.133 = 0.437
    np.testing.assert_allclose(results[0][0][0, :3, 3], [0.0, 0.0, 0.437], atol=1e-6)


def test_detect_bin_walls_selects_tag_matching_requested_part(monkeypatch):
    import perception.scene_filters as scene_filters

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
    import perception.scene_filters as scene_filters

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
    import perception.service as perception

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
        lambda *a, **kw: (np.zeros((4, 4, 3), dtype=np.uint8), np.full((4, 4), 0.65, dtype=np.float32), keep_mask, scene_geometry),
    )

    bg_mask = np.ones((4, 4), dtype=bool)
    part_mask = np.zeros((4, 4), dtype=bool)
    part_mask[0, :2] = True
    part_pc = np.tile(np.array([[0.1, 0.1, 0.65]], dtype=np.float32), (10, 1))
    monkeypatch.setattr(
        realsense_demo,
        "segment_frame_to_point_clouds",
        lambda *a, **kw: (
            [np.ones((10, 3), dtype=np.float32), part_pc],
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
    np.testing.assert_allclose(passed_pcs[0], part_pc)


def test_perception_service_updates_viser_state_segmentation_and_scene(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import perception.service as perception

    args = SimpleNamespace(
        fastsam_model="FastSAM-s.pt",
        ffs_model=None,
        emitter=True,
        min_object_points=10,
        num_bin_points=8,
        viser_port=8085,
        max_visualized_grasps=20,
        no_visualization=False,
    )
    service = perception.PerceptionService(args)
    service.camera_to_tcp = np.eye(4, dtype=np.float64)
    service.grasp_sampler = SimpleNamespace(get_gripper_info=lambda: SimpleNamespace(collision_mesh=None))
    monkeypatch.setattr(service, "load_models", lambda: None)

    fake_vis = MagicMock()
    status_md = SimpleNamespace(content="")
    seg_img = SimpleNamespace(image=None)
    service.vis = fake_vis
    service._status_md = status_md
    service._seg_image_handle = seg_img

    color = np.zeros((20, 40, 3), dtype=np.uint8)
    depth = np.ones((20, 40), dtype=np.float32)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=20.0, ppy=10.0, coeffs=[0.0] * 5)
    monkeypatch.setattr(service, "capture_stereo_frame", lambda: (color, depth, intrinsics, 1.0))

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
        "tag_id": 0,
        "bin_name": "LiU Blue",
        "part": "part_a",
        "vertices_camera": vertices_camera,
        "faces": np.array([[0, 1, 2]]),
        "z_axis_camera": np.array([0.0, 0.0, -1.0]),
    }
    monkeypatch.setattr(
        perception,
        "filter_scene_frame",
        lambda *a, **kw: (color, depth, np.ones((20, 40), dtype=bool), scene_geometry),
    )
    monkeypatch.setattr(perception, "camera_to_planner_transform", lambda *a, **kw: np.eye(4))

    obj_mask = np.zeros((20, 40), dtype=bool)
    obj_mask[4:10, 8:16] = True
    monkeypatch.setattr(
        perception,
        "segment_frame_to_point_clouds",
        lambda *a, **kw: ([np.ones((10, 3), dtype=np.float32) * 0.05], [0.9], [obj_mask]),
    )
    monkeypatch.setattr(perception, "sample_bin_collision_points", lambda *a, **kw: np.zeros((8, 3), dtype=np.float32))
    pose = np.eye(4, dtype=np.float32)
    monkeypatch.setattr(
        perception,
        "run_grasp_estimation",
        lambda *a, **kw: [(pose[None, ...], np.array([0.88], dtype=np.float32), ["obb"], None)],
    )

    vis_calls = []
    monkeypatch.setattr(
        perception,
        "visualize_frame_and_grasps",
        lambda *a, **kw: vis_calls.append((a, kw)),
    )

    response = service.bin_picking(part="part_a")
    service._vis_executor.shutdown(wait=True)

    assert response["status"] == "ok"
    assert fake_vis.scene.reset.called
    assert len(vis_calls) == 1
    assert seg_img.image is not None and seg_img.image.shape == (20, 40, 3)
    assert "bin-picking done" in status_md.content


def test_filter_grasps_containing_object_rejects_floating_grasps():
    # Object cluster centered at (0, 0, 0.135)
    rng = np.random.default_rng(0)
    object_pc = np.array([0.0, 0.0, 0.135], dtype=np.float32) + rng.uniform(-0.005, 0.005, size=(40, 3)).astype(np.float32)

    # Grasp 0: centered on the object (points strictly between the blades) -> keep
    # Grasp 1: shifted so object points only graze/penetrate the blade at x ≈ 0.023 -> reject
    # Grasp 2: floating 30 cm away in empty air -> reject
    grasp_on_obj = np.eye(4, dtype=np.float32)
    grasp_blade_only = np.eye(4, dtype=np.float32)
    grasp_blade_only[:3, 3] = [-0.026, 0.0, 0.0]
    grasp_floating = np.eye(4, dtype=np.float32)
    grasp_floating[:3, 3] = [0.30, 0.0, 0.0]
    grasps = np.stack([grasp_on_obj, grasp_blade_only, grasp_floating], axis=0)

    grasp_volume = [
        np.array([-0.025, -0.0115, 0.125], dtype=np.float32),
        np.array([0.025, 0.0115, 0.150], dtype=np.float32),
    ]

    keep = realsense_demo.filter_grasps_containing_object(
        object_pc, grasps, grasp_volume, min_points=30, blade_margin_m=0.005
    )

    np.testing.assert_array_equal(keep, [True, False, False])


def test_filter_grasps_from_above_rejects_upward_approaches():
    def _tilt_from_top_down(deg):
        rad = np.deg2rad(deg)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = np.array(
            [[np.cos(rad), 0, np.sin(rad)], [0, -1, 0], [np.sin(rad), 0, -np.cos(rad)]],
            dtype=np.float32,
        )
        return T

    grasps = np.stack(
        [
            _tilt_from_top_down(0.0),    # straight top-down (approach Z = -1.0) -> keep
            _tilt_from_top_down(45.0),   # 45 deg tilt (approach Z = -0.707) -> keep
            _tilt_from_top_down(75.0),   # 75 deg side grasp (approach Z = -0.259) -> reject at 60 deg
            _tilt_from_top_down(90.0),   # horizontal (approach Z = 0.0) -> reject at 60 deg
            _tilt_from_top_down(180.0),  # from below (approach Z = +1.0) -> reject
        ],
        axis=0,
    )
    keep = realsense_demo.filter_grasps_from_above(grasps, max_approach_angle_deg=60.0)

    np.testing.assert_array_equal(keep, [True, True, False, False, False])


def test_filter_bin_background_objects_discards_flat_bin_floor_patch():
    from perception.scene_filters import filter_bin_background_objects

    # Bin floor is at z = 0 in planner frame (identity camera_to_planner)
    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.2],
            [0.3, 0.0, 0.2],
            [0.3, 0.2, 0.2],
            [0.0, 0.2, 0.2],
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.3, 0.2, 0.0],
            [0.0, 0.2, 0.0],
        ],
        dtype=np.float64,
    )
    scene_geometry = {"vertices_camera": vertices_camera}
    keep_mask = np.ones((10, 10), dtype=bool)

    # Object 0: flat bin floor patch covering 35% of ROI at z ≈ 0.002 m
    floor_mask = np.zeros((10, 10), dtype=bool)
    floor_mask[:5, :7] = True  # 35 / 100 pixels
    floor_pc = np.column_stack(
        [np.linspace(0.02, 0.20, 20), np.linspace(0.02, 0.12, 20), np.full(20, 0.002)]
    ).astype(np.float32)

    # Object 1: real part raised 4 cm above the floor covering 12% of ROI
    part_mask = np.zeros((10, 10), dtype=bool)
    part_mask[6:9, 2:6] = True  # 12 / 100 pixels
    part_pc = np.column_stack(
        [np.linspace(0.10, 0.16, 20), np.linspace(0.05, 0.10, 20), np.full(20, 0.04)]
    ).astype(np.float32)

    # Object 2: rim artifact within 3 cm of the AprilTag (tag at z = 0.20 m -> artifact at z = 0.18 m)
    tag_pose = np.eye(4, dtype=np.float64)
    tag_pose[:3, 3] = [0.0, 0.0, 0.20]
    scene_geometry["tag_pose_camera"] = tag_pose
    rim_mask = np.zeros((10, 10), dtype=bool)
    rim_mask[0:2, 8:10] = True
    rim_pc = np.column_stack(
        [np.linspace(0.0, 0.05, 20), np.linspace(0.0, 0.05, 20), np.full(20, 0.18)]
    ).astype(np.float32)

    # Object 3: bin wall spanning ~90% of bin length (0.27 m) but thin in width (0.01 m) at mid-height (0.08 m)
    wall_mask = np.zeros((10, 10), dtype=bool)
    wall_mask[0, :9] = True
    wall_pc = np.column_stack(
        [np.linspace(0.01, 0.28, 20), np.full(20, 0.005), np.full(20, 0.08)]
    ).astype(np.float32)

    # Object 4: short partial bin-wall patch (only 8 cm long, mid-height 0.08 m, 6 mm from y=0 wall <= 1 cm)
    short_wall_mask = np.zeros((10, 10), dtype=bool)
    short_wall_mask[0, 2:5] = True
    short_wall_pc = np.column_stack(
        [np.linspace(0.10, 0.18, 20), np.full(20, 0.006), np.full(20, 0.08)]
    ).astype(np.float32)

    pcs, scores, masks = filter_bin_background_objects(
        [floor_pc, part_pc, rim_pc, wall_pc, short_wall_pc],
        [0.95, 0.88, 0.91, 0.90, 0.89],
        [floor_mask, part_mask, rim_mask, wall_mask, short_wall_mask],
        scene_geometry,
        keep_mask,
        np.eye(4, dtype=np.float64),
    )

    assert len(pcs) == 1
    assert scores == [0.88]
    np.testing.assert_allclose(pcs[0], part_pc)


def test_project_unsegmented_to_bin_floor_flattens_shadow_artifacts():
    from perception.scene_filters import project_unsegmented_to_bin_floor

    # Horizontal synthetic bin floor at z = 0.70 m in camera frame (normal along -Z)
    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.3, 0.0, 0.5],
            [0.3, 0.2, 0.5],
            [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7],
            [0.3, 0.0, 0.7],
            [0.3, 0.2, 0.7],
            [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    scene_geometry = {
        "vertices_camera": vertices_camera,
        "z_axis_camera": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    }
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=2.0, ppy=2.0)

    # Pixel (1,1): segmented object at 0.55 m (15 cm above floor) -> untouched
    # Pixel (1,2): unsegmented shadow artifact at 0.68 m (2 cm above floor <= 3 cm) -> grounded to 0.70 m
    # Pixel (1,3): unsegmented physical bin wall at 0.60 m (10 cm above floor > 3 cm) -> untouched
    # Pixel (0,0): invalid depth 0 -> stays 0
    filtered_depth = np.zeros((4, 4), dtype=np.float32)
    filtered_depth[1, 1] = 0.55
    filtered_depth[1, 2] = 0.68
    filtered_depth[1, 3] = 0.60
    obj_mask = np.zeros((4, 4), dtype=bool)
    obj_mask[1, 1] = True

    projected = project_unsegmented_to_bin_floor(
        filtered_depth, [obj_mask], scene_geometry, intrinsics, depth_scale=1.0, max_height_above_floor_m=0.03
    )

    assert projected[1, 1] == pytest.approx(0.55)  # Segmented object untouched
    assert projected[1, 2] == pytest.approx(0.70)  # Shallow shadow (<= 3 cm) grounded to bin floor
    assert projected[1, 3] == pytest.approx(0.60)  # Physical bin wall (> 3 cm) preserved
    assert projected[0, 0] == pytest.approx(0.0)   # Invalid depth remains 0


def test_segment_valid_objects_crops_to_roi_and_restores_full_mask():
    import torch
    from perception.scene_filters import segment_valid_objects

    color = np.zeros((100, 120, 3), dtype=np.uint8)
    valid_mask = np.zeros((100, 120), dtype=bool)
    valid_mask[30:50, 40:70] = True  # 20x30 ROI

    seen_shapes = []

    def fake_model(img, **kwargs):
        seen_shapes.append(img.shape)
        h, w = img.shape[:2]
        prop = np.zeros((1, h, w), dtype=np.float32)
        prop[0, 5:15, 10:20] = 1.0
        return [
            SimpleNamespace(
                masks=SimpleNamespace(data=torch.from_numpy(prop)),
                boxes=SimpleNamespace(conf=torch.tensor([0.91])),
            )
        ]

    masks, confs = segment_valid_objects(fake_model, color, valid_mask, device="cpu", roi_pad=5)

    # Cropped ROI should be (20 + 10, 30 + 10, 3) = (30, 40, 3)
    assert seen_shapes == [(30, 40, 3)]
    assert len(masks) == 1
    assert confs == [pytest.approx(0.91)]
    assert masks[0].shape == (100, 120)
    # y0=25, x0=35 -> proposal [5:15, 10:20] maps to full-image [30:40, 45:55]
    assert np.all(masks[0][30:40, 45:55])
    assert np.count_nonzero(masks[0]) == 100


def test_perception_service_bin_picking_retry_uses_cached_next_object_and_exhausts(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import perception.service as perception

    args = SimpleNamespace(
        fastsam_model="FastSAM-s.pt",
        ffs_model=None,
        emitter=True,
        planner="graspmoe",
        grasp_threshold=0.3,
        num_grasps=10,
        topk_num_grasps=-1,
        moe_num_yaws=18,
        moe_z_offsets_cm="-2,-1",
        moe_outlier_threshold=0.014,
        moe_obb_mode="advanced",
        moe_skip_obb_rule="never",
        moe_obb_density="dense",
        moe_obb_position_spacing_cm=1.2,
        max_approach_angle_deg=60.0,
        min_grasp_object_points=1,
        collision_threshold=0.004,
        num_collision_samples=10,
        max_scene_points=100,
        num_bin_points=8,
        min_object_points=5,
    )
    service = perception.PerceptionService(args)
    service.camera_to_tcp = np.eye(4, dtype=np.float64)
    service.gripper_surface_points = np.zeros((10, 3), dtype=np.float32)
    service.grasp_sampler = SimpleNamespace(get_gripper_info=lambda: SimpleNamespace(collision_mesh=object()))
    monkeypatch.setattr(service, "load_models", lambda: None)

    capture_calls = []
    color = np.zeros((10, 10, 3), dtype=np.uint8)
    depth = np.ones((10, 10), dtype=np.float32) * 0.65
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=5.0, ppy=5.0)
    monkeypatch.setattr(
        service,
        "capture_stereo_frame",
        lambda: (capture_calls.append(1) or (color, depth, intrinsics, 1.0)),
    )

    vertices_camera = np.array(
        [
            [0.0, 0.0, 0.5], [0.4, 0.0, 0.5], [0.4, 0.2, 0.5], [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7], [0.4, 0.0, 0.7], [0.4, 0.2, 0.7], [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    scene_geometry = {
        "tag_id": 0,
        "bin_name": "LiU Blue",
        "part": "part_a",
        "vertices_camera": vertices_camera,
        "faces": np.array([[0, 1, 2]]),
        "z_axis_camera": np.array([0.0, 0.0, -1.0]),
    }
    monkeypatch.setattr(
        perception,
        "filter_scene_frame",
        lambda *a, **kw: (color, depth, np.ones((10, 10), dtype=bool), scene_geometry),
    )
    monkeypatch.setattr(perception, "camera_to_planner_transform", lambda *a, **kw: np.eye(4))

    mask0 = np.zeros((10, 10), dtype=bool)
    mask0[2:4, 2:4] = True
    mask1 = np.zeros((10, 10), dtype=bool)
    mask1[6:8, 6:8] = True
    pc0 = np.tile(np.array([[0.1, 0.1, 0.65]], dtype=np.float32), (10, 1))
    pc1 = np.tile(np.array([[0.2, 0.1, 0.65]], dtype=np.float32), (10, 1))
    monkeypatch.setattr(
        perception,
        "segment_frame_to_point_clouds",
        lambda *a, **kw: ([pc0, pc1], [0.9, 0.85], [mask0, mask1]),
    )
    monkeypatch.setattr(perception, "sample_bin_collision_points", lambda *a, **kw: np.zeros((8, 3), dtype=np.float32))

    # Obj 0 has 2 top-down grasps (tried first), Obj 1 has 1 top-down grasp (tried on success=False)
    g0 = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    g0[:3, 3] = [0.1, 0.1, 0.65]
    g1 = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    g1[:3, 3] = [0.2, 0.1, 0.65]
    monkeypatch.setattr(
        realsense_demo,
        "run_planner_on_batch",
        lambda clouds, *a, **kw: [
            (np.stack([g0, g0]), np.array([0.9, 0.8], dtype=np.float32), ["obb", "obb"], None),
            (np.stack([g1]), np.array([0.85], dtype=np.float32), ["obb"], None),
        ],
    )
    monkeypatch.setattr(
        realsense_demo,
        "filter_colliding_grasps",
        lambda **kw: np.ones((len(kw["grasp_poses"]),), dtype=bool),
    )

    # 1st call (success=True): captures once, returns obj 0 (2 original + 1 deduplicated 180-deg symmetric twin)
    r1 = service.handle_request({"service": "bin-picking", "part": "part_a", "success": True})
    assert len(capture_calls) == 1
    assert r1["reused_cache"] is False
    assert r1["selected_object_index"] == 0
    assert r1["num_grasps"] == 3

    # 2nd call (success=False): skips camera capture, returns obj 1 from cache (1 original + 1 symmetric twin)
    r2 = service.handle_request({"service": "bin-picking", "part": "part_a", "success": False})
    assert len(capture_calls) == 1
    assert r2["reused_cache"] is True
    assert r2["exhausted_cached_objects"] is False
    assert r2["selected_object_index"] == 1
    assert r2["num_grasps"] == 2

    # 3rd call (success=False): all cached objects exhausted -> Option A returns num_grasps=0 and clears cache
    r3 = service.handle_request({"service": "bin-picking", "part": "part_a", "success": False})
    assert len(capture_calls) == 1
    assert r3["reused_cache"] is True
    assert r3["exhausted_cached_objects"] is True
    assert r3["num_grasps"] == 0
    assert service._bin_picking_cache is None


def test_generate_hose_grasps_sweeps_roll_and_local_z_yaw():
    from perception.hose_picking import generate_hose_grasps

    origin = np.array([0.1, -0.05, 0.55], dtype=np.float64)
    base_pose = np.eye(4, dtype=np.float64)
    base_pose[:3, 3] = origin
    pose_info = {"pose_camera": base_pose}

    grasps = generate_hose_grasps(
        pose_info,
        num_angles=3,
        max_roll_deg=30.0,
        num_yaw_angles=5,
        max_yaw_deg=20.0,
        include_symmetric=False,
    )

    assert grasps.shape == (15, 4, 4)

    # Default include_symmetric=True doubles candidates with 180-deg-around-Z twins
    grasps_sym = generate_hose_grasps(
        pose_info,
        num_angles=3,
        max_roll_deg=30.0,
        num_yaw_angles=5,
        max_yaw_deg=20.0,
    )
    assert grasps_sym.shape == (30, 4, 4)
    flip_z = np.diag([-1.0, -1.0, 1.0, 1.0])
    for i in range(15):
        np.testing.assert_allclose(grasps_sym[2 * i], grasps[i], atol=1e-12)
        np.testing.assert_allclose(grasps_sym[2 * i + 1], grasps[i] @ flip_z, atol=1e-12)

    # Negative z_offset_m pulls each grasp origin back along its local approach axis Z
    grasps_backed = generate_hose_grasps(
        pose_info,
        num_angles=3,
        max_roll_deg=30.0,
        num_yaw_angles=1,
        include_symmetric=False,
        z_offset_m=-0.01,
    )
    for T in grasps_backed:
        np.testing.assert_allclose(T[:3, 3], origin - 0.01 * T[:3, 2], atol=1e-12)

    # Every grasp stays anchored at the hose center and has a valid right-handed rotation
    for T in grasps:
        np.testing.assert_allclose(T[:3, 3], origin, atol=1e-12)
        R = T[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)

    # First 5 grasps are roll=0 deg with yaws [0, -10, +10, -20, +20] deg around local Z
    roll0_grasps = grasps[:5]
    expected_yaws = [0.0, -10.0, 10.0, -20.0, 20.0]
    for T, yaw_deg in zip(roll0_grasps, expected_yaws):
        # Local Z (approach) is unchanged by Z-yaw rotation
        np.testing.assert_allclose(T[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)
        rad = np.deg2rad(yaw_deg)
        np.testing.assert_allclose(T[:3, 0], [np.cos(rad), np.sin(rad), 0.0], atol=1e-12)
        np.testing.assert_allclose(T[:3, 1], [-np.sin(rad), np.cos(rad), 0.0], atol=1e-12)

    # For roll=-30 deg (grasps[5:10]), all 5 yaw variants share the same tilted approach Z
    for T in grasps[5:10]:
        np.testing.assert_allclose(T[:3, 2], grasps[5, :3, 2], atol=1e-12)
        # Yaw angle around local Z relative to the nominal yaw=0 pose is within +/-20 deg
        rel = grasps[5, :3, :3].T @ T[:3, :3]
        yaw_actual = np.rad2deg(np.arctan2(rel[1, 0], rel[0, 0]))
        assert abs(yaw_actual) <= 20.0 + 1e-9


def test_build_dense_local_collision_cloud_keeps_object_and_nearby_scene_dense():
    # Target object centered at (0, 0, 0.05)
    gx, gy = np.meshgrid(np.linspace(-0.02, 0.02, 21), np.linspace(-0.02, 0.02, 21))
    obj_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.05)]).astype(np.float32)

    # Nearby adjacent obstacle 3 cm away (within 8 cm margin) + far obstacle 30 cm away (outside margin)
    near_obstacle = np.array([[0.05, 0.0, 0.05], [0.053, 0.0, 0.05]], dtype=np.float32)
    far_obstacle = np.array([[0.35, 0.35, 0.05]], dtype=np.float32)
    full_scene = np.concatenate([obj_pts, near_obstacle, far_obstacle], axis=0)

    local_dense = realsense_demo.build_dense_local_collision_cloud(
        full_scene,
        obj_pts,
        margin_m=0.08,
        voxel_size_m=0.002,
        max_points=16384,
    )

    # All nearby obstacle points are preserved (distance 0 to nearest local point)
    for pt in near_obstacle:
        assert np.min(np.linalg.norm(local_dense - pt, axis=1)) < 1e-5
    # Far obstacle outside margin is excluded from the local dense crop
    assert np.min(np.linalg.norm(local_dense - far_obstacle[0], axis=1)) > 0.25
    # Object surface stays densely covered (every object point has a local point within 2mm)
    dists = np.min(np.linalg.norm(obj_pts[:, None, :] - local_dense[None, :, :], axis=2), axis=1)
    assert float(dists.max()) <= 0.003


def test_lift_grounded_object_points_raises_floor_pixels_to_object_average_depth():
    from perception.scene_filters import lift_grounded_object_points

    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=5.0, ppy=5.0)
    # Synthetic bin: rim at z = 0.40m, floor at z = 0.60m, floor_normal pointing toward camera (-Z)
    vertices_camera = np.array(
        [
            [-0.2, -0.2, 0.40],
            [0.2, -0.2, 0.40],
            [0.2, 0.2, 0.40],
            [-0.2, 0.2, 0.40],
            [-0.2, -0.2, 0.60],
            [0.2, -0.2, 0.60],
            [0.2, 0.2, 0.60],
            [-0.2, 0.2, 0.60],
        ],
        dtype=np.float64,
    )
    scene_geometry = {
        "vertices_camera": vertices_camera,
        "z_axis_camera": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    }

    # 10x10 depth image at bin floor (0.60m)
    depth = np.full((10, 10), 0.60, dtype=np.float32)
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:7, 3:7] = True
    # Half of the segmented object has elevated depth (0.50m and 0.54m -> mean 0.52m),
    # while the other half bled to bin-floor depth (0.60m)
    depth[3:5, 3:5] = 0.50
    depth[3:5, 5:7] = 0.54
    depth[5:7, 3:7] = 0.60

    orig_pc = realsense_demo.depth_mask_to_point_cloud(depth, mask, intrinsics, 1.0)
    lifted_depth, lifted_pcs = lift_grounded_object_points(
        depth, [orig_pc], [mask], scene_geometry, intrinsics, depth_scale=1.0, ground_threshold_m=0.01
    )

    # Grounded pixels inside mask are lifted to elevated mean depth = 0.52m
    np.testing.assert_allclose(lifted_depth[5:7, 3:7], 0.52, atol=1e-5)
    # Elevated pixels inside mask remain untouched
    np.testing.assert_allclose(lifted_depth[3:5, 3:5], 0.50, atol=1e-5)
    np.testing.assert_allclose(lifted_depth[3:5, 5:7], 0.54, atol=1e-5)
    # Background pixels outside mask remain at bin floor 0.60m
    assert np.isclose(lifted_depth[0, 0], 0.60, atol=1e-5)
    # Returned object point cloud has no points left at floor depth
    assert float(lifted_pcs[0][:, 2].max()) <= 0.54 + 1e-5

    # Fallback case: entire object is segmented below 0.025m above floor (0.585m => 0.015m above 0.60m floor)
    depth_low = np.full((10, 10), 0.60, dtype=np.float32)
    depth_low[3:7, 3:7] = 0.585
    orig_low_pc = realsense_demo.depth_mask_to_point_cloud(depth_low, mask, intrinsics, 1.0)
    lifted_low_depth, lifted_low_pcs = lift_grounded_object_points(
        depth_low, [orig_low_pc], [mask], scene_geometry, intrinsics, depth_scale=1.0, fallback_threshold_m=0.025
    )
    # Entire object lifted upward by 0.025m (z: 0.585m -> 0.560m)
    np.testing.assert_allclose(lifted_low_depth[3:7, 3:7], 0.560, atol=1e-5)
    np.testing.assert_allclose(lifted_low_pcs[0][:, 2], 0.560, atol=1e-5)
    assert np.isclose(lifted_low_depth[0, 0], 0.60, atol=1e-5)


def test_perception_get_hose_cuboids_returns_length_width_depth_xyzrxryrz(monkeypatch):
    from perception import service as perception

    args = SimpleNamespace(
        hose_camera_serial="337322073853",
        hose_tag_id=0,
        hose_tag_size=0.020,
        hose_depth_window=0.05,
        hose_max_y_tag=0.02,
        hose_cuboid_size=0.025,
        no_visualization=True,
    )
    service = perception.PerceptionService(args)

    color = np.zeros((40, 60, 3), dtype=np.uint8)
    depth = np.full((40, 60), 0.50, dtype=np.float32)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=30.0, ppy=20.0, coeffs=[0.0, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(service, "capture_hose_camera_frame", lambda: (color, depth, intrinsics))

    tag_pose = np.eye(4, dtype=np.float64)
    tag_pose[:3, 3] = [0.0, 0.0, 0.50]
    fake_tag = {
        "id": 0,
        "corners": np.array([[28, 18], [32, 18], [32, 22], [28, 22]], dtype=np.float32),
        "rvec": np.zeros((3, 1), dtype=np.float64),
        "tvec": np.array([[0.0], [0.0], [0.50]], dtype=np.float64),
        "pose_camera": tag_pose,
    }
    # Simulate AprilTag missed on first 2 frames and detected on the 3rd frame
    tag_attempts = {"n": 0}

    def _find_tag_on_third(*a, **kw):
        tag_attempts["n"] += 1
        return fake_tag if tag_attempts["n"] >= 3 else None

    monkeypatch.setattr(perception, "find_target_tag", _find_tag_on_third)

    held_mask = np.zeros((40, 60), dtype=bool)
    held_mask[20:30, 15:45] = True
    xs = np.linspace(-0.08, 0.08, 30, dtype=np.float32)
    held_pts_tag = np.column_stack([xs, np.full_like(xs, -0.04), np.zeros_like(xs)])
    held_pts_cam = held_pts_tag + np.array([0.0, 0.0, 0.50], dtype=np.float32)
    monkeypatch.setattr(
        perception,
        "segment_held_object",
        lambda *a, **kw: (held_mask, held_pts_cam, held_pts_tag),
    )

    resp = service.handle_request({"action": "get_hose_cuboids"})
    assert tag_attempts["n"] == 3
    assert set(resp.keys()) == {"status", "service", "accepted", "cuboids", "timing_ms"}
    assert resp["status"] == "ok"
    assert resp["service"] == "get_hose_cuboids"
    assert resp["accepted"] is True
    assert len(resp["cuboids"]) == 3

    expected_rvec = perception.matrix_to_xyzrxryrz(perception.HOSE_TAG_TO_TCP)[3:]
    for cuboid in resp["cuboids"]:
        assert set(["length", "width", "depth", "xyzrxryrz"]).issubset(cuboid.keys())
        assert np.isclose(cuboid["length"], 0.025)
        assert np.isclose(cuboid["width"], 0.025)
        assert np.isclose(cuboid["depth"], 0.025)
        assert len(cuboid["xyzrxryrz"]) == 6
        # AprilTag +Z -> TCP +X, +X -> -Y, +Y -> -Z (held_pts_tag had y=-0.04, z=0 -> TCP x=0, z=+0.04)
        assert np.isclose(cuboid["xyzrxryrz"][0], 0.0, atol=1e-6)
        assert np.isclose(cuboid["xyzrxryrz"][2], 0.04, atol=1e-6)
        np.testing.assert_allclose(cuboid["xyzrxryrz"][3:], expected_rvec, atol=1e-6)

    # Entangled case: > DEFAULT_HOSE_MAX_HELD_VOXELS unique 5mm voxels -> rejected with empty cuboids
    over_limit = perception.DEFAULT_HOSE_MAX_HELD_VOXELS + 1
    big_pts = np.column_stack(
        [np.arange(over_limit, dtype=np.float32) * 0.01, np.zeros(over_limit, dtype=np.float32), np.zeros(over_limit, dtype=np.float32)]
    )
    monkeypatch.setattr(
        perception,
        "segment_held_object",
        lambda *a, **kw: (held_mask, big_pts, big_pts),
    )
    resp_entangled = service.handle_request({"action": "get_hose_cuboids"})
    assert set(resp_entangled.keys()) == {"status", "service", "accepted", "cuboids", "timing_ms"}
    assert resp_entangled["status"] == "ok"
    assert resp_entangled["accepted"] is False
    assert resp_entangled["cuboids"] == []


def test_detect_bin_latch_pose_uses_side_tag_position_for_tag_6(monkeypatch):
    import cv2
    import perception.scene_filters as scene_filters

    color = np.zeros((10, 10, 3), dtype=np.uint8)
    intrinsics = SimpleNamespace(fx=100.0, fy=100.0, ppx=5.0, ppy=5.0, coeffs=[0.0] * 5)

    # Upright side tag 7 (bin tag_id 6, part_a) facing camera: +X right, +Y up (-Y_cam), +Z toward camera (-Z_cam)
    R_tag = np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(R_tag)
    t_tag = np.array([[0.0], [0.0], [0.60]], dtype=np.float64)
    fake_tags = [
        {
            "id": 7,
            "rvec": rvec,
            "tvec": t_tag,
            "corners": np.array([[2, 2], [8, 2], [8, 8], [2, 8]], dtype=np.float32),
        }
    ]
    monkeypatch.setattr(scene_filters, "detect_apriltag_poses", lambda *a, **kw: fake_tags)

    info = scene_filters.detect_bin_latch_pose(color, intrinsics, part_name="part_a")

    assert info["tag_id"] == 6
    assert info["side_tag_id"] == 7
    bins, _ = scene_filters._load_bin_library(str(scene_filters.BIN_CONFIG_PATH.resolve()))
    cfg6 = bins[6]
    latch_off = np.asarray(cfg6["latch_offset_in_tag_m"], dtype=np.float64)
    np.testing.assert_allclose(info["latch_pose_camera"][:3, 3], t_tag.ravel() + R_tag @ latch_off, atol=1e-6)
    # side_tag_position in bin local coords + taper_angle from bins.yaml:
    t1 = np.radians(float(cfg6["parameters"]["taper_angle"]))
    ct, st = np.cos(t1), np.sin(t1)
    expected_R_bin = np.array(
        [
            [0.0, -1.0, 0.0],
            [st, 0.0, -ct],
            [ct, 0.0, st],
        ],
        dtype=np.float64,
    )
    side_tag_local = np.asarray(cfg6["side_tag_position"], dtype=np.float64)
    length6 = float(cfg6["dimensions"]["length"])
    np.testing.assert_allclose(
        info["vertices_camera"][0],
        expected_R_bin @ (np.array([0.0, 0.0, 0.0]) - side_tag_local) + np.array([0.0, 0.0, 0.60]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        info["vertices_camera"][1],
        expected_R_bin @ (np.array([length6, 0.0, 0.0]) - side_tag_local) + np.array([0.0, 0.0, 0.60]),
        atol=1e-6,
    )
    np.testing.assert_allclose(info["z_axis_camera"], [0.0, -ct, st], atol=1e-6)


def test_sort_hoses_by_center_prefers_most_centered_over_topmost():
    from perception.hose_picking import sort_hoses_by_center

    # Bin centered at (0.20, 0.15) in XY, z in [0.0, 0.20] (identity camera_to_planner)
    vertices = np.array(
        [
            [0.0, 0.0, 0.2], [0.4, 0.0, 0.2], [0.4, 0.3, 0.2], [0.0, 0.3, 0.2],
            [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.3, 0.0], [0.0, 0.3, 0.0],
        ],
        dtype=np.float64,
    )
    bin_geom = {"vertices_camera": vertices, "z_axis_camera": np.array([0.0, 0.0, 1.0])}

    def _hose(hid, pos):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = pos
        return {"id": hid, "pose_camera": T}

    # Hose A is closest to camera (z=0.05) but near wall (0.02, 0.02)
    # Hose B is deeper (z=0.15) but dead-center at (0.21, 0.15)
    # Hose C is moderately off-center at (0.12, 0.15)
    hoses = [_hose("A", [0.02, 0.02, 0.05]), _hose("B", [0.21, 0.15, 0.15]), _hose("C", [0.12, 0.15, 0.10])]
    ranked = sort_hoses_by_center(hoses, bin_geometry=bin_geom, camera_to_planner=np.eye(4))
    assert [h["id"] for h in ranked] == ["B", "C", "A"]


def test_segment_held_object_rejects_background_bridged_via_gripper():
    from perception.hose_collision import segment_held_object

    intrinsics = SimpleNamespace(fx=200.0, fy=200.0, ppx=30.0, ppy=30.0)
    # Upright tag at (0, 0, 0.50m): +X right, +Y up (-Y_cam), +Z toward camera (-Z_cam)
    pose_cam = np.eye(4, dtype=np.float64)
    pose_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose_cam[:3, 3] = [0.0, 0.0, 0.50]
    tag = {
        "id": 1,
        "pose_camera": pose_cam,
        "corners": np.array([[28, 28], [32, 28], [32, 32], [28, 32]], dtype=np.float32),
    }

    # Background far away at 1.50m
    depth = np.full((60, 60), 1.50, dtype=np.float32)
    # Held hose hanging below the tag (rows 30..48, cols 26..34) at z=0.50m
    depth[30:48, 26:34] = 0.50
    # Hose end curling UP on the left OUTSIDE the 10cm gripper rectangle (|x_tag| > 0.05m => cols < 10)
    depth[42:48, 4:27] = 0.50
    depth[10:45, 4:8] = 0.50
    # Gripper + robot arm ABOVE max_y_tag_m inside the 10cm gripper rectangle bridging to right background
    depth[5:20, 26:55] = 0.50
    # Background structure on the right (rows 20..50, cols 48..55) at z=0.50m connected ONLY via the arm above
    depth[20:50, 48:55] = 0.50
    # Isolated sparse flying-pixel noise point inside the ROI
    depth[55, 15] = 0.50

    held_mask, held_pts_cam, held_pts_tag = segment_held_object(
        depth,
        intrinsics,
        tag,
        depth_window_m=0.05,
        max_y_tag_m=0.02,
        gripper_width_x_m=0.10,
        cluster_radius_m=0.02,
        seed_radius_m=0.035,
    )

    # Hose below tag is segmented
    assert np.any(held_mask[35:45, 28:32])
    # Hose end curling UP outside the 10cm gripper rectangle IS preserved
    assert np.any(held_mask[12:20, 4:8])
    # Background on the right (connected only through gripper/arm above) is NOT segmented
    assert not np.any(held_mask[30:50, 48:55])
    # Gripper + robot arm above tag is NOT segmented
    assert not np.any(held_mask[5:20, 26:55])
    # Isolated sparse noise pixel is rejected by dense voxelization
    assert not held_mask[55, 15]

    # Verify 30cm distance trim + permissive self-occlusion bridging (3.5cm depth jump bridged, >30cm trimmed)
    depth2 = np.full((60, 60), 0.90, dtype=np.float32)  # 40cm behind tag (> 30cm trim)
    depth2[30:40, 27:33] = 0.50
    depth2[40:50, 27:33] = 0.535  # 3.5cm self-occlusion jump in Z -> bridged by default 4.5cm cluster radius
    mask2, _, pts_tag2 = segment_held_object(depth2, intrinsics, tag)
    assert np.any(mask2[42:48, 28:32])
    assert float(np.linalg.norm(pts_tag2, axis=1).max()) <= 0.30 + 1e-5


def test_append_collision_free_symmetric_grasps_rechecks_collision_and_deduplicates(monkeypatch):
    g0 = np.eye(4, dtype=np.float32)
    g0[:3, 3] = [0.1, 0.0, 0.2]
    g1 = np.eye(4, dtype=np.float32)
    g1[:3, 3] = [0.2, 0.0, 0.2]
    # g1's 180-deg twin is already present -> should be deduplicated (not re-added)
    flip_z = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    g1_sym = g1 @ flip_z

    grasps = np.stack([g0, g1, g1_sym], axis=0)
    scores = np.array([0.9, 0.8, 0.75], dtype=np.float32)
    tags = ["diff", "obb", "obb"]

    checked = []

    def _fake_coll(**kw):
        checked.append(kw["grasp_poses"])
        return np.ones((len(kw["grasp_poses"]),), dtype=bool)

    monkeypatch.setattr(realsense_demo, "filter_colliding_grasps", _fake_coll)

    out_g, out_s, out_t = realsense_demo.append_collision_free_symmetric_grasps(
        grasps, scores, tags, collision_scene=np.zeros((5, 3), dtype=np.float32),
        collision_threshold=0.004, gripper_surface_points=np.zeros((5, 3), dtype=np.float32),
    )

    # Only g0's symmetric twin is novel and sent to collision check
    assert len(checked) == 1
    assert len(checked[0]) == 1
    np.testing.assert_allclose(checked[0][0], g0 @ flip_z, atol=1e-6)
    assert len(out_g) == 4
    np.testing.assert_allclose(out_g[3], g0 @ flip_z, atol=1e-6)
    assert out_t[3] == "diff_sym"
    assert np.isclose(out_s[3], 0.9)


def test_camera_y_dist_to_tag_orders_bin_picking_and_hose_symmetric_twins(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "zmq", MagicMock())
    import perception.service as perception

    # Mounted camera sits at +0.065m along +Y in TCP frame
    cam_to_tcp = np.eye(4, dtype=np.float64)
    cam_to_tcp[:3, 3] = [0.0, 0.065, -0.15]

    # AprilTag at (0, 0.20, 0.50) with identity rotation (tag local Y = camera Y)
    tag_pose = np.eye(4, dtype=np.float64)
    tag_pose[:3, 3] = [0.0, 0.20, 0.50]

    # Two symmetric top-down grasps at (0, 0.0, 0.60):
    # g_away: R = diag(1, -1, -1) -> cam_pos.y = 0.0 - 0.065 = -0.065 -> |y_in_tag| = 0.265m (higher confidence 0.95)
    # g_near: R = diag(-1, 1, -1) -> cam_pos.y = 0.0 + 0.065 = +0.065 -> |y_in_tag| = 0.135m (lower confidence 0.70)
    g_away = np.diag([1.0, -1.0, -1.0, 1.0])
    g_away[:3, 3] = [0.0, 0.0, 0.60]
    g_near = np.diag([-1.0, 1.0, -1.0, 1.0])
    g_near[:3, 3] = [0.0, 0.0, 0.60]

    dists = perception.camera_y_dist_to_tag(np.stack([g_away, g_near]), cam_to_tcp, tag_pose)
    np.testing.assert_allclose(dists, [0.265, 0.135], atol=1e-6)

    # Verify bin_picking overrides confidence ordering in favor of smaller |y_in_tag|
    service = perception.PerceptionService(SimpleNamespace(no_visualization=True))
    service.camera_to_tcp = cam_to_tcp
    vertices = np.array(
        [
            [0.0, 0.0, 0.5], [0.4, 0.0, 0.5], [0.4, 0.2, 0.5], [0.0, 0.2, 0.5],
            [0.0, 0.0, 0.7], [0.4, 0.0, 0.7], [0.4, 0.2, 0.7], [0.0, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    scene_geom = {
        "tag_id": 0,
        "bin_name": "LiU Blue",
        "part": "part_a",
        "tag_pose_camera": tag_pose,
        "vertices_camera": vertices,
        "z_axis_camera": np.array([0.0, 0.0, -1.0]),
    }
    resp = service._format_bin_picking_response(
        part="part_a",
        scene_geometry=scene_geom,
        object_pcs=[np.zeros((5, 3), dtype=np.float32)],
        object_scores=[0.9],
        object_masks=[np.ones((4, 4), dtype=bool)],
        grasp_results=[(np.stack([g_away, g_near]), np.array([0.95, 0.70], dtype=np.float32), ["obb", "obb_sym"], None)],
        color_image=np.zeros((4, 4, 3), dtype=np.uint8),
        depth_image=np.ones((4, 4), dtype=np.float32),
        filtered_depth=np.ones((4, 4), dtype=np.float32),
        keep_mask=np.ones((4, 4), dtype=bool),
        intrinsics=SimpleNamespace(fx=100.0, fy=100.0, ppx=2.0, ppy=2.0),
        depth_scale=1.0,
        camera_to_planner=np.eye(4),
        bin_collision_points=None,
        capture_ffs_ms=1.0,
        fastsam_ms=1.0,
        graspgenx_ms=1.0,
        total_ms=3.0,
    )
    # g_near (score 0.70) must be ranked BEFORE g_away (score 0.95)
    assert np.isclose(resp["best_grasp_score"], 0.70)
    np.testing.assert_allclose(resp["best_grasp_pose"], cam_to_tcp @ g_near, atol=1e-6)























