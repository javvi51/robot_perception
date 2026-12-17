import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import get_object_pose


def test_draw_camera_frame_axes_projects_three_apriltag_axes(monkeypatch):
    arrows = []
    labels = []
    monkeypatch.setattr(
        get_object_pose.cv2,
        "arrowedLine",
        lambda image, start, end, color, thickness, tipLength: arrows.append(
            (start, end, color)
        ),
    )
    monkeypatch.setattr(
        get_object_pose.cv2,
        "putText",
        lambda image, text, *args, **kwargs: labels.append(text),
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_pose_camera = np.eye(4)
    frame_pose_camera[:3, 3] = [0.0, 0.0, 1.0]
    camera_matrix = np.array(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
    )

    origin_pixel = get_object_pose.draw_camera_frame_axes(
        image, frame_pose_camera, camera_matrix
    )

    assert origin_pixel == (50, 50)
    assert len(arrows) == 3
    assert [arrow[2] for arrow in arrows] == [
        (0, 0, 255),
        (0, 255, 0),
        (255, 0, 0),
    ]
    assert arrows[0][1] == (56, 50)
    assert arrows[1][1] == (50, 56)
    assert labels == ["X", "Y", "Z"]


def test_visualize_filtered_draws_axes_from_apriltag_pose(monkeypatch):
    arrows = []
    labels = []
    monkeypatch.setattr(
        get_object_pose.cv2,
        "arrowedLine",
        lambda image, start, end, color, thickness, tipLength: arrows.append(color),
    )
    monkeypatch.setattr(
        get_object_pose.cv2,
        "putText",
        lambda image, text, *args, **kwargs: labels.append(text),
    )
    monkeypatch.setattr(get_object_pose.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(get_object_pose.cv2, "waitKey", lambda delay: 0)
    intrinsics = type(
        "Intrinsics",
        (),
        {"fx": 100.0, "fy": 100.0, "ppx": 50.0, "ppy": 50.0, "coeffs": (0, 0, 0, 0, 0)},
    )()

    get_object_pose.visualize_filtered(
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.ones((100, 100), dtype=np.uint16),
        [],
        intrinsics,
        tag_pose_camera=np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        tag_id=2,
    )

    assert arrows == [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    assert labels == ["X", "Y", "Z", "AprilTag 2", "RGB - detected objects", "Filtered depth"]
