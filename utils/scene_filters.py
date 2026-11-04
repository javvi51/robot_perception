from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2
import yaml

BIN_CONFIG_PATH = Path(__file__).with_name("bins.yaml")

def depth_to_point_cloud(depth_image, intrinsics, depth_scale):
    """Project nonzero depth pixels into the aligned camera coordinate frame."""
    depth_m = depth_image.astype(np.float32) * depth_scale
    valid_pixels = np.isfinite(depth_m) & (depth_m > 0)
    rows, columns = np.nonzero(valid_pixels)
    z = depth_m[rows, columns]
    x = (columns - intrinsics.ppx) * z / intrinsics.fx
    y = (rows - intrinsics.ppy) * z / intrinsics.fy
    points = np.column_stack((x, y, z)).astype(np.float32)
    return points, rows, columns, valid_pixels


# region Gripper Filters
def remove_bottom_region(color_image, depth_image, bottom_crop_fraction):
    """Mask the bottom 20% of aligned color, depth, and segmentation-mask images."""
    filtered_color = color_image.copy()
    filtered_depth = depth_image.copy()
    cutoff_row = int(color_image.shape[0] * (1.0 - bottom_crop_fraction))
    filtered_color[cutoff_row:] = 0
    filtered_depth[cutoff_row:] = 0
    return filtered_color, filtered_depth


# endregion


# region Table Filters
def fit_dominant_plane(points, ransac_iterations=1000, distance_threshold=0.005, min_inlier_ratio=0.1, max_points=50000):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        raise ValueError("At least three valid points are required for RANSAC.")

    rng = np.random.default_rng(0)
    if len(points) > max_points:
        points = points[rng.choice(len(points), max_points, replace=False)]

    best_inliers = None
    for _ in range(ransac_iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        n_len = np.linalg.norm(normal)
        if n_len < 1e-8:
            continue
        normal /= n_len

        inliers = np.abs((points - a) @ normal) <= distance_threshold
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < max(3, int(len(points) * min_inlier_ratio)):
        raise RuntimeError("RANSAC did not find a dominant plane.")

    inlier_pts = points[best_inliers]
    origin = inlier_pts.mean(axis=0)

    _, _, Vt = np.linalg.svd(inlier_pts - origin, full_matrices=False)
    normal = Vt[-1]
    normal /= np.linalg.norm(normal)

    view_vec = -origin
    if np.linalg.norm(view_vec) > 1e-8:
        view_vec /= np.linalg.norm(view_vec)
        if np.dot(normal, view_vec) < 0:
            normal = -normal

    return origin.astype(np.float32), normal.astype(np.float32)

def apply_table_filter(
    color_image, depth_image, intrinsics, depth_scale, table_plane=None, ransac_thres= 0.005):
    """Filter aligned RGB/depth frames and return the plane for reuse."""
    # For table mode, we fit a dominant plane and keep points above it.
    points, rows, columns, _ = depth_to_point_cloud(
        depth_image, intrinsics, depth_scale
    )
    if table_plane is None:
        table_plane = fit_dominant_plane(points)

    plane_origin, plane_normal = table_plane
    signed_distances = (points - plane_origin) @ plane_normal
    keep_mask = np.zeros(depth_image.shape, dtype=bool)
    keep_mask[rows, columns] = signed_distances > ransac_thres

    filtered_color = color_image.copy()
    filtered_color[~keep_mask] = 0
    filtered_depth = depth_image.copy()
    filtered_depth[~keep_mask] = 0
    return filtered_color, filtered_depth, keep_mask, table_plane


# endregion

# region Bin filters

def generate_bin_mesh(length=0.40, width=0.30, height=0.25, taper_angle=5.0, cutout=True, cutout_height=0.12, taper2=12.0):
    t1, t2 = np.radians(taper_angle), np.radians(taper2 if cutout else taper_angle)
    dx_b, dy_s, dx_f = height * np.tan(t1), height * np.tan(t1), height * np.tan(t2)
    
    rim_top = np.array([[0, 0, 0], [length, 0, 0], [length, width, 0], [0, width, 0]], dtype=np.float64)
    floor_bot = np.array([
        [dx_b, dy_s, -height], [length - dx_f, dy_s, -height],
        [length - dx_f, width - dy_s, -height], [dx_b, width - dy_s, -height]
    ], dtype=np.float64)
    
    vertices = np.vstack([rim_top, floor_bot])
    if cutout:
        dx_c = cutout_height * np.tan(t2)
        vertices = np.vstack([vertices, [[length - dx_c, 0, -cutout_height], [length - dx_c, width, -cutout_height]]])
        
    faces = [[0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    faces += [[8, 9, 6], [8, 6, 5]] if cutout else [[1, 2, 6], [1, 6, 5]]
    faces += [[4, 5, 6], [4, 6, 7]]
    return vertices, np.array(faces, dtype=np.int32)

@lru_cache(maxsize=4)
def _load_bin_library(config_path):
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {int(b["tag_id"]): b for b in data["bins"]}, float(data.get("tag_size_m", 0.06))

def _mesh_for_detected_bin(tag, cfg):
    vertices, faces = generate_bin_mesh(**cfg.get("dimensions", {}), **cfg.get("parameters", {}))
    pose = cfg.get("bin_pose_in_tag", {})
    t = np.asarray(pose.get("translation_m", [0.0, 0.0, 0.0]), dtype=np.float64)
    r = np.deg2rad(np.asarray(pose.get("rotation_vector_deg", [0.0, 0.0, -90.0]), dtype=np.float64))
    
    if t.shape != (3,) or r.shape != (3,) or not np.isfinite(t).all() or not np.isfinite(r).all():
        raise ValueError(f"Bin {cfg['tag_id']} bin_pose_in_tag must contain finite 3-element values.")
        
    R_bin, _ = cv2.Rodrigues(r)
    R_cam, _ = cv2.Rodrigues(tag["rvec"])
    z_axis = R_cam @ R_bin[:, 2]
    
    v_cam = (R_cam @ ((R_bin @ vertices.T).T + t).T).T + np.asarray(tag["tvec"], dtype=np.float64).reshape(1, 3)
    return v_cam, faces, z_axis

def _project_points(points, K, dist):
    proj, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64), np.zeros(3), np.zeros(3), K, dist)
    return proj.reshape(-1, 2)

def _project_bin_roi(shape, K, dist, v_cam):
    rim = np.asarray(v_cam[:4], dtype=np.float64)
    if len(rim) != 4 or not np.all(rim[:, 2] > 1e-6): 
        return np.zeros(shape, dtype=bool)
        
    proj = _project_points(rim, K, dist)
    if not np.isfinite(proj).all(): 
        return np.zeros(shape, dtype=bool)
        
    h, w = shape
    proj = np.clip(proj, [-2 * w, -2 * h], [3 * w, 3 * h])
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(proj).astype(np.int32), 1)
    return mask.astype(bool)

def _mask_apriltag_corners(shape, tags, scale=1.15):
    mask = np.zeros(shape, dtype=np.uint8)
    h, w = shape
    for tag in tags:
        c = np.asarray(tag["corners"], dtype=np.float32).reshape(-1, 2)
        if c.shape != (4, 2) or not np.isfinite(c).all(): 
            continue
        expanded = c.mean(axis=0) + (c - c.mean(axis=0)) * scale
        cv2.fillConvexPoly(mask, np.rint(np.clip(expanded, [-2 * w, -2 * h], [3 * w, 3 * h])).astype(np.int32), 1)
    return mask.astype(bool)

def detect_apriltag_poses(bgr, K, dist, tag_size_m=0.06):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0: 
        return []
        
    half = tag_size_m / 2.0
    obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
    
    tags = []
    for i, tid in enumerate(ids.flatten()):
        success, rvec, tvec = cv2.solvePnP(obj_pts, corners[i][0], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if success:
            tags.append({"id": int(tid), "rvec": rvec, "tvec": tvec, "corners": corners[i][0]})
    return tags

def detect_bin_walls(color_image, depth_image, intrinsics, bin_geometry=None):
    color, depth = np.asarray(color_image), np.asarray(depth_image)
    keep = np.isfinite(depth) & (depth > 0)
    f_color, f_depth = color.copy(), depth.copy()
    
    bins, tag_size_m = _load_bin_library(str(BIN_CONFIG_PATH.resolve()))
    K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]], dtype=np.float64)
    dist = np.asarray(getattr(intrinsics, "coeffs", np.zeros(5)), dtype=np.float64).reshape(-1)
    
    tags = detect_apriltag_poses(color.copy(), K, dist, tag_size_m)
    tag_mask = _mask_apriltag_corners(depth.shape, tags)
    supported = [t for t in tags if int(t["id"]) in bins]
    
    if supported:
        tag = max(supported, key=lambda t: cv2.contourArea(np.asarray(t["corners"], dtype=np.float32)))
        v_cam, faces, z_axis = _mesh_for_detected_bin(tag, bins[int(tag["id"])])
        R, _ = cv2.Rodrigues(tag["rvec"])
        t_cam = np.eye(4, dtype=np.float64)
        t_cam[:3, :3], t_cam[:3, 3] = R, np.asarray(tag["tvec"], dtype=np.float64).ravel()
        geometry = {
            "tag_id": int(tag["id"]), "bin_name": bins[int(tag["id"])].get("name", f"bin {tag['id']}"),
            "tag_pose_camera": t_cam, "vertices_camera": v_cam, "z_axis_camera": z_axis, "faces": faces, "tag_detected": True
        }
    elif isinstance(bin_geometry, dict) and "vertices_camera" in bin_geometry:
        geometry = {**bin_geometry, "tag_detected": False}
    else:
        return f_color, f_depth, keep, {"tag_id": None, "tag_detected": False}
        
    roi = _project_bin_roi(depth.shape, K, dist, geometry["vertices_camera"])
    keep &= roi & ~tag_mask
    f_color[~keep] = 0
    f_depth[~keep] = 0
    return f_color, f_depth, keep, geometry

# endregion

# region  FastSAM

def segment_valid_objects(model, color_image, valid_mask, device, min_seed_overlap=0.2, imgsz=1024, conf=0.7, iou=0.9):
    """Return merged masks and their highest FastSAM proposal confidences."""
    height, width = valid_mask.shape
    sel_masks, sel_confs = [], []
    if not np.any(valid_mask):
        return sel_masks, sel_confs

    results = model(color_image, device=device, retina_masks=True, imgsz=imgsz,
        conf=conf, iou=iou, verbose=False)
    
    if not results or results[0].masks is None:
        return sel_masks, sel_confs

    proposal_masks = results[0].masks.data.detach().cpu().numpy()
    proposal_confs = results[0].boxes.conf.detach().cpu().numpy()

    for proposal, confidence in zip(proposal_masks, proposal_confs):
        if proposal.shape != (height, width):
            proposal = cv2.resize(
                proposal.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            proposal = proposal > 0.5

        proposal_area = np.count_nonzero(proposal)
        if proposal_area == 0:
            continue
        overlap = np.count_nonzero(proposal & valid_mask)
        if overlap / proposal_area >= min_seed_overlap:
            sel_masks.append(proposal)
            sel_confs.append(float(confidence))

    return cluster_object_masks(sel_masks,sel_confs, iou_threshold=0.5,
        containment_threshold=0.85, max_area_ratio=2.0)

def cluster_object_masks(masks, confidences, iou_threshold=0.5, 
                         containment_threshold=0.85, max_area_ratio=2.0):
    """Merge highly overlapping FastSAM proposals before OBB generation.

    Similar-sized proposals are grouped by mask IoU. A nested proposal is
    grouped by containment only when the masks have comparable areas; this
    avoids absorbing a small object into a much larger scene mask.
    """
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    mask_confidences = [
        (mask, float(confidence))
        for mask, confidence in zip(masks, confidences)
        if np.any(mask)
    ]
    masks = [mask for mask, _ in mask_confidences]
    confidences = [confidence for _, confidence in mask_confidences]

    parent = list(range(len(masks)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    areas = [int(np.count_nonzero(mask)) for mask in masks]
    for first in range(len(masks)):
        for second in range(first + 1, len(masks)):
            intersection = int(np.count_nonzero(masks[first] & masks[second]))
            if intersection == 0:
                continue

            union_area = areas[first] + areas[second] - intersection
            iou = intersection / union_area
            smaller_area = min(areas[first], areas[second])
            containment = intersection / smaller_area
            area_ratio = max(areas[first], areas[second]) / smaller_area
            duplicate = iou >= iou_threshold or (
                containment >= containment_threshold and area_ratio <= max_area_ratio
            )
            if duplicate:
                union(first, second)

    clusters = {}
    cluster_confidences = {}
    for index, (mask, confidence) in enumerate(zip(masks, confidences)):
        root = find(index)
        if root not in clusters:
            clusters[root] = mask.copy()
            cluster_confidences[root] = confidence
        else:
            clusters[root] |= mask
            cluster_confidences[root] = max(cluster_confidences[root], confidence)
    return list(clusters.values()), list(cluster_confidences.values())

# endregion