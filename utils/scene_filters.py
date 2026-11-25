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
def fit_dominant_plane(
    points,
    ransac_iterations=1000,
    distance_threshold=0.005,
    min_inlier_ratio=0.1,
    max_points=50000,
    max_tilt_deg=55.0,
):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        raise ValueError("At least three valid points are required for RANSAC.")

    min_z_component = float(np.cos(np.deg2rad(max_tilt_deg))) if max_tilt_deg is not None else 0.0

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
        if abs(float(normal[2])) < min_z_component:
            continue

        inliers = np.abs((points - a) @ normal) <= distance_threshold
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < max(3, int(len(points) * min_inlier_ratio)):
        raise RuntimeError("RANSAC did not find a dominant table plane within the allowed camera-Z tilt.")

    inlier_pts = points[best_inliers]
    origin = inlier_pts.mean(axis=0)

    _, _, Vt = np.linalg.svd(inlier_pts - origin, full_matrices=False)
    normal = Vt[-1]
    normal /= np.linalg.norm(normal)
    if abs(float(normal[2])) < min_z_component:
        raise RuntimeError("Refined plane normal is nearly perpendicular to camera Z (likely a wall).")

    view_vec = -origin
    if np.linalg.norm(view_vec) > 1e-8:
        view_vec /= np.linalg.norm(view_vec)
        if np.dot(normal, view_vec) < 0:
            normal = -normal

    return origin.astype(np.float32), normal.astype(np.float32)

def apply_table_filter(
    color_image, depth_image, intrinsics, depth_scale, table_plane=None, ransac_thres=0.005, max_tilt_deg=55.0):
    """Filter aligned RGB/depth frames and return the plane for reuse."""
    # For table mode, we fit a dominant plane and keep points above it.
    points, rows, columns, _ = depth_to_point_cloud(
        depth_image, intrinsics, depth_scale
    )
    if table_plane is None:
        table_plane = fit_dominant_plane(points, max_tilt_deg=max_tilt_deg)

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


def inset_bin_roi_mask(shape, intrinsics, scene_geometry, rim_inset_m=0.02):
    """Return a 2D boolean mask of the bin interior with the top rim inset by ``rim_inset_m``."""
    rim = np.asarray(scene_geometry["vertices_camera"][:4], dtype=np.float64)
    if len(rim) != 4:
        return np.ones(shape[:2], dtype=bool)

    center = rim.mean(axis=0)
    inset_rim = rim.copy()
    for i in range(4):
        vec = center - rim[i]
        dist_m = float(np.linalg.norm(vec))
        if dist_m > 1e-6:
            inset_rim[i] = rim[i] + vec * min(rim_inset_m / dist_m, 0.45)

    K = np.array(
        [[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]],
        dtype=np.float64,
    )
    dist = np.asarray(getattr(intrinsics, "coeffs", np.zeros(5)), dtype=np.float64).reshape(-1)
    return _project_bin_roi(shape[:2], K, dist, inset_rim)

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

def detect_bin_walls(color_image, depth_image, intrinsics, bin_geometry=None, part_name=None):
    color, depth = np.asarray(color_image), np.asarray(depth_image)
    keep = np.isfinite(depth) & (depth > 0)
    f_color, f_depth = color.copy(), depth.copy()
    
    bins, tag_size_m = _load_bin_library(str(BIN_CONFIG_PATH.resolve()))
    K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]], dtype=np.float64)
    dist = np.asarray(getattr(intrinsics, "coeffs", np.zeros(5)), dtype=np.float64).reshape(-1)
    
    tags = detect_apriltag_poses(color.copy(), K, dist, tag_size_m)
    tag_mask = _mask_apriltag_corners(depth.shape, tags)
    supported = [t for t in tags if int(t["id"]) in bins]

    if part_name is not None:
        requested = str(part_name).strip()
        matching_tag_ids = {
            tid for tid, cfg in bins.items()
            if str(cfg.get("part", "")).strip() == requested
        }
        if not matching_tag_ids:
            raise ValueError(f"Unknown part '{part_name}' in {BIN_CONFIG_PATH.name}.")
        supported = [t for t in supported if int(t["id"]) in matching_tag_ids]
    
    if supported:
        tag = max(supported, key=lambda t: cv2.contourArea(np.asarray(t["corners"], dtype=np.float32)))
        bin_cfg = bins[int(tag["id"])]
        v_cam, faces, z_axis = _mesh_for_detected_bin(tag, bin_cfg)
        R, _ = cv2.Rodrigues(tag["rvec"])
        t_cam = np.eye(4, dtype=np.float64)
        t_cam[:3, :3], t_cam[:3, 3] = R, np.asarray(tag["tvec"], dtype=np.float64).ravel()
        geometry = {
            "tag_id": int(tag["id"]),
            "bin_name": bin_cfg.get("name", f"bin {tag['id']}"),
            "part": bin_cfg.get("part", ""),
            "tag_pose_camera": t_cam,
            "vertices_camera": v_cam,
            "z_axis_camera": z_axis,
            "faces": faces,
            "tag_detected": True,
        }
    elif part_name is None and isinstance(bin_geometry, dict) and "vertices_camera" in bin_geometry:
        geometry = {**bin_geometry, "tag_detected": False}
    else:
        return f_color, f_depth, keep, {"tag_id": None, "part": part_name, "tag_detected": False}
        
    roi = _project_bin_roi(depth.shape, K, dist, geometry["vertices_camera"])
    keep &= roi & ~tag_mask
    f_color[~keep] = 0
    f_depth[~keep] = 0
    return f_color, f_depth, keep, geometry


def _project_bin_mesh_mask(shape, K, dist, v_cam, faces=None):
    """Project all 3D synthetic bin vertices/faces onto a 2D boolean image mask."""
    v_cam = np.asarray(v_cam, dtype=np.float64)
    if v_cam.ndim != 2 or v_cam.shape[1] != 3 or not np.all(v_cam[:, 2] > 1e-6):
        return np.zeros(shape[:2], dtype=bool)

    proj = _project_points(v_cam, K, dist)
    if not np.isfinite(proj).all():
        return np.zeros(shape[:2], dtype=bool)

    h, w = shape[:2]
    proj_i32 = np.rint(np.clip(proj, [-2 * w, -2 * h], [3 * w, 3 * h])).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    if faces is not None:
        for face in np.asarray(faces, dtype=np.int32):
            cv2.fillConvexPoly(mask, proj_i32[face], 1)
    if len(proj_i32) >= 4:
        cv2.fillConvexPoly(mask, proj_i32[:4], 1)
    hull = cv2.convexHull(proj_i32[:8] if len(proj_i32) >= 8 else proj_i32)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def detect_bin_latch_pose(color_image, intrinsics, part_name=None):
    """Detect the side AprilTag (odd ID) for a bin and return its rim latching pose and synthetic bin geometry in the camera frame."""
    color = np.asarray(color_image)
    bins, tag_size_m = _load_bin_library(str(BIN_CONFIG_PATH.resolve()))
    side_bins = {int(cfg.get("side_tag_id", tid + 1)): cfg for tid, cfg in bins.items()}

    if part_name is not None:
        requested = str(part_name).strip()
        side_bins = {
            side_tid: cfg for side_tid, cfg in side_bins.items()
            if str(cfg.get("part", "")).strip() == requested
        }
        if not side_bins:
            raise ValueError(f"Unknown part '{part_name}' in {BIN_CONFIG_PATH.name}.")

    K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]], dtype=np.float64)
    dist = np.asarray(getattr(intrinsics, "coeffs", np.zeros(5)), dtype=np.float64).reshape(-1)

    tags = detect_apriltag_poses(color.copy(), K, dist, tag_size_m)
    supported = [t for t in tags if int(t["id"]) in side_bins]
    if not supported:
        target_desc = f" for part '{part_name}'" if part_name else ""
        raise RuntimeError(f"Requested bin side AprilTag{target_desc} was not detected in the frame.")

    tag = max(supported, key=lambda t: cv2.contourArea(np.asarray(t["corners"], dtype=np.float32)))
    side_tag_id = int(tag["id"])
    bin_cfg = side_bins[side_tag_id]

    R_tag, _ = cv2.Rodrigues(tag["rvec"])
    t_tag = np.asarray(tag["tvec"], dtype=np.float64).ravel()
    tag_pose_camera = np.eye(4, dtype=np.float64)
    tag_pose_camera[:3, :3] = R_tag
    tag_pose_camera[:3, 3] = t_tag

    offset_in_tag = np.asarray(bin_cfg.get("latch_offset_in_tag_m", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    latch_position_cam = t_tag + R_tag @ offset_in_tag

    # Orientation perpendicular to the side AprilTag (approach along -Z_tag into the bin face, +Y up)
    x_axis = -R_tag[:, 0]
    y_axis = R_tag[:, 1]
    z_axis = -R_tag[:, 2]
    latch_pose_camera = np.eye(4, dtype=np.float64)
    latch_pose_camera[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    latch_pose_camera[:3, 3] = latch_position_cam

    # Reconstruct synthetic 3D bin mesh anchored at the front-top rim latching point
    dims = bin_cfg.get("dimensions", {})
    params = bin_cfg.get("parameters", {})
    vertices_local, faces = generate_bin_mesh(**dims, **params)
    length = float(dims.get("length", 0.40))
    width = float(dims.get("width", 0.30))
    latch_anchor_local = np.array([length, width / 2.0, 0.0], dtype=np.float64)
    # Bin axes in camera frame: +X_bin = +Z_tag (front wall normal), +Y_bin = +X_tag (right), +Z_bin = +Y_tag (up)
    R_bin_cam = np.column_stack((R_tag[:, 2], R_tag[:, 0], R_tag[:, 1]))
    vertices_camera = (R_bin_cam @ (vertices_local - latch_anchor_local).T).T + latch_position_cam.reshape(1, 3)
    bin_mask = _project_bin_mesh_mask(color.shape[:2], K, dist, vertices_camera, faces)

    return {
        "side_tag_id": side_tag_id,
        "tag_id": int(bin_cfg["tag_id"]),
        "bin_name": bin_cfg.get("name", f"bin {bin_cfg['tag_id']}"),
        "part": bin_cfg.get("part", ""),
        "tag_pose_camera": tag_pose_camera,
        "latch_pose_camera": latch_pose_camera,
        "vertices_camera": vertices_camera,
        "faces": faces,
        "z_axis_camera": R_bin_cam[:, 2],
        "bin_mask": bin_mask,
    }

# endregion

# region  FastSAM

def apply_clahe_bgr(color_image, clip_limit=2.5, tile_grid_size=(8, 8)):
    """Enhance local contrast on the luminance (L) channel in LAB space for a BGR uint8 image."""
    bgr = np.asarray(color_image)
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return bgr
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    l_eq = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def segment_valid_objects(
    model,
    color_image,
    valid_mask,
    device,
    min_seed_overlap=0.2,
    imgsz=1024,
    conf=0.7,
    iou=0.9,
    use_clahe=False,
    clahe_clip_limit=2.5,
    clahe_tile_grid_size=(8, 8),
    roi_pad=3
):
    """Run FastSAM on the cropped valid_mask ROI and return merged full-resolution masks and confidences."""
    valid_mask = np.asarray(valid_mask, dtype=bool)
    height, width = valid_mask.shape
    sel_masks, sel_confs = [], []
    if not np.any(valid_mask):
        return sel_masks, sel_confs

    # Crop tightly to the valid ROI bounding box (+ small padding) for higher effective resolution & speed
    rows, cols = np.nonzero(valid_mask)
    y0 = max(0, int(rows.min()) - int(roi_pad))
    y1 = min(height, int(rows.max()) + 1 + int(roi_pad))
    x0 = max(0, int(cols.min()) - int(roi_pad))
    x1 = min(width, int(cols.max()) + 1 + int(roi_pad))
    crop_h, crop_w = y1 - y0, x1 - x0

    roi_color = np.asarray(color_image)[y0:y1, x0:x1]
    roi_valid = valid_mask[y0:y1, x0:x1]

    sam_input = (
        apply_clahe_bgr(roi_color, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
        if use_clahe
        else roi_color
    )
    results = model(sam_input, device=device, retina_masks=True, imgsz=imgsz,
        conf=conf, iou=iou, verbose=False)
    
    if not results or results[0].masks is None:
        return sel_masks, sel_confs

    proposal_masks = results[0].masks.data.detach().cpu().numpy()
    proposal_confs = results[0].boxes.conf.detach().cpu().numpy()

    for proposal, confidence in zip(proposal_masks, proposal_confs):
        if proposal.shape != (crop_h, crop_w):
            proposal = cv2.resize(
                proposal.astype(np.uint8),
                (crop_w, crop_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            proposal = proposal > 0.5

        proposal_area = np.count_nonzero(proposal)
        if proposal_area == 0:
            continue
        overlap = np.count_nonzero(proposal & roi_valid)
        if overlap / proposal_area >= min_seed_overlap:
            full_mask = np.zeros((height, width), dtype=bool)
            full_mask[y0:y1, x0:x1] = proposal
            sel_masks.append(full_mask)
            sel_confs.append(float(confidence))
    #return sel_masks, sel_confs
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


def filter_bin_background_objects(
    object_pcs,
    object_scores,
    object_masks,
    scene_geometry,
    keep_mask,
    camera_to_planner,
    max_bin_extent_ratio=0.75,
    max_mask_coverage=0.50,
    max_floor_z_m=0.015,
    max_floor_thickness_m=0.015,
    min_floor_mask_coverage=0.20,
    rim_margin_m=0.03,
):
    """Discard segmented objects that belong to the bin floor/rim/background rather than a graspable part."""
    if not object_pcs or not isinstance(scene_geometry, dict) or "vertices_camera" not in scene_geometry:
        return object_pcs, object_scores, object_masks

    valid_area = int(np.count_nonzero(keep_mask))

    # Compute bin floor XY axes and dimensions in planner coordinates (floor_bot = vertices[4:8], z = 0)
    vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
    bin_pts_planner = (vertices @ camera_to_planner[:3, :3].T) + camera_to_planner[:3, 3]
    floor_idx = slice(4, 8) if len(bin_pts_planner) >= 8 else slice(0, 4)
    floor_pts = bin_pts_planner[floor_idx]
    floor_z = float(floor_pts[:, 2].mean())
    if scene_geometry.get("tag_pose_camera") is not None:
        tag_pos_cam = np.asarray(scene_geometry["tag_pose_camera"], dtype=np.float64)[:3, 3]
        rim_z = float((camera_to_planner[:3, :3] @ tag_pos_cam + camera_to_planner[:3, 3])[2])
    else:
        rim_z = float(bin_pts_planner[:4, 2].mean())
    x_vec = floor_pts[1, :2] - floor_pts[0, :2]
    y_vec = floor_pts[3, :2] - floor_pts[0, :2]
    bin_length = float(np.linalg.norm(x_vec))
    bin_width = float(np.linalg.norm(y_vec))
    x_dir = x_vec / max(bin_length, 1e-8)
    y_dir = y_vec / max(bin_width, 1e-8)

    kept_pcs, kept_scores, kept_masks = [], [], []
    for idx, (pc, score, mask) in enumerate(zip(object_pcs, object_scores, object_masks)):
        mask_area = int(np.count_nonzero(mask))
        mask_coverage = (mask_area / valid_area) if valid_area > 0 else 0.0
        if mask_coverage >= max_mask_coverage:
            print(
                f"Discarding segmented object {idx}: mask covers "
                f"{100.0 * mask_coverage:.1f}% of bin ROI (background/bin)."
            )
            continue

        obj_pts = (np.asarray(pc, dtype=np.float64) @ camera_to_planner[:3, :3].T) + camera_to_planner[:3, 3]
        proj_x = obj_pts[:, :2] @ x_dir
        proj_y = obj_pts[:, :2] @ y_dir
        obj_len = float(np.percentile(proj_x, 98.0) - np.percentile(proj_x, 2.0))
        obj_wid = float(np.percentile(proj_y, 98.0) - np.percentile(proj_y, 2.0))

        if (
            (bin_length > 1e-6 and obj_len >= max_bin_extent_ratio * bin_length)
            or (bin_width > 1e-6 and obj_wid >= max_bin_extent_ratio * bin_width)
        ):
            print(
                f"Discarding segmented object {idx}: 3D extent "
                f"({obj_len:.3f}m x {obj_wid:.3f}m) matches bin wall/floor dimension "
                f"({bin_length:.3f}m x {bin_width:.3f}m)."
            )
            continue

        # Discard rim-associated artifacts within rim_margin_m below (or above) the AprilTag Z
        z_vals = obj_pts[:, 2]
        z_median = float(np.median(z_vals))
        if rim_margin_m is not None and rim_z > floor_z and z_median >= (rim_z - float(rim_margin_m)):
            print(
                f"Discarding segmented object {idx}: rim artifact "
                f"(median_z={z_median:.3f}m >= tag_z - {rim_margin_m:.3f}m = {rim_z - float(rim_margin_m):.3f}m)."
            )
            continue

        # Discard flat patches lying on the bin floor plane (z ≈ 0 in planner frame)
        z_spread = float(np.percentile(z_vals, 90.0) - np.percentile(z_vals, 10.0))
        is_flat_on_floor = z_median <= max_floor_z_m and z_spread <= max_floor_thickness_m
        is_large_patch = (
            mask_coverage >= min_floor_mask_coverage
            or (bin_length > 1e-6 and obj_len >= 0.50 * bin_length)
            or (bin_width > 1e-6 and obj_wid >= 0.50 * bin_width)
        )
        if is_flat_on_floor and is_large_patch:
            print(
                f"Discarding segmented object {idx}: flat bin-floor patch "
                f"(median_z={z_median:.3f}m, spread={z_spread:.3f}m, coverage={100.0 * mask_coverage:.1f}%)."
            )
            continue

        kept_pcs.append(pc)
        kept_scores.append(score)
        kept_masks.append(mask)

    return kept_pcs, kept_scores, kept_masks


def project_unsegmented_to_bin_floor(
    filtered_depth,
    object_masks,
    scene_geometry,
    intrinsics,
    depth_scale=1.0,
    max_height_above_floor_m=0.03,
):
    """Ground unsegmented depth pixels within max_height_above_floor_m above the synthetic bin floor onto the floor plane."""
    depth_out = np.asarray(filtered_depth).copy()
    if not isinstance(scene_geometry, dict) or not {"vertices_camera", "z_axis_camera"}.issubset(scene_geometry):
        return depth_out

    vertices = np.asarray(scene_geometry["vertices_camera"], dtype=np.float64)
    if vertices.ndim != 2 or len(vertices) < 8:
        return depth_out

    floor_origin = vertices[4:8].mean(axis=0)
    floor_normal = np.asarray(scene_geometry["z_axis_camera"], dtype=np.float64)
    n_norm = np.linalg.norm(floor_normal)
    if n_norm < 1e-8 or not np.isfinite(floor_origin).all() or not np.isfinite(floor_normal).all():
        return depth_out
    floor_normal = floor_normal / n_norm
    if np.dot(floor_normal, vertices[:4].mean(axis=0) - floor_origin) < 0:
        floor_normal = -floor_normal

    all_objects = np.zeros(depth_out.shape, dtype=bool)
    for mask in object_masks or []:
        all_objects |= np.asarray(mask, dtype=bool)

    unseg_mask = np.isfinite(depth_out) & (depth_out > 0) & ~all_objects
    rows, cols = np.nonzero(unseg_mask)
    if len(rows) == 0:
        return depth_out

    rays = np.column_stack(
        (
            (cols.astype(np.float64) - intrinsics.ppx) / intrinsics.fx,
            (rows.astype(np.float64) - intrinsics.ppy) / intrinsics.fy,
            np.ones(len(rows), dtype=np.float64),
        )
    )
    z_curr = depth_out[rows, cols].astype(np.float64) * float(depth_scale)
    pts_curr = rays * z_curr[:, None]
    height_above_floor = (pts_curr - floor_origin) @ floor_normal

    denom = rays @ floor_normal
    numer = float(np.dot(floor_origin, floor_normal))
    valid = (height_above_floor <= float(max_height_above_floor_m)) & (np.abs(denom) > 1e-6)
    z_floor = np.zeros(len(rows), dtype=np.float64)
    z_floor[valid] = numer / denom[valid]
    valid &= np.isfinite(z_floor) & (z_floor > 0)

    depth_out[rows[valid], cols[valid]] = (z_floor[valid] / float(depth_scale)).astype(depth_out.dtype)
    return depth_out

# endregion

# region Fast-FoundationStereo

FFS_HF_REPO_ID = "nvidia/c-fast-foundationstereo"
FFS_HF_ONNX_FILENAME = "onnx/c_fast_foundationstereo_bp2_dynbatch_480x736.onnx"
FFS_MODEL_HEIGHT = 480
FFS_MODEL_WIDTH = 736
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def download_ffs_model(repo_id=FFS_HF_REPO_ID, filename=FFS_HF_ONNX_FILENAME):
    """Download the Fast-FoundationStereo ONNX model from Hugging Face and verify it."""
    import onnx
    from huggingface_hub import hf_hub_download

    onnx_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    onnx.checker.check_model(onnx.load(str(onnx_path), load_external_data=False))
    print(f"Fast-FoundationStereo model: {onnx_path}")
    return onnx_path


class FastFoundationStereo:
    """Fast-FoundationStereo ONNX model run with ONNX Runtime (CUDA if available).

    Call with two NCHW tensors from ``preprocess_stereo_image`` to get a
    (480, 736) disparity map in model pixels.
    """

    def __init__(self, onnx_path=None, warmup=True):
        import onnxruntime as ort

        onnx_path = onnx_path or download_ffs_model()
        ort.set_default_logger_severity(3)
        providers = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append((
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"},
            ))
        else:
            print("WARNING: CUDAExecutionProvider not available, running FFS on CPU.")
        providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)
        inputs = self.session.get_inputs()
        self.left_name, self.right_name = inputs[0].name, inputs[1].name
        self.output_name = self.session.get_outputs()[0].name
        if warmup:
            self.warmup()

    def __call__(self, left_tensor, right_tensor):
        out = self.session.run(
            [self.output_name], {self.left_name: left_tensor, self.right_name: right_tensor}
        )
        return np.squeeze(out[0]).astype(np.float32)

    def warmup(self):
        """Run one dummy inference so the first real frame is not slowed by CUDA setup."""
        dummy = np.zeros((1, 3, FFS_MODEL_HEIGHT, FFS_MODEL_WIDTH), dtype=np.float32)
        self(dummy, dummy)


def preprocess_stereo_image(image):
    """Resize an 8-bit IR (or BGR) image to the FFS input size and return a normalized NCHW tensor."""
    resized = cv2.resize(image, (FFS_MODEL_WIDTH, FFS_MODEL_HEIGHT), interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        rgb = np.repeat(resized[:, :, None], 3, axis=2)
    else:
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0
    tensor = (tensor - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(tensor, dtype=np.float32)


def disparity_to_depth(disparity, width, height, fx, baseline_m, min_disparity=0.5):
    """Resize model disparity to the camera resolution and convert it to metric depth (m)."""
    disp = cv2.resize(disparity, (width, height), interpolation=cv2.INTER_LINEAR)
    # Disparity is measured in model pixels; rescale horizontally to camera pixels.
    disp *= float(width) / float(FFS_MODEL_WIDTH)
    valid = np.isfinite(disp) & (disp >= min_disparity)
    depth_m = np.zeros_like(disp, dtype=np.float32)
    depth_m[valid] = (fx * baseline_m) / disp[valid]
    return depth_m


def ffs_depth_from_stereo(model, left_image, right_image, intrinsics, baseline_m):
    """Predict a metric depth image (m) in the left camera frame from a rectified stereo pair."""
    disparity = model(preprocess_stereo_image(left_image), preprocess_stereo_image(right_image))
    return disparity_to_depth(disparity, intrinsics.width, intrinsics.height, intrinsics.fx, baseline_m)


def align_depth_to_color(depth_m, source_intrinsics, target_intrinsics, extrinsics_to_color):
    """Reproject a metric depth map from a source (IR1) camera frame into the color camera frame."""
    points, _, _, _ = depth_to_point_cloud(depth_m, source_intrinsics, depth_scale=1.0)
    if len(points) == 0:
        return np.zeros((target_intrinsics.height, target_intrinsics.width), dtype=np.float32)

    R = np.asarray(extrinsics_to_color.rotation, dtype=np.float32).reshape(3, 3)
    t = np.asarray(extrinsics_to_color.translation, dtype=np.float32).reshape(1, 3)
    pts_color = points @ R.T + t

    valid_z = pts_color[:, 2] > 1e-6
    pts_color = pts_color[valid_z]
    u = np.rint(pts_color[:, 0] * target_intrinsics.fx / pts_color[:, 2] + target_intrinsics.ppx).astype(np.int32)
    v = np.rint(pts_color[:, 1] * target_intrinsics.fy / pts_color[:, 2] + target_intrinsics.ppy).astype(np.int32)

    in_bounds = (u >= 0) & (u < target_intrinsics.width) & (v >= 0) & (v < target_intrinsics.height)
    u, v, z = u[in_bounds], v[in_bounds], pts_color[in_bounds, 2]

    # Sort far-to-near so nearer points overwrite farther ones at the same pixel
    order = np.argsort(z)[::-1]
    aligned_depth = np.zeros((target_intrinsics.height, target_intrinsics.width), dtype=np.float32)
    aligned_depth[v[order], u[order]] = z[order]
    return aligned_depth


def ffs_point_cloud(model, left_image, right_image, intrinsics, baseline_m):
    """Fast-FoundationStereo point cloud in the left camera frame.

    Returns (points (N, 3), rows, columns, depth_m) where rows/columns index the
    left image pixels of each point.
    """
    depth_m = ffs_depth_from_stereo(model, left_image, right_image, intrinsics, baseline_m)
    points, rows, columns, _ = depth_to_point_cloud(depth_m, intrinsics, depth_scale=1.0)
    return points, rows, columns, depth_m

# endregion