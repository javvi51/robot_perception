"""Segment cylindrical hoses from Fast-FoundationStereo depth and estimate 3D poses.

Uses the Intel RealSense + Fast-FoundationStereo pipeline from
``utils/test_foundstereo.py`` and ``utils/scene_filters.py`` to capture a
metric depth image, then segments individual hoses using geometric rules:

1. Compute surface normals and mean curvature from Sobel/Laplacian gradients.
2. Mask out depth discontinuities and high-negative-curvature boundary valleys.
3. Keep smooth cylindrical ridge regions consistent with the known hose diameter.
4. Thin the ridge mask to 1D centerlines (Zhang-Suen thinning) and split into
   connected hose instances.
5. Dilate each 1D centerline back by the projected hose radius ``(fx * R / Z)``.
6. Back-project each segmented hose + centerline to 3D and visualize in viser.
"""

import argparse
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
import trimesh
import viser

UTILS_DIR = Path(__file__).resolve().parent
REPO_ROOT = UTILS_DIR.parent
DEFAULT_HOSE_MODEL = REPO_ROOT / "assets" / "hoses" / "part_c_new.stl"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from scene_filters import (
    FastFoundationStereo,
    apply_table_filter,
    depth_to_point_cloud,
    ffs_depth_from_stereo,
)
from test_foundstereo import RealSenseStereoCamera

HOSE_PALETTE = [
    (230, 57, 70),
    (42, 157, 143),
    (233, 196, 106),
    (69, 123, 157),
    (244, 162, 97),
    (155, 93, 229),
    (0, 187, 249),
    (241, 91, 181),
]


# region Geometry & Curvature
def compute_normals_and_curvature(depth_m: np.ndarray, intrinsics, smooth_ksize: int = 5):
    """Compute depth gradient magnitude, unit surface normals, and metric mean curvature.

    Returns:
        grad_mag: (H, W) float32 depth gradient magnitude (m/px).
        normals: (H, W, 3) float32 unit surface normals pointing toward the camera.
        mean_curvature: (H, W) float32 mean curvature H in 1/m (positive on ridges,
            strongly negative in valleys).
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if smooth_ksize >= 3:
        depth_smooth = cv2.GaussianBlur(depth, (smooth_ksize, smooth_ksize), 0.0)
    else:
        depth_smooth = depth

    # Sobel 3x3 has sum-of-weights 8, so dividing by 8 yields m/px.
    dz_du = cv2.Sobel(depth_smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dz_dv = cv2.Sobel(depth_smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_mag = np.hypot(dz_du, dz_dv)

    safe_z = np.where(depth_smooth > 1e-4, depth_smooth, 1.0)
    fx = float(intrinsics.fx)
    fy = float(intrinsics.fy)

    # Surface normal n ~ (dz/dx, dz/dy, -1) normalized.
    nx = dz_du * (fx / safe_z)
    ny = dz_dv * (fy / safe_z)
    nz = np.full_like(safe_z, -1.0)
    norm = np.sqrt(nx * nx + ny * ny + 1.0)
    nx /= norm
    ny /= norm
    nz /= norm
    normals = np.stack((nx, ny, nz), axis=-1)

    # Mean curvature H = 0.5 * div(n) in metric coordinates (1/m).
    # For a cylinder of radius R, the spine ridge has H ~ +0.5 / R,
    # whereas valleys between touching hoses have H << 0.
    dnx_du = cv2.Sobel(nx, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dny_dv = cv2.Sobel(ny, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    du_m = safe_z / fx
    dv_m = safe_z / fy
    mean_curvature = 0.5 * ((dnx_du / du_m) + (dny_dv / dv_m))

    # Blend with Laplacian sign check to suppress noisy single-pixel spikes.
    lap = cv2.Laplacian(depth_smooth, cv2.CV_32F, ksize=3)
    mean_curvature = np.where(np.isfinite(lap), mean_curvature, 0.0)

    return grad_mag, normals, mean_curvature


# endregion


# region Hose Segmentation
def segment_hoses_from_depth(
    depth_m: np.ndarray,
    intrinsics,
    hose_diameter_m: float = 0.025,
    z_min: float = 0.15,
    z_max: float = 1.50,
    depth_jump_thresh: float = 0.008,
    valley_curvature_factor: float = -0.35,
    min_ridge_curvature_factor: float = 0.12,
    min_centerline_px: int = 25,
    valid_mask: np.ndarray | None = None,
):
    """Segment a metric depth map into individual cylindrical hoses.

    Args:
        depth_m: (H, W) metric depth map in meters.
        intrinsics: Camera intrinsics with fx, fy, ppx, ppy, width, height.
        hose_diameter_m: Known outer diameter of the hoses in meters.
        z_min: Minimum valid depth (m).
        z_max: Maximum valid depth (m).
        depth_jump_thresh: Sobel depth gradient threshold (m/px) for boundaries.
        valley_curvature_factor: Threshold multiplier on (1 / R) below which
            negative mean curvature is treated as a boundary valley.
        min_ridge_curvature_factor: Threshold multiplier on (1 / R) above which
            positive mean curvature is kept as a cylindrical spine ridge.
        min_centerline_px: Minimum number of pixels for a valid 1D centerline.

    Returns:
        instances: List of dicts, each with ``id``, ``mask``, ``centerline``,
            ``radius_px``, and ``median_depth_m``.
        debug: Dict with intermediate maps (``grad_mag``, ``mean_curvature``,
            ``ridge_mask``, ``skeleton``).
    """
    hose_radius_m = max(hose_diameter_m * 0.5, 1e-4)
    valid = np.isfinite(depth_m) & (depth_m > z_min) & (depth_m < z_max)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)

    grad_mag, normals, mean_curvature = compute_normals_and_curvature(depth_m, intrinsics)

    valley_thresh = valley_curvature_factor / hose_radius_m
    ridge_thresh = min_ridge_curvature_factor / hose_radius_m

    # 1. Remove depth discontinuities and high-curvature valleys.
    non_boundary = valid & (grad_mag <= depth_jump_thresh) & (mean_curvature >= valley_thresh)

    # 2. Keep smooth cylindrical ridges (suppresses flat background planes where H ~ 0).
    ridge_mask = non_boundary & (mean_curvature >= ridge_thresh)

    # Morphological cleanup before thinning so centerlines are clean 1D curves.
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ridge_u8 = cv2.morphologyEx(ridge_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel_clean)
    ridge_u8 = cv2.morphologyEx(ridge_u8, cv2.MORPH_CLOSE, kernel_clean)

    # 3. Extract 1D centerlines via Zhang-Suen thinning.
    skeleton = cv2.ximgproc.thinning(ridge_u8, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)

    # 4. Label connected centerline components and dilate each back by projected hose radius.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton, connectivity=8)
    f_avg = 0.5 * (float(intrinsics.fx) + float(intrinsics.fy))

    raw_instances = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_centerline_px:
            continue

        centerline = labels == label_id
        median_z = float(np.median(depth_m[centerline]))
        radius_px = max(1, int(round((f_avg * hose_radius_m) / max(median_z, 1e-3))))

        ksize = 2 * radius_px + 1
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(centerline.astype(np.uint8) * 255, kernel_dilate) > 0
        # Keep dilated mask constrained to valid depth pixels near the hose.
        hose_mask = dilated & valid

        raw_instances.append(
            {
                "id": len(raw_instances),
                "mask": hose_mask,
                "centerline": centerline,
                "radius_px": radius_px,
                "median_depth_m": median_z,
                "normals": normals,
            }
        )

    debug = {
        "grad_mag": grad_mag,
        "mean_curvature": mean_curvature,
        "ridge_mask": ridge_u8 > 0,
        "skeleton": skeleton > 0,
    }
    return raw_instances, debug


# endregion


# region 3D Pose Estimation
def estimate_hose_pose_3d(
    depth_m: np.ndarray,
    instance: dict,
    intrinsics,
    hose_diameter_m: float = 0.0,
):
    """Back-project a segmented hose mask and centerline, and compute a 4x4 grasp pose.

    The pose origin is placed at the midpoint of the 3D centerline, with:
    - X axis: tangent along the hose centerline
    - Z axis: pointing into the hose (away from camera, aligned with approach direction)
    - Y axis: Z x X
    """
    mask_depth = np.where(instance["mask"], depth_m, 0.0).astype(np.float32)
    hose_points, _, _, _ = depth_to_point_cloud(mask_depth, intrinsics, depth_scale=1.0)

    cl_depth = np.where(instance["centerline"], depth_m, 0.0).astype(np.float32)
    cl_points, cl_rows, cl_cols, _ = depth_to_point_cloud(cl_depth, intrinsics, depth_scale=1.0)

    if len(cl_points) < 3 or len(hose_points) < 3:
        return None

    # Shift top-surface centerline inward along -normal by hose radius to reach cylinder axis.
    hose_radius_m = max(float(hose_diameter_m) * 0.5, 0.0)
    cl_normals = instance["normals"][cl_rows, cl_cols]
    axis_points = (cl_points - hose_radius_m * cl_normals).astype(np.float32)

    # Sort centerline points along its dominant PCA axis to find the midpoint.
    cl_mean = cl_points.mean(axis=0)
    centered = cl_points - cl_mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    tangent = vt[0]
    if tangent[0] < 0:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent)

    proj = centered @ tangent
    mid_idx = int(np.argmin(np.abs(proj - np.median(proj))))
    origin = cl_points[mid_idx]

    # Approach Z-axis: average inward normal (pointing +Z away from camera).
    mean_normal = cl_normals.mean(axis=0)
    z_axis = -mean_normal  # normals point toward camera (-Z), flip to approach into hose (+Z)
    if np.dot(z_axis, np.array([0.0, 0.0, 1.0])) < 0:
        z_axis = -z_axis
    z_axis = z_axis - np.dot(z_axis, tangent) * tangent
    z_norm = np.linalg.norm(z_axis)
    z_axis = z_axis / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    y_axis = np.cross(z_axis, tangent)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    pose[:3, 3] = origin

    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    xyzrxryrz = np.concatenate((origin, rvec.reshape(3))).tolist()

    center_u = float(np.mean(cl_cols))
    center_v = float(np.mean(cl_rows))
    dist_to_img_center_px = float(
        np.hypot(center_u - float(intrinsics.width) * 0.5, center_v - float(intrinsics.height) * 0.5)
    )

    return {
        "id": instance["id"],
        "hose_points": hose_points,
        "centerline_points": cl_points,
        "axis_points": axis_points,
        "pose_camera": pose,
        "xyzrxryrz": xyzrxryrz,
        "radius_px": instance["radius_px"],
        "median_depth_m": instance["median_depth_m"],
        "dist_to_img_center_px": dist_to_img_center_px,
    }


# endregion


# region Mesh Synthetic Centerline & RANSAC Fitting
def load_mesh_centerline(
    mesh_path: Path,
    sample_spacing_m: float = 0.003,
    n_surface_samples: int = 6000,
    mesh_scale: float | None = None,
) -> np.ndarray:
    """Extract a smooth 1D centerline from a tubular mesh (.stl, .obj, .3mf).

    Samples surface points, builds a k-NN geodesic graph, finds the two tube
    endpoints via double-sweep Dijkstra, and computes cross-section centroids
    of geodesic level-set slices along the tube. Automatically converts mm to m
    when mesh extents exceed 5.0 units and ``mesh_scale`` is not specified.
    """
    mesh_path = Path(mesh_path)
    mesh = trimesh.load(str(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 4:
        raise ValueError(f"Failed to load a valid triangle mesh from {mesh_path}")

    if mesh_scale is None:
        if float(np.max(mesh.extents)) > 5.0:
            mesh_scale = 0.001
            print(f"Auto-scaling {mesh_path.name} from mm to m (scale={mesh_scale}).")
        else:
            mesh_scale = 1.0
    if mesh_scale != 1.0:
        mesh = mesh.copy()
        mesh.apply_scale(float(mesh_scale))

    pts, _ = trimesh.sample.sample_surface(mesh, n_surface_samples, seed=0)
    pts = np.asarray(pts, dtype=np.float64)

    tree = cKDTree(pts)
    k = 14
    dists, nbrs = tree.query(pts, k=k)
    rows = np.repeat(np.arange(len(pts)), k - 1)
    cols = nbrs[:, 1:].ravel()
    weights = dists[:, 1:].ravel()
    graph = csr_matrix((weights, (rows, cols)), shape=(len(pts), len(pts)))
    graph = graph.maximum(graph.T)

    n_comp, labels = connected_components(graph, directed=False)
    if n_comp > 1:
        main_label = int(np.bincount(labels).argmax())
        keep = labels == main_label
        pts = pts[keep]
        graph = graph[keep][:, keep]

    # Double-sweep Dijkstra to find the two geodesic endpoints of the tube
    d0 = dijkstra(graph, directed=False, indices=0)
    end_a = int(np.argmax(d0))
    d_a = dijkstra(graph, directed=False, indices=end_a)
    max_d = float(d_a.max())

    n_bins = max(8, int(np.ceil(max_d / max(sample_spacing_m, 1e-4))))
    edges = np.linspace(0.0, max_d, n_bins + 1)
    centers = []
    for i in range(n_bins):
        mask = (d_a >= edges[i]) & (d_a <= edges[i + 1])
        if np.count_nonzero(mask) >= 5:
            centers.append(pts[mask].mean(axis=0))

    if len(centers) < 3:
        raise RuntimeError(f"Could not extract a valid 1D centerline from {mesh_path}")

    centerline = np.asarray(centers, dtype=np.float32)
    if len(centerline) >= 5:
        smooth = centerline.copy()
        smooth[1:-1] = 0.25 * centerline[:-2] + 0.5 * centerline[1:-1] + 0.25 * centerline[2:]
        centerline = smooth

    return centerline


def _kabsch_rigid_transform(src: np.ndarray, dst: np.ndarray):
    """Compute rigid (R, t) minimizing ||(src @ R.T + t) - dst||^2 with det(R) = +1."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    H = (src - src_mean).T @ (dst - dst_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def fit_centerline_ransac_icp(
    obs_points: np.ndarray,
    model_points: np.ndarray,
    inlier_thresh_m: float = 0.008,
    dist_tol_m: float = 0.006,
    max_iterations: int = 600,
    icp_iterations: int = 25,
    max_obs_points: int = 150,
    seed: int = 0,
):
    """Fit a rigid 3D synthetic 1D centerline to an observed (possibly occluded) 1D centerline.

    Returns a dict with:
        T_model_to_cam: (4, 4) float64 transform mapping model -> camera frame.
        fitted_centerline: (M, 3) float32 transformed synthetic centerline in camera frame.
        inlier_ratio: Fraction of observed centerline points within ``inlier_thresh_m``.
        rmse_m: Root-mean-square error (m) over inlier observed points.
    """
    obs = np.asarray(obs_points, dtype=np.float64).reshape(-1, 3)
    model = np.asarray(model_points, dtype=np.float64).reshape(-1, 3)
    if len(obs) < 3 or len(model) < 3:
        return None

    rng = np.random.default_rng(seed)
    if len(obs) > max_obs_points:
        obs = obs[np.linspace(0, len(obs) - 1, max_obs_points, dtype=int)]

    tree_model = cKDTree(model)
    d_model = np.linalg.norm(model[:, None, :] - model[None, :, :], axis=-1)
    d_obs = np.linalg.norm(obs[:, None, :] - obs[None, :, :], axis=-1)

    obs_span = float(d_obs.max())
    min_pair_dist = min(0.02, 0.25 * obs_span)

    best_R = np.eye(3, dtype=np.float64)
    best_t = model.mean(axis=0) - obs.mean(axis=0)
    best_score = (-1, -np.inf)

    n_obs = len(obs)
    for _ in range(max_iterations):
        i1, i2, i3 = rng.choice(n_obs, 3, replace=False)
        d12 = d_obs[i1, i2]
        d23 = d_obs[i2, i3]
        d13 = d_obs[i1, i3]
        if min(d12, d23, d13) < min_pair_dist:
            continue

        # Find model pairs matching d12
        j1_arr, j2_arr = np.nonzero(np.abs(d_model - d12) <= dist_tol_m)
        if len(j1_arr) == 0:
            continue

        pick = int(rng.integers(len(j1_arr)))
        j1, j2 = int(j1_arr[pick]), int(j2_arr[pick])

        # Find a third model point j3 matching both d13 and d23
        j3_candidates = np.nonzero(
            (np.abs(d_model[j1] - d13) <= dist_tol_m)
            & (np.abs(d_model[j2] - d23) <= dist_tol_m)
        )[0]
        if len(j3_candidates) == 0:
            continue
        j3 = int(j3_candidates[int(rng.integers(len(j3_candidates)))])

        src_tri = obs[[i1, i2, i3]]
        dst_tri = model[[j1, j2, j3]]
        R, t = _kabsch_rigid_transform(src_tri, dst_tri)

        dists, _ = tree_model.query(obs @ R.T + t)
        inliers = dists <= inlier_thresh_m
        count = int(inliers.sum())
        if count == 0:
            continue
        score = (count, -float(dists[inliers].mean()))
        if score > best_score:
            best_score = score
            best_R, best_t = R, t

    # Refine obs -> model transform with ICP on inliers
    R, t = best_R, best_t
    icp_gate = max(2.0 * inlier_thresh_m, 0.015)
    for _ in range(icp_iterations):
        transformed = obs @ R.T + t
        dists, nn_idx = tree_model.query(transformed)
        mask = dists <= icp_gate
        if int(mask.sum()) < 3:
            break
        R_new, t_new = _kabsch_rigid_transform(obs[mask], model[nn_idx[mask]])
        if np.allclose(R_new, R, atol=1e-5) and np.allclose(t_new, t, atol=1e-5):
            R, t = R_new, t_new
            break
        R, t = R_new, t_new

    final_dists, _ = tree_model.query(obs @ R.T + t)
    final_inliers = final_dists <= inlier_thresh_m
    inlier_ratio = float(final_inliers.mean())
    rmse_m = (
        float(np.sqrt(np.mean(final_dists[final_inliers] ** 2)))
        if np.any(final_inliers)
        else float(np.sqrt(np.mean(final_dists ** 2)))
    )

    # Invert obs -> model to obtain model -> camera
    T_obs_to_model = np.eye(4, dtype=np.float64)
    T_obs_to_model[:3, :3] = R
    T_obs_to_model[:3, 3] = t
    T_model_to_cam = np.linalg.inv(T_obs_to_model)

    R_m2c = T_model_to_cam[:3, :3]
    t_m2c = T_model_to_cam[:3, 3]
    fitted_centerline = (model @ R_m2c.T + t_m2c).astype(np.float32)

    return {
        "T_model_to_cam": T_model_to_cam,
        "fitted_centerline": fitted_centerline,
        "inlier_ratio": inlier_ratio,
        "rmse_m": rmse_m,
    }


# endregion


def make_table_plane_mesh(origin: np.ndarray, normal: np.ndarray, size: float = 1.0):
    """Build a 2-triangle quad mesh centered at ``origin`` orthogonal to ``normal``."""
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    n = np.asarray(normal, dtype=np.float32).reshape(3)
    n /= max(float(np.linalg.norm(n)), 1e-8)

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(n, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    half = 0.5 * float(size)
    vertices = np.stack(
        [
            origin - half * u - half * v,
            origin + half * u - half * v,
            origin + half * u + half * v,
            origin - half * u + half * v,
        ],
        axis=0,
    ).astype(np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return vertices, faces


def run(args):
    model_centerline = load_mesh_centerline(args.hose_model)
    arc_len_cm = float(np.linalg.norm(np.diff(model_centerline, axis=0), axis=1).sum()) * 100.0
    print(
        f"Extracted synthetic hose centerline from {args.hose_model.name}: "
        f"{len(model_centerline)} pts (arc length {arc_len_cm:.1f} cm)."
    )

    print(f"Depth source: {args.depth}")
    model = None
    if args.depth == "nvidia":
        print("Loading Fast-FoundationStereo (first inference is slow)...")
        model = FastFoundationStereo(onnx_path=args.ffs_model)
    camera = RealSenseStereoCamera(args.width, args.height, args.fps, args.emitter)

    server = viser.ViserServer(port=args.viser_port)
    server.scene.set_up_direction("-y")
    server.scene.add_frame("/camera", axes_length=0.05, axes_radius=0.002)
    print(f"Viser running at http://localhost:{args.viser_port}")

    with server.gui.add_folder("Hose Segmentation"):
        show_scene = server.gui.add_checkbox("Scene Point Cloud", initial_value=True)
        show_table = server.gui.add_checkbox("Table Plane", initial_value=True)
        show_hoses = server.gui.add_checkbox("Segmented Hoses", initial_value=True)
        show_centerlines = server.gui.add_checkbox("1D Centerlines", initial_value=True)
        show_fitted = server.gui.add_checkbox("Fitted Synthetic Centerline", initial_value=True)
        point_size = server.gui.add_slider(
            "Point size", min=0.0005, max=0.01, step=0.0005, initial_value=0.002
        )
        recapture = server.gui.add_button("Recapture")

    with server.gui.add_folder("Segmentation Parameters"):
        depth_jump_slider = server.gui.add_slider(
            "Depth jump thresh (m/px)",
            min=0.001,
            max=0.01,
            step=0.0005,
            initial_value=min(max(args.depth_jump_thresh, 0.001), 0.01),
        )
        ridge_slider = server.gui.add_slider(
            "Min ridge curvature factor",
            min=0.0,
            max=1.0,
            step=0.02,
            initial_value=args.min_ridge_curvature_factor,
        )
        recompute_btn = server.gui.add_button("Recompute Segmentation")

    state = {
        "depth_m": None,
        "table_keep_mask": None,
        "scene": None,
        "table_plane": None,
        "hoses": [],
        "fitted": None,
    }
    capture_requested = threading.Event()
    resegment_requested = threading.Event()
    capture_requested.set()

    def redraw(_=None):
        if state["scene"] is not None:
            pts, cols = state["scene"]
            server.scene.add_point_cloud(
                "/scene",
                points=pts,
                colors=cols,
                point_size=point_size.value,
                point_shape="rounded",
                visible=show_scene.value,
            )

        if state["table_plane"] is not None:
            t_origin, t_normal = state["table_plane"]
            t_verts, t_faces = make_table_plane_mesh(t_origin, t_normal, size=1.0)
            server.scene.add_mesh_simple(
                "/table_plane",
                vertices=t_verts,
                faces=t_faces,
                color=(90, 200, 255),
                opacity=0.35,
                side="double",
                visible=show_table.value,
            )
        else:
            try:
                server.scene.remove_by_name("/table_plane")
            except Exception:
                pass

        # Clear previous hose nodes up to a safe cap
        for i in range(32):
            for prefix in ("/hoses/hose_", "/centerlines/cl_", "/poses/hose_"):
                try:
                    server.scene.remove_by_name(f"{prefix}{i}")
                except Exception:
                    pass

        for hose in state["hoses"]:
            idx = hose["id"]
            color = HOSE_PALETTE[idx % len(HOSE_PALETTE)]
            server.scene.add_point_cloud(
                f"/hoses/hose_{idx}",
                points=hose["hose_points"],
                colors=color,
                point_size=point_size.value * 1.3,
                point_shape="rounded",
                visible=show_hoses.value,
            )
            server.scene.add_point_cloud(
                f"/centerlines/cl_{idx}",
                points=hose["centerline_points"],
                colors=(255, 255, 255),
                point_size=point_size.value * 2.0,
                point_shape="rounded",
                visible=show_centerlines.value,
            )
            pose = hose["pose_camera"]
            # Convert rotation matrix to wxyz quaternion via trace/eigen or viser.transforms
            R = pose[:3, :3]
            wxyz = viser.transforms.SO3.from_matrix(R).wxyz
            server.scene.add_frame(
                f"/poses/hose_{idx}",
                wxyz=wxyz,
                position=pose[:3, 3],
                axes_length=0.04,
                axes_radius=0.002,
            )

        if state["fitted"] is not None:
            fit = state["fitted"]
            server.scene.add_point_cloud(
                "/fitted_centerline",
                points=fit["fitted_centerline"],
                colors=(0, 255, 255),
                point_size=point_size.value * 2.5,
                point_shape="rounded",
                visible=show_fitted.value,
            )
        else:
            try:
                server.scene.remove_by_name("/fitted_centerline")
            except Exception:
                pass

    for handle in (show_scene, show_table, show_hoses, show_centerlines, show_fitted, point_size):
        handle.on_update(redraw)
    recompute_btn.on_click(lambda _: resegment_requested.set())
    recapture.on_click(lambda _: capture_requested.set())

    try:
        while True:
            if capture_requested.is_set():
                capture_requested.clear()
                recapture.disabled = True
                print("Capturing RealSense frame...")
                left_ir, right_ir, rs_vertices = camera.capture()

                t0 = time.perf_counter()
                if args.depth == "nvidia":
                    depth_m = ffs_depth_from_stereo(
                        model, left_ir, right_ir, camera.intrinsics, camera.baseline_m
                    )
                    print(f"Fast-FoundationStereo depth: {(time.perf_counter() - t0) * 1000.0:.0f} ms")
                else:
                    depth_m = rs_vertices[:, 2].reshape(left_ir.shape).astype(np.float32)
                    print(f"RealSense native depth: {(time.perf_counter() - t0) * 1000.0:.1f} ms")

                # Crop to [z_min, z_max] and optionally segment out the dominant table plane
                cropped_depth = np.where(
                    (depth_m > args.z_min) & (depth_m < args.z_max), depth_m, 0.0
                ).astype(np.float32)

                table_keep_mask = None
                table_plane = None
                scene_depth = cropped_depth
                if args.table_mode:
                    _, scene_depth, table_keep_mask, table_plane = apply_table_filter(
                        left_ir,
                        cropped_depth,
                        camera.intrinsics,
                        depth_scale=1.0,
                        ransac_thres=args.ransac_thres,
                    )
                    print(
                        f"Table filter: kept {int(np.count_nonzero(table_keep_mask))} foreground pixels."
                    )
                state["depth_m"] = depth_m
                state["table_keep_mask"] = table_keep_mask
                state["table_plane"] = table_plane

                scene_pts, rows, cols, _ = depth_to_point_cloud(
                    scene_depth,
                    camera.intrinsics,
                    depth_scale=1.0,
                )
                scene_colors = np.repeat(left_ir[rows, cols][:, None], 3, axis=1)
                state["scene"] = (scene_pts, scene_colors)

                resegment_requested.set()
                recapture.disabled = False

            if resegment_requested.is_set() and state["depth_m"] is not None:
                resegment_requested.clear()
                recompute_btn.disabled = True
                depth_m = state["depth_m"]
                instances, _ = segment_hoses_from_depth(
                    depth_m,
                    camera.intrinsics,
                    hose_diameter_m=args.hose_diameter,
                    z_min=args.z_min,
                    z_max=args.z_max,
                    depth_jump_thresh=depth_jump_slider.value,
                    min_ridge_curvature_factor=ridge_slider.value,
                    min_centerline_px=args.min_centerline_px,
                    valid_mask=state["table_keep_mask"],
                )
                hoses = []
                for inst in instances:
                    pose_info = estimate_hose_pose_3d(
                        depth_m,
                        inst,
                        camera.intrinsics,
                        hose_diameter_m=args.hose_diameter,
                    )
                    if pose_info is not None:
                        hoses.append(pose_info)

                # Order by distance to image center (closest to image center first)
                hoses.sort(key=lambda item: item["dist_to_img_center_px"])
                state["hoses"] = hoses

                fitted = None
                if hoses:
                    target_hose = hoses[0]
                    t_fit = time.perf_counter()
                    fit_res = fit_centerline_ransac_icp(
                        target_hose["axis_points"],
                        model_centerline,
                    )
                    fit_ms = (time.perf_counter() - t_fit) * 1000.0
                    if fit_res is not None:
                        fitted = fit_res
                        print(
                            f"RANSAC+ICP fitted {args.hose_model.name} to center-most hose "
                            f"(id={target_hose['id']}, img_center_dist={target_hose['dist_to_img_center_px']:.1f} px) "
                            f"in {fit_ms:.1f} ms (inliers={100.0 * fit_res['inlier_ratio']:.1f}%, "
                            f"rmse={fit_res['rmse_m'] * 1000.0:.2f} mm)."
                        )
                state["fitted"] = fitted

                print(
                    f"Segmented {len(hoses)} hose(s) "
                    f"(jump={depth_jump_slider.value:.4f}, "
                    f"ridge={ridge_slider.value:.2f})."
                )
                redraw()
                recompute_btn.disabled = False

            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segment cylindrical hoses from Fast-FoundationStereo depth and estimate 3D poses."
    )
    parser.add_argument(
        "--depth",
        choices=("nvidia", "intel"),
        default="nvidia",
        help="Depth source: 'nvidia' (Fast-FoundationStereo) or 'intel' (RealSense native depth).",
    )
    parser.add_argument(
        "--ffs-model",
        type=Path,
        default=None,
        help="Optional Fast-FoundationStereo ONNX path.",
    )
    parser.add_argument("--width", type=int, default=848, help="RealSense stream width.")
    parser.add_argument("--height", type=int, default=480, help="RealSense stream height.")
    parser.add_argument("--fps", type=int, default=15, help="RealSense stream framerate.")
    parser.add_argument(
        "--emitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the IR dot projector.",
    )
    parser.add_argument(
        "--hose-model",
        type=Path,
        default=DEFAULT_HOSE_MODEL,
        help="Path to the tubular hose mesh (.stl, .obj, .3mf; default: assets/hoses/part_c_new.stl).",
    )
    parser.add_argument("--hose-diameter", type=float, default=0.015, help="Known hose diameter (m).")
    parser.add_argument("--z-min", type=float, default=0.15, help="Min valid depth (m).")
    parser.add_argument("--z-max", type=float, default=1.50, help="Max valid depth (m).")
    parser.add_argument(
        "--depth-jump-thresh",
        type=float,
        default=0.006,
        help="Sobel depth gradient threshold (m/px) for depth discontinuities.",
    )
    parser.add_argument(
        "--min-ridge-curvature-factor",
        type=float,
        default=0.12,
        help="Minimum mean curvature factor (multiplied by 1/R) for cylindrical ridges.",
    )
    parser.add_argument(
        "--min-centerline-px",
        type=int,
        default=45,
        help="Minimum thinned centerline length in pixels.",
    )
    parser.add_argument(
        "--table-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit and segment out the dominant table plane so only foreground hoses remain.",
    )
    parser.add_argument(
        "--ransac-thres",
        type=float,
        default=0.005,
        help="Height threshold (m) above the fitted table plane to keep foreground points.",
    )
    parser.add_argument("--viser-port", type=int, default=8080, help="Viser server port.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
