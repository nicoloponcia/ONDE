import numpy as np
import pandas as pd
from shapely.geometry import LineString



def compute_edges_from_centerline(csv_path):
    # === Load CSV ===
    df = pd.read_csv(csv_path)
    x_center = df['x_center'].values
    y_center = df['y_center'].values
    left_width = df['left_width'].values
    right_width = df['right_width'].values

    # === Compute Tangents and Normals ===
    dx = np.gradient(x_center)
    dy = np.gradient(y_center)
    tangents = np.vstack((dx, dy)).T
    norms = np.sqrt(dx**2 + dy**2)
    tangents /= norms[:, np.newaxis]

    # Rotate tangents by +90° to get left normal (i.e., counter-clockwise rotation)
    normals = np.column_stack([-tangents[:,1], tangents[:,0]])

    # === Compute Edges ===
    x_inner = x_center - right_width * normals[:,0]
    y_inner = y_center - right_width * normals[:,1]
    x_outer = x_center + left_width * normals[:,0]
    y_outer = y_center + left_width * normals[:,1]
    return x_inner, y_inner, x_outer, y_outer

def align_track_to_origin_and_heading(x_inner, y_inner, x_outer, y_outer):
    # === Step 1: Translate so first center point is at origin ===
    x_center = 0.5 * (x_inner + x_outer)
    y_center = 0.5 * (y_inner + y_outer)

    x0, y0 = x_center[0], y_center[0]
    x_center_t = x_center - x0
    y_center_t = y_center - y0
    x_inner_t = x_inner - x0
    y_inner_t = y_inner - y0
    x_outer_t = x_outer - x0
    y_outer_t = y_outer - y0

    # === Step 2: Compute initial direction and required rotation ===
    dx = x_center_t[1]  # already translated
    dy = y_center_t[1]
    theta = -np.arctan2(dy, dx)  # rotate so that direction aligns with +X
    
        # === Step 3: Rotate all coordinates ===
    def rotate(x, y, theta):
        x_rot = x * np.cos(theta) - y * np.sin(theta)
        y_rot = x * np.sin(theta) + y * np.cos(theta)
        return x_rot, y_rot

    x_center_r, y_center_r = rotate(x_center_t, y_center_t, theta)
    x_inner_r, y_inner_r = rotate(x_inner_t, y_inner_t, theta)
    x_outer_r, y_outer_r = rotate(x_outer_t, y_outer_t, theta)

    return x_inner_r, y_inner_r, x_outer_r, y_outer_r, theta

def resample_xy(x, y, num_points):
    assert len(x) == len(y), "x and y must have the same length"
    
    # Combine into list of (x, y) tuples
    xy_coords = list(zip(x, y))
    
    # Create shapely LineString and total length
    line = LineString(xy_coords)
    total_length = line.length
    
    # Generate equally spaced distances along the line
    distances = np.linspace(0, total_length, num_points)
    
    # Interpolate
    resampled = [line.interpolate(d).coords[0] for d in distances]
    xr, yr = np.array(resampled).T
    
    return xr, yr

def resample_boundaries_orthogonal_to_centerline(cx, cy, ix, iy, ox, oy):
    cx = np.asarray(cx)
    cy = np.asarray(cy)

    # Step 1: Compute centerline tangents
    dx = np.gradient(cx)
    dy = np.gradient(cy)
    tangents = np.stack([dx, dy], axis=1)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    # Step 2: Compute normals (perpendicular vectors)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

    # Step 3: Compute projection distances onto normals
    center_points = np.stack([cx, cy], axis=1)
    inner_points = np.stack([ix, iy], axis=1)
    outer_points = np.stack([ox, oy], axis=1)

    vec_in = inner_points - center_points
    vec_out = outer_points - center_points

    # Scalar projections onto the normal vectors
    dist_in = np.einsum('ij,ij->i', vec_in, normals)
    dist_out = np.einsum('ij,ij->i', vec_out, normals)

    # Step 4: Recompute inner and outer as orthogonal projections
    resampled_inner = center_points + (dist_in[:, None] * normals)
    resampled_outer = center_points + (dist_out[:, None] * normals)

    return resampled_inner[:, 0], resampled_inner[:, 1], resampled_outer[:, 0], resampled_outer[:, 1]

def compute_curvature(x, y):
    """
    Compute curvature kappa along a 2D curve defined by x(t), y(t).

    Parameters:
    - x: np.array of x coordinates
    - y: np.array of y coordinates

    Returns:
    - kappa: np.array of curvature values
    """
    x = np.asarray(x)
    y = np.asarray(y)

    # First derivatives
    dx = np.gradient(x)
    dy = np.gradient(y)

    # Second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # Curvature formula
    numerator = dx * ddy - dy * ddx
    denominator = (dx**2 + dy**2)**1.5

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        kappa = np.where(denominator != 0, numerator / denominator, 0.0)

    return kappa
