"""Lightweight 3D camera matrices, unprojection, and 2D lasso polygon helpers."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def orbit_eye(yaw: float, pitch: float, dist: float, target: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    cp = math.cos(pitch)
    x = target[0] + dist * cp * math.sin(yaw)
    y = target[1] + dist * math.sin(pitch)
    z = target[2] + dist * cp * math.cos(yaw)
    return np.array([x, y, z], dtype=np.float32)


def project_points(pts: np.ndarray, mvp: np.ndarray, width: int, height: int) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixel coordinates."""
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    ones = np.ones((len(pts), 1), dtype=np.float32)
    hom = np.hstack([pts, ones])  # (N, 4)
    clip = hom @ mvp.T
    w = np.where(np.abs(clip[:, 3:4]) < 1e-5, 1e-5, clip[:, 3:4])
    ndc = clip[:, :3] / w
    px = (ndc[:, 0] * 0.5 + 0.5) * width
    py = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * height
    return np.stack([px, py], axis=1)


def screen_norm_to_world(
    nx: float,
    ny: float,
    plane_z_offset: float,
    eye: np.ndarray,
    inv_vp: np.ndarray,
) -> np.ndarray:
    """Intersect camera ray from normalized screen [0,1] with a plane facing the camera at depth offset."""
    ndc_x = nx * 2.0 - 1.0
    ndc_y = 1.0 - ny * 2.0

    p_near = inv_vp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32)
    p_far = inv_vp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32)
    p_near = p_near[:3] / p_near[3]
    p_far = p_far[:3] / p_far[3]

    ray_dir = p_far - p_near
    ray_dir = ray_dir / max(float(np.linalg.norm(ray_dir)), 1e-6)

    # Plane passes through (0, 0, 0) + forward * (-plane_z_offset) with normal = camera forward
    cam_fwd = -eye / max(float(np.linalg.norm(eye)), 1e-6)
    plane_point = -cam_fwd * plane_z_offset
    denom = float(np.dot(ray_dir, cam_fwd))
    if abs(denom) < 1e-4:
        return plane_point
    t = float(np.dot(plane_point - p_near, cam_fwd)) / denom
    return (p_near + ray_dir * t).astype(np.float32)


def points_in_polygon(pts_2d: np.ndarray, poly_2d: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon for (N, 2) points and (M, 2) polygon."""
    if len(pts_2d) == 0 or len(poly_2d) < 3:
        return np.zeros(len(pts_2d), dtype=bool)
    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    inside = np.zeros(len(pts_2d), dtype=bool)
    n = len(poly_2d)
    j = n - 1
    for i in range(n):
        xi, yi = poly_2d[i, 0], poly_2d[i, 1]
        xj, yj = poly_2d[j, 0], poly_2d[j, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-8) + xi)
        inside ^= cond
        j = i
    return inside
