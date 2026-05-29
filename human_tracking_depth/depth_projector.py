from __future__ import annotations

import cv2
import numpy as np


class DepthProjector:
    """Project a LiDAR PointCloud2 onto the camera image plane.

    Output: sparse (u, v, depth_cam, x_lidar, y_lidar, z_lidar) per visible point.
    """

    def __init__(
        self,
        T: np.ndarray,           # 4×4 lidar-to-camera extrinsic
        K: np.ndarray,           # 3×3 camera intrinsic
        dist_coeffs: np.ndarray,
        img_w: int,
        img_h: int,
        z_min: float = -1.0,
        z_max: float = 2.0,
        range_max: float = 15.0,
        logger=None,
    ):
        self._T = T.astype(np.float64)
        self._K = K
        self._dist = dist_coeffs
        self._img_w = img_w
        self._img_h = img_h
        self._z_min = z_min
        self._z_max = z_max
        self._range_max = range_max
        self._log = logger

    # ------------------------------------------------------------------
    def project(self, pc_msg) -> np.ndarray:
        """Project PointCloud2 onto the image plane.

        Returns Nx6 float32: [u, v, depth_cam, x_lidar, y_lidar, z_lidar].
        Only points within image bounds are returned.
        depth_cam = Z in camera frame (metres, always > 0).
        """
        points = self._parse_pc2(pc_msg)
        if points is None or len(points) == 0:
            return np.empty((0, 6), dtype=np.float32)

        # Spatial filter (lidar frame)
        dist_xy = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
        mask = (
            (points[:, 2] >= self._z_min)
            & (points[:, 2] <= self._z_max)
            & (dist_xy <= self._range_max)
        )
        points = points[mask]
        if len(points) == 0:
            return np.empty((0, 6), dtype=np.float32)

        # Lidar → camera frame  (p_cam = T @ [x,y,z,1]^T)
        N = len(points)
        pts_h = np.hstack([points.astype(np.float64),
                           np.ones((N, 1), dtype=np.float64)])
        pts_cam = (self._T @ pts_h.T).T[:, :3]   # Nx3, camera frame

        # Keep only points in front of camera
        front = pts_cam[:, 2] > 0.1
        pts_cam  = pts_cam[front]
        pts_lidar = points[front]
        if len(pts_cam) == 0:
            return np.empty((0, 6), dtype=np.float32)

        # Project with lens distortion
        pts_2d, _ = cv2.projectPoints(
            pts_cam.reshape(-1, 1, 3),
            np.zeros(3), np.zeros(3),
            self._K, self._dist,
        )
        pts_2d = pts_2d.reshape(-1, 2)

        u     = pts_2d[:, 0]
        v     = pts_2d[:, 1]
        depth = pts_cam[:, 2]

        in_img = (
            (u >= 0) & (u < self._img_w)
            & (v >= 0) & (v < self._img_h)
            & np.isfinite(depth)
        )

        return np.column_stack([
            u[in_img], v[in_img], depth[in_img],
            pts_lidar[in_img, 0],
            pts_lidar[in_img, 1],
            pts_lidar[in_img, 2],
        ]).astype(np.float32)

    # ------------------------------------------------------------------
    def _parse_pc2(self, pc_msg) -> np.ndarray | None:
        """Vectorised PointCloud2 → Nx3 float32 (no sensor_msgs_py required)."""
        try:
            offsets: dict[str, int] = {}
            for field in pc_msg.fields:
                if field.name in ('x', 'y', 'z'):
                    offsets[field.name] = field.offset
            if not all(k in offsets for k in ('x', 'y', 'z')):
                if self._log:
                    self._log.warn('PointCloud2 missing x/y/z fields')
                return None

            n_pts = pc_msg.width * pc_msg.height
            if n_pts == 0:
                return None

            step = pc_msg.point_step
            endian = '<' if not pc_msg.is_bigendian else '>'
            raw = np.frombuffer(bytes(pc_msg.data), dtype=np.uint8).reshape(n_pts, step)

            ox, oy, oz = offsets['x'], offsets['y'], offsets['z']
            x = np.frombuffer(np.ascontiguousarray(raw[:, ox:ox+4]).tobytes(),
                              dtype=endian + 'f4')
            y = np.frombuffer(np.ascontiguousarray(raw[:, oy:oy+4]).tobytes(),
                              dtype=endian + 'f4')
            z = np.frombuffer(np.ascontiguousarray(raw[:, oz:oz+4]).tobytes(),
                              dtype=endian + 'f4')

            pts = np.column_stack([x, y, z]).astype(np.float32)
            valid = np.isfinite(pts).all(axis=1)
            pts = pts[valid]
            return pts if len(pts) > 0 else None

        except Exception as e:
            if self._log:
                self._log.warn(f'pc2 parse error: {e}')
            return None
