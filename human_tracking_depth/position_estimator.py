from __future__ import annotations

import numpy as np


class PositionEstimator:
    """Estimate a target's 3D centroid from a 2D bbox and projected LiDAR points.

    Strategy:
      1. Collect all projected points whose (u, v) falls inside the 2D bbox.
      2. Keep the nearest ``depth_window`` metres of foreground points
         (depth <= min_depth + depth_window) to exclude background.
      3. Return the mean 3D position in the original LiDAR frame.
    """

    def __init__(
        self,
        min_points: int = 3,
        depth_window: float = 0.8,   # metres — foreground depth band
    ):
        self._min_pts    = min_points
        self._depth_win  = depth_window

    # ------------------------------------------------------------------
    def estimate(
        self,
        bbox: list[float],    # [x1, y1, x2, y2]
        proj_pts: np.ndarray, # Nx6  [u, v, depth, xl, yl, zl]
    ) -> np.ndarray | None:
        """Return 3D centroid (lidar frame, float64) or None."""
        if len(proj_pts) < self._min_pts:
            return None

        x1, y1, x2, y2 = bbox
        u = proj_pts[:, 0]
        v = proj_pts[:, 1]
        inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        pts = proj_pts[inside]

        if len(pts) < self._min_pts:
            return None

        # Foreground: points within depth_window of the nearest point
        depths   = pts[:, 2]
        d_near   = float(depths.min())
        fg_mask  = depths <= d_near + self._depth_win
        fg_pts   = pts[fg_mask]

        if len(fg_pts) < self._min_pts:
            fg_pts = pts   # fallback: all points inside bbox

        return fg_pts[:, 3:6].mean(axis=0).astype(np.float64)
