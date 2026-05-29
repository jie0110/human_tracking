from __future__ import annotations

from collections import defaultdict, deque
import numpy as np
import rclpy.time


class TrackManager:
    """Maintains per-ID position history and estimates 3D velocity."""

    def __init__(self, history_len: int = 5, max_age_sec: float = 1.0):
        self._history_len = history_len
        self._max_age_ns = int(max_age_sec * 1e9)
        # track_id -> deque of (timestamp_ns: int, position: np.array(3))
        self._history: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=history_len)
        )

    def update(
        self,
        track_id: int,
        position: np.ndarray,
        timestamp: rclpy.time.Time,
    ) -> np.ndarray:
        """Record position and return estimated velocity (m/s) in 3D."""
        ts_ns = timestamp.nanoseconds
        self._history[track_id].append((ts_ns, position.copy()))
        return self._velocity(track_id)

    def _velocity(self, track_id: int) -> np.ndarray:
        history = self._history[track_id]
        if len(history) < 2:
            return np.zeros(3)

        ts0, p0 = history[-2]
        ts1, p1 = history[-1]
        dt = (ts1 - ts0) * 1e-9  # nanoseconds → seconds

        if dt < 1e-6:
            return np.zeros(3)

        return (p1 - p0) / dt

    def purge_stale(self, current_time: rclpy.time.Time) -> None:
        """Remove tracks not updated within max_age_sec."""
        now_ns = current_time.nanoseconds
        stale = [
            tid for tid, hist in self._history.items()
            if hist and (now_ns - hist[-1][0]) > self._max_age_ns
        ]
        for tid in stale:
            del self._history[tid]

    def active_ids(self) -> list[int]:
        return list(self._history.keys())
