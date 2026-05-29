from __future__ import annotations

import cv2
import numpy as np


class YoloTracker:
    """YOLO11 human tracker wrapper (class 0 = person only)."""

    def __init__(self, model_path: str, conf_threshold: float = 0.5,
                 device: str = '', logger=None):
        from ultralytics import YOLO
        self._log = logger
        self._conf = conf_threshold
        self._device = device or None   # '' / None → ultralytics auto-selects
        self._model = YOLO(model_path)
        if self._device:
            self._model.to(self._device)
        if self._log:
            dev_str = self._device or 'auto'
            self._log.info(f'YOLO model loaded: {model_path}  device={dev_str}')

    def track(self, cv_image: np.ndarray) -> list[dict]:
        """Run YOLO11 tracking on a BGR image.

        Returns a list of dicts:
          { 'track_id': int, 'bbox': [x1,y1,x2,y2], 'conf': float }
        """
        results = self._model.track(
            cv_image,
            classes=[0],           # person only
            conf=self._conf,
            persist=True,          # keep track IDs across frames
            verbose=False,
            device=self._device,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            if boxes.id is None:
                # Tracking not yet assigned IDs — fall back to detection mode
                for i, xyxy in enumerate(boxes.xyxy):
                    x1, y1, x2, y2 = xyxy.cpu().numpy()
                    detections.append({
                        'track_id': -(i + 1),   # negative = untracked
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'conf': float(boxes.conf[i]),
                    })
            else:
                for xyxy, tid, conf in zip(boxes.xyxy, boxes.id, boxes.conf):
                    x1, y1, x2, y2 = xyxy.cpu().numpy()
                    detections.append({
                        'track_id': int(tid),
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'conf': float(conf),
                    })
        return detections

    def draw_detections(self, cv_image: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw bounding boxes and IDs on the image (in-place)."""
        out = cv_image.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            tid = det['track_id']
            conf = det['conf']
            color = self._id_color(tid)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f'ID:{tid}  {conf:.2f}'
            cv2.putText(out, label, (x1, max(y1 - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return out

    @staticmethod
    def _id_color(track_id: int) -> tuple[int, int, int]:
        """Map a track ID to a stable BGR color."""
        palette = [
            (0, 255, 0), (0, 165, 255), (255, 0, 0),
            (0, 255, 255), (255, 0, 255), (255, 255, 0),
            (128, 0, 255), (0, 128, 255), (255, 128, 0),
        ]
        return palette[abs(track_id) % len(palette)]
