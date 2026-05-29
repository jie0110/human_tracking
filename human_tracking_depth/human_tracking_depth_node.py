#!/usr/bin/env python3
"""ROS2 node: human tracking via YOLO11 + LiDAR depth projection."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

import message_filters
from cv_bridge import CvBridge, CvBridgeError

from sensor_msgs.msg import Image, PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

from .yolo_tracker import YoloTracker
from .depth_projector import DepthProjector
from .position_estimator import PositionEstimator
from .track_manager import TrackManager

_DEPTH_VIS_MIN = 0.5    # metres — near end of depth colormap
_DEPTH_VIS_MAX = 20.0   # metres — far  end of depth colormap


# ──────────────────────────────────────────────────────────────────────────────
class HumanTrackingDepthNode(Node):

    def __init__(self):
        super().__init__('human_tracking_depth_node')

        self._declare_params()
        p = self._read_params()

        # ── camera/lidar geometry ─────────────────────────────────────────────
        self._K = np.array([
            [p['camera_fx'], 0.0, p['camera_cx']],
            [0.0, p['camera_fy'], p['camera_cy']],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self._T    = np.array(p['lidar_to_camera'], dtype=np.float64).reshape(4, 4)
        self._dist = np.array(p['dist_coeffs'],     dtype=np.float64)
        self._img_w: int = p['image_width']
        self._img_h: int = p['image_height']

        # ── sub-components ────────────────────────────────────────────────────
        self.get_logger().info('Loading YOLO model …')
        self._yolo = YoloTracker(
            model_path=p['yolo_model'],
            conf_threshold=p['yolo_conf'],
            device=p['yolo_device'],
            logger=self.get_logger(),
        )

        self._projector = DepthProjector(
            T=self._T, K=self._K, dist_coeffs=self._dist,
            img_w=self._img_w, img_h=self._img_h,
            z_min=p['pc_z_min'], z_max=p['pc_z_max'],
            range_max=p['pc_range_max'],
            logger=self.get_logger(),
        )

        self._estimator = PositionEstimator(
            min_points=p['min_lidar_points'],
            depth_window=p['depth_window'],
        )

        self._track_mgr = TrackManager(
            history_len=p['velocity_history'],
            max_age_sec=1.0,
        )

        self._bridge   = CvBridge()
        self._executor = ThreadPoolExecutor(max_workers=2)

        # ── publishers ────────────────────────────────────────────────────────
        self._depth_img_pub = self.create_publisher(
            Image,       'human_tracking_depth/depth_image',      2)
        self._det_img_pub   = self.create_publisher(
            Image,       'human_tracking_depth/detection_image',  2)
        self._proj_pub      = self.create_publisher(
            PointCloud2, 'human_tracking_depth/projected_cloud',  2)
        self._marker_pub    = self.create_publisher(
            MarkerArray, 'human_tracking_depth/markers',          2)

        # ── synchronized subscribers ──────────────────────────────────────────
        img_topic = p['image_topic']
        pc_topic  = p['pointcloud_topic']

        self._img_sub = message_filters.Subscriber(self, Image,       img_topic)
        self._pc_sub  = message_filters.Subscriber(self, PointCloud2, pc_topic)

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [self._img_sub, self._pc_sub], queue_size=5, slop=0.2)
        self._sync.registerCallback(self._sync_callback)

        self.get_logger().info(
            f'human_tracking_depth_node started.\n'
            f'  image  → {img_topic}\n'
            f'  lidar  → {pc_topic}\n'
            f'  pub depth  ← human_tracking_depth/depth_image\n'
            f'  pub det    ← human_tracking_depth/detection_image\n'
            f'  pub cloud  ← human_tracking_depth/projected_cloud\n'
            f'  pub mkr    ← human_tracking_depth/markers'
        )

    # ── parameter helpers ─────────────────────────────────────────────────────
    def _declare_params(self):
        self.declare_parameter('image_topic',      '/camera/color/image_raw')
        self.declare_parameter('pointcloud_topic', '/livox/lidar')

        self.declare_parameter('camera_fx', 909.783)
        self.declare_parameter('camera_fy', 909.004)
        self.declare_parameter('camera_cx', 650.365)
        self.declare_parameter('camera_cy', 381.295)
        self.declare_parameter('image_width',  1280)
        self.declare_parameter('image_height',  720)

        identity = [1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0]
        self.declare_parameter('lidar_to_camera', identity)
        self.declare_parameter('dist_coeffs',     [0.0, 0.0, 0.0, 0.0, 0.0])

        self.declare_parameter('yolo_model',  'yolo11s.pt')
        self.declare_parameter('yolo_conf',   0.5)
        # 'cpu' forces CPU inference; '' / '0' lets ultralytics auto-select GPU
        self.declare_parameter('yolo_device', 'cpu')

        self.declare_parameter('pc_z_min',    -1.0)
        self.declare_parameter('pc_z_max',     2.0)
        self.declare_parameter('pc_range_max', 15.0)

        self.declare_parameter('min_lidar_points', 3)
        self.declare_parameter('depth_window',     0.8)
        self.declare_parameter('velocity_history', 5)

    def _read_params(self) -> dict:
        def gp(n): return self.get_parameter(n).value
        return {
            'image_topic':       gp('image_topic'),
            'pointcloud_topic':  gp('pointcloud_topic'),
            'camera_fx':         gp('camera_fx'),
            'camera_fy':         gp('camera_fy'),
            'camera_cx':         gp('camera_cx'),
            'camera_cy':         gp('camera_cy'),
            'image_width':       gp('image_width'),
            'image_height':      gp('image_height'),
            'lidar_to_camera':   gp('lidar_to_camera'),
            'dist_coeffs':       gp('dist_coeffs'),
            'yolo_model':        gp('yolo_model'),
            'yolo_conf':         gp('yolo_conf'),
            'yolo_device':       gp('yolo_device'),
            'pc_z_min':          gp('pc_z_min'),
            'pc_z_max':          gp('pc_z_max'),
            'pc_range_max':      gp('pc_range_max'),
            'min_lidar_points':  gp('min_lidar_points'),
            'depth_window':      gp('depth_window'),
            'velocity_history':  gp('velocity_history'),
        }

    # ── main callback ─────────────────────────────────────────────────────────
    def _sync_callback(self, img_msg: Image, pc_msg: PointCloud2):
        try:
            cv_image = self._bridge.imgmsg_to_cv2(img_msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'cv_bridge: {e}')
            return

        # Run YOLO and depth projection in parallel
        fut_yolo = self._executor.submit(self._yolo.track, cv_image)
        fut_proj = self._executor.submit(self._projector.project, pc_msg)

        detections_2d = fut_yolo.result()
        proj_pts      = fut_proj.result()   # Nx6 [u,v,depth,xl,yl,zl]

        # Publish raw depth-overlay image and projected cloud right away
        self._publish_depth_image(cv_image, proj_pts, img_msg.header)
        self._publish_projected_cloud(proj_pts, pc_msg.header)

        # Estimate 3D position for each YOLO detection
        timestamp = rclpy.time.Time.from_msg(img_msg.header.stamp)
        id_to_track: dict[int, dict] = {}
        for det in detections_2d:
            pos_3d = self._estimator.estimate(det['bbox'], proj_pts)
            if pos_3d is None:
                continue
            tid = det['track_id']
            vel = self._track_mgr.update(tid, pos_3d, timestamp)
            id_to_track[tid] = {
                'track_id': tid,
                'bbox':     det['bbox'],
                'conf':     det['conf'],
                'pos_3d':   pos_3d,
                'velocity': vel,
            }

        self._track_mgr.purge_stale(timestamp)

        # Publish annotated detection image (all YOLO boxes; 3D info where available)
        self._publish_detection_image(cv_image, detections_2d, id_to_track,
                                      img_msg.header)

        if id_to_track:
            self._publish_markers(list(id_to_track.values()), pc_msg.header)
        else:
            self._publish_clear_markers(pc_msg.header)

    # ── depth visualisation: camera image + projected LiDAR (jet-colored) ────
    def _publish_depth_image(self, cv_image, proj_pts, header):
        out = cv_image.copy()
        if len(proj_pts) > 0:
            depths = proj_pts[:, 2]
            t = np.clip((depths - _DEPTH_VIS_MIN) /
                        (_DEPTH_VIS_MAX - _DEPTH_VIS_MIN), 0.0, 1.0)
            vals      = (t * 255).astype(np.uint8).reshape(-1, 1)
            colors    = cv2.applyColorMap(vals, cv2.COLORMAP_JET).reshape(-1, 3)

            u_arr = proj_pts[:, 0].astype(np.int32)
            v_arr = proj_pts[:, 1].astype(np.int32)
            h, w  = self._img_h, self._img_w

            # Draw 3×3 pixel patches (numpy fancy indexing — no Python loop per point)
            for dv in range(-1, 2):
                for du in range(-1, 2):
                    vv = np.clip(v_arr + dv, 0, h - 1)
                    uu = np.clip(u_arr + du, 0, w - 1)
                    out[vv, uu] = colors

        try:
            msg = self._bridge.cv2_to_imgmsg(out, 'bgr8')
            msg.header = header
            self._depth_img_pub.publish(msg)
        except CvBridgeError as e:
            self.get_logger().error(f'encode error: {e}')

    # ── detection image: YOLO boxes + optional 3D annotation ─────────────────
    def _publish_detection_image(self, cv_image, detections_2d,
                                  id_to_track, header):
        out = cv_image.copy()
        for det in detections_2d:
            tid   = det['track_id']
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            color = YoloTracker._id_color(tid)

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, f'ID:{tid}  {det["conf"]:.2f}',
                        (x1, max(y1 - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if tid in id_to_track:
                pos   = id_to_track[tid]['pos_3d']
                speed = float(np.linalg.norm(id_to_track[tid]['velocity']))
                label = (f'({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})m'
                         f'  {speed:.2f}m/s')
                cv2.putText(out, label,
                            (x1, min(y2 + 18, self._img_h - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        try:
            msg = self._bridge.cv2_to_imgmsg(out, 'bgr8')
            msg.header = header
            self._det_img_pub.publish(msg)
        except CvBridgeError as e:
            self.get_logger().error(f'encode error: {e}')

    # ── projected cloud: original LiDAR points colored by depth (lidar frame) ─
    def _publish_projected_cloud(self, proj_pts, header):
        if len(proj_pts) == 0:
            return
        xyz    = proj_pts[:, 3:6]
        depths = proj_pts[:, 2]
        t      = np.clip((depths - _DEPTH_VIS_MIN) /
                         (_DEPTH_VIS_MAX - _DEPTH_VIS_MIN), 0.0, 1.0)
        vals   = (t * 255).astype(np.uint8).reshape(-1, 1)
        bgr    = cv2.applyColorMap(vals, cv2.COLORMAP_JET).reshape(-1, 3)
        rgb    = bgr[:, ::-1].astype(np.uint8)          # BGR → RGB
        self._proj_pub.publish(_make_xyzrgb_cloud(xyz, rgb, header))

    # ── 3D marker array (lidar / sensor frame) ────────────────────────────────
    def _publish_markers(self, tracks: list[dict], header):
        ma = MarkerArray()
        for i, t in enumerate(tracks):
            tid   = t['track_id']
            pos   = t['pos_3d']
            vel   = t['velocity']
            speed = float(np.linalg.norm(vel))
            color = _id_to_color(tid)
            lf    = Duration(seconds=0, nanoseconds=200_000_000).to_msg()

            # — sphere at 3D centroid —
            m = Marker()
            m.header = header; m.ns = 'human_pos'; m.id = i
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.3
            m.color.r, m.color.g, m.color.b, m.color.a = *color, 1.0
            m.lifetime = lf
            ma.markers.append(m)

            # — text: ID + speed —
            m = Marker()
            m.header = header; m.ns = 'human_label'; m.id = i
            m.type = Marker.TEXT_VIEW_FACING; m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2]) + 0.5
            m.pose.orientation.w = 1.0
            m.scale.z = 0.35
            m.color.r, m.color.g, m.color.b, m.color.a = *color, 1.0
            m.text = (f'ID:{tid}\n'
                      f'({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m\n'
                      f'{speed:.2f} m/s')
            m.lifetime = lf
            ma.markers.append(m)

            # — velocity arrow —
            if speed > 0.05:
                vel_dir = vel / speed
                m = Marker()
                m.header = header; m.ns = 'human_vel'; m.id = i
                m.type = Marker.ARROW; m.action = Marker.ADD
                start = Point(x=float(pos[0]),
                              y=float(pos[1]),
                              z=float(pos[2]))
                end = Point(
                    x=float(pos[0] + vel_dir[0] * min(speed, 2.0)),
                    y=float(pos[1] + vel_dir[1] * min(speed, 2.0)),
                    z=float(pos[2] + vel_dir[2] * min(speed, 2.0)),
                )
                m.points = [start, end]
                m.scale.x, m.scale.y, m.scale.z = 0.06, 0.12, 0.10
                m.color.r, m.color.g, m.color.b, m.color.a = *color, 1.0
                m.lifetime = lf
                ma.markers.append(m)

        self._marker_pub.publish(ma)

    def _publish_clear_markers(self, header):
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        ma = MarkerArray()
        ma.markers.append(clear)
        self._marker_pub.publish(ma)


# ── module-level helpers ──────────────────────────────────────────────────────
def _id_to_color(track_id: int) -> tuple[float, float, float]:
    palette = [
        (1.0, 0.2, 0.2), (0.2, 1.0, 0.2), (0.2, 0.4, 1.0),
        (1.0, 0.8, 0.0), (1.0, 0.4, 0.0), (0.8, 0.2, 1.0),
        (0.0, 1.0, 1.0), (1.0, 0.4, 0.8), (0.4, 1.0, 0.6),
    ]
    return palette[abs(track_id) % len(palette)]


def _make_xyzrgb_cloud(points: np.ndarray, rgb_u8: np.ndarray,
                        header) -> PointCloud2:
    """Build XYZRGB PointCloud2.  rgb_u8 is Nx3 uint8 (R, G, B)."""
    n   = len(points)
    pts = np.ascontiguousarray(points, dtype=np.float32)

    r = rgb_u8[:, 0].astype(np.uint32)
    g = rgb_u8[:, 1].astype(np.uint32)
    b = rgb_u8[:, 2].astype(np.uint32)
    packed = np.ascontiguousarray(
        (r << 16) | (g << 8) | b, dtype=np.uint32).view(np.float32)

    data = np.zeros((n, 4), dtype=np.float32)
    data[:, :3] = pts
    data[:, 3]  = packed

    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width  = n
    msg.fields = [
        PointField(name='x',   offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y',   offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z',   offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step   = 16
    msg.row_step     = 16 * n
    msg.is_dense     = True
    msg.data         = data.tobytes()
    return msg


# ── entry point ───────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = HumanTrackingDepthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
