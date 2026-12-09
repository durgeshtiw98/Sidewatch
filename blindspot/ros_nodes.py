"""ROS 2 adapters. JSON transport keeps the prototype free of custom msg builds."""

from bisect import bisect_right
from collections import deque
import json

from .camera import CameraDetector
from .config import Config
from .geometry import Calibration
from .backends import make_pipeline
from .ros_common import ego_from_odometry, stamp_ns
from .types import detection_from_dict


def _run(node_factory, args):
    import rclpy
    rclpy.init(args=args)
    node = None
    try:
        node = node_factory()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def camera_main(args=None):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from cv_bridge import CvBridge
    from dataclasses import asdict

    class CameraNode(Node):
        def __init__(self):
            super().__init__("blindspot_camera")
            for name, default in (("weights", ""), ("calibration", ""), ("device", "cpu"),
                                  ("config", ""), ("image_topic", "/camera/image_raw")):
                self.declare_parameter(name, default)
            value = lambda name: self.get_parameter(name).value
            config = Config.load(value("config")) if value("config") else Config()
            self.detector = CameraDetector(value("weights"), Calibration.load(value("calibration")), config.min_confidence, value("device"))
            self.bridge = CvBridge()
            self.publisher = self.create_publisher(String, "/blindspot/detections", 10)
            self.create_subscription(Image, value("image_topic"), self.on_image, qos_profile_sensor_data)

        def on_image(self, msg):
            try:
                detections = self.detector.detect(self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"))
                payload = {"timestamp": stamp_ns(msg.header.stamp)/1e9, "detections": [asdict(d) for d in detections]}
                self.publisher.publish(String(data=json.dumps(payload, allow_nan=False)))
            except (ValueError, TypeError, RuntimeError) as exc:
                self.get_logger().error(f"Camera frame rejected: {exc}")
    _run(CameraNode, args)


def fusion_main(args=None):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String

    class FusionNode(Node):
        def __init__(self):
            super().__init__("blindspot_fusion")
            for name, default in (("config", ""), ("ego_topic", "/vehicle/odometry"),
                                  ("lidar_topic", "/lidar/centres"), ("base_frame", "base_link"), ("world_frame", "odom"),
                                  ("backend", "python"), ("algorithm", "footprint")):
                self.declare_parameter(name, default)
            value = lambda name: self.get_parameter(name).value
            self.config = Config.load(value("config")) if value("config") else Config()
            self.backend, self.algorithm = value("backend"), value("algorithm")
            self.pipeline = make_pipeline(self.config, self.algorithm, self.backend)
            self.base_frame, self.world_frame = value("base_frame"), value("world_frame")
            # Keep several seconds of ego history: image inference can finish late.
            self.ego_history = deque(maxlen=5000)
            self.lidar_history = deque(maxlen=500)
            self.publisher = self.create_publisher(String, "/blindspot/warnings", 10)
            self.create_subscription(Odometry, value("ego_topic"), self.on_ego, qos_profile_sensor_data)
            self.create_subscription(String, "/blindspot/detections", self.on_detections, 10)
            self.create_subscription(String, value("lidar_topic"), self.on_lidar, qos_profile_sensor_data)

        def on_ego(self, msg):
            try:
                ego = ego_from_odometry(msg, self.base_frame, self.world_frame)
                if self.ego_history and ego.timestamp <= self.ego_history[-1].timestamp:
                    self.get_logger().warning("Odometry time moved backwards; resetting tracks and history")
                    close = getattr(self.pipeline, "close", None)
                    if close is not None:
                        close()
                    self.pipeline = make_pipeline(self.config, self.algorithm, self.backend)
                    self.ego_history.clear()
                    self.lidar_history.clear()
                self.ego_history.append(ego)
            except ValueError as exc:
                self.get_logger().error(str(exc))

        def on_lidar(self, msg):
            try:
                row = json.loads(msg.data)
                from .types import finite
                finite(row["timestamp"])
                for point in row["points"]:
                    if len(point) != 2:
                        raise ValueError("Expected LiDAR [x, y] centres in base_link")
                    finite(*point)
                if self.lidar_history and row["timestamp"] <= self.lidar_history[-1]["timestamp"]:
                    self.lidar_history.clear()
                self.lidar_history.append(row)
            except (ValueError, KeyError, TypeError) as exc:
                self.get_logger().error(f"LiDAR message rejected: {exc}")

        def on_detections(self, msg):
            try:
                payload = json.loads(msg.data)
                t = payload["timestamp"]
                ego_idx = bisect_right([e.timestamp for e in self.ego_history], t)-1
                if ego_idx < 0:
                    result = {"timestamp": t, "status": "missing_ego", "objects": []}
                else:
                    lidar_idx = bisect_right([e["timestamp"] for e in self.lidar_history], t)-1
                    lidar = self.lidar_history[lidar_idx] if lidar_idx >= 0 else {}
                    result = self.pipeline.process(t, [detection_from_dict(d) for d in payload["detections"]],
                                                   self.ego_history[ego_idx], lidar.get("points"), lidar.get("timestamp"))
                self.publisher.publish(String(data=json.dumps(result, allow_nan=False)))
            except (ValueError, KeyError, TypeError) as exc:
                self.get_logger().error(f"Detection frame rejected: {exc}")

        def destroy_node(self):
            close = getattr(self.pipeline, "close", None)
            if close is not None:
                close()
            return super().destroy_node()
    _run(FusionNode, args)
