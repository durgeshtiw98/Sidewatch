"""Offline full-camera rosbag replay, using image header time and causal odometry.

ROS dependencies are imported only when a real bag is opened. Images must all have
independent annotations, including empty images, so unlabelled frames cannot silently
be counted as negative examples.
"""

from bisect import bisect_right
from dataclasses import asdict

from .camera import CameraDetector
from .geometry import Calibration
from .ros_common import ego_from_odometry, stamp_ns


def replay_frames(entry, root, config):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from cv_bridge import CvBridge

    from .replay import read_jsonl

    bag_path = root / entry["bag"]
    storage_id = entry.get("storage_id", "sqlite3")
    image_topic = entry.get("image_topic", "/camera/image_raw")
    ego_topic = entry.get("ego_topic", "/vehicle/odometry")
    # Optional preprocessed, time-stamped LiDAR ground-plane cluster centres.
    lidar_topic = entry.get("lidar_topic")
    def open_reader():
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id),
                    rosbag2_py.ConverterOptions("", ""))
        return reader
    reader = open_reader()
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for topic, expected in ((image_topic, "sensor_msgs/msg/Image"), (ego_topic, "nav_msgs/msg/Odometry")):
        if topic_types.get(topic) != expected:
            raise ValueError(f"Bag topic {topic} must have type {expected}")
    if lidar_topic and topic_types.get(lidar_topic) != "std_msgs/msg/String":
        raise ValueError("LiDAR cluster-centre topic must be std_msgs/msg/String")
    ego_type = get_message(topic_types[ego_topic])
    image_type = get_message(topic_types[image_topic])
    odometry, lidar = [], []
    import json
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        if topic == ego_topic:
            msg = deserialize_message(serialized, ego_type)
            odometry.append(ego_from_odometry(msg, entry.get("base_frame", "base_link"), entry.get("world_frame", "odom")))
        elif lidar_topic and topic == lidar_topic:
            msg = deserialize_message(serialized, get_message("std_msgs/msg/String"))
            row = json.loads(msg.data)
            lidar.append((row["timestamp"], row["points"]))
    odometry.sort(key=lambda e: e.timestamp)
    ego_times = [e.timestamp for e in odometry]
    if not ego_times or len(set(ego_times)) != len(ego_times):
        raise ValueError("Bag needs odometry with unique timestamps")
    lidar.sort(key=lambda row: row[0])
    lidar_times = [row[0] for row in lidar]
    annotations = {}
    for row in read_jsonl(root / entry["annotations"]):
        ts = row["timestamp_ns"]
        if isinstance(ts, bool) or not isinstance(ts, int) or ts in annotations:
            raise ValueError("Annotation timestamp_ns must be a unique integer")
        annotations[ts] = row["objects"]
    detector = CameraDetector(root / entry["weights"], Calibration.load(root / entry["calibration"]),
                              config.min_confidence, entry.get("device", "cpu"))
    bridge, previous_ns = CvBridge(), None
    reader = open_reader()
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        if topic != image_topic:
            continue
        image_msg = deserialize_message(serialized, image_type)
        timestamp_ns = stamp_ns(image_msg.header.stamp)
        if previous_ns is not None and timestamp_ns <= previous_ns:
            raise ValueError("Camera header timestamps must strictly increase within each bag")
        previous_ns = timestamp_ns
        if timestamp_ns not in annotations:
            raise ValueError(f"Missing camera annotation at {timestamp_ns} ns")
        t = timestamp_ns/1e9
        ego_idx = bisect_right(ego_times, t)-1
        if ego_idx < 0:
            raise ValueError("Camera frame precedes first odometry sample")
        # Stale ego is counted by Pipeline, so the frame cannot disappear from metrics.
        detections = detector.detect(bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8"))
        frame = {"timestamp": t, "ego": asdict(odometry[ego_idx]),
                 "detections": [asdict(d) for d in detections], "ground_truth": annotations.pop(timestamp_ns)}
        lidar_idx = bisect_right(lidar_times, t)-1
        if lidar_idx >= 0:
            frame.update(lidar_timestamp=lidar[lidar_idx][0], lidar_points=lidar[lidar_idx][1])
        yield frame
    if annotations:
        raise ValueError("Annotations contain timestamps absent from the bag's image topic")
