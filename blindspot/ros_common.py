"""Message conversion shared by live and offline adapters (no ROS import)."""

import math

from .types import EgoState, finite


def stamp_ns(stamp):
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError("Invalid ROS timestamp")
    return stamp.sec*1_000_000_000 + stamp.nanosec


def ego_from_odometry(msg, expected_child="base_link", expected_world="odom"):
    if msg.child_frame_id != expected_child or msg.header.frame_id != expected_world:
        raise ValueError(f"Odometry frames must be {expected_world} -> {expected_child}; apply extrinsics upstream")
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    finite(p.x, p.y, q.x, q.y, q.z, q.w, msg.twist.twist.linear.x)
    norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
    if abs(norm-1.0) > 0.01:
        raise ValueError("Odometry quaternion must be normalized")
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    return EgoState(stamp_ns(msg.header.stamp)/1e9, p.x, p.y, yaw, msg.twist.twist.linear.x)
