#!/usr/bin/env python3
"""ROS 2 (rclpy) wrapper around the same detection / projection / fusion functions.

Subscribes:  /camera/image_raw  (sensor_msgs/Image)
             /lidar/points      (sensor_msgs/PointCloud2, in the LiDAR frame, fields x y z)
Publishes:   /perception/annotated_image  (sensor_msgs/Image, bgr8)
             /perception/detections       (std_msgs/String, JSON list of objects)

Assumptions (kept simple on purpose):
  * the camera/LiDAR geometry is described by a KITTI-style calibration folder
    (parameter `calib_dir`); for a real rover, write your own calib files in that format;
  * the latest point cloud is paired with each image if their stamps differ by
    less than `max_time_diff` seconds (no exact synchroniser, no motion compensation);
  * detection runs inside the image callback, so slow models simply drop frames.

Run (ROS 2 Humble or newer, from the repo root):
  python3 ros2/perception_node.py --ros-args -p calib_dir:=data/2011_09_26 -p segment:=false
"""
import json
import os
import sys

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String

# Make the repo root importable so we reuse exactly the same pipeline code.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration.kitti_calib import load_kitti_calib  # noqa: E402
from detection import Detector  # noqa: E402
from fusion import box_distances, draw_detections  # noqa: E402
from projection import draw_lidar, project_lidar_to_image  # noqa: E402


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("rover_perception")
        self.declare_parameter("calib_dir", "data/2011_09_26")
        self.declare_parameter("segment", False)
        self.declare_parameter("max_time_diff", 0.1)  # seconds between image and cloud stamps

        self.calib = load_kitti_calib(self.get_parameter("calib_dir").value)
        self.detector = Detector(segment=self.get_parameter("segment").value)
        self.max_dt = self.get_parameter("max_time_diff").value
        self.bridge = CvBridge()
        self.points, self.points_stamp = None, None

        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.pub_image = self.create_publisher(Image, "/perception/annotated_image", 10)
        self.pub_dets = self.create_publisher(String, "/perception/detections", 10)
        self.get_logger().info(f"ready (detector on {self.detector.device}, backend {self.detector.backend})")

    def on_cloud(self, msg: PointCloud2):
        # In Humble+, read_points returns a numpy structured array.
        pts = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        self.points = np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float32)
        self.points_stamp = Time.from_msg(msg.header.stamp)

    def on_image(self, msg: Image):
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        dets = self.detector(image)

        uv, depth = np.zeros((0, 2)), np.zeros(0)
        if self.points is not None:
            dt = abs((Time.from_msg(msg.header.stamp) - self.points_stamp).nanoseconds) * 1e-9
            if dt <= self.max_dt:
                uv, depth = project_lidar_to_image(self.points, self.calib, image.shape)
            else:
                self.get_logger().warn(f"cloud is {dt:.2f}s away from image; no distances", throttle_duration_sec=2.0)
        distances = box_distances(dets["boxes"], uv, depth, dets["masks"])

        vis = draw_detections(draw_lidar(image, uv, depth), dets, distances)
        out = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        out.header = msg.header
        self.pub_image.publish(out)

        objects = [{"class": c, "confidence": round(float(s), 3),
                    "box_xyxy": [round(float(x), 1) for x in b],
                    "distance_m": None if np.isnan(d) else round(float(d), 2)}
                   for b, c, s, d in zip(dets["boxes"], dets["classes"], dets["confidences"], distances)]
        stamp = msg.header.stamp
        payload = {"stamp": stamp.sec + stamp.nanosec * 1e-9, "frame_id": msg.header.frame_id, "objects": objects}
        self.pub_dets.publish(String(data=json.dumps(payload)))


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
