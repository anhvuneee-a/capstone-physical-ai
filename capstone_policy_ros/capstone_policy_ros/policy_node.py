"""
policy_node.py
──────────────
ROS 2 node that loads a YOLOv8 detection model (best.pt from train_detection.py),
subscribes to a camera image topic, runs inference on each frame, and publishes
a Twist velocity command proportional to the detected object's position in the
image.

Control policy (proportional controller):
  - Angular velocity  ∝ horizontal error  (object left/right of image centre)
  - Linear  velocity  ∝ size    error     (object too small = too far away)
  - All velocities clamped to configurable maximums.

Topics
──────
  Subscribed : /camera/image_raw        (sensor_msgs/Image)
  Published  : /robot/cmd               (geometry_msgs/Twist)
               /policy/debug_image      (sensor_msgs/Image)   — bounding-box overlay

Parameters (settable at launch via --ros-args -p key:=value)
──────────────────────────────────────────────────────────────
  model_path          Path to best.pt produced by train_detection.py
  camera_topic        Default: /camera/image_raw
  cmd_topic           Default: /robot/cmd
  debug_topic         Default: /policy/debug_image
  confidence          Minimum detection confidence  (default 0.5)
  target_class_id     YOLO class index to track     (default 0)
  target_area_ratio   Desired bbox area / image area (default 0.10)
  linear_gain         P-gain for forward velocity    (default 1.0)
  angular_gain        P-gain for angular velocity    (default 2.0)
  max_linear          Max forward velocity  m/s      (default 0.3)
  max_angular         Max angular velocity  rad/s    (default 1.0)

Usage:
  ros2 run capstone_policy_ros policy_node \
      --ros-args -p model_path:=/path/to/best.pt
"""

import sys
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image

# cv_bridge converts ROS Image ↔ numpy array.
try:
    from cv_bridge import CvBridge  # type: ignore
    _CV_BRIDGE = True
except ImportError:
    _CV_BRIDGE = False


class PolicyNode(Node):

    def __init__(self) -> None:
        super().__init__("policy_node")

        # ── Parameters ────────────────────────────────────────────────────
        # TODO: Set model_path at launch:
        #   ros2 run capstone_policy_ros policy_node \
        #       --ros-args -p model_path:=/runs/capstone_detect/exp/weights/best.pt
        self.declare_parameter("model_path",        "best.pt")
        self.declare_parameter("camera_topic",      "/camera/image_raw")
        self.declare_parameter("cmd_topic",         "/robot/cmd")
        self.declare_parameter("debug_topic",       "/policy/debug_image")
        self.declare_parameter("confidence",        0.5)
        self.declare_parameter("target_class_id",   0)
        self.declare_parameter("target_area_ratio", 0.10)
        self.declare_parameter("linear_gain",       1.0)
        self.declare_parameter("angular_gain",      2.0)
        self.declare_parameter("max_linear",        0.3)
        self.declare_parameter("max_angular",       1.0)

        self._model_path        = self.get_parameter("model_path").value
        self._confidence        = self.get_parameter("confidence").value
        self._target_class      = self.get_parameter("target_class_id").value
        self._target_area_ratio = self.get_parameter("target_area_ratio").value
        self._linear_gain       = self.get_parameter("linear_gain").value
        self._angular_gain      = self.get_parameter("angular_gain").value
        self._max_linear        = self.get_parameter("max_linear").value
        self._max_angular       = self.get_parameter("max_angular").value

        # ── YOLOv8 model ──────────────────────────────────────────────────
        self._model = self._load_model(self._model_path)

        # ── cv_bridge ─────────────────────────────────────────────────────
        self._bridge = CvBridge() if _CV_BRIDGE else None
        if not _CV_BRIDGE:
            self.get_logger().warning(
                "cv_bridge not found – using manual image conversion. "
                "Install: sudo apt install ros-humble-cv-bridge"
            )

        # ── Publishers ────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(
            Twist, self.get_parameter("cmd_topic").value, 10
        )
        self._debug_pub = self.create_publisher(
            Image, self.get_parameter("debug_topic").value, 10
        )

        # ── Subscriber ────────────────────────────────────────────────────
        camera_topic = self.get_parameter("camera_topic").value
        self._sub = self.create_subscription(
            Image, camera_topic, self._on_image, 10
        )

        # ── Diagnostics ───────────────────────────────────────────────────
        self._frame_count = 0
        self._detect_count = 0

        self.get_logger().info(
            f"Policy node ready.\n"
            f"  Model      : {self._model_path}\n"
            f"  Camera     : {camera_topic}\n"
            f"  Confidence : {self._confidence}\n"
            f"  Target cls : {self._target_class}"
        )

    # ── Model loading ──────────────────────────────────────────────────────

    def _load_model(self, model_path: str):
        """Load YOLOv8 model from best.pt."""
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            self.get_logger().fatal(
                "ultralytics not installed. Run: pip install ultralytics"
            )
            sys.exit(1)

        path = Path(model_path)
        if not path.exists():
            self.get_logger().fatal(
                f"Model weights not found: {path.resolve()}\n"
                "Set the model_path parameter to your best.pt location."
            )
            sys.exit(1)

        self.get_logger().info(f"Loading model: {path.resolve()}")
        model = YOLO(str(path))
        self.get_logger().info(
            f"Model loaded — classes: {list(model.names.values())}"
        )
        return model

    # ── Image conversion ───────────────────────────────────────────────────

    def _ros_to_numpy(self, msg: Image) -> np.ndarray:
        """Convert a ROS Image message to an HxWxC uint8 numpy array (BGR)."""
        if self._bridge is not None:
            return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # Manual fallback for common encodings without cv_bridge.
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        h, w = msg.height, msg.width

        if msg.encoding in ("bgr8", "rgb8"):
            img = raw.reshape((h, w, 3))
            if msg.encoding == "rgb8":
                img = img[:, :, ::-1]   # RGB → BGR
        elif msg.encoding == "mono8":
            img = np.stack([raw.reshape((h, w))] * 3, axis=-1)
        else:
            raise ValueError(f"Unsupported image encoding: {msg.encoding}")

        return np.ascontiguousarray(img)

    def _numpy_to_ros(self, img: np.ndarray, header) -> Image:
        """Convert a BGR numpy array back to a ROS Image message."""
        if self._bridge is not None:
            msg = self._bridge.cv2_to_imgmsg(img, encoding="bgr8")
            msg.header = header
            return msg

        msg = Image()
        msg.header   = header
        msg.height   = img.shape[0]
        msg.width    = img.shape[1]
        msg.encoding = "bgr8"
        msg.step     = img.shape[1] * 3
        msg.data     = img.tobytes()
        return msg

    # ── Control policy ─────────────────────────────────────────────────────

    def _compute_cmd(self, box_xywhn: np.ndarray, img_w: int, img_h: int) -> Twist:
        """
        Proportional controller that drives the robot toward the target object.

        box_xywhn : normalised [cx, cy, w, h] from YOLO (values in [0, 1])
        """
        cx, cy, bw, bh = box_xywhn

        # Horizontal error: positive = object is to the right of centre.
        # We negate so the robot turns toward the object.
        h_error = cx - 0.5                        # range [-0.5, +0.5]

        # Area error: positive = object is smaller than target (too far away).
        area       = bw * bh
        area_error = self._target_area_ratio - area   # positive → move forward

        cmd = Twist()
        cmd.angular.z = float(
            np.clip(-self._angular_gain * h_error,
                    -self._max_angular, self._max_angular)
        )
        cmd.linear.x = float(
            np.clip(self._linear_gain * area_error,
                    -self._max_linear, self._max_linear)
        )
        return cmd

    # ── Drawing helpers ────────────────────────────────────────────────────

    def _draw_detections(self, img: np.ndarray, results) -> np.ndarray:
        """Draw bounding boxes and labels on a copy of img."""
        try:
            import cv2  # type: ignore
        except ImportError:
            return img  # Skip drawing if OpenCV not available.

        out = img.copy()
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if conf < self._confidence:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 255, 0) if cls_id == self._target_class else (200, 200, 200)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            label = f"{self._model.names.get(cls_id, cls_id)} {conf:.2f}"
            cv2.putText(out, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Overlay frame stats.
        cv2.putText(
            out,
            f"frame:{self._frame_count}  detections:{self._detect_count}",
            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA,
        )
        return out

    # ── Main callback ──────────────────────────────────────────────────────

    def _on_image(self, msg: Image) -> None:
        self._frame_count += 1

        # Convert ROS image to numpy BGR.
        try:
            img = self._ros_to_numpy(msg)
        except Exception as exc:
            self.get_logger().error(f"Image conversion failed: {exc}")
            return

        # Run YOLOv8 inference.
        results = self._model.predict(
            img,
            conf=self._confidence,
            verbose=False,
        )

        # Find the highest-confidence detection of the target class.
        cmd = Twist()   # zero-velocity default (safe stop)
        best_conf = -1.0
        best_xywhn = None

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if cls_id == self._target_class and conf > best_conf:
                best_conf   = conf
                best_xywhn  = box.xywhn[0].cpu().numpy()

        if best_xywhn is not None:
            self._detect_count += 1
            cmd = self._compute_cmd(best_xywhn, msg.width, msg.height)
            self.get_logger().debug(
                f"Detection conf={best_conf:.2f}  "
                f"lin={cmd.linear.x:.3f}  ang={cmd.angular.z:.3f}"
            )
        else:
            self.get_logger().debug("No target detected — publishing zero cmd.")

        self._cmd_pub.publish(cmd)

        # Publish debug image with bounding boxes (only if subscribers exist).
        if self._debug_pub.get_subscription_count() > 0:
            debug_img = self._draw_detections(img, results)
            self._debug_pub.publish(self._numpy_to_ros(debug_img, msg.header))


# ── Entry point ────────────────────────────────────────────────────────────

def main(args=None) -> None:
    rclpy.init(args=args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
