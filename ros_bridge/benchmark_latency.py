"""
benchmark_latency.py
────────────────────
Measure end-to-end round-trip latency and throughput of a ROS 2 pipeline.

How it works
────────────
1. A timer fires at --rate Hz and publishes a String message whose payload
   encodes the current wall-clock timestamp.
2. A second ROS 2 node (or the policy node itself) echoes the message back
   on --topic_in.
3. The subscriber records (receive_time − send_time) as round-trip latency.

For measuring policy-node inference latency, set --topic_out to the policy
node's input image topic and --topic_in to its output command topic.

Usage:
    # Self-loopback test (needs a separate echo node or the policy node)
    python benchmark_latency.py \\
        --topic_out benchmark/ping \\
        --topic_in  benchmark/pong \\
        --duration  30

    # Measure policy node latency and save results
    python benchmark_latency.py \\
        --topic_out /camera/image_raw \\
        --topic_in  /robot/cmd \\
        --duration  60 \\
        --output_json results/latency_report.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# Separator that is unlikely to appear in natural text payloads.
_SEP = "|ts|"


# ── ROS 2 Node ─────────────────────────────────────────────────────────────

class LatencyBenchmarkNode(Node):
    """Publishes timestamped ping messages and records pong round-trip times."""

    def __init__(self, topic_out: str, topic_in: str,
                 msg_size: int, rate_hz: float) -> None:
        super().__init__("latency_benchmark_node")
        self._msg_size = msg_size

        self._pub  = self.create_publisher(String, topic_out, 10)
        self._sub  = self.create_subscription(String, topic_in, self._on_pong, 10)
        self._timer = self.create_timer(1.0 / rate_hz, self._on_tick)

        self._sent: int = 0
        self._recv: int = 0
        self._latencies: list[float] = []

        self.get_logger().info(
            f"Benchmark → publish: '{topic_out}', subscribe: '{topic_in}'"
            f"  @ {rate_hz:.1f} Hz  |  payload ≈ {msg_size} B"
        )

    # ── callbacks ─────────────────────────────────────────────────────────

    def _on_tick(self) -> None:
        ts  = time.monotonic()
        pad = "X" * max(0, self._msg_size - len(f"{ts:.9f}") - len(_SEP))
        msg = String()
        msg.data = f"{ts:.9f}{_SEP}{pad}"
        self._pub.publish(msg)
        self._sent += 1

    def _on_pong(self, msg: String) -> None:
        recv = time.monotonic()
        self._recv += 1
        try:
            ts_str, _ = msg.data.split(_SEP, 1)
            self._latencies.append((recv - float(ts_str)) * 1000.0)
        except (ValueError, IndexError) as exc:
            self.get_logger().warning(f"Malformed message payload: {exc}")

    # ── statistics ────────────────────────────────────────────────────────

    def reset_stats(self) -> None:
        """Clear accumulated measurements (call after warmup period)."""
        self._latencies.clear()
        self._sent = 0
        self._recv = 0

    def compute_stats(self) -> dict:
        if not self._latencies:
            return {"error": "no messages received"}
        arr  = np.asarray(self._latencies)
        loss = 1.0 - self._recv / max(self._sent, 1)
        return {
            "messages_sent":     self._sent,
            "messages_received": self._recv,
            "packet_loss_pct":   round(loss * 100.0, 3),
            "latency_ms": {
                "min":  round(float(arr.min()),                  3),
                "mean": round(float(arr.mean()),                 3),
                "p50":  round(float(np.percentile(arr, 50)),     3),
                "p95":  round(float(np.percentile(arr, 95)),     3),
                "p99":  round(float(np.percentile(arr, 99)),     3),
                "max":  round(float(arr.max()),                  3),
                "std":  round(float(arr.std()),                  3),
            },
        }

    def print_stats(self) -> dict:
        stats = self.compute_stats()
        if "error" in stats:
            self.get_logger().warning(stats["error"])
            return stats

        self.get_logger().info("─── Latency Benchmark Results ─────────────────")
        self.get_logger().info(
            f"  Messages  sent / received : {stats['messages_sent']} / {stats['messages_received']}"
        )
        self.get_logger().info(f"  Packet loss               : {stats['packet_loss_pct']:.3f} %")
        lm = stats["latency_ms"]
        for label, key in [("min ", "min"), ("mean", "mean"), ("p50 ", "p50"),
                            ("p95 ", "p95"), ("p99 ", "p99"),
                            ("max ", "max"), ("std  (jitter)", "std")]:
            self.get_logger().info(f"  Latency {label}             : {lm[key]:.3f} ms")
        self.get_logger().info("────────────────────────────────────────────────")
        return stats


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark ROS 2 node round-trip latency and throughput.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--topic_out", default="benchmark/ping",
                   help="Topic to publish timestamped messages to.")
    p.add_argument("--topic_in",  default="benchmark/pong",
                   help="Topic to receive echo / response messages from.")
    p.add_argument("--msg_size",  type=int,   default=1024,
                   help="Approximate message payload size (bytes).")
    p.add_argument("--rate",      type=float, default=10.0,
                   help="Publish rate (Hz).")
    p.add_argument("--duration",  type=int,   default=30,
                   help="Measurement duration after warmup (seconds).")
    p.add_argument("--warmup",    type=int,   default=3,
                   help="Warmup period (seconds); samples collected here are discarded.")
    p.add_argument("--output_json", default="",
                   help="Optional path to write the JSON stats report.")
    return p


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    # Parse only our args; leave ROS 2 args for rclpy.
    parsed, ros_args = parser.parse_known_args(sys.argv[1:])

    rclpy.init(args=[sys.argv[0]] + ros_args)

    node = LatencyBenchmarkNode(
        topic_out=parsed.topic_out,
        topic_in=parsed.topic_in,
        msg_size=parsed.msg_size,
        rate_hz=parsed.rate,
    )

    warmup_end   = time.monotonic() + parsed.warmup
    deadline     = warmup_end + parsed.duration
    warmup_done  = False

    log.info(f"Warming up for {parsed.warmup}s …")

    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if not warmup_done and time.monotonic() >= warmup_end:
                node.reset_stats()
                warmup_done = True
                log.info(f"Warmup complete. Collecting measurements for {parsed.duration}s …")
    except KeyboardInterrupt:
        log.info("Interrupted by user.")

    stats = node.print_stats()

    if parsed.output_json:
        out_path = Path(parsed.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, indent=2))
        log.info(f"Stats written to {out_path}")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
