# Capstone Physical AI — Real2Sim Robot Learning Pipeline

A synthetic data pipeline for robot policy learning. Captures a real-world scene with NVIDIA Omniverse NuRec, generates diverse training images with Cosmos Transfer, fine-tunes YOLOv8, and deploys the trained model as a ROS 2 policy node.

```
Real World Camera
       │
       ▼
  NuRec Export ──► scene.usd
                       │
                       ▼
             Isaac Sim Physics Setup ──► physics_scene.usd
                                                │
       Reference Images ──► Cosmos Transfer ──► Synthetic Variants
                                                │
                                                ▼
                                         YOLOv8 Training ──► best.pt
                                                                │
                                                                ▼
                                              ROS 2 Policy Node (inference)
                                                                │
                                                                ▼
                                                         Robot Control
```

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Pipeline Overview](#pipeline-overview)
4. [Step-by-Step Usage](#step-by-step-usage)
   - [Step 1 — Real2Sim: NuRec Export](#step-1--real2sim-nurec-export)
   - [Step 2 — Real2Sim: Physics Setup](#step-2--real2sim-physics-setup)
   - [Step 3 — Generate Synthetic Variants](#step-3--generate-synthetic-variants)
   - [Step 4 — Compile YOLO Dataset](#step-4--compile-yolo-dataset)
   - [Step 5 — Train YOLOv8](#step-5--train-yolov8)
   - [Step 6 — Run ROS 2 Policy Node](#step-6--run-ros-2-policy-node)
   - [Step 7 — Benchmark Latency](#step-7--benchmark-latency)
5. [TODO Checklist](#todo-checklist)
6. [Project Structure](#project-structure)

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | System Python for ML scripts |
| CUDA | 11.8 + | Required for GPU training and Cosmos Transfer |
| ROS 2 | Humble | Required for `ros_bridge/` and `capstone_policy_ros/` |
| NVIDIA Isaac Sim | 4.0+ | Required for `real2sim/` scripts |
| NVIDIA Omniverse | Latest | Bundled with Isaac Sim |
| Cosmos Transfer SDK | Latest | Optional — scripts run in dry-run mode without it |

> **Isaac Sim Python**: The `real2sim/` scripts **must** be run with Isaac Sim's bundled Python interpreter, not your system Python. See [Step 1](#step-1--real2sim-nurec-export) for the exact command.

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd capstone-physical-ai
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

> ROS 2 packages (`rclpy`, `std_msgs`, `sensor_msgs`) are **not** installed via pip. Install them through `apt` / `rosdep`:
> ```bash
> sudo apt install ros-humble-rclpy ros-humble-std-msgs ros-humble-sensor-msgs
> ```

### 3. Install Cosmos Transfer (when available)

```bash
# TODO: Uncomment when the SDK is publicly released
# pip install cosmos-transfer1
# or
# git clone https://github.com/NVIDIA/cosmos-transfer1 && cd cosmos-transfer1 && pip install -e .
```

Until then, `generate_variants.py` runs in **dry-run mode** (brightness-jittered copies of source images) so the rest of the pipeline remains fully testable.

### 4. Install Isaac Sim

Download and install Isaac Sim via the [NVIDIA Omniverse Launcher](https://developer.nvidia.com/isaac-sim).  
Default install paths:
- **Linux**: `~/.local/share/ov/pkg/isaac_sim-*/`
- **Windows**: `C:\Users\<user>\AppData\Local\ov\pkg\isaac_sim-*\`

### 5. Build the ROS 2 package

```bash
cd capstone_policy_ros
colcon build
source install/setup.bash
cd ..
```

---

## Pipeline Overview

```
Step 1  real2sim/nurec_export.py     Capture scene → scene.usd
Step 2  real2sim/physics_setup.py    Add colliders + robot → physics_scene.usd
Step 3  synthetic_data/generate_variants.py    scene images → N synthetic variants
Step 4  synthetic_data/compile_dataset.py      variants + labels → YOLO dataset
Step 5  synthetic_data/train_detection.py      YOLO dataset → best.pt weights
Step 6  capstone_policy_ros policy_node        camera feed → robot commands (ROS 2)
Step 7  ros_bridge/benchmark_latency.py        measure end-to-end latency
```

---

## Step-by-Step Usage

### Step 1 — Real2Sim: NuRec Export

Reconstructs the physical scene from video/images using Omniverse NuRec and exports it as a USD file.

> **Must use Isaac Sim's Python interpreter.**

```bash
# Linux
~/.local/share/ov/pkg/isaac_sim-*/python.sh real2sim/nurec_export.py \
    --input_nurec_path  /path/to/nurec_capture \
    --output_usd_path   data/scene.usd

# Windows (run in Command Prompt or PowerShell)
"C:\Users\<user>\AppData\Local\ov\pkg\isaac_sim-*\python.bat" `
    real2sim/nurec_export.py `
    --input_nurec_path  C:\data\nurec_capture `
    --output_usd_path   C:\data\scene.usd
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--input_nurec_path` | *(required)* | NuRec project directory or `.nurec` file |
| `--output_usd_path` | *(required)* | Destination USD file path |
| `--nurec_extension` | `omni.nurec` | Kit extension ID — update if your version differs |
| `--up_axis` | `Y` | USD stage up-axis (`Y` or `Z`) |

> **TODO**: Open `real2sim/nurec_export.py` and uncomment one of the three NuRec loading patterns (lines ~90–110) that matches your NuRec version.

---

### Step 2 — Real2Sim: Physics Setup

Imports the scene USD into Isaac Sim, applies physics colliders to all meshes, and spawns the robot at the calibrated pose.

> **Must use Isaac Sim's Python interpreter.**

```bash
# Linux
~/.local/share/ov/pkg/isaac_sim-*/python.sh real2sim/physics_setup.py \
    --scene_usd   data/scene.usd \
    --robot_usd   /path/to/franka/franka.usd \
    --output_usd  data/physics_scene.usd \
    --robot_pos   0.5 0.0 0.0 \
    --robot_rot   1.0 0.0 0.0 0.0

# Windows
"C:\Users\<user>\AppData\Local\ov\pkg\isaac_sim-*\python.bat" `
    real2sim/physics_setup.py `
    --scene_usd   C:\data\scene.usd `
    --robot_usd   "omniverse://localhost/NVIDIA/Assets/Isaac/4.0/Isaac/Robots/Franka/franka.usd" `
    --output_usd  C:\data\physics_scene.usd
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--scene_usd` | *(required)* | NuRec-exported environment USD |
| `--robot_usd` | *(required)* | Robot asset USD (from Isaac Sim asset library) |
| `--output_usd` | *(required)* | Output path for combined physics-enabled USD |
| `--robot_pos X Y Z` | `0 0 0` | Robot base position (metres) from Real2Sim calibration |
| `--robot_rot W X Y Z` | `1 0 0 0` | Robot base orientation quaternion from calibration |
| `--collision_approx` | `convexHull` | Use `convexDecomposition` for complex concave meshes |
| `--no_ground_plane` | *(flag)* | Omit the default ground plane |

> **TODO**: Replace `--robot_pos` and `--robot_rot` with the values output by your Real2Sim calibration procedure.

---

### Step 3 — Generate Synthetic Variants

Generates N appearance variants of each reference image using NVIDIA Cosmos Transfer.

```bash
python synthetic_data/generate_variants.py \
    --input_dir    data/reference_images \
    --output_dir   data/synthetic_variants \
    --prompt       "a factory floor with bright fluorescent lighting and metal shelves" \
    --num_variants 10 \
    --strength     0.75 \
    --guidance_scale 7.5
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--input_dir` | *(required)* | Directory of reference images |
| `--output_dir` | *(required)* | Destination for generated variants |
| `--prompt` | *(required)* | Text description of the target environment |
| `--num_variants` | `5` | Variants to generate per source image |
| `--strength` | `0.75` | Denoising strength (0 = unchanged, 1 = full generation) |
| `--guidance_scale` | `7.5` | How closely to follow the text prompt |
| `--model_path` | `nvidia/cosmos-transfer1` | Local path or HuggingFace ID of the Cosmos checkpoint |
| `--skip_existing` | *(flag)* | Skip files that already exist (useful for resuming) |
| `--dtype` | `float16` | Weight dtype — use `float16` to halve VRAM usage |

> Without the Cosmos SDK installed the script runs in **dry-run mode**, outputting brightness-varied copies. This lets you test Steps 4 and 5 immediately.

---

### Step 4 — Compile YOLO Dataset

Converts variant images and their annotations into a YOLOv8 dataset with a `dataset.yaml`.

```bash
# From YOLO .txt labels (default)
python synthetic_data/compile_dataset.py \
    --input_data_dir  data/synthetic_variants \
    --output_yolo_dir data/yolo_dataset \
    --label_format    yolo \
    --class_names     "target_object" \
    --split_ratio     0.8

# From binary PNG masks
python synthetic_data/compile_dataset.py \
    --input_data_dir  data/synthetic_variants \
    --output_yolo_dir data/yolo_dataset \
    --label_format    mask \
    --mask_suffix     _mask \
    --class_names     "target_object"

# From a COCO JSON file
python synthetic_data/compile_dataset.py \
    --input_data_dir  data/synthetic_variants \
    --output_yolo_dir data/yolo_dataset \
    --label_format    coco \
    --coco_json       annotations.json \
    --class_names     "cup,bottle,robot_arm"
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--input_data_dir` | *(required)* | Root of the raw synthetic dataset |
| `--output_yolo_dir` | *(required)* | Where to write the YOLO dataset |
| `--label_format` | `yolo` | Input annotation format: `yolo`, `mask`, or `coco` |
| `--class_names` | `target_object` | Comma-separated class names |
| `--split_ratio` | `0.8` | Fraction of images used for training |
| `--mask_suffix` | `_mask` | Suffix identifying mask files (mask format only) |
| `--min_area_px` | `100` | Discard bounding boxes smaller than this area (mask format) |

**Expected input layout for `--label_format yolo`:**
```
data/synthetic_variants/
├── images/
│   ├── frame001.jpg
│   └── frame002.jpg
└── labels/
    ├── frame001.txt
    └── frame002.txt
```

> **TODO**: Update `--class_names` to match your actual object classes before training.

---

### Step 5 — Train YOLOv8

Fine-tunes YOLOv8 on the compiled dataset, validates, and optionally exports weights.

```bash
# Standard training run
python synthetic_data/train_detection.py \
    --data_yaml      data/yolo_dataset/dataset.yaml \
    --model_weights  yolov8n.pt \
    --epochs         100 \
    --batch          16 \
    --img_size       640

# Training with ONNX export for the ROS 2 node
python synthetic_data/train_detection.py \
    --data_yaml     data/yolo_dataset/dataset.yaml \
    --model_weights yolov8m.pt \
    --epochs        200 \
    --export_format onnx

# Resume an interrupted run
python synthetic_data/train_detection.py \
    --data_yaml data/yolo_dataset/dataset.yaml \
    --resume
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data_yaml` | *(required)* | Path to `dataset.yaml` from Step 4 |
| `--model_weights` | `yolov8n.pt` | Starting checkpoint (`n/s/m/l/x`) |
| `--epochs` | `100` | Total training epochs |
| `--batch` | `16` | Batch size (`-1` = AutoBatch) |
| `--img_size` | `640` | Input resolution |
| `--patience` | `50` | Early-stop patience (0 = disabled) |
| `--export_format` | *(none)* | `onnx`, `engine` (TensorRT), `torchscript` |
| `--resume` | *(flag)* | Resume last interrupted run |

Trained weights are saved to `runs/capstone_detect/exp/weights/best.pt`.

> **Model size guide**: Start with `yolov8n.pt` for fast iteration. Switch to `yolov8m.pt` or larger once the pipeline is working end-to-end.

---

### Step 6 — Run ROS 2 Policy Node

The policy node loads `best.pt`, subscribes to a camera image topic, runs
YOLOv8 inference on every frame, and publishes a `Twist` velocity command
that drives the robot toward the detected object.

#### 6.1 — Build the package

```bash
cd capstone_policy_ros
colcon build
source install/setup.bash
cd ..
```

#### 6.2 — Install runtime dependencies

```bash
pip install ultralytics
sudo apt install ros-humble-cv-bridge   # image conversion
```

#### 6.3 — Launch the node

```bash
source /opt/ros/humble/setup.bash
source capstone_policy_ros/install/setup.bash

ros2 run capstone_policy_ros policy_node \
    --ros-args -p model_path:=runs/capstone_detect/exp/weights/best.pt
```

#### 6.4 — Override any parameter at launch

All behaviour is configurable without editing code:

```bash
ros2 run capstone_policy_ros policy_node --ros-args \
    -p model_path:=/abs/path/to/best.pt \
    -p camera_topic:=/camera/image_raw \
    -p cmd_topic:=/robot/cmd \
    -p confidence:=0.6 \
    -p target_class_id:=0 \
    -p target_area_ratio:=0.10 \
    -p linear_gain:=1.0 \
    -p angular_gain:=2.0 \
    -p max_linear:=0.3 \
    -p max_angular:=1.0
```

**ROS 2 parameters:**

| Parameter | Default | Description |
|---|---|---|
| `model_path` | `best.pt` | Path to `best.pt` from Step 5 |
| `camera_topic` | `/camera/image_raw` | Input image topic (`sensor_msgs/Image`) |
| `cmd_topic` | `/robot/cmd` | Output velocity topic (`geometry_msgs/Twist`) |
| `debug_topic` | `/policy/debug_image` | Annotated image output (`sensor_msgs/Image`) |
| `confidence` | `0.5` | Minimum detection confidence to act on |
| `target_class_id` | `0` | YOLO class index to track (0 = first class in dataset.yaml) |
| `target_area_ratio` | `0.10` | Desired bbox area / image area — controls approach distance |
| `linear_gain` | `1.0` | P-gain for forward velocity |
| `angular_gain` | `2.0` | P-gain for angular (turning) velocity |
| `max_linear` | `0.3` | Maximum forward velocity (m/s) |
| `max_angular` | `1.0` | Maximum angular velocity (rad/s) |

#### 6.5 — Control policy

The node implements a proportional controller:

```
angular.z = clip(-angular_gain × (bbox_cx - 0.5),  ±max_angular)
linear.x  = clip( linear_gain  × (target_area_ratio - bbox_area), ±max_linear)
```

- When no target is detected the node publishes a **zero Twist** (safe stop).
- `bbox_cx` is the normalised horizontal centre of the best detection (0 = left, 1 = right).
- `bbox_area` is `bbox_w × bbox_h` in normalised units.

#### 6.6 — Visualise detections

The debug image (bounding boxes + confidence scores) is published on
`/policy/debug_image` and can be viewed in RViz or `rqt_image_view`:

```bash
ros2 run rqt_image_view rqt_image_view /policy/debug_image
```

The debug publisher is zero-overhead when no node is subscribed.

---

### Step 7 — Benchmark Latency

Measures round-trip latency between two ROS 2 topics and prints percentile statistics.

```bash
# Source ROS 2 first
source /opt/ros/humble/setup.bash

# Self-loopback test (requires an echo node on the pong topic)
python ros_bridge/benchmark_latency.py \
    --topic_out benchmark/ping \
    --topic_in  benchmark/pong \
    --rate      30 \
    --duration  30 \
    --output_json results/latency_report.json

# Measure policy node end-to-end latency
python ros_bridge/benchmark_latency.py \
    --topic_out /camera/image_raw \
    --topic_in  /robot/cmd \
    --duration  60 \
    --output_json results/policy_latency.json
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--topic_out` | `benchmark/ping` | Topic to publish to |
| `--topic_in` | `benchmark/pong` | Topic to receive responses from |
| `--rate` | `10.0` | Publish rate (Hz) |
| `--duration` | `30` | Measurement window (seconds, after warmup) |
| `--warmup` | `3` | Warmup period before recording starts (seconds) |
| `--output_json` | *(none)* | Save stats dict to this JSON file |

**Sample output:**
```
─── Latency Benchmark Results ─────────────────
  Messages  sent / received : 300 / 298
  Packet loss               : 0.667 %
  Latency min               : 1.243 ms
  Latency mean              : 3.817 ms
  Latency p50               : 3.612 ms
  Latency p95               : 7.204 ms
  Latency p99               : 11.038 ms
  Latency max               : 14.921 ms
  Latency std  (jitter)     : 1.923 ms
────────────────────────────────────────────────
```

---

## TODO Checklist

Before running end-to-end on real hardware, complete these items:

- [ ] Install NVIDIA Cosmos Transfer SDK and update the import in `generate_variants.py`
- [ ] Open `real2sim/nurec_export.py` and implement one of the three NuRec loading patterns
- [ ] Update `--robot_pos` / `--robot_rot` in `physics_setup.py` from your calibration output
- [ ] Set `--class_names` in `compile_dataset.py` to your actual object class names
- [ ] Choose the right YOLOv8 model size (`n/s/m/l/x`) based on your latency budget
- [ ] Fill in demo video metrics: latency (ms) and task success rate (%)

---

## Project Structure

```
capstone-physical-ai/
├── requirements.txt
├── README.md
├── synthetic_data/
│   ├── generate_variants.py     # Cosmos Transfer: reference images → synthetic variants
│   ├── compile_dataset.py       # Variants + annotations → YOLO dataset
│   └── train_detection.py       # Fine-tune YOLOv8, validate, export weights
├── ros_bridge/
│   └── benchmark_latency.py     # ROS 2 round-trip latency benchmarking
├── real2sim/
│   ├── nurec_export.py          # NuRec capture → USD (requires Isaac Sim Python)
│   └── physics_setup.py         # USD + colliders + robot → physics scene (requires Isaac Sim Python)
├── capstone_policy_ros/
│   └── capstone_policy_ros/
│       └── policy_node.py       # ROS 2 node: camera → YOLOv8 inference → robot commands
└── docs/
    ├── architecture_diagram.md  # Mermaid system architecture diagram
    └── demo_video_script.md     # 3–5 min demo video script template
```
