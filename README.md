# rover_perception

**A clean re-implementation, on public KITTI data, of a rover camera + LiDAR perception pipeline.**

> This is **not** the original rover code. The original lab code runs on the lab machine with the
> rover's own camera and LiDAR and is not in this repository. This repo rebuilds the same ideas
> (detection, segmentation, LiDAR-camera calibration and projection, distance fusion, ROS 2 node)
> on the public KITTI raw recording `2011_09_26_drive_0005_sync`, so it can be run and inspected
> by anyone.

## Quick start

* **Colab (easiest):** open `notebooks/colab_demo.ipynb` from GitHub in Colab, set `REPO_URL` in the
  first cell, then *Runtime → Run all*. Works on CPU; uses a GPU if the runtime has one. See `CHANGES.md` for exact steps.
* **Local:**
  ```bash
  pip install -r requirements.txt
  bash scripts/download_kitti_sample.sh          # ~0.5 GB of zips into ./data
  python run_pipeline.py                         # YOLOv5s boxes  -> outputs/
  python run_pipeline.py --seg --out outputs/seg # YOLOv8n-seg masks
  python -m pytest                               # synthetic smoke test, no download needed
  ```

## Pipeline

```
 image_02/*.png ──► detection.py ──────────────┐  boxes, classes, confidences, (masks)
 (camera)           YOLOv5s / YOLOv8n-seg       │
                                                ▼
 velodyne/*.bin ──► projection.py ──► (u, v, depth) ──► fusion.py ──► "person 0.84 | 7.3 m"
 (LiDAR)            y = P2·R0_rect·Tr·x          per point          median depth in box/mask
                        ▲                                                │
 calib_*.txt ─────► calibration/kitti_calib.py                           ▼
                                               run_pipeline.py ─► outputs/annotated.mp4, PNGs, fps.txt
                                               ros2/perception_node.py ─► ROS 2 topics
```

| File | What it does |
|---|---|
| `detection.py` | `Detector`: YOLOv5s from `torch.hub.load('ultralytics/yolov5', 'yolov5s')` for boxes; with `segment=True`, **YOLOv8n-seg** (`yolov8n-seg.pt`, `ultralytics` package) for instance masks. Returns `boxes, classes, confidences, masks`. If torch.hub fails (network/version issues) it prints a warning and loads `yolov5su.pt` through `ultralytics` instead. |
| `calibration/intrinsic_calibration.py` | OpenCV checkerboard calibration (`findChessboardCorners` → `cornerSubPix` → `calibrateCamera`). Saves K, distortion, mean reprojection error to YAML plus a before/after undistortion image. |
| `calibration/kitti_calib.py` | Parses KITTI `calib_cam_to_cam.txt` and `calib_velo_to_cam.txt` into `P2`, `R0_rect`, `Tr_velo_to_cam`. |
| `projection.py` | Projects LiDAR points into the image and draws them as small dots coloured by distance (near = red/yellow, far = green/cyan). |
| `fusion.py` | Distance per object = median depth of LiDAR points inside the box (or the mask), and drawing of `class conf \| distance` labels. |
| `run_pipeline.py` | Loops over the frames; writes `outputs/annotated.mp4`, a few PNGs, and measured FPS (`fps.txt`, `fps.json`). |
| `ros2/perception_node.py` | ROS 2 `rclpy` node: subscribes `/camera/image_raw` + `/lidar/points`, publishes `/perception/annotated_image` and `/perception/detections` (JSON in `std_msgs/String`). |
| `notebooks/colab_demo.ipynb` | Self-contained Colab demo: clone, install, download, calibrate, run, show video, zip outputs. |
| `tests/test_smoke.py` | Synthetic 375×1242 image + synthetic point cloud + fake KITTI calibration; checks projection, fusion, drawing and the full `run_pipeline` loop with a fake detector. |

**Which segmentation model?** `yolov8n-seg` (Ultralytics). It is a different, newer model family than
the YOLOv5s detector, but its pretrained weights download automatically with the `ultralytics` package
and it uses the same 80 COCO classes. Choose another checkpoint with `--seg_model`.

## The projection formula in plain words

```
y = P2 · R0_rect · Tr_velo_to_cam · x
```

* `x = [X, Y, Z, 1]` is a LiDAR point in the Velodyne frame (X forward, Y left, Z up), with a 1 appended
  so that rotations **and** translations can be written as one matrix multiply ("homogeneous coordinates").
* `Tr_velo_to_cam` (4×4) is the **extrinsic** calibration: it rotates and shifts the point from the
  LiDAR's coordinate frame into the camera's frame (camera: x right, y down, z forward).
* `R0_rect` (4×4) is a small rotation that "rectifies" the camera, i.e. lines the KITTI cameras up so
  their images are in a common, aligned plane.
* `P2` (3×4) is the **intrinsic** projection of camera 2 (the left colour camera, `image_02`): focal
  length and image centre. It turns a 3D point in front of the camera into `y = [u·w, v·w, w]`.
* Divide by the last number to get the pixel: `u = y0 / y2`, `v = y1 / y2`. `w` (= camera z) is the
  point's depth in metres.

Before projecting we drop points behind the LiDAR (`X ≤ 0`) and behind the camera (`z ≤ 0.5 m`), and
after projecting we keep only pixels inside the image. Each Velodyne laser sweeps a circle around the car,
so in the image each of the 64 lasers shows up as a roughly horizontal line of dots.

**Distance** reported in labels is the camera **z** (forward distance), not the straight-line range.

## How the parts map to the skills

| Skill | Where in this repo |
|---|---|
| Detection | `detection.py`: YOLOv5s via `torch.hub`, 80 COCO classes, confidence threshold `--conf`. |
| Segmentation | `detection.py` with `--seg`: YOLOv8n-seg instance masks; `fusion.py` then uses only LiDAR points on the mask. |
| Real-time detection | `run_pipeline.py` measures and prints per-stage FPS (detection, projection, total). KITTI records at 10 Hz, so "real-time" here would mean total ≥ 10 FPS **on the hardware used**; check `outputs/fps.txt` rather than assuming it. |
| Sensor calibration | Intrinsics: `calibration/intrinsic_calibration.py` (checkerboard). LiDAR–camera extrinsics: read from KITTI's files in `calibration/kitti_calib.py` and applied in `projection.py`. This repo does **not** estimate extrinsics itself. |
| ROS | `ros2/perception_node.py`: the same functions wrapped in an `rclpy` node with image/point-cloud subscribers and image/detection publishers. |

## Limitations

* **No accuracy evaluation.** Neither detection quality nor distance accuracy was measured, so no
  accuracy or reliability numbers are claimed. The only numbers reported are measured run times.
* **Box median can be wrong.** A box also contains ground and background points. If those outnumber the
  object's points (thin objects, ground visible at the bottom of the box) the median shifts toward them.
  The `--seg` mask option reduces this; removing ground points first would reduce it further (not done here).
* **Sparse LiDAR at range.** Small or far objects may get fewer than 3 points, and are then labelled `n/a`.
* **No time synchronisation or motion compensation** beyond KITTI's own `_sync` frame pairing. The ROS
  node pairs each image with the latest cloud if their stamps are within `max_time_diff`.
* **Pretrained COCO models** with no fine-tuning; classes are COCO classes, not rover-specific ones.
* **No tracking:** each frame is processed independently.
* **ROS 2 node not run in this repo's testing** (it needs a ROS 2 install and live or bagged topics). It is
  written for ROS 2 Humble or newer and assumes a KITTI-format calibration folder.
* **FPS depends on hardware** (Colab CPU vs GPU differ a lot); the first frame is excluded as warm-up.
* KITTI data is licensed CC BY-NC-SA 3.0 (non-commercial use).
