"""Run detection + LiDAR projection + fusion over a KITTI raw drive.

Writes:
  <out>/annotated.mp4             every frame: LiDAR dots + boxes + "class conf | distance"
  <out>/annotated_XXXXXXXXXX.png  a few full frames
  <out>/lidar_only_XXXXXXXXXX.png the same frames with only the LiDAR overlay
  <out>/fps.txt and fps.json      measured timings

Example:
  python run_pipeline.py                       # YOLOv5s boxes
  python run_pipeline.py --seg --out outputs/seg --max_frames 30   # YOLOv8n-seg masks
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from calibration.kitti_calib import load_kitti_calib
from fusion import box_distances, draw_detections
from projection import draw_lidar, project_lidar_to_image


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drive_dir", default="data/2011_09_26/2011_09_26_drive_0005_sync")
    p.add_argument("--calib_dir", default="data/2011_09_26")
    p.add_argument("--out", default="outputs")
    p.add_argument("--seg", action="store_true", help="instance segmentation (YOLOv8n-seg) instead of YOLOv5s boxes")
    p.add_argument("--seg_model", default="yolov8n-seg.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument("--max_frames", type=int, default=0, help="0 = all frames")
    p.add_argument("--num_png", type=int, default=3, help="how many frames to also save as PNG")
    return p.parse_args(argv)


def load_velodyne(path):
    """KITTI .bin = float32 [x, y, z, reflectance] per point."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def to_h264(src, dst):
    """OpenCV writes 'mp4v', which browsers/Colab cannot play. Re-encode with ffmpeg if present."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
               "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(dst)]
        if subprocess.run(cmd).returncode == 0:
            os.remove(src)
            return True
    os.replace(src, dst)
    return False


def run(args, detector=None):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drive = Path(args.drive_dir)

    image_paths = sorted((drive / "image_02" / "data").glob("*.png"))
    if args.max_frames:
        image_paths = image_paths[: args.max_frames]
    if not image_paths:
        raise SystemExit(f"No images found in {drive / 'image_02' / 'data'}")
    velo_dir = drive / "velodyne_points" / "data"

    calib = load_kitti_calib(args.calib_dir)
    if detector is None:
        from detection import Detector
        detector = Detector(segment=args.seg, seg_model=args.seg_model, conf=args.conf, device=args.device)

    png_ids = set(np.linspace(0, len(image_paths) - 1, args.num_png).astype(int).tolist()) if args.num_png else set()
    tmp_video = out / "annotated_mp4v.mp4"
    writer = None
    t_det, t_proj, t_total = [], [], []

    for i, img_path in enumerate(image_paths):
        t_start = time.perf_counter()
        image = cv2.imread(str(img_path))
        points = load_velodyne(velo_dir / (img_path.stem + ".bin"))

        t0 = time.perf_counter()
        dets = detector(image)                                        # detection / segmentation
        t1 = time.perf_counter()
        uv, depth = project_lidar_to_image(points, calib, image.shape)  # LiDAR -> pixels
        t2 = time.perf_counter()
        distances = box_distances(dets["boxes"], uv, depth, dets["masks"])  # fusion
        lidar_vis = draw_lidar(image, uv, depth)
        vis = draw_detections(lidar_vis, dets, distances)

        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))  # KITTI = 10 Hz
        writer.write(vis)
        if i in png_ids:
            cv2.imwrite(str(out / f"annotated_{img_path.stem}.png"), vis)
            cv2.imwrite(str(out / f"lidar_only_{img_path.stem}.png"), lidar_vis)
        t_end = time.perf_counter()

        t_det.append(t1 - t0)
        t_proj.append(t2 - t1)
        t_total.append(t_end - t_start)
        if i % 20 == 0:
            labels = [f"{c} {d:.1f}m" for c, d in zip(dets["classes"], distances) if not np.isnan(d)]
            print(f"frame {i:4d}: {len(dets['boxes'])} objects, {len(uv)} LiDAR pts in image  {labels[:4]}")

    writer.release()
    h264 = to_h264(tmp_video, out / "annotated.mp4")

    # Timing: skip frame 0 (model warm-up / CUDA init) when there is more than one frame.
    skip = 1 if len(t_total) > 1 else 0
    stats = {"device": str(getattr(detector, "device", "n/a")),
             "backend": getattr(detector, "backend", "n/a"),
             "mode": "segmentation" if args.seg else "detection",
             "frames_timed": len(t_total) - skip, "h264_video": h264}
    lines = [f"device={stats['device']} backend={stats['backend']} mode={stats['mode']} "
             f"frames_timed={stats['frames_timed']} (first frame excluded as warm-up)",
             f"{'stage':<12}{'mean ms':>10}{'FPS':>9}"]
    for name, ts in [("detection", t_det), ("projection", t_proj), ("total", t_total)]:
        ms = 1000 * float(np.mean(ts[skip:]))
        stats[name] = {"mean_ms": round(ms, 2), "fps": round(1000 / ms, 2) if ms > 0 else None}
        lines.append(f"{name:<12}{ms:>10.1f}{1000 / ms if ms > 0 else float('inf'):>9.1f}")
    lines.append("total = read files + detection + projection + fusion + drawing + video/PNG write")

    report = "\n".join(lines)
    print(report)
    (out / "fps.txt").write_text(report + "\n")
    (out / "fps.json").write_text(json.dumps(stats, indent=2))
    print(f"Saved video to {out / 'annotated.mp4'}")
    return stats


if __name__ == "__main__":
    run(parse_args())
