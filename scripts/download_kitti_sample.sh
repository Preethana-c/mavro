#!/usr/bin/env bash
# Download the KITTI raw sample used by this repo (~0.5 GB of zips) into ./data.
# Result:
#   data/2011_09_26/calib_cam_to_cam.txt
#   data/2011_09_26/calib_velo_to_cam.txt
#   data/2011_09_26/2011_09_26_drive_0005_sync/{image_02,velodyne_points,...}
# KITTI is licensed CC BY-NC-SA 3.0 (non-commercial); see https://www.cvlibs.net/datasets/kitti/
set -euo pipefail

DATA_DIR="${1:-data}"
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
mkdir -p "$DATA_DIR"

wget -nc -P "$DATA_DIR" "$BASE/2011_09_26_drive_0005/2011_09_26_drive_0005_sync.zip"
wget -nc -P "$DATA_DIR" "$BASE/2011_09_26_calib.zip"

unzip -q -n "$DATA_DIR/2011_09_26_drive_0005_sync.zip" -d "$DATA_DIR"
unzip -q -n "$DATA_DIR/2011_09_26_calib.zip" -d "$DATA_DIR"

ls "$DATA_DIR/2011_09_26"
echo "Done. Frames: $(ls "$DATA_DIR/2011_09_26/2011_09_26_drive_0005_sync/image_02/data" | wc -l)"
