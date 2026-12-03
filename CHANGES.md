# CHANGES

## v0.1 — initial version (2026-12-03)

New repo `rover_perception`: a re-implementation on public KITTI raw data (`2011_09_26_drive_0005_sync`)
of a rover camera + LiDAR perception pipeline. The original rover code stays on the lab machine.

### What was run, and where

There was no room on the development machine for the KITTI download, and Colab could not be run from it.
So the split is:

| What | Run? | Result |
|---|---|---|
| `python -m pytest` (tests/test_smoke.py, 6 tests: calibration parsing, projection, colour map, fusion distance per box with and without mask, drawing, full `run_pipeline` loop on a 4-frame synthetic KITTI-style folder with a fake detector) | **Yes**, locally (Windows, Python 3.12, OpenCV 4.12, NumPy 2.2) | **6 passed** |
| `calibration/intrinsic_calibration.py` on OpenCV's sample `left01..left14.jpg` (13 images; `left10.jpg` does not exist upstream) | **Yes**, locally | all 13 used; fx = 536.07, fy = 536.02, cx = 342.37, cy = 235.54; mean reprojection error **0.2346 px** (OpenCV RMS 0.4087 px); before/after image checked by eye |
| `notebooks/colab_demo.ipynb` | **No** (not runnable here). JSON validated, all code cells parse as Python | — |
| `run_pipeline.py` on real KITTI data, YOLOv5s / YOLOv8n-seg | **No** (needs the KITTI download and torch) | — |
| `ros2/perception_node.py` | **No** (no ROS 2 here). Compiles (`py_compile`) | — |

### Fixes made while testing

* `tests/test_smoke.py`: the wall-only test box was placed outside the synthetic wall (test bug), so it was moved onto the wall.
* `projection.draw_lidar`: drawing with one `cv2.circle` call per point took **~231 ms** for 27k points
  (local CPU). It now paints the dots with NumPy and takes **~15.5 ms**. This matters because it would have capped total FPS at about 4.
* Added `pytest.ini` so pytest does not pick up a parent folder's config.
* Notebook does not force a GPU runtime (works on CPU; GPU optional).

### Measured FPS

**Locally, synthetic data, CPU only (no detector):** one ~120k-point cloud, 27k points landing in a
375×1242 image, mean of 30 runs:

| stage | mean ms |
|---|---|
| projection (`project_lidar_to_image`) | 16.2 |
| fusion, 5 boxes (`box_distances`) | 5.2 |
| LiDAR drawing (`draw_lidar`) | 15.5 |

**On KITTI with the detector:** *not measured yet.* After the Colab run, cell 10 prints
`outputs/fps.txt` and `outputs/seg/fps.txt`. Paste them here:

| run | device | detection FPS | projection FPS | total FPS |
|---|---|---|---|---|
| YOLOv5s, all frames | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| YOLOv8n-seg, 40 frames | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

## Colab steps (exact)

1. **Push this repo to GitHub** (public, or private plus a token in the URL):
   ```bash
   cd rover_perception
   git add . && git commit -m "rover_perception: KITTI re-implementation"
   git remote add origin https://github.com/Preethana-c/mavro.git
   git branch -M main && git push -u origin main
   ```
2. **Open the notebook from GitHub in Colab:** go to https://colab.research.google.com → *File → Open notebook*
   → **GitHub** tab → paste `https://github.com/Preethana-c/mavro` → click
   `notebooks/colab_demo.ipynb`.
   (Shortcut: `https://colab.research.google.com/github/Preethana-c/mavro/blob/main/notebooks/colab_demo.ipynb`)
3. *(Optional, faster)* *Runtime → Change runtime type → T4 GPU → Save*. CPU also works, just slower.
4. In the **first code cell**, set `REPO_URL = "https://github.com/Preethana-c/mavro.git"`.
5. *Runtime → Run all*. If Colab warns "This notebook was not authored by Google", click *Run anyway*.
   The KITTI download (~0.5 GB) takes a few minutes. The detection run takes a few minutes on CPU and is much quicker on a GPU.
6. **Results in the notebook:** cell 5 shows the calibration YAML and before/after image, cell 8 plays the
   annotated video inline, cell 9 shows still frames, and cell 10 prints the measured FPS (copy it into the table above).
7. **Download the video:** cell 11 downloads `outputs.zip`, which contains `annotated.mp4`, the PNGs, `fps.txt`,
   `seg/` and `calibration/`. If the browser blocks the download, open the **Files** panel (folder icon on the
   left) → `rover_perception` → right-click `outputs.zip` (or `outputs/annotated.mp4`) → **Download**.
