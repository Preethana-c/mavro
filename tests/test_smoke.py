"""Smoke tests on synthetic data (no KITTI download, no torch needed).

Scene: a 375x1242 image, a fake KITTI calibration with a simple pinhole
camera, and a point cloud with
  * a "person" block 7.3 m ahead,
  * a wall 30 m ahead,
  * points behind the LiDAR (must be dropped),
  * points far to the side (outside the image, must be dropped).
"""
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration.kitti_calib import load_kitti_calib  # noqa: E402
from fusion import box_distances, draw_detections, make_label  # noqa: E402
from projection import depth_to_color, draw_lidar, project_lidar_to_image  # noqa: E402

H, W = 375, 1242
F, CX, CY = 700.0, 621.0, 187.0
PERSON_X = 7.3


def write_fake_calib(folder: Path):
    """KITTI-format files. Velodyne->camera is the usual axis swap:
    cam_x = -velo_y, cam_y = -velo_z, cam_z = velo_x."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "calib_cam_to_cam.txt").write_text(
        "calib_time: 09-Jan-2012 13:57:47\n"
        "corner_dist: 9.950000e-02\n"
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        f"P_rect_02: {F} 0 {CX} 0 0 {F} {CY} 0 0 0 1 0\n"
    )
    (folder / "calib_velo_to_cam.txt").write_text(
        "calib_time: 15-Mar-2012 11:37:16\n"
        "R: 0 -1 0 0 0 -1 1 0 0\n"
        "T: 0 0 0\n"
        "delta_f: 0 0\n"
    )
    return folder


def make_cloud(seed=0):
    rng = np.random.default_rng(seed)
    person = np.column_stack([np.full(500, PERSON_X), rng.uniform(-0.3, 0.3, 500), rng.uniform(-1.0, 0.7, 500)])
    wall = np.column_stack([np.full(2000, 30.0), rng.uniform(-15, 15, 2000), rng.uniform(-1.5, 3.0, 2000)])
    behind = np.column_stack([rng.uniform(-20, -1, 300), rng.uniform(-5, 5, 300), rng.uniform(-1, 1, 300)])
    side = np.column_stack([np.full(100, 5.0), np.full(100, 40.0), np.zeros(100)])  # far left, off-image
    xyz = np.vstack([person, wall, behind, side])
    return np.hstack([xyz, np.ones((len(xyz), 1))]).astype(np.float32)  # + reflectance column


# Person spans u = 621 +- 700*0.3/7.3 (~592..650), v = 187 + 700*[-0.7, 1.0]/7.3 (~120..283)
PERSON_BOX = [585, 115, 657, 290]
WALL_BOX = [300, 130, 400, 200]   # only wall points (wall spans u ~271..971 at 30 m)
SKY_BOX = [100, 0, 200, 60]       # no points at all


@pytest.fixture
def calib(tmp_path):
    return load_kitti_calib(write_fake_calib(tmp_path / "calib"))


def test_calib_parsing(calib):
    assert calib.P2.shape == (3, 4) and calib.R0_rect.shape == (4, 4) and calib.Tr_velo_to_cam.shape == (4, 4)
    # A point 10 m straight ahead of the LiDAR lands on the principal point.
    u, v, w = calib.velo_to_image() @ np.array([10.0, 0, 0, 1])
    assert np.allclose([u / w, v / w], [CX, CY])


def test_projection(calib):
    uv, depth = project_lidar_to_image(make_cloud(), calib, (H, W))
    assert len(uv) == len(depth) > 0
    assert (depth > 0).all()                                    # nothing behind the camera
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < W).all()       # inside the image
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < H).all()
    assert len(uv) <= 2500                                      # behind/side points removed
    assert np.isclose(depth.min(), PERSON_X) and np.isclose(depth.max(), 30.0)


def test_colors_near_red_far_cyan():
    near, far = depth_to_color([1.0, 100.0])
    assert tuple(near) == (0, 0, 255)      # BGR red
    assert tuple(far) == (255, 255, 0)     # BGR cyan


def test_fusion_distance_per_box(calib):
    uv, depth = project_lidar_to_image(make_cloud(), calib, (H, W))
    boxes = np.array([PERSON_BOX, WALL_BOX, SKY_BOX], np.float32)
    d = box_distances(boxes, uv, depth)
    assert abs(d[0] - PERSON_X) < 0.2       # median ignores the wall points behind the person
    assert abs(d[1] - 30.0) < 1e-3
    assert np.isnan(d[2])                   # no points -> NaN

    # With a mask that covers only the person, the wall points in the box are excluded entirely.
    masks = np.zeros((3, H, W), bool)
    masks[0, 120:284, 592:651] = True
    masks[1, 130:200, 300:400] = True
    d_mask = box_distances(boxes, uv, depth, masks)
    assert np.isclose(d_mask[0], PERSON_X)


def test_labels_and_drawing(calib):
    assert make_label("person", 0.8412, 7.31) == "person 0.84 | 7.3 m"
    assert make_label("car", 0.5, float("nan")) == "car 0.50 | n/a"

    image = np.full((H, W, 3), 60, np.uint8)
    uv, depth = project_lidar_to_image(make_cloud(), calib, image.shape)
    lidar_vis = draw_lidar(image, uv, depth)
    assert lidar_vis.shape == image.shape and (lidar_vis != image).any()

    dets = {"boxes": np.array([PERSON_BOX], np.float32), "classes": ["person"],
            "confidences": np.array([0.84], np.float32), "masks": np.ones((1, H, W), bool)}
    vis = draw_detections(lidar_vis, dets, box_distances(dets["boxes"], uv, depth))
    assert vis.shape == image.shape and (vis != lidar_vis).any()

    empty = {"boxes": np.zeros((0, 4), np.float32), "classes": [], "confidences": np.zeros(0), "masks": None}
    assert (draw_detections(image, empty, np.zeros(0)) == image).all()


class FakeDetector:
    """Stands in for YOLO: always 'sees' a person at PERSON_BOX."""
    device, backend = "cpu", "fake"

    def __call__(self, image):
        return {"boxes": np.array([PERSON_BOX], np.float32), "classes": ["person"],
                "confidences": np.array([0.84], np.float32), "masks": None}


def test_run_pipeline_end_to_end(tmp_path):
    """Build a tiny KITTI-style drive folder and run the full loop with a fake detector."""
    import run_pipeline

    calib_dir = write_fake_calib(tmp_path / "2011_09_26")
    drive = calib_dir / "2011_09_26_drive_0005_sync"
    (drive / "image_02" / "data").mkdir(parents=True)
    (drive / "velodyne_points" / "data").mkdir(parents=True)
    for i in range(4):
        name = f"{i:010d}"
        cv2.imwrite(str(drive / "image_02" / "data" / f"{name}.png"), np.full((H, W, 3), 80, np.uint8))
        make_cloud(seed=i).tofile(drive / "velodyne_points" / "data" / f"{name}.bin")

    out = tmp_path / "outputs"
    args = Namespace(drive_dir=str(drive), calib_dir=str(calib_dir), out=str(out), seg=False,
                     seg_model="", conf=0.25, device="cpu", max_frames=0, num_png=2)
    stats = run_pipeline.run(args, detector=FakeDetector())

    assert (out / "annotated.mp4").stat().st_size > 0
    assert len(list(out.glob("annotated_*.png"))) == 2
    assert (out / "fps.txt").exists() and stats["frames_timed"] == 3
    assert stats["total"]["fps"] > 0
