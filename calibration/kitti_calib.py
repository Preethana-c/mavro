"""Parse KITTI raw calibration files into the three matrices we need.

KITTI raw gives two text files per recording day:
  calib_cam_to_cam.txt   -> P_rect_02 (3x4 projection of the rectified left colour camera)
                            R_rect_00 (3x3 rectifying rotation)
  calib_velo_to_cam.txt  -> R (3x3) and T (3x1): Velodyne frame -> camera-0 frame

We return them in homogeneous form so that a LiDAR point x = [X, Y, Z, 1]
lands in the image with:   y = P2 @ R0_rect @ Tr_velo_to_cam @ x
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class KittiCalib:
    P2: np.ndarray              # (3, 4) projection matrix of camera 2 (image_02)
    R0_rect: np.ndarray         # (4, 4) rectification rotation, padded to 4x4
    Tr_velo_to_cam: np.ndarray  # (4, 4) rigid transform LiDAR -> camera

    def velo_to_image(self) -> np.ndarray:
        """The full (3, 4) matrix that maps a homogeneous LiDAR point to pixels."""
        return self.P2 @ self.R0_rect @ self.Tr_velo_to_cam


def read_calib_file(path) -> dict:
    """Read 'key: v1 v2 ...' lines into {key: np.array}. Non-numeric lines are skipped."""
    data = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            try:
                data[key.strip()] = np.array([float(v) for v in value.split()])
            except ValueError:
                pass  # e.g. "calib_time: 09-Jan-2012 13:57:47"
    return data


def load_kitti_calib(calib_dir, cam: int = 2) -> KittiCalib:
    """Load P2, R0_rect and Tr_velo_to_cam from a KITTI raw date folder (e.g. data/2011_09_26)."""
    calib_dir = Path(calib_dir)
    cam_to_cam = read_calib_file(calib_dir / "calib_cam_to_cam.txt")
    velo_to_cam = read_calib_file(calib_dir / "calib_velo_to_cam.txt")

    P2 = cam_to_cam[f"P_rect_0{cam}"].reshape(3, 4)

    R0_rect = np.eye(4)
    R0_rect[:3, :3] = cam_to_cam["R_rect_00"].reshape(3, 3)

    Tr = np.eye(4)
    Tr[:3, :3] = velo_to_cam["R"].reshape(3, 3)
    Tr[:3, 3] = velo_to_cam["T"].reshape(3)

    return KittiCalib(P2=P2, R0_rect=R0_rect, Tr_velo_to_cam=Tr)


if __name__ == "__main__":
    import sys
    c = load_kitti_calib(sys.argv[1] if len(sys.argv) > 1 else "data/2011_09_26")
    np.set_printoptions(precision=4, suppress=True)
    print("P2 =\n", c.P2, "\nR0_rect =\n", c.R0_rect, "\nTr_velo_to_cam =\n", c.Tr_velo_to_cam)
