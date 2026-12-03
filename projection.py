"""Project Velodyne LiDAR points into the camera image and draw them.

Steps for every point x = [X, Y, Z] in the LiDAR frame (X forward, Y left, Z up):
  1. keep X > 0                      (in front of the LiDAR)
  2. x_cam = R0_rect @ Tr_velo_to_cam @ [X, Y, Z, 1]
  3. keep z_cam > min_depth          (in front of the camera; camera z points forward)
  4. [u*w, v*w, w] = P2 @ x_cam  ->  pixel (u, v) = divide by w
  5. keep 0 <= u < width and 0 <= v < height
"""
import cv2
import numpy as np


def project_lidar_to_image(points, calib, image_shape, min_depth=0.5):
    """Return (uv, depth): uv is (N, 2) pixel coords, depth is (N,) camera-z in metres."""
    xyz = points[:, :3]
    xyz = xyz[xyz[:, 0] > 0]                              # 1. in front of the LiDAR

    xyz1 = np.hstack([xyz, np.ones((len(xyz), 1))])       # homogeneous (N, 4)
    cam = calib.R0_rect @ calib.Tr_velo_to_cam @ xyz1.T   # 2. (4, N) camera coords
    cam = cam[:, cam[2] > min_depth]                      # 3. in front of the camera

    pix = calib.P2 @ cam                                  # 4. (3, N)
    u, v = pix[0] / pix[2], pix[1] / pix[2]

    h, w = image_shape[:2]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)      # 5. inside the image
    return np.stack([u[inside], v[inside]], axis=1), cam[2, inside]


def depth_to_color(depth, near=3.0, far=40.0):
    """Map distance to BGR: near = red -> yellow -> green -> cyan = far.

    OpenCV hue runs 0..180, and red=0, yellow=30, green=60, cyan=90, so we
    simply scale the normalised distance to hue 0..90.
    """
    t = np.clip((np.asarray(depth) - near) / (far - near), 0, 1)
    hsv = np.zeros((len(t), 1, 3), np.uint8)
    hsv[:, 0, 0] = (t * 90).astype(np.uint8)
    hsv[:, 0, 1:] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)


def draw_lidar(image, uv, depth, radius=1):
    """Draw each projected point as a small dot. The Velodyne's 64 laser rings
    show up as roughly horizontal lines across the image."""
    out = image.copy()
    h, w = out.shape[:2]
    order = np.argsort(-depth)                 # far first, so near points are painted last (on top)
    u = uv[order, 0].astype(int)
    v = uv[order, 1].astype(int)
    colors = depth_to_color(depth[order])
    # Paint a (2*radius+1)^2 pixel square per point, all points at once with NumPy
    # (much faster than calling cv2.circle ~20k times in a Python loop).
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            out[np.clip(v + dv, 0, h - 1), np.clip(u + du, 0, w - 1)] = colors
    return out
