"""Standard OpenCV checkerboard calibration of a camera's intrinsics.

What you need
-------------
10-20 photos of a printed checkerboard taken with the camera you want to
calibrate, from different angles and distances, covering the whole image.
`--cols/--rows` are the number of INNER corners (where four squares meet),
not the number of squares. KITTI already ships calibrated intrinsics
(P_rect_02), so this script is for your own camera; the Colab demo runs it on
OpenCV's sample images (left01.jpg ... left14.jpg, 9x6 inner corners).

Usage
-----
  python calibration/intrinsic_calibration.py --images "data/checkerboard/*.jpg" \
         --cols 9 --rows 6 --square_size 0.025 --out outputs/calibration

Outputs in --out:
  camera_intrinsics.yaml       K, distortion coefficients, reprojection errors
  undistort_before_after.png   one image before (left) and after (right) undistortion
  corners_example.png          the detected corners on that image
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import yaml


def find_corners(image_paths, pattern):
    """Detect checkerboard corners; return (object-grid indices used, image points, used paths, size)."""
    img_points, used, size = [], [], None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for path in image_paths:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]  # (width, height)
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            print(f"  no board found in {path}")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)  # refine to sub-pixel
        img_points.append(corners)
        used.append(path)
    return img_points, used, size


def calibrate(image_paths, cols=9, rows=6, square_size=1.0):
    pattern = (cols, rows)
    # 3D corner positions on the flat board (z = 0), in units of square_size.
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    img_points, used, size = find_corners(image_paths, pattern)
    if len(used) < 3:
        raise SystemExit(f"Only {len(used)} usable images; need at least 3 (ideally 10+).")
    obj_points = [objp] * len(used)

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None)

    # Mean reprojection error: average pixel distance between detected corners and
    # where the calibrated model re-projects the 3D board corners.
    errors = []
    for objp_i, imgp, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp_i, rvec, tvec, K, dist)
        errors.append(np.linalg.norm(proj.reshape(-1, 2) - imgp.reshape(-1, 2), axis=1).mean())

    return {"K": K, "dist": dist.ravel(), "rms": float(rms), "mean_error": float(np.mean(errors)),
            "used": used, "image_size": size, "img_points": img_points, "pattern": pattern}


def save_results(res, out_dir, square_size):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "image_width": int(res["image_size"][0]),
        "image_height": int(res["image_size"][1]),
        "camera_matrix_K": res["K"].round(6).tolist(),
        "distortion_coefficients_k1_k2_p1_p2_k3": res["dist"].round(6).tolist(),
        "mean_reprojection_error_px": round(res["mean_error"], 4),
        "opencv_rms_reprojection_error_px": round(res["rms"], 4),
        "num_images_used": len(res["used"]),
        "inner_corners_cols_rows": list(res["pattern"]),
        "square_size": square_size,
    }
    with open(out / "camera_intrinsics.yaml", "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    # Before/after undistortion on the first usable image.
    img = cv2.imread(res["used"][0])
    after = cv2.undistort(img, res["K"], res["dist"])
    for im, text in [(img, "before"), (after, "after (undistorted)")]:
        cv2.putText(im, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "undistort_before_after.png"), np.hstack([img, after]))

    corners_img = cv2.imread(res["used"][0])
    cv2.drawChessboardCorners(corners_img, res["pattern"], res["img_points"][0], True)
    cv2.imwrite(str(out / "corners_example.png"), corners_img)
    return data


def main():
    p = argparse.ArgumentParser(description="OpenCV checkerboard intrinsic calibration")
    p.add_argument("--images", required=True, help='glob, e.g. "data/checkerboard/*.jpg"')
    p.add_argument("--cols", type=int, default=9, help="inner corners per row")
    p.add_argument("--rows", type=int, default=6, help="inner corners per column")
    p.add_argument("--square_size", type=float, default=1.0, help="square edge length (any unit)")
    p.add_argument("--out", default="outputs/calibration")
    args = p.parse_args()

    paths = sorted(glob.glob(args.images))
    print(f"{len(paths)} images found")
    res = calibrate(paths, args.cols, args.rows, args.square_size)
    data = save_results(res, args.out, args.square_size)

    np.set_printoptions(precision=3, suppress=True)
    print(f"used {data['num_images_used']}/{len(paths)} images, size {res['image_size']}")
    print("K =\n", res["K"])
    print("distortion (k1 k2 p1 p2 k3) =", res["dist"])
    print(f"mean reprojection error = {res['mean_error']:.4f} px  (OpenCV RMS = {res['rms']:.4f} px)")
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()
