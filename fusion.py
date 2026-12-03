"""Camera + LiDAR fusion: give every detected object a distance.

For each box we collect the projected LiDAR points that fall inside it
(or inside the instance mask when segmentation is on) and take the MEDIAN
depth. The median is used because a box also contains some background
points (ground, wall behind the object); the median is less sensitive to
those than the mean, as long as most points are on the object.
"""
import cv2
import numpy as np


def box_distances(boxes, uv, depth, masks=None, min_points=3):
    """Return one distance (metres, camera z) per box; NaN if fewer than min_points hit it."""
    u, v = uv[:, 0], uv[:, 1]
    ui, vi = u.astype(int), v.astype(int)      # integer pixels for mask lookup
    distances = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        if masks is not None:
            inside &= masks[i][vi, ui]          # only points on the object's pixels
        d = np.median(depth[inside]) if inside.sum() >= min_points else np.nan
        distances.append(float(d))
    return np.array(distances)


def make_label(cls_name, conf, distance):
    """e.g. 'person 0.84 | 7.3 m' (or '| n/a' when no LiDAR points hit the box)."""
    dist = "n/a" if np.isnan(distance) else f"{distance:.1f} m"
    return f"{cls_name} {conf:.2f} | {dist}"


def class_color(name):
    """A fixed colour per class name so the same class is always drawn the same."""
    rng = np.random.default_rng(sum(map(ord, name)))
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw_detections(image, dets, distances, mask_alpha=0.4):
    """Draw masks (if any), boxes and 'class conf | distance' labels."""
    out = image.copy()
    masks = dets.get("masks")
    for i, (box, name, conf) in enumerate(zip(dets["boxes"], dets["classes"], dets["confidences"])):
        color = class_color(name)
        if masks is not None:
            m = masks[i]
            out[m] = (out[m] * (1 - mask_alpha) + np.array(color) * mask_alpha).astype(np.uint8)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = make_label(name, conf, distances[i])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + 4)                    # keep the label inside the image
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out
