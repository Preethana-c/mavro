"""Object detection (YOLOv5s via torch.hub) and optional instance segmentation
(YOLOv8n-seg via the `ultralytics` package).

Both paths return the same dictionary:
    {"boxes": (N, 4) float32 [x1, y1, x2, y2] in pixels,
     "classes": list of N class names (COCO),
     "confidences": (N,) float32,
     "masks": (N, H, W) bool, or None when segmentation is off}

torch / ultralytics are imported inside the class so the rest of the
pipeline (and the smoke test) works without them installed.
"""
import os

import cv2
import numpy as np


def pick_device(device=None):
    """Use the requested device, otherwise CUDA if available, otherwise CPU."""
    if device:
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, segment=False, seg_model="yolov8n-seg.pt", conf=0.25, device=None):
        self.segment = segment
        self.conf = conf
        self.device = pick_device(device)
        if segment:
            from ultralytics import YOLO
            self.model, self.backend = YOLO(seg_model), "ultralytics"
        else:
            self.model, self.backend = self._load_yolov5s()

    def _load_yolov5s(self):
        import torch
        # PyTorch >= 2.6 defaults to torch.load(weights_only=True), which the YOLOv5
        # hub loader was not written for. The checkpoint is the official Ultralytics
        # release, so we allow the full (pickle) load for this process.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        try:
            model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True, trust_repo=True)
            model.to(self.device)
            model.conf = self.conf
            return model, "torch.hub"
        except Exception as e:  # network / version problems: same architecture via the pip package
            print(f"[detection] torch.hub YOLOv5 failed ({e!r}); falling back to ultralytics 'yolov5su.pt'")
            from ultralytics import YOLO
            return YOLO("yolov5su.pt"), "ultralytics"

    def __call__(self, image_bgr):
        h, w = image_bgr.shape[:2]
        masks = None
        if self.backend == "torch.hub":
            res = self.model(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))  # YOLOv5 hub wants RGB
            det = res.xyxy[0].cpu().numpy()                               # (N, 6): box, conf, class
            boxes, confs, cls_ids, names = det[:, :4], det[:, 4], det[:, 5], res.names
        else:
            dev = 0 if str(self.device).startswith("cuda") else "cpu"
            r = self.model.predict(image_bgr, conf=self.conf, device=dev, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy()
            names = r.names
            if self.segment:
                # r.masks.xy are polygons already in original-image pixels; rasterise them.
                masks = np.zeros((len(boxes), h, w), np.uint8)
                if r.masks is not None:
                    for i, poly in enumerate(r.masks.xy):
                        if len(poly):
                            cv2.fillPoly(masks[i], [poly.astype(np.int32)], 1)
                masks = masks.astype(bool)
        return {
            "boxes": boxes.astype(np.float32),
            "classes": [names[int(c)] for c in cls_ids],
            "confidences": confs.astype(np.float32),
            "masks": masks,
        }
