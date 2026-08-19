"""Wrapper cho depth qua YOLO26-depth (Ultralytics) — thay cho Depth Anything V2.
   Cùng package với pose, tự tải model khi chạy lần đầu, nhanh hơn nhiều trên GPU yếu.
   Output depth là MÉT THẬT (metric), khác Depth Anything (chỉ tương đối).
"""
import cv2
import numpy as np
from ultralytics import YOLO


class DepthModel:
    def __init__(self, weights_path: str = "yolo26n-depth.pt", imgsz: int = 768,
                 device: str = "cuda", half: bool = True, colormap: str = "INFERNO",
                 max_depth_m: float = 10.0):
        self.model = YOLO(weights_path)
        self.model.to(device)
        self.imgsz = imgsz
        self.device = device
        self.half = half
        self.colormap = getattr(cv2, f"COLORMAP_{colormap}") if colormap else None
        self.max_depth_m = max_depth_m  # chỉnh theo cảnh: indoor ~10m, outdoor thì tăng lên

    def infer(self, frame_bgr: np.ndarray):
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, device=self.device,
                                     half=self.half, verbose=False)[0]
        depth_m = result.depth.data.cpu().numpy()  # (H, W) float32, mét thật
        h, w = frame_bgr.shape[:2]
        if depth_m.shape[:2] != (h, w):
            depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_LINEAR)

        depth_map = np.clip(depth_m / self.max_depth_m, 0, 1)
        depth_map = (depth_map * 255).astype(np.uint8)
        depth_bgr = cv2.applyColorMap(depth_map, self.colormap) if self.colormap is not None else None
        return depth_map, depth_bgr