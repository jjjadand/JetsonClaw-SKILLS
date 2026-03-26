"""
YOLOv2-6n TensorRT FP16 推理 — 持续运行无头模式
检测到人员自动截图到 <skill_dir>/captures/，带 bbox 和时间戳
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

# scripts/ 目录加入 path，确保能 import engine.py
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR   = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, SCRIPTS_DIR)
from engine import TRTEngine

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

PERSON_CLASS_ID  = 0
CAPTURE_INTERVAL = 2.0
CAPTURE_DIR      = os.path.join(SKILL_DIR, "captures")
os.makedirs(CAPTURE_DIR, exist_ok=True)


def letterbox(img, new_hw, color=(114, 114, 114)):
    h, w = img.shape[:2]
    nh, nw = new_hw
    ratio = min(nw / w, nh / h)
    nw_u, nh_u = int(round(w * ratio)), int(round(h * ratio))
    dw, dh = (nw - nw_u) / 2, (nh - nh_u) / 2
    img = cv2.resize(img, (nw_u, nh_u), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img,
                             int(round(dh - 0.1)), int(round(dh + 0.1)),
                             int(round(dw - 0.1)), int(round(dw + 0.1)),
                             cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)


def preprocess(frame, input_h, input_w):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img, ratio, (dw, dh) = letterbox(rgb, (input_h, input_w))
    img = np.ascontiguousarray(np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)))
    return img, ratio, dw, dh


def postprocess(outputs, conf_thres, ratio, dw, dh, orig_h, orig_w):
    out = list(outputs.values())[0][0]
    out = out[out[:, 4] > conf_thres]
    if len(out) == 0:
        return []
    x1 = np.clip((out[:, 0] - dw) / ratio, 0, orig_w).astype(int)
    y1 = np.clip((out[:, 1] - dh) / ratio, 0, orig_h).astype(int)
    x2 = np.clip((out[:, 2] - dw) / ratio, 0, orig_w).astype(int)
    y2 = np.clip((out[:, 3] - dh) / ratio, 0, orig_h).astype(int)
    return [[x1[i], y1[i], x2[i], y2[i], float(out[i, 4]), int(out[i, 5])]
            for i in range(len(out))]


def draw_detections(frame, detections):
    vis = frame.copy()
    for x1, y1, x2, y2, conf, cls_id in detections:
        color = (0, 255, 0) if cls_id == PERSON_CLASS_ID else (255, 140, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else str(cls_id)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)
        cv2.putText(vis, label, (x1 + 1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return vis


def find_uvc_devices(max_index=8):
    devices = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            devices.append(i)
        cap.release()
    return devices


def run(engine_path, device_indices, conf_thres):
    print(f"[INFO] 加载引擎: {engine_path}")
    engine = TRTEngine(engine_path)
    print(f"[INFO] 输入尺寸: {engine.input_h} x {engine.input_w}")

    indices = device_indices or find_uvc_devices()
    if not indices:
        print("[ERROR] 未找到任何UVC摄像头")
        return

    caps = {}
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if cap.isOpened():
            caps[idx] = cap
            print(f"[INFO] 打开摄像头 /dev/video{idx}")
        else:
            print(f"[WARN] 无法打开 /dev/video{idx}")

    if not caps:
        print("[ERROR] 无可用摄像头，退出")
        return

    last_capture = {idx: 0.0 for idx in caps}
    print("[INFO] 运行中（无头模式，Ctrl+C 退出）")
    try:
        while True:
            now = time.time()
            for idx, cap in caps.items():
                ret, frame = cap.read()
                if not ret:
                    continue
                orig_h, orig_w = frame.shape[:2]
                img_chw, ratio, dw, dh = preprocess(frame, engine.input_h, engine.input_w)
                detections = postprocess(engine.infer(img_chw), conf_thres,
                                         ratio, dw, dh, orig_h, orig_w)
                persons = [d for d in detections if d[5] == PERSON_CLASS_ID]
                if persons and (now - last_capture[idx]) > CAPTURE_INTERVAL:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    path = os.path.join(CAPTURE_DIR, f"cam{idx}_{ts}.jpg")
                    capture_img = draw_detections(frame, persons)
                    ts_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    (tw, th), _ = cv2.getTextSize(ts_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(capture_img, (0, 0), (tw + 10, th + 10), (0, 0, 0), -1)
                    cv2.putText(capture_img, ts_text, (5, th + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.imwrite(path, capture_img)
                    print(f"[CAPTURE] cam{idx} -> {path}  ({len(persons)} person)")
                    last_capture[idx] = now
    finally:
        for cap in caps.values():
            cap.release()
        print("[INFO] 已退出")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine",
                        default=os.path.join(SKILL_DIR, "yolo26_fp16.engine"))
    parser.add_argument("--device", default="")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()
    indices = [int(x) for x in args.device.split(",") if x.strip()]
    run(args.engine, indices, args.conf)
