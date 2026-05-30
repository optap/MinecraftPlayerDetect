"""
YOLO 视频检测脚本
使用训练好的YOLO模型检测视频中的目标，带进度条
"""

import cv2
import os
import subprocess
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

MODEL_PATH = 'weights/best.pt'
INPUT_VIDEO = 'samples/demo.mp4'
OUTPUT_DIR = 'runs/detect/predict_video'
CONF = 0.25
IMGSZ = 640

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_VIDEO):
        print(f"错误: 视频文件不存在: {INPUT_VIDEO}")
        print(f"请将视频放到 samples/demo.mp4 或修改 INPUT_VIDEO 路径")
        return

    output_avi = os.path.join(OUTPUT_DIR, 'output.avi')
    output_mp4 = os.path.join(OUTPUT_DIR, 'output.mp4')

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(INPUT_VIDEO)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'H264')
    out = cv2.VideoWriter(output_avi, fourcc, fps, (width, height))

    if not out.isOpened():
        print("警告: H264编码不可用，尝试XVID编码")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_avi, fourcc, fps, (width, height))

    print(f"视频信息: {width}x{height} @ {fps}fps, 共{total_frames}帧")

    pbar = tqdm(total=total_frames, desc="检测进度")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=CONF, imgsz=IMGSZ, verbose=False)
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                label = f"Player {conf:.2f}"
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 255, 255), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        out.write(frame)
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    print(f"完成！输出: {output_mp4}")

if __name__ == "__main__":
    main()
