#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 训练脚本
用于训练 Minecraft 玩家检测模型
"""

from pathlib import Path
from ultralytics import YOLO

# ==================== 配置区域 ====================
DATA_YAML = 'data.yaml'
MODEL_NAME = 'yolov8n.pt'
EPOCHS = 200
IMGSZ = 1050
BATCH_SIZE = 16
WORKERS = 0
DEVICE = 0
PROJECT = 'runs'
NAME = 'train_player'
SEED = 42
# ================================================

def main():
    model = YOLO(MODEL_NAME)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,

        save=True,
        save_period=10,
        project=PROJECT,
        name=NAME,
        exist_ok=True,

        pretrained=True,

        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        momentum=0.937,
        weight_decay=0.0005,

        label_smoothing=0.0,
        dropout=0.0,

        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.5,
        shear=0.0,
        perspective=0.0,

        close_mosaic=10,
        rect=False,

        val=True,
        patience=30,
        verbose=True,
        plots=True,
    )

    print(f"训练完成！最佳模型保存路径: {PROJECT}/{NAME}/weights/best.pt")

if __name__ == '__main__':
    main()
