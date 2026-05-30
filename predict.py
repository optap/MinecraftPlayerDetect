"""
YOLO 图片检测脚本
使用训练好的模型检测图片中的目标
"""

from ultralytics import YOLO

MODEL_PATH = 'weights/best.pt'
SOURCE = 'data/images/val'
CONF = 0.25
IOU = 0.7
IMGSZ = 640

def main():
    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=SOURCE,
        save=True,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
    )

    print("检测完成！结果保存在 runs/detect/predict/")

if __name__ == '__main__':
    main()
