# Minecraft Player Detect

基于 YOLOv8 的 Minecraft 玩家检测模型。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 图片检测

```bash
python predict.py
```

结果保存在 `runs/detect/predict/`

### 3. 视频检测

将你的视频文件放到 `samples/` 目录下，修改 `predict_video.py` 中的 `INPUT_VIDEO` 路径：

```bash
python predict_video.py
```

### 4. 训练模型

准备你的数据集（格式见下方），运行：

```bash
python train.py
```

## 数据集格式

```
data/
├── images/
│   ├── train/      # 训练图片
│   └── val/        # 验证图片
└── labels/
    ├── train/      # YOLO格式标签
    └── val/        # YOLO格式标签
```

标签格式为 YOLO 标准格式：`<class_id> <x_center> <y_center> <width> <height>`

每行一个目标，坐标归一化到 [0, 1]。

## 模型权重

预训练权重位于 `weights/best.pt`，可直接用于推理。

## 项目结构

```
MinecraftPlayerDetect/
├── train.py              # 训练脚本
├── predict.py            # 图片检测脚本
├── predict_video.py      # 视频检测脚本
├── data.yaml             # 数据集配置
├── requirements.txt      # Python 依赖
├── weights/
│   └── best.pt           # 训练好的模型权重
├── data/
│   ├── images/val/       # 验证集示例
│   └── labels/val/       # 验证集标签
└── samples/              # 示例图片和标注
```

## License

MIT
