# -*- coding: utf-8 -*-
"""模型加载模块：封装 Faster R-CNN 与 DeepLabV3 的构建与权重加载。

说明
----
PPT 示例中的写法是 ``fasterrcnn_resnet50_fpn(pretrained=True)``。
在 torchvision >= 0.15 中 ``pretrained`` 参数已被移除，统一改为
``weights=...Weights.DEFAULT`` 的形式。为了让代码既能在新版本运行、
又能兼容旧版本，这里做了统一的封装。
"""

from __future__ import annotations

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.segmentation import deeplabv3_resnet50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------
# 与 PPT 保持一致的「服装相关」COCO 类别索引
# person, backpack, umbrella, handbag, tie, suitcase, bottle
# 其中 bottle 在时尚场景中基本无意义，这里按 PPT 原样保留但在可视化中可关掉。
# --------------------------------------------------------------------------
FASHION_CLASS_IDS = [1, 27, 28, 31, 32, 33, 44]
ACCESSORY_CLASS_IDS = [27, 28, 31, 32, 33, 44]      # 包、伞、领带、行李箱等配饰

# DeepLabV3(COCO) 输出 21 类，其中 15 为 person
PERSON_CLASS_ID = 15


def _try_weights(fn, weights_enum):
    """优先使用新版权重接口，失败时回退到旧版 pretrained=True。"""
    try:
        return fn(weights=weights_enum.DEFAULT)
    except TypeError:                      # 老版本 torchvision
        return fn(pretrained=True)


def load_detector(score_thresh: float = 0.5):
    """加载在 COCO 上预训练的 Faster R-CNN（ResNet-50 + FPN 主干）。

    返回
    ----
    model : nn.Module       已 eval() 的模型
    classes : list[str]     91 类别的名称表（含 __background__）
    """
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    model = _try_weights(fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
    model.eval().to(DEVICE)

    try:
        classes = list(FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"])
    except Exception:
        classes = _fallback_coco_classes()

    model.roi_heads.score_thresh = score_thresh      # 推理阶段的置信度阈值
    return model, classes


def load_segmenter():
    """加载在 COCO 上预训练的 DeepLabV3（ResNet-50 主干）。"""
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
    model = _try_weights(deeplabv3_resnet50, DeepLabV3_ResNet50_Weights)
    model.eval().to(DEVICE)

    try:
        classes = list(DeepLabV3_ResNet50_Weights.DEFAULT.meta["categories"])
    except Exception:
        classes = ["__background__"] + _voc_classes()
    return model, classes


def _voc_classes():
    return ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
            "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
            "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


def _fallback_coco_classes():
    """离线兜底：COCO 91 类名称表（与 PPT 中的 COCO_CLASSES 一致）。"""
    return ['__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
            'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
            'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack',
            'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
            'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass',
            'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
            'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A',
            'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
            'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush']


def model_summary():
    """打印两个模型的参数量，便于写进论文的「系统实现」一节。"""
    det, _ = load_detector()
    seg, _ = load_segmenter()
    n_det = sum(p.numel() for p in det.parameters())
    n_seg = sum(p.numel() for p in seg.parameters())
    print(f"Faster R-CNN: {n_det/1e6:.1f} M 参数")
    print(f"DeepLabV3  : {n_seg/1e6:.1f} M 参数")
    return n_det, n_seg


if __name__ == "__main__":
    print("torch", torch.__version__, "| torchvision", torchvision.__version__)
    print("device:", DEVICE)
    model_summary()
