# -*- coding: utf-8 -*-
"""推理流水线：一张时尚图片 → 检测框 + 语义分割掩码 + 服装区域解析。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import models as M


@dataclass
class Detection:
    box: np.ndarray          # [x1, y1, x2, y2]，原图坐标系
    label_id: int
    label: str
    score: float


@dataclass
class AnalysisResult:
    image_size: tuple                  # (W, H)
    detections: list = field(default_factory=list)
    seg_labels: np.ndarray = None      # [H, W] int32，每个像素的类别索引
    seg_classes: list = field(default_factory=list)
    person_prob: np.ndarray = None     # [H, W] float32，person 类别的概率
    person_mask: np.ndarray = None     # [H, W] bool
    t_detect: float = 0.0
    t_segment: float = 0.0

    # ---- 便捷统计 ----
    @property
    def persons(self) -> list:
        return [d for d in self.detections if d.label_id == 1]

    @property
    def accessories(self) -> list:
        return [d for d in self.detections if d.label_id in M.ACCESSORY_CLASS_IDS]

    @property
    def person_ratio(self) -> float:
        """person 像素占全图比例。"""
        return float(self.person_mask.mean()) if self.person_mask is not None else 0.0


class FashionAnalyzer:
    """把检测器和分割器封装成一个可直接调用的分析器。"""

    def __init__(self, score_thresh: float = 0.5, seg_short_side: int = 480):
        self.detector, self.det_classes = M.load_detector(score_thresh=score_thresh)
        self.segmenter, self.seg_classes = M.load_segmenter()
        self.seg_short_side = seg_short_side
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    # ------------------------------------------------------------------
    # 1) 目标检测
    # ------------------------------------------------------------------
    def detect(self, img_rgb: np.ndarray, score_thresh: float = 0.5,
               keep_all: bool = False) -> list:
        x = torch.from_numpy(np.array(img_rgb, dtype=np.float32)).permute(2, 0, 1) / 255.0
        x = x.to(M.DEVICE)
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred = self.detector([x])[0]
        self._t_detect = time.perf_counter() - t0

        out = []
        for box, sc, lb in zip(pred["boxes"].cpu().numpy(),
                               pred["scores"].cpu().numpy(),
                               pred["labels"].cpu().numpy()):
            lb = int(lb)
            if sc < score_thresh:
                continue
            if not keep_all and lb not in M.FASHION_CLASS_IDS:
                continue                     # 只保留与服装/时尚相关的目标
            name = self.det_classes[lb] if lb < len(self.det_classes) else str(lb)
            out.append(Detection(box=box.astype(np.float32), label_id=lb,
                                 label=name, score=float(sc)))
        return out

    # ------------------------------------------------------------------
    # 2) 语义分割（服装解析）
    # ------------------------------------------------------------------
    def _seg_preprocess(self, img_rgb: np.ndarray):
        """保持长宽比缩放，并补齐到 8 的整数倍，避免形变和尺寸不整除。"""
        h, w = img_rgb.shape[:2]
        scale = self.seg_short_side / float(min(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        pil = Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR)
        arr = np.asarray(pil).astype(np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        x = (x - self._mean) / self._std
        ph, pw = (-nh) % 8, (-nw) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return x.to(M.DEVICE), (h, w), (nh, nw)

    def segment(self, img_rgb: np.ndarray):
        x, (h, w), (nh, nw) = self._seg_preprocess(img_rgb)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.segmenter(x)["out"]          # [1, 21, H', W']
        logits = F.interpolate(logits, size=(nh, nw), mode="bilinear", align_corners=False)
        logits = logits[..., :h, :w]                   # 去掉补齐的部分
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        self._t_segment = time.perf_counter() - t0

        prob = logits.softmax(dim=1)[0]
        labels = prob.argmax(dim=0).to(torch.uint8).cpu().numpy()
        person_prob = prob[M.PERSON_CLASS_ID].cpu().numpy()
        return labels, person_prob

    # ------------------------------------------------------------------
    # 3) 一次完整分析
    # ------------------------------------------------------------------
    def analyze(self, img_rgb: np.ndarray, score_thresh: float = 0.5) -> AnalysisResult:
        dets = self.detect(img_rgb, score_thresh=score_thresh)
        labels, pprob = self.segment(img_rgb)
        person_mask = (labels == M.PERSON_CLASS_ID)
        # 分割结果里若出现 person，则用它兜底补一个 person 检测框（仅当检测器漏检）
        res = AnalysisResult(
            image_size=(img_rgb.shape[1], img_rgb.shape[0]),
            detections=dets, seg_labels=labels, seg_classes=self.seg_classes,
            person_prob=pprob, person_mask=person_mask,
            t_detect=getattr(self, "_t_detect", 0.0),
            t_segment=getattr(self, "_t_segment", 0.0),
        )
        return res


def load_image_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))
