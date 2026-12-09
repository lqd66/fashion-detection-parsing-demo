# -*- coding: utf-8 -*-
"""可视化模块：检测框绘制、掩码着色与叠加、四联对比图。"""

from __future__ import annotations

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ---------------- 中文字体（Windows 自带微软雅黑） ----------------
def setup_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


# ---------------- 调色板 ----------------
# DeepLabV3(21 类) 的固定配色，背景（0 类）不显示
SEG_COLORS = {
    0:  (0, 0, 0),       1: (128, 0, 0),     2: (0, 128, 0),
    3: (128, 128, 0),    4: (0, 0, 128),     5: (128, 0, 128),
    6: (0, 128, 128),    7: (128, 128, 128), 8: (64, 0, 0),
    9: (192, 0, 0),      10: (64, 128, 0),   11: (192, 128, 0),
    12: (64, 0, 128),    13: (192, 0, 128),  14: (64, 128, 128),
    15: (0, 200, 80),    16: (192, 128, 128), 17: (0, 64, 0),
    18: (128, 64, 0),    19: (0, 192, 0),    20: (128, 192, 0),
}

# 类别 -> 框的颜色（BGR）
BOX_COLORS = {
    1:  (80, 220, 100),     # person     -> 绿
    27: (255, 170, 0),      # backpack   -> 蓝
    28: (0, 200, 255),      # umbrella   -> 黄
    31: (255, 0, 200),      # handbag    -> 紫
    32: (0, 120, 255),      # tie        -> 橙
    33: (200, 200, 0),      # suitcase   -> 青
    44: (150, 150, 150),    # bottle     -> 灰
}

# 聚类色块的着色（BGR），与聚类本身的主色无关，只为区分区域
CLUSTER_COLORS = [(60, 200, 255), (255, 170, 90), (120, 120, 240), (90, 230, 200)]


def colorize_seg(seg_labels: np.ndarray) -> np.ndarray:
    """把类别索引图变成 RGB 彩色图，背景（0 类）置为黑色。"""
    out = np.zeros(seg_labels.shape + (3,), dtype=np.uint8)
    for k, c in SEG_COLORS.items():
        out[seg_labels == k] = c
    return out


def draw_detections(img_bgr: np.ndarray, dets, thickness: int = None) -> np.ndarray:
    """绘制检测框与「类别 + 置信度」标签。"""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thickness = thickness or max(2, int(round(min(h, w) / 420)))
    fs = max(0.42, min(h, w) / 1500)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d.box]
        color = BOX_COLORS.get(d.label_id, (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = f"{d.label} {d.score:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness)
        y0 = max(y1 - th - base - 3, 0)
        cv2.rectangle(out, (x1, y0), (x1 + tw + 4, y0 + th + base + 3), color, -1)
        cv2.putText(out, text, (x1 + 2, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (0, 0, 0), thickness, cv2.LINE_AA)
    return out


def overlay_mask(img_bgr: np.ndarray, mask: np.ndarray, color=(0, 200, 80),
                 alpha: float = 0.45, contour: bool = True,
                 contour_only: bool = False) -> np.ndarray:
    """把二值掩码以半透明颜色叠加到图像上，并可描边。"""
    out = img_bgr.copy()
    m = mask.astype(bool)
    if not m.any():
        return out
    if not contour_only:
        layer = np.zeros_like(out)
        layer[m] = color
        out = cv2.addWeighted(out, 1.0, layer, alpha, 0)
    if contour:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, max(2, out.shape[1] // 420))
    return out


def overlay_semantics(img_bgr: np.ndarray, seg_labels: np.ndarray,
                      alpha: float = 0.45, dim_background: bool = False) -> np.ndarray:
    """把前景类别的分割结果彩色叠加到原图。"""
    out = img_bgr.copy().astype(np.float32)
    if dim_background:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
        out = out * 0.45 + gray * 0.55
    layer = colorize_seg(seg_labels)[:, :, ::-1].astype(np.float32)
    sel = seg_labels != 0
    out[sel] = out[sel] * (1 - alpha) + layer[sel] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def fuse(img_bgr: np.ndarray, res) -> np.ndarray:
    """最终输出：语义分割掩码（半透明） + 人体轮廓 + 检测框。"""
    out = overlay_semantics(img_bgr, res.seg_labels, alpha=0.38)
    out = overlay_mask(out, res.person_mask, color=(0, 230, 90), alpha=0.0,
                       contour=True)
    out = draw_detections(out, res.detections)
    return out


def _draw_clusters(img_bgr: np.ndarray, info: dict) -> np.ndarray:
    """把主色聚类结果画成彩色色块（占比见右下图例）。"""
    out = img_bgr.copy()
    for i, c in enumerate(info.get("clusters", [])):
        m = c["mask"]
        if m is None or not m.any():
            continue
        out = overlay_mask(out, m, color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
                           alpha=0.40, contour=False)
    return out


def _scale_view(img_rgb, res, info, s: float):
    """把图像、掩码、检测框、聚类掩码按同一比例 s 缩小，保证叠加关系不变。"""
    if s >= 1.0:
        return img_rgb, res, info

    import copy
    from .pipeline import Detection

    nh, nw = max(1, int(round(img_rgb.shape[0] * s))), max(1, int(round(img_rgb.shape[1] * s)))
    img2 = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    res2 = copy.copy(res)
    res2.detections = [Detection(box=d.box * s, label_id=d.label_id,
                                 label=d.label, score=d.score) for d in res.detections]
    res2.seg_labels = cv2.resize(res.seg_labels, (nw, nh), interpolation=cv2.INTER_NEAREST)
    res2.person_mask = cv2.resize(res.person_mask.astype(np.uint8), (nw, nh),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
    if res.person_prob is not None:
        res2.person_prob = cv2.resize(res.person_prob, (nw, nh),
                                      interpolation=cv2.INTER_LINEAR)

    info2 = dict(info)
    info2["clusters"] = []
    for c in info.get("clusters", []):
        c2 = dict(c)
        c2["mask"] = cv2.resize(c["mask"].astype(np.uint8), (nw, nh),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
        info2["clusters"].append(c2)
    return img2, res2, info2


def save_panel(img_rgb: np.ndarray, res, info: dict, out_path: str,
               title: str = "", max_side: int = 1400):
    """四联图：(a) 检测 (b) 语义分割 (c) 融合 (d) 主色聚类。

    大图会先等比缩小到 ``max_side`` 以内再绘制，避免输出文件过大
    （写进 Word / PPT 时也更合适）。
    """
    setup_font()

    h, w = img_rgb.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    img_rgb, res, info = _scale_view(img_rgb, res, info, s)
    img_bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])

    p_det = draw_detections(img_bgr.copy(), res.detections)[:, :, ::-1]
    p_seg = overlay_semantics(img_bgr.copy(), res.seg_labels, alpha=0.55,
                              dim_background=True)[:, :, ::-1]
    p_fuse = fuse(img_bgr.copy(), res)[:, :, ::-1]
    p_clu = _draw_clusters(img_bgr.copy(), info)[:, :, ::-1]

    h, w = img_rgb.shape[:2]
    fig_w = 12.0
    fig_h = max(8.0, fig_w * h / w)
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h))
    panels = [
        (p_det, "(a) 目标检测：人体与时尚配饰"),
        (p_seg, "(b) 语义分割：像素级人体区域"),
        (p_fuse, "(c) 叠加可视化：检测框 + 分割掩码"),
        (p_clu, "(d) 人体区域主色聚类（K-means）"),
    ]
    for ax, (im, t) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=13)
        ax.axis("off")

    present = [k for k in np.unique(res.seg_labels) if k != 0]
    handles = [Patch(color=np.array(SEG_COLORS[k]) / 255.0,
                     label=res.seg_classes[k] if k < len(res.seg_classes) else str(k))
               for k in present if k in SEG_COLORS]
    if handles:
        axes[0, 1].legend(handles=handles, loc="lower right", fontsize=9,
                          framealpha=0.85)

    handles2 = [Patch(color=np.array(CLUSTER_COLORS[i % len(CLUSTER_COLORS)]) / 255.0,
                      label=f"C{i+1} {c['color_name']} {c['ratio']*100:.0f}%")
                for i, c in enumerate(info.get("clusters", []))]
    if handles2:
        axes[1, 1].legend(handles=handles2, loc="lower right", fontsize=9,
                          framealpha=0.85)
    if title:
        fig.suptitle(title, fontsize=14, y=0.998)
    fig.tight_layout()
    dpi = min(150, 1500.0 / max(fig_w, fig_h))
    fig.savefig(out_path, dpi=max(dpi, 80), bbox_inches="tight",
                pil_kwargs={"quality": 93} if out_path.lower().endswith((".jpg", ".jpeg")) else None)
    plt.close(fig)
