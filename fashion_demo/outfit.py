# -*- coding: utf-8 -*-
"""人体区域主色聚类。

预训练的 DeepLabV3 是在 21 类通用物体（VOC/COCO 子集）上训练的，只输出
person 这一与服装相关的类别，并没有「T 恤 / 牛仔裤 / 高跟鞋」这类细粒度
服装类别。因此本模块在**人体像素掩码内部**用 K-means 对颜色做无监督聚类，
把人体区域拆成若干色块并给出每个色块的主色与占比，作为「像素级解析」结果
的进一步解读（可用于服装主色提取、同款检索的粗筛）。

注意：这是颜色聚类，不是语义分割——色块不含「上装/下装」语义，且会包含
头发、皮肤等像素。论文的「不足」一节对此有说明。
"""

from __future__ import annotations

import cv2
import numpy as np

# 参考色表（BGR），用于最近邻命名
_REF_COLORS = {
    "黑色": (20, 20, 20), "深灰": (80, 80, 80), "灰色": (130, 130, 130),
    "白色": (240, 240, 240), "米白": (215, 225, 235), "浅灰": (190, 190, 190),
    "红色": (40, 40, 200), "酒红": (40, 30, 120), "粉色": (180, 160, 240),
    "橙色": (30, 130, 240), "黄色": (60, 210, 235), "卡其": (140, 180, 200),
    "军绿": (60, 90, 90), "绿色": (60, 160, 80), "青绿": (170, 170, 60),
    "蓝色": (200, 120, 40), "藏青": (110, 70, 30), "天蓝": (230, 190, 130),
    "紫色": (170, 70, 120), "棕色": (50, 80, 130), "驼色": (120, 160, 200),
}


def name_color(bgr) -> str:
    """把 BGR 颜色映射到最近的中文色名。"""
    if bgr is None:
        return "未知"
    b, g, r = [float(v) for v in bgr]
    if max(b, g, r) < 55:
        return "黑色"
    if min(b, g, r) > 205 and max(b, g, r) - min(b, g, r) < 25:
        return "白色"
    if max(b, g, r) - min(b, g, r) < 22 and 55 <= max(b, g, r) <= 205:
        return "灰色"
    best, bestd = "灰色", 1e18
    for name, ref in _REF_COLORS.items():
        d = sum((float(a) - float(c)) ** 2 for a, c in zip((b, g, r), ref))
        if d < bestd:
            best, bestd = name, d
    return best


def largest_person_component(person_mask: np.ndarray) -> np.ndarray:
    """取面积最大的人体连通域，避免远处路人把聚类拖散。"""
    m = person_mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return lab == (1 + int(np.argmax(areas)))


def parse_outfit(person_mask: np.ndarray, img_bgr: np.ndarray, k: int = 4) -> dict:
    """对人体掩码内的像素做 K-means 颜色聚类。

    返回
    ----
    dict: {"clusters": [{"mask","color_name","color_bgr","ratio"}...],
           "person_pixels": int, "person_bbox": (x0,y0,x1,y1)}
    """
    mask = largest_person_component(person_mask)
    if not mask.any():
        return {"clusters": [], "person_pixels": 0, "person_bbox": (0, 0, 0, 0)}

    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    data = img_bgr[mask].astype(np.float32)
    n = len(data)
    k = int(min(k, max(1, n // 200)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    order = np.argsort(-np.bincount(labels, minlength=k))
    out = []
    idx_map = np.full(mask.shape, -1, dtype=np.int16)
    idx_map[mask] = labels
    for cid in order:
        cm = idx_map == cid
        out.append({
            "mask": cm,
            "color_bgr": tuple(float(v) for v in centers[cid]),
            "color_name": name_color(centers[cid]),
            "ratio": float(cm.sum() / max(n, 1)),
        })

    out = _merge_similar(out)
    out = _dedup_names(out)
    return {"clusters": out, "person_pixels": int(n), "person_bbox": bbox}


def _merge_similar(clusters: list, thr: float = 42.0) -> list:
    """把颜色非常接近的簇合并，避免「黑色 66% + 黑色 25%」这类重复色名。"""
    merged = []
    for c in clusters:
        hit = None
        for m in merged:
            d = sum((a - b) ** 2 for a, b in zip(c["color_bgr"], m["color_bgr"])) ** 0.5
            if d < thr:
                hit = m
                break
        if hit is None:
            merged.append(dict(c))
        else:
            w1, w2 = hit["ratio"], c["ratio"]
            tot = w1 + w2
            hit["color_bgr"] = tuple((a * w1 + b * w2) / tot
                                     for a, b in zip(hit["color_bgr"], c["color_bgr"]))
            hit["mask"] = hit["mask"] | c["mask"]
            hit["ratio"] = tot
    for m in merged:
        m["color_name"] = name_color(m["color_bgr"])
    return sorted(merged, key=lambda x: -x["ratio"])


def _dedup_names(clusters: list) -> list:
    """仍然重名时，用亮度区分（如「黑色」「深灰」），保证图例可读。"""
    used = {}
    for c in clusters:
        nm = c["color_name"]
        if nm in used:
            used[nm] += 1
            c["color_name"] = f"{nm}{'（暗）' if used[nm] % 2 else '（亮）'}"
        else:
            used[nm] = 1
    return clusters
