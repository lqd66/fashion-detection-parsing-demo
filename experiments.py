# -*- coding: utf-8 -*-
"""补充实验：置信度阈值敏感性、分割输入分辨率与耗时、检测/分割一致性。

运行：
    python experiments.py
输出：
    results/exp_threshold.csv
    results/exp_resolution.csv
    results/exp_consistency.csv
"""

from __future__ import annotations

import csv
import os
import time

import cv2
import numpy as np

from fashion_demo.pipeline import FashionAnalyzer, load_image_rgb
from fashion_demo import models as M

EX_DIR = "examples"
OUT_DIR = "results"
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
RESOLUTIONS = [320, 480, 640]


def list_images():
    return [os.path.join(EX_DIR, f) for f in sorted(os.listdir(EX_DIR))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]


def exp_threshold(analyzer):
    rows = []
    for p in list_images():
        img = load_image_rgb(p)
        res = analyzer.analyze(img, score_thresh=min(THRESHOLDS) - 0.1)
        dets = res.detections
        row = {"image": os.path.basename(p)}
        for t in THRESHOLDS:
            row[f"person@{t}"] = sum(1 for d in dets if d.label_id == 1 and d.score >= t)
            row[f"acc@{t}"] = sum(1 for d in dets
                                  if d.label_id in M.ACCESSORY_CLASS_IDS and d.score >= t)
        rows.append(row)
    return rows


def exp_resolution(analyzer):
    rows = []
    for r in RESOLUTIONS:
        analyzer.seg_short_side = r
        times, ratios, ncls = [], [], []
        for p in list_images():
            img = load_image_rgb(p)
            # 分割部分单独计时（检测耗时另计，避免混在一起）
            analyzer.segment(img)                      # 预热
            t0 = time.perf_counter()
            labels, _ = analyzer.segment(img)
            times.append(time.perf_counter() - t0)
            ratios.append(float((labels == M.PERSON_CLASS_ID).mean()))
            ncls.append(len([k for k in np.unique(labels) if k != 0]))
        rows.append({"seg_short_side": r,
                     "avg_time_s": round(float(np.mean(times)), 3),
                     "avg_person_ratio": round(float(np.mean(ratios)), 4),
                     "avg_foreground_classes": round(float(np.mean(ncls)), 2)})
    analyzer.seg_short_side = 480
    return rows


def exp_consistency(analyzer):
    """检测框与分割掩码的一致性：框内覆盖率、掩码纯度、实例数对比。"""
    rows = []
    for p in list_images():
        img = load_image_rgb(p)
        res = analyzer.analyze(img, score_thresh=0.5)
        persons = sorted(res.persons, key=lambda d: -((d.box[2] - d.box[0]) *
                                                      (d.box[3] - d.box[1])))
        if not persons:
            continue
        box = persons[0].box
        x1, y1, x2, y2 = [int(v) for v in box]
        box_area = max((x2 - x1) * (y2 - y1), 1)
        m_in = int(res.person_mask[y1:y2, x1:x2].sum())
        n_mask = max(int(res.person_mask.sum()), 1)

        n_cc, _ = cv2.connectedComponents(res.person_mask.astype(np.uint8))
        n_cc = n_cc - 1                                  # 去掉背景标签
        rows.append({
            "image": os.path.basename(p),
            "person_boxes": len(res.persons),
            "mask_instances": n_cc,
            "main_box_coverage": round(m_in / box_area, 3),   # 框内有多少是人体像素
            "mask_purity": round(m_in / n_mask, 3),           # 主体掩码有多少落在框内
            "person_pixel_ratio": round(res.person_ratio, 4),
        })
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n== {path} ==")
    for r in rows:
        print(r)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("加载模型...")
    analyzer = FashionAnalyzer(score_thresh=0.05)

    write_csv(os.path.join(OUT_DIR, "exp_threshold.csv"), exp_threshold(analyzer))
    write_csv(os.path.join(OUT_DIR, "exp_resolution.csv"), exp_resolution(analyzer))
    write_csv(os.path.join(OUT_DIR, "exp_consistency.csv"), exp_consistency(analyzer))


if __name__ == "__main__":
    main()
