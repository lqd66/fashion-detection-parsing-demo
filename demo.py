# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统 —— 命令行入口。

用法
----
单张图片：
    python demo.py --image examples/01_women_coat.jpg --out results
整个目录：
    python demo.py --dir examples --out results
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import cv2
import numpy as np

from fashion_demo.pipeline import FashionAnalyzer, load_image_rgb
from fashion_demo import visualize as V
from fashion_demo import outfit as O


def analyze_one(analyzer: FashionAnalyzer, path: str, out_dir: str,
                score_thresh: float = 0.5, save_panel: bool = True) -> dict:
    img_rgb = load_image_rgb(path)
    img_bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])

    t0 = time.perf_counter()
    res = analyzer.analyze(img_rgb, score_thresh=score_thresh)
    total = time.perf_counter() - t0
    info = O.parse_outfit(res.person_mask, img_bgr)

    stem = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(out_dir, exist_ok=True)

    def _save(name, im):
        cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            os.path.join(out_dir, name))

    _save(f"{stem}_detection.jpg", V.draw_detections(img_bgr.copy(), res.detections))
    _save(f"{stem}_segmentation.jpg", V.overlay_semantics(img_bgr.copy(), res.seg_labels))
    _save(f"{stem}_fused.jpg", V.fuse(img_bgr.copy(), res))
    if save_panel:
        V.save_panel(img_rgb, res, info, os.path.join(out_dir, f"{stem}_panel.jpg"))
    cl = info.get("clusters", [])
    row = {
        "image": os.path.basename(path),
        "width": img_rgb.shape[1],
        "height": img_rgb.shape[0],
        "persons": len(res.persons),
        "accessories": len(res.accessories),
        "max_score": round(max([d.score for d in res.detections], default=0.0), 3),
        "person_pixel_ratio": round(res.person_ratio, 4),
        "seg_foreground_classes": len([k for k in np.unique(res.seg_labels) if k != 0]),
        "t_detect_s": round(res.t_detect, 2),
        "t_segment_s": round(res.t_segment, 2),
        "t_total_s": round(total, 2),
        "main_color_1": f"{cl[0]['color_name']}({cl[0]['ratio']*100:.0f}%)" if cl else "-",
        "main_color_2": f"{cl[1]['color_name']}({cl[1]['ratio']*100:.0f}%)" if len(cl) > 1 else "-",
    }
    return row


def main():
    ap = argparse.ArgumentParser(description="基于预训练模型的时尚图像服装检测与解析演示")
    ap.add_argument("--image", help="单张图片路径")
    ap.add_argument("--dir", help="图片目录")
    ap.add_argument("--out", default="results", help="输出目录")
    ap.add_argument("--thresh", type=float, default=0.5, help="检测置信度阈值")
    ap.add_argument("--no-panel", action="store_true", help="不生成四联对比图")
    args = ap.parse_args()

    if not args.image and not args.dir:
        ap.error("请指定 --image 或 --dir")

    paths = []
    if args.image:
        paths.append(args.image)
    if args.dir:
        for f in sorted(os.listdir(args.dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                paths.append(os.path.join(args.dir, f))

    print("加载预训练模型（首次运行会自动下载权重）...")
    analyzer = FashionAnalyzer(score_thresh=args.thresh)

    rows = []
    for p in paths:
        print(f"\n>>> 处理 {os.path.basename(p)}")
        row = analyze_one(analyzer, p, args.out, args.thresh, not args.no_panel)
        rows.append(row)
        for k, v in row.items():
            print(f"    {k}: {v}")

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n统计结果已写入 {csv_path}")
    print(f"可视化结果已写入 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
