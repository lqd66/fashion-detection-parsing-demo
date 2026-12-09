# -*- coding: utf-8 -*-
"""生成论文与答辩 PPT 使用的示意图 / 统计图。

输出：
    results/fig_pipeline.png     系统总体流程示意图
    results/fig_threshold.png    置信度阈值敏感性
    results/fig_resolution.png   分割分辨率与耗时/精度权衡
"""

from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from fashion_demo.visualize import setup_font

OUT = "results"
C_DET = "#2E86C1"
C_SEG = "#28B463"
C_IO = "#7D3C98"
C_BG = "#F4F6F7"


def box(ax, x, y, w, h, text, color, fs=11, textcolor="white"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.2, edgecolor=color, facecolor=color, alpha=0.92)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=textcolor, linespacing=1.5)


def arrow(ax, p1, p2, color="#34495E", style="-|>", lw=1.6):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16,
                                 linewidth=lw, color=color,
                                 connectionstyle="arc3,rad=0"))


def fig_pipeline():
    setup_font()
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=C_BG, zorder=0))

    box(ax, 0.015, 0.42, 0.135, 0.16, "输入\n时尚图片", C_IO, fs=11)
    box(ax, 0.175, 0.42, 0.135, 0.16, "图像预处理\nRGB / 归一化", "#5D6D7E", fs=10)

    box(ax, 0.345, 0.655, 0.275, 0.205,
        "Faster R-CNN（检测）\nResNet-50 + FPN 主干\nRPN 候选框 → ROI Align\n分类 + 框回归 + NMS", C_DET, fs=9.2)
    box(ax, 0.345, 0.135, 0.275, 0.205,
        "DeepLabV3（分割）\nResNet-50 + ASPP\n空洞卷积多尺度特征\n逐像素 argmax", C_SEG, fs=9.2)

    box(ax, 0.675, 0.725, 0.145, 0.115, "检测框\nperson / 包 / 领带", C_DET, fs=8.8)
    box(ax, 0.675, 0.145, 0.145, 0.115, "语义掩码\nperson 像素", C_SEG, fs=8.8)

    box(ax, 0.865, 0.415, 0.115, 0.155, "融合可视化\n框 + 掩码\n+ 主色聚类", "#D68910", fs=9)

    arrow(ax, (0.150, 0.50), (0.175, 0.50))
    arrow(ax, (0.312, 0.56), (0.345, 0.72))
    arrow(ax, (0.312, 0.44), (0.345, 0.27))
    arrow(ax, (0.622, 0.775), (0.675, 0.782))
    arrow(ax, (0.622, 0.235), (0.675, 0.222))
    arrow(ax, (0.822, 0.775), (0.888, 0.570))
    arrow(ax, (0.822, 0.215), (0.888, 0.415))

    ax.text(0.5, 0.955, "基于预训练模型的时尚图像服装检测与解析流程",
            ha="center", fontsize=14, color="#1B2631")
    ax.text(0.5, 0.055, "两个模型共享同一张输入图像，输出在像素级对齐后叠加",
            ha="center", fontsize=9.5, color="#566573", style="italic")
    fig.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=200,
                bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


def fig_threshold():
    """阈值敏感性：左人体、右配饰，按图分别画折线（比分组柱更省空间、更易读）。"""
    setup_font()
    rows = list(csv.DictReader(open(os.path.join(OUT, "exp_threshold.csv"),
                                    encoding="utf-8-sig")))
    ths = sorted({k.split("@")[1] for k in rows[0] if k.startswith("person@")}, key=float)
    names = [r["image"].replace(".jpg", "") for r in rows]
    xs = np.arange(len(ths))
    colors = ["#2E86C1", "#E67E22", "#27AE60", "#C0392B", "#8E44AD"]
    markers = ["o", "s", "^", "D", "v"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), sharex=True)
    for i, r in enumerate(rows):
        axes[0].plot(xs, [int(r[f"person@{t}"]) for t in ths], marker=markers[i],
                     color=colors[i], linewidth=1.6, markersize=4.5, label=names[i])
        axes[1].plot(xs, [int(r[f"acc@{t}"]) for t in ths], marker=markers[i],
                     color=colors[i], linewidth=1.6, markersize=4.5, label=names[i])
    for ax, title in zip(axes, ["(a) 人体检测数量", "(b) 时尚配饰检测数量"]):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{t}" for t in ths])
        ax.set_xlabel("置信度阈值", fontsize=9)
        ax.set_ylabel("检出数量", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.set_ylim(-1, ax.get_ylim()[1] * 1.10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(rows), frameon=False,
               fontsize=8, handlelength=1.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_threshold.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_resolution():
    setup_font()
    rows = list(csv.DictReader(open(os.path.join(OUT, "exp_resolution.csv"),
                                    encoding="utf-8-sig")))
    x = [int(r["seg_short_side"]) for r in rows]
    t = [float(r["avg_time_s"]) for r in rows]
    p = [float(r["avg_person_ratio"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(5.6, 3.05))
    bars = ax1.bar([str(v) for v in x], t, color=C_SEG, alpha=0.85, width=0.55,
                   label="平均分割耗时 (s)")
    ax1.set_xlabel("分割输入短边分辨率 / 像素", fontsize=9)
    ax1.set_ylabel("平均耗时 / s", color=C_SEG, fontsize=9)
    ax1.tick_params(axis="y", labelcolor=C_SEG, labelsize=8)
    ax1.tick_params(axis="x", labelsize=9)
    for b, v in zip(bars, t):
        ax1.text(b.get_x() + b.get_width() / 2, v * 0.93, f"{v:.2f}s",
                 ha="center", va="top", fontsize=8.5, color="white", fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot([str(v) for v in x], p, "o-", color=C_DET, linewidth=2,
             label="人体像素占比")
    ax2.set_ylabel("人体像素平均占比", color=C_DET, fontsize=9)
    ax2.tick_params(axis="y", labelcolor=C_DET, labelsize=8)
    lo, hi = min(p), max(p)
    pad = (hi - lo) * 2.4 or 0.01
    ax2.set_ylim(lo - pad * 0.5, hi + pad)
    for xi, pi in zip(range(len(x)), p):
        ax2.annotate(f"{pi*100:.2f}%", (xi, pi), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=8.5, color=C_DET)

    ax1.set_ylim(0, max(t) * 1.18)
    ax1.set_title("分割分辨率与耗时 / 精度的权衡", fontsize=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8,
               handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_resolution.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_pipeline()
    fig_threshold()
    fig_resolution()
    print("示意图与统计图已生成到", os.path.abspath(OUT))
