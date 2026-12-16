# 时尚图像服装检测与解析演示系统

基于 PyTorch / torchvision **预训练模型**的时尚图片“检测 + 解析”演示系统：输入一张时尚图片，
输出带 **人体/配饰检测框** 与 **像素级分割掩码** 的可视化结果，并附赠人体区域主色聚类与统计报表。

> 课程：《时尚智能：理论、技术及应用》课程论文 / 答辩项目
> 对应 PPT 第 3 章「基础时尚智能技术」：3.1 服装检测（基于边界框）、3.2 服装解析（语义分割）

---

## 1. 效果预览

| 原图 | 四联结果（检测 / 分割 / 叠加 / 主色聚类） |
|---|---|
| ![原图](examples/01_women_bomber.jpg) | ![四联图](results/01_women_bomber_panel.jpg) |
| ![原图](examples/03_women_denim_skirt.jpg) | ![四联图](results/03_women_denim_skirt_panel.jpg) |

单图直接输出（三个文件）：

- `results/xxx_detection.jpg` —— 仅检测框
- `results/xxx_segmentation.jpg` —— 仅分割掩码
- `results/xxx_fused.jpg` —— **检测框 + 分割掩码叠加**（作业要求的最终产物）
- `results/xxx_panel.jpg` —— 四联对比图（论文 / PPT 配图）
- `results/summary.csv` —— 每张图的检测数、耗时、人体像素占比、主色等统计

系统流程图见 `results/fig_pipeline.png`。

---

## 2. 运行环境

| 项目 | 版本（实测） |
|---|---|
| 操作系统 | Windows 11（Linux / macOS 同样可用） |
| Python | 3.14.2 |
| PyTorch | 2.15.0（CPU 版即可） |
| torchvision | 0.29.2 |
| OpenCV | 5.0（`opencv-python-headless`） |
| NumPy / Pillow / Matplotlib | 2.4 / 12.2 / 3.10 |

> 有 NVIDIA 显卡时会自动使用 CUDA。CPU 下单图端到端约 2 s（i7-14650HX）。

---

## 3. 安装依赖

```bash
# 建议先建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

国内网络可加镜像：`-i https://pypi.tuna.tsinghua.edu.cn/simple`。

首次运行会自动从 `download.pytorch.org` 下载两个预训练权重（约 160 MB + 230 MB），
缓存在 `~/.cache/torch/hub/checkpoints/`，之后离线可复现。

---

## 4. 使用步骤

```bash
# 单张图片
python demo.py --image examples/01_women_bomber.jpg --out results

# 整个目录批量
python demo.py --dir examples --out results

# 调整检测置信度阈值（默认 0.5）
python demo.py --dir examples --out results --thresh 0.7
```

补充实验与配图（阈值敏感性、分割分辨率、检测/分割一致性）：

```bash
python experiments.py     # 生成 results/exp_*.csv
python make_figures.py     # 生成 results/fig_*.png
```

---

## 5. 模型与实现要点

| 模块 | 模型 | 权重 | 参数量 |
|---|---|---|---|
| 检测 | `fasterrcnn_resnet50_fpn`（ResNet-50 + FPN） | COCO 预训练 | 41.8 M |
| 解析 | `deeplabv3_resnet50`（ResNet-50 + ASPP） | COCO 预训练 | 42.0 M |

1. **检测**：`F.to_tensor` 转 `[1,3,H,W]` 的 0~1 张量 → 前向得到 `boxes/scores/labels`
   → 按 PPT 中的 `fashion_classes` 过滤（person、backpack、umbrella、handbag、tie、suitcase、bottle）。
2. **解析**：保持长宽比把短边缩放到 480，补齐到 8 的倍数 → ImageNet 归一化 → DeepLabV3 输出
   `[1,21,H',W']` logits → `softmax + argmax` 得到逐像素类别 → 双线性插值回原图尺寸。
   > 相比 PPT 示例中的 `Resize(256) + CenterCrop(224)`，这里**不做中心裁剪**，
   > 因此分割结果能与原图逐像素对齐、可直接叠加。
3. **融合**：掩码按类别着色后以 α=0.38 半透明叠加，人体轮廓描边，再绘制检测框与「类别 + 置信度」标签。
4. **主色聚类**：在人体掩码内做 K-means（K=4），合并色差小于 42 的簇后输出主色与占比。

---

## 6. 目录结构

```
fashion_demo/
├── demo.py                 # 命令行入口（单图 / 批量）
├── experiments.py          # 补充实验：阈值、分辨率、一致性
├── make_figures.py         # 系统流程图与统计图
├── requirements.txt
├── fashion_demo/
│   ├── __init__.py
│   ├── models.py           # 预训练模型加载（兼容新旧 weights 接口）
│   ├── pipeline.py         # 检测 + 分割 + 统一分析接口
│   ├── visualize.py        # 框、掩码、融合、四联图
│   └── outfit.py           # 人体区域主色聚类
├── examples/               # 5 张不同风格的测试图片
└── results/                # 输出结果、统计 CSV、示意图
```

---

## 7. 实测结果（CPU，5 张图）

| 图片 | 尺寸 | 人体框 | 配饰框 | 最高置信度 | 人体像素占比 | 端到端耗时 |
|---|---|---:|---:|---:|---:|---:|
| 01_women_bomber | 1080×1419 | 1 | 0 | 0.999 | 12.2% | 2.26 s |
| 02_women_pleated | 1080×1582 | 2 | 1 | 1.000 | 20.3% | 2.38 s |
| 03_women_denim_skirt | 1080×1595 | 18 | 0 | 0.999 | 33.7% | 2.41 s |
| 04_women_teddy | 1080×1419 | 1 | 1 | 0.994 | 24.3% | 2.23 s |
| 05_men_blazer | 1050×1400 | 1 | 0 | 0.998 | 7.3% | 2.33 s |

人体主体检测置信度均 ≥ 0.994；主人体掩码的框内覆盖率 0.36~0.61，掩码纯度 0.68~1.00。
03 图为人群场景，0.5 阈值下会检出 18 个人体框（含背景行人），是理解语义分割「不区分实例」的直观案例。

---

## 8. 已知局限

1. **类别域限制**：COCO 91 类中与服装相关的仅 7 类，模型无法输出「大衣 / 牛仔裤 / 高跟鞋」等细粒度服装类别；
   DeepLabV3 的 21 类中与服装相关的只有 `person`。
2. **多人场景**：街景中远景行人也会被检出（03 图 18 个框），且同一只手袋可能出现重复候选框。
3. **边界细节**：长发、细腿、手持物品的边缘存在锯齿与粘连。
4. **主色聚类**：包含头发、皮肤像素，属于颜色聚类而非语义解析。

改进方向：在 DeepFashion / LIP / CIHP 上微调 Mask R-CNN 实现实例级服装解析；
引入人体关键点先验约束分区；导出 ONNX + TensorRT 加速。

---

## 9. 参考

- Ren S. et al. *Faster R-CNN*. IEEE TPAMI, 2017.
- Chen L.-C. et al. *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs*. IEEE TPAMI, 2018.
- Yamaguchi K. et al. *Parsing Clothing in Fashion Photographs*. CVPR, 2012.
- torchvision 官方模型库：<https://pytorch.org/vision/stable/models.html>

---

## 10. License

仅用于课程学习与研究，模型权重版权归 PyTorch / torchvision 项目所有。
