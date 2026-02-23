"""
Model 3: 字符识别分类器（Character Recognition Classifier）
严格按照论文实现

论文依据：
  - 网络结构：改进 LeNet-5，共 11 层
      4 个卷积层（Conv）+ 4 个池化层（Pooling）+ 1 个全局平均池化层（GAP）
      + 2 个全连接层（FC）+ Softmax 输出
  - 输入：28×28 灰度图，归一化
  - 输出：20 类 Softmax 概率
      标签  0~ 9：完整数字 "0"~"9"
      标签 10~19：半字符过渡态 "0-1","1-2","2-3","3-4","4-5",
                                "5-6","6-7","7-8","8-9","9-0"
  - 全局平均池化（GAP）有效缓解过拟合（论文明确指出）
  - 半字符标签含义与位置相关（位次相关解析）

论文 Table 1 标签映射：
  字符  标签   字符  标签   字符  标签   字符  标签
  "0"    0     "5"    5    "0-1"  10   "5-6"  15
  "1"    1     "6"    6    "1-2"  11   "6-7"  16
  "2"    2     "7"    7    "2-3"  12   "7-8"  17
  "3"    3     "8"    8    "3-4"  13   "8-9"  18
  "4"    4     "9"    9    "4-5"  14   "9-0"  19

论文训练设置：
  - 优化器：SGD，初始 lr=0.01，每 50 epoch 下降 0.0001
  - 数据增强：resize/flip/rotate/crop/pad

消融实验（Table 3）：
  Method 1：读数区域均匀等分切块
  Method 2：读数区域缩放（r=0.4）+ 均匀等分
  Method 3：缩放 + 字符中心点注意力（Model2 heatmap）引导切分

使用方式：
  # 生成字符图块（依赖 annotations.jsonl + Model2 热力图）
  python char_recognizer_paper.py --mode gen_chars \\
      --data_dir data/ --pseudo_dir data/pseudo_heatmap/ \\
      --char_dir data/char_crops_m3/ --seg_method method3 \\
      --ckpt_heat weights/heatmap/best.pth

  # 训练（论文设置：SGD, lr=0.01, 80 epoch）
  python char_recognizer_paper.py --mode train \\
      --char_dir data/char_crops_m3/ --epochs 80

  # 单字符推理
  python char_recognizer_paper.py --mode infer \\
      --img_path char.jpg --ckpt weights/recognizer_paper/best.pth

  # 三模型端到端流水线推理
  python char_recognizer_paper.py --mode pipeline \\
      --img_path water_meter.jpg \\
      --ckpt_wmrr  weights/wmrr/best.pth \\
      --ckpt_heat  weights/heatmap/best.pth \\
      --ckpt_recog weights/recognizer_paper/best.pth

  # 消融实验（复现 Table 3）
  python char_recognizer_paper.py --mode ablation \\
      --data_dir data/ --pseudo_dir data/pseudo_heatmap/ \\
      --ckpt_heat  weights/heatmap/best.pth \\
      --ckpt_recog weights/recognizer_paper/best.pth
"""

import os
import csv
import json
import math
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

# ─────────────────────────────────────────────────────────
# 0. 全局常量（论文 Table 1 标签映射）
# ─────────────────────────────────────────────────────────

NUM_CLASSES = 20  # 论文：0-9 完整 + 10-19 半字符

# 标签 → 可读描述
LABEL_DESC = {
    0: "0",  1: "1",  2: "2",  3: "3",  4: "4",
    5: "5",  6: "6",  7: "7",  8: "8",  9: "9",
    10: "0-1", 11: "1-2", 12: "2-3", 13: "3-4", 14: "4-5",
    15: "5-6", 16: "6-7", 17: "7-8", 18: "8-9", 19: "9-0",
}

# 半字符标签 → (低位数字, 高位数字)
HALF_CHAR_MAP = {
    10: (0, 1), 11: (1, 2), 12: (2, 3), 13: (3, 4), 14: (4, 5),
    15: (5, 6), 16: (6, 7), 17: (7, 8), 18: (8, 9), 19: (9, 0),
}


# ─────────────────────────────────────────────────────────
# 1. 论文网络：改进 LeNet-5（11 层，20 类，含 GAP）
#    结构对应论文 Section 1.2 / Fig 5
# ─────────────────────────────────────────────────────────

class PaperLeNet5(nn.Module):
    """
    论文 Fig 5 所示的 11 层 CNN：
    输入: [B, 1, 28, 28]
    Conv1 (5×5, pad=2) → Pool → Conv2 (3×3, pad=1) → Pool →
    Conv3 (3×3, pad=1) → Pool → Conv4 (3×3, pad=1) → Pool →
    Global Average Pooling → FC1(128) → FC2(20) → Softmax

    通道数（参考论文 Fig 5 标注尺寸）：
      Conv1: 1  → 16     特征图: 28×28 → Pool → 14×14
      Conv2: 16 → 32     特征图: 14×14 → Pool → 7×7
      Conv3: 32 → 64     特征图:  7×7  → Pool → 3×3
      Conv4: 64 → 128    特征图:  3×3  → Pool → 1×1
      GAP:   128 → 128   (对 1×1 特征图做 GAP，等效 flatten)
      FC1:   128 → 128
      FC2:   128 →  20   → Softmax
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.5):
        super().__init__()

        # ── 卷积 + 池化块（对应论文 4 conv + 4 pool）──
        # Block 1：Conv1(5×5) + Pool
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.MaxPool2d(2, 2)   # 28×28 → 14×14

        # Block 2：Conv2(3×3) + Pool
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)   # 14×14 → 7×7

        # Block 3：Conv3(3×3) + Pool
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)   # 7×7 → 3×3

        # Block 4：Conv4(3×3) + Pool
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)   # 3×3 → 1×1

        # ── 全局平均池化（论文明确加入以缓解过拟合）──
        self.gap = nn.AdaptiveAvgPool2d(1)  # [B, 128, 1, 1]

        # ── 全连接层（2 个 FC）──
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        """Kaiming 初始化卷积层，Xavier 初始化全连接层"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, 1, 28, 28]
        x = F.relu(self.conv1(x))   # [B, 16, 28, 28]
        x = self.pool1(x)            # [B, 16, 14, 14]

        x = F.relu(self.conv2(x))   # [B, 32, 14, 14]
        x = self.pool2(x)            # [B, 32,  7,  7]

        x = F.relu(self.conv3(x))   # [B, 64,  7,  7]
        x = self.pool3(x)            # [B, 64,  3,  3]

        x = F.relu(self.conv4(x))   # [B, 128, 3,  3]
        x = self.pool4(x)            # [B, 128, 1,  1]

        x = self.gap(x)              # [B, 128, 1,  1]  GAP（论文核心改进）
        x = x.view(x.size(0), -1)   # [B, 128]

        x = self.dropout(x)
        x = F.relu(self.fc1(x))     # [B, 128]
        x = self.dropout(x)
        x = self.fc2(x)             # [B, 20]
        return x                     # 返回 logits（训练时接 CrossEntropy）


# ─────────────────────────────────────────────────────────
# 2. 半字符标签生成（从 v1/v2 标注推断）
#    对应论文 Section 2.2 / Table 1
# ─────────────────────────────────────────────────────────

def derive_char_labels(v1: str, v2: str):
    """
    从读数的两个候选值（v1=下界, v2=上界）推断每一位的 20 类标签。

    论文规则：
      - 若某位数字在 v1 和 v2 中相同 → 完整字符（标签 0-9）
      - 若某位数字在 v1 和 v2 中相差 1（或 9→0 进位）→ 半字符过渡态（标签 10-19）
      - 半字符标签与该位的低位数字绑定：
          d_low → d_low+1  时 标签 = 10 + d_low
          9 → 0             时 标签 = 19

    参数：
      v1: 读数下界字符串，如 "00091"
      v2: 读数上界字符串，如 "00092"

    返回：
      labels: list[int]，每位对应 20 类标签（长度与较长者对齐）
    """
    # 对齐位数（左侧补零）
    max_len = max(len(v1), len(v2))
    v1 = v1.zfill(max_len)
    v2 = v2.zfill(max_len)

    labels = []
    for d1_ch, d2_ch in zip(v1, v2):
        # 过滤非数字字符（如小数点）
        if not d1_ch.isdigit() or not d2_ch.isdigit():
            # 小数点位直接跳过（不产生标签）
            continue
        d1 = int(d1_ch)
        d2 = int(d2_ch)

        if d1 == d2:
            # 完整字符
            labels.append(d1)
        else:
            # 半字符：d1 → d2（正常进位 或 9→0）
            # 按论文：标签 = 10 + d1（低位数字）
            if (d2 - d1) % 10 == 1:
                labels.append(10 + d1)   # 如 0→1 标签=10, 9→0 标签=19
            else:
                # 多位跳变（异常情况）：退化为完整字符 d1
                labels.append(d1)

    return labels


def assemble_reading(pred_labels: list, confidences: list = None) -> str:
    """
    论文 Section 2.2 / 1.2：按位次相关规则将预测标签拼接成最终读数。

    规则（论文原文）：
      - label < 10：直接输出该数字
      - label >= 10（半字符 d_low → d_low+1）：
          * 个位（最低位）处于过渡态 → 读数追加 ".5"（如 00091 → 00091.5）
          * 非个位处于过渡态 → 取低位数字（d_low），高位不进位
            （因为半字符意味着本位处于 d_low 到 d_low+1 之间，整体读数取低值更精确）

    参数：
      pred_labels: 从左到右各位的预测标签
      confidences: 各位置信度（可选，用于日志）

    返回：
      reading: 拼接好的读数字符串
    """
    if not pred_labels:
        return ""

    digits = []
    has_half_at_unit = False

    for pos, label in enumerate(pred_labels):
        is_unit_digit = (pos == len(pred_labels) - 1)

        if label < 10:
            # 完整字符
            digits.append(str(label))
        else:
            # 半字符
            low, _ = HALF_CHAR_MAP[label]
            digits.append(str(low))
            if is_unit_digit:
                has_half_at_unit = True
            # 非个位半字符：记录日志但不追加 .5
            # （论文举例个位 1-2 过渡态 → 00091.5）

    reading = "".join(digits)
    if has_half_at_unit:
        reading += ".5"

    return reading


# ─────────────────────────────────────────────────────────
# 3. 三种字符切分方法（消融实验 Method 1 / 2 / 3）
#    对应论文 Section 2.3.2 / Table 3
# ─────────────────────────────────────────────────────────

def rectify_region(img_bgr: np.ndarray, polygon: list) -> np.ndarray:
    """
    从原图根据四点多边形裁剪并做透视变换（水平校正）。
    论文 Section 1.1.2: 对检测到的读数区域做水平校正。
    """
    pts = np.array(polygon, dtype=np.float32)
    # 计算目标矩形宽高
    w = int(max(
        np.linalg.norm(pts[1] - pts[0]),
        np.linalg.norm(pts[2] - pts[3])
    ))
    h = int(max(
        np.linalg.norm(pts[3] - pts[0]),
        np.linalg.norm(pts[2] - pts[1])
    ))
    if w <= 0 or h <= 0:
        return None
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img_bgr, M, (w, h))
    return warped


def scale_region(region_bgr: np.ndarray, r: float = 0.4) -> np.ndarray:
    """
    论文公式 (1): D = S(1 - r²) / L
    对读数区域做内缩缩放，去除背景噪声（r=0.4）。
    实现：对裁剪图的四边各向内缩进 D 个像素，再截取中心区域。
    """
    h, w = region_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return region_bgr

    # 近似：按比例向内收缩
    S = h * w           # 面积
    L = 2 * (h + w)     # 周长
    D = int(S * (1 - r ** 2) / L)
    D = max(0, min(D, min(h, w) // 4))

    cropped = region_bgr[D: h - D, D: w - D] if (h - 2 * D > 0 and w - 2 * D > 0) else region_bgr
    return cropped


def method1_uniform_split(region_bgr: np.ndarray, n_chars: int) -> list:
    """
    Method 1：均匀等分切分（论文消融实验基线）
    直接将读数区域横向等分为 n_chars 份。
    """
    h, w = region_bgr.shape[:2]
    if w <= 0 or n_chars <= 0:
        return []
    step = w // n_chars
    crops = []
    for i in range(n_chars):
        x1 = i * step
        x2 = x1 + step if i < n_chars - 1 else w
        crop = region_bgr[:, x1:x2]
        crops.append({'crop': crop, 'x1': x1, 'x2': x2, 'cx': (x1 + x2) // 2})
    return crops


def method2_scaled_split(region_bgr: np.ndarray, n_chars: int, r: float = 0.4) -> list:
    """
    Method 2：读数区域缩放（r=0.4）+ 均匀等分（论文消融实验）
    先做内缩去噪，再均匀等分。
    """
    scaled = scale_region(region_bgr, r)
    return method1_uniform_split(scaled, n_chars)


def algorithm1_char_boxes(centers: list, region_h: int, region_w: int) -> list:
    """
    论文 Algorithm 1（Numeric Character Detection）:
    已知字符中心点列表 ti=(xi, yi)，读数区域边界，
    计算每个字符的候选框 rn=(xn, yn, ln, hn)。

    参数：
      centers: list of (cx, cy)，已按 cx 升序排列
      region_h: 读数区域高度
      region_w: 读数区域宽度

    返回：
      list of dict {x1, y1, x2, y2, cx}
    """
    if not centers:
        return []

    boxes = []
    for i, (cx, cy) in enumerate(centers):
        # Algorithm 1 Line 5-7: h = 到上边界距离 + 到下边界距离
        h1 = cy             # 到顶边距离
        h2 = region_h - cy  # 到底边距离
        h  = h1 + h2        # 字符框高度 ≈ region_h

        # Algorithm 1 Line 8: W = 2/3 * h
        w_char = max(4, int(h * 2 / 3))

        # Algorithm 1 Line 9: 相邻中心点距离决定 x 范围
        if i < len(centers) - 1:
            l_right = int((centers[i + 1][0] - cx) / 2)
        else:
            l_right = w_char // 2
        if i > 0:
            l_left = int((cx - centers[i - 1][0]) / 2)
        else:
            l_left = w_char // 2

        x1 = max(0, cx - l_left)
        x2 = min(region_w, cx + l_right)
        y1 = 0
        y2 = region_h

        boxes.append({'x1': int(x1), 'y1': int(y1),
                      'x2': int(x2), 'y2': int(y2),
                      'cx': int(cx)})
    return boxes


def extract_centers_from_heatmap(heatmap: np.ndarray,
                                  min_prob: float = 0.3) -> list:
    """
    论文 Section 1.1.2:
    对热力图做 Otsu 阈值分割 → 连通域 → 质心法取字符中心点。

    返回: list of (cx, cy)，按 cx 升序排列
    """
    heat_u8 = (heatmap * 255).clip(0, 255).astype(np.uint8)

    # Otsu 阈值（论文 "OUST" 即大津法）
    _, binary = cv2.threshold(heat_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 形态学去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # 连通域分析
    num_labels, labels_map, stats, centroids = cv2.connectedComponentsWithStats(binary)

    centers = []
    for c_id in range(1, num_labels):  # 跳过背景 0
        area = stats[c_id, cv2.CC_STAT_AREA]
        if area < 4:
            continue
        cx, cy = centroids[c_id]
        # 过滤低置信度区域
        mask = (labels_map == c_id)
        if heatmap[mask].max() < min_prob:
            continue
        centers.append((float(cx), float(cy)))

    centers.sort(key=lambda p: p[0])  # 按 x 升序（从左到右）
    return centers


def method3_attention_split(region_bgr: np.ndarray,
                             heatmap_model,
                             device: torch.device,
                             r: float = 0.4,
                             input_h: int = 64,
                             input_w: int = 256) -> list:
    """
    Method 3：缩放 + 字符中心点注意力机制引导切分（论文核心方法）
    1. 先做内缩去噪（r=0.4）
    2. 用 Model2 热力图预测字符中心点
    3. 按 Algorithm 1 生成字符框
    """
    if heatmap_model is None:
        return []

    scaled = scale_region(region_bgr, r)
    if scaled is None or scaled.size == 0:
        return []

    # resize 到固定尺寸
    crop_res = cv2.resize(scaled, (input_w, input_h))
    img_rgb = cv2.cvtColor(crop_res, cv2.COLOR_BGR2RGB)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
    t = ((t - mean) / std).unsqueeze(0).to(device)

    heatmap_model.eval()
    with torch.no_grad():
        pred = heatmap_model(t)
    heatmap_np = pred[0, 0].cpu().numpy()

    centers = extract_centers_from_heatmap(heatmap_np)
    boxes = algorithm1_char_boxes(centers, input_h, input_w)

    # 把字符框映射回 scaled 图上的 crop
    result = []
    sh, sw = scaled.shape[:2]
    for b in boxes:
        # 坐标从 (input_h × input_w) 空间映射回 scaled 空间
        x1 = int(b['x1'] * sw / input_w)
        x2 = int(b['x2'] * sw / input_w)
        y1 = int(b['y1'] * sh / input_h)
        y2 = int(b['y2'] * sh / input_h)
        x1, x2 = max(0, x1), min(sw, x2)
        y1, y2 = max(0, y1), min(sh, y2)
        crop = scaled[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None
        if crop is not None and crop.size > 0:
            result.append({'crop': crop,
                           'x1': x1, 'x2': x2,
                           'cx': (x1 + x2) // 2})
    return result


# ─────────────────────────────────────────────────────────
# 4. 字符图块生成（gen_chars 模式）
# ─────────────────────────────────────────────────────────

def generate_char_crops(ann_path: Path,
                         img_dir: Path,
                         out_dir: Path,
                         seg_method: str = 'method3',
                         char_size: int = 28,
                         heatmap_model=None,
                         device: torch.device = None):
    """
    从原始图像按标注裁剪出单字符图块，生成 Model 3 训练数据集。

    seg_method:
      'method1' - 均匀等分（论文消融 Method 1）
      'method2' - 缩放 + 等分（论文消融 Method 2）
      'method3' - 缩放 + 注意力中心点（论文消融 Method 3）

    输出结构：
      out_dir/
        images/    字符灰度图（28×28 .jpg）
        meta.json  字符元数据列表
    """
    (out_dir / 'images').mkdir(parents=True, exist_ok=True)

    records = []
    with open(ann_path, encoding='utf-8') as f:
        anns = [json.loads(l) for l in f if l.strip()]

    ok = fail = 0
    label_counts = [0] * NUM_CLASSES

    for ann in anns:
        img_path = img_dir / ann['file_name']
        img = cv2.imread(str(img_path))
        if img is None:
            fail += 1
            continue

        polygon = ann['polygon']
        v1 = ann.get('v1', ann.get('text', '00000'))
        v2 = ann.get('v2', v1)

        # 过滤非数字字符（处理含小数点的 v1/v2）
        v1_digits = ''.join(c for c in v1 if c.isdigit())
        v2_digits = ''.join(c for c in v2 if c.isdigit())

        if not v1_digits:
            fail += 1
            continue

        n_chars = len(v1_digits)

        # 水平校正
        region = rectify_region(img, polygon)
        if region is None or region.size == 0:
            fail += 1
            continue

        # 推断每位标签
        char_labels = derive_char_labels(v1_digits, v2_digits)
        if len(char_labels) != n_chars:
            # 长度不一致则退化用 v1 的数字
            char_labels = [int(c) for c in v1_digits if c.isdigit()]

        # 按切分方法获取字符区域
        if seg_method == 'method1':
            char_crops_info = method1_uniform_split(region, n_chars)
        elif seg_method == 'method2':
            char_crops_info = method2_scaled_split(region, n_chars)
        elif seg_method == 'method3':
            if heatmap_model is not None and device is not None:
                char_crops_info = method3_attention_split(region, heatmap_model, device)
            else:
                # fallback 到 method2
                char_crops_info = method2_scaled_split(region, n_chars)
        else:
            char_crops_info = method1_uniform_split(region, n_chars)

        if not char_crops_info:
            # fallback
            char_crops_info = method1_uniform_split(region, n_chars)

        # 对齐切分结果与标签（两者数量可能不同）
        n_detected = len(char_crops_info)
        n_labeled  = len(char_labels)

        if n_detected == 0:
            fail += 1
            continue

        # 若数量不同，按较小者截取
        n_use = min(n_detected, n_labeled)
        char_crops_info = char_crops_info[:n_use]
        char_labels     = char_labels[:n_use]

        stem = Path(ann['file_name']).stem

        for i, (ci, label) in enumerate(zip(char_crops_info, char_labels)):
            crop = ci['crop']
            if crop is None or crop.size == 0:
                continue

            # 转灰度 + resize → 28×28（论文输入）
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) \
                if len(crop.shape) == 3 else crop
            gray = cv2.resize(gray, (char_size, char_size))

            # 保存
            fname = f"{stem}_pos{i:02d}_lbl{label:02d}.jpg"
            save_path = out_dir / 'images' / fname
            cv2.imwrite(str(save_path), gray)

            records.append({
                'file': fname,
                'stem': stem,
                'pos': i,
                'label': label,
                'label_desc': LABEL_DESC[label],
                'seg_method': seg_method,
            })
            if 0 <= label < NUM_CLASSES:
                label_counts[label] += 1

        ok += 1

    meta_path = out_dir / 'meta.json'
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n[GenChars] Method={seg_method}  OK={ok}  FAIL={fail}")
    print(f"[GenChars] Total char crops: {len(records)}")
    print(f"[GenChars] Label distribution:")
    for lb, cnt in enumerate(label_counts):
        if cnt > 0:
            print(f"           [{lb:2d}] {LABEL_DESC[lb]:5s}: {cnt}")
    print(f"[GenChars] Meta → {meta_path}")
    return records


# ─────────────────────────────────────────────────────────
# 5. 数据集（CharDataset）与数据增强
#    论文：resize/flip/rotate/crop/pad 数据增强
# ─────────────────────────────────────────────────────────

class CharDataset(Dataset):
    """
    字符分类数据集（20 类）。
    输入：28×28 灰度图
    标签：0-19（整字符 + 半字符）

    过采样策略：
      对样本数低于 min_samples 的类别（主要是半字符类），
      重复加入训练列表，使每类样本数至少达到 min_samples，
      配合更强的数据增强（论文 Section 2.2）扩充训练集。
    """

    def __init__(self, char_dir: Path,
                 split_stems: set = None,
                 augment: bool = True,
                 char_size: int = 28,
                 min_samples: int = 80):
        self.char_dir   = char_dir
        self.augment    = augment
        self.char_size  = char_size

        meta = json.load(open(char_dir / 'meta.json', encoding='utf-8'))
        if split_stems is not None:
            meta = [m for m in meta if m['stem'] in split_stems]

        if augment:
            # ── 过采样：对稀少类重复填充至 min_samples ──
            # 按类别分桶
            buckets = {i: [] for i in range(NUM_CLASSES)}
            for m in meta:
                lb = int(m['label'])
                if 0 <= lb < NUM_CLASSES:
                    buckets[lb].append(m)

            oversampled = []
            # 先统计整字符类（0-9）的平均样本数，作为过采样上限参考
            whole_counts = [len(buckets[i]) for i in range(10) if buckets[i]]
            avg_whole = int(sum(whole_counts) / len(whole_counts)) if whole_counts else min_samples
            # 过采样上限：不超过整字符平均数的 30%，避免半字符占比过高
            oversample_cap = max(min_samples, int(avg_whole * 0.3))

            for lb, items in buckets.items():
                if not items:
                    continue
                oversampled.extend(items)
                if len(items) < min_samples:
                    target = min(oversample_cap, min_samples)
                    shortage = target - len(items)
                    extra = (items * (shortage // len(items) + 1))[:shortage]
                    oversampled.extend(extra)

            self.meta = oversampled
        else:
            self.meta = meta

    def __len__(self):
        return len(self.meta)

    def _augment(self, img: np.ndarray, strong: bool = False) -> np.ndarray:
        """
        论文数据增强：resize / flip / rotate / crop / pad
        strong=True 时对稀少的半字符类施加更强的增强
        """
        # 随机旋转（普通 ±10°，强增强 ±15°）
        rot_range = 15 if strong else 10
        if random.random() < 0.6:
            angle = random.uniform(-rot_range, rot_range)
            M = cv2.getRotationMatrix2D((14, 14), angle, 1.0)
            img = cv2.warpAffine(img, M, (self.char_size, self.char_size),
                                 borderMode=cv2.BORDER_REFLECT)

        # 随机水平翻转（数字有手性，概率保持极小）
        if random.random() < 0.05:
            img = cv2.flip(img, 1)

        # 随机亮度 / 对比度（强增强范围更大）
        alpha_range = (0.6, 1.4) if strong else (0.7, 1.3)
        beta_range  = 30 if strong else 20
        if random.random() < 0.6:
            alpha = random.uniform(*alpha_range)
            beta  = random.uniform(-beta_range, beta_range)
            img   = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

        # 随机 crop + pad（论文 crop/pad 增强）
        pad_max = 4 if strong else 3
        if random.random() < 0.5:
            pad = random.randint(1, pad_max)
            img_pad = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                         cv2.BORDER_REFLECT)
            x0 = random.randint(0, pad * 2)
            y0 = random.randint(0, pad * 2)
            img = img_pad[y0:y0 + self.char_size, x0:x0 + self.char_size]
            img = cv2.resize(img, (self.char_size, self.char_size))

        # 随机仿射变换（强增强专属，模拟拍摄角度变化）
        if strong and random.random() < 0.4:
            pts1 = np.float32([[2, 2], [26, 2], [2, 26]])
            dx = random.uniform(-2, 2)
            dy = random.uniform(-2, 2)
            pts2 = np.float32([[2 + dx, 2 + dy],
                               [26 + dx, 2 + dy],
                               [2 + dx, 26 + dy]])
            M = cv2.getAffineTransform(pts1, pts2)
            img = cv2.warpAffine(img, M, (self.char_size, self.char_size),
                                 borderMode=cv2.BORDER_REFLECT)

        # 高斯噪声
        noise_std = 8 if strong else 5
        if random.random() < 0.4:
            noise = np.random.normal(0, noise_std, img.shape).astype(np.float32)
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img

    def __getitem__(self, idx):
        m = self.meta[idx]
        label = int(m['label'])
        label = max(0, min(label, NUM_CLASSES - 1))

        img_path = self.char_dir / 'images' / m['file']
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            img = np.zeros((self.char_size, self.char_size), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.char_size, self.char_size))

        if self.augment:
            # 半字符类（label 10-19）使用强增强
            strong = (label >= 10)
            img = self._augment(img, strong=strong)

        # 论文：归一化（灰度图）
        t = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        t = (t - 0.5) / 0.5  # 归一化到 [-1, 1]

        return t, label


# ─────────────────────────────────────────────────────────
# 6. 日志工具（TensorBoard + CSV）
# ─────────────────────────────────────────────────────────

class TrainLogger:
    def __init__(self, ckpt_dir: Path, tb_log_dir: str = 'runs/recognizer_paper'):
        self.csv_path = Path(ckpt_dir) / 'train_log.csv'
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss',
                                    'val_acc_20cls', 'val_acc_10cls', 'lr'])

        self.writer = None
        try:
            # 屏蔽所有 TensorFlow / NumPy 兼容性警告，只捕获 SummaryWriter
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=tb_log_dir)
            print(f"[Logger] TensorBoard 已启用 → {tb_log_dir}")
        except Exception:
            # TensorBoard 不可用（ImportError / NumPy 兼容性问题等）均静默跳过
            self.writer = None
        print(f"[Logger] CSV 日志 → {self.csv_path}")

    def log(self, epoch, train_loss, val_loss, val_acc_20, val_acc_10, lr):
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([
                epoch,
                f'{train_loss:.6f}', f'{val_loss:.6f}',
                f'{val_acc_20:.4f}', f'{val_acc_10:.4f}',
                f'{lr:.2e}',
            ])
        if self.writer:
            self.writer.add_scalar('Loss/train',    train_loss, epoch)
            self.writer.add_scalar('Loss/val',      val_loss,   epoch)
            self.writer.add_scalar('Acc/val_20cls', val_acc_20, epoch)
            self.writer.add_scalar('Acc/val_10cls', val_acc_10, epoch)
            self.writer.add_scalar('LR',            lr,         epoch)

    def close(self):
        if self.writer:
            self.writer.close()


# ─────────────────────────────────────────────────────────
# 7. 训练循环（论文设置：SGD, lr=0.01, 每50epoch衰减0.0001）
# ─────────────────────────────────────────────────────────

def train(args):
    """
    论文训练设置（Section 2.1）：
      - 优化器：SGD，初始 lr=0.01，每 50 epoch 下降 0.0001
      - 数据增强：resize/flip/rotate/crop/pad
      - 输入：28×28 灰度归一化
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[RecogTrain] device={device}  epochs={args.epochs}  lr={args.lr}")

    char_dir = Path(args.char_dir)
    if not (char_dir / 'meta.json').exists():
        raise FileNotFoundError(f"未找到 meta.json，请先运行 --mode gen_chars")

    meta = json.load(open(char_dir / 'meta.json', encoding='utf-8'))

    # 按原图 stem 划分 train/val（保证同一张图的字符不分散）
    stems = list({m['stem'] for m in meta})
    random.seed(2026)
    random.shuffle(stems)
    n_val       = max(1, int(0.1 * len(stems)))
    val_stems   = set(stems[:n_val])
    train_stems = set(stems[n_val:])

    train_ds = CharDataset(char_dir, split_stems=train_stems, augment=True)
    val_ds   = CharDataset(char_dir, split_stems=val_stems,   augment=False)

    print(f"[RecogTrain] train={len(train_ds)}  val={len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=True, num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=128,
                          shuffle=False, num_workers=2)

    model = PaperLeNet5(num_classes=NUM_CLASSES, dropout=0.6).to(device)

    # ── 论文优化器：SGD，lr=0.01 ──
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    # ── 论文学习率调度：每 50 epoch 下降 0.0001 ──
    def lr_lambda(epoch):
        """每 50 epoch 线性下降 0.0001"""
        steps = epoch // 50
        new_lr = args.lr - steps * 0.0001
        return max(new_lr, 1e-5) / args.lr   # 返回相对于初始 lr 的倍数

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 过采样已处理类别不均衡，直接用标准 CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger   = TrainLogger(ckpt_dir, tb_log_dir='runs/recognizer_paper')
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # ── 训练 ──
        model.train()
        total_loss = 0.0
        for step, (imgs, labels) in enumerate(train_dl):
            imgs   = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss   = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_train_loss = total_loss / len(train_dl)
        current_lr     = optimizer.param_groups[0]['lr']

        # ── 验证 ──
        model.eval()
        val_loss  = 0.0
        n_correct_20 = 0   # 20 类严格准确
        n_correct_10 = 0   # 退化为 10 类（半字符取低位）准确
        n_total = 0

        class_correct = [0] * NUM_CLASSES
        class_total   = [0] * NUM_CLASSES

        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs   = imgs.to(device)
                labels = labels.to(device)
                logits = model(imgs)
                loss   = criterion(logits, labels)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                n_correct_20 += (preds == labels).sum().item()
                n_total      += labels.size(0)

                # 10 类准确率：半字符预测取低位数字
                def to_digit(lb):
                    if lb < 10:
                        return lb
                    return HALF_CHAR_MAP[int(lb)][0]

                for p, l in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                    if to_digit(p) == to_digit(l):
                        n_correct_10 += 1
                    if 0 <= l < NUM_CLASSES:
                        class_total[l]   += 1
                        if p == l:
                            class_correct[l] += 1

        avg_val_loss  = val_loss / len(val_dl)
        val_acc_20    = n_correct_20 / n_total if n_total > 0 else 0.0
        val_acc_10    = n_correct_10 / n_total if n_total > 0 else 0.0

        # 各类别准确率（仅打印有样本的类）
        per_class_str = []
        for c in range(NUM_CLASSES):
            if class_total[c] > 0:
                acc = class_correct[c] / class_total[c]
                per_class_str.append(f"{LABEL_DESC[c]}:{acc:.2f}")

        logger.log(epoch, avg_train_loss, avg_val_loss,
                   val_acc_20, val_acc_10, current_lr)

        print(f"[Val] Epoch {epoch:3d}/{args.epochs}"
              f"  train_loss={avg_train_loss:.4f}"
              f"  val_loss={avg_val_loss:.4f}"
              f"  acc_20cls={val_acc_20:.4f}"
              f"  acc_10cls={val_acc_10:.4f}"
              f"  lr={current_lr:.2e}")
        print(f"       各类别: {' '.join(per_class_str)}")

        if val_acc_20 > best_acc:
            best_acc = val_acc_20
            torch.save(model.state_dict(), ckpt_dir / 'best.pth')

        if epoch % 20 == 0:
            torch.save(model.state_dict(), ckpt_dir / f'epoch_{epoch}.pth')

    logger.close()
    print(f"\n[RecogTrain Done] Best val_acc_20cls={best_acc:.4f}")
    print(f"[RecogTrain Done] 权重 → {ckpt_dir / 'best.pth'}")
    print(f"[RecogTrain Done] 日志 → {ckpt_dir / 'train_log.csv'}")


# ─────────────────────────────────────────────────────────
# 8. 单字符推理接口
# ─────────────────────────────────────────────────────────

def infer_char(model: nn.Module,
               char_bgr_or_gray: np.ndarray,
               device: torch.device,
               char_size: int = 28):
    """
    对单个字符图块做推理。
    返回: (预测标签 0-19, 置信度, 各类概率数组)
    """
    if char_bgr_or_gray is None or char_bgr_or_gray.size == 0:
        return -1, 0.0, None

    if len(char_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(char_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = char_bgr_or_gray.copy()

    gray = cv2.resize(gray, (char_size, char_size))

    t = torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = ((t - 0.5) / 0.5).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(t)
        probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred       = int(probs.argmax())
    confidence = float(probs[pred])
    return pred, confidence, probs


def infer_and_save(args):
    """单张字符图块推理 + 打印结果"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = PaperLeNet5(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.ckpt_recog, map_location=device))

    img = cv2.imread(args.img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(args.img_path)

    pred, conf, probs = infer_char(model, img, device)
    print(f"[Infer] 预测标签: {pred}  描述: {LABEL_DESC.get(pred, '?')}  置信度: {conf:.4f}")
    top5 = sorted(range(NUM_CLASSES), key=lambda i: -probs[i])[:5]
    print(f"[Infer] Top5: { [(LABEL_DESC[i], f'{probs[i]:.3f}') for i in top5] }")


# ─────────────────────────────────────────────────────────
# 9. 消融实验（复现论文 Table 3）
#    Method 1 / 2 / 3 的 Character(P) 与 Text(P) 对比
# ─────────────────────────────────────────────────────────

def run_ablation(args):
    """
    比较三种字符切分方式（Method 1 / 2 / 3）对 Character(P) 和 Text(P) 的影响。
    结果保存至 ablation_results.json 和 ablation_results.csv。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Ablation] 开始消融实验，device={device}")
    print("=" * 60)

    # 加载字符识别模型
    model = PaperLeNet5(num_classes=NUM_CLASSES).to(device)
    ckpt = args.ckpt_recog
    if not Path(ckpt).exists():
        print(f"[Ablation] 权重文件不存在: {ckpt}，请先训练 Model 3")
        return
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    # 加载热力图模型（Method 3 需要）
    heatmap_model = None
    if Path(args.ckpt_heat).exists():
        try:
            import sys
            sys.path.insert(0, '.')
            from char_heatmap import CharHeatmapNet
            heatmap_model = CharHeatmapNet(pretrained=False).to(device)
            heatmap_model.load_state_dict(
                torch.load(args.ckpt_heat, map_location=device))
            heatmap_model.eval()
            print(f"[Ablation] Model2（热力图）已加载: {args.ckpt_heat}")
        except Exception as e:
            print(f"[Ablation] 加载 Model2 失败: {e}，Method3 将退化为 Method2")

    # 读取标注
    data_dir = Path(args.data_dir)
    ann_path = data_dir / 'processed' / 'annotations.jsonl'
    img_dir  = data_dir / 'train_imgs'

    # 使用验证集（按 seed 2026 的前 10%）
    with open(ann_path, encoding='utf-8') as f:
        all_anns = [json.loads(l) for l in f if l.strip()]
    random.seed(2026)
    random.shuffle(all_anns)
    n_val = max(1, int(0.1 * len(all_anns)))
    val_anns = all_anns[:n_val]
    print(f"[Ablation] 验证集大小: {len(val_anns)} 张图")

    results = {}
    for method in ['method1', 'method2', 'method3']:
        print(f"\n[Ablation] ── 测试 {method} ──")
        char_correct = 0
        char_total   = 0
        text_correct = 0
        text_total   = 0

        for ann in val_anns:
            img_path = img_dir / ann['file_name']
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            polygon = ann['polygon']
            v1 = ann.get('v1', ann.get('text', '00000'))
            v2 = ann.get('v2', v1)
            v1_digits = ''.join(c for c in v1 if c.isdigit())
            v2_digits = ''.join(c for c in v2 if c.isdigit())
            if not v1_digits:
                continue

            n_chars = len(v1_digits)
            gt_labels = derive_char_labels(v1_digits, v2_digits)

            # 水平校正
            region = rectify_region(img, polygon)
            if region is None or region.size == 0:
                continue

            # 切分
            if method == 'method1':
                char_crops = method1_uniform_split(region, n_chars)
            elif method == 'method2':
                char_crops = method2_scaled_split(region, n_chars)
            else:  # method3
                if heatmap_model is not None:
                    char_crops = method3_attention_split(region, heatmap_model, device)
                else:
                    char_crops = method2_scaled_split(region, n_chars)

            if not char_crops:
                continue

            n_use = min(len(char_crops), len(gt_labels))
            pred_labels = []

            for ci in char_crops[:n_use]:
                crop = ci['crop']
                if crop is None or crop.size == 0:
                    pred_labels.append(-1)
                    continue
                label, conf, _ = infer_char(model, crop, device)
                pred_labels.append(label)

            # Character(P)：逐字符比较（与 GT 标签严格匹配）
            for pred, gt in zip(pred_labels, gt_labels[:n_use]):
                char_total += 1
                if pred == gt:
                    char_correct += 1

            # Text(P)：整条读数完全正确
            pred_reading = assemble_reading(pred_labels)
            gt_reading   = assemble_reading(gt_labels)
            text_total  += 1
            if pred_reading == gt_reading:
                text_correct += 1

        char_p = char_correct / char_total if char_total > 0 else 0.0
        text_p = text_correct / text_total if text_total > 0 else 0.0
        results[method] = {'char_p': char_p, 'text_p': text_p,
                           'char_correct': char_correct, 'char_total': char_total,
                           'text_correct': text_correct, 'text_total': text_total}

        print(f"  Character(P): {char_p:.4f}  ({char_correct}/{char_total})")
        print(f"  Text(P):      {text_p:.4f}  ({text_correct}/{text_total})")

    # 输出消融实验结果
    print("\n" + "=" * 60)
    print("消融实验结果（Ablation Study）")
    print(f"{'Method':<12} {'Character(P)':<16} {'Text(P)':<12} "
          f"{'Char Correct':<16} {'Text Correct'}")
    print("-" * 70)
    for method, res in results.items():
        print(f"{method:<12} {res['char_p']:.4f}           "
              f"{res['text_p']:.4f}       "
              f"{res['char_correct']}/{res['char_total']:<12}  "
              f"{res['text_correct']}/{res['text_total']}")
    print("=" * 60)

    # 保存为 JSON
    out_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / 'ablation_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 保存为 CSV（方便论文作图 / 表格）
    csv_path = out_dir / 'ablation_results.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'char_p', 'text_p',
                         'char_correct', 'char_total',
                         'text_correct', 'text_total'])
        for method, res in results.items():
            writer.writerow([
                method,
                f"{res['char_p']:.4f}",
                f"{res['text_p']:.4f}",
                res['char_correct'], res['char_total'],
                res['text_correct'], res['text_total'],
            ])

    print(f"\n[Ablation] 结果已保存:")
    print(f"  JSON → {json_path}")
    print(f"  CSV  → {csv_path}")


# ─────────────────────────────────────────────────────────
# 10. 完整三模型端到端推理流水线
#     Model1(WMRR检测) → Model2(热力图中心点) → Model3(字符识别) → 读数
# ─────────────────────────────────────────────────────────

def run_pipeline(args):
    """
    三模型端到端推理（对应论文 Fig 1 / Fig 7）:
    输入：水表原图
    输出：读数字符串 + 可视化图
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Pipeline] device={device}")

    # ── 加载 Model1（WMRR 检测）──
    import sys
    sys.path.insert(0, '.')
    from wmrr import WMRRDetector
    model1 = WMRRDetector().to(device)
    model1.load_state_dict(torch.load(args.ckpt_wmrr, map_location=device))
    model1.eval()
    print(f"[Pipeline] Model1 已加载: {args.ckpt_wmrr}")

    # ── 加载 Model2（字符中心点热力图）──
    from char_heatmap import CharHeatmapNet, extract_centers_from_heatmap, algorithm1_char_boxes
    model2 = CharHeatmapNet(pretrained=False).to(device)
    model2.load_state_dict(torch.load(args.ckpt_heat, map_location=device))
    model2.eval()
    print(f"[Pipeline] Model2 已加载: {args.ckpt_heat}")

    # ── 加载 Model3（字符识别，20 类 PaperLeNet5）──
    model3 = PaperLeNet5(num_classes=NUM_CLASSES).to(device)
    model3.load_state_dict(torch.load(args.ckpt_recog, map_location=device))
    model3.eval()
    print(f"[Pipeline] Model3 已加载: {args.ckpt_recog}")

    # ── 读入原图 ──
    img_bgr = cv2.imread(args.img_path)
    if img_bgr is None:
        raise FileNotFoundError(args.img_path)
    h0, w0 = img_bgr.shape[:2]
    print(f"[Pipeline] 原图: {args.img_path}  尺寸: {w0}×{h0}")

    # ── Step 1: Model1 检测读数区域 ──
    INPUT_SIZE = 512
    img_resized = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE))
    img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t1   = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    t1   = ((t1 - mean) / std).to(device)

    with torch.no_grad():
        cls_score, reg_pred = model1(t1)
    print(f"[Pipeline] Step1 Model1 推理完成")

    # ── 获取读数区域（此处用简化方式：直接用整图作为 fallback）──
    # 实际部署中应接入完整的 decode_boxes + NMS 逻辑
    crop_bgr = img_bgr  # TODO: 替换为 Model1 解码后的读数区域裁剪

    # ── Step 2: 水平校正 + 缩放去噪（Method 3 流程）──
    INPUT_H, INPUT_W = 64, 256
    # 论文：先做缩放去噪（r=0.4）
    crop_scaled = scale_region(crop_bgr, r=0.4)
    crop_res    = cv2.resize(crop_scaled, (INPUT_W, INPUT_H))
    img_rgb2    = cv2.cvtColor(crop_res, cv2.COLOR_BGR2RGB)

    mean2 = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std2  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t2 = torch.from_numpy(img_rgb2).float().permute(2, 0, 1) / 255.0
    t2 = ((t2 - mean2) / std2).unsqueeze(0).to(device)

    with torch.no_grad():
        heatmap = model2(t2)[0, 0].cpu().numpy()

    centers    = extract_centers_from_heatmap(heatmap)
    char_boxes = algorithm1_char_boxes(centers, INPUT_H, INPUT_W)
    print(f"[Pipeline] Step2 检测到 {len(centers)} 个字符中心点")

    if not char_boxes:
        print("[Pipeline] 未检测到字符框，退出")
        return None, 0.0

    # ── Step 3: Model3 逐字符识别 ──
    pred_labels = []
    conf_list   = []
    vis = crop_res.copy()

    for i, box in enumerate(char_boxes):
        x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
        char_crop = crop_res[y1:y2, x1:x2]
        if char_crop.size == 0:
            continue

        label, conf, probs = infer_char(model3, char_crop, device)
        pred_labels.append(label)
        conf_list.append(conf)

        # 可视化
        color = (0, 255, 0) if conf >= 0.8 else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        cv2.putText(vis, LABEL_DESC.get(label, '?'),
                    (x1, max(0, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # ── Step 4: 位次相关半字符解析 → 最终读数 ──
    reading  = assemble_reading(pred_labels, conf_list)
    avg_conf = sum(conf_list) / len(conf_list) if conf_list else 0.0

    print(f"\n{'='*50}")
    print(f"[Pipeline] 识别读数: {reading}")
    print(f"[Pipeline] 预测标签: {[LABEL_DESC.get(l,'?') for l in pred_labels]}")
    print(f"[Pipeline] 平均置信度: {avg_conf:.4f}")
    print(f"{'='*50}\n")

    # ── 可视化保存 ──
    heat_u8  = (heatmap * 255).clip(0, 255).astype(np.uint8)
    heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    overlay  = cv2.addWeighted(crop_res, 0.6, heat_col, 0.4, 0)
    for (cx, cy) in centers:
        cv2.circle(overlay, (int(cx), int(cy)), 3, (0, 255, 0), -1)

    combined = np.vstack([overlay, vis])
    out_path = Path(args.img_path).stem + f'_pipeline_{reading}.jpg'
    cv2.imwrite(out_path, combined)
    print(f"[Pipeline] 可视化已保存: {out_path}")

    return reading, avg_conf


# ─────────────────────────────────────────────────────────
# 11. 评估（字符准确率 + 文本行准确率，对应论文 Table 2）
# ─────────────────────────────────────────────────────────

def evaluate(args):
    """
    在验证集上评估字符识别准确率（Character(P)）及各类别准确率。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    char_dir = Path(args.char_dir)
    if not (char_dir / 'meta.json').exists():
        print(f"[Eval] 未找到 meta.json，请先运行 --mode gen_chars")
        return

    meta = json.load(open(char_dir / 'meta.json', encoding='utf-8'))
    stems = list({m['stem'] for m in meta})
    random.seed(2026)
    random.shuffle(stems)
    n_val     = max(1, int(0.1 * len(stems)))
    val_stems = set(stems[:n_val])
    val_ds    = CharDataset(char_dir, split_stems=val_stems, augment=False)
    val_dl    = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)

    model = PaperLeNet5(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.ckpt_recog, map_location=device))
    model.eval()

    n_correct = 0
    n_total   = 0
    class_correct = [0] * NUM_CLASSES
    class_total   = [0] * NUM_CLASSES

    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs   = imgs.to(device)
            labels = labels.to(device)
            preds  = model(imgs).argmax(dim=1)
            n_correct += (preds == labels).sum().item()
            n_total   += labels.size(0)
            for p, l in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                class_total[l]   += 1
                if p == l:
                    class_correct[l] += 1

    char_p = n_correct / n_total if n_total > 0 else 0.0
    print(f"\n[Eval] Character(P) = {char_p:.4f}  ({n_correct}/{n_total})")
    print(f"\n[Eval] 各类别准确率：")
    for c in range(NUM_CLASSES):
        if class_total[c] > 0:
            acc = class_correct[c] / class_total[c]
            print(f"  [{c:2d}] {LABEL_DESC[c]:5s}: {acc:.4f}  ({class_correct[c]}/{class_total[c]})")


# ─────────────────────────────────────────────────────────
# 12. 生成字符图块入口（封装 generate_char_crops）
# ─────────────────────────────────────────────────────────

def gen_chars_entry(args):
    """生成字符图块（支持 method1 / method2 / method3）"""
    data_dir   = Path(args.data_dir)
    ann_path   = data_dir / 'processed' / 'annotations.jsonl'
    img_dir    = data_dir / 'train_imgs'
    char_dir   = Path(args.char_dir)
    method     = args.seg_method

    # Method 3 需要加载 Model2 热力图网络
    heatmap_model = None
    device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if method == 'method3' and Path(args.ckpt_heat).exists():
        try:
            import sys
            sys.path.insert(0, '.')
            from char_heatmap import CharHeatmapNet
            heatmap_model = CharHeatmapNet(pretrained=False).to(device)
            heatmap_model.load_state_dict(
                torch.load(args.ckpt_heat, map_location=device))
            heatmap_model.eval()
            print(f"[GenChars] Model2（热力图）已加载: {args.ckpt_heat}")
        except Exception as e:
            print(f"[GenChars] 加载 Model2 失败: {e}，退回 method2")
            method = 'method2'

    generate_char_crops(
        ann_path=ann_path,
        img_dir=img_dir,
        out_dir=char_dir,
        seg_method=method,
        char_size=28,
        heatmap_model=heatmap_model,
        device=device,
    )


# ─────────────────────────────────────────────────────────
# 13. 命令行入口
# ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Model 3: 字符识别分类器（论文严格复现版，20类 PaperLeNet5）'
    )
    p.add_argument('--mode', type=str, default='train',
                   choices=['gen_chars', 'train', 'infer',
                            'pipeline', 'ablation', 'eval'],
                   help='运行模式')
    p.add_argument('--data_dir',    type=str, default='data/',
                   help='数据根目录（含 processed/annotations.jsonl, train_imgs/）')
    p.add_argument('--char_dir',    type=str, default='data/char_crops_m3/',
                   help='字符图块存储目录（gen_chars 输出 / train 输入）')
    p.add_argument('--pseudo_dir',  type=str, default='data/pseudo_heatmap/',
                   help='Model2 伪标签目录（method3 gen_chars 使用）')
    p.add_argument('--seg_method',  type=str, default='method3',
                   choices=['method1', 'method2', 'method3'],
                   help='字符切分方法（对应论文消融实验 Method1/2/3）')
    p.add_argument('--img_path',    type=str, default='',
                   help='infer / pipeline 模式下的输入图片路径')
    p.add_argument('--ckpt_wmrr',   type=str, default='weights/wmrr/best.pth',
                   help='Model1 权重路径')
    p.add_argument('--ckpt_heat',   type=str, default='weights/heatmap/best.pth',
                   help='Model2 权重路径')
    p.add_argument('--ckpt_recog',  type=str, default='weights/recognizer_paper/best.pth',
                   help='Model3 权重路径')
    p.add_argument('--ckpt',        type=str, default='',
                   help='infer 时可用 --ckpt 代替 --ckpt_recog')
    p.add_argument('--ckpt_dir',    type=str, default='weights/recognizer_paper/',
                   help='训练时权重保存目录')
    # 论文训练超参（Section 2.1）
    p.add_argument('--epochs',      type=int, default=150,
                   help='训练轮数')
    p.add_argument('--batch_size',  type=int, default=128,
                   help='批次大小')
    p.add_argument('--lr',          type=float, default=0.01,
                   help='初始学习率（论文 SGD lr=0.01）')
    return p.parse_args()


if __name__ == '__main__':
    import warnings
    # 屏蔽 pynvml / NumPy 兼容性等无关警告
    warnings.filterwarnings('ignore')

    args = parse_args()

    # 统一 ckpt_recog 和 ckpt
    if args.ckpt:
        args.ckpt_recog = args.ckpt

    if args.mode == 'gen_chars':
        gen_chars_entry(args)
    elif args.mode == 'train':
        train(args)
    elif args.mode == 'infer':
        infer_and_save(args)
    elif args.mode == 'pipeline':
        run_pipeline(args)
    elif args.mode == 'ablation':
        run_ablation(args)
    elif args.mode == 'eval':
        evaluate(args)