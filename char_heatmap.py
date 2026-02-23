"""
Model 2: 字符中心点热力图网络（Character Center Heatmap Network）
架构: VGG16 Encoder + UNet Decoder（受 CRAFT 启发）
输入: 校正后的读数区域图（固定尺寸 H×W 灰度/RGB）
输出: 单通道 Gaussian heatmap（每个字符中心点为高斯峰）
训练信号: 伪标签（Method2 等分切分中心点 → Gaussian 叠加）
Loss: MSE
迭代: 每轮用模型预测结果更新伪标签，提升中心点质量

使用方式:
  生成伪标签:  python char_heatmap.py --mode gen_pseudo --data_dir data/ --ckpt_wmrr weights/wmrr/best.pth
  训练:        python char_heatmap.py --mode train      --data_dir data/ --pseudo_dir data/pseudo_heatmap/
  推理（单图）: python char_heatmap.py --mode infer      --img_path crop.jpg --ckpt weights/heatmap/best.pth
  迭代更新:    python char_heatmap.py --mode iterate     --data_dir data/ --ckpt weights/heatmap/best.pth
"""

import os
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
# 1. VGG16 Encoder
# ─────────────────────────────────────────────────────────

class VGG16Encoder(nn.Module):
    """
    VGG16 前5个 stage，输出多尺度特征供 UNet Decoder 使用。
    enc1: stride 1  64ch
    enc2: stride 2  128ch
    enc3: stride 4  256ch
    enc4: stride 8  512ch
    enc5: stride 16 512ch
    """
    def __init__(self, pretrained=True):
        super().__init__()
        vgg = models.vgg16(pretrained=pretrained)
        f = vgg.features
        self.enc1 = f[0:5]    # conv1_1~conv1_2 + pool  → 64ch
        self.enc2 = f[5:10]   # conv2_1~conv2_2 + pool  → 128ch
        self.enc3 = f[10:17]  # conv3_1~conv3_3 + pool  → 256ch
        self.enc4 = f[17:24]  # conv4_1~conv4_3 + pool  → 512ch
        self.enc5 = f[24:31]  # conv5_1~conv5_3 + pool  → 512ch

    def forward(self, x):
        e1 = self.enc1(x)   # [B, 64,  H/2,  W/2]
        e2 = self.enc2(e1)  # [B, 128, H/4,  W/4]
        e3 = self.enc3(e2)  # [B, 256, H/8,  W/8]
        e4 = self.enc4(e3)  # [B, 512, H/16, W/16]
        e5 = self.enc5(e4)  # [B, 512, H/32, W/32]
        return e1, e2, e3, e4, e5


# ─────────────────────────────────────────────────────────
# 2. UNet Decoder
# ─────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class UNetDecoder(nn.Module):
    """
    UNet 式上采样解码器，逐级融合 encoder 特征。
    输入: e1~e5（来自 VGG16Encoder）
    输出: [B, 1, H, W] 单通道 heatmap（经 Sigmoid 归一化到 [0,1]）
    """
    def __init__(self):
        super().__init__()
        # 上采样块（上采样 + skip concat + double conv）
        self.up5 = nn.ConvTranspose2d(512, 512, 2, stride=2)
        self.dec4 = DoubleConv(512 + 512, 256)

        self.up4 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.dec3 = DoubleConv(256 + 256, 128)

        self.up3 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec2 = DoubleConv(128 + 128, 64)

        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = DoubleConv(64 + 64, 32)

        self.up1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec0 = DoubleConv(32, 16)

        # 最终输出头
        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, e1, e2, e3, e4, e5):
        # 逐级上采样 + skip connection
        d4 = self.dec4(torch.cat([self.up5(e5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up4(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up3(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], dim=1))
        d0 = self.dec0(self.up1(d1))

        heatmap = torch.sigmoid(self.out_conv(d0))  # [B, 1, H, W]
        return heatmap


# ─────────────────────────────────────────────────────────
# 3. 完整热力图网络
# ─────────────────────────────────────────────────────────

class CharHeatmapNet(nn.Module):
    """
    字符中心点热力图网络。
    输入: [B, 3, H, W] RGB 图像（校正后的读数区域）
    输出: [B, 1, H, W] Gaussian heatmap（每个字符中心处为高斯峰）
    """
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = VGG16Encoder(pretrained=pretrained)
        self.decoder = UNetDecoder()

    def forward(self, x):
        e1, e2, e3, e4, e5 = self.encoder(x)
        heatmap = self.decoder(e1, e2, e3, e4, e5)
        return heatmap


# ─────────────────────────────────────────────────────────
# 4. 伪标签生成：Method2 等分切分 → Gaussian 中心点
# ─────────────────────────────────────────────────────────

def make_gaussian_heatmap(h, w, centers, sigma=4.0):
    """
    生成 Gaussian 中心点 heatmap。
    centers: list of (cx, cy) 像素坐标
    返回: ndarray [H, W] float32，范围 [0, 1]
    """
    heatmap = np.zeros((h, w), dtype=np.float32)
    for (cx, cy) in centers:
        cx, cy = float(cx), float(cy)
        x = np.arange(0, w, dtype=np.float32)
        y = np.arange(0, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heatmap = np.maximum(heatmap, g)
    return heatmap


def method2_centers(crop_w, crop_h, num_chars):
    """
    Method2：等分切分，取每份中心点。
    返回: list of (cx, cy)
    """
    if num_chars <= 0:
        return []
    char_w = crop_w / num_chars
    centers = []
    for i in range(num_chars):
        cx = (i + 0.5) * char_w
        cy = crop_h / 2.0
        centers.append((cx, cy))
    return centers


def polygon_to_rotated_box(poly):
    """四点 polygon → (cx, cy, w, h, theta_deg)"""
    pts = np.array(poly, dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    cx, cy = rect[0]
    w, h   = rect[1]
    theta  = rect[2]
    if w < h:
        w, h = h, w
        theta += 90
    return cx, cy, w, h, theta


def crop_and_rectify(img_bgr, poly, scale_r=0.4):
    """
    从原图按旋转框裁剪并校正读数区域（WMRDR）。
    scale_r=0.4 对应论文缩放比率
    返回: 校正后的水平图块 (BGR)，若失败返回 None
    """
    cx, cy, w, h, theta = polygon_to_rotated_box(poly)
    if w <= 0 or h <= 0:
        return None

    # 内缩
    new_w = max(1.0, w * (1 - scale_r))
    new_h = max(1.0, h * (1 - scale_r))

    M = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    img_rot = cv2.warpAffine(img_bgr, M, (img_bgr.shape[1], img_bgr.shape[0]))

    x1 = max(0, int(cx - new_w / 2))
    y1 = max(0, int(cy - new_h / 2))
    x2 = min(img_bgr.shape[1], int(cx + new_w / 2))
    y2 = min(img_bgr.shape[0], int(cy + new_h / 2))

    if x2 <= x1 or y2 <= y1:
        return None
    return img_rot[y1:y2, x1:x2]


def generate_pseudo_labels(ann_path, img_dir, out_dir,
                            input_h=64, input_w=256, sigma=4.0):
    """
    读取 annotations.jsonl，为每张图生成:
      - 校正后的读数区域图（resize 到 input_h × input_w）
      - 对应的 Gaussian heatmap 伪标签

    out_dir/
      crops/   xxx.jpg
      heatmaps/ xxx.npy
      meta.json
    """
    out_dir  = Path(out_dir)
    crop_dir = out_dir / 'crops'
    heat_dir = out_dir / 'heatmaps'
    crop_dir.mkdir(parents=True, exist_ok=True)
    heat_dir.mkdir(parents=True, exist_ok=True)

    img_dir = Path(img_dir)
    records = [json.loads(l) for l in open(ann_path, encoding='utf-8')]

    meta = []
    n_ok = n_fail = 0

    for r in records:
        stem     = Path(r['file_name']).stem
        img_path = img_dir / r['file_name']
        img = cv2.imread(str(img_path))
        if img is None:
            n_fail += 1
            continue

        crop = crop_and_rectify(img, r['polygon'], scale_r=0.4)
        if crop is None or crop.size == 0:
            n_fail += 1
            continue

        # 判断字符数（用 v1 长度，去掉小数点）
        v1 = r.get('v1', '')
        num_chars = len(v1.replace('.', ''))
        if num_chars == 0:
            num_chars = 5  # 默认 5 位

        # Method2 等分中心点（在 crop 原始尺寸上）
        ch, cw = crop.shape[:2]
        centers_orig = method2_centers(cw, ch, num_chars)

        # Resize crop 到固定尺寸
        crop_resized = cv2.resize(crop, (input_w, input_h))
        scale_x = input_w / cw
        scale_y = input_h / ch
        centers_resized = [(cx * scale_x, cy * scale_y) for (cx, cy) in centers_orig]

        # 生成 Gaussian heatmap
        heatmap = make_gaussian_heatmap(input_h, input_w, centers_resized, sigma=sigma)

        # 保存
        crop_save = crop_dir / f"{stem}.jpg"
        heat_save = heat_dir / f"{stem}.npy"
        cv2.imwrite(str(crop_save), crop_resized)
        np.save(str(heat_save), heatmap)

        meta.append({
            'stem': stem,
            'file_name': r['file_name'],
            'v1': v1,
            'v2': r.get('v2', v1),
            'num_chars': num_chars,
            'centers': centers_resized,
        })
        n_ok += 1

    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[PseudoLabel] OK={n_ok}  FAIL={n_fail}")
    print(f"[PseudoLabel] Saved to: {out_dir}")
    return meta


# ─────────────────────────────────────────────────────────
# 5. Dataset
# ─────────────────────────────────────────────────────────

class HeatmapDataset(Dataset):
    """
    读取伪标签目录（generate_pseudo_labels 产出）。
    每个样本: (img_tensor [3,H,W], heatmap_tensor [1,H,W])
    """
    INPUT_H = 64
    INPUT_W = 256

    def __init__(self, pseudo_dir, split_stems=None, augment=True):
        self.pseudo_dir = Path(pseudo_dir)
        self.augment    = augment

        meta_path = self.pseudo_dir / 'meta.json'
        meta = json.load(open(meta_path, encoding='utf-8'))

        if split_stems is not None:
            meta = [m for m in meta if m['stem'] in split_stems]

        self.meta = meta
        print(f"[HeatmapDataset] {len(meta)} samples (aug={augment})")

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        m = self.meta[idx]
        stem = m['stem']

        img = cv2.imread(str(self.pseudo_dir / 'crops' / f"{stem}.jpg"))
        if img is None:
            raise FileNotFoundError(f"crop not found: {stem}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        heatmap = np.load(str(self.pseudo_dir / 'heatmaps' / f"{stem}.npy"))

        # 增强
        if self.augment:
            img, heatmap = self._augment(img, heatmap)

        # 转 tensor
        img_t  = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        img_t  = self._normalize(img_t)
        heat_t = torch.from_numpy(heatmap).float().unsqueeze(0)  # [1, H, W]

        return img_t, heat_t, stem

    def _normalize(self, t):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (t - mean) / std

    def _augment(self, img, heatmap):
        # 随机亮度/对比度
        if random.random() < 0.5:
            alpha = random.uniform(0.7, 1.3)
            beta  = random.randint(-20, 20)
            img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 随机高斯噪声
        if random.random() < 0.3:
            noise = np.random.randn(*img.shape).astype(np.float32) * 8.0
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 随机水平微小平移（±5%宽度）不影响 heatmap 太大
        if random.random() < 0.2:
            dx = int(img.shape[1] * random.uniform(-0.05, 0.05))
            M  = np.float32([[1, 0, dx], [0, 1, 0]])
            img     = cv2.warpAffine(img,     M, (img.shape[1], img.shape[0]))
            heatmap = cv2.warpAffine(heatmap, M, (heatmap.shape[1], heatmap.shape[0]))

        return img, heatmap


def collate_fn(batch):
    imgs, heats, stems = zip(*batch)
    return torch.stack(imgs), torch.stack(heats), list(stems)


# ─────────────────────────────────────────────────────────
# 6. 损失函数：Weighted MSE（正样本加权，解决正负不平衡）
# ─────────────────────────────────────────────────────────

def weighted_mse_loss(pred, target, pos_weight=10.0):
    """
    对 heatmap 峰值区域（target > 0.1）加权，避免背景主导梯度。
    pred, target: [B, 1, H, W]
    """
    weight = torch.ones_like(target)
    weight[target > 0.1] = pos_weight
    loss = (weight * (pred - target) ** 2).mean()
    return loss


# ─────────────────────────────────────────────────────────
# 7. 中心点提取：Otsu 阈值 + 连通域 + 质心
# ─────────────────────────────────────────────────────────

def extract_centers_from_heatmap(heatmap_np, min_area=20):
    """
    从预测 heatmap（[H, W] float32, [0,1]）中提取字符中心点。
    流程: Otsu 阈值化 → 连通域 → 质心排序（从左到右）
    返回: list of (cx, cy)，按 x 从小到大排序
    """
    heat_u8 = (heatmap_np * 255).clip(0, 255).astype(np.uint8)
    _, thresh = cv2.threshold(heat_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 形态学闭运算，连接断裂的峰
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)

    centers = []
    for i in range(1, num_labels):  # 跳过背景（label=0）
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        cx, cy = centroids[i]
        centers.append((cx, cy))

    # 按 x 从左到右排序
    centers.sort(key=lambda p: p[0])
    return centers


# ─────────────────────────────────────────────────────────
# 8. Algorithm 1：按中心点生成字符框
# ─────────────────────────────────────────────────────────

def algorithm1_char_boxes(centers, crop_h, crop_w, aspect=2.0/3.0):
    """
    论文 Algorithm 1 实现：
    已知读数区域高度 crop_h，根据中心点 t_i=(x_i, y_i) 生成字符框。
    h_i = 上下边界距离之和 ≈ crop_h
    W_i = 2/3 * h_i
    框宽也参考相邻中心点间距 l_i

    返回: list of dict {'x1','y1','x2','y2','cx','cy'}，按 cx 排序
    """
    if not centers:
        return []

    boxes = []
    n = len(centers)

    for i, (cx, cy) in enumerate(centers):
        # 字符高度 ≈ 读数区域高度（稍作余量）
        char_h = crop_h * 0.9
        char_w_base = char_h * aspect  # 2/3 * h

        # 用相邻中心点间距细化宽度
        if n == 1:
            char_w = min(char_w_base, crop_w * 0.9)
        else:
            dists = []
            if i > 0:
                dists.append(abs(centers[i][0] - centers[i-1][0]))
            if i < n - 1:
                dists.append(abs(centers[i+1][0] - centers[i][0]))
            l_i = min(dists) if dists else char_w_base
            char_w = min(char_w_base, l_i * 0.95)

        x1 = int(cx - char_w / 2)
        y1 = int(cy - char_h / 2)
        x2 = int(cx + char_w / 2)
        y2 = int(cy + char_h / 2)

        # clip
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(crop_w, x2); y2 = min(crop_h, y2)

        if x2 > x1 and y2 > y1:
            boxes.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                          'cx': cx,  'cy': cy})

    return boxes


# ─────────────────────────────────────────────────────────
# 9. 训练循环
# ─────────────────────────────────────────────────────────

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[HeatmapTrain] device={device}")

    pseudo_dir = Path(args.pseudo_dir)
    meta = json.load(open(pseudo_dir / 'meta.json', encoding='utf-8'))

    # train/val 按 stem 划分
    random.seed(2026)
    random.shuffle(meta)
    n_val  = max(1, int(0.1 * len(meta)))
    val_stems   = {m['stem'] for m in meta[:n_val]}
    train_stems = {m['stem'] for m in meta[n_val:]}

    train_ds = HeatmapDataset(pseudo_dir, split_stems=train_stems, augment=True)
    val_ds   = HeatmapDataset(pseudo_dir, split_stems=val_stems,   augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, collate_fn=collate_fn, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=4, shuffle=False,
                          num_workers=2, collate_fn=collate_fn)

    model = CharHeatmapNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        # ── 训练 ──
        model.train()
        total_loss = 0.0
        for step, (imgs, heats, _) in enumerate(train_dl):
            imgs  = imgs.to(device)
            heats = heats.to(device)

            pred = model(imgs)
            loss = weighted_mse_loss(pred, heats, pos_weight=10.0)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            if step % 20 == 0:
                print(f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_dl)} "
                      f"loss={loss.item():.6f}")

        scheduler.step()
        avg_loss = total_loss / len(train_dl)

        # ── 验证 ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, heats, _ in val_dl:
                imgs  = imgs.to(device)
                heats = heats.to(device)
                pred  = model(imgs)
                val_loss += weighted_mse_loss(pred, heats).item()
        val_loss /= len(val_dl)

        print(f"[Val] Epoch {epoch} train_loss={avg_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_dir / 'best.pth')
            print(f"  → New best val_loss={best_val_loss:.6f}, saved.")

        if epoch % 20 == 0:
            torch.save(model.state_dict(), ckpt_dir / f'epoch_{epoch}.pth')

    print(f"[HeatmapTrain Done] Best val_loss={best_val_loss:.6f}")


# ─────────────────────────────────────────────────────────
# 10. 推理（单张读数区域 crop）
# ─────────────────────────────────────────────────────────

def infer_single(model, crop_bgr, device, input_h=64, input_w=256):
    """
    对单张读数区域图（已校正）推理，返回:
    - heatmap_np: [H, W] float32
    - centers:    list of (cx, cy)，按 x 排序
    - char_boxes: list of dict {'x1','y1','x2','y2'}
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None, [], []

    crop_resized = cv2.resize(crop_bgr, (input_w, input_h))
    img_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = ((t - mean) / std).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        pred = model(t)  # [1, 1, H, W]

    heatmap_np = pred[0, 0].cpu().numpy()
    centers    = extract_centers_from_heatmap(heatmap_np)
    char_boxes = algorithm1_char_boxes(centers, input_h, input_w)

    return heatmap_np, centers, char_boxes


def infer_and_save(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = CharHeatmapNet(pretrained=False).to(device)
    state  = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)

    crop = cv2.imread(args.img_path)
    if crop is None:
        raise FileNotFoundError(args.img_path)

    heatmap, centers, boxes = infer_single(model, crop, device)
    if heatmap is None:
        print("[Infer] Empty result")
        return

    print(f"[Infer] Found {len(centers)} centers: {centers}")
    print(f"[Infer] Char boxes ({len(boxes)}):")
    for i, b in enumerate(boxes):
        print(f"  [{i}] x1={b['x1']} y1={b['y1']} x2={b['x2']} y2={b['y2']}")

    # 可视化
    vis_crop = cv2.resize(crop, (256, 64))
    # heatmap 叠加
    heat_u8  = (heatmap * 255).clip(0, 255).astype(np.uint8)
    heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    overlay  = cv2.addWeighted(vis_crop, 0.6, heat_col, 0.4, 0)
    # 画中心点
    for (cx, cy) in centers:
        cv2.circle(overlay, (int(cx), int(cy)), 3, (0, 255, 0), -1)
    # 画字符框
    for b in boxes:
        cv2.rectangle(overlay, (b['x1'], b['y1']), (b['x2'], b['y2']), (0, 255, 255), 1)

    out_path = Path(args.img_path).stem + '_heatmap.jpg'
    cv2.imwrite(out_path, overlay)
    print(f"[Infer] Saved: {out_path}")


# ─────────────────────────────────────────────────────────
# 11. 迭代更新伪标签（自训练，第 2/3 轮）
# ─────────────────────────────────────────────────────────

def iterate_pseudo_labels(args):
    """
    用已训练的 heatmap 模型重新预测中心点，
    更新 pseudo_dir/heatmaps/*.npy，然后可重新训练（提升质量）。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = CharHeatmapNet(pretrained=False).to(device)
    state  = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    pseudo_dir = Path(args.pseudo_dir)
    meta = json.load(open(pseudo_dir / 'meta.json', encoding='utf-8'))
    heat_dir   = pseudo_dir / 'heatmaps'
    INPUT_H, INPUT_W = 64, 256

    updated = 0
    with torch.no_grad():
        for m in meta:
            stem     = m['stem']
            crop_path = pseudo_dir / 'crops' / f"{stem}.jpg"
            crop = cv2.imread(str(crop_path))
            if crop is None:
                continue

            heatmap_pred, centers, _ = infer_single(model, crop, device, INPUT_H, INPUT_W)
            if heatmap_pred is None or len(centers) == 0:
                continue

            # 用预测中心点重新生成更精准的伪标签
            new_heatmap = make_gaussian_heatmap(INPUT_H, INPUT_W, centers, sigma=3.0)
            np.save(str(heat_dir / f"{stem}.npy"), new_heatmap)

            # 更新 meta 中的 centers
            m['centers'] = [(float(cx), float(cy)) for cx, cy in centers]
            updated += 1

    # 保存更新后的 meta
    with open(pseudo_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Iterate] Updated {updated}/{len(meta)} pseudo heatmaps.")
    print(f"[Iterate] Now retrain: python char_heatmap.py --mode train --pseudo_dir {pseudo_dir}")


# ─────────────────────────────────────────────────────────
# 12. 生成伪标签入口（包装 generate_pseudo_labels）
# ─────────────────────────────────────────────────────────

def gen_pseudo(args):
    data_dir   = Path(args.data_dir)
    ann_path   = data_dir / 'processed' / 'annotations.jsonl'
    img_dir    = data_dir / 'train_imgs'
    pseudo_dir = Path(args.pseudo_dir)
    generate_pseudo_labels(
        ann_path=ann_path,
        img_dir=img_dir,
        out_dir=pseudo_dir,
        input_h=64,
        input_w=256,
        sigma=4.0,
    )


# ─────────────────────────────────────────────────────────
# 13. 入口
# ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Char Center Heatmap Network')
    p.add_argument('--mode',       type=str, default='train',
                   choices=['gen_pseudo', 'train', 'infer', 'iterate'])
    p.add_argument('--data_dir',   type=str, default='data/')
    p.add_argument('--pseudo_dir', type=str, default='data/pseudo_heatmap/')
    p.add_argument('--img_path',   type=str, default='',   help='infer 模式下单图路径')
    p.add_argument('--ckpt',       type=str, default='weights/heatmap/best.pth')
    p.add_argument('--ckpt_dir',   type=str, default='weights/heatmap/')
    p.add_argument('--epochs',     type=int, default=100)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--lr',         type=float, default=1e-4)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'gen_pseudo':
        gen_pseudo(args)
    elif args.mode == 'train':
        train(args)
    elif args.mode == 'infer':
        infer_and_save(args)
    elif args.mode == 'iterate':
        iterate_pseudo_labels(args)
