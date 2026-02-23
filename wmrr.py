"""
Model 1: WMRR 读数区域检测器
架构: VGG16 + FPN + 旋转框回归
输出: 旋转矩形框 (cx, cy, w, h, theta) + 置信度
Loss: 分类 OHEM + BCE，回归 Smooth L1
NMS: Position-aware NMS

使用方式:
  训练: python wmrr_detector.py --mode train --data_dir data/ --epochs 200
  推理: python wmrr_detector.py --mode infer --img_path test.jpg --ckpt weights/best.pth
  评估: python wmrr_detector.py --mode eval --data_dir data/ --ckpt weights/best.pth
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
# 1. VGG16 Backbone
# ─────────────────────────────────────────────────────────

class VGG16Backbone(nn.Module):
    """
    VGG16 前三个 stage 提取多尺度特征（C3/C4/C5）。
    C3: stride 8,  C4: stride 16,  C5: stride 32
    """
    def __init__(self, pretrained=True):
        super().__init__()
        vgg = models.vgg16(pretrained=pretrained)
        feats = vgg.features

        # stage1+2: 到第一个 maxpool 前  → stride 4
        # stage3:   到第二个 maxpool 前  → stride 8  (C3)
        # stage4:   到第三个 maxpool 前  → stride 16 (C4)
        # stage5:   到第四个 maxpool 前  → stride 32 (C5)
        self.stage1 = feats[:5]    # conv1_1 ~ maxpool1
        self.stage2 = feats[5:10]  # conv2_1 ~ maxpool2
        self.stage3 = feats[10:17] # conv3_1 ~ maxpool3  → C3 (256 ch)
        self.stage4 = feats[17:24] # conv4_1 ~ maxpool4  → C4 (512 ch)
        self.stage5 = feats[24:31] # conv5_1 ~ maxpool5  → C5 (512 ch)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        c3 = self.stage3(x)   # 256
        c4 = self.stage4(c3)  # 512
        c5 = self.stage5(c4)  # 512
        return c3, c4, c5


# ─────────────────────────────────────────────────────────
# 2. FPN Neck
# ─────────────────────────────────────────────────────────

class FPN(nn.Module):
    """
    Feature Pyramid Network.
    输入: C3 (256), C4 (512), C5 (512)
    输出: P3, P4, P5 各 256 通道
    """
    def __init__(self, in_channels=(256, 512, 512), out_channels=256):
        super().__init__()
        self.lat3 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.lat4 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.lat5 = nn.Conv2d(in_channels[2], out_channels, 1)

        self.out3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c3, c4, c5):
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest')

        p3 = self.out3(p3)
        p4 = self.out4(p4)
        p5 = self.out5(p5)
        return p3, p4, p5


# ─────────────────────────────────────────────────────────
# 3. Detection Head（分类 + 旋转框回归）
# ─────────────────────────────────────────────────────────

class RotatedHead(nn.Module):
    """
    对每个 FPN 尺度输出:
      cls_score: [B, 1, H, W]   前景概率（sigmoid）
      bbox_pred: [B, 5, H, W]   (dx, dy, dw, dh, dθ) 相对于 anchor 的偏移
    """
    def __init__(self, in_channels=256, num_convs=4):
        super().__init__()
        cls_layers, reg_layers = [], []
        for _ in range(num_convs):
            cls_layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
            reg_layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.cls_tower = nn.Sequential(*cls_layers)
        self.reg_tower = nn.Sequential(*reg_layers)
        self.cls_out   = nn.Conv2d(in_channels, 1, 1)
        self.reg_out   = nn.Conv2d(in_channels, 5, 1)  # (dx, dy, dw, dh, dtheta)

        # 初始化：分类头 bias 让初始正样本概率 ≈ 0.01
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_out.bias, bias_value)
        nn.init.normal_(self.reg_out.weight, std=0.01)
        nn.init.constant_(self.reg_out.bias, 0)

    def forward(self, feat):
        cls_score = self.cls_out(self.cls_tower(feat))   # [B, 1, H, W]
        bbox_pred = self.reg_out(self.reg_tower(feat))   # [B, 5, H, W]
        return cls_score, bbox_pred


# ─────────────────────────────────────────────────────────
# 4. Anchor 生成
# ─────────────────────────────────────────────────────────

def generate_anchors(feat_h, feat_w, stride, base_size=64):
    """
    每个位置生成 1 个 anchor（宽高比 3:1，适配水表读数条带）。
    返回: Tensor [feat_h*feat_w, 5]  格式 (cx, cy, w, h, theta_deg)
    """
    anchors = []
    for iy in range(feat_h):
        for ix in range(feat_w):
            cx = (ix + 0.5) * stride
            cy = (iy + 0.5) * stride
            w = base_size * 3.0   # 宽高比 3:1 对应水表读数长条形
            h = base_size * 1.0
            theta = 0.0
            anchors.append([cx, cy, w, h, theta])
    return torch.tensor(anchors, dtype=torch.float32)


# ─────────────────────────────────────────────────────────
# 5. 旋转框 IoU（近似，用于 anchor 分配）
# ─────────────────────────────────────────────────────────

def rotated_iou_approx(boxes1, boxes2):
    """
    简化版旋转 IoU（用轴对齐外接矩形近似）。
    boxes: [N, 5] (cx, cy, w, h, theta_deg)
    返回 IoU 矩阵 [N, M]
    """
    def to_aabb(b):
        cx, cy, w, h, t = b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4]
        rad = t * math.pi / 180.0
        cos_t = torch.abs(torch.cos(rad))
        sin_t = torch.abs(torch.sin(rad))
        aw = w * cos_t + h * sin_t
        ah = w * sin_t + h * cos_t
        x1 = cx - aw / 2
        y1 = cy - ah / 2
        x2 = cx + aw / 2
        y2 = cy + ah / 2
        return x1, y1, x2, y2

    x1a, y1a, x2a, y2a = to_aabb(boxes1)  # [N]
    x1b, y1b, x2b, y2b = to_aabb(boxes2)  # [M]

    # broadcast
    x1a = x1a[:, None]; y1a = y1a[:, None]; x2a = x2a[:, None]; y2a = y2a[:, None]
    x1b = x1b[None, :]; y1b = y1b[None, :]; x2b = x2b[None, :]; y2b = y2b[None, :]

    inter_x1 = torch.max(x1a, x1b)
    inter_y1 = torch.max(y1a, y1b)
    inter_x2 = torch.min(x2a, x2b)
    inter_y2 = torch.min(y2a, y2b)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h

    area_a = (x2a - x1a) * (y2a - y1a)
    area_b = (x2b - x1b) * (y2b - y1b)
    union  = area_a + area_b - inter + 1e-6
    return inter / union   # [N, M]


# ─────────────────────────────────────────────────────────
# 6. Loss 函数
# ─────────────────────────────────────────────────────────

def ohem_bce_loss(cls_pred, cls_target, neg_pos_ratio=3):
    """
    OHEM：在负样本中只取 loss 最高的 neg_pos_ratio * n_pos 个。
    cls_pred:   [N]  logits
    cls_target: [N]  0/1
    """
    loss_all = F.binary_cross_entropy_with_logits(cls_pred, cls_target, reduction='none')

    pos_idx = cls_target > 0
    neg_idx = cls_target == 0

    n_pos = pos_idx.sum().item()
    if n_pos == 0:
        # 纯负样本图：只取前 256 个最难负样本
        n_neg = min(256, neg_idx.sum().item())
    else:
        n_neg = min(neg_pos_ratio * n_pos, neg_idx.sum().item())

    neg_losses = loss_all[neg_idx]
    if n_neg > 0 and len(neg_losses) > n_neg:
        _, topk_idx = neg_losses.topk(int(n_neg))
        neg_loss = neg_losses[topk_idx].mean()
    elif len(neg_losses) > 0:
        neg_loss = neg_losses.mean()
    else:
        neg_loss = loss_all.new_tensor(0.0)

    pos_loss = loss_all[pos_idx].mean() if n_pos > 0 else loss_all.new_tensor(0.0)
    return pos_loss + neg_loss


def smooth_l1_loss(pred, target, beta=1.0 / 9.0):
    """Smooth L1，仅在正样本上计算。"""
    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)
    return loss.mean()


# ─────────────────────────────────────────────────────────
# 7. 完整检测模型
# ─────────────────────────────────────────────────────────

class WMRRDetector(nn.Module):
    """
    WMRR 旋转框检测器。
    推理时返回 List[Tensor[M, 6]]，每张图 M 个预测，格式 (cx, cy, w, h, theta, score)。
    训练时调用 compute_loss() 计算总损失。
    """
    STRIDES = [8, 16, 32]
    BASE_SIZES = [32, 64, 128]

    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = VGG16Backbone(pretrained=pretrained)
        self.fpn = FPN()
        self.head = RotatedHead()

    def forward(self, images):
        """images: [B, 3, H, W]"""
        c3, c4, c5 = self.backbone(images)
        p3, p4, p5 = self.fpn(c3, c4, c5)

        preds = []
        for feat in [p3, p4, p5]:
            cls_s, bbox_p = self.head(feat)
            preds.append((cls_s, bbox_p))
        return preds  # list of (cls_score, bbox_pred) per level

    def compute_loss(self, preds, gt_boxes_list, img_h, img_w):
        """
        preds: list of (cls_score [B,1,H,W], bbox_pred [B,5,H,W]) per level
        gt_boxes_list: List[Tensor[Ni, 5]] 每张图的 GT 旋转框 (cx,cy,w,h,theta)
        """
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        total_reg_count = 0

        for level_idx, (stride, base_size) in enumerate(zip(self.STRIDES, self.BASE_SIZES)):
            cls_score, bbox_pred = preds[level_idx]  # [B,1,H,W] / [B,5,H,W]
            B, _, feat_h, feat_w = cls_score.shape

            # 生成 anchor
            anchors = generate_anchors(feat_h, feat_w, stride, base_size).to(cls_score.device)
            # anchors: [Na, 5]

            for b in range(B):
                cls_b = cls_score[b, 0].reshape(-1)       # [Na]
                reg_b = bbox_pred[b].permute(1, 2, 0).reshape(-1, 5)  # [Na, 5]

                gt = gt_boxes_list[b].to(cls_score.device)  # [Ng, 5]

                if gt.shape[0] == 0:
                    # 无 GT：全负样本
                    cls_target = torch.zeros_like(cls_b)
                    total_cls_loss += ohem_bce_loss(cls_b, cls_target)
                    continue

                iou_mat = rotated_iou_approx(anchors, gt)  # [Na, Ng]
                max_iou, best_gt = iou_mat.max(dim=1)      # [Na]

                cls_target = torch.zeros(len(anchors), device=cls_score.device)
                pos_mask = max_iou >= 0.5
                neg_mask = max_iou < 0.4
                cls_target[pos_mask] = 1.0

                # 回归目标（仅正样本）
                if pos_mask.sum() > 0:
                    assigned_gt = gt[best_gt[pos_mask]]    # [Np, 5]
                    anch_pos    = anchors[pos_mask]         # [Np, 5]

                    # 编码偏移
                    reg_target = encode_boxes(anch_pos, assigned_gt)
                    reg_pred   = reg_b[pos_mask]
                    total_reg_loss += smooth_l1_loss(reg_pred, reg_target)
                    total_reg_count += 1

                total_cls_loss += ohem_bce_loss(cls_b, cls_target)

        reg_loss = (total_reg_loss / total_reg_count) if total_reg_count > 0 else cls_score.new_tensor(0.0)
        return total_cls_loss + reg_loss, total_cls_loss, reg_loss


def encode_boxes(anchors, gt):
    """将 GT 框编码为相对 anchor 的偏移。"""
    eps = 1e-6
    dx = (gt[:, 0] - anchors[:, 0]) / (anchors[:, 2] + eps)
    dy = (gt[:, 1] - anchors[:, 1]) / (anchors[:, 3] + eps)
    dw = torch.log((gt[:, 2] + eps) / (anchors[:, 2] + eps))
    dh = torch.log((gt[:, 3] + eps) / (anchors[:, 3] + eps))
    dt = gt[:, 4] - anchors[:, 4]
    return torch.stack([dx, dy, dw, dh, dt], dim=1)


def decode_boxes(anchors, deltas):
    """解码偏移为绝对坐标旋转框。"""
    cx = deltas[:, 0] * anchors[:, 2] + anchors[:, 0]
    cy = deltas[:, 1] * anchors[:, 3] + anchors[:, 1]
    w  = torch.exp(deltas[:, 2].clamp(max=4.0)) * anchors[:, 2]
    h  = torch.exp(deltas[:, 3].clamp(max=4.0)) * anchors[:, 3]
    t  = deltas[:, 4] + anchors[:, 4]
    return torch.stack([cx, cy, w, h, t], dim=1)


# ─────────────────────────────────────────────────────────
# 8. Position-aware NMS
# ─────────────────────────────────────────────────────────

def position_aware_nms(boxes, scores, iou_thresh=0.3):
    """
    Position-aware NMS：在普通 IoU NMS 基础上，
    按置信度排序后执行贪心抑制（针对旋转框用近似 IoU）。
    boxes:  [N, 5]  (cx, cy, w, h, theta)
    scores: [N]     置信度
    返回保留框的索引
    """
    if len(boxes) == 0:
        return []
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = rotated_iou_approx(boxes[i:i+1], boxes[rest]).squeeze(0)
        order = rest[ious < iou_thresh]
    return keep


# ─────────────────────────────────────────────────────────
# 9. 推理后处理
# ─────────────────────────────────────────────────────────

def postprocess(preds, img_h, img_w,
                strides=(8, 16, 32), base_sizes=(32, 64, 128),
                score_thresh=0.5, nms_thresh=0.3):
    """
    将模型多尺度输出解码为最终旋转框列表。
    返回 Tensor [M, 6] (cx, cy, w, h, theta, score)，已做 NMS。
    """
    device = preds[0][0].device
    all_boxes, all_scores = [], []

    for level_idx, (stride, base_size) in enumerate(zip(strides, base_sizes)):
        cls_score, bbox_pred = preds[level_idx]  # 假设 batch=1
        _, _, feat_h, feat_w = cls_score.shape

        scores = cls_score[0, 0].sigmoid().reshape(-1)
        deltas = bbox_pred[0].permute(1, 2, 0).reshape(-1, 5)

        anchors = generate_anchors(feat_h, feat_w, stride, base_size).to(device)
        boxes   = decode_boxes(anchors, deltas)

        mask = scores > score_thresh
        all_boxes.append(boxes[mask])
        all_scores.append(scores[mask])

    if not all_boxes:
        return torch.empty(0, 6, device=device)

    all_boxes  = torch.cat(all_boxes, dim=0)
    all_scores = torch.cat(all_scores, dim=0)

    # 裁剪到图像范围
    all_boxes[:, 0].clamp_(0, img_w)
    all_boxes[:, 1].clamp_(0, img_h)

    keep = position_aware_nms(all_boxes, all_scores, nms_thresh)
    if not keep:
        return torch.empty(0, 6, device=device)

    keep_boxes  = all_boxes[keep]
    keep_scores = all_scores[keep].unsqueeze(1)
    return torch.cat([keep_boxes, keep_scores], dim=1)


# ─────────────────────────────────────────────────────────
# 10. Dataset
# ─────────────────────────────────────────────────────────

def polygon_to_rotated_box(poly):
    """
    将四点 polygon [[x1,y1],...,[x4,y4]] 转换为旋转框 (cx, cy, w, h, theta_deg)。
    使用 minAreaRect。
    """
    pts = np.array(poly, dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    cx, cy = rect[0]
    w, h   = rect[1]
    theta  = rect[2]  # [-90, 0) 范围
    # 统一：w >= h，theta 在 (-90, 0]
    if w < h:
        w, h = h, w
        theta += 90
    if theta == 0:
        theta = -0.0
    return np.array([cx, cy, w, h, theta], dtype=np.float32)


class WMRRDataset(Dataset):
    """
    读取 data/processed/annotations.jsonl 和对应图片。
    每个样本返回 (image_tensor, gt_boxes_tensor, meta)。
    """
    IMG_SIZE = 640  # 输入分辨率

    def __init__(self, ann_path, img_dir, split_file=None, augment=True):
        self.img_dir = Path(img_dir)
        self.augment = augment

        with open(ann_path, encoding='utf-8') as f:
            records = [json.loads(l) for l in f]

        if split_file is not None:
            allowed = set(Path(split_file).read_text(encoding='utf-8').strip().split('\n'))
            records = [r for r in records if r['file_name'] in allowed]

        self.records = records
        print(f"[Dataset] {len(records)} samples loaded (aug={augment})")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img_path = self.img_dir / r['file_name']
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # GT 旋转框
        poly = r['polygon']
        rbox = polygon_to_rotated_box(poly)  # [5]

        orig_h, orig_w = img.shape[:2]

        # 数据增强
        if self.augment:
            img, rbox = self._augment(img, rbox)

        # Resize + normalize
        img, scale_x, scale_y = self._resize(img, self.IMG_SIZE, self.IMG_SIZE)
        rbox[0] *= scale_x  # cx
        rbox[1] *= scale_y  # cy
        rbox[2] *= scale_x  # w
        rbox[3] *= scale_y  # h
        # theta 不变

        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        img_tensor = self._normalize(img_tensor)

        gt = torch.tensor(rbox, dtype=torch.float32).unsqueeze(0)  # [1, 5]

        meta = {'file_name': r['file_name'], 'orig_h': orig_h, 'orig_w': orig_w}
        return img_tensor, gt, meta

    def _resize(self, img, target_h, target_w):
        h, w = img.shape[:2]
        img = cv2.resize(img, (target_w, target_h))
        return img, target_w / w, target_h / h

    def _normalize(self, t):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (t - mean) / std

    def _augment(self, img, rbox):
        # 随机水平翻转
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            rbox[0] = w - rbox[0]
            rbox[4] = -rbox[4]  # 角度取反

        # 随机亮度/对比度
        if random.random() < 0.5:
            alpha = random.uniform(0.8, 1.2)
            beta  = random.randint(-30, 30)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return img, rbox


def collate_fn(batch):
    imgs, gts, metas = zip(*batch)
    imgs = torch.stack(imgs)
    return imgs, list(gts), list(metas)


# ─────────────────────────────────────────────────────────
# 11. 评估（P / R / F）
# ─────────────────────────────────────────────────────────

def compute_prf(pred_boxes_list, gt_boxes_list, iou_thresh=0.5):
    """
    pred_boxes_list: List[Tensor[M, 5] or empty]
    gt_boxes_list:   List[Tensor[N, 5]]
    返回 precision, recall, f1
    """
    tp = fp = fn = 0
    for preds, gts in zip(pred_boxes_list, gt_boxes_list):
        if gts is None or gts.shape[0] == 0:
            fp += preds.shape[0] if preds is not None else 0
            continue
        if preds is None or preds.shape[0] == 0:
            fn += gts.shape[0]
            continue

        iou = rotated_iou_approx(preds[:, :5], gts)  # [M, N]
        matched_gt = set()
        for i in range(preds.shape[0]):
            best_j = iou[i].argmax().item()
            if iou[i, best_j].item() >= iou_thresh and best_j not in matched_gt:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1
        fn += gts.shape[0] - len(matched_gt)

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


# ─────────────────────────────────────────────────────────
# 12. 训练循环
# ─────────────────────────────────────────────────────────

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] device={device}")

    data_dir = Path(args.data_dir)
    ann_path = data_dir / 'processed' / 'annotations.jsonl'
    train_split = data_dir / 'splits' / 'train.txt'
    val_split   = data_dir / 'splits' / 'val.txt'
    img_dir     = data_dir / 'train_imgs'
    ckpt_dir    = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = WMRRDataset(ann_path, img_dir, train_split, augment=True)
    val_ds   = WMRRDataset(ann_path, img_dir, val_split,   augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, collate_fn=collate_fn, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                          num_workers=2, collate_fn=collate_fn)

    model = WMRRDetector(pretrained=True).to(device)

    # SGD，论文设置：lr=0.01，每 50 epoch 衰减 0.0001
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)

    best_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for step, (imgs, gts, _) in enumerate(train_dl):
            imgs = imgs.to(device)
            gts  = [g.to(device) for g in gts]

            preds = model(imgs)
            loss, cls_l, reg_l = model.compute_loss(preds, gts, imgs.shape[2], imgs.shape[3])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            optimizer.step()

            total_loss += loss.item()

            if step % 20 == 0:
                print(f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_dl)} "
                      f"loss={loss.item():.4f} cls={cls_l.item():.4f} reg={reg_l.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(train_dl)

        # ── 验证 ──
        if epoch % args.eval_every == 0:
            model.eval()
            pred_list, gt_list = [], []
            with torch.no_grad():
                for imgs, gts, metas in val_dl:
                    imgs = imgs.to(device)
                    preds = model(imgs)
                    det = postprocess(preds, imgs.shape[2], imgs.shape[3])
                    pred_list.append(det.cpu() if len(det) > 0 else torch.empty(0, 6))
                    gt_list.append(gts[0])

            p, r, f1 = compute_prf(pred_list, gt_list)
            print(f"[Val] Epoch {epoch} loss={avg_loss:.4f} P={p:.4f} R={r:.4f} F1={f1:.4f}")

            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), ckpt_dir / 'best.pth')
                print(f"  → New best F1={best_f1:.4f}, saved.")

        # 定期保存
        if epoch % 50 == 0:
            torch.save(model.state_dict(), ckpt_dir / f'epoch_{epoch}.pth')

    print(f"[Train Done] Best Val F1={best_f1:.4f}")


# ─────────────────────────────────────────────────────────
# 13. 推理（单张图）
# ─────────────────────────────────────────────────────────

def infer_single(model, img_path, device, score_thresh=0.5):
    """
    对单张图推理，返回 (cx, cy, w, h, theta, score) 列表，坐标已映射回原始尺寸。
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(img_path)
    orig_h, orig_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, (640, 640))

    t = torch.from_numpy(img_res).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = (t - mean) / std
    t = t.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        preds = model(t)
    dets = postprocess(preds, 640, 640, score_thresh=score_thresh)

    if dets.shape[0] == 0:
        return []

    # 映射回原始坐标
    dets = dets.cpu().numpy()
    dets[:, 0] *= orig_w / 640
    dets[:, 1] *= orig_h / 640
    dets[:, 2] *= orig_w / 640
    dets[:, 3] *= orig_h / 640

    results = []
    for d in dets:
        results.append({
            'cx': float(d[0]), 'cy': float(d[1]),
            'w':  float(d[2]), 'h':  float(d[3]),
            'theta': float(d[4]),
            'score': float(d[5])
        })
    return results


def crop_wmrr(img_bgr, box, scale_r=0.4):
    """
    根据旋转框裁剪并校正读数区域（WMRDR）。
    box: dict with cx, cy, w, h, theta
    scale_r=0.4 对应论文 WMRDR 缩放比率
    返回: 校正后的水平图块
    """
    cx, cy, w, h, theta = box['cx'], box['cy'], box['w'], box['h'], box['theta']

    # 缩放（内缩 r=0.4）
    new_w = w * (1 - scale_r)
    new_h = h * (1 - scale_r)

    # 旋转校正矩阵
    M = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    rotated = cv2.warpAffine(img_bgr, M, (img_bgr.shape[1], img_bgr.shape[0]))

    x1 = int(cx - new_w / 2)
    y1 = int(cy - new_h / 2)
    x2 = int(cx + new_w / 2)
    y2 = int(cy + new_h / 2)

    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img_bgr.shape[1], x2)
    y2 = min(img_bgr.shape[0], y2)

    crop = rotated[y1:y2, x1:x2]
    return crop


def infer_and_save(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WMRRDetector(pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)

    results = infer_single(model, args.img_path, device)
    print(f"[Infer] Detected {len(results)} box(es):")
    for r in results:
        print(f"  cx={r['cx']:.1f} cy={r['cy']:.1f} w={r['w']:.1f} h={r['h']:.1f} "
              f"theta={r['theta']:.1f}° score={r['score']:.3f}")

    # 可视化
    img = cv2.imread(args.img_path)
    for r in results:
        rect = ((r['cx'], r['cy']), (r['w'], r['h']), r['theta'])
        box  = cv2.boxPoints(rect).astype(int)
        cv2.drawContours(img, [box], -1, (0, 255, 0), 2)
        cv2.putText(img, f"{r['score']:.2f}", (int(r['cx']), int(r['cy'])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    out_path = Path(args.img_path).stem + '_det.jpg'
    cv2.imwrite(out_path, img)
    print(f"[Infer] Saved visualization: {out_path}")


# ─────────────────────────────────────────────────────────
# 14. 评估模式（验证集 P/R/F）
# ─────────────────────────────────────────────────────────

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WMRRDetector(pretrained=False).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    data_dir = Path(args.data_dir)
    ann_path    = data_dir / 'processed' / 'annotations.jsonl'
    val_split   = data_dir / 'splits' / 'val.txt'
    img_dir     = data_dir / 'train_imgs'

    val_ds = WMRRDataset(ann_path, img_dir, val_split, augment=False)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    pred_list, gt_list = [], []
    import time
    t0 = time.time()
    with torch.no_grad():
        for imgs, gts, _ in val_dl:
            imgs = imgs.to(device)
            preds = model(imgs)
            det = postprocess(preds, imgs.shape[2], imgs.shape[3])
            pred_list.append(det.cpu())
            gt_list.append(gts[0])
    elapsed = time.time() - t0

    p, r, f1 = compute_prf(pred_list, gt_list)
    fps = len(val_ds) / elapsed
    print(f"[Eval] P={p*100:.2f}%  R={r*100:.2f}%  F1={f1*100:.2f}%  FPS={fps:.1f}")


# ─────────────────────────────────────────────────────────
# 15. 入口
# ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='WMRR Rotated Detector')
    p.add_argument('--mode',       type=str, default='train', choices=['train', 'infer', 'eval'])
    p.add_argument('--data_dir',   type=str, default='data/')
    p.add_argument('--img_path',   type=str, default='',     help='infer 模式下的单图路径')
    p.add_argument('--ckpt',       type=str, default='weights/wmrr/best.pth')
    p.add_argument('--ckpt_dir',   type=str, default='weights/wmrr')
    p.add_argument('--epochs',     type=int, default=200)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--lr',         type=float, default=0.01)
    p.add_argument('--eval_every', type=int, default=10,  help='每几 epoch 评估一次')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'train':
        train(args)
    elif args.mode == 'infer':
        infer_and_save(args)
    elif args.mode == 'eval':
        evaluate(args)
