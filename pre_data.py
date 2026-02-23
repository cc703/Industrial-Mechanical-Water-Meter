import os, json, random, glob
from pathlib import Path

import cv2
import numpy as np

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def parse_label(txt_path):
    line = txt_path.read_text(encoding="utf-8").strip()
    parts = line.split()
    n = len(parts)

    if n < 9:
        raise ValueError(f"[LabelError] {txt_path} only {n} fields: {line}")

    coords = list(map(int, parts[:8]))
    poly = [[coords[0],coords[1]], [coords[2],coords[3]],
            [coords[4],coords[5]], [coords[6],coords[7]]]

    labels = parts[8:]   # 剩余全部是读数候选值
    v1 = labels[0]
    v2 = labels[-1]      # 取第一个和最后一个作为下界/上界

    return poly, v1, v2



def clip_poly(poly, w, h):
    out = []
    for x, y in poly:
        x = max(0, min(int(x), w - 1))
        y = max(0, min(int(y), h - 1))
        out.append([x, y])
    return out

def find_image(train_img_dir: Path, stem: str):
    for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"]:
        p = train_img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None

def main(project_root: str):
    root = Path(project_root)
    data_dir = root / "data"

    train_img_dir = data_dir / "train_imgs"
    train_gt_dir  = data_dir / "train_gts"

    out_dir = data_dir / "processed"
    split_dir = data_dir / "splits"
    vis_dir = data_dir / "outputs" / "vis_wmrr_samples"

    ensure_dir(out_dir)
    ensure_dir(split_dir)
    ensure_dir(vis_dir)

    label_files = sorted(train_gt_dir.glob("*.txt"))
    if not label_files:
        raise RuntimeError(f"No label txt found in: {train_gt_dir}")

    records = []
    missing_img = 0
    bad_img = 0

    for txt in label_files:
        stem = txt.stem  # e.g. train_994
        img_path = find_image(train_img_dir, stem)
        if img_path is None:
            missing_img += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            bad_img += 1
            continue
        h, w = img.shape[:2]

        poly, v1, v2 = parse_label(txt)
        poly = clip_poly(poly, w, h)

        records.append({
            "file_name": img_path.name,
            "polygon": poly,
            "v1": v1,
            "v2": v2
        })

    if not records:
        raise RuntimeError("Parsed 0 samples. Please check dataset folders.")

    # 1) 写 annotations.jsonl
    ann_path = out_dir / "annotations.jsonl"
    with open(ann_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2) train/val split (900/100 近似，按10%)
    random.seed(2026)
    random.shuffle(records)
    n = len(records)
    n_val = max(1, int(0.1 * n))
    val = records[:n_val]
    trn = records[n_val:]

    (split_dir / "train.txt").write_text("\n".join([x["file_name"] for x in trn]) + "\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("\n".join([x["file_name"] for x in val]) + "\n", encoding="utf-8")

    # 3) 可视化抽检（50张）
    sample = records[:50] if len(records) >= 50 else records
    for r in sample:
        img_path = train_img_dir / r["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        pts = np.array(r["polygon"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        cv2.putText(img, f'{r["v1"]} | {r["v2"]}', (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imwrite(str(vis_dir / r["file_name"]), img)

    print("========== DONE ==========")
    print(f"Parsed samples : {len(records)}")
    print(f"Missing images : {missing_img}")
    print(f"Bad images     : {bad_img}")
    print(f"Annotations    : {ann_path}")
    print(f"Split train    : {split_dir / 'train.txt'} ({len(trn)})")
    print(f"Split val      : {split_dir / 'val.txt'} ({len(val)})")
    print(f"Vis samples    : {vis_dir}")

if __name__ == "__main__":

    main(project_root=r"D:\桌面\GDUT\项目\工业")
