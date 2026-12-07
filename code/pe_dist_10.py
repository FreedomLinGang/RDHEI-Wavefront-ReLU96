"""统计 10 幅标准图的预测误差分布，按 0,1,-1,2,-2,... 排序展示。"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter

import cv2
import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "code"))
from models import build_model
from train_eval import teacher_forcing_predict

IMG_DIR = r"D:\datasets\imgs"
CKPT = os.path.join(BASE, "ckpt", "relu96_full_c128.pth")
TEN = [
    "Airplane", "Baboon", "Barbara", "Boat", "Jetplane",
    "Lake", "Peppers", "Tiffany", "crowd", "man",
]
HW = 512 * 512


def find_image(stem: str):
    for f in os.listdir(IMG_DIR):
        if os.path.splitext(f)[0].lower() == stem.lower():
            return os.path.join(IMG_DIR, f)
    return None


def signed_errors(image, pred_u8):
    I = image.astype(np.float64)
    pe = pred_u8.astype(np.float64).copy()
    pe[0, 1:] = I[0, :-1]
    pe[1:, 0] = I[:-1, 0]
    pe[0, 0] = I[0, 0]
    return np.rint(I - pe).astype(np.int64)


def zigzag_keys(keys):
    def key_fn(e):
        if e == 0:
            return (0, 0)
        return (abs(e), 0 if e > 0 else 1)

    return sorted(keys, key=key_fn)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(block_type="relu", n_filters=96, n_layers=11).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model") or ck.get("state_dict") or ck)
    model.eval()
    print(f"[load] epoch={ck.get('epoch', '?')} device={device}", flush=True)

    all_counts = Counter()
    per_image = {}

    for stem in TEN:
        path = find_image(stem)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img.shape != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        pred = teacher_forcing_predict(model, img.astype(np.float32) / 255.0, device)
        pred_u8 = np.round(pred * 255.0).clip(0, 255).astype(np.uint8)
        err = signed_errors(img, pred_u8)
        c = Counter(err.ravel().tolist())
        per_image[stem] = c
        all_counts.update(c)
        head = ", ".join(f"{k}:{c[k]}" for k in zigzag_keys(c)[:7])
        print(
            f"[done] {stem:10s} unique={len(c):4d}  "
            f"AAE={np.mean(np.abs(err)):.4f}  head[{head}]",
            flush=True,
        )

    all_keys = zigzag_keys(all_counts.keys())
    out_dir = os.path.join(BASE, "results")
    os.makedirs(out_dir, exist_ok=True)

    # 完整 CSV：计数 + 占比
    wide_path = os.path.join(out_dir, "pe_dist_10_zigzag.csv")
    with open(wide_path, "w", newline="", encoding="utf-8") as fh:
        fields = ["error"]
        for stem in TEN:
            fields += [f"{stem}_count", f"{stem}_pct"]
        fields += ["ALL_count", "ALL_pct"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for e in all_keys:
            row = {"error": e}
            for stem in TEN:
                cnt = per_image[stem].get(e, 0)
                row[f"{stem}_count"] = cnt
                row[f"{stem}_pct"] = round(100.0 * cnt / HW, 6)
            row["ALL_count"] = all_counts[e]
            row["ALL_pct"] = round(100.0 * all_counts[e] / (HW * len(TEN)), 6)
            w.writerow(row)

    # 控制台：占比 %，展示到 |e|<=20
    print("\n===== 预测误差分布占比 %（顺序 0,1,-1,2,-2,...；|e|<=20）=====", flush=True)
    header = f"{'e':>5s}" + "".join(f"{s:>10s}" for s in TEN) + f"{'ALL':>10s}"
    print(header, flush=True)
    for e in all_keys:
        if abs(e) > 20:
            continue
        line = f"{e:5d}"
        for stem in TEN:
            p = 100.0 * per_image[stem].get(e, 0) / HW
            line += f"{p:10.4f}"
        p_all = 100.0 * all_counts[e] / (HW * len(TEN))
        line += f"{p_all:10.4f}"
        print(line, flush=True)

    # 同表：绝对计数
    print("\n===== 预测误差计数值（顺序 0,1,-1,2,-2,...；|e|<=20）=====", flush=True)
    print(header, flush=True)
    for e in all_keys:
        if abs(e) > 20:
            continue
        line = f"{e:5d}"
        for stem in TEN:
            line += f"{per_image[stem].get(e, 0):10d}"
        line += f"{all_counts[e]:10d}"
        print(line, flush=True)

    cum20 = sum(all_counts[e] for e in all_keys if abs(e) <= 20) / (HW * len(TEN)) * 100
    print(
        f"\ne=0 占比={100 * all_counts[0] / (HW * len(TEN)):.4f}%  "
        f"|e|<=20 累计={cum20:.4f}%  不同取值数={len(all_keys)}",
        flush=True,
    )
    print(f"[done] {wide_path}", flush=True)

    # 简要 md
    md_path = os.path.join(out_dir, "pe_dist_10_zigzag_head.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# 10图预测误差分布（0, 1, -1, 2, -2, ...）\n\n")
        fh.write("模型：ReLU-96 full c128，Teacher-Forcing；边界改写同论文。单位：占比 %。\n\n")
        fh.write("| e | " + " | ".join(TEN) + " | ALL |\n")
        fh.write("|---|" + "|".join(["---:"] * len(TEN)) + "|---:|\n")
        for e in all_keys:
            if abs(e) > 20:
                continue
            cells = [f"{100.0 * per_image[s].get(e, 0) / HW:.4f}" for s in TEN]
            p_all = 100.0 * all_counts[e] / (HW * len(TEN))
            fh.write(f"| {e} | " + " | ".join(cells) + f" | {p_all:.4f} |\n")
        fh.write(f"\n- e=0 占比 = {100 * all_counts[0] / (HW * len(TEN)):.4f}%\n")
        fh.write(f"- |e|≤20 累计占比 = {cum20:.4f}%\n")
        fh.write(f"- 完整 CSV：`pe_dist_10_zigzag.csv`\n")
    print(f"[done] {md_path}", flush=True)


if __name__ == "__main__":
    main()
