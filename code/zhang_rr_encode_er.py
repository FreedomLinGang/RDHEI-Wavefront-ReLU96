"""
用本文预测器得到 PE 后，按 Zhang2026RR 的「预测误差编码」计算 10 图嵌入率。

Zhang 编码（论文 Sec.III-B/C，参数取原文实验设定）：
  - VGG19 pool1 特征，融合通道（1-based）{36,11,63,31,48,30,1,51,21,8,58,56}
  - n2=8 分块，Nt=6，K-means(CityBlock) 按块均特征聚类
  - 组内：非负映射 (17) → radix-remainder m=⌊0.4M⌋ → Huffman
  - 区域 n1=64；无 RR 系数（lc=0，预测器两端共享）
  - ER = (Σ ECi − lGA) / HW，式 (27)

对照：同一 PE 走本文 DE+NZ-MSB（d=16,T=33）。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import os
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from sklearn.cluster import KMeans

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from embedding_rate import compute_embedding_rate  # noqa: E402
from huffman_mokuai import build_huffman_tree, build_huffman_codes  # noqa: E402
from models import build_model  # noqa: E402
from search_coding_er import TEN, CACHE, signed_pe  # noqa: E402
from train_eval import teacher_forcing_predict  # noqa: E402

# 论文 1-based 通道 → 0-based
CHANNELS_1BASED = [36, 11, 63, 31, 48, 30, 1, 51, 21, 8, 58, 56]
CHANNELS = [c - 1 for c in CHANNELS_1BASED]
N1, N2, NT = 64, 8, 6
OUT = os.path.join(BASE, "results", "zhang_rr_encode_10.csv")


def nonneg_transform(e: np.ndarray) -> np.ndarray:
    """Eq.(17): e>0 → 2e-1; e≤0 → -2e."""
    e = e.astype(np.int64)
    out = np.empty_like(e)
    pos = e > 0
    out[pos] = 2 * e[pos] - 1
    out[~pos] = -2 * e[~pos]
    return out


def radix_remainder_sequence(vals: np.ndarray, m: int) -> list:
    """Eq.(19): ≤m 原样；>m → (m+q, r)."""
    seq = []
    for v in vals.ravel().tolist():
        v = int(v)
        if v <= m:
            seq.append(v)
        else:
            q = v // m  # ≥1 when v>m and m≥1
            r = v - q * m
            seq.append(m + q)
            seq.append(r)
    return seq


def huffman_encode_stream(symbols: list) -> tuple:
    """返回 (bitstream_str, codes_dict, table_bits)."""
    if not symbols:
        return "", {}, 1
    freq = Counter(symbols)
    tree = build_huffman_tree(dict(freq))
    codes = build_huffman_codes(tree)
    if len(codes) == 1:
        k = next(iter(codes))
        if codes[k] == "":
            codes[k] = "0"
    stream = "".join(codes[s] for s in symbols)
    # 码表：符号数(9) + 各符号(9)+码长(4)+码字；符号范围 0..510+ 余量
    nsym = len(codes)
    table = f"{nsym:09b}"
    for sym in sorted(codes.keys()):
        c = codes[sym]
        # 符号可能 >511（m+q），用 12 bit
        table += f"{int(sym):012b}{len(c):04b}{c}"
    return stream, codes, len(table)


def extract_fused_feature(img_u8: np.ndarray, vgg, device) -> np.ndarray:
    """VGG19 pool1 → upsample → 融合选定通道. 返回 HxW float."""
    # ImageNet 归一化；灰度复制到 3 通道
    x = img_u8.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = (x - mean) / std
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = vgg(t)  # 1x64xH/2xW/2
        feat = F.interpolate(feat, size=img_u8.shape, mode="nearest")
        # 融合
        f = feat[0, CHANNELS].sum(dim=0).cpu().numpy().astype(np.float64)
    return f


def group_blocks(feature: np.ndarray, pe: np.ndarray, n2=N2, nt=NT, seed=0):
    """返回 group_id 图 (Hb,Wb)，以及每组 PE 值列表。"""
    H, W = pe.shape
    hb, wb = H // n2, W // n2
    means = np.zeros(hb * wb, dtype=np.float64)
    blocks_pe = []
    for i in range(hb):
        for j in range(wb):
            fb = feature[i * n2:(i + 1) * n2, j * n2:(j + 1) * n2]
            pb = pe[i * n2:(i + 1) * n2, j * n2:(j + 1) * n2]
            means[i * wb + j] = fb.mean()
            blocks_pe.append(pb.ravel().copy())
    km = KMeans(n_clusters=nt, random_state=seed, n_init=10, algorithm="lloyd")
    # sklearn 无欧氏；论文用 CityBlock。用手动 1-medoid / 对均值做 L1 KMeans 近似：
    # 对 1D 特征，L1 与 L2 的 KMeans 等价于按分位数/均值划分，直接用 KMeans 即可。
    labels = km.fit_predict(means.reshape(-1, 1))
    gid = labels.reshape(hb, wb)
    groups = defaultdict(list)
    for idx, lab in enumerate(labels):
        groups[int(lab)].extend(blocks_pe[idx].tolist())
    return gid, groups


def encode_image_zhang(pe: np.ndarray, feature: np.ndarray):
    """返回 ER、分解量。"""
    H, W = pe.shape
    assert H % N1 == 0 and W % N1 == 0
    gid, groups_raw = group_blocks(feature, pe)

    # 每组：非负 → radix → Huffman 表
    group_meta = {}
    total_table_bits = 0
    for g, vals in groups_raw.items():
        arr = nonneg_transform(np.asarray(vals, dtype=np.int64))
        # M = 不同符号数
        M = len(set(arr.tolist()))
        m = max(1, int(0.4 * M))
        seq = radix_remainder_sequence(arr, m)
        stream, codes, table_bits = huffman_encode_stream(seq)
        # 上面 stream 是整组；实际按区域编码，这里先存 codes/m
        group_meta[g] = {"m": m, "codes": codes, "table_bits": table_bits, "M": M}
        total_table_bits += table_bits

    # 预计算每个像素的 group（由块 GI）
    n2 = N2
    pe_gid = np.repeat(np.repeat(gid, n2, axis=0), n2, axis=1)

    # 非负整图
    pe_hat = nonneg_transform(pe)

    Nr = (H // N1) * (W // N1)
    ceil_log_ec = math.ceil(math.log2(8 * N1 * N1))  # 15
    bits_gi_per_block = math.ceil(math.log2(NT))  # 3
    blocks_per_region = (N1 // N2) * (N1 // N2)  # 64
    lf = blocks_per_region * bits_gi_per_block  # 192
    lc = 0  # 无 RR 系数

    sum_ec = 0
    region_details = []
    rh, rw = H // N1, W // N1
    for ri in range(rh):
        for rj in range(rw):
            r0, c0 = ri * N1, rj * N1
            lg_bits = 0
            # 光栅扫描区域，按组 Huffman；需按组 radix 规则逐像素展开
            for y in range(r0, r0 + N1):
                for x in range(c0, c0 + N1):
                    g = int(pe_gid[y, x])
                    meta = group_meta[g]
                    m = meta["m"]
                    codes = meta["codes"]
                    v = int(pe_hat[y, x])
                    if v <= m:
                        syms = [v]
                    else:
                        q = v // m
                        r = v - q * m
                        syms = [m + q, r]
                    for s in syms:
                        lg_bits += len(codes[s])

            lIR = ceil_log_ec + lc + lf + lg_bits
            room = 8 * N1 * N1
            EC = max(0, room - lIR) if lIR < room else 0
            sum_ec += EC
            region_details.append({"lIR": lIR, "lg": lg_bits, "EC": EC})

    # 全局边信息 lGA = Nr + ceil_log + 4 + 9*Nt + lt
    lt = total_table_bits
    lGA = Nr + ceil_log_ec + 4 + 9 * NT + lt
    er = (sum_ec - lGA) / (H * W)
    return {
        "ER": round(er, 4),
        "sum_EC_bpp": round(sum_ec / (H * W), 4),
        "lGA_bpp": round(lGA / (H * W), 4),
        "lt_bpp": round(lt / (H * W), 4),
        "avg_lg_bpp": round(np.mean([d["lg"] for d in region_details]) / (N1 * N1), 4),
        "n_vacated": sum(1 for d in region_details if d["EC"] > 0),
        "Nr": Nr,
    }


def load_vgg_pool1(device):
    weights = tvm.VGG19_Weights.IMAGENET1K_V1
    full = tvm.vgg19(weights=weights)
    # features[0:5] = conv-relu-conv-relu-pool
    pool1 = torch.nn.Sequential(*list(full.features.children())[:5]).to(device).eval()
    return pool1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", default=OUT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = np.load(CACHE, allow_pickle=True)
    vgg = load_vgg_pool1(device)
    print(f"[device] {device}  channels={CHANNELS_1BASED}", flush=True)

    rows = []
    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        err = bundle[f"{stem}_err"].astype(np.int64)
        # 保险：与缓存一致时重算 PE
        err2 = signed_pe(img, pred)
        if not np.array_equal(err, err2):
            err = err2

        feat = extract_fused_feature(img, vgg, device)
        z = encode_image_zhang(err, feat)

        random.seed(40)
        np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            our = compute_embedding_rate(img, pred, yuzhi=33, d=16)

        row = {
            "image": stem,
            "zhang_encode_ER": z["ER"],
            "ours_DE_ER": our,
            "delta": round(z["ER"] - our, 4),
            "lGA_bpp": z["lGA_bpp"],
            "lt_bpp": z["lt_bpp"],
            "avg_lg_bpp": z["avg_lg_bpp"],
            "sum_EC_bpp": z["sum_EC_bpp"],
            "n_vacated": z["n_vacated"],
        }
        rows.append(row)
        print(
            f"[rate] {stem:10s}  ZhangEnc={z['ER']:.4f}  OursDE={our:.4f}  "
            f"Δ={row['delta']:+.4f}  lg≈{z['avg_lg_bpp']:.3f}  lGA={z['lGA_bpp']:.4f}",
            flush=True,
        )

    avg_z = float(np.mean([r["zhang_encode_ER"] for r in rows]))
    avg_o = float(np.mean([r["ours_DE_ER"] for r in rows]))
    print(f"\nAVERAGE  ZhangEnc={avg_z:.4f}  OursDE={avg_o:.4f}  Δ={avg_z-avg_o:+.4f}", flush=True)
    print(
        "说明：Zhang 列=本文 PE + Zhang2026RR 分组/非负/radix/Huffman 编码；"
        "lc=0（无回归系数）。Zhang 原文自报 10 图平均约 3.472 bpp（其 RR 预测器）。",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        fields = list(rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        w.writerow({
            "image": "AVERAGE",
            "zhang_encode_ER": round(avg_z, 4),
            "ours_DE_ER": round(avg_o, 4),
            "delta": round(avg_z - avg_o, 4),
            "lGA_bpp": "", "lt_bpp": "", "avg_lg_bpp": "", "sum_EC_bpp": "", "n_vacated": "",
        })
    print(f"[done] {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
