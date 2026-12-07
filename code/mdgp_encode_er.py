"""
本文预测误差 + MDGP 论文（Zhang2024 IoTJ）的编码压缩，测 10 图嵌入率。

编码（原文 Sec.III-B/C，参数 N=64, s=4）：
  1) 非负映射 (12)：e>0→2e-1, e≤0→-2e；>255 记 LM 并 -256
  2) 区域 N×N，块 s×s；位平面用 (p,q) 标注全零/可压/不可压
  3) T=arg max_t {s²-⌈log2(t+1)⌉-t⌈log2(s²)⌉≥0} → s=4 时 T=3
  4) p,q,n 与位置差 d 的 Huffman；不可压平面原样
  5) ER=(ΣECk − |AUX|)/HW；无 MDGP 全局梯度时 |Gk|=0

对照：同一 PE 的本文 DE+NZ-MSB。
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from embedding_rate import compute_embedding_rate  # noqa: E402
from huffman_mokuai import build_huffman_tree, build_huffman_codes  # noqa: E402
from search_coding_er import TEN, CACHE  # noqa: E402

N, S = 64, 4
HW = 512 * 512
OUT = os.path.join(BASE, "results", "mdgp_encode_10.csv")


def calc_T(s: int) -> int:
    s2 = s * s
    best = 0
    for t in range(0, s2 + 1):
        lhs = s2 - math.ceil(math.log2(t + 1)) - t * math.ceil(math.log2(s2))
        if lhs >= 0:
            best = t
        else:
            break
    return best


T_THR = calc_T(S)  # 3


def nonneg_map(e: np.ndarray):
    """Eq.(12)-(14). 返回 bar_e in [0,255], LM bool."""
    e = e.astype(np.int64)
    hat = np.empty_like(e)
    pos = e > 0
    hat[pos] = 2 * e[pos] - 1
    hat[~pos] = -2 * e[~pos]
    lm = hat > 255
    bar = hat.copy()
    bar[lm] = hat[lm] - 256
    return bar.astype(np.uint8), lm


def compress_lm_rle(lm: np.ndarray) -> int:
    """LM 几乎全 0：稀疏则记位置，否则字节 RLE 比特长。"""
    flat = lm.astype(np.uint8).ravel()
    ones = np.flatnonzero(flat)
    if len(ones) == 0:
        return 1
    if len(ones) <= max(1, flat.size // 20):
        # flag(1)+count(16)+positions(18 each)
        return 1 + 16 + 18 * int(len(ones))
    # 简单 RLE：首比特 + 游程，游程用 8/16 bit
    bits = 1  # start value
    i, n = 0, flat.size
    while i < n:
        v = flat[i]
        j = i + 1
        while j < n and flat[j] == v:
            j += 1
        run = j - i
        bits += 16 if run >= 255 else 8
        i = j
    return bits


def build_huff(freq: dict):
    if not freq:
        return {}
    tree = build_huffman_tree(dict(freq))
    codes = build_huffman_codes(tree)
    if len(codes) == 1:
        k = next(iter(codes))
        if codes[k] == "":
            codes[k] = "0"
    return codes


def dict_bits(codes: dict, sym_bits: int = 8, len_bits: int = 4) -> int:
    """字典存储开销估计（对齐原文量级）。"""
    if not codes:
        return 4
    # num_symbols + each (value + codelen + code)
    b = 8
    for sym, c in codes.items():
        b += sym_bits + len_bits + len(c)
    return b


def block_bitplanes(block: np.ndarray):
    """返回 planes[0]=MSB ... planes[7]=LSB，各为 0/1 的 s×s。"""
    planes = []
    for b in range(7, -1, -1):
        planes.append(((block >> b) & 1).astype(np.uint8))
    return planes


def analyze_block(block: np.ndarray, T: int):
    """返回 p,q, 可压平面的 (n, d_list), 不可压平面原始比特串长度贡献。"""
    planes = block_bitplanes(block)
    s2 = S * S
    p = 0
    while p < 8 and int(planes[p].sum()) == 0:
        p += 1
    q = 0
    comp = []  # list of (n, d_list)
    for i in range(p, 8):
        flat = planes[i].ravel()
        n = int(flat.sum())
        if n <= T:
            # positions 1-based
            js = np.flatnonzero(flat).astype(np.int64) + 1
            ds = []
            prev = 0
            for j in js:
                ds.append(int(j - prev))
                prev = int(j)
            comp.append((n, ds))
            q += 1
        else:
            break
    incomp = 8 - p - q
    raw_bits = incomp * s2
    return p, q, comp, raw_bits


def encode_image_mdgp(pe: np.ndarray):
    H, W = pe.shape
    assert H % N == 0 and W % N == 0
    bar, lm_full = nonneg_map(pe)

    # Pass 1: 收集全局统计
    all_p, all_q, all_n = [], [], []
    pos_by_n = defaultdict(list)  # n -> list of d values (for n>=2)
    block_infos = []  # per block structural info for pass 2
    region_lms = []

    rh, rw = H // N, W // N
    for ri in range(rh):
        for rj in range(rw):
            r0, c0 = ri * N, rj * N
            region = bar[r0:r0 + N, c0:c0 + N]
            lm = lm_full[r0:r0 + N, c0:c0 + N]
            region_lms.append(compress_lm_rle(lm))
            bh, bw = N // S, N // S
            for bi in range(bh):
                for bj in range(bw):
                    blk = region[bi * S:(bi + 1) * S, bj * S:(bj + 1) * S]
                    p, q, comp, raw = analyze_block(blk, T_THR)
                    all_p.append(p)
                    all_q.append(q)
                    for n, ds in comp:
                        all_n.append(n)
                        if n >= 2:
                            pos_by_n[n].extend(ds)
                    block_infos.append((p, q, comp, raw))

    codes_p = build_huff(Counter(all_p))
    codes_q = build_huff(Counter(all_q))
    codes_n = build_huff(Counter(all_n)) if all_n else {0: "0"}
    codes_pos = {}
    for n, ds in pos_by_n.items():
        codes_pos[n] = build_huff(Counter(ds))

    # Pass 2: 算每个块 |CB| 与每区域 EC
    Lpos1 = int(math.ceil(math.log2(S * S)))  # n=1 固定位宽
    cb_lens = []
    for p, q, comp, raw in block_infos:
        L = len(codes_p[p]) + len(codes_q[q])
        for n, ds in comp:
            L += len(codes_n[n])
            if n == 0:
                pass
            elif n == 1:
                L += Lpos1
            else:
                for d in ds:
                    L += len(codes_pos[n][d])
        L += raw
        cb_lens.append(L)

    alpha = rh * rw
    theta = (N // S) ** 2
    sum_ec = 0
    idx = 0
    for k in range(alpha):
        sum_cb = sum(cb_lens[idx:idx + theta])
        idx += theta
        # |Gk|=0（无 MDGP 梯度）；|CMk| = region LM
        eck = 8 * N * N - sum_cb - 0 - region_lms[k]
        if eck > 0:
            sum_ec += eck
        # else EC=0

    # AUX
    log_ec = int(math.ceil(math.log2(8 * N * N)))  # 15
    aux = (alpha + 1) * log_ec
    aux += dict_bits(codes_p, sym_bits=4, len_bits=4)
    aux += dict_bits(codes_q, sym_bits=4, len_bits=4)
    aux += dict_bits(codes_n, sym_bits=4, len_bits=4)
    for n in range(2, T_THR + 1):
        aux += dict_bits(codes_pos.get(n, {}), sym_bits=8, len_bits=4)

    er = (sum_ec - aux) / (H * W)
    return {
        "ER": round(er, 4),
        "sum_EC_bpp": round(sum_ec / (H * W), 4),
        "AUX_bpp": round(aux / (H * W), 4),
        "avg_CB_bpp": round(np.mean(cb_lens) / (S * S), 4),
        "T": T_THR,
        "n_pos_regions": sum(1 for k in range(alpha)
                             if (8 * N * N - sum(cb_lens[k * theta:(k + 1) * theta])
                                 - region_lms[k]) > 0),
    }


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    print(f"[MDGP-enc] N={N}, s={S}, T={T_THR}", flush=True)
    rows = []
    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        pe = bundle[f"{stem}_err"].astype(np.int64)
        m = encode_image_mdgp(pe)
        random.seed(40)
        np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            our = compute_embedding_rate(img, pred, yuzhi=33, d=16)
        row = {
            "image": stem,
            "mdgp_encode_ER": m["ER"],
            "ours_DE_ER": our,
            "delta": round(m["ER"] - our, 4),
            "AUX_bpp": m["AUX_bpp"],
            "avg_CB_bpp": m["avg_CB_bpp"],
            "sum_EC_bpp": m["sum_EC_bpp"],
        }
        rows.append(row)
        print(
            f"[rate] {stem:10s}  MDGP-enc={m['ER']:.4f}  OursDE={our:.4f}  "
            f"Δ={row['delta']:+.4f}  CB≈{m['avg_CB_bpp']:.3f}  AUX={m['AUX_bpp']:.4f}",
            flush=True,
        )

    avg_m = float(np.mean([r["mdgp_encode_ER"] for r in rows]))
    avg_o = float(np.mean([r["ours_DE_ER"] for r in rows]))
    print(f"\nAVERAGE  MDGP-enc={avg_m:.4f}  OursDE={avg_o:.4f}  Δ={avg_m-avg_o:+.4f}", flush=True)
    print(
        "说明：MDGP 列=本文 PE + 原文位平面块压缩(p,q,Huffman/SI)；"
        "无全局梯度边信息。MDGP 原文自报约 3.xxx（其 MDGP 预测器）。",
        flush=True,
    )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
        w.writerow({
            "image": "AVERAGE",
            "mdgp_encode_ER": round(avg_m, 4),
            "ours_DE_ER": round(avg_o, 4),
            "delta": round(avg_m - avg_o, 4),
            "AUX_bpp": "", "avg_CB_bpp": "", "sum_EC_bpp": "",
        })
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
