"""
只并入一侧小误差：
  A) 仅正侧：e>0 → e-1（+1 并入 0）；零位用 2 类区分 {原0, 原+1}
  B) 仅负侧：e<0 → e+1（-1 并入 0）；零位用 2 类区分 {原0, 原-1}
再走论文 zigzag 折叠 + 分块 DE；边信息 Huffman 从净容量扣除。
"""
from __future__ import annotations

import contextlib
import csv
import io
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from search_coding_er import (  # noqa: E402
    TEN, CACHE, zigzag_fold, huffman_stream_bits, run_de_rate, rate_baseline,
    dec2bin_fixed_length,
)

OUT = os.path.join(BASE, "results", "merge_one_side_10.csv")


def xform_merge_pos1(err):
    """正数全体 -1；变换后为 0 的位置：0=原0，1=原+1。"""
    e = err.astype(np.int64)
    out = e.copy()
    out[e > 0] = e[e > 0] - 1
    zero_pos = out == 0
    # 仅这些位置需要标签；原负数不会变成 0（负+0），原0与原+1会
    # 注意：原 e<=-1 保持负，不会进 zero_pos；原 e>=2 → e-1>=1 非零
    labs = np.zeros(int(np.count_nonzero(zero_pos)), dtype=np.int64)
    # zero_pos 上来自 e==0 → lab0，来自 e==1 → lab1
    orig = e[zero_pos]
    labs = (orig == 1).astype(np.int64).ravel().tolist()
    side, bits = huffman_stream_bits(labs, alphabet_T=2) if labs else (1, "0")
    return out, side, bits


def xform_merge_neg1(err):
    """负数全体 +1；零位 2 类：0=原0，1=原-1。"""
    e = err.astype(np.int64)
    out = e.copy()
    out[e < 0] = e[e < 0] + 1
    zero_pos = out == 0
    orig = e[zero_pos]
    labs = (orig == -1).astype(np.int64).ravel().tolist()
    side, bits = huffman_stream_bits(labs, alphabet_T=2) if labs else (1, "0")
    return out, side, bits


def xform_merge_pos1_only_pm1(err):
    """更窄：只把 +1→0，其它正数不动；零位区分 {0,+1}。"""
    e = err.astype(np.int64)
    out = e.copy()
    out[e == 1] = 0
    zero_pos = out == 0
    orig = e[zero_pos]
    labs = (orig == 1).astype(np.int64).ravel().tolist()
    side, bits = huffman_stream_bits(labs, alphabet_T=2) if labs else (1, "0")
    return out, side, bits


def xform_merge_neg1_only_pm1(err):
    """只把 -1→0，其它负数不动。"""
    e = err.astype(np.int64)
    out = e.copy()
    out[e == -1] = 0
    zero_pos = out == 0
    orig = e[zero_pos]
    labs = (orig == -1).astype(np.int64).ravel().tolist()
    side, bits = huffman_stream_bits(labs, alphabet_T=2) if labs else (1, "0")
    return out, side, bits


def adapt_merge(err, thr, side="pos", d=16):
    """分块自适应：块内 |e|<=1 比例高才并入一侧。"""
    e = err.astype(np.int64)
    h, w = e.shape
    bh, bw = h // d, w // d
    flags, labs = [], []
    out = e.copy()
    for i in range(bh):
        for j in range(bw):
            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
            use = 1 if float(np.mean(np.abs(blk) <= 1)) >= thr else 0
            flags.append(use)
            if not use:
                continue
            nb = blk.copy()
            if side == "pos":
                nb[blk > 0] = blk[blk > 0] - 1
                z = nb == 0
                labs.extend((blk[z] == 1).astype(np.int64).ravel().tolist())
            else:
                nb[blk < 0] = blk[blk < 0] + 1
                z = nb == 0
                labs.extend((blk[z] == -1).astype(np.int64).ravel().tolist())
            out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
    fb = "1" + dec2bin_fixed_length(len(flags), 16) + "".join(map(str, flags))
    sc, bc = huffman_stream_bits(labs, 2) if labs else (1, "0")
    return out, len(fb) + sc, fb + bc


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    jobs = []

    for T in (33, 35):
        jobs.append((f"paper_T{T}", None, T))

    for T in (33, 35, 40):
        jobs.append((f"merge_allpos_minus1_T{T}", xform_merge_pos1, T))
        jobs.append((f"merge_allneg_plus1_T{T}", xform_merge_neg1, T))
        jobs.append((f"merge_only_+1_T{T}", xform_merge_pos1_only_pm1, T))
        jobs.append((f"merge_only_-1_T{T}", xform_merge_neg1_only_pm1, T))

    for thr in (0.50, 0.60, 0.70, 0.80, 0.90):
        for side in ("pos", "neg"):
            for T in (33, 35):
                jobs.append((
                    f"adapt_{side}_thr{thr}_T{T}",
                    lambda e, th=thr, s=side: adapt_merge(e, th, side=s),
                    T,
                ))

    rows = []
    print(f"[merge-one] {len(jobs)} jobs × {len(TEN)} imgs", flush=True)

    for name, fn, T in jobs:
        rates, sides = [], []
        for stem in TEN:
            img = bundle[f"{stem}_img"]
            pred = bundle[f"{stem}_pred"]
            err = bundle[f"{stem}_err"]
            random.seed(40)
            np.random.seed(40)
            with contextlib.redirect_stdout(io.StringIO()):
                if fn is None:
                    rate, meta = rate_baseline(img, pred, T, 16)
                    side = 0.0
                else:
                    res, side_len, side_bits = fn(err)
                    folded, wrap = zigzag_fold(res)
                    rate, meta = run_de_rate(
                        folded, wrap, img, side_len, T, 16, side_bits=side_bits
                    )
                    side = meta["side"]
            rates.append(rate)
            sides.append(side)
        avg = float(np.mean(rates))
        row = {"method": name, "avg": round(avg, 4),
               "side_bpp": round(float(np.mean(sides)), 4)}
        for stem, r in zip(TEN, rates):
            row[stem] = r
        rows.append(row)
        mark = " ***" if avg > 3.6148 + 1e-9 else ""
        print(f"[avg] {name:36s} ER={avg:.4f} side={row['side_bpp']:.4f}{mark}", flush=True)

    rows.sort(key=lambda r: r["avg"], reverse=True)
    base = next(r for r in rows if r["method"] == "paper_T33")
    best = rows[0]
    non = [r for r in rows if not r["method"].startswith("paper_")][0]

    print("\n===== TOP 15 =====", flush=True)
    for i, r in enumerate(rows[:15], 1):
        print(f"{i:2d} {r['method']:36s} {r['avg']:8.4f} side={r['side_bpp']:.4f} "
              f"Δ={r['avg']-base['avg']:+.4f}", flush=True)

    print(f"\n基线 paper_T33={base['avg']:.4f}", flush=True)
    print(f"最佳整体 {best['method']}={best['avg']:.4f} (Δ={best['avg']-base['avg']:+.4f})", flush=True)
    print(f"最佳非基线 {non['method']}={non['avg']:.4f} (Δ={non['avg']-base['avg']:+.4f})", flush=True)

    print("\n===== 最佳非基线逐图 =====", flush=True)
    for stem in TEN:
        print(f"{stem:10s} {base[stem]:.4f} -> {non[stem]:.4f} ({non[stem]-base[stem]:+.4f})")

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        fields = ["method", "avg", "side_bpp"] + list(TEN)
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
