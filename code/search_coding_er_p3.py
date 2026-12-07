"""
第三轮：仅可逆编码变体，冲击超过 paper 3.6148 bpp。

可逆约束：
- sign3 + residual 仅允许 k=0 或 k=1
- 更大收缩必须用中心 (2k+1) 类标签（仅标 e'=0 的位置）
- 禁止用「全图像素 3 类 + max(|e|-k,0)」在 k>1 时冒充可逆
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
    TEN, CACHE, zigzag_fold, fold_nonneg_as_is, huffman_stream_bits,
    xform_shrink_k_center, xform_shrink_k_allsign, run_de_rate, rate_baseline,
    dec2bin_fixed_length,
)
from search_coding_er_p2 import xform_shrink_abs_sign  # noqa: E402

OUT = os.path.join(BASE, "results", "coding_search_10_p3.csv")


def adapt_shrink(err, thr, d=16, k=1, fold_mode="zigzag"):
    e = err.astype(np.int64)
    h, w = e.shape
    bh, bw = h // d, w // d
    flags, all_labs = [], []
    out = e.copy()
    sign_list = []
    for i in range(bh):
        for j in range(bw):
            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
            use = 1 if float(np.mean(np.abs(blk) <= k)) >= thr else 0
            flags.append(use)
            if not use:
                continue
            c = np.abs(blk) <= k
            pos, neg = blk > k, blk < -k
            nb = blk.copy()
            nb[pos] = blk[pos] - k
            nb[neg] = blk[neg] + k
            nb[c] = 0
            out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
            all_labs.extend((blk[c] + k).astype(np.int64).ravel().tolist())

    fb = "1" + dec2bin_fixed_length(len(flags), 16) + "".join(map(str, flags))
    sc, bc = huffman_stream_bits(all_labs, 2 * k + 1) if all_labs else (1, "0")
    side = len(fb) + sc
    bits = fb + bc

    if fold_mode == "zigzag":
        return out, side, bits, "zigzag"

    # abs + 非零符号（仅对启用 shrink 后的非零；未启用块保持有符号，后面统一处理）
    # 简化：整幅改为 |out|，未 shrink 块的符号也要传
    mag = np.abs(out).astype(np.int64)
    nz = out != 0
    signs = (out[nz] > 0).astype(np.int64).ravel().tolist()
    # 同时需要知道哪些块未 shrink：未 shrink 时 out=e，符号照传；shrink 后同理
    ss, bs = huffman_stream_bits(signs, 2) if signs else (1, "0")
    raw = 1 + 22 + len(signs)
    if signs and ss > raw:
        bs = "0" + dec2bin_fixed_length(len(signs), 22) + "".join(
            "1" if s else "0" for s in signs
        )
        ss = len(bs)
    return mag, side + ss, bits + bs, "as_is"


def center_abs(err, k):
    """可逆：中心标签 + |e'| as_is + 非零符号。"""
    return xform_shrink_abs_sign(err, k) + ("as_is",)


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    jobs = []

    # 基线
    for T in (33, 35):
        jobs.append((f"paper_T{T}", "baseline", T, None))

    # 用户方案可逆版：shrink1 中心3类 + zigzag
    for T in (33, 35):
        jobs.append((f"user_shrink1_zz_T{T}", "fn", T,
                     lambda e: (*xform_shrink_k_center(e, 1), "zigzag")))

    # sign3 仅 k=0/1 + as_is
    for k in (0, 1):
        for T in (33, 35, 40):
            jobs.append((f"sign3_k{k}_as_is_T{T}", "fn", T,
                         lambda e, kk=k: (*xform_shrink_k_allsign(e, kk), "as_is")))

    # 中心(2k+1)+|e'| DE，k=1..6
    for k in (1, 2, 3, 4, 5, 6):
        for T in (33, 35, 40):
            jobs.append((f"center{k}_abs_T{T}", "fn", T,
                         lambda e, kk=k: (*xform_shrink_abs_sign(e, kk), "as_is")))

    # 中心 + zigzag，k=1..4
    for k in (1, 2, 3, 4):
        for T in (33, 35):
            jobs.append((f"center{k}_zz_T{T}", "fn", T,
                         lambda e, kk=k: (*xform_shrink_k_center(e, kk), "zigzag")))

    # 自适应 thr 细扫（只 shrink 很平滑的块）
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for T in (33, 35):
            jobs.append((f"adapt_k1_thr{thr}_zz_T{T}", "fn", T,
                         lambda e, th=thr: adapt_shrink(e, th, k=1, fold_mode="zigzag")))

    for thr in (0.55, 0.65, 0.75, 0.85):
        for T in (33, 35):
            jobs.append((f"adapt_k1_thr{thr}_abs_T{T}", "fn", T,
                         lambda e, th=thr: adapt_shrink(e, th, k=1, fold_mode="as_is")))

    # 自适应 k=2
    for thr in (0.45, 0.55, 0.65, 0.75):
        for T in (33, 35):
            jobs.append((f"adapt_k2_thr{thr}_zz_T{T}", "fn", T,
                         lambda e, th=thr: adapt_shrink(e, th, k=2, fold_mode="zigzag")))

    rows = []
    print(f"[p3] {len(jobs)} invertible jobs", flush=True)

    for name, kind, T, fn in jobs:
        rates, sides = [], []
        ok_all = True
        for stem in TEN:
            img = bundle[f"{stem}_img"]
            pred = bundle[f"{stem}_pred"]
            err = bundle[f"{stem}_err"]
            random.seed(40)
            np.random.seed(40)
            with contextlib.redirect_stdout(io.StringIO()):
                if kind == "baseline":
                    rate, meta = rate_baseline(img, pred, T, 16)
                    side = 0.0
                else:
                    res, side_len, side_bits, fold_mode = fn(err)
                    if fold_mode == "zigzag":
                        folded, wrap = zigzag_fold(res)
                    else:
                        folded, wrap = fold_nonneg_as_is(res)
                    rate, meta = run_de_rate(
                        folded, wrap, img, side_len, T, 16, side_bits=side_bits
                    )
                    side = meta["side"]
                    ok_all = ok_all and meta.get("ok", True)
            rates.append(rate)
            sides.append(side)
        avg = float(np.mean(rates))
        row = {"method": name, "avg": round(avg, 4),
               "side_bpp": round(float(np.mean(sides)), 4), "ok": ok_all}
        for stem, r in zip(TEN, rates):
            row[stem] = r
        rows.append(row)
        mark = " ***" if avg > 3.6148 + 1e-9 else ""
        print(f"[avg] {name:40s} ER={avg:.4f} side={row['side_bpp']:.4f}{mark}", flush=True)

    rows.sort(key=lambda r: r["avg"], reverse=True)
    base = next(r for r in rows if r["method"] == "paper_T33")
    best = rows[0]

    print("\n===== TOP 25（均可逆）=====", flush=True)
    for i, r in enumerate(rows[:25], 1):
        print(f"{i:2d} {r['method']:40s} {r['avg']:8.4f} side={r['side_bpp']:.4f} "
              f"Δ={r['avg']-base['avg']:+.4f}", flush=True)

    print(f"\n最佳可逆: {best['method']} = {best['avg']:.4f} bpp  "
          f"(paper_T33={base['avg']:.4f}, Δ={best['avg']-base['avg']:+.4f})", flush=True)

    print("\n===== 逐图 =====", flush=True)
    print(f"{'image':10s} {'paper':>8s} {'best':>8s} {'Δ':>8s}")
    for stem in TEN:
        print(f"{stem:10s} {base[stem]:8.4f} {best[stem]:8.4f} {best[stem]-base[stem]:+8.4f}")

    # 若最佳仍是 paper，报告最接近的非基线
    non_base = [r for r in rows if not r["method"].startswith("paper_")]
    if non_base:
        nb = non_base[0]
        print(f"\n最佳非基线: {nb['method']} = {nb['avg']:.4f} (Δ={nb['avg']-base['avg']:+.4f})",
              flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        fields = ["method", "avg", "side_bpp", "ok"] + list(TEN)
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
