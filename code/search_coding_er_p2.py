"""
编码搜索第二轮：冲高嵌入率。
- sign3 + as_is 大 k
- shrink 后对 |e'| 直接 DE，非零位另传符号
- 分块自适应（每块 1 bit 选 shrink/baseline）
- 细扫 T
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
    TEN, HW, CACHE, zigzag_fold, fold_nonneg_as_is, huffman_stream_bits,
    xform_shrink_k_center, xform_shrink_k_allsign, run_de_rate, rate_baseline,
    dec2bin_fixed_length,
)

OUT = os.path.join(BASE, "results", "coding_search_10_p2.csv")


def xform_shrink_abs_sign(err, k=1):
    """shrink-k 后：|e'| 做 DE；零位中心 Huffman；非零位符号原始 1 bit。"""
    e = err.astype(np.int64)
    out = e.copy()
    center = np.abs(e) <= k
    pos, neg = e > k, e < -k
    out[pos] = e[pos] - k
    out[neg] = e[neg] + k
    out[center] = 0
    labs = (e[center] + k).astype(np.int64).ravel().tolist()
    side_c, bits_c = huffman_stream_bits(labs, alphabet_T=2 * k + 1)
    nz = out[~center]
    # 非零符号：1=正, 0=负
    signs = (nz > 0).astype(np.int64).ravel().tolist()
    side_s, bits_s = huffman_stream_bits(signs, alphabet_T=2) if signs else (1, "0")
    # 若 Huffman 不如原始 1bit/符号，改用原始
    raw_s = 1 + 22 + len(signs)  # flag+len+bits
    if signs and side_s > raw_s:
        bits_s = "0" + dec2bin_fixed_length(len(signs), 22) + "".join(
            "1" if s else "0" for s in signs
        )
        side_s = len(bits_s)
    mag = np.abs(out).astype(np.int64)
    side = side_c + side_s
    bits = bits_c + bits_s
    return mag, side, bits


def block_adaptive_shrink1(err, d=16, yuzhi=33):
    """
    每块估计：若该块使用 shrink1+zigzag 的零增多是否值得。
    简化启发式：块内 |e|<=1 比例高则启用 shrink，并传 1 bit/块 + 中心标签。
    """
    e = err.astype(np.int64)
    h, w = e.shape
    bh, bw = h // d, w // d
    flags = []
    out = e.copy()
    all_labs = []
    for i in range(bh):
        for j in range(bw):
            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
            # 启发式：中心质量占比
            frac = np.mean(np.abs(blk) <= 1)
            use = 1 if frac >= 0.35 else 0
            flags.append(use)
            if use:
                c = np.abs(blk) <= 1
                pos, neg = blk > 1, blk < -1
                nb = blk.copy()
                nb[pos] = blk[pos] - 1
                nb[neg] = blk[neg] + 1
                nb[c] = 0
                out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
                labs = (blk[c] + 1).astype(np.int64).ravel().tolist()
                all_labs.extend(labs)
    # flags: 原始比特
    flag_bits = "1" + dec2bin_fixed_length(len(flags), 16) + "".join(str(f) for f in flags)
    side_f = len(flag_bits)
    side_c, bits_c = huffman_stream_bits(all_labs, alphabet_T=3) if all_labs else (1, "0")
    return out, side_f + side_c, flag_bits + bits_c


def block_adaptive_thresholds(err, d=16):
    """多阈值扫描每块是否 shrink：返回多个候选的生成器在外部做。"""
    results = {}
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        e = err.astype(np.int64)
        h, w = e.shape
        bh, bw = h // d, w // d
        flags = []
        out = e.copy()
        all_labs = []
        for i in range(bh):
            for j in range(bw):
                blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
                frac = float(np.mean(np.abs(blk) <= 1))
                use = 1 if frac >= thr else 0
                flags.append(use)
                if use:
                    c = np.abs(blk) <= 1
                    pos, neg = blk > 1, blk < -1
                    nb = blk.copy()
                    nb[pos] = blk[pos] - 1
                    nb[neg] = blk[neg] + 1
                    nb[c] = 0
                    out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
                    all_labs.extend((blk[c] + 1).astype(np.int64).ravel().tolist())
        flag_bits = "1" + dec2bin_fixed_length(len(flags), 16) + "".join(str(f) for f in flags)
        side_c, bits_c = huffman_stream_bits(all_labs, alphabet_T=3) if all_labs else (1, "0")
        results[thr] = (out, len(flag_bits) + side_c, flag_bits + bits_c)
    return results


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    print(f"[cache] {CACHE}", flush=True)

    jobs = []  # (name, callable(err)->res,side,bits,fold_mode, yuzhi)

    # 注意：溢出计数字母表 T_alpha=d*d/6=42，yuzhi 必须 < 42
    T_LIST = (28, 30, 33, 35, 38, 40)

    for T in T_LIST:
        jobs.append((f"paper_T{T}", None, "baseline", T))

    # sign3 as_is 大 k（首轮 k=2 最接近基线）
    for k in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
        for T in (33, 35, 40):
            def make(kk):
                def fn(err):
                    r, side, bits = xform_shrink_k_allsign(err, kk)
                    return r, side, bits, "as_is"
                return fn
            jobs.append((f"sign3_k{k}_as_is_T{T}", make(k), "fn", T))

    # shrink-center + zigzag
    for k in (1, 2):
        for T in (33, 35, 40):
            def make2(kk):
                def fn(err):
                    r, side, bits = xform_shrink_k_center(err, kk)
                    return r, side, bits, "zigzag"
                return fn
            jobs.append((f"shrink{k}_zz_T{T}", make2(k), "fn", T))

    # shrink + abs DE + 符号边信息
    for k in (1, 2, 3):
        for T in (33, 35, 40):
            def make3(kk):
                def fn(err):
                    r, side, bits = xform_shrink_abs_sign(err, kk)
                    return r, side, bits, "as_is"
                return fn
            jobs.append((f"shrink{k}_abs_sign_T{T}", make3(k), "fn", T))

    # 分块自适应 shrink1
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50):
        for T in (33, 35, 40):
            def make4(th):
                def fn(err):
                    e = err.astype(np.int64)
                    d = 16
                    h, w = e.shape
                    bh, bw = h // d, w // d
                    flags, all_labs = [], []
                    out = e.copy()
                    for i in range(bh):
                        for j in range(bw):
                            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
                            use = 1 if float(np.mean(np.abs(blk) <= 1)) >= th else 0
                            flags.append(use)
                            if use:
                                c = np.abs(blk) <= 1
                                pos, neg = blk > 1, blk < -1
                                nb = blk.copy()
                                nb[pos] = blk[pos] - 1
                                nb[neg] = blk[neg] + 1
                                nb[c] = 0
                                out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
                                all_labs.extend((blk[c] + 1).astype(np.int64).ravel().tolist())
                    fb = "1" + dec2bin_fixed_length(len(flags), 16) + "".join(map(str, flags))
                    sc, bc = huffman_stream_bits(all_labs, 3) if all_labs else (1, "0")
                    return out, len(fb) + sc, fb + bc, "zigzag"
                return fn
            jobs.append((f"adapt_thr{thr}_T{T}", make4(thr), "fn", T))

    # |e| as_is + 零标志 Huffman + 非零符号
    for T in (33, 35, 40):
        def make5():
            def fn(err):
                e = err.astype(np.int64)
                mag = np.abs(e)
                signs = (e[e != 0] > 0).astype(np.int64).ravel().tolist()
                zero_flags = (e == 0).astype(np.int64).ravel().tolist()
                s0, b0 = huffman_stream_bits(zero_flags, 2)
                s1, b1 = huffman_stream_bits(signs, 2) if signs else (1, "0")
                raw1 = 1 + 22 + len(signs)
                if signs and s1 > raw1:
                    b1 = "0" + dec2bin_fixed_length(len(signs), 22) + "".join(
                        "1" if s else "0" for s in signs
                    )
                    s1 = len(b1)
                return mag, s0 + s1, b0 + b1, "as_is"
            return fn
        jobs.append((f"abs_zeroflag_sign_T{T}", make5(), "fn", T))

    rows = []
    print(f"[search-p2] {len(jobs)} jobs", flush=True)

    for name, fn, kind, T in jobs:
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
        print(f"[avg] {name:42s} ER={avg:.4f} side={row['side_bpp']:.4f} ok={ok_all}", flush=True)

    rows.sort(key=lambda r: r["avg"], reverse=True)
    base = max(
        (r for r in rows if r["method"].startswith("paper_T")),
        key=lambda r: r["avg"],
    )
    # also paper_T33 specifically
    base33 = next(r for r in rows if r["method"] == "paper_T33")

    print("\n===== TOP 20 =====", flush=True)
    for i, r in enumerate(rows[:20], 1):
        print(f"{i:2d} {r['method']:42s} {r['avg']:8.4f}  side={r['side_bpp']:.4f}  "
              f"Δ33={r['avg']-base33['avg']:+.4f}", flush=True)

    best = rows[0]
    print(f"\n最佳: {best['method']} = {best['avg']:.4f}  vs paper_T33={base33['avg']:.4f}  "
          f"Δ={best['avg']-base33['avg']:+.4f}  vs 最佳基线{base['method']}={base['avg']:.4f}",
          flush=True)

    print("\n===== 最佳逐图 vs paper_T33 =====", flush=True)
    for stem in TEN:
        print(f"{stem:10s} {base33[stem]:.4f} -> {best[stem]:.4f} ({best[stem]-base33[stem]:+.4f})")

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        fields = ["method", "avg", "side_bpp", "ok"] + TEN
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
