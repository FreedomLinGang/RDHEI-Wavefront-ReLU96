"""
按块 Oracle：对每个 16x16 块实测 shrink1 vs 基线的局部净容量，取优。
局部净容量 ≈ hide_len - 描述近似 - 该块中心标签代价。
若 Oracle 都赢不了全文基线，说明此类预变换在本文 DE+NZMSB 下无增益空间。
"""
from __future__ import annotations

import contextlib
import io
import os
import random
import sys
from collections import defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from block_hide_info import block_hide_info  # noqa: E402
from search_coding_er import (  # noqa: E402
    TEN, HW, CACHE, zigzag_fold, huffman_stream_bits, run_de_rate, rate_baseline,
    dec2bin_fixed_length, get_region_auc_info,
)

# 直接复用 hide 内单块逻辑太重；用整图组装：先定 flags，再一次性编码


def oracle_flags_for_image(err, d=16, yuzhi=33):
    """对每块比较：不 shrink 的扩展深度 vs shrink 后深度，扣掉标签熵估计。"""
    e = err.astype(np.int64)
    h, w = e.shape
    bh, bw = h // d, w // d
    flags = np.zeros((bh, bw), dtype=np.int64)

    def block_hide_len(folded_blk):
        # 单块伪区域：直接跑 block_hide_info
        random.seed(0)
        np.random.seed(0)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, hm, _, hide_len, rem, _ = block_hide_info(
                folded_blk.astype(np.float64), d, yuzhi, None
            )
            # 粗估描述：用 get_region_auc_info 对单块
            idx = np.zeros_like(folded_blk)
            # 重新拿 index：从 hide 返回不够；用 hide_len - 0 作为主收益代理
        return hide_len, len(rem), hm

    for i in range(bh):
        for j in range(bw):
            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
            # baseline fold
            f0, _ = zigzag_fold(blk)
            # shrink1
            c = np.abs(blk) <= 1
            nb = blk.copy()
            nb[blk > 1] = blk[blk > 1] - 1
            nb[blk < -1] = blk[blk < -1] + 1
            nb[c] = 0
            f1, _ = zigzag_fold(nb)
            nlab = int(np.count_nonzero(c))
            # 中心三类近均匀 → ≈1.585 bit/label；外加 1 bit flag 摊到块内可忽略比较时用
            lab_bits = nlab * 1.585

            random.seed(0); np.random.seed(0)
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, _, _, h0, rem0, _ = block_hide_info(f0, d, yuzhi, None)
            random.seed(0); np.random.seed(0)
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, _, _, h1, rem1, _ = block_hide_info(f1, d, yuzhi, None)

            # 净代理：扩展比特 - 余位长度变化 - 标签
            # rem 是余位，本身会被计入码流；hide 增加更关键
            score0 = h0 - len(rem0)
            score1 = h1 - len(rem1) - lab_bits
            flags[i, j] = 1 if score1 > score0 + 1.0 else 0  # +1 bit flag 代价
    return flags


def apply_flags(err, flags, d=16, k=1):
    e = err.astype(np.int64)
    out = e.copy()
    labs = []
    bh, bw = flags.shape
    for i in range(bh):
        for j in range(bw):
            if flags[i, j] == 0:
                continue
            blk = e[i * d:(i + 1) * d, j * d:(j + 1) * d]
            c = np.abs(blk) <= k
            nb = blk.copy()
            nb[blk > k] = blk[blk > k] - k
            nb[blk < -k] = blk[blk < -k] + k
            nb[c] = 0
            out[i * d:(i + 1) * d, j * d:(j + 1) * d] = nb
            labs.extend((blk[c] + k).astype(np.int64).ravel().tolist())
    flat_flags = flags.ravel().tolist()
    fb = "1" + dec2bin_fixed_length(len(flat_flags), 16) + "".join(map(str, flat_flags))
    sc, bc = huffman_stream_bits(labs, 2 * k + 1) if labs else (1, "0")
    return out, len(fb) + sc, fb + bc


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    yuzhi = 33
    rows = []
    base_rates = []
    ora_rates = []

    print("[p4] oracle block adaptive shrink1", flush=True)
    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        err = bundle[f"{stem}_err"]

        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            r0, _ = rate_baseline(img, pred, yuzhi, 16)
        base_rates.append(r0)

        flags = oracle_flags_for_image(err, d=16, yuzhi=yuzhi)
        n_use = int(flags.sum())
        res, side_len, side_bits = apply_flags(err, flags, d=16, k=1)
        folded, wrap = zigzag_fold(res)
        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            r1, meta = run_de_rate(folded, wrap, img, side_len, yuzhi, 16, side_bits)
        ora_rates.append(r1)
        print(
            f"[img] {stem:10s} paper={r0:.4f}  oracle={r1:.4f}  Δ={r1-r0:+.4f}  "
            f"blocks_on={n_use}/{flags.size}  side={meta['side']:.4f}",
            flush=True,
        )
        rows.append((stem, r0, r1, n_use, meta["side"]))

    print(
        f"\nAVERAGE  paper={np.mean(base_rates):.4f}  oracle={np.mean(ora_rates):.4f}  "
        f"Δ={np.mean(ora_rates)-np.mean(base_rates):+.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
