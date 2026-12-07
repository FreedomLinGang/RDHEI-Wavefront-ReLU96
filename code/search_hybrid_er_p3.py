"""
可靠组合终局：
- 修正瓦片 DE：每瓦片单区域编码（无 A/B），H、W 均被 d 整除
- 瓦片 128（可 A/B）与 64（单区域）
- 逐图 oracle、Zhang、折叠互换、算术索引下界等
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from block_hide_info import block_hide_info  # noqa: E402
from embedding_rate import compute_embedding_rate  # noqa: E402
from first_over_256 import get_first_over_256_info, first_dec2bin  # noqa: E402
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length  # noqa: E402
from search_coding_er import TEN, CACHE, zigzag_fold  # noqa: E402
from search_hybrid_er import rate_de_zhang_fold, rate_de_arith_index_bound  # noqa: E402
from zhang_rr_encode_er import encode_image_zhang, nonneg_transform  # noqa: E402

OUT = os.path.join(BASE, "results", "hybrid_encode_final_10.csv")
FEAT_CACHE = os.path.join(BASE, "results", "vgg_feat_cache_10.npz")
HW = 512 * 512


def de_single_region(folded, yuzhi=33, d=16):
    """单区域 DE+NZMSB，返回净可嵌比特数。要求 H、W 能被 d 整除。"""
    H, W = folded.shape
    assert H % d == 0 and W % d == 0
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        _, idx, hm, tongji, hide, rem, _ = block_hide_info(folded, d, yuzhi, None)
        auc, _, _, _ = get_region_auc_info(tongji, idx, hm, d)
        desc = dec2bin_fixed_length(len(auc), 22) + auc + rem
        # 单区域：无 A 嵌 B；净容量 = 8HW - desc + hide
        # 但 hide 计入的载荷在 rem 里，公式同论文
        net = H * W * 8 - len(desc) + hide
    return net


def rate_tiled_single(pe, tile, yuzhi=33, d=16):
    H, W = pe.shape
    total = 0
    n_tiles = 0
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            patch = pe[r0:r0 + tile, c0:c0 + tile]
            folded, _ = zigzag_fold(patch)
            total += de_single_region(folded, yuzhi, d)
            n_tiles += 1
    # 瓦片标志/头：每瓦片 22bit 长度之类已在 desc；另加 tile 数 * 少量
    side = n_tiles * 8  # 粗计瓦片索引开销
    return round((total - side) / HW, 4)


def rate_tiled_ab(pe, img, tile=128, yuzhi=33, d=16):
    """tile≥128 时可用 height//8≥16，走完整 A/B。"""
    from search_hybrid_er import _de_rate_from_folded
    H, W = pe.shape
    total = 0.0
    n = 0
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            patch = pe[r0:r0 + tile, c0:c0 + tile]
            folded, wrap = zigzag_fold(patch)
            img_p = img[r0:r0 + tile, c0:c0 + tile]
            with contextlib.redirect_stdout(io.StringIO()):
                er = _de_rate_from_folded(img_p, folded, wrap, yuzhi, d)
            total += er * tile * tile
            n += 1
    return round(total / HW, 4)


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    feats = np.load(FEAT_CACHE)
    rows = []

    header = f"{'image':10s} {'DE':>7s} {'Zhang':>7s} {'t64s':>7s} {'t128':>7s} {'t256':>7s} {'oracl':>7s} {'Zfold':>7s} {'arith':>7s}"
    print(header, flush=True)

    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        pe = bundle[f"{stem}_err"].astype(np.int64)
        feat = feats[stem]

        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            de = compute_embedding_rate(img, pred, yuzhi=33, d=16)
        z = encode_image_zhang(pe, feat)["ER"]
        t64 = rate_tiled_single(pe, 64)
        t128 = rate_tiled_ab(pe, img, 128)
        t256 = rate_tiled_ab(pe, img, 256)
        oracle = max(de, z)
        with contextlib.redirect_stdout(io.StringIO()):
            zfold = rate_de_zhang_fold(img, pred, pe)
        with contextlib.redirect_stdout(io.StringIO()):
            arith = rate_de_arith_index_bound(img, pred)

        print(f"{stem:10s} {de:7.4f} {z:7.4f} {t64:7.4f} {t128:7.4f} {t256:7.4f} "
              f"{oracle:7.4f} {zfold:7.4f} {arith:7.4f}", flush=True)
        rows.append(dict(image=stem, DE=de, Zhang=z, tile64_single=t64,
                         tile128_AB=t128, tile256_AB=t256, oracle=oracle,
                         DE_ZhangFold=zfold, DE_arithIdx=arith))

    keys = ["DE", "Zhang", "tile64_single", "tile128_AB", "tile256_AB",
            "oracle", "DE_ZhangFold", "DE_arithIdx"]
    print("\nAVERAGE Δ vs DE:", flush=True)
    avgs = {}
    for k in keys:
        avgs[k] = float(np.mean([r[k] for r in rows]))
        print(f"  {k:16s} {avgs[k]:.4f}  Δ={avgs[k]-avgs['DE']:+.4f}", flush=True)

    best_k = max(keys, key=lambda k: avgs[k])
    print(f"\n最佳可靠方案: {best_k} = {avgs[best_k]:.4f}", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow({kk: (r["image"] if kk == "image" else round(r[kk], 4))
                        for kk in ["image"] + keys})
        avg_row = {"image": "AVERAGE"}
        for k in keys:
            avg_row[k] = round(avgs[k], 4)
        w.writerow(avg_row)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
