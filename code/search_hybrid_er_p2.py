"""
修正版混合搜索：
1) 独立 64×64 瓦片 DE（各自 Huffman）— 检验 region_hybrid 虚高是否来自它
2) 公平逐图 oracle：max(全局DE, Zhang)
3) 公平逐区域：Zhang 区域 EC vs 全局 DE 按块分摊的净贡献
4) 其它可靠组合
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from block_hide_info import block_hide_info  # noqa: E402
from embedding_rate import compute_embedding_rate  # noqa: E402
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length  # noqa: E402
from search_coding_er import TEN, CACHE, zigzag_fold  # noqa: E402
from search_hybrid_er import _de_rate_from_folded  # noqa: E402
from zhang_rr_encode_er import (  # noqa: E402
    N1, N2, NT, nonneg_transform, encode_image_zhang, group_blocks,
    huffman_encode_stream, radix_remainder_sequence,
)

OUT = os.path.join(BASE, "results", "hybrid_encode_search_10_p2.csv")
FEAT_CACHE = os.path.join(BASE, "results", "vgg_feat_cache_10.npz")
HW = 512 * 512


def rate_tiled_de(pe, img, tile=64, yuzhi=33, d=16):
    """整图切 tile×tile，每块独立 DE+NZMSB，容量相加。"""
    H, W = pe.shape
    total_hide = 0
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            patch = pe[r0:r0 + tile, c0:c0 + tile]
            folded, wrap = zigzag_fold(patch)
            img_p = img[r0:r0 + tile, c0:c0 + tile]
            with contextlib.redirect_stdout(io.StringIO()):
                er = _de_rate_from_folded(img_p, folded, wrap, yuzhi, d)
            total_hide += er * tile * tile
    return round(total_hide / HW, 4)


def rate_global_de(img, pred):
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_embedding_rate(img, pred, yuzhi=33, d=16)


def de_block_payload_map(pe_folded, yuzhi=33, d=16):
    """
    对整幅折叠 PE 跑一次 DE（当作单区域，无 A/B 嵌套），
    返回每像素扩展轮数（即贡献的载荷比特数）图。
    """
    H, W = pe_folded.shape
    # 整图一次性 hide（无 A 前缀）
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, hm, _, hide_len, _, _ = block_hide_info(pe_folded, d, yuzhi, None)
    rounds = np.zeros((H, W), dtype=np.int32)
    for key, od in hm.items():
        # key = '(i, j)'
        i, j = eval(key) if isinstance(key, str) else key
        k = int(od.get("k", 0))
        rounds[i * d:(i + 1) * d, j * d:(j + 1) * d] = k
    return rounds, hide_len


def fair_region_hybrid(pe, feature, img, pred):
    """
    公平版：
    - 全局 DE：用整图折叠+分块扩展得到每块载荷 c，描述用「全局 DE 的 ER 反推」
      更稳：区域净贡献 ≈ (区域像素/HW)*ER_de 的均分太粗；
      采用：区域候选 DE_net = 8*|R| * (ER_de / 8) = |R|*ER_de 即按 bpp 均分（保守下界）
      更好：DE_net_i = c_i - (desc_bpp_global * |R|) + 修正
    - Zhang：真实区域 EC_z
    - 选 max；侧信息 = 1bit/区 + 若用过 Zhang 则 +lGA
    """
    # 全局 DE ER
    er_de = rate_global_de(img, pred)
    folded, wrap = zigzag_fold(pe)
    # 用与正式管线接近的折叠图估计每块 c
    # 正式管线有 A/B，这里用整图 hide 近似每块轮数
    pe_for_de = folded
    # img_pixel_predict_new 风格：pe 已是 folded from zigzag on signed
    rounds, _ = de_block_payload_map(pe_for_de)

    zinfo = encode_image_zhang(pe, feature)
    # 重建区域 Zhang EC
    gid, groups_raw = group_blocks(feature, pe)
    pe_hat = nonneg_transform(pe)
    pe_gid = np.repeat(np.repeat(gid, N2, axis=0), N2, axis=1)
    group_meta = {}
    table_bits = 0
    for g, vals in groups_raw.items():
        arr = nonneg_transform(np.asarray(vals, dtype=np.int64))
        M = len(set(arr.tolist()))
        m = max(1, int(0.4 * M))
        seq = radix_remainder_sequence(arr, m)
        _, codes, tbits = huffman_encode_stream(seq)
        group_meta[g] = {"m": m, "codes": codes}
        table_bits += tbits

    ceil_log = math.ceil(math.log2(8 * N1 * N1))
    lf = 64 * math.ceil(math.log2(NT))
    Nr = (512 // N1) ** 2
    lGA = Nr + ceil_log + 4 + 9 * NT + table_bits

    # 全局描述 bpp：由 ER=8-(ell-c)/HW ⇒ (ell-c)/HW = 8-ER
    # 均分描述开销到像素
    desc_net_bpp = 8.0 - er_de  # 每像素净描述负担（已减掉 c 的效应后的「开销」）
    # 实际上 ER = (8HW - ell + c)/HW = 8 - (ell-c)/HW，故 ell-c = (8-ER)*HW
    # 区域 DE 净容量 ≈ c_region - ((ell-c)/HW)*|R| = c_region - desc_net_bpp*|R|
    # 但 c_region/|R| 平均应使结果≈ER。用 rounds 作 c_region。

    sum_ec = 0.0
    used_z = False
    for ri in range(512 // N1):
        for rj in range(512 // N1):
            r0, c0 = ri * N1, rj * N1
            # Zhang EC
            lg = 0
            for y in range(r0, r0 + N1):
                for x in range(c0, c0 + N1):
                    g = int(pe_gid[y, x])
                    m = group_meta[g]["m"]
                    codes = group_meta[g]["codes"]
                    v = int(pe_hat[y, x])
                    if v <= m:
                        syms = [v]
                    else:
                        q = v // m
                        rr = v - q * m
                        syms = [m + q, rr]
                    for s in syms:
                        lg += len(codes[s])
            lIR = ceil_log + lf + lg
            EC_z = max(0, 8 * N1 * N1 - lIR) if lIR < 8 * N1 * N1 else 0

            c_region = int(rounds[r0:r0 + N1, c0:c0 + N1].sum())
            EC_d = c_region - desc_net_bpp * (N1 * N1)
            # 净容量不能为负时取 0
            EC_d = max(0.0, EC_d)

            if EC_z >= EC_d:
                sum_ec += EC_z
                used_z = True
            else:
                sum_ec += EC_d

    side = Nr + (lGA if used_z else 0)
    return round((sum_ec - side) / HW, 4), er_de, zinfo["ER"]


def main():
    bundle = np.load(CACHE, allow_pickle=True)
    feats = np.load(FEAT_CACHE)
    rows = []
    print(f"{'image':10s} {'DE':>8s} {'Zhang':>8s} {'tileDE':>8s} {'oracle':>8s} {'fairHyb':>8s}", flush=True)

    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        pe = bundle[f"{stem}_err"].astype(np.int64)
        feat = feats[stem]

        de = rate_global_de(img, pred)
        z = encode_image_zhang(pe, feat)["ER"]
        tile = rate_tiled_de(pe, img)
        oracle = max(de, z)
        fair, _, _ = fair_region_hybrid(pe, feat, img, pred)

        print(f"{stem:10s} {de:8.4f} {z:8.4f} {tile:8.4f} {oracle:8.4f} {fair:8.4f}", flush=True)
        rows.append({
            "image": stem, "DE": de, "Zhang": z, "tileDE64": tile,
            "oracle": oracle, "fairHybrid": fair,
            "d_tile": round(tile - de, 4), "d_oracle": round(oracle - de, 4),
            "d_fair": round(fair - de, 4),
        })

    def avg(k):
        return float(np.mean([r[k] for r in rows]))

    print("\nAVERAGE:", flush=True)
    for k in ["DE", "Zhang", "tileDE64", "oracle", "fairHybrid"]:
        a = avg(k)
        print(f"  {k:12s} {a:.4f}  ΔDE={a-avg('DE'):+.4f}", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
        w.writerow({
            "image": "AVERAGE",
            "DE": round(avg("DE"), 4), "Zhang": round(avg("Zhang"), 4),
            "tileDE64": round(avg("tileDE64"), 4), "oracle": round(avg("oracle"), 4),
            "fairHybrid": round(avg("fairHybrid"), 4),
            "d_tile": round(avg("tileDE64") - avg("DE"), 4),
            "d_oracle": round(avg("oracle") - avg("DE"), 4),
            "d_fair": round(avg("fairHybrid") - avg("DE"), 4),
        })
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
