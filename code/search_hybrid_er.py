"""
预测器固定：组合 本文DE / Zhang编码 / 其它编码变体，搜索更高嵌入率。

路线包括：
  - 基线 DE+NZ-MSB
  - Zhang 分组+非负+radix+Huffman
  - 折叠公式互换 + DE
  - 无 DE：折叠后直接 Huffman / radix+Huffman
  - DE 后改用整字节 Huffman（替代 NZ-MSB）
  - NZ 索引算术码下界（理想熵）
  - 逐图 oracle：max(DE, Zhang)
  - 逐 64×64 区域 hybrid（1 bit 标志选 DE 或 Zhang 局部）
  - Yin 风格：折叠 PE 的首位1索引 Huffman（无扩展）
  - 位平面：高位全零平面 RLE 粗估 + 低位原样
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
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from sklearn.cluster import KMeans

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "hide"))
sys.path.insert(0, os.path.join(BASE, "code"))

from block_hide_info import block_hide_info  # noqa: E402
from embedding_rate import compute_embedding_rate  # noqa: E402
from first_over_256 import get_first_over_256_info, get_img_gradient_dec2bin, first_dec2bin  # noqa: E402
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length  # noqa: E402
from hide_utils import get_first_index  # noqa: E402
from huffman_mokuai import build_huffman_tree, build_huffman_codes  # noqa: E402
from img_predict_new import img_pixel_predict_new  # noqa: E402
from search_coding_er import TEN, CACHE, zigzag_fold  # noqa: E402
from zhang_rr_encode_er import (  # noqa: E402
    CHANNELS, N1, N2, NT, nonneg_transform, radix_remainder_sequence,
    huffman_encode_stream, extract_fused_feature, group_blocks, encode_image_zhang,
    load_vgg_pool1,
)

OUT = os.path.join(BASE, "results", "hybrid_encode_search_10.csv")
FEAT_CACHE = os.path.join(BASE, "results", "vgg_feat_cache_10.npz")
HW = 512 * 512


def huff_table_and_stream(symbols):
    stream, codes, tbits = huffman_encode_stream(symbols)
    return len(stream) + tbits, len(stream), tbits, codes


def er_from_desc(desc_bits, side_bits=0):
    """压缩码流占 desc，边信息 side，容量 = 8HW - desc - side。"""
    return (8 * HW - desc_bits - side_bits) / HW


# ---------- 无 DE：直接压 PE ----------
def encode_flat_huffman(pe, fold="paper"):
    if fold == "paper":
        folded, wrap = zigzag_fold(pe)
    else:
        folded = nonneg_transform(pe).astype(np.float64)
        wrap = []
        over = folded > 255
        # 对 >255 的用 9bit 转义：这里把 >255 的仍纳入符号（0..510）
        folded = nonneg_transform(pe)
    syms = folded.astype(np.int64).ravel().tolist()
    total, _, tbits, _ = huff_table_and_stream(syms)
    wrap_bits = len(get_first_over_256_info(wrap)) if wrap else 1
    return er_from_desc(total, wrap_bits), total / HW, tbits / HW


def encode_radix_huffman(pe, fold="zhang", use_group=False, feature=None):
    if use_group:
        return encode_image_zhang(pe, feature)["ER"], None, None
    if fold == "zhang":
        arr = nonneg_transform(pe)
    else:
        folded, _ = zigzag_fold(pe)
        arr = folded.astype(np.int64)
    M = len(set(arr.ravel().tolist()))
    m = max(1, int(0.4 * M))
    seq = radix_remainder_sequence(arr, m)
    total, sbits, tbits, _ = huff_table_and_stream(seq)
    side = 9 + tbits  # radix + table（table 已在 total 里）— 修正：huff_table_and_stream 已含 table
    # total = stream+table；再加 radix 9 bit
    return er_from_desc(total, 9), total / HW, tbits / HW


def encode_nzmsb_no_de(pe):
    """折叠后按字节 NZ-MSB+Huffman 索引，无扩展。"""
    folded, wrap = zigzag_fold(pe)
    vals = np.clip(folded, 0, 255).astype(np.int64).ravel()
    idxs, rems = [], []
    rem_bits = 0
    for v in vals:
        iota, rem = get_first_index(int(v))
        idxs.append(int(iota))
        rem_bits += len(rem)
    # 索引 Huffman
    freq = Counter(idxs)
    tree = build_huffman_tree(dict(freq))
    codes = build_huffman_codes(tree)
    if len(codes) == 1:
        k = next(iter(codes))
        if codes[k] == "":
            codes[k] = "0"
    stream = sum(len(codes[i]) for i in idxs)
    # 码表：9 符号 presence + codes（与本文类似 T=9）
    mark = ["0"] * 9
    dict_bin = ""
    for k, c in codes.items():
        if 0 <= k < 9:
            mark[k] = "1"
        dict_bin += f"{len(c):04b}{c}"
    table = 10 + 9 + len(dict_bin)
    wrap_bits = len(get_first_over_256_info(wrap)) if wrap else 1
    desc = table + stream + rem_bits
    return er_from_desc(desc, wrap_bits)


def encode_bitplane_rle(pe):
    """非负映射后 9 个位平面：全零平面 1 bit 标志，非空平面原样 + 稀疏平面简单 RLE 粗估。"""
    arr = nonneg_transform(pe)  # 0..510 → 需要 9 bit
    H, W = pe.shape
    total = 0
    for b in range(9):
        plane = ((arr >> b) & 1).astype(np.uint8)
        ones = int(plane.sum())
        if ones == 0:
            total += 1  # flag empty
            continue
        total += 1  # flag nonempty
        # 若很稀疏：游程；否则原样 HW
        dens = ones / (H * W)
        if dens < 0.05 or dens > 0.95:
            # 简单：记录少数位置 18bit 或记录取反
            minority = ones if dens < 0.5 else (H * W - ones)
            total += 22 + minority * 18
        else:
            total += H * W
    return er_from_desc(total)


# ---------- DE 变体 ----------
def rate_de_paper(img, pred, yuzhi=33, d=16):
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_embedding_rate(img, pred, yuzhi=yuzhi, d=d)


def rate_de_zhang_fold(img, pred, pe, yuzhi=33, d=16):
    """用 Zhang 非负映射替代 zigzag，再走分块 DE。"""
    folded = nonneg_transform(pe).astype(np.float64)
    wrap = []
    over = folded > 255
    if np.any(over):
        ys, xs = np.where(over)
        wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
        folded = folded.copy()
        folded[over] -= 256
    return _de_rate_from_folded(img, folded, wrap, yuzhi, d)


def _de_rate_from_folded(image, folded, wrap, yuzhi, d):
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin([25, 25, 25, 25], 0)
    crop = height // 8
    pre_A, pre_B = folded[:crop], folded[crop:]
    random.seed(40)
    np.random.seed(40)
    A_new_err, A_new_index, A_hm, A_idx, A_hide, A_rem, _ = block_hide_info(pre_A, d, yuzhi, None)
    total_A_auc, _, _, _ = get_region_auc_info(A_idx, A_new_index, A_hm, d)
    total_all_A = dec2bin_fixed_length(len(total_A_auc), 22) + total_A_auc + A_rem
    all_need_A = gf_str + first_pix_bin + wrap_bin + dec2bin_fixed_length(len(total_all_A), 22) + total_all_A
    B_new_err, B_new_index, B_hm, B_idx, B_hide, B_rem, _ = block_hide_info(pre_B, d, yuzhi, all_need_A)
    total_B_auc, _, _, _ = get_region_auc_info(B_idx, B_new_index, B_hm, d)
    total_all_B = dec2bin_fixed_length(len(total_B_auc), 22) + total_B_auc + B_rem
    hide = height * width * 8 - len(total_all_A) - len(total_all_B) + A_hide + B_hide
    return round(hide / (height * width), 4)


def rate_de_then_byte_huffman(img, pred, yuzhi=33, d=16):
    """扩展后对符号做整字节 Huffman，而不是 NZ-MSB（近似：先跑 DE 得符号再压）。"""
    # 复用 block_hide 得到扩展符号，再 Huffman；边信息仍用原 get_region 结构则不公平。
    # 简化：用原 DE 管线的 total_all 中 remaining 换成整图 Huffman 差量估计。
    # 更干净：跑 A/B hide，收集 total_new_err，Huffman 整字节 + 仍传深度/溢出表。
    image = img.astype(np.float32)
    height, width = image.shape
    prediction_errors, _, wrap, _, gf = img_pixel_predict_new(image, pred)
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin(gf, 0)
    crop = height // 8
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        A_err, A_index, A_hm, A_idx, A_hide, A_rem, _ = block_hide_info(
            prediction_errors[:crop], d, yuzhi, None)
        # 深度/溢出等 auc（不含 remaining）
        total_A_auc, _, _, _ = get_region_auc_info(A_idx, A_new_index := A_index, A_hm, d)
        B_prefix = gf_str + first_pix_bin + wrap_bin + "0" * 44  # 占位长度，仅影响载荷前缀消耗
        # 正确：先按原方式算 A 全长再喂 B
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        A_err, A_index, A_hm, A_idx, A_hide, A_rem, _ = block_hide_info(
            prediction_errors[:crop], d, yuzhi, None)
        total_A_auc, _, _, _ = get_region_auc_info(A_idx, A_index, A_hm, d)
        # 用字节 Huffman 替代 A_rem
        syms_A = A_err.astype(np.int64).ravel().tolist()
        stream_A, _, table_A = huffman_encode_stream(syms_A)
        A_payload = dec2bin_fixed_length(len(total_A_auc), 22) + total_A_auc + stream_A
        total_all_A = A_payload
        all_need_A = gf_str + first_pix_bin + wrap_bin + dec2bin_fixed_length(len(total_all_A), 22) + total_all_A
        B_err, B_index, B_hm, B_idx, B_hide, B_rem, _ = block_hide_info(
            prediction_errors[crop:], d, yuzhi, all_need_A)
        total_B_auc, _, _, _ = get_region_auc_info(B_idx, B_index, B_hm, d)
        syms_B = B_err.astype(np.int64).ravel().tolist()
        stream_B, _, table_B = huffman_encode_stream(syms_B)
        total_all_B = dec2bin_fixed_length(len(total_B_auc), 22) + total_B_auc + stream_B
        side_tables = table_A + table_B
        hide = height * width * 8 - len(total_all_A) - len(total_all_B) + A_hide + B_hide - side_tables
    return round(hide / (height * width), 4)


def rate_de_arith_index_bound(img, pred, yuzhi=33, d=16):
    """DE 后索引用熵下界代替 Huffman（理想算术码），余位仍原样。"""
    image = img.astype(np.float32)
    height, width = image.shape
    prediction_errors, _, wrap, _, gf = img_pixel_predict_new(image, pred)
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin(gf, 0)
    crop = height // 8

    def region_cost(region, auc_prefix):
        err, index, hm, idx, hide, rem, _ = block_hide_info(region, d, yuzhi, auc_prefix)
        auc, _, _, _ = get_region_auc_info(idx, index, hm, d)
        # 索引熵
        flat = index.astype(np.int64).ravel()
        cnt = Counter(flat.tolist())
        n = len(flat)
        ent = 0.0
        for c in cnt.values():
            p = c / n
            ent -= p * math.log2(p)
        index_bits = ent * n + 9 * 16  # 粗糙概率模型开销
        rem_bits = len(rem)
        desc = 22 + len(auc) + index_bits + rem_bits
        return desc, hide

    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        dA, hA = region_cost(prediction_errors[:crop], None)
        # 构造 A 前缀长度占位
        all_need_len = len(gf_str) + len(first_pix_bin) + len(wrap_bin) + 22 + int(dA)
        # 重新：需要真实 all_need_A 字符串长度
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        A_err, A_index, A_hm, A_idx, A_hide, A_rem, _ = block_hide_info(
            prediction_errors[:crop], d, yuzhi, None)
        total_A_auc, _, _, _ = get_region_auc_info(A_idx, A_index, A_hm, d)
        flat = A_index.astype(np.int64).ravel()
        cnt = Counter(flat.tolist())
        n = len(flat)
        ent = -sum((c / n) * math.log2(c / n) for c in cnt.values())
        A_desc = 22 + len(total_A_auc) + ent * n + 9 * 16 + len(A_rem)
        all_need_A = gf_str + first_pix_bin + wrap_bin + dec2bin_fixed_length(int(A_desc), 22) + ("0" * int(A_desc))
        # B 的 hide 依赖前缀长度；用等长前缀
        B_err, B_index, B_hm, B_idx, B_hide, B_rem, _ = block_hide_info(
            prediction_errors[crop:], d, yuzhi, all_need_A)
        total_B_auc, _, _, _ = get_region_auc_info(B_idx, B_index, B_hm, d)
        flatb = B_index.astype(np.int64).ravel()
        nb = len(flatb)
        cntb = Counter(flatb.tolist())
        entb = -sum((c / nb) * math.log2(c / nb) for c in cntb.values())
        B_desc = 22 + len(total_B_auc) + entb * nb + 9 * 16 + len(B_rem)
        hide = height * width * 8 - A_desc - B_desc + A_hide + B_hide
    return round(hide / (height * width), 4)


# ---------- 区域 hybrid ----------
def rate_region_hybrid(pe, feature, img, pred):
    """
    每 64×64：比较局部 Zhang 净容量 与 局部 DE 净容量，取大者；
    附加 1 bit/区域标志 + 共享全局 Zhang 码表摊销。
    """
    H, W = pe.shape
    # 全局 Zhang 组与码表
    z_full = encode_image_zhang(pe, feature)
    # 逐区域
    gid, groups_raw = group_blocks(feature, pe)
    # 重建 group_meta（与 encode_image_zhang 相同逻辑的简化：直接用整图 Zhang EC 分解难）
    # 改用：对每个区域单独算 Zhang 局部 lg + 局部 DE
    pe_hat = nonneg_transform(pe)
    n2 = N2
    pe_gid = np.repeat(np.repeat(gid, n2, axis=0), n2, axis=1)

    # 全局每组 Huffman
    group_meta = {}
    table_bits_sum = 0
    for g, vals in groups_raw.items():
        arr = nonneg_transform(np.asarray(vals, dtype=np.int64))
        M = len(set(arr.tolist()))
        m = max(1, int(0.4 * M))
        seq = radix_remainder_sequence(arr, m)
        stream, codes, tbits = huffman_encode_stream(seq)
        group_meta[g] = {"m": m, "codes": codes}
        table_bits_sum += tbits

    ceil_log = math.ceil(math.log2(8 * N1 * N1))
    lf = 64 * math.ceil(math.log2(NT))
    Nr = (H // N1) * (W // N1)
    flags_bits = Nr  # 1 bit / region
    lGA_shared = Nr + ceil_log + 4 + 9 * NT + table_bits_sum  # Zhang 全局边信息（若至少一区用 Zhang）
    # DE 全局边信息近似 0（已含在区域核算）

    sum_ec = 0
    used_zhang = False
    rh, rw = H // N1, W // N1
    for ri in range(rh):
        for rj in range(rw):
            r0, c0 = ri * N1, rj * N1
            # Zhang lg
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
                        r = v - q * m
                        syms = [m + q, r]
                    for s in syms:
                        lg += len(codes[s])
            lIR_z = ceil_log + 0 + lf + lg
            EC_z = max(0, 8 * N1 * N1 - lIR_z) if lIR_z < 8 * N1 * N1 else 0

            # 局部 DE
            patch = pe[r0:r0 + N1, c0:c0 + N1]
            folded, wrap = zigzag_fold(patch)
            # 把 patch 当小图：需要假图像素？DE 只用 folded
            # 用假 img patch
            img_p = img[r0:r0 + N1, c0:c0 + N1]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    er_p = _de_rate_from_folded(img_p, folded, wrap, 33, 16)
                EC_d = er_p * (N1 * N1)
            except Exception:
                EC_d = 0

            if EC_z >= EC_d:
                sum_ec += EC_z
                used_zhang = True
            else:
                sum_ec += EC_d

    side = flags_bits + (lGA_shared if used_zhang else 0)
    # 若用 DE 的区域，其描述已在 EC_d 的 er 公式里扣过；Zhang 区域 EC 未扣 lGA
    # 近似：全局减 side
    er = (sum_ec - side) / HW
    return round(er, 4)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = np.load(CACHE, allow_pickle=True)

    # 特征缓存
    if os.path.isfile(FEAT_CACHE):
        feats = np.load(FEAT_CACHE)
        feat_map = {s: feats[s] for s in TEN}
        print("[feat] cache hit", flush=True)
    else:
        vgg = load_vgg_pool1(device)
        feat_map = {}
        for s in TEN:
            feat_map[s] = extract_fused_feature(bundle[f"{s}_img"], vgg, device)
            print(f"[feat] {s}", flush=True)
        np.savez_compressed(FEAT_CACHE, **feat_map)

    methods = []
    # 收集每图结果
    results = defaultdict(dict)

    for stem in TEN:
        img = bundle[f"{stem}_img"]
        pred = bundle[f"{stem}_pred"]
        pe = bundle[f"{stem}_err"].astype(np.int64)
        feat = feat_map[stem]
        print(f"\n==== {stem} ====", flush=True)

        def put(name, val):
            results[name][stem] = float(val)
            print(f"  {name:40s} {float(val):.4f}", flush=True)

        with contextlib.redirect_stdout(io.StringIO()):
            put("01_DE_paper", rate_de_paper(img, pred))

        z = encode_image_zhang(pe, feat)
        put("02_Zhang_encode", z["ER"])

        with contextlib.redirect_stdout(io.StringIO()):
            put("03_DE_ZhangFold", rate_de_zhang_fold(img, pred, pe))

        er, _, _ = encode_flat_huffman(pe, "paper")
        put("04_flatHuff_paperFold", er)
        er, _, _ = encode_flat_huffman(pe, "zhang")
        put("05_flatHuff_zhangFold", er)

        er, _, _ = encode_radix_huffman(pe, "zhang", use_group=False)
        put("06_radixHuff_nogroup", er)

        put("07_NZMSB_noDE", encode_nzmsb_no_de(pe))
        put("08_bitplane_rle", encode_bitplane_rle(pe))

        with contextlib.redirect_stdout(io.StringIO()):
            put("09_DE_byteHuff", rate_de_then_byte_huffman(img, pred))
        with contextlib.redirect_stdout(io.StringIO()):
            put("10_DE_arithIndex_bound", rate_de_arith_index_bound(img, pred))

        put("11_oracle_max_DE_Zhang", max(results["01_DE_paper"][stem], results["02_Zhang_encode"][stem]))

        try:
            put("12_region_hybrid", rate_region_hybrid(pe, feat, img, pred))
        except Exception as e:
            put("12_region_hybrid", -1)
            print(f"  [hybrid fail] {e}", flush=True)

        # DE 不同 T
        for T in (30, 35, 38):
            with contextlib.redirect_stdout(io.StringIO()):
                put(f"13_DE_T{T}", rate_de_paper(img, pred, yuzhi=T))

        # Zhang fold + radix + group 已在 02
        # 组合：Zhang 非负后走 NZMSB 无 DE
        arr = nonneg_transform(pe)
        # clip to 255 with wrap count
        wrap = []
        a2 = arr.copy()
        over = a2 > 255
        if np.any(over):
            ys, xs = np.where(over)
            wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
            a2 = a2.copy()
            a2[over] -= 256
        # 假装是 folded 图做 NZ no DE
        idxs, rem_bits = [], 0
        for v in a2.ravel():
            iota, rem = get_first_index(int(np.clip(v, 0, 255)))
            idxs.append(int(iota))
            rem_bits += len(rem)
        freq = Counter(idxs)
        tree = build_huffman_tree(dict(freq))
        codes = build_huffman_codes(tree)
        if len(codes) == 1:
            k = next(iter(codes))
            if codes[k] == "":
                codes[k] = "0"
        stream = sum(len(codes[i]) for i in idxs)
        table = 10 + 9 + sum(4 + len(c) for c in codes.values())
        wrap_bits = len(get_first_over_256_info(wrap)) if wrap else 1
        put("14_ZhangFold_NZMSB_noDE", er_from_desc(table + stream + rem_bits, wrap_bits))

    # 汇总
    print("\n===== 平均嵌入率排序 =====", flush=True)
    rows = []
    for name, per in results.items():
        vals = [per[s] for s in TEN if s in per and per[s] >= 0]
        if len(vals) < len(TEN):
            continue
        avg = float(np.mean(vals))
        rows.append((name, avg, per))
    rows.sort(key=lambda x: -x[1])
    base = next(r for r in rows if r[0] == "01_DE_paper")[1]
    for i, (name, avg, _) in enumerate(rows, 1):
        mark = " ***" if avg > base + 1e-9 else ""
        print(f"{i:2d} {name:40s} {avg:8.4f}  Δ={avg-base:+.4f}{mark}", flush=True)

    best_name, best_avg, best_per = rows[0]
    print(f"\n最佳: {best_name} = {best_avg:.4f} (基线 DE={base:.4f})", flush=True)
    if best_avg > base + 1e-9:
        print("逐图:", flush=True)
        for s in TEN:
            print(f"  {s:10s} DE={results['01_DE_paper'][s]:.4f} -> {best_per[s]:.4f} "
                  f"({best_per[s]-results['01_DE_paper'][s]:+.4f})")

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        fields = ["method", "avg"] + list(TEN) + ["delta_vs_DE"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for name, avg, per in rows:
            row = {"method": name, "avg": round(avg, 4), "delta_vs_DE": round(avg - base, 4)}
            for s in TEN:
                row[s] = round(per[s], 4)
            w.writerow(row)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
