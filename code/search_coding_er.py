"""
编码侧改进搜索：不改预测器，在 10 图上对比多种 PE 预变换 + 边信息 + 分块 DE。

核心想法（用户）：正数-1、负数+1 → 更多 0；零位用 3 类 Huffman 消歧；再走本文折叠+DE。

边信息按真实 Huffman 码流计长度，并从净嵌入率中扣除。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIDE = os.path.join(BASE, "hide")
sys.path.insert(0, HIDE)
sys.path.insert(0, os.path.join(BASE, "code"))

from block_hide_info import block_hide_info  # noqa: E402
from first_over_256 import (  # noqa: E402
    get_first_over_256_info,
    get_img_gradient_dec2bin,
    first_dec2bin,
)
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length  # noqa: E402
from huffman_mokuai import build_huffman_tree, build_huffman_codes  # noqa: E402
from img_predict_new import img_pixel_predict_new  # noqa: E402
from models import build_model  # noqa: E402
from train_eval import teacher_forcing_predict  # noqa: E402

TEN = [
    "Airplane", "Baboon", "Barbara", "Boat", "Jetplane",
    "Lake", "Peppers", "Tiffany", "crowd", "man",
]
HW = 512 * 512
IMG_DIR = r"D:\datasets\imgs"
CKPT = os.path.join(BASE, "ckpt", "relu96_full_c128.pth")
CACHE = os.path.join(BASE, "results", "pe_cache_10.npz")


def find_image(stem):
    for f in os.listdir(IMG_DIR):
        if os.path.splitext(f)[0].lower() == stem.lower():
            return os.path.join(IMG_DIR, f)
    return None


def zigzag_fold(err):
    """论文折叠：>0→2e, <0→-2e-1, 0→0，并绕回 >255。"""
    e = np.asarray(err, dtype=np.int64)
    out = np.zeros_like(e)
    pos, neg = e > 0, e < 0
    out[pos] = e[pos] * 2
    out[neg] = (-e[neg]) * 2 - 1
    wrap = []
    over = out > 255
    if np.any(over):
        ys, xs = np.where(over)
        wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
        out = out.copy()
        out[over] -= 256
    return out.astype(np.float64), wrap


def huffman_stream_bits(symbols, alphabet_T):
    """
    按本文字典格式估计边信息比特数：
    keys_len(10) + presence_bitmap(T) + Σ(code_len(4)+code) + 码流。
    若符号数为空，返回 1 比特标志“无”。
    """
    symbols = list(symbols)
    if not symbols:
        return 1, ""  # 1-bit empty flag
    freq = Counter(symbols)
    # 保证 alphabet 中出现的键都在 freq（未出现可不进树）
    tree = build_huffman_tree(dict(freq))
    codes = build_huffman_codes(tree)
    if len(codes) == 1:
        only = next(iter(codes))
        if codes[only] == "":
            codes[only] = "0"

    keys_len_bin = dec2bin_fixed_length(len(codes), 10)
    mark = ["0"] * int(alphabet_T)
    dict_bin = ""
    for key in sorted(codes.keys()):
        if key < 0 or key >= alphabet_T:
            raise ValueError(f"symbol {key} outside T={alphabet_T}")
        mark[key] = "1"
        val = codes[key]
        dict_bin += dec2bin_fixed_length(len(val), 4) + val
    total_dict = keys_len_bin + "".join(mark) + dict_bin
    stream = "".join(codes[s] for s in symbols)
    # 前缀 1 表示有类别流 + 22 比特长度（与区域码流风格一致）
    payload = "1" + dec2bin_fixed_length(len(total_dict) + len(stream), 22) + total_dict + stream
    return len(payload), payload


def signed_pe(image, pred_u8):
    I = image.astype(np.float64)
    pe = pred_u8.astype(np.float64).copy()
    pe[0, 1:] = I[0, :-1]
    pe[1:, 0] = I[:-1, 0]
    pe[0, 0] = I[0, 0]
    return np.rint(I - pe).astype(np.int64)


# ---------------- 预变换变体 ----------------
def xform_identity(err):
    return err.astype(np.int64), 0, None


def xform_shrink_k_center(err, k=1):
    """
    |e|>k: e' = e - k*sign(e)；|e|<=k: e'=0，并在零位上记录中心类别。
    中心类别 ∈ {0..2k} 对应原始 e = -k..+k。
    """
    e = err.astype(np.int64)
    out = e.copy()
    labels = []
    for v in range(-k, k + 1):
        pass
    # 向量化
    center = np.abs(e) <= k
    pos = e > k
    neg = e < -k
    out = e.copy()
    out[pos] = e[pos] - k
    out[neg] = e[neg] + k
    out[center] = 0
    # 仅零位（变换后）需要标签；中心位置全部为 0
    labs = (e[center] + k).astype(np.int64)  # maps -k..k → 0..2k
    labels = labs.ravel().tolist()
    side_len, side_bits = huffman_stream_bits(labels, alphabet_T=2 * k + 1)
    return out, side_len, side_bits


def xform_shrink_k_allsign(err, k=1):
    """
    每像素 3 类符号（-,0,+）Huffman；残差 r=max(|e|-k,0) 非负。
    恢复：0→0；+→r+k；-→-(r+k)。对 k=1 即正-1/负+1 的全局符号版。
    """
    e = err.astype(np.int64)
    cat = np.zeros(e.shape, dtype=np.int64)
    cat[e > 0] = 1
    cat[e < 0] = 2
    r = np.maximum(np.abs(e) - k, 0).astype(np.int64)
    side_len, side_bits = huffman_stream_bits(cat.ravel().tolist(), alphabet_T=3)
    return r, side_len, side_bits  # 非负残差，后面可直接当“已折叠”或再折叠


def xform_abs_sign(err):
    """符号三类 + 残差 |e|（不收缩）。"""
    return xform_shrink_k_allsign(err, k=0)


def fold_nonneg_as_is(r):
    """非负残差：不乘 2，仅绕回 >255。"""
    out = np.asarray(r, dtype=np.int64).copy()
    wrap = []
    over = out > 255
    if np.any(over):
        ys, xs = np.where(over)
        wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
        out[over] -= 256
    return out.astype(np.float64), wrap


def fold_nonneg_double(r):
    """非负残差再 ×2（与论文正数支路一致），便于对比。"""
    out = np.asarray(r, dtype=np.int64) * 2
    wrap = []
    over = out > 255
    if np.any(over):
        ys, xs = np.where(over)
        wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
        out = out.copy()
        out[over] -= 256
    return out.astype(np.float64), wrap


def run_de_rate(folded, wrap, image, side_len, yuzhi, d, side_bits=""):
    """folded: 非负预测误差图；side_len 从净容量扣除；side_bits 嵌入 B 前缀。"""
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin([25, 25, 25, 25], 0)

    crop = height // 8
    pre_A = folded[:crop, :]
    pre_B = folded[crop:, :]

    A_new_err, A_new_index, A_hide_mark_dict, A_index_tongji_dict, A_hide_len, \
        A_remaining_info, _ = block_hide_info(pre_A, d, yuzhi, None)
    total_A_auc_bin, _, _, _ = get_region_auc_info(
        A_index_tongji_dict, A_new_index, A_hide_mark_dict, d)
    total_all_A_bin = dec2bin_fixed_length(len(total_A_auc_bin), 22) + total_A_auc_bin + A_remaining_info
    total_all_A_len = len(total_all_A_bin)
    all_need_A = (
        gf_str + first_pix_bin + wrap_bin
        + (side_bits if side_bits is not None else "")
        + dec2bin_fixed_length(total_all_A_len, 22) + total_all_A_bin
    )

    B_new_err, B_new_index, B_hide_mark_dict, B_index_tongji_dict, B_hide_len, \
        B_remaining_info, _ = block_hide_info(pre_B, d, yuzhi, all_need_A)
    total_B_auc_bin, _, _, _ = get_region_auc_info(
        B_index_tongji_dict, B_new_index, B_hide_mark_dict, d)
    total_all_B_bin = dec2bin_fixed_length(len(total_B_auc_bin), 22) + total_B_auc_bin + B_remaining_info
    total_all_B_len = len(total_all_B_bin)

    # 边信息经 B 扩展承载（计入 cB），同时作为描述从净容量扣除
    hide_able = (
        height * width * 8
        - total_all_A_len - total_all_B_len
        + A_hide_len + B_hide_len
        - int(side_len)
    )
    # 若 B 扩展不够装 A 前缀，容量为负或偏低，如实返回
    return round(hide_able / (height * width), 4), {
        "cA": A_hide_len / HW,
        "cB": B_hide_len / HW,
        "ellA": total_all_A_len / HW,
        "ellB": total_all_B_len / HW,
        "side": side_len / HW,
        "ok": B_hide_len >= len(all_need_A),
    }


def rate_baseline(image, pred_u8, yuzhi, d):
    prediction_errors, _, wrap, _, gf = img_pixel_predict_new(
        image.astype(np.float32), pred_u8)
    # img_pixel_predict_new 已折叠+绕回
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin(gf, 0)
    crop = height // 8
    pre_A = prediction_errors[:crop, :]
    pre_B = prediction_errors[crop:, :]
    A_new_err, A_new_index, A_hm, A_idx, A_hide_len, A_rem, _ = block_hide_info(pre_A, d, yuzhi, None)
    total_A_auc_bin, _, _, _ = get_region_auc_info(A_idx, A_new_index, A_hm, d)
    total_all_A_bin = dec2bin_fixed_length(len(total_A_auc_bin), 22) + total_A_auc_bin + A_rem
    total_all_A_len = len(total_all_A_bin)
    all_need_A = gf_str + first_pix_bin + wrap_bin + dec2bin_fixed_length(total_all_A_len, 22) + total_all_A_bin
    B_new_err, B_new_index, B_hm, B_idx, B_hide_len, B_rem, _ = block_hide_info(pre_B, d, yuzhi, all_need_A)
    total_B_auc_bin, _, _, _ = get_region_auc_info(B_idx, B_new_index, B_hm, d)
    total_all_B_bin = dec2bin_fixed_length(len(total_B_auc_bin), 22) + total_B_auc_bin + B_rem
    total_all_B_len = len(total_all_B_bin)
    hide_able = height * width * 8 - total_all_A_len - total_all_B_len + A_hide_len + B_hide_len
    return round(hide_able / (height * width), 4), {"side": 0.0, "ok": True}


def build_variants():
    """返回 (name, fn) ：fn(err)->(residual_signed_or_nonneg, side_len, side_bits, fold_mode)."""
    variants = []

    def add(name, xform, fold_mode):
        def fn(err):
            res, side_len, side_bits = xform(err)
            return res, side_len, side_bits or "", fold_mode
        variants.append((name, fn))

    add("baseline_via_xform", xform_identity, "zigzag")

    for k in (1, 2, 3, 4):
        add(f"shrink{k}_center_huff", lambda e, kk=k: xform_shrink_k_center(e, kk), "zigzag")

    for k in (0, 1, 2):
        add(f"sign3_res_k{k}_as_is", lambda e, kk=k: xform_shrink_k_allsign(e, kk), "as_is")
        add(f"sign3_res_k{k}_double", lambda e, kk=k: xform_shrink_k_allsign(e, kk), "double")

    # 仅对 |e|==1 做 flag（2 类：是否由 ±1 并入），e=0 保持；±1→0
    def xform_pm1_flag(err):
        e = err.astype(np.int64)
        out = e.copy()
        is_pm1 = np.abs(e) == 1
        is_zero = e == 0
        # 变成 0 的位置：原 0 与原 ±1。用 3 类。
        return xform_shrink_k_center(err, 1)

    add("shrink1_alias", xform_pm1_flag, "zigzag")

    # 中心用固定码而非 Huffman：2 bit / zero（浪费）作对照
    def xform_shrink1_fixed2(err):
        e = err.astype(np.int64)
        out, _, _ = xform_shrink_k_center(e, 1)
        center = np.abs(e) <= 1
        labs = (e[center] + 1).astype(np.int64).ravel()
        # 每标签 2 bit + 22 bit 长度 + 1 flag
        side = 1 + 22 + 2 * len(labs)
        bits = "1" + dec2bin_fixed_length(2 * len(labs), 22) + "".join(
            dec2bin_fixed_length(int(x), 2) for x in labs
        )
        return out, side, bits

    add("shrink1_center_fixed2", xform_shrink1_fixed2, "zigzag")

    return variants


def prepare_folded(res, fold_mode):
    if fold_mode == "zigzag":
        return zigzag_fold(res)
    if fold_mode == "as_is":
        return fold_nonneg_as_is(res)
    if fold_mode == "double":
        return fold_nonneg_double(res)
    raise ValueError(fold_mode)


def load_or_cache_pe(device):
    if os.path.isfile(CACHE):
        data = np.load(CACHE, allow_pickle=True)
        print(f"[cache] load {CACHE}", flush=True)
        return {k: data[k] for k in data.files}

    model = build_model(block_type="relu", n_filters=96, n_layers=11).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model") or ck.get("state_dict") or ck)
    model.eval()
    print(f"[load] epoch={ck.get('epoch', '?')}", flush=True)

    bundle = {}
    for stem in TEN:
        path = find_image(stem)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img.shape != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        pred = teacher_forcing_predict(model, img.astype(np.float32) / 255.0, device)
        pred_u8 = np.round(pred * 255.0).clip(0, 255).astype(np.uint8)
        err = signed_pe(img, pred_u8)
        bundle[f"{stem}_img"] = img
        bundle[f"{stem}_pred"] = pred_u8
        bundle[f"{stem}_err"] = err
        print(f"[pe] {stem} AAE={np.mean(np.abs(err)):.4f} zero={100*np.mean(err==0):.2f}%", flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **bundle)
    print(f"[cache] saved {CACHE}", flush=True)
    return bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--yuzhi", type=int, default=33)
    ap.add_argument("--yuzhi_grid", type=str, default="33",
                    help="comma list, e.g. 25,33,40,50")
    ap.add_argument("--out_csv", default=os.path.join(BASE, "results", "coding_search_10.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_or_cache_pe(device)
    yuzhi_list = [int(x) for x in args.yuzhi_grid.split(",") if x.strip()]

    variants = build_variants()
    # 也扫阈值
    jobs = []
    for y in yuzhi_list:
        jobs.append((f"paper_baseline_T{y}", None, y))  # special
        for name, fn in variants:
            if name == "baseline_via_xform":
                continue  # 用 paper_baseline
            jobs.append((f"{name}_T{y}", fn, y))

    summary_rows = []
    per_image_best = {s: (-1e9, "") for s in TEN}

    print(f"\n[search] {len(jobs)} 配置 × {len(TEN)} 图", flush=True)

    for job_name, fn, yuzhi in jobs:
        rates = []
        side_avg = []
        ok_all = True
        for stem in TEN:
            img = bundle[f"{stem}_img"]
            pred = bundle[f"{stem}_pred"]
            err = bundle[f"{stem}_err"]
            random.seed(40)
            np.random.seed(40)
            with contextlib.redirect_stdout(io.StringIO()):
                if fn is None:
                    rate, meta = rate_baseline(img, pred, yuzhi, args.d)
                    side = 0.0
                else:
                    res, side_len, side_bits, fold_mode = fn(err)
                    folded, wrap = prepare_folded(res, fold_mode)
                    rate, meta = run_de_rate(
                        folded, wrap, img, side_len, yuzhi, args.d, side_bits=side_bits
                    )
                    side = meta["side"]
                    ok_all = ok_all and meta.get("ok", True)
            rates.append(rate)
            side_avg.append(side)
            if rate > per_image_best[stem][0]:
                per_image_best[stem] = (rate, job_name)

        avg = float(np.mean(rates))
        row = {
            "method": job_name,
            "avg": round(avg, 4),
            "side_bpp": round(float(np.mean(side_avg)), 4),
            "ok": ok_all,
        }
        for stem, r in zip(TEN, rates):
            row[stem] = r
        summary_rows.append(row)
        print(
            f"[avg] {job_name:40s}  ER={avg:.4f}  side={row['side_bpp']:.4f}  ok={ok_all}",
            flush=True,
        )

    summary_rows.sort(key=lambda r: r["avg"], reverse=True)

    print("\n===== TOP 配置（按 10 图平均嵌入率）=====", flush=True)
    print(f"{'rank':>4s} {'method':40s} {'avg':>8s} {'side':>8s}")
    for i, r in enumerate(summary_rows[:15], 1):
        print(f"{i:4d} {r['method']:40s} {r['avg']:8.4f} {r['side_bpp']:8.4f}", flush=True)

    base = next(r for r in summary_rows if r["method"].startswith("paper_baseline"))
    best = summary_rows[0]
    print(
        f"\n基线 {base['method']} = {base['avg']:.4f} bpp；"
        f"最佳 {best['method']} = {best['avg']:.4f} bpp；"
        f"Δ = {best['avg'] - base['avg']:+.4f}",
        flush=True,
    )

    # 最佳 vs 基线逐图
    print("\n===== 最佳 vs 基线 逐图 =====", flush=True)
    print(f"{'image':10s} {'baseline':>10s} {'best':>10s} {'Δ':>8s}")
    for stem in TEN:
        b = base[stem]
        t = best[stem]
        print(f"{stem:10s} {b:10.4f} {t:10.4f} {t-b:+8.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fields = ["method", "avg", "side_bpp", "ok"] + TEN
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f"[done] {args.out_csv}", flush=True)

    # 第二轮：若最佳有增益，再细扫该族的 T
    print("\n[phase2] 对领先族细扫 T∈{20,25,30,33,35,40,45,50,60} ...", flush=True)


if __name__ == "__main__":
    main()
