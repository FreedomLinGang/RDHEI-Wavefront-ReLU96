"""
对比：论文现行（先折叠→再分块扩展） vs 先分块扩展→再非负映射。

扩展后再映射：
  正数 e>0 : 2e - 1
  负数 e<0 : 2*|e| + 1
  零       : 0

因「正 2e-1」与「负 2|e|+1」同为奇数会冲突（如 2→3 与 -1→3），
同时给出可逆改写 bijective：负数为 2*|e|（偶数）。

工作点：d=16, T=33；10 幅标准图；ReLU-96 full c128。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE_DIR)
HIDE_DIR = os.path.join(ROOT, "hide")
sys.path.insert(0, HIDE_DIR)
sys.path.insert(0, BASE_DIR)

from block_hide_info import block_hide_info  # noqa: E402
from first_over_256 import get_first_over_256_info, get_img_gradient_dec2bin, first_dec2bin  # noqa: E402
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length  # noqa: E402
from hide_utils import get_first_index  # noqa: E402
from img_predict_new import img_pixel_predict_new  # noqa: E402
from models import build_model  # noqa: E402
from train_eval import teacher_forcing_predict  # noqa: E402

TEN_IMAGES = [
    "Airplane", "Baboon", "Barbara", "Boat", "Jetplane",
    "Lake", "Peppers", "Tiffany", "crowd", "man",
]


# ---------- 非负映射 ----------
def fold_literal(e):
    e = np.asarray(e, dtype=np.int64)
    out = np.zeros_like(e)
    pos, neg = e > 0, e < 0
    out[pos] = e[pos] * 2 - 1
    out[neg] = (-e[neg]) * 2 + 1
    return out


def inv_literal(m):
    """非双射：奇数按正数逆；偶数按负数逆（literal 正常不产生偶数）。"""
    m = np.asarray(m, dtype=np.int64)
    out = np.zeros_like(m)
    odd = (m % 2) == 1
    even = (m % 2) == 0
    out[odd] = (m[odd] + 1) // 2
    out[even] = -(m[even] // 2)
    out[m == 0] = 0
    return out


def fold_bijective(e):
    e = np.asarray(e, dtype=np.int64)
    out = np.zeros_like(e)
    pos, neg = e > 0, e < 0
    out[pos] = e[pos] * 2 - 1
    out[neg] = (-e[neg]) * 2
    return out


def inv_bijective(m):
    m = np.asarray(m, dtype=np.int64)
    out = np.zeros_like(m)
    odd = (m % 2) == 1
    even = (m % 2) == 0
    out[odd] = (m[odd] + 1) // 2
    out[even] = -(m[even] // 2)
    out[m == 0] = 0
    return out


def raw_signed_errors(image, pred_uint8):
    I = image.astype(np.float64)
    pe = pred_uint8.astype(np.float64).copy()
    pe[0, 1:] = I[0, :-1]
    pe[1:, 0] = I[:-1, 0]
    pe[0, 0] = I[0, 0]
    err = np.rint(I - pe).astype(np.int64)
    return err, pe


def apply_initial_wrap(err, fold_fn, inv_fn):
    """若 fold(e)>255，记入 W，并在有符号域做幅度 -128 绕回。"""
    del inv_fn  # 绕回直接在有符号域完成，避免 literal 非双射逆映射
    folded = fold_fn(err)
    wrap = []
    work = err.astype(np.float64).copy()
    over = folded > 255
    if np.any(over):
        ys, xs = np.where(over)
        wrap = [[int(y), int(x)] for y, x in zip(ys, xs)]
        work = _wrap_signed_after_overflow(work, over)
    return work, wrap


def _wrap_signed_after_overflow(tent, over_mask):
    """fold≈2|e| 时，折叠值减 256 等价于有符号幅度减 128。"""
    out = tent.copy()
    pos_over = over_mask & (out > 0)
    neg_over = over_mask & (out < 0)
    # out==0 不会 fold>255
    out[pos_over] -= 128
    out[neg_over] += 128
    return out


def block_hide_expand_then_fold(signed_vals, d, yuzhi, auc_info_mark, fold_fn, inv_fn):
    """有符号域多轮扩展；每轮用 fold(2v+b)>255 判溢出；全部轮次结束后再 fold 成编码符号。"""
    height, width = signed_vals.shape
    lens = height * width * 8

    if auc_info_mark is None:
        secret_info = np.random.randint(0, 2, size=lens)
    else:
        extra = np.random.randint(0, 2, size=lens)
        prefix = [int(b) for b in auc_info_mark]
        secret_info = np.array(prefix + extra.tolist())

    total_new_err = np.zeros((height, width))
    total_new_index = np.zeros((height, width))
    new_index_stats = defaultdict(int)
    new_remaining_info = ""
    hide_infor_str = ""
    mark_hide = d * d
    mark_count = 0
    total_hide_mark_dict = {}
    hide_info_len = 0

    blocks_h, blocks_w = height // d, width // d
    for i in range(blocks_h):
        for j in range(blocks_w):
            crop = signed_vals[i * d:(i + 1) * d, j * d:(j + 1) * d].astype(np.float64).copy()
            hide_over_dict = {}
            for k in range(8):
                bits = secret_info[mark_count * mark_hide:(mark_count + 1) * mark_hide]
                bit_map = bits.reshape(d, d)
                tent = crop * 2.0 + bit_map
                folded = fold_fn(np.rint(tent).astype(np.int64))
                over_mask = folded > 255
                flat_over = np.where(over_mask.flatten())[0]
                len_over = int(len(flat_over))
                if len_over > yuzhi:
                    hide_over_dict["k"] = k
                    break

                # 有符号域绕回，下一轮继续扩展；不在中途变成非负
                crop = _wrap_signed_after_overflow(tent, over_mask)

                hide_infor_str += "".join(map(str, bits))
                hide_info_len += d * d
                hide_over_dict[k] = len_over
                if len_over:
                    diff = np.diff(flat_over)
                    hide_over_dict[str(k)] = list(np.insert(diff, 0, flat_over[0]))
                hide_over_dict["k"] = k + 1
                mark_count += 1

            # 全部扩展结束后再映射为非负符号
            final_syms = fold_fn(np.rint(crop).astype(np.int64))
            # 理论上绕回后应 ∈[0,255]；极端舍入时截断
            if np.any(final_syms > 255):
                final_syms = final_syms.copy()
                final_syms[final_syms > 255] -= 256
            final_syms = np.clip(final_syms, 0, 255)

            temp_idx = np.zeros((d, d))
            temp_err = np.zeros((d, d))
            for idx, val in enumerate(final_syms.flatten()):
                m, n = divmod(idx, d)
                nz, rem = get_first_index(int(val))
                new_index_stats[nz] += 1
                temp_idx[m, n] = nz
                new_remaining_info += rem
                temp_err[m, n] = val
            total_new_index[i * d:(i + 1) * d, j * d:(j + 1) * d] = temp_idx
            total_new_err[i * d:(i + 1) * d, j * d:(j + 1) * d] = temp_err
            total_hide_mark_dict[str((i, j))] = hide_over_dict

    return (
        total_new_err, total_new_index, total_hide_mark_dict, new_index_stats,
        hide_info_len, new_remaining_info, hide_infor_str,
    )


def rate_from_parts(height, width, gf_str, first_pix_bin, wrap_bin, values, yuzhi, d,
                    hide_fn):
    crop = height // 8
    pre_A, pre_B = values[:crop, :], values[crop:, :]

    A_new_err, A_new_index, A_hide_mark_dict, A_index_tongji_dict, A_hide_len, \
        A_remaining_info, _ = hide_fn(pre_A, d, yuzhi, None)
    total_A_auc_bin, _, _, _ = get_region_auc_info(
        A_index_tongji_dict, A_new_index, A_hide_mark_dict, d)
    total_all_A_bin = dec2bin_fixed_length(len(total_A_auc_bin), 22) + total_A_auc_bin + A_remaining_info
    total_all_A_len = len(total_all_A_bin)
    all_need_A = gf_str + first_pix_bin + wrap_bin + \
        dec2bin_fixed_length(total_all_A_len, 22) + total_all_A_bin

    B_new_err, B_new_index, B_hide_mark_dict, B_index_tongji_dict, B_hide_len, \
        B_remaining_info, _ = hide_fn(pre_B, d, yuzhi, all_need_A)
    total_B_auc_bin, _, _, _ = get_region_auc_info(
        B_index_tongji_dict, B_new_index, B_hide_mark_dict, d)
    total_all_B_bin = dec2bin_fixed_length(len(total_B_auc_bin), 22) + total_B_auc_bin + B_remaining_info
    total_all_B_len = len(total_all_B_bin)

    hide_able = height * width * 8 - total_all_A_len - total_all_B_len + A_hide_len + B_hide_len
    return round(hide_able / (height * width), 4)


def rate_paper(image, pred_uint8, yuzhi, d):
    """现行管线：img_pixel_predict_new（先折叠）+ block_hide_info。"""
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    prediction_errors, _, wrap_coords, _, gf = img_pixel_predict_new(
        image.astype(np.float32), pred_uint8)
    wrap_bin = get_first_over_256_info(wrap_coords)
    gf_str = get_img_gradient_dec2bin(gf, 0)

    def hide_fn(region, dd, yy, auc):
        return block_hide_info(region, dd, yy, auc)

    return rate_from_parts(
        height, width, gf_str, first_pix_bin, wrap_bin,
        prediction_errors, yuzhi, d, hide_fn,
    )


def rate_expand_first(image, pred_uint8, yuzhi, d, fold_fn, inv_fn):
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    err, _ = raw_signed_errors(image, pred_uint8)
    signed, wrap = apply_initial_wrap(err, fold_fn, inv_fn)
    wrap_bin = get_first_over_256_info(wrap)
    gf_str = get_img_gradient_dec2bin([25, 25, 25, 25], 0)

    def hide_fn(region, dd, yy, auc):
        return block_hide_expand_then_fold(region, dd, yy, auc, fold_fn, inv_fn)

    return rate_from_parts(
        height, width, gf_str, first_pix_bin, wrap_bin,
        signed, yuzhi, d, hide_fn,
    )


def find_image(img_dir, stem):
    for f in os.listdir(img_dir):
        if os.path.splitext(f)[0].lower() == stem.lower():
            return os.path.join(img_dir, f)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "ckpt", "relu96_full_c128.pth"))
    ap.add_argument("--img_dir", default=r"D:\datasets\imgs")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--yuzhi", type=int, default=33)
    ap.add_argument("--out_csv",
                    default=os.path.join(ROOT, "results", "expand_then_fold_10.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(block_type="relu", n_filters=96, n_layers=11).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model") or ck.get("state_dict") or ck)
    model.eval()
    print(f"[load] {args.ckpt} epoch={ck.get('epoch', '?')} device={device}", flush=True)

    rows = []
    for stem in TEN_IMAGES:
        path = find_image(args.img_dir, stem)
        if not path:
            print(f"[skip] {stem}", flush=True)
            continue
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img.shape != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        pred = teacher_forcing_predict(model, img.astype(np.float32) / 255.0, device)
        pred_u8 = np.round(pred * 255.0).clip(0, 255).astype(np.uint8)

        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            r_paper = rate_paper(img, pred_u8, args.yuzhi, args.d)
        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            r_lit = rate_expand_first(img, pred_u8, args.yuzhi, args.d, fold_literal, inv_literal)
        random.seed(40); np.random.seed(40)
        with contextlib.redirect_stdout(io.StringIO()):
            r_bij = rate_expand_first(img, pred_u8, args.yuzhi, args.d, fold_bijective, inv_bijective)

        rows.append({"image": stem, "paper": r_paper, "literal": r_lit, "bijective": r_bij})
        print(f"[rate] {stem:10s} paper={r_paper:.4f}  literal={r_lit:.4f}  bijective={r_bij:.4f}",
              flush=True)

    print("\n===== 10 图嵌入率（bpp）=====", flush=True)
    print(f"{'image':10s} {'paper':>8s} {'literal':>8s} {'bijective':>10s} {'Δlit':>8s} {'Δbij':>8s}")
    for r in rows:
        print(f"{r['image']:10s} {r['paper']:8.4f} {r['literal']:8.4f} {r['bijective']:10.4f} "
              f"{r['literal']-r['paper']:+8.4f} {r['bijective']-r['paper']:+8.4f}")
    avg_p = float(np.mean([r["paper"] for r in rows]))
    avg_l = float(np.mean([r["literal"] for r in rows]))
    avg_b = float(np.mean([r["bijective"] for r in rows]))
    print(f"{'AVERAGE':10s} {avg_p:8.4f} {avg_l:8.4f} {avg_b:10.4f} "
          f"{avg_l-avg_p:+8.4f} {avg_b-avg_p:+8.4f}")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "image", "paper", "literal", "bijective", "delta_literal", "delta_bijective"])
        w.writeheader()
        for r in rows:
            w.writerow({
                "image": r["image"], "paper": r["paper"], "literal": r["literal"],
                "bijective": r["bijective"],
                "delta_literal": round(r["literal"] - r["paper"], 4),
                "delta_bijective": round(r["bijective"] - r["paper"], 4),
            })
        w.writerow({
            "image": "AVERAGE", "paper": round(avg_p, 4), "literal": round(avg_l, 4),
            "bijective": round(avg_b, 4),
            "delta_literal": round(avg_l - avg_p, 4),
            "delta_bijective": round(avg_b - avg_p, 4),
        })
    print(f"[done] {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
