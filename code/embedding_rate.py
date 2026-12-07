"""
使用训练好的 Gated 模型，计算 13 张 512x512 图像的 RDH 嵌入率（bpp）及平均值。

复用原「信息隐藏代码」的编码管线（预测误差 zigzag 映射 + 16x16 分块 LSB 扩展嵌入 +
索引 Huffman 辅助信息编码），仅把「预测图」替换为本 Gated 模型的 Teacher-Forcing 输出。

用法: python embedding_rate.py [--ckpt results/gated_best.pth]
"""
import os
import sys
import argparse
import contextlib
import io

import numpy as np
import cv2
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HIDE_DIR = os.path.join(os.path.dirname(BASE_DIR), 'hide')
sys.path.insert(0, HIDE_DIR)
sys.path.insert(0, BASE_DIR)

# 原管线函数
from img_predict_new import img_pixel_predict_new
from block_hide_info import block_hide_info
from get_region_auc_info import get_region_auc_info, dec2bin_fixed_length
from first_over_256 import get_first_over_256_info, get_img_gradient_dec2bin, first_dec2bin

# 本实验模型
from models import build_model
from train_eval import teacher_forcing_predict


def compute_embedding_rate(image_uint8, pred_uint8, yuzhi=35, d=16):
    """复刻 process_image.py 编码路径，返回嵌入率（bpp）。"""
    image = image_uint8.astype(np.float32)
    height, width = image.shape
    image_first_pix = int(image[0, 0])
    image_first_pix_bin = first_dec2bin(image_first_pix, 8)

    # 1) 预测误差处理（原 img_pixel_predict_new：首行/首列用邻域值）
    prediction_errors, total_err_index, first_over_256_coords, predicted, gf = \
        img_pixel_predict_new(image, pred_uint8)
    fisrt_over_256_bin = get_first_over_256_info(first_over_256_coords)
    gf_str = get_img_gradient_dec2bin(gf, 0)  # angle=0

    # 2) 分割 A/B 区域（上 1/8 与 下 7/8）
    crop_mark = height // 8
    pre_errors_A = prediction_errors[:crop_mark, :]
    pre_errors_B = prediction_errors[crop_mark:, :]

    # 3) A 区域编码
    A_new_err, A_new_index, A_hide_mark_dict, A_index_tongji_dict, A_hide_len, \
        A_remaining_info, A_hide_infor_str = block_hide_info(pre_errors_A, d, yuzhi, None)
    total_A_auc_bin, all_A_k_list, dict_A_bin, dict_A_bin_len = \
        get_region_auc_info(A_index_tongji_dict, A_new_index, A_hide_mark_dict, d)
    total_all_A_bin = total_A_auc_bin + A_remaining_info
    total_A_auc_len = len(total_A_auc_bin)
    total_A_auc_len_bin = dec2bin_fixed_length(total_A_auc_len, 22)
    total_all_A_bin = total_A_auc_len_bin + total_all_A_bin
    total_all_A_len = len(total_all_A_bin)
    totall_all_A_len_bin = dec2bin_fixed_length(total_all_A_len, 22)
    all_need_A_bin = gf_str + image_first_pix_bin + fisrt_over_256_bin + \
        totall_all_A_len_bin + total_all_A_bin

    # 4) B 区域编码
    B_new_err, B_new_index, B_hide_mark_dict, B_index_tongji_dict, B_hide_len, \
        B_remaining_info, B_hide_infor_str = block_hide_info(pre_errors_B, d, yuzhi, all_need_A_bin)
    total_B_auc_bin, all_B_k_list, dict_B_bin, dict_B_bin_len = \
        get_region_auc_info(B_index_tongji_dict, B_new_index, B_hide_mark_dict, d)
    total_all_B_bin = total_B_auc_bin + B_remaining_info
    total_B_auc_len = len(total_B_auc_bin)
    total_B_auc_len_bin = dec2bin_fixed_length(total_B_auc_len, 22)
    total_all_B_bin = total_B_auc_len_bin + total_all_B_bin
    total_all_B_len = len(total_all_B_bin)

    # 5) 嵌入率
    hide_able_len = height * width * 8 - total_all_A_len - total_all_B_len + A_hide_len + B_hide_len
    embedding_rate = round(hide_able_len / (height * width), 4)
    return embedding_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default='results/gated_best.pth')
    ap.add_argument('--variant', type=str, default='gated', choices=['gated', 'relu'])
    ap.add_argument('--n_filters', type=int, default=64)
    ap.add_argument('--n_layers', type=int, default=11)
    ap.add_argument('--img_dir', type=str, default='E:/lg/data/imgs')
    ap.add_argument('--out_csv', type=str, default='results/embedding_rate.csv')
    ap.add_argument('--d', type=int, default=16, help='隐藏分块尺寸（代码默认16，xlsx标注8）')
    ap.add_argument('--yuzhi', type=int, default=35, help='溢出阈值')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(block_type=args.variant, n_filters=args.n_filters,
                        n_layers=args.n_layers).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ck.get('model') or ck.get('state_dict') or ck
    model.load_state_dict(sd)
    model.eval()
    print(f'[load] {args.ckpt} epoch={ck.get("epoch","?")} p0={ck.get("p0","?")}', flush=True)

    files = sorted([f for f in os.listdir(args.img_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm'))])
    print(f'[images] {len(files)} 张', flush=True)

    rows = []
    for f in files:
        path = os.path.join(args.img_dir, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f'[skip] {f}', flush=True)
            continue
        # 统一到 512x512
        if img.shape[0] != 512 or img.shape[1] != 512:
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        img_np = img.astype(np.float32) / 255.0

        # Teacher Forcing 预测 → 量化到 uint8（与训练 STE 量化一致）
        pred = teacher_forcing_predict(model, img_np, device)
        pred_uint8 = np.round(pred * 255.0).clip(0, 255).astype(np.uint8)

        # 与原管线一致：每个图像使用固定随机种子
        import random
        random.seed(40)
        np.random.seed(40)

        # 静默原管线的调试打印，只取嵌入率
        with contextlib.redirect_stdout(io.StringIO()):
            rate = compute_embedding_rate(img, pred_uint8, yuzhi=args.yuzhi, d=args.d)

        base = os.path.splitext(f)[0]
        rows.append({'image': base, 'embedding_rate': rate})
        print(f'[rate] {base:16s} = {rate:.4f} bpp', flush=True)

    avg = np.mean([r['embedding_rate'] for r in rows])
    print(f'\n===== 平均嵌入率 = {avg:.4f} bpp =====', flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, 'w', newline='') as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=['image', 'embedding_rate'])
        w.writeheader()
        for r in rows:
            w.writerow(r)
        w.writerow({'image': 'AVERAGE', 'embedding_rate': round(avg, 4)})
    print(f'[done] saved {args.out_csv}', flush=True)


if __name__ == '__main__':
    main()
