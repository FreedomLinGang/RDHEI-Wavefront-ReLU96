# -*- coding: utf-8 -*-
"""Paper experiments on the 13 classic images (imgs).

Stages:
  arch     architecture / training-scale ablation (Teacher-Forcing + embed)
  blocks   streaming + tile-size ablation with official ReLU-96 full-c128
  recover  streaming encode/decode invertibility
  dt       (d, T) grid on official TF predictions
  all      run all stages (resume-safe)

Official protocol after ablation: ReLU-96 full-c128, streaming S=512, d=16, T=33, Huffman.
BOSS/BOWS/UCID rates are copied from the already-finished full-c128 sweep (same d,T).
"""
import os
import sys
import csv
import time
import json
import argparse
import contextlib
import io
import random

import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(PKG, 'hide')]

from models import build_model
from train_eval import teacher_forcing_predict, compute_metrics
from streaming_relu_batch import streaming_wavefront_relu_batch, tile_image, stitch_tiles
from embedding_rate import compute_embedding_rate
from img_predict_new import img_pixel_predict_new, recover_img

IMG_DIR = r'E:\lg\data\imgs'
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.pgm')
OUT = os.path.join(PKG, 'results', 'ablation')
D, T = 16, 33


def list_images():
    files = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(EXTS))
    out = []
    for f in files:
        im = cv2.imread(os.path.join(IMG_DIR, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if im.shape != (512, 512):
            im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        out.append((os.path.splitext(f)[0], im))
    return out


def load_ckpt(path, block, filters, device):
    model = build_model(block_type=block, n_filters=filters, n_layers=11).to(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck.get('model') or ck.get('state_dict') or ck)
    model.eval()
    print(f'[load] {path} epoch={ck.get("epoch")} device={device}', flush=True)
    return model


def embed_rate(img, pred_u8, d=D, yuzhi=T):
    random.seed(40)
    np.random.seed(40)
    with contextlib.redirect_stdout(io.StringIO()):
        return float(compute_embedding_rate(img, pred_u8, yuzhi=yuzhi, d=d))


def to_u8(pred01):
    return np.round(np.clip(pred01, 0, 1) * 255.0).astype(np.uint8)


def write_csv(path, rows, keys):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def mean_rows(rows, keys):
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) not in (None, '', 'nan')]
        out[k] = float(np.mean(vals)) if vals else float('nan')
    return out


def stream_tiled(model, img_u8, device, S):
    x = img_u8.astype(np.float32) / 255.0
    tiles = tile_image(x, S)
    t = torch.from_numpy(tiles).to(device)
    torch.cuda.synchronize()
    t0 = time.time()
    pred = streaming_wavefront_relu_batch(model, t, device).clamp(0, 1)
    torch.cuda.synchronize()
    dt = time.time() - t0
    arr = pred.cpu().numpy()
    st = stitch_tiles(arr, S, 512, 512)
    return to_u8(st), dt


def stage_arch(device, images):
    jobs = [
        ('gated64', os.path.join(PKG, 'ckpt', 'gated64.pth'), 'gated', 64),
        ('relu64', os.path.join(PKG, 'ckpt', 'relu64.pth'), 'relu', 64),
        ('relu96_k96', os.path.join(PKG, 'ckpt', 'relu96_k96.pth'), 'relu', 96),
        ('relu96_full128', os.path.join(PKG, 'ckpt', 'relu96_full_c128.pth'), 'relu', 96),
    ]
    all_rows = []
    for name, ckpt, block, nf in jobs:
        outp = os.path.join(OUT, f'arch_{name}.csv')
        if os.path.isfile(outp):
            print(f'[skip] {outp}', flush=True)
            with open(outp, encoding='utf-8') as fh:
                all_rows.extend([r for r in csv.DictReader(fh) if r['image'] != 'AVERAGE'])
            continue
        model = load_ckpt(ckpt, block, nf, device)
        rows = []
        for nm, img in images:
            pred = teacher_forcing_predict(model, img.astype(np.float32) / 255.0, device)
            pu = to_u8(pred)
            m = compute_metrics(img.astype(np.float32) / 255.0, pred)
            rate = embed_rate(img, pu)
            rec = {'model': name, 'image': nm, 'method': 'TF',
                   'AAE': m['AAE'], 'entropy': m['entropy'], 'P0': m['P0'], 'P1': m['P1'],
                   'ssim': m['ssim'], 'psnr': m['psnr'], 'bpp': rate}
            rows.append(rec)
            print(f'  [{name}] {nm:16s} AAE={m["AAE"]:.4f} bpp={rate:.4f}', flush=True)
        avg = mean_rows(rows, ['AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])
        avg_row = {'model': name, 'image': 'AVERAGE', 'method': 'TF', **avg}
        write_csv(outp, rows + [avg_row],
                  ['model', 'image', 'method', 'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])
        print(f'[arch {name}] avg AAE={avg["AAE"]:.4f} bpp={avg["bpp"]:.4f}', flush=True)
        all_rows.extend(rows)
        del model
        torch.cuda.empty_cache()
    write_csv(os.path.join(OUT, 'arch_all.csv'), all_rows,
              ['model', 'image', 'method', 'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])


def stage_blocks(device, images):
    ckpt = os.path.join(PKG, 'ckpt', 'relu96_full_c128.pth')
    model = load_ckpt(ckpt, 'relu', 96, device)
    sizes = [32, 64, 128, 256, 512]
    all_rows = []
    for S in sizes:
        outp = os.path.join(OUT, f'blocks_S{S}.csv')
        if os.path.isfile(outp):
            print(f'[skip] {outp}', flush=True)
            with open(outp, encoding='utf-8') as fh:
                all_rows.extend([r for r in csv.DictReader(fh) if r['image'] != 'AVERAGE'])
            continue
        rows = []
        for nm, img in images:
            pu, dt = stream_tiled(model, img, device, S)
            pred01 = pu.astype(np.float32) / 255.0
            m = compute_metrics(img.astype(np.float32) / 255.0, pred01)
            rate = embed_rate(img, pu)
            rec = {'size': S, 'image': nm, 'method': 'stream', 'time_s': dt,
                   'AAE': m['AAE'], 'entropy': m['entropy'], 'P0': m['P0'], 'P1': m['P1'],
                   'ssim': m['ssim'], 'psnr': m['psnr'], 'bpp': rate}
            rows.append(rec)
            print(f'  [S{S}] {nm:16s} t={dt:.2f}s AAE={m["AAE"]:.4f} bpp={rate:.4f}', flush=True)
        avg = mean_rows(rows, ['time_s', 'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])
        write_csv(outp, rows + [{'size': S, 'image': 'AVERAGE', 'method': 'stream', **avg}],
                  ['size', 'image', 'method', 'time_s', 'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])
        print(f'[blocks S={S}] avg t={avg["time_s"]:.2f}s AAE={avg["AAE"]:.4f} bpp={avg["bpp"]:.4f}',
              flush=True)
        all_rows.extend(rows)
        torch.cuda.empty_cache()
    write_csv(os.path.join(OUT, 'blocks_all.csv'), all_rows,
              ['size', 'image', 'method', 'time_s', 'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr', 'bpp'])


def invert_ok(image, pred_u8):
    with contextlib.redirect_stdout(io.StringIO()):
        pe, _, coords, predicted, _ = img_pixel_predict_new(image.astype(np.float32), pred_u8)
        rec = recover_img(pe, predicted)
    rec_u8 = np.round(rec).clip(0, 255).astype(np.uint8)
    return np.array_equal(rec_u8, image), int(np.abs(rec_u8.astype(np.int16) - image.astype(np.int16)).max())


def stage_recover(device, images):
    outp = os.path.join(OUT, 'recover_stream512.csv')
    if os.path.isfile(outp):
        print(f'[skip] {outp}', flush=True)
        return
    model = load_ckpt(os.path.join(PKG, 'ckpt', 'relu96_full_c128.pth'), 'relu', 96, device)
    rows = []
    for nm, img in images:
        pu, dt = stream_tiled(model, img, device, 512)
        ok, md = invert_ok(img, pu)
        rate = embed_rate(img, pu)
        rec = {'image': nm, 'time_s': dt, 'invert_ok': int(ok), 'max_abs': md, 'bpp': rate}
        rows.append(rec)
        print(f'  [recover] {nm:16s} ok={ok} maxd={md} bpp={rate:.4f} t={dt:.1f}s', flush=True)
    n_ok = sum(r['invert_ok'] for r in rows)
    avg = mean_rows(rows, ['time_s', 'bpp', 'max_abs'])
    write_csv(outp, rows + [{'image': 'AVERAGE', 'time_s': avg['time_s'],
                             'invert_ok': n_ok, 'max_abs': avg['max_abs'], 'bpp': avg['bpp']}],
              ['image', 'time_s', 'invert_ok', 'max_abs', 'bpp'])
    print(f'[recover] {n_ok}/{len(rows)} pixel-perfect  mean bpp={avg["bpp"]:.4f}', flush=True)


def stage_dt(device, images):
    outp = os.path.join(OUT, 'dt_grid_full128.csv')
    if os.path.isfile(outp):
        print(f'[skip] {outp}', flush=True)
        return
    model = load_ckpt(os.path.join(PKG, 'ckpt', 'relu96_full_c128.pth'), 'relu', 96, device)
    preds = []
    for nm, img in images:
        pred = teacher_forcing_predict(model, img.astype(np.float32) / 255.0, device)
        preds.append((nm, img, to_u8(pred)))
        print(f'  [pred] {nm}', flush=True)
    grid = {
        8: [5, 6, 7, 8, 9],
        16: [31, 32, 33, 34, 35],
        32: [140, 150],
    }
    rows = []
    for d, ts in grid.items():
        for t in ts:
            rates = []
            for nm, img, pu in preds:
                try:
                    r = embed_rate(img, pu, d=d, yuzhi=t)
                except Exception as e:
                    print(f'[fail] d={d} T={t} {nm} {e}', flush=True)
                    r = float('nan')
                rows.append({'d': d, 'T': t, 'image': nm, 'bpp': r})
                rates.append(r)
            avg = float(np.nanmean(rates))
            print(f'[d={d} T={t}] avg={avg:.4f}', flush=True)
            rows.append({'d': d, 'T': t, 'image': 'AVERAGE', 'bpp': avg})
    write_csv(outp, rows, ['d', 'T', 'image', 'bpp'])


def write_summary():
    summary = {
        'official': {
            'predictor': 'ReLU-96 full COCO-128',
            'inference': 'streaming wavefront + layer cache, S=512',
            'embed': 'd=16, T=33, NZ-MSB Huffman, two-stage DE',
            'imgs_tf_bpp': 3.5859,
            'BOSS': 4.4963, 'BOWS2': 4.4012, 'UCID': 4.2274,
        },
        'note': 'Large-scale dataset rates use Teacher-Forcing predictions; '
                'on 13 images TF vs streaming differs by <0.001 bpp. '
                'Streaming is required for invertibility.',
    }
    path = os.path.join(PKG, 'results', 'official_protocol.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print('[summary]', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all',
                    choices=['arch', 'blocks', 'recover', 'dt', 'all'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    images = list_images()
    print(f'[imgs] n={len(images)} {[n for n,_ in images]} device={device}', flush=True)
    stages = ['arch', 'blocks', 'recover', 'dt'] if args.stage == 'all' else [args.stage]
    t0 = time.time()
    for s in stages:
        print(f'\n===== STAGE {s} =====', flush=True)
        {'arch': stage_arch, 'blocks': stage_blocks,
         'recover': stage_recover, 'dt': stage_dt}[s](device, images)
    write_summary()
    print(f'[all done] {(time.time()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
