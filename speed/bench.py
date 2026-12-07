"""逐个测解码预测的耗时。精度不变的方案和会改感受野的方案分开记。"""
import os
import sys
import time
import csv

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'exp_analysis'))
sys.path.insert(0, HERE)

from models import build_model
from time_streaming_batch import streaming_wavefront_relu_batch, tile_image
from train_eval import teacher_forcing_predict
from fast_stream import streaming_fused, schedule_ab, _all_taps, make_lines
from variants import CheckerNet, checker_predict, make_k3, make_row

CKPT = os.path.join(ROOT, 'exp_full_c128', 'results', 'relu_best.pth')
IMG = r'E:\lg\data\imgs\Baboon.bmp'
OUT = os.path.join(HERE, 'bench.csv')


def u8(pred):
    x = pred.float().clamp(0, 1)
    return torch.round(x * 255).to(torch.int32)


def mismatch(a, b):
    d = (u8(a) - u8(b)).abs()
    n = d.numel()
    return int((d > 0).sum()), n, float(d.max()) if n else 0.0, float((a.float() - b.float()).abs().max())


def timed(fn, warmup=0):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def load_official(device):
    model = build_model(block_type='relu', n_filters=96, n_layers=11).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck.get('model') or ck.get('state_dict') or ck)
    model.eval()
    return model


def load_img(device, size=512):
    img = cv2.imread(IMG, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit('cannot read %s' % IMG)
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img.astype(np.float32) / 255.0).to(device)
    return t


def steps_of(model, H, W):
    a, b = schedule_ab(_all_taps(model))
    return a, b, len(make_lines(H, W, a, b))


def main():
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = []

    def add(name, sec, note):
        sec_s = 'nan' if sec != sec else f'{sec:.4f}'
        print(f'{name:28s} {sec_s:>8}s  {note}', flush=True)
        rows.append((name, sec_s, note))
        with open(OUT, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['name', 'seconds', 'note'])
            w.writerows(rows)

    model = load_official(device)
    img512 = load_img(device, 512)
    a, b, nlines = steps_of(model, 512, 512)
    print(f'[official] schedule g={a}*r+{b}*c  lines={nlines}', flush=True)

    small = img512[:96, :96].contiguous()
    ts = small.view(1, 96, 96)
    ref = streaming_wavefront_relu_batch(model, ts, device)
    fus = streaming_fused(model, ts)
    bad, n, mx_u8, mx = mismatch(ref, fus)
    print(f'[check 96] uint8差 {bad}/{n}  max|u8|={mx_u8:.0f}  max|f|={mx:.3e}', flush=True)

    print('[time] 原始波前 512，大约一分钟', flush=True)
    sec, ref512 = timed(lambda: streaming_wavefront_relu_batch(model, img512.view(1, 512, 512), device))
    add('原始波前 S=512', sec, '官方11层，和以前的59s同一算法')

    sec, fus512 = timed(lambda: streaming_fused(model, img512.view(1, 512, 512)))
    bad, n, mx_u8, mx = mismatch(ref512, fus512)
    add('融合波前 S=512', sec, f'同一权重 uint8差{bad}/{n} max|f|={mx:.2e}')

    model.half()
    half_in = img512.view(1, 512, 512).half()
    sec, half_out = timed(lambda: streaming_fused(model, half_in))
    bad, n, mx_u8, mx = mismatch(fus512.float(), half_out.float())
    add('融合波前 fp16', sec, f'相对fp32融合 uint8差{bad}/{n} max|f|={mx:.2e}')
    model = load_official(device)

    sec, tf = timed(lambda: model.forward_full_(img512.view(1, 1, 512, 512)).clamp(0, 1), warmup=1)
    add('teacher forcing 一次', sec, '解码不能用，整图卷积看得到未来像素')

    for S in (128, 64):
        tiles = torch.from_numpy(tile_image(img512.cpu().numpy(), S)).to(device)
        sec, _ = timed(lambda tiles=tiles: streaming_fused(model, tiles))
        add(f'融合波前 分块S={S}', sec, f'{tiles.shape[0]}块一次打包')

    def time_random(name, net, note, graph=False):
        try:
            net = net.to(device).eval()
            aa, bb, nl = steps_of(net, 512, 512)
            sec, _ = timed(lambda: streaming_fused(net, img512.view(1, 512, 512), graph=graph))
            add(name, sec, f'{note} g={aa}*r+{bb}*c lines={nl}')
        except Exception as exc:
            add(name, float('nan'), f'失败 {type(exc).__name__}: {exc}')

    for L in (7, 5, 3, 1):
        time_random(f'融合 {L}层 C96', build_model('relu', 96, L), '随机权重，只看速度，感受野半径=%d' % (3 + 2 * L))
    time_random('融合 11层 C64', build_model('relu', 64, 11), '随机权重，只看速度')
    time_random('3x3首层 11层', make_k3(11, 96), '随机权重，只看速度，感受野半径=1+22')
    time_random('只看上方 11层', make_row(11, 96), '随机权重，只看速度，整行并行')
    time_random('只看上方 5层', make_row(5, 96), '随机权重，只看速度')

    for L in (11, 5, 2):
        try:
            net = CheckerNet(96, L).to(device).eval()
            x = img512
            sec, _ = timed(lambda net=net, x=x: checker_predict(net, x), warmup=1)
            add(f'黑白格 {L}层 两次前向', sec, '随机权重，只看速度；两种颜色各一次整图卷积')
        except Exception as exc:
            add(f'黑白格 {L}层 两次前向', float('nan'), f'失败 {type(exc).__name__}: {exc}')

    model = load_official(device)
    try:
        sec, g512 = timed(lambda: streaming_fused(model, img512.view(1, 512, 512), graph=True))
        bad, n, mx_u8, mx = mismatch(fus512, g512)
        add('CUDA图波前 S=512', sec, f'相对融合 uint8差{bad}/{n} max|f|={mx:.2e}')
    except Exception as exc:
        print(f'[graph] 失败: {type(exc).__name__}: {exc}', flush=True)
        add('CUDA图波前 S=512', float('nan'), f'失败 {type(exc).__name__}')
    print(f'[wrote] {OUT}', flush=True)


if __name__ == '__main__':
    main()
