"""会改变预测方式的方案：在 COCO 上训练，用 Kodak 的 AAE 选轮次。

浅层和 3×3 首层从正式 ReLU-96 拷权重再微调。
黑白格、只看上方的网络没有可继承的掩码，从头训练。
Kodak 只用来选模型，13 张经典图在选完之后测一次预测误差。
"""
import os
import sys
import csv
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'exp_analysis'))
sys.path.insert(0, HERE)

from models import build_model
from train_eval import QuantizeSTE
from variants import CheckerNet, checker_predict, make_k3, make_row

COCO = r'E:\lg\data\coco_rgb\train'
KODAK_NPZ = os.path.join(ROOT, '论文2_2026-11-4_V3', 'results', 'pred_kodak.npz')
IMGS_NPZ = os.path.join(ROOT, '论文2_2026-11-4_V3', 'results', 'pred_imgs.npz')
CKPT = os.path.join(ROOT, 'exp_full_c128', 'results', 'relu_best.pth')
OUT = os.path.join(HERE, 'results')


def load_coco():
    files = sorted(
        f for f in os.listdir(COCO)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.pgm'))
    )
    print(f'[data] preload {len(files)}', flush=True)
    t0 = time.time()

    def _load(f):
        im = cv2.imread(os.path.join(COCO, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            return None
        if im.shape[0] != 128 or im.shape[1] != 128:
            if max(im.shape) < 64:
                return None
            im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
        return im

    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = [im for im in ex.map(_load, files) if im is not None]
    X = np.stack(loaded).astype(np.float32)[:, None] / 255.0
    print(f'[data] X={X.shape} {time.time() - t0:.1f}s', flush=True)
    return X


def interior_aae(pred_u8, img_u8):
    e = pred_u8.astype(np.int16)[1:, 1:] - img_u8.astype(np.int16)[1:, 1:]
    return float(np.abs(e).mean()), float((e == 0).mean())


@torch.no_grad()
def eval_set(predict_fn, imgs):
    aa, pp = [], []
    for im in imgs:
        pred = predict_fn(im)
        a, p = interior_aae(pred, im)
        aa.append(a)
        pp.append(p)
    return float(np.mean(aa)), float(np.mean(pp))


def raster_predict(model, img, device):
    x = torch.from_numpy(img.astype(np.float32) / 255.0).to(device)[None, None]
    y = model.forward_full_(x).clamp(0, 1)
    return torch.round(y[0, 0] * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def checker_pred_u8(model, img, device):
    x = torch.from_numpy(img.astype(np.float32) / 255.0).to(device)
    y = checker_predict(model, x).clamp(0, 1)
    return torch.round(y[0, 0] * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def copy_matching(src, dst, n_hidden):
    sd = src.state_dict()
    dd = dst.state_dict()
    for k, v in sd.items():
        if k.startswith('hidden.'):
            idx = int(k.split('.')[1])
            if idx >= n_hidden:
                continue
        if k in dd and tuple(dd[k].shape) == tuple(v.shape):
            dd[k] = v.detach().clone()
    dst.load_state_dict(dd)


def init_k3_from(src, dst):
    copy_matching(src, dst, dst.n_layers)
    w = src.input_conv[0].conv.weight.detach()
    with torch.no_grad():
        dst.input_conv[0].conv.weight.copy_(w[:, :, 2:5, 2:5])
        dst.input_conv[0].conv.bias.copy_(src.input_conv[0].conv.bias.detach())


def raster_loss(model, xb):
    out = model.forward_full_(xb).clamp(0, 1)
    out = QuantizeSTE.apply(out)
    return F.smooth_l1_loss(out, xb, beta=1.0 / 255.0)


def checker_loss(model, xb):
    B, _, H, W = xb.shape
    device = xb.device
    yy = torch.arange(H, device=device)[:, None]
    xx = torch.arange(W, device=device)[None, :]
    parity = (yy + xx) & 1
    loss = 0
    for p in (0, 1):
        held = (parity == p)[None, :, :].expand(B, H, W)
        val = xb.clone()
        val[:, 0][held] = 0
        known = torch.ones(B, 1, H, W, device=device, dtype=xb.dtype)
        known[:, 0][held] = 0
        inp = torch.cat([val, known], dim=1)
        out = model.forward_full_(inp).clamp(0, 1)
        out = QuantizeSTE.apply(out)
        loss = loss + F.smooth_l1_loss(out[:, 0][held], xb[:, 0][held], beta=1.0 / 255.0)
    return loss / 2


def train_one(name, model, loss_fn, predict_fn, X, kodak, imgs13, device, epochs, lr, bs):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler('cuda')
    log_path = os.path.join(OUT, f'{name}.csv')
    with open(log_path, 'w', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerow(['epoch', 'loss', 'kodak_aae', 'kodak_p0', 'sec'])

    best_aae = 1e9
    best_state = None
    model.eval()
    aa0, pp0 = eval_set(lambda im: predict_fn(model, im, device), kodak)
    print(f'[{name} init] KodakAAE={aa0:.4f} P0={pp0:.4f}', flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(X))
        total = 0.0
        nstep = 0
        t0 = time.time()
        for s in range(0, len(X) - bs + 1, bs):
            xb = torch.from_numpy(X[perm[s:s + bs]]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cuda'):
                loss = loss_fn(model, xb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach())
            nstep += 1
        model.eval()
        aa, pp = eval_set(lambda im: predict_fn(model, im, device), kodak)
        sec = time.time() - t0
        print(f'[{name} ep {epoch}] loss={total / max(nstep, 1):.6f} '
              f'KodakAAE={aa:.4f} P0={pp:.4f} {sec:.1f}s', flush=True)
        with open(log_path, 'a', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerow([epoch, f'{total / nstep:.6f}', f'{aa:.4f}', f'{pp:.4f}', f'{sec:.1f}'])
        if aa < best_aae:
            best_aae = aa
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({'model': best_state, 'kodak_aae': best_aae, 'name': name},
               os.path.join(OUT, f'{name}.pth'))
    model.load_state_dict(best_state)
    model.eval()
    aa13, pp13 = eval_set(lambda im: predict_fn(model, im, device), imgs13)
    print(f'[{name} best] KodakAAE={best_aae:.4f} imgsAAE={aa13:.4f} P0={pp13:.4f}', flush=True)
    with open(os.path.join(OUT, 'summary.csv'), 'a', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerow([name, f'{best_aae:.4f}', f'{aa13:.4f}', f'{pp13:.4f}'])
    return best_aae, aa13


def build_scheme(kind, official):
    if kind.startswith('shallow'):
        L = int(kind.replace('shallow', ''))
        model = build_model('relu', 96, L)
        copy_matching(official, model, L)
        return model, raster_loss, raster_predict, 1e-4
    if kind == 'k3':
        model = make_k3(11, 96)
        init_k3_from(official, model)
        return model, raster_loss, raster_predict, 5e-5
    if kind.startswith('checker'):
        L = int(kind.replace('checker', ''))
        return CheckerNet(96, L), checker_loss, checker_pred_u8, 2e-4
    if kind.startswith('row'):
        L = int(kind.replace('row', ''))
        return make_row(L, 96), raster_loss, raster_predict, 2e-4
    raise SystemExit('unknown scheme %s' % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schemes', default='shallow7,shallow5,shallow3,k3,checker5,checker2,row5')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=48)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = torch.device('cuda')
    torch.manual_seed(0)
    np.random.seed(0)

    kodak = list(np.load(KODAK_NPZ, allow_pickle=True)['imgs'])
    z13 = np.load(IMGS_NPZ, allow_pickle=True)
    imgs13 = list(z13['imgs'])
    official = build_model('relu', 96, 11).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    official.load_state_dict(ck.get('model') or ck.get('state_dict') or ck)
    official.eval()
    base_k, _ = eval_set(lambda im: raster_predict(official, im, device), kodak)
    base_13, _ = eval_set(lambda im: raster_predict(official, im, device), imgs13)
    print(f'[baseline] KodakAAE={base_k:.4f} imgsAAE={base_13:.4f}', flush=True)
    with open(os.path.join(OUT, 'summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerow(['name', 'kodak_aae', 'imgs_aae', 'imgs_p0'])
        csv.writer(fh).writerow(['relu96_full', f'{base_k:.4f}', f'{base_13:.4f}', ''])

    X = load_coco()
    for kind in args.schemes.split(','):
        kind = kind.strip()
        if not kind:
            continue
        model, loss_fn, pred_fn, lr = build_scheme(kind, official.cpu())
        model = model.to(device)
        print(f'[start] {kind} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M lr={lr}', flush=True)
        train_one(kind, model, loss_fn, pred_fn, X, kodak, imgs13, device,
                  args.epochs, lr, args.batch)
        del model
        torch.cuda.empty_cache()
        official = official.to(device)


if __name__ == '__main__':
    main()
