"""
训练 + 评估 + 计时脚本（Gated PixelCNN 及其 ReLU 消融变体）

用法:
  python train_eval.py --variant gated --epochs 20 --n_train 10000
  python train_eval.py --variant relu  --epochs 20 --n_train 10000

输出:
  results/{variant}_metrics.json   测试集指标 (AAE/信息熵/P0/P1/SSIM/PSNR)
  results/{variant}_train_log.csv  训练曲线
  results/{variant}_eval.csv       逐图指标
"""
import os
import time
import json
import csv
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
import torch
import torch.nn.functional as F

from models import build_model


# ------------------------- 指标（对齐 ceshi_result.xlsx：AAE / 信息熵） -------------------------
def compute_metrics(gt_np, pred_np):
    """gt_np/pred_np: (H,W) float [0,1]。返回 AAE(=MAE255)、信息熵、P0、P1、SSIM、PSNR"""
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    s = float(ssim_fn(gt_np, pred_np, data_range=1.0))
    p = float(psnr_fn(gt_np, pred_np, data_range=1.0))

    diff_255 = np.round((pred_np - gt_np) * 255.0).astype(np.int16)
    aae = float(np.mean(np.abs(diff_255)))          # 平均绝对误差（AAE）
    p0 = float(np.mean(diff_255 == 0))              # 零误差占比
    p1 = float(np.mean(np.abs(diff_255) <= 1))      # |误差|<=1 占比

    flat = diff_255.ravel()
    vals, counts = np.unique(flat, return_counts=True)
    prob = counts.astype(np.float64) / counts.sum()
    ent = float(-(prob * np.log2(prob)).sum())      # 信息熵（误差直方图熵）
    return {'ssim': s, 'psnr': p, 'AAE': aae, 'P0': p0, 'P1': p1, 'entropy': ent}


# ------------------------- 数据加载 -------------------------
def _load_one(data_dir, f, max_side):
    img = cv2.imread(os.path.join(data_dir, f), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return f, None
    h, w = img.shape
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return f, img


def preload_images(data_dir, file_list, max_side=128, workers=8):
    arrays = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f, img in ex.map(lambda f: _load_one(data_dir, f, max_side), file_list):
            if img is not None:
                arrays[f] = img
    return arrays


def _crop(arr, s, random=True):
    h, w = arr.shape
    if h < s or w < s:
        arr = np.pad(arr, ((0, max(0, s - h)), (0, max(0, s - w))), mode='edge')
        h, w = arr.shape
    if random:
        top = np.random.randint(0, h - s + 1)
        left = np.random.randint(0, w - s + 1)
    else:
        top = (h - s) // 2
        left = (w - s) // 2
    return arr[top:top + s, left:left + s]


class QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x * 255.0) / 255.0

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


# ------------------------- 推理：Teacher Forcing -------------------------
@torch.inference_mode()
def teacher_forcing_predict(model, img_np, device):
    model.eval()
    t = torch.from_numpy(img_np).to(device).float().unsqueeze(0).unsqueeze(0)
    pred = model.forward_full_(t).clamp(0.0, 1.0)
    return pred[0, 0].cpu().numpy()


# ------------------------- 推理：Wavefront 波前解码（计时用） -------------------------
def wavefront_schedule(H, W, a=4, b=1):
    lines = {}
    for r in range(H):
        for c in range(W):
            g = a * r + b * c
            lines.setdefault(g, []).append((r, c))
    return [lines[k] for k in sorted(lines.keys())]


@torch.inference_mode()
def wavefront_decode(model, img_np, device, schedule=(4, 1)):
    """按 g=a*r+b*c 波前线并行解码（reveal 真值，RDH 编码语义）。返回 (recon, elapsed_s)"""
    model.eval()
    H, W = img_np.shape
    R = model.get_exact_receptive_radius()
    a, b = schedule
    win = 2 * R + 1
    img_t = torch.from_numpy(img_np.astype(np.float32)).to(device)
    canvas = torch.zeros(H + 2 * R, W + 2 * R, device=device)
    canvas[R, R:R + W] = img_t[0, :]
    canvas[R:R + H, R] = img_t[:, 0]
    recon = img_t.clone()
    lines = wavefront_schedule(H, W, a, b)
    t0 = time.time()
    for line in lines:
        B = len(line)
        crops = torch.zeros(B, 1, win, win, device=device)
        for idx, (r, c) in enumerate(line):
            crops[idx, 0] = canvas[r:r + win, c:c + win]
        out = model.forward_full_(crops).clamp(0.0, 1.0)
        pred_rc = out[:, 0, R, R]
        for idx, (r, c) in enumerate(line):
            recon[r, c] = pred_rc[idx]
            canvas[R + r, R + c] = img_t[r, c]
    torch.cuda.synchronize()
    return recon.cpu().numpy().clip(0.0, 1.0), time.time() - t0


# ------------------------- 训练 -------------------------
def _validate(model, X_val, device):
    """快速验证：AAE/P0/P1/信息熵 向量化计算，SSIM/PSNR 逐图（102 张成本可忽略）"""
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    model.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(X_val), 128):
            xv = torch.from_numpy(X_val[i:i + 128]).to(device)
            preds.append(model.forward_full(xv).clamp(0, 1).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    gt = X_val
    diff = np.round((pred - gt) * 255.0).astype(np.int32)
    aae = float(np.abs(diff).mean())
    p0 = float((diff == 0).mean())
    p1 = float((np.abs(diff) <= 1).mean())
    # 逐图熵取平均（与 compute_metrics / gate_mix_64.py 口径一致）
    ents = []
    for i in range(len(gt)):
        flat = diff[i].ravel()
        vals, counts = np.unique(flat, return_counts=True)
        prob = counts.astype(np.float64) / counts.sum()
        ents.append(float(-(prob * np.log2(prob)).sum()))
    ent = float(np.mean(ents))
    s = float(np.mean([ssim_fn(gt[i], pred[i], data_range=1.0) for i in range(len(gt))]))
    p = float(np.mean([psnr_fn(gt[i], pred[i], data_range=1.0) for i in range(len(gt))]))
    return {'AAE': aae, 'entropy': ent, 'P0': p0, 'P1': p1, 'ssim': s, 'psnr': p}


def train(model, X_train, X_val, args, device, out_dir):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=args.sched_patience)
    use_amp = (device.type == 'cuda' and not args.no_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    nb = len(X_train) // args.batch_size
    log_rows = []
    best_p0 = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        perm = np.random.permutation(len(X_train))
        model.train()
        total = 0.0
        t0 = time.time()
        for b in range(nb):
            idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
            xb = torch.from_numpy(X_train[idx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type='cuda'):
                    out = model.forward_full(xb).clamp(0, 1)
                    out = QuantizeSTE.apply(out)
                    loss = F.smooth_l1_loss(out, xb, beta=1 / 255)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                out = model.forward_full(xb).clamp(0, 1)
                out = QuantizeSTE.apply(out)
                loss = F.smooth_l1_loss(out, xb, beta=1 / 255)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += float(loss.item())
        avg_loss = total / max(1, nb)

        # 每个 epoch 验证 + 学习率调度
        vm = _validate(model, X_val, device)
        scheduler.step(vm['AAE'])
        lr = opt.param_groups[0]['lr']
        log_rows.append({'epoch': epoch, 'train_loss': avg_loss, **vm})

        if vm['P0'] > best_p0:
            best_p0 = vm['P0']
            best_epoch = epoch
            no_improve = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'p0': best_p0},
                       os.path.join(out_dir, f'{args.variant}_best.pth'))
        else:
            no_improve += 1

        msg = (f'[epoch {epoch}/{args.epochs}] loss={avg_loss:.6f} '
               f'val AAE={vm["AAE"]:.3f} ent={vm["entropy"]:.4f} P0={vm["P0"]:.4f} '
               f'P1={vm["P1"]:.4f} SSIM={vm["ssim"]:.4f} PSNR={vm["psnr"]:.2f} '
               f'lr={lr:.1e} t={time.time()-t0:.1f}s')
        print(msg, flush=True)

        if no_improve >= args.early_stop_patience:
            print(f'[early stop] P0 连续 {args.early_stop_patience} epoch 未提升，'
                  f'best P0={best_p0:.4f} @ epoch {best_epoch}', flush=True)
            break

    torch.save({'model': model.state_dict(), 'epoch': epoch},
               os.path.join(out_dir, f'{args.variant}_last.pth'))
    return log_rows


# ------------------------- 主流程 -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', type=str, default='gated', choices=['gated', 'relu'])
    ap.add_argument('--n_filters', type=int, default=64)
    ap.add_argument('--n_layers', type=int, default=11)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--n_train', type=int, default=10000)
    ap.add_argument('--n_val', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--sched_patience', type=int, default=10, help='ReduceLROnPlateau 的 patience')
    ap.add_argument('--early_stop_patience', type=int, default=40, help='P0 连续不提升多少个 epoch 就早停')
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data_dir', type=str, default='E:/lg/data/coco_rgb/train')
    ap.add_argument('--val_dir', type=str, default='E:/lg/data/coco_rgb/var')
    ap.add_argument('--test_dirs', type=str, default='E:/lg/data/imgs;E:/lg/data/kodak24')
    ap.add_argument('--out_dir', type=str, default='results')
    ap.add_argument('--wf_size', type=int, default=256, help='波前计时用的图像尺寸')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[env] device={torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"} '
          f'variant={args.variant}', flush=True)

    # ---- 数据 ----
    all_files = sorted([f for f in os.listdir(args.data_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm'))])
    rng = np.random.RandomState(args.seed)
    rng.shuffle(all_files)
    train_files = all_files[:args.n_train]
    val_files = sorted([f for f in os.listdir(args.val_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm'))])[:args.n_val]
    print(f'[data] preload train={len(train_files)} val={len(val_files)}', flush=True)
    t0 = time.time()
    train_arrays = preload_images(args.data_dir, train_files, max_side=128)
    val_arrays = preload_images(args.val_dir, val_files, max_side=128)
    print(f'[data] preload done {time.time()-t0:.1f}s', flush=True)

    X_train = np.stack([_crop(a, 64, True) for a in train_arrays.values()]).astype(np.float32) / 255.0
    X_val = np.stack([_crop(a, 64, False) for a in val_arrays.values()]).astype(np.float32) / 255.0
    print(f'[data] X_train={X_train.shape} X_val={X_val.shape}', flush=True)

    # ---- 模型 ----
    model = build_model(block_type=args.variant, n_filters=args.n_filters,
                        n_layers=args.n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[model] params={n_params/1e6:.3f}M RF={model.get_exact_receptive_radius()}', flush=True)

    # ---- 训练 ----
    train_start = time.time()
    log_rows = train(model, X_train, X_val, args, device, args.out_dir)
    train_time = time.time() - train_start
    print(f'[train] done in {train_time:.1f}s', flush=True)

    # ---- 加载 P0 最优 checkpoint 再做测试评估 ----
    best_path = os.path.join(args.out_dir, f'{args.variant}_best.pth')
    if os.path.exists(best_path):
        ck = torch.load(best_path, map_location=device, weights_only=False)
        sd = ck.get('model') or ck.get('state_dict') or ck
        model.load_state_dict(sd)
        print(f'[eval] 使用 best checkpoint (epoch={ck.get("epoch", "?")} p0={ck.get("p0", "?")})',
              flush=True)

    # ---- 测试集评估（Teacher Forcing） ----
    model.eval()
    test_rows = []
    for td in args.test_dirs.split(';'):
        td = td.strip()
        if not td or not os.path.isdir(td):
            continue
        files = sorted([f for f in os.listdir(td)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm'))])
        for f in files:
            img = cv2.imread(os.path.join(td, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img_np = img.astype(np.float32) / 255.0
            t0 = time.time()
            pred = teacher_forcing_predict(model, img_np, device)
            elapsed = time.time() - t0
            m = compute_metrics(img_np, pred)
            m.update({'dataset': os.path.basename(td), 'image': f, 'size': img_np.shape[0],
                      'time_s': elapsed, 'method': 'teacher_forcing'})
            test_rows.append(m)
            print(f'[eval TF] {f:16s} AAE={m["AAE"]:.3f} ent={m["entropy"]:.4f} '
                  f'P0={m["P0"]:.4f} P1={m["P1"]:.4f} SSIM={m["ssim"]:.4f} PSNR={m["psnr"]:.2f} t={elapsed:.3f}s',
                  flush=True)

    # ---- 波前解码计时（对比 baseline） ----
    wf_time = None
    wf_target = None
    for td in args.test_dirs.split(';'):
        cand_dir = td.strip()
        if not cand_dir or not os.path.isdir(cand_dir):
            continue
        files = sorted([f for f in os.listdir(cand_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm'))])
        if files:
            wf_target = os.path.join(cand_dir, files[0])
            break
    if wf_target:
        img = cv2.imread(wf_target, cv2.IMREAD_GRAYSCALE)
        sz = min(args.wf_size, img.shape[0], img.shape[1])
        img_np = img.astype(np.float32) / 255.0
        if img_np.shape[0] != sz or img_np.shape[1] != sz:
            img_np = cv2.resize(img_np, (sz, sz), interpolation=cv2.INTER_AREA)
        recon, wf_time = wavefront_decode(model, img_np, device, schedule=(4, 1))
        print(f'[eval WF] size={sz} time={wf_time:.2f}s', flush=True)

    # ---- 汇总 ----
    summary = {
        'variant': args.variant, 'params': n_params,
        'train_time_s': round(train_time, 2),
        'wavefront_time_s': round(wf_time, 2) if wf_time else None,
        'test_avg': {k: float(np.mean([r[k] for r in test_rows])) for k in
                     ['AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr']},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'{args.variant}_metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, f'{args.variant}_eval.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'image', 'size', 'method', 'time_s',
                                          'AAE', 'entropy', 'P0', 'P1', 'ssim', 'psnr'])
        w.writeheader()
        for r in test_rows:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    with open(os.path.join(args.out_dir, f'{args.variant}_train_log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'ssim', 'psnr',
                                          'AAE', 'P0', 'P1', 'entropy'])
        w.writeheader()
        for r in log_rows:
            w.writerow(r)

    print('\n===== 汇总 =====')
    for k, v in summary['test_avg'].items():
        print(f'  {k:10s} {v:.4f}')
    print(f'  train_time {train_time:.1f}s  wavefront_time {wf_time if wf_time is None else round(wf_time, 2)}s')
    print(f'[done] results -> {args.out_dir}')


if __name__ == '__main__':
    main()
