"""CUDA 图完整闭环：预测、嵌入、边恢复边预测。

解码端只拿到含密比特流。误差从码流解出之后，按波前用已恢复像素
重放 CUDA 图，立刻把「预测 + 误差」写回画布。不提供整幅预测图。
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, '论文2_2026-11-5_V5', 'code'))
sys.path.insert(0, os.path.join(ROOT, '信息隐藏代码'))

from fast_stream import conv_taps, pack_weight, schedule_ab, make_lines, _pad_radius
from fast_stream import streaming_fused
from models import build_model
from fast_nzmsb import embed_fast, extract_fast

CKPT = os.path.join(ROOT, 'paper_relu96_rdh', 'ckpt', 'relu96_full_c128.pth')
IMG_DIR = r'E:\lg\data\imgs'
OUT = os.path.join(ROOT, 'paper_relu96_rdh', 'results', 'timing', 'graph_roundtrip.csv')
D, T = 16, 33


def embed_pack(image_u8, pred_u8, d=D, yuzhi=T, seed=40):
    return embed_fast(image_u8, pred_u8, d=d, yuzhi=yuzhi, seed=seed)


def extract_folded(stego, d, H, W):
    """只从含密图取出折叠误差、首像素和载荷。不使用预测图，也不使用原图。"""
    return extract_fast(stego, d, H, W)


def make_runner(model, H, W, device, dtype):
    """录一条波前的 CUDA 图。step 不读原图；画布由调用者在重放之间写入。"""
    model.eval()
    C = model.input_conv[0].conv.out_channels
    L = model.n_layers
    in_taps = conv_taps(model.input_conv[0])
    layer_taps = [(conv_taps(blk.conv1), conv_taps(blk.conv2)) for blk in model.hidden]
    all_taps = list(in_taps)
    for t1, t2 in layer_taps:
        all_taps.extend(t1)
        all_taps.extend(t2)
    a, b = schedule_ab(all_taps)
    R = max(_pad_radius(all_taps), 1)
    P, Q = H + 2 * R, W + 2 * R
    N = 1
    x = torch.zeros(N, P, Q, device=device, dtype=dtype)
    f0 = torch.zeros(N, P, Q, C, device=device, dtype=dtype)
    h = [torch.zeros(N, P, Q, 2 * C, device=device, dtype=dtype) for _ in range(L)]
    g = [torch.zeros(N, P, Q, C, device=device, dtype=dtype) for _ in range(L)]
    Win, bin_ = pack_weight(model.input_conv[0], in_taps)
    W1, b1, W2, b2 = [], [], [], []
    for blk, (t1, t2) in zip(model.hidden, layer_taps):
        p1, bb1 = pack_weight(blk.conv1, t1)
        p2, bb2 = pack_weight(blk.conv2, t2)
        W1.append(p1)
        b1.append(bb1)
        W2.append(p2)
        b2.append(bb2)
    oc1_w = model.output_conv[0].weight.view(C, C).t().contiguous()
    oc1_b = model.output_conv[0].bias
    oc2_w = model.output_conv[2].weight.view(1, C).t().contiguous()
    oc2_b = model.output_conv[2].bias
    in_off = torch.tensor(in_taps, device=device, dtype=torch.long)
    lay_off = []
    for t1, t2 in layer_taps:
        lay_off.append((
            torch.tensor(t1, device=device, dtype=torch.long),
            torch.tensor(t2, device=device, dtype=torch.long),
        ))
    lines = make_lines(H, W, a, b)
    widths = [len(line) for line in lines]
    Bmax = max(widths)
    n_idx = torch.arange(N, device=device)

    def flatten_line(rs, cs, bpad):
        pr = R + rs
        pc = R + cs
        if bpad > rs.shape[0]:
            n_pad = bpad - rs.shape[0]
            z = torch.zeros(n_pad, device=device, dtype=torch.long)
            rs = torch.cat([rs, z])
            cs = torch.cat([cs, z])
            pr = torch.cat([pr, torch.full((n_pad,), R + H, device=device, dtype=torch.long)])
            pc = torch.cat([pc, z])
        B = rs.shape[0]
        ni = n_idx[:, None].expand(N, B).reshape(-1)
        return (
            ni.contiguous(),
            pr[None, :].expand(N, B).reshape(-1).contiguous(),
            pc[None, :].expand(N, B).reshape(-1).contiguous(),
            rs[None, :].expand(N, B).reshape(-1).contiguous(),
            cs[None, :].expand(N, B).reshape(-1).contiguous(),
        )

    prepared = []
    for line, Bw in zip(lines, widths):
        rs = torch.tensor([r for r, _ in line], device=device, dtype=torch.long)
        cs = torch.tensor([c for _, c in line], device=device, dtype=torch.long)
        prepared.append((flatten_line(rs, cs, Bmax), Bw))

    def gather(vol, ni, pr, pc, off):
        rr = pr[:, None] + off[:, 0]
        cc = pc[:, None] + off[:, 1]
        nn = ni[:, None].expand(rr.shape)
        return vol[nn, rr, cc]

    pred_buf = torch.zeros(N * Bmax, device=device, dtype=dtype)

    def step(ni, pr, pc, rs, cs):
        acc = gather(x, ni, pr, pc, in_off) @ Win + bin_
        cur = F.relu(acc)
        f0[ni, pr, pc] = cur
        for li in range(L):
            src = f0 if li == 0 else g[li - 1]
            off1, off2 = lay_off[li]
            feat = gather(src, ni, pr, pc, off1).reshape(ni.shape[0], -1)
            hh = F.relu(feat @ W1[li] + b1[li])
            h[li][ni, pr, pc] = hh
            feat2 = gather(h[li], ni, pr, pc, off2).reshape(ni.shape[0], -1)
            gg = F.relu(feat2 @ W2[li] + b2[li])
            cur = cur + gg
            g[li][ni, pr, pc] = cur
        o = F.relu(cur @ oc1_w + oc1_b)
        pred = (o @ oc2_w + oc2_b)[:, 0]
        pred_buf[:pred.shape[0]] = pred

    static = [torch.empty_like(t) for t in prepared[0][0]]
    for dst, src in zip(static, prepared[0][0]):
        dst.copy_(src)
    for _ in range(2):
        step(*static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step(*static)

    def reset():
        x.zero_()
        f0.zero_()
        for t in h:
            t.zero_()
        for t in g:
            t.zero_()
        pred_buf.zero_()

    def replay_all(line_cb):
        reset()
        for (idx, _bw), Bw in zip(prepared, widths):
            for dst, src in zip(static, idx):
                dst.copy_(src)
            graph.replay()
            line_cb(idx[3], idx[4], Bw)
        torch.cuda.synchronize()

    return replay_all, pred_buf, x, R


def quant_u8(pred):
    return torch.round(pred.clamp(0, 1) * 255).clamp(0, 255).to(torch.uint8)


def model_input(img_u8, device):
    """与解码写回同一条算式：uint8 先变成 float32，再除以 255。"""
    t = torch.from_numpy(np.ascontiguousarray(img_u8))
    return (t.to(device=device, dtype=torch.float32) / 255).view(1, *img_u8.shape)


def sanity_match(model, img_t, device):
    """已知原图时，图外写回与 streaming_fused 的 8 比特预测应一致。"""
    ref = streaming_fused(model, img_t, graph=True).clamp(0, 1)
    ref_u8 = quant_u8(ref)[0]
    H, W = img_t.shape[1:]
    replay_all, pred_buf, x, R = make_runner(model, H, W, device, img_t.dtype)
    got = torch.empty(H, W, device=device, dtype=img_t.dtype)

    def on_line(rs, cs, Bw):
        r, c = rs[:Bw], cs[:Bw]
        got[r, c] = pred_buf[:Bw]
        x[0, R + r, R + c] = img_t[0, r, c]

    replay_all(on_line)
    got_u8 = quant_u8(got)
    diff = (got_u8 != ref_u8).sum().item()
    return int(diff), int(got_u8.numel())


def decode_causal(model, stego, d, device, dtype):
    H, W = stego.shape
    t0 = time.perf_counter()
    signed, tail, first = extract_folded(stego, d, H, W)
    t_extract = time.perf_counter() - t0
    err_t = torch.from_numpy(signed).to(device)
    first_t = torch.tensor(first, device=device, dtype=torch.int32)
    rec_t = torch.zeros(H, W, device=device, dtype=torch.int32)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    replay_all, pred_buf, x, R = make_runner(model, H, W, device, dtype)

    def on_line(rs, cs, Bw):
        r, c = rs[:Bw], cs[:Bw]
        pu = torch.round(pred_buf[:Bw].clamp(0, 1) * 255).to(torch.int32)
        m00 = (r == 0) & (c == 0)
        mrow = (r == 0) & (c > 0)
        mcol = (c == 0) & (r > 0)
        pu = torch.where(m00, first_t, pu)
        pu = torch.where(mrow, rec_t[0, (c - 1).clamp(min=0)], pu)
        pu = torch.where(mcol, rec_t[(r - 1).clamp(min=0), 0], pu)
        pix = pu + err_t[r, c]
        rec_t[r, c] = pix
        x[0, R + r, R + c] = pix.to(dtype) / 255

    replay_all(on_line)
    t_wave = time.perf_counter() - t1
    rec = rec_t.cpu().numpy()
    return rec, tail, first, t_extract, t_wave


def list_images():
    files = sorted(f for f in os.listdir(IMG_DIR)
                   if f.lower().endswith(('.png', '.bmp', '.tif', '.tiff', '.jpg', '.pgm')))
    out = []
    for f in files:
        im = cv2.imread(os.path.join(IMG_DIR, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if im.shape != (512, 512):
            im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        out.append((os.path.splitext(f)[0], im))
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_model(block_type='relu', n_filters=96, n_layers=11).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck.get('model') or ck.get('state_dict') or ck)
    model.eval()
    images = list_images()
    print(f'[imgs] {len(images)} {[n for n, _ in images]}', flush=True)
    name0, img0 = images[0]
    t = model_input(img0, device)
    diff, n = sanity_match(model, t, device)
    print(f'[sanity] {name0} 已知原图画布 vs streaming_fused uint8差 {diff}/{n}', flush=True)
    if diff:
        raise SystemExit('波前写回和官方 CUDA 图预测不一致，停止')

    rows = []
    keys = ['image', 'pred_s', 'embed_s', 'extract_s', 'decode_pred_s', 'total_s',
            'bpp', 'pixel_ok', 'payload_ok', 'max_abs', 'n_bad', 'header_ok']
    for name, img in images:
        print(f'[image] {name}', flush=True)
        img_t = model_input(img, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = streaming_fused(model, img_t, graph=True).clamp(0, 1)
        torch.cuda.synchronize()
        pred_s = time.perf_counter() - t0
        pu = quant_u8(pred)[0].cpu().numpy()
        t0 = time.perf_counter()
        stego, extra, bpp = embed_pack(img, pu)
        embed_s = time.perf_counter() - t0
        rec, tail, first, extract_s, wave_s = decode_causal(model, stego, D, device, img_t.dtype)
        bad = np.abs(rec.astype(np.int16) - img.astype(np.int16))
        n_bad = int((bad != 0).sum())
        max_abs = int(bad.max())
        pixel_ok = int(n_bad == 0)
        payload_ok = int(list(tail) == list(extra))
        header_ok = int(first == int(img[0, 0]))
        total = pred_s + embed_s + extract_s + wave_s
        rec_row = {
            'image': name, 'pred_s': f'{pred_s:.3f}', 'embed_s': f'{embed_s:.3f}',
            'extract_s': f'{extract_s:.3f}', 'decode_pred_s': f'{wave_s:.3f}',
            'total_s': f'{total:.3f}', 'bpp': f'{bpp:.4f}', 'pixel_ok': pixel_ok,
            'payload_ok': payload_ok, 'max_abs': max_abs, 'n_bad': n_bad,
            'header_ok': header_ok,
        }
        rows.append(rec_row)
        with open(OUT, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f'[done] {name} pred={pred_s:.2f}s embed={embed_s:.2f}s '
              f'extract={extract_s:.2f}s dec_pred={wave_s:.2f}s total={total:.2f}s '
              f'bpp={bpp:.4f} pixel_ok={pixel_ok} payload_ok={payload_ok} '
              f'max={max_abs} bad={n_bad}', flush=True)

    tot = np.array([float(r['total_s']) for r in rows])
    print(f'[avg] n={len(rows)} total={tot.mean():.2f}s ({tot.mean()/60:.2f} min) '
          f'pred={np.mean([float(r["pred_s"]) for r in rows]):.2f}s '
          f'embed={np.mean([float(r["embed_s"]) for r in rows]):.2f}s '
          f'extract={np.mean([float(r["extract_s"]) for r in rows]):.2f}s '
          f'dec_pred={np.mean([float(r["decode_pred_s"]) for r in rows]):.2f}s '
          f'pixel_ok={sum(int(r["pixel_ok"]) for r in rows)}/{len(rows)} '
          f'payload_ok={sum(int(r["payload_ok"]) for r in rows)}/{len(rows)}', flush=True)
    print(f'[csv] {OUT}', flush=True)


if __name__ == '__main__':
    main()
