"""把官方波前里逐拍的小核合并成一次矩阵乘，索引在计时前放到 GPU。

数学和 exp_analysis/time_streaming_batch.py 的流式缓存相同：
每个像素只用掩码允许的邻域，左邻和右上方必须来自已经算完的波前线。
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'exp_analysis'))
from models import MaskedConv2d


def conv_taps(conv):
    """MaskedConv2d 里掩码为 1 的偏移 (dr, dc)，相对核中心。"""
    if not isinstance(conv, MaskedConv2d):
        raise TypeError(type(conv))
    m = conv.mask[0, 0]
    kH, kW = m.shape
    yc, xc = kH // 2, kW // 2
    taps = []
    for i in range(kH):
        for j in range(kW):
            if float(m[i, j]) > 0:
                taps.append((i - yc, j - xc))
    return taps


def pack_weight(conv, taps):
    w = conv.conv.weight
    kH, kW = w.shape[-2:]
    yc, xc = kH // 2, kW // 2
    cols = [w[:, :, yc + dr, xc + dc] for dr, dc in taps]
    packed = torch.cat(cols, dim=1).t().contiguous()
    return packed, conv.conv.bias


def schedule_ab(taps):
    """由掩码决定波前斜率。有同一行的左邻时，列必须逐个往后；没有时，整行一起算。"""
    same_left = any(dr == 0 and dc < 0 for dr, dc in taps)
    future = any(dr > 0 or (dr == 0 and dc > 0) for dr, dc in taps)
    if future:
        raise RuntimeError('掩码看到了未来像素: %s' % (taps,))
    max_right = max([dc for dr, dc in taps if dr < 0] or [0])
    if same_left:
        return max_right + 1, 1
    return 1, 0


def make_lines(H, W, a, b):
    lines = {}
    for r in range(H):
        for c in range(W):
            lines.setdefault(a * r + b * c, []).append((r, c))
    return [lines[k] for k in sorted(lines.keys())]


def _all_taps(model):
    taps = list(conv_taps(model.input_conv[0]))
    for blk in model.hidden:
        taps.extend(conv_taps(blk.conv1))
        taps.extend(conv_taps(blk.conv2))
    return taps


def _pad_radius(taps):
    if not taps:
        return 1
    return max(max(abs(dr), abs(dc)) for dr, dc in taps)


@torch.no_grad()
def streaming_fused(model, imgs, schedule=None, graph=False):
    """imgs: (N,H,W) float，与权重同一 device / dtype。返回 (N,H,W)。"""
    model.eval()
    N, H, W = imgs.shape
    device = imgs.device
    dtype = imgs.dtype
    C = model.input_conv[0].conv.out_channels
    L = model.n_layers

    in_taps = conv_taps(model.input_conv[0])
    layer_taps = [(conv_taps(blk.conv1), conv_taps(blk.conv2)) for blk in model.hidden]
    all_taps = list(in_taps)
    for t1, t2 in layer_taps:
        all_taps.extend(t1)
        all_taps.extend(t2)
    if schedule is None:
        a, b = schedule_ab(all_taps)
    else:
        a, b = schedule
    # 和官方流式同一圈零填充。图重放的空像素写到画布右下角，不占用 (0,0)。
    R = max(_pad_radius(all_taps), 1)
    P, Q = H + 2 * R, W + 2 * R

    x = torch.zeros(N, P, Q, device=device, dtype=dtype)
    x[:, R, R:R + W] = imgs[:, 0, :]
    x[:, R:R + H, R] = imgs[:, :, 0]
    f0 = torch.zeros(N, P, Q, C, device=device, dtype=dtype)
    h = [torch.zeros(N, P, Q, 2 * C, device=device, dtype=dtype) for _ in range(L)]
    g = [torch.zeros(N, P, Q, C, device=device, dtype=dtype) for _ in range(L)]
    recon = torch.zeros(N, H, W, device=device, dtype=dtype)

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
            # 底部填充行，因果核只朝上朝左看，读不到这一行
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
    for line, B in zip(lines, widths):
        rs = torch.tensor([r for r, _ in line], device=device, dtype=torch.long)
        cs = torch.tensor([c for _, c in line], device=device, dtype=torch.long)
        prepared.append((flatten_line(rs, cs, Bmax if graph else B), B))

    def gather(vol, ni, pr, pc, off):
        rr = pr[:, None] + off[:, 0]
        cc = pc[:, None] + off[:, 1]
        nn = ni[:, None].expand(rr.shape)
        return vol[nn, rr, cc]

    pred_buf = torch.zeros(N * (Bmax if graph else Bmax), device=device, dtype=dtype)

    def step(ni, pr, pc, rs, cs):
        x[ni, pr, pc] = imgs[ni, rs, cs]
        acc = gather(x, ni, pr, pc, in_off) @ Win + bin_
        cur = F.relu(acc)
        f0[ni, pr, pc] = cur
        for l in range(L):
            src = f0 if l == 0 else g[l - 1]
            off1, off2 = lay_off[l]
            feat = gather(src, ni, pr, pc, off1).reshape(ni.shape[0], -1)
            hh = F.relu(feat @ W1[l] + b1[l])
            h[l][ni, pr, pc] = hh
            feat2 = gather(h[l], ni, pr, pc, off2).reshape(ni.shape[0], -1)
            gg = F.relu(feat2 @ W2[l] + b2[l])
            cur = cur + gg
            g[l][ni, pr, pc] = cur
        o = F.relu(cur @ oc1_w + oc1_b)
        pred = (o @ oc2_w + oc2_b)[:, 0]
        pred_buf[:pred.shape[0]] = pred

    def commit(ni, rs, cs, B, padded):
        if not padded:
            recon[ni, rs, cs] = pred_buf[:ni.numel()]
            return
        pred = pred_buf.view(N, -1)
        rs_real = rs[:B]
        cs_real = cs[:B]
        for n in range(N):
            recon[n, rs_real, cs_real] = pred[n, :B]

    if not graph:
        for (ni, pr, pc, rs, cs), B in prepared:
            step(ni, pr, pc, rs, cs)
            commit(ni, rs, cs, B, False)
        return recon

    static = [torch.empty_like(t) for t in prepared[0][0]]
    for dst, src in zip(static, prepared[0][0]):
        dst.copy_(src)
    for _ in range(2):
        step(*static)
    torch.cuda.synchronize()
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        step(*static)
    # 捕获时写脏了缓存，正式重放前清掉，只保留首行首列的已知像素
    x.zero_()
    f0.zero_()
    for t in h:
        t.zero_()
    for t in g:
        t.zero_()
    pred_buf.zero_()
    recon.zero_()
    x[:, R, R:R + W] = imgs[:, 0, :]
    x[:, R:R + H, R] = imgs[:, :, 0]
    for (idx, _B), B in zip(prepared, widths):
        for dst, src in zip(static, idx):
            dst.copy_(src)
        cuda_graph.replay()
        commit(idx[0], idx[3], idx[4], B, True)
    return recon
