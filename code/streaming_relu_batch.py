"""流式缓存（向量化）ReLU batch，从 exp_analysis/time_streaming_batch 抽出。"""
import sys, os
import numpy as np
import torch
import torch.nn.functional as F

EXPAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXPAN)
from train_eval import wavefront_schedule


@torch.inference_mode()
def streaming_wavefront_relu_batch(model, imgs, device, schedule=(4, 1)):
    """imgs: (N,H,W) float on device → recon (N,H,W) on device."""
    model.eval()
    N, H, W = imgs.shape
    C = model.input_conv[0].conv.out_channels
    L = model.n_layers
    R = model.get_exact_receptive_radius()
    a, b = schedule
    P, Q = H + 2 * R, W + 2 * R

    x = torch.zeros(N, P, Q, device=device)
    x[:, R, R:R + W] = imgs[:, 0, :]
    x[:, R:R + H, R] = imgs[:, :, 0]
    f0 = torch.zeros(N, P, Q, C, device=device)
    h = [torch.zeros(N, P, Q, 2 * C, device=device) for _ in range(L)]
    g = [torch.zeros(N, P, Q, C, device=device) for _ in range(L)]
    recon = torch.zeros(N, H, W, device=device)

    in_w = model.input_conv[0].conv.weight
    in_b = model.input_conv[0].conv.bias
    A_off = [(dr, dc) for dr in range(-3, 0) for dc in range(-3, 4)] + \
            [(0, dc) for dc in range(-3, 0)]
    A_w = [in_w[:, 0, dr + 3, dc + 3] for (dr, dc) in A_off]

    W1c, W1l, W1ul, W1u, W1ur, b1 = [], [], [], [], [], []
    W2c, W2l, W2ul, W2u, W2ur, b2 = [], [], [], [], [], []
    for blk in model.hidden:
        w = blk.conv1.conv.weight
        W1c.append(w[:, :, 1, 1].t()); W1l.append(w[:, :, 1, 0].t())
        W1ul.append(w[:, :, 0, 0].t()); W1u.append(w[:, :, 0, 1].t()); W1ur.append(w[:, :, 0, 2].t())
        b1.append(blk.conv1.conv.bias)
        w = blk.conv2.conv.weight
        W2c.append(w[:, :, 1, 1].t()); W2l.append(w[:, :, 1, 0].t())
        W2ul.append(w[:, :, 0, 0].t()); W2u.append(w[:, :, 0, 1].t()); W2ur.append(w[:, :, 0, 2].t())
        b2.append(blk.conv2.conv.bias)

    oc1_w = model.output_conv[0].weight.view(C, C).t()
    oc1_b = model.output_conv[0].bias
    oc2_w = model.output_conv[2].weight.view(1, C).t()
    oc2_b = model.output_conv[2].bias

    lines = wavefront_schedule(H, W, a, b)
    n_idx = torch.arange(N, device=device)

    for line in lines:
        B = len(line)
        rs = torch.tensor([r for r, _ in line], device=device, dtype=torch.long)
        cs = torch.tensor([c for _, c in line], device=device, dtype=torch.long)
        pr, pc = R + rs, R + cs
        ni = n_idx[:, None].expand(N, B)
        pr2, pc2 = pr[None, :].expand(N, B), pc[None, :].expand(N, B)
        rs2, cs2 = rs[None, :].expand(N, B), cs[None, :].expand(N, B)
        x[ni, pr2, pc2] = imgs[ni, rs2, cs2]

        NB = N * B
        pr_f, pc_f, ni_f = pr2.reshape(-1), pc2.reshape(-1), ni.reshape(-1)

        acc = in_b.unsqueeze(0).expand(NB, C).clone()
        for (dr, dc), w in zip(A_off, A_w):
            acc += x[ni_f, pr_f + dr, pc_f + dc].unsqueeze(1) * w.unsqueeze(0)
        cur = F.relu(acc)
        f0[ni_f, pr_f, pc_f] = cur

        for l in range(L):
            inp = f0 if l == 0 else g[l - 1]
            aa = b1[l].unsqueeze(0).expand(NB, -1).clone()
            aa += cur @ W1c[l]
            aa += inp[ni_f, pr_f, pc_f - 1] @ W1l[l]
            aa += inp[ni_f, pr_f - 1, pc_f - 1] @ W1ul[l]
            aa += inp[ni_f, pr_f - 1, pc_f] @ W1u[l]
            aa += inp[ni_f, pr_f - 1, pc_f + 1] @ W1ur[l]
            hh = F.relu(aa)
            h[l][ni_f, pr_f, pc_f] = hh

            ab = b2[l].unsqueeze(0).expand(NB, -1).clone()
            ab += hh @ W2c[l]
            ab += h[l][ni_f, pr_f, pc_f - 1] @ W2l[l]
            ab += h[l][ni_f, pr_f - 1, pc_f - 1] @ W2ul[l]
            ab += h[l][ni_f, pr_f - 1, pc_f] @ W2u[l]
            ab += h[l][ni_f, pr_f - 1, pc_f + 1] @ W2ur[l]
            gg = F.relu(ab)
            out = cur + gg
            g[l][ni_f, pr_f, pc_f] = out
            cur = out

        o = F.relu(cur @ oc1_w + oc1_b)
        pred = o @ oc2_w + oc2_b
        recon[ni_f, rs2.reshape(-1), cs2.reshape(-1)] = pred[:, 0]

    return recon


def _pack_relu_gemm_weights(model):
    """与 streaming_wavefront_relu_batch 完全相同的权重打包。"""
    in_w = model.input_conv[0].conv.weight
    in_b = model.input_conv[0].conv.bias
    A_off = [(dr, dc) for dr in range(-3, 0) for dc in range(-3, 4)] + \
            [(0, dc) for dc in range(-3, 0)]
    A_w = [in_w[:, 0, dr + 3, dc + 3] for (dr, dc) in A_off]

    W1c, W1l, W1ul, W1u, W1ur, b1 = [], [], [], [], [], []
    W2c, W2l, W2ul, W2u, W2ur, b2 = [], [], [], [], [], []
    for blk in model.hidden:
        w = blk.conv1.conv.weight
        W1c.append(w[:, :, 1, 1].t()); W1l.append(w[:, :, 1, 0].t())
        W1ul.append(w[:, :, 0, 0].t()); W1u.append(w[:, :, 0, 1].t()); W1ur.append(w[:, :, 0, 2].t())
        b1.append(blk.conv1.conv.bias)
        w = blk.conv2.conv.weight
        W2c.append(w[:, :, 1, 1].t()); W2l.append(w[:, :, 1, 0].t())
        W2ul.append(w[:, :, 0, 0].t()); W2u.append(w[:, :, 0, 1].t()); W2ur.append(w[:, :, 0, 2].t())
        b2.append(blk.conv2.conv.bias)

    oc1_w = model.output_conv[0].weight.view(
        model.output_conv[0].out_channels, model.output_conv[0].in_channels).t()
    oc1_b = model.output_conv[0].bias
    oc2_w = model.output_conv[2].weight.view(1, -1).t()
    oc2_b = model.output_conv[2].bias
    return dict(A_off=A_off, A_w=A_w, in_b=in_b,
                W1c=W1c, W1l=W1l, W1ul=W1ul, W1u=W1u, W1ur=W1ur, b1=b1,
                W2c=W2c, W2l=W2l, W2ul=W2ul, W2u=W2u, W2ur=W2ur, b2=b2,
                oc1_w=oc1_w, oc1_b=oc1_b, oc2_w=oc2_w, oc2_b=oc2_b)


@torch.inference_mode()
def teacher_forcing_relu_gemm(model, imgs, device):
    """编码端并行 GEMM Teacher-Forcing：算术与流式缓存逐项相同，但一次算完全图。

    训练仍用 MaskedConv2d；部署时编码端走本函数（快），解码端走
    streaming_wavefront_relu_batch（因果）。二者应对同一输入逐像素一致。
    imgs: (N,H,W) float on device → recon (N,H,W)
    """
    model.eval()
    N, H, W = imgs.shape
    C = model.input_conv[0].conv.out_channels
    L = model.n_layers
    R = model.get_exact_receptive_radius()
    P, Q = H + 2 * R, W + 2 * R
    pk = _pack_relu_gemm_weights(model)

    x = torch.zeros(N, P, Q, device=device)
    x[:, R:R + H, R:R + W] = imgs

    rs = torch.arange(H, device=device)
    cs = torch.arange(W, device=device)
    rr, cc = torch.meshgrid(rs, cs, indexing='ij')
    HW = H * W
    pr = (R + rr).reshape(-1)
    pc = (R + cc).reshape(-1)
    ni = torch.arange(N, device=device)[:, None].expand(N, HW).reshape(-1)
    pr_f = pr[None, :].expand(N, HW).reshape(-1)
    pc_f = pc[None, :].expand(N, HW).reshape(-1)
    NB = N * HW

    acc = pk['in_b'].unsqueeze(0).expand(NB, C).clone()
    for (dr, dc), w in zip(pk['A_off'], pk['A_w']):
        acc += x[ni, pr_f + dr, pc_f + dc].unsqueeze(1) * w.unsqueeze(0)
    cur = F.relu(acc)

    f0 = torch.zeros(N, P, Q, C, device=device)
    f0[ni, pr_f, pc_f] = cur
    g_map = None

    for l in range(L):
        inp = f0 if l == 0 else g_map
        aa = pk['b1'][l].unsqueeze(0).expand(NB, -1).clone()
        aa += cur @ pk['W1c'][l]
        aa += inp[ni, pr_f, pc_f - 1] @ pk['W1l'][l]
        aa += inp[ni, pr_f - 1, pc_f - 1] @ pk['W1ul'][l]
        aa += inp[ni, pr_f - 1, pc_f] @ pk['W1u'][l]
        aa += inp[ni, pr_f - 1, pc_f + 1] @ pk['W1ur'][l]
        hh = F.relu(aa)

        h_map = torch.zeros(N, P, Q, 2 * C, device=device)
        h_map[ni, pr_f, pc_f] = hh

        ab = pk['b2'][l].unsqueeze(0).expand(NB, -1).clone()
        ab += hh @ pk['W2c'][l]
        ab += h_map[ni, pr_f, pc_f - 1] @ pk['W2l'][l]
        ab += h_map[ni, pr_f - 1, pc_f - 1] @ pk['W2ul'][l]
        ab += h_map[ni, pr_f - 1, pc_f] @ pk['W2u'][l]
        ab += h_map[ni, pr_f - 1, pc_f + 1] @ pk['W2ur'][l]
        gg = F.relu(ab)
        out = cur + gg
        g_map = torch.zeros(N, P, Q, C, device=device)
        g_map[ni, pr_f, pc_f] = out
        cur = out

    o = F.relu(cur @ pk['oc1_w'] + pk['oc1_b'])
    pred = o @ pk['oc2_w'] + pk['oc2_b']
    return pred[:, 0].reshape(N, H, W)


def tile_image(img_np, S):
    H, W = img_np.shape
    tiles = []
    for i in range(0, H, S):
        for j in range(0, W, S):
            tiles.append(img_np[i:i + S, j:j + S])
    return np.stack(tiles, axis=0)


def stitch_tiles(tiles, S, H=512, W=512):
    """tiles (N,S,S) -> (H,W)"""
    out = np.zeros((H, W), dtype=tiles.dtype)
    k = 0
    for i in range(0, H, S):
        for j in range(0, W, S):
            out[i:i + S, j:j + S] = tiles[k]
            k += 1
    return out
