"""速度实验用的三种预测器。解码约束写在各自的前向里。"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'exp_analysis'))
from models import MaskedConv2d, build_model


def make_k3(n_layers=11, n_filters=96):
    """第一层从 7×7 改成 3×3。波前斜率从 4 降到 2，感受野半径少 2。"""
    model = build_model(block_type='relu', n_filters=n_filters, n_layers=n_layers)
    model.input_conv[0] = MaskedConv2d(1, n_filters, kernel_size=3, padding=1, mask_type='A')
    return model


def _keep_above(conv):
    """只留核里中心行以上的权重，同一行和下面全部清掉。"""
    yc = conv.mask.shape[-2] // 2
    conv.mask[:, :, yc:, :] = 0
    with torch.no_grad():
        conv.conv.weight.mul_(conv.mask)


def make_row(n_layers=11, n_filters=96):
    """只看上面几行，不看同一行。整行可以一次并行。"""
    model = build_model(block_type='relu', n_filters=n_filters, n_layers=n_layers)
    _keep_above(model.input_conv[0])
    for blk in model.hidden:
        _keep_above(blk.conv1)
        _keep_above(blk.conv2)
    return model


class CheckerNet(nn.Module):
    """黑白格：输入是已知像素和掩码两通道，未知像素置 0。一次卷积得到一种颜色。"""

    def __init__(self, n_filters=96, n_layers=5):
        super().__init__()
        self.n_layers = n_layers
        self.n_filters = n_filters
        self.input_conv = nn.Sequential(
            nn.Conv2d(2, n_filters, kernel_size=7, padding=3),
            nn.ReLU(),
        )
        blocks = []
        for _ in range(n_layers):
            blocks.append(nn.Conv2d(n_filters, 2 * n_filters, 3, padding=1))
            blocks.append(nn.ReLU())
            blocks.append(nn.Conv2d(2 * n_filters, n_filters, 3, padding=1))
            blocks.append(nn.ReLU())
        self.blocks = nn.ModuleList(blocks)
        self.output_conv = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, 1),
            nn.ReLU(),
            nn.Conv2d(n_filters, 1, 1),
        )

    def forward_full_(self, x):
        h = self.input_conv(x)
        it = iter(self.blocks)
        for conv1, relu1, conv2, relu2 in zip(it, it, it, it):
            residual = h
            y = relu1(conv1(h))
            y = relu2(conv2(y))
            h = residual + y
        return self.output_conv(h)


def checker_predict(model, img01):
    """img01: (H,W) float tensor，0~1。两种颜色各一次前向，互不可见。"""
    if img01.dim() == 2:
        img01 = img01[None, None]
    B, _, H, W = img01.shape
    device = img01.device
    yy = torch.arange(H, device=device)[:, None]
    xx = torch.arange(W, device=device)[None, :]
    parity = (yy + xx) & 1
    pred = torch.empty(B, 1, H, W, device=device, dtype=img01.dtype)
    for p in (0, 1):
        held = parity == p
        val = img01.clone()
        val[:, :, held] = 0
        known = torch.ones(1, 1, H, W, device=device, dtype=img01.dtype)
        known[:, :, held] = 0
        inp = torch.cat([val, known.expand(B, -1, -1, -1)], dim=1)
        out = model.forward_full_(inp).clamp(0, 1)
        pred[:, :, held] = out[:, :, held]
    return pred
