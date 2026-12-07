"""
模型定义：Gated PixelCNN（基线，忠实复刻 exp_wavefront/model.py）
+ ReLU 残差变体（消融实验：验证 GatedActivation 是否合理）

两种模型接口一致：
  - forward_full_(x) -> (B,1,H,W)  不 squeeze 的推理路径
  - forward_full(x)  -> (B,H,W)
  - get_exact_receptive_radius() -> int
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Module):
    """掩码卷积：mask_type='A' 屏蔽中心，'B' 允许中心（与原始代码逐位一致）"""

    def __init__(self, in_channels, out_channels, kernel_size, mask_type='B',
                 stride=1, padding=0, bias=True):
        super().__init__()
        assert mask_type in ('A', 'B')
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=bias)
        self.register_buffer('mask', torch.ones_like(self.conv.weight.data))

        kH, kW = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        yc, xc = kH // 2, kW // 2
        mask = torch.ones_like(self.conv.weight.data)
        for i in range(kH):
            for j in range(kW):
                if i > yc or (i == yc and j > xc):
                    mask[:, :, i, j] = 0
        if mask_type == 'A':
            mask[:, :, yc, xc] = 0
        self.mask.data.copy_(mask)

    def forward(self, x):
        masked_weight = self.conv.weight * self.mask
        return F.conv2d(
            x, masked_weight, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups)


class GatedActivation(nn.Module):
    """门控激活：tanh(content) * sigmoid(gate) —— 经典 PixelCNN 门控"""

    def forward(self, x):
        x, gate = x.chunk(2, dim=1)
        return torch.tanh(x) * torch.sigmoid(gate)


class GatedResidualBlock(nn.Module):
    """门控残差块：两个 3x3 掩码卷积 + 门控激活 + 残差（基线）"""

    def __init__(self, channels, dropout=0.0):
        super().__init__()
        self.conv1 = MaskedConv2d(channels, 2 * channels, 3, padding=1, mask_type='B')
        self.conv2 = MaskedConv2d(channels, 2 * channels, 3, padding=1, mask_type='B')
        self.gate = GatedActivation()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.gate(self.conv1(x))
        x = self.drop(x)
        x = self.gate(self.conv2(x))
        return residual + x


class ReLUResidualBlock(nn.Module):
    """ReLU 残差块（消融变体）：同样两个 3x3 掩码卷积，但用 ReLU 替代门控。
    结构：conv1(ch->2ch) -> ReLU -> conv2(2ch->ch) -> +residual
    参数量与 GatedResidualBlock 完全一致，仅激活方式不同（公平消融）。"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = MaskedConv2d(channels, 2 * channels, 3, padding=1, mask_type='B')
        self.conv2 = MaskedConv2d(2 * channels, channels, 3, padding=1, mask_type='B')

    def forward(self, x):
        residual = x
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return residual + x


class PixelCNN(nn.Module):
    """像素预测网络：输入卷积 + n_layers 个残差块 + 输出卷积"""

    def __init__(self, in_channels=1, n_filters=64, n_layers=11, block_type='gated'):
        super().__init__()
        self.n_layers = n_layers
        self.block_type = block_type
        self.input_conv = nn.Sequential(
            MaskedConv2d(in_channels, n_filters, kernel_size=7, padding=3, mask_type='A'),
            nn.ReLU()
        )
        if block_type == 'gated':
            self.hidden = nn.ModuleList(
                [GatedResidualBlock(n_filters, dropout=0.0) for _ in range(n_layers)])
        elif block_type == 'relu':
            self.hidden = nn.ModuleList(
                [ReLUResidualBlock(n_filters) for _ in range(n_layers)])
        else:
            raise ValueError(f"unknown block_type: {block_type}")
        self.output_conv = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, 1),
            nn.ReLU(),
            nn.Conv2d(n_filters, 1, 1),
        )

    def forward_full_(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() != 4:
            raise ValueError(f"期望输入维度为 3 或 4，实际为 {x.dim()}")
        x = self.input_conv(x)
        for block in self.hidden:
            x = block(x)
        return self.output_conv(x)

    def forward_full(self, x):
        return self.forward_full_(x).squeeze(1)

    def forward(self, x):
        return self.forward_full(x)

    def get_exact_receptive_radius(self):
        # 输入 7x7 卷积贡献 ±3；每个残差块含两个 3x3 卷积，各贡献 ±1
        return 3 + 2 * self.n_layers


def build_model(block_type='gated', n_filters=64, n_layers=11):
    return PixelCNN(in_channels=1, n_filters=n_filters, n_layers=n_layers,
                    block_type=block_type)
