"""1-D CNN baselines, written from the original papers.

- ResNet1d: Wang, Yan & Oates (2017), "Time series classification from
  scratch with deep neural networks": three residual blocks (64, 128, 128
  filters; kernels 8, 5, 3), global average pooling. The PTB-XL benchmark's
  resnet1d_wang is a variant of this network. ResNet1dDilated keeps every
  weight shape but dilates the blocks by 1, 6 and 24 (receptive field 4 s).
- InceptionTime: Ismail Fawaz et al. (2020): six inception modules (32
  filters per branch, kernels 40/20/10, bottleneck 32, max-pool branch),
  residual connection every three modules. One network, not the paper's
  ensemble of five.
- XResNet1d101: ResNet-101 with the "bag of tricks" changes (He et al. 2019):
  3-conv stem, ResNet-D average-pool shortcuts, bottleneck blocks [3, 4, 23, 3]
  with expansion 4; 1-D kernels of size 5 as in the PTB-XL benchmark's
  xresnet1d101.

All return one logit (PAC vs rest).
"""

from __future__ import annotations

import torch
from torch import nn


def conv_bn(c_in, c_out, k, stride=1, act=True, zero_bn=False, dilation=1):
    pad = "same" if stride == 1 else k // 2
    layers = [nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, dilation=dilation, bias=False),
              nn.BatchNorm1d(c_out)]
    if zero_bn:
        nn.init.zeros_(layers[1].weight)
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------
# Wang et al. 2017 ResNet
# ----------------------------------------------------------------------------

class WangBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation=1):
        super().__init__()
        d = dilation
        self.body = nn.Sequential(conv_bn(c_in, c_out, 8, dilation=d), conv_bn(c_out, c_out, 5, dilation=d),
                                  conv_bn(c_out, c_out, 3, act=False, dilation=d))
        self.short = conv_bn(c_in, c_out, 1, act=False) if c_in != c_out else nn.BatchNorm1d(c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class ResNet1d(nn.Module):
    """dilations=(1, 1, 1) is the original network (receptive field 40 samples = 0.4 s at 100 Hz).
    dilations=(1, 6, 24) keeps every weight shape (same parameters and MACs) but widens the receptive
    field to 1 + 13 * (1 + 6 + 24) = 404 samples (4.0 s, several RR intervals), so the network can
    see prematurity. Each block's span (13 * d) exceeds the next block's dilation, so there are no gaps."""

    def __init__(self, c_in, filters=(64, 128, 128), dilations=(1, 1, 1)):
        super().__init__()
        blocks, c = [], c_in
        for f, d in zip(filters, dilations):
            blocks.append(WangBlock(c, f, d))
            c = f
        self.features = nn.Sequential(*blocks)
        self.head = nn.Linear(c, 1)

    def forward(self, x):
        return self.head(self.features(x).mean(-1)).squeeze(-1)


# ----------------------------------------------------------------------------
# InceptionTime
# ----------------------------------------------------------------------------

class InceptionModule(nn.Module):
    def __init__(self, c_in, nf=32, kernels=(40, 20, 10), bottleneck=32):
        super().__init__()
        use_b = c_in > 1
        self.bottleneck = nn.Conv1d(c_in, bottleneck, 1, bias=False) if use_b else nn.Identity()
        cb = bottleneck if use_b else c_in
        self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding="same", bias=False) for k in kernels])
        self.pool_conv = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(c_in, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        b = self.bottleneck(x)
        out = [c(b) for c in self.convs] + [self.pool_conv(x)]
        return self.act(self.bn(torch.cat(out, 1)))


class InceptionTime(nn.Module):
    def __init__(self, c_in, nf=32, depth=6):
        super().__init__()
        self.mods = nn.ModuleList()
        self.shorts = nn.ModuleList()
        c, res_c = c_in, c_in
        for d in range(depth):
            self.mods.append(InceptionModule(c, nf))
            c = nf * 4
            if d % 3 == 2:
                self.shorts.append(conv_bn(res_c, c, 1, act=False))
                res_c = c
        self.act = nn.ReLU(inplace=True)
        self.head = nn.Linear(c, 1)

    def forward(self, x):
        res = x
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = self.act(x + self.shorts[d // 3](res))
                res = x
        return self.head(x.mean(-1)).squeeze(-1)


# ----------------------------------------------------------------------------
# XResNet1d101
# ----------------------------------------------------------------------------

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, c_in, width, stride, k=5):
        super().__init__()
        c_out = width * self.expansion
        self.body = nn.Sequential(conv_bn(c_in, width, 1), conv_bn(width, width, k, stride=stride),
                                  conv_bn(width, c_out, 1, act=False, zero_bn=True))
        short = []
        if stride != 1:
            short.append(nn.AvgPool1d(2, ceil_mode=True))
        if c_in != c_out:
            short.append(conv_bn(c_in, c_out, 1, act=False))
        self.short = nn.Sequential(*short)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class XResNet1d(nn.Module):
    def __init__(self, c_in, layers=(3, 4, 23, 3), k=5):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(c_in, 32, k, stride=2), conv_bn(32, 32, k), conv_bn(32, 64, k),
                                  nn.MaxPool1d(3, stride=2, padding=1))
        blocks, c = [], 64
        for i, (n, w) in enumerate(zip(layers, (64, 128, 256, 512))):
            for j in range(n):
                blocks.append(Bottleneck(c, w, stride=2 if (j == 0 and i > 0) else 1, k=k))
                c = w * 4
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1)).squeeze(-1)


def ResNet1dDilated(c_in):
    return ResNet1d(c_in, dilations=(1, 6, 24))


MODELS = {"resnet1d": ResNet1d, "resnet1d_dil": ResNet1dDilated, "inceptiontime": InceptionTime,
          "xresnet1d101": XResNet1d}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
