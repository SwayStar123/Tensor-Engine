"""Tiny torchvision/timm-style models and equivalent respellings (F200-D02)."""
import torch
from torch import nn
import torch.nn.functional as F


class ManualBN(nn.Module):
    """BatchNorm2d in train mode, spelled with mean/var (no running stats)."""
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        m = x.mean((0, 2, 3), keepdim=True)
        v = (x - m).square().mean((0, 2, 3), keepdim=True)
        return (x - m) / torch.sqrt(v + self.eps) * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class FuncBN(nn.BatchNorm2d):
    def forward(self, x):
        return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.1, self.eps)


class Basic(nn.Module):
    """ResNet basic block; `spell` picks an equivalent spelling."""
    def __init__(self, c, norm=nn.BatchNorm2d, spell="plain"):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = norm(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = norm(c)
        self.spell = spell

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.spell == "plain":
            out = out + x
        elif self.spell == "flipped":
            out = x + out
        elif self.spell == "inplace":
            out += x
        elif self.spell == "torch_add":
            out = torch.add(out, x)
        elif self.spell == "stack_sum":
            out = torch.stack((out, x)).sum(0)
        elif self.spell == "lerp":
            out = 2 * torch.lerp(out, x, 0.5)
        elif self.spell == "sub_neg":
            out = out - (-x)
        return torch.relu(out)


class ResNet(nn.Module):
    def __init__(self, width, norm=nn.BatchNorm2d, spell="plain", head="pool", classes=3, blocks=1):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = norm(width)
        self.blocks = nn.Sequential(*[Basic(width, norm, spell) for _ in range(blocks)])
        self.fc = nn.Linear(width, classes)
        self.head = head

    def forward(self, x):
        x = self.blocks(torch.relu(self.bn(self.stem(x))))
        if self.head == "pool":
            x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        elif self.head == "mean":
            x = x.mean((2, 3))
        elif self.head == "flatmean":
            x = x.flatten(2).mean(-1)
        elif self.head == "avgpool_k":
            x = F.avg_pool2d(x, x.shape[-1]).flatten(1)
        elif self.head == "sumdiv":
            x = x.sum((2, 3)) / (x.shape[2] * x.shape[3])
        return self.fc(x)


class SE(nn.Module):
    def __init__(self, c, r=4, spell="conv"):
        super().__init__()
        self.spell = spell
        if spell == "linear":
            self.fc1, self.fc2 = nn.Linear(c, c // r), nn.Linear(c // r, c)
        else:
            self.fc1, self.fc2 = nn.Conv2d(c, c // r, 1), nn.Conv2d(c // r, c, 1)

    def forward(self, x):
        if self.spell == "linear":
            s = x.mean((2, 3))
            s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
            return x * s[:, :, None, None]
        if self.spell == "conv_mean":
            s = x.mean((2, 3), keepdim=True)
        else:
            s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
        return s * x if self.spell == "flipped" else x * s


class MBConv(nn.Module):
    """Inverted residual: 1x1 expand, depthwise 3x3, optional SE, 1x1 project."""
    def __init__(self, c, expand=2, se=None, dw="groups", norm=nn.BatchNorm2d):
        super().__init__()
        h = c * expand
        self.expand = nn.Conv2d(c, h, 1, bias=False)
        self.bn1 = norm(h)
        self.dw_spell = dw
        self.dw = nn.Conv2d(h, h, 3, padding=1, groups=h, bias=False)
        self.bn2 = norm(h)
        self.se = SE(h, 4, se) if se else nn.Identity()
        self.project = nn.Conv2d(h, c, 1, bias=False)
        self.bn3 = norm(c)

    def depthwise(self, x):
        if self.dw_spell == "groups":
            return self.dw(x)
        if self.dw_spell == "functional":
            return F.conv2d(x, self.dw.weight, None, 1, 1, 1, x.shape[1])
        if self.dw_spell == "unfold":      # per-channel 3x3 correlation spelled with unfold + einsum
            b, c, hh, ww = x.shape
            cols = F.unfold(x, 3, padding=1).view(b, c, 9, hh * ww)
            return torch.einsum("bckp,ck->bcp", cols, self.dw.weight.view(c, 9)).view(b, c, hh, ww)
        if self.dw_spell == "batchfold":   # channels folded into the batch, one shared-shape conv per channel
            b, c, hh, ww = x.shape
            return F.conv2d(x.reshape(1, b * c, hh, ww), self.dw.weight.repeat(b, 1, 1, 1), None, 1, 1, 1, b * c).view(b, c, hh, ww)

    def forward(self, x):
        y = F.relu6(self.bn1(self.expand(x)))
        y = F.relu6(self.bn2(self.depthwise(y)))
        return x + self.bn3(self.project(self.se(y)))


class MobileNet(nn.Module):
    def __init__(self, width, classes=3, **kw):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = kw.get("norm", nn.BatchNorm2d)(width)
        self.block = MBConv(width, **kw)
        self.fc = nn.Linear(width, classes)

    def forward(self, x):
        return self.fc(self.block(F.relu6(self.bn(self.stem(x)))).mean((2, 3)))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class CNBlock(nn.Module):
    """ConvNeXt block: dw 7x7 (here 3x3), LN, 1x1 expand, GELU, 1x1 project, layer scale, residual."""
    def __init__(self, c, spell="nhwc", ls=1e-6, ls_spell="view", k=3):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.spell, self.ls_spell = spell, ls_spell
        if spell == "nhwc":
            self.norm = nn.LayerNorm(c, eps=1e-6)
            self.fc1, self.fc2 = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)
        else:
            self.norm = LayerNorm2d(c, eps=1e-6)
            self.fc1, self.fc2 = nn.Conv2d(c, 4 * c, 1), nn.Conv2d(4 * c, c, 1)
        if ls is not None:
            shape = (c, 1, 1) if ls_spell == "shaped" else (c,)
            self.gamma = nn.Parameter(torch.full(shape, ls))
        else:
            self.gamma = None

    def scale(self, y):          # y is NCHW
        g = self.gamma
        if g is None:
            return y
        if self.ls_spell == "shaped":
            return g * y
        if self.ls_spell == "view":
            return y * g.view(1, -1, 1, 1)
        if self.ls_spell == "mul_":
            return y.mul_(g.view(1, -1, 1, 1))
        if self.ls_spell == "diag":
            return torch.einsum("bchw,c->bchw", y, g)
        if self.ls_spell == "nhwc":
            return (y.permute(0, 2, 3, 1) * g).permute(0, 3, 1, 2)
        if self.ls_spell == "conv":     # 1x1 depthwise conv with weight gamma
            return F.conv2d(y, g.view(-1, 1, 1, 1), groups=g.numel())

    def forward(self, x):
        y = self.dw(x)
        if self.spell == "nhwc":
            y = y.permute(0, 2, 3, 1)
            y = self.fc2(F.gelu(self.fc1(self.norm(y))))
            y = y.permute(0, 3, 1, 2)
        else:
            y = self.fc2(F.gelu(self.fc1(self.norm(y))))
        return x + self.scale(y)


class ConvNeXt(nn.Module):
    def __init__(self, width, classes=3, patch=2, **kw):
        super().__init__()
        self.stem = nn.Conv2d(3, width, patch, stride=patch)
        self.stem_norm = LayerNorm2d(width, eps=1e-6)
        self.block = CNBlock(width, **kw)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.fc = nn.Linear(width, classes)

    def forward(self, x):
        x = self.block(self.stem_norm(self.stem(x)))
        return self.fc(self.norm(x.mean((-2, -1))))
