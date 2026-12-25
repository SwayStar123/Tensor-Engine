"""Real torchvision / timm modules at tiny config. Usage: python p03_real.py <name>"""
import sys
from harness import *
from torchvision.models import resnet, mobilenetv2, convnext, mobilenetv3, efficientnet
from torchvision.ops import SqueezeExcitation
from functools import partial
import timm
import torch.nn as nn

class Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return self.m(x)

def tv_bottle(w): return resnet.ResNet(resnet.Bottleneck, [1, 1, 1, 1], num_classes=3, width_per_group=w)
def tv_resnext(w): return resnet.ResNet(resnet.Bottleneck, [1, 1, 1, 1], num_classes=3, groups=2, width_per_group=w)
def tv_mbv2(w): return mobilenetv2.MobileNetV2(num_classes=3, width_mult=w / 32, inverted_residual_setting=[[2, 16, 1, 1], [2, 32, 1, 2]], dropout=0.0)
def tv_cnx(w): return convnext.ConvNeXt([convnext.CNBlockConfig(w, 2 * w, 1), convnext.CNBlockConfig(2 * w, None, 1)], num_classes=3)
def tv_mbv3(w):
    c = partial(mobilenetv3.InvertedResidualConfig, width_mult=1.0)
    return mobilenetv3.MobileNetV3([c(w, 3, 2 * w, w, True, "RE", 1, 1), c(w, 3, 2 * w, 2 * w, True, "HS", 2, 1)], last_channel=4 * w, num_classes=3, dropout=0.0)
def timm_resnet(w): return timm.models.resnet.ResNet(timm.models.resnet.BasicBlock, [1, 1, 1, 1], num_classes=3, channels=(w, 2 * w, 2 * w, 2 * w), stem_width=w)
def timm_seresnet(w): return timm.models.resnet.ResNet(timm.models.resnet.BasicBlock, [1, 1, 1, 1], num_classes=3, channels=(w, 2 * w, 2 * w, 2 * w), block_args=dict(attn_layer="se"))
def timm_cnx(w): return timm.models.convnext.ConvNeXt(num_classes=3, depths=(1, 1, 1, 1), dims=(w, w, 2 * w, 2 * w), ls_init_value=1e-6, patch_size=2)
def timm_cnx_conv(w): return timm.models.convnext.ConvNeXt(num_classes=3, depths=(1, 1, 1, 1), dims=(w, w, 2 * w, 2 * w), conv_mlp=True, patch_size=2)
def timm_cnx_grn(w): return timm.models.convnext.ConvNeXt(num_classes=3, depths=(1, 1, 1, 1), dims=(w, w, 2 * w, 2 * w), use_grn=True, ls_init_value=None, patch_size=2)
def timm_effnet(w):
    from timm.models._efficientnet_builder import decode_arch_def
    from timm.models.efficientnet import EfficientNet
    return EfficientNet(decode_arch_def([["ds_r1_k3_s1_e1_c%d_se0.25" % w], ["ir_r1_k3_s2_e2_c%d_se0.25" % (2 * w)]]), num_classes=3, stem_size=w, num_features=4 * w)

CASES = {k: v for k, v in globals().items() if k.startswith(("tv_", "timm_"))}
names = sys.argv[1:] or list(CASES)
for n in names:
    for mode in ("train", "eval"):
        b = CASES[n]
        build = (lambda w, b=b: b(w)) if mode == "train" else (lambda w, b=b: b(w).eval())
        r = run(build, IMG(32), widths=(8, 16))
        report(f"{n} [{mode}]", r)
