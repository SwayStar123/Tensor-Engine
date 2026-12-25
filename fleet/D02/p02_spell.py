"""Respelling comparisons. Usage: python p02_spell.py <group>"""
import sys
from harness import *
from models import *

G = sys.argv[1]
if G == "resnet":
    base = run(lambda w: ResNet(w), IMG(8))
    report("resnet basic BN train", base)
    for sp in ("flipped", "inplace", "torch_add", "stack_sum", "lerp", "sub_neg"):
        compare(f"residual {sp}", base, run(lambda w: ResNet(w, spell=sp), IMG(8)))
    for h in ("mean", "flatmean", "avgpool_k", "sumdiv"):
        compare(f"head {h}", base, run(lambda w: ResNet(w, head=h), IMG(8)))
    for n in (ManualBN, FuncBN):
        compare(f"norm {n.__name__}", base, run(lambda w: ResNet(w, norm=n), IMG(8)))
    ev = run(lambda w: ResNet(w).eval(), IMG(8))
    report("resnet basic BN eval", ev)
    compare("train vs eval (not equivalent; informational)", base, ev)
if G == "mb":
    base = run(lambda w: MobileNet(w), IMG(8))
    report("mobilenet dw", base)
    for dw in ("functional", "unfold", "batchfold"):
        compare(f"dw {dw}", base, run(lambda w: MobileNet(w, dw=dw), IMG(8)))
    se = run(lambda w: MobileNet(w, se="conv"), IMG(8))
    report("mobilenet dw+SE", se)
    for sp in ("linear", "conv_mean", "flipped"):
        compare(f"se {sp}", se, run(lambda w: MobileNet(w, se=sp), IMG(8)))
if G == "cnx":
    base = run(lambda w: ConvNeXt(w), IMG(8))
    report("convnext nhwc ls=1e-6", base)
    compare("convnext nchw", base, run(lambda w: ConvNeXt(w, spell="nchw"), IMG(8)))
    for ls in ("shaped", "mul_", "diag", "nhwc", "conv"):
        compare(f"layer scale {ls}", base, run(lambda w: ConvNeXt(w, ls_spell=ls), IMG(8)))
    nols = run(lambda w: ConvNeXt(w, ls=None), IMG(8))
    report("convnext no ls", nols)
    one = run(lambda w: ConvNeXt(w, ls=1.0), IMG(8))
    compare("ls=1e-6 vs ls=1.0 (init value only)", base, one)
