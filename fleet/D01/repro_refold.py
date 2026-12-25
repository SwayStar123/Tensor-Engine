"""Repro (root cause): the fold `Traced.check_forward` builds of the target owns no nn.ConvNd, so `_canonical(folded,
folded, ...)` cannot refold Dynamo's inlined conv2d into the module call the probe builds were refolded to."""
import warnings
import torch
import tensor_engine.frontend as F
from tensor_engine import trace
from fleet.D01.probe import BUILDS
warnings.simplefilter("ignore")
build, example, layouts, _ = BUILDS["vit"]
traced = trace(build, example, (8, 16), layouts)
original = F.Traced._check_folds


def spy(self, folds, inputs, scale):
    for label, folded in folds:
        convs = [path for path, module in folded.named_modules() if type(module) in F.CONVOLUTION_MODULES]
        calls = [str(node.target) for node in folded.graph.nodes if "conv" in str(node.target)]
        print(label, "| ConvNd submodules:", convs, "| conv nodes:", calls)
    return original(self, folds, inputs, scale)


F.Traced._check_folds = spy
try:
    traced.check_forward(build(8), {"width": 8})
except F.FrontendError as error:
    print("REFUSED:", str(error)[:160])
