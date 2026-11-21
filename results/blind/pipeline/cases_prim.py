"""Blind wave 4, task A (P170-P179): one minimal probe network per primitive (models/prim_<group>.py), each traced by
the engine as `prim_originals` builds it, under AdamW and SGD, with every op's tensor exponents."""
import torch

from cases import Case
from prim_originals import original

VOCAB, SEQS, SEQ = 256, 8, 16           # the probes' vocabulary and trace shape (8 x 16 tokens)
OPTIMIZERS = (("ADAMW", "ADAM", "mup"), ("SGD", "SGD", "mup"))
TOKENS = {"layouts": {"idx": "BT"}, "axes": {"width": (256, 512)},
          "example": lambda model: (torch.randint(0, VOCAB, (SEQS, SEQ)),),
          "equiv_sizes": ({"width": 64}, {"width": 128})}
DEPTH = {**TOKENS, "axes": {"width": (256, 512), "depth": (1, 2)},
         "equiv_sizes": ({"width": 64, "depth": 2}, {"width": 128, "depth": 1})}
IMAGES = {"layouts": {"x": "BCHW"}, "axes": {"width": (32, 64)},
          "example": lambda model: (torch.randn(2, 3, 8, 8),),
          "equiv_sizes": ({"width": 16}, {"width": 32})}

# group -> (setting, [(probe, class)]), in prompt order
PROBES = {
    "linear": (TOKENS, [("linear", "ProbeLinear"), ("grouped", "ProbeGrouped")]),
    "affine": (TOKENS, [("gain", "ProbeGain"), ("scale", "ProbeScale"), ("offset", "ProbeOffset")]),
    "norm": (TOKENS, [("rmsnorm", "ProbeRMSNorm"), ("layernorm", "ProbeLayerNorm"), ("headnorm", "ProbeHeadNorm"),
                      ("featuremean", "ProbeFeatureMean")]),
    "elementwise": (TOKENS, [("act", "ProbeAct"), ("mul", "ProbeMul"), ("add", "ProbeAdd"), ("lerp", "ProbeLerp")]),
    "combine": (TOKENS, [("concat", "ProbeConcat"), ("dropout", "ProbeDropout"), ("detach", "ProbeDetach"),
                         ("mix", "ProbeMix")]),
    "attention": (TOKENS, [("attention", "ProbeAttention"), ("causal", "ProbeCausal"), ("window", "ProbeWindow")]),
    "scores": (TOKENS, [("scorebias", "ProbeScoreBias"), ("sink", "ProbeSink"), ("rope", "ProbeRope")]),
    "sequence": (TOKENS, [("scan", "ProbeScan"), ("shortconv", "ProbeShortConv"), ("delta", "ProbeDelta")]),
    "pooling": (TOKENS, [("positionmean", "ProbePositionMean"), ("pool", "ProbePool")]),
    "routing": (TOKENS, [("moe", "ProbeMoE"), ("groupsoftmax", "ProbeGroupSoftmax")]),
    "streams": (DEPTH, [("residual", "ProbeResidual"), ("hyper", "ProbeHyper"), ("depthread", "ProbeDepthRead")]),
    "vision": (IMAGES, [("maxpool", "ProbeMaxPool"), ("upsample", "ProbeUpsample"), ("unfold", "ProbeUnfold")]),
}
GROUPS = {group: [f"prim-{group}-{probe}" for probe, _ in probes] for group, (_, probes) in PROBES.items()}
CLASSES = {f"prim-{group}-{probe}": cls for group, (_, probes) in PROBES.items() for probe, cls in probes}


def _copy(cls):
    return lambda module, **sizes: getattr(module, cls)(**sizes)


def register(cases):
    for group, (setting, probes) in PROBES.items():
        file = f"prim_{group}"
        for probe, cls in probes:
            name = f"prim-{group}-{probe}"
            cases[name] = Case(name, file, original(file, cls), _copy(cls), setting["example"], setting["layouts"],
                               setting["axes"], OPTIMIZERS, setting["equiv_sizes"], tensors=True)
