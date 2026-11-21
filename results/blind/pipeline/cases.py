"""Blind-differential cases (P157, waves 4+ in cases_prim.py / cases_w4.py): per case the repo's original builder (traced by the engine), the standalone
plain-torch model shown to the blind solvers, the trace setup and the optimizers. Import with PYTHONPATH at the fixed
base worktree (D:/wt/base-v41, master 9ca8e43e5)."""
from dataclasses import dataclass, field
import importlib
import importlib.util
from pathlib import Path
from typing import Callable

import torch

HERE = Path(__file__).parent
VOCAB, SEQ, SEQS = 50304, 32, 8          # the release Llama's vocabulary; the demos' trace shape (8 x 32 tokens)


def standalone(file):
    """The standalone model module ``models/<file>.py``."""
    spec = importlib.util.spec_from_file_location(f"standalone_{file}", HERE / "models" / f"{file}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Case:
    name: str
    file: str                       # models/<file>.py, the source the prompt shows
    original: Callable              # (**sizes) -> the repo's module, as the engine traces it
    copy: Callable                  # (module, **sizes) -> the standalone module at the same sizes
    example: Callable               # model -> example inputs
    layouts: dict
    axes: dict                      # the trace axes (base, high) per axis
    optimizers: tuple               # (label, optimizer name in tensor_engine, gauge) triples
    equiv_sizes: tuple              # small size dicts for the equivalence check
    trace_kwargs: dict = field(default_factory=dict)
    widths: tuple | None = None    # positional trace widths (then ``original(width)``), else ``axes``
    tensors: bool = False           # also print every op's forward / gradient / change exponents
    training: Callable | None = None  # derivation -> TrainingScale for batch / duration rules


def _tokens(vocab):
    return lambda model: (torch.randint(0, vocab, (SEQS, SEQ)),)


def _llama(mixers, depth=None):
    held = {} if depth is None else {"depth": depth}

    def original(**sizes):
        from experiments.models.llama import Llama
        vocab = sizes.pop("vocab", VOCAB)
        return Llama(**held, **sizes, vocab=vocab, seq=SEQ, head_dim=64, qk_norm=True, mixers=mixers)

    def copy(module, **sizes):
        vocab = sizes.pop("vocab", VOCAB)
        if mixers == ("attention",):
            return module.Llama(**held, **sizes, vocab=vocab)
        return module.Llama(**held, **sizes, vocab=vocab, mixers=mixers)
    return original, copy


HYBRID = 3
CASES = {}
for _name, _mixers, _file, _depth, _axes in (
        ("llama", ("attention",), "llama", None, {"width": (256, 512), "depth": (1, 2)}),
        ("gdn", ("gdn",) * HYBRID + ("attention",), "hybrid", 4, {"width": (256, 512)}),
        ("kda", ("kda",) * HYBRID + ("attention",), "hybrid", 4, {"width": (256, 512)})):
    _orig, _copy = _llama(_mixers, _depth)
    _small = ({"width": 64, "vocab": 97}, {"width": 128, "vocab": 61})
    if _depth is None:
        _small = tuple({**s, "depth": d} for s, d in zip(_small, (2, 1)))
    CASES[_name] = Case(_name, _file, _orig, _copy, _tokens(VOCAB), {"idx": "BT"}, _axes,
                        (("ADAMW", "ADAM", "mup"), ("MUON", "MOONLIGHT", "mup")), _small)

# wave 2: the dense Llama under more optimizers and geometries, two tables per prompt
for _name, _opts in (("llama-signsgd", (("LION", "LION", "mup"), ("SGD", "SGD", "mup"))),
                     ("llama-precond", (("SHAMPOO", "SHAMPOO", "mup"), ("ADAFACTOR", "ADAFACTOR", "mup"))),
                     ("llama-geometry", (("SPHERE", "NGPT", "mup"), ("UNIT", "ADAM", "unit")))):
    CASES[_name] = Case(_name, "llama", *_llama(("attention",)), _tokens(VOCAB), {"idx": "BT"},
                        {"width": (256, 512), "depth": (1, 2)}, _opts, CASES["llama"].equiv_sizes)

# wave 3: vision models under AdamW, traced as the repo's behaviour goldens trace them
_ADAMW = (("ADAMW", "ADAM", "mup"),)


def _vision(cls_path, cls_name, file, stacked):
    def original(width, **kw):
        import importlib
        cls = getattr(importlib.import_module(cls_path), cls_name)
        return cls(width, **({"n_layer": 1} if stacked else {}), **kw)

    def copy(module, width, **kw):
        return getattr(module, cls_name)(width, **({"n_layer": 1} if stacked else {}), **kw)
    return original, copy


for _name, _path, _cls, _file, _widths, _hw, _stacked in (
        ("vit", "experiments.models.vit", "ViT", "vit", (64, 128), 32, True),
        ("resnet", "experiments.models.resnet", "ResNet", "resnet", (16, 32), 32, True),
        ("cnn", "tensor_engine.model_zoo.torch_models", "CNN", "cnn", (32, 64), 8, False)):
    _o, _c = _vision(_path, _cls, _file, _stacked)
    CASES[_name] = Case(_name, _file, _o, _c, (lambda hw: lambda m: (torch.randn(2, 3, hw, hw),))(_hw),
                        {"x": "BCHW"}, None, _ADAMW, ({"width": _widths[0]}, {"width": _widths[1]}),
                        {"stacks": {"blocks": "depth"}} if _stacked else {}, _widths)


def _k3_original(**sizes):
    from experiments.models.frontier import REPLICAS
    return REPLICAS["kimi_k3"].build(**sizes)


def _k3_copy(module, width, depth, experts, granularity):
    return module.KimiK3(width, depth, experts, granularity=granularity)


CASES["kimi_k3"] = Case("kimi_k3", "kimi_k3", _k3_original, _k3_copy,
                        lambda m: (torch.randint(0, 256, (2, 64)),), {"idx": "BT"},
                        {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)},
                        (("MUON", "BLOCK_UNIT_RMS", "mup"),),
                        ({"width": 64, "depth": 1, "experts": 4, "granularity": 1},
                         {"width": 32, "depth": 2, "experts": 4, "granularity": 2}))


# waves 4+ (P170-P199) register their cases from their own modules
for _module in ("cases_prim", "cases_w4", "cases_w4b", "cases_w5", "cases_w6"):
    if (HERE / f"{_module}.py").exists():
        importlib.import_module(_module).register(CASES)
