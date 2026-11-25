"""The minimal modules `shrink` reduced the calibration run's confirmed buckets to (master 36fae2e, findings
2026-11-25), for the fix leads: each lands with its fix as a test that passes.

    python -m experiments.archfuzz.fixtures [NAME]      # each fixture's current outcomes

Not tests and not known misses: nothing here is asserted.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

from . import shrink, synth

DEPTH, STEP = "fix lead 64ef9156 (depth)", "fix lead 1976ea9b (attention, GLU, first step)"
DEEP = ("width", "depth")


@dataclass(frozen=True)
class Fixture:
    name: str
    owner: str | None       # None: no fix lead yet
    spec: str               # `synth.from_json`
    optimizer: str | None   # None: the failure is the trace's
    rewrite: str | None     # the rewrite class compared (`metamorphic`), None: the conformance referee
    signature: str          # what `shrink.outcomes` gave (a miss's size varies with the seeds)
    measured: str


def _piece(kind: str, **options) -> synth.Piece:
    """The plainest piece of its kind, but for ``options``."""
    plainest = synth.OPTIONS[kind][1]
    return synth.Piece(kind, tuple((key, options.get(key, values[0])) for key, values in plainest.items()))


def _norm(kind: str, affine: bool = False, groups: int = 1) -> synth.Piece:
    return synth.Piece("norm", (("kind", kind), ("affine", affine), ("groups", groups)))


def _layer(*pieces: synth.Piece, style: str = "res", norm=None) -> synth.Layer:
    return synth.Layer(style, norm, pieces)


def _module(stem: str, *block: synth.Layer, axes=("width",), width=8, mid=None, final_norm=None, pool=None,
            head_bias=False, **stem_options) -> str:
    """A spec's JSON: a stem, the block's layers and a readout, nothing else."""
    options = {"positions": False, "segments": False, "bias": False} | stem_options
    head = synth.Piece("head", (("pool", pool), ("bias", head_bias), ("tied", False)))
    return synth.to_json(synth.Spec(
        stem=synth.Piece("stem", (("kind", stem), *options.items())), pre=(), mid=mid, block=block, post=(),
        final_norm=final_norm, head=head, stacked="depth" in axes, axes=axes, width=width, head_mode="count",
        head_size=2, bias_init="zero"))


_CONV1D = "asymmetry:linear->conv1d:rewritten:refusal:trace:FrontendError:graph check "
FIXTURES = (
    Fixture("post-norm stack, update along depth", DEPTH,
            _module("series", _layer(_piece("linear"), style="post", norm=_norm("layer", True, 2)), axes=DEEP,
                    width=16),
            "muon", None, "miss:delta:stream:depth:+1.0",
            "depth 2..8 and 4..16: stream update +0.81 / +0.94 above its exponent, head +0.72 / +0.94"),
    Fixture("normalised-stream stack", DEPTH,
            _module("tokens", _layer(_piece("linear"), style="sphere"), axes=DEEP, width=16, pool="last",
                    head_bias=True, positions=True),
            "adam", None, "miss:forward:stream:depth:-0.5",
            "stream forward -0.44 / -0.39 along depth against 0; along width its gradients +0.55 / +0.50 above -1"),
    Fixture("attention scores, update along width", STEP, _module("tokens", _layer(_piece("attn"))),
            "sgd", None, "miss:delta:contract:width:-0.5",
            "one un-normed SDPA block: scores -0.86 / -0.67, probs -0.92 / -0.70 against 0"),
    Fixture("GLU at a fixed hidden width, update along width", STEP,
            _module("image", _layer(_piece("glu")), axes=("width", "hidden"), mid="pool", bias=True),
            "muon", None, "miss:delta:linear:width:-0.5",
            "gate and up -0.47 / -0.43, their product and down -1.0 / -0.82 against 0"),
    Fixture("conv before BatchNorm, zero first step", STEP, _module("image", final_norm=_norm("batch2d"), pool="gap"),
            "sgd", None, "zero_row:delta:linear:width:mean",
            "the conv output's first change is exactly zero at every size and seed; `validate` raises a ValueError"),
    Fixture("zero-init gate before BatchNorm, zero first step", STEP,
            _module("vector", _layer(_piece("gate", zero=True)), final_norm=_norm("batch1d", True)),
            "adafactor", None, "zero_row:delta:act:width:mean",
            "the gate's first change is exactly zero at every size and seed; raised as a ValueError"),
    Fixture("nn.MultiheadAttention in a stack", STEP,
            _module("image", _layer(_piece("attn", form="mha")), axes=DEEP, mid="tokens"),
            None, None, "crash:trace:KeyError:frontend.py:multihead_attention:<name>",
            "trace raises KeyError: 'blocks.stream'"),
    Fixture("nn.MultiheadAttention in_proj eps", STEP, _module("tokens", _layer(_piece("attn", form="mha"))),
            "adam", "attn:mha->handwritten", "mismatch:attn:mha->handwritten",
            "the same function and init: in_proj_weight eps n^-3/4, the hand-written fused qkv weight n^-5/4"),
    Fixture("fused qkv, output projection", STEP, _module("tokens", _layer(_piece("attn", fused=True))),
            "adam", "qkv:fused->separate", "mismatch:qkv:fused->separate",
            "the output projection's init n^-1/4 vs n^-1/2, lr n^-3/4 vs n^-1, eps n^-5/4 vs n^-1, decay n^3/4 vs n"),
    Fixture("ReLU MLP on an un-normed residual, forward along width", None,
            _module("series", _layer(_piece("mlp", bias=True)), axes=("width", "hidden")),
            "adam", None, "miss:forward:act:width:-0.5", "relu forward -0.54 / -0.47 against 0"),
    Fixture("normalised-stream layer before a residual MLP", None,
            _module("patches", _layer(_piece("linear"), style="sphere"), _layer(_piece("mlp", zero=True))),
            "adam", None, "miss:forward:add:width:-0.5",
            "the residual sum's forward -0.50 against 0; every gradient up to the layer -0.44 / -0.46 below"),
    Fixture("Linear as a kernel-1 Conv1d, graph check cannot run", None,
            _module("tokens", _layer(_piece("linear")), width=16),
            None, "linear->conv1d", _CONV1D + "could not run an engine op: Given groups=<n>, weight of size",
            "the Linear traces; the Conv1d over transposed tokens does not"),
    Fixture("Linear as a kernel-1 Conv1d, graph check output differs", None,
            _module("patches", _layer(_piece("linear")), width=16),
            None, "linear->conv1d", _CONV1D + "output differs",
            "after a patch stem the traced graph's output differs from the module's by O(1)"),
    Fixture("concat-then-linear as a sum, solver certificate", None,
            _module("patches", _layer(_piece("concat")), axes=DEEP, pool="mean", bias=True),
            "adam", "concat+linear->sum",
            "asymmetry:concat+linear->sum:rewritten:refusal:derive:CertificateValidationError:[depth] sampled rule mu",
            "the sum only: stem bias mu rendered 0, certified -1/2"),
)


if __name__ == "__main__":
    for fixture in FIXTURES:
        if sys.argv[1:] in ([], [fixture.name]):
            spec = synth.from_json(fixture.spec)
            print(f"## {fixture.name} ({fixture.owner or 'unowned'})\n{synth.describe(spec)}")
            print(json.dumps(shrink.outcomes(spec, fixture.optimizer, fixture.rewrite), indent=1))
