"""Every known conformance or first-step miss: an executed check beyond its calibrated band that the suite tolerates.

The one list (CLAUDE.md, "Experiment protocol"). A test reads its entries by group (`listed`) and fails on a miss not
listed there and on a listed miss that now passes (`slope_null.expected_miss`, a stale offset, a closed gap, an
improved pin), so the list only shrinks. An entry measured on a release model fails every coefficient of it
(`verification.failed`); the release check requires none (`release_blockers`).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from tests.slope_null import Mean

RELEASE_MODELS = ("llama dense", "llama gdn", "llama kda", "deepseek_v41")    # `experiments.release_models`


@dataclass(frozen=True)
class Miss:
    group: str              # what the consuming test reads (`listed`)
    key: object             # what misses, in that test's own terms
    measured: str           # the measured value against its band
    cause: str              # why, or "undiagnosed"
    todo: str               # the docs/todo.md item (or findings entry) that owns it
    value: object = None    # what the test pins of it (an offset `slope_null.Mean`, a ratio, a cap)
    model: str = ""         # the release model it is measured on (`RELEASE_MODELS`): it fails all its coefficients


SLOPES = "findings 2026-11-06 'Measured slopes sit off their exponents at small sizes beyond the seed-set band'"
SUBLEADING = "subleading terms at the sizes run (not derived)"
EDGE = "at the band's edge: held-out and gated seeds disagree on whether it is beyond the band"
HELD = "held-out: its 'precision offsets' entry; gated: not recorded"
_FRONTIER = "todo 'Frontier primitives' (MoE, mHC, delta rule, AttnRes open rules and conformance cases)"
_HEAD = ("the head's per-step change approaches its width-independent limit only from below at these small widths "
         "(as an MLP's readout does, flat by width ~1000)")
_HEAD_TODO = ("findings 2026-10-01 'Hardening: conformance tests, fixes they found, Lean proofs' (small-width approach "
              "of the head's change); no todo item")
_MEMBER = ("a hypothesis, not separated by a measurement: under a rank-reading step (`FLAT_SPECTRUM`) a member's "
           "gradient has rank at most B T k / N, falling with N below its fans, so its change at the positions not "
           "routed to it shrinks with the rank")
_ROUTER_RANK = ("the router's gradient rank (<= 32 positions per step = d_model) at the edge of the flat-spectrum "
                "assumption; `calculus.read_rank` reads r = N, the full fan-out: not derived")
_SELECTED = ("`SPREAD_MEMBERS`: the selected weights carry the order-statistic factor e^(sigma E max_N) of the "
             "Gaussian logit law, below any power of N: not derived")
_SELECTED_TODO = ("findings 2026-10-30 'A raw top-k of softmax router weights carries an order-statistic factor' "
                  "(open items: todo 'P0.10.3 Frontend reach')")
_TIED = ("findings 2026-11-06 'One-step changes along a sequence tied to width fall below the engine, even at fixed "
         "memory (open)'")
_TIED_CAUSE = ("undiagnosed: not Adam's eps, the CLT reading or the graph's positions; the input layers' miss tracks "
               "the fixed input dim, as if the sign-like step of a gradient summed over T ~ n positions aligned with "
               "each position's input like T^-1/2 down to an input-dim floor, a crossover the engine does not model")

_RELEASE_TODO = "todo R4 'Release readiness': diagnose the release models' misses (tests/test_release_checks.py)"
_SIGN_STEP = ("undiagnosed: every hidden matrix's first step moves its own output below the engine's Theta(1) "
              "(widths 32-512, 128 tokens), further at more tokens (-0.38 at 1024); as `_TIED_CAUSE`, a sign step's "
              "alignment c (n^-1/2 + d^-1/2) over n tokens and fan d crosses over at d ~ n, unplaced by the derivation")
_KDA_GATE = ("undiagnosed: KDA's low-rank decay gate (f_down to a fixed rank, f_up back): f_down's gradient and value "
             "fall like width^-1/2 below the engine, f_up's value 1/2 below it, the gate's changes -0.3 to -0.5")
_V41_OFFSETS = ("undiagnosed: width and depth offsets of DeepSeek-V4.1's rows, most half-integer, through its mHC "
                "gates and compressed attention")
_UNDERPOWERED = "unresolved: underpowered at 48 seeds (the needed count in its measured line), so not shown to pass"
_FROZEN_ZERO = ("the derivation cannot evaluate a group's step alone: the other mHC bias parameters stay exactly "
                "zero, which the bias rule's scale cannot express (`Need(grown)`)")
# The release models' misses (tests/test_release_checks.py at its CPU sizes): (model, group, cause, todo, {check key:
# measured}); each fails every coefficient of its model (`verification.failed`) and blocks the release.
_RELEASE = (
    ("llama dense", "release conformance", _HEAD, _HEAD_TODO, {
        ("width", "delta", "out.weight"): "slope -0.35 se 0.006 against +0.00",
    }),
    ("llama dense", "release first step", _SIGN_STEP, _RELEASE_TODO, {
        ("width", "delta", "blocks.0.mlp.w3.weight -> blocks.0.mlp.w3.weight"): "slope -0.26 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wq.weight -> blocks.1.mixer.wq.weight"):
            "slope -0.27 se 0.003 against +0.00",
        ("width", "delta", "blocks.1.mixer.wk.weight -> blocks.1.mixer.wk.weight"):
            "slope -0.27 se 0.004 against +0.00",
        ("width", "delta", "blocks.2.mixer.wk.weight -> blocks.2.mixer.wk.weight"):
            "slope -0.28 se 0.005 against +0.00",
    }),
    ("llama gdn", "release conformance", _HEAD, _HEAD_TODO, {
        ("width", "delta", "out.weight"): "slope -0.45 se 0.007 against +0.00",
    }),
    ("llama gdn", "release first step", _SIGN_STEP, _RELEASE_TODO, {
        ("width", "delta", "blocks.0.mixer.wo.weight -> blocks.0.mixer.wo.weight"):
            "slope -0.30 se 0.003 against +0.00",
        ("width", "delta", "blocks.0.mlp.w1.weight -> blocks.0.mlp.w1.weight"): "slope -0.27 se 0.002 against +0.00",
        ("width", "delta", "blocks.0.mlp.w3.weight -> blocks.0.mlp.w3.weight"): "slope -0.27 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wq.weight -> blocks.1.mixer.wq.weight"):
            "slope -0.28 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wk.weight -> blocks.1.mixer.wk.weight"):
            "slope -0.28 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wv.weight -> blocks.1.mixer.wv.weight"):
            "slope -0.28 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.g_proj.weight -> blocks.1.mixer.g_proj.weight"):
            "slope -0.27 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wo.weight -> blocks.1.mixer.wo.weight"):
            "slope -0.31 se 0.001 against +0.00",
        ("width", "delta", "blocks.1.mlp.w1.weight -> blocks.1.mlp.w1.weight"): "slope -0.28 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mlp.w3.weight -> blocks.1.mlp.w3.weight"): "slope -0.28 se 0.001 against +0.00",
        ("width", "delta", "blocks.2.mixer.wq.weight -> blocks.2.mixer.wq.weight"):
            "slope -0.29 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mixer.wk.weight -> blocks.2.mixer.wk.weight"):
            "slope -0.29 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mixer.wv.weight -> blocks.2.mixer.wv.weight"):
            "slope -0.29 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mixer.b_proj.weight -> blocks.2.mixer.b_proj.weight"):
            "slope -0.29 se 0.005 against +0.00",
        ("width", "delta", "blocks.2.mixer.g_proj.weight -> blocks.2.mixer.g_proj.weight"):
            "slope -0.29 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mixer.wo.weight -> blocks.2.mixer.wo.weight"):
            "slope -0.30 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mlp.w1.weight -> blocks.2.mlp.w1.weight"): "slope -0.29 se 0.001 against +0.00",
        ("width", "delta", "blocks.2.mlp.w3.weight -> blocks.2.mlp.w3.weight"): "slope -0.29 se 0.001 against +0.00",
        ("width", "delta", "blocks.3.mixer.wq.weight -> blocks.3.mixer.wq.weight"):
            "slope -0.29 se 0.000 against +0.00",
        ("width", "delta", "blocks.3.mixer.wk.weight -> blocks.3.mixer.wk.weight"):
            "slope -0.30 se 0.002 against +0.00",
        ("width", "delta", "blocks.3.mixer.wv.weight -> blocks.3.mixer.wv.weight"):
            "slope -0.30 se 0.003 against +0.00",
        ("width", "delta", "blocks.3.mlp.w1.weight -> blocks.3.mlp.w1.weight"): "slope -0.29 se 0.001 against +0.00",
        ("width", "delta", "blocks.3.mlp.w3.weight -> blocks.3.mlp.w3.weight"): "slope -0.29 se 0.001 against +0.00",
    }),
    ("llama kda", "release conformance", _KDA_GATE, _RELEASE_TODO, {
        ("width", "grad", "blocks.0.mixer.f_down.weight"): "slope -0.54 se 0.012 against +0.00",
        ("width", "grad", "blocks.1.mixer.f_down.weight"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "blocks.2.mixer.f_down.weight"): "slope -0.52 se 0.012 against +0.00",
        ("width", "param", "blocks.0.mixer.f_down.weight"): "slope -0.54 se 0.012 against +0.00",
        ("width", "param", "blocks.0.mixer.f_up.weight"): "slope -1.55 se 0.013 against -1.00",
        ("width", "param", "blocks.1.mixer.f_down.weight"): "slope -0.52 se 0.010 against +0.00",
        ("width", "param", "blocks.1.mixer.f_up.weight"): "slope -1.52 se 0.010 against -1.00",
        ("width", "param", "blocks.2.mixer.f_down.weight"): "slope -0.52 se 0.012 against +0.00",
        ("width", "param", "blocks.2.mixer.f_up.weight"): "slope -1.52 se 0.012 against -1.00",
        ("width", "delta", "blocks.0.mixer.f_up.weight"): "slope -0.32 se 0.003 against +0.00",
        ("width", "delta", "blocks.0.mixer.decay_bias"): "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "bounded_decay"): "slope -0.34 se 0.004 against +0.00",
        ("width", "delta", "view_3"): "slope -0.34 se 0.004 against +0.00",
        ("width", "delta", "blocks.1.mixer.f_down.weight"): "slope -0.44 se 0.010 against +0.00",
        ("width", "delta", "blocks.1.mixer.f_up.weight"): "slope -0.44 se 0.009 against +0.00",
        ("width", "delta", "blocks.1.mixer.decay_bias"): "slope -0.42 se 0.009 against +0.00",
        ("width", "delta", "bounded_decay_1"): "slope -0.45 se 0.009 against +0.00",
        ("width", "delta", "view_8"): "slope -0.45 se 0.009 against +0.00",
        ("width", "delta", "blocks.2.mixer.f_down.weight"): "slope -0.48 se 0.009 against +0.00",
        ("width", "delta", "blocks.2.mixer.f_up.weight"): "slope -0.48 se 0.010 against +0.00",
        ("width", "delta", "blocks.2.mixer.decay_bias"): "slope -0.47 se 0.010 against +0.00",
        ("width", "delta", "bounded_decay_2"): "slope -0.50 se 0.011 against +0.00",
        ("width", "delta", "view_13"): "slope -0.50 se 0.011 against +0.00",
    }),
    ("llama kda", "release conformance", _HEAD, _HEAD_TODO, {
        ("width", "delta", "out.weight"): "slope -0.43 se 0.006 against +0.00",
    }),
    ("llama kda", "release first step", _SIGN_STEP, _RELEASE_TODO, {
        ("width", "delta", "blocks.0.mixer.wo.weight -> blocks.0.mixer.wo.weight"):
            "slope -0.31 se 0.002 against +0.00",
        ("width", "delta", "blocks.0.mlp.w1.weight -> blocks.0.mlp.w1.weight"): "slope -0.27 se 0.003 against +0.00",
        ("width", "delta", "blocks.0.mlp.w3.weight -> blocks.0.mlp.w3.weight"): "slope -0.27 se 0.003 against +0.00",
        ("width", "delta", "blocks.1.mixer.wq.weight -> blocks.1.mixer.wq.weight"):
            "slope -0.28 se 0.002 against +0.00",
        ("width", "delta", "blocks.1.mixer.wk.weight -> blocks.1.mixer.wk.weight"):
            "slope -0.28 se 0.003 against +0.00",
        ("width", "delta", "blocks.1.mixer.wv.weight -> blocks.1.mixer.wv.weight"):
            "slope -0.28 se 0.004 against +0.00",
        ("width", "delta", "blocks.1.mixer.f_down.weight -> blocks.1.mixer.f_down.weight"):
            "slope -0.28 se 0.004 against +0.00",
        ("width", "delta", "blocks.1.mixer.g_proj.weight -> blocks.1.mixer.g_proj.weight"):
            "slope -0.27 se 0.004 against +0.00",
        ("width", "delta", "blocks.1.mixer.wo.weight -> blocks.1.mixer.wo.weight"):
            "slope -0.31 se 0.003 against +0.00",
        ("width", "delta", "blocks.1.mlp.w1.weight -> blocks.1.mlp.w1.weight"): "slope -0.28 se 0.003 against +0.00",
        ("width", "delta", "blocks.1.mlp.w3.weight -> blocks.1.mlp.w3.weight"): "slope -0.28 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mixer.wq.weight -> blocks.2.mixer.wq.weight"):
            "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mixer.wk.weight -> blocks.2.mixer.wk.weight"):
            "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mixer.wv.weight -> blocks.2.mixer.wv.weight"):
            "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mixer.b_proj.weight -> blocks.2.mixer.b_proj.weight"):
            "slope -0.28 se 0.004 against +0.00",
        ("width", "delta", "blocks.2.mixer.f_down.weight -> blocks.2.mixer.f_down.weight"):
            "slope -0.29 se 0.006 against +0.00",
        ("width", "delta", "blocks.2.mixer.g_proj.weight -> blocks.2.mixer.g_proj.weight"):
            "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mixer.wo.weight -> blocks.2.mixer.wo.weight"):
            "slope -0.31 se 0.002 against +0.00",
        ("width", "delta", "blocks.2.mlp.w1.weight -> blocks.2.mlp.w1.weight"): "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.2.mlp.w3.weight -> blocks.2.mlp.w3.weight"): "slope -0.29 se 0.003 against +0.00",
        ("width", "delta", "blocks.3.mixer.wq.weight -> blocks.3.mixer.wq.weight"):
            "slope -0.29 se 0.002 against +0.00",
        ("width", "delta", "blocks.3.mixer.wk.weight -> blocks.3.mixer.wk.weight"):
            "slope -0.30 se 0.004 against +0.00",
        ("width", "delta", "blocks.3.mixer.wv.weight -> blocks.3.mixer.wv.weight"):
            "slope -0.29 se 0.005 against +0.00",
        ("width", "delta", "blocks.3.mlp.w1.weight -> blocks.3.mlp.w1.weight"): "slope -0.30 se 0.002 against +0.00",
        ("width", "delta", "blocks.3.mlp.w3.weight -> blocks.3.mlp.w3.weight"): "slope -0.29 se 0.002 against +0.00",
    }),
    ("deepseek_v41", "release conformance", _V41_OFFSETS, _RELEASE_TODO, {
        ("depth", "grad", "getitem_31"): "slope -0.46 se 0.027 against +0.00",
        ("depth", "grad", "rotary_4"): "slope -0.46 se 0.027 against +0.00",
        ("depth", "grad", "sinkhorn_2"): "slope -0.45 se 0.023 against +0.00",
        ("depth", "grad", "sinkhorn_3"): "slope -0.43 se 0.023 against +0.00",
        ("depth", "param", "enc.0.attn.hc.alpha_pre"): "slope -1.05 se 0.109 against -2.00",
        ("width", "grad", "matmul_key_singletons"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "matmul_key_canonical"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "matmul_1_key_singletons"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "matmul_1_key_canonical"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "matmul_3_value_singletons"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "matmul_3_value_canonical"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "matmul_4_key_singletons"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "matmul_4_key_canonical"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "matmul_5_key_singletons"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "matmul_5_key_canonical"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "matmul_7_value_singletons"): "slope -0.49 se 0.015 against +0.00",
        ("width", "grad", "matmul_7_value_canonical"): "slope -0.49 se 0.015 against +0.00",
        ("width", "grad", "flatten"): "slope -1.53 se 0.011 against -1.00",
        ("width", "grad", "rms_norm"): "slope -1.51 se 0.011 against -1.00",
        ("width", "grad", "enc.0.attn.hc.fn.weight"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "getitem_2"): "slope -1.00 se 0.017 against +0.00",
        ("width", "grad", "mul"): "slope -1.00 se 0.017 against +0.00",
        ("width", "grad", "enc.0.attn.hc.base_pre"): "slope -1.00 se 0.017 against +0.00",
        ("width", "grad", "sigmoid"): "slope -1.00 se 0.017 against +0.00",
        ("width", "grad", "add_1"): "slope -1.00 se 0.017 against +0.00",
        ("width", "grad", "getitem_3"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "mul_1"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "enc.0.attn.hc.base_post"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "sigmoid_1"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "mul_2"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "enc.0.attn.body.kv_norm.weight"): "slope -0.50 se 0.013 against +0.00",
        ("width", "grad", "getitem_10"): "slope -0.50 se 0.014 against +0.00",
        ("width", "grad", "getitem_11"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "rotary_1"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "cat_1"): "slope -0.50 se 0.013 against +0.00",
        ("width", "grad", "enc.0.attn.body.wgate_c.weight"): "slope -0.44 se 0.015 against +0.00",
        ("width", "grad", "enc.0.attn.body.c_norm.weight"): "slope -0.50 se 0.015 against +0.00",
        ("width", "grad", "getitem_12"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "getitem_13"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "rotary_2"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "cat_2"): "slope -0.50 se 0.015 against +0.00",
        ("width", "grad", "getitem_14"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "transpose_1"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "getitem_15"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "transpose_2"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "cat_4"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "getitem_20"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "flatten_1"): "slope -1.52 se 0.009 against -1.00",
        ("width", "grad", "rms_norm_4"): "slope -1.49 se 0.009 against -1.00",
        ("width", "grad", "enc.0.moe.hc.fn.weight"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "getitem_27"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "mul_7"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "enc.0.moe.hc.base_pre"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "sigmoid_2"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "add_5"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "getitem_28"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "mul_8"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "enc.0.moe.hc.base_post"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "sigmoid_3"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "mul_9"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "enc.0.moe.body.router.weight"): "slope -0.47 se 0.008 against +0.00",
        ("width", "grad", "sqrt_softplus"): "slope -0.46 se 0.008 against +0.00",
        ("width", "grad", "flatten_2"): "slope -2.02 se 0.018 against -1.00",
        ("width", "grad", "rms_norm_5"): "slope -2.00 se 0.018 against -1.00",
        ("width", "grad", "enc_collapse.fn.weight"): "slope -1.01 se 0.018 against +0.00",
        ("width", "grad", "mul_13"): "slope -1.01 se 0.018 against +0.00",
        ("width", "grad", "enc_collapse.base"): "slope -1.01 se 0.018 against +0.00",
        ("width", "grad", "sigmoid_4"): "slope -1.01 se 0.018 against +0.00",
        ("width", "grad", "add_10"): "slope -1.01 se 0.018 against +0.00",
        ("width", "grad", "kv_global_norm.weight"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "getitem_30"): "slope -0.50 se 0.017 against +0.00",
        ("width", "grad", "getitem_31"): "slope -0.52 se 0.011 against +0.00",
        ("width", "grad", "rotary_4"): "slope -0.52 se 0.011 against +0.00",
        ("width", "grad", "cat_6"): "slope -0.50 se 0.016 against +0.00",
        ("width", "grad", "flatten_3"): "slope -1.53 se 0.012 against -1.00",
        ("width", "grad", "rms_norm_6"): "slope -1.51 se 0.012 against -1.00",
        ("width", "grad", "dec.0.attn.hc.fn.weight"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "getitem_34"): "slope -1.01 se 0.013 against +0.00",
        ("width", "grad", "mul_14"): "slope -1.01 se 0.013 against +0.00",
        ("width", "grad", "dec.0.attn.hc.base_pre"): "slope -1.01 se 0.013 against +0.00",
        ("width", "grad", "sigmoid_5"): "slope -1.01 se 0.013 against +0.00",
        ("width", "grad", "add_12"): "slope -1.01 se 0.013 against +0.00",
        ("width", "grad", "getitem_35"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "mul_15"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "dec.0.attn.hc.base_post"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "sigmoid_6"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "mul_16"): "slope -0.51 se 0.012 against +0.00",
        ("width", "grad", "sinkhorn_2"): "slope -0.49 se 0.010 against +0.00",
        ("width", "grad", "dec.0.attn.body.kv_norm.weight"): "slope -0.49 se 0.014 against +0.00",
        ("width", "grad", "getitem_42"): "slope -0.49 se 0.014 against +0.00",
        ("width", "grad", "getitem_43"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "rotary_6"): "slope -0.51 se 0.010 against +0.00",
        ("width", "grad", "cat_8"): "slope -0.49 se 0.014 against +0.00",
        ("width", "grad", "getitem_44"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "transpose_7"): "slope -0.50 se 0.011 against +0.00",
        ("width", "grad", "getitem_45"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "transpose_8"): "slope -0.51 se 0.011 against +0.00",
        ("width", "grad", "cat_10"): "slope -0.49 se 0.015 against +0.00",
        ("width", "grad", "getitem_50"): "slope -0.49 se 0.015 against +0.00",
        ("width", "grad", "flatten_4"): "slope -1.51 se 0.009 against -1.00",
        ("width", "grad", "rms_norm_10"): "slope -1.49 se 0.009 against -1.00",
        ("width", "grad", "dec.0.moe.hc.fn.weight"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "getitem_57"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "mul_21"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "dec.0.moe.hc.base_pre"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "sigmoid_7"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "add_16"): "slope -1.02 se 0.011 against +0.00",
        ("width", "grad", "getitem_58"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "mul_22"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "dec.0.moe.hc.base_post"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "sigmoid_8"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "mul_23"): "slope -0.49 se 0.009 against +0.00",
        ("width", "grad", "sinkhorn_3"): "slope -0.49 se 0.010 against +0.00",
        ("width", "grad", "dec.0.moe.body.router.weight"): "slope -0.46 se 0.010 against +0.00",
        ("width", "grad", "sqrt_softplus_1"): "slope -0.46 se 0.010 against +0.00",
        ("width", "grad", "flatten_5"): "slope -1.99 se 0.013 against -1.00",
        ("width", "grad", "rms_norm_11"): "slope -1.97 se 0.012 against -1.00",
        ("width", "grad", "collapse.fn.weight"): "slope -0.97 se 0.013 against +0.00",
        ("width", "grad", "mul_27"): "slope -0.97 se 0.013 against +0.00",
        ("width", "grad", "collapse.base"): "slope -0.97 se 0.013 against +0.00",
        ("width", "grad", "sigmoid_9"): "slope -0.97 se 0.013 against +0.00",
        ("width", "grad", "add_21"): "slope -0.97 se 0.013 against +0.00",
        ("width", "param", "enc.0.attn.hc.alpha_pre"): "slope -1.51 se 0.089 against +0.00",
        ("width", "param", "enc.0.attn.hc.alpha_post"): "slope -1.11 se 0.048 against +0.00",
        ("width", "param", "enc.0.attn.hc.base_pre"): "slope -1.10 se 0.038 against +0.00",
        ("width", "param", "enc.0.attn.hc.base_post"): "slope -0.52 se 0.045 against +0.00",
        ("width", "param", "enc.0.attn.hc.fn.weight"): "slope -0.64 se 0.013 against +0.00",
        ("width", "param", "enc.0.attn.body.kv_norm.weight"): "slope -0.56 se 0.023 against +0.00",
        ("width", "param", "enc.0.attn.body.wgate_c.weight"): "slope -0.57 se 0.018 against +0.00",
        ("width", "param", "enc.0.attn.body.c_norm.weight"): "slope -0.51 se 0.023 against +0.00",
        ("width", "param", "enc.0.moe.hc.alpha_pre"): "slope -1.50 se 0.056 against +0.00",
        ("width", "param", "enc.0.moe.hc.alpha_post"): "slope -0.95 se 0.045 against +0.00",
        ("width", "param", "enc.0.moe.hc.base_pre"): "slope -1.01 se 0.024 against +0.00",
        ("width", "param", "enc.0.moe.hc.base_post"): "slope -0.65 se 0.044 against +0.00",
        ("width", "param", "enc.0.moe.hc.fn.weight"): "slope -0.56 se 0.010 against +0.00",
        ("width", "param", "enc.0.moe.body.router.weight"): "slope -0.50 se 0.009 against +0.00",
        ("width", "param", "enc_collapse.alpha"): "slope -1.39 se 0.091 against +0.00",
        ("width", "param", "enc_collapse.base"): "slope -1.03 se 0.045 against +0.00",
        ("width", "param", "enc_collapse.fn.weight"): "slope -1.01 se 0.021 against +0.00",
        ("width", "param", "kv_global_norm.weight"): "slope -0.56 se 0.026 against +0.00",
        ("width", "param", "dec.0.attn.hc.alpha_pre"): "slope -1.50 se 0.050 against +0.00",
        ("width", "param", "dec.0.attn.hc.alpha_post"): "slope -1.23 se 0.062 against +0.00",
        ("width", "param", "dec.0.attn.hc.base_pre"): "slope -1.05 se 0.028 against +0.00",
        ("width", "param", "dec.0.attn.hc.base_post"): "slope -0.55 se 0.056 against +0.00",
        ("width", "param", "dec.0.attn.hc.fn.weight"): "slope -0.69 se 0.015 against +0.00",
        ("width", "param", "dec.0.attn.body.kv_norm.weight"): "slope -0.55 se 0.025 against +0.00",
        ("width", "param", "dec.0.moe.hc.alpha_pre"): "slope -1.56 se 0.051 against +0.00",
        ("width", "param", "dec.0.moe.hc.alpha_post"): "slope -1.11 se 0.045 against +0.00",
        ("width", "param", "dec.0.moe.hc.base_pre"): "slope -1.08 se 0.024 against +0.00",
        ("width", "param", "dec.0.moe.hc.base_post"): "slope -0.63 se 0.061 against +0.00",
        ("width", "param", "dec.0.moe.hc.fn.weight"): "slope -0.59 se 0.012 against +0.00",
        ("width", "param", "dec.0.moe.body.router.weight"): "slope -0.51 se 0.011 against +0.00",
        ("width", "param", "collapse.alpha"): "slope -1.48 se 0.078 against +0.00",
        ("width", "param", "collapse.base"): "slope -1.06 se 0.035 against +0.00",
        ("width", "param", "collapse.fn.weight"): "slope -1.02 se 0.015 against +0.00",
        ("width", "delta", "enc.0.attn.hc.fn.weight"): "slope -0.33 se 0.003 against +0.00",
        ("width", "delta", "getitem_2"): "slope -0.37 se 0.010 against +0.00",
        ("width", "delta", "mul"): "slope -0.50 se 0.018 against +0.00",
        ("width", "delta", "getitem_3"): "slope -0.31 se 0.003 against +0.00",
        ("width", "delta", "mul_1"): "slope -0.46 se 0.003 against +0.00",
        ("width", "delta", "enc.0.attn.body.wkv.weight"): "slope -0.33 se 0.004 against +0.00",
        ("width", "delta", "enc.0.attn.body.wkv_c.weight"): "slope -0.35 se 0.003 against +0.00",
        ("width", "delta", "enc.0.attn.body.wgate_c.weight"): "slope -0.37 se 0.002 against +0.00",
        ("width", "delta", "pool"): "slope -0.35 se 0.004 against +0.00",
        ("width", "delta", "enc.0.moe.hc.fn.weight"): "slope -0.34 se 0.003 against +0.00",
        ("width", "delta", "getitem_27"): "slope -0.37 se 0.006 against +0.00",
        ("width", "delta", "mul_7"): "slope -0.51 se 0.008 against +0.00",
        ("width", "delta", "getitem_28"): "slope -0.32 se 0.003 against +0.00",
        ("width", "delta", "mul_8"): "slope -0.45 se 0.003 against +0.00",
        ("width", "delta", "enc.0.moe.body.router.weight"): "slope -0.37 se 0.004 against +0.00",
        ("width", "delta", "sqrt_softplus"): "slope -0.36 se 0.004 against +0.00",
        ("width", "delta", "enc_collapse.fn.weight"): "slope -0.50 se 0.010 against +0.00",
        ("width", "delta", "mul_13"): "slope -0.47 se 0.025 against +0.00",
        ("width", "delta", "wkv_global.weight"): "slope -0.39 se 0.005 against +0.00",
        ("width", "delta", "dec.0.attn.hc.fn.weight"): "slope -0.42 se 0.003 against +0.00",
        ("width", "delta", "getitem_34"): "slope -0.53 se 0.008 against +0.00",
        ("width", "delta", "mul_14"): "slope -0.50 se 0.008 against +0.00",
        ("width", "delta", "getitem_35"): "slope -0.34 se 0.002 against +0.00",
        ("width", "delta", "mul_15"): "slope -0.46 se 0.003 against +0.00",
        ("width", "delta", "dec.0.attn.body.wkv.weight"): "slope -0.41 se 0.006 against +0.00",
        ("width", "delta", "dec.0.moe.hc.fn.weight"): "slope -0.43 se 0.003 against +0.00",
        ("width", "delta", "getitem_57"): "slope -0.52 se 0.007 against +0.00",
        ("width", "delta", "mul_21"): "slope -0.50 se 0.007 against +0.00",
        ("width", "delta", "getitem_58"): "slope -0.35 se 0.003 against +0.00",
        ("width", "delta", "mul_22"): "slope -0.46 se 0.003 against +0.00",
        ("width", "delta", "dec.0.moe.body.router.weight"): "slope -0.49 se 0.007 against +0.00",
        ("width", "delta", "sqrt_softplus_1"): "slope -0.48 se 0.007 against +0.00",
        ("width", "delta", "collapse.fn.weight"): "slope -0.47 se 0.009 against +0.00",
        ("width", "delta", "mul_27"): "slope -0.49 se 0.009 against +0.00",
        ("width", "delta", "head.weight"): "slope -0.41 se 0.003 against +0.00",
    }),
    ("deepseek_v41", "release conformance", _UNDERPOWERED, _RELEASE_TODO, {
        ("depth", "param", "enc.0.attn.hc.alpha_post"):
            "slope -0.75 se 0.083: against -1.00 underpowered, needs ~108 seeds",
        ("depth", "param", "enc.0.attn.hc.alpha_res"):
            "slope -1.16 se 0.113 against -1.00 (upper bound): underpowered, needs ~175 seeds",
        ("depth", "param", "enc.0.attn.hc.base_pre"):
            "slope -1.56 se 0.074: against -2.00 underpowered, needs ~88 seeds",
        ("depth", "param", "enc.0.attn.hc.base_post"):
            "slope -0.80 se 0.077: against -1.00 underpowered, needs ~94 seeds",
        ("depth", "param", "enc.0.moe.hc.alpha_pre"):
            "slope -1.73 se 0.076: against -2.00 underpowered, needs ~92 seeds",
        ("depth", "param", "enc.0.moe.hc.alpha_post"):
            "slope -0.62 se 0.073: against -1.00 underpowered, needs ~86 seeds",
        ("depth", "param", "enc.0.moe.hc.alpha_res"):
            "slope -1.21 se 0.067 against -1.00 (upper bound): underpowered, needs ~67 seeds",
        ("depth", "param", "enc.0.moe.hc.base_post"):
            "slope -0.73 se 0.072: against -1.00 underpowered, needs ~84 seeds",
        ("depth", "param", "enc_collapse.alpha"): "slope -1.35 se 0.232: against -1.00 underpowered, needs ~766 seeds",
        ("depth", "param", "enc_collapse.base"): "slope -1.36 se 0.093: against -1.00 underpowered, needs ~133 seeds",
        ("depth", "param", "enc_collapse.fn.weight"):
            "slope -1.28 se 0.055: against -1.00 underpowered, needs ~52 seeds",
        ("depth", "param", "kv_global_norm.weight"):
            "slope -0.50 se 0.065: against +0.00 underpowered, needs ~70 seeds",
        ("depth", "param", "dec.0.attn.hc.alpha_pre"):
            "slope -1.58 se 0.082: against -2.00 underpowered, needs ~106 seeds",
        ("depth", "param", "dec.0.attn.hc.alpha_post"):
            "slope -0.77 se 0.090: against -1.00 underpowered, needs ~123 seeds",
        ("depth", "param", "dec.0.attn.hc.alpha_res"):
            "slope -1.52 se 0.082 against -1.00 (upper bound): underpowered, needs ~98 seeds",
        ("depth", "param", "dec.0.attn.hc.base_post"):
            "slope -0.91 se 0.094: against -1.00 underpowered, needs ~135 seeds",
        ("depth", "param", "dec.0.attn.body.kv_norm.weight"):
            "slope -0.94 se 0.053: against -1.00 underpowered, needs ~49 seeds",
        ("depth", "param", "dec.0.moe.hc.alpha_pre"):
            "slope -1.62 se 0.086: against -2.00 underpowered, needs ~115 seeds",
        ("depth", "param", "dec.0.moe.hc.alpha_post"):
            "slope -0.65 se 0.085: against -1.00 underpowered, needs ~113 seeds",
        ("depth", "param", "dec.0.moe.hc.alpha_res"):
            "slope -1.32 se 0.110 against -1.00 (upper bound): underpowered, needs ~168 seeds",
        ("depth", "param", "dec.0.moe.hc.base_post"):
            "slope -0.65 se 0.100: against -1.00 underpowered, needs ~150 seeds",
        ("depth", "param", "collapse.alpha"): "slope -0.84 se 0.201: against -1.00 underpowered, needs ~577 seeds",
        ("depth", "param", "collapse.base"): "slope -0.85 se 0.081: against -1.00 underpowered, needs ~103 seeds",
        ("depth", "delta", "mul_13"): "slope +0.01 se 0.060: against +0.00 underpowered, needs ~60 seeds",
        ("experts", "param", "enc.0.attn.hc.alpha_pre"):
            "slope +0.10 se 0.132: against +0.00 underpowered, needs ~256 seeds",
        ("experts", "param", "enc.0.attn.hc.alpha_post"):
            "slope -0.03 se 0.093: against +0.00 underpowered, needs ~132 seeds",
        ("experts", "param", "enc.0.attn.hc.alpha_res"):
            "slope -0.16 se 0.152 against +0.00 (upper bound): underpowered, needs ~310 seeds",
        ("experts", "param", "enc.0.attn.hc.base_pre"):
            "slope -0.05 se 0.097: against +0.00 underpowered, needs ~144 seeds",
        ("experts", "param", "enc.0.attn.hc.base_post"):
            "slope -0.08 se 0.089: against +0.00 underpowered, needs ~122 seeds",
        ("experts", "param", "enc.0.moe.hc.alpha_pre"):
            "slope -0.05 se 0.100: against +0.00 underpowered, needs ~152 seeds",
        ("experts", "param", "enc.0.moe.hc.alpha_post"):
            "slope +0.06 se 0.102: against +0.00 underpowered, needs ~157 seeds",
        ("experts", "param", "enc.0.moe.hc.alpha_res"):
            "slope +0.03 se 0.085 against +0.00 (upper bound): underpowered, needs ~104 seeds",
        ("experts", "param", "enc.0.moe.hc.base_pre"):
            "slope -0.03 se 0.056: against +0.00 underpowered, needs ~55 seeds",
        ("experts", "param", "enc.0.moe.hc.base_post"):
            "slope -0.37 se 0.107: against +0.00 underpowered, needs ~173 seeds",
        ("experts", "param", "enc_collapse.alpha"):
            "slope +0.13 se 0.208: against +0.00 underpowered, needs ~621 seeds",
        ("experts", "param", "enc_collapse.base"): "slope -0.02 se 0.102: against +0.00 underpowered, needs ~156 seeds",
        ("experts", "param", "kv_global_norm.weight"):
            "slope -0.10 se 0.068: against +0.00 underpowered, needs ~75 seeds",
        ("experts", "param", "dec.0.attn.hc.alpha_pre"):
            "slope -0.04 se 0.120: against +0.00 underpowered, needs ~214 seeds",
        ("experts", "param", "dec.0.attn.hc.alpha_post"):
            "slope -0.02 se 0.125: against +0.00 underpowered, needs ~232 seeds",
        ("experts", "param", "dec.0.attn.hc.alpha_res"):
            "slope -0.18 se 0.113 against +0.00 (upper bound): underpowered, needs ~175 seeds",
        ("experts", "param", "dec.0.attn.hc.base_pre"):
            "slope -0.09 se 0.065: against +0.00 underpowered, needs ~70 seeds",
        ("experts", "param", "dec.0.attn.hc.base_post"):
            "slope -0.12 se 0.105: against +0.00 underpowered, needs ~165 seeds",
        ("experts", "param", "dec.0.attn.body.sink"):
            "slope -0.05 se 0.053: against +0.00 underpowered, needs ~50 seeds",
        ("experts", "param", "dec.0.attn.body.kv_norm.weight"):
            "slope -0.10 se 0.060: against +0.00 underpowered, needs ~60 seeds",
        ("experts", "param", "dec.0.moe.hc.alpha_pre"):
            "slope -0.11 se 0.090: against +0.00 underpowered, needs ~124 seeds",
        ("experts", "param", "dec.0.moe.hc.alpha_post"):
            "slope +0.06 se 0.103: against +0.00 underpowered, needs ~159 seeds",
        ("experts", "param", "dec.0.moe.hc.alpha_res"):
            "slope -0.38 se 0.144 against +0.00 (upper bound): underpowered, needs ~279 seeds",
        ("experts", "param", "dec.0.moe.hc.base_post"):
            "slope -0.29 se 0.125: against +0.00 underpowered, needs ~231 seeds",
        ("experts", "param", "dec.0.moe.hc.base_res"):
            "slope -0.05 se 0.065 against +0.00 (upper bound): underpowered, needs ~65 seeds",
        ("experts", "param", "collapse.alpha"): "slope +0.11 se 0.157: against +0.00 underpowered, needs ~358 seeds",
        ("experts", "param", "collapse.base"): "slope -0.13 se 0.074: against +0.00 underpowered, needs ~86 seeds",
        ("width", "param", "enc.0.attn.hc.alpha_res"):
            "slope -2.04 se 0.093 against +0.00 (upper bound): underpowered, needs ~122 seeds",
    }),
    ("deepseek_v41", "release first step", _FROZEN_ZERO, _RELEASE_TODO, {
        ("width", "delta", "embed.weight -> embed.weight"): "slope +0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.fn.weight -> enc.0.attn.hc.fn.weight"): "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.alpha_pre -> mul"): "slope -0.06, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.base_pre -> enc.0.attn.hc.base_pre"): "slope +0.74, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.alpha_post -> mul_1"): "slope -0.51, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.base_post -> enc.0.attn.hc.base_post"): "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.alpha_res -> mul_3"): "slope +nan, no derived exponent",
        ("width", "delta", "enc.0.attn.hc.base_res -> enc.0.attn.hc.base_res"): "slope -inf, no derived exponent",
        ("width", "delta", "enc.0.attn.norm.weight -> enc.0.attn.norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.body.wq_a.weight -> enc.0.attn.body.wq_a.weight"):
            "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.attn.body.q_norm.weight -> enc.0.attn.body.q_norm.weight"):
            "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.body.wq_b.weight -> enc.0.attn.body.wq_b.weight"):
            "slope -0.40, no derived exponent",
        ("width", "delta", "enc.0.attn.body.wkv.weight -> enc.0.attn.body.wkv.weight"):
            "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.attn.body.kv_norm.weight -> enc.0.attn.body.kv_norm.weight"):
            "slope +0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.body.wkv_c.weight -> enc.0.attn.body.wkv_c.weight"):
            "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.attn.body.wgate_c.weight -> enc.0.attn.body.wgate_c.weight"):
            "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.attn.body.c_norm.weight -> enc.0.attn.body.c_norm.weight"):
            "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.body.indexer.wq.weight -> enc.0.attn.body.indexer.wq.weight"):
            "slope -0.40, no derived exponent",
        ("width", "delta", "enc.0.attn.body.indexer.wk.weight -> enc.0.attn.body.indexer.wk.weight"):
            "slope -0.01, no derived exponent",
        ("width", "delta", "enc.0.attn.body.indexer.weights.weight -> enc.0.attn.body.indexer.weights.weight"):
            "slope -0.32, no derived exponent",
        ("width", "delta", "enc.0.attn.body.sink -> sink_softmax"): "slope +0.00, no derived exponent",
        ("width", "delta", "enc.0.attn.body.out.wo_a -> enc.0.attn.body.out.wo_a"): "slope -0.25, no derived exponent",
        ("width", "delta", "enc.0.attn.body.out.wo_b.weight -> enc.0.attn.body.out.wo_b.weight"):
            "slope -0.27, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.fn.weight -> enc.0.moe.hc.fn.weight"): "slope -0.31, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.alpha_pre -> mul_7"): "slope -0.50, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.base_pre -> enc.0.moe.hc.base_pre"): "slope +0.00, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.alpha_post -> mul_8"): "slope -0.51, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.base_post -> enc.0.moe.hc.base_post"): "slope +0.00, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.alpha_res -> mul_10"): "slope -0.51, no derived exponent",
        ("width", "delta", "enc.0.moe.hc.base_res -> enc.0.moe.hc.base_res"): "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.moe.norm.weight -> enc.0.moe.norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "enc.0.moe.body.router.weight -> enc.0.moe.body.router.weight"):
            "slope -0.33, no derived exponent",
        ("width", "delta", "enc.0.moe.body.w_gate -> enc.0.moe.body.w_gate"): "slope -0.34, no derived exponent",
        ("width", "delta", "enc.0.moe.body.w_up -> enc.0.moe.body.w_up"): "slope -0.34, no derived exponent",
        ("width", "delta", "enc.0.moe.body.w_down -> enc.0.moe.body.w_down"): "slope -0.42, no derived exponent",
        ("width", "delta", "enc.0.moe.body.shared_gate.weight -> enc.0.moe.body.shared_gate.weight"):
            "slope -0.34, no derived exponent",
        ("width", "delta", "enc.0.moe.body.shared_up.weight -> enc.0.moe.body.shared_up.weight"):
            "slope -0.34, no derived exponent",
        ("width", "delta", "enc.0.moe.body.shared_down.weight -> enc.0.moe.body.shared_down.weight"):
            "slope -0.42, no derived exponent",
        ("width", "delta", "enc_collapse.fn.weight -> enc_collapse.fn.weight"): "slope -0.30, no derived exponent",
        ("width", "delta", "enc_collapse.alpha -> mul_13"): "slope -0.50, no derived exponent",
        ("width", "delta", "enc_collapse.base -> enc_collapse.base"): "slope +0.00, no derived exponent",
        ("width", "delta", "enc_norm.weight -> enc_norm.weight"): "slope +0.00, no derived exponent",
        ("width", "delta", "wkv_global.weight -> wkv_global.weight"): "slope -0.35, no derived exponent",
        ("width", "delta", "kv_global_norm.weight -> kv_global_norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.fn.weight -> dec.0.attn.hc.fn.weight"): "slope -0.32, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.alpha_pre -> mul_14"): "slope -0.50, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.base_pre -> dec.0.attn.hc.base_pre"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.alpha_post -> mul_15"): "slope -0.49, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.base_post -> dec.0.attn.hc.base_post"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.alpha_res -> mul_17"): "slope -0.50, no derived exponent",
        ("width", "delta", "dec.0.attn.hc.base_res -> dec.0.attn.hc.base_res"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.norm.weight -> dec.0.attn.norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.body.wq_a.weight -> dec.0.attn.body.wq_a.weight"):
            "slope -0.35, no derived exponent",
        ("width", "delta", "dec.0.attn.body.q_norm.weight -> dec.0.attn.body.q_norm.weight"):
            "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.body.wq_b.weight -> dec.0.attn.body.wq_b.weight"):
            "slope -0.41, no derived exponent",
        ("width", "delta", "dec.0.attn.body.wkv.weight -> dec.0.attn.body.wkv.weight"):
            "slope -0.35, no derived exponent",
        ("width", "delta", "dec.0.attn.body.kv_norm.weight -> dec.0.attn.body.kv_norm.weight"):
            "slope +0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.body.indexer.wq.weight -> dec.0.attn.body.indexer.wq.weight"):
            "slope -0.42, no derived exponent",
        ("width", "delta", "dec.0.attn.body.indexer.wk.weight -> dec.0.attn.body.indexer.wk.weight"):
            "slope -0.02, no derived exponent",
        ("width", "delta", "dec.0.attn.body.indexer.weights.weight -> dec.0.attn.body.indexer.weights.weight"):
            "slope -0.35, no derived exponent",
        ("width", "delta", "dec.0.attn.body.sink -> sink_softmax_1"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.attn.body.out.wo_a -> dec.0.attn.body.out.wo_a"): "slope -0.24, no derived exponent",
        ("width", "delta", "dec.0.attn.body.out.wo_b.weight -> dec.0.attn.body.out.wo_b.weight"):
            "slope -0.28, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.fn.weight -> dec.0.moe.hc.fn.weight"): "slope -0.33, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.alpha_pre -> mul_21"): "slope -0.48, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.base_pre -> dec.0.moe.hc.base_pre"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.alpha_post -> mul_22"): "slope -0.51, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.base_post -> dec.0.moe.hc.base_post"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.alpha_res -> mul_24"): "slope -0.51, no derived exponent",
        ("width", "delta", "dec.0.moe.hc.base_res -> dec.0.moe.hc.base_res"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.moe.norm.weight -> dec.0.moe.norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "dec.0.moe.body.router.weight -> dec.0.moe.body.router.weight"):
            "slope -0.35, no derived exponent",
        ("width", "delta", "dec.0.moe.body.w_gate -> dec.0.moe.body.w_gate"): "slope -0.36, no derived exponent",
        ("width", "delta", "dec.0.moe.body.w_up -> dec.0.moe.body.w_up"): "slope -0.36, no derived exponent",
        ("width", "delta", "dec.0.moe.body.w_down -> dec.0.moe.body.w_down"): "slope -0.43, no derived exponent",
        ("width", "delta", "dec.0.moe.body.shared_gate.weight -> dec.0.moe.body.shared_gate.weight"):
            "slope -0.36, no derived exponent",
        ("width", "delta", "dec.0.moe.body.shared_up.weight -> dec.0.moe.body.shared_up.weight"):
            "slope -0.36, no derived exponent",
        ("width", "delta", "dec.0.moe.body.shared_down.weight -> dec.0.moe.body.shared_down.weight"):
            "slope -0.42, no derived exponent",
        ("width", "delta", "collapse.fn.weight -> collapse.fn.weight"): "slope -0.33, no derived exponent",
        ("width", "delta", "collapse.alpha -> mul_27"): "slope -0.49, no derived exponent",
        ("width", "delta", "collapse.base -> collapse.base"): "slope -0.00, no derived exponent",
        ("width", "delta", "norm.weight -> norm.weight"): "slope -0.00, no derived exponent",
        ("width", "delta", "head.weight -> head.weight"): "slope -0.36, no derived exponent",
    }),
)

MISSES: tuple[Miss, ...] = (
    Miss("hyper depth tied offsets", "sum", "-0.00034 ± 0.000033 (held-out seed sets SETS .. 2 SETS - 1)",
         "the tied sum's last slope (L = 16 .. 32): " + SUBLEADING, SLOPES, Mean(-0.00034, 0.000033, 7)),
    Miss("muon rank k offsets", "K", "-0.050 ± 0.0070 (held-out seeds SETS .. 2 SETS - 1)",
         "the slope over K = 4 .. n / 2 below the unsaturated exponent: " + SUBLEADING, SLOPES,
         Mean(-0.050, 0.0070, 7)),
    Miss("second moment rows offsets", "rows", "-0.0005 ± 0.000083 (held-out seed sets 5 + SETS .. 4 + 2 SETS)",
         "the rows estimator's fluctuation term, P / n = 1 / (16 P)", SLOPES, Mean(-0.0005, 0.000083, 7)),
    # test_dropout: noise / signal slopes along width (MLP, per-coordinate masks; per-example ones conform)
    Miss("dropout mlp coordinate offsets", ("trained", "h1"), "-0.070 ± 0.0050 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.070, 0.0050, 15)),
    Miss("dropout mlp coordinate offsets", ("trained", "drop1"), "-0.035 ± 0.0028 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.035, 0.0028, 15)),
    Miss("dropout mlp coordinate offsets", ("trained", "W_out"), "+0.150 ± 0.0071 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.150, 0.0071, 15)),
    Miss("dropout mlp coordinate edge", ("trained", "W_h1"),
         "-0.026 ± 0.0040 beyond the band on held-out seeds 16..31, within it on the gated 0..15",
         f"{EDGE}; {SUBLEADING} (open)", SLOPES, Mean(-0.026, 0.0040, 15)),
    # test_dropout: the final stream's noise / signal slope along depth 2..16
    Miss("dropout stack alpha-half offsets", "trained", "-0.109 ± 0.0097 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.109, 0.0097, 3)),
    Miss("dropout stack alpha-one offsets", "init", "+0.132 ± 0.0062 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.132, 0.0062, 3)),
    Miss("dropout stack alpha-one offsets", "trained", "+0.096 ± 0.0029 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.096, 0.0029, 3)),
    Miss("dropout attention seq", "attn", "-0.124 ± 0.008 against 0 (seq 16..128 at init, 4 seeds)",
         "nearby positions' values are correlated (`Assumptions.value_independence` beta < 1); beta is not measured, "
         "so the slope is not derived (open)", SLOPES),
    # test_gain_lr: width slopes of the gain's step
    Miss("gain lr logit norm offset", "logit_norm", "-0.023 ± 0.0059 (held-out draws 96..191)", SUBLEADING, SLOPES,
         Mean(-0.023, 0.0059, 95)),
    Miss("gain lr trained offsets", "orthogonal", "-0.034 ± 0.0087 after three steps (held-out draws 40..79)",
         SUBLEADING, SLOPES, Mean(-0.034, 0.0087, 39)),
    Miss("gain lr trained offsets", "aligned", "+0.043 ± 0.0085 after three steps (held-out draws 40..79)",
         SUBLEADING, SLOPES, Mean(0.043, 0.0085, 39)),
    Miss("gain lr trained edge", "logits",
         "+0.042 ± 0.013 after three steps, beyond the band (0.041) on held-out draws 40..79, within it on the gated "
         "0..39",
         f"{EDGE}; {SUBLEADING}", SLOPES, Mean(0.042, 0.013, 39)),
    # test_gradient_peak: the unpeaked first SGD step
    Miss("gradient peak unattained", "W_r", "0.47 ± 0.011 against the derived 1.0",
         "the exponent derived for that lr is a worst-case bound (`solve.evaluate` without `Assumptions.propagation`), "
         "not attained by W_r (embed attains it)", SLOPES),
    # test_lipschitz: measured constants' last slopes (mlp)
    *(Miss("lipschitz growing edge", ("mlp", label),
           "beyond the band on the gated initialisations (-0.047 to -0.058 over the six rows), within it on held-out "
           "ones from seed 1000 (-0.010 to -0.034); per row not recorded",
           f"{EDGE}; {SUBLEADING}: no bound on certified constants' subleading terms is derived", SLOPES)
      for label in ("size", "input:x", "W_h1|W_h1", "b_h1|b_h1", "W_h2|W_h2", "b_h2|b_h2")),
    # test_lipschitz: weight norms' last slopes (widths 16 -> 32), part 0 init, part 1 one aligned Adam step
    Miss("lipschitz norm offsets", ("mlp", 0, "W_in__0|W_in"),
         "-0.028 ± 0.00603 (held-out initialisations 1000..1085)", "the init norm's finite-width terms", SLOPES,
         Mean(-0.028, 0.00603, 85)),
    Miss("lipschitz norm offsets", ("mlp", 0, "W_out__0|W_out"),
         "-0.0753 ± 0.00834 (held-out initialisations 1000..1085)", "the init norm's finite-width terms", SLOPES,
         Mean(-0.0753, 0.00834, 85)),
    *(Miss("lipschitz norm offsets", ("gpt", 0, symbol), f"{m.value:+.3g} ± {m.se:.3g} (held-out initialisations "
           "1000..1190)", "the init norm's finite-width terms", SLOPES, m)
      for symbol, m in (("wte__0|wte", Mean(-0.0387, 0.00409, 190)), ("wpe__0|wpe", Mean(-0.0291, 0.00605, 190)),
                        ("head__0|head", Mean(-0.0734, 0.00585, 190)), ("W_q0__0|W_q0", Mean(0.00952, 0.00231, 190)),
                        ("W_k0__0|W_k0", Mean(0.00966, 0.00254, 190)), ("W_v0__0|W_v0", Mean(0.0115, 0.00227, 190)),
                        ("W_o0__0|W_o0", Mean(0.0103, 0.00215, 190)), ("W_up0__0|W_up0", Mean(0.0076, 0.00251, 190)),
                        ("W_q1__0|W_q1", Mean(0.0156, 0.00235, 190)), ("W_k1__0|W_k1", Mean(0.0119, 0.00241, 190)),
                        ("W_v1__0|W_v1", Mean(0.0129, 0.00228, 190)), ("W_o1__0|W_o1", Mean(0.00933, 0.00213, 190)),
                        ("W_up1__0|W_up1", Mean(0.0138, 0.00246, 190)),
                        ("W_down1__0|W_down1", Mean(0.0104, 0.00241, 190)))),
    *(Miss("lipschitz norm offsets", ("gpt", 1, symbol), f"{m.value:+.3g} ± {m.se:.3g} (held-out initialisations "
           "1000..1190)", "the first Adam step's eps / |g| part", SLOPES, m)
      for symbol, m in (("wte__0|wte", Mean(-1.08e-06, 2.84e-07, 190)), ("wpe__0|wpe", Mean(-1.34e-06, 1.75e-07, 190)),
                        ("ln1_0__0|ln1_0", Mean(-2.28e-08, 5.36e-09, 190)),
                        ("ln2_0__0|ln2_0", Mean(-4.05e-08, 8.73e-09, 190)),
                        ("ln1_1__0|ln1_1", Mean(-3.22e-08, 6.22e-09, 190)),
                        ("ln2_1__0|ln2_1", Mean(-3.91e-08, 8.52e-09, 190)),
                        ("ln_f__0|ln_f", Mean(-1.52e-08, 2.75e-09, 190)),
                        ("ln1_b0__0|ln1_b0", Mean(-3.9e-06, 1.02e-06, 190)),
                        ("ln2_b1__0|ln2_b1", Mean(-1.89e-06, 5.69e-07, 190)))),
    *(Miss("lipschitz norm edge", key, "not recorded", f"{EDGE} (or on its offset); {SUBLEADING}", SLOPES)
      for key in (("mlp", 0, "W_h1__0|W_h1"), ("gpt", 0, "W_down0__0|W_down0"), ("gpt", 0, "W_k1__0|W_k1"),
                  ("gpt", 1, "W_k1__0|W_k1"), ("gpt", 1, "ln2_b1__0|ln2_b1"))),
    # test_precision_accumulation: (case, "model") the standard model's slope off K / 2, (case, "gain") the gain's,
    # (case, format, rounding) an error slope off the model's; all on held-out seed sets 8..15
    *(Miss("precision offsets", label, f"{m.value:+.3g} ± {m.se:.3g} (held-out seed sets 8..15)", cause, SLOPES, m)
      for label, m, cause in (
          ((("attend", "probability gradient"), "model"), Mean(-0.035, 0.00679, 7), SUBLEADING),
          ((("attend", "values"), "model"), Mean(-0.0502, 0.00244, 7), SUBLEADING),
          ((("contract", "query gradient"), "model"), Mean(-0.0569, 0.00352, 7), SUBLEADING),
          ((("depth_read", "denominator"), "model"), Mean(-0.0232, 0.00389, 7), SUBLEADING),
          ((("depth_read", "denominator"), "gain"), Mean(-0.0358, 0.00647, 7), SUBLEADING),
          ((("grouped", "input gradient"), "model"), Mean(-0.0303, 0.00647, 7), SUBLEADING),
          ((("lerp", "weight gradient"), "model"), Mean(-0.0129, 0.00245, 7), SUBLEADING),
          ((("lerp", "weight gradient"), "fp32", "nearest"), Mean(-0.0181, 0.00237, 7), "undiagnosed"),
          ((("linear", "forward"), "model"), Mean(-0.0243, 0.00383, 7), SUBLEADING),
          ((("linear", "row gradient", "batch"), "model"), Mean(-0.0371, 0.00323, 7), SUBLEADING),
          ((("norm", "mean square"), "model"), Mean(-0.0429, 0.000975, 7), SUBLEADING),
          ((("norm", "mean square"), "gain"), Mean(-0.0366, 0.000931, 7), SUBLEADING),
          ((("norm", "weight gradient"), "model"), Mean(-0.0207, 0.00343, 7), SUBLEADING),
          ((("pool", "denominator"), "model"), Mean(-0.0336, 0.000885, 7), SUBLEADING),
          ((("pool", "denominator"), "fp16", "stochastic"), Mean(0.0167, 0.00223, 7),
           "stochastic rounding of a positive sum: the u K stagnation regime"),
          ((("pool", "denominator"), "gain"), Mean(-0.0528, 0.00171, 7), SUBLEADING),
          ((("position_reduce", "reduction"), "model"), Mean(-0.0132, 0.002, 7), SUBLEADING),
          ((("residual", "depth gradient"), "model"), Mean(0.019, 0.00288, 7), SUBLEADING),
          ((("residual", "depth"), "model"), Mean(-0.0393, 0.00329, 7), SUBLEADING),
          ((("route", "normaliser"), "model"), Mean(-0.0939, 8.92e-05, 7), SUBLEADING),
          ((("route", "normaliser"), "fp16", "nearest"), Mean(0.0393, 0.00583, 7), "the route normaliser (open)"),
          ((("route", "normaliser"), "fp16", "stochastic"), Mean(0.0323, 0.00326, 7), "the route normaliser (open)"),
          ((("route", "normaliser"), "fp32", "nearest"), Mean(0.0278, 0.00382, 7), "the route normaliser (open)"),
          ((("route", "normaliser"), "gain"), Mean(-0.00028, 4.73e-05, 7), SUBLEADING),
          ((("sink_softmax", "denominator"), "model"), Mean(-0.0177, 0.000377, 7), SUBLEADING),
          ((("sink_softmax", "weight gradient"), "model"), Mean(-0.029, 0.00299, 7), SUBLEADING),
          ((("sink_softmax", "weighted gradient"), "model"), Mean(-0.0465, 0.00488, 7), SUBLEADING),
          ((("softmax", "denominator"), "model"), Mean(-0.0183, 0.000717, 7), SUBLEADING),
          ((("softmax", "denominator"), "fp16", "stochastic"), Mean(0.0177, 0.00291, 7),
           "stochastic rounding of a positive sum: the u K stagnation regime"),
          ((("softmax", "denominator"), "gain"), Mean(-0.0318, 0.000938, 7), SUBLEADING),
          ((("softmax", "weighted gradient"), "model"), Mean(-0.0602, 0.00464, 7), SUBLEADING),
          (("stream", Fraction(1), "forward"), Mean(0.0242, 0.00185, 7), SUBLEADING),
          (("stream", Fraction(1), "backward"), Mean(0.025, 0.00143, 7), SUBLEADING),
          (("squares", "stochastic"), Mean(-0.0714, 0.00474, 7), SUBLEADING))),
    *(Miss("precision band edge", label, measured, f"{EDGE}; {SUBLEADING}", SLOPES)
      for label, measured in (
          ((("attend", "probability gradient"), "model"), HELD),
          ((("depth_read", "denominator"), "model"), HELD),
          ((("expand", "copies gradient"), "model"), "not recorded"),
          ((("grouped", "input gradient"), "model"), HELD),
          ((("lerp", "weight gradient"), "model"), HELD),
          ((("linear", "forward"), "model"), HELD),
          ((("pool", "pooled values"), "model"), "not recorded"),
          ((("position_reduce", "reduction"), "model"), HELD),
          ((("residual", "depth gradient"), "model"), HELD),
          ((("depth_read", "denominator"), "fp16", "stochastic"), "not recorded"),
          ((("lerp", "weight gradient"), "fp32", "nearest"), HELD),
          ((("norm", "mean square"), "fp16", "nearest"), "not recorded"),
          ((("norm", "mean square"), "fp16", "stochastic"), "not recorded"),
          ((("pool", "denominator"), "fp16", "stochastic"), HELD),
          ((("sink_softmax", "denominator"), "fp16", "stochastic"), "not recorded"))),
    Miss("precision nearest squares rms bound", 2048, "0.0288 > u sqrt(K) = 0.0221 (fp16, round to nearest, seed 2048)",
         "squares of Gaussians put mass near zero: round to nearest absorbs the small ones before a typical term "
         "reaches u |sum|, so its error outgrows K / 2 (its own exponent is not derived)", SLOPES),
    # test_depth_tied: the tied stack's last forward-sum slope (L = 16..32)
    Miss("depth tied forward offsets", ("-1", True), "+0.0063 ± 0.00092 (held-out seed sets 8..15)", SUBLEADING,
         SLOPES, Mean(0.0063, 0.00092, 7)),
    Miss("depth tied forward offsets", ("-1/2", True), "+0.046 ± 0.0063 (held-out seed sets 8..15)", SUBLEADING,
         SLOPES, Mean(0.046, 0.0063, 7)),
    # test_muon_rank: the executed direction's last entry slope (widths 256..512) along K = width^rho
    Miss("muon rank ray offsets", 1.0, "+0.019 ± 0.0011 (held-out seeds 8..15)", "the rank's finite-K terms", SLOPES,
         Mean(0.019, 0.0011, 7)),
    Miss("muon rank ray offsets", 1.5, "+0.052 ± 0.0017 (held-out seeds 8..15)", "the rank's finite-K terms", SLOPES,
         Mean(0.052, 0.0017, 7)),
    # test_propagation_measured: the final stream's response, last slope along depth (L = 16..32)
    Miss("propagation response offsets", ("-1", False), "-0.094 ± 0.0079 (held-out seed sets 8..15)",
         "untied at L^-1 the decaying sum is still being added to the change at L = 16..32", SLOPES,
         Mean(-0.094, 0.0079, 7)),
    # test_rule_findings: spread attention's score-parameter step slopes under Adam (T = 32..1024)
    Miss("rule findings score offsets", "W_q", "-0.109 ± 0.024 (held-out seeds 12..23)", f"{SUBLEADING} (open)",
         SLOPES, Mean(-0.109, 0.024, 11)),
    Miss("rule findings score offsets", "W_k", "-0.095 ± 0.022 (held-out seeds 12..23)", f"{SUBLEADING} (open)",
         SLOPES, Mean(-0.095, 0.022, 11)),
    # ----- primitive conformance cases: (kind, axis, quantity, name) -> cap (None: open on its side) -----------------
    Miss("primitive deviations", ("route", "experts", "delta", "routed"),
         "Adam +0.27 +- 0.02 against the engine's 0 (Muon +0.09 +- 0.02, conforms); cap 0.3 at held-out seeds 1000+, "
         "a tripwire",
         "below claims.ROUTED_EFFECTIVE_POSITIONS's crossover along experts (P k / N = 16-4) a member's P_eff falls "
         "with N, so its sign update's coherent part rises faster than the engine's P_eff -> 1 reads; W_router's "
         "propagation split lowers it, so the derivation fixes no side (`Derivation.crossover_reach`)",
         f"{_FRONTIER}; findings 2026-11-04 'The MoE block's routed change along experts sits above the engine under "
         "Adam, below P_eff's crossover'", 0.3),
    *(Miss("primitive deviations", (kind, "experts", "delta", name),
           "Muon -0.25 to -0.31 (Adam -0.18, within the allowance); cap 0.4 at held-out seeds 1000+, a tripwire",
           _MEMBER, _FRONTIER, 0.4)
      for kind in ("route", "feature_softmax") for name in ("W_down", "glu")),
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "W_router"),
         "Muon +0.29 at 32 positions, +0.26 at 256 (gradient rank N - 1); cap 0.3 at held-out seeds 1000+, a tripwire",
         _ROUTER_RANK, f"{_FRONTIER}; findings 2026-10-30 'A raw top-k of softmax router weights carries an "
         "order-statistic factor'", 0.3),
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "routed"),
         "Adam -0.16, Muon -0.28 for the engine's -1",
         "the order-statistic factor (`SPREAD_MEMBERS`, about +0.5) and +0.3 to +0.4 not derived; not selection "
         "switching (held selections)",
         "findings 2026-11-04 'A raw softmax top-k's routed change along experts is not selection switching'"),
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "scores"),
         "Adam -0.52 for -1 (matches -1 + sigma / sqrt(2 ln N) = -0.51), Muon -0.16",
         "the weights' change: Adam's order statistic, not derived; Muon has no law", _SELECTED_TODO),
    Miss("primitive deviations", ("feature_softmax", "experts", "param", "W_router"),
         "0.13 above its law", "the logit gradient's law summed over positions: not derived", _SELECTED_TODO),
    Miss("primitive deviations", ("feature_softmax", "experts", "forward", "routed"),
         "-0.52 for the engine's -1 (sigma 1.0, N = 4..16, 256 positions, 3 seeds)", _SELECTED, _SELECTED_TODO),
    *(Miss("primitive deviations", ("feature_softmax", "experts", quantity, name),
           "not recorded per check (the experts' gradients shift alike: W_down -0.97 for -1.5)", _SELECTED,
           _SELECTED_TODO)
      for quantity, name in (("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                             *((q, n) for q in ("grad", "param") for n in ("W_gate", "W_up", "W_down")))),
    *(Miss("primitive deviations", (kind, "width", "delta", "unembed"), "not recorded", _HEAD, _HEAD_TODO)
      for kind in ("depth_read", "grouped")),
    Miss("primitive deviations", ("delta_rule", None, "delta", "W_out"),
         "-0.6 to -0.7 against the engine's 0",
         "the read's change from its scores lies in the span of the memory's few values, overlapping W_out's rows only "
         "by ~(memory / dv)^1/2; the built part (`provenance.built_parts`) cannot see it", _FRONTIER),
    *(Miss("primitive deviations", ("feature_reduce", None, "param", name), "not recorded (measured below)",
           "the reduced input makes this fixed-output gradient's finite-width slope slow",
           "none (no todo item or findings entry names it)")
      for name in ("W_mean", "W_sum")),
    *(Miss("primitive deviations", ("hyper_residual", "depth", quantity, name), "not recorded (measured above)",
           "first order in copy deviation, which the bound keeps",
           f"{_FRONTIER}; findings 2026-11-06 'mHC depth rules match p21; mixing-only gradients are upper bounds; "
           "Sinkhorn eps reads at depth scale'")
      for quantity, name in (("grad", "A"), ("grad", "W_pre"), ("grad", "S_pre"), ("param", "W_pre"),
                             ("param", "S_pre"))),
    # ----- test-side deviations ---------------------------------------------------------------------------------------
    Miss("transformer width head", ("delta", "unembed"), "not recorded", _HEAD, _HEAD_TODO),
    Miss("dual crossover caps", ("grouped", "groups", "delta", "W_o"),
         "-0.26 per doubling of heads at 4-16 heads (Muon -0.15, inside the tolerance), flat past 16; cap 0.4, "
         "master's band",
         "a crossover of the case's sizes entering through the embedding's unit-RMS-column step (Muon with only that "
         "step swapped: -0.23); its cause is open",
         "findings 2026-10-23 'Steepest descent in the derived norm leaves no width or depth in the lr'", 0.4),
    Miss("piecewise crossover caps", ("W_up0", "act0", "W_down0"),
         "slopes -0.4 to -0.55 at widths 32-256; cap 0.6, master's band",
         "crossed fans along width: the crossed projections' changes fall below the engine's (an open crossover, as "
         "HDiT's merge)", "todo 'Open questions (not tasks yet)' (HDiT merge / split)", 0.6),
    Miss("piecewise crossover caps", ("b.norm", "b.up", "gelu(b.up)", "b.final", "head"),
         "slopes ~ +0.4 along outer; cap 0.55, master's band", "the start's init still weighs at these widths",
         "none (no todo item or findings entry names it)", 0.55),
    Miss("piecewise crossover caps", ("mid.norm", "mid.up", "gelu(mid.up)", "final", "W_out"),
         "not recorded (as in the two-stage stack); cap 0.55, master's band",
         "the start's init still weighs at these widths", "none (no todo item or findings entry names it)", 0.55),
    Miss("recurrence use mean offset", "param",
         "not recorded (gated two-sided around engine - 1/2 per unit log T)",
         "the mean over the T uses of a parameter's incoherent init gradients is one use's / sqrt(T), below the "
         "engine's one-use exponent (`rules.param_activation`)",
         "todo 'Init-noise deviation along a shrinking loss count' (derive the offset from the derivation)", -0.5),
    Miss("recurrence tied sequence caps", "o", "-0.644 at held-out seeds 12-23, seq ~ n; cap 0.7", _TIED_CAUSE,
         _TIED, 0.7),
    Miss("recurrence tied sequence caps", "merge", "-0.644 at held-out seeds 12-23, seq ~ n; cap 0.7", _TIED_CAUSE,
         _TIED, 0.7),
    Miss("recurrence tied sequence caps", "W_out", "-1.113 at held-out seeds 12-23, seq ~ n; cap 1.2", _TIED_CAUSE,
         _TIED, 1.2),
    Miss("recurrence tied sequence caps", "*",
         "every other change of the fixed control: up to -0.472 (h_x_beta) at held-out seeds 12-23, seq ~ n (0.36-0.47 "
         "per tensor, 0.21-0.27 at seq ~ n^1/2); cap 0.5", _TIED_CAUSE, _TIED, 0.5),
    *(Miss("lookup growth sparse offsets", name, "not recorded (gated within 0.1 of engine - 1/2)",
           "the stored matrix's gradient RMS includes the vocabulary's unused rows: the used fraction falls like n^-1, "
           "its RMS n^-1/2 below the engine's per-row gradient", "none (no todo item or findings entry names it)", -0.5)
      for name in ("embed", "pos_embed")),
    # ----- strict xfails on numerical misses --------------------------------------------------------------------------
    Miss("fuzz probe recipe", ("delta", "W_probe_out17"), "-0.33 +- 0.09 vs 0 under Adam / width (band 0.23)",
         "undiagnosed (fuzz seed 30 after task 80's registry change; not shrunk)",
         "todo 'Theory-fuzzer follow-ups' (candidate: seed 30 after task 80's registry change); findings 2026-11-07 "
         "'Task-80 probe reruns contradict the engine on GCN's readout, CLIP's logit_scale, GAT and Swin's score path "
         "(open)'"),
    Miss("route flips width", "score_step",
         "slope -0.21 (band 0.08) vs the derived 0; local slopes -0.34, -0.19, -0.10",
         "preasymptotic at CPU widths 32-256",
         "findings 2026-11-06 'Top-k flips set the routed change where the score step vanishes over a fixed margin'"),
    Miss("route flips width", "delta", "slope +0.08 (band 0.06) vs the derived 0",
         "the routed change rises as the flips grow toward saturation at CPU widths 32-256 (preasymptotic)",
         "findings 2026-11-06 'Top-k flips set the routed change where the score step vanishes over a fixed margin'"),
    Miss("score row law sink attend", 1.0, "correlation 0.665 against the covariance ratio 0.652 (beyond 4 SE)",
         "attend_out's correlation is the live rows' mean cosine, so their unequal powers are read at their mean",
         "docs/todo.md (cited by the xfail; no item names it)"),
    Miss("kappa first-order gain", "W_in",
         "limit gain relative to W_out: 0.0783 ± 0.0007 against step constants' 0.0743 (about 6 SE; band 3 SE)",
         "undiagnosed: the step constants' tanh statistics or independence reading",
         "todo R2 'Cross-architecture transfer'; findings 2026-11-19 'The finite-K readout term'"),
    Miss("recurrence use-sum counterexamples", "cancelling scan",
         "ratios zero to float64 rounding against 17/12 (the noncancelling control)",
         "the position signs cancel the mean's coherent part", "todo 'Moonshots 4 opens', p29"),
    *(Miss("recurrence use-sum counterexamples", length, f"{2 / length:g} against the lower bound 1/4",
           "the signed uses sum to 2, so the mean has norm 2/T while each use has norm 1",
           "todo 'Moonshots 4 opens', p29")
      for length in (16, 64, 256)),
    *(Miss("primitive mutation misses", key, measured, cause,
           "findings 2026-11-06 'A wrong rule of a primitive’s own fails its case except in seven directions'")
      for key, measured, cause in (
          (("feature_reduce", "backward", -1), "no detection at 10 seeds; about 400 needed",
           "W_in's shifted gradient stays within the allowance and margin"),
          (("score_bias", "delta", -1), "zero checked exponent shifts under -1/2",
           "the derivation changes only exponents the case does not check"),
          (("depth_read", "delta", -1), "zero checked exponent shifts under -1/2",
           "the derivation changes its own-change exponents, which the case does not check"),
          (("sink_softmax", "param_activation", -1), "no detection at 44 seeds; about 55 needed",
           "the shifted parameter-gradient exponent stays within the allowance and margin"),
          (("sinkhorn", "delta", 1), "no detection under +1/2; W_logits forward still matches",
           "the raised change rule re-derives a self-consistent init"))),
    Miss("sequence beta half read", "attn / W_v out", "-0.21 vs the engine's flat 0 (slack 0.1)",
         "tokens over seq^1/2 ids (beta = 1/2) at d = 64 are below the crossover, seq^-beta > var(scores) / width, so "
         "the read keeps seq^-1/4 where the engine reads its asymptote over the fixed vocabulary: flat (P36)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("sequence beta half read", "rms attn",
         "not recorded (behind the strict xfail's first assert; attn / W_v out's miss carries into it)",
         "the read's miss (`attn / W_v out`)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("lineage growth", "two maps along c", "growth exponent 0.45 executed vs derived 0 (ratio bound 1.15)",
         "`Linear.lineage` lays one weight's entries as distinct along an axis its input carries, but "
         "E[T_c T_c'] = sigma^4 E[(x_c . x_c')^2] > 0: under-stated",
         "todo 'Copy-axis coherence, over-stated' (under-stated, O16 axes re-review)"),
    Miss("lineage growth", "_shifted_slices", "growth exponent 0 executed vs derived 1/2 (band 0.15)",
         "`provenance.product_coherence` requires no two terms to share a source entry; a pair's terms need only one "
         "entry the other does not read: over-stated", "todo 'Copy-axis coherence, over-stated'"),
    Miss("lineage growth", "_even_scaled", "growth exponent -0.35 executed vs derived 1/2 (band 0.15)",
         "`provenance.product_coherence`'s read-once guard takes an even factor for a joint flip: over-stated",
         "todo 'Copy-axis coherence, over-stated'"),
    # tests/step_constants_cases.py `test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps`:
    # (optimizer, batch, parameter key), pinned beyond the 0.15 band (`assert_gains_within` gaps)
    Miss("factored mlp gain gaps", ("adafactor", 8, ("W_h1", 0)),
         "W_h1 1.20 predicted / measured (se <= 0.02) against 0.15",
         "`DRAWN_STEP` reads a Gaussian draw whose rows' and columns' 8-use norms are too uniform (rho 0.97 each, "
         "measured 0.89 / 0.88: gelu kurtosis and per-row / per-column weight scales the uses share)",
         "todo 'Generality audit 2 (task 88)' (research/generality_audit.md 'Drawn first steps read i.i.d. Gaussian "
         "rows'); findings 2026-11-04 'Adafactor's 8-use gap is the draw's too-uniform rows'"),
    # tests/step_constants_cases.py `OPEN_RMS`: (case, name) -> the engine-over-executed per-entry mean square, pinned
    # within its sampling margin both ways (`_check_rms`; 1,800 hashed seeds)
    Miss("square signal rms pins", ("two_layer", "W_q"),
         "0.740 against the 0.20 RMS budget",
         "the query side on correlated operands needs the realised position correlations' law (E[R o (Pi R Pi)]), "
         "which the score rows do not carry",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         0.740),
    Miss("square signal rms pins", ("two_layer", "W_k"),
         "1.212 against the 0.20 RMS budget",
         "undiagnosed: W_k's RMS is high on correlated operands",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         1.212),
    Miss("square signal rms pins", ("lookup", "W_k"),
         "1.214 against the 0.20 RMS budget",
         "undiagnosed: W_k's RMS is high on correlated operands",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         1.214),
    Miss("square signal rms pins", ("T4", "W_q"),
         "0.846, 1.5 SE inside the 0.20 RMS budget's edge (unresolved at 1,800 seeds)",
         "undiagnosed: W_q's RMS is low at every T",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         0.846),
    Miss("square signal rms pins", ("key_bias", "W_q"),
         "0.831, 1.3 SE inside the 0.20 RMS budget's edge (unresolved at 1,800 seeds)",
         "undiagnosed: W_q's RMS is low at every T",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         0.831),
    # tests/step_constants_cases.py `test_pins_the_open_t8_rms_deficit`: projection -> its T = 8 ratio, pinned both ways
    Miss("square t8 rms pins", "W_q",
         "0.807 against the 0.20 RMS budget (at its edge)",
         "undiagnosed: W_q's RMS is low at every T",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         0.807),
    Miss("square t8 rms pins", "W_v",
         "0.837 against the 0.20 RMS budget (within its sampling margin of the edge)",
         "undiagnosed: W_v's RMS falls with T",
         "todo P0.10.3 'Frontend reach'; findings 2026-11-04 'Square attention signal checks on hashed seeds'",
         0.837),
    # tests/step_constants_cases.py `_kernel_parts` (also the mask file's): (name, law, part) not compared; pinned open
    # by `test_the_query_gradients_between_sequence_part_is_an_open_finite_width_term`
    Miss("square signal kernel open parts", ("W_q", "skewed", "across"),
         "predicted 0, measured 0.10 at width 8, 0.024 at 32, 0.003 at 128 (distance to the 0.10 budget not "
         "recorded)",
         "the keys and values share each position's input, so for fixed weights dq has a mean along the shared loss "
         "gradient: a 1/width term",
         "todo P0.10.3 'Frontend reach'; findings 2026-10-24 'The score rows carry the values' position covariance; "
         "the query side's correlated operands are open'"),
    # tests/test_first_step_softmaxes.py `test_the_attention_layers_open_sgd_gap_at_16_by_8_is_pinned`:
    # (graph, parameter key), SGD at 16 x 8 uses, pinned beyond the 0.25 band
    Miss("softmax attention sgd gaps", ("sink", ("W_out", 0)),
         "under-predicted, 0.64 (readout and values; per parameter not recorded) against 0.25",
         "undiagnosed: the attention layer's, not the sink's (the plain softmax misses too)",
         "none in docs/todo.md; findings 2026-11-12 'A sink's first-step gradient is mostly its population part'"),
    Miss("softmax attention sgd gaps", ("sink", ("W_v", 0)),
         "under-predicted, 0.64 (readout and values; per parameter not recorded) against 0.25",
         "undiagnosed: the attention layer's, not the sink's (the plain softmax misses too)",
         "none in docs/todo.md; findings 2026-11-12 'A sink's first-step gradient is mostly its population part'"),
    Miss("softmax attention sgd gaps", ("plain", ("W_out", 0)),
         "under-predicted, 0.56 (readout and values; per parameter not recorded) against 0.25",
         "undiagnosed: the attention layer's, not the sink's",
         "none in docs/todo.md; findings 2026-11-12 'A sink's first-step gradient is mostly its population part'"),
    Miss("softmax attention sgd gaps", ("plain", ("W_v", 0)),
         "under-predicted, 0.56 (readout and values; per parameter not recorded) against 0.25",
         "undiagnosed: the attention layer's, not the sink's",
         "none in docs/todo.md; findings 2026-11-12 'A sink's first-step gradient is mostly its population part'"),
    # tests/test_first_step_mhc.py `_assert_listed_misses`: (case, optimizer, batch, seq, seeds, parameter) -> its
    # predicted / measured gain, pinned at 1e-3 (hashed seeds: 48 unless stated)
    *(Miss("first-step misses", ("gated_mix", "adam", 2, 4, 48, p),
           f"{r} predicted / measured (se {se}) against 0.15",
           "undiagnosed (possibly the sign step reading copies along the head's fan-in as independent)",
           "todo R2 'Diagnose `_gated_mix`'s Adam miss'; findings 2026-11-18 'A product of two copied streams misses "
           "the executed Adam step'", r)
      for p, r, se in (("E_gate", 1.23, 0.015), ("embed", 1.224, 0.0169))),
    *(Miss("first-step misses", ("written_shared", "adam", 8, 16, seeds, "head"),
           f"{r} predicted / measured (se {se}) against 0.15 (SGD within its budget)",
           "read at the mean: a normalised input of nonzero mean",
           "todo R2 'and `written_shared`'s head under Adam'", r)
      for seeds, r, se in ((48, 1.64, 0.0182), (1024, 1.658, 0.0038))),
    *(Miss("first-step misses", ("mixed_biased_written_vocab2", "adam", 2, 4, 48, p),
           f"{r} predicted / measured (se {se}) against 0.15", "token collisions at a vocabulary of 2",
           "todo R2 'Engine-wide, not mHC's ... vocab 4 and 2'; findings 2026-11-20", r)
      for p, r, se in (("W_up", 1.398, 0.0795), ("W_down", 1.547, 0.0833))),
    *(Miss("first-step misses", ("norm_stack", name, b, q, 48, "ln_f"),
           f"{r} predicted / measured (se {se}) against {budget}",
           "the final norm's gain reads the stream sum's row statistic at the mean (`NORM_STATISTIC_AT_MEAN`)",
           "todo R2 'Engine-wide, not mHC's ... ln_f's first-step gain'; findings 2026-11-20", r)
      for name, budget, b, q, r, se in (("adam", 0.15, 8, 16, 0.409, 0.0161), ("adam", 0.15, 2, 32, 0.558, 0.018),
                                        ("sgd", 0.25, 8, 16, 0.18, 0.0284), ("sgd", 0.25, 2, 32, 0.313, 0.0368))),
    *(Miss("first-step misses", ("norm_stack_vocab4", name, b, q, 48, p),
           f"{r} predicted / measured (se {se}) against {0.15 if name == 'adam' else 0.25}",
           "token collisions at a vocabulary of 4 (and ln_f's statistic at the mean)",
           "todo R2 'Engine-wide, not mHC's ... vocab 4 and 2'; findings 2026-11-20", r)
      for name, b, q, p, r, se in (
          ("adam", 8, 16, "embed", 0.605, 0.0386), ("adam", 8, 16, "ln_in", 0.621, 0.0472),
          ("adam", 8, 16, "W_up", 0.678, 0.0368), ("adam", 8, 16, "ln_f", 0.627, 0.0426),
          ("adam", 8, 16, "head", 0.664, 0.0346), ("adam", 2, 32, "embed", 0.693, 0.0437),
          ("adam", 2, 32, "ln_in", 0.713, 0.043), ("adam", 2, 32, "ln_f", 0.701, 0.0435),
          ("adam", 2, 32, "head", 0.731, 0.0345), ("sgd", 8, 16, "embed", 0.299, 0.0868),
          ("sgd", 8, 16, "ln_in", 0.292, 0.1043), ("sgd", 8, 16, "W_up", 0.281, 0.0774),
          ("sgd", 8, 16, "W_down", 0.371, 0.0967), ("sgd", 8, 16, "ln_f", 0.266, 0.0869),
          ("sgd", 8, 16, "head", 0.373, 0.0718), ("sgd", 2, 32, "embed", 0.368, 0.0988),
          ("sgd", 2, 32, "ln_in", 0.418, 0.0882), ("sgd", 2, 32, "W_up", 0.371, 0.0778),
          ("sgd", 2, 32, "W_down", 0.463, 0.0727), ("sgd", 2, 32, "ln_f", 0.324, 0.0931),
          ("sgd", 2, 32, "head", 0.454, 0.0676))),
    # tests/test_attention_mask_signals.py `OPEN_RMS`: (case, target) -> r, pinned two-sided against the test block
    Miss('mask signal rms pins', ('causal_4q_6k', 'W_q'),
         'r 0.7973 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7973),
    Miss('mask signal rms pins', ('causal_6q_4k', 'W_q'),
         'r 0.7979 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7979),
    Miss('mask signal rms pins', ('cross_4q_6k', 'W_q'),
         'r 0.7815 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7815),
    Miss('mask signal rms pins', ('window3_4q_6k', 'W_q'),
         'r 0.7999 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7999),
    Miss('mask signal rms pins', ('zero_slot_T4', 'W_q'),
         'r 0.7873 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7873),
    Miss('mask signal rms pins', ('zero_slot_cross_4q_6k', 'W_q'),
         'r 0.7853 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low in every rectangle and slot case",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7853),
    Miss('mask signal rms pins', ('T16', 'W_q'),
         'r 0.7593 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_q's RMS is low at every T",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7593),
    Miss('mask signal rms pins', ('T16', 'W_v'),
         'r 0.7776 against the 0.20 RMS budget (calibration block, 10,000 seeds)',
         "undiagnosed: W_v's RMS falls with T",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.7776),
    # tests/test_attention_mask_signals.py `OPEN_KERNELS`: (case, name, law, part, kind) -> d, or a zero part's
    # measured entries, pinned against the test block
    Miss('mask signal kernel pins', ('causal_6q_4k', 'W_v', 'uses-skewed', 'across', 'd'),
         'd 0.1173 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         "undiagnosed (at the budget's edge: 0.101 on the test block)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.1173),
    Miss('mask signal kernel pins', ('causal_6q_4k', 'W_v', 'loss_kernel-skewed', 'across', 'd'),
         'd 0.1173 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         "undiagnosed (at the budget's edge: 0.101 on the test block)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.1173),
    Miss('mask signal kernel pins', ('window3_T8', 'W_k', 'uses-skewed', 'across', 'zero'),
         'predicted 0, measured 0.46% of the within-sequence norm (36 entries pinned)',
         "hypothesis: a shared-loss-gradient mean, like W_q's 1/width term (not measured across widths)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-03 'Attention-mask zero parts not consistent with zero'",
         (
          0.009584, -0.00162, 0.002037, -0.002009, 0.0007526, -0.002195, -0.003838, -0.002711, 0.003271,
          -0.002646, 0.004377, -0.001522, -0.001549, 0.002601, -0.002912, -0.002325, 0.0008534, -0.000701,
          0.003906, -0.001017, -0.0001073, -0.006441, 0.002916, 0.000235, 0.0003257, -0.0002579, 4.557e-05,
          -4.393e-05, -0.001918, 0.0004701, 0.001557, -0.0003217, -0.001588, 0.002011, 0.002157, 0.004949,
    )),
    Miss('mask signal kernel pins', ('window3_T8', 'W_k', 'loss_kernel-skewed', 'across', 'zero'),
         'predicted 0, measured 0.46% of the within-sequence norm (36 entries pinned)',
         "hypothesis: a shared-loss-gradient mean, like W_q's 1/width term (not measured across widths)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-03 'Attention-mask zero parts not consistent with zero'",
         (
          0.009584, -0.00162, 0.002037, -0.002009, 0.0007526, -0.002195, -0.003838, -0.002711, 0.003271,
          -0.002646, 0.004377, -0.001522, -0.001549, 0.002601, -0.002912, -0.002325, 0.0008534, -0.000701,
          0.003906, -0.001017, -0.0001073, -0.006441, 0.002916, 0.000235, 0.0003257, -0.0002579, 4.557e-05,
          -4.393e-05, -0.001918, 0.0004701, 0.001557, -0.0003217, -0.001588, 0.002011, 0.002157, 0.004949,
    )),
    Miss('mask signal kernel pins', ('window3_T8', 'W_v', 'uses-iid', 'across', 'zero'),
         'predicted 0, measured 0.70% of the within-sequence norm (36 entries pinned)',
         "undiagnosed (candidate: the shared loss gradient's mean through fixed weights)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-03 'Attention-mask zero parts not consistent with zero'",
         (
          0.00652, 0.003322, 0.007486, 0.001259, 0.007284, -0.0005672, 0.002467, 0.006887, 0.004794,
          0.002482, 0.002351, 0.0005897, 0.001497, 0.0001732, 0.003047, 0.00203, 0.003152, 0.003132,
          0.003866, 0.002145, -0.0007706, 0.007562, 0.007283, 0.002999, 0.003977, 0.00139, 0.002472,
          0.003806, 0.001963, 0.002637, 0.002548, 0.001664, 0.002166, -0.000784, 0.001203, 0.0007621,
    )),
    Miss('mask signal kernel pins', ('window3_4q_6k', 'W_v', 'uses-iid', 'across', 'zero'),
         'predicted 0, measured 0.95% of the within-sequence norm (10 entries pinned)',
         'undiagnosed; not confirmed on the test block (p 0.68): may be an exact zero',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-03 'Attention-mask zero parts not consistent with zero'",
         (
          0.03416, 0.01003, 0.003679, 0.002299, 3.768e-05, 0.0009036, 0.001474, 0.001811, -0.0006932,
          -0.0009462,
    )),
    Miss('mask signal kernel pins', ('T16', 'W_q', 'uses-skewed', 'within', 'd'),
         'd 0.2001 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.2001),
    Miss('mask signal kernel pins', ('T16', 'W_q', 'loss_kernel-skewed', 'within', 'd'),
         'd 0.2001 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.2001),
    Miss('mask signal kernel pins', ('T16', 'W_v', 'uses-iid', 'across', 'zero'),
         'predicted 0, measured 1.46% of the within-sequence norm (136 entries pinned)',
         "undiagnosed (candidate: the shared loss gradient's mean through fixed weights)",
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-03 'Attention-mask zero parts not consistent with zero'",
         (
          0.03701, 0.03275, 0.02834, 0.01184, 0.01713, 0.01402, 0.01334, 0.0106, -0.0009182, 0.001315,
          0.001706, 0.004881, 0.005222, 0.0008892, -0.001445, -0.0001656, 0.02403, 0.01692, 0.007465,
          0.009949, 0.01394, 0.006719, 0.006577, 0.00646, 0.005406, -0.002415, 0.002358, 0.001768, 0.00252,
          0.0009266, 0.0004823, 0.01388, 0.003384, 0.002562, 0.007626, 0.005286, 0.002687, 0.002323,
          0.004349, 0.001992, 0.004271, 0.003569, -0.0004214, -0.0003853, -0.0002543, -0.0004557, 0.002245,
          0.004904, 0.002223, -0.000435, 0.003748, 0.002525, 0.001565, 0.0005903, 0.0007328, -0.000981,
          0.000896, 0.0001229, 0.00664, 0.005226, 0.008372, 0.005364, 0.0005045, 0.003785, 0.003735,
          0.001593, 0.001216, 0.001043, 0.0009271, -5.737e-05, 0.00159, 0.001389, 0.003047, 0.0009802,
          0.0007759, 0.003004, 0.001512, -7.221e-05, -0.0004342, 0.0003706, 0.0004616, 0.0007285, 0.0009051,
          0.002589, 0.001707, 0.001613, 0.0004288, 0.000217, 0.001454, 0.00141, -7.242e-05, 0.003508,
          0.0004711, 9.406e-05, 7.379e-05, 6.442e-05, 0.0003748, 0.0005316, 0.001084, -0.0001547, 0.0006063,
          0.0001683, 0.001054, -0.0003149, 0.0008882, 0.0004387, 0.001014, -0.000141, 0.002331, 0.001211,
          0.001175, 0.0009318, 0.000865, 0.0001655, 0.000124, 8.355e-05, 0.00111, 0.0005197, -4.156e-05,
          7.654e-05, 0.0002829, 0.0002994, 0.0002206, 0.0003153, 0.000642, 0.0002949, -0.0003145, 0.0006461,
          -0.0002646, -1.024e-05, 0.0005414, -0.0001544, -0.000135, -0.0001961, 6.508e-05, 0.0002176,
    )),
    Miss('mask signal kernel pins', ('T16', 'W_v', 'uses-skewed', 'within', 'd'),
         'd 0.1509 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.1509),
    Miss('mask signal kernel pins', ('T16', 'W_v', 'uses-skewed', 'across', 'd'),
         'd 0.2189 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.2189),
    Miss('mask signal kernel pins', ('T16', 'W_v', 'loss_kernel-skewed', 'within', 'd'),
         'd 0.1509 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.1509),
    Miss('mask signal kernel pins', ('T16', 'W_v', 'loss_kernel-skewed', 'across', 'd'),
         'd 0.2189 against the 0.10 kernel budget (calibration block, 10,000 seeds)',
         'missing term not identified (candidates: the self-attended score, sharper score rows)',
         "todo P0.10.3 'Frontend reach'; "
         "findings 2026-11-02 'Attention-mask signals at 10,000 seeds'",
         0.2189),
    # test_first_step_pool: SGD's first-step gains at random logits on an overlapping biased pool (shared input)
    *(Miss("pool shared input gain gaps", ("sgd", "overlap bias", (name, 0)), f"predicted / measured {ratio}",
           "the group keeps the independent reading of values and logits (`pool.POOLED_SHARED_INPUT`: no error bound)",
           "findings 2026-11-19 'Pool's shared input at random logits'")
      for name, ratio in (("W_out", "0.831 ± 0.022"), ("W_v", "0.804 ± 0.023"), ("W_in", "0.802 ± 0.021"))),
    *(Miss(group, key, measured, cause, todo, model=model)
      for model, group, cause, todo, found in _RELEASE for key, measured in found.items()),
)


def listed(group: str, model: str = "") -> dict:
    """The group's misses (on release model ``model``): key -> the value its test pins (none: every check passes)."""
    return {m.key: m.value for m in MISSES if m.group == group and m.model == model}


def release_blockers() -> list[Miss]:
    return [m for m in MISSES if m.model]


def model_misses(model: str) -> list[str]:
    """The release model's misses, each failing every coefficient of it (`verification.failed`)."""
    return [f"{m.group} {m.key}: {m.measured}" for m in MISSES if m.model == model]
