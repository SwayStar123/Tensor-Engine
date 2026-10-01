"""Unit-scaling constants from the assumed input distribution, and the init RMS / correlation pass."""
import math

import numpy as np
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.constants import act_corr, act_rms, attend_out
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape

from .models import deep_transformer


def test_activation_constants_match_closed_forms():
    assert abs(act_rms("relu") - 1 / math.sqrt(2)) < 1e-6
    assert abs(act_rms("identity", 3.0) - 3.0) < 1e-9
    assert abs(act_corr("identity", 1.0, 0.3) - 0.3) < 1e-9
    # relu's arc-cosine kernel at rho = 0: E[relu(x) relu(y)] / E[relu^2] = (1/(2 pi)) / (1/2)
    assert abs(act_corr("relu", 1.0, 0.0) - 1 / math.pi) < 1e-4
    # a non-zero mean creates correlation between independent positions: silu's (E silu)^2 / E silu^2
    z = np.random.default_rng(0).standard_normal(2_000_000)
    silu = z / (1 + np.exp(-z))
    assert abs(act_corr("silu", 1.0, 0.0) - silu.mean() ** 2 / (silu ** 2).mean()) < 2e-3
    # sin: E sin(s z)^2 = (1 - exp(-2 s^2)) / 2; E sin(x) sin(y) = exp(-s^2) sinh(rho s^2) for correlated inputs
    for s in (0.5, 1.0, 2.0):
        assert abs(act_rms("sin", s) - math.sqrt((1 - math.exp(-2 * s * s)) / 2)) < 1e-6
        ms = (1 - math.exp(-2 * s * s)) / 2
        assert abs(act_corr("sin", s, 0.5) - math.exp(-s * s) * math.sinh(0.5 * s * s) / ms) < 1e-4


def test_attention_output_scale_and_correlation():
    rms, rho = attend_out(1, 1.0, 2.0, 0.0)
    assert rms == 2.0 and rho == 1.0                       # a single key: the value itself
    rms, rho = attend_out(64, 1.0, 1.0, 1.0)
    assert abs(rms - 1.0) < 1e-9 and abs(rho - 1.0) < 1e-9  # identical values: averaging changes nothing
    rms, rho = attend_out(64, 1.0, 1.0, 0.0)
    assert rms < 0.5 and 0 < rho < 1                        # independent values: shrinks, and correlates


def test_unmasked_attention_averages_every_key():
    # uniform weights (zero scores) over all T keys: RMS 1/sqrt(T), and every query's output is the same
    rms, rho = attend_out(16, 0.0, 1.0, 0.0, mask="none")
    assert abs(rms - 0.25) < 1e-12 and abs(rho - 1.0) < 1e-12
    # with random scores, every query sees the same number of keys, unlike the causal mask
    causal, unmasked = attend_out(16, 1.0, 1.0, 0.0), attend_out(16, 1.0, 1.0, 0.0, mask="none")
    assert unmasked[0] < causal[0]


def model(preset: str, unit_constants: bool):
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 172}
    torch.manual_seed(0)
    return GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}),
                      unit=geometry.unit, seq_len=63 if unit_constants else None)


def test_init_rms_pass_predicts_a_modern_transformer():
    m = model("mup", False)
    tokens = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        _, rec = m(tokens, record=True)
    predicted = m.predicted_rms(64)
    for name in ("W_q", "gate", "act", "attn", "res_attn", "res_mlp", "unembed"):
        for layer, t in enumerate(rec[name]):
            measured = t.pow(2).mean().sqrt().item()
            assert abs(measured / predicted[name][layer] - 1) < 0.12, (name, layer, measured, predicted[name][layer])


def test_unit_scaling_constants_make_every_tensor_unit():
    m = model("unit", True)
    tokens = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        _, rec = m(tokens, record=True)
    for name in ("W_q", "gate", "act", "attn", "W_o", "W_down"):
        for t in rec[name]:
            assert abs(t.pow(2).mean().sqrt().item() - 1) < 0.12, name
