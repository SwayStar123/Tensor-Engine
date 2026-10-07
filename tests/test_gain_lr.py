"""RMSNorm-gain learning rate: the aligned Adam step and its output-space size."""
import math

import numpy as np
import torch

from tensor_engine import ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP, derive_for, parameterize

from .models import transformer


def _slope(widths, values):
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


def test_engine_gain_learning_rates_follow_the_vector_transform():
    graph = transformer(scale_heads=True, qk_norm=True, glu=True)
    assert str(parameterize(derive_for(graph, SGD), SGD)["ln_attn0"].lr) == "n"
    for optimizer in (ADAM, LION, MUON, SHAMPOO, SOAP, ADAFACTOR):
        assert str(parameterize(derive_for(graph, optimizer), optimizer)["ln_attn0"].lr) == "1"


def test_one_adam_gain_step_has_width_independent_output_rms():
    """The coherent component grows along the loss direction, but that direction is 1/sqrt(n) of output RMS."""
    widths = (64, 128, 256, 512, 1024)
    output_rms, aligned = [], []
    for width in widths:
        rms_samples, aligned_samples = [], []
        for seed in range(4):
            generator = torch.Generator().manual_seed(seed)
            x = torch.randn(width, generator=generator)
            x = x / x.square().mean().sqrt()
            weight = torch.randn(width, width, generator=generator) / math.sqrt(width)
            cotangent = torch.randn(width, generator=generator)
            gain = torch.nn.Parameter(torch.ones(width))
            optimizer = torch.optim.Adam((gain,), lr=1.0, eps=1e-12)

            before = weight @ (gain.detach() * x)
            loss = (weight @ (gain * x)) @ cotangent
            loss.backward()
            optimizer.step()
            change = weight @ (gain.detach() * x) - before

            rms_samples.append(change.square().mean().sqrt().item())
            aligned_samples.append((change @ cotangent / cotangent.norm()).abs().item())
        output_rms.append(float(np.mean(rms_samples)))
        aligned.append(float(np.mean(aligned_samples)))

    assert abs(_slope(widths, output_rms)) < 0.12
    assert 0.38 < _slope(widths, aligned) < 0.62
