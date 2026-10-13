"""Dataset-free model specifications for frontend coordinate checks."""
from dataclasses import dataclass
from typing import Callable

import torch

from tensor_engine.model_zoo.hdit import HDiT
from tensor_engine.model_zoo.torch_models import CNN, GPT


@dataclass(frozen=True)
class ProbeSpec:
    build: Callable[[int], torch.nn.Module]
    example: Callable[[torch.nn.Module], tuple]
    layouts: dict


PROBES = {
    "gpt": ProbeSpec(lambda w: GPT(w, n_layer=2, vocab=256, block_size=128, head_dim=16),
                     lambda m: (torch.randint(0, 256, (2, 128)),), {"idx": "BT"}),
    "cnn": ProbeSpec(CNN, lambda m: (torch.randn(2, 3, 32, 32),), {"x": "BCHW"}),
    "hdit": ProbeSpec(HDiT, lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)),
                      {"x": "BCHW", "c_noise": "BF"}),
}
