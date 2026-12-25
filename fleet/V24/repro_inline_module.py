"""Reproducer: a module built inside forward (transformers' ACT2FN[...] in Mamba's CPU path) escapes the frontend as
torch.fx's bare NameError, not a FrontendError naming the op. Proposed failing test (tests/test_frontend.py):

def test_module_built_in_forward_is_refused_by_name():
    with pytest.raises(FrontendError, match="SiLU"):
        trace(Inline, lambda m: (torch.randn(2, m.fc.in_features),), (8, 16), {"x": "BF"})
"""
import torch
import torch.nn as nn

from tensor_engine.frontend import trace


class Inline(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        return nn.SiLU()(self.fc(x)).sum()


try:
    trace(Inline, lambda m: (torch.randn(2, m.fc.in_features),), (8, 16), {"x": "BF"})
    print("traced")
except Exception as e:
    print(type(e).__name__, e)
