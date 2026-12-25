"""Source-located traces: every traced op names the user's ``file:line (function)`` making it, and a refusal raised
while lowering it names that line too."""
import os

import pytest
import torch
from torch import nn

from tensor_engine import MSE, FrontendError, trace

X = torch.randn(32, 8)
HERE = os.path.relpath(__file__).replace(os.sep, "/")       # as `sites.text` names this file


def _line(offset: int) -> str:
    return f"{HERE}:{Prefix.forward.__code__.co_firstlineno + offset} (forward)"


class Prefix(nn.Module):
    def __init__(self, width, prefix=False):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.prefix = prefix

    def forward(self, x):
        z = torch.tanh(self.fc(x))
        if self.prefix:
            z = torch.cumsum(z, -1)
        return self.head(z)


def test_every_traced_op_names_the_line_making_it():
    graph = trace(Prefix, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE).graph
    assert graph.sites == {"fc.weight": _line(1), "tanh": _line(1), "head.weight": _line(4)}
    assert graph.site("head.weight") == f" (at {_line(4)})"


def test_a_refusal_names_the_line_of_the_refused_op():
    with pytest.raises(FrontendError, match="cumsum along the growing feature dim") as refused:
        trace(lambda width: Prefix(width, prefix=True), lambda model: (X,), widths=(4, 8), layouts={"x": "BF"},
              objective=MSE)
    assert str(refused.value).endswith(f"(at {_line(3)})")


def test_a_file_with_no_relative_path_is_named_absolute(monkeypatch):
    """Where the working directory has no relative path to the file (Windows: another drive), the site names the
    file's absolute path and tracing goes on."""
    def no_relative(path, start=None):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")
    monkeypatch.setattr(os.path, "relpath", no_relative)
    graph = trace(Prefix, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE).graph
    absolute = os.path.abspath(__file__).replace(os.sep, "/")
    assert graph.sites["head.weight"] == f"{absolute}:{Prefix.forward.__code__.co_firstlineno + 4} (forward)"
