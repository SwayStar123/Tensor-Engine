"""Repro: classifier-free-guidance label dropout (DiT's LabelEmbedder.token_drop): in training each label is replaced
by a null class with probability p, drawn with torch.rand. Expected: traces (a random relabeling of ids before an
embedding); observed: FrontendError (unsupported op rand)."""
import torch
import torch.nn as nn

from tensor_engine import trace

CLASSES, DROP = 10, 0.1


class Repro(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.table = nn.Embedding(CLASSES + 1, width)
        self.out = nn.Linear(width, 4)

    def forward(self, y):
        y = torch.where(torch.rand(y.shape[0]) < DROP, CLASSES, y)
        return self.out(self.table(y))


trace(Repro, lambda _m: (torch.randint(0, CLASSES, (2,)),), (32, 64), {"y": "B"})
print("TRACED")
