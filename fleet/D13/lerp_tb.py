import torch, traceback
from torch import nn
from tensor_engine import MSE, trace
X = torch.randn(32, 8)
class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        return self.head(torch.lerp(torch.zeros_like(h), h, torch.sigmoid(self.gate)))
try:
    trace(Net, lambda m: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
except Exception:
    traceback.print_exc()
