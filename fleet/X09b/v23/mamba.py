"""Plain-PyTorch Mamba-style selective SSM language model (one residual block), width-parameterised."""
import math

import torch
import torch.nn.functional as F
from torch import nn

VOCAB, N_STATE, K_CONV = 32, 4, 4


class Mamba(nn.Module):
    def __init__(self, width):
        super().__init__()
        di, self.R = 2 * width, width // 4
        self.di = di
        self.in_proj = nn.Linear(width, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, K_CONV, groups=di, padding=K_CONV - 1)
        # x_proj split by rows (dt, B, C): the engine refuses one tensor whose blocks grow differently
        self.x_dt = nn.Linear(di, self.R, bias=False)
        self.x_B = nn.Linear(di, N_STATE, bias=False)
        self.x_C = nn.Linear(di, N_STATE, bias=False)
        self.dt_proj = nn.Linear(self.R, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N_STATE + 1, dtype=torch.float32)).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, width, bias=False)

    def forward(self, u):
        T = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, B, C = self.x_dt(x), self.x_B(x), self.x_C(x)
        dt = F.softplus(self.dt_proj(dt))
        # exp(dt A) with A = -exp(A_log), written so the exponent's sign is visible to the engine
        dA = torch.exp(-(dt.unsqueeze(-1) * torch.exp(self.A_log)))
        dBx = dt.unsqueeze(-1) * B.unsqueeze(-2) * x.unsqueeze(-1)
        h = torch.zeros_like(dBx[:, 0])
        ys = []
        for t in range(T):
            h = dA[:, t] * h + dBx[:, t]
            ys.append((h * C[:, t].unsqueeze(-2)).sum(-1))
        y = torch.stack(ys, dim=1) + self.D * x
        return self.out_proj(y * F.silu(z))


class LM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.norm1, self.norm2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.mamba = Mamba(width)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        x = x + self.mamba(self.norm1(x))
        return self.head(self.norm2(x))
