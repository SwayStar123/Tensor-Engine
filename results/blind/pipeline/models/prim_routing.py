"""Two small next-token models isolating routing and softmax-over-features. Each embeds 256 token ids into width n
(`tok`) and ends in an untied output layer `out` to 256 logits. ProbeMoE: a mixture of 4 experts with top-2 routing:
router probabilities p = softmax(router(x)) over the 4 experts; every expert e computes w_down[e] silu(w_up[e] x)
(hidden width n); per position the 2 experts with the largest p are kept and their outputs summed with weights
p_e / (sum of the 2 kept p). ProbeGroupSoftmax: a hidden width-n layer `a`, its channels split into n/8 groups of 8 and
a softmax taken within each group, then a hidden width-n layer `b`."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
EXPERTS, TOP = 4, 2       # experts and experts kept per position (fixed)
GROUP = 8                 # entries per softmax group (fixed)


def grouped_linear(x, weight, batched: bool = False):
    """A stack of independent matrices weight (G, out, in): y[..., g, :] = weight[g] @ x[..., :] (every member reads the
    same x) or, with ``batched``, weight[g] @ x[..., g, :] (each member reads its own input). Output (..., G, out)."""
    if batched:
        return torch.einsum("...gi,goi->...go", x, weight)
    return torch.einsum("...i,goi->...go", x, weight)


def route(scores, values, k: int):
    """Top-k routing: per position the k experts with the largest scores, weighted by their scores divided by the sum
    of the k kept scores; the weighted sum of their values. scores (..., N), values (..., N, d) -> (..., d)."""
    lead = scores.dim() - 1
    index = scores.detach().topk(k, dim=-1).indices                            # (..., k)
    weights = scores.gather(-1, index)
    weights = weights / weights.sum(-1, keepdim=True)
    chosen = values.gather(lead, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))   # (..., k, d)
    return (weights.unsqueeze(-1) * chosen).sum(lead)


class ProbeMoE(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.router = nn.Linear(width, EXPERTS, bias=False)
        self.w_up = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        probs = torch.softmax(self.router(x), dim=-1)                   # [t1]
        hidden = F.silu(grouped_linear(x, self.w_up))                   # [t2]
        values = grouped_linear(hidden, self.w_down, batched=True)      # [t3]
        y = route(probs, values, TOP)                                   # [t4]
        return self.out(y)


class ProbeGroupSoftmax(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.groups = width // GROUP
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                                       # [t1]
        s = h.view(B, T, self.groups, GROUP).softmax(dim=-1)            # [t2]
        return self.out(self.b(s.reshape(B, T, -1)))
