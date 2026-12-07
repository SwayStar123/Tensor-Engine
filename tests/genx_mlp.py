"""The GenX MLP of the LR-transfer proofs (`Programs/General/X/MlpDefs.lean`) as a torch twin."""
import torch

from tensor_engine import torch_ops

D = torch.float64


def draws(n, seed):
    """U, W, v, all N(0, 1)."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def output(U, W, v, n, act):
    """f = <v, act(W act(U (1, 0)) / sqrt n)>_n."""
    h2 = torch_ops.act(U @ torch.tensor([1.0, 0.0], dtype=D), act) @ W.T / n ** 0.5
    return (v * torch_ops.act(h2, act)).sum() / n
