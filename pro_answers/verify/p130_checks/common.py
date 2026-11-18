"""Shared helpers: the demo's Llama (cl-131-demos @686d0e6) with GDN or KDA mixers, the tied GDN -> KDA map."""
import os
import sys

import torch

sys.path.insert(0, os.environ.get("DEMO_TREE", "."))
from experiments.models.llama import Llama  # noqa: E402

WIDTH, DEPTH, VOCAB, SEQ, HEAD_DIM = 64, 2, 32, 32, 16


def model(mixer, seed, dtype=torch.float64, fast=False, seq=SEQ, width=WIDTH, head_dim=HEAD_DIM):
    torch.manual_seed(seed)
    return Llama(width, DEPTH, VOCAB, seq, head_dim=head_dim, mixers=(mixer,), fast=fast).to(dtype)


def tie(gdn, kda, scale=1.0, rest_rows=0.0):
    """Load GDN into KDA at the embedded point: f_up[h*hd + j, h] = scale, f_down[h] = a_proj[h] / scale,
    decay_bias[h*hd + j] = b_h. ``rest_rows``: std of f_down's unused rows (irrelevant while f_up is frozen)."""
    sd = {k: v for k, v in gdn.state_dict().items() if "a_proj" not in k and "decay_bias" not in k}
    kda.load_state_dict(sd, strict=False)
    with torch.no_grad():
        for bg, bk in zip(gdn.blocks, kda.blocks):
            g, k = bg.mixer, bk.mixer
            H, hd = g.heads, g.head_dim
            assert H <= k.f_down.weight.shape[0], "the embedding needs heads <= the bottleneck rank"
            k.f_down.weight.normal_(0, 1).mul_(rest_rows)
            k.f_down.weight[:H] = g.a_proj.weight / scale
            k.f_up.weight.zero_()
            for h in range(H):
                k.f_up.weight[h * hd:(h + 1) * hd, h] = scale
            k.decay_bias.copy_(g.decay_bias.repeat_interleave(hd))
    return kda


def restrict(kda, tie_bias=True, freeze_up=True):
    """The restricted KDA parameterisation: f_up frozen, each head's channel biases one shared coordinate (their
    gradient replaced by the head's sum, so every channel's Adam state and step equal the shared coordinate's)."""
    for b in kda.blocks:
        m = b.mixer
        m.f_up.weight.requires_grad_(not freeze_up)
        if tie_bias:
            H, hd = m.heads, m.head_dim
            m.decay_bias.register_hook(lambda g, H=H, hd=hd: g.view(H, hd).sum(-1, keepdim=True).expand(H, hd).reshape(-1))
    return kda


def batches(seed, n, batch=8, seq=SEQ, vocab=VOCAB):
    """``n`` batches sampled (generator ``seed``) from one fixed random bigram chain (temperature 0.5)."""
    probs = (torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(12345)) / 0.5).softmax(-1)
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.empty(batch, seq + 1, dtype=torch.long)
        x[:, 0] = torch.randint(vocab, (batch,), generator=g)
        for t in range(seq):
            x[:, t + 1] = torch.multinomial(probs[x[:, t]], 1, generator=g).squeeze(-1)
        out.append(x)
    return out


def loss(m, x):
    logits = m(x[:, :-1])
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).double(), x[:, 1:].reshape(-1))
