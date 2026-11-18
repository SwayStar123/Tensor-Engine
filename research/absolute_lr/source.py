"""Synthetic language source with a computable conditional p*: a Zipfian bigram chain mixed with a lag-L copy.

x_0 ~ unigram; for t >= 1, x_t = x_{t-L} with probability PI (t >= L), else x_t ~ B[x_{t-1}]. So
p*(x_t | past) = PI 1[x = x_{t-L}] + (1 - PI) B[x_{t-1}] (t >= L), B[x_{t-1}] before. Online: every draw is fresh.
"""
import numpy as np
import torch

VOCAB, SEQ, LAG, PI = 64, 32, 6, 0.3


class Source:
    def __init__(self, seed: int = 1234):
        rng = np.random.default_rng(seed)
        zipf = 1.0 / np.arange(1, VOCAB + 1) ** 1.1
        zipf /= zipf.sum()
        self.unigram = zipf
        # each row: a Dirichlet draw around a randomly permuted Zipf base, so rows differ in their head tokens
        self.bigram = np.stack([rng.dirichlet(32.0 * zipf[rng.permutation(VOCAB)])
                                for _ in range(VOCAB)])

    def sample(self, n: int, rng: np.random.Generator):
        """(n, SEQ + 1) int64 tokens."""
        x = np.empty((n, SEQ + 1), dtype=np.int64)
        x[:, 0] = rng.choice(VOCAB, size=n, p=self.unigram)
        cum = self.bigram.cumsum(1)
        for t in range(1, SEQ + 1):
            draw = (rng.random(n)[:, None] > cum[x[:, t - 1]]).sum(1).clip(max=VOCAB - 1)
            if t >= LAG:
                copy = rng.random(n) < PI
                draw = np.where(copy, x[:, t - LAG], draw)
            x[:, t] = draw
        return torch.from_numpy(x)

    def conditional(self, x: torch.Tensor):
        """p*(x_{t+1} | x_{<=t}) for t = 0..SEQ-1: (n, SEQ, VOCAB) float64."""
        xs = x.numpy()
        p = self.bigram[xs[:, :SEQ]].copy()
        for t in range(SEQ):
            if t + 1 >= LAG:
                p[:, t] *= 1 - PI
                p[np.arange(len(xs)), t, xs[:, t + 1 - LAG]] += PI
        return torch.from_numpy(p)

    def entropy(self, x: torch.Tensor):
        """Mean -log p*(target) over the batch: the irreducible CE at these draws."""
        p = self.conditional(x)
        tgt = x[:, 1:]
        return float(-torch.log(p.gather(-1, tgt.unsqueeze(-1))).mean())
