"""Adversarial cases for the prototype index-map reader. Each prints the reader's per-node role parts and relations;
`fleet/G18/REPORT.md` states the truth beside each.

    python -m fleet.G18.cases [name-substring]
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from fleet.G18.harness import read

B, T, D = 2, 6, 8
CASES = {}


def case(name, **options):
    def register(fn):
        CASES[name] = (fn, options)
        return fn
    return register


# ----- 1 overlapping storage ------------------------------------------------------------------------------------------
@case("1a as_strided sliding windows (overlap)")
def _(m, x):
    return x.as_strided((B, T - 1, 2, D), (T * D, D, D, 1))


@case("1b as_strided bleeding batch rows into positions")
def _(m, x):        # output row 1 = positions 3..5 of input row 0 then 0..2 of input row 1
    return x.as_strided((B, T, D), (T * D // 2, D, 1))


@case("1c as_strided of a crop reads the base storage outside the operand")
def _(m, x):        # the operand is x[:, 1:]; the result is all of x
    return x[:, 1:].as_strided((B, T, D), (T * D, D, 1), 0)


@case("1d as_strided of an expand (a copy axis read as storage)")
def _(m, x):
    return x[:, :1].expand(B, T, D).as_strided((B, T, D), (T * D, D, 1), 0)


@case("1e unfold then fold back (overlap-add)")
def _(m, x):
    return x.unfold(1, 3, 1).sum(-1)


# ----- 2 in-place views -----------------------------------------------------------------------------------------------
@case("2a slice write into zeros")
def _(m, x):
    y = torch.zeros_like(x)
    y[:, 1:].copy_(x[:, :-1])
    return y * 1.0


@case("2b in-place through a transposed view")
def _(m, x):
    y = torch.zeros_like(x.transpose(0, 1))
    y.transpose(0, 1).copy_(x)
    return y * 1.0


@case("2c in-place op on an operand (mul_)")
def _(m, x):
    y = x * 1.0
    y.mul_(m.w)
    return y + 0.0


@case("2d masked in-place write severs positions")
def _(m, x):
    y = x.clone()
    y[:, 2:].zero_()
    return y * 1.0


@case("2e write through a view reaches the base's other reader")
def _(m, x):
    y = x.clone()
    y.view(B, T * D)[:, :D].copy_(m.w)
    return y + 0.0


# ----- 3 data-dependent gather ----------------------------------------------------------------------------------------
@case("3a gather by argsort of the data")
def _(m, x):
    order = x.sum(-1).argsort(1)
    return torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, D))


@case("3b gather whose recorded index is the identity (sorted example)", x="sorted")
def _(m, x):
    order = x.sum(-1).argsort(1)
    return torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, D))


@case("3c per-row index: batch rows gather different positions")
def _(m, x):
    return torch.gather(x, 1, m.idx.unsqueeze(-1).expand(-1, -1, D))


@case("3d batch gather by data (hard negatives across the batch)")
def _(m, x):
    return x[x.sum((1, 2)).argsort()]


@case("3e topk over positions")
def _(m, x):
    return x.topk(2, dim=1).values


# ----- 4 masked_fill supports -----------------------------------------------------------------------------------------
@case("4a causal masked_fill on a T x T score")
def _(m, x):
    s = x @ x.transpose(1, 2)
    return s.masked_fill(m.causal, float("-inf")).softmax(-1) @ x


@case("4b multiplicative float mask that zeroes positions 3..")
def _(m, x):
    return x * m.keep


@case("4c additive -inf float mask (a buffer) on a score")
def _(m, x):
    s = x @ x.transpose(1, 2)
    return (s + m.additive).softmax(-1) @ x


@case("4d masked_fill that kills one whole batch row")
def _(m, x):
    return x.masked_fill(m.rowmask, 0.0)


@case("4e saturating pointwise op (hardtanh): no support at the probe point")
def _(m, x):
    return F.hardtanh(x)


@case("4f clamp(max=1)")
def _(m, x):
    return torch.clamp(x, max=1.0)


@case("4g sign")
def _(m, x):
    return torch.sign(x) * m.w


# ----- 5 causal crops -------------------------------------------------------------------------------------------------
@case("5a shift: pad left, crop right")
def _(m, x):
    return F.pad(x, (0, 0, 1, 0))[:, :-1]


@case("5b causal conv: pad k-1 then crop")
def _(m, x):
    y = F.conv1d(x.transpose(1, 2), m.kernel, padding=2)[..., :-2]
    return y.transpose(1, 2)


@case("5c cumsum then last position")
def _(m, x):
    return x.cumsum(1)[:, -1:]


@case("5d crop to the feature extent (T == F coincidence)", shape=(2, 8, 8))
def _(m, x):
    return x[:, :x.shape[2]]


@case("5e tril on a T x T score")
def _(m, x):
    return torch.tril(x @ x.transpose(1, 2))


# ----- 6 fused projections, blocks growing at different rates ---------------------------------------------------------
@case("6a fused [D | 4] projection, split")
def _(m, x):
    a, b = F.linear(x, m.fused).split([D, 4], dim=-1)
    return a.sum(-1, keepdim=True) * b


@case("6b fused [D | D] projection, chunk (blocks coincide in size)")
def _(m, x):
    a, b = F.linear(x, m.fused2).chunk(2, dim=-1)
    return a * b


@case("6c fused heads x head_dim regroup, heads fixed")
def _(m, x):
    return F.linear(x, m.fused2).reshape(B, T, 2, D).transpose(1, 2)


@case("6d fused block read by an index tensor")
def _(m, x):
    return F.linear(x, m.fused)[..., m.cols]


@case("6e cat of two blocks then reshape across the seam")
def _(m, x):
    return torch.cat([x, x[..., :4]], -1).reshape(B, T, 3, 4)


@case("5f crop to the feature extent, T != F", shape=(2, 10, 8))
def _(m, x):
    return x[:, :x.shape[2]]


@case("6f fused [D | 4] regrouped across the seam into groups of 4")
def _(m, x):
    return F.linear(x, m.fused).reshape(B, T, -1, 4)


# ----- 7 batch-axis slicing and concat --------------------------------------------------------------------------------
@case("7a batch crop")
def _(m, x):
    return x[:1]


@case("7b batch concat with its flip")
def _(m, x):
    return torch.cat([x, x.flip(0)], 0)


@case("7c batch concat with a stored tensor")
def _(m, x):
    return torch.cat([x, m.extra], 0)


@case("7d batch roll (in-batch pairing)")
def _(m, x):
    return x * torch.roll(x, 1, 0)


@case("7e batch statistic (centre over the batch)")
def _(m, x):
    return x - x.mean(0, keepdim=True)


@case("7f batch folded into positions and back")
def _(m, x):
    return x.reshape(1, B * T, D).reshape(B, T, D)


@case("7g batch select then stack over a new axis")
def _(m, x):
    return torch.stack([x[0], x[1]], 1)


@case("7h batch of one", shape=(1, 6, 8))
def _(m, x):
    return x * 2.0


@case("7i B == T: transpose batch and positions", shape=(6, 6, 8))
def _(m, x):
    return x.transpose(0, 1) + x


@case("7j flattened (B*T) rows selected by an index, unflattened")
def _(m, x):
    return x.reshape(B * T, D)[m.rows].reshape(B, T, D)


# ----- 8 broadcasting with size-1 dims --------------------------------------------------------------------------------
@case("8a keepdim mean broadcast back over positions")
def _(m, x):
    return x.mean(1, keepdim=True).expand(B, T, D)


@case("8b stored (1, T, D) table broadcast against (B, 1, D)")
def _(m, x):
    return x[:, :1] + m.table


@case("8c outer broadcast makes a T x T pair from two unit axes")
def _(m, x):
    return x.unsqueeze(2) - x.unsqueeze(1)


@case("8d trailing alignment by coincidence: (B,T,F) + (B,1) with T == B", shape=(6, 6, 8))
def _(m, x):
    return x.sum(-1) + x.sum((1, 2)).unsqueeze(-1)


@case("8e size-1 feature axis broadcast against features")
def _(m, x):
    return x.sum(-1, keepdim=True) + m.w


# ----- 9 negative strides / flip --------------------------------------------------------------------------------------
@case("9a flip positions")
def _(m, x):
    return x.flip(1)


@case("9b flip then strided crop")
def _(m, x):
    return x.flip(1)[:, ::2]


@case("9c palindrome: x + flip(x)")
def _(m, x):
    return x + x.flip(1)


@case("9d flip batch and positions together")
def _(m, x):
    return x.flip(0, 1)


@case("9e reversed index gather")
def _(m, x):
    return x[:, torch.arange(T - 1, -1, -1)]


@case("9f flip of a flattened (B*T) axis, unflattened")
def _(m, x):
    return x.reshape(B * T, D).flip(0).reshape(B, T, D)


def state(shape):
    b, t, d = shape
    torch.manual_seed(3)
    keep = torch.ones(1, t, 1)
    keep[:, 3:] = 0.0
    rowmask = torch.zeros(b, 1, 1, dtype=torch.bool)
    rowmask[0] = True
    return {"w": torch.randn(d), "idx": torch.stack([torch.randperm(t) for _ in range(b)]),
            "causal": torch.triu(torch.ones(t, t, dtype=torch.bool), 1), "keep": keep,
            "additive": torch.triu(torch.full((t, t), float("-inf")), 1), "rowmask": rowmask,
            "kernel": torch.randn(d, d, 3), "fused": torch.randn(d + 4, d), "fused2": torch.randn(2 * d, d),
            "cols": torch.tensor([0, d, 1, d + 1]), "extra": torch.randn(3, t, d), "table": torch.randn(1, t, d),
            "rows": torch.arange(b * t).roll(t)}


def run(name: str) -> list:
    fn, options = CASES[name]
    shape = options.get("shape", (B, T, D))
    x = None
    if options.get("x") == "sorted":
        torch.manual_seed(7)
        x = torch.randn(*shape).abs() * torch.arange(1, shape[1] + 1).view(1, -1, 1)
    return read(fn, shape, state(shape), x)


if __name__ == "__main__":
    for name in CASES:
        if len(sys.argv) > 1 and not any(arg in name for arg in sys.argv[1:]):
            continue
        print(f"== {name}")
        try:
            run(name)
        except Exception as error:
            print(f"    READER RAISED {type(error).__name__}: {str(error)[:300]}")
