"""Pairs of bodies computing the same function (or not): the lowered spelling's derived coefficients against the
reference spelling's. Usage: python rules_diff.py [case ...]"""
import sys
import torch
import torch.nn.functional as F
from torch import nn
from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.objectives import CROSS_ENTROPY

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
A = torch.ops.aten


class Net(nn.Module):
    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.inputs = nn.ModuleList(nn.Linear(8, width) for _ in range(body.__code__.co_argcount))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        return self.out(self.body(*(linear(x) for linear in self.inputs)))


def rules(body):
    traced = trace(lambda width: Net(width, body), lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"},
                   objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    flags = (bool(d.issues), bool(d.unsound))
    return {name: tuple(str(getattr(r, c)) for c in COEFFICIENTS) for name, r in parameterize(d, ADAM).items()}, flags


def inplace_detached(a):
    d = a.detach()
    d.mul_(0.0)       # zeroes a's storage: the body is 0 + a*0... the value read below is 0
    return a + 0.0


# (lowered spelling, reference spelling of the SAME function)
PAIRS = {
    "bool_add_is_or": (lambda a, b: a * A.add.Tensor(a > 0, b > 0), lambda a, b: a * torch.logical_or(a > 0, b > 0)),
    "bool_add_or_spelled": (lambda a, b: a * ((a > 0) + (b > 0)), lambda a, b: a * ((a > 0) | (b > 0))),
    "pow0_is_one": (lambda a: a * A.pow.Tensor_Scalar(a, 0), lambda a: a * 1.0),
    "sum_dead": (lambda a: a * A.sum.dim_IntList(a, [-1], True) , lambda a: a * a.sum(-1, keepdim=True)),
    "amax": (lambda a: a - A.amax(a, [-1], True), lambda a: a - a.max(-1, keepdim=True).values),
    "var_c1": (lambda a: a * torch.var(a, -1, keepdim=True), lambda a: a * (((a - a.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True))),
    "elu_inplace": (lambda a: a + F.elu(a, inplace=True), lambda a: 2 * F.elu(a)),
    "hardtanh_inplace": (lambda a: a + A.hardtanh_(a, -0.5, 0.5), lambda a: 2 * a.clamp(-0.5, 0.5)),
    "clamp_inplace": (lambda a: a + A.clamp_(a, -0.5, 0.5), lambda a: 2 * a.clamp(-0.5, 0.5)),
    "detach_alias": (inplace_detached, lambda a: a * 0.0),
    "sign_times": (lambda a: torch.sign(a), lambda a: a / a.abs()),
    "any_gate": (lambda a: a * A.any.dim(a > 0, -1, True), lambda a: a * (torch.relu(a).sum(-1, keepdim=True) > 0)),
    "sum_count": (lambda a: a / A.sum.dim_IntList(a > -100.0, [-1], True), lambda a: a / a.shape[-1]),
    "mean_bool_f": (lambda a: a * A.mean.dim((a > -100.0).float(), [-1], True), lambda a: a * 1.0),
    "exp_of_log_base": (lambda a: A.pow.Scalar(2.0, a), lambda a: torch.exp(a * 0.6931471805599453)),
    "remainder": (lambda a: torch.remainder(a, 1.0), lambda a: a - torch.floor(a)),
    "fmod": (lambda a: torch.fmod(a, 1.0), lambda a: a - torch.trunc(a)),
}
for name in sys.argv[1:] or PAIRS:
    lowered, spelled = PAIRS[name]
    out = []
    for body in (lowered, spelled):
        try:
            out.append(rules(body))
        except Exception as refusal:
            out.append(f"{type(refusal).__name__}: {str(refusal)[:260]}")
    if isinstance(out[0], str):
        print(f"refused {name}: {out[0]}")
    elif isinstance(out[1], str):
        print(f"?       {name}: lowered derives {out[0][1]}, reference refused: {out[1]}")
    elif out[0] == out[1]:
        print(f"same    {name} flags={out[0][1]}")
    else:
        print(f"DIFFER  {name} flags lowered={out[0][1]} reference={out[1][1]}")
        for p in out[0][0]:
            if out[0][0][p] != out[1][0].get(p):
                print(f"   {p}\n     lowered   {out[0][0][p]}\n     reference {out[1][0].get(p)}")
