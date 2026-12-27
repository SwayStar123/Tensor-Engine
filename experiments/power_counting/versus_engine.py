"""The disagreement test: the calculus's exponents against the shipped engine's on paired models.

Run with an interpreter that has torch and tensor_engine: python versus_engine.py [case-prefix ...] [adam|sgd].
Both tools give exponents of n for each parameter's init entry scale, Adam lr and eps, SGD lr. The engine's table is
mapped to the multiplier-free convention the calculus uses: init = multiplier + init std, Adam lr = multiplier + lr,
Adam eps = eps - multiplier, SGD lr = 2 multiplier + lr (a multiplier m on W rescales its gradient by m).
Conventions held equal: the engine traces widths 4, 8 (16) with a batch of 4 (fixed: no exponent), the
calculus one example; the square loss's reduction over the outputs is the same in both (``Case.reduce``, the
engine's ``Objective`` features field); a zero bias is a leaf without an init part (``init=False``) and a torch bias
set to zero (the engine's ``zero_init``); a drawn bias is a Gaussian leaf and torch's default init. ``rates``:
hidden width i is n**rates[i], traced by the engine as one width axis (sizes width**rate) or, with ``axes``, one
axis per hidden layer read on the ray. In the table "~" marks an engine envelope evaluated on the ray, "zero" a
zero init. The transformer block is ``models.block`` (one query position over a few key positions) against the same
block in torch (every position a query); its row "scale" compares the attention scale the calculus derives with the
one the torch model is written with (a constant of that model, not an engine output). A residual stack is
``models.stack`` against x + F(x) per torch block, traced along width and depth and read on the ray L = n^rho; the
calculus's residual multiplier m is folded into the branch's last weight (the engine's convention, no multiplier);
"stack-norm" puts x / rms(x) times a gain in front of the two-weight block. A deep transformer (run by name) is a
``models.SLOW`` model against the torch block repeated as the stack repeats its block, its m folded into Wo and W2,
read out at every position and pooled by data weights c (an input of the torch model).

Premises: per premise family the engine states (a per-op premise's family, else its name), the parameter rows whose
rule states it (`Rule.assumes`) and, of those, the rows whose first-step change the calculus proves: ``check``'s
onset for the parameter and every site of its change proved, none on a loss signal. No premise is discharged by
that: the engine's premises also cover later steps and other axes, and it charges every coefficient of a derivation
with all the derivation's premises (`verification.statuses`); the calculus proves the first step only, along the
width or a ray, on grounds of its own, counted beside with the premises among them (a case's other premises: the
notes)."""
import collections
import sys
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction as Q

import torch
from torch import nn

import models
from balance import check, derive
from calculus import PREMISES, Undecided
from models import ACTS, OPTS
from tensor_engine import ADAM, SGD, Envelope, Objective, Undetermined, derive_for, parameterize, trace

TORCH_ACTS = {"relu": torch.relu, "tanh": torch.tanh, "z**2": lambda z: z ** 2, "z*z": lambda z: z * z,
              "|z|**2": lambda z: z.abs() ** 2}
ENGINE_OPTS = {"adam": ADAM, "sgd": SGD}
IN = 8
BLOCK = {"embed.weight": "E", "n1.g": "g1", "n2.g": "g2", "wq.weight": "Wq", "wk.weight": "Wk", "wv.weight": "Wv",
         "wo.weight": "Wo", "w1.weight": "W1", "w2.weight": "W2", "head.weight": "w"}   # torch name: models.block's
SCALE = -1                          # the torch block's attention logits are (q . k) width**SCALE
STACK = {"inp.weight": "U", "head.weight": "w", "blocks.0.fc1.weight": "W", "blocks.0.fc2.weight": "V",
         "blocks.0.norm.g": "g"}
DEEP = {"inp.weight": "E", "head.weight": "w"} | {f"blocks.0.{name}": calc for name, calc in BLOCK.items()
                                                  if name not in ("embed.weight", "head.weight")}


@dataclass(frozen=True)
class Case:
    """A model given to both tools; ``rates[i]``: hidden width i is n**rates[i]."""
    name: str
    act: str = "relu"
    depth: int = 3                  # linear layers, the readout included
    bias: str | None = None         # None, "drawn" (torch's default init) or "zero"
    classes: bool = False           # a readout with n outputs (else one)
    arch: str = "mlp"               # "mlp", "branch" (two parallel hidden layers summed), "skip" (z + W3 act(W2 z)),
                                    # "block" (a pre-norm transformer block), "stack" (a residual stack) or
                                    # "transformer" (``models.SLOW[name]``: blocks along depth, a pooled readout)
    blocks: int = 0                 # a residual stack's weights per block: x + W relu(x) or x + V relu(W x)
    normed: bool = False            # the block reads x / rms(x) times a gain
    rho: str = "1"                  # a residual stack's or transformer's depth L = n^rho
    rates: tuple = ()
    axes: bool = False              # the engine traces one width axis per hidden layer, read on the ray ``rates``
    reduce: str = "sum"             # the square loss's reduction over the outputs: "sum" or "mean"

    @property
    def hidden(self):
        return self.rates or (1,) * (self.depth - 1)


def layers(case):
    """(name, input index, output index) of every linear layer; index 0 is the input, -1 the readout's output."""
    h = case.hidden
    if case.arch == "branch":
        return [("fc1", 0, 1), ("fc2", 1, 2), ("fc3", 1, 2), ("head", 2, -1)]
    if case.arch == "skip":
        return [("fc1", 0, 1), ("fc2", 1, 2), ("fc3", 2, 1), ("head", 1, -1)]
    return [(f"fc{i + 1}", i, i + 1) for i in range(len(h))] + [("head", len(h), -1)]


class Gain(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.g = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return nn.functional.rms_norm(x, (x.shape[-1],), self.g)


class Block(nn.Module):
    """x + attention(norm x), then x + MLP(norm x); one head as wide as the model. ``ends``: on an embedding, read
    out; else the stream in and out."""

    def __init__(self, width, ends=True):
        super().__init__()
        self.width, self.ends = width, ends
        if ends:
            self.embed, self.head = nn.Linear(IN, width, bias=False), nn.Linear(width, 1, bias=False)
        self.wq, self.wk, self.wv, self.wo, self.w1, self.w2 = (nn.Linear(width, width, bias=False) for _ in range(6))
        self.n1, self.n2 = Gain(width), Gain(width)

    def forward(self, x):
        x = self.embed(x) if self.ends else x
        h = self.n1(x)
        p = torch.softmax(self.wq(h) @ self.wk(h).transpose(-1, -2) * self.width ** SCALE, -1)
        x = x + self.wo(p @ self.wv(h))
        x = x + self.w2(torch.relu(self.w1(self.n2(x))))
        return self.head(x) if self.ends else x


class Residual(nn.Module):
    """x + W relu(h) or, with two weights, x + V relu(W h); h is x or, ``normed``, x / rms(x) times a gain."""

    def __init__(self, width, two, normed):
        super().__init__()
        self.fc1 = nn.Linear(width, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False) if two else None
        self.norm = Gain(width) if normed else None

    def forward(self, x):
        h = self.norm(x) if self.norm else x
        return x + (self.fc2(torch.relu(self.fc1(h))) if self.fc2 else self.fc1(torch.relu(h)))


class Stack(nn.Module):
    """``depth`` blocks ``block()`` between an input layer and a readout."""

    def __init__(self, width, depth, block):
        super().__init__()
        self.inp, self.head = nn.Linear(IN, width, bias=False), nn.Linear(width, 1, bias=False)
        self.blocks = nn.Sequential(*(block() for _ in range(depth)))

    def forward(self, x):
        return self.head(self.blocks(self.inp(x)))


class Pooled(Stack):
    """The readout at every position, summed over the positions with weights c."""

    def forward(self, x, c):
        return (super().forward(x) * c).sum(-2)


def torch_build(case):
    if case.arch == "block":
        return Block
    if case.arch == "stack":
        return lambda width, depth: Stack(width, depth, lambda: Residual(width, case.blocks == 2, case.normed))
    if case.arch == "transformer":
        return lambda width, depth: Pooled(width, depth, lambda: Block(width, ends=False))
    act = TORCH_ACTS[case.act]

    class Net(nn.Module):
        def __init__(self, sizes):
            super().__init__()
            size = lambda i: IN if i == 0 else (sizes[-1] if case.classes else 1) if i == -1 else sizes[i - 1]
            for name, a, b in layers(case):
                setattr(self, name, nn.Linear(size(a), size(b), bias=case.bias is not None))
                if case.bias == "zero":
                    nn.init.zeros_(getattr(self, name).bias)

        def forward(self, x):
            if case.arch == "branch":
                h = act(self.fc1(x))
                return self.head(act(self.fc2(h)) + act(self.fc3(h)))
            if case.arch == "skip":
                z = self.fc1(x)
                return self.head(act(z + self.fc3(act(self.fc2(z)))))
            for name, *_ in layers(case)[:-1]:
                x = act(getattr(self, name)(x))
            return self.head(x)

    if case.axes:
        return lambda **w: Net([w[f"width_{i}"] for i in range(len(case.hidden))])
    return lambda width: Net([width ** r for r in case.hidden])


def calc_model(case):
    """The same network in the calculus: one example, square loss summed or averaged over the outputs."""
    act = ACTS[case.act]
    axis = lambda i: "d" if i == 0 else "c" if i == -1 else f"h{i}"

    def model(E):
        def linear(name, a, b, h):
            out = (axis(b),) if b != -1 or case.classes else ()
            z = E.mul(E.param(f"{name}.weight", out + (axis(a),)), h, (axis(a),), name)
            if case.bias:
                z = E.add(z, E.param(f"{name}.bias", out, init=case.bias != "zero"), f"{name} + bias")
            return z

        if case.arch == "branch":
            h = act(E, linear("fc1", 0, 1, E.data(("d",))))
            f = linear("head", 2, -1, E.add(act(E, linear("fc2", 1, 2, h)), act(E, linear("fc3", 1, 2, h)), "branches"))
        elif case.arch == "skip":
            z = linear("fc1", 0, 1, E.data(("d",)))
            f = linear("head", 1, -1, act(E, E.add(z, linear("fc3", 2, 1, act(E, linear("fc2", 1, 2, z))), "skip")))
        else:
            h = E.data(("d",))
            for name, a, b in layers(case)[:-1]:
                h = act(E, linear(name, a, b, h))
            f = linear("head", len(case.hidden), -1, h)
        f = E.own(f, "output")
        loss = E.hom(E.add(f, E.data(f.axes), "f - y"), 2, "abs", "square loss")
        if not f.axes:
            return loss
        weight = E.one(f.axes, size=-E.dims["c"] if case.reduce == "mean" else 0)
        return E.mul(loss, weight, f.axes, case.reduce)

    return model


def calc_dims(case):
    dims = {"d": 0, **{f"h{i + 1}": r for i, r in enumerate(case.hidden)}}
    return dims | ({"c": case.hidden[-1 if case.arch == "mlp" else 0]} if case.classes else {})


def exponent(m, rates, shift):
    """An engine coefficient's exponent on the ray, plus ``shift``."""
    if m is None:
        return "zero"
    if isinstance(m, Undetermined):
        return "undet"
    return f"{m.at(rates) + shift}" + "~" * isinstance(m, Envelope)


def families(stated):
    return {s.family or s.name for s in stated}


def engine(case, opt, traced):
    """Per parameter: (init, lr, eps) exponents of n in the multiplier-free convention, the multiplier's and its
    rule's premise families; and the derivation's own premise families."""
    rates = {f"width_{i}": Q(r) for i, r in enumerate(case.hidden)} if case.axes else {"width": Q(1)}
    rates |= {"depth": Q(case.rho)} if case.arch in ("stack", "transformer") else {}
    out, d = {}, derive_for(traced.graph, ENGINE_OPTS[opt])
    for name, rule in parameterize(d, ENGINE_OPTS[opt]).items():
        m = rule.multiplier.at(rates)
        lr = exponent(rule.lr, rates, m * (1 if opt == "adam" else 2))
        eps = exponent(rule.eps, rates, -m) if opt == "adam" else "-"
        out[name] = (exponent(rule.init_std, rates, m), lr, eps, m, families(rule.assumes))
    return out, families(d.stated)


def calculus(case, opt):
    """(state, free, report) of the calculus, the report an exception where ``check`` raised; or the exception
    ``derive`` raised."""
    model, dims = models.CASES["block"] if case.arch == "block" else (calc_model(case), calc_dims(case))
    if case.arch == "stack":
        model, dims = models.stack(case.blocks == 2, normed=case.normed), models.ray(case.rho)
    if case.arch == "transformer":
        model, dims = models.SLOW[case.name]
    try:
        state, _, free = derive(model, OPTS[opt], dims)
    except (Undecided, ValueError) as error:
        return error
    try:
        report = check(model, OPTS[opt], dims, state)
    except Undecided as error:
        report = error
    lasts = {"stack": ("V",) if case.blocks == 2 else ("W",), "transformer": ("Wo", "W2")}.get(case.arch, ())
    for last in lasts:                                              # m on each branch's last weight: its own scale
        m = state["m"]
        state = state | {f"init:{last}": state[f"init:{last}"] + m, f"lr:{last}": state[f"lr:{last}"] + m * (
            1 if opt == "adam" else 2)} | ({f"eps:{last}": state[f"eps:{last}"] - m} if opt == "adam" else {})
    return state, free, report


CASES = [
    *(Case(f"mlp{k}-relu", depth=k) for k in (2, 3, 4, 5)),
    *(Case(f"mlp3-{act}", act=act) for act in ("tanh", "z**2", "z*z", "|z|**2")),
    Case("bias-drawn", bias="drawn"),
    Case("bias-zero", bias="zero"),
    Case("widths-1,2", rates=(1, 2)),
    Case("widths-1,2-axes", rates=(1, 2), axes=True),
    Case("widths-2,1", rates=(2, 1)),
    Case("widths-2,1-axes", rates=(2, 1), axes=True),
    Case("widths-2,1-tanh", act="tanh", rates=(2, 1)),
    Case("classes-n", classes=True),
    Case("classes-n-mean", classes=True, reduce="mean"),
    Case("branch", arch="branch"),
    Case("skip", arch="skip"),
    Case("block", arch="block"),
    *(Case(f"stack{k}-L=n^{rho}", arch="stack", blocks=k, rho=rho) for k in (1, 2) for rho in ("1/2", "1")),
    *(Case(f"stack-norm-L=n^{rho}", arch="stack", blocks=2, normed=True, rho=rho) for rho in ("1/2", "1")),
]
SLOW = [Case(f"transformer L=n^{rho}", arch="transformer", rho=rho) for rho in ("1/2", "1")]     # run by name


def run(case, opts):
    block, deep = case.arch in ("block", "transformer"), case.arch == "transformer"
    x, alias = torch.randn(4, 6, IN) if block else torch.randn(4, IN), BLOCK if block else {}
    inputs, layouts = (x,), {"x": "BTF" if block else "BF"}
    if deep:                                                        # the pooling weights c: one per position
        inputs, layouts = (x, torch.randn(4, 6, 1)), layouts | {"c": "BTF"}
    widths = dict(widths=None, axes={f"width_{i}": (4, 8) for i in range(len(case.hidden))}) if case.axes else dict(
        widths=(4, 8))
    if case.arch in ("stack", "transformer"):
        alias, widths = DEEP if deep else STACK, dict(widths=None, axes={"width": (4, 8), "depth": (1, 2)})
    rows, notes = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        objective = Objective("mse", case.reduce, "mean", "mean")
        traced = trace(torch_build(case), lambda model: inputs, layouts=layouts, objective=objective, **widths)
        for opt in opts:
            start = time.time()
            got = calculus(case, opt)
            seconds = time.time() - start
            eng, wide = engine(case, opt, traced)
            rest = sorted(wide.difference(*(stated for *_, stated in eng.values())))
            notes.append(f"{case.name} {opt}: engine premises no row's rule states {rest or 'none'}")
            if isinstance(got, Exception):
                notes.append(f"{case.name} {opt}: derive raised {type(got).__name__}: {got}")
                state, free, report = {}, {}, None
            else:
                state, free, report = got
                notes += [f"{case.name} {opt}: free {v}: {s}" for v, s in free.items()]
            if isinstance(report, Exception):
                notes.append(f"{case.name} {opt}: check raised {type(report).__name__}: {report} (nothing proved)")
                report = None
            elif report:
                notes.append(f"{case.name} {opt}: calculus {seconds:.0f}s, stable {report['stable']}, "
                             f"kept {all(report['kept'].values())}, onset {all(report['onset'].values())}, "
                             f"balanced {all(report['balanced'].values())}, free {sorted(free) or 'none'}, "
                             f"premises {report['premises'] or 'none'}")
            cells = lambda mine: (str(state.get(f"init:{mine}", "zero" if state else "?")),
                                  str(state.get(f"lr:{mine}", "?")),
                                  str(state.get(f"eps:{mine}", "?")) if opt == "adam" else "-")
            for name, (init, lr, eps, m, stated) in eng.items():
                mine = alias.get(name, name)
                sites = [(why, proved) for why, term, _, _, proved in (report or {}).get("sites", ()) if term == mine]
                first = report["onset"][mine] and all(proved and "signal" not in proved for _, proved in sites) \
                    if sites and mine in report["onset"] else None      # None: no verdict on its first step
                grounds = set().union(*(proved for _, proved in sites if proved))
                unproved = [why for why, proved in sites if not proved]
                rows.append((case.name, opt, name, cells(mine), (init, lr, eps), m, unproved, (stated, first, grounds)))
            if block:
                rows.append((case.name, opt, "scale", (str(state.get("scale", "?")), "-", "-"), (str(SCALE), "-", "-"),
                             0, [], None))
            lone = sorted({v[2:] for v in state if v.startswith("d:")} - {alias.get(name, name) for name in eng})
            absent = ("none", "none", "none" if opt == "adam" else "-")      # the engine has no such parameter
            rows += [(case.name, opt, name, cells(name), absent, "-", [], None) for name in lone]
    return rows, notes


def main():
    torch.set_num_threads(1)
    opts = [o for o in ENGINE_OPTS if o in sys.argv[1:]] or list(ENGINE_OPTS)
    prefixes = [a for a in sys.argv[1:] if a not in OPTS]
    picked = [c for c in CASES if not prefixes or any(c.name.startswith(p) for p in prefixes)]
    picked += [c for c in SLOW if any(c.name.startswith(p) for p in prefixes)]
    print(f"{'case':16} {'opt':4} {'param':12} {'init calc/eng':14} {'lr calc/eng':14} {'eps calc/eng':14} "
          f"{'mult':4} verdict")
    disagreements, notes, paired = [], [], []
    for case in picked:
        rows, more = run(case, opts)
        notes += more
        for name, opt, param, mine, theirs, m, unproved, pair in rows:
            if pair:
                paired.append(pair)
            cells = [f"{a}/{b}" if a == b.rstrip("~") else f"{a}/{b} !=" for a, b in zip(mine, theirs)]
            agree = all(not c.endswith("!=") for c in cells)
            if not agree:
                disagreements.append((name, opt, param, mine, theirs))
            verdict = ("agree" if agree else "DISAGREE") + (f"; calc upper bound only at {unproved}" * bool(unproved))
            if pair and pair[1] is not True and not unproved:
                verdict += "; calc: no first-step proof"
            print(f"{name:16} {opt:4} {param:12} {cells[0]:14} {cells[1]:14} {cells[2]:14} {str(m):4} {verdict}")
        sys.stdout.flush()
    print("\nnotes:")
    for note in notes:
        print(" ", note)
    print("\ndisagreements:")
    for d in disagreements:
        print(" ", *d)
    print("\npremises (engine premise family: rows whose rule states it; of those, first-step change proved):")
    stating = collections.Counter(family for stated, _, _ in paired for family in stated)
    proving = collections.Counter(family for stated, first, _ in paired if first for family in stated)
    for family in sorted(stating, key=lambda family: (-stating[family], family)):
        print(f"  {family}: {stating[family]} rows, {proving[family]} proved")
    firsts = collections.Counter(first for _, first, _ in paired)
    used = collections.Counter(ground for _, first, grounds in paired if first for ground in grounds)
    print(f"\ncalculus: {len(paired)} parameter rows; first-step change proved on {firsts[True]}, an upper bound "
          f"only on {firsts[False]}, no verdict on {firsts[None]}")
    print(f"  grounds of the proved rows, by rows: {dict(sorted(used.items(), key=lambda item: (-item[1], item[0])))}")
    print(f"  premises among those grounds: {sorted(used.keys() & PREMISES.keys())}; per case: the notes above")


if __name__ == "__main__":
    main()
