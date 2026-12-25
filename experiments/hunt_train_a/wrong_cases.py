"""The hunt's WRONG cases, each a minimal model traced through the public API with the verified core, the
coefficients the engine gives, and an independent measurement of the quantity the coefficient sizes.
    python experiments/hunt_train_a/wrong_cases.py [case ...]"""
import math
import sys
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, LION, SGD, TrainingScale, core, derive_for, parameterize, read_optimizer, trace
from tensor_engine.objectives import CROSS_ENTROPY

warnings.simplefilter("ignore")
COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay")
WIDTHS = (8, 16, 32, 64, 128, 256, 512)


def rules(build, optimizer=ADAM, example=lambda m: (torch.randn(3, 5, 8),), layouts=None, training=None, pick=COEFFICIENTS):
    """(traced, {parameter: coefficients}) of ``build`` under ``optimizer``; refuses a flagged derivation."""
    assert core.available()
    traced = trace(build, example, (8, 16), layouts or {"x": "BTF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, optimizer)
    assert not d.issues and not d.unsound, (d.issues, d.unsound)
    kw = {} if training is None else {"training": training}
    return traced, {name: tuple(str(getattr(r, c)) for c in pick) for name, r in parameterize(d, optimizer, **kw).items()}


def show(title, table):
    print(title)
    for name, row in table.items():
        print(f"    {name}: {row}")


def slope(xs, ys):
    """Least-squares slope of log y on log x."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def gradient_rms(model, x, parameter, seeds=8, target=None):
    """RMS of ``parameter``'s gradient of the mean cross-entropy at fresh inputs."""
    total = 0.0
    for seed in range(seeds):
        torch.manual_seed(seed)
        inputs = x()
        logits = model(inputs)
        y = torch.randint(0, logits.shape[-1], logits.shape[:-1]) if target is None else target(inputs)
        model.zero_grad()
        F.cross_entropy(logits.flatten(0, -2), y.flatten()).backward()
        total += dict(model.named_parameters())[parameter].grad.pow(2).mean().item()
    return math.sqrt(total / seeds)


# ---- 1: a custom autograd.Function whose backward is not its forward's -----------------------------------------
class GradScale(torch.autograd.Function):
    """Identity forward; backward scales the cotangent by ``k``."""
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g * ctx.k, None


class Scaled(nn.Module):
    def __init__(self, width, function=True):
        super().__init__()
        self.function = function
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.out(GradScale.apply(h, h.shape[-1] / 8) if self.function else h)   # k = 1 at the base width 8


def custom_function():
    for optimizer in (ADAM, SGD):
        _, with_function = rules(Scaled, optimizer)
        _, plain = rules(lambda width: Scaled(width, False), optimizer)
        show(f"engine, {optimizer.name}, GradScale(k = n / 8) between relu and the readout", with_function)
        print(f"    identical to the model without the Function: {with_function == plain}")
    ratios = []
    for n in WIDTHS:
        torch.manual_seed(0)
        model = Scaled(n)
        plain = Scaled(n, False)
        plain.load_state_dict(model.state_dict())
        x = lambda: torch.randn(3, 5, 8)  # noqa: E731
        ratios.append(gradient_rms(model, x, "a.weight") / gradient_rms(plain, x, "a.weight"))
    print(f"measured a.weight gradient, with / without the Function, at n = {WIDTHS}: {[round(r, 2) for r in ratios]}; "
          f"slope {slope(WIDTHS, ratios):+.2f} (the engine's rules assume +0.00)")


# ---- 2: a registered buffer the forward counts steps in and gates a branch on --------------------------------------
class Warm(nn.Module):
    def __init__(self, width, after=None):
        super().__init__()
        self.after = after
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        h = torch.relu(self.a(x))
        if self.after is not None:
            return self.out(h * h.shape[-1]) if self.after else self.out(h)
        self.steps += 1                                         # a traced in-place write on a registered buffer
        gate = (self.steps > 100).to(h.dtype)                   # 0 for the first 100 forwards, then 1
        return self.out(h * (1 + gate * (h.shape[-1] - 1)))     # h, then h * n


def step_buffer():
    _, stateful = rules(Warm)
    _, before = rules(lambda width: Warm(width, False))
    _, after = rules(lambda width: Warm(width, True))
    show("engine, ADAM, the stateful module", stateful)
    print(f"    identical to out(h): {stateful == before}")
    show("engine, ADAM, out(h * n): what the module computes from its forward 101 on", after)
    model, x = Warm(64), torch.randn(3, 5, 8)
    first = model(x)
    for _ in range(100):
        last = model(x)
    print(f"measured at n = 64: |forward 101| / |forward 1| = {(last - model.out.bias).norm() / (first - model.out.bias).norm():.1f}")


# ---- 3: nn.Embedding(scale_grad_by_freq=True) along the batch axis -------------------------------------------------
class Lookup(nn.Module):
    def __init__(self, width, by_freq):
        super().__init__()
        self.emb, self.out = nn.Embedding(32, width, scale_grad_by_freq=by_freq), nn.Linear(width, 32)

    def forward(self, idx):
        return self.out(self.emb(idx))


def embedding_frequency():
    example = lambda m: (torch.randint(0, 32, (3, 5)),)  # noqa: E731
    training = TrainingScale.noise_dominated(duration_exponent=None)
    tables = {flag: rules(lambda width: Lookup(width, flag), example=example, layouts={"idx": "BT"}, training=training,
                          pick=("init_std", "eps"))[1] for flag in (False, True)}
    show("engine, ADAM with batch rules, scale_grad_by_freq=True (init_std, eps)", tables[True])
    print(f"    identical to scale_grad_by_freq=False: {tables[True] == tables[False]}")
    batches = (64, 128, 256, 512, 1024, 2048)
    for flag in (False, True):
        torch.manual_seed(0)
        model = Lookup(64, flag)
        measured = [gradient_rms(model, lambda: torch.randint(0, 32, (b, 5)), "emb.weight") for b in batches]
        print(f"measured emb.weight gradient RMS over batch {batches}, scale_grad_by_freq={flag}: slope "
              f"{slope(batches, measured):+.2f}")


# ---- 4: a fixed slice of the batch ---------------------------------------------------------------------------------
class Sliced(nn.Module):
    def __init__(self, width, rows):
        super().__init__()
        self.rows = rows
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.out(torch.relu(self.a(x))[: self.rows])


def batch_slice():
    training = TrainingScale.noise_dominated(duration_exponent=None)
    tables = {rows: rules(lambda width: Sliced(width, rows), training=training, pick=("init_std", "eps"))
              for rows in (2, None)}
    show("engine, ADAM with batch rules, the readout fed relu(a(x))[:2] (init_std, eps)", tables[2][1])
    print(f"    identical to the unsliced model: {tables[2][1] == tables[None][1]}; "
          f"base uses {tables[2][0].graph.base_uses} (unsliced {tables[None][0].graph.base_uses})")
    batches = (4, 8, 16, 32, 64, 128)
    for rows in (2, None):
        torch.manual_seed(0)
        model = Sliced(64, rows)
        measured = [gradient_rms(model, lambda: torch.randn(b, 5, 8), "a.weight", seeds=64) for b in batches]
        print(f"measured a.weight gradient RMS over batch {batches}, rows={rows}: slope {slope(batches, measured):+.2f}")


# ---- 5: an optimizer step pre-hook ---------------------------------------------------------------------------------
class Plain(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.out(torch.relu(self.a(x)))


def optimizer_hook():
    traced, _ = rules(Plain, SGD)
    model = Plain(8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def sign(opt, args, kwargs):
        for p in model.parameters():
            p.grad.sign_()

    optimizer.register_step_pre_hook(sign)
    reading = read_optimizer(optimizer, traced, model)
    d = derive_for(traced.graph, reading.optimizer)
    table = {name: str(r.lr) for name, r in parameterize(d, reading.optimizer).items()}
    print(f"engine reads SGD with a sign step pre-hook as {reading.optimizer.name!r}; lr {table}")
    d = derive_for(traced.graph, LION)
    print(f"the engine's sign-step optimizer ({LION.name!r}) lr: "
          f"{ {name: str(r.lr) for name, r in parameterize(d, LION).items()} }")
    x, y = torch.randn(3, 5, 8), torch.randint(0, 4, (15,))
    before = [p.detach().clone() for p in model.parameters()]
    F.cross_entropy(model(x).flatten(0, 1), y).backward()
    optimizer.step()
    steps = sorted({round(abs(v), 6) for p, q in zip(model.parameters(), before) for v in (p - q).flatten().tolist()})
    print(f"measured: the distinct entry step sizes of one step are {steps} (lr = 0.1: a sign step)")


class Summed(nn.Module):
    """``h + sum of h over the feature axis``, the sum spelled directly or over a duplicated / zero-padded copy."""

    SPELLINGS = {
        "sum": lambda h: h.sum(-1, keepdim=True),
        "half_cat_sum": lambda h: 0.5 * torch.cat([h, h], -1).sum(-1, keepdim=True),
        "pad_sum": lambda h: F.pad(h, (0, h.shape[-1])).sum(-1, keepdim=True),
    }

    def __init__(self, width, spelling="sum"):
        super().__init__()
        self.a = nn.Linear(8, width)
        self.out = nn.Linear(width, 4)
        self.spelling = self.SPELLINGS[spelling]

    def forward(self, x):
        h = self.a(x)
        return self.out(h + self.spelling(h))


def sum_spelling():
    for spelling in Summed.SPELLINGS:
        _, table = rules(lambda width: Summed(width, spelling), pick=("multiplier", "init_std", "eps"))
        show(f"engine, ADAM, {spelling} (multiplier, init_std, eps):", table)
    x = lambda: torch.randn(64, 5, 8)  # noqa: E731
    widths = (256, 1024, 4096)
    for parameter in ("a.weight", "out.weight"):
        rms = []
        for width in widths:
            torch.manual_seed(0)
            model = Summed(width)
            with torch.no_grad():  # the engine's shared init: a ~ n^-1; nn.Linear's out.weight is already n^-1/2
                model.a.weight.mul_(8 / width)
                model.a.bias.mul_(8 / width)
            rms.append(gradient_rms(model, x, parameter))
        print(f"    measured {parameter} gradient RMS slope over width at the engine's init: {slope(widths, rms):+.2f}")


CASES = {f.__name__: f for f in (custom_function, step_buffer, embedding_frequency, batch_slice, optimizer_hook,
                                 sum_spelling)}
if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        print(f"\n== {name}")
        CASES[name]()
