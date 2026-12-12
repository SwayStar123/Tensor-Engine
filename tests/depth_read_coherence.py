"""The sign step of a depth read's pseudo-query, executed on a traced AttnRes stack (`finite_width.counted` prediction).

Its action on the tensor behind the read's normaliser is P300's A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff) with n the
features (`finite_width`), so a measured A^2 over the own term (the same action of data-independent sign steps) gives
1/P_eff(N) = (A^2 / own - 1) / ((2/pi)(N - 1)). The step is the shipped path's: `Traced.param_groups` and
`EngineOptimizer` at an eps negligible against |g| (the sign limit, refused otherwise). At finite N the keys' own
coordinate in the cotangents lowers P_eff by O(S/N), so the population count is the intercept of 1/P_meas on 1/N."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from tensor_engine import ADAM, MultiplierFree, derive_for, finite_width, parameterize, trace
from tensor_engine.checks import Fired
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import ONE
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer

SIGN_LIMIT = 1e-9       # largest eps / |g_i| read as the sign limit: the step is sign(g) up to this relative error
BASE_LR = 1e-6          # the executed step's base lr: the change is linear in it
BASE_WIDTH = 16
BATCH, SEQ = 2, 8
DEPTH = 1               # blocks: the trace's base depth, so no depth branch is crossed
VOCAB = 4096
NULLS = 8               # data-independent Rademacher steps per seed: their mean action is the own term
LEVEL = 0.997           # two-sided coverage of every band, Bonferroni over the checks of a family


@dataclass(frozen=True)
class Flavour:
    """A model's premises: ``clean`` holds the flat premises by construction (unit-RMS sources, an odd activation, no
    mean shared across uses, distinct token ids); the control breaks them."""
    name: str
    normed: bool
    act: object
    ids: int | None     # token ids drawn from range(ids) (None: distinct, ids = a permutation of the vocabulary)


CLEAN = Flavour("clean", True, torch.tanh, None)
CONTROL = Flavour("control", False, F.silu, 8)


class MLP(nn.Module):
    def __init__(self, d, act):
        super().__init__()
        self.w1, self.w2, self.act = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False), act

    def forward(self, z):
        return self.w2(self.act(self.w1(z)))


class Sublayer(nn.Module):
    def __init__(self, d, flavour):
        super().__init__()
        self.norm, self.mlp = nn.RMSNorm(d), MLP(d, flavour.act)
        self.write = nn.RMSNorm(d) if flavour.normed else nn.Identity()
        self.query = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return depth_push(x, self.write(self.mlp(self.norm(depth_read(x, self.query)))))


class Block(nn.Module):
    """Two sublayers, each reading the stack and pushing its write: the final read mixes the start and both writes."""

    def __init__(self, d, flavour):
        super().__init__()
        self.first, self.second = Sublayer(d, flavour), Sublayer(d, flavour)

    def forward(self, x):
        return self.second(self.first(x))


class Net(nn.Module):
    def __init__(self, width, depth, flavour):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.start = nn.RMSNorm(width) if flavour.normed else nn.Identity()
        self.blocks = nn.ModuleList(Block(width, flavour) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        return self.head(self.read(idx, self.query))

    def stack(self, idx):
        """The depth stack the final read mixes: (batch, positions, sources, features)."""
        x = depth_stack(self.start(self.embed(idx)))
        for block in self.blocks:
            x = block(x)
        return x

    def read(self, idx, query):
        """The normaliser's output behind the final read, at final query ``query``."""
        return self.norm(depth_read(self.stack(idx), query))


def derived(flavour: Flavour):
    """The traced model's derivation under Adam, its rules, and its trace (base width, depth one)."""
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, flavour),
                   lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
                   axes={"width": (BASE_WIDTH, 2 * BASE_WIDTH), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM, MultiplierFree())


def draw_ids(flavour: Flavour, generator: torch.Generator) -> torch.Tensor:
    if flavour.ids is None:
        return torch.randperm(VOCAB, generator=generator)[:BATCH * SEQ].reshape(BATCH, SEQ)
    return torch.randint(0, flavour.ids, (BATCH, SEQ), generator=generator)


def _moving(d, widths: tuple[int, int]):
    """`param_groups`' ``moving``: the engine's (`finite_width.moving`), except that an eps whose branches move apart
    is executed at its base value, an opt-out `first_steps` covers by asserting the sign limit at every step (eps
    then scales nothing); any other open coefficient is refused."""
    decided = finite_width.moving(d, "width", {}, (widths[0] / BASE_WIDTH, widths[1] / BASE_WIDTH))

    def moving(value, ratios, what):
        try:
            return decided(value, ratios, what)
        except OpenBranchConstants:
            if not what.endswith(".eps"):
                raise
            return ONE
    return moving


def _action_sq(read, query: torch.Tensor, direction: torch.Tensor) -> float:
    """||J direction||^2 of the normaliser's output ``read(query)`` over its query, summed over uses and features
    (forward mode)."""
    _, change = torch.func.jvp(read, (query,), (direction,))
    return float(change.detach().pow(2).sum())


def _ratio(read, query: torch.Tensor, step: torch.Tensor, seed: int) -> float:
    """A^2 of ``step`` over the own term: the mean A^2 of NULLS fresh Rademacher steps, data independent (a finite
    mean in the denominator: the ratio reads a little high, the null's alike)."""
    random = torch.Generator().manual_seed(seed + 10 ** 6)
    own = np.mean([_action_sq(read, query, torch.randint(0, 2, query.shape, generator=random).double() * 2 - 1)
                   for _ in range(NULLS)])
    return _action_sq(read, query, step) / float(own)


def first_steps(flavour: Flavour, parts, width: int, widths: tuple[int, int], seeds) -> np.ndarray:
    """A^2 of the executed sign step / the own term for the final read at ``width``, per seed: that seed's model (its
    init loaded into one module, whose groups `Traced.param_groups` builds once), batch and first step of the final
    query alone (``widths``: the measured range, which `finite_width.moving` reads)."""
    traced, d, rules = parts
    net = Net(width, DEPTH, flavour).double()
    scale = {"width": float(width), "depth": float(DEPTH)}
    groups = traced.param_groups(net, rules, scale, BASE_LR, 1e-30, optimizer=ADAM, base_betas=DEFAULT_BETAS,
                                 reference=traced.bases, moving=_moving(d, widths))
    (group,) = [g for g in groups if g["params"][0] is net.query]
    out = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        net.load_state_dict(Net(width, DEPTH, flavour).double().state_dict())
        idx = draw_ids(flavour, generator)
        target = torch.randint(0, VOCAB, (BATCH, SEQ), generator=generator)
        net.zero_grad()
        F.cross_entropy(net(idx).flatten(0, 1), target.flatten()).backward()
        grad = net.query.grad.detach().clone()
        damping = float(group["eps"] / grad.abs().min())
        if damping > SIGN_LIMIT:
            raise AssertionError(f"not the sign limit: eps / min|g| = {damping:.3g}")
        before = net.query.detach().clone()
        EngineOptimizer([group]).step()
        step = (net.query.detach() - before) / group["lr"]
        if not torch.allclose(step, -torch.sign(grad), rtol=0, atol=SIGN_LIMIT):
            raise AssertionError("the executed step is not -lr sign(g)")
        with torch.no_grad():
            net.query.copy_(before)
        out.append(_ratio(lambda q: net.read(idx, q), before, step, seed))
    return np.array(out)


def null_ratio(width: int, seed: int, uses: int, sources: int, shared_mean: bool = False,
               weak: float | None = None, active: int | None = None) -> float:
    """A^2 of the sign step over the own term where the flat premises hold exactly: independent Gaussian sources (a
    per-source mean shared across uses when ``shared_mean``) through the shipped `depth_read` and an RMSNorm, an
    isotropic Gaussian cotangent behind it independent across uses; the step is -sign(g) of that loss (the sign limit,
    not executed). ``weak``: the last use's sources are its first one plus ``weak`` times their own draws
    (near-collinear: the read acts weakly there); ``active``: the one use carrying the cotangent."""
    generator = torch.Generator().manual_seed(seed)
    stack = torch.randn(1, uses, sources, width, generator=generator).double()
    if shared_mean:
        stack = stack + torch.randn(1, 1, sources, width, generator=generator).double()
    if weak is not None:
        stack[0, -1] = stack[0, -1, :1] + weak * stack[0, -1]
    stack = F.rms_norm(stack, (width,))
    cotangent = torch.randn(1, uses, width, generator=generator).double()
    if active is not None:
        cotangent[0, [u for u in range(uses) if u != active % uses]] = 0

    def read(q):
        return F.rms_norm(depth_read(stack, q), (width,))
    query = torch.zeros(width, dtype=torch.double, requires_grad=True)
    (read(query) * cotangent).sum().backward()
    return _ratio(read, query.detach(), -torch.sign(query.grad), seed)


def inverse_positions(ratio: np.ndarray, width: int) -> np.ndarray:
    """Per-seed 1/P_meas(N) from A^2 / own."""
    return (ratio - 1) / ((2 / math.pi) * (width - 1))


@dataclass(frozen=True)
class Curve:
    """Per-seed 1/P_meas at each width: ``values[width]`` (one entry per seed)."""
    values: dict[int, np.ndarray]

    def mean(self, width: int) -> tuple[float, float]:
        v = self.values[width]
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def intercepts(curve: Curve, minimum: int) -> np.ndarray:
    """Per seed, the weighted least-squares intercept of 1/P_meas on 1/N over the widths N >= ``minimum``, weights the
    widths' inverse variances over seeds: the population 1/P_eff each seed's curve extrapolates to."""
    widths = [n for n in curve.values if n >= minimum]
    design = np.stack([np.ones(len(widths)), 1 / np.array(widths, dtype=float)], axis=1)
    weight = 1 / np.array([curve.values[n].var(ddof=1) for n in widths])
    hat = np.linalg.solve(design.T @ (weight[:, None] * design), design.T * weight)
    return hat[0] @ np.stack([curve.values[n] for n in widths])


def intercept(curve: Curve, minimum: int) -> tuple[float, float, int]:
    """(mean over seeds of `intercepts`, its standard error, degrees of freedom)."""
    values = intercepts(curve, minimum)
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values))), len(values) - 1


def two_sided(se: float, df: int, checks: int) -> float:
    """Half-width of the two-sided t band at LEVEL, Bonferroni over ``checks``."""
    return float(stats.t.ppf(1 - (1 - LEVEL) / (2 * checks), df)) * se


def one_sided(se: float, df: int, checks: int) -> float:
    """The one-sided t band at LEVEL, Bonferroni over ``checks``."""
    return float(stats.t.ppf(LEVEL ** (1 / checks), df)) * se


def rejects_hypothesis(curve: Curve, inverse: float, minimum: int, checks: int) -> Fired:
    """Fires when the population 1/P_eff (the intercept) is off the hypothesised ``inverse`` (two-sided band)."""
    value, se, df = intercept(curve, minimum)
    return abs(value - inverse) > two_sided(se, df, checks)


def population_below(curve: Curve, inverse: float, minimum: int, checks: int) -> Fired:
    """Fires when the population count is below the hypothesised 1/``inverse``: the intercept above it (one-sided)."""
    value, se, df = intercept(curve, minimum)
    return value - inverse > one_sided(se, df, checks)


def above_upper_end(curve: Curve, inverse_high: float, checks: int) -> Fired:
    """Fires when some width's P_meas exceeds the upper end P_hi: its 1/P_meas below 1/P_hi beyond a one-sided band."""
    return any(m < inverse_high - one_sided(se, len(v) - 1, checks)
               for n, v in curve.values.items() for m, se in [curve.mean(n)])


def coherence_missing(ratios: dict[int, np.ndarray], after: list[int], checks: int) -> Fired:
    """Fires when, at a width the derivation puts after the meeting, the coherent term is not at least the own term
    (A^2 / own below 2 beyond a one-sided band)."""
    return any(r.mean() < 2 - one_sided(r.std(ddof=1) / math.sqrt(len(r)), len(r) - 1, checks)
               for n, r in ratios.items() if n in after)


def meeting(ratios: dict[int, np.ndarray]) -> float | None:
    """The fan-in N where the mean A^2 / own - 1 crosses 1 (log-log interpolation; None: not crossed)."""
    widths = sorted(ratios)
    excess = [ratios[n].mean() - 1 for n in widths]
    for n0, n1, e0, e1 in zip(widths, widths[1:], excess, excess[1:]):
        if 0 < e0 < 1 <= e1:
            return float(math.exp(math.log(n0) - math.log(e0) / (math.log(e1) - math.log(e0))
                                  * (math.log(n1) - math.log(n0))))
    return None
