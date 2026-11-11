"""Break-it attempts on the path-composition guard (`path_composition.composes`): traced torch modules whose pair of
parameters the guard calls parallel, measured through the executed second difference D({a,b}) - D({a}) - D({b}) + D({})
of a row (`row`, an identity module) after `steps` optimizer steps training only the named parameters (the others
restored after every step), float64. A pair the guard calls parallel that measures non-additive is a counterexample;
each family where the guard says parallel also has a control just outside it (guard True, measured non-additive)."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.activations import sqrt_softplus
from tensor_engine.frontend import trace
from tensor_engine.path_composition import composes, provenance
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.keymask import objective
from tensor_engine.primitives.route import route

WIDTH = 16
# float64 rounding of an exactly additive row's second difference is ~1e-15 relative (measured below 1e-14 here)
ADDITIVE = 1e-10
COUNTEREXAMPLE = 1e-9
NON_ADDITIVE = 1e-4


def _adamw(params):
    return torch.optim.AdamW(params, lr=1e-2)


class _Sign(torch.optim.Optimizer):
    """Lion: sign of an interpolated momentum, decoupled weight decay."""

    def __init__(self, params, lr=1e-2, beta1=0.9, beta2=0.99, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, beta1=beta1, beta2=beta2, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in (p for p in group["params"] if p.grad is not None):
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(torch.sign(group["beta1"] * m + (1 - group["beta1"]) * p.grad), alpha=-group["lr"])
                m.mul_(group["beta2"]).add_(p.grad, alpha=1 - group["beta2"])


class _Clipped(torch.optim.AdamW):
    """AdamW after a global gradient-norm clip over every parameter (as `experiments/release/train.py` trains)."""

    def __init__(self, params):
        super().__init__(params, lr=1e-2)

    def step(self):
        torch.nn.utils.clip_grad_norm_([p for g in self.param_groups for p in g["params"]], 0.05)
        return super().step()


OPTIMIZERS = {
    "adamw_decay": lambda params: torch.optim.AdamW(params, lr=1e-2, weight_decay=0.5),
    "sgd_momentum": lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=0.01),
    "lion": _Sign,
    "muon": lambda params: torch.optim.Muon([p for p in params if p.ndim == 2], lr=0.05, weight_decay=0.1),
}


class Model(nn.Module):
    """Parameters joined by ``join`` (a key of `JOINS`) into ``row``, then the readouts the join returns."""

    def __init__(self, width, join):
        super().__init__()
        self.join, self.width, self.heads = join, width, width // 8
        for name in ("a", "b", "c", "q", "k"):
            setattr(self, name, nn.Linear(8, width, bias=False))
        self.ln, self.drop = nn.LayerNorm(width), nn.Dropout(0.3)
        self.sa, self.sb = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))
        self.router, self.shared = nn.Linear(width, 4, bias=False), nn.Linear(width, width, bias=False)
        self.w_up = nn.Parameter(torch.randn(4, width, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(4, width, width) / width ** 0.5)
        self.row = nn.Identity()
        self.out, self.out2, self.probe = (nn.Linear(width, 4, bias=False) for _ in range(3))

    def attend(self, q, k, v):
        def split(t):
            return t.view(*t.shape[:2], self.heads, 8).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True)
        return y.transpose(1, 2).reshape(*q.shape[:2], self.width)

    def moe(self, x):
        h = self.c(x)
        values = grouped_linear(F.silu(grouped_linear(h, self.w_up)), self.w_down, batched=True)
        return route(sqrt_softplus(self.router(h)), values, 2) + self.shared(h)

    def forward(self, x):
        return JOINS[self.join](self, x)


def _read(m, joined):
    return m.out(m.row(joined))


def _pair(m, x, outputs):
    """``outputs`` of a's value, the row's and b's: each parameter used once."""
    ha, hb = m.a(x), m.b(x)
    row = m.row(ha + hb)
    return outputs(ha, row, hb)


JOINS = {
    # one step: changes meeting only at affine ops or linear slots add; the controls meet at a curved op or a product
    "sum": lambda m, x: _read(m, m.a(x) + m.b(x)),
    "sum_silu": lambda m, x: _read(m, F.silu(m.a(x) + m.b(x))),
    "attend_values": lambda m, x: _read(m, m.attend(m.q(x), m.k(x), m.a(x) + m.b(x))),
    "attend_query_values": lambda m, x: _read(m, m.attend(m.a(x), m.k(x), m.b(x))),
    "glu_up": lambda m, x: _read(m, F.silu(m.c(x)) * (m.a(x) + m.b(x))),
    "glu_gate_up": lambda m, x: _read(m, F.silu(m.b(x)) * m.a(x)),
    "dropout_sum": lambda m, x: _read(m, m.drop(m.a(x) + m.b(x))),
    "dropout_silu": lambda m, x: _read(m, m.drop(F.silu(m.a(x) + m.b(x)))),
    "norm_branch": lambda m, x: _read(m, m.ln(m.a(x)) + m.b(x)),
    "norm_sum": lambda m, x: _read(m, m.ln(m.a(x) + m.b(x))),
    "gains_parallel": lambda m, x: _read(m, m.a(x) * m.sa + m.b(x) * m.sb),
    "gains_chained": lambda m, x: _read(m, m.c(x) * m.sa * m.sb),
    "moe_routed_shared": lambda m, x: _read(m, m.moe(x)),
    # several steps: only the first returned tensor is a loss input; `objective` marks another
    "aux_returned": lambda m, x: _pair(m, x, lambda ha, row, hb: (m.out(ha), m.out2(row))),
    "aux_objective": lambda m, x: _pair(m, x, lambda ha, row, hb: (m.out(ha), objective(m.out2(row)))),
    "two_objectives": lambda m, x: _pair(m, x, lambda ha, row, hb: (m.out(ha), objective(m.out2(hb)), m.probe(row))),
    "two_objectives_shared": lambda m, x: _pair(m, x, lambda ha, row, hb: (m.out(row), objective(m.out2(hb)))),
}
SEQUENCE = {"attend_values", "attend_query_values"}


def _targets(z):
    return torch.arange(z[..., 0].numel()).reshape(z.shape[:-1]) % 4


def _ce(z):
    return F.cross_entropy(z.reshape(-1, 4), _targets(z).reshape(-1))


def _first(outputs):
    return _ce(outputs[0] if isinstance(outputs, tuple) else outputs)


def _every(outputs):
    return sum(_ce(z) for z in outputs[:2])


def _distilled(outputs):
    """The first output's loss plus the objective's KL to the first output, detached (the release indexer KL's form)."""
    logits, aux = outputs[:2]
    return _ce(logits) + F.kl_div(F.log_softmax(aux, -1), F.softmax(logits.detach(), -1), reduction="batchmean")


_TRACES = {}


def _traced(join):
    if join not in _TRACES:
        shape, layout = ((4, 8, 8), "BTF") if join in SEQUENCE else ((32, 8), "BF")
        _TRACES[join] = trace(lambda width: Model(width, join), lambda model: (torch.randn(*shape),),
                              (WIDTH, 2 * WIDTH), {"x": layout})
    return _TRACES[join]


def _row(traced, join):
    """The row's engine tensor: the identity module's output, or in a sequence trace (which drops that identity) the
    input of the readout ``out`` it feeds."""
    if join not in SEQUENCE:
        return "row"
    (read,) = [op for op in traced.graph.ops if op.param is not None and op.param.name == traced.engine_name("out.weight")]
    return read.inputs[0].name


def _verdict(join, a, b, steps):
    """Whether some pair of the two parameters' uses composes at ``row`` (every use reaching it)."""
    traced = _traced(join)
    graph = traced.graph
    row = _row(traced, join)

    def paths(torch_name):
        name = traced.engine_name(torch_name)
        found = [provenance(graph, op.output.name, row) for op in graph.ops
                 if op.param is not None and op.param.name == name]
        assert found and all(found), (torch_name, found)
        return found

    return any(composes(graph, pa, pb, steps) for pa in paths(a) for pb in paths(b))


def _change(join, loss, optimizer, train, steps):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(*((4, 8, 8) if join in SEQUENCE else (32, 8)), generator=generator).double()
    torch.manual_seed(0)
    model = Model(WIDTH, join).double()
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    step = optimizer([p for p in model.parameters()])
    seen = []
    hook = model.row.register_forward_hook(lambda module, args, out: seen.append(out.detach()))
    model.eval()
    model(x)
    for _ in range(steps):
        model.train()
        step.zero_grad()
        loss(model(x)).backward()
        step.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n not in train:
                    p.copy_(start[n])
    model.eval()
    model(x)
    hook.remove()
    return seen[-1] - seen[0]


def _second(join, a, b, steps, loss=_first, optimizer=_adamw):
    """|D({a,b}) - D({a}) - D({b}) + D({})| / |D({a,b})|."""
    d = {s: _change(join, loss, optimizer, set(s), steps) for s in ((), (a,), (b,), (a, b))}
    return float((d[a, b] - d[a,] - d[b,] + d[()]).norm() / d[a, b].norm())


# ----- one step: the guard's parallel families, each sound, each with its control just outside ------------------------

AB = ("a.weight", "b.weight")
ONE_STEP = [("sum", AB, "sum_silu", AB),
            ("attend_values", AB, "attend_query_values", AB),
            ("glu_up", AB, "glu_gate_up", AB),
            ("dropout_sum", AB, "dropout_silu", AB),
            ("norm_branch", AB, "norm_sum", AB),
            ("gains_parallel", ("sa", "sb"), "gains_chained", ("sa", "sb")),
            ("moe_routed_shared", ("w_down", "shared.weight"), "moe_routed_shared", ("w_down", "router.weight"))]


@pytest.mark.parametrize("parallel, pair, control, control_pair", ONE_STEP, ids=[case[0] for case in ONE_STEP])
def test_one_step_parallel_pairs_measure_additive_and_the_control_composes(parallel, pair, control, control_pair):
    """The MoE pair is the routed values against the shared expert; its control the routed values against the router
    (the scores and values of one route)."""
    assert not _verdict(parallel, *pair, 1)
    assert _second(parallel, *pair, 1) < ADDITIVE
    assert _verdict(control, *control_pair, 1)
    assert _second(control, *control_pair, 1) > NON_ADDITIVE


@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
def test_every_optimizer_keeps_a_parallel_sum_additive_for_one_step(optimizer):
    """The first step's update reads only its own gradient at init, whatever the transform; the control meets at a
    curved op."""
    make = OPTIMIZERS[optimizer]
    assert not _verdict("sum", *AB, 1)
    assert _second("sum", *AB, 1, optimizer=make) < ADDITIVE
    assert _verdict("sum_silu", *AB, 1)
    assert _second("sum_silu", *AB, 1, optimizer=make) > NON_ADDITIVE


# ----- several steps -------------------------------------------------------------------------------------------------

def test_two_separate_objectives_keep_a_returned_row_additive_and_a_shared_one_composes():
    """Each parameter trained by its own loss input only: the row they both reach (returned, read by no loss) adds,
    which the guard over-includes (every pair composes past one step: a loss or the optimizer may couple them, as the
    counterexamples below do). Control: the row feeds the first loss input."""
    assert _verdict("two_objectives", "a.weight", "b.weight", 2)
    assert _second("two_objectives", "a.weight", "b.weight", 2, loss=_every) < ADDITIVE
    assert _verdict("two_objectives_shared", "a.weight", "b.weight", 2)
    assert _second("two_objectives_shared", "a.weight", "b.weight", 2, loss=_every) > NON_ADDITIVE


def test_counterexample_a_trained_second_output_is_not_a_loss_input():
    """COUNTEREXAMPLE: the frontend marks only the first returned tensor a loss input (`Graph.loss`), so a loss on the
    second output (an auxiliary head, read by the training loss) is invisible to the several-step clause, which then
    calls the two reaches parallel although b's later gradient reads a's state through the curved loss."""
    second = _second("aux_returned", "a.weight", "b.weight", 2, loss=_every)
    assert _verdict("aux_returned", "a.weight", "b.weight", 2) or second <= COUNTEREXAMPLE, second


def test_control_an_objective_marked_second_output_composes():
    assert _verdict("aux_objective", "a.weight", "b.weight", 2)
    assert _second("aux_objective", "a.weight", "b.weight", 2, loss=_every) > NON_ADDITIVE


def test_counterexample_a_loss_coupling_two_loss_inputs():
    """COUNTEREXAMPLE: a reaches only the first loss input, b only an `objective`; the objective's loss is a KL to the
    first output, detached (the form of the release indexer KL), so b's second gradient reads a's first step. The
    several-step clause asks only for one loss input both reach."""
    second = _second("two_objectives", "a.weight", "b.weight", 2, loss=_distilled)
    assert _verdict("two_objectives", "a.weight", "b.weight", 2) or second <= COUNTEREXAMPLE, second


def test_control_a_coupled_loss_on_a_shared_loss_input_composes():
    assert _verdict("two_objectives_shared", "a.weight", "b.weight", 2)
    assert _second("two_objectives_shared", "a.weight", "b.weight", 2, loss=_distilled) > NON_ADDITIVE


def test_counterexample_a_global_gradient_clip_couples_separate_losses():
    """COUNTEREXAMPLE: under a global gradient-norm clip (the release training's), each step scales every update by
    the norm of all gradients, so a's second step reads b's moved gradient though no loss input is shared (separate
    objectives, without the clip, measure additive: `test_two_separate_objectives...`)."""
    second = _second("two_objectives", "a.weight", "b.weight", 2, loss=_every, optimizer=_Clipped)
    assert _verdict("two_objectives", "a.weight", "b.weight", 2) or second <= COUNTEREXAMPLE, second


def test_control_a_global_gradient_clip_on_a_shared_loss_input_composes():
    assert _verdict("two_objectives_shared", "a.weight", "b.weight", 2)
    assert _second("two_objectives_shared", "a.weight", "b.weight", 2, loss=_every, optimizer=_Clipped) > NON_ADDITIVE
