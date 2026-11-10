"""`Orthogonal.capture_entailed`: at a fixed stored fan the certified capture makes the two spectrum statements (the
saturated branch, `FLAT_SPECTRUM`) redundant, and only there. Derivation level on the Muon grid cases, controls where a
wrapper or manifold leaves the capture uncertified or the exact polar replaces the quintic, and the shipped executed
quintic (`EngineOptimizer`): inside the guard ||O||_F^2 = Theta(1) = Theta(r), outside it (both fans growing; a read
rank growing below a fixed fan) the statements' content fails; unit rows, which a wrapper reads, fail inside it."""
from __future__ import annotations

import pytest
import torch

import tensor_engine.newton_schulz as newton_schulz
from tensor_engine import Assumptions, EngineOptimizer, MUON, Mono, derive_for, parameterize
from tensor_engine.assumptions import ExactRank
from tensor_engine.calculus import FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, Chain, Grafted, Orthogonal, Sphere
from tensor_engine.claims.updates import NEWTON_SCHULZ_BAND
from tensor_engine.exponents import ONE
from tensor_engine.newton_schulz import (EXACT_POLAR_SPECTRUM, Orthogonaliser, newton_schulz_polynomial,
                                         orthogonal_saturated_branch)
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.update_norms import NORMUON, UNIT_ROW_MOMENT
from tests.derivation_grid import GRAPHS
from tests.rank_counts import with_base_counts

ENTAILED = (orthogonal_saturated_branch().name, FLAT_SPECTRUM.name)
LO, HI = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("lo", "hi"))      # HI = 121/100 = the operator-norm bound
MUON_GRAPHS = ("mlp2_relu", "transformer", "moe", "deep_biases_posembed", "readout_stack")


def geometry_of(graph, name):
    return param_geometry(graph)[name]


def _stated(graph, optimizer):
    d = derive_for(graph, optimizer, Assumptions())
    return d, {n: {s.name for s in stated} for n, stated in d.param_stated.items()}


def _guard(optimizer, param, geometry, stated) -> bool:
    """The entailment's premises from the parameter's geometry and the optimizer's own predicates. A consistency check
    only (it copies the engine's predicate); the named cases below assert each side independently."""
    transform = optimizer.transform_for(param, geometry)
    return (optimizer.capture_kept(param, geometry) and ORTHOGONAL_INPUT_CAPTURE.name in stated
            and ONE in (geometry.fan_in, geometry.fan_out)
            and transform.counted(geometry.read_fan_in, geometry.fan_out) == ONE)


# ----- derivation ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", MUON_GRAPHS)
def test_muon_states_the_spectrum_premises_iff_the_guard_fails(name):
    graph = GRAPHS[name]()
    d, stated = _stated(graph, MUON)
    geometry = param_geometry(graph)
    dropped, kept = [], []
    for pname, p in graph.params.items():
        if not p.trainable or geometry[pname].vector:
            continue
        guard = _guard(MUON, p, geometry[pname], stated[pname])
        assert (not any(n in stated[pname] for n in ENTAILED)) == guard, pname
        if guard:
            dropped.append(pname)
        else:
            assert all(n in stated[pname] for n in ENTAILED), pname
            kept.append(pname)
    assert dropped, "vacuous: no parameter is inside the guard"
    assert kept, "vacuous: no parameter is outside the guard"


def test_the_grid_drops_at_fixed_fan_input_and_readout_and_keeps_at_hidden_matrices():
    graph = GRAPHS["mlp2_relu"]()
    _, stated = _stated(graph, MUON)
    geometry = param_geometry(graph)
    assert geometry["W_in"].fan_in == ONE and geometry["W_out"].fan_out == ONE
    for dropped in ("W_in", "W_out"):       # either orientation: ||O||_F^2 is transpose-invariant
        assert not any(n in stated[dropped] for n in ENTAILED), dropped
    assert all(n in stated["W_h1"] for n in ENTAILED)
    h = geometry["W_h1"]
    assert h.fan_in_grows and h.fan_out_grows


def _kept(graph, optimizer):
    """Per matrix parameter: (stored fans fixed, counted rank, both statements kept)."""
    d = derive_for(graph, optimizer)
    rows = {}
    for name, stated in d.param_stated.items():
        geometry = d.params[name].geometry
        if geometry.vector:
            continue
        transform = optimizer.transform_for(d.graph.params[name], geometry)
        names = {s.name for s in stated}
        rows[name] = (ONE in (geometry.fan_in, geometry.fan_out),
                      transform.counted(geometry.read_fan_in, geometry.fan_out), all(n in names for n in ENTAILED))
    return rows


def _growing_rank_cases():
    large_vocab = with_base_counts(M.transformer(), {"vocab": 4096, "d_model": 64, "heads": 2, "head_dim": 32,
                                                     "d_ff": 128}, 512)
    return {"auto, large vocab, many uses": (large_vocab, Chain(Orthogonal(rank="auto")), "embed"),
            "declared ExactRank(width)": (M.mlp(2), Chain(Orthogonal(rank=ExactRank(Mono.of(width=1)))), "W_in")}


@pytest.mark.parametrize("label", list(_growing_rank_cases()))
def test_a_fixed_fan_with_a_counted_rank_growing_with_width_keeps_the_statements(label):
    graph, optimizer, named = _growing_rank_cases()[label]
    rows = _kept(graph, optimizer)
    assert rows[named][:2] == (True, Mono.of(width=1)), "the case no longer reads a growing rank at a fixed fan"
    assert all(kept for fixed, rank, kept in rows.values() if fixed and rank != ONE)


# ----- controls: the engine keeps the statement where the capture is not the certified one ---------------------------

@pytest.mark.parametrize("label, optimizer", [
    ("sphere", Sphere(MUON)),
    ("grafted", Chain(Grafted(Orthogonal(), Orthogonal()), "grafted")),
])
def test_an_uncertified_or_wrapped_capture_keeps_the_statements_at_the_fixed_fan_input(label, optimizer):
    graph = GRAPHS["mlp2_relu"]()
    _, stated = _stated(graph, optimizer)
    assert geometry_of(graph, "W_in").fan_in == ONE
    assert all(n in stated["W_in"] for n in ENTAILED), label


def test_a_sphere_leaves_the_capture_uncertified_so_the_entailment_does_not_apply():
    graph = GRAPHS["mlp2_relu"]()
    optimizer = Sphere(MUON)
    geometry = geometry_of(graph, "W_in")
    assert not optimizer.capture_kept(graph.params["W_in"], geometry)


def test_the_exact_polar_states_its_own_spectrum_not_these():
    graph = GRAPHS["mlp2_relu"]()
    _, stated = _stated(graph, Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR), "polar"))
    for name in ("W_in", "W_h1", "W_out"):
        assert EXACT_POLAR_SPECTRUM.name in stated[name]
        assert not any(n in stated[name] for n in ENTAILED)


# ----- executed, inside the guard -----------------------------------------------------------------------------------

def _recording(monkeypatch):
    """The shipped quintic's (input, output) on every call, in float32 as `EngineOptimizer` runs it."""
    calls, quintic = [], newton_schulz.orthogonalise

    def record(x, *args, **kwargs):
        out = quintic(x, *args, **kwargs)
        calls.append((x.detach().clone(), out.detach().clone()))
        return out

    monkeypatch.setattr(newton_schulz, "orthogonalise", record)
    return calls


def _w_in_steps(monkeypatch, width, steps=4, batch=32, seed=0):
    """Train the grid's mlp2_relu under Muon at ``width``; per step W_in's executed direction O (width x in), the
    ||O||_F^2 and the capture kappa_in = tr(O C O^T) / tr C on that step's input batch (C its second moment)."""
    graph = GRAPHS["mlp2_relu"]()
    d = derive_for(graph, MUON)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, MUON), Shape({"in": 8, "hidden": width, "out": 4}, {"width": 1.0}, {}))
    optimizer = EngineOptimizer(param_groups(model, 0.01, 1e-8, optimizer=MUON, base_betas=(0.9, 0.99)))
    calls = _recording(monkeypatch)
    rows = []
    for _ in range(steps):
        x = torch.randn(batch, 1, 8)
        optimizer.zero_grad()
        (y,), _ = model(None, inputs={"x": x})
        y.pow(2).mean().backward()
        before = len(calls)
        optimizer.step()
        (o,) = [out for _, out in calls[before:] if tuple(out.shape) == (width, 8)]
        o, flat = o.double(), x.reshape(-1, 8).double()
        c = flat.T @ flat / len(flat)
        rows.append((o.square().sum().item(), torch.linalg.matrix_norm(o, ord=2).item() ** 2,
                     (torch.trace(o @ c @ o.T) / torch.trace(c)).item(), min(o.shape)))
    return rows


def test_executed_w_in_frobenius_lies_between_the_capture_and_the_bound(monkeypatch):
    runs = {w: _w_in_steps(monkeypatch, w) for w in (64, 256, 1024)}
    for width, rows in runs.items():
        for frobenius, operator, kappa, r in rows:
            assert frobenius <= HI ** 2 * r, width              # claim muon_frobenius_bound (a)
            assert frobenius >= operator >= kappa, width        # ||O||_F >= ||O||_op >= the capture's kappa_in


def test_executed_growing_rank_at_a_fixed_fan_has_frobenius_growing_with_width():
    """A lookup embedding's gradient (V fixed, Zipf tokens per step, width d) through the shipped `Orthogonal.execute`:
    the counted rank min(unique tokens, d) grows with d, and so does ||O||_F^2 (Theta(1) != Theta(r))."""
    graph, optimizer, named = _growing_rank_cases()["auto, large vocab, many uses"]
    assert _kept(graph, optimizer)[named] == (True, Mono.of(width=1), True)       # the engine keeps the statements here
    vocab, tokens, steps = 4096, 512, 3
    zipf = 1.0 / torch.arange(1, vocab + 1, dtype=torch.float64) ** 1.1
    frobenius = {}
    for d in (64, 256):
        torch.manual_seed(0)
        state = {}
        for step in range(1, steps + 1):
            ids = torch.multinomial(zipf / zipf.sum(), tokens, replacement=True)
            z = torch.randn(tokens, d, dtype=torch.float64)
            g = torch.zeros(vocab, d, dtype=torch.float64).index_add_(0, ids, z)
            o = Orthogonal().execute(g, state, step, (0.9, 0.99), 1e-8)
        frobenius[d] = o.square().sum().item()
    assert frobenius[256] / frobenius[64] > (256 / 64) ** 0.5      # Theta(1) would stay flat; Theta(r) grows ~ 256/64


# ----- executed, just outside the guard -----------------------------------------------------------------------------

def _stepped(monkeypatch, gradient):
    """One shipped Muon step (`EngineOptimizer`, float32) of a layer whose gradient is ``gradient``: the quintic's
    (normalised input singular values, output O)."""
    weight = torch.nn.Parameter(torch.zeros_like(gradient))
    weight.grad = gradient.clone()
    calls = _recording(monkeypatch)
    EngineOptimizer([dict(params=[weight], lr=1.0, direction="muon", eps=1e-12, betas=(0.9, 0.99))]).step()
    ((x, o),) = calls
    return torch.linalg.svdvals(x.double() / x.double().norm()), o.double()


def _steep(n, alpha=1.5, seed=0):
    gen = torch.Generator().manual_seed(seed)
    u, v = (torch.linalg.qr(torch.randn(n, n, generator=gen))[0] for _ in range(2))
    return u @ torch.diag(torch.arange(1, n + 1, dtype=torch.float32) ** -alpha) @ v.T


def test_a_steep_hidden_gradient_breaks_frobenius_theta_r_when_both_fans_grow(monkeypatch):
    graph = GRAPHS["mlp2_relu"]()
    _, stated = _stated(graph, MUON)
    h = param_geometry(graph)["W_h1"]
    assert h.fan_in_grows and h.fan_out_grows and all(n in stated["W_h1"] for n in ENTAILED)
    ratios = {}
    for n in (256, 1024, 2048):
        s, o = _stepped(monkeypatch, _steep(n))
        ratios[n] = o.square().sum().item() / n
        # the executed output is the engine's polynomial on the input's own spectrum
        predicted = sum(float(newton_schulz_polynomial(t)) ** 2 for t in s.tolist())
        assert o.square().sum().item() == pytest.approx(predicted, rel=1e-3), n
        assert ratios[n] <= HI ** 2
    assert ratios[256] > ratios[1024] > ratios[2048]
    assert ratios[2048] < ratios[256] / 2


def test_a_dominant_direction_breaks_unit_rows_not_the_entailed_frobenius_reading(monkeypatch):
    """The fixed fan_out readout drops the statements: its rows leave the band (a dominant direction), yet ||O||_F^2
    stays between ||O||_op^2 and (121/100)^2 fan_out, all they were read for. A reader of unit rows (NorMuon's rows
    block, `UNIT_ROW_MOMENT`) is a wrapper and keeps them."""
    graph = GRAPHS["mlp2_relu"]()
    _, stated = _stated(graph, MUON)
    _, normuon = _stated(graph, NORMUON)
    geometry = param_geometry(graph)["W_out"]
    assert geometry.fan_out == ONE and MUON.transform_for(graph.params["W_out"], geometry).unit_rows(geometry)
    assert not any(n in stated["W_out"] for n in ENTAILED)
    assert all(n in normuon["W_out"] for n in (*ENTAILED, UNIT_ROW_MOMENT.name))
    rows, cols = 8, 1024
    gen = torch.Generator().manual_seed(0)
    u = torch.linalg.qr(torch.randn(rows, rows, generator=gen))[0]
    v = torch.linalg.qr(torch.randn(cols, rows, generator=gen))[0]
    values = torch.tensor([1.0] + [1e-6] * (rows - 1))
    _, o = _stepped(monkeypatch, u @ torch.diag(values) @ v.T)
    assert (o @ o.T).diagonal().min().item() < LO ** 2        # a row's squared norm below the band's lo^2
    frobenius, operator = o.square().sum().item(), torch.linalg.matrix_norm(o, ord=2).item() ** 2
    assert operator <= frobenius <= HI ** 2 * rows


def test_a_sliced_step_read_slice_by_slice_states_the_band_it_reads():
    """mHC's fused coefficient projection (fixed fan_out, unequal slice gradients): its capture entails the statements,
    but `parts.row_block_steps` holds every slice in the band (unit rows), so they stay stated at it (break-it 2)."""
    from tests.test_streammix import mhc_derivation
    d = mhc_derivation(MUON)
    read = {name for issue in d.issues if "saturates every slice" in str(issue) for name in issue.params}
    assert read
    for name in read:
        geometry = d.params[name].geometry
        assert MUON.transform_for(d.graph.params[name], geometry).capture_entailed(geometry), name
        assert all(n in {s.name for s in d.param_stated[name]} for n in ENTAILED), name


# ----- break-it 3: conv members, stacked experts, slow memory, eps = 0, scans -----------------------------------

def _tagged(monkeypatch):
    """The shipped quintic's output per `EngineOptimizer` group name (one entry per member matrix)."""
    calls, quintic, step_matrix, tag = {}, newton_schulz.orthogonalise, EngineOptimizer._step_matrix, [None]

    def record(x, *args, **kwargs):
        out = quintic(x, *args, **kwargs)
        calls.setdefault(tag[0], []).append(out.detach().double())
        return out

    def tagged(self, group, *args):
        tag[0] = group["name"]
        return step_matrix(self, group, *args)

    monkeypatch.setattr(newton_schulz, "orthogonalise", record)
    monkeypatch.setattr(EngineOptimizer, "_step_matrix", tagged)
    return calls


def _bounded(o, c, name):
    """||O||_F^2 <= (121/100)^2 min(m, n) (claim muon_frobenius_bound (a)) and ||O||_F^2 >= ||O||_op^2 >= kappa_in."""
    frobenius, operator = o.square().sum().item(), torch.linalg.matrix_norm(o, ord=2).item() ** 2
    assert frobenius <= HI ** 2 * min(o.shape), name
    assert frobenius >= operator or frobenius == pytest.approx(operator, rel=1e-12), name      # equal at rank one
    if c is not None:
        assert operator >= (torch.trace(o @ c @ o.T) / torch.trace(c)).item(), name


def _member_shape(param, size):
    """A member's (fan_out, fan_in) at the dim sizes ``size`` (dim name -> size)."""
    import math
    return tuple(math.prod(size(dim.name) for dim in dims) for dims in (param.out_dims, param.in_dims))


class _ConvNet(torch.nn.Module):
    """A fixed-fan-in stem, depthwise and four-channel-group convs (fixed fans per member), a full conv (both fans
    grow) and a fixed-fan_out conv into a head."""

    def __init__(self, width):
        super().__init__()
        conv = lambda c_in, c_out, k, groups=1: torch.nn.Conv2d(c_in, c_out, k, padding=k // 2, groups=groups,  # noqa: E731
                                                                bias=False)
        self.stem, self.dw, self.g4 = conv(3, width, 3), conv(width, width, 3, width), conv(width, width, 3, width // 4)
        self.mid, self.fix, self.head = conv(width, width, 3), conv(width, 4, 5), torch.nn.Linear(4, 10, bias=False)

    def forward(self, x):
        for layer in (self.stem, self.dw, self.g4, self.mid):
            x = torch.relu(layer(x))
        return self.head(self.fix(x).mean((2, 3)))


def test_conv_members_execute_a_fixed_min_dimension_where_the_guard_drops(monkeypatch):
    """Convs (grouped, depthwise, kernel-wide fan-in): each executed member matrix is (fan_out, fan_in) of the geometry,
    so where a stored fan is fixed its min(m, n) stays fixed and ||O||_F^2 lies between kappa_in (unfolded inputs) and
    the bound at every width."""
    import math

    from tensor_engine import trace
    traced = trace(_ConvNet, lambda m: (torch.randn(2, 3, 6, 6),), (8, 16), {"x": "BCHW"})
    d, stated = _stated(traced.graph, MUON)
    geometry = param_geometry(traced.graph)
    dropped = {n for n, g in geometry.items() if not g.vector and not any(s in stated[n] for s in ENTAILED)}
    assert dropped == {f"{n}.weight" for n in ("stem", "dw", "g4", "fix", "head")}
    rules = parameterize(d, MUON)
    for width in (16, 64):
        ratios = {"width": width / traced.bases["width"]}
        torch.manual_seed(0)
        model = _ConvNet(width)
        traced.init_(model, rules, {"width": width})
        inputs = {}
        for n in ("stem", "dw", "g4", "fix"):
            getattr(model, n).register_forward_hook(lambda m, i, o, n=n: inputs.__setitem__(n, i[0].detach()))
        optimizer = EngineOptimizer(traced.param_groups(model, rules, {"width": width}, 0.02, 1e-8, optimizer=MUON,
                                                        base_betas=(0.9, 0.99)))
        calls = _tagged(monkeypatch)
        for _ in range(2):
            optimizer.zero_grad()
            model(torch.randn(8, 3, 6, 6)).pow(2).mean().backward()
            optimizer.step()
        size = lambda dim: round(traced.base_sizes[dim] * traced.graph.dims[dim].size.value(ratios))  # noqa: E731
        for name in dropped:
            param, conv = traced.graph.params[name], getattr(model, name.split(".")[0])
            outs = calls[name]
            assert len(outs) == 2 * math.prod(size(dim.name) for dim in param.group_dims), name
            assert {tuple(o.shape) for o in outs} == {_member_shape(param, size)}, name
            fixed = [base for base, fan in ((geometry[name].base_fan_out, param.fan_out),
                                            (geometry[name].base_fan_in, param.fan_in)) if fan == ONE]
            assert min(outs[0].shape) <= min(fixed), name       # rank(O) <= the fixed fan at every width
            for member, o in enumerate(outs[-len(outs) // 2:]):
                c = None
                if isinstance(conv, torch.nn.Conv2d):
                    per = conv.in_channels // conv.groups
                    x = inputs[name.split(".")[0]][:, member * per:(member + 1) * per]
                    flat = torch.nn.functional.unfold(x, conv.kernel_size, padding=conv.padding).transpose(1, 2)
                    flat = flat.reshape(-1, o.shape[1]).double()
                    c = flat.T @ flat
                _bounded(o, c, name)


def _fixed_ff_moe():
    """Top-2 of a growing stack of experts whose hidden size is fixed: each member's fan_out (up) / fan_in (down) is."""
    from tensor_engine import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts, ff, top = g.dim("experts", base_size=4, width=1), g.dim("ff", base_size=8), g.dim("topk", base_size=2)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "expert_hidden")
    routed = g.route(scores, g.grouped(hidden, experts, d, "expert_down"), experts, top, "routed")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "head"))
    return g


def test_stacked_experts_orthogonalise_each_member_at_its_fixed_fan(monkeypatch):
    """Experts growing with width at a fixed hidden size: the guard drops at both stacks (member fans), each member is
    its own executed (fan_out, fan_in) matrix, and ||O||_F^2 per member lies between kappa_in on the positions routed
    to it and the bound; a member with no routed position is what `ROUTED_SELECTION` (stated) excludes."""
    from tensor_engine.assumptions import ROUTED_SELECTION
    graph = _fixed_ff_moe()
    d, stated = _stated(graph, MUON)
    for name in ("expert_up", "expert_down"):
        assert not any(s in stated[name] for s in ENTAILED) and ROUTED_SELECTION.name in stated[name], name
    base = {"vocab": 32, "d_model": 16, "experts": 4, "ff": 8, "topk": 2}
    for width in (1, 8):
        torch.manual_seed(0)
        model = GraphModel(graph, d, parameterize(d, MUON), Shape(base, {"width": width}, {}))
        optimizer = EngineOptimizer(param_groups(model, 0.01, 1e-8, optimizer=MUON, base_betas=(0.9, 0.99)))
        calls = _tagged(monkeypatch)
        optimizer.zero_grad()
        (y,), tensors = model(torch.randint(0, 32, (16, 8)), record=True, retain_grad=True)
        y.pow(2).mean().backward()
        optimizer.step()
        members = base["experts"] * width
        for name, x_name in (("expert_up", "ln"), ("expert_down", "expert_hidden")):
            op = next(op for op in graph.ops if op.param is graph.params[name])
            x, out = tensors[x_name][0], tensors[op.output.name][0]
            outs = calls[f"{name}__0"]
            size = lambda dim: model.shape.size(graph, dim)  # noqa: E731
            assert len(outs) == members and {tuple(o.shape) for o in outs} == {_member_shape(graph.params[name], size)}
            assert min(outs[0].shape) <= base["ff"]
            axis = out.dim() - 2
            for member, o in enumerate(outs):
                routed = out.grad.select(axis, member).abs().sum(-1).reshape(-1) > 0
                xs = (x.select(axis, member) if op.attrs["batched"] else x).reshape(len(routed), -1)[routed].double()
                _bounded(o, xs.T @ xs if routed.any() else None, name)


@pytest.mark.parametrize("label, optimizer, eps, durations", [
    ("slow memory", Chain(Orthogonal(memory_class="slow"), "muon_slow"), None, (1, 64)),
    ("eps = 0", MUON, 0.0, (1,)),
])
def test_slow_memory_and_zero_eps_keep_the_fixed_fan_reading(monkeypatch, label, optimizer, eps, durations):
    """Slow memory (beta1 on the duration clock, two durations) and an undamped Newton-Schulz normalisation (``eps``
    on the Muon groups; the bias groups' Adam keeps its own, which eps = 0 turns into 0 / 0 at a dead unit) leave the
    guard as it is and the fixed-fan readout's executed ||O||_F^2 between kappa_in and the bound, at two widths."""
    from tensor_engine.sde import TrainingScale
    graph = GRAPHS["mlp2_relu"]()
    d, stated = _stated(graph, optimizer)
    assert not any(s in stated["W_out"] for s in ENTAILED) and all(s in stated["W_h1"] for s in ENTAILED), label
    rules = parameterize(d, optimizer, training=TrainingScale.weak_force() if len(durations) > 1 else None)
    for width in (1, 8):
        for duration in durations:
            torch.manual_seed(0)
            model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": 32, "out": 4},
                                                      {"width": width, "tokens": duration, "batch": 1}, {}))
            groups = param_groups(model, 0.01, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99))
            for group in groups:
                if eps is not None and group["direction"] == "muon":
                    group["eps"] = eps
            optimizer_ = EngineOptimizer(groups)
            calls = _tagged(monkeypatch)
            for _ in range(20):
                optimizer_.zero_grad()
                (y,), tensors = model(None, record=True, inputs={"x": torch.randn(32, 1, 8)})
                y.pow(2).mean().backward()
                optimizer_.step()
            op = next(op for op in graph.ops if op.param is graph.params["W_out"])
            x = tensors[op.inputs[0].name][0].detach().reshape(-1, 32 * width).double()
            (o,) = calls["W_out__0"][-1:]
            assert tuple(o.shape) == _member_shape(graph.params["W_out"], lambda dim: model.shape.size(graph, dim))
            _bounded(o, x.T @ x, (label, width, duration))


def _fixed_state_scan():
    """A gated delta-rule scan whose heads and key / value sizes are fixed while the model width grows: every
    projection into the state has a fixed fan_out."""
    from tensor_engine import Graph
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    heads, dk, dv = g.dim("heads", base_size=2), g.dim("dk", base_size=4), g.dim("dv", base_size=4)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k = (g.norm(g.linear(h, (heads, dk), n), f"{n}_l2", gain=False, over=(dk,), kind="l2") for n in ("W_q", "W_k"))
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", base_size=8),), "merge"), g.dim("out"), "W_out"))
    return g


def test_scan_projections_into_a_fixed_state_keep_the_fixed_fan_reading(monkeypatch):
    """The scan's input projections (fixed state size) drop the statements; along width and sequence length each
    executed O is (fan_out, fan_in) with ||O||_F^2 between kappa_in on the normalised stream and the bound."""
    graph = _fixed_state_scan()
    d, stated = _stated(graph, MUON)
    projections = ("W_q", "W_k", "W_v", "W_beta", "W_decay")
    assert not any(s in stated[n] for n in projections for s in ENTAILED)
    base = {"in": 4, "d": 16, "heads": 2, "dk": 4, "dv": 4, "hv": 8, "out": 4}
    for width, seq in ((1, 8), (8, 8), (8, 32)):
        torch.manual_seed(0)
        model = GraphModel(graph, d, parameterize(d, MUON), Shape(base, {"width": width, "seq": seq / 8}, {}))
        optimizer = EngineOptimizer(param_groups(model, 0.01, 1e-8, optimizer=MUON, base_betas=(0.9, 0.99)))
        calls = _tagged(monkeypatch)
        for _ in range(3):
            optimizer.zero_grad()
            (y,), tensors = model(None, record=True, inputs={"x": torch.randn(4, seq, 4)})
            y.pow(2).mean().backward()
            optimizer.step()
        x = tensors["h"][0].detach().reshape(-1, 16 * width).double()
        for name in projections:
            (o,) = calls[f"{name}__0"][-1:]
            assert tuple(o.shape) == _member_shape(graph.params[name], lambda dim: model.shape.size(graph, dim)), name
            _bounded(o, x.T @ x, (name, width, seq))
