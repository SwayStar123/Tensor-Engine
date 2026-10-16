"""Multi-stream residuals (DeepSeek's mHC) as general primitives: mix, sinkhorn, hyper_residual (and expand's execution).


(a) the rules on tiny graphs (coherent vs orthogonal mixes from provenance, Sinkhorn's bounded-input requirement, the
    multi-stream depth bound, the mixing change acting on the stream's deviation, the solver's ordering);
(b) the executor against closed forms (DeepSeek's Sinkhorn order, the update, the copies);
(c) the torch frontend: an mHC model (an attention and an MLP sublayer per block) traced along width and depth and
    derived under Adam and Muon; the MLA pattern (one rope key per position shared by every head).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, Graph, Mono, parameterize, roles, rules
from tensor_engine.calculus import MUON
from tensor_engine.exponents import ray_label
from tensor_engine.frontend import FrontendError, _build_check_graph, trace
from tensor_engine.primitives import of
from tensor_engine.primitives.expand import copy_map, expand_copies
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import mix, mix_values
from tensor_engine.torch_ops import hyper_residual, hyper_update, sinkhorn
from tensor_engine.solve import derive, derive_for
from tensor_engine.torch_model import GraphModel, Shape

L = Mono.of(depth=1)
W = Mono.of(width=1)


# ----- (a) rules -----------------------------------------------------------------------------------------------

class _Ctx:
    channel = "shared"

    def __init__(self, assumptions):
        self.assumptions = assumptions

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass


def _mix_graph(shared: bool):
    """A mix over a growing n whose weights are a coordinatewise function of the values (a slice: sharing their
    random source coordinate by coordinate) or of another random projection of the input."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n", width=1), g.dim("m")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    v = g.linear(x, (n, m), "W_v")
    w = g.act(g.slice(v, (n,), "v0") if shared else g.linear(x, (n,), "W_w"), "relu", name="w")
    g.loss(g.linear(g.mix(w, v, n, "mix"), vocab, "head"))
    return g


def test_mix_forward_reads_provenance():
    """Weights from another random projection: E[w_i x_i] = 0 (odd under the values' weight), orthogonal terms (CLT);
    weights a coordinatewise function of the values: a coherent sum (LLN), as a contraction of operands sharing a
    source. (A fresh random projection of the values would not do: its Gaussian part is independent of the values'
    own coordinates, `provenance.source`.)"""
    from tensor_engine.provenance import init_coherence
    assert [c.coherent for c in init_coherence(_mix_graph(False)) if c.kind == "mix"] == [False]
    assert [c.coherent for c in init_coherence(_mix_graph(True)) if c.kind == "mix"] == [True]
    for shared in (False, True):
        assert derive(_mix_graph(shared)).issues == []


def test_mix_rules_compute_from_the_claims():
    g = Graph()
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    y = g.mix(g.input("w", (n,), encoding="dense"), g.input("x", (n, m), encoding="dense"), n, "y")
    op = y.producer
    ws, xs, gs = Mono.of(width=-1), Mono(), Mono.of(width=-1)
    assert of(op).forward(op, [ws, xs], None, _Ctx(Assumptions(init_coherent=()))) == [Mono.of(width="1/2") + ws]
    assert of(op).forward(op, [ws, xs], None, _Ctx(Assumptions(init_coherent=(op.output,)))) == [Mono.of(width=1) + ws]
    # change: aligned over n (activation_alignment)
    assert of(op).delta(op, [ws, xs], [ws, None], None, _Ctx(Assumptions())) == [Mono.of(width=1) + ws]
    # backward: the values get s w g; the weights a sum over m (aligned in training, CLT at init)
    gw, gx = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions())
    assert gx == gs + ws and gw == gs + Mono.of(width=1)
    gw0, _ = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions(gradient_scale="init"))
    assert gw0 == gs + Mono.of(width="1/2")


def test_mix_weights_shape_errors():
    g = Graph()
    n, m = g.dim("n"), g.dim("m", width=1)
    x = g.input("x", (n, m), encoding="dense")
    with pytest.raises(ValueError, match="summed dims"):
        g.mix(g.input("w", (m,), encoding="dense"), x, m, "bad")


def test_sinkhorn_requires_bounded_logits():
    """Like softmax, the projection needs O(1) logits: a logit growing with width is refused."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    logits = g.linear(x, (n, n), "W", scale=Mono.of(width="1/2"))        # an O(sqrt(width)) logit, fixed
    b = g.sinkhorn(logits, n, n, "B")
    g.loss(g.linear(g.mix(b, g.linear(x, (n, n, d), "V"), (n, n), "y"), vocab, "head"))
    d_ = derive(g)
    assert d_.params["W"].sigma.get("width") <= -1                         # the engine shrinks W to keep logits O(1)


def test_hyper_residual_needs_a_doubly_stochastic_mixing():
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies"), "s", depth=L)
    c = g.act(g.linear(X, (n,), "Wc"), "sigmoid", name="c")
    m = g.act(g.linear(X, (n, n), "Wm"), "sigmoid", name="m")            # not doubly stochastic
    with pytest.raises(ValueError, match="doubly-stochastic"):
        g.hyper_residual(X, m, c, g.mix(c, X, n, "read"), "res")


def _assert_only_these_mixing_reads_vanish(d, rows):
    """mHC's mixing logits vanish with depth in training (findings 2026-10-15: the doubly-stochastic mixing is
    linearised in the depth limit); those reads, not enforced (their bias update has no attained gradient: the Sinkhorn
    backward annihilates it for identical streams), are exactly the vanishing ones and the only issues.
    ``rows``: (op, input, ray, read scale) in issue order."""
    assert sorted((r.op, r.tensor, ray_label(ray)) for r, ray in d.regimes().items() if isinstance(ray, dict)) == sorted(
        (op, tensor, ray) for op, tensor, ray, _ in rows)
    assert d.issues == [f"degenerate: sinkhorn {op} reads its input {tensor} below its own O(1) scale on the ray {ray}: "
                        f"the read (trained: init scale or change) {scale} vanishes there"
                        for op, tensor, ray, scale in rows]


_CONFORMANCE_READ = [("B", "S_res", "depth=1", "L^(-1/2)")]


def test_hyper_residual_derived_multiplier_and_depth_rules():
    """The derived residual multiplier is CompleteP's L^-1, as for an ordinary residual; the mixing's projection
    gets its own depth exponents (its change acts on the streams' deviation, which the writes make). With
    depth-independent inits the mixing's second-order term caps the stream's change (an upper bound)."""
    for opt in (ADAM, MUON):
        d = derive_for(conformance_graph(), opt)
        _assert_only_these_mixing_reads_vanish(d, _CONFORMANCE_READ)
        assert d.factors["res"] == Mono.of(depth=-1)
        assert d.params["W_res"].sigma == Mono.of(depth="-1/2", width=-1)
        assert d.params["W_res"].mu == Mono.of(depth="-1/2", width=-1)
        assert d.params["W_down"].sigma == Mono.of(width="-1/2")            # the branch keeps its width rules
        assert d.params["W_post"].mu == Mono.of(width=-1)                   # the write vector: no depth exponent
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    _assert_only_these_mixing_reads_vanish(d, [("B", "S_res", "depth=1, width=1", "max(L^(-1/2), n^(-1/2))")])
    assert d.params["W_res"].sigma == Mono.of(width=-1)


def test_hyper_residual_structural_tie_selects_the_stated_prop_policy():
    """The graph-derived selector makes the stated PROP policy aligned for tied blocks and independent otherwise."""
    graphs = [conformance_graph(), conformance_graph()]
    block = roles.blocks(graphs[1])["stream"]
    graphs[1].tie_depth(*{op.param.name for op in block.ops if op.param is not None})
    untied, tied = (derive_for(g, ADAM) for g in graphs)
    assert untied.assumptions.depth_tied == ()
    assert tied.assumptions.depth_tied == ("res",)

    cases = (
        (untied, rules.Coherence.INDEPENDENT, Mono.of(depth="-1/2")),
        (tied, rules.Coherence.ALIGNED, Mono()),
    )
    for derivation, coherence, expected in cases:
        op = next(op for op in derivation.graph.ops if op.kind == "hyper_residual")
        is_tied = rules.stream_depth_tied(op, derivation.assumptions)
        assert rules.depth_coherence(rules.Channel.PROP, is_tied) == coherence
        ctx = _Ctx(derivation.assumptions)
        ctx.channel = rules.Channel.PROP
        assert of(op).delta(
            op, [Mono()] * 4, [None, None, None, Mono.of(depth=-1)], None, ctx
        ) == [expected]

    # A solver-visible consequence of the selected independent/aligned depth reading.
    assert untied.params["W_pre"].grad == Mono.of(depth=-1)
    assert tied.params["W_pre"].grad == Mono()


def test_hyper_residual_matches_a_residual_without_mixing_structure():
    """With a fixed O(1) multiplier (DeepSeek's: none) the depth scaling moves into the branch's out-projection, as for
    an ordinary residual written without a multiplier (a traced GPT: init and lr L^-1, tests/test_frontend.py)."""
    d = derive_for(conformance_graph(scale=Mono()), ADAM)
    _assert_only_these_mixing_reads_vanish(d, _CONFORMANCE_READ)
    assert (d.params["W_down"].sigma, d.params["W_down"].mu) == (Mono.of(depth=-1, width="-1/2"),
                                                                  Mono.of(depth=-1, width=-1))


def test_mixing_change_acts_on_the_deviation():
    """Streams started as copies (an expand along the stream dim) mark the update `copies`; a stream not started as
    copies does not, and its mixing change is then bounded by the whole stream."""
    g = conformance_graph()
    res = next(op for op in g.ops if op.kind == "hyper_residual")
    assert res.attrs["copies"] is True
    assert of(g.tensors["copies"].producer).copy_axes(g.tensors["copies"].producer) == (0,)


def test_mixing_parameters_are_ordered_after_the_write():
    from tensor_engine.solve import _objective_order
    g = conformance_graph()
    order = [str(v) for v in _objective_order(g, set())]
    assert order.index("alpha[res]") < order.index("sigma[W_res]") < order.index("mu[S_res]")
    assert order.index("mu[W_down]") < order.index("alpha[res]")
    assert order.index("mu[W_pre]") < order.index("alpha[res]")     # the read vector is upstream of the branch


# ----- (b) execution ---------------------------------------------------------------------------------------------

def test_sinkhorn_follows_deepseeks_kernel_order():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 4, 4)
    eps = 1e-6
    x = logits.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(19):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    p = sinkhorn(logits)
    assert torch.allclose(p, x)
    assert torch.allclose(p.sum(-2), torch.ones(3, 5, 4), atol=1e-5)          # columns: exact up to eps
    assert torch.allclose(p.sum(-1), torch.ones(3, 5, 4), atol=1e-3)          # rows: approximately
    assert torch.equal(sinkhorn(logits), p)
    # entries within [1/(n kappa^2), kappa^2/n] for logits of range log kappa (claims.SINKHORN_ENTRIES)
    kappa = (logits.amax((-1, -2)) - logits.amin((-1, -2))).exp()[..., None, None]
    assert (p >= 1 / (4 * kappa ** 2) - 1e-6).all() and (p <= kappa ** 2 / 4 + 1e-6).all()


def test_doubly_stochastic_mixing_is_a_contraction_and_keeps_copies():
    torch.manual_seed(1)
    m = sinkhorn(torch.randn(6, 4, 4) * 2, iters=50)
    X = torch.randn(6, 4, 8)
    out = hyper_update(X, m, torch.zeros(6, 4), torch.zeros(6, 8))
    assert (out.pow(2).sum((-1, -2)) <= X.pow(2).sum((-1, -2)) + 1e-5).all()
    copies = torch.randn(6, 1, 8).expand(6, 4, 8)
    assert torch.allclose(hyper_update(copies, m, torch.zeros(6, 4), torch.zeros(6, 8)), copies, atol=1e-5)


def test_hyper_update_and_mix_against_einsum():
    torch.manual_seed(2)
    X, M, c, b = torch.randn(2, 3, 4, 5), torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4), torch.randn(2, 3, 5)
    want = torch.einsum("btjk,btjd->btkd", M, X) + 0.5 * c[..., None] * b[..., None, :]
    assert torch.allclose(hyper_update(X, M, c, b, factor=0.5), want, atol=1e-6)
    assert torch.allclose(hyper_residual(X, M, c, b), torch.einsum("btjk,btjd->btkd", M, X) + c[..., None] * b[..., None, :],
                          atol=1e-6)
    w = torch.rand(2, 3, 4)
    assert torch.allclose(mix(w, X), torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    assert torch.allclose(mix_values(w, X, 1, 2.0), 2 * torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    scores = torch.randn(2, 3, 3, 4)                 # (batch, query, key, heads)
    assert torch.allclose(mix_values(w, scores, 1, pairs=True), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)
    assert torch.allclose(mix(w[:, :, None, :], scores), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)


def test_expand_executes_copies_and_repeats():
    g = Graph()
    d, n, kv, h = g.dim("d"), g.dim("n"), g.dim("kv"), g.dim("h")
    assert copy_map((d,), (n, d)) == [None, 0]
    assert copy_map((kv, d), (h, d)) == [0, 1]
    assert copy_map((kv,), (kv, n)) == [0, None]
    sizes = {"d": 3, "n": 2, "kv": 2, "h": 4}
    size = lambda dim: sizes[dim.name]      # noqa: E731
    x = torch.randn(2, 5, 3)
    assert torch.equal(expand_copies(x, (d,), (n, d), size), x[:, :, None].expand(2, 5, 2, 3))
    y = torch.randn(2, 5, 2, 3)
    assert torch.equal(expand_copies(y, (kv, d), (h, d), size), y.repeat_interleave(2, dim=2))


def test_conformance_graph_executes():
    g = conformance_graph()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    shape = Shape({"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, {"width": 1, "depth": 1}, {"stream": 3})
    model = GraphModel(g, d, rules, shape)
    tokens = torch.randint(0, 64, (2, 6))
    (logits,), rec = model(tokens, record=True)
    assert logits.shape == (2, 6, 64) and torch.isfinite(logits).all()
    assert len(rec["res"]) == 3 and rec["copies"][0].shape == (2, 6, 4, 32)
    predicted = model.predicted_rms(6)
    assert abs(predicted["copies"][0] - rec["copies"][0].pow(2).mean().sqrt().item()) < 0.5


# ----- (c) frontend --------------------------------------------------------------------------------------------

class HyperConnection(nn.Module):
    """One mHC sublayer's coefficients from the normalised stream: a read vector A = sigmoid(.) + eps, a write vector
    C = 2 sigmoid(.) and a Sinkhorn mixing B, each a gated (alpha) projection plus a static bias (DeepSeek-V4)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))

    def forward(self, X):
        B, T = X.shape[0], X.shape[1]
        n = self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre) + 1e-6
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res
        return pre, post, sinkhorn(res)


class MHCBlock(nn.Module):
    def __init__(self, n: int, d: int, head_dim: int = 16):
        super().__init__()
        self.heads, self.head_dim, self.d = d // head_dim, head_dim, d
        self.hc_attn, self.hc_mlp = HyperConnection(n, d), HyperConnection(n, d)
        self.attn_norm, self.mlp_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def attention(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, X):
        pre, post, comb = self.hc_attn(X)
        X = hyper_residual(X, comb, post, self.attention(self.attn_norm(mix(pre, X))))
        pre, post, comb = self.hc_mlp(X)
        return hyper_residual(X, comb, post, self.down(F.relu(self.up(self.mlp_norm(mix(pre, X))))))


class MHC(nn.Module):
    """A miniature mHC language model: the embedding copied into n streams, blocks of (attention, MLP) sublayers
    each with its own hyper-connection, the streams collapsed by a sigmoid-weighted mix, a final norm and the head."""

    def __init__(self, width: int, depth: int = 1, n: int = 4, vocab: int = 64):
        super().__init__()
        self.n, self.nd = n, n * width
        self.embed = nn.Embedding(vocab, width)
        self.h = nn.ModuleList([MHCBlock(n, width) for _ in range(depth)])
        self.head_fn = nn.Linear(n * width, n, bias=False)
        self.head_alpha = nn.Parameter(torch.full((1,), 0.01))
        self.head_base = nn.Parameter(torch.zeros(n))
        self.norm = nn.RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, self.n, -1)
        for block in self.h:
            X = block(X)
        pre = torch.sigmoid(self.head_fn(F.rms_norm(X.flatten(-2), (self.nd,))) * self.head_alpha
                            + self.head_base) + 1e-6
        return self.lm_head(self.norm(mix(pre, X)))


TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)       # noqa: E731


def traced_mhc():
    return trace(lambda width, depth: MHC(width, depth), TOKENS, None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


def test_mhc_model_runs():
    model = MHC(32, depth=2)
    assert model(torch.randint(0, 64, (2, 8))).shape == (2, 8, 64)


def test_mhc_traces_as_a_stream_along_width_and_depth():
    t = traced_mhc()
    assert t.stacks == {"h": "depth"}
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("hyper_residual") == 2 and kinds.count("sinkhorn") == 2 and kinds.count("mix") == 3
    assert kinds.count("stream") == 1 and "expand" in kinds and "residual" not in kinds
    res = [op for op in t.graph.ops if op.kind == "hyper_residual"]
    assert all(op.attrs["copies"] for op in res)
    from tensor_engine import roles
    (block,) = roles.blocks(t.graph).values()
    assert block.residuals == 2
    assert t.engine_name("h.5.hc_mlp.fn.weight") == "h.0.hc_mlp.fn.weight"


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_mhc_issues_are_exactly_the_mixing_reads(opt):
    t = traced_mhc()
    d = derive_for(t.graph, opt)
    _assert_only_these_mixing_reads_vanish(d, [("sinkhorn", "h.0.hc_attn.base_res", "depth=1", "L^(-1/2)"),
     ("sinkhorn_1", "h.0.hc_mlp.base_res", "depth=1", "L^(-1/2)")])
    r = parameterize(d, opt)
    n = lambda p: Mono.of(width=p)      # noqa: E731
    # the code's residual adds carry no multiplier (DeepSeek: none): the branches' out-projections take the depth
    # bound in their init and their lr, as for an ordinary pre-norm residual written without a multiplier
    for name in ("h.0.o.weight", "h.0.down.weight"):
        assert r[name].init_std.get("depth") == -1 and r[name].lr.get("depth") == -1, name
    # the coefficient projection reads the normalised stream into a fixed number of outputs: readout-like (muP's
    # 1/width init); one matrix for the read, write and mixing coefficients, so the mixing's depth exponents land on
    # its gate alpha_res and static bias (the mixing's change acts on the streams' deviation, summed over depth)
    assert r["h.0.hc_attn.fn.weight"].init_std == n(-1)
    assert d.params["h.0.hc_attn.alpha_res"].sigma == Mono.of(depth="-1/2")
    assert d.params["h.0.hc_attn.alpha_res"].mu == Mono.of(depth="-1/2")
    assert d.params["h.0.hc_mlp.base_res"].mu == Mono.of(depth="-1/2")
    assert d.params["h.0.hc_attn.alpha_post"].mu == Mono() and d.params["h.0.hc_attn.alpha_pre"].mu == Mono()


class MLAKey(nn.Module):
    """MLA's decoupled rope key: one rope key per position, shared by every head (broadcast), concatenated with the
    per-head no-rope keys."""

    def __init__(self, width: int, head_dim: int = 8, rope: int = 4):
        super().__init__()
        self.heads, self.head_dim, self.rope = width // head_dim, head_dim, rope
        self.emb = nn.Embedding(64, width)
        self.q = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.k_nope = nn.Linear(width, width, bias=False)
        self.k_pe = nn.Linear(width, rope, bias=False)
        self.v = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.out = nn.Linear(width // head_dim * (head_dim + rope), 64, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        B, T, _ = x.shape
        H = self.heads
        q = self.q(x).view(B, T, H, self.head_dim + self.rope)
        k_nope = self.k_nope(x).view(B, T, H, self.head_dim)
        k_pe = self.k_pe(x).unsqueeze(2).expand(B, T, H, self.rope)
        k = torch.cat([k_nope, k_pe], dim=-1)
        v = self.v(x).view(B, T, H, self.head_dim + self.rope)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_mla_shared_rope_key_traces_and_derives():
    t = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    expands = [op for op in t.graph.ops if op.kind == "expand"]
    assert len(expands) == 1 and of(expands[0]).copy_axes(expands[0]) == (0,)
    heads = expands[0].output.dims[0]
    assert heads.size == Mono.of(width=1)                               # copies along the (growing) heads
    for opt in (ADAM, MUON):
        assert derive_for(t.graph, opt).issues == []


def test_score_clip_scales_decoupled_rope_scores_per_head():
    """A flattened query projection can clip each replica even when the key concatenates per-head NoPE rows with a
    shared RoPE projection. Scaling the whole query head by eta covers both dot-product parts exactly."""
    from tensor_engine.score_clip import ScoreClip

    traced = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    model, _ = _build_check_graph(traced, MLAKey(32))
    (score,) = [op for op in traced.graph.ops if of(op).bilinear_score]
    clip = ScoreClip(model, tau=1.0)
    assert [(name, share, per) for name, _, share, per in clip.plans[score].entries] == \
        [("q.weight", 1.0, True)]

    query = model.params[model.key("q.weight", 0)]
    rope_key = model.params[model.key("k_pe.weight", 0)]
    before_query, before_rope_key = query.clone(), rope_key.clone()
    maxima = torch.tensor([2.0, 4.0, 1.0, 8.0], dtype=query.dtype)
    model.output_max[(score, 0)] = maxima
    assert clip.apply() == {score.output.name: 3}

    factors = maxima.reciprocal().clamp(max=1.0)
    expected = before_query.view(4, -1, before_query.shape[-1]) * factors[:, None, None]
    assert torch.allclose(query.view_as(expected), expected)
    assert torch.equal(rope_key, before_rope_key)


class Ambiguous(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.emb, self.head = nn.Embedding(64, width), nn.Linear(width, 64)

    def forward(self, idx):
        x = self.emb(idx).mean(dim=1)                    # (B, d): no position axis left
        return self.head(x.unsqueeze(1).expand(-1, 4, -1))


def test_copies_without_a_position_axis_are_refused():
    with pytest.raises(FrontendError, match="ambiguous"):
        trace(Ambiguous, TOKENS, (32, 64), {"idx": "BT"})


def _indexer_graph():
    """A lightning-indexer-style score I = sum_h w_h ReLU(q_h . k) (one key head shared by every query head, weights
    per query position), used as the logits of an attention over the keys."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q = g.linear(x, (heads, hd), "W_q")
    k = g.expand(g.linear(x, (hd,), "W_k"), (heads, hd), "k_shared")
    scores = g.act(g.contract(q, k, hd, "scores"), "relu", name="relu")
    w = g.linear(x, (heads,), "W_w")
    index = g.mix(w, scores, heads, "index", scale=None, keys=g.seq)
    o = g.attend(g.softmax(index, "probs"), g.linear(x, (d,), "W_v"), "attn")
    g.loss(g.linear(o, vocab, "head"))
    return g


def test_head_sum_over_pair_scores_derives_and_executes():
    g = _indexer_graph()
    d = derive_for(g, ADAM)
    read = next(read for read in d.reads if read.op == "probs")
    assert d.regimes()[read] is None and d.unmet() == {}
    rules = parameterize(d, ADAM)
    shape = Shape({"vocab": 64, "d": 32, "heads": 4, "hd": 8}, {"width": 1, "seq": 1}, {})
    model = GraphModel(g, d, rules, shape)
    (logits,), rec = model(torch.randint(0, 64, (2, 5)), record=True)
    assert rec["index"][0].shape == (2, 5, 5) and logits.shape == (2, 5, 64)
    # the weight gradient sums over the keys too (pair-valued values)
    op = next(o for o in g.ops if o.kind == "mix")
    from tensor_engine.primitives.mix import _summed
    assert _summed(op) == g.seq
