"""delta_rule: the gated delta-rule scan, a causal recurrence over positions with a matrix state per head.

Per head, keys / queries in R^dk, values in R^dv, a decay alpha (per key channel, or one per head), a write strength
beta (one per head) and an erasure switch e:

    S_t = (I - e beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T,    o_t = S_t^T q_t.

One op covers DeltaNet (e = 1, no decay), Gated DeltaNet (a scalar decay), Kimi Delta Attention (a per-channel
decay), and with ``erase=False`` unnormalised (gated) linear attention: RetNet's fixed decay, GLA's per-channel gate,
Mamba-2's scalar gate (q = C, k = B, v = x, beta = dt), plain causal linear attention (no decay, no beta). Inputs:
q, k (*lead, dk), v (*lead, dv), decay (*lead, dk) / (*lead,) / None (no decay), beta (*lead,) / None (beta = 1);
output (*lead, dv). Positions are implicit (the executor scans them).

Theory (claims in `tensor_engine.claims.recurrence`). Unrolled exactly (claims.DELTA_RULE_UNROLL) the read is
o_t = sum_s beta_s (q_t . Phi(t, s) k_s) v_s: a contraction over dk (q . k, like `contract`) followed by an
unnormalised sum over the effective memory of positions (like `attend` without the softmax normalisation). At init
both sums are CLT sums (random-sign scores, claims.DELTA_RULE_READOUT_MOMENT), aligned once trained. The memory is the
op's ``memory``, a given scaling (default fixed: a decay bounded away from 1, or the erasure's), not derived. With
erasure the transition is a contraction exactly when beta ||k||^2 <= 2 (claims.DELTA_RULE_CONTRACTION): the rule
requires beta ||k||^2 = O(1). The state is at most memory x write (claims.DELTA_RULE_STATE_BOUND); the gradients are
the exact vector-Jacobian products of the read and of one step (claims.DELTA_RULE_BACKWARD_*).
"""
from __future__ import annotations

import math

from .. import provenance, rules
from ..assumptions import Coherence, GradientScale, Stated
from ..claims import (DELTA_RULE_BACKWARD_BETA, DELTA_RULE_BACKWARD_DECAY, DELTA_RULE_BACKWARD_KEY,
                      DELTA_RULE_BACKWARD_QUERY, DELTA_RULE_BACKWARD_VALUE, DELTA_RULE_CONTRACTION,
                      DELTA_RULE_READOUT_MOMENT, DELTA_RULE_STATE_BOUND, DELTA_RULE_UNROLL)
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from .base import Primitive

UNCORRELATED_SCORES = Stated(
    "uncorrelated scores",
    "at init the delta rule's scores q_t . Phi(t, s) k_s are pairwise uncorrelated across the positions s they "
    "weight, and the sums over the key and value channels are sums of independent mean-zero terms, so all three "
    "sums are CLT sums (claims.DELTA_RULE_READOUT_MOMENT's hypothesis); q and k computed from the same, causally "
    "correlated input stream (repeated tokens, the short convolution's overlapping windows) correlate them, so this is "
    "an approximation; once trained the sums are read as aligned")

EFFECTIVE_MEMORY = Stated(
    "effective memory",
    "the number of past positions the delta rule's state effectively sums over is the op's ``memory`` (default fixed: "
    "a decay bounded away from 1, e.g. Kimi K3's alpha = exp(-5 sigmoid(z)) ~ e^-2.5 at init, or an erasure with "
    "beta ||k||^2 = Theta(1), which for random keys forgets in ~ dk / (beta ||k||^2) steps); a given scaling, not "
    "derived from the decay. The decay is read as Theta(1) (required O(1)); a decay -> 0 shortens the memory and makes "
    "the rule an over-estimate")

FIRST_ORDER_CHANGE = Stated(
    "first-order change",
    "the delta rule's change per step is taken to first order in its inputs' changes (one input's change times the "
    "others' values); products of two or more input changes are dropped, which is exact up to constants while each "
    "input changes by at most its own scale (dx <= x), as for its bounded or normalised inputs (sigmoid beta, a bounded "
    "decay, L2-normalised q and k) under maximal updates")

GRADIENT_INDEPENDENCE = Stated(
    "scan gradient independence",
    "at init the delta rule's output gradient is treated as independent of its state and scores (so the backward "
    "sums over the value channels and the memory are CLT sums); in a real backward pass the gradient is computed from "
    "a forward pass that used them")

SLOTS = ("q", "k", "v", "beta", "decay")


class DeltaRule(Primitive):
    kind = "delta_rule"
    assumes = (UNCORRELATED_SCORES, EFFECTIVE_MEMORY, FIRST_ORDER_CHANGE, GRADIENT_INDEPENDENCE)

    claims = ("DELTA_RULE_UNROLL", "DELTA_RULE_CONTRACTION", "DELTA_RULE_STATE_BOUND", "DELTA_RULE_READOUT_MOMENT",
              "DELTA_RULE_BACKWARD_QUERY", "DELTA_RULE_BACKWARD_VALUE", "DELTA_RULE_BACKWARD_KEY",
              "DELTA_RULE_BACKWARD_BETA", "DELTA_RULE_BACKWARD_DECAY")

    builders = ("delta_rule",)

    @staticmethod
    def delta_rule(graph: Graph, q: Tensor, k: Tensor, v: Tensor, decay: Tensor | None, beta: Tensor | None,
                   name: str, memory: Mono | None = None, erase: bool = True) -> Tensor:
        """The gated delta-rule scan over positions (see the module docstring). q, k: (*lead, dk); v: (*lead, dv);
        decay: (*lead, dk) per channel, (*lead,) per head, or None (no decay); beta: (*lead,) or None (beta = 1).
        ``memory``: how the effective number of past positions the state holds grows (default fixed; e.g. the
        graph's ``seq`` for linear attention without decay). ``erase``: the delta rule's erasure (False: plain gated
        linear attention)."""
        if q.dims != k.dims or not q.dims:
            raise ValueError(f"delta_rule: q {q.dims} and k {k.dims} must have the same, nonempty dims")
        lead = q.dims[:-1]
        if not v.dims or v.dims[:-1] != lead:
            raise ValueError(f"delta_rule: v {v.dims} must be (*{lead}, dv)")
        inputs, slots = [q, k, v], ["q", "k", "v"]
        if beta is not None:
            if beta.dims != lead:
                raise ValueError(f"delta_rule: beta {beta.dims} must be the lead dims {lead}")
            inputs.append(beta)
            slots.append("beta")
        if decay is not None:
            if decay.dims not in (q.dims, lead):
                raise ValueError(f"delta_rule: decay {decay.dims} must be {q.dims} (per channel) or {lead} (per head)")
            inputs.append(decay)
            slots.append("decay")
        return graph._op(DeltaRule.kind, tuple(inputs), v.dims, name, memory=ONE if memory is None else memory,
                         erase=bool(erase), slots=tuple(slots))

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        x = _parts(op, xs)
        key_size, _, memory = _sizes(op)
        b = x.get("beta", ONE)
        if "decay" in x:
            rules._bounded(ctx, op, x["decay"], "decay")
        if op.attrs["erase"]:
            (stability,) = DELTA_RULE_CONTRACTION.exponent(beta=b, k=x["k"], size=key_size)
            ctx.require_le(stability, ONE, f"{op.output.name}: beta ||k||^2 = O(1) keeps the delta rule's transition "
                                           "a contraction (claims.DELTA_RULE_CONTRACTION)")
        # q . Phi k_s over dk: a CLT sum at init, unless q and k are one tensor or coherent at init (shared sources)
        coherent = op.inputs[0] is op.inputs[1] or op.output.name in (ctx.assumptions.init_coherent or ())
        key = rules.aligned_gain(key_size, Coherence.ALIGNED if coherent else Coherence.INDEPENDENT)
        return DELTA_RULE_UNROLL.exponent(beta=b, q=x["q"], k=x["k"], v=x["v"], key_sum=key,
                                          memory_sum=_memory_gain(memory, Coherence.INDEPENDENT))

    def delta(self, op, xs, dxs, p, ctx):
        x, d = _parts(op, xs), _parts(op, dxs)
        key_size, _, memory = _sizes(op)
        how = ctx.assumptions.activation_alignment         # learned changes align with what the sums read
        key, mem = rules.aligned_gain(key_size, how), _memory_gain(memory, how)
        b = x.get("beta", ONE)
        base = dict(beta=b, q=x["q"], k=x["k"], v=x["v"], key_sum=key, memory_sum=mem)
        terms = []
        for slot in ("q", "k", "v", "beta"):               # one input's change in the read's product
            if d.get(slot) is not None:
                terms += DELTA_RULE_UNROLL.exponent(**{**base, slot: d[slot]})
        (state,) = DELTA_RULE_STATE_BOUND.exponent(memory=mem, write=b + x["k"] + x["v"])
        if d.get("decay") is not None:
            # a decay change rescales the state at each step (dalpha S), summed over the memory and read by q
            terms.append(x["q"] + key + mem + d["decay"] + state)
        if op.attrs["erase"]:
            # the erasure beta k (k . S) changes with k (either factor) and with beta, summed over the memory and read
            for slot, change in (("k", d.get("k")), ("beta", d.get("beta"))):
                if change is not None:
                    other = b if slot == "k" else x["k"]
                    terms.append(x["q"] + key + mem + change + other + x["k"] + key + state)
        return terms

    def backward(self, op, xs, g, p, factor, a):
        x = _parts(op, xs)
        key_size, value_size, memory = _sizes(op)
        how = Coherence.ALIGNED if a.gradient_scale == GradientScale.TRAINING else Coherence.INDEPENDENT
        key = rules.aligned_gain(key_size, how)
        common = dict(beta=x.get("beta", ONE), q=x["q"], k=x["k"], v=x["v"], g=g, key_sum=key,
                      value_sum=rules.aligned_gain(value_size, how), memory_sum=_memory_gain(memory, how),
                      channel_sum=key if _scalar_decay(op) else ONE)
        paths = 2 if op.attrs["erase"] else 1               # write path, and erasure path
        claims = {"q": DELTA_RULE_BACKWARD_QUERY, "k": DELTA_RULE_BACKWARD_KEY, "v": DELTA_RULE_BACKWARD_VALUE,
                  "beta": DELTA_RULE_BACKWARD_BETA, "decay": DELTA_RULE_BACKWARD_DECAY}
        return [mono_max(claims[slot].exponent(**common)[:paths]) for slot in op.attrs["slots"]]

    def carried(self, op):
        return (op.inputs[2],)             # mixes the values' coordinates over positions

    # ----- structural zeros: o = sum_s beta_s (q . Phi k_s) v_s (a product in q, k, v, beta; the decay never zeroes it)
    def forward_zero(self, op, z, pz):
        s = dict(zip(op.attrs["slots"], z))
        return s["q"] or s["k"] or s["v"] or s.get("beta", False)

    def backward_zero(self, op, z, pz):
        s = dict(zip(op.attrs["slots"], z))
        zq, zk, zv, zb = s["q"], s["k"], s["v"], s.get("beta", False)
        out = {"q": zk or zv or zb, "k": zq or zv or zb, "v": zq or zk or zb, "beta": zq or zk or zv,
               "decay": zq or zk or zv or zb}
        return [out[slot] for slot in op.attrs["slots"]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        product = [i for i, slot in enumerate(op.attrs["slots"]) if slot != "decay"]
        return any(d) and not (any(z0[i] for i in product) and any(z1[i] for i in product))

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        s = dict(zip(op.attrs["slots"], xs))
        # odd in q and v (linear) and in k (the state is odd in k: writes are linear in k, the erasure even)
        gates = provenance.par_generic(*(s[slot] for slot in ("beta", "decay") if slot in s))
        q, k = op.inputs[0], op.inputs[1]
        if not provenance.grows(q.dims[-1:]):
            return provenance.par_mul(provenance.par_mul(provenance.par_mul(s["q"], s["k"]), s["v"]), gates)
        coherent = q is k or not provenance.odd_product(s["q"], s["k"])
        if q is k:
            reason = "an operand with itself"
        elif coherent:
            shared = [key for key in provenance.shared_sources(s["q"], s["k"]) if not key.endswith(provenance.OWN)]
            reason = "q and k share " + (", ".join(shared) if shared else "no random source (deterministic)")
        else:
            reason = "odd under " + ", ".join(provenance.odd_sources(s["q"], s["k"]))
        sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, coherent, coherent, reason,
                                                             q is k))
        return provenance.par_mul(s["v"], gates)           # the scores' LLN limit is deterministic

    def change_coherence(self, op, trained, assumptions):
        q, k = op.inputs[0], op.inputs[1]
        if not provenance.grows(q.dims[-1:]):
            return None
        derived = Coherence.ALIGNED if (trained[q.name] or trained[k.name]) else Coherence.INDEPENDENT
        reason = "dq ~ S do, dk ~ G v: built from the state the scores read" if derived == Coherence.ALIGNED \
            else "q and k not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          assumptions.activation_alignment, reason)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        s = dict(zip(op.attrs["slots"], xs))
        return delta_rule(s["q"], s["k"], s["v"], s.get("decay"), s.get("beta"), erase=op.attrs["erase"])

    def predict(self, op, xs, ctx):
        """Init RMS under the CLT reading with every gate at its RMS (an approximation: the decay and beta are read as
        constants, the erasure is ignored, so this is an upper estimate): E[o^2] = dk q^2 k^2 v^2 beta^2 times the
        average over positions of sum_{d <= t} alpha^(2 d)."""
        s = dict(zip(op.attrs["slots"], xs))
        dk = ctx.numel(op.inputs[0].dims[-1:])
        beta = s["beta"][0] if "beta" in s else 1.0
        alpha = min(s["decay"][0], 1.0) if "decay" in s else 1.0
        T = ctx.seq_len or 1
        memory = sum(sum(alpha ** (2 * d) for d in range(t + 1)) for t in range(T)) / T
        return s["q"][0] * s["k"][0] * s["v"][0] * beta * math.sqrt(dk * memory), 0.0

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        return (delta_rule,)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        q, k, v = args[:3]

        def arg(index, key):
            if key in node.kwargs:
                return builder.val(node.kwargs[key])
            return args[index] if len(args) > index else None

        decay, beta = arg(3, "decay"), arg(4, "beta")
        (erase,) = set(builder.literal(node, 5, "erase", True))
        for value in (q, k, v, decay, beta):
            if value is not None and (not isinstance(value, Value) or value.tensor is None
                                      or [a.role for a in value.axes[:2]] != ["batch", "pos"]
                                      or any(a.role != "feat" for a in value.axes[2:])):
                raise FrontendError(f"{node.name}: delta_rule's inputs are (batch, positions, *features) tensors")
        y = builder.g.delta_rule(q.tensor, k.tensor, v.tensor, None if decay is None else decay.tensor,
                                 None if beta is None else beta.tensor, node.name, erase=bool(erase))
        return Value(y, list(v.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(
            conformance_graph, axes=("width",), optimizers=("adam", "muon"), tol=0.25,
            kwargs=(("base", {"in": 16, "d": 64, "heads": 2, "dk": 16, "dv": 16, "hv": 32, "out": 16}),
                    ("ratios", (1, 4, 16)), ("seq", 16), ("batch", 1), ("seeds", 3), ("gradient_scale", "init")),
            expected=((("delta", "W_out"),
                       "the readout's change after one step is ~ n^-1/2 (measured -0.6 to -0.7), not the engine's "
                       "Theta(1) from spectral propagation (W_out acting on the read's Theta(1) change, attained by "
                       "changes built by backprop through W_out^T): the read's change from its scores, sum_s dc_ts v_s, "
                       "lies in the span of the memory's few values, a random subspace of R^dv, so it overlaps W_out's "
                       "rows only by ~ (memory / dv)^1/2. The derived built part (`provenance.built_parts`) cannot see it: the "
                       "readout is the loss's only consumer, so its share is 0, and a built part keeps its size through "
                       "the read's pooling over the memory (a scalar score times a value: its dependence on W_out^T y "
                       "vanishes coordinatewise in the Tensor Programs limit, which the engine does not model). The K3 "
                       "regime (heads grow, head dim fixed) has no such deviation (tests/test_delta_rule.py)"),))


def conformance_graph() -> Graph:
    """A Kimi-Delta-Attention-like read along width: q, k L2-normalised over a growing head dim, a sigmoid write
    strength, a per-channel bounded decay. Without KDA's head-wise RMSNorm after the scan: at init the read of a short
    memory is a few Gaussian scores times values, so its per-head RMS does not concentrate over dv and the norm's
    1/RMS is heavy-tailed (its gradient's RMS is outlier-dominated, though its median follows the rule), which an RMS
    measurement cannot resolve."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads")
    dk, dv, hv, out = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("hv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, decay, beta, "o")
    y = g.reshape(o, (hv,), "merge")
    g.loss(g.linear(y, out, "W_out"))
    return g


def _parts(op, values) -> dict:
    """The op's inputs (or their scales / changes) by slot: q, k, v, and beta / decay when present."""
    return dict(zip(op.attrs["slots"], values))


def _sizes(op) -> tuple[Mono, Mono, Mono]:
    """(dk, dv, memory) as exponents."""
    return op.inputs[0].dims[-1].size, op.inputs[2].dims[-1].size, op.attrs["memory"]


def _scalar_decay(op) -> bool:
    slots = op.attrs["slots"]
    return "decay" in slots and op.inputs[slots.index("decay")].dims != op.inputs[0].dims


def _memory_gain(memory: Mono, how) -> Mono:
    """The gain of the sum over the memory's positions (claims.DELTA_RULE_READOUT_MOMENT): its count when aligned,
    its square root for uncorrelated terms."""
    return memory * DELTA_RULE_READOUT_MOMENT.coef(0 if how == Coherence.ALIGNED else 1, "size")


# ----- the torch-level function (frontend: autowrapped where a model calls it; executor: `DeltaRule.run`) ------------

def delta_rule(q, k, v, decay=None, beta=None, erase: bool = True):
    """The gated delta-rule scan in float32, a loop over positions vectorised over batch and heads.

    q, k: (B, T, *H, dk); v: (B, T, *H, dv); decay: (B, T, *H, dk) per channel, (B, T, *H) per head, or None (no
    decay); beta: (B, T, *H) or None (beta = 1). Returns (B, T, *H, dv):
        S_t = (I - e beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T,  o_t = S_t^T q_t  (e = erase)."""
    import torch
    B, T, dk, dv = q.shape[0], q.shape[1], q.shape[-1], v.shape[-1]
    lead = tuple(q.shape[2:-1])
    H = math.prod(lead)
    qf, kf = q.reshape(B, T, H, dk).float(), k.reshape(B, T, H, dk).float()
    vf = v.reshape(B, T, H, dv).float()
    af = None if decay is None else decay.reshape(B, T, H, -1).float()        # (..., dk) or (..., 1)
    bf = None if beta is None else beta.reshape(B, T, H, 1, 1).float()
    S = torch.zeros(B, H, dk, dv, dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        if af is not None:
            S = af[:, t].unsqueeze(-1) * S
        write = kf[:, t].unsqueeze(-1)                                         # (B, H, dk, 1)
        if bf is not None:
            write = bf[:, t] * write
        if erase:
            S = S - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], S).unsqueeze(-2)
        S = S + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], S))
    return torch.stack(outs, 1).reshape(B, T, *lead, dv).to(v.dtype)
