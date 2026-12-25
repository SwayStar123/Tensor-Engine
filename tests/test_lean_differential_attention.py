"""Differential test: area Attention's executable Lean ops (formal/TensorEngine/Ops/Attention.lean, evaluated on Float
by the `primcheck_attention` executable) against torch autograd of `tensor_engine.torch_ops` (float64).

The backward maps are compared with the gradients torch computes for the torch_ops functions GraphModel executes
(`torch.autograd.grad` of `contract`, `causal_softmax`, `sink_softmax`, `attend`), never with a reimplementation. Each torch
call runs on full multi-head tensors (lead dims, Tq != Tk, n_over > 1 flattening, extra value dims); the Lean ops
work on one head, so each head is one case. Helpers and tolerance: tests/lean_runner.py (|lean - torch| <=
1e-12 * (1 + |torch|); both sides agree up to summation-order rounding).

Cases that would expose a semantic difference: Tq != Tk (which operand is summed over which axis), the
factor (scaled once, not twice or never), nonzero incoming gradients at masked (k > q) positions (must
not leak into the score gradient), large score gaps (max shift), non-normalised weights for attend, and
the softmax map used as a Jacobian-vector product (the forward-mode derivative, `rules.delta`).

The convex reads (`Ops/ConvexRead.lean`) are compared with the torch functions GraphModel executes,
`primitives.pool.pool` and `primitives.depth_read.depth_read`, on full batched tensors, one Lean case per lane
(pool: a batch element and leading channels; depth_read: a position).
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.depth_read import KEY_EPS, depth_read
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.sink_softmax import sink_softmax

import torch

from tensor_engine import torch_ops
from tests.lean_runner import check, floats, randn, lean, requires_lean

pytestmark = requires_lean
PRIMCHECK = "primcheck_attention"


def _grads(out, inputs, grad_out):
    return torch.autograd.grad(out, inputs, grad_out)


def test_contract_backward(lean):
    g = torch.Generator().manual_seed(10)
    cases, refs = [], []
    # (Tq, Tk, lead dims, contracted dims, factor)
    for Tq, Tk, lead, over, factor in [(1, 1, (), (3,), 1.0), (4, 4, (2,), (8,), 0.125), (3, 5, (2,), (4,), 0.5),
                                       (6, 2, (), (2, 3), -1.5), (5, 5, (3,), (2, 2), 0.25)]:
        a = randn(g, 1, Tq, *lead, *over).requires_grad_()
        b = randn(g, 1, Tk, *lead, *over).requires_grad_()
        S = torch_ops.contract(a, b, len(over), factor)                    # (1, Tq, Tk, *lead)
        dS = randn(g, *S.shape)
        da, db = _grads(S, (a, b), dS)
        d = int(torch.tensor(over).prod())
        heads = [()] if not lead else [(h,) for h in range(lead[0])]
        for h in heads:
            dS_h = dS[(0, slice(None), slice(None), *h)]
            a_h = a.detach()[(0, slice(None), *h)].reshape(Tq, d)
            b_h = b.detach()[(0, slice(None), *h)].reshape(Tk, d)
            cases.append(["contractBackA", str(Tq), str(Tk), str(d), *floats(factor), *floats(dS_h), *floats(b_h)])
            refs.append(da[(0, slice(None), *h)].reshape(Tq, d))
            cases.append(["contractBackB", str(Tq), str(Tk), str(d), *floats(factor), *floats(dS_h), *floats(a_h)])
            refs.append(db[(0, slice(None), *h)].reshape(Tk, d))
    check(lean(cases), refs, "contract backward")
    # the comparison sees the factor (Tq != Tk cases already fix which axis each gradient sums over: a sum
    # over the wrong axis has the wrong shape)
    a = randn(g, 1, 3, 4).requires_grad_()
    b = randn(g, 1, 5, 4).requires_grad_()
    S = torch_ops.contract(a, b, 1, 0.5)
    dS = randn(g, *S.shape)
    da, _ = _grads(S, (a, b), dS)
    (got,) = lean([["contractBackA", "3", "5", "4", *floats(0.5), *floats(dS[0]), *floats(b.detach()[0])]])
    assert (got - (dS[0] @ b.detach()[0]).reshape(-1)).abs().max() > 1e-3            # factor not applied
    check([got], [da[0]], "contract backward with its factor")


def test_softmax_backward(lean):
    g = torch.Generator().manual_seed(11)
    cases, refs = [], []
    for T, heads, scale in [(1, 1, 1.0), (4, 1, 1.0), (7, 2, 3.0), (16, 1, 0.0), (5, 3, 0.5)]:
        s = randn(g, 1, T, T, heads, scale=scale).requires_grad_()
        P = causal_softmax(s)
        dP = randn(g, *P.shape)               # nonzero at the masked positions too: they must not leak
        (dS,) = _grads(P, (s,), dP)
        for h in range(heads):
            cases.append(["softmaxBack", str(T), *floats(s.detach()[0, :, :, h]), *floats(dP[0, :, :, h])])
            refs.append(dS[0, :, :, h])
    # large score gaps (the max shift matters numerically)
    s = torch.tensor([[[800.0, 0.0, 0.0], [800.0, -800.0, 0.0], [1.0, 2.0, 3.0]]], dtype=torch.float64,
                     requires_grad=True)
    P = causal_softmax(s)
    dP = randn(g, *P.shape)
    (dS,) = _grads(P, (s,), dP)
    cases.append(["softmaxBack", "3", *floats(s.detach()[0]), *floats(dP[0])])
    refs.append(dS[0])
    outs = lean(cases)
    check(outs, refs, "softmax backward")
    # every row of the score gradient sums to zero (claims.SOFTMAX_DERIVATIVE): its positive part to minus its
    # negative part (the sum itself is all rounding, where no bound has power)
    for out, ref in zip(outs, refs):
        T = ref.shape[0]
        rows = ref.view(T, T)
        check([out.view(T, T).clamp(min=0).sum(1)], [-rows.clamp(max=0).sum(1)], "softmax backward rows sum to zero",
              [rows.clamp(min=0).sum(1)])


def test_softmax_jacobian_vector_product(lean):
    """The same map is the softmax's forward-mode derivative (its Jacobian is symmetric): rules.delta uses it
    for a change of the scores."""
    g = torch.Generator().manual_seed(12)
    cases, refs, programs = [], [], []
    for T, heads in [(3, 1), (6, 2), (9, 1)]:
        s, ds = randn(g, 1, T, T, heads), randn(g, 1, T, T, heads)
        _, jvp = torch.func.jvp(causal_softmax, (s,), (ds,))
        scores = s.clone().requires_grad_()
        (vjp,) = torch.autograd.grad(causal_softmax(scores), scores, ds)    # the same map, on the recorded graph
        for h in range(heads):
            cases.append(["softmaxBack", str(T), *floats(s[0, :, :, h]), *floats(ds[0, :, :, h])])
            refs.append(jvp[0, :, :, h])
            programs.append(vjp[0, :, :, h])
    check(lean(cases), refs, "softmax jvp", programs)


def test_softmax_backward_uniform(lean):
    """At constant scores (init) row q's gradient is (dP_k - mean_{j<=q} dP_j) / (q + 1) on k <= q."""
    T = 6
    g = torch.Generator().manual_seed(13)
    s = torch.full((1, T, T), 0.7, dtype=torch.float64, requires_grad=True)
    P = causal_softmax(s)
    dP = randn(g, *P.shape)
    (dS,) = _grads(P, (s,), dP)
    (out,) = lean([["softmaxBack", str(T), *floats(s.detach()[0]), *floats(dP[0])]])
    check([out], [dS[0]], "softmax backward, uniform")
    for q in range(T):
        row = dP[0, q, : q + 1]
        expected = (row - row.mean()) / (q + 1)
        check([out.view(T, T)[q, : q + 1]], [expected], "softmax backward, uniform, in closed form", [dS[0, q, : q + 1]])
        assert bool((out.view(T, T)[q, q + 1:] == 0).all())


def test_sink_softmax_forward_and_backward(lean):
    """`sink_softmax` (causal) and its gradients to the scores and the sink logit (summed over the queries), per head:
    a sink below, near and far above the scores (the max shift over the row and its slot), nonzero incoming gradients
    at masked positions (they must not leak), and a dropped slot (the weights sum below 1, so the plain softmax's
    backward differs)."""
    g = torch.Generator().manual_seed(17)
    forward, back, refs_f, refs_b = [], [], [], []
    for T, heads, scale, sink in [(1, 1, 1.0, 0.0), (4, 2, 1.0, -3.0), (6, 3, 2.0, 0.5), (5, 1, 1.0, 900.0),
                                  (3, 2, 300.0, 0.0)]:
        s = randn(g, 1, heads, T, T, scale=scale).requires_grad_()
        b = (randn(g, heads) + sink).requires_grad_()
        P = sink_softmax(s, b, causal=True)
        dP = randn(g, *P.shape)
        dS, db = _grads(P, (s, b), dP)
        for h in range(heads):
            forward.append(["sinkSoftmax", str(T), *floats(s.detach()[0, h]), *floats(b.detach()[h])])
            refs_f.append(P.detach()[0, h])
            back.append(["sinkSoftmaxBack", str(T), *floats(s.detach()[0, h]), *floats(b.detach()[h]),
                         *floats(dP[0, h])])
            refs_b.append(torch.cat([dS[0, h].reshape(-1), db[h].reshape(1)]))
    check(lean(forward), refs_f, "sink softmax")
    outs = lean(back)
    check(outs, refs_b, "sink softmax backward")
    # the sink is seen: at a sink near the scores the plain softmax's backward is not the sink's
    T = 4
    s = randn(g, 1, 1, T, T).requires_grad_()
    dP = randn(g, 1, 1, T, T)
    (plain,) = _grads(causal_softmax(s.movedim(1, -1)), (s,), dP.movedim(1, -1))
    (got,) = lean([["sinkSoftmaxBack", str(T), *floats(s.detach()[0, 0]), *floats(0.0), *floats(dP[0, 0])]])
    assert (got[:-1] - plain[0, 0].reshape(-1)).abs().max() > 1e-3


def test_unmasked_sink_softmax_rows_are_the_last_causal_row(lean):
    """`sink_softmax` with causal=False (after a keymask; Tq != Tk): each torch row is the Lean causal row q = Tk - 1,
    which sees every key (the other rows' incoming gradient 0, so the sink gradient is that row's alone)."""
    g = torch.Generator().manual_seed(18)
    forward, back, refs_f, refs_b = [], [], [], []
    for Tq, Tk, sink in [(3, 5, 0.0), (6, 2, -1.0), (1, 4, 2.0)]:
        s = randn(g, 1, 2, Tq, Tk).requires_grad_()
        b = (randn(g, 2) + sink).requires_grad_()
        P = sink_softmax(s, b)
        dP = randn(g, *P.shape)
        dS = torch.autograd.grad(P, s, dP, retain_graph=True)[0]
        for h in range(2):
            for q in range(Tq):
                rows, grads = torch.zeros(Tk, Tk, dtype=torch.float64), torch.zeros(Tk, Tk, dtype=torch.float64)
                rows[-1], grads[-1] = s.detach()[0, h, q], dP[0, h, q]
                forward.append(["sinkSoftmax", str(Tk), *floats(rows), *floats(b.detach()[h])])
                refs_f.append(P.detach()[0, h, q])
                back.append(["sinkSoftmaxBack", str(Tk), *floats(rows), *floats(b.detach()[h]), *floats(grads)])
                (db,) = torch.autograd.grad(P[0, h, q], b, dP[0, h, q], retain_graph=True)
                refs_b.append(torch.cat([dS[0, h, q], db[h].reshape(1)]))
    # the last row (and, after it, the sink gradient) of each Lean output
    check([out[-len(ref):] for out, ref in zip(lean(forward), refs_f)], refs_f, "unmasked sink softmax")
    check([out[-len(ref):] for out, ref in zip(lean(back), refs_b)], refs_b, "unmasked sink softmax backward")


def test_attend_backward(lean):
    g = torch.Generator().manual_seed(14)
    cases, refs = [], []
    # (Tq, Tk, lead dims of p, value dims after the lead dims)
    for Tq, Tk, lead, rest in [(1, 1, (), (3,)), (4, 4, (2,), (5,)), (3, 6, (2,), (4,)), (5, 2, (), (2, 3)),
                               (4, 4, (3,), (2, 2))]:
        p = randn(g, 1, Tq, Tk, *lead).requires_grad_()                   # non-normalised weights
        v = randn(g, 1, Tk, *lead, *rest).requires_grad_()
        out = attend(p, v)                                      # (1, Tq, *lead, *rest)
        grad = randn(g, *out.shape)
        dp, dv = _grads(out, (p, v), grad)
        d = int(torch.tensor(rest).prod())
        heads = [()] if not lead else [(h,) for h in range(lead[0])]
        for h in heads:
            g_h = grad[(0, slice(None), *h)].reshape(Tq, d)
            v_h = v.detach()[(0, slice(None), *h)].reshape(Tk, d)
            p_h = p.detach()[(0, slice(None), slice(None), *h)]
            cases.append(["attendBackP", str(Tq), str(Tk), str(d), *floats(g_h), *floats(v_h)])
            refs.append(dp[(0, slice(None), slice(None), *h)])
            cases.append(["attendBackV", str(Tq), str(Tk), str(d), *floats(p_h), *floats(g_h)])
            refs.append(dv[(0, slice(None), *h)].reshape(Tk, d))
    check(lean(cases), refs, "attend backward")


def test_pool_forward(lean):
    """Blocks with trailing positions dropped, r = 1 (the identity), several leading channel dims, the positional bias,
    overlap (block 0's previous half masked, later blocks reading 2r slots) and large logit gaps (the max shift)."""
    g = torch.Generator().manual_seed(15)
    cases, refs = [], []
    # (T, ratio, channel dims, overlap, bias, logit scale)
    for T, r, dims, overlap, biased, scale in [(7, 3, (4,), False, True, 1.0), (6, 2, (2, 3), False, False, 1.0),
                                               (5, 1, (3,), False, True, 1.0), (8, 2, (2, 4), True, True, 1.0),
                                               (9, 3, (6,), True, False, 30.0), (4, 4, (2,), True, True, 1.0)]:
        v, z = randn(g, 2, T, *dims), randn(g, 2, T, *dims, scale=scale)
        b = randn(g, r, *dims) if biased else None
        out = pool(v, z, r, b, overlap)                              # (2, T // r, *dims[:-1], D or D / 2)
        lead, D = dims[:-1], dims[-1]
        bias = torch.zeros(r, *dims, dtype=torch.float64) if b is None else b
        for bi in range(2):
            for c in [()] if not lead else [(c,) for c in range(lead[0])]:
                lane = (bi, slice(None), *c)
                args = [*floats(v[lane]), *floats(z[lane]), *floats(bias[(slice(None), *c)])]
                cases.append(["poolOverlap", str(T), str(r), str(D // 2), *args] if overlap
                             else ["pool", str(T), str(r), str(D), *args])
                refs.append(out[lane])
    check(lean(cases), refs, "pool")


def test_depth_read_forward(lean):
    """Depth 1, with and without the partial sum, several feature dims, a zero query (uniform weights), a large query
    (peaked weights), and sources tiny enough (and zero) that the keys' eps matters."""
    g = torch.Generator().manual_seed(16)
    cases, refs = [], []
    # (stack depth, partial, feature dims, query scale, source scale of the first entry)
    for S, partial, feats, qs, tiny in [(1, False, (4,), 1.0, 1.0), (1, True, (3,), 1.0, 1.0),
                                        (3, True, (2, 3), 1.0, 1.0), (4, False, (5,), 0.0, 1.0),
                                        (2, True, (4,), 20.0, 1.0), (3, True, (4,), 1.0, 1e-7),
                                        (2, False, (3,), 1.0, 0.0)]:
        stack = randn(g, 2, 3, S, *feats)
        stack[:, :, 0] *= tiny
        part = randn(g, 2, 3, *feats) if partial else None
        query = randn(g, *feats, scale=qs)
        out = depth_read(stack, query, part)                         # (2, 3, *feats)
        F = int(torch.tensor(feats).prod())
        for bi in range(2):
            for t in range(3):
                p = part[bi, t].reshape(1, F) if partial else torch.zeros(0, F, dtype=torch.float64)
                cases.append(["depthRead", str(S), str(int(partial)), str(F), *floats(KEY_EPS),
                              *floats(stack[bi, t].reshape(S, F)), *floats(p), *floats(query)])
                refs.append(out[bi, t])
    check(lean(cases), refs, "depth_read")
