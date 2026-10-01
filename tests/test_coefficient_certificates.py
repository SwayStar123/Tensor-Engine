"""Coefficient certificates (`tensor_engine/claims/coefficient_certificates.py`, claim `coefficient_certificate`).

For each certified derivation, the limiting coefficient of every witness path's attained term the engine can compute
is certified nonzero over a box of configurations by exact interval arithmetic, checked by the Lean kernel
(formal/TensorEngine/Proofs/Coefficients/<Name>.lean, built by `tests/test_claims.py -k Coefficients`). Here: the files
are current, the certificates verify in exact arithmetic, perturbed certificates are rejected, an interval containing 0
is reported undetermined (never forced), the readings agree with the engine's exponents, the not-certified targets and
their reasons are the expected ones, and (validation, never an input) the coefficients match or lower-bound what the
executed model does at step 1."""
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine.claims import coefficient_certificates as cc
from tensor_engine.parameterize import parameterize

Q = Fraction
CERTS = {name: cc.certify(name) for name in cc.CERTIFIED}


@pytest.mark.parametrize("name", cc.CERTIFIED)
def test_certificate_files_are_current(name):
    path = cc.CERT_DIR / f"{name}.lean"
    assert path.exists() and path.read_text(encoding="utf-8") == cc.lean_file(name), \
        f"{path.name} is stale: run `python -m tensor_engine.claims.coefficient_certificates --write`"


def test_no_stale_certificate_files():
    expected = {"Check.lean", "Atoms.lean"} | {f"{name}.lean" for name in cc.CERTIFIED}
    assert {p.name for p in cc.CERT_DIR.glob("*.lean")} == expected


@pytest.mark.parametrize("name", cc.CERTIFIED)
def test_certificates_verify_exactly(name):
    _, _, tgts, cert = CERTS[name]
    assert cert.coefs and cc.verify(cert) == []
    certified = [t for t in tgts if t.certified]
    assert len(cert.coefs) == sum(len(t.entries) for t in certified)
    for t in certified:
        for (lo, hi), e in zip(t.intervals, t.entries):
            assert lo > 0, (t.target, e.label)          # mean squares and side conditions: positive
        assert t.step == (0 if t.target.startswith("sigma") else 1)


@pytest.mark.parametrize("name", cc.CERTIFIED)
def test_the_box_contains_the_executed_defaults(name):
    _, _, _, cert = CERTS[name]
    defaults = {"eta": Q(1, 100), "eps": Q(1, 10 ** 12), "eps_norm": Q(1, 10 ** 12), "std": Q(1), "gain": Q(1),
                "size": Q(64), "classes": Q(10), "keys": Q(16), "ns_gain": Q(7, 10)}
    for n, (lo, hi) in cert.box.items():
        assert lo <= defaults[cc.kind_of(n)] <= hi, n


# ----- negative controls (the same checks as Lean's `check`; the Lean files carry two kernel-checked ones) ------

def test_perturbed_certificates_are_rejected():
    _, _, _, cert = CERTS["MlpSgd"]
    label, expr, (lo, hi) = cert.coefs[0]
    for bound in ((hi * 2, hi * 3), (lo, (lo + hi) / 3), (-hi, hi)):
        bad = cc.Certificate(cert.names, cert.box, [(label, expr, bound)])
        assert cc.verify(bad), bound
    # a sqrt atom whose carried enclosure is wrong makes the evaluation fail
    _, _, _, adam = CERTS["MlpAdam"]
    label, expr, bound = next(c for c in adam.coefs if "('sqrt'" in repr(c[1]))

    def break_sqrt(e):
        if e[0] == "sqrt":
            return ("sqrt", e[1], (e[2][1] * 2, e[2][1] * 3))
        return (e[0],) + tuple(break_sqrt(x) if isinstance(x, tuple) else x for x in e[1:])
    assert cc.verify(cc.Certificate(adam.names, adam.box, [(label, break_sqrt(expr), bound)]))


def test_gaussian_moment_atoms_are_used_and_checked():
    """tanh / silu / sigmoid MLPs: their coefficients use Gaussian-moment atoms (act_lower brackets), and a wrong
    carried bracket fails the check."""
    for name, moment in (("MlpTanhAdam", "tanh_sq"), ("MlpSiluSgd", "silu_d"), ("MlpSigmoidMuon", "sigmoid_sq")):
        _, _, _, cert = CERTS[name]
        assert any(f"('gauss', '{moment}'" in repr(c[1]) for c in cert.coefs), name
        text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
        assert ".atom (.gauss ." in text
    _, _, _, cert = CERTS["MlpTanhAdam"]
    label, expr, bound = next(c for c in cert.coefs if "('gauss'" in repr(c[1]))

    def break_gauss(e):
        if e[0] == "gauss":
            return ("gauss", e[1], e[2], (e[3][1] * 2 + 1, e[3][1] * 3 + 2))
        return (e[0],) + tuple(break_gauss(x) if isinstance(x, tuple) and x and isinstance(x[0], str) else x
                               for x in e[1:])
    assert cc.verify(cc.Certificate(cert.names, cert.box, [(label, break_gauss(expr), bound)]))


def test_lean_files_carry_negative_controls():
    for name in cc.CERTIFIED:
        text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
        assert "theorem checks : check certificate = true := by decide +kernel" in text
        assert "theorem rejects_wrong_bound" in text and "theorem rejects_bound_with_zero" in text


def test_an_empty_box_is_rejected():
    _, _, _, cert = CERTS["MlpSgd"]
    box = dict(cert.box)
    box[cert.names[0]] = (Q(1), Q(0))
    assert cc.verify(cc.Certificate(cert.names, box, cert.coefs))
    text = (cc.CERT_DIR / "MlpSgd.lean").read_text(encoding="utf-8")
    assert "theorem rejects_empty_box" in text


def test_coherent_init_outputs_have_no_reading():
    """A linear output the derivation reads as a coherent sum at init (`Assumptions.init_coherent`, e.g. weight
    reuse) gets no CLT reading, so nothing downstream is certified from it."""
    import dataclasses
    _, d, _, _ = CERTS["MlpSgd"]
    coherent = dataclasses.replace(d, assumptions=dataclasses.replace(d.assumptions, init_coherent=("W_h1",)))
    cfg = cc.Config(d.graph, coherent, parameterize(d, cc._optimizers()["MlpSgd"]))
    fwd = cc.forward_readings(cfg)
    assert isinstance(fwd["W_h1"], cc.Unavailable) and "coherent init" in fwd["W_h1"].reason
    assert isinstance(fwd["h1"], cc.Unavailable)
    assert not isinstance(fwd["h0"], cc.Unavailable)


def test_an_interval_containing_zero_is_undetermined_not_forced():
    t = cc.Target("mu[x]", 1, [], [cc.Entry("eta - 1", cc.sub(cc.theta("eta"), cc.lit(1)))])
    cert = cc.build([t])
    assert not t.certified and t.reason.startswith("undetermined")
    assert cert.coefs == []
    # a side condition must be positive, not merely nonzero
    t = cc.Target("mu[y]", 1, [], [cc.Entry("main", cc.theta("eta")),
                                   cc.Entry("side", cc.neg(cc.theta("eta")), side=True)])
    cc.build([t])
    assert not t.certified


# ----- what is certified, and why the rest is not ------------------------------------------------------------

MLP_ALL = {"sigma[W_in]", "mu[W_in]", "mu[b_in]", "sigma[W_h1]", "mu[W_h1]", "mu[b_h1]", "mu[W_out]", "mu[b_out]"}
EXPECTED = {
    "MlpSgd": MLP_ALL,
    "MlpAdam": MLP_ALL,
    "MlpMuon": MLP_ALL,
    "MlpTanhAdam": MLP_ALL,
    "MlpSiluSgd": MLP_ALL,
    "MlpSigmoidMuon": MLP_ALL,
    "DeepTransformerAdam": {"sigma[embed]", "sigma[ln_attn]", "sigma[W_q]", "sigma[W_k]", "sigma[W_v]", "sigma[W_o]",
                            "sigma[ln_mlp]", "sigma[W_up]", "sigma[ln_f]", "mu[ln_f]", "mu[unembed]"},
}


@pytest.mark.parametrize("name", cc.CERTIFIED)
def test_certified_targets(name):
    _, _, tgts, _ = CERTS[name]
    assert {t.target for t in tgts if t.certified} == EXPECTED[name]


def test_reasons_for_what_is_not_certified():
    reasons = {(name, t.target): t.reason for name in cc.CERTIFIED for t in CERTS[name][2] if not t.certified}
    # the muP readout init binds through the change of a relu layer (local row): not a closed form
    for name in ("MlpSgd", "MlpAdam", "MlpMuon", "MlpTanhAdam", "MlpSiluSgd", "MlpSigmoidMuon"):
        assert "local row 'term of Dlocal[W_out]'" in reasons[(name, "sigma[W_out]")]
    dt = {t: r for (n, t), r in reasons.items() if n == "DeepTransformerAdam"}
    assert "depth_alignment" in dt["alpha[res_attn]"] and "depth_alignment" in dt["alpha[res_mlp]"]
    assert "requirement row" in dt["alpha[scores]"]
    assert "gelu forward" in dt["sigma[W_down]"]
    assert "norm over fixed dims ['head_dim']" in dt["sigma[q_norm]"]
    assert "norm backward" in dt["mu[W_up]"]
    assert "a sum over 2 uses" in dt["mu[W_q]"]


def test_report_lists_every_target():
    for name in cc.CERTIFIED:
        _, _, tgts, cert = CERTS[name]
        text = cc.format_report(name, tgts, cert)
        for t in tgts:
            assert t.target in text


# ----- the readings agree with the engine's exponents ---------------------------------------------------------

@pytest.mark.parametrize("name", cc.CERTIFIED)
def test_readings_have_the_engines_exponents(name):
    """The engine's exponents are upper bounds: no reading's mean-square exponent exceeds twice the engine's forward /
    gradient exponent, and the readings attain it on most tensors (the exceptions are, e.g., a zero-init bias's
    output, whose engine scale includes the bias's grown size)."""
    _, d, _, _ = CERTS[name]
    rules = parameterize(d, cc._optimizers()[name])
    cfg = cc.Config(d.graph, d, rules)
    fwd = cc.forward_readings(cfg)
    bwd = cc.backward_readings(cfg, fwd)
    checked, equal = 0, 0
    for readings, engine in ((fwd, d.forward), (bwd, d.grad)):
        for t, r in readings.items():
            if isinstance(r, cc.Unavailable) or engine.get(t) is None:
                continue
            twice = engine[t] * 2
            assert r.ms.x == twice or cc._dominated(r.ms.x, twice), (t, r.ms.x, twice)
            checked += 1
            equal += r.ms.x == twice
    assert checked >= 8 and equal >= checked - 2


# ----- validation against the executed model (CPU; never an input to a certificate) ------------------------------

def _run(name, base, ratios, base_depth, tokens, loss_at_last):
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    _, d, tgts, cert = CERTS[name]
    optimizer = cc._optimizers()[name]
    model = GraphModel(d.graph, d, parameterize(d, optimizer), Shape(base, ratios, base_depth))
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-12, optimizer=optimizer))
    (logits,), rec = model(tokens, record=True)
    vocab = logits.shape[-1]
    target = torch.randint(0, vocab, (1,))
    loss = F.cross_entropy(logits[:, -1] if loss_at_last else logits[0], target)
    inputs = {}
    for op in d.graph.ops:
        if op.param is not None and op.kind in ("linear", "norm"):
            src = op.inputs[0].name
            x = rec[src][-1] if src in rec else                 F.one_hot(tokens, model.shape.size(d.graph, op.inputs[0].dims[0].name)).float()
            inputs[op.param.name] = x[0, -1].detach().clone()
    before = {k: v.detach().clone() for k, v in model.params.items()}
    loss.backward()
    opt.step()
    out = {}
    for t in tgts:
        if not t.certified:
            continue
        kind, p = t.target[:-1].split("[")
        op = cc._op_of(d.graph, p)
        if kind == "sigma":
            out[t.target] = sum(r.pow(2).mean().item() for r in rec[op.output.name]) / len(rec[op.output.name])
            continue
        k = model.multiplier(p)
        dw = (model.params[f"{p}__0"] - before[f"{p}__0"]) * k
        if op.kind == "linear":
            change = inputs[p] @ dw.T
        elif op.kind == "bias":
            change = dw
        else:                                   # norm gain: dg * x_hat, x_hat = output / gain
            change = dw * rec[op.output.name][-1][0, -1].detach() / (before[f"{p}__0"] * k)
        out[t.target] = change.pow(2).mean().item()
    return out


def _measure(name, seeds, vocab_in, positions, **kw):
    sums = {}
    for seed in range(seeds):
        torch.manual_seed(seed)
        tokens = torch.randint(0, vocab_in, (1, positions))
        for t, v in _run(name, tokens=tokens, **kw).items():
            sums[t] = sums.get(t, 0.0) + v / seeds
    return sums


def _predicted(name, keys=16):
    _, _, tgts, cert = CERTS[name]
    point = cc.point_of(cert.names)
    point.update({"keys": float(keys), "size[head_dim]": 1.0})
    return {t.target: (cc.value(t.entries[0].expr, point), t.exact) for t in tgts if t.certified}


@pytest.mark.parametrize("name", ["MlpSgd", "MlpAdam", "MlpMuon", "MlpTanhAdam", "MlpSiluSgd", "MlpSigmoidMuon"])
def test_mlp_coefficients_match_the_executed_first_step(name):
    """One sample, one position, base sizes 64 (in, hidden) and 10 classes, base lr 1e-2, at width ratio 8. SGD's
    coefficients are exact (within sampling error); Adam's are lower bounds; Muon's are exact given the
    Newton-Schulz gain s (the point uses s = 1), so measured / predicted is s^2, inside the band [0.68^2, 1.21^2].
    24 seeds: one input column sets the hidden scale, so a few seeds fluctuate by ~15%."""
    measured = _measure(name, seeds=24, base={"in": 64, "hidden": 64, "out": 10}, ratios={"width": 8.0},
                        base_depth={}, loss_at_last=False, vocab_in=64, positions=1)
    for target, (pred, exact) in _predicted(name).items():
        ratio = measured[target] / pred
        muon_matrix = name in ("MlpMuon", "MlpSigmoidMuon") and target.startswith("mu[W")
        if muon_matrix:
            assert 0.68 ** 2 * 0.9 <= ratio <= 1.21 ** 2 * 1.1, (target, ratio)
        elif exact:
            assert 0.85 <= ratio <= 1.18, (target, ratio)
        else:
            assert ratio >= 0.95, (target, ratio)


def test_transformer_coefficients_lower_bound_the_executed_model():
    """Deep transformer (Adam): 16 positions, loss at the last one, base width 64 (heads of size 1), 10 tokens, width
    ratio 4. Every certified coefficient is a lower bound (or exact) on the measured mean square."""
    base = {"vocab": 10, "d_model": 64, "heads": 64, "head_dim": 1, "d_ff": 64}
    measured = _measure("DeepTransformerAdam", seeds=4, base=base, ratios={"width": 4.0, "depth": 1.0},
                        base_depth={"stream": 2}, loss_at_last=True, vocab_in=10, positions=16)
    for target, (pred, exact) in _predicted("DeepTransformerAdam").items():
        assert measured[target] / pred >= 0.95, (target, measured[target], pred)


def test_lower_bounds_and_exact_flags():
    for name in ("MlpSgd", "MlpSiluSgd"):
        _, _, tgts, _ = CERTS[name]
        assert all(t.exact for t in tgts if t.certified)
    for name in ("MlpAdam", "DeepTransformerAdam", "MlpTanhAdam"):
        _, _, tgts, _ = CERTS[name]
        assert all(not t.exact for t in tgts if t.certified and t.target.startswith("mu"))
