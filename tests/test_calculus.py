"""Optimizer calculus: rules of any optimizer from its gradient transform, against Qiu et al. 2025 Table 1."""
import pytest

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Orthogonal, Rotated

from .models import deep_transformer, mlp

n = lambda p: Mono.of(width=p)  # noqa: E731
MATRICES = ("W_in", "W_h1", "W_out")


def test_chains_give_the_classic_closed_forms():
    """The rules the hand-written SGD / Adam / Muon classes encoded, now derived by chains (muP gauge,
    multiplier 1): Adam lr = mu, eps = grad; SGD lr = mu - grad; Muon (matrices) lr = mu + max(fi, fo)/2
    with Adam for vectors; Lion as Adam with no eps anywhere."""
    for graph in (mlp(), deep_transformer()):
        for opt in (SGD, ADAM, MUON, LION):
            d = derive_for(graph, opt, init_independent_of=("depth",))
            rules = parameterize(d, opt)
            for name, r in d.params.items():
                fi, fo, matrix = r.param.fan_in, r.param.fan_out, r.param.is_matrix
                lr = {"sgd": r.mu - r.grad, "adam": r.mu, "lion": r.mu,
                      "muon": r.mu + fi.max(fo) / 2 if matrix else r.mu}[opt.name]
                eps = {"sgd": None, "adam": r.grad, "lion": None,
                       "muon": r.grad + (fi + fo) / 2 if matrix else r.grad}[opt.name]
                assert rules[name].lr == lr, (opt.name, name)
                assert rules[name].eps == eps, (opt.name, name)


def test_rank_one_orthogonal_keeps_muons_lr():
    """A rank-one orthogonalised update (one unit singular value) has smaller entries but is aligned,
    so the stored update size moves with it: the lr is sqrt(fan_out / fan_in) either way."""
    one = Chain(Orthogonal(rank="one"), "muon_rank_one")
    graph = mlp(biases=False)
    full, rank_one = (parameterize(derive_for(graph, o), o) for o in (MUON, one))
    for w in MATRICES:
        assert full[w].lr == rank_one[w].lr, (w, full[w].lr, rank_one[w].lr)


# Qiu et al. 2025, Table 1 (width, unblocked): eta and eps per layer as functions of (d_in, d_out).
def table(eta, eps):
    fans = {"W_in": (ONE_, n(1)), "W_h1": (n(1), n(1)), "W_out": (n(1), ONE_)}   # (d_in, d_out)
    return {w: (eta(*fans[w]), None if eps is None else eps(*fans[w])) for w in MATRICES}


ONE_ = Mono()
TABLE = {
    "sgd": table(lambda i, o: o - i, None),
    "adam": table(lambda i, o: -i, lambda i, o: -o),
    "lion": table(lambda i, o: -i, None),
    "muon": table(lambda i, o: (o - i) / 2, lambda i, o: (i - o) / 2),
    "shampoo": table(lambda i, o: (o - i) / 2, lambda i, o: i - o),        # (d_out/d_in)^(1 - 1/2), eps d_in/d_out
    "shampoo2": table(lambda i, o: ONE_, lambda i, o: i - o),              # (d_out/d_in)^0
    "soap": table(lambda i, o: (o - i) / 2, lambda i, o: (i - o) / 2),
    "soap_left": table(lambda i, o: o / 2 - i, lambda i, o: -o / 2),       # sqrt(b_out)/d_in, sqrt(b_out)/d_out
    "adafactor": table(lambda i, o: -i, lambda i, o: -o * 2),              # eps1 added to g^2
}
CHAINS = {"sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON, "shampoo": SHAMPOO, "shampoo2": SHAMPOO2,
          "soap": SOAP, "soap_left": Chain(Rotated(True, False), "soap_left"), "adafactor": ADAFACTOR}


@pytest.mark.parametrize("name", sorted(TABLE))
def test_width_rules_match_qiu_et_al_table_1(name):
    opt = CHAINS[name]
    rules = parameterize(derive_for(mlp(biases=False), opt), opt)
    for w, (eta, eps) in TABLE[name].items():
        assert rules[w].lr == eta, (name, w, rules[w].lr, eta)
        assert rules[w].eps == eps, (name, w, rules[w].eps, eps)


def test_depth_rules_match_qiu_et_al_appendix_c():
    """alpha = 1 branches, blocks' gradients ~ 1/L: Adam, Muon, SOAP lrs have no L factor, their eps
    ~ 1/L; Shampoo's eps is in squared units, ~ 1/L^2, and its lr ~ L^(1 - 2(e_L + e_R))."""
    graph = deep_transformer()
    for opt, eps_depth, lr_depth in ((ADAM, -1, 0), (MUON, -1, 0), (SOAP, -1, 0), (SHAMPOO, -2, 0), (SHAMPOO2, -2, -1)):
        rules = parameterize(derive_for(graph, opt, init_independent_of=("depth",)), opt)
        for w in ("W_q", "W_up", "W_down"):
            assert rules[w].lr.get("depth") == lr_depth, (opt.name, w, rules[w].lr)
            assert rules[w].eps.get("depth") == eps_depth, (opt.name, w, rules[w].eps)


def test_normalising_is_derived_from_the_transform():
    assert not SGD.normalises_gradient and not SHAMPOO2.normalises_gradient
    assert all(o.normalises_gradient for o in (ADAM, LION, MUON, SHAMPOO, SOAP, ADAFACTOR))


def test_blocked_preconditioners_match_qiu_et_al():
    """Fixed-size blocks: Shampoo eta = (d_out/d_in)^(1 - e) / n_blk^e with n_blk = d_in d_out (b fixed),
    e = e_L + e_R; e = 1/2 gives Adam's 1/d_in. Blocked SOAP (fixed b): eta = 1/d_in, eps = 1/d_out."""
    from tensor_engine.calculus import Kronecker
    one = Mono()
    for opt, eta, eps in (
        (Chain(Kronecker(0.25, 0.25, block=(one, one))), lambda i, o: -i, lambda i, o: -o * 2),
        (Chain(Kronecker(0.5, 0.5, block=(one, one))), lambda i, o: -(i + o), lambda i, o: -o * 2),  # 1/(d_in d_out)
        (Chain(Rotated(True, True, block=(one, one))), lambda i, o: -i, lambda i, o: -o),
    ):
        rules = parameterize(derive_for(mlp(biases=False), opt), opt)
        fans = {"W_in": (ONE_, n(1)), "W_h1": (n(1), n(1)), "W_out": (n(1), ONE_)}
        for w, (i, o) in fans.items():
            assert rules[w].lr == eta(i, o), (opt.transform, w, rules[w].lr)
            assert rules[w].eps == eps(i, o), (opt.transform, w, rules[w].eps)


def test_full_rank_shampoo_and_soap_are_orthogonalisation():
    """With many positions per batch (full-rank gradients) Shampoo(1/4, 1/4) and two-sided SOAP both
    normalise every singular value: they have Muon's learning rates, and on a sphere HyperP's
    width-independent angle for hidden matrices (rank one they would need n^-1/2)."""
    from tensor_engine import Sphere
    from tensor_engine.calculus import Kronecker
    muon = parameterize(derive_for(deep_transformer(), MUON, init_independent_of=("depth",)), MUON)
    for t in (Kronecker(0.25, 0.25, rank="full"), Rotated(True, True, rank="full")):
        opt = Chain(t)
        rules = parameterize(derive_for(deep_transformer(), opt, init_independent_of=("depth",)), opt)
        for w in ("embed", "W_q", "W_down", "unembed"):
            assert rules[w].lr == muon[w].lr, (t, w)
        sphere = Sphere(opt)
        on_sphere = parameterize(derive_for(deep_transformer(), sphere, init_independent_of=("depth",)), sphere)
        assert on_sphere["W_q"].lr.get("width") == 0


def test_grafting_matches_qiu_et_al():
    """Q1#Q2: eta as Q1; grafting eps (1/eta_Q2) sqrt(d_out/d_in). Adam#Shampoo: eta = 1/d_in, and
    Shampoo's eta is sqrt(d_out/d_in), so eps is width-independent."""
    from tensor_engine.calculus import Elementwise, Grafted, Kronecker
    opt = Chain(Grafted(Elementwise(), Kronecker(0.25, 0.25)))
    rules = parameterize(derive_for(mlp(biases=False), opt), opt)
    fans = {"W_in": (ONE_, n(1)), "W_h1": (n(1), n(1)), "W_out": (n(1), ONE_)}
    for w, (i, o) in fans.items():
        assert rules[w].lr == -i, w
        assert rules[w].eps == -(o - i) / 2 + (o - i) / 2, w
