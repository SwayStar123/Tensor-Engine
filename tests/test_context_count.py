"""context_count: the context axis's joint count law, checked against its definitions and closed forms, and the
coefficients and refusals it gives a causal attention block along seq."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine import context_count as cc
from tensor_engine.exponents import Mono
from tensor_engine.graph import DENSE
from tensor_engine.sde import Undetermined

SEQ, FIXED = Mono.of(seq=1), Mono()


def test_the_count_is_the_joint_gram_statistic_of_one_sequences_gradient():
    rng = np.random.default_rng(0)
    x, g = rng.normal(size=(12, 5)) + 0.7, rng.normal(size=(12, 3))
    gradient = g.T @ x
    joint = 12 * np.sum(np.square(x).sum(1) * np.square(g).sum(1)) / np.sum(gradient ** 2)
    assert cc.inverse_count(x @ x.T, g @ g.T) == pytest.approx(1 / joint, rel=1e-12)


def test_a_lookup_fed_use_whose_cotangent_depends_on_its_token_exceeds_the_product_of_coherences():
    # ids uniform over V, one-hot inputs (E K_x off the diagonal: 1 / V); cotangent a token part of energy share a plus
    # fresh noise (E K_g off the diagonal: a / V, but a given one id): the joint coherence is a / V, the product a / V^2
    vocab, share, length = 16, 0.5, 64

    def kernel(off):
        return np.full((length, length), off) + np.eye(length) * (1 - off)
    joint = cc.inverse_count(kernel(share / vocab), np.ones((length, length)))
    product = cc.inverse_count(kernel(1 / vocab), kernel(share / vocab))
    assert joint - 1 / length == pytest.approx(vocab * (product - 1 / length), rel=1e-12)


def test_the_centred_overlap_is_p_minus_twice_the_mean_square_row_plus_the_mean_squared():
    rng = np.random.default_rng(1)
    a, b = (lambda m: m @ m.T)(rng.normal(size=(9, 4)) + 1.3), (lambda m: m @ m.T)(rng.normal(size=(9, 6)) - 0.4)
    h = np.eye(9) - np.ones((9, 9)) / 9
    assert cc.centred_overlap(a, b) == pytest.approx(np.trace(h @ a @ h @ b) / 81, rel=1e-12)
    r, m = a.mean(1), a.mean()
    assert cc.centred_overlap(a, a) == pytest.approx(np.mean(a * a) - 2 * np.mean(r * r) + m * m, rel=1e-12)
    assert np.allclose(cc.centred(a), h @ a @ h)


def test_the_alignment_decomposition_is_the_joint_law_on_a_mixed_input_kernel():
    rng = np.random.default_rng(2)
    length, phi = 10, 0.3
    signal = np.ones((length, length))                  # one shared direction: count 1
    noise = np.eye(length)                              # fresh per use: count T
    kg = (lambda m: m @ m.T)(rng.normal(size=(length, 3)))
    kg = kg / np.sqrt(np.outer(np.diag(kg), np.diag(kg)))  # unit diagonal
    mixed = phi * signal + (1 - phi) * noise
    r_s, r_nu = 1 / cc.inverse_count(signal, kg), 1 / cc.inverse_count(noise, kg)
    assert cc.inverse_count(mixed, kg) == pytest.approx(cc.alignment_inverse(phi, r_s, r_nu), rel=1e-12)
    assert cc.alignment_inverse(phi, r_s, r_nu, batch=8) == pytest.approx(
        cc.alignment_inverse(phi, r_s, r_nu) + 2 * phi / 8, rel=1e-12)


@pytest.mark.parametrize("length,rho", [(4, 0.01), (100, 0.01), (10_000, 0.01), (50, 0.5)])
def test_the_equicorrelated_count_lies_within_a_factor_two_of_its_level(length, rho):
    count = cc.equicorrelated_count(length, rho)
    kernel = np.full((length, length), rho) + np.eye(length) * (1 - rho) if length <= 100 else None
    if kernel is not None:
        assert 1 / cc.inverse_count(kernel, np.ones((length, length))) == pytest.approx(count, rel=1e-12)
    level = min(length, 1 / rho)
    assert level / 2 <= count <= level


def test_the_causal_value_count_is_log_squared_over_three_zeta_three():
    length = 1_000_000
    w = cc.causal_value_weights(length)
    harmonic = float(np.sum(1 / np.arange(1, length + 1)))
    assert w.sum() == pytest.approx(harmonic, rel=1e-12)            # sum_j sum_{i >= j} 1 / i^2 = H_T
    # sum_j w_j^2 = zeta(3) + 2 sum_k H_{k-1} / k^2 -> 3 zeta(3); truncating at T drops less than (2 H_T + 3) / (T - 1)
    assert 0 < 3 * cc.ZETA3 - np.square(w).sum() < (2 * harmonic + 3) / (length - 1)
    assert cc.participation(w) == pytest.approx(harmonic ** 2 / (3 * cc.ZETA3), rel=1e-5)
    assert cc.causal_value_count(length) / cc.participation(w) == pytest.approx(
        math.log(length) ** 2 / harmonic ** 2, rel=1e-5)


def test_coherent_cotangents_give_the_causal_value_a_count_proportional_to_t():
    length = 200_000
    assert cc.participation(cc.causal_value_weights(length, coherent=True)) / length == pytest.approx(1 / 6, rel=0.02)


def _block(positions, uses, mask="causal"):
    g = Graph(seq=SEQ, positions=positions, uses=uses)
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding=DENSE)
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.linear(g.reshape(g.attend(g.softmax(scores, "probs", mask=mask), v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(h, o, "res"), "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_each_use_reads_its_cotangents_first_mixing():
    g = _block(SEQ, SEQ)
    wise = cc.Cotangent.POSITION_WISE
    assert cc.cotangent_reads(g) == {"ln": cc.Cotangent.OTHER, "W_q": wise, "W_k": cc.Cotangent.KEYS,
                                     "W_v": cc.Cotangent.CAUSAL_VALUE, "W_o": wise, "ln_f": wise, "unembed": wise}


def test_the_causal_value_map_reads_t0_where_position_wise_maps_read_the_declared_count():
    rules = parameterize(derive_for(_block(SEQ, SEQ), ADAM), ADAM)
    assert rules["W_v"].lr == Mono.of(width=-1) and not rules["W_v"].refused
    assert cc.CAUSAL_VALUE_COUNT in rules["W_v"].assumes
    assert rules["W_o"].lr != Mono.of(width=-1)      # position-wise: the declared P_eff = seq still reads


def test_the_key_maps_step_is_open_along_seq_its_forward_is_not_and_the_clocks_are_stated():
    d = derive_for(_block(FIXED, SEQ), ADAM)
    rules = parameterize(d, ADAM)
    key = rules["W_k"]
    assert all(isinstance(c, Undetermined) and "key side" in c.reason for c in (key.lr, key.eps, key.weight_decay))
    assert key.init_std == rules["W_q"].init_std and not key.refused
    assert not isinstance(rules["W_q"].lr, Undetermined) and not isinstance(rules["W_v"].lr, Undetermined)
    assert cc.CONTEXT_CLOCKS in d.stated


def test_a_fixed_context_reads_no_context_rule():
    g = Graph()
    d_model = g.dim("d_model", width=1)
    g.loss(g.linear(g.input("x", d_model, encoding=DENSE), d_model, "W"), CROSS_ENTROPY)
    assert cc.context_reading(g) == ((), {}, {})
