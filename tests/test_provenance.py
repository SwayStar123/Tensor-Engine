"""Alignment derived from the graph (Tensor Programs bookkeeping) vs the engine's configured defaults."""
from tensor_engine import ADAM, MUON, SGD
from tensor_engine.provenance import (change_coherence, coherence_disagreements, first_steps, init_coherence,
                                      init_provenance,
                                      odd_product, par_merge, par_mul, update_structures)

from .models import deep_transformer, mlp, transformer
from .tp_models import attention_graph, mlp_autoencoder_tied, mlp_zero_readout, tied_through_projection


def test_parity_algebra():
    assert par_mul({"W": -1}, {"W": -1}) == {}
    assert par_merge({"W": -1}, {}) == {"W": 0}
    assert odd_product({"W": -1}, {"V": -1})
    assert not odd_product({"W": 0}, {"W": -1})


def test_standard_graphs_match_the_engine():
    for g in (mlp(depth=3), transformer(n_layers=2), deep_transformer(), deep_transformer(scale_heads=False),
              deep_transformer(modern=True), attention_graph(cross=True)):
        assert coherence_disagreements(g) == []
        assert all(c.derived == c.configured for c in change_coherence(g))
        for opt in (SGD, ADAM):
            assert all(u.agrees for u in update_structures(g, opt))


def test_mup_head_is_independent_of_its_input_at_init():
    (c,) = init_provenance(mlp(depth=2)).contractions
    assert c.op == "W_out" and not c.coherent


def test_weight_reuse_makes_init_contractions_coherent():
    # the engine now reads this analysis (Assumptions.init_coherent's default): no disagreement; forcing the old CLT
    # reading (init_coherent=()) brings back the two the TP limit found
    assert coherence_disagreements(deep_transformer(tied=True)) == []
    tied = coherence_disagreements(deep_transformer(tied=True), init_coherent=())
    assert [(c.op, c.coherent, c.engine) for c in tied] == [("unembed", True, False)]
    qk = coherence_disagreements(attention_graph(shared_qk=True, scale_heads=False), init_coherent=())
    assert [(c.op, c.coherent) for c in qk] == [("scores", True)]


def test_transpose_after_matrix_is_a_z_dot_site():
    assert init_provenance(mlp_autoencoder_tied()).zdot == ["W_dec"]


def test_muon_hidden_updates_are_finite_rank():
    rows = {u.param: u for u in update_structures(mlp(depth=2), MUON)}
    assert not rows["W_h1"].agrees               # configured flat (rank ~ n); TP: rank B*P
    assert rows["W_in"].agrees and rows["W_out"].agrees     # a fixed side caps the rank either way


def test_first_steps_of_zero_init_readout():
    f = first_steps(mlp_zero_readout())
    assert f["update"] == {"W_out": 1, "W_h1": 2, "W_in": 2}
    assert f["delta"]["h1"] == 2 and f["delta"]["W_out"] == 1


def test_zero_init_attention_output_delays_qkv():
    f = first_steps(attention_graph(zero_out=True))
    assert {n: f["update"][n] for n in ("W_q", "W_k", "W_v", "W_o")} == {"W_q": 2, "W_k": 2, "W_v": 2, "W_o": 1}



def test_gaussian_product_resets_own_parities():
    """Z-hat^{Wx} (two growing sides) is a leaf of W's Gaussian family, whose law depends on x only through deterministic
    Gram entries, so the own-values flip of the embedding fixes it: a tied head reading its embedding only through W
    and a nonlinearity is CLT (Monte Carlo: (1/n) e . gelu(W e) has RMS ~ n^-1/2), while the exact sign symmetry
    still zeroes moments a flip of the embedding makes odd."""
    (c,) = init_coherence(tied_through_projection())
    assert c.op == "unembed" and not c.coherent
    par = init_provenance(tied_through_projection()).parity
    assert par["W_proj"] == {"W_proj": -1, "W_proj~": -1, "embed": -1}        # x's own-values key reset
    # e + W e: odd under the exact flip of embed (both terms flip), which the own-values keys alone would miss
    assert par_merge({"embed": -1, "embed~": -1}, par["W_proj"])["embed"] == -1
