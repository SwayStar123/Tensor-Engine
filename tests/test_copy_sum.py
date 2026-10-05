"""The sum over repeated uses (`expand` backward, `claims.BROADCAST_BACKWARD_SUM`): coherent where training has built a part of
the copies' gradients that they share, a CLT sum otherwise (todo P0.7.1).

The reading is derived per expand op from the graph (`provenance.copy_common`: a trainable weight, not upstream of the expand,
on or after a consumer of its copies) and applies at the training gradient scale only; at init the copies' gradients are
independent mean-zero, so the sum is CLT whatever is trainable. Checked against (1) the Tensor Programs limit of the same
graph (`tp.program`, which the engine's reading did not enter) and (2) finite-width execution
(`experiments/copy_gradient.py`: the gradient at the shared value's output along width, 3 seeds, Adam and SGD).
"""
import numpy as np
import pytest
import torch

from experiments.copy_gradient import mean_fractions
from tensor_engine import ADAM, SGD, Assumptions, derive_for, provenance
from tests import models as M
from tests.tp_checks import limit_vs_finite


def test_copy_common_is_derived_from_which_weights_train():
    assert provenance.copy_common(M.copy_sum()) == ["v_rep"]
    assert provenance.copy_common(M.copy_sum(trainable=False)) == []
    assert provenance.copy_common(M.deep_transformer(kv_groups=True)) == ["k_rep", "v_rep"]       # grouped-query attention
    assert provenance.copy_common(M.deep_transformer()) == []                                       # no expand at all


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_the_coherent_sum_enters_the_gradient_exponent_only_where_it_is_derived(optimizer):
    trainable = derive_for(M.copy_sum(), optimizer)
    frozen = derive_for(M.copy_sum(trainable=False), optimizer)
    assert trainable.assumptions.copy_common == ("v_rep",) and frozen.assumptions.copy_common == ()
    assert str(trainable.params["V"].grad) == "1"
    assert str(frozen.params["V"].grad) == "n^(-1/2)"
    init = derive_for(M.copy_sum(), optimizer, Assumptions(gradient_scale="init"))
    assert str(init.params["V"].grad) == "n^(-1/2)"             # at init every sum is CLT, trainable consumers or not
    given = derive_for(M.copy_sum(trainable=False), optimizer, Assumptions(copy_common=("v_rep",)))
    assert str(given.params["V"].grad) == "1"                   # a given assumption is not re-derived


# ----- (1) the Tensor Programs limit ---------------------------------------------------------------------------------

BASE = {"in": 8, "slot": 4, "heads": 2, "hidden": 16, "out": 8}


def _limit(trainable, optimizer, lr, virtual):
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    cmp = limit_vs_finite(M.copy_sum(trainable), optimizer, BASE, tokens, targets, 2, ratios=(16, 64), virtual=virtual,
                          limit_seeds=2, finite_seeds=4, gradients=True, lr=lr)
    return cmp.rows[(1, ("grad V", 0))]


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr, virtual", [(SGD, 0.5, 128), (ADAM, 0.02, 512)], ids=["sgd", "adam"])
def test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train(optimizer, lr, virtual):
    """After one step the shared value's gradient is width-independent in the limit and at finite width when the consumers
    train (the trained weights build a part the copies share), and decays like r^-1/2 when they are frozen: the limit's
    value there is a sampling artifact of its particles (it falls as virtual^-1/2: 0.072, 0.043, 0.023, 0.011 for 2, 8, 32,
    128 particles per base unit, SGD; Adam 0.022, 0.012, 0.004 for 32, 128, 512), while the trained case stays flat, so the limit is
    run with enough particles (128, Adam 512). Step 0 is CLT in both."""
    trainable, frozen = _limit(True, optimizer, lr, virtual), _limit(False, optimizer, lr, virtual)
    assert trainable["lim"][16] == pytest.approx(trainable["lim"][64], rel=0.01)
    assert trainable["fin"][64] == pytest.approx(trainable["fin"][16], rel=0.2)
    assert trainable["fin"][64] == pytest.approx(trainable["lim"][64], rel=0.3)
    assert frozen["fin"][64] < 0.65 * frozen["fin"][16]
    assert frozen["lim"][64] < 0.4 * trainable["lim"][64]
    assert frozen["fin"][64] < 0.6 * trainable["fin"][64]


# ----- (2) finite width ---------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_measured_gradient_is_clt_at_init_and_coherent_after_training_iff_the_consumers_train(optimizer):
    """The shared value's gradient (RMS at its output) along r = heads (3 seeds): CLT at init (slope -0.54, mean fraction x
    sqrt(r) flat at ~1) for both graphs; after two steps flat with a mean fraction growing like sqrt(r) when the consumers
    train (Adam / SGD: slope -0.02 / -0.01), still CLT when they are frozen (-0.53 / -0.55)."""
    ratios = (1, 2, 4, 8, 16, 32)
    x = np.log(ratios)
    r = np.array([4 * k for k in ratios], dtype=float)         # heads at base width 32

    def run(case, steps):
        grads, fractions = mean_fractions(case, optimizer, steps, 0.1, 32, ratios, 3)
        return np.polyfit(x, np.log(grads), 1)[0], np.array(fractions) * np.sqrt(r)
    for case in ("copy_sum", "copy_sum_frozen"):
        slope, fraction = run(case, 0)
        assert -0.65 < slope < -0.45 and fraction[-1] < 1.5 * fraction[0]
    slope, fraction = run("copy_sum", 2)
    assert slope > -0.2 and fraction[-1] > 3 * fraction[0]
    slope, fraction = run("copy_sum_frozen", 2)
    assert slope < -0.4 and fraction[-1] < 1.5 * fraction[0]
