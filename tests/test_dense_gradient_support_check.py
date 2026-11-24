"""The dense-support witness read for two more statements: `block_second_moment` (each Adam-mini block's coordinates,
`calculus.BLOCK_SECOND_MOMENT`) and `loss_reads_all` (the loss gradient at each loss input and returned tensor,
`liveness.LOSS_READS_ALL`). Each confirms the default models, refutes exactly the planted sites (a liveness-proved
dead block slice; a loss reading only the last position) and leaves a module's surrogate loss unmeasured."""
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine import validate
from tensor_engine.assumptions import Rung
from tensor_engine.calculus import ADAM_MINI, BLOCK_SECOND_MOMENT
from tensor_engine.frontend import trace
from tensor_engine.liveness import LOSS_READS_ALL
from tensor_engine.model_zoo.models import transformer
from tensor_engine.validate import ShippedModel, UserModule, block_second_moment, loss_reads_all
from tests.derivation_grid import BASE
from tests.test_gradient_checks import FUSED_SIZES, MLP, _dense_mlp
from tests.test_liveness import fused_attention_graph


def _shipped(graph, optimizer=ADAM_MINI, base=MLP):
    return ShippedModel(derive_for(graph, optimizer), optimizer, base)


def last_position_only(monkeypatch):
    """The shipped loss reading only each sequence's last position."""
    objective = validate._objective
    monkeypatch.setattr(validate, "_objective", lambda t, y, targets, batch: objective(t, y[:, -1:], targets, batch))


def test_both_are_checked_and_their_remainders_are_stated_beside_them():
    for checked in (BLOCK_SECOND_MOMENT, LOSS_READS_ALL):
        assert checked.rung is Rung.CHECKABLE and checked.remainder.rung is Rung.STATED
    d = derive_for(transformer(), ADAM_MINI)
    assert all(BLOCK_SECOND_MOMENT.remainder in items for items in d.param_stated.values()
               if BLOCK_SECOND_MOMENT in items)


def test_the_default_models_confirm_both():
    for graph, base in ((_dense_mlp(), MLP), (transformer(), BASE)):
        assert block_second_moment(_shipped(graph, base=base)).confirmed
        found = loss_reads_all(_shipped(graph, ADAM, base))
        assert found.confirmed and set(found.margins) == {t.producer.output.name for t in graph.loss_inputs}


def test_a_block_slice_liveness_proves_dead_refutes_that_block():
    """The fused bias's key slice moves every score of a row alike, which softmax removes (as for
    `dense_gradient_support`): its Adam-mini block is a third zero."""
    found = block_second_moment(_shipped(fused_attention_graph(), base=FUSED_SIZES))
    fused = FUSED_SIZES["fused"]
    assert found.refuted == ("b_qkv",) and found.margins["b_qkv"] == (1 - (fused // 3) / fused,)


def test_a_loss_reading_only_the_last_position_refutes_its_input(monkeypatch):
    last_position_only(monkeypatch)
    found = loss_reads_all(_shipped(_dense_mlp(), ADAM))
    positions = validate.SEQ
    assert found.refuted == ("W_out",) and found.margins["W_out"] == (1 / positions,)
    assert found.failures["W_out"].startswith(f"{(positions - 1) * validate.BATCH * MLP['out']} of "
                                              f"{positions * validate.BATCH * MLP['out']} finite entries")


def test_a_surrogate_loss_is_unmeasured_and_a_module_block_is_read():
    class Readout(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

        def forward(self, x):
            return self.down(torch.tanh(self.up(x)))

    def example(_model):
        return (torch.randn(8, 16),)
    traced = trace(Readout, example, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM_MINI)
    module = UserModule(Readout, example, traced, d, parameterize(d, ADAM_MINI))
    loss = loss_reads_all(module)
    assert not loss.margins and loss.unmeasured and all("surrogate" in why for why in loss.unmeasured.values())
    assert block_second_moment(module).confirmed
