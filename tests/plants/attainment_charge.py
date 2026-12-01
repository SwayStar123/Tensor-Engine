"""Plants of the attainment charge audit (`tests/attainment_charge_audit.py`): the engine with an attained entry's
decision unlogged (`claims.attainment.gated`), on the tanh MLP whose backward attainment rests on
`act_backward_lower`."""
from __future__ import annotations

from unittest import mock

from tensor_engine import ADAM
from tensor_engine.claims import attainment
from tensor_engine.model_zoo.models import mlp
from tests import attainment_charge_audit as audit
from tests.plants import Plant


def _unlogged():
    with mock.patch.object(attainment, "log_computed", lambda names: None):
        return audit.attainment_uncharged(mlp(3, "tanh", biases=False), ADAM)


PLANTS = {
    "tests.attainment_charge_audit:attainment_uncharged": Plant(
        _unlogged, lambda: audit.attainment_uncharged(mlp(3, "tanh", biases=False), ADAM), slow=True),
}

NOT_CHECKS = {
    "tensor_engine.claims.attainment:named": "the claim an attained entry names, or None",
}
