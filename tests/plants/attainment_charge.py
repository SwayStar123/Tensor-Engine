"""Plants of the attainment charge audit (`tests/attainment_charge_audit.py`), on the tanh MLP whose backward
attainment rests on `act_backward_lower`: the engine with the decisions' logging reverted, or logging a claim no
attained entry at the graph's ops names (`lerp_lower`: the graph has no lerp)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import ADAM
from tensor_engine.claims import attainment
from tensor_engine.model_zoo.models import mlp
from tests import attainment_charge_audit as audit
from tests.plants import Plant


def _tanh_mlp():
    return mlp(3, "tanh", biases=False)


def _with_log(log):
    with mock.patch.object(attainment, "log_computed", log):
        return audit.attainment_uncharged(_tanh_mlp, ADAM)


_logged = attainment.log_computed
PLANTS = {
    "tests.attainment_charge_audit:attainment_uncharged": tuple(
        Plant(lambda log=log: _with_log(log), lambda: audit.attainment_uncharged(_tanh_mlp, ADAM), slow=True)
        for log in (lambda names: None, lambda names: _logged((*names, "lerp_lower")))),
}

NOT_CHECKS = {
    "tensor_engine.claims.attainment:named": "the claim an attained entry names, or None",
}
