"""Plants of the derivation certificates' binding (`tensor_engine.certificate`), on stand-ins for the core's replies, so
they run where the core is not built, and of the rule-call serializer it writes calls with (`rulecheck_fields`)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import certificate, core, rulecheck_fields
from tensor_engine.exponents import Envelope, Mono
from tests.plants import Plant


def _checked(reply: str):
    """`check` of a one-step certificate of graph `g` against a stand-in core answering ``reply``."""
    with mock.patch.object(core, "available", lambda: True), mock.patch.object(core, "request", lambda text: reply):
        return certificate.check(certificate.Emitted("graph g\nstep 0 0:1", ["x"]))


PLANTS = {
    "tensor_engine.certificate:check": (
        Plant(lambda: _checked("error bad certificate line [row]"),
              lambda: _checked("ok rows 1 1 graph g\n0 0 certified"), raises=core.CoreError),
        Plant(lambda: _checked("ok rows 1 1 graph h\n0 0 certified"),
              lambda: _checked("ok rows 1 1 graph g\n0 0 certified"), raises=core.CoreError),
    ),
    "tensor_engine.rulecheck_fields:mono": Plant(
        lambda: rulecheck_fields.mono(Envelope(((Mono(), Mono.of(width=1)),))),
        lambda: rulecheck_fields.mono(Mono.of(width=1)), raises=rulecheck_fields.Piecewise),
}
