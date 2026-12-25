"""F4: in `dense_gradient_support` the chance statistic (`_zero_rate`, `_chance_tail`, `_decides`, `_deciding`) moves
no verdict: zeros at every seed with no liveness proof read margin 1.0 + partial on either side of the level."""
from unittest import mock
from tensor_engine import validate
from tensor_engine.validate import dense_gradient_support
from tests import test_gradient_checks as gradient

def read(tail):
    with mock.patch.object(validate, "_chance_tail", lambda *args: tail):
        return dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
                                                        edit=gradient._zero_hidden_unit), seeds=gradient.SEEDS)
within, beyond = read(1.0), read(0.0)       # zeros within chance / beyond any chance
for label, r in (("within chance", within), ("beyond chance", beyond)):
    print(f"{label}: margins={dict(r.margins)} refuted={r.refuted} held={sorted(r.held)} partial={sorted(r.partial)}")
    print("   ", {k: v[:110] for k, v in r.partial.items()})
same = all(getattr(within, f) == getattr(beyond, f) for f in ("margins", "refuted", "held", "confirmed")) \
    and set(within.partial) == set(beyond.partial)
print("verdict fields identical on both sides of the level:", same)
