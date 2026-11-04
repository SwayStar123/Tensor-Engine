"""The abstract interpreter's per-kind obligations (`tensor_engine/claims/obligations.py`): generated Lean current,
every forward and delta rule covered, proofs tied to claims of area AbsInt, related theorems and stated preconditions
present in Lean, the queue self-contained."""
import re
from pathlib import Path

import pytest

from tensor_engine.claims import absint
from tensor_engine.claims.obligations import ABSINT, CONVENTIONS, OBLIGATIONS, STATED, generated_files, queue
from tensor_engine.rulelang.lean import dispatch

FORMAL = Path(__file__).parents[1] / "formal" / "TensorEngine"
PROOFS = (FORMAL / "Proofs" / "AbsInt.lean").read_text(encoding="utf-8")


def _lean_sources(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.lean"))


@pytest.mark.parametrize("path", sorted(generated_files()), ids=lambda p: p.name)
def test_generated_obligations_are_current(path):
    assert path.exists() and path.read_text(encoding="utf-8") == generated_files()[path], \
        f"{path.name} is stale: run `python -m tensor_engine.claims.obligations --write`"


def test_ids_unique_and_stages_known():
    ids = [o.id for o in OBLIGATIONS]
    assert len(ids) == len(set(ids))
    assert {o.stage for o in OBLIGATIONS} == {"init", "step"}


def test_every_rule_kind_has_an_obligation_per_stage():
    covered = {k for o in OBLIGATIONS if o.stage == "init" for k in o.kinds}
    forward = set(dispatch()["forward"])
    assert covered == forward, (sorted(forward - covered), sorted(covered - forward))
    stepped = {k for o in OBLIGATIONS if o.stage == "step" for k in o.kinds}
    delta = set(dispatch()["delta"])
    assert stepped == delta, (sorted(delta - stepped), sorted(stepped - delta))


def _proof(name: str) -> str:
    body = re.search(rf"theorem {name}_identity_holds : {name}_identity :=\n(.*?)\n\n", PROOFS, re.S)
    assert body, name
    return body.group(1)


def _generated_kinds(o) -> list[str]:
    """The kinds the generated `obl_<id>` asserts soundness of, in order."""
    text = generated_files()[ABSINT / ("Obligations.lean" if o.stage == "init" else "ObligationsStep.lean")]
    body = re.search(rf"^def obl_{o.id} : Prop :=\n(.*?)\n\n", text, re.S | re.M)
    assert body, o.id
    return re.findall(r'KindSound \(Ω := Ω\) "([^"]+)"', body.group(1))


def test_proofs_are_the_absint_claims():
    claims = {c.name for c in absint.CLAIMS}
    proved = {f"obl_{o.id}": o for o in OBLIGATIONS if o.proved_by is not None}
    assert claims == set(proved) | {c.name for c in absint.GENERIC}
    for name, o in proved.items():
        assert o.pre in STATED, o.id
        assert _generated_kinds(o) == list(o.kinds), o.id
        assert re.search(rf"\b{re.escape(o.proved_by)}\b", _proof(name)), (name, o.proved_by)
    for c in absint.GENERIC:
        assert re.search(rf"\bAbsInt\.{c.name}\b", _proof(c.name)), c.name


def test_related_and_proving_theorems_exist():
    sources = _lean_sources(FORMAL)
    kinds = _lean_sources(ABSINT / "Kinds")
    missing = [(o.id, name) for o in OBLIGATIONS for name in o.related
               if not re.search(rf"^(?:theorem|lemma) {name}\b", sources, re.M)]
    missing += [(o.id, o.proved_by) for o in OBLIGATIONS if o.proved_by is not None
                and not re.search(rf"^theorem {o.proved_by.removeprefix('AbsInt.')}\b", kinds, re.M)]
    assert not missing, missing


def test_stated_preconditions_have_their_module():
    assert all((ABSINT / "Pre" / f"{o.module}.lean").exists() for o in OBLIGATIONS if o.pre in STATED)


def test_queue_is_self_contained():
    """No cross-reference to another obligation or undefined label (O<n>, an undefined G), no unexpanded reference, no
    Lean name of an unstated precondition."""
    text = queue()
    ids = {o.id for o in OBLIGATIONS}
    bodies = text.split("\n## ")[1:]
    defines_g = re.search(r'"Given G": conditionally on a sub-σ-algebra G\b', CONVENTIONS) is not None
    assert len(bodies) == sum(o.proved_by is None for o in OBLIGATIONS)
    for body in bodies:
        own, rest = body.split(" ", 1)
        statement = rest.split("\n\nRule claims")[0].split("\n\nRelated proved claims")[0]
        assert not ids & set(re.findall(r"\b\w+\b", statement)) - {own}, own
        assert "{hyp:" not in statement and "{concl:" not in statement, own
        assert not re.search(r"\bO\d+\b", statement), own
        assert not re.search(r"\bgiven G\b", statement, re.I) or defines_g, own
    unstated = {o.pre for o in OBLIGATIONS} - STATED
    assert not [pre for pre in unstated if pre in text]
