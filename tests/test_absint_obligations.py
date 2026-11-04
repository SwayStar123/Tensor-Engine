"""The abstract interpreter's per-kind obligations (`tensor_engine/claims/obligations.py`): generated Lean current,
every forward rule covered, proofs tied to claims of area AbsInt, cited theorems and stated preconditions present in
Lean."""
import re
from pathlib import Path

import pytest

from tensor_engine.claims import absint
from tensor_engine.claims.obligations import ABSINT, OBLIGATIONS, STATED, generated_files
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


def test_every_forward_kind_has_an_init_obligation():
    forward = set(dispatch()["forward"])
    covered = {k for o in OBLIGATIONS if o.stage == "init" for k in o.kinds}
    assert covered == forward, (sorted(forward - covered), sorted(covered - forward))
    stepped = {k for o in OBLIGATIONS if o.stage == "step" for k in o.kinds}
    assert stepped <= set(dispatch()["delta"]), sorted(stepped - set(dispatch()["delta"]))


def _proof(name: str) -> str:
    body = re.search(rf"theorem {name}_identity_holds : {name}_identity :=\n(.*?)\n\n", PROOFS, re.S)
    assert body, name
    return body.group(1)


def test_proofs_are_the_absint_claims():
    claims = {c.name: c for c in absint.CLAIMS}
    proved = {f"obl_{o.id}": o for o in OBLIGATIONS if o.proved_by is not None}
    assert set(claims) == set(proved) | {c.name for c in absint.GENERIC}
    for name, o in proved.items():
        assert o.pre in STATED, o.id
        assert claims[name].lean_identity == f"AbsInt.obl_{o.id}"
        assert re.search(rf"\b{re.escape(o.proved_by)}\b", _proof(name)), (name, o.proved_by)
    for c in absint.GENERIC:
        assert re.search(rf"\bAbsInt\.{c.name}\b", _proof(c.name)), c.name


def test_cited_theorems_exist():
    sources = _lean_sources(FORMAL)
    kinds = _lean_sources(ABSINT / "Kinds")
    missing = [(o.id, name) for o in OBLIGATIONS for name in o.existing
               if not re.search(rf"^(?:theorem|lemma) {name}\b", sources, re.M)]
    missing += [(o.id, o.proved_by) for o in OBLIGATIONS if o.proved_by is not None
                and not re.search(rf"^theorem {o.proved_by.removeprefix('AbsInt.')}\b", kinds, re.M)]
    assert not missing, missing


def test_stated_preconditions_match_lean():
    """`STATED` is exactly the preconditions defined in their `Pre/<module>.lean`."""
    wrong = []
    for o in OBLIGATIONS:
        path = ABSINT / "Pre" / f"{o.module}.lean"
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        defined = re.search(rf"^def (?:Pre\.)?{o.pre.removeprefix('Pre.')}\b", text, re.M) is not None
        if defined != (o.pre in STATED):
            wrong.append((o.id, o.pre, o.module, defined))
    assert not wrong, wrong
