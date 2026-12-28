"""The abstract interpreter's per-kind obligations: the Lean ones (`tensor_engine/claims/obligations.py`) generated
current, stated and proved, proofs tied to claims of area AbsInt; the open ones (`tools/absint_queue.py`) reading
their exponent from the rule they name, each local or needing a named fact (the labels agree with the hypotheses'
wording: a check of wording, not of the conclusions); every forward and delta rule covered; the queue
self-contained."""
import re
from pathlib import Path

import pytest

from tensor_engine.claims import CLAIMS, absint
from tensor_engine.claims.obligations import (ABSINT, CONVENTIONS, FACT_PHRASES, FACTS, OBLIGATIONS,
                                              generated_files, identity_kinds)
from tensor_engine.rulelang.lean import dispatch
from tools.absint_queue import DIRECTION, OPEN, queue

FORMAL = Path(__file__).parents[1] / "formal" / "TensorEngine"
PROOFS = (FORMAL / "Proofs" / "AbsInt.lean").read_text(encoding="utf-8")
CLAIM_NAME = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")


def _lean_sources(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.lean"))


@pytest.mark.generated("obligations")
@pytest.mark.parametrize("path", sorted(generated_files()), ids=lambda p: p.name)
def test_generated_obligations_are_current(path):
    assert path.exists() and path.read_text(encoding="utf-8") == generated_files()[path], \
        f"{path.name} is stale: run `python -m tensor_engine.claims.obligations --write`"


def test_ids_unique_and_stages_known():
    ids = [o.id for o in (*OBLIGATIONS, *OPEN)]
    assert len(ids) == len(set(ids))
    assert {o.stage for o in OBLIGATIONS} == {o.stage for o in OPEN} == set(DIRECTION)


def test_every_rule_kind_has_an_obligation_per_stage():
    for stage, direction in DIRECTION.items():
        covered = {k for o in (*OBLIGATIONS, *OPEN) if o.stage == stage for k in o.kinds}
        ruled = set(dispatch()[direction])
        assert covered == ruled, (stage, sorted(ruled - covered), sorted(covered - ruled))


def test_identity_kinds_are_derived():
    """The identity obligations list the kinds whose rule is the input's and whose ops keep its values (pooling
    excluded at init, the stream at step, where the engine gives it the stream's change)."""
    kinds = {o.id: o.kinds for o in OBLIGATIONS}
    assert kinds["identity_exec"] == identity_kinds("init") and kinds["identity_step"] == identity_kinds("step")
    assert "spatial_pool" not in identity_kinds("init") and "stream" in identity_kinds("init")
    assert "stream" not in identity_kinds("step") and identity_kinds("step")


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


def test_lean_obligations_are_stated_and_proved():
    """Each precondition is defined in its module, each obligation generated over its kinds and proved by its theorem;
    a proof naming kinds (one conjunct per kind) names exactly the obligation's."""
    claims = {c.name for c in absint.CLAIMS}
    assert claims == {f"obl_{o.id}" for o in OBLIGATIONS} | {c.name for c in absint.GENERIC}
    for o in OBLIGATIONS:
        pre = (ABSINT / "Pre" / f"{o.module}.lean").read_text(encoding="utf-8")
        assert re.search(rf"^def (?:Pre\.)?{re.escape(o.pre.removeprefix('Pre.'))}\b", pre, re.M), o.id
        assert _generated_kinds(o) == list(o.kinds), o.id
        proof = _proof(f"obl_{o.id}")
        assert o.proved_by and re.search(rf"\b{re.escape(o.proved_by)}\b", proof), (o.id, o.proved_by)
        named = re.findall(rf'{re.escape(o.proved_by)} "([^"]+)"', proof)
        assert not named or named == list(o.kinds), (o.id, named)
    for c in absint.GENERIC:
        assert re.search(rf"\bAbsInt\.{c.name}\b", _proof(c.name)), c.name


def test_related_and_proving_theorems_exist():
    sources = _lean_sources(FORMAL)
    kinds = _lean_sources(ABSINT / "Kinds")
    missing = [(o.id, name) for o in (*OBLIGATIONS, *OPEN) for name in o.related
               if not re.search(rf"^(?:theorem|lemma) {name}\b", sources, re.M)]
    missing += [(o.id, o.proved_by) for o in OBLIGATIONS
                if not re.search(rf"^theorem {o.proved_by.removeprefix('AbsInt.')}\b", kinds, re.M)]
    assert not missing, missing


# witnesses whose statement is a certified composed run, not the precondition itself
RUN_WITNESSES = {"absint_reduce_witness", "absint_step_witness", "absint_step_witness_hidden"}


def test_every_obligation_has_its_own_axiom_checked_witness():
    """Each obligation names its own witness theorem, declared in `AbsInt/`, axiom-checked (printed by the
    generated `Axioms/AbsInt.lean`) and stating the obligation's precondition (except the composed-run witnesses)."""
    sources = _lean_sources(ABSINT)
    axioms = (FORMAL / "Axioms" / "AbsInt.lean").read_text(encoding="utf-8")
    assert len({o.witness for o in OBLIGATIONS}) == len(OBLIGATIONS)
    runs = set()
    for o in OBLIGATIONS:
        name = o.witness.removeprefix("AbsInt.")
        statement = re.search(rf"^theorem {name}\b(.*?):=(?: by)?$", sources, re.M | re.S)
        assert o.witness == f"AbsInt.{name}" and statement, (o.id, o.witness)
        assert re.search(rf"^#print axioms {re.escape(o.witness)}$", axioms, re.M), (o.id, o.witness)
        if not re.search(rf"\b{re.escape(o.pre.removeprefix('Pre.'))}\b", statement.group(1)):
            runs.add(name)
    assert runs == RUN_WITNESSES, runs ^ RUN_WITNESSES


@pytest.mark.parametrize("o", OPEN, ids=lambda o: o.id)
def test_open_obligation_reads_its_rule(o):
    """Each claim the entry names or mentions is read by every one of its kinds' generated rules (forward at init,
    change at step); its conclusion states no exponent (the queue renders the rule's)."""
    direction = DIRECTION[o.stage]
    rules = dispatch()[direction]
    assert set(o.kinds) <= set(rules), o.kinds
    mentioned = [n for n in CLAIM_NAME.findall(o.hyp + " " + o.concl) if n.lower() in CLAIMS]
    for kind in o.kinds:
        read = set(rules[kind].claims(direction, lean=True))
        assert set(o.rule) | set(mentioned) <= read, (kind, sorted(set(o.rule) | set(mentioned) - read))
    assert not re.search(r"exponent", o.concl, re.I), o.concl


def test_open_obligations_are_not_lean_ones():
    """No open entry repeats a Lean obligation's precondition for one of its kinds or names a Lean statement."""
    lean = {(kind, o.stage, o.hypotheses) for o in OBLIGATIONS for kind in o.kinds}
    assert not [o.id for o in OPEN for kind in o.kinds if (kind, o.stage, o.hyp) in lean]
    assert not [o.id for o in OPEN if re.search(r"\bPre\.|\bobl_|\bAbsInt\.", o.hyp + o.concl)]


def test_queue_is_self_contained():
    """One block per open entry, after the conventions printed once; no cross-reference to another obligation or
    undefined label (O<n>, an undefined G)."""
    text = queue()
    ids = {o.id for o in (*OBLIGATIONS, *OPEN)}
    bodies = text.split("\n## ")[1:]
    defines_g = re.search(r'"Given G": conditionally on a sub-σ-algebra G\b', CONVENTIONS) is not None
    assert [b.split(" ", 1)[0] for b in bodies] == [o.id for o in OPEN]
    assert text.count(CONVENTIONS) == 1
    for body in bodies:
        own, rest = body.split(" ", 1)
        statement = rest.split("\n\nExponent:")[0]
        assert not ids & set(re.findall(r"\b\w+\b", statement)) - {own}, own
        assert not re.search(r"\bO\d+\b", statement), own
        assert not re.search(r"\bgiven G\b", statement, re.I) or defines_g, own


def test_needs_are_facts():
    """Each obligation is local or needs one `FACTS` key, every key needed by some open entry, the queue and the Lean
    docstring print it."""
    assert {o.needs for o in OBLIGATIONS} - {""} <= set(FACTS)
    assert {o.needs for o in OPEN} - {""} == set(FACTS), sorted({o.needs for o in OPEN} ^ set(FACTS) - {""})
    for o in OBLIGATIONS:
        part = f" ({o.part} only)" if o.part else ""
        assert o.math.endswith(f"Needs{part}: {o.needs}: {FACTS[o.needs]}." if o.needs else "Local."), o.id
    bodies = queue().split("\n## ")[1:]
    for o, body in zip(OPEN, bodies, strict=True):
        line = f"Needs: {o.needs}: {FACTS[o.needs]}." if o.needs else "Local."
        assert f"\n\n{line}\n\n" in body, o.id


# the certificate components (and node-own data) a local hypothesis reads, as hypotheses phrase them
CERT_COMPONENTS = {
    "exponent": ("exponent ξ", "regime ξ ≤ 0"),
    "constants": ("hi_x", "lo_x", "N0_x", "E ms(x) ≤ hi_x", "an init certificate (ξ; lo_v, hi_v)"),
    "m4": ("the input's effective m4 M (its m4, or 3 T⁺ hi_x from its gmix)", "E dmom_4(x) ≤ M N^(4ξ)"),
    "gmix": ("the input's gmix T (entry i ~ ∫ N(0, v) dρ_i(v))", "symmetric entries", "centred entries"),
    "deps": ("disjoint deps", "fresh (absent from x's deps)", "any joint law"),
    "change_certificate": ("channel exponents e_c", "the node's order k", "(hi_Δ, lo_Δ, N0_Δ)",
               "the input's change certificate at the node's order 4"),
    "update_moments": ("its declared update moment", "E dmom_4(U) ≤ C4 N^(4μ)"),
    "node_own": ("the node's own draw", "deterministic gain", "K fixed", "eps ≤ lo_x N^(2ξ)/2",
             "the rule's depth requirement holds"),
}


def _stated_facts(hyp: str) -> set[str]:
    return {fact for fact, phrase in FACT_PHRASES.items() if re.search(phrase, hyp, re.I)}


def _hypotheses() -> list[tuple[str, str, str]]:
    """(id, hypothesis, needs) of every obligation, Lean and open."""
    return [(o.id, o.hypotheses, o.needs) for o in OBLIGATIONS] + [(o.id, o.hyp, o.needs) for o in OPEN]


def test_facts_are_not_certificate_components():
    """Every fact has a phrase; no fact is named after a certificate component and no component's phrasing states a
    fact."""
    assert set(FACT_PHRASES) == set(FACTS)
    assert not [(fact, c) for fact in FACTS for c in CERT_COMPONENTS if c in fact]
    stated = [(c, phrase, sorted(_stated_facts(phrase))) for c, phrases in CERT_COMPONENTS.items()
              for phrase in phrases if _stated_facts(phrase)]
    assert not stated, stated


def test_locality_is_read_from_the_hypothesis():
    """Labels agree with wording: a local hypothesis states no fact's phrase; one that needs a fact states it."""
    stated = [(id, needs, _stated_facts(hyp)) for id, hyp, needs in _hypotheses()]
    wrong = [(id, needs, sorted(facts)) for id, needs, facts in stated if (needs not in facts if needs else facts)]
    assert not wrong, wrong


@pytest.mark.parametrize("fact", sorted(FACT_PHRASES))
def test_fact_phrase_discriminates(fact):
    """Each phrase matches some hypothesis and misses some."""
    hits = [bool(re.search(FACT_PHRASES[fact], hyp, re.I)) for _, hyp, _ in _hypotheses()]
    assert any(hits) and not all(hits), fact
