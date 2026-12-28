"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update [--only SHARD ...]   # rules changed
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import difflib
import re
from functools import partial

import pytest

from tests.derivation_grid import GRAPHS
from tools import behaviour_dump


def assert_matches_golden(path, dump):
    update = "execution --update" if path.parent == behaviour_dump.GOLDEN else f"derivation --update --only {path.stem}"
    golden = path.read_text(encoding="utf-8") if path.exists() else ""
    now = dump()
    assert not re.findall(r"^.*\bERROR\b.*$", now, re.M), f"{path.name} dump records a failure"
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{path.name} dump differs from its golden ({changed} lines); regenerate with "
                    f"`python tools/behaviour_dump.py {update}` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))


DERIVATION = behaviour_dump.golden_files("derivation")


@pytest.mark.parametrize("path", DERIVATION, ids=lambda path: path.stem)
def test_derivation_behaviour_matches_golden(path, default_derivation_case):
    dump = DERIVATION[path]
    if path.stem in GRAPHS:     # the CLI's dump, its default-assumption cases from the run's clean shared build
        dump = partial(dump, default_case=lambda graph, optimizer: default_derivation_case(graph, optimizer).text)
    assert_matches_golden(path, dump)


def test_every_derivation_golden_file_is_a_shard():
    assert set(behaviour_dump.DERIVATION.glob("*.txt")) == set(DERIVATION)


def test_the_frozen_record_holds_every_field_the_model_section_reads(monkeypatch):
    """On these runs, the model section on live derivations reads only what the frozen record holds: a derivation field
    it lacks would fail the frozen run, a rule field would read its default. Unseen: reads through a class's own methods
    (none on `Rule`, `Verification`), ``vars`` / ``__dict__``, and private names."""
    import dataclasses
    import sys
    from tensor_engine.parameterization import Rule
    from tensor_engine.solve import Derivation
    from tensor_engine.verification import Verification

    # the small cases under every optimizer, the deep ones under a sphere (Muon inside, Adam edges); the unit gauge as
    # the dump runs it, but not on gated activations: certifying their correlation maps takes minutes
    optimizers, cases = behaviour_dump._optimizers(), behaviour_dump._model_cases()
    unit_gauge, gated = behaviour_dump.UNIT_GAUGE_OPTIMIZERS, ("deep_modern", "deep_normalized")
    runs = [(case, oname, oname in unit_gauge) for case in ("mlp", "attn_unit") for oname in optimizers]
    runs += [(case, "hyperp", case not in gated) for case in cases if case not in ("mlp", "attn_unit")]
    live = {f"{case}/{oname}/{gauge}": derived for case, oname, _ in runs
            for gauge, derived in behaviour_dump.derived_cases(cases[case][0], optimizers[oname]).items()}
    reads = {Derivation: set(), Rule: set(), Verification: set()}

    def recording(cls):
        real, fields = cls.__getattribute__, {f.name for f in dataclasses.fields(cls)}
        own = {code for member in vars(cls).values() for f in (member, getattr(member, "fget", None))
               if (code := getattr(f, "__code__", None)) is not None}

        def tracked(name):      # a derivation is frozen as a namespace: every public name it is read by
            return not name.startswith("_") if cls is Derivation else name in fields

        def get(self, name):
            if tracked(name):
                caller = sys._getframe(1).f_code
                copying = caller.co_filename == dataclasses.__file__ and caller.co_name in ("replace", "_replace")
                if not copying and caller not in own:
                    reads[cls].add(name)
            return real(self, name)
        return get

    for cls in reads:
        monkeypatch.setattr(cls, "__getattribute__", recording(cls))
    for case, oname, unit in runs:
        monkeypatch.setattr(behaviour_dump, "_model_cases", lambda case=case: {case: cases[case]})
        monkeypatch.setattr(behaviour_dump, "_optimizers", lambda oname=oname: {oname: optimizers[oname]})
        monkeypatch.setattr(behaviour_dump, "UNIT_GAUGE_OPTIMIZERS", (oname,) if unit else ())
        behaviour_dump.model_section(live)
    frozen = next(iter(behaviour_dump._load_frozen().values()))[0]
    recorded = {Derivation: {*vars(frozen), "assumptions"},     # the model section sets the assumptions, a rule's
                Rule: {*behaviour_dump.RULE_RECORD, "param", "contract"},       # contract (and its name is its key)
                Verification: {"level"}}        # `RULE_RECORD` freezes a rule's verification levels
    assert all(reads.values())
    assert {cls.__name__: sorted(reads[cls] - recorded[cls]) for cls in reads} == {cls.__name__: [] for cls in reads}


def test_param_groups_read_axes_the_model_cases_leave_at_base():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    make, base, base_depth = behaviour_dump._model_cases()["attn_unit"]
    graph = make()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    assert "seq" in {axis for r in rules.values() if r.eps is not None for axis in r.eps.axes}
    model = GraphModel(graph, derivation, rules, Shape(base, behaviour_dump.model_ratios(), base_depth))
    assert param_groups(model, 0.01, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99))
