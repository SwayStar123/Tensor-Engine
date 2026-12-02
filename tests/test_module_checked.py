"""`verification.checked`: a stated coefficient lifted to module-checked only where every claim it reads is credited,
nothing is unresolved, and each premise it states has a confidence region inside its prespecified acceptable interval,
the regions' levels within the family level; never derived or proved, never past a later miss."""
import json
import math
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SGD, derive_for, export_rules, load_rules, parameterize, verification
from tensor_engine.assumptions import DECAY_STEP_STATIONARITY
from tensor_engine.model_zoo import models as M
from tensor_engine.verification import Level, ModuleCheck

ALPHA = 0.05
ACCEPTABLE = (-0.25, 0.25)
LONE = DECAY_STEP_STATIONARITY.name     # stated by the weight decays' values alone, not by the shared existence part


def _derived(optimizer):
    d = derive_for(M.mlp(2), optimizer)
    return d, parameterize(d, optimizer)


@pytest.fixture(params=[SGD, ADAM], ids=["sgd", "adam"])
def credited(request, monkeypatch):
    """An MLP's derivation and rules with every claim credited."""
    monkeypatch.setattr(verification, "credited", lambda claim: True)
    return (request.param, *_derived(request.param))


def _stated(rules) -> list[str]:
    return sorted({name for rule in rules.values() for v in rule.verification.values() for name in v.stated})


def _checks(rules, **lone) -> list[ModuleCheck]:
    """A region check inside its acceptable interval per stated name, the family level split over them; ``lone``
    replaces `LONE`'s check's fields."""
    names = _stated(rules)
    checks = [ModuleCheck(name, "a planted test", "width", (1.0, 2.0, 4.0), "first step", ACCEPTABLE,
                          ALPHA / len(names), (-0.1, 0.1)) for name in names]
    return [replace(check, **lone) if check.assumption == LONE else check for check in checks]


def _levels(rules) -> dict:
    return {(name, c): v.level for name, rule in rules.items() for c, v in rule.verification.items()}


def _stating(rules, name: str) -> set:
    return {(n, c) for n, rule in rules.items() for c, v in rule.verification.items() if name in v.stated}


def test_every_region_inside_lifts_every_stated_coefficient_to_module_checked_never_further(credited):
    _, d, rules = credited
    assert set(_levels(rules).values()) == {Level.STATED}
    checks = _checks(rules)
    out = verification.checked(rules, checks, ALPHA)
    assert set(_levels(out).values()) == {Level.MODULE_CHECKED}
    for rule in out.values():
        for v in rule.verification.values():
            assert {c.assumption for c in v.checked} == set(v.stated) and verification.awarded(v)
    assert verification.family(out) == pytest.approx(ALPHA)
    lines = verification.summary(out).splitlines()
    assert lines[0].startswith(f"0 proved, 0 derived, {len(_levels(rules))} module-checked, 0 stated")
    scoped = lines[lines.index(next(line for line in lines if line.startswith("module checks"))) + 1:]
    assert set(scoped) == set(map(str, checks)) and len(scoped) == len(checks)
    assert all(" along width over [1, 2, 4], first step: region [-0.1, +0.1] inside [-0.25, +0.25]" in line
               for line in scoped)


def test_an_uncredited_claim_keeps_its_coefficients_stated():
    d, rules = _derived(SGD)
    assert any(v.uncredited for rule in rules.values() for v in rule.verification.values())
    out = verification.checked(rules, _checks(rules), ALPHA)
    assert set(_levels(out).values()) == {Level.STATED}
    assert all(v.checked and all(c.inside for c in v.checked) for rule in out.values()
               for v in rule.verification.values())


def test_a_region_straddling_its_acceptable_bound_keeps_the_coefficients_stating_it_stated(credited):
    _, _, rules = credited
    out = _levels(verification.checked(rules, _checks(rules, region=(0.2, 0.3)), ALPHA))
    lone = _stating(rules, LONE)
    assert lone and lone != set(out)
    assert {key for key, level in out.items() if level is Level.STATED} == lone
    assert {level for key, level in out.items() if key not in lone} == {Level.MODULE_CHECKED}


def test_a_departure_only_check_is_consistent_with_its_power_and_never_awards(credited):
    _, _, rules = credited
    out = verification.checked(rules, _checks(rules, region=None, power=0.9, departure=0.25), ALPHA)
    lone = _stating(rules, LONE)
    assert {key for key, level in _levels(out).items() if level is Level.STATED} == lone
    found = {check for n, c in lone for check in out[n].verification[c].checked if check.assumption == LONE}
    assert len(found) == 1 and all(check.region is None and not check.inside for check in found)
    assert f"`{LONE}` by a planted test along width over [1, 2, 4], first step: consistent (no region, power 0.90 " \
           "against 0.25)" in verification.summary(out).splitlines()


def test_region_levels_summing_past_the_family_level_are_refused(credited):
    _, _, rules = credited
    checks = _checks(rules)
    with pytest.raises(ValueError, match="sum to 0.05, over the family level 0.045 by 0.005"):
        verification.checked(rules, checks, ALPHA * 0.9)
    with pytest.raises(ValueError, match="already checked"):
        verification.checked(verification.checked(rules, checks, ALPHA), checks, ALPHA)


def test_a_later_conformance_miss_still_fails_a_module_checked_coefficient(credited):
    _, _, rules = credited
    out = verification.failed(verification.checked(rules, _checks(rules), ALPHA), ["param W_out: off"])
    assert set(_levels(out).values()) == {Level.CONFORMANCE_FAILED}


def test_export_and_load_keep_module_checked_only_where_the_recorded_regions_earn_it(credited):
    optimizer, d, rules = credited
    checks = _checks(rules, acceptable=(-math.inf, 0.25))       # an open acceptable side survives JSON
    out = verification.checked(rules, checks, ALPHA)
    data = json.loads(json.dumps(export_rules(d, out, optimizer=optimizer, base_sizes={"width": 32})))
    loaded = load_rules(data)
    assert {n: r.verification for n, r in loaded.rules.items()} == {n: r.verification for n, r in out.items()}
    name, c = sorted(_stating(rules, LONE))[0]
    entry = data["parameters"][name]["entries"][c]
    assert entry["level"] == "module-checked"
    (lone,) = [check for check in entry["checked"] if check["assumption"] == LONE]
    lone["region"] = [0.2, 0.3]     # edited past its acceptable interval
    with pytest.raises(ValueError, match="expected level 'stated', got 'module-checked'"):
        load_rules(data)
    lone["region"] = [-0.1, 0.1]
    lone["assumption"] = "an assumption it does not state"
    with pytest.raises(ValueError, match="which it does not state"):
        load_rules(data)
    doctored = {n: replace(r, verification={k: replace(v, level=Level.MODULE_CHECKED) for k, v in r.verification.items()})
                for n, r in rules.items()}      # the level without the checks earning it
    with pytest.raises(ValueError, match="not the rendered one"):
        export_rules(d, doctored, optimizer=optimizer, base_sizes={"width": 32})
