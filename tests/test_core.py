"""The verified core (`tensor_engine/core.py`): the axioms its soundness proofs rest on, its protocol, its answers
against `exponents` on scales of every form, and the call log's replay."""
from __future__ import annotations

import re
from fractions import Fraction
from itertools import product

import pytest

from tensor_engine import core
from tensor_engine.exponents import Mono, mono_max, mono_min
from tests.lean_runner import FORMAL, lake, requires_lean

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


@requires_lean
def test_soundness_rests_on_the_standard_axioms_only():
    module = FORMAL / "TensorEngine" / "Proofs" / "Core" / "Axioms.lean"
    done = lake("env", "lean", str(module.relative_to(FORMAL)))
    assert done.returncode == 0, done.stdout + done.stderr
    printed = dict(re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", done.stdout))
    expected = re.findall(r"^#print axioms (\S+)$", module.read_text(encoding="utf-8"), re.M)
    assert sorted(name.rsplit(".", 1)[-1] for name in printed) == sorted(n.rsplit(".", 1)[-1] for n in expected)
    assert all(set(axioms.split(", ")) <= STANDARD for axioms in printed.values()), printed


@requires_lean
def test_the_core_is_built_where_lean_is():
    """Where a toolchain is installed every core test below runs: none skips on a missing build."""
    assert core.available(), "build it: python tools/build_core.py"


def _scales():
    n, L, odd = Mono.of(width=1), Mono.of(depth=1), Mono.of(**{":free x%": Fraction(1, 3), "ä": -2})
    monos = [Mono(), n, L, odd, n * Fraction(1, 2) - L, L * 2 - n]
    return monos + [mono_max([n, L]), mono_min([n, L]), mono_max([mono_min([n, L * 2]), n * Fraction(1, 2)]),
                    mono_max([odd, n - L]), mono_min([mono_max([n, L]), n * 2 - L])]


@needs_core
@pytest.mark.parametrize("x, y", list(product(_scales(), repeat=2)), ids=lambda s: str(s))
def test_answers_agree_with_exponents(x, y):
    """`le` as `exponents` decides it; a witness ray exactly where it fails, on which x exceeds y; max and sum equal to
    `exponents`' by meaning."""
    assert core.le(x, y) == x.le(y)
    ray = core.witness(x, y)
    assert (ray is None) == x.le(y)
    if ray is not None:
        assert all(rate >= 0 for rate in ray.values()) and x.at(ray) > y.at(ray)
    assert core.scale_max(x, y) == x.max(y) or core.scale_max(x, y).le(x.max(y)) and x.max(y).le(core.scale_max(x, y))
    total = core.scale_add(x, y)
    assert total.le(x + y) and (x + y).le(total)


@needs_core
def test_axis_names_round_trip():
    odd = Mono.of(**{"a b%c\tä": 1})
    assert core.witness(odd, Mono()) == {"a b%c\tä": 1}
    with pytest.raises(core.CoreError):
        core.le(Mono.from_dict({"": 1}), Mono())


@needs_core
def test_malformed_requests_are_refused():
    assert core.request("le 1 0 1 0").startswith("error ")
    assert core.request("le 1 1 2 w 1 1 w 1 1 1 1 0").startswith("error ")      # a repeated axis
    assert core.request("le 1 1 1 w 1 0 1 1 0").startswith("error ")            # a zero denominator
    with pytest.raises(core.CoreError):
        core.scale_max(Mono(), Mono.of(width=1)) and core._answer("nope", Mono(), Mono())


@needs_core
def test_replay_reruns_a_log_and_flags_a_tampered_reply(tmp_path, monkeypatch):
    log = tmp_path / "core.log"
    monkeypatch.setenv("TE_CORE_LOG", str(log))
    scales = _scales()
    for x, y in product(scales[:4], scales[6:8]):
        core.le(x, y)
        core.witness(y, x)
        core.scale_max(x, y)
    monkeypatch.delenv("TE_CORE_LOG")
    assert core.replay(log) == 0
    lines = log.read_text(encoding="utf-8").splitlines()
    request, reply = lines[0].split("\t")
    tampered = reply.replace("true", "false") if "true" in reply else reply.replace("false", "true")
    log.write_text("\n".join([f"{request}\t{tampered}", *lines[1:]]) + "\n", encoding="utf-8")
    assert core.replay(log) == 1
