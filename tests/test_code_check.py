"""`tools.code_check` on the repository against `tools.code_check_allow`, and every rule on planted sources: a
violation it must flag and a near miss it must not."""
from __future__ import annotations

import textwrap
from collections import Counter

import pytest

from tools import code_check
from tools.code_check_allow import ALLOWED

BASE = "tensor_engine/primitives/base.py"
PRIMITIVE = """
from ..rules import rule

class Primitive:
    def shape(self, op):
        return op.shape

    # ----- theory (`rules`) ---
    def forward(self, op, xs):
        return rule(op, xs)

    def hook(self, op):
        return ()

    def traced(self):
        return ()

    # ----- liveness (`liveness`) ---
    def constants(self, op, step):
        import torch
        return torch.zeros(1)

    # ----- execution (`torch_model.GraphModel`) ---
    def run(self, op, xs, w, ctx):
        import torch
        return torch.autograd.grad(xs, w)
"""
SOLVE = "from . import rules\nfrom . import exponents\n"
SUPPORT = {"tensor_engine/solve.py": SOLVE, "tensor_engine/rules.py": "def rule(op, xs):\n    return xs\n",
           "tensor_engine/exponents.py": "", "tensor_engine/liveness.py": "import torch\n",
           "tensor_engine/torch_model.py": "import torch\n", BASE: PRIMITIVE}


def flagged(path: str, text: str, rule: str) -> list[code_check.Violation]:
    files = {**SUPPORT, path: textwrap.dedent(text)}
    sources = {p: code_check.Source(p, t) for p, t in files.items()}
    return [v for v in code_check.check(sources) if v.rule == rule and v.path == path]


# (rule, path, planted violation, near miss)
CASES = [
    ("bare-except", "tensor_engine/a.py",
     "try:\n    f()\nexcept:\n    pass\n",
     "try:\n    f()\nexcept KeyError:\n    raise ValueError('x')\n"),
    ("broad-except", "tensor_engine/a.py",
     "try:\n    f()\nexcept Exception:\n    g()\n",
     "try:\n    f()\nexcept Exception as e:\n    raise ValueError('x') from e\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:\n        return None\n",
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:  # absent: no reading\n        return None\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        return g(x)\n    except (KeyError,\n            ValueError):\n        return None\n",
     "def f(x):\n    try:\n        return g(x)\n    except (KeyError,  # absent: no reading\n            ValueError):\n"
     "        return None\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        r = g(x)\n    except ZeroDivisionError:\n        r = 0\n    return r\n",
     "def f(x):\n    try:\n        r = g(x)\n    except KeyError:\n        r = 0\n    raise ValueError(r)\n"),
    ("getattr-default", "tensor_engine/primitives/a.py",
     "def f(op):\n    return getattr(op, 'rank', None)\n",
     "def f(op):\n    return getattr(op, '__name__', None)\n"),
    ("attrs-default", "tensor_engine/a.py",
     "def f(op):\n    return op.attrs['kind'], op.attrs.get('kind', 'rms')\n",
     "def f(op):\n    return op.attrs['gain'] if 'gain' in op.attrs else op.attrs.get('gain', 1)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "def f(x):\n    return x * 0.5\n",
     "def f(x):  # boundary: float — HiGHS input\n    return x * 0.5\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import math as m\ndef f(x):\n    return m.log(x)\n",
     "import math\ndef f(x, y):\n    return math.gcd(x, y) if -0.5 < x else 0\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "class Base:\n    def value(self):\n        return 0.5\n"
     "class Child(Base):\n    def value(self):\n        return 0.5\n",
     "class Base:\n    def value(self):  # boundary: float — report\n        return 0.5\n"
     "class Child(Base):\n    def value(self):\n        return 0.5\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import numpy\nX = numpy.zeros(2)\n",
     "# boundary: float — a quadrature module\nimport numpy\nX = numpy.zeros(2)\n"),
    ("float-equality", "tensor_engine/a.py",
     "def f(w):\n    return sum(w) == 1.0\n",
     "def f(t, d):\n    return t.item() == 0.0 or d.get('k', 1.0) == 1.0\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "import torch\nfrom .base import Primitive\nclass Act(Primitive):\n    def forward(self, op, xs):\n"
     "        return torch.autograd.grad(xs, xs)\n",
     "from .base import Primitive\nclass Act(Primitive):\n    def run(self, op, xs, w, ctx):\n        import torch\n"
     "        return torch.autograd.grad(xs, w)\n    def constants(self, op, step):\n        import torch\n"
     "        return torch.zeros(1)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "import torch\nfrom .base import Primitive\ndef slope(x):\n    return torch.func.grad(x)\n"
     "class Act(Primitive):\n    def forward(self, op, xs):\n        return slope(xs)\n",
     "import torch\nfrom .base import Primitive\ndef slope(x):\n    return torch.func.grad(x)\n"
     "class Act(Primitive):\n    def run(self, op, xs, w, ctx):\n        return slope(xs)\n"),
    ("derivation-imports-execution", "tensor_engine/exponents.py",
     "import torch\n",
     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n"
     "def f():\n    import torch\n    return torch\n"),
    ("derivation-imports-execution", "tensor_engine/__init__.py",
     "from . import solve\nfrom .torch_optim import EngineOptimizer\n",
     "from . import solve\nfrom .optim import EngineOptimizer\n"),
    ("role-from-name", "tensor_engine/a.py",
     "def f(param):\n    return 2 if param.name.endswith('lm_head') else 1\n",
     "def f(op):\n    return 2 if op.kind == 'norm' else 1\n"),
    ("role-from-name", "tensor_engine/a.py",
     "def f(p):\n    return p.name in ('wte', 'h.attn.c_proj')\n",
     "def f(field_name):\n    return field_name in ('weight_reads', 'steps')\n"),
    ("handwritten-exponent", "tests/test_a.py",
     "def test_x():\n    d = derive(g)\n    m = Model(d)\n    assert d.rules['w'].lr == Fraction(-1, 2)\n",
     "def test_x():\n    d = derive(g)\n    assert d.rules['w'].lr == Fraction(-1, 2)\n"),
    ("count-only-test", "tests/test_a.py",
     "def test_x():\n    assert len(f()) == 2\n",
     "def test_x():\n    assert len(set(f())) == 2\n"),
    ("unconditional-skip", "tests/test_a.py",
     "import pytest\ndef test_x():\n    pytest.skip('later')\n",
     "import pytest\ndef test_x(lean):\n    if not lean:\n        pytest.skip('needs lean')\n"),
    ("xfail-not-strict", "tests/test_a.py",
     "import pytest\n@pytest.mark.xfail(reason='bug')\ndef test_x():\n    f()\n",
     "import pytest\n@pytest.mark.xfail(reason='bug', strict=True)\ndef test_x():\n    f()\n"),
    ("bare-tolerance", "tests/test_a.py",
     "def test_x():\n    x = rng.standard_normal(100).mean()\n    assert x == approx(0, abs=0.05)\n",
     "def test_x():\n    x = rng.standard_normal(100).mean()\n"
     "    assert x == approx(0, abs=BAND) and f() == approx(1.0156, abs=1e-3)\n"),
    ("semicolon", "tensor_engine/a.py",
     "x = 1; y = 2\n",
     "x = '1; 2'\n"),
    ("dead-code", "tensor_engine/a.py",
     "def never_named_elsewhere():\n    \"\"\"never_named_elsewhere\"\"\"\n    return 1  # never_named_elsewhere\n",
     "def used():\n    return 1\n\nVALUE = used()\n"),
]
DUPLICATE = """
from . import rules
def {name}(op, xs):
    out = []
    for i, x in enumerate(xs):
        if x is None or i in op.skip:
            out.append(rules.zero(op, i))
        else:
            out.append(rules.scale(op, x) * rules.gain(op, i))
    return out, len(out)
"""


@pytest.mark.parametrize("rule, path, planted, near", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_rule_flags_its_planted_violation_and_not_its_near_miss(rule, path, planted, near):
    assert flagged(path, planted, rule), f"{rule} missed its planted violation"
    assert not flagged(path, near, rule), f"{rule} flagged its near miss"


def test_constant_hooks_are_public_op_methods_of_primitive_with_a_constant_body():
    sources = {p: code_check.Source(p, textwrap.dedent(t)) for p, t in SUPPORT.items()}
    hooks = [v.scope for v in code_check.check(sources) if v.rule == "constant-hook"]
    assert hooks == ["Primitive.hook"]          # not `forward` (a rule), `traced` (self-only metadata), `run`


def test_functions_equal_up_to_renaming_locals_are_duplicates_and_different_callees_are_not():
    a = DUPLICATE.format(name="first")
    b = DUPLICATE.format(name="second").replace("xs", "inputs").replace("out", "result")
    c = DUPLICATE.format(name="third").replace("rules.gain", "rules.share")
    sources = {p: code_check.Source(p, t) for p, t in {"tensor_engine/a.py": a, "tensor_engine/b.py": b,
                                                        "tensor_engine/c.py": c}.items()}
    found = {v.path for v in code_check.check(sources) if v.rule == "duplicate-function"}
    assert found == {"tensor_engine/a.py", "tensor_engine/b.py"}


def test_every_rule_has_a_rationale_and_a_planted_case():
    planted = {c[0] for c in CASES} | {"constant-hook", "duplicate-function"}
    assert set(code_check.RULES) - {r for r in code_check.RULES if r.startswith("ruff-")} == planted


def test_allowlist_entries_name_rules_and_carry_reasons():
    assert all(a.rule in code_check.RULES and a.reason.strip() and a.count > 0 for a in ALLOWED)
    keys = [(a.rule, a.path, a.scope) for a in ALLOWED]
    assert len(keys) == len(set(keys))


def test_repository_has_no_violation_beyond_the_allowlist_and_no_stale_entry():
    found = Counter(v.key for v in code_check.repo_violations())
    allowed = {(a.rule, a.path, a.scope): a.count for a in ALLOWED}
    new = sorted(f"{k} x{n - allowed.get(k, 0)}" for k, n in found.items() if n > allowed.get(k, 0))
    stale = sorted(f"{k}: allowed {n}, found {found.get(k, 0)}" for k, n in allowed.items() if found.get(k, 0) < n)
    assert not new, "new violations (fix them; `python -m tools.code_check --list`):\n" + "\n".join(new)
    assert not stale, "stale allowlist entries (lower or remove them):\n" + "\n".join(stale)
