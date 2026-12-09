"""`tools.code_check` on the repository against `tools.code_check_allow`, the allowlist only shrinking against the
merge base, and every rule on planted sources: a violation it must flag and a near miss it must not."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from collections import Counter

import pytest

from tools import code_check, pytest_reads
from tools.code_check_allow import BENIGN, DEFECTS

ALLOWLIST = "tools/code_check_allow.py"
BASE = "tensor_engine/primitives/base.py"
PRIMITIVE = """
from functools import cached_property as cached_alias
from ..rules import rule

prop_alias = property

class Primitive:
    order: int = 1
    named = None
    stated: bool = False    # Top: claims nothing
    probedattr: bool = False    # Probed: `soundness.check_probedattr`
    unstated: bool = False  # Top: 
    lam = lambda self, op: ()
    getter = property(lambda self: ())
    kind: str               # declared by every primitive

    def shape(self, op):
        return op.shape

    @property
    def prop(self):
        return ()

    @functools.cached_property
    def cached(self):
        return ()

    @cached_alias
    def aliased(self):
        return ()

    @prop_alias
    def rebound(self):
        return ()

    def computed(self, op, order=1):
        return order + 1

    @property
    def topprop(self):
        '''Top: claims nothing.'''
        return ()

    def defaulted(self, op, proven=True):
        return proven

    def passed(self, op, given):
        return given

    def emptied(self, op):
        '''Top: '''
        return ()

    # ----- theory (`rules`) ---
    def forward(self, op, xs):
        return rule(op, xs)

    def hook(self, op):
        return ()

    def positional(self, op, /):
        return ()

    def top(self, op):
        '''Top: claims nothing.'''
        return ()

    def probed(self, op):
        '''Probed: `soundness.check_probed`.'''
        return False

    def mentions(self, op):
        '''Probed: a probe not named as `soundness.check_x`.'''
        return False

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
MARK = "# boundary: float — a numeric report value"
SUPPORT = {"tensor_engine/solve.py": SOLVE, "tensor_engine/rules.py": "def rule(op, xs):\n    return xs\n",
           "tensor_engine/exponents.py": f"class Mono:\n    pass\ndef ratio(x):  {MARK}\n    return x / 2\n",
           "tensor_engine/tolerances.py": "TOL = 1e-9\nSTEPS = 8\n", "tensor_engine/liveness.py": "import torch\n",
           "tensor_engine/sampling.py": "import numpy\ndef draw():\n    return numpy.random.standard_normal(9)[0]\n",
           "tensor_engine/torch_model.py": "import torch\n", BASE: PRIMITIVE,
           "tensor_engine/helpers.py": "from importlib import import_module\nfrom torch.func import grad\n"
                                       "from fractions import Fraction\nfrom math import gcd\n",
           "tests/slope_null.py": "LEVEL = 0.997\n",
           "tests/bands.py": "from tests.slope_null import LEVEL\ndef z(tests=1, level=LEVEL):\n    return tests\n"
                             "def mean(draws, tests=1, level=LEVEL):\n    return z(tests, level)\n"}
SLOPE = "import torch as th\nfrom torch.autograd import grad\nfrom .base import Primitive\n" \
        "def inner(x):\n    return th.func.grad(x)\ndef middle(x):\n    return inner(x)\n" \
        "def drawn(x):\n    return grad(x, x)\n"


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
    ("broad-except", "tensor_engine/a.py",            # a raise in a def the handler only defines does not re-raise
     "try:\n    f()\nexcept Exception:\n    def later():\n        raise ValueError('x')\n    keep(later)\n",
     "try:\n    f()\nexcept Exception:\n    log()\n    raise\n"),
    ("swallow-except", "tensor_engine/a.py",          # a comment exempts nothing
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:  # absent: no reading\n        return None\n",
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:\n        r = 0\n    raise ValueError(x)\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        return g(x)\n    except (KeyError,\n            ValueError):\n        return None\n",
     "def f(x):\n    try:\n        return g(x)\n    except (KeyError,\n            ValueError):\n"
     "        return fallback(x)\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        r = g(x)\n    except ZeroDivisionError:\n        r = NONE\n    return r\nNONE = 0\n",
     "def f(x):\n    try:\n        r = g(x)\n    except KeyError:\n        r = 0\n    raise ValueError(r)\n"),
    ("getattr-default", "tensor_engine/primitives/a.py",
     "def f(op):\n    return getattr(op, 'rank', None)\n",
     "def f(op):\n    return getattr(op, '__name__', None)\n"),
    ("getattr-default", "tensor_engine/a.py",         # an aliased getattr, receiver and default
     "look = getattr\nD = None\ndef f(op):\n    o = op\n    return look(o, 'rank', D)\n",
     "look = getattr\nD = None\ndef f(config):\n    c = config\n    return look(c, 'rank', D)\n"),
    ("attrs-default", "tensor_engine/a.py",           # one membership check does not exempt the key everywhere
     "def f(op):\n    return op.attrs['gain'] if 'gain' in op.attrs else 1\n"
     "def g(op):\n    return op.attrs.get('gain', 1)\n",
     "def g(op):\n    return op.attrs.get('gain', 1)\n"),
    ("attrs-default", "tensor_engine/a.py",
     "KEY = 'kind'\ndef f(op):\n    a = op.attrs\n    return op.attrs['kind'], a.get(KEY, 'rms')\n",
     "def f(op):\n    a = op.attrs\n    return op.attrs['kind'], a.get('other', 'rms')\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "def f(x):\n    return x * 0.5\n",
     f"def f(x):  {MARK}\n    return x * 0.5\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import math as m\ndef f(x):\n    return m.log(x)\n",
     "import math\ndef f(x, y):\n    return math.gcd(x, y) if -0.5 < x else 0\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "from numpy import log\ndef f(x):\n    return log(x)\n",
     "def log(x):\n    return x\ndef f(x):\n    return log(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "from math import sqrt\ndef f(x):\n    return sqrt(x)\n",
     "from math import isqrt\ndef f(x):\n    return isqrt(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "real = float\ndef f(x):\n    return real(x)\n",
     "from fractions import Fraction\nreal = Fraction\ndef f(x):\n    return real(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "HALF = 1 / 2\n",
     "from fractions import Fraction\nHALF = Fraction(1, 2)\nTWO = 4 // 2\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # a float constant imported from outside the exact layer
     "from .tolerances import TOL\ndef f(x):\n    return x < TOL\n",
     "from .tolerances import STEPS\ndef f(x):\n    return x < STEPS\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # a statement mark exempts its statement only
     f"A = 0.5  {MARK}\nB = 0.5\n",
     f"A = 0.5  {MARK}\nB = A\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # a multi-line statement marked on its first line
     f"A = 1\nB = scale(  {MARK}\n    A)\nC = 0.5\n",
     f"A = 1\nB = scale(  {MARK}\n    0.5,\n    A)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # a reason of fewer than three words is no mark
     "def f(x):  # boundary: float — HiGHS input\n    return x * 0.5\n",
     "def f(x):  # boundary: float - HiGHS solver input\n    return x * 0.5\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # an override does not inherit its base's mark
     f"class Base:\n    def value(self):  {MARK}\n        return 0.5\n"
     "class Child(Base):\n    def value(self):\n        return 0.5\n",
     f"class Base:\n    def value(self):  {MARK}\n        return 0.5\n"
     f"class Child(Base):\n    def value(self):  {MARK}\n        return 0.5\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # no module marks
     f"{MARK}\nimport numpy\nX = numpy.zeros(2)\n",
     f"import numpy\nX = numpy.zeros(2)  {MARK}\n"),
    ("float-in-exact", "tensor_engine/exponents.py",   # a mark inside a def's body is not its header
     f"def f(x):\n    {MARK}\n    y = x\n    return y * 0.5\n",
     f"def f(\n    x,\n):  {MARK}\n    return x * 0.5\n"),
    ("mixed-boundary", "tensor_engine/exponents.py",
     f"from fractions import Fraction\ndef f(x):  {MARK}\n    return Fraction(x) * 0.5\n",
     f"from fractions import Fraction\ndef f(x):  {MARK}\n    return x * 0.5\nHALF = Fraction(1, 2)\n"),
    ("mixed-boundary", "tensor_engine/sde.py",
     f"from .exponents import Mono\ndef f(x):  {MARK}\n    return Mono.of(x)\n",
     f"from .exponents import ratio\ndef f(x):  {MARK}\n    return ratio(x)\n"),
    ("float-equality", "tensor_engine/a.py",
     "def f(w):\n    return sum(w) == 1.0\n",
     "def f(t, d):\n    return d.get('k', 1.0) == 1.0\n"),
    ("float-equality", "tensor_engine/a.py",           # a name bound to a float constant
     "ONE = 1.0\ndef f(parts):\n    return sum(parts) == ONE\n",
     "ONE = 1\ndef f(parts):\n    return sum(parts) == ONE\n"),
    ("float-equality", "tensor_engine/a.py",           # an executed scalar is no exemption
     "def f(t):\n    return t.item() == 0.0\n",
     "def f(t):\n    return t.item() <= 0.0\n"),
    ("float-equality", "tensor_engine/a.py",           # the absence default only against its own literal
     "def f(d):\n    return d.get('k', 1.0) == 2.0\n",
     "def f(d):\n    return d.get('k', 2.0) == 2.0\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "import torch\nfrom .base import Primitive\nclass Act(Primitive):\n    def forward(self, op, xs):\n"
     "        return torch.autograd.grad(xs, xs)\n",
     "from .base import Primitive\nclass Act(Primitive):\n    def run(self, op, xs, w, ctx):\n        import torch\n"
     "        return torch.autograd.grad(xs, w)\n    def constants(self, op, step):\n        import torch\n"
     "        return torch.zeros(1)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",     # aliased torch, a helper two hops away
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return middle(xs)\n",
     SLOPE + "class Act(Primitive):\n    def run(self, op, xs, w, ctx):\n        return middle(xs)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",     # `from torch.autograd import grad`, via self
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return self.slope(xs)\n"
     "    def slope(self, xs):\n        return drawn(xs)\n",
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return xs\n"
     "    def slope(self, xs):\n        return drawn(xs)\n"),
    ("derivation-imports-execution", "tensor_engine/exponents.py",
     "import torch\n",
     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n"
     "def f():\n    import torch\n    return torch\n"),
    ("derivation-imports-execution", "tensor_engine/exponents.py",   # the else branch of TYPE_CHECKING runs
     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    pass\nelse:\n    import torch\n",
     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\nelse:\n    pass\n"),
    ("derivation-imports-execution", "tensor_engine/__init__.py",
     "from . import solve\nfrom .torch_optim import EngineOptimizer\n",
     "from . import solve\nfrom .optim import EngineOptimizer\n"),
    ("role-from-name", "tensor_engine/a.py",
     "def f(param):\n    return 2 if param.name.endswith('lm_head') else 1\n",
     "def f(op):\n    return 2 if op.kind == 'norm' else 1\n"),
    ("role-from-name", "tensor_engine/a.py",
     "def f(p):\n    return p.name in ('wte', 'h.attn.c_proj')\n",
     "def f(field_name):\n    return field_name in ('weight_reads', 'steps')\n"),
    ("role-from-name", "tensor_engine/a.py",           # through method calls and str()
     "def f(name):\n    return name.lower().endswith('lm_head')\n",
     "def f(name):\n    return name.lower().endswith('_reads')\n"),
    ("role-from-name", "tensor_engine/a.py",
     "HEAD = 'wte'\ndef f(p):\n    n = str(p.name)\n    return (n, 1) == (HEAD, 1)\n",
     "HEAD = 'steps'\ndef f(p):\n    n = str(p.name)\n    return (n, 1) == (HEAD, 1)\n"),
    # frontend-direct-read: builder code reaches around the read log only in the agreed exceptions
    ("frontend-direct-read", "tensor_engine/primitives/norm.py",
     "def eps(op, mod):\n    return vars(mod)['eps']\n",
     "def eps(op, mod):\n    return mod.eps\n"),
    ("frontend-direct-read", "tensor_engine/frontend.py",
     "class _Builder:\n    def f(self, n):\n        return n._kwargs, getattr(n, '_args')\n",
     "class _Builder:\n    def f(self, n):\n        return n.kwargs, getattr(n, 'args')\n"),
    ("frontend-direct-read", "tensor_engine/frontend.py",
     "class _Builder:\n    def other(self):\n        return self.raw_modules\n",
     "class _Builder:\n    def __init__(self):\n        self.views = self.raw_modules\n"
     "def helper(n):\n    return n._args\n"),
    ("frontend-direct-read", "tensor_engine/primitives/mix.py",
     "o = object\ndef f(m):\n    return o.__getattribute__(m, 'eps'), m.__dict__\n",
     "def f(m):\n    return type(m).__name__, m.eps\n"),
    ("handwritten-exponent", "tests/test_a.py",
     "def test_x():\n    d = derive(g)\n    m = Model(d)\n    assert d.rules['w'].lr == Fraction(-1, 2)\n",
     "from tests.references import MUP\ndef test_x():\n    d = derive(g)\n    m = Model(d)\n"
     "    assert d.rules['w'].lr == MUP.rules['w'].lr\n"),
    ("handwritten-exponent", "tests/test_a.py",       # a name bound to a Fraction literal is a literal
     "HALF = Fraction(-1, 2)\ndef test_x():\n    d = derive(g)\n    m = Model(d)\n    assert d.rules['w'].lr == HALF\n",
     "def test_x():\n    d = derive(g)\n    e = derive(h)\n    m = Model(d)\n"
     "    assert d.rules['w'].lr == e.rules['w'].lr\n"),
    ("count-only-test", "tests/test_a.py",
     "def test_x():\n    assert len(f()) == 2\n",
     "def test_x():\n    assert len(set(f())) == 2\n"),
    ("count-only-test", "tests/test_a.py",            # asserts in a nested def the test never calls do not count
     "def test_x():\n    def check(v):\n        assert v == 2\n    assert len(f()) == 2\n",
     "def test_x():\n    def check(v):\n        assert v == 2\n    assert len(f()) == 2\n    check(f()[0])\n"),
    ("count-only-test", "tests/test_a.py",
     "import pytest\ndef test_x():\n    later = lambda: pytest.fail('x')\n    assert len(f()) == 2\n",
     "import pytest\ndef test_x():\n    assert len(f()) == 2\n    run(lambda: pytest.fail('x'))\n"),
    ("unconditional-skip", "tests/test_a.py",
     "import pytest\ndef test_x():\n    pytest.skip('later')\n",
     "import pytest\ndef test_x(lean):\n    if not lean:\n        pytest.skip('needs lean')\n"),
    ("unconditional-skip", "tests/test_a.py",         # a constant test decides nothing
     "import pytest\nALWAYS = True\ndef test_x():\n    if ALWAYS:\n        pytest.skip('later')\n",
     "import pytest\nfrom tests.lean_runner import HAVE_LEAN\ndef test_x():\n    if not HAVE_LEAN:\n"
     "        pytest.skip('needs lean')\n"),
    ("unconditional-skip", "tests/test_a.py",
     "from pytest import mark\n@mark.skipif(True, reason='later')\ndef test_x():\n    f()\n",
     "from pytest import mark\n@mark.skipif(HAVE, reason='later')\ndef test_x():\n    f()\n"),
    ("xfail-not-strict", "tests/test_a.py",
     "import pytest\n@pytest.mark.xfail(reason='bug')\ndef test_x():\n    f()\n",
     "import pytest\n@pytest.mark.xfail(reason='bug', strict=True)\ndef test_x():\n    f()\n"),
    ("xfail-not-strict", "tests/test_a.py",           # an imperative xfail, even beside an assert
     "import pytest\ndef test_x():\n    if broken():\n        pytest.xfail('bug')\n    assert False\n",
     "import pytest\nSTRICT = True\n@pytest.mark.xfail(reason='bug', strict=STRICT)\ndef test_x():\n    f()\n"),
    ("bare-tolerance", "tests/test_a.py",
     "def test_x():\n    x = rng.standard_normal(100).mean()\n    assert x == approx(0, abs=0.05)\n",
     "def test_x():\n    x = rng.standard_normal(100).mean()\n"
     "    assert x == approx(0, abs=band(100)) and f() == approx(1.0156, abs=1e-3)\n"),
    ("bare-tolerance", "tests/test_a.py",             # a name bound to a literal is a literal
     "BAND = 0.05\ndef draw():\n    return rng.standard_normal(100).mean()\n"
     "def test_x():\n    assert draw() == approx(0, abs=BAND)\n",
     "BAND = band(100)\ndef draw():\n    return rng.standard_normal(100).mean()\n"
     "def test_x():\n    assert draw() == approx(0, abs=BAND)\n"),
    ("semicolon", "tensor_engine/a.py",
     "x = 1; y = 2\n",
     "x = '1; 2'\n"),
    ("dead-code", "tensor_engine/a.py",
     "def never_named_elsewhere():\n    \"\"\"never_named_elsewhere\"\"\"\n    return 1  # never_named_elsewhere\n",
     "def used():\n    return 1\n\nVALUE = used()\n"),
    ("dead-code", "tensor_engine/a.py",               # a same-named local elsewhere keeps nothing alive
     "def helper():\n    return 1\ndef user():\n    helper = 2\n    return helper\nVALUE = user()\n",
     "def helper():\n    return 1\ndef user():\n    return helper()\nVALUE = user()\n"),
    ("dead-code", "tensor_engine/a.py",               # recursion is no reference
     "def again(n):\n    return again(n - 1) if n else 0\n",
     "def again(n):\n    return again(n - 1) if n else 0\nVALUE = again(2)\n"),
    # boundary marks: the reason anchored at the comment's start, three distinct words of three letters or more
    ("float-in-exact", "tensor_engine/exponents.py",
     "A = 0.5  # boundary: float — x y z\nB = 0.5  # boundary: float — aaa aaa aaa\n",
     "A = 0.5  # boundary: float — HiGHS objective handoff\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     f"A = 0.5  # see below {MARK}\n",
     f"A = 0.5  {MARK}\n"),
    ("star-import", "tensor_engine/a.py",
     "from math import *\n",
     "from math import gcd\n"),
    ("dynamic-import", "tensor_engine/a.py",
     "def f(x):\n    return __import__('math').sqrt(x)\n",
     "def f(x):\n    return x.sqrt()\n"),
    ("dynamic-import", "tensor_engine/exponents.py",
     "def f(x):\n    return x * eval('0.5')\n",
     "def f(x, evaluate):\n    return x * evaluate('0.5')\n"),
    ("dynamic-import", "tensor_engine/a.py",
     "import importlib\nimport numpy as np\nA = importlib.import_module('numpy')\nB = getattr(np, 'log')\n",
     "import numpy as np\nB = np.log\nC = getattr(config, 'log')\n"),
    # float-in-exact: any load of float, through element-wise aliases and class attributes
    ("float-in-exact", "tensor_engine/exponents.py",
     "def f(xs):\n    return list(map(float, xs))\n",
     "def f(xs: list[float]) -> float:\n    return isinstance(xs, (int, float))\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "def f(x, cast=float):\n    return cast(x)\n",
     "from fractions import Fraction\ndef f(x, cast=Fraction):\n    return cast(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "X = float.fromhex('0x1p-1')\n",
     "X = int.from_bytes(b'1', 'big')\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "real, other = float, int\ndef f(x):\n    return real(x)\n",
     "real, other = int, str\ndef f(x):\n    return real(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "def f(x):\n    for cast in (float,):\n        x = cast\n    return (g := x)\n",
     "def f(x):\n    for cast in (int,):\n        x = cast\n    return (g := x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import math\nclass K:\n    cast = math.sqrt\ndef f(x):\n    return K.cast(x)\n",
     "import math\nclass K:\n    cast = math.isqrt\ndef f(x):\n    return K.cast(x)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import math\nA = math.inf\nB = 2 ** -1\nC = pow(2, -1)\n",
     "A = 2 ** 3\nB = pow(2, 3)\nC = 7 // 2\n"),
    ("float-in-exact", "tensor_engine/exponents.py",
     "import random\nA = random.random()\n",
     "import fractions\nA = fractions.Fraction(1)\n"),
    ("float-in-exact", "tensor_engine/exponents.py",       # an f-string spares a bare name, not an expression
     "import math\nA = f'{math.sqrt(2)}'\n",
     "import math\nA = f'{math.pi}'\n"),
    ("getattr-default", "tensor_engine/a.py",
     "look, other = getattr, hasattr\ndef f(op):\n    return look(op, 'rank', 0 + 0)\n",
     "look, other = hasattr, getattr\ndef f(op):\n    return look(op, 'rank')\n"),
    ("getattr-default", "tensor_engine/a.py",              # only real dunders are exempt
     "def f(op):\n    return getattr(op, '__rank', None)\n",
     "def f(op):\n    return getattr(op, '__rank__', None)\n"),
    ("mixed-boundary", "tensor_engine/exponents.py",
     f"from fractions import Fraction\ndef f(x):  {MARK}\n    cast, z = Fraction, 0\n    return cast(x)\n",
     f"from fractions import Fraction\ndef f(x):  {MARK}\n    cast, z = abs, 0\n    return cast(x)\n"),
    # numeric-in-derivation: conservative edges and the whole measuring family
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     SLOPE + "class H:\n    @staticmethod\n    def slope(x):\n        return inner(x)\n"
     "class Act(Primitive):\n    def forward(self, op, xs):\n        return H.slope(xs)\n",
     SLOPE + "class H:\n    @staticmethod\n    def slope(x):\n        return x\n"
     "class Act(Primitive):\n    def forward(self, op, xs):\n        return H.slope(xs)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     SLOPE + "class H:\n    def slope(self, x):\n        return inner(x)\n"
     "class Act(Primitive):\n    def forward(self, op, xs):\n        return H().slope(xs)\n",
     SLOPE + "class H:\n    def slope(self, x):\n        return x\n"
     "class G:\n    def slope(self, x):\n        return inner(x)\n"
     "class Act(Primitive):\n    def forward(self, op, xs):\n        return H().slope(xs)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return type(self).slope(xs)\n"
     "    def slope(xs):\n        return middle(xs)\n",
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return type(op).slope(xs)\n"
     "    def slope(xs):\n        return middle(xs)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return of(op).slope(xs)\n"
     "class Other(Primitive):\n    def slope(self, xs):\n        return drawn(xs)\n",
     SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return of(op).shape(xs)\n"
     "class Other(Primitive):\n    def slope(self, xs):\n        return drawn(xs)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "import numpy as np\nfrom scipy import stats\nfrom .base import Primitive\nclass Act(Primitive):\n"
     "    def forward(self, op, xs):\n        return np.random.randn(3), stats.norm.rvs(), xs.backward()\n",
     "import numpy as np\nfrom scipy import stats\nfrom .base import Primitive\nclass Act(Primitive):\n"
     "    def forward(self, op, xs):\n        return np.zeros(3), stats.norm.pdf(0), xs.forward()\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "import torch\nfrom .base import Primitive\nclass Act(Primitive):\n    def forward(self, op, xs):\n"
     "        return super().forward(op, torch.rand_like(xs))\n",
     "import torch\nfrom .base import Primitive\nclass Act(Primitive):\n    def forward(self, op, xs):\n"
     "        return super().forward(op, torch.zeros_like(xs))\n"),
    # except clauses: resolved names, contextlib.suppress, raises that cannot leave the handler
    ("broad-except", "tensor_engine/a.py",
     "import builtins\nE = Exception\nERRS = (KeyError, builtins.BaseException)\ntry:\n    f()\nexcept E:\n    pass\n"
     "try:\n    f()\nexcept ERRS:\n    pass\n",
     "E = KeyError\nERRS = (KeyError, ValueError)\ntry:\n    f()\nexcept ERRS:\n    raise\n"),
    ("broad-except", "tensor_engine/a.py",
     "import contextlib\ndef f(x):\n    with contextlib.suppress(Exception):\n        g(x)\n",
     "import contextlib\ndef f(x):\n    with contextlib.suppress(KeyError):\n        g(x)\n"),
    ("broad-except", "tensor_engine/a.py",
     "try:\n    f()\nexcept Exception:\n    if False:\n        raise\n    try:\n        raise ValueError('x')\n"
     "    except ValueError:\n        pass\n",
     "try:\n    f()\nexcept Exception:\n    if ready():\n        raise\n    try:\n        raise ValueError('x')\n"
     "    except KeyError:\n        pass\n"),
    ("swallow-except", "tensor_engine/a.py",          # the signal must be raised in the body it guards
     "def f(x):\n    if x is None:\n        raise KeyError(x)\n    try:\n        return g(x)\n    except KeyError:\n"
     "        return None\n",
     "def f(x):\n    try:\n        if x:\n            raise KeyError(x)\n        return g(x)\n    except KeyError:\n"
     "        return None\n"),
    ("swallow-except", "tensor_engine/a.py",
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:\n        log(x)\n        return [] if x else {}\n",
     "def f(x):\n    try:\n        return g(x)\n    except KeyError:\n        return recover(x)\n"),
    # count-only: either operand, constants, len vs len, sum(1 ...), helpers, async and nested-class tests
    ("count-only-test", "tests/test_a.py",
     "N = 2\ndef test_x():\n    assert N == len(f()) and len(f()) == len(g()) and sum(1 for _ in f()) == 2\n",
     "N = 2\ndef test_x():\n    assert N == len(f()) and f()[0] == g()\n"),
    ("count-only-test", "tests/test_a.py",
     "def check(v):\n    assert len(v) == 2\ndef test_x():\n    check(f())\n",
     "def check(v):\n    assert v == [1, 2]\ndef test_x():\n    check(f())\n    assert len(f()) == 2\n"),
    ("count-only-test", "tests/test_a.py",
     "class TestA:\n    class TestB:\n        async def test_x(self):\n            assert len(f()) == 2\n",
     "class TestA:\n    class TestB:\n        async def test_x(self):\n            assert len(f()) == 2\n"
     "            assert f()[0] == 1\n"),
    ("count-only-test", "tests/test_a.py",            # only real assertion calls count as checks
     "def raises(x):\n    return x\ndef test_x():\n    assert len(f()) == 2\n    raises(1)\n",
     "import pytest\ndef test_x():\n    assert len(f()) == 2\n    with pytest.raises(ValueError):\n        f(-1)\n"),
    # unconditional skips
    ("unconditional-skip", "tests/test_a.py",
     "import pytest\ndef test_x():\n    with ctx():\n        pytest.skip('later')\n",
     "import pytest\ndef test_x():\n    try:\n        f()\n    except ImportError:\n        pytest.skip('optional')\n"),
    ("unconditional-skip", "tests/test_a.py",
     "import pytest\ndef test_x(x):\n    if not False:\n        pytest.skip('a')\n"
     "    if 1 == 1:\n        pytest.skip('b')\n"
     "    if True or x:\n        pytest.skip('c')\n",
     "import pytest\ndef test_x(x):\n    if x or True:\n        pytest.skip('c')\n"),
    ("unconditional-skip", "tests/test_a.py",
     "import pytest\nimport unittest\n@pytest.mark.skipif(condition=True, reason='r')\ndef test_x():\n    f()\n"
     "@unittest.skip('r')\ndef test_y():\n    f()\ndef test_z():\n    raise pytest.skip.Exception('r')\n",
     "import pytest\n@pytest.mark.skipif(condition=HAVE, reason='r')\ndef test_x():\n    f()\n"
     "def test_z(x):\n    if x:\n        raise pytest.skip.Exception('r')\n"),
    ("xfail-not-strict", "tests/test_a.py",
     "import pytest\nif FLAKY:\n    mark = pytest.mark.xfail\n",
     "import pytest\nif FLAKY:\n    mark = pytest.mark.slow\n"),
    # role-from-name: loop names, resolved literal sets, subscripts, regexes, match
    ("role-from-name", "tensor_engine/a.py",
     "def f(model):\n    for n, p in model.named_parameters():\n        if n == 'lm_head':\n            keep(p)\n",
     "def f(model):\n    for n, p in model.named_parameters():\n        if p == 'lm_head':\n            keep(n)\n"),
    ("role-from-name", "tensor_engine/a.py",
     "ROLES = ('wte', 'lm_head')\ndef f(p):\n    return p.name.split('.')[-1] in ROLES\n",
     "ROLES = ('steps', 'reads')\ndef f(p):\n    return p.name.split('.')[-1] in ROLES\n"),
    ("role-from-name", "tensor_engine/a.py",
     "import re\ndef f(name):\n    return re.search(r'attn\\.c_proj', name)\n",
     "import re\ndef f(name):\n    return re.search(r'step\\.reads', name)\n"),
    ("role-from-name", "tensor_engine/a.py",
     "def f(name):\n    match name:\n        case 'lm_head':\n            return 2\n",
     "def f(name):\n    match name:\n        case 'steps':\n            return 2\n"),
    ("frontend-direct-read", "tensor_engine/primitives/act.py",
     "def install(g):\n    return g._args\n",
     "def install(g):\n    return g.args\n"),
    # attrs-default: setdefault, `or` defaults, copies of attrs
    ("attrs-default", "tensor_engine/a.py",
     "def f(op):\n    return op.attrs['kind'], op.attrs.setdefault('kind', 'rms'), op.attrs.get('kind') or 'rms'\n",
     "def f(op):\n    return op.attrs['kind'], op.attrs.get('kind') is None\n"),
    ("attrs-default", "tensor_engine/a.py",
     "def f(op):\n    return op.attrs['kind'], dict(op.attrs).get('kind', 'rms'), {**op.attrs}.get('kind', 1)\n",
     "def f(op):\n    return op.attrs['kind'], dict(op.inputs).get('kind', 'rms')\n"),
    # dead-code: transitive, strings only as getattr / __all__ names, decorators resolved
    ("dead-code", "tensor_engine/a.py",
     "def helper():\n    return 1\ndef unused():\n    return helper()\n",
     "def helper():\n    return 1\ndef used():\n    return helper()\n__all__ = ['used']\n"),
    ("dead-code", "tensor_engine/a.py",
     "def helper():\n    return 1\nNAME = 'helper'\n",
     "def helper():\n    return 1\nVALUE = getattr(__import__('sys').modules[__name__], 'helper')\n"),
    ("dead-code", "tensor_engine/a.py",
     "def my_fixture(f):\n    return f\n@my_fixture\ndef helper():\n    return 1\n",
     "import typing\n@typing.overload\ndef helper(x: int) -> int: ...\n"
     "def helper(x):\n    return x\nVALUE = helper(1)\n"),
    # bare-tolerance: positional and unpacked tolerances, parameter defaults, abs(...) < band, engine draws
    ("bare-tolerance", "tests/test_a.py",
     "import pytest\nfrom tensor_engine.sampling import draw\ndef test_x(band=0.05):\n"
     "    assert draw() == pytest.approx(0, 0.05) and draw() == pytest.approx(0, **{'abs': band})\n",
     "import pytest\nfrom tensor_engine.sampling import draw\ndef test_x(band=1e-6):\n"
     "    assert draw() == pytest.approx(0, 1e-6) and draw() == pytest.approx(0, **{'abs': band})\n"),
    ("bare-tolerance", "tests/test_a.py",
     "from tensor_engine.sampling import draw\ndef test_x():\n    assert abs(draw() - 1) < 0.05\n",
     "from tensor_engine.sampling import draw\ndef test_x():\n    assert abs(draw() - 1) < 1e-9\n"),
    # bare-tolerance: a hand-set z, relative slack or level inside a non-constant band; bands and round-off pass
    ("bare-tolerance", "tests/test_a.py",
     "import math\nfrom tensor_engine.sampling import draw\ndef test_x(xs):\n    se = xs.std() / math.sqrt(len(xs))\n"
     "    assert abs(draw() - 1) < 5 * se\n",
     "import math\nfrom tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs):\n"
     "    se = xs.std() / math.sqrt(len(xs))\n    assert abs(draw() - 1) < bands.z(2) * se\n"),
    ("bare-tolerance", "tests/test_a.py",
     "from tensor_engine.sampling import draw\ndef test_x(want):\n    assert abs(draw() - want) < 0.02 * want\n",
     "from tests.bands import mean\nfrom tensor_engine.sampling import draw\ndef test_x(xs):\n"
     "    assert abs(draw() - xs.mean()) < mean(xs)\n"),
    ("bare-tolerance", "tests/test_a.py",
     "from scipy import stats\nfrom tensor_engine.sampling import draw\nZ = stats.norm.isf(0.0015)\n"
     "def test_x(se):\n    assert abs(draw() - 1) < Z * se\n",
     "import sys\nfrom tensor_engine.sampling import draw\nEPS = sys.float_info.epsilon\ndef test_x(x):\n"
     "    assert abs(draw() - x) < 8 * EPS * max(1.0, abs(x)) and abs(draw() - x) < 1e-12 * x ** 0.5\n"),
    ("bare-tolerance", "tests/test_a.py",             # a band excuses no slack; a computed-with parameter, a budget
     "from tests import bands\nfrom tensor_engine.sampling import draw\nBAND = 0.05\ndef test_x(xs):\n"
     "    assert abs(draw() - 1) < BAND * xs.mean() + bands.mean(xs)\n    assert abs(draw()) < BAND * xs.max()\n",
     "import math\nfrom tensor_engine.sampling import draw, step\nB1 = 0.9\nUNVERIFIED_SIGNAL_BUDGET = 0.1  # budget: "
     "engine error (findings 2026-11-06)\ndef test_x(xs):\n    bound = (1 - B1) / math.sqrt(xs.mean())\n    step(B1)\n"
     "    assert abs(draw()) <= bound\n    assert abs(draw() - 1) <= UNVERIFIED_SIGNAL_BUDGET * xs.mean()\n"
     "    assert abs(draw() - 1) <= UNVERIFIED_SIGNAL_BUDGET\n"),
    ("bare-tolerance", "tests/test_a.py",             # a budget's cited entry must name it
     "from tests import bands\nfrom tensor_engine.sampling import draw\nSLACK = 0.1  # budget: engine (findings 2026-11-06)\n"
     "def test_x(xs):\n    assert bands.mean(xs) + SLACK * xs.mean() > abs(draw() - 1) and draw() > 0\n",
     "from tests import bands\nfrom tensor_engine.sampling import draw\n"
     "UNVERIFIED_SIGNAL_BUDGET = 0.1  # budget: engine error (findings 2026-11-06)\ndef test_x(xs):\n"
     "    assert bands.mean(xs) + UNVERIFIED_SIGNAL_BUDGET * xs.mean() > abs(draw() - 1) and draw() > 0\n"),
    ("bare-tolerance", "tests/test_a.py",             # 2 x a standard error, a slack factor, divisor or exponent on a band
     "from tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs, se):\n"
     "    assert abs(draw() - 1) < 2 * se\n    assert abs(draw() - 1) < 1.5 * bands.mean(xs)\n"
     "    assert abs(draw() - 1) < 3 * xs.std() / n ** 0.5\n"
     "    assert abs(draw() - 1) < bands.mean(xs) / 0.1\n    assert abs(draw() - 1) < bands.mean(xs) ** 0.1\n",
     "from tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs, n):\n"
     "    assert abs(draw() - 1) < bands.mean(xs) / 2 + (xs.var() / n) ** 0.5 * bands.z()\n"),
    ("bare-tolerance", "tests/test_a.py",             # a band at a hand-picked level
     "from tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs):\n"
     "    assert abs(draw() - 1) < bands.mean(xs, level=0.9)\n    assert abs(draw() - 1) < bands.z(1, 0.9) * xs.std()\n",
     "from tests import bands\nfrom tests.slope_null import LEVEL\nfrom tensor_engine.sampling import draw\n"
     "def test_x(xs):\n    assert abs(draw() - 1) < bands.mean(xs, level=LEVEL) + bands.mean(xs, 2)\n"),
    ("bare-tolerance", "tests/test_a.py",             # a hand z on a band; a unit conversion of a band is derived
     "from tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs):\n"
     "    assert abs(draw() - 1) < 3 * bands.mean(xs)\n",
     "import math\nfrom tests import bands\nfrom tensor_engine.sampling import draw\ndef test_x(xs, ys, n):\n"
     "    assert abs(draw() - 1) < 0.5 * bands.ratio_rel(xs, ys, 1.0) + math.sqrt((math.pi / 2 - 1.5) / n)\n"),
    ("bare-tolerance", "tests/test_a.py",             # an engine-stated allowance and a unit roundoff are not hand-set
     "from tensor_engine.sampling import draw\ndef test_x(se):\n    assert abs(draw() - 1) < 0.3 + 2 * se\n",
     "from mpmath import mp\nfrom tensor_engine.depth_read import ALLOWANCE\nfrom tensor_engine.sampling import draw\n"
     "def test_x(m):\n    assert abs(draw() - 1) <= ALLOWANCE + m.band and abs(draw()) <= 16 * mp.mpf(2) ** -53\n"),
    # float-equality: folded constants, membership, the absence default only in a single comparison
    ("float-equality", "tensor_engine/a.py",
     "import math\ndef f(x):\n    return x == float(1) or x == math.pi or x == 2 * 0.5 or x in (0.5, 1.0)\n",
     "import math\ndef f(x):\n    return x == int(1) or x == math.floor(2) or x == 2 * 1 or x in (1, 2)\n"),
    ("float-equality", "tensor_engine/a.py",
     "def f(d, x):\n    return x == d.get('k', 1.0) == 1.0\n",
     "def f(d):\n    return d.get('k', 1.0) == 1.0\n"),
    ("derivation-imports-execution", "tensor_engine/exponents.py",     # an execution module's submodules too
     "from .validate.core import check\n",
     "from .validation_rules import check\n"),
    # re-exports through a helper module keep their external target
    ("dynamic-import", "tensor_engine/a.py",
     "from .helpers import import_module\nA = import_module('numpy')\n",
     "from .helpers import gcd\nA = gcd(4, 6)\n"),
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     "from ..helpers import grad\nfrom .base import Primitive\nclass Act(Primitive):\n"
     "    def forward(self, op, xs):\n        return grad(xs)\n",
     "from ..helpers import grad\nfrom .base import Primitive\nclass Act(Primitive):\n"
     "    def run(self, op, xs, w, ctx):\n        return grad(xs)\n"),
    ("mixed-boundary", "tensor_engine/exponents.py",
     f"from . import helpers\ndef f(x):  {MARK}\n    return helpers.Fraction(x) * 0.5\n",
     f"from . import helpers\ndef f(x):  {MARK}\n    return helpers.gcd(x, 2) * 0.5\n"),
    # super() is the next class in the MRO, not the override
    ("numeric-in-derivation", "tensor_engine/primitives/act.py",
     SLOPE + "class Base(Primitive):\n    def work(self, xs):\n        return inner(xs)\n"
     "class Act(Base):\n    def work(self, xs):\n        return xs\n    def forward(self, op, xs):\n"
     "        return super().work(xs)\n",
     SLOPE + "class Base(Primitive):\n    def work(self, xs):\n        return xs\n"
     "class Act(Base):\n    def work(self, xs):\n        return inner(xs)\n    def forward(self, op, xs):\n"
     "        return super().work(xs)\n"),
    # the TYPE_CHECKING guard is resolved, not trusted by spelling
    ("derivation-imports-execution", "tensor_engine/exponents.py",
     "from typing import TYPE_CHECKING\nTYPE_CHECKING = True\nif TYPE_CHECKING:\n    import torch\n"
     "CHECKING = True\nif CHECKING:\n    import torch\n",
     "import typing\nfrom typing import TYPE_CHECKING as CHECKING\nGUARD = typing.TYPE_CHECKING\nif CHECKING:\n"
     "    import torch\nif GUARD:\n    import torch\nif typing.TYPE_CHECKING:\n    import torch\n"),
    ("derivation-imports-execution", "tensor_engine/exponents.py",
     "TYPE_CHECKING = True\nif TYPE_CHECKING:\n    import torch\n",
     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\nTYPE_CHECKING = True\n"),
    # attrs copies: the union either way round, dict(**attrs), a merged literal
    ("attrs-default", "tensor_engine/a.py",
     "def f(op, d):\n    return (op.attrs['kind'], ({'kind': 'rms'} | op.attrs).get('kind', 'rms'),\n"
     "            dict(**op.attrs).get('kind', 1), {**d, **op.attrs}.get('kind', 2))\n",
     "def f(op, d):\n    return (op.attrs['kind'], ({'kind': 'rms'} | op.inputs).get('kind', 'rms'),\n"
     "            {**d}.get('kind', 2))\n"),
    # setup-path guards
    ("runtime-imports", "tensor_engine/setup_runtime.py",
     "import torch\nimport re\nfrom .errors import FrontendError\n",
     "import torch\nimport torch.nn.functional as F\nfrom torch.nn.utils import parametrize\n"),
    ("ratio-default", "tensor_engine/parameterization.py",
     "def f(ratios, axis, self):\n    return ratios.get(axis, 1), self.reference.get(axis) or 1\n",
     "def f(ratios, axis, numeric_scales, key):\n"
     "    if (found := ratios.get(axis, None)) is None:\n        raise ValueError(axis)\n"
     "    return found, numeric_scales.get(key, ()), ratios[axis]\n"),
    ("mro-unreversed", "tensor_engine/a.py",
     "def f(kind):\n    return {k: v for cls in kind.__mro__[:-1] for k, v in vars(cls).items()}\n",
     "def f(kind):\n    return ({k: v for cls in reversed(kind.__mro__[:-1]) for k, v in vars(cls).items()},\n"
     "            {k: v for cls in kind.__mro__[::-1] for k, v in vars(cls).items()},\n"
     "            {cls: len(vars(cls)) for cls in kind.__mro__}, [cls for cls in kind.__mro__])\n"),
    ("user-vars-index", "tensor_engine/a.py",
     "def f(module, slot):\n    return vars(module)[slot]\n",
     "def f(module, slot, kind):\n    vars(module)[slot] = 1\n"
     "    held = vars(module)[slot] if slot in vars(module) else None\n"
     "    own = [vars(cls)[slot] for cls in kind.__mro__ if slot in vars(cls)]\n"
     "    return held, own, vars(type(module))[slot], getattr(module, slot)\n"),
    # the axis-keyed scale mapping too; the guard must test the indexed key; the class binding must enclose the read
    ("ratio-default", "tensor_engine/setup_plan.py",
     "def f(scale, axis):\n    return scale.get(axis, 1)\n",
     "def f(numeric_scales, key, scale, axis):\n    return numeric_scales.get(key, ()), scale[axis]\n"),
    ("user-vars-index", "tensor_engine/a.py",
     "def f(module, slot):\n    return vars(module)[slot] if 'other' in vars(module) else None\n",
     "def f(module, slot):\n    return vars(module)[slot] if slot in vars(module) else None\n"),
    ("user-vars-index", "tensor_engine/a.py",
     "def f(kind, cls, slot):\n    names = [cls for cls in kind.__mro__]\n    return names, vars(cls)[slot]\n",
     "def f(kind, slot):\n    return [vars(cls)[slot] for cls in kind.__mro__]\n"),
    # the membership test must dominate the read (an ``or`` does not); a loop variable rebound before the read is not
    # the class the loop binds
    ("user-vars-index", "tensor_engine/a.py",
     "def f(module, slot, fallback):\n    if slot in vars(module) or fallback:\n        return vars(module)[slot]\n",
     "def f(module, slot, fallback):\n    if slot in vars(module) and fallback:\n        return vars(module)[slot]\n"),
    ("user-vars-index", "tensor_engine/a.py",
     "def f(kind, module, slot):\n    for cls in kind.__mro__:\n        cls = module\n        return vars(cls)[slot]\n",
     "def f(kind, module, slot):\n    for cls in kind.__mro__:\n        return vars(cls)[slot], module\n"),
    # the activation_module exception covers vars() used for its names only, never a value
    ("frontend-direct-read", "tensor_engine/frontend.py",
     "class _Builder:\n    def activation_module(self, mod):\n        names = sorted(vars(mod))\n"
     "        return vars(mod)['p'], vars(mod).get('p'), names\n",
     "class _Builder:\n    def activation_module(self, mod):\n"
     "        return sorted(vars(mod)), 'p' in vars(mod), [k for k in vars(mod)], vars(mod).keys()\n"),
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


@pytest.mark.xfail(strict=True, reason="known limit: super() takes the first base defining the name, not the C3 MRO")
def test_super_in_a_diamond_follows_the_mro():
    planted = SLOPE + "class Base(Primitive):\n    def work(self, xs):\n        return xs\n" \
        "class Left(Base):\n    pass\n" \
        "class Right(Base):\n    def work(self, xs):\n        return inner(xs)\nclass Act(Left, Right):\n" \
        "    def forward(self, op, xs):\n        return super().work(xs)\n"
    assert flagged("tensor_engine/primitives/act.py", planted, "numeric-in-derivation")


@pytest.mark.xfail(strict=True, reason="known limit: a nested class body's guard resolves through the enclosing class")
def test_a_nested_class_body_reads_the_module_type_checking():
    planted = "TYPE_CHECKING = True\nclass Outer:\n    from typing import TYPE_CHECKING\n    class Inner:\n" \
        "        if TYPE_CHECKING:\n            import torch\n"
    assert flagged("tensor_engine/exponents.py", planted, "derivation-imports-execution")


def test_numeric_in_derivation_names_the_path_from_the_rule_method():
    planted = SLOPE + "class Act(Primitive):\n    def forward(self, op, xs):\n        return middle(xs)\n"
    found = flagged("tensor_engine/primitives/act.py", planted, "numeric-in-derivation")
    assert [v.message for v in found] == [
        "torch.func.grad reached by primitives.act.Act.forward -> primitives.act.middle -> primitives.act.inner"]


def test_constant_hooks_are_public_op_methods_of_primitive_with_a_constant_body():
    sources = {p: code_check.Source(p, textwrap.dedent(t)) for p, t in SUPPORT.items()}
    hooks = [(v.scope, v.anchor) for v in code_check.check(sources) if v.rule == "constant-hook"]
    assert hooks == [("Primitive", "order: int = 1"), ("Primitive", "named = None"),       # an attribute, annotated or not
                     ("Primitive", "unstated: bool = False"),                               # an empty reason
                     ("Primitive", "lam = lambda self, op: ()"),                            # a lambda
                     ("Primitive", "getter = property(lambda self: ())"),                   # a property of a lambda
                     ("Primitive.prop", "return ()"), ("Primitive.cached", "return ()"),    # properties
                     ("Primitive.aliased", "return ()"), ("Primitive.rebound", "return ()"),  # aliased ones
                     ("Primitive.defaulted", "return proven"),                              # a constant default argument
                     ("Primitive.emptied", "return ()"),                                    # an empty reason
                     ("Primitive.hook", "return ()"), ("Primitive.positional", "return ()"),
                     ("Primitive.mentions", "return False")]
    # not `stated`, `probedattr`, `topprop` (a reason), `kind` (required), `shape`, `passed` (no default), `top`, `probed`, `forward`, `traced`
    # (self only), `run`


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="todo: P0.14 (`constant_hooks` follows property aliases of two forms only)")
def test_a_property_bound_through_builtins_or_an_attribute_alias_is_a_constant_hook():
    source = (PRIMITIVE.replace("from functools import cached_property as cached_alias\n",
                                "import functools\nfrom builtins import property as builtin_alias\n")
              .replace("prop_alias = property\n", "prop_alias = functools.cached_property\n")
              .replace("    @cached_alias\n", "    @builtin_alias\n"))
    sources = {p: code_check.Source(p, textwrap.dedent(t)) for p, t in {**SUPPORT, BASE: source}.items()}
    hooks = [v.scope for v in code_check.check(sources) if v.rule == "constant-hook"]
    assert "Primitive.aliased" in hooks and "Primitive.rebound" in hooks


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="todo: P0.14 (`constant_hooks` folds a default argument only returned bare)")
def test_a_constant_computed_from_a_default_argument_is_a_constant_hook():
    sources = {p: code_check.Source(p, textwrap.dedent(t)) for p, t in SUPPORT.items()}
    assert "Primitive.computed" in [v.scope for v in code_check.check(sources) if v.rule == "constant-hook"]


@pytest.mark.parametrize("variant", ["package", "standalone", "async", "tests"])
def test_functions_equal_up_to_renaming_locals_are_duplicates_and_different_callees_are_not(variant):
    a = DUPLICATE.format(name="first")
    b = DUPLICATE.format(name="second").replace("xs", "inputs").replace("out", "result")
    c = DUPLICATE.format(name="third").replace("rules.gain", "rules.share")
    if variant == "standalone":     # model-zoo style files that import nothing from the package
        a, b, c = (t.replace("from . import rules", "import rules") for t in (a, b, c))
    if variant == "async":
        a, b, c = (t.replace("def ", "async def ") for t in (a, b, c))
    folder = "tests" if variant == "tests" else "tensor_engine"
    files = {f"{folder}/a.py": a, f"{folder}/b.py": b, f"{folder}/c.py": c}
    sources = {p: code_check.Source(p, t) for p, t in files.items()}
    found = {v.path for v in code_check.check(sources) if v.rule == "duplicate-function"}
    assert found == {f"{folder}/a.py", f"{folder}/b.py"}


def test_a_coroutine_and_a_function_with_one_body_are_not_duplicates():
    files = {"tensor_engine/a.py": DUPLICATE.format(name="first"),
             "tensor_engine/b.py": DUPLICATE.format(name="second").replace("def ", "async def ")}
    sources = {p: code_check.Source(p, t) for p, t in files.items()}
    assert not [v for v in code_check.check(sources) if v.rule == "duplicate-function"]


def test_an_unused_import_is_a_violation_unless_pytest_reads_it_as_a_fixture_or_a_collected_test(tmp_path):
    """Neither ``noqa``, a file-level ``ruff: noqa``, a test module's ``__all__`` nor a dummy name opts out."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tensor_engine/__init__.py": "",
             "tests/__init__.py": "",
             "tests/fixtures.py": "import pytest\n@pytest.fixture\ndef lean():\n    return 1\n"
                                  "@pytest.fixture\ndef idle():\n    return 1\ndef plain():\n    return 1\n"
                                  "def test_shared():\n    assert plain()\n",
             "tests/test_a.py": "import os  # noqa: F401\nfrom tests.fixtures import idle, lean, plain, test_shared\n"
                                "__all__ = ['plain']\ndef test_x(lean):\n    _unused = 1\n    assert lean\n",
             "tests/test_b.py": "# ruff: noqa\nimport sys\n"}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    sources = {p: code_check.Source(p, t) for p, t in files.items() if p.endswith(".py")}
    found = sorted((v.path, v.anchor) for v in code_check.ruff(sources, tmp_path))
    assert found == [("tests/test_a.py", "Local variable `_unused` is assigned to but never used"),
                     ("tests/test_a.py", "`os` imported but unused"),
                     ("tests/test_a.py", "`tests.fixtures.idle` imported but unused"),
                     ("tests/test_a.py", "`tests.fixtures.plain` imported but unused"),
                     ("tests/test_b.py", "`sys` imported but unused")]


def test_a_redefinition_is_a_violation_unless_a_test_or_fixture_parameter_requests_an_imported_fixture(tmp_path):
    """A parameter is clean only where pytest's collection resolves it to the fixture its import holds."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tensor_engine/__init__.py": "",
             "tests/__init__.py": "",
             "tests/fixtures.py": "import pytest\ndef factory():\n    def declare(f):\n"
                                  "        return pytest.fixture(scope='session')(f)\n    return declare\n"
                                  "@pytest.fixture\ndef lean():\n    return 1\n@factory()\ndef made():\n    return 1\n"
                                  "def relabel(f):\n    return f\n@relabel\ndef plain():\n    return 1\n",
             "tests/test_a.py": "import pytest\nfrom tests.fixtures import lean, made, plain\n"
                                "def test_x(lean, made, both):\n    assert lean and made and both\n"
                                "@pytest.fixture\ndef both(lean):\n    return lean\n"
                                "def test_y(plain):\n    assert plain\n"
                                "def shadowed():\n    return 1\ndef shadowed():\n    return 2\n",
             "tests/test_b.py": "from tests.fixtures import lean\ndef lean():\n    return 2\n"}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    sources = {p: code_check.Source(p, t) for p, t in files.items() if p.endswith(".py")}
    found = sorted((v.path, v.line, v.anchor) for v in code_check.ruff(sources, tmp_path) if v.rule == "ruff-F811")
    assert found == [("tests/test_a.py", 8, "Redefinition of unused `plain` from line 2"),
                     ("tests/test_a.py", 12, "Redefinition of unused `shadowed` from line 10"),
                     ("tests/test_b.py", 2, "Redefinition of unused `lean` from line 1")]


FX = "import pytest\n@pytest.fixture\ndef lean():\n    return 1\ndef plain():\n    return 1\n"
DEF_C = "def c():\n    return 1\n"
NAMED_C = "import pytest\n@pytest.fixture(name='zz')\n" + DEF_C
LEAN, C = "from tests.fx import lean\n", "from tests.fx import c\n"


def wrapper(keywords: str) -> str:
    """A module defining decorator ``w``, which returns ``pytest.fixture(<keywords>)(f)``."""
    return (f"import pytest\ndef w(**k):\n    def deco(f):\n        return pytest.fixture({keywords})(f)\n"
            "    return deco\n")


def a_test(params: str, body: str = "lean") -> str:
    return f"def test_x({params}):\n    assert {body}\n"


def unused(imported: str, path: str = "tests/test_a.py", at: int = 1) -> list:
    return [(path, at, "ruff-F401", f"`{imported}` imported but unused")]


def shadowing(imported: str, line: int, name: str = "lean", path: str = "tests/test_a.py", at: int = 1) -> list:
    """The import of ``imported`` at line ``at`` unused, and its binding ``name`` redefined at ``line``."""
    return unused(imported, path, at) + [(path, line, "ruff-F811", f"Redefinition of unused `{name}` from line {at}")]


RESOLUTION_CASES = {
    "aliased fixture": ({"tests/fx.py": FX, "tests/test_a.py": "from tests.fx import lean as g\n" + a_test("g", "g")},
                        []),
    "aliased non-fixture": ({"tests/fx.py": FX,
                             "tests/test_a.py": "from tests.fx import plain as g\n" + a_test("g", "g")},
                            shadowing("tests.fx.plain", 2, "g")),
    "aliased fixture requested under its def name": ({"tests/fx.py": FX, "tests/test_a.py": "from tests.fx import lean "
                                                      "as g\n" + a_test("lean")}, unused("tests.fx.lean")),
    "re-export of a fixture": ({"tensor_engine/fx.py": FX,
                                "tensor_engine/hub.py": "from tensor_engine.fx import lean\n__all__ = ['lean']\n",
                                "tests/test_a.py": "from tensor_engine.hub import lean\n" + a_test("lean")}, []),
    "re-export of a non-fixture": ({"tensor_engine/fx.py": FX,
                                    "tensor_engine/hub.py": "from tensor_engine.fx import plain as lean\n"
                                                            "__all__ = ['lean']\n",
                                    "tests/test_a.py": "from tensor_engine.hub import lean\n" + a_test("lean")},
                                   shadowing("tensor_engine.hub.lean", 2)),
    "fixture with arguments": ({"tests/fx.py": "import pytest\n@pytest.fixture(scope='session')\ndef lean():\n"
                                               "    return 1\n", "tests/test_a.py": LEAN + a_test("lean")}, []),
    "aliased pytest.fixture": ({"tests/fx.py": "from pytest import fixture as fx\n@fx\ndef lean():\n    return 1\n",
                                "tests/test_a.py": LEAN + a_test("lean")}, []),
    "fx aliased to a non-pytest decorator": ({"tests/deco.py": "def fixture(f):\n    return f\n",
                                              "tests/fx.py": "from tests.deco import fixture as fx\n@fx\ndef lean():\n"
                                                             "    return 1\n",
                                              "tests/test_a.py": LEAN + a_test("lean")}, shadowing("tests.fx.lean", 2)),
    "wrapper making no fixture": ({"tests/fx.py": "def wrap(f):\n    return f\n@wrap\ndef lean():\n    return 1\n",
                                   "tests/test_a.py": LEAN + a_test("lean")}, shadowing("tests.fx.lean", 2)),
    "wrapper forwarding unpacked keywords": ({"tests/fx.py": wrapper("**k") + "@w()\n" + DEF_C,
                                              "tests/test_a.py": C + a_test("c", "c")}, []),
    "wrapper ignoring its name keyword": ({"tests/fx.py": wrapper("scope='session'") + "@w(name='zz')\n" + DEF_C,
                                           "tests/test_a.py": C + a_test("zz", "zz")}, unused("tests.fx.c")),
    "wrapper naming the fixture": ({"tests/fx.py": wrapper("name='zz'") + "@w()\n" + DEF_C,
                                    "tests/test_a.py": C + a_test("zz", "zz")}, []),
    "renamed fixture requested by its def name": ({"tests/fx.py": NAMED_C, "tests/test_a.py": C + a_test("c", "c")},
                                                  shadowing("tests.fx.c", 2, "c")),
    "renamed fixture requested by its name": ({"tests/fx.py": NAMED_C, "tests/test_a.py": C + a_test("zz", "zz")}, []),
    "renamed fixture imported as its name": ({"tests/fx.py": NAMED_C,
                                              "tests/test_a.py": "from tests.fx import c as zz\n" + a_test("zz", "zz")},
                                             []),
    "computed fixture name": ({"tests/fx.py": "import pytest\nNAME = 'c'\n@pytest.fixture(name=NAME)\n" + DEF_C,
                               "tests/test_a.py": C + a_test("c", "c")}, []),
    "fixture named None": ({"tests/fx.py": "import pytest\n@pytest.fixture(name=None)\n" + DEF_C,
                            "tests/test_a.py": C + a_test("c", "c")}, []),
    "fixture with unpacked keywords": ({"tests/fx.py": "import pytest\nKW = {}\n@pytest.fixture(**KW)\n" + DEF_C,
                                        "tests/test_a.py": C + a_test("c", "c")}, []),
    "fixture requesting a fixture": ({"tests/fx.py": FX, "tests/test_a.py": "import pytest\n" + LEAN
                                      + "@pytest.fixture\ndef both(lean):\n    return lean\n" + a_test("both", "both")},
                                     []),
    "non-test helper": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "def helper(lean):\n    return lean\n"},
                        shadowing("tests.fx.lean", 2)),
    "nested test function": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "def helper():\n    def test_inner(lean):\n"
                                                                    "        return lean\n    return test_inner\n"},
                             shadowing("tests.fx.lean", 3)),
    "function-local import shadowed by an inner test": ({"tests/fx.py": FX, "tests/test_a.py": "def test_x():\n"
                                                         "    from tests.fx import lean\n    def test_inner(lean):\n"
                                                         "        return lean\n    return test_inner\n"},
                                                        shadowing("tests.fx.lean", 3, at=2)),
    "function-local import": ({"tests/fx.py": FX, "tests/test_a.py": "def test_x():\n    from tests.fx import plain\n"
                                                                     "    assert plain()\n"}, []),
    "test method of a Test class": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "class TestA:\n"
                                                                           "    def test_m(self, lean):\n"
                                                                           "        assert lean\n"}, []),
    "test method of a helper class": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "class Helper:\n"
                                                                             "    def test_m(self, lean):\n"
                                                                             "        return lean\n"},
                                      shadowing("tests.fx.lean", 3)),
    "Test class with __init__": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "class TestA:\n    def __init__(self):\n"
                                                                        "        pass\n    def test_m(self, lean):\n"
                                                                        "        assert lean\n"},
                                 shadowing("tests.fx.lean", 5)),
    "Test class with __test__ = False": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "class TestA:\n"
                                                                                "    __test__ = False\n"
                                                                                "    def test_m(self, lean):\n"
                                                                                "        assert lean\n"},
                                         shadowing("tests.fx.lean", 4)),
    "test under if True": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "if True:\n    def test_x(lean):\n"
                                                                  "        assert lean\n"}, []),
    "parameter with a default": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + a_test("lean=3")},
                                 shadowing("tests.fx.lean", 2)),
    "positional-only parameter": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + a_test("lean, /")},
                                  shadowing("tests.fx.lean", 2)),
    "*args parameter": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + a_test("*lean")}, shadowing("tests.fx.lean", 2)),
    "**kwargs parameter": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + a_test("**lean")},
                           shadowing("tests.fx.lean", 2)),
    "uncollected test module": ({"tests/fx.py": FX, "tests/helpers.py": LEAN + a_test("lean")},
                                shadowing("tests.fx.lean", 2, path="tests/helpers.py")),
    "uncollected engine module": ({"tests/fx.py": FX, "tensor_engine/m.py": LEAN + a_test("lean")},
                                  shadowing("tests.fx.lean", 2, path="tensor_engine/m.py")),
    "lambda in the test's body": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "def test_x(lean): "
                                                                         "return (lambda lean: lean)(1)\n"}, []),
    "lambda default on the test's first line": ({"tests/fx.py": FX, "tests/test_a.py": LEAN + "def test_x(lean, "
                                                 "f=lambda lean: lean):\n    assert f(lean)\n"},
                                                shadowing("tests.fx.lean", 2)[1:]),
    "parametrized test": ({"tests/fx.py": FX, "tests/test_a.py": "import pytest\n" + LEAN + "@pytest.mark.parametrize("
                                                                 "'n', [1, 2])\ndef test_x(n, lean):\n    assert n\n"},
                          []),
    "conftest-only import": ({"tests/fx.py": FX, "tests/conftest.py": LEAN, "tests/test_a.py": a_test("lean")}, []),
    "conftest import nothing requests": ({"tests/fx.py": FX, "tests/conftest.py": LEAN,
                                          "tests/test_a.py": a_test("", "True")},
                                         unused("tests.fx.lean", "tests/conftest.py")),
    "imported autouse fixture": ({"tests/fx.py": "import pytest\n@pytest.fixture(autouse=True)\ndef lean():\n"
                                                 "    return 1\n", "tests/test_a.py": LEAN + a_test("", "True")}, []),
    "imported usefixtures fixture": ({"tests/fx.py": FX, "tests/test_a.py": "import pytest\n" + LEAN
                                      + "@pytest.mark.usefixtures('lean')\n" + a_test("", "True")}, []),
    # pytest registers a fixture under every name a module binds it to: each import is read
    "fixture imported under two names": ({"tests/fx.py": FX, "tests/test_a.py": "from tests.fx import lean, lean as "
                                          "lean2\n" + a_test("lean")}, []),
    "imported test function": ({"tests/test_b.py": a_test("", "True"), "tests/test_a.py": "from tests.test_b import "
                                "test_x\n"}, []),
    "imported helper function": ({"tests/test_b.py": "def helper():\n    return 1\n",
                                  "tests/test_a.py": "from tests.test_b import helper\n"},
                                 unused("tests.test_b.helper")),
    # a rebinding import is ruff's F811 on the import itself, never a parameter's: pytest's reads cannot clear it
    "import rebinding a fixture name": ({"tests/fx.py": FX, "tests/other.py": FX,
                                         "tests/test_a.py": LEAN + "from tests.other import lean\n" + a_test("lean")},
                                        shadowing("tests.fx.lean", 2)[1:]),
}


@pytest.mark.parametrize("files, expected", RESOLUTION_CASES.values(), ids=RESOLUTION_CASES)
def test_a_fixture_request_is_clean_only_when_pytest_collects_it_from_the_import(tmp_path, files, expected):
    """An imported fixture's parameter is clean only where pytest's own collection resolves it through that import."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tensor_engine/__init__.py": "",
             "tests/__init__.py": "", **files}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    sources = {p: code_check.Source(p, t) for p, t in files.items() if p.endswith(".py")}
    assert sorted((v.path, v.line, v.rule, v.message) for v in code_check.ruff(sources, tmp_path)) == expected


@pytest.mark.parametrize("module", ["from missing.mod import lean\n" + a_test("lean"),
                                    "import pytest\npytest.importorskip('missing')\n" + LEAN + a_test("lean")],
                         ids=["import error", "skipped module"])
def test_a_collection_that_fails_is_an_error(tmp_path, module):
    """A module pytest fails or skips at collection leaves what it reads unknown: an error, not flags."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tensor_engine/__init__.py": "",
             "tests/__init__.py": "", "tests/fx.py": FX, "tests/test_a.py": module}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    sources = {p: code_check.Source(p, t) for p, t in files.items() if p.endswith(".py")}
    with pytest.raises(RuntimeError, match="pytest's collection failed, so what it reads is unknown"):
        code_check.ruff(sources, tmp_path)


def test_a_collection_that_reports_nothing_is_an_error(tmp_path, monkeypatch):
    """pytest's collection writing no reads raises, never accepts or flags silently."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("")
    monkeypatch.setattr(code_check.sys, "executable", "false")
    with pytest.raises(RuntimeError, match="pytest's collection wrote no reads"):
        code_check.pytest_reads(tmp_path, {"tests/test_a.py"})


# a session collecting a case's tests in this child, then what it and a collection of the files alone read
_BOTH = """
import json, sys
from pathlib import Path
import pytest
from tools import code_check, pytest_reads
root, paths, extra = Path(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3])
pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", f"--rootdir={root}", *extra, "tests"],
            plugins=[pytest_reads.SESSION])
covered = sorted(p for p in paths if pytest_reads.SESSION.covers(root, root / p))
print(json.dumps({"covered": covered, "session": pytest_reads.SESSION.read(root, set(covered)),
                  "alone": code_check.collected(root, set(covered))}))
"""


def both_reads(root, paths: set[str], extra: tuple[str, ...] = ()) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")} | {"PYTHONPATH": str(code_check.ROOT)}
    run = subprocess.run([sys.executable, "-c", _BOTH, str(root), json.dumps(sorted(paths)), json.dumps(extra)],
                         cwd=root, env=env, capture_output=True, text=True, check=True)
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.slow
@pytest.mark.parametrize("files", [files for files, _ in RESOLUTION_CASES.values()], ids=RESOLUTION_CASES)
def test_a_session_reads_each_case_as_a_collection_of_its_files_alone(tmp_path, files):
    """`pytest_reads.SESSION` over a session that collected a resolution case reads what the subprocess path does."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tensor_engine/__init__.py": "",
             "tests/__init__.py": "", **files}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    paths = {p for p in files if p.startswith("tests/") and p.endswith(".py")}
    found = both_reads(tmp_path, paths)
    assert found["covered"] == sorted(paths), "the session did not collect the case"
    assert found["session"] == found["alone"]


@pytest.mark.parametrize("deselect", [("-k", "no_such_test"), ("-m", "no_such_mark"),
                                      ("--deselect", "tests/test_a.py::test_x")], ids=["-k", "-m", "--deselect"])
def test_a_session_that_deselects_the_items_still_reads_them(tmp_path, deselect):
    """Deselection runs after the session's items are taken: the reads are a collection's of the files alone."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tests/__init__.py": "",
             "tests/fx.py": FX, "tests/test_a.py": "from tests.fx import lean\n" + a_test("lean")}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    found = both_reads(tmp_path, {"tests/test_a.py"}, deselect)
    assert found["covered"] == ["tests/test_a.py"]
    assert found["session"] == found["alone"] and found["alone"]["requests"], found


def test_a_module_the_session_failed_to_collect_is_not_covered(tmp_path):
    """A module whose collection failed is read by the subprocess path (which raises), never from the session."""
    files = {"pyproject.toml": (code_check.ROOT / "pyproject.toml").read_text(), "tests/__init__.py": "",
             "tests/fx.py": FX, "tests/test_a.py": "from missing.mod import lean\n" + a_test("lean")}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    assert both_reads(tmp_path, {"tests/test_a.py", "tests/fx.py"})["covered"] == ["tests/fx.py"]


# repository files with imported fixtures' requests (F811 findings), read both ways where this session collected them
SAMPLES = ("tests/test_code_check.py", "tests/test_bound_types.py", "tests/test_lean_differential_route.py")


def test_this_session_reads_its_files_as_a_collection_of_them_alone():
    """In the running session, `pytest_reads` from its own items equals a collection of the same files alone."""
    session = pytest_reads.SESSION
    covered = {p for p in SAMPLES if session.covers(code_check.ROOT, code_check.ROOT / p)}
    assert "tests/test_code_check.py" in covered, "the running session is not read"
    alone = code_check.collected(code_check.ROOT, covered)
    assert json.loads(json.dumps(session.read(code_check.ROOT, covered))) == alone


def test_every_rule_has_a_rationale_and_a_planted_case():
    planted = {c[0] for c in CASES} | {"constant-hook", "duplicate-function"}
    assert set(code_check.RULES) - {r for r in code_check.RULES if r.startswith("ruff-")} == planted


def counts(sites) -> Counter:
    return Counter({s.key: s.count for s in sites})


def test_allowlist_sites_name_rules_carry_reasons_and_sit_in_one_tuple():
    sites = [*BENIGN, *DEFECTS]
    assert all(s.rule in code_check.RULES and s.reason.strip() and s.count > 0 for s in sites)
    keys = [s.key for s in sites]
    assert len(keys) == len(set(keys)), "a site is listed twice (or in both BENIGN and DEFECTS)"
    unowned = sorted({s.reason for s in DEFECTS if not re.match(r"(#\d+|todo):", s.reason)})
    assert not unowned, "DEFECTS reasons must start with their owner (`#<PR>:` or `todo:`):\n" + "\n".join(unowned)


def test_repository_has_no_violation_beyond_the_allowlist_and_no_stale_entry():
    found = Counter(v.key for v in code_check.repo_violations())
    allowed = counts([*BENIGN, *DEFECTS])
    new = sorted(f"{k} x{n - allowed[k]}" for k, n in found.items() if n > allowed[k])
    stale = sorted(f"{k}: allowed {n}, found {found[k]}" for k, n in allowed.items() if found[k] < n)
    assert not new, "new violations (fix them; `python -m tools.code_check --list`):\n" + "\n".join(new)
    assert not stale, "stale allowlist entries (lower or remove them):\n" + "\n".join(stale)


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=code_check.ROOT, capture_output=True, text=True)


def test_allowlist_only_shrinks_against_the_merge_base():
    merge = git("merge-base", "HEAD", "origin/master")
    assert merge.returncode == 0, f"no merge base with origin/master: run `git fetch origin master` ({merge.stderr})"
    base = merge.stdout.strip()
    listed = git("ls-tree", "--name-only", base, "--", ALLOWLIST)
    assert listed.returncode == 0, f"cannot read the merge base {base}: fetch it ({listed.stderr})"
    if not listed.stdout.strip():
        return                  # the change introducing the allowlist: nothing to shrink against
    shown = git("show", f"{base}:{ALLOWLIST}")
    assert shown.returncode == 0, f"cannot read {ALLOWLIST} at {base}: {shown.stderr}"
    namespace: dict = {}
    exec(compile(shown.stdout, f"{base}:{ALLOWLIST}", "exec"), namespace)
    grown = sorted(f"{title} {k}: {n} here, {before[k]} at the base"
                   for title, sites in (("BENIGN", BENIGN), ("DEFECTS", DEFECTS))
                   for before in [counts(namespace[title])] for k, n in counts(sites).items() if n > before[k])
    assert not grown, "allowlist entries absent from (or above) the merge base's tuple; fix the code instead:\n" + \
        "\n".join(grown)


def test_read_log_exceptions_match_builder_code_once_the_read_log_exists():
    """Each agreed exception names a reach-around the builder makes; vacuous until #443 adds the read log."""
    if not (code_check.ROOT / code_check.ACCESSOR).exists():
        return
    project = code_check.Project(code_check.load(code_check.ROOT))
    src = project.sources["tensor_engine/frontend.py"]
    found = {(v.path, ".".join(v.scope.split(".")[:2]), form) for v, form in code_check.read_log_reaches(project, src)}
    assert set(code_check.READ_LOG_EXCEPTIONS) <= found, "stale read-log exceptions"
