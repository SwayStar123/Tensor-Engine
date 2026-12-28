"""The order-one window certificate is what its generator emits: the integrand programs in Check/Integrands.lean are
the ones `tools/order_one_cert/program.py` builds, and Window/Cert/*.lean are `generate.py`'s current output."""
import re
from pathlib import Path

import pytest

from tools.order_one_cert import generate
from tools.order_one_cert.program import DEFS, lean_def

INTEGRANDS = Path(generate.CERT).parent / "Check" / "Integrands.lean"


def test_integrand_programs_match_the_generator():
    text = INTEGRANDS.read_text(encoding="utf-8")
    assert re.findall(r"^def (\S+) : List Instr", text, re.M) == list(DEFS)
    for name, (doc, prog) in DEFS.items():
        assert lean_def(name, doc, prog) + "\n" in text, name


@pytest.mark.generated("window certificate")
def test_certificate_files_are_current():
    assert generate.stale() == []


def test_certificate_lines_fit_the_width():
    long = [f"{p.name}:{k}" for p in sorted(generate.CERT.glob("*.lean"))
            for k, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if len(line) > generate.WIDTH]
    assert long == []
