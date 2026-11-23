"""Assemble a case's blind prompts: python make_prompt.py <case> [referee]."""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
case = here.parent / f"P420_{sys.argv[1]}"
body = (f"\n\n# The case\n\n{(case / 'case.md').read_text().strip()}\n\n# Model source (`model.py`)\n\n"
        f"```python\n{(case / 'model.py').read_text().rstrip()}\n```\n")
if len(sys.argv) > 2 and sys.argv[2] == "audit":
    preamble = (here / "AUDIT_PREAMBLE.md").read_text()
    regime = (here / "BLIND_PREAMBLE.md").read_text()
    regime = regime[regime.index("## The question"):regime.index("## Answer format")]
    cells = (case / "audit_cells.md").read_text().strip()
    (case / "audit_prompt.md").write_text(f"{preamble}\n{regime}{body}\n# Claimed exponents\n\n{cells}\n")
elif len(sys.argv) > 2:
    preamble = (here / "REFEREE_PREAMBLE.md").read_text()
    regime = (here / "BLIND_PREAMBLE.md").read_text()
    regime = regime[regime.index("## The question"):regime.index("## Answer format")]
    cells = (case / "referee_cells.md").read_text().strip()
    (case / "referee_prompt.md").write_text(f"{preamble}\n{regime}{body}\n# Disputed cells\n\n{cells}\n")
else:
    (case / "blind_prompt.md").write_text((here / "BLIND_PREAMBLE.md").read_text() + body)
