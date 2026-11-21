"""Write the blind prompt for a case: results/pro_prompts/<P>_blind_<case>.md (P from $BLIND_P, default P157). The optimizer assignment of every
assigned (mixed) optimizer is read from the frozen engine answer, so the prompt names exactly the tensors each update
rule applies to.  python make_prompt.py CASE"""
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from setups import OPTIMIZERS, SETUPS

ROOT = Path(__file__).resolve().parents[3]
P = os.environ.get("BLIND_P", "P157")
EPS = """- **ε**: Adam's ε (added to √v̂) for parameters on an Adam-type update; for other updates, the ε of their
  normalisation if you think it matters, else say "irrelevant";
"""
GAUGE = """**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for every parameter unless
you decide a multiplier is necessary, and say which gauge you used.
"""
TEMPLATE = """# Derive the hyperparameter scaling rules for this {what}

You are an expert on hyperparameter transfer: μP / Tensor Programs, Depth-μP, CompleteP, u-μP and related work. You
have no tools. Reason it out and write the answer.

## Task
Below is the complete PyTorch source of {what_a}. Derive, from first principles, how every hyperparameter of every
parameter tensor must scale so that a configuration tuned on a small model transfers to large ones. "Transfers" means
stable training at init and a maximal, non-degenerate feature update in every layer as the model grows.

## The scaling setup
{setup}

## The optimizers
{optimizers}

## What to report
For **every parameter tensor**, by its PyTorch `named_parameters()` name, give the exponents of {axes} as exact
rationals in each of:
- **init std** σ (where the source's default init is not right, say what it should be);
- **forward multiplier** μ (a constant the parameter is multiplied by where it is used in the forward pass);
- **learning rate** η;
{eps}- **weight decay** λ (decoupled, as above);
- whether **β1, β2** (and any momentum coefficient) need to scale.

{gauge}{extra}
Also report:
- any residual-branch or other multiplier you introduce, and where;
- for each parameter group, one line on why;
- every assumption you rely on: what is independent of what at init, what aligns in training, and anything about the
  data or the optimizer state.

Exponents can be zero, and a quantity can be undetermined or irrelevant; say so explicitly. Where the right scaling is
not a single monomial in {axes}, say so and give it. Shared names in repeated blocks may be given once with an index
wildcard where every index has the same rule. Be precise. Wrong exponents are worse than an honest
"undetermined, because …".

## The model source (complete)

```python
{source}
```

End with the table(s), then the assumptions list.
"""


def assignment(engine_text, label):
    """{update name: [parameter names]} from the engine answer's "--- optimizer per parameter" block of ``label``."""
    block = engine_text.split(f"=== {label} ", 1)[1].split("--- optimizer per parameter\n", 1)[1]
    groups = defaultdict(list)
    for line in block.splitlines():
        found = re.match(r"  (\S+): (\S+) / ", line)
        if not found:
            break
        groups[found.group(2)].append(found.group(1))
    return groups


def wildcard(names):
    """Names with block indices collapsed to `*` where every index of the pattern is in ``names``."""
    by_pattern = defaultdict(set)
    for name in names:
        by_pattern[re.sub(r"\.\d+\.", ".*.", name, count=1)].add(name)
    return sorted(by_pattern)


def main(name):
    setup = SETUPS[name]
    sections = []
    for i, (label, _) in enumerate(setup["optimizers"]):
        text = OPTIMIZERS[label]
        if "{assigned}" in text:
            engine_text = (ROOT / "results" / "pro_answers" / f"{P}-{name}-engine.txt").read_text(encoding="utf-8")
            groups = assignment(engine_text, label)
            assigned = wildcard(groups.pop(OPTIMIZERS[label + "_name"]))
            rest = wildcard(sum(groups.values(), []))
            if set(assigned) & set(rest):
                raise SystemExit(f"a wildcard spans both updates: {set(assigned) & set(rest)}")
            text = text.format(assigned=", ".join(f"`{n}`" for n in assigned), rest=", ".join(f"`{n}`" for n in rest))
        sections.append(f"**Table {i + 1}{' (report this first)' if i == 0 else ''}.** {text}")
    source = (Path(__file__).parent / "models" / f"{setup['file']}.py").read_text(encoding="utf-8").rstrip()
    prompt = TEMPLATE.format(what=setup["what"], what_a=setup["what_a"], setup=setup["setup"],
                             optimizers="\n\n".join(sections), axes=setup["axes"], source=source,
                             eps=setup.get("eps", EPS), gauge=setup.get("gauge", GAUGE),
                             extra=setup.get("extra", ""))
    leaks = re.findall(r"engine|tensor_engine|golden|derive|primitive|Stated|todo|claims|frontend", source, re.I)
    if leaks:
        raise SystemExit(f"source leaks: {leaks}")
    folder = Path(__file__).parent / "_check" if CHECK else ROOT / "results" / "pro_prompts"
    folder.mkdir(exist_ok=True)
    out = folder / f"{P}_blind_{name}.md"
    out.write_text(prompt, encoding="utf-8")
    print(out)


CHECK = "--check" in sys.argv
if __name__ == "__main__":
    for case in [a for a in sys.argv[1:] if a != "--check"]:
        main(case)
