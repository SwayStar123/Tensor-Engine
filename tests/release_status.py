"""The release checks' rows that do not pass (`tests/test_release_checks.py`), by model and group. Each blocks its
model's export (`tools/release_tree.py`) and fails its coefficients (`verification.failed`). They are not known misses
(`tests/known_misses.py` only shrinks): a "miss" is a strict xfail naming its owner (`OWNERS`,
`test_release_row_passes`); every other status (underpowered, unresolved, undetermined, invalid) is a reading the
checks cannot settle at their seeds or premises. A passing LAW row rests on its premise being unrefuted, not
verified (`sign_law.LawCheck`). The status (generated: ``python -m tests.release_status MODEL``, which
runs that model's checks, minutes to hours, or part by part, `run`) must equal the checks' readings (the ratchets)."""
import json
import sys
from pathlib import Path

PATH = Path(__file__).with_name("release_status.json")
GROUPS = ("release conformance", "release first step")

_JOINT = ("results/pro_answers/verify/release_misses_diagnosis.md (branch cl-diagnose-misses) sections 3 and 6.4: the "
          "logits' joint first-step change under every group's step, a theorem to ask for")
_KDA_GATE = "the release misses diagnosis section 4: the decay gate's joint change falls like n^-1/2 at step 1"
_V41_CHANGES = ("the release misses diagnosis section 7: V4.1's joint change rows offset about -1/2 (mHC and "
                "compressed-attention projections), not measured")
_SINKHORN = ("PR #473 (copy-descended mixing gradients read one-sided): an engine misreading, fixed there; the row "
             "passes once #473 lands")
_ALPHA_PRE = ("PR #473's comment on #384: subleading at STACK_RATIOS' depths (block 0 reads exact copies; the slope "
              "reaches -2.09 between depths 16 and 32)")
_LAW = ("todo R6 (finite width past a token-mixing op): the matrix reads its delta-rule mixer's output, its first step "
        "below the finite law with the law's premise not refuted on its cells")
_OWN = ("todo R6 (validate and release checks compare change rows with the finite law): conformance's `own` row reads "
        "a matrix's own change against its limit exponent, where the sign step's finite-width law (the first steps' "
        "LAW rows) sits about 0.26-0.27 below it at these widths")


_EDGE = ("todo R4 (diagnose the release models' misses): at the gate's edge (error / se +2.90 against its null's "
         "+2.89), its own step's conformance `own` row missing too; undiagnosed")


def _owned(owner: str, model: str, group: str, kind: str, names: tuple) -> dict:
    return {(model, group, ("width", kind, name)): owner for name in names}


# "miss" rows' owners, by (model, group, check key): a miss with none fails
# `test_every_release_status_row_is_a_release_models_and_every_miss_has_an_owner`
OWNERS = {
    **_owned(_EDGE, 'llama dense', 'release first step', 'finite law', (
        'blocks.3.mixer.wk.weight -> blocks.3.mixer.wk.weight',
    )),
    **_owned(_JOINT, 'llama dense', 'release conformance', 'delta', (
        'out.weight',
    )),
    **_owned(_JOINT, 'llama gdn', 'release conformance', 'delta', (
        'out.weight',
    )),
    **_owned(_JOINT, 'llama kda', 'release conformance', 'delta', (
        'out.weight',
    )),
    **_owned(_KDA_GATE, 'llama kda', 'release conformance', 'delta', (
        'blocks.0.mixer.decay_bias',
        'blocks.0.mixer.f_up.weight',
        'blocks.1.mixer.decay_bias',
        'blocks.1.mixer.f_down.weight',
        'blocks.1.mixer.f_up.weight',
        'blocks.2.mixer.decay_bias',
        'blocks.2.mixer.f_down.weight',
        'blocks.2.mixer.f_up.weight',
        'bounded_decay',
        'bounded_decay_1',
        'bounded_decay_2',
        'view_13',
        'view_3',
        'view_8',
    )),
    **_owned(_LAW, 'llama gdn', 'release first step', 'finite law', (
        'blocks.0.mixer.wo.weight -> blocks.0.mixer.wo.weight',
        'blocks.1.mixer.wo.weight -> blocks.1.mixer.wo.weight',
        'blocks.3.mixer.wo.weight -> blocks.3.mixer.wo.weight',
    )),
    **_owned(_LAW, 'llama kda', 'release first step', 'finite law', (
        'blocks.0.mixer.wo.weight -> blocks.0.mixer.wo.weight',
        'blocks.2.mixer.wo.weight -> blocks.2.mixer.wo.weight',
    )),
    **_owned(_OWN, 'llama dense', 'release conformance', 'own', (
        'blocks.1.mlp.w1.weight',
        'blocks.2.mixer.wk.weight',
        'blocks.2.mlp.w1.weight',
        'blocks.2.mlp.w3.weight',
        'blocks.3.mixer.wk.weight',
        'blocks.3.mixer.wq.weight',
        'blocks.3.mlp.w1.weight',
        'blocks.3.mlp.w3.weight',
    )),
    **_owned(_OWN, 'llama gdn', 'release conformance', 'own', (
        'blocks.0.mlp.w1.weight',
        'blocks.0.mlp.w3.weight',
        'blocks.1.mixer.b_proj.weight',
        'blocks.1.mixer.g_proj.weight',
        'blocks.1.mixer.wk.weight',
        'blocks.1.mixer.wq.weight',
        'blocks.1.mixer.wv.weight',
        'blocks.1.mlp.w1.weight',
        'blocks.1.mlp.w3.weight',
        'blocks.2.mixer.a_proj.weight',
        'blocks.2.mixer.b_proj.weight',
        'blocks.2.mixer.g_proj.weight',
        'blocks.2.mixer.wk.weight',
        'blocks.2.mixer.wq.weight',
        'blocks.2.mixer.wv.weight',
        'blocks.2.mlp.w1.weight',
        'blocks.2.mlp.w3.weight',
        'blocks.3.mixer.wk.weight',
        'blocks.3.mixer.wq.weight',
        'blocks.3.mixer.wv.weight',
        'blocks.3.mlp.w1.weight',
        'blocks.3.mlp.w3.weight',
    )),
    **_owned(_OWN, 'llama kda', 'release conformance', 'own', (
        'blocks.0.mlp.w1.weight',
        'blocks.1.mixer.wk.weight',
        'blocks.1.mixer.wq.weight',
        'blocks.1.mlp.w1.weight',
        'blocks.1.mlp.w3.weight',
        'blocks.2.mixer.b_proj.weight',
        'blocks.2.mixer.f_down.weight',
        'blocks.2.mixer.g_proj.weight',
        'blocks.2.mixer.wk.weight',
        'blocks.2.mixer.wq.weight',
        'blocks.2.mixer.wv.weight',
        'blocks.2.mlp.w1.weight',
        'blocks.2.mlp.w3.weight',
        'blocks.3.mixer.wk.weight',
        'blocks.3.mixer.wq.weight',
        'blocks.3.mixer.wv.weight',
        'blocks.3.mlp.w1.weight',
        'blocks.3.mlp.w3.weight',
    )),
}


def status(complete: bool = True) -> dict:
    """{(model, group): {check key: (status, measured)}} as generated; ``complete``: every release model's every group,
    else it raises (an absent entry is not a pass)."""
    from tests.known_misses import RELEASE_MODELS
    data = json.loads(PATH.read_text(encoding="utf-8"))
    found = {(model, group): {tuple(json.loads(key)): tuple(value) for key, value in rows.items()}
             for model, groups in data.items() for group, rows in groups.items()}
    if complete and (missing := sorted({(m, g) for m in RELEASE_MODELS for g in GROUPS} - set(found))):
        raise ValueError(f"{PATH.name} has no status for {missing}: generate it (`python -m tests.release_status`)")
    return found


def rows(model: str, group: str) -> dict:
    """{check key: status} of ``model``'s ``group``: what its ratchet requires."""
    return {key: value[0] for key, value in status(complete=False).get((model, group), {}).items()}


def blockers(model: str | None = None) -> list[str]:
    """The rows that do not pass (``model``'s, default every model's), each blocking its export and failing its
    coefficients, as "model group key: release check status: measured"."""
    return [f"{m} {group} {key!r}: release check {state}: {measured}"
            for (m, group), found in sorted(status().items()) if model in (None, m)
            for key, (state, measured) in found.items()]


CACHE = Path(__file__).resolve().parents[1] / "results" / "release_status"      # gitignored: the checks as run


FIRST_STEP = "first-step"      # the part that is not a conformance axis


def parts(model: str) -> list[str]:
    """``model``'s parts: each conformance axis its trace scales, then the first steps."""
    from tests import test_release_checks as checks
    return [*checks._ratios(checks._release(model).traced), FIRST_STEP]


def _part_path(model: str, part: str) -> Path:
    return CACHE / f"{model.replace(' ', '_')}__{part}.pkl"


def run(model: str, part: str) -> None:
    """Runs one part of ``model``'s checks (`test_release_checks`: a conformance axis, or FIRST_STEP) and keeps it in
    CACHE, so parts run on separate machines and a change to how rows are read re-reads them (`write`)."""
    import pickle
    from tests import test_release_checks as checks
    built = checks._first_steps(model) if part == FIRST_STEP else checks._conformance(model, axes=(part,))
    CACHE.mkdir(parents=True, exist_ok=True)
    _part_path(model, part).write_bytes(pickle.dumps(built))


def write(model: str) -> None:
    """Records the non-passing rows of ``model``'s checks in PATH from every part in CACHE (`run`; a part missing
    raises), each LAW row's null re-drawn from its rotations at the code as it now reads them."""
    import pickle
    from dataclasses import replace
    from tests import test_release_checks as checks
    from tests.sign_law import LawCheck
    read = {part: pickle.loads(_part_path(model, part).read_bytes()) for part in parts(model)}
    conformance = {key: c for part, found in read.items() if part != FIRST_STEP for key, c in found.items()}
    first = {key: replace(c, null=None) if isinstance(c, LawCheck) else c for key, c in read[FIRST_STEP].items()}
    data = json.loads(PATH.read_text(encoding="utf-8"))
    data[model] = {group: {json.dumps(list(key)): list(found) for key, found in sorted(checks._missed(rows).items())}
                   for group, rows in (("release conformance", conformance), ("release first step", first))}
    PATH.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":      # MODEL: every part, then the status; MODEL PART: that part; MODEL --cached: the status
    model, rest = sys.argv[1], sys.argv[2:]
    if rest == ["--cached"]:
        write(model)
    elif rest:
        run(model, rest[0])
    else:
        for part in parts(model):
            run(model, part)
        write(model)
