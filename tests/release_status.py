"""The release checks' rows that do not pass (`tests/test_release_checks.py`), by model and group. Each blocks its
model's export (`tools/release_tree.py`) and fails its coefficients (`verification.failed`). They are not known misses
(`tests/known_misses.py` only shrinks): a "miss" is a strict xfail naming its owner (`OWNERS`,
`test_release_row_passes`); every other status (underpowered, unresolved, undetermined, invalid) is a reading the
checks cannot settle at their seeds or premises. STATUS (generated: ``python -m tests.release_status MODEL``, which runs
that model's checks, minutes to hours) must equal the checks' readings (the ratchets)."""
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
# "miss" rows' owners, by (model, group, check key's name); a miss with none fails `test_every_miss_has_an_owner`
OWNERS = {
    **{(model, "release conformance", "out.weight"): _JOINT for model in ("llama dense", "llama gdn", "llama kda")},
    ("deepseek_v41", "release conformance", "sinkhorn_2"): _SINKHORN,
    ("deepseek_v41", "release conformance", "sinkhorn_3"): _SINKHORN,
    ("deepseek_v41", "release conformance", "enc.0.attn.hc.alpha_pre"): _ALPHA_PRE,
}
OWNER_PATTERNS = (     # (model, group, name prefix or suffix) -> owner, for families of rows
    (("llama kda", "release conformance", ".mixer."), _KDA_GATE),
    (("deepseek_v41", "release conformance", ""), _V41_CHANGES),
    (("llama gdn", "release first step", ".mixer.wo.weight -> "), _LAW),
    (("llama kda", "release first step", ".mixer.wo.weight -> "), _LAW),
)


def status() -> dict:
    """{(model, group): {check key: (status, measured)}} as generated."""
    data = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    return {(model, group): {tuple(json.loads(key)): tuple(value) for key, value in rows.items()}
            for model, groups in data.items() for group, rows in groups.items()}


def rows(model: str, group: str) -> dict:
    """{check key: status} of ``model``'s ``group``: what its ratchet requires."""
    return {key: value[0] for key, value in status().get((model, group), {}).items()}


def owner(model: str, group: str, key: tuple) -> str | None:
    found = OWNERS.get((model, group, key[-1]))
    if found is not None:
        return found
    return next((who for (m, g, part), who in OWNER_PATTERNS if (m, g) == (model, group) and part in key[-1]), None)


def blockers(model: str) -> list[str]:
    """``model``'s rows that do not pass, each blocking its export and failing its coefficients."""
    return [f"{group} {key}: {state}: {measured}" for (m, group), found in sorted(status().items()) if m == model
            for key, (state, measured) in found.items()]


def write(model: str) -> None:
    """Runs ``model``'s checks (`test_release_checks`) and records their non-passing rows in PATH."""
    from tests import test_release_checks as checks
    data = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    data[model] = {group: {json.dumps(list(key)): list(found)
                           for key, found in sorted(checks._missed(build(model)).items())}
                   for group, build in (("release conformance", checks._conformance),
                                        ("release first step", checks._first_steps))}
    PATH.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1])
