import re
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _provenance_violations(files: dict[str, str]) -> set[str]:
    violations = set()
    schedules = files["schedules"]
    generated = files["generated"]
    proof = files["proof"]
    geometry = files["geometry"]
    update_norms = files["update_norms"]
    todo = files["todo"]

    # Check every McCandlish occurrence, so a qualification elsewhere cannot mask
    # an appended or reintroduced assertion in another attribution passage.
    for key, allowed, violation in (
        ("schedules", ("Unchecked attribution (paper reference unavailable): McCandlish",
                       "continuum reading attributed to McCandlish is unchecked"), "McCandlish claim"),
        ("generated", ("Unchecked attribution (paper reference unavailable): McCandlish",
                       "continuum reading attributed to McCandlish is unchecked"), "McCandlish generated claim"),
        ("proof", ("McCandlish et al. is unchecked because the paper reference is unavailable",),
         "McCandlish formal comment"),
    ):
        remaining = files[key]
        for passage in allowed:
            remaining = remaining.replace(passage, "")
        if "McCandlish" in remaining:
            violations.add(violation)
    for passage in re.split(r"[\n.]", geometry.replace("per row (engine nGPT interpretation)", "")):
        if "nGPT" in passage and ("per row" in passage or "every matrix row" in passage):
            violations.add("nGPT engine interpretation")
    if "per row (engine nGPT interpretation)" not in geometry:
        violations.add("nGPT row docstring")

    if "Unchecked attribution (paper reference unavailable): McCandlish" not in schedules:
        violations.add("McCandlish claim")
    if "continuum reading attributed to McCandlish is unchecked" not in schedules:
        violations.add("McCandlish continuum claim")
    if "Unchecked attribution (paper reference unavailable): McCandlish" not in generated:
        violations.add("McCandlish generated claim")
    if "McCandlish et al. is unchecked because the paper reference is unavailable" not in proof:
        violations.add("McCandlish formal comment")
    if "nGPT's normalized stream and row sphere" in geometry or "(nGPT: the stream stays" in geometry:
        violations.add("nGPT engine interpretation")
    if "Unchecked DeepSeek-V4 and V4.1-Flash attributions" not in geometry:
        violations.add("DeepSeek preset")
    if "DeepSeek-V4 and V4.1-Flash attributions unchecked; paper references unavailable." not in update_norms:
        violations.add("DeepSeek transforms")
    for key in ("claim_update_norms", "torch_precond"):
        if "DeepSeek-V4 and V4.1-Flash attributions unchecked; paper references unavailable." not in files[key]:
            violations.add(key)
    for key in ("claim_update_norms", "generated_update_norms"):
        if "unchecked DeepSeek-V4 attribution (paper reference unavailable): gamma" not in files[key]:
            violations.add(key + " emitted attribution")
    for path in ("tensor_engine/claims/update_norms.py", "tensor_engine/update_norms.py",
                 "tensor_engine/torch_precond.py"):
        if path not in todo:
            violations.add("open frontier audit")
    if "Reverse audit (in progress)" not in todo or "Abbreviated names and author-only" not in todo:
        violations.add("open reverse audit")
    if "those files are excluded from this fix-up" in todo:
        violations.add("obsolete exclusion")
    return violations


def _audited_files() -> dict[str, str]:
    return {
        "schedules": _read("tensor_engine/claims/schedules.py"),
        "generated": _read("formal/TensorEngine/Generated/Schedules.lean"),
        "proof": _read("formal/TensorEngine/Proofs/SchedulesNoise.lean"),
        "geometry": _read("tensor_engine/geometry.py"),
        "update_norms": _read("tensor_engine/update_norms.py"),
        "claim_update_norms": _read("tensor_engine/claims/update_norms.py"),
        "generated_update_norms": _read("formal/TensorEngine/Generated/UpdateNorms.lean"),
        "torch_precond": _read("tensor_engine/torch_precond.py"),
        "todo": _read("docs/todo.md"),
    }


def test_reviewed_paper_attributions_stay_qualified():
    files = _audited_files()
    assert not _provenance_violations(files)

    ngpt = _read("docs/research/ngpt.md")
    findings = _read("docs/findings_log.md")
    assert "making all scales scalar costs +0.62%" in ngpt
    assert "does not establish whether this" in ngpt
    assert "normalization is applied before or after RoPE" in ngpt
    assert "does not establish its direction" in ngpt
    assert "extending them to other s is our derivation" in findings


@pytest.mark.parametrize(
    ("file", "qualified", "defect", "violation"),
    [
        ("schedules", "Unchecked attribution (paper reference unavailable): McCandlish", "McCandlish", "McCandlish claim"),
        ("schedules", "continuum reading attributed to McCandlish is unchecked", "continuum reading McCandlish uses", "McCandlish continuum claim"),
        ("generated", "Unchecked attribution (paper reference unavailable): McCandlish", "McCandlish", "McCandlish generated claim"),
        ("proof", "McCandlish et al. is unchecked because the paper reference is unavailable", "McCandlish et al.'s", "McCandlish formal comment"),
        ("geometry", "per row (engine nGPT interpretation)", "per row (nGPT)", "nGPT row docstring"),
        ("geometry", "Engine nGPT interpretation; normalized stream.", "nGPT's normalized stream and row sphere", "nGPT engine interpretation"),
        ("geometry", "Unchecked DeepSeek-V4 and V4.1-Flash attributions", "DeepSeek-V4.1-Flash", "DeepSeek preset"),
        ("update_norms", "DeepSeek-V4 and V4.1-Flash attributions unchecked; paper references unavailable.", "DeepSeek-V4.1-Flash prescriptions", "DeepSeek transforms"),
        ("todo", "including engine attributions to frontier sources that have\n       no `docs/papers/` reference", "those files are excluded from this fix-up", "obsolete exclusion"),
    ],
)
def test_reverse_audit_gate_rejects_regressions(file, qualified, defect, violation):
    """Negative controls: each formerly surviving defect must make the audit gate fail."""
    files = _audited_files()
    assert qualified in files[file]
    files[file] = files[file].replace(qualified, defect, 1)
    assert violation in _provenance_violations(files)


@pytest.mark.parametrize(
    ("file", "defect", "violation"),
    [
        ("schedules", "the continuum reading McCandlish uses", "McCandlish claim"),
        ("generated", "the continuum reading McCandlish uses", "McCandlish generated claim"),
        ("proof", "McCandlish et al.'s quadratic model", "McCandlish formal comment"),
        ("geometry", "nGPT: every matrix row on the unit sphere", "nGPT engine interpretation"),
        ("geometry", "per row (nGPT)", "nGPT engine interpretation"),
    ],
)
def test_reverse_audit_gate_rejects_appended_assertions(file, defect, violation):
    files = _audited_files()
    files[file] += "\n" + defect + "\n"
    assert violation in _provenance_violations(files)


@pytest.mark.parametrize("file", ["claim_update_norms", "torch_precond"])
def test_reverse_audit_gate_requires_frontier_module_notice(file):
    files = _audited_files()
    files[file] = files[file].replace(
        "DeepSeek-V4 and V4.1-Flash attributions unchecked; paper references unavailable.", "")
    assert file in _provenance_violations(files)


@pytest.mark.parametrize("file", ["claim_update_norms", "generated_update_norms"])
def test_reverse_audit_gate_requires_emitted_frontier_qualification(file):
    files = _audited_files()
    files[file] = files[file].replace(
        "unchecked DeepSeek-V4 attribution (paper reference unavailable): gamma", "DeepSeek-V4's gamma")
    assert file + " emitted attribution" in _provenance_violations(files)
