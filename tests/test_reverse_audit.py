import re
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
# None means the attribution is unchecked: every mention needs a file notice.
SOURCES = {
    "DeepSeek": None, "DeepSeek-V3.2": None, "DeepSeek-V4": None,
    "DeepSeek-V4.1-Flash": None, "V4.1": None, "V4.1-Flash": None,
    "Kimi": None, "Kimi K2": None, "Kimi K3": None, "AttnRes": None,
    "StreamingLLM": None, "GPT-OSS": None, "McCandlish": None,
    "nGPT": "ngpt.md", "Moonlight": "muon_scalable.md",
}
AUDITED = (
    'formal/TensorEngine/Generated/DepthMix.lean',
    'formal/TensorEngine/Generated/StreamMix.lean',
    'formal/TensorEngine/Generated/UpdateNorms.lean',
    'tensor_engine/activations.py',
    'tensor_engine/claims/compression.py',
    'tensor_engine/claims/depthmix.py',
    'tensor_engine/claims/recurrence.py',
    'tensor_engine/claims/routing.py',
    'tensor_engine/claims/streammix.py',
    'tensor_engine/claims/update_norms.py',
    'tensor_engine/geometry.py',
    'tensor_engine/primitives/delta_rule.py',
    'tensor_engine/primitives/depth_read.py',
    'tensor_engine/primitives/hyper_residual.py',
    'tensor_engine/primitives/keymask.py',
    'tensor_engine/primitives/pool.py',
    'tensor_engine/primitives/sink_softmax.py',
    'tensor_engine/primitives/sinkhorn.py',
    'tensor_engine/score_clip.py',
    'tensor_engine/torch_precond.py',
    'tensor_engine/update_norms.py',
    'tests/test_compression.py',
    'tests/test_depthmix.py',
    'tests/test_frontier_replicas.py',
    'tests/test_gradient_peak.py',
    'tests/test_recurrence.py',
    'tests/test_routing.py',
    'tests/test_streammix.py',
    'tests/test_tp_primitives.py',
    'tests/test_update_norms.py',
    'tests/tp_models.py',
    'tensor_engine/claims/schedules.py',
    'formal/TensorEngine/Generated/Schedules.lean',
    'formal/TensorEngine/Proofs/SchedulesNoise.lean',
    'formal/TensorEngine/Generated/Recurrence.lean',
    'tensor_engine/calculus.py',
    'tensor_engine/roles.py',
    'tests/test_param_groups.py',
)


def _mentions(source, text):
    return re.search(r"(?<![\w-])" + re.escape(source) + r"(?![\w-]|\.\d)", text)


def _provenance_violations(files):
    violations = set()
    for path, text in files.items():
        notices = [line for line in text.splitlines() if "unchecked" in line.lower()
                   and re.search(r"absent|unavailable", line, re.I)]
        for source, paper in SOURCES.items():
            if paper is None and _mentions(source, text):
                if not any(_mentions(source, notice) for notice in notices):
                    violations.add((path, source))
        for line in text.splitlines():
            if _mentions("nGPT", line) and re.search(r"per row|every matrix row|fan-in|fan-out", line):
                if "engine" not in line.lower():
                    violations.add((path, "nGPT orientation"))
    return violations


def _audited_files():
    return {path: (ROOT / path).read_text(encoding="utf-8") for path in AUDITED}


def test_reviewed_paper_attributions_stay_qualified():
    assert not _provenance_violations(_audited_files())
    for paper in SOURCES.values():
        if paper is not None:
            assert (ROOT / "docs/papers" / paper).is_file()
    ngpt = (ROOT / "docs/research/ngpt.md").read_text(encoding="utf-8")
    assert "making all scales scalar costs +0.62%" in ngpt
    assert "does not establish whether this" in ngpt
    assert "normalization is applied before or after RoPE" in ngpt
    assert "does not establish its direction" in ngpt
    assert "extending them to other s is our derivation" in (ROOT / "docs/findings_log.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("source", [s for s, paper in SOURCES.items() if paper is None])
def test_notice_must_name_each_unchecked_source(source):
    assertion = f"{source} requires an unreviewed rule."
    assert ("probe", source) in _provenance_violations({"probe": assertion})
    notice = f"{source}: unchecked; source absent."
    assert not _provenance_violations({"probe": notice + "\n" + assertion})


@pytest.mark.parametrize("assertion, source", [
    ("Executed exactly as DeepSeek's mHC kernel: a softmax along the columns' dim (each row) "
     "plus eps, then normalising UNREVIEWED RULE.", "DeepSeek"),
    ("StreamingLLM uses a learned sink logit per head.", "StreamingLLM"),
    ("GPT-OSS uses a learned sink logit per head.", "GPT-OSS"),
])
def test_reported_bypasses_require_matching_notice(assertion, source):
    assert ("probe", source) in _provenance_violations({"probe": "Kimi K3: unchecked; source absent.\n" + assertion})


@pytest.mark.parametrize("text", ["NotStreamingLLM", "StreamingLLM_extra", "GPT-OSS-derived", "AttnResGPT"])
def test_source_boundaries(text):
    assert not _provenance_violations({"probe": text})


@pytest.mark.parametrize("path", AUDITED)
def test_removing_notices_exposes_unchecked_mentions(path):
    text = _audited_files()[path]
    sources = [s for s, paper in SOURCES.items() if paper is None and _mentions(s, text)]
    stripped = "\n".join(line for line in text.splitlines() if "unchecked" not in line.lower())
    stripped += "\n" + " / ".join(sources)
    for source in sources:
        assert (path, source) in _provenance_violations({path: stripped})


@pytest.mark.parametrize("assertion", ["nGPT: every matrix row on the unit sphere", "per row (nGPT)"])
def test_ngpt_orientation_requires_engine_qualification(assertion):
    assert ("probe", "nGPT orientation") in _provenance_violations({"probe": assertion})
