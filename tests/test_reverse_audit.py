import re
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
# None means the attribution is unchecked: every mention needs a file notice.
SOURCES = {
    "DeepSeek": "deepseek_v4.md", "DeepSeek-V3.2": "deepseek_v32.md",
    "DeepSeek-V4": "deepseek_v4.md", "DeepSeek-V4.1-Flash": "deepseek_v41_flash.md",
    "V4.1": "deepseek_v41_flash.md", "V4.1-Flash": "deepseek_v41_flash.md",
    "Kimi": "kimi_k3.md", "Kimi K2": "kimi_k2.md", "Kimi K3": "kimi_k3.md",
    "AttnRes": "attnres.md", "StreamingLLM": "streamingllm.md", "GPT-OSS": "gpt_oss.md",
    "McCandlish": "mccandlish.md",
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
    'tensor_engine/update_norms.py',
    'tests/test_compression.py',
    'tests/test_depthmix.py',
    'tests/test_frontier_replicas.py',
    'tests/test_frontier_replicas_deepseek_v41_adam.py',
    'tests/test_frontier_replicas_deepseek_v41_dual.py',
    'tests/test_frontier_replicas_deepseek_v41_muon.py',
    'tests/test_frontier_replicas_deepseek_v41_muon_dense.py',
    'tests/test_frontier_replicas_deepseek_v4_adam.py',
    'tests/test_frontier_replicas_deepseek_v4_dual_hyperp.py',
    'tests/test_frontier_replicas_deepseek_v4_muon.py',
    'tests/test_frontier_replicas_kimi_k3.py',
    'tests/test_frontier_replicas_kimi_k3_attnres_adam.py',
    'tests/test_frontier_replicas_kimi_k3_dual.py',
    'tests/test_frontier_replicas_kimi_k3_hyperp.py',
    'tests/test_frontier_replicas_kimi_k3_muon.py',
    'tests/frontier_replicas_shared.py',
    'tests/test_gradient_peak.py',
    'tests/test_recurrence.py',
    'tests/test_routing.py',
    'tests/test_streammix.py',
    'tests/test_tp_grouped.py',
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


def _provenance_violations(files, sources=SOURCES):
    violations = set()
    for path, text in files.items():
        notices = [line for line in text.splitlines() if "unchecked" in line.lower()
                   and re.search(r"absent|unavailable", line, re.I)]
        for source, paper in sources.items():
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


@pytest.mark.parametrize("assertion, source", [
    ("Executed exactly as DeepSeek's mHC kernel: a softmax along the columns' dim (each row) "
     "plus eps, then normalising UNREVIEWED RULE.", "DeepSeek"),
    ("StreamingLLM Zero Sink uses a fixed denominator contribution.", "StreamingLLM"),
    ("GPT-OSS uses a learned sink logit per head.", "GPT-OSS"),
])
def test_checked_source_mentions_need_no_notice(assertion, source):
    assert ("probe", source) not in _provenance_violations({"probe": assertion})


def test_synthetic_unchecked_source_requires_notice():
    sources = {"UncheckedPaper": None, "OtherSource": None}
    files = {
        "first": "UncheckedPaper specifies this rule.",
        "second": "OtherSource uses this transform.",
    }
    assert _provenance_violations(files, sources) == {
        ("first", "UncheckedPaper"),
        ("second", "OtherSource"),
    }
    notices = {
        path: text + f"\n{source} source unavailable; attribution unchecked."
        for (path, text), source in zip(files.items(), sources)
    }
    assert not _provenance_violations(notices, sources)

    stripped = {path: text.splitlines()[0] for path, text in notices.items()}
    assert _provenance_violations(stripped, sources) == {
        ("first", "UncheckedPaper"),
        ("second", "OtherSource"),
    }


def _assert_streamingllm_correction(streaming):
    assert "fixed Zero Sink, not the learned Sink Token [method:44-52]" in streaming
    correction = "The paper does not propose a learned per-head denominator bias."
    assert correction in streaming


def _assert_mhc_correction(mhc):
    assert "gated dynamic projection plus an ungated learned static bias" in mhc
    ambiguity = ("The report identifies the constrained matrix with the 20th iterate, although its doubly stochastic "
                 "wording describes the converged limit; it does not resolve this finite-versus-limit ambiguity.")
    assert ambiguity in mhc


def test_corrected_streamingllm_and_mhc_attributions_are_preserved():
    streaming = (ROOT / "docs/papers/streamingllm.md").read_text(encoding="utf-8")
    _assert_streamingllm_correction(streaming)
    reversed_streaming = streaming.replace(
        "The paper does not propose a learned per-head denominator bias.",
        "The paper proposes a learned per-head denominator bias.",
    )
    with pytest.raises(AssertionError):
        _assert_streamingllm_correction(reversed_streaming)

    mhc = " ".join((ROOT / "docs/papers/deepseek_v4.md").read_text(encoding="utf-8").split())
    _assert_mhc_correction(mhc)
    reversed_mhc = mhc.replace(
        "The report identifies the constrained matrix with the 20th iterate, although its doubly stochastic wording "
        "describes the converged limit; it does not resolve this finite-versus-limit ambiguity.",
        "The report proves that the 20th iterate is doubly stochastic.",
    )
    with pytest.raises(AssertionError):
        _assert_mhc_correction(reversed_mhc)


def test_unchecked_source_boundaries_have_positive_controls():
    sources = {"UncheckedPaper": None}
    assert _provenance_violations({"probe": "UncheckedPaper states a rule."}, sources) == {
        ("probe", "UncheckedPaper")
    }
    for text in ("NotUncheckedPaper", "UncheckedPaper_extra", "UncheckedPaper-derived", "UncheckedPaper2"):
        assert not _provenance_violations({"probe": text}, sources)


@pytest.mark.parametrize("assertion", ["nGPT: every matrix row on the unit sphere", "per row (nGPT)"])
def test_ngpt_orientation_requires_engine_qualification(assertion):
    assert ("probe", "nGPT orientation") in _provenance_violations({"probe": assertion})
