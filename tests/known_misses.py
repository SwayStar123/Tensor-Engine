"""Every known conformance or first-step miss: an executed check beyond its calibrated band that the suite tolerates.

The one list (CONTRIBUTING.md, "Test tiers and experiment protocol"). A test reads its entries by group (`listed`) and fails on a miss not
listed there and on a listed miss that now passes (`slope_null.expected_miss`, a stale offset, a closed gap, an
improved pin), so the list only shrinks. An entry measured on a release model fails every coefficient of it
(`verification.failed`); the release check requires none (`release_blockers`).
"""
from __future__ import annotations

from dataclasses import dataclass

from tests.slope_null import Mean

# `tools.formalization_map.release_rules`
RELEASE_MODELS = ("llama dense", "deepseek_v41", "kimi_k3")


def replica_group(model: str) -> str:
    """The group of a release replica's failed width coverage cells (`experiments/release/replica_gate.py`)."""
    return f"{model} replica width coverage"


@dataclass(frozen=True)
class Miss:
    group: str              # what the consuming test reads (`listed`)
    key: object             # what misses, in that test's own terms
    measured: str           # the measured value against its band
    cause: str              # why, or "undiagnosed"
    todo: str               # the docs/todo.md item (or findings entry) that owns it
    value: object = None    # what the test pins of it (an offset `slope_null.Mean`, a ratio, a cap)
    model: str = ""         # the release model it is measured on (`RELEASE_MODELS`): it fails all its coefficients


SLOPES = "findings 2026-11-06 'Measured slopes sit off their exponents at small sizes beyond the seed-set band'"
SUBLEADING = "subleading terms at the sizes run (not derived)"
EDGE = "at the band's edge: held-out and gated seeds disagree on whether it is beyond the band"
_FRONTIER = "todo 'Frontier primitives' (MoE, mHC, delta rule, AttnRes open rules and conformance cases)"
_HEAD = ("the head's per-step change approaches its width-independent limit only from below at these small widths "
         "(as an MLP's readout does, flat by width ~1000)")
_HEAD_TODO = ("findings 2026-10-01 'Hardening: conformance tests, fixes they found, Lean proofs' (small-width approach "
              "of the head's change); no todo item")
_ROUTER_RANK = ("the router's gradient rank (<= 32 positions per step = d_model) at the edge of the flat-spectrum "
                "assumption; `calculus.read_rank` reads r = N, the full fan-out: not derived")
_SELECTED = ("`SPREAD_MEMBERS`: the selected weights carry the order-statistic factor e^(sigma E max_N) of the "
             "Gaussian logit law, below any power of N: not derived")
_SELECTED_TODO = ("findings 2026-10-30 'A raw top-k of softmax router weights carries an order-statistic factor' "
                  "(open items: todo 'P0.10.3 Frontend reach')")
_TIED = ("findings 2026-11-06 'One-step changes along a sequence tied to width fall below the engine, even at fixed "
         "memory (open)'")
_TIED_CAUSE = ("undiagnosed: not Adam's eps, the CLT reading or the graph's positions; the input layers' miss tracks "
               "the fixed input dim, as if the sign-like step of a gradient summed over T ~ n positions aligned with "
               "each position's input like T^-1/2 down to an input-dim floor, a crossover the engine does not model")

_ALPHA_POST = ("the first step reads m at init (n^-1/2): m dalpha leads alpha0 dm at alpha0 = 0.01; alpha's lr n^0 is "
               "derived under sign-coherent steps (cumulative movement Theta(t lr)) and confirmed over 30 steps, the "
               "step-one check compares trained-scale exponents (todo O21)")
_ALPHA_PRE = ("enc.0.attn: fn's own step on the pre rows is null (copies), dm is the input's n^-1/2 change; the others "
              "not separated (findings 2026-12-01)")
_ROUTER = ("not a refutation of the rule (findings 2026-12-02): the router's own step (-0.26, the declared P_eff's -0.30 "
           "off by 2.6-8.9 SE) plus its input's change through the init weight (n^-1/2, no lr in it); listed until the "
           "own step's P_eff is derived and a check reads a row led by its input's change (todo O21)")
_REPLICA_TODO = "todo O21 'The replica's lr misses along width'"
_LR_TODO = "todo 'lr detection' (lr-conformance lead)"
_QUERY_UPDATE = ("pooled own reads: QUERY_UPDATE's representative block l=L; the last block conforms (-1.006), early "
                 "blocks dominate the pooled mean square")
_ADAMUON = ("the polar of Sign(M), k=4 sign terms, is unaligned below R_K(k), its gain ~ n^-1/2 (SIGN_TERM_COUNT)")

MISSES: tuple[Miss, ...] = (
    Miss("second moment rows offsets", "rows", "-0.0005 ± 0.000083 (held-out seed sets 5 + SETS .. 4 + 2 SETS)",
         "the rows estimator's fluctuation term, P / n = 1 / (16 P)", SLOPES, Mean(-0.0005, 0.000083, 7)),
    # test_dropout: noise / signal slope along width (MLP, per-coordinate masks; per-example ones conform)
    Miss("dropout mlp coordinate edge", ("trained", "W_h1"),
         "-0.026 ± 0.0040 beyond the band on held-out seeds 16..31, within it on the gated 0..15",
         f"{EDGE}; {SUBLEADING} (open)", SLOPES, Mean(-0.026, 0.0040, 15)),
    Miss("dropout attention seq", "attn", "-0.124 ± 0.008 against 0 (seq 16..128 at init, 4 seeds)",
         "nearby positions' values are correlated (`Assumptions.value_independence` beta < 1); beta is not measured, "
         "so the slope is not derived (open)", SLOPES),
    # test_gradient_peak: the unpeaked first SGD step
    Miss("gradient peak unattained", "W_r", "0.47 ± 0.011 against the derived 1.0",
         "the exponent derived for that lr is a worst-case bound (`solve.evaluate` without `Assumptions.propagation`), "
         "not attained by W_r (embed attains it)", SLOPES),
    # ----- primitive conformance cases: (kind, axis, quantity, name) -> cap (None: open on its side) -----------------
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "W_router"),
         "Muon +0.29 at 32 positions, +0.26 at 256 (gradient rank N - 1); cap 0.3 at held-out seeds 1000+, a tripwire",
         _ROUTER_RANK, f"{_FRONTIER}; findings 2026-10-30 'A raw top-k of softmax router weights carries an "
         "order-statistic factor'", 0.3),
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "routed"),
         "Adam -0.16, Muon -0.28 for the engine's -1",
         "the order-statistic factor (`SPREAD_MEMBERS`, about +0.5) and +0.3 to +0.4 not derived; not selection "
         "switching (held selections)",
         "findings 2026-11-04 'A raw softmax top-k's routed change along experts is not selection switching'"),
    Miss("primitive deviations", ("feature_softmax", "experts", "delta", "scores"),
         "Adam -0.52 for -1 (matches -1 + sigma / sqrt(2 ln N) = -0.51), Muon -0.16",
         "the weights' change: Adam's order statistic, not derived; Muon has no law", _SELECTED_TODO),
    Miss("primitive deviations", ("feature_softmax", "experts", "param", "W_router"),
         "0.13 above its law", "the logit gradient's law summed over positions: not derived", _SELECTED_TODO),
    Miss("primitive deviations", ("feature_softmax", "experts", "forward", "routed"),
         "-0.52 for the engine's -1 (sigma 1.0, N = 4..16, 256 positions, 3 seeds)", _SELECTED, _SELECTED_TODO),
    *(Miss("primitive deviations", ("feature_softmax", "experts", quantity, name),
           "not recorded per check (the experts' gradients shift alike: W_down -0.97 for -1.5)", _SELECTED,
           _SELECTED_TODO)
      for quantity, name in (("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                             *((q, n) for q in ("grad", "param") for n in ("W_gate", "W_up", "W_down")))),
    *(Miss("primitive deviations", (kind, "width", "delta", "unembed"), "not recorded", _HEAD, _HEAD_TODO)
      for kind in ("depth_read", "grouped")),
    Miss("primitive deviations", ("delta_rule", None, "delta", "W_out"),
         "-0.6 to -0.7 against the engine's 0",
         "the read's change from its scores lies in the span of the memory's few values, overlapping W_out's rows only "
         "by ~(memory / dv)^1/2; the built part (`provenance.built_parts`) cannot see it", _FRONTIER),
    *(Miss("primitive deviations", ("feature_reduce", None, "param", name), "not recorded (measured below)",
           "the reduced input makes this fixed-output gradient's finite-width slope slow",
           "none (no todo item or findings entry names it)")
      for name in ("W_mean", "W_sum")),
    *(Miss("primitive deviations", ("hyper_residual", "depth", quantity, name), "not recorded (measured above)",
           "first order in copy deviation, which the bound keeps",
           f"{_FRONTIER}; findings 2026-11-06 'mHC depth rules match p21; mixing-only gradients are upper bounds; "
           "Sinkhorn eps reads at depth scale'")
      for quantity, name in (("grad", "A"), ("grad", "W_pre"), ("grad", "S_pre"))),
    # ----- test-side deviations ---------------------------------------------------------------------------------------
    Miss("transformer width head", ("delta", "unembed"), "not recorded", _HEAD, _HEAD_TODO),
    Miss("dual crossover caps", ("grouped", "groups", "delta", "W_o"),
         "-0.26 per doubling of heads at 4-16 heads (Muon -0.15, inside the tolerance), flat past 16; cap 0.4, "
         "master's band",
         "a crossover of the case's sizes entering through the embedding's unit-RMS-column step (Muon with only that "
         "step swapped: -0.23); its cause is open",
         "findings 2026-10-23 'Steepest descent in the derived norm leaves no width or depth in the lr'", 0.4),
    Miss("recurrence tied sequence caps", "o", "-0.644 at held-out seeds 12-23, seq ~ n; cap 0.7", _TIED_CAUSE,
         _TIED, 0.7),
    Miss("recurrence tied sequence caps", "merge", "-0.644 at held-out seeds 12-23, seq ~ n; cap 0.7", _TIED_CAUSE,
         _TIED, 0.7),
    Miss("recurrence tied sequence caps", "W_out", "-1.113 at held-out seeds 12-23, seq ~ n; cap 1.2", _TIED_CAUSE,
         _TIED, 1.2),
    Miss("recurrence tied sequence caps", "*",
         "every other change of the fixed control: up to -0.472 (h_x_beta) at held-out seeds 12-23, seq ~ n (0.36-0.47 "
         "per tensor, 0.21-0.27 at seq ~ n^1/2); cap 0.5", _TIED_CAUSE, _TIED, 0.5),
    *(Miss("lookup growth sparse offsets", name, "not recorded (gated within 0.1 of engine - 1/2)",
           "the stored matrix's gradient RMS includes the vocabulary's unused rows: the used fraction falls like n^-1, "
           "its RMS n^-1/2 below the engine's per-row gradient", "none (no todo item or findings entry names it)", -0.5)
      for name in ("embed", "pos_embed")),
    Miss("score row law sink attend", 1.0, "correlation 0.665 against the covariance ratio 0.652 (beyond 4 SE)",
         "attend_out's correlation is the live rows' mean cosine, so their unequal powers are read at their mean",
         "docs/todo.md (cited by the xfail; no item names it)"),
    Miss("sequence beta half read", "attn / W_v out", "-0.21 vs the engine's flat 0 (slack 0.1)",
         "tokens over seq^1/2 ids (beta = 1/2) at d = 64 are below the crossover, seq^-beta > var(scores) / width, so "
         "the read keeps seq^-1/4 where the engine reads its asymptote over the fixed vocabulary: flat (P36)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("sequence beta half read", "rms attn",
         "not recorded (behind the strict xfail's first assert; attn / W_v out's miss carries into it)",
         "the read's miss (`attn / W_v out`)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("lineage growth", "two maps along c",
         "growth 1.49 over 8x width (exponent 0.19) executed vs derived 1/2 at h ~ width^1/2",
         "`Linear.lineage` reads the weight's entries as copies along c where its summed side h grows slower than c: "
         "an upper bound; the pairs' h^-1/2 correlation gives 1/2 - h/2 (over-stated)",
         "todo 'Copy-axis coherence, over-stated'"),
    Miss("lineage growth", "_even_scaled", "growth exponent -0.35 executed vs derived 1/2 (band 0.15)",
         "`provenance.product_coherence`'s read-once guard takes an even factor for a joint flip: over-stated",
         "todo 'Copy-axis coherence, over-stated'"),
    # tests/first_step_mhc_cases.py `_assert_listed_misses`: (case, optimizer, batch, seq, seeds, parameter) -> its
    # predicted / measured gain, pinned at 1e-3 (hashed seeds: 48 unless stated)
    *(Miss("first-step misses", ("norm_stack", name, b, q, 48, "ln_f"),
           f"{r} predicted / measured (se {se}) against {budget}",
           "the final norm's gain reads the stream sum's row statistic at the mean (`NORM_STATISTIC_AT_MEAN`)",
           "todo 'First-step predictions' 'Engine-wide, not mHC's ... ln_f's first-step gain'; findings 2026-11-20", r)
      for name, budget, b, q, r, se in (("adam", 0.15, 8, 16, 0.409, 0.0161), ("adam", 0.15, 2, 32, 0.558, 0.018),
                                        ("sgd", 0.25, 8, 16, 0.18, 0.0284), ("sgd", 0.25, 2, 32, 0.313, 0.0368))),
    *(Miss("first-step misses", ("norm_stack_vocab4", name, b, q, 48, p),
           f"{r} predicted / measured (se {se}) against {0.15 if name == 'adam' else 0.25}",
           "the readout's population part at O(1) logits over 4 classes, which Linear applies only on Gaussian chains, "
           "not through the norms (measured E|G|_1 11.05 vs 4.17 predicted at b 8, q 16)" if p == "head" else
           "token collisions at a vocabulary of 4 (and ln_f's statistic at the mean)",
           "todo 'First-step predictions' 'Engine-wide, not mHC's ... vocab 4 and 2'; findings 2026-11-20", r)
      for name, b, q, p, r, se in (
          ("adam", 8, 16, "embed", 0.605, 0.0386), ("adam", 8, 16, "ln_in", 0.621, 0.0472),
          ("adam", 8, 16, "W_up", 0.678, 0.0368), ("adam", 8, 16, "ln_f", 0.627, 0.0426),
          ("adam", 8, 16, "head", 0.664, 0.0346), ("adam", 2, 32, "embed", 0.693, 0.0437),
          ("adam", 2, 32, "ln_in", 0.713, 0.043), ("adam", 2, 32, "ln_f", 0.701, 0.0435),
          ("adam", 2, 32, "head", 0.731, 0.0345), ("sgd", 8, 16, "embed", 0.299, 0.0868),
          ("sgd", 8, 16, "ln_in", 0.292, 0.1043), ("sgd", 8, 16, "W_up", 0.281, 0.0774),
          ("sgd", 8, 16, "W_down", 0.371, 0.0967), ("sgd", 8, 16, "ln_f", 0.266, 0.0869),
          ("sgd", 8, 16, "head", 0.373, 0.0718), ("sgd", 2, 32, "embed", 0.368, 0.0988),
          ("sgd", 2, 32, "ln_in", 0.418, 0.0882), ("sgd", 2, 32, "W_up", 0.371, 0.0778),
          ("sgd", 2, 32, "W_down", 0.463, 0.0727), ("sgd", 2, 32, "ln_f", 0.324, 0.0931),
          ("sgd", 2, 32, "head", 0.454, 0.0676))),
    # test_primitive_case: (kind, axis, optimizer, quantity, name)
    *(Miss("primitive first step", (kind, "depth", opt, "own", name), "own slope about -0.56", _QUERY_UPDATE, _LR_TODO)
      for kind, opt in (("depth_push", "adam"), ("depth_stack", "muon")) for name in ("read_attn0", "read_mlp0")),
    # (kind, axis, optimizer, name): own rows whose executed first steps refute `FIRST_STEP_ALIGNMENT`
    Miss("primitive refuted alignment", ("pool", "compression", "adam", "W_out"),
         "rows' overlaps (nu up to 12.16) move its action by -0.35 (se 0.006) along the axis, beyond the 0.25 "
         "allowance (own slope -0.85)",
         "the engine states `FIRST_STEP_ALIGNMENT` for the readout after a pool and its own execution refutes it",
         "none (no todo item names it)"),
    # test_transformer_width: (optimizer, init law, quantity, name); under the uniform law W_down's own row detects
    # the same miss (-0.35, se 0.013), under the others it stays in the allowance
    *(Miss("transformer width first step", ("adamuon", law, "own", name), "own rows -0.31 .. -0.66 vs 0", _ADAMUON,
           _LR_TODO)
      for law in ("gaussian", "uniform", "orthogonal")
      for name in ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", *("W_down",) * (law == "uniform"))),
    # experiments/release/replica_gate.py: the replica's failed coverage cells along width (8 seeds, widths
    # 64 .. 256); measured: the use's one-step change's slope ± its se over the seeds, derived: the engine's exponent;
    # pinned: that slope (the gate fails a failing row off its band)
    *(Miss(replica_group("deepseek_v41"), (name, "lr"), f"{slope:+.2f} ± {se:.3f} (derived 0)", cause, _REPLICA_TODO,
           Mean(slope, se, 7), model="deepseek_v41")
      for name, slope, se, cause in (
          ("enc.0.attn.hc.alpha_pre", -0.49, 0.011, _ALPHA_PRE),
          ("enc.0.attn.hc.alpha_post", -0.40, 0.007, _ALPHA_POST),
          ("enc.0.moe.hc.alpha_pre", -0.51, 0.015, _ALPHA_PRE),
          ("enc.0.moe.hc.alpha_post", -0.40, 0.016, _ALPHA_POST),
          ("dec.0.attn.hc.alpha_post", -0.44, 0.010, _ALPHA_POST),
          ("dec.0.moe.hc.alpha_pre", -0.50, 0.023, _ALPHA_PRE),
          ("dec.0.moe.hc.alpha_post", -0.41, 0.014, _ALPHA_POST),
          ("dec.0.moe.body.router.weight", -0.43, 0.019, _ROUTER))),
)

MISSES += (
    # tests/test_first_step_shared_scores.py
    Miss("shared key bias first step", ("W_k", 0), "predicted / measured 1.22 ± 0.04 (800 seeds)",
         "undiagnosed: plain unmasked attention over-predicts W_k and W_q alike (1.19 at head 8, 1.23 at 16, 1.30 at 32)",
         "docs/todo.md 'Attention key side'"),
    Miss("shared key bias first step", ("W_q", 0), "predicted / measured 1.20 ± 0.03 (800 seeds)", "as W_k",
         "docs/todo.md 'Attention key side'"),
    Miss("shared key bias first step", ("b_k", 0), "predicted / measured 1.21 ± 0.04 (800 seeds)", "as W_k",
         "docs/todo.md 'Attention key side'"),
    # tests/test_tp_primitives.py::test_expand_over_growing_heads_limit
    Miss("tp limit expand over", (0, ("ln_f", 0)),
         "log RMS fin / lim -2.5e-5, band ±1.4e-5 at r = 64, 24 seeds a side (-4.1e-4 at r = 16: r^-2)",
         "the final norm's output has RMS 1 at finite width; the limit's series RMS exceeds it, as the square of its "
         "top kept order would (undiagnosed beyond that scaling)",
         "todo 'TP limit: a normalised output's series RMS'"),
    # tests/test_tp_primitives.py::test_hyper_residual_limit: the head pre-gate gradient refused in some draws only
    Miss("tp limit hyper residual", "head pre-gate step-1 gradient",
         "finite width 1.3-1.8e-4 at r = 32 in every seed; the limit refuses it outright in some draws (1 of the "
         "test's 5) and in the rest computes its r^-1 coefficient (~4e-3, agreeing) or zero to rounding (probed over "
         "8 draws), which the upstream refusals leave unreported in every draw",
         "undiagnosed: its r^-1/2 order cancels (copy exchangeability) and the limit decides the step-1 remainder on "
         "the draw's sampled residue; since the relu mask-error floors (`tp.series.Kink`) every draw refuses it, so "
         "the miss is masked, not fixed",
         "todo 'TP limit: the mHC head pre-gate's step-1 gradient'"),
)


def listed(group: str) -> dict:
    """The group's misses: key -> the value its test pins (none: every check of the group must pass)."""
    return {m.key: m.value for m in MISSES if m.group == group}


def release_blockers() -> list[Miss]:
    return [m for m in MISSES if m.model]


def model_misses(model: str) -> list[str]:
    """The release model's misses, each failing every coefficient of it (`verification.failed`)."""
    return [f"{m.group} {m.key}: {m.measured}" for m in MISSES if m.model == model]
