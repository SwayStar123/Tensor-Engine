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
RELEASE_MODELS = ("llama dense", "llama gdn", "llama kda", "deepseek_v41", "kimi_k3")


def replica_group(model: str) -> str:
    """The group of a release replica's failed width coverage cells (`tests/test_conformance_coverage_replica.py`)."""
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
HELD = "held-out: its 'precision offsets' entry; gated: not recorded"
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

_GQA_SCORE = ("the grouped-query score change along width: -0.45 at widths 32 .. 128, -0.13 at 256 .. 1024, not an "
              "n^-1/2 exponent (findings 2026-11-23 'Grouped-query score change along width', open)")
_VITMOE = ("undiagnosed (lead c412647d): along depth these classes' own steps move the logits like L^0.7 .. L^0.9, above the "
           "whole step's change")
_ALPHA_POST = ("the first step reads m at init (n^-1/2): m dalpha leads alpha0 dm at alpha0 = 0.01; alpha's lr n^0 is "
               "derived under sign-coherent steps (cumulative movement Theta(t lr)) and confirmed over 30 steps, the "
               "step-one check compares trained-scale exponents (todo O21)")
_ALPHA_PRE = ("enc.0.attn: fn's own step on the pre rows is null (copies), dm is the input's n^-1/2 change; the others "
              "not separated (findings 2026-12-01)")
_ROUTER = ("not a refutation of the rule (findings 2026-12-02): the router's own step (-0.26, the declared P_eff's -0.30 "
           "off by 2.6-8.9 SE) plus its input's change through the init weight (n^-1/2, no lr in it); listed until the "
           "own step's P_eff is derived and a check reads a row led by its input's change (todo O21)")
_JOINT = "todo O29 'A feature softmax's mixed rays undetermined'"
_REPLICA_TODO = "todo O21 'The replica's lr misses along width'"

MISSES: tuple[Miss, ...] = (
    Miss("hyper depth tied offsets", "sum", "-0.00034 ± 0.000033 (held-out seed sets SETS .. 2 SETS - 1)",
         "the tied sum's last slope (L = 16 .. 32): " + SUBLEADING, SLOPES, Mean(-0.00034, 0.000033, 7)),
    Miss("muon rank k offsets", "K", "-0.050 ± 0.0070 (held-out seeds SETS .. 2 SETS - 1)",
         "the slope over K = 4 .. n / 2 below the unsaturated exponent: " + SUBLEADING, SLOPES,
         Mean(-0.050, 0.0070, 7)),
    Miss("second moment rows offsets", "rows", "-0.0005 ± 0.000083 (held-out seed sets 5 + SETS .. 4 + 2 SETS)",
         "the rows estimator's fluctuation term, P / n = 1 / (16 P)", SLOPES, Mean(-0.0005, 0.000083, 7)),
    # test_dropout: noise / signal slopes along width (MLP, per-coordinate masks; per-example ones conform)
    Miss("dropout mlp coordinate offsets", ("trained", "h1"), "-0.070 ± 0.0050 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.070, 0.0050, 15)),
    Miss("dropout mlp coordinate offsets", ("trained", "drop1"), "-0.035 ± 0.0028 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.035, 0.0028, 15)),
    Miss("dropout mlp coordinate offsets", ("trained", "W_out"), "+0.150 ± 0.0071 (held-out seeds 16..31)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.150, 0.0071, 15)),
    Miss("dropout mlp coordinate edge", ("trained", "W_h1"),
         "-0.026 ± 0.0040 beyond the band on held-out seeds 16..31, within it on the gated 0..15",
         f"{EDGE}; {SUBLEADING} (open)", SLOPES, Mean(-0.026, 0.0040, 15)),
    # test_dropout: the final stream's noise / signal slope along depth 2..16
    Miss("dropout stack alpha-half offsets", "trained", "-0.109 ± 0.0097 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(-0.109, 0.0097, 3)),
    Miss("dropout stack alpha-one offsets", "init", "+0.132 ± 0.0062 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.132, 0.0062, 3)),
    Miss("dropout stack alpha-one offsets", "trained", "+0.096 ± 0.0029 (held-out seeds 4..7)",
         f"{SUBLEADING} (open)", SLOPES, Mean(0.096, 0.0029, 3)),
    Miss("dropout attention seq", "attn", "-0.124 ± 0.008 against 0 (seq 16..128 at init, 4 seeds)",
         "nearby positions' values are correlated (`Assumptions.value_independence` beta < 1); beta is not measured, "
         "so the slope is not derived (open)", SLOPES),
    # test_gradient_peak: the unpeaked first SGD step
    Miss("gradient peak unattained", "W_r", "0.47 ± 0.011 against the derived 1.0",
         "the exponent derived for that lr is a worst-case bound (`solve.evaluate` without `Assumptions.propagation`), "
         "not attained by W_r (embed attains it)", SLOPES),
    # test_depth_tied: the tied stack's last forward-sum slope (L = 16..32)
    Miss("depth tied forward offsets", ("-1", True), "+0.0063 ± 0.00092 (held-out seed sets 8..15)", SUBLEADING,
         SLOPES, Mean(0.0063, 0.00092, 7)),
    Miss("depth tied forward offsets", ("-1/2", True), "+0.046 ± 0.0063 (held-out seed sets 8..15)", SUBLEADING,
         SLOPES, Mean(0.046, 0.0063, 7)),
    # test_muon_rank: the executed direction's last entry slope (widths 256..512) along K = width^rho
    Miss("muon rank ray offsets", 1.0, "+0.019 ± 0.0011 (held-out seeds 8..15)", "the rank's finite-K terms", SLOPES,
         Mean(0.019, 0.0011, 7)),
    Miss("muon rank ray offsets", 1.5, "+0.052 ± 0.0017 (held-out seeds 8..15)", "the rank's finite-K terms", SLOPES,
         Mean(0.052, 0.0017, 7)),
    # ----- primitive conformance cases: (kind, axis, quantity, name) -> cap (None: open on its side) -----------------
    Miss("primitive deviations", ("route", "experts", "delta", "routed"),
         "Adam +0.27 +- 0.02 against the engine's 0 (Muon +0.09 +- 0.02, conforms); cap 0.3 at held-out seeds 1000+, "
         "a tripwire",
         "below claims.ROUTED_EFFECTIVE_POSITIONS's crossover along experts (P k / N = 16-4) a member's P_eff falls "
         "with N, so its sign update's coherent part rises faster than the engine's P_eff -> 1 reads; W_router's "
         "propagation split lowers it, so the derivation fixes no side (`Derivation.crossover_reach`)",
         f"{_FRONTIER}; findings 2026-11-04 'The MoE block's routed change along experts sits above the engine under "
         "Adam, below P_eff's crossover'", 0.3),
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
    *(Miss("primitive mutation misses", key, measured, cause,
           "findings 2026-11-06 'A wrong rule of a primitive’s own fails its case except in seven directions'")
      for key, measured, cause in (
          (("feature_reduce", "backward", -1), "no detection at 10 seeds; about 400 needed",
           "W_in's shifted gradient stays within the allowance and margin"),
          (("depth_read", "delta", -1), "zero checked exponent shifts under -1/2",
           "the derivation changes its own-change exponents, which the case does not check"))),
    Miss("sequence beta half read", "attn / W_v out", "-0.21 vs the engine's flat 0 (slack 0.1)",
         "tokens over seq^1/2 ids (beta = 1/2) at d = 64 are below the crossover, seq^-beta > var(scores) / width, so "
         "the read keeps seq^-1/4 where the engine reads its asymptote over the fixed vocabulary: flat (P36)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("sequence beta half read", "rms attn",
         "not recorded (behind the strict xfail's first assert; attn / W_v out's miss carries into it)",
         "the read's miss (`attn / W_v out`)",
         "findings 2026-11-08 'Attention over one input's maps reads its values' scale; an issue through ids'"),
    Miss("lineage growth", "two maps along c", "growth exponent 0.45 executed vs derived 0 (ratio bound 1.15)",
         "`Linear.lineage` lays one weight's entries as distinct along an axis its input carries, but "
         "E[T_c T_c'] = sigma^4 E[(x_c . x_c')^2] > 0: under-stated",
         "todo 'Copy-axis coherence, over-stated' (under-stated, O16 axes re-review)"),
    Miss("lineage growth", "_even_scaled", "growth exponent -0.35 executed vs derived 1/2 (band 0.15)",
         "`provenance.product_coherence`'s read-once guard takes an even factor for a joint flip: over-stated",
         "todo 'Copy-axis coherence, over-stated'"),
    # tests/first_step_mhc_cases.py `_assert_listed_misses`: (case, optimizer, batch, seq, seeds, parameter) -> its
    # predicted / measured gain, pinned at 1e-3 (hashed seeds: 48 unless stated)
    *(Miss("first-step misses", ("gated_mix", "adam", 2, 4, 48, p),
           f"{r} predicted / measured (se {se}) against 0.15",
           "undiagnosed (possibly the sign step reading copies along the head's fan-in as independent)",
           "todo R2 'Diagnose `_gated_mix`'s Adam miss'; findings 2026-11-18 'A product of two copied streams misses "
           "the executed Adam step'", r)
      for p, r, se in (("E_gate", 1.23, 0.015), ("embed", 1.224, 0.0169))),
    *(Miss("first-step misses", ("written_shared", "adam", 8, 16, seeds, "head"),
           f"{r} predicted / measured (se {se}) against 0.15 (SGD within its budget)",
           "read at the mean: a normalised input of nonzero mean",
           "todo R2 'and `written_shared`'s head under Adam'", r)
      for seeds, r, se in ((48, 1.64, 0.0182), (1024, 1.658, 0.0038))),
    *(Miss("first-step misses", ("mixed_biased_written_vocab2", "adam", 2, 4, 48, p),
           f"{r} predicted / measured (se {se}) against 0.15", "token collisions at a vocabulary of 2",
           "todo R2 'Engine-wide, not mHC's ... vocab 4 and 2'; findings 2026-11-20", r)
      for p, r, se in (("W_up", 1.398, 0.0795), ("W_down", 1.547, 0.0833))),
    *(Miss("first-step misses", ("norm_stack", name, b, q, 48, "ln_f"),
           f"{r} predicted / measured (se {se}) against {budget}",
           "the final norm's gain reads the stream sum's row statistic at the mean (`NORM_STATISTIC_AT_MEAN`)",
           "todo R2 'Engine-wide, not mHC's ... ln_f's first-step gain'; findings 2026-11-20", r)
      for name, budget, b, q, r, se in (("adam", 0.15, 8, 16, 0.409, 0.0161), ("adam", 0.15, 2, 32, 0.558, 0.018),
                                        ("sgd", 0.25, 8, 16, 0.18, 0.0284), ("sgd", 0.25, 2, 32, 0.313, 0.0368))),
    *(Miss("first-step misses", ("norm_stack_vocab4", name, b, q, 48, p),
           f"{r} predicted / measured (se {se}) against {0.15 if name == 'adam' else 0.25}",
           "token collisions at a vocabulary of 4 (and ln_f's statistic at the mean)",
           "todo R2 'Engine-wide, not mHC's ... vocab 4 and 2'; findings 2026-11-20", r)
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
    # tests/test_conformance_coverage_replica.py: the replica's failed coverage cells along width (8 seeds, widths
    # 64 .. 256); measured: the use's one-step change's slope, derived: the engine's exponent
    *(Miss(replica_group("deepseek_v41"), (name, "lr"), f"{measured} (derived 0)", cause, _REPLICA_TODO,
           model="deepseek_v41")
      for name, measured, cause in (
          ("enc.0.attn.hc.alpha_pre", "-0.49 ± 0.011", _ALPHA_PRE),
          ("enc.0.attn.hc.alpha_post", "-0.40 ± 0.007", _ALPHA_POST),
          ("enc.0.moe.hc.alpha_pre", "-0.51 ± 0.015", _ALPHA_PRE),
          ("enc.0.moe.hc.alpha_post", "-0.40 ± 0.016", _ALPHA_POST),
          ("dec.0.attn.hc.alpha_post", "-0.44 ± 0.010", _ALPHA_POST),
          ("dec.0.moe.hc.alpha_pre", "-0.50 ± 0.023", _ALPHA_PRE),
          ("dec.0.moe.hc.alpha_post", "-0.41 ± 0.014", _ALPHA_POST),
          ("dec.0.moe.body.router.weight", "-0.43 ± 0.019", _ROUTER))),
)


def listed(group: str) -> dict:
    """The group's misses: key -> the value its test pins (none: every check of the group must pass)."""
    return {m.key: m.value for m in MISSES if m.group == group}


def release_blockers() -> list[Miss]:
    return [m for m in MISSES if m.model]


def model_misses(model: str) -> list[str]:
    """The release model's misses, each failing every coefficient of it (`verification.failed`)."""
    return [f"{m.group} {m.key}: {m.measured}" for m in MISSES if m.model == model]
