"""The per-kind soundness obligations of the abstract interpreter (task 70): for each primitive kind and precondition,
the transfer of the kind's generated rule is locally sound (`AbsInt.KindSound`, init; `StepKindSound`, t steps).

`python -m tensor_engine.claims.obligations --write` writes `formal/TensorEngine/AbsInt/Obligations.lean` (one
`obl_<id>` per init obligation whose precondition is stated in Lean, `STATED`), `ObligationsStep.lean` (the step
ones) and `Stated.lean` (each kind's stated assumptions, `Node.stated`). `--queue <file>` writes the open obligations, each self-contained. A proved obligation is a claim of area
AbsInt (`absint.py`), proved in `Proofs/AbsInt.lean`."""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

from ..activations import ACTIVATIONS

ABSINT = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "AbsInt"

CONVENTIONS = ("Ray N ≥ 1. An init certificate (e; lo, hi, N0) is `AbsInt.Holds`: lo N^(2e) ≤ q(N) ≤ hi N^(2e) for "
               "N ≥ N0, q(N) = E ms(X_N), ms(v) = Σ_j v_j² / dim; upper only: lo = none. Input x has (ξ; lo_x, hi_x, "
               "N0_x). A size of exponent f lies in [c_f, C_f] N^f, a scalar s of exponent σ has s² in [a, b] "
               "N^(2σ). The exponent is the generated rule's (`Rules/Gen.lean`) in the branch named; N0 is the "
               "inputs' max unless stated. Step t: weights W0 + U, the update U declaring each parameter's k-th "
               "moments E Σ_j |U_j|^k / size ≤ C N^(k e) and the cross terms of two tensors' changes "
               "|E Σ_j Δa_j Δb_j / dim| ≤ C N^(2e) (`UpdateDecl`). A tensor's change Δ = X^t − X^0 has an exponent "
               "e_c (or none) per engine channel c ∈ {shared, local, prop, prop_grown}; its step certificate, at the "
               "node's order k, bounds E dmom_k(Δ), dmom_k(Δ) = Σ_j |Δ_j|^k / dim: lo Σ_c N^(k e_c) ≤ E dmom_k(Δ) ≤ "
               "hi Σ_c N^(k e_c) beyond N0 (lo only when two-sided). An input's change certificate is (e_c; hi_Δ, "
               "lo_Δ, N0_Δ) at order k. Every certificate bounds an expectation only (the expected mean square or "
               "moment): a lower bound does not imply non-collapse in probability. \"Given G\": conditionally on a "
               "sub-σ-algebra G, the quantities named with it (V_i, A, B) G-measurable. Every precondition also "
               "has: the law a probability measure, the node's parameter with no pretrained grown part, the "
               "output nonempty beyond N0, entries measurable, and the rule's lookups (structure, rank, gains) "
               "defined; these fix the rule's branch.")


@dataclass(frozen=True)
class Obligation:
    """``pre``: the precondition's Lean name, applied to the binders ``params``; ``module``: its file `Pre/<module>`;
    ``hyp`` / ``concl``: the precondition and the transfer bound with explicit constants (``{hyp:<id>}`` /
    ``{concl:<id>}`` inline another obligation's); ``proved_by``: the theorem proving ``obl_<id>``; ``related``:
    proved claims related to its mathematics, not a proof."""
    id: str
    kinds: tuple[str, ...]
    stage: str
    pre: str
    module: str
    hyp: str
    concl: str
    proved_by: str | None = None
    related: tuple[str, ...] = ()
    params: tuple[str, ...] = ()

    @property
    def hypotheses(self) -> str:
        return _expand(self.hyp)

    @property
    def conclusion(self) -> str:
        return _expand(self.concl)

    @property
    def math(self) -> str:
        return f"Hypotheses: {self.hypotheses} Conclusion: {self.conclusion}"

    def args(self) -> list[str]:
        """The names of the explicit binders, applied to ``pre``."""
        return [name for binder in self.params if binder.startswith("(")
                for name in binder[1:].split(":")[0].split()]

    def lean(self) -> str:
        sound = "KindSound" if self.stage == "init" else "StepKindSound"
        pre = " ".join([self.pre, *self.args()])
        pre = f"({pre})" if self.args() else pre
        body = " ∧\n    ".join(f'{sound} (Ω := Ω) "{kind}" {pre}' for kind in self.kinds)
        binders = " ".join(["(Ω : Type) [MeasurableSpace Ω]", *self.params])
        doc = textwrap.fill(f"`{self.id}`: {self.math}", 114, initial_indent="/-- ", subsequent_indent="    ")
        return f"{doc} -/\ndef obl_{self.id} : Prop :=\n  ∀ {binders},\n    {body}\n"


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _o(stage: str, id: str, kinds: str, module: str, hyp: str, concl: str, related: str = "",
       pre: str | None = None, params: tuple[str, ...] = (), proved_by: str | None = None) -> Obligation:
    return Obligation(id, tuple(kinds.split()), stage, pre or f"Pre.{_camel(id)}", module, hyp, concl, proved_by,
                      tuple(related.split()), params)


def _init(*args, **kwargs) -> Obligation:
    return _o("init", *args, **kwargs)


def _step(*args, **kwargs) -> Obligation:
    return _o("step", *args, **kwargs)


_LINEAR = ("(C : Pre.LinearConsts)",)
_SCALE = ("(kf : ℝ → ℝ)", "(cHi cLo N0 : ℝ)")
_GAUSSIAN_LOGITS = ("given G, the logits over n ∈ [c_n, C_n] N^size slots are jointly Gaussian with equal "
                    "conditional means (e.g. centred), each of conditional variance ≤ v a.s.")
_SOFTMAX_CHANGE = ("the logits z (init) and z + Δ (step t) have range max − min ≤ 2M a.s.; Δ has an order-k change "
                   "certificate whose every channel the rule requires ≤ 0 (the change O(1))")
_SOFTMAX_BOUND = ("upper only, along the segment z + sΔ every weight is ≤ e^(2M)/n, so Σ_j |Δp_j|^k ≤ 2^(k−1) "
                  "(1 + e^(2M)) (e^(2M)/n)^k Σ_j |Δ_j|^k (the Jacobian p_j(v_j − Σ_i p_i v_i), Jensen on the mean)")

INIT: tuple[Obligation, ...] = (
    _init("act_relu_symmetric", "act", "Act",
          "x entries symmetric (x_i ~ −x_i), any scale; Ops.relu.",
          "Exponent ξ (ACT_RELU_FORWARD), exact: (ξ; lo_x/2, hi_x/2).",
          "relu_second_moment_of_symmetric act_relu_forward_identity_holds"),
    _init("act_gaussian_input", "act", "Act",
          "fn with a Gaussian moment witness w (Z ~ N(0, v): E φ(Z)² ≤ hi_w v for every v; with a lower moment m, "
          "m(V) E_ρ v ≤ E_ρ E φ(Z_v)² on every mixing law ρ meeting the witness's condition at M = E ms(x), M ≤ V "
          "where the rule requires a bounded input: no condition for relu, silu, gelu, identity; E_ρ v² ≤ K M E_ρ v "
          "for tanh, m(V) = 1/(1 + 3KV)); every input entry a centred Gaussian scale mixture (law ∫ N(0, v) dρ(v), "
          "e.g. a fresh Gaussian linear map's output on an input independent of its weights); the witness's "
          "executed op entrywise, the input's size.",
          "Exponent ξ: (ξ; m(hi_x) lo_x, hi_w hi_x, N0_x).",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds",
          pre="Pre.gaussianMixtureAct", params=("{fn : String}", "(w : Pre.ActMoments fn)"),
          proved_by="AbsInt.act_kindSound"),
    _init("act_smooth_gaussian", "act", "Act",
          "fn ∈ {tanh, silu, gelu}; given G, x_i ~ N(0, V_i), V_i ≤ B a.s. (tanh), E[(1/n) Σ V_i] = E ms(x); regime "
          "ξ ≤ 0.",
          "Exponent ξ (ACT_BOUNDED_FORWARD), two-sided: silu/gelu (ξ; lo_x/4, hi_x/2), tanh (ξ; lo_x/(1+3B), hi_x).",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds"),
    _init("act_other_symmetric", "act", "Act",
          "fn ∈ {gelu_tanh, hardswish, relu6, sin, identity}; given G, x_i ~ N(0, V_i), E[(1/n) Σ V_i] = E ms(x) "
          "(relu6, sin: V_i ≤ B a.s.); regime ξ ≤ 0.",
          "Exponent ξ, two-sided: gelu_tanh, hardswish (ξ; lo_x/4, hi_x/2); relu6 (ξ; lo_x(1 − B/12)/2, hi_x/2), "
          "B < 12; sin (ξ; lo_x(1 − e^(−2B))/(2B), hi_x); identity exact."),
    _init("act_saturating", "act", "Act",
          "fn ∈ {sigmoid, softplus, sqrt_softplus, hardsigmoid, bounded_decay}, symmetric entries, E ms(x) ≤ hi_x "
          "(ξ ≤ 0); bounded_decay is min(exp(g_min sigmoid(x)), 1 − 2^(−24)), g_min < 0.",
          "Exponent 0, N0 = 1: sigmoid, hardsigmoid [1/8, 1]; softplus [(log 2)²/2, 2 hi_x + 2 (log 2)²]; "
          "sqrt_softplus [(log 2)/2, √hi_x + log 2]; bounded_decay [min(e^(g_min), 1 − 2^(−24))², 1].",
          "act_sigmoid_forward_identity_holds act_softplus_forward_identity_holds "
          "act_hardsigmoid_forward_identity_holds bounded_decay_forward_identity_holds"),
    _init("add_orthogonal", "add", "Add",
          "Ops.biasAdd of a, b with E⟨a, b⟩ = 0.",
          "Exponent max(α, β), two-sided: lo the dominant part's (either at a tie), hi = hi_a + hi_b.",
          "add_forward_identity_holds"),
    _init("add_dominant", "add", "Add",
          "Ops.biasAdd of two inputs of the output's size, measurable entries, any joint law.",
          "Exponent max(α, β) (ADD_FORWARD): hi = 2(hi_a + hi_b); when b's exponent ≤ a's componentwise: if "
          "hi_b < lo_a, lo = (√lo_a − √hi_b)² (L² Minkowski); else if b's exponent is strictly below a's along the "
          "ray (gap g), lo = lo_a/4 beyond N0 = (4 hi_b/lo_a)^(1/(2g)); else lo = none.", "add_bound_identity_holds",
          pre="Pre.addDominant", proved_by="AbsInt.add_kindSound"),
    _init("attend_coherent", "attend", "Attn",
          "Weights p a softmax of init scores, values v_k sharing an input with the scores (the rule reads the "
          "average coherently, effective count aligned); per-position value certificates.",
          "Exponent ATTEND_MEAN_PLUS_NOISE (coherent), upper only: hi = max_k hi_(v_k) (convexity).",
          "attend_coherent_bound_identity_holds"),
    _init("attend_independent", "attend", "Attn",
          "Weights and values structurally independent (no shared input: the independent branch), weights a "
          "probability vector, values with a mean-plus-noise certificate.",
          "Exponent ATTEND_MEAN_PLUS_NOISE (value independence), two-sided with the claim's constants and N0 the "
          "inputs' max.", "attend_mean_plus_noise_identity_holds attend_noise_lower_identity_holds"),
    _init("bias_random_init", "bias score_bias", "Add",
          "b iid mean zero, second moment in [s_lo, s_hi] N^(2σ), independent of x; Ops.biasAdd (score_bias: the "
          "table entry at a fixed index).",
          "Exponent max(ξ, σ), exact: lo = lo_x (ξ > σ), s_lo (σ > ξ), lo_x + s_lo (tie); hi = hi_x + s_hi.",
          "add_forward_identity_of_indep"),
    _init("bias_zero_init", "bias score_bias", "Add",
          "b ≡ 0 at init (σ absent: the rule reads grown).",
          "Exponent max(ξ, grown): (lo_x, hi_x) when ξ ≥ grown, else upper only, hi = hi_x."),
    _init("offset_centered", "offset", "Add",
          "Ops.offsetBy a constant c ≠ 0 (exponent 0), E x_i = 0 for every entry i.",
          "Exponent max(ξ, 0), two-sided: E ms = E ms(x) + c²; lo = lo_x (ξ > 0), c² (ξ < 0), lo_x + c² (ξ = 0); "
          "hi = hi_x + c².", "add_forward_identity_holds"),
    _init("concat_parts", "concat", "Misc",
          "Any law; part sizes in [c_i, C_i] N^(s_i), total in [c_t, C_t] N^t, t = max s_i; Ops.concat2 nested.",
          "Exponent max_i(e_i + (s_i − t)/2), two-sided: lo = c_i lo_i / C_t (argmax part), hi = Σ_i C_i hi_i / c_t.",
          "concat_forward_identity_holds"),
    _init("contract_isotropic_bounded", "contract", "Attn",
          "Product space input × W_q × W_k; given the input, query second-moment matrix sa² I, key trace d sb²; a.s. "
          "sa² ∈ [c_a, C_a] N^(2α), sb² ∈ [c_b, C_b] N^(2β); d ∈ [c_d, C_d] N^size, factor² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent α + β + size/2 + κ (CONTRACT_INIT_FORWARD): [k_lo c_d c_a c_b, k_hi C_d C_a C_b].",
          "contract_init_forward_identity_holds"),
    _init("contract_gaussian_moment", "contract", "Attn",
          "q = W_q x, k = W_k x' with fresh iid N(0, s²) projections of fan-ins n, n'; given the inputs q, k have "
          "entry variances sa² = s² n ms(x), sb² = s² n' ms(x'); E ms certificates and a joint witness "
          "E[ms(x) ms(x')] ∈ [k₋, k₊] E ms(x) E ms(x'); c_q N^(2α) ≤ s² n E ms(x) ≤ C_q N^(2α), c_k N^(2β) ≤ "
          "s² n' E ms(x') ≤ C_k N^(2β); d ∈ [c_d, C_d] N^size, factor² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent α + β + size/2 + κ (CONTRACT_INIT_FORWARD): [k₋ k_lo c_d c_q c_k, k₊ k_hi C_d C_q C_k].",
          "contract_init_forward_gaussian contract_init_forward_identity_holds"),
    _init("contract_self_diagonal", "contract", "Attn",
          "Both operands the same input; coordinates with E x_c² = s², independent with kurtosis κ for the lower "
          "bound.",
          "Exponent α + β + size + κ (CONTRACT_SELF_DIAGONAL): the diagonal entry has E S_qq² ∈ [(f d s²)², (f d s²)² "
          "(1 + (κ − 1)/d)]; under ms over the T×T scores, upper only.",
          "contract_self_diagonal_identity_holds contract_self_lower_identity_holds"),
    _init("contract_coherent", "contract", "Attn",
          "Operands with a coherent init component, not the same input: shared projection W (iid N(0, s²)), "
          "E‖x‖² = E‖x'‖² = n, E⟨x, x'⟩ = ρn, ρ ∈ [ρ₀, 1].",
          "Exponent α + β + size + κ: c (f d s² n)² ≤ E S² ≤ C (f d s² n)² (1 + 1/(ρ₀² d)), c, C from ρ₀ and "
          "K = E[‖x‖²‖x'‖²]/n²: find c and C."),
    _init("delta_rule_coherent", "delta_rule", "Attn",
          "q, k, v projections of shared per-position inputs (coherent average: the memory sum's aligned term); "
          "β constant.",
          "Exponent DELTA_RULE_UNROLL with memory_sum = memory (Cauchy–Schwarz over positions), upper only: "
          "hi = T Σ_s hi of the per-position term.",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds"),
    _init("delta_rule_independent", "delta_rule", "Attn",
          "Structurally independent operands (the memory sum's uncorrelated term): read weights a_s pairwise "
          "uncorrelated in L² and values independent of them.",
          "Exponent DELTA_RULE_UNROLL with memory_sum = memory/2, exact: E o² = Σ_s E a_s² E v_s².",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds"),
    _init("depth_push_append", "depth_push", "Misc",
          "Pushed entry's exponent ≤ the stack's (the rule requires it), L entries; concatenation along entries.",
          "Exponent ξ_stack: lo = lo_stack L/(L+1), hi = max(hi_stack, hi_entry).", "concat_forward_identity_holds"),
    _init("identity_exec", "depth_stack stop_gradient stream", "Shape",
          "One input, no pretrained part, executed as the identity, the input's size.",
          "Exponent ξ, the input's certificate.", proved_by="AbsInt.identity_kindSound"),
    _init("depth_read_uniform", "depth_read", "Misc",
          "σ absent (zero pseudo-query: weights exactly 1/m), sources pairwise uncorrelated, n stack sources plus "
          "one partial, m = n + 1.",
          "Exponent max(x − sources/2, p − sources) (DEPTHMIX_MEAN), exact: q = (n E ms(stack) + E ms(p))/m².",
          "depthmix_uniform_weights_identity_holds depthmix_mean_identity_holds"),
    _init("depth_read_convex", "depth_read", "Misc",
          "A coherent average or a random pseudo-query; per-source certificates.",
          "Exponent x, upper only: hi = max_s hi_s.", "depthmix_convex_bound_identity_holds"),
    _init("dropout_independent_mask", "dropout", "Misc",
          "Mask independent of x, keep probability q, r² = (1−q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ).",
          "Exponent max(ξ, ξ + ρ), exact: E ms = (1 + r²) E ms(x); lo = lo_x (1 + ρ_lo) for ρ = 0, lo_x ρ_lo for "
          "ρ > 0, lo_x for ρ < 0; hi = hi_x (1 + ρ_hi).", "dropout_forward_identity_holds"),
    _init("expand_copies", "expand", "Misc",
          "Ops.expandCopies, any law.", "Exponent ξ, exact: (lo_x, hi_x).", "expand_forward_identity_holds"),
    _init("feature_reduce_orthogonal", "feature_reduce", "Attn",
          "No coherent init component; summed coordinates pairwise orthogonal with equal second moments, "
          "K ∈ [c_K, C_K] N^size, factor k with k² ∈ [k_lo, k_hi] N^(2κ); Ops.sumFin.",
          "Exponent ξ + size/2 + κ, exact: [k_lo c_K lo_x, k_hi C_K hi_x].",
          "sum_of_mean_plus_noise_identity_holds"),
    _init("feature_reduce_coherent", "feature_reduce", "Attn",
          "Coherent init component: x_i = m + ξ_i, ξ pairwise uncorrelated, mean zero and uncorrelated with m, m² ≥ ρ₀ E x_i²; K ∈ [c_K, C_K] N^size, "
          "k² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent ξ + size + κ: [k_lo c_K² ρ₀ lo_x, k_hi (C_K² + C_K) hi_x].",
          "sum_of_mean_plus_noise_identity_holds"),
    _init("position_reduce_orthogonal", "position_reduce", "Reduce",
          "Given the kind's stated assumptions (`Node.stated`: the primitive's), the K reduced positions of each "
          "output entry pairwise orthogonal in L² at init (E x_(p,i) x_(p',i) = 0, p ≠ p'); entries in L²; "
          "executed as kf Σ_(p < K) x_(p,i) (Ops.sumFin, Ops.scaleBy) over a bijection of (position, output entry) "
          "onto the input's entries; no pretrained part; beyond N0, K ∈ [c_K, C_K] N^size, kf² ∈ [k_lo, k_hi] "
          "N^(2κ).",
          "Exponent ξ + size/2 + κ, exact: E ms(y) = kf² K E ms(x), (ξ + size/2 + κ; k_lo c_K lo_x, k_hi C_K hi_x, "
          "max(N0_x, N0)), conditional on the stated assumption.",
          "sum_of_mean_plus_noise_identity_holds", pre="Pre.positionReduceOrthogonal",
          params=("(C : Pre.ReduceConsts)",), proved_by="AbsInt.positionReduce_kindSound"),
    _init("feature_softmax_gaussian", "feature_softmax", "Attn",
          f"Softmax over the slots; {_GAUSSIAN_LOGITS}",
          "Exponent −size, two-sided: lo = 1/C_n², hi = e^(8v)/c_n² (Σ e^(z_j) ≥ n e^(z̄), then E e^(2(z_j − z̄)) "
          "≤ e^(8v))."),
    _init("softmax_gaussian_scores", "softmax", "Attn",
          f"Plain softmax (mask none), Ops.softmaxRow over K = n keys; {_GAUSSIAN_LOGITS} (size = keys).",
          "Exponent −keys, two-sided: lo = 1/C_n², hi = e^(8v)/c_n²."),
    _init("softmax_attention_scores", "softmax", "Attn",
          "Scores s_j = τ n^(−1/2) ⟨W_q x, W_k x_j⟩, fresh iid N(0, 1/D) projections, ‖x‖², ‖x_j‖² ∈ [D/2, 2D]; "
          "Ops.causalSoftmaxRow.",
          "Exponent −keys: 1/K ≤ E Σ_j p_j² ≤ C(τ)/K for n ≥ n₀; find C(τ) and n₀."),
    _init("sink_softmax_bounded_sink", "sink_softmax", "Attn",
          f"Sink logit deterministic, |b| ≤ B; {_GAUSSIAN_LOGITS} (n = K keys, size = keys); the key logits "
          "centred (conditional mean 0); ms over the K key weights (the sink's discarded).",
          "Exponent −keys, two-sided: lo = (3/16) e^(−2B − 4√v)/C_n² (Σ_j p_j² ≥ (1 − p_sink)²/n, 1 − p_sink ≥ "
          "e^(−B − |z̄|)/2, Chebyshev on z̄), hi = e^(8v + 2B)/c_n².",
          "sink_softmax_normalisation_identity_holds"),
    _init("sinkhorn_fixed_size", "sinkhorn", "Attn",
          "Copy axis n fixed (exponent 0), E ms(logits) ≤ hi_x, 4 e^(8H) eps ≤ 1 with H = √(2 n² hi_x); "
          "Ops.sinkhorn.",
          "Exponent 0: [(1/2)(4 e^(8H) n)^(−2), 1].", "sinkhorn_executed_identity_holds"),
    _init("sinkhorn_growing", "sinkhorn", "Attn",
          "n ∈ [c_n, C_n] N^size, iid N(0, v) logits, eps = 0, r rounds.",
          "Exponent −size: find c(v), C(v), n₀ with c(v)/n² ≤ E ms(P) ≤ C(v)/n² for n ≥ n₀ and every r, or the "
          "true order."),
    _init("gain_bounded", "gain", "Misc",
          "Deterministic gain, w_i² ∈ [lo_w, hi_w] N^(2σ); Ops.gainMul.",
          "Exponent σ + ξ: [lo_w lo_x, hi_w hi_x].", "gain_forward_identity_holds"),
    _init("scale_constant", "scale", "Shape",
          "Ops.scaleBy by kf N with kf² ∈ [cLo, cHi] N^(2κ) beyond N0 (cLo > 0), the input's size.",
          "Exponent κ + ξ: (κ + ξ; cLo lo_x, cHi hi_x, max(N0_x, N0)).", "gain_forward_identity_holds",
          pre="Pre.scale", params=_SCALE, proved_by="AbsInt.scale_kindSound"),
    _init("lerp_orthogonal", "lerp", "Misc",
          "Deterministic w ∈ [w₋, w₊], 0 < w₋ ≤ w₊ < 1 (σ = 0), E⟨a, b⟩ = 0; Ops.lerpMix.",
          "Exponent max(α, σ + β, σ + α), exact: E ms = (1−w)² E ms(a) + w² E ms(b); lo = min((1−w₊)² lo_a, "
          "w₋² lo_b) (dominant part), hi = 3(hi_a + w₊²(hi_a + hi_b)).", "lerp_forward_identity_holds"),
    _init("linear_fresh_gaussian", "linear", "Linear",
          "Ops.linear by kf with rows orthogonal in L² of second moment s², independent of x; σ present, no "
          "coherent init component; beyond N0_C: fan-in in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] "
          "N^(2κ).",
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, N0_C)).",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.linear_init_kindSound"),
    _init("grouped_fresh_gaussian", "grouped", "Linear",
          "A broadcast grouped op (every member reads the whole input x; one dense Ops.linear by the members' "
          "stacked G·out × in matrix): {hyp:linear_fresh_gaussian}",
          "{concl:linear_fresh_gaussian}",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.grouped_init_kindSound"),
    _init("grouped_batched_fresh_gaussian", "grouped", "Linear",
          "A batched grouped op: member g reads its own slice x[g] (a block-diagonal matrix), the G slices of equal "
          "size and the members' outputs of equal size; each member's block Ops.linear by kf with rows orthogonal "
          "in L² of second moment s², independent of x; beyond N0_C: per-member fan-in in [a, b] N^f, s² ∈ "
          "[sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ).",
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: E ms(y) = (1/G) Σ_g s² fan_in kf² E ms(x[g]) = "
          "s² fan_in kf² E ms(x), so (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, N0_C)).",
          "linear_init_forward_identity_holds"),
    _init("linear_lookup", "linear", "Linear",
          "The input selects a row: x = e_J one-hot, J independent of W; W entries of second moment in [a, b] "
          "N^(2σ), kf² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent σ + κ (LINEAR_LOOKUP), exact: [k_lo a, k_hi b]; the input's certificate is not its E ms.",
          "linear_lookup_identity_holds"),
    _init("linear_zero_init", "linear", "Linear",
          "σ absent: W ≡ 0 at init.",
          "Exponent LINEAR_ZERO_INIT_GROWN (grown + gain + x + factor); q ≡ 0: upper only, hi = 0.",
          "linear_zero_init_grown_identity_holds"),
    _init("linear_coherent", "linear", "Linear",
          "Coherent init component: E iid N(0, 1/n) (V × n), J uniform, h = E_J + r with r independent of E, "
          "E‖r‖² = ρ² n, x = h/rms(h), Y = (k E x)_J.",
          "Exponent σ + f + ξ + κ (LINEAR_INIT_COHERENT) for the own-row entry: c(ρ) k² n ≤ E Y² ≤ C(ρ) k² n for "
          "n ≥ n₀; find c(ρ), C(ρ), n₀.", "linear_init_coherent_identity_holds"),
    _init("hyper_residual_upper", "hyper_residual", "Misc",
          "Nonnegative mixings with column sums ≤ 1, writes and branches arbitrary; the rule requires defect + depth "
          "≤ 0.",
          "Exponent stream, upper: ‖X_L − Y_L‖² ≤ n L s² Σ_l ‖c_l‖² ‖b_l‖² plus the transport of Y_L.",
          "hyper_depth_sum_coherent_identity_holds column_substochastic_transport_identity_holds "
          "hyper_depth_bound_identity_holds"),
    _init("hyper_residual_lower", "hyper_residual", "Misc",
          "X_0 = x 1ᵀ, X_(l+1) = X_l M_l + s c_l b_lᵀ, M_l the executed Sinkhorn (eps > 0, r rounds) of logits with "
          "|Z| ≤ H, column defects δ with δL ≤ 1, writes orthogonal to the transported stream.",
          "Lower half of exponent stream: ‖X_L‖_F² ≥ c(H, n) ‖X_0‖_F²; find c(H, n) > 0."),
    _init("keymask_visible", "keymask", "Attn",
          "Any law.", "Exponent ξ, exact on the visible entries (ms over the visible set; masked entries are −inf).",
          "keymask_restriction_identity_holds"),
    _init("mix_orthogonal", "mix", "Misc",
          "No coherent init component; terms u_i = w_i x_i pairwise orthogonal, E u_i² ∈ [lo_wx, hi_wx] "
          "N^(2(ω+ξ)); K ∈ [c_K, C_K] N^size terms, k² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent size/2 + ω + ξ + κ, exact: [k_lo c_K lo_wx, k_hi C_K hi_wx].",
          "weighted_sum_orthogonal_identity_holds"),
    _init("mix_coherent", "mix", "Misc",
          "Coherent init component, any law; K ∈ [c_K, C_K] N^size terms with E u_i² ≤ hi_wx N^(2(ω+ξ)), k² ≤ k_hi "
          "N^(2κ).",
          "Exponent size + ω + ξ + κ, upper only: hi = k_hi C_K² hi_wx.", "weighted_sum_coherent_identity_holds"),
    _init("mul_independent", "mul", "Misc",
          "a ⫫ b, per-entry second moments equal within each tensor; Ops.mulElem.",
          "Exponent α + β, exact: [lo_a lo_b, hi_a hi_b].", "mul_forward_identity_holds"),
    _init("mul_conditional", "mul", "Misc",
          "Given G, a_i ⫫ b_i, E[a_i²|G] = A, E[b_i²|G] = B, k₋ E A E B ≤ E[AB] ≤ k₊ E A E B (GLU: G = σ(u), k₋ = 1, "
          "k₊ = E‖u‖⁴/(E‖u‖²)²).",
          "Exponent α + β: [k₋ lo_a lo_b, k₊ hi_a hi_b]."),
    _init("norm_eps_dominated", "norm", "Misc",
          "Gain g_i² ∈ [g_lo, g_hi] N^(2γ), E ms(x)² ≤ K_x (E ms x)², eps ≤ lo_x N^(2ξ)/2 beyond N0 (stated norm eps "
          "dominance); l2: D ∈ [c_D, C_D] N^size.",
          "Exponent γ (rms) or γ − size/2 (l2): rms [g_lo/(8K_x), g_hi], l2 [g_lo/(8 K_x C_D), g_hi/c_D]; "
          "N0 = max(N0_x, ⌈(2 eps/lo_x)^(1/(2ξ))⌉) for ξ > 0, N0_x for ξ = 0 and eps ≤ lo_x/2, none for ξ < 0 and "
          "eps > 0.",
          "rms_norm_output_identity_holds rms_norm_output_lower_identity_holds l2_norm_output_identity_holds "
          "l2_norm_output_lower_identity_holds"),
    _init("pool_fixed_block", "pool", "Attn",
          "Block size r fixed, weights a probability vector over the r entries, values with an E ms certificate; "
          "for the lower bound, values m + ξ_j (common part m deterministic, ξ_j pairwise uncorrelated, mean "
          "zero, of equal second moment) independent of the weights.",
          "Exponent ξ (size 0): hi = hi_x (convexity, any law); lo = lo_x/r (E ms = m² + E Σ_j p_j² E ξ_j², "
          "Σ_j p_j² ≥ 1/r).", "convex_mean_plus_noise_identity_holds"),
    _init("reshape_bijection", "reshape", "Shape",
          "One input, no pretrained part, Ops.reindex by a bijection of the entries.",
          "Exponent ξ, the input's certificate.", "reshape_forward_identity_holds", pre="Pre.reshapeExec",
          proved_by="AbsInt.reshape_kindSound"),
    _init("reshape_slice", "reshape", "Shape",
          "Injective slice m ≤ n, Ops.reindex.",
          "Exponent ξ: exact under equal per-entry second moments, else upper only, hi = (n/m) hi_x."),
    _init("residual_orthogonal", "residual", "Misc",
          "x + f b with E⟨x, b⟩ = 0 (the branch ends in a fresh mean-zero matrix independent of x); the rule requires "
          "κ + depth/2 + β ≤ stream; branch certificates uniform over the L blocks, f² ≤ f_hi N^(2κ), "
          "L ≤ C_L N^depth.",
          "Exponent stream: one add [lo_x, hi_x + f_hi hi_b], stack [lo_x0, hi_x0 + f_hi C_L hi_b].",
          "residual_forward_identity_holds residual_stream_filtration_identity_holds "
          "residual_claims_last_matrix_identity_holds"),
    _init("residual_depth_tied", "residual", "Misc",
          "Depth-tied branches; the rule requires κ + depth + β ≤ stream; any law; f² ≤ f_hi N^(2κ), "
          "L ≤ C_L N^depth.",
          "Exponent stream, upper (Cauchy–Schwarz over blocks): hi = 2 hi_x0 + 2 f_hi C_L² hi_b."),
    _init("residual_normalized", "residual", "Misc",
          "nGPT: step c ∈ [0, c₊], c₊ < 1 deterministic, E⟨x, b⟩ = 0, E ms(h)² ≤ K_h (E ms h)², eps ≤ (1−c₊)² lo_x/2; "
          "Ops.normResidual.",
          "Exponent 0: [(1/2)(4 K_h)^(−1), 1].", "normalized_residual_forward_identity_holds"),
    _init("rope_rotation", "rope", "Attn",
          "Ops.rope, any law.", "Exponent ξ, exact per position.", "rope_rotation_identity_holds"),
    _init("route_conditional", "route", "Attn",
          "Given (input, router), selected members' outputs conditionally orthogonal with conditional ms in "
          "[lo_y, hi_y] N^(2v); normalize: selected scores in [s₋, s₊], s₊/s₋ ≤ R a.s.; k ∈ [c_k, C_k] N^top.",
          "Exponent scale + weight + top/2 + value (normalize: κ − top/2 + v): [c_scale lo_y/C_k, "
          "C_scale R² hi_y/c_k].", "route_forward_identity_holds route_normalizer_identity_holds"),
    _init("shortconv_random_taps", "shortconv", "Attn",
          "σ present: taps orthogonal, second moment in [a, b] N^(2σ), independent of the window; K fixed, zero "
          "padding. σ absent: taps ≡ 0.",
          "Exponent σ + ξ: [a lo_x, b K hi_x]. σ absent: upper only, hi = 0.", "shortconv_window_identity_holds"),
    _init("spatial_pool_fixed", "spatial_pool", "Misc",
          "Fixed window count k. Average: entries in a window orthogonal or nonnegatively correlated; max: "
          "symmetric entries.",
          "Exponent ξ: average [lo_x/k, hi_x]; max [lo_x/2, k hi_x]."),
    _init("spatial_transform_fixed", "spatial_transform", "Misc",
          "Padding fraction 0 < π < 1 with constant c, nearest resize, per-entry moments equal.",
          "Exponent max(ξ, 0 if a nonzero constant is inserted), E ms = (1−π) E ms(x) + π c²: lo = (1−π) lo_x for "
          "ξ ≥ 0 or c = 0, π c² for ξ < 0 and c ≠ 0; hi = hi_x + π c²."),
    _init("unfold_gather", "unfold", "Misc",
          "Fixed window w, padding fraction pad, per-entry moments equal.", "Exponent ξ: [(1 − pad) lo_x, hi_x]."),
    _init("zero_exact", "zero", "Misc",
          "Executed as the zero tensor.", "The rule gives [x]; q ≡ 0: upper only, hi = 0."),
)

# the activations whose input the act rule requires O(1) (`primitives/act.py`, `actBoundedFns` in Lean)
_BOUNDED_FNS = ", ".join(sorted(fn for fn, a in ACTIVATIONS.items() if a.scale == "bounded_input"))
_STEP_INPUT = ("One input with a step certificate (init certificate; change of order k with channel exponents e_c "
               "and constants (hi_Δ, lo_Δ, N0_Δ)), the node's order k")
_ORDER4 = "a change of a product needs order 2k of each changed factor (Hölder)"

STEP: tuple[Obligation, ...] = (
    _step("identity_step", "stop_gradient", "StepShape",
          f"{_STEP_INPUT}; executed as the identity at init and at step t, the input's size; no pretrained part.",
          "Change exponents per channel the input's (rule: change 0): (hi_Δ, lo_Δ when two-sided, N0_Δ); init "
          "the input's certificate.",
          pre="Pre.identityStep", proved_by="AbsInt.identity_stepKindSound"),
    _step("reshape_step", "reshape", "StepShape",
          f"{_STEP_INPUT}; executed as Ops.reindex by a bijection of the entries at init and at step t.",
          "Change exponents per channel the input's (RESHAPE_FORWARD of the change): (hi_Δ, lo_Δ when two-sided, "
          "N0_Δ); init the input's certificate.", pre="Pre.reshapeStep", proved_by="AbsInt.reshape_stepKindSound"),
    _step("scale_step", "scale", "StepShape",
          f"{_STEP_INPUT}; executed as Ops.scaleBy by a deterministic kf N at init and at step t, kf² ∈ [cLo, cHi] "
          "N^(2κ) beyond N0 (cLo > 0).",
          "Channels shifted by κ (GAIN_FORWARD of the change, sigma = κ); E dmom_k exactly |kf|^k times the input's: "
          "(cHi^(k/2) hi_Δ, cLo^(k/2) lo_Δ when two-sided, max(N0_Δ, N0)).",
          pre="Pre.scaleStep", params=_SCALE, proved_by="AbsInt.scale_stepKindSound"),
    _step("stream_step", "stream", "StepShape",
          "A stream op (starts a residual stream through L ∈ [c_L, C_L] N^depth blocks; executed as the identity on "
          "its input x, the stream at a typical layer); the engine does not apply the op's own rule (change 0): it "
          "gives the op the stream's accumulated change S, the fixed point over the sweeps of the stream's update "
          "ops (residual), per propagated channel (prop, prop_grown; shared and local none).",
          "For every layer l ≤ L the unrolled stream x_l = x + Σ_(l'<l) f b_(l') has E dmom_k(x_l^t − x_l^0) ≤ "
          "hi_S (N^(k S_prop) + N^(k S_prop_grown)) beyond N0_S, upper only, with hi_S, N0_S from the residual "
          "ops' step certificates (the blocks' change bounds summed over the L blocks with the depth coherence). This is a bound on the "
          "unrolled stream's change, not the executed identity's (whose change is its input's, change 0)."),
    _step("spatial_pool_step", "spatial_pool", "StepShape",
          f"{_STEP_INPUT}; executed as average or max pooling over fixed windows of w entries at init and at step t, "
          "each input entry in at most m windows, output size (m/w) × input size (m = 1: non-overlapping).",
          "Exponents per channel the input's (rule: change 0), upper only: average, |mean_win Δ|^k ≤ mean_win |Δ|^k "
          "(Jensen), so E dmom_k(Δout) ≤ hi_Δ; max, |max_win(x + Δ) − max_win x| ≤ max_win |Δ|, so E dmom_k(Δout) "
          "≤ w hi_Δ. Lower only under a declared within-window non-cancellation (E Σ_win |mean_win Δ|^k ≥ c₀ "
          "E Σ_win mean_win |Δ|^k): lo = c₀ lo_Δ; else none."),
    _step("act_step", "act", "Misc",
          f"{_STEP_INPUT}; the activation fn executed entrywise at init and at step t; for fn ∈ {{{_BOUNDED_FNS}}} "
          "the rule requires every channel of the input change ≤ 0 (O(1)); bounded_decay is "
          "min(exp(g_min sigmoid(x)), 1 − 2^(−24)), g_min ≤ 0.",
          "Per channel exponent e_c (ACT_LIPSCHITZ; softplus, sqrt_softplus: ACT_SOFTPLUS_LIPSCHITZ), upper: "
          "|φ(x + Δ) − φ(x)| ≤ c|Δ| entrywise with c = 1 (identity, relu, relu6, tanh, sin, softplus), 1/6 "
          "(hardsigmoid), 3/2 (hardswish, silu), 5/4 (gelu), |g_min|/4 (bounded_decay; 5/4 at the shipped g_min = "
          "−5), 7/4 (gelu_tanh), 1/4 (sigmoid), 1/2 "
          "(sqrt_softplus), so E dmom_k(Δout) ≤ c^k E dmom_k(Δ): (c^k hi_Δ, N0_Δ). Lower only under a declared "
          "derivative floor |φ(a) − φ(b)| ≥ ℓ|a − b| on the a.s. range of x^0, x^t: lo = ℓ^k lo_Δ; else none "
          "(relu annihilates a change on its zero side)."),
    _step("concat_step", "concat", "Misc",
          "Parts i with order-k change certificates (e_(i,c); hi_i, lo_i), part sizes m_i ∈ [c_i, C_i] N^(s_i), total "
          "M ∈ [c_t, C_t] N^t, t = max s_i; Ops.concat2 nested at init and at step t; unchanged parts contribute "
          "nothing.",
          "Exactly E dmom_k(Δout) = Σ_i (m_i/M) E dmom_k(Δ_i). Per channel the rule gives max_i(e_(i,c) + "
          "(s_i − t)/2) (CONCAT_FORWARD of the changes), i.e. scale N^(k e_(i,c) + k(s_i − t)/2), while the "
          "exact weight is N^(s_i − t): equal for k = 2 or s_i = t, then (hi = Σ_i C_i hi_i/c_t, lo = c_i lo_i/C_t "
          "at the argmax part); for k > 2 and a part with s_i < t the rule's scale is below the exact one, so "
          "prove it for k = 2 or parts of total size and flag the rest."),
    _step("expand_step", "expand", "StepShape",
          f"{_STEP_INPUT}; executed as Ops.expandCopies (K ≥ 1 copies per entry) at init and at step t.",
          "Exponents per channel the input's (EXPAND_FORWARD of the change), exact: the copies give "
          "E dmom_k(Δout) = E dmom_k(Δ), so (hi_Δ, lo_Δ, N0_Δ)."),
    _step("keymask_step", "keymask", "Attn",
          f"{_STEP_INPUT}; the visible set V the same at init and at step t (a fixed window or causal mask, not a "
          "score-dependent top-k); masked entries −inf at both.",
          "Exponents per channel the input's (KEYMASK_RESTRICTION of the change), exact on V: dmom_k over the "
          "visible entries equals the input change's on V, so (hi_Δ, lo_Δ, N0_Δ) with ms over V as at init. A V "
          "that changes between init and step t (top-k selection) gives an infinite change on the symmetric "
          "difference: not covered."),
    _step("rope_step", "rope", "Attn",
          f"{_STEP_INPUT}; executed as Ops.rope at the same positions at init and at step t (linear, a rotation of "
          "each feature pair).",
          "Exponents per channel the input's (ROPE_ROTATION of the change): Δout = rope(Δ), each pair (a, b) "
          "rotated, and 2^(1−k/2)(a² + b²)^(k/2) ≤ |a|^k + |b|^k ≤ (a² + b²)^(k/2) for k ≥ 2, so E dmom_k(Δout) ∈ "
          "[2^(1−k/2), 2^(k/2−1)] E dmom_k(Δ): (2^(k/2−1) hi_Δ, 2^(1−k/2) lo_Δ, N0_Δ); exact at k = 2."),
    _step("spatial_transform_step", "spatial_transform", "StepShape",
          f"{_STEP_INPUT}; executed as constant padding (the same constant at init and at step t, a fraction π < 1 "
          "of the output) and nearest resizing that copies every input entry the same number of times, no "
          "cropping.",
          "Exponents per channel the input's (rule: change 0): the padded entries do not change, so exactly "
          "E dmom_k(Δout) = (1 − π) E dmom_k(Δ): (hi_Δ, (1 − π) lo_Δ, N0_Δ). Cropping a fraction: upper only, "
          "hi = hi_Δ/(1 − cropped) under equal per-entry moments."),
    _step("unfold_step", "unfold", "StepShape",
          f"{_STEP_INPUT}; executed as the same fixed sliding-window gather (window w, zero padding a fraction pad "
          "of the output entries) at init and at step t; per-entry moments of the change equal.",
          "Exponents per channel the input's (rule: change 0): each output entry is an input entry's change or a "
          "padding 0, so E dmom_k(Δout) ∈ [(1 − pad), 1] E dmom_k(Δ): (hi_Δ, (1 − pad) lo_Δ, N0_Δ)."),
    _step("zero_step", "zero", "StepShape",
          "Executed as the zero tensor at init and at step t.",
          "The rule gives no change in any channel; Δ ≡ 0, so E dmom_k(Δ) = 0 lies within every certificate with "
          "no channel (any hi ≥ 0, lo none)."),
    _step("depth_stack_step", "depth_stack", "StepShape",
          f"{_STEP_INPUT}; executed as x.unsqueeze(2), the first entry of a depth stack read through uniform "
          "mixtures over its n ∈ [c_n, C_n] N^depth entries.",
          "The rule gives the channel exponents e_c − depth (change 0 plus DEPTHMIX_UNIFORM_WEIGHTS, sources = "
          "depth): the change of the entry's share x/n in the uniform mixture a later depth_read reads, exactly "
          "E dmom_k(Δx/n) = n^(−k) E dmom_k(Δ): (hi_Δ/c_n^k, lo_Δ/C_n^k, N0_Δ). Mismatch: the executed tensor's "
          "change is Δx itself (exponents e_c), so for depth > 0 the certificate is false as a bound on the "
          "executed tensor and sound only for consumers that read the share."),
    _step("depth_push_step", "depth_push", "Misc",
          "A depth stack with n ∈ [c_n, C_n] N^depth entries; the stack's change certificate (its share of the "
          "uniform mixture: (1/n) times the first entry's change) and the pushed entry's order-k change certificate (e_c; "
          "hi_e, lo_e), the n pushed entries' changes Δv_s each within it; executed as concatenation along the "
          "entries. Depth coherence aligned: no further hypothesis; independent: declared |E⟨Δv_s, Δv_s'⟩| / dim ≤ "
          "ε_ss' N^(2e) with Σ_(s≠s') ε_ss' ≤ C n hi_e.",
          "The rule gives cat(stack change, e_c + over_depth − depth), over_depth = depth (aligned) or depth/2 "
          "(independent) (DEPTHMIX_UNIFORM_WEIGHTS): the change of the uniform mixture (1/n) Σ_s v_s, not of the "
          "executed concatenation. Upper: aligned, Jensen over s gives E dmom_k((1/n) Σ_s Δv_s) ≤ hi_e; "
          "independent, at k = 2, E ms((1/n) Σ_s Δv_s) ≤ (1 + C) hi_e / c_n; plus the stack's share by Minkowski "
          "(hi = 2^(k−1)(hi_stack + the entries' bound)). Order k > 2 with independent coherence is open. "
          "Mismatch: the executed concatenation's change has E dmom_k = the entries' mean (exponents e_c), so the "
          "certificate is sound only for consumers that read the uniform mixture."),
    _step("dropout_step", "dropout", "Misc",
          f"{_STEP_INPUT}; inverted dropout y = m ⊙ x / q with the same mask m at init and at step t, m independent "
          "of (x^0, x^t), keep probability q, r² = (1 − q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ).",
          "In the four certified channels the rule gives the input's exponents e_c (the DROPOUT_FORWARD and "
          "DROPOUT_NOISE branches are the engine's noise channels, not certified here). Exactly E dmom_k(Δy) = "
          "q^(1−k) E dmom_k(Δ) (E m^k = q, independence): for a fixed q (ρ = 0), (q^(1−k) hi_Δ, q^(1−k) lo_Δ, "
          "N0_Δ). For ρ > 0, q^(1−k) grows like N^(2ρ(k−1)) and the rule's e_c understates it: flag. A fresh mask "
          "at step t adds (m_t − m_0) ⊙ x / q, the noise channels' term, not covered."),
    _step("feature_reduce_step", "feature_reduce", "Attn",
          f"{_STEP_INPUT}; executed as kf Σ_(i ∈ K) x_i (Ops.sumFin) at init and at step t, K ∈ [c_K, C_K] N^size "
          "summed coordinates, kf² ∈ [k_lo, k_hi] N^(2κ).",
          "Per channel exponent e_c + size + κ (the aligned sum's gain), upper: |Σ_i Δ_i|^k ≤ K^(k−1) Σ_i |Δ_i|^k "
          "(Hölder), so E dmom_k(Δout) ≤ k_hi^(k/2) C_K^k hi_Δ. Lower only under a declared coherent change "
          "(E dmom_k(Σ_i Δ_i) ≥ c₀ K^k E dmom_k(Δ)): lo = c₀ k_lo^(k/2) c_K^k lo_Δ; else none."),
    _step("position_reduce_step", "position_reduce", "Attn",
          f"{_STEP_INPUT}; executed as kf Σ_(p ∈ K) x_p over K ∈ [c_K, C_K] N^size positions at init and at step t, "
          "kf² ∈ [k_lo, k_hi] N^(2κ).",
          "Per channel exponent e_c + size + κ (the aligned sum's gain), upper: |Σ_p Δ_p|^k ≤ K^(k−1) Σ_p |Δ_p|^k "
          "(Hölder), so E dmom_k(Δout) ≤ k_hi^(k/2) C_K^k hi_Δ. Lower only under a declared coherent change "
          "(E dmom_k(Σ_p Δ_p) ≥ c₀ K^k E dmom_k(Δ)): lo = c₀ k_lo^(k/2) c_K^k lo_Δ; else none."),
    _step("feature_softmax_step", "feature_softmax", "Attn",
          f"Softmax over n ∈ [c_n, C_n] N^size slots at init and at step t; {_SOFTMAX_CHANGE}.",
          f"Per channel exponent e_c − size (BLOCK_SOFTMAX_DERIVATIVE, v = the change); {_SOFTMAX_BOUND}, so "
          "hi = 2^(k−1)(1 + e^(2M)) e^(2kM) hi_Δ / c_n^k. The rule's O(1) requirement bounds a moment, not the "
          "a.s. range: the range hypothesis is separate."),
    _step("softmax_step", "softmax", "Attn",
          f"Ops.causalSoftmaxRow over each row's K visible keys at init and at step t, K ∈ [c_n, C_n] N^keys for "
          f"every row (n = K); {_SOFTMAX_CHANGE}.",
          f"Per channel exponent e_c − keys (SOFTMAX_DERIVATIVE, v = the change); {_SOFTMAX_BOUND}, so "
          "hi = 2^(k−1)(1 + e^(2M)) e^(2kM) hi_Δ / c_n^k. Causal rows with fewer than c_n N^keys keys are not "
          "covered."),
    _step("sinkhorn_step", "sinkhorn", "Attn",
          "Ops.sinkhorn, T fixed rounds, over n ∈ [c_n, C_n] N^size rows, of logits Z (init) and Z + Δ (step t), "
          "every entry of P ≤ κ²/n at both and along the segment (e.g. from |Z| ≤ H a.s. and eps > 0); "
          "Δ's change certificate of order k, every channel ≤ 0 (the rule requires it).",
          "Per channel exponent e_c − size (SINKHORN_STEP_DERIVATIVE, v = the change), upper: each normalisation "
          "step has relative-change l2 gain ≤ √(2(1 + κ²)), so at k = 2 E ms(ΔP) ≤ κ⁴ (2(1 + κ²))^(2T) hi_Δ / "
          "c_n²; find the order-k constant C(κ, T, k) with E dmom_k(ΔP) ≤ C hi_Δ / c_n^k."),
    _step("delta_rule_step", "delta_rule", "Attn",
          "The executed delta-rule scan (o = Σ_s β_s v_s (q · Φ(t, s+1) k_s), Φ the transition products of the "
          "decay α and, with erasure, of β, k) at init and at step t; order-k change certificates of q, k, v, β and "
          f"the decay; {_ORDER4}; with erasure β‖k‖² ≤ 2 at both (the transition contracts); memory = the "
          "effective memory's exponent.",
          "Per channel exponent the max of: DELTA_RULE_UNROLL with one of q, k, v, β replaced by its change (key_sum "
          "= size_q aligned or size_q/2 independent, memory_sum the aligned or uncorrelated term of "
          "DELTA_RULE_READOUT_MOMENT by the activation alignment); q + key_sum + memory_sum + Δdecay + the state "
          "(DELTA_RULE_STATE_BOUND, write = β + k + v); with erasure the two transition paths through Δk and Δβ. "
          "Upper only: the change telescopes into these first-order terms plus products of two or more changes, "
          "which the rule omits and which must be shown dominated (state their constants); C = the number of "
          "terms^(k−1) times the per-term constants."),
    _step("linear_step_outer", "linear", "StepAligned",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); the node's order 2 "
          "and needs 4; live parameter p of update exponent μ; Ops.linear by kf with init weights W0 fresh against "
          "x0 (rows L²-orthogonal, independent of x0, constants C) at init and W0 + U at step t; U of size "
          "od·n_in with a.e.-measurable entries, any law and any dependence on x0 and W0, its fourth moment "
          "declared (E dmom_4(U) ≤ C4 N^(4μ)); the rule's update gain g (from the declared structure) one term "
          "with f ≤ g; beyond CΔ.N0: od > 0, n_in ≤ b N^f, kf² ≤ kHi N^(2κ), ms(x0)² integrable with "
          "E ms(x0)² ≤ K (E ms(x0))² (kurtosis). For two-sided: g = f (the aligned gain), U_il = δ_i x0_l for a "
          "random δ (SGD's outer product, or t steps on the same input), n_in ≥ a N^f, kf² ≥ kLo N^(2κ), a "
          "normalised or bounded input (ms(x0) ≥ bx E ms(x0) a.s.), E ms(U) ≥ sLo N^(2μ), the input's change "
          "certificate unchanged.",
          "Upper, any U (row Cauchy–Schwarz: ms(Δy) ≤ kf² n_in² ms(x0) ms(U); then E[ms(x0) ms(U)] ≤ "
          "√(E ms(x0)²) √(E ms(U)²), E ms(U)² ≤ E dmom_4(U)): the rule's shared channel μ + g + κ + ξ with "
          "hi = kHi b² √(K C4) hi_x beyond max(N0_x, CΔ.N0), loose by N^(2(g − f)) when g > f. Two-sided for "
          "the outer product (Cauchy–Schwarz an equality): lo = kLo a² bx sLo lo_x.",
          "aligned_update_action_identity_holds", pre="Pre.linearStepOuter",
          params=("(C : Pre.LinearConsts)", "(CΔ : Pre.OuterConsts)", "(two : Bool)"),
          proved_by="AbsInt.linear_step_aligned_kindSound"),
    _step("linear_step_unchanged_input", "linear", "StepLinear",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); the node's order "
          "and needs 2; Ops.linear by kf with init weights W0 fresh against x0 (rows L²-orthogonal, independent of "
          "x0, constants C) at init and W0 + U at step t. Independence model: U's rows L²-orthogonal of second "
          "moment u², independent of x0 (a gradient update correlates with x0; this models only an update "
          "independent of the input it acts on). Precondition, not derived from the update declaration (whose "
          "moment bound is not used): beyond CΔ.N0, fan-in in [a, b] N^f, u² ∈ [sLo, sHi] N^(2μ) with μ the "
          "node's update exponent, kf² ∈ [kLo, kHi] N^(2κ); the rule's update gain g (from the declared "
          "structure) has f ≤ 2g.",
          "The change kf U x0 has E ms = kf² u² n_in E ms(x0) exactly (exponent μ + f/2 + κ + ξ); the rule's "
          "shared channel μ + g + κ + ξ bounds it from above: hi = b sHi kHi hi_x beyond max(N0_x, CΔ.N0), loose "
          "by N^(g − f/2) in scale when 2g > f. Two-sided (lo = a sLo kLo lo_x) only for the independent "
          "structure (2g = f).", "independent_update_action_identity_holds",
          pre="Pre.linearStepUpdate", params=("(C CΔ : Pre.LinearConsts)", "(two : Bool)"),
          proved_by="AbsInt.linear_step_kindSound"),
    _step("linear_step_independent_update", "linear grouped", "Linear",
          "The linear change rule's part 0 (the update acting on the init input, U x0), the update's gains "
          "independent: U independent of x0, row entries orthogonal of second moment in [a, b] N^(2μ); fan-in in "
          "[c_f, C_f] N^f, k² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent μ + f/2 + ξ + κ, exact: [k_lo a c_f lo_x, k_hi b C_f hi_x].",
          "independent_update_action_identity_holds"),
    _step("linear_step_aligned_update", "linear grouped", "Linear",
          "Part 0 (U x0), the update's gain fan_in: x_s = μ + ξ_s, ‖μ‖² ≥ ρ₀ n, ξ_s iid mean zero, E‖ξ_s‖² ≤ n; "
          "x0 = μ + ξ_0 independent; U = η Σ_(s≤t) g_s x_sᵀ with |E[(g_s)_i (g_r)_i]| ≥ γ₀ E (g_s)_i².",
          "Exponent μ + f + ξ + κ: c η² t² n² E‖g‖²/m ≤ E‖U x0‖²/m ≤ C η² t² n² E‖g‖²/m; find c, C (from ρ₀, "
          "γ₀).",
          "aligned_update_action_identity_holds linear_zero_init_grown_identity_holds"),
    _step("linear_step_init_on_change", "linear grouped", "Linear",
          "Part 1 (the init weights on the input's change, W0 Δx): W0 iid N(0, s²), Δx = b + e with b of any "
          "dependence on W0 and e ⫫ W0, order 4 + δ on Δx.",
          "Upper, exponent σ + max(f/2, f − fan_out/2 + share) + dx + κ (m = fan-in, p = fan-out, W0 = s Z): on "
          "E = {|Z u|² ≤ 64 (m + p) |u|² ∀u}, E[1_E ms(kf W0 Δx)] ≤ 128 kf² s² (m + m²/p) E ms(b) + 2 kf² s² m "
          "E ms(e); off it √P(Eᶜ) √E[ms(kf W0 Δx)²] (Cauchy–Schwarz), P(Eᶜ) ≤ (9 e^(−8))^(m+p).",
          "propagation_split_bound propagation_split_tight transpose_reuse_spectral_holds"),
    _step("linear_step_cross", "linear grouped", "Linear",
          "Part 2 (the update on the input's change, U Δx), aligned or rank one: E‖U‖_op⁴ ≤ M⁴ μ_N⁴ (mn)², "
          "E ms(Δx)² ≤ K_Δ (E ms Δx)²; fan-in in [c_f, C_f] N^f, k² ≤ k_hi N^(2κ).",
          "Exponent grown + f + dx + κ, upper: E ms(U Δx) ≤ (n/m) √(E‖U‖_op⁴ E ms(Δx)²), hi = k_hi M² √K_Δ hi_Δ C_f."),
    _step("linear_step_cross_nonaligned", "linear grouped", "Linear",
          "Part 2 (U Δx), the update's gains independent / flat / sign: U, Δx built by the same steps, U entries of "
          "second moment μ², ms(Δx) = δ².",
          "Find declared hypotheses giving E ms(U Δx) ≤ C μ² n δ² and show them necessary."),
    _step("linear_step_sum", "linear grouped", "Linear",
          "The linear change Δy = U x0 + W0 Δx + U Δx (the rule's acting parts 0, 1, 2), with part certificates "
          "(e_p; hi_p, lo_p) at order 2.",
          "Upper: hi = 3 Σ_p hi_p. Lower: lo_dom/4 beyond the width where every other part's hi_p N^(2e_p) ≤ "
          "lo_dom N^(2e_dom)/4 (a unique dominant exponent, L² Minkowski), or c₀ lo given a declared cross-Gram "
          "c₀ D ≼ G of the parts; otherwise UNKNOWN."),
    _step("bias_step", "bias score_bias add offset", "Add",
          "ADD_BOUND [dx, μ]: changes Δx, U_b (add: Δa, Δb); for the lower bound a declared E⟨Δx, U_b⟩ ≥ "
          "−(1−c₀) √(E‖Δx‖² E‖U_b‖²) or a unique dominant exponent.",
          "Upper 2(hi_Δx + hi_U); lower c₀ lo_dom, or lo_dom/4 beyond the width where the other's hi N^(2e) ≤ "
          "lo_dom N^(2e_dom)/4.", "add_bound_identity_holds"),
    _step("mul_step", "mul contract attend mix route pool hyper_residual", "Misc",
          f"MUL_DELTA (da + b, a + db, da + db), order 4 on Δa, Δb, a0, b0 ({_ORDER4}).",
          "Upper: each term E ms(Δa ⊙ b0) ≤ M_Δa² M_b² N^(2(da+β)) (Cauchy–Schwarz per entry), hi = 3 Σ. Lower: "
          "lo_dom/4 beyond the width where every other term's hi N^(2e) ≤ lo_dom N^(2e_dom)/4, or c₀ lo given a "
          "declared cross-Gram c₀ D ≼ G of the terms; otherwise UNKNOWN.",
          "mul_delta_identity_holds"),
    _step("gain_step", "gain", "Misc",
          "GAIN_DELTA (σ + dx, μ + x, grown + dx): w0 deterministic with w0² ≤ w_hi N^(2σ), order 4 on U_w, x0, Δx "
          "(E[(1/n) Σ v_i⁴] ≤ M_v⁴ N^(4 e_v)).",
          "Upper: 3(w_hi hi_Δx + M_U² M_x² + M_U² M_Δx²).", "gain_delta_identity_holds"),
    _step("lerp_step", "lerp", "Misc",
          "LERP_DELTA (7 terms), order 4 on U_w, a, b, Δa, Δb (E[(1/n) Σ v_i⁴] ≤ M_v⁴ N^(4 e_v)).",
          "Upper: 7 Σ of the terms.", "lerp_delta_identity_holds"),
    _step("shortconv_step", "shortconv", "Attn",
          "The short convolution's change: U_taps on the init window, the init taps on the window's change, and "
          "U_taps on the window's change (3 acting parts), K fixed, order 4 on U_taps, x0, Δx.",
          "Upper: 3K Σ (Cauchy–Schwarz over the taps).", "shortconv_window_identity_holds"),
    _step("norm_step_upper", "norm", "Misc",
          "saturate(gain + dx − x, gain) ∪ μ: lower-tail witness P(ms(x) < θ E ms x) ≤ δ(θ), U_g of order 2, eps "
          "dominated (eps ≤ lo_x N^(2ξ)/2), g² ≤ g_hi N^(2γ).",
          "Upper: E ms(Δout) ≤ 2 g_hi min(4, 4 E ms(Δx)/(θ lo_x N^(2ξ)) + 4 δ(θ)) + 2 hi_U, exponent "
          "max(γ + min(dx − ξ, 0), μ)."),
    _step("norm_step_lower", "norm", "Misc",
          "Δx with non-radial fraction ‖Δ_⊥‖² ≥ θ ‖Δx‖², ms(Δx) ≤ ε² a, ε ≤ 1/2, ms(x) ∈ [a, b].",
          "Lower, exponent γ + dx − ξ: ms(N(x + Δx) − N(x)) ≥ c(θ) ms(Δx)/ms(x); find c(θ) > 0."),
    _step("softmax_param_step_upper", "depth_read pool sink_softmax", "Attn",
          "Logit change with an order-4 ‖Δl‖_∞ moment, per-source certificates.",
          "Upper: ‖Δp‖₁ ≤ 2 ‖Δl‖_∞, so ms(Σ_s Δp_s v_s) ≤ ‖Δp‖₁² max_s ms(v_s); exponent dl − sources + "
          "max(source)."),
    _step("softmax_param_step_lower", "depth_read pool sink_softmax", "Attn",
          "Logits of range ≤ 2M, ‖δ‖_∞ ≤ 1, p-variance of δ ≥ θ ‖δ‖²/K, value Gram c₀ I ≼ G ≼ C₀ I.",
          "Lower: ‖Σ_j (softmax(z + δ) − p)_j v_j‖²/d ≥ c(M, θ, c₀) ‖δ‖²/K²; find c(M, θ, c₀) > 0."),
    _step("residual_step_aligned_depth", "residual", "Misc",
          "Depth coherence aligned (over_depth = depth), per-block change certificates uniform in l, f² ≤ f_hi "
          "N^(2κ), L blocks.",
          "Upper: E ms(Σ_l f Δb_l) ≤ f_hi L Σ_l hi_Δb, exponent κ + depth + dbranch."),
    _step("residual_step_independent_depth", "residual", "Misc",
          "Depth coherence independent (over_depth = depth/2), declared |E⟨Δb_l, Δb_l'⟩| ≤ ε_ll' with "
          "Σ_(l≠l') ε ≤ C L, f² ≤ f_hi N^(2κ), L ≤ C_L N^depth.",
          "Exponent κ + depth/2 + dbranch, upper hi = f_hi (1 + C) C_L hi; without the declaration UNKNOWN; "
          "deriving the declaration from the update structure is open."),
)

OBLIGATIONS: tuple[Obligation, ...] = INIT + STEP
_BY_ID = {o.id: o for o in OBLIGATIONS}
_REF = re.compile(r"\{(hyp|concl):(\w+)\}")


def _expand(text: str) -> str:
    """``text`` with each ``{hyp:<id>}`` / ``{concl:<id>}`` replaced by that obligation's (expanded) field."""
    return _REF.sub(lambda m: _expand(getattr(_BY_ID[m.group(2)], m.group(1))), text)


def _stated(o: Obligation) -> bool:
    """Whether ``o.pre`` is defined (`def <name>`) in its `Pre/<module>.lean`."""
    path = ABSINT / "Pre" / f"{o.module}.lean"
    name = re.escape(o.pre.removeprefix("Pre."))
    return path.exists() and re.search(rf"^def (?:Pre\.)?{name}\b", path.read_text(encoding="utf-8"), re.M) is not None


# preconditions stated in Lean; only their obligations are generated
STATED = frozenset(o.pre for o in OBLIGATIONS if _stated(o))


def _pre_imports(module: str) -> set[str]:
    """The precondition modules `module` imports, transitively (a generated file imports only the minimal set)."""
    path = ABSINT.parent.parent / (module.replace(".", "/") + ".lean")
    direct = set(re.findall(r"^import (TensorEngine\.AbsInt\.Pre\.\S+)", path.read_text(encoding="utf-8"), re.M))
    return direct | {d for m in direct for d in _pre_imports(m)}


def _lean(stage: str) -> str:
    obligations = [o for o in OBLIGATIONS if o.stage == stage and o.pre in STATED]
    modules = {f"TensorEngine.AbsInt.Pre.{o.module}" for o in obligations}
    imports = sorted(modules - {d for m in modules for d in _pre_imports(m)})
    header = textwrap.fill(f"GENERATED by `python -m tensor_engine.claims.obligations --write` from "
                           f"tensor_engine/claims/obligations.py ({stage} stage). Do not edit: change the obligation "
                           f"and regenerate (`tests/test_absint_obligations.py` checks freshness). {CONVENTIONS}",
                           116, initial_indent="/- ", subsequent_indent="   ")
    return "\n".join([header + " -/", *(f"import {m}" for m in imports), "", "namespace TensorEngine.AbsInt", "",
                      *(o.lean() for o in obligations), "end TensorEngine.AbsInt", ""])


def _stated_lean() -> str:
    """Each kind's declared stated assumptions (`Primitive.assumes`), by name: what `AbsInt.Node.stated` reads."""
    from ..primitives import PRIMITIVES
    rows = [f"({json.dumps(kind)}, [{', '.join(json.dumps(a.name) for a in p.assumes)}])"
            for kind, p in sorted(PRIMITIVES.items()) if p.assumes]
    header = textwrap.fill("GENERATED by `python -m tensor_engine.claims.obligations --write` from the primitives' "
                           "declared assumptions (`Primitive.assumes`, by `Stated.name`). Do not edit: change the "
                           "primitive and regenerate (`tests/test_absint_obligations.py` checks freshness).",
                           116, initial_indent="/- ", subsequent_indent="   ")
    return "\n".join([header + " -/", "namespace TensorEngine.AbsInt", "",
                      "/-- The stated assumptions each kind's primitive declares (a kind not listed declares none). -/",
                      "def statedTable : List (String × List String) :=",
                      *(("  [" if i == 0 else "   ") + row + ("]" if i == len(rows) - 1 else ",")
                        for i, row in enumerate(rows)), "",
                      "/-- The stated assumptions kind `kind`'s rules rest on. -/",
                      "def statedOf (kind : String) : List String := (statedTable.lookup kind).getD []", "",
                      "end TensorEngine.AbsInt", ""])


def generated_files() -> dict[Path, str]:
    """Obligations.lean, ObligationsStep.lean and Stated.lean."""
    return {ABSINT / "Obligations.lean": _lean("init"), ABSINT / "ObligationsStep.lean": _lean("step"),
            ABSINT / "Stated.lean": _stated_lean()}


_RULE_CLAIM = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")


def _formula(term) -> str:
    out = ""
    for name, coef in term:
        size = abs(coef)
        part = name if size == 1 else f"{size.numerator}{name}" if size.denominator == 1 else \
            f"{name}/{size.denominator}" if size.numerator == 1 else f"{size.numerator}{name}/{size.denominator}"
        out += (f" {'−' if coef < 0 else '+'} " if out else ("−" if coef < 0 else "")) + part
    return out or "0"


def _rule_claims(text: str) -> list[str]:
    from . import CLAIMS
    return list(dict.fromkeys(n for n in _RULE_CLAIM.findall(text) if n.lower() in CLAIMS))


def _claim_lines(names: list[str]) -> list[str]:
    """Each rule claim with its exponent formula (the max over its terms) and statement."""
    from . import CLAIMS
    lines = []
    for name in names:
        claim = CLAIMS[name.lower()]
        terms = [_formula(t) for t in claim.terms]
        formula = terms[0] if len(terms) == 1 else f"max({', '.join(terms)})"
        lines.append(f"- {name} = {formula}. {claim.statement}")
    return lines


def _related_lines(o: Obligation, shown: list[str]) -> list[str]:
    """Each related theorem with its claim's statement (a reference to it when ``shown`` among the rule claims)."""
    from . import CLAIMS
    lines = []
    for theorem in o.related:
        name = next((c for c in sorted(CLAIMS, key=len, reverse=True) if theorem.startswith(c + "_")), None)
        text = "" if name is None else f" (of {name.upper()}, above)" if name.upper() in shown else \
            f": {CLAIMS[name].statement}"
        lines.append(f"- {theorem}{text}")
    return lines


def queue() -> str:
    """The open obligations, one self-contained block each (the gpt-6-pro / Codex queue)."""
    blocks = [f"# Open AbsInt obligations\n\nConventions. {CONVENTIONS}"]
    for o in OBLIGATIONS:
        if o.proved_by is not None:
            continue
        block = [f"## {o.id} ({o.stage}; kinds {', '.join(o.kinds)})", "", f"Hypotheses. {o.hypotheses}", "",
                 f"Conclusion. {o.conclusion}"]
        if o.pre in STATED:
            block += ["", f"Lean precondition: `{o.pre}` (`formal/TensorEngine/AbsInt/Pre/{o.module}.lean`)."]
        shown = _rule_claims(o.hypotheses + " " + o.conclusion)
        if shown:
            block += ["", "Rule claims (exponent formula, statement):", *_claim_lines(shown)]
        if related := _related_lines(o, shown):
            block += ["", "Related proved claims (not a proof of this obligation):", *related]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the generated files that changed")
    ap.add_argument("--queue", type=Path, help="write the open obligations to this file")
    args = ap.parse_args()
    for path, text in generated_files().items():
        if not args.write:
            print(f"-- {path}\n{text}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")
    if args.queue:
        args.queue.write_text(queue(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
