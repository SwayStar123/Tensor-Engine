"""The per-kind soundness obligations of the abstract interpreter (task 70): for each primitive kind and precondition,
the transfer of the kind's generated rule is locally sound (`AbsInt.KindSound`, init; `StepKindSound`, t steps).

`python -m tensor_engine.claims.obligations --write` writes `formal/TensorEngine/AbsInt/Obligations.lean` (one
`obl_<id>` per init obligation whose precondition is stated in Lean, `STATED`) and `ObligationsStep.lean` (the step
ones). `--queue <file>` writes the open obligations, each self-contained. A proved obligation is a claim of area AbsInt (`absint.py`), proved in `Proofs/AbsInt.lean`."""
from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path

ABSINT = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "AbsInt"

CONVENTIONS = ("Ray N ≥ 1. A certificate (e; lo, hi, N0) is `AbsInt.Holds`: lo N^(2e) ≤ q(N) ≤ hi N^(2e) for N ≥ N0, "
               "q(N) = E ms(X_N), ms(v) = Σ_j v_j² / dim; upper only: lo = none. Input x has (ξ; lo_x, hi_x, N0_x). "
               "A size of exponent f lies in [c_f, C_f] N^f, a scalar s of exponent σ has s² in [a, b] N^(2σ). The "
               "exponent is the generated rule's (`Rules/Gen.lean`) in the branch named; N0 is the inputs' max unless "
               "stated. Step: θ_t = θ_0 + U, U declares its moment order and cross-parameter covariances; the step "
               "certificate is for E ms(X^t − X^0); \"order 4\" bounds E[(1/n) Σ_i v_i⁴] ≤ M_v⁴ N^(4 e_v).")


@dataclass(frozen=True)
class Obligation:
    """``pre``: the precondition's Lean name, applied to the binders ``params``; ``module``: its file `Pre/<module>`;
    ``math``: hypotheses (the precondition) and conclusion (the transfer bound with explicit constants);
    ``proved_by``: the theorem proving ``obl_<id>``; ``existing``: proved theorems giving its mathematics."""
    id: str
    kinds: tuple[str, ...]
    stage: str
    pre: str
    module: str
    math: str
    proved_by: str | None = None
    existing: tuple[str, ...] = ()
    params: tuple[str, ...] = ()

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


def _o(stage: str, id: str, kinds: str, module: str, math: str, existing: str = "", pre: str | None = None,
       params: tuple[str, ...] = (), proved_by: str | None = None) -> Obligation:
    return Obligation(id, tuple(kinds.split()), stage, pre or f"Pre.{_camel(id)}", module, math, proved_by,
                      tuple(existing.split()), params)


def _init(*args, **kwargs) -> Obligation:
    return _o("init", *args, **kwargs)


def _step(*args, **kwargs) -> Obligation:
    return _o("step", *args, **kwargs)


_LINEAR = ("(C : Pre.LinearConsts)",)
_SCALE = ("(kf : ℝ → ℝ)", "(cHi cLo N0 : ℝ)")

INIT: tuple[Obligation, ...] = (
    _init("act_relu_symmetric", "act", "Act",
          "x entries symmetric (x_i ~ −x_i), any scale; Ops.relu. Exponent ξ (ACT_RELU_FORWARD), exact: "
          "(ξ; lo_x/2, hi_x/2).", "relu_second_moment_of_symmetric act_relu_forward_identity_holds"),
    _init("act_gaussian_input", "act", "Act",
          "fn with a Gaussian moment witness w (E φ(Z)² ≤ hi_w v, and m(V) v ≤ E φ(Z)² for v ≤ V where the rule "
          "requires a bounded input); every input entry N(0, v_N); the witness's executed op entrywise. Exponent ξ: "
          "(ξ; m(hi_x) lo_x, hi_w hi_x, N0_x).",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds",
          pre="Pre.gaussianInputAct", params=("{fn : String}", "(w : Pre.ActMoments fn)"),
          proved_by="AbsInt.act_kindSound"),
    _init("act_smooth_gaussian", "act", "Act",
          "fn ∈ {tanh, silu, gelu}; given G, x_i ~ N(0, V_i), V_i ≤ B a.s. (tanh), E[(1/n) Σ V_i] = E ms(x); regime "
          "ξ ≤ 0. Exponent ξ (ACT_BOUNDED_FORWARD), two-sided: silu/gelu (ξ; lo_x/4, hi_x/2), tanh "
          "(ξ; lo_x/(1+3B), hi_x).",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds"),
    _init("act_other_symmetric", "act", "Act",
          "fn ∈ {gelu_tanh, hardswish, relu6, sin, identity}, conditionally Gaussian as act_smooth_gaussian (relu6, "
          "sin: V_i ≤ B a.s.), regime ξ ≤ 0. Exponent ξ, two-sided: gelu_tanh, hardswish (ξ; lo_x/4, hi_x/2); relu6 "
          "(ξ; lo_x(1 − B/12)/2, hi_x/2), B < 12; sin (ξ; lo_x(1 − e^(−2B))/(2B), hi_x); identity exact."),
    _init("act_saturating", "act", "Act",
          "fn ∈ {sigmoid, softplus, sqrt_softplus, hardsigmoid, bounded_decay}, symmetric entries, E ms(x) ≤ hi_x "
          "(ξ ≤ 0). Exponent 0, N0 = 1: sigmoid, hardsigmoid [1/8, 1]; softplus [(log 2)²/2, 2 hi_x + 2 (log 2)²]; "
          "sqrt_softplus [(log 2)/2, √hi_x + log 2]; bounded_decay [e^(2 g_min), 1].",
          "act_sigmoid_forward_identity_holds act_softplus_forward_identity_holds "
          "act_hardsigmoid_forward_identity_holds bounded_decay_forward_identity_holds"),
    _init("add_orthogonal", "add", "Add",
          "Ops.biasAdd of a, b with E⟨a, b⟩ = 0. Exponent max(α, β), two-sided: lo the dominant part's (either at a "
          "tie), hi = hi_a + hi_b.", "add_forward_identity_holds"),
    _init("add_dominant", "add", "Add",
          "Ops.biasAdd of two inputs of the output's size, measurable entries, any joint law. Exponent max(α, β) "
          "(ADD_FORWARD): hi = 2(hi_a + hi_b); when b's exponent ≤ a's componentwise and hi_b < lo_a, lo = "
          "(√lo_a − √hi_b)² (L² Minkowski), else lo = none.", "add_bound_identity_holds",
          pre="Pre.addDominant", proved_by="AbsInt.add_kindSound"),
    _init("attend_coherent", "attend", "Attn",
          "Weights p a softmax of init scores, values v_k sharing an input with the scores (provenance "
          "coherent_averages: the rule reads the average coherently, effective count aligned); per-position value "
          "certificates. Exponent ATTEND_MEAN_PLUS_NOISE (coherent), upper only: hi = max_k hi_(v_k) (convexity).",
          "attend_coherent_bound_identity_holds"),
    _init("attend_independent", "attend", "Attn",
          "Weights and values structurally independent (no shared input: the independent branch), weights a "
          "probability vector, values with a mean-plus-noise certificate. Exponent ATTEND_MEAN_PLUS_NOISE "
          "(valueIndependence), two-sided with the claim's constants and N0 the inputs' max.",
          "attend_mean_plus_noise_identity_holds attend_noise_lower_identity_holds"),
    _init("bias_random_init", "bias score_bias", "Add",
          "b iid mean zero, second moment in [a, b] N^(2σ), independent of x; Ops.biasAdd (score_bias: the table "
          "entry at a fixed index). Exponent max(ξ, σ), exact: lo = lo_x or a (dominant part), hi = hi_x + b.",
          "add_forward_identity_of_indep"),
    _init("bias_zero_init", "bias score_bias", "Add",
          "b ≡ 0 at init (σ absent: the rule reads grown). Exponent max(ξ, grown): (lo_x, hi_x) when ξ ≥ grown, "
          "else upper only, hi = hi_x."),
    _init("offset_centered", "offset", "Add",
          "Ops.offsetBy a constant c (exponent 0), E x_i = 0 (or c E x_i ≥ 0). Exponent max(ξ, 0), two-sided: lo the "
          "dominant part's, hi = hi_x + c².", "add_forward_identity_holds"),
    _init("concat_parts", "concat", "Misc",
          "Any law; part sizes in [c_i, C_i] N^(s_i), total in [c_t, C_t] N^t, t = max s_i; Ops.concat2 nested. "
          "Exponent max_i(e_i + (s_i − t)/2), two-sided: lo = c_i lo_i / C_t (argmax part), hi = Σ_i C_i hi_i / c_t.",
          "concat_forward_identity_holds"),
    _init("contract_isotropic_bounded", "contract", "Attn",
          "Product space input × W_q × W_k; given the input, query second-moment matrix sa² I, key trace d sb²; a.s. "
          "sa² ∈ [c_a, C_a] N^(2α), sb² ∈ [c_b, C_b] N^(2β); d ∈ [c_d, C_d] N^size, factor² ∈ [k_lo, k_hi] N^(2κ). "
          "Exponent α + β + size/2 + κ (CONTRACT_INIT_FORWARD): [k_lo c_d c_a c_b, k_hi C_d C_a C_b].",
          "contract_init_forward_identity_holds"),
    _init("contract_gaussian_moment", "contract", "Attn",
          "q = W_q x, k = W_k x' with fresh iid N(0, s²) projections; E ms certificates and a joint witness "
          "E[ms(x) ms(x')] ∈ [k₋, k₊] E ms(x) E ms(x'). Exponent α + β + size/2 + κ: the constants of "
          "contract_isotropic_bounded with sa², sb² replaced by s² E ms, times k₋ (lower), k₊ (upper).",
          "contract_init_forward_gaussian contract_init_forward_identity_holds"),
    _init("contract_self_diagonal", "contract", "Attn",
          "sameInputs; coordinates with E x_c² = s², independent with kurtosis κ for the lower bound. Exponent "
          "α + β + size + κ (CONTRACT_SELF_DIAGONAL): the diagonal entry has E S_qq² ∈ [(f d s²)², (f d s²)² (1 + "
          "(κ − 1)/d)]; under ms over the T×T scores, upper only.",
          "contract_self_diagonal_identity_holds contract_self_lower_identity_holds"),
    _init("contract_coherent", "contract", "Attn",
          "initCoherent, not sameInputs: shared projection W (iid N(0, s²)), E‖x‖² = E‖x'‖² = n, E⟨x, x'⟩ = ρn, "
          "ρ ∈ [ρ₀, 1]. Exponent α + β + size + κ: c (f d s² n)² ≤ E S² ≤ C (f d s² n)² (1 + 1/(ρ₀² d)), c, C from ρ₀ "
          "and K = E[‖x‖²‖x'‖²]/n² (O2)."),
    _init("delta_rule_coherent", "delta_rule", "Attn",
          "q, k, v projections of shared per-position inputs (coherent average: memory_sum term 0); β constant. "
          "Exponent DELTA_RULE_UNROLL with memory_sum = memory (Cauchy–Schwarz over positions), upper only: "
          "hi = T Σ_s hi of the per-position term.",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds"),
    _init("delta_rule_independent", "delta_rule", "Attn",
          "Structurally independent operands (memory_sum term 1): read weights a_s pairwise uncorrelated in L² and "
          "values independent of them. Exponent DELTA_RULE_UNROLL with memory_sum = memory/2, exact: "
          "E o² = Σ_s E a_s² E v_s².",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds"),
    _init("depth_push_append", "depth_push", "Misc",
          "Pushed entry's exponent ≤ the stack's (the rule requires it), L entries; concatenation along entries. "
          "Exponent ξ_stack: lo = lo_stack L/(L+1), hi = max(hi_stack, hi_entry).", "concat_forward_identity_holds"),
    _init("depth_stack_identity", "depth_stack", "Shape",
          "One input, no pretrained part, executed as the identity, the input's size. Exponent ξ, the input's "
          "certificate.", pre="Pre.identityExec", proved_by="AbsInt.identity_kindSound"),
    _init("depth_read_uniform", "depth_read", "Misc",
          "σ absent (zero pseudo-query: weights exactly 1/m), sources pairwise uncorrelated, n stack sources plus "
          "one partial, m = n + 1. Exponent max(x − sources/2, p − sources) (DEPTHMIX_MEAN), exact: "
          "q = (n E ms(stack) + E ms(p))/m².", "depthmix_uniform_weights_identity_holds depthmix_mean_identity_holds"),
    _init("depth_read_convex", "depth_read", "Misc",
          "coherentAverage or a random pseudo-query; per-source certificates. Exponent x, upper only: "
          "hi = max_s hi_s.", "depthmix_convex_bound_identity_holds"),
    _init("dropout_independent_mask", "dropout", "Misc",
          "Mask independent of x, keep probability q, r² = (1−q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ). Exponent max(ξ, ξ + ρ), "
          "exact: E ms = (1 + r²) E ms(x); lo = lo_x max(1, ρ_lo [ρ ≥ 0]), hi = hi_x (1 + ρ_hi).",
          "dropout_forward_identity_holds"),
    _init("expand_copies", "expand", "Misc",
          "Ops.expandCopies, any law. Exponent ξ, exact: (lo_x, hi_x).", "expand_forward_identity_holds"),
    _init("feature_reduce_orthogonal", "feature_reduce", "Attn",
          "Not initCoherent; summed coordinates pairwise orthogonal with equal second moments, K ∈ [c_K, C_K] N^size, "
          "factor k; Ops.sumFin. Exponent ξ + size/2 + κ, exact: [k_lo c_K lo_x, k_hi C_K hi_x].",
          "sum_of_mean_plus_noise_identity_holds"),
    _init("feature_reduce_coherent", "feature_reduce", "Attn",
          "initCoherent: x_i = m + ξ_i, ξ pairwise uncorrelated, m² ≥ ρ₀ E x_i². Exponent ξ + size + κ: "
          "[k_lo c_K² ρ₀ lo_x, k_hi (C_K² + C_K) hi_x].", "sum_of_mean_plus_noise_identity_holds"),
    _init("position_reduce_orthogonal", "position_reduce", "Attn",
          "Stated INDEPENDENT_POSITIONS: positions pairwise orthogonal at init. Exponent ξ + size/2 + κ, constants "
          "of feature_reduce_orthogonal, conditional on the stated assumption.",
          "sum_of_mean_plus_noise_identity_holds"),
    _init("feature_softmax_gaussian", "feature_softmax", "Attn",
          "Given G, logits over n ∈ [c_n, C_n] N^size slots jointly Gaussian, each variance ≤ v a.s. Exponent −size, "
          "two-sided: lo = 1/C_n², hi = e^(8v)/c_n² (Σ e^(z_j) ≥ n e^(z̄), then E e^(2(z_j − z̄)) ≤ e^(8v))."),
    _init("softmax_gaussian_scores", "softmax", "Attn",
          "Plain softmax (mask none), logits as feature_softmax_gaussian over K ∈ [c_K, C_K] N^keys keys; "
          "Ops.softmaxRow. Exponent −keys, two-sided: lo = 1/C_K², hi = e^(8v)/c_K²."),
    _init("softmax_attention_scores", "softmax", "Attn",
          "Scores s_j = τ n^(−1/2) ⟨W_q x, W_k x_j⟩, fresh iid N(0, 1/D) projections, ‖x‖², ‖x_j‖² ∈ [D/2, 2D]; "
          "Ops.causalSoftmaxRow. Exponent −keys: 1/K ≤ E Σ_j p_j² ≤ C(τ)/K for n ≥ n₀ (O4)."),
    _init("sink_softmax_bounded_sink", "sink_softmax", "Attn",
          "Sink logit deterministic, |b| ≤ B; scores as softmax_gaussian_scores. Exponent −keys, two-sided: "
          "lo = 1/(C_K + 1)², hi = e^(8v + 2B)/c_K².", "sink_softmax_normalisation_identity_holds"),
    _init("sinkhorn_fixed_size", "sinkhorn", "Attn",
          "Copy axis n fixed (exponent 0), E ms(logits) ≤ hi_x, 4 e^(8H) eps ≤ 1 with H = √(2 n² hi_x); "
          "Ops.sinkhorn. Exponent 0: [(1/2)(4 e^(8H) n)^(−2), 1].", "sinkhorn_executed_identity_holds"),
    _init("sinkhorn_growing", "sinkhorn", "Attn",
          "n ∈ [c_n, C_n] N^size, iid N(0, v) logits, eps = 0, r rounds. Exponent −size: c(v)/n² ≤ E ms(P) ≤ C(v)/n² "
          "for n ≥ n₀ and every r, or the true order (O5)."),
    _init("gain_bounded", "gain", "Misc",
          "Deterministic gain, w_i² ∈ [lo_w, hi_w] N^(2σ); Ops.gainMul. Exponent σ + ξ: [lo_w lo_x, hi_w hi_x].",
          "gain_forward_identity_holds"),
    _init("scale_constant", "scale", "Shape",
          "Ops.scaleBy by kf N with kf² ∈ [cLo, cHi] N^(2κ) beyond N0 (cLo > 0), the input's size. Exponent κ + ξ: "
          "(κ + ξ; cLo lo_x, cHi hi_x, max(N0_x, N0)).", "gain_forward_identity_holds",
          pre="Pre.scale", params=_SCALE, proved_by="AbsInt.scale_kindSound"),
    _init("lerp_orthogonal", "lerp", "Misc",
          "Deterministic w ∈ [w₋, w₊] (σ = 0), E⟨a, b⟩ = 0; Ops.lerpMix. Exponent max(α, σ + β, σ + α), exact: "
          "E ms = (1−w)² E ms(a) + w² E ms(b); lo = min((1−w₊)² lo_a, w₋² lo_b) (dominant part), "
          "hi = 3(hi_a + w₊²(hi_a + hi_b)).", "lerp_forward_identity_holds"),
    _init("linear_fresh_gaussian", "linear", "Linear",
          "Ops.linear by kf with rows orthogonal in L² of second moment s², independent of x; σ present, not "
          "initCoherent; beyond C.N0: fan-in in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ). "
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, C.N0)).",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.linear_init_kindSound"),
    _init("grouped_fresh_gaussian", "grouped", "Linear",
          "As linear_fresh_gaussian, per member (a batched input reads x[g]). The same certificate.",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.grouped_init_kindSound"),
    _init("linear_lookup", "linear", "Linear",
          "selects: x = e_J one-hot, J independent of W. Exponent σ + κ (LINEAR_LOOKUP), exact: [k_lo a, k_hi b]; the "
          "input's certificate is not its E ms.", "linear_lookup_identity_holds"),
    _init("linear_zero_init", "linear", "Linear",
          "σ absent: W ≡ 0 at init. Rule LINEAR_ZERO_INIT_GROWN (grown + gain + x + factor); q ≡ 0: upper only, "
          "hi = 0.", "linear_zero_init_grown_identity_holds"),
    _init("linear_coherent", "linear", "Linear",
          "initCoherent: E iid N(0, 1/n) (V × n), J uniform, h = E_J + r with r independent of E, E‖r‖² = ρ² n, "
          "x = h/rms(h), Y = (k E x)_J. Exponent σ + f + ξ + κ (LINEAR_INIT_COHERENT) for the own-row entry: "
          "c(ρ) k² n ≤ E Y² ≤ C(ρ) k² n for n ≥ n₀ (O6).", "linear_init_coherent_identity_holds"),
    _init("hyper_residual_upper", "hyper_residual", "Misc",
          "Nonnegative mixings with column sums ≤ 1, writes and branches arbitrary; the rule requires defect + depth "
          "≤ 0. Exponent stream, upper: ‖X_L − Y_L‖² ≤ n L s² Σ_l ‖c_l‖² ‖b_l‖² plus the transport of Y_L.",
          "hyper_depth_sum_coherent_identity_holds column_substochastic_transport_identity_holds "
          "hyper_depth_bound_identity_holds"),
    _init("hyper_residual_lower", "hyper_residual", "Misc",
          "X_0 = x 1ᵀ, X_(l+1) = X_l M_l + s c_l b_lᵀ, M_l the executed Sinkhorn (eps > 0, r rounds) of logits with "
          "|Z| ≤ H, column defects δ with δL ≤ 1, writes orthogonal to the transported stream. Lower half of exponent "
          "stream: ‖X_L‖_F² ≥ c(H, n) ‖X_0‖_F² (O7)."),
    _init("keymask_visible", "keymask", "Attn",
          "Any law. Exponent ξ, exact on the visible entries (ms over the visible set; masked entries are −inf).",
          "keymask_restriction_identity_holds"),
    _init("mix_orthogonal", "mix", "Misc",
          "Not initCoherent; terms u_i = w_i x_i pairwise orthogonal, E u_i² ∈ [lo_wx, hi_wx] N^(2(ω+ξ)). Exponent "
          "size/2 + ω + ξ + κ, exact: [k_lo c_K lo_wx, k_hi C_K hi_wx].", "weighted_sum_orthogonal_identity_holds"),
    _init("mix_coherent", "mix", "Misc",
          "initCoherent, any law. Exponent size + ω + ξ + κ, upper only: hi = k_hi C_K² hi_wx.",
          "weighted_sum_coherent_identity_holds"),
    _init("mul_independent", "mul", "Misc",
          "a ⫫ b, per-entry second moments equal within each tensor; Ops.mulElem. Exponent α + β, exact: "
          "[lo_a lo_b, hi_a hi_b].", "mul_forward_identity_holds"),
    _init("mul_conditional", "mul", "Misc",
          "Given G, a_i ⫫ b_i, E[a_i²|G] = A, E[b_i²|G] = B, k₋ E A E B ≤ E[AB] ≤ k₊ E A E B (GLU: G = σ(u), k₋ = 1, "
          "k₊ = E‖u‖⁴/(E‖u‖²)²). Exponent α + β: [k₋ lo_a lo_b, k₊ hi_a hi_b]."),
    _init("norm_eps_dominated", "norm", "Misc",
          "Gain g_i² ∈ [g_lo, g_hi] N^(2γ), E ms(x)² ≤ K_x (E ms x)², eps ≤ lo_x N^(2ξ)/2 beyond N0 (stated norm eps "
          "dominance); l2: D ∈ [c_D, C_D] N^size. Exponent γ (rms) or γ − size/2 (l2): rms [g_lo/(8K_x), g_hi], l2 "
          "[g_lo/(8 K_x C_D), g_hi/c_D]; N0 = max(N0_x, ⌈(2 eps/lo_x)^(1/(2ξ))⌉) for ξ > 0, N0_x for ξ = 0 and "
          "eps ≤ lo_x/2, none for ξ < 0 and eps > 0.",
          "rms_norm_output_identity_holds rms_norm_output_lower_identity_holds l2_norm_output_identity_holds "
          "l2_norm_output_lower_identity_holds"),
    _init("pool_fixed_block", "pool", "Attn",
          "Block size r fixed, softmax weights over r with logit range ≤ 2M, values with an E ms certificate. "
          "Exponent ξ (size 0): [lo_x e^(−2M)/r, hi_x].", "convex_mean_plus_noise_identity_holds"),
    _init("reshape_bijection", "reshape", "Shape",
          "One input, no pretrained part, Ops.reindex by a bijection of the entries. Exponent ξ, the input's "
          "certificate.", "reshape_forward_identity_holds", pre="Pre.reshapeExec",
          proved_by="AbsInt.reshape_kindSound"),
    _init("reshape_slice", "reshape", "Shape",
          "Injective slice m ≤ n, Ops.reindex. Exponent ξ: exact under equal per-entry second moments, else upper "
          "only, hi = (n/m) hi_x."),
    _init("residual_orthogonal", "residual", "Misc",
          "x + f b with E⟨x, b⟩ = 0 (the branch ends in a fresh mean-zero matrix independent of x); the rule requires "
          "κ + depth/2 + β ≤ stream; branch certificates uniform over the L blocks. Exponent stream: one add "
          "[lo_x, hi_x + f_hi hi_b], stack [lo_x0, hi_x0 + f_hi C_L hi_b].",
          "residual_forward_identity_holds residual_stream_filtration_identity_holds "
          "residual_claims_last_matrix_identity_holds"),
    _init("residual_depth_tied", "residual", "Misc",
          "depthTied, the rule requires κ + depth + β ≤ stream, any law. Exponent stream, upper (Cauchy–Schwarz over "
          "blocks): hi = 2 hi_x0 + 2 f_hi C_L² hi_b."),
    _init("residual_normalized", "residual", "Misc",
          "nGPT: step c ∈ [0, c₊], c₊ < 1 deterministic, E⟨x, b⟩ = 0, E ms(h)² ≤ K_h (E ms h)², eps ≤ (1−c₊)² lo_x/2; "
          "Ops.normResidual. Exponent 0: [(1/2)(4 K_h)^(−1), 1].", "normalized_residual_forward_identity_holds"),
    _init("rope_rotation", "rope", "Attn",
          "Ops.rope, any law. Exponent ξ, exact per position.", "rope_rotation_identity_holds"),
    _init("route_conditional", "route", "Attn",
          "Given (input, router), selected members' outputs conditionally orthogonal with conditional ms in "
          "[lo_y, hi_y] N^(2v); normalize: selected scores in [s₋, s₊], s₊/s₋ ≤ R a.s.; k ∈ [c_k, C_k] N^top. "
          "Exponent scale + weight + top/2 + value (normalize: κ − top/2 + v): [c_scale lo_y/C_k, "
          "C_scale R² hi_y/c_k].", "route_forward_identity_holds route_normalizer_identity_holds"),
    _init("shortconv_random_taps", "shortconv", "Attn",
          "σ present: taps orthogonal, second moment in [a, b] N^(2σ), independent of the window; K fixed, zero "
          "padding. Exponent σ + ξ: [a lo_x, b K hi_x]. σ absent: upper only, hi = 0.",
          "shortconv_window_identity_holds"),
    _init("spatial_pool_fixed", "spatial_pool", "Misc",
          "Fixed window count k. Average: entries in a window orthogonal or nonnegatively correlated, [lo_x/k, hi_x]; "
          "max: symmetric entries, [lo_x/2, k hi_x]. Exponent ξ."),
    _init("spatial_transform_fixed", "spatial_transform", "Misc",
          "Padding fraction π < 1, nearest resize, per-entry moments equal. Exponent max(ξ, 0 [insertsConstant]): "
          "[(1−π) lo_x, hi_x + π c²]."),
    _init("stop_gradient_identity", "stop_gradient", "Shape",
          "One input, no pretrained part, executed as the identity, the input's size. Exponent ξ, the input's "
          "certificate.", pre="Pre.identityExec", proved_by="AbsInt.identity_kindSound"),
    _init("stream_identity", "stream", "Shape",
          "One input, no pretrained part, executed as the identity, the input's size. Exponent ξ, the input's "
          "certificate.", pre="Pre.identityExec", proved_by="AbsInt.identity_kindSound"),
    _init("unfold_gather", "unfold", "Misc",
          "Fixed window w, padding fraction pad, per-entry moments equal. Exponent ξ: [(1 − pad) lo_x, hi_x]."),
    _init("zero_exact", "zero", "Misc",
          "Executed as the zero tensor. The rule gives [x]; q ≡ 0: upper only, hi = 0."),
)

STEP: tuple[Obligation, ...] = (
    _step("identity_step", "stream stop_gradient spatial_pool", "StepShape",
          "One input with step certificate (init c_x; change of order k with constants (hi_Δ, lo_Δ, N0_Δ)), the "
          "node's order k, executed as the identity at init and at step t. Change exponents per channel the input's "
          "(rule change 0): (hi_Δ, lo_Δ when two-sided, N0_Δ); init as identity_exec.",
          pre="Pre.identityStep", proved_by="AbsInt.identity_stepKindSound"),
    _step("reshape_step", "reshape", "StepShape",
          "As identity_step, executed as Ops.reindex by a bijection at init and at step t (rule RESHAPE_FORWARD of the "
          "change). The input's change constants.", pre="Pre.reshapeStep", proved_by="AbsInt.reshape_stepKindSound"),
    _step("scale_step", "scale", "StepShape",
          "As identity_step, executed as Ops.scaleBy by a deterministic kf N at init and at step t, kf² ∈ [cLo, cHi] "
          "N^(2κ) beyond N0 (cLo > 0). Channels shifted by κ (GAIN_FORWARD of the change); E dmom_k exactly |kf|^k "
          "times the input's: (cHi^(k/2) hi_Δ, cLo^(k/2) lo_Δ when two-sided, max(N0_Δ, N0)).",
          pre="Pre.scaleStep", params=_SCALE, proved_by="AbsInt.scale_stepKindSound"),
    _step("linear_step_independent_update", "linear grouped", "Linear",
          "linearDelta part 0, updateGains independent: U independent of x0, row entries orthogonal of second "
          "moment in [a, b] N^(2μ). Exponent μ + f/2 + ξ + κ, exact: [k_lo a c_f lo_x, k_hi b C_f hi_x].",
          "independent_update_action_identity_holds"),
    _step("linear_step_aligned_update", "linear grouped", "Linear",
          "Part 0, gain fan_in: x_s = μ + ξ_s, ‖μ‖² ≥ ρ₀ n, ξ_s iid mean zero, E‖ξ_s‖² ≤ n; x0 = μ + ξ_0 independent; "
          "U = η Σ_(s≤t) g_s x_sᵀ with |E[(g_s)_i (g_r)_i]| ≥ γ₀ E (g_s)_i². Exponent μ + f + ξ + κ: "
          "c η² t² n² E‖g‖²/m ≤ E‖U x0‖²/m ≤ C η² t² n² E‖g‖²/m (O8).",
          "aligned_update_action_identity_holds linear_zero_init_grown_identity_holds"),
    _step("linear_step_init_on_change", "linear grouped", "Linear",
          "Part 1: W0 iid N(0, s²), Δx = b + e with b of any dependence on W0 and e ⫫ W0, order 4 + δ on Δx. Upper, "
          "exponent σ + max(f/2, f − fan_out/2 + share) + dx + κ: the propagation_split bound on its event E, and "
          "√P(Eᶜ) √E[ms(W0 Δx)²] off it, P(Eᶜ) ≤ (9 e^(−8))^(m+p).",
          "propagation_split_bound propagation_split_tight transpose_reuse_spectral_holds"),
    _step("linear_step_cross", "linear grouped", "Linear",
          "Part 2, aligned or rank one: E‖U‖_op⁴ ≤ M⁴ μ_N⁴ (mn)², E ms(Δx)² ≤ K_Δ (E ms Δx)². Exponent "
          "grown + f + dx + κ, upper: E ms(U Δx) ≤ (n/m) √(E‖U‖_op⁴ E ms(Δx)²), hi = k_hi M² √K_Δ hi_Δ C_f."),
    _step("linear_step_cross_nonaligned", "linear grouped", "Linear",
          "Part 2, gains independent / flat / sign: U, Δx built by the same steps, U entries of second moment μ², "
          "ms(Δx) = δ². Find declared hypotheses giving E ms(U Δx) ≤ C μ² n δ² and show them necessary (O9)."),
    _step("linear_step_sum", "linear grouped", "Linear",
          "The acting cat of the parts, with part certificates. Upper: hi = 3 Σ hi_part. Lower: lo_dom/4 beyond the "
          "add_dominant threshold, or c₀ lo given a declared cross-Gram c₀ D ≼ G; otherwise UNKNOWN."),
    _step("bias_step", "bias score_bias add offset", "Add",
          "ADD_BOUND [dx, μ]: changes Δx, U_b (add: Δa, Δb); for the lower bound a declared E⟨Δx, U_b⟩ ≥ "
          "−(1−c₀) √(E‖Δx‖² E‖U_b‖²) or a unique dominant exponent. Upper 2(hi_Δx + hi_U); lower c₀ lo_dom or "
          "lo_dom/4 beyond the dominance threshold.", "add_bound_identity_holds"),
    _step("mul_step", "mul contract attend mix route pool hyper_residual", "Misc",
          "MUL_DELTA (da + b, a + db, da + db), order 4 on Δa, Δb, a0, b0. Upper: each term E ms(Δa ⊙ b0) ≤ "
          "M_Δa² M_b² N^(2(da+β)) (Cauchy–Schwarz per entry), hi = 3 Σ; lower as linear_step_sum.",
          "mul_delta_identity_holds"),
    _step("gain_step", "gain", "Misc",
          "GAIN_DELTA (σ + dx, μ + x, grown + dx): w0 deterministic, order 4 on U_w, x0, Δx. Upper: "
          "3(w_hi hi_Δx + M_U² M_x² + M_U² M_Δx²).", "gain_delta_identity_holds"),
    _step("lerp_step", "lerp", "Misc",
          "LERP_DELTA (7 terms), order 4 on U_w, a, b, Δa, Δb. Upper: 7 Σ of the terms.", "lerp_delta_identity_holds"),
    _step("shortconv_step", "shortconv", "Attn",
          "shortconvDelta (3 acting parts), K fixed, order 4 on U_taps, x0, Δx. Upper: 3K Σ (Cauchy–Schwarz over the "
          "taps).", "shortconv_window_identity_holds"),
    _step("norm_step_upper", "norm", "Misc",
          "saturate(gain + dx − x, gain) ∪ μ: lower-tail witness P(ms(x) < θ E ms x) ≤ δ(θ), U_g of order 2, eps "
          "dominated. Upper: E ms(Δout) ≤ 2 g_hi min(4, 4 E ms(Δx)/(θ lo_x N^(2ξ)) + 4 δ(θ)) + 2 hi_U, exponent "
          "max(γ + min(dx − ξ, 0), μ)."),
    _step("norm_step_lower", "norm", "Misc",
          "Δx with non-radial fraction ‖Δ_⊥‖² ≥ θ ‖Δx‖², ms(Δx) ≤ ε² a, ε ≤ 1/2, ms(x) ∈ [a, b]. Lower, exponent "
          "γ + dx − ξ: ms(N(x + Δx) − N(x)) ≥ c(θ) ms(Δx)/ms(x) (O10)."),
    _step("softmax_param_step_upper", "depth_read pool sink_softmax", "Attn",
          "Logit change with an order-4 ‖Δl‖_∞ moment, per-source certificates. Upper: ‖Δp‖₁ ≤ 2 ‖Δl‖_∞, so "
          "ms(Σ_s Δp_s v_s) ≤ ‖Δp‖₁² max_s ms(v_s); exponent dl − sources + max(source)."),
    _step("softmax_param_step_lower", "depth_read pool sink_softmax", "Attn",
          "Logits of range ≤ 2M, ‖δ‖_∞ ≤ 1, p-variance of δ ≥ θ ‖δ‖²/K, value Gram c₀ I ≼ G ≼ C₀ I. Lower: "
          "‖Σ_j (softmax(z + δ) − p)_j v_j‖²/d ≥ c(M, θ, c₀) ‖δ‖²/K² (O11)."),
    _step("residual_step_aligned_depth", "residual", "Misc",
          "depthHow aligned (over_depth = depth), per-block change certificates uniform in l. Upper: "
          "E ms(Σ_l f Δb_l) ≤ f_hi L Σ_l hi_Δb, exponent κ + depth + dbranch."),
    _step("residual_step_independent_depth", "residual", "Misc",
          "depthHow independent (over_depth = depth/2), declared |E⟨Δb_l, Δb_l'⟩| ≤ ε_ll' … with Σ_(l≠l') ε ≤ C L. "
          "Exponent κ + depth/2 + dbranch, upper hi = f_hi (1 + C) C_L hi; without the declaration UNKNOWN; deriving "
          "the declaration is O12."),
)

OBLIGATIONS: tuple[Obligation, ...] = INIT + STEP

# preconditions stated in Lean (`Pre/<module>.lean`); only these obligations are generated
STATED = frozenset({"Pre.freshGaussianLinear", "Pre.gaussianInputAct", "Pre.addDominant", "Pre.identityExec",
                    "Pre.reshapeExec", "Pre.scale", "Pre.identityStep", "Pre.reshapeStep",
                    "Pre.scaleStep"})


def _lean(stage: str) -> str:
    obligations = [o for o in OBLIGATIONS if o.stage == stage and o.pre in STATED]
    modules = sorted({o.module for o in obligations})
    imports = ([] if stage == "init" else ["TensorEngine.AbsInt.Step"]) + [f"TensorEngine.AbsInt.Pre.{m}"
                                                                          for m in modules]
    header = textwrap.fill(f"GENERATED by `python -m tensor_engine.claims.obligations --write` from "
                           f"tensor_engine/claims/obligations.py ({stage} stage). Do not edit: change the obligation "
                           f"and regenerate (`tests/test_absint_obligations.py` checks freshness). {CONVENTIONS}",
                           116, initial_indent="/- ", subsequent_indent="   ")
    return "\n".join([header + " -/", *(f"import {m}" for m in imports), "", "namespace TensorEngine.AbsInt", "",
                      *(o.lean() for o in obligations), "end TensorEngine.AbsInt", ""])


def generated_files() -> dict[Path, str]:
    """Obligations.lean and ObligationsStep.lean."""
    return {ABSINT / "Obligations.lean": _lean("init"), ABSINT / "ObligationsStep.lean": _lean("step")}


def queue() -> str:
    """The open obligations, each a self-contained statement under the conventions (the gpt-6-pro / Codex queue)."""
    lines = [CONVENTIONS, "", "| obligation | stage | kinds | Pre (stated in Lean?) | module | precondition and transfer "
             "bound | cites |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {o.id} | {o.stage} | {' '.join(o.kinds)} | `{o.pre}` ({'yes' if o.pre in STATED else 'no'}) | "
              f"`Pre/{o.module}.lean` | {o.math} | {' '.join(o.existing) or '-'} |"
              for o in OBLIGATIONS if o.proved_by is None]
    return "\n".join(lines) + "\n"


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
