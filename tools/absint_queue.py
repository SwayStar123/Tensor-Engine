"""The abstract interpreter's open per-kind obligations (task 70), in prose: the ones not stated in Lean
(`tensor_engine/claims/obligations.py` holds those, each proved). Each names the generated rule claims it bounds
(``rule``); the queue renders their exponent formulas from the claims, or the kind's rule expression from rulelang when
it names none; a conclusion states constants, and at most an instance of a rendered formula (tested: its claims are
the ones the kind's rule reads).

Each hypothesis reads the law and sources from its inputs' certificates; ``needs`` names the fact (`FACTS`) it rests on
that no certificate carries, empty when it is local (the node's own op, draws and constants, plus its inputs'
certificates). The test checks only that the labels agree with the hypotheses' wording (`FACT_PHRASES`: a local
hypothesis states no fact's phrase, a needing one its fact's), not that a conclusion follows. `python
tools/absint_queue.py <file>` writes the queue (the gpt-6-pro / Codex queue), one self-contained block each."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.obligations import CONVENTIONS, FACTS, STEP_INPUT
from tensor_engine.rulelang.lean import dispatch, expr

DIRECTION = {"init": "forward", "step": "delta"}


@dataclass(frozen=True)
class Open:
    """``hyp``: the precondition; ``concl``: the transfer bound's constants (its exponent is the rule's); ``rule``: the
    claims of the kinds' generated rule (forward at init, change at step) it bounds; ``related``: proved claims
    related to its mathematics, not a proof; ``needs``: a `FACTS` key, or empty when local."""
    id: str
    kinds: tuple[str, ...]
    stage: str
    hyp: str
    concl: str
    rule: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    needs: str = ""


def _open(stage: str, id: str, kinds: str, hyp: str, concl: str, rule: str = "", related: str = "",
          needs: str = "") -> Open:
    return Open(id, tuple(kinds.split()), stage, hyp, concl, tuple(rule.split()), tuple(related.split()), needs)


def _init(*args, **kwargs) -> Open:
    return _open("init", *args, **kwargs)


def _step(*args, **kwargs) -> Open:
    return _open("step", *args, **kwargs)


_GAUSSIAN_LOGITS = ("given G, the logits over n ∈ [c_n, C_n] N^size slots are jointly Gaussian with equal "
                    "conditional means (e.g. centred), each of conditional variance ≤ v a.s.")
_SOFTMAX_CHANGE = ("the logits z (init) and z + Δ (step t) have range max − min ≤ 2M a.s.; Δ has an order-k change "
                   "certificate whose every channel the rule requires ≤ 0 (the change O(1))")
_SOFTMAX_BOUND = ("upper only, along the segment z + sΔ every weight is ≤ e^(2M)/n, so Σ_j |Δp_j|^k ≤ 2^(k−1) "
                  "(1 + e^(2M)) (e^(2M)/n)^k Σ_j |Δ_j|^k (the Jacobian p_j(v_j − Σ_i p_i v_i), Jensen on the mean)")
# the activations whose input the act rule requires O(1) (`primitives/act.py`, `actBoundedFns` in Lean)
_BOUNDED_FNS = ", ".join(sorted(fn for fn, a in ACTIVATIONS.items() if a.scale == "bounded_input"))
_ORDER4 = "a change of a product needs order 2k of each changed factor (Hölder)"
_INIT4 = "the init certificate's effective m4 (M_x⁴ = its m4, or 3 T⁺ hi_x from its gmix)"

# the facts a precondition may need that no certificate carries
INIT: tuple[Open, ...] = (
    _init("act_other_symmetric", "act",
          "fn ∈ {gelu_tanh, hardswish, relu6, sin} (relu, silu, gelu, tanh and identity are proved in Lean); the "
          "input's gmix T (entry i ~ ∫ N(0, v) dρ_i(v), "
          "E x_i² = E_ρi v); regime ξ ≤ 0, so E_ρi v² ≤ T E_ρi v.",
          "Two-sided: gelu_tanh, hardswish (lo_x/4, hi_x/2); relu6 (lo_x(1 − T/12)/2, hi_x/2), T < 12 "
          "(E relu6(Z_v)² ≥ v/2 − v²/24); sin (lo_x(1 − T), hi_x), T < 1 (E sin(Z_v)² = (1 − e^(−2v))/2 ≥ v − v²)."),
    _init("act_saturating", "act",
          "fn ∈ {sigmoid, softplus, sqrt_softplus, hardsigmoid, bounded_decay}; the input's gmix T (symmetric "
          "entries), E ms(x) ≤ hi_x (ξ ≤ 0); bounded_decay is min(exp(g_min sigmoid(x)), 1 − 2^(−24)), g_min < 0.",
          "N0 = 1: sigmoid, hardsigmoid [1/8, 1]; softplus [(log 2)²/2, 2 hi_x + 2 (log 2)²]; sqrt_softplus "
          "[(log 2)/2, √hi_x + log 2]; bounded_decay [min(e^(g_min), 1 − 2^(−24))², 1].",
          "ACT_SIGMOID_FORWARD ACT_HARDSIGMOID_FORWARD ACT_SOFTPLUS_FORWARD BOUNDED_DECAY_FORWARD",
          "act_sigmoid_forward_identity_holds act_softplus_forward_identity_holds "
          "act_hardsigmoid_forward_identity_holds bounded_decay_forward_identity_holds"),
    _init("add_orthogonal", "add",
          "Ops.biasAdd of a, b with disjoint deps, one of them with a gmix (centred entries), so E⟨a, b⟩ = 0.",
          "Two-sided: hi = hi_a + hi_b; lo the lo of an operand whose scale is componentwise ≥ the other's "
          "(as `addLo`; either at equality); incomparable: no lo.", "ADD_FORWARD",
          "add_forward_identity_holds"),
    _init("attend_coherent", "attend",
          "The coherent branch (the rule reads the average coherently, effective count aligned): weights p_k ≥ 0, "
          "Σ_k p_k = 1 over K ≤ C_K keys (K fixed: keys of scale N^0), values v (K positions) with an init "
          "certificate (ξ; lo_v, hi_v), any joint law of weights and values.",
          "Upper only: hi = C_K hi_v (Jensen per entry, (Σ_k p_k v_k,i)² ≤ Σ_k p_k v_k,i² ≤ Σ_k v_k,i², so "
          "E ms(out) ≤ K E ms(v)). Not max_k hi_(v_k) (\"convexity\"): X, Y iid uniform on {0, √2} (E X² = 1), p "
          "the indicator of the larger, give E (pX + (1−p)Y)² = E max(X², Y²) = 3/2 > 1. For K growing the bound "
          "is N^keys above the rule's (Gaussian values under argmax weights grow like log K): not covered.",
          "ATTEND_MEAN_PLUS_NOISE", "attend_coherent_bound_identity_holds"),
    _init("attend_coherent_bounded", "attend",
          "The coherent branch, any K keys: weights p_k ≥ 0, Σ_k p_k = 1, any joint law of weights and values; "
          "every value entry v_k,i² ≤ B N^(2ξ) a.s.",
          "Upper only: hi = B ((Σ_k p_k v_k,i)² ≤ Σ_k p_k v_k,i² ≤ B N^(2ξ) pathwise).", "ATTEND_MEAN_PLUS_NOISE",
          "attend_coherent_bound_identity_holds depthmix_convex_bound_identity_holds", needs="as_bound"),
    _init("attend_independent", "attend",
          "Weights and values with disjoint deps (the independent branch), weights a probability vector, values "
          "mean-plus-noise (a common part plus noise uncorrelated across positions).",
          "Two-sided with the claim's constants and N0 the inputs' max.", "ATTEND_MEAN_PLUS_NOISE",
          "attend_mean_plus_noise_identity_holds attend_noise_lower_identity_holds", needs="cross_entry"),
    _init("bias_random_init", "bias score_bias",
          "b the node's own draw, fresh (absent from x's deps), iid mean zero, second moment in [s_lo, s_hi] "
          "N^(2σ); Ops.biasAdd (score_bias: the table entry at a fixed index).",
          "Exact: E ms = E ms(x) + E b²; hi = hi_x + s_hi; lo = lo_x if ξ ≥ σ componentwise, s_lo if σ ≥ ξ "
          "componentwise, lo_x + s_lo if ξ = σ; incomparable: no lo.", "ADD_FORWARD",
          "add_forward_identity_of_indep"),
    _init("bias_zero_init", "bias score_bias",
          "b ≡ 0 at init (σ absent: the rule reads grown).",
          "(lo_x, hi_x) when ξ ≥ grown, else upper only, hi = hi_x.", "ADD_FORWARD"),
    _init("offset_centered", "offset",
          "Ops.offsetBy a constant c ≠ 0 (of scale N^0); the input's gmix T (centred entries: E x_i = 0).",
          "Two-sided: E ms = E ms(x) + c²; hi = hi_x + c²; lo = lo_x if ξ ≥ 0 componentwise, c² if ξ ≤ 0 "
          "componentwise, lo_x + c² if ξ = 0; incomparable (e.g. ξ = (width 1, depth −1)): no lo.",
          "ADD_FORWARD", "add_forward_identity_holds"),
    _init("concat_parts", "concat",
          "Any law; part sizes in [c_i, C_i] N^(s_i), total in [c_t, C_t] N^t, t = max s_i; Ops.concat2 nested.",
          "hi = Σ_i C_i hi_i / c_t; lo = c_i lo_i / C_t for a part i whose term of CONCAT_FORWARD is "
          "componentwise ≥ every other part's (as `addLo`); incomparable: no lo.", "CONCAT_FORWARD",
          "concat_forward_identity_holds"),
    _init("contract_isotropic_bounded", "contract",
          "Product space input × W_q × W_k; given the input, query second-moment matrix sa² I, key trace d sb²; a.s. "
          "sa² ∈ [c_a, C_a] N^(2α), sb² ∈ [c_b, C_b] N^(2β); d ∈ [c_d, C_d] N^size, factor² ∈ [k_lo, k_hi] N^(2κ).",
          "[k_lo c_d c_a c_b, k_hi C_d C_a C_b].", "CONTRACT_INIT_FORWARD", "contract_init_forward_identity_holds",
          needs="as_bound"),
    _init("contract_gaussian_moment", "contract",
          "q = W_q x, k = W_k x' with fresh iid N(0, s²) projections of fan-ins n, n' (q, k each of a gmix, their "
          "deps overlapping through x, x'); given the inputs q, k have "
          "entry variances sa² = s² n ms(x), sb² = s² n' ms(x'); E ms certificates and a joint witness "
          "E[ms(x) ms(x')] ∈ [k₋, k₊] E ms(x) E ms(x'); c_q N^(2α) ≤ s² n E ms(x) ≤ C_q N^(2α), c_k N^(2β) ≤ "
          "s² n' E ms(x') ≤ C_k N^(2β); d ∈ [c_d, C_d] N^size, factor² ∈ [k_lo, k_hi] N^(2κ).",
          "[k₋ k_lo c_d c_q c_k, k₊ k_hi C_d C_q C_k].", "CONTRACT_INIT_FORWARD",
          "contract_init_forward_gaussian contract_init_forward_identity_holds", needs="correlated"),
    _init("contract_self_diagonal", "contract",
          "Both operands the same input x (contract(a, a)) over d coordinates, factor f; the input's effective m4 M "
          "(its m4, or 3 T⁺ hi_x from its gmix).",
          "The diagonal S_qq = f d ms(x_q) has E mean_q S_qq² ∈ [f² d² lo_x² N^(4ξ), f² d² M N^(4ξ)] ((E ms x)² ≤ "
          "E mean_q ms(x_q)² ≤ E dmom_4(x), Jensen within and across positions); under ms over the T×T scores, upper "
          "only: E ms(S) ≤ f² d² M N^(4ξ) (|S_qq'|² ≤ f² ‖x_q‖² ‖x_q'‖², so ms(S) ≤ f² d² ms(x)² ≤ f² d² "
          "dmom_4(x)).", "CONTRACT_SELF_DIAGONAL",
          "contract_self_diagonal_identity_holds contract_self_lower_identity_holds"),
    _init("contract_coherent", "contract",
          "Operands with a coherent init component, not the same input: their deps overlap through a shared "
          "projection W (iid N(0, s²)), E‖x‖² = E‖x'‖² = n, E⟨x, x'⟩ = ρn, ρ ∈ [ρ₀, 1].",
          "c (f d s² n)² ≤ E S² ≤ C (f d s² n)² (1 + 1/(ρ₀² d)), c, C from ρ₀ and K = E[‖x‖²‖x'‖²]/n²: find c and C.",
          "CONTRACT_SELF_DIAGONAL", needs="correlated"),
    _init("delta_rule_coherent", "delta_rule",
          "q, k, v projections of shared per-position inputs (deps overlapping; coherent average: the memory sum's "
          "aligned term); β constant; per-position certificates of the term.",
          "With memory_sum = memory (Cauchy–Schwarz over positions), upper only: hi = T Σ_s hi of the per-position "
          "term.", "DELTA_RULE_UNROLL",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds", needs="per_entry"),
    _init("delta_rule_independent", "delta_rule",
          "Operands with disjoint deps (the memory sum's uncorrelated term): read weights a_s pairwise uncorrelated "
          "in L² across positions s, values independent of them.",
          "With memory_sum = memory/2, exact: E o² = Σ_s E a_s² E v_s².", "DELTA_RULE_UNROLL",
          "delta_rule_unroll_identity_holds delta_rule_readout_moment_identity_holds", needs="cross_entry"),
    _init("depth_push_append", "depth_push",
          "The pushed entry within the stack's scale (the rule requires it), L entries; concatenation along entries.",
          "lo = lo_stack L/(L+1), hi = max(hi_stack, hi_entry).", related="concat_forward_identity_holds"),
    _init("depth_read_uniform", "depth_read",
          "σ absent (zero pseudo-query: weights exactly 1/m), sources (the stack's entries) pairwise uncorrelated, "
          "n stack sources plus one partial, m = n + 1.",
          "Exact: q = (n E ms(stack) + E ms(p))/m².", "DEPTHMIX_MEAN",
          "depthmix_uniform_weights_identity_holds depthmix_mean_identity_holds", needs="cross_entry"),
    _init("depth_read_convex", "depth_read",
          "A coherent average or a random pseudo-query: weights α_s ≥ 0, Σ_s α_s ≤ 1, any joint law of weights and "
          "sources; n ≤ C_n stack sources (depth of scale N^0) plus one partial p.",
          "Upper only: hi = C_n hi_stack + hi_p (Jensen per entry, |Σ_s α_s v_s|² ≤ Σ_s |v_s|², so E ms ≤ "
          "n E ms(stack) + E ms(p)); not max_s (weights that pick the larger source exceed it, e.g. E max(X², Y²) = "
          "3/2 for X, Y iid uniform on {0, √2}). For a growing depth the bound is N^depth above the rule's.",
          "DEPTHMIX_CONVEX_BOUND", "depthmix_convex_bound_identity_holds"),
    _init("depth_read_convex_bounded", "depth_read",
          "A coherent average or a random pseudo-query, any number of sources: weights α_s ≥ 0, Σ_s α_s ≤ 1, any "
          "joint law; every source entry's square ≤ B N^(2x) a.s.",
          "Upper only: hi = B (DEPTHMIX_CONVEX_BOUND pathwise).", "DEPTHMIX_CONVEX_BOUND",
          "depthmix_convex_bound_identity_holds", needs="as_bound"),
    _init("dropout_independent_mask", "dropout",
          "Mask the node's own draw (iid Bernoulli(q) entries), fresh (absent from x's deps), keep probability q, "
          "r² = (1−q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ).",
          "Exact: E ms = (1 + r²) E ms(x); lo = lo_x (1 + ρ_lo) for ρ = 0, lo_x ρ_lo for ρ > 0, lo_x for ρ < 0; "
          "hi = hi_x (1 + ρ_hi).", "DROPOUT_FORWARD", "dropout_forward_identity_holds", needs="own_draw"),
    _init("expand_copies", "expand",
          "Ops.expandCopies, any law.", "Exact: (lo_x, hi_x).", "EXPAND_FORWARD", "expand_forward_identity_holds"),
    _init("feature_reduce_orthogonal", "feature_reduce",
          "No coherent init component; summed coordinates pairwise orthogonal with equal second moments, "
          "K ∈ [c_K, C_K] N^size, factor k with k² ∈ [k_lo, k_hi] N^(2κ); Ops.sumFin.",
          "Exact: [k_lo c_K lo_x, k_hi C_K hi_x].", related="sum_of_mean_plus_noise_identity_holds",
          needs="cross_entry"),
    _init("feature_reduce_coherent", "feature_reduce",
          "Coherent init component: x_i = m + ξ_i, ξ pairwise uncorrelated, mean zero and uncorrelated with m, "
          "m² ≥ ρ₀ E x_i²; K ∈ [c_K, C_K] N^size, k² ∈ [k_lo, k_hi] N^(2κ).",
          "[k_lo c_K² ρ₀ lo_x, k_hi (C_K² + C_K) hi_x].", related="sum_of_mean_plus_noise_identity_holds",
          needs="cross_entry"),
    _init("feature_softmax_gaussian", "feature_softmax",
          f"Softmax over the slots; {_GAUSSIAN_LOGITS}",
          "Two-sided: lo = 1/C_n², hi = e^(8v)/c_n² (Σ e^(z_j) ≥ n e^(z̄), then E e^(2(z_j − z̄)) ≤ e^(8v)).",
          "BLOCK_SOFTMAX_WEIGHTS", needs="as_bound"),
    _init("softmax_gaussian_scores", "softmax",
          f"Plain softmax (mask none), Ops.softmaxRow over K = n keys; {_GAUSSIAN_LOGITS} (size = keys).",
          "Two-sided: lo = 1/C_n², hi = e^(8v)/c_n².", "SOFTMAX_UNIFORM_INIT", needs="as_bound"),
    _init("softmax_attention_scores", "softmax",
          "Scores s_j = τ n^(−1/2) ⟨W_q x, W_k x_j⟩, fresh iid N(0, 1/D) projections, ‖x‖², ‖x_j‖² ∈ [D/2, 2D] a.s.; "
          "Ops.causalSoftmaxRow.",
          "1/K ≤ E Σ_j p_j² ≤ C(τ)/K for n ≥ n₀; find C(τ) and n₀.", "SOFTMAX_UNIFORM_INIT", needs="as_bound"),
    _init("sink_softmax_bounded_sink", "sink_softmax",
          f"Sink logit deterministic, |b| ≤ B; {_GAUSSIAN_LOGITS} (n = K keys, size = keys); the key logits "
          "centred (conditional mean 0); ms over the K key weights (the sink's discarded).",
          "Two-sided: lo = (3/16) e^(−2B − 4√v)/C_n² (Σ_j p_j² ≥ (1 − p_sink)²/n, 1 − p_sink ≥ e^(−B − |z̄|)/2, "
          "Chebyshev on z̄), hi = e^(8v + 2B)/c_n².", "SINK_SOFTMAX_NORMALISATION",
          "sink_softmax_normalisation_identity_holds", needs="as_bound"),
    _init("sinkhorn_fixed_size", "sinkhorn",
          "Copy axis n fixed (of scale N^0), E ms(logits) ≤ hi_x, 4 e^(8H) eps ≤ 1 with H = √(2 n² hi_x); "
          "Ops.sinkhorn.",
          "[(1/2)(4 e^(8H) n)^(−2), 1].", "SINKHORN_EXECUTED", "sinkhorn_executed_identity_holds"),
    _init("sinkhorn_growing", "sinkhorn",
          "n ∈ [c_n, C_n] N^size, logits with iid N(0, v) entries (independent across entries), eps = 0, r rounds.",
          "Find c(v), C(v), n₀ with c(v)/n² ≤ E ms(P) ≤ C(v)/n² for n ≥ n₀ and every r, or the true order.",
          "SINKHORN_EXECUTED", needs="cross_entry"),
    _init("gain_bounded", "gain",
          "Deterministic gain, w_i² ∈ [lo_w, hi_w] N^(2σ); Ops.gainMul.",
          "[lo_w lo_x, hi_w hi_x].", "GAIN_FORWARD", "gain_forward_identity_holds"),
    _init("lerp_orthogonal", "lerp",
          "w the node's own draw, fresh (absent from a's and b's deps), entries iid mean zero with E w² = s² ∈ "
          "[s_lo, s_hi] N^(2σ) (the engine's w ~ N(0, s²)); a, b with disjoint deps, one of them with a gmix "
          "(centred entries), so E⟨a, b⟩ = 0; Ops.lerpMix (a + w (b − a)).",
          "Exact: E ms = (1 + s²) E ms(a) + s² E ms(b) (E w = 0, E (1 − w)² = 1 + s², E w (1 − w) = −s²): hi = "
          "(1 + s_hi) hi_a + s_hi hi_b; lo the lo of a term of LERP_FORWARD (lo_a for a, s_lo lo_b for σ + b, "
          "s_lo lo_a for σ + a) whose scale is componentwise ≥ the others' (as `addLo`); incomparable: no lo.",
          "LERP_FORWARD", "lerp_forward_identity_of_indep"),
    _init("grouped_batched_fresh_gaussian", "grouped",
          "A batched grouped op: member g reads its own slice x[g] (a block-diagonal matrix), the G slices of equal "
          "size and the members' outputs of equal size; each member's block Ops.linear by kf with Gaussian rows "
          "from the node's own draw p (W = s G, G's rows N(0, I)), fresh (p absent from x's deps); beyond N0_C: "
          "per-member fan-in in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ).",
          "Exact: E ms(y) = (1/G) Σ_g s² fan_in kf² E ms(x[g]) = s² fan_in kf² E ms(x), so (a sLo kLo lo_x, "
          "b sHi kHi hi_x, max(N0_x, N0_C)).", "LINEAR_INIT_FORWARD", "linear_init_forward_identity_holds"),
    _init("linear_lookup", "linear",
          "Executed as the lookup of row J of W (x = e_J one-hot, J the input index); W the node's own draw p, "
          "fresh (p absent from J's deps), entries of second moment in [a, b] N^(2σ), kf² ∈ [k_lo, k_hi] N^(2κ).",
          "Exact: [k_lo a, k_hi b]; the input's certificate is not its E ms.", "LINEAR_LOOKUP",
          "linear_lookup_identity_holds"),
    _init("linear_zero_init", "linear",
          "σ absent: W ≡ 0 at init.", "q ≡ 0: upper only, hi = 0.", "LINEAR_ZERO_INIT_GROWN",
          "linear_zero_init_grown_identity_holds"),
    _init("linear_coherent", "linear",
          "Coherent init component, the weight E already in its input's deps (not fresh): E iid N(0, 1/n) (V × n), "
          "J uniform, h = E_J + r with r independent of E, E‖r‖² = ρ² n, x = h/rms(h), Y = (k E x)_J.",
          "For the own-row entry: c(ρ) k² n ≤ E Y² ≤ C(ρ) k² n for n ≥ n₀; find c(ρ), C(ρ), n₀.",
          "LINEAR_INIT_COHERENT", "linear_init_coherent_identity_holds", needs="correlated"),
    _init("hyper_residual_upper", "hyper_residual",
          "Nonnegative mixings with column sums ≤ 1 a.s., writes and branches arbitrary; the rule's depth requirement "
          "holds (defect + depth ≤ 0).",
          "Upper: ‖X_L − Y_L‖² ≤ n L s² Σ_l ‖c_l‖² ‖b_l‖² plus the transport of Y_L.",
          related="hyper_depth_sum_coherent_identity_holds column_substochastic_transport_identity_holds "
                  "hyper_depth_bound_identity_holds", needs="as_bound"),
    _init("hyper_residual_lower", "hyper_residual",
          "X_0 = x 1ᵀ, X_(l+1) = X_l M_l + s c_l b_lᵀ, M_l the executed Sinkhorn (eps > 0, r rounds) of logits with "
          "|Z| ≤ H a.s., column defects δ with δL ≤ 1, writes orthogonal to the transported stream.",
          "Lower half: ‖X_L‖_F² ≥ c(H, n) ‖X_0‖_F²; find c(H, n) > 0.", needs="as_bound"),
    _init("keymask_visible", "keymask",
          "Any law.", "Exact on the visible entries (ms over the visible set; masked entries are −inf).",
          "KEYMASK_RESTRICTION", "keymask_restriction_identity_holds"),
    _init("mix_orthogonal", "mix",
          "No coherent init component; terms u_i = w_i x_i pairwise orthogonal, E u_i² ∈ [lo_wx, hi_wx] "
          "N^(2(ω+ξ)); K ∈ [c_K, C_K] N^size terms, k² ∈ [k_lo, k_hi] N^(2κ).",
          "Exact: [k_lo c_K lo_wx, k_hi C_K hi_wx].", "WEIGHTED_SUM_ORTHOGONAL",
          "weighted_sum_orthogonal_identity_holds", needs="cross_entry"),
    _init("mix_coherent", "mix",
          "Coherent init component (the weights' and values' deps overlap), any law; K ∈ [c_K, C_K] N^size terms "
          "u_i = w_i x_i with E u_i² ≤ hi_wx N^(2(ω+ξ)), k² ≤ k_hi N^(2κ).",
          "Upper only: hi = k_hi C_K² hi_wx.", "WEIGHTED_SUM_COHERENT", "weighted_sum_coherent_identity_holds",
          needs="correlated"),
    _init("mul_independent", "mul",
          "a, b with disjoint deps (a ⫫ b), per-entry second moments equal within each tensor; Ops.mulElem.",
          "Exact: [lo_a lo_b, hi_a hi_b].", "MUL_FORWARD", "mul_forward_identity_holds", needs="per_entry"),
    _init("mul_fourth_moment", "mul",
          "Ops.mulElem of a, b of one size, any joint law; both inputs' effective m4 M_a, M_b (each its m4, or "
          "3 T⁺ hi from its gmix).",
          "Upper only: hi = √(M_a M_b) (E a_i² b_i² ≤ √(E a_i⁴ E b_i⁴) per entry, then Cauchy–Schwarz over the "
          "entries).", "MUL_FORWARD"),
    _init("mul_conditional", "mul",
          "Given G, a_i ⫫ b_i, E[a_i²|G] = A, E[b_i²|G] = B, k₋ E A E B ≤ E[AB] ≤ k₊ E A E B (GLU: G = σ(u), k₋ = 1, "
          "k₊ = E‖u‖⁴/(E‖u‖²)²).",
          "[k₋ lo_a lo_b, k₊ hi_a hi_b].", "MUL_FORWARD", needs="correlated"),
    _init("norm_eps_dominated", "norm",
          "Gain g_i² ∈ [g_lo, g_hi] N^(2γ); the input's effective m4 M (its m4, or 3 T⁺ hi_x from its gmix) and "
          "lo_x: over the positions q, E mean_q ms(x_q)² ≤ E dmom_4(x) ≤ M N^(4ξ) (Jensen within a position), "
          "K_x = M/lo_x²; eps ≤ lo_x N^(2ξ)/2 beyond N0 (stated norm eps dominance); l2: D ∈ [c_D, C_D] N^size.",
          "rms [g_lo/(8K_x), g_hi], l2 [g_lo/(8 K_x C_D), g_hi/c_D]; N0 = max(N0_x, ⌈(2 eps/lo_x)^(1/(2ξ))⌉) for "
          "ξ > 0, N0_x for ξ = 0 and eps ≤ lo_x/2, none for ξ < 0 and eps > 0.", "RMS_NORM_OUTPUT L2_NORM_OUTPUT",
          "rms_norm_output_identity_holds rms_norm_output_lower_identity_holds l2_norm_output_identity_holds "
          "l2_norm_output_lower_identity_holds"),
    _init("pool_fixed_any", "pool",
          "Block size r fixed, n entries per window (n = r without overlap, 2r with), each value entry in at most "
          "n/r windows; weights "
          "p_j ≥ 0, Σ_j p_j = 1 per window, any joint law of weights and values (logits and values may share "
          "inputs).",
          "Upper only: hi = n hi_x (Jensen per entry, (Σ_j p_j x_j)² ≤ Σ_j x_j² summed over the about "
          "entries/r windows of stride r, each entry in at most n/r of them). Not "
          "hi_x (\"convexity\"): X, Y iid uniform on {0, √2} (E X² = 1), p the indicator of the larger, give "
          "E (pX + (1−p)Y)² = E max(X², Y²) = 3/2 > 1.", "CONVEX_MEAN_PLUS_NOISE"),
    _init("pool_fixed_block", "pool",
          "Block size r fixed, n = r entries per window (2r with overlap); weights a probability vector per window "
          "with deps disjoint from the values'; values m + ξ_j (common part m deterministic, ξ_j pairwise "
          "uncorrelated, mean zero, of equal second moment).",
          "Two-sided: E ms = m² + E Σ_j p_j² E ξ² ∈ [E ms(x)/n, E ms(x)] (1/n ≤ Σ_j p_j² ≤ 1): lo = lo_x/n, "
          "hi = hi_x.", "CONVEX_MEAN_PLUS_NOISE", "convex_mean_plus_noise_identity_holds", needs="cross_entry"),
    _init("reshape_slice", "reshape",
          "Injective slice m ≤ n, Ops.reindex; for the exact bound, per-entry second moments equal.",
          "Exact under equal per-entry second moments, else upper only, hi = (n/m) hi_x.", "RESHAPE_FORWARD",
          needs="per_entry"),
    _init("residual_orthogonal", "residual",
          "x + f b with E⟨x, b⟩ = 0 though b's deps overlap x's (the branch ends in a fresh mean-zero matrix "
          "independent of x and the branch input); the rule's "
          "depth requirement holds; branch certificates uniform over the L blocks, f² ≤ f_hi N^(2κ), "
          "L ≤ C_L N^depth.",
          "One add [lo_x, hi_x + f_hi hi_b], stack [lo_x0, hi_x0 + f_hi C_L hi_b].",
          related="residual_forward_identity_holds residual_stream_filtration_identity_holds "
                  "residual_claims_last_matrix_identity_holds", needs="correlated"),
    _init("residual_depth_tied", "residual",
          "Depth-tied branches, their certificates uniform over the L blocks; the rule's depth requirement holds; "
          "any law; f² ≤ f_hi N^(2κ), L ≤ C_L N^depth.",
          "Upper (Cauchy–Schwarz over blocks): hi = 2 hi_x0 + 2 f_hi C_L² hi_b.", needs="blocks"),
    _init("residual_normalized", "residual",
          "nGPT: step c ∈ [0, c₊], c₊ < 1 deterministic, E⟨x, b⟩ = 0 though b's deps overlap x's, E ms(h)² ≤ "
          "K_h (E ms h)² (K_h = (M_x^(1/4) + M_b^(1/4))⁴/lo_h², the inputs' effective m4 by Minkowski in L⁴, "
          "E ms(h) ≥ lo_h N^(2·) from that orthogonality), eps ≤ (1−c₊)² lo_x/2; Ops.normResidual.",
          "[(1/2)(4 K_h)^(−1), 1].", "NORMALIZED_RESIDUAL_FORWARD", "normalized_residual_forward_identity_holds",
          needs="correlated"),
    _init("rope_rotation", "rope",
          "Ops.rope, any law.", "Exact per position.", "ROPE_ROTATION", "rope_rotation_identity_holds"),
    _init("route_conditional", "route",
          "Given (input, router), selected members' outputs conditionally orthogonal with conditional ms in "
          "[lo_y, hi_y] N^(2v); normalize: selected scores in [s₋, s₊], s₊/s₋ ≤ R a.s.; k ∈ [c_k, C_k] N^top.",
          "[c_scale lo_y/C_k, C_scale R² hi_y/c_k].", "ROUTE_FORWARD ROUTE_NORMALIZER",
          "route_forward_identity_holds route_normalizer_identity_holds", needs="correlated"),
    _init("shortconv_random_taps", "shortconv",
          "σ present: taps the node's own draw, fresh (absent from the window's deps), iid mean zero, second "
          "moment in [a, b] N^(2σ); K fixed, zero padding. σ absent: taps ≡ 0.",
          "σ present: [a lo_x, b K hi_x]. σ absent: upper only, hi = 0.", "SHORTCONV_WINDOW",
          "shortconv_window_identity_holds"),
    _init("spatial_pool_fixed", "spatial_pool",
          "Fixed window count k. Average: entries in a window pairwise orthogonal or nonnegatively correlated; "
          "max: the input's gmix (symmetric entries).",
          "Average [lo_x/k, hi_x]; max [lo_x/2, k hi_x].", needs="cross_entry"),
    _init("spatial_transform_fixed", "spatial_transform",
          "Constant padding (a fraction 0 < π < 1 of the output, constant c) and nearest resizing that copies "
          "every input entry the same number of times, no cropping; any law.",
          "E ms = (1−π) E ms(x) + π c²: hi = hi_x + π c²; lo = (1−π) lo_x if ξ ≥ 0 componentwise or c = 0, "
          "π c² if ξ ≤ 0 componentwise and c ≠ 0; incomparable: no lo."),
    _init("unfold_gather", "unfold",
          "Fixed window w, padding fraction pad, per-entry moments equal.", "[(1 − pad) lo_x, hi_x].",
          needs="per_entry"),
    _init("zero_exact", "zero",
          "Executed as the zero tensor.", "The rule gives the input's; q ≡ 0: upper only, hi = 0."),
)

STEP: tuple[Open, ...] = (
    _step("stream_step", "stream",
          "A stream op (starts a residual stream through L ∈ [c_L, C_L] N^depth blocks; executed as the identity on "
          "its input x, the stream at a typical layer); the engine does not apply the op's own rule: it gives the "
          "op the stream's accumulated change S, the fixed point over the sweeps of the stream's update ops "
          "(residual), per propagated channel (prop, prop_grown; shared and local none); the residual ops' step "
          "certificates uniform over the L blocks.",
          "For every layer l ≤ L the unrolled stream x_l = x + Σ_(l'<l) f b_(l') has E dmom_k(x_l^t − x_l^0) ≤ "
          "hi_S (N^(k S_prop) + N^(k S_prop_grown)) beyond N0_S, upper only, with hi_S, N0_S from the residual "
          "ops' step certificates (the blocks' change bounds summed over the L blocks with the depth coherence). "
          "This is a bound on the unrolled stream's change, not the executed identity's (whose change is its "
          "input's, the op's rule).", needs="blocks"),
    _step("spatial_pool_step", "spatial_pool",
          f"{STEP_INPUT}; executed as average or max pooling over fixed windows of w entries at init and at step t, "
          "each input entry in at most m windows, output size (m/w) × input size (m = 1: non-overlapping); for the "
          "lower bound, a declared within-window non-cancellation (E Σ_win |mean_win Δ|^k ≥ c₀ E Σ_win mean_win "
          "|Δ|^k).",
          "Upper: average, |mean_win Δ|^k ≤ mean_win |Δ|^k (Jensen), so E dmom_k(Δout) ≤ hi_Δ; max, "
          "|max_win(x + Δ) − max_win x| ≤ max_win |Δ|, so E dmom_k(Δout) ≤ w hi_Δ. Lower (average) under the "
          "declared non-cancellation: lo = c₀ lo_Δ; else none.", needs="change_law"),
    _step("act_step", "act",
          f"{STEP_INPUT}; the activation fn executed entrywise at init and at step t; for fn ∈ {{{_BOUNDED_FNS}}} "
          "the rule requires every channel of the input change ≤ 0 (O(1)); bounded_decay is "
          "min(exp(g_min sigmoid(x)), 1 − 2^(−24)), g_min ≤ 0; for the lower bound, a declared derivative floor "
          "|φ(a) − φ(b)| ≥ ℓ|a − b| on the a.s. range of x^0, x^t.",
          "Upper (softplus, sqrt_softplus: ACT_SOFTPLUS_LIPSCHITZ; the others ACT_LIPSCHITZ): |φ(x + Δ) − φ(x)| ≤ "
          "c|Δ| entrywise with c = 1 (identity, relu, relu6, tanh, sin, softplus), 1/6 (hardsigmoid), 3/2 "
          "(hardswish, silu), 5/4 (gelu), |g_min|/4 (bounded_decay; 5/4 at the shipped g_min = −5), 7/4 "
          "(gelu_tanh), 1/4 (sigmoid), 1/2 (sqrt_softplus), so E dmom_k(Δout) ≤ c^k E dmom_k(Δ): (c^k hi_Δ, "
          "N0_Δ). Lower under the floor: lo = ℓ^k lo_Δ; else none (relu annihilates a change on its zero side).",
          "ACT_LIPSCHITZ ACT_SOFTPLUS_LIPSCHITZ", needs="as_bound"),
    _step("concat_step", "concat",
          "Parts i with order-k change certificates (e_(i,c); hi_i, lo_i), part sizes m_i ∈ [c_i, C_i] N^(s_i), total "
          "M ∈ [c_t, C_t] N^t, t = max s_i; Ops.concat2 nested at init and at step t; unchanged parts contribute "
          "nothing.",
          "Exactly E dmom_k(Δout) = Σ_i (m_i/M) E dmom_k(Δ_i). The rule (CONCAT_FORWARD of the changes) scales "
          "part i by N^(k(s_i − t)/2), while the exact weight is N^(s_i − t): equal for k = 2 or s_i = t, then "
          "(hi = Σ_i C_i hi_i/c_t, lo = c_i lo_i/C_t at the argmax part); for k > 2 and a part with s_i < t the "
          "rule's scale is below the exact one, so prove it for k = 2 or parts of total size and flag the rest.",
          "CONCAT_FORWARD"),
    _step("expand_step", "expand",
          f"{STEP_INPUT}; executed as Ops.expandCopies (K ≥ 1 copies of each entry) at init and at step t.",
          "Exact: the copies give E dmom_k(Δout) = E dmom_k(Δ), so (hi_Δ, lo_Δ, N0_Δ).", "EXPAND_FORWARD"),
    _step("keymask_step", "keymask",
          f"{STEP_INPUT}; the visible set V the same at init and at step t (a fixed window or causal mask, not a "
          "score-dependent top-k); masked entries −inf at both.",
          "Exact on V: dmom_k over the visible entries equals the input change's on V, so (hi_Δ, lo_Δ, N0_Δ) with "
          "ms over V as at init. A V that changes between init and step t (top-k selection) gives an infinite "
          "change on the symmetric difference: not covered.", "KEYMASK_RESTRICTION"),
    _step("rope_step", "rope",
          f"{STEP_INPUT}; executed as Ops.rope at the same positions at init and at step t (linear, a rotation of "
          "each feature pair).",
          "Δout = rope(Δ), each pair (a, b) rotated, and 2^(1−k/2)(a² + b²)^(k/2) ≤ |a|^k + |b|^k ≤ (a² + b²)^(k/2) "
          "for k ≥ 2, so E dmom_k(Δout) ∈ [2^(1−k/2), 2^(k/2−1)] E dmom_k(Δ): (2^(k/2−1) hi_Δ, 2^(1−k/2) lo_Δ, "
          "N0_Δ); exact at k = 2.", "ROPE_ROTATION"),
    _step("spatial_transform_step", "spatial_transform",
          f"{STEP_INPUT}; executed as constant padding (the same constant at init and at step t, a fraction π < 1 "
          "of the output) and nearest resizing that copies every input entry the same number of times, no "
          "cropping.",
          "The padded entries do not change, so exactly E dmom_k(Δout) = (1 − π) E dmom_k(Δ): (hi_Δ, (1 − π) lo_Δ, "
          "N0_Δ). Cropping a fraction: upper only, hi = hi_Δ/(1 − cropped) (the kept entries' sum is at most the "
          "whole's)."),
    _step("unfold_step", "unfold",
          f"{STEP_INPUT}; executed as the same fixed sliding-window gather (window w, zero padding a fraction pad "
          "of the output entries) at init and at step t; per-entry moments of the change equal.",
          "Each output entry is an input entry's change or a padding 0, so E dmom_k(Δout) ∈ [(1 − pad), 1] "
          "E dmom_k(Δ): (hi_Δ, (1 − pad) lo_Δ, N0_Δ).", needs="per_entry"),
    _step("zero_step", "zero",
          "Executed as the zero tensor at init and at step t.",
          "The rule gives no change in any channel; Δ ≡ 0, so E dmom_k(Δ) = 0 lies within every certificate with "
          "no channel (any hi ≥ 0, lo none)."),
    _step("depth_stack_step", "depth_stack",
          f"{STEP_INPUT}; executed as x.unsqueeze(2), the first entry of a depth stack read through uniform "
          "mixtures over its n ∈ [c_n, C_n] N^depth entries.",
          "The rule adds DEPTHMIX_UNIFORM_WEIGHTS (sources = depth) to the input's change: the change of the "
          "entry's share x/n in the uniform mixture a later depth_read reads, exactly E dmom_k(Δx/n) = n^(−k) "
          "E dmom_k(Δ): (hi_Δ/c_n^k, lo_Δ/C_n^k, N0_Δ). Mismatch: the executed tensor's change is Δx itself, so "
          "for depth > 0 the certificate is false as a bound on the executed tensor and sound only for consumers "
          "that read the share.", "DEPTHMIX_UNIFORM_WEIGHTS", needs="read_share"),
    _step("depth_push_step", "depth_push",
          "A depth stack with n ∈ [c_n, C_n] N^depth entries; the stack's change certificate (its share of the "
          "uniform mixture: (1/n) times the first entry's change) and the pushed entry's order-k change certificate "
          "(e_c; hi_e, lo_e), the n pushed entries' changes Δv_s each within it; executed as concatenation along "
          "the entries. Depth coherence aligned: no further hypothesis; independent: declared |E⟨Δv_s, Δv_s'⟩| / "
          "dim ≤ ε_ss' N^(2e) with Σ_(s≠s') ε_ss' ≤ C n hi_e.",
          "The rule gives the stack's change with the entry's change summed over the depth (aligned or "
          "independent) times DEPTHMIX_UNIFORM_WEIGHTS: the change of the uniform mixture (1/n) Σ_s v_s, not of "
          "the executed concatenation. Upper: aligned, Jensen over s gives E dmom_k((1/n) Σ_s Δv_s) ≤ hi_e; "
          "independent, at k = 2, E ms((1/n) Σ_s Δv_s) ≤ (1 + C) hi_e / c_n; plus the stack's share by Minkowski "
          "(hi = 2^(k−1)(hi_stack + the entries' bound)). Order k > 2 with independent coherence is open. "
          "Mismatch: the executed concatenation's change has E dmom_k = the entries' mean, so the certificate is "
          "sound only for consumers that read the uniform mixture.", "DEPTHMIX_UNIFORM_WEIGHTS", needs="read_share"),
    _step("dropout_step", "dropout",
          f"{STEP_INPUT}; inverted dropout y = m ⊙ x / q with the same mask m (the node's own draw, fresh against "
          "x^0) at init and at step t, m independent of the change x^t − x^0 (training through the mask correlates "
          "them), keep probability q, r² = (1 − q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ).",
          "In the four certified channels the rule gives the input's change (its DROPOUT_FORWARD and DROPOUT_NOISE "
          "branches are the engine's noise channels, not certified here). Exactly E dmom_k(Δy) = q^(1−k) "
          "E dmom_k(Δ) (E m^k = q, independence): for a fixed q (ρ = 0), (q^(1−k) hi_Δ, q^(1−k) lo_Δ, N0_Δ). For "
          "ρ > 0, q^(1−k) grows like N^(2ρ(k−1)) and the rule understates it: flag. A fresh mask at step t adds "
          "(m_t − m_0) ⊙ x / q, the noise channels' term, not covered.", needs="change_law"),
    _step("feature_reduce_step", "feature_reduce",
          f"{STEP_INPUT}; executed as kf Σ_(i ∈ K) x_i (Ops.sumFin) at init and at step t, K ∈ [c_K, C_K] N^size "
          "summed coordinates, kf² ∈ [k_lo, k_hi] N^(2κ).; for the lower bound, a declared coherent change "
          "(E dmom_k(Σ_i Δ_i) ≥ c₀ K^k E dmom_k(Δ)).",
          "Upper: |Σ_i Δ_i|^k ≤ K^(k−1) Σ_i |Δ_i|^k (Hölder), so E dmom_k(Δout) ≤ k_hi^(k/2) C_K^k hi_Δ. Lower under "
          "the declared coherent change: lo = c₀ k_lo^(k/2) c_K^k lo_Δ; else none.", needs="change_law"),
    _step("position_reduce_step", "position_reduce",
          f"{STEP_INPUT}; executed as kf Σ_(p ∈ K) x_p over K ∈ [c_K, C_K] N^size positions at init and at step t, "
          "kf² ∈ [k_lo, k_hi] N^(2κ).; for the lower bound, a declared coherent change "
          "(E dmom_k(Σ_p Δ_p) ≥ c₀ K^k E dmom_k(Δ)).",
          "Upper: |Σ_p Δ_p|^k ≤ K^(k−1) Σ_p |Δ_p|^k (Hölder), so E dmom_k(Δout) ≤ k_hi^(k/2) C_K^k hi_Δ. Lower under "
          "the declared coherent change: lo = c₀ k_lo^(k/2) c_K^k lo_Δ; else none.", needs="change_law"),
    _step("feature_softmax_step", "feature_softmax",
          f"Softmax over n ∈ [c_n, C_n] N^size slots at init and at step t; {_SOFTMAX_CHANGE}.",
          f"With v = the change: {_SOFTMAX_BOUND}, so hi = 2^(k−1)(1 + e^(2M)) e^(2kM) hi_Δ / c_n^k. The rule's "
          "O(1) requirement bounds a moment, not the a.s. range: the range hypothesis is separate.",
          "BLOCK_SOFTMAX_DERIVATIVE", needs="as_bound"),
    _step("softmax_step", "softmax",
          f"Ops.causalSoftmaxRow over each row's K visible keys at init and at step t, K ∈ [c_n, C_n] N^keys for "
          f"every row (n = K); {_SOFTMAX_CHANGE}.",
          f"With v = the change: {_SOFTMAX_BOUND}, so hi = 2^(k−1)(1 + e^(2M)) e^(2kM) hi_Δ / c_n^k. Causal rows "
          "with fewer than c_n N^keys keys are not covered.", "SOFTMAX_DERIVATIVE", needs="as_bound"),
    _step("sinkhorn_step", "sinkhorn",
          "Ops.sinkhorn, T fixed rounds, over n ∈ [c_n, C_n] N^size rows, of logits Z (init) and Z + Δ (step t), "
          "every entry of P ≤ κ²/n a.s. at both and along the segment (e.g. from |Z| ≤ H a.s. and eps > 0); "
          "Δ's change certificate of order k, every channel ≤ 0 (the rule requires it).",
          "With v = the change, upper: each normalisation step has relative-change l2 gain ≤ √(2(1 + κ²)), so at "
          "k = 2 E ms(ΔP) ≤ κ⁴ (2(1 + κ²))^(2T) hi_Δ / c_n²; find the order-k constant C(κ, T, k) with "
          "E dmom_k(ΔP) ≤ C hi_Δ / c_n^k.", "SINKHORN_STEP_DERIVATIVE", needs="as_bound"),
    _step("delta_rule_step", "delta_rule",
          "The executed delta-rule scan (o = Σ_s β_s v_s (q · Φ(t, s+1) k_s), Φ the transition products of the "
          "decay α and, with erasure, of β, k) at init and at step t; order-k change certificates of q, k, v, β and "
          f"the decay at the node's order; {_ORDER4}; with erasure β‖k‖² ≤ 2 a.s. at both (the transition "
          "contracts).",
          "Per channel the rule takes the max of: DELTA_RULE_UNROLL with one of q, k, v, β replaced by its change "
          "(key_sum aligned or independent, memory_sum the aligned or uncorrelated term of "
          "DELTA_RULE_READOUT_MOMENT by the activation alignment); the decay's change through the state "
          "(DELTA_RULE_STATE_BOUND); with erasure the two transition paths through Δk and Δβ. Upper only: the "
          "change telescopes into these first-order terms plus products of two or more changes, which the rule "
          "omits and which must be shown dominated (state their constants); C = the number of terms^(k−1) times "
          "the per-term constants.", "DELTA_RULE_UNROLL DELTA_RULE_READOUT_MOMENT DELTA_RULE_STATE_BOUND",
          needs="as_bound"),
    _step("linear_step_independent_update", "linear grouped",
          "The linear change rule's part 0 (the update acting on the init input, U x0), the update's gains "
          "independent: U independent of x0, row entries orthogonal of second moment in [a, b] N^(2μ); fan-in in "
          "[c_f, C_f] N^f, k² ∈ [k_lo, k_hi] N^(2κ).",
          "Exact: [k_lo a c_f lo_x, k_hi b C_f hi_x].", related="independent_update_action_identity_holds",
          needs="update_law"),
    _step("linear_step_aligned_update", "linear grouped",
          "Part 0 (U x0), the update's gain fan_in: x_s = μ + ξ_s, ‖μ‖² ≥ ρ₀ n, ξ_s iid mean zero, E‖ξ_s‖² ≤ n; "
          "x0 = μ + ξ_0 independent; U = η Σ_(s≤t) g_s x_sᵀ with |E[(g_s)_i (g_r)_i]| ≥ γ₀ E (g_s)_i².",
          "c η² t² n² E‖g‖²/m ≤ E‖U x0‖²/m ≤ C η² t² n² E‖g‖²/m; find c, C (from ρ₀, γ₀).",
          related="aligned_update_action_identity_holds linear_zero_init_grown_identity_holds", needs="update_law"),
    _step("linear_step_init_on_change", "linear grouped",
          "Part 1 (the init weights on the input's change, W0 Δx): W0 the node's own draw iid N(0, s²), fresh "
          "against x0; the change's dependence on W0 split as Δx = b + e, b of any dependence, e ⫫ W0; order 4 + δ "
          "on Δx.",
          "Upper (m = fan-in, p = fan-out, W0 = s Z): on E = {|Z u|² ≤ 64 (m + p) |u|² ∀u}, E[1_E ms(kf W0 Δx)] ≤ "
          "128 kf² s² (m + m²/p) E ms(b) + 2 kf² s² m E ms(e); off it √P(Eᶜ) √E[ms(kf W0 Δx)²] (Cauchy–Schwarz), "
          "P(Eᶜ) ≤ (9 e^(−8))^(m+p).",
          related="propagation_split_bound propagation_split_tight transpose_reuse_spectral_holds",
          needs="change_law"),
    _step("linear_step_cross", "linear grouped",
          "Part 2 (the update on the input's change, U Δx), aligned or rank one: E‖U‖_op⁴ ≤ M⁴ μ_N⁴ (mn)²; Δx at "
          "order 4 (the input's change certificate at the node's order 4, E ms(Δx)² ≤ E dmom_4(Δx) ≤ hi_Δ N^(4e)); "
          "fan-in in [c_f, C_f] N^f, k² ≤ k_hi N^(2κ).",
          "Upper: E ms(U Δx) ≤ (n/m) √(E‖U‖_op⁴ E ms(Δx)²), hi = k_hi M² √hi_Δ C_f.", needs="update_law"),
    _step("linear_step_cross_nonaligned", "linear grouped",
          "Part 2 (U Δx), the update's gains independent / flat / sign: U, Δx built by the same steps (the update's "
          "dependence on the change it acts on), U entries of second moment μ², ms(Δx) = δ².",
          "Find declared hypotheses giving E ms(U Δx) ≤ C μ² n δ² and show them necessary.", needs="update_law"),
    _step("linear_step_routed", "linear grouped",
          "A use under a route (support_over set) splits its change: the parts the route reads aligned across the "
          "members in the shared channel (the update's and a grown map's coherent action, the built part of W0 Δx) "
          "and the members' own parts in the local channel (the CLT part of W0 Δx; the update's and grown map's own "
          "fluctuations, there only on a member-private input). The update's structure: ΔW = ΔW_c + ΔW_o, the "
          "coherent part common to the members, the own part each member's.",
          "Per channel a bound on the parts the rule places there: the coherent action of ΔW_c and the own action "
          "of ΔW_o (constants from their declared gains), and the built / CLT split of W0 Δx; state the "
          "constants or UNKNOWN.", needs="update_law"),
    _step("linear_step_sum", "linear grouped",
          "The linear change Δy = U x0 + W0 Δx + U Δx (the rule's acting parts 0, 1, 2), with part certificates "
          "(e_p; hi_p, lo_p) at order 2; for the c₀ lower bound, a declared cross-Gram c₀ D ≼ G of the parts.",
          "Upper: hi = 3 Σ_p hi_p. Lower: lo_dom/4 beyond the width where every other part's hi_p N^(2e_p) ≤ "
          "lo_dom N^(2e_dom)/4 (a unique dominant part, L² Minkowski), or c₀ lo under the cross-Gram; otherwise "
          "UNKNOWN.", needs="change_law"),
    _step("bias_step", "bias score_bias add offset",
          "Changes Δx, U_b (add: Δa, Δb); for the lower bound a declared E⟨Δx, U_b⟩ ≥ −(1−c₀) √(E‖Δx‖² E‖U_b‖²) "
          "or a unique dominant part.",
          "Upper 2(hi_Δx + hi_U); lower c₀ lo_dom, or lo_dom/4 beyond the width where the other's hi N^(2e) ≤ "
          "lo_dom N^(2e_dom)/4.", "ADD_BOUND", "add_bound_identity_holds", needs="change_law"),
    _step("mul_step", "mul contract attend mix route pool hyper_residual",
          f"The three terms of MUL_DELTA (Δa ⊙ b0, a0 ⊙ Δb, Δa ⊙ Δb), any dependence, with E dmom_4(v) ≤ M_v⁴ "
          f"N^(4 e_v) for each factor ({_ORDER4}): Δa, Δb from the inputs' change certificates at the node's order 4, "
          f"a0, b0 from {_INIT4}; for the c₀ lower bound, a declared cross-Gram c₀ D ≼ G of the terms.",
          "Upper: each term E ms(Δa ⊙ b0) ≤ M_Δa² M_b² N^(2(da+β)) (Cauchy–Schwarz per entry), hi = 3 Σ. Lower: "
          "lo_dom/4 beyond the width where every other term's hi N^(2e) ≤ lo_dom N^(2e_dom)/4, or c₀ lo under the "
          "cross-Gram; otherwise UNKNOWN.", "MUL_DELTA", "mul_delta_identity_holds",
          needs="change_law"),
    _step("route_step_member_private", "route",
          "Member-private values (each selected member's own weights and input), normalised weights at uniform "
          "weights 1/k over the k selected members, the selection fixed over the step: each member's own change "
          "(the local channel of its values' change) and, at the init reading, the weights' change off the output "
          "gradient, conditionally orthogonal across the members given (the shared input, the router); the "
          "weights' part along the output gradient aligned (D^-1/2 of a member's term, ROUTE_WEIGHTS_SPLIT); the "
          "other terms as in MUL_DELTA. A special case: the members' own changes need no uniform weights.",
          "Upper: the members' own changes summed with weights 1/k carry k · (1/k²) of one member's mean square "
          "(orthogonal terms), the weights' off part (k − 1)/k of its raw mean square; state the constants "
          "(hi from the members' change certificates and the weights' bound) or UNKNOWN.",
          "MUL_DELTA ROUTE_FORWARD ROUTE_WEIGHTS_SPLIT", "route_forward_identity_holds", needs="correlated"),
    _step("gain_step", "gain",
          "The three terms of GAIN_DELTA: w0 deterministic with w0² ≤ w_hi N^(2σ), E dmom_4(v) ≤ M_v⁴ N^(4 e_v) for "
          f"U_w (its declared update moment), Δx (the input's change certificate at the node's order 4) and x0 (from "
          f"{_INIT4}).",
          "Upper, order 2: 3(w_hi M_Δx² + M_U² M_x² + M_U² M_Δx²).", "GAIN_DELTA", "gain_delta_identity_holds"),
    _step("lerp_step", "lerp",
          "The 7 terms of LERP_DELTA, E dmom_4(v) ≤ M_v⁴ N^(4 e_v) for U_w (its declared update moment), w0 (the "
          "node's own init draw, mean zero, E w0⁴ ≤ C_w N^(4σ); Gaussian of variance s² ≤ s_hi N^(2σ): C_w = "
          "3 s_hi²), Δa, Δb (the inputs' change "
          f"certificates at the node's order 4) and a, b (from {_INIT4}).",
          "Upper, order 2: 7 Σ of the terms' E ms bounds (M² products).", "LERP_DELTA", "lerp_delta_identity_holds"),
    _step("shortconv_step", "shortconv",
          "The short convolution's change: U_taps on the init window, the init taps on the window's change, and "
          "U_taps on the window's change (3 acting parts), K fixed, order 4 on U_taps (its declared update moment), "
          "the init taps W0 (the node's own draw, E w⁴ ≤ C_w N^(4σ); Gaussian of variance s² ≤ s_hi N^(2σ): "
          "C_w = 3 s_hi²), Δx (the input's change "
          f"certificate at the node's order 4) and x0 (from {_INIT4}).",
          "Upper, order 2: 3K² Σ of the parts' M² products (Cauchy–Schwarz over the K taps, then over draw × "
          "entries: K² per part; K equal tap updates on a constant input attain K² u²).", "SHORTCONV_WINDOW",
          "shortconv_window_identity_holds"),
    _step("norm_step_upper", "norm",
          "Lower-tail witness P(ms(x) < θ E ms x) ≤ δ(θ), U_g of order 2, eps dominated (eps ≤ lo_x N^(2ξ)/2), "
          "g² ≤ g_hi N^(2γ).",
          "Upper: E ms(Δout) ≤ 2 g_hi min(4, 4 E ms(Δx)/(θ lo_x N^(2ξ)) + 4 δ(θ)) + 2 hi_U.", needs="small_ball"),
    _step("norm_step_lower", "norm",
          "Δx with non-radial fraction ‖Δ_⊥‖² ≥ θ ‖Δx‖², ms(Δx) ≤ ε² a, ε ≤ 1/2, ms(x) ∈ [a, b].",
          "Lower: ms(N(x + Δx) − N(x)) ≥ c(θ) ms(Δx)/ms(x); find c(θ) > 0.", needs="change_law"),
    _step("softmax_param_step_upper", "depth_read pool sink_softmax",
          "Logit change with an order-4 ‖Δl‖_∞ moment, per-source certificates.",
          "Upper: ‖Δp‖₁ ≤ 2 ‖Δl‖_∞, so ms(Σ_s Δp_s v_s) ≤ ‖Δp‖₁² max_s ms(v_s).", needs="change_law"),
    _step("softmax_param_step_lower", "depth_read pool sink_softmax",
          "Logits of range ≤ 2M a.s., ‖δ‖_∞ ≤ 1, p-variance of δ ≥ θ ‖δ‖²/K, value Gram c₀ I ≼ G ≼ C₀ I.",
          "Lower: ‖Σ_j (softmax(z + δ) − p)_j v_j‖²/d ≥ c(M, θ, c₀) ‖δ‖²/K²; find c(M, θ, c₀) > 0.",
          needs="as_bound"),
    _step("residual_step_aligned_depth", "residual",
          "Depth coherence aligned, per-block change certificates uniform in l, f² ≤ f_hi N^(2κ), L blocks.",
          "Upper: E ms(Σ_l f Δb_l) ≤ f_hi L Σ_l hi_Δb.", needs="blocks"),
    _step("residual_step_independent_depth", "residual",
          "Depth coherence independent, declared |E⟨Δb_l, Δb_l'⟩| ≤ ε_ll' with Σ_(l≠l') ε ≤ C L, f² ≤ f_hi N^(2κ), "
          "L ≤ C_L N^depth.",
          "Upper hi = f_hi (1 + C) C_L hi; without the declaration UNKNOWN; deriving the declaration from the "
          "update structure is open.", needs="change_law"),
)

OPEN: tuple[Open, ...] = INIT + STEP


def _formula(term) -> str:
    out = ""
    for name, coef in term:
        size = abs(coef)
        part = name if size == 1 else f"{size.numerator}{name}" if size.denominator == 1 else \
            f"{name}/{size.denominator}" if size.numerator == 1 else f"{size.numerator}{name}/{size.denominator}"
        out += (f" {'−' if coef < 0 else '+'} " if out else ("−" if coef < 0 else "")) + part
    return out or "0"


def _rule_lines(o: Open) -> list[str]:
    """The exponent: each named claim with its formula (the max over its terms) and statement, or else each kind's
    generated rule expression (kinds of one rule set share a line)."""
    if o.rule:
        lines = []
        for name in o.rule:
            terms = [_formula(t) for t in CLAIMS[name.lower()].terms]
            formula = terms[0] if len(terms) == 1 else f"max({', '.join(terms)})"
            lines.append(f"- {name} = {formula}. {CLAIMS[name.lower()].statement}")
        return lines
    direction = DIRECTION[o.stage]
    rules: dict[str, list[str]] = {}
    for kind in o.kinds:
        rules.setdefault(expr(getattr(dispatch()[direction][kind], direction)), []).append(kind)
    return [f"- {', '.join(kinds)}: `{text}`" for text, kinds in rules.items()]


def _related_lines(o: Open) -> list[str]:
    """Each related theorem with its claim's statement (a reference to it when among the rule claims)."""
    lines = []
    for theorem in o.related:
        name = next((c for c in sorted(CLAIMS, key=len, reverse=True) if theorem.startswith(c + "_")), None)
        text = "" if name is None else f" (of {name.upper()}, above)" if name.upper() in o.rule else \
            f": {CLAIMS[name].statement}"
        lines.append(f"- {theorem}{text}")
    return lines


def queue() -> str:
    """The open obligations, one self-contained block each, after the conventions."""
    blocks = [f"# Open AbsInt obligations\n\nConventions. {CONVENTIONS}"]
    for o in OPEN:
        by = "by its claims (formula, statement)" if o.rule else "(`Rules/Gen.lean`)"
        block = [f"## {o.id} ({o.stage}; kinds {', '.join(o.kinds)})", "", f"Hypotheses. {o.hyp}", "",
                 f"Conclusion. {o.concl}", "", f"Needs: {o.needs}: {FACTS[o.needs]}." if o.needs else "Local.", "",
                 f"Exponent: the generated {DIRECTION[o.stage]} rule {by}:",
                 *_rule_lines(o)]
        if related := _related_lines(o):
            block += ["", "Related proved claims (not a proof of this obligation):", *related]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", type=Path, help="the file to write the queue to")
    ap.parse_args().path.write_text(queue(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
