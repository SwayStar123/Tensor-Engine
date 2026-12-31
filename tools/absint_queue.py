"""The abstract interpreter's open per-kind obligations, in prose: the ones not stated in Lean
(`tensor_engine/claims/obligations.py` holds those, each proved). Each names the generated rule claims it bounds
(``rule``); the queue renders their exponent formulas from the claims, or the kind's rule expression from rulelang when
it names none; a conclusion states constants, and at most an instance of a rendered formula (tested: its claims are
the ones the kind's rule reads).

Each hypothesis reads the law and sources from its inputs' certificates; ``needs`` names the fact (`FACTS`) it rests on
that no certificate carries, empty when it is local (the node's own op, draws and constants, plus its inputs'
certificates). The test checks only that the labels agree with the hypotheses' wording (`FACT_PHRASES`: a local
hypothesis states no fact's phrase, a needing one its fact's), not that a conclusion follows. `python
tools/absint_queue.py <file>` writes the queue (the external-derivation queue), one self-contained block each."""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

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
    _init("attend_coherent_bounded", "attend",
          "The coherent branch, any K keys: weights p_k ≥ 0, Σ_k p_k = 1, any joint law of weights and values; "
          "every value entry v_k,i² ≤ B N^(2ξ) a.s.",
          "Upper only: hi = B ((Σ_k p_k v_k,i)² ≤ Σ_k p_k v_k,i² ≤ B N^(2ξ) pathwise).", "ATTEND_MEAN_PLUS_NOISE",
          "attend_coherent_bound_identity_holds attend_sq_le_sum_sq", needs="as_bound"),
    _init("attend_independent", "attend",
          "Weights and values with disjoint deps (the independent branch), weights a probability vector, values "
          "mean-plus-noise (a common part plus noise uncorrelated across positions).",
          "Two-sided with the claim's constants and N0 the inputs' max.", "ATTEND_MEAN_PLUS_NOISE",
          "attend_mean_plus_noise_identity_holds attend_noise_lower_identity_holds", needs="cross_entry"),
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
    _init("depth_read_state", "depth_read",
          "Stack sources v_s plus at most one partial p, m sources in all; a zero pseudo-query (weights exactly 1/m) "
          "or a random one with logits |a_s| ≤ M a.s. (weights within e^(±2M)/m); the stack's certificate bounding "
          "the stack's state (its start plus its entries, Σ_s v_s), not the executed entries.",
          "Zero query: out = (Σ_s v_s + p)/m exactly, so q ≤ 2 (E ms(Σ_s v_s) + E ms(p))/m². Random query, upper "
          "only, pathwise whatever the weights' dependence on the sources: |Σ_s α_s v_s| ≤ ‖U‖_op (Σ_s α_s² |v_s|²)^½ "
          "≤ (e^(2M)/m) ‖U‖_op (Σ_s |v_s|²)^½, U the sources' unit directions; with ‖U‖_op = O(1) (near-orthogonal "
          "sources, m ≲ width: `depth_read.RANDOM_QUERY`) that is the CLT state over m, which the push's depth "
          "requirement keeps within the start.", "DEPTHMIX_UNIFORM_WEIGHTS",
          "depthmix_uniform_weights_identity_holds depthmix_spread_weights_identity_holds", needs="stack_state"),
    _init("dropout_independent_mask", "dropout",
          "Mask the node's own draw (iid Bernoulli(q) entries), fresh (absent from x's deps), keep probability q, "
          "r² = (1−q)/q ∈ [ρ_lo, ρ_hi] N^(2ρ).",
          "Exact: E ms = (1 + r²) E ms(x); lo = lo_x (1 + ρ_lo) for ρ = 0, lo_x ρ_lo for ρ > 0, lo_x for ρ < 0; "
          "hi = hi_x (1 + ρ_hi).", "DROPOUT_FORWARD", "dropout_forward_identity_holds", needs="own_draw"),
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
          f"Plain softmax (mask none), Ops.softmaxRow on each of R ≥ 1 rows of K = n keys laid out by a bijection of "
          f"the entries; {_GAUSSIAN_LOGITS} (size = keys, growing).",
          "Two-sided: lo = 1/C_n² for any scores (each row's squares sum to ≥ 1/n: local), hi = e^(8v)/c_n² (E Σ_j "
          "p_j² ≤ e^(8v)/n per row, the part resting on the variance bound); law rows as at keys of value 0.",
          "SOFTMAX_UNIFORM_INIT", needs="as_bound"),
    _init("softmax_attention_scores", "softmax",
          "Scores s_j = τ n^(−1/2) ⟨W_q x, W_k x_j⟩, fresh iid N(0, 1/D) projections, ‖x‖², ‖x_j‖² ∈ [D/2, 2D] a.s.; "
          "Ops.causalSoftmaxRow over T = N^keys positions, keys growing.",
          "Per row q (K = q + 1 unmasked keys) 1/K ≤ E Σ_j p_j² ≤ C(τ)/K for n ≥ n₀; find C(τ) and n₀. No "
          "certificate of the tensor follows: averaging over the T causal rows gives E ms(P) ≥ H_T/T² for every "
          "draw and any scores (H_T the harmonic number; equality at constant scores), above the rule's T^(−2) by "
          "log T, so no constant hi exists for a causal softmax with growing keys.",
          "SOFTMAX_UNIFORM_INIT", needs="as_bound"),
    _init("sink_softmax_bounded_sink", "sink_softmax",
          f"Sink logit deterministic, |b| ≤ B; {_GAUSSIAN_LOGITS} (n = K keys, size = keys); the key logits "
          "centred (conditional mean 0); ms over the K key weights (the sink's discarded).",
          "Two-sided: lo = (3/16) e^(−2B − 4√v)/C_n² (Σ_j p_j² ≥ (1 − p_sink)²/n, 1 − p_sink ≥ e^(−B − |z̄|)/2, "
          "Chebyshev on z̄), hi = e^(8v + 2B)/c_n².", "SINK_SOFTMAX_NORMALISATION",
          "sink_softmax_normalisation_identity_holds", needs="as_bound"),
    _init("sinkhorn_growing", "sinkhorn",
          "n ∈ [c_n, C_n] N^size, logits with iid N(0, v) entries (independent across entries), eps = 0, r rounds.",
          "Find c(v), C(v), n₀ with c(v)/n² ≤ E ms(P) ≤ C(v)/n² for n ≥ n₀ and every r, or the true order.",
          "SINKHORN_EXECUTED", needs="cross_entry"),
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
    _init("mul_conditional", "mul",
          "Given G, a_i ⫫ b_i, E[a_i²|G] = A, E[b_i²|G] = B, k₋ E A E B ≤ E[AB] ≤ k₊ E A E B (GLU: G = σ(u), k₋ = 1, "
          "k₊ = E‖u‖⁴/(E‖u‖²)²).",
          "[k₋ lo_a lo_b, k₊ hi_a hi_b].", "MUL_FORWARD", needs="correlated"),
    _init("pool_fixed_block", "pool",
          "Block size r fixed, n = r entries per window (2r with overlap); weights a probability vector per window "
          "with deps disjoint from the values'; values m + ξ_j (common part m deterministic, ξ_j pairwise "
          "uncorrelated, mean zero, of equal second moment).",
          "Two-sided: E ms = m² + E Σ_j p_j² E ξ² ∈ [E ms(x)/n, E ms(x)] (1/n ≤ Σ_j p_j² ≤ 1): lo = lo_x/n, "
          "hi = hi_x.", "CONVEX_MEAN_PLUS_NOISE", "convex_mean_plus_noise_identity_holds", needs="cross_entry"),
    _init("reshape_slice", "reshape",
          "Injective slice m ≤ n, Ops.reindex; for the exact bound, per-entry second moments equal.",
          "Exact under equal per-entry second moments, else upper only, hi = (n/m) hi_x.", "SELECT_FORWARD",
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
    _init("route_conditional", "route",
          "Given (input, router), selected members' outputs conditionally orthogonal with conditional ms in "
          "[lo_y, hi_y] N^(2v); normalize: selected scores in [s₋, s₊], s₊/s₋ ≤ R a.s.; k ∈ [c_k, C_k] N^top.",
          "[c_scale lo_y/C_k, C_scale R² hi_y/c_k].", "ROUTE_FORWARD ROUTE_NORMALIZER",
          "route_forward_identity_holds route_normalizer_identity_holds", needs="correlated"),
    _init("spatial_pool_fixed", "spatial_pool",
          "Fixed window count k. Average: entries in a window pairwise orthogonal or nonnegatively correlated; "
          "max: the input's gmix (symmetric entries).",
          "Average [lo_x/k, hi_x]; max [lo_x/2, k hi_x].", needs="cross_entry"),
    _init("scan_prefix_sum", "scan",
          "Ops cumsum along one axis of a fixed count K (fn sum); the positions pairwise orthogonal in uncentered "
          "second moment.",
          "Row q sums q + 1 positions, so Σ_q E y_q² = Σ_p (K − p) E x_p² with K − p ∈ [1, K]: averaged over the K "
          "rows, [lo_x, K hi_x] ((K + 1)/2 times the input's when the positions' moments are equal).",
          needs="cross_entry"),
    _init("scan_prefix_product", "scan",
          "Ops cumprod along one axis of a fixed count K (fn prod); |x_p| ≤ R a.s.",
          "Upper: |y_q| ≤ R^q |x_0| ≤ max(1, R)^(K−1) |x_0| and E x_0² ≤ K hi_x (one row of K), so averaged over "
          "the rows hi = max(1, R)^(2K−2) · K hi_x; no lower bound (row 0 is the input's row 0, whose own moment no "
          "certificate bounds below).", needs="as_bound"),
    _init("stream_map_value", "stream_map",
          "A stream and a map's value v of it at the stream's exponent (the rule requires it both ways); executed "
          "as the identity on v.",
          "The rule gives v's scale, the executed tensor's exactly: v's certificate."),
    _init("row_moment_init", "moment_ratio",
          "For p ≥ 1 and input scale s, RMS(x) and m^(1/p) in [c s, C s] a.s. on every row; "
          "m = mean |x|^p. The declared branch selects d = max(s, eps^(1/p)).",
          "Output RMS between c s / ((1+C) d) and C s / (min(c,1) d).", needs="as_bound"),
    _init("scalar_region_init", "pointwise",
          "The chart input has supported annulus mass and the required growth moment, or positive "
          "moment convergence at unit scale.",
          "Bound both constants by the chart's envelope and annulus witnesses.", "CHART_TRANSFER"),
    _init("step_range", "step",
          "One input; executed entrywise as a step leaf phi(x) = slope x + r(x), r ∈ [low, high] (`Core/Step.lean`: "
          "slope 0 for the four indicators, 1 for floor, ceil, round, trunc).",
          "Upper only: |phi(x)| ≤ |slope| |x| + max(|low|, |high|) entrywise, so ms(out) ≤ 2 slope² ms(x) + "
          "2 max(low², high²).", related="value_sound"),
    _init("pointwise_chart", "pointwise",
          "One input; executed entrywise as one univariate expression f with fixed constants (a scalar region), the "
          "core's chart witness for f (degree, growth, supported sides); the input's per-entry law: E max(1, |x|)^(2 "
          "growth) ≤ M and mass ≥ p on the witness's supported annulus.",
          "At input scale t, l t^(2 degree) ≤ ms(out) ≤ u t^(2 degree) with l, u from M, p and the annulus; at unit "
          "scale the lower bound needs the law's convergence. A certificate bounds only the mean over entries: "
          "without the per-entry law, no bound.", rule="CHART_TRANSFER", related="chart_transfer_identity_holds",
          needs="per_entry"),
    _init("unfold_gather", "unfold",
          "Fixed window w, padding fraction pad, per-entry moments equal.", "[(1 − pad) lo_x, hi_x].",
          needs="per_entry"),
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
    _step("stream_map_step", "stream_map",
          "A stream through L ∈ [c_L, C_L] N^depth blocks and a map's value v of it (computed in every block; "
          "executed as the identity on v); the engine does not apply the op's own rule: it gives the op the stream's "
          "accumulated change S, to which the rule writes v's change, its part built by the map's own parameters' "
          "updates summed over the L blocks with the depth coherence; the map's step certificates uniform over the "
          "L blocks.",
          "For every layer l ≤ L the unrolled stream after the map has E dmom_k(x_l^t − x_l^0) ≤ hi_S (N^(k S_prop) "
          "+ N^(k S_prop_grown)) beyond N0_S, upper only, with hi_S, N0_S from the map's and the stream's update "
          "ops' step certificates. A bound on the unrolled stream's change, not the executed identity's.",
          needs="blocks"),
    _step("spatial_pool_step", "spatial_pool",
          f"{STEP_INPUT}; executed as average or max pooling over fixed windows of w entries at init and at step t, "
          "each input entry in at most m windows, output size (m/w) × input size (m = 1: non-overlapping); for the "
          "lower bound, a declared within-window non-cancellation (E Σ_win |mean_win Δ|^k ≥ c₀ E Σ_win mean_win "
          "|Δ|^k).",
          "Upper: average, |mean_win Δ|^k ≤ mean_win |Δ|^k (Jensen), so E dmom_k(Δout) ≤ hi_Δ; max, "
          "|max_win(x + Δ) − max_win x| ≤ max_win |Δ|, so E dmom_k(Δout) ≤ w hi_Δ. Lower (average) under the "
          "declared non-cancellation: lo = c₀ lo_Δ; else none.", needs="change_law"),
    _step("row_moment_change", "moment_ratio",
          "For p ≥ 1, the ratio of RMS to p-mean root is ≤ C a.s. at both endpoints, the change's "
          "p-mean root ≤ C times its RMS, and the initial divisor ≥ c times its branch scale d.",
          "Upper: row RMS change ≤ min(2 C, (1+C²) RMS(Δx) / (c d)).", needs="as_bound"),
    _step("scalar_region_change", "pointwise",
          "The change's law satisfies signed secant comparison and the slope chart's weighted moment bounds.",
          "Multiply the slope chart's upper constant by the secant and change bounds.", "CHART_TRANSFER",
          needs="change_law"),
    _step("step_step", "step",
          f"{STEP_INPUT}; the step leaf phi executed entrywise at init and at step t.",
          "Upper only: |phi(x + Δ) − phi(x)| ≤ |slope| |Δ| + (high − low) entrywise, so E dmom_k(Δout) ≤ 2^(k−1) "
          "(|slope|^k E dmom_k(Δ) + (high − low)^k): the change stays O(1) however small Δ is (no input density law).",
          related="change_sound"),
    _step("pointwise_step", "pointwise",
          f"{STEP_INPUT}; the scalar region's f executed entrywise at init and at step t, the core's chart witness "
          "for its slope; the per-entry law of x^0 and of the change satisfies the chart law (bounded weighted "
          "moment, supported-annulus mass) and the signed secants (f(x + Δ) − f(x)) / Δ track the slopes at the "
          "larger scale.",
          "ms(Δout) within constant factors of ms(Δ) times the slope chart's squared scale at the larger of the "
          "input and its change; without the per-entry law, no bound.", rule="CHART_TRANSFER",
          related="chart_transfer_identity_holds", needs="per_entry"),
    _step("act_step", "act",
          f"{STEP_INPUT}; the activation fn executed entrywise at init and at step t; for fn ∈ {{{_BOUNDED_FNS}}} "
          "the rule requires every channel of the input change ≤ 0 (O(1)); bounded_decay is "
          "min(exp(g_min sigmoid(x)), 1 − 2^(−24)), g_min ≤ 0; for the lower bound, a declared derivative floor "
          "|φ(a) − φ(b)| ≥ ℓ|a − b| on the a.s. range of x^0, x^t.",
          "Upper (softplus, sqrt_softplus: ACT_SOFTPLUS_LIPSCHITZ; exp: ACT_EXP_LIPSCHITZ on the a.s. range |x| ≤ M of "
          "x^0 and x^t; sqrt: ACT_SQRT_LIPSCHITZ on the a.s. floor x ≥ m > 0 of x^0 and x^t; the others ACT_LIPSCHITZ; "
          "relu, tanh, sigmoid: ACT_RELU_CHANGE, ACT_SATURATING_CHANGE): |φ(x + Δ) − φ(x)| ≤ c|Δ| entrywise with c = 1 "
          "(identity, relu, relu6, tanh, sin, softplus, abs, leaky_relu at every slope in [0, 1]), e^M (exp), 1/(2√m) "
          "(sqrt), 1/6 (hardsigmoid), 3/2 (hardswish, silu), 5/4 (gelu), |g_min|/4 (bounded_decay; 5/4 at the shipped "
          "g_min = −5), 7/4 (gelu_tanh), 1/4 (sigmoid), 1/2 (sqrt_softplus) (softplus, sqrt_softplus: plus the "
          "executed threshold's floor τ ≤ 2.1e-9), so E dmom_k(Δout) ≤ c^k E dmom_k(Δ) (+ the floor's terms): (c^k "
          "hi_Δ, N0_Δ). Lower under the floor: lo = ℓ^k lo_Δ; else none (relu annihilates a change on its zero side).",
          "ACT_LIPSCHITZ ACT_RELU_CHANGE ACT_SATURATING_CHANGE ACT_SOFTPLUS_LIPSCHITZ "
          "ACT_EXP_LIPSCHITZ ACT_SQRT_LIPSCHITZ", needs="as_bound"),
    _step("keymask_step_lower", "keymask",
          f"{STEP_INPUT}; the visible set V the same at init and at step t; the change's per-entry moments equal "
          "on V and off it.",
          "Two-sided (lo_Δ): E dmom_k over V equals the input's (the upper bound a·hi_Δ is proved; without equal "
          "per-entry moments a change on the masked entries alone leaves V unchanged).", "KEYMASK_RESTRICTION",
          needs="per_entry"),
    _step("scan_sum_step", "scan",
          f"{STEP_INPUT}; executed as the same cumsum over a fixed count K at init and at step t; for the lower "
          "bound, a declared coherent change (E dmom_k(Σ_(p ≤ q) Δ_p) ≥ c₀ (q + 1)^k E dmom_k(Δ)).",
          "Upper: |Σ_(p ≤ q) Δ_p|^k ≤ (q + 1)^(k−1) Σ_(p ≤ q) |Δ_p|^k ≤ K^(k−1) Σ_p |Δ_p|^k (Hölder), and "
          "Σ_p E|Δ_p|^k ≤ K hi_Δ, so E dmom_k(Δout) ≤ K^(k−1) · K hi_Δ = K^k hi_Δ. Lower under the declared coherent "
          "change: (1/K) Σ_q c₀ (q + 1)^k lo_Δ ≥ c₀ K^k lo_Δ / (k + 1) (Σ_(j ≤ K) j^k ≥ K^(k+1)/(k + 1)); else none.",
          needs="change_law"),
    _step("scan_product_step", "scan",
          f"{STEP_INPUT}; executed as the same cumprod over a fixed count K at init and at step t; |x_p| ≤ R and "
          "|x_p + Δ_p| ≤ R a.s.",
          "Upper: |Π_(p ≤ q)(x_p + Δ_p) − Π_(p ≤ q) x_p| ≤ max(1, R)^(K−1) Σ_(p ≤ q) |Δ_p| (telescoping), then "
          "Hölder as for the sum: E dmom_k(Δout) ≤ max(1, R)^(k(K−1)) · K^(k−1) · K hi_Δ = K^k max(1, R)^(k(K−1)) "
          "hi_Δ; no lower bound.", needs="as_bound"),
    _step("unfold_step", "unfold",
          f"{STEP_INPUT}; executed as the same fixed sliding-window gather (window w, zero padding a fraction pad "
          "of the output entries) at init and at step t; per-entry moments of the change equal.",
          "Each output entry is an input entry's change or a padding 0, so E dmom_k(Δout) ∈ [(1 − pad), 1] "
          "E dmom_k(Δ): (hi_Δ, (1 − pad) lo_Δ, N0_Δ).", needs="per_entry"),
    _step("depth_stack_step", "depth_stack",
          f"{STEP_INPUT}; executed as x.unsqueeze(2), the start of a depth stack.",
          "The rule gives the input's change, the executed tensor's exactly: (hi_Δ, lo_Δ, N0_Δ). Open as a stream "
          "start: later ops see the stack's state's change, which each push extends."),
    _step("depth_push_step", "depth_push",
          "A depth stack whose certificates bound the stack's state (its start plus its n ∈ [c_n, C_n] N^depth "
          "entries) and its change; the pushed entry's order-k change certificate (e_c; hi_e, lo_e), the n pushed "
          "entries' changes Δv_s each within it; executed as concatenation along the entries. Depth coherence "
          "aligned: no further hypothesis; independent: declared |E⟨Δv_s, Δv_s'⟩| / dim ≤ ε_ss' N^(2e) with "
          "Σ_(s≠s') ε_ss' ≤ C n hi_e.",
          "The rule gives the stack's change with the entry's change summed over the depth (aligned or independent; "
          "a stack change acted on by the blocks' grown maps compounds through them): the change of the state "
          "Σ_s v_s. Upper: aligned, Minkowski over s gives E dmom_k(Σ_s Δv_s) ≤ n^k hi_e; independent, at k = 2, "
          "E ms(Σ_s Δv_s) ≤ (1 + C) n hi_e; plus the stack's by Minkowski (hi = 2^(k−1)(hi_stack + the entries' "
          "bound)). Order k > 2 with independent coherence is open. The executed concatenation's change (the "
          "entries' mean) is within it.", needs="stack_state"),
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
