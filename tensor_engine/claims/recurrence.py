"""Recurrence: the gated delta rule (linear attention with a decaying, erasing matrix state) and the short causal
convolution, plus the bounded decay gate.

The scan, per head, with keys and queries in R^n (n = dk) and values in R^m (m = dv):

    S_t = A_t S_{t-1} + beta_t k_t v_t^T,   A_t x = alpha_t (.) x - e beta_t k_t (k_t . (alpha_t (.) x)),
    o_t = S_t^T q_t,

where alpha_t in [0, 1]^n is the per-channel decay (a scalar gate is the case of equal channels; no decay is
alpha = 1), beta_t the write strength and e in {0, 1} the erasure switch: e = 1 is the delta rule (DeltaNet, Gated
DeltaNet, Kimi Delta Attention), e = 0 plain (gated) linear attention (RetNet-style fixed decay, GLA, Mamba-2's scalar
gate). Every exact fact the delta-rule rules use is one claim:

* `delta_rule_unroll`: the scan is a sum of past rank-one writes carried by products of transitions, so the read
  o_t[j] = sum_s beta_s (q_t . Phi(t, s) k_s) v_s[j]: a contraction over the key channels followed by an
  unnormalised sum over the positions of the memory (the forward exponent reading);
* `delta_rule_contraction`: ||(I - e beta k k^T) y||^2 = ||y||^2 - e beta (2 - e beta ||k||^2) (k . y)^2, so the
  transition (and its transpose) is a contraction exactly when 0 <= e beta ||k||^2 <= 2, times max alpha (the
  stability requirement the rule imposes, beta ||k||^2 = O(1));
* `delta_rule_state_bound`: a recurrence S_{t+1} = A_t S_t + w_t with ||A_t|| <= a, ||w_t|| <= b stays below
  b / (1 - a) (memory 1 / (1 - a)) and below b t without decay;
* `delta_rule_readout_moment`: a sum over positions of weights times values is at most T times its terms (aligned)
  and, for pairwise uncorrelated weights (random-sign scores at init), has second moment sum_s v_s^2 E[a_s^2] whatever
  the values' correlation across positions (CLT);
* `delta_rule_decay_weights`: the read's position weights with erase = false are the decay products w_s = prod a_j on
  the executed scan; for a decay in [0, rho] their sum is at most min(T, 1 / (1 - rho)) and their squares' sum at most it;
* `delta_rule_state_cap`: with erasure, the read's squared weights sum to at most C ||q||^2 (C = b^2 c / h at a
  constant write strength b and key norm^2 c, h = b c (2 - b c)) for any keys (write-erasure telescoping): an
  any-keys energy cap, read by no rule;
* `delta_rule_erasure_horizon`: without decay, for fresh isotropic key directions and theta in [lo, hi] inside
  (0, 2), a state column's mean energy is a chain of averaged ratio 1 - c / dk (c = min(lo, 2 - hi)): Theta(min(T, dk))
  writes, the erasure horizon `defn.chain.factor` reads;
* `delta_rule_shared_projection`: a state of keys and values with factored fourth moments has the second moment
  sum w_s w_r Ck_sr Cv_sr; over a Gram C of rank r, w^T (C o C) w lies between (sum w)^2 / r and (sum w)^2;
* `delta_rule_self_read`: a query equal to the key reads k . S_t = (1 - e theta) k . X + theta v_t (theta =
  beta ||k||^2): its own position's score is ||k||^2, and theta = 1 with erasure gives o_t = v_t;
* `delta_rule_backward_*`: the exact gradients (vector-Jacobian products) of the read and of one step of the scan
  w.r.t. q, v, k, beta and alpha, and their split into a write path and an erasure path.

The short convolution y_t[c] = sum_{j<K} w[c, j] x_{t-j}[c] is one claim, `shortconv_window` (a random window sum
is a CLT sum over the K taps; Cauchy-Schwarz bounds an aligned one), used forwards (past inputs) and backwards (the
transposed convolution sums the next K output gradients). `bounded_decay_forward`: the decay gate
x -> exp(g_min sigmoid(x)) lies in [e^{g_min}, 1] with a derivative bounded by |g_min| / 4.

What is NOT a claim (stated by the primitives, `primitives.delta_rule`): that the scores q_t . Phi k_s are pairwise
uncorrelated across positions at init and the inputs independent across channels (CLT readings), that the effective
memory is the op's ``memory`` (set by the decay; a given scaling, not derived), the first-order change, and gradient
independence.

Lean: statements generated into `formal/TensorEngine/Generated/Recurrence.lean`, proofs in
`formal/TensorEngine/Proofs/Recurrence.lean`; self-contained Mathlib statements (the scan's step is written out in
each statement), no `Ops.*`."""
from __future__ import annotations

from ..assumptions import (ATTAINED_ALIGNMENT, ATTAINED_GATE_CHANGE, ATTAINED_GATE_GRADIENT, ATTAINED_MEMORY_SUM,
                          ATTAINED_SCAN_GRADIENT, ATTAINED_TRAINING_GRADIENT_SUM, CONTRACTION_PREMISE, EFFECTIVE_MEMORY,
                          ERASURE_STRENGTH_BAND, FRESH_ERASURE_KEYS, ISOTROPIC_ERASURE_KEYS)
from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from .positivity import Typed

AREA = "Recurrence"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops.Gates", "TensorEngine.OpsReal", "TensorEngine.Ops.Recurrence")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# the scan's step on one value column, x -> alpha (.) x - e beta k (k . (alpha (.) x)), written out in the statements
_STEP = "α t i * S t i j - e * β t * k t i * ∑ l, k t l * (α t l * S t l j) + β t * k t i * v t j"

DELTA_RULE_UNROLL = Claim(
    name="delta_rule_unroll",
    bounds=Bounds.EXACT,
    used_by=("the delta_rule primitive's forward (the read as a contraction over the key channels and a sum over the "
             "memory's positions) and delta (each input's change replaces it in that product)"),
    statement=("The gated delta-rule scan as executed (`torch_ops.delta_rule`): S_0 = 0, S_{t+1}[i, j] = "
               "alpha_t[i] S_t[i, j] - e beta_t k_t[i] sum_l k_t[l] alpha_t[l] S_t[l, j] + beta_t k_t[i] v_t[j], for "
               "any decay alpha, write strength beta, erasure switch e, keys k and values v. With the transition "
               "products Phi(t, s) (Phi(t, t) = id, Phi(t + 1, s) x = alpha_t (.) x - e beta_t k_t (k_t . (alpha_t "
               "(.) x)) for s <= t), exactly: S_t[i, j] = sum_{s < t} beta_s v_s[j] Phi(t, s + 1)(k_s)[i] (the state "
               "is the sum of the past rank-one writes, each carried by the later transitions), and the read of any "
               "query q is sum_i q_i S_t[i, j] = sum_{s < t} beta_s v_s[j] (q . Phi(t, s + 1) k_s): a score "
               "beta_s (q . Phi k_s), a contraction over the n key channels, times the value, summed over the "
               "positions. Deterministic, no approximation (the chunked kernels compute the same S_t). Exponent "
               "reading: with entry scales N^beta, N^q, N^k, N^v and the gains of the two sums (key_sum over the n "
               "channels: n/2 for a CLT sum, n aligned; memory_sum over the effective memory, `delta_rule_readout_"
               "moment`), the read's scale is beta + q + k + v + key_sum + memory_sum. Phi carries k_s at most at "
               "its own norm (`delta_rule_contraction`), attained within the effective memory, which is "
               "`assumptions.EFFECTIVE_MEMORY`'s premise (linked)."),
    terms=((("beta", F(1)), ("q", F(1)), ("k", F(1)), ("v", F(1)), ("key_sum", F(1)), ("memory_sum", F(1))),),
    lean_identity="""
∀ (n m : ℕ) (e : ℝ) (α : ℕ → Fin n → ℝ) (β : ℕ → ℝ) (k : ℕ → Fin n → ℝ) (v : ℕ → Fin m → ℝ)
  (S : ℕ → Fin n → Fin m → ℝ) (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ),
  ∀ (hd_scan_state : ∀ i j, S 0 i j = 0),
  ∀ (hd_scan_state : ∀ t i j, S (t + 1) i j = """ + _STEP + """),
  ∀ (hd_scan_transition : ∀ t x, Φ t t x = x),
  ∀ (hd_scan_transition : ∀ t s x, s ≤ t → Φ (t + 1) s x = fun i => α t i * Φ t s x i - e * β t * k t i * ∑ l, k t l * (α t l * Φ t s x l)),
  ∀ t, (∀ i j, S t i j = ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) i) ∧
    ∀ (q : Fin n → ℝ) (j : Fin m),
      ∑ i, q i * S t i j = ∑ s ∈ Finset.range t, β s * v s j * ∑ i, q i * Φ t (s + 1) (k s) i
""",
    lean_scaling="""
∀ (N b ξq ξk ξv gk gm : ℝ), 0 < N →
  N ^ b * N ^ ξq * N ^ ξk * N ^ ξv * N ^ gk * N ^ gm
    = N ^ ({c0_beta} * b + {c0_q} * ξq + {c0_k} * ξk + {c0_v} * ξv + {c0_key_sum} * gk + {c0_memory_sum} * gm)
""",
    rests=(EFFECTIVE_MEMORY,),
)

DELTA_RULE_CONTRACTION = Claim(
    name="delta_rule_contraction",
    bounds=Bounds.EXACT,
    used_by=("the delta_rule primitive's forward (with erasure: the requirement beta ||k||^2 = O(1) that keeps the "
             "transition a contraction; without it the state can grow exponentially along k)"),
    statement=("The delta rule's transition on one state column, y -> y - e beta k (k . y) after the decay y = alpha "
               "(.) x, as executed: exactly ||y - e beta (k . y) k||^2 = ||y||^2 - e beta (2 - e beta ||k||^2) "
               "(k . y)^2 (its eigenvalues are 1 - e beta ||k||^2 along k and 1 across it); ||alpha (.) x||^2 <= "
               "amax^2 ||x||^2 for |alpha_i| <= amax; hence for 0 <= e beta and e beta ||k||^2 <= 2 the transition "
               "A x = alpha (.) x - e beta k (k . (alpha (.) x)) and its transpose A^T x = alpha (.) (x - e beta k "
               "(k . x)) (the backward pass's adjoint recurrence) satisfy ||A x||, ||A^T x|| <= amax ||x||. "
               "Deterministic. With erasure and e beta ||k||^2 > 2 the factor along k exceeds 1 in magnitude and the "
               "state grows geometrically. Exponent reading: the scale of beta ||k||^2 with n = N^size key channels "
               "of entry scale N^k: beta + 2 k + size, a Theta band like every exponent; the rule requires it <= 0 "
               "for an erasing delta rule: necessary by the identity, sufficient under the premise 0 <= e beta, "
               "e beta ||k||^2 <= 2, derived where the graph gives it, else stated (`erasure within its "
               "contraction`)."),
    terms=((("beta", F(1)), ("k", F(2)), ("size", F(1))),),
    lean_identity="""
∀ (n : ℕ) (e β amax : ℝ) (α k x : Fin n → ℝ),
  (∑ i, (α i * x i - e * β * k i * ∑ l, k l * (α l * x l)) ^ 2
      = ∑ i, (α i * x i) ^ 2 - e * β * (2 - e * β * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2) ∧
  (∀ (hd_entry_envelope : ∀ i, |α i| ≤ amax), ∑ i, (α i * x i) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2) ∧
  (∀ (hd_entry_envelope : ∀ i, |α i| ≤ amax), ∀ (hp_erasure_within_its_contraction : 0 ≤ e * β),
  ∀ (hp_erasure_within_its_contraction : e * β * ∑ i, k i ^ 2 ≤ 2),
    ∑ i, (α i * x i - e * β * k i * ∑ l, k l * (α l * x l)) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2) ∧
  (∀ (hd_entry_envelope : ∀ i, |α i| ≤ amax), ∀ (hp_erasure_within_its_contraction : 0 ≤ e * β),
  ∀ (hp_erasure_within_its_contraction : e * β * ∑ i, k i ^ 2 ≤ 2),
    ∑ i, (α i * (x i - e * β * k i * ∑ l, k l * x l)) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2)
""",
    lean_scaling="""
∀ (N b ξ s : ℝ), 0 < N →
  N ^ b * (N ^ s * (N ^ ξ) ^ 2) = N ^ ({c0_beta} * b + {c0_k} * ξ + {c0_size} * s)
""",
    rests=(CONTRACTION_PREMISE,),
)

DELTA_RULE_STATE_BOUND = Claim(
    name="delta_rule_state_bound",
    bounds=Bounds.UPPER,
    used_by=("the delta_rule primitive's backward (the state's scale: memory x write, in the gradients that read the "
             "state: the query's, the erasure paths', the decay's)"),
    statement=("Any recurrence S_{t+1} = A_t(S_t) + w_t from S_0 = 0 in a normed space whose maps contract by a, "
               "||A_t x|| <= a ||x|| (0 <= a), with writes ||w_t|| <= b: exactly ||S_t|| <= b sum_{i < t} a^i for "
               "every t, hence ||S_t|| <= b / (1 - a) for a < 1 (an effective memory of 1 / (1 - a) writes, "
               "uniformly in the sequence length) and ||S_t|| <= b t for a <= 1 (no decay: at most linear in the "
               "positions). The delta rule's state column is such a recurrence, with a = max alpha under "
               "`delta_rule_contraction`'s condition and w_t = beta_t v_t[j] k_t. Deterministic. Exponent reading "
               "(column RMS over the key channels): the state's scale is memory + write, with memory the sum's gain "
               "over the effective memory (its count when aligned, the bound here; its square root for "
               "uncorrelated writes, `delta_rule_readout_moment`) and write = beta + k + v."),
    terms=((("memory", F(1)), ("write", F(1))),),
    lean_identity="""
∀ {E : Type*} [SeminormedAddCommGroup E] (A : ℕ → E → E) (w S : ℕ → E) (a b : ℝ),
  0 ≤ a → (∀ t x, ‖A t x‖ ≤ a * ‖x‖) → (∀ t, ‖w t‖ ≤ b) →
  ∀ (hd_scan_state : S 0 = 0), ∀ (hd_scan_state : ∀ t, S (t + 1) = A t (S t) + w t),
  (∀ t, ‖S t‖ ≤ b * ∑ i ∈ Finset.range t, a ^ i) ∧
  (a < 1 → ∀ t, ‖S t‖ ≤ b / (1 - a)) ∧
  (a ≤ 1 → ∀ t, ‖S t‖ ≤ b * t)
""",
    lean_scaling="""
∀ (N μ ω : ℝ), 0 < N →
  N ^ μ * N ^ ω = N ^ ({c0_memory} * μ + {c0_write} * ω)
""",
    rests=(ATTAINED_MEMORY_SUM, EFFECTIVE_MEMORY),
)

DELTA_RULE_READOUT_MOMENT = Claim(
    name="delta_rule_readout_moment",
    bounds=Bounds.UPPER,
    used_by=("the delta_rule primitive's sum over the memory's positions (forward at init: CLT, or (1) where scores "
             "and values meet, `Assumptions.init_coherent`, its averaged count; delta, and backward at the training "
             "scale: aligned)"),
    statement=("A sum over T positions of weights times values, o = sum_s a_s v_s (the read of `delta_rule_unroll` "
               "with a_s = beta_s (q . Phi k_s), or the value gradient sum_t a_ts do_t). (1) Deterministic, any "
               "weights and values: o^2 <= T sum_s (a_s v_s)^2 (Cauchy-Schwarz): at most T times a term, attained "
               "when the terms align (read so once trained, an upper bound: no universal trained alignment, P53). "
               "(2) For random weights a_s in L^2 that are pairwise uncorrelated, "
               "E[a_s a_s'] = 0 for s != s' (mean-zero scores of random sign: at init q_t . Phi k_s is a sum of "
               "independent mean-zero products, and its correlation across s needs keys correlated across "
               "positions), and fixed values (the values conditioned on, e.g. independent of the weights): exactly "
               "E[o^2] = sum_s v_s^2 E[a_s^2]. Under that hypothesis the values' own correlation across positions does "
               "not enter (unlike softmax attention's positive weights, `attend_mean_plus_noise`, random-sign weights "
               "decorrelate a common part of the values); weights correlated across positions, as keys and values of "
               "one input are (`delta_rule_shared_projection`), break it. Exponent reading with T = N^size terms of "
               "scales N^weight, N^value: size + weight + value (aligned) or size/2 + weight + value (uncorrelated "
               "weights)."),
    terms=((("size", F(1)), ("weight", F(1)), ("value", F(1))),
           (("size", F(1, 2)), ("weight", F(1)), ("value", F(1)))),
    counts=("size",),                   # (1) is a Cauchy-Schwarz bound: no constants
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (T : ℕ) (a : Fin T → Ω → ℝ) (v : Fin T → ℝ),
  ∀ (hr_memlp_two : ∀ s, MemLp (a s) 2 volume),
  (∀ s s', s ≠ s' → ∫ ω, a s ω * a s' ω = 0) →
  ∫ ω, (∑ s, a s ω * v s) ^ 2 = ∑ s, v s ^ 2 * ∫ ω, (a s ω) ^ 2 ∧
  ∀ ω, (∑ s, a s ω * v s) ^ 2 ≤ (T : ℝ) * ∑ s, (a s ω * v s) ^ 2
""",
    lean_scaling="""
∀ (N t w ξ : ℝ), 0 < N →
  N ^ t * (N ^ t * ((N ^ w) ^ 2 * (N ^ ξ) ^ 2)) = (N ^ ({c0_size} * t + {c0_weight} * w + {c0_value} * ξ)) ^ 2 ∧
  N ^ t * ((N ^ w) ^ 2 * (N ^ ξ) ^ 2) = (N ^ ({c1_size} * t + {c1_weight} * w + {c1_value} * ξ)) ^ 2
""",
    rests=(ATTAINED_MEMORY_SUM,),
)

DELTA_RULE_SHARED_PROJECTION = Claim(
    name="delta_rule_shared_projection",
    used_by=("the delta_rule primitive's memory sum where keys and values read one graph input (`Dependence.across`, "
             "`provenance.correlated_operands`: read coherent, the Cauchy-Schwarz reading of "
             "`delta_rule_readout_moment`, attained over a fixed-size input; an issue over inputs whose features "
             "grow)"),
    statement=("(1) The state entry S_ij = sum_s w_s k_s[i] v_s[j] of keys and values whose fourth moments factor "
               "across the two maps, E[k_s k_r v_s v_r] = Ck_sr Cv_sr (covariances Ck, Cv across positions): exactly "
               "E[S_ij^2] = sum_{s, r} w_s w_r Ck_sr Cv_sr. (2) Deterministic: for a Gram C_sr = y_s . y_r of unit "
               "vectors y_s in R^r and weights w >= 0, sum_s w_s^2 <= w^T (C o C) w <= (sum_s w_s)^2 <= r w^T (C o C) "
               "w (w^T (C o C) w = ||sum_s w_s y_s y_s^T||_F^2, at least its diagonal's square sum, at least its "
               "trace's square / r). So over T positions of a Gram of rank r the sum is at least T^2 / r. Proved on the "
               "executed no-erase, no-decay scan (`DeltaMemory.shared_projection_state_moment`, `_state_floor`, "
               "`_read_moment`, p26 Theorem 9, Lean-only): W_k independent of W_v with covariances delta_ab sigma^2 / "
               "d, state E[S_ij^2] = sigma_k^2 sigma_v^2 w^T (C o C) w (C = Gram / d), read with an independent query "
               "E[o_j^2] = n sigma_q^2 sigma_k^2 sigma_v^2 w^T (C o C) w, and w^T (C o C) w >= (sum w)^2 / d for any "
               "weights (erasing or decayed scans not covered). Refereed (P52), not proved here: i.i.d. unit inputs of "
               "second moment M give E[w^T (C o C) w] = H2 + tr(M^2) (H1^2 - H2) (H1, H2 the weights' sum and sum of "
               "squares), (1 - 1/d) H2 + H1^2 / d on the sphere."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (T : ℕ) (w : Fin T → ℝ) (k v : Fin T → Ω → ℝ) (Ck Cv : Fin T → Fin T → ℝ),
  ∀ (hr_integrable : ∀ s r, Integrable (fun ω => k s ω * k r ω * (v s ω * v r ω)) volume),
  (∀ s r, ∫ ω, k s ω * k r ω * (v s ω * v r ω) = Ck s r * Cv s r) →
  ∫ ω, (∑ s, w s * k s ω * v s ω) ^ 2 = ∑ s, ∑ r, w s * w r * (Ck s r * Cv s r)) ∧
∀ (T r : ℕ) (w : Fin T → ℝ) (y : Fin T → Fin r → ℝ) (C : Fin T → Fin T → ℝ),
  (∀ s, 0 ≤ w s) → (∀ s, ∑ i, y s i ^ 2 = 1) → ∀ (hd_gram_matrix : ∀ s t, C s t = ∑ i, y s i * y t i),
  ∑ s, w s ^ 2 ≤ ∑ s, ∑ t, w s * w t * C s t ^ 2 ∧
  ∑ s, ∑ t, w s * w t * C s t ^ 2 ≤ (∑ s, w s) ^ 2 ∧
  (∑ s, w s) ^ 2 ≤ r * ∑ s, ∑ t, w s * w t * C s t ^ 2
""",
)

DELTA_RULE_SELF_READ = Claim(
    name="delta_rule_self_read",
    used_by=("the delta_rule primitive's key sum with q and k one tensor (or coherent at init): read aligned in the "
             "forward and backward (the own position's score ||k||^2); write/erasure path noncancellation fails at "
             "beta ||k||^2 = 1"),
    statement=("One step of the scan as executed (`delta_rule_unroll`'s), S'[i, j] = alpha_i S_ij - e beta k_i "
               "sum_l k_l alpha_l S_lj + beta k_i v_j, read by the key itself: exactly sum_i k_i S'[i, j] = (1 - e "
               "theta) sum_l k_l alpha_l S_lj + theta v_j with theta = beta ||k||^2 (p26 Theorem 7, for any decay, "
               "state and erasure switch). So with q = k the read's own position enters with the aligned score "
               "||k||^2 and the earlier positions through k . alpha (.) S; with erasure and theta = 1 (no write "
               "strength and a unit key) o_t = v_t at every step (corollary, not in the Lean statement: the read does "
               "not depend on the keys, whose gradient is zero). Deterministic; on the executed scan: "
               "`DeltaMemory.deltaRuleScan_self_read`."),
    terms=(),
    lean_identity="""
∀ (n m : ℕ) (e β : ℝ) (α k : Fin n → ℝ) (v : Fin m → ℝ) (S : Fin n → Fin m → ℝ) (j : Fin m),
  ∑ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j)
      = (1 - e * β * ∑ i, k i ^ 2) * ∑ l, k l * (α l * S l j) + β * (∑ i, k i ^ 2) * v j ∧
  (e = 1 → β * ∑ i, k i ^ 2 = 1 →
    ∑ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j) = v j)
""",
)

DELTA_RULE_BACKWARD_QUERY = Claim(
    name="delta_rule_backward_query",
    bounds=Bounds.EXACT,
    used_by="the delta_rule primitive's backward (the query's gradient)",
    statement=("The read o = S^T q as executed has the query gradient dq = S do: the derivative at 0 of "
               "t -> sum_j do_j sum_i (q_i + t u_i) S_ij is sum_i (S do)_i u_i (any S, q, u, do); and with the "
               "unrolled state of `delta_rule_unroll`, S_ij = sum_{s < t} beta_s v_s[j] P_s[i] (P_s = Phi(t, s + 1) "
               "k_s), exactly (S do)_i = sum_{s < t} beta_s (v_s . do) P_s[i]: a contraction over the m value "
               "channels (v_s . do) summed over the memory's positions. Deterministic. Exponent reading: "
               "beta + k + v + g + value_sum + memory_sum (P_s at most k_s's scale, `delta_rule_contraction`)."),
    terms=((("beta", F(1)), ("k", F(1)), ("v", F(1)), ("g", F(1)), ("value_sum", F(1)), ("memory_sum", F(1))),),
    lean_identity="""
(∀ (n m : ℕ) (S : Fin n → Fin m → ℝ) (q u : Fin n → ℝ) (dout : Fin m → ℝ),
  HasDerivAt (fun τ : ℝ => ∑ j, dout j * ∑ i, (q i + τ * u i) * S i j)
    (∑ i, (∑ j, S i j * dout j) * u i) 0) ∧
  ∀ (n m T : ℕ) (β : ℕ → ℝ) (v : ℕ → Fin m → ℝ) (P : ℕ → Fin n → ℝ) (dout : Fin m → ℝ) (i : Fin n),
    ∑ j, (∑ s ∈ Finset.range T, β s * v s j * P s i) * dout j
      = ∑ s ∈ Finset.range T, β s * (∑ j, v s j * dout j) * P s i
""",
    lean_scaling="""
∀ (N b ξk ξv γ gv gm : ℝ), 0 < N →
  N ^ b * N ^ ξk * N ^ ξv * N ^ γ * N ^ gv * N ^ gm
    = N ^ ({c0_beta} * b + {c0_k} * ξk + {c0_v} * ξv + {c0_g} * γ + {c0_value_sum} * gv + {c0_memory_sum} * gm)
""",
    rests=(ATTAINED_MEMORY_SUM,),
)

DELTA_RULE_BACKWARD_VALUE = Claim(
    name="delta_rule_backward_value",
    bounds=Bounds.EXACT,
    used_by="the delta_rule primitive's backward (the value's gradient)",
    statement=("With the read unrolled (`delta_rule_unroll`), o_t[j] = sum_s c_ts v_s[j] with the scores c_ts = "
               "beta_s (q_t . Phi(t, s + 1) k_s) (zero for s >= t), the value gradient is dv_s[j] = sum_t c_ts "
               "do_t[j]: the derivative at 0 of t -> sum_{t', j} do_t'[j] sum_s c_t's (v_s[j] + t u_s[j]) is "
               "sum_{s, j} (sum_t' c_t's do_t'[j]) u_s[j] (any scores, values, directions and output gradients). "
               "Deterministic. It is a sum over the queries that read position s (the memory) of score times "
               "gradient, so with `delta_rule_readout_moment` (scores pairwise uncorrelated at init) the exponent "
               "reading is beta + q + k + g + key_sum + memory_sum."),
    terms=((("beta", F(1)), ("q", F(1)), ("k", F(1)), ("g", F(1)), ("key_sum", F(1)), ("memory_sum", F(1))),),
    lean_identity="""
∀ (T m : ℕ) (c : Fin T → Fin T → ℝ) (v u dout : Fin T → Fin m → ℝ),
  HasDerivAt (fun τ : ℝ => ∑ t, ∑ j, dout t j * ∑ s, c t s * (v s j + τ * u s j))
    (∑ s, ∑ j, (∑ t, c t s * dout t j) * u s j) 0
""",
    lean_scaling="""
∀ (N b ξq ξk γ gk gm : ℝ), 0 < N →
  N ^ b * N ^ ξq * N ^ ξk * N ^ γ * N ^ gk * N ^ gm
    = N ^ ({c0_beta} * b + {c0_q} * ξq + {c0_k} * ξk + {c0_g} * γ + {c0_key_sum} * gk + {c0_memory_sum} * gm)
""",
    rests=(ATTAINED_MEMORY_SUM,),
)

DELTA_RULE_BACKWARD_KEY = Claim(
    name="delta_rule_backward_key",
    bounds=Bounds.UPPER,
    used_by="the delta_rule primitive's backward (the key's gradient: write path, and erasure path when e = 1)",
    statement=("One step of the scan as executed, F(k)[i, j] = alpha_i S_ij - e beta k_i sum_l k_l alpha_l S_lj + "
               "beta k_i v_j (S the previous state), paired with the state gradient G (the adjoint recurrence G_s = "
               "q_s do_s^T + A_{s+1}^T G_{s+1}, a sum over the memory's later reads, `delta_rule_contraction` for "
               "A^T), has the key gradient dk_i = beta sum_j G_ij v_j - e beta (sum_j G_ij (X^T k)_j + sum_j X_ij "
               "(G^T k)_j), X = alpha (.) S: the derivative at 0 of t -> sum_ij G_ij F(k + t u)_ij is sum_i dk_i "
               "u_i (F is quadratic in k). And dk_i^2 <= 2 (write_i^2 + erase_i^2) for the two paths (no "
               "cancellation is assumed, so the max of the two readings bounds the gradient up to a constant). "
               "Deterministic. Exponent reading, with G's scale q + g + memory_sum and the state's from "
               "`delta_rule_state_bound`: write beta + q + v + g + value_sum + memory_sum; erasure the write's times "
               "beta ||k||^2 (beta + 2 k + key_sum) times the memory's sum again: 2 beta + q + 2 k + v + g + "
               "value_sum + key_sum + 2 memory_sum (at most the write's while the memory is fixed, by "
               "`delta_rule_contraction`'s condition)."),
    terms=((("beta", F(1)), ("q", F(1)), ("v", F(1)), ("g", F(1)), ("value_sum", F(1)), ("memory_sum", F(1))),
           (("beta", F(2)), ("q", F(1)), ("k", F(2)), ("v", F(1)), ("g", F(1)), ("value_sum", F(1)),
            ("key_sum", F(1)), ("memory_sum", F(2)))),
    counts=(),                          # the *_sum arguments are sum gains, not counts
    terms_kind="bound",
    lean_identity="""
∀ (n m : ℕ) (e β : ℝ) (α k u : Fin n → ℝ) (v : Fin m → ℝ) (S G : Fin n → Fin m → ℝ),
  HasDerivAt (fun τ : ℝ => ∑ i, ∑ j, G i j *
      (α i * S i j - e * β * (k i + τ * u i) * ∑ l, (k l + τ * u l) * (α l * S l j) + β * (k i + τ * u i) * v j))
    (∑ i, (β * ∑ j, G i j * v j
        - e * β * (∑ j, G i j * ∑ l, k l * (α l * S l j) + α i * ∑ j, S i j * ∑ l, G l j * k l)) * u i) 0 ∧
  ∀ i, (β * ∑ j, G i j * v j
        - e * β * (∑ j, G i j * ∑ l, k l * (α l * S l j) + α i * ∑ j, S i j * ∑ l, G l j * k l)) ^ 2
      ≤ 2 * ((β * ∑ j, G i j * v j) ^ 2
        + (e * β * (∑ j, G i j * ∑ l, k l * (α l * S l j) + α i * ∑ j, S i j * ∑ l, G l j * k l)) ^ 2)
""",
    lean_scaling="""
∀ (N b ξq ξk ξv γ gv gk gm : ℝ), 0 < N →
  N ^ b * N ^ ξq * N ^ ξv * N ^ γ * N ^ gv * N ^ gm
    = N ^ ({c0_beta} * b + {c0_q} * ξq + {c0_v} * ξv + {c0_g} * γ + {c0_value_sum} * gv + {c0_memory_sum} * gm) ∧
  (N ^ b * N ^ ξq * N ^ ξv * N ^ γ * N ^ gv * N ^ gm) * (N ^ b * (N ^ ξk) ^ 2 * N ^ gk * N ^ gm)
    = N ^ ({c1_beta} * b + {c1_q} * ξq + {c1_k} * ξk + {c1_v} * ξv + {c1_g} * γ + {c1_value_sum} * gv
        + {c1_key_sum} * gk + {c1_memory_sum} * gm)
""",
    rests=(ATTAINED_SCAN_GRADIENT,),
)

DELTA_RULE_BACKWARD_BETA = Claim(
    name="delta_rule_backward_beta",
    bounds=Bounds.UPPER,
    used_by="the delta_rule primitive's backward (the write strength's gradient: write path, and erasure path)",
    statement=("One step of the scan, F(beta) = alpha (.) S - e beta k (k^T (alpha (.) S)) + beta k v^T, is affine in "
               "beta: the derivative at 0 of t -> sum_ij G_ij F(beta + t)_ij is sum_ij G_ij (k_i v_j - e k_i sum_l "
               "k_l alpha_l S_lj) = (G^T k) . (v - e X^T k), the error of the value against the state's prediction "
               "at k (the delta rule as an inner gradient step). And its square is at most 2 ((G^T k . v)^2 + "
               "(e G^T k . X^T k)^2). Deterministic. Exponent reading (beta per head: the gradient sums over the n "
               "key and m value channels): write q + k + v + g + key_sum + value_sum + memory_sum; erasure the "
               "write's times beta + 2 k + key_sum + memory_sum."),
    terms=((("q", F(1)), ("k", F(1)), ("v", F(1)), ("g", F(1)), ("key_sum", F(1)), ("value_sum", F(1)),
            ("memory_sum", F(1))),
           (("beta", F(1)), ("q", F(1)), ("k", F(3)), ("v", F(1)), ("g", F(1)), ("key_sum", F(2)),
            ("value_sum", F(1)), ("memory_sum", F(2)))),
    counts=(),                          # the *_sum arguments are sum gains, not counts
    terms_kind="bound",
    lean_identity="""
∀ (n m : ℕ) (e β : ℝ) (α k : Fin n → ℝ) (v : Fin m → ℝ) (S G : Fin n → Fin m → ℝ),
  HasDerivAt (fun τ : ℝ => ∑ i, ∑ j, G i j *
      (α i * S i j - e * (β + τ) * k i * ∑ l, k l * (α l * S l j) + (β + τ) * k i * v j))
    (∑ i, ∑ j, G i j * (k i * v j - e * k i * ∑ l, k l * (α l * S l j))) 0 ∧
  (∑ i, ∑ j, G i j * (k i * v j - e * k i * ∑ l, k l * (α l * S l j))) ^ 2
    ≤ 2 * ((∑ i, ∑ j, G i j * (k i * v j)) ^ 2 + (∑ i, ∑ j, G i j * (e * k i * ∑ l, k l * (α l * S l j))) ^ 2)
""",
    lean_scaling="""
∀ (N b ξq ξk ξv γ gk gv gm : ℝ), 0 < N →
  N ^ ξq * N ^ ξk * N ^ ξv * N ^ γ * N ^ gk * N ^ gv * N ^ gm
    = N ^ ({c0_q} * ξq + {c0_k} * ξk + {c0_v} * ξv + {c0_g} * γ + {c0_key_sum} * gk + {c0_value_sum} * gv
        + {c0_memory_sum} * gm) ∧
  (N ^ ξq * N ^ ξk * N ^ ξv * N ^ γ * N ^ gk * N ^ gv * N ^ gm) * (N ^ b * (N ^ ξk) ^ 2 * N ^ gk * N ^ gm)
    = N ^ ({c1_beta} * b + {c1_q} * ξq + {c1_k} * ξk + {c1_v} * ξv + {c1_g} * γ + {c1_key_sum} * gk
        + {c1_value_sum} * gv + {c1_memory_sum} * gm)
""",
    rests=(ATTAINED_SCAN_GRADIENT,),
)

DELTA_RULE_BACKWARD_DECAY = Claim(
    name="delta_rule_backward_decay",
    bounds=Bounds.UPPER,
    used_by="the delta_rule primitive's backward (the decay's gradient: per channel, or summed for a scalar gate)",
    statement=("One step of the scan is linear in the decay alpha: the derivative at 0 of t -> sum_ij G_ij "
               "F(alpha + t u)_ij is sum_i u_i sum_j S_ij (G_ij - e beta k_i sum_l k_l G_lj): the per-channel decay "
               "gradient pairs the previous state with the state gradient after the erasure, (I - e beta k k^T) G; "
               "a scalar gate (u = 1 on every channel of a head) sums it over the n channels. And each channel's "
               "square is at most 2 ((sum_j S_ij G_ij)^2 + (e beta k_i sum_j S_ij (G^T k)_j)^2). Deterministic. "
               "Exponent reading (G: q + g + memory_sum; S: beta + k + v + memory_sum, `delta_rule_state_bound`; "
               "channel_sum: the scalar gate's sum over channels, 0 per channel): write q + g + beta + k + v + "
               "value_sum + 2 memory_sum + channel_sum; erasure the write's times beta + 2 k + key_sum."),
    terms=((("q", F(1)), ("g", F(1)), ("beta", F(1)), ("k", F(1)), ("v", F(1)), ("value_sum", F(1)),
            ("memory_sum", F(2)), ("channel_sum", F(1))),
           (("q", F(1)), ("g", F(1)), ("beta", F(2)), ("k", F(3)), ("v", F(1)), ("value_sum", F(1)),
            ("key_sum", F(1)), ("memory_sum", F(2)), ("channel_sum", F(1)))),
    counts=(),                          # the *_sum arguments are sum gains, not counts
    terms_kind="bound",
    lean_identity="""
∀ (n m : ℕ) (e β : ℝ) (α k u : Fin n → ℝ) (v : Fin m → ℝ) (S G : Fin n → Fin m → ℝ),
  HasDerivAt (fun τ : ℝ => ∑ i, ∑ j, G i j *
      ((α i + τ * u i) * S i j - e * β * k i * ∑ l, k l * ((α l + τ * u l) * S l j) + β * k i * v j))
    (∑ i, u i * ∑ j, S i j * (G i j - e * β * k i * ∑ l, k l * G l j)) 0 ∧
  ∀ i, (∑ j, S i j * (G i j - e * β * k i * ∑ l, k l * G l j)) ^ 2
    ≤ 2 * ((∑ j, S i j * G i j) ^ 2 + (e * β * k i * ∑ j, S i j * ∑ l, k l * G l j) ^ 2)
""",
    lean_scaling="""
∀ (N b ξq ξk ξv γ gv gk gm gc : ℝ), 0 < N →
  N ^ ξq * N ^ γ * N ^ b * N ^ ξk * N ^ ξv * N ^ gv * (N ^ gm) ^ 2 * N ^ gc
    = N ^ ({c0_q} * ξq + {c0_g} * γ + {c0_beta} * b + {c0_k} * ξk + {c0_v} * ξv + {c0_value_sum} * gv
        + {c0_memory_sum} * gm + {c0_channel_sum} * gc) ∧
  (N ^ ξq * N ^ γ * N ^ b * N ^ ξk * N ^ ξv * N ^ gv * (N ^ gm) ^ 2 * N ^ gc) * (N ^ b * (N ^ ξk) ^ 2 * N ^ gk)
    = N ^ ({c1_q} * ξq + {c1_g} * γ + {c1_beta} * b + {c1_k} * ξk + {c1_v} * ξv + {c1_value_sum} * gv
        + {c1_key_sum} * gk + {c1_memory_sum} * gm + {c1_channel_sum} * gc)
""",
    rests=(ATTAINED_SCAN_GRADIENT,),
)

# a write's score through the later transitions Phi, read in `delta_rule_decay_weights` and `delta_rule_state_cap`
_WE_X = "(∑ i, q t i * Φ (t.val + 1) (s.val + 1) (k s) i)"
# the transitions' recursion, decay then (when erasing) erasure, as `Ops.deltaRuleStep` executes them
_PHI_STEP = """(∀ (t : Fin T) (s : ℕ) (x : Fin n → ℝ), s ≤ t.val → Φ (t.val + 1) s x =
    fun i => α t i * Φ t.val s x i - {e}β t * k t i * ∑ l, k t l * (α t l * Φ t.val s x l))"""
# the decay weights w_s = prod_{s<j<=t} a_j of `delta_rule_decay_weights`, written out in its statement
_DW_H1 = "(∑ s ∈ Finset.range (t + 1), ∏ j ∈ Finset.Ioc s t, a j)"
_DW_H2 = "(∑ s ∈ Finset.range (t + 1), (∏ j ∈ Finset.Ioc s t, a j) ^ 2)"

DELTA_RULE_DECAY_WEIGHTS = Claim(
    name="delta_rule_decay_weights",
    used_by=("defn.chain.factor (a gate factor's gap: its horizon, read Theta(1) in the chain memory's min: the "
             "weights' sum over their per-position bound, which the aligned memory sum reads, is at most "
             "1 / (1 - rho) for an erasing or non-erasing scan and a scalar or per-channel decay; their squares' "
             "sum, which the independent sum reads, is bounded in the same aligned units B^2, so in a random-key "
             "position's units only (1) (non-erasing, scalar decay) bounds it, the rest rests on `EFFECTIVE_MEMORY`. "
             "At a fixed gap the horizon is Theta(1) whatever the claim's coefficient)"),
    statement=("The decay weights of the executed scan (`Ops.deltaRuleScan`, write strength beta), over the reals. "
               "(1) Erase = false, scalar decay a_j: the read at t is sum_{s <= t} w_s beta_s v_s[j] (q_t . k_s), "
               "w_s = prod_{s < j <= t} a_j; for a_j in [0, rho], 0 <= rho < 1, H1 = sum_s w_s <= min(t + 1, "
               "1 / (1 - rho)) and H2 = sum_s w_s^2 <= H1. (2) Either erase flag, per-channel decay |alpha| <= rho "
               "< 1, and when erasing beta_s (2 - beta_s ||k_s||^2) >= 0: the read is sum_{s <= t} W_s v_s[j], "
               "W_s = beta_s (q_t . Phi(t + 1, s + 1) k_s) with Phi the transition products (which exist), and "
               "|W_s| <= B rho^(t - s) for B^2 >= beta_s^2 ||q_t||^2 ||k_s||^2, so sum_s |W_s| <= B min(t + 1, "
               "1 / (1 - rho)) and sum_s W_s^2 <= B^2 / (1 - rho). Exponent reading: 1 / (1 - rho) <= K N^g "
               "bounds these sums over B (B^2) by K N^g ((1) is B = 1). Not a float32 statement: at the shipped cap 1 - 2^-24 "
               "(`activations.DECAY_FLOAT32_GAP`) K is about 2^24, t + 1 binds at realistic lengths, and float32 "
               "rounding is of the gap's order. The contraction gap is a hypothesis on the trained decay."),
    terms=((("horizon", F(1)),),),
    lean_identity="""
(∀ (T dk dv : ℕ) (q k : Fin T → Fin dk → ℝ) (v : Fin T → Fin dv → ℝ) (β : Fin T → ℝ) (t : Fin T) (j : Fin dv),
  (∀ decay : Fin T → Fin dk → ℝ,
    Ops.deltaRuleScan false q k v decay β t j
      = ∑ s ∈ Finset.Iic t, β s * v s j * ∑ i, q t i * ((∏ p ∈ Finset.Ioc s t, decay p i) * k s i)) ∧
  (∀ a : ℕ → ℝ,
    Ops.deltaRuleScan false q k v (fun p _ => a p.val) β t j
      = ∑ s ∈ Finset.Iic t, (∏ n ∈ Finset.Ioc s.val t.val, a n) * (β s * v s j * ∑ i, q t i * k s i))) ∧
(∀ (a : ℕ → ℝ) (t : ℕ) (ρ : ℝ), ∀ (hp_effective_memory : 0 ≤ ρ), ∀ (hp_effective_memory : ρ < 1),
  ∀ (hp_effective_memory : ∀ j, 0 < j → j ≤ t → 0 ≤ a j ∧ a j ≤ ρ),
  """ + _DW_H1 + """ ≤ (t : ℝ) + 1 ∧ """ + _DW_H1 + """ ≤ 1 / (1 - ρ) ∧ """ + _DW_H2 + """ ≤ """ + _DW_H1 + """) ∧
(∀ {T n m : ℕ} (erase : Bool) (q k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ) (α : Fin T → Fin n → ℝ)
  (β : Fin T → ℝ) (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ),
  ∀ (hd_scan_transition : ∀ t x, Φ t t x = x),
  ∀ (hd_scan_transition : """ + _PHI_STEP.format(e="(if erase then 1 else 0) * ") + """),
  ∀ (t : Fin T) (ρ B : ℝ), ∀ (hp_effective_memory : 0 ≤ ρ), ∀ (hp_effective_memory : ρ < 1),
    ∀ (hd_entry_envelope : 0 ≤ B), ∀ (hp_effective_memory : ∀ s i, |α s i| ≤ ρ),
    ∀ (hp_effective_memory : (erase = true → ∀ s, 0 ≤ β s * (2 - β s * ∑ i, k s i ^ 2))),
    ∀ (hd_entry_envelope : ∀ s, s ≤ t → β s ^ 2 * (∑ i, q t i ^ 2) * ∑ i, k s i ^ 2 ≤ B ^ 2),
    (∀ j, Ops.deltaRuleScan erase q k v α β t j =
      ∑ s : Fin T, if s ≤ t then β s * """ + _WE_X + """ * v s j else 0) ∧
    (∀ s, ∀ (hd_causal_position : s ≤ t), |β s * """ + _WE_X + """| ≤ B * ρ ^ (t.val - s.val)) ∧
    ∑ s : Fin T, (if s ≤ t then |β s * """ + _WE_X + """| else 0) ≤ B * ((t.val : ℝ) + 1) ∧
    ∑ s : Fin T, (if s ≤ t then |β s * """ + _WE_X + """| else 0) ≤ B / (1 - ρ) ∧
    ∑ s : Fin T, (if s ≤ t then (β s * """ + _WE_X + """) ^ 2 else 0) ≤ B ^ 2 / (1 - ρ)) ∧
(∀ {T n : ℕ} (erase : Bool) (k α : Fin T → Fin n → ℝ) (β : Fin T → ℝ), ∃ Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ,
  (∀ t x, Φ t t x = x) ∧ """ + _PHI_STEP.format(e="(if erase then 1 else 0) * ") + """)
""",
    lean_scaling="""
∀ (N g ρ K B S₁ S₂ : ℝ), 0 < B →
  ∀ (hp_effective_memory : 1 / (1 - ρ) ≤ K * N ^ g), S₁ ≤ B / (1 - ρ) → S₂ ≤ B ^ 2 / (1 - ρ) →
  S₁ / B ≤ K * N ^ ({c0_horizon} * g) ∧ S₂ / B ^ 2 ≤ K * N ^ ({c0_horizon} * g)
""",
    rests=(EFFECTIVE_MEMORY,),
)

SHORTCONV_WINDOW = Claim(
    name="shortconv_window",
    bounds=Bounds.UPPER,
    used_by=("the shortconv primitive's forward (y_t = sum_{j<K} w_j x_{t-j}: the window of past inputs), backward "
             "(the transposed convolution dx_s = sum_{j<K} w_j g_{s+j}: the window of later output gradients) and "
             "delta (a change of the input or of the weights through the same window)"),
    statement=("A window sum o = sum_{j<K} w_j u_j of one channel's K taps w (the short causal convolution "
               "`primitives.shortconv.short_conv`, zero-padded: u_j = x_{t-j}, 0 before the first position; its "
               "input gradient, the transposed convolution, is the same sum over u_j = g_{t+j}). (1) For random taps "
               "at init, pairwise orthogonal (E[w_j w_j'] = 0 for j != j', e.g. independent mean-zero) of second "
               "moment s^2, the tap vector independent of the window vector, all in L^2: exactly E[o^2] = s^2 "
               "sum_j E[u_j^2]; the window's correlation across positions does not enter (the random taps "
               "decorrelate it). (2) Deterministic, any taps and window: o^2 <= (sum_j w_j^2)(sum_j u_j^2) "
               "(Cauchy-Schwarz), attained for taps aligned with the window (grown taps). Exponent reading with "
               "K = N^taps, taps of scale N^sigma, window entries N^x: sigma + taps + x (aligned) or sigma + taps/2 "
               "+ x (random taps). K is fixed for a short convolution, so both read sigma + x: the op passes its "
               "input's scale times its taps'."),
    terms=((("sigma", F(1)), ("taps", F(1)), ("x", F(1))), (("sigma", F(1)), ("taps", F(1, 2)), ("x", F(1)))),
    counts=("taps",),                   # (2) is a Cauchy-Schwarz bound: no constants
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (K : ℕ) (s : ℝ) (w u : Fin K → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (w j) 2 volume), ∀ (hr_memlp_two : ∀ j, MemLp (u j) 2 volume),
  (∀ j j', j ≠ j' → ∫ ω, w j ω * w j' ω = 0) →
  (∀ j, ∫ ω, (w j ω) ^ 2 = s ^ 2) →
  IndepFun (fun ω j => w j ω) (fun ω j => u j ω) →
  ∫ ω, (∑ j, w j ω * u j ω) ^ 2 = s ^ 2 * ∑ j, ∫ ω, (u j ω) ^ 2 ∧
  ∀ ω, (∑ j, w j ω * u j ω) ^ 2 ≤ (∑ j, (w j ω) ^ 2) * ∑ j, (u j ω) ^ 2
""",
    lean_scaling="""
∀ (N σ t ξ : ℝ), 0 < N →
  (N ^ σ) ^ 2 * (N ^ t * (N ^ t * (N ^ ξ) ^ 2)) = (N ^ ({c0_sigma} * σ + {c0_taps} * t + {c0_x} * ξ)) ^ 2 ∧
  (N ^ σ) ^ 2 * (N ^ t * (N ^ ξ) ^ 2) = (N ^ ({c1_sigma} * σ + {c1_taps} * t + {c1_x} * ξ)) ^ 2
""",
)

# the executed scan's read weights and transition products, written out in `delta_rule_state_cap`'s statement
_WE_THETA = "(2 - β s * ∑ i, k s i ^ 2)"
_WE_SURVIVE = "∑ i, (∑ l, q t l * Φ (t.val + 1) 0 (Pi.single i 1) l) ^ 2"
_WE_WRITES = ("∑ s : Fin T, (if s ≤ t then β s * " + _WE_THETA + " * " + _WE_X + " ^ 2 else 0)")
_WE_SQUARES = "∑ s : Fin T, (if s ≤ t then (β s * " + _WE_X + ") ^ 2 else 0)"

DELTA_RULE_STATE_CAP = Claim(
    name="delta_rule_state_cap",
    used_by=("no rule: the erasure's any-keys energy cap (the read's squared weights at most C ||q||^2, uniformly in "
             "T); the horizon `defn.chain.factor` reads is `delta_rule_erasure_horizon`'s"),
    statement=("Write-erasure telescoping of the executed erasing scan (`Ops.deltaRuleScan` with erase = true, decay "
               "first then erasure, A_s x = alpha_s (.) x - beta_s k_s (k_s . (alpha_s (.) x))), for any keys, "
               "queries, values, write strengths and decay, with the transition products Phi (they exist; Phi(t, t) = id, "
               "Phi(t + 1, s) = A_t Phi(t, s)). (1) The read is o_t[j] = sum_{s <= t} w_s v_s[j] with the weights "
               "w_s = beta_s (q_t . Phi(t + 1, s + 1) k_s). (2) For |alpha| <= 1, with theta_s = beta_s ||k_s||^2, "
               "sum_{s <= t} beta_s (2 - theta_s) (q_t . Phi(t + 1, s + 1) k_s)^2 + ||P^T q_t||^2 <= ||q_t||^2, P "
               "the product of the t + 1 transitions (P^T q_t read as sum_i (q_t . P e_i)^2), an equality without "
               "decay (alpha = 1): the writes' squared scores and the query's surviving read of the initial state "
               "split its energy. (3) Hence for beta_s >= 0 and beta_s <= C (2 - theta_s), sum_s w_s^2 <= C "
               "||q_t||^2, uniformly in t and in the keys; at a constant write strength b and key norm^2 c with "
               "0 < b c < 2, C = b^2 c / h with h = b c (2 - b c): sum_s w_s^2 <= (b^2 c / h) ||q_t||^2. "
               "Deterministic (I - A A^T = beta (2 - theta) k k^T + B (I - D^2) B^T >= beta (2 - theta) k k^T, "
               "telescoped over the product); no assumption on the keys' law. The weights are the scores of "
               "`delta_rule_unroll`. (4) For values independent of the keys, queries, decay and write strengths (fixed in "
               "the statement, so the weights are), "
               "pairwise orthogonal across positions in L^2 (E[v_s[j] v_s'[j]] = 0, e.g. independent mean-zero) of "
               "second moment nu2 per entry: exactly E[o_t[j]^2] = nu2 sum_s w_s^2, at most nu2 C ||q_t||^2, "
               "i.e. nu2 b^2 c ||q_t||^2 / h at a constant write strength (nu2 is the per-entry value second moment, "
               "w_s carries beta_s: the units of one entry's read, not of a state normalised by beta ||k||^2). "
               "Whatever the key anisotropy or training of the keys; values aligned with the weights (trained "
               "values) are not covered, and value orthogonality fails at init wherever the input Gram across "
               "positions is Theta(1) (`UNCORRELATED_SCORES`); keys that read the values (k = sign(v)) are not "
               "covered and can exceed the cap. Exponent reading: the cap is dk / h times one random-key position's "
               "b^2 c ||q||^2 / dk, and dk <= K N^g gives dk / h <= (K / theta0^2) N^g for b c in [theta0, "
               "2 - theta0]: the energy horizon has dk's scale."),
    terms=((("key", F(1)),),),
    lean_identity="""
(∀ {T n : ℕ} (k α : Fin T → Fin n → ℝ) (β : Fin T → ℝ), ∃ Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ,
  (∀ t x, Φ t t x = x) ∧ """ + _PHI_STEP.format(e="") + """) ∧
∀ {T n m : ℕ} (q k : Fin T → Fin n → ℝ) (v : Fin T → Fin m → ℝ) (α : Fin T → Fin n → ℝ) (β : Fin T → ℝ)
  (Φ : ℕ → ℕ → (Fin n → ℝ) → Fin n → ℝ),
  ∀ (hd_scan_transition : ∀ t x, Φ t t x = x),
  ∀ (hd_scan_transition : """ + _PHI_STEP.format(e="") + """),
  ∀ t : Fin T,
    (∀ j, Ops.deltaRuleScan true q k v α β t j =
      ∑ s : Fin T, if s ≤ t then β s * """ + _WE_X + """ * v s j else 0) ∧
    ((∀ s i, |α s i| ≤ 1) → """ + _WE_WRITES + " + " + _WE_SURVIVE + """ ≤ ∑ i, q t i ^ 2) ∧
    ((∀ s i, α s i = 1) → """ + _WE_WRITES + " + " + _WE_SURVIVE + """ = ∑ i, q t i ^ 2) ∧
    (∀ C : ℝ, 0 ≤ C → (∀ s i, |α s i| ≤ 1) → (∀ s, 0 ≤ β s ∧ β s ≤ C * """ + _WE_THETA + """) →
      """ + _WE_SQUARES + """ ≤ C * ∑ i, q t i ^ 2) ∧
    (∀ b c : ℝ, (∀ s i, |α s i| ≤ 1) → (∀ s, β s = b ∧ ∑ i, k s i ^ 2 = c) → ∀ (hp_erasure_strength_band : 0 < b * c),
      ∀ (hp_erasure_strength_band : b * c < 2),
      """ + _WE_SQUARES + """ ≤ b ^ 2 * c / (b * c * (2 - b * c)) * ∑ i, q t i ^ 2) ∧
    (""" + PROBABILITY + """ (V : Fin T → Fin m → Ω → ℝ)
      (j : Fin m) (ν2 : ℝ), ∀ (hr_memlp_two : ∀ s, MemLp (V s j) 2 volume), (∀ s s', s ≠ s' →
      ∫ ω, V s j ω * V s' j ω = 0) →
      (∀ s, ∫ ω, (V s j ω) ^ 2 = ν2) →
      ∫ ω, (Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j) ^ 2 = ν2 * (""" + _WE_SQUARES + """) ∧
      ((∀ s i, |α s i| ≤ 1) → 0 ≤ ν2 → ∀ C : ℝ, 0 ≤ C →
        (∀ s, 0 ≤ β s ∧ β s ≤ C * """ + _WE_THETA + """) →
        ∫ ω, (Ops.deltaRuleScan true q k (fun s i => V s i ω) α β t j) ^ 2 ≤ ν2 * (C * ∑ i, q t i ^ 2)))
""",
    lean_scaling="""
∀ (N g dk b c Q θ₀ K : ℝ), ∀ (hr_at_least_one_term : 0 < dk), ∀ (hp_erasure_strength_band : 0 < θ₀),
  ∀ (hp_erasure_strength_band : θ₀ ≤ b * c), ∀ (hp_erasure_strength_band : b * c ≤ 2 - θ₀), dk ≤ K * N ^ g →
  b ^ 2 * c / (b * c * (2 - b * c)) * Q = dk / (b * c * (2 - b * c)) * (b ^ 2 * c * Q / dk) ∧
  dk / (b * c * (2 - b * c)) ≤ K / θ₀ ^ 2 * N ^ ({c0_key} * g)
""",
    rests=(ERASURE_STRENGTH_BAND,),
)

DELTA_RULE_ERASURE_HORIZON = Claim(
    name="delta_rule_erasure_horizon",
    bounds=Bounds.EXACT,
    used_by=("defn.chain.factor (an erasure factor's horizon dk: the chain's averaged ratio 1 - c / dk, its response "
             "at most dk / c writes in energy units; `Proofs/Recurrence/AveragedErasure.lean`'s `erasure_holds` checks "
             "that this ratio meets `Core.Memory.Holds (.horizon key)`)"),
    statement=("The executed erasing scan without decay (`Ops.deltaRuleScan` with erase = true, decay 1), keys k_t, "
               "write strengths beta_t and values v_t random, theta_t = beta_t ||k_t||^2, directions u_t = k_t / "
               "||k_t||. E_t = E||S_{t+1}[:, j]||^2, state column j's mean energy after position t (the read energy "
               "over the one-hot queries), W_t = E||beta_t k_t v_t[j]||^2 the write's. Suppose E[u u^T] = I / n "
               "(n = dk), the products u_a u_b at each position independent of every earlier position's key, value "
               "and write strength (the current value and strength unrestricted), theta in [lo, hi] with 0 < lo <= "
               "hi < 2 a.s., and L <= W_t <= H (square-integrable writes). Then with c = min(lo, 2 - hi): (1 - 2/n) "
               "E_{t-1} + L/2 <= E_t <= (1 - c/n) E_{t-1} + H/c (a chain of averaged ratio 1 - c/n), E_t <= (H/c) "
               "min(t + 1, n/c), and for n >= 2, E_t >= (L/6) min(t + 1, n): Theta(min(T, n)) writes uniformly in "
               "the count. Pointwise, ||S'||^2 = ||S||^2 - x^2 + ((1 - theta) x + beta ||k|| v[j])^2 with x = u . "
               "S[:, j]; isotropy and freshness give E x^2 = E||S[:, j]||^2 / n. Freshness against past writes is "
               "needed (on paper): a reused direction keeps one write's energy for any T, one perpendicular to the "
               "state adds a write per step. Exponent reading: the chain's unit response sum_{t <= T} (1 - c/dk)^t <= dk / c <= "
               "(K / c) N^g for dk <= K N^g: the horizon has dk's scale."),
    terms=((("key", F(1)),),),
    lean_identity=PROBABILITY + """
  {T n m : ℕ} (k : Fin T → Ω → Fin n → ℝ) (v : Fin T → Ω → Fin m → ℝ) (β : Fin T → Ω → ℝ) (lo hi L H : ℝ)
  (E : Fin m → ℕ → ℝ),
  ∀ (hr_input_width : 0 < n),
  ∀ (hr_measurable : ∀ p a, Measurable fun ω => k p ω a), ∀ (hr_measurable : ∀ p, Measurable (β p)),
  ∀ (hr_memlp_two : ∀ p i j, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 volume),
  ∀ (hp_isotropic_erasure_keys : ∀ p a b, ∫ ω, k p ω a / Real.sqrt (∑ l, k p ω l ^ 2) *
    (k p ω b / Real.sqrt (∑ l, k p ω l ^ 2)) = if a = b then 1 / (n : ℝ) else 0),
  ∀ (hp_fresh_erasure_keys : ∀ (p : Fin T) (a b : Fin n),
    IndepFun (fun ω (s : Fin T) => if s < p then (k s ω, v s ω, β s ω) else 0)
      (fun ω => k p ω a / Real.sqrt (∑ l, k p ω l ^ 2) * (k p ω b / Real.sqrt (∑ l, k p ω l ^ 2))) volume),
  ∀ (hp_erasure_strength_band : 0 < lo), ∀ (hp_erasure_strength_band : lo ≤ hi),
  ∀ (hp_erasure_strength_band : hi < 2),
  ∀ (hp_erasure_strength_band : ∀ p, ∀ᵐ ω, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi),
  ∀ (hp_erasure_strength_band : 0 ≤ L),
  ∀ (hp_erasure_strength_band : ∀ p j, L ≤ ∫ ω, ∑ i, (β p ω * k p ω i * v p ω j) ^ 2 ∧
    ∫ ω, ∑ i, (β p ω * k p ω i * v p ω j) ^ 2 ≤ H),
  ∀ (hd_scan_state : ∀ j, E j 0 = 0),
  ∀ (hd_scan_state : ∀ (t : Fin T) j, E j (t.val + 1) = ∫ ω, ∑ i, (Ops.deltaRuleScan true
    (fun _ l => if l = i then 1 else 0) (fun s => k s ω) (fun s => v s ω) (fun _ _ => 1) (fun s => β s ω) t j) ^ 2),
  ∀ j (t : Fin T),
    ((1 - 2 / (n : ℝ)) * E j t.val + L / 2 ≤ E j (t.val + 1) ∧
      E j (t.val + 1) ≤ (1 - min lo (2 - hi) / n) * E j t.val + H / min lo (2 - hi)) ∧
    E j (t.val + 1) ≤ H / min lo (2 - hi) * min ((t.val : ℝ) + 1) (n / min lo (2 - hi)) ∧
    ∀ (hd_two_key_channels : 2 ≤ n), L / 6 * min ((t.val : ℝ) + 1) n ≤ E j (t.val + 1)
""",
    lean_scaling="""
∀ (N g dk c K : ℝ), ∀ (hr_at_least_one_term : 1 ≤ dk), ∀ (hp_erasure_strength_band : 0 < c),
  ∀ (hp_erasure_strength_band : c ≤ 1), ∀ (hd_key_size : dk ≤ K * N ^ g), ∀ T : ℕ,
  ∑ t ∈ Finset.range (T + 1), (1 - c / dk) ^ t ≤ K / c * N ^ ({c0_key} * g)
""",
    rests=(FRESH_ERASURE_KEYS, ISOTROPIC_ERASURE_KEYS, ERASURE_STRENGTH_BAND),
)

BOUNDED_DECAY_FORWARD = Claim(
    name="bounded_decay_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (act, bounded_decay: the capped decay gate in `activations`; the real-valued core below "
             "supplies its scale and the |g_min| / 4 bound used by the act delta and backward readings)"),
    statement=("The gate as executed (`Ops.boundedDecay`: min(exp(-5 sigmoid(x)), 1 - 2^-24), the shipped g_min = -5 "
               "and float32 cap) lies in [exp(-5), 1]. For any g_min <= 0, the uncapped core h(x) = "
               "exp(g_min sigmoid(x)) lies in [exp(g_min), 1] and has derivative magnitude at most |g_min| / 4 (the "
               "executed backward's bound is `act_backward`'s; the cap's contraction gap is a Python certificate, "
               "`activations.Float32Contraction`)."),
    terms=((),),
    lean_identity="""
(∀ x : ℝ, Real.exp (-5) ≤ Ops.boundedDecay x ∧ Ops.boundedDecay x ≤ 1) ∧
∀ (gmin : ℝ), ∀ (hf_decay_log_floor : gmin ≤ 0), ∀ x : ℝ,
  Real.exp gmin ≤ Real.exp (gmin * (1 / (1 + Real.exp (-x)))) ∧
  Real.exp (gmin * (1 / (1 + Real.exp (-x)))) ≤ 1 ∧
  HasDerivAt (fun y : ℝ => Real.exp (gmin * (1 / (1 + Real.exp (-y)))))
    (gmin * ((1 / (1 + Real.exp (-x))) * (1 - 1 / (1 + Real.exp (-x))))
      * Real.exp (gmin * (1 / (1 + Real.exp (-x))))) x ∧
  |gmin * ((1 / (1 + Real.exp (-x))) * (1 - 1 / (1 + Real.exp (-x))))
      * Real.exp (gmin * (1 / (1 + Real.exp (-x))))| ≤ |gmin| / 4
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

CLAIMS = (DELTA_RULE_UNROLL, DELTA_RULE_CONTRACTION, DELTA_RULE_STATE_BOUND, DELTA_RULE_READOUT_MOMENT,
          DELTA_RULE_SHARED_PROJECTION, DELTA_RULE_SELF_READ, DELTA_RULE_BACKWARD_QUERY, DELTA_RULE_BACKWARD_VALUE,
          DELTA_RULE_BACKWARD_KEY, DELTA_RULE_BACKWARD_BETA, DELTA_RULE_BACKWARD_DECAY, DELTA_RULE_DECAY_WEIGHTS,
          DELTA_RULE_STATE_CAP, DELTA_RULE_ERASURE_HORIZON, SHORTCONV_WINDOW,
          BOUNDED_DECAY_FORWARD)

# the executed-scan theorems (Proofs/Recurrence/) that apply the claims above to `Ops.deltaRuleScan`, with witnesses
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"DeltaMemory.{name}" for name in (
    "deltaRuleScan_self_read", "deltaRuleScan_self_read_eq_value", "deltaRuleScan_self_read_witness",
    "gramQuad_ge_sq_sum_div", "gramQuad_bounds", "gramQuad_witness", "shared_projection_state_moment",
    "shared_projection_state_floor", "shared_projection_read_moment", "shared_projection_witness",
    "shared_projection_read_witness", "erasure_state_energy", "erasure_state_energy_witness",
    "erasure_predict_sigma", "erasure_predict_sigma_witness", "erase_step_mean", "erase_step_mean_witness",
    "Averaged.erasure_step", "Averaged.erasure_chain", "Averaged.erasure_holds", "Averaged.erasure_memory_sound",
    "Averaged.erasure_chain_witness"))

# Attainment of the terms the delta_rule / shortconv / bounded_decay rules return (`positivity.ATTAINS`; keys as the
# instrumentation of tests/test_claims_positivity.py derives them).
_SCORES = ("the CLT reading of the read's sums at init assumes uncorrelated scores (stated); keys and values of one "
           "input meet across positions (delta_rule_shared_projection: T^2 / r over a stream of rank r) and are read "
           "coherent (tests/test_recurrence.py::test_keys_and_values_of_one_input_read_coherent_along_width)")
_CONTRACTED = ("Phi(t, s) carries k_s at most at its own norm (delta_rule_contraction): the reading is attained while "
               "the decay over the effective memory is Theta(1) (stated: effective memory)")
_COHERENT_KEYS = ("the coherent reading of the key-channel sum (q and k one tensor or coherent at init); for "
                  "independent q, k it coincides with the CLT term")
_FIRST_ORDER = "one input's first-order change through the read (stated: first-order change)"
_ALIGNED = "assumed alignment of the changed sums (activation_alignment aligned)"
_ERASURE = ("erasure path: at most the write path's while the memory is fixed (delta_rule_contraction's condition); "
            "the two paths are bounded separately (dk^2 <= 2 (write^2 + erase^2)); attained under the stated "
            "write/erasure path noncancellation")
_DECAY_CHANGE = ("a decay change rescales the state at every step of the memory: read with the state's bound "
                 "(delta_rule_state_bound, an upper bound) and the memory's sum taken twice")
_TRAINING_SUMS = "training-scale gradient: the backward sums are assumed aligned (gradient_scale training)"
_WRITE_PATH = ("the write path (delta_rule_backward_key / _beta bound the gradient by the two paths up to a constant, "
               "an upper bound)")
_WINDOW_CS = ("the aligned window reading (Cauchy-Schwarz), equal to the random-taps term for a fixed kernel; for a "
              "change backpropagated through the taps an operator-norm-like bound")
_RANDOM_TAPS_CHANGE = ("random taps on the input's change: shortconv_window (1) is exact only for a change independent "
                       "of the taps (no part built through them), which training breaks (an assumption)")
# the memory sums and the gradient paths: attained under their stated readings (`READINGS`)
_READ_BY_CLAIM = {**dict.fromkeys(("delta_rule_readout_moment", "delta_rule_state_bound"), ATTAINED_MEMORY_SUM),
                  **dict.fromkeys(("delta_rule_backward_key", "delta_rule_backward_beta", "delta_rule_backward_decay"),
                                  ATTAINED_SCAN_GRADIENT)}


def _given(claim: str) -> str:
    return f"conditional: {claim} given {_READ_BY_CLAIM[claim].name}"


_OWN_TAPS = ("a training statement: the taps' own update acting on the window it was built from (aligned over the "
             "taps; for a fixed kernel the same exponent either way)")
_GROWN_TAPS = "a training statement: the accumulated tap updates aligned with the window (Cauchy-Schwarz bound)"

ATTAINS_ENTRIES: dict = {
    ('act', 'backward', 'act_backward', 0, 'bounded_decay: in0: g'):
        f'conditional: act_bounded_decay_backward_lower given {ATTAINED_GATE_GRADIENT.name}',
    ('act', 'delta', 'act_lipschitz', 0, 'bounded_decay: dx0'):
        f'conditional: act_lipschitz given {ATTAINED_GATE_CHANGE.name}',
    ('act', 'forward', 'bounded_decay_forward', 0, 'bounded_decay: 1'):
        'lower: bounded_decay_forward',
    ('delta_rule', 'backward', 'delta_rule_backward_beta', 0, 'in_beta: g+gain+gain+x_k+x_q+x_v'):
        _given('delta_rule_backward_beta'),
    ('delta_rule', 'backward', 'delta_rule_backward_beta', 1, 'in_beta: g+2*gain+gain+x_beta+3*x_k+x_q+x_v'):
        _given('delta_rule_backward_beta'),
    ('delta_rule', 'backward', 'delta_rule_backward_decay', 0, 'in_decay: g+gain+x_beta+x_k+x_q+x_v'):
        _given('delta_rule_backward_decay'),
    ('delta_rule', 'backward', 'delta_rule_backward_decay', 1, 'in_decay: g+gain+gain+2*x_beta+3*x_k+x_q+x_v'):
        _given('delta_rule_backward_decay'),
    ('delta_rule', 'backward', 'delta_rule_backward_key', 0, 'in_k: g+gain+x_beta+x_q+x_v'):
        _given('delta_rule_backward_key'),
    ('delta_rule', 'backward', 'delta_rule_backward_key', 1, 'in_k: g+gain+gain+2*x_beta+2*x_k+x_q+x_v'):
        _given('delta_rule_backward_key'),
    ('delta_rule', 'backward', 'delta_rule_backward_query', 0, 'in_q: g+gain+x_beta+x_k+x_v'):
        Typed(ATTAINED_MEMORY_SUM, _CONTRACTED),
    ('delta_rule', 'backward', 'delta_rule_backward_value', 0, 'in_v: g+gain+x_beta+x_k+x_q'):
        Typed(ATTAINED_MEMORY_SUM, _CONTRACTED),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_q: g+gain+x_beta+x_k+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_k: g+gain+gain+2*x_beta+2*x_k+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_k: g+gain+x_beta+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_v: g+gain+x_beta+x_k+x_q'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_beta: g+2*gain+gain+x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_beta: g+gain+gain+x_k+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_decay: g+gain+gain+2*x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 0, 'in_decay: g+gain+x_beta+x_k+x_q+x_v'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, _TRAINING_SUMS),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_q: g+gain+x_beta+x_k+x_v'):
        'exact',
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_k: g+gain+gain+2*x_beta+2*x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _ERASURE),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_k: g+gain+x_beta+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _WRITE_PATH),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_v: g+gain+x_beta+x_k+x_q'):
        'exact',
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_beta: g+2*gain+gain+x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _ERASURE),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_beta: g+gain+gain+x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _WRITE_PATH),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_decay: g+gain+gain+2*x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _ERASURE),
    ('delta_rule', 'backward', 'equicorrelated_sum', 1, 'in_decay: g+gain+x_beta+x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _WRITE_PATH),
    **{('delta_rule', 'delta', 'delta_rule_state_bound', 0, role): _given('delta_rule_state_bound')
       for role in ('dx_k+2*gain+2*x_beta+2*x_k+x_q+x_v', 'dx_beta+2*gain+x_beta+3*x_k+x_q+x_v',
                    'dx_decay+gain+x_beta+x_k+x_q+x_v')},
    # the read's position sum (a factor of every read term): the aligned bound, or the CLT reading
    **{('delta_rule', direction, 'delta_rule_readout_moment', term, role): _given('delta_rule_readout_moment')
       for direction, roles in (
           ('delta', ('dx_q+gain+x_beta+x_k+x_v', 'dx_k+2*gain+2*x_beta+2*x_k+x_q+x_v', 'dx_k+gain+x_beta+x_q+x_v',
                      'dx_v+gain+x_beta+x_k+x_q', 'dx_beta+2*gain+x_beta+3*x_k+x_q+x_v', 'dx_beta+gain+x_k+x_q+x_v',
                      'dx_decay+gain+x_beta+x_k+x_q+x_v')),
           ('backward', ('in_q: g+gain+x_beta+x_k+x_v', 'in_k: g+gain+gain+2*x_beta+2*x_k+x_q+x_v',
                         'in_k: g+gain+x_beta+x_q+x_v', 'in_v: g+gain+x_beta+x_k+x_q',
                         'in_beta: g+2*gain+gain+x_beta+3*x_k+x_q+x_v', 'in_beta: g+gain+gain+x_k+x_q+x_v',
                         'in_decay: g+gain+gain+2*x_beta+3*x_k+x_q+x_v', 'in_decay: g+gain+x_beta+x_k+x_q+x_v')))
       for term in (0, 1) for role in roles},
    **{('delta_rule', 'forward', 'delta_rule_readout_moment', term, 'gain+x_beta+x_k+x_q+x_v'):
       _given('delta_rule_readout_moment') for term in (0, 1)},
    ('delta_rule', 'delta', 'delta_rule_unroll', 0, 'dx_q+gain+x_beta+x_k+x_v'):
        'upper_only: ' + _FIRST_ORDER + '; ' + _ALIGNED,
    ('delta_rule', 'delta', 'delta_rule_unroll', 0, 'dx_k+gain+x_beta+x_q+x_v'):
        'upper_only: ' + _FIRST_ORDER + '; ' + _ALIGNED,
    ('delta_rule', 'delta', 'delta_rule_unroll', 0, 'dx_v+gain+x_beta+x_k+x_q'):
        'upper_only: ' + _FIRST_ORDER + '; ' + _ALIGNED,
    ('delta_rule', 'delta', 'delta_rule_unroll', 0, 'dx_beta+gain+x_k+x_q+x_v'):
        'upper_only: ' + _FIRST_ORDER + '; ' + _ALIGNED,
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_q+gain+x_beta+x_k+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_k+2*gain+2*x_beta+2*x_k+x_q+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_k+gain+x_beta+x_q+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_v+gain+x_beta+x_k+x_q'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_beta+2*gain+x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_beta+gain+x_k+x_q+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 0, 'dx_decay+gain+x_beta+x_k+x_q+x_v'):
        Typed(ATTAINED_ALIGNMENT, _ALIGNED),
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_q+gain+x_beta+x_k+x_v'):
        'exact',
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_k+2*gain+2*x_beta+2*x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _ERASURE),
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_k+gain+x_beta+x_q+x_v'):
        'exact',
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_v+gain+x_beta+x_k+x_q'):
        'exact',
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_beta+2*gain+x_beta+3*x_k+x_q+x_v'):
        Typed(ATTAINED_SCAN_GRADIENT, _ERASURE),
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_beta+gain+x_k+x_q+x_v'):
        'exact',
    ('delta_rule', 'delta', 'equicorrelated_sum', 1, 'dx_decay+gain+x_beta+x_k+x_q+x_v'):
        'upper_only: ' + _DECAY_CHANGE,
    ('delta_rule', 'forward', 'delta_rule_unroll', 0, 'gain+x_beta+x_k+x_q+x_v'):
        'upper_only: ' + _CONTRACTED + '; ' + _SCORES,
    ('delta_rule', 'forward', 'equicorrelated_sum', 0, 'gain+x_beta+x_k+x_q+x_v'):
        'upper_only: ' + _COHERENT_KEYS,
    ('delta_rule', 'forward', 'equicorrelated_sum', 1, 'gain+x_beta+x_k+x_q+x_v'):
        'exact',
    ('shortconv', 'backward', 'shortconv_window', 0, 'in0: g+grown'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'backward', 'shortconv_window', 1, 'in0: g+sigma'):
        'exact',
    ('shortconv', 'delta', 'shortconv_window', 0, 'dx0+grown'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'delta', 'shortconv_window', 0, 'dx0+sigma'):
        'upper_only: ' + _WINDOW_CS,
    ('shortconv', 'delta', 'shortconv_window', 0, 'mu+x0'):
        'upper_only: ' + _OWN_TAPS,
    ('shortconv', 'delta', 'shortconv_window', 1, 'dx0+grown'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'delta', 'shortconv_window', 0, 'emit prop_grown: dx0+grown'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'delta', 'shortconv_window', 1, 'emit prop_grown: dx0+grown'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'delta', 'shortconv_window', 1, 'dx0+sigma'):
        'upper_only: ' + _RANDOM_TAPS_CHANGE,
    # the same terms of a grown-map change sent through the random taps to "prop"
    ('shortconv', 'delta', 'shortconv_window', 0, 'emit prop: dx0+sigma'):
        'upper_only: ' + _WINDOW_CS,
    ('shortconv', 'delta', 'shortconv_window', 1, 'emit prop: dx0+sigma'):
        'upper_only: ' + _RANDOM_TAPS_CHANGE,
    ('shortconv', 'delta', 'shortconv_window', 1, 'mu+x0'):
        'upper_only: ' + _OWN_TAPS,
    # zero-init taps: the forward is their grown part alone
    ('shortconv', 'forward', 'shortconv_window', 0, 'grown+x0'):
        'upper_only: ' + _GROWN_TAPS,
    ('shortconv', 'forward', 'shortconv_window', 1, 'sigma+x0'):
        'exact',
    ('shortconv', 'param_activation', 'passthrough', 0, 'x0'):
        'exact',
}


def _terms(role: str) -> tuple[str, list[str]]:
    prefix, sep, body = role.rpartition(": ")
    return prefix + sep, body.split("+")


def _name(term: str) -> str:
    return term.rpartition("*")[2]


def _without_beta(role: str) -> str | None:
    """A delta-rule role at beta = 1: no x_beta term, and no gradient or change of beta (None)."""
    prefix, terms = _terms(role)
    if prefix.startswith("in_beta") or terms[0] == "dx_beta":
        return None
    return prefix + "+".join(term for term in terms if _name(term) != "x_beta")


def _per_head_decay(role: str) -> str:
    """A delta-rule role with one decay per head: the decay's gradient also sums over the key channels
    (`defn.scan.SUMMED` channel_sum), one more gain on its first gain slot (absent where only one gain shows)."""
    prefix, terms = _terms(role)
    if not prefix.startswith("in_decay"):
        return role
    first = next(i for i, term in enumerate(terms) if _name(term) == "gain")
    if sum(_name(term) == "gain" for term in terms) == 1:
        return prefix + "+".join(terms[:first] + ["gain"] + terms[first:])
    count = int(terms[first].rpartition("*")[0] or 1)
    return prefix + "+".join(terms[:first] + [f"{count + 1}*gain"] + terms[first + 1:])


def _variant(role: str, no_beta: bool, per_head: bool) -> str | None:
    role = _per_head_decay(role) if per_head else role
    return _without_beta(role) if no_beta else role


# without beta (beta = 1), with a per-head decay, or both: the same readings
ATTAINS_ENTRIES.update({(kind, direction, source, term, new): how
                        for (kind, direction, source, term, role), how in list(ATTAINS_ENTRIES.items())
                        if kind == "delta_rule"
                        for no_beta, per_head in ((True, False), (False, True), (True, True))
                        if (new := _variant(role, no_beta, per_head)) not in (None, role)})

# what the conditional rows rest on (`positivity.READINGS`)
READINGS = {**{key: _READ_BY_CLAIM[key[2]] for key in ATTAINS_ENTRIES if key[2] in _READ_BY_CLAIM},
            ('act', 'backward', 'act_backward', 0, 'bounded_decay: in0: g'): ATTAINED_GATE_GRADIENT,
            ('act', 'delta', 'act_lipschitz', 0, 'bounded_decay: dx0'): ATTAINED_GATE_CHANGE}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
