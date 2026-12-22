"""Rule-level per-op bundles derived from claims: attention with random weights (`AttendClaims`), the residual stack over
L blocks with its depth sums (`ResidualClaims`), and the deep rule-level corollary restated with them.

Lean: statements generated into `formal/TensorEngine/Generated/RuleBundles.lean`; proofs in
`formal/TensorEngine/Proofs/RuleBundles.lean` (lemmas under `formal/TensorEngine/Proofs/RuleBundles/`, namespace
`TensorEngine.Rules.Bundles`). Formalization round 4.

Semantics (Link3's, see `Proofs/RuleCheck/Link3.lean`): along a ray of the scaling axes, for each N a probability space
carries the network's randomness; a tensor's quantity is its expected mean square, a change's the expected mean square of
the change of the executed op when its inputs move by their channel-c changes. `AttendClaims` / `ResidualClaims`
(Proofs/RuleCheck/ConcreteAttn.lean, ConcreteDeep.lean) are per-op hypothesis bundles of `deep_adam_bounds`; here they
are derived from the proven claims for a REAL attention row / residual stack.
"""
from __future__ import annotations

from .core import Bounds, Claim, GRADIENT_INDEPENDENCE, History, PROBABILITY, claim_exports
from ..assumptions import GROWN_MAP_NEAR_IDENTITY

AREA = "RuleBundles"
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Independence.Basic",
                                 "TensorEngine.Proofs.RuleBundles.AttendSpread",
                                 "TensorEngine.Proofs.HDepth.ForcedResponse")

# further Lean theorems whose axioms the tests check: the three depth-sum providers of `ResidualReal.hDsum` and their
# scales, the expected coherent bound, the deep corollary restated with the derived bundles (it also states
# the evaluator's run `EvaluatesTo`: its bounds are stated at exactly the evaluator's values), and the
# NON-VACUITY witnesses (`WitAttend`, `WitResidual`, `WitAttnNet`, `WitDeepNet`, `WitAttendSpread`, `WitLastMatrix`):
# explicit instances on growing rays of `AttendReal`, `ResidualReal` and of every hypothesis of
# `attn_plain_adam_bounds` / `deep_adam_bounds_derived(_orth)` (`attn_witness_bounds`, `deep_witness_bounds`
# apply the theorems to them)
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.Bundles.depthSum_coherent",
    "Rules.Bundles.hDsum_coherent",
    "Rules.Bundles.hDsum_orth",
    "Rules.Bundles.hDsum_corr",
    "Rules.Bundles.upperSum_coherent",
    "Rules.Bundles.upperSum_orth",
    "Rules.Bundles.prodBound_of_indep",
    "Rules.Bundles.prodBound_of_le",
    "Rules.Bundles.deep_adam_bounds_derived",
    "Rules.Bundles.deep_adam_bounds_derived_orth",
    "Rules.Bundles.hDsum_orth_ch",
    "Rules.Bundles.val_depth_half",
    "Rules.Bundles.ResidualBase.toDeep",
    "Rules.Bundles.attend_second_moment_eq",
    # non-vacuity witnesses on growing rays (zero training history): T ~ N keys, L ~ N blocks
    "Rules.Bundles.atWitness_claims",
    "Rules.Bundles.rsWitness_claims",
    "Rules.Bundles.attn_witness_bounds",
    "Rules.Bundles.deep_witness_bounds",
    # the same rays for the primitive-hypothesis constructors: moving spread weights with a value change on their most
    # peaked draws (p2's true constant above 1, the value change not concentrated), a nonzero propagated change through
    # the last matrices
    "Rules.Bundles.asWitness_claims",
    "Rules.Bundles.asWitness_p2_gt",
    "Rules.Bundles.asDV_moments",
    "Rules.Bundles.rlWitness_claims",
    "Rules.Bundles.rl_stream",
    "Rules.Bundles.rl_dstream",
)

_SEMANTICS = ("Semantics: for every N, a probability space Omega N; a tensor's quantity is its expected mean square "
              "(`Rules.EQ`), a change's the expected mean square of the change of the executed op when its inputs move "
              "by their channel changes (shared / local / prop / prop_grown), as for every other per-op bundle (Link3-9).")

ATTEND_COHERENT_BOUND = Claim(
    name="attend_coherent_bound",
    used_by=("rules.delta (attend: the aligned gain T^2 of the sum over the keys) and rules.forward (attend: the "
             "weights' scale ms(P) >= 1/T^2); the attend forward of an average read coherent "
             "(`Assumptions.init_coherent`, its averaged count, the mean term at K_eff = 1; "
             "`fwdHyp_attend_coherent_of_claim`; the pool "
             "forward has no link); "
             "`AttendClaims` (its change channels)"),
    statement=("Attention as executed (`Ops.attend`: z_j = sum_k a_k b_kj), deterministic, EVERY draw, no hypothesis "
               "on the weights or the values beyond T, d >= 1: ms_j(z) <= T^2 ms(a) avgMs(b), where ms(a) is the "
               "mean square of the T weights and avgMs(b) the average over the keys of the values' per-key mean "
               "squares (Cauchy-Schwarz over the keys for every feature, summed over the features). This is the "
               "coherent end of claims.ATTEND_MEAN_PLUS_NOISE (the engine's `aligned_gain` over the keys, T^2): the "
               "worst case, so it survives training. It is attained: uniform weights 1/T on identical values give "
               "equality. For a probability row P (P_k >= 0, sum P = 1): every P_k <= 1 and ms(P) >= 1/T^2 "
               "(Cauchy-Schwarz: sum P^2 >= 1/T), so T^2 ms(P) >= 1 for any softmax weights (the identity the "
               "forward bound uses to read the values' common part). Not covered: any bound sharper than the worst "
               "case (that needs the values' independence, `attend_random_weights`)."),
    terms=(),
    lean_identity="""
(∀ (T d : ℕ) (hr_at_least_one_term : 0 < T) (hr_at_least_one_term : 0 < d), ∀ (a : Fin T → ℝ) (b : Fin T → Fin d → ℝ),
    Ops.meanSquare d (fun j => Ops.attend a fun k => b k j)
      ≤ (T : ℝ) ^ 2 * Ops.meanSquare T a * Rules.Bundles.avgMs b) ∧
  (∀ (T : ℕ) (hr_at_least_one_term : 0 < T), ∀ P : Fin T → ℝ,
    ∀ (hd_nonnegative_weights : ∀ k, 0 ≤ P k) (hd_weights_sum_to_one : ∑ k, P k = 1),
    1 / (T : ℝ) ^ 2 ≤ Ops.meanSquare T P ∧ ∀ k, P k ≤ 1) ∧
  ∀ (T d : ℕ) (hr_at_least_one_term : 0 < T), ∀ v : Fin d → ℝ,
    Ops.meanSquare d (fun j => Ops.attend (fun _ : Fin T => 1 / (T : ℝ)) fun _ => v j)
      = (T : ℝ) ^ 2 * Ops.meanSquare T (fun _ : Fin T => 1 / (T : ℝ)) * Rules.Bundles.avgMs (fun _ : Fin T => v)
""",
)

ATTEND_RANDOM_WEIGHTS = Claim(
    name="attend_random_weights",
    bounds=Bounds.UPPER,
    used_by=("rules.forward (attend) for a softmax of random scores; `AttendClaims` (its forward bound); round 4 "
             "extension of claims.ATTEND_MEAN_PLUS_NOISE, which fixes the weights"),
    statement=("Attention as executed with RANDOM probability weights: z = sum_k P_k V_k (`Ops.attend`) for one "
               "feature, P a random probability row (P_k >= 0, sum_k P_k = 1 for every draw, entries a.e. strongly "
               "measurable) INDEPENDENT of the values (as families, `IndepFun`), V_k in L^2. (1) Exactly "
               "E z^2 = sum_k sum_k' E[P_k P_k'] E[V_k V_k'] (the pair products P_k P_k' and V_k V_k' are "
               "independent). (2) With the same second moment sigma^2 for every key (E V_k^2 = sigma^2), the "
               "diagonal is sigma^2 E sum_k P_k^2 and, when the P-WEIGHTED cross mass "
               "sum_{k != k'} E[P_k P_k'] E[V_k V_k'] is at most rho: E z^2 <= rho + sigma^2 E sum_k P_k^2. "
               "(3) The pairwise form: if E[V_k V_k'] <= rho for every k != k' (mean plus uncorrelated noise "
               "V_k = m + xi_k is rho = m^2, the claim's hypothesis) then E z^2 <= max(rho, 0) + sigma^2 E sum_k P_k^2 "
               "(the weighted cross mass is at most rho^+ since the weights sum to one). For fixed weights and "
               "V = m + xi this recovers the claim's identity (sum p)^2 m^2 + (sum p^2) s^2 up to sigma^2 = m^2 + s^2. "
               "NOT a worst case: it is the engine's value-independence reading; coherent values give "
               "Theta(sigma^2) (`attend_coherent_bound`). Not covered: weights dependent on the values (a trained "
               "network: the scores and the values are functions of the same weights and tokens; at init with fixed "
               "tokens (W_q, W_k) are independent of W_v)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (T : ℕ) (P v : Fin T → Ω → ℝ),
  ∀ (hd_nonnegative_weights : ∀ k ω, 0 ≤ P k ω),
  ∀ (hd_weights_sum_to_one : ∀ ω, ∑ k, P k ω = 1),
  ∀ (hr_measurable : ∀ k, AEStronglyMeasurable (P k) volume),
  ∀ (hr_memlp_two : ∀ k, MemLp (v k) 2 volume),
  IndepFun (fun ω k => P k ω) (fun ω k => v k ω) →
  ∫ ω, (Ops.attend (fun k => P k ω) fun k => v k ω) ^ 2
      = ∑ k, ∑ k', (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω ∧
    ∀ σ2 ρ : ℝ, (∀ k, ∫ ω, (v k ω) ^ 2 = σ2) →
      ((∑ k, ∑ k', (if k = k' then 0 else (∫ ω, P k ω * P k' ω) * ∫ ω, v k ω * v k' ω) ≤ ρ) →
        ∫ ω, (Ops.attend (fun k => P k ω) fun k => v k ω) ^ 2 ≤ ρ + σ2 * ∫ ω, ∑ k, P k ω ^ 2) ∧
      ((∀ k k', k ≠ k' → ∫ ω, v k ω * v k' ω ≤ ρ) →
        ∫ ω, (Ops.attend (fun k => P k ω) fun k => v k ω) ^ 2 ≤ max ρ 0 + σ2 * ∫ ω, ∑ k, P k ω ^ 2)
""",
)

ATTEND_LINEAR_VALUES = Claim(
    name="attend_linear_values",
    used_by=("`AttendClaims` (the values' forward hypotheses `hV2`, `hind`, `hdiag` and the covariance behind `hoff` / "
             "`hcommon`), composed in `attend_claims_spread`; claims.LINEAR_INIT_FORWARD for the value projection of "
             "attention"),
    statement=("The attention's values as the executed linear map of FIXED token vectors: V_kj = `Ops.linear` kv W z_k at "
               "feature j, the entries of W in L^2 with each row's entries orthogonal (E W_jc W_jc' = 0, c != c') and of "
               "second moment sd^2 (the hypotheses of claims.LINEAR_INIT_FORWARD), the tokens with a common squared "
               "norm zz (|z_k|^2 = zz: the RMS norm), and the weights P independent of the matrix W. Then every "
               "value hypothesis of `attend_random_weights` holds: V_kj in L^2; P independent of the values of "
               "every feature; E V_kj^2 = kv^2 sd^2 zz; and the covariance of two keys is the tokens' Gram "
               "matrix, E V_kj V_k'j = kv^2 sd^2 <z_k, z_k'>. PROVED: the values' covariance is the tokens' Gram matrix, so the engine's value-independence "
               "assumption (the values' common part is a T^-eff fraction of their second moment) is exactly the "
               "statement that the P-weighted off-diagonal Gram mass sum_{k != k'} E[P_k P_k'] <z_k, z_k'> is at "
               "most T^-eff |z|^2 up to a constant. HEURISTIC (checked numerically in torch, not proved): "
               "independent random tokens with uniform weights satisfy it with eff = keys (the mean token has "
               "squared norm |z|^2 / T), and tokens that share a component of relative size Theta(1) violate it "
               "and make the forward bound of the attention output an under-estimate. Not covered: random tokens (then P and V depend on the same tokens and are not "
               "independent; condition on them), non-orthogonal rows of W."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n d T : ℕ) (kv sd2 zz : ℝ) (z : Fin T → Fin n → ℝ) (W : Fin d → Fin n → Ω → ℝ) (P : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ j c, MemLp (W j c) 2 volume),
  (∀ j c c', c ≠ c' → ∫ ω, W j c ω * W j c' ω = 0) →
  (∀ j c, ∫ ω, (W j c ω) ^ 2 = sd2) →
  (∀ k, ∑ c, z k c ^ 2 = zz) →
  IndepFun (fun ω k => P k ω) (fun ω j c => W j c ω) →
  (∀ k j, MemLp (fun ω => Ops.linear kv (fun j c => W j c ω) (z k) j) 2) ∧
  (∀ j, IndepFun (fun ω k => P k ω) (fun ω k => Ops.linear kv (fun j c => W j c ω) (z k) j)) ∧
  (∀ k j, ∫ ω, (Ops.linear kv (fun j c => W j c ω) (z k) j) ^ 2 = kv ^ 2 * (sd2 * zz)) ∧
  (∀ k k' j, ∫ ω, Ops.linear kv (fun j c => W j c ω) (z k) j * Ops.linear kv (fun j c => W j c ω) (z k') j
    = kv ^ 2 * (sd2 * ∑ c, z k c * z k' c))
""",
)

ATTEND_SPREAD_PRODUCT = Claim(
    name="attend_spread_product",
    bounds=Bounds.UPPER,
    used_by=("`AttendClaims` (the weights' product bound `p2`) under the rule's spread-attention assumption, composed "
             "in `attend_claims_spread`; claims.SOFTMAX_UNIFORM_INIT"),
    statement=("The causal softmax row as executed (`Ops.causalSoftmaxRow`) is a probability row for ANY scores "
               "(every entry >= 0, the row sums to 1). If the attended scores differ by at most 2M for every draw "
               "(spread attention: the claim `softmax_uniform_init`'s hypothesis, M fixed along the ray) and "
               "T <= c (q + 1) (the query attends at least a fraction 1/c of the T keys), then for every nonnegative "
               "integrable Y the product of the two random mean squares satisfies "
               "E[ms(P) Y] <= e^(4M) |c| E ms(P) E Y, product integrable, WITHOUT independence of P and Y: "
               "pointwise ms(P) <= e^(4M) |c| / T^2 (the claim) while E ms(P) >= 1/T^2 (Cauchy-Schwarz). "
               "Not covered: sharp attention (the weights concentrated on few keys: M unbounded); then the "
               "product bound is a hypothesis (independence or concentration)."),
    terms=(),
    lean_identity="""
(∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ),
    (∀ k, 0 ≤ Ops.causalSoftmaxRow q s k) ∧ ∑ k, Ops.causalSoftmaxRow q s k = 1) ∧
  """ + PROBABILITY + """ (T : ℕ) (hr_at_least_one_term : 0 < T),
    ∀ (q : Fin T) (s : Ω → Fin T → ℝ) (M c : ℝ),
      (∀ ω j k, j ≤ q → k ≤ q → s ω j - s ω k ≤ 2 * M) → (T : ℝ) ≤ c * (((q : ℕ) : ℝ) + 1) →
      ∀ (hr_measurable : AEStronglyMeasurable (fun ω => Ops.meanSquare T (Ops.causalSoftmaxRow q (s ω))) volume),
      ∀ Y : Ω → ℝ, ∀ (hr_integrable : Integrable Y volume), (∀ ω, 0 ≤ Y ω) →
        Rules.Bundles.ProdBound (fun ω => Ops.meanSquare T (Ops.causalSoftmaxRow q (s ω))) Y
          (Real.exp (4 * M) * |c|)
""",
)

ATTEND_CLAIMS_REAL = Claim(
    name="attend_claims_real",
    bounds=Bounds.UPPER,
    conditional_on=(GRADIENT_INDEPENDENCE,),
    witness=History.ZERO,
    used_by=("`deep_adam_bounds`: the per-op bundle `AttendClaims` (Proofs/RuleCheck/ConcreteAttn.lean), the only "
             "rule-level bundle of the attention block that was not derived (round 3); not `attn_plain_adam_bounds`, "
             "whose attend reads the score-value covariance and takes `AttendOverlapClaims` as a hypothesis (its "
             "witness `attn_witness_bounds` meets it from this bundle): for q, k, v of one fixed shared input W_v is "
             "independent of (W_q, W_k); what fails is the cross-mass bound rho at the values' common part when "
             "lambda P is comparable to it"),
    statement=(_SEMANTICS + " For one REPRESENTATIVE query row of a real attention (the causal mask makes the number of "
               "attended keys vary by row; the row's key count is the full T and the bundle is for a typical row, "
               "a row average is not covered) (`Rules.Bundles.AttendData`: the weights P over T keys, a count of "
               "order N^keys, c1 N^keys <= T(N) <= c2 N^keys for N >= 1 (`SizeTheta`: an exact power law has no "
               "integer solution), values V (T rows of d features, d >= 1 for N >= 1: `hdpos`), their channel "
               "changes dP, dV; output "
               "Z_j = sum_k P_k V_kj by `Ops.attend`, its change the executed op at the moved inputs minus at the "
               "base point, i.e. the exact product rule dP V + P dV + dP dV), the bundle `AttendClaims` holds, with "
               "the weights' quantities (E ms P, E ms dP), the values' (E avgMs V, E avgMs dV: the average over the "
               "keys), the output's. Hypotheses, all in `Rules.Bundles.AttendReal` (satisfiable on a growing ray: "
               "`Rules.Bundles.atWitness`, T = ceil(N) + 1, Rademacher values, uniform weights, zero training "
               "history; every hypothesis of `attn_plain_adam_bounds` is met on the same ray by "
               "`attn_witness_bounds`): (i) P a probability row for every "
               "draw, measurable; (ii) FORWARD: V in L^2 with a key-independent second moment s2_j per feature, "
               "the P-weighted cross mass sum_{k != k'} E[P_k P_k'] E[V_kj V_k'j] <= rho_j, P independent of V, and "
               "the engine's value-independence assumption: (sum_j max(rho_j, 0))/d * N^eff <= Km E avgMs V (the values' common "
               "part is a N^-eff fraction of their second moment); then (`attend_random_weights`) "
               "E ms Z <= qm + qv E sum P^2 <= K (n^2 qw qm + n qw qv) with qw = E ms P, n = N^keys; (iii) CHANGE in "
               "every channel: for every draw (`attend_coherent_bound`, the aligned gain G = T^2) "
               "ms(dZ) <= 3 T^2 (ms(dP) avgMs(V) + ms(P) avgMs(dV) + ms(dP) avgMs(dV)), then the expectation of each "
               "product of two random mean squares by `ProdBound`: E[X Y] <= K_i E X E Y (hypotheses p1-p3: "
               "independence gives K = 1; a concentrated mean square gives its constant; under spread softmax "
               "weights p2 is proved, see `attend_claims_spread`); the result is chq qz c <= K G (chq qw c qv.1 + "
               "qw.1 chq qv c + chq qw c chq qv c). The bundle's aligned gain exponent ag equals keys. "
               "Not covered / assumed: value independence (the forward is NOT a worst case: coherent values give "
               "Theta(E avgMs V); this is "
               "round-3 finding 1, spread attention for the keys reading), independence of P and V (at init with "
               "fixed tokens (W_q, W_k) are independent of W_v; in a trained network both depend on all weights), "
               "the cross-mass bound rho (a hypothesis here and of `deep_adam_bounds_derived`; it fails at the values' "
               "common part when lambda P is comparable), "
               "the product bounds for the changes (the gradient-independence assumption fails for a network "
               "trained by backpropagation; the deterministic parts survive), the other bundles of the network."),
    terms=(),
    lean_identity="""
∀ {A : Finset String} {r : String → ℝ} {keys eff ag : Rules.Exp} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d : ℝ → ℕ}
    (R : Rules.Bundles.AttendReal A r keys eff ag Ω T d),
  Rules.AttendClaims A r R.D.qP R.D.qV R.D.qZ keys eff ag
""",
)

ATTEND_CLAIMS_SPREAD = Claim(
    name="attend_claims_spread",
    bounds=Bounds.UPPER,
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by=("`deep_adam_bounds`: the `AttendClaims` slot when the scores are bounded on "
             "every draw (qk-norm with a bounded score scale, or zero-init queries) and the tokens are fixed, "
             "assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE in pointwise form discharging p2; not `attn_plain`'s Gaussian "
             "W_q, W_k without qk-norm over a random embedding, nor the overlap branch (its token-Gram condition, a "
             "hypothesis here as rho is in `attend_claims_real`, fails at the values' common part when lambda P is comparable)"),
    statement=(_SEMANTICS + " As `attend_claims_real` (one query row, `Rules.Bundles.AttendData`, T keys of order "
               "N^keys, d >= 1), with primitive hypotheses in place of fields of `AttendReal` (built by "
               "`Rules.Bundles.AttendReal.ofSpreadLinear`): P the executed causal softmax row at a query q of "
               "measurable scores s, spread on every draw (attended scores within 2M, M fixed; T <= c (q + 1)); "
               "V_kj = `Ops.linear` kv W z_k of FIXED tokens of common squared norm zz, W's rows of L^2 orthogonal "
               "entries of second moment sd^2, s independent of W; the token-Gram condition max(gramMass, 0) N^eff "
               "<= Km zz (gramMass = sum_{k != k'} E[P_k P_k'] <z_k, z_k'>); dV in L^2; p1, p3 as in `AttendReal`. "
               "Replaced fields: hP0, hP1, hPm and p2 (`attend_spread_product`, K2 = e^(4M) |c|, no independence); "
               "hV2, hind, hdiag, hoff, hcommon (`attend_linear_values`). At a Gaussian init with fixed tokens the W_v "
               "hypotheses hold; fails: for unbounded (raw Gaussian) scores, tokens sharing a Theta(1) common "
               "component, and in training (tokens and scores depend on W_v, p1 / p3 rest on gradient independence; "
               "see `attend_spread_product`, `attend_linear_values`). Witness: `asWitness_claims` (T = ceil(N) + 1 "
               "Rademacher scores, tokens with a T^-1/2 common component, the weights' change 0 in channel 0 so "
               "the change there rests on p2 alone, dV a common shift of mean avgMs 1 carried by the draws of maximal "
               "ms(P)): there E[ms(P) avgMs(dV)] > E ms(P) E avgMs(dV) (`asWitness_p2_gt`) and avgMs(dV) reaches 2^T "
               "(`asDV_moments`), so neither independence (K = 1) nor a concentrated dV (K >= 2^T) gives p2; "
               "it does not exercise a dV varying over the keys, a dV from a training step, or p1 / p3 under "
               "dependence."),
    terms=(),
    lean_identity="""
∀ {A : Finset String} {r : String → ℝ} {keys eff ag : Rules.Exp} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d n : ℝ → ℕ} (D : Rules.Bundles.AttendData Ω T d),
  ag = keys → Rules.SizeTheta A r T keys → ∀ (hr_at_least_one_term : ∀ N : ℝ, 1 ≤ N → 0 < d N),
  ∀ (q : ∀ N, Fin (T N)) (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ),
  ∀ (hd_attention_row : ∀ N ω, D.P N ω = Ops.causalSoftmaxRow (q N) (s N ω)) (hr_measurable : ∀ N, AEMeasurable (s N) volume),
  (∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M) →
  (∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) →
  ∀ (kv sd2 zz : ℝ → ℝ) (z : ∀ N, Fin (T N) → Fin (n N) → ℝ) (W : ∀ N, Ω N → Fin (d N) → Fin (n N) → ℝ),
  ∀ (hd_value_projection : ∀ N ω k j, D.V N ω k j = Ops.linear (kv N) (W N ω) (z N k) j),
  ∀ (hr_memlp_two : ∀ N j c, MemLp (fun ω => W N ω j c) 2 volume),
  (∀ N j c c', c ≠ c' → ∫ ω, W N ω j c * W N ω j c' = 0) →
  (∀ N j c, ∫ ω, (W N ω j c) ^ 2 = sd2 N) →
  (∀ N k, ∑ c, z N k c ^ 2 = zz N) →
  (∀ N, IndepFun (s N) (W N)) →
  ∀ Km : ℝ, (∀ N : ℝ, 1 ≤ N →
    max (Rules.Bundles.gramMass (D.P N) (z N)) 0 * N ^ Rules.Exp.val A r eff ≤ Km * zz N) →
  ∀ (hr_memlp_two : ∀ c N k j, MemLp (fun ω => D.DV c N ω k j) 2 volume),
  ∀ K1 K3 : ℝ,
  (∀ c N, Rules.Bundles.ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω))
    (fun ω => Rules.Bundles.avgMs (D.V N ω)) K1) →
  (∀ c N, Rules.Bundles.ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω))
    (fun ω => Rules.Bundles.avgMs (D.DV c N ω)) K3) →
  Rules.AttendClaims A r D.qP D.qV D.qZ keys eff ag
""",
)

RESIDUAL_DEPTH_SUMS = Claim(
    name="residual_depth_sums",
    used_by=("rules.sum_gains (the depth sum of a residual's blocks: aligned L^2, independent L, equicorrelated "
             "L + rho L^2) and `ResidualClaims` (`hDsum`); claims.EQUICORRELATED_SUM at the level of a vector's "
             "mean square"),
    statement=("A sum over M random vectors y_m (n entries, L^2, e.g. the changes of the L blocks of a residual "
               "stack): (1) exactly E ms(sum_m y_m) = sum_m sum_m' E cross(y_m, y_m'), cross(u, w) = "
               "(sum_i u_i w_i)/n; (2) COHERENT, every draw, no hypothesis: ms(sum_m y_m) <= M sum_m ms(y_m) "
               "(Cauchy-Schwarz), so E ms(sum) <= M^2 times the average of the blocks' E ms: the engine's "
               "'aligned' reading (ods = [depth], second moment L^2), the worst case, which survives training; it "
               "is attained by identical blocks (ms(sum_m x) = M sum_m ms(x)); (3) ORTHOGONAL blocks "
               "(E cross(y_m, y_m') = 0 for m != m'): equality E ms(sum) = sum_m E ms(y_m) = M times the average: the "
               "engine's 'independent' reading (ods = [depth/2], second moment L), which holds IF the cross terms "
               "vanish (more generally if the aggregate cross mass sum_{m != m'} E cross(y_m, y_m') is at most 0 or "
               "at most of the order of the diagonal; without it the reading can under-estimate by up to the "
               "factor M); (4) "
               "EQUICORRELATED (E cross(y_m, y_m') <= c, m != m'): E ms(sum) <= sum_m E ms(y_m) + M (M - 1) c, "
               "i.e. (L + rho L^2) times the average for c = rho * average, the engine's K_eff = 1/rho reading. "
               "The expected coherent bound for blocks with integrable mean squares is "
               "`Rules.Bundles.depthSum_coherent`. The stated coherence policy used per channel "
               "(`rules.depth_coherence`) reads shared, local and prop_grown coherently and prop independently unless the "
               "structural selector marks the blocks depth-tied. "
               "Consequence: shared / local changes are proved bounds (coherent) while the prop channel's reading "
               "L (not L^2), which is what the dumped model's rule uses, is conditional on the propagated "
               "changes of different blocks having aggregate cross terms <= 0 (e.g. orthogonal), which holds at a "
               "base point where each block's last matrix is independent of the rest (`residual_branch_"
               "orthogonal`); it can fail (blocks sharing a matrix: measured prop factor ~ 0.65 L) and is not "
               "proved for a trained network (docs/findings.md: blocks' own updates add coherently, c^2 ~ 0.5; "
               "measured propagated changes of a toy trained stack stay near orthogonal)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n M : ℕ) (y : Fin M → Fin n → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ m i, MemLp (y m i) 2 volume),
  (∫ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω)
      = ∑ m, ∑ m', ∫ ω, Rules.Bundles.cross (fun i => y m i ω) (fun i => y m' i ω)) ∧
  (∀ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω) ≤ (M : ℝ) * ∑ m, Ops.meanSquare n (fun i => y m i ω)) ∧
  (∀ x : Fin n → ℝ,
    Ops.meanSquare n (fun i => ∑ _m : Fin M, x i) = (M : ℝ) * ∑ _m : Fin M, Ops.meanSquare n x) ∧
  ((∀ m m', m ≠ m' → ∫ ω, Rules.Bundles.cross (fun i => y m i ω) (fun i => y m' i ω) = 0) →
    ∫ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω) = ∑ m, ∫ ω, Ops.meanSquare n (fun i => y m i ω)) ∧
  ∀ c : ℝ, (∀ m m', m ≠ m' → ∫ ω, Rules.Bundles.cross (fun i => y m i ω) (fun i => y m' i ω) ≤ c) →
    ∫ ω, Ops.meanSquare n (fun i => ∑ m, y m i ω)
      ≤ (∑ m, ∫ ω, Ops.meanSquare n (fun i => y m i ω)) + (M : ℝ) * ((M : ℝ) - 1) * c
""",
)

FORCED_RESPONSE_EXACT = Claim(
    name="forced_response_exact",
    used_by="formal statement only (the engine does not read the finite-dimensional attainment result)",
    statement=("The least forced-response constant for a finite-dimensional linear recurrence is the square root "
               "of its response Gram norm, with a nonzero attaining forcing."),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [hd_response_space : FiniteDimensional ℝ E] [hd_response_space : Nontrivial E]
    (A : ℕ → E →L[ℝ] E) {L : ℕ} (hr_at_least_one_term : 1 ≤ L), ∀ {m : ℕ} (hd_response_index : m ≤ L),
    (∀ d u : ℕ → E, ∀ (hd_forced_response : ∀ l < L, u (l + 1) = A l (u l) + d l),
      ‖u m‖ ^ 2 ≤ ‖HDepth.gram A L m‖ * HDepth.forcingSq L (u 0) d) ∧
    ∃ d u : ℕ → E, (∀ l < L, u (l + 1) = A l (u l) + d l) ∧
      0 < HDepth.forcingSq L (u 0) d ∧
      ‖u m‖ ^ 2 = ‖HDepth.gram A L m‖ * HDepth.forcingSq L (u 0) d
""",
)

FORCED_RESPONSE_NEAR_IDENTITY = Claim(
    name="forced_response_near_identity",
    bounds=Bounds.UPPER,
    used_by="defn.fold.GROWN_RESPONSE (the relative PROP_GROWN response accumulated through a stream)",
    statement=("If ||A_l^(L) - I|| <= K L^p with fixed K >= 0 and p <= -1, the forced response is bounded by "
               "sqrt(2) exp(K), uniformly in L, and has relative depth exponent zero."),
    terms=((),),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (A : ℕ → ℕ → E →L[ℝ] E) {K p : ℝ}, ∀ (hp_grown_map_near_identity : 0 ≤ K) (hp_grown_map_near_identity : p ≤ -1),
    ∀ (hp_grown_map_near_identity : ∀ L, 1 ≤ L → ∀ l < L, ‖A L l - 1‖ ≤ K * (L : ℝ) ^ p),
    ∃ C : ℝ, C = Real.sqrt 2 * Real.exp K ∧ ∀ {L : ℕ}, 1 ≤ L → ∀ d u : ℕ → E,
      (∀ l < L, u (l + 1) = A L l (u l) + d l) → ∀ {m : ℕ}, m ≤ L →
        ‖u m‖ ≤ C * Real.sqrt (HDepth.forcingSq L (u 0) d)
""",
    lean_scaling="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (A : ℕ → ℕ → E →L[ℝ] E) {K p : ℝ}, ∀ (hp_grown_map_near_identity : 0 ≤ K) (hp_grown_map_near_identity : p ≤ -1),
    ∀ (hp_grown_map_near_identity : ∀ L, 1 ≤ L → ∀ l < L, ‖A L l - 1‖ ≤ K * (L : ℝ) ^ p),
    ∃ C : ℝ, ∀ {L : ℕ}, 1 ≤ L → ∀ d u : ℕ → E,
      (∀ l < L, u (l + 1) = A L l (u l) + d l) → ∀ {m : ℕ}, m ≤ L →
        ‖u m‖ ≤ C * (L : ℝ) ^ (0 : ℝ) * Real.sqrt (HDepth.forcingSq L (u 0) d)
""",
    rests=(GROWN_MAP_NEAR_IDENTITY,),
)

RESIDUAL_BRANCH_ORTHOGONAL = Claim(
    name="residual_branch_orthogonal",
    used_by=("`ResidualClaims` (its orthogonality hypotheses: branch vs start, branch vs earlier branch, propagated "
             "change vs earlier change), composed in `residual_claims_last_matrix`; claims.RESIDUAL_FORWARD's remark "
             "on branches ending in a random matrix"),
    statement=("A branch whose last op is a random matrix, b_i = (sum_c W_ic w_c) kf, with the entries of W in L^2 and "
               "mean zero and the matrix W INDEPENDENT of the pair (a, w) (`IndepFun` of W and the pair of "
               "vectors), a and w with L^2 entries: E cross(a, b) = 0 exactly, where cross(u, w) = "
               "(sum_i u_i w_i)/n. Taking a = the stream's start, an earlier block's branch, or an earlier block's "
               "change gives the orthogonality hypotheses of `ResidualReal` (forward identity "
               "claims.RESIDUAL_FORWARD, and the orthogonal depth-sum reading `residual_depth_sums`) whenever the "
               "later block's last matrix is independent of everything earlier. These are statements about "
               "INIT weights (or the hybrid base point where the changes are independent of them: the "
               "gradient-independence assumption); a trained block's matrix depends on later blocks' weights "
               "through the backward pass, so the independence fails and with it, in general, the orthogonality. "
               "Not covered: the independence of the matrix from the pair in a trained network."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n m : ℕ) (a : Fin n → Ω → ℝ) (w : Fin m → Ω → ℝ) (W : Fin n → Fin m → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ i, MemLp (a i) 2 volume),
  ∀ (hr_memlp_two : ∀ c, MemLp (w c) 2 volume),
  ∀ (hr_memlp_two : ∀ i c, MemLp (W i c) 2 volume),
  IndepFun (fun ω i c => W i c ω) (fun ω => ((fun i => a i ω), (fun c => w c ω))) →
  (∀ i c, ∫ ω, W i c ω = 0) →
  ∀ kf : ℝ, ∫ ω, Rules.Bundles.cross (fun i => a i ω) (fun i => (∑ c, W i c ω * w c ω) * kf) = 0
""",
)

RESIDUAL_STACK_FORWARD_REAL = Claim(
    name="residual_stack_forward_real",
    used_by=("`ResidualClaims` (its forward identity); claims.RESIDUAL_FORWARD for a random start and branches of a "
             "real stack"),
    statement=(_SEMANTICS + " A real residual stack (`Rules.Bundles.ResData`: the start X with n entries, L branches "
               "B_l, the multiplier kf; output entrywise `Ops.residualStack` kf X_i (B_.i) = X_i + kf sum_l B_li), "
               "with every entry in L^2 and every branch orthogonal to the start and to every other branch in "
               "expected normalised inner product (E cross(X, B_l) = 0, E cross(B_l, B_l') = 0 for l != l'): "
               "E ms Z = E ms X + kf^2 sum_l E ms B_l exactly. This is claims.RESIDUAL_FORWARD with a random "
               "start and the branch sum not required to be mean zero (only the two kinds of "
               "cross terms, start-branch and branch-branch, vanish). Not covered: non-orthogonal branches (then `residual_depth_sums` (1) gives "
               "the exact value with the cross terms)."),
    terms=(),
    lean_identity="""
∀ {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n Lb : ℝ → ℕ}
    (D : Rules.Bundles.ResData Ω n Lb) (N : ℝ),
  ∀ (hr_memlp_two : ∀ i, MemLp (fun ω => D.X N ω i) 2 volume),
  ∀ (hr_memlp_two : ∀ l i, MemLp (fun ω => D.B N l ω i) 2 volume),
  (∀ l, ∫ ω, Rules.Bundles.cross (fun i => D.X N ω i) (fun i => D.B N l ω i) = 0) →
  (∀ l l', l ≠ l' →
    ∫ ω, Rules.Bundles.cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) = 0) →
  Rules.EQ Ω n D.out N
    = Rules.EQ Ω n D.X N + D.kf N ^ 2 * ∑ l, ∫ ω, Ops.meanSquare (n N) (fun i => D.B N l ω i)
""",
)

RESIDUAL_CLAIMS_REAL = Claim(
    name="residual_claims_real",
    bounds=Bounds.UPPER,
    conditional_on=(GRADIENT_INDEPENDENCE,),
    witness=History.ZERO,
    used_by=("`deep_adam_bounds`: the per-op bundle `ResidualClaims` (Proofs/RuleCheck/ConcreteDeep.lean) of both "
             "residual sums, not derived in round 3; `rules.forward` / `rules.delta` (residual)"),
    statement=(_SEMANTICS + " For a real residual stack over L(N) blocks, a count of order N^d (c1 N^d <= L(N) <= c2 N^d "
               "for N >= 1, `SizeTheta`; L >= 1 follows, `hLpos`) (`Rules.Bundles.ResData`: output "
               "`Ops.residualStack`, change in channel c the executed stack at the moved inputs minus at the base "
               "point = DX_c + kf sum_l DB_c,l; the stream's real change is routed into the propagated channels, prop "
               "as is and prop_grown with shared and local summed in, `streamChg`), the bundle `ResidualClaims` holds with the representative branch's "
               "quantities the layer averages over the L blocks (E ms B_l averaged over l; the changes' too). "
               "Hypotheses, all in `Rules.Bundles.ResidualReal` (satisfiable on a growing depth ray: "
               "`Rules.Bundles.rsWitness`, L = ceil(N) + 1, Rademacher branches, multiplier depth^-1, zero "
               "training history; every hypothesis of `deep_adam_bounds_derived_orth` is met on a depth ray by "
               "`deep_witness_bounds`): the multiplier's square of scale k; every entry in L^2; Dsum_c >= 0 "
               "(`hDnn`); FORWARD: the branches orthogonal to the start and to each other "
               "(`residual_stack_forward_real`; these hold when each branch's last matrix is independent of "
               "everything earlier, `residual_branch_orthogonal`, composed in `residual_claims_last_matrix`); "
               "DEPTH SUMS per channel c: "
               "E ms(sum_l DB_c,l) <= Dsum_c * (average E ms DB_c,l) with Dsum_c of the scale of the engine's "
               "depth sum ods_c (`hDups`): proved unconditionally for the coherent reading Dsum = L^2 "
               "(`hDsum_coherent`: the engine's shared / local / prop_grown reading), for orthogonal changes Dsum = L "
               "(`hDsum_orth`: the engine's prop reading, needs E cross(DB_l, DB_l') = 0), and equicorrelated "
               "L + rho L^2 (`hDsum_corr`). The change of the stack in channel c is then <= (2 + 2/c1) "
               "(chq qx c + kk Dsum_c chq qb c) with kk = (L(N)/N^d) kf^2, so N^d kk = L kf^2 (the ratio of the integer count to "
               "its order is absorbed into the multiplier, so the forward identity stays exact); the stream's change "
               "through the init maps is the prop channel's, through the grown maps <= 3 times the sum of the others. Finding (which hypothesis the bound needs): the engine reads the blocks' own updates "
               "(shared, local) coherently, a bound that holds for any blocks and any training, and the propagated "
               "change (prop) incoherently, L instead of L^2 (the dumped model's rule), which holds IF the "
               "aggregate cross terms of the propagated changes of different blocks are <= 0, e.g. they are "
               "orthogonal; trained blocks' updates are measured coherent "
               "(docs/findings.md: c^2 ~ 0.5 after one step), and for the propagated changes the reading "
               "assumes the later block's matrix independent of the earlier blocks' changes, which backpropagation "
               "can break; the bound with the L reading is therefore conditional on that orthogonality for a "
               "trained stack, and the unconditional bound is L^2 (a toy trained stack measured near-orthogonal "
               "propagated changes, blocks sharing a matrix coherent ones). Not covered: the update's "
               "action inside a block (other bundles), the blocks' non-identical scales (the representative "
               "layer is the average). For the dumped deep transformer (`Deep.ods`: shared, local and prop_grown "
               "[depth], prop [depth/2]) `ResidualBase.toDeep` builds the `ResidualReal` from the base bundle plus the single "
               "orthogonality hypothesis of the propagated change, and `deep_adam_bounds_derived_orth` restates "
               "`deep_adam_bounds` with it."),
    terms=(),
    lean_identity="""
∀ {A : Finset String} {r : String → ℝ} {k d : Rules.Exp} {ods : Fin 4 → List Rules.Exp} {Ω : ℝ → Type}
    [∀ N, MeasureSpace (Ω N)] [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n Lb : ℝ → ℕ}
    (R : Rules.Bundles.ResidualReal A r k d ods Ω n Lb),
  Rules.ResidualClaims A r R.D.qx R.D.qb R.D.qz k d ods
""",
)

RESIDUAL_CLAIMS_LAST_MATRIX = Claim(
    name="residual_claims_last_matrix",
    bounds=Bounds.UPPER,
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by=("`deep_adam_bounds`: the per-op bundle `ResidualClaims` with the engine's depth readings (`Deep.ods`, "
             "the residual rule's `sum_gains`) from blocks ending in a random matrix"),
    statement=(_SEMANTICS + " As `residual_claims_real` (`Rules.Bundles.ResData`, L blocks of order N^depth), for ANY "
               "multiplier scale k and the depth readings `Deep.ods` (shared / local / prop_grown coherent L^2, "
               "prop orthogonal L), when every block ends in a random matrix (built by "
               "`Rules.Bundles.ResidualBase.ofLastMatrix`, `ResidualBase.toDeep`): B_l,i = sum_c W_l,ic w_l,c and the prop change dB_l,i = sum_c W_l,ic dw_l,c, "
               "W_l's entries in L^2 of mean zero, W_l independent of (X, w_l), (B_l', w_l) and (dB_l', dw_l) for "
               "l' < l, every entry in L^2. Replaced fields: horthX, horthB and the prop channel's depth sum "
               "(`residual_branch_orthogonal`); the coherent channels need none (`hDsum_coherent`). At a Gaussian "
               "init every hypothesis holds for changes not built through W_l (e.g. forward-only or stop-gradient "
               "perturbations); fails: the prop independence under backpropagation, where an earlier "
               "block's update is a gradient through W_l (see `residual_branch_orthogonal`; then "
               "`residual_claims_real` with the coherent reading). Witness: `rlWitness_claims` (width 1, "
               "k = N^-1: block l reads the residual stream w_l = 1 + k sum_{l'<l} B_l' (`rl_stream`) and the "
               "change dw_l = k sum_{l'<l} dB_l' + a fresh coin (`rl_dstream`), so earlier branches are dependent "
               "and only W_l's independence kills the cross terms; a nonzero propagated change)."),
    terms=(),
    lean_identity="""
∀ {A : Finset String} {r : String → ℝ} {k : Rules.Exp} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n Lb m : ℝ → ℕ} (D : Rules.Bundles.ResData Ω n Lb),
  Rules.SizeTheta A r Lb (Rules.Deep.depth 1) → Rules.Upper A r (fun N => D.kf N ^ 2) k →
  ∀ (hr_memlp_two : ∀ N i, MemLp (fun ω => D.X N ω i) 2 volume) (hr_memlp_two : ∀ N l i, MemLp (fun ω => D.B N l ω i) 2 volume),
  ∀ (hr_memlp_two : ∀ c N i, MemLp (fun ω => D.DX c N ω i) 2 volume) (hr_memlp_two : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2 volume),
  ∀ (W : ∀ N, Fin (Lb N) → Ω N → Fin (n N) → Fin (m N) → ℝ) (w dw : ∀ N, Fin (Lb N) → Ω N → Fin (m N) → ℝ),
  ∀ (hd_last_matrix : ∀ N l ω i, D.B N l ω i = ∑ c, W N l ω i c * w N l ω c),
  ∀ (hd_last_matrix : ∀ N l ω i, D.DB 2 N l ω i = ∑ c, W N l ω i c * dw N l ω c),
  ∀ (hr_memlp_two : ∀ N l i c, MemLp (fun ω => W N l ω i c) 2 volume) (hr_memlp_two : ∀ N l c, MemLp (fun ω => w N l ω c) 2 volume),
  ∀ (hr_memlp_two : ∀ N l c, MemLp (fun ω => dw N l ω c) 2 volume), (∀ N l i c, ∫ ω, W N l ω i c = 0) →
  (∀ N l, IndepFun (W N l) (fun ω => (D.X N ω, w N l ω))) →
  (∀ N l l', l' < l → IndepFun (W N l) (fun ω => (D.B N l' ω, w N l ω))) →
  ∀ (hp_gradient_independence_the_init_weights_independent_of_the_changes_reaching_them_gia_ :
    ∀ N l l', l' < l → IndepFun (W N l) (fun ω => (D.DB 2 N l' ω, dw N l ω)) volume),
  Rules.ResidualClaims A r D.qx D.qb D.qz k (Rules.Deep.depth 1) Rules.Deep.ods
""",
)

CLAIMS: tuple[Claim, ...] = (ATTEND_COHERENT_BOUND, ATTEND_RANDOM_WEIGHTS, ATTEND_LINEAR_VALUES,
                             ATTEND_SPREAD_PRODUCT, ATTEND_CLAIMS_REAL, ATTEND_CLAIMS_SPREAD,
                             RESIDUAL_DEPTH_SUMS, FORCED_RESPONSE_EXACT, FORCED_RESPONSE_NEAR_IDENTITY,
                             RESIDUAL_BRANCH_ORTHOGONAL,
                             RESIDUAL_STACK_FORWARD_REAL,
                             RESIDUAL_CLAIMS_REAL, RESIDUAL_CLAIMS_LAST_MATRIX)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
