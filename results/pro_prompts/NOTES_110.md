# Notes for prompts P39–P46 (task 110, goal 4)

Hand over in order: P39 → P40 → P41 → P42 → P43 → P44 → P45 → P46. P44 quotes P41, P43 may quote P39, P46 quotes P45;
the others are independent. Each answer is unverified until formalised and statement-reviewed. The theorem names below
are placeholders for the local Codex batch; no Lean exists yet.

**Two deviations from the triage, both forced by the mathematics.** (1) c1's upper constant is 1 + ρ (ρ = fan_out/fan_in
of the transposed use), not 2: the transcribed limit gives Ż² ≤ ρ² E x̃² against a Gaussian part ρ E x̃², so 2 is the
ρ ≤ 1 case (where the operator-norm bound also holds) and the radial-share corollary is R/(1 + R), R = Σ ρ_w over the
norm's consumers, i.e. ½ only for one square consumer (still < 1, which is all the norm rule needs). (2) T2 is split into
keys (P42) and heads (P43): keys grow at a growing contracted size (scores concentrate; the question is the data Gram
and uniform fluctuation), heads grow at a fixed head dimension (scores are order-2 chaoses that do not concentrate; the
answer carries log H factors).

**P39 (c1, Ż sandwich).** Targets `RANDOM_BACKWARD_INDEPENDENCE`, `bounded radial share` and the init readings of
coefficient / contract / values-gradient independence. Once formalised: the backward linear rule cites a two-sided
theorem for any number of uses per matrix under the per-matrix forward-before-transposed ordering (a graph predicate the
engine can derive; elsewhere the assumption stays stated), and the norm states the radial share only where its output
feeds something other than linear maps. Lean: `formal/TensorEngine/Proofs/Programs/General/X/ZdotSandwich.lean`
(`zdotStar_total_eq_proj`, `zHat_indep_dir`, `zG_sq_sandwich`, `radial_share_le`) and
`formal/TensorEngine/Proofs/Blocks/RectZdot/Sandwich.lean` (`rect_zdot_sandwich`); claim `zdot_sandwich` in
`tensor_engine/claims/programs.py`.

**P40 (c3, step-one anti-concentration).** Targets `attained step magnitude` (step 1) and `damped normalisation floor`.
Expected change: the attained reading becomes a proved premise at step 1 with the gated share F(0) reported (relu-gated
rows are below any damping), not an assumption that the share vanishes; the Frobenius floor becomes a nondegeneracy of
two limit covariances. Lean: `formal/TensorEngine/Proofs/UpdateActions/AntiConcentration.lean` (`entryShare_cvp`,
`entryShare_gate_limit`, `singularShare_cvp`, `frobenius_floor_cvp`); claim `step_one_anticoncentration` in
`tensor_engine/claims/update_actions.py`.

**P41 (T1, widened sign Stein).** Targets `conditionally Gaussian update coherence` and `tested-use noncancellation`.
Expected change: `sign_update_coherence` is restated for bounded-kurtosis x with symmetric log-concave (or two-sided
small-ball) R, with explicit term constants; noncancellation for direct uses follows from the small-ball part; the
relu-feature case (part 5) decides whether the covariance-based P_eff stays the engine's reading. Lean:
`formal/TensorEngine/Proofs/UpdateActions/SignLogConcave.lean` (`sign_stein_two_sided`, `sign_sum_two_sided`,
`sign_sum_small_ball`, `peff_gaussian_regression`).

**P42 (T2a, spread attention over keys).** Targets `spread attention`. Expected change: proved along width and keys for
T fixed steps under a stated token-Gram hypothesis (which becomes the one irreducible line), or a finding that strongly
correlated causal contexts give a log-keys score range (then the softmax exponent reading needs a K^{o(1)} caveat).
Lean: `formal/TensorEngine/Proofs/AttentionLimit/SpreadKeys.lean` (`score_uniform_cvp`, `score_range_le`,
`keff_lower_cvp`).

**P43 (T2b, uniform head scores).** Targets `uniform head scores`. Expected change: the assumption becomes "proved up to
polylog(H)", reported as an exponent-invisible log factor, or refuted (a near one-hot head w.h.p.), which would make the
per-head softmax reading wrong in the growing-heads regime. Lean:
`formal/TensorEngine/Proofs/AttentionHeads/UniformHeads.lean` (`heads_exchangeable_step`, `head_score_max_log`,
`head_share_polylog`).

**P44 (T3, grown-map operator norm).** Targets `grown-map near identity`. Expected change: per structure the operator
norm is bounded by the engine gain (aligned and flat trivially; independent and sign with a fan-ratio condition), so the
`GROWN_RESPONSE` requirement certifies the hypothesis of `forced_response_near_identity`; hyper_residual and depth_push
must then apply the same L^-1 check (engine fix, separate from the proof). Lean:
`formal/TensorEngine/Proofs/UpdateActions/OpNorm.lean` (`rmsOp_le_fanIn`, `flat_rmsOp_eq`, `gaussian_rmsOp`,
`sign_rmsOp_le`) and `formal/TensorEngine/Proofs/HDepth/GrownMap.lean` (`grownMap_opNorm_le`).

**P45 (C0, EMA step bound along clocks).** Targets `moving-beta step bound` and `ademamix slow-moment bound`. Expected
change: the moving-beta bound is proved for 1 − β2 = κ(1 − β1), κ in a compact of (0, 2), and the engine refuses κ ≥ 2;
AdEMAMix is proved for μκ < 2 and refused at μκ ≥ 2, which includes the paper's defaults (latent error 5 of the
triage). Lean: extend `formal/TensorEngine/Proofs/UpdateActions/AdamSharp.lean` (`adamCS_sup_eq`,
`adamCS_clock_uniform`, `adamCS_clock_unbounded`, `ademamixSlowCS_clock_iff`); claim `adam_direction_bound` gains the
clock part.

**P46 (c4, decay equilibrium).** Targets `decay equilibrium`. Expected change: if γ ≥ 1/2 in a stated class, the
assumption narrows to class membership and the decay constant gains the correlation root; if γ < 1/2, the decay rule's
exponent changes per part 4 (a finding). Lean: `formal/TensorEngine/Proofs/SchedulesWd.lean` gains
`decay_radius_corr_quadratic` (the elementary radius equation with c ≠ 0); the model theorem, if any, goes to
`formal/TensorEngine/Proofs/Schedules/DecayCorrelation.lean` (`decay_corr_exponent`).
