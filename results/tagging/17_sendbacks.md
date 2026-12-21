# Hypotheses sent back — batches 17 and 18

Each row names one theorem and one unresolved hypothesis from its Lean dump. ×n means repeated occurrences.
All these claims have empty upper and lower `side_premises`. A send-back is not itself a finding of unsoundness:
some statements are conditional research results, some binders come from unfolding shared definitions, and the batches
have no shipped-read claims in the brief’s inventory.

- **Adam**: zero epsilon is accepted by `EngineOptimizer._validate`; both betas can be zero. The strict lower bounds
  do not follow from the range checks. For AdEMAMix, `AdEMAMix(memory=1e20).slow_beta(.9)` returned `1.0` here,
  so computing β₃ does not guarantee β₃ < 1 in floating point.
- **SDE**: no premise keys for independence, innovation laws, symmetry, or moment bounds. Normalization of a
  specific bias-corrected EMA row is proved in the tie theorem, not an engine check on general supplied rows.
- **Shared definitions**: a tolerance or test in `TailUI`, `WeakTailUI`, `ConvDeg`, `ToZero` or `CvP` cannot be named
  in the caller without unfolding it. `all_degrees_identity` also emits a NetLaw theorem outside these batches.
- **Data bundles**: `AdamNet.Net` has no direct Prop fields. Its `N : AttnNet.Numbering` requires `inj`, `lt_card`
  and `mono` (injective in-range numbering respecting rank). `VardimReal.ClassSeeds` requires `prefix_le`,
  `source_eq`, `target_eq`, `forward`, `distinct`, `reserved` and `psd`: a fitting prefix of forward, same-class,
  distinct reserved seed matrices and PSD class covariances. Its `slot` equivalence carries both inverse laws.
  `VardimReal.Spec` and `AdamMlp.Cfg` themselves have no Prop fields.

## 17 · Pairing (52)

Theorem | Hypothesis | Why
--- | --- | ---
`first_step_descent_identity_holds` | `HasFDerivAt ℓ ℓ' fun q => Ops.linear k W (x q)` | Differentiability is not automatic for a generic loss or activation.
`first_step_descent_identity_holds` | `ℓ' : (Fin P → Fin m → ℝ) →L[ℝ] ℝ` | Continuous linear map used by the derivative; data binder, not a proof name.
`sgd_pairing_identity_holds` | `G 0 ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`sgd_pairing_identity_holds` | `b = 0` | A particular momentum regime is not forced by the beta checks.
`sign_pairing_identity_holds` | `b1 = 0 ∨ Mo = 0` | A particular momentum regime is not forced by the beta checks.
`sign_pairing_identity_holds` | `G ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`adam_first_step_pairing_identity_holds` | `0 ≤ b1` | Checked, but tests/test_calculus.py requires the literal beta_hypotheses arrow chain in this identity.
`adam_first_step_pairing_identity_holds` | `b1 < 1` | Checked, but tests/test_calculus.py requires the literal beta_hypotheses arrow chain in this identity.
`adam_first_step_pairing_identity_holds` | `0 ≤ b2` | Checked, but tests/test_calculus.py requires the literal beta_hypotheses arrow chain in this identity.
`adam_first_step_pairing_identity_holds` | `b2 < 1` | Checked, but tests/test_calculus.py requires the literal beta_hypotheses arrow chain in this identity.
`adam_first_step_pairing_identity_holds` | `G 0 ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`adam_first_step_pairing_identity_holds` | `G 0 i j ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`adam_first_step_pairing_identity_holds` | `ε ≤ \|G 0 i j\|` | The damping threshold relative to the signal or witness is not checked.
`adam_first_step_pairing_identity_holds` | `b1 = 0` | A particular momentum regime is not forced by the beta checks.
`adam_first_step_pairing_identity_holds` | `G t i j ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`momentum_late_step_no_pairing_identity_holds` | `0 < b` | A particular momentum regime is not forced by the beta checks.
`momentum_late_step_no_pairing_identity_holds` | `0 < b1` ×2 | A particular momentum regime is not forced by the beta checks.
`momentum_late_step_no_pairing_identity_holds` | `0 < b2` ×2 | Strict positivity excludes zero, allowed by the general optimizer checks.
`orthogonal_pairing_identity_holds` | `G ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`orthogonal_pairing_identity_holds` | `5 ≤ steps` | The quantitative band requires a minimum iteration count.
`orthogonal_pairing_identity_holds` | `∀ (k : Fin r), s k = 0 ∨ 1 / 500 * (√(∑ k', s k' ^ 2) + eps) ≤ s k` | The damping threshold relative to the signal or witness is not checked.
`kronecker_pairing_identity_holds` | `A.PosDef` | Positive definiteness is an extra spectral assumption.
`kronecker_pairing_identity_holds` | `B.PosDef` | Positive definiteness is an extra spectral assumption.
`kronecker_pairing_identity_holds` | `G ≠ 0` ×2 | Nonvanishing is not guaranteed, even on a valid graph.
`kronecker_pairing_identity_holds` | `0 < ε` | Strict positivity excludes zero, allowed by the general optimizer checks.
`rotated_pairing_identity_holds` | `∀ (k : Fin m) (l : Fin n), 0 ≤ D k l` | Nonnegative Lipschitz bound on this event needs a proof for the chosen map.
`rotated_pairing_identity_holds` | `G ≠ 0` ×2 | Nonvanishing is not guaranteed, even on a valid graph.
`rotated_pairing_identity_holds` | `∀ (k : Fin m) (l : Fin n), (QL.transpose * G * QR) k l ≠ 0 → 0 < D k l` | Denominator sign on arbitrary entries or strict positivity on active ones is not a definition.
`grafted_pairing_identity_holds` | `A ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`grafted_pairing_identity_holds` | `B ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`zero_gradient_fixed_point_identity_holds` | `φ 0 = 0` | Zero preservation is a real condition on generic activations or executors.
`zero_gradient_fixed_point_identity_holds` | `∀ (t : ℕ), step1 t 0 0 = (0, 0)` | Zero preservation is a real condition on generic activations or executors.
`zero_gradient_fixed_point_identity_holds` | `∀ (t : ℕ), step2 t 0 0 = (0, 0)` | Zero preservation is a real condition on generic activations or executors.
`zero_gradient_fixed_point_identity_holds` | `W1 0 = 0` | Zero weight initialization is a special configuration, not the optimizer state convention.
`zero_gradient_fixed_point_identity_holds` | `W2 0 = 0` | Zero weight initialization is a special configuration, not the optimizer state convention.
`zero_gradient_fixed_point_identity_holds` | `s1 : ℕ → S1` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`zero_gradient_fixed_point_identity_holds` | `s2 : ℕ → S2` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`batch_gradient_iid_identity_holds` | `∀ (p q : Fin P), p ≠ q → ProbabilityTheory.IndepFun (fun ω => (fun i => δ p i ω, fun j => x p j ω)) (fun ω => (fun i => δ q i ω, fun j => x q j ω)) MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`batch_gradient_iid_identity_holds` | `∀ (p : Fin P) (i : Fin m) (j : Fin n), MeasureTheory.MemLp (fun ω => δ p i ω * x p j ω) 2 MeasureTheory.volume` | Naming this binder caused deterministic isDefEq timeout at the integral. Reverted without raising limits.
`batch_gradient_iid_identity_holds` | `∀ (p : Fin P) (i : Fin m) (j : Fin n), ∫ (ω : Ω), δ p i ω * x p j ω = μ i j` | One moment value shared across samples is stronger than naming a moment per sample.
`batch_gradient_iid_identity_holds` | `∀ (p : Fin P) (i : Fin m) (j : Fin n), ∫ (ω : Ω), (δ p i ω * x p j ω) ^ 2 = s i j` | One moment value shared across samples is stronger than naming a moment per sample.
`sphere_step_pairing_identity_holds` | `0 < ∑ i, ∑ j, W i j ^ 2` | Nonzero parameter radius is required for retraction, not implied by a tensor shape.
`sphere_step_pairing_identity_holds` | `HasFDerivAt ℓ ℓ' W` | Differentiability is not automatic for a generic loss or activation.
`sphere_step_pairing_identity_holds` | `PG ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`sphere_step_pairing_identity_holds` | `ℓ' : (Fin m → Fin n → ℝ) →L[ℝ] ℝ` | Continuous linear map used by the derivative; data binder, not a proof name.
`sphere_step_no_pairing_identity_holds` | `ε < 1 / 8` | The damping threshold relative to the signal or witness is not checked.
`sphere_step_no_pairing_identity_holds` | `5 ≤ steps` | The quantitative band requires a minimum iteration count.
`sphere_step_no_pairing_identity_holds` | `eps ≤ 1` | The damping threshold relative to the signal or witness is not checked.

## 17 · PositionPairing (15)

Theorem | Hypothesis | Why
--- | --- | ---
`position_block_pairing_identity_holds` | `0 ≤ ∑ i, ∑ r, \|G i r\| - ↑m * ↑n * ε` | The damping threshold relative to the signal or witness is not checked.
`position_block_pairing_nnz_identity_holds` | `0 ≤ ∑ i, ∑ r, \|G i r\| - (∑ i, ∑ r, if G i r = 0 then 0 else 1) * ε` | The damping threshold relative to the signal or witness is not checked.
`adam_gain_on_large_sum_identity_holds` | `0 < theta` | Large-signal event or positive threshold not ensured for arbitrary gradients.
`adam_gain_on_large_sum_identity_holds` | `0 < V` | Variance need not be strictly positive.
`adam_gain_on_large_sum_identity_holds` | `eps ^ 2 ≤ theta * V` | The damping threshold relative to the signal or witness is not checked.
`adam_gain_on_large_sum_identity_holds` | `theta * V ≤ S ^ 2` | Large-signal event or positive threshold not ensured for arbitrary gradients.
`gaussian_row_abs_sum_identity_holds` | `∀ (r : Fin n), AdamPositions.StdNoise (Z r)` | Specified random input law is not a declared premise.
`gaussian_row_abs_sum_identity_holds` | `0 < s` | Strictly positive row scale is not guaranteed.
`gaussian_row_abs_sum_identity_holds` | `∑ k, c k * c k ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`gaussian_fixed_delta_pairing_identity_holds` | `∀ (r : Fin n), AdamPositions.StdNoise (Z r)` | Specified random input law is not a declared premise.
`gaussian_fixed_delta_pairing_identity_holds` | `0 < s` | Strictly positive row scale is not guaranteed.
`gaussian_fixed_delta_pairing_identity_holds` | `∑ k, c k * c k ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.
`gaussian_fixed_delta_pairing_zero_identity_holds` | `∀ (r : Fin n), AdamPositions.StdNoise (Z r)` | Specified random input law is not a declared premise.
`gaussian_fixed_delta_pairing_zero_identity_holds` | `0 < s` | Strictly positive row scale is not guaranteed.
`gaussian_fixed_delta_pairing_zero_identity_holds` | `∑ k, c k * c k ≠ 0` | Nonvanishing is not guaranteed, even on a valid graph.

## 17 · StableDegree (86)

Theorem | Hypothesis | Why
--- | --- | ---
`degree_transfer_identity_holds` | `∀ (s : Fin K), Programs.Stab.MsToZero fun n Ws i => G n Ws i s - G' n Ws i s` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_transfer_identity_holds` | `Programs.StableDeg.TailUI (p + 1) G` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_transfer_identity_holds` | `Programs.StableDeg.TailUI (p + 1) G'` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_transfer_identity_holds` | `Limits.PseudoLipschitz f L p` ×2 | Functional regularity is not guaranteed for arbitrary ops or tests.
`degree_transfer_identity_holds` | `1 ≤ R` | Quantitative cutoff range not implied by clipping or event membership.
`degree_upgrade_identity_holds` | `∀ (c : Fin k), ∃ L p, Limits.PseudoLipschitz (fun ξ => Z ξ c) L p` ×4 | Functional regularity is not guaranteed for arbitrary ops or tests.
`degree_upgrade_identity_holds` | `Programs.StableDeg.ConvDeg 1 G Z` ×2 | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `Programs.StableDeg.TailUI (p + 1) G` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `Limits.PseudoLipschitz f L p` ×2 | Functional regularity is not guaranteed for arbitrary ops or tests.
`degree_upgrade_identity_holds` | `0 < ε` ×2 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`degree_upgrade_identity_holds` | `Programs.StableDeg.ConvDeg p G Z` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `0 < η` ×3 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`degree_upgrade_identity_holds` | `0 < C` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`degree_upgrade_identity_holds` | `∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (i : Fin n), ‖A n Ws i‖ ≤ C * (1 + ‖H n Ws i‖)` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`degree_upgrade_identity_holds` | `Programs.StableDeg.TailUI q H` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `Programs.StableDeg.WeakTailUI (p + 1) G` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `Programs.Stab.BddInProb fun n Ws => (∑ i, ‖G n Ws i‖ ^ (2 * q)) / ↑n` | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`degree_upgrade_identity_holds` | `0 < δ` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`degree_upgrade_identity_holds` | `δ : ENNReal` | Extended nonnegative tolerance in the shared WeakTailUI definition.
`stable_master_degree_identity_holds` | `∀ k < K, Programs.GenX.MsStab (φ k) fun c => Programs.GenX.momStar mat tr σ φ ψ K ↑c` ×2 | Program stability is a substantive limit hypothesis.
`stable_master_degree_identity_holds` | `∀ b ≤ K, Programs.GenX.AvgStab (ψ b) fun c => Programs.GenX.momStar mat tr σ φ ψ K ↑c` ×2 | Program stability is a substantive limit hypothesis.
`stable_master_degree_identity_holds` | `Programs.GenX.JointPL φ` | Functional regularity is not guaranteed for arbitrary ops or tests.
`stable_master_degree_identity_holds` | `Programs.GenX.JointPL ψ` | Functional regularity is not guaranteed for arbitrary ops or tests.
`stable_master_degree_identity_holds` | `Programs.GenX.RankStableG mat tr σ φ ψ K` | Program stability is a substantive limit hypothesis.
`stable_master_degree_identity_holds` | `0 < η` ×2 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`stable_master_degree_identity_holds` | `p ≤ 1` | The degree cap excludes higher-order observables.
`mlp_t_steps_degree_identity_holds` | `Programs.GenX.Lip act` | Functional regularity is not guaranteed for arbitrary ops or tests.
`mlp_t_steps_degree_identity_holds` | `Programs.GenX.Lip dact` | Functional regularity is not guaranteed for arbitrary ops or tests.
`mlp_t_steps_degree_identity_holds` | `Programs.GenX.Lip dl` | Functional regularity is not guaranteed for arbitrary ops or tests.
`mlp_t_steps_degree_identity_holds` | `∃ B, ∀ (x : ℝ), \|dact x\| ≤ B` | Bounded or Lipschitz derivative is not true of every activation.
`adam_net_avg_degree_identity_holds` | `Programs.AdamMlp.Reg c` | Reg includes Lipschitz maps, bounded activation and derivative, strict β₂ and ε positivity.
`adam_init_gvars_tailui_identity_holds` | `0 < η` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_avg_all_degrees_identity_holds` | `Programs.AdamMlp.Reg c` ×3 | Reg includes Lipschitz maps, bounded activation and derivative, strict β₂ and ε positivity.
`adam_net_avg_all_degrees_identity_holds` | `∀ (d : Fin D), (sel d).2 ≤ T` ×3 | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_net_avg_all_degrees_identity_holds` | `∀ (d : Fin D), (sel d).1 = 2 → ∀ t < (sel d).2, Programs.cholRec (Programs.cls (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr) (Programs.GenX.gramG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun x => 1) (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.bI t) (Programs.GenX.thetaStarG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun x => 1) (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.idealPsi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.K T) (Programs.AdamMlp.bI t))) (Programs.AdamMlp.bI t) (Programs.AdamMlp.bI t) ≠ 0` | Nonzero transposed pivots are not guaranteed.
`adam_net_avg_all_degrees_identity_holds` | `Limits.PseudoLipschitz f L p` ×3 | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_avg_all_degrees_identity_holds` | `0 < ε` ×3 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_avg_all_degrees_identity_holds` | `∀ (d : Fin D), (sel d).1 = 2 → (sel d).2 = 0` | This special selection excludes trained h2; not universal.
`adam_net_avg_all_degrees_identity_holds` | `c.η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_net_avg_all_degrees_identity_holds` | `Function.Injective c.act` | Activation injectivity and nonzero, nonconstant derivative are not general.
`adam_net_avg_all_degrees_identity_holds` | `∀ (x : ℝ), c.dact x ≠ 0` | Activation injectivity and nonzero, nonconstant derivative are not general.
`adam_net_avg_all_degrees_identity_holds` | `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation injectivity and nonzero, nonconstant derivative are not general.
`adam_net_avg_all_degrees_identity_holds` | `∀ t < T, c.dl (Programs.AdamMlp.fLim c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) t) ≠ 0` | Loss derivative may vanish at a limit output.
`adam_net_avg_all_degrees_identity_holds` | `0 ≤ c.β₁` | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_net_avg_all_degrees_identity_holds` | `c.β₁ < 1` | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_net_avg_all_degrees_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_net_avg_all_degrees_identity_holds` | `β₂ < 1` | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_net_avg_all_degrees_identity_holds` | `0 < e0` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_net_avg_all_degrees_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_net_avg_all_degrees_identity_holds` | `0 ≤ β₁` | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_net_avg_all_degrees_identity_holds` | `β₁ < 1` | Shared all_degrees_identity or PIVOT_CLASS; tagging here would also edit another batch.
`adam_loss_scalar_bound_identity_holds` | `Programs.AdamMlp.Reg c` | Reg includes Lipschitz maps, bounded activation and derivative, strict β₂ and ε positivity.
`tailui_algebra_identity_holds` | `0 < C` ×2 | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ), \|a n Ws\| ≤ C` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `Programs.StableDeg.TailUI q H` ×3 | A tail, tightness or convergence bound on the array is not guaranteed by execution.
`tailui_algebra_identity_holds` | `0 < η` ×3 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`tailui_algebra_identity_holds` | `0 ≤ CA` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `0 ≤ CB` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (i : Fin n), ‖A n Ws i‖ ≤ CA * (1 + ‖H n Ws i‖)` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (i : Fin n), ‖B n Ws i‖ ≤ CB * (1 + ‖H n Ws i‖)` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`tailui_algebra_identity_holds` | `Filter.Tendsto (fun n => (Programs.matsLaw M n) {Ws \| C < \|a n Ws\|}) Filter.atTop (nhds 0)` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.

## 17 · AdamNet (63)

Theorem | Hypothesis | Why
--- | --- | ---
`adam_net_exec_eq_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_exec_eq_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_exec_eq_identity_holds` | `Ws : Programs.Idx (net.nMat T) n → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`adam_net_mom_limit_identity_holds` | `net.RegPW` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_mom_limit_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_mom_limit_identity_holds` | `net.NoAtom T (net.Ostar T)` | Zero mass at every kink is a distributional restriction.
`adam_net_mom_limit_identity_holds` | `0 < ε` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_mom_limit_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_avg_limit_identity_holds` | `net.RegPW` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_avg_limit_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_avg_limit_identity_holds` | `net.NoAtom T (net.Ostar T)` | Zero mass at every kink is a distributional restriction.
`adam_net_avg_limit_identity_holds` | `∀ (d : Fin D), Programs.AdamNet.RE.Reg net.Bdd (sel d).1 ∧ (sel d).2 ≤ T` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_avg_limit_identity_holds` | `Limits.PseudoLipschitz f L 1` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_avg_limit_identity_holds` | `0 < ε` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_avg_limit_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_own_limit_identity_holds` | `net.RegPW` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_own_limit_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_own_limit_identity_holds` | `net.NoAtom T (net.Ostar T)` | Zero mass at every kink is a distributional restriction.
`adam_net_own_limit_identity_holds` | `0 < ε` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_own_limit_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_own_limit_identity_holds` | `a : Tag` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`adam_net_vown_limit_identity_holds` | `net.RegPW` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_vown_limit_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_vown_limit_identity_holds` | `net.NoAtom T (net.Ostar T)` | Zero mass at every kink is a distributional restriction.
`adam_net_vown_limit_identity_holds` | `∀ (d : Fin D), Programs.AdamNet.RE.Reg net.Bdd (rs d)` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_vown_limit_identity_holds` | `0 < ε` ×2 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_vown_limit_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_step_alignment_identity_holds` | `Programs.AdamNet.StepReg c` | StepReg includes ε > 0; the optimizer permits zero.
`adam_net_step_alignment_identity_holds` | `Programs.AdamNet.L2Vec μ L` | These are arbitrary limit-law vectors; measurable L² under the limit measure needs justification.
`adam_net_step_alignment_identity_holds` | `Programs.AdamNet.L2Vec μ' R` | These are arbitrary limit-law vectors; measurable L² under the limit measure needs justification.
`adam_net_step_alignment_identity_holds` | `0 < ∑ p, ∑ q, (∫ (ξ : α), L ξ p * L ξ q ∂μ) * ∫ (ξ' : β), R ξ' p * R ξ' q ∂μ'` | Nonzero update or Gram signal is not guaranteed by execution.
`adam_net_const_history_identity_holds` | `Programs.AdamNet.StepReg c` | StepReg includes ε > 0; the optimizer permits zero.
`adam_net_zero_lr_static_identity_holds` | `net.Reg` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_zero_lr_static_identity_holds` | `net.OuterPL Of` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_zero_lr_static_identity_holds` | `net.ZeroLr` | All rates zero is a special configuration.
`adam_net_zero_lr_static_identity_holds` | `net.AvgLimit T Of` | Limit or consistency of these supplied outer maps is not automatic.
`adam_net_zero_lr_static_identity_holds` | `net.Consistent T Of` | Limit or consistency of these supplied outer maps is not automatic.
`adam_net_zero_lr_static_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_zero_lr_static_identity_holds` | `Of : net.OuterFns` | Outer functions used throughout; data indexed by the bundled network.
`adam_net_parity_identity_holds` | `net.Reg` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_parity_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_parity_identity_holds` | `net.Parity T fm fv ρ ρv J` | Sign-flip symmetry or the required parity is not guaranteed.
`adam_net_parity_identity_holds` | `ρ t a ≠ 1` | Sign-flip symmetry or the required parity is not guaranteed.
`adam_net_parity_identity_holds` | `net.OwnPar ρ ρv k false t 0` | Sign-flip symmetry or the required parity is not guaranteed.
`adam_net_parity_identity_holds` | `0 < ε` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`adam_net_parity_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_parity_identity_holds` | `ρ : ℕ → Tag → SignType` | Sign-valued parity map used in the statement; data, not a proof.
`adam_net_parity_identity_holds` | `ρv : ℕ → Vec → SignType` | Sign-valued parity map used in the statement; data, not a proof.
`adam_net_parity_identity_holds` | `a : Tag` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`adam_net_lr_continuity_identity_holds` | `net.Reg` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_lr_continuity_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_lr_continuity_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_lr_continuity_identity_holds` | `a : Tag` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`adam_net_small_lr_positivity_identity_holds` | `net.Reg` | Reg requires regular instructions and gradients plus positive β₂ and all group epsilons.
`adam_net_small_lr_positivity_identity_holds` | `net.WF` | Reads must decrease the supplied rank; a topological numbering is not enforced for arbitrary AdamNet data.
`adam_net_small_lr_positivity_identity_holds` | `net.mlr k ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_net_small_lr_positivity_identity_holds` | `0 < ∫ (ξ : Fin ((net.scaleLr 0).K T) → ℝ), Programs.AdamNet.Net.dir T ((net.scaleLr 0).Ostar T) k false e ξ ^ 2 ∂Programs.stdPi ((net.scaleLr 0).K T)` | Nonzero update or Gram signal is not guaranteed by execution.
`adam_net_small_lr_positivity_identity_holds` | `∀ (d : Fin D), Programs.AdamNet.RE.Reg net.Bdd (rs d)` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_net_small_lr_positivity_identity_holds` | `0 < net.vownDir T vs rs t 0` | Nonzero update or Gram signal is not guaranteed by execution.
`adam_net_small_lr_positivity_identity_holds` | `net.vownDirMean T vs rs t 0 ≠ 0` | Nonzero update or Gram signal is not guaranteed by execution.
`adam_net_small_lr_positivity_identity_holds` | `net : Programs.AdamNet.Net Tag Mat Vec` | Body uses net and its proof-carrying numbering (fields below).
`adam_net_small_lr_positivity_identity_holds` | `a : Tag` | bundle@-; dependent data or index used in the statement, not an anonymous proof.

## 17 · AdamRelu (31)

Theorem | Hypothesis | Why
--- | --- | ---
`adam_relu_outer_pair_identity_holds` | `Programs.GenX.Lip dl` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_outer_pair_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_outer_pair_identity_holds` | `0 < ε` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_null_h2_identity_holds` | `Programs.GenX.Lip dl` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_null_h2_identity_holds` | `∀ t < T, dl (∫ (ξ : Fin (Programs.AdamMlp.K T) → ℝ), Programs.AdamMlp.vv (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t * (Programs.AdamRelu.rcfg dl η β₁ β₂ ε).act (Programs.AdamMlp.h2 (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t) ∂Programs.stdPi (Programs.AdamMlp.K T)) ≠ 0` | Loss derivative may vanish at a limit output.
`adam_relu_null_h2_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_relu_null_h2_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_null_h2_identity_holds` | `0 < ε` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_null_h1_identity_holds` | `Programs.GenX.Lip dl` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_null_h1_identity_holds` | `∀ t < T, dl (∫ (ξ : Fin (Programs.AdamMlp.K T) → ℝ), Programs.AdamMlp.vv (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t * (Programs.AdamRelu.rcfg dl η β₁ β₂ ε).act (Programs.AdamMlp.h2 (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t) ∂Programs.stdPi (Programs.AdamMlp.K T)) ≠ 0` | Loss derivative may vanish at a limit output.
`adam_relu_null_h1_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_relu_null_h1_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_null_h1_identity_holds` | `0 < ε` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_t_steps_limit_momentum_identity_holds` | `Programs.GenX.Lip dl` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_t_steps_limit_momentum_identity_holds` | `∀ t < T, dl (∫ (ξ : Fin (Programs.AdamMlp.K T) → ℝ), Programs.AdamMlp.vv (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t * (Programs.AdamRelu.rcfg dl η β₁ β₂ ε).act (Programs.AdamMlp.h2 (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) (Programs.AdamMlp.uStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) (Programs.AdamMlp.zStar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T (Programs.AdamMlp.Fstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) (Programs.AdamMlp.Gstar (Programs.AdamRelu.rcfg dl η β₁ β₂ ε) T) ξ) t) ∂Programs.stdPi (Programs.AdamMlp.K T)) ≠ 0` | Loss derivative may vanish at a limit output.
`adam_relu_t_steps_limit_momentum_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_relu_t_steps_limit_momentum_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_t_steps_limit_momentum_identity_holds` | `0 < ε` ×3 | One strict Adam epsilon (zero permitted), two tolerances from shared ToZero.
`adam_relu_t_steps_limit_momentum_identity_holds` | `Limits.PseudoLipschitz f L 1` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_logistic_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_relu_logistic_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_logistic_identity_holds` | `0 < ε` ×3 | One strict Adam epsilon (zero permitted), two tolerances from shared ToZero.
`adam_relu_logistic_identity_holds` | `Limits.PseudoLipschitz f L 1` | Functional regularity is not guaranteed for arbitrary ops or tests.
`adam_relu_squared_identity_holds` | `y ≠ 0` | Target size or nonvanishing is not guaranteed for user data.
`adam_relu_squared_identity_holds` | `η ≠ 0` | Learning-rate restriction is not guaranteed for user settings.
`adam_relu_squared_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_relu_squared_identity_holds` | `0 < ε` | Strict positivity excludes zero, allowed by the general optimizer checks.

## 18 · AdamSde (101)

Theorem | Hypothesis | Why
--- | --- | ---
`adam_sde_centring_identity_holds` | `∀ (k : Fin n), MeasureTheory.Integrable (fun y => y) (μ k)` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_centring_identity_holds` | `∀ (k : Fin n), MeasureTheory.Measure.map (fun y => -y) (μ k) = μ k` | Sign symmetry is a law assumption.
`adam_sde_centring_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_centring_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (μ k) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_centring_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_cross_covariance_identity_holds` | `MeasureTheory.Integrable (fun y => y ^ 2) μ` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_cross_covariance_identity_holds` | `MeasureTheory.Measure.map (fun y => -y) μ = μ` | Sign symmetry is a law assumption.
`adam_sde_cross_covariance_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_cross_covariance_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) μ MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_cross_covariance_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_susceptibility_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_susceptibility_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_susceptibility_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_linear_response_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_linear_response_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_linear_response_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_linear_response_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_linear_response_identity_holds` | `∀ (k : Fin n), c k = 0 → a k = 0` | Numerator support must be covered by the denominator; not ensured for arbitrary rows.
`adam_sde_linear_response_identity_holds` | `∑ k, a k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_linear_response_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_susceptibility_bounds_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_susceptibility_bounds_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), 0 ≤ a k` | General filter rows need not have nonnegative entries.
`adam_sde_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_susceptibility_bounds_identity_holds` | `∑ k, a k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_susceptibility_bounds_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_denominator_second_moment_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_denominator_second_moment_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_denominator_second_moment_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_denominator_fourth_moment_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_denominator_fourth_moment_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_denominator_fourth_moment_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_denominator_window_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_denominator_window_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_denominator_window_identity_holds` | `∀ (t : Fin K), ∑ k, c t k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_integrated_covariance_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_integrated_covariance_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_integrated_covariance_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_integrated_covariance_identity_holds` | `∀ (t : Fin K) (k : Fin n), 0 ≤ a t k` | General filter rows need not have nonnegative entries.
`adam_sde_integrated_covariance_identity_holds` | `∀ (t : Fin K) (k : Fin n), 0 ≤ c t k` | General filter rows need not have nonnegative entries.
`adam_sde_integrated_covariance_identity_holds` | `∀ (t : Fin K), ∑ k, c t k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_executed_tie_identity_holds` | `0 < s` | The gradient noise scale may vanish.
`adam_sde_ema_lambda_identity_holds` | `0 < b2` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_var_m_lower_identity_holds` | `∀ (t : Fin K), ∑ k, a t k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_neg_moment_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_neg_moment_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_neg_moment_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_neg_moment_identity_holds` | `0 < cs` | Requires more than 2p weights above a positive floor; general rows need not have this mass.
`adam_sde_neg_moment_identity_holds` | `2 * p < m` | Requires more than 2p weights above a positive floor; general rows need not have this mass.
`adam_sde_neg_moment_identity_holds` | `m ≤ {k \| cs ≤ c k}.card` | Requires more than 2p weights above a positive floor; general rows need not have this mass.
`adam_sde_linear_response_uniform_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_linear_response_uniform_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_linear_response_uniform_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_linear_response_uniform_identity_holds` | `∀ (k : Fin n), 0 ≤ a k` | General filter rows need not have nonnegative entries.
`adam_sde_linear_response_uniform_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_linear_response_uniform_identity_holds` | `∀ (k : Fin n), c k = 0 → a k = 0` | Numerator support must be covered by the denominator; not ensured for arbitrary rows.
`adam_sde_linear_response_uniform_identity_holds` | `∑ k, a k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_linear_response_uniform_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_linear_response_uniform_identity_holds` | `0 < K` | Positive reciprocal-moment bound needs a separate estimate.
`adam_sde_linear_response_uniform_identity_holds` | `∀ (s : ℝ), \|s\| ≤ 1 → MeasureTheory.Integrable (fun ω => 1 / ∑ k, c k * (s + ξ k ω) ^ 2) MeasureTheory.volume ∧ ∫ (ω : Ω), 1 / ∑ k, c k * (s + ξ k ω) ^ 2 ≤ K` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_ema_linear_response_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_ema_linear_response_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_ema_linear_response_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_ema_linear_response_identity_holds` | `bmin ≤ b2` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_ema_linear_response_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_ema_linear_response_identity_holds` | `2 ≤ ↑t` | Requires at least three history samples; not implied by t indexing the window.
`adam_sde_ema_neg_moment_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_ema_neg_moment_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_ema_neg_moment_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_ema_neg_moment_identity_holds` | `∀ (K : ℕ), bmin ≤ b2 K ∧ b2 K < 1` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_linear_response_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_linear_response_efree_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_linear_response_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_linear_response_efree_identity_holds` | `∀ (k : Fin n), 0 ≤ a k` | General filter rows need not have nonnegative entries.
`adam_sde_linear_response_efree_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_linear_response_efree_identity_holds` | `∀ (k : Fin n), c k = 0 → a k = 0` | Numerator support must be covered by the denominator; not ensured for arbitrary rows.
`adam_sde_linear_response_efree_identity_holds` | `∑ k, a k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_linear_response_efree_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_linear_response_efree_identity_holds` | `0 < K₁` | Positive reciprocal-moment bound needs a separate estimate.
`adam_sde_linear_response_efree_identity_holds` | `0 < K₃` | Positive reciprocal-moment bound needs a separate estimate.
`adam_sde_linear_response_efree_identity_holds` | `∀ (s : ℝ), \|s\| ≤ 1 → MeasureTheory.Integrable (fun ω => 1 / ∑ k, c k * (s + ξ k ω) ^ 2) MeasureTheory.volume ∧ ∫ (ω : Ω), 1 / ∑ k, c k * (s + ξ k ω) ^ 2 ≤ K₁` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_linear_response_efree_identity_holds` | `∀ (s : ℝ), \|s\| ≤ 1 → MeasureTheory.Integrable (fun ω => 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ 3) MeasureTheory.volume ∧ ∫ (ω : Ω), 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ 3 ≤ K₃` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_ema_linear_response_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_ema_linear_response_efree_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_ema_linear_response_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_ema_linear_response_efree_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_ema_linear_response_efree_identity_holds` | `∀ (K : ℕ), 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_integrated_covariance_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_integrated_covariance_efree_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_integrated_covariance_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_integrated_covariance_efree_identity_holds` | `0 < K₂` | Positive reciprocal-moment bound needs a separate estimate.
`adam_sde_integrated_covariance_efree_identity_holds` | `∀ (t : Fin K) (k : Fin n), 0 ≤ a t k` | General filter rows need not have nonnegative entries.
`adam_sde_integrated_covariance_efree_identity_holds` | `∀ (t : Fin K) (k : Fin n), 0 ≤ c t k` | General filter rows need not have nonnegative entries.
`adam_sde_integrated_covariance_efree_identity_holds` | `∀ (t : Fin K) (k : Fin n), c t k = 0 → a t k = 0` | Numerator support must be covered by the denominator; not ensured for arbitrary rows.
`adam_sde_integrated_covariance_efree_identity_holds` | `∀ (t : Fin K), t₀ ≤ ↑t → MeasureTheory.Integrable (fun ω => 1 / (∑ k, c t k * ξ k ω ^ 2) ^ 2) MeasureTheory.volume ∧ ∫ (ω : Ω), 1 / (∑ k, c t k * ξ k ω ^ 2) ^ 2 ≤ K₂` | Moment or integrability requirement on the innovation law, not an executed float.
`adam_sde_ema_integrated_covariance_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_ema_integrated_covariance_efree_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_ema_integrated_covariance_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_ema_integrated_covariance_efree_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_ema_integrated_covariance_efree_identity_holds` | `∀ (K : ℕ), 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1` | A uniform positive β₂ floor is stronger than the checked per-group range.

## 18 · AdamSdeLimit (15)

Theorem | Hypothesis | Why
--- | --- | ---
`adam_sde_limit_classes_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_limit_classes_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_limit_classes_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_limit_classes_identity_holds` | `0 ≤ φ` | Sign restriction on signal/noise ratio is not guaranteed.
`adam_sde_limit_classes_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_limit_classes_identity_holds` | `∀ (K : ℕ), 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 ∧ 0 < s K` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_limit_classes_scaling_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_limit_classes_scaling_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_limit_classes_scaling_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_limit_classes_scaling_holds` | `0 ≤ φ` | Sign restriction on signal/noise ratio is not guaranteed.
`adam_sde_limit_classes_scaling_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_limit_classes_scaling_holds` | `∀ (K : ℕ), 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 ∧ 0 < s K` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_limit_decay_identity_holds` | `0 ≤ l` | Decay magnitude or horizon restriction is not implied by general decay validation.
`adam_sde_limit_decay_identity_holds` | `2 * l ≤ ↑K` | Decay magnitude or horizon restriction is not implied by general decay validation.
`adam_sde_limit_decay_scaling_holds` | `0 < c` | Decay magnitude or horizon restriction is not implied by general decay validation.

## 18 · AdamSdeVariants (34)

Theorem | Hypothesis | Why
--- | --- | ---
`adam_sde_mixture_tie_identity_holds` | `b3 < 1` | slow_beta can round to 1 at large memory; no strict upper check.
`adam_sde_mixture_tie_identity_holds` | `0 < s` | The gradient noise scale may vanish.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), 0 ≤ a k` | General filter rows need not have nonnegative entries.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_scaled_susceptibility_bounds_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_scaled_linear_response_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_scaled_linear_response_identity_holds` | `∀ (k : Fin n), ProbabilityTheory.HasLaw (ξ k) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_scaled_linear_response_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_scaled_linear_response_identity_holds` | `∀ (k : Fin n), 0 ≤ c k` | General filter rows need not have nonnegative entries.
`adam_sde_scaled_linear_response_identity_holds` | `∀ (k : Fin n), c k = 0 → a k = 0` | Numerator support must be covered by the denominator; not ensured for arbitrary rows.
`adam_sde_scaled_linear_response_identity_holds` | `0 < ∑ k, a k` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_scaled_linear_response_identity_holds` | `∑ k, c k = 1` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_scaled_var_m_lower_identity_holds` | `∀ (t : Fin K), 1 ≤ ∑ k, a t k` | Weight mass or moment condition on general rows, not a definition of those rows.
`adam_sde_mixture_linear_response_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_mixture_linear_response_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_mixture_linear_response_identity_holds` | `b3 < 1` | slow_beta can round to 1 at large memory; no strict upper check.
`adam_sde_mixture_linear_response_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_linear_response_identity_holds` | `bmin ≤ b2` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_linear_response_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_mixture_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_mixture_efree_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_mixture_efree_identity_holds` | `b3 < 1` | slow_beta can round to 1 at large memory; no strict upper check.
`adam_sde_mixture_efree_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_efree_identity_holds` | `bmin ≤ b2` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_sde_mixture_covariance_efree_identity_holds` | `ProbabilityTheory.iIndepFun ξ MeasureTheory.volume` | Independence is a joint-law assumption, not implied by the individual draws.
`adam_sde_mixture_covariance_efree_identity_holds` | `∀ (j : ℕ), ProbabilityTheory.HasLaw (ξ j) (ProbabilityTheory.gaussianReal 0 1) MeasureTheory.volume` | Specified random input law is not a declared premise.
`adam_sde_mixture_covariance_efree_identity_holds` | `b3 < 1` | slow_beta can round to 1 at large memory; no strict upper check.
`adam_sde_mixture_covariance_efree_identity_holds` | `0 < bmin` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_covariance_efree_identity_holds` | `bmin ≤ b2` | A uniform positive β₂ floor is stronger than the checked per-group range.
`adam_sde_mixture_covariance_efree_identity_holds` | `0 < e` | Strict positivity excludes zero, allowed by the general optimizer checks.

## 18 · Coefficients (26)

Theorem | Hypothesis | Why
--- | --- | ---
`coefficient_certificate_identity_holds` | `c : Coefficients.Certificate` | Data used by checker or conclusion. Coef and Certificate have no Prop fields.
`coefficient_certificate_identity_holds` | `k : Coefficients.Coef` | Data used by checker or conclusion. Coef and Certificate have no Prop fields.
`coef_algebraic_analytic_identity_holds` | `Coefficients.Expr.Regular k (Coefficients.extend θ0) e` | Requires valid indices, nonzero divisors and positive square-root inputs.
`cross_entropy_uniform_gradient_identity_holds` | `2 ≤ V` | A nonempty vocabulary can have just one entry.
`cross_entropy_exchangeable_gradient_identity_holds` | `∀ (σ : Equiv.Perm (Fin V)), MeasureTheory.Measure.map (fun ω => (s ω ∘ ⇑σ, y ω)) μ = MeasureTheory.Measure.map (fun ω => (s ω, y ω)) μ` | Joint law must be invariant under all logit permutations with label fixed.
`relu_shift_tail_lower_identity_holds` | `0 < v` | Variance need not be strictly positive.
`relu_shift_tail_lower_identity_holds` | `0 ≤ L` | Shift magnitude depends on the update; its sign is not checked here.
`gaussian_regression_identity_holds` | `ProbabilityTheory.HasGaussianLaw (fun ω => (X ω, Y ω)) P₁` | Specified random input law is not a declared premise.
`gaussian_regression_identity_holds` | `∫ (x : Ω₁), X x ∂P₁ = 0` | Positive variance and centering are not implied by Gaussianity.
`gaussian_regression_identity_holds` | `∫ (x : Ω₁), Y x ∂P₁ = 0` | Positive variance and centering are not implied by Gaussianity.
`gaussian_regression_identity_holds` | `0 < ProbabilityTheory.variance Y P₁` | Positive variance and centering are not implied by Gaussianity.
`gaussian_regression_identity_holds` | `Measurable fun p => g p.1 p.2` | Generic regression function under the ideal law; not an executed float guarantee.
`gaussian_regression_identity_holds` | `MeasureTheory.Integrable (fun ω => g (A ω.2) (Y ω.1)) (P₁.prod P₂)` | Generic regression function under the ideal law; not an executed float guarantee.
`gaussian_regression_identity_holds` | `MeasureTheory.Integrable (fun ω => X ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂)` | Generic regression function under the ideal law; not an executed float guarantee.
`gaussian_regression_identity_holds` | `MeasureTheory.Integrable (fun ω => Y ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂)` | Generic regression function under the ideal law; not an executed float guarantee.
`adam_step_half_identity_holds` | `0 < \|g\|` | Nonvanishing is not guaranteed, even on a valid graph.
`adam_step_half_identity_holds` | `ε ≤ \|g\|` | The damping threshold relative to the signal or witness is not checked.
`fixed_norm_output_lower_identity_holds` | `0 < v` | Variance need not be strictly positive.
`fixed_norm_output_lower_identity_holds` | `MeasureTheory.Measure.map (x ⟨0, hr_at_least_one_term⟩) P = ProbabilityTheory.gaussianReal 0 v.toNNReal` | Specified random input law is not a declared premise.
`smooth_shift_lower_identity_holds` | `∀ (x : ℝ), HasDerivAt F (F' x) x` | Differentiability is not automatic for a generic loss or activation.
`smooth_shift_lower_identity_holds` | `∀ (x y : ℝ), \|F' x - F' y\| ≤ S2 * \|x - y\|` | Bounded or Lipschitz derivative is not true of every activation.
`smooth_shift_lower_identity_holds` | `0 ≤ η` | Learning-rate restriction is not guaranteed for user settings.
`smooth_readout_bracket_gelu_identity_holds` | `σ : NNReal` | Nonnegative variance subtype used by the Gaussian measure; cannot rename as a proof.
`smooth_readout_bracket_gelu_identity_holds` | `τ : NNReal` | Nonnegative variance subtype used by the Gaussian measure; cannot rename as a proof.
`smooth_readout_bracket_silu_identity_holds` | `σ : NNReal` | Nonnegative variance subtype used by the Gaussian measure; cannot rename as a proof.
`smooth_readout_bracket_silu_identity_holds` | `τ : NNReal` | Nonnegative variance subtype used by the Gaussian measure; cannot rename as a proof.

## 18 · UniformInTime (15)

Theorem | Hypothesis | Why
--- | --- | ---
`uniform_in_time_identity_holds` | `0 < η` | Learning-rate restriction is not guaranteed for user settings.
`uniform_in_time_identity_holds` | `η ≤ 1 / 784` | Learning-rate restriction is not guaranteed for user settings.
`uniform_in_time_identity_holds` | `\|y\| ≤ (2 ^ 79)⁻¹` | Target size or nonvanishing is not guaranteed for user data.
`uniform_in_time_order_one_identity_holds` | `0 < η` | Learning-rate restriction is not guaranteed for user settings.
`uniform_in_time_order_one_identity_holds` | `η ≤ (2 ^ 960)⁻¹` | Learning-rate restriction is not guaranteed for user settings.
`uniform_in_time_order_one_identity_holds` | `\|y\| ≤ 1` | Target size or nonvanishing is not guaranteed for user data.
`feature_learning_identity_holds` | `0 < η` | Learning-rate restriction is not guaranteed for user settings.
`feature_learning_identity_holds` | `η * \|y\| ≤ 1 / 98304` | Target size or nonvanishing is not guaranteed for user data.
`feature_learning_identity_holds` | `y ≠ 0` | Target size or nonvanishing is not guaranteed for user data.
`adam_uniform_in_time_identity_holds` | `0 < β₂` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_uniform_in_time_identity_holds` | `0 < e0` | Strict positivity excludes zero, allowed by the general optimizer checks.
`adam_uniform_in_time_identity_holds` | `1 ≤ Y` | Target size or nonvanishing is not guaranteed for user data.
`adam_uniform_in_time_identity_holds` | `\|y\| ≤ Y` | Target size or nonvanishing is not guaranteed for user data.
`adam_uniform_in_time_identity_holds` | `0 < η` | Learning-rate restriction is not guaranteed for user settings.
`adam_uniform_in_time_identity_holds` | `η ≤ UniformInTime.Adam.eta0 e0 β₁ Y` | Learning-rate restriction is not guaranteed for user settings.

## 18 · VardimPL (76)

Theorem | Hypothesis | Why
--- | --- | ---
`netsor_master_vardim_real_pl_identity_holds` | `VardimReal.PLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`netsor_master_vardim_real_pl_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Functional regularity is not guaranteed for arbitrary ops or tests.
`netsor_master_vardim_real_pl_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude unbalanced sequences.
`netsor_master_vardim_real_pl_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`netsor_master_vardim_real_pl_identity_holds` | `ε > 0` | Tolerance introduced by unfolding a shared convergence or tail predicate.
`vardim_pl_law_stability_identity_holds` | `VardimReal.PLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_pl_law_stability_identity_holds` | `∀ (j : ℕ), VardimReal.PLProgram { M := S.M, source := S.source, target := S.target, mat := S.mat, tr := S.tr, σ := S.σ, φ := φs j, ψ := S.ψ, momentClass := S.momentClass } T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_pl_law_stability_identity_holds` | `∀ k < T, ∀ (u : Fin k → ℝ), Filter.Tendsto (fun j => S.σ k * φs j k 0 u) Filter.atTop (nhds (S.σ k * S.φ k 0 u))` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_pl_law_stability_identity_holds` | `∀ (j : ℕ), Limits.PseudoLipschitz (ψs j) Lψ pψ` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_pl_law_stability_identity_holds` | `∀ (x : Fin T → ℝ), Filter.Tendsto (fun j => ψs j x) Filter.atTop (nhds (ψ x))` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_pl_law_stability_identity_holds` | `∀ (j : ℕ) (c : C), 0 < ρs j c` | Strictly positive limiting ratios exclude unbalanced sequences.
`vardim_pl_law_stability_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude unbalanced sequences.
`vardim_pl_law_stability_identity_holds` | `Filter.Tendsto ρs Filter.atTop (nhds ρ)` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`truncation_l1_identity_holds` | `VardimReal.PLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`truncation_l1_identity_holds` | `Limits.PseudoLipschitz ψ Lψ pψ` | Functional regularity is not guaranteed for arbitrary ops or tests.
`pl_master_witnesses_identity_holds` | `∀ (c : Bool), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (VardimReal.tanhRatio c))` ×2 | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`pl_master_witnesses_identity_holds` | `ε > 0` ×2 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`uniform_moments_feedback_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`uniform_moments_pl_identity_holds` | `VardimReal.PLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`lipschitz_program_moments_identity_holds` | `VardimReal.FeedbackLipProgram S T L Lm` | Functional regularity is not guaranteed for arbitrary ops or tests.
`lipschitz_program_moments_identity_holds` | `∀ k < T, \|S.σ k * S.φ k 0 0\| ≤ B ∧ \|S.ψ k 0 0\| ≤ B` | A uniform bias bound for these program maps is not supplied.
`lipschitz_program_moments_identity_holds` | `VardimReal.Balanced N R ν` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`clipping_defect_from_predecessor_moments_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`clipping_defect_from_predecessor_moments_identity_holds` | `VardimReal.Balanced N R ν` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`clipping_defect_from_predecessor_moments_identity_holds` | `∀ j < k, ∀ (r : ℕ), ∫⁻ (W : VardimReal.WIdx S N → ℝ), ENNReal.ofReal (VardimReal.empMoment S N W j r) ∂VardimReal.law S N ≤ ENNReal.ofReal (Mo j r)` | Assumed moment, growth or clipping-error estimate; not a pointwise execution fact.
`clipping_defect_from_predecessor_moments_identity_holds` | `∀ b < k, ∀ (r : ℕ), ∫⁻ (W : VardimReal.WIdx S N → ℝ), ENNReal.ofReal (\|VardimReal.outMoment S N W b\| ^ r) ∂VardimReal.law S N ≤ ENNReal.ofReal (Ms b r)` | Assumed moment, growth or clipping-error estimate; not a pointwise execution fact.
`clipping_defect_from_predecessor_moments_identity_holds` | `1 ≤ K` | Quantitative cutoff range not implied by clipping or event membership.
`adaptive_clipping_closes_moments_identity_holds` | `P ≤ a` | Assumed moment, growth or clipping-error estimate; not a pointwise execution fact.
`adaptive_clipping_closes_moments_identity_holds` | `0 ≤ C₁` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`adaptive_clipping_closes_moments_identity_holds` | `0 ≤ C₂` | Uniform growth bound or sign of its constant is not forced by finite-width execution.
`adaptive_clipping_closes_moments_identity_holds` | `∀ (K : ℝ), 1 ≤ K → ∫⁻ (ω : Ω), ENNReal.ofReal ((∑ i, \|z K i ω\| ^ (4 * q)) / ↑(Fintype.card ι)) ∂μ ≤ ENNReal.ofReal (C₁ * K ^ (4 * q * P))` | Assumed moment, growth or clipping-error estimate; not a pointwise execution fact.
`adaptive_clipping_closes_moments_identity_holds` | `∀ (K : ℝ), 1 ≤ K → ∫⁻ (ω : Ω), ENNReal.ofReal ((∑ i, (y i ω - z K i ω) ^ 2) / ↑(Fintype.card ι)) ∂μ ≤ ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1)))` | Assumed moment, growth or clipping-error estimate; not a pointwise execution fact.
`event_poincare_moments_identity_holds` | `VardimReal.Balanced N R ν` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`event_poincare_moments_identity_holds` | `0 ≤ D` | Nonnegative Lipschitz bound on this event needs a proof for the chosen map.
`event_poincare_moments_identity_holds` | `∀ W ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J), ∀ W' ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J), \|f W - f W'\| ≤ D * √(∑ x, (W x - W' x) ^ 2)` | Nonnegative Lipschitz bound on this event needs a proof for the chosen map.
`event_poincare_moments_identity_holds` | `f : (VardimReal.WIdx S N → ℝ) → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`lipschitz_program_estimates_identity_holds` | `VardimReal.FeedbackLipProgram S T L Lm` | Functional regularity is not guaranteed for arbitrary ops or tests.
`lipschitz_program_estimates_identity_holds` | `∀ k < T, \|S.σ k * S.φ k 0 0\| ≤ B ∧ \|S.ψ k 0 0\| ≤ B` | A uniform bias bound for these program maps is not supplied.
`lipschitz_program_estimates_identity_holds` | `VardimReal.Balanced N R ν` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`lipschitz_program_estimates_identity_holds` | `0 ≤ K` | Quantitative cutoff range not implied by clipping or event membership.
`lipschitz_program_estimates_identity_holds` | `W : VardimReal.WIdx S N → ℝ` ×2 | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`lipschitz_program_estimates_identity_holds` | `W' : VardimReal.WIdx S N → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`executed_frozen_gap_identity_holds` | `VardimReal.FeedbackPLProgram S T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`executed_frozen_gap_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude unbalanced sequences.
`executed_frozen_gap_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / ↑m) Filter.atTop (nhds (ρ c))` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`executed_frozen_gap_identity_holds` | `ε > 0` ×2 | Tolerance introduced by unfolding a shared convergence or tail predicate.
`vardim_initial_scalars_balanced_rate_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_balanced_rate_identity_holds` | `VardimReal.JointRowPL f` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_balanced_rate_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Body uses E. Prefix, dedicated matrices and PSD covariance: see fields below.
`vardim_initial_scalars_as_of_summable_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_as_of_summable_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`vardim_initial_scalars_as_of_summable_identity_holds` | `∑' (m : ℕ), (↑(VardimReal.minDim (n m)))⁻¹ ^ s ≠ ⊤` | Summability is an extra growth-rate condition.
`vardim_initial_scalars_as_of_summable_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) Pr = VardimReal.law S (n m)` | Specified random input law is not a declared premise.
`vardim_initial_scalars_as_of_summable_identity_holds` | `∀ᵐ (ω : Ω) ∂Pr, Filter.Tendsto (fun m => θ m ω) Filter.atTop (nhds c₀)` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_initial_scalars_as_of_summable_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Body uses E. Prefix, dedicated matrices and PSD covariance: see fields below.
`vardim_initial_scalars_as_of_summable_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`vardim_initial_scalars_in_probability_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_in_probability_identity_holds` | `∀ (m : ℕ), VardimReal.Balanced (n m) R ↑(VardimReal.minDim (n m))` | Uniform aspect-ratio control does not follow from individual positive dimensions.
`vardim_initial_scalars_in_probability_identity_holds` | `Filter.Tendsto (fun m => VardimReal.minDim (n m)) Filter.atTop Filter.atTop` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_initial_scalars_in_probability_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) Pr = VardimReal.law S (n m)` | Specified random input law is not a declared premise.
`vardim_initial_scalars_in_probability_identity_holds` | `∀ δ > 0, Filter.Tendsto (fun m => Pr {ω \| δ < ‖θ m ω - c₀‖}) Filter.atTop (nhds 0)` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_initial_scalars_in_probability_identity_holds` | `VardimReal.JointRowPL f` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_in_probability_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Body uses E. Prefix, dedicated matrices and PSD covariance: see fields below.
`vardim_initial_scalars_in_probability_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
`vardim_initial_scalars_as_identity_holds` | `VardimReal.FeedbackPLProgram E.body T L p` | Functional regularity is not guaranteed for arbitrary ops or tests.
`vardim_initial_scalars_as_identity_holds` | `∀ (c : C), 0 < ρ c` | Strictly positive limiting ratios exclude unbalanced sequences.
`vardim_initial_scalars_as_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_initial_scalars_as_identity_holds` | `∑' (m : ℕ), (ENNReal.ofReal (w m))⁻¹ ^ s ≠ ⊤` | Summability is an extra growth-rate condition.
`vardim_initial_scalars_as_identity_holds` | `∀ (m : ℕ), MeasureTheory.Measure.map (W m) Pr = VardimReal.law S (n m)` | Specified random input law is not a declared premise.
`vardim_initial_scalars_as_identity_holds` | `∀ᵐ (ω : Ω) ∂Pr, Filter.Tendsto (fun m => θ m ω) Filter.atTop (nhds c₀)` | Requires convergence of the supplied sequence, not just pointwise well-defined inputs.
`vardim_initial_scalars_as_identity_holds` | `E : VardimReal.ClassSeeds S D T` | Body uses E. Prefix, dedicated matrices and PSD covariance: see fields below.
`vardim_initial_scalars_as_identity_holds` | `W : (m : ℕ) → Ω → VardimReal.WIdx S (n m) → ℝ` | bundle@-; dependent data or index used in the statement, not an anonymous proof.
