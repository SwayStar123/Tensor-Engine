# Hypothesis send-backs: batches 15 and 16

All remaining ledger occurrences, grouped by reason. Theorem names omit the namespace TensorEngine.
No claim here has a declared side premise or a shipped rule read. Mathematical conditions below may be explicit in the prose without being declared premises.
Repeated hypotheses are counted with ×. Shared templates and binders inside unfolded definitions need coordinated edits.

## Batch 15: AdamBatch

| Theorem | Hypothesis | Why |
|---|---|---|
| `adam_batch_gradient_identity_holds` | `∀ (x : ℝ), HasDerivAt act (dact x) x`; `∀ (b : ℕ) (f : ℝ), HasDerivAt (ℓ b) (dl b f) f` | Global differentiability with the stated derivative excludes nonsmooth functions. |
| `adam_batch_outer_consistent_identity_holds` | `AdamBatch.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_batch_outer_consistent_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `e.LipWF` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_outer_consistent_identity_holds` | `b < c.B` ×4 | Index inside OuterPL / Consistent; no claim-local binder. |
| `adam_batch_outer_consistent_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_outer_consistent_identity_holds` | `a : Fin (t * c.B) → ℝ` ×2 | Used history argument in Consistent; bundle@- (dependent domain), not a Prop binder. |
| `adam_batch_pw_limit_identity_holds` | `AdamBatch.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_batch_pw_limit_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `e.LipWF` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_pw_limit_identity_holds` | `AdamBatch.KinkFree c T e (AdamBatch.Fstar c T) (AdamBatch.Gstar c T)` | Excludes atoms at kinks under a limit law. |
| `adam_batch_pw_limit_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_pw_limit_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_limit_identity_holds` | `AdamBatch.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_batch_limit_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_limit_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_limit_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_relu_limit_identity_holds` | `∀ b < c.B, Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_relu_limit_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_batch_relu_limit_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_batch_relu_limit_identity_holds` | `AdamBatch.NullTop c T` | Excludes atoms at kinks under a limit law. |
| `adam_batch_relu_limit_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_relu_limit_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_relu_null_top_identity_holds` | `∀ b < c.B, Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_relu_null_top_identity_holds` | `dl_b ≠ 0 at limit outputs (t < T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_relu_null_top_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_relu_null_top_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_batch_relu_null_top_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_batch_relu_null_top_identity_holds` | `∀ b < c.B, c.xs b ≠ 0` | Zero inputs are possible. |
| `adam_batch_relu_null_top_identity_holds` | `pairwise disjoint supports of c.xs for b < c.B` | Inputs may overlap. |
| `adam_batch_relu_null_top_identity_holds` | `b < c.B`; `r < T`; `t ≤ T` | Index inside NullTop; no claim-local binder. |
| `adam_batch_relu_null_top_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_relu_limit_disjoint_identity_holds` | `∀ b < c.B, Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `dl_b ≠ 0 at limit outputs (t < T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `∀ b < c.B, c.xs b ≠ 0` | Zero inputs are possible. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `pairwise disjoint supports of c.xs for b < c.B` | Inputs may overlap. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_relu_limit_disjoint_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_pivots_identity_holds` | `AdamBatch.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_batch_pivots_identity_holds` | `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_batch_pivots_identity_holds` | `dl_b ≠ 0 at limit outputs (t ≤ T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_pivots_identity_holds` | `nonzero forward pivots for t ≤ T, b < c.B` | Rank condition on the ideal program, not guaranteed. |
| `adam_batch_pivots_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_tanh_logistic_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_batch_tanh_logistic_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `adam_batch_diag_pivots_identity_holds` | `AdamBatch.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_batch_diag_pivots_identity_holds` | `each input on one nonzero coordinate, pairwise disjoint` | Diagonal input geometry is not guaranteed. |
| `adam_batch_diag_pivots_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_diag_pivots_identity_holds` | `Function.Injective c.act`; `∀ (x : ℝ), c.dact x ≠ 0`; `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_batch_diag_pivots_identity_holds` | `dl_b ≠ 0 at limit outputs (t ≤ T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_diag_pivots_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_gram_pivots_identity_holds` | `AdamBatch.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_batch_gram_pivots_identity_holds` | `det(Gram c.xs) ≠ 0` | A batch can be rank deficient. |
| `adam_batch_gram_pivots_identity_holds` | `∀ (x : ℝ), HasDerivAt c.act (c.dact x) x` | Global differentiability with the stated derivative excludes nonsmooth functions. |
| `adam_batch_gram_pivots_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_gram_pivots_identity_holds` | `∀ (x : ℝ), c.dact x ≠ 0`; `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_batch_gram_pivots_identity_holds` | `dl_b ≠ 0 at limit outputs (t ≤ T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_gram_pivots_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_sep_pivots_identity_holds` | `AdamBatch.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_batch_sep_pivots_identity_holds` | `AdamBatch.RidgeSep c.dact c.xs c.B` | Separation is specific to the derivative and data. |
| `adam_batch_sep_pivots_identity_holds` | `∀ (x : ℝ), HasDerivAt c.act (c.dact x) x` | Global differentiability with the stated derivative excludes nonsmooth functions. |
| `adam_batch_sep_pivots_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_sep_pivots_identity_holds` | `∀ (x : ℝ), c.dact x ≠ 0`; `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_batch_sep_pivots_identity_holds` | `dl_b ≠ 0 at limit outputs (t ≤ T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_sep_pivots_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_tanh_dependent_identity_holds` | `∀ b < B, ys b ≠ 0` | Labels need not be nonzero. |
| `adam_batch_tanh_dependent_identity_holds` | `η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_tanh_dependent_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_batch_tanh_dependent_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `adam_batch_tanh_dependent_identity_holds` | `AdamBatch.SignDistinct B xs` | Excludes zeros, repeats and antipodal inputs. |
| `adam_batch_tanh_dependent_identity_holds` | `b < B` ×2; `a < B`; `a ≠ b` | Inside SignDistinct in the witness conclusion; no claim-local binder. |
| `adam_batch_dedup_identity_holds` | `AdamBatch.Dedup c c' σ s` | Requires matching hyperparameters, signed inputs, activation and derivative symmetries and aggregated loss derivatives. |
| `adam_batch_dedup_identity_holds` | `c'.B ≤ c.B` ×2 | The class map need not cover the target; relative batch size is an extra restriction. |
| `adam_batch_dedup_identity_holds` | `ToConst (class output at σ b) L`; `ToConst (class observable F) L` | Convergence of the reduced run is assumed for the transfer. |
| `adam_batch_dedup_identity_holds` | `0 < ε` ×2 | Tolerance inside InProb.ToConst → ToZero; no claim-local binder. |
| `adam_batch_dedup_identity_holds` | `c : AdamBatch.Cfg d`; `c' : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_dedup_quantities_identity_holds` | `AdamBatch.Dedup c c' σ s` | Requires matching hyperparameters, signed inputs, activation and derivative symmetries and aggregated loss derivatives. |
| `adam_batch_dedup_quantities_identity_holds` | `s b ≠ 0 → dl_b(s b * f) = s b * r * dl′_(σ b)(f) for all f` | Extra proportionality of individual loss derivatives, not just their aggregate. |
| `adam_batch_dedup_quantities_identity_holds` | `c : AdamBatch.Cfg d`; `c' : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_tanh_weighted_identity_holds` | `s b ∈ {1, −1, 0} for b < B` | Restricts expansion coefficients; no sign check. |
| `adam_batch_tanh_weighted_identity_holds` | `s b ≠ 0 → s b * ys b = κ (σ b) for b < B` | Signed labels need not agree within a class. |
| `adam_batch_tanh_weighted_limit_identity_holds` | `s b ∈ {1, −1, 0} for b < B` | Restricts expansion coefficients; no sign check. |
| `adam_batch_tanh_weighted_limit_identity_holds` | `s b ≠ 0 → s b * ys b = κ (σ b) for b < B` | Signed labels need not agree within a class. |
| `adam_batch_tanh_weighted_limit_identity_holds` | `∀ u < B', 0 < mult u` | Counting nonzero copies does not ensure every class occurs. |
| `adam_batch_tanh_weighted_limit_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_batch_tanh_weighted_limit_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `AdamBatch.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `c.dl b 0 = 0` | Loss derivative at zero need not vanish. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `s b ∈ {1, −1, 0} for b < B` ×2 | Restricts expansion coefficients; no sign check. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `0 < β₂` ×5 | Adam accepts both betas zero. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `0 < e0` ×5 | Optimizer validation permits zero damping. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `∑_{σ b = u} s b * ys b = 0` | Class cancellation is a condition on labels. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `b < 2` ×2; `a < 2`; `a ≠ b` | Inside SignDistinct in the witness conclusion; no claim-local binder. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `B' ≤ B` | The class map need not cover the target; relative batch size is an extra restriction. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `AdamBatch.SignDistinct B' xs` | Excludes zeros, repeats and antipodal inputs. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_cancel_pivot_zero_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |

## Batch 16: NetLaw

| Theorem | Hypothesis | Why |
|---|---|---|
| `netsor_mlp_t_steps_network_law_identity_holds` | `Lip act`; `Lip dact`; `Lip dl`; `∃ B, ∀ (x : ℝ), abs(dact x) ≤ B` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_mlp_t_steps_network_law_identity_holds` | `AdamMlp.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_mlp_t_steps_network_law_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_mlp_t_steps_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `AdamMlp.Reg c` ×3 | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `∀ (d : Fin D), (sel d).2 ≤ T` ×3 | Horizon binder in stable_degree.all_degrees_identity also feeds batch 17. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `nonzero earlier transposed pivots for each selected h2` | Rank condition on the ideal program, not guaranteed. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `PseudoLipschitz f L p` ×3 | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `∀ (d : Fin D), (sel d).1 = 2 → (sel d).2 = 0` | Excludes later h2 selections to avoid a pivot assumption; not a general time bound. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `c.η ≠ 0`; `η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `Function.Injective c.act`; `∀ (x : ℝ), c.dact x ≠ 0`; `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `dl ≠ 0 at limit outputs (t < T)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `0 ≤ c.β₁`; `c.β₁ < 1`; `β₂ < 1`; `0 ≤ β₁`; `β₁ < 1` | check_betas covers this; PIVOT_CLASS / stable_degree.all_degrees_identity also feed batch 17. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_net_avg_all_degrees_network_law_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `norm_mlp_adam_t_steps_network_law_identity_holds` | `AdamMlp.RegA c.adam` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `norm_mlp_adam_t_steps_network_law_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `norm_mlp_adam_t_steps_network_law_identity_holds` | `0 < c.εNorm` | Norm epsilon, not a tolerance; Norm.norm permits zero. |
| `norm_mlp_adam_t_steps_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `norm_mlp_adam_eps0_network_law_identity_holds` | `AdamMlp.RegA c.adam` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `norm_mlp_adam_eps0_network_law_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `norm_mlp_adam_eps0_network_law_identity_holds` | `0 ≤ c.εNorm` | Norm.norm checks this, but norm_adam.EPS0_HYPS also feeds batch 36. |
| `norm_mlp_adam_eps0_network_law_identity_holds` | `abs(act) bounded below by m > 0 on a half-line` | Requires a nonvanishing activation tail. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `c.act = Ops.relu`; `c.dact = NonSmooth.heav`; `0 ≤ c.β₁`; `c.β₁ < 1`; `c.β₂ < 1` | ReLU identifiers and Adam range checks in norm_adam.RELU_HYP_L/L0 also feed batch 36; cannot rename there. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `Lip c.dl` | Generic function regularity or boundedness is not guaranteed by execution. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `dl ≠ 0 at limit outputs (t < T)` | Loss derivatives can vanish at the limiting predictions. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `c.η ≠ 0 ∨ c.ηG ≠ 0`; `c.γ ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `0 < c.εAdam` | Optimizer validation permits zero damping. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `0 < c.εNorm` | Norm epsilon, not a tolerance; Norm.norm permits zero. |
| `norm_mlp_adam_relu_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `c.act = Ops.relu`; `c.dact = NonSmooth.heav`; `0 ≤ c.β₁`; `c.β₁ < 1`; `c.β₂ < 1` | ReLU identifiers and Adam range checks in norm_adam.RELU_HYP_L/L0 also feed batch 36; cannot rename there. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `Lip c.dl` | Generic function regularity or boundedness is not guaranteed by execution. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `dl ≠ 0 at all clipped limit outputs for sufficiently small floors` | Uniform nonvanishing is not checked. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `c.η ≠ 0 ∨ c.ηG ≠ 0`; `c.γ ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `norm_mlp_adam_relu_eps0_network_law_identity_holds` | `0 < c.εAdam` | Optimizer validation permits zero damping. |
| `norm_mlp_t_steps_network_law_identity_holds` | `Lip act`; `Lip dact`; `∃ B, ∀ (x : ℝ), abs(dact x) ≤ B`; `Lip dl` | Generic function regularity or boundedness is not guaranteed by execution. |
| `norm_mlp_t_steps_network_law_identity_holds` | `0 < ε` | Norm epsilon, not a tolerance; Norm.norm permits zero. |
| `norm_mlp_tanh_network_law_identity_holds` | `0 < ε` | Norm epsilon, not a tolerance; Norm.norm permits zero. |
| `adam_relu_t_steps_network_law_identity_holds` | `Lip dl` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_relu_t_steps_network_law_identity_holds` | `dl ≠ 0 at limit outputs (t < T)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_relu_t_steps_network_law_identity_holds` | `η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_relu_t_steps_network_law_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_relu_t_steps_network_law_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `batch_mlp_t_steps_network_law_identity_holds` | `Lip c.act`; `Lip c.dact`; `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `∀ (b : ℕ), Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `batch_mlp_t_steps_network_law_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `batch_mlp_t_steps_network_law_identity_holds` | `c : BatchLimit.Cfg` | Used data bundle; only proof field hB : 0 < B (count, not a law). |
| `batch_relu_mlp_t_steps_network_law_identity_holds` | `∀ (b : ℕ), Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `batch_relu_mlp_t_steps_network_law_identity_holds` | `NonSmooth.KinksOK` | Excludes atoms at kinks under a limit law. |
| `batch_relu_mlp_t_steps_network_law_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `batch_relu_mlp_t_steps_network_law_identity_holds` | `c : BatchLimit.Cfg` | Used data bundle; only proof field hB : 0 < B (count, not a law). |
| `batch_relu_network_law_fresh_identity_holds` | `∀ (b : ℕ), Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `batch_relu_network_law_fresh_identity_holds` | `0 < c.T → ∀ b < c.P, ∃ j, c.X b ↑j ≠ 0` | Zero inputs are possible. |
| `batch_relu_network_law_fresh_identity_holds` | `c.FwdFresh`; `c.BwdFresh` | Extra condition on the Cholesky coefficients of the limit program. |
| `batch_relu_network_law_fresh_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `batch_relu_network_law_fresh_identity_holds` | `c : BatchLimit.Cfg` | Used data bundle; only proof field hB : 0 < B (count, not a law). |
| `batch_relu_network_law_one_step_identity_holds` | `∀ (b : ℕ), Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `batch_relu_network_law_one_step_identity_holds` | `∀ b < c.P, ∃ j, c.X b ↑j ≠ 0` | Zero inputs are possible. |
| `batch_relu_network_law_one_step_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `batch_relu_network_law_one_step_identity_holds` | `c : BatchLimit.Cfg` | Used data bundle; only proof field hB : 0 < B (count, not a law). |
| `adam_batch_network_law_identity_holds` | `AdamBatch.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_batch_network_law_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_network_law_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_relu_network_law_identity_holds` | `∀ b < c.B, Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_relu_network_law_identity_holds` | `dl_b ≠ 0 at limit outputs (t < T, b < c.B)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_batch_relu_network_law_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_batch_relu_network_law_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_batch_relu_network_law_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_batch_relu_network_law_identity_holds` | `∀ b < c.B, c.xs b ≠ 0` | Zero inputs are possible. |
| `adam_batch_relu_network_law_identity_holds` | `pairwise disjoint supports of c.xs for b < c.B` | Inputs may overlap. |
| `adam_batch_relu_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_relu_network_law_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `adam_batch_relu_limit_network_law_identity_holds` | `∀ b < c.B, Lip (c.dl b)` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_batch_relu_limit_network_law_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_batch_relu_limit_network_law_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_batch_relu_limit_network_law_identity_holds` | `AdamBatch.NullTop c T` | Excludes atoms at kinks under a limit law. |
| `adam_batch_relu_limit_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_batch_relu_limit_network_law_identity_holds` | `c : AdamBatch.Cfg d` | Used data bundle; only proof field Bpos : 0 < B (count, not a law). |
| `muon_batch_network_law_identity_holds` | `Lip act`; `Lip dact`; `∀ (b : ℕ), Lip (dl b)`; `∃ B, ∀ (x : ℝ), abs(dact x) ≤ B` | Generic function regularity or boundedness is not guaranteed by execution. |
| `muon_batch_network_law_identity_holds` | `0 < ε0 ∨ all prior limiting τ are positive` | Muon permits zero damping; limiting normalizers may vanish. |
| `muon_batch_network_law_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `muon_mlp_t_steps_network_law_identity_holds` | `Lip act`; `Lip dact`; `Lip dl`; `∃ B, ∀ (x : ℝ), abs(dact x) ≤ B` | Generic function regularity or boundedness is not guaranteed by execution. |
| `muon_mlp_t_steps_network_law_identity_holds` | `0 < ε0 ∨ all prior limiting τ are positive` | Muon permits zero damping; limiting normalizers may vanish. |
| `muon_mlp_t_steps_network_law_identity_holds` | `Lip φ` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `muon_eps0_network_law_identity_holds` | `lam ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `muon_eps0_network_law_identity_holds` | `0 < ε0` | Optimizer validation permits zero damping. |
| `netsor_relu_mlp_t_steps_network_law_identity_holds` | `Lip dl` | Generic function regularity or boundedness is not guaranteed by execution. |
| `netsor_relu_mlp_t_steps_network_law_identity_holds` | `∀ (f : ℝ), dl f ≠ 0` | Loss derivatives may vanish. |
| `netsor_relu_mlp_t_steps_network_law_identity_holds` | `η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `attention_adam_network_law_identity_holds` | `AttentionAdam.AsNet.Reg c` | Requires Lipschitz loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `attention_adam_network_law_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |

## Batch 16: AdamLimit

| Theorem | Hypothesis | Why |
|---|---|---|
| `adam_map_bounded_lipschitz_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_map_bounded_lipschitz_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `adam_outer_consistent_identity_holds` | `AdamMlp.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_outer_consistent_identity_holds` | `e.WF` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_mlp_pw_limit_identity_holds` | `AdamMlp.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_mlp_pw_limit_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `e.LipWF` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_mlp_pw_limit_identity_holds` | `AdamMlp.KinkFree c T e (AdamMlp.Fstar c T) (AdamMlp.Gstar c T)` | Excludes atoms at kinks under a limit law. |
| `adam_mlp_pw_limit_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_mlp_t_steps_limit_identity_holds` | `AdamMlp.RegA c` | Requires Lipschitz activation and loss derivatives, positive β₂ and ε, and β₂ < 1; not all checked. |
| `adam_mlp_t_steps_limit_identity_holds` | `∃ B, ∀ (x : ℝ), abs(c.dact x) ≤ B`; `Lip c.dact` | Generic function regularity or boundedness is not guaranteed by execution. |
| `adam_mlp_t_steps_limit_identity_holds` | `PseudoLipschitz f L 1` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `adam_transposed_pivots_identity_holds` | `AdamMlp.Reg c` | Requires RegA plus Lipschitz derivative and bounded activation and derivative; not automatic. |
| `adam_transposed_pivots_identity_holds` | `c.η ≠ 0` | Nonzero update scale or gain is not guaranteed. |
| `adam_transposed_pivots_identity_holds` | `Function.Injective c.act`; `∀ (x : ℝ), c.dact x ≠ 0`; `∃ y1 y2, c.dact y1 ≠ c.dact y2` | Activation or derivative nondegeneracy is not guaranteed. |
| `adam_transposed_pivots_identity_holds` | `dl ≠ 0 at limit outputs (t < T)` | Loss derivatives can vanish at the limiting predictions. |
| `adam_transposed_pivots_identity_holds` | `0 ≤ c.β₁`; `c.β₁ < 1` | check_betas covers this; PIVOT_CLASS / stable_degree.all_degrees_identity also feed batch 17. |
| `adam_mlp_tanh_logistic_identity_holds` | `0 < β₂` | Adam accepts both betas zero. |
| `adam_mlp_tanh_logistic_identity_holds` | `0 < e0` | Optimizer validation permits zero damping. |
| `adam_eps0_one_step_limit_identity_holds` | `AdamMlp.SgReg c` | Requires ε = 0, betas ≠ 1, Lipschitz act/dact/dl, bounded dact, dl(0) ≠ 0 and null zero sets of act/dact. |
| `adam_eps0_one_step_limit_identity_holds` | `PseudoLipschitz f L 1` ×2 | Restricts the test function, not an automatic property of an arbitrary observable. |

## Batch 16: TP4bMu

| Theorem | Hypothesis | Why |
|---|---|---|
| `shallow_mu_limit_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `shallow_mu_limit_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `shallow_mu_limit_identity_holds` | `∀ n, MeasurePreserving (X n) μ (primitiveLaw 0 (d+1) n)` | Imposes an iid Gaussian law at each width, not just a choice of probability space. |
| `shallow_mu_recursion_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `shallow_mu_recursion_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `shallow_mu_recursion_identity_holds` | `PseudoLipschitz f L p` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `shallow_mu_recursion_identity_holds` | `C : Mu.Encoding (selected …)` | Used certificate. correct requires exact row evaluation; prog inherits ScalarKernels.regular (pseudo-Lipschitz kernels). |
| `mlp_mu_limit_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `mlp_mu_limit_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `mlp_mu_limit_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `mlp_mu_limit_identity_holds` | `C : Mu.Encoding (selected …)` | Used certificate. correct requires exact row evaluation; prog inherits ScalarKernels.regular (pseudo-Lipschitz kernels). |
| `mlp_test_predictions_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `mlp_test_predictions_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `architecture_mu_limit_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `architecture_mu_limit_identity_holds` | `ho : all output rows have SmoothKernel kernels` | Requires differentiability and pseudo-Lipschitz partials. |
| `architecture_mu_limit_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `architecture_mu_limit_identity_holds` | `C : Mu.Encoding (selected …)` | Used certificate. correct requires exact row evaluation; prog inherits ScalarKernels.regular (pseudo-Lipschitz kernels). |
| `primitive_architecture_mu_limit_identity_holds` | `hs : SmoothKernel (instructionKernel P j) for j < k` | Requires differentiability and pseudo-Lipschitz partials. |
| `primitive_architecture_mu_limit_identity_holds` | `u.Regular` | Requires pseudo-Lipschitz error and per-parameter update history maps. |
| `primitive_architecture_mu_limit_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `primitive_architecture_mu_limit_identity_holds` | `P : OuterAS.PrimitiveProgram M V (S+d)` | Used program; inherited ScalarKernels.regular requires pseudo-Lipschitz kernels. |
| `primitive_architecture_mu_limit_identity_holds` | `C : Mu.Encoding (selected …)` | Used certificate. correct requires exact row evaluation; prog inherits ScalarKernels.regular (pseudo-Lipschitz kernels). |
| `shipped_adam_mu_limit_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `shipped_adam_mu_limit_identity_holds` | `0 < c.ε` | Optimizer validation permits zero damping. |
| `shipped_adam_mu_limit_identity_holds` | `hε : each error coordinate is pseudo-Lipschitz at every t` | Regularity of the error map is not enforced. |
| `shipped_adam_mu_limit_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `shipped_adam_mu_limit_identity_holds` | `C : Mu.Encoding (selected …)` | Used certificate. correct requires exact row evaluation; prog inherits ScalarKernels.regular (pseudo-Lipschitz kernels). |
| `history_mu_limit_identity_holds` | `ho : all output rows have SmoothKernel kernels` | Requires differentiability and pseudo-Lipschitz partials. |
| `history_mu_limit_identity_holds` | `hε : each error coordinate is pseudo-Lipschitz at every t` | Regularity of the error map is not enforced. |
| `history_mu_limit_identity_holds` | `Mu.HistoryContinuity u o T` | Requires Borel polynomial bounds and continuity at almost every limiting history. |
| `history_mu_limit_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `history_mu_limit_identity_holds` | `∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)` | Imposes an iid Gaussian law at each width, not just a choice of probability space. |
| `history_mu_limit_complete_identity_holds` | `ho : all output rows have SmoothKernel kernels` | Requires differentiability and pseudo-Lipschitz partials. |
| `history_mu_limit_complete_identity_holds` | `hε : each error coordinate is pseudo-Lipschitz at every t` | Regularity of the error map is not enforced. |
| `history_mu_limit_complete_identity_holds` | `Mu.HistoryContinuity u o T` | Requires Borel polynomial bounds and continuity at almost every limiting history. |
| `history_mu_limit_complete_identity_holds` | `hq : every selected row has KernelPL kernels` | Pseudo-Lipschitz selection kernels are not guaranteed. |
| `history_mu_limit_complete_identity_holds` | `PseudoLipschitz f L p` | Restricts the test function, not an automatic property of an arbitrary observable. |
| `history_mu_limit_complete_identity_holds` | `ε > 0` | Tolerance inside Rate.CvI; no claim-local binder. |
| `adam_eps0_shallow_predictions_identity_holds` | `c.ε = 0` | Restricts Adam to zero damping; not enforced for arbitrary settings. |
| `adam_eps0_shallow_predictions_identity_holds` | `0 < c.β₂` | Adam accepts both betas zero. |
| `adam_eps0_shallow_predictions_identity_holds` | `Mu.SmoothActivation φ` | Differentiability with pseudo-Lipschitz derivative is not universal. |
| `adam_eps0_shallow_predictions_identity_holds` | `herr : each error coordinate is pseudo-Lipschitz at every t` | Regularity of the error map is not enforced. |
