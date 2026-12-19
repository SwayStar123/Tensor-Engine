# Batches 37 and 38 — remaining hypotheses

Only ledger obligations are listed. Repeated hypotheses in the same theorem are counted with ×; some formulas use the claim’s notation. A send-back is not necessarily a missing model assumption: it can be a shared definition, a dependent binder or a Lean elaboration limit. Neither batch was classified as shipped-read in the brief.

## Bundles

- RuleCheck: GNode, FOp, GOp, Env and Effects have no direct proof fields. Exp, ChangeVal, Streams, expression syntax and the list/map data bring in restricted types, not separate engine premises. M.Claims has hx, hL1..3, hB1..3, hΔB1..3 (input, layer and bias bounds) and iB, iY, iD, iRest (integrability).
- TrainedAttention: all Scales fields are scale obligations (sizes, multipliers, draws, steps, history, gains, score and norm floors). Struct combines pos, mult, eps, gains, xpos, last; AdamNet.b packages beta/epsilon/step restrictions and the existence of schedules and Adam histories. GaussInit only identifies scaled draws; Gaussian laws are separate.
- BaseOnly: fS, fZ, fU are truncated second-moment bounds, hβ, hKS, hKZ, hKU sign conditions, iZ, iO, iR, iY integrability. RandBase adds meas, cond; RandHyps also requires head. In Cond, opE/Q/K/V/O/U, eE/Q/K/V/O/U, gain, low, xpos, last impose spectral, entry, gain, lower-scale and last-query restrictions alongside pos, mult, eps. Witness Gw.Cfg needs both hT and hH.

## Batch 37

Theorem | Hypothesis | Why
---|---|---
`prenorm_init_depth_identity_holds` | `∀ (q : ℝ), 0 ≤ q → C' * q ≤ ResNet.Fsq act q` ×2; `∀ (q : ℝ), 0 ≤ q → ResNet.Fsq act q ≤ C * q`; `0 ≤ C'`; `0 < C'` | Undeclared global activation moment envelope or sign of its coefficient.
`prenorm_init_depth_identity_holds` | `1 / 2 ≤ α`; `α < 1 / 2` | Depth exponent regime is not a declared premise or a checked range.
`prenorm_init_depth_identity_holds` | `s0 ≠ 0` ×4; `c0 ≠ 0`; `γ ≠ 0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_init_limit_identity_holds` | `0 < ε` | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_init_limit_identity_holds` | `GenX.Lip act`; `ResNet.PL1 f Lf 1` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_init_limit_identity_holds` | `0 ≤ Lf` | Sign of a generic pseudo-Lipschitz constant is not declared.
`prenorm_t_steps_executed_identity_holds` | `0 < ε` | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_sgd_gradients_identity_holds` | `∀ (x : ℝ), HasDerivAt act (dact x) x`; `∀ (f : ℝ), HasDerivAt ℓ (dl f) f` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_sgd_gradients_identity_holds` | `0 < ε` | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_t_steps_limit_identity_holds` | `GenX.Lip act`; `GenX.Lip dact`; `∀ (x : ℝ), \|dact x\| ≤ B`; `GenX.Lip dl`; `Limits.PseudoLipschitz f Lf 1` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_t_steps_limit_identity_holds` | `0 < ε` ×2 | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_step_depth_uniform_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_step_depth_uniform_identity_holds` | `0 < ε` | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_step_depth_uniform_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` | A fixed spectral cutoff is an event, not guaranteed at every draw.
`prenorm_step_depth_uniform_identity_holds` | `0 ≤ c0` ×2; `0 ≤ η0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_step_alpha1_uniform_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_step_alpha1_uniform_identity_holds` | `0 < ε` | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_step_alpha1_uniform_identity_holds` | `0 ≤ c0`; `0 ≤ η0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_step_alpha1_uniform_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` | A fixed spectral cutoff is an event, not guaranteed at every draw.
`prenorm_step_depth_uniform_scaled_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl`; `GenX.Lip act'` ×2 | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_step_depth_uniform_scaled_identity_holds` | `0 < ρ` ×2; `∀ l < L, ρ ≤ ResNet.nrm (PreNorm.netX act ε γ c W u l)`; `ρ + 8 * S * A * \|γ\| ≤ ResNet.nrm u`; `0 ≤ m`; `m < \|s0\|`; `0 ≤ ρ`; `ρ < \|s0\|` | Stream floor and its threshold restrictions lack a premise or check.
`prenorm_step_depth_uniform_scaled_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` ×2 | A fixed spectral cutoff is an event, not guaranteed at every draw.
`prenorm_step_depth_uniform_scaled_identity_holds` | `0 < ε` ×2 | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_step_alpha1_uniform_scaled_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_step_alpha1_uniform_scaled_identity_holds` | `0 < ρ`; `ρ + 8 * c0 * A * \|γ\| ≤ ResNet.nrm u` | Stream floor and its threshold restrictions lack a premise or check.
`prenorm_step_alpha1_uniform_scaled_identity_holds` | `0 ≤ c0`; `0 ≤ η0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_step_alpha1_uniform_scaled_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` | A fixed spectral cutoff is an event, not guaranteed at every draw.
`prenorm_init_depth_theta_identity_holds` | `∀ (q : ℝ), 0 ≤ q → C' * q ≤ ResNet.Fsq act q` ×2; `∀ (q : ℝ), 0 ≤ q → ResNet.Fsq act q ≤ C * q` ×3; `0 ≤ C'` ×2 | Undeclared global activation moment envelope or sign of its coefficient.
`prenorm_init_depth_theta_identity_holds` | `1 / 2 < α` | Depth exponent regime is not a declared premise or a checked range.
`prenorm_init_depth_theta_identity_holds` | `s0 ≠ 0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_t_steps_eps0_identity_holds` | `GenX.Lip act` ×2; `GenX.Lip dact`; `∀ (x : ℝ), \|dact x\| ≤ B`; `GenX.Lip dl` | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_t_steps_eps0_identity_holds` | `0 < δ` ×2; `∀ t ≤ T, ∀ l < L, δ < momSD … (iM L T l t)` | Positive truncation threshold / uniform limit-moment floor is not ensured.
`prenorm_t_steps_eps0_identity_holds` | `ε > 0` ×3 | Positive tolerance inside shared Programs.CvP; not a claim-string binder.
`prenorm_t_steps_eps0_identity_holds` | `s0 ≠ 0` | No declared premise or guard for these scale or learning-rate restrictions.
`prenorm_depth_incoherence_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` ×3 | Generic function regularity is not guaranteed by execution or a declared premise.
`prenorm_depth_incoherence_identity_holds` | `0 < ε` ×3 | Norm accepts ε = 0; strict positivity is not enforced.
`prenorm_depth_incoherence_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` ×3 | A fixed spectral cutoff is an event, not guaranteed at every draw.
`prenorm_depth_incoherence_identity_holds` | `0 ≤ κ` ×2; `∀ j ≤ L, ‖∑_{l<j} P_l‖² ≤ κ ∑_{l<j} ‖P_l‖²` ×2; `κ ≤ κ0 * ↑L ^ (2 * α - 1)` | Depth policy does not state this finite-step coherence inequality or its κ range.
`prenorm_depth_incoherence_identity_holds` | `∀ k ≤ L, nrm (netDk … k) ≤ D` ×3 | BACK is a separate backward-signal bound, not the depth-coherence policy.
`prenorm_depth_incoherence_identity_holds` | `0 ≤ c0` ×2; `0 ≤ η0` ×2 | No declared premise or guard for these scale or learning-rate restrictions.
`program_stability_identity_holds` | `per-instruction input stability from earlier G-vars`; `∀ (s : Fin K), Stab.MsToZero fun n Ws i => G n Ws i s - G' n Ws i s`; `tight empirical second moment of G` | Convergence, tightness or tail control requires more than finite-width regularity.
`program_stability_identity_holds` | `0 < ε` | Positive tolerance inside shared Stab.MsToZero; not a claim-string binder.
`program_stability_identity_holds` | `Limits.PseudoLipschitz f L 1` | Generic function regularity is not guaranteed by execution or a declared premise.
`program_stability_quantitative_identity_holds` | `per-instruction input error ≤ θ given previous errors ≤ 64θ (in probability)` | Convergence, tightness or tail control requires more than finite-width regularity.
`program_stability_inputs_identity_holds` | `∀ (k : ℕ) (u v : Fin k → ℝ), \|φ k u - φ k v\| ≤ L k * ‖u - v‖`; `∀ (u v : Fin k → ℝ), \|φ u - φ v\| ≤ L * ‖u - v‖`; `∀ (u : Fin k → ℝ), \|b u\| ≤ B`; `∀ (u v : Fin k → ℝ), \|b u - b v\| ≤ L * ‖u - v‖` | Generic function regularity is not guaranteed by execution or a declared premise.
`program_stability_inputs_identity_holds` | `MsToZero (φ on X′ rows − X′ input)`; `∀ (s : Fin k), Stab.MsToZero fun n Ws i => G n Ws i s - G' n Ws i s` ×2; `uniform square tail of column c vanishes in probability`; `empirical excess over R² → cR R in probability`; `∀ (η : ℝ), 0 < η → ∃ R, cR R < η` | Convergence, tightness or tail control requires more than finite-width regularity.
`program_stability_inputs_identity_holds` | `0 < ε` ×3 | Positive tolerance inside shared Stab.MsToZero; not a claim-string binder.
`program_stability_inputs_identity_holds` | `Integrable (fun x => f x ^ 2) μ` | Arbitrary measure and function; finite floats alone do not ensure integrability.
`reflection_odd_cross_zero_identity_holds` | `IdentDistrib (fun ω => σ (W ω)) W volume volume`; `∀ (w : E), Xe (σ w) = -Xe w`; `∀ (w : E), Xf (σ w) = Xf w` | Reflection invariance and parity of arbitrary response maps are not declared.
`reflection_odd_cross_zero_identity_holds` | `σ : E → E` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`residual_init_limit_identity_holds` | `0 ≤ La`; `0 ≤ Lf` | Sign of a generic pseudo-Lipschitz constant is not declared.
`residual_init_limit_identity_holds` | `ResNet.PL1 act La pa`; `ResNet.PL1 f Lf pf` | Generic function regularity is not guaranteed by execution or a declared premise.
`residual_init_limit_identity_holds` | `ω : Limits.PSpace n (l + 1)` | Sample point in the recursive product space; used data, no Prop fields.
`residual_init_depth_identity_holds` | `∀ (q : ℝ), 0 ≤ q → C' * q ≤ ResNet.Fsq act q` ×2; `∀ (q : ℝ), 0 ≤ q → ResNet.Fsq act q ≤ C * q`; `0 ≤ C'`; `0 < C'` | Undeclared global activation moment envelope or sign of its coefficient.
`residual_init_depth_identity_holds` | `1 / 2 ≤ α`; `α < 1 / 2` | Depth exponent regime is not a declared premise or a checked range.
`residual_init_depth_identity_holds` | `s0 ≠ 0`; `c0 * σw ≠ 0` | No declared premise or guard for these scale or learning-rate restrictions.
`residual_sgd_gradients_identity_holds` | `∀ (x : ℝ), HasDerivAt act (dact x) x`; `∀ (f : ℝ), HasDerivAt ℓ (dl f) f` | Generic function regularity is not guaranteed by execution or a declared premise.
`residual_t_steps_limit_identity_holds` | `GenX.Lip act`; `GenX.Lip dact`; `∀ (x : ℝ), \|dact x\| ≤ B`; `GenX.Lip dl`; `Limits.PseudoLipschitz f Lf 1` | Generic function regularity is not guaranteed by execution or a declared premise.
`residual_step_depth_uniform_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` | Generic function regularity is not guaranteed by execution or a declared premise.
`residual_step_depth_uniform_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` | A fixed spectral cutoff is an event, not guaranteed at every draw.
`residual_step_depth_uniform_identity_holds` | `0 ≤ c0` ×2; `0 ≤ η0` | No declared premise or guard for these scale or learning-rate restrictions.
`residual_step_alpha1_uniform_identity_holds` | `ResNet.Bounds act dact dl A Bd Bl` | Generic function regularity is not guaranteed by execution or a declared premise.
`residual_step_alpha1_uniform_identity_holds` | `0 ≤ c0`; `0 ≤ η0` | No declared premise or guard for these scale or learning-rate restrictions.
`residual_step_alpha1_uniform_identity_holds` | `∀ l < L, ‖W_l/√n‖op ≤ 8` | A fixed spectral cutoff is an event, not guaranteed at every draw.
`rule_model_graph_sound_identity_holds` | `∀ (i : ℕ) (hi : i < env.length), Upper A r (q i) env[i]` | Input scales or change bounds are independent hypotheses.
`rule_model_graph_sound_identity_holds` | `∀ (k : ℕ) (hk : k < nodes.length), LocalSound A r nodes[k] (List.map q nodes[k].inputs) (q (env.length + k))` | Local soundness for every node is broader than the named update and grown actions.
`rule_model_graph_sound_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_graph_sound_identity_holds` | `r : String → ℝ`; `nodes : List GNode`; `env : List Exp`; `final : List Exp` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_forward_graph_from_claims_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_forward_graph_from_claims_identity_holds` | `∀ (i : ℕ) (hi : i < env.length), Upper A r (q i) env[i]` | Input scales or change bounds are independent hypotheses.
`rule_model_forward_graph_from_claims_identity_holds` | `∀ (k : ℕ) (hk : k < ops.length), FwdHyp A r ops[k].op ops[k].p ops[k].ctx (List.map q ops[k].inputs) (q (env.length + k))` | Requires every node’s forward or channel obligations; no corresponding premise.
`rule_model_forward_graph_from_claims_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_forward_graph_from_claims_identity_holds` | `r : String → ℝ`; `ops : List FOp`; `env : List Exp`; `final : List Exp` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_evaluate_sound_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_evaluate_sound_identity_holds` | `∀ i < nIn, ChangeR A r (q i) (Exp.one, none, none, none, none)` | Input scales or change bounds are independent hypotheses.
`rule_model_evaluate_sound_identity_holds` | `∀ (j : ℕ) (hj : j < ops.length), NodeHyp A r ops[j] (List.map q ops[j].inputs) (q (nIn + j))` | Requires every node’s forward or channel obligations; no corresponding premise.
`rule_model_evaluate_sound_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_evaluate_sound_identity_holds` | `r : String → ℝ`; `ops : List GOp`; `vals : List ChangeVal` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_evaluate_sound_identity_holds` | `S : Streams` | Used data; no direct premise fields, and a rename would require body edits.
`rule_model_mlp2_real_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_mlp2_real_identity_holds` | `M.Claims A r` | MLP claims include input, layer and bias bounds and integrability, beyond GIA and the witness.
`rule_model_mlp2_real_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_mlp2_real_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_mlp2_real_nonvacuous_identity_holds` | `0 < c`; `0 < v` | Strict growth and coefficient positivity are not checked on arbitrary rays.
`rule_model_mlp2_real_nonvacuous_identity_holds` | `a : String` | Used data; no direct premise fields, and a rename would require body edits.
`rule_language_sound_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_language_sound_identity_holds` | `Reads A r env e q` | Reads also requires scale, sign and branch obligations, beyond the named inequalities.
`rule_language_sound_identity_holds` | `ChecksHold s'` | Successful evaluation alone does not ensure every recorded require_le holds.
`rule_language_sound_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_language_sound_identity_holds` | `r : String → ℝ`; `ts : List Exp` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_language_sound_identity_holds` | `env : Env`; `e : Expr`; `s : Effects`; `s' : Effects` | Used data; no direct premise fields, and a rename would require body edits.

## Batch 38

Theorem | Hypothesis | Why
---|---|---
`trained_attention_adam_entries_identity_holds` | `0 < b2` | The rendered beta range includes zero; no strict lower bound established for this claim.
`trained_attention_score_consts_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`trained_attention_score_consts_identity_holds` | `Scales A r p V H D T ed hk` | Size, multiplier, init, update and floor scale bounds are not declared.
`trained_attention_score_consts_identity_holds` | `0 ≤ β` | Head-count or per-head concentration bound is not declared.
`trained_attention_score_consts_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`trained_attention_score_consts_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`trained_attention_score_consts_identity_holds` | `ed : Exp`; `hk : Exp` | Used data; no direct premise fields, and a rename would require body edits.
`trained_attention_heads_finding_identity_holds` | `hH : 0 < H`; `hD : 0 < D` | Proof referenced explicitly by the witness; naming it would require changing the body.
`rule_model_attn_hd_adam_trained_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_attn_hd_adam_trained_identity_holds` | `Scales A r p V H D T (Attn.width 1) (Attn.width (-1))` | Size, multiplier, init, update and floor scale bounds are not declared.
`rule_model_attn_hd_adam_trained_identity_holds` | `RandBase A r p V H D T net E β KS KZ KU` | Truncated forward moment bounds and event conditions are not supplied by a witness.
`rule_model_attn_hd_adam_trained_identity_holds` | `∀ (N : ℝ), 1 ≤ N → ↑(H N) ≤ β` | Head-count or per-head concentration bound is not declared.
`rule_model_attn_hd_adam_trained_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_attn_hd_adam_trained_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `Scales A r p V H D T (Attn.width 1) (Attn.width (-1))` | Size, multiplier, init, update and floor scale bounds are not declared.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `Struct net p` | Includes gain bounds, positive floors and a last-query constraint.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `AdamNet net p` | Includes strict β₂ positivity and simultaneous schedule/history constraints.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `∀ (N : ℝ), E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N` | Event must imply spectral and lower norm bounds, not just measurability.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `BaseOnly A r p V H D T net E β KS KZ KU` | Truncated forward moment bounds and event conditions are not supplied by a witness.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `∀ (N : ℝ), 1 ≤ N → ↑(H N) ≤ β` | Head-count or per-head concentration bound is not declared.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_attn_hd_adam_trained_natural_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`trained_attention_gaussian_event_identity_holds` | `iIndepFun Ze entries at each N`; `standard Gaussian law of Ze entries at each N`; `iIndepFun Zq entries at each N`; `standard Gaussian law of Zq entries at each N`; `iIndepFun Zk entries at each N`; `standard Gaussian law of Zk entries at each N`; `iIndepFun Zv entries at each N`; `standard Gaussian law of Zv entries at each N`; `iIndepFun Zo entries at each N`; `standard Gaussian law of Zo entries at each N`; `iIndepFun Zu entries at each N`; `standard Gaussian law of Zu entries at each N` | No matching premise for this independence or distribution law.
`rule_model_attn_plain_adam_trained_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_attn_plain_adam_trained_identity_holds` | `Scales A r p V H D T Exp.one Exp.one` | Size, multiplier, init, update and floor scale bounds are not declared.
`rule_model_attn_plain_adam_trained_identity_holds` | `RandHyps A r p V H D T net E β KS KZ KU` | Truncated forward moment bounds and event conditions are not supplied by a witness.
`rule_model_attn_plain_adam_trained_identity_holds` | `\|S\| ≤ M0 for every N ≥ 1 and ω ∈ E N`; `\|dS\| ≤ M1 for every N ≥ 1 and ω ∈ E N` | Uniform score or change bound over widths and the event is not declared.
`rule_model_attn_plain_adam_trained_identity_holds` | `1 ≤ N` ×3; `ω ∈ E N` | Inside Realised or BaseFwd; tagging would edit shared Lean definitions.
`rule_model_attn_plain_adam_trained_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_attn_plain_adam_trained_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `∀ (a : String), 0 ≤ r a` | No check or declared premise for a nonnegative rate on every axis.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `Scales A r p V H D T Exp.one Exp.one` | Size, multiplier, init, update and floor scale bounds are not declared.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `Struct net p` | Includes gain bounds, positive floors and a last-query constraint.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `AdamNet net p` | Includes strict β₂ positivity and simultaneous schedule/history constraints.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `∀ (N : ℝ), E N ⊆ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N` | Event must imply spectral and lower norm bounds, not just measurability.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `BaseOnly A r p V H D T net E β KS KZ KU` | Truncated forward moment bounds and event conditions are not supplied by a witness.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `HeadSup β for every N ≥ 1 and ω ∈ E N` | Head-count or per-head concentration bound is not declared.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `\|S\| ≤ M0 for every N ≥ 1 and ω ∈ E N`; `\|dS\| ≤ M1 for every N ≥ 1 and ω ∈ E N` | Uniform score or change bound over widths and the event is not declared.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `1 ≤ N` ×3; `ω ∈ E N` | Inside Realised or BaseFwd; tagging would edit shared Lean definitions.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `A : Finset String` | Used finite set (nodup proof), not a premise about the model.
`rule_model_attn_plain_adam_trained_natural_identity_holds` | `r : String → ℝ` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`trained_attention_chi_lower_identity_holds` | `iIndepFun Z μ`; `∀ (i : Fin n), HasLaw (Z i) (gaussianReal 0 1) μ` | No matching premise for this independence or distribution law.
`trained_attention_glin_identity_holds` | `∀ (a : α) (x y : ι → ℝ), (∀ s ∉ Set.range idx, x s = y s) → c a x = c a y` | Coefficient dependence must exclude all selected coordinates.
`trained_attention_gaussian_witness_identity_holds` | `(Gw.Ev N).Nonempty` | Event nonemptiness is not guaranteed at every width.
`trained_attention_gaussian_witness_identity_holds` | `Gw.Cfg` | Witness config carries hT : 2 ≤ Tn and hH : 2 ≤ Hn; both are extra size restrictions.
`trained_attention_gaussian_witness_identity_holds` | `a : Gw.Idx N` | Sum of finite index pairs used to select a draw; no direct Prop fields.
`trained_attention_lower_event_identity_holds` | `Gw.Cfg` | Witness config carries hT : 2 ≤ Tn and hH : 2 ≤ Hn; both are extra size restrictions.
`sde_fixed_stationary_state_identity_holds` | `∀ (j : ℤ), \|x j\| ≤ S` | Uniform boundedness over a two-sided infinite history is not finite-step regularity.
`sde_adam_entrance_identity_holds` | `0 < e` | Adam accepts zero epsilon.
`sde_beta_clock_kernel_identity_holds` | `0 < r`; `(8 * r + 4) * q ≤ 1` | The clock-transfer range is not established by rendered beta checks.
`sde_frozen_filter_moments_identity_holds` | `∀ (k : Fin n), MemLp (ξ k) 2 volume` | Naming MemLp in this statement hit Lean’s 200,000-heartbeat limit; left the default measure and limit unchanged.
`sde_frozen_filter_moments_identity_holds` | `∀ (k : Fin n), ∫ (ω : Ω), ξ k ω = 0`; `∀ (k : Fin n), ∫ (ω : Ω), ξ k ω ^ 2 = 1` | No declared centered unit-variance noise law.
`sde_frozen_filter_moments_identity_holds` | `Pairwise fun i j => IndepFun (ξ i) (ξ j) volume` | No matching premise for this independence or distribution law.
`transpose_reuse_action_identity_holds` | `∀ (i : Fin p) (j : Fin m), MemLp (W i j) 4 volume`; `∀ (j : Fin m), MemLp (X j) 2 volume` | Naming MemLp in this statement hit Lean’s 200,000-heartbeat limit; left the default measure and limit unchanged.
`transpose_reuse_action_identity_holds` | `iIndepFun (fun q => W q.1 q.2) volume` | No matching premise for this independence or distribution law.
`transpose_reuse_action_identity_holds` | `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω = 0`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 2 = s ^ 2`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 4 = μ4`; `∀ (j : Fin m), ∫ (ω : Ω), X j ω ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, dy i ^ 2)` | No declared premise for these entry or input moments; GIA does not supply them.
`transpose_reuse_action_identity_holds` | `IndepFun W and X` | GIA names independence of W and this change, but naming the binder alone timed out at 200,000 heartbeats.
`transpose_reuse_action_scaling_holds` | `1 ≤ r` | No premise or check links r to a nondegenerate fourth-moment ratio.
`sgd_step_correlation_identity_holds` | `∀ (a : Fin p) (j : Fin m), MemLp (W2 a j) 2 volume` | Naming MemLp in this statement hit Lean’s 200,000-heartbeat limit; left the default measure and limit unchanged.
`sgd_step_correlation_identity_holds` | `∀ (a : Fin p) (j : Fin m), a ≠ i → ∫ (ω : Ω), W2 i j ω * W2 a j ω = 0`; `∀ (j : Fin m), ∫ (ω : Ω), W2 i j ω = 0`; `∀ (j : Fin m), ∫ (ω : Ω), W2 i j ω ^ 2 = s ^ 2` | No declared premise for these entry or input moments; GIA does not supply them.
`sgd_step_correlation_identity_holds` | `η1 * k1 * k2 * s * dy i * ∑ l, x l ^ 2 ≠ 0` | Nonzero learning rate, factors, scale, cotangent and input energy are not guaranteed.
`transpose_reuse_mixed_identity_holds` | `∀ (i : Fin p) (j : Fin m), MemLp (W i j) 4 volume`; `∀ (j : Fin m), MemLp (e j) 2 volume` | Naming MemLp in this statement hit Lean’s 200,000-heartbeat limit; left the default measure and limit unchanged.
`transpose_reuse_mixed_identity_holds` | `iIndepFun (fun q => W q.1 q.2) volume` | No matching premise for this independence or distribution law.
`transpose_reuse_mixed_identity_holds` | `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω = 0`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 2 = s ^ 2`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 4 = μ4`; `∀ (j : Fin m), ∫ (ω : Ω), e j ω = 0` | No declared premise for these entry or input moments; GIA does not supply them.
`transpose_reuse_mixed_identity_holds` | `IndepFun W and e` | GIA names independence of W and this change, but naming the binder alone timed out at 200,000 heartbeats.
`transpose_reuse_upper_identity_holds` | `∀ (i : Fin p) (j : Fin m), MemLp (W i j) 4 volume`; `∀ (j : Fin m), MemLp (dx j) 4 volume` | Naming MemLp in this statement hit Lean’s 200,000-heartbeat limit; left the default measure and limit unchanged.
`transpose_reuse_upper_identity_holds` | `iIndepFun (fun q => W q.1 q.2) volume` | No matching premise for this independence or distribution law.
`transpose_reuse_upper_identity_holds` | `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω = 0`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 2 = s ^ 2`; `∀ (i : Fin p) (j : Fin m), ∫ (ω : Ω), W i j ω ^ 4 = μ4` | No declared premise for these entry or input moments; GIA does not supply them.
`transpose_reuse_spectral_identity_holds` | `iIndepFun (fun q => W q.1 q.2) volume`; `∀ (i : Fin p) (j : Fin m), HasLaw (W i j) (gaussianReal 0 1) volume` | No matching premise for this independence or distribution law.
`shift_gaussian_moments_identity_holds` | `τ ≠ 0` | The Gaussian scale must be nonzero; NNReal alone permits zero.
`shift_gaussian_moments_identity_holds` | `τ : NNReal` | Nonnegative real data used in the formula; changing the binder would rewrite the body.
`shift_sgd_expectation_identity_holds` | `0 ≤ c` | No separate premise or direct check for this step sign or vanishing condition.
`shift_sgd_expectation_identity_holds` | `τ ≠ 0` | The Gaussian scale must be nonzero; NNReal alone permits zero.
`shift_sgd_expectation_identity_holds` | `v : NNReal`; `τ : NNReal` | Nonnegative real data used in the formula; changing the binder would rewrite the body.
`shift_adam_expectation_identity_holds` | `0 ≤ η` | No separate premise or direct check for this step sign or vanishing condition.
`shift_adam_expectation_identity_holds` | `τ ≠ 0` | The Gaussian scale must be nonzero; NNReal alone permits zero.
`shift_adam_expectation_identity_holds` | `v : NNReal`; `τ : NNReal` | Nonnegative real data used in the formula; changing the binder would rewrite the body.
`shift_monotone_pointwise_identity_holds` | `0 ≤ m`; `u = 0 → m = 0` | No separate premise or direct check for this step sign or vanishing condition.
`shift_monotone_expectation_identity_holds` | `0 ≤ η` | No separate premise or direct check for this step sign or vanishing condition.
`shift_monotone_expectation_identity_holds` | `τ ≠ 0` | The Gaussian scale must be nonzero; NNReal alone permits zero.
`shift_monotone_expectation_identity_holds` | `v : NNReal`; `τ : NNReal` | Nonnegative real data used in the formula; changing the binder would rewrite the body.
`sign_product_arcsine_identity_holds` | `IndepFun Z1 Z2 volume`; `HasLaw Z1 (gaussianReal 0 1) volume`; `HasLaw Z2 (gaussianReal 0 1) volume` | No matching premise for this independence or distribution law.
`sign_product_arcsine_identity_holds` | `\|ρ\| ≤ 1` | Correlation range is not checked or declared.
`sinkhorn_column_sensitivity_identity_holds` | `0 < ε` ×3; `2 ≤ K` | Sinkhorn permits zero epsilon and one iteration; bounded logits do not exclude either.
`sinkhorn_column_sensitivity_column_sum_sensitivity_holds` | `0 < ε` | Sinkhorn permits zero epsilon and one iteration; bounded logits do not exclude either.
`sinkhorn_stack_sup_identity_holds` | `∀ (j : ℕ), ‖fun k r => σ * (c j k * b j r)‖ ≤ W` | Uniform stream or write bound over all depths is not guaranteed.
`sinkhorn_stack_consensus_identity_holds` | `2 ≤ iters` ×3 | One iteration is allowed; the leakage special-case guard does not apply here.
`sinkhorn_stack_consensus_identity_holds` | `4 * exp (8 * H) * eps ≤ 1` ×3; `∀ (i j : Fin n), \|Z i j\| ≤ H`; `∀ (l : ℕ) (i j : Fin n), \|Z l i j\| ≤ H` ×2 | Uniform logits and small epsilon are not premises of this consensus claim.
`sinkhorn_stack_consensus_identity_holds` | `0 < g` ×2; `0 < hβ` ×2; `g * hβ ≤ 1` ×2; `0 ≤ W0`; `0 ≤ hγ`; `every mixer transpose contracts zero-sum vectors by 1 − g hβ` ×2; `∀ (l : ℕ), \|σ\| * √(∑ k, (c l k - (↑n)⁻¹ * ∑ j, c l j) ^ 2) * √(∑ r, b l r ^ 2) ≤ hγ * W0` ×2; `0 ≤ DM * α` | No declared contraction, forcing or scale premise for these estimates.
`sinkhorn_stack_consensus_identity_holds` | `∀ (l : ℕ), ‖X l‖ ≤ R` ×2 | Uniform stream or write bound over all depths is not guaranteed.
`sinkhorn_stack_consensus_identity_holds` | `∀ (l : ℕ) (k : Fin n), ∑ j, Dm l j k = 0` | Zero column sums do not follow from the feedback operator norm bound.
`sinkhorn_row_defect_identity_holds` | `0 ≤ q`; `q < 1` | A contraction range is separate from the stated one-round recurrence.
`sinkhorn_row_defect_identity_holds` | `∀ (i j : Fin n), r i ≤ exp d * r j`; `(1 - e) * ↑n ≤ ∑ i, r i`; `∑ i, r i ≤ ↑n` | The row estimates are separate from the stated one-round recurrence.
`stream_mean_retention_identity_holds` | `0 ≤ a` ×2; `0 ≤ b`; `0 < φ` ×2; `φ ≤ 1` ×2; `a - b ≤ y`; `0 ≤ y`; `0 < θ`; `0 ≤ W`; `n * (n - 1) ≤ K`; `s ≤ K * a`; `(1 + θ) * τ ^ 2 * K + (1 + 1 / θ) * n * e ^ 2 ≤ K * ρ`; `0 < δ`; `0 < e`; `0 < τ` | The averaged one-block bounds do not supply these signs, comparisons or invariant conditions.
`softmax_repeated_key_spread_identity_holds` | `0 < δ`; `∀ (j k : Fin T), j ≤ q → k ≤ q → cls j = cls k → s j = s k`; `∀ k ≤ q, δ * (↑↑q + 1) ≤ ↑{j \| j ≤ q ∧ cls j = cls k}.card`; `∀ (j k : Fin T), j ≤ q → k ≤ q → s j - s k ≤ 2 * M` | Positive class share, equality within classes or bounded score range is not declared.
`softmax_repeated_key_spread_identity_holds` | `cls : Fin T → α`; `q : Fin (2 * m)` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`softmax_derivative_noncancellation_identity_holds` | `(c0 / K)² ‖v‖² ≤ ‖softmaxBack v‖²` | The converse assumes the derivative lower bound, not a consequence of spread alone.
`softmax_score_comparison_identity_holds` | `q : Fin T` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
`softmax_concentration_identity_holds` | `top : Fin (2 * m)` | Restricted data binder used in the statement (bundle@-); not a separately nameable proof.
