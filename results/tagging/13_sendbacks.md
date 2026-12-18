# Hypothesis send-backs: batches 13 and 14

Counts include repeated binders. Grouped rows apply to **each** theorem named. These are review items, not claims that a shipped rule is unsound.

## 13 — AbsInt (221)

All eight obligation strings just supply the kind and precondition to a shared predicate. No counted binder is local to the string in `claims/obligations.py`. Tagging inside the shared definitions would also change other batches; inlining them is not a binder rename. The following rows identify the precondition binder in each theorem. The common lists below give all its other binders.

Theorem | Hypothesis | Why
---|---|---
`obl_shortconv_random_taps_identity_holds` | `Pre.shortconvRandomTaps` | Init. Independent sources, tap-row orthogonality and common second moment, fixed kernel exponent, bounded tap count and two-sided variance scale.
`obl_shortconv_step_identity_holds` | `Pre.shortconvStep` | Step. Also needs the product-step order/shape, initial fourth-moment bound and uniform tap-count bound.
`obl_sinkhorn_fixed_size_identity_holds` | `Pre.sinkhornFixed` | Init. Fixed row exponent, positive sizes and nonnegative epsilon.
`obl_softmax_fixed_keys_identity_holds` | `Pre.softmaxFixed` | Init. Zero key exponent, positive uniform key-count bounds and spread-attention discharge.
`obl_spatial_transform_fixed_identity_holds` | `Pre.spatialPad` | Init. Equal copy counts, padding fraction window below one, constant and flag compatibility.
`obl_spatial_transform_step_identity_holds` | `Pre.spatialStep` | Step. Same padding restrictions and execution, positive matching moment order.
`obl_zero_exact_identity_holds` | `Pre.zeroTensor` | Init. Zero execution, constants and law; shared precondition slot, even though this case is structural.
`obl_zero_step_identity_holds` | `Pre.zeroStep` | Step. Same zero execution and positive matching moment order, also shared.

Theorem | Hypothesis | Why
---|---|---
All five init and three step theorems | `∀ a, 0 ≤ r a`; `n.op.op.kind = kind` | Shared ray restriction and kind selector in `KindSound` / `StepKindSound`; no side premise for the ray.
All init | `List.Forall₂ … ConcF … cs`; `n.missingFact cs = none`; `n.certify cs = some c` | Shared `Node.LocalSound`: input certificate validity and branch results.
All init | `∀ s ∈ c.stated, asm s` ×2 | The interpretation must satisfy the certificate's stated assumptions; not a definition.
All init | `1 ≤ N` ×6; `c.N0 ≤ N` ×5; `c.lo = some l` ×2; `c.law.{m4,gmix,rows} = some …` (one each); `ρ < w.R N`; `k < w.K N` | Thresholds, field selections and indices inside shared certificate predicates.
All init | `A, r, asm, S, n : Node, cs : List Cert, c : Cert, ω : Ω` (8) | Bundles/data used in the body. Node and Cert have no direct proof fields; certificate validity is separate.
All step | `d.MomentSat`; `d.CrossSat`; `List.Forall₂ … StepConc … cs` | Update moments, change cross terms and input certificates are substantive shared assumptions.
All step | `StepNode.missing d n cs = none`; `StepNode.certify d n cs = some c` | Shared branch selections in `StepNode.LocalSound`.
All step | `A, r, asm, S, d : UpdateDecl, n : StepNode, U : Update, cs : List StepCert, c : StepCert` (9) | Bundles/data used in the body. No direct proof fields in UpdateDecl, StepNode, Update or the Cert × DCert pair.

## 13 — ActLower (45)

Theorem | Hypothesis | Why
---|---|---
`act_abs_mean_identity_holds`, `act_tanh_lower_identity_holds`, `act_gelu_backward_lower_identity_holds`, `act_homogeneous_mean_identity_holds` | `v : NNReal` | Used variance data; nonnegativity is carried by the subtype.
`act_relu6_lower_identity_holds`, `act_sin_lower_identity_holds` | `v : NNReal` ×2 | Same data restriction in both conjuncts.
`act_backward_lower_identity_holds` | `v : NNReal` ×10; `v ≠ 0` ×6 (relu, abs, relu6, hardSigmoid, hardswish, geluTanh) | Data binders; the gradient-independence premise does not require strictly positive variance.
`act_bounded_decay_backward_lower_scaling_holds` | `ξ ≤ 0`; `E[X²] ≤ (N^ξ)²` | Attained gate gradient says only E[X²] ≤ 1 and independence. For negative ξ the displayed width-dependent bound is stronger.
`act_relu6_lower_scaling_holds` | `ξ ≤ 0` | Bounded input mentioned in prose but no corresponding side premise here.
`act_gelu_lower_identity_holds`, `act_gelu_lower_scaling_holds`, `act_gelu_tanh_lower_identity_holds`, `act_gelu_tanh_lower_scaling_holds`, `act_hardswish_lower_identity_holds`, `act_hardswish_lower_scaling_holds`, `act_silu_lower_identity_holds`, `act_silu_lower_scaling_holds` | `μ.map (fun z => -z) = μ` | Symmetry is charged on the source rule, not available in these claims' side lists. An unsuccessful symmetry check can leave it assumed (`attainment._symmetric` returns None).
`act_homogeneous_mean_identity_holds` | `E z = 0`; `∀ m, 0 ≤ c m`; `∀ m i, c m ≤ E[y m i]` | Centering and nonnegative coordinate mean floors are not automatic or declared here.
`act_kernel_pos_identity_holds` | `σ ≠ 0` ×2; `0 < q0` ×2; `Continuous φ`; polynomial growth with C,p; `∃ z, φ z ≠ 0` | Nondegenerate initialization and a generic function's regularity and nonvanishing are not guaranteed by execution.

## 14 — UpdateActions (172)

Theorem | Hypothesis | Why
---|---|---
`bounded_matrix_action_identity_holds` | Entry-square bound q; operator-square bound s2; family of operator-square bounds s2(t) | Inequalities on arbitrary matrices, not identities or named premises.
`power_direction_bound_identity_holds` | Both copies of `ADAM_BETAS` (0 ≤ b1, b1 < 1, 0 ≤ b2, b2 < 1, b2 > 0 or b1 = 0) and `BetaPowerStep` (b1 < b2^min(e,1/2) or b2 = 0), 12 total | Checked by `calculus.check_betas`, but `tests/test_calculus.py::test_each_claim_states_its_declared_beta_hypotheses_jointly_in_the_statement_reading_the_betas` requires the entire generated arrow sequence literally. Needs coordinated migration, not a local rename.
`power_direction_bound_identity_holds` | `e ≤ 1/2`; `∀ k, abs(g k) ≤ M`; `1/2 ≤ e`; `0 < μ`; `∀ k, μ ≤ abs(g k)` | Separate power regimes and uniform gradient bounds. In particular a positive floor rules out zeros.
`power_direction_bound_identity_holds` | Counterexample: `0 < e`, `0 < b2`, `b2 < 1`, `b2^e < b1`, `b1 < 1` | Opposite regime used for divergence, not a successful beta check.
`adam_clock_bound_identity_holds` | `0 ≤ C`; a(i) ≥ 0, a(i) < 1, b(i) > 0, b(i) < 1 and (1−a(i))² ≤ C(1−b(i))(1−a(i)²/b(i)) for all i < t | A generic varying schedule and uniform majorant are not verified by a base-beta check.
`adam_clock_bound_identity_holds` | `0 < b` ×4; `0 ≤ lam`; `a² < b` ×2; `b ≤ a²`; `h ≠ 0`; `κ ≠ 0` | Positive second beta excludes the allowed zero pair. Extremizer sign, strict stability, its converse and nonzero clock parameters need separate justification.
`adam_clock_bound_identity_holds` | `0 < κm`, `κm ≤ κp`, `h0 ≤ 1`, `κp h0 < 1`, `h0 < 2−κp`, h(i) in (0,h0], κ(i) in [κm,κp] | A fixed gap ratio does not verify a general time-varying clock box.
`adam_clock_bound_identity_holds` | `0 < κ`, `κ ≤ 1`, each h(i) > 0, h(i) ≤ 1 and κ h(i) < 1 | No general schedule guard identified for all these restrictions.
`step_bound_identity_holds` | `∀ k < t, 0 ≤ b k` ×4; `a k ≠ 0 → 0 < b k` over k < t ×4; strict positivity of all b k ×2 | General filter weights and support; an undecided core verdict does not certify these.
`step_bound_identity_holds` | `0 < e`; positive weighted sum of squares; `0 < b2` | Power, nonzero history statistic and strict Adam beta not universal.
`step_bound_identity_holds` | m, mb, M positive; b(0) positive; T cofinal; numerator comparison; denominator comparison; positive bounded φ on [mb/M,1] | Refusal verdicts supply divergence or a support gap, not these transform-specific assumptions.
`step_bound_identity_holds` | `abs(a k) ≤ a' k`, `0 < b' k`, `b' k ≤ b k` over k < t; `0 ≤ α` | Majorant comparisons and filter-mixing sign not declared.
`sign_gaussian_model_identity_holds` | `c ≠ 0`; `v : NNReal`; `v ≠ 0`; pair independence across j; Xⱼ independent of Rⱼ; standard Gaussian Xⱼ; Gaussian Rⱼ of variance v | Used variance binder; no premise supplies nondegeneracy, independence or either law.
`sign_row_action_identity_holds` | `0 < P`; uniform entry bound b; `iIndepFun` of (Xⱼ,Wⱼ) | Effective count and entry bound not guaranteed. The named independence is across positions, not necessarily input coordinates j.
`update_gains_cover_identity_holds` | `A, r, fi, fo, pos, rk, gs` | Used bundles. Exp is a list of name/rational pairs; RankSetting carries an exponent, no project proof field.
`update_gains_cover_identity_holds` | `SizeUpper A r nn fi`; nonnegative ray ×2; `P N ≤ Cp` for N ≥ 1 | Fan-in scaling, ray sign and bounded positions are substantive restrictions.

### Layer actions (included in the 172)

Each occurrence below has **nine** shared send-backs: five data binders `A, r, μ, gr, gs` used in the body,
`LayerCtx L X DX`, two `Upper` scale bounds (μ, gr) and the `UpperSum` gain bound (gs). These are not
definitional scale equalities. In LayerCtx the substantive premise is **hindD**: every initial row is independent
of every input change. It is not independence across positions. The other fields are positive sizes (hm, hn),
second moments (hX2, hD2, hW2) and measurability (hΔm, hGm); splitting the binder would change the statement.

Theorem | Hypothesis | Why
---|---|---
`adam_actions_identity_holds` | Shared ×3 (Adam, Adam-CS, Lion); learning-rate envelope ×3; `b1² < b2`; `0 < b2` | No declared schedule bound. Both strict relations fail at the admitted zero pair.
`muon_actions_identity_holds` | Shared; learning-rate envelope; `∀ N ≥ 1, 0 < rk N` | No declared schedule bound or verification of an arbitrary rank function.
`sgd_actions_identity_holds` | Shared; learning-rate envelope; `0 ≤ b`; `b ≤ 1`; `Nonneg γ`; per-draw gradient Frobenius bound by m n γ | No declared momentum range or schedule/gradient bounds. In particular an expected bound would not suffice.
`sign_coherent_actions_identity_holds` | Shared; `bμ ≤ bG`; entry bounds on ΔW and G; positive P; pair independence across j for (X,ΔW), (DX₀,ΔW), (DX_c,G) | Undeclared envelopes and effective-count range. As for sign_row_action, the named premise mentions positions, not coordinate independence.
