# Hypothesis send-backs: batches 25–26

One row per theorem and reason. Each item is a separate ledger hypothesis; ×n counts repeats.
Names and types use the pre-tag dump (without the TensorEngine namespace). Neither batch has shipped reads.
Except for the tagged gate mean in block_moe_normalised_gate, there are no side premises to discharge the restrictions below.
“Unfolded” means the binder is inside a named predicate, not in the claim string. Naming it would require editing
a shared definition or expanding the predicate, not just renaming a claim binder.

## Bundles

- Blocks.Spec: hD requires positive padding, hO/hI bound the output/input sizes by D; lab_inj requires distinct labels on valid blocks. The separate LabInj hypothesis is stronger: injectivity even on padding.
- Blocks.BlockPW: wf/wfΨ require pseudo-Lipschitz function nodes. hΦ/hΨ identify the supplied nonlinearities with expression evaluations.
- BorelFeedback.Program: ordered requires monotone scalar times. VarDim.Program inherits ordered and adds no Prop fields.
- BorelFeedback.Sample has no direct Prop fields; its spaces and measures are data. The separate TransferReady requires law, measurable, large, event, bad, ac, frozen and scalar (probability, measurability, sizes, nested events, exceptional rate, absolute continuity and concentration).
- PosProfile is a subtype requiring every class width positive. Draws, permutations and events indexed by these profiles are dependent data.
- The other bundle rows are data or restricted indices, not independent Prop binders. This includes unused indices exposed by unfolding (e.g. LabInj), and the nonnegative subtype NNReal.

## Batch 25 — 252 left

Theorem | Hypothesis | Why
---|---|---
`block_attention_backward_identity_holds` | `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_attention_heads_identity_holds` | `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_attention_witness_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_attention_witness_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_class_zdot_expansion_identity_holds` | `0 ≤ Ca`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_class_zdot_expansion_identity_holds` | `∀ (x : ℝ), HasDerivAt act (act' x) x`; `∀ (x : ℝ), \|act' x\| ≤ Ca` | Differentiability or derivative bound is not automatic for a generic activation/loss.
`block_class_zdot_identity_holds` | `Blocks.BlockPL S` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_class_zdot_identity_holds` | `Blocks.BlockMomentFree S` | Excludes moment feedback or matrix reuse; restricts the program.
`block_class_zdot_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_class_zdot_identity_holds` | `W : Blocks.DIdx S m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_embedding_exact_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_embedding_exact_identity_holds` | `Ws : Programs.Idx S.Mp m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_gqa_groups_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_gqa_groups_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_gqa_witness_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_gqa_witness_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_master_free_identity_holds` | `Blocks.BlockPL S`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_master_free_identity_holds` | `Blocks.BlockMomentFree S` | Excludes moment feedback or matrix reuse; restricts the program.
`block_master_free_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_master_piecewise_identity_holds` | `Blocks.BlockKinksOK P K` ×2; `Programs.GenX.NonSmooth.PExpr.NoKinkAtom (Programs.stdPi (K * (D * D))) (fun ξ => Blocks.flatB (Blocks.blockZ S K ξ)) f` | No atom or tie is a substantive law or input restriction.
`block_master_piecewise_identity_holds` | `a < K * (D * D)`; `b ≤ K * (D * D)` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_master_piecewise_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_master_piecewise_identity_holds` | `f.WF` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_master_piecewise_identity_holds` | `S : Blocks.Spec D`; `P : Blocks.BlockPW S` | Structure used in body; see fields above.
`block_master_stat_piecewise_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_master_stat_piecewise_identity_holds` | `Blocks.BlockKinksOK P K`; `Programs.GenX.NonSmooth.PExpr.NoKinkAtom (Programs.stdPi (K * (D * D))) (fun ξ => Blocks.joint μs (Blocks.blockZ S K ξ)) Fh` | No atom or tie is a substantive law or input restriction.
`block_master_stat_piecewise_identity_holds` | `Fh.WF` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_master_stat_piecewise_identity_holds` | `∀ (i : Fin N), Blocks.BCvP S (fun m W => Mm m (Blocks.bvars S m W K) i) (μs i)` | Convergence of supplied statistics is an additional limit hypothesis.
`block_master_stat_piecewise_identity_holds` | `ε > 0` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_master_stat_piecewise_identity_holds` | `S : Blocks.Spec D`; `P : Blocks.BlockPW S` | Structure used in body; see fields above.
`block_master_theorem_identity_holds` | `Blocks.BlockPL S`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_master_theorem_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_master_theorem_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_moe_expert_witness_identity_holds` | `0 ≤ Ca`; `0 ≤ Cg`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `∀ (x y : ℝ), \|gate x - gate y\| ≤ Cg * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_expert_witness_identity_holds` | `∃ x, gate x ≠ 0`; `∃ y, act y ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_moe_experts_identity_holds` | `0 ≤ Ca`; `0 ≤ Cg`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `∀ (x y : ℝ), \|gate x - gate y\| ≤ Cg * \|x - y\|`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_group_softmax_identity_holds` | `0 ≤ Ca`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat f) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_normalised_gate_identity_holds` | `0 ≤ Ca`; `0 ≤ Cg`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `∀ (x y : ℝ), \|gate x - gate y\| ≤ Cg * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_normalised_gate_identity_holds` | `ε > 0` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_moe_shared_router_identity_holds` | `∀ (R : Fin N × Fin d → ℝ) (x : Fin d → ℝ), \|F R x\| ≤ B` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_shared_router_identity_holds` | `1 ≤ k` ×2; `k < N` ×2 | Requires a nonempty proper top-k; no matching check for these witnesses.
`block_moe_topk_identity_holds` | `hh : ∀ (A : Finset (Fin N)) (e : Fin N), ∃ C, ∀ (r r' : Fin N → ℝ), \|h A e r - h A e r'\| ≤ C * ‖r - r'‖`; `hCa : 0 ≤ Ca`; `ha : ∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `f.WF` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_topk_identity_holds` | `k < 4`; `↑b < (Blocks.moeTopSpec ds df N kk h act hds).inD k`; `k ≤ 4` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_moe_topk_identity_holds` | `Programs.GenX.NonSmooth.PExpr.NoKinkAtom (Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) (fun ξ => Blocks.flatB (Blocks.blockZ (Blocks.moeTopSpec ds df N kk h act hds) 4 ξ)) f` | No atom or tie is a substantive law or input restriction.
`block_moe_topk_witness_identity_holds` | `∀ (A : Finset (Fin N)) (e : Fin N), ∃ C, ∀ (r r' : Fin N → ℝ), \|h A e r - h A e r'\| ≤ C * ‖r - r'‖`; `0 ≤ Ca`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_topk_witness_identity_holds` | `1 ≤ kk`; `kk < N` | Requires a nonempty proper top-k; no matching check for these witnesses.
`block_moe_train_exec_identity_holds` | `0 ≤ Ca`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `0 ≤ Cd`; `∀ (x y : ℝ), \|act' x - act' y\| ≤ Cd * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_train_exec_identity_holds` | `MeasureTheory.volume {x \| act x = 0} = 0` | No atom or tie is a substantive law or input restriction.
`block_moe_train_exec_identity_holds` | `ε > 0` ×2 | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_moe_train_exec_identity_holds` | `Wd : Blocks.DIdx (Blocks.mtSpec ds df N hds) m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_moe_train_grad_identity_holds` | `∀ (j : Fin m) (e e' : Fin N), e ≠ e' → Blocks.mxRB x W j e ≠ Blocks.mxRB x W j e'` | No atom or tie is a substantive law or input restriction.
`block_moe_train_grad_identity_holds` | `∀ (q : Fin (m * (N * df))), HasDerivAt act (act' (Blocks.mxU x W q)) (Blocks.mxU x W q)`; `∀ (u : ℝ), u ≠ 0 → HasDerivAt act (act' u) u` | Differentiability or derivative bound is not automatic for a generic activation/loss.
`block_moe_train_step_identity_holds` | `0 ≤ Ca`; `∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|`; `0 ≤ Cd`; `∀ (x y : ℝ), \|act' x - act' y\| ≤ Cd * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moe_train_step_identity_holds` | `MeasureTheory.volume {x \| act x = 0} = 0` | No atom or tie is a substantive law or input restriction.
`block_moe_train_step_identity_holds` | `e' ≠ e` | Unfolded R1NoTie index restriction; no local binder.
`block_moe_train_step_identity_holds` | `ε > 0` ×2 | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_moments_identity_holds` | `Blocks.BlockPL S` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_moments_identity_holds` | `Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_moments_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_mqa_conditional_limit_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_mqa_conditional_limit_identity_holds` | `∀ (K : Fin 2 → Fin dh → ℝ) (r : Fin 6 → Fin dh → ℝ), \|S K r\| ≤ B` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_mqa_conditional_limit_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_mqa_key_groups_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_mqa_key_groups_identity_holds` | `∀ (K : Fin 2 → Fin dh → ℝ) (r : Fin 6 → Fin dh → ℝ), \|S K r\| ≤ B` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_mqa_key_groups_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_random_kernel_identity_holds` | `K.PosSemidef` | Input matrix must be PSD; arbitrary matrices need not be covariance matrices.
`block_random_out_identity_holds` | `Continuous H`; `0 ≤ B`; `∀ (y : Fin S → Fin dh → ℝ), \|H y\| ≤ B`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat fun r => H (Blocks.outRows r)) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_random_stream_general_identity_holds` | `Continuous H`; `0 ≤ B`; `∀ (y : Fin 3 → Fin S → Fin dh → ℝ), \|H y\| ≤ B`; `∃ L p, Limits.PseudoLipschitz (Blocks.blockFlat fun r => H (Blocks.qkvRows r)) L p` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_random_stream_identity_holds` | `hdh : 2 ≤ dh` | Witness needs more than positive dimensions.
`block_random_stream_identity_holds` | `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_ray_transfer_identity_holds` | `hφ : ∀ (k : ℕ), ∃ L, LipschitzWith L (P.φ k)` ×2; `hf : Limits.PseudoLipschitz f L 1`; `hφb : ∀ (k : ℕ), ∃ B, ∀ (u : Fin k → ℝ), \|P.φ k u\| ≤ B`; `hf : LipschitzWith Lf f`; `hfb : ∃ B, ∀ (u : Fin K → ℝ), \|f u\| ≤ B` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_ray_transfer_identity_holds` | `hm : Filter.Tendsto m Filter.atTop Filter.atTop`; `hn : ∀ (c : Fin P.C), Filter.Tendsto (fun N => (↑(n N c) - ↑(d c) * ↑(m N)) / ↑(m N)) Filter.atTop (nhds 0)`; `hρ : ∀ (c : Fin P.C), 0 < ρ c`; `hn : ∀ (c : Fin P.C), Filter.Tendsto (fun N => ↑(n N c) / ↑N) Filter.atTop (nhds (ρ c))` | Growth, ratio or joint tail regime is not implied by positive dimensions.
`block_ray_transfer_identity_holds` | `Lf : NNReal`; `d : Fin Blocks.rayP.C → ℕ` | Data or restricted index; not a standalone hypothesis.
`block_ray_witness_identity_holds` | `hρ : 0 < ρ`; `hI : Filter.Tendsto nI Filter.atTop Filter.atTop`; `hr : Filter.Tendsto (fun n => ↑(nO n) / ↑(nI n)) Filter.atTop (nhds ρ)`; `hρ : ∀ (c : Fin Blocks.rayP.C), 0 < ρ c`; `hn : ∀ (c : Fin Blocks.rayP.C), Filter.Tendsto (fun N => ↑(n N c) / ↑N) Filter.atTop (nhds (ρ c))` | Growth, ratio or joint tail regime is not implied by positive dimensions.
`block_ray_witness_identity_holds` | `hCa : 0 ≤ Ca`; `ha : ∀ (x y : ℝ), \|act x - act y\| ≤ Ca * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_ray_witness_identity_holds` | `n : ℕ → Fin Blocks.rayP.C → ℕ`; `ρ : Fin Blocks.rayP.C → ℝ`; `W : Blocks.CIdx Blocks.rayP (n N) → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_rect_zdot_identity_holds` | `hPL : Blocks.BlockPL S` ×4 | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_rect_zdot_identity_holds` | `hlab : Blocks.LabInj S` ×4 | Full label injectivity goes beyond Spec.lab_inj.
`block_rect_zdot_identity_holds` | `hpiv : ∀ t < k, Blocks.OppUse S t k → Blocks.cChol S K k t t ≠ 0` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_rect_zdot_identity_holds` | `S : Blocks.Spec D` ×4 | Structure used in body; see fields above.
`block_rect_zdot_witness_identity_holds` | `(Blocks.rzSpec dO dI hO).lab w a b = (Blocks.rzSpec dO dI hO).lab w' a' b'`; `(Blocks.prSpec dI).lab w a b = (Blocks.prSpec dI).lab w' a' b'`; `(Blocks.pr2Spec dI).lab w a b = (Blocks.pr2Spec dI).lab w' a' b'`; `(Blocks.rtSpec dO dI hO).lab w a b = (Blocks.rtSpec dO dI hO).lab w' a' b'` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_rect_zdot_witness_identity_holds` | `w : Fin (Blocks.rzSpec dO dI hO).M`; `w' : Fin (Blocks.rzSpec dO dI hO).M`; `a : Fin (dO + dI)` ×2; `a' : Fin (dO + dI)` ×2; `b : Fin (dO + dI)` ×2; `b' : Fin (dO + dI)` ×2; `w : Fin (Blocks.rtSpec dO dI hO).M`; `w' : Fin (Blocks.rtSpec dO dI hO).M` | Data or restricted index; not a standalone hypothesis.
`block_resample_law_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_single_use_identity_holds` | `Blocks.SingleUse S K`; `∀ (k : ℕ) (m : Fin k → ℝ) (u : Fin k → Fin D → ℝ), S.Ψ k m u = 0` | Excludes moment feedback or matrix reuse; restricts the program.
`block_single_use_identity_holds` | `u < j`; `j < K * (D * D)`; `Blocks.eMat S u = Blocks.eMat S j`; `Programs.cholRec (Programs.cls (Blocks.eMat S) (Blocks.eTr S)) (Programs.GenX.gramG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) u (Programs.GenX.thetaStarG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) u)) u u = 0` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_single_use_identity_holds` | `ℓ (t * (D * D) + D * ↑e') ≠ 0` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_single_use_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_square_case_identity_holds` | `Programs.GenX.JointPL φ`; `Programs.GenX.JointPL ψ` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_square_case_identity_holds` | `Programs.GenX.RankStableG mat tr σ φ ψ K` | Rank stability or nonzero innovation is not guaranteed by dimensions.
`block_square_case_identity_holds` | `Limits.PseudoLipschitz F L p`; `ε > 0` | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_topk_gates_identity_holds` | `0 ≤ C`; `∀ (x y : ℝ), \|w x - w y\| ≤ C * \|x - y\|` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_train_all_one_identity_holds` | `Blocks.PLx g` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_train_all_one_identity_holds` | `ε > 0` ×3 | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_train_all_one_identity_holds` | `Wd : Blocks.DIdx (Blocks.allSpec S dh τ hdh) m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_train_exec_identity_holds` | `Wd : Blocks.DIdx (Blocks.trainSpec S dh hdh) m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_train_limit_identity_holds` | `ε > 0` ×3 | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_train_limit_identity_holds` | `Blocks.PLx g` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_train_witness_identity_holds` | `hSd : S ≤ dh`; `2 ≤ S` | Witness needs more than positive dimensions.
`block_train_witness_identity_holds` | `η ≠ 0` ×2; `ys ⟨S - 1, ⋯⟩ ≠ 0` ×2; `τ ≠ 0` | Nonzero signal, coefficient or target required for the witness.
`block_train_witness_identity_holds` | `ε > 0` ×2 | Unfolded from BCvP, KinksOK, LabInj, RankStableG or SqMaster; no local binder.
`block_zdot_ratio_identity_holds` | `Wd : Blocks.DIdx (Blocks.expSpec d hd) m → ℝ` | Data or restricted index; not a standalone hypothesis.
`block_zdot_stein_identity_holds` | `Blocks.BlockPL S` | Generic function bound, continuity or Lipschitz condition; not guaranteed for arbitrary ops/tests.
`block_zdot_stein_identity_holds` | `∀ (a : ℕ) (v : Fin a → ℝ), Differentiable ℝ (Blocks.eφ S a v)` | Differentiability or derivative bound is not automatic for a generic activation/loss.
`block_zdot_stein_identity_holds` | `S : Blocks.Spec D` | Structure used in body; see fields above.
`block_depth_two_half_second_sgd_identity_holds` | `0 < anet`; `2 * anet < 1`; `0 < t` | Covering radius or tail parameter restriction; not a traced count or tolerance.
`block_depth_two_half_second_sgd_identity_holds` | `0 < c0` | Residual scale or exponent range not discharged here.
`block_depth_two_half_second_sgd_identity_holds` | `0 ≤ K`; `0 ≤ H`; `∀ (N : ℕ), Programs.ResNet.nrm (u N) ≤ K`; `∀ (N : ℕ), Programs.ResNet.nrm (v N) ≤ K` | Uniform norm/derivative envelope or normalization restricts the data or loss.
`block_depth_two_half_second_sgd_identity_holds` | `Filter.Tendsto nN Filter.atTop Filter.atTop`; `Filter.Tendsto LN Filter.atTop Filter.atTop`; `Filter.Tendsto (fun N => ↑(LN N) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) Filter.atTop (nhds 0)`; `Filter.Tendsto (fun N => ↑(LN N) ^ 2 * (5 * Real.exp (-4)) ^ nN N) Filter.atTop (nhds 0)` | Growth, ratio or joint tail regime is not implied by positive dimensions.
`block_depth_two_half_second_sgd_identity_holds` | `Differentiable ℝ ℓ`; `∀ (f : ℝ), \|deriv ℓ f\| ≤ H` | Differentiability or derivative bound is not automatic for a generic activation/loss.
`block_depth_two_half_sgd_identity_holds` | `0 < anet`; `2 * anet < 1`; `0 < t` | Covering radius or tail parameter restriction; not a traced count or tolerance.
`block_depth_two_half_sgd_identity_holds` | `0 < c0` | Residual scale or exponent range not discharged here.
`block_depth_two_half_sgd_identity_holds` | `0 ≤ K`; `0 ≤ H`; `∀ (N : ℕ), Programs.ResNet.nrm (u N) ≤ K`; `∀ (N : ℕ), Programs.ResNet.nrm (v N) ≤ K` | Uniform norm/derivative envelope or normalization restricts the data or loss.
`block_depth_two_half_sgd_identity_holds` | `Filter.Tendsto nN Filter.atTop Filter.atTop`; `Filter.Tendsto LN Filter.atTop Filter.atTop`; `Filter.Tendsto (fun N => ↑(LN N) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) Filter.atTop (nhds 0)`; `Filter.Tendsto (fun N => ↑(LN N) ^ 2 * (5 * Real.exp (-4)) ^ nN N) Filter.atTop (nhds 0)` | Growth, ratio or joint tail regime is not implied by positive dimensions.
`block_depth_two_half_sgd_identity_holds` | `Differentiable ℝ ℓ`; `∀ (f : ℝ), \|deriv ℓ f\| ≤ H` | Differentiability or derivative bound is not automatic for a generic activation/loss.
`block_depth_two_init_energy_identity_holds` | `1 / 2 ≤ α` | Residual scale or exponent range not discharged here.
`block_depth_two_learned_mean_identity_holds` | `∀ (L : ℕ), 0 < L → Programs.ResNet.nrm (u L) = 1` | Uniform norm/derivative envelope or normalization restricts the data or loss.
`block_depth_two_sgd_joint_identity_holds` | `0 < anet`; `2 * anet < 1`; `0 ≤ t` | Covering radius or tail parameter restriction; not a traced count or tolerance.
`block_depth_two_sgd_joint_identity_holds` | `0 ≤ c0` | Residual scale or exponent range not discharged here.
`block_depth_two_sgd_joint_identity_holds` | `0 ≤ K`; `0 ≤ H`; `∀ (N : ℕ), Programs.ResNet.nrm (u N) ≤ K`; `∀ (N : ℕ), Programs.ResNet.nrm (v N) ≤ K` | Uniform norm/derivative envelope or normalization restricts the data or loss.
`block_depth_two_sgd_joint_identity_holds` | `Filter.Tendsto nN Filter.atTop Filter.atTop`; `Filter.Tendsto LN Filter.atTop Filter.atTop`; `Filter.Tendsto (fun N => ↑(LN N) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) Filter.atTop (nhds 0)` | Growth, ratio or joint tail regime is not implied by positive dimensions.
`block_depth_two_sgd_joint_identity_holds` | `Differentiable ℝ ℓ`; `∀ (f : ℝ), \|deriv ℓ f\| ≤ H` | Differentiability or derivative bound is not automatic for a generic activation/loss.

## Batch 26 — 301 left

Theorem | Hypothesis | Why
---|---|---
`borel_feedback_constant_identity_holds` | `h : BorelFeedback.ConstantHyp P K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_constant_identity_holds` | `BorelFeedback.H1 (P.pop K).law (P.pop K).θ F` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_constant_identity_holds` | `ε > 0` ×4 | Unfolded index, event or domain condition; no local binder.
`borel_feedback_constant_identity_holds` | `BorelFeedback.Coupled μ W` ×2 | Coupling requires a particular Gaussian draw law, not just measurable draws.
`borel_feedback_constant_identity_holds` | `Programs.Measurable.PolyBounded g` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`borel_feedback_constant_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_cutoff_identity_holds` | `hm : Programs.Measurable.PolyMoments ν`; `ContinuousAt B θ` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`borel_feedback_cutoff_identity_holds` | `h : BorelFeedback.Oscillation ν A θ F r₀ C p N D` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_cutoff_identity_holds` | `A : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e`; `B : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e`; `B : BorelFeedback.Row l → BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_hybrid_identity_holds` | `h : BorelFeedback.HybridHyp P K dead c` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_hybrid_identity_holds` | `hF : P.deadOsc dead c F` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_hybrid_identity_holds` | `ε > 0` ×2 | Unfolded index, event or domain condition; no local binder.
`borel_feedback_hybrid_identity_holds` | `BorelFeedback.Coupled μ W` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`borel_feedback_hybrid_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_identification_identity_holds` | `htime : ∀ (j : Fin L), P.time j ≤ K` | All scalar instructions must have run by K; monotone times alone do not ensure this.
`borel_feedback_identification_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_interpolation_identity_holds` | `hm : Programs.Measurable.PolyMoments ν` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`borel_feedback_interpolation_identity_holds` | `BorelFeedback.Envelope ν r₀ D`; `BorelFeedback.H1 ν θ F`; `BorelFeedback.H1 ν θ G`; `BorelFeedback.H2b ν A θ F`; `BorelFeedback.H2b ν A θ G` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_interpolation_identity_holds` | `A : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_master_identity_holds` | `h : BorelFeedback.HybridHyp P K ∅ c` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_master_identity_holds` | `hF : BorelFeedback.H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F)` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_master_identity_holds` | `ε > 0` ×2 | Unfolded index, event or domain condition; no local binder.
`borel_feedback_master_identity_holds` | `BorelFeedback.Coupled μ W` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`borel_feedback_master_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_modes_constant_identity_holds` | `h : BorelFeedback.ConstantHyp P K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_modes_constant_identity_holds` | `MeasurableSet B`; `ε > 0` | Unfolded index, event or domain condition; no local binder.
`borel_feedback_modes_constant_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_modes_constant_identity_holds` | `p : Equiv.Perm (Fin n)` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_modes_identity_holds` | `h : BorelFeedback.HybridHyp P K ∅ c` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_modes_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_modes_identity_holds` | `p : Equiv.Perm (Fin n)` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_prefix_rank_identity_holds` | `h : BorelFeedback.Standing P K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_prefix_rank_identity_holds` | `hi : P.integrands K fun x F => P.osc F`; `hF : P.osc F` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_prefix_rank_identity_holds` | `ε > 0` ×4 | Unfolded index, event or domain condition; no local binder.
`borel_feedback_prefix_rank_identity_holds` | `P.badRate K fun x => P.rankEventᶜ`; `Filter.Tendsto (fun n => (Programs.matsLaw M n) (P.run n K ⁻¹' P.rankEventᶜ)) Filter.atTop (nhds 0)`; `∀ᵐ (w : Ω) ∂μ, ∀ᶠ (n : ℕ) in Filter.atTop, P.run n K (W n w) ∈ P.rankEvent` | Rank event, dominance, nonvanishing or scale limit must be justified separately.
`borel_feedback_prefix_rank_identity_holds` | `BorelFeedback.Coupled μ W` ×2 | Coupling requires a particular Gaussian draw law, not just measurable draws.
`borel_feedback_prefix_rank_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_rank_stability_identity_holds` | `h : BorelFeedback.HybridHyp P K ∅ c`; `BorelFeedback.ConstantHyp P K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_rank_stability_identity_holds` | `k ≤ K` ×2 | Unfolded index, event or domain condition; no local binder.
`borel_feedback_rank_stability_identity_holds` | `BorelFeedback.Coupled μ W` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`borel_feedback_rank_stability_identity_holds` | `BorelFeedback.UniformRelation P c y Y b`; `BorelFeedback.KernelLifts P c Y v` | Additional local relation, continuity or kernel/rank condition.
`borel_feedback_rank_stability_identity_holds` | `∀ (j : Fin d), (BorelFeedback.StagePolicy.hybrid ∅ c).Test P fun x => Y x j` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_rank_stability_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_relation_identity_holds` | `BorelFeedback.ConstantHyp P K`; `BorelFeedback.HybridHyp P K ∅ c` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`borel_feedback_relation_identity_holds` | `P.osc F` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_relation_identity_holds` | `P : BorelFeedback.Program M L` | Structure used in body; see fields above.
`borel_feedback_selector_identity_holds` | `BorelFeedback.squash u ∉ BorelFeedback.dyadics`; `0 < r`; `r ≤ 1`; `\|v - u\| ≤ r`; `1 ≤ q`; `n > 0`; `0 < n`; `0 < m`; `n ≠ m`; `l > 0` | Unfolded index, event or domain condition; no local binder.
`borel_feedback_selector_identity_holds` | `q : ℕ ≃ ℚ` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_smoothing_identity_holds` | `hg : ∀ (u : BorelFeedback.Row d) (y : ℝ), \|f (u, y)\| ≤ A * (1 + ‖u‖ + \|y\|) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`borel_feedback_smoothing_identity_holds` | `hlo : 0 < lo` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`borel_feedback_transfer_identity_holds` | `h : BorelFeedback.TransferReady S ν θ f m R good` | Additional transfer conditions; see TransferReady above.
`borel_feedback_transfer_identity_holds` | `hm : Programs.Measurable.PolyMoments ν` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`borel_feedback_transfer_identity_holds` | `hF : BorelFeedback.H1 ν θ F` | Requires oscillation/envelope control for tests or integrands.
`borel_feedback_transfer_identity_holds` | `f : Filter ι`; `R : (z : ι) → Set (S.Ω z)`; `good : (z : ι) → Set (S.Ω z)` | Data or restricted index; not a standalone hypothesis.
`borel_feedback_transfer_identity_holds` | `S : BorelFeedback.Sample ι d l` | Structure used in body; see fields above.
`netsor_bplike_gaussian_limit_identity_holds` | `S.PosSemidef`; `∀ (i : Fin d), ro i = true → μ i = 0`; `∀ (i j : Fin d), ro i ≠ ro j → S i j = 0` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`netsor_bplike_gaussian_limit_identity_holds` | `∀ k < K, ∃ A p, ∀ (u : Fin (d + k) → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_bplike_gaussian_limit_identity_holds` | `Programs.IV.BPLikeV tr φ ro K` | Orientation, dependency or edge coverage is a program restriction.
`netsor_controlled_gaussian_limit_identity_holds` | `∀ (j k : ℕ), mat j = mat k → tr j = tr k` | Orientation, dependency or edge coverage is a program restriction.
`netsor_controlled_gaussian_limit_identity_holds` | `S.PosSemidef` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`netsor_controlled_gaussian_limit_identity_holds` | `∀ k < K, ∃ A B β, 0 < β ∧ β < 2 ∧ ∀ (u : Fin (d + k) → ℝ), \|φ k u\| ≤ A * Real.exp (B * ‖u‖ ^ β)` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_controlled_master_rate_identity_holds` | `∀ (j k : ℕ), mat j = mat k → tr j = tr k` | Orientation, dependency or edge coverage is a program restriction.
`netsor_controlled_master_rate_identity_holds` | `∀ (k : ℕ), ∃ A B β, 0 < β ∧ β < 2 ∧ ∀ (u : Fin k → ℝ), \|φ k u\| ≤ A * Real.exp (B * ‖u‖ ^ β)`; `∃ A B β, 0 < β ∧ β < 2 ∧ ∀ (u : Fin K → ℝ), \|ψ u\| ≤ A * Real.exp (B * ‖u‖ ^ β)` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_controlled_master_rate_identity_holds` | `0 < ε`; `∀ (n : ℕ), Measurable (W n)` | Shared _as or _rate template also generates out-of-batch witnesses.
`netsor_controlled_master_rate_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map (W n) P = Programs.matsLaw M n` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`netsor_measurable_gram_rank_stability_identity_holds` | `∀ (k : ℕ), ∃ A p, ∀ (u : Fin k → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p`; `∀ (a : Fin l), ∃ A p, ∀ (u : Fin K → ℝ), \|ψ a u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_gram_rank_stability_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map (W n) P = Programs.matsLaw M n` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`netsor_measurable_master_rate_identity_holds` | `∀ (k : ℕ), ∃ A p, ∀ (u : Fin k → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p`; `∃ A p, ∀ (u : Fin K → ℝ), \|ψ u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_master_rate_identity_holds` | `0 < ε`; `∀ (n : ℕ), Measurable (W n)` | Shared _as or _rate template also generates out-of-batch witnesses.
`netsor_measurable_master_rate_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map (W n) P = Programs.matsLaw M n` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`netsor_measurable_master_tp3_identity_holds` | `S.PosSemidef` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`netsor_measurable_master_tp3_identity_holds` | `∀ (k : ℕ), ∃ A p, ∀ (u : Fin (d + k) → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p`; `∃ A p, ∀ (u : Fin (d + K) → ℝ), \|ψ u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_master_tp3_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map (q n) P = Programs.IV.ivLaw M n μ S` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`netsor_measurable_pl_limit_identity_holds` | `∀ (k : ℕ), ∃ L p, Limits.PseudoLipschitz (φ k) L p`; `Limits.PseudoLipschitz ψ L p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_rank_stability_identity_holds` | `∀ (k : ℕ), ∃ A p, ∀ (u : Fin k → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_rank_stability_identity_holds` | `f =ᵐ[Programs.Measurable.limLaw mat tr σ φ 1 K] 0` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`netsor_measurable_rank_stability_identity_holds` | `∀ (n : ℕ), MeasureTheory.Measure.map (W n) P = Programs.matsLaw M n` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`netsor_measurable_zdot_identification_identity_holds` | `S.PosSemidef` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`netsor_measurable_zdot_identification_identity_holds` | `∀ (k : ℕ), ∃ A p, ∀ (u : Fin (d + k) → ℝ), \|φ k u\| ≤ A * (1 + ‖u‖) ^ p` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`netsor_measurable_zdot_identification_identity_holds` | `t : Programs.Measurable.oppIdx mat tr ↑k`; `a : Programs.Measurable.oppIdx mat tr ↑k → ℝ` | Data or restricted index; not a standalone hypothesis.
`vardim_borel_rank_box_identity_holds` | `1 ≤ R` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_borel_rank_box_identity_holds` | `∀ k < K, Programs.Measurable.PolyBounded fun u => P₀.gate k u 0` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`vardim_borel_rank_box_identity_holds` | `Measurable Y` | Unfolded measurability requirement inside a rank or relation predicate.
`vardim_borel_rank_box_identity_holds` | `P₀ : BorelFeedback.VarDim.Program C M 0` | Structure used in body; see fields above.
`vardim_class_factor_identity_holds` | `BorelFeedback.VarDim.Valid P p q K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_class_factor_identity_holds` | `(μ.prod ν) N = 0` | Covariance, readout law or null-set assumption; not automatic for arbitrary inputs.
`vardim_class_factor_identity_holds` | `∀ (r : ℝ), 0 < r → r ≤ r₀ → MeasureTheory.Integrable (D r) (μ.prod ν)` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`vardim_class_factor_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_controlled_forward_identity_holds` | `h : BorelFeedback.VarDim.CtrlHyp P c f BorelFeedback.VarDim.unitScales` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_controlled_forward_identity_holds` | `hf : ∀ k < K, P.tr k = false` | Orientation, dependency or edge coverage is a program restriction.
`vardim_controlled_forward_identity_holds` | `ε > 0`; `D ≥ 1` | Unfolded index, event or domain condition; no local binder.
`vardim_controlled_forward_identity_holds` | `∀ n ∈ Set.univ ∩ BorelFeedback.VarDim.lattice D, Measurable (W n)` | Unfolded draw, event or measure-space condition; no local binder.
`vardim_controlled_forward_identity_holds` | `∀ n ∈ Set.univ ∩ BorelFeedback.VarDim.lattice D, MeasureTheory.Measure.map (W n) μ = Programs.matsLaw M (BorelFeedback.VarDim.Width n)` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`vardim_controlled_forward_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_controlled_forward_identity_holds` | `W : (n : VardimReal.Forward.PosProfile C) → Ω → BorelFeedback.VarDim.Draw M n`; `c : C` | Data or restricted index; not a standalone hypothesis.
`vardim_convention_i_directed_identity_holds` | `h : ∀ σ ∈ BorelFeedback.VarDim.sigmaBox P K R, BorelFeedback.VarDim.CompanionHyp P c f σ` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_convention_i_directed_identity_holds` | `∀ (m : Fin M), 0 < σ m` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_convention_i_directed_identity_holds` | `ε > 0`; `D ≥ 1` | Unfolded index, event or domain condition; no local binder.
`vardim_convention_i_directed_identity_holds` | `∀ n ∈ BorelFeedback.VarDim.directedBox (BorelFeedback.VarDim.conventionIEdges P K) R ∩ BorelFeedback.VarDim.lattice D, Measurable (W n)` | Unfolded draw, event or measure-space condition; no local binder.
`vardim_convention_i_directed_identity_holds` | `∀ n ∈ BorelFeedback.VarDim.directedBox (BorelFeedback.VarDim.conventionIEdges P K) R ∩ BorelFeedback.VarDim.lattice D, MeasureTheory.Measure.map (W n) μ = Programs.matsLaw M (BorelFeedback.VarDim.Width n)` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`vardim_convention_i_directed_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_convention_i_directed_identity_holds` | `W : (n : VardimReal.Forward.PosProfile C) → Ω → BorelFeedback.VarDim.Draw M n`; `n : VardimReal.Forward.PosProfile C` | Data or restricted index; not a standalone hypothesis.
`vardim_directed_feedback_identity_holds` | `hR : 1 ≤ R`; `∀ (e : BorelFeedback.VarDim.Edge C), 0 ≤ g e` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_directed_feedback_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_directed_moment_free_identity_holds` | `hR : 1 ≤ R` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_directed_moment_free_identity_holds` | `hE : P.steinEdges K ⊆ E` | Orientation, dependency or edge coverage is a program restriction.
`vardim_directed_moment_free_identity_holds` | `h : BorelFeedback.VarDim.MomentFreeRegular P K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_directed_moment_free_identity_holds` | `a ∈ Set.univ`; `b ∈ Set.univ`; `k ≤ K`; `k < K`; `P.pivot (P.edgeScales a) k = 0` | Unfolded index, event or domain condition; no local binder.
`vardim_directed_moment_free_identity_holds` | `Measurable Y` | Unfolded measurability requirement inside a rank or relation predicate.
`vardim_directed_moment_free_identity_holds` | `P : BorelFeedback.VarDim.Program C M 0` | Structure used in body; see fields above.
`vardim_directed_moment_free_identity_holds` | `c : C` | Data or restricted index; not a standalone hypothesis.
`vardim_directed_rankfree_identity_holds` | `h : ∀ g ∈ BorelFeedback.VarDim.gammaBox (P.allEdges K) R, BorelFeedback.VarDim.RankFreeHyp P (P.edgeScales g) K c f` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_directed_rankfree_identity_holds` | `ε > 0` | Unfolded index, event or domain condition; no local binder.
`vardim_directed_rankfree_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_directed_rankfree_identity_holds` | `c : C` | Data or restricted index; not a standalone hypothesis.
`vardim_dominating_rank_rigidity_identity_holds` | `h : ∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.RestrictedHyp P (P.balanced r) K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_dominating_rank_rigidity_identity_holds` | `hd : BorelFeedback.VarDim.DominatesLocally P A K R`; `hn : BorelFeedback.VarDim.FloorNonvanishing A R` | Rank event, dominance, nonvanishing or scale limit must be justified separately.
`vardim_dominating_rank_rigidity_identity_holds` | `a ∈ BorelFeedback.VarDim.ratioBox R`; `b ∈ BorelFeedback.VarDim.ratioBox R` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_dominating_rank_rigidity_identity_holds` | `k < K` | Unfolded index, event or domain condition; no local binder.
`vardim_dominating_rank_rigidity_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_dominating_rank_rigidity_identity_holds` | `A : (n : VardimReal.Forward.PosProfile C) → Set (BorelFeedback.VarDim.Draw M n)` | Data or restricted index; not a standalone hypothesis.
`vardim_exact_rank_identity_holds` | `BorelFeedback.VarDim.Valid P p (BorelFeedback.StagePolicy.hybrid ∅ b) K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_exact_rank_identity_holds` | `BorelFeedback.VarDim.ActiveLimits P v p F K` | Rank event, dominance, nonvanishing or scale limit must be justified separately.
`vardim_exact_rank_identity_holds` | `BorelFeedback.VarDim.LocalIdentity P p b c A`; `∀ (i : Fin r), Measurable (a i) ∧ ContinuousAt (a i) (P.pop p K).θ`; `LinearIndependent ℝ fun i => a i (P.pop p K).θ`; `Submodule.span ℝ (Set.range fun i => a i (P.pop p K).θ) = BorelFeedback.matrixKer (BorelFeedback.VarDim.popGramOf P c p Y)`; `∀ (i : Fin r), BorelFeedback.VarDim.LocalIdentity P p b c {x \| ∑ j, a i x.2 j * Y x j = 0}` | Additional local relation, continuity or kernel/rank condition.
`vardim_exact_rank_identity_holds` | `∀ (i : Fin d), P.osc p ∅ b (P.classTest c fun x => Y x i)` | Requires oscillation/envelope control for tests or integrands.
`vardim_exact_rank_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_exact_rank_identity_holds` | `F : Filter (VardimReal.Forward.PosProfile C)` | Data or restricted index; not a standalone hypothesis.
`vardim_feedback_box_identity_holds` | `hR : 1 ≤ R`; `∀ (j : ℕ), n j ∈ BorelFeedback.VarDim.widthBox R` ×3; `∃ s, Summable fun j => (↑(VardimReal.minDim ↑(n j)))⁻¹ ^ s` ×3 | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_feedback_box_identity_holds` | `h : ∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.ExactHyp P (P.balanced r) K c f` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_feedback_box_identity_holds` | `ε > 0` ×3; `1 ≤ r` ×2; `↑i < ↑(id j) c` ×2 | Unfolded index, event or domain condition; no local binder.
`vardim_feedback_box_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` ×3 | Coupling requires a particular Gaussian draw law, not just measurable draws.
`vardim_feedback_box_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j`; `∀ (j : VardimReal.Forward.PosProfile C), A j ≤ MeasurableSpace.pi` ×2; `MeasureTheory.IsProbabilityMeasure μ` ×2 | Unfolded draw, event or measure-space condition; no local binder.
`vardim_feedback_box_identity_holds` | `BorelFeedback.VarDim.TestBounded f`; `P.globalPoly K`; `BorelFeedback.VarDim.GlobalPoly f` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`vardim_feedback_box_identity_holds` | `∀ (j : ℕ), A j ≤ m` ×2 | Unfolded restriction on conditioning information or distinct sampled indices.
`vardim_feedback_box_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_feedback_box_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×3; `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` ×3; `n : VardimReal.Forward.PosProfile C`; `π : (b : C) → Equiv.Perm (Fin (↑n b))`; `j : VardimReal.Forward.PosProfile C` ×2; `A : (j : VardimReal.Forward.PosProfile C) → MeasurableSpace (BorelFeedback.VarDim.Draw M (id j))` ×2; `c : C` | Data or restricted index; not a standalone hypothesis.
`vardim_feedback_local_identity_holds` | `hρ : ∀ (b : C), 0 < ρ b`; `BorelFeedback.VarDim.RatioSchedule n w ρ` ×2; `Filter.Tendsto w Filter.atTop Filter.atTop`; `∃ s, Summable fun j => (w j)⁻¹ ^ s` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_feedback_local_identity_holds` | `h : BorelFeedback.VarDim.ExactHyp P (P.balanced ρ) K c f` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_feedback_local_identity_holds` | `ε > 0` ×4 | Unfolded index, event or domain condition; no local binder.
`vardim_feedback_local_identity_holds` | `Filter.Tendsto (fun j => (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) (BorelFeedback.VarDim.allDraws M (n j))ᶜ) Filter.atTop (nhds 0)`; `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j`; `∀ (s : ℕ), ∃ B, B ≠ ⊤ ∧ ∀ᶠ (j : ℕ) in Filter.atTop, (Programs.matsLaw M (BorelFeedback.VarDim.Width (n j))) (BorelFeedback.VarDim.allDraws M (n j))ᶜ ≤ B / ENNReal.ofReal (w j) ^ s` | Unfolded draw, event or measure-space condition; no local binder.
`vardim_feedback_local_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`vardim_feedback_local_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_feedback_local_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` ×2; `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Data or restricted index; not a standalone hypothesis.
`vardim_feedback_rank_box_identity_holds` | `hR : 1 ≤ R`; `a ∈ BorelFeedback.VarDim.ratioBox R`; `b ∈ BorelFeedback.VarDim.ratioBox R` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_feedback_rank_box_identity_holds` | `h : ∀ r ∈ BorelFeedback.VarDim.ratioBox R, BorelFeedback.VarDim.ConstantHyp P (P.balanced r) K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_feedback_rank_box_identity_holds` | `k ≤ K`; `k < K`; `P.pivot (P.balanced a) k = 0` | Unfolded index, event or domain condition; no local binder.
`vardim_feedback_rank_box_identity_holds` | `Measurable Y` ×3; `Measurable y`; `Measurable b` | Unfolded measurability requirement inside a rank or relation predicate.
`vardim_feedback_rank_box_identity_holds` | `δ > 0` ×2 | Unfolded tube radius condition; no local binder.
`vardim_feedback_rank_box_identity_holds` | `∃ N, MeasurableSet N ∧ (P.classLaw (P.balanced 1) K c) N = 0 ∧ ∀ u ∉ N, ∀ (t : BorelFeedback.Row L), (∃ r ∈ BorelFeedback.VarDim.ratioBox R, ‖t - (P.pop (P.balanced r) K).θ‖ ≤ δ) → y (u, t) = ∑ j, b t j * Y (u, t) j`; `(∀ (j : Fin q), Measurable (b j)) ∧ ∀ r ∈ BorelFeedback.VarDim.ratioBox R, ∀ (j : Fin q), ContinuousAt (b j) (P.pop (P.balanced r) K).θ`; `∀ r ∈ BorelFeedback.VarDim.ratioBox R, (∀ (i : Fin d), BorelFeedback.H1 (P.classLaw (P.balanced r) K c) (P.pop (P.balanced r) K).θ fun x => Y x i) ∧ Module.finrank ℝ ↥(BorelFeedback.matrixKer (BorelFeedback.VarDim.popGramOf P c (P.balanced r) Y)) = q ∧ LinearIndependent ℝ fun i => b i (P.pop (P.balanced r) K).θ`; `∃ N, MeasurableSet N ∧ (P.classLaw (P.balanced 1) K c) N = 0 ∧ ∀ u ∉ N, ∀ (t : BorelFeedback.Row L), (∃ r ∈ BorelFeedback.VarDim.ratioBox R, ‖t - (P.pop (P.balanced r) K).θ‖ ≤ δ) → ∀ (i : Fin q), ∑ a, b i t a * Y (u, t) a = 0` | Additional local relation, continuity or kernel/rank condition.
`vardim_feedback_rank_box_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_feedback_rank_box_identity_holds` | `c : C` | Data or restricted index; not a standalone hypothesis.
`vardim_feedback_ratio_modes_identity_holds` | `hρ : ∀ (b : C), 0 < ρ b`; `hn : BorelFeedback.VarDim.RatioSchedule n w ρ`; `hw : Filter.Tendsto w Filter.atTop Filter.atTop`; `∃ s, Summable fun j => (w j)⁻¹ ^ s` | Scale, width-box, ratio limit or summability condition not guaranteed by tracing.
`vardim_feedback_ratio_modes_identity_holds` | `h : BorelFeedback.VarDim.ExactHyp P (P.balanced ρ) K c f`; `BorelFeedback.VarDim.ConstantHyp P (P.balanced ρ) K` | Composite program assumptions include growth, regularity or zero-pivot constraints.
`vardim_feedback_ratio_modes_identity_holds` | `BorelFeedback.VarDim.TestBounded f`; `P.globalPoly K` ×2; `BorelFeedback.VarDim.GlobalPoly f`; `BorelFeedback.VarDim.TestBounded f ∨ P.globalPoly K ∧ BorelFeedback.VarDim.GlobalPoly f`; `Continuous g`; `∃ B, ∀ (x : ((b : C) → Fin (k b) → BorelFeedback.Row K) × BorelFeedback.Row L), \|g x\| ≤ B` | Generic moment, integrability, growth, continuity or Lipschitz restriction.
`vardim_feedback_ratio_modes_identity_holds` | `1 ≤ r` ×2; `↑i < ↑(n j) c` ×2; `ε > 0` ×2 | Unfolded index, event or domain condition; no local binder.
`vardim_feedback_ratio_modes_identity_holds` | `∀ (j : ℕ), A j ≤ MeasurableSpace.pi` ×2; `MeasureTheory.IsProbabilityMeasure μ` | Unfolded draw, event or measure-space condition; no local binder.
`vardim_feedback_ratio_modes_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Coupling requires a particular Gaussian draw law, not just measurable draws.
`vardim_feedback_ratio_modes_identity_holds` | `∀ (j : ℕ), A j ≤ m`; `∀ᶠ (j : ℕ) in Filter.atTop, ∀ (b : C), Function.Injective (idx j b)` | Unfolded restriction on conditioning information or distinct sampled indices.
`vardim_feedback_ratio_modes_identity_holds` | `P : BorelFeedback.VarDim.Program C M L` | Structure used in body; see fields above.
`vardim_feedback_ratio_modes_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C`; `n : VardimReal.Forward.PosProfile C`; `π : (b : C) → Equiv.Perm (Fin (↑n b))`; `A : (j : ℕ) → MeasurableSpace (BorelFeedback.VarDim.Draw M (n j))` ×2; `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)`; `c : C` | Data or restricted index; not a standalone hypothesis.
