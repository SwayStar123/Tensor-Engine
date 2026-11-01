/- The executed networks of the MLP claims, from iid N(0, 1) initial weights (`netLawD 2`), converge almost surely at rate
   n⁻² (`netsor_mlp_t_steps_executed_as`, `netsor_mlp_tanh_logistic_as`). The network read from distinct Gaussian blocks
   of the program's array has exactly the law `netLawD 2` (`matsLaw_map_blockNetworkD`), so every bad event of the
   executed output has under `netLawD 2` the probability it has for the program's arrays, which is that of the program
   moment (`tState_out`, `net_out_after`): the rates of `netsor_mlp_t_steps_rate` / `netsor_mlp_sgd_step_rate` transfer,
   and complete convergence gives a.s. under any coupling of iid networks (`ae_all_tendsto_of_invSq`). -/
import TensorEngine.Proofs.ProgramsAS.Cor

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (matsLaw stdPi blk Idx)
open Programs.GenX (netOut Lip sgdRun netLawD blockNetworkD blkI replaceSecond gaussianColumn tState tK tG tRw tMat tTr
  tPhi tPsi outIdx momF tState_out idx_lt_tK bsz three_lt_tK tState_eq_sgdRun tG_zero_eq_gaussianColumn
  tG_one_eq_gaussianColumn sgdRun_out_replace_second measurable_sgdRun matsLaw_map_blockNetworkD
  measurable_blockNetworkD)

section Network

variable {act dact dl : ℝ → ℝ} {η : ℝ}

lemma measurable_run_out (ha : Measurable act) (hd : Measurable dact) (hl : Measurable dl) {n : ℕ} (t : ℕ)
    (x : Fin 2 → ℝ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 x := by
  have hs := measurable_sgdRun act dact dl ha hd hl η (n := n) t
  unfold netOut Programs.GenX.netH2 Programs.GenX.netH1
  simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- An event of the network weights has under `netLawD` the probability of its preimage under the read-off of the
    network from distinct blocks of the program's array. -/
lemma netLawD_apply_blocks {M n d : ℕ} {w₀ wv : Fin M} {wU : Fin d → Fin M} (hU : Function.Injective wU)
    (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv) (h0v : w₀ ≠ wv) {E : Set _} (hE : MeasurableSet E) :
    netLawD d n E = matsLaw M n {Ws | blockNetworkD Ws w₀ wv wU ∈ E} := by
  rw [← matsLaw_map_blockNetworkD hU h0 hv h0v, Measure.map_apply (measurable_blockNetworkD w₀ wv wU) hE]
  rfl

end Network

section TSteps

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

/-- The bad events of the executed output after t steps have under `netLawD 2` the probabilities they have for the
    program's arrays `tState` (U's second column is never read at x0). -/
lemma netLawD_run_bad (ha : Measurable act) (hd : Measurable dact) (hl : Measurable dl) (c ε : ℝ) (n t : ℕ) :
    netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1
        (sgdRun act dact dl η θ t).2.2 ![1, 0] - c|}
      = matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act (tState act dact dl η T Ws t).2.1
        (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0] - c|} := by
  have hM := three_lt_tK T
  have hG := measurable_run_out (η := η) ha hd hl (n := n) t ![1, 0]
  rw [netLawD_apply_blocks (w₀ := blkI hM 0) (wv := blkI hM 2) (wU := ![blkI hM 1, blkI hM 3])
    (fun a b h => ?_) (fun j => ?_) (fun j => ?_) (by simp [blkI, Fin.ext_iff])
    (measurableSet_le measurable_const (hG.sub_const c).abs)]
  · congr 1
    ext Ws
    have h0 : (fun i => tRw act dact dl η T Ws i 0) = gaussianColumn Ws (blkI hM 1) :=
      tG_zero_eq_gaussianColumn act dact dl η T n Ws
    have h1 : (fun i => tRw act dact dl η T Ws i 1) = gaussianColumn Ws (blkI hM 2) :=
      tG_one_eq_gaussianColumn act dact dl η T n Ws
    have hB : blockNetworkD Ws (blkI hM 0) (blkI hM 2) ![blkI hM 1, blkI hM 3] =
        (replaceSecond (fun i => ![tRw act dact dl η T Ws i 0, 0]) (gaussianColumn Ws (blkI hM 3)),
          blk Ws 0, fun i => tRw act dact dl η T Ws i 1) := by
      refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl (by rw [h1]; rfl))
      fin_cases j <;> simp [blockNetworkD, replaceSecond, congrFun h0 i]
    have hr := sgdRun_out_replace_second act dact dl η (blk Ws 0) (fun i => ![tRw act dact dl η T Ws i 0, 0])
      (fun i => tRw act dact dl η T Ws i 1) (gaussianColumn Ws (blkI hM 3)) t
    simp only [Set.mem_ofPred_eq, hB]
    dsimp only at hr
    rw [hr, tState_eq_sgdRun]
  · fin_cases a <;> fin_cases b <;> simp [blkI, Fin.ext_iff] at h ⊢
  · fin_cases j <;> simp [blkI, Fin.ext_iff]
  · fin_cases j <;> simp [blkI, Fin.ext_iff]

/-- The O(n⁻²) bad events of the program moments f_t transfer to the executed outputs under `netLawD 2`. -/
lemma executed_invSq (ha : Lip act) (hd : Lip dact) (hl : Lip dl) {c : ℕ → ℝ}
    (h : ∀ t ≤ T, ∀ ε > 0, InvSqRate fun n => matsLaw (tK T + 1) n
      {Ws | ε ≤ |momF (tPsi act dact dl η T) (tG act dact dl η T Ws) (outIdx T t) - c t|}) :
    ∀ t ≤ T, ∀ ε > 0, InvSqRate fun n => netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - c t|} := by
  intro t ht ε hε
  obtain ⟨C, hC, hb⟩ := h t ht ε hε
  refine ⟨C, hC, fun n hn => ?_⟩
  beta_reduce
  rw [netLawD_run_bad (T := T) (η := η) ha.continuous.measurable hd.continuous.measurable hl.continuous.measurable]
  convert hb n hn using 3
  ext Ws
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) ht).1]

/-- The O(n⁻²) bad events of the program moments f_t give the executed outputs under `netLawD 2` at rate n⁻² and almost
    surely under every coupling of the networks. -/
lemma executed_as (ha : Lip act) (hd : Lip dact) (hl : Lip dl) {c : ℕ → ℝ}
    (h : ∀ t ≤ T, ∀ ε > 0, InvSqRate fun n => matsLaw (tK T + 1) n
      {Ws | ε ≤ |momF (tPsi act dact dl η T) (tG act dact dl η T Ws) (outIdx T t) - c t|}) :
    (∀ t ≤ T, ∀ ε > 0, InvSqRate fun n => netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - c t|}) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
      (Θ : ∀ n, Ω → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
      (∀ n, Measurable (Θ n)) → (∀ n, P.map (Θ n) = netLawD 2 n) →
      ∀ᵐ ω ∂P, ∀ t ≤ T, Tendsto (fun n => netOut act (sgdRun act dact dl η (Θ n ω) t).2.1
        (sgdRun act dact dl η (Θ n ω) t).1 (sgdRun act dact dl η (Θ n ω) t).2.2 ![1, 0]) atTop (𝓝 (c t)) := by
  have h1 := executed_invSq ha hd hl (T := T) (η := η) h
  exact ⟨h1, fun P Θ hΘ hlaw => ae_all_tendsto_of_invSq (K := T) (μ := fun n => netLawD 2 n)
    (X := fun t n θ => netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1
      (sgdRun act dact dl η θ t).2.2 ![1, 0]) h1 P Θ hΘ hlaw⟩

/-- **The executed network from iid weights along T μP SGD steps: rate n⁻², and almost surely under every coupling of
    the widths.** -/
theorem netsor_mlp_t_steps_executed_as : TensorEngine.netsor_mlp_t_steps_executed_as_identity := by
  intro act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd
  have hrate := (netsor_mlp_t_steps_rate.{0} act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd).2.1
  exact executed_as ha hd hl (T := T) (η := η)
    fun t ht => hrate (outIdx T t) (idx_lt_tK T (by unfold bsz; omega) ht).le

end TSteps

section Step

variable {act dact dl : ℝ → ℝ} {η : ℝ}

open Programs.GenX (mlpG mlpNetU mlpNetV mlpMat mlpTr mlpPhi mlpPsi dlogistic lip_tanh lip_dtanh lip_dlogistic
  tanh_ne_zero_somewhere dtanh_ne_zero_somewhere dlogistic_zero net_out_after gvarsT_col xin_xM_gvarsT xM)

/-- The first three G-vars of the one-step program are the Gaussian columns of blocks 0, 1, 2. -/
lemma mlpG_col_lt_three (act dact dl : ℝ → ℝ) (ρ s η : ℝ) {n : ℕ} (Ws : Idx 5 n → ℝ) (k : Fin 3) (i : Fin n) :
    mlpG act dact dl ρ s η Ws i ⟨k, by omega⟩ = gaussianColumn Ws ⟨k, by omega⟩ i := by
  have h := gvarsT_col mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) Ws
    (show (k : ℕ) < 7 by omega) i
  have hm : mlpMat k = ⟨k, by omega⟩ := by
    fin_cases k <;> rfl
  have ht : mlpTr k = false := by
    fin_cases k <;> rfl
  rw [hm, ht] at h
  simp only [Bool.false_eq_true, ↓reduceIte] at h
  refine h.trans ?_
  unfold gaussianColumn
  congr 1
  funext j
  rw [xin_xM_gvarsT mlpMat mlpTr Ws _ _ _ (show (k : ℕ) ≤ 7 by omega)]
  fin_cases k <;> simp [mlpPhi]

/-- The network read from blocks 0, 1, 2, 3 is the program's G-vars g0, g1, g2 and its matrix W. -/
lemma blockNetworkD_eq_mlpG (act dact dl : ℝ → ℝ) (ρ s η : ℝ) {n : ℕ} (Ws : Idx 5 n → ℝ) :
    blockNetworkD Ws 3 2 ![0, 1] = (mlpNetU (mlpG act dact dl ρ s η Ws), blk Ws 3,
      mlpNetV (mlpG act dact dl ρ s η Ws)) := by
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl (funext fun i => ?_))
  · fin_cases j
    · exact (mlpG_col_lt_three act dact dl ρ s η Ws 0 i).symm
    · exact (mlpG_col_lt_three act dact dl ρ s η Ws 1 i).symm
  · exact (mlpG_col_lt_three act dact dl ρ s η Ws 2 i).symm

/-- The O(n⁻²) bad events of the program moment m_7 transfer to the executed output after one step under `netLawD 2`,
    at any test input x̄ = (ρ, s). -/
lemma step_invSq (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (ρ s η : ℝ) {c : ℝ}
    (h : ∀ ε > 0, InvSqRate fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
      (mlpG act dact dl ρ s η Ws) 7 - c|}) :
    ∀ ε > 0, InvSqRate fun n => netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ 1).2.1
      (sgdRun act dact dl η θ 1).1 (sgdRun act dact dl η θ 1).2.2 ![ρ, s] - c|} := by
  intro ε hε
  obtain ⟨C, hC, hb⟩ := h ε hε
  refine ⟨C, hC, fun n hn => ?_⟩
  beta_reduce
  have hG := measurable_run_out (η := η) ha.continuous.measurable hd.continuous.measurable
    hl.continuous.measurable (n := n) 1 ![ρ, s]
  rw [netLawD_apply_blocks (w₀ := (3 : Fin 5)) (wv := (2 : Fin 5)) (wU := ![(0 : Fin 5), 1]) (by decide) (by decide)
    (by decide) (by decide) (measurableSet_le measurable_const (hG.sub_const c).abs)]
  convert hb n hn using 3
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [blockNetworkD_eq_mlpG act dact dl ρ s η Ws, ← net_out_after]
  rfl

/-- The O(n⁻²) bad events of the program moment m_7 give the executed output after one step under `netLawD 2` at rate
    n⁻² and almost surely under every coupling of the networks. -/
lemma step_as (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (ρ s η : ℝ) {c : ℝ}
    (h : ∀ ε > 0, InvSqRate fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
      (mlpG act dact dl ρ s η Ws) 7 - c|}) :
    (∀ ε > 0, InvSqRate fun n => netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ 1).2.1
      (sgdRun act dact dl η θ 1).1 (sgdRun act dact dl η θ 1).2.2 ![ρ, s] - c|}) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
      (Θ : ∀ n, Ω → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
      (∀ n, Measurable (Θ n)) → (∀ n, P.map (Θ n) = netLawD 2 n) →
      ∀ᵐ ω ∂P, Tendsto (fun n => netOut act (sgdRun act dact dl η (Θ n ω) 1).2.1
        (sgdRun act dact dl η (Θ n ω) 1).1 (sgdRun act dact dl η (Θ n ω) 1).2.2 ![ρ, s]) atTop (𝓝 c) := by
  have h1 := step_invSq ha hd hl ρ s η h
  exact ⟨h1, fun P Θ hΘ hlaw => ae_tendsto_of_invSq (μ := fun n => netLawD 2 n)
    (X := fun n θ => netOut act (sgdRun act dact dl η θ 1).2.1 (sgdRun act dact dl η θ 1).1
      (sgdRun act dact dl η θ 1).2.2 ![ρ, s]) h1 P Θ hΘ hlaw⟩

/-- **The executed tanh / logistic-loss network from iid weights after one μP SGD step: rate n⁻², and almost surely
    under every coupling of the widths.** -/
theorem netsor_mlp_tanh_logistic_as : TensorEngine.netsor_mlp_tanh_logistic_as_identity := by
  intro ρ s η
  exact step_as lip_tanh lip_dtanh lip_dlogistic ρ s η
    ((netsor_mlp_sgd_step_rate.{0} Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η lip_tanh
      lip_dtanh lip_dlogistic tanh_ne_zero_somewhere dtanh_ne_zero_somewhere dlogistic_zero).2.1 7 le_rfl)

end Step

end TensorEngine.ProgramsAS
