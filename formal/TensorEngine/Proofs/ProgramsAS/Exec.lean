/- The executed networks of the MLP claims converge almost surely at rate n⁻² (`netsor_mlp_t_steps_executed_as`,
   `netsor_mlp_tanh_logistic_as`). The executed output is the program moment at every width (`tState_out`,
   `net_out_after`), so its bad events have the probabilities of `netsor_mlp_t_steps_rate` / `netsor_mlp_sgd_step_rate`;
   they are closed sets of the initial weights (the SGD step is continuous), which carry the pushforward of `matsLaw`,
   so a coupling of the network's own weights Θₙ with that law gives a.s. convergence by `ae_all_tendsto_of_invSq`. -/
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.ProgramsAS.Cor

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (matsLaw stdPi blk Idx)
open Programs.GenX (netOut Lip netStepU netStepW netStepV tState tPhi tPsi tK outIdx tG tRw tState_out idx_lt_tK bsz
  jointPL_tPhi jointPL_tPsi jointPL_mlpPhi jointPL_mlpPsi meas_xM measurable_gvarsTM tMat tTr)

section Step

variable {act dact dl : ℝ → ℝ} {η : ℝ} {n : ℕ}

/-- The weights (U, W, v) of the executed network. -/
abbrev NetWeights (n : ℕ) : Type := (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- One executed μP SGD step on the training input x0 = (1, 0). -/
def netStep (act dact dl : ℝ → ℝ) (η : ℝ) (st : NetWeights n) : NetWeights n :=
  (netStepU act dact dl η st.2.1 st.1 st.2.2 ![1, 0], netStepW act dact dl η st.2.1 st.1 st.2.2 ![1, 0],
    netStepV act dl η st.2.1 st.1 st.2.2 ![1, 0])

lemma continuous_netOut (ha : Continuous act) (x : Fin 2 → ℝ) :
    Continuous fun st : NetWeights n => netOut act st.2.1 st.1 st.2.2 x := by
  simp only [netOut, Programs.GenX.netH2, Programs.GenX.netH1, Ops.linear_apply]
  fun_prop

lemma continuous_netStep (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl) :
    Continuous (netStep (n := n) act dact dl η) := by
  have hO := fun x => continuous_netOut (n := n) ha x
  refine Continuous.prodMk ?_ (Continuous.prodMk ?_ ?_)
  · refine continuous_pi fun i => continuous_pi fun j => ?_
    simp only [netStepU, Programs.GenX.netGradU, Programs.GenX.netDx1, Programs.GenX.netDelta2,
      Programs.GenX.netH1, Programs.GenX.netH2, netOut, Ops.linear_apply, Ops.linearT_apply]
    fun_prop
  · refine continuous_pi fun i => continuous_pi fun j => ?_
    simp only [netStepW, Programs.GenX.netGradW, Programs.GenX.netDelta2, Programs.GenX.netH1, Programs.GenX.netH2,
      netOut, Ops.linear_apply]
    fun_prop
  · refine continuous_pi fun i => ?_
    simp only [netStepV, Programs.GenX.netGradV, Programs.GenX.netH1, Programs.GenX.netH2, netOut, Ops.linear_apply]
    fun_prop

end Step

section TSteps

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

/-- The program's arrays after t executed steps are the step map iterated t times from the initial arrays. -/
lemma tState_iterate {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    tState act dact dl η T Ws t = (netStep act dact dl η)^[t] (tState act dact dl η T Ws 0) := by
  induction t with
  | zero => rfl
  | succ t ih => rw [Function.iterate_succ_apply', ← ih]; rfl

lemma measurable_eg_row {n m : ℕ} (i : Fin n) (s : ℕ) : Measurable fun G : Fin n → Fin m → ℝ => Programs.eg (G i) s := by
  unfold Programs.eg
  by_cases hs : s < m
  · simp only [hs, ↓reduceDIte]
    exact (measurable_pi_apply _).comp (measurable_pi_apply i)
  · simp only [hs, ↓reduceDIte]
    exact measurable_const

lemma measurable_tState0 (ha : Lip act) (hd : Lip dact) (hl : Lip dl) {n : ℕ} :
    Measurable fun Ws : Idx (tK T + 1) n → ℝ => tState act dact dl η T Ws 0 := by
  have hX := meas_xM (fun _ => 1) (jointPL_tPhi (η := η) (T := T) ha hd hl) (jointPL_tPsi (η := η) (T := T) ha hd hl)
  have hG := measurable_gvarsTM (tMat T) (tTr T) (fun _ => 1) hX (n := n) (tK T)
  refine Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    (Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply _)
      (measurable_pi_iff.2 fun i => (measurable_eg_row i 1).comp hG))
  fin_cases j
  · exact (measurable_eg_row i 0).comp hG
  · exact measurable_const

/-- **The executed network along T μP SGD steps, rate n⁻² and almost surely under every coupling of its initial weights**
    (the statement of `netsor_mlp_t_steps_executed_as_identity`). -/
theorem netsor_mlp_t_steps_executed_as :
  ∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
    Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → η ≠ 0 → Function.Injective act →
    (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) → (∃ B, ∀ x, |act x| ≤ B) →
    (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.netOut act (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
          (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
        - ∫ ξ, (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t) (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t))|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
        (Θ : ∀ n, Ω → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
      (∀ n, Measurable (Θ n)) → (∀ n, P.map (Θ n) = (Programs.matsLaw (Programs.GenX.tK T + 1) n).map
        (fun Ws => Programs.GenX.tState act dact dl η T Ws 0)) →
      ∀ᵐ ω ∂P, ∀ t ≤ T, Filter.Tendsto
        (fun n =>
          let S := (fun st : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
            (Programs.GenX.netStepU act dact dl η st.2.1 st.1 st.2.2 ![1, 0],
              Programs.GenX.netStepW act dact dl η st.2.1 st.1 st.2.2 ![1, 0],
              Programs.GenX.netStepV act dl η st.2.1 st.1 st.2.2 ![1, 0]))^[t] (Θ n ω)
          Programs.GenX.netOut act S.2.1 S.1 S.2.2 ![1, 0]) Filter.atTop
        (nhds (∫ ξ, (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t) (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t))))) := by
  intro act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd
  have hrate := (netsor_mlp_t_steps_rate.{0} act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd).2.1
  have h1 : ∀ t ≤ T, ∀ ε > 0, InvSqRate fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
      (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi act dact dl η T (outIdx T t)
          (fun c : Fin (outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1)
            (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
          (Programs.GenX.zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
            (Programs.GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)
              (tK T) (outIdx T t)) ξ)
        ∂(stdPi (outIdx T t))|} := by
    intro t ht ε hε
    obtain ⟨C, hC, h⟩ := hrate (outIdx T t) (idx_lt_tK T (by unfold bsz; omega) ht).le ε hε
    refine ⟨C, hC, fun n hn => ?_⟩
    convert h n hn using 2
    ext Ws
    simp only [Set.mem_ofPred_eq]
    rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) ht).1]
  refine ⟨fun t ht ε hε => h1 t ht ε hε, fun P Θ hΘ hlaw => ?_⟩
  have hm0 : ∀ n, Measurable fun Ws : Idx (tK T + 1) n → ℝ => tState act dact dl η T Ws 0 :=
    fun n => measurable_tState0 (η := η) (T := T) ha hd hl
  have hca := ha.continuous
  have hcd := hd.continuous
  have hcl := hl.continuous
  refine ae_all_tendsto_of_invSq (K := T)
    (μ := fun n => (matsLaw (tK T + 1) n).map fun Ws => tState act dact dl η T Ws 0)
    (X := fun t n st => netOut act ((netStep act dact dl η)^[t] st).2.1 ((netStep act dact dl η)^[t] st).1
      ((netStep act dact dl η)^[t] st).2.2 ![1, 0]) ?_ P Θ hΘ hlaw
  intro t ht ε hε
  convert h1 t ht ε hε using 3 with n
  refine (Measure.map_apply (hm0 n) ?_).trans ?_
  · exact measurableSet_le measurable_const
      ((((continuous_netOut hca _).comp ((continuous_netStep hca hcd hcl).iterate t)).measurable.sub_const _).abs)
  · congr 1
    ext Ws
    simp only [Set.mem_preimage, Set.mem_ofPred_eq]
    rw [tState_iterate (act := act) (dact := dact) (dl := dl) (η := η) Ws t]

end TSteps
section Tanh

open Programs.GenX (mlpG mlpNetU mlpNetV mlpMat mlpTr mlpPhi mlpPsi dlogistic lip_tanh lip_dtanh lip_dlogistic
  tanh_ne_zero_somewhere dtanh_ne_zero_somewhere dlogistic_zero net_out_after)

lemma measurable_mlpInit (ρ s η : ℝ) (ha : Lip Real.tanh) (hd : Lip fun y => 1 - Real.tanh y ^ 2) (hl : Lip dlogistic)
    {n : ℕ} : Measurable fun Ws : Idx 5 n → ℝ => (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws),
      blk Ws 3, mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) := by
  have hX := meas_xM (fun _ => 1) (jointPL_mlpPhi ρ s η ha hd hl) (jointPL_mlpPsi ρ s η ha hd hl)
  have hG : Measurable (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η (n := n)) :=
    measurable_gvarsTM mlpMat mlpTr (fun _ => 1) hX 7
  refine Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    (Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply _)
      (measurable_pi_iff.2 fun i => ?_))
  · fin_cases j
    · exact ((measurable_pi_apply 0).comp ((measurable_pi_apply i).comp hG) :)
    · exact ((measurable_pi_apply 1).comp ((measurable_pi_apply i).comp hG) :)
  · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp hG)

/-- **The executed tanh / logistic-loss network after one μP SGD step, rate n⁻² and almost surely under every
    coupling of its initial weights** (the statement of `netsor_mlp_tanh_logistic_as_identity`). -/
theorem netsor_mlp_tanh_logistic_as :
  ∀ (ρ s η : ℝ),
    (∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw 5 n {Ws | ε ≤ |Programs.GenX.netOut Real.tanh
          (Programs.GenX.netStepW Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η (Programs.blk Ws 3) (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
            (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws)) ![1, 0])
          (Programs.GenX.netStepU Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η (Programs.blk Ws 3) (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
            (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws)) ![1, 0])
          (Programs.GenX.netStepV Real.tanh Programs.GenX.dlogistic η (Programs.blk Ws 3) (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
            (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws)) ![1, 0]) ![ρ, s]
        - ∫ ξ, (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7
          (fun c : Fin 7 => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) 4 c c)
          (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
        (Θ : ∀ n, Ω → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
      (∀ n, Measurable (Θ n)) → (∀ n, P.map (Θ n) = (Programs.matsLaw 5 n).map
        (fun Ws => (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws), Programs.blk Ws 3,
          Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws)))) →
      ∀ᵐ ω ∂P, Filter.Tendsto
        (fun n =>
          let S := Θ n ω
          Programs.GenX.netOut Real.tanh
            (Programs.GenX.netStepW Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η S.2.1 S.1 S.2.2 ![1, 0])
            (Programs.GenX.netStepU Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η S.2.1 S.1 S.2.2 ![1, 0])
            (Programs.GenX.netStepV Real.tanh Programs.GenX.dlogistic η S.2.1 S.1 S.2.2 ![1, 0]) ![ρ, s]) Filter.atTop
        (nhds (∫ ξ, (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7
          (fun c : Fin 7 => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) 4 c c)
          (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)))) := by
  intro ρ s η
  have hrate := (netsor_mlp_sgd_step_rate.{0} Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η lip_tanh
    lip_dtanh lip_dlogistic tanh_ne_zero_somewhere dtanh_ne_zero_somewhere dlogistic_zero).2.1 7 le_rfl
  have h1 : ∀ ε > 0, InvSqRate fun n => matsLaw 5 n {Ws | ε ≤ |netOut Real.tanh
      (netStepW Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η (blk Ws 3)
        (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
        (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0])
      (netStepU Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η (blk Ws 3)
        (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
        (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0])
      (netStepV Real.tanh dlogistic η (blk Ws 3)
        (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
        (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0]) ![ρ, s]
      - ∫ ξ, mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η 7
          (fun c : Fin 7 => Programs.GenX.pg (Programs.GenX.thetaStarG mlpMat mlpTr (fun _ => 1)
            (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η)
            (mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η) 7 7) 4 c c)
          (Programs.GenX.zG mlpMat mlpTr (fun _ => 1) (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η)
            7 (Programs.GenX.thetaStarG mlpMat mlpTr (fun _ => 1)
              (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η)
              (mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η) 7 7) ξ)
        ∂(stdPi 7)|} := by
    intro ε hε
    obtain ⟨C, hC, h⟩ := hrate ε hε
    refine ⟨C, hC, fun n hn => ?_⟩
    convert h n hn using 2
    ext Ws
    simp only [Set.mem_ofPred_eq]
    rw [net_out_after]
    rfl
  refine ⟨fun ε hε => h1 ε hε, fun P Θ hΘ hlaw => ?_⟩
  have hm0 : ∀ n, Measurable fun Ws : Idx 5 n → ℝ => (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws),
      blk Ws 3, mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) :=
    fun n => measurable_mlpInit ρ s η lip_tanh lip_dtanh lip_dlogistic
  have hca := lip_tanh.continuous
  have hcd := lip_dtanh.continuous
  have hcl := lip_dlogistic.continuous
  refine ae_tendsto_of_invSq
    (μ := fun n => (matsLaw 5 n).map fun Ws => (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws),
      blk Ws 3, mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)))
    (X := fun n st => netOut Real.tanh (netStep Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η st).2.1
      (netStep Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η st).1
      (netStep Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η st).2.2 ![ρ, s]) ?_ P Θ hΘ hlaw
  intro ε hε
  convert h1 ε hε using 3 with n
  refine (Measure.map_apply (hm0 n) ?_).trans rfl
  exact measurableSet_le measurable_const
    ((((continuous_netOut hca _).comp (continuous_netStep hca hcd hcl)).measurable.sub_const _).abs)

end Tanh

end TensorEngine.ProgramsAS
