/- A freshness witness for the first B ≥ 2, T ≥ 2 case: B = 2 orthogonal inputs e₀, e₁ (d = 2, E = 0), T = 2, relu,
   ℓ' ≡ 1, η = 1 (`wit2Cfg`: `witCfg` with two steps and orthogonal inputs).

   One Gaussian coordinate gives each pivot (`fwd_pivot_coord`, `bwd_pivot_coord`). The forward pivot of a step-1
   sub-step moves along the transposed coordinate of the step-0 sub-step with the same input; the other step-0
   sub-step and the other step-1 forward use are orthogonal to it and do not read that coordinate (`h1F_shift`,
   `sg_fwd_update_orth`). P(v_2 ≠ 0) uses the forward coordinate of sub-step 1 in place of the readout column. -/
import TensorEngine.Proofs.BatchLimit.ReluWitness

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

/-- **The B = 2, T = 2 witness configuration.** Two orthogonal training inputs e₀, e₁, no evaluation input, two steps,
    relu, ℓ' ≡ 1, η = 1. -/
def wit2Cfg : Cfg := { witCfg with T := 2, X := fun b j => if b = j then 1 else 0 }

/-! ### Indices and the first layer -/

section Idx

lemma wit2_act : wit2Cfg.act = Ops.relu := wit_act

lemma wit2_dact : wit2Cfg.dact = heav := wit_dact

lemma wit2_lip (b : ℕ) : Lip (wit2Cfg.dl b) := wit_lip b

lemma wit2_dl (b : ℕ) (f : ℝ) : wit2Cfg.dl b f ≠ 0 := wit_dl b f

lemma wit2_eta : wit2Cfg.η ≠ 0 := wit_eta

lemma wit2_ex_lt (s : ℕ) : wit2Cfg.ex s < wit2Cfg.B := wit_ex_lt s

lemma wit2_cut (s : ℕ) : wit2Cfg.cut s = 2 * (s / 2) := rfl

lemma wit2_gram_one {r s : ℕ} (h : r % 2 = s % 2) : wit2Cfg.gram (wit2Cfg.ex r) (wit2Cfg.ex s) = 1 := by
  show (∑ j : Fin 2, (if r % 2 = (j : ℕ) then (1 : ℝ) else 0) * (if s % 2 = (j : ℕ) then 1 else 0)) = 1
  rw [Fin.sum_univ_two, ← h]
  rcases Nat.mod_two_eq_zero_or_one r with h' | h' <;> simp [h']

lemma wit2_gram_ne {r s : ℕ} (h : r % 2 = s % 2) : wit2Cfg.gram (wit2Cfg.ex r) (wit2Cfg.ex s) ≠ 0 := by
  rw [wit2_gram_one h]
  exact one_ne_zero

lemma wit2_gram_zero {r s : ℕ} (h : r % 2 ≠ s % 2) : wit2Cfg.gram (wit2Cfg.ex r) (wit2Cfg.ex s) = 0 := by
  show (∑ j : Fin 2, (if r % 2 = (j : ℕ) then (1 : ℝ) else 0) * (if s % 2 = (j : ℕ) then 1 else 0)) = 0
  rw [Fin.sum_univ_two]
  rcases Nat.mod_two_eq_zero_or_one r with h' | h' <;> rcases Nat.mod_two_eq_zero_or_one s with h'' | h'' <;>
    simp_all

/-- In the first step h1_s is the Gaussian coordinate s. -/
lemma wit2_h1_first {s a : ℕ} (hs : s < 2) (ha : 2 < a) (ξ : Fin a → ℝ) (m : ℕ → ℝ) :
    wit2Cfg.h1F (eg (wit2Cfg.zE a ξ)) m s = ξ ⟨s, hs.trans ha⟩ := by
  rw [wit2Cfg.h1F_first hs, show wit2Cfg.ex s = s from Nat.mod_eq_of_lt hs]
  show (∑ j : Fin 2, (if s = (j : ℕ) then (1 : ℝ) else 0) * eg (wit2Cfg.zE a ξ) j) = _
  rw [Fin.sum_univ_two]
  interval_cases s
  · simp [wit2Cfg.eg_zE_col (show 0 ≤ wit2Cfg.d by decide) (by omega) ξ]
  · simp [wit2Cfg.eg_zE_col (show 1 ≤ wit2Cfg.d by decide) (by omega) ξ]

/-- In the second step v_s is the readout column minus the relu of the second layer of step 0. -/
lemma wit2_vF {s : ℕ} (hs : wit2Cfg.cut s = 2) (u m : ℕ → ℝ) :
    wit2Cfg.vF u m s = u wit2Cfg.d - 1 / 2 * (Ops.relu (u (wit2Cfg.fIdx 0)) + Ops.relu (u (wit2Cfg.fIdx 1))) := by
  have hh : ∀ q, wit2Cfg.cut q = 0 → wit2Cfg.h2F u m q = u (wit2Cfg.fIdx q) := fun q hq => by
    rw [Cfg.h2F_range, hq]
    simp
  have hB : ((wit2Cfg.B : ℕ) : ℝ) = 2 := by
    show ((2 : ℕ) : ℝ) = 2
    norm_num
  rw [Cfg.vF_range, hs, Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_zero, hh 0 rfl, hh 1 rfl,
    wit2Cfg.wt_of_lt (wit2_ex_lt 0), wit2Cfg.wt_of_lt (wit2_ex_lt 1), hB]
  show u wit2Cfg.d - 1 * (0 + 1 / 2 * (1 * Ops.relu (u (wit2Cfg.fIdx 0))) + 1 / 2 * (1 * Ops.relu (u (wit2Cfg.fIdx 1)))) = _
  ring

end Idx

/-! ### Positive-measure events -/

section Pos

lemma wit2_pos_h1_first {s a : ℕ} (hs : s < 2) (ha : 2 < a) :
    stdPi a {ξ | 0 < wit2Cfg.h1F (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) s} ≠ 0 := by
  set j : Fin a := ⟨s, hs.trans ha⟩ with hj
  refine stdPi_pos_of_sections j (A := Set.univ)
    (measurableSet_lt measurable_const (wit2Cfg.measurable_h1_lpt wit2_act wit2_dact wit2_lip a s)) MeasurableSet.univ
    (fun _ _ => by simp) (by simp) fun ξ _ => ?_
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < wit2Cfg.h1F (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) s}}
      = {x : ℝ | 0 < 1 * x + 0} := by
    ext x
    simp only [Set.mem_ofPred_eq]
    rw [wit2_h1_first hs ha, show (⟨s, hs.trans ha⟩ : Fin a) = j from rfl, Function.update_self]
    constructor <;> intro h <;> linarith
  rw [e]
  exact volume_affine_pos_ne one_ne_zero

end Pos

/-! ### The pivots -/

section Pivots

lemma wit2_piv_f0 : wit2Cfg.cholL (wit2Cfg.fIdx 0) (wit2Cfg.fIdx 0) ≠ 0 := by
  have hlt : 0 < wit2Cfg.fIdx 0 := by decide
  have h2 : 2 < wit2Cfg.fIdx 0 := by decide
  refine wit2Cfg.fwd_pivot_of_dir wit2_act wit2_dact wit2_lip (by decide) (fun r hr => absurd hr (Nat.not_lt_zero _))
    (Cfg.single_ne_zero (⟨0, hlt⟩ : Fin (wit2Cfg.fIdx 0))) MeasurableSet.univ (fun _ _ => by simp) (by simp)
    (fun ξ _ x r hr => absurd hr (Nat.not_lt_zero _)) fun ξ _ => ⟨1, ξ ⟨0, hlt⟩, one_ne_zero, fun x => ?_⟩
  rw [Cfg.add_smul_single, wit2Cfg.inp_fwd_eq wit2_act wit2_dact (by decide) le_rfl, wit2_h1_first (by decide) h2,
    Function.update_self]
  simp only [Ops.relu_real]
  ring_nf

lemma wit2_piv_f1 : wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) ≠ 0 := by
  have hlt : 1 < wit2Cfg.fIdx 1 := by decide
  have h2 : 2 < wit2Cfg.fIdx 1 := by decide
  have hs : 1 < wit2Cfg.nb := by decide
  have hf : wit2Cfg.fIdx 0 < wit2Cfg.fIdx 1 := by decide
  refine wit2Cfg.fwd_pivot_of_dir wit2_act wit2_dact wit2_lip hs
    (fun r hr => by obtain rfl : r = 0 := by omega
                    exact wit2_piv_f0)
    (Cfg.single_ne_zero (⟨1, hlt⟩ : Fin (wit2Cfg.fIdx 1))) MeasurableSet.univ (fun _ _ => by simp) (by simp)
    (fun ξ _ x r hr => ?_) fun ξ _ => ⟨1, ξ ⟨1, hlt⟩, one_ne_zero, fun x => ?_⟩
  · obtain rfl : r = 0 := by omega
    rw [Cfg.add_smul_single, Cfg.sg_fwd_zero wit2_act wit2_dact (by decide) hf,
      Cfg.sg_fwd_zero wit2_act wit2_dact (by decide) hf, wit2_h1_first (by decide) h2, wit2_h1_first (by decide) h2,
      Function.update_of_ne (by simp [Fin.ext_iff])]
  · rw [Cfg.add_smul_single, wit2Cfg.inp_fwd_eq wit2_act wit2_dact hs le_rfl, wit2_h1_first (by decide) h2,
      Function.update_self]
    simp only [Ops.relu_real]
    ring_nf

lemma wit2_piv_b0 : wit2Cfg.cholL (wit2Cfg.bIdx 0) (wit2Cfg.bIdx 0) ≠ 0 :=
  wit2Cfg.bwd_pivot_coord wit2_act wit2_dact wit2_lip (by decide) (wit2_ex_lt 0) wit2_dl wit2_piv_f0
    (fun r hr => absurd hr (Nat.not_lt_zero _)) (wit2Cfg.pos_vF_cut0 wit2_act wit2_dact wit2_lip (by decide) (by decide))

lemma wit2_piv_b1 : wit2Cfg.cholL (wit2Cfg.bIdx 1) (wit2Cfg.bIdx 1) ≠ 0 :=
  wit2Cfg.bwd_pivot_coord wit2_act wit2_dact wit2_lip (by decide) (wit2_ex_lt 1) wit2_dl wit2_piv_f1
    (fun r hr _ => by obtain rfl : r = 0 := by omega
                      exact wit2_piv_b0)
    (wit2Cfg.pos_vF_cut0 wit2_act wit2_dact wit2_lip (by decide) (by decide))

lemma wit2_piv_f2 : wit2Cfg.cholL (wit2Cfg.fIdx 2) (wit2Cfg.fIdx 2) ≠ 0 := by
  refine wit2Cfg.fwd_pivot_coord wit2_act wit2_dact wit2_lip (s := 2) (q := 0) (by decide) (by decide) (by decide)
    (wit2_ex_lt 0) wit2_eta (wit2_gram_ne (by norm_num)) (fun r h1 h2 => ?_) wit2_piv_b0
    (fun r hr => ?_) (fun r h1 h2 => ?_) (wit2_pos_h1_first (by decide) (by decide))
  · have := wit2_cut 2
    exact wit2_gram_zero (by omega)
  · interval_cases r
    · exact wit2_piv_f0
    · exact wit2_piv_f1
  · have := wit2_cut 2
    exfalso
    omega

lemma wit2_piv_f3 : wit2Cfg.cholL (wit2Cfg.fIdx 3) (wit2Cfg.fIdx 3) ≠ 0 := by
  refine wit2Cfg.fwd_pivot_coord wit2_act wit2_dact wit2_lip (s := 3) (q := 1) (by decide) (by decide) (by decide)
    (wit2_ex_lt 1) wit2_eta (wit2_gram_ne (by norm_num)) (fun r h1 h2 => ?_) wit2_piv_b1
    (fun r hr => ?_) (fun r h1 h2 => ?_) (wit2_pos_h1_first (by decide) (by decide))
  · have := wit2_cut 3
    exfalso
    omega
  · interval_cases r
    · exact wit2_piv_f0
    · exact wit2_piv_f1
    · exact wit2_piv_f2
  · refine Or.inr fun r' h1' h2' q' h3 h4 => ?_
    have := wit2_cut r'
    exact wit2_gram_zero (by omega)

/-- P(h1_2 > 0) ≠ 0, along the transposed coordinate of sub-step 0 (sub-step 1 is orthogonal to the input of 2). -/
lemma wit2_pos_h1_2 {a : ℕ} (ha : wit2Cfg.bIdx 0 < a) :
    stdPi a {ξ | 0 < wit2Cfg.h1F (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) 2} ≠ 0 := by
  refine wit2Cfg.pos_h1_of_coord wit2_act wit2_dact wit2_lip (q := 0) (by decide) (by decide) (wit2_ex_lt 0) wit2_eta
    (wit2_gram_ne (by norm_num)) (fun r h1 h2 => ?_) wit2_piv_b0 ha
    (wit2_pos_h1_first (by decide) (lt_of_lt_of_le (by decide : 2 < wit2Cfg.bIdx 0) ha.le))
  have := wit2_cut 2
  exact wit2_gram_zero (by omega)

/-- P(h1_3 > 0) ≠ 0, along the transposed coordinate of sub-step 1. -/
lemma wit2_pos_h1_3 {a : ℕ} (ha : wit2Cfg.bIdx 1 < a) :
    stdPi a {ξ | 0 < wit2Cfg.h1F (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) 3} ≠ 0 := by
  refine wit2Cfg.pos_h1_of_coord wit2_act wit2_dact wit2_lip (q := 1) (by decide) (by decide) (wit2_ex_lt 1) wit2_eta
    (wit2_gram_ne (by norm_num)) (fun r h1 h2 => ?_) wit2_piv_b1 ha
    (wit2_pos_h1_first (by decide) (lt_of_lt_of_le (by decide : 2 < wit2Cfg.bIdx 1) ha.le))
  have := wit2_cut 3
  exfalso
  omega

/-- P(v_s ≠ 0) ≠ 0 in the second step, along the forward coordinate of sub-step 1 (v_s is the readout column minus
    the relu of the second layers of step 0, whose last term is a nonconstant affine function of that coordinate). -/
lemma wit2_pos_v2 {s a : ℕ} (hs : wit2Cfg.cut s = 2) (ha : wit2Cfg.fIdx 1 < a) :
    stdPi a {ξ | wit2Cfg.vF (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) s ≠ 0} ≠ 0 := by
  set j : Fin a := ⟨wit2Cfg.fIdx 1, ha⟩ with hj
  have hd : wit2Cfg.d < wit2Cfg.fIdx 1 := by decide
  have hf0 : wit2Cfg.fIdx 0 < wit2Cfg.fIdx 1 := by decide
  have hL : pg (wit2Cfg.thE a) 0 (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) = wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) :=
    wit2Cfg.pg_star_cholL wit2_act wit2_dact ha le_rfl
  refine stdPi_pos_of_sections j (A := Set.univ)
    ((wit2Cfg.measurable_vF wit2_act wit2_dact wit2_lip a s) (measurableSet_singleton 0).compl) MeasurableSet.univ
    (fun _ _ => by simp) (by simp) fun ξ _ => ?_
  have hv : ∀ x : ℝ, wit2Cfg.vF (eg (wit2Cfg.zE a (Function.update ξ j x))) (eg (wit2Cfg.mst a)) s
      = -(1 / 2) * (Ops.relu (wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) * x
        + (wit2Cfg.zE a ξ j - wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) * ξ j))
        - (2 * eg (wit2Cfg.zE a ξ) wit2Cfg.d - Ops.relu (eg (wit2Cfg.zE a ξ) (wit2Cfg.fIdx 0)))) := fun x => by
    have hself : wit2Cfg.zE a (Function.update ξ j x) j = wit2Cfg.zE a ξ j
        + pg (wit2Cfg.thE a) 0 (j : ℕ) (j : ℕ) * (x - ξ j) :=
      zG_update_self wit2Cfg.tMat wit2Cfg.tTr (fun _ => 1) (pwFun wit2Cfg.tPhiE) (wit2Cfg.thE a) ξ j x
    rw [wit2_vF hs, wit2Cfg.eg_zG_update_lt (wit2Cfg.thE a) ξ j x (show wit2Cfg.d < (j : ℕ) from hd),
      wit2Cfg.eg_zG_update_lt (wit2Cfg.thE a) ξ j x (show wit2Cfg.fIdx 0 < (j : ℕ) from hf0), eg_apply _ ha]
    show _ = _
    rw [hself]
    have hL' : pg (wit2Cfg.thE a) 0 (j : ℕ) (j : ℕ) = wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) := hL
    rw [hL']
    ring_nf
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | wit2Cfg.vF (eg (wit2Cfg.zE a ξ)) (eg (wit2Cfg.mst a)) s ≠ 0}}
      = {x : ℝ | Ops.relu (wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) * x
        + (wit2Cfg.zE a ξ j - wit2Cfg.cholL (wit2Cfg.fIdx 1) (wit2Cfg.fIdx 1) * ξ j))
        - (2 * eg (wit2Cfg.zE a ξ) wit2Cfg.d - Ops.relu (eg (wit2Cfg.zE a ξ) (wit2Cfg.fIdx 0))) ≠ 0} := by
    ext x
    simp only [Set.mem_ofPred_eq, hv x]
    simp
  rw [e]
  exact vol_relu_ne wit2_piv_f1

lemma wit2_piv_b2 : wit2Cfg.cholL (wit2Cfg.bIdx 2) (wit2Cfg.bIdx 2) ≠ 0 :=
  wit2Cfg.bwd_pivot_coord wit2_act wit2_dact wit2_lip (by decide) (wit2_ex_lt 2) wit2_dl wit2_piv_f2
    (fun r hr _ => by
      interval_cases r
      · exact wit2_piv_b0
      · exact wit2_piv_b1)
    (wit2_pos_v2 (by decide) (by decide))

lemma wit2_piv_b3 : wit2Cfg.cholL (wit2Cfg.bIdx 3) (wit2Cfg.bIdx 3) ≠ 0 :=
  wit2Cfg.bwd_pivot_coord wit2_act wit2_dact wit2_lip (by decide) (wit2_ex_lt 3) wit2_dl wit2_piv_f3
    (fun r hr _ => by
      interval_cases r
      · exact wit2_piv_b0
      · exact wit2_piv_b1
      · exact wit2_piv_b2)
    (wit2_pos_v2 (by decide) (by decide))

lemma wit2_piv_f4 : wit2Cfg.cholL (wit2Cfg.fIdx 4) (wit2Cfg.fIdx 4) ≠ 0 := by
  refine wit2Cfg.fwd_pivot_coord wit2_act wit2_dact wit2_lip (s := 4) (q := 2) (by decide) (by decide) (by decide)
    (wit2_ex_lt 2) wit2_eta (wit2_gram_ne (by norm_num))
    (fun r h1 h2 => ?_) wit2_piv_b2 (fun r hr => ?_) (fun r h1 h2 => ?_) (wit2_pos_h1_2 (by decide))
  · have := wit2_cut 4
    exact wit2_gram_zero (by omega)
  · interval_cases r
    · exact wit2_piv_f0
    · exact wit2_piv_f1
    · exact wit2_piv_f2
    · exact wit2_piv_f3
  · have := wit2_cut 4
    exfalso
    omega

lemma wit2_piv_f5 : wit2Cfg.cholL (wit2Cfg.fIdx 5) (wit2Cfg.fIdx 5) ≠ 0 := by
  refine wit2Cfg.fwd_pivot_coord wit2_act wit2_dact wit2_lip (s := 5) (q := 3) (by decide) (by decide) (by decide)
    (wit2_ex_lt 3) wit2_eta (wit2_gram_ne (by norm_num))
    (fun r h1 h2 => ?_) wit2_piv_b3 (fun r hr => ?_) (fun r h1 h2 => ?_) (wit2_pos_h1_3 (by decide))
  · have := wit2_cut 5
    exfalso
    omega
  · interval_cases r
    · exact wit2_piv_f0
    · exact wit2_piv_f1
    · exact wit2_piv_f2
    · exact wit2_piv_f3
    · exact wit2_piv_f4
  · refine Or.inr fun r' h1' h2' q' h3 h4 => ?_
    have := wit2_cut r'
    exact wit2_gram_zero (by omega)

lemma wit2_piv_f {s : ℕ} (hs : s < 6) : wit2Cfg.cholL (wit2Cfg.fIdx s) (wit2Cfg.fIdx s) ≠ 0 := by
  interval_cases s
  exacts [wit2_piv_f0, wit2_piv_f1, wit2_piv_f2, wit2_piv_f3, wit2_piv_f4, wit2_piv_f5]

lemma wit2_piv_b {s : ℕ} (hs : s < 4) : wit2Cfg.cholL (wit2Cfg.bIdx s) (wit2Cfg.bIdx s) ≠ 0 := by
  interval_cases s
  exacts [wit2_piv_b0, wit2_piv_b1, wit2_piv_b2, wit2_piv_b3]

end Pivots

/-! ### The freshness conditions -/

theorem wit2Cfg_fwdFresh : wit2Cfg.FwdFresh := fun _ _ hs =>
  Cfg.fwdFresh_single (fun _ hq => wit2Cfg.fIdx_lt_fIdx (wit2Cfg.lt_of_cut hq)) le_rfl (wit2_piv_f hs)

theorem wit2Cfg_bwdFresh : wit2Cfg.BwdFresh := by
  intro _ s h1 h2 S hS hne
  have hP : wit2Cfg.P = 2 := rfl
  have hnb : wit2Cfg.nb = 6 := rfl
  have hcut := wit2_cut s
  obtain ⟨q0, hq0, hg0⟩ := hne
  have hS0 := hS q0 hq0
  have hmod : q0 % 2 = s % 2 := by
    by_contra h
    exact hg0 (wit2_gram_zero h)
  have hq0' : q0 = s - 2 := by omega
  refine ⟨s - 2, by omega, by omega, wit2_ex_lt _, ?_⟩
  rw [Finset.sum_eq_single_of_mem q0 hq0]
  · rw [wit2_gram_one hmod, one_mul, hq0']
    exact wit2_piv_b (s := s - 2) (by omega)
  · intro q hq hqq0
    have hSq := hS q hq
    rw [wit2_gram_zero (by omega), zero_mul]

/-- **The freshness conditions are satisfiable in the first B ≥ 2, T ≥ 2 regime witnessed**: two orthogonal inputs and
    two genuine SGD steps (ℓ' ≡ 1, a linear loss, so the backward is independent of the outputs). -/
theorem wit2Cfg_fresh : wit2Cfg.FwdFresh ∧ wit2Cfg.BwdFresh := ⟨wit2Cfg_fwdFresh, wit2Cfg_bwdFresh⟩

/-- **The premise of `BwdFresh` is met** (η ≠ 0; s = 5 a sub-step of the final evaluation block, S = {2, 3} the batch
    sub-steps of step 1, the input of sub-step 3 equal to that of s), so `wit2Cfg_fresh` is not vacuous. -/
theorem wit2Cfg_bwdFresh_nonvacuous : wit2Cfg.η ≠ 0 ∧ ∃ (s : ℕ) (S : Finset ℕ), wit2Cfg.P ≤ s ∧ s < wit2Cfg.nb ∧
    (∀ q ∈ S, wit2Cfg.cut s - wit2Cfg.P ≤ q ∧ q < wit2Cfg.cut s ∧ wit2Cfg.ex q < wit2Cfg.B) ∧
    (∃ q ∈ S, wit2Cfg.gram (wit2Cfg.ex q) (wit2Cfg.ex s) ≠ 0) :=
  ⟨wit2_eta, 5, {2, 3}, by decide, by decide, fun q hq => by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hq
    rcases hq with rfl | rfl <;> exact ⟨by decide, by decide, wit2_ex_lt _⟩,
    3, by simp, by
      rw [wit2_gram_one (r := 3) (s := 5) (by norm_num)]
      exact one_ne_zero⟩

/-- **The remaining hypotheses of `relu_limit_fresh` hold**: relu with its derivative, ℓ' Lipschitz, nonzero inputs. -/
theorem wit2Cfg_hyps : wit2Cfg.act = Ops.relu ∧ wit2Cfg.dact = heav ∧ (∀ b, Lip (wit2Cfg.dl b)) ∧
    (0 < wit2Cfg.T → ∀ b < wit2Cfg.P, ∃ j : Fin wit2Cfg.d, wit2Cfg.X b j ≠ 0) := by
  refine ⟨wit2_act, wit2_dact, wit2_lip, fun _ b hb => ?_⟩
  have hb2 : b < 2 := hb
  refine ⟨⟨b, hb2⟩, ?_⟩
  show (if b = b then (1 : ℝ) else 0) ≠ 0
  simp

end TensorEngine.BatchLimit
