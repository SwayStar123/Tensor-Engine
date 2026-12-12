import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.PivotDependency
import TensorEngine.Proofs.RankFree.SpikeReplay
import TensorEngine.Proofs.RankFree.WitnessRegularity

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- The same three uses, with an unread empirical square after the pivot. -/
def unreadPivotWitness : Program 1 3 2 where
  mat := fun _ => 0
  tr := fun k => k == 2
  stage := fun l => if l = 0 then 1 else 2
  ordered := by
    intro a b hab
    change (if a = 0 then (1 : ℕ) else 2) ≤ (if b = 0 then 1 else 2)
    split_ifs <;> omega
  terminal := by
    intro l hl
    split_ifs <;> omega
  φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then 1 + eg θ 0 * eg u 0 else eg u 1
  scalar := fun l => .inl fun (u, _) => if l = 0 then eg u 0 else (eg u 1)^2

private lemma unread_pivot_mixed : unreadPivotWitness.Mixed Set.univ := by
  have hg : unreadPivotWitness.gatePL 1 := by
    intro k hk
    interval_cases k
    · exact localPL_const 1 _
    · exact localPL_mul_eg 1 0 0 _
    · simpa [unreadPivotWitness] using
        localPL_add_eg (k := 2) (p := 1) 0 1 (fun l => unreadPivotWitness.star 2 l) false
  have hs : unreadPivotWitness.scalarPL 1 := by
    intro l hl
    interval_cases l
    · simpa [unreadPivotWitness] using
        localPL_add_eg (k := 1) (p := 1) 0 0 (fun l : Fin 0 => unreadPivotWitness.star 1 l) false
    · exact localPL_sq_eg 1 _
  have hc := pl_program_hcont unreadPivotWitness 1 hg hs
  exact all_degree_program_mixed unreadPivotWitness ⟨_, hc.1⟩ ⟨_, hc.2⟩

/-- This three-use program satisfies the single-pivot admission requirements. -/
lemma single_pivot_instance :
    unreadPivotWitness.Mixed Set.univ ∧ unreadPivotWitness.SinglePivot Set.univ 1 2 := by
  refine ⟨unread_pivot_mixed, ⟨?_, ?_, ?_, Set.mem_univ _, ?_, ?_, ?_, ?_⟩⟩
  · exact ⟨by decide, by decide⟩
  · intro j hj _
    have he : j = 0 := by omega
    exact he ▸ dirFlat_zero_of_ones unreadPivotWitness fun _ _ => rfl
  · intro j hj hj'
    omega
  · let c : Row (count 2 unreadPivotWitness.stage 1) := fun l => unreadPivotWitness.star 1 l
    let A : ℝ := |eg c 0| + 2
    have hA₀ : 0 ≤ A := by
      dsimp [A]
      positivity
    refine ⟨1, zero_lt_one, A, hA₀, 1, fun u a ha => ?_⟩
    have h₁ := (abs_eg_sub_le_norm a c 0).trans ha
    have h₂ := abs_add_le (eg a 0 - eg c 0) (eg c 0)
    rw [sub_add_cancel] at h₂
    have h₃ : |eg a 0| ≤ A := by
      dsimp [A]
      linarith only [h₁, h₂]
    have he : mask Set.univ u = u := by
      funext j
      simp [mask]
    rw [he, pow_one]
    change |1 + eg a 0 * eg u 0| ≤ A * (1 + ‖u‖)
    have hh := abs_add_le (1 : ℝ) (eg a 0 * eg u 0)
    rw [abs_one, abs_mul] at hh
    have hm := mul_le_mul h₃ (abs_eg_le_norm u 0) (abs_nonneg _) hA₀
    have hA : 1 ≤ A := by
      dsimp [A]
      linarith [abs_nonneg (eg c 0)]
    linarith only [hh, hm, hA]
  · intro j hj hj'
    omega
  · intro j l hj hj' hEdge
    have he : j = 2 := by omega
    subst j
    obtain ⟨i, _, u, θ, v, hv⟩ := hEdge
    exact (hv rfl).elim
  · intro ht
    refine ⟨1, zero_lt_one, 1, zero_le_one, 0, ?_⟩
    intro u v θ _
    have hread (w : Row 2) : unreadPivotWitness.φ 2 (w, θ) = w ⟨1, ht⟩ := by rfl
    simp only [hread, Function.update_self, pow_zero, one_mul]
    nlinarith [abs_nonneg (u ⟨1, ht⟩ - v)]

private def twoRowSeed (b : ℝ) : Fin 2 → Row 2 := fun i => ![(![0, 2] : Row 2) i, b]

private lemma twoRow_register (b : ℝ) :
    unreadPivotWitness.emp (unreadPivotWitness.resRows 2 2 (twoRowSeed b)) 1 = (b^2 + (4+b)^2) / 2 := by
  let P := unreadPivotWitness
  let z : Row 2 := ![0, 2]
  let E := twoRowSeed b
  let G : Fin 2 → Row 1 := fun i _ => z i
  have hm : avg z = 1 := by norm_num [avg, z, Fin.sum_univ_two]
  have hx : P.input 1 G = ![1, 3] := by
    have hv : P.emp G 0 = avg z := by
      rw [emp_eq_of_lt P G (by decide : 0 < count 2 P.stage 1)]
      rfl
    funext i
    change 1 + P.emp G 0 * z i = _
    rw [hv, hm]
    fin_cases i <;> norm_num [z]
  have hw : avg (![1, 3] : Row 2) = 2 := by norm_num [avg, Fin.sum_univ_two]
  have hp : ip (fun i : Fin 2 => (![1, 3] : Row 2) i - 2)
      (fun i : Fin 2 => (![1, 3] : Row 2) i - 2) = 1 := by
    norm_num [ip, Fin.sum_univ_two]
  have h := (replay_two_same P.mat P.tr P.input (by decide : (2 : ℕ) ≠ 0)
    (by decide) (by decide) rfl E).1
  change GenX.colOf (P.resRows 2 2 E) 1 = avg (P.input 1 G) • z +
    √(ip (fun i => P.input 1 G i - avg (P.input 1 G))
      (fun i => P.input 1 G i - avg (P.input 1 G))) • (fun _ => b) at h
  rw [hx, hw, hp, Real.sqrt_one] at h
  have hrow (i : Fin 2) : P.resRows 2 2 E i 1 = 2 * z i + b := by
    have he : (⟨1, by decide⟩ : Fin 2) = 1 := by decide
    simpa only [GenX.colOf, dite_eq_left (by decide : 1 < 2), he,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, one_mul] using congrFun h i
  change P.emp (P.resRows 2 2 E) 1 = _
  rw [emp_eq_of_lt P _ (by decide : 1 < count 2 P.stage 2)]
  change avg (fun i => (P.resRows 2 2 E i 1)^2) = _
  simp only [hrow]
  norm_num [avg, z, Fin.sum_univ_two]

/-- The substituted gate omits the pivot innovation, but the full scalar prefix does not. -/
lemma single_pivot_unread_instance :
    unreadPivotWitness.Mixed Set.univ ∧ unreadPivotWitness.SinglePivot Set.univ 1 2 ∧
    (∀ n, OmitsColumn 1 (unreadPivotWitness.checkInput (n := n) (by decide : 1 < 2))) ∧
    ¬ OmitsColumn 1 (fun E : Fin 2 → Row 2 =>
      (fun l : Fin (count 2 unreadPivotWitness.stage 2) =>
        unreadPivotWitness.emp (unreadPivotWitness.resRows 2 2 E) l)) := by
  refine ⟨single_pivot_instance.1, single_pivot_instance.2, fun n =>
    substituted_input_omits unreadPivotWitness (by decide) single_pivot_instance.1 single_pivot_instance.2 n, ?_⟩
  intro h
  have he := h.2 (twoRowSeed 0) (twoRowSeed 1) (by
    intro i j hj
    fin_cases j
    · rfl
    · exact (hj rfl).elim)
  have hh := congrFun he (⟨1, by decide⟩ : Fin (count 2 unreadPivotWitness.stage 2))
  change unreadPivotWitness.emp (unreadPivotWitness.resRows 2 2 (twoRowSeed 0)) 1 =
    unreadPivotWitness.emp (unreadPivotWitness.resRows 2 2 (twoRowSeed 1)) 1 at hh
  rw [twoRow_register, twoRow_register] at hh
  norm_num at hh

private lemma unread_first_uses (k : ℕ) (hk : k < 2) :
    ∀ t, ¬ unreadPivotWitness.opp t k := by
  intro t ht
  have ht₂ : t ≠ 2 := (ht.1.trans hk).ne
  have hk₂ : k ≠ 2 := hk.ne
  have htr := ((GenX.cls_eq_opp_iff unreadPivotWitness.mat unreadPivotWitness.tr).1 ht.2).2
  exact htr (by simp [unreadPivotWitness, ht₂, hk₂])

private lemma unread_test :
    Admissible Set.univ 1 (fun v : Row 3 × Row (count 2 unreadPivotWitness.stage 3) => v.1 2)
        (unreadPivotWitness.law 3) (fun l => unreadPivotWitness.star 3 l) := by
  have hM := frozen_stats unreadPivotWitness le_rfl (frozen_poly unreadPivotWitness _ unread_pivot_mixed)
  have hP : LocalPL 0 (fun v : Row 3 × Row (count 2 unreadPivotWitness.stage 3) => v.1 2)
      (fun l => unreadPivotWitness.star 3 l) := by
    simpa [eg] using
      localPL_add_eg (k := 3) (p := 0) 0 2 (fun l => unreadPivotWitness.star 3 l) false
  exact all_degree_admissible Nat.one_pos (local_pl_hcont hM.moments hP)

lemma mixed_growth_rate_instance :
    unreadPivotWitness.Mixed Set.univ ∧ (∀ k < 3, k ∈ (Set.univ : Set ℕ) → unreadPivotWitness.admits Set.univ k) ∧
      Admissible Set.univ 1 (fun v : Row 3 × Row (count 2 unreadPivotWitness.stage 3) => v.1 2)
        (unreadPivotWitness.law 3) (fun l => unreadPivotWitness.star 3 l) := by
  refine ⟨single_pivot_instance.1, ?_, ?_⟩
  · intro k hk _
    by_cases h : k = 2
    · subst k
      exact Or.inr (Or.inr (Or.inr ⟨1, single_pivot_instance.2⟩))
    · exact Or.inl (unread_first_uses k (by omega))
  · exact unread_test

end TensorEngine.Programs.RankFree
