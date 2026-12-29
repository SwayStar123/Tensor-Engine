/- `routed_count_bounds` (the pairwise-difference identity for the routed count and its correlation bounds) and
   `reflection_odd_cross_zero` (a reflection-odd output is uncorrelated with a reflection-even one). -/
import Mathlib.Probability.IdentDistrib
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace RoutedCount

private lemma self_dot_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

private lemma pair_term_nonneg {k D : ℕ} (a : Fin k → Fin D → ℝ) (e f : Fin k) :
    0 ≤ if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0 := by
  by_cases h : e < f
  · rw [ite_eq_left h]
    exact self_dot_nonneg _
  · simpa only [ite_eq_right h] using (le_refl (0 : ℝ))

private lemma symmetric_pair_sum {k : ℕ} (b : Fin k → Fin k → ℝ)
    (hsymm : ∀ e f, b e f = b f e) (hdiag : ∀ e, b e e = 0) :
    (∑ e, ∑ f, b e f) = 2 * ∑ e, ∑ f, if e < f then b e f else 0 := by
  have hsplit (e f : Fin k) :
      b e f = (if e < f then b e f else 0) + (if f < e then b e f else 0) := by
    rcases lt_trichotomy e f with h | h | h
    · simp only [ite_eq_left h, ite_eq_right (lt_asymm h), add_zero]
    · subst f
      simp only [lt_irrefl, ite_false, hdiag, add_zero]
    · simp only [ite_eq_right (lt_asymm h), ite_eq_left h, zero_add]
  calc
    (∑ e, ∑ f, b e f) = ∑ e, ∑ f,
        ((if e < f then b e f else 0) + (if f < e then b e f else 0)) := by
      apply Finset.sum_congr rfl
      intro e _
      apply Finset.sum_congr rfl
      intro f _
      exact hsplit e f
    _ = (∑ e, ∑ f, if e < f then b e f else 0) +
        (∑ e, ∑ f, if f < e then b e f else 0) := by
      simp only [Finset.sum_add_distrib]
    _ = (∑ e, ∑ f, if e < f then b e f else 0) +
        (∑ f, ∑ e, if f < e then b e f else 0) := by
      rw [Finset.sum_comm (f := fun e f => if f < e then b e f else 0)]
    _ = (∑ e, ∑ f, if e < f then b e f else 0) +
        (∑ e, ∑ f, if e < f then b e f else 0) := by
      congr 1
      apply Finset.sum_congr rfl
      intro e _
      apply Finset.sum_congr rfl
      intro f _
      rw [hsymm f e]
    _ = 2 * ∑ e, ∑ f, if e < f then b e f else 0 := by ring

private lemma pair_energy_identity {k D : ℕ} (a : Fin k → Fin D → ℝ) :
    (k : ℝ) * ∑ e, a e ⬝ᵥ a e - (∑ e, a e) ⬝ᵥ (∑ e, a e) =
      ∑ e, ∑ f, if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0 := by
  have hexpand (e f : Fin k) :
      (a e - a f) ⬝ᵥ (a e - a f) = a e ⬝ᵥ a e + a f ⬝ᵥ a f - 2 * (a e ⬝ᵥ a f) := by
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (a f) (a e)]
    ring
  have hsymm (e f : Fin k) :
      (a e - a f) ⬝ᵥ (a e - a f) = (a f - a e) ⬝ᵥ (a f - a e) := by
    rw [hexpand, hexpand, dotProduct_comm (a f) (a e)]
    ring
  have hdiag (e : Fin k) : (a e - a e) ⬝ᵥ (a e - a e) = 0 := by
    rw [sub_self, zero_dotProduct]
  have hdouble : (∑ e, ∑ f, (a e - a f) ⬝ᵥ (a e - a f)) =
      2 * ((k : ℝ) * ∑ e, a e ⬝ᵥ a e - (∑ e, a e) ⬝ᵥ (∑ e, a e)) := by
    simp only [hexpand, Finset.sum_sub_distrib, Finset.sum_add_distrib,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← Finset.mul_sum, sum_dotProduct, dotProduct_sum]
    rw [Finset.sum_comm (f := fun e f => a e ⬝ᵥ a f)]
    ring
  have hpair := symmetric_pair_sum (fun e f => (a e - a f) ⬝ᵥ (a e - a f)) hsymm hdiag
  linarith

private lemma pair_energy_eq_zero_iff {k D : ℕ} (a : Fin k → Fin D → ℝ) :
    (∑ e, ∑ f, if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0) = 0 ↔
      ∀ e f, a e = a f := by
  constructor
  · intro h
    have he := (Finset.sum_eq_zero_iff_of_nonneg
      (fun e _ => Finset.sum_nonneg fun f _ => pair_term_nonneg a e f)).1 h
    have hlt (e f : Fin k) (hef : e < f) : a e = a f := by
      have hf := (Finset.sum_eq_zero_iff_of_nonneg
        (fun f _ => pair_term_nonneg a e f)).1 (he e (Finset.mem_univ e)) f (Finset.mem_univ f)
      rw [ite_eq_left hef, dotProduct_self_eq_zero, sub_eq_zero] at hf
      exact hf
    intro e f
    rcases lt_trichotomy e f with h | h | h
    · exact hlt e f h
    · subst f
      rfl
    · exact (hlt f e h).symm
  · intro h
    apply Finset.sum_eq_zero
    intro e _
    apply Finset.sum_eq_zero
    intro f _
    rw [h e f]
    simp only [sub_self, zero_dotProduct, ite_self]

private lemma cross_sum_identity {k D : ℕ} (a : Fin k → Fin D → ℝ) :
    (∑ e, a e) ⬝ᵥ (∑ e, a e) - ∑ e, a e ⬝ᵥ a e =
      ∑ e, ∑ f, if e = f then 0 else a e ⬝ᵥ a f := by
  classical
  have hsplit (e : Fin k) :
      (∑ f, a e ⬝ᵥ a f) = a e ⬝ᵥ a e + ∑ f, if e = f then 0 else a e ⬝ᵥ a f := by
    calc
      (∑ f, a e ⬝ᵥ a f) = ∑ f,
          ((if e = f then a e ⬝ᵥ a f else 0) + (if e = f then 0 else a e ⬝ᵥ a f)) := by
        apply Finset.sum_congr rfl
        intro f _
        by_cases h : e = f
        · simp only [ite_eq_left h, add_zero]
        · simp only [ite_eq_right h, zero_add]
      _ = a e ⬝ᵥ a e + ∑ f, if e = f then 0 else a e ⬝ᵥ a f := by
        rw [Finset.sum_add_distrib, Finset.sum_ite_eq_of_mem _ _ _ (Finset.mem_univ e)]
  have htotal : (∑ e, a e) ⬝ᵥ (∑ e, a e) =
      (∑ e, a e ⬝ᵥ a e) + ∑ e, ∑ f, if e = f then 0 else a e ⬝ᵥ a f := by
    rw [sum_dotProduct]
    simp only [dotProduct_sum, hsplit, Finset.sum_add_distrib]
  linarith

private lemma integrable_dot_of_memLp {Ω : Type*} [MeasureSpace Ω] {D : ℕ}
    (U V : Ω → Fin D → ℝ) (hU : ∀ i, MemLp (fun ω => U ω i) 2)
    (hV : ∀ i, MemLp (fun ω => V ω i) 2) : Integrable (fun ω => U ω ⬝ᵥ V ω) := by
  unfold dotProduct
  exact integrable_finsetSum Finset.univ fun i _ => (hU i).integrable_mul (hV i)

theorem routed_count_bounds :
  (∀ {k D : ℕ} (a : Fin k → Fin D → ℝ),
    (k : ℝ) * ∑ e, a e ⬝ᵥ a e - (∑ e, a e) ⬝ᵥ (∑ e, a e)
      = ∑ e, ∑ f, if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {k D : ℕ} (X : Fin k → Ω → Fin D → ℝ),
    (∀ e i, MemLp (fun ω => X e ω i) 2) →
    let Q : ℝ := ∫ ω, ∑ e, X e ω ⬝ᵥ X e ω
    let S : ℝ := ∫ ω, (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω)
    let ρ : ℝ := (∫ ω, ∑ e, ∑ f, if e = f then 0 else X e ω ⬝ᵥ X f ω) / (((k : ℝ) - 1) * Q)
    0 < Q →
    0 ≤ S / Q ∧ S / Q ≤ k ∧ (S / Q = k ↔ ∀ e f, ∀ᵐ ω, X e ω = X f ω) ∧
      (2 ≤ k → S / Q = 1 + ((k : ℝ) - 1) * ρ ∧ -1 / ((k : ℝ) - 1) ≤ ρ ∧ ρ ≤ 1)) := by
  constructor
  · intro k D a
    exact pair_energy_identity a
  · intro Ω _ _ k D X hX Q S ρ hQ
    have hQi : Integrable (fun ω => ∑ e, X e ω ⬝ᵥ X e ω) :=
      integrable_finsetSum Finset.univ fun e _ =>
        integrable_dot_of_memLp (X e) (X e) (hX e) (hX e)
    have hsum (i : Fin D) : MemLp (fun ω => (∑ e, X e ω) i) 2 := by
      simp only [Finset.sum_apply]
      exact memLp_finsetSum Finset.univ fun e _ => hX e i
    have hSi : Integrable (fun ω => (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω)) :=
      integrable_dot_of_memLp _ _ hsum hsum
    let G : Ω → ℝ := fun ω => ∑ e, ∑ f,
      if e < f then (X e ω - X f ω) ⬝ᵥ (X e ω - X f ω) else 0
    have hGid (ω : Ω) : G ω =
        (k : ℝ) * ∑ e, X e ω ⬝ᵥ X e ω - (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω) :=
      (pair_energy_identity (fun e => X e ω)).symm
    have hGi : Integrable G :=
      ((hQi.const_mul (k : ℝ)).sub hSi).congr
        (Filter.Eventually.of_forall fun ω => (hGid ω).symm)
    have hGnon (ω : Ω) : 0 ≤ G ω :=
      Finset.sum_nonneg fun e _ => Finset.sum_nonneg fun f _ =>
        pair_term_nonneg (fun e => X e ω) e f
    have hGI : (∫ ω, G ω) = (k : ℝ) * Q - S := by
      calc
        (∫ ω, G ω) = ∫ ω,
            (k : ℝ) * ∑ e, X e ω ⬝ᵥ X e ω - (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω) :=
          integral_congr_ae (Filter.Eventually.of_forall hGid)
        _ = (k : ℝ) * Q - S := by
          rw [integral_sub (hQi.const_mul (k : ℝ)) hSi, integral_const_mul]
    have hSnon : 0 ≤ S := integral_nonneg fun ω => self_dot_nonneg (∑ e, X e ω)
    have hcount_non : 0 ≤ S / Q := div_nonneg hSnon hQ.le
    have hcount_le : S / Q ≤ k := by
      apply (div_le_iff₀ hQ).2
      have h : 0 ≤ ∫ ω, G ω := integral_nonneg hGnon
      rw [hGI] at h
      linarith
    refine ⟨hcount_non, hcount_le, ?_, ?_⟩
    · have hzero : S / Q = k ↔ (∫ ω, G ω) = 0 := by
        rw [div_eq_iff hQ.ne', hGI]
        constructor
        · intro h
          linarith
        · intro h
          linarith
      rw [hzero, integral_eq_zero_iff_of_nonneg hGnon hGi]
      constructor
      · intro h e f
        filter_upwards [h] with ω hω
        exact (pair_energy_eq_zero_iff (fun e => X e ω)).1 hω e f
      · intro h
        have hall : ∀ᵐ ω, ∀ e f, X e ω = X f ω :=
          ae_all_iff.2 fun e => ae_all_iff.2 (h e)
        filter_upwards [hall] with ω hω
        exact (pair_energy_eq_zero_iff (fun e => X e ω)).2 hω
    · intro hk
      have hk' : (2 : ℝ) ≤ k := Nat.ofNat_le_cast.2 hk
      have hkpos : 0 < (k : ℝ) - 1 := by linarith
      have hcross : (∫ ω, ∑ e, ∑ f, if e = f then 0 else X e ω ⬝ᵥ X f ω) = S - Q := by
        calc
          (∫ ω, ∑ e, ∑ f, if e = f then 0 else X e ω ⬝ᵥ X f ω) =
              ∫ ω, (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω) - ∑ e, X e ω ⬝ᵥ X e ω :=
            integral_congr_ae (Filter.Eventually.of_forall fun ω =>
              (cross_sum_identity (fun e => X e ω)).symm)
          _ = S - Q := integral_sub hSi hQi
      have hρ : ρ = (S - Q) / (((k : ℝ) - 1) * Q) := by
        dsimp only [ρ]
        rw [hcross]
      have hρmul : S - Q = ρ * (((k : ℝ) - 1) * Q) :=
        (div_eq_iff (mul_pos hkpos hQ).ne').1 hρ.symm
      have hformula : S / Q = 1 + ((k : ℝ) - 1) * ρ := by
        apply (div_eq_iff hQ.ne').2
        calc
          S = Q + (S - Q) := by ring
          _ = Q + ρ * (((k : ℝ) - 1) * Q) := by rw [hρmul]
          _ = (1 + ((k : ℝ) - 1) * ρ) * Q := by ring
      refine ⟨hformula, ?_, ?_⟩
      · apply (div_le_iff₀ hkpos).2
        rw [mul_comm ρ ((k : ℝ) - 1)]
        linarith only [hformula, hcount_non]
      · have hmul : ((k : ℝ) - 1) * ρ ≤ ((k : ℝ) - 1) * 1 := by
          linarith only [hformula, hcount_le]
        exact (mul_le_mul_iff_right₀ hkpos).1 hmul

theorem reflection_odd_cross_zero :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {E : Type*} [MeasurableSpace E] {D : ℕ} (W : Ω → E) (σ : E → E)
      (Xe Xf : E → Fin D → ℝ),
    Measurable σ → Measurable Xe → Measurable Xf → IdentDistrib (fun ω => σ (W ω)) W →
    (∀ w, Xe (σ w) = -Xe w) → (∀ w, Xf (σ w) = Xf w) →
    ∫ ω, Xe (W ω) ⬝ᵥ Xf (W ω) = 0) := by
  intro Ω _ _ E _ D W σ Xe Xf _ hXe hXf hLaw hflip hfixed
  let g : E → ℝ := fun w => Xe w ⬝ᵥ Xf w
  have hg : Measurable g := by
    unfold g dotProduct
    exact Finset.measurable_sum Finset.univ fun i _ =>
      ((measurable_pi_apply i).comp hXe).mul ((measurable_pi_apply i).comp hXf)
  have hsame : (∫ ω, g (σ (W ω))) = ∫ ω, g (W ω) := (hLaw.comp hg).integral_eq
  have hodd (w : E) : g (σ w) = -g w := by
    dsimp only [g]
    rw [hflip w, hfixed w, neg_dotProduct]
  have hneg : (∫ ω, g (σ (W ω))) = -(∫ ω, g (W ω)) := by
    calc
      (∫ ω, g (σ (W ω))) = ∫ ω, -g (W ω) :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => hodd (W ω))
      _ = -(∫ ω, g (W ω)) := integral_neg _
  change (∫ ω, g (W ω)) = 0
  linarith

end RoutedCount
end TensorEngine
