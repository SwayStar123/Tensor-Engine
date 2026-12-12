-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RowStructure
import TensorEngine.Proofs.VardimRate.BetaStar.ApproxEquations
import TensorEngine.Proofs.VardimRate.BetaStar.FitQueryIndices
import TensorEngine.Proofs.VardimRate.BetaStar.RowGrowth
import TensorEngine.Proofs.VardimPL.LawStability

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The row correction term in the paper's opposite-orientation basis. -/
def zdot (θ : P.Params) (t : Fin P.T) (z : Fin P.T → ℝ) : ℝ :=
  ∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r

private theorem hatBlock_subset_opposite {t r : Fin P.T} (hr : r ∈ P.opposite t) :
    insert r (P.same r) ⊆ P.opposite t := by
  intro s hs
  have hr' := (mem_filter.mp hr).2
  obtain ⟨hle,hc⟩ := (P.hatMatrix_mem r s).mp hs
  exact mem_filter.mpr ⟨mem_univ s, hle.trans_lt hr'.1,
    (P.spec.sameClass_iff_of_reverse hr'.2).mp hc⟩

private theorem rowH_integrable_products (p q : ℕ) (hp : P.Valid p q) (θ : P.Params) :
    (∀ r s : Fin P.T, Integrable (fun z => P.rowH θ z r * P.rowH θ z s) (Programs.stdPi P.T)) ∧
    (∀ r s : Fin P.T, Integrable (fun z => z s * P.rowH θ z r) (Programs.stdPi P.T)) := by
  let K := 1 + ∑ t : Fin P.T, (|θ.mu t| + ∑ s : Fin P.T, (|θ.a t s| + |θ.gamma t s|))
  have hpos : 0 < K := by unfold K; positivity
  have hK : θ.Bounded K := by
    let f (t : Fin P.T) := |θ.mu t| + ∑ s : Fin P.T, (|θ.a t s| + |θ.gamma t s|)
    have hc (t : Fin P.T) : f t ≤ K :=
      (single_le_sum (f := f) (fun i _ => by unfold f; positivity) (mem_univ t)).trans
        (le_add_of_nonneg_left zero_le_one)
    have hs (t s : Fin P.T) : |θ.a t s| + |θ.gamma t s| ≤
        ∑ i : Fin P.T, (|θ.a t i| + |θ.gamma t i|) :=
      single_le_sum (f := fun i : Fin P.T => |θ.a t i| + |θ.gamma t i|)
        (fun _ _ => by positivity) (mem_univ s)
    constructor
    · intro t s
      have hct := hc t
      dsimp [f] at hct
      exact ⟨by linarith only [hct,hs t s,abs_nonneg (θ.mu t),abs_nonneg (θ.gamma t s)],
        by linarith only [hct,hs t s,abs_nonneg (θ.mu t),abs_nonneg (θ.a t s)]⟩
    · intro t
      have hct := hc t
      dsimp [f] at hct
      have hnon : 0 ≤ ∑ s : Fin P.T, (|θ.a t s| + |θ.gamma t s|) := sum_nonneg fun _ _ => by
        positivity
      linarith only [hct,hnon]
  obtain ⟨B,hB,hb⟩ := P.row_growth p q hp K hpos
  let e (r : Fin P.T) := (p+1)^((P.rank r+1)/2)
  have henv (r : Fin P.T) (z : Fin P.T → ℝ) :
      |P.rowH θ z r| ≤ (2*B)*(1+‖z‖)^e r := by
    by_cases hr : r.val ∈ P.steps
    · have h₁ : 1 ≤ (1+‖z‖)^e r := one_le_pow₀ (by simp)
      have h₂ := pow_le_pow_left₀ (norm_nonneg z) (show ‖z‖ ≤ 1+‖z‖ by linarith) (e r)
      have h₃ := (hb θ hK z r hr).2
      change _ ≤ B * (1+‖z‖^e r) at h₃
      calc
        _ ≤ B*(1+‖z‖^e r) := h₃
        _ ≤ B*(2*(1+‖z‖)^e r) := mul_le_mul_of_nonneg_left (by linarith only [h₁,h₂]) hB.le
        _ = _ := by ring
    · rw [P.rowH_padding p q hp θ z r hr,abs_zero]
      positivity
  constructor
  · intro r s
    apply Programs.integrable_stdPi_of_growth (C := (2*B)*(2*B)) (r := e r+e s)
      (((P.row_measurable p q hp θ r).2.mul (P.row_measurable p q hp θ s).2).aestronglyMeasurable)
    intro z
    change |P.rowH θ z r * P.rowH θ z s| ≤ _
    rw [abs_mul,pow_add]
    exact (mul_le_mul (henv r z) (henv s z) (abs_nonneg _) (by positivity)).trans_eq (by ring)
  · intro r s
    apply Programs.integrable_stdPi_of_growth (C := 2*B) (r := e r+1)
      (((measurable_pi_apply s).mul (P.row_measurable p q hp θ r).2).aestronglyMeasurable)
    intro z
    have h₀ : |z s| ≤ ‖z‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm z s
    have h : |z s| ≤ 1+‖z‖ := h₀.trans (le_add_of_nonneg_left zero_le_one)
    change |z s * P.rowH θ z r| ≤ _
    rw [abs_mul,pow_succ]
    exact (mul_le_mul h (henv r z) (abs_nonneg _) (by positivity)).trans_eq (by ring)

/-- Exact opposite-orientation normal equations (2.16). -/
theorem zdot_normal (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0)
    (t : Fin P.T) (r : Fin P.T) (hr : r ∈ P.opposite t) :
    P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
      (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t) := by
  let μ := Programs.stdPi P.T
  let O := P.opposite t
  let A (j i : Fin P.T) := if i ∈ insert j (P.same j) then θ.a j i else 0
  let H (j : Fin P.T) (z : Fin P.T → ℝ) := P.rowH θ z j
  let scale := P.spec.revScale ρ t
  have hscale : 0 < scale := div_pos (hρ _) (hρ _)
  have hratio : scale⁻¹ * P.spec.hatScale ρ t = (P.spec.aspect ρ t)⁻¹ := by
    unfold scale Spec.revScale Spec.hatScale Spec.aspect
    field_simp [(hρ _).ne']
  have hrow (j : Fin P.T) (z : Fin P.T → ℝ) :
      H j (P.mask (P.spec.inputClass j) z) = H j z :=
    (P.row_class_local θ _ _ j).2 fun i hi => if_pos hi
  have hcoord (j : Fin P.T) (hj : j ∈ O) (z : Fin P.T → ℝ) :
      P.hats θ (P.mask (P.spec.inputClass t) z) j = ∑ i ∈ O, A j i * z i := by
    unfold hats
    rw [← sum_subset (P.hatBlock_subset_opposite hj) (fun i _ hi => by simp only [A,if_neg hi,zero_mul])]
    refine sum_congr rfl fun i hi => ?_
    have hi' := P.hatBlock_subset_opposite hj hi
    simp only [A,if_pos hi,mask,if_pos (P.reverse_classes hi').2]
  have hgram (j l : Fin P.T) (hj : j ∈ O) (hl : l ∈ O) :
      (∑ i ∈ O, A j i * A l i) = scale * ∫ z, H j z * H l z ∂μ := by
    let k := max j l
    have hk : k ∈ O := by rcases le_total j l with h | h
                          · simpa only [k,max_eq_right h] using hl
                          · simpa only [k,max_eq_left h] using hj
    have hk' := (mem_filter.mp hk).2.2
    have hj' : P.spec.sameClass k j :=
      (P.spec.sameClass_iff_of_reverse hk').mpr (mem_filter.mp hj).2.2
    have hl' : P.spec.sameClass k l :=
      (P.spec.sameClass_iff_of_reverse hk').mpr (mem_filter.mp hl).2.2
    have hjk := (P.hatMatrix_mem k j).mpr ⟨le_max_left _ _,hj'⟩
    have hlk := (P.hatMatrix_mem k l).mpr ⟨le_max_right _ _,hl'⟩
    have classes {u : Fin P.T} (hu : P.spec.sameClass k u) :
        P.spec.inputClass u = P.spec.inputClass k := by
      simp only [Spec.inputClass, ← hu.1, ← hu.2]
    have hform {u : Fin P.T} (hu : P.spec.sameClass k u) {i : Fin P.T} (hi : i ∈ insert k (P.same k)) :
        A u i = (if i ≤ u then θ.a u i else 0) := by
      have hki := ((P.hatMatrix_mem k i).mp hi).2
      have hui : P.spec.sameClass u i := ⟨hu.1.symm.trans hki.1,hu.2.symm.trans hki.2⟩
      simp only [A, P.hatMatrix_mem, hui, and_true]
    have himp {i : Fin P.T} (hi : i ∈ insert j (P.same j)) : i ∈ insert k (P.same k) := by
      obtain ⟨hle,hji⟩ := (P.hatMatrix_mem j i).mp hi
      exact (P.hatMatrix_mem k i).mpr ⟨hle.trans (le_max_left _ _),
        hj'.1.trans hji.1,hj'.2.trans hji.2⟩
    unfold ApproxEquations at hg
    have hh := hg.1 k j hjk l hlk
    have hh' := sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm hh (abs_nonneg _)))
    have hInt : P.rowMean (P.spec.inputClass k) (fun z => H j z * H l z) =
        ∫ z, H j z * H l z ∂μ := by
      unfold rowMean
      congr 1
      funext z
      exact congrArg₂ (· * ·)
        (by simpa only [classes hj'] using hrow j z)
        (by simpa only [classes hl'] using hrow l z)
    rw [← sum_subset (P.hatBlock_subset_opposite hk) (fun i _ hi => by
      simp only [A, if_neg (show i ∉ insert j (P.same j) from fun hh => hi (himp hh)),zero_mul])]
    calc
      _ = ∑ i ∈ insert k (P.same k),
          (if i ≤ j then θ.a j i else 0) * (if i ≤ l then θ.a l i else 0) :=
        sum_congr rfl fun i hi => by rw [hform hj' hi,hform hl' hi]
      _ = _ := by rw [hh', P.spec.hatScale_of_reverse ρ hk', ← hInt]
  obtain ⟨hprod,hcoordInt⟩ := P.rowH_integrable_products p q hp θ
  have hlhs :
      P.rowMean (P.spec.inputClass r) (fun z => H r z * P.zdot θ t z) =
        ∑ j ∈ O, θ.gamma t j * ∫ z, H r z * H j z ∂μ := by
    change (∫ z, H r (P.mask (P.spec.inputClass r) z) *
      (∑ j ∈ O, θ.gamma t j * H j (P.mask (P.spec.inputClass r) z)) ∂μ) = _
    simp_rw [hrow r,mul_sum]
    have hh (z : Fin P.T → ℝ) :
        (∑ j ∈ O, H r z * (θ.gamma t j * H j (P.mask (P.spec.inputClass r) z))) =
        ∑ j ∈ O, θ.gamma t j * (H r z * H j z) := by
      refine sum_congr rfl fun j hj => ?_
      have he := (P.reverse_classes hr).1.trans (P.reverse_classes hj).1.symm
      rw [he, hrow j]
      ring
    rw [integral_congr_ae (ae_of_all _ hh)]
    rw [integral_finsetSum _ (fun j _ => (hprod r j).const_mul _)]
    simp only [integral_const_mul,H,μ]
  have hrhs :
      P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * H t z) =
        ∑ i ∈ O, A r i * ∫ z, z i * H t z ∂μ := by
    unfold rowMean
    simp_rw [hcoord r hr, hrow t, sum_mul, mul_assoc]
    rw [integral_finsetSum _ (fun i _ => (hcoordInt t i).const_mul _)]
    simp only [integral_const_mul,H,μ]
  change P.rowMean (P.spec.inputClass r) (fun z => H r z * P.zdot θ t z) =
    _ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * H t z)
  rw [hlhs,hrhs]
  have hcell (i : Fin P.T) (hi : i ∈ O) :
      ∑ j ∈ O, A j i * θ.gamma t j =
        P.spec.hatScale ρ t * ∫ z, z i * H t z ∂μ := by
    rw [hs t i hi]
    refine sum_congr rfl fun j hj => ?_
    have hc : P.spec.sameClass j i :=
      (P.spec.sameClass_iff_of_reverse (mem_filter.mp hj).2.2).mpr (mem_filter.mp hi).2.2
    simp only [A,P.hatMatrix_mem,hc,and_true]
  calc
    _ = scale⁻¹ * ∑ j ∈ O, ∑ i ∈ O, A r i * (A j i * θ.gamma t j) := by
      rw [mul_sum]
      refine sum_congr rfl fun j hj => ?_
      simp_rw [← mul_assoc, ← sum_mul, hgram r j hr hj]
      field_simp
    _ = scale⁻¹ * ∑ i ∈ O, A r i * (P.spec.hatScale ρ t * ∫ z, z i * H t z ∂μ) := by
      rw [sum_comm]
      simp_rw [← mul_sum]
      exact congrArg (scale⁻¹ * ·) (sum_congr rfl fun i hi => by rw [hcell i hi])
    _ = _ := by
      rw [mul_sum,mul_sum]
      exact sum_congr rfl fun i _ => by rw [← hratio]; ring

end TensorEngine.VardimReal.BetaStar.Program
