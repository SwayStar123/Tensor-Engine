/- The projected statistic's closed form and the coded rejection's level, composed from the certificate lemmas. -/
import TensorEngine.Proofs.GateLevel.TwoCone
import TensorEngine.Proofs.GateLevel.Certificate
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

/-- The projected quadratic form's inf over the line through mu in closed form (complete the square). -/
theorem projected_form : TensorEngine.projected_form_identity := by
  intro d Sinv z μ hI _ ha
  set a := μ ⬝ᵥ (Sinv *ᵥ μ)
  set b := μ ⬝ᵥ (Sinv *ᵥ z)
  have hsymm : z ⬝ᵥ (Sinv *ᵥ μ) = b := by
    rw [dotProduct_mulVec, ← hI.eq, vecMul_transpose, dotProduct_comm]
  have hf : ∀ t : ℝ, (z - t • μ) ⬝ᵥ (Sinv *ᵥ (z - t • μ)) = z ⬝ᵥ (Sinv *ᵥ z) - 2 * t * b + t ^ 2 * a := by
    intro t
    simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul,
      smul_dotProduct, smul_eq_mul, hsymm]
    ring
  have hlow : ∀ t : ℝ, z ⬝ᵥ (Sinv *ᵥ z) - b ^ 2 / a ≤ (z - t • μ) ⬝ᵥ (Sinv *ᵥ (z - t • μ)) := by
    intro t
    rw [hf, ← sub_nonneg]
    have : z ⬝ᵥ (Sinv *ᵥ z) - 2 * t * b + t ^ 2 * a - (z ⬝ᵥ (Sinv *ᵥ z) - b ^ 2 / a)
        = (a * t - b) ^ 2 / a := by
      field_simp
      ring
    rw [this]
    positivity
  refine le_antisymm ((ciInf_le ⟨_, Set.forall_mem_range.mpr hlow⟩ (b / a)).trans_eq ?_) (le_ciInf hlow)
  rw [hf]
  field_simp
  ring

/-- The exact-law rejection is inside the Hotelling tail event. -/
theorem exact_law_level : TensorEngine.exact_law_level_identity := by
  intro Ω _ _ d n thr q η z Sinv hq hlev
  exact (measure_mono fun ω (hω : thr < _) => (show q < _ from hq.trans_lt hω)).trans hlev

/-- `certified_distance_formula` with the mean and covariance given by their entries. -/
private lemma distance_formula {m d : ℕ} (Z : Fin m → Fin d → ℝ) (w zb : Fin d → ℝ)
    (S : Matrix (Fin d) (Fin d) ℝ) (hm : 2 ≤ m) (hzb : ∀ j, zb j = (∑ s, Z s j) / m)
    (hS : ∀ i j, S i j = (∑ s, (Z s i - zb i) * (Z s j - zb j)) / (m - 1)) :
    (∑ s, w ⬝ᵥ Z s) ^ 2 * (m - 1) / (m ^ 2 * (∑ s, (w ⬝ᵥ Z s) ^ 2 - (∑ s, w ⬝ᵥ Z s) ^ 2 / m))
      = (w ⬝ᵥ zb) ^ 2 / (w ⬝ᵥ (S *ᵥ w)) := by
  obtain rfl : zb = fun j => (∑ s, Z s j) / m := funext hzb
  obtain rfl : S = fun i j => (∑ s, (Z s i - (∑ s, Z s i) / m) * (Z s j - (∑ s, Z s j) / m)) / (m - 1) :=
    funext₂ hS
  exact certified_distance_formula m d Z w hm

/-- The coded rejection is inside `two_cone_level`'s event for K = M' hull(G). -/
theorem certified_rejection_level : TensorEngine.certified_rejection_level_identity := by
  intro Ω _ _ W d n thr q η v M last amp G θ y Sinv hn hq hv hcol hθ Z zbar S hI hP hSI hlev
  set K : Set (Fin d → ℝ) := {u | ∃ k ∈ PointedCone.hull ℝ G, u = Mᵀ *ᵥ k}
  have hn' : (0 : ℝ) < n := by
    have : (2 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hcone : ∀ u ∈ K, ∀ t : ℝ, 0 ≤ t → t • u ∈ K := by
    rintro _ ⟨k, hk, rfl⟩ t ht
    exact ⟨(⟨t, ht⟩ : NNReal) • k, Submodule.smul_mem _ _ hk, (mulVec_smul _ _ _).symm⟩
  have hS : ∀ ω, (S ω).IsSymm := fun ω => IsSymm.ext fun i j => by
    simp only [S]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  refine le_trans (measure_mono fun ω hω => ?_) (two_cone_level d n thr q η K (Mᵀ *ᵥ θ) zbar S Sinv
    hn'.le hq ⟨θ, hθ, rfl⟩ hcone hS hI hP hSI hlev)
  intro σ hσ
  obtain ⟨w, sh, hG, hpos, hthr⟩ := hω σ hσ
  have hσ2 : σ * σ = 1 := by rcases hσ with rfl | rfl <;> norm_num
  set w' := w - (sh * v) • Pi.single amp 1
  have hMw : M *ᵥ w' = M *ᵥ w - sh • Pi.single last 1 := by
    ext i
    simp only [w', mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    congr 1
    rw [mulVec_single, Pi.smul_apply, col_apply, hcol, Pi.single_apply]
    split_ifs <;> simp [hv.ne']
  have hadj : ∀ x : Fin W → ℝ, w' ⬝ᵥ (Mᵀ *ᵥ x) = (M *ᵥ w') ⬝ᵥ x := fun x => by
    rw [dotProduct_mulVec, vecMul_transpose]
  have hx : ∀ k, σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω k) = w' ⬝ᵥ (σ • Z ω k) := fun k => by
    rw [dotProduct_smul, smul_eq_mul, ← hMw, ← hadj]
  simp only [hx] at hpos hthr
  have hsum : ∑ k, w' ⬝ᵥ (σ • Z ω k) = n * (w' ⬝ᵥ (σ • zbar ω)) := by
    simp only [zbar, dotProduct, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.mul_sum, ← Finset.mul_sum]
    field_simp
  rw [distance_formula (fun k => σ • Z ω k) w' (σ • zbar ω) (S ω) hn
    (fun j => by simp only [zbar, Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum, mul_div_assoc])
    (fun i j => by
      simp only [S, Pi.smul_apply, smul_eq_mul]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      linear_combination (Z ω s i - zbar ω i) * (Z ω s j - zbar ω j) * hσ2.symm)] at hthr
  refine ⟨w', ?_, (mul_pos_iff_of_pos_left hn').mp (hsum ▸ hpos), by rwa [mul_div_assoc]⟩
  rintro _ ⟨k, hk, rfl⟩
  rw [hadj, hMw]
  exact polar_shift W (M *ᵥ w) sh G last hG k hk

end TensorEngine.GateLevel
