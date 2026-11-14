/- A certified two-cone rejection forces n inf_t (z - t mu)' Sinv (z - t mu) > q, so its level is at most eta. -/
import TensorEngine.Generated.GateLevel
import Mathlib.Algebra.QuadraticDiscriminant
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

/-- Cauchy-Schwarz for a symmetric positive semidefinite form. -/
private lemma bil_sq_le {d : ℕ} (M : Matrix (Fin d) (Fin d) ℝ) (hM : M.IsSymm)
    (hP : ∀ v : Fin d → ℝ, 0 ≤ v ⬝ᵥ (M *ᵥ v)) (x y : Fin d → ℝ) :
    (x ⬝ᵥ (M *ᵥ y)) ^ 2 ≤ (x ⬝ᵥ (M *ᵥ x)) * (y ⬝ᵥ (M *ᵥ y)) := by
  have hsymm : y ⬝ᵥ (M *ᵥ x) = x ⬝ᵥ (M *ᵥ y) := by
    rw [dotProduct_mulVec, ← vecMul_transpose, hM.eq, dotProduct_comm]
  have key := discrim_le_zero (a := y ⬝ᵥ (M *ᵥ y)) (b := 2 * (x ⬝ᵥ (M *ᵥ y)))
    (c := x ⬝ᵥ (M *ᵥ x)) (fun t => by
      have := hP (x + t • y)
      simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul,
        smul_dotProduct, smul_eq_mul, hsymm] at this
      linarith)
  unfold discrim at key
  nlinarith

/-- The dual-metric Cauchy-Schwarz bound (w.v)^2 <= (w' S w) (v' Sinv v). -/
private lemma dual_cs {d : ℕ} (S Sinv : Matrix (Fin d) (Fin d) ℝ) (hS : S.IsSymm)
    (hI : Sinv.IsSymm) (hP : ∀ v : Fin d → ℝ, 0 ≤ v ⬝ᵥ (Sinv *ᵥ v)) (h : S * Sinv = 1)
    (w v : Fin d → ℝ) :
    (w ⬝ᵥ v) ^ 2 ≤ (w ⬝ᵥ (S *ᵥ w)) * (v ⬝ᵥ (Sinv *ᵥ v)) := by
  have h' : Sinv * S = 1 := mul_eq_one_comm.mp h
  have := bil_sq_le Sinv hI hP (S *ᵥ w) v
  have e1 : (S *ᵥ w) ⬝ᵥ (Sinv *ᵥ v) = w ⬝ᵥ v := by
    have hv : ∀ u : Fin d → ℝ, u ᵥ* S = S *ᵥ u := fun u => by rw [← vecMul_transpose, hS.eq]
    rw [dotProduct_comm, dotProduct_mulVec, hv, mulVec_mulVec, h, one_mulVec, dotProduct_comm]
  have e2 : (S *ᵥ w) ⬝ᵥ (Sinv *ᵥ (S *ᵥ w)) = w ⬝ᵥ (S *ᵥ w) := by
    rw [mulVec_mulVec, h', one_mulVec, dotProduct_comm]
  rw [e1, e2] at this
  exact this

/-- A sign-certificate bounds the Sinv-distance from sigma z to every point of the cone. -/
private lemma sign_bound {d : ℕ} (S Sinv : Matrix (Fin d) (Fin d) ℝ) (hS : S.IsSymm)
    (hI : Sinv.IsSymm) (hP : ∀ v : Fin d → ℝ, 0 ≤ v ⬝ᵥ (Sinv *ᵥ v)) (h : S * Sinv = 1)
    (K : Set (Fin d → ℝ)) (k₀ : Fin d → ℝ) (hk₀ : k₀ ∈ K) (n thr : ℝ) (x w : Fin d → ℝ)
    (hw : ∀ k ∈ K, w ⬝ᵥ k ≤ 0) (hpos : 0 < w ⬝ᵥ x)
    (hthr : thr < n * (w ⬝ᵥ x) ^ 2 / (w ⬝ᵥ (S *ᵥ w))) :
    ∃ c, thr < n * c ∧ ∀ k ∈ K, c ≤ (x - k) ⬝ᵥ (Sinv *ᵥ (x - k)) := by
  have hcs := fun k (hk : k ∈ K) => dual_cs S Sinv hS hI hP h w (x - k)
  have hwSw : 0 < w ⬝ᵥ (S *ᵥ w) := by
    by_contra hle
    have h1 : w ⬝ᵥ x ≤ w ⬝ᵥ (x - k₀) := by
      rw [dotProduct_sub]
      linarith [hw k₀ hk₀]
    nlinarith [hcs k₀ hk₀, hP (x - k₀), mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hle) (hP (x - k₀))]
  refine ⟨(w ⬝ᵥ x) ^ 2 / (w ⬝ᵥ (S *ᵥ w)), by rwa [← mul_div_assoc], fun k hk => ?_⟩
  rw [div_le_iff₀ hwSw]
  have h1 : w ⬝ᵥ x ≤ w ⬝ᵥ (x - k) := by
    rw [dotProduct_sub]
    linarith [hw k hk]
  nlinarith [hcs k hk]

/-- Pointwise: a certificate for both signs bounds the inf over the line through mu. -/
private lemma inf_bound {d : ℕ} (S Sinv : Matrix (Fin d) (Fin d) ℝ) (hS : S.IsSymm)
    (hI : Sinv.IsSymm) (hP : ∀ v : Fin d → ℝ, 0 ≤ v ⬝ᵥ (Sinv *ᵥ v)) (h : S * Sinv = 1)
    (K : Set (Fin d → ℝ)) (μ z : Fin d → ℝ) (n thr q : ℝ) (hn : 0 ≤ n) (hq : q ≤ thr)
    (hμ : μ ∈ K) (hcone : ∀ k ∈ K, ∀ t : ℝ, 0 ≤ t → t • k ∈ K)
    (hrej : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ w : Fin d → ℝ, (∀ k ∈ K, w ⬝ᵥ k ≤ 0) ∧
      0 < w ⬝ᵥ (σ • z) ∧ thr < n * (w ⬝ᵥ (σ • z)) ^ 2 / (w ⬝ᵥ (S *ᵥ w))) :
    q < n * ⨅ t : ℝ, (z - t • μ) ⬝ᵥ (Sinv *ᵥ (z - t • μ)) := by
  have hsb : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ c, thr < n * c ∧
      ∀ k ∈ K, c ≤ (σ • z - k) ⬝ᵥ (Sinv *ᵥ (σ • z - k)) := fun σ hσ => by
    obtain ⟨w, hw, hpos, hthr⟩ := hrej σ hσ
    exact sign_bound S Sinv hS hI hP h K μ hμ n thr (σ • z) w hw hpos hthr
  obtain ⟨c₁, hc₁, hb₁⟩ := hsb 1 (Or.inl rfl)
  obtain ⟨c₂, hc₂, hb₂⟩ := hsb (-1) (Or.inr rfl)
  have hinf : min c₁ c₂ ≤ ⨅ t : ℝ, (z - t • μ) ⬝ᵥ (Sinv *ᵥ (z - t • μ)) := by
    refine le_ciInf fun t => ?_
    rcases le_or_gt 0 t with ht | ht
    · have := hb₁ _ (hcone μ hμ t ht)
      simp only [one_smul] at this
      exact (min_le_left _ _).trans this
    · have := hb₂ _ (hcone μ hμ (-t) (by linarith))
      have e : (-1 : ℝ) • z - (-t) • μ = -(z - t • μ) := by module
      rw [e, mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg] at this
      exact (min_le_right _ _).trans this
  calc q ≤ thr := hq
    _ < n * min c₁ c₂ := by
        rcases min_choice c₁ c₂ with e | e <;> rw [e] <;> assumption
    _ ≤ _ := mul_le_mul_of_nonneg_left hinf hn

/-- A certified two-cone rejection has level at most eta. -/
theorem two_cone_level : TensorEngine.two_cone_level_identity := by
  intro Ω _ _ d n thr q η K μ z S Sinv hn hq hμ hcone hS hI hP h hlev
  exact (measure_mono fun ω hω => inf_bound (S ω) (Sinv ω) (hS ω) (hI ω) (hP ω) (h ω) K μ (z ω)
    n thr q hn hq hμ hcone hω).trans hlev

private noncomputable instance : MeasureSpace Bool := ⟨(2 : ENNReal)⁻¹ • Measure.count⟩

private lemma vol_singleton : (volume : Measure Bool) {true} = 2⁻¹ := by
  change (2 : ENNReal)⁻¹ * Measure.count {true} = _
  rw [Measure.count_singleton, mul_one]

private instance : IsProbabilityMeasure (volume : Measure Bool) :=
  ⟨by
    change (2 : ENNReal)⁻¹ * Measure.count Set.univ = 1
    rw [← Finset.coe_univ, Measure.count_apply_finset]
    simp
    exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)⟩

private def wK : Set (Fin 2 → ℝ) := {k | k 1 = 0}

private def wz (b : Bool) : Fin 2 → ℝ := if b then ![0, 2] else 0

private def wRej : Set Bool :=
  {ω | ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ w : Fin 2 → ℝ, (∀ k ∈ wK, w ⬝ᵥ k ≤ 0) ∧
    0 < w ⬝ᵥ (σ • wz ω) ∧ 3 < 1 * (w ⬝ᵥ (σ • wz ω)) ^ 2 / (w ⬝ᵥ ((1 : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ w))}

private lemma true_mem : true ∈ wRej := by
  intro σ hσ
  have hσ2 : σ * σ = 1 := by rcases hσ with rfl | rfl <;> norm_num
  have h2 : σ * (σ * 2) = 2 := by rw [← mul_assoc, hσ2]; norm_num
  refine ⟨![0, σ], fun k hk => ?_, ?_, ?_⟩
  · simp [wK] at hk
    simp [dotProduct, Fin.sum_univ_two, hk]
  all_goals simp [dotProduct, Fin.sum_univ_two, wz, h2, hσ2]
  norm_num

/-- A nondegenerate instance (d = 2, half the seeds off the line cone): the rejection has probability 1/2, positive and within eta = 1/2. -/
theorem two_cone_level_witness :
    0 < (volume : Measure Bool) wRej ∧ (volume : Measure Bool) wRej ≤ ENNReal.ofReal (1 / 2) := by
  refine ⟨?_, two_cone_level 2 1 3 3 (1 / 2) wK ![1, 0] wz (fun _ => 1) (fun _ => 1)
    zero_le_one le_rfl (by simp [wK]) ?_ (fun _ => Matrix.isSymm_one) (fun _ => Matrix.isSymm_one)
    ?_ (fun _ => mul_one _) ?_⟩
  · refine lt_of_lt_of_le ?_ (measure_mono (Set.singleton_subset_iff.mpr true_mem))
    rw [vol_singleton]
    norm_num
  · intro k hk t _
    have : k 1 = 0 := hk
    simp [wK, this]
  · intro _ v
    simpa [one_mulVec] using dotProduct_self_star_nonneg v
  · refine le_trans (measure_mono (t := {true}) fun ω hω => ?_) (by
      rw [vol_singleton, ENNReal.ofReal_div_of_pos (by norm_num)]
      simp)
    cases ω
    · exfalso
      have hle : ⨅ t : ℝ, (wz false - t • ![(1 : ℝ), 0]) ⬝ᵥ ((1 : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ
          (wz false - t • ![(1 : ℝ), 0])) ≤ 0 := by
        refine (ciInf_le ⟨0, ?_⟩ 0).trans_eq ?_
        · rintro _ ⟨t, rfl⟩
          simpa [one_mulVec] using dotProduct_self_star_nonneg (wz false - t • ![(1 : ℝ), 0])
        · simp [wz]
      simp only [Set.mem_ofPred_eq] at hω
      linarith
    · rfl

end TensorEngine.GateLevel
