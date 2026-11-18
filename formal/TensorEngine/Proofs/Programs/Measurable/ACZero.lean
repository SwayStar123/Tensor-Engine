/- Restricted absolute continuity through a zero-innovation instruction (P76 §5.3, (5.7)–(5.9); gap G5a).

   If q_* = 0 and R² is μ_k-integrable, then R = 0 μ_k-a.e. (`resStar_ae_zero`), d_* = 0, and μ_(k+1) is the law of
   (u, c_*ᵀY(u)), u ~ μ_k (`limLaw_succ_apply_of_qStar_eq_zero`). For the row-wise program, (5.7) makes
   x_k = Σ_j c_*j x_j at every row on the event almost surely, so there the new G-var is Σ_j c_*j G_j ((5.8)), and
   restricted absolute continuity passes from μ_k to μ_(k+1) ((5.9), `resGen_restricted_ac_zero`). -/
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Finset Matrix MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

section Pop

variable {k : ℕ} {ν : Measure (Fin k → ℝ)}

lemma measurable_resStar (hφ : ∀ a, Measurable (φ a)) : Measurable (resStar mat tr σ φ ν) :=
  (measurable_inp hφ k k).sub (Finset.measurable_sum _ fun j _ => (measurable_inp hφ k j).const_mul _)

lemma resStar_ae_zero (hint : Integrable (fun u => resStar mat tr σ φ ν u ^ 2) ν)
    (hq : qStar mat tr σ φ ν = 0) : resStar mat tr σ φ ν =ᵐ[ν] 0 := by
  filter_upwards [(integral_eq_zero_iff_of_nonneg (fun u => sq_nonneg _) hint).1 hq] with u hu
  exact pow_eq_zero_iff two_ne_zero |>.1 hu

/-- With q_* = 0 the correction vanishes: m_*(u) = c_*ᵀY(u). -/
lemma meanStar_of_qStar_eq_zero (hint : Integrable (fun u => resStar mat tr σ φ ν u ^ 2) ν)
    (hq : qStar mat tr σ φ ν = 0) (u : Fin k → ℝ) :
    meanStar mat tr σ φ ν u = ∑ j ∈ retained mat tr σ φ ν (cls mat tr k), cStar mat tr σ φ ν j * eg u j := by
  have h0 : (fun t => ∫ u, eg u t * resStar mat tr σ φ ν u ∂ν) = 0 := funext fun t => by
    have h : (fun u => eg u t * resStar mat tr σ φ ν u) =ᵐ[ν] fun _ => (0 : ℝ) :=
      (resStar_ae_zero hint hq).mono fun u hu => by simp [hu]
    rw [integral_congr_ae h, integral_zero, Pi.zero_apply]
  have hd : ∀ t, dStar mat tr σ φ ν t = 0 := fun t => by
    unfold dStar
    rw [h0]
    unfold solveMat
    split_ifs
    · exact congrFun (mulVec_zero _) _
    · rfl
  simp [meanStar, hd]

end Pop

/-- The zero-innovation row map u ↦ (u, c_*ᵀY(u)). -/
def zeroRow {k : ℕ} (ν : Measure (Fin k → ℝ)) (u : Fin k → ℝ) : Fin (k + 1) → ℝ :=
  Fin.snoc (α := fun _ => ℝ) u (∑ j ∈ retained mat tr σ φ ν (cls mat tr k), cStar mat tr σ φ ν j * eg u j)

lemma measurable_zeroRow {k : ℕ} (ν : Measure (Fin k → ℝ)) : Measurable (zeroRow (mat := mat) (tr := tr) (σ := σ)
    (φ := φ) ν) := by
  unfold zeroRow
  have h : Measurable fun u : Fin k → ℝ =>
      ∑ j ∈ retained mat tr σ φ ν (cls mat tr k), cStar mat tr σ φ ν j * eg u j :=
    Finset.measurable_sum _ fun j _ => (measurable_eg k j).const_mul _
  exact (measurable_snoc k).comp (measurable_id.prodMk h)

/-- With q_* = 0, μ_(k+1)(B) = μ_k{u : (u, c_*ᵀY(u)) ∈ B}. -/
lemma limLaw_succ_apply_of_qStar_eq_zero (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ k) u ^ 2) (limLaw mat tr σ φ k))
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ k) = 0) {B : Set (Fin (k + 1) → ℝ)} (hB : MeasurableSet B) :
    limLaw mat tr σ φ (k + 1) B = limLaw mat tr σ φ k (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ)
      (limLaw mat tr σ φ k) ⁻¹' B) := by
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) hφ k
  have hset : stepRow mat tr σ φ (limLaw mat tr σ φ k) ⁻¹' B
      = (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ k) ⁻¹' B) ×ˢ Set.univ := by
    ext p
    simp [stepRow, zeroRow, hq, meanStar_of_qStar_eq_zero hint hq]
  rw [limLaw, Measure.map_apply (measurable_stepRow hφ _) hB, hset, Measure.prod_prod, measure_univ, mul_one]

variable {n : ℕ}

/-- Restricted absolute continuity of the prefix rows passes to the first k columns of the (k + 1)-array. -/
lemma restrictedAC_initCol {k : ℕ} {S : Set (Fin n → Fin k → ℝ)}
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) S
      fun i f => GenX.resGen mat tr (rowX σ φ) k f i) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ k) (initCol ⁻¹' S)
      fun j E => GenX.resGen mat tr (rowX σ φ) k (initCol E) j := fun B' hB' hν j =>
  le_antisymm ((Measure.le_map_apply (measurable_initCol n k).aemeasurable
    (S ∩ (fun f => GenX.resGen mat tr (rowX σ φ) k f j) ⁻¹' B')).trans_eq
      (by rw [weightLaw_map_initCol, hac B' hB' hν j])) bot_le

/-- **(5.8) on the event**: with q_* = 0, the new column is Σ_j c_*j G_j on S almost surely. -/
lemma resGen_zero_col_null (hφ : ∀ a, Measurable (φ a)) {k : ℕ} {S : Set (Fin n → Fin k → ℝ)}
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) S
      fun i f => GenX.resGen mat tr (rowX σ φ) k f i)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ k) u ^ 2) (limLaw mat tr σ φ k))
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ k) = 0) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S ∩ {E | GenX.colOf (GenX.resGen mat tr (rowX σ φ) (k + 1) E) k
      ≠ ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ k) j •
        GenX.colOf (GenX.resGen mat tr (rowX σ φ) k fun i => Fin.init (E i)) j}) = 0 := by
  set ν := limLaw mat tr σ φ k
  have hT : ∀ j ∈ retained mat tr σ φ ν (cls mat tr k), j < k ∧ cls mat tr j = cls mat tr k := fun j hj => by
    simp only [retained, mem_filter, mem_range] at hj
    exact ⟨hj.1, hj.2.1⟩
  exact zero_innovation_exact_on_event mat tr (rowX σ φ) (restrictedAC_initCol hac)
    (ρ := fun _ : Unit => resStar mat tr σ φ ν) (fun _ => measurable_resStar hφ) (fun _ => resStar_ae_zero hint hq) id
    hT (α := cStar mat tr σ φ ν) fun E hrel => by
      simp only [xin_rowX]
      funext l
      have h := hrel l ()
      simp only [resStar, sub_eq_zero] at h
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      exact h

/-- With the new column Σ_j c_*j G_j, row i of the (k + 1)-array is (u_i, c_*ᵀY(u_i)). -/
lemma resGen_succ_row_of_col {k : ℕ} {E : Fin n → Fin (k + 1) → ℝ}
    (hcol : GenX.colOf (GenX.resGen mat tr (rowX σ φ) (k + 1) E) k
      = ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ k) j •
        GenX.colOf (GenX.resGen mat tr (rowX σ φ) k fun i => Fin.init (E i)) j) (i : Fin n) :
    GenX.resGen mat tr (rowX σ φ) (k + 1) E i
      = zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ k)
        (GenX.resGen mat tr (rowX σ φ) k (initCol E) i) := by
  rw [resGen_succ_row (mat := mat) (tr := tr) (X := rowX σ φ) E i, hcol]
  simp [zeroRow, Finset.sum_apply, GenX.colOf, eg]
  rfl

/-- **Restricted absolute continuity through a zero-innovation instruction** (P76 (5.9)): for the row-wise program,
    rows restrictedly absolutely continuous w.r.t. μ_k on S, q_* = 0 and R² integrable give restricted absolute
    continuity of the new rows w.r.t. μ_(k+1) on S. -/
theorem resGen_restricted_ac_zero (hφ : ∀ a, Measurable (φ a)) {k : ℕ} {S : Set (Fin n → Fin k → ℝ)}
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) S
      fun i f => GenX.resGen mat tr (rowX σ φ) k f i)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ k) u ^ 2) (limLaw mat tr σ φ k))
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ k) = 0) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ (k + 1)) (initCol ⁻¹' S)
      fun i E => GenX.resGen mat tr (rowX σ φ) (k + 1) E i := by
  intro B hB h0 i
  set L := zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ k)
  have hLB : limLaw mat tr σ φ k (L ⁻¹' B) = 0 := by rwa [← limLaw_succ_apply_of_qStar_eq_zero hφ hint hq hB]
  refine measure_mono_null (fun E hE => ?_) (measure_union_null (resGen_zero_col_null hφ hac hint hq)
    (restrictedAC_initCol hac (L ⁻¹' B) (measurable_zeroRow _ hB) hLB i))
  obtain ⟨hES, hEB⟩ := hE
  by_cases hcol : GenX.colOf (GenX.resGen mat tr (rowX σ φ) (k + 1) E) k
      = ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ k) j •
        GenX.colOf (GenX.resGen mat tr (rowX σ φ) k fun i => Fin.init (E i)) j
  · refine Or.inr ⟨hES, ?_⟩
    have hEB' : GenX.resGen mat tr (rowX σ φ) (k + 1) E i ∈ B := hEB
    rwa [resGen_succ_row_of_col hcol] at hEB'
  · exact Or.inl ⟨hES, hcol⟩

end TensorEngine.Programs.Measurable
