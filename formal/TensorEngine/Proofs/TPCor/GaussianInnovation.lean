import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.Programs.Measurable.ACZero
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Measurable.PopGS

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.TPCor

open Programs
open Programs.Measurable (limLaw popGram retained resStar stepRow)

variable {m : ℕ} (mat : ℕ → Fin m) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (j : ℕ) → (Fin j → ℝ) → ℝ)

abbrev choleskyLaw (j : ℕ) : Measure (Fin j → ℝ) :=
  (stdPi j).map (mv (limStage (cls mat tr) σ φ j))

/-- Integrating an input product commutes with taking its Gaussian row law. -/
private lemma limGram_eq_popGram (hm : ∀ j, Measurable (φ j)) (k a b : ℕ) :
    limGram σ φ (limStage (cls mat tr) σ φ k) a b = popGram σ φ (choleskyLaw mat tr σ φ k) a b := by
  unfold limGram popGram
  exact (integral_map (continuous_mv _).measurable.aemeasurable
    ((Programs.Measurable.measurable_inp hm k a).mul
      (Programs.Measurable.measurable_inp hm k b)).aestronglyMeasurable).symm

/-- Borel input products have the same Gram entries after appending a Gaussian coordinate. -/
private lemma limGram_succ_borel (hm : ∀ j, Measurable (φ j)) {k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    limGram σ φ (limStage (cls mat tr) σ φ (k + 1)) a b =
      limGram σ φ (limStage (cls mat tr) σ φ k) a b := by
  let F := fun ξ => inp σ φ k a (mv (limStage (cls mat tr) σ φ k) ξ) *
    inp σ φ k b (mv (limStage (cls mat tr) σ φ k) ξ)
  have hF : Measurable F := ((Programs.Measurable.measurable_inp hm k a).mul
    (Programs.Measurable.measurable_inp hm k b)).comp (continuous_mv _).measurable
  have hinit (ξ : Fin (k + 1) → ℝ) :
      Fin.init (mv (limStage (cls mat tr) σ φ (k + 1)) ξ) =
        mv (limStage (cls mat tr) σ φ k) (Fin.init ξ) :=
    funext (mv_limStage_castSucc (cls mat tr) σ φ k ξ)
  unfold limGram
  calc
    _ = ∫ ξ, F (Fin.init ξ) ∂(stdPi (k + 1)) := by
      apply integral_congr_ae
      exact Filter.Eventually.of_forall fun ξ => by
        simp only [F, inp_init σ φ ha, inp_init σ φ hb, hinit]
    _ = _ := by
      change (∫ ξ, F (Fin.init ξ) ∂(stdPi (k + 1))) = ∫ ξ, F ξ ∂(stdPi k)
      rw [← integral_map (measurable_init k).aemeasurable hF.aestronglyMeasurable, stdPi_map_init]

/-- All rows can be computed from the Gram matrix at the latest prefix. -/
private lemma limStage_eq_cholRec_borel (hm : ∀ j, Measurable (φ j)) :
    ∀ k (a s : Fin k), limStage (cls mat tr) σ φ k a s =
      cholRec (cls mat tr) (limGram σ φ (limStage (cls mat tr) σ φ k)) a s
  | 0, a, _ => a.elim0
  | k + 1, a, s => by
      have hagree : ∀ c d, c ≤ k → d ≤ k →
          limGram σ φ (limStage (cls mat tr) σ φ k) c d =
            limGram σ φ (limStage (cls mat tr) σ φ (k + 1)) c d :=
        fun _ _ hc hd => (limGram_succ_borel mat tr σ φ hm hc hd).symm
      refine Fin.lastCases ?_ (fun b => ?_) a
      · simp only [limStage, Fin.lastCases_last, Fin.val_last]
        exact cholRec_congr (cls mat tr) k hagree s
      · simp only [limStage, Fin.lastCases_castSucc, Fin.coe_castSucc]
        by_cases hs : (s : ℕ) < k
        · rw [dif_pos hs, limStage_eq_cholRec_borel hm k b ⟨s, hs⟩]
          exact cholRec_congr (cls mat tr) b
            (fun c d hc hd => hagree c d (hc.trans b.isLt.le) (hd.trans b.isLt.le)) s
        · rw [dif_neg hs, cholRec_gt (cls mat tr) _ (by omega)]

/-- The regression residual must be orthogonal only to the retained opposite-class answers (P76 (2.3)). -/
def OppositeOrthogonal (j : ℕ) : Prop :=
  let γ := choleskyLaw mat tr σ φ j
  ∀ t ∈ retained mat tr σ φ γ (oppClass mat tr j),
    (∫ u, eg u t * resStar mat tr σ φ γ u ∂γ) = 0

/-- Taking the inner product of a Gram–Schmidt expansion preserves the within-class Gram entry. -/
private lemma cholesky_inner_of_gram {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N : ℕ} (c : ℕ → Fin N) (X : ℕ → E) {a b K : ℕ} (hb : b < K) (hc : c a = c b) :
    ∑ s : Fin K, cholRec c (gramB (innerₗ E) X) a s * cholRec c (gramB (innerₗ E) X) b s =
      gramB (innerₗ E) X a b := by
  let B := innerₗ E
  let L := cholRec c (gramB B X)
  let D := gsVec B c X (c b)
  let P := ∑ s : Fin b, if c s = c b then L b s • D s else 0
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 B c X Programs.Measurable.innerₗ_symm
    Programs.Measurable.innerₗ_self_nonneg (u := b) D (fun s _ _ => gsVec_eq B c X (c b) s)
  have hnorm : ⟪X b - P, X b - P⟫ = L b b ^ 2 := hR b le_rfl rfl
  have hres : X b - P = L b b • D b := by
    by_cases h0 : L b b = 0
    · rw [h0, zero_smul]
      exact inner_self_eq_zero.1 (by simpa only [h0, zero_pow two_ne_zero] using hnorm)
    · have hD : D b = (L b b)⁻¹ • (X b - P) := gsVec_eq B c X (c b) b
      rw [hD, smul_smul, mul_inv_cancel₀ h0, one_smul]
  have hX : X b = L b b • D b + P := sub_eq_iff_eq_add.1 hres
  have hd (s : ℕ) (hs : s ≤ b) (hsc : c s = c b) : ⟪X a, D s⟫ = L a s :=
    gs_bilin0_cross (B := B) (c := c) (X := X)
      Programs.Measurable.innerₗ_symm Programs.Measurable.innerₗ_self_nonneg
      (m := max a b + 1) D (fun t _ _ => gsVec_eq B c X (c b) t)
      a (Nat.lt_succ_of_le (le_max_left _ _)) hc s
      (Nat.lt_succ_of_le (hs.trans (le_max_right _ _))) hsc
  have hP : ⟪X a, P⟫ = ∑ s : Fin b, L a s * L b s := by
    change B (X a) (∑ s : Fin b, if c s = c b then L b s • D s else 0) = _
    rw [bil_sum_ite_r (B := B) (c := c) (s := b) D (X a) (L b) (c b)]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : c (s : ℕ) = c b
    · rw [if_pos hs]
      change L b s * ⟪X a, D s⟫ = _
      rw [hd s s.isLt.le hs, mul_comm]
    · rw [if_neg hs, show L b s = 0 from cholRec_eq_zero_of_ne c _ hs, mul_zero]
  change (∑ s : Fin K, L a s * L b s) = ⟪X a, X b⟫
  calc
    _ = ∑ s ∈ range (b + 1), L a s * L b s := by
      rw [sum_fin_eq_range (fun s => L a s * L b s)]
      symm
      refine sum_subset (range_subset_range.2 (Nat.succ_le_of_lt hb)) fun s _ hs => ?_
      have hbs : b < s := Nat.lt_of_succ_le (Nat.le_of_not_gt fun h => hs (mem_range.2 h))
      rw [show L b s = 0 from cholRec_gt c _ hbs, mul_zero]
    _ = ⟪X a, L b b • D b + P⟫ := by
      rw [sum_range_succ, ← sum_fin_eq_range (K := b) (fun s => L a s * L b s),
        inner_add_right, real_inner_smul_right, hd b le_rfl rfl, hP]
      ring
    _ = _ := congrArg (fun x => ⟪X a, x⟫) hX.symm

/-- One singular-or-nonsingular regression step of [L:466,F:179-189] on the retained population basis. -/
theorem gaussian_innovation_step (hm : ∀ j, Measurable (φ j)) (j : ℕ)
    (h₂ : ∀ t ≤ j, MemLp (inp σ φ j t) 2 (choleskyLaw mat tr σ φ j)) :
    let γ := choleskyLaw mat tr σ φ j
    let γ' := choleskyLaw mat tr σ φ (j + 1)
    (∀ t : Fin (j + 1), (∫ u, u (Fin.last j) * u t ∂γ') =
      if cls mat tr j = cls mat tr t then popGram σ φ γ j t else 0) ∧
    (OppositeOrthogonal mat tr σ φ j → (γ.prod (gaussianReal 0 1)).map (stepRow mat tr σ φ γ) = γ') := by
  classical
  let c := cls mat tr
  let γ := choleskyLaw mat tr σ φ j
  let Γ := popGram σ φ γ
  let L := cholRec c Γ
  let S := retained mat tr σ φ γ (c j)
  let C := Programs.Measurable.cStar mat tr σ φ γ
  let A := mv (limStage c σ φ j)
  have hall (t : ℕ) : MemLp (inp σ φ j t) 2 γ := by
    by_cases ht : t ≤ j
    · exact h₂ t ht
    · rw [show inp σ φ j t = 0 from funext fun u => dif_neg ht]
      exact MemLp.zero
  let X := Programs.Measurable.inpL2 hall
  have hΓ : gramB (innerₗ _) X = Γ := Programs.Measurable.gramB_inpL2 hall
  have hrow (a s : Fin (j + 1)) : limStage c σ φ (j + 1) a s = L a s := by
    refine (limStage_eq_cholRec_borel mat tr σ φ hm (j + 1) a s).trans
      (cholRec_congr c a (fun t u ht hu => ?_) s)
    have ha : (a : ℕ) ≤ j := Nat.lt_succ_iff.1 a.isLt
    exact (limGram_succ_borel mat tr σ φ hm (ht.trans ha) (hu.trans ha)).trans
      (limGram_eq_popGram mat tr σ φ hm j t u)
  have hdot (t : ℕ) (ht : t ≤ j) (hc : c j = c t) :
      ∑ s : Fin (j + 1), L j s * L t s = Γ j t := by
    have h := cholesky_inner_of_gram c X (Nat.lt_succ_of_le ht) hc
    rw [hΓ] at h
    exact h
  refine ⟨?_, ?_⟩
  · intro t
    have hi : ∫ u : Fin (j + 1) → ℝ, u (Fin.last j) * u t ∂(choleskyLaw mat tr σ φ (j + 1)) =
        ∑ s : Fin (j + 1), L j s * L t s := by
      rw [choleskyLaw, integral_map (f := fun u : Fin (j + 1) → ℝ => u (Fin.last j) * u t)
        (continuous_mv (limStage c σ φ (j + 1))).measurable.aemeasurable (by fun_prop),
        integral_mv_mul (limStage c σ φ (j + 1)) (Fin.last j) t]
      exact sum_congr rfl fun s _ => by simp only [hrow, Fin.val_last]
    rw [hi]
    change (∑ s : Fin (j + 1), L j s * L t s) = if c j = c t then Γ j t else 0
    split_ifs with hc
    · exact hdot t (Nat.lt_succ_iff.1 t.isLt) hc
    · exact cholRec_inner_ne c Γ hc
  intro ho
  have hS := Programs.Measurable.isUnit_det_gramMat_retained (mat := mat) (tr := tr)
    hall (S := S) (w := c j) (fun _ hi => hi)
  let v := Programs.Measurable.residL2 hall S j
  have horth (t : ℕ) (ht : t < j) (hc : c t = c j) : X t ∈ (ℝ ∙ v)ᗮ := by
    have hret (i : ℕ) (hi : i ∈ S) : X i ∈ (ℝ ∙ v)ᗮ :=
      Submodule.mem_orthogonal_singleton_iff_inner_right.2
        (Programs.Measurable.inner_residL2 hall hS j hi)
    by_cases hp : L t t = 0
    · have hspan := Programs.Measurable.mem_span_retSet_of_pivot_zero (X := X) (c := c) t
        (by
          rw [hΓ]
          exact hp)
      apply (Submodule.span_le.2 ?_) hspan
      rintro _ ⟨i, hi, rfl⟩
      obtain ⟨hit, hic, hip⟩ := hi
      rw [hΓ] at hip
      exact hret i (Programs.Measurable.mem_retained_iff.2 ⟨hit.trans ht, hic.trans hc, hip⟩)
    · exact hret t (Programs.Measurable.mem_retained_iff.2 ⟨ht, hc, hp⟩)
  let D := gsVec (innerₗ _) c X (c j)
  have hD := gsVec_eq (innerₗ _) c X (c j)
  have hcross (t : ℕ) (ht : t ≤ j) (hc : c t = c j) (s : Fin j) (hs : c s = c j) :
      ⟪X t, D s⟫ = L t s := by
    have h := gs_bilin0_cross (B := innerₗ _) (c := c) (X := X)
      Programs.Measurable.innerₗ_symm Programs.Measurable.innerₗ_self_nonneg
      (m := j + 1) D (fun a _ _ => hD a) t (Nat.lt_succ_of_le ht) hc s (s.isLt.trans j.lt_succ_self) hs
    rw [hΓ] at h
    exact h
  have hcoeff (s : Fin j) : L j s = ∑ t ∈ S, C t * L t s := by
    by_cases hs : c (s : ℕ) = c j
    · have hspan := dir_mem_span c X (cholRec c (gramB (innerₗ _) X))
        (fun t => (cholRec c (gramB (innerₗ _) X) t t)⁻¹) D (fun t _ _ => hD t) s s.isLt hs
      have hle : Submodule.span ℝ (Set.range fun t : Fin j => if c t = c j then X t else 0) ≤ (ℝ ∙ v)ᗮ := by
        refine Submodule.span_le.2 ?_
        rintro _ ⟨t, rfl⟩
        show (if c t = c j then X t else 0) ∈ _
        split_ifs with ht
        · exact horth t t.isLt ht
        · exact Submodule.zero_mem _
      have hz := Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hle hspan)
      change ⟪X j - ∑ t ∈ S, C t • X t, D s⟫ = 0 at hz
      rw [inner_sub_left, sum_inner, hcross j le_rfl rfl s hs, sub_eq_zero] at hz
      refine hz.trans (sum_congr rfl fun t ht => ?_)
      obtain ⟨htj, htc, -⟩ := Programs.Measurable.mem_retained_iff.1 ht
      rw [real_inner_smul_left, hcross t htj.le htc s hs]
    · rw [show L j s = 0 from cholRec_eq_zero_of_ne c Γ hs]
      refine (sum_eq_zero fun t ht => ?_).symm
      have hc := (Programs.Measurable.mem_retained_iff.1 ht).2.1
      rw [show L t s = 0 from cholRec_eq_zero_of_ne c Γ (fun h => hs (h.trans hc)), mul_zero]
  have hproj : ∑ t ∈ S, C t * Γ t j = ∑ s : Fin j, L j s * L j s := by
    calc
      _ = ∑ t ∈ S, C t * ∑ s : Fin j, L j s * L t s := by
        refine sum_congr rfl fun t ht => ?_
        obtain ⟨htj, hc, -⟩ := Programs.Measurable.mem_retained_iff.1 ht
        have hi := hdot t htj.le hc.symm
        rw [Fin.sum_univ_castSucc] at hi
        simp only [Fin.val_castSucc, Fin.val_last] at hi
        rw [show L t j = 0 from cholRec_gt c Γ htj, mul_zero, add_zero] at hi
        have hsymm : Γ t j = Γ j t := by simp only [Γ, popGram, mul_comm]
        rw [hsymm, hi]
      _ = _ := by
        simp only [mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun s _ => ?_
        calc
          _ = L j s * ∑ t ∈ S, C t * L t s := by
            rw [mul_sum]
            exact sum_congr rfl fun _ _ => by ring
          _ = _ := congrArg (fun x => L j s * x) (hcoeff s).symm
  have hq : Programs.Measurable.qStar mat tr σ φ γ = (L j j) ^ 2 := by
    calc
      _ = Γ j j - ∑ t ∈ S, C t * Γ t j := Programs.Measurable.integral_resid_sq hall hS j
      _ = _ := by
        rw [hproj, ← hdot j le_rfl rfl, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
  let O := retained mat tr σ φ γ (oppClass mat tr j)
  have hd (t : ℕ) (ht : t ∈ O) :
      Programs.Measurable.dStar mat tr σ φ γ t = 0 := by
    rw [Programs.Measurable.dStar, Programs.Measurable.solveMat, dif_pos ht, Matrix.mulVec, dotProduct]
    exact sum_eq_zero fun i _ => by rw [ho i i.2, mul_zero]
  have hmean0 (u : Fin j → ℝ) :
      ∑ t ∈ O, Programs.Measurable.dStar mat tr σ φ γ t * inp σ φ j t u = 0 :=
    sum_eq_zero fun t ht => by rw [hd t ht, zero_mul]
  have hmean (ξ : Fin j → ℝ) : Programs.Measurable.meanStar mat tr σ φ γ (A ξ) =
      ∑ s : Fin j, L j s * ξ s := by
    rw [Programs.Measurable.meanStar, hmean0, add_zero]
    calc
      _ = ∑ t ∈ S, ∑ s : Fin j, C t * (L t s * ξ s) := by
        refine sum_congr rfl fun t ht => ?_
        have htj := (Programs.Measurable.mem_retained_iff.1 ht).1
        rw [eg_of_lt _ (⟨t, htj⟩ : Fin j)]
        change C t * (∑ s : Fin j, limStage c σ φ j ⟨t, htj⟩ s * ξ s) = _
        rw [mul_sum]
        refine sum_congr rfl fun s _ => ?_
        have h := limStage_eq_cholRec_borel mat tr σ φ hm j ⟨t, htj⟩ s
        exact congrArg (fun x => C t * (x * ξ s))
          (h.trans (cholRec_congr c t (fun a b _ _ => limGram_eq_popGram mat tr σ φ hm j a b) s))
      _ = _ := by
        rw [sum_comm]
        refine sum_congr rfl fun s _ => ?_
        rw [hcoeff s, sum_mul]
        exact sum_congr rfl fun _ _ => by ring
  have hL : 0 ≤ L j j := by
    change 0 ≤ cholRec c Γ j j
    rw [cholRec_diag]
    exact Real.sqrt_nonneg _
  let snoc : (Fin j → ℝ) × ℝ → Fin (j + 1) → ℝ := fun p => Fin.snoc (α := fun _ => ℝ) p.1 p.2
  have hstep : stepRow mat tr σ φ γ ∘ Prod.map A id = mv (limStage c σ φ (j + 1)) ∘ snoc := by
    funext p i
    refine Fin.lastCases ?_ (fun s => ?_) i
    · change Fin.snoc (α := fun _ => ℝ) (A p.1)
        (Programs.Measurable.meanStar mat tr σ φ γ (A p.1) + √(Programs.Measurable.qStar mat tr σ φ γ) * p.2)
        (Fin.last j) = mv (limStage c σ φ (j + 1)) (snoc p) (Fin.last j)
      rw [Fin.snoc_last, hmean, hq, Real.sqrt_sq hL, mv, Fin.sum_univ_castSucc]
      simp only [hrow, Fin.val_last, Fin.val_castSucc, snoc, Fin.snoc_castSucc, Fin.snoc_last]
    · change Fin.snoc (α := fun _ => ℝ) (A p.1) _ (Fin.castSucc s) =
        mv (limStage c σ φ (j + 1)) (snoc p) (Fin.castSucc s)
      rw [Fin.snoc_castSucc, mv_limStage_castSucc, show Fin.init (snoc p) = p.1 by simp only [snoc, Fin.init_snoc]]
  have hA : Measurable A := (continuous_mv _).measurable
  have hsnoc : MeasurePreserving snoc ((stdPi j).prod (gaussianReal 0 1)) (stdPi (j + 1)) :=
    measurePreserving_snocRow j
  change (((stdPi j).map A).prod (gaussianReal 0 1)).map (stepRow mat tr σ φ γ) =
    (stdPi (j + 1)).map (mv (limStage c σ φ (j + 1)))
  rw [prod_map_left _ _ hA,
    Measure.map_map (Programs.Measurable.measurable_stepRow hm γ) (hA.prodMap measurable_id),
    hstep, ← Measure.map_map (continuous_mv _).measurable hsnoc.measurable, hsnoc.map_eq]

theorem regression_law_eq_cholesky (hm : ∀ j, Measurable (φ j)) (k : ℕ)
    (h₂ : ∀ j < k, ∀ t ≤ j, MemLp (inp σ φ j t) 2 (choleskyLaw mat tr σ φ j))
    (ho : ∀ j < k, OppositeOrthogonal mat tr σ φ j) :
    limLaw mat tr σ φ k = choleskyLaw mat tr σ φ k := by
  induction k with
  | zero =>
    have e : mv (limStage (cls mat tr) σ φ 0) =
        fun _ : Fin 0 → ℝ => (Fin.elim0 : Fin 0 → ℝ) := funext fun _ => Subsingleton.elim _ _
    simp [limLaw, choleskyLaw, e, Measure.map_const]
  | succ k ih =>
    have hk := ih (fun j hj => h₂ j (Nat.lt_succ_of_lt hj))
      (fun j hj => ho j (Nat.lt_succ_of_lt hj))
    rw [limLaw, hk]
    exact (gaussian_innovation_step mat tr σ φ hm k (h₂ k k.lt_succ_self)).2 (ho k k.lt_succ_self)

/-- Simultaneous readout sign reversal makes each opposite output times the new residual odd [F:157-165]. -/
theorem opposite_orthogonal_of_parity (hm : ∀ j, Measurable (φ j))
    {k : ℕ} (hφ : ∀ j ≤ k, Programs.Measurable.PolyBounded (φ j)) (rd : Fin m → Bool)
    (hb : BPLike mat tr φ rd (k + 1)) : OppositeOrthogonal mat tr σ φ k := by
  classical
  let γ := choleskyLaw mat tr σ φ k
  let L := limStage (cls mat tr) σ φ k
  let b := oddG mat tr rd
  have hflip (ξ : Fin k → ℝ) : mv L (flipB b ξ) = flipB b (mv L ξ) := by
    funext a
    rw [flipB_apply]
    simp only [mv, mul_sum]
    refine sum_congr rfl fun s _ => ?_
    rw [flipB_apply]
    by_cases h : cls mat tr s = cls mat tr a
    · obtain ⟨hmat, htr⟩ := (cls_eq_iff mat tr).1 h
      have he : b s = b a := by simp only [b, oddG, hmat, htr]
      rw [he]
      ring
    · have hz : L a s = 0 := (limStage_eq_cholRec_borel mat tr σ φ hm k a s).trans
        (cholRec_eq_zero_of_ne (cls mat tr) _ h)
      rw [hz]
      ring
  have hinput (a : ℕ) (ha : a ≤ k) (u : Fin k → ℝ) :
      inp σ φ k a (flipB b u) = pm (tr a) * inp σ φ k a u := by
    unfold inp
    rw [dif_pos ha, dif_pos ha]
    have he : (fun i => flipB b u (Fin.castLE ha i)) =
        flipB b (fun i => u (Fin.castLE ha i)) := rfl
    rw [he, (hb a (Nat.lt_succ_of_le ha)).2]
    cases h : tr a <;> simp [h, pm] <;> ring
  have hres (u : Fin k → ℝ) :
      resStar mat tr σ φ γ (flipB b u) = pm (tr k) * resStar mat tr σ φ γ u := by
    unfold resStar
    rw [hinput k le_rfl, mul_sub, mul_sum]
    refine congrArg (fun x => pm (tr k) * inp σ φ k k u - x) (sum_congr rfl fun a ha => ?_)
    obtain ⟨hak, hc, -⟩ := Programs.Measurable.mem_retained_iff.1 ha
    rw [hinput a hak.le, ((cls_eq_iff mat tr).1 hc).2]
    ring
  change ∀ t ∈ retained mat tr σ φ γ (oppClass mat tr k),
    (∫ u, eg u t * resStar mat tr σ φ γ u ∂γ) = 0
  intro t ht
  obtain ⟨htk, htc, -⟩ := Programs.Measurable.mem_retained_iff.1 ht
  let F (u : Fin k → ℝ) := eg u t * resStar mat tr σ φ γ u
  have hF : Measurable F := (Programs.Measurable.measurable_eg k t).mul
    (Programs.Measurable.measurable_resStar hm)
  let G (ξ : Fin k → ℝ) := F (mv L ξ)
  have hG : Measurable G := hF.comp (continuous_mv L).measurable
  have hLaw : ∫ u, F u ∂γ = ∫ ξ, G ξ ∂(stdPi k) :=
    integral_map (continuous_mv L).measurable.aemeasurable hF.aestronglyMeasurable
  change (∫ u, F u ∂γ) = 0
  rw [hLaw]
  have hmp : MeasurePreserving (flipB b) (stdPi k) (stdPi k) := by
    rw [show flipB b = flipA (univ.filter fun s : Fin k => b s = true) from
      funext (flipB_eq_flipA b)]
    exact flipA_measurePreserving _
  have hodd (ξ : Fin k → ℝ) : G (flipB b ξ) = -G ξ := by
    change eg (mv L (flipB b ξ)) t * resStar mat tr σ φ γ (mv L (flipB b ξ)) = _
    rw [hflip, eg_flipB, hres]
    calc
      _ = (pm (b t) * pm (tr k)) * G ξ := by
        dsimp only [G, F]
        ring
      _ = _ := by rw [pm_opp mat tr φ rd hb htk k.lt_succ_self htc, neg_one_mul]
  have he : ∫ ξ, G ξ ∂(stdPi k) = ∫ ξ, G (flipB b ξ) ∂(stdPi k) := by
    conv_lhs => rw [← hmp.map_eq]
    exact integral_map hmp.measurable.aemeasurable hG.aestronglyMeasurable
  simp_rw [hodd, integral_neg] at he
  linarith only [he]

end TensorEngine.TPCor
