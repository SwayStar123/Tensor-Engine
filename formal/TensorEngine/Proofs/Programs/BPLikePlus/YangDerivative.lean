import TensorEngine.Proofs.CLT.FirstLayer
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.Measurable.GaussStein
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}

local notation "ν" => S.feedbackHats ρ T
local notation "X" => S.feedbackInput ρ (T := T)
local notation "F" => S.freeze (S.alpha ρ)

/-- Evaluate the frozen input using only the hats preceding its multiplication. -/
def Spec.feedbackUnwinding (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  ((F).stage ρ k).input F k k (Programs.eg u)

theorem feedbackUnwinding_eq (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) :
    X k h = S.feedbackUnwinding ρ k (fun t => h (Fin.castLE k.isLt.le t)) := by
  rw [feedbackInput_eq_stage S ρ, Stage.input_eq F ((F).stage ρ T) k.isLt.le]
  unfold Spec.feedbackUnwinding Stage.input
  apply congrArg (fun z => (F).rowInput z k)
  apply (F).row_congr
  · exact fun i hi j => (F).stage_coef_of_le ρ k.isLt.le hi j
  · intro i hi
    simp [padHats, Programs.eg, hi, hi.trans k.isLt]

/-- Differentiation through the frozen, masked row recursion uses only earlier input maps. -/
theorem feedbackUnwinding_differentiable (k : Fin T)
    (hd : ∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) :
    Differentiable ℝ (S.feedbackUnwinding ρ k) := by
  let a := ((F).stage ρ k).coef
  have hin {t i : ℕ} (hi : i ≤ k.val) (g : (Fin k → ℝ) → Fin t → ℝ)
      (hg : ∀ s, Differentiable ℝ (fun u => g u s)) :
      Differentiable ℝ (fun u => (F).rowInput (g u) i) := by
    let readRow (u : Fin k → ℝ) (s : Fin i) : ℝ :=
      if hs : s.val < t then (if S.outputClass s = S.inputClass i then g u ⟨s, hs⟩ else 0) else 0
    have hread : Differentiable ℝ readRow := by
      apply differentiable_pi.2
      intro s
      unfold readRow
      split_ifs
      all_goals first | exact hg _ | exact differentiable_const _
    exact (hd i hi).comp hread
  have hrow (t : ℕ) : t ≤ k.val → ∀ s : Fin t,
      Differentiable ℝ (fun u : Fin k → ℝ => (F).row a (Programs.eg u) t s) := by
    induction t with
    | zero => exact fun _ s => s.elim0
    | succ t ih =>
      intro ht s
      have htk : t < k.val := ht
      have hprev := ih htk.le
      refine Fin.lastCases ?_ (fun j => ?_) s
      · simp only [Spec.row, Fin.snoc_last, Programs.eg, htk, ↓reduceDIte]
        apply Differentiable.add (differentiable_apply _)
        exact Differentiable.fun_sum fun i _ =>
          (hin (i.isLt.le.trans htk.le) _ hprev).const_mul (a t i)
      · simpa only [Spec.row, Fin.snoc_castSucc] using hprev j
  exact hin (i := k) le_rfl _ (hrow k le_rfl)

/-- The prefix PL estimate in the finite hat coordinates used for the expected partials. -/
theorem feedbackUnwinding_pl (P : FeedbackPLProgram S T L p) (k : Fin T) :
    ∃ L' p', Limits.PseudoLipschitz (S.feedbackUnwinding ρ k) L' p' := by
  obtain ⟨K, e, hp⟩ := (F).exists_prefixPL_rowInput (P.freeze_pl _) ((F).stage ρ k).coef
    k.isLt.le (le_refl k.val) k.isLt
  have hK := hp.nonneg
  let n : ℝ := k.val
  have hn : 0 ≤ n := Nat.cast_nonneg _
  have hd (u v : Fin k → ℝ) : ∑ s : Fin k, |Programs.eg u s - Programs.eg v s| ≤ n * ‖u - v‖ := by
    simpa [Programs.eg, n] using Limits.sum_abs_comp_le id u v
  have hs (u : Fin k → ℝ) : ∑ s : Fin k, |Programs.eg u s| ≤ n * ‖u‖ := by
    simpa [Programs.eg] using hd u 0
  refine ⟨K * (1 + n) ^ e * n, e, fun u v => (hp.1 (Programs.eg u) (Programs.eg v)).trans ?_⟩
  have hb : 1 + ∑ s : Fin k, |Programs.eg u s| + ∑ s : Fin k, |Programs.eg v s| ≤
      (1 + n) * (1 + ‖u‖ + ‖v‖) := by nlinarith [hs u, hs v, norm_nonneg u, norm_nonneg v]
  calc
    _ ≤ K * ((1 + n) * (1 + ‖u‖ + ‖v‖)) ^ e * (n * ‖u - v‖) :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb e) hK)
        (hd u v) (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)
    _ = _ := by
      rw [mul_pow]
      ring

/-- The expected partial in TP3 [A:338] for an unwinding in the earlier hats. -/
def Spec.hatPartial (k : Fin T) (Φ : (Fin k → ℝ) → ℝ) (i : Fin k) : ℝ :=
  ∫ h, fderiv ℝ Φ (fun t => h (Fin.castLE k.isLt.le t)) (Pi.single i 1) ∂ν

/-- Stein's formula for a PL unwinding under the possibly singular CDC hat law. -/
theorem feedback_hat_stein (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) :
    (∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) =
      ∑ j : Fin k, ((S.freeze (S.alpha ρ)).stage ρ T).cov i j * S.hatPartial ρ k Φ j := by
  classical
  let e : Fin k → Fin T := Fin.castLE k.isLt.le
  let R := ((F).stage ρ T).hatCov T
  let A := CFC.sqrt R
  let B : Matrix (Fin k) (Fin T) ℝ := fun j s => A (e j) s
  -- H produces all hats from standard normals, and G retains the rows read by Φ.
  let H : (Fin T → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin T) :=
    (Matrix.toEuclideanCLM (𝕜 := ℝ) A).comp (EuclideanSpace.equiv (Fin T) ℝ).symm.toContinuousLinearMap
  let pr : EuclideanSpace ℝ (Fin T) →L[ℝ] (Fin k → ℝ) :=
    ContinuousLinearMap.pi fun j => EuclideanSpace.proj (e j)
  let G : (Fin T → ℝ) →L[ℝ] (Fin k → ℝ) := B.mulVecLin.toContinuousLinearMap
  have hmap : ν = (Programs.stdPi T).map H :=
    Programs.Measurable.multivariateGaussian_eq_map_stdPi R
  -- The expected partials pull back along the same map, even for singular R.
  have hpartial (j : Fin k) : S.hatPartial ρ k Φ j =
      ∫ ξ, fderiv ℝ Φ (G ξ) (Pi.single j 1) ∂Programs.stdPi T := by
    change (∫ h, fderiv ℝ Φ (pr h) (Pi.single j 1) ∂ν) = _
    have hm : Measurable (fun h => fderiv ℝ Φ (pr h) (Pi.single j 1)) :=
      (measurable_fderiv_apply_const ℝ Φ (Pi.single j 1)).comp pr.continuous.measurable
    rw [hmap]
    exact integral_map H.continuous.aemeasurable hm.aestronglyMeasurable
  obtain ⟨K, q, hpl⟩ := CLT.pseudoLipschitz_comp_mulVec hp B
  change Limits.PseudoLipschitz (fun ξ => Φ (G ξ)) K q at hpl
  -- A derivative in noise coordinate s differentiates Φ along column s of B.
  have hstein (s : Fin T) : (∫ ξ, ξ s * Φ (G ξ) ∂Programs.stdPi T) =
      ∑ j : Fin k, B j s * S.hatPartial ρ k Φ j := by
    have hcol : G (Pi.single s 1) = ∑ j : Fin k, B j s • (Pi.single j (1 : ℝ) : Fin k → ℝ) := by
      funext j
      change (B *ᵥ Pi.single s 1) j = _
      rw [Matrix.mulVec_single_one]
      simp [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.single_apply, mul_ite, Matrix.col_apply]
    have hder (ξ : Fin T → ℝ) : fderiv ℝ (fun z => Φ (G z)) ξ (Pi.single s 1) =
        ∑ j : Fin k, B j s * fderiv ℝ Φ (G ξ) (Pi.single j 1) := by
      change fderiv ℝ (Φ ∘ G) ξ _ = _
      rw [((hd (G ξ)).hasFDerivAt.comp ξ G.hasFDerivAt).fderiv, ContinuousLinearMap.comp_apply, hcol,
        map_sum]
      simp only [map_smul, smul_eq_mul]
    rw [Programs.stein_stdPi_pl s hpl (hd.comp G.differentiable)]
    simp_rw [hder, hpartial]
    rw [integral_finsetSum _ fun j _ =>
      (Programs.GenX.integrable_fderiv_comp_clm hp G (Pi.single j 1)).const_mul (B j s)]
    simp_rw [integral_const_mul]
  -- Inner products of the restricted square-root rows recover the stage covariance.
  have hR : R.PosSemidef := (F).stage_posSemidef ρ (P.freeze_pl _) hρ le_rfl
  have hAA : A * A = R := CFC.sqrt_mul_sqrt_self R hR.nonneg
  -- Convert square-root nonnegativity to matrix positive semidefiniteness.
  have hHerm : A.IsHermitian :=
    (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg R)).isHermitian
  have hcov (j : Fin k) : (∑ s, B i s * B j s) = R (e i) (e j) := by
    calc
      _ = ∑ s, A (e i) s * A s (e j) := by
        refine Finset.sum_congr rfl fun s _ => congrArg (A (e i) s * ·) ?_
        simpa only [star_trivial] using hHerm.apply s (e j)
      _ = R (e i) (e j) := congrArg (fun M : Matrix (Fin T) (Fin T) ℝ => M (e i) (e j)) hAA
  change _ = ∑ j : Fin k, R (e i) (e j) * S.hatPartial ρ k Φ j
  calc
    _ = ∫ h, h (e i) * Φ (pr h) ∂ν :=
      integral_congr_ae (hu.mono fun h hh => congrArg (h (e i) * ·) hh)
    _ = ∫ ξ, G ξ i * Φ (G ξ) ∂Programs.stdPi T := by
      have hm : Measurable (fun h : EuclideanSpace ℝ (Fin T) => h (e i) * Φ (pr h)) :=
        (EuclideanSpace.proj (e i)).continuous.measurable.mul
          (hd.continuous.measurable.comp pr.continuous.measurable)
      rw [hmap]
      exact integral_map H.continuous.aemeasurable hm.aestronglyMeasurable
    _ = ∑ s, B i s * ∫ ξ, ξ s * Φ (G ξ) ∂Programs.stdPi T := by
      -- Expand the i-th hat before integrating against each standard coordinate.
      have hexpand (ξ : Fin T → ℝ) : G ξ i * Φ (G ξ) = ∑ s, B i s * (ξ s * Φ (G ξ)) := by
        change (∑ s, B i s * ξ s) * Φ (G ξ) = _
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun s _ => mul_assoc _ _ _
      simp_rw [hexpand]
      rw [integral_finsetSum _ fun s _ => (Programs.GenX.integrable_coord_mul_pl s hpl).const_mul (B i s)]
      simp_rw [integral_const_mul]
    _ = _ := by
      simp_rw [hstein, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← hcov j, Finset.sum_mul]
      exact Finset.sum_congr rfl fun s _ => (mul_assoc _ _ _).symm

/-- The derivative coefficients solve the reverse normal equations with the current orientation's variance. -/
theorem feedback_partial_normal (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) (hi : S.reverse k i) :
    (∫ h, X (Fin.castLE k.isLt.le i) h *
      (∑ j : Fin k, if S.reverse k j then S.hatScale ρ k * S.hatPartial ρ k Φ j *
        X (Fin.castLE k.isLt.le j) h else 0) ∂ν) =
      (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν := by
  let e : Fin k → Fin T := Fin.castLE k.isLt.le
  let w (j : Fin k) : ℝ := if S.reverse k j then S.hatScale ρ k * S.hatPartial ρ k Φ j else 0
  have hm (t : Fin T) : MemLp (X t) 2 ν := by
    rw [funext (feedbackInput_eq_stage S ρ t)]
    exact TransposeBounds.memLp_input F ρ (P.freeze_pl _) t.isLt
  -- Since i is reverse to k, its covariance row is supported on that reverse class.
  have hcov (j : Fin k) : ((F).stage ρ T).cov i j = if S.reverse k j then
      S.hatScale ρ i * ∫ h, X (e i) h * X (e j) h ∂ν else 0 := by
    have hclass : S.sameClass (e i) (e j) ↔ S.reverse k j :=
      S.sameClass_iff_of_reverse (l := j) hi
    have hc := feedback_hat_cov S ρ P hρ (e i) (e j)
    simp only [hclass] at hc
    -- The matrix entry uses the same instruction numbers after embedding the prefix.
    simpa only [Stage.hatCov, Matrix.of_apply, e, Fin.val_castLE] using hc
  -- The inverse aspect converts the reverse hat variance to the current one.
  have hscale : (S.aspect ρ k)⁻¹ * S.hatScale ρ i = S.hatScale ρ k := by
    rw [S.hatScale_of_reverse ρ hi, Spec.aspect, Spec.revScale, Spec.hatScale, inv_div]
    apply div_mul_div_cancel₀
    exact (hρ (S.outputClass k)).ne'
  calc
    _ = ∫ h, ∑ j : Fin k, w j * (X (e i) h * X (e j) h) ∂ν := by
      refine integral_congr_ae (ae_of_all _ fun h => ?_)
      -- Evaluate the integrands at h before distributing the input over the masked sum.
      change X (e i) h * (∑ j : Fin k, if S.reverse k j then
        S.hatScale ρ k * S.hatPartial ρ k Φ j * X (e j) h else 0) =
        ∑ j : Fin k, w j * (X (e i) h * X (e j) h)
      rw [mul_sum]
      refine sum_congr rfl fun j _ => ?_
      simpa only [w, ite_mul, zero_mul] using mul_left_comm (X (e i) h) (w j) (X (e j) h)
    -- Each weighted product is integrable because both inputs are in L².
    _ = ∑ j : Fin k, ∫ h, w j * (X (e i) h * X (e j) h) ∂ν :=
      integral_finsetSum (f := fun j h => w j * (X (e i) h * X (e j) h)) univ
        fun j _ => ((hm (e i)).integrable_mul (hm (e j))).const_mul (w j)
    _ = ∑ j : Fin k, w j * ∫ h, X (e i) h * X (e j) h ∂ν :=
      sum_congr rfl fun j _ => integral_const_mul (w j) (fun h => X (e i) h * X (e j) h)
    -- Stein's identity gives the same sum after the variance conversion on each entry.
    _ = _ := by
      rw [feedback_hat_stein S ρ P hρ k Φ hd hp hu i, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [hcov j]
      by_cases hj : S.reverse k j
      · simp only [w, if_pos hj]
        rw [← hscale]
        ring
      · simp only [w, if_neg hj, zero_mul, mul_zero]

/-- P71 Theorem 1's frozen law satisfies TP3 defn:ZVarDim [A:338] for every differentiable PL unwinding. -/
theorem feedback_dot_of_unwinding (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) :
    S.feedbackDot ρ k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k Φ j * X (Fin.castLE k.isLt.le j) h else 0 :=
  (feedback_dot_unique S ρ P hρ k (fun j => S.hatScale ρ k * S.hatPartial ρ k Φ j) _
    (fun _ => rfl) (feedback_partial_normal S ρ P hρ k Φ hd hp hu)).symm

/-- Smooth frozen row maps give TP3's expected-partial formula [A:338] using the program's own unwinding. -/
theorem cdc_plus_zdot_derivative (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (hd : ∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) :
    S.feedbackDot ρ k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k (S.feedbackUnwinding ρ k) j * X (Fin.castLE k.isLt.le j) h else 0 := by
  obtain ⟨L', p', hpl⟩ := feedbackUnwinding_pl S ρ P k
  exact feedback_dot_of_unwinding S ρ P hρ k _ (feedbackUnwinding_differentiable S ρ k hd) hpl
    (ae_of_all _ (feedbackUnwinding_eq S ρ k))

end TensorEngine.VardimReal
