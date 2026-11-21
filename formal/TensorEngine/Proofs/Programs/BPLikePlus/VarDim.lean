import Mathlib.Probability.HasLaw
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.BPLikePlus.Parity
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.TransposeBounds.Limit

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- Flip all entries of each matrix label designated as a readout. -/
def Spec.reflectReadouts (rd : Fin S.M → Bool) {N : C → ℕ} (W : WIdx S N → ℝ) : WIdx S N → ℝ :=
  fun i => if rd i.1 then -W i else W i

/-- TP2 defn:BPlike on CDC inputs with the actual moments recomputed after the readout reflection. -/
def Spec.BPLikeFeedback (rd : Fin S.M → Bool) (T : ℕ) : Prop :=
  ∀ k < T, (rd (S.mat k) = true → S.tr k = false) ∧
    ∀ (N : C → ℕ), (∀ c, 0 < N c) → ∀ (W : WIdx S N → ℝ) (j : Fin (N (S.inputClass k))),
      input S N (execute S N (S.reflectReadouts rd W) k) j =
        pm (S.tr k) * input S N (execute S N W k) j

/-- A signed scalar average transforms in its own CDC before it is broadcast to a later input. -/
theorem Spec.bplikeFeedback_of_signed (rd : Fin S.M → Bool) (scalarOdd : ℕ → Bool) (T : ℕ)
    (hrd : ∀ k < T, rd (S.mat k) = true → S.tr k = false)
    (hp : SignedMomentFeedback (width := id) S.φ S.ψ (oddG S.mat S.tr rd) scalarOdd S.tr T) :
    S.BPLikeFeedback rd T := by
  sorry

/-- Opposite-orientation mixed empirical products are odd even when a moment changes under reflection. -/
theorem reflected_output_input (rd : Fin S.M → Bool) {T : ℕ} (hBP : S.BPLikeFeedback rd T)
    (k : Fin T) (i : Fin k) (hi : S.reverse k i) (N : C → ℕ) (hN : ∀ c, 0 < N c) (W : WIdx S N → ℝ)
    (j : Fin (N (S.inputClass k))) :
    execute S N (S.reflectReadouts rd W) k i j * input S N (execute S N (S.reflectReadouts rd W) k) j =
      -(execute S N W k i j * input S N (execute S N W k) j) := by
  sorry

variable (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}
local notation "ν" => S.feedbackHats ρ T
local notation "X" => S.feedbackInput ρ (T := T)
local notation "F" => S.freeze (S.alpha ρ)

/-- Evaluate the simplified ⁺ test with the executed scalar registers and the row from its own CDC. -/
def Spec.feedbackAverage (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (c : C)
    (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : ℝ :=
  empiricalAverage S N (execute S N W k) c (f (fun b => outMoment S N W b))

/-- P71 Lemma 11 and Proposition 12 transfer a jointly PL test of the registers and a CDC row. -/
theorem feedback_average_cvp [Fintype C] (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ}
    (hf : Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
      f (fun b => w (Fin.castAdd T b)) (fun t => w (Fin.natAdd T t))) Lf pf) :
    CvP (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f)
      (∫ h, f (fun b => S.alpha ρ b) (S.feedbackRow ρ T c h) ∂ν) := by
  sorry

/-- P71 Proposition 12 transfers the mixed output-input statistic to the final hat law. -/
theorem output_input_cvp [Fintype C] (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (k : Fin T) (i : Fin k) (hi : S.reverse k i) :
    CvP (fun m => law S (n m)) (fun m W => (∑ j : Fin (n m (S.inputClass k)),
      execute S (n m) W k i j * input S (n m) (execute S (n m) W k) j) / n m (S.inputClass k))
      (∫ h, S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le i) * X k h ∂ν) := by
  sorry

/-- A law-preserving readout flip forces the deterministic limit of every opposite product to vanish. -/
theorem feedback_opposite_orthogonal [Fintype C] (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (rd : Fin S.M → Bool) (hBP : S.BPLikeFeedback rd T) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (k : Fin T) (i : Fin k) (hi : S.reverse k i) :
    (∫ h, S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le i) * X k h ∂ν) = 0 := by
  sorry

/-- With orthogonal opposite outputs each cross vector vanishes before taking its pseudoinverse. -/
theorem feedback_coef_zero (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hz : ∀ (k : Fin T) (i : Fin k), S.reverse k i →
      (∫ h, S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le i) * X k h ∂ν) = 0) :
    ∀ k : Fin T, ((F).stage ρ k).coefVec F ρ k = 0 := by
  sorry

/-- The covariance of the class-c Gaussian, padded by zero on the other CDCs. -/
def Spec.classCov (T : ℕ) (c : C) : Matrix (Fin T) (Fin T) ℝ := Matrix.of fun i j =>
  if S.outputClass i = c ∧ S.outputClass j = c then ((S.freeze (S.alpha ρ)).stage ρ T).cov i j else 0

/-- Zero corrections identify each executed limit row with the centered Gaussian of its CDC. -/
theorem feedback_class_law (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hz : ∀ k : Fin T, ((F).stage ρ k).coefVec F ρ k = 0) (c : C) :
    (S.classCov ρ T c).PosSemidef ∧ HasLaw (S.feedbackRow ρ T c) (IV.ivRow 0 (S.classCov ρ T c)) ν := by
  let K := ((F).stage ρ T).hatCov T
  have hK : K.PosSemidef := (F).stage_posSemidef ρ (P.freeze_pl _) hρ le_rfl
  let mask (k : Fin T) : ℝ := if S.outputClass k = c then 1 else 0
  let D := Matrix.diagonal mask
  -- Each coefficient in the final stage retains the value set at its own instruction.
  have hcoef (k : Fin T) (t : Fin k) : ((F).stage ρ T).coef k t = 0 := by
    rw [(F).stage_coef_of_le ρ (Nat.succ_le_of_lt k.isLt) (Nat.lt_succ_self k.val) t]
    simp only [Spec.stage, Stage.step, if_pos rfl, dif_pos t.isLt, hz k, Pi.zero_apply]
  -- The correction sum vanishes, leaving precisely the hats selected by D.
  have hrow (h : EuclideanSpace ℝ (Fin T)) : S.feedbackRow ρ T c h = D *ᵥ h.ofLp := by
    funext k
    change (if S.outputClass k = c then (F).row ((F).stage ρ T).coef (padHats h) T k else 0) = _
    rw [TransposeBounds.row_entry F _ _ k.isLt]
    by_cases hk : S.outputClass k = c <;>
      simp [D, mask, Matrix.mulVec_diagonal, hk, hcoef k, padHats, k.isLt]
  let A := D * CFC.sqrt K
  -- Masking the square root keeps exactly the class block of its Gram matrix.
  have hAA : A * Aᵀ = S.classCov ρ T c := by
    calc
      A * Aᵀ = D * (CFC.sqrt K * (CFC.sqrt K)ᵀ) * D := by
        dsimp only [A]
        rw [Matrix.transpose_mul, show Dᵀ = D from Matrix.diagonal_transpose mask]
        simp only [Matrix.mul_assoc]
      _ = D * K * D := by rw [CLT.sqrt_mul_transpose hK]
      _ = S.classCov ρ T c := by
        ext i j
        by_cases hi : S.outputClass i = c <;> by_cases hj : S.outputClass j = c <;>
          simp [D, mask, Matrix.mul_diagonal, Matrix.diagonal_mul, K, Stage.hatCov, Spec.classCov, hi, hj]
  have hof : Measurable (WithLp.ofLp : EuclideanSpace ℝ (Fin T) → (Fin T → ℝ)) := by fun_prop
  have hm : Measurable (S.feedbackRow ρ T c) := by
    rw [funext hrow]
    exact (Blocks.measurable_mulVec D).comp hof
  refine ⟨hAA ▸ Blocks.posSemidef_mul_transpose A, hm.aemeasurable, ?_⟩
  -- Represent both Gaussians on the same standard vector and compose their linear maps.
  have hsrc := Blocks.rows_gauss (CFC.sqrt K)
  rw [CLT.sqrt_mul_transpose hK] at hsrc
  change (multivariateGaussian 0 K).map (S.feedbackRow ρ T c) =
    (multivariateGaussian 0 (S.classCov ρ T c)).map WithLp.ofLp
  rw [← hsrc, ← hAA, ← Blocks.rows_gauss A,
    Measure.map_map hm (Blocks.matCLM (CFC.sqrt K)).continuous.measurable,
    Measure.map_map hof (Blocks.matCLM A).continuous.measurable]
  congr 1
  funext g
  change S.feedbackRow ρ T c (Blocks.matCLM (CFC.sqrt K) g) = (Blocks.matCLM A g).ofLp
  rw [hrow]
  exact Matrix.mulVec_mulVec g.ofLp D (CFC.sqrt K)

/-- The Gaussian covariance uses input-class expectations and the transpose variance in eqn:extendedMuSigmaCDC. -/
theorem feedback_class_covariance (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hlaw : ∀ c, HasLaw (S.feedbackRow ρ T c) (IV.ivRow 0 (S.classCov ρ T c)) ν)
    (c : C) (i j : Fin T) :
    S.classCov ρ T c i j = if S.outputClass i = c ∧ S.sameClass i j then
      S.hatScale ρ i * ∫ u, (S.σ i * S.φ i (fun b => S.alpha ρ b) (fun t => u (Fin.castLE i.isLt.le t))) *
        (S.σ j * S.φ j (fun b => S.alpha ρ b) (fun t => u (Fin.castLE j.isLt.le t)))
        ∂(IV.ivRow 0 (S.classCov ρ T (S.inputClass i))) else 0 := by
  -- P71's frozen stage already gives the joint second moment under the final hat law.
  have hcov := (F).stage_cov_eq ρ (P.freeze_pl _) hρ le_rfl i.isLt j.isLt
  change ((F).stage ρ T).cov i j = (if S.sameClass i j then S.hatScale ρ i *
    ∫ h, ((F).stage ρ T).input F T i (padHats h) * ((F).stage ρ T).input F T j (padHats h) ∂ν else 0) at hcov
  change (if S.outputClass i = c ∧ S.outputClass j = c then ((F).stage ρ T).cov i j else 0) = _
  rw [hcov]
  by_cases hij : S.sameClass i j
  · -- Equal labels and orientations give the same input and output CDCs.
    have hin : S.inputClass j = S.inputClass i := by
      simp only [Spec.inputClass, hij.1, hij.2]
    have hout : S.outputClass j = S.outputClass i := by
      simp only [Spec.outputClass, hij.1, hij.2]
    by_cases hi : S.outputClass i = c
    · rw [if_pos (And.intro hi (hout.trans hi)), if_pos hij, if_pos (And.intro hi hij)]
      let f (k : Fin T) (u : Fin T → ℝ) :=
        S.σ k * S.φ k (fun b => S.alpha ρ b) (fun t => u (Fin.castLE k.isLt.le t))
      have hf (k : Fin T) : Continuous (f k) := by
        have hp : Continuous (fun u : Fin T → ℝ =>
            ((fun b : Fin k => S.alpha ρ b), fun t : Fin k => u (Fin.castLE k.isLt.le t))) := by fun_prop
        exact (P.continuous_input k.isLt).comp hp
      -- On each prefix the stage mask selects exactly the coordinates of the common input CDC.
      have hread (k : Fin T) (hk : S.inputClass k = S.inputClass i) (h : EuclideanSpace ℝ (Fin T)) :
          ((F).stage ρ T).input F T k (padHats h) = f k (S.feedbackRow ρ T (S.inputClass i) h) := by
        apply congrArg (fun u : Fin k → ℝ => S.σ k * S.φ k (fun b => S.alpha ρ b) u)
        funext t
        change (if ht : t.val < T then (if S.outputClass t = S.inputClass k then
          (F).row ((F).stage ρ T).coef (padHats h) T ⟨t.val, ht⟩ else 0) else 0) = _
        rw [dif_pos (t.isLt.trans k.isLt), hk]
      -- Push the product forward once, preserving the dependence between its two factors.
      simp_rw [hread i rfl, hread j hin]
      exact congrArg (S.hatScale ρ i * ·)
        ((hlaw (S.inputClass i)).integral_comp ((hf i).mul (hf j)).aestronglyMeasurable)
    · simp [hout, hi]
  · simp [hij]

end TensorEngine.VardimReal
