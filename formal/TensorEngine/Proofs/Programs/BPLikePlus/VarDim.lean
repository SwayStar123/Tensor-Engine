import Mathlib.Probability.HasLaw
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.BPLikePlus.Parity
import TensorEngine.Proofs.Programs.Initial.Defs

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
  let Y (m : ℕ) (W : WIdx S (n m) → ℝ) : ℝ := (∑ j : Fin (n m (S.inputClass k)),
    execute S (n m) W k i j * input S (n m) (execute S (n m) W k) j) / n m (S.inputClass k)
  let a := ∫ h, S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le i) * X k h ∂ν
  have hY : CvP (fun m => law S (n m)) Y a := output_input_cvp S ρ P hρ n hn k i hi
  -- Each reflected weight coordinate still has the standard Gaussian law.
  have hflip (m : ℕ) : MeasurePreserving (S.reflectReadouts rd (N := n m))
      (law S (n m)) (law S (n m)) := by
    unfold Spec.reflectReadouts law
    apply measurePreserving_pi (fun _ : WIdx S (n m) => gaussianReal 0 1)
      (fun _ : WIdx S (n m) => gaussianReal 0 1) (f := fun z (x : ℝ) => if rd z.1 then -x else x)
    intro z
    cases rd z.1 with
    | false => exact MeasurePreserving.id _
    | true => exact ⟨measurable_neg, by simpa only [neg_zero] using (gaussianReal_map_neg (μ := 0) (v := 1))⟩
  have href : CvP (fun m => law S (n m)) (fun m W => Y m (S.reflectReadouts rd W)) a :=
    CvP.transport (fun m => (hflip m).measurable) (fun m => (hflip m).map_eq) hY
  -- Once all CDCs have positive width, reflection negates every summand of the average.
  obtain ⟨_, hbal⟩ := eventually_balanced hρ hn
  have hodd : CvP (fun m => law S (n m)) (fun m W => -Y m W) a := by
    refine CvP.congr_ae ?_ href
    filter_upwards [hbal] with m hm
    obtain ⟨_, hB⟩ := hm
    exact Eventually.of_forall fun W => by
      simp only [Y, reflected_output_input S rd hBP k i hi (n m) hB.pos W, Finset.sum_neg_distrib, neg_div]
  -- Negation is continuous, so the same statistic has limits a and -a.
  have he : a = -a := CvP.unique hodd (hY.comp (fun x : ℝ => -x) continuous_neg.continuousAt)
  change a = 0
  linarith only [he]

/-- With orthogonal opposite outputs each cross vector vanishes before taking its pseudoinverse. -/
theorem feedback_coef_zero (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hz : ∀ (k : Fin T) (i : Fin k), S.reverse k i →
      (∫ h, S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le i) * X k h ∂ν) = 0) :
    ∀ k : Fin T, ((F).stage ρ k).coefVec F ρ k = 0 := by
  have hH : HatLaw ν (((F).stage ρ T).hatCov T) id := ⟨measurable_id, Measure.map_id⟩
  -- The terminal and stage-k inputs use the same coefficients on the first k rows.
  have hinput (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) :
      ((F).stage ρ k).input F k k (padHats h) = X k h := by
    rw [feedbackInput_eq_stage S ρ k h, ((F).stage ρ T).input_eq F k.isLt.le]
    unfold Stage.input
    apply congrArg (fun z : Fin k → ℝ => (F).rowInput z k)
    exact (F).row_congr (fun _ ht j => ((F).stage_coef_of_le ρ k.isLt.le ht j).symm) (fun _ _ => rfl)
  intro k
  induction k using WellFoundedLT.induction with
  | _ k ih =>
    have hb : ((F).stage ρ k).cross F k = 0 := by
      funext i
      change ((F).stage ρ k).cross F k i = 0
      by_cases hi : S.reverse k i
      · let j := Fin.castLE k.isLt.le i
        have hj : ((F).stage ρ j).coefVec F ρ j = 0 := ih j i.isLt
        -- A reverse use writes to the CDC read by k.
        have hc : S.outputClass j = S.inputClass k := by
          change S.outputClass i = S.inputClass k
          obtain ⟨hm, ht⟩ := hi
          simp only [Spec.outputClass, Spec.inputClass, hm]
          revert ht
          cases S.tr i <;> cases S.tr k <;> simp
        -- The earlier fit is zero, so its output in this CDC is the hat itself.
        have hout (h : EuclideanSpace ℝ (Fin T)) : S.feedbackRow ρ T (S.inputClass k) h j = h j := by
          simpa only [Spec.feedbackDot, hc, hj, Pi.zero_apply, zero_mul, ite_self, Finset.sum_const_zero,
            sub_eq_zero] using feedback_dot_fit S ρ P hρ j h
        -- Evaluate the stage cross moment under the final hat law and apply orthogonality.
        calc
          ((F).stage ρ k).cross F k i =
              ∫ h, padHats h i * ((F).stage ρ k).input F k k (padHats h) ∂ν :=
            (F).cross_coupling ρ (P.freeze_pl _) hρ k.isLt k.isLt.le le_rfl hH i hi
          _ = ∫ h, S.feedbackRow ρ T (S.inputClass k) h j * X k h ∂ν := by
            apply integral_congr_ae
            exact Eventually.of_forall fun h => by
              have hpad : padHats h i = h j := dif_pos j.isLt
              rw [hpad, hinput k h, hout h]
          _ = 0 := hz k i hi
      · exact if_neg (show ¬ (F).reverse k i from hi)
    -- The pseudoinverse sends the zero cross vector to zero, including at singular stages.
    rw [Stage.coefVec, hb, Matrix.mulVec_zero, smul_zero]

/-- The covariance of the class-c Gaussian, padded by zero on the other CDCs. -/
def Spec.classCov (T : ℕ) (c : C) : Matrix (Fin T) (Fin T) ℝ := Matrix.of fun i j =>
  if S.outputClass i = c ∧ S.outputClass j = c then ((S.freeze (S.alpha ρ)).stage ρ T).cov i j else 0

/-- Zero corrections identify each executed limit row with the centered Gaussian of its CDC. -/
theorem feedback_class_law (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hz : ∀ k : Fin T, ((F).stage ρ k).coefVec F ρ k = 0) (c : C) :
    (S.classCov ρ T c).PosSemidef ∧ HasLaw (S.feedbackRow ρ T c) (IV.ivRow 0 (S.classCov ρ T c)) ν := by
  sorry

/-- The Gaussian covariance uses input-class expectations and the transpose variance in eqn:extendedMuSigmaCDC. -/
theorem feedback_class_covariance (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hlaw : ∀ c, HasLaw (S.feedbackRow ρ T c) (IV.ivRow 0 (S.classCov ρ T c)) ν)
    (c : C) (i j : Fin T) :
    S.classCov ρ T c i j = if S.outputClass i = c ∧ S.sameClass i j then
      S.hatScale ρ i * ∫ u, (S.σ i * S.φ i (fun b => S.alpha ρ b) (fun t => u (Fin.castLE i.isLt.le t))) *
        (S.σ j * S.φ j (fun b => S.alpha ρ b) (fun t => u (Fin.castLE j.isLt.le t)))
        ∂(IV.ivRow 0 (S.classCov ρ T (S.inputClass i))) else 0 := by
  sorry

end TensorEngine.VardimReal
