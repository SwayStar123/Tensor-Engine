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
  obtain ⟨hm, ht⟩ := hi
  have hiBP := hBP i (i.isLt.trans k.isLt)
  have hkBP := hBP k k.isLt
  -- A readout label could only be used forward at both steps.
  have hrd : rd (S.mat i) = false := by
    by_contra h
    have hr : rd (S.mat i) = true := by simpa using h
    have hr' : rd (S.mat k) = true := by simpa only [← hm] using hr
    exact ht ((hiBP.1 hr).trans (hkBP.1 hr').symm)
  have hsign : pm (S.tr i) * pm (S.tr k) = -1 := by
    cases h₁ : S.tr i <;> cases h₂ : S.tr k <;> simp_all [pm]
  let W' := S.reflectReadouts rd W
  have hA : matrix S W' (S.mat i) = matrix S W (S.mat i) := by
    funext a b
    simp [matrix, W', Spec.reflectReadouts, hrd]
  -- Restrict the BP identity to the actual input vector of the chosen orientation.
  have hx {c : C} (hc : S.inputClass i = c) :
      (fun a : Fin (N c) => input S N (execute S N W' i) a) =
        fun a : Fin (N c) => pm (S.tr i) * input S N (execute S N W i) a := by
    subst c
    funext a
    exact hiBP.2 N hN W a
  have hout : execute S N W' k i j = pm (S.tr i) * execute S N W k i j := by
    rw [execute_at S N W' i, execute_at S N W i]
    cases htr : S.tr i with
    | false =>
      have he := hx (c := S.source (S.mat i)) (by simp [Spec.inputClass, htr])
      simp only [next, htr, Bool.false_eq_true, if_false, hA]
      rw [he]
      simp [htr, pm]
    | true =>
      have he := hx (c := S.target (S.mat i)) (by simp [Spec.inputClass, htr])
      simp only [htr] at he
      simp only [next, if_pos htr, hA]
      rw [he]
      -- The transpose is linear on valid coordinates and its extension is zero elsewhere.
      unfold eg
      split_ifs
      · exact Ops.linearT_smul _ _ _ _ _
      · exact (mul_zero _).symm
  rw [hout, hkBP.2 N hN W j, mul_mul_mul_comm, hsign, neg_one_mul]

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
  let incl : Fin k → Fin T := Fin.castLE k.isLt.le
  let f (a u : Fin T → ℝ) : ℝ :=
    u (incl i) * (S.σ k * S.φ k (fun b => a (incl b)) (fun t => u (incl t)))
  -- Select the first k entries of each half of the joint test argument.
  let pick : Fin (k.val + k.val) → Fin (T + T) :=
    Fin.append (fun b : Fin k => Fin.castAdd T (incl b)) (fun t : Fin k => Fin.natAdd T (incl t))
  have hφ := Blocks.pl_comp_lin (P.input_pl k k.isLt) (fun w : Fin (T + T) → ℝ => w ∘ pick)
    1 le_rfl rfl (fun w v => by simpa only [one_mul] using pi_norm_comp_le (w - v) pick)
  -- Multiplication by the earlier output coordinate preserves pseudo-Lipschitz regularity.
  have hf := Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord (Fin.natAdd T (incl i))) hφ
  simp only [Function.comp_apply, pick, Fin.append_left, Fin.append_right] at hf
  have hcv := feedback_average_cvp S ρ P hρ n hn (S.inputClass k) f hf
  -- The reverse output lies in the input CDC, so its history coordinate is unmasked.
  have hc : S.outputClass i = S.inputClass k := by
    obtain ⟨hm, ht⟩ := hi
    cases h₁ : S.tr i <;> cases h₂ : S.tr k <;>
      simp [Spec.outputClass, Spec.inputClass, h₁, h₂, hm] <;> exact (ht (h₁.trans h₂.symm)).elim
  have havg (N : C → ℕ) (W : WIdx S N → ℝ) :
      S.feedbackAverage N W T (S.inputClass k) f =
        (∑ j : Fin (N (S.inputClass k)),
          execute S N W k i j * input S N (execute S N W k) j) / N (S.inputClass k) := by
    unfold Spec.feedbackAverage empiricalAverage
    apply congrArg (fun z : ℝ => z / N (S.inputClass k))
    refine Finset.sum_congr rfl fun j _ => ?_
    -- Both histories read each vector at its creation step and each register at its own step.
    simp only [f, incl, input_execute, history, Fin.val_castLE, if_pos hc, execute_at]
  simpa only [havg] using hcv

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
