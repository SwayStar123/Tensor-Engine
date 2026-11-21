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

private lemma input_signed {rd : Fin S.M → Bool} {scalarOdd : ℕ → Bool} {T k : ℕ}
    (hp : SignedMomentFeedback (width := id) S.φ S.ψ (oddG S.mat S.tr rd) scalarOdd S.tr T)
    (hk : k < T) (N : C → ℕ) {G G' : Fin k → ℕ → ℝ}
    (hG : ∀ (t : Fin k) i, G' t i = pm (oddG S.mat S.tr rd t) * G t i) (i : ℕ) :
    input S N G' i = pm (S.tr k) * input S N G i := by
  -- Masking a prefix to a CDC commutes with its coordinate signs, including the padded zeros.
  have hrow (b : ℕ) (hb : b ≤ k) (c : C) (j : ℕ) :
      history S c (fun t : Fin b => G' (Fin.castLE hb t)) j =
        flipB (oddG S.mat S.tr rd) (history S c (fun t : Fin b => G (Fin.castLE hb t)) j) := by
    funext t
    rw [flipB_apply]
    by_cases ht : S.outputClass t = c
    · simpa only [history, if_pos ht] using hG (Fin.castLE hb t) j
    · simp only [history, if_neg ht, mul_zero]
  -- The register sign is constant across the rows of the moment's own CDC.
  have hm (b : ℕ) : b < k → moments S N G' b = pm (scalarOdd b) * moments S N G b := by
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      have hprev : (fun t : Fin b => moments S N G' t) =
          flipB scalarOdd (fun t : Fin b => moments S N G t) := by
        funext t
        rw [flipB_apply]
        exact ih t t.isLt (t.isLt.trans hb)
      conv_lhs => rw [moments, dif_pos hb.le]
      conv_rhs => rw [moments, dif_pos hb.le]
      simp only [hprev, hrow b hb.le, hp.2 b (hb.trans hk), ← Finset.mul_sum, mul_div_assoc]
  have hregs : (fun b : Fin k => moments S N G' b) = flipB scalarOdd (fun b : Fin k => moments S N G b) := by
    funext b
    rw [flipB_apply]
    exact hm b b.isLt
  have hfull : history S (S.inputClass k) G' i =
      flipB (oddG S.mat S.tr rd) (history S (S.inputClass k) G i) := hrow k le_rfl _ i
  unfold input
  rw [hregs, hfull, hp.1 k hk]
  exact mul_left_comm _ _ _

/-- A signed scalar average transforms in its own CDC before it is broadcast to a later input. -/
theorem Spec.bplikeFeedback_of_signed (rd : Fin S.M → Bool) (scalarOdd : ℕ → Bool) (T : ℕ)
    (hrd : ∀ k < T, rd (S.mat k) = true → S.tr k = false)
    (hp : SignedMomentFeedback (width := id) S.φ S.ψ (oddG S.mat S.tr rd) scalarOdd S.tr T) :
    S.BPLikeFeedback rd T := by
  intro k hk
  refine ⟨hrd k hk, ?_⟩
  intro N _ W j
  have hrun (a : ℕ) : a ≤ k → ∀ (t : Fin a) (i : ℕ),
      execute S N (S.reflectReadouts rd W) a t i =
        pm (oddG S.mat S.tr rd t) * execute S N W a t i := by
    induction a with
    | zero => exact fun _ t => t.elim0
    | succ a ih =>
      intro ha t i
      have ha' : a < k := ha
      have hprefix := ih ha'.le
      refine Fin.lastCases ?_ (fun u => ?_) t
      · simp only [execute, Fin.snoc_last, Fin.val_last]
        have hx := input_signed S hp (ha'.trans hk) N hprefix
        have hw (r : Fin (N (S.target (S.mat a)))) (l : Fin (N (S.source (S.mat a)))) :
            matrix S (S.reflectReadouts rd W) (S.mat a) r l =
              if rd (S.mat a) then -(matrix S W (S.mat a) r l) else matrix S W (S.mat a) r l := rfl
        -- A reflected matrix is forward, so only its entries contribute a minus sign.
        by_cases hr : rd (S.mat a) = true
        · have ht := hrd a (ha'.trans hk) hr
          by_cases hi : i < N (S.target (S.mat a)) <;>
            simp [next, eg, ht, hi, Ops.linear_apply, hw, hx, oddG, hr, pm, neg_mul, Finset.sum_neg_distrib]
        · -- For an ordinary matrix the output inherits the input sign, also outside its width.
          cases ht : S.tr a with
          | false =>
            by_cases hi : i < N (S.target (S.mat a)) <;>
              simp [next, eg, ht, hi, Ops.linear_apply, hw, hx, oddG, hr, pm]
          | true =>
            by_cases hi : i < N (S.source (S.mat a)) <;>
              simp [next, eg, ht, hi, Ops.linearT_apply, hw, hx, oddG, hr, pm, neg_mul, Finset.sum_neg_distrib]
      · simpa only [execute, Fin.snoc_castSucc, Fin.val_castSucc] using hprefix u i
  exact input_signed S hp hk N (hrun k le_rfl) j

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
  let ψ := f (fun b : Fin T => S.alpha ρ b)
  obtain ⟨hgap, hmom⟩ := executed_frozen_gap_tendsto P ρ hρ hn
  -- The absolute difference of the two averages is bounded by the mean absolute row gap.
  have hrow := rowGap_cvp P ρ hρ hn le_rfl hgap hmom (f := f) hf c (q := 1) le_rfl
  have hd : CvP (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f -
      empiricalAverage S (n m) (execute F (n m) W T) c ψ) 0 := by
    apply cvp_zero_of_le_on (G := fun _ => Set.univ) hrow (by simp)
    refine Eventually.of_forall fun m W _ => ?_
    simpa only [Spec.feedbackAverage, empiricalAverage, rowGap, pow_one, ψ] using
      (abs_avg_sub_avg_le
        (fun i : Fin (n m c) => f (fun b => outMoment S (n m) W b) (history S c (execute S (n m) W T) i))
        (fun i => ψ (history S c (execute F (n m) W T) i)))
  -- Freezing the registers leaves a PL row test for the moment-free master theorem.
  have hψ := pseudoLipschitz_freeze (f := f) hf.abs_const (abs_nonneg _) (fun b => S.alpha ρ b)
  have hF := (netsor_master_vardim_real_pl F (P.freeze_pl _) c ψ hψ ρ hρ n hn).1
  exact ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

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
