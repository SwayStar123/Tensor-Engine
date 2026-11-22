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
    · -- The prefix inclusion preserves the instruction number used by the sign.
      simpa only [history, ite_eq_left ht, Fin.val_castLE] using hG (Fin.castLE hb t) j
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
  let incl : Fin k → Fin T := Fin.castLE k.isLt.le
  let f (a u : Fin T → ℝ) : ℝ :=
    u (incl i) * (S.σ k * S.φ k (fun b => a (incl b)) (fun t => u (incl t)))
  -- Select the first k entries of each half of the joint test argument.
  let pick : Fin (k.val + k.val) → Fin (T + T) :=
    Fin.append (fun b : Fin k => Fin.castAdd T (incl b)) (fun t : Fin k => Fin.natAdd T (incl t))
  have hφ := Blocks.pl_comp_lin (P.input_pl k k.isLt) (fun w : Fin (T + T) → ℝ => w ∘ pick)
    1 le_rfl rfl (fun w v => by
      rw [one_mul]
      exact Blocks.norm_sub_comp_le pick w v)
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
    -- At each prefix index both histories read the same vector at its creation step.
    have hhist : (fun t : Fin k => history S (S.inputClass k) (execute S N W T) j (incl t)) =
        history S (S.inputClass k) (execute S N W k) j := by
      funext t
      simp only [history, incl, Fin.val_castLE, execute_at]
    -- The output coordinate passes the CDC mask, and each register keeps its instruction number.
    dsimp only [f]
    rw [hhist, input_execute S N W k j]
    simp only [incl, history, Fin.val_castLE, ite_eq_left hc, execute_at]
  simp only [havg] at hcv
  -- The same test at the limiting registers reads the frozen input of instruction k.
  simpa only [f, incl, Fin.val_castLE, Spec.feedbackInput] using hcv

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
    | true =>
      refine ⟨measurable_neg, ?_⟩
      -- The selected branch negates a Gaussian with mean zero.
      simpa only [eq_self, ite_true, neg_zero] using (gaussianReal_map_neg (μ := 0) (v := 1))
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
              have hpad : padHats h i = h j := dite_eq_left j.isLt
              -- Identify the two factors at this hat sample before integrating.
              exact congrArg₂ (fun x y : ℝ => x * y) (hpad.trans (hout h).symm) (hinput k h)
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
  let K := ((F).stage ρ T).hatCov T
  have hK : K.PosSemidef := (F).stage_posSemidef ρ (P.freeze_pl _) hρ le_rfl
  let mask (k : Fin T) : ℝ := if S.outputClass k = c then 1 else 0
  let D := Matrix.diagonal mask
  -- Each coefficient in the final stage retains the value set at its own instruction.
  have hcoef (k : Fin T) (t : Fin k) : ((F).stage ρ T).coef k t = 0 := by
    rw [(F).stage_coef_of_le ρ (Nat.succ_le_of_lt k.isLt) (Nat.lt_succ_self k.val) t]
    rw [(F).stage_succ_coef ρ k k t, ite_eq_left rfl, dite_eq_left t.isLt]
    simp only [hz k, Pi.zero_apply]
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
      -- The frozen input identity reads the prefix in its own CDC, which equals the common input CDC.
      have hread (k : Fin T) (hk : S.inputClass k = S.inputClass i) (h : EuclideanSpace ℝ (Fin T)) :
          ((F).stage ρ T).input F T k (padHats h) = f k (S.feedbackRow ρ T (S.inputClass i) h) := by
        calc
          _ = X k h := (feedbackInput_eq_stage S ρ k h).symm
          _ = f k (S.feedbackRow ρ T (S.inputClass k) h) := rfl
          _ = _ := congrArg (fun c => f k (S.feedbackRow ρ T c h)) hk
      -- Push the product forward once, preserving the dependence between its two factors.
      simp_rw [hread i rfl, hread j hin]
      exact congrArg (S.hatScale ρ i * ·)
        ((hlaw (S.inputClass i)).integral_comp ((hf i).mul (hf j)).aestronglyMeasurable)
    · simp [hout, hi]
  · simp [hij]

end TensorEngine.VardimReal
