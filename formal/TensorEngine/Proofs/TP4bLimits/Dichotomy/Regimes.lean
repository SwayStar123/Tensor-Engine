import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.Programs.Tight
import Mathlib.Probability.ProductMeasure

open MeasureTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

def ReluAsymptote (φ : ℝ → ℝ) (δ : ℝ) : Prop :=
  0 < δ ∧ ∀ ε : ℝ, 0 < ε → ∃ b : ℝ, 0 < b ∧
    ∀ t : ℝ, 0 < t → t < b → ∀ x : ℝ, |t ^ δ * φ (x/t) - (max x 0) ^ δ| < ε

structure ReluLike (φ : ℝ → ℝ) : Prop where
  diff : Differentiable ℝ φ
  pl : Blocks.PLx (fun z : Rows 1 => φ (z 0))
  derivative : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))
  nonneg : ∀ x, 0 ≤ φ x ∧ 0 ≤ deriv φ x
  positive : ∀ x, 0 < x → 0 < φ x
  asymptote : ∃ δ, ReluAsymptote φ δ

structure Admissible (Q : Optimizer H) : Prop where
  regular : ∀ l t, Blocks.PLx (Q l t)
  first : ∀ l x, SignType.sign (Q l 0 (fun _ => x)) = SignType.sign x

/-- Fixed nonzero data and optimizer; witnesses may choose the signals and base learning rate. -/
structure Experiment (H d B : ℕ) where
  φ : ℝ → ℝ
  data : Fin B → Fin d → ℝ
  Q : Optimizer H
  activation : ReluLike φ
  optimizer : Admissible Q
  nonzero : ∃ a j, data a j ≠ 0

structure Schedule (B : ℕ) where
  η : ℝ
  error : ℕ → Rows B → Rows B
  regular : ∀ t a, Blocks.PLx (fun z => error t z a)

def Experiment.routine (E : Experiment H d B) (S : Schedule B) : Routine H B :=
  ⟨S.η, E.Q, S.error⟩

abbrev Observable (H d : ℕ) := (n : ℕ) → Draw H d n → ℝ

def widthLaw (H d : ℕ) := Measure.infinitePi (fun n => primitiveLaw H (d+1) n)

def Vanishes (X : Observable H d) : Prop :=
  ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => X n (z n)) atTop (𝓝 0)

def Lower (X : Observable H d) : Prop :=
  ∃ c : ℝ, 0 < c ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n in atTop, c ≤ X n (z n)

def Upper (X : Observable H d) : Prop :=
  ∃ C : ℝ, 0 < C ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n in atTop, X n (z n) ≤ C

def BoundedScale (X : Observable H d) : Prop :=
  Programs.Tight (primitiveLaw H (d+1)) (fun n z => |X n z|)

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

def weights (S : Schedule B) (t : ℕ) {n : ℕ} (z : Draw H d n) :=
  trained p E.φ E.data (E.routine S) 0 (plain H d) t z

def f (S : Schedule B) (t : ℕ) {n : ℕ} (z : Draw H d n) :=
  logits E.φ E.data (E.weights p S t z)

def feature (post : Bool) (l : Fin (H+1)) {n : ℕ} (W : Weights H d n) (i : Fin n) (a : Fin B) : ℝ :=
  let h := preact E.φ E.data W l.val a i
  if post then E.φ h else h

def featureEnergy (post : Bool) (l : Fin (H+1)) {n : ℕ} (W : Weights H d n) : ℝ :=
  (∑ i, ∑ a, E.feature post l W i a ^ 2) / ((n : ℝ) * B)

def featureSize (post : Bool) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) : Observable H d :=
  fun _ z => E.featureEnergy post l (E.weights p S t z)

def movement (post kernel : Bool) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) : Observable H d :=
  fun n z =>
    let x := E.feature post l (E.weights p S t z)
    let x₀ := E.feature post l (initial p z)
    if kernel then ∑ a, ∑ b,
      ((∑ i, (x i a * x i b - x₀ i a * x₀ i b)) / n) ^ 2
    else (∑ i, ∑ a, (x i a - x₀ i a) ^ 2) / ((n : ℝ) * B)

def gradSize (S : Schedule B) (t : ℕ) (l : Layer H) : Observable H d :=
  fun _ z => layerMeanSq (optimizerInput p E.φ E.data (E.routine S) t (E.weights p S t z)) l

def StableInit : Prop :=
  BoundedScale (fun _ z => ‖logits E.φ E.data (initial p z)‖) ∧ ∀ post l,
    let energy : Observable H d := fun _ z => E.featureEnergy post l (initial p z)
    Upper energy ∧ Lower energy

def FaithfulAt (t : ℕ) : Prop :=
  (∀ S s, s ≤ t → ∀ l, BoundedScale (E.gradSize p S s l)) ∧
    ∃ S, 0 < S.η ∧ ∀ s ≤ t, ∀ l, Lower (E.gradSize p S s l)

def StableTraining : Prop :=
  ∀ (S : Schedule B) (t : ℕ), BoundedScale (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) ∧
    ∀ post l, Upper (E.movement p post false S t l)

def Nontrivial : Prop :=
  ∃ S t, ¬ Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖)

def Learns (post kernel : Bool) (l : Fin (H+1)) : Prop :=
  ∃ S t, Lower (E.movement p post kernel S t l)

def Fixes (post kernel : Bool) (l : Fin (H+1)) : Prop :=
  ∀ S t, Vanishes (E.movement p post kernel S t l)

/-- Memoryless Q sees only the current error, with a common operator across times for stationary Q. -/
def RespectsMemory (Q : Optimizer H) (K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B) : Prop :=
  (∀ q : Layer H → ℕ → ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q l t (g (Fin.last t))) →
    ∀ t χ, K t χ = K t (fun _ => χ (Fin.last t))) ∧
  (∀ q : ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q (g (Fin.last t))) →
    ∀ t χ, K t χ = K 0 (fun _ => χ (Fin.last t)))

def OperatorRegime : Prop :=
  ∃ K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B, RespectsMemory E.Q K ∧ ∀ (S : Schedule B) (t : ℕ),
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • K t (fun u => S.error u.val (E.f p S u.val z))‖)

def singleProbe (a : Fin B) (η : ℝ) : Schedule B where
  η := η
  error := fun _ _ b => if b = a then -1 else 0
  regular := fun _ _ => Blocks.PLx.const _

/-- The init RMS and tight readout criteria, including NNGP scale [lemma:stabilityconditionsinit]. -/
theorem init_scales : E.StableInit p ↔ p.InitStable := by
  sorry

/-- At the canonical forward scales, each hidden empirical energy has a positive deterministic limit [eq:initstable]. -/
theorem init_feature_energy (hi : p.InitStable) (l : Fin (H+1)) (post : Bool) :
    ∃ m : ℝ, 0 < m ∧ Vanishes (fun _ z => E.featureEnergy post l (initial p z) - m) := by
  sorry

/-- Width-order upper bounds and attainable nonzero gradient inputs [lemma:faithfulconditionsinit]. -/
theorem init_gradient_scales (hi : p.InitStable) : E.FaithfulAt p 0 ↔ p.InitFaithful := by
  sorry

/-- Normalized forward increments give bounded features and logits [eq:Zdelh, eq:delflimit]. -/
theorem bounded_forward_training (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.StableTraining p := by
  sorry

/-- Reverse-mode scaling bounds every gradient presented to Q [eqn:dx, eq:ZhatW]. -/
theorem bounded_optimizer_inputs (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (S : Schedule B) (s : ℕ) (l : Layer H) : BoundedScale (E.gradSize p S s l) := by
  sorry

/-- A single masked-example routine excites every layer through a given finite horizon [eqn:faithful_init]. -/
theorem attainable_optimizer_inputs (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (t : ℕ) (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ η : ℝ, 0 < η → η < ε →
      ∀ s ≤ t, ∀ l, Lower (E.gradSize p (singleProbe a η) s l) := by
  sorry

/-- Sufficiency of the three exponent inequalities [lemma:sufficiency4stabfaith]. -/
theorem bounded_training (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.StableTraining p ∧ ∀ t, E.FaithfulAt p t := by
  refine ⟨E.bounded_forward_training p hi hg hb, ?_⟩
  intro t
  obtain ⟨a, j, hj⟩ := E.nonzero
  obtain ⟨ε, hε, h⟩ := E.attainable_optimizer_inputs p hi hg hb t a ⟨j, hj⟩
  exact ⟨fun S s _ l => E.bounded_optimizer_inputs p hi hg hb S s l,
    singleProbe a (ε / 2), half_pos hε, h _ (half_pos hε) (half_lt_self hε)⟩

/-- A negative local radius forces a first-step scale violation [TP4b:2686–2694]. -/
theorem necessary_local_radii (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : ∀ l, 0 ≤ p.radius l := by
  sorry

/-- Correlation of the initial readout with the feature increment bounds its exponent [eq:delflimit]. -/
theorem necessary_output_transport (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : 1 ≤ p.outInit + p.r := by
  sorry

/-- A larger readout step changes the scale presented to a hidden optimizer [TP4b:1551–1560,2674–2679]. -/
theorem necessary_readout_scale (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : p.b (Fin.last (H+1)) ≤ p.c (Fin.last (H+1)) := by
  sorry

/-- One-step scale obstructions to training stability or later gradient faithfulness [TP4b:2669–2694]. -/
theorem necessary_training_bounds (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : p.TrainBounds :=
  ⟨E.necessary_local_radii p hi hg h, E.necessary_output_transport p hi hg h,
    E.necessary_readout_scale p hi hg h⟩

/-- Corrected scale interpretation of the stability/faithfulness characterization [thm:stablefaithful]. -/
theorem stable_faithful :
    (E.StableInit p ∧ E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) ↔
      p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds := by
  constructor
  · rintro ⟨h₀, ht, hQ⟩
    have hi := (E.init_scales p).mp h₀
    have hg := (E.init_gradient_scales p hi).mp (hQ 0)
    exact ⟨hi, hg, E.necessary_training_bounds p hi hg ⟨ht, hQ⟩⟩
  · rintro ⟨hi, hg, hb⟩
    exact ⟨(E.init_scales p).mpr hi, E.bounded_training p hi hg hb⟩

/-- The readout and transported feature terms are the two possible active terms [thm:nontrivial]. -/
theorem nontrivial_iff (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.Nontrivial p ↔ p.ActiveOutput := by
  sorry

/-- Vanishing prefix scales freeze features and their data-by-data Gram matrices [eq:Zzt]. -/
theorem fixes_before_active (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l : Fin (H+1)) (hr : ∀ j : Fin (H+1), j ≤ l → 0 < p.radius j.castSucc) :
    ∀ post kernel, E.Fixes p post kernel l := by
  sorry

/-- A one-example first step has arbitrarily large limiting energy after the first active layer [TP4b:3165–3231]. -/
theorem large_step_energy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) (post : Bool) :
    ∀ a : Fin B, (∃ i, E.data a i ≠ 0) → ∃ v : ℝ → ℝ, Tendsto v atTop atTop ∧
      ∀ η : ℝ, 0 < η →
        Vanishes (fun n z => E.featureSize p post (singleProbe a η) 1 l n z - v η) := by
  sorry

/-- A zero update exponent makes every subsequent (pre)feature and Gram observable move [thm:r=0impliesFL]. -/
theorem learns_after_active (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) :
    ∀ post kernel, E.Learns p post kernel l := by
  intro post kernel
  obtain ⟨a, i, hi_data⟩ := E.nonzero
  obtain ⟨m, hm_pos, hm⟩ := E.init_feature_energy p hi l post
  obtain ⟨v, hv_top, hv⟩ := E.large_step_energy p hi hg hb l j hj hr post a ⟨i, hi_data⟩
  have hv_large : ∀ᶠ η in atTop, 2 * m + 5 ≤ v η := (tendsto_atTop.mp hv_top) _
  obtain ⟨η, hη_large, hη_one⟩ := (hv_large.and (eventually_ge_atTop (1 : ℝ))).exists
  have hη : 0 < η := zero_lt_one.trans_le hη_one
  have hB_nat : 1 ≤ B := Fin.pos a
  have hB : (1 : ℝ) ≤ B := by exact_mod_cast hB_nat
  have hB_pos : (0 : ℝ) < B := zero_lt_one.trans_le hB
  refine ⟨singleProbe a η, 1, 1, zero_lt_one, ?_⟩
  have hvη := hv η hη
  unfold Vanishes at hm hvη
  filter_upwards [hm, hvη] with z hz₀ hz₁
  have hz₀_upper : ∀ᶠ n in atTop, E.featureEnergy post l (initial p (z n)) - m < 1 :=
    hz₀.eventually (Iio_mem_nhds (show (0 : ℝ) < 1 from zero_lt_one))
  have hz₁_lower : ∀ᶠ n in atTop,
      -1 < E.featureSize p post (singleProbe a η) 1 l n (z n) - v η :=
    hz₁.eventually (Ioi_mem_nhds (show (-1 : ℝ) < 0 by norm_num))
  filter_upwards [hz₀_upper, hz₁_lower, eventually_ge_atTop (1 : ℕ)] with n h₀ h₁ hn
  let x := E.feature post l (E.weights p (singleProbe a η) 1 (z n))
  let y := E.feature post l (initial p (z n))
  let energy (w : Fin n → Fin B → ℝ) := (∑ i, ∑ b, w i b ^ 2) / ((n : ℝ) * B)
  change energy y - m < 1 at h₀
  change -1 < energy x - v η at h₁
  cases kernel
  · let diff := (∑ i, ∑ b, (x i b - y i b) ^ 2) / ((n : ℝ) * B)
    change 1 ≤ diff
    have hs : (∑ i, ∑ b, x i b ^ 2) ≤
        ∑ i, ∑ b, (2 * (x i b - y i b) ^ 2 + 2 * y i b ^ 2) := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro b _
      nlinarith only [sq_nonneg (x i b - 2 * y i b)]
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hs
    have hn_pos : (0 : ℝ) < n := by exact_mod_cast (Nat.succ_le_iff.mp hn)
    have henergy : energy x ≤ 2 * diff + 2 * energy y := by
      have hscaled := div_le_div_of_nonneg_right hs (mul_pos hn_pos hB_pos).le
      simpa only [energy, diff, add_div, mul_div_assoc] using hscaled
    linarith only [henergy, h₀, h₁, hη_large]
  · let g (b c : Fin B) := (∑ i, (x i b * x i c - y i b * y i c)) / (n : ℝ)
    change 1 ≤ ∑ b, ∑ c, g b c ^ 2
    have htrace : (∑ b, g b b) = (energy x - energy y) * (B : ℝ) := by
      calc
        (∑ b, g b b) = (∑ b, ∑ i, (x i b ^ 2 - y i b ^ 2)) / (n : ℝ) := by
          simp only [g, pow_two, Finset.sum_div]
        _ = (∑ i, ∑ b, (x i b ^ 2 - y i b ^ 2)) / (n : ℝ) := by
          rw [Finset.sum_comm]
        _ = (energy x - energy y) * (B : ℝ) := by
          simp only [energy, Finset.sum_sub_distrib, sub_div, sub_mul,
            ← div_div, div_mul_cancel₀ _ hB_pos.ne']
    have hgap : 2 ≤ energy x - energy y := by linarith only [h₀, h₁, hη_large, hm_pos]
    have htrace_lower : 2 * (B : ℝ) ≤ ∑ b, g b b := by
      rw [htrace]
      exact mul_le_mul_of_nonneg_right hgap hB_pos.le
    have htrace_upper : (∑ b, g b b) ≤ (∑ b, ∑ c, g b c ^ 2) + B := by
      calc
        (∑ b, g b b) ≤ ∑ b, (g b b ^ 2 + 1) := by
          exact Finset.sum_le_sum fun b _ => by nlinarith only [sq_nonneg (g b b - 1 / 2)]
        _ = (∑ b, g b b ^ 2) + B := by
          simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
            Fintype.card_fin, nsmul_eq_mul, mul_one]
        _ ≤ (∑ b, ∑ c, g b c ^ 2) + B := by
          exact add_le_add_right (Finset.sum_le_sum fun b _ => Finset.single_le_sum
            (f := fun c => g b c ^ 2) (fun c _ => sq_nonneg (g b c)) (Finset.mem_univ b)) _
    linarith only [hB, htrace_lower, htrace_upper]

def activeOperator (t : ℕ) (χ : Fin (t+1) → Rows B) : Rows B :=
  fun a => ∑ l : Layer H,
    if (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
        (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1) then
      NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q t χ (0,a) l else 0

/-- Only saturated output-gain inequalities contribute to the frozen tangent sum [eq:delflimit]. -/
theorem active_operator_update (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • E.activeOperator p t (fun u => S.error u.val (E.f p S u.val z))‖) := by
  sorry

/-- Frozen active tangent contributions give an operator of the error history [eqn:memoryfulkernelupdate]. -/
theorem positive_operator (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) : E.OperatorRegime p := by
  refine ⟨E.activeOperator p, ?_, E.active_operator_update p hi hg hb hr⟩
  constructor
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]

/- [TP4b:3195–3198]
  Let $s_{k}=1+\delta+\cdots+\delta^{k-1}$
  with convention $s_{0}=0$. Let $e_{l}=s_{\sigma},$ where
  $\sigma=\sum_{\ell=1}^{l}\ind(r_{\ell}=0)$ is the partial count of
  how many $r_{l}$s are zero up to layer $l$.
  [TP4b:3229–3231]
  This already implies that $\ket{x_{1}^{L}}$ scales like $\eta^{e_{L}\delta}$
  and $\ket{h_{1}^{L}}$ scales like $\eta^{e_{L}}$ in $\eta$, so
  the (pre)feature kernel evolves.
  With input 1, SGD, squared ReLU and layer tuples (0,0,0,1), (0,1/2,2,1),
  (1,0,1,1), the radii are 0,1,1 and outInit=1. Both initialization
  tests and all training inequalities hold. The unchanged second matrix
  acts on an order-η² activation. Its own activation squares that power. -/
/-- Each active step contributes one power of η before every remaining activation [TP4b:3207–3218]. -/
def featurePower (δ : ℝ) : ℝ :=
  ∑ j : Fin (H+1), if p.radius j.castSucc = 0 then δ ^ (H + 1 - j.val) else 0

/-- Squared ReLU after an inactive second matrix gives power four with just one active matrix. -/
theorem inactive_layer_power :
    let q : AbcdParam 2 := ⟨![0, 0, 1], ![0, 1/2, 0], ![0, 2, 1], 1⟩
    q.radius 0 = 0 ∧ q.radius 1 = 1 ∧ q.radius 2 = 1 ∧ q.outInit = 1 ∧
      featurePower (H := 1) q 2 = 4 := by
  norm_num [featurePower, AbcdParam.radius, AbcdParam.outInit, Fin.sum_univ_succ,
    Fin.last, Fin.castSucc, Fin.succ]

def Resonant : Prop :=
  p.radius (Fin.last (H+1)) ≠ 0 ∧ ∃ δ, ReluAsymptote E.φ δ ∧ featurePower p δ = 1

/-- The one-step logit has a positive large-rate coefficient on a masked nonzero example. -/
theorem one_step_output_power (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) :
    ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
      (∀ η : ℝ, 0 < η → Vanishes (fun n z =>
        E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η)) ∧
      Tendsto (fun η => F η / η ^ (featurePower p δ +
        (if p.radius (Fin.last (H+1)) = 0 then 1 else 0))) atTop (𝓝 c) := by
  sorry

/-- Large-step growth with exponent different from one excludes the operator [TP4b:3236–3258]. -/
theorem nonresonant_exclusion (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (h : ¬ E.Resonant p) : ¬ E.OperatorRegime p := by
  sorry

/-- The feature-learning branch has deterministic logits on every fixed horizon [item:FLDeterministic]. -/
theorem feature_output_limit (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B) : ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t)) := by
  sorry

/-- Extracting an attained minimum identifies the executed feature-learning branch [thm:abcdclassification]. -/
theorem feature_iff_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) :
    ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
    (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
    ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
    (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r) := by
  sorry

/-- Both radius branches give an executed regime, including at resonance [TP4b:1675–1705]. -/
theorem regime_alternatives (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    (∃ l, E.Learns p true false l) ∨ E.OperatorRegime p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl (hf.mpr hz)
  · exact Or.inr (E.positive_operator p hi hg hb hp)

def ExclusiveRegimes : Prop :=
  ((∃ l, E.Learns p true false l) ∧ ¬ E.OperatorRegime p) ∨
    (E.OperatorRegime p ∧ ¬ ∃ l, E.Learns p true false l)

/-- The nonresonant classification has no dependence on the disputed slope test [cor:dichotomyMain]. -/
theorem nonresonant_dichotomy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (h : ¬ E.Resonant p) : E.ExclusiveRegimes p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl ⟨hf.mpr hz, E.nonresonant_exclusion p hi hg hb hn hz h⟩
  · exact Or.inr ⟨E.positive_operator p hi hg hb hp, fun he => hp.ne' (hf.mp he)⟩

/-- The outstanding implication in the printed corollary is isolated at resonance [TP4b:1709–1711]. -/
theorem dynamical_dichotomy_iff (h₀ : E.StableInit p) (ht : E.StableTraining p)
    (hQ : ∀ t, E.FaithfulAt p t) (hnon : E.Nontrivial p) :
    E.ExclusiveRegimes p ↔ (p.r = 0 → E.Resonant p → ¬ E.OperatorRegime p) := by
  obtain ⟨hi, hg, hb⟩ := (E.stable_faithful p).mp ⟨h₀, ht, hQ⟩
  have hn := (E.nontrivial_iff p hi hg hb).mp hnon
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  constructor
  · intro h hz _ hop
    rcases h with h | h
    · exact h.2 hop
    · exact h.2 (hf.mpr hz)
  · intro h
    by_cases hres : E.Resonant p
    · rcases p.exponent_dichotomy hb with hz | hp
      · exact Or.inl ⟨hf.mpr hz, h hz hres⟩
      · exact Or.inr ⟨E.positive_operator p hi hg hb hp, fun he => hp.ne' (hf.mp he)⟩
    · exact E.nonresonant_dichotomy p hi hg hb hn hres

end Experiment
end TensorEngine.TP4bLimits
