import TensorEngine.OpsReal
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.Tight
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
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
  sorry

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

/-- A finite hidden prefix attains its minimum radius. -/
private theorem exists_zero_hidden_radius (hr : p.r = 0) :
    ∃ j : Fin (H+1), p.radius j.castSucc = 0 := by
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun i : Fin (H+1) => p.radius i.castSucc)
  exact ⟨j, hj.symm.trans hr⟩

/-- The product law has a nonempty almost-sure event for any path-independent claim it supports. -/
private theorem of_ae_widthLaw {q : Prop} (hq : ∀ᵐ _ ∂widthLaw H d, q) : q := by
  letI : IsProbabilityMeasure (widthLaw H d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨_, h⟩ := hq.exists
  exact h

/-- Comparing rates η and 2η identifies the power of a linear response. -/
private theorem linear_large_rate_power {F : ℝ → ℝ} {s c k : ℝ} (hc : 0 < c)
    (hlinear : ∀ η : ℝ, 0 < η → F η = η * k)
    (hlim : Tendsto (fun η => F η / η ^ s) atTop (𝓝 c)) : s = 1 := by
  have htwo : (0 : ℝ) < 2 := by norm_num
  have hscale : Tendsto (fun η : ℝ => 2 * η) atTop atTop :=
    Tendsto.const_mul_atTop htwo tendsto_id
  have hscaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop (𝓝 c) :=
    hlim.comp hscale
  have hrescaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop
      (𝓝 (((2 : ℝ) / 2 ^ s) * c)) := by
    refine (hlim.const_mul ((2 : ℝ) / 2 ^ s)).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    change (2 : ℝ) / 2 ^ s * (F η / η ^ s) = F (2 * η) / (2 * η) ^ s
    rw [hlinear η hη, hlinear (2 * η) (mul_pos htwo hη),
      Real.mul_rpow htwo.le hη.le, div_mul_div_comm, mul_assoc]
  have heq : (2 : ℝ) / 2 ^ s * c = c := tendsto_nhds_unique hrescaled hscaled
  have hratio : (2 : ℝ) / 2 ^ s = 1 :=
    mul_right_cancel₀ hc.ne' (heq.trans (one_mul c).symm)
  have hpower : (2 : ℝ) = 2 ^ s := by
    simpa only [one_mul] using (div_eq_iff (Real.rpow_pos_of_pos htwo s).ne').mp hratio
  exact (Real.strictMono_rpow_of_base_gt_one (by norm_num : (1 : ℝ) < 2)).injective
    (by simpa only [Real.rpow_one] using hpower.symm)

/-- Large-step growth with exponent different from one excludes the operator [TP4b:3236–3258]. -/
theorem nonresonant_exclusion (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (h : ¬ E.Resonant p) : ¬ E.OperatorRegime p := by
  rintro ⟨K, _, hK⟩
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨a, j, hj⟩ := E.nonzero
  obtain ⟨F, c, hc, hF, hlim⟩ :=
    E.one_step_output_power p hi hg hb hn hr δ hδ a ⟨j, hj⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then -1 else 0
  let k : ℝ := -(K 0 χ a)
  have hlinear (η : ℝ) (hη : 0 < η) : F η = η * k := by
    have hFη := hF η hη
    have hKη : Vanishes (fun _ z =>
        ‖E.f p (singleProbe a η) 1 z - E.f p (singleProbe a η) 0 z + η • K 0 χ‖) :=
      hK (singleProbe a η) 0
    unfold Vanishes at hFη hKη
    apply of_ae_widthLaw (H := H) (d := d)
    filter_upwards [hFη, hKη] with z hzF hzK
    let D : ℕ → ℝ := fun n =>
      E.f p (singleProbe a η) 1 (z n) a - E.f p (singleProbe a η) 0 (z n) a
    have hv : Tendsto (fun n =>
        E.f p (singleProbe a η) 1 (z n) - E.f p (singleProbe a η) 0 (z n) + η • K 0 χ)
        atTop (𝓝 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr hzK
    have hcoord : Tendsto (fun n => D n + η * K 0 χ a) atTop (𝓝 0) :=
      ((continuous_apply a).tendsto (0 : Rows B)).comp hv
    have hsum : Tendsto (fun n => (D n - F η) + (F η + η * K 0 χ a)) atTop
        (𝓝 (0 + (F η + η * K 0 χ a))) :=
      hzF.add tendsto_const_nhds
    rw [zero_add] at hsum
    have hshift : Tendsto (fun n => D n + η * K 0 χ a) atTop
        (𝓝 (F η + η * K 0 χ a)) :=
      hsum.congr fun n => by ring
    have hzero := tendsto_nhds_unique hshift hcoord
    calc
      F η = (F η + η * K 0 χ a) - η * K 0 χ a := by ring
      _ = η * k := by simp only [hzero, zero_sub, k, mul_neg]
  have hs := linear_large_rate_power hc hlinear hlim
  by_cases hout : p.radius (Fin.last (H+1)) = 0
  · obtain ⟨i, hi₀⟩ := exists_zero_hidden_radius p hr
    let v : Fin (H+1) → ℝ := fun m =>
      if p.radius m.castSucc = 0 then δ ^ (H + 1 - m.val) else 0
    have hv (m : Fin (H+1)) : 0 ≤ v m := by
      dsimp [v]
      split
      · exact pow_nonneg hδ.1.le _
      · exact le_rfl
    have hvi : 0 < v i := by
      simpa only [v, if_pos hi₀] using pow_pos hδ.1 (H + 1 - i.val)
    have hle : v i ≤ ∑ m, v m :=
      Finset.single_le_sum (fun m _ => hv m) (Finset.mem_univ i)
    have hpos : 0 < featurePower p δ := hvi.trans_le hle
    have hsum : featurePower p δ + 1 = 1 := by simpa only [if_pos hout] using hs
    linarith
  · exact h ⟨hout, δ, hδ, by simpa only [if_neg hout, add_zero] using hs⟩

/-- The canonical representative realizes its own uniform scales. -/
private theorem uniform_self (s : ℝ) (hs : 0 ≤ s) (hs' : s ≤ 1/2) :
    (AbcdParam.uniform (H+1) s).UniformConditions s := by
  apply (AbcdParam.uniform_unique _ hs hs').mpr
  exact ⟨0, by simp [AbcdParam.shift]⟩

/-- Stable initializations differ in their logits only by the readout multiplier. -/
private theorem initial_logits_rescale {q : AbcdParam (H+1)} (hi : p.InitStable)
    (hq : q.InitStable) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (a : Fin B) :
    logits E.φ E.data (initial p z) a =
      (n : ℝ) ^ (q.outInit - p.outInit) * logits E.φ E.data (initial q z) a := by
  have hhidden (l : Fin (H+1)) (e : Edge H d n) (he : e.layer = l.castSucc) :
      initial p z e = initial q z e := by
    simp only [initial, he, hi.1 l, hq.1 l]
  have hpre (k : ℕ) : preact E.φ E.data (initial p z) k a =
      preact E.φ E.data (initial q z) k a := by
    induction k with
    | zero =>
      have hw : (fun (i : Fin n) (j : Fin d) => initial p z (.input i j)) =
          (fun i j => initial q z (.input i j)) := by
        funext i j
        exact hhidden 0 (.input i j) rfl
      simp only [preact, hw]
    | succ k ih =>
      by_cases hk : k < H
      · have hw : (fun i j : Fin n => initial p z (.middle ⟨k,hk⟩ i j)) =
            (fun i j => initial q z (.middle ⟨k,hk⟩ i j)) := by
          funext i j
          exact hhidden (Fin.succ ⟨k, hk⟩) (.middle ⟨k,hk⟩ i j) rfl
        simp only [preact, dif_pos hk, hw, ih]
      · simp only [preact, dif_neg hk]
  have hout (j : Fin n) : initial p z (.output j) =
      (n : ℝ) ^ (q.outInit - p.outInit) * initial q z (.output j) := by
    have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
    change (n : ℝ) ^ (-p.outInit) * Edge.noise z (.output j) =
      (n : ℝ) ^ (q.outInit - p.outInit) * ((n : ℝ) ^ (-q.outInit) * Edge.noise z (.output j))
    have hexp : q.outInit - p.outInit + -q.outInit = -p.outInit := by ring
    rw [← mul_assoc, ← Real.rpow_add hn', hexp]
  simp only [logits, Ops.linear_apply, mul_one, hpre H, hout, Finset.mul_sum, mul_assoc]

/-- At unit readout exponent the executed history is μP with width-dependent gains. -/
private theorem history_eq_mu_gains (hi : p.InitStable) (hg : p.InitFaithful)
    (ho : p.outInit = 1) (S : Schedule B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℕ) :
    history p E.φ E.data (E.routine S) 0 (plain H d) z t =
      history (AbcdParam.mup (H+1)) E.φ E.data (E.routine S) 0
        (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t := by
  let m := AbcdParam.mup (H+1)
  obtain ⟨hm, hmQ, hmHidden, hmLast, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  change m.InitStable at hm
  change m.InitFaithful at hmQ
  change (∀ l : Fin (H+1), m.radius l.castSucc = 0) at hmHidden
  change m.radius (Fin.last (H+1)) = 0 at hmLast
  have hmOut' : m.outInit = 1 := by simpa only [sub_zero] using hmOut
  have hinit (l : Layer H) : p.a l + p.b l = m.a l + m.b l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · exact (hi.1 j).trans (hm.1 j).symm
    · exact ho.trans hmOut'.symm
  have hgrad (l : Layer H) : p.d l - p.a l = m.d l - m.a l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · rw [hg.1 j, hmQ.1 j, ho, hmOut']
      ring
    · simp only [hg.2, hmQ.2, sub_self]
  have hstep (l : Layer H) : (n : ℝ) ^ (-(m.a l + m.c l)) * (n : ℝ) ^ (-p.radius l) =
      (n : ℝ) ^ (-(p.a l + p.c l)) := by
    have hrad : m.radius l = 0 := by
      rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
      · exact hmHidden j
      · exact hmLast
    have hexp : -(m.a l + m.c l) + -p.radius l = -(p.a l + p.c l) := by
      unfold AbcdParam.radius at hrad ⊢
      linarith
    have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
    rw [← Real.rpow_add hn', hexp]
  have hraw (s : ℕ) (past : Fin (s+1) → Weights H d n) (e : Edge H d n) :
      rawUpdate p E.φ E.data (E.routine S) s past e =
        rawUpdate m E.φ E.data (E.routine S) s past e := by
    simp only [rawUpdate, optimizerInput, hgrad e.layer]
  change history p E.φ E.data (E.routine S) 0 (plain H d) z t =
    history m E.φ E.data (E.routine S) 0 (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t
  induction t with
  | zero =>
    funext s e
    simp only [history, initial, hinit e.layer]
  | succ t ih =>
    simp only [history, ih, hraw, plain, sub_zero, one_mul, div_one, div_inv_eq_mul]
    congr 1
    funext e
    rw [← hstep e.layer]
    ring

/-- The canonical μ readout starts at zero by comparison on the Gaussian baseline coupling. -/
private theorem mu_initial_ket_zero (S : Schedule B) (hs : Smooth E.φ (E.routine S))
    (A : Clip.KetTable H d B) (hA : Clip.Represents A E.φ E.data (E.routine S) 1)
    (γ : Clip.Gains H) (a : Fin B) : (A γ 0 (.logit a)).ket = 0 := by
  let m := AbcdParam.mup (H+1)
  let q := AbcdParam.ntp (H+1)
  obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  obtain ⟨hq, _, _, _, hqOut⟩ := uniform_self (H := H) (1/2) (by norm_num) (by norm_num)
  have hexp : q.outInit - m.outInit = -(1/2 : ℝ) := by
    change m.outInit = 1 - 0 at hmOut
    change q.outInit = 1 - 1/2 at hqOut
    rw [hmOut, hqOut]
    ring
  have hscale : Tendsto (fun n : ℕ => (n : ℝ) ^ (q.outInit - m.outInit)) atTop (𝓝 0) := by
    rw [hexp]
    exact (Real.tendsto_rpow_neg_atTop (by norm_num : 0 < (1/2 : ℝ))).comp
      tendsto_natCast_atTop_atTop
  obtain ⟨μ, hZ, _, hbase⟩ := NT.baseline_coupling H 0 E.φ E.data (E.routine S) hs 1
  letI : IsProbabilityMeasure μ := ⟨by
    simpa only [Set.preimage_univ, measure_univ] using
      (hZ 0).measure_preimage MeasurableSet.univ.nullMeasurableSet⟩
  have hread := (A γ 0 (.logit a)).ae (fun n (z : NT.Coupled H d B 0) => z.1 n) hZ
  obtain ⟨z, hz, hket⟩ := (hbase.and hread).exists
  have hnt : Tendsto (fun n => logits E.φ E.data (initial q (z.1 n)) a) atTop
      (𝓝 (z.2.ofLp (0,a))) := by
    simpa only [one_pow, one_mul, q] using (tendsto_pi_nhds.1 hz (0,a))
  have hprod : Tendsto (fun n => (n : ℝ) ^ (q.outInit - m.outInit) *
      logits E.φ E.data (initial q (z.1 n)) a) atTop (𝓝 0) := by
    simpa only [zero_mul] using hscale.mul hnt
  have hzero : Tendsto (fun n => (A γ 0 (.logit a)).eval (z.1 n)) atTop (𝓝 0) := by
    refine hprod.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hμ : (A γ 0 (.logit a)).eval (z.1 n) = logits E.φ E.data (initial m (z.1 n)) a :=
      hA γ 0 (.logit a) n hn (z.1 n)
    rw [hμ, E.initial_logits_rescale m hm hq hn]
  exact tendsto_nhds_unique hket hzero

/-- The feature-learning branch has deterministic logits on every fixed horizon [item:FLDeterministic]. -/
theorem feature_output_limit (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B) : ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t)) := by
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A, hA⟩ := Clip.frozen_readouts E.φ E.data (E.routine S) hs 1
  have hZ (n : ℕ) : MeasurePreserving (fun z : (n : ℕ) → Draw H d n => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun n => primitiveLaw H (d+1) n) n
  have hout : 1 ≤ p.outInit := by linarith [hb.2.1]
  rcases eq_or_lt_of_le hout with ho | ho
  · let γ (n : ℕ) : Clip.Gains H := fun _ l => (n : ℝ) ^ (-p.radius l)
    let γ₀ : Clip.Gains H := fun _ l => if p.radius l = 0 then 1 else 0
    have hγ (s : ℕ) : Tendsto (fun n => γ n s) atTop (𝓝 (γ₀ s)) := by
      apply tendsto_pi_nhds.2
      intro l
      change Tendsto (fun n : ℕ => (n : ℝ) ^ (-p.radius l)) atTop
        (𝓝 (if p.radius l = 0 then (1 : ℝ) else 0))
      by_cases hz : p.radius l = 0
      · rw [if_pos hz, hz, neg_zero]
        simpa only [Real.rpow_zero] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
      · have hp : 0 < p.radius l := lt_of_le_of_ne (hb.1 l) hz.symm
        rw [if_neg hz]
        exact (Real.tendsto_rpow_neg_atTop hp).comp tendsto_natCast_atTop_atTop
    let y : ℕ → Rows B := fun t a => (A γ₀ t (.logit a)).ket
    refine ⟨y, funext (E.mu_initial_ket_zero S hs A hA γ₀), ?_⟩
    have hcoord (t : ℕ) (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S t (z n) a) atTop (𝓝 (y t a)) := by
      have hread := Clip.adapted_readout E.φ E.data (E.routine S) hs 1 A hA t (.logit a)
        (widthLaw H d) (fun n z => z n) hZ (fun n _ => γ n) γ₀
        (ae_of_all _ fun _ s _ => hγ s)
      filter_upwards [hread] with z hz
      refine hz.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hw := E.history_eq_mu_gains p hi hg ho.symm S hn (z n) t
      simp only [Clip.frozenStatistic, f, weights, trained, one_sub_one, γ, hw]
    have hall := ae_all_iff.2 (fun t => ae_all_iff.2 (hcoord t))
    exact hall.mono fun _ hz t => tendsto_pi_nhds.2 (hz t)
  · have hinactive : ¬ p.ActiveOutput := by
      rintro (h | h)
      · have hlast := hb.2.2
        change p.a (Fin.last (H+1)) + p.b (Fin.last (H+1)) > 1 at ho
        have hne : (Fin.last (H+1)).val ≠ 0 := by
          change H + 1 ≠ 0
          omega
        rw [AbcdParam.radius, if_neg hne] at h
        linarith
      · linarith
    have hinc (t : ℕ) : Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
      by_contra h
      exact hinactive ((E.nontrivial_iff p hi hg hb).mp ⟨S, t, h⟩)
    let m := AbcdParam.mup (H+1)
    obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
    have hexp : m.outInit - p.outInit = -(p.outInit - 1) := by
      change m.outInit = 1 - 0 at hmOut
      rw [hmOut]
      ring
    have hscale : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit)) atTop (𝓝 0) := by
      rw [hexp]
      exact (Real.tendsto_rpow_neg_atTop (sub_pos.mpr ho)).comp tendsto_natCast_atTop_atTop
    have hcoord (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S 0 (z n) a) atTop (𝓝 0) := by
      filter_upwards [(A 0 0 (.logit a)).ae (fun n z => z n) hZ] with z hz
      have hp : Tendsto (fun n => (n : ℝ) ^ (m.outInit - p.outInit) *
          (A 0 0 (.logit a)).eval (z n)) atTop (𝓝 0) := by
        simpa only [zero_mul] using hscale.mul hz
      refine hp.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hμ : (A 0 0 (.logit a)).eval (z n) = logits E.φ E.data (initial m (z n)) a :=
        hA 0 0 (.logit a) n hn (z n)
      rw [hμ]
      exact (E.initial_logits_rescale p hi hm hn (z n) a).symm
    refine ⟨fun _ => 0, rfl, ?_⟩
    have hall : ∀ᵐ z ∂widthLaw H d, ∀ t,
        Tendsto (fun n => ‖E.f p S t (z n) - E.f p S 0 (z n)‖) atTop (𝓝 0) :=
      ae_all_iff.2 hinc
    filter_upwards [ae_all_iff.2 hcoord, hall] with z hz hzt
    intro t
    have hinit : Tendsto (fun n => E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_pi_nhds.2 hz
    have hdiff : Tendsto (fun n => E.f p S t (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr (hzt t)
    simpa only [sub_add_cancel, zero_add] using hdiff.add hinit

/-- An eventual positive lower bound survives passage to the limit. -/
private theorem not_learns_of_fixes {post kernel : Bool} {l : Fin (H+1)}
    (hfix : E.Fixes p post kernel l) : ¬ E.Learns p post kernel l := by
  rintro ⟨S, t, c, hc, hlow⟩
  have hvan := hfix S t
  unfold Vanishes at hvan
  apply of_ae_widthLaw (H := H) (d := d)
  filter_upwards [hlow, hvan] with z hzlow hzvan
  exact (not_le_of_gt hc) (le_of_tendsto hzvan hzlow)

/-- Extracting an attained minimum identifies the executed feature-learning branch [thm:abcdclassification]. -/
theorem feature_iff_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) :
    ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
    (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
    ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
    (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r) := by
  rcases p.exponent_dichotomy hb with hz | hp
  · obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hz
    have hlearn := E.learns_after_active p hi hg hb (Fin.last H) j (Fin.le_last j) hj post kernel
    have hnot : ¬ E.Fixes p post kernel (Fin.last H) :=
      fun hfix => E.not_learns_of_fixes p hfix hlearn
    refine ⟨⟨fun _ => hz, fun _ => ⟨Fin.last H, hlearn⟩⟩, ⟨fun _ => hz, fun _ => hlearn⟩,
      ⟨fun hfix => (hnot (hfix _)).elim, fun hpos => (hpos.ne' hz).elim⟩,
      ⟨fun hfix => (hnot hfix).elim, fun hpos => (hpos.ne' hz).elim⟩⟩
  · have hfix (l : Fin (H+1)) : E.Fixes p post kernel l := by
      refine E.fixes_before_active p hi hg hb l (fun j _ => ?_) post kernel
      have hle : p.r ≤ p.radius j.castSucc :=
        Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j)
      exact hp.trans_le hle
    have hnot (l : Fin (H+1)) : ¬ E.Learns p post kernel l :=
      E.not_learns_of_fixes p (hfix l)
    refine ⟨⟨?_, fun hz => (hp.ne' hz).elim⟩, ⟨fun hl => (hnot _ hl).elim, fun hz => (hp.ne' hz).elim⟩,
      ⟨fun _ => hp, fun _ => hfix⟩, ⟨fun _ => hp, fun _ => hfix _⟩⟩
    rintro ⟨l, hl⟩
    exact (hnot l hl).elim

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
