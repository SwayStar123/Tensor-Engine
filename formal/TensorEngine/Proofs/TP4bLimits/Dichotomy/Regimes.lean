import TensorEngine.OpsReal
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.RatesBasic
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

open MeasureTheory ProbabilityTheory Filter Topology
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

private instance widthLaw_isProbability (H d : ℕ) : IsProbabilityMeasure (widthLaw H d) := by
  unfold widthLaw
  infer_instance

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

/-- Each initial physical weight is a scaled coordinate of the Gaussian draw. -/
private theorem measurable_initial_edge {n : ℕ} (e : Edge H d n) :
    Measurable (fun z : Draw H d n => initial p z e) := by
  change Measurable (fun z : Draw H d n =>
    (n : ℝ) ^ (-(p.a e.layer + p.b e.layer)) * e.noise z)
  apply Measurable.const_mul
  cases e with
  | input i j =>
    exact (measurable_pi_apply j.castSucc).comp ((measurable_pi_apply i).comp measurable_fst)
  | middle k i j => exact (measurable_pi_apply (k, i, j)).comp measurable_snd
  | output j =>
    exact (measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply j).comp measurable_fst)

/-- Measurability propagates through the forward linear and activation steps. -/
private theorem measurable_initial_preact {n : ℕ} (k : ℕ) (a : Fin B) (i : Fin n) :
    Measurable (fun z : Draw H d n => preact E.φ E.data (initial p z) k a i) := by
  induction k generalizing i with
  | zero =>
    simp only [preact, Ops.linear_apply, mul_one]
    exact Finset.measurable_sum _ fun j _ =>
      (measurable_initial_edge p (.input i j)).mul_const _
  | succ k ih =>
    by_cases hk : k < H
    · simp only [preact, hk, ↓reduceDIte, Ops.linear_apply, mul_one]
      exact Finset.measurable_sum _ fun j _ => (measurable_initial_edge p (.middle ⟨k, hk⟩ i j)).mul
        (E.activation.diff.continuous.measurable.comp (ih j))
    · simp [preact, hk]

/-- Forward prefixes only read the input tensor and the matrices already applied. -/
private theorem preact_congr_prefix {n : ℕ} {U V : Weights H d n} (k : ℕ) (a : Fin B)
    (hi : ∀ i j, U (.input i j) = V (.input i j))
    (hm : ∀ (l : Fin H), l.val < k → ∀ i j, U (.middle l i j) = V (.middle l i j)) :
    preact E.φ E.data U k a = preact E.φ E.data V k a := by
  induction k with
  | zero =>
    funext i
    simp only [preact, Ops.linear_apply, hi]
  | succ k ih =>
    by_cases hk : k < H
    · simp only [preact, hk, ↓reduceDIte, ih (fun l hl => hm l (Nat.lt_succ_of_lt hl))]
      simp_rw [hm ⟨k, hk⟩ (Nat.lt_succ_self k)]
    · simp [preact, hk]

/-- A Gaussian linear functional can be sampled by scaling one standard normal. -/
private theorem gaussian_dot_law {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    (Programs.stdG ι).map (fun w => ∑ j, w j * x j) =
      (gaussianReal 0 1).map (fun y => Real.sqrt (∑ j, x j ^ 2) * y) := by
  have hq : 0 ≤ ∑ j, x j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hv : (∑ j, x j ^ 2).toNNReal =
      NNReal.mk (Real.sqrt (∑ j, x j ^ 2) ^ 2) (sq_nonneg _) * 1 := by
    ext
    simp [Real.sq_sqrt hq, max_eq_left hq]
  rw [Programs.stdG, Programs.Stab.map_sum_gaussian, gaussianReal_map_const_mul, mul_zero, hv]

/-- A summable deviation bound depends only on the one-width laws. -/
private theorem cvI_of_same_law {Ω Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    [∀ n, MeasurableSpace (Ω' n)] {μ : ∀ n, Measure (Ω n)} {ν : ∀ n, Measure (Ω' n)}
    {X : ∀ n, Ω n → ℝ} {Y : ∀ n, Ω' n → ℝ} {c : ℝ}
    (hX : ∀ n, Measurable (X n)) (hY : ∀ n, Measurable (Y n))
    (hlaw : ∀ n, (μ n).map (X n) = (ν n).map (Y n))
    (h : Rate.CvI Rate.SummableRate ν Y c) : Rate.CvI Rate.SummableRate μ X c := by
  intro ε hε
  have hs : MeasurableSet {v : ℝ | ε ≤ |v-c|} :=
    measurableSet_le measurable_const ((measurable_id.sub_const c).abs)
  have heq : (fun n => μ n {ω | ε ≤ |X n ω-c|}) = fun n => ν n {ω | ε ≤ |Y n ω-c|} := by
    funext n
    have he := congrArg (fun m : Measure ℝ => m {v : ℝ | ε ≤ |v-c|}) (hlaw n)
    rw [Measure.map_apply (hX n) hs, Measure.map_apply (hY n) hs] at he
    exact he
  rw [heq]
  exact h ε hε

/-- Standard scalar Gaussian rows give summable tails for pseudo-Lipschitz averages. -/
private theorem gaussian_average_cvI {F : ℝ → ℝ} (hF : Blocks.PLx (fun u : Rows 1 => F (u 0))) :
    Rate.CvI Rate.SummableRate (fun n => Programs.stdG (Fin n))
      (fun n z => (∑ i, F (z i)) / n) (∫ y, F y ∂gaussianReal 0 1) := by
  obtain ⟨C,k,h⟩ := hF
  have hFmeas : Measurable F :=
    (h.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  have hm : MemLp F 4 (gaussianReal 0 1) := by
    have hp := measurePreserving_eval (fun _ : Fin 1 => gaussianReal 0 1) (0 : Fin 1)
    rw [← hp.map_eq]
    exact (memLp_map_measure_iff (g := F) hFmeas.aestronglyMeasurable
      hp.measurable.aemeasurable).2 (Rate.memLp_four_of_pl h)
  intro ε hε
  obtain ⟨K, _, hK⟩ := Rate.lln_pi_fourth_le (gaussianReal 0 1) hm hε
  exact Rate.rateIdeal_summableRate.ofReal_inv_sq (fun _ => prob_le_one) hK

/-- A converging past-dependent scale can be inserted into the Gaussian row average. -/
private theorem scaled_gaussian_average_cvI {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {s : ℝ}
    {X : ∀ n, Ω n → ℝ} (hX : Rate.CvI Rate.SummableRate μ X s)
    {F : ℝ → ℝ} (hF : Blocks.PLx (fun u : Rows 1 => F (u 0))) :
    Rate.CvI Rate.SummableRate (fun n => (μ n).prod (Programs.stdG (Fin n)))
      (fun n z => (∑ i, F (X n z.1 * z.2 i)) / n)
      (∫ y, F (s * y) ∂gaussianReal 0 1) := by
  let hI := Rate.rateIdeal_summableRate
  obtain ⟨L,k,hF'⟩ := hF
  obtain ⟨_,_,hcoord⟩ := Blocks.PLx.coord (0 : Fin 1)
  have hmul : Programs.LocPL (fun (t : ℝ) (u : Rows 1) => t * u 0) s :=
    (Programs.LocPL.param (f := fun t : ℝ => t) (fun _ _ => by simp [Real.norm_eq_abs])).mul
      (Programs.LocPL.of_pl hcoord)
  have hloc : Programs.LocPL (fun (t : ℝ) (u : Rows 1) => F (t * u 0)) s :=
    Programs.LocPL.comp_pl hF' (fun _ : Fin 1 => hmul)
  obtain ⟨D,r',hD,h⟩ := hloc.abs
  have hfixed : Blocks.PLx (fun u : Rows 1 => F (s * u 0)) := by
    refine ⟨D,r',fun u v => ?_⟩
    simpa only [sub_self, norm_zero, zero_add] using h s s u v (by simp) (by simp)
  let G (y : ℝ) := (D * 2 ^ r') * (1 + |y|) ^ (r'+1)
  have hG : Blocks.PLx (fun u : Rows 1 => G (u 0)) :=
    Blocks.PLx.const_mul _ ⟨_, _, by
      simpa [Pi.norm_def] using (Limits.pseudoLipschitz_one_add_norm_pow (k := 1) r')⟩
  have hpoint (t y : ℝ) (ht : |t-s| < 1) : |F (t*y) - F (s*y)| ≤ |t-s| * G y := by
    have h1 := h t s (fun _ => y) (fun _ => y) (by simpa [Real.norm_eq_abs] using ht.le) (by simp)
    simp only [sub_self, norm_zero, add_zero, Real.norm_eq_abs] at h1
    rw [show ‖(fun _ : Fin 1 => y)‖ = |y| by simp [Pi.norm_def]] at h1
    calc
      _ ≤ D * (1 + |y| + |y|) ^ r' * |t-s| := h1
      _ ≤ D * (2 * (1 + |y|)) ^ r' * |t-s| := by
        apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
        apply mul_le_mul_of_nonneg_left _ hD
        exact pow_le_pow_left₀ (by positivity) (by linarith) r'
      _ = |t-s| * ((D * 2 ^ r') * (1 + |y|) ^ r') := by
        rw [mul_pow]
        ring
      _ ≤ |t-s| * G y := by
        apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
        exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith [abs_nonneg y])
          (Nat.le_succ r')) (by positivity)
  have hfst := fun n => (measurePreserving_fst (μ := μ n) (ν := Programs.stdG (Fin n)))
  have hsnd := fun n => (measurePreserving_snd (μ := μ n) (ν := Programs.stdG (Fin n)))
  have hX' := hX.transport hI (fun n => (hfst n).measurable) (fun n => (hfst n).map_eq)
  have hG' := (gaussian_average_cvI hG).transport hI
    (fun n => (hsnd n).measurable) (fun n => (hsnd n).map_eq)
  have hF'' := (gaussian_average_cvI (F := fun y => F (s * y)) hfixed).transport hI
    (fun n => (hsnd n).measurable) (fun n => (hsnd n).map_eq)
  have hdom := hX'.abs_sub.mul hI hG'
  have hdiff : Rate.CvI Rate.SummableRate (fun n => (μ n).prod (Programs.stdG (Fin n)))
      (fun n z => (∑ i, F (X n z.1 * z.2 i)) / n - (∑ i, F (s * z.2 i)) / n) 0 := by
    apply Rate.CvI.of_dom hI (hX' 1 one_pos) (by simpa only [zero_mul] using hdom)
    intro n z hz
    have ht : |X n z.1 - s| < 1 := lt_of_not_ge hz
    rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast]
    rw [mul_div_assoc', Finset.mul_sum]
    exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun i _ => hpoint _ _ ht)) (Nat.cast_nonneg n)
  exact Rate.CvI.congr (fun _ _ => sub_add_cancel _ _) (by simpa only [zero_add] using hdiff.add hI hF'')

/-- The deterministic standard deviations of a fixed example through the forward pass. -/
private def initDeviation (a : Fin B) : ℕ → ℝ
  | 0 => Real.sqrt (∑ j, E.data a j ^ 2)
  | k+1 => Real.sqrt (∫ y, E.φ (initDeviation a k * y) ^ 2 ∂gaussianReal 0 1)

set_option maxHeartbeats 1000000 in
/-- A forward column has the Gaussian empirical-test limit at each canonical hidden scale. -/
private theorem init_column_cvI
    (hi : ∀ i : Fin (H+1), p.a i.castSucc + p.b i.castSucc = if i.val = 0 then 0 else 1/2)
    (a : Fin B) (k : ℕ) (hk : k ≤ H) {F : ℝ → ℝ} (hF : Blocks.PLx (fun u : Rows 1 => F (u 0))) :
    Rate.CvI Rate.SummableRate (primitiveLaw H (d+1))
      (fun n z => (∑ i, F (preact E.φ E.data (initial p z) k a i)) / n)
      (∫ y, F (E.initDeviation a k * y) ∂gaussianReal 0 1) := by
  let hI := Rate.rateIdeal_summableRate
  have measurable_test {G : ℝ → ℝ} (h : Blocks.PLx (fun u : Rows 1 => G (u 0))) : Measurable G := by
    obtain ⟨L,r,h⟩ := h
    exact (h.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  induction k generalizing F with
  | zero =>
    have hFmeas := measurable_test hF
    let s := E.initDeviation a 0
    let X (n : ℕ) (z : Fin n → Fin d → ℝ) := (∑ i, F (∑ j, z i j * E.data a j)) / n
    let Y (n : ℕ) (z : Fin n → ℝ) := (∑ i, F (s * z i)) / n
    have hloc := scaled_gaussian_average_cvI (fun _ => Measure.dirac ()) (Rate.CvI.const hI s)
      (F := F) hF
    have hYM : ∀ n, Measurable (Y n) := fun n =>
      (Finset.measurable_sum _ fun i _ => hFmeas.comp (by fun_prop : Measurable fun z : Fin n → ℝ => s * z i)).div_const _
    have hY : Rate.CvI Rate.SummableRate (fun n => Programs.stdG (Fin n)) Y
        (∫ y, F (s * y) ∂gaussianReal 0 1) :=
      cvI_of_same_law hYM (fun n => (hYM n).comp measurable_snd)
        (fun n => (congrArg (Measure.map (Y n))
          (measurePreserving_snd (μ := Measure.dirac ()) (ν := Programs.stdG (Fin n))).map_eq).symm.trans
          (Measure.map_map (hYM n) measurable_snd)) hloc
    have hdot (n : ℕ) : (Limits.weightLaw n d).map (fun z i => ∑ j, z i j * E.data a j) =
        (Programs.stdG (Fin n)).map (fun y i => s * y i) := by
      change (Measure.pi fun _ : Fin n => Programs.stdG (Fin d)).map _ =
        (Measure.pi fun _ : Fin n => gaussianReal 0 1).map _
      rw [Measure.pi_map_pi (f := fun (_ : Fin n) (z : Fin d → ℝ) => ∑ j, z j * E.data a j)
          (fun _ => (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).mul_const _).aemeasurable),
        Measure.pi_map_pi (f := fun (_ : Fin n) (y : ℝ) => s * y) (fun _ => by fun_prop)]
      simp_rw [gaussian_dot_law, s, initDeviation]
    have hXm (n : ℕ) : Measurable (X n) := by
      unfold X
      fun_prop
    have hA (n : ℕ) : Measurable (fun x : Fin n → ℝ => (∑ i, F (x i)) / n) :=
      (Finset.measurable_sum _ fun i _ => hFmeas.comp (measurable_pi_apply i)).div_const _
    have hx : Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n d) X
        (∫ y, F (s * y) ∂gaussianReal 0 1) := by
      apply cvI_of_same_law hXm hYM _ hY
      intro n
      have he := congrArg (Measure.map (fun x : Fin n → ℝ => (∑ i, F (x i)) / n)) (hdot n)
      have hm₁ : Measurable fun (z : Fin n → Fin d → ℝ) i => ∑ j, z i j * E.data a j := by fun_prop
      have hm₂ : Measurable fun (y : Fin n → ℝ) i => s * y i := by fun_prop
      rw [Measure.map_map (hA n) hm₁, Measure.map_map (hA n) hm₂] at he
      exact he
    have hp n : MeasurePreserving (fun z : Draw H d n => Programs.initCol z.1)
        (primitiveLaw H (d+1) n) (Limits.weightLaw n d) :=
      (show MeasurePreserving Programs.initCol (Limits.weightLaw n (d+1)) (Limits.weightLaw n d) from
        ⟨Programs.measurable_initCol n d, Programs.weightLaw_map_initCol n d⟩).comp measurePreserving_fst
    have h0 : p.a (0 : Layer H) + p.b 0 = 0 := by simpa using hi (0 : Fin (H+1))
    refine Rate.CvI.congr (fun n z => ?_) (hx.transport hI (fun n => (hp n).measurable)
      (fun n => (hp n).map_eq))
    simp [X, Programs.initCol, Fin.init, preact, Ops.linear_apply, initial, Edge.layer, Edge.noise, h0]
  | succ k ih =>
    have hFmeas := measurable_test hF
    have hk' : k < H := by omega
    let m : Fin H := ⟨k, hk'⟩
    haveI (n : ℕ) : IsProbabilityMeasure (Limits.weightLaw n (d+1)) := by
      unfold Limits.weightLaw
      infer_instance
    let Rest (n : ℕ) := (Fin n → Fin (d+1) → ℝ) × (Programs.Univ.Rest H n m → ℝ)
    let ν (n : ℕ) : Measure (Rest n) :=
      (Limits.weightLaw n (d+1)).prod (Programs.Univ.restLaw (gaussianReal 0 1) H n m)
    haveI (n : ℕ) : IsProbabilityMeasure (ν n) := by
      dsimp [ν]
      infer_instance
    let join (n : ℕ) (x : Rest n × (Fin n × Fin n → ℝ)) : Draw H d n :=
      (x.1.1, Programs.Univ.join m (fun i j => x.2 (i,j)) x.1.2)
    have hjoin (n : ℕ) : MeasurePreserving (join n) ((ν n).prod (Programs.stdG (Fin n × Fin n)))
        (primitiveLaw H (d+1) n) := by
      haveI : SFinite (Limits.weightLaw n (d+1)) := inferInstance
      let b := Programs.Univ.blockLaw (gaussianReal 0 1) n
      let u := Programs.Univ.restLaw (gaussianReal 0 1) H n m
      have hc := Programs.Univ.measurePreserving_curry (n := n) (gaussianReal 0 1)
      have hs := (Programs.Univ.measurePreserving_split (n := n) (gaussianReal 0 1) m).symm
        (Programs.Univ.splitEquiv m)
      have hp := hs.comp (Measure.measurePreserving_swap (μ := u) (ν := b))
      have ht := ((MeasurePreserving.id (Limits.weightLaw n (d+1))).prod hp).comp
        (measurePreserving_prodAssoc (Limits.weightLaw n (d+1)) u b)
      let f (x : Rest n × (Fin n × Fin n → ℝ)) :=
        (x.1.1, (Programs.Univ.splitEquiv m).symm ((fun i j => x.2 (i,j)), x.1.2))
      have hf : MeasurePreserving f ((ν n).prod (Programs.stdG (Fin n × Fin n)))
          (primitiveLaw H (d+1) n) :=
        ht.comp ((MeasurePreserving.id (ν n)).prod hc)
      have he : f = join n := funext fun _ => by
        simp only [f, join, Programs.Univ.splitEquiv_symm_apply]
      exact he ▸ hf
    let v (n : ℕ) (x : Rest n) (i : Fin n) :=
      E.φ (preact E.φ E.data (initial p (join n (x, 0))) k a i)
    have hv (n : ℕ) : Measurable (v n) := measurable_pi_iff.2 fun i =>
      E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p k a i).comp
        ((hjoin n).measurable.comp measurable_prodMk_right))
    have hv_eq (n : ℕ) (x : Rest n × (Fin n × Fin n → ℝ)) (i : Fin n) :
        E.φ (preact E.φ E.data (initial p (join n x)) k a i) = v n x.1 i := by
      unfold v
      congr 1
      exact congrFun (E.preact_congr_prefix (U := initial p (join n x))
        (V := initial p (join n (x.1, 0))) k a (fun _ _ => rfl) (fun l hl j j' => by
        have hne : l ≠ m := fun he => (Nat.ne_of_lt hl) (congrArg Fin.val he)
        simp [initial, Edge.noise, join, Programs.Univ.join, hne])) i
    have hsq := ih (Nat.le_of_lt hk') (F := fun y => E.φ y ^ 2)
      (by simpa [pow_two] using E.activation.pl.mul E.activation.pl)
    let A (n : ℕ) (x : Rest n) := (∑ i, v n x i ^ 2) / n
    let W (n : ℕ) (z : Draw H d n) := (∑ i, E.φ (preact E.φ E.data (initial p z) k a i) ^ 2) / n
    have hA (n : ℕ) : Measurable (A n) :=
      (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp (hv n)).pow_const 2).div_const _
    have hW (n : ℕ) : Measurable (W n) :=
      (Finset.measurable_sum _ fun i _ => (E.activation.diff.continuous.measurable.comp
        (E.measurable_initial_preact p k a i)).pow_const 2).div_const _
    have hA' : Rate.CvI Rate.SummableRate ν A
        (∫ y, E.φ (E.initDeviation a k * y) ^ 2 ∂gaussianReal 0 1) := by
      apply cvI_of_same_law hA hW _ hsq
      intro n
      have hf := (measurePreserving_fst (μ := ν n) (ν := Programs.stdG (Fin n × Fin n))).map_eq
      rw [← hf, ← (hjoin n).map_eq, Measure.map_map (hA n) measurable_fst,
        Measure.map_map (hW n) (hjoin n).measurable]
      congr 1
      funext x
      simp only [Function.comp_apply, A, W, hv_eq]
    have hcv := scaled_gaussian_average_cvI ν (hA'.sqrt hI) hF
    let T (n : ℕ) (w : Fin n → ℝ) := (∑ i, F (w i)) / n
    have hTm (n : ℕ) : Measurable (T n) :=
      (Finset.measurable_sum _ fun i _ => hFmeas.comp (measurable_pi_apply i)).div_const _
    have hG (n : ℕ) : Measurable (fun z : Draw H d n => preact E.φ E.data (initial p z) (k+1) a) :=
      measurable_pi_iff.2 fun i => E.measurable_initial_preact p (k+1) a i
    have hread (n : ℕ) (x : Rest n × (Fin n × Fin n → ℝ)) :
        preact E.φ E.data (initial p (join n x)) (k+1) a =
          fun i => (∑ j, x.2 (i,j) * v n x.1 j) / Real.sqrt n := by
      have he : p.a (Fin.succ (⟨k, hk'⟩ : Fin H)).castSucc +
          p.b (Fin.succ (⟨k, hk'⟩ : Fin H)).castSucc = 1/2 := by
        have h : p.a (Fin.succ (⟨k, hk'⟩ : Fin H)).castSucc +
            p.b (Fin.succ (⟨k, hk'⟩ : Fin H)).castSucc = if k + 1 = 0 then 0 else 1/2 :=
          hi ⟨k+1, by omega⟩
        simpa using h
      have hfact : (n : ℝ) ^ (-(1/2 : ℝ)) = (Real.sqrt n)⁻¹ := by
        rw [Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
      funext i
      simp only [preact, hk', ↓reduceDIte, Ops.linear_apply, hv_eq, m, initial, Edge.layer,
        he, Edge.noise, join, Programs.Univ.join, eq_self, mul_assoc, ← Finset.mul_sum, mul_one]
      rw [hfact, div_eq_inv_mul]
    apply cvI_of_same_law (fun n => (hTm n).comp (hG n)) _ _ hcv
    · intro n
      exact (hTm n).comp (measurable_pi_iff.2 fun i => ((hA n).sqrt.comp measurable_fst).mul
        ((measurable_pi_apply i).comp measurable_snd))
    · intro n
      have he := congrArg (Measure.map (fun q : Rest n × (Fin n → ℝ) => T n q.2))
        (Soundness.gaussLayer (ν n) (v n) (hv n))
      rw [← (hjoin n).map_eq, Measure.map_map ((hTm n).comp (hG n)) (hjoin n).measurable]
      have hleft : Measurable (fun x : Rest n × (Fin n × Fin n → ℝ) =>
          (x.1, fun i => (∑ j, x.2 (i,j) * v n x.1 j) / Real.sqrt n)) := by
        rw [show (fun x : Rest n × (Fin n × Fin n → ℝ) =>
            (x.1, fun i => (∑ j, x.2 (i,j) * v n x.1 j) / Real.sqrt n)) =
            fun x => (x.1, preact E.φ E.data (initial p (join n x)) (k+1) a) from
          funext fun x => congrArg (Prod.mk x.1) (hread n x).symm]
        exact measurable_fst.prodMk ((hG n).comp (hjoin n).measurable)
      have hright : Measurable (fun x : Rest n × (Fin n → ℝ) =>
          (x.1, fun i => Real.sqrt (A n x.1) * x.2 i)) := measurable_fst.prodMk
        (measurable_pi_iff.2 fun i => ((hA n).sqrt.comp measurable_fst).mul
          ((measurable_pi_apply i).comp measurable_snd))
      have e₁ := Measure.map_map (μ := (ν n).prod (Programs.stdG (Fin n × Fin n)))
        (g := fun q : Rest n × (Fin n → ℝ) => T n q.2) ((hTm n).comp measurable_snd) hleft
      have e₂ := Measure.map_map (μ := (ν n).prod (Programs.stdG (Fin n)))
        (g := fun q : Rest n × (Fin n → ℝ) => T n q.2) ((hTm n).comp measurable_snd) hright
      have hfun : (T n ∘ fun z : Draw H d n => preact E.φ E.data (initial p z) (k+1) a) ∘ join n =
          (fun q : Rest n × (Fin n → ℝ) => T n q.2) ∘ fun x : Rest n × (Fin n × Fin n → ℝ) =>
            (x.1, fun i => (∑ j, x.2 (i,j) * v n x.1 j) / Real.sqrt n) :=
        funext fun x => by simp only [Function.comp_apply, hread]
      exact (congrArg (fun g => Measure.map g ((ν n).prod (Programs.stdG (Fin n × Fin n)))) hfun).trans
        ((e₁.symm.trans he).trans e₂)

/-- A nonzero continuous squared test has positive expectation under a standard normal. -/
private theorem gaussian_sq_pos {F : ℝ → ℝ} (hF : Continuous F)
    (hint : Integrable (fun y => F y ^ 2) (gaussianReal 0 1)) {y : ℝ} (hy : F y ≠ 0) :
    0 < ∫ x, F x ^ 2 ∂gaussianReal 0 1 := by
  let U := {x : ℝ | F x ≠ 0}
  have hU : IsOpen U := (isClosed_eq hF continuous_const).isOpen_compl
  have hp : gaussianReal 0 1 U ≠ 0 := fun hz =>
    hU.measure_ne_zero volume ⟨y, hy⟩ (gaussianReal_absolutelyContinuous' 0 one_ne_zero hz)
  exact (integral_pos_iff_support_of_nonneg (fun _ => sq_nonneg _) hint).2
    (lt_of_lt_of_le (pos_iff_ne_zero.2 hp) (measure_mono fun x hx => pow_ne_zero _ hx))

/-- Every nonzero example propagates a positive hidden variance. -/
private theorem initDeviation_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (k : ℕ) :
    0 < E.initDeviation a k := by
  induction k with
  | zero =>
    obtain ⟨j,hj⟩ := ha
    exact Real.sqrt_pos.2 ((sq_pos_of_ne_zero hj).trans_le (Finset.single_le_sum
      (fun i _ => sq_nonneg (E.data a i)) (Finset.mem_univ j)))
  | succ k ih =>
    apply Real.sqrt_pos.2
    have hφ : Soundness.PL1 E.φ := by
      obtain ⟨L,r,h⟩ := E.activation.pl
      exact ⟨L,r,fun a b => by simpa [Pi.norm_def, Real.norm_eq_abs] using h (fun _ => a) (fun _ => b)⟩
    exact gaussian_sq_pos (y := 1) (E.activation.diff.continuous.comp (continuous_const.mul continuous_id))
      ((hφ.sq.memLp_scale _ 1).integrable one_le_two) (by
        simpa only [mul_one] using (E.activation.positive _ ih).ne')

/-- At the canonical forward scales, each hidden empirical energy has a positive deterministic limit [eq:initstable]. -/
theorem init_feature_energy (hi : p.InitStable) (l : Fin (H+1)) (post : Bool) :
    ∃ m : ℝ, 0 < m ∧ Vanishes (fun _ z => E.featureEnergy post l (initial p z) - m) := by
  let F (y : ℝ) := if post then E.φ y else y
  have hF : Blocks.PLx (fun u : Rows 1 => F (u 0)) := by
    cases post
    · exact Blocks.PLx.coord 0
    · exact E.activation.pl
  let m (a : Fin B) := ∫ y, F (E.initDeviation a l.val * y) ^ 2 ∂gaussianReal 0 1
  let X (a : Fin B) : Observable H d :=
    fun n z => (∑ i, F (preact E.φ E.data (initial p z) l.val a i) ^ 2) / n
  have hcv (a : Fin B) : Rate.CvI Rate.SummableRate (primitiveLaw H (d+1)) (X a) (m a) :=
    E.init_column_cvI p hi.1 a l.val (Nat.le_of_lt_succ l.isLt) (F := fun y => F y ^ 2)
      (by simpa only [pow_two] using hF.mul hF)
  obtain ⟨a,j,hj⟩ := E.nonzero
  have hs := E.initDeviation_pos a ⟨j,hj⟩ l.val
  have hF₁ : Soundness.PL1 F := by
    obtain ⟨L,r,h⟩ := hF
    exact ⟨L,r,fun x y => by simpa [Pi.norm_def, Real.norm_eq_abs] using h (fun _ => x) (fun _ => y)⟩
  have hm : 0 < m a := gaussian_sq_pos (y := 1) (hF₁.continuous.comp (continuous_const.mul continuous_id))
    ((hF₁.sq.memLp_scale _ 1).integrable one_le_two) (by
      cases post
      · simpa [F] using hs.ne'
      · simpa [F] using (E.activation.positive _ hs).ne')
  have hmn (b : Fin B) : 0 ≤ m b := integral_nonneg fun _ => sq_nonneg _
  have hB : (0 : ℝ) < B := by exact_mod_cast a.pos
  refine ⟨(∑ b, m b) / B, div_pos (hm.trans_le
    (Finset.single_le_sum (fun b _ => hmn b) (Finset.mem_univ a))) hB, ?_⟩
  have h₁ := Rate.CvI.finset_sum Rate.rateIdeal_summableRate Finset.univ (fun b _ => hcv b)
  have h₂ := h₁.comp Rate.rateIdeal_summableRate (fun x => x / (B : ℝ))
    (continuous_id.div_const _).continuousAt
  have h₃ := ProgramsAS.ae_tendsto_of_summable h₂ (widthLaw H d) (fun n z => z n)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
  unfold Vanishes
  filter_upwards [h₃] with z hz
  have hlim : Tendsto (fun n => E.featureEnergy post l (initial p (z n))) atTop
      (𝓝 ((∑ b, m b) / (B : ℝ))) := by
    apply hz.congr'
    filter_upwards with n
    simp only [X, featureEnergy, feature, F, ← Finset.sum_div, div_div]
    rw [Finset.sum_comm]
  have hc : Tendsto (fun _ : ℕ => (∑ b, m b) / (B : ℝ)) atTop (𝓝 ((∑ b, m b) / (B : ℝ))) :=
    tendsto_const_nhds
  simpa only [sub_self] using hlim.sub hc

/-- An initial logit is measurable on the same draw as its preactivations. -/
private theorem measurable_initial_logit {n : ℕ} (a : Fin B) :
    Measurable (fun z : Draw H d n => logits E.φ E.data (initial p z) a) := by
  simp only [logits, Ops.linear_apply, mul_one]
  exact Finset.measurable_sum _ fun i _ => (measurable_initial_edge p (.output i)).mul
    (E.activation.diff.continuous.measurable.comp (E.measurable_initial_preact p H a i))

/-- Gaussian tails vanish at infinity, including after an independent past is added. -/
private theorem tight_gaussian_abs {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (ν : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (ν n)] :
    Programs.Tight (fun n => (ν n).prod (gaussianReal 0 1)) (fun _ q => |q.2|) := by
  let A (m : ℕ) := {x : ℝ | (m : ℝ) < |x|}
  have hm (m : ℕ) : MeasurableSet (A m) := measurableSet_lt measurable_const measurable_id.abs
  have ha : Antitone A := fun m k h x hx =>
    show (m : ℝ) < |x| from (Nat.cast_le.mpr h).trans_lt (show (k : ℝ) < |x| from hx)
  have hzero : (⋂ m, A m) = ∅ := by
    apply Set.eq_empty_of_forall_notMem
    intro x h
    obtain ⟨m, hm⟩ := exists_nat_ge |x|
    exact (not_lt_of_ge hm) (Set.mem_iInter.1 h m)
  have ht := tendsto_measure_iInter_atTop (μ := gaussianReal 0 1)
    (fun m => (hm m).nullMeasurableSet) ha ⟨0, measure_ne_top _ _⟩
  rw [hzero, measure_empty] at ht
  intro δ hδ
  obtain ⟨m, h⟩ := ((tendsto_order.1 ht).2 δ hδ).exists
  refine ⟨m, Eventually.of_forall fun n => ?_⟩
  have hp : MeasurePreserving Prod.snd ((ν n).prod (gaussianReal 0 1)) (gaussianReal 0 1) :=
    measurePreserving_snd
  exact (hp.measure_preimage (hm m).nullMeasurableSet).le.trans h.le

/-- Tightness is invariant under an eventual equality of real-valued marginal laws. -/
private theorem tight_abs_iff_same_law {Ω Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    [∀ n, MeasurableSpace (Ω' n)] {μ : ∀ n, Measure (Ω n)} {ν : ∀ n, Measure (Ω' n)}
    {X : ∀ n, Ω n → ℝ} {Y : ∀ n, Ω' n → ℝ}
    (hX : ∀ n, Measurable (X n)) (hY : ∀ n, Measurable (Y n))
    (hlaw : ∀ᶠ n in atTop, (μ n).map (X n) = (ν n).map (Y n)) :
    Programs.Tight μ (fun n ω => |X n ω|) ↔ Programs.Tight ν (fun n ω => |Y n ω|) := by
  have htail (C : ℝ) : ∀ᶠ n in atTop, μ n {ω | C < |X n ω|} = ν n {ω | C < |Y n ω|} := by
    filter_upwards [hlaw] with n hn
    have hs : MeasurableSet {x : ℝ | C < |x|} := measurableSet_lt measurable_const measurable_id.abs
    have he := congrArg (fun m : Measure ℝ => m {x : ℝ | C < |x|}) hn
    rw [Measure.map_apply (hX n) hs, Measure.map_apply (hY n) hs] at he
    exact he
  constructor
  · intro h δ hδ
    obtain ⟨C,hC⟩ := h δ hδ
    refine ⟨C, ?_⟩
    filter_upwards [hC, htail C] with n h₁ h₂
    exact h₂.symm.le.trans h₁
  · intro h δ hδ
    obtain ⟨C,hC⟩ := h δ hδ
    refine ⟨C, ?_⟩
    filter_upwards [hC, htail C] with n h₁ h₂
    exact h₂.le.trans h₁

set_option maxHeartbeats 1000000 in
/-- The readout scale is determined by the conditional Gaussian variance of one nonzero column. -/
private theorem initial_logit_scale
    (hi : ∀ i : Fin (H+1), p.a i.castSucc + p.b i.castSucc = if i.val = 0 then 0 else 1/2) :
    BoundedScale (fun _ z => ‖logits E.φ E.data (initial p z)‖) ↔ 1/2 ≤ p.outInit := by
  let Ω (n : ℕ) := (Programs.Idx H n → ℝ) × (Fin n → Fin d → ℝ)
  let ν (n : ℕ) : Measure (Ω n) := (Programs.matsLaw H n).prod (Limits.weightLaw n d)
  haveI (n : ℕ) : IsProbabilityMeasure (ν n) := by
    dsimp [ν]
    infer_instance
  let join (n : ℕ) (z : Ω n × (Fin n → ℝ)) : Draw H d n :=
    (Programs.snocCol (z.1.2, z.2), z.1.1)
  have hjoin (n : ℕ) : MeasurePreserving (join n) ((ν n).prod (Programs.stdG (Fin n)))
      (primitiveLaw H (d+1) n) := by
    have ha := (MeasurePreserving.id (Programs.matsLaw H n)).prod (Programs.measurePreserving_snocCol n d)
    have hb := ha.comp (measurePreserving_prodAssoc (Programs.matsLaw H n)
      (Limits.weightLaw n d) (Programs.stdG (Fin n)))
    exact Measure.measurePreserving_swap.comp hb
  let x (a : Fin B) (n : ℕ) (r : Ω n) (i : Fin n) :=
    E.φ (preact E.φ E.data (initial p (join n (r,0))) H a i)
  have hx (a : Fin B) (n : ℕ) (i : Fin n) : Measurable (fun r => x a n r i) :=
    E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p H a i).comp
      ((hjoin n).measurable.comp measurable_prodMk_right))
  have hxe (a : Fin B) (n : ℕ) (r : Ω n) (v : Fin n → ℝ) (i : Fin n) :
      E.φ (preact E.φ E.data (initial p (join n (r,v))) H a i) = x a n r i := by
    unfold x
    congr 1
    exact congrFun (E.preact_congr_prefix (U := initial p (join n (r,v)))
      (V := initial p (join n (r,0))) H a (fun i j => by
      simp [initial, Edge.noise, join, Programs.snocCol]) (fun _ _ _ _ => rfl)) i
  let A (a : Fin B) (n : ℕ) (r : Ω n) := (∑ i, x a n r i ^ 2) / n
  have hA (a : Fin B) (n : ℕ) : Measurable (A a n) :=
    (Finset.measurable_sum _ fun i _ => (hx a n i).pow_const 2).div_const _
  have hcv (a : Fin B) : Rate.CvI Rate.SummableRate ν (A a)
      (∫ y, E.φ (E.initDeviation a H * y) ^ 2 ∂gaussianReal 0 1) := by
    have hh := E.init_column_cvI p hi a H le_rfl (F := fun y => E.φ y ^ 2)
      (by simpa [pow_two] using E.activation.pl.mul E.activation.pl)
    let W (n : ℕ) (z : Draw H d n) := (∑ i, E.φ (preact E.φ E.data (initial p z) H a i) ^ 2) / n
    have hW (n : ℕ) : Measurable (W n) := (Finset.measurable_sum _ fun i _ =>
      (E.activation.diff.continuous.measurable.comp (E.measurable_initial_preact p H a i)).pow_const 2).div_const _
    apply cvI_of_same_law (hA a) hW _ hh
    intro n
    have hf := (measurePreserving_fst (μ := ν n) (ν := Programs.stdG (Fin n))).map_eq
    rw [← hf, ← (hjoin n).map_eq, Measure.map_map (hA a n) measurable_fst,
      Measure.map_map (hW n) (hjoin n).measurable]
    congr 1
    funext ⟨r,v⟩
    simp only [Function.comp_apply, A, W, hxe]
  let e := (1/2 : ℝ) - p.outInit
  let Y (a : Fin B) (n : ℕ) (z : Ω n × ℝ) := (n : ℝ) ^ e * (Real.sqrt (A a n z.1) * z.2)
  let μ (n : ℕ) := (ν n).prod (gaussianReal 0 1)
  have hYm (a : Fin B) (n : ℕ) : Measurable (Y a n) :=
    (((hA a n).sqrt.comp measurable_fst).mul measurable_snd).const_mul _
  have hT (a : Fin B) : BoundedScale (fun _ z => logits E.φ E.data (initial p z) a) ↔
      Programs.Tight μ (fun n z => |Y a n z|) := by
    apply tight_abs_iff_same_law (fun _ => E.measurable_initial_logit p a) (hYm a)
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    rw [← (hjoin n).map_eq, Measure.map_map (E.measurable_initial_logit p a) (hjoin n).measurable]
    apply Programs.map_prod_congr (ν n) _ _
      ((E.measurable_initial_logit p a).comp (hjoin n).measurable) (hYm a n)
    intro r
    have hpos : (0 : ℝ) < n := by exact_mod_cast hn
    have hpow : (n : ℝ) ^ (-p.outInit) = (n : ℝ) ^ e * (Real.sqrt n)⁻¹ := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_neg hpos.le, ← Real.rpow_add hpos]
      rw [show e + -(1/2 : ℝ) = -p.outInit by
        dsimp [e]
        ring]
    have hsc : (n : ℝ) ^ (-p.outInit) * Real.sqrt (∑ i, x a n r i ^ 2) =
        (n : ℝ) ^ e * Real.sqrt (A a n r) := by
      rw [hpow]
      dsimp only [A]
      rw [Real.sqrt_div (Finset.sum_nonneg fun i _ => sq_nonneg _)]
      ring
    have hsum (w : Fin n → ℝ) :
        logits E.φ E.data (initial p (join n (r,w))) a =
          (n : ℝ) ^ (-p.outInit) * ∑ i, w i * x a n r i := by
      simp only [logits, Ops.linear_apply, mul_one, hxe, initial, Edge.layer, Edge.noise, join,
        Programs.snocCol, Fin.snoc_last, AbcdParam.outInit, mul_assoc, ← Finset.mul_sum]
    have hh := congrArg (Measure.map (fun y : ℝ => (n : ℝ) ^ (-p.outInit) * y))
      (gaussian_dot_law (x a n r))
    have m₁ : Measurable fun y : ℝ => (n : ℝ) ^ (-p.outInit) * y := by fun_prop
    have m₂ : Measurable fun w : Fin n → ℝ => ∑ j, w j * x a n r j :=
      Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).mul_const _
    have m₃ : Measurable fun y : ℝ => Real.sqrt (∑ j, x a n r j ^ 2) * y := by fun_prop
    rw [Measure.map_map m₁ m₂, Measure.map_map m₁ m₃] at hh
    have hl : (fun w : Fin n → ℝ => logits E.φ E.data (initial p (join n (r,w))) a) =
        (fun y : ℝ => (n : ℝ) ^ (-p.outInit) * y) ∘ fun w => ∑ j, w j * x a n r j :=
      funext hsum
    have hr : ((fun y : ℝ => (n : ℝ) ^ (-p.outInit) * y) ∘ fun y => Real.sqrt (∑ j, x a n r j ^ 2) * y) =
        fun b => Y a n (r, b) :=
      funext fun b => by simp only [Function.comp_apply, Y]; rw [← mul_assoc, hsc, mul_assoc]
    exact (congrArg (fun g => Measure.map g (Programs.stdG (Fin n))) hl).trans
      (hh.trans (congrArg (fun g => Measure.map g (gaussianReal 0 1)) hr))
  constructor
  · intro h
    by_contra hbad
    have he : 0 < e := sub_pos.mpr (lt_of_not_ge hbad)
    obtain ⟨a,j,hj⟩ := E.nonzero
    let s := Real.sqrt (∫ y, E.φ (E.initDeviation a H * y) ^ 2 ∂gaussianReal 0 1)
    have hs : 0 < s := E.initDeviation_pos a ⟨j,hj⟩ (H+1)
    have hc := (hcv a).sqrt Rate.rateIdeal_summableRate
    let U := {y : ℝ | 1 < |y|}
    have hU : IsOpen U := isOpen_lt continuous_const continuous_abs
    have hu : 0 < gaussianReal 0 1 U := pos_iff_ne_zero.2 fun h =>
      hU.measure_ne_zero volume ⟨2, by norm_num [U]⟩ (gaussianReal_absolutelyContinuous' 0 one_ne_zero h)
    let δ := (gaussianReal 0 1 U / 2) / 2
    have hδ : 0 < δ := ENNReal.half_pos (ENNReal.half_pos hu.ne').ne'
    have hdom (n : ℕ) (z : Draw H d n) : |logits E.φ E.data (initial p z) a| ≤
        |‖logits E.φ E.data (initial p z)‖| := by
      rw [abs_of_nonneg (norm_nonneg _), ← Real.norm_eq_abs]
      exact norm_le_pi_norm (logits E.φ E.data (initial p z)) a
    have ht := (hT a).mp (Programs.Tight.mono (Eventually.of_forall hdom) h)
    obtain ⟨C,hC⟩ := ht δ hδ
    have hsmall := Soundness.eventually_le_of_tendsto
      (Rate.rateIdeal_summableRate.null (hc (s/2) (half_pos hs))) hδ
    have hlarge : ∀ᶠ n : ℕ in atTop, C / (s/2) < (n : ℝ) ^ e :=
      ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_gt_atTop _
    obtain ⟨n,hnC,hnS,hnL⟩ := (hC.and (hsmall.and hlarge)).exists
    have hp₁ : MeasurePreserving Prod.fst (μ n) (ν n) := measurePreserving_fst
    have hp₂ : MeasurePreserving Prod.snd (μ n) (gaussianReal 0 1) := measurePreserving_snd
    let V := {r : Ω n | s/2 ≤ |Real.sqrt (A a n r) - s|}
    have hV : MeasurableSet V := measurableSet_le measurable_const (((hA a n).sqrt.sub_const s).abs)
    have hsub : Prod.snd ⁻¹' U ⊆ Prod.fst ⁻¹' V ∪ {z | C < |Y a n z|} := by
      intro z hz
      by_cases hb : z.1 ∈ V
      · exact Or.inl hb
      · right
        have hσ : s/2 ≤ Real.sqrt (A a n z.1) := by
          have hb' : |Real.sqrt (A a n z.1) - s| < s/2 := lt_of_not_ge hb
          have h := (abs_lt.mp hb').1
          linarith
        have hg : 1 ≤ |z.2| := le_of_lt hz
        have hpow : 0 ≤ (n : ℝ) ^ e := Real.rpow_nonneg (Nat.cast_nonneg n) _
        calc
          C < (n : ℝ) ^ e * (s/2) := (div_lt_iff₀ (half_pos hs)).1 hnL
          _ ≤ (n : ℝ) ^ e * (Real.sqrt (A a n z.1) * |z.2|) := by
            exact mul_le_mul_of_nonneg_left (hσ.trans
              (le_mul_of_one_le_right (Real.sqrt_nonneg _) hg)) hpow
          _ = |Y a n z| := by
            simp only [Y, abs_mul, abs_of_nonneg hpow, abs_of_nonneg (Real.sqrt_nonneg _)]
    have hle : gaussianReal 0 1 U ≤ δ + δ := by
      rw [← hp₂.measure_preimage hU.measurableSet.nullMeasurableSet]
      refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ hnC))
      rw [hp₁.measure_preimage hV.nullMeasurableSet]
      exact hnS
    rw [show δ + δ = gaussianReal 0 1 U / 2 from ENNReal.add_halves _] at hle
    exact (not_le_of_gt (ENNReal.half_lt_self hu.ne' (measure_ne_top _ _))) hle
  · intro h
    have he : e ≤ 0 := sub_nonpos.mpr h
    have hrow (a : Fin B) : BoundedScale (fun _ z => logits E.φ E.data (initial p z) a) := by
      apply (hT a).mpr
      have hc := ((hcv a).sqrt Rate.rateIdeal_summableRate).transport Rate.rateIdeal_summableRate
        (fun n => measurable_fst) (fun n => (measurePreserving_fst (μ := ν n) (ν := gaussianReal 0 1)).map_eq)
      have hscale := Soundness.tight_of_cvP (hc.of_subset (J := Rate.ProbRate) Rate.rateIdeal_summableRate.null)
      have hg := tight_gaussian_abs ν
      have hprod := hscale.mul hg (fun _ q => abs_nonneg q.2)
      apply Programs.Tight.mono _ hprod
      filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn z
      have hp : 0 ≤ (n : ℝ) ^ e := Real.rpow_nonneg (Nat.cast_nonneg n) _
      have hle : (n : ℝ) ^ e ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) he
      simp only [Y, abs_mul, abs_of_nonneg hp, abs_of_nonneg (Real.sqrt_nonneg _)]
      exact mul_le_of_le_one_left (mul_nonneg (Real.sqrt_nonneg _) (abs_nonneg _)) hle
    apply Programs.Tight.mono _ (Programs.Tight.sum (Y := fun a n z =>
      |logits E.φ E.data (initial p z) a|) Finset.univ (fun a _ => hrow a))
    filter_upwards with n z
    rw [abs_of_nonneg (norm_nonneg _)]
    exact (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2 fun a => by
      rw [Real.norm_eq_abs]
      exact Finset.single_le_sum (f := fun a => |logits E.φ E.data (initial p z) a|)
        (fun _ _ => abs_nonneg _) (Finset.mem_univ a)

/-- At the first mismatched scale only the current matrix contributes a width power. -/
private theorem prefeature_energy_rescale (q : AbcdParam (H+1)) (l : Fin (H+1))
    (hprefix : ∀ j : Fin (H+1), j.val < l.val →
      p.a j.castSucc + p.b j.castSucc = q.a j.castSucc + q.b j.castSucc)
    {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.featureEnergy false l (initial p z) =
      (n : ℝ) ^ ((q.a l.castSucc + q.b l.castSucc - (p.a l.castSucc + p.b l.castSucc)) * 2) *
        E.featureEnergy false l (initial q z) := by
  let u := q.a l.castSucc + q.b l.castSucc - (p.a l.castSucc + p.b l.castSucc)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hw (e : Edge H d n) (he : e.layer = l.castSucc) :
      initial p z e = (n : ℝ) ^ u * initial q z e := by
    simp only [initial, he, ← mul_assoc, ← Real.rpow_add hn']
    rw [show u + -(q.a l.castSucc + q.b l.castSucc) = -(p.a l.castSucc + p.b l.castSucc) by
      dsimp [u]
      ring]
  have hpre (i : Fin n) (a : Fin B) :
      preact E.φ E.data (initial p z) l.val a i =
        (n : ℝ) ^ u * preact E.φ E.data (initial q z) l.val a i := by
    rcases l with ⟨k,hk⟩
    cases k with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hw (.input i j) (Fin.ext rfl), mul_assoc]
    | succ k =>
      have hk' : k < H := by omega
      have hprevious := E.preact_congr_prefix (U := initial p z) (V := initial q z) k a
        (fun j j' => by
          have h := hprefix (0 : Fin (H+1)) (by simp)
          simpa only [initial, Edge.layer, Fin.castSucc_zero] using
            congrArg (fun t : ℝ => (n : ℝ) ^ (-t) * (Edge.input (H := H) j j').noise z) h)
        (fun j hj i i' => by
          have h := hprefix j.succ (by
            change j.val + 1 < k + 1
            omega)
          simp only [initial, Edge.layer, h])
      simp only [preact, hk', ↓reduceDIte, Ops.linear_apply, mul_one, hprevious, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hw (.middle ⟨k,hk'⟩ i j) (Fin.ext rfl), mul_assoc]
  have hs : ((n : ℝ) ^ u) ^ (2 : ℕ) = (n : ℝ) ^ (u * 2) := by
    simpa only [Nat.cast_ofNat] using (Real.rpow_mul_natCast hn'.le u 2).symm
  change E.featureEnergy false l (initial p z) =
    (n : ℝ) ^ (u * 2) * E.featureEnergy false l (initial q z)
  simp only [featureEnergy, feature, Bool.false_eq_true, if_false, hpre, mul_pow, hs,
    ← Finset.mul_sum, mul_div_assoc']

/-- Subtracting the proposed limit is equivalent to convergence to that limit. -/
private theorem tends_of_vanishes_sub {X : Observable H d} {m : ℝ}
    (h : Vanishes (fun n z => X n z - m)) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => X n (z n)) atTop (𝓝 m) := by
  unfold Vanishes at h
  filter_upwards [h] with z hz
  have hc : Tendsto (fun _ : ℕ => m) atTop (𝓝 m) := tendsto_const_nhds
  simpa only [sub_add_cancel, zero_add] using hz.add hc

/-- Two-sided eventual bounds force a zero power multiplying a positive limit. -/
private theorem exponent_eq_zero_of_energy {X Y : Observable H d} {m e : ℝ} (hm : 0 < m)
    (hX : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => X n (z n)) atTop (𝓝 m))
    (hu : Upper Y) (hl : Lower Y)
    (hEq : ∀ᶠ n in atTop, ∀ z, Y n z = (n : ℝ) ^ e * X n z) : e = 0 := by
  obtain ⟨C,_,hC⟩ := hu
  obtain ⟨c,hc,hc'⟩ := hl
  obtain ⟨z,hz,hzC,hzc⟩ := (hX.and (hC.and hc')).exists
  rcases lt_trichotomy e 0 with hneg | he | hpos
  · exfalso
    have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ e) atTop (𝓝 0) := by
      simpa only [neg_neg, Function.comp_def] using (tendsto_rpow_neg_atTop (neg_pos.mpr hneg)).comp
        tendsto_natCast_atTop_atTop
    have hprod : Tendsto (fun n : ℕ => (n : ℝ) ^ e * X n (z n)) atTop (𝓝 0) := by
      simpa only [zero_mul] using hr.mul hz
    have hv := hprod.congr' (hEq.mono fun n hn => (hn (z n)).symm)
    obtain ⟨n,hn,hn'⟩ := (((tendsto_order.1 hv).2 c hc).and hzc).exists
    exact (not_lt_of_ge hn') hn
  · exact he
  · exfalso
    have hlo := (tendsto_order.1 hz).1 (m/2) (half_lt_self hm)
    have hhi : ∀ᶠ n : ℕ in atTop, C / (m/2) < (n : ℝ) ^ e :=
      ((tendsto_rpow_atTop hpos).comp tendsto_natCast_atTop_atTop).eventually_gt_atTop _
    obtain ⟨n,hnEq,hnlo,hnhi,hnC⟩ := (hEq.and (hlo.and (hhi.and hzC))).exists
    have hcontr : C < Y n (z n) :=
      calc
        C < (n : ℝ) ^ e * (m/2) := (div_lt_iff₀ (half_pos hm)).1 hnhi
        _ ≤ (n : ℝ) ^ e * X n (z n) :=
          mul_le_mul_of_nonneg_left hnlo.le (Real.rpow_nonneg (Nat.cast_nonneg n) _)
        _ = Y n (z n) := (hnEq _).symm
    exact (not_lt_of_ge hnC) hcontr

/-- The init RMS and tight readout criteria, including NNGP scale [lemma:stabilityconditionsinit]. -/
theorem init_scales : E.StableInit p ↔ p.InitStable := by
  constructor
  · intro h
    let q := AbcdParam.ntp (H+1)
    have hq : q.InitStable := by
      constructor
      · intro j
        have hne : j.castSucc ≠ Fin.last (H+1) := fun h => j.isLt.ne (congrArg Fin.val h)
        by_cases hj : j.val = 0
        · have hj' : j = 0 := Fin.ext hj
          simp [q, AbcdParam.ntp, AbcdParam.uniform, hne, hj, hj']
        · have hj' : j ≠ 0 := fun h => hj (by simp [h])
          norm_num [q, AbcdParam.ntp, AbcdParam.uniform, hne, hj, hj']
      · norm_num [q, AbcdParam.ntp, AbcdParam.uniform, AbcdParam.outInit]
    have hforward (k : ℕ) : ∀ hk : k < H+1,
        p.a (Fin.castSucc ⟨k,hk⟩) + p.b (Fin.castSucc ⟨k,hk⟩) = if k = 0 then 0 else 1/2 := by
      induction k using Nat.strong_induction_on with
      | _ k ih =>
        intro hk
        let l : Fin (H+1) := ⟨k,hk⟩
        have hprefix (j : Fin (H+1)) (hj : j.val < l.val) :
            p.a j.castSucc + p.b j.castSucc = q.a j.castSucc + q.b j.castSucc :=
          (ih j.val hj j.isLt).trans (hq.1 j).symm
        obtain ⟨m,hm,hlim⟩ := E.init_feature_energy q hq l false
        have hs := h.2 false l
        have he := exponent_eq_zero_of_energy hm (tends_of_vanishes_sub hlim) hs.1 hs.2
          ((eventually_gt_atTop (0 : ℕ)).mono fun _ hn z =>
            E.prefeature_energy_rescale p q l hprefix hn z)
        change p.a l.castSucc + p.b l.castSucc = if l.val = 0 then 0 else 1/2
        rw [← hq.1 l]
        linarith
    have hh (j : Fin (H+1)) := hforward j.val j.isLt
    exact ⟨hh, (E.initial_logit_scale p hh).mp h.1⟩
  · intro hi
    refine ⟨(E.initial_logit_scale p hi.1).mpr hi.2, ?_⟩
    intro post l
    obtain ⟨m,hm,hV⟩ := E.init_feature_energy p hi l post
    have hlim := tends_of_vanishes_sub hV
    refine ⟨⟨m+1, by linarith, ?_⟩, ⟨m/2, half_pos hm, ?_⟩⟩
    · exact hlim.mono fun _ hz => ((tendsto_order.1 hz).2 (m+1) (by linarith)).mono fun _ hn => hn.le
    · exact hlim.mono fun _ hz => ((tendsto_order.1 hz).1 (m/2) (half_lt_self hm)).mono fun _ hn => hn.le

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

/-- The initial optimizer input is a measurable function of the draw. -/
private theorem measurable_gradSize_zero (S : Schedule B) (l : Layer H) (n : ℕ) :
    Measurable (E.gradSize p S 0 l n) := by
  have hφ := E.activation.diff.continuous.measurable
  obtain ⟨C, k, hderiv⟩ := E.activation.derivative
  have hD : Measurable (deriv E.φ) :=
    (hderiv.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  have hpre := fun k a i => E.measurable_initial_preact p (n := n) k a i
  have hup (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun z : Draw H d n => upstream E.φ E.data (initial p z) k a i) := by
    induction k generalizing i with
    | zero => exact measurable_initial_edge p (.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, hk, ↓reduceDIte, Ops.linearT_apply, mul_one]
        exact Finset.measurable_sum _ fun j _ => ((ih j).mul (hD.comp (hpre (H-k) a j))).mul
          (measurable_initial_edge p (.middle ⟨H-1-k, by omega⟩ j i))
      · simp [upstream, hk]
  have hsens (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun z : Draw H d n => sensitivity E.φ E.data (initial p z) k a i) :=
    (hup (H-k) a i).mul (hD.comp (hpre k a i))
  have hjac (a : Fin B) (e : Edge H d n) :
      Measurable (fun z : Draw H d n => jacobian E.φ E.data (initial p z) a e) := by
    cases e with
    | input i j => exact (hsens 0 a i).mul_const _
    | middle k i j => exact (hsens (k.val+1) a i).mul (hφ.comp (hpre k.val a j))
    | output j => exact hφ.comp (hpre H a j)
  have hf : Measurable (fun z : Draw H d n => logits E.φ E.data (initial p z)) := by
    exact measurable_pi_iff.2 fun a => E.measurable_initial_logit p a
  have hu (e : Edge H d n) : Measurable
      (fun z : Draw H d n => optimizerInput p E.φ E.data (E.routine S) 0 (initial p z) e ^ 2) := by
    unfold optimizerInput
    apply Measurable.pow_const
    apply Measurable.const_mul
    refine Finset.measurable_sum _ fun a _ => Measurable.mul ?_ (hjac a e)
    obtain ⟨L, degree, h⟩ := S.regular 0 a
    exact h.continuous.measurable.comp hf
  change Measurable (fun z : Draw H d n =>
    layerMeanSq (optimizerInput p E.φ E.data (E.routine S) 0 (initial p z)) l)
  unfold layerMeanSq
  apply Measurable.div_const
  unfold layerSum
  split
  · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hu (.input i j)
  · split
    · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hu (.middle _ i j)
    · exact Finset.measurable_sum _ fun j _ => hu (.output j)

/-- A positive eventual floor amplified by a growing width power contradicts tightness. -/
private theorem not_boundedScale_of_growth {X Y : Observable H d} {e : ℝ} (he : 0 < e)
    (hm : ∀ n, Measurable (X n)) (hX : Lower X)
    (hXY : ∀ᶠ n in atTop, ∀ z, Y n z = (n : ℝ) ^ e * X n z) :
    ¬ BoundedScale Y := by
  obtain ⟨c, hc, hfloor⟩ := hX
  have hbad := ProgramsAS.tendsto_zero_of_ae_eventually (widthLaw H d) (fun n z => z n)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
    (A := fun n => {z | X n z < c}) (fun n => measurableSet_lt (hm n) measurable_const)
    (hfloor.mono fun _ hz => hz.mono fun _ hn => not_lt.mpr hn)
  intro hY
  let δ := ENNReal.ofReal (1/4)
  have hδ : 0 < δ := by
    dsimp [δ]
    positivity
  obtain ⟨C, hC⟩ := hY δ hδ
  have hsmall := (tendsto_order.1 hbad).2 δ hδ
  have hlarge : ∀ᶠ n : ℕ in atTop, C / c < (n : ℝ) ^ e :=
    ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_gt_atTop _
  obtain ⟨n, hnXY, hnlarge, hnC, hnsmall⟩ :=
    (hXY.and (hlarge.and (hC.and hsmall))).exists
  have hpower : 0 ≤ (n : ℝ) ^ e := Real.rpow_nonneg (Nat.cast_nonneg n) _
  have hcover : (Set.univ : Set (Draw H d n)) ⊆
      {z | X n z < c} ∪ {z | C < |Y n z|} := by
    intro z _
    by_cases hz : X n z < c
    · exact Or.inl hz
    · right
      calc
        C < (n : ℝ) ^ e * c := (div_lt_iff₀ hc).1 hnlarge
        _ ≤ (n : ℝ) ^ e * X n z := mul_le_mul_of_nonneg_left (le_of_not_gt hz) hpower
        _ = Y n z := (hnXY z).symm
        _ ≤ |Y n z| := le_abs_self _
  have hle : (1 : ENNReal) ≤ δ + δ :=
    calc
      1 = primitiveLaw H (d+1) n Set.univ := measure_univ.symm
      _ ≤ _ := measure_mono hcover
      _ ≤ δ + δ := (measure_union_le _ _).trans (add_le_add hnsmall.le hnC)
  have hlt : δ + δ < 1 := by
    dsimp [δ]
    rw [← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1/4) (by norm_num : (0 : ℝ) ≤ 1/4)]
    exact ENNReal.ofReal_lt_one.2 (by norm_num)
  exact (not_le_of_gt hlt) hle

/-- Rescaling every entry of a tensor rescales its mean square by the square of that factor. -/
private theorem layerMeanSq_rescale {n : ℕ} (U V : Weights H d n) (l : Layer H) (c : ℝ)
    (h : ∀ e, e.layer = l → U e = c * V e) :
    layerMeanSq U l = c ^ 2 * layerMeanSq V l := by
  have hsq (e : Edge H d n) (he : e.layer = l) : U e ^ 2 = c ^ 2 * V e ^ 2 := by
    rw [h _ he, mul_pow]
  unfold layerMeanSq
  rw [mul_div_assoc']
  congr 1
  unfold layerSum
  split
  next h₀ =>
    have he (i : Fin n) (j : Fin d) : (Edge.input (H := H) i j).layer = l := Fin.ext h₀.symm
    have hterm (i : Fin n) (j : Fin d) := hsq (.input i j) (he i j)
    simp_rw [hterm, ← Finset.mul_sum]
  next h₀ =>
    try simp only [h₀, ↓reduceDIte]
    split
    next hl =>
      have he (i j : Fin n) :
          (Edge.middle (d := d) (⟨l.val - 1, by omega⟩ : Fin H) i j).layer = l := by
        apply Fin.ext
        change l.val - 1 + 1 = l.val
        omega
      have hterm (i j : Fin n) := hsq _ (he i j)
      simp_rw [hterm, ← Finset.mul_sum]
    next hl =>
      have he (j : Fin n) : (Edge.output (d := d) j).layer = l := by
        apply Fin.ext
        change H + 1 = l.val
        omega
      have hterm (j : Fin n) := hsq (.output j) (he j)
      simp_rw [hterm, ← Finset.mul_sum]

/-- At time zero, changing only optimizer exponents rescales each tensor by its own width power. -/
private theorem gradSize_zero_rescale (q : AbcdParam (H+1)) (ha : p.a = q.a) (hb : p.b = q.b)
    (S : Schedule B) (l : Layer H) {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.gradSize p S 0 l n z = (n : ℝ) ^ ((p.d l - q.d l) * 2) * E.gradSize q S 0 l n z := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hW : initial p z = initial q z := by
    funext e
    simp only [initial, ha, hb]
  let U := optimizerInput p E.φ E.data (E.routine S) 0 (initial p z)
  let V := optimizerInput q E.φ E.data (E.routine S) 0 (initial q z)
  change layerMeanSq U l = (n : ℝ) ^ ((p.d l - q.d l) * 2) * layerMeanSq V l
  have hsq : ((n : ℝ) ^ (p.d l - q.d l)) ^ (2 : ℕ) =
      (n : ℝ) ^ ((p.d l - q.d l) * 2) := by
    simpa only [Nat.cast_ofNat] using (Real.rpow_mul_natCast hn'.le (p.d l - q.d l) 2).symm
  rw [← hsq]
  apply layerMeanSq_rescale
  intro e he
  have hexp : p.d l - q.d l + (q.d l - q.a l) = p.d l - p.a l := by
    rw [ha]
    ring
  simp only [U, V, optimizerInput, he, hW, ← mul_assoc, ← Real.rpow_add hn', hexp]

/-- Width-order upper bounds and attainable nonzero gradient inputs [lemma:faithfulconditionsinit]. -/
theorem init_gradient_scales (hi : p.InitStable) : E.FaithfulAt p 0 ↔ p.InitFaithful := by
  let q : AbcdParam (H+1) := { p with
    c := fun l => p.outInit + 2 - p.a l
    d := fun l => p.a l + if l = Fin.last (H+1) then 0 else p.outInit }
  have hcast (i : Fin (H+1)) : i.castSucc ≠ Fin.last (H+1) :=
    fun h => i.isLt.ne (congrArg Fin.val h)
  have hqf : q.InitFaithful := by
    exact ⟨fun i => by simp [q, hcast i, AbcdParam.outInit],
      by simp [q]⟩
  have hr (l : Layer H) : 1 ≤ q.radius l := by
    change 1 ≤ p.outInit + 2 - p.a l + p.a l - (if l.val = 0 then 0 else 1)
    split <;> linarith [hi.2]
  have hr' : 1 ≤ q.r := (Finset.le_inf'_iff _ _).2 (fun i _ => hr i.castSucc)
  have hqb : q.TrainBounds := by
    refine ⟨fun l => (by norm_num : (0 : ℝ) ≤ 1).trans (hr l), ?_, ?_⟩
    · change 1 ≤ p.outInit + q.r
      linarith [hi.2]
    · change p.b (Fin.last (H+1)) ≤ p.outInit + 2 - p.a (Fin.last (H+1))
      unfold AbcdParam.outInit
      linarith
  have hT (S : Schedule B) (l : Layer H) : BoundedScale (E.gradSize q S 0 l) :=
    E.bounded_optimizer_inputs q hi hqf hqb S 0 l
  obtain ⟨a, j, hj⟩ := E.nonzero
  obtain ⟨ε, hε, hL⟩ := E.attainable_optimizer_inputs q hi hqf hqb 0 a ⟨j, hj⟩
  let S₀ := singleProbe a (ε / 2)
  have hqL (l : Layer H) : Lower (E.gradSize q S₀ 0 l) :=
    hL _ (half_pos hε) (half_lt_self hε) 0 le_rfl l
  have hscale (S : Schedule B) (l : Layer H) :
      ∀ᶠ n : ℕ in atTop, ∀ z,
        E.gradSize p S 0 l n z = (n : ℝ) ^ ((p.d l - q.d l) * 2) * E.gradSize q S 0 l n z :=
    (eventually_gt_atTop (0 : ℕ)).mono fun _ hn z => E.gradSize_zero_rescale p q rfl rfl S l hn z
  have hfaith : p.InitFaithful ↔ ∀ l, p.d l = q.d l := by
    constructor
    · intro h l
      refine Fin.lastCases (motive := fun l => p.d l = q.d l) ?_ (fun i => ?_) l
      · exact h.2.trans hqf.2.symm
      · exact (h.1 i).trans (hqf.1 i).symm
    · intro h
      exact ⟨fun i => (h i.castSucc).trans (hqf.1 i), (h _).trans hqf.2⟩
  constructor
  · intro h
    apply hfaith.mpr
    intro l
    rcases lt_trichotomy (p.d l) (q.d l) with hlt | heq | hgt
    · exfalso
      obtain ⟨S, _, hS⟩ := h.2
      have hback : ∀ᶠ n : ℕ in atTop, ∀ z, E.gradSize q S 0 l n z =
          (n : ℝ) ^ ((q.d l - p.d l) * 2) * E.gradSize p S 0 l n z := by
        filter_upwards [hscale S l, eventually_gt_atTop (0 : ℕ)] with n hn hpos z
        have hpos' : (0 : ℝ) < n := by exact_mod_cast hpos
        rw [hn z, ← mul_assoc, ← Real.rpow_add hpos',
          show (q.d l - p.d l) * 2 + (p.d l - q.d l) * 2 = 0 by ring,
          Real.rpow_zero, one_mul]
      exact not_boundedScale_of_growth (by linarith) (E.measurable_gradSize_zero p S l)
        (hS 0 le_rfl l) hback (hT S l)
    · exact heq
    · exfalso
      exact not_boundedScale_of_growth (by linarith) (E.measurable_gradSize_zero q S₀ l)
        (hqL l) (hscale S₀ l) (h.1 S₀ 0 le_rfl l)
  · intro h
    have heq (S : Schedule B) (l : Layer H) :
        ∀ᶠ n : ℕ in atTop, ∀ z, E.gradSize p S 0 l n z = E.gradSize q S 0 l n z := by
      filter_upwards [hscale S l] with n hn z
      rw [hn z, hfaith.mp h l, sub_self, zero_mul, Real.rpow_zero, one_mul]
    refine ⟨?_, S₀, half_pos hε, ?_⟩
    · intro S t ht l
      have : t = 0 := Nat.eq_zero_of_le_zero ht
      subst t
      exact Programs.Tight.mono ((heq S l).mono fun n hn z => le_of_eq (congrArg abs (hn z))) (hT S l)
    · intro t ht l
      have : t = 0 := Nat.eq_zero_of_le_zero ht
      subst t
      obtain ⟨c, hc, h⟩ := hqL l
      refine ⟨c, hc, h.mono fun z hz => ?_⟩
      filter_upwards [hz, heq S₀ l] with n hn hEq
      exact (hEq (z n)).symm ▸ hn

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

/-- Take the width limit at fixed rate before extracting a large-rate coefficient. -/
private def ProbeMoment (X : ℝ → Observable H d) (s c : ℝ) : Prop :=
  ∃ m : ℝ → ℝ, (∀ η, 0 < η → Vanishes (fun n z => X η n z - m η)) ∧
    Tendsto (fun η => m η / η ^ s) atTop (𝓝 c)

/-- Each subsequent activation acts on the power inherited from an active hidden layer. -/
private def probePower (δ : ℝ) (l : Fin (H+1)) : ℝ :=
  ∑ j : Fin (H+1), if j ≤ l ∧ p.radius j.castSucc = 0 then δ ^ (l.val + 1 - j.val) else 0

/-- The masked column is tested against its initial activation or its initial upstream derivative. -/
private def probePair (a : Fin B) (l : Fin (H+1)) (back : Bool) (g : ℝ → ℝ) (η : ℝ) :
    Observable H d := fun n z =>
  let W := initial p z
  let y := E.feature true l (E.weights p (singleProbe a η) 1 z)
  let x := E.feature true l W
  let D := if l = Fin.last H then fun i => z.1 i (Fin.last d)
    else fun i => (n : ℝ) ^ p.outInit * upstream E.φ E.data W (H-l.val) a i
  (∑ i, if back then D i * (y i a - x i a) else g (x i a) * y i a) / n

/-- The two induction coefficients needed by the next square matrix. -/
private def ProbeOverlap (δ : ℝ) (a : Fin B) (l : Fin (H+1)) : Prop :=
  ∀ back : Bool, ∃ c, 0 < c ∧ ProbeMoment (E.probePair p a l back id) (probePower p δ l) c

/-- The incoming pair law is empirical counting measure at the input and a ket law at square layers. -/
private structure ProbeBar where
  μ : Measure (ℝ × ℝ)
  q : ℝ → ℝ
  sign : ∀ x, SignType.sign (q x) = SignType.sign x
  aligned : ∀ᵐ xy ∂μ, 0 ≤ xy.1 * xy.2
  pair_integrable : Integrable (fun xy => xy.1 * xy.2) μ
  pairing : 0 < ∫ xy, xy.1 * xy.2 ∂μ
  integrable : ∀ s : ℝ, Integrable (fun xy => q (s * xy.1) * xy.2) μ
  continuous : Continuous (fun s : ℝ => ∫ xy, q (s * xy.1) * xy.2 ∂μ)

private def ProbeBar.eval (A : ProbeBar) (s : ℝ) : ℝ := ∫ xy, A.q (s * xy.1) * xy.2 ∂A.μ

/-- Aligned pairs of either sign contribute strictly on their overlap [lem:Qupdate_sign]. -/
private theorem ProbeBar.eval_sign (A : ProbeBar) (s : ℝ) :
    (0 < s → 0 < A.eval s) ∧ (s ≤ 0 → A.eval s ≤ 0) := by
  have hsign (xy : ℝ × ℝ) : SignType.sign (A.q (s * xy.1) * xy.2) =
      SignType.sign (s * (xy.1 * xy.2)) := by
    rw [sign_mul, A.sign, ← sign_mul, mul_assoc]
  constructor
  · intro hs
    have hge : ∀ᵐ xy ∂A.μ, 0 ≤ A.q (s * xy.1) * xy.2 := by
      filter_upwards [A.aligned] with xy hxy
      rw [← sign_nonneg_iff, hsign, sign_nonneg_iff]
      exact mul_nonneg hs.le hxy
    apply (integral_pos_iff_support_of_nonneg_ae hge (A.integrable s)).2
    have hm := (integral_pos_iff_support_of_nonneg_ae A.aligned A.pair_integrable).mp A.pairing
    refine hm.trans_le (measure_mono fun xy hxy => ?_)
    change A.q (s * xy.1) * xy.2 ≠ 0
    rw [← sign_ne_zero, hsign, sign_ne_zero]
    exact mul_ne_zero hs.ne' hxy
  · intro hs
    apply integral_nonpos_of_ae
    filter_upwards [A.aligned] with xy hxy
    rw [← sign_nonpos_iff, hsign, sign_nonpos_iff]
    exact mul_nonpos_of_nonpos_of_nonneg hs hxy

/-- An active layer applies its bar response; an inactive layer retains the transpose correction. -/
private inductive ProbeDrive where
  | active (bar : ProbeBar)
  | inactive (b c k : ℝ) (hk : 0 < k)

private def ProbeDrive.eval (A : ProbeDrive) (h w d₀ : ℝ) : ℝ :=
  match A with
  | .active bar => bar.eval d₀
  | .inactive b c k _ => b * h + c * w + k * d₀

/-- The Gaussian coordinates are the initial forward row, an independent hat innovation and the upstream row. -/
private structure ProbeRow where
  σ : ℝ
  τ : ℝ
  σpos : 0 < σ
  τpos : 0 < τ
  drive : ProbeDrive

private def ProbeRow.pre (R : ProbeRow) (φ : ℝ → ℝ) (v : ℝ) (w : Rows 3) : ℝ :=
  R.drive.eval (R.σ * w 0) (w 1) (deriv φ (R.σ * w 0) * (v * |w 2|))

private def ProbeRow.value (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post : Bool)
    (v : ℝ) (w : Rows 3) : ℝ :=
  let h := R.pre φ v w
  if post then (max h 0) ^ δ else h

/-- Homogeneity turns one uniform asymptote estimate into a global bounded activation error. -/
private theorem probe_activation_error (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∃ C : ℝ, ∀ x : ℝ, |E.φ x - (max x 0) ^ δ| ≤ C := by
  obtain ⟨b, hb, h⟩ := hδ.2 1 one_pos
  let t := b / 2
  have ht : 0 < t := half_pos hb
  have hpow := Real.rpow_pos_of_pos ht δ
  refine ⟨1 / t ^ δ, fun x => (le_div_iff₀ hpow).2 ?_⟩
  have hmax : max (t*x) 0 = t * max x 0 := by
    rcases le_total 0 x with hx | hx
    · rw [max_eq_left hx, max_eq_left (mul_nonneg ht.le hx)]
    · rw [max_eq_right hx, max_eq_right (mul_nonpos_of_nonneg_of_nonpos ht.le hx), mul_zero]
  have he : t*x/t = x := by field_simp [ht.ne'] <;> ring
  have herr := h t ht (half_lt_self hb) (t*x)
  rw [he, hmax, Real.mul_rpow ht.le (le_max_right _ _), ← mul_sub, abs_mul, abs_of_pos hpow] at herr
  exact (mul_comm _ _).trans_le herr.le

/-- The uniform asymptote forces a strictly positive derivative somewhere on the positive half-line. -/
private theorem probe_deriv_pos (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∃ h, 0 < h ∧ 0 < deriv E.φ h := by
  obtain ⟨C, hC⟩ := E.probe_activation_error δ hδ
  obtain ⟨x, hx, hx'⟩ := (((tendsto_rpow_atTop hδ.1).eventually_gt_atTop
    (C + E.φ 0)).and (eventually_gt_atTop (0 : ℝ))).exists
  have herr := (abs_le.mp (hC x)).1
  rw [max_eq_left hx'.le] at herr
  have hinc : E.φ 0 < E.φ x := by linarith
  obtain ⟨u, hu, hd⟩ := exists_deriv_eq_slope E.φ hx' E.activation.diff.continuous.continuousOn
    E.activation.diff.differentiableOn
  refine ⟨u, hu.1, ?_⟩
  rw [hd, sub_zero]
  exact div_pos (sub_pos.mpr hinc) hx'

/-- Fold the upstream normal at zero, keeping the two forward hat coordinates fixed. -/
private theorem probe_row_separates (R : ProbeRow) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    (∀ w, R.value E.φ δ true (-1) w ≤ R.value E.φ δ true 1 w) ∧
    ∃ w : Rows 3, 0 < R.σ * w 0 ∧ 0 < |w 2| ∧
      0 < R.pre E.φ 1 w ∧ R.pre E.φ (-1) w ≤ 0 := by
  obtain ⟨h, hh, hd⟩ := E.probe_deriv_pos δ hδ
  have hscale : R.σ * (h / R.σ) = h := by field_simp [R.σpos.ne'] <;> ring
  constructor
  · intro w
    apply Real.rpow_le_rpow (le_max_right _ _) _ hδ.1.le
    have hg := (E.activation.nonneg (R.σ * w 0)).2
    cases hA : R.drive with
    | active bar =>
      have hn : R.pre E.φ (-1) w ≤ 0 := by
        simp only [ProbeRow.pre, hA, ProbeDrive.eval, neg_one_mul]
        exact (bar.eval_sign _).2 (mul_nonpos_of_nonneg_of_nonpos hg (neg_nonpos.mpr (abs_nonneg _)))
      rw [max_eq_right hn]
      exact le_max_right _ _
    | inactive b c k hk =>
      apply max_le_max_right
      simp only [ProbeRow.pre, hA, ProbeDrive.eval, neg_one_mul, one_mul]
      exact add_le_add_left (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (neg_le_self (abs_nonneg _)) hg) hk.le) _
  · cases hA : R.drive with
    | active bar =>
      let w : Rows 3 := ![h / R.σ, 0, 1]
      have he (v : ℝ) : R.pre E.φ v w = bar.eval (deriv E.φ h * v) := by
        change R.drive.eval (R.σ * (h / R.σ)) 0 (deriv E.φ (R.σ * (h / R.σ)) * (v * |(1:ℝ)|)) = _
        simp only [hscale, hA, ProbeDrive.eval, abs_one, mul_one]
      have hw₀ : 0 < R.σ * w 0 := hscale.symm ▸ hh
      have hw₂ : 0 < |w 2| := abs_pos.mpr (show (1 : ℝ) ≠ 0 from one_ne_zero)
      refine ⟨w, hw₀, hw₂, ?_, ?_⟩
      · rw [he, mul_one]
        exact (bar.eval_sign _).1 hd
      · rw [he, mul_neg_one]
        exact (bar.eval_sign _).2 (neg_nonpos.mpr hd.le)
    | inactive b c k hk =>
      let v := (|b*h| + 1) / (k * deriv E.φ h)
      have hkd := mul_pos hk hd
      have hv : 0 < v := div_pos (by positivity) hkd
      have heq : k * deriv E.φ h * v = |b*h| + 1 := by
        dsimp [v]
        field_simp [hk.ne', hd.ne'] <;> ring
      let w : Rows 3 := ![h / R.σ, 0, v]
      have he (s : ℝ) : R.pre E.φ s w = b*h + k * (deriv E.φ h * (s*v)) := by
        change R.drive.eval (R.σ * (h / R.σ)) 0 (deriv E.φ (R.σ * (h / R.σ)) * (s * |v|)) = _
        simp only [hscale, hA, ProbeDrive.eval, abs_of_pos hv, mul_zero, add_zero]
      refine ⟨w, hscale.symm ▸ hh, (abs_pos.mpr hv.ne'), ?_, ?_⟩
      · rw [he, one_mul, ← mul_assoc, heq]
        linarith [neg_abs_le (b*h)]
      · rw [he, neg_one_mul, mul_neg, mul_neg, ← mul_assoc, heq]
        linarith [le_abs_self (b*h)]

/-- Each half of the folded row is continuous even for a singular forward hat covariance. -/
private theorem probe_value_continuous (R : ProbeRow) {δ : ℝ} (hδ : 0 < δ) (post : Bool) (v : ℝ) :
    Continuous (R.value E.φ δ post v) := by
  obtain ⟨_, _, hpl⟩ := E.activation.derivative
  have hd : Continuous (deriv E.φ) :=
    hpl.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => x) by fun_prop)
  have hpre : Continuous (R.pre E.φ v) := by
    cases hA : R.drive with
    | active bar =>
      simp only [ProbeRow.pre, hA, ProbeDrive.eval]
      exact bar.continuous.comp (by fun_prop)
    | inactive b c k hk =>
      simp only [ProbeRow.pre, hA, ProbeDrive.eval]
      fun_prop
  cases post
  · exact hpre
  · change Continuous (fun w => (max (R.pre E.φ v w) 0) ^ δ)
    fun_prop (disch := positivity)

/-- Folded moments distinguish the sign-changing upstream probe from the two nonnegative forward halves. -/
private def ProbeRow.pairTest (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (back : Bool)
    (g : ℝ → ℝ) (w : Rows 3) : ℝ :=
  let y := R.value φ δ true 1 w
  let y' := R.value φ δ true (-1) w
  if back then R.τ * |w 2| * (y - y') / 2 else g (φ (R.σ * w 0)) * (y + y') / 2

private def ProbeRow.squareTest (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post : Bool) (w : Rows 3) : ℝ :=
  (R.value φ δ post 1 w ^ 2 + R.value φ δ post (-1) w ^ 2) / 2

/-- One-layer disintegration of the normalized first-step empirical moments on the given width law. -/
private theorem probe_row_transition (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (l : Fin (H+1)) (hl : ∃ j ≤ l, p.radius j.castSucc = 0)
    (prev : ∀ k : Fin (H+1), k.val + 1 = l.val → (∃ j ≤ k, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a k) :
    ∃ R : ProbeRow, (R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
        match R.drive with
        | .active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
        | .inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      (∀ (back : Bool) (g : ℝ → ℝ), Blocks.PLx (fun u : Rows 1 => g (u 0)) →
        let G := R.pairTest E.φ δ back g
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (E.probePair p a l back g) (probePower p δ l) (∫ w, G w ∂Programs.stdPi 3)) ∧
      (∀ post : Bool, ∃ other : ℝ, 0 ≤ other ∧
        let G := R.squareTest E.φ δ post
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (fun η => E.featureSize p post (singleProbe a η) 1 l)
            (2 * (if post then probePower p δ l else probePower p δ l / δ))
            (other + (∫ w, G w ∂Programs.stdPi 3) / B)) := by
  -- At fixed η unroll the one-step outer program, with the sample mask in optimizerInput.
  -- Normalize its kets before taking η to infinity. After division by η^(eδ), the activation
  -- error from probe_activation_error is at most C/η^(eδ), uniformly in the row. Gaussian
  -- polynomial envelopes give moment convergence. The unselected column squares contribute other.
  -- At an active square the drive is E[-Q(-d X)Y]; the forward part of prev gives E[XY]>0.
  -- The first matrix uses the signed finite input sum. An untouched prefix uses Y=X.
  -- At an inactive square the hat has form b h+c w; its dot coefficient is proportional to
  -- E[D_prev Y]/E[d²], strictly positive by prev (E[D_prev X]=0). Fold the independent normal.
  sorry

/-- Continuous folded tests are strictly positive in expectation when they separate at one row. -/
private theorem probe_pair_pos (R : ProbeRow) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (back : Bool) (g : ℝ → ℝ) (hc : Continuous g) (hg : ∀ x, 0 ≤ x → 0 ≤ g x)
    (hg' : ∀ x, 0 < x → 0 < g x) (hi : Integrable (R.pairTest E.φ δ back g) (Programs.stdPi 3)) :
    0 < ∫ w, R.pairTest E.φ δ back g w ∂Programs.stdPi 3 := by
  obtain ⟨hle, w, hh, hv, hp, hn⟩ := E.probe_row_separates R δ hδ
  have hplus : 0 < R.value E.φ δ true 1 w :=
    Real.rpow_pos_of_pos (hp.trans_le (le_max_left _ _)) _
  have hminus : R.value E.φ δ true (-1) w = 0 := by
    simp [ProbeRow.value, max_eq_right hn, Real.zero_rpow hδ.1.ne']
  have hcont := E.probe_value_continuous R hδ.1 true
  have hφ := E.activation.diff.continuous
  haveI := Programs.isOpenPosMeasure_stdPi 3
  refine integral_pos_of_integrable_nonneg_nonzero (x := w) ?_ hi ?_ ?_
  · cases back
    · exact ((hc.comp (hφ.comp (continuous_const.mul (continuous_apply (0 : Fin 3))))).mul
        ((hcont 1).add (hcont (-1)))).div_const 2
    · exact ((continuous_const.mul (continuous_apply (2 : Fin 3)).abs).mul
        ((hcont 1).sub (hcont (-1)))).div_const 2
  · intro u
    cases back
    · exact div_nonneg (mul_nonneg (hg _ (E.activation.nonneg _).1)
        (add_nonneg (Real.rpow_nonneg (le_max_right _ _) _) (Real.rpow_nonneg (le_max_right _ _) _))) (by norm_num)
    · exact div_nonneg (mul_nonneg (mul_nonneg R.τpos.le (abs_nonneg _)) (sub_nonneg.mpr (hle u))) (by norm_num)
  · cases back
    · change g (E.φ (R.σ * w 0)) * (_ + _) / 2 ≠ 0
      rw [hminus, add_zero]
      exact (div_pos (mul_pos (hg' _ (E.activation.positive _ hh)) hplus) (by norm_num)).ne'
    · change R.τ * |w 2| * (_ - _) / 2 ≠ 0
      rw [hminus, sub_zero]
      exact (div_pos (mul_pos (mul_pos R.τpos hv) hplus) (by norm_num)).ne'

/-- Both masked pairings propagate past every active or inactive successor. -/
private theorem probe_overlap_prefix (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∀ l : Fin (H+1), (∃ j ≤ l, p.radius j.castSucc = 0) → E.ProbeOverlap p δ a l := by
  suffices ∀ k, ∀ l : Fin (H+1), l.val = k → (∃ j ≤ l, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a l from fun l => this l.val l rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro l hl hactive
    obtain ⟨R, _, hpair, _⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l hactive
      (fun i hprev => ih i.val (by omega) i rfl)
    intro back
    obtain ⟨hint, hm⟩ := hpair back id (Blocks.PLx.coord 0)
    exact ⟨_, E.probe_pair_pos R δ hδ back id continuous_id (fun _ h => h) (fun _ h => h) hint, hm⟩

/-- A one-example first step has arbitrarily large limiting energy after the first active layer [TP4b:3165–3231]. -/
theorem large_step_energy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) (post : Bool) :
    ∀ a : Fin B, (∃ i, E.data a i ≠ 0) → ∃ v : ℝ → ℝ, Tendsto v atTop atTop ∧
      ∀ η : ℝ, 0 < η →
        Vanishes (fun n z => E.featureSize p post (singleProbe a η) 1 l n z - v η) := by
  intro a ha
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨R, _, _, henergy⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l ⟨j, hj, hr⟩
    (fun k _ => E.probe_overlap_prefix p hi hg hb a ha δ hδ k)
  obtain ⟨other, hother, hint, v, hwidth, hrate⟩ := henergy post
  obtain ⟨_, w, _, _, hp, _⟩ := E.probe_row_separates R δ hδ
  have hval : 0 < R.value E.φ δ post 1 w := by
    cases post
    · exact hp
    · exact Real.rpow_pos_of_pos (hp.trans_le (le_max_left _ _)) _
  haveI := Programs.isOpenPosMeasure_stdPi 3
  have hsq : 0 < ∫ u, R.squareTest E.φ δ post u ∂Programs.stdPi 3 := by
    refine integral_pos_of_integrable_nonneg_nonzero (x := w) ?_ hint ?_ ?_
    · have hcont := E.probe_value_continuous R hδ.1 post
      exact (((hcont 1).pow 2).add ((hcont (-1)).pow 2)).div_const 2
    · exact fun u => div_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by norm_num)
    · exact (div_pos (add_pos_of_pos_of_nonneg (sq_pos_of_pos hval) (sq_nonneg _)) (by norm_num)).ne'
  have hB : (0 : ℝ) < B := by exact_mod_cast Fin.pos a
  have hc := add_pos_of_nonneg_of_pos hother (div_pos hsq hB)
  have hδpos := hδ.1
  have hs : 0 < probePower p δ l := by
    unfold probePower
    apply Finset.sum_pos'
    · intro i _
      split <;> positivity
    · refine ⟨j, Finset.mem_univ _, ?_⟩
      rw [if_pos ⟨hj, hr⟩]
      exact pow_pos hδpos _
  let s := 2 * (if post then probePower p δ l else probePower p δ l / δ)
  have hsp : 0 < s := by
    dsimp [s]
    split <;> positivity
  refine ⟨v, ((tendsto_rpow_atTop hsp).atTop_mul_pos hc hrate).congr' ?_, hwidth⟩
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
  change η ^ s * (v η / η ^ s) = v η
  field_simp [(Real.rpow_pos_of_pos hη s).ne'] <;> ring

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
          exact add_le_add (Finset.sum_le_sum fun b _ => Finset.single_le_sum
            (f := fun c => g b c ^ 2) (fun c _ => sq_nonneg (g b c)) (Finset.mem_univ b)) le_rfl
    linarith only [hB, htrace_lower, htrace_upper]

def activeOperator (t : ℕ) (χ : Fin (t+1) → Rows B) : Rows B :=
  fun a => ∑ l : Layer H,
    if (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
        (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1) then
      NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q t χ (0,a) l else 0

/-- Evaluate the saturated tangent contractions on the original, finite initialization. -/
private def empiricalActiveOperator (S : Schedule B) (t : ℕ) (χ : Fin (t+1) → Rows B)
    {n : ℕ} (z : Draw H d n) : Rows B := fun a => ∑ l : Layer H,
  if (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
      (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1) then
    NT.contraction E.φ E.data (E.routine S) 1 t χ ((0 : Fin 1), a) l z else 0

/-- The frozen empirical operator is uniformly accurate on a slowly growing cube of error histories. -/
private theorem frozen_contraction_cube (S : Schedule B) (t : ℕ) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ χ : Fin (t+1) → Rows B, ‖χ‖ ≤ (n : ℝ) ^ ε →
        ‖E.activeOperator p t χ - E.empiricalActiveOperator p S t χ (z n)‖ ≤ (n : ℝ) ^ (-ε) := by
  -- Couple the fixed tangent fields to iid ket rows at the P74 vector rate. On a polynomial
  -- mesh bound centered outer averages by high even moments, retaining diagonal collisions.
  -- Interpolate by the PL response bound and take ε small after fixing the moment degree and mesh.
  sorry

private def prescribed (η : ℝ) (χ : ℕ → Rows B) : Schedule B :=
  ⟨η, fun t _ => χ t, fun _ _ => Blocks.PLx.const _⟩

/-- Looking back in a weight history recovers the state at the indicated time. -/
private theorem history_entry (S : Schedule B) {n : ℕ} (z : Draw H d n) (t : ℕ)
    (u : Fin (t+1)) :
    history p E.φ E.data (E.routine S) 0 (plain H d) z t u = E.weights p S u.val z := by
  induction t with
  | zero =>
    obtain rfl := Subsingleton.elim u (0 : Fin 1)
    rfl
  | succ t ih =>
    refine Fin.lastCases ?_ (fun v => ?_) u
    · rfl
    · simpa only [history, Fin.snoc_castSucc, Fin.coe_castSucc] using ih v

/-- Replaying the realized error sequence reproduces every finite logit on the same draw. -/
private theorem f_prescribed (S : Schedule B) {n : ℕ} (z : Draw H d n) (t : ℕ) :
    E.f p (prescribed S.η (fun s => S.error s (E.f p S s z))) t z = E.f p S t z := by
  let T := prescribed S.η (fun s => S.error s (E.f p S s z))
  let past := history p E.φ E.data (E.routine S) 0 (plain H d) z
  have hraw (s : ℕ) (e : Edge H d n) :
      rawUpdate p E.φ E.data (E.routine T) s (past s) e =
        rawUpdate p E.φ E.data (E.routine S) s (past s) e := by
    change E.Q e.layer s _ = E.Q e.layer s _
    congr 1
    funext u
    have he : past s u = E.weights p S u.val z := E.history_entry p S z s u
    simp only [optimizerInput, he, routine, T, prescribed, f]
  have hh (s : ℕ) : history p E.φ E.data (E.routine T) 0 (plain H d) z s = past s := by
    induction s with
    | zero => rfl
    | succ s ih =>
      change Fin.snoc _ _ = Fin.snoc (past s) _
      rw [ih]
      congr 1
      funext e
      rw [hraw s e]
  change logits E.φ E.data (history p E.φ E.data (E.routine T) 0 (plain H d) z t (Fin.last t)) =
    logits E.φ E.data (past t (Fin.last t))
  rw [hh]

/-- Uniform finite Taylor transport on a cube of prescribed errors, including its next feedback read. -/
private theorem prescribed_tangent_cube (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) (b : ℝ) (hb' : 0 < b) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ χ : ℕ → Rows B,
      (∀ s < t, ‖χ s‖ ≤ (n : ℝ) ^ ε) →
        let T := prescribed S.η χ
        ‖S.error t (E.f p T t (z n))‖ ≤ (n : ℝ) ^ b ∧
          (‖χ t‖ ≤ (n : ℝ) ^ ε →
            ‖E.f p T (t+1) (z n) - E.f p T t (z n) +
              S.η • E.empiricalActiveOperator p S t (fun u => χ u.val) (z n)‖ ≤ (n : ℝ) ^ (-ε)) := by
  -- The conditional Gaussian initial logit is subpolynomial. Unroll the finite Taylor remainder
  -- with χ as scalar parameters. Discarded terms carry a hidden radius or strict output-gain loss.
  -- Saturating a hidden gain forces b_out<c_out, so its normalized upstream freezes as well.
  -- Bound row moments on the cube and choose ε after b, the smallest loss and the PL degrees.
  sorry

/-- The Taylor estimate transfers to feedback one causal prefix at a time. -/
private theorem finite_tangent_transport (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    let χ := fun {n : ℕ} (z : Draw H d n) (u : Fin (t+1)) => S.error u.val (E.f p S u.val z)
    (∀ ε : ℝ, 0 < ε → ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ‖χ (z n)‖ ≤ (n : ℝ) ^ ε) ∧
      Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
        S.η • E.empiricalActiveOperator p S t (χ z) z‖) := by
  let χ {n : ℕ} (z : Draw H d n) (s : ℕ) := S.error s (E.f p S s z)
  have hsignal (s : ℕ) (b : ℝ) (hb' : 0 < b) :
      ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ‖χ (z n) s‖ ≤ (n : ℝ) ^ b := by
    induction s using Nat.strong_induction_on generalizing b with
    | _ s ih =>
      obtain ⟨ε, hε, hcube⟩ := E.prescribed_tangent_cube p hi hg hb hr S s b hb'
      have hprev := ae_all_iff.2 (fun u : Fin s => ih u.val u.isLt ε hε)
      filter_upwards [hprev, hcube] with z hprev' hC
      filter_upwards [Filter.eventually_all.2 hprev', hC] with n hn h
      have hread := (h (χ (z n)) (fun i hi' => hn ⟨i, hi'⟩)).1
      simpa only [χ, E.f_prescribed p S] using hread
  have hall (ε : ℝ) (hε : 0 < ε) := ae_all_iff.2
    (fun u : Fin (t+1) => hsignal u.val ε hε)
  constructor
  · intro ε hε
    filter_upwards [hall ε hε] with z hz
    filter_upwards [Filter.eventually_all.2 hz] with n hn
    exact (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) ε)).2 hn
  · obtain ⟨ε, hε, hcube⟩ := E.prescribed_tangent_cube p hi hg hb hr S t 1 one_pos
    have hrate : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
      (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
    unfold Vanishes
    filter_upwards [hall ε hε, hcube] with z hz hC
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hrate
    · exact Filter.Eventually.of_forall fun _ => norm_nonneg _
    · filter_upwards [Filter.eventually_all.2 hz, hC] with n hn h
      have he := (h (χ (z n)) (fun s hs => hn ⟨s, Nat.lt_succ_of_lt hs⟩)).2 (hn (Fin.last t))
      simpa only [χ, E.f_prescribed p S] using he

/-- Only saturated output-gain inequalities contribute to the frozen tangent sum [eq:delflimit]. -/
theorem active_operator_update (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • E.activeOperator p t (fun u => S.error u.val (E.f p S u.val z))‖) := by
  let χ {n : ℕ} (z : Draw H d n) (u : Fin (t+1)) := S.error u.val (E.f p S u.val z)
  obtain ⟨ε, hε, hcube⟩ := E.frozen_contraction_cube p S t
  obtain ⟨henv, htransport⟩ := E.finite_tangent_transport p hi hg hb hr S t
  have hrate : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
  unfold Vanishes at htransport ⊢
  filter_upwards [henv ε hε, hcube, htransport] with z hχ hC hT
  let K (n : ℕ) := E.activeOperator p t (χ (z n))
  let C (n : ℕ) := E.empiricalActiveOperator p S t (χ (z n)) (z n)
  have hnorm : Tendsto (fun n => ‖K n - C n‖) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hrate
    · exact Filter.Eventually.of_forall fun n => norm_nonneg _
    · filter_upwards [hχ, hC] with n hn h
      exact h _ hn
  have hD : Tendsto (fun n => K n - C n) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hnorm
  have hF : Tendsto (fun n => E.f p S (t+1) (z n) - E.f p S t (z n) + S.η • C n)
      atTop (𝓝 0) := tendsto_zero_iff_norm_tendsto_zero.mpr hT
  apply tendsto_zero_iff_norm_tendsto_zero.mp
  have hsum := hF.add (hD.const_smul S.η)
  simp only [smul_zero, add_zero] at hsum
  refine hsum.congr fun n => ?_
  change _ + S.η • C n + S.η • (K n - C n) = _ + S.η • K n
  rw [smul_sub]
  abel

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

/-- The masked downhill readout response includes the optimizer used by the execution. -/
private def readoutResponse (x : ℝ) : ℝ := -E.Q (Fin.last (H+1)) 0 (fun _ => -x)

/-- On a masked example the output step splits exactly into two empirical pairings. -/
private theorem probe_output_split (hg : p.InitFaithful) (ho : p.outInit = 1) (a : Fin B)
    (η : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a =
      E.probePair p a (Fin.last H) true id η n z +
        (η * (n : ℝ) ^ (-p.radius (Fin.last (H+1)))) *
          E.probePair p a (Fin.last H) false E.readoutResponse η n z := by
  let o := Fin.last (H+1)
  let S := singleProbe a η
  let W := initial p z
  let W' := E.weights p S 1 z
  let x (i : Fin n) := E.feature true (Fin.last H) W i a
  let y (i : Fin n) := E.feature true (Fin.last H) W' i a
  let D (i : Fin n) := z.1 i (Fin.last d)
  let A := η * (n : ℝ) ^ (-p.radius o)
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hw (i : Fin n) : W (.output i) = (n : ℝ)⁻¹ * D i := by
    change (n : ℝ) ^ (-p.outInit) * D i = _
    rw [ho, Real.rpow_neg_one]
  have hQ (i : Fin n) :
      rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) =
        E.Q o 0 (fun _ => -x i) := by
    change E.Q o 0 _ = E.Q o 0 _
    congr 1
    funext u
    simp [optimizerInput, Edge.layer, hg.2, routine, S, singleProbe, ite_mul, jacobian, x, feature]
  have hexp : -(p.a o + p.c o) = -p.radius o + (-1) := by
    have hne : o.val ≠ 0 := Nat.succ_ne_zero H
    rw [AbcdParam.radius, if_neg hne]
    ring
  have hw' (i : Fin n) :
      W' (.output i) = (n : ℝ)⁻¹ * D i + A * (n : ℝ)⁻¹ * E.readoutResponse (x i) := by
    change (1-0) * W (.output i) -
      η * (n : ℝ) ^ (-(p.a o + p.c o)) *
        rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) / 1 = _
    rw [hw, hQ, hexp, Real.rpow_add hn', Real.rpow_neg_one]
    dsimp only [A, readoutResponse, o]
    ring
  have hf₁ : E.f p S 1 z a = ∑ i, W' (.output i) * y i := by
    simp only [f, logits, Ops.linear_apply, mul_one, y, feature, if_true, W'] <;> rfl
  have hf₀ : E.f p S 0 z a = ∑ i, W (.output i) * x i := by
    simp only [f, logits, Ops.linear_apply, mul_one, x, feature, if_true, W,
      weights, trained, history] <;> rfl
  rw [hf₁, hf₀]
  simp only [probePair, if_pos rfl, Bool.false_eq_true, if_false, if_true]
  change (∑ i, W' (.output i) * y i) - (∑ i, W (.output i) * x i) =
    (∑ i, D i * (y i - x i)) / n + A * ((∑ i, E.readoutResponse (x i) * y i) / n)
  rw [← Finset.sum_sub_distrib, Finset.sum_div, Finset.sum_div, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [hw', hw, div_eq_mul_inv, div_eq_mul_inv]
  ring

/-- A finite hidden prefix attains its minimum radius. -/
private theorem exists_zero_hidden_radius (hr : p.r = 0) :
    ∃ j : Fin (H+1), p.radius j.castSucc = 0 := by
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun i : Fin (H+1) => p.radius i.castSucc)
  exact ⟨j, hj.symm.trans hr⟩

/-- The one-step logit has a positive large-rate coefficient on a masked nonzero example. -/
theorem one_step_output_power (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) :
    ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
      (∀ η : ℝ, 0 < η → Vanishes (fun n z =>
        E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η)) ∧
      Tendsto (fun η => F η / η ^ (featurePower p δ +
        (if p.radius (Fin.last (H+1)) = 0 then 1 else 0))) atTop (𝓝 c) := by
  let o := Fin.last (H+1)
  let l := Fin.last H
  have ho : p.outInit = 1 := by
    rcases hn with hout | hout
    · have hne : o.val ≠ 0 := Nat.succ_ne_zero H
      change p.radius o = 0 at hout
      rw [AbcdParam.radius, if_neg hne] at hout
      have hlo : 1 ≤ p.outInit := by simpa only [hr, add_zero] using hb.2.1
      change p.a o + p.b o = 1
      change 1 ≤ p.a o + p.b o at hlo
      have hbc : p.b o ≤ p.c o := hb.2.2
      linarith only [hlo, hout, hbc]
    · simpa only [hr, add_zero] using hout
  obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hr
  obtain ⟨R, _, hpairs, _⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l
    ⟨j, Fin.le_last j, hj⟩ (fun k _ => E.probe_overlap_prefix p hi hg hb a ha δ hδ k)
  have hpow : probePower p δ l = featurePower p δ := by
    simp only [l, probePower, featurePower, Fin.le_last, true_and, Fin.val_last]
  have hq : Blocks.PLx (fun u : Rows 1 => E.readoutResponse (u 0)) := by
    have hneg : Blocks.PLx (fun u : Rows 1 => -u 0) := by
      simpa only [neg_one_mul] using (Blocks.PLx.coord (0 : Fin 1)).const_mul (-1)
    have h := Blocks.PLx.comp_pl (s := fun (_ : Fin 1) (u : Rows 1) => -u 0)
      (E.optimizer.regular o 0) (fun _ => hneg)
    simpa only [readoutResponse, neg_one_mul, o] using h.const_mul (-1)
  have hqpos {x : ℝ} (hx : 0 < x) : 0 < E.readoutResponse x :=
    neg_pos.mpr (sign_eq_neg_one_iff.mp ((E.optimizer.first o (-x)).trans (sign_neg (neg_lt_zero.mpr hx))))
  have hqzero : E.readoutResponse 0 = 0 := by
    have h := E.optimizer.first o 0
    rw [sign_zero, sign_eq_zero_iff] at h
    change -E.Q o 0 (fun _ => -(0 : ℝ)) = 0
    rw [neg_zero, h, neg_zero]
  have hcont : Continuous E.readoutResponse := by
    obtain ⟨_, _, hqcont⟩ := hq
    exact hqcont.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => x) by fun_prop)
  obtain ⟨hU, U, hUw, hUr⟩ := hpairs true id (Blocks.PLx.coord 0)
  obtain ⟨hV, V, hVw, hVr⟩ := hpairs false E.readoutResponse hq
  have hcu := E.probe_pair_pos R δ hδ true id continuous_id (fun _ h => h) (fun _ h => h) hU
  have hcv := E.probe_pair_pos R δ hδ false E.readoutResponse hcont
    (fun x hx => by
      rcases hx.eq_or_lt with rfl | h
      · exact hqzero.ge
      · exact (hqpos h).le) (fun _ hx => hqpos hx) hV
  rw [hpow] at hUr hVr
  let F (η : ℝ) := U η + (if p.radius o = 0 then η else 0) * V η
  have hwidth (η : ℝ) (hη : 0 < η) : Vanishes (fun _ z =>
      E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η) := by
    have hgN : Tendsto (fun n : ℕ => η * (n : ℝ) ^ (-p.radius o)) atTop
        (𝓝 (if p.radius o = 0 then η else 0)) := by
      by_cases hz : p.radius o = 0
      · simp only [hz, if_true, neg_zero, Real.rpow_zero, mul_one]
        exact tendsto_const_nhds
      · have hpos := lt_of_le_of_ne (hb.1 o) (Ne.symm hz)
        simpa only [if_neg hz, mul_zero] using
          ((tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop).const_mul η
    filter_upwards [tends_of_vanishes_sub (hUw η hη), tends_of_vanishes_sub (hVw η hη)]
      with z hu hv
    have hsum := hu.add (hgN.mul hv)
    have hlim : Tendsto (fun n => E.f p (singleProbe a η) 1 (z n) a -
          E.f p (singleProbe a η) 0 (z n) a) atTop (𝓝 (F η)) := by
      refine hsum.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn'
      exact (E.probe_output_split p hg ho a η hn' (z n)).symm
    simpa only [sub_self] using hlim.sub_const (F η)
  by_cases hz : p.radius (Fin.last (H+1)) = 0
  · refine ⟨F, _, hcv, hwidth, ?_⟩
    have hinv : Tendsto (fun η : ℝ => η⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
    have hlim := (hUr.mul hinv).add hVr
    simp only [mul_zero, zero_add] at hlim
    refine hlim.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    simp only [F, o, if_pos hz, Real.rpow_add_one hη.ne']
    field_simp [hη.ne', (Real.rpow_pos_of_pos hη (featurePower p δ)).ne'] <;> ring
  · refine ⟨F, _, hcu, hwidth, ?_⟩
    simpa only [F, o, if_neg hz, zero_mul, add_zero] using hUr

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
  have hmOut' : m.outInit = 1 := by
    simp only [sub_zero] at hmOut
    exact hmOut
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
    exact (tendsto_rpow_neg_atTop (by norm_num : 0 < (1/2 : ℝ))).comp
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
  have hprod : Tendsto (fun n : ℕ => (n : ℝ) ^ (q.outInit - m.outInit) *
      logits E.φ E.data (initial q (z.1 n)) a) atTop (𝓝 0) := by
    simpa only [zero_mul] using hscale.mul hnt
  have hzero : Tendsto (fun n => (A γ 0 (.logit a)).eval (z.1 n)) atTop (𝓝 0) := by
    refine hprod.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hμ : (A γ 0 (.logit a)).eval (z.1 n) = logits E.φ E.data (initial m (z.1 n)) a :=
      hA γ 0 (.logit a) n hn (z.1 n)
    rw [hμ, E.initial_logits_rescale m hm hq hn]
    rfl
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
      · have hp : 0 < p.radius l := lt_of_le_of_ne (hb.1 l) (Ne.symm hz)
        rw [if_neg hz]
        exact (tendsto_rpow_neg_atTop hp).comp tendsto_natCast_atTop_atTop
    let y : ℕ → Rows B := fun t a => (A γ₀ t (.logit a)).ket
    refine ⟨y, funext (E.mu_initial_ket_zero S hs A hA γ₀), ?_⟩
    have hcoord (t : ℕ) (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S t (z n) a) atTop (𝓝 (y t a)) := by
      have hread := Clip.adapted_readout E.φ E.data (E.routine S) hs 1 A hA t (.logit a)
        (fun n (z : (m : ℕ) → Draw H d m) => z n) hZ (fun n _ => γ n) γ₀
        (ae_of_all _ fun _ s _ => hγ s)
      filter_upwards [hread] with z hz
      refine hz.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hw := E.history_eq_mu_gains p hi hg ho.symm S hn (z n) t
      simp only [Clip.frozenStatistic, f, weights, trained, sub_self, γ, hw]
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
      exact (tendsto_rpow_neg_atTop (sub_pos.mpr ho)).comp tendsto_natCast_atTop_atTop
    have hcoord (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S 0 (z n) a) atTop (𝓝 0) := by
      filter_upwards [(A 0 0 (.logit a)).ae (fun n z => z n) hZ] with z hz
      have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit) *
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
  exact (not_le_of_gt hc) (ge_of_tendsto hzvan hzlow)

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
