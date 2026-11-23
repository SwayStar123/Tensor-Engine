import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.MeasurableSpace.Instances
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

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

/-- The only nonconstant scalar inputs are the baseline logits and nonpositive width powers. -/
private inductive TrainingScalar (B : ℕ) where
  | baseline (a : Fin B)
  | rate
  | power (e : ℝ) (he : 0 ≤ e)

private def TrainingScalar.value (η : ℝ) (n : ℕ) (b : Rows B) : TrainingScalar B → ℝ
  | .baseline a => b a
  | .rate => η
  | .power e _ => (n : ℝ) ^ (-e)

private def TrainingScalar.limit (η : ℝ) : TrainingScalar B → ℝ
  | .baseline _ => 0
  | .rate => η
  | .power e _ => if e = 0 then 1 else 0

/-- At zero baseline the scalar registers converge even along a varying rate sequence. -/
private theorem trainingScalar_tendsto {η : ℕ → ℝ} {η₀ : ℝ} (hη : Tendsto η atTop (𝓝 η₀))
    (q : TrainingScalar B) :
    Tendsto (fun n => q.value (η n) n 0) atTop (𝓝 (q.limit η₀)) := by
  cases q with
  | baseline a => exact tendsto_const_nhds
  | rate => exact hη
  | power e he =>
    by_cases hz : e = 0
    · subst e
      simpa [TrainingScalar.value, TrainingScalar.limit] using
        (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
    · simp only [TrainingScalar.value, TrainingScalar.limit, if_neg hz]
      exact (tendsto_rpow_neg_atTop (lt_of_le_of_ne he (Ne.symm hz))).comp tendsto_natCast_atTop_atTop

/-- At readout exponent at least one the baseline itself is a bounded power times a row average. -/
private def externalBaseline {n : ℕ} (z : Draw H d n) : Rows B :=
  if p.outInit < 1 then logits E.φ E.data (initial p z) else 0

private inductive TrainingTest (H B : ℕ) where
  | readoutStep (a : Fin B)
  | transport (a : Fin B)
  | displacement (post : Bool) (l : Fin (H+1))
  | gradient (l : Layer H)

private def trainingTest (S : Schedule B) (t : ℕ) (q : TrainingTest H B) : Observable H d :=
  fun n z =>
    let W := E.weights p S t z
    let W₀ := initial p z
    let x := fun (a : Fin B) (i : Fin n) => E.φ (preact E.φ E.data W H a i)
    let x₀ := fun (a : Fin B) (i : Fin n) => E.φ (preact E.φ E.data W₀ H a i)
    let o := Fin.last (H+1)
    match q with
    | .readoutStep a => (∑ i, ((n : ℝ) ^ (p.a o + p.c o) *
        (W (.output i) - W₀ (.output i))) * x a i) / n
    | .transport a => (∑ i, Edge.noise z (.output i) *
        ((n : ℝ) ^ p.r * (x a i - x₀ a i))) / n
    | .displacement post l => E.movement p post false S t l n z
    | .gradient l => E.gradSize p S t l n z

/-- The finite logit difference is the sum of two normalized empirical pairings [eq:delflimit]. -/
private theorem logit_change_eq (S : Schedule B) (t : ℕ) {n : ℕ} (hn : 0 < n)
    (z : Draw H d n) (a : Fin B) :
    E.f p S t z a - E.f p S 0 z a =
      (n : ℝ) ^ (-p.radius (Fin.last (H+1))) * E.trainingTest p S t (.readoutStep a) n z +
      (n : ℝ) ^ (1 - p.outInit - p.r) * E.trainingTest p S t (.transport a) n z := by
  let o := Fin.last (H+1)
  let W := E.weights p S t z
  let W₀ := initial p z
  let x := fun i => E.φ (preact E.φ E.data W H a i)
  let x₀ := fun i => E.φ (preact E.φ E.data W₀ H a i)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hne : o.val ≠ 0 := Nat.succ_ne_zero H
  have hstep : (n : ℝ) ^ (-p.radius o) * (n : ℝ) ^ (p.a o + p.c o) = n := by
    rw [← Real.rpow_add hn', show -p.radius o + (p.a o + p.c o) = 1 by
      rw [AbcdParam.radius, if_neg hne]
      ring, Real.rpow_one]
  have htrans : (n : ℝ) ^ (1 - p.outInit - p.r) * (n : ℝ) ^ p.r =
      (n : ℝ) * (n : ℝ) ^ (-p.outInit) := by
    calc
      _ = (n : ℝ) ^ (1 + -p.outInit) := by
        rw [← Real.rpow_add hn', show 1 - p.outInit - p.r + p.r = 1 + -p.outInit by ring]
      _ = _ := by rw [Real.rpow_add hn', Real.rpow_one]
  change logits E.φ E.data W a - logits E.φ E.data W₀ a = _
  unfold logits
  rw [Ops.linear_apply, Ops.linear_apply]
  erw [mul_one, mul_one]
  change _ = (n : ℝ) ^ (-p.radius o) *
      ((∑ i, ((n : ℝ) ^ (p.a o + p.c o) * (W (.output i) - W₀ (.output i))) * x i) / n) +
    (n : ℝ) ^ (1 - p.outInit - p.r) *
      ((∑ i, Edge.noise z (.output i) * ((n : ℝ) ^ p.r * (x i - x₀ i))) / n)
  rw [← Finset.sum_sub_distrib]
  simp only [Finset.sum_div, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hinit : W₀ (.output i) = (n : ℝ) ^ (-p.outInit) * Edge.noise z (.output i) := rfl
  have hs : (n : ℝ) ^ (-p.radius o) * (n : ℝ) ^ (p.a o + p.c o) / n = 1 := by
    rw [hstep, div_self hn'.ne']
  have ht : (n : ℝ) ^ (1 - p.outInit - p.r) * (n : ℝ) ^ p.r / n = (n : ℝ) ^ (-p.outInit) := by
    rw [htrans, mul_div_cancel_left₀ _ hn'.ne']
  calc
    _ = 1 * ((W (.output i) - W₀ (.output i)) * x i) +
        (n : ℝ) ^ (-p.outInit) * (Edge.noise z (.output i) * (x i - x₀ i)) := by
          rw [hinit]
          ring
    _ = _ := by
      conv_lhs => rw [← hs, ← ht]
      ring

private structure TrainingReadout (H d B : ℕ) where
  J : ℕ
  K : ℕ
  P : PrimitiveProgram H (d+1) J
  slot : Fin J → TrainingScalar B
  coord : Fin (K+K)

private def TrainingReadout.inputs (A : TrainingReadout H d B) (η : ℝ) (n : ℕ) (b : Rows B) :
    Rows A.J := fun j => (A.slot j).value η n b

private def TrainingReadout.center (A : TrainingReadout H d B) (η : ℝ) : Rows A.J :=
  fun j => (A.slot j).limit η

private inductive TrainingSite (H d B : ℕ) where
  | feature (post : Bool) (l : Fin (H+1)) (a : Fin B)
  | initialFeature (post : Bool) (l : Fin (H+1)) (a : Fin B)
  | increment (post : Bool) (l : Fin (H+1)) (a : Fin B)
  | noise
  | outputStep
  | inputGradient (j : Fin d)
  | middleFactor (k : Fin H) (a : Fin B)
  | outputGradient
  deriving Fintype

private def trainingRow (S : Schedule B) (t : ℕ) (e : Fin (H+1) → ℝ)
    {n : ℕ} (z : Draw H d n) (i : Fin n) : TrainingSite H d B → ℝ :=
  let W := E.weights p S t z
  let V := initial p z
  let o := Fin.last (H+1)
  fun site => match site with
    | .feature post l a => E.feature post l W i a
    | .initialFeature post l a => E.feature post l V i a
    | .increment post l a => (n : ℝ) ^ (e l) * (E.feature post l W i a - E.feature post l V i a)
    | .noise => Edge.noise z (.output i)
    | .outputStep => (n : ℝ) ^ (p.a o + p.c o) * (W (.output i) - V (.output i))
    | .inputGradient j => optimizerInput p E.φ E.data (E.routine S) t W (.input i j)
    | .middleFactor k a => (n : ℝ) ^ (p.d k.succ.castSucc - p.a k.succ.castSucc) *
        (S.error t (logits E.φ E.data W) a * sensitivity E.φ E.data W (k.val+1) a i)
    | .outputGradient => optimizerInput p E.φ E.data (E.routine S) t W (.output i)

private abbrev CompiledTest (S : Schedule B) (t : ℕ) (X : ℝ → Observable H d) : Prop :=
  ∃ A : TrainingReadout H d B, ∀ η n (z : Draw H d n) (b : Rows B), 0 < n →
    (∀ u ≤ t, ∀ y, S.error u (b + y) = S.error u (E.externalBaseline p z + y)) →
    A.P.avg (fun row => row A.coord) (A.inputs η n b) z = X η n z

open private MuSample RowField RowExpr RowExpr.congr RowExpr.sum RowExpr.mul RowExpr.input
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation RowExpr.swap RowExpr.column
  RowExpr.mean RowExpr.sub RowExpr.probe MuSample.mk MuSample.n MuSample.pos MuSample.c MuSample.z
  matrixEdge compile_row_exprs MuEdge MuEdge.layer MuEdge.atRow MuEdge.input MuEdge.middle
  MuEdge.output
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

private structure TrainingDraw (H d B : ℕ) where
  n : ℕ
  pos : 0 < n
  z : Draw H d n
  η : ℝ
  b : Rows B

private abbrev TrainingField (H d B : ℕ) :=
  (w : TrainingDraw H d B) → Fin w.n → Fin w.n → ℝ

private def TrainingDraw.sample (w : TrainingDraw H d B) (s : Finset (TrainingScalar B)) :
    MuSample H d (Fintype.card s) :=
  MuSample.mk w.n w.pos (fun j => ((Fintype.equivFin s).symm j).val.value w.η w.n w.b) w.z

/-- Each row expression uses finitely many scalar inputs, even when the exponents are real. -/
private def Register (ok : TrainingDraw H d B → Prop) (v : TrainingField H d B) : Prop :=
  ∃ s : Finset (TrainingScalar B), ∀ u : Finset (TrainingScalar B), s ⊆ u →
    ∃ f : RowField H d (Fintype.card u), RowExpr f ∧
      ∀ w, ok w → ∀ i j, f (w.sample u) i j = v w i j

namespace Register

variable {ok : TrainingDraw H d B → Prop}

/-- Finitely many expressions can be lowered using one common scalar layout. -/
private theorem family {ι : Type} [Fintype ι] {v : ι → TrainingField H d B}
    (hv : ∀ a, Register ok (v a)) :
    ∃ s : Finset (TrainingScalar B), ∀ u : Finset (TrainingScalar B), s ⊆ u →
      ∃ f : ι → RowField H d (Fintype.card u), (∀ a, RowExpr (f a)) ∧
        ∀ w, ok w → ∀ i j a, f a (w.sample u) i j = v a w i j := by
  classical
  choose s hs using hv
  refine ⟨Finset.univ.biUnion s, fun u hu => ?_⟩
  have hsub (a : ι) : s a ⊆ u := fun x hx =>
    hu (Finset.mem_biUnion.mpr ⟨a, Finset.mem_univ _, hx⟩)
  choose f hf he using fun a => hs a u (hsub a)
  exact ⟨f, hf, fun w hw i j a => he a w hw i j⟩

/-- A scalar slot has the prescribed value whenever its layout contains the slot. -/
private theorem scalar (c : TrainingScalar B) :
    Register ok (fun w _ _ => c.value w.η w.n w.b) := by
  classical
  refine ⟨{c}, fun u hu => ?_⟩
  let j := Fintype.equivFin u ⟨c, hu (Finset.mem_singleton_self c)⟩
  exact ⟨_, RowExpr.scalar (Blocks.PLx.coord j), fun w _ _ _ => by simp [TrainingDraw.sample, j]⟩

private theorem const (c : ℝ) : Register ok (fun _ _ _ => c) :=
  ⟨∅, fun _ _ => ⟨_, RowExpr.scalar (Blocks.PLx.const c), fun _ _ _ _ => rfl⟩⟩

private theorem input (j : Fin (d+1)) : Register ok (fun w i _ => w.z.1 i j) :=
  ⟨∅, fun _ _ => ⟨_, RowExpr.input j, fun _ _ _ _ => rfl⟩⟩

private theorem congr {f g : TrainingField H d B} (hf : Register ok f)
    (he : ∀ w, ok w → ∀ i j, f w i j = g w i j) : Register ok g := by
  obtain ⟨s, hs⟩ := hf
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨v, hv, h⟩ := hs u hu
  exact ⟨v, hv, fun w hw i j => (h w hw i j).trans (he w hw i j)⟩

private theorem map {r : ℕ} (F : Rows r → ℝ) (hF : Blocks.PLx F)
    {v : Fin r → TrainingField H d B} (hv : ∀ a, Register ok (v a)) :
    Register ok (fun w i j => F (fun a => v a w i j)) := by
  obtain ⟨s, hs⟩ := family hv
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, RowExpr.map hF hf, fun w hw i j => congrArg F (funext (he w hw i j))⟩

private theorem unary {f : ℝ → ℝ} (hf : Blocks.PLx (fun x : Rows 1 => f (x 0)))
    {v : TrainingField H d B} (hv : Register ok v) :
    Register ok (fun w i j => f (v w i j)) :=
  map _ hf (v := fun _ => v) (fun _ => hv)

private theorem binary {f : Rows 2 → ℝ} (hf : Blocks.PLx f) {x y : TrainingField H d B}
    (hx : Register ok x) (hy : Register ok y) : Register ok (fun w i j => f ![x w i j, y w i j]) := by
  let v : Fin 2 → TrainingField H d B := ![x,y]
  have hv (a : Fin 2) : Register ok (v a) := by fin_cases a <;> first | exact hx | exact hy
  apply (map f hf hv).congr
  intro w _ i j
  apply congrArg f
  funext a
  fin_cases a <;> rfl

private theorem mul {x y : TrainingField H d B} (hx : Register ok x) (hy : Register ok y) :
    Register ok (fun w i j => x w i j * y w i j) :=
  binary ((Blocks.PLx.coord (0 : Fin 2)).mul (Blocks.PLx.coord 1)) hx hy

private theorem add {x y : TrainingField H d B} (hx : Register ok x) (hy : Register ok y) :
    Register ok (fun w i j => x w i j + y w i j) :=
  binary ((Blocks.PLx.coord (0 : Fin 2)).add (Blocks.PLx.coord 1)) hx hy

private theorem sub {x y : TrainingField H d B} (hx : Register ok x) (hy : Register ok y) :
    Register ok (fun w i j => x w i j - y w i j) :=
  binary ((Blocks.PLx.coord (0 : Fin 2)).sub (Blocks.PLx.coord 1)) hx hy

private theorem sum {r : ℕ} {v : Fin r → TrainingField H d B} (hv : ∀ a, Register ok (v a)) :
    Register ok (fun w i j => ∑ a, v a w i j) :=
  map _ (Blocks.PLx.sum Finset.univ fun a _ => Blocks.PLx.coord a) hv

private theorem swap {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w i j => x w j i) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, RowExpr.swap hf, fun w hw i j => he w hw j i⟩

private theorem column {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w _ j => x w j j) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, RowExpr.column hf, fun w hw _ j => he w hw j j⟩

private theorem mean {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w i _ => (∑ j, x w i j) / w.n) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, RowExpr.mean hf, fun w hw i _ => congrArg (fun m : ℝ => m / w.n)
    (Finset.sum_congr rfl fun j _ => he w hw i j)⟩

private theorem mat (k : Fin H) (tr : Bool) {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w i _ => ∑ j, ((w.n : ℝ) ^ (-(1/2) : ℝ) *
      (matrixEdge k tr i j : Edge H d w.n).noise w.z) * x w j j) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, RowExpr.mat k tr hf, fun w hw i _ => Finset.sum_congr rfl fun j _ =>
    congrArg (fun y => ((w.n : ℝ) ^ (-(1/2) : ℝ) *
      (matrixEdge k tr i j : Edge H d w.n).noise w.z) * y) (he w hw j j)⟩

private theorem power {q : ℝ} (hq : q ≤ 0) : Register ok (fun w _ _ => (w.n : ℝ) ^ q) := by
  simpa only [TrainingScalar.value, neg_neg] using
    (scalar (ok := ok) (.power (-q) (neg_nonneg.mpr hq)))

end Register

/-- The average derivative along the segment also gives the diagonal secant. -/
private def segmentSlope (φ : ℝ → ℝ) (v : Rows 2) : ℝ :=
  ∫ t in (0 : ℝ)..1, deriv φ ((1-t) * v 0 + t * v 1)

private theorem continuous_slope : Continuous (deriv E.φ) := by
  obtain ⟨_, _, h⟩ := E.activation.derivative
  exact h.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)

/-- The segment average has a common PL bound over the entire unit interval. -/
private theorem segmentSlope_pl : Blocks.PLx (segmentSlope E.φ) := by
  obtain ⟨C,m,h⟩ := E.activation.derivative
  let A (t : ℝ) (v : Rows 2) := (1-t) * v 0 + t * v 1
  have hA (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) (v : Rows 2) : |A t v| ≤ ‖v‖ := by
    calc
      _ ≤ |(1-t) * v 0| + |t * v 1| := abs_add_le _ _
      _ ≤ (1-t) * ‖v‖ + t * ‖v‖ := by
        rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr ht.2), abs_of_nonneg ht.1]
        exact add_le_add (mul_le_mul_of_nonneg_left (norm_le_pi_norm v 0) (sub_nonneg.mpr ht.2))
          (mul_le_mul_of_nonneg_left (norm_le_pi_norm v 1) ht.1)
      _ = _ := by ring
  have hcont (v : Rows 2) : Continuous (fun t => deriv E.φ (A t v)) :=
    E.continuous_slope.comp (by
      dsimp [A]
      fun_prop)
  refine ⟨|C|, m, fun v w => ?_⟩
  change |(∫ t in (0 : ℝ)..1, deriv E.φ (A t v)) - (∫ t in (0 : ℝ)..1, deriv E.φ (A t w))| ≤ _
  rw [← intervalIntegral.integral_sub ((hcont v).intervalIntegrable 0 1)
    ((hcont w).intervalIntegrable 0 1)]
  rw [← Real.norm_eq_abs]
  apply le_trans (intervalIntegral.norm_integral_le_of_norm_le_const (C :=
    |C| * (1 + ‖v‖ + ‖w‖)^m * ‖v-w‖) ?_) (by simp)
  intro t ht
  rw [Real.norm_eq_abs]
  rw [Set.uIoc_of_le zero_le_one] at ht
  have ht' : t ∈ Set.Icc (0 : ℝ) 1 := ⟨ht.1.le, ht.2⟩
  have hd : |A t v - A t w| ≤ ‖v-w‖ := by
    convert hA t ht' (v-w) using 1
    congr 1
    simp only [A, Pi.sub_apply]
    ring
  have habs : Limits.PLn (fun z : Rows 1 => deriv E.φ (z 0)) |C| m :=
    (show Limits.PLn _ C m from h).abs
  have hb := habs (fun _ => A t v) (fun _ => A t w)
  have hn (x : ℝ) : ‖(fun _ : Fin 1 => x)‖ = |x| := by simp [Pi.norm_def]
  change |deriv E.φ (A t v) - deriv E.φ (A t w)| ≤
    |C| * (1 + ‖(fun _ : Fin 1 => A t v)‖ + ‖(fun _ : Fin 1 => A t w)‖)^m *
    ‖(fun _ : Fin 1 => A t v - A t w)‖ at hb
  simp only [hn] at hb
  exact hb.trans (mul_le_mul
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [hA t ht' v, hA t ht' w]) _) (abs_nonneg _))
    hd (abs_nonneg _) (by positivity))

/-- Multiplying by the segment length gives the activation difference, including at length zero. -/
private theorem segmentSlope_step (x y : ℝ) :
    segmentSlope E.φ ![x,y] * (y-x) = E.φ y - E.φ x := by
  let A (t : ℝ) := (1-t)*x + t*y
  have hA (t : ℝ) : HasDerivAt A (y-x) t := by
    convert (((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_id t)).mul_const x).add
      ((hasDerivAt_id t).mul_const y) using 1
    · funext s
      simp [A]
    · ring
  have hd (t : ℝ) := (E.activation.diff (A t)).hasDerivAt.comp t (hA t)
  have hc : Continuous (fun t => deriv E.φ (A t) * (y-x)) :=
    (E.continuous_slope.comp (by
      dsimp [A]
      fun_prop)).mul continuous_const
  have he := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (a := (0 : ℝ)) (b := 1) (fun t _ => hd t) (hc.intervalIntegrable 0 1)
  simpa [segmentSlope, A, intervalIntegral.integral_mul_const, Function.comp_def] using he

private abbrev DrawWeights (H d B : ℕ) := (w : TrainingDraw H d B) → Weights H d w.n

private def changeField (p : AbcdParam (H+1)) (W : DrawWeights H d B)
    (u : MuEdge H d) : TrainingField H d B := fun w i j =>
  (w.n : ℝ) ^ (p.a (MuEdge.layer u) + p.c (MuEdge.layer u)) *
    (W w (MuEdge.atRow u i j) - initial p w.z (MuEdge.atRow u i j))

private abbrev StoredChanges (p : AbcdParam (H+1)) (ok : TrainingDraw H d B → Prop)
    (W : DrawWeights H d B) := ∀ u, Register ok (changeField p W u)

private theorem initial_input_eq (hi : p.InitStable) {n : ℕ} (z : Draw H d n) (i : Fin n) (b : Fin d) :
    initial p z (.input i b) = z.1 i b.castSucc := by
  have h : p.a 0 + p.b 0 = 0 := by simpa using hi.1 (0 : Fin (H+1))
  simp [initial, Edge.layer, Edge.noise, h]

private theorem initial_matrix_eq (hi : p.InitStable) {n : ℕ} (z : Draw H d n)
    (k : Fin H) (tr : Bool) (i j : Fin n) :
    initial p z (matrixEdge k tr i j) =
      (n : ℝ)^(-(1/2) : ℝ) * (matrixEdge k tr i j : Edge H d n).noise z := by
  have h : p.a k.succ.castSucc + p.b k.succ.castSucc = 1/2 := by simpa using hi.1 k.succ
  have h2 : -p.b k.castSucc.succ + -p.a k.castSucc.succ = -(1/2) := by
    simp only [Fin.succ_castSucc]
    linarith
  cases tr <;> simp [matrixEdge, initial, Edge.layer, h2]

/-- The factor of width in a square update is supplied by its copied-row average. -/
private theorem change_action {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B}
    (hW : StoredChanges p ok W) (k : Fin H) (tr : Bool) {x : TrainingField H d B}
    (hx : Register ok x) (q : ℝ) (hq : q ≤ p.radius k.succ.castSucc) :
    Register ok (fun w i _ => ∑ j, (w.n : ℝ)^q *
      (W w (matrixEdge k tr i j) - initial p w.z (matrixEdge k tr i j)) * x w j j) := by
  let l := k.succ.castSucc
  have hU : Register ok (fun w i j => (w.n : ℝ)^(p.a l + p.c l) *
      (W w (matrixEdge k tr i j) - initial p w.z (matrixEdge k tr i j))) := by
    cases tr with
    | false => exact hW (MuEdge.middle k)
    | true => exact (hW (MuEdge.middle k)).swap
  apply ((Register.power (sub_nonpos.mpr hq)).mul ((hU.mul hx.column).mean)).congr
  intro w _ i _
  have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
  have hr : p.radius l = p.c l + p.a l - 1 := by simp [AbcdParam.radius, l]
  have hscale : (w.n : ℝ)^(q-p.radius l) * (w.n : ℝ)^(p.a l+p.c l) =
      (w.n : ℝ)^q * w.n := by
    rw [← Real.rpow_add hn, hr, show q - (p.c l + p.a l - 1) + (p.a l + p.c l) = q+1 by ring,
      Real.rpow_add hn, Real.rpow_one]
  simp only [Finset.sum_div, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  field_simp [hn.ne']
  linear_combination (W w (matrixEdge k tr i j) - initial p w.z (matrixEdge k tr i j)) *
    x w j j * hscale

/-- Input coordinates have fixed fan-in, so their updates carry no row average. -/
private theorem input_change {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B}
    (hW : StoredChanges p ok W) (b : Fin d) (q : ℝ) (hq : q ≤ p.radius 0) :
    Register ok (fun w i _ => (w.n : ℝ)^q * (W w (.input i b) - initial p w.z (.input i b))) := by
  apply ((Register.power (sub_nonpos.mpr hq)).mul (hW (MuEdge.input b))).congr
  intro w _ i _
  change (w.n : ℝ)^(q-p.radius 0) * ((w.n : ℝ)^(p.a 0 + p.c 0) * _) = _
  rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr w.pos)]
  have he : q - p.radius 0 + (p.a 0+p.c 0) = q := by
    simp only [AbcdParam.radius, Fin.val_zero, if_true]
    ring
  rw [he]
  rfl

/-- Canonical forward weights and normalized weight changes produce both ordinary feature rows. -/
private theorem forward_registers (hi : p.InitStable) (hb : p.TrainBounds)
    {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B} (hW : StoredChanges p ok W)
    (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    Register ok (fun w i _ => preact E.φ E.data (initial p w.z) k a i) ∧
    Register ok (fun w i _ => preact E.φ E.data (W w) k a i) := by
  induction k with
  | zero =>
    have h0 (b : Fin d) : Register ok (fun w i _ => initial p w.z (.input i b)) :=
      (Register.input b.castSucc).congr (fun w _ i _ => (initial_input_eq p hi w.z i b).symm)
    have h (b : Fin d) : Register ok (fun w i _ => W w (.input i b)) := by
      apply ((h0 b).add (input_change p hW b 0 (hb.1 0))).congr
      intro w _ i _
      simp only [Real.rpow_zero, one_mul]
      ring
    simpa only [preact, Ops.linear_apply, mul_one] using
      And.intro (Register.sum fun b => (h0 b).mul (Register.const (E.data a b)))
        (Register.sum fun b => (h b).mul (Register.const (E.data a b)))
  | succ k ih =>
    let l : Fin H := ⟨k,hk⟩
    obtain ⟨h0, h⟩ := ih (Nat.le_of_succ_le hk)
    have base {x : TrainingField H d B} (hx : Register ok x) :
        Register ok (fun w i _ => ∑ j, initial p w.z (.middle l i j) * x w j j) := by
      apply (Register.mat l false hx).congr
      intro w _ i _
      exact Finset.sum_congr rfl fun j _ =>
        congrArg (· * x w j j) (initial_matrix_eq p hi w.z l false i j).symm
    have hx := Register.unary E.activation.pl h
    constructor
    · simpa only [preact, dif_pos (show k < H from hk), Ops.linear_apply, mul_one] using
        base (Register.unary E.activation.pl h0)
    · apply ((base hx).add (change_action p hW l false hx 0 (hb.1 _))).congr
      intro w _ i _
      simp only [preact, dif_pos (show k < H from hk), Ops.linear_apply, mul_one, Real.rpow_zero,
        one_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by
        dsimp [matrixEdge, l]
        ring

/-- Carry a single target exponent down its prefix before taking the activation secants. -/
private theorem increment_register (hi : p.InitStable) (hb : p.TrainBounds)
    {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B} (hW : StoredChanges p ok W)
    (a : Fin B) (q : ℝ) (k : ℕ) (hk : k ≤ H)
    (hq : ∀ j : Fin (H+1), j.val ≤ k → q ≤ p.radius j.castSucc) :
    ∀ post : Bool, Register ok (fun w i _ => (w.n : ℝ)^q *
      (E.feature post ⟨k, Nat.lt_succ_of_le hk⟩ (W w) i a -
       E.feature post ⟨k, Nat.lt_succ_of_le hk⟩ (initial p w.z) i a)) := by
  have lift (m : ℕ) (hm : m ≤ H)
      (pre : Register ok (fun w i _ => (w.n : ℝ)^q *
        (preact E.φ E.data (W w) m a i - preact E.φ E.data (initial p w.z) m a i))) :
      ∀ post : Bool, Register ok (fun w i _ => (w.n : ℝ)^q *
        (E.feature post ⟨m, Nat.lt_succ_of_le hm⟩ (W w) i a -
         E.feature post ⟨m, Nat.lt_succ_of_le hm⟩ (initial p w.z) i a)) := by
    intro post
    cases post with
    | false => exact pre
    | true =>
      obtain ⟨hx, hy⟩ := E.forward_registers p hi hb hW a m hm
      apply ((Register.binary E.segmentSlope_pl hx hy).mul pre).congr
      intro w _ i _
      change segmentSlope E.φ ![_,_] * ((w.n : ℝ)^q * (_-_)) = _
      rw [mul_left_comm, E.segmentSlope_step]
      rfl
  induction k with
  | zero =>
    apply lift 0 hk
    apply (Register.sum fun b => (input_change p hW b q (hq 0 le_rfl)).mul
      (Register.const (E.data a b))).congr
    intro w _ i _
    simp only [preact, Ops.linear_apply, mul_one, ← Finset.sum_sub_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  | succ k ih =>
    apply lift (k+1) hk
    let l : Fin H := ⟨k,hk⟩
    have prev := ih (Nat.le_of_succ_le hk) (fun j hj => hq j (Nat.le_succ_of_le hj)) true
    have hx := Register.unary E.activation.pl
      (E.forward_registers p hi hb hW a k (Nat.le_of_succ_le hk)).2
    apply ((Register.mat l false prev).add
      (change_action p hW l false hx q (hq l.succ le_rfl))).congr
    intro w _ i _
    simp only [feature, if_true, preact, dif_pos (show k < H from hk), Ops.linear_apply,
      mul_one, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [← initial_matrix_eq p hi w.z l false i j]
    change _ + (w.n : ℝ)^q * (W w (.middle l i j) - initial p w.z (.middle l i j)) * _ = _
    rw [show matrixEdge l false i j = Edge.middle l i j from rfl]
    ring

/-- Backpropagation uses the same matrix draw, with the copied indices transposed in its update. -/
private theorem upstream_register (hi : p.InitStable) (hb : p.TrainBounds)
    {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B} (hW : StoredChanges p ok W)
    (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    Register ok (fun w i _ => (w.n : ℝ)^p.outInit * upstream E.φ E.data (W w) k a i) := by
  let o := Fin.last (H+1)
  induction k with
  | zero =>
    have he : p.b o - p.c o ≤ 0 := sub_nonpos.mpr hb.2.2
    apply ((Register.input (Fin.last d)).add ((Register.power he).mul (hW MuEdge.output))).congr
    intro w _ i _
    have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
    have h1 : (w.n : ℝ)^(p.b o-p.c o) * (w.n : ℝ)^(p.a o+p.c o) = (w.n : ℝ)^p.outInit := by
      rw [← Real.rpow_add hn]
      congr 1
      dsimp [AbcdParam.outInit, o]
      ring
    have h2 : (w.n : ℝ)^p.outInit * (w.n : ℝ)^(-p.outInit) = 1 := by
      rw [← Real.rpow_add hn, add_neg_cancel, Real.rpow_zero]
    change _ + (w.n : ℝ)^(p.b o-p.c o) * ((w.n : ℝ)^(p.a o+p.c o) *
      (W w (.output i) - (w.n : ℝ)^(-p.outInit)*w.z.1 i (Fin.last d))) = _
    rw [← mul_assoc, h1, mul_sub, ← mul_assoc, h2, one_mul]
    change _ = (w.n : ℝ)^p.outInit * W w (.output i)
    ring
  | succ k ih =>
    let l : Fin H := ⟨H-1-k, by omega⟩
    have hd := Register.unary E.activation.derivative
      (E.forward_registers p hi hb hW a (H-k) (Nat.sub_le _ _)).2
    have hx := (ih (Nat.le_of_succ_le hk)).mul hd
    apply ((Register.mat l true hx).add (change_action p hW l true hx 0 (hb.1 _))).congr
    intro w _ i _
    simp only [upstream, dif_pos (show k < H from hk), Ops.linearT_apply, mul_one,
      Real.rpow_zero, one_mul, ← Finset.sum_add_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [← initial_matrix_eq p hi w.z l true i j]
    simp only [matrixEdge, if_true, l]
    ring

private def compatible (S : Schedule B) (t : ℕ) (w : TrainingDraw H d B) : Prop :=
  ∀ u ≤ t, ∀ y, S.error u (w.b + y) = S.error u (E.externalBaseline p w.z + y)

private abbrev currentWeights (S : Schedule B) (s : ℕ) : DrawWeights H d B :=
  fun w => E.weights p { S with η := w.η } s w.z

/-- Normalize the two output pairings before feeding the logit back to the schedule. -/
private theorem signal_register (hi : p.InitStable) (hb : p.TrainBounds)
    (S : Schedule B) (s t : ℕ) (hst : s ≤ t)
    (hW : StoredChanges p (E.compatible p S t) (E.currentWeights p S s)) (a : Fin B) :
    Register (E.compatible p S t) (fun w _ _ => S.error s
      (logits E.φ E.data (E.currentWeights p S s w)) a) := by
  let W := E.currentWeights p S s
  let o := Fin.last (H+1)
  let ok := E.compatible p S t
  have coord (b : Fin B) : Register ok (fun w _ _ => w.b b +
      (if p.outInit < 1 then 0 else logits E.φ E.data (initial p w.z) b) +
      (logits E.φ E.data (W w) b - logits E.φ E.data (initial p w.z) b)) := by
    obtain ⟨hpre0,hpre⟩ := E.forward_registers p hi hb hW b H le_rfl
    have hnoise := Register.input (ok := ok) (Fin.last d)
    have hbase : Register ok (fun w _ _ => if p.outInit < 1 then (0 : ℝ)
        else logits E.φ E.data (initial p w.z) b) := by
      by_cases ho : p.outInit < 1
      · simpa only [if_pos ho] using (Register.const (ok := ok) 0)
      have hpow := Register.power (ok := ok) (sub_nonpos.mpr (le_of_not_gt ho))
      apply (hpow.mul ((hnoise.mul (Register.unary E.activation.pl hpre0)).column.mean)).congr
      intro w _ i j
      have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
      have hsc : (w.n : ℝ)^(1-p.outInit) = w.n * (w.n : ℝ)^(-p.outInit) := by
        rw [sub_eq_add_neg, Real.rpow_add hn, Real.rpow_one]
      rw [if_neg ho, hsc]
      let x := fun j => E.φ (preact E.φ E.data (initial p w.z) H b j)
      change ((w.n : ℝ) * (w.n : ℝ)^(-p.outInit)) *
        ((∑ j, w.z.1 j (Fin.last d) * x j) / w.n) = _
      calc
        _ = (w.n : ℝ)^(-p.outInit) * (∑ j, w.z.1 j (Fin.last d) * x j) := by field_simp [hn.ne']
        _ = _ := by
          simp only [logits, Ops.linear_apply, mul_one, Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => (mul_assoc _ _ _).symm
    have hstep := ((hW MuEdge.output).mul (Register.unary E.activation.pl hpre)).column.mean
    have hdx := E.increment_register p hi hb hW b p.r H le_rfl
      (fun j _ => Finset.inf'_le _ (Finset.mem_univ j)) true
    have htrans := (hnoise.mul hdx).column.mean
    have h₁ := Register.power (ok := ok) (neg_nonpos.mpr (hb.1 o))
    have h₂ := Register.power (ok := ok)
      (show 1-p.outInit-p.r ≤ 0 by linarith [hb.2.1])
    apply (((Register.scalar (.baseline b)).add hbase).add
      ((h₁.mul hstep).add (h₂.mul htrans))).congr
    intro w _ i j
    exact congrArg (_ + ·) (E.logit_change_eq p { S with η := w.η } s w.pos w.z b).symm
  apply (Register.map _ (S.regular s a) coord).congr
  intro w hw i j
  let f := logits E.φ E.data (W w)
  let f₀ := logits E.φ E.data (initial p w.z)
  let y := fun b => (if p.outInit < 1 then 0 else f₀ b) + (f b - f₀ b)
  have h := congrFun (hw s hst y) a
  have hsum : E.externalBaseline p w.z + y = f := by
    funext b
    by_cases ho : p.outInit < 1 <;> simp [externalBaseline, y, f₀, ho, Pi.add_apply] <;> ring
  rw [hsum] at h
  have harg : (fun b => w.b b + (if p.outInit < 1 then 0 else f₀ b) + (f b - f₀ b)) =
      w.b + y := by
    funext b
    exact add_assoc _ _ _
  exact (congrArg (fun v => S.error s v a) harg).trans h

/-- Hidden Jacobian factors use the normalized adjoint; the readout uses its incoming feature. -/
private theorem gradient_register (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (S : Schedule B) (s t : ℕ) (hst : s ≤ t)
    (hW : StoredChanges p (E.compatible p S t) (E.currentWeights p S s)) (u : MuEdge H d) :
    Register (E.compatible p S t) (fun w i j => optimizerInput p E.φ E.data
      (E.routine { S with η := w.η }) s (E.currentWeights p S s w) (MuEdge.atRow u i j)) := by
  let W := E.currentWeights p S s
  let ok := E.compatible p S t
  have sens (k : Fin (H+1)) (a : Fin B) : Register ok (fun w i _ =>
      (w.n : ℝ)^p.outInit * sensitivity E.φ E.data (W w) k.val a i) := by
    have hu := E.upstream_register p hi hb hW a (H-k.val) (Nat.sub_le _ _)
    have hd := Register.unary E.activation.derivative
      (E.forward_registers p hi hb hW a k.val (Nat.le_of_lt_succ k.isLt)).2
    simpa only [sensitivity, mul_assoc] using hu.mul hd
  have err := E.signal_register p hi hb S s t hst hW
  have x (k : Fin (H+1)) (a : Fin B) := Register.unary E.activation.pl
    (E.forward_registers p hi hb hW a k.val (Nat.le_of_lt_succ k.isLt)).2
  have he (k : Fin (H+1)) : p.d k.castSucc - p.a k.castSucc = p.outInit := by
    rw [hg.1]
    ring
  cases u with
  | input b =>
    apply (Register.sum fun a => (err a).mul ((sens 0 a).mul (Register.const (E.data a b)))).congr
    intro w _ i j
    simp only [optimizerInput, MuEdge.atRow, Edge.layer, jacobian, Finset.mul_sum,
      show p.d 0 - p.a 0 = p.outInit from he 0, routine, W, Fin.val_zero]
    exact Finset.sum_congr rfl fun a _ => by ring
  | middle k =>
    apply (Register.sum fun a => (err a).mul ((sens k.succ a).mul (x k.castSucc a).column)).congr
    intro w _ i j
    simp only [optimizerInput, MuEdge.atRow, Edge.layer, jacobian, he, Finset.mul_sum, routine, W,
      Fin.val_succ, Fin.val_castSucc, add_comm 1]
    exact Finset.sum_congr rfl fun a _ => by ring
  | output =>
    apply (Register.sum fun a => (err a).mul (x (Fin.last H) a)).congr
    intro w _ i j
    simp only [optimizerInput, MuEdge.atRow, Edge.layer, jacobian, hg.2, sub_self, neg_zero,
      Real.rpow_zero, one_mul, routine, W, Fin.val_last]

/-- Looking back in a weight history recovers the state at the indicated time. -/
private theorem history_entry (S : Schedule B) {n : ℕ} (z : Draw H d n) (t : ℕ)
    (u : Fin (t+1)) :
    history p E.φ E.data (E.routine S) 0 (plain H d) z t u = E.weights p S u.val z := by
  induction t with
  | zero =>
    obtain rfl := Fin.eq_zero u
    rfl
  | succ t ih =>
    refine Fin.lastCases ?_ (fun v => ?_) u
    · rfl
    · simpa only [history, Fin.snoc_castSucc, Fin.coe_castSucc] using ih v

/-- The normalized cumulative weight change subtracts the unscaled optimizer output at each step. -/
private theorem stored_history (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (S : Schedule B) (t : ℕ) :
    ∀ s ≤ t, StoredChanges p (E.compatible p S t) (E.currentWeights p S s) := by
  intro s
  induction s using Nat.strong_induction_on with
  | h s ih =>
    intro hs u
    cases s with
    | zero =>
      apply (Register.const 0).congr
      intro w _ i j
      simp [changeField, currentWeights, weights, trained, history]
    | succ s =>
      have hst := Nat.le_trans (Nat.le_succ s) hs
      have past (b : Fin (s+1)) := ih b.val b.isLt (Nat.le_trans (Nat.le_of_lt_succ b.isLt) hst)
      have hu := Register.map _ (E.optimizer.regular (MuEdge.layer u) s)
        (fun b : Fin (s+1) => E.gradient_register p hi hg hb S b.val t
          (Nat.le_trans (Nat.le_of_lt_succ b.isLt) hst) (past b) u)
      apply ((ih s (Nat.lt_succ_self s) hst u).sub ((Register.scalar .rate).mul hu)).congr
      intro w _ i j
      let l := MuEdge.layer u
      let e := MuEdge.atRow u i j
      let S' := { S with η := w.η }
      let V := E.weights p S' s w.z
      let U := E.Q l s (fun b => optimizerInput p E.φ E.data (E.routine S') b.val
        (E.weights p S' b.val w.z) e)
      have hl : e.layer = l := by cases u <;> rfl
      have hstep : E.weights p S' (s+1) w.z e =
          V e - w.η * (w.n : ℝ)^(-(p.a l + p.c l)) * U := by
        change history p E.φ E.data (E.routine S') 0 (plain H d) w.z (s+1) (Fin.last (s+1)) e = _
        simp only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one, rawUpdate, hl,
          E.history_entry p S' w.z s] <;> rfl
      have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
      have hcancel : (w.n : ℝ)^(p.a l+p.c l) * (w.n : ℝ)^(-(p.a l+p.c l)) = 1 := by
        rw [← Real.rpow_add hn, add_neg_cancel, Real.rpow_zero]
      change (w.n : ℝ)^(p.a l+p.c l) * (V e - initial p w.z e) - w.η * U =
        (w.n : ℝ)^(p.a l+p.c l) * (E.weights p S' (s+1) w.z e - initial p w.z e)
      rw [hstep]
      linear_combination w.η * U * hcancel

/-- Materialize the anchor and copied fields in the same primitive prefix. -/
private theorem compile_training_fields {ι : Type} [Fintype ι]
    {ok : TrainingDraw H d B → Prop} (v : ι → TrainingField H d B)
    (hv : ∀ a, Register ok (v a)) (F : (ι → ℝ) → (ι → ℝ) → ℝ) (hF : Clip.MuKernelPL F) :
    ∃ A : TrainingReadout H d B, ∀ w, ok w →
      A.P.avg (fun row => row A.coord) (A.inputs w.η w.n w.b) w.z =
        (∑ i, (∑ j, F (fun a => v a w i i) (fun a => v a w j j)) / w.n) / w.n := by
  classical
  obtain ⟨s, hs⟩ := Register.family hv
  obtain ⟨f, hf, he⟩ := hs s (fun _ h => h)
  obtain ⟨P,K,_,b,hP⟩ := compile_row_exprs f hf F hF
  refine ⟨⟨_, K, P, fun j => ((Fintype.equivFin s).symm j).val, b⟩, fun w hw => ?_⟩
  apply congrArg (fun x : ℝ => x / w.n)
  apply Finset.sum_congr rfl
  intro i _
  have he' (i j : Fin w.n) (a : ι) : f a (w.sample s) i j = v a w i j := he w hw i j a
  refine (hP (w.sample s) i).2.trans ?_
  change (∑ j : Fin w.n, F (fun a => f a (w.sample s) i i) fun a => f a (w.sample s) j j) / (w.n : ℝ) = _
  simp only [he']

/-- A copied row contracts the low-rank updates in either orientation on the original matrix draw. -/
private theorem normalized_history_registers (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (S : Schedule B) (t : ℕ) (e : Fin (H+1) → ℝ)
    (he : ∀ l, 0 ≤ e l) (hle : ∀ l j, j ≤ l → e l ≤ p.radius j.castSucc)
    (F : (TrainingSite H d B → ℝ) → (TrainingSite H d B → ℝ) → ℝ) (hF : Clip.MuKernelPL F) :
    E.CompiledTest p S t (fun η n z =>
      let x := E.trainingRow p { S with η := η } t e z
      (∑ i, (∑ j, F (x i) (x j)) / n) / n) := by
  let ok := E.compatible p S t
  have hW := E.stored_history p hi hg hb S t t le_rfl
  let v (s : TrainingSite H d B) : TrainingField H d B := fun w i _ =>
    E.trainingRow p { S with η := w.η } t e w.z i s
  have hv (s : TrainingSite H d B) : Register ok (v s) := by
    cases s with
    | feature post l a =>
      have h := (E.forward_registers p hi hb hW a l.val (Nat.le_of_lt_succ l.isLt)).2
      cases post
      · exact h
      · exact Register.unary E.activation.pl h
    | initialFeature post l a =>
      have h := (E.forward_registers p hi hb hW a l.val (Nat.le_of_lt_succ l.isLt)).1
      cases post
      · exact h
      · exact Register.unary E.activation.pl h
    | increment post l a =>
      exact E.increment_register p hi hb hW a (e l) l.val (Nat.le_of_lt_succ l.isLt) (hle l) post
    | noise => exact Register.input (Fin.last d)
    | outputStep => exact hW MuEdge.output
    | inputGradient j => exact E.gradient_register p hi hg hb S t t le_rfl hW (MuEdge.input j)
    | outputGradient => exact E.gradient_register p hi hg hb S t t le_rfl hW MuEdge.output
    | middleFactor k a =>
      have hu := E.upstream_register p hi hb hW a (H-(k.val+1)) (Nat.sub_le _ _)
      have hd := Register.unary E.activation.derivative
        (E.forward_registers p hi hb hW a (k.val+1) k.isLt).2
      have herr := E.signal_register p hi hb S t t le_rfl hW a
      apply (herr.mul (hu.mul hd)).congr
      intro w _ i j
      have h : p.d k.succ.castSucc - p.a k.succ.castSucc = p.outInit := by
        rw [hg.1]
        ring
      simp only [v, trainingRow, sensitivity, h, currentWeights]
      ring
  obtain ⟨A,hA⟩ := compile_training_fields v hv F hF
  exact ⟨A, fun η n z b hn h => hA ⟨n,hn,z,η,b⟩ h⟩

/-- Ignoring the copied row cancels its width normalization at every positive width. -/
private theorem normalized_single_readout (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (S : Schedule B) (t : ℕ) (e : Fin (H+1) → ℝ)
    (he : ∀ l, 0 ≤ e l) (hle : ∀ l j, j ≤ l → e l ≤ p.radius j.castSucc)
    (F : (TrainingSite H d B → ℝ) → ℝ) (hF : Clip.MuKernelPL (fun x _ => F x)) :
    E.CompiledTest p S t (fun η n z =>
      (∑ i, F (E.trainingRow p { S with η := η } t e z i)) / n) := by
  obtain ⟨A,hA⟩ := E.normalized_history_registers p hi hg hb S t e he hle (fun x _ => F x) hF
  refine ⟨A, fun η n z b hn h => ?_⟩
  simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne' : (n : ℝ) ≠ 0)] using hA η n z b hn h

/-- Contracting the two square-layer row factors recovers each physical optimizer input. -/
private theorem middle_training_gradient (S : Schedule B) (t : ℕ) (e : Fin (H+1) → ℝ)
    {n : ℕ} (z : Draw H d n) (k : Fin H) (i j : Fin n) :
    (∑ a, E.trainingRow p S t e z i (.middleFactor k a) *
      E.trainingRow p S t e z j (.feature true k.castSucc a)) =
      optimizerInput p E.φ E.data (E.routine S) t (E.weights p S t z) (.middle k i j) := by
  simp only [trainingRow, optimizerInput, Edge.layer, jacobian, feature, routine,
    Fin.val_castSucc, if_true, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

/-- Compile the normalized forward and transpose registers on the actual primitive draw [TP4b:2736–3126]. -/
private theorem normalized_training_readout (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (S : Schedule B) (t : ℕ) (q : TrainingTest H B) :
    ∃ A : TrainingReadout H d B, ∀ η n (z : Draw H d n) (b : Rows B), 0 < n →
      (∀ u ≤ t, ∀ y, S.error u (b + y) = S.error u (E.externalBaseline p z + y)) →
      A.P.avg (fun row => row A.coord) (A.inputs η n b) z =
        E.trainingTest p { S with η := η } t q n z := by
  classical
  let e := fun _ : Fin (H+1) => p.r
  have he (l : Fin (H+1)) : 0 ≤ e l :=
    (Finset.le_inf'_iff _ _).2 fun j _ => hb.1 j.castSucc
  have hle (l j : Fin (H+1)) (_ : j ≤ l) : e l ≤ p.radius j.castSucc :=
    Finset.inf'_le _ (Finset.mem_univ j)
  have single := E.normalized_single_readout p hi hg hb S t e he hle
  cases q with
  | readoutStep a =>
    exact single (fun x => x .outputStep * x (.feature true (Fin.last H) a))
      (fun _ _ hx _ => (hx .outputStep).mul (hx _))
  | transport a =>
    exact single (fun x => x .noise * x (.increment true (Fin.last H) a))
      (fun _ _ hx _ => (hx .noise).mul (hx _))
  | displacement post l =>
    let F := fun x : TrainingSite H d B → ℝ =>
      (∑ a, (x (.feature post l a) - x (.initialFeature post l a)) ^ 2) / (B : ℝ)
    have hF : Clip.MuKernelPL (fun x _ => F x) := by
      intro k x y hx hy
      simp only [F, div_eq_mul_inv, pow_two]
      exact (Blocks.PLx.sum Finset.univ fun a _ =>
        ((hx _).sub (hx _)).mul ((hx _).sub (hx _))).mul_const _
    obtain ⟨A,hA⟩ := single F hF
    refine ⟨A, fun η n z b hn h => ?_⟩
    rw [hA η n z b hn h]
    simp only [F, trainingRow, trainingTest, movement, Bool.false_eq_true, if_false,
      ← Finset.sum_div, div_div, mul_comm (B : ℝ) (n : ℝ)]
  | gradient l =>
    by_cases h₀ : l.val = 0
    · let F := fun x : TrainingSite H d B → ℝ => (∑ j, x (.inputGradient j) ^ 2) / (d : ℝ)
      have hF : Clip.MuKernelPL (fun x _ => F x) := by
        intro k x y hx hy
        simp only [F, div_eq_mul_inv, pow_two]
        exact (Blocks.PLx.sum Finset.univ fun j _ => (hx _).mul (hx _)).mul_const _
      obtain ⟨A,hA⟩ := single F hF
      refine ⟨A, fun η n z b hn h => ?_⟩
      rw [hA η n z b hn h]
      simp only [F, trainingRow, trainingTest, gradSize, layerMeanSq, layerSum, dif_pos h₀,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
        ← Finset.sum_div, div_div, mul_comm (d : ℝ) (n : ℝ)]
    · by_cases hm : l.val ≤ H
      · let k : Fin H := ⟨l.val-1, by omega⟩
        let F := fun x y : TrainingSite H d B → ℝ =>
          (∑ a, x (.middleFactor k a) * y (.feature true k.castSucc a)) ^ 2
        have hF : Clip.MuKernelPL F := by
          intro m x y hx hy
          have hg' := Blocks.PLx.sum Finset.univ fun (a : Fin B) _ =>
            (hx (.middleFactor k a)).mul (hy (.feature true k.castSucc a))
          simpa only [F, pow_two] using hg'.mul hg'
        obtain ⟨A,hA⟩ := E.normalized_history_registers p hi hg hb S t e he hle F hF
        refine ⟨A, fun η n z b hn h => ?_⟩
        rw [hA η n z b hn h]
        simp only [F, middle_training_gradient, trainingTest, gradSize, layerMeanSq, layerSum,
          dif_neg h₀, dif_pos hm, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, mul_one, ← Finset.sum_div, div_div, k]
      · obtain ⟨A,hA⟩ := single (fun x => x .outputGradient ^ 2) (by
          intro k x y hx hy
          simpa only [pow_two] using (hx .outputGradient).mul (hx .outputGradient))
        refine ⟨A, fun η n z b hn h => ?_⟩
        rw [hA η n z b hn h]
        simp only [trainingRow, trainingTest, gradSize, layerMeanSq, layerSum, dif_neg h₀,
          dif_neg hm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

/-- A coordinate readout is dominated by the first empirical row moment of the completed program. -/
private theorem trainingReadout_tight (A : TrainingReadout H d B)
    (θ : (n : ℕ) → Draw H d n → Rows A.J)
    (hθ : Programs.Tight (primitiveLaw H (d+1)) (fun n z => ‖θ n z‖)) :
    BoundedScale (fun n z => A.P.avg (fun row => row A.coord) (θ n z) z) := by
  let μ := primitiveLaw H (d+1)
  let ν := fun n => (μ n).prod (Programs.matsLaw ((d+1)+1) n)
  choose W hW hmatch using fun n => lift_gaussian_vector_inputs (MeasurePreserving.id (μ n))
  have mass (n : ℕ) (s : Set (Draw H d n)) : ν n (Prod.fst ⁻¹' s) = μ n s := by
    change ((μ n).prod _) (Prod.fst ⁻¹' s) = μ n s
    rw [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one]
  have ht : Programs.Tight ν (fun n z => ‖θ n z.1‖) := by
    intro δ hδ
    obtain ⟨C,hC⟩ := hθ δ hδ
    exact ⟨C, hC.mono fun n hn => (mass n {w | C < ‖θ n w‖}).le.trans hn⟩
  have hm := nexort_tight_moments A.P.encoded hW ht A.K 1
  have ha : Programs.Tight ν (fun n z => |A.P.avg (fun row => row A.coord) (θ n z.1) z.1|) := by
    apply Programs.Tight.mono _ hm
    filter_upwards with n z
    rw [show A.P.avg (fun row => row A.coord) (θ n z.1) z.1 =
      A.P.avg (fun row => row A.coord) (θ n z.1) (id z.1) from rfl,
      ← avg_of_completion A.P (hmatch n z) (fun row => row A.coord) (θ n z.1)]
    let R := A.P.encoded.rows A.K (θ n z.1) n (W n z)
    change |(∑ i, R i A.coord) / (n : ℝ)| ≤ _
    rw [abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) n)]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
    calc
      |∑ i, R i A.coord| ≤ ∑ i, |R i A.coord| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, (1 + ‖R i‖) ^ 1 := Finset.sum_le_sum fun i _ => by
        rw [pow_one, ← Real.norm_eq_abs]
        linarith [norm_le_pi_norm (R i) A.coord]
  intro δ hδ
  obtain ⟨C,hC⟩ := ha δ hδ
  exact ⟨C, hC.mono fun n hn =>
    (mass n {w | C < |A.P.avg (fun row => row A.coord) (θ n w) w|}).symm.le.trans hn⟩

/-- The external baseline is tight even at neural tangent initialization. -/
private theorem trainingTest_tight (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (S : Schedule B) (t : ℕ) (q : TrainingTest H B) : BoundedScale (E.trainingTest p S t q) := by
  obtain ⟨A,hA⟩ := E.normalized_training_readout p hi hg hb S t q
  let θ := fun n (z : Draw H d n) => A.inputs S.η n (E.externalBaseline p z)
  have hbase := ((E.init_scales p).mpr hi).1
  have hθ : Programs.Tight (primitiveLaw H (d+1)) (fun n z => ‖θ n z‖) := by
    apply Programs.Tight.mono _ ((Programs.tight_const (|S.η| + 1)).add hbase)
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn z
    rw [abs_of_nonneg (norm_nonneg _)]
    apply (pi_norm_le_iff_of_nonneg (by positivity)).2
    intro j
    change ‖(A.slot j).value S.η n (E.externalBaseline p z)‖ ≤ _
    cases A.slot j with
    | baseline a =>
      by_cases ho : p.outInit < 1
      · simp only [TrainingScalar.value, externalBaseline, if_pos ho]
        linarith [norm_le_pi_norm (logits E.φ E.data (initial p z)) a, abs_nonneg S.η]
      · simp only [TrainingScalar.value, externalBaseline, if_neg ho, Pi.zero_apply, norm_zero]
        positivity
    | rate =>
      simp only [TrainingScalar.value, Real.norm_eq_abs]
      linarith [norm_nonneg (logits E.φ E.data (initial p z))]
    | power e he =>
      rw [TrainingScalar.value, Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
      have h := Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn : 1 ≤ (n : ℝ)) (neg_nonpos.mpr he)
      linarith [abs_nonneg S.η, norm_nonneg (logits E.φ E.data (initial p z))]
  apply Programs.Tight.mono _ (trainingReadout_tight A θ hθ)
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn z
  exact (congrArg abs (hA S.η n z (E.externalBaseline p z) hn (fun _ _ _ => rfl))).symm.le

/-- With a convergent deterministic scalar input the physical-width readout has its ket limit. -/
private theorem trainingReadout_ae (A : TrainingReadout H d B) {c : ℕ → Rows A.J} {c₀ : Rows A.J}
    (hc : Tendsto c atTop (𝓝 c₀)) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => A.P.avg (fun row => row A.coord) (c n) (z n))
      atTop (𝓝 (A.P.encoded.ketAvg (fun row => row A.coord) c₀)) := by
  obtain ⟨L,k,h⟩ := Blocks.PLx.coord A.coord
  have hZ := fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n
  exact (nexort_ae A.P A.K hZ (θ := fun n _ => c n) (ae_of_all _ fun _ => hc)).mono
    fun _ hz => hz _ L k h

/-- The nonnegative row test contains the two readout factors and the normalized prefix increment. -/
private def normalized_row_size (S : Schedule B) (t : ℕ) (l : Fin (H+1)) (post : Bool)
    (s : ℝ) (a : Fin B) {n : ℕ} (z : Draw H d n) (i : Fin n) : ℝ :=
  let W := E.weights p S t z
  let V := initial p z
  let x := E.feature post l W i a
  let y := E.feature post l V i a
  |x| + |y| + (n : ℝ)^s * |x-y| + (n : ℝ)^p.outInit * |V (.output i)| +
    (n : ℝ)^(1+p.radius (Fin.last (H+1))) * |W (.output i)-V (.output i)|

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

/-- The centered μP baseline rate absorbs the rescaling to every stable readout initialization. -/
private theorem initial_logit_subpower (hi : p.InitStable) (S : Schedule B) {u : ℝ} (hu : 0 < u) :
    ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ‖logits E.φ E.data (initial p (z n))‖ ≤ (n : ℝ) ^ u := by
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := Clip.frozen_readouts E.φ E.data (E.routine S) hs 1
  let μ := widthLaw H d
  letI : IsProbabilityMeasure μ := widthLaw_isProbability H d
  let X (n : ℕ) (z : (m : ℕ) → Draw H d m) : Draw H d n × Rows 0 := (z n, 0)
  have hX (n : ℕ) : Measurable (X n) := (measurable_pi_apply n).prodMk measurable_const
  have hμ (n : ℕ) : (μ.map (X n)).map Prod.fst = primitiveLaw H (d+1) n :=
    (Measure.map_map measurable_fst (hX n)).trans (Measure.infinitePi_map_eval _ n)
  have hzero : Programs.OuterRate.ASRootRate μ (fun n z => ‖(X n z).2‖) :=
    ae_of_all _ fun _ _ _ => by simpa only [X, norm_zero, mul_zero] using tendsto_const_nhds
  let m := AbcdParam.mup (H+1)
  obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  have hc (a : Fin B) : ∀ᵐ z ∂μ, ∀ᶠ n : ℕ in atTop,
      |logits E.φ E.data (initial p (z n)) a| ≤ (n : ℝ) ^ u := by
    let R := A 0 0 (.logit a)
    have hket : R.ket = 0 := E.mu_initial_ket_zero S hs A hA 0 a
    obtain ⟨L,k,hk⟩ := R.regular
    have ht : Limits.PLn R.test L k := hk
    let f : Rows 0 × Rows (R.K+R.K) → ℝ := fun x => R.test x.2
    have ht' : Limits.PLn f |L| k :=
      ht.comp_hom (AddMonoidHom.snd (Rows 0) (Rows (R.K+R.K))) (fun x => norm_snd_le x)
    have hrate : Programs.OuterRate.ASRootRate μ (fun n z => R.eval (z n) - R.ket) :=
      Programs.OuterRate.nexort_scalar_rate_as R.program μ X hX hμ hzero R.K (f := f) ht'
    filter_upwards [hrate] with z hz
    have hlim := (tendsto_zero_iff_abs_tendsto_zero _).1 (hz u hu)
    filter_upwards [hlim.eventually (Iio_mem_nhds zero_lt_one), eventually_ge_atTop (1 : ℕ)]
      with n hn hn₁
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hp : (0 : ℝ) < n := zero_lt_one.trans_le h₁
    have hrep : R.eval (z n) = logits E.φ E.data (initial m (z n)) a :=
      hA 0 0 (.logit a) n hn₁ (z n)
    change |(n : ℝ) ^ (1/2-u) * (R.eval (z n) - R.ket)| < 1 at hn
    rw [hket, sub_zero, hrep, abs_mul, abs_of_nonneg (Real.rpow_nonneg hp.le _)] at hn
    rw [E.initial_logits_rescale p hi hm hn₁, abs_mul, abs_of_nonneg (Real.rpow_nonneg hp.le _)]
    calc
      _ ≤ (n : ℝ) ^ (u + (1/2-u)) * |logits E.φ E.data (initial m (z n)) a| :=
        mul_le_mul_of_nonneg_right (Real.rpow_le_rpow_of_exponent_le h₁
          (by linarith only [hmOut, hi.2])) (abs_nonneg _)
      _ ≤ _ := by
        rw [Real.rpow_add hp, mul_assoc]
        exact mul_le_of_le_one_right (Real.rpow_nonneg hp.le _) hn.le
  filter_upwards [ae_all_iff.2 hc] with z hz
  filter_upwards [Filter.eventually_all.2 hz] with n hn
  exact (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) u)).2
    fun a => by simpa only [Real.norm_eq_abs] using hn a

/-- The reciprocal tags allow one Lipschitz kernel to implement all integer cutoffs. -/
private theorem cutoff_kernel {X Y : Type*} [NormedAddCommGroup X] [NormedAddCommGroup Y]
    {f : Y → ℝ} {L : ℝ} {q : ℕ} (hf : Limits.PLn f L q)
    (tag : X → ℝ) (htag : ∀ x y, |tag x - tag y| ≤ ‖x-y‖)
    (decode : ℝ → X → Y) (m : ℕ)
    (hzero : ∀ R, decode R 0 = 0)
    (hdec : ∀ R : ℝ, 1 ≤ R → ∀ x y, ‖decode R x - decode R y‖ ≤ R ^ m * ‖x-y‖) :
    let e := (m+1)*(q+1)+2
    ∃ g : X → ℝ, (∃ C, Limits.PLn g C 0) ∧
      ∀ (j : ℕ) (x : X),
        let R := (j : ℝ)+1
        tag x = R⁻¹ → ‖x‖ ≤ R → g x = f (decode R x) / R ^ e := by
  classical
  let e := (m+1)*(q+1)+2
  let R (i : ℕ) := (i : ℝ)+1
  have hR (i) : 1 ≤ R i := by
    dsimp [R]
    linarith [Nat.cast_nonneg (α := ℝ) i]
  have hp (i) : 0 < R i := zero_lt_one.trans_le (hR i)
  let v (i : ℕ) (x : X) := f (decode (R i) x) / R i ^ e
  let D := (|f 0|+|L|) * 2^(q+1)
  have hD : 0 ≤ D := by
    dsimp [D]
    positivity
  have hnorm (i : ℕ) (x : X) (hx : ‖x‖ ≤ R i) : ‖decode (R i) x‖ ≤ R i ^ (m+1) := by
    have h := hdec _ (hR i) x 0
    rw [hzero, sub_zero, sub_zero] at h
    exact h.trans (by simpa only [pow_succ] using mul_le_mul_of_nonneg_left hx (pow_nonneg (hp i).le m))
  have hval (i : ℕ) (x : X) (hx : ‖x‖ ≤ R i) : |v i x| ≤ D / R i ^ 2 := by
    have hw : 1 + ‖decode (R i) x‖ ≤ 2 * R i ^ (m+1) := by
      linarith only [hnorm i x hx, one_le_pow₀ (hR i) (n := m+1)]
    have h := (hf.growth (decode (R i) x)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw (q+1)) (by positivity))
    rw [mul_pow, ← pow_mul, ← mul_assoc] at h
    dsimp only [v]
    rw [abs_div, abs_of_pos (pow_pos (hp i) _)]
    apply (div_le_div_iff₀ (pow_pos (hp i) _) (pow_pos (hp i) _)).2
    rw [show R i ^ e = R i ^ ((m+1)*(q+1)) * R i ^ 2 from pow_add _ _ _]
    simpa only [D, mul_assoc] using mul_le_mul_of_nonneg_right h (sq_nonneg (R i))
  let C := |L| * 3^q + 4*D
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  let valid (x : X) (i : ℕ) := tag x = (R i)⁻¹ ∧ ‖x‖ ≤ R i
  let s := {x : X | ∃ i, valid x i}
  let idx (x : X) := if hx : x ∈ s then Classical.choose hx else 0
  have index (x : X) {i : ℕ} (hi : valid x i) : idx x = i := by
    have hx : x ∈ s := ⟨i,hi⟩
    have he := ((Classical.choose_spec hx).1).symm.trans hi.1
    have hr : R (Classical.choose hx) = R i := by simpa only [inv_inv] using congrArg Inv.inv he
    have hn : ((Classical.choose hx : ℕ) : ℝ) = (i : ℝ) := add_right_cancel hr
    simpa only [idx, dif_pos hx] using (Nat.cast_inj.mp hn)
  let g₀ (x : X) := v (idx x) x
  have across (i j : ℕ) (hij : i < j) (x y : X) (hx : valid x i) (hy : valid y j) :
      |v i x - v j y| ≤ C * ‖x-y‖ := by
    have step : R i + 1 ≤ R j := by
      dsimp [R]
      exact_mod_cast (by omega : i+1+1 ≤ j+1)
    have hij' : R i ≤ R j := by linarith
    have hgap : 1 / (2 * R i ^ 2) ≤ (R i)⁻¹ - (R j)⁻¹ := by
      have hinv := one_div_le_one_div_of_le (by linarith [hp i] : 0 < R i + 1) step
      rw [← one_div (R i), ← one_div (R j)]
      have hp' : 0 < R i + 1 := by linarith [hp i]
      calc
        _ ≤ 1 / (R i * (R i + 1)) := one_div_le_one_div_of_le (mul_pos (hp i) hp') (by
          nlinarith [mul_nonneg (hp i).le (sub_nonneg.mpr (hR i))])
        _ = 1 / R i - 1 / (R i + 1) := by field_simp [(hp i).ne', hp'.ne'] <;> ring
        _ ≤ _ := sub_le_sub_left hinv _
    have hdist : 1 / (2 * R i ^ 2) ≤ ‖x-y‖ :=
      hgap.trans ((le_abs_self _).trans (by simpa only [hx.1, hy.1] using htag x y))
    have hab := (abs_sub (v i x) (v j y)).trans (add_le_add (hval i x hx.2)
      ((hval j y hy.2).trans (div_le_div_of_nonneg_left hD (sq_pos_of_pos (hp i))
        (pow_le_pow_left₀ (hp i).le hij' 2))))
    calc
      _ ≤ D / R i ^ 2 + D / R i ^ 2 := hab
      _ = (4*D) * (1 / (2*R i^2)) := by field_simp [(hp i).ne'] <;> ring
      _ ≤ C * ‖x-y‖ := mul_le_mul (le_add_of_nonneg_left (mul_nonneg (abs_nonneg L) (by positivity))) hdist (by positivity) hC
  have hon : LipschitzOnWith ⟨C,hC⟩ g₀ s := by
    apply lipschitzOnWith_iff_dist_le_mul.mpr
    rintro x ⟨i,hi⟩ y ⟨j,hj⟩
    rw [Real.dist_eq, dist_eq_norm]
    change |v (idx x) x - v (idx y) y| ≤ C * ‖x-y‖
    rw [index x hi, index y hj]
    rcases lt_trichotomy i j with h | heq | h
    · exact across i j h x y hi hj
    · subst j
      have hw : 1 + ‖decode (R i) x‖ + ‖decode (R i) y‖ ≤ 3 * R i ^ (m+1) := by
        linarith [hnorm i x hi.2, hnorm i y hj.2, one_le_pow₀ (hR i) (n := m+1)]
      have he : (m+1)*q + m ≤ e := by
        dsimp [e]
        nlinarith
      dsimp only [v]
      rw [← sub_div, abs_div, abs_of_pos (pow_pos (hp i) _)]
      apply (div_le_iff₀ (pow_pos (hp i) _)).2
      calc
        _ ≤ |L| * (1 + ‖decode (R i) x‖ + ‖decode (R i) y‖)^q *
            ‖decode (R i) x - decode (R i) y‖ := hf.abs _ _
        _ ≤ |L| * (3 * R i ^ (m+1)) ^ q * (R i^m * ‖x-y‖) := by
          exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw q) (abs_nonneg L))
            (hdec _ (hR i) x y) (norm_nonneg _) (by positivity)
        _ = (|L| * 3^q) * ‖x-y‖ * R i ^ ((m+1)*q+m) := by
          rw [mul_pow, ← pow_mul, pow_add (R i) ((m+1)*q) m]
          ring
        _ ≤ C * ‖x-y‖ * R i ^ e := by
          exact mul_le_mul (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (mul_nonneg (by norm_num) hD))
            (norm_nonneg _)) (pow_le_pow_right₀ (hR i) he) (pow_nonneg (hp i).le _) (by positivity)
    · simpa only [abs_sub_comm (v j y), norm_sub_rev y x] using across j i h y x hj hi
  obtain ⟨g,hg,heq⟩ := hon.extend_real
  refine ⟨g, ⟨C, fun x y => ?_⟩, ?_⟩
  · have h := hg.dist_le_mul x y
    rw [Real.dist_eq, dist_eq_norm] at h
    refine h.trans_eq ?_
    simp only [pow_zero, mul_one]
    rfl
  · intro i x R' ht hx
    have hi : valid x i := ⟨ht,hx⟩
    exact (heq (show x ∈ s from ⟨i,hi⟩)).symm.trans (congrArg (fun j => v j x) (index x hi))

/-- Integer powers recover the physical units of previously stored coordinates. -/
private def unpackRow {k : ℕ} (w : ℕ → ℕ) (R : ℝ) (x : Rows (k+k)) : Rows (k+k) :=
  fun i => R ^ (Fin.addCases (fun j : Fin k => w j.val) (fun j : Fin k => w j.val) i) * x i

/-- Decode the scalar slots and each row of a kernel at the same cutoff. -/
private def unpackSlots {J k r : ℕ} (w : ℕ → ℕ) (R : ℝ) (v : Rows (J+1) × Slots k r) :
    Rows J × Slots k r :=
  (fun j => R * v.1 j.succ, unpackRow w R v.2.1, fun j => unpackRow w R (v.2.2 j))

/-- The largest preceding exponent bounds the norm of the diagonal decoding map. -/
private theorem unpackSlots_bound {J k r m : ℕ} (w : ℕ → ℕ) (hm : 1 ≤ m)
    (hw : ∀ j < k, w j ≤ m) (R : ℝ) (hR : 1 ≤ R) (x y : Rows (J+1) × Slots k r) :
    ‖unpackSlots w R x - unpackSlots w R y‖ ≤ R^m * ‖x-y‖ := by
  let dxy := ‖x-y‖
  have h₀ := zero_le_one.trans hR
  have proj (i : Fin (k+k)) : R ^ (Fin.addCases (fun j : Fin k => w j.val)
      (fun j : Fin k => w j.val) i) ≤ R^m := by
    apply pow_le_pow_right₀ hR
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simpa only [Fin.addCases_left] using hw j j.isLt
    · simpa only [Fin.addCases_right] using hw j j.isLt
  have row (u v : Rows (k+k)) (h : ‖u-v‖ ≤ dxy) :
      ‖unpackRow w R u - unpackRow w R v‖ ≤ R^m * dxy := by
    apply (pi_norm_le_iff_of_nonneg (mul_nonneg (pow_nonneg h₀ _) (norm_nonneg (x-y)))).2
    intro i
    simp only [unpackRow, Pi.sub_apply, ← mul_sub, Real.norm_eq_abs, abs_mul,
      abs_of_nonneg (pow_nonneg h₀ _)]
    exact mul_le_mul (proj i) ((norm_le_pi_norm (u-v) i).trans h) (abs_nonneg _) (pow_nonneg h₀ _)
  have hxy₁ : ‖x.1-y.1‖ ≤ dxy := norm_fst_le (x-y)
  have hxy₂ : ‖x.2-y.2‖ ≤ dxy := norm_snd_le (x-y)
  change max ‖(fun j : Fin J => R*x.1 j.succ) - (fun j : Fin J => R*y.1 j.succ)‖
    (max ‖unpackRow w R x.2.1 - unpackRow w R y.2.1‖
      ‖(fun t => unpackRow w R (x.2.2 t)) - (fun t => unpackRow w R (y.2.2 t))‖) ≤ _
  refine max_le ?_ (max_le (row _ _ ((norm_fst_le (x.2-y.2)).trans hxy₂)) ?_)
  · apply (pi_norm_le_iff_of_nonneg (mul_nonneg (pow_nonneg h₀ _) (norm_nonneg (x-y)))).2
    intro i
    change |R * x.1 i.succ - R * y.1 i.succ| ≤ _
    rw [← mul_sub, abs_mul, abs_of_nonneg h₀]
    exact mul_le_mul (by simpa only [pow_one] using pow_le_pow_right₀ hR hm)
      ((norm_le_pi_norm (x.1-y.1) i.succ).trans hxy₁) (abs_nonneg _) (pow_nonneg h₀ _)
  · apply (pi_norm_le_iff_of_nonneg (mul_nonneg (pow_nonneg h₀ _) (norm_nonneg (x-y)))).2
    intro i
    exact row _ _ ((norm_le_pi_norm (x.2.2-y.2.2) i).trans ((norm_snd_le (x.2-y.2)).trans hxy₂))

/-- A bounded-input program and the powers needed to undo its register scalings. -/
private structure CutoffProgram {M V J : ℕ} (P : PrimitiveProgram M V J) where
  w : ℕ → ℕ
  kernel : (Rows (J+1)) → Programs.Outer.Kern P.order
  regular : ∀ k, ∃ C q, Limits.PLn
    (fun x : Rows (J+1) × Slots k (P.order k) => kernel x.1 k x.2.1 x.2.2) C q
  input : ∀ k v, P.step k = .input v → w k = 0
  spec : ∀ k, (∀ v, P.step k ≠ .input v) → ∀ (j : ℕ) (x : Rows (J+1) × Slots k (P.order k)),
    let R := (j : ℝ)+1
    x.1 0 = R⁻¹ → ‖x‖ ≤ R →
      let u := unpackSlots w R x
      R ^ w k * kernel x.1 k x.2.1 x.2.2 = P.kernel u.1 k u.2.1 u.2.2

/-- Execute the encoded kernels using the original matrix labels and orientation bits. -/
private def CutoffProgram.program {M V J : ℕ} {P : PrimitiveProgram M V J} (A : CutoffProgram P) :
    PrimitiveProgram M V (J+1) where
  step := P.step
  order := P.order
  kernel := A.kernel
  regular := A.regular

/-- Each instruction reserves two powers for separation of successive reciprocal cutoffs. -/
private theorem cutoffProgram_exists {M V J : ℕ} (P : PrimitiveProgram M V J) :
    Nonempty (CutoffProgram P) := by
  classical
  choose L q hf using P.regular
  let cap : ℕ → ℕ := Nat.rec 1 fun k m => (m+1)*(q k+1)+2
  have hmono : Monotone cap := monotone_nat_of_le_succ fun k => by
    change cap k ≤ (cap k+1)*(q k+1)+2
    nlinarith only [Nat.zero_le (cap k * q k), Nat.zero_le (q k)]
  let w (k : ℕ) := if ∃ v, P.step k = .input v then 0 else cap (k+1)
  have prev (k j : ℕ) (hj : j < k) : w j ≤ cap k := by
    dsimp only [w]
    split
    · exact Nat.zero_le _
    · exact hmono hj
  have ker (k : ℕ) := cutoff_kernel (hf k)
    (fun x : Rows (J+1) × Slots k (P.order k) => x.1 0)
    (fun x y => (norm_le_pi_norm (x.1-y.1) 0).trans (norm_fst_le (x-y)))
    (unpackSlots w) (cap k) (fun R => by
      apply Prod.ext
      · funext h
        simp [unpackSlots]
      · apply Prod.ext
        · funext h
          simp [unpackSlots, unpackRow]
        · funext t h
          simp [unpackSlots, unpackRow])
    (unpackSlots_bound w (show 1 ≤ cap k from hmono (Nat.zero_le k)) (prev k))
  choose g hg hs using ker
  refine ⟨⟨w, fun c k x y => g k (c,x,y), fun k => ⟨(hg k).choose,0,(hg k).choose_spec⟩,
    fun k v hv => if_pos ⟨v,hv⟩, ?_⟩⟩
  intro k hk j x R' ht hx
  have hw : w k = (cap k+1)*(q k+1)+2 := if_neg (fun ⟨v,hv⟩ => hk v hv)
  have hR' : R' = (j : ℝ)+1 := rfl
  rw [hs k j x ht hx, hw, hR']
  have hpos : 0 < (j : ℝ)+1 := by positivity
  field_simp [ne_of_gt hpos]

/-- A shorter row uses a subset of the same G variables and registers. -/
private theorem prefixRow_le {n a b : ℕ} {r : ℕ → ℕ} (ψ : Programs.Outer.Kern r)
    (G : Fin n → Rows a) (hb : b ≤ a) (i : Fin n) :
    ‖Programs.Outer.row r ψ G b hb i‖ ≤ ‖Programs.Outer.row r ψ G a le_rfl i‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
  intro j
  refine Fin.addCases (fun t => ?_) (fun t => ?_) j
  · simpa only [Programs.Outer.row, Fin.append_left, Fin.castLE_castLE, Fin.val_castLE] using
      norm_le_pi_norm (Programs.Outer.row r ψ G a le_rfl i) ((Fin.castLE hb t).castAdd a)
  · simpa only [Programs.Outer.row, Fin.append_right, Fin.castLE_castLE, Fin.val_castLE] using
      norm_le_pi_norm (Programs.Outer.row r ψ G a le_rfl i) (Fin.natAdd a (Fin.castLE hb t))

/-- Multiplying a cutoff register by its stored power recovers the original outer sum. -/
private theorem CutoffProgram.register_eq {M V J n a : ℕ} {P : PrimitiveProgram M V J}
    (A : CutoffProgram P) (j : ℕ) (c : Rows (J+1)) (ct : c 0 = ((j : ℝ)+1)⁻¹)
    (hc : ‖c‖ ≤ (j : ℝ)+1) (G G' : Fin n → Rows a)
    (hG : ∀ i b, G i b = ((j : ℝ)+1)^A.w b.val * G' i b)
    (hbnd : ∀ i, ‖Programs.Outer.row P.order (A.program.lineKernel c) G' a le_rfl i‖ ≤ (j : ℝ)+1) :
    ∀ b ≤ a, ∀ i, Programs.Outer.reg P.order (P.lineKernel (fun h => ((j : ℝ)+1)*c h.succ)) G b i =
      ((j : ℝ)+1)^A.w b * Programs.Outer.reg P.order (A.program.lineKernel c) G' b i := by
  let R := (j : ℝ)+1
  let s : Rows J := fun h => R*c h.succ
  change ∀ b ≤ a, ∀ i, Programs.Outer.reg P.order (P.lineKernel s) G b i =
    R^A.w b * Programs.Outer.reg P.order (A.program.lineKernel c) G' b i
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb i
    let X := Programs.Outer.row P.order (P.lineKernel s) G b hb
    let Y := Programs.Outer.row P.order (A.program.lineKernel c) G' b hb
    have hrow (i : Fin n) : X i = unpackRow A.w R (Y i) := by
      funext h
      refine Fin.addCases (fun u => ?_) (fun u => ?_) h
      · simpa only [X, Y, R, Programs.Outer.row, Fin.append_left, unpackRow, Fin.addCases_left,
          Fin.val_castLE] using
          hG i (Fin.castLE hb u)
      · simpa only [X, Y, R, Programs.Outer.row, Fin.append_right, unpackRow, Fin.addCases_right,
          Fin.val_castLE] using
          ih u u.isLt (u.isLt.le.trans hb) i
    have hterm (β : Fin (P.order b) → Fin n) :
        P.lineKernel s b (X i) (fun t => X (β t)) =
          R^A.w b * A.program.lineKernel c b (Y i) (fun t => Y (β t)) := by
      by_cases h : ∃ v, P.step b = .input v
      · obtain ⟨v,hv⟩ := h
        simp only [PrimitiveProgram.lineKernel, CutoffProgram.program, hv, A.input b v hv,
          pow_zero, one_mul]
      · let x : Rows (J+1) × Slots b (P.order b) := (c, Y i, fun t => Y (β t))
        have hy (i : Fin n) : ‖Y i‖ ≤ R :=
          (prefixRow_le (A.program.lineKernel c) G' hb i).trans (hbnd i)
        have hx : ‖x‖ ≤ R := by
          change max ‖c‖ (max ‖Y i‖ ‖fun t => Y (β t)‖) ≤ R
          have hR : 0 ≤ R := by positivity
          exact max_le hc (max_le (hy i) ((pi_norm_le_iff_of_nonneg hR).2
            fun t => hy (β t)))
        have he := A.spec b (fun v hv => h ⟨v,hv⟩) j x ct hx
        have hl₁ : P.lineKernel s b = P.kernel s b := by
          cases hs : P.step b with
          | input v => exact (h ⟨v,hs⟩).elim
          | register => simp only [PrimitiveProgram.lineKernel, hs]
          | matMul w t σ => simp only [PrimitiveProgram.lineKernel, hs]
        have hl₂ : A.program.lineKernel c b = A.kernel c b := by
          cases hs : P.step b with
          | input v => exact (h ⟨v,hs⟩).elim
          | register => simp only [PrimitiveProgram.lineKernel, CutoffProgram.program, hs]
          | matMul w t σ => simp only [PrimitiveProgram.lineKernel, CutoffProgram.program, hs]
        rw [hl₁, hl₂]
        simp only [hrow]
        exact he.symm
    rw [Programs.Outer.reg_of_le P.order (P.lineKernel s) G hb,
      Programs.Outer.reg_of_le P.order (A.program.lineKernel c) G' hb]
    change (∑ β : Fin (P.order b) → Fin n, P.lineKernel s b (X i) (fun t => X (β t))) / _ = _
    simp_rw [hterm]
    rw [← Finset.mul_sum, mul_div_assoc]
    rfl

/-- Both orientations of MatMul preserve the register scaling. -/
private theorem CutoffProgram.rows_eq {M V J n : ℕ} {P : PrimitiveProgram M V J}
    (A : CutoffProgram P) (j : ℕ) (c : Rows (J+1)) (ct : c 0 = ((j : ℝ)+1)⁻¹)
    (hc : ‖c‖ ≤ (j : ℝ)+1) (z : PrimitiveDraw M V n) (K : ℕ)
    (hbnd : ∀ k ≤ K, ∀ i, ‖A.program.rows k c z i‖ ≤ (j : ℝ)+1) (i : Fin n) :
    P.rows K (fun h => ((j : ℝ)+1)*c h.succ) z i = unpackRow A.w ((j : ℝ)+1) (A.program.rows K c z i) := by
  let R := (j : ℝ)+1
  let s : Rows J := fun h => R*c h.succ
  let G := P.gvars s z
  let G' := A.program.gvars c z
  have cols (k : ℕ) (hk : k ≤ K) : ∀ i b, G k i b = R ^ A.w b.val * G' k i b := by
    induction k with
    | zero =>
      intro i b
      exact b.elim0
    | succ k ih =>
      have hk' := (Nat.le_succ k).trans hk
      have hprev := ih hk'
      have hr := A.register_eq j c ct hc (G k) (G' k) hprev (hbnd k hk') k le_rfl
      intro i b
      rcases Fin.eq_castSucc_or_eq_last b with ⟨u,rfl⟩ | rfl
      · simpa only [G, G', PrimitiveProgram.gvars, Fin.snoc_castSucc, Fin.val_castSucc] using hprev i u
      · cases hs : P.step k with
        | register => simp [G,G', PrimitiveProgram.gvars, CutoffProgram.program, hs]
        | input v => simp [G,G', PrimitiveProgram.gvars, CutoffProgram.program, hs, A.input k v hs]
        | matMul w tr scale =>
          have sum_scale (u v : Fin n → ℝ) (t : ℝ) (h : ∀ b, u b = R^A.w k * v b) :
              (∑ b, u b) * t = R^A.w k * ((∑ b, v b) * t) := by
            rw [← mul_assoc, Finset.mul_sum]
            exact congrArg (fun z : ℝ => z*t) (Finset.sum_congr rfl fun b _ => h b)
          cases tr <;>
            simp only [G, G', PrimitiveProgram.gvars, CutoffProgram.program, hs, Bool.false_eq_true,
              if_false, if_true, Fin.snoc_last, Ops.linear_apply, Ops.linearT_apply] <;>
            apply sum_scale <;> intro b <;> rw [hr b] <;>
            simp only [G', CutoffProgram.program, R] <;> ring
  have hG := cols K le_rfl
  have hreg := A.register_eq j c ct hc (G K) (G' K) hG (hbnd K le_rfl)
  funext b
  refine Fin.addCases (fun u => ?_) (fun u => ?_) b
  · simpa only [G, G', R, s, PrimitiveProgram.rows, Programs.Outer.row, Fin.append_left, unpackRow,
      Fin.addCases_left, Fin.val_castLE] using hG i (Fin.castLE le_rfl u)
  · simpa only [G, G', R, s, CutoffProgram.program, PrimitiveProgram.rows, Programs.Outer.row,
      Fin.append_right, unpackRow, Fin.addCases_right, Fin.val_castLE] using hreg u u.isLt.le i

/-- A high empirical moment bounds the largest row of an execution with convergent inputs. -/
private theorem cutoff_row_bound {J : ℕ} (P : PrimitiveProgram H (d+1) J) (k : ℕ)
    (c : (n : ℕ) → Draw H d n → Rows J)
    (hc : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => c n (z n)) atTop (𝓝 0))
    {a : ℝ} (ha : 0 < a) :
    ∀ᵐ z ∂widthLaw H d, ∀ᶠ n in atTop, ∀ i, ‖P.rows k (c n (z n)) (z n) i‖ ≤ (n : ℝ)^a := by
  obtain ⟨q,hq⟩ := exists_nat_gt (2/a)
  let F := fun x : Rows (k+k) => ‖x‖ ^ (q+1)
  let v := P.encoded.ketAvg F 0
  have hZ := fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n
  obtain ⟨L,m,hF⟩ := Programs.NoRank.pl_normPow (k+k) (q+1)
  filter_upwards [nexort_ae P k hZ (θ := fun n z => c n (z n)) hc] with z hz
  have hlim := (hz F L m hF).eventually (Iio_mem_nhds (show v < v+1 by linarith))
  filter_upwards [hlim, tendsto_natCast_atTop_atTop.eventually_ge_atTop (v+1),
    eventually_ge_atTop (1 : ℕ)] with n hn hv hwidth i
  have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hwidth
  have hp := zero_lt_one.trans_le h1
  have hsum := (div_le_iff₀ hp).1 (show (∑ j, F (P.rows k (c n (z n)) (z n) j)) / n ≤ (n : ℝ)
    from hn.le.trans hv)
  have hterm := Finset.single_le_sum (s := Finset.univ) (f := fun j => F (P.rows k (c n (z n)) (z n) j))
    (fun j _ => pow_nonneg (norm_nonneg _) _) (Finset.mem_univ i)
  apply (pow_le_pow_iff_left₀ (norm_nonneg _) (Real.rpow_nonneg hp.le _) (Nat.succ_ne_zero q)).mp
  calc
    _ ≤ (n : ℝ) * n := hterm.trans hsum
    _ = (n : ℝ)^(2 : ℝ) := by rw [Real.rpow_two, pow_two]
    _ ≤ (n : ℝ)^(a * ((q+1 : ℕ) : ℝ)) := by
      apply Real.rpow_le_rpow_of_exponent_le h1
      push_cast
      nlinarith [(div_lt_iff₀ ha).mp hq]
    _ = _ := Real.rpow_mul_natCast hp.le _ _

/-- The only unbounded input to a completed training program is the initial Gaussian readout. -/
private theorem gaussian_baseline_program_tail (hi : p.InitStable) (ho : p.outInit < 1)
    (A : TrainingReadout H d B) (η : ℝ) :
    Rate.SummableRate (fun n => primitiveLaw H (d+1) n {z |
      (n : ℝ) < A.P.avg (fun row => row A.coord) (A.inputs η n (E.externalBaseline p z)) z}) := by
  classical
  obtain ⟨Q⟩ := cutoffProgram_exists A.P
  let w : ℕ := Fin.addCases (fun h : Fin A.K => Q.w h.val) (fun h : Fin A.K => Q.w h.val) A.coord
  let a := 1 / (2 * ((w : ℝ)+1))
  have ha : 0 < a := by
    dsimp [a]
    positivity
  let j (n : ℕ) := ⌈(n : ℝ)^a⌉₊
  let R (n : ℕ) := (j n : ℝ)+1
  have hR₁ (n) : 1 ≤ R n := by
    dsimp only [R]
    linarith [Nat.cast_nonneg (α := ℝ) (j n)]
  have hRp (n) : 0 < R n := zero_lt_one.trans_le (hR₁ n)
  have hlow (n : ℕ) : (n : ℝ)^a ≤ R n := (Nat.le_ceil _).trans (le_add_of_nonneg_right zero_le_one)
  let s (n : ℕ) (z : Draw H d n) := A.inputs η n (E.externalBaseline p z)
  let c (n : ℕ) (z : Draw H d n) : Rows (A.J+1) := Fin.cons (R n)⁻¹ (fun h => s n z h / R n)
  have hsm (n) : Measurable (s n) := by
    apply measurable_pi_iff.2
    intro h
    change Measurable (fun z : Draw H d n => (A.slot h).value η n (E.externalBaseline p z))
    cases A.slot h with
    | baseline b => simpa only [TrainingScalar.value, externalBaseline, if_pos ho] using E.measurable_initial_logit p b (n := n)
    | rate => exact measurable_const
    | power => exact measurable_const
  have hm (n : ℕ) : MeasurableSet {z : Draw H d n | (n : ℝ) < A.P.avg (fun row => row A.coord) (s n z) z} := by
    have hr := (Programs.OuterRate.measurable_primitive_rows A.P A.K n).comp (measurable_id.prodMk (hsm n))
    exact measurableSet_lt measurable_const ((Finset.measurable_fun_sum Finset.univ fun i _ =>
      (measurable_pi_apply A.coord).comp ((measurable_pi_apply i).comp hr)).div_const _)
  apply (ProgramsAS.summable_iff_ae_product (μ := primitiveLaw H (d+1)) hm).1
  let b := a/2
  have hb : 0 < b := half_pos ha
  have hpows := (tendsto_rpow_atTop hb).comp tendsto_natCast_atTop_atTop
  have hrpow := (tendsto_rpow_atTop ha).comp tendsto_natCast_atTop_atTop
  have hzpow := (tendsto_rpow_neg_atTop hb).comp tendsto_natCast_atTop_atTop
  have hc : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => c n (z n)) atTop (𝓝 0) := by
    let S : Schedule B := ⟨η, fun _ _ _ => 0, fun _ _ => Blocks.PLx.const _⟩
    filter_upwards [E.initial_logit_subpower p hi S hb] with z hz
    apply tendsto_pi_nhds.2
    intro h
    refine Fin.cases ?_ (fun u => ?_) h
    · change Tendsto (fun n => (R n)⁻¹) atTop (𝓝 0)
      exact tendsto_inv_atTop_zero.comp (tendsto_atTop_mono hlow hrpow)
    · change Tendsto (fun n => s n (z n) u / R n) atTop (𝓝 0)
      refine squeeze_zero_norm' ?_ hzpow
      filter_upwards [hz, hpows.eventually_ge_atTop |η|, hpows.eventually_ge_atTop 1,
        eventually_ge_atTop (1 : ℕ)] with n hn hη hunit hn₁
      have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
      have hpos := zero_lt_one.trans_le h1
      have hs : |s n (z n) u| ≤ (n : ℝ)^b := by
        change |(A.slot u).value η n (E.externalBaseline p (z n))| ≤ _
        cases A.slot u with
        | baseline h =>
          simpa only [TrainingScalar.value, externalBaseline, if_pos ho, ← Real.norm_eq_abs] using
            (norm_le_pi_norm (logits E.φ E.data (initial p (z n))) h).trans hn
        | rate => exact hη
        | power e he =>
          rw [TrainingScalar.value, abs_of_nonneg (Real.rpow_nonneg hpos.le (-e))]
          exact (Real.rpow_le_one_of_one_le_of_nonpos h1 (neg_nonpos.mpr he)).trans hunit
      rw [Real.norm_eq_abs, abs_div, abs_of_pos (hRp n)]
      calc
        _ ≤ (n : ℝ)^b / (n : ℝ)^a := div_le_div₀ (Real.rpow_nonneg hpos.le _) hs
          (Real.rpow_pos_of_pos hpos _) (hlow n)
        _ = (n : ℝ)^(-b) := by
          rw [← Real.rpow_sub hpos]
          congr 1
          dsimp [b]
          ring
  have hrows (k : Fin (A.K+1)) := cutoff_row_bound Q.program k c hc ha
  filter_upwards [ae_all_iff.2 hrows, hc] with z hz hcz
  have hcn := (hcz.norm).eventually (Iio_mem_nhds (by simp : ‖(0 : Rows (A.J+1))‖ < 1))
  filter_upwards [Filter.eventually_all.2 hz, hcn, hrpow.eventually_ge_atTop 2,
    eventually_ge_atTop (1 : ℕ)] with n hn hsmall hlarge hn₁
  have hpos : 0 < (n : ℝ) := Nat.cast_pos.mpr hn₁
  have hbnd (k : ℕ) (hk : k ≤ A.K) (i : Fin n) : ‖Q.program.rows k (c n (z n)) (z n) i‖ ≤ R n :=
    (hn ⟨k,Nat.lt_succ_of_le hk⟩ i).trans (hlow n)
  have hsc : (fun h : Fin A.J => R n * c n (z n) h.succ) = s n (z n) := by
    funext h
    simp only [c, Fin.cons_succ]
    field_simp [(hRp n).ne']
  have hbound (i : Fin n) : A.P.rows A.K (s n (z n)) (z n) i A.coord ≤ (R n)^(w+1) := by
    have hrow := Q.rows_eq (j n) (c n (z n)) (by simp [c,R])
      (hsmall.le.trans (hR₁ n)) (z n) A.K hbnd i
    change A.P.rows A.K (fun h => R n * c n (z n) h.succ) _ i = _ at hrow
    rw [hsc] at hrow
    rw [hrow, pow_succ]
    apply mul_le_mul_of_nonneg_left _ (pow_nonneg (hRp n).le w)
    exact (le_abs_self _).trans ((norm_le_pi_norm (Q.program.rows A.K (c n (z n)) (z n) i) A.coord).trans
      (hbnd A.K le_rfl i))
  have hupper : R n ≤ (n : ℝ)^(a*2) := by
    have hceil := Nat.ceil_lt_add_one (Real.rpow_nonneg hpos.le a)
    have hlarge' : (2 : ℝ) ≤ (n : ℝ)^a := hlarge
    have hsq := mul_nonneg (sub_nonneg.mpr hlarge') (by positivity : 0 ≤ (n : ℝ)^a+1)
    dsimp [R,j]
    rw [Real.rpow_mul hpos.le, Real.rpow_two]
    nlinarith
  have hent : (R n)^(w+1) ≤ (n : ℝ) := calc
    _ ≤ ((n : ℝ)^(a*2))^(w+1) := pow_le_pow_left₀ (hRp n).le hupper _
    _ = _ := by
      have he : a*2*((w+1 : ℕ) : ℝ) = 1 := by
        push_cast
        dsimp [a]
        field_simp [ne_of_gt (by positivity : 0 < (w : ℝ)+1)]
        all_goals ring
      rw [← Real.rpow_mul_natCast hpos.le, he, Real.rpow_one]
  apply not_lt.mpr
  apply (div_le_iff₀ hpos).2
  simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] using
    Finset.sum_le_sum (s := Finset.univ) (fun i _ => (hbound i).trans hent)

/-- Away from an external baseline, deterministic scalar convergence suffices at a fixed tolerance. -/
private theorem zero_baseline_program_tail (A : TrainingReadout H d B) (η : ℝ) :
    Rate.SummableRate (fun n => primitiveLaw H (d+1) n {z |
      (n : ℝ) < A.P.avg (fun row => row A.coord) (A.inputs η n 0) z}) := by
  let μ := primitiveLaw H (d+1)
  let c := A.center η
  let v := A.P.encoded.ketAvg (fun row => row A.coord) c
  obtain ⟨L,q,hq⟩ := Blocks.PLx.coord A.coord
  have hc (j : Fin A.J) : Rate.CvI Rate.SummableRate μ
      (fun n _ => A.inputs η n 0 j) (c j) :=
    ProgramsAS.CvI.of_tendsto (μ := μ) Rate.rateIdeal_summableRate
      (trainingScalar_tendsto (tendsto_const_nhds (x := η)) (A.slot j))
  have hcv := nexort_complete A.P hq (fun n => MeasurePreserving.id (μ n)) hc
  apply Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) _ (hcv 1 one_pos)
  filter_upwards [tendsto_natCast_atTop_atTop.eventually_ge_atTop (v+1)] with n hn
  apply measure_mono
  intro z (hz : (n : ℝ) < _)
  change 1 ≤ |A.P.avg (fun row => row A.coord) (A.inputs η n 0) z - v|
  exact (by linarith : 1 ≤ A.P.avg (fun row => row A.coord) (A.inputs η n 0) z - v).trans
    (le_abs_self _)

/-- The exceptional one-width laws for an empirical moment of the normalized registers are summable. -/
private theorem normalized_row_moment_tail (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) (post : Bool)
    {s : ℝ} (hs : 0 ≤ s) (hl : ∀ j ≤ l, s ≤ p.radius j.castSucc) (a : Fin B) (k : ℕ) :
    Rate.SummableRate (fun n => primitiveLaw H (d+1) n
      {z | (n : ℝ)^2 < ∑ i, (E.normalized_row_size p S t l post s a z i)^k}) := by
  classical
  let e := fun m : Fin (H+1) => if m = l then s else 0
  have he (m) : 0 ≤ e m := by by_cases h : m = l <;> simp [e, h, hs]
  have hle (m j : Fin (H+1)) (hj : j ≤ m) : e m ≤ p.radius j.castSucc := by
    by_cases hm : m = l
    · subst m
      simpa only [e, if_pos rfl] using hl j hj
    · simpa only [e, if_neg hm] using hb.1 j.castSucc
  let F := fun x : TrainingSite H d B → ℝ => |x (.feature post l a)| +
    |x (.initialFeature post l a)| + |x (.increment post l a)| + |x .noise| + |x .outputStep|
  have hF : Clip.MuKernelPL (fun x _ => F x ^ k) := by
    intro m x y hx hy
    have hA (j) : Blocks.PLx (fun w => |x j w|) := by
      obtain ⟨L,q,hq⟩ := hx j
      refine ⟨L,q,fun u v => ?_⟩
      exact (abs_abs_sub_abs_le_abs_sub (x j u) (x j v)).trans (hq u v)
    have hf : Blocks.PLx (fun w => F (fun j => x j w)) :=
      ((((hA _).add (hA _)).add (hA _)).add (hA _)).add (hA _)
    induction k with
    | zero => simpa only [pow_zero] using (Blocks.PLx.const (n := m) 1)
    | succ k ih => simpa only [pow_succ] using ih.mul hf
  obtain ⟨A,hA⟩ := E.normalized_single_readout p hi hg hb S t e he hle (fun x => F x ^ k) hF
  have htail : Rate.SummableRate (fun n => primitiveLaw H (d+1) n {z |
      (n : ℝ) < A.P.avg (fun row => row A.coord) (A.inputs S.η n (E.externalBaseline p z)) z}) := by
    by_cases ho : p.outInit < 1
    · exact E.gaussian_baseline_program_tail p hi ho A S.η
    · simpa only [externalBaseline, if_neg ho] using zero_baseline_program_tail A S.η
  apply Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) _ htail
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hpos : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hexp : 1 + p.radius (Fin.last (H+1)) = p.a (Fin.last (H+1)) + p.c (Fin.last (H+1)) := by
    rw [AbcdParam.radius, if_neg (show (Fin.last (H+1)).val ≠ 0 from Nat.succ_ne_zero H)]
    ring
  apply measure_mono
  intro z hz
  change (n : ℝ) < A.P.avg _ _ z
  rw [hA S.η n z (E.externalBaseline p z) hn (fun _ _ _ => rfl)]
  apply (lt_div_iff₀ hpos).2
  have hinit (i : Fin n) : (n : ℝ)^p.outInit * |initial p z (.output i)| = |Edge.noise z (.output i)| := by
    change (n : ℝ)^p.outInit * |(n : ℝ)^(-p.outInit) * Edge.noise z (.output i)| = _
    rw [abs_mul, abs_of_pos (Real.rpow_pos_of_pos hpos _), ← mul_assoc,
      ← Real.rpow_add hpos, add_neg_cancel, Real.rpow_zero, one_mul]
  have hrow (i : Fin n) : F (E.trainingRow p S t e z i) = E.normalized_row_size p S t l post s a z i := by
    simp only [F, trainingRow, normalized_row_size, e, if_pos rfl, ite_true, abs_mul,
      abs_of_pos (Real.rpow_pos_of_pos hpos _), hinit, hexp]
  change (n : ℝ) * n < ∑ i, F (E.trainingRow p S t e z i)^k
  simpa only [hrow, ← pow_two] using
    (show (n : ℝ)^2 < ∑ i, (E.normalized_row_size p S t l post s a z i)^k from hz)

/-- Borel–Cantelli and a high empirical moment control every neuron on the width product. -/
private theorem normalized_row_envelope (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) (post : Bool)
    {s ε : ℝ} (hs : 0 ≤ s) (hl : ∀ j ≤ l, s ≤ p.radius j.castSucc) (hε : 0 < ε) :
    ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ i : Fin n,
      let W := E.weights p S t (z n)
      let W₀ := initial p (z n)
      (∀ a, |E.feature post l W i a| ≤ (n : ℝ) ^ ε ∧
        |E.feature post l W₀ i a| ≤ (n : ℝ) ^ ε ∧
        |E.feature post l W i a - E.feature post l W₀ i a| ≤ (n : ℝ) ^ (ε-s)) ∧
      |W₀ (.output i)| ≤ (n : ℝ) ^ (ε-p.outInit) ∧
      |W (.output i) - W₀ (.output i)| ≤
        (n : ℝ) ^ (ε-1-p.radius (Fin.last (H+1))) := by
  obtain ⟨k, hk⟩ := exists_nat_gt (2/ε)
  have hpow : 2 ≤ ε * ((k+1 : ℕ) : ℝ) := by
    have hk' := (div_lt_iff₀ hε).mp hk
    push_cast
    nlinarith
  let R := fun a n (z : Draw H d n) i => E.normalized_row_size p S t l post s a z i
  have hm (a : Fin B) : ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      (∑ i, (R a n (z n) i)^(k+1)) ≤ (n : ℝ)^2 := by
    let A := fun n => {z : Draw H d n | (n : ℝ)^2 < ∑ i, (R a n z i)^(k+1)}
    have ht := E.normalized_row_moment_tail p hi hg hb S t l post hs hl a (k+1)
    have hav := ProgramsAS.ae_eventually_of_summable (A := A) ht (widthLaw H d)
      (fun n z => z n) (fun n => measurable_pi_apply n)
      (fun n => Measure.infinitePi_map_eval (fun m => primitiveLaw H (d+1) m) n)
    exact hav.mono fun z hz => hz.mono fun n hn => le_of_not_gt hn
  obtain ⟨a₀, _, _⟩ := E.nonzero
  filter_upwards [ae_all_iff.2 hm] with z hz
  filter_upwards [eventually_all.2 hz, eventually_ge_atTop (1 : ℕ)] with n hn hwidth i
  have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hwidth
  have hpos : 0 < (n : ℝ) := zero_lt_one.trans_le h1
  have hR (a : Fin B) : R a n (z n) i ≤ (n : ℝ)^ε := by
    have hnn (j : Fin n) : 0 ≤ R a n (z n) j := by
      dsimp [R, normalized_row_size]
      positivity
    have hsum := Finset.single_le_sum (s := Finset.univ) (f := fun j => (R a n (z n) j)^(k+1))
      (fun j _ => pow_nonneg (hnn j) _) (Finset.mem_univ i)
    have hle : (n : ℝ)^(2 : ℕ) ≤ ((n : ℝ)^ε)^(k+1) := calc
      _ = (n : ℝ)^(2 : ℝ) := (Real.rpow_two _).symm
      _ ≤ (n : ℝ)^(ε * ((k+1 : ℕ) : ℝ)) := Real.rpow_le_rpow_of_exponent_le h1 hpow
      _ = _ := Real.rpow_mul_natCast hpos.le _ _
    exact (pow_le_pow_iff_left₀ (hnn i) (Real.rpow_nonneg hpos.le _) (Nat.succ_ne_zero k)).mp
      (hsum.trans ((hn a).trans hle))
  let W := E.weights p S t (z n)
  let V := initial p (z n)
  let x := E.feature post l W i
  let y := E.feature post l V i
  let o := 1 + p.radius (Fin.last (H+1))
  have h (a : Fin B) : |x a| + |y a| + (n : ℝ)^s * |x a - y a| +
      (n : ℝ)^p.outInit * |V (.output i)| +
      (n : ℝ)^o * |W (.output i) - V (.output i)| ≤ (n : ℝ)^ε := hR a
  have scaled (u v : ℝ) (hv : (n : ℝ)^u * |v| ≤ (n : ℝ)^ε) : |v| ≤ (n : ℝ)^(ε-u) := by
    rw [Real.rpow_sub hpos]
    exact (le_div_iff₀ (Real.rpow_pos_of_pos hpos u)).2 (by simpa only [mul_comm] using hv)
  have hW : 0 ≤ (n : ℝ)^o * |W (.output i) - V (.output i)| := by positivity
  have hV : 0 ≤ (n : ℝ)^p.outInit * |V (.output i)| := by positivity
  have hxy (a : Fin B) : 0 ≤ (n : ℝ)^s * |x a-y a| := by positivity
  refine ⟨fun a => ⟨?_, ?_, scaled s _ ?_⟩, scaled p.outInit _ ?_, ?_⟩
  · linarith only [h a, abs_nonneg (y a), hxy a, hV, hW]
  · linarith only [h a, abs_nonneg (x a), hxy a, hV, hW]
  · linarith only [h a, abs_nonneg (x a), abs_nonneg (y a), hV, hW]
  · linarith only [h a₀, abs_nonneg (x a₀), abs_nonneg (y a₀), hxy a₀, hW]
  · rw [sub_sub]
    apply scaled o
    linarith only [h a₀, abs_nonneg (x a₀), abs_nonneg (y a₀), hxy a₀, hV]

/-- Replacing the two factors in a Gram entry costs one small displacement per summand. -/
private theorem gram_entry_bound {n : ℕ} (x y : Fin n → Fin B → ℝ) {M D : ℝ}
    (hM : 0 ≤ M) (hD : 0 ≤ D)
    (h : ∀ i a, |x i a| ≤ M ∧ |y i a| ≤ M ∧ |x i a - y i a| ≤ D) (a b : Fin B) :
    |(∑ i, (x i a * x i b - y i a * y i b)) / n| ≤ 2 * M * D := by
  apply Programs.Univ.abs_avg_le (by positivity)
  intro i
  calc
    _ = |(x i a - y i a) * x i b + y i a * (x i b - y i b)| := by congr 1 <;> ring
    _ ≤ _ := abs_add_le _ _
    _ ≤ D * M + M * D := by
      simp only [abs_mul]
      exact add_le_add (mul_le_mul (h i a).2.2 (h i b).1 (abs_nonneg _) hD)
        (mul_le_mul (h i a).2.1 (h i b).2.2 (abs_nonneg _) hM)
    _ = _ := by ring

/-- Vanishing prefix scales freeze features and their data-by-data Gram matrices [eq:Zzt]. -/
theorem fixes_before_active (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l : Fin (H+1)) (hr : ∀ j : Fin (H+1), j ≤ l → 0 < p.radius j.castSucc) :
    ∀ post kernel, E.Fixes p post kernel l := by
  classical
  let I := Finset.Iic l
  have hI : I.Nonempty := ⟨l, Finset.mem_Iic.mpr le_rfl⟩
  let s := I.inf' hI (fun j => p.radius j.castSucc)
  have hs : 0 < s := (Finset.lt_inf'_iff (f := fun j : Fin (H+1) => p.radius j.castSucc) hI).2
    fun j hj => hr j (Finset.mem_Iic.mp hj)
  have hl (j : Fin (H+1)) (hj : j ≤ l) : s ≤ p.radius j.castSucc :=
    Finset.inf'_le _ (Finset.mem_Iic.mpr hj)
  let ε := s / 4
  have hε : 0 < ε := div_pos hs (by norm_num)
  intro post kernel S t
  filter_upwards [E.normalized_row_envelope p hi hg hb S t l post hs.le hl hε] with z hz
  let x (n : ℕ) := E.feature post l (E.weights p S t (z n))
  let y (n : ℕ) := E.feature post l (initial p (z n))
  cases kernel with
  | false =>
    have hexp : ε-s < 0 := by
      dsimp [ε]
      linarith
    have hd := (AdamSdeLimit.tendsto_nat_rpow_zero hexp).pow 2
    apply squeeze_zero' (Eventually.of_forall fun n => by
      change 0 ≤ (∑ i, ∑ a, (x n i a - y n i a)^2) / ((n : ℝ) * B)
      positivity) _ (by simpa using hd)
    filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
    obtain ⟨a, _, _⟩ := E.nonzero
    have hB : 0 < B := (Nat.zero_le a.val).trans_lt a.isLt
    change (∑ i, ∑ b, (x n i b - y n i b)^2) / ((n : ℝ) * B) ≤ ((n : ℝ)^(ε-s))^2
    apply (div_le_iff₀ (by positivity)).2
    calc
      _ ≤ ∑ _ : Fin n, ∑ _ : Fin B, ((n : ℝ)^(ε-s))^2 := by
        exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun b _ =>
          (sq_abs _).symm.le.trans (pow_le_pow_left₀ (abs_nonneg _) ((hn i).1 b).2.2 2)
      _ = _ := by simp [mul_comm, mul_left_comm, mul_assoc]
  | true =>
    have hexp : ε+(ε-s) < 0 := by
      dsimp [ε]
      linarith
    have hd := (tendsto_const_nhds (x := (2 : ℝ))).mul (AdamSdeLimit.tendsto_nat_rpow_zero hexp)
    have entry (a b : Fin B) :
        Tendsto (fun n => (∑ i, (x n i a * x n i b - y n i a * y n i b)) / n) atTop (𝓝 0) := by
      apply squeeze_zero_norm' _ (by simpa only [mul_zero] using hd)
      filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
      have hpos : 0 < (n : ℝ) := by exact_mod_cast hnpos
      rw [Real.norm_eq_abs, Real.rpow_add hpos, ← mul_assoc]
      exact gram_entry_bound (x n) (y n) (Real.rpow_nonneg hpos.le _)
        (Real.rpow_nonneg hpos.le _) (fun i => (hn i).1) a b
    change Tendsto (fun n => ∑ a, ∑ b, ((∑ i, (x n i a * x n i b -
      y n i a * y n i b)) / n)^2) atTop (𝓝 0)
    simpa using tendsto_finsetSum Finset.univ (fun a _ =>
      tendsto_finsetSum Finset.univ (fun b _ => (entry a b).pow 2))

/-- Normalized forward increments give bounded features and logits [eq:Zdelh, eq:delflimit]. -/
theorem bounded_forward_training (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.StableTraining p := by
  intro S t
  constructor
  · have hcoord (a : Fin B) : BoundedScale (fun _ z => E.f p S t z a - E.f p S 0 z a) := by
      have h₁ := E.trainingTest_tight p hi hg hb S t (.readoutStep a)
      have h₂ := E.trainingTest_tight p hi hg hb S t (.transport a)
      apply Programs.Tight.mono _ (Programs.Tight.add h₁ h₂)
      filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn z
      have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have hpow (e : ℝ) (he : e ≤ 0) (v : ℝ) : |(n : ℝ) ^ e * v| ≤ |v| := by
        rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
        exact mul_le_of_le_one_left (abs_nonneg v) (Real.rpow_le_one_of_one_le_of_nonpos hn' he)
      rw [E.logit_change_eq p S t hn z a]
      exact (abs_add_le _ _).trans (add_le_add (hpow _ (neg_nonpos.mpr (hb.1 _)) _)
        (hpow _ (by linarith [hb.2.1]) _))
    apply Programs.Tight.mono _ (Programs.Tight.sum Finset.univ (fun a _ => hcoord a))
    filter_upwards with n z
    rw [abs_of_nonneg (norm_nonneg _)]
    apply (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2
    intro a
    change ‖E.f p S t z a - E.f p S 0 z a‖ ≤ _
    rw [Real.norm_eq_abs]
    exact Finset.single_le_sum (f := fun b => |E.f p S t z b - E.f p S 0 z b|)
      (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
  · intro post l
    by_cases ho : p.outInit < 1
    · have hr : 0 < p.r := by linarith [hb.2.1]
      have hprefix (j : Fin (H+1)) (_ : j ≤ l) : 0 < p.radius j.castSucc :=
        hr.trans_le (Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j))
      have h : ∀ᵐ z ∂widthLaw H d,
          Tendsto (fun n => E.movement p post false S t l n (z n)) atTop (𝓝 0) :=
        E.fixes_before_active p hi hg hb l hprefix post false S t
      exact ⟨1, zero_lt_one, h.mono fun _ hz =>
        ((tendsto_order.1 hz).2 1 zero_lt_one).mono fun _ hn => hn.le⟩
    · obtain ⟨A,hA⟩ := E.normalized_training_readout p hi hg hb S t (.displacement post l)
      have hc : Tendsto (fun n => A.inputs S.η n 0) atTop (𝓝 (A.center S.η)) :=
        tendsto_pi_nhds.2 fun j => trainingScalar_tendsto tendsto_const_nhds (A.slot j)
      let m := A.P.encoded.ketAvg (fun row => row A.coord) (A.center S.η)
      refine ⟨|m|+1, by positivity, ?_⟩
      filter_upwards [trainingReadout_ae A hc] with z hz
      have hu := (tendsto_order.1 hz).2 (|m|+1) (show m < |m|+1 by linarith [le_abs_self m])
      filter_upwards [eventually_gt_atTop (0 : ℕ), hu] with n hn hupper
      have he := hA S.η n (z n) 0 hn (fun _ _ _ => by rw [externalBaseline, if_neg ho])
      exact he.symm.le.trans hupper.le

/-- Reverse-mode scaling bounds every gradient presented to Q [eqn:dx, eq:ZhatW]. -/
theorem bounded_optimizer_inputs (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (S : Schedule B) (s : ℕ) (l : Layer H) : BoundedScale (E.gradSize p S s l) := by
  exact E.trainingTest_tight p hi hg hb S s (.gradient l)

/-- The uniform local P73 estimate makes the ket continuous in the learning rate. -/
private theorem trainingKet_continuous (A : TrainingReadout H d B) :
    Continuous (fun η => A.P.encoded.ketAvg (fun row => row A.coord) (A.center η)) := by
  let P := A.P.encoded
  let f := fun row : Rows (A.K+A.K) => row A.coord
  obtain ⟨L,k,hf⟩ := Blocks.PLx.coord A.coord
  have hcenter : Continuous A.center := by
    apply continuous_pi
    intro j
    change Continuous (fun η => (A.slot j).limit η)
    cases A.slot j with
    | baseline a => exact continuous_const
    | rate => exact continuous_id
    | power e he => exact continuous_const
  suffices hk : Continuous (fun c => P.ketAvg f c) by exact hk.comp hcenter
  apply Metric.continuous_iff.2
  intro c ε hε
  obtain ⟨δ,hδ,hbad⟩ := local_avg_invSq P hf c (ε/2) (half_pos hε)
  refine ⟨δ,hδ,?_⟩
  intro c' hc'
  let M := (H+1)+(d+1)
  let μ := Measure.infinitePi (fun n => Programs.matsLaw M n)
  have hW (n : ℕ) := measurePreserving_eval_infinitePi (Programs.matsLaw M) n
  let bad := fun n => {W : Programs.Idx M n → ℝ | ∃ u : Rows A.J, ‖u-c‖ < δ ∧
    ε/2 ≤ |P.avg f u n W - P.ketAvg f c|}
  have htail := ProgramsAS.ae_eventually_of_summable (A := bad)
    (Rate.invSq_summable (fun _ => prob_le_one) hbad) μ (fun n z => z n)
    (fun n => (hW n).measurable) (fun n => (hW n).map_eq)
  have hlim := avg_ae_of_ae_scalars P hf hW (θ := fun _ _ => c')
    (ae_of_all μ fun _ => tendsto_const_nhds)
  obtain ⟨z,hz,hz'⟩ := (htail.and hlim).exists
  have hbound : ∀ᶠ n in atTop, |P.avg f c' n (z n) - P.ketAvg f c| ≤ ε/2 := by
    filter_upwards [hz] with n hn
    exact (lt_of_not_ge fun h => hn ⟨c', by simpa only [dist_eq_norm] using hc', h⟩).le
  rw [Real.dist_eq]
  exact (le_of_tendsto (hz'.sub_const (P.ketAvg f c)).abs hbound).trans_lt (half_lt_self hε)

private def slopeEnergy (a : Fin B) (k : ℕ) : ℝ :=
  ∫ y, deriv E.φ (E.initDeviation a k * y) ^ 2 ∂gaussianReal 0 1

/-- A ReLU asymptote rules out constant activation, so each positive-variance Gaussian sees a slope. -/
private theorem slopeEnergy_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (k : ℕ) :
    0 < E.slopeEnergy a k := by
  have hder : ∃ x, deriv E.φ x ≠ 0 := by
    by_contra! hz
    obtain ⟨δ,hδ,h⟩ := E.activation.asymptote
    obtain ⟨b,hb,hb'⟩ := h (1/4) (by norm_num)
    have h₀ := hb' (b/2) (half_pos hb) (half_lt_self hb) 0
    have h₁ := hb' (b/2) (half_pos hb) (half_lt_self hb) 1
    rw [is_const_of_deriv_eq_zero E.activation.diff hz (1 / (b/2)) (0 / (b/2))] at h₁
    simp only [max_self, Real.zero_rpow hδ.ne'] at h₀
    simp only [max_eq_left zero_le_one, Real.one_rpow] at h₁
    linarith [(abs_lt.mp h₀).2, (abs_lt.mp h₁).1]
  obtain ⟨x,hx⟩ := hder
  have hs := E.initDeviation_pos a ha k
  have hpl : Soundness.PL1 (deriv E.φ) := by
    obtain ⟨L,r,h⟩ := E.activation.derivative
    exact ⟨L,r,fun u v => by simpa [Pi.norm_def, Real.norm_eq_abs] using h (fun _ => u) (fun _ => v)⟩
  apply gaussian_sq_pos (y := x / E.initDeviation a k)
    (hpl.continuous.comp (continuous_const.mul continuous_id))
    ((hpl.sq.memLp_scale _ 1).integrable one_le_two)
  have harg : E.initDeviation a k * (x / E.initDeviation a k) = x := by
    field_simp [hs.ne'] <;> ring
  change deriv E.φ (E.initDeviation a k * (x / E.initDeviation a k)) ≠ 0
  rw [harg]
  exact hx

/-- The summable forward test holds along the draws used by the training experiment. -/
private theorem init_column_ae (hi : p.InitStable) (a : Fin B) (k : ℕ) (hk : k ≤ H)
    {G : ℝ → ℝ} (hG : Blocks.PLx (fun u : Rows 1 => G (u 0))) :
    ∀ᵐ z ∂widthLaw H d, Tendsto
      (fun n : ℕ => (∑ i, G (preact E.φ E.data (initial p (z n)) k a i)) / n) atTop
      (𝓝 (∫ y, G (E.initDeviation a k * y) ∂gaussianReal 0 1)) :=
  ProgramsAS.ae_tendsto_of_summable (E.init_column_cvI p hi.1 a k hk hG)
    (widthLaw H d) (fun n z => z n)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
    (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)

/-- Empirical squared sensitivity in the units of the initialization readout. -/
private def frozenBackEnergy (a : Fin B) (k : ℕ) : Observable H d := fun n z =>
  (∑ i, ((n : ℝ) ^ p.outInit * sensitivity E.φ E.data (initial p z) k a i) ^ 2) / n

/-- The terminal gate multiplies its slope by the original standard Gaussian coordinate. -/
private theorem terminal_gate_row (a : Fin B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (i : Fin n) :
    (n : ℝ) ^ p.outInit * sensitivity E.φ E.data (initial p z) H a i =
      z.1 i (Fin.last d) * deriv E.φ (preact E.φ E.data (initial p z) H a i) := by
  have hp : 0 < (n : ℝ) := by exact_mod_cast hn
  simp only [sensitivity, Nat.sub_self, upstream]
  change (n : ℝ) ^ p.outInit * (((n : ℝ) ^ (-p.outInit) * _) * _) = _
  rw [mul_assoc ((n : ℝ) ^ (-p.outInit)), ← mul_assoc, ← Real.rpow_add hp,
    add_neg_cancel, Real.rpow_zero, one_mul]
  rfl

/-- The terminal μ adjoint represents the normalized last gate for every stable initialization. -/
private theorem terminal_gate_readout (hi : p.InitStable) (a : Fin B) :
    ∃ A : Readout H d, ∀ n, 0 < n → ∀ z, A.eval z = E.frozenBackEnergy p a H n z := by
  let q := AbcdParam.mup (H+1)
  have hq : q.InitStable :=
    ((AbcdParam.uniform_unique q (s := 0) (by norm_num) (by norm_num)).mpr
      ⟨0, by simp [q, AbcdParam.mup, AbcdParam.shift]⟩).1
  have hscale (l : Fin (H+1)) : p.a l.castSucc + p.b l.castSucc =
      q.a l.castSucc + q.b l.castSucc := (hi.1 l).trans (hq.1 l).symm
  have hin : p.a 0 + p.b 0 = q.a 0 + q.b 0 := hscale 0
  have hpre {n : ℕ} (z : Draw H d n) : preact E.φ E.data (initial p z) H a =
      preact E.φ E.data (initial q z) H a :=
    E.preact_congr_prefix H a (fun i j => by simp only [initial, Edge.layer, hin])
      (fun l _ i j => by simp only [initial, Edge.layer, hscale l.succ])
  let S := singleProbe a 0
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨P,K,addr,_,hP⟩ := Clip.mu_history_registers (p := 0) (m := 0) E.φ E.data
    (E.routine S) hs 1 0 (fun _ _ _ => 0) (fun _ _ _ => Blocks.PLx.const 0)
    Fin.elim0 (fun _ _ => 0) (by
      intro k x y hx hy
      exact Blocks.PLx.const 0)
  let j := addr (.adjoint 0 (Fin.last H) a)
  let A : Readout H d := ⟨P,K,fun w => w j ^ 2,
    by simpa only [pow_two] using (Blocks.PLx.coord j).mul (Blocks.PLx.coord j)⟩
  refine ⟨A, fun n hn z => ?_⟩
  change (∑ i, (P.rows K 0 z i j) ^ 2) / n = _
  apply congrArg (fun x : ℝ => x / n)
  apply Finset.sum_congr rfl
  intro i _
  have h := (hP n hn 0 z i).1 (.adjoint 0 (Fin.last H) a)
  change P.rows K 0 z i j = (n : ℝ) * sensitivity E.φ E.data (initial q z) H a i at h
  have hpow : (n : ℝ) ^ q.outInit = n := by
    simp [q, AbcdParam.outInit, AbcdParam.mup, AbcdParam.uniform]
  have hμ := E.terminal_gate_row q a hn z i
  rw [hpow] at hμ
  rw [h, hμ, E.terminal_gate_row p a hn z i, hpre z]

/-- Conditional chi-square concentration identifies the terminal adjoint register's ket. -/
private theorem terminal_gate_energy (hi : p.InitStable) (a : Fin B) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.frozenBackEnergy p a H n (z n))
      atTop (𝓝 (E.slopeEnergy a H)) := by
  obtain ⟨A, hA⟩ := E.terminal_gate_readout p hi a
  let μ := primitiveLaw H (d+1)
  let D (n : ℕ) (z : Draw H d n) (i : Fin n) := deriv E.φ (preact E.φ E.data (initial p z) H a i)
  -- Replace only the readout, so the slope field is measurable on the first factor.
  let ν (n : ℕ) := (μ n).prod (Programs.stdG (Fin n))
  let withReadout (n : ℕ) (x : Draw H d n × Rows n) : Draw H d n :=
    (Programs.snocCol (Programs.initCol x.1.1, x.2), x.1.2)
  have hreplace (n : ℕ) : MeasurePreserving (withReadout n) (ν n) (μ n) := by
    have hd : MeasurePreserving Programs.initCol (Limits.weightLaw n (d+1)) (Limits.weightLaw n d) :=
      ⟨Programs.measurable_initCol n d, Programs.weightLaw_map_initCol n d⟩
    have hdrop := ((MeasurePreserving.id (Programs.matsLaw H n)).prod hd).comp
      (Measure.measurePreserving_swap (μ := Limits.weightLaw n (d+1)) (ν := Programs.matsLaw H n))
    have hj := ((MeasurePreserving.id (Programs.matsLaw H n)).prod (Programs.measurePreserving_snocCol n d)).comp
      (measurePreserving_prodAssoc (Programs.matsLaw H n) (Limits.weightLaw n d) (Programs.stdG (Fin n)))
    exact (Measure.measurePreserving_swap.comp hj).comp (hdrop.prod (MeasurePreserving.id _))
  have hD {n : ℕ} (x : Draw H d n × Rows n) (i : Fin n) : D n (withReadout n x) i = D n x.1 i := by
    exact congrArg (deriv E.φ) (congrFun (E.preact_congr_prefix (U := initial p (withReadout n x))
      (V := initial p x.1) H a (fun _ _ => by simp [initial, Edge.noise, withReadout, Programs.snocCol,
        Programs.initCol, Fin.init]) (fun _ _ _ _ => rfl)) i)
  have hDmeas (n : ℕ) : Measurable (D n) := by
    obtain ⟨L,b,h⟩ := E.activation.derivative
    have hd : Continuous (deriv E.φ) := h.continuous.comp (continuous_pi fun _ => continuous_id)
    exact measurable_pi_iff.2 fun i => hd.measurable.comp (E.measurable_initial_preact p H a i)
  have hsq : Blocks.PLx (fun u : Rows 1 => deriv E.φ (u 0) ^ 2) := by
    simpa only [pow_two] using E.activation.derivative.mul E.activation.derivative
  have hfour : Blocks.PLx (fun u : Rows 1 => deriv E.φ (u 0) ^ 4) := by
    simpa only [show (4 : ℕ) = 2+2 by rfl, pow_add] using hsq.mul hsq
  have h2 : Programs.CvP μ (fun n z => (∑ i, D n z i ^ 2) / n) (E.slopeEnergy a H) :=
    fun ε hε => Rate.rateIdeal_summableRate.null
      (E.init_column_cvI p hi.1 a H le_rfl (F := fun x => deriv E.φ x ^ 2) hsq ε hε)
  have h4 : Programs.Tight μ (fun n z => (∑ i, D n z i ^ 4) / n) :=
    Soundness.tight_of_cvP ((E.init_column_cvI p hi.1 a H le_rfl (F := fun x => deriv E.φ x ^ 4)
      hfour).of_subset (J := Rate.ProbRate) Rate.rateIdeal_summableRate.null)
  have hχ := Soundness.cvP_chi2_weighted μ D hDmeas h4
  have h2' : Programs.CvP ν (fun n x => (∑ i, D n x.1 i ^ 2) / n) (E.slopeEnergy a H) :=
    h2.transport (fun n => (measurePreserving_fst (μ := μ n) (ν := Programs.stdG (Fin n))).measurable)
      (fun n => (measurePreserving_fst (μ := μ n) (ν := Programs.stdG (Fin n))).map_eq)
  have hT : Programs.CvP ν (fun n x => (∑ i, D n x.1 i ^ 2 * x.2 i ^ 2) / n) (E.slopeEnergy a H) := by
    simpa only [sub_add_cancel, zero_add] using hχ.add h2'
  obtain ⟨L,b,hreg⟩ := A.regular
  have hket : Programs.CvP ν (fun n x => A.eval (withReadout n x)) A.ket :=
    nexort_in_probability A.program hreg (X := withReadout) (θ := fun _ _ => 0) (c₀ := 0)
      hreplace (fun i => i.elim0)
  have hid : A.ket = E.slopeEnergy a H := by
    apply Programs.CvP.unique hket
    apply hT.congr_ae
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    refine ae_of_all _ fun x => ?_
    rw [hA n hn]
    unfold frozenBackEnergy
    apply congrArg (fun t : ℝ => t / n)
    apply Finset.sum_congr rfl
    intro i _
    rw [E.terminal_gate_row p a hn (withReadout n x) i, mul_pow]
    change D n x.1 i ^ 2 * x.2 i ^ 2 = (Programs.snocCol (Programs.initCol x.1.1, x.2) i (Fin.last d)) ^ 2 *
      D n (withReadout n x) i ^ 2
    rw [hD]
    simp only [Programs.snocCol, Fin.snoc_last, mul_comm]
  filter_upwards [A.ae (fun n (z : (s : ℕ) → Draw H d s) => z n)
    (fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n)] with z hz
  rw [← hid]
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (z n)

open private FieldIndex fieldSlot fieldCov fieldGaussian fieldGaussian_pair bp_field_law
  pass_marginals from TensorEngine.Proofs.TP4bLimits.NT.Limit

private abbrev BPIndex (H B : ℕ) := FieldIndex H 0 B

private def initialField (j : BPIndex H B) {n : ℕ} (z : Draw H d n) (i : Fin n) : ℝ :=
  j.1.elim (fun k => preact E.φ E.data (initial p z) k.val j.2.2 i)
    (fun r => (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) r.val j.2.2 i)

private def initialGaussian (j : BPIndex H B) (z : Rows (Fintype.card (BPIndex H B))) : ℝ :=
  fieldGaussian E.φ E.data 1 j.1 z j.2

/-- Stable initializations give the same normalized forward and reverse rows on each draw. -/
private theorem initialField_eq (hi : p.InitStable) {q : AbcdParam (H+1)} (hq : q.InitStable)
    (j : BPIndex H B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (i : Fin n) :
    E.initialField p j z i = E.initialField q j z i := by
  let a := j.2.2
  have hmid (l : Fin H) (i b : Fin n) : initial p z (.middle l i b) = initial q z (.middle l i b) :=
    (initial_matrix_eq p hi z l false i b).trans (initial_matrix_eq q hq z l false i b).symm
  have hpre (k : ℕ) := E.preact_congr_prefix (U := initial p z) (V := initial q z) k a
    (fun i b => (initial_input_eq p hi z i b).trans (initial_input_eq q hq z i b).symm)
    (fun l _ => hmid l)
  have hup (r : ℕ) (hr : r ≤ H) (i : Fin n) :
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) r a i =
      (n : ℝ)^q.outInit * upstream E.φ E.data (initial q z) r a i := by
    induction r generalizing i with
    | zero =>
      have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
      change (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * _) =
        (n : ℝ)^q.outInit * ((n : ℝ)^(-q.outInit) * _)
      simp only [← mul_assoc, ← Real.rpow_add hn', add_neg_cancel, Real.rpow_zero]
    | succ r ih =>
      simp only [upstream, dif_pos (show r < H from hr), Ops.linearT_apply, mul_one,
        Finset.mul_sum, hmid, hpre]
      apply Finset.sum_congr rfl
      intro b _
      linear_combination (initial q z (.middle ⟨H-1-r, by omega⟩ b i) *
        deriv E.φ (preact E.φ E.data (initial q z) (H-r) a b)) * ih (by omega) b
  rcases h : j.1 with k | r
  · simpa only [initialField, h, Sum.elim_inl] using congrFun (hpre k.val) i
  · simpa only [initialField, h, Sum.elim_inr] using hup r.val (Nat.le_of_lt_succ r.isLt) i

/-- Compile the ungated rows before testing them, so the probability limit also identifies their a.s. ket. -/
private theorem initial_field_program (hi : p.InitStable) :
    ∃ (P : PrimitiveProgram H (d+1) 0) (K : ℕ) (loc : BPIndex H B → Fin (K+K)),
      ∀ n, 0 < n → ∀ z (i : Fin n) j, P.rows K 0 z i (loc j) = E.initialField p j z i := by
  let v (j : BPIndex H B) : RowField H d 0 := fun w i _ => E.initialField p j (MuSample.z w) i
  have pre (k : ℕ) (hk : k ≤ H) (a : Fin B) :
      RowExpr (fun (w : MuSample H d 0) i _ => preact E.φ E.data (initial p (MuSample.z w)) k a i) := by
    induction k with
    | zero =>
      apply RowExpr.congr (RowExpr.sum fun b : Fin d =>
        RowExpr.mul (RowExpr.input b.castSucc) (RowExpr.scalar (Blocks.PLx.const (E.data a b))))
      intro w i _
      simp only [preact, Ops.linear_apply, mul_one, initial_input_eq p hi]
    | succ k ih =>
      let l : Fin H := ⟨k,hk⟩
      have hx := RowExpr.activation E.activation.diff E.activation.derivative (ih (by omega))
      apply RowExpr.congr (RowExpr.mat l false hx)
      intro w i _
      simp only [preact, dif_pos (show k < H from hk), Ops.linear_apply, mul_one]
      exact Finset.sum_congr rfl fun j _ =>
        congrArg (· * _) (initial_matrix_eq p hi (MuSample.z w) l false i j).symm
  have up (r : ℕ) (hr : r ≤ H) (a : Fin B) :
      RowExpr (fun (w : MuSample H d 0) i _ => ((MuSample.n w) : ℝ)^p.outInit *
        upstream E.φ E.data (initial p (MuSample.z w)) r a i) := by
    induction r with
    | zero =>
      apply RowExpr.congr (RowExpr.input (Fin.last d))
      intro w i _
      change _ = ((MuSample.n w) : ℝ)^p.outInit * (((MuSample.n w) : ℝ)^(-p.outInit) * (MuSample.z w).1 i (Fin.last d))
      rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr (MuSample.pos w)), add_neg_cancel, Real.rpow_zero, one_mul]
    | succ r ih =>
      let l : Fin H := ⟨H-1-r, by omega⟩
      have hd := RowExpr.map E.activation.derivative (v := fun _ =>
        fun (w : MuSample H d 0) i _ => preact E.φ E.data (initial p (MuSample.z w)) (H-r) a i)
        (fun _ => pre (H-r) (Nat.sub_le _ _) a)
      apply RowExpr.congr (RowExpr.mat l true (RowExpr.mul (ih (by omega)) hd))
      intro w i _
      simp only [upstream, dif_pos (show r < H from hr), Ops.linearT_apply, mul_one, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      rw [← initial_matrix_eq p hi (MuSample.z w) l true i j]
      simp only [l, matrixEdge, if_true]
      ring
  have hv (j : BPIndex H B) : RowExpr (v j) := by
    rcases j with ⟨k | r, b⟩
    · exact pre k.val (Nat.le_of_lt_succ k.isLt) b.2
    · exact up r.val (Nat.le_of_lt_succ r.isLt) b.2
  obtain ⟨P,K,loc,_,h⟩ := compile_row_exprs v hv (fun _ _ => 0) (fun _ _ _ _ => Blocks.PLx.const 0)
  exact ⟨P,K,loc,fun n hn z i => (h (MuSample.mk n hn 0 z) i).1⟩

/-- The same test has a given-space readout limit and the BP Gaussian probability limit. -/
private theorem initial_field_ae (hi : p.InitStable) (S : Schedule B)
    (F : Rows (Fintype.card (BPIndex H B)) → ℝ) (hF : Blocks.PLx F) :
    let idx := (Fintype.equivFin (BPIndex H B)).symm
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F (fun c => E.initialField p (idx c) (z n) i)) / n) atTop
      (𝓝 (∫ y, F (fun c => E.initialGaussian (idx c) y) ∂Programs.stdPi _)) := by
  classical
  let idx := (Fintype.equivFin (BPIndex H B)).symm
  let q := AbcdParam.ntp (H+1)
  have hq : q.InitStable :=
    ((AbcdParam.uniform_unique q (s := 1/2) (by norm_num) (by norm_num)).mpr
      ⟨0, by simp [q, AbcdParam.ntp, AbcdParam.shift]⟩).1
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff,E.activation.derivative,S.regular,E.optimizer.regular⟩
  obtain ⟨P,K,loc,hP⟩ := E.initial_field_program p hi
  let A : Readout H d := ⟨P,K,fun row => F (fun c => row (loc (idx c))),
    Blocks.PLx.comp_pl hF (fun c => Blocks.PLx.coord (loc (idx c)))⟩
  let lim := ∫ y, F (fun c => E.initialGaussian (idx c) y) ∂Programs.stdPi _
  have he (n : ℕ) (hn : 0 < n) (z : Draw H d n) : A.eval z =
      (∑ i, F (fun c => E.initialField p (idx c) z i)) / n := by
    change (∑ i, F (fun c => P.rows K 0 z i (loc (idx c)))) / n = _
    simp_rw [hP n hn z]
  obtain ⟨C,m,hf⟩ := hF
  have hp := bp_field_law (T := 0) E.φ E.data (E.routine S) hs 1 F C m hf
  obtain ⟨L,r,hA⟩ := A.regular
  have hc : Programs.CvP (primitiveLaw H (d+1)) (fun _ z => A.eval z) A.ket :=
    nexort_in_probability A.program hA (X := fun _ z => z) (θ := fun _ _ => 0) (c₀ := 0)
      (fun n => MeasurePreserving.id _) (fun i => i.elim0)
  have hket : A.ket = lim := by
    apply Programs.CvP.unique hc
    apply hp.congr_ae
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    refine ae_of_all _ fun z => ?_
    rw [he n hn]
    apply congrArg (fun x : ℝ => x / n)
    apply Finset.sum_congr rfl
    intro i _
    apply congrArg F
    funext c
    rw [E.initialField_eq p hi hq (idx c) hn z i]
    have ho : q.outInit = 1/2 := by norm_num [q, AbcdParam.outInit, AbcdParam.ntp, AbcdParam.uniform]
    change (let (j,b) := idx c
            let W := fun e => (1 : ℝ)^b.1.val * initial q z e
            j.elim (fun k => preact E.φ E.data W k.val b.2 i)
              (fun r => Real.sqrt n * upstream E.φ E.data W r.val b.2 i)) =
          E.initialField q (idx c) z i
    generalize idx c = j
    rcases j with ⟨k | r,b⟩ <;> simp [initialField, ho, Real.sqrt_eq_rpow]
  filter_upwards [A.ae (fun n (z : (j : ℕ) → Draw H d j) => z n)
    (fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n)] with z hz
  change Tendsto _ atTop (𝓝 lim)
  rw [← hket]
  exact hz.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => he n hn (z n))

/-- Project one forward register and one ungated reverse register onto their product Gaussian law. -/
private theorem initial_pair_ae (hi : p.InitStable) (a : Fin B) (k r : Fin (H+1))
    (F : Rows 2 → ℝ) (hF : Blocks.PLx F) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F ![preact E.φ E.data (initial p (z n)) k.val a i,
        (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) r.val a i]) / n) atTop
      (𝓝 (∫ xy, F ![xy.1 (0,a), xy.2 (0,a)] ∂(NT.preLaw 0 E.φ E.data 1 k.val).prod
        (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r))))) := by
  classical
  let b : NT.Site 0 B := (0,a)
  let l := fieldSlot (.inl k) b
  let u := fieldSlot (.inr r) b
  let test (w : Rows (Fintype.card (BPIndex H B))) := F ![w l,w u]
  have htest : Blocks.PLx test := by
    apply Blocks.PLx.comp_pl hF (s := fun j w => (![w l,w u] : Rows 2) j)
    intro j
    fin_cases j <;> exact Blocks.PLx.coord _
  let f (xy : NT.SiteValues 0 B × NT.SiteValues 0 B) := F ![xy.1 b,xy.2 b]
  have hf : Measurable f := by
    obtain ⟨_,_,h⟩ := hF
    apply h.continuous.measurable.comp
    apply measurable_pi_iff.2
    intro j
    fin_cases j
    · exact (measurable_pi_apply b).comp measurable_fst
    · exact (measurable_pi_apply b).comp measurable_snd
  have hp := fieldGaussian_pair (T := 0) E.φ E.data 1 k r
  have hcov : NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inl k)) =
      NT.preLaw 0 E.φ E.data 1 k.val := by
    obtain ⟨k,hk⟩ := k
    cases k <;> rfl
  have hI := integral_map (μ := Programs.stdPi _) hp.measurable.aemeasurable hf.aestronglyMeasurable
  rw [hp.map_eq,hcov] at hI
  have ha := E.initial_field_ae p hi (singleProbe a 0) test htest
  change ∀ᵐ z ∂widthLaw H d, Tendsto _ atTop (𝓝 (∫ xy, f xy ∂
    (NT.preLaw 0 E.φ E.data 1 k.val).prod (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r)))))
  rw [hI]
  simpa [test, l, u, fieldSlot, initialField, initialGaussian, f, b] using ha

/-- The uncentered moment matrix is the Gram matrix of the coordinate functions in L². -/
private theorem probe_second_psd (μ : Measure (NT.SiteValues 0 B))
    (h : ∀ i : NT.Site 0 B, MemLp (fun v => v i) 2 μ) : (NT.second μ).PosSemidef := by
  let U := fun i : NT.Site 0 B => MemLp.toLp (fun v : NT.SiteValues 0 B => v i) (h i)
  have hgram : NT.second μ = Matrix.gram ℝ U := by
    ext i j
    change (∫ v, v i * v j ∂μ) = Matrix.gram ℝ U i j
    rw [Matrix.gram_apply, L2.inner_def]
    apply integral_congr_ae
    filter_upwards [(h i).coeFn_toLp, (h j).coeFn_toLp] with v hi hj
    simp only [U, Real.inner_apply, hi, hj, mul_comm]
  rw [hgram]
  exact Matrix.posSemidef_gram ℝ U

/-- A coordinate of the joint Gaussian is a scaled standard normal, including at zero variance. -/
private theorem probe_normal_coord {K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ} (hK : K.PosSemidef)
    (i : NT.Site 0 B) :
    (NT.normal K).map (fun v => v i) =
      (gaussianReal 0 1).map (fun y => Real.sqrt (K i i) * y) := by
  have hv : (multivariateGaussian (0 : EuclideanSpace ℝ (NT.Site 0 B)) K).map (fun x => x i) =
      gaussianReal 0 (K i i).toNNReal :=
    (measurePreserving_eval_multivariateGaussian (μ := 0) hK (i := i)).map_eq
  have hp : 0 ≤ K i i := hK.diag_nonneg
  have hvar : (K i i).toNNReal = NNReal.mk (Real.sqrt (K i i) ^ 2) (sq_nonneg _) * 1 := by
    ext
    simp [Real.sq_sqrt hp, max_eq_left hp]
  have hm : Measurable (WithLp.ofLp : EuclideanSpace ℝ (NT.Site 0 B) → NT.SiteValues 0 B) := by fun_prop
  unfold NT.normal
  rw [Measure.map_map (measurable_pi_apply i) hm]
  change (multivariateGaussian 0 K).map (fun x => x i) = _
  rw [hv, gaussianReal_map_const_mul, mul_zero, hvar]

/-- Transfer a squared scalar test and its integrability along a coordinate marginal. -/
private theorem probe_coord_square {μ : Measure (NT.SiteValues 0 B)} {i : NT.Site 0 B} {s : ℝ}
    (hm : μ.map (fun v => v i) = (gaussianReal 0 1).map (fun y => s*y))
    {F : ℝ → ℝ} (hF : Soundness.PL1 F) :
    Integrable (fun v => F (v i)^2) μ ∧
    (∫ v, F (v i)^2 ∂μ) = ∫ y, F (s*y)^2 ∂gaussianReal 0 1 := by
  let f := fun t => F t ^ 2
  have hf : Measurable f := hF.continuous.measurable.pow_const 2
  have hm₁ : AEMeasurable (fun v : NT.SiteValues 0 B => v i) μ := (measurable_pi_apply i).aemeasurable
  have hm₂ : AEMeasurable (fun y : ℝ => s*y) (gaussianReal 0 1) :=
    (measurable_const_mul s).aemeasurable
  constructor
  · apply (integrable_map_measure hf.aestronglyMeasurable hm₁).1
    rw [hm]
    exact (integrable_map_measure hf.aestronglyMeasurable hm₂).2
      (hF.memLp_scale s 1).integrable_sq
  · change (∫ v, f (v i) ∂μ) = ∫ y, f (s*y) ∂gaussianReal 0 1
    rw [← integral_map hm₁ hf.aestronglyMeasurable, hm, integral_map hm₂ hf.aestronglyMeasurable]

/-- Testing the preceding gate gives exactly the diagonal used by the next Gaussian matrix. -/
private theorem initial_gate_ae (hi : p.InitStable) (a : Fin B) (l : Fin (H+1)) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.frozenBackEnergy p a l.val n (z n)) atTop
      (𝓝 (NT.second (NT.backLaw H 0 E.φ E.data 1 (H-l.val)) (0,a) (0,a))) := by
  let r : Fin (H+1) := ⟨H-l.val, Nat.lt_succ_of_le (Nat.sub_le _ _)⟩
  let b : NT.Site 0 B := (0,a)
  let g (v : Rows 2) := (deriv E.φ (v 0) * v 1)^2
  have hd : Blocks.PLx (fun v : Rows 2 => deriv E.φ (v 0)) :=
    Blocks.PLx.comp_pl E.activation.derivative (fun _ => Blocks.PLx.coord 0)
  have hprod := hd.mul (Blocks.PLx.coord (1 : Fin 2))
  have hg : Blocks.PLx g := by simpa only [g,pow_two] using hprod.mul hprod
  let μ := (NT.preLaw 0 E.φ E.data 1 l.val).prod
    (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r)))
  let gate (xy : NT.SiteValues 0 B × NT.SiteValues 0 B) (j : NT.Site 0 B) :=
    deriv E.φ (xy.1 j) * xy.2 j
  have hm : Measurable gate := measurable_pi_iff.2 fun j =>
    (E.continuous_slope.measurable.comp ((measurable_pi_apply j).comp measurable_fst)).mul
      ((measurable_pi_apply j).comp measurable_snd)
  have hl : H-r.val = l.val := Nat.sub_sub_self (Nat.le_of_lt_succ l.isLt)
  have hmap : μ.map gate = NT.backLaw H 0 E.φ E.data 1 r.val := by
    cases hr : r.val with
    | zero =>
      have h : l.val = H := by omega
      simp only [μ,fieldCov,hr,h,NT.backLaw,gate]
    | succ j =>
      have h : l.val = H-(j+1) := by omega
      simp only [μ,fieldCov,hr,h,NT.backLaw,gate]
  have he : (∫ xy, g ![xy.1 b,xy.2 b] ∂μ) =
      NT.second (NT.backLaw H 0 E.φ E.data 1 r.val) b b := by
    change _ = ∫ v, v b * v b ∂NT.backLaw H 0 E.φ E.data 1 r.val
    have hsq : Measurable (fun v : NT.SiteValues 0 B => v b * v b) := by fun_prop
    rw [← hmap, integral_map hm.aemeasurable hsq.aestronglyMeasurable]
    exact integral_congr_ae (ae_of_all _ fun xy => pow_two (gate xy b))
  have hp := E.initial_pair_ae p hi a l r g hg
  change ∀ᵐ z ∂widthLaw H d, Tendsto _ atTop (𝓝 (NT.second (NT.backLaw H 0 E.φ E.data 1 r.val) b b))
  rw [← he]
  filter_upwards [hp] with z hz
  apply hz.congr'
  exact Eventually.of_forall fun n => congrArg (fun v : ℝ => v / n)
    (Finset.sum_congr rfl fun i _ => by
      change (deriv E.φ _ * ((n : ℝ)^p.outInit * upstream E.φ E.data _ r.val a i))^2 =
        ((n : ℝ)^p.outInit * (upstream E.φ E.data _ (H-l.val) a i * deriv E.φ _))^2
      dsimp only [r, Matrix.cons_val_zero]
      ring)

/-- The BP gate law has finite coordinate second moments, also for a singular covariance. -/
private theorem initial_back_psd (a : Fin B) (r : ℕ) (hr : r ≤ H) :
    (NT.second (NT.backLaw H 0 E.φ E.data 1 r)).PosSemidef := by
  let S := singleProbe a 0
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff,E.activation.derivative,S.regular,E.optimizer.regular⟩
  obtain ⟨q,Φ,hΦ,_,hpush,_⟩ := pass_marginals (T := 0) E.φ E.data (E.routine S) hs 1
    (r := r) hr (k := 0) (Nat.zero_le _)
  apply probe_second_psd
  intro i
  rw [← hpush.map_eq]
  apply (memLp_map_measure_iff (g := fun v : NT.SiteValues 0 B => v i)
    (measurable_pi_apply i).aestronglyMeasurable hpush.measurable.aemeasurable).2
  obtain ⟨_,_,h⟩ := hΦ (Fin.castAdd ((0+1)*B) (finProdFinEquiv i))
  exact (Rate.memLp_four_of_pl h).mono_exponent (by norm_num)

/-- The centered squared upstream field has zero limiting pairing with a forward row test. -/
private theorem initial_upstream_centered (hi : p.InitStable) (a : Fin B) (k : ℕ) (hk : k < H)
    (G : ℝ → ℝ) (hG : Blocks.PLx (fun u : Rows 1 => G (u 0))) :
    Vanishes (fun n z =>
      (∑ i, G (preact E.φ E.data (initial p z) k a i) *
        (((n : ℝ) ^ p.outInit * upstream E.φ E.data (initial p z) (H-k) a i) ^ 2 -
          E.frozenBackEnergy p a (k+1) n z)) / n) := by
  let l : Fin (H+1) := ⟨k,Nat.lt_succ_of_lt hk⟩
  let next : Fin (H+1) := ⟨k+1,Nat.lt_succ_of_le hk⟩
  let r := H-(k+1)
  let rev : Fin (H+1) := ⟨r+1,by
    dsimp [r]
    omega⟩
  let b : NT.Site 0 B := (0,a)
  let K := NT.second (NT.backLaw H 0 E.φ E.data 1 r)
  let μ := NT.preLaw 0 E.φ E.data 1 k
  let ν := NT.normal K
  let m := ∫ x, G (x b) ∂μ
  have hr : rev.val = H-k := by
    dsimp [rev,r]
    omega
  have hcov : fieldCov (T := 0) E.φ E.data 1 (.inr rev) = K := by
    ext i j
    simp [fieldCov,rev,NT.decayCov,K]
  have hK := E.initial_back_psd a r (Nat.sub_le _ _)
  have hid : Soundness.PL1 id := ⟨1,0,fun x y => by simp⟩
  have hv : (∫ y, y b ^ 2 ∂ν) = K b b := by
    obtain ⟨_, h⟩ := probe_coord_square (probe_normal_coord hK b) hid
    simpa only [id_eq, mul_pow, integral_const_mul, integral_sq_gaussianReal_zero, NNReal.coe_one,
      mul_one, Real.sq_sqrt hK.diag_nonneg] using h
  haveI : IsFiniteMeasure μ := by
    cases k <;> exact Measure.isFiniteMeasure_map _ _
  haveI : IsProbabilityMeasure ν := by
    dsimp only [ν, NT.normal]
    infer_instance
  have hG' : Blocks.PLx (fun v : Rows 2 => G (v 0)) :=
    Blocks.PLx.comp_pl hG (fun _ => Blocks.PLx.coord (0 : Fin 2))
  have hGsq : Blocks.PLx (fun v : Rows 2 => G (v 0) * v 1^2) := by
    simpa only [pow_two] using hG'.mul ((Blocks.PLx.coord (1 : Fin 2)).mul (Blocks.PLx.coord 1))
  let h (n : ℕ) (z : Draw H d n) (i : Fin n) := G (preact E.φ E.data (initial p z) k a i)
  let u (n : ℕ) (z : Draw H d n) (i : Fin n) := (n : ℝ)^p.outInit *
    upstream E.φ E.data (initial p z) (H-k) a i
  have hmean : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => (∑ i, h n (z n) i) / n) atTop (𝓝 m) := by
    have hp := E.initial_pair_ae p hi a l rev _ hG'
    rw [hcov] at hp
    have he := integral_prod_mul (μ := μ) (ν := ν)
      (fun x : NT.SiteValues 0 B => G (x b)) (fun _ => (1 : ℝ))
    have he' : (∫ z, G (z.1 b) ∂μ.prod ν) = m := by simpa [m] using he
    rw [← he']
    simp only [Matrix.cons_val_zero] at hp
    exact hp
  have hpair : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
      (∑ i, h n (z n) i * (u n (z n) i)^2) / n) atTop (𝓝 (m * K b b)) := by
    have hp := E.initial_pair_ae p hi a l rev _ hGsq
    rw [hcov] at hp
    have he := integral_prod_mul (μ := μ) (ν := ν)
      (fun x : NT.SiteValues 0 B => G (x b)) (fun y => y b ^ 2)
    rw [hv] at he
    change (∫ z, G (z.1 b) * z.2 b ^ 2 ∂μ.prod ν) = m * K b b at he
    rw [← he]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, hr] at hp
    exact hp
  filter_upwards [hpair,hmean,E.initial_gate_ae p hi a next] with z hp hm hg
  have hzero := hp.sub (hm.mul hg)
  change Tendsto _ atTop (𝓝 (m * K b b - m * K b b)) at hzero
  rw [sub_self] at hzero
  apply hzero.congr'
  apply Eventually.of_forall
  intro n
  change (∑ i, h n (z n) i * u n (z n) i ^ 2) / n -
      ((∑ i, h n (z n) i) / n) * E.frozenBackEnergy p a (k+1) n (z n) =
      (∑ i, h n (z n) i * (u n (z n) i ^ 2 - E.frozenBackEnergy p a (k+1) n (z n))) / n
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, sub_div]
  ring

/-- The frozen reverse pass has one independent squared slope factor per remaining hidden layer. -/
private theorem initial_sensitivity_moment (hi : p.InitStable) (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, ((n : ℝ) ^ p.outInit * sensitivity E.φ E.data (initial p (z n)) k a i) ^ 2) / n)
      atTop (𝓝 (∏ j ∈ Finset.Icc k H, E.slopeEnergy a j)) := by
  let G (x : ℝ) := deriv E.φ x ^ 2
  have hG : Blocks.PLx (fun u : Rows 1 => G (u 0)) := by
    simpa only [G, pow_two] using E.activation.derivative.mul E.activation.derivative
  let m (j : ℕ) := ∏ b ∈ Finset.Icc j H, E.slopeEnergy a b
  let P (j : ℕ) := ∀ᵐ z ∂widthLaw H d,
    Tendsto (fun n => E.frozenBackEnergy p a j n (z n)) atTop (𝓝 (m j))
  have terminal : P H := by simpa [P, m] using E.terminal_gate_energy p hi a
  have step (j : ℕ) (hj : j < H) (hnext : P (j+1)) : P j := by
    have hm : m j = E.slopeEnergy a j * m (j+1) := by
      unfold m
      rw [← Finset.insert_Icc_add_one_left_eq_Icc hj.le, Finset.prod_insert (by simp)]
    filter_upwards [E.initial_upstream_centered p hi a j hj G hG,
      E.init_column_ae p hi a j hj.le hG, hnext] with z herror hslope hback
    change Tendsto _ atTop (𝓝 (E.slopeEnergy a j)) at hslope
    rw [hm]
    have h := herror.add (hslope.mul hback)
    rw [zero_add] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    let b := E.frozenBackEnergy p a (j+1) n (z n)
    let w := initial p (z n)
    let D := fun i => deriv E.φ (preact E.φ E.data w j a i)
    let u := fun i => (n : ℝ) ^ p.outInit * upstream E.φ E.data w (H-j) a i
    change (∑ i, D i ^ 2 * (u i ^ 2 - b)) / n + ((∑ i, D i ^ 2) / n) * b =
      E.frozenBackEnergy p a j n (z n)
    rw [show E.frozenBackEnergy p a j n (z n) =
      (∑ i, ((n : ℝ) ^ p.outInit * sensitivity E.φ E.data w j a i) ^ 2) / n from rfl,
      div_mul_eq_mul_div₀, ← add_div, Finset.sum_mul, ← Finset.sum_add_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    dsimp [D, u, w, sensitivity]
    ring
  have descend (r : ℕ) : ∀ j, j + r = H → P j := by
    induction r with
    | zero =>
      intro j hj
      have he : j = H := by omega
      exact he.symm ▸ terminal
    | succ r ih =>
      intro j hj
      exact step j (by omega) (ih (j+1) (by omega))
  exact descend (H-k) k (by omega)

/-- At rate zero every entry of the executed history stays at its Gaussian initialization. -/
private theorem zero_probe_weights (a : Fin B) (t : ℕ) {n : ℕ} (z : Draw H d n) :
    E.weights p (singleProbe a 0) t z = initial p z := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simpa only [weights, trained, history, Fin.snoc_last, routine, singleProbe, sub_zero,
      one_mul, zero_mul, zero_div] using ih

/-- Squaring an outer product separates its two empirical second moments, including the diagonal. -/
private theorem meanSq_outer {m n : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) :
    (∑ i, ∑ j, (u i * v j) ^ 2) / ((m : ℝ) * n) =
      ((∑ i, u i ^ 2) / m) * ((∑ j, v j ^ 2) / n) := by
  rw [div_mul_div_comm]
  simp_rw [mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]

/-- At zero rate the masked tensor energy is strictly positive in the width limit. -/
private theorem zero_probe_energy (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (s : ℕ) (l : Layer H) :
    ∃ m : ℝ, 0 < m ∧ ∀ᵐ z ∂widthLaw H d,
      Tendsto (fun n => E.gradSize p (singleProbe a 0) s l n (z n)) atTop (𝓝 m) := by
  let U (k n : ℕ) (z : Draw H d n) (i : Fin n) :=
    (n : ℝ) ^ p.outInit * sensitivity E.φ E.data (initial p z) k a i
  let X (k n : ℕ) (z : Draw H d n) (i : Fin n) := E.φ (preact E.φ E.data (initial p z) k a i)
  let back (k : ℕ) := ∏ j ∈ Finset.Icc k H, E.slopeEnergy a j
  have hback (k : ℕ) : 0 < back k := Finset.prod_pos fun j _ => E.slopeEnergy_pos a ha j
  have hX (k : ℕ) (hk : k ≤ H) : ∀ᵐ z ∂widthLaw H d,
      Tendsto (fun n => (∑ i, X k n (z n) i ^ 2) / n) atTop (𝓝 (E.initDeviation a (k+1) ^ 2)) := by
    have h := E.init_column_cvI p hi.1 a k hk (F := fun x => E.φ x ^ 2)
      (by simpa only [pow_two] using E.activation.pl.mul E.activation.pl)
    have he := ProgramsAS.ae_tendsto_of_summable h (widthLaw H d) (fun n z => z n)
      (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
      (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
    have hσ : E.initDeviation a (k+1) ^ 2 =
        ∫ y, E.φ (E.initDeviation a k * y) ^ 2 ∂gaussianReal 0 1 :=
      Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)
    rw [hσ]
    exact he
  let G {n : ℕ} (z : Draw H d n) := optimizerInput p E.φ E.data (E.routine (singleProbe a 0))
    s (initial p z)
  have hG {n : ℕ} (z : Draw H d n) (e : Edge H d n) : G z e =
      -((n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian E.φ E.data (initial p z) a e) := by
    simp [G, optimizerInput, routine, singleProbe, ite_mul]
  have hsize {n : ℕ} (z : Draw H d n) :
      E.gradSize p (singleProbe a 0) s l n z = layerMeanSq (G z) l := by
    simp only [gradSize, E.zero_probe_weights p, G]
  have hhidden (j : Fin (H+1)) : p.d j.castSucc - p.a j.castSucc = p.outInit := by
    rw [hg.1 j]
    ring
  by_cases h₀ : l.val = 0
  · let v := (∑ j, E.data a j ^ 2) / (d : ℝ)
    obtain ⟨j,hj⟩ := ha
    have hv : 0 < v := div_pos ((sq_pos_of_ne_zero hj).trans_le
      (Finset.single_le_sum (fun i _ => sq_nonneg (E.data a i)) (Finset.mem_univ j)))
      (by exact_mod_cast j.pos)
    refine ⟨back 0 * v, mul_pos (hback 0) hv, ?_⟩
    filter_upwards [E.initial_sensitivity_moment p hi a 0 (Nat.zero_le H)] with z hz
    refine (hz.mul_const v).congr' (Eventually.of_forall fun n => ?_)
    beta_reduce
    rw [hsize]
    have hi₀ : p.d 0 - p.a 0 = p.outInit := hhidden 0
    have he (i : Fin n) (j : Fin d) : (G (z n) (.input i j)) ^ 2 =
        (U 0 n (z n) i * E.data a j) ^ 2 := by
      simp only [hG, Edge.layer, hi₀, jacobian, neg_sq, U, mul_assoc]
    simp only [layerMeanSq, layerSum, dif_pos h₀, he, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, meanSq_outer, U, v]
  · by_cases hmid : l.val ≤ H
    · let k : Fin H := ⟨l.val-1, by omega⟩
      refine ⟨back (k.val+1) * E.initDeviation a (k.val+1) ^ 2,
        mul_pos (hback _) (sq_pos_of_pos (E.initDeviation_pos a ha _)), ?_⟩
      filter_upwards [E.initial_sensitivity_moment p hi a (k.val+1) (Nat.succ_le_of_lt k.isLt),
        hX k.val (Nat.le_of_lt k.isLt)] with z hu hx
      refine (hu.mul hx).congr' (Eventually.of_forall fun n => ?_)
      beta_reduce
      rw [hsize]
      have he (i j : Fin n) : (G (z n) (.middle k i j)) ^ 2 =
          (U (k.val+1) n (z n) i * X k.val n (z n) j) ^ 2 := by
        simp only [hG, Edge.layer, hhidden k.succ, jacobian, neg_sq, U, X, mul_assoc]
      have he' (i j : Fin n) : (G (z n) (.middle ⟨l.val-1, by omega⟩ i j)) ^ 2 =
          (U (k.val+1) n (z n) i * X k.val n (z n) j) ^ 2 := he i j
      simp only [layerMeanSq, layerSum, dif_neg h₀, dif_pos hmid, he', Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, meanSq_outer, U]
    · refine ⟨E.initDeviation a (H+1) ^ 2, sq_pos_of_pos (E.initDeviation_pos a ha _), ?_⟩
      filter_upwards [hX H le_rfl] with z hx
      refine hx.congr' (Eventually.of_forall fun n => ?_)
      beta_reduce
      rw [hsize]
      have he (i : Fin n) : (G (z n) (.output i)) ^ 2 = X H n (z n) i ^ 2 := by
        simp only [hG, Edge.layer, hg.2, sub_self, Real.rpow_zero, one_mul, neg_sq, jacobian, X]
      simp only [layerMeanSq, layerSum, dif_neg h₀, dif_neg hmid, he, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

/-- Each masked energy has a continuous ket with its frozen positive value at rate zero. -/
private theorem masked_energy_near_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (s : ℕ) (l : Layer H) :
    ∀ᶠ η in 𝓝 (0 : ℝ), Lower (E.gradSize p (singleProbe a η) s l) := by
  obtain ⟨A,hA⟩ := E.normalized_training_readout p hi hg hb (singleProbe a 0) s (.gradient l)
  let v := fun η => A.P.encoded.ketAvg (fun row => row A.coord) (A.center η)
  have hlim (η : ℝ) : ∀ᵐ z ∂widthLaw H d,
      Tendsto (fun n => E.gradSize p (singleProbe a η) s l n (z n)) atTop (𝓝 (v η)) := by
    have hc : Tendsto (fun n => A.inputs η n 0) atTop (𝓝 (A.center η)) :=
      tendsto_pi_nhds.2 fun j => trainingScalar_tendsto tendsto_const_nhds (A.slot j)
    filter_upwards [trainingReadout_ae A hc] with z hz
    exact hz.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn =>
      hA η n (z n) 0 hn (fun _ _ _ => rfl))
  obtain ⟨m,hm,h₀⟩ := E.zero_probe_energy p hi hg a ha s l
  obtain ⟨z,hz,hz'⟩ := ((hlim 0).and h₀).exists
  have hv : 0 < v 0 := (tendsto_nhds_unique hz hz').symm ▸ hm
  have hcont : ContinuousAt v 0 := (trainingKet_continuous A).continuousAt
  filter_upwards [hcont (Ioi_mem_nhds hv)] with η hη
  refine ⟨v η / 2, half_pos hη, (hlim η).mono fun _ h => ?_⟩
  exact ((tendsto_order.1 h).1 _ (half_lt_self hη)).mono fun _ h' => h'.le

/-- A single masked-example routine excites every layer through a given finite horizon [eqn:faithful_init]. -/
theorem attainable_optimizer_inputs (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (t : ℕ) (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ η : ℝ, 0 < η → η < ε →
      ∀ s ≤ t, ∀ l, Lower (E.gradSize p (singleProbe a η) s l) := by
  have hall : ∀ᶠ η in 𝓝 (0 : ℝ), ∀ s : Fin (t+1), ∀ l : Layer H,
      Lower (E.gradSize p (singleProbe a η) s.val l) :=
    Filter.eventually_all.2 fun s => Filter.eventually_all.2 fun l =>
      E.masked_energy_near_zero p hi hg hb a ha s.val l
  obtain ⟨ε,hε,hball⟩ := Metric.mem_nhds_iff.mp hall
  refine ⟨ε,hε,fun η hη hηε s hs l => ?_⟩
  have hmem : η ∈ Metric.ball (0 : ℝ) ε := by
    simpa only [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos hη] using hηε
  exact hball hmem (⟨s, Nat.lt_succ_of_le hs⟩ : Fin (t+1)) l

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

/-- Take the width limit of the normalized probe before extracting its small-rate coefficient. -/
private def ProbeExpansion (X : ℝ → Observable H d) (e : ℝ) (k : ℕ) (c : ℝ) : Prop :=
  ∃ F : ℝ → ℝ, Tendsto (fun η => F η / η ^ k) (𝓝[>] 0) (𝓝 c) ∧
    ∀ η, 0 < η → (∀ n, Measurable (X η n)) ∧
      Vanishes (fun n z => (n : ℝ) ^ (-e) * X η n z - F η)

/-- A positive leading coefficient gives a deterministic floor at one fixed positive rate. -/
private theorem probe_floor {X : ℝ → Observable H d} {e c : ℝ} {k : ℕ}
    (hexp : ProbeExpansion X e k c) (hc : 0 < c) :
    ∃ η : ℝ, 0 < η ∧ (∀ n, Measurable (X η n)) ∧
      Lower (fun n z => (n : ℝ) ^ (-e) * X η n z) := by
  obtain ⟨F, hF, hw⟩ := hexp
  have hpos := (tendsto_order.1 hF).1 0 hc
  have hright : ∀ᶠ η : ℝ in 𝓝[>] 0, 0 < η := self_mem_nhdsWithin
  obtain ⟨η, hη, hquot⟩ := (hright.and hpos).exists
  have hm : 0 < F η := by
    simpa only [zero_mul] using (lt_div_iff₀ (pow_pos hη k)).mp hquot
  obtain ⟨hM, hlim⟩ := hw η hη
  refine ⟨η, hη, hM, F η / 2, half_pos hm, ?_⟩
  exact (tends_of_vanishes_sub hlim).mono fun _ hz =>
    ((tendsto_order.1 hz).1 _ (half_lt_self hm)).mono fun _ hn => hn.le

/-- Tightness at every fixed rate excludes a positive width power with a positive coefficient. -/
private theorem probe_power_nonpos {X : ℝ → Observable H d} {e c : ℝ} {k : ℕ}
    (hexp : ProbeExpansion X e k c) (hc : 0 < c)
    (hu : ∀ η : ℝ, 0 < η → BoundedScale (X η)) : e ≤ 0 := by
  by_contra! he
  obtain ⟨η, hη, hm, hfloor⟩ := probe_floor hexp hc
  refine not_boundedScale_of_growth he (fun n => (hm n).const_mul _) hfloor ?_ (hu η hη)
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn z
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  rw [← mul_assoc, ← Real.rpow_add hn', add_neg_cancel, Real.rpow_zero, one_mul]

/-- The downhill update pairs strictly positively with every nonzero tangent entry. -/
private theorem signed_pair_pos (l : Layer H) {x : ℝ} (hx : x ≠ 0) :
    0 < x * (-E.Q l 0 (fun _ => -x)) := by
  have hs := E.optimizer.first l (-x)
  rcases lt_or_gt_of_ne hx with hn | hp
  · have hq := sign_eq_one_iff.mp (hs.trans (sign_pos (neg_pos.mpr hn)))
    exact mul_pos_of_neg_of_neg hn (neg_neg_of_pos hq)
  · have hq := sign_eq_neg_one_iff.mp (hs.trans (sign_neg (neg_neg_of_pos hp)))
    exact mul_pos hp (neg_pos.mpr hq)

/-- A masked tangent test dominating the second moment has positive integral at every layer. -/
private theorem probe_test_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Layer H)
    (G : ℝ → ℝ) (hG : Blocks.PLx (fun u : Rows 1 => G (u 0)))
    (hdom : ∀ x : ℝ, x ^ 2 ≤ G x) :
    0 < ∫ v, G (v (0,a)) ∂NT.tangent H 0 E.φ E.data 1 l := by
  let q := AbcdParam.ntp (H+1)
  have hq : q.UniformConditions (1/2) :=
    (AbcdParam.uniform_unique q (by norm_num) le_rfl).mpr
      ⟨0, by simp [q, AbcdParam.ntp, AbcdParam.shift]⟩
  have hlocal (j : Layer H) : 0 ≤ q.radius j := by
    rcases Fin.eq_castSucc_or_eq_last j with ⟨i,rfl⟩ | rfl
    · rw [hq.2.2.1 i]
      norm_num
    · exact hq.2.2.2.1.ge
  have hr : (1/2 : ℝ) ≤ q.r :=
    (Finset.le_inf'_iff _ _).2 fun i _ => (hq.2.2.1 i).ge
  have hlast : (Fin.last (H+1)).val ≠ 0 := Nat.succ_ne_zero H
  have hb : q.TrainBounds := by
    refine ⟨hlocal, by linarith [hq.2.2.2.2], ?_⟩
    have hs := hq.2.2.2.1
    have ho := hq.2.2.2.2
    unfold AbcdParam.outInit at ho
    rw [AbcdParam.radius, if_neg hlast] at hs
    linarith
  obtain ⟨ε, hε, hL⟩ := E.attainable_optimizer_inputs q hq.1 hq.2.1 hb 0 a ha
  let S := singleProbe a (ε/2)
  obtain ⟨c, hc, hlow⟩ := hL _ (half_pos hε) (half_lt_self hε) 0 le_rfl l
  let proj : NT.SiteValues 0 B →+ Rows 1 :=
    { toFun := fun v _ => v (0,a), map_zero' := rfl, map_add' := fun _ _ => rfl }
  have hproj (v : NT.SiteValues 0 B) : ‖proj v‖ ≤ ‖v‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun _ => norm_le_pi_norm v (0,a)
  obtain ⟨L, k, hPL⟩ := hG
  have hPL' : Limits.PLn (fun u : Rows 1 => G (u 0)) L k := hPL
  have htest : NT.SitePL (fun v : NT.SiteValues 0 B => G (v (0,a))) :=
    ⟨_, _, hPL'.comp_hom proj hproj⟩
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A, hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l _ htest
  rw [← NT.jacobian_ket E.φ E.data (E.routine S) hs 1 l _ htest A hA]
  have hread := A.ae (fun n (z : (m : ℕ) → Draw H d m) => z n)
    (fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n)
  obtain ⟨z, hz, hzL⟩ := (hread.and hlow).exists
  apply hc.trans_le
  apply ge_of_tendsto hz
  filter_upwards [hzL, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  let J := fun e : Edge H d n => NT.baseTangent (T := 0) E.φ E.data 1 (z n) e (0,a)
  have hentry (e : Edge H d n) :
      optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n)) e = -J e := by
    simp [J, NT.baseTangent, q, optimizerInput, routine, S, singleProbe, ite_mul]
  change c ≤ layerMeanSq (optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n))) l at hn
  simp only [layerMeanSq, hentry, neg_sq] at hn
  rw [hA n hnpos]
  change c ≤ layerSum (fun e => G (J e)) l / (n : ℝ) ^ (2 * NT.countExponent l)
  have hd : 1 ≤ (d : ℝ) := by
    obtain ⟨j, _⟩ := ha
    have h := j.isLt
    exact_mod_cast (show 1 ≤ d by omega)
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hnpos
  have hcount : (n : ℝ) ^ (2 * NT.countExponent l) ≤
      layerSum (d := d) (n := n) (fun _ => 1) l := by
    by_cases h0 : l.val = 0
    · simpa [layerSum, NT.countExponent, h0, nsmul_eq_mul, show (2:ℝ)*(1/2) = 1 by norm_num] using
        (le_mul_of_one_le_right hn'.le hd)
    · by_cases hm : l.val ≤ H
      · have hne : l ≠ Fin.last (H+1) := by
          intro he
          rw [he, Fin.val_last] at hm
          omega
        norm_num [layerSum, NT.countExponent, h0, hm, hne, nsmul_eq_mul, pow_two]
      · have he : l = Fin.last (H+1) := by
          apply Fin.ext
          have hl := l.isLt
          change l.val = H+1
          omega
        simp only [layerSum, dif_neg h0, dif_neg hm, NT.countExponent, if_pos (Or.inr he)]
        norm_num
  have hsum : layerSum (fun e => J e ^ 2) l ≤ layerSum (fun e => G (J e)) l := by
    unfold layerSum
    split
    · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
    · split
      · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
      · exact Finset.sum_le_sum fun j _ => hdom _
  have hden := Real.rpow_pos_of_pos hn' (2 * NT.countExponent l)
  exact (le_div_iff₀ hden).2 (((mul_le_mul_of_nonneg_left hcount hc.le).trans
    ((le_div_iff₀ (hden.trans_le hcount)).1 hn)).trans hsum)

/-- The frozen diagonal pairing uses the input counting measure and both square-matrix indices. -/
private def probePair (a : Fin B) (l : Layer H) : ℝ :=
  ∫ v, v (0,a) * (-E.Q l 0 (fun _ => -v (0,a))) ∂NT.tangent H 0 E.φ E.data 1 l

/-- An attainable second moment and sign preservation give a strictly positive diagonal pairing. -/
private theorem probePair_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Layer H) :
    0 < E.probePair a l := by
  let μ := NT.tangent H 0 E.φ E.data 1 l
  let J (v : NT.SiteValues 0 B) := v (0,a)
  let P (x : ℝ) := x * (-E.Q l 0 (fun _ => -x))
  have hP (x : ℝ) : 0 ≤ P x := by
    by_cases hx : x = 0
    · simp [P, hx]
    · exact (E.signed_pair_pos l hx).le
  have hid := Blocks.PLx.coord (0 : Fin 1)
  have hneg : Blocks.PLx (fun u : Rows 1 => -u 0) := by simpa using hid.const_mul (-1)
  have hQ := Blocks.PLx.comp_pl (E.optimizer.regular l 0) (fun _ : Fin 1 => hneg)
  have hPL : Blocks.PLx (fun u : Rows 1 => P (u 0)) := by
    simpa [P] using hid.mul (hQ.const_mul (-1))
  have hsq : Blocks.PLx (fun u : Rows 1 => u 0 ^ 2) := by simpa [pow_two] using hid.mul hid
  have hsecond : 0 < ∫ v, J v ^ 2 ∂μ := E.probe_test_pos a ha l _ hsq fun _ => le_rfl
  have hsum : 0 < ∫ v, (J v ^ 2 + P (J v)) ∂μ :=
    E.probe_test_pos a ha l _ (hsq.add hPL) fun x => le_add_of_nonneg_right (hP x)
  have hI₂ := Integrable.of_integral_ne_zero hsecond.ne'
  have hI : Integrable (fun v => P (J v)) μ := by
    refine ((Integrable.of_integral_ne_zero hsum.ne').sub hI₂).congr (ae_of_all _ fun v => ?_)
    simp only [Pi.sub_apply, add_sub_cancel_left]
  have hsupp := (integral_pos_iff_support_of_nonneg (fun v => sq_nonneg (J v))
    hI₂).1 hsecond
  apply (integral_pos_iff_support_of_nonneg (fun v => hP (J v)) hI).2
  refine hsupp.trans_le (measure_mono fun v hv => ?_)
  have hj : J v ≠ 0 := fun hz => hv (by simp [hz])
  exact (E.signed_pair_pos l hj).ne'

/-- A normalized projection on the original sensitivity tests the masked preactivation displacement. -/
private def preactProjection (a : Fin B) (l : Fin (H+1)) (η : ℝ) : Observable H d := fun n z =>
  let W := initial p z
  let D (i : Fin n) := (n : ℝ)^p.outInit * sensitivity E.φ E.data W l.val a i
  let Δ (i : Fin n) := preact E.φ E.data (E.weights p (singleProbe a η) 1 z) l.val a i -
    preact E.φ E.data W l.val a i
  (∑ i, D i * Δ i) / ((n : ℝ) + ∑ i, D i ^ 2)

/-- Young's inequality bounds the projection by the measured batch displacement. -/
private theorem preactProjection_le (a : Fin B) (l : Fin (H+1)) (η : ℝ)
    {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.preactProjection p a l η n z ≤ 1 + (B : ℝ) * E.movement p false false (singleProbe a η) 1 l n z := by
  let W := initial p z
  let D (i : Fin n) := (n : ℝ)^p.outInit * sensitivity E.φ E.data W l.val a i
  let Δ (i : Fin n) (b : Fin B) := preact E.φ E.data (E.weights p (singleProbe a η) 1 z) l.val b i -
    preact E.φ E.data W l.val b i
  let T := ∑ i : Fin n, ∑ b : Fin B, Δ i b ^ 2
  have hT : 0 ≤ T := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun b _ => sq_nonneg _
  have hD : 0 ≤ ∑ i, D i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hB : 0 < (B : ℝ) := by exact_mod_cast a.pos
  have hbound : (∑ i, D i * Δ i a) ≤ (∑ i, D i ^ 2) + T := by
    dsimp only [T]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    have ha : Δ i a ^ 2 ≤ ∑ b, Δ i b ^ 2 :=
      Finset.single_le_sum (fun b _ => sq_nonneg (Δ i b)) (Finset.mem_univ a)
    nlinarith [sq_nonneg (D i - Δ i a), sq_nonneg (D i), sq_nonneg (Δ i a)]
  change (∑ i, D i * Δ i a) / ((n : ℝ) + ∑ i, D i ^ 2) ≤
    1 + (B : ℝ) * (T / ((n : ℝ) * B))
  rw [show (B : ℝ) * (T / ((n : ℝ) * B)) = T / n by field_simp [hn'.ne', hB.ne'] <;> ring]
  apply (div_le_iff₀ (add_pos_of_pos_of_nonneg hn' hD)).2
  have hcancel : T / (n : ℝ) * n = T := div_mul_cancel₀ _ hn'.ne'
  nlinarith [mul_nonneg (div_nonneg hT hn'.le) hD]

/-- Width power of a single layer's diagonal contribution to the first logit variation. -/
private def logitPower (l : Layer H) : ℝ :=
  if l = Fin.last (H+1) then -p.radius l else 1 - p.outInit - p.radius l

/-- Evaluate a scalar register with zero external baseline and the prescribed learning rate. -/
private def TrainingReadout.probeEval (A : TrainingReadout H d B) (η : ℝ) : Observable H d :=
  fun n z => A.P.avg (fun row => row A.coord) (A.inputs η n 0) z

/-- The width limit specializes all power registers before the rate is varied. -/
private theorem probeEval_ae (A : TrainingReadout H d B) (η : ℝ) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => A.probeEval η n (z n)) atTop
      (𝓝 (A.P.encoded.ketAvg (fun row => row A.coord) (A.center η))) := by
  apply trainingReadout_ae
  exact tendsto_pi_nhds.2 fun j => trainingScalar_tendsto tendsto_const_nhds (A.slot j)

/-- Evaluate the masked displacement after installing the first k layer updates. -/
private def probePrefix (a : Fin B) (q : Layer H) (k : ℕ) (η : ℝ) : Observable H d := fun n z =>
  let W₀ := initial p z
  let W₁ := E.weights p (singleProbe a η) 1 z
  let W := fun e : Edge H d n => if e.layer.val < k ∨ q.val < k then W₁ e else W₀ e
  if q = Fin.last (H+1) then logits E.φ E.data W a - logits E.φ E.data W₀ a
  else (∑ i, ((n : ℝ) ^ p.outInit * sensitivity E.φ E.data W₀ q.val a i) *
    (preact E.φ E.data W q.val a i - preact E.φ E.data W₀ q.val a i)) / n

/-- The zero-rate layer coefficient is evaluated on the same normalized Jacobian as the optimizer. -/
private def frozenProbe (a : Fin B) (l : Layer H) : Observable H d := fun _ z =>
  -NT.contraction E.φ E.data (E.routine (singleProbe a 0)) 1 0
    (fun _ b => if b = a then -1 else 0) ((0,a) : NT.Site 0 B) l z

/-- The masked contraction has the downhill sign even for a non-odd optimizer. -/
private theorem frozenProbe_ae (a : Fin B) (l : Layer H) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.frozenProbe a l n (z n)) atTop
      (𝓝 (E.probePair a l)) := by
  let S := singleProbe a 0
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  have h := NT.contraction_ae E.φ E.data (E.routine S) hs 1 0
    (fun _ b => if b = a then -1 else 0) ((0,a) : NT.Site 0 B) l
    (fun n (z : (m : ℕ) → Draw H d m) => z n)
    (fun n => measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n)
  filter_upwards [h] with z hz
  simpa [frozenProbe, S, probePair, NT.operator, NT.response, NT.timeIndex, routine, ite_mul,
    mul_neg, integral_neg] using hz.neg

/-- The activation slope on a segment, including a segment of length zero. -/
private def probeSlope (φ : ℝ → ℝ) (u v : ℝ) : ℝ :=
  ∫ s in (0 : ℝ)..1, deriv φ ((1-s)*u + s*v)

/-- The same segment kernel computes both the finite difference and its diagonal value. -/
private theorem probeSlope_spec (u v : ℝ) :
    (v-u) * probeSlope E.φ u v = E.φ v - E.φ u ∧
      probeSlope E.φ u u = deriv E.φ u := by
  let x (s : ℝ) := (1-s)*u + s*v
  have dx (s : ℝ) : HasDerivAt x (v-u) s := by
    convert (((hasDerivAt_const s (1 : ℝ)).sub (hasDerivAt_id s)).mul_const u).add
      ((hasDerivAt_id s).mul_const v) using 1
    · funext t
      simp [x]
    · ring
  obtain ⟨_, _, h⟩ := E.activation.derivative
  have hd : Continuous (deriv E.φ) := h.continuous.comp
    (show Continuous (fun t : ℝ => fun _ : Fin 1 => t) by fun_prop)
  have hg (s : ℝ) : HasDerivAt (fun t => E.φ (x t)) ((v-u) * deriv E.φ (x s)) s := by
    simpa only [Function.comp_def, mul_comm] using
      ((E.activation.diff (x s)).hasDerivAt.comp s (dx s))
  have hc : Continuous (fun s => (v-u) * deriv E.φ (x s)) :=
    continuous_const.mul (hd.comp (by dsimp [x]; fun_prop))
  constructor
  · have he := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (a := (0 : ℝ)) (b := 1) (fun s _ => hg s) (hc.intervalIntegrable _ _)
    rw [intervalIntegral.integral_const_mul] at he
    simpa [probeSlope, x] using he
  · simp only [probeSlope, show ∀ s : ℝ, (1-s)*u + s*u = u from fun s => by ring]
    simp

/-- Interpolation is a contraction of the endpoint pair for every point of the unit segment. -/
private theorem probeSlope_pl : Blocks.PLx (fun z : Rows 2 => probeSlope E.φ (z 0) (z 1)) := by
  obtain ⟨L,k,h⟩ := E.activation.derivative
  have hp : Limits.PLn (fun z : Rows 1 => deriv E.φ (z 0)) |L| k :=
    (show Limits.PLn _ L k from h).abs
  have hd : Continuous (deriv E.φ) := h.continuous.comp
    (show Continuous (fun t : ℝ => fun _ : Fin 1 => t) by fun_prop)
  let mix (s : ℝ) (z : Rows 2) := (1-s)*z 0 + s*z 1
  have hm (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) (z : Rows 2) : |mix s z| ≤ ‖z‖ := by
    have h0 : |z 0| ≤ ‖z‖ := norm_le_pi_norm z 0
    have h1 : |z 1| ≤ ‖z‖ := norm_le_pi_norm z 1
    calc
      _ ≤ |(1-s)*z 0| + |s*z 1| := abs_add_le _ _
      _ ≤ (1-s)*‖z‖ + s*‖z‖ := by
        rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hs.2), abs_of_nonneg hs.1]
        exact add_le_add (mul_le_mul_of_nonneg_left h0 (sub_nonneg.mpr hs.2))
          (mul_le_mul_of_nonneg_left h1 hs.1)
      _ = _ := by ring
  have cont (z : Rows 2) : Continuous (fun s => deriv E.φ (mix s z)) :=
    hd.comp (by dsimp [mix]; fun_prop)
  refine ⟨|L|, k, fun z w => ?_⟩
  change |(∫ s in (0 : ℝ)..1, deriv E.φ (mix s z)) -
    (∫ s in (0 : ℝ)..1, deriv E.φ (mix s w))| ≤ _
  rw [← intervalIntegral.integral_sub ((cont z).intervalIntegrable _ _)
    ((cont w).intervalIntegrable _ _)]
  have hbound (s : ℝ) (hs : s ∈ Set.uIoc (0 : ℝ) 1) :
      ‖deriv E.φ (mix s z) - deriv E.φ (mix s w)‖ ≤
        |L| * (1 + ‖z‖ + ‖w‖)^k * ‖z-w‖ := by
    rw [Set.uIoc_of_le zero_le_one] at hs
    have ht : s ∈ Set.Icc (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
    have hdiff : mix s z - mix s w = mix s (z-w) := by
      simp only [mix, Pi.sub_apply]
      ring
    have hb := hp (fun _ => mix s z) (fun _ => mix s w)
    change |deriv E.φ (mix s z) - deriv E.φ (mix s w)| ≤
      |L| * (1 + ‖fun _ : Fin 1 => mix s z‖ + ‖fun _ : Fin 1 => mix s w‖)^k *
        ‖fun _ : Fin 1 => mix s z - mix s w‖ at hb
    simp only [pi_norm_const, Real.norm_eq_abs] at hb
    rw [hdiff] at hb
    exact hb.trans (mul_le_mul
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [hm s ht z, hm s ht w]) k) (abs_nonneg L))
      (hm s ht (z-w)) (abs_nonneg _) (by positivity))
  simpa only [Real.norm_eq_abs, sub_zero, abs_one, mul_one] using
    intervalIntegral.norm_integral_le_of_norm_le_const hbound

/-- A PL register propagates a unit displacement even when its scalar gain vanishes. -/
private theorem probe_secant_kernel :
    ∃ g : Rows 3 → ℝ, Blocks.PLx g ∧ ∀ u t v : ℝ,
      (E.φ (u+t*v) - E.φ u = t * g ![u,t,v]) ∧
        g ![u,0,v] = v * deriv E.φ u := by
  let g (z : Rows 3) := z 2 * probeSlope E.φ (z 0) (z 0 + z 1 * z 2)
  refine ⟨g, (Blocks.PLx.coord (2 : Fin 3)).mul ?_, fun u t v => ?_⟩
  · exact Blocks.PLx.comp_pl E.probeSlope_pl (s := ![fun z : Rows 3 => z 0,
      fun z => z 0 + z 1 * z 2]) (fun j => by
        fin_cases j
        · exact Blocks.PLx.coord 0
        · exact (Blocks.PLx.coord 0).add ((Blocks.PLx.coord 1).mul (Blocks.PLx.coord 2)))
  · have he := (E.probeSlope_spec u (u+t*v)).1
    constructor
    · change E.φ (u+t*v) - E.φ u = t * (v * probeSlope E.φ u (u+t*v))
      rw [← he]
      ring
    · change v * probeSlope E.φ u (u+0*v) = v * deriv E.φ u
      rw [zero_mul, add_zero, (E.probeSlope_spec u u).2]

/-- Carry a unit preactivation displacement through the common upper matrices. -/
private def probeTail {n : ℕ} (U : Weights H d n) (a : Fin B) (k : ℕ)
    (g : Rows 3 → ℝ) (t : ℝ) (v : Rows n) : ℕ → Rows n
  | 0 => v
  | r+1 => if h : k+r < H then
      Ops.linear 1 (fun i j => U (.middle ⟨k+r,h⟩ i j)) (fun j =>
        g ![preact E.φ E.data U (k+r) a j, t, probeTail U a k g t v r j])
    else 0

/-- The unit displacement factors out of an arbitrary common forward suffix. -/
private theorem probeTail_spec {n : ℕ} (U V : Weights H d n) (a : Fin B) (k : ℕ)
    (g : Rows 3 → ℝ) (hg : ∀ u t v : ℝ, E.φ (u+t*v) - E.φ u = t * g ![u,t,v])
    (t : ℝ) (v : Rows n) (hstart : ∀ i, preact E.φ E.data V k a i -
      preact E.φ E.data U k a i = t*v i) (r : ℕ)
    (hmat : ∀ l : Fin H, k ≤ l.val → l.val < k+r → ∀ i j, V (.middle l i j) = U (.middle l i j)) :
    ∀ i, preact E.φ E.data V (k+r) a i - preact E.φ E.data U (k+r) a i =
      t * E.probeTail U a k g t v r i := by
  induction r with
  | zero => exact hstart
  | succ r ih =>
    intro i
    by_cases h : k+r < H
    · have hprev := ih (fun l h₁ h₂ => hmat l h₁ (by omega))
      have hw := hmat ⟨k+r,h⟩ (Nat.le_add_right k r) (by
        change k + r < k + (r+1)
        omega)
      rw [← add_assoc]
      simp only [preact, probeTail, dif_pos h, Ops.linear_apply, mul_one, hw,
        ← Finset.sum_sub_distrib, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      have he : preact E.φ E.data V (k+r) a j =
          preact E.φ E.data U (k+r) a j + t * E.probeTail U a k g t v r j := by
        linarith only [hprev j]
      rw [← mul_sub, he, hg]
      ring
    · simp [Nat.add_succ, preact, probeTail, h]

/-- All stable initializations use identical physical weights in the forward hidden prefix. -/
private theorem probe_initial_preact {m : AbcdParam (H+1)} (hi : p.InitStable) (hm : m.InitStable)
    {n : ℕ} (z : Draw H d n) (a : Fin B) (k : ℕ) :
    preact E.φ E.data (initial p z) k a = preact E.φ E.data (initial m z) k a := by
  have hw (l : Fin (H+1)) := (hi.1 l).trans (hm.1 l).symm
  have hin : p.a 0 + p.b 0 = m.a 0 + m.b 0 := hw 0
  exact E.preact_congr_prefix k a (fun i j => by simp only [initial, Edge.layer, hin])
    (fun l _ i j => by simp only [initial, Edge.layer, hw l.succ])

/-- The normalized reverse sweep at stable initialization is independent of the readout exponent. -/
private theorem probe_scaled_sensitivity {m : AbcdParam (H+1)} (hi : p.InitStable)
    (hm : m.InitStable) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (a : Fin B) (k : ℕ) (i : Fin n) :
    (n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) k a i =
      (n : ℝ)^m.outInit * sensitivity E.φ E.data (initial m z) k a i := by
  have hp : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hw (l : Fin (H+1)) : p.a l.castSucc + p.b l.castSucc = m.a l.castSucc + m.b l.castSucc :=
    (hi.1 l).trans (hm.1 l).symm
  have hmid (l : Fin H) (i j : Fin n) :
      initial p z (.middle l i j) = initial m z (.middle l i j) := by
    simp only [initial, Edge.layer, hw l.succ]
  have hpre := E.probe_initial_preact p hi hm z a
  have hup (b : ℕ) (i : Fin n) :
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) b a i =
        (n : ℝ)^m.outInit * upstream E.φ E.data (initial m z) b a i := by
    induction b generalizing i with
    | zero =>
      change (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * _) =
        (n : ℝ)^m.outInit * ((n : ℝ)^(-m.outInit) * _)
      simp only [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero]
    | succ b ih =>
      by_cases h : b < H
      · simp only [upstream, dif_pos h, Ops.linearT_apply, mul_one, Finset.mul_sum, hmid, hpre]
        apply Finset.sum_congr rfl
        intro j _
        linear_combination
          (initial m z (.middle ⟨H-1-b, by omega⟩ j i) *
            deriv E.φ (preact E.φ E.data (initial m z) (H-b) a j)) * ih j
      · simp [upstream, h]
  simp only [sensitivity, ← mul_assoc, hup, hpre]

/-- The first update uses only the frozen Jacobian on the masked column. -/
private theorem probe_first_weight (a : Fin B) (η : ℝ) {n : ℕ} (z : Draw H d n)
    (e : Edge H d n) :
    E.weights p (singleProbe a η) 1 z e = initial p z e -
      η * (n : ℝ)^(-(p.a e.layer + p.c e.layer)) *
        E.Q e.layer 0 (fun _ => -((n : ℝ)^(p.d e.layer-p.a e.layer) *
          jacobian E.φ E.data (initial p z) a e)) := by
  have hgrad (s : Fin 1) : optimizerInput p E.φ E.data (E.routine (singleProbe a η))
      s.val (initial p z) e = -((n : ℝ)^(p.d e.layer-p.a e.layer) *
        jacobian E.φ E.data (initial p z) a e) := by
    simp [optimizerInput, singleProbe, routine, ite_mul]
  simp only [weights, trained, history, Fin.snoc_last, sub_zero, one_mul, plain, div_one,
    rawUpdate, hgrad]
  rfl

/-- The input displacement retains the signed coordinates of the original example. -/
private theorem probe_input_step (hg : p.InitFaithful) (a b : Fin B) (η : ℝ) {n : ℕ}
    (z : Draw H d n) (i : Fin n) :
    preact E.φ E.data (E.weights p (singleProbe a η) 1 z) 0 b i -
        preact E.φ E.data (initial p z) 0 b i =
      η * (n : ℝ)^(-p.radius 0) * ∑ j,
        -E.Q 0 0 (fun _ => -(((n : ℝ)^p.outInit *
          sensitivity E.φ E.data (initial p z) 0 a i) * E.data a j)) * E.data b j := by
  have hd : p.d 0 - p.a 0 = p.outInit := by
    have h : p.d 0 = p.a 0 + p.outInit := hg.1 0
    linarith
  have hr : p.a 0 + p.c 0 = p.radius 0 := by simp [AbcdParam.radius, add_comm]
  simp only [preact, Ops.linear_apply, mul_one, E.probe_first_weight p, Edge.layer, hd,
    hr, jacobian, ← mul_assoc, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- Apply the signed frozen update to the trained operand, in units of one layer gain. -/
private def probeSeed (a c : Fin B) (η : ℝ) {n : ℕ} (z : Draw H d n) : ℕ → Rows n
  | 0 => fun i => ∑ b, -E.Q 0 0 (fun _ => -(((n : ℝ)^p.outInit *
      sensitivity E.φ E.data (initial p z) 0 a i) * E.data a b)) * E.data c b
  | k+1 => if hk : k < H then fun i =>
      (∑ b, let e : Edge H d n := .middle ⟨k,hk⟩ i b;
            -E.Q e.layer 0 (fun _ => -((n : ℝ)^(p.d e.layer - p.a e.layer) *
              jacobian E.φ E.data (initial p z) a e)) *
                E.φ (preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k c b)) / n
    else 0

/-- Adjacent prefixes share their operand and differ at the insertion by exactly one gain. -/
private theorem probeSeed_spec (hg : p.InitFaithful) (a c : Fin B) (η : ℝ) {n : ℕ}
    (hn : 0 < n) (z : Draw H d n) (j : Fin (H+1)) (U V : Weights H d n)
    (before : ∀ e : Edge H d n, e.layer.val < j.val →
      U e = E.weights p (singleProbe a η) 1 z e ∧ V e = E.weights p (singleProbe a η) 1 z e)
    (atLayer : ∀ e : Edge H d n, e.layer = j.castSucc →
      U e = initial p z e ∧ V e = E.weights p (singleProbe a η) 1 z e) (i : Fin n) :
    preact E.φ E.data V j.val c i - preact E.φ E.data U j.val c i =
      η * (n : ℝ)^(-p.radius j.castSucc) * E.probeSeed p a c η z j.val i := by
  obtain ⟨k,hk⟩ := j
  cases k with
  | zero =>
    have hw (b : Fin d) := atLayer (.input i b) rfl
    change preact E.φ E.data V 0 c i - preact E.φ E.data U 0 c i =
      η * (n : ℝ)^(-p.radius 0) * E.probeSeed p a c η z 0 i
    simpa only [preact, Ops.linear_apply, mul_one, fun b => (hw b).1, fun b => (hw b).2,
      probeSeed] using E.probe_input_step p hg a c η z i
  | succ k =>
    have hlt : k < H := Nat.lt_of_succ_lt_succ hk
    let b : Fin H := ⟨k,hlt⟩
    let l := b.succ.castSucc
    let T := E.weights p (singleProbe a η) 1 z
    have hbelow (e : Edge H d n) (h : e.layer.val ≤ k) := before e (Nat.lt_succ_of_le h)
    have hpre (X : Weights H d n) (hx : ∀ e : Edge H d n, e.layer.val ≤ k → X e = T e) :
        preact E.φ E.data X k c = preact E.φ E.data T k c :=
      E.preact_congr_prefix k c (fun i j => hx _ (Nat.zero_le _))
        (fun m hm i j => hx _ (Nat.succ_le_of_lt hm))
    have hu := hpre U (fun e h => (hbelow e h).1)
    have hv := hpre V (fun e h => (hbelow e h).2)
    have hw (u : Fin n) := atLayer (.middle b i u) (Fin.ext rfl)
    have hp : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    have hs : (n : ℝ)^(-(p.a l + p.c l)) = (n : ℝ)^(-p.radius l) / n := by
      conv_rhs => rhs; rw [← Real.rpow_one (n : ℝ)]
      rw [← Real.rpow_sub hp]
      congr 1
      simp [l, AbcdParam.radius, add_comm] <;> ring
    change preact E.φ E.data V (k+1) c i - preact E.φ E.data U (k+1) c i =
      η * (n : ℝ)^(-p.radius l) * E.probeSeed p a c η z (k+1) i
    simp only [preact, probeSeed, dif_pos hlt, Ops.linear_apply, mul_one, hv, hu,
      ← Finset.sum_sub_distrib, Finset.sum_div, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro u _
    rw [(hw u).1, (hw u).2, E.probe_first_weight p]
    change (_ - η*(n : ℝ)^(-(p.a l+p.c l))*_) * _ - _ * _ = _
    rw [hs]
    dsimp only [T]
    ring

/-- Replay the empirical frozen contraction as a register independent of the rate. -/
private theorem frozenProbe_register (a : Fin B) (j : Layer H) :
    ∃ A : TrainingReadout H d B, ∀ η n, 0 < n → ∀ z : Draw H d n,
      A.probeEval η n z = E.frozenProbe a j n z := by
  let S := singleProbe a 0
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then -1 else 0
  have hf := (NT.response_tests (E.routine S) j 0 (hs.optimizer j 0) χ).1 ((0,a) : NT.Site 0 B)
  obtain ⟨C,hC⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 j _ hf
  let D : Readout H d :=
    { C with
      test := fun w => -C.test w
      regular := by simpa only [neg_one_mul] using C.regular.const_mul (-1) }
  obtain ⟨P,K,addr,_,hP⟩ := Clip.mu_history_registers (p := 0) E.φ E.data (E.routine S) hs
    1 0 (fun _ _ _ => 0) (fun _ _ _ => Blocks.PLx.const 0) (fun _ : Fin 1 => D)
    (fun _ _ => 0) (fun _ _ _ _ => Blocks.PLx.const 0)
  let A : TrainingReadout H d B := ⟨0,K,P,Fin.elim0,addr (.probe 0)⟩
  refine ⟨A, fun η n hn z => ?_⟩
  have h (i : Fin n) : P.rows K (A.inputs η n 0) z i (addr (.probe 0)) =
      -C.test (C.program.rows C.K 0 z i) := (hP n hn _ z i).1 (.probe 0)
  change (∑ i, P.rows K (A.inputs η n 0) z i (addr (.probe 0))) / n =
    -NT.contraction E.φ E.data (E.routine S) 1 0 _ _ j z
  have he : C.eval z = NT.contraction E.φ E.data (E.routine S) 1 0 χ ((0,a) : NT.Site 0 B) j z :=
    hC n hn z
  rw [← he]
  simp only [h, Finset.sum_neg_distrib, neg_div, Readout.eval, PrimitiveProgram.avg]

/-- Masked hidden gradients agree across faithful stable initializations on the same draw. -/
private theorem probe_hidden_jacobian {m : AbcdParam (H+1)}
    (hi : p.InitStable) (hg : p.InitFaithful) (hm : m.InitStable) (hmQ : m.InitFaithful)
    {n : ℕ} (hn : 0 < n) (z : Draw H d n) (a : Fin B) (e : Edge H d n) :
    (n : ℝ)^(p.d e.layer-p.a e.layer) * jacobian E.φ E.data (initial p z) a e =
      (n : ℝ)^(m.d e.layer-m.a e.layer) * jacobian E.φ E.data (initial m z) a e := by
  have hd (l : Fin (H+1)) : p.d l.castSucc - p.a l.castSucc = p.outInit := by rw [hg.1]; ring
  have hd' (l : Fin (H+1)) : m.d l.castSucc - m.a l.castSucc = m.outInit := by rw [hmQ.1]; ring
  have hs := E.probe_scaled_sensitivity p hi hm hn z a
  have hf := E.probe_initial_preact p hi hm z a
  cases e with
  | input i b =>
    have h : p.d 0-p.a 0 = p.outInit := hd 0
    have h' : m.d 0-m.a 0 = m.outInit := hd' 0
    simp only [Edge.layer, jacobian, h, h', ← mul_assoc, hs]
  | middle k i j => simp only [Edge.layer, jacobian, hd, hd', ← mul_assoc, hs, hf]
  | output i => simp only [Edge.layer, jacobian, hg.2, hmQ.2, sub_self, Real.rpow_zero, one_mul, hf]

/-- Layer gains in the μ program reproduce the masked hidden features at step one. -/
private theorem probe_mu_features (hi : p.InitStable) (hg : p.InitFaithful) (a : Fin B)
    (η : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (γ : Layer H → ℝ) (k : ℕ)
    (hγ : ∀ l : Fin (H+1), l.val ≤ k → γ l.castSucc = η*(n : ℝ)^(-p.radius l.castSucc)) :
    let past := history (AbcdParam.mup (H+1)) E.φ E.data (E.routine (singleProbe a 1)) 0
      (fun _ _ _ _ l => (γ l)⁻¹) z 1
    ∀ c, preact E.φ E.data (past 1) k c =
      preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k c := by
  let m := AbcdParam.mup (H+1)
  have hm : m.UniformConditions 0 := (AbcdParam.uniform_unique m (by norm_num) (by norm_num)).mpr
    ⟨0, by simp [m, AbcdParam.mup, AbcdParam.shift]⟩
  let S := singleProbe a 1
  let past := history m E.φ E.data (E.routine S) 0 (fun _ _ _ _ l => (γ l)⁻¹) z 1
  have hw (l : Fin (H+1)) (hl : l.val ≤ k) (e : Edge H d n) (he : e.layer = l.castSucc) :
      past 1 e = E.weights p (singleProbe a η) 1 z e := by
    have hinit : initial m z e = initial p z e := by simp only [initial, he, hm.1.1 l, hi.1 l]
    have hraw : rawUpdate m E.φ E.data (E.routine S) 0 (fun _ => initial m z) e =
        E.Q e.layer 0 (fun _ => -((n : ℝ)^(p.d e.layer-p.a e.layer) *
          jacobian E.φ E.data (initial p z) a e)) := by
      apply congrArg (E.Q e.layer 0)
      funext s
      simp [optimizerInput, S, singleProbe, routine, ite_mul,
        E.probe_hidden_jacobian p hi hg hm.1 hm.2.1 hn z a e]
    have hs : (n : ℝ)^(-(m.a e.layer + m.c e.layer)) * (n : ℝ)^(-p.radius e.layer) =
        (n : ℝ)^(-(p.a e.layer + p.c e.layer)) := by
      rw [← Real.rpow_add (Nat.cast_pos.mpr hn), he]
      have hr := hm.2.2.1 l
      unfold AbcdParam.radius at hr ⊢
      congr 1
      linarith
    change history m E.φ E.data (E.routine S) 0 (fun _ _ _ _ l => (γ l)⁻¹) z 1 (Fin.last 1) e = _
    rw [history, Fin.snoc_last, E.probe_first_weight p]
    change (1-(0 : ℝ)) * initial m z e - 1*(n : ℝ)^(-(m.a e.layer+m.c e.layer)) *
      rawUpdate m E.φ E.data (E.routine S) 0 (fun _ => initial m z) e / (γ e.layer)⁻¹ = _
    rw [hinit, hraw, ← hs, div_inv_eq_mul, he, hγ l hl]
    ring
  exact fun c => E.preact_congr_prefix k c (fun i b => hw 0 (Nat.zero_le _) (.input i b) rfl)
    (fun l hl i j => hw l.succ (Nat.succ_le_of_lt hl) (.middle l i j) rfl)

/-- Keep the initial adjoints and the trained operand of a hidden prefix in one primitive program. -/
private theorem probe_history_register (hi : p.InitStable) (hg : p.InitFaithful) (a : Fin B)
    (k : ℕ) (hr : ∀ l : Fin (H+1), l.val ≤ k → 0 ≤ p.radius l.castSucc)
    (F : (Clip.MuSlot H d B 1 0 → ℝ) → (Clip.MuSlot H d B 1 0 → ℝ) → ℝ)
    (hF : Clip.MuKernelPL F) :
    ∃ (A : TrainingReadout H d B) (addr : Clip.MuSlot H d B 1 0 → Fin (A.K+A.K)),
      (∀ l : Fin (H+1), ∃ i j : Fin A.J, ∀ η n, A.inputs η n 0 i * A.inputs η n 0 j =
        η*(n : ℝ)^(-max (p.radius l.castSucc) 0)) ∧
      ∀ η n, 0 < n → ∀ z : Draw H d n, ∃ x : Fin n → Clip.MuSlot H d B 1 0 → ℝ,
        (∀ i s, A.P.rows A.K (A.inputs η n 0) z i (addr s) = x i s) ∧
        (∀ i, A.P.rows A.K (A.inputs η n 0) z i A.coord = (∑ b, F (x i) (x b)) / n) ∧
        (∀ i l b, x i (.feature 0 l b) = E.φ (preact E.φ E.data (initial p z) l.val b i)) ∧
        (∀ i l, x i (.adjoint 0 l a) = (n : ℝ)^p.outInit *
          sensitivity E.φ E.data (initial p z) l.val a i) ∧
        ∀ i l b, l.val ≤ k → x i (.feature 1 l b) =
          E.φ (preact E.φ E.data (E.weights p (singleProbe a η) 1 z) l.val b i) := by
  let S := singleProbe a 1
  let m := AbcdParam.mup (H+1)
  have hm : m.UniformConditions 0 := (AbcdParam.uniform_unique m (by norm_num) (by norm_num)).mpr
    ⟨0, by simp [m, AbcdParam.mup, AbcdParam.shift]⟩
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  let o := Fin.last (H+1)
  let slot : Layer H → TrainingScalar B :=
    Fin.lastCases .rate (fun l => .power (max (p.radius l.castSucc) 0) (le_max_right _ _))
  let gain (c : Rows ((H+1)+1)) : Clip.Gains H :=
    fun _ => Fin.lastCases 0 (fun l => c o * c l.castSucc)
  have hgPL (s : ℕ) (l : Layer H) : Blocks.PLx (fun c => gain c s l) := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨b,rfl⟩ | rfl
    · simpa only [gain, Fin.lastCases_castSucc] using (Blocks.PLx.coord o).mul (Blocks.PLx.coord b.castSucc)
    · simpa only [gain, Fin.lastCases_last] using Blocks.PLx.const (n := (H+1)+1) 0
  obtain ⟨P,K,addr,j,hP⟩ := Clip.mu_history_registers E.φ E.data (E.routine S) hs 1 1 gain
    (fun s _ => hgPL s) Fin.elim0 F hF
  let A : TrainingReadout H d B := ⟨_,K,P,slot,j⟩
  refine ⟨A, addr, ?_, fun η n hn z => ?_⟩
  · exact fun l => ⟨o,l.castSucc,fun η n => by
      simp [A, o, TrainingReadout.inputs, slot, TrainingScalar.value]⟩
  let c := A.inputs η n 0
  have hγ (l : Fin (H+1)) (hl : l.val ≤ k) :
      gain c 0 l.castSucc = η*(n : ℝ)^(-p.radius l.castSucc) := by
    simp [gain, c, A, TrainingReadout.inputs, slot, o, TrainingScalar.value, max_eq_left (hr l hl)]
  let past := history m E.φ E.data (E.routine S) (1-1)
    (fun _ s _ _ l => (gain c s l)⁻¹) z 1
  have hold : past 0 = initial m z := by
    change Fin.snoc (α := fun _ => Weights H d n) (fun _ : Fin 1 => initial m z) _
      (0 : Fin 1).castSucc = _
    rw [Fin.snoc_castSucc]
  let x := Clip.muSlotValue E.φ E.data (E.routine S) past (m := 0) Fin.elim0 z
  refine ⟨x, fun i => (hP n hn c z i).1, fun i => (hP n hn c z i).2, ?_, ?_, ?_⟩
  · intro i l b
    change E.φ (preact E.φ E.data (past 0) l.val b i) = _
    rw [hold, ← E.probe_initial_preact p hi hm.1 z b]
  · intro i l
    change (n : ℝ) * sensitivity E.φ E.data (past 0) l.val a i = _
    rw [hold, E.probe_scaled_sensitivity p hi hm.1 hn z a l.val i]
    have hout : m.outInit = 1 := by simpa only [sub_zero] using hm.2.2.2.2
    rw [hout, Real.rpow_one]
  · intro i l b hl
    have hnow := E.probe_mu_features p hi hg a η hn z (gain c 0) l.val (fun b hb => hγ b (hb.trans hl))
    simpa only [x, Clip.muSlotValue, past, sub_self, gain] using congrArg E.φ (congrFun (hnow b) i)

/-- The readout insertion pairs the initial optimizer bar with the trained last feature. -/
private theorem probe_output_register (hi : p.InitStable) (hg : p.InitFaithful) (a : Fin B)
    (hr : ∀ l : Fin (H+1), 0 ≤ p.radius l.castSucc) :
    ∃ A : TrainingReadout H d B, ∀ η n, 0 < n → ∀ z : Draw H d n,
      A.probeEval η n z = (∑ i, -E.Q (Fin.last (H+1)) 0 (fun _ =>
        -E.φ (preact E.φ E.data (initial p z) H a i)) *
        E.φ (preact E.φ E.data (E.weights p (singleProbe a η) 1 z) H a i)) / n := by
  let o := Fin.last (H+1)
  let F (x : Clip.MuSlot H d B 1 0 → ℝ) (_ : Clip.MuSlot H d B 1 0 → ℝ) :=
    -E.Q o 0 (fun _ => -x (.feature 0 (Fin.last H) a)) * x (.feature 1 (Fin.last H) a)
  have hF : Clip.MuKernelPL F := by
    intro k x y hx hy
    have hneg := (hx (.feature 0 (Fin.last H) a)).const_mul (-1)
    have hQ := Blocks.PLx.comp_pl (E.optimizer.regular o 0) (fun _ : Fin 1 => hneg)
    simpa only [F, neg_one_mul] using (hQ.const_mul (-1)).mul (hx (.feature 1 (Fin.last H) a))
  obtain ⟨A,_,_,h⟩ := E.probe_history_register p hi hg a H (fun l _ => hr l) F hF
  refine ⟨A,fun η n hn z => ?_⟩
  obtain ⟨x,_,he,hinit,_,hnow⟩ := h η n hn z
  change (∑ i, A.P.rows A.K (A.inputs η n 0) z i A.coord) / n = _
  apply congrArg (fun r : ℝ => r / n)
  apply Finset.sum_congr rfl
  intro i _
  rw [he]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [F, hinit, hnow i (Fin.last H) a le_rfl, Fin.val_last, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hn']
  rfl

/-- A square insertion averages the frozen bar against the trained incoming column. -/
private theorem probe_middle_register (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (b : Fin H) (hr : ∀ l : Fin (H+1), l.val ≤ b.val → 0 ≤ p.radius l.castSucc) :
    ∃ A : TrainingReadout H d B, ∀ η n, 0 < n → ∀ z : Draw H d n,
      A.probeEval η n z = (∑ i, ((n : ℝ)^p.outInit *
        sensitivity E.φ E.data (initial p z) (b.val+1) a i) * E.probeSeed p a a η z (b.val+1) i) / n := by
  let l := b.succ.castSucc
  let F (x y : Clip.MuSlot H d B 1 0 → ℝ) :=
    let d₀ := x (.adjoint 0 b.succ a)
    d₀ * (-E.Q l 0 (fun _ => -(d₀*y (.feature 0 b.castSucc a))) * y (.feature 1 b.castSucc a))
  have hF : Clip.MuKernelPL F := by
    intro k x y hx hy
    have hd := hx (.adjoint 0 b.succ a)
    have harg := (hd.mul (hy (.feature 0 b.castSucc a))).const_mul (-1)
    have hQ := Blocks.PLx.comp_pl (E.optimizer.regular l 0) (fun _ : Fin 1 => harg)
    simpa only [F, neg_one_mul] using hd.mul ((hQ.const_mul (-1)).mul (hy (.feature 1 b.castSucc a)))
  obtain ⟨A,_,_,h⟩ := E.probe_history_register p hi hg a b.val hr F hF
  refine ⟨A,fun η n hn z => ?_⟩
  obtain ⟨x,_,he,hinit,had,hnow⟩ := h η n hn z
  have hexp : p.d b.succ.castSucc - p.a b.succ.castSucc = p.outInit := by
    rw [hg.1 b.succ]
    ring
  change (∑ i, A.P.rows A.K (A.inputs η n 0) z i A.coord) / n = _
  apply congrArg (fun t : ℝ => t / n)
  apply Finset.sum_congr rfl
  intro i _
  rw [he]
  simp only [F, hinit, had, fun u => hnow u b.castSucc a le_rfl, Fin.val_castSucc, Fin.val_succ,
    probeSeed, dif_pos b.isLt, Edge.layer, jacobian, Fin.eta, hexp, ← mul_div_assoc,
    Finset.mul_sum, ← mul_assoc]
  rfl

/-- The frozen output contraction uses the untrained last feature in both factors. -/
private theorem probe_output_frozen (hi : p.InitStable) (a : Fin B) {n : ℕ} (z : Draw H d n) :
    E.frozenProbe a (Fin.last (H+1)) n z =
      (∑ i, -E.Q (Fin.last (H+1)) 0 (fun _ => -E.φ (preact E.φ E.data (initial p z) H a i)) *
        E.φ (preact E.φ E.data (initial p z) H a i)) / n := by
  let m := AbcdParam.ntp (H+1)
  let o := Fin.last (H+1)
  have hm : m.UniformConditions (1/2) := (AbcdParam.uniform_unique m (by norm_num) le_rfl).mpr
    ⟨0, by simp [m, AbcdParam.ntp, AbcdParam.shift]⟩
  let x (i : Fin n) := E.φ (preact E.φ E.data (initial p z) H a i)
  have hJ (i : Fin n) : NT.baseTangent (T := 0) E.φ E.data 1 z (.output i) (0,a) = x i := by
    change (n : ℝ)^(m.d o-m.a o) * jacobian E.φ E.data (fun e => 1^((0 : Fin 1).val) *
      initial m z e) a (.output i) = _
    have ho : m.d o - m.a o = 0 := sub_eq_zero.mpr hm.2.1.2
    simp only [ho, Real.rpow_zero, one_pow, one_mul, jacobian, x,
      E.probe_initial_preact p hi hm.1 z a H]
  have hresp (i : Fin n) : NT.response E.Q o 0 (fun _ b => if b = a then -1 else 0)
      (NT.baseTangent (T := 0) E.φ E.data 1 z (.output i)) = E.Q o 0 (fun _ => -x i) := by
    apply congrArg (E.Q o 0)
    funext s
    have htime : NT.timeIndex 0 s.val = 0 := Fin.eq_zero _
    have htime₀ : NT.timeIndex 0 0 = 0 := Fin.eq_zero _
    simp [NT.response, htime, htime₀, ite_mul, hJ]
  have hden : 2*NT.countExponent o = 1 := by norm_num [NT.countExponent, o]
  change E.frozenProbe a o n z = (∑ i, -E.Q o 0 (fun _ => -x i) * x i) / n
  have h₀ : o.val ≠ 0 := Nat.succ_ne_zero H
  have hm' : ¬ o.val ≤ H := Nat.not_succ_le_self H
  simp only [frozenProbe, NT.contraction, hden, Real.rpow_one, layerSum, dif_neg h₀,
    dif_neg hm', routine, hresp, hJ, ← neg_div, ← Finset.sum_neg_distrib]
  apply congrArg (fun y : ℝ => y / n)
  exact Finset.sum_congr rfl fun i _ => by ring

/-- At zero gain the forward unit variation pairs with the ordinary reverse sweep. -/
private theorem probeTail_adjoint {n : ℕ} (W : Weights H d n) (a : Fin B) (k : ℕ)
    (g : Rows 3 → ℝ) (hg : ∀ u v, g ![u,0,v] = v * deriv E.φ u)
    (v : Rows n) (r : ℕ) (hr : k+r ≤ H) :
    (∑ i, sensitivity E.φ E.data W (k+r) a i * E.probeTail W a k g 0 v r i) =
      ∑ i, sensitivity E.φ E.data W k a i * v i := by
  induction r with
  | zero => rfl
  | succ r ih =>
    let t := k+r
    have ht : k + r < H := hr
    let l : Fin H := ⟨t,ht⟩
    let gate (i : Fin n) := deriv E.φ (preact E.φ E.data W t a i)
    have hback (b : Fin n) : sensitivity E.φ E.data W t a b =
        (∑ i, sensitivity E.φ E.data W (t+1) a i * W (.middle l i b)) * gate b := by
      have hh : H-t = (H-(t+1))+1 := by omega
      have hu : H-(t+1) < H := by omega
      have he : (⟨H-1-(H-(t+1)), by omega⟩ : Fin H) = l := Fin.ext (by dsimp [l]; omega)
      change upstream E.φ E.data W (H-t) a b * gate b = _
      rw [hh, upstream, dif_pos hu, Ops.linearT_apply, mul_one]
      simp only [he, show H-(H-(t+1)) = t+1 by omega, sensitivity]
    rw [← ih (Nat.le_of_succ_le hr), ← add_assoc]
    simp only [probeTail, dif_pos ht, Ops.linear_apply, mul_one, hg, Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro b _
    change _ = sensitivity E.φ E.data W t a b * E.probeTail W a k g 0 v r b
    rw [hback]
    simp only [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- The zero-gain seed contracts to the normalized frozen Jacobian, including both square indices. -/
private theorem probeSeed_frozen (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (j : Fin (H+1)) {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    (∑ i, ((n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) j.val a i) *
      E.probeSeed p a a 0 z j.val i) / n = E.frozenProbe a j.castSucc n z := by
  let m := AbcdParam.ntp (H+1)
  have hm : m.UniformConditions (1/2) := (AbcdParam.uniform_unique m (by norm_num) le_rfl).mpr
    ⟨0, by simp [m, AbcdParam.ntp, AbcdParam.shift]⟩
  let J (e : Edge H d n) := (n : ℝ)^(p.d e.layer-p.a e.layer) * jacobian E.φ E.data (initial p z) a e
  have hJ (e : Edge H d n) : NT.baseTangent (T := 0) E.φ E.data 1 z e (0,a) = J e := by
    simpa only [NT.baseTangent, one_pow, one_mul, J, m] using
      (E.probe_hidden_jacobian p hi hg hm.1 hm.2.1 hn z a e).symm
  have hresp (l : Layer H) (e : Edge H d n) : NT.response E.Q l 0
      (fun _ b => if b = a then -1 else 0) (NT.baseTangent (T := 0) E.φ E.data 1 z e) =
        E.Q l 0 (fun _ => -J e) := by
    apply congrArg (E.Q l 0)
    funext s
    have htime : NT.timeIndex 0 s.val = 0 := Fin.eq_zero _
    have htime₀ : NT.timeIndex 0 0 = 0 := Fin.eq_zero _
    simp [NT.response, htime, htime₀, ite_mul, hJ]
  have hd (l : Fin (H+1)) : p.d l.castSucc - p.a l.castSucc = p.outInit := by rw [hg.1]; ring
  obtain ⟨k,hk⟩ := j
  cases k with
  | zero =>
    have h₀ : p.d 0-p.a 0 = p.outInit := hd 0
    have hden : 2*NT.countExponent (0 : Layer H) = 1 := by norm_num [NT.countExponent]
    change (∑ i, _ * E.probeSeed p a a 0 z 0 i) / n = E.frozenProbe a 0 n z
    simp only [frozenProbe, NT.contraction, routine, hden, Real.rpow_one, layerSum,
      Fin.val_zero, dif_pos rfl, hresp, hJ, probeSeed, J, Edge.layer, jacobian, h₀,
      ← mul_assoc, ← neg_div]
    apply congrArg (fun x : ℝ => x / n)
    simp only [← Finset.sum_neg_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => by ring
  | succ k =>
    have hk' : k < H := Nat.lt_of_succ_lt_succ hk
    let b : Fin H := ⟨k,hk'⟩
    let l := b.succ.castSucc
    have h₀ : l.val ≠ 0 := Nat.succ_ne_zero _
    have hl : l.val ≤ H := hk'
    have ho : l ≠ Fin.last (H+1) := Fin.castSucc_ne_last _
    have hden : (n : ℝ)^(2*NT.countExponent l) = (n : ℝ)*(n : ℝ) := by
      norm_num [NT.countExponent, h₀, ho, Real.rpow_two, pow_two]
    change (∑ i, _ * E.probeSeed p a a 0 z (k+1) i) / n = E.frozenProbe a l n z
    simp only [frozenProbe, NT.contraction, routine, hden, layerSum, dif_neg h₀, dif_pos hl,
      hresp, hJ, probeSeed, dif_pos hk', E.zero_probe_weights, ← neg_div,
      ← mul_div_assoc, ← Finset.sum_div, div_div]
    apply congrArg (fun x : ℝ => x / ((n : ℝ)*n))
    simp only [← Finset.sum_neg_distrib, Finset.mul_sum, J, Edge.layer, jacobian, hd,
      ← mul_assoc]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun c _ => ?_
    simp only [l, b, Fin.val_castSucc, Fin.val_succ, Nat.add_sub_cancel]
    ring

/-- A row field on the original draw, parametrized by the probe rate. -/
private abbrev ProbeField (H d : ℕ) := ℝ → (n : ℕ) → Draw H d n → Rows n

/-- A decoder may read both the scalar parameters and the current primitive row. -/
private def ProbeReads (A : TrainingReadout H d B) (X : ProbeField H d) : Prop :=
  ∃ f : Rows (A.J+(A.K+A.K)) → ℝ, Blocks.PLx f ∧ ∀ η n, 0 < n → ∀ z i,
    f (Fin.append (A.inputs η n 0) (A.P.rows A.K (A.inputs η n 0) z i)) = X η n z i

/-- Later instructions retain every row decoder of their prefix. -/
private def ProbeKeeps (A C : TrainingReadout H d B) : Prop :=
  ∀ X, ProbeReads A X → ProbeReads C X

/-- Pointwise equality at positive widths preserves the decoder. -/
private theorem ProbeReads.congr {A : TrainingReadout H d B} {X Y : ProbeField H d}
    (h : ProbeReads A X) (he : ∀ η n, 0 < n → ∀ z i, X η n z i = Y η n z i) : ProbeReads A Y := by
  obtain ⟨f,hf,hh⟩ := h
  exact ⟨f,hf,fun η n hn z i => (hh η n hn z i).trans (he η n hn z i)⟩

/-- The existing rows jointly decode any fixed PL combination. -/
private theorem probe_reads_map {A : TrainingReadout H d B} {r : ℕ}
    {X : Fin r → ProbeField H d} (hX : ∀ b, ProbeReads A (X b)) {f : Rows r → ℝ} (hf : Blocks.PLx f) :
    ProbeReads A (fun η n z i => f (fun b => X b η n z i)) := by
  choose u hu he using hX
  refine ⟨fun w => f (fun b => u b w), Blocks.PLx.comp_pl hf hu, fun η n hn z i => ?_⟩
  simp only [fun b => he b η n hn z i]

/-- A row coordinate already has a projection decoder. -/
private theorem probe_reads_coord (A : TrainingReadout H d B) (b : Fin (A.K+A.K)) :
    ProbeReads A (fun η n z i => A.P.rows A.K (A.inputs η n 0) z i b) :=
  ⟨_, Blocks.PLx.coord (Fin.natAdd A.J b), fun _ _ _ _ _ => Fin.append_right _ _ _⟩

/-- The new field is either the register, an input column, or a normalized matrix action. -/
private def probeLineValue (s : PrimitiveStep H (d+1)) (X : ProbeField H d) : ProbeField H d :=
  fun η n z => match s with
    | .register => X η n z
    | .input b => fun i => z.1 i b
    | .matMul b tr σ =>
      let v := fun i => σ * X η n z i
      if tr then Ops.linearT (1 / Real.sqrt n) (Programs.blk z.2 b) v
      else Ops.linear (1 / Real.sqrt n) (Programs.blk z.2 b) v

set_option maxHeartbeats 1200000 in
/-- Append one instruction after a compiled history while retaining every previous decoder. -/
private theorem probe_emit (A : TrainingReadout H d B) {X : ProbeField H d} (hX : ProbeReads A X)
    (s : PrimitiveStep H (d+1)) : ∃ C : TrainingReadout H d B, ProbeKeeps A C ∧
      ∀ η n, 0 < n → ∀ z i, C.P.rows C.K (C.inputs η n 0) z i C.coord = probeLineValue s X η n z i := by
  classical
  obtain ⟨f,⟨L,m,hf⟩,hval⟩ := hX
  let K := A.K
  let P := A.P
  let π : (Rows A.J × Slots K (P.order K)) →+ Rows (A.J+(K+K)) :=
    { toFun := fun w => Fin.append w.1 w.2.1
      map_zero' := by funext b; exact Fin.addCases (fun a => by simp) (fun a => by simp) b
      map_add' := fun w w' => by
        funext b
        exact Fin.addCases (fun b => by simp [Fin.append_left]) (fun b => by simp [Fin.append_right]) b }
  have hπ (w) : ‖π w‖ ≤ ‖w‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2
    intro b
    exact Fin.addCases (fun b => by simpa [π] using (norm_le_pi_norm w.1 b).trans (norm_fst_le w))
      (fun b => by simpa [π] using (norm_le_pi_norm w.2.1 b).trans ((norm_fst_le w.2).trans (norm_snd_le w))) b
  let Q : PrimitiveProgram H (d+1) A.J :=
    { order := P.order, step := Function.update P.step K s
      kernel := fun c => Function.update (P.kernel c) K (fun x _ => f (Fin.append c x))
      regular := fun j => by
        by_cases h : j = K
        · subst j
          refine ⟨|L|,m,?_⟩
          simp only [Function.update_self]
          exact (show Limits.PLn f L m from hf).comp_hom π hπ
        · simpa only [Function.update_of_ne h] using P.regular j }
  let carry : Fin (K+K) → Fin ((K+1)+(K+1)) := Fin.addCases
    (fun b => Fin.castAdd (K+1) b.castSucc) (fun b => Fin.natAdd (K+1) b.castSucc)
  let dest : Fin ((K+1)+(K+1)) := match s with
    | .register => Fin.natAdd (K+1) (Fin.last K)
    | _ => Fin.castAdd (K+1) (Fin.last K)
  let C : TrainingReadout H d B := ⟨A.J,K+1,Q,A.slot,dest⟩
  have run (η : ℝ) (n : ℕ) (hn : 0 < n) (z : Draw H d n) (i : Fin n) :
      (∀ b, Q.rows (K+1) (A.inputs η n 0) z i (carry b) = P.rows K (A.inputs η n 0) z i b) ∧
        Q.rows (K+1) (A.inputs η n 0) z i dest = probeLineValue s X η n z i := by
    let c := A.inputs η n 0
    have hline (b : ℕ) (hb : b < K) : Q.lineKernel c b = P.lineKernel c b := by
      simp only [PrimitiveProgram.lineKernel, Q, Function.update_of_ne hb.ne]
    have hreg {a : ℕ} (G : Fin n → Rows a) (b : ℕ) (hb : b < K) :
        Programs.Outer.reg P.order (Q.lineKernel c) G b = Programs.Outer.reg P.order (P.lineKernel c) G b := by
      induction b using Nat.strong_induction_on with
      | _ b ih =>
        by_cases hba : b ≤ a
        · have hrow (i : Fin n) : Programs.Outer.row P.order (Q.lineKernel c) G b hba i =
              Programs.Outer.row P.order (P.lineKernel c) G b hba i := by
            unfold Programs.Outer.row
            congr 1
            funext j
            rw [ih j j.isLt (j.isLt.trans hb)]
          funext i
          rw [Programs.Outer.reg_of_le _ _ _ hba, Programs.Outer.reg_of_le _ (P.lineKernel c) _ hba]
          simp only [hline b hb, hrow]
        · rw [Programs.Outer.reg_eq, Programs.Outer.reg_eq P.order (P.lineKernel c)]
          simp only [dif_neg hba]
    have htrace (b : ℕ) (hb : b ≤ K) : Q.gvars c z b = P.gvars c z b := by
      induction b with
      | zero => rfl
      | succ b ih =>
        have hstep : Q.step b = P.step b := Function.update_of_ne (Nat.lt_of_succ_le hb).ne _ _
        have hr : Programs.Outer.reg Q.order (Q.lineKernel c) (P.gvars c z b) b =
            Programs.Outer.reg P.order (P.lineKernel c) (P.gvars c z b) b :=
          hreg (P.gvars c z b) b (Nat.lt_of_succ_le hb)
        simp only [PrimitiveProgram.gvars, ih (Nat.le_of_succ_le hb), hstep, hr]
    have hrows (i : Fin n) : Q.rows K c z i = P.rows K c z i := by
      unfold PrimitiveProgram.rows Programs.Outer.row
      simp only [htrace K le_rfl, show Q.order = P.order from rfl]
      congr 1
      funext j
      exact congrFun (hreg _ j j.isLt) i
    let G := Q.gvars c z K
    let y := X η n z
    let reg := match s with
      | .input _ => (fun _ : Fin n => (1 : ℝ))
      | _ => y
    have hnew : Programs.Outer.reg Q.order (Q.lineKernel c) G K = reg := by
      funext i
      rw [Programs.Outer.reg_of_le _ _ _ le_rfl]
      change (∑ b : Fin (P.order K) → Fin n, Q.lineKernel c K (Q.rows K c z i)
        (fun t => Q.rows K c z (b t))) / (n : ℝ)^(P.order K) = _
      have hpos : (n : ℝ)^(P.order K) ≠ 0 := pow_ne_zero _ (Nat.cast_ne_zero.mpr hn.ne')
      have he : f (Fin.append c (Q.rows K c z i)) = y i :=
        (congrArg (fun w => f (Fin.append c w)) (hrows i)).trans (hval η n hn z i)
      have hl : Q.lineKernel c K = match s with
          | .input _ => fun _ _ => 1
          | _ => fun x _ => f (Fin.append c x) := by
        cases hs : s <;> simp [PrimitiveProgram.lineKernel, Q, hs]
      rw [hl]
      cases hs : s <;>
        simp [hs, reg, he, Fintype.card_fun, nsmul_eq_mul, mul_div_cancel_left₀ _ hpos, hpos]
    let vec := match s with
      | .register => (0 : Rows n)
      | _ => probeLineValue s X η n z
    have hstep : Q.step K = s := Function.update_self _ _ _
    have hnext : Q.gvars c z (K+1) = fun i => Fin.snoc (α := fun _ => ℝ) (G i) (vec i) := by
      cases hs : s <;> simp only [PrimitiveProgram.gvars, hstep, hs, hnew, reg, vec, G, y, probeLineValue]
    have hr (b : ℕ) (hb : b ≤ K) := congrFun (Programs.Outer.reg_snoc
      (r := Q.order) (ψ := Q.lineKernel c) G vec b hb) i
    have hleft (b : Fin (K+1)) : Q.rows (K+1) c z i (Fin.castAdd (K+1) b) =
        Fin.snoc (α := fun _ => ℝ) (G i) (vec i) b := by
      simp only [PrimitiveProgram.rows, Programs.Outer.row, Fin.append_left, hnext] <;> rfl
    have hright (b : Fin (K+1)) : Q.rows (K+1) c z i (Fin.natAdd (K+1) b) =
        Programs.Outer.reg Q.order (Q.lineKernel c) G b i := by
      simpa only [PrimitiveProgram.rows, Programs.Outer.row, Fin.append_right, hnext] using
        hr b (Nat.le_of_lt_succ b.isLt)
    constructor
    · intro b
      change Q.rows (K+1) c z i (carry b) = P.rows K c z i b
      rw [← hrows i]
      refine Fin.addCases (fun a => ?_) (fun a => ?_) b
      · simp only [carry, Fin.addCases_left]
        rw [hleft, Fin.snoc_castSucc] <;>
          simp only [PrimitiveProgram.rows, Programs.Outer.row, Fin.append_left, G] <;> rfl
      · simp only [carry, Fin.addCases_right]
        rw [hright] <;>
          simp only [Fin.val_castSucc, PrimitiveProgram.rows, Programs.Outer.row, Fin.append_right, G]
    · change Q.rows (K+1) c z i dest = probeLineValue s X η n z i
      cases hs : s <;> simp only [dest, hs, hleft, hright, Fin.snoc_last, Fin.val_last, hnew, reg, vec,
        probeLineValue, y]
  refine ⟨C, ?_, fun η n hn z i => (run η n hn z i).2⟩
  intro Y hY
  obtain ⟨u,hu,h⟩ := hY
  let idx : Fin (A.J+(K+K)) → Fin (A.J+((K+1)+(K+1))) :=
    Fin.addCases (Fin.castAdd ((K+1)+(K+1))) (fun b => Fin.natAdd A.J (carry b))
  refine ⟨fun w => u (fun b => w (idx b)), Blocks.PLx.comp_pl hu (fun b => Blocks.PLx.coord (idx b)), ?_⟩
  intro η n hn z i
  rw [← h η n hn z i]
  apply congrArg u
  funext b
  refine Fin.addCases (fun a => ?_) (fun a => ?_) b
  · simp [idx, C, K, TrainingReadout.inputs]
  · simp only [idx, C, K, Fin.addCases_right, Fin.append_right]
    exact (run η n hn z i).1 a

/-- Subsequent instructions can decode the newly emitted coordinate. -/
private theorem probe_emit_reads (A : TrainingReadout H d B) {X : ProbeField H d} (hX : ProbeReads A X)
    (s : PrimitiveStep H (d+1)) : ∃ C : TrainingReadout H d B,
      ProbeKeeps A C ∧ ProbeReads C (probeLineValue s X) := by
  obtain ⟨C,hC,he⟩ := probe_emit A hX s
  exact ⟨C,hC,(probe_reads_coord C C.coord).congr he⟩

/-- A constant operand needs no additional instruction. -/
private theorem probe_reads_const (A : TrainingReadout H d B) (x : ℝ) :
    ProbeReads A (fun _ _ _ _ => x) := ⟨_, Blocks.PLx.const x, fun _ _ _ _ _ => rfl⟩

/-- Pair two retained fields on the same row. -/
private theorem probe_reads_mul {A : TrainingReadout H d B} {X Y : ProbeField H d}
    (hX : ProbeReads A X) (hY : ProbeReads A Y) :
    ProbeReads A (fun η n z i => X η n z i * Y η n z i) := by
  exact probe_reads_map (A := A) (X := ![X,Y]) (fun b => by fin_cases b <;> assumption)
    ((Blocks.PLx.coord (0 : Fin 2)).mul (Blocks.PLx.coord 1))

/-- Apply one segment gate to its retained preactivation, gain and unit displacement. -/
private theorem probe_reads_gate {A : TrainingReadout H d B} {X T V : ProbeField H d}
    (hx : ProbeReads A X) (ht : ProbeReads A T) (hv : ProbeReads A V)
    {g : Rows 3 → ℝ} (hg : Blocks.PLx g) :
    ProbeReads A (fun η n z i => g ![X η n z i,T η n z i,V η n z i]) := by
  apply (probe_reads_map (A := A) (X := ![X,T,V]) (fun b => by fin_cases b <;> assumption) hg).congr
  intro η n hn z i
  apply congrArg g
  funext b
  fin_cases b <;> rfl

/-- The input preactivation uses an ordinary sum over the fixed data coordinates. -/
private theorem probe_compile_input (A : TrainingReadout H d B) (a : Fin B) :
    ∃ C : TrainingReadout H d B, ProbeKeeps A C ∧
      ProbeReads C (fun _ _ z i => ∑ b, z.1 i b.castSucc * E.data a b) := by
  classical
  have aux (s : Finset (Fin d)) : ∃ C : TrainingReadout H d B, ProbeKeeps A C ∧
      ProbeReads C (fun _ _ z i => ∑ b ∈ s, z.1 i b.castSucc * E.data a b) := by
    induction s using Finset.induction_on with
    | empty => exact ⟨A,fun _ h => h,(probe_reads_const A 0).congr (by simp)⟩
    | @insert b s hb ih =>
      obtain ⟨C,hC,hs⟩ := ih
      obtain ⟨D,hD,hw⟩ := probe_emit_reads C (probe_reads_const C 0) (.input b.castSucc)
      let v : ProbeField H d := fun _ _ z i => z.1 i b.castSucc
      let S : ProbeField H d := fun _ _ z i => ∑ b ∈ s, z.1 i b.castSucc * E.data a b
      have hrow := probe_reads_map (A := D) (X := ![v,S]) (fun j => by
        fin_cases j
        · exact hw
        · exact hD _ hs)
        (((Blocks.PLx.coord (0 : Fin 2)).mul_const (E.data a b)).add (Blocks.PLx.coord 1))
      exact ⟨D,fun X hX => hD X (hC X hX),hrow.congr (fun _ _ _ _ _ => by simp [v, S, Finset.sum_insert hb])⟩
  exact aux Finset.univ

/-- Read the insertion, its incoming feature, the terminal adjoint and its scalar gain together. -/
private theorem probe_seed_inputs (hi : p.InitStable) (hg : p.InitFaithful) (a c : Fin B)
    (j l : Fin (H+1)) (hr : ∀ b : Fin (H+1), b.val ≤ j.val → 0 ≤ p.radius b.castSucc) :
    ∃ A : TrainingReadout H d B,
      ProbeReads A (fun η _ z => E.probeSeed p a c η z j.val) ∧
      ProbeReads A (fun η _ z i => E.φ (preact E.φ E.data
        (E.weights p (singleProbe a η) 1 z) (j.val-1) c i)) ∧
      ProbeReads A (fun _ n z i => (n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) l.val a i) ∧
      ProbeReads A (fun _ _ z i => E.φ (preact E.φ E.data (initial p z) j.val a i)) ∧
      ProbeReads A (fun η n _ _ => η*(n : ℝ)^(-p.radius j.castSucc)) := by
  let pred : Fin (H+1) := ⟨j.val-1, (Nat.sub_le _ _).trans_lt j.isLt⟩
  let F (x y : Clip.MuSlot H d B 1 0 → ℝ) :=
    let d₀ := x (.adjoint 0 j a)
    if j.val = 0 then ∑ b, -E.Q 0 0 (fun _ => -(d₀*E.data a b)) * E.data c b
    else -E.Q j.castSucc 0 (fun _ => -(d₀*y (.feature 0 pred a))) * y (.feature 1 pred c)
  have hF : Clip.MuKernelPL F := by
    intro k x y hx hy
    let hd := hx (.adjoint 0 j a)
    by_cases h : j.val = 0
    · simp only [F, if_pos h]
      apply Blocks.PLx.sum Finset.univ
      intro b _
      have hQ := Blocks.PLx.comp_pl (E.optimizer.regular 0 0)
        (fun _ : Fin 1 => (hd.mul_const (E.data a b)).const_mul (-1))
      simpa only [neg_one_mul] using (hQ.const_mul (-1)).mul_const (E.data c b)
    · have hQ := Blocks.PLx.comp_pl (E.optimizer.regular j.castSucc 0)
        (fun _ : Fin 1 => (hd.mul (hy (.feature 0 pred a))).const_mul (-1))
      simpa only [F, if_neg h, neg_one_mul] using (hQ.const_mul (-1)).mul (hy (.feature 1 pred c))
  obtain ⟨A,addr,hslot,h⟩ := E.probe_history_register p hi hg a j.val hr F hF
  refine ⟨A, (probe_reads_coord A A.coord).congr ?_,
    (probe_reads_coord A (addr (.feature 1 pred c))).congr ?_,
    (probe_reads_coord A (addr (.adjoint 0 l a))).congr ?_,
    (probe_reads_coord A (addr (.feature 0 j a))).congr ?_, ?_⟩
  · intro η n hn z i
    obtain ⟨x,_,he,h₀,hd,h₁⟩ := h η n hn z
    rw [he]
    have hpred (u : Fin n) := h₁ u pred c (Nat.sub_le j.val 1)
    have hscale : p.d j.castSucc - p.a j.castSucc = p.outInit := by rw [hg.1 j]; ring
    have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    by_cases hz : j.val = 0
    · simp only [F, if_pos hz, hd, hz, probeSeed, ↓reduceIte, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hn']
    · have hj' : 0 < j.val := Nat.pos_of_ne_zero hz
      have hprev : pred.val+1 = j.val := by dsimp [pred]; omega
      have hlt : pred.val < H := by have := j.isLt; omega
      have hid : (⟨pred.val,hlt⟩ : Fin H).succ.castSucc = j.castSucc := Fin.ext hprev
      rw [← hprev, probeSeed, dif_pos hlt]
      simp only [F, if_neg hz, hd, h₀, hpred, Edge.layer, hid, jacobian, hprev, hscale, mul_assoc]
  · intro η n hn z i
    obtain ⟨x,ha,_,_,_,h₁⟩ := h η n hn z
    exact (ha i _).trans (h₁ i pred c (Nat.sub_le _ _))
  · intro η n hn z i
    obtain ⟨x,ha,_,_,hd,_⟩ := h η n hn z
    exact (ha i _).trans (hd i l)
  · intro η n hn z i
    obtain ⟨x,ha,_,h₀,_,_⟩ := h η n hn z
    exact (ha i _).trans (h₀ i j a)
  · obtain ⟨u,v,hh⟩ := hslot j
    refine ⟨_, (Blocks.PLx.coord (Fin.castAdd (A.K+A.K) u)).mul
      (Blocks.PLx.coord (Fin.castAdd (A.K+A.K) v)), fun η n _ z i => ?_⟩
    simpa only [Fin.append_left, max_eq_left (hr j le_rfl)] using hh η n

/-- A retained Gaussian matrix acts on an arbitrary decoded operand in the common suffix. -/
private theorem probe_mat_reads (hi : p.InitStable) (A : TrainingReadout H d B) (b : Fin H) (tr : Bool)
    {X : ProbeField H d} (hx : ProbeReads A X) :
    ∃ C : TrainingReadout H d B, ProbeKeeps A C ∧ ProbeReads C (fun η n z i =>
      ∑ u, initial p z (if tr then .middle b u i else .middle b i u) * X η n z u) := by
  obtain ⟨C,hC,h⟩ := probe_emit_reads A hx (.matMul b tr 1)
  refine ⟨C,hC,h.congr ?_⟩
  intro η n hn z i
  have hinit : p.a b.succ.castSucc + p.b b.succ.castSucc = 1/2 := by
    simpa only [Fin.val_succ, Nat.succ_ne_zero, if_false] using hi.1 b.succ
  have hs : (n : ℝ)^(-(1/2) : ℝ) = 1 / Real.sqrt n := by
    rw [Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow, one_div]
  cases tr <;>
    simp only [probeLineValue, Bool.false_eq_true, if_false, if_true, if_pos rfl, Ops.linear_apply, Ops.linearT_apply,
      one_mul, Finset.sum_mul, initial, Edge.layer, Edge.noise, hinit, hs, Programs.blk] <;>
    exact Finset.sum_congr rfl fun u _ => by ring

/-- Install precisely the updates below the chosen hidden layer. -/
private def probeBefore (a : Fin B) (j : Fin (H+1)) (η : ℝ) {n : ℕ} (z : Draw H d n) :
    Weights H d n := fun e =>
  if e.layer.val < j.val then E.weights p (singleProbe a η) 1 z e else initial p z e

/-- A matrix acts on its trained operand before its own update is installed. -/
private theorem probe_base_reads (hi : p.InitStable) (a c : Fin B) (j : Fin (H+1))
    (A : TrainingReadout H d B) (hin : ProbeReads A (fun η _ z i =>
      E.φ (preact E.φ E.data (E.weights p (singleProbe a η) 1 z) (j.val-1) c i))) :
    ∃ C : TrainingReadout H d B, ProbeKeeps A C ∧ ProbeReads C (fun η _ z =>
      preact E.φ E.data (E.probeBefore p a j η z) j.val c) := by
  by_cases hz : j.val = 0
  · obtain ⟨C,hC,hx⟩ := E.probe_compile_input A c
    have hinit : p.a 0 + p.b 0 = 0 := by simpa using hi.1 (0 : Fin (H+1))
    refine ⟨C,hC,hx.congr ?_⟩
    intro η n hn z i
    simp [probeBefore, hz, preact, Ops.linear_apply, initial, Edge.layer, Edge.noise, hinit]
  · let m : Fin H := ⟨j.val-1, by have h := j.isLt; omega⟩
    have hm : m.val+1 = j.val := by dsimp [m]; omega
    obtain ⟨C,hC,hx⟩ := probe_mat_reads p hi A m false hin
    refine ⟨C,hC,hx.congr ?_⟩
    intro η n hn z i
    let U := E.probeBefore p a j η z
    have he (e : Edge H d n) (h : e.layer.val < j.val) :
        U e = E.weights p (singleProbe a η) 1 z e := if_pos h
    have hf := E.preact_congr_prefix (U := U) (V := E.weights p (singleProbe a η) 1 z)
      m.val c (fun i b => he _ (by change 0 < j.val; omega))
      (fun l hl i b => he _ (by change l.val+1 < j.val; omega))
    have hw (i b : Fin n) : U (.middle m i b) = initial p z (.middle m i b) :=
      if_neg (show ¬ m.val+1 < j.val by omega)
    calc _ = preact E.φ E.data U (m.val+1) c i := by
              simp only [preact, dif_pos m.isLt, Ops.linear_apply, mul_one, hf, hw,
                Bool.false_eq_true, if_false] <;> rfl
         _ = _ := congrArg (fun k => preact E.φ E.data U k c i) hm

set_option maxHeartbeats 2000000 in
/-- Compile the divided difference between two prefixes differing at a single weight layer. -/
private theorem probe_layer_secant_readout (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (q j : Layer H) (hj : j ≤ q)
    (hr : ∀ i : Fin (H+1), i.val < q.val → 0 ≤ p.radius i.castSucc) :
    ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.probeEval 0 n z = E.frozenProbe a j n z ∧ ∀ η : ℝ,
        E.probePrefix p a q (j.val+1) η n z - E.probePrefix p a q j.val η n z =
          η * ((n : ℝ) ^ (if q = Fin.last (H+1) then logitPower p j else -p.radius j) *
            A.probeEval η n z) := by
  by_cases hq : q = 0
  · subst q
    have hj' : j = 0 := Fin.ext (show j.val = 0 from Nat.eq_zero_of_le_zero hj)
    subst j
    have ho : (0 : Layer H) ≠ Fin.last (H+1) := by
      intro h
      have he := congrArg Fin.val h
      simp at he
    obtain ⟨A,hA⟩ := E.frozenProbe_register a (0 : Layer H)
    refine ⟨A, fun n hn z => ⟨hA 0 n hn z, fun η => ?_⟩⟩
    let u (i : Fin n) := (n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) 0 a i
    let f (i : Fin n) (j : Fin d) := -E.Q 0 0 (fun _ => -(u i * E.data a j)) * E.data a j
    have hF : E.frozenProbe a 0 n z = (∑ i, u i * ∑ j, f i j) / n :=
      (E.probeSeed_frozen p hi hg a 0 hn z).symm
    have ht := E.probe_input_step p hg a a η z
    have hpre : E.probePrefix p a 0 1 η n z =
        (∑ i, u i * (η * (n : ℝ)^(-p.radius 0) * ∑ j, f i j)) / n := by
      simp only [probePrefix, if_neg ho, Fin.val_zero, Nat.zero_lt_one, or_true, if_true, ht, u, f]
    have hzero : E.probePrefix p a 0 0 η n z = 0 := by simp [probePrefix, ho]
    rw [hA η n hn z, hF, if_neg ho]
    change E.probePrefix p a 0 1 η n z - E.probePrefix p a 0 0 η n z = _
    rw [hpre, hzero, sub_zero]
    simp only [← mul_div_assoc]
    apply congrArg (fun x : ℝ => x / n)
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => by ring
  obtain ⟨g,hgPL,hgates⟩ := E.probe_secant_kernel
  have hjv : j.val ≤ q.val := hj
  let o : Layer H := Fin.last (H+1)
  let k := min q.val H
  let r := k-j.val
  let t (η : ℝ) (n : ℕ) := η * (n : ℝ)^(-p.radius j)
  let W (s : ℕ) (η : ℝ) {n : ℕ} (z : Draw H d n) : Weights H d n := fun e =>
    if e.layer.val < s ∨ q.val < s then E.weights p (singleProbe a η) 1 z e else initial p z e
  let unit (η : ℝ) {n : ℕ} (z : Draw H d n) (v : Rows n) :=
    E.probeTail (W j.val η z) a j.val g (t η n) v r
  let pair (η : ℝ) {n : ℕ} (z : Draw H d n) (v : Rows n) :=
    if j = o then (∑ i, v i * E.φ (preact E.φ E.data (W j.val η z) H a i)) / n
    else if q = o then (∑ i, z.1 i (Fin.last d) *
      g ![preact E.φ E.data (W j.val η z) H a i, t η n, unit η z v i]) / n
    else (∑ i, ((n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) q.val a i) *
      unit η z v i) / n
  obtain ⟨A,hA⟩ : ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.probeEval 0 n z = E.frozenProbe a j n z ∧ ∀ η : ℝ, ∃ v : Rows n,
        (if j = o then ∀ i, W (j.val+1) η z (.output i) - W j.val η z (.output i) = t η n * v i / n
         else ∀ i, preact E.φ E.data (W (j.val+1) η z) j.val a i -
           preact E.φ E.data (W j.val η z) j.val a i = t η n * v i) ∧
        A.probeEval η n z = pair η z v := by
    by_cases hjo : j = o
    · have hqo : q = o := le_antisymm (Fin.le_last q) (hjo ▸ hj)
      have hr' (l : Fin (H+1)) : 0 ≤ p.radius l.castSucc := hr l (by simpa only [hqo, o, Fin.val_last] using l.isLt)
      obtain ⟨A,hreg⟩ := E.probe_output_register p hi hg a hr'
      refine ⟨A, fun n hn z => ⟨?_, fun η => ?_⟩⟩
      · rw [hreg 0 n hn z, E.zero_probe_weights, hjo, E.probe_output_frozen p hi]
      · let v (i : Fin n) := -E.Q o 0 (fun _ => -E.φ (preact E.φ E.data (initial p z) H a i))
        have hp : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
        have hscale : (n : ℝ)^(-(p.a o+p.c o)) = (n : ℝ)^(-p.radius o) / n := by
          conv_rhs => rhs; rw [← Real.rpow_one (n : ℝ)]
          rw [← Real.rpow_sub hp]
          congr 1
          simp [o, AbcdParam.radius, add_comm] <;> ring
        have hv (i : Fin n) : W (j.val+1) η z (.output i) - W j.val η z (.output i) = t η n * v i / n := by
          simp only [W, hjo, hqo, Edge.layer, o, lt_self_iff_false, or_self,
            Nat.lt_succ_self, if_true, if_false, E.probe_first_weight p, hg.2, sub_self,
            Real.rpow_zero, one_mul, jacobian]
          change initial p z (.output i) - η*(n : ℝ)^(-(p.a o+p.c o))*_ -
            initial p z (.output i) = t η n * v i / n
          rw [hscale]
          simp only [v, t, hjo]
          ring
        refine ⟨v, by simpa only [if_pos hjo] using hv, ?_⟩
        have hw (e : Edge H d n) (he : e.layer.val < j.val) :
            W j.val η z e = E.weights p (singleProbe a η) 1 z e := by simp [W, he]
        have hpre := E.preact_congr_prefix (U := W j.val η z) (V := E.weights p (singleProbe a η) 1 z)
          H a (fun i b => hw _ (by simp [Edge.layer, hjo, o]))
          (fun l _ i b => hw _ (by simpa [Edge.layer, hjo, o] using Nat.succ_lt_succ l.isLt))
        simpa only [pair, if_pos hjo, v, hpre] using hreg η n hn z
    let b : Fin (H+1) := ⟨j.val, Fin.val_lt_last hjo⟩
    have hb : b.castSucc = j := Fin.ext rfl
    have hjk : j.val ≤ k := le_min hj (Nat.le_of_lt_succ b.isLt)
    have hk : j.val+r = k := Nat.add_sub_of_le hjk
    have hpair₀ (n : ℕ) (hn : 0 < n) (z : Draw H d n) :
        pair 0 z (E.probeSeed p a a 0 z j.val) = E.frozenProbe a j n z := by
      let V := initial p z
      let v := E.probeSeed p a a 0 z j.val
      let y := E.probeTail V a j.val g 0 v r
      have hW (s : ℕ) : W s 0 z = V := by
        funext e
        simp only [W, V, E.zero_probe_weights, ite_self]
      have hy (i : Fin n) : unit 0 z v i = y i := by simp only [unit, hW, t, zero_mul, y]
      have had := E.probeTail_adjoint V a j.val g (fun u v => (hgates u 0 v).2)
        v r (hk.trans_le (min_le_right _ _))
      rw [hk] at had
      have hsrc := E.probeSeed_frozen p hi hg a b hn z
      rw [hb] at hsrc
      have hlim : (∑ i, ((n : ℝ)^p.outInit * sensitivity E.φ E.data V k a i) * y i) / n =
          E.frozenProbe a j n z := by
        calc _ = (n : ℝ)^p.outInit * (∑ i, sensitivity E.φ E.data V k a i * y i) / n := by
                simp only [Finset.mul_sum, mul_assoc]
             _ = _ := by
                change (n : ℝ)^p.outInit * (∑ i, sensitivity E.φ E.data V k a i *
                  E.probeTail V a j.val g 0 v r i) / n = _
                rw [had]
                simpa only [Finset.mul_sum, mul_assoc] using hsrc
      by_cases hqo : q = o
      · have hkH : k = H := by simp [k, hqo, o]
        rw [hkH] at hlim
        refine Eq.trans ?_ hlim
        change pair 0 z v = _
        simp only [pair, if_neg hjo, if_pos hqo, hW, t, zero_mul, hy]
        apply congrArg (fun x : ℝ => x / n)
        apply Finset.sum_congr rfl
        intro i _
        rw [(hgates _ 0 _).2, E.terminal_gate_row p a hn z i]
        ring
      · have hqH : q.val ≤ H := Nat.le_of_lt_succ (Fin.val_lt_last hqo)
        change pair 0 z v = _
        simpa only [pair, if_neg hjo, if_neg hqo, hy, show k = q.val from min_eq_left hqH] using hlim
    suffices program : ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
        ∀ η, A.probeEval η n z = pair η z (E.probeSeed p a a η z j.val) by
      obtain ⟨A,h⟩ := program
      refine ⟨A, fun n hn z => ⟨(h n hn z 0).trans (hpair₀ n hn z), fun η => ?_⟩⟩
      refine ⟨E.probeSeed p a a η z j.val, ?_, h n hn z η⟩
      rw [if_neg hjo]
      intro i
      have hs := E.probeSeed_spec p hg a a η hn z b (W j.val η z) (W (j.val+1) η z)
        (fun e he => by
          change e.layer.val < j.val at he
          simp [W, he, Nat.lt_succ_of_lt he])
        (fun e he => by
          rw [hb] at he
          simp [W, he, not_lt_of_ge hjv]) i
      simpa only [hb] using hs
    by_cases heq : j = q
    · have hjpos : 0 < j.val := Nat.pos_of_ne_zero fun h => hq (heq.symm.trans (Fin.ext h))
      let l : Fin H := ⟨j.val-1, by have := b.isLt; change j.val < H+1 at this; omega⟩
      have hidx : l.val+1 = j.val := by dsimp [l]; omega
      have hlocal (v : Fin (H+1)) (hv : v.val ≤ l.val) : 0 ≤ p.radius v.castSucc := by
        apply hr v
        change v.val < q.val
        rw [← heq]
        omega
      obtain ⟨A,hreg⟩ := E.probe_middle_register p hi hg a l hlocal
      have hqo : q ≠ o := heq ▸ hjo
      have hk' : k = j.val := by rw [show k = min q.val H from rfl, ← heq, min_eq_left (Nat.le_of_lt_succ b.isLt)]
      have hr' : r = 0 := by simp only [r, hk', Nat.sub_self]
      refine ⟨A,fun n hn z η => ?_⟩
      simpa only [pair, if_neg hjo, if_neg hqo, unit, hr', probeTail, ← heq, hidx] using hreg η n hn z
    have hjq : j < q := lt_of_le_of_ne hj heq
    let last : Fin (H+1) := ⟨k, (min_le_right q.val H).trans_lt (Nat.lt_succ_self H)⟩
    let seed : ProbeField H d := fun η _ z => E.probeSeed p a a η z j.val
    let pre (m : ℕ) : ProbeField H d := fun η _ z => preact E.φ E.data (W j.val η z) (j.val+m) a
    let vel (m : ℕ) : ProbeField H d := fun η n z =>
      E.probeTail (W j.val η z) a j.val g (t η n) (seed η n z) m
    let gain : ProbeField H d := fun η n _ _ => t η n
    let adj : ProbeField H d := fun _ n z i => (n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) k a i
    obtain ⟨A₀,hseed,hin,had,_,hgain⟩ := E.probe_seed_inputs p hi hg a a b last
      (fun u hu => hr u (hu.trans_lt hjq))
    have ht : ProbeReads A₀ gain := by simpa only [gain, t, hb] using hgain
    have mulMat (C : TrainingReadout H d B) (m : Fin H) (hjm : j.val ≤ m.val+1)
        {X : ProbeField H d} (hx : ProbeReads C X) :
        ∃ D : TrainingReadout H d B, ProbeKeeps C D ∧ ProbeReads D
          (fun η n z i => ∑ u, W j.val η z (.middle m i u) * X η n z u) := by
      obtain ⟨D,hD,hw⟩ := probe_mat_reads p hi C m false hx
      exact ⟨D,hD,hw.congr (fun _ _ _ _ _ => by
        simp only [W, Edge.layer, Fin.val_castSucc, Fin.val_succ, not_lt_of_ge hjm,
          not_lt_of_ge hjv, or_self, if_false, Bool.false_eq_true])⟩
    have start : ∃ C : TrainingReadout H d B, ProbeKeeps A₀ C ∧ ProbeReads C (pre 0) := by
      obtain ⟨C,hC,hx⟩ := E.probe_base_reads p hi a a b A₀ hin
      refine ⟨C,hC,hx.congr ?_⟩
      intro η n hn z i
      simp only [pre, Nat.add_zero, W, not_lt_of_ge hjv, or_false, probeBefore, b]
      rfl
    have stages (m : ℕ) (hm : j.val+m ≤ k) : ∃ C : TrainingReadout H d B,
        ProbeKeeps A₀ C ∧ ProbeReads C (pre m) ∧ ProbeReads C (vel m) := by
      induction m with
      | zero =>
        obtain ⟨C,hC,hp⟩ := start
        exact ⟨C,hC,hp,hC _ hseed⟩
      | succ m ih =>
        have hmH : j.val+m < H := Nat.lt_of_succ_le (hm.trans (min_le_right _ _))
        let l : Fin H := ⟨j.val+m,hmH⟩
        have hjl : j.val ≤ l.val+1 := by dsimp [l]; omega
        obtain ⟨C,hC,hp,hv⟩ := ih (Nat.le_of_succ_le hm)
        have hact := probe_reads_map (X := fun _ : Fin 1 => pre m) (fun _ => hp) E.activation.pl
        obtain ⟨D,hD,hpre'⟩ := mulMat C l hjl hact
        have hgate := probe_reads_gate (hD _ hp) (hD _ (hC _ ht)) (hD _ hv) hgPL
        obtain ⟨D',hD',hvel'⟩ := mulMat D l hjl hgate
        refine ⟨D',fun X hX => hD' X (hD X (hC X hX)), hD' _ (hpre'.congr ?_), hvel'.congr ?_⟩
        · intro η n hn z i
          simp only [pre]
          rw [← add_assoc]
          simp only [preact, dif_pos hmH, Ops.linear_apply, mul_one, l]
        · intro η n hn z i
          simp only [pre, vel, gain, probeTail, dif_pos hmH, Ops.linear_apply, mul_one, l]
    obtain ⟨C,hC,hp,hv⟩ := stages r hk.le
    let field : ProbeField H d := fun η n z i =>
      if q = o then z.1 i (Fin.last d) * g ![pre r η n z i,t η n,vel r η n z i]
      else adj η n z i * vel r η n z i
    have result : ∃ D : TrainingReadout H d B, ProbeReads D field := by
      by_cases hqo : q = o
      · have hgate := probe_reads_gate hp (hC _ ht) hv hgPL
        obtain ⟨D,hD,hw⟩ := probe_emit_reads C (probe_reads_const C 0) (.input (Fin.last d))
        refine ⟨D, (probe_reads_mul hw (hD _ hgate)).congr ?_⟩
        intro η n hn z i
        simp only [field, if_pos hqo, gain, probeLineValue]
      · refine ⟨C, (probe_reads_mul (hC _ had) hv).congr ?_⟩
        intro η n hn z i
        simp only [field, if_neg hqo, adj, last]
    obtain ⟨D,hD⟩ := result
    obtain ⟨A,_,hA⟩ := probe_emit D hD .register
    refine ⟨A,fun n hn z η => ?_⟩
    by_cases hqo : q = o
    · have hkH : j.val+r = H := hk.trans (by simp [k, hqo, o])
      simp only [TrainingReadout.probeEval, PrimitiveProgram.avg, hA η n hn z, probeLineValue,
        field, pair, if_neg hjo, if_pos hqo, pre, vel, unit, seed, hkH]
    · have hqH : q.val ≤ H := Nat.le_of_lt_succ (Fin.val_lt_last hqo)
      simp only [TrainingReadout.probeEval, PrimitiveProgram.avg, hA η n hn z, probeLineValue,
        field, pair, if_neg hjo, if_neg hqo, adj, vel, seed, unit, show k = q.val from min_eq_left hqH]
  refine ⟨A, fun n hn z => ⟨(hA n hn z).1, fun η => ?_⟩⟩
  obtain ⟨v,hv,hpair⟩ := (hA n hn z).2 η
  let U := W j.val η z
  let V := W (j.val+1) η z
  have hlog (hq' : q = o) :
      E.probePrefix p a q (j.val+1) η n z - E.probePrefix p a q j.val η n z =
        logits E.φ E.data V a - logits E.φ E.data U a := by
    have hq'' : q = Fin.last (H+1) := hq'
    simp only [probePrefix, if_pos hq'', V, U, W]
    ring
  by_cases hjo : j = o
  · have hqo : q = o := le_antisymm (Fin.le_last q) (hjo ▸ hj)
    have he (e : Edge H d n) (h : e.layer.val < j.val) : V e = U e := by
      have h₁ : e.layer.val < j.val + 1 := Nat.lt_succ_of_lt h
      simp only [V, U, W]
      rw [if_pos (Or.inl h₁), if_pos (Or.inl h)]
    have hpre : preact E.φ E.data V H a = preact E.φ E.data U H a :=
      E.preact_congr_prefix H a (fun i b => he _ (by simp [Edge.layer, hjo, o]))
        (fun l _ i b => he _ (by simpa [Edge.layer, hjo, o] using Nat.succ_lt_succ l.isLt))
    rw [if_pos hjo] at hv
    rw [hlog hqo, hpair, if_pos hqo]
    change logits E.φ E.data V a - logits E.φ E.data U a = _
    have hw : logitPower p j = -p.radius j := if_pos hjo
    simp only [logits, Ops.linear_apply, mul_one, hpre, pair, if_pos hjo, hw,
      ← Finset.sum_sub_distrib]
    change (∑ i, (V (.output i) * _ - U (.output i) * _)) =
      η * ((n : ℝ)^(-p.radius j) * ((∑ i, v i * E.φ (preact E.φ E.data U H a i)) / n))
    simp only [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [← sub_mul, hv i]
    dsimp only [t]
    ring
  · have hjH : j.val ≤ H := by
      have hlt := Fin.val_lt_last hjo
      exact Nat.le_of_lt_succ hlt
    have hjk : j.val ≤ k := le_min hj hjH
    have hk : j.val+r = k := Nat.add_sub_of_le hjk
    rw [if_neg hjo] at hv
    have hm (l : Fin H) (h₁ : j.val ≤ l.val) (h₂ : l.val < j.val+r) (i b : Fin n) :
        V (.middle l i b) = U (.middle l i b) := by
      have hkq : k ≤ q.val := min_le_left _ _
      have h₁' : ¬ (l.val+1 < j.val+1 ∨ q.val < j.val+1) := by omega
      have h₂' : ¬ (l.val+1 < j.val ∨ q.val < j.val) := by omega
      simp only [V, U, W, Edge.layer, Fin.val_castSucc, Fin.val_succ, h₁', h₂', if_false]
    have he := E.probeTail_spec U V a j.val g (fun u t v => (hgates u t v).1) (t η n) v hv r hm
    rw [hk] at he
    by_cases hqo : q = o
    · have hkH : k = H := by simp [k, hqo, o]
      rw [hkH] at he
      have hlt : j.val < q.val := (show j < q from lt_of_le_of_ne hj (fun h => hjo (h.trans hqo)))
      have hout (i : Fin n) : V (.output i) = initial p z (.output i) ∧
          U (.output i) = initial p z (.output i) := by
        have hoq : q.val = H+1 := congrArg Fin.val hqo
        have h₁ : ¬ (H+1 < j.val+1 ∨ q.val < j.val+1) := by omega
        have h₂ : ¬ (H+1 < j.val ∨ q.val < j.val) := by omega
        simp only [V, U, W, Edge.layer, Fin.val_last, h₁, h₂, if_false, and_self]
      have hφ (i : Fin n) : E.φ (preact E.φ E.data V H a i) - E.φ (preact E.φ E.data U H a i) =
          t η n * g ![preact E.φ E.data U H a i, t η n, unit η z v i] := by
        have hx : preact E.φ E.data V H a i =
            preact E.φ E.data U H a i + t η n * unit η z v i := by
          change _ = _ + t η n * E.probeTail U a j.val g (t η n) v r i
          linarith only [he i]
        rw [hx]
        exact (hgates _ _ _).1
      have hp : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
      have hscale : (n : ℝ)^(1-p.outInit-p.radius j) / n =
          (n : ℝ)^(-p.outInit) * (n : ℝ)^(-p.radius j) := by
        rw [← Real.rpow_add hp]
        apply (div_eq_iff hp.ne').2
        conv_rhs => rhs; rw [← Real.rpow_one (n : ℝ)]
        rw [← Real.rpow_add hp]
        congr 1
        ring
      rw [hlog hqo, hpair, if_pos hqo]
      have hlp : logitPower p j = 1 - p.outInit - p.radius j := if_neg hjo
      simp only [logits, Ops.linear_apply, mul_one, fun i => (hout i).1, fun i => (hout i).2,
        ← Finset.sum_sub_distrib, pair, if_neg hjo, if_pos hqo, hlp]
      change (∑ i, (initial p z (.output i) * _ - initial p z (.output i) * _)) =
        η * ((n : ℝ)^(1-p.outInit-p.radius j) * ((∑ i : Fin n,
          z.1 i (Fin.last d) * g ![preact E.φ E.data U H a i, t η n, unit η z v i]) / n))
      rw [mul_div_left_comm, hscale, Finset.sum_mul, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [← mul_sub, hφ i]
      change (n : ℝ)^(-p.outInit) * z.1 i (Fin.last d) * (t η n * _) = _
      dsimp only [t]
      ring
    · have hqH : q.val ≤ H := Nat.le_of_lt_succ (Fin.val_lt_last hqo)
      have hkq : k = q.val := min_eq_left hqH
      rw [hkq] at he
      rw [hpair, if_neg hqo]
      have hqo' : q ≠ Fin.last (H+1) := hqo
      simp only [probePrefix, if_neg hqo', if_neg hqo, pair, if_neg hjo, ← sub_div,
        ← Finset.sum_sub_distrib, ← mul_div_assoc]
      apply congrArg (fun x : ℝ => x / n)
      simp only [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      change _ * (preact E.φ E.data V q.val a i - _) - _ * (preact E.φ E.data U q.val a i - _) = _
      rw [← mul_sub, sub_sub_sub_cancel_right, he i]
      dsimp only [unit, U, t]
      ring

/-- Telescoping the single-layer variations retains precisely the largest width powers. -/
private theorem probe_prefix_expansion (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (q : Layer H) (e : ℝ)
    (hr : ∀ i : Fin (H+1), i.val < q.val → 0 ≤ p.radius i.castSucc)
    (he : ∀ j : Layer H, j ≤ q →
      (if q = Fin.last (H+1) then logitPower p j else -p.radius j) ≤ e)
    (hm : ∀ η n, Measurable (E.probePrefix p a q (q.val+1) η n)) :
    ProbeExpansion (E.probePrefix p a q (q.val+1)) e 1
      (∑ i : Fin (q.val+1),
        let j := i.castLE (Nat.succ_le_of_lt q.isLt)
        if (if q = Fin.last (H+1) then logitPower p j else -p.radius j) = e
        then E.probePair a j else 0) := by
  classical
  let idx (i : Fin (q.val+1)) : Layer H := i.castLE (Nat.succ_le_of_lt q.isLt)
  let w (i : Fin (q.val+1)) := if q = Fin.last (H+1) then logitPower p (idx i) else -p.radius (idx i)
  have hle (i : Fin (q.val+1)) : idx i ≤ q := Nat.le_of_lt_succ i.isLt
  choose A hA using fun i => E.probe_layer_secant_readout p hi hg a q (idx i) (hle i) hr
  let K (i : Fin (q.val+1)) (η : ℝ) :=
    (A i).P.encoded.ketAvg (fun row => row (A i).coord) ((A i).center η)
  let G (η : ℝ) := ∑ i, if w i = e then K i η else 0
  have hK₀ (i : Fin (q.val+1)) : K i 0 = E.probePair a (idx i) := by
    obtain ⟨z, hz, hf⟩ := ((probeEval_ae (A i) 0).and (E.frozenProbe_ae a (idx i))).exists
    apply tendsto_nhds_unique hz
    apply hf.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (hA i n hn (z n)).1.symm
  have hG : Continuous G := by
    apply continuous_finsetSum
    intro i _
    by_cases h : w i = e
    · simpa only [if_pos h, K] using trainingKet_continuous (A i)
    · simp only [if_neg h]
      exact continuous_const
  refine ⟨fun η => η * G η, ?_, fun η _ => ⟨hm η, ?_⟩⟩
  · have ht : Tendsto G (𝓝[>] 0) (𝓝 (G 0)) := hG.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    have hzero : G 0 = ∑ i, if w i = e then E.probePair a (idx i) else 0 := by
      simp only [G, hK₀]
    rw [hzero] at ht
    apply ht.congr'
    filter_upwards [self_mem_nhdsWithin (s := Set.Ioi (0 : ℝ)) (a := 0)] with η hη
    field_simp [(show 0 < η from hη).ne'] <;> ring
  · have hpow (i : Fin (q.val+1)) : Tendsto (fun n : ℕ => (n : ℝ) ^ (w i - e)) atTop
        (𝓝 (if w i = e then (1 : ℝ) else 0)) := by
      by_cases h : w i = e
      · rw [if_pos h, h]
        simpa only [sub_self, Real.rpow_zero] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
      · rw [if_neg h, show w i - e = -(e - w i) by ring]
        exact (tendsto_rpow_neg_atTop (sub_pos.mpr (lt_of_le_of_ne (he _ (hle i)) h))).comp
          tendsto_natCast_atTop_atTop
    filter_upwards [ae_all_iff.2 (fun i => probeEval_ae (A i) η)] with z hz
    have hterm (i : Fin (q.val+1)) :
        Tendsto (fun n : ℕ => (n : ℝ) ^ (w i-e) * (A i).probeEval η n (z n)) atTop
          (𝓝 (if w i = e then K i η else 0)) := by
      have h := (hpow i).mul (hz i)
      by_cases hh : w i = e
      · simpa only [if_pos hh, one_mul, K] using h
      · simpa only [if_neg hh, zero_mul] using h
    have hsum := (tendsto_finsetSum Finset.univ (fun i _ => hterm i)).const_mul η
    have hnorm : Tendsto (fun n : ℕ => (n : ℝ) ^ (-e) *
        E.probePrefix p a q (q.val+1) η n (z n)) atTop (𝓝 (η * G η)) := by
      apply hsum.congr'
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      let Y := fun k => E.probePrefix p a q k η n (z n)
      have h₀ : Y 0 = 0 := by simp [Y, probePrefix]
      have htel : ∑ i : Fin (q.val+1), (Y (i.val+1) - Y i.val) = Y (q.val+1) := by
        rw [Fin.sum_univ_eq_sum_range (fun k => Y (k+1) - Y k), Finset.sum_range_sub, h₀, sub_zero]
      change _ = (n : ℝ) ^ (-e) * Y (q.val+1)
      rw [← htel, Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      change _ = (n : ℝ) ^ (-e) * (E.probePrefix p a q ((idx i).val+1) η n (z n) -
        E.probePrefix p a q (idx i).val η n (z n))
      rw [(hA i n hn (z n)).2 η]
      have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
      rw [Real.rpow_sub hn', Real.rpow_neg hn'.le]
      change η * ((n : ℝ) ^ w i / (n : ℝ) ^ e * _) = _ * (η * ((n : ℝ) ^ w i * _))
      ring
    simpa only [sub_self] using hnorm.sub_const (η * G η)

/-- The projection divisor uses the empirical energy of the initial adjoint in gradient units. -/
private def probeEnergy (a : Fin B) (k : ℕ) : Observable H d := fun n z =>
  (∑ i, ((n : ℝ) ^ p.outInit * sensitivity E.φ E.data (initial p z) k a i) ^ 2) / n

/-- The one-step observation and its frozen sensitivity energy are measurable at every width. -/
private theorem probe_measurable (a : Fin B) (q : Layer H) (η : ℝ) (n : ℕ) :
    Measurable (E.probePrefix p a q (q.val+1) η n) ∧ Measurable (E.probeEnergy p a q.val n) := by
  let S := singleProbe a η
  let V := fun z : Draw H d n => E.weights p S 1 z
  have hφ := E.activation.diff.continuous.measurable
  obtain ⟨C, b, hd⟩ := E.activation.derivative
  have hder : Measurable (deriv E.φ) :=
    (hd.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  have hp := fun k i => E.measurable_initial_preact p (n := n) k a i
  have hu (k : ℕ) (i : Fin n) :
      Measurable (fun z : Draw H d n => upstream E.φ E.data (initial p z) k a i) := by
    induction k generalizing i with
    | zero => exact measurable_initial_edge p (.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, hk, ↓reduceDIte, Ops.linearT_apply, mul_one]
        exact Finset.measurable_sum _ fun j _ => ((ih j).mul (hder.comp (hp (H-k) j))).mul
          (measurable_initial_edge p (.middle ⟨H-1-k, by omega⟩ j i))
      · simpa [upstream, hk] using (measurable_const : Measurable (fun _ : Draw H d n => (0 : ℝ)))
  have hs (k : ℕ) (i : Fin n) :
      Measurable (fun z : Draw H d n => sensitivity E.φ E.data (initial p z) k a i) :=
    (hu (H-k) i).mul (hder.comp (hp k i))
  have hj (e : Edge H d n) :
      Measurable (fun z : Draw H d n => jacobian E.φ E.data (initial p z) a e) := by
    cases e with
    | input i j => exact (hs 0 i).mul_const _
    | middle k i j => exact (hs (k.val+1) i).mul (hφ.comp (hp k.val j))
    | output j => exact hφ.comp (hp H j)
  have hw (e : Edge H d n) : Measurable (fun z => V z e) := by
    have hgrad : Measurable (fun z : Draw H d n =>
        optimizerInput p E.φ E.data (E.routine S) 0 (initial p z) e) := by
      simpa [optimizerInput, S, singleProbe, routine, ite_mul] using
        ((hj e).neg.const_mul ((n : ℝ) ^ (p.d e.layer - p.a e.layer)))
    obtain ⟨L, m, hQ⟩ := E.optimizer.regular e.layer 0
    have hbar : Measurable (fun z : Draw H d n =>
        rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => initial p z) e) := by
      apply hQ.continuous.measurable.comp
      apply measurable_pi_iff.2
      intro u
      obtain rfl : u = (0 : Fin 1) := Subsingleton.elim (α := Fin 1) _ _
      exact hgrad
    change Measurable (fun z : Draw H d n => (1-0) * initial p z e -
      η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) *
        rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => initial p z) e / 1)
    exact ((measurable_initial_edge p e).const_mul _).sub ((hbar.const_mul _).div_const _)
  have hv (k : ℕ) (i : Fin n) : Measurable (fun z => preact E.φ E.data (V z) k a i) := by
    induction k generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one]
      exact Finset.measurable_sum _ fun j _ => (hw (.input i j)).mul_const _
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, hk, ↓reduceDIte, Ops.linear_apply, mul_one]
        exact Finset.measurable_sum _ fun j _ => (hw (.middle ⟨k,hk⟩ i j)).mul (hφ.comp (ih j))
      · simpa [preact, hk] using (measurable_const : Measurable (fun _ : Draw H d n => (0 : ℝ)))
  refine ⟨?_, (Finset.measurable_sum _ fun i _ => ((hs q.val i).const_mul
    ((n : ℝ)^p.outInit)).pow_const 2).div_const _⟩
  unfold probePrefix
  simp only [Nat.lt_succ_self, or_true, if_true]
  by_cases hq : q = Fin.last (H+1)
  · simp only [if_pos hq]
    refine Measurable.sub ?_ (E.measurable_initial_logit p a)
    simp only [logits, Ops.linear_apply, mul_one]
    exact Finset.measurable_sum _ fun j _ => (hw (.output j)).mul (hφ.comp (hv H j))
  · simp only [if_neg hq]
    exact (Finset.measurable_sum _ fun i _ => ((hs q.val i).const_mul _).mul
      ((hv q.val i).sub (hp q.val i))).div_const _

/-- Forward covariance recursion gives the same marginal scale as the executed initial column. -/
private theorem probe_pre_marginal (k : ℕ) (i : NT.Site 0 B) :
    (NT.preLaw 0 E.φ E.data 1 k).map (fun v => v i) =
      (gaussianReal 0 1).map (fun y => E.initDeviation i.2 k * y) := by
  classical
  have hφ : Soundness.PL1 E.φ := by
    obtain ⟨C,m,h⟩ := E.activation.pl
    exact ⟨C,m,fun x y => by simpa [Pi.norm_def, Real.norm_eq_abs] using h (fun _ => x) (fun _ => y)⟩
  induction k generalizing i with
  | zero =>
    let X : Matrix (NT.Site 0 B) (Fin d) ℝ := fun i j => E.data i.2 j
    let K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ := fun i j => ∑ t, E.data i.2 t * E.data j.2 t
    have hK : K.PosSemidef := by
      have he : K = X * X.conjTranspose := by
        ext u v
        rw [Matrix.mul_apply]
        simp [K, X, Matrix.conjTranspose]
        rfl
      rw [he]
      exact Matrix.posSemidef_self_mul_conjTranspose X
    have hcov : NT.decayCov 1 K = K := by
      ext u v
      simp [NT.decayCov]
    change (NT.normal (NT.decayCov 1 K)).map _ = _
    rw [hcov]
    simpa only [K, initDeviation, pow_two] using probe_normal_coord hK i
  | succ k ih =>
    let μ := NT.preLaw 0 E.φ E.data 1 k
    let ν := NT.pushActivation E.φ μ
    let act := fun v : NT.SiteValues 0 B => fun j => E.φ (v j)
    have ha : Measurable act := measurable_pi_iff.2 fun j => hφ.continuous.measurable.comp (measurable_pi_apply j)
    have hL (j : NT.Site 0 B) : MemLp (fun v => v j) 2 ν := by
      apply (memLp_two_iff_integrable_sq (measurable_pi_apply j).aestronglyMeasurable).2
      have hf : Measurable (fun v : NT.SiteValues 0 B => v j ^ 2) := (measurable_pi_apply j).pow_const 2
      exact (integrable_map_measure hf.aestronglyMeasurable ha.aemeasurable).2 (probe_coord_square (ih j) hφ).1
    have hdiag : NT.second ν i i = ∫ y, E.φ (E.initDeviation i.2 k * y) ^ 2 ∂gaussianReal 0 1 := by
      change (∫ v, v i * v i ∂μ.map act) = _
      rw [integral_map (f := fun v : NT.SiteValues 0 B => v i * v i) ha.aemeasurable
        ((measurable_pi_apply i).mul (measurable_pi_apply i)).aestronglyMeasurable]
      simpa only [act, pow_two] using (probe_coord_square (ih i) hφ).2
    have hcov : NT.decayCov 1 (NT.second ν) = NT.second ν := by
      ext u v
      simp [NT.decayCov]
    change (NT.normal (NT.decayCov 1 (NT.second ν))).map _ = _
    rw [hcov]
    simpa only [hdiag, initDeviation] using probe_normal_coord (probe_second_psd ν hL) i

/-- One reverse gate multiplies two independent fields on the current layer. -/
private def probeGateLaw (k : ℕ) (K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ) :
    Measure (NT.SiteValues 0 B) :=
  ((NT.preLaw 0 E.φ E.data 1 k).prod (NT.normal K)).map
    (fun z i => deriv E.φ (z.1 i) * z.2 i)

/-- The gate's diagonal moment is its slope energy times the incoming variance. -/
private theorem probe_gate_second (k : ℕ) (K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ)
    (hK : K.PosSemidef) :
    (NT.second (E.probeGateLaw k K)).PosSemidef ∧ ∀ i : NT.Site 0 B,
      NT.second (E.probeGateLaw k K) i i = E.slopeEnergy i.2 k * K i i := by
  let μ := NT.preLaw 0 E.φ E.data 1 k
  let ν := NT.normal K
  let gate := fun (z : NT.SiteValues 0 B × NT.SiteValues 0 B) (i : NT.Site 0 B) =>
    deriv E.φ (z.1 i) * z.2 i
  haveI : IsFiniteMeasure μ := by
    cases k <;> exact Measure.isFiniteMeasure_map _ _
  haveI : IsFiniteMeasure ν := Measure.isFiniteMeasure_map _ _
  have hD : Soundness.PL1 (deriv E.φ) := by
    obtain ⟨C,m,h⟩ := E.activation.derivative
    exact ⟨C,m,fun x y => by simpa [Pi.norm_def, Real.norm_eq_abs] using h (fun _ => x) (fun _ => y)⟩
  have hg : Measurable gate := measurable_pi_iff.2 fun i =>
    (hD.continuous.measurable.comp ((measurable_pi_apply i).comp measurable_fst)).mul
      ((measurable_pi_apply i).comp measurable_snd)
  have hd (i : NT.Site 0 B) := probe_coord_square (E.probe_pre_marginal k i) hD
  have hu (i : NT.Site 0 B) : Integrable (fun y => y i ^ 2) ν ∧ (∫ y, y i ^ 2 ∂ν) = K i i := by
    have hid : Soundness.PL1 id := ⟨1, 0, fun x y => by simp⟩
    obtain ⟨hi, hi'⟩ := probe_coord_square (probe_normal_coord hK i) hid
    exact ⟨hi, by simpa only [id_eq, mul_pow, integral_const_mul, integral_sq_gaussianReal_zero,
      NNReal.coe_one, mul_one, Real.sq_sqrt hK.diag_nonneg] using hi'⟩
  constructor
  · apply probe_second_psd
    intro i
    apply (memLp_two_iff_integrable_sq (measurable_pi_apply i).aestronglyMeasurable).2
    change Integrable (fun z : NT.SiteValues 0 B => z i ^ 2) ((μ.prod ν).map gate)
    apply (integrable_map_measure ((measurable_pi_apply i).pow_const 2).aestronglyMeasurable hg.aemeasurable).2
    simpa only [Function.comp_def, gate, mul_pow] using (hd i).1.mul_prod (hu i).1
  · intro i
    change (∫ z, z i * z i ∂(μ.prod ν).map gate) = _
    rw [integral_map (f := fun v : NT.SiteValues 0 B => v i * v i) hg.aemeasurable
      ((measurable_pi_apply i).mul (measurable_pi_apply i)).aestronglyMeasurable]
    simp only [gate, ← sq, mul_pow]
    rw [integral_prod_mul (fun x : NT.SiteValues 0 B => deriv E.φ (x i) ^ 2)
      (fun y : NT.SiteValues 0 B => y i ^ 2), (hd i).2, (hu i).2]
    rfl

/-- The reverse Gaussian recursion gives one independent squared slope per remaining layer. -/
private theorem backLaw_probe_second (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    (∫ v, v (0,a) ^ 2 ∂NT.backLaw H 0 E.φ E.data 1 (H-k)) =
      ∏ j ∈ Finset.Icc k H, E.slopeEnergy a j := by
  classical
  let m := NT.backLaw H 0 E.φ E.data 1
  have hdc (K : NT.Site 0 B → NT.Site 0 B → ℝ) : NT.decayCov 1 K = K := by
    ext u v
    simp [NT.decayCov]
  have hdc' (K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ) : NT.decayCov 1 K = K := hdc K
  have h (r : ℕ) : r ≤ H → (NT.second (m r)).PosSemidef ∧
      ∀ i : NT.Site 0 B, NT.second (m r) i i = ∏ j ∈ Finset.Icc (H-r) H, E.slopeEnergy i.2 j := by
    induction r with
    | zero =>
      intro _
      let K : Matrix (NT.Site 0 B) (NT.Site 0 B) ℝ := fun _ _ => 1
      have hK : K.PosSemidef := by
        let X : Matrix (NT.Site 0 B) (Fin 1) ℝ := fun _ _ => 1
        have he : K = X * X.conjTranspose := by
          ext u v
          rw [Matrix.mul_apply]
          simp [K, X, Matrix.conjTranspose, Fin.sum_univ_one]
          rfl
        rw [he]
        exact Matrix.posSemidef_self_mul_conjTranspose X
      have hm : m 0 = E.probeGateLaw H K := by
        simp [m, NT.backLaw, probeGateLaw, K]
        rw [hdc]
      rw [hm]
      simpa [K] using E.probe_gate_second H K hK
    | succ r ih =>
      intro hr
      let j := H-(r+1)
      have hj : j+1 = H-r := by
        dsimp [j]
        omega
      have hm : m (r+1) = E.probeGateLaw j (NT.second (m r)) := by
        simp [m, NT.backLaw, probeGateLaw, hdc', j]
      obtain ⟨hK, hd⟩ := ih (by omega)
      obtain ⟨hK', hd'⟩ := E.probe_gate_second j (NT.second (m r)) hK
      rw [hm]
      refine ⟨hK', fun i => ?_⟩
      change NT.second (E.probeGateLaw j (NT.second (m r))) i i = ∏ t ∈ Finset.Icc j H, E.slopeEnergy i.2 t
      rw [hd' i, hd i, ← hj, ← Finset.insert_Icc_add_one_left_eq_Icc (Nat.sub_le H (r+1)),
        Finset.prod_insert (by simp [j])]
  have hh := (h (H-k) (Nat.sub_le _ _)).2 (0,a)
  simpa only [NT.second, m, ← sq, Nat.sub_sub_self hk] using hh

/-- First variation of the normalized projection at the first negative hidden radius [eq:Zdelh]. -/
private theorem first_negative_preact_expansion (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Fin (H+1))
    (hprev : ∀ i < l, 0 ≤ p.radius i.castSucc) (hl : p.radius l.castSucc < 0) :
    ProbeExpansion (E.preactProjection p a l) (-p.radius l.castSucc) 1
      (E.probePair a l.castSucc /
        (1 + ∫ v, v (0,a) ^ 2 ∂NT.backLaw H 0 E.φ E.data 1 (H-l.val))) := by
  classical
  let q := l.castSucc
  let e := -p.radius q
  let b := ∫ v, v (0,a) ^ 2 ∂NT.backLaw H 0 E.φ E.data 1 (H-l.val)
  have hq : q ≠ Fin.last (H+1) := Fin.castSucc_ne_last l
  have hprev' (i : Fin (H+1)) (h : i.val < q.val) := hprev i h
  have he (j : Layer H) (hj : j ≤ q) : -p.radius j ≤ e := by
    rcases lt_or_eq_of_le hj with h | rfl
    · let i : Fin (H+1) := ⟨j.val, (show j.val < l.val from h).trans l.isLt⟩
      have hij : j = i.castSucc := Fin.ext rfl
      rw [hij]
      exact (neg_nonpos.mpr (hprev i h)).trans (neg_pos.mpr hl).le
    · exact le_rfl
  have hexp := E.probe_prefix_expansion p hi hg a q e hprev'
    (fun j hj => by simpa only [if_neg hq] using he j hj)
    (fun η n => (E.probe_measurable p a q η n).1)
  simp only [if_neg hq] at hexp
  have hsum : (∑ i : Fin (q.val+1),
      if -p.radius (i.castLE (Nat.succ_le_of_lt q.isLt)) = e then
        E.probePair a (i.castLE (Nat.succ_le_of_lt q.isLt)) else 0) = E.probePair a q := by
    rw [Finset.sum_eq_single (Fin.last q.val)]
    · have hi : (Fin.last q.val).castLE (Nat.succ_le_of_lt q.isLt) = q := Fin.ext rfl
      simp [hi, e]
    · intro i _ hne
      have hlt : i.val < q.val := lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) (fun h => hne (Fin.ext h))
      let j : Fin (H+1) := ⟨i.val, (show i.val < l.val from hlt).trans l.isLt⟩
      have hij : i.castLE (Nat.succ_le_of_lt q.isLt) = j.castSucc := Fin.ext rfl
      rw [hij, if_neg (ne_of_lt ((neg_nonpos.mpr (hprev j hlt)).trans_lt (neg_pos.mpr hl)))]
    · simp
  rw [hsum] at hexp
  obtain ⟨F, hF, hwidth⟩ := hexp
  have hb : 0 < 1+b := by
    have hb₀ : 0 ≤ b := integral_nonneg fun _ => sq_nonneg _
    linarith
  have henergy : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.probeEnergy p a l.val n (z n))
      atTop (𝓝 b) := by
    dsimp only [b]
    rw [E.backLaw_probe_second a l.val (Nat.le_of_lt_succ l.isLt)]
    exact E.initial_sensitivity_moment p hi a l.val (Nat.le_of_lt_succ l.isLt)
  have hproj (η : ℝ) (n : ℕ) (z : Draw H d n) :
      E.preactProjection p a l η n z =
        E.probePrefix p a q (q.val+1) η n z / (1 + E.probeEnergy p a l.val n z) := by
    cases n with
    | zero => simp [preactProjection, probePrefix, probeEnergy, hq]
    | succ n =>
      let D := ∑ i, (((n+1 : ℕ) : ℝ)^p.outInit *
        sensitivity E.φ E.data (initial p z) l.val a i)^2
      have hn : ((n+1 : ℕ) : ℝ) ≠ 0 := by positivity
      have hd : 1 + D / (n+1 : ℕ) = (((n+1 : ℕ) : ℝ) + D) / (n+1 : ℕ) := by
        rw [add_div, div_self hn]
      simp only [preactProjection, probePrefix, probeEnergy, Nat.lt_succ_self, or_true, if_true, if_neg hq]
      change _ / (((n+1 : ℕ) : ℝ) + D) = (_ / (n+1 : ℕ)) / (1 + D / (n+1 : ℕ))
      rw [hd, div_div_div_cancel_right₀ hn]
      rfl
  refine ⟨fun η => F η / (1+b), ?_, ?_⟩
  · apply (hF.div_const (1+b)).congr'
    exact Eventually.of_forall fun η => by ring
  · intro η hη
    obtain ⟨hm, hw⟩ := hwidth η hη
    refine ⟨fun n => ?_, ?_⟩
    · rw [show E.preactProjection p a l η n = _ from funext (hproj η n)]
      exact (hm n).div (measurable_const.add (E.probe_measurable p a q η n).2)
    · filter_upwards [tends_of_vanishes_sub hw, henergy] with z hz hD
      have hden : Tendsto (fun n => 1 + E.probeEnergy p a l.val n (z n)) atTop (𝓝 (1+b)) :=
        tendsto_const_nhds.add hD
      have hlim := (hz.div hden hb.ne').sub_const (F η / (1+b))
      simpa only [hproj, mul_div_assoc, sub_self, e, q, Pi.div_apply] using hlim

/-- Upper preactivation bounds rule out the first negative radius in a forward prefix. -/
private theorem hidden_radii_nonneg (hi : p.InitStable) (hg : p.InitFaithful)
    (ht : E.StableTraining p) : ∀ l : Fin (H+1), 0 ≤ p.radius l.castSucc := by
  obtain ⟨a, j, hj⟩ := E.nonzero
  have aux (k : ℕ) : ∀ l : Fin (H+1), l.val = k → 0 ≤ p.radius l.castSucc := by
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro l hl
      by_contra! hneg
      have hprev (i : Fin (H+1)) (hil : i < l) : 0 ≤ p.radius i.castSucc :=
        ih i.val ((show i.val < l.val from hil).trans_le hl.le) i rfl
      have hv : 0 ≤ ∫ v, v (0,a) ^ 2 ∂NT.backLaw H 0 E.φ E.data 1 (H-l.val) :=
        integral_nonneg fun _ => sq_nonneg _
      obtain ⟨η, _, _, c, hc, hlow⟩ := probe_floor
        (E.first_negative_preact_expansion p hi hg a ⟨j,hj⟩ l hprev hneg)
        (div_pos (E.probePair_pos a ⟨j,hj⟩ l.castSucc) (by linarith))
      obtain ⟨C, _, hu⟩ := (ht (singleProbe a η) 1).2 false l
      obtain ⟨z, hz, hz'⟩ := (hlow.and hu).exists
      have hzero : Tendsto (fun n : ℕ => (n : ℝ) ^ (-(-p.radius l.castSucc)) * (1 + (B : ℝ)*C))
          atTop (𝓝 0) := by
        simpa only [Function.comp_apply, zero_mul] using
          (((tendsto_rpow_neg_atTop (neg_pos.mpr hneg)).comp tendsto_natCast_atTop_atTop).mul_const
            (1 + (B : ℝ)*C))
      apply (not_le_of_gt hc)
      apply ge_of_tendsto hzero
      filter_upwards [hz, hz', eventually_gt_atTop (0 : ℕ)] with n hlo hup hn
      have hproj := (E.preactProjection_le p a l η hn (z n)).trans
        (add_le_add (le_refl (1 : ℝ)) (mul_le_mul_of_nonneg_left hup (Nat.cast_nonneg B)))
      exact hlo.trans (mul_le_mul_of_nonneg_left hproj (Real.rpow_nonneg (Nat.cast_nonneg n) _))
  exact fun l => aux l.val l rfl

/- Expand Δf = W₀ Δx + ΔW x₁ at the masked column. Propagate Δx/(η n^(-r))
   using the secant v ∫₀¹ φ'(u+sη n^(-r)v) ds, which extends to η = 0.
   At zero rate the chain rule contracts each frozen Jacobian against its own update.
   In the normalized output only the maximizers survive. A program with the rate as a
   scalar input gives the right limit by applying the same secant to rates tending to zero. -/
/-- First variation of the normalized masked logit, including all tied layers [eq:delflimit]. -/
private theorem first_logit_expansion (hi : p.InitStable) (hg : p.InitFaithful)
    (hr : ∀ l : Fin (H+1), 0 ≤ p.radius l.castSucc) (a : Fin B) :
    let e := Finset.univ.sup' Finset.univ_nonempty (logitPower p)
    ProbeExpansion (fun η _ z => E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a)
      e 1 (∑ l : Layer H, if logitPower p l = e then E.probePair a l else 0) := by
  let o := Fin.last (H+1)
  let e := Finset.univ.sup' Finset.univ_nonempty (logitPower p)
  have h := E.probe_prefix_expansion p hi hg a o e (fun i _ => hr i)
    (fun j _ => by simpa only [o, if_pos rfl, ite_true] using
      (Finset.le_sup' (logitPower p) (Finset.mem_univ j)))
    (fun η n => (E.probe_measurable p a o η n).1)
  have hfun : E.probePrefix p a o (o.val+1) =
      fun η _ z => E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a := by
    funext η n z
    unfold probePrefix
    simp only [Nat.lt_succ_self, or_true, if_true, ite_true, o]
    rfl
  rw [hfun] at h
  simp only [o, ite_true, Fin.castLE_rfl, id] at h
  exact h

/-- Positivity prevents cancellation among the layers sharing the largest logit power. -/
private theorem logit_powers_nonpos (hi : p.InitStable) (hg : p.InitFaithful)
    (ht : E.StableTraining p) (hr : ∀ l : Fin (H+1), 0 ≤ p.radius l.castSucc) :
    ∀ l : Layer H, logitPower p l ≤ 0 := by
  obtain ⟨a, j, hj⟩ := E.nonzero
  let e := Finset.univ.sup' Finset.univ_nonempty (logitPower p)
  let v (l : Layer H) := if logitPower p l = e then E.probePair a l else 0
  obtain ⟨l, _, hl⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (logitPower p)
  have hpos (i : Layer H) := E.probePair_pos a ⟨j,hj⟩ i
  have hsum : 0 < ∑ i, v i := by
    have hp : 0 < v l := by simpa only [v, if_pos (show logitPower p l = e from hl.symm)] using hpos l
    apply hp.trans_le
    apply Finset.single_le_sum (f := v) _ (Finset.mem_univ l)
    intro i _
    dsimp [v]
    split
    · exact (hpos i).le
    · exact le_rfl
  have he : e ≤ 0 := by
    apply probe_power_nonpos (E.first_logit_expansion p hi hg hr a) hsum
    intro η _
    apply Programs.Tight.mono _ (ht (singleProbe a η) 1).1
    apply Eventually.of_forall
    intro n z
    let D := E.f p (singleProbe a η) 1 z - E.f p (singleProbe a η) 0 z
    change |D a| ≤ |‖D‖|
    rw [abs_of_nonneg (norm_nonneg D)]
    simpa only [Real.norm_eq_abs] using norm_le_pi_norm D a
  exact fun l => (Finset.le_sup' (logitPower p) (Finset.mem_univ l)).trans he

/-- A negative local radius forces a first-step scale violation [TP4b:2686–2694]. -/
theorem necessary_local_radii (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : ∀ l, 0 ≤ p.radius l := by
  have hr := E.hidden_radii_nonneg p hi hg h.1
  intro l
  rcases Fin.eq_castSucc_or_eq_last l with ⟨i, rfl⟩ | rfl
  · exact hr i
  · simpa [logitPower] using E.logit_powers_nonpos p hi hg h.1 hr (Fin.last (H+1))

/-- Correlation of the initial readout with the feature increment bounds its exponent [eq:delflimit]. -/
theorem necessary_output_transport (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : 1 ≤ p.outInit + p.r := by
  have hr := E.hidden_radii_nonneg p hi hg h.1
  obtain ⟨l, _, hl⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun i : Fin (H+1) => p.radius i.castSucc)
  have hp := E.logit_powers_nonpos p hi hg h.1 hr l.castSucc
  rw [logitPower, if_neg (Fin.castSucc_ne_last l)] at hp
  change p.r = p.radius l.castSucc at hl
  linarith

/-- The ReLU asymptote forces a positive slope somewhere on the positive half-line. -/
private theorem exists_positive_slope : ∃ x : ℝ, 0 < x ∧ 0 < deriv E.φ x := by
  obtain ⟨δ, hδ, hass⟩ := E.activation.asymptote
  obtain ⟨b, hb, happrox⟩ := hass 1 one_pos
  let t := b / 2
  have ht : 0 < t := half_pos hb
  obtain ⟨u, hu, huδ⟩ := ((eventually_gt_atTop t).and
    ((tendsto_rpow_atTop hδ).eventually_gt_atTop (t ^ δ * E.φ 1 + 1))).exists
  have hu' : 1 < u/t := (lt_div_iff₀ ht).2 (by simpa only [one_mul] using hu)
  have herr := happrox t ht (half_lt_self hb) u
  rw [max_eq_left (ht.trans hu).le] at herr
  have hinc : E.φ 1 < E.φ (u/t) := by
    by_contra! hn
    have hle := mul_le_mul_of_nonneg_left hn (Real.rpow_nonneg ht.le δ)
    linarith [(abs_lt.mp herr).1]
  obtain ⟨x, hx, hx'⟩ := exists_deriv_eq_slope E.φ hu' E.activation.diff.continuous.continuousOn
    E.activation.diff.differentiableOn
  refine ⟨x, zero_lt_one.trans hx.1, ?_⟩
  rw [hx']
  exact div_pos (sub_pos.mpr hinc) (sub_pos.mpr hu')

/-- A last-layer row test is multiplied by the trained incoming feature on the same edge. -/
private def lastRowTensor {n : ℕ} (a : Fin B) (W : Weights H d n) (u : Rows n) : Weights H d n
  | .input i j => u i * E.data a j
  | .middle k i j => u i * E.φ (preact E.φ E.data W k.val a j)
  | .output _ => 0

/-- Three registers record the initial preactivation, trained preactivation and scaled readout noise. -/
private def lastRowStatistic (a : Fin B) (F : Rows 3 → ℝ) (β : ℝ → ℕ → ℝ)
    (η : ℝ) : Observable H d := fun n z =>
  let W := E.weights p (singleProbe a η) 1 z
  let u (i : Fin n) := F ![preact E.φ E.data (initial p z) H a i,
    preact E.φ E.data W H a i, β η n * Edge.noise z (.output i)]
  layerMeanSq (E.lastRowTensor a W u) (Fin.last H).castSucc

/-- A row average on the masked column, with the readout-noise multiplier supplied separately. -/
private def probeRowMean (a : Fin B) (k : ℕ) (G : Rows 3 → ℝ) (η b : ℝ) :
    Observable H d := fun n z =>
  (∑ i, G ![preact E.φ E.data (initial p z) k a i,
    preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k a i,
    b * Edge.noise z (.output i)]) / n

/-- A single masked update in μP units, with a separate gain for each physical tensor. -/
private def probeMuStep (a : Fin B) (g : Layer H → ℝ) {n : ℕ} (z : Draw H d n) :=
  trained (AbcdParam.mup (H+1)) E.φ E.data (E.routine (singleProbe a 1)) 0
    (fun _ _ _ _ l => (g l)⁻¹) 1 z

/-- The first hidden update is unchanged by moving the readout scale into the gradient units. -/
private theorem probe_mu_preacts (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (η : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (g : Layer H → ℝ)
    (hgain : ∀ j : Fin (H+1), g j.castSucc = η * (n : ℝ) ^ (-p.radius j.castSucc))
    (k : ℕ) :
    preact E.φ E.data (initial p z) k a = preact E.φ E.data (initial (AbcdParam.mup (H+1)) z) k a ∧
    preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k a =
      preact E.φ E.data (E.probeMuStep a g z) k a := by
  let m := AbcdParam.mup (H+1)
  have hm : m.UniformConditions 0 :=
    ((AbcdParam.uniform_unique m (s := 0) (by norm_num) (by norm_num)).mpr
      ⟨0, by simp [m, AbcdParam.mup, AbcdParam.shift]⟩)
  obtain ⟨hmi, hmg, hmr, _, _⟩ := hm
  have hp : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hw (j : Fin (H+1)) (e : Edge H d n) (he : e.layer = j.castSucc) :
      initial p z e = initial m z e := by
    simp only [initial, he, hi.1 j, hmi.1 j]
  have hpre (u : ℕ) (b : Fin B) :
      preact E.φ E.data (initial p z) u b = preact E.φ E.data (initial m z) u b :=
    E.preact_congr_prefix u b (fun i j => hw 0 (.input i j) rfl)
      (fun l _ i j => hw l.succ (.middle l i j) rfl)
  have hup (u : ℕ) (i : Fin n) :
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) u a i =
      (n : ℝ)^m.outInit * upstream E.φ E.data (initial m z) u a i := by
    induction u generalizing i with
    | zero =>
      change (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * _) =
        (n : ℝ)^m.outInit * ((n : ℝ)^(-m.outInit) * _)
      simp only [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero]
    | succ u ih =>
      by_cases hu : u < H
      · simp only [upstream, dif_pos hu, Ops.linearT_apply, mul_one, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro b _
        simp only [← mul_assoc, ih, hpre, hw (Fin.succ (⟨H-1-u, by omega⟩ : Fin H))
          (.middle ⟨H-1-u, by omega⟩ b i) rfl]
      · simp [upstream, hu]
  have hsens (u : ℕ) (i : Fin n) :
      (n : ℝ)^p.outInit * sensitivity E.φ E.data (initial p z) u a i =
      (n : ℝ)^m.outInit * sensitivity E.φ E.data (initial m z) u a i := by
    simp only [sensitivity, ← mul_assoc, hup, hpre]
  have hstep (j : Fin (H+1)) (e : Edge H d n) (he : e.layer = j.castSucc)
      (hJ : (n : ℝ)^p.outInit * jacobian E.φ E.data (initial p z) a e =
        (n : ℝ)^m.outInit * jacobian E.φ E.data (initial m z) a e) :
      E.weights p (singleProbe a η) 1 z e = E.probeMuStep a g z e := by
    have hraw : rawUpdate p E.φ E.data (E.routine (singleProbe a η)) 0
        (fun _ => initial p z) e =
        rawUpdate m E.φ E.data (E.routine (singleProbe a 1)) 0 (fun _ => initial m z) e := by
      apply congrArg (E.Q e.layer 0)
      funext v
      simpa [optimizerInput, routine, singleProbe, ite_mul, he, hg.1 j, hmg.1 j] using
        congrArg (fun x : ℝ => -x) hJ
    have hexp : -(m.a j.castSucc + m.c j.castSucc) + -p.radius j.castSucc =
        -(p.a j.castSucc + p.c j.castSucc) := by
      have h := hmr j
      unfold AbcdParam.radius at h ⊢
      linarith
    simp only [weights, probeMuStep, trained, history, Fin.snoc_last, routine, singleProbe,
      plain, sub_zero, one_mul, div_one, div_inv_eq_mul]
    change initial p z e - η * (n : ℝ)^(-(p.a e.layer + p.c e.layer)) *
        rawUpdate p E.φ E.data (E.routine (singleProbe a η)) 0 (fun _ => initial p z) e =
      initial m z e - ((n : ℝ)^(-(m.a e.layer + m.c e.layer)) *
        rawUpdate m E.φ E.data (E.routine (singleProbe a 1)) 0 (fun _ => initial m z) e) * g e.layer
    rw [hw j e he, hraw, he, hgain, ← hexp, Real.rpow_add hp]
    ring
  refine ⟨hpre k a, E.preact_congr_prefix k a (fun i b => hstep 0 (.input i b) rfl ?_)
    (fun l _ i j => hstep l.succ (.middle l i j) rfl ?_)⟩
  · simp only [jacobian, ← mul_assoc, hsens]
  · simp only [jacobian, ← mul_assoc, hsens, hpre]

open private MuState MuState.input MuState.action MuPast mu_initial_state mu_history_state
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- Read the physical preactivation from the input weights and forward actions of a μ state. -/
private theorem probe_mu_state_pre {J : ℕ}
    {W : (w : MuSample H d J) → Weights H d (MuSample.n w)} (hW : MuState W)
    (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    RowExpr (fun w i _ => preact E.φ E.data (W w) k a i) := by
  induction k with
  | zero =>
    simpa only [preact, Ops.linear_apply, mul_one] using
      RowExpr.sum (fun j => RowExpr.mul (MuState.input hW j) (RowExpr.scalar (Blocks.PLx.const (E.data a j))))
  | succ k ih =>
    have hx := RowExpr.activation E.activation.diff E.activation.derivative (ih (Nat.le_of_succ_le hk))
    simpa only [preact, dif_pos (show k < H from hk), Ops.linear_apply, mul_one,
      matrixEdge, Bool.false_eq_true, if_false] using MuState.action hW ⟨k,hk⟩ false _ hx

/-- The scalar-aware μ tape reads both preactivations before their activation instructions. -/
private theorem probe_mu_register {J : ℕ} (a : Fin B) (k : ℕ) (hk : k ≤ H)
    (gain : Rows J → Layer H → ℝ) (hg : ∀ l, Blocks.PLx (fun c => gain c l))
    (b : Fin J) (G : Rows 3 → ℝ) (hG : Blocks.PLx G) :
    ∃ (P : PrimitiveProgram H (d+1) J) (K : ℕ) (v : Fin (K+K)),
      ∀ n, 0 < n → ∀ c (z : Draw H d n) (i : Fin n), P.rows K c z i v =
        G ![preact E.φ E.data (initial (AbcdParam.mup (H+1)) z) k a i,
          preact E.φ E.data (E.probeMuStep a (gain c) z) k a i, c b * z.1 i (Fin.last d)] := by
  let S := singleProbe a 1
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  have hstep : MuState (fun w : MuSample H d J => E.probeMuStep a (gain (MuSample.c w)) (MuSample.z w)) := by
    simpa only [MuPast, sub_self, probeMuStep, trained, S] using
      mu_history_state E.φ E.data (E.routine S) hs 1 (fun c _ => gain c) 1
        (fun _ _ l => hg l) (Fin.last 1)
  let v (s : Fin 3) : RowField H d J := fun w i _ =>
    (![preact E.φ E.data (initial (AbcdParam.mup (H+1)) (MuSample.z w)) k a i,
      preact E.φ E.data (E.probeMuStep a (gain (MuSample.c w)) (MuSample.z w)) k a i,
      MuSample.c w b * (MuSample.z w).1 i (Fin.last d)] : Rows 3) s
  have hv (s : Fin 3) : RowExpr (v s) := by
    fin_cases s
    · exact E.probe_mu_state_pre mu_initial_state a k hk
    · exact E.probe_mu_state_pre hstep a k hk
    · exact RowExpr.mul (RowExpr.scalar (Blocks.PLx.coord b)) (RowExpr.input (Fin.last d))
  obtain ⟨P,K,_,j,hP⟩ := compile_row_exprs v hv (fun x _ => G x)
    (fun _ _ hx _ => Blocks.PLx.comp_pl hG hx)
  refine ⟨P,K,j,fun n hn c z i => ?_⟩
  have h := (hP (MuSample.mk n hn c z) i).2
  simp only [v, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  exact h.trans (mul_div_cancel_left₀ _ (by exact_mod_cast hn.ne'))

/-- Finite register representation of the masked forward prefix with a free noise multiplier. -/
private theorem probeRowMean_program (hi : p.InitStable) (hg : p.InitFaithful)
    (hr : ∀ i : Fin (H+1), 0 ≤ p.radius i.castSucc) (a : Fin B) (k : ℕ) (hk : k ≤ H)
    (G : Rows 3 → ℝ) (hG : Blocks.PLx G) :
    ∃ A : TrainingReadout H d B, ∀ η b n (z : Draw H d n),
      A.P.avg (fun u => u A.coord) (A.inputs η n (fun _ => b)) z =
        E.probeRowMean p a k G η b n z := by
  let slot : Fin (2+(H+1)) → TrainingScalar B := Fin.addCases
    (fun j : Fin 2 => if j = 0 then .rate else .baseline a)
    (fun j => .power (p.radius j.castSucc) (hr j))
  let gain (c : Rows (2+(H+1))) : Layer H → ℝ :=
    Fin.lastCases 0 (fun j => c (Fin.castAdd (H+1) 0) * c (Fin.natAdd 2 j))
  have hgain (l : Layer H) : Blocks.PLx (fun c => gain c l) := by
    refine Fin.lastCases ?_ (fun j => ?_) l
    · simpa only [gain, Fin.lastCases_last] using (Blocks.PLx.const (n := 2+(H+1)) 0)
    · simpa only [gain, Fin.lastCases_castSucc] using
        (Blocks.PLx.coord (Fin.castAdd (H+1) (0 : Fin 2))).mul (Blocks.PLx.coord (Fin.natAdd 2 j))
  let ib := Fin.castAdd (H+1) (1 : Fin 2)
  obtain ⟨P,K,v,hP⟩ := E.probe_mu_register a k hk gain hgain ib G hG
  let A : TrainingReadout H d B := ⟨_, K, P, slot, v⟩
  refine ⟨A, fun η b n z => ?_⟩
  by_cases hn : n = 0
  · subst n
    simp [PrimitiveProgram.avg, probeRowMean]
  let c := A.inputs η n (fun _ => b)
  have hg' (j : Fin (H+1)) : gain c j.castSucc = η * (n : ℝ)^(-p.radius j.castSucc) := by
    simp [gain, c, A, TrainingReadout.inputs, slot, Fin.addCases_right, TrainingScalar.value]
  have hb : c ib = b := by
    simp [c, A, ib, TrainingReadout.inputs, slot, TrainingScalar.value]
  obtain ⟨h₀,h₁⟩ := E.probe_mu_preacts p hi hg a η (Nat.pos_of_ne_zero hn) z (gain c) hg' k
  change (∑ i, P.rows K c z i v) / n = _
  unfold probeRowMean
  apply congrArg (fun x : ℝ => x / n)
  exact Finset.sum_congr rfl fun i _ => by
    rw [hP n (Nat.pos_of_ne_zero hn) c z i, hb, h₀, h₁]
    rfl

/-- The scalar-input ket is continuous in the rate and agrees at zero with the frozen forward law. -/
private theorem probeRowMean_limit (hi : p.InitStable) (hg : p.InitFaithful)
    (hr : ∀ i : Fin (H+1), 0 ≤ p.radius i.castSucc) (a : Fin B) (k : ℕ) (hk : k ≤ H)
    (G : Rows 3 → ℝ) (hG : Blocks.PLx G) :
    ∃ m : ℝ → ℝ, Continuous m ∧
      m 0 = (∫ y, G ![E.initDeviation a k * y, E.initDeviation a k * y, 0] ∂gaussianReal 0 1) ∧
      ∀ η (v : ℕ → ℝ), Tendsto v atTop (𝓝 0) →
        (∀ n, Measurable (E.probeRowMean p a k G η (v n) n)) ∧
        ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.probeRowMean p a k G η (v n) n (z n))
          atTop (𝓝 (m η)) := by
  obtain ⟨A, hA⟩ := E.probeRowMean_program p hi hg hr a k hk G hG
  let m (η : ℝ) := A.P.encoded.ketAvg (fun row => row A.coord) (A.center η)
  have hwidth (η : ℝ) (v : ℕ → ℝ) (hv : Tendsto v atTop (𝓝 0)) :
      ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.probeRowMean p a k G η (v n) n (z n))
        atTop (𝓝 (m η)) := by
    have hc : Tendsto (fun n => A.inputs η n (fun _ => v n)) atTop (𝓝 (A.center η)) := by
      apply tendsto_pi_nhds.2
      intro j
      change Tendsto (fun n => (A.slot j).value η n (fun _ => v n)) atTop (𝓝 ((A.slot j).limit η))
      cases A.slot j with
      | baseline i => exact hv
      | rate => exact tendsto_const_nhds
      | power e he =>
        exact trainingScalar_tendsto (η := fun _ => η) tendsto_const_nhds (.power e he : TrainingScalar B)
    filter_upwards [trainingReadout_ae A hc] with z hz
    exact hz.congr' (Eventually.of_forall fun n => hA η (v n) n (z n))
  refine ⟨m, trainingKet_continuous A, ?_, ?_⟩
  · let f (j : Fin 3) (u : Rows 1) := (![u 0, u 0, 0] : Rows 3) j
    have hf (j : Fin 3) : Blocks.PLx (f j) := by
      fin_cases j
      · exact Blocks.PLx.coord 0
      · exact Blocks.PLx.coord 0
      · exact Blocks.PLx.const 0
    have hdiag : Blocks.PLx (fun u : Rows 1 => G ![u 0, u 0, 0]) :=
      Blocks.PLx.comp_pl hG hf
    obtain ⟨z, hz, hz₀⟩ := ((hwidth 0 (fun _ => 0) tendsto_const_nhds).and
      (E.init_column_ae p hi a k hk (G := fun x => G ![x,x,0]) hdiag)).exists
    apply tendsto_nhds_unique hz
    simpa only [probeRowMean, E.zero_probe_weights p, zero_mul] using hz₀
  · intro η v hv
    refine ⟨fun n => ?_, hwidth η v hv⟩
    let c := A.inputs η n (fun _ => v n)
    have hrow : Measurable (fun z : Draw H d n => A.P.rows A.K c z) :=
      (Programs.OuterRate.measurable_primitive_rows A.P A.K n).comp (measurable_id.prodMk measurable_const)
    have hread : Measurable (fun z : Draw H d n => A.P.avg (fun row => row A.coord) c z) :=
      (Finset.measurable_sum _ fun i _ =>
        (measurable_pi_apply A.coord).comp ((measurable_pi_apply i).comp hrow)).div_const _
    exact (funext (hA η (v n) n)) ▸ hread

/-- The last tensor square separates its incoming energy and its tested row mean at every width. -/
private theorem lastRowStatistic_factor (a : Fin B) (F : Rows 3 → ℝ) (β : ℝ → ℕ → ℝ)
    (η : ℝ) (n : ℕ) (z : Draw H d n) :
    E.lastRowStatistic p a F β η n z =
      (if H = 0 then (∑ j, E.data a j ^ 2) / d else
        E.probeRowMean p a (H-1) (fun u => E.φ (u 1) ^ 2) η 0 n z) *
      E.probeRowMean p a H (fun u => F u ^ 2) η (β η n) n z := by
  by_cases h₀ : H = 0
  · simp only [lastRowStatistic, layerMeanSq, layerSum, Fin.val_castSucc, Fin.val_last,
      dif_pos h₀, if_pos h₀, lastRowTensor, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, meanSq_outer, probeRowMean]
    exact mul_comm _ _
  · simp only [lastRowStatistic, layerMeanSq, layerSum, Fin.val_castSucc, Fin.val_last,
      dif_neg h₀, dif_pos le_rfl, if_neg h₀, lastRowTensor, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, meanSq_outer, probeRowMean]
    exact mul_comm _ _

/-- Joint one-step row-test continuity at zero rate on a masked column [TP4b:2674–2679]. -/
private theorem last_row_test_expansion (hi : p.InitStable) (hg : p.InitFaithful)
    (hr : ∀ i : Fin (H+1), 0 ≤ p.radius i.castSucc) (a : Fin B)
    (F : Rows 3 → ℝ) (hF : Blocks.PLx F) (β : ℝ → ℕ → ℝ)
    (hβ : ∀ η : ℝ, 0 < η → Tendsto (β η) atTop (𝓝 0)) :
    let s := E.initDeviation a H
    ProbeExpansion (E.lastRowStatistic p a F β) 0 0
      ((s ^ 2 / (if H = 0 then (d : ℝ) else 1)) *
        ∫ y, F ![s*y, s*y, 0] ^ 2 ∂gaussianReal 0 1) := by
  let Y (η : ℝ) : Observable H d := fun n z =>
    if H = 0 then (∑ j, E.data a j ^ 2) / d else
      E.probeRowMean p a (H-1) (fun u => E.φ (u 1) ^ 2) η 0 n z
  have hY : ∃ q : ℝ → ℝ, Continuous q ∧
      q 0 = E.initDeviation a H ^ 2 / (if H = 0 then (d : ℝ) else 1) ∧
      ∀ η, (∀ n, Measurable (Y η n)) ∧
        ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => Y η n (z n)) atTop (𝓝 (q η)) := by
    by_cases h₀ : H = 0
    · refine ⟨fun _ => (∑ j, E.data a j ^ 2) / d, continuous_const, ?_, ?_⟩
      · rw [if_pos h₀, congrArg (E.initDeviation a) h₀, initDeviation,
          Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      · intro η
        simp only [Y, if_pos h₀]
        exact ⟨fun _ => measurable_const, ae_of_all _ fun _ => tendsto_const_nhds⟩
    · have hφ : Blocks.PLx (fun u : Rows 3 => E.φ (u 1)) :=
        Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 3))
      obtain ⟨q, hq, hq₀, hw⟩ := E.probeRowMean_limit p hi hg hr a (H-1) (Nat.sub_le _ _)
        (fun u => E.φ (u 1) ^ 2) (by simpa only [pow_two] using hφ.mul hφ)
      refine ⟨q, hq, ?_, fun η => ?_⟩
      · have he : H-1+1 = H := by omega
        have hs : E.initDeviation a ((H-1)+1) ^ 2 =
            ∫ y, E.φ (E.initDeviation a (H-1) * y) ^ 2 ∂gaussianReal 0 1 :=
          Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)
        rw [he] at hs
        rw [if_neg h₀, div_one, hs]
        exact hq₀
      · simpa only [Y, if_neg h₀] using hw η (fun _ => 0) tendsto_const_nhds
  obtain ⟨q, hq, hq₀, hYwidth⟩ := hY
  obtain ⟨m, hm, hm₀, hMwidth⟩ := E.probeRowMean_limit p hi hg hr a H le_rfl
    (fun u => F u ^ 2) (by simpa only [pow_two] using hF.mul hF)
  refine ⟨fun η => q η * m η, ?_, ?_⟩
  · have hlim : Tendsto (fun η => q η * m η) (𝓝[>] 0) (𝓝 (q 0 * m 0)) :=
      (hq.mul hm).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    simpa only [pow_zero, div_one, hq₀, hm₀] using hlim
  · intro η hη
    obtain ⟨hYm, hYlim⟩ := hYwidth η
    obtain ⟨hMm, hMlim⟩ := hMwidth η (β η) (hβ η hη)
    constructor
    · intro n
      rw [show E.lastRowStatistic p a F β η n = _ from funext (E.lastRowStatistic_factor p a F β η n)]
      exact (hYm n).mul (hMm n)
    · filter_upwards [hYlim, hMlim] with z hy hx
      simpa only [neg_zero, Real.rpow_zero, one_mul, E.lastRowStatistic_factor p, Y, sub_self] using
        (hy.mul hx).sub_const (q η * m η)

/-- In readout-step units the old Gaussian and the signed optimizer output are on the same row. -/
private def updatedReadoutRow (u : Rows 3) : ℝ :=
  (u 2 - E.Q (Fin.last (H+1)) 0 (fun _ => -E.φ (u 0))) * deriv E.φ (u 1)

/-- The same preactivation can excite the readout update and the hidden derivative. -/
private theorem updatedReadoutRow_pos {s : ℝ} (hs : 0 < s) :
    Blocks.PLx E.updatedReadoutRow ∧
      0 < ∫ y, E.updatedReadoutRow ![s*y, s*y, 0] ^ 2 ∂gaussianReal 0 1 := by
  have hx := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (0 : Fin 3))
  have hd := Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 3))
  have hnx : Blocks.PLx (fun u : Rows 3 => -E.φ (u 0)) := by simpa using hx.const_mul (-1)
  have hq := Blocks.PLx.comp_pl (E.optimizer.regular (Fin.last (H+1)) 0) (fun _ : Fin 1 => hnx)
  have hF : Blocks.PLx E.updatedReadoutRow := ((Blocks.PLx.coord (2 : Fin 3)).sub hq).mul hd
  refine ⟨hF, ?_⟩
  let G (x : ℝ) := E.updatedReadoutRow ![x,x,0]
  let m (i : Fin 3) (v : Rows 1) := (![v 0, v 0, 0] : Rows 3) i
  have hm (i : Fin 3) : Blocks.PLx (m i) := by
    fin_cases i
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.const 0
  obtain ⟨L,k,hG⟩ := Blocks.PLx.comp_pl hF hm
  have hG' : Soundness.PL1 G := ⟨L,k,fun x y => by
    simpa [m, G, Pi.norm_def, Real.norm_eq_abs] using hG (fun _ => x) (fun _ => y)⟩
  obtain ⟨x, hx', hd'⟩ := E.exists_positive_slope
  have hφ := E.activation.positive x hx'
  have hsign := E.optimizer.first (Fin.last (H+1)) (-E.φ x)
  have hneg := sign_eq_neg_one_iff.mp (hsign.trans (sign_neg (neg_neg_of_pos hφ)))
  apply gaussian_sq_pos (F := fun y => G (s*y)) (y := x/s)
    (hG'.continuous.comp (continuous_const.mul continuous_id)) ((hG'.sq.memLp_scale s 1).integrable one_le_two)
  rw [show s * (x/s) = x by field_simp [hs.ne']]
  simpa [G, updatedReadoutRow] using (mul_pos (neg_pos.mpr hneg) hd').ne'

/-- Exact finite rescaling of the time-one masked optimizer input to the last hidden tensor. -/
private theorem gradSize_one_readout (hg : p.InitFaithful) (a : Fin B) {η : ℝ} (hη : 0 < η)
    {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    let o := Fin.last (H+1)
    let g := p.b o - p.c o
    E.gradSize p (singleProbe a η) 1 (Fin.last H).castSucc n z =
      (n : ℝ) ^ (2*g) * (η ^ 2 *
        E.lastRowStatistic p a E.updatedReadoutRow (fun η n => (n : ℝ) ^ (-g) / η) η n z) := by
  let o := Fin.last (H+1)
  let g := p.b o - p.c o
  let S := singleProbe a η
  let W := E.weights p S 1 z
  let V (i : Fin n) := Edge.noise z (.output i)
  let h₀ (i : Fin n) := preact E.φ E.data (initial p z) H a i
  let h₁ (i : Fin n) := preact E.φ E.data W H a i
  let Q₀ (i : Fin n) := E.Q o 0 (fun _ => -E.φ (h₀ i))
  let β := (n : ℝ) ^ (-g) / η
  let u (i : Fin n) := E.updatedReadoutRow ![h₀ i, h₁ i, β * V i]
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hW (i : Fin n) : W (.output i) =
      (n : ℝ) ^ (-p.outInit) * V i - η * (n : ℝ) ^ (-(p.a o + p.c o)) * Q₀ i := by
    have hs1 (f : Fin 1 → Weights H d n) (x : Weights H d n) :
        Fin.snoc (α := fun _ => Weights H d n) f x 1 = x := Fin.snoc_last (α := fun _ => Weights H d n) x f
    simp [hs1, W, weights, trained, history, plain, initial, rawUpdate, optimizerInput, routine, S,
      singleProbe, jacobian, Edge.layer, hg.2, ite_mul, Q₀, V, h₀, o, AbcdParam.outInit]
  have hβ : ((n : ℝ)^g * η) * β = 1 := by
    calc
      _ = (n : ℝ)^g * (n : ℝ)^(-g) := by
        dsimp [β]
        field_simp [hη.ne'] <;> ring
      _ = 1 := by rw [← Real.rpow_add hn', add_neg_cancel, Real.rpow_zero]
  have hW' (i : Fin n) : (n : ℝ)^p.outInit * W (.output i) =
      ((n : ℝ)^g * η) * (β * V i - Q₀ i) := by
    have hstep : p.outInit + -(p.a o + p.c o) = g := by
      dsimp [AbcdParam.outInit,g,o]
      ring
    calc
      _ = ((n : ℝ)^p.outInit * (n : ℝ)^(-p.outInit)) * V i -
          η * ((n : ℝ)^p.outInit * (n : ℝ)^(-(p.a o + p.c o))) * Q₀ i := by
        rw [hW]
        ring
      _ = V i - η * (n : ℝ)^g * Q₀ i := by
        rw [← Real.rpow_add hn', ← Real.rpow_add hn', add_neg_cancel, Real.rpow_zero, one_mul, hstep]
      _ = (((n : ℝ)^g * η) * β) * V i - ((n : ℝ)^g * η) * Q₀ i := by
        rw [hβ]
        ring
      _ = _ := by ring
  have hsen (k : ℕ) (hk : k = H) (i : Fin n) :
      (n : ℝ)^p.outInit * sensitivity E.φ E.data W k a i = ((n : ℝ)^g * η) * u i := by
    subst k
    simp only [sensitivity, Nat.sub_self, upstream]
    change (n : ℝ)^p.outInit * (W (.output i) * deriv E.φ (h₁ i)) =
      ((n : ℝ)^g * η) * ((β * V i - Q₀ i) * deriv E.φ (h₁ i))
    rw [← mul_assoc ((n : ℝ)^p.outInit), hW']
    ring
  have hentry (e : Edge H d n) (he : e.layer = (Fin.last H).castSucc) :
      optimizerInput p E.φ E.data (E.routine S) 1 W e =
        -((n : ℝ)^g * η) * E.lastRowTensor a W u e := by
    have hscale : p.d e.layer - p.a e.layer = p.outInit := by
      rw [he, hg.1]
      ring
    simp only [optimizerInput, hscale]
    have hmask : (∑ b, (E.routine S).error 1 (logits E.φ E.data W) b *
        jacobian E.φ E.data W b e) = -jacobian E.φ E.data W a e := by
      simp [routine, S, singleProbe, ite_mul]
    rw [hmask]
    cases e with
    | input i j =>
      have hk : 0 = H := congrArg Fin.val he
      simp only [jacobian, lastRowTensor]
      linear_combination -(E.data a j) * hsen 0 hk i
    | middle k i j =>
      have hk : k.val+1 = H := congrArg Fin.val he
      simp only [jacobian, lastRowTensor]
      linear_combination -(E.φ (preact E.φ E.data W k.val a j)) * hsen (k.val+1) hk i
    | output j => exact (Fin.castSucc_ne_last (Fin.last H) he.symm).elim
  change layerMeanSq (optimizerInput p E.φ E.data (E.routine S) 1 W) (Fin.last H).castSucc =
    (n : ℝ) ^ (2*g) * (η ^ 2 * layerMeanSq (E.lastRowTensor a W u) (Fin.last H).castSucc)
  rw [layerMeanSq_rescale _ _ _ _ hentry, show 2*g = g+g by ring, Real.rpow_add hn']
  ring

/-- A larger readout step changes the scale presented to a hidden optimizer [TP4b:1551–1560,2674–2679]. -/
theorem necessary_readout_scale (hi : p.InitStable) (hg : p.InitFaithful)
    (h : E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) : p.b (Fin.last (H+1)) ≤ p.c (Fin.last (H+1)) := by
  by_contra! hbc
  let g := p.b (Fin.last (H+1)) - p.c (Fin.last (H+1))
  have hgpos : 0 < g := sub_pos.mpr hbc
  obtain ⟨a, j, hj⟩ := E.nonzero
  have hs := E.initDeviation_pos a ⟨j,hj⟩ H
  obtain ⟨hF, hpos⟩ := E.updatedReadoutRow_pos hs
  let β (η : ℝ) (n : ℕ) := (n : ℝ) ^ (-g) / η
  have hβ (η : ℝ) (_ : 0 < η) : Tendsto (β η) atTop (𝓝 0) := by
    simpa only [β, Function.comp_apply, zero_div] using
      (((tendsto_rpow_neg_atTop hgpos).comp tendsto_natCast_atTop_atTop).div_const η)
  have hlim := E.last_row_test_expansion p hi hg (E.hidden_radii_nonneg p hi hg h.1)
    a E.updatedReadoutRow hF β hβ
  have hd : (0 : ℝ) < d := by exact_mod_cast (Nat.zero_le j.val).trans_lt j.isLt
  have hden : 0 < (if H = 0 then (d : ℝ) else 1) := by split <;> positivity
  obtain ⟨η, hη, hm, hfloor⟩ := probe_floor hlim (mul_pos (div_pos (sq_pos_of_pos hs) hden) hpos)
  simp only [neg_zero, Real.rpow_zero, one_mul] at hfloor
  obtain ⟨c, hc, hlow⟩ := hfloor
  let X := E.lastRowStatistic p a E.updatedReadoutRow β η
  have hL : Lower (fun n z => η ^ 2 * X n z) :=
    ⟨η ^ 2 * c, mul_pos (sq_pos_of_pos hη) hc,
      hlow.mono fun _ hz => hz.mono fun _ hle => mul_le_mul_of_nonneg_left hle (sq_nonneg η)⟩
  refine not_boundedScale_of_growth (e := 2*g) (by linarith) (fun n => (hm n).const_mul _) hL ?_
    ((h.2 1).1 (singleProbe a η) 1 le_rfl (Fin.last H).castSucc)
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn z
  exact E.gradSize_one_readout p hg a hη hn z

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

/-- Take the width limit at fixed rate before extracting a large-rate coefficient. -/
private def ProbeMoment (X : ℝ → Observable H d) (s c : ℝ) : Prop :=
  ∃ m : ℝ → ℝ, (∀ η, 0 < η → Vanishes (fun n z => X η n z - m η)) ∧
    Tendsto (fun η => m η / η ^ s) atTop (𝓝 c)

/-- Each subsequent activation acts on the power inherited from an active hidden layer. -/
private def probePower (δ : ℝ) (l : Fin (H+1)) : ℝ :=
  ∑ j : Fin (H+1), if j ≤ l ∧ p.radius j.castSucc = 0 then δ ^ (l.val + 1 - j.val) else 0

/-- The masked column is tested against its initial activation or its initial upstream derivative. -/
private def probeLayerPair (a : Fin B) (l : Fin (H+1)) (back : Bool) (g : ℝ → ℝ) (η : ℝ) :
    Observable H d := fun n z =>
  let W := initial p z
  let y := E.feature true l (E.weights p (singleProbe a η) 1 z)
  let x := E.feature true l W
  let D := if l = Fin.last H then fun i => z.1 i (Fin.last d)
    else fun i => (n : ℝ) ^ p.outInit * upstream E.φ E.data W (H-l.val) a i
  (∑ i, if back then D i * (y i a - x i a) else g (x i a) * y i a) / n

/-- The two induction coefficients needed by the next square matrix. -/
private def ProbeOverlap (δ : ℝ) (a : Fin B) (l : Fin (H+1)) : Prop :=
  ∀ back : Bool, ∃ c, 0 < c ∧ ProbeMoment (E.probeLayerPair p a l back id) (probePower p δ l) c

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
    change A.q (s * xy.1) * xy.2 ≤ 0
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
      have hle := mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (neg_le_self (abs_nonneg (w 2))) hg) hk.le
      linarith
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
      change Continuous fun w : Rows 3 => R.drive.eval (R.σ * w 0) (w 1) (deriv E.φ (R.σ * w 0) * (v * |w 2|))
      simp only [hA, ProbeDrive.eval]
      exact bar.continuous.comp (by fun_prop)
    | inactive b c k hk =>
      change Continuous fun w : Rows 3 => R.drive.eval (R.σ * w 0) (w 1) (deriv E.φ (R.σ * w 0) * (v * |w 2|))
      simp only [hA, ProbeDrive.eval]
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

/-- A single sign of the upstream normal, coupled across learning rates on a fixed Gaussian space. -/
private structure ProbeKetPath where
  row : ℝ → Rows 3 → Rows 4
  limit : Rows 3 → Rows 4
  measurable : ∀ η, 1 ≤ η → Measurable (row η)
  measurableLimit : Measurable limit
  tends : ∀ w, Tendsto (fun η => row η w) atTop (𝓝 (limit w))
  growth : ∃ C : ℝ, ∃ q : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, ‖row η w‖ ≤ C * (1 + ‖w‖)^q

/-- One Gaussian polynomial dominates a PL observable simultaneously along the large-rate path. -/
private theorem ProbeKetPath.test_limit (A : ProbeKetPath) {F : Rows 4 → ℝ} (hF : Blocks.PLx F) :
    Integrable (fun w => F (A.limit w)) (Programs.stdPi 3) ∧
      Tendsto (fun η => ∫ w, F (A.row η w) ∂Programs.stdPi 3)
        atTop (𝓝 (∫ w, F (A.limit w) ∂Programs.stdPi 3)) := by
  obtain ⟨L,r,hpl⟩ := hF
  have h : Limits.PLn F L r := hpl
  obtain ⟨C,q,hC,hbd⟩ := A.growth
  let K := (|F 0| + |L|) * (1 + C) ^ (r+1)
  let D := fun w : Rows 3 => K * (1 + ‖w‖) ^ (q * (r+1))
  have hi : Integrable D (Programs.stdPi 3) :=
    (Programs.integrable_one_add_norm_pow_stdPi 3 (q * (r+1))).const_mul K
  have dom (w : Rows 3) (x : Rows 4) (hx : ‖x‖ ≤ C * (1 + ‖w‖)^q) : ‖F x‖ ≤ D w := by
    have hu : 1 ≤ (1 + ‖w‖)^q := one_le_pow₀ (by linarith [norm_nonneg w])
    have hb : 1 + ‖x‖ ≤ (1+C) * (1 + ‖w‖)^q := by linarith
    calc ‖F x‖ ≤ (|F 0| + |L|) * (1 + ‖x‖) ^ (r+1) := h.growth x
      _ ≤ (|F 0| + |L|) * ((1+C) * (1 + ‖w‖)^q) ^ (r+1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) (by positivity)
      _ = D w := by simp only [D, K, mul_pow, pow_mul, mul_assoc]
  have hlim (w : Rows 3) : ‖A.limit w‖ ≤ C * (1 + ‖w‖)^q :=
    le_of_tendsto (A.tends w).norm ((eventually_ge_atTop (1 : ℝ)).mono fun η hη => hbd η hη w)
  refine ⟨hi.mono' (h.continuous.measurable.comp A.measurableLimit).aestronglyMeasurable
    (ae_of_all _ fun w => dom w _ (hlim w)), ?_⟩
  apply tendsto_integral_filter_of_dominated_convergence D
  · exact (eventually_ge_atTop (1 : ℝ)).mono fun η hη =>
      (h.continuous.measurable.comp (A.measurable η hη)).aestronglyMeasurable
  · exact (eventually_ge_atTop (1 : ℝ)).mono fun η hη => ae_of_all _ fun w => dom w _ (hbd η hη w)
  · exact hi
  · exact ae_of_all _ fun w => (h.continuous.tendsto _).comp (A.tends w)

private def probeColumnPower (δ : ℝ) (l : Fin (H+1)) (post : Bool) : ℝ :=
  if post then probePower p δ l else probePower p δ l / δ

private def probeColumnSample (a b : Fin B) (l : Fin (H+1)) (post : Bool) (η e : ℝ)
    {n : ℕ} (z : Draw H d n) (i : Fin n) : Rows 4 :=
  let W := initial p z
  let x := E.feature true l W i a
  let D := if l = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data W (H-l.val) a i
  let y := E.feature post l (E.weights p (singleProbe a η) 1 z) i b
  ![x, D, y / η^e, (y-x) / η^e]

private structure ProbeColumnKets (a b : Fin B) (l : Fin (H+1)) (post : Bool) (e : ℝ) where
  half : Bool → ProbeKetPath
  width : ∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
    Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b l post η e z i)) / n -
      ((∫ w, F ((half true).row η w) ∂Programs.stdPi 3) +
       (∫ w, F ((half false).row η w) ∂Programs.stdPi 3)) / 2)

private def ProbeRow.signedLimit (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post v : Bool)
    (w : Rows 3) : Rows 4 :=
  let sign : ℝ := if v then 1 else -1
  let y := R.value φ δ post sign w
  ![φ (R.σ * w 0), R.τ * (sign * |w 2|), y, y]

/-- The two limits in the ReLU asymptote also apply along a varying preactivation. -/
private theorem probe_scaled_activation {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    {h : ℝ → ℝ} {u : ℝ} (hh : Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 u)) :
    Tendsto (fun η => E.φ (h η) / η^q) atTop (𝓝 ((max u 0)^δ)) := by
  obtain ⟨C,hC⟩ := E.probe_activation_error δ hδ
  have he (η : ℝ) (hη : 0 < η) : (max (h η / η^(q/δ)) 0)^δ = (max (h η) 0)^δ / η^q := by
    have hp := Real.rpow_pos_of_pos hη (q/δ)
    have hm : max (h η / η^(q/δ)) 0 = max (h η) 0 / η^(q/δ) := by
      rcases le_total 0 (h η) with hn | hn
      · rw [max_eq_left (div_nonneg hn hp.le), max_eq_left hn]
      · rw [max_eq_right (div_nonpos_of_nonpos_of_nonneg hn hp.le), max_eq_right hn, zero_div]
    rw [hm, Real.div_rpow (le_max_right _ _) hp.le, ← Real.rpow_mul hη.le, div_mul_cancel₀ _ hδ.1.ne']
  have hdiff : Tendsto (fun η => E.φ (h η) / η^q - (max (h η / η^(q/δ)) 0)^δ)
      atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_
      (tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hq) :
        Tendsto (fun η : ℝ => C / η^q) atTop (𝓝 0))
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    rw [Real.norm_eq_abs, he η hη, ← sub_div, abs_div, abs_of_pos (Real.rpow_pos_of_pos hη q)]
    exact div_le_div_of_nonneg_right (hC _) (Real.rpow_nonneg hη.le _)
  have hc : Continuous (fun x : ℝ => (max x 0)^δ) := by
    have := hδ.1
    fun_prop (disch := positivity)
  have hpow : Tendsto (fun η => (max (h η / η^(q/δ)) 0)^δ) atTop (𝓝 ((max u 0)^δ)) :=
    (hc.tendsto u).comp hh
  simpa only [sub_add_cancel, zero_add] using hdiff.add hpow

/-- The selected column sees the initial Gaussian pair and the same preactivation in both readings. -/
private def ProbeRow.realizes (R : ProbeRow) (φ : ℝ → ℝ) (δ q : ℝ) (post : Bool)
    (T : Bool → ProbeKetPath) : Prop := ∀ (v : Bool) (w : Rows 3),
  let sign : ℝ := if v then 1 else -1
  let x := φ (R.σ * w 0)
  let e := if post then q else q/δ
  ∃ h : ℝ → ℝ, Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 (R.pre φ sign w)) ∧
    ∀ᶠ η : ℝ in atTop,
      let y := if post then φ (h η) else h η
      (T v).row η w = ![x, R.τ * (sign * |w 2|), y / η^e, (y-x) / η^e]

/-- Positive rate power erases the initial column from the centered coordinate. -/
private theorem probe_selected_limit (R : ProbeRow) {δ q : ℝ} (hδ : ReluAsymptote E.φ δ)
    (hq : 0 < q) (post : Bool) (T : Bool → ProbeKetPath) (hT : R.realizes E.φ δ q post T) :
    ∀ v w, (T v).limit w = R.signedLimit E.φ δ post v w := by
  intro v w
  let sign : ℝ := if v then 1 else -1
  let x := E.φ (R.σ * w 0)
  let e := if post then q else q/δ
  obtain ⟨h,hh,he⟩ := hT v w
  let y := fun η => if post then E.φ (h η) else h η
  have hy : Tendsto (fun η => y η / η^e) atTop (𝓝 (R.value E.φ δ post sign w)) := by
    cases post
    · exact hh
    · exact E.probe_scaled_activation hδ hq hh
  have hpos : 0 < e := by cases post <;> simp [e, hq, div_pos hq hδ.1]
  have hx : Tendsto (fun η : ℝ => x / η^e) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hpos)
  have hd : Tendsto (fun η => (y η-x) / η^e) atTop (𝓝 (R.value E.φ δ post sign w)) := by
    simpa only [sub_div, sub_zero] using hy.sub hx
  have hvec : Tendsto (fun η => ![x, R.τ * (sign * |w 2|), y η / η^e, (y η-x) / η^e])
      atTop (𝓝 (R.signedLimit E.φ δ post v w)) := by
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact tendsto_const_nhds
    · exact tendsto_const_nhds
    · exact hy
    · exact hd
  exact tendsto_nhds_unique ((T v).tends w) (hvec.congr' (he.mono fun _ hv => hv.symm))

/-- At the input the bar integrates against the counting measure on signed data coordinates. -/
private theorem probe_input_bar (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) {τ : ℝ} (hτ : 0 < τ) :
    ∃ A : ProbeBar, (∀ x, A.q x = -E.Q 0 0 (fun _ => -(τ*x))) ∧
      ∀ s, A.eval s = ∑ j, A.q (s * E.data a j) * E.data a j := by
  classical
  let q (x : ℝ) := -E.Q 0 0 (fun _ => -(τ*x))
  let atom (j : Fin d) := (E.data a j, E.data a j)
  let μ := ∑ j : Fin d, Measure.dirac (atom j)
  have hint (f : ℝ × ℝ → ℝ) : Integrable f μ :=
    integrable_finsetSum_measure.mpr fun _ _ => integrable_dirac (by simp)
  have heval (f : ℝ × ℝ → ℝ) : ∫ xy, f xy ∂μ = ∑ j, f (atom j) := by
    rw [show μ = ∑ j : Fin d, Measure.dirac (atom j) from rfl,
      integral_finsetSum_measure (f := f) (μ := fun j => Measure.dirac (atom j))
        (fun _ _ => integrable_dirac (by simp))]
    simp
  obtain ⟨_,_,hpl⟩ := E.optimizer.regular 0 0
  have hq : Continuous q :=
    (hpl.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => -(τ*x)) by fun_prop)).neg
  have hs (x : ℝ) : SignType.sign (q x) = SignType.sign x := by
    have h := E.optimizer.first 0 (-(τ*x))
    rcases lt_trichotomy x 0 with hx | rfl | hx
    · have hp := sign_eq_one_iff.mp (h.trans (sign_pos (neg_pos.mpr
        (mul_neg_of_pos_of_neg hτ hx))))
      exact (sign_neg (neg_neg_of_pos hp)).trans (sign_neg hx).symm
    · have hz : E.Q 0 0 (fun _ => (0 : ℝ)) = 0 := by
        apply sign_eq_zero_iff.mp
        simpa using h
      simp [q, hz]
    · have hn := sign_eq_neg_one_iff.mp (h.trans (sign_neg (neg_neg_of_pos (mul_pos hτ hx))))
      exact (sign_pos (neg_pos.mpr hn)).trans (sign_pos hx).symm
  refine ⟨{ μ := μ
            q := q
            sign := hs
            aligned := ?_
            pair_integrable := hint _
            pairing := ?_
            integrable := fun _ => hint _
            continuous := ?_ }, fun _ => rfl,
    fun s => heval (fun xy => q (s*xy.1)*xy.2)⟩
  · apply ae_finsetSum_measure_iff.mpr
    intro j _
    simpa [ae_dirac_eq, atom] using mul_self_nonneg (E.data a j)
  · rw [heval]
    obtain ⟨j,hj⟩ := ha
    exact (mul_self_pos.mpr hj).trans_le (Finset.single_le_sum
      (f := fun i => E.data a i * E.data a i) (fun i _ => mul_self_nonneg _) (Finset.mem_univ j))
  · simp_rw [heval]
    exact continuous_finsetSum _ fun j _ =>
      (hq.comp (continuous_id.mul_const (E.data a j))).mul_const (E.data a j)

/-- Change a normalized preactivation row into the corresponding normalized activation row. -/
private def probePostMap (φ : ℝ → ℝ) (δ q η : ℝ) (u : Rows 4) : Rows 4 :=
  let y := φ (η^(q/δ) * u 2) / η^q
  ![u 0, u 1, y, y - u 0 / η^q]

/-- A bounded activation error gives a polynomial envelope uniform in the rate. -/
private theorem probePostMap_growth {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q) :
    ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ u : Rows 4,
      ‖probePostMap E.φ δ q η u‖ ≤ C*(1+‖u‖)^k := by
  obtain ⟨c,hc⟩ := E.probe_activation_error δ hδ
  obtain ⟨m,hm⟩ := exists_nat_ge δ
  refine ⟨|c|+3, m+1, by positivity, fun η hη u => ?_⟩
  have ht := Real.rpow_pos_of_pos (zero_lt_one.trans_le hη) (q/δ)
  have hs := Real.one_le_rpow hη hq.le
  let M := (1+‖u‖)^(m+1)
  have hbase : 1 ≤ 1+‖u‖ := by linarith [norm_nonneg u]
  have hM : 1 ≤ M := one_le_pow₀ hbase
  have hn : ‖u‖ ≤ M := by
    calc ‖u‖ ≤ (1+‖u‖)^1 := by simp
         _ ≤ M := pow_le_pow_right₀ hbase (by omega)
  have hcoord (j : Fin 4) : |u j| ≤ M := (norm_le_pi_norm u j).trans hn
  have hpow : (max (u 2) 0)^δ ≤ M := by
    calc _ ≤ (1+‖u‖)^δ := Real.rpow_le_rpow (le_max_right _ _) (max_le
            ((le_abs_self _).trans ((norm_le_pi_norm u 2).trans (by linarith))) (by positivity)) hδ.1.le
         _ ≤ (1+‖u‖)^((m+1 : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le hbase (by push_cast; linarith)
         _ = M := Real.rpow_natCast _ _
  have hmax : max (η^(q/δ) * u 2) 0 = η^(q/δ) * max (u 2) 0 := by
    rcases le_total 0 (u 2) with h | h
    · rw [max_eq_left h, max_eq_left (mul_nonneg ht.le h)]
    · rw [max_eq_right h, max_eq_right (mul_nonpos_of_nonneg_of_nonpos ht.le h), mul_zero]
  have he := (abs_le.mp (hc (η^(q/δ) * u 2))).2
  rw [hmax, Real.mul_rpow ht.le (le_max_right _ _), ← Real.rpow_mul (zero_le_one.trans hη),
    div_mul_cancel₀ _ hδ.1.ne'] at he
  let y := E.φ (η^(q/δ)*u 2) / η^q
  have hy : |y| ≤ |c| + M := by
    rw [abs_of_nonneg (div_nonneg (E.activation.nonneg _).1 (zero_le_one.trans hs))]
    apply (div_le_iff₀ (zero_lt_one.trans_le hs)).2
    nlinarith only [he, le_abs_self c, mul_le_mul_of_nonneg_left hpow (zero_le_one.trans hs),
      mul_le_mul_of_nonneg_left hs (abs_nonneg c)]
  have hx : |u 0 / η^q| ≤ M := by
    rw [abs_div, abs_of_pos (zero_lt_one.trans_le hs)]
    exact (div_le_self (abs_nonneg _) hs).trans (hcoord 0)
  have hb : |c| + M + M ≤ (|c|+3)*M := by
    nlinarith only [mul_le_mul_of_nonneg_left hM (abs_nonneg c), hM]
  change ‖probePostMap E.φ δ q η u‖ ≤ (|c|+3)*M
  apply (pi_norm_le_iff_of_nonneg (by positivity)).2
  intro j
  fin_cases j
  · exact (hcoord 0).trans (by linarith [abs_nonneg c])
  · exact (hcoord 1).trans (by linarith [abs_nonneg c])
  · exact hy.trans (by linarith)
  · exact (by simpa only [sub_eq_add_neg, abs_neg] using
        abs_add_le y (-(u 0 / η^q)) : |y - u 0 / η^q| ≤ |y| + |u 0 / η^q|).trans
      ((add_le_add hy hx).trans hb)

/-- Applying the activation to a folded path preserves its pointwise limit and common envelope. -/
private theorem probe_post_path {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    (T : ProbeKetPath) : ∃ U : ProbeKetPath,
      ∀ η w, U.row η w = probePostMap E.φ δ q η (T.row η w) := by
  let y (u : Rows 4) := (max (u 2) 0)^δ
  let lim (u : Rows 4) : Rows 4 := ![u 0, u 1, y u, y u]
  have hlim : Continuous lim := by
    apply continuous_pi
    intro j
    fin_cases j <;> dsimp [lim, y] <;> fun_prop (disch := first | exact hδ.1.le | exact hδ.1)
  have hmap (η : ℝ) : Continuous (probePostMap E.φ δ q η) := by
    have hφ := E.activation.diff.continuous
    apply continuous_pi
    intro j
    fin_cases j <;> dsimp [probePostMap] <;> fun_prop
  refine ⟨{ row := fun η w => probePostMap E.φ δ q η (T.row η w),
            limit := fun w => lim (T.limit w),
            measurable := fun η hη => (hmap η).measurable.comp (T.measurable η hη),
            measurableLimit := hlim.measurable.comp T.measurableLimit,
            tends := ?_, growth := ?_ }, fun _ _ => rfl⟩
  · intro w
    have hi := tendsto_pi_nhds.mp (T.tends w)
    let h (η : ℝ) := η^(q/δ) * T.row η w 2
    have hh : Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 (T.limit w 2)) := by
      refine (hi 2).congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
      dsimp [h]
      field_simp [(Real.rpow_pos_of_pos hη (q/δ)).ne']
    have hy := E.probe_scaled_activation hδ hq hh
    have hx := (hi 0).div_atTop (tendsto_rpow_atTop hq)
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact hi 0
    · exact hi 1
    · exact hy
    · change Tendsto (fun x => E.φ (h x) / x^q - T.row x w 0 / x^q) atTop
        (𝓝 ((max (T.limit w 2) 0)^δ))
      simpa only [sub_zero] using hy.sub hx
  · obtain ⟨C,k,hC,hT⟩ := T.growth
    obtain ⟨D,m,hD,hU⟩ := E.probePostMap_growth hδ hq
    refine ⟨D*(1+C)^m,k*m, by positivity, fun η hη w => ?_⟩
    have h1 : 1 ≤ (1+‖w‖)^k := one_le_pow₀ (by linarith [norm_nonneg w])
    have hbd : 1+‖T.row η w‖ ≤ (1+C)*(1+‖w‖)^k := by
      linarith [hT η hη w]
    calc
      _ ≤ D*(1+‖T.row η w‖)^m := hU η hη _
      _ ≤ D*((1+C)*(1+‖w‖)^k)^m :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbd m) hD
      _ = _ := by rw [mul_pow, pow_mul]; ring

/-- The finite column, the centered coordinate and both folded halves commute with activation. -/
private theorem probe_post_kets {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    {a b : Fin B} {l : Fin (H+1)} (R : ProbeRow)
    (T : E.ProbeColumnKets p a b l false (q/δ)) :
    ∃ U : E.ProbeColumnKets p a b l true q,
      R.realizes E.φ δ q false T.half → R.realizes E.φ δ q true U.half := by
  choose half hhalf using fun v => E.probe_post_path hδ hq (T.half v)
  have recover (η : ℝ) (hη : 0 < η) (x : ℝ) : η^(q/δ) * (x / η^(q/δ)) = x := by
    field_simp [(Real.rpow_pos_of_pos hη (q/δ)).ne']
  refine ⟨⟨half, ?_⟩, ?_⟩
  · intro η hη F hF
    have hy : Blocks.PLx (fun u : Rows 4 => E.φ (η^(q/δ)*u 2) / η^q) := by
      simpa only [div_eq_mul_inv] using (Blocks.PLx.comp_pl E.activation.pl
        (fun _ : Fin 1 => Blocks.PLx.const_mul (η^(q/δ)) (Blocks.PLx.coord (2 : Fin 4)))).mul_const (η^q)⁻¹
    have hPL : Blocks.PLx (fun u => F (probePostMap E.φ δ q η u)) := by
      apply Blocks.PLx.comp_pl hF (s := fun j u => probePostMap E.φ δ q η u j)
      intro j
      fin_cases j
      · exact Blocks.PLx.coord 0
      · exact Blocks.PLx.coord 1
      · exact hy
      · change Blocks.PLx fun u : Rows 4 => E.φ (η^(q/δ) * u 2) / η^q - u 0 / η^q
        simpa only [div_eq_mul_inv] using
          hy.sub ((Blocks.PLx.coord (0 : Fin 4)).mul_const (η^q)⁻¹)
    have hs (n : ℕ) (z : Draw H d n) (i : Fin n) :
        probePostMap E.φ δ q η (E.probeColumnSample p a b l false η (q/δ) z i) =
          E.probeColumnSample p a b l true η q z i := by
      funext j
      fin_cases j <;> simp [probeColumnSample, probePostMap, feature, recover η hη, sub_div]
    simpa only [hhalf, hs] using T.width η hη _ hPL
  · intro hT v w
    obtain ⟨h,hh,hrow⟩ := hT v w
    refine ⟨h, hh, ?_⟩
    filter_upwards [hrow, eventually_gt_atTop (0 : ℝ)] with η hrow hη
    rw [hhalf, hrow]
    simp [probePostMap, recover η hη, sub_div]

set_option maxHeartbeats 1200000 in
/-- Every fixed-rate test of the preactivation row has an exact finite primitive readout. -/
private theorem probe_column_pre_readout (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (l : Fin (H+1)) (η e : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
    ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.probeEval η n z = (∑ i, F (E.probeColumnSample p a b l false η e z i)) / n := by
  let nextLayer : Fin (H+1) := ⟨min (l.val+1) H, (min_le_right _ _).trans_lt (Nat.lt_succ_self H)⟩
  obtain ⟨A,hseed,hin,had,hx₀,hgain⟩ := E.probe_seed_inputs p hi hg a b l nextLayer
    (fun j _ => hb.1 j.castSucc)
  obtain ⟨C,hC,hbase⟩ := E.probe_base_reads p hi a b l A hin
  let Y : ProbeField H d := fun s _ z => preact E.φ E.data (E.weights p (singleProbe a s) 1 z) l.val b
  let base : ProbeField H d := fun s _ z => preact E.φ E.data (E.probeBefore p a l s z) l.val b
  let gain : ProbeField H d := fun s n _ _ => s*(n : ℝ)^(-p.radius l.castSucc)
  let seed : ProbeField H d := fun s _ z => E.probeSeed p a b s z l.val
  have hy : ProbeReads C Y := by
    have hr := probe_reads_map (A := C) (X := ![base,gain,seed]) (fun j => by
      fin_cases j
      · exact hbase
      · exact hC _ hgain
      · exact hC _ hseed)
      ((Blocks.PLx.coord (0 : Fin 3)).add ((Blocks.PLx.coord 1).mul (Blocks.PLx.coord 2)))
    apply hr.congr
    intro s n hn z i
    have h := E.probeSeed_spec p hg a b s hn z l (E.probeBefore p a l s z)
      (E.weights p (singleProbe a s) 1 z) (fun w hw => ⟨if_pos hw,rfl⟩)
      (fun w hw => ⟨if_neg (by simpa only [hw, Fin.val_castSucc] using lt_irrefl l.val),rfl⟩) i
    change preact E.φ E.data (E.probeBefore p a l s z) l.val b i +
      (s * (n : ℝ)^(-p.radius l.castSucc)) * E.probeSeed p a b s z l.val i = _
    dsimp only [Y]
    linarith only [h]
  let D : ProbeField H d := fun _ n z i => if l = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i
  obtain ⟨U,hU,hD⟩ : ∃ U : TrainingReadout H d B, ProbeKeeps C U ∧ ProbeReads U D := by
    by_cases hl : l = Fin.last H
    · obtain ⟨U,hU,hnoise⟩ := probe_emit_reads C (probe_reads_const C 0) (.input (Fin.last d))
      exact ⟨U,hU,hnoise.congr (fun _ _ _ _ _ => by simp only [D, if_pos hl, probeLineValue])⟩
    · have hlH : l.val < H := (show l < Fin.last H from lt_of_le_of_ne (Fin.le_last l) hl)
      let m : Fin H := ⟨l.val,hlH⟩
      obtain ⟨U,hU,hm⟩ := probe_mat_reads p hi C m true (hC _ had)
      refine ⟨U,hU,hm.congr ?_⟩
      intro s n hn z i
      have hnext : nextLayer.val = l.val+1 := min_eq_left (Nat.succ_le_of_lt hlH)
      have hrev : H-l.val = (H-(l.val+1))+1 := by omega
      have hlt : H-(l.val+1) < H := by omega
      have hidx : (⟨H-1-(H-(l.val+1)), by omega⟩ : Fin H) = m := Fin.ext (by dsimp [m]; omega)
      simp only [D, if_neg hl, if_true, hnext, hrev, upstream, dif_pos hlt, Ops.linearT_apply,
        mul_one, Finset.mul_sum, hidx, show H-(H-(l.val+1)) = l.val+1 by omega]
      exact Finset.sum_congr rfl fun j _ => by simp only [sensitivity]; ring
  let test (w : Rows 3) := F ![w 0,w 1,w 2 / η^e,(w 2-w 0) / η^e]
  have htest : Blocks.PLx test := by
    apply Blocks.PLx.comp_pl hF (s := fun j (w : Rows 3) =>
      (![w 0,w 1,w 2 / η^e,(w 2-w 0) / η^e] : Rows 4) j)
    intro j
    fin_cases j
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.coord 1
    · change Blocks.PLx fun w : Rows 3 => w 2 / η^e
      simpa only [div_eq_mul_inv] using (Blocks.PLx.coord (2 : Fin 3)).mul_const (η^e)⁻¹
    · change Blocks.PLx fun w : Rows 3 => (w 2 - w 0) / η^e
      simpa only [div_eq_mul_inv] using
        ((Blocks.PLx.coord (2 : Fin 3)).sub (Blocks.PLx.coord 0)).mul_const (η^e)⁻¹
  let x₀ : ProbeField H d := fun _ _ z i => E.φ (preact E.φ E.data (initial p z) l.val a i)
  have hx := probe_reads_map (A := U) (X := ![x₀,D,Y]) (fun j => by
    fin_cases j
    · exact hU _ (hC _ hx₀)
    · exact hD
    · exact hU _ hy) htest
  obtain ⟨R,_,hR⟩ := probe_emit U hx .register
  refine ⟨R,fun n hn z => ?_⟩
  change (∑ i, R.P.rows R.K (R.inputs η n 0) z i R.coord) / n = _
  apply congrArg (fun v : ℝ => v / n)
  apply Finset.sum_congr rfl
  intro i _
  exact (hR η n hn z i).trans rfl

/-- Project the transported feature increment onto the reused matrix's reverse operand. -/
private def probeTransposeSlope (a : Fin B) (j : Fin H) (τ η : ℝ) : Observable H d := fun n z =>
  let W := initial p z
  let dx (b : Fin n) := E.feature true j.castSucc (E.weights p (singleProbe a η) 1 z) b a -
    E.feature true j.castSucc W b a
  let D (i : Fin n) := (n : ℝ)^p.outInit * sensitivity E.φ E.data W (j.val+1) a i
  τ * ((∑ i, D i * ∑ b, W (.middle j i b) * dx b) / n) / E.frozenBackEnergy p a (j.val+1) n z

/-- Matrix adjunction identifies the projected slope at finite width and in both successive limits. -/
private theorem probe_transpose_moment (hi : p.InitStable) (a : Fin B) (j : Fin H) (τ : ℝ)
    {s c : ℝ} (hm : ProbeMoment (E.probeLayerPair p a j.castSucc true id) s c)
    (henergy : 0 < ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m) :
    ProbeMoment (E.probeTransposeSlope p a j τ) s
      (τ*c / ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m) := by
  let energy := ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m
  have he (η : ℝ) (n : ℕ) (z : Draw H d n) :
      E.probeTransposeSlope p a j τ η n z =
        τ * E.probeLayerPair p a j.castSucc true id η n z / E.frozenBackEnergy p a (j.val+1) n z := by
    let W := initial p z
    have hj := j.isLt
    have hr : H-j.val = (H-(j.val+1))+1 := by omega
    have hu : H-(j.val+1) < H := by omega
    have hidx : (⟨H-1-(H-(j.val+1)), by omega⟩ : Fin H) = j := by
      apply Fin.ext
      change H-1-(H-(j.val+1)) = j.val
      omega
    have hback (b : Fin n) : upstream E.φ E.data W (H-j.val) a b =
        ∑ i, sensitivity E.φ E.data W (j.val+1) a i * W (.middle j i b) := by
      rw [hr, upstream, dif_pos hu, Ops.linearT_apply, mul_one]
      simp only [hidx, show H-(H-(j.val+1)) = j.val+1 by omega, sensitivity]
    have adj (v : Rows n) :
        (∑ i, ((n : ℝ)^p.outInit * sensitivity E.φ E.data W (j.val+1) a i) *
          ∑ b, W (.middle j i b) * v b) =
        ∑ b, ((n : ℝ)^p.outInit * upstream E.φ E.data W (H-j.val) a b) * v b := by
      simp only [hback, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun i _ => by ring
    simp only [probeTransposeSlope, probeLayerPair, Fin.castSucc_ne_last, if_false, if_true,
      Fin.val_castSucc]
    rw [adj]
  obtain ⟨m, hw, hc⟩ := hm
  refine ⟨fun η => τ*m η / energy, fun η hη => ?_, ?_⟩
  · filter_upwards [tends_of_vanishes_sub (hw η hη),
      E.initial_sensitivity_moment p hi a (j.val+1) j.isLt] with z hz hD
    change Tendsto (fun n => E.frozenBackEnergy p a (j.val+1) n (z n)) atTop (𝓝 energy) at hD
    have ht := ((hz.const_mul τ).div hD henergy.ne').sub_const (τ*m η / energy)
    simpa only [he, sub_self, Pi.div_apply] using ht
  · apply ((hc.const_mul τ).div_const energy).congr'
    exact Eventually.of_forall fun η => by ring

/-- Choose a sign for the upstream coordinate while holding the forward coordinates fixed. -/
private def probeFold (v : Bool) (w : Rows 3) : Rows 3 :=
  let reflected := Programs.flipA {(2 : Fin 3)} w
  if 0 ≤ w 2 then (if v then w else reflected) else (if v then reflected else w)

/-- The last coordinate is the signed magnitude of the original upstream normal. -/
private theorem probeFold_coords (v : Bool) (w : Rows 3) :
    probeFold v w = ![w 0, w 1, (if v then 1 else -1) * |w 2|] := by
  by_cases h : 0 ≤ w 2
  · cases v <;> funext j <;> fin_cases j <;> simp [probeFold, Programs.flipA, h, abs_of_nonneg h]
  · cases v <;> funext j <;> fin_cases j <;> simp [probeFold, Programs.flipA, h, abs_of_neg (lt_of_not_ge h)]

/-- Folding the upstream normal preserves the polynomial bound of an entire rate path. -/
private def ProbeKetPath.fold (T : ProbeKetPath) (v : Bool) : ProbeKetPath := by
  have hs : MeasurableSet {w : Rows 3 | 0 ≤ w 2} :=
    measurableSet_le measurable_const (measurable_pi_apply _)
  have hr := (Programs.flipA_measurePreserving {(2 : Fin 3)}).measurable
  have hm : Measurable (probeFold v) := by
    cases v
    · exact hr.ite hs measurable_id
    · exact measurable_id.ite hs hr
  have hb (w : Rows 3) : ‖probeFold v w‖ ≤ ‖w‖ := by
    have h : ‖Programs.flipA {(2 : Fin 3)} w‖ ≤ ‖w‖ := by
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2
      intro j
      by_cases hj : j = 2 <;> simpa [Programs.flipA, hj] using norm_le_pi_norm w j
    cases v <;> by_cases hw : 0 ≤ w 2 <;> simp [probeFold, hw, h]
  refine { row := fun η w => T.row η (probeFold v w)
           limit := fun w => T.limit (probeFold v w)
           measurable := fun η hη => (T.measurable η hη).comp hm
           measurableLimit := T.measurableLimit.comp hm
           tends := fun w => T.tends (probeFold v w)
           growth := ?_ }
  obtain ⟨C,k,hC,hT⟩ := T.growth
  exact ⟨C,k,hC,fun η hη w => (hT η hη _).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hb w)) k) hC)⟩

/-- Reflection expresses each integrable Gaussian test as the mean over its two folded halves. -/
private theorem probe_fold_integral {f : Rows 3 → ℝ} (hf : Integrable f (Programs.stdPi 3)) :
    (∫ w, f w ∂Programs.stdPi 3) =
      ((∫ w, f (probeFold true w) ∂Programs.stdPi 3) +
       (∫ w, f (probeFold false w) ∂Programs.stdPi 3)) / 2 := by
  let r := Programs.flipA {(2 : Fin 3)}
  have hr : MeasurePreserving r (Programs.stdPi 3) (Programs.stdPi 3) :=
    Programs.flipA_measurePreserving _
  have hi : Integrable f ((Programs.stdPi 3).map r) := by rwa [hr.map_eq]
  have hir : Integrable (fun w => f (r w)) (Programs.stdPi 3) :=
    (integrable_map_measure hi.aestronglyMeasurable hr.measurable.aemeasurable).1 hi
  have he : (∫ w, f (r w) ∂Programs.stdPi 3) = ∫ w, f w ∂Programs.stdPi 3 := by
    rw [← integral_map hr.measurable.aemeasurable hi.aestronglyMeasurable, hr.map_eq]
  have hs : MeasurableSet {w : Rows 3 | 0 ≤ w 2} :=
    measurableSet_le measurable_const (measurable_pi_apply _)
  have halves (v : Bool) : Integrable (fun w => f (probeFold v w)) (Programs.stdPi 3) := by
    cases v
    · refine (Integrable.piecewise hs hir.integrableOn hf.integrableOn).congr
        (Eventually.of_forall fun w => ?_)
      by_cases h : 0 ≤ w 2 <;> simp [probeFold, Set.piecewise, h, r]
    · refine (Integrable.piecewise hs hf.integrableOn hir.integrableOn).congr
        (Eventually.of_forall fun w => ?_)
      by_cases h : 0 ≤ w 2 <;> simp [probeFold, Set.piecewise, h, r]
  have add (w : Rows 3) : f (probeFold true w) + f (probeFold false w) = f w + f (r w) := by
    by_cases h : 0 ≤ w 2 <;> simp [probeFold, h, r, add_comm]
  have h := congrArg (fun g : Rows 3 → ℝ => ∫ w, g w ∂Programs.stdPi 3) (funext add)
  change (∫ w, f (probeFold true w) + f (probeFold false w) ∂Programs.stdPi 3) =
    ∫ w, f w + f (r w) ∂Programs.stdPi 3 at h
  rw [integral_add (halves true) (halves false), integral_add hf hir, he] at h
  linarith

open private normal_of_rows from TensorEngine.Proofs.TP4bLimits.NT.Limit

open scoped MatrixOrder in
/-- Two input preactivations need at most two normals, even for collinear data. -/
private theorem probe_input_forward_pair (a b : Fin B) :
    ∃ C : Matrix (Fin 2) (Fin 2) ℝ,
      (b = a → ∀ w, C.mulVec w = fun _ => E.initDeviation a 0 * w 0) ∧
      MeasurePreserving C.mulVec (Programs.stdPi 2)
        ((NT.preLaw 0 E.φ E.data 1 0).map (fun x => ![x (0,a), x (0,b)])) := by
  classical
  let X : Matrix (NT.Site 0 B) (Fin d) ℝ := fun s j => E.data s.2 j
  let A : Matrix (Fin 2) (Fin d) ℝ := ![E.data a, E.data b]
  let σ := E.initDeviation a 0
  let C : Matrix (Fin 2) (Fin 2) ℝ :=
    if b = a then fun _ => ![σ,0] else CFC.sqrt (A * A.transpose)
  have gram : A * A.transpose = C * C.transpose := by
    by_cases h : b = a
    · subst b
      have hs : σ ^ 2 = ∑ i, E.data a i ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      fin_cases i <;> fin_cases j <;>
        simpa [A, C, Fin.sum_univ_two, pow_two] using hs.symm
    · have hC : C = CFC.sqrt (A * A.transpose) := if_neg h
      rw [hC]
      exact (CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)).symm
  let pick (x : NT.SiteValues 0 B) : Rows 2 := ![x (0,a), x (0,b)]
  have hp : Measurable pick := by
    apply measurable_pi_iff.2
    intro j
    fin_cases j <;> exact measurable_pi_apply _
  have hx : MeasurePreserving X.mulVec (Programs.stdPi d) (NT.preLaw 0 E.φ E.data 1 0) := by
    have hg : X * X.transpose = NT.decayCov 1 (fun i j : NT.Site 0 B =>
      ∑ t, E.data i.2 t * E.data j.2 t) := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [X, NT.decayCov]
    simpa only [NT.preLaw, hg] using normal_of_rows X
  have hproj : pick ∘ X.mulVec = A.mulVec := by
    funext w j
    fin_cases j <;> rfl
  refine ⟨C, fun h w => ?_, ⟨Blocks.measurable_mulVec _, ?_⟩⟩
  · funext j
    simp [C, σ, h, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · change _ = (NT.preLaw 0 E.φ E.data 1 0).map pick
    rw [← hx.map_eq, Measure.map_map hp hx.measurable, hproj]
    exact (Blocks.map_rows_eq A C gram).symm

/-- At the input the independent upstream normal carries exactly the slopes of the later layers. -/
private theorem probe_input_reverse_marginal (a : Fin B) :
    (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last H)))).map
        (fun y => y (0,a)) = (gaussianReal 0 1).map
          (fun u => Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j) * u) := by
  cases H with
  | zero =>
    let X : Matrix (NT.Site 0 B) (Fin 1) ℝ := fun _ _ => 1
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last 0)) = X * X.transpose := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [fieldCov, NT.decayCov, X]
    rw [he, probe_normal_coord (Blocks.posSemidef_mul_transpose X)]
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    simp [X, Finset.Icc_eq_empty_of_lt (Nat.zero_lt_succ 0)]
  | succ h =>
    let K := NT.second (NT.backLaw (h+1) 0 E.φ E.data 1 h)
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last (h+1))) = K := by
      ext i j
      simp [fieldCov, K, NT.decayCov]
    have hv : K (0,a) (0,a) = ∏ j ∈ Finset.Icc 1 (h+1), E.slopeEnergy a j := by
      simpa only [K, NT.second, Nat.succ_sub_one, pow_two] using
        E.backLaw_probe_second a 1 (Nat.succ_le_succ (Nat.zero_le h))
    rw [he, probe_normal_coord (E.initial_back_psd a h (Nat.le_succ h))]
    exact congrArg (fun t => (gaussianReal 0 1).map (fun y => Real.sqrt t * y)) hv

/-- Project the joint BP limit onto the two input columns and the ungated upstream coordinate. -/
private theorem probe_input_triple (hi : p.InitStable) (a b : Fin B) :
    let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
    ∃ C : Matrix (Fin 2) (Fin 2) ℝ,
      (b = a → ∀ w, C.mulVec w = fun _ => E.initDeviation a 0 * w 0) ∧
      ∀ F : Rows 3 → ℝ, Blocks.PLx F → ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
        (∑ i, F ![preact E.φ E.data (initial p (z n)) 0 a i,
          preact E.φ E.data (initial p (z n)) 0 b i,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) H a i]) / n) atTop
        (𝓝 (∫ w, F (Fin.snoc (C.mulVec (fun j => w j.castSucc)) (τ*w (Fin.last 2))) ∂Programs.stdPi 3)) := by
  classical
  dsimp only
  let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
  obtain ⟨C,hC,hfor⟩ := E.probe_input_forward_pair a b
  refine ⟨C,hC,fun F hF => ?_⟩
  let i₀ : NT.Site 0 B := (0,a)
  let pick (x : NT.SiteValues 0 B) : Rows 2 := ![x (0,a),x (0,b)]
  have hp : Measurable pick := by
    apply measurable_pi_iff.2
    intro j
    fin_cases j <;> exact measurable_pi_apply _
  let μ := NT.preLaw 0 E.φ E.data 1 0
  let ν := NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last H)))
  have hrev : MeasurePreserving (fun v : ℝ => τ*v) (gaussianReal 0 1) (ν.map (fun y => y i₀)) :=
    ⟨measurable_const_mul _, (E.probe_input_reverse_marginal a).symm⟩
  haveI : IsFiniteMeasure μ := (multivariateGaussian 0 _).isFiniteMeasure_map WithLp.ofLp
  haveI : IsFiniteMeasure ν := (multivariateGaussian 0 _).isFiniteMeasure_map WithLp.ofLp
  have hP := ((hp.measurePreserving μ).prod ((measurable_pi_apply i₀).measurePreserving ν)).comp
    (fieldGaussian_pair (T := 0) E.φ E.data 1 (0 : Fin (H+1)) (Fin.last H))
  have hG := hfor.prod hrev
  let f (xy : Rows 2 × ℝ) := F (Fin.snoc xy.1 xy.2)
  obtain ⟨L,m,hpl⟩ := hF
  have hf : Measurable f := by
    apply hpl.continuous.measurable.comp
    apply measurable_pi_iff.2
    intro j
    refine Fin.lastCases ?_ (fun k => ?_) j
    · simpa only [Fin.snoc_last] using (measurable_snd : Measurable (Prod.snd : Rows 2 × ℝ → ℝ))
    · simp only [Fin.snoc_castSucc]
      exact (measurable_pi_apply k).comp (measurable_fst : Measurable (Prod.fst : Rows 2 × ℝ → Rows 2))
  let q := Fintype.card (BPIndex H B)
  let input (w : Rows q) := (pick (fieldGaussian (T := 0) E.φ E.data 1 (.inl (0 : Fin (H+1))) w),
    fieldGaussian (T := 0) E.φ E.data 1 (.inr (Fin.last H)) w i₀)
  let g (w : Rows 3) := (C.mulVec (fun j => w j.castSucc), τ*w (Fin.last 2))
  have hI : (∫ w, f (input w) ∂Programs.stdPi q) = ∫ w, f (g w) ∂Programs.stdPi 3 := by
    let S (x : Rows 2 × ℝ) : Rows 3 := Fin.snoc x.1 x.2
    have hS := Programs.measurePreserving_snocRow 2
    have hfg : Measurable (fun w => f (g w)) := hf.comp (by
      exact ((Blocks.measurable_mulVec C).comp (measurable_pi_iff.2 fun j =>
        measurable_pi_apply j.castSucc)).prodMk (by fun_prop))
    calc
      _ = ∫ x, f x ∂((Programs.stdPi q).map input) :=
        (integral_map hP.measurable.aemeasurable hf.aestronglyMeasurable).symm
      _ = ∫ x, f (C.mulVec x.1, τ*x.2) ∂(Programs.stdPi 2).prod (gaussianReal 0 1) := by
        rw [show (Programs.stdPi q).map input = _ from hP.map_eq, ← hG.map_eq]
        exact integral_map hG.measurable.aemeasurable hf.aestronglyMeasurable
      _ = ∫ x, f (g (S x)) ∂(Programs.stdPi 2).prod (gaussianReal 0 1) := by
        simp only [g, S, Fin.snoc_castSucc, Fin.snoc_last]
      _ = _ := by
        conv_rhs => rw [← hS.map_eq]
        exact (integral_map hS.measurable.aemeasurable hfg.aestronglyMeasurable).symm
  let slots : Fin 3 → BPIndex H B :=
    ![(.inl 0, (0,a)), (.inl 0, (0,b)), (.inr (Fin.last H), i₀)]
  let test (w : Rows q) := F (fun j => w (Fintype.equivFin _ (slots j)))
  have ht : Blocks.PLx test := Blocks.PLx.comp_pl (show Blocks.PLx F from ⟨L,m,hpl⟩) (fun j => Blocks.PLx.coord
    (Fintype.equivFin _ (slots j)))
  have select (v : BPIndex H B → ℝ) :
      test (fun c => v ((Fintype.equivFin _).symm c)) = F ![v (slots 0),v (slots 1),v (slots 2)] := by
    change F (fun j => v ((Fintype.equivFin _).symm (Fintype.equivFin _ (slots j)))) = _
    simp only [Equiv.symm_apply_apply]
    apply congrArg F
    funext j
    fin_cases j <;> rfl
  have hfinite {n : ℕ} (z : Draw H d n) (i : Fin n) :
      test (fun c => E.initialField p ((Fintype.equivFin _).symm c) z i) =
        F ![preact E.φ E.data (initial p z) 0 a i, preact E.φ E.data (initial p z) 0 b i,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) H a i] :=
    select (fun j => E.initialField p j z i)
  have hre (w : Rows q) :
      test (fun c => E.initialGaussian ((Fintype.equivFin _).symm c) w) = f (input w) := by
    refine (select (fun j => E.initialGaussian j w)).trans ?_
    apply congrArg F
    funext j
    fin_cases j <;> rfl
  filter_upwards [E.initial_field_ae p hi (singleProbe a 0) test ht] with z hz
  rw [← hI]
  convert hz using 3 with n
  · exact Finset.sum_congr rfl fun i _ => (hfinite (z n) i).symm
  · funext w
    exact (hre w).symm

/-- A joint PL row in the inverse rate extends to zero with a common Gaussian polynomial bound. -/
private def probeInversePath (V : Rows 4 → Rows 4) (hV : ∀ j, Blocks.PLx (fun x => V x j)) :
    ProbeKetPath := by
  classical
  have hc : Continuous V := by
    apply continuous_pi
    intro j
    obtain ⟨_,_,h⟩ := hV j
    exact h.continuous
  have hm (t : ℝ) : Measurable (fun w : Rows 3 => (Fin.cons t w : Rows 4)) := by
    apply measurable_pi_iff.2
    exact Fin.cases measurable_const (fun j => measurable_pi_apply j)
  refine { row := fun η w => V (Fin.cons η⁻¹ w)
           limit := fun w => V (Fin.cons 0 w)
           measurable := fun η _ => hc.measurable.comp (hm η⁻¹)
           measurableLimit := hc.measurable.comp (hm 0)
           tends := ?_
           growth := ?_ }
  · intro w
    have ht : Tendsto (fun η : ℝ => (Fin.cons η⁻¹ w : Rows 4)) atTop (𝓝 (Fin.cons 0 w : Rows 4)) := by
      refine tendsto_pi_nhds.2 fun j => ?_
      refine Fin.cases ?_ (fun k => ?_) j
      · simpa only [Fin.cons_zero] using tendsto_inv_atTop_zero
      · simpa only [Fin.cons_succ] using tendsto_const_nhds
    exact (hc.tendsto _).comp ht
  · have hnorm : Blocks.PLx (fun x : Rows 4 => 1+‖x‖) :=
      ⟨1,0,by simpa using Limits.pseudoLipschitz_one_add_norm_pow (k := 4) 0⟩
    obtain ⟨L,m,h⟩ := Blocks.PLx.comp_pl hnorm hV
    let C := |1+‖V 0‖|+|L|
    have hC : 0 ≤ C := add_nonneg (abs_nonneg _) (abs_nonneg _)
    refine ⟨C * 2^(m+1),m+1,by positivity,fun η hη w => ?_⟩
    have ht : |η⁻¹| ≤ 1 := by
      rw [abs_of_nonneg (inv_nonneg.mpr (zero_le_one.trans hη)), inv_eq_one_div]
      exact (div_le_one (zero_lt_one.trans_le hη)).2 hη
    have hn : ‖(Fin.cons η⁻¹ w : Rows 4)‖ ≤ 1+‖w‖ := by
      apply (pi_norm_le_iff_of_nonneg (by positivity)).2
      refine Fin.cases ?_ (fun j => ?_)
      · exact ht.trans (by linarith [norm_nonneg w])
      · exact (norm_le_pi_norm w j).trans (by linarith)
    let x : Rows 4 := Fin.cons η⁻¹ w
    have hx : 1+‖V x‖ ≤ C*(1+‖x‖)^(m+1) := by
      simpa only [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ 1+‖V x‖ by positivity)] using h.growth x
    calc
      ‖V x‖ ≤ C*(1+‖x‖)^(m+1) := by linarith
      _ ≤ C*(2*(1+‖w‖))^(m+1) := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by dsimp [x]; linarith [norm_nonneg w]) _) hC
      _ = _ := by rw [mul_pow, mul_assoc]

/-- The input update sums the signed optimizer response over the fixed data coordinates. -/
private def probeInputSlope (a b : Fin B) (h D : ℝ) : ℝ :=
  ∑ j, -E.Q 0 0 (fun _ => -((D * deriv E.φ h) * E.data a j)) * E.data b j

/-- In inverse-rate units the two moving coordinates are affine in the input slope. -/
private def probeInputRow (a b : Fin B) (u : Rows 4) : Rows 4 :=
  let s := E.probeInputSlope a b (u 1) (u 3)
  ![E.φ (u 1), u 3, u 0 * u 2 + s, u 0 * (u 2 - E.φ (u 1)) + s]

/-- The slope register uses the same scalar optimizer at every signed data coordinate. -/
private theorem probe_input_row_pl (a b : Fin B) (j : Fin 4) :
    Blocks.PLx (fun u => E.probeInputRow a b u j) := by
  have hx := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 4))
  have hd := (Blocks.PLx.coord (3 : Fin 4)).mul
    (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 4)))
  have hs : Blocks.PLx (fun u : Rows 4 => E.probeInputSlope a b (u 1) (u 3)) := by
    apply Blocks.PLx.sum Finset.univ
    intro i _
    have hQ := Blocks.PLx.comp_pl (E.optimizer.regular 0 0)
      (fun _ : Fin 1 => (hd.mul_const (E.data a i)).const_mul (-1))
    simpa only [neg_one_mul] using (hQ.const_mul (-1)).mul_const (E.data b i)
  fin_cases j
  · exact hx
  · exact Blocks.PLx.coord 3
  · exact ((Blocks.PLx.coord (0 : Fin 4)).mul (Blocks.PLx.coord 2)).add hs
  · exact ((Blocks.PLx.coord (0 : Fin 4)).mul ((Blocks.PLx.coord 2).sub hx)).add hs

/-- The ordinary input-row Gaussian path gives every fixed-rate width reading on every column. -/
private theorem probe_input_kets (hi : p.InitStable) (hg : p.InitFaithful) (a b : Fin B)
    (hrad : p.radius 0 = 0) :
    let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
    ∃ U : ProbeKetPath,
      (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
        Integrable (fun w => F (U.row η w)) (Programs.stdPi 3) ∧
        Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b 0 false η 1 z i)) / n -
          ∫ w, F (U.row η w) ∂Programs.stdPi 3)) ∧
      (b = a → ∀ η w, U.row η w = E.probeInputRow a a
        ![η⁻¹, E.initDeviation a 0*w 0, E.initDeviation a 0*w 0, τ*w 2]) := by
  let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
  obtain ⟨C,hC,hG⟩ := E.probe_input_triple p hi a b
  let y (w : Rows 3) : Rows 3 := Fin.snoc (C.mulVec (fun j => w j.castSucc)) (τ*w (Fin.last 2))
  have hy (j : Fin 3) : Blocks.PLx (fun w => y w j) := by
    refine Fin.lastCases ?_ (fun k => ?_) j
    · simpa only [y, Fin.snoc_last] using Blocks.PLx.const_mul τ (Blocks.PLx.coord (Fin.last 2))
    · simp only [y, Fin.snoc_castSucc, Matrix.mulVec, dotProduct]
      exact Blocks.PLx.sum Finset.univ fun t _ => Blocks.PLx.const_mul _ (Blocks.PLx.coord t.castSucc)
  let input (x : Rows 4) : Rows 4 := Fin.cons (x 0) (y (fun j => x j.succ))
  have hin (j : Fin 4) : Blocks.PLx (fun x => input x j) := by
    refine Fin.cases (Blocks.PLx.coord 0) (fun k => ?_) j
    exact Blocks.PLx.comp_pl (hy k) (fun s => Blocks.PLx.coord s.succ)
  let V (x : Rows 4) := E.probeInputRow a b (input x)
  let U := probeInversePath V (fun j => Blocks.PLx.comp_pl (E.probe_input_row_pl a b j) hin)
  have hU (η : ℝ) (w : Rows 3) : U.row η w = E.probeInputRow a b (Fin.cons η⁻¹ (y w)) := rfl
  refine ⟨U,fun η hη F hF => ?_,fun hab η w => ?_⟩
  · let test (x : Rows 3) := F (E.probeInputRow a b (Fin.cons η⁻¹ x))
    have hcons (j : Fin 4) : Blocks.PLx (fun x : Rows 3 => (Fin.cons η⁻¹ x : Rows 4) j) := by
      refine Fin.cases ?_ (fun k => ?_) j
      · simpa only [Fin.cons_zero] using Blocks.PLx.const η⁻¹
      · simpa only [Fin.cons_succ] using Blocks.PLx.coord k
    have ht : Blocks.PLx test := Blocks.PLx.comp_pl hF fun j =>
      Blocks.PLx.comp_pl (E.probe_input_row_pl a b j) hcons
    have hpl : Blocks.PLx (fun w => F (U.row η w)) := Blocks.PLx.comp_pl ht hy
    obtain ⟨_,_,h⟩ := hpl
    refine ⟨(Rate.memLp_four_of_pl h).integrable (by norm_num), ?_⟩
    filter_upwards [hG test ht] with z hz
    let I := ∫ w, test (y w) ∂Programs.stdPi 3
    change Tendsto _ atTop (𝓝 I) at hz
    have centered := hz.sub_const I
    rw [sub_self] at centered
    apply centered.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    apply congrArg (fun r : ℝ => r / n - ∫ w, test (y w) ∂Programs.stdPi 3)
    apply Finset.sum_congr rfl
    intro i _
    let W := initial p (z n)
    let D := (n : ℝ)^p.outInit * upstream E.φ E.data W H a i
    let u := preact E.φ E.data W 0 a i
    let v := preact E.φ E.data W 0 b i
    have hD : (if (0 : Fin (H+1)) = Fin.last H then (z n).1 i (Fin.last d) else D) = D := by
      split
      · rename_i eq
        have he : H = 0 := by simpa using (congrArg Fin.val eq).symm
        subst H
        change _ = (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * _)
        rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr hn), add_neg_cancel, Real.rpow_zero, one_mul]
        rfl
      · rfl
    have hd : (n : ℝ)^p.outInit * sensitivity E.φ E.data W 0 a i = D * deriv E.φ u := by
      simp only [D, u, sensitivity, Nat.sub_zero, mul_assoc]
    have hstep := E.probe_input_step p hg a b η (z n) i
    rw [hrad, neg_zero, Real.rpow_zero, mul_one] at hstep
    change _ - v = η * ∑ j, -E.Q 0 0 (fun _ =>
      -(((n : ℝ)^p.outInit * sensitivity E.φ E.data W 0 a i) * E.data a j)) * E.data b j at hstep
    rw [hd] at hstep
    change _ - v = η*E.probeInputSlope a b u D at hstep
    have he : preact E.φ E.data (E.weights p (singleProbe a η) 1 (z n)) 0 b i =
        v + η*E.probeInputSlope a b u D := by linarith only [hstep]
    apply congrArg F
    change E.probeInputRow a b ![η⁻¹,u,v,D] = E.probeColumnSample p a b 0 false η 1 (z n) i
    simp only [probeColumnSample, feature, if_true, Bool.false_eq_true, if_false,
      Fin.val_zero, Nat.sub_zero, hD, he, Real.rpow_one]
    let s := E.probeInputSlope a b u D
    funext j
    fin_cases j
    · rfl
    · exact hD.symm
    · change η⁻¹*v+s = (v+η*s)/η
      field_simp [hη.ne'] <;> ring
    · change η⁻¹*(v-E.φ u)+s = (v+η*s-E.φ u)/η
      field_simp [hη.ne'] <;> ring
  · have hyw : y w = ![E.initDeviation a 0*w 0, E.initDeviation a 0*w 0, τ*w 2] := by
      dsimp only [y]
      rw [hC hab]
      funext j
      fin_cases j <;> rfl
    calc
      U.row η w = E.probeInputRow a b (Fin.cons η⁻¹ (y w)) := hU η w
      _ = _ := by rw [hyw, hab] <;> rfl

/-- The old selected operand and the rate-normalized new operand of the same square matrix. -/
private def probeOperandPair (a b : Fin B) (k : Fin H) (η e : ℝ) {n : ℕ}
    (z : Draw H d n) (i : Fin n) : Rows 2 :=
  ![E.feature true k.castSucc (initial p z) i a,
    E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b / η^e]

/-- Both operands are read on the same column index before applying the square matrix. -/
private theorem probe_operand_width (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) (F : Rows 2 → ℝ) (hF : Blocks.PLx F) :
    ∃ m : ℝ, ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
      (∑ i, F (E.probeOperandPair p a b k η e (z n) i)) / n) atTop (𝓝 m) := by
  let test (w : Rows 4) := F ![w 0, E.φ (w 2) / η^e]
  have hφ := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (2 : Fin 4))
  have ht : Blocks.PLx test := by
    apply Blocks.PLx.comp_pl hF (s := fun j (w : Rows 4) => (![w 0, E.φ (w 2) / η^e] : Rows 2) j)
    intro j
    fin_cases j
    · exact Blocks.PLx.coord 0
    · simpa only [div_eq_mul_inv] using hφ.mul_const (η^e)⁻¹
  obtain ⟨A,hA⟩ := E.probe_column_pre_readout p hi hg hb a b k.castSucc η 0 test ht
  refine ⟨A.P.encoded.ketAvg (fun w => w A.coord) (A.center η), ?_⟩
  filter_upwards [probeEval_ae A η] with z hz
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  rw [hA n hn (z n)]
  simp [test, probeColumnSample, probeOperandPair, feature]

/-- The incoming empirical Gram has deterministic entries and a nonnegative Schur complement. -/
private theorem probe_operand_gram (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) :
    let P := fun n (z : Draw H d n) => E.probeOperandPair p a b k η e z
    let σ := E.initDeviation a (k.val+1)
    ∃ t v : ℝ, t^2 ≤ σ^2 * v ∧ ∀ᵐ z ∂widthLaw H d,
      Tendsto (fun n => (∑ i, P n (z n) i 0 * P n (z n) i 1) / n) atTop (𝓝 t) ∧
      Tendsto (fun n => (∑ i, (P n (z n) i 1)^2) / n) atTop (𝓝 v) := by
  let P := fun n (z : Draw H d n) => E.probeOperandPair p a b k η e z
  let σ := E.initDeviation a (k.val+1)
  obtain ⟨t,ht⟩ := E.probe_operand_width p hi hg hb a b k η e (fun w => w 0 * w 1)
    ((Blocks.PLx.coord 0).mul (Blocks.PLx.coord 1))
  have hsq : Blocks.PLx (fun w : Rows 2 => (w 1)^2) := by
    simpa only [pow_two] using (Blocks.PLx.coord (1 : Fin 2)).mul (Blocks.PLx.coord 1)
  obtain ⟨v,hv⟩ := E.probe_operand_width p hi hg hb a b k η e _ hsq
  have hx : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => (∑ i, (P n (z n) i 0)^2) / n)
      atTop (𝓝 (σ^2)) := by
    have he : σ^2 = ∫ u, E.φ (E.initDeviation a k.val * u)^2 ∂gaussianReal 0 1 :=
      Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)
    rw [he]
    apply E.init_column_ae p hi a k.val k.isLt.le (G := fun x => E.φ x ^ 2)
    simpa only [pow_two] using E.activation.pl.mul E.activation.pl
  obtain ⟨z,htz,hvz,hxz⟩ := (ht.and (hv.and hx)).exists
  refine ⟨t,v,?_,ht.and hv⟩
  apply le_of_tendsto_of_tendsto (htz.pow 2) (hxz.mul hvz)
  apply Eventually.of_forall
  intro n
  let x (i : Fin n) := P n (z n) i 0
  let y (i : Fin n) := P n (z n) i 1
  change ((∑ i, x i * y i) / n)^2 ≤ ((∑ i, (x i)^2) / n) * ((∑ i, (y i)^2) / n)
  rw [div_pow, div_mul_div_comm, ← pow_two (n : ℝ)]
  exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y) (sq_nonneg _)

/-- Orthogonalize the transported hat against the initial forward hat, retaining singular residuals. -/
private theorem probe_hat_factor {m : ℕ} (A : Matrix (Fin 3) (Fin m) ℝ)
    {σ τ : ℝ} (hσ : 0 < σ)
    (h₀ : (A * A.transpose) 0 0 = σ^2) (h₂ : (A * A.transpose) 2 2 = τ^2)
    (h₀₂ : (A * A.transpose) 0 2 = 0) (h₁₂ : (A * A.transpose) 1 2 = 0) :
    let b := (A * A.transpose) 0 1 / σ
    let c := Real.sqrt ((A * A.transpose) 1 1 - b^2)
    b^2 + c^2 = (A * A.transpose) 1 1 ∧
      MeasurePreserving (fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2])
        (Programs.stdPi 3) ((Programs.stdPi m).map A.mulVec) := by
  let K := A * A.transpose
  let b := K 0 1 / σ
  let c := Real.sqrt (K 1 1 - b^2)
  have symm (i j : Fin 3) : K i j = K j i := by
    change (∑ k, A i k * A j k) = ∑ k, A j k * A i k
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  have hcs : (K 0 1)^2 ≤ K 0 0 * K 1 1 := by
    simpa only [K, Matrix.mul_apply, Matrix.transpose_apply, pow_two] using
      (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A 0) (A 1))
  have hb : b * σ = K 0 1 := div_mul_cancel₀ _ hσ.ne'
  have hv : b^2 ≤ K 1 1 := by
    change (K 0 1 / σ)^2 ≤ K 1 1
    rw [div_pow]
    apply (div_le_iff₀ (sq_pos_of_pos hσ)).2
    calc (K 0 1)^2 ≤ K 0 0 * K 1 1 := hcs
         _ = K 1 1 * σ^2 := by rw [show K 0 0 = σ^2 from h₀, mul_comm]
  have hc : c^2 = K 1 1 - b^2 := Real.sq_sqrt (sub_nonneg.mpr hv)
  have hsum : b^2 + c^2 = K 1 1 := by linarith only [hc]
  let C : Matrix (Fin 3) (Fin 3) ℝ := ![![σ,0,0], ![b,c,0], ![0,0,τ]]
  have gram : A * A.transpose = C * C.transpose := by
    change K = C * C.transpose
    have h₁₀ := (symm 1 0).trans hb.symm
    have h₂₀ := (symm 2 0).trans h₀₂
    have h₂₁ := (symm 2 1).trans h₁₂
    ext i j
    fin_cases i <;> fin_cases j
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using (show K 0 0 = σ^2 from h₀)
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using hb.symm
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using (show K 0 2 = 0 from h₀₂)
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using h₁₀
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using hsum.symm
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using (show K 1 2 = 0 from h₁₂)
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using h₂₀
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using h₂₁
    · simpa [C, Matrix.mul_apply, Fin.sum_univ_three, pow_two, mul_comm] using (show K 2 2 = τ^2 from h₂)
  have hC : C.mulVec = fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2] := by
    funext w j
    fin_cases j <;> simp [C, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  refine ⟨hsum, ?_⟩
  change MeasurePreserving (fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2]) _ _
  rw [← hC]
  exact ⟨Blocks.measurable_mulVec C, (Blocks.map_rows_eq A C gram).symm⟩

/-- An inactive square matrix transports the preceding postactivation power. -/
private theorem probe_inactive_power {δ : ℝ} (hδ : δ ≠ 0) (k : Fin H)
    (hn : p.radius k.succ.castSucc ≠ 0) :
    probePower p δ k.succ / δ = probePower p δ k.castSucc := by
  apply (div_eq_iff hδ).2
  unfold probePower
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : i ≤ k.castSucc
  · have hiv : i.val ≤ k.val := hi
    have hle : i ≤ k.succ := show i.val ≤ k.val+1 by omega
    by_cases hr : p.radius i.castSucc = 0
    · have he : k.succ.val+1-i.val = (k.castSucc.val+1-i.val)+1 := by
        change k.val+1+1-i.val = (k.val+1-i.val)+1
        omega
      rw [if_pos ⟨hle,hr⟩, if_pos ⟨hi,hr⟩, he, pow_succ]
    · rw [if_neg (fun h => hr h.2), if_neg (fun h => hr h.2), zero_mul]
  · have hleft : ¬ (i ≤ k.succ ∧ p.radius i.castSucc = 0) := by
      rintro ⟨hle,hr⟩
      have hlt : k.val < i.val := lt_of_not_ge hi
      have hut : i.val ≤ k.val+1 := hle
      have he : i = k.succ := Fin.ext (show i.val = k.val+1 by omega)
      exact hn (he ▸ hr)
    rw [if_neg hleft, if_neg (fun h => hi h.1), zero_mul]

/-- Averaging a PL kernel along an incoming path preserves a polynomial bound uniform in the rate. -/
private theorem probe_outer_path (T : ProbeKetPath) {r : ℕ} (F : Rows (r+4) → ℝ)
    (hF : Blocks.PLx F) (hT : ∀ η, 0 < η → Programs.Outer.CoordPL (T.row η)) :
    let avg (W : Rows 3 → Rows 4) (u : Rows r) := ∫ w, F (Fin.append u (W w)) ∂Programs.stdPi 3
    (∀ η, 0 < η → Blocks.PLx (avg (T.row η))) ∧ Measurable (avg T.limit) ∧
      (∀ u, Tendsto (fun η => avg (T.row η) u) atTop (𝓝 (avg T.limit u))) ∧
      ∃ C : ℝ, ∃ p : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ u, |avg (T.row η) u| ≤ C*(1+‖u‖)^p := by
  let pack : Rows r × Rows 4 →+ Rows (r+4) :=
    { toFun := fun x => Fin.append x.1 x.2
      map_zero' := by
        funext j
        refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
          simp only [Fin.append_left, Fin.append_right, Prod.fst_zero, Prod.snd_zero, Pi.zero_apply]
      map_add' := fun x y => Programs.Univ.append_add x.1 y.1 x.2 y.2 }
  obtain ⟨L,p,hpl⟩ := hF
  have hF' : Limits.PLn F L p := hpl
  have hprod := hF'.comp_hom pack (fun x => Programs.Univ.norm_append_le x.1 x.2)
  refine ⟨fun η hη => ?_, ?_, fun u => ?_, ?_⟩
  · have h := hT η hη
    exact ⟨_,_,hprod.integral h.continuous.measurable.aestronglyMeasurable (h.integrable_pow (p+1))⟩
  · have hm : Measurable (fun x : Rows r × Rows 3 => F (pack (x.1,T.limit x.2))) :=
      hprod.continuous.measurable.comp (measurable_fst.prodMk (T.measurableLimit.comp measurable_snd))
    exact (hm.stronglyMeasurable.integral_prod_right' (ν := Programs.stdPi 3)).measurable
  · have hu : Blocks.PLx (fun v : Rows 4 => F (Fin.append u v)) := by
      apply Blocks.PLx.comp_pl (show Blocks.PLx F from ⟨L,p,hpl⟩)
        (s := fun j (v : Rows 4) => Fin.append u v j)
      intro j
      refine Fin.addCases (fun i => ?_) (fun i => ?_) j
      · simpa only [Fin.append_left] using (show Blocks.PLx (fun _ : Rows 4 => u i) from Blocks.PLx.const _)
      · simpa only [Fin.append_right] using (Blocks.PLx.coord i)
    exact (T.test_limit hu).2
  · obtain ⟨B,d,hB,hw⟩ := T.growth
    let A := (|F 0|+|L|)*(1+B)^(p+1)
    let J (w : Rows 3) := (1+‖w‖)^(d*(p+1))
    have hj : Integrable J (Programs.stdPi 3) := Programs.integrable_one_add_norm_pow_stdPi 3 _
    have hJ : 0 ≤ ∫ w, J w ∂Programs.stdPi 3 := integral_nonneg fun w => by dsimp [J]; positivity
    have hA : 0 ≤ A := by dsimp [A]; positivity
    refine ⟨A*(∫ w, J w ∂Programs.stdPi 3),p+1,mul_nonneg hA hJ,fun η hη u => ?_⟩
    have hdom (w : Rows 3) : ‖F (Fin.append u (T.row η w))‖ ≤ A*(1+‖u‖)^(p+1)*J w := by
      let v := T.row η w
      have hbase : 1 ≤ (1+‖w‖)^d := one_le_pow₀ (by linarith [norm_nonneg w])
      have hv₀ : ‖v‖ ≤ B*(1+‖w‖)^d := hw η hη w
      have hv : 1+‖v‖ ≤ (1+B)*(1+‖w‖)^d := by linarith only [hv₀, hbase]
      have hsize : 1+‖Fin.append u v‖ ≤ (1+‖u‖)*((1+B)*(1+‖w‖)^d) := by
        calc _ ≤ 1+‖(u,v)‖ := add_le_add_left (Programs.Univ.norm_append_le u v) 1
             _ ≤ (1+‖u‖)*(1+‖v‖) := Programs.Outer.one_add_norm_prod_le u v
             _ ≤ _ := mul_le_mul_of_nonneg_left hv (by positivity)
      calc
        ‖F (Fin.append u v)‖ ≤ (|F 0|+|L|)*(1+‖Fin.append u v‖)^(p+1) := hpl.growth _
        _ ≤ (|F 0|+|L|)*((1+‖u‖)*((1+B)*(1+‖w‖)^d))^(p+1) :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsize _) (by positivity)
        _ = A*(1+‖u‖)^(p+1)*J w := by simp only [A,J,mul_pow,pow_mul]; ring
    calc
      _ ≤ ∫ w, A*(1+‖u‖)^(p+1)*J w ∂Programs.stdPi 3 :=
        norm_integral_le_of_norm_le (hj.const_mul _) (ae_of_all _ hdom)
      _ = _ := by rw [integral_const_mul]; ring

/-- Lift a normalized scalar preactivation on the three normal coordinates to both column readings. -/
private theorem probe_scalar_path (R : ProbeRow) {δ q : ℝ} (he : 0 < q/δ)
    (y : ℝ → Rows 3 → ℝ) (z : Rows 3 → ℝ)
    (hy : ∀ η, 0 < η → Blocks.PLx (y η)) (hz : Measurable z)
    (ht : ∀ w, Tendsto (fun η => y η w) atTop (𝓝 (z w)))
    (hg : ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^k) :
    let x := fun w : Rows 3 => E.φ (R.σ * w 0)
    ∃ U : ProbeKetPath, (∀ η w, U.row η w =
      ![x w, R.τ*w 2, y η w, y η w - x w / η^(q/δ)]) ∧
      (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
        Integrable (fun w => F (U.row η w)) (Programs.stdPi 3)) ∧
      ((∀ v w, z (probeFold v w) = R.pre E.φ (if v then 1 else -1) w) →
        R.realizes E.φ δ q false U.fold) := by
  let x (w : Rows 3) := E.φ (R.σ * w 0)
  let D (w : Rows 3) := R.τ * w 2
  let V (η : ℝ) (w : Rows 3) : Rows 4 := ![x w, D w, y η w, y η w - x w/η^(q/δ)]
  let L (w : Rows 3) : Rows 4 := ![x w, D w, z w, z w]
  have hx : Blocks.PLx x := Blocks.PLx.comp_pl E.activation.pl
    (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 3)).const_mul R.σ)
  have hD : Blocks.PLx D := (Blocks.PLx.coord (2 : Fin 3)).const_mul R.τ
  have hV (η : ℝ) (hη : 0 < η) (i : Fin 4) : Blocks.PLx (fun w => V η w i) := by
    fin_cases i
    · exact hx
    · exact hD
    · exact hy η hη
    · change Blocks.PLx (fun w => y η w - x w/η^(q/δ))
      simpa only [div_eq_mul_inv] using (hy η hη).sub (hx.mul_const (η^(q/δ))⁻¹)
  have hlim (w : Rows 3) : Tendsto (fun η => V η w) atTop (𝓝 (L w)) := by
    have hzero : Tendsto (fun η : ℝ => x w / η^(q/δ)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop (tendsto_rpow_atTop he)
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact tendsto_const_nhds
    · exact tendsto_const_nhds
    · exact ht w
    · simpa only [sub_zero] using (ht w).sub hzero
  have hbase : Programs.Outer.CoordPL (fun w : Rows 3 => (![x w,D w] : Rows 2)) := by
    intro i
    fin_cases i
    · exact hx
    · exact hD
  obtain ⟨B,r,hB,hbaseB⟩ := hbase.growth
  obtain ⟨C,k,hC,hgrowth⟩ := hg
  let U : ProbeKetPath :=
    { row := V
      limit := L
      tends := hlim
      measurable := fun η hη => measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,h⟩ := hV η (zero_lt_one.trans_le hη) j
        exact h.continuous.measurable
      measurableLimit := measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,h₀⟩ := hx
        obtain ⟨_,_,h₁⟩ := hD
        fin_cases j
        · exact h₀.continuous.measurable
        · exact h₁.continuous.measurable
        · exact hz
        · exact hz
      growth := by
        refine ⟨B+C, max r k, add_nonneg hB hC, fun η hη w => ?_⟩
        let M := (1+‖w‖)^(max r k)
        have hw : 1 ≤ 1+‖w‖ := by linarith [norm_nonneg w]
        have hb : ‖(![x w,D w] : Rows 2)‖ ≤ B*M :=
          (hbaseB w).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (le_max_left r k)) hB)
        have h₀ : |x w| ≤ B*M := (norm_le_pi_norm (![x w,D w] : Rows 2) 0).trans hb
        have h₁ : |D w| ≤ B*M := (norm_le_pi_norm (![x w,D w] : Rows 2) 1).trans hb
        have h₂ : |y η w| ≤ C*M := (hgrowth η hη w).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (le_max_right r k)) hC)
        have hp := Real.one_le_rpow hη he.le
        have h₃ : |x w / η^(q/δ)| ≤ B*M := by
          rw [abs_div, abs_of_pos (zero_lt_one.trans_le hp)]
          exact (div_le_self (abs_nonneg _) hp).trans h₀
        have hM : 0 ≤ M := pow_nonneg (zero_le_one.trans hw) _
        change ‖V η w‖ ≤ (B+C)*M
        apply (pi_norm_le_iff_of_nonneg (mul_nonneg (add_nonneg hB hC) hM)).2
        intro i
        fin_cases i
        · exact h₀.trans (by nlinarith only [mul_nonneg hC hM])
        · exact h₁.trans (by nlinarith only [mul_nonneg hC hM])
        · exact h₂.trans (by nlinarith only [mul_nonneg hB hM])
        · change |y η w - x w/η^(q/δ)| ≤ _
          calc _ ≤ |y η w| + |x w/η^(q/δ)| := by simpa only [sub_eq_add_neg, abs_neg] using
                  abs_add_le (y η w) (-(x w/η^(q/δ)))
               _ ≤ C*M+B*M := add_le_add h₂ h₃
               _ = _ := by ring }
  refine ⟨U,fun _ _ => rfl,fun η hη F hF => ?_,fun hsel v w => ?_⟩
  · obtain ⟨_,_,h⟩ := Blocks.PLx.comp_pl hF (hV η hη)
    exact (Rate.memLp_four_of_pl h).integrable (by norm_num)
  · let w' := probeFold v w
    let Hη (η : ℝ) := y η w' * η^(q/δ)
    have hcancel (η : ℝ) (hη : 0 < η) : Hη η / η^(q/δ) = y η w' :=
      mul_div_cancel_right₀ _ (Real.rpow_pos_of_pos hη _).ne'
    refine ⟨Hη, ?_, ?_⟩
    · rw [← hsel v w]
      exact (ht w').congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hcancel η hη).symm)
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
      have hcoords := probeFold_coords v w
      have hx' : x w' = E.φ (R.σ*w 0) :=
        congrArg (fun u : Rows 3 => E.φ (R.σ*u 0)) hcoords
      have hD' : D w' = R.τ*((if v then 1 else -1)*|w 2|) :=
        congrArg (fun u : Rows 3 => R.τ*u 2) hcoords
      change (![x w', D w', y η w', y η w' - x w'/η^(q/δ)] : Rows 4) = _
      simp only [Bool.false_eq_true, if_false, sub_div, hcancel η hη, hx', hD']

/-- Matching the selected forward query suffices to replay the whole initialization pass. -/
private theorem probe_replay_forward {n : ℕ} (a : Fin B) (k : Fin H) {W V : Weights H d n}
    (hin : ∀ i j, W (.input i j) = V (.input i j))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, W (.middle j i s) = V (.middle j i s))
    (hobs : preact E.φ E.data W (k.val+1) a = preact E.φ E.data V (k.val+1) a)
    (t : ℕ) : preact E.φ E.data W t a = preact E.φ E.data V t a := by
  induction t with
  | zero => exact E.preact_congr_prefix 0 a hin (fun _ h => (Nat.not_lt_zero _ h).elim)
  | succ t ih =>
    by_cases ht : t = k.val
    · simpa only [ht] using hobs
    by_cases hH : t < H
    · let j : Fin H := ⟨t,hH⟩
      have hj : j ≠ k := fun h => ht (congrArg Fin.val h)
      simp only [preact, dif_pos hH, Ops.linear_apply, mul_one, ih, hmat j hj]
    · simp only [preact, dif_neg hH]

/-- Above the cut the reverse query is unnecessary, and below it its value suffices. -/
private theorem probe_replay_reverse {n : ℕ} (a : Fin B) (k : Fin H) {W V : Weights H d n}
    (hout : ∀ i, W (.output i) = V (.output i))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, W (.middle j i s) = V (.middle j i s))
    (hf : ∀ t, preact E.φ E.data W t a = preact E.φ E.data V t a)
    (r : ℕ) (hobs : H-k.val ≤ r → upstream E.φ E.data W (H-k.val) a =
      upstream E.φ E.data V (H-k.val) a) :
    upstream E.φ E.data W r a = upstream E.φ E.data V r a := by
  induction r with
  | zero => exact funext hout
  | succ r ih =>
    by_cases hr : r < H
    · let j : Fin H := ⟨H-1-r, by omega⟩
      by_cases hj : j = k
      · have he : H-1-r = k.val := congrArg Fin.val hj
        have h : H-k.val = r+1 := by omega
        simpa only [h] using hobs (by omega)
      have hprev := ih (fun h => hobs (Nat.le_succ_of_le h))
      simp only [upstream, dif_pos hr, Ops.linearT_apply, mul_one, hprev, hf, hmat j hj]
    · simp only [upstream, dif_neg hr]

/-- The trained operand on any column factors through the two queries made on the masked column. -/
private theorem probe_replay_operand {n : ℕ} (a b : Fin B) (k : Fin H) (η : ℝ)
    (z z' : Draw H d n)
    (hin : ∀ i j, initial p z (.input i j) = initial p z' (.input i j))
    (hout : ∀ i, initial p z (.output i) = initial p z' (.output i))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, initial p z (.middle j i s) = initial p z' (.middle j i s))
    (hf : preact E.φ E.data (initial p z) (k.val+1) a = preact E.φ E.data (initial p z') (k.val+1) a)
    (hr : upstream E.φ E.data (initial p z) (H-k.val) a = upstream E.φ E.data (initial p z') (H-k.val) a) :
    preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k.val b =
      preact E.φ E.data (E.weights p (singleProbe a η) 1 z') k.val b := by
  have hpre := E.probe_replay_forward a k hin hmat hf
  have hup (r : ℕ) := E.probe_replay_reverse a k hout hmat hpre r (fun _ => hr)
  have hs (t : ℕ) (i : Fin n) : sensitivity E.φ E.data (initial p z) t a i =
      sensitivity E.φ E.data (initial p z') t a i := by
    simp only [sensitivity, hup, hpre]
  apply E.preact_congr_prefix
  · intro i j
    simp only [E.probe_first_weight p, jacobian, hin, hs]
  · intro j hj i s
    have hne : j ≠ k := fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)
    simp only [E.probe_first_weight p, jacobian, hmat j hne, hs, hpre]

/-- Complete the two matrix queries using only their observed values. -/
private def probeQueryMatrix {n : ℕ} (u g d₀ v : Rows n) (ij : Fin n × Fin n) : ℝ :=
  g ij.1 * u ij.2 + (d₀ ij.1 / (∑ i, d₀ i ^ 2)) * Soundness.perp u v ij.2

/-- The residual of the transported operand is orthogonal to the first query direction. -/
private theorem probe_perp_orthogonal {n : ℕ} (u v : Rows n) (hu : ∑ i, u i ^ 2 = 1) :
    (∑ l, Soundness.perp u v l * u l) = 0 := by
  let c := ∑ l, u l * v l
  calc
    _ = (∑ l, u l * v l) - c * ∑ l, u l ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by
        change (v l - c * u l) * u l = u l * v l - c * u l ^ 2
        ring
    _ = 0 := by rw [hu]; dsimp only [c]; ring

/-- The completion preserves both queries even when the reverse operand vanishes. -/
private theorem probe_query_matrix_spec {n : ℕ} (u : Rows n) (hu : ∑ i, u i ^ 2 = 1)
    (A : Fin n × Fin n → ℝ) (d₀ : Rows n) :
    let g := Soundness.rowLin u A
    let v := Soundness.colLin d₀ A
    let C := probeQueryMatrix u g d₀ v
    Soundness.rowLin u C = g ∧ Soundness.colLin d₀ C = v := by
  let g := Soundness.rowLin u A
  let v := Soundness.colLin d₀ A
  let c := ∑ l, u l * v l
  let s := ∑ i, d₀ i ^ 2
  have adj : (∑ i, g i * d₀ i) = c := by
    simp only [g, v, c, Soundness.rowLin, Soundness.colLin, LinearMap.coe_mk,
      AddHom.coe_mk, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  constructor
  · funext i
    change (∑ l, probeQueryMatrix u g d₀ v (i,l) * u l) = g i
    calc
      _ = g i * (∑ l, u l ^ 2) + (d₀ i / s) * ∑ l, Soundness.perp u v l * u l := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun _ _ => by dsimp only [probeQueryMatrix, s]; ring
      _ = g i := by rw [hu, probe_perp_orthogonal u v hu]; ring
  · funext j
    change (∑ i, probeQueryMatrix u g d₀ v (i,j) * d₀ i) = v j
    by_cases hs : s = 0
    · have hd (i : Fin n) : d₀ i = 0 := by
        have h := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (d₀ i))).1 hs i
          (Finset.mem_univ i)
        exact (pow_eq_zero_iff two_ne_zero).mp h
      change _ = ∑ i, A (i,j) * d₀ i
      simp only [hd, mul_zero, Finset.sum_const_zero]
    · calc
        _ = (∑ i, g i * d₀ i) * u j + (∑ i, d₀ i ^ 2) * (Soundness.perp u v j / s) := by
          simp only [Finset.sum_mul, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun _ _ => by dsimp only [probeQueryMatrix, s]; ring
        _ = v j := by
          rw [adj]
          change c * u j + s * ((v j - c * u j) / s) = v j
          field_simp [hs] <;> ring

private abbrev ProbeRest (d n : ℕ) (k : Fin H) :=
  (Fin n → Fin (d+1) → ℝ) × (Programs.Univ.Rest H n k → ℝ)

private def probeRestLaw (d n : ℕ) (k : Fin H) : Measure (ProbeRest d n k) :=
  (Limits.weightLaw n (d+1)).prod (Programs.Univ.restLaw (gaussianReal 0 1) H n k)

private def probeJoin {n : ℕ} (k : Fin H) (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) :
    Draw H d n := (r.1, Programs.Univ.join k (fun i j => A (i,j)) r.2)

/-- Reinsert a fresh matrix while retaining every other primitive draw. -/
private theorem probe_join_law (d n : ℕ) (k : Fin H) :
    MeasurePreserving (fun x => probeJoin k x.1 x.2)
      ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n))) (primitiveLaw H (d+1) n) := by
  let u := Programs.Univ.restLaw (gaussianReal 0 1) H n k
  let b := Programs.Univ.blockLaw (gaussianReal 0 1) n
  let v := Limits.weightLaw n (d+1)
  haveI : IsProbabilityMeasure v := by dsimp [v, Limits.weightLaw]; infer_instance
  have hs := (Programs.Univ.measurePreserving_split (n := n) (gaussianReal 0 1) k).symm
    (Programs.Univ.splitEquiv k)
  have hp := hs.comp (Measure.measurePreserving_swap (μ := u) (ν := b))
  have ht := ((MeasurePreserving.id v).prod hp).comp (measurePreserving_prodAssoc v u b)
  have hc := Programs.Univ.measurePreserving_curry (n := n) (gaussianReal 0 1)
  let f (x : ProbeRest d n k × (Fin n × Fin n → ℝ)) : Draw H d n :=
    (x.1.1, (Programs.Univ.splitEquiv k).symm ((fun i j => x.2 (i,j)),x.1.2))
  have h : MeasurePreserving f ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n)))
      (primitiveLaw H (d+1) n) := ht.comp ((MeasurePreserving.id (v.prod u)).prod hc)
  have he : f = fun x => probeJoin k x.1 x.2 := funext fun _ =>
    Prod.ext rfl (Programs.Univ.splitEquiv_symm_apply k _ _)
  exact he ▸ h

/-- The two adaptive operands are measurable readings of the same masked training program. -/
private theorem probe_operands_measurable (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (a b : Fin B) (k : Fin H) (η : ℝ) {n : ℕ} (hn : 0 < n) :
    Measurable (fun z : Draw H d n => sensitivity E.φ E.data (initial p z) (k.val+1) a) ∧
      Measurable (fun z : Draw H d n => fun i =>
        E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b) := by
  obtain ⟨A,addr,_,h⟩ := E.probe_history_register p hi hg a k.val (fun l _ => hb.1 l.castSucc)
    (fun _ _ => 0) (by intro s x y hx hy; exact Blocks.PLx.const 0)
  let read (s : Clip.MuSlot H d B 1 0) (z : Draw H d n) (i : Fin n) :=
    A.P.rows A.K (A.inputs η n 0) z i (addr s)
  have hm (s : Clip.MuSlot H d B 1 0) (i : Fin n) : Measurable (fun z => read s z i) :=
    (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
      ((Programs.OuterRate.measurable_primitive_rows A.P A.K n).comp (measurable_id.prodMk measurable_const)))
  have hpos := (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn : (0 : ℝ) < n) p.outInit).ne'
  constructor
  · apply measurable_pi_iff.2
    intro i
    convert (hm (.adjoint 0 k.succ a) i).div_const ((n : ℝ)^p.outInit) using 1
    funext z
    obtain ⟨x,hx,_,_,hd,_⟩ := h η n hn z
    change _ = A.P.rows A.K (A.inputs η n 0) z i _ / _
    rw [hx, hd, mul_div_cancel_left₀ _ hpos]
  · apply measurable_pi_iff.2
    intro i
    convert hm (.feature 1 k.castSucc b) i using 1
    funext z
    obtain ⟨x,hx,_,_,_,hy⟩ := h η n hn z
    exact ((hx i _).trans (hy i k.castSucc b le_rfl)).symm

private abbrev ProbeNoise (d n : ℕ) (k : Fin H) :=
  ((ProbeRest d n k × Rows n) × Rows n) × Rows n

private def probeNoiseLaw (d n : ℕ) (k : Fin H) : Measure (ProbeNoise d n k) :=
  let ν := Programs.stdG (Fin n)
  (((probeRestLaw d n k).prod ν).prod ν).prod ν

/-- Add the observed optimizer update to the third matrix response in preactivation units. -/
private def probeSquareRow {n : ℕ} (a : Fin B) (k : Fin H) (η e : ℝ)
    (z : Draw H d n) (y raw : Rows n) (i : Fin n) : Rows 4 :=
  let W := initial p z
  let l := k.succ.castSucc
  let x := E.feature true k.succ W i a
  let D := if k.succ = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data W (H-k.succ.val) a i
  let h := (n : ℝ)^(-(p.a l+p.b l)) * raw i - η * (n : ℝ)^(-(p.a l+p.c l)) *
    ∑ j, E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) * jacobian E.φ E.data W a (.middle k i j))) * y j
  ![x,D,h,h-x/η^e]

/-- The physical square update separates into a normalized matrix response and a row average. -/
private theorem probe_square_sample {n : ℕ} (a b : Fin B) (k : Fin H) (η e : ℝ) (z : Draw H d n) :
    let y (j : Fin n) := E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j b / η^e
    E.probeSquareRow p a k η e z y (Soundness.rowLin y (fun ij => z.2 (k,ij))) =
      E.probeColumnSample p a b k.succ false η e z := by
  intro y
  let l := k.succ.castSucc
  let V := E.weights p (singleProbe a η) 1 z
  let c := (n : ℝ)^(-(p.a l+p.b l))
  let t := η * (n : ℝ)^(-(p.a l+p.c l))
  let Q (i j : Fin n) := E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) *
    jacobian E.φ E.data (initial p z) a (.middle k i j)))
  have hw (i j : Fin n) : V (.middle k i j) = c * z.2 (k,i,j) - t * Q i j :=
    E.probe_first_weight p a η z _
  funext i
  have hh : c * (∑ j, z.2 (k,i,j) * y j) - t * (∑ j, Q i j * y j) =
      preact E.φ E.data V (k.val+1) b i / η^e := by
    simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, hw, Finset.sum_div,
      Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    change c * (z.2 (k,i,j) * (E.φ (preact E.φ E.data V k.val b j) / η^e)) -
      t * (Q i j * (E.φ (preact E.φ E.data V k.val b j) / η^e)) = _
    ring
  let x := E.feature true k.succ (initial p z) i a
  let D := if k.succ = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-k.succ.val) a i
  let h := preact E.φ E.data V (k.val+1) b i
  change (![x,D,_,_] : Rows 4) = ![x,D,h/η^e,(h-x)/η^e]
  funext j
  fin_cases j
  · rfl
  · rfl
  · exact hh
  · change _ - x / η^e = (h-x)/η^e
    rw [sub_div]
    exact congrArg (fun s => s - x/η^e) hh

/-- Reading the update after conditioning is measurable in its Gaussian responses. -/
private theorem probe_square_read_measurable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} (hn : 0 < n)
    (hi : p.InitStable) (a : Fin B) (k : Fin H) (η e : ℝ) {z : Ω → Draw H d n}
    {y raw : Ω → Rows n} (hz : Measurable z) (hy : Measurable y) (hr : Measurable raw)
    (hd : Measurable (fun t => sensitivity E.φ E.data (initial p (z t)) (k.val+1) a)) :
    Measurable (fun t => E.probeSquareRow p a k η e (z t) (y t) (raw t)) := by
  let l := k.succ.castSucc
  obtain ⟨P,K,loc,hP⟩ := E.initial_field_program p hi
  let j : BPIndex H B := (.inr ⟨H-k.succ.val, by omega⟩,(0,a))
  have hup (i : Fin n) : Measurable (fun t => (n : ℝ)^p.outInit *
      upstream E.φ E.data (initial p (z t)) (H-k.succ.val) a i) := by
    have hm : Measurable (fun t => P.rows K 0 (z t) i (loc j)) :=
      (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
        ((Programs.OuterRate.measurable_primitive_rows P K n).comp (hz.prodMk measurable_const)))
    convert hm using 1
    exact funext fun t => (hP n hn (z t) i j).symm
  have hφ (s : ℕ) (i : Fin n) := E.activation.diff.continuous.measurable.comp
    ((E.measurable_initial_preact p s a i).comp hz)
  obtain ⟨_,_,hQ⟩ := E.optimizer.regular l 0
  apply measurable_pi_iff.2
  intro i
  have hj (b : Fin n) : Measurable (fun t => jacobian E.φ E.data (initial p (z t)) a (.middle k i b)) :=
    ((measurable_pi_apply i).comp hd).mul (hφ k.val b)
  have hg (b : Fin n) : Measurable (fun t => E.Q l 0 (fun _ =>
      -((n : ℝ)^(p.d l-p.a l) * jacobian E.φ E.data (initial p (z t)) a (.middle k i b)))) :=
    hQ.continuous.measurable.comp (measurable_pi_iff.2 (fun _ => ((hj b).const_mul _).neg))
  have hh := (((measurable_pi_apply i).comp hr).const_mul ((n : ℝ)^(-(p.a l+p.b l)))).sub
    ((Finset.measurable_sum Finset.univ (fun j _ => (hg j).mul ((measurable_pi_apply j).comp hy))).const_mul
      (η * (n : ℝ)^(-(p.a l+p.c l))))
  apply measurable_pi_iff.2
  intro j
  fin_cases j
  · exact hφ (k.val+1) i
  · dsimp only [probeSquareRow, Matrix.cons_val_one, Matrix.cons_val_zero]
    split
    · exact (measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply i).comp (measurable_fst.comp hz))
    · exact hup i
  · exact hh
  · exact hh.sub ((hφ (k.val+1) i).div_const _)

private def probeDirection {n : ℕ} (a : Fin B) (k : Fin H) (r : ProbeRest d n k) : Rows n :=
  Soundness.unitDir (fun i => E.feature true k.castSucc (initial p (probeJoin k r 0)) i a)

/-- The observed reverse query supplies the regression coefficient of the transported residual. -/
private def probeReverseResponse {n : ℕ} (d₀ v u x ξ ζ : Rows n) (i : Fin n) : ℝ :=
  let s := ∑ j, d₀ j ^ 2
  let dir := Soundness.unitDir d₀
  let r := Soundness.perp u x
  let m := if s = 0 then dir i * ∑ j, ξ j * r j else d₀ i * (∑ j, v j * r j) / s
  let variance := (∑ j, x j ^ 2) - (∑ j, u j * x j) ^ 2
  m + Real.sqrt variance * (ζ i - dir i * ∑ j, dir j * ζ j)

/-- On every positive reverse pivot the drift is determined by the exposed vectors alone. -/
private theorem probe_reverse_response {n : ℕ} (u g d₀ x ξ ζ : Rows n) (hu : ∑ j, u j ^ 2 = 1) :
    let r := Soundness.perp u x
    let v := Soundness.lawVec u g d₀ ξ
    Soundness.lawVec (Soundness.unitDir d₀) ξ r ζ = probeReverseResponse d₀ v u x ξ ζ := by
  intro r v
  let s := ∑ j, d₀ j ^ 2
  let a := ∑ j, g j * d₀ j
  let b := ∑ j, u j * ξ j
  have ho : (∑ j, u j * r j) = 0 :=
    (Finset.sum_congr rfl (fun j _ => mul_comm (u j) (r j))).trans (probe_perp_orthogonal u x hu)
  let t := ∑ j, u j * x j
  have variance : (∑ j, r j ^ 2) = (∑ j, x j ^ 2) - t ^ 2 := by
    calc
      _ = (∑ j, x j ^ 2) - (2*t) * (∑ j, u j * x j) + t^2 * (∑ j, u j ^ 2) := by
        simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by
          change (x j - t*u j)^2 = _
          ring
      _ = _ := by rw [hu]; change _ - (2*t)*t + t^2*1 = _; ring
  have hv : (∑ j, v j * r j) = Real.sqrt s * ∑ j, ξ j * r j := by
    calc
      _ = a * (∑ j, u j * r j) + Real.sqrt s * (∑ j, ξ j * r j) -
          (Real.sqrt s * b) * (∑ j, u j * r j) := by
        simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by
          change (u j * a + Real.sqrt s * (ξ j - u j * b)) * r j = _
          ring
      _ = _ := by rw [ho]; ring
  funext i
  by_cases hs : s = 0
  · change _ + Real.sqrt (∑ j, r j ^ 2) * _ = (if s = 0 then _ else _) + _
    rw [if_pos hs, variance]
  · have hpos : 0 < s := lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg (d₀ j)) hs.symm
    have hσ := Real.sqrt_pos.2 hpos
    have hdrift : Soundness.unitDir d₀ i * (∑ j, ξ j * r j) = d₀ i * (∑ j, v j * r j) / s := by
      calc
        _ = d₀ i * (Real.sqrt s * ∑ j, ξ j * r j) / (Real.sqrt s)^2 := by
          change (if s = 0 then _ else d₀ i / Real.sqrt s) * _ = _
          rw [if_neg hs]
          field_simp [hσ.ne'] <;> ring
        _ = _ := by rw [Real.sq_sqrt hpos.le, hv]
    change _ + Real.sqrt (∑ j, r j ^ 2) * _ =
      (if s = 0 then _ else d₀ i * (∑ j, v j * r j) / s) + _
    rw [if_neg hs, variance]
    exact congrArg (fun h => h + _) hdrift

/-- Reconstruct the empirical rows from the past and three independent normal vectors. -/
private def probeSquareSim {n : ℕ} (a : Fin B) (k : Fin H) (η e : ℝ)
    (D : ProbeRest d n k × Rows n → Rows n) (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n)
    (q : ProbeNoise d n k) : Fin n → Rows 4 :=
  let r := q.1.1.1
  let g := q.1.1.2
  let u := E.probeDirection p a k r
  let v := Soundness.lawVec u g (D (r,g)) q.1.2
  let x := Y ((r,g),v)
  let raw := fun i => (∑ j, u j * x j) * g i +
    probeReverseResponse (D (r,g)) v u x q.1.2 q.2 i
  E.probeSquareRow p a k η e (probeJoin k r (probeQueryMatrix u g 0 0)) x raw

/-- Replaying one hidden matrix gives the exact finite-width law of its third use. -/
private theorem probe_hidden_queries (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) {n : ℕ} (hn : 0 < n) :
    let μ := probeRestLaw d n k
    let ν := Programs.stdG (Fin n)
    let u := E.probeDirection p a k (n := n)
    let d₀ (z : Draw H d n) := sensitivity E.φ E.data (initial p z) (k.val+1) a
    let y (z : Draw H d n) (i : Fin n) :=
      E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b / η^e
    ∃ (D : ProbeRest d n k × Rows n → Rows n) (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n),
      Measurable D ∧ Measurable Y ∧
      (∀ r A,
        let g := Soundness.rowLin (u r) A
        let z := probeJoin k r A
        let v := Soundness.colLin (d₀ z) A
        D (r,g) = d₀ z ∧ Y ((r,g),v) = y z) ∧
      (μ.prod (Programs.stdG (Fin n × Fin n))).map (fun x =>
        let z := probeJoin k x.1 x.2
        let g := Soundness.rowLin (u x.1) x.2
        (((x.1,g),Soundness.colLin (d₀ z) x.2),Soundness.rowLin (y z) x.2)) =
      (((μ.prod ν).prod ν).prod ν).map (fun q =>
        let r := q.1.1.1
        let g := q.1.1.2
        let v := Soundness.lawVec (u r) g (D (r,g)) q.1.2
        let x := Y ((r,g),v)
        (((r,g),v),fun i => (∑ j, u r j * x j) * g i +
          Soundness.lawVec (Soundness.unitDir (D (r,g))) q.1.2 (Soundness.perp (u r) x) q.2 i)) ∧
      Measurable (E.probeColumnSample p a b k.succ false η e (n := n)) ∧
      Measurable (E.probeSquareSim p a k η e D Y) ∧
      (primitiveLaw H (d+1) n).map (E.probeColumnSample p a b k.succ false η e) =
        (probeNoiseLaw d n k).map (E.probeSquareSim p a k η e D Y) := by
  intro μ ν u d₀ y
  haveI : IsProbabilityMeasure μ := by dsimp [μ, probeRestLaw, Limits.weightLaw]; infer_instance
  let W (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) := initial p (probeJoin k r A)
  let x (r : ProbeRest d n k) (i : Fin n) := E.feature true k.castSucc (W r 0) i a
  let c := (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc))
  have off (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) (j : Fin H) (hj : j ≠ k) (i s : Fin n) :
      W r A (.middle j i s) = W r C (.middle j i s) := by
    simp [W, initial, Edge.noise, probeJoin, Programs.Univ.join, hj]
  have atCut (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i j : Fin n) :
      W r A (.middle k i j) = c * A (i,j) := by
    simp [W, initial, Edge.noise, Edge.layer, probeJoin, Programs.Univ.join, c]
  have hu1 (r) : ∑ j, u r j ^ 2 = 1 := Soundness.sum_sq_unitDir hn _
  have fw (r) (A : Fin n × Fin n → ℝ) (i : Fin n) :
      preact E.φ E.data (W r A) (k.val+1) a i =
        c * Real.sqrt (∑ j, x r j ^ 2) * Soundness.rowLin (u r) A i := by
    have hp := E.preact_congr_prefix (U := W r A) (V := W r 0) k.val a
      (fun _ _ => rfl) (fun j hj => off r A 0 j (fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)))
    simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, atCut, hp]
    change (∑ j, (c * A (i,j)) * x r j) = _ * ∑ j, A (i,j) * u r j
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    linear_combination (c * A (i,j)) * Soundness.eq_sqrt_mul_unitDir (x r) j
  have sameFw (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      preact E.φ E.data (W r A) (k.val+1) a = preact E.φ E.data (W r C) (k.val+1) a := by
    funext i
    rw [fw, fw, h]
  have sameUp (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      upstream E.φ E.data (W r A) (H-(k.val+1)) a = upstream E.φ E.data (W r C) (H-(k.val+1)) a := by
    have hpre := E.probe_replay_forward a k (fun _ _ => rfl) (off r A C) (sameFw r h)
    exact E.probe_replay_reverse a k (fun _ => rfl) (off r A C) hpre (H-(k.val+1))
      (fun h => by have := k.isLt; omega)
  have sameD (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      d₀ (probeJoin k r A) = d₀ (probeJoin k r C) := by
    funext i
    change upstream E.φ E.data (W r A) _ a i * _ = upstream E.φ E.data (W r C) _ a i * _
    rw [sameUp r h, sameFw r h]
  have bw (r) (A : Fin n × Fin n → ℝ) (i : Fin n) :
      upstream E.φ E.data (W r A) (H-k.val) a i = c * Soundness.colLin (d₀ (probeJoin k r A)) A i := by
    have hk := k.isLt
    have hrev : H-k.val = (H-(k.val+1))+1 := by omega
    have hidx : (⟨H-1-(H-(k.val+1)), by omega⟩ : Fin H) = k := Fin.ext (by dsimp; omega)
    simp only [hrev, upstream, dif_pos (show H-(k.val+1) < H by omega), Ops.linearT_apply,
      mul_one, hidx, atCut, show H-(H-(k.val+1)) = k.val+1 by omega,
      Soundness.colLin, LinearMap.coe_mk, AddHom.coe_mk]
    change (∑ j, _) = c * ∑ j, _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    change (_ * _) * (c * _) = c * (_ * (_ * _))
    ring
  let C (s : ProbeRest d n k × Rows n) := probeQueryMatrix (u s.1) s.2 0 0
  let D (s : ProbeRest d n k × Rows n) := d₀ (probeJoin k s.1 (C s))
  let M (t : (ProbeRest d n k × Rows n) × Rows n) := probeQueryMatrix (u t.1.1) t.1.2 (D t.1) t.2
  let Y (t : (ProbeRest d n k × Rows n) × Rows n) := y (probeJoin k t.1.1 (M t))
  have hj := (probe_join_law d n k).measurable
  have hu : Measurable u := measurable_pi_iff.2 (Soundness.measurable_unitDir (fun i =>
    E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p k.val a i).comp
      (hj.comp (measurable_id.prodMk measurable_const)))))
  have cm {Ω : Type*} [MeasurableSpace Ω] {u' g d' v : Ω → Rows n} (h₁ : Measurable u')
      (h₂ : Measurable g) (h₃ : Measurable d') (h₄ : Measurable v) :
      Measurable (fun s => probeQueryMatrix (u' s) (g s) (d' s) (v s)) := by
    apply measurable_pi_iff.2
    intro ij
    have hp := (measurable_pi_apply ij.2).comp (Soundness.measurable_perp h₁ h₄)
    exact (((measurable_pi_apply ij.1).comp h₂).mul ((measurable_pi_apply ij.2).comp h₁)).add
      ((((measurable_pi_apply ij.1).comp h₃).div (Finset.measurable_sum _ fun i _ =>
        ((measurable_pi_apply i).comp h₃).pow_const 2)).mul hp)
  obtain ⟨hd,hy⟩ := E.probe_operands_measurable p hi hg hb a b k η hn
  have hmD : Measurable D := hd.comp (hj.comp (measurable_fst.prodMk
    (cm (hu.comp measurable_fst) measurable_snd measurable_const measurable_const)))
  have hM : Measurable M := cm (hu.comp (measurable_fst.comp measurable_fst))
    (measurable_snd.comp measurable_fst) (hmD.comp measurable_fst) measurable_snd
  have hmY : Measurable Y := measurable_pi_iff.2 fun i => (((measurable_pi_apply i).comp hy).div_const
    (η^e)).comp (hj.comp ((measurable_fst.comp measurable_fst).prodMk hM))
  have replay (r) (A : Fin n × Fin n → ℝ) :
      let g := Soundness.rowLin (u r) A
      let v := Soundness.colLin (d₀ (probeJoin k r A)) A
      D (r,g) = d₀ (probeJoin k r A) ∧ Y ((r,g),v) = y (probeJoin k r A) := by
    intro g v
    have hzero : Soundness.colLin (0 : Rows n) A = 0 := by
      funext i
      simp [Soundness.colLin]
    have hC := (probe_query_matrix_spec (u r) (hu1 r) A 0).1
    rw [hzero] at hC
    have hD : D (r,g) = d₀ (probeJoin k r A) := sameD r hC
    let A' := M ((r,g),v)
    have hM' : A' = probeQueryMatrix (u r) g (d₀ (probeJoin k r A)) v := by
      change probeQueryMatrix _ _ (D (r,g)) _ = _
      rw [hD]
    obtain ⟨h₁,h₂⟩ := probe_query_matrix_spec (u r) (hu1 r) A (d₀ (probeJoin k r A))
    rw [← hM'] at h₁ h₂
    have hr : upstream E.φ E.data (W r A') (H-k.val) a = upstream E.φ E.data (W r A) (H-k.val) a := by
      funext i
      rw [bw, bw, sameD r h₁, h₂]
    have htrained := E.probe_replay_operand p a b k η (probeJoin k r A') (probeJoin k r A)
      (fun _ _ => rfl) (fun _ => rfl) (off r A' A) (sameFw r h₁) hr
    exact ⟨hD, funext fun i => congrArg (fun h => E.φ (h i) / η^e) htrained⟩
  let obs (s : ProbeRest d n k × (Fin n × Fin n → ℝ)) :=
    let z := probeJoin k s.1 s.2
    (((s.1, Soundness.rowLin (u s.1) s.2),Soundness.colLin (d₀ z) s.2),Soundness.rowLin (y z) s.2)
  let sim (q : ProbeNoise d n k) :=
    let s := q.1.1
    let v := Soundness.lawVec (u s.1) s.2 (D s) q.1.2
    let x := Y (s,v)
    (((s,v),fun i => (∑ j, u s.1 j * x j) * s.2 i +
      Soundness.lawVec (Soundness.unitDir (D s)) q.1.2 (Soundness.perp (u s.1) x) q.2 i))
  have law : (μ.prod (Programs.stdG (Fin n × Fin n))).map obs = (probeNoiseLaw d n k).map sim := by
    refine Eq.trans ?_ (Soundness.gaussLayerT2 μ u hu hu1 D hmD Y hmY)
    apply congrArg (Measure.map · _)
    funext ⟨r,A⟩
    let g := Soundness.rowLin (u r) A
    have h := replay r A
    change (((r,g),Soundness.colLin (d₀ _) A),Soundness.rowLin (y _) A) =
      (((r,g),Soundness.colLin (D (r,g)) A),Soundness.rowLin (Y ((r,g),Soundness.colLin (D (r,g)) A)) A)
    rw [h.1, h.2]
  refine ⟨D,Y,hmD,hmY,replay,law,?_⟩
  let Z (s : ProbeRest d n k × Rows n) := probeJoin k s.1 (C s)
  have hZ : Measurable Z := hj.comp (measurable_fst.prodMk
    (cm (hu.comp measurable_fst) measurable_snd measurable_const measurable_const))
  let read (t : ProbeNoise d n k) := E.probeSquareRow p a k η e (Z t.1.1) (Y t.1) t.2
  have hmread : Measurable read := E.probe_square_read_measurable p hn hi a k η e
    (hZ.comp (measurable_fst.comp measurable_fst)) (hmY.comp measurable_fst) measurable_snd
    (hmD.comp (measurable_fst.comp measurable_fst))
  have hobs : Measurable obs := by
    have hy' : Measurable y := measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp hy).div_const _
    have hd' := hd.comp hj
    have hx' := hy'.comp hj
    have hu' := hu.comp (measurable_fst (β := Fin n × Fin n → ℝ))
    have hA (i j : Fin n) := (measurable_pi_apply (i,j)).comp
      (measurable_snd (α := ProbeRest d n k) (β := Fin n × Fin n → ℝ))
    refine ((measurable_fst.prodMk (measurable_pi_iff.2 (fun i => ?_))).prodMk
      (measurable_pi_iff.2 (fun j => ?_))).prodMk (measurable_pi_iff.2 (fun i => ?_))
    · exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp hu')
    · exact Finset.measurable_sum _ fun i _ => (hA i j).mul ((measurable_pi_apply i).comp hd')
    · exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp hx')
  have hsim : Measurable sim := by
    let s (q : ProbeNoise d n k) := q.1.1
    have hs : Measurable s := measurable_fst.comp measurable_fst
    have h₁ := hu.comp (measurable_fst.comp hs)
    have h₂ := hmD.comp hs
    have hv := Soundness.measurable_lawVec h₁ (measurable_snd.comp hs) h₂ (measurable_snd.comp measurable_fst)
    have hx := hmY.comp (hs.prodMk hv)
    have hout := Soundness.measurable_lawVec ((Soundness.measurable_unitDir_Y hmD).comp hs)
      (measurable_snd.comp measurable_fst) (Soundness.measurable_perp h₁ hx) measurable_snd
    refine (hs.prodMk hv).prodMk (measurable_pi_iff.2 fun i => ?_)
    exact ((Finset.measurable_sum _ fun j _ => (((measurable_pi_apply j).comp h₁).mul
      ((measurable_pi_apply j).comp hx))).mul ((measurable_pi_apply i).comp (measurable_snd.comp hs))).add
      ((measurable_pi_apply i).comp hout)
  have he (s : ProbeRest d n k × (Fin n × Fin n → ℝ)) :
      read (obs s) = E.probeColumnSample p a b k.succ false η e (probeJoin k s.1 s.2) := by
    rcases s with ⟨r,A⟩
    let z := probeJoin k r A
    let g := Soundness.rowLin (u r) A
    have h0 : Soundness.colLin (0 : Rows n) A = 0 := by funext i; simp [Soundness.colLin]
    have hC := (probe_query_matrix_spec (u r) (hu1 r) A 0).1
    rw [h0] at hC
    have hf := E.probe_replay_forward a k (fun _ _ => rfl) (off r (C (r,g)) A) (sameFw r hC)
    have hD := sameD r hC
    have hB := sameUp r hC
    have hJ (i j : Fin n) : jacobian E.φ E.data (initial p (Z (r,g))) a (.middle k i j) =
        jacobian E.φ E.data (initial p z) a (.middle k i j) :=
      congrArg₂ (· * ·) (congrFun hD i) (congrArg E.φ (congrFun (hf k.val) j))
    have hx (i : Fin n) : E.feature true k.succ (initial p (Z (r,g))) i a =
        E.feature true k.succ (initial p z) i a := congrArg E.φ (congrFun (hf k.succ.val) i)
    have hup : upstream E.φ E.data (initial p (Z (r,g))) (H-k.succ.val) a =
        upstream E.φ E.data (initial p z) (H-k.succ.val) a := hB
    have hv := (replay r A).2
    change E.probeSquareRow p a k η e (Z (r,g)) (Y ((r,g),Soundness.colLin (d₀ z) A))
      (Soundness.rowLin (y z) A) = _
    rw [hv, ← E.probe_square_sample p]
    have hA : (fun ij : Fin n × Fin n => z.2 (k,ij)) = A := by
      funext ij
      simp [z, probeJoin, Programs.Univ.join]
    change E.probeSquareRow p a k η e (Z (r,g)) (y z) (Soundness.rowLin (y z) A) =
      E.probeSquareRow p a k η e z (y z) (Soundness.rowLin (y z) (fun ij => z.2 (k,ij)))
    rw [hA]
    funext i
    simp only [probeSquareRow, hx, hup, hJ] <;> rfl
  have raw : Measurable (E.probeColumnSample p a b k.succ false η e (n := n)) := by
    let split (z : Draw H d n) : ProbeRest d n k × (Fin n × Fin n → ℝ) :=
      ((z.1,fun j => z.2 j.val),fun ij => z.2 (k,ij))
    have hm : Measurable split := by dsimp only [split]; fun_prop
    convert hmread.comp (hobs.comp hm) using 1
    funext z
    have hz : probeJoin k (split z).1 (split z).2 = z := by
      apply Prod.ext rfl
      funext ⟨j,i,b⟩
      by_cases h : j = k <;> simp [split, probeJoin, Programs.Univ.join, h]
    exact (he (split z) |>.trans (congrArg _ hz)).symm
  have hsimeq : read ∘ sim = E.probeSquareSim p a k η e D Y := by
    funext q
    dsimp only [Function.comp_apply, read, sim, probeSquareSim, Z, C]
    rw [probe_reverse_response _ _ _ _ _ _ (hu1 q.1.1.1)]
  refine ⟨raw,hsimeq ▸ hmread.comp hsim,?_⟩
  rw [← (probe_join_law d n k).map_eq, Measure.map_map raw hj]
  have eq' := congrArg (Measure.map read) law
  rw [Measure.map_map hmread hobs, Measure.map_map hmread hsim, hsimeq] at eq'
  exact (congrArg (Measure.map · _) (funext fun s => (he s).symm)).trans eq'

/-- Disintegrate the finite-rate rows and identify the leading preactivation [TP4b:3207–3218]. -/
private theorem probe_column_kets (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (l : Fin (H+1)) (hl : ∃ j ≤ l, p.radius j.castSucc = 0)
    (prev : ∀ k : Fin (H+1), k.val + 1 = l.val → (∃ j ≤ k, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a k) :
    ∃ R : ProbeRow, (R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
        match R.drive with
        | .active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
        | .inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      ∀ post b, ∃ T : E.ProbeColumnKets p a b l post (probeColumnPower p δ l post),
        b = a → R.realizes E.φ δ (probePower p δ l) post T.half := by
  classical
  let q := probePower p δ l
  have hq : 0 < q := by
    obtain ⟨j,hjl,hj⟩ := hl
    unfold q probePower
    apply Finset.sum_pos'
    · intro i _
      split_ifs
      · exact pow_nonneg hδ.1.le _
      · exact le_rfl
    · exact ⟨j, Finset.mem_univ j, by rw [if_pos ⟨hjl,hj⟩]; exact pow_pos hδ.1 _⟩
  let energy (k : ℕ) := ∏ m ∈ Finset.Icc k H, E.slopeEnergy a m
  have henergy (k : ℕ) : 0 < energy k := Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m
  let τ := Real.sqrt (energy (l.val+1))
  have hτ : 0 < τ := Real.sqrt_pos.2 (henergy _)
  have hlast (h : l = Fin.last H) : τ = 1 := by
    simp [τ, energy, h, Finset.Icc_eq_empty_of_lt (Nat.lt_succ_self H)]
  obtain ⟨bar,hbar,hsum⟩ := E.probe_input_bar a ha hτ
  have correction (hn : p.radius l.castSucc ≠ 0) : ∃ α : ℝ, 0 < α ∧
      ∃ j : Fin H, j.val+1 = l.val ∧
        ProbeMoment (E.probeTransposeSlope p a j τ) (probePower p δ j.castSucc) α := by
    obtain ⟨j,hjl,hj⟩ := hl
    have hne : j ≠ l := fun he => hn (he ▸ hj)
    have hlt : j.val < l.val := (show j < l from lt_of_le_of_ne hjl hne)
    let k : Fin H := ⟨l.val-1, by have := l.isLt; omega⟩
    have hk : k.val+1 = l.val := by dsimp [k]; omega
    have hjk : j ≤ k.castSucc := by change j.val ≤ l.val-1; omega
    obtain ⟨c,hc,hm⟩ := prev k.castSucc hk ⟨j,hjk,hj⟩ true
    exact ⟨_, div_pos (mul_pos hτ hc) (henergy (k.val+1)), k, hk,
      E.probe_transpose_moment p hi a k τ hm (henergy (k.val+1))⟩
  choose α hα hcor using correction
  choose readout hread using fun b η (F : Rows 4 → ℝ) (hF : Blocks.PLx F) =>
    E.probe_column_pre_readout p hi hg hb a b l η (q/δ) F hF
  let moment (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :=
    let C := readout b η F hF
    C.P.encoded.ketAvg (fun w => w C.coord) (C.center η)
  have width (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
      Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b l false η (q/δ) z i)) / n -
        moment b η F hF) := by
    let C := readout b η F hF
    filter_upwards [probeEval_ae C η] with z hz
    have ht : Tendsto (fun n => C.probeEval η n (z n) - moment b η F hF) atTop (𝓝 0) := by
      change Tendsto (fun n => C.probeEval η n (z n) -
        C.P.encoded.ketAvg (fun w => w C.coord) (C.center η)) atTop (𝓝 0)
      simpa only [sub_self] using hz.sub_const (C.P.encoded.ketAvg (fun w => w C.coord) (C.center η))
    refine ht.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact congrArg (fun v => v - moment b η F hF) (hread b η F hF n hn (z n))
  let row (A : ProbeBar) (β γ : ℝ) : ProbeRow :=
    ⟨E.initDeviation a l.val, τ, E.initDeviation_pos a ha l.val, hτ,
      if l = 0 then .active bar else if h : p.radius l.castSucc = 0 then .active A
      else .inactive β γ (α h) (hα h)⟩
  let inputRows (R : ProbeRow) (T : Bool → ProbeKetPath) : Prop :=
    ∀ (v : Bool) (w : Rows 3), ∀ᶠ η : ℝ in atTop,
      let sign : ℝ := if v then 1 else -1
      let h₀ := R.σ * w 0
      let h := h₀ + η * R.pre E.φ sign w
      (T v).row η w = ![E.φ h₀, R.τ*(sign*|w 2|), h/η, (h-E.φ h₀)/η]
  have hzero (h : l = 0) : p.radius l.castSucc = 0 := by
    obtain ⟨j,hjl,hj⟩ := hl
    have he : j = l := le_antisymm hjl (by rw [h]; exact Fin.zero_le _)
    simpa only [he] using hj
  have inputPower (hz : l = 0) : q/δ = 1 := by
    have hqd : q = δ := by
      change (∑ j : Fin (H+1), if j ≤ l ∧ p.radius j.castSucc = 0
        then δ^(l.val+1-j.val) else 0) = δ
      rw [Finset.sum_eq_single l]
      · simp [hzero hz]
      · intro i _ hil
        exact if_neg fun h => hil (le_antisymm h.1 (by rw [hz]; exact Fin.zero_le _))
      · simp
    rw [hqd, div_self hδ.1.ne']
  obtain ⟨A,β,γ,hA,raw⟩ : ∃ (A : ProbeBar) (β γ : ℝ),
      (l ≠ 0 → p.radius l.castSucc = 0 → ∀ x, A.q x = -E.Q l.castSucc 0 (fun _ => -(τ*x))) ∧
      ∀ b, ∃ U : ProbeKetPath,
        (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, ∀ hF : Blocks.PLx F,
          Integrable (fun w => F (U.row η w)) (Programs.stdPi 3) ∧
          moment b η F hF = ∫ w, F (U.row η w) ∂Programs.stdPi 3) ∧
        (b = a → if l = 0 then inputRows (row A β γ) U.fold
          else (row A β γ).realizes E.φ δ q false U.fold) := by
    by_cases hz : l = 0
    · have hrad := hzero hz
      have hp := inputPower hz
      subst l
      refine ⟨bar,0,0,fun hn => (hn rfl).elim,fun b => ?_⟩
      obtain ⟨U,hI,hU⟩ := E.probe_input_kets p hi hg a b hrad
      refine ⟨U,?_,fun hab => ?_⟩
      · intro η hη F hF
        obtain ⟨ht,hu⟩ := hI η hη F hF
        have hw := width b η F hF
        rw [hp] at hw
        obtain ⟨z,hz₁,hz₂⟩ := ((tends_of_vanishes_sub hw).and (tends_of_vanishes_sub hu)).exists
        exact ⟨ht,tendsto_nhds_unique hz₁ hz₂⟩
      · simp only [if_pos rfl]
        intro v w
        let R := row bar 0 0
        let u := E.initDeviation a 0 * w 0
        let sign : ℝ := if v then 1 else -1
        let D := τ*(sign*|w 2|)
        have hd : R.pre E.φ sign w = E.probeInputSlope a a u D := by
          change bar.eval (deriv E.φ u * (sign*|w 2|)) = _
          rw [hsum, probeInputSlope]
          apply Finset.sum_congr rfl
          intro j _
          rw [hbar, show τ*((deriv E.φ u * (sign*|w 2|))*E.data a j) =
            (D * deriv E.φ u)*E.data a j by dsimp [D]; ring]
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
        change U.row η (probeFold v w) = ![E.φ u,D,(u+η*R.pre E.φ sign w)/η,
          (u+η*R.pre E.φ sign w-E.φ u)/η]
        rw [hU hab, probeFold_coords, hd]
        let s := E.probeInputSlope a a u D
        funext j
        fin_cases j
        · rfl
        · rfl
        · change η⁻¹*u+s = (u+η*s)/η
          field_simp [hη.ne'] <;> ring
        · change η⁻¹*(u-E.φ u)+s = (u+η*s-E.φ u)/η
          field_simp [hη.ne'] <;> ring
    · have hlpos : 0 < l.val := by
        have hn : l.val ≠ 0 := fun h => hz (Fin.ext h)
        omega
      let k : Fin H := ⟨l.val-1, by have := l.isLt; omega⟩
      have hk : k.val+1 = l.val := by dsimp [k]; omega
      let σ := E.initDeviation a l.val
      have hσ : 0 < σ := E.initDeviation_pos a ha _
      choose cross energy' hcs hgram using fun b η =>
        E.probe_operand_gram p hi hg hb a b k η (q/δ)
      have hk' : k.succ = l := Fin.ext hk
      have forward (hn : p.radius l.castSucc ≠ 0) :
          ∃ t₀, 0 < t₀ ∧ Tendsto (cross a) atTop (𝓝 t₀) := by
        have he : q/δ = probePower p δ k.castSucc := by
          change probePower p δ l / δ = _
          rw [← hk']
          exact probe_inactive_power p hδ.1.ne' k (by simpa only [hk'] using hn)
        obtain ⟨i,hil,hi₀⟩ := hl
        have hne : i ≠ l := fun h => hn (h ▸ hi₀)
        have hlt : i.val < l.val := lt_of_le_of_ne hil hne
        have hik : i ≤ k.castSucc := show i.val ≤ k.val by omega
        obtain ⟨t₀,ht₀,m,hm,hm'⟩ := prev k.castSucc hk ⟨i,hik,hi₀⟩ false
        refine ⟨t₀,ht₀,?_⟩
        rw [← he] at hm'
        apply hm'.congr'
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
        obtain ⟨z,hr,hxy,hy⟩ := ((tends_of_vanishes_sub (hm η hη)).and (hgram a η)).exists
        refine tendsto_nhds_unique ?_ hxy
        apply (hr.div_const (η^(q/δ))).congr'
        apply Eventually.of_forall
        intro n
        let X := E.feature true k.castSucc (initial p (z n))
        let Y := E.feature true k.castSucc (E.weights p (singleProbe a η) 1 (z n))
        change ((∑ i, X i a * Y i a) / n) / η^(q/δ) = (∑ i, X i a * (Y i a / η^(q/δ))) / n
        rw [div_right_comm, Finset.sum_div]
        exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun _ _ => mul_div_assoc _ _ _)
      choose tSel htSel htend using forward
      let β := if hn : p.radius l.castSucc ≠ 0 then tSel hn / σ^2 else 0
      let crossLimit (b : Fin B) (t : ℝ) :=
        if h : b = a ∧ p.radius l.castSucc ≠ 0 then tSel h.2 else t
      let spread (t s : ℝ) := Real.sqrt (s-(t/σ)^2)
      let init (w : Rows 3) : Rows 2 := ![σ*w 0,τ*w 2]
      let value (t s : ℝ) (g : Rows 2 → ℝ) (w : Rows 3) :=
        (t/σ)*w 0 + spread t s*w 1 + g (init w)
      let read (η : ℝ) (g : Rows 2 → ℝ) (u : Rows 3) : Rows 4 :=
        let x := E.φ (u 0)
        let h := u 1 + g ![u 0,u 2]
        ![x,u 2,h,h-x/η^(q/δ)]
      let xy (u : Rows 4) := u 0*(u 2*u 3)
      let yy (u : Rows 4) := (u 2*u 3)^2
      let cov (W : Rows 3 → Rows 4) := ∫ w, xy (W w) ∂Programs.stdPi 3
      let size (W : Rows 3 → Rows 4) := ∫ w, yy (W w) ∂Programs.stdPi 3
      let gate (v : Rows 6) := v 1 * deriv E.φ (v 0)
      let kernel (v : Rows 6) := (gate v * (v 3*(v 4*v 5))) / energy l.val +
        if p.radius l.castSucc = 0 then -E.Q l.castSucc 0 (fun _ => -(gate v*v 2)) * v 4 else 0
      let shift (W : Rows 3 → Rows 4) (u : Rows 2) :=
        ∫ w, kernel (Fin.append u (W w)) ∂Programs.stdPi 3
      choose D Y hD hY replay queries hsample hsim simLaw using
        fun (b : Fin B) (η : ℝ) (n : ℕ) (hn : 0 < n) =>
          E.probe_hidden_queries p hi hg hb a b k η (q/δ) hn
      let sim (b : Fin B) (η : ℝ) (n : ℕ) : ProbeNoise d n k → Fin n → Rows 4 :=
        if hn : 0 < n then E.probeSquareSim p a k η (q/δ) (D b η n hn) (Y b η n hn) else 0
      haveI (n : ℕ) : IsProbabilityMeasure (probeNoiseLaw d n k) := by
        dsimp [probeNoiseLaw, probeRestLaw, Limits.weightLaw, Programs.stdG]
        infer_instance
      let mean (F : Rows 4 → ℝ) {n : ℕ} (v : Fin n → Rows 4) := (∑ i, F (v i)) / n
      have simWidth (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
          Programs.CvP (fun n => probeNoiseLaw d n k) (fun n z => mean F (sim b η n z))
            (moment b η F hF) := by
        let m := moment b η F hF
        have hFm : Measurable F := by
          obtain ⟨_,_,hpl⟩ := hF
          exact hpl.continuous.measurable
        intro ε hε
        let bad (n : ℕ) := {v : Fin n → Rows 4 | ε ≤ |mean F v - m|}
        have hm (n : ℕ) : MeasurableSet (bad n) := measurableSet_le measurable_const
          (((Finset.measurable_sum _ fun i _ => hFm.comp
            (measurable_pi_apply i)).div_const (n : ℝ)).sub_const m).abs
        let S (n : ℕ) := E.probeColumnSample p a b k.succ false η (q/δ) (n := n)
        have hmS (n : ℕ) : Measurable (S n) := by
          cases n with
          | zero => exact measurable_pi_iff.2 Fin.elim0
          | succ n => exact hsample b η _ (Nat.succ_pos n)
        have hw : Tendsto (fun n => (primitiveLaw H (d+1) n) ((S n) ⁻¹' bad n)) atTop (𝓝 0) := by
          apply ProgramsAS.tendsto_zero_of_ae_eventually (widthLaw H d) (fun n z => z n)
            (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
            (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
            (fun n => (hmS n) (hm n))
          filter_upwards [width b η F hF] with z hz
          have ht := (Metric.tendsto_nhds.mp hz ε hε)
          filter_upwards [ht] with n hn
          change ¬ ε ≤ |mean F (S n (z n)) - m|
          exact not_le.mpr (by simpa only [Real.dist_eq, sub_zero, S, hk', mean, m] using hn)
        apply hw.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        have he := congrArg (fun μ : Measure (Fin n → Rows 4) => μ (bad n)) (simLaw b η n hn)
        rw [Measure.map_apply (hmS n) (hm n), Measure.map_apply (hsim b η n hn) (hm n)] at he
        simpa only [sim, dif_pos hn] using he
      have hgate : Blocks.PLx gate := (Blocks.PLx.coord (1 : Fin 6)).mul
        (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord 0))
      have hker : Blocks.PLx kernel := by
        have hd := (hgate.mul ((Blocks.PLx.coord 3).mul ((Blocks.PLx.coord 4).mul (Blocks.PLx.coord 5)))).mul_const
          (energy l.val)⁻¹
        by_cases h : p.radius l.castSucc = 0
        · have hQ := Blocks.PLx.comp_pl (E.optimizer.regular l.castSucc 0)
            (fun _ : Fin 1 => (hgate.mul (Blocks.PLx.coord 2)).const_mul (-1))
          simpa only [kernel,if_pos h,div_eq_mul_inv,neg_one_mul] using
            hd.add ((hQ.const_mul (-1)).mul (Blocks.PLx.coord 4))
        · simpa only [kernel,if_neg h,add_zero,div_eq_mul_inv] using hd
      obtain ⟨A,γ,hA,hcols⟩ : ∃ (A : ProbeBar) (γ : ℝ),
          (p.radius l.castSucc = 0 → ∀ x, A.q x = -E.Q l.castSucc 0 (fun _ => -(τ*x))) ∧
          ∀ b, ∃ T : ProbeKetPath, (∀ η, 0 < η → Programs.Outer.CoordPL (T.row η)) ∧
            (∀ η, 0 < η → cross b η = cov (T.row η) ∧ energy' b η = size (T.row η)) ∧
            (b = a → ∀ v w,
              value (crossLimit b (cov T.limit)) (size T.limit) (shift T.limit) (probeFold v w) =
                (row A β γ).pre E.φ (if v then 1 else -1) w) ∧
            ∀ η, 0 < η → ∃ (m : ℕ) (N : Matrix (Fin 3) (Fin m) ℝ),
              let K := N * N.transpose
              K 0 0 = σ^2 ∧ K 2 2 = τ^2 ∧ K 0 2 = 0 ∧ K 1 2 = 0 ∧
              K 0 1 = cross b η ∧ K 1 1 = energy' b η ∧
              ∀ F : Rows 4 → ℝ, ∀ hF : Blocks.PLx F,
                Programs.CvP (fun n => probeNoiseLaw d n k) (fun n z => mean F (sim b η n z))
                  (∫ w, F (read η (shift (T.row η)) (N.mulVec w)) ∂Programs.stdPi m) := by
        -- The rank-two simulation is exact at every positive width. Pass its incoming empirical
        -- projections and optimizer average to their joint row limits before increasing the rate.
        sorry
      refine ⟨A,β,γ,fun _ => hA,fun b => ?_⟩
      obtain ⟨T,hT,hobs,hsel,hhat⟩ := hcols b
      let g (η : ℝ) := shift (T.row η)
      let g₀ := shift T.limit
      let t₀ := cov T.limit
      let s₀ := size T.limit
      let y (η : ℝ) := value (cross b η) (energy' b η) (g η)
      let z₀ := value (crossLimit b t₀) s₀ g₀
      obtain ⟨hgpl,hgm,hgt,Mg,r,hMg,hshift⟩ := probe_outer_path T (r := 2) kernel hker hT
      have hxy : Blocks.PLx xy := (Blocks.PLx.coord 0).mul ((Blocks.PLx.coord 2).mul (Blocks.PLx.coord 3))
      have hyy : Blocks.PLx yy := by
        have ht := (Blocks.PLx.coord (2 : Fin 4)).mul (Blocks.PLx.coord 3)
        simpa only [yy,pow_two] using ht.mul ht
      have ht : Tendsto (cross b) atTop (𝓝 t₀) :=
        (T.test_limit hxy).2.congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hobs η hη).1.symm)
      have hs : Tendsto (energy' b) atTop (𝓝 s₀) :=
        (T.test_limit hyy).2.congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hobs η hη).2.symm)
      have hcross : Tendsto (cross b) atTop (𝓝 (crossLimit b t₀)) := by
        by_cases h : b = a ∧ p.radius l.castSucc ≠ 0
        · rw [crossLimit, dif_pos h, h.1]
          exact htend h.2
        · simpa only [crossLimit, dif_neg h] using ht
      have hinit (j : Fin 2) : Blocks.PLx (fun w => init w j) := by
        fin_cases j
        · exact (Blocks.PLx.coord (0 : Fin 3)).const_mul σ
        · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul τ
      have hy (η : ℝ) (hη : 0 < η) : Blocks.PLx (y η) :=
        (((Blocks.PLx.coord (0 : Fin 3)).const_mul _).add
          ((Blocks.PLx.coord (1 : Fin 3)).const_mul _)).add (Blocks.PLx.comp_pl (hgpl η hη) hinit)
      have hmi : Measurable init := measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,hm⟩ := hinit j
        exact hm.continuous.measurable
      have hmz : Measurable z₀ :=
        (((measurable_pi_apply (0 : Fin 3)).const_mul _).add
          ((measurable_pi_apply (1 : Fin 3)).const_mul _)).add (hgm.comp hmi)
      have hbt := hcross.div_const σ
      have hst := (Real.continuous_sqrt.tendsto _).comp (hs.sub (hbt.pow 2))
      have hyt (w : Rows 3) : Tendsto (fun η => y η w) atTop (𝓝 (z₀ w)) :=
        ((hbt.mul_const (w 0)).add (hst.mul_const (w 1))).add (hgt (init w))
      have henergyKernel : Blocks.PLx (fun u : Rows 6 => (u 4*u 5)^2) := by
        have ht := (Blocks.PLx.coord (4 : Fin 6)).mul (Blocks.PLx.coord 5)
        simpa only [pow_two] using ht.mul ht
      obtain ⟨Mv,j,hMv,hv⟩ := (probe_outer_path T (r := 2) _ henergyKernel hT).2.2.2
      let scale := |σ|+|τ|
      let M := max Mv (Mg*(1+scale)^r)
      have hM : 0 ≤ M := hMv.trans (le_max_left _ _)
      have hscale : 0 ≤ scale := add_nonneg (abs_nonneg _) (abs_nonneg _)
      have hbd (η : ℝ) (hη : 1 ≤ η) : energy' b η ≤ M ∧ ∀ w, |g η (init w)| ≤ M*(1+‖w‖)^r := by
        have hη' := zero_lt_one.trans_le hη
        constructor
        · rw [(hobs η hη').2]
          have hv' : |size (T.row η)| ≤ Mv := by
            simpa only [norm_zero,add_zero,one_pow,mul_one] using hv η hη (0 : Rows 2)
          exact ((le_abs_self _).trans hv').trans (le_max_left _ _)
        · intro w
          have hiw : ‖init w‖ ≤ scale*‖w‖ := by
            apply (pi_norm_le_iff_of_nonneg (mul_nonneg hscale (norm_nonneg w))).2
            intro i
            fin_cases i
            · change |σ*w 0| ≤ _
              rw [abs_mul]
              exact mul_le_mul (le_add_of_nonneg_right (abs_nonneg τ)) (norm_le_pi_norm w 0)
                (abs_nonneg _) hscale
            · change |τ*w 2| ≤ _
              rw [abs_mul]
              exact mul_le_mul (le_add_of_nonneg_left (abs_nonneg σ)) (norm_le_pi_norm w 2)
                (abs_nonneg _) hscale
          have hiw' : 1+‖init w‖ ≤ (1+scale)*(1+‖w‖) := by nlinarith only [hiw,hscale,norm_nonneg w]
          calc |g η (init w)| ≤ Mg*(1+‖init w‖)^r := hshift η hη _
               _ ≤ Mg*((1+scale)*(1+‖w‖))^r := mul_le_mul_of_nonneg_left
                 (pow_le_pow_left₀ (by positivity) hiw' r) hMg
               _ ≤ M*(1+‖w‖)^r := by
                 rw [mul_pow, ← mul_assoc]
                 exact mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity)
      have hyg : ∃ C : ℝ, ∃ j : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^j := by
        refine ⟨(M+2)+M,r+1,by positivity,fun η hη w => ?_⟩
        let d₁ := cross b η / σ
        let d₂ := spread (cross b η) (energy' b η)
        have hv : d₁^2 ≤ energy' b η := by
          rw [show d₁^2 = (cross b η)^2/σ^2 from div_pow _ _ _]
          apply (div_le_iff₀ (sq_pos_of_pos hσ)).2
          simpa only [hk, σ, mul_comm] using hcs b η
        have hd : d₂^2 = energy' b η - d₁^2 := Real.sq_sqrt (sub_nonneg.mpr hv)
        have hd' : |d₁| + |d₂| ≤ M+2 := by
          nlinarith only [sq_nonneg (|d₁|-1), sq_nonneg (|d₂|-1), sq_abs d₁, sq_abs d₂,
            hd, (hbd η hη).1, hM]
        let L := (1+‖w‖)^(r+1)
        have hw : 1 ≤ 1+‖w‖ := by linarith [norm_nonneg w]
        have hn : ‖w‖ ≤ L := by
          calc ‖w‖ ≤ (1+‖w‖)^1 := by simp
               _ ≤ L := pow_le_pow_right₀ hw (by omega)
        have hlin : |d₁*w 0+d₂*w 1| ≤ (M+2)*L := by
          calc _ ≤ |d₁|*|w 0| + |d₂|*|w 1| := by simpa only [abs_mul] using abs_add_le (d₁*w 0) (d₂*w 1)
               _ ≤ |d₁|*L + |d₂|*L := add_le_add
                 (mul_le_mul_of_nonneg_left ((norm_le_pi_norm w 0).trans hn) (abs_nonneg _))
                 (mul_le_mul_of_nonneg_left ((norm_le_pi_norm w 1).trans hn) (abs_nonneg _))
               _ ≤ _ := by rw [← add_mul]; exact mul_le_mul_of_nonneg_right hd' ((norm_nonneg w).trans hn)
        have hg' : |g η (init w)| ≤ M*L := ((hbd η hη).2 w).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (Nat.le_succ r)) hM)
        exact (abs_add_le (d₁*w 0+d₂*w 1) (g η (init w))).trans
          ((add_le_add hlin hg').trans_eq (add_mul _ _ _).symm)
      obtain ⟨U,hU,hint,hreal⟩ := E.probe_scalar_path (row A β γ) (q := q) (δ := δ) (div_pos hq hδ.1) y z₀ hy hmz hyt hyg
      refine ⟨U,fun η hη F hF => ⟨hint η hη F hF, ?_⟩,fun hab => ?_⟩
      · obtain ⟨m,N,h₀,h₂,h₀₂,h₁₂,htN,hsN,hm⟩ := hhat η hη
        have hp := (probe_hat_factor N hσ h₀ h₂ h₀₂ h₁₂).2
        rw [htN, hsN] at hp
        let f := fun u : Rows 3 => F (read η (g η) u)
        obtain ⟨_,_,hpl⟩ := hF
        obtain ⟨_,_,hgp⟩ := hgpl η hη
        have hx : Measurable (fun u : Rows 3 => E.φ (u 0)) :=
          E.activation.diff.continuous.measurable.comp (measurable_pi_apply 0)
        have hpick : Measurable (fun u : Rows 3 => (![u 0,u 2] : Rows 2)) :=
          measurable_pi_iff.2 (fun j => by fin_cases j <;> exact measurable_pi_apply _)
        have hh := (measurable_pi_apply (1 : Fin 3)).add (hgp.continuous.measurable.comp hpick)
        have hf : Measurable f := hpl.continuous.measurable.comp (measurable_pi_iff.2 fun j => by
          fin_cases j
          · exact hx
          · exact measurable_pi_apply 2
          · exact hh
          · exact hh.sub (hx.div_const _))
        rw [Programs.CvP.unique (simWidth b η F hF) (hm F hF)]
        calc
          (∫ w, f (N.mulVec w) ∂Programs.stdPi m) =
              ∫ u, f u ∂(Programs.stdPi m).map N.mulVec :=
            (integral_map (Blocks.measurable_mulVec N).aemeasurable hf.aestronglyMeasurable).symm
          _ = ∫ w, f ![σ*w 0, (cross b η/σ)*w 0+spread (cross b η) (energy' b η)*w 1,
                τ*w 2] ∂Programs.stdPi 3 := by
            rw [← hp.map_eq]
            exact integral_map hp.measurable.aemeasurable hf.aestronglyMeasurable
          _ = _ := integral_congr_ae (ae_of_all _ fun w => congrArg F (hU η w).symm)
      · simpa only [if_neg hz] using hreal (hsel hab)
  refine ⟨row A β γ, ⟨rfl, hlast, ?_⟩, ?_⟩
  · by_cases h : l = 0
    · simp only [row, if_pos h]
      exact ⟨hzero h, fun x => by simpa only [h, Fin.castSucc_zero] using hbar x⟩
    · by_cases hz : p.radius l.castSucc = 0
      · simp only [row, if_neg h, dif_pos hz]
        exact ⟨hz, hA h hz⟩
      · simp only [row, if_neg h, dif_neg hz]
        exact lt_of_le_of_ne (hb.1 _) (Ne.symm hz)
  · intro post b
    obtain ⟨U,hid,hraw⟩ := raw b
    let T : E.ProbeColumnKets p a b l false (q/δ) := ⟨U.fold, fun η hη F hF => by
      obtain ⟨hI, hηF⟩ := hid η hη F hF
      have h := hηF.trans (probe_fold_integral hI)
      exact h ▸ width b η F hF⟩
    have hT (he : b = a) : (row A β γ).realizes E.φ δ q false T.half := by
      by_cases hz : l = 0
      · have hpower := inputPower hz
        have hrows : inputRows (row A β γ) T.half := by simpa only [if_pos hz] using hraw he
        intro v w
        let R := row A β γ
        let sign : ℝ := if v then 1 else -1
        let u := R.σ * w 0
        let d₁ := R.pre E.φ sign w
        refine ⟨fun η => u+η*d₁, ?_, ?_⟩
        · have ht : Tendsto (fun η : ℝ => u/η) atTop (𝓝 0) :=
            tendsto_const_nhds.div_atTop tendsto_id
          have hd : Tendsto (fun η : ℝ => u/η + d₁) atTop (𝓝 d₁) := by
            simpa only [zero_add] using ht.add_const d₁
          rw [hpower]
          refine hd.congr' ?_
          filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
          rw [Real.rpow_one]
          field_simp [hη.ne'] <;> ring
        · simpa only [hpower, Real.rpow_one, Bool.false_eq_true, if_false] using hrows v w
      · simpa only [if_neg hz] using hraw he
    cases post with
    | false => exact ⟨T,hT⟩
    | true =>
      obtain ⟨U,hU⟩ := E.probe_post_kets p hδ hq (row A β γ) T
      exact ⟨U, fun he => hU (hT he)⟩

/-- Convert an empirical reading in rate-normalized units to the two successive limits. -/
private theorem ProbeColumnKets.moment {E : Experiment H d B} {p : AbcdParam (H+1)}
    {a b : Fin B} {l : Fin (H+1)} {post : Bool} {e s : ℝ}
    (T : E.ProbeColumnKets p a b l post e) (F : Rows 4 → ℝ) (hF : Blocks.PLx F)
    (X : ℝ → Observable H d) (hX : ∀ η, 0 < η → ∀ n z,
      (∑ i, F (E.probeColumnSample p a b l post η e z i)) / n = X η n z / η^s) :
    let G := fun w : Rows 3 => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2
    Integrable G (Programs.stdPi 3) ∧ ProbeMoment X s (∫ w, G w ∂Programs.stdPi 3) := by
  let m := fun η => ((∫ w, F ((T.half true).row η w) ∂Programs.stdPi 3) +
    (∫ w, F ((T.half false).row η w) ∂Programs.stdPi 3)) / 2
  obtain ⟨ip,hp⟩ := (T.half true).test_limit hF
  obtain ⟨im,hm⟩ := (T.half false).test_limit hF
  refine ⟨(ip.add im).div_const 2, fun η => m η * η^s, ?_, ?_⟩
  · intro η hη
    filter_upwards [T.width η hη F hF] with z hz
    simp only [hX η hη] at hz
    have h := hz.mul_const (η^s)
    simpa only [sub_mul, div_mul_cancel₀ _ (Real.rpow_pos_of_pos hη s).ne', zero_mul, m] using h
  · dsimp only
    rw [integral_div, integral_add ip im]
    refine ((hp.add hm).div_const 2).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    exact (mul_div_cancel_right₀ (m η) (Real.rpow_pos_of_pos hη s).ne').symm

/-- A common rate divisor commutes with the empirical row mean. -/
private theorem probe_scaled_mean {n : ℕ} {c : ℝ} {f g : Fin n → ℝ} (h : ∀ i, f i = g i / c) :
    (∑ i, f i) / n = ((∑ i, g i) / n) / c := by
  simp_rw [h]
  rw [← Finset.sum_div, div_right_comm]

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
          ProbeMoment (E.probeLayerPair p a l back g) (probePower p δ l) (∫ w, G w ∂Programs.stdPi 3)) ∧
      (∀ post : Bool, ∃ other : ℝ, 0 ≤ other ∧
        let G := R.squareTest E.φ δ post
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (fun η => E.featureSize p post (singleProbe a η) 1 l)
            (2 * (if post then probePower p δ l else probePower p δ l / δ))
            (other + (∫ w, G w ∂Programs.stdPi 3) / B)) := by
  classical
  obtain ⟨R,hR,raw⟩ := E.probe_column_kets p hi hg hb a ha δ hδ l hl prev
  have hpow : 0 < probePower p δ l := by
    obtain ⟨j,hjl,hj⟩ := hl
    unfold probePower
    apply lt_of_lt_of_le _ (Finset.single_le_sum (f := fun i : Fin (H+1) =>
      if i ≤ l ∧ p.radius i.castSucc = 0 then δ^(l.val+1-i.val) else 0)
      (fun i _ => by
        split
        · exact pow_nonneg hδ.1.le _
        · exact le_rfl) (Finset.mem_univ j))
    show 0 < (if j ≤ l ∧ p.radius j.castSucc = 0 then δ^(l.val+1-j.val) else 0)
    rw [if_pos ⟨hjl,hj⟩]
    exact pow_pos hδ.1 (l.val+1-j.val)
  have cols (post b) : ∃ T : E.ProbeColumnKets p a b l post (probeColumnPower p δ l post),
      b = a → ∀ v w, (T.half v).limit w = R.signedLimit E.φ δ post v w := by
    obtain ⟨T,hT⟩ := raw post b
    exact ⟨T, fun h => E.probe_selected_limit R hδ hpow post T.half (hT h)⟩
  refine ⟨R,hR,?_,?_⟩
  · intro back g hg'
    obtain ⟨T,hT⟩ := cols true a
    let F := fun u : Rows 4 => if back then u 1 * u 3 else g (u 0) * u 2
    have hF : Blocks.PLx F := by
      cases back
      · have hcomp : Blocks.PLx (fun u : Rows 4 => g (u 0)) :=
          Blocks.PLx.comp_pl hg' (s := fun _ (u : Rows 4) => u 0) (fun _ => Blocks.PLx.coord 0)
        exact hcomp.mul (Blocks.PLx.coord 2)
      · exact (Blocks.PLx.coord 1).mul (Blocks.PLx.coord 3)
    have h := T.moment F hF (E.probeLayerPair p a l back g) (s := probePower p δ l) (by
      intro η hη n z
      unfold probeLayerPair
      apply probe_scaled_mean
      intro i
      cases back <;> simp [F, probeColumnSample, probeColumnPower, ite_apply, mul_div_assoc] <;>
        split_ifs <;> ring)
    have he : (fun w => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2) =
        R.pairTest E.φ δ back g := by
      funext w
      rw [hT rfl true w, hT rfl false w]
      cases back <;> simp [F, ProbeRow.signedLimit, ProbeRow.pairTest] <;> ring
    simpa only [he] using h
  · intro post
    let e := probeColumnPower p δ l post
    choose T hT using cols post
    let F := fun u : Rows 4 => u 2 ^ 2
    have hF : Blocks.PLx F := by
      simpa only [F, pow_two] using (Blocks.PLx.coord (2 : Fin 4)).mul (Blocks.PLx.coord 2)
    let G := fun b (w : Rows 3) => (F (((T b).half true).limit w) + F (((T b).half false).limit w)) / 2
    let c := fun b => ∫ w, G b w ∂Programs.stdPi 3
    let X := fun b η n (z : Draw H d n) =>
      (∑ i, E.feature post l (E.weights p (singleProbe a η) 1 z) i b ^ 2) / n
    have hcol (b : Fin B) : Integrable (G b) (Programs.stdPi 3) ∧ ProbeMoment (X b) (2*e) (c b) := by
      refine (T b).moment F hF (X b) (s := 2*e) ?_
      intro η hη n z
      apply probe_scaled_mean
      intro i
      change (_ / η^e)^2 = _ / η^(2*e)
      rw [two_mul, Real.rpow_add hη, div_pow, pow_two (η^e)]
    have hGa : G a = R.squareTest E.φ δ post := by
      funext w
      dsimp only [G]
      rw [hT a rfl true w, hT a rfl false w] <;> rfl
    have hc (b : Fin B) : 0 ≤ c b := integral_nonneg fun w =>
      div_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by norm_num)
    let other := (∑ b ∈ Finset.univ.erase a, c b) / (B : ℝ)
    have hsum : (∑ b, c b) / (B : ℝ) = other + (∫ w, R.squareTest E.φ δ post w ∂Programs.stdPi 3) / B := by
      rw [← Finset.sum_erase_add Finset.univ c (Finset.mem_univ a), add_div]
      exact congrArg (other + ·) (congrArg (fun f : Rows 3 → ℝ => (∫ w, f w ∂Programs.stdPi 3) / B) hGa)
    refine ⟨other, div_nonneg (Finset.sum_nonneg fun b _ => hc b) (Nat.cast_nonneg B),
      hGa ▸ (hcol a).1, ?_⟩
    choose m hw hr using fun b => (hcol b).2
    refine ⟨fun η => (∑ b, m b η) / B, ?_, ?_⟩
    · intro η hη
      have hwidth := ae_all_iff.2 (fun b => hw b η hη)
      filter_upwards [hwidth] with z hz
      have h := (tendsto_finsetSum Finset.univ fun b _ => hz b).div_const (B : ℝ)
      have hx (n : ℕ) : E.featureSize p post (singleProbe a η) 1 l n (z n) =
          (∑ b, X b η n (z n)) / B := by
        simp only [featureSize, featureEnergy, X, ← Finset.sum_div, div_div]
        rw [Finset.sum_comm]
      simpa only [hx, Finset.sum_sub_distrib, sub_div, Finset.sum_const_zero, zero_div] using h
    · rw [← hsum]
      have h := (tendsto_finsetSum Finset.univ fun b _ => hr b).div_const (B : ℝ)
      refine h.congr fun η => ?_
      simp only [← Finset.sum_div, div_right_comm (∑ b, m b η) (η^(2*e)) (B : ℝ)]
      rfl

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

/-- A fixed polynomial costs an arbitrarily small width power on a sufficiently small cube. -/
private theorem polynomial_cube (C : ℝ) (hC : 0 ≤ C) (k : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ e : ℝ, 0 < e ∧ ∀ᶠ n : ℕ in atTop, C * (1 + 2 * (n : ℝ) ^ e) ^ k ≤ (n : ℝ) ^ b := by
  let e := b / ((k : ℝ) + 1)
  have hd : 0 < (k : ℝ) + 1 := by positivity
  have he : 0 < e := div_pos hb hd
  refine ⟨e, he, ?_⟩
  have hc := ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (C * 3 ^ k)
  filter_upwards [hc, eventually_ge_atTop (1 : ℕ)] with n hn hn₁
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := Real.one_le_rpow h₁ he.le
  have hexp : e + e * (k : ℝ) = b := by
    rw [show e + e * (k : ℝ) = e * ((k : ℝ) + 1) by ring]
    exact div_mul_cancel₀ _ hd.ne'
  calc
    _ ≤ C * (3 * (n : ℝ) ^ e) ^ k :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) k) hC
    _ = (C * 3 ^ k) * ((n : ℝ) ^ e) ^ k := by rw [mul_pow, mul_assoc]
    _ ≤ (n : ℝ) ^ e * ((n : ℝ) ^ e) ^ k := mul_le_mul_of_nonneg_right hn (by positivity)
    _ = _ := by
      rw [← Real.rpow_mul_natCast (Nat.cast_nonneg n), ← Real.rpow_add (zero_lt_one.trans_le h₁), hexp]

/-- A finite family can share one cube, one exceptional event and a fixed error budget. -/
private theorem common_cube_rate {ι X : Type*} [Fintype ι] [Nonempty ι] (size : X → ℝ)
    (err : ι → (n : ℕ) → Draw H d n → X → ℝ) {C : ℝ} (hC : 0 < C)
    (h : ∀ i, ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ x, size x ≤ (n : ℝ) ^ e → err i n (z n) x ≤ (n : ℝ) ^ (-e)) :
    ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ i x,
      size x ≤ (n : ℝ) ^ e → err i n (z n) x ≤ (n : ℝ) ^ (-e) / C := by
  classical
  choose u hu hh using h
  let m := Finset.univ.inf' Finset.univ_nonempty u
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty u
  have hm : 0 < m := by
    rw [show m = u j from hj]
    exact hu j
  have he := half_pos hm
  refine ⟨m/2, he, ?_⟩
  have hc := ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop C
  filter_upwards [ae_all_iff.2 hh] with z hz
  filter_upwards [Filter.eventually_all.2 hz, hc, eventually_ge_atTop (1 : ℕ)] with n hn hnC hn₁
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  intro i x hx
  have hmi : m ≤ u i := Finset.inf'_le u (Finset.mem_univ i)
  apply (le_div_iff₀ hC).2
  calc
    err i n (z n) x * C ≤ (n : ℝ) ^ (-u i) * C :=
      mul_le_mul_of_nonneg_right (hn i x (hx.trans
        (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)))) hC.le
    _ ≤ (n : ℝ) ^ (-m) * (n : ℝ) ^ (m/2) :=
      mul_le_mul (Real.rpow_le_rpow_of_exponent_le h₁ (neg_le_neg hmi)) hnC hC.le (by positivity)
    _ = _ := by rw [← Real.rpow_add (zero_lt_one.trans_le h₁), show -m + m/2 = -(m/2) by ring]

/-- The scalar rate applies to each fixed test of the physical Jacobian entries. -/
private theorem frozen_test_rate (l : Layer H) (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) :
    Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z =>
      layerSum (fun e => F (NT.baseTangent E.φ E.data 1 (z n) e)) l /
        (n : ℝ)^(2*NT.countExponent l) - ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) := by
  let S : Schedule B := ⟨0, fun _ _ _ => 0, fun _ _ => Blocks.PLx.const _⟩
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l F hF
  have hket := NT.jacobian_ket E.φ E.data (E.routine S) hs 1 l F hF A hA
  let X (n : ℕ) (z : (m : ℕ) → Draw H d m) : Draw H d n × Rows 0 := (z n, 0)
  have hm (n : ℕ) : Measurable (X n) := (measurable_pi_apply n).prodMk measurable_const
  have hμ (n : ℕ) : ((widthLaw H d).map (X n)).map Prod.fst = primitiveLaw H (d+1) n :=
    (Measure.map_map measurable_fst (hm n)).trans (Measure.infinitePi_map_eval _ n)
  have hzero : Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z => ‖(X n z).2‖) :=
    ae_of_all _ fun _ _ _ => by
      simp only [X, norm_zero, mul_zero]
      exact tendsto_const_nhds
  obtain ⟨L,k,hk⟩ := A.regular
  have ht : Limits.PLn A.test L k := hk
  have hr0 := Programs.OuterRate.nexort_scalar_rate_as A.program (widthLaw H d) X hm hμ hzero A.K
    (ht.comp_hom (AddMonoidHom.snd (Rows 0) (Rows (A.K+A.K))) norm_snd_le)
  have hr : Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z => A.eval (z n)-A.ket) := by
    refine hr0.mono fun z hz ε hε => ?_
    refine (hz ε hε).congr fun n => ?_
    rfl
  filter_upwards [hr] with z hz
  intro ε hε
  refine (hz ε hε).congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  rw [hA n hn, hket]

/-- Extend a PL test from a ball and pay for the discarded tail with one higher moment. -/
private theorem frozen_lipschitz_truncation {V : Type*} [NormedAddCommGroup V] {F : V → ℝ}
    {L R : ℝ} {k : ℕ} (hL : 0 ≤ L) (hF : Limits.PLn F L k) (h0 : F 0 = 0) (hR : 1 ≤ R) :
    ∃ G : V → ℝ, G 0 = 0 ∧ Limits.PLn G (L*(1+2*R)^k) 0 ∧
      ∀ x, |F x-G x| ≤ (L*(2^k+3^k)/R) * ‖x‖^(k+2) := by
  let s := {x : V | ‖x‖ ≤ R}
  let C := L*(1+2*R)^k
  have hRp := zero_lt_one.trans_le hR
  have hC : 0 ≤ C := mul_nonneg hL (pow_nonneg (by linarith) _)
  have hon : LipschitzOnWith ⟨C,hC⟩ F s := by
    apply lipschitzOnWith_iff_dist_le_mul.mpr
    intro x hx y hy
    rw [Real.dist_eq, dist_eq_norm]
    apply (hF x y).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left _ hL) (norm_nonneg _))
    apply pow_le_pow_left₀ (by positivity)
    change ‖x‖ ≤ R at hx
    change ‖y‖ ≤ R at hy
    linarith
  obtain ⟨G,hG,heq⟩ := hon.extend_real
  have hG0 : G 0 = 0 := (heq (show (0 : V) ∈ s by simpa [s] using hRp.le)).symm.trans h0
  refine ⟨G,hG0,fun x y => ?_,fun x => ?_⟩
  · have h := hG.dist_le_mul x y
    rw [Real.dist_eq, dist_eq_norm] at h
    refine h.trans_eq ?_
    simp only [pow_zero, mul_one]
    rfl
  · by_cases hx : x ∈ s
    · rw [heq hx, sub_self, abs_zero]
      positivity
    change ¬ ‖x‖ ≤ R at hx
    have hout : R ≤ ‖x‖ := (lt_of_not_ge hx).le
    have h₁ : |F x| ≤ L*(2*‖x‖)^k*‖x‖ := by
      have hh := hF x 0
      simp only [h0, sub_zero, norm_zero, add_zero] at hh
      exact hh.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith : 1+‖x‖ ≤ 2*‖x‖) _) hL) (norm_nonneg _))
    have h₂ : |G x| ≤ L*(3*‖x‖)^k*‖x‖ := by
      have hh : |G x| ≤ C * ‖x‖ := by
        have h := hG.dist_le_mul x 0
        rw [Real.dist_eq, dist_eq_norm] at h
        simp only [hG0, sub_zero] at h
        exact h
      exact hh.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by linarith : 0 ≤ 1+2*R) (by linarith : 1+2*R ≤ 3*‖x‖) _) hL) (norm_nonneg _))
    calc
      _ ≤ L*(2*‖x‖)^k*‖x‖ + L*(3*‖x‖)^k*‖x‖ := (abs_sub _ _).trans (add_le_add h₁ h₂)
      _ = L*(2^k+3^k)*‖x‖^(k+1) := by
        rw [mul_pow,mul_pow,pow_succ]
        ring
      _ ≤ (L*(2^k+3^k)/R) * ‖x‖^(k+2) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hRp, pow_succ ‖x‖ (k+1)]
        simpa only [mul_assoc] using mul_le_mul_of_nonneg_left hout
          (show 0 ≤ L*(2^k+3^k)*‖x‖^(k+1) by positivity)

/-- Positive layer counting preserves a pointwise absolute error bound. -/
private theorem frozen_sum_bound {n : ℕ} (l : Layer H) (z : Draw H d n)
    (F G W : NT.SiteValues 0 B → ℝ) (c : ℝ) (h : ∀ x, |F x-G x| ≤ c*W x) :
    let eval := fun U : NT.SiteValues 0 B → ℝ =>
      layerSum (fun e => U (NT.baseTangent E.φ E.data 1 z e)) l / (n : ℝ)^(2*NT.countExponent l)
    |eval F-eval G| ≤ c * eval W := by
  classical
  dsimp only
  rw [← sub_div, abs_div, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _), ← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  have sumBound {ι : Type} [Fintype ι] (u v w : ι → ℝ) (hu : ∀ i, |u i-v i| ≤ c*w i) :
      |(∑ i, u i) - ∑ i, v i| ≤ c * ∑ i, w i := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hu i)
  unfold layerSum
  split
  · exact sumBound _ _ _ fun i => sumBound _ _ _ fun j => h _
  · split
    · exact sumBound _ _ _ fun i => sumBound _ _ _ fun j => h _
    · exact sumBound _ _ _ fun i => h _

namespace FrozenGrid

open scoped Classical

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

private abbrev Nodes (ι : Type*) (m : ℕ) := ι → Fin (2 * (m + 1)^2 + 1)

private def radius (m : ℕ) : ℝ := (m : ℝ) + 1

private def point {m : ℕ} (j : Nodes ι m) (i : ι) : ℝ :=
  ((j i).val : ℝ) / radius m - radius m

private def tent {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) : ℝ :=
  max 0 (2 - radius m * ‖x - point j‖)

private def denom (m : ℕ) (x : ι → ℝ) : ℝ := max 1 (∑ j : Nodes ι m, tent j x)

private def bump {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) := tent j x / denom m x

private def count (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) : ℝ := Fintype.card (Nodes ι m)

private def slope (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) := radius m * (1 + count ι m)

/-- Level zero already covers the unit cube. -/
private theorem radius_one (m : ℕ) : 1 ≤ radius m := by simp [radius]

/-- The constant zero index is available in every dimension. -/
private theorem count_pos (m : ℕ) : 0 < count ι m := by
  letI : Nonempty (Nodes ι m) := ⟨fun _ => ⟨0, Nat.succ_pos _⟩⟩
  unfold count
  exact_mod_cast (Fintype.card_pos : 0 < Fintype.card (Nodes ι m))

/-- The lower cutoff keeps the normalized tents globally Lipschitz. -/
private theorem denom_one (m : ℕ) (x : ι → ℝ) : 1 ≤ denom m x := le_max_left _ _

/-- Each nonnegative tent contributes at most the total height. -/
private theorem bump_bounds {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) :
    0 ≤ bump j x ∧ bump j x ≤ 1 := by
  have hd := zero_lt_one.trans_le (denom_one m x)
  refine ⟨div_nonneg (le_max_left _ _) hd.le, (div_le_one hd).2 ?_⟩
  exact (Finset.single_le_sum (f := fun a => tent a x)
    (fun _ _ => le_max_left _ _) (Finset.mem_univ j)).trans (le_max_right _ _)

/-- Normalizing the tents costs at most one slope per grid node. -/
private theorem bump_lip {m : ℕ} (j : Nodes ι m) (x y : ι → ℝ) :
    |bump j x - bump j y| ≤ slope ι m * ‖x-y‖ := by
  classical
  have hr := zero_le_one.trans (radius_one m)
  have clip (a u v : ℝ) : |max a u - max a v| ≤ |u-v| := by
    rw [max_comm a u, max_comm a v]
    exact abs_max_sub_max_le_abs u v a
  have ht (a : Nodes ι m) : |tent a x - tent a y| ≤ radius m * ‖x-y‖ := by
    apply (clip 0 _ _).trans
    rw [show (2 - radius m * ‖x-point a‖) - (2 - radius m * ‖y-point a‖) =
      radius m * (‖y-point a‖ - ‖x-point a‖) by ring, abs_mul, abs_of_nonneg hr, abs_sub_comm]
    apply mul_le_mul_of_nonneg_left _ hr
    simpa only [sub_sub_sub_cancel_right] using abs_norm_sub_norm_le (x-point a) (y-point a)
  have hd : |denom m x - denom m y| ≤ count ι m * (radius m * ‖x-y‖) := by
    apply (clip 1 _ _).trans
    rw [← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => ht i).trans_eq
      (by simp [count, nsmul_eq_mul]))
  have hx := zero_lt_one.trans_le (denom_one m x)
  have hy := zero_lt_one.trans_le (denom_one m y)
  have hb := bump_bounds j y
  have he : (bump j x - bump j y) * denom m x =
      (tent j x - tent j y) + bump j y * (denom m y - denom m x) := by
    unfold bump
    field_simp [hx.ne', hy.ne']
    <;> ring
  calc
    _ ≤ |bump j x - bump j y| * denom m x := le_mul_of_one_le_right (abs_nonneg _) (denom_one m x)
    _ = |(bump j x - bump j y) * denom m x| := by rw [abs_mul, abs_of_pos hx]
    _ ≤ |tent j x - tent j y| + bump j y * |denom m x - denom m y| := by
      rw [he, abs_sub_comm (denom m x)]
      simpa only [abs_mul, abs_of_nonneg hb.1] using abs_add_le (tent j x - tent j y)
        (bump j y * (denom m y - denom m x))
    _ ≤ radius m * ‖x-y‖ + 1 * (count ι m * (radius m * ‖x-y‖)) :=
      add_le_add (ht j) (mul_le_mul hb.2 hd (abs_nonneg _) zero_le_one)
    _ = _ := by unfold slope; ring

/-- Centering the grid places all its nodes in the truncation cube. -/
private theorem point_norm {m : ℕ} (j : Nodes ι m) : ‖point j‖ ≤ radius m := by
  have hr := zero_lt_one.trans_le (radius_one m)
  apply (pi_norm_le_iff_of_nonneg hr.le).2
  intro i
  have h : (j i).val ≤ 2 * (m+1)^2 := Nat.le_of_lt_succ (j i).isLt
  have hc : ((j i).val : ℝ) ≤ 2 * (radius m)^2 := by
    unfold radius
    exact_mod_cast h
  rw [Real.norm_eq_abs, abs_le]
  constructor
  · dsimp [point]
    linarith [div_nonneg (Nat.cast_nonneg (j i).val) hr.le]
  · change ((j i).val : ℝ) / radius m - radius m ≤ radius m
    have := (div_le_iff₀ hr).2 (show ((j i).val : ℝ) ≤ (2*radius m)*radius m by nlinarith)
    linarith

/-- Rounding down each translated coordinate finds a tent of height at least one. -/
private theorem tent_cover (m : ℕ) (x : ι → ℝ) (hx : ‖x‖ ≤ radius m) :
    1 ≤ ∑ j : Nodes ι m, tent j x := by
  classical
  let r := radius m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have hcoord (i : ι) : |x i| ≤ r := (norm_le_pi_norm x i).trans hx
  let u := fun i => (x i + r)*r
  have hu (i) : 0 ≤ u i := mul_nonneg (by linarith [(abs_le.mp (hcoord i)).1]) hr.le
  have htop (i) : u i ≤ 2*r^2 := by
    calc
      _ ≤ (r+r)*r := mul_le_mul_of_nonneg_right (add_le_add (abs_le.mp (hcoord i)).2 le_rfl) hr.le
      _ = _ := by ring
  let j : Nodes ι m := fun i => ⟨⌊u i⌋₊, by
    apply Nat.lt_succ_of_le
    have h : (⌊u i⌋₊ : ℝ) ≤ 2*r^2 := (Nat.floor_le (hu i)).trans (htop i)
    dsimp [r, radius] at h
    exact_mod_cast h⟩
  have hnear : ‖x - point j‖ ≤ 1/r := by
    apply (pi_norm_le_iff_of_nonneg (by positivity : 0 ≤ 1/r)).2
    intro i
    change |x i - ((⌊u i⌋₊ : ℝ)/r - r)| ≤ 1/r
    have he : x i - ((⌊u i⌋₊ : ℝ)/r - r) = (u i - ⌊u i⌋₊)/r := by
      dsimp [u]
      field_simp [hr.ne']
      <;> ring
    rw [he, abs_div, abs_of_pos hr]
    apply div_le_div_of_nonneg_right _ hr.le
    rw [abs_le]
    have ha := Nat.floor_le (hu i)
    have hb := Nat.lt_floor_add_one (u i)
    constructor <;> linarith
  have hmul := mul_le_mul_of_nonneg_left hnear hr.le
  rw [mul_one_div_cancel hr.ne'] at hmul
  exact (show 1 ≤ tent j x from (by dsimp [tent]; exact le_max_of_le_right (by linarith))).trans
    (Finset.single_le_sum (f := fun a => tent a x) (fun _ _ => le_max_left _ _) (Finset.mem_univ j))

/-- Interpolation on the cube has mesh error inside and a second-moment bound outside. -/
private theorem approximation (m : ℕ) {F : (ι → ℝ) → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (h0 : F 0 = 0) (hF : Limits.PLn F L 0) (x : ι → ℝ) :
    |F x - ∑ j : Nodes ι m, F (point j) * bump j x| ≤
      (2*L/radius m) * (1+‖x‖^2) := by
  classical
  let r := radius m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have lip (u v) : |F u - F v| ≤ L*‖u-v‖ := by simpa using hF u v
  have growth (v) : |F v| ≤ L*‖v‖ := by simpa [h0] using lip v 0
  have hd := zero_lt_one.trans_le (denom_one m x)
  have hsum : ∑ j : Nodes ι m, bump j x ≤ 1 := by
    simp only [bump, ← Finset.sum_div]
    exact (div_le_one hd).2 (le_max_right _ _)
  by_cases hx : ‖x‖ ≤ r
  · have hone : ∑ j : Nodes ι m, bump j x = 1 := by
      have hcov := tent_cover m x hx
      simp only [bump, ← Finset.sum_div, denom, max_eq_right hcov, div_self (zero_lt_one.trans_le hcov).ne']
    have hb (j : Nodes ι m) : |(F x - F (point j)) * bump j x| ≤ (2*L/r)*bump j x := by
      by_cases hz : bump j x = 0
      · simp [hz]
      have hnon : 0 ≤ tent j x := le_max_left _ _
      have ht : 0 < tent j x := lt_of_le_of_ne hnon (fun he => hz (by simp [bump, ← he]))
      have hnear : ‖x-point j‖ ≤ 2/r := by
        apply (le_div_iff₀ hr).2
        have := (lt_max_iff.mp ht).resolve_left (lt_irrefl _)
        linarith only [this, mul_comm (radius m) ‖x-point j‖]
      rw [abs_mul, abs_of_nonneg (bump_bounds j x).1]
      apply mul_le_mul_of_nonneg_right _ (bump_bounds j x).1
      exact (lip x _).trans ((mul_le_mul_of_nonneg_left hnear hL).trans_eq (by ring))
    calc
      _ = |∑ j : Nodes ι m, (F x-F (point j))*bump j x| := by
        simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hone, mul_one]
      _ ≤ ∑ j : Nodes ι m, (2*L/r)*bump j x :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hb j)
      _ = 2*L/r := by rw [← Finset.mul_sum, hone, mul_one]
      _ ≤ _ := le_mul_of_one_le_right (by positivity) (by nlinarith [sq_nonneg ‖x‖])
  · have ha : |∑ j : Nodes ι m, F (point j)*bump j x| ≤ L*r := by
      calc
        _ ≤ ∑ j : Nodes ι m, |F (point j)*bump j x| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ j : Nodes ι m, (L*r)*bump j x := Finset.sum_le_sum fun j _ => by
          rw [abs_mul, abs_of_nonneg (bump_bounds j x).1]
          exact mul_le_mul_of_nonneg_right ((growth _).trans (mul_le_mul_of_nonneg_left (point_norm j) hL))
            (bump_bounds j x).1
        _ ≤ _ := by rw [← Finset.mul_sum]; simpa using mul_le_mul_of_nonneg_left hsum (mul_nonneg hL hr.le)
    calc
      _ ≤ L*‖x‖ + L*r := (abs_sub _ _).trans (add_le_add (growth x) ha)
      _ ≤ L*(2*‖x‖) := by nlinarith [mul_le_mul_of_nonneg_left (le_of_not_ge hx) hL]
      _ ≤ _ := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hr]
        have h := mul_le_mul_of_nonneg_left (le_of_not_ge hx) (norm_nonneg x)
        nlinarith [mul_le_mul_of_nonneg_left h hL]

private abbrev Bits (ι : Type*) := (Σ m, Nodes ι m) → Bool

private def budget (m : ℕ) := 1 / (radius m)^2

private def weight (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) :=
  budget m / (count ι m * (1 + slope ι m))

/-- Every probe coefficient can be recovered by division. -/
private theorem weight_pos (m : ℕ) : 0 < weight ι m := by
  have hr := zero_lt_one.trans_le (radius_one m)
  have hc := count_pos (ι := ι) m
  dsimp [weight, budget, slope]
  positivity

/-- The inverse-square level budgets have finite sum. -/
private theorem budget_sum : Summable budget := by
  have h := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 (by norm_num : 1 < 2))
  refine h.congr fun n => ?_
  simp [budget, radius]

private def term (s : Bits ι) (m : ℕ) (x : ι → ℝ) :=
  weight ι m * ∑ j : Nodes ι m, if s ⟨m,j⟩ then bump j x else 0

private def probe (s : Bits ι) (x : ι → ℝ) := ∑' m, term s m x

/-- The same summable budget controls the values and the slopes of the whole series. -/
private theorem term_bounds (s : Bits ι) (m : ℕ) (x y : ι → ℝ) :
    |term s m x| ≤ budget m ∧ |term s m x - term s m y| ≤ budget m * ‖x-y‖ := by
  classical
  let A := slope ι m
  let N := count ι m
  let w := weight ι m
  have hr := zero_lt_one.trans_le (radius_one m)
  have hN : 0 < N := count_pos m
  have ha : 0 ≤ A := mul_nonneg hr.le (by linarith)
  have hw : 0 < w := weight_pos m
  have hbudget : w * (N*(1+A)) = budget m :=
    div_mul_cancel₀ _ (mul_pos hN (by linarith)).ne'
  have hver (z : ι → ℝ) (j : Nodes ι m) : |if s ⟨m,j⟩ then bump j z else 0| ≤ 1 := by
    split
    · simpa [abs_of_nonneg (bump_bounds j z).1] using (bump_bounds j z).2
    · norm_num
  constructor
  · unfold term
    rw [abs_mul, abs_of_pos hw]
    calc
      _ ≤ w * ∑ j : Nodes ι m, (1 : ℝ) := mul_le_mul_of_nonneg_left
        ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hver x j)) hw.le
      _ = w*N := by simp [N, count]
      _ ≤ _ := by nlinarith [mul_nonneg (mul_nonneg hw.le hN.le) ha]
  · unfold term
    rw [← mul_sub, abs_mul, abs_of_pos hw, ← Finset.sum_sub_distrib]
    have hdiff (j : Nodes ι m) :
        |(if s ⟨m,j⟩ then bump j x else 0) - (if s ⟨m,j⟩ then bump j y else 0)| ≤ A * ‖x-y‖ := by
      cases h : s ⟨m,j⟩ <;> simp only [h, Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
      · exact mul_nonneg ha (norm_nonneg _)
      · exact bump_lip j x y
    calc
      _ ≤ w * ∑ _ : Nodes ι m, A * ‖x-y‖ := mul_le_mul_of_nonneg_left
        ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hdiff j)) hw.le
      _ = (w*N*A)*‖x-y‖ := by simp [N, count, nsmul_eq_mul] <;> ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by nlinarith [mul_nonneg hw.le hN.le]) (norm_nonneg _)

/-- The level budgets dominate the probe series at each site. -/
private theorem term_sum (s : Bits ι) (x : ι → ℝ) : Summable (fun m => term s m x) :=
  budget_sum.of_norm_bounded fun m => (term_bounds s m x x).1

/-- The probes share an integrable constant envelope under every finite tangent law. -/
private theorem probe_bound (s : Bits ι) (x : ι → ℝ) : ‖probe s x‖ ≤ ∑' m, budget m :=
  (norm_tsum_le_tsum_norm ((term_sum s x).norm)).trans
    (((term_sum s x).norm).tsum_le_tsum (fun m => (term_bounds s m x x).1) budget_sum)

/-- Summing the slope budgets gives a single admissible site test for each mask. -/
private theorem probe_lip (s : Bits ι) : Limits.PLn (probe s) (∑' m, budget m) 0 := by
  intro x y
  simp only [probe, pow_zero, mul_one, ← (term_sum s x).tsum_sub (term_sum s y)]
  have h := (term_sum s x).sub (term_sum s y)
  calc
    _ ≤ ∑' m, ‖term s m x - term s m y‖ := norm_tsum_le_tsum_norm h.norm
    _ ≤ ∑' m, budget m * ‖x-y‖ := h.norm.tsum_le_tsum (fun m => (term_bounds s m x y).2)
      (budget_sum.mul_right _)
    _ = _ := tsum_mul_right

/-- Finite masked sums are jointly measurable in the mask and the site. -/
private theorem measurable_probe : Measurable (fun v : Bits ι × (ι → ℝ) => probe v.1 v.2) := by
  classical
  have hb {m} (j : Nodes ι m) : Measurable (bump j) := by
    have h : Limits.PLn (bump j) (slope ι m) 0 := fun x y => by simpa using bump_lip j x y
    exact h.continuous.measurable
  apply Measurable.tsum
  intro m
  apply Measurable.const_mul
  apply Finset.measurable_sum
  intro j _
  exact Measurable.ite (measurableSet_eq_fun
    ((measurable_pi_apply (⟨m,j⟩ : Σ m, Nodes ι m)).comp measurable_fst)
    measurable_const) ((hb j).comp measurable_snd) measurable_const

private def flip {J : Type*} (i : J) (s : J → Bool) (j : J) :=
  if j = i then !(s j) else s j

/-- Switching on one coefficient changes the probe by precisely that weighted tent. -/
private theorem probe_flip (s : Bits ι) (m : ℕ) (j : Nodes ι m)
    (hoff : s ⟨m,j⟩ = false) (x : ι → ℝ) :
    probe (flip ⟨m,j⟩ s) x - probe s x = weight ι m * bump j x := by
  classical
  rw [probe, probe, ← (term_sum _ x).tsum_sub (term_sum _ x)]
  trans ∑' a : ℕ, if a = m then weight ι m * bump j x else 0
  · apply tsum_congr
    intro a
    by_cases h : a = m
    · subst a
      simp only [if_pos rfl, term, ← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      rw [Finset.sum_eq_single j]
      · simp [flip, hoff]
      · intro b _ hb
        have hn : (Sigma.mk m b : Σ t, Nodes ι t) ≠ ⟨m,j⟩ := by simpa using hb
        simp [flip, hn]
      · simp
    · simp only [if_neg h, term, ← mul_sub, ← Finset.sum_sub_distrib]
      have hn (b : Nodes ι a) : (Sigma.mk a b : Σ t, Nodes ι t) ≠ ⟨m,j⟩ :=
        fun he => h (congrArg Sigma.fst he)
      simp [flip, hn]
  · simp

private def coin : Measure Bool :=
  (2 : ℝ≥0∞)⁻¹ • (Measure.dirac true + Measure.dirac false)

private instance : IsProbabilityMeasure coin :=
  ⟨by norm_num [coin, Measure.smul_apply, smul_eq_mul, ENNReal.inv_two_add_inv_two]⟩

private def coins (J : Type*) : Measure (J → Bool) := Measure.infinitePi fun _ => coin

private instance (J : Type*) : IsProbabilityMeasure (coins J) := by unfold coins; infer_instance

/-- Complementing one fair bit preserves the entire product law. -/
private theorem flip_preserves {J : Type*} (i : J) :
    MeasurePreserving (flip i) (coins J) (coins J) := by
  let f (j : J) (b : Bool) := if j = i then !b else b
  have hf (j : J) : Measurable (f j) := measurable_of_countable _
  have hnot : Measurable Bool.not := measurable_of_countable _
  have he (j : J) : coin.map (f j) = coin := by
    by_cases hj : j = i
    · have h : f j = Bool.not := by funext b; simp [f, hj]
      rw [h]
      simp [coin, Measure.map_smul, Measure.map_add, Measure.map_dirac, hnot, hnot.aemeasurable, add_comm]
    · have h : f j = id := by funext b; simp [f, hj]
      rw [h, Measure.map_id]
  exact ⟨measurable_pi_iff.2 (fun j => (hf j).comp (measurable_pi_apply j)),
    (Measure.infinitePi_map_pi (fun _ : J => coin) hf).trans (by simp only [he, coins])⟩

/-- A set containing more than half of the masks contains both ends of an edge in each direction. -/
private theorem good_flip {J : Type*} {A : Set (J → Bool)} (hA : MeasurableSet A)
    (hm : (1/2 : ℝ≥0∞) < coins J A) (i : J) :
    ∃ s, s i = false ∧ s ∈ A ∧ flip i s ∈ A := by
  classical
  let P := coins J
  have hp := flip_preserves i
  have he : P (flip i ⁻¹' A) = P A := by
    rw [← Measure.map_apply hp.measurable hA, hp.map_eq]
  have hn : ∃ s ∈ A, flip i s ∈ A := by
    by_contra! h
    have hd : Disjoint A (flip i ⁻¹' A) := Set.disjoint_left.2 fun s hs ht => h s hs ht
    have hle := prob_le_one (μ := P) (s := A ∪ (flip i ⁻¹' A))
    rw [measure_union hd (hp.measurable hA), he] at hle
    have hlt : (1/2 : ℝ≥0∞) + 1/2 < P A + P A := ENNReal.add_lt_add hm hm
    rw [ENNReal.add_halves] at hlt
    exact hlt.not_ge hle
  obtain ⟨s, hs, hflip⟩ := hn
  cases hi : s i with
  | false => exact ⟨s, hi, hs, hflip⟩
  | true =>
    refine ⟨flip i s, by simp [flip, hi], hflip, ?_⟩
    have hinv : flip i (flip i s) = s := by
      funext j
      by_cases hj : j = i <;> simp [flip, hj]
    rwa [hinv]

/-- Fubini supplies one width cutoff for extracting every coordinate of a random probe. -/
private theorem simultaneous_flips {J Z : Type*} [MeasurableSpace Z]
    (μ : Measure Z) [IsProbabilityMeasure μ] (err : ℕ → (J → Bool) × Z → ℝ) (a : ℕ → ℝ)
    (hmeas : ∀ n, Measurable (err n)) (h : ∀ s, ∀ᵐ z ∂μ, ∀ᶠ n in atTop, |err n (s,z)| ≤ a n) :
    ∀ᵐ z ∂μ, ∀ᶠ n in atTop, ∀ i : J, ∃ s, s i = false ∧
      |err n (s,z)| ≤ a n ∧ |err n (flip i s,z)| ≤ a n := by
  classical
  let good (p : (J → Bool) × Z) := ∃ N : ℕ, ∀ n ≥ N, |err n p| ≤ a n
  have hg : MeasurableSet {p | good p} := by
    simp only [good, Set.setOf_exists, Set.setOf_forall]
    exact MeasurableSet.iUnion fun N => MeasurableSet.iInter fun n => MeasurableSet.iInter fun _ =>
      measurableSet_le (hmeas n).abs measurable_const
  have hsg : ∀ᵐ s ∂coins J, ∀ᵐ z ∂μ, good (s,z) := ae_of_all _ fun s =>
    (h s).mono fun _ hn => eventually_atTop.1 hn
  filter_upwards [(Measure.ae_ae_comm (p := fun s z => good (s,z)) hg).1 hsg] with z hz
  let A (N : ℕ) := {s : J → Bool | ∀ n ≥ N, |err n (s,z)| ≤ a n}
  have hm (N) : MeasurableSet (A N) := by
    simp only [A, Set.setOf_forall]
    exact MeasurableSet.iInter fun n => MeasurableSet.iInter fun _ =>
      measurableSet_le ((hmeas n).comp (measurable_id.prodMk measurable_const)).abs measurable_const
  have hmono : Monotone A := fun _ _ hNM _ hs n hn => hs n (hNM.trans hn)
  have hunion : coins J (⋃ N, A N) = 1 := by
    have hmem : ∀ᵐ s ∂coins J, s ∈ ⋃ N, A N := hz.mono fun s hs => Set.mem_iUnion.2 hs
    exact (mem_ae_iff_prob_eq_one (MeasurableSet.iUnion hm)).1 hmem
  have ht := tendsto_measure_iUnion_atTop (μ := coins J) hmono
  rw [hunion] at ht
  obtain ⟨N,hN⟩ := (ht.eventually (Ioi_mem_nhds (by norm_num : (1/2 : ℝ≥0∞) < 1))).exists
  filter_upwards [eventually_ge_atTop N] with n hn
  intro i
  obtain ⟨s, hs, hs₁, hs₂⟩ := good_flip (hm N) hN i
  exact ⟨s, hs, hs₁ n hn, hs₂ n hn⟩

/-- The cost of recovering a whole grid grows polynomially in its radius. -/
private theorem grid_cost :
    ∃ (K : ℝ) (p : ℕ), 0 ≤ K ∧ ∀ m, 2 * radius m * count ι m / weight ι m ≤ K*(radius m)^p := by
  let D := Fintype.card ι
  refine ⟨6*(3:ℝ)^(D*3), 4+2*(D*3), by positivity, ?_⟩
  intro m
  let r := radius m
  let N := count ι m
  have hr : 1 ≤ r := radius_one m
  have hrp : 0 < r := zero_lt_one.trans_le hr
  have hN : 1 ≤ N := by
    have h := count_pos (ι := ι) m
    change 0 < ((Fintype.card (Nodes ι m) : ℕ) : ℝ) at h
    have h' : 0 < Fintype.card (Nodes ι m) := by exact_mod_cast h
    change (1 : ℝ) ≤ (Fintype.card (Nodes ι m) : ℝ)
    exact_mod_cast (Nat.succ_le_of_lt h')
  have hNp := zero_lt_one.trans_le hN
  have hform : N = (2*r^2+1)^D := by simp [N, count, Nodes, Fintype.card_fun, r, radius, D]
  have hN' : N ≤ (3*r^2)^D := by
    rw [hform]
    exact pow_le_pow_left₀ (by positivity) (by nlinarith [sq_nonneg (r-1)]) _
  have hs : 1 + r*(1+N) ≤ 3*r*N := by
    nlinarith [mul_le_mul_of_nonneg_left hN hrp.le, mul_le_mul_of_nonneg_right hr (zero_le_one.trans hN)]
  have hs' : 0 < 1+r*(1+N) := by positivity
  calc
    _ = (2*r^3*N^2)*(1+r*(1+N)) := by
      change 2*r*N / ((1/r^2)/(N*(1+r*(1+N)))) = _
      field_simp [hrp.ne', (zero_lt_one.trans_le hN).ne', hs'.ne']
      <;> ring
    _ ≤ (2*r^3*N^2)*(3*r*N) := mul_le_mul_of_nonneg_left hs (by positivity)
    _ = 6*r^4*N^3 := by ring
    _ ≤ 6*r^4*((3*r^2)^D)^3 := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (zero_le_one.trans hN) hN' _) (by positivity)
    _ = _ := by simp only [pow_add, pow_mul, mul_pow]; ring

end FrozenGrid

section

open FrozenGrid

open private edgeAverage tangent_isFiniteMeasure from TensorEngine.Proofs.TP4bLimits.NT.Limit

/-- The empirical reading is linear in the site test, including both indices of a square layer. -/
private def frozenEval (l : Layer H) {n : ℕ} (z : Draw H d n) : (NT.SiteValues 0 B → ℝ) →ₗ[ℝ] ℝ :=
  (edgeAverage l).comp (LinearMap.pi fun e => LinearMap.proj (NT.baseTangent (T := 0) E.φ E.data 1 z e))

/-- Dropping the scalar rate factor gives the population reading of a fixed test. -/
private theorem frozen_limit (l : Layer H) (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.frozenEval l (z n) F) atTop
      (𝓝 (∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l)) := by
  filter_upwards [E.frozen_test_rate l F hF] with z hz
  let I := ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l
  have h : Tendsto (fun n => E.frozenEval l (z n) F - I) atTop (𝓝 0) := by
    have h := hz (1/2) (by norm_num)
    simp only [sub_self, Real.rpow_zero, one_mul] at h
    exact h
  simpa only [sub_add_cancel, zero_add] using h.add_const I

/-- The site vector of each edge is measurable before choosing a test. -/
private theorem measurable_frozen_site {n : ℕ} (e : Edge H d n) :
    Measurable (fun z : Draw H d n => NT.baseTangent (T := 0) E.φ E.data 1 z e) := by
  let p := AbcdParam.ntp (H+1)
  have hpre := fun k a i => E.measurable_initial_preact p (n := n) k a i
  obtain ⟨C,k,hder⟩ := E.activation.derivative
  have hd : Measurable (deriv E.φ) :=
    (hder.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  have hup (a : Fin B) (k : ℕ) (i : Fin n) :
      Measurable (fun z : Draw H d n => upstream E.φ E.data (initial p z) k a i) := by
    induction k generalizing i with
    | zero => exact measurable_initial_edge p (.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, hk, ↓reduceDIte, Ops.linearT_apply, mul_one]
        exact Finset.measurable_sum _ fun j _ => ((ih j).mul (hd.comp (hpre (H-k) a j))).mul
          (measurable_initial_edge p (.middle ⟨H-1-k, by omega⟩ j i))
      · simp [upstream, hk]
  apply measurable_pi_iff.2
  intro a
  simp only [NT.baseTangent, one_pow, one_mul]
  apply Measurable.const_mul
  have hs (k : ℕ) (i : Fin n) := (hup a.2 (H-k) i).mul (hd.comp (hpre k a.2 i))
  have hφ := E.activation.diff.continuous.measurable
  cases e with
  | input i j => exact (hs 0 i).mul_const _
  | middle k i j => exact (hs (k.val+1) i).mul (hφ.comp (hpre k.val a.2 j))
  | output j => exact hφ.comp (hpre H a.2 j)

/-- Scalar rates for the mask and its one-bit flip control every weighted grid coefficient. -/
private theorem frozen_grid_rate (l : Layer H) :
    ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ m (j : Nodes (NT.Site 0 B) m),
      weight (NT.Site 0 B) m * |E.frozenEval l (z n) (bump j) -
        ∫ v, bump j v ∂NT.tangent H 0 E.φ E.data 1 l| ≤ 2*(n : ℝ)^(-(1/4 : ℝ)) := by
  classical
  let μ := NT.tangent H 0 E.φ E.data 1 l
  letI : IsFiniteMeasure μ := tangent_isFiniteMeasure E.φ E.data l
  let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂μ
  let Z := (n : ℕ) → Draw H d n
  let err (n : ℕ) (p : Bits (NT.Site 0 B) × Z) := E.frozenEval l (p.2 n) (probe p.1) - I (probe p.1)
  have hm (n) : Measurable (err n) := by
    have hproj : Measurable (fun p : Bits (NT.Site 0 B) × Z => p.2 n) :=
      (measurable_pi_apply n).comp measurable_snd
    have hsite (e : Edge H d n) := (E.measurable_frozen_site e).comp hproj
    have hterm (e : Edge H d n) := measurable_probe.comp (measurable_fst.prodMk (hsite e))
    apply Measurable.sub
    · change Measurable (fun p : Bits (NT.Site 0 B) × Z =>
        layerSum (fun e => probe p.1 (NT.baseTangent E.φ E.data 1 (p.2 n) e)) l / _)
      apply Measurable.div_const
      unfold layerSum
      split
      · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hterm (.input i j)
      · split
        · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hterm (.middle _ i j)
        · exact Finset.measurable_sum _ fun j _ => hterm (.output j)
    · exact (measurable_probe.stronglyMeasurable.integral_prod_right' (ν := μ)).measurable.comp measurable_fst
  have hfixed (s : Bits (NT.Site 0 B)) : ∀ᵐ z ∂widthLaw H d, ∀ᶠ n in atTop,
      |err n (s,z)| ≤ (n : ℝ)^(-(1/4 : ℝ)) := by
    filter_upwards [E.frozen_test_rate l (probe s) ⟨_,_,probe_lip s⟩] with z hz
    have ht := (tendsto_zero_iff_abs_tendsto_zero _).1 (hz (1/4) (by norm_num))
    filter_upwards [ht.eventually (Iio_mem_nhds zero_lt_one), eventually_gt_atTop (0 : ℕ)] with n hn hn₀
    have hp : 0 < (n : ℝ) := by exact_mod_cast hn₀
    change |(n : ℝ)^((1/2:ℝ)-1/4) * err n (s,z)| < 1 at hn
    rw [show (1/2:ℝ)-1/4 = 1/4 by norm_num, abs_mul, abs_of_pos (Real.rpow_pos_of_pos hp _)] at hn
    rw [Real.rpow_neg hp.le, ← one_div]
    exact (le_div_iff₀ (Real.rpow_pos_of_pos hp _)).2 (by simpa only [mul_comm] using hn.le)
  have hf := simultaneous_flips (widthLaw H d) err _ hm hfixed
  have hint (s : Bits (NT.Site 0 B)) : Integrable (probe s) μ :=
    Integrable.of_bound (probe_lip s).continuous.measurable.aestronglyMeasurable _ (ae_of_all _ (probe_bound s))
  filter_upwards [hf] with z hz
  filter_upwards [hz] with n hn
  intro m j
  obtain ⟨s, hs, h₁, h₂⟩ := hn ⟨m,j⟩
  let t := flip ⟨m,j⟩ s
  let w := weight (NT.Site 0 B) m
  have he : probe t - probe s = w • bump j := funext (probe_flip s m j hs)
  have heval := congrArg (E.frozenEval l (z n)) he
  simp only [map_sub, map_smul, smul_eq_mul] at heval
  have hI : I (probe t) - I (probe s) = w * I (bump j) := by
    change (∫ x, probe t x ∂μ) - (∫ x, probe s x ∂μ) = _
    rw [← integral_sub (hint t) (hint s)]
    change (∫ x, (probe t - probe s) x ∂μ) = _
    rw [he]
    exact integral_const_mul _ _
  have hid : w * (E.frozenEval l (z n) (bump j) - I (bump j)) = err n (t,z) - err n (s,z) := by
    dsimp only [err]
    linarith only [heval, hI]
  calc
    _ = |w * (E.frozenEval l (z n) (bump j) - I (bump j))| := by
      rw [abs_mul, abs_of_pos (weight_pos (ι := NT.Site 0 B) m)]
    _ = |err n (t,z) - err n (s,z)| := congrArg abs hid
    _ ≤ _ := (abs_sub _ _).trans ((add_le_add h₂ h₁).trans_eq (two_mul _).symm)

/-- A growing grid balances interpolation, the second-moment tail and the scalar rate. -/
private theorem frozen_lipschitz_rate (l : Layer H) :
    ∃ b : ℝ, 0 < b ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (F : NT.SiteValues 0 B → ℝ) (L : ℝ), 0 ≤ L → F 0 = 0 → Limits.PLn F L 0 →
        |(∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) - E.frozenEval l (z n) F| ≤ L * (n : ℝ)^(-b) := by
  classical
  let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l
  let W := fun x : NT.SiteValues 0 B => 1 + ‖x‖^2
  have hW : NT.SitePL W := by
    refine ⟨1,1,fun x y => ?_⟩
    calc
      |W x-W y| = (‖x‖+‖y‖)*|‖x‖-‖y‖| := by
        rw [← abs_of_nonneg (add_nonneg (norm_nonneg x) (norm_nonneg y)), ← abs_mul]
        congr 1
        dsimp [W]
        ring
      _ ≤ (1+‖x‖+‖y‖)*‖x-y‖ := mul_le_mul (by linarith) (abs_norm_sub_norm_le x y)
        (abs_nonneg _) (by positivity)
      _ = _ := by simp
  let M := |I W|+1
  have hM : I W < M := (le_abs_self _).trans_lt (lt_add_one _)
  have hM₀ : 0 ≤ M := by dsimp [M]; positivity
  obtain ⟨C,p,hC,hcost⟩ := grid_cost (ι := NT.Site 0 B)
  obtain ⟨u,hu,hcube⟩ := polynomial_cube C hC p (by norm_num : 0 < (1/8:ℝ))
  let v := min u (1/8 : ℝ)
  have hv : 0 < v := lt_min hu (by norm_num)
  have hconst := ((tendsto_rpow_atTop (half_pos hv)).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (4*M+1)
  refine ⟨v/2, half_pos hv, ?_⟩
  filter_upwards [E.frozen_grid_rate l, E.frozen_limit l W hW] with z hz hzw
  filter_upwards [hz, hzw.eventually (Iio_mem_nhds hM), hcube, hconst,
    eventually_ge_atTop (1 : ℕ)] with n hn hm hc hc' hn₁
  have h₁ : (1:ℝ) ≤ n := by exact_mod_cast hn₁
  have hpos := zero_lt_one.trans_le h₁
  let m := ⌊(n:ℝ)^u⌋₊
  let r := radius m
  let N := count (NT.Site 0 B) m
  let w := weight (NT.Site 0 B) m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have hw : 0 < w := weight_pos m
  have hlo : (n:ℝ)^u ≤ r := (Nat.lt_floor_add_one _).le
  have hhi : r ≤ 1+2*(n:ℝ)^u := by
    change (⌊(n:ℝ)^u⌋₊:ℝ)+1 ≤ _
    linarith [Nat.floor_le (Real.rpow_nonneg (Nat.cast_nonneg n) u), Real.rpow_nonneg (Nat.cast_nonneg n) u]
  have hprice : 2*r*N/w ≤ (n:ℝ)^(1/8:ℝ) := (hcost m).trans
    ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hr.le hhi p) hC).trans hc)
  intro F L hL h0 hF
  let U : NT.SiteValues 0 B → ℝ := ∑ j : Nodes (NT.Site 0 B) m, F (point j) • bump j
  let pop := ∑ j : Nodes (NT.Site 0 B) m, F (point j) * I (bump j)
  let c := 2*L/r
  have hdiff (x) : |F x-U x| ≤ c*W x := by
    simpa only [U, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using approximation m hL h0 hF x
  have hfin (a : ℕ) (y : Draw H d a) : E.frozenEval l y U =
      ∑ j : Nodes (NT.Site 0 B) m, F (point j) * E.frozenEval l y (bump j) := by
    simp only [U, map_sum, map_smul, smul_eq_mul]
  have hpop : |I F-pop| ≤ c * I W := by
    have hbumps (j : Nodes (NT.Site 0 B) m) : NT.SitePL (bump j) :=
      ⟨slope (NT.Site 0 B) m,0,fun x y => by simpa using bump_lip j x y⟩
    obtain ⟨y,hyF,hyW,hyj⟩ := ((E.frozen_limit l F ⟨_,_,hF⟩).and
      ((E.frozen_limit l W hW).and (ae_all_iff.2 fun j => E.frozen_limit l (bump j) (hbumps j)))).exists
    have hyU : Tendsto (fun a => E.frozenEval l (y a) U) atTop (𝓝 pop) := by
      simp only [hfin, pop]
      exact tendsto_finsetSum _ fun j _ => (hyj j).const_mul _
    exact le_of_tendsto_of_tendsto' (hyF.sub hyU).abs (hyW.const_mul c)
      (fun a => E.frozen_sum_bound l (y a) F U W c hdiff)
  have hmid : |E.frozenEval l (z n) U - pop| ≤ L*(n:ℝ)^(-(1/8:ℝ)) := by
    have hb (j : Nodes (NT.Site 0 B) m) :
        |F (point j) * (E.frozenEval l (z n) (bump j) - I (bump j))| ≤
          (L*r)*(2*(n:ℝ)^(-(1/4:ℝ))/w) := by
      have hcoef : |F (point j)| ≤ L*r := by
        have h := hF (point j) 0
        simp only [h0, sub_zero, pow_zero, mul_one] at h
        exact h.trans (mul_le_mul_of_nonneg_left (point_norm j) hL)
      rw [abs_mul]
      apply mul_le_mul hcoef _ (abs_nonneg _) (mul_nonneg hL hr.le)
      exact (le_div_iff₀ hw).2 (by simpa only [mul_comm] using hn m j)
    calc
      _ = |∑ j : Nodes (NT.Site 0 B) m, F (point j) * (E.frozenEval l (z n) (bump j)-I (bump j))| := by
        simp only [hfin, pop, mul_sub, Finset.sum_sub_distrib]
      _ ≤ ∑ _ : Nodes (NT.Site 0 B) m, (L*r)*(2*(n:ℝ)^(-(1/4:ℝ))/w) :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hb j)
      _ = L*((2*r*N/w)*(n:ℝ)^(-(1/4:ℝ))) := by simp [N, count, nsmul_eq_mul] <;> ring
      _ ≤ L*((n:ℝ)^(1/8:ℝ)*(n:ℝ)^(-(1/4:ℝ))) := mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right hprice (Real.rpow_nonneg hpos.le _)) hL
      _ = _ := by rw [← Real.rpow_add hpos]; norm_num
  have hc₀ : 0 ≤ c := div_nonneg (by linarith) hr.le
  have htail : |E.frozenEval l (z n) F - E.frozenEval l (z n) U| ≤ c*M :=
    (E.frozen_sum_bound l (z n) F U W c hdiff).trans (mul_le_mul_of_nonneg_left hm.le hc₀)
  rw [abs_sub_comm] at hmid htail
  have he := (abs_sub_le (I F) pop (E.frozenEval l (z n) F)).trans (add_le_add
    (hpop.trans (mul_le_mul_of_nonneg_left hM.le hc₀))
    ((abs_sub_le pop (E.frozenEval l (z n) U) (E.frozenEval l (z n) F)).trans
      (add_le_add hmid htail)))
  have hrv : (n:ℝ)^v ≤ r := (Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left ..)).trans hlo
  have hinv : 1/r ≤ (n:ℝ)^(-v) := by
    rw [Real.rpow_neg hpos.le, ← one_div]
    exact one_div_le_one_div_of_le (Real.rpow_pos_of_pos hpos _) hrv
  have hmrate : (n:ℝ)^(-(1/8:ℝ)) ≤ (n:ℝ)^(-v) :=
    Real.rpow_le_rpow_of_exponent_le h₁ (neg_le_neg (min_le_right ..))
  calc
    _ ≤ c*M + (L*(n:ℝ)^(-(1/8:ℝ)) + c*M) := he
    _ = L*(4*M*(1/r)+(n:ℝ)^(-(1/8:ℝ))) := by dsimp [c]; ring
    _ ≤ L*(4*M*((n:ℝ)^(-v))+(n:ℝ)^(-v)) := mul_le_mul_of_nonneg_left
      (add_le_add (mul_le_mul_of_nonneg_left hinv (by positivity)) hmrate) hL
    _ = L*((4*M+1)*(n:ℝ)^(-v)) := by ring
    _ ≤ L*((n:ℝ)^(v/2)*(n:ℝ)^(-v)) := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right hc' (Real.rpow_nonneg hpos.le _)) hL
    _ = _ := by rw [← Real.rpow_add hpos, show v/2 + -v = -(v/2) by ring]

end

/-- Polynomial dual-Lipschitz discrepancy of the frozen tangent entries at one layer. -/
private theorem frozen_site_discrepancy (l : Layer H) (k : ℕ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (F : NT.SiteValues 0 B → ℝ) (L : ℝ), 0 ≤ L → F 0 = 0 → Limits.PLn F L k →
        |(∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) -
          layerSum (fun e => F (NT.baseTangent E.φ E.data 1 (z n) e)) l /
            (n : ℝ) ^ (2 * NT.countExponent l)| ≤ L * (n : ℝ) ^ (-δ) := by
  classical
  suffices hlip : ∃ b : ℝ, 0 < b ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (G : NT.SiteValues 0 B → ℝ) (C : ℝ), 0 ≤ C → G 0 = 0 → Limits.PLn G C 0 →
        |(∫ v, G v ∂NT.tangent H 0 E.φ E.data 1 l) -
          layerSum (fun e => G (NT.baseTangent E.φ E.data 1 (z n) e)) l /
            (n : ℝ) ^ (2 * NT.countExponent l)| ≤ C * (n : ℝ) ^ (-b) by
    obtain ⟨b,hb,hbase⟩ := hlip
    let u := b / ((k : ℝ)+1)
    have hu : 0 < u := div_pos hb (by positivity)
    have hprod : u * ((k : ℝ)+1) = b := div_mul_cancel₀ _ (ne_of_gt (by positivity))
    let W := fun x : NT.SiteValues 0 B => ‖x‖^(k+2)
    let μ := NT.tangent H 0 E.φ E.data 1 l
    let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂μ
    let M := |I W|+1
    let D : ℝ := 2^k+3^k
    have hD : 0 ≤ D := by
      dsimp [D]
      positivity
    let eval (n : ℕ) (z : Draw H d n) (F : NT.SiteValues 0 B → ℝ) :=
      layerSum (fun e => F (NT.baseTangent E.φ E.data 1 z e)) l / (n : ℝ)^(2*NT.countExponent l)
    have limit (F : NT.SiteValues 0 B → ℝ) (hf : NT.SitePL F) :
        ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => eval n (z n) F) atTop (𝓝 (I F)) := by
      exact E.frozen_limit l F hf
    have hW : NT.SitePL W := by
      obtain ⟨C,p,h⟩ := Programs.NoRank.pl_normPow 1 (k+2)
      have h' : Limits.PLn (fun x : Rows 1 => ‖x‖^(k+2)) C p := h
      let row := fun (x : NT.SiteValues 0 B) (_ : Fin 1) => ‖x‖
      have hr (x) : ‖row x‖ = ‖x‖ := by simp [row, pi_norm_const]
      refine ⟨|C|, p, fun x y => ?_⟩
      have hd : ‖row x - row y‖ ≤ ‖x-y‖ := by
        change ‖(fun _ : Fin 1 => ‖x‖-‖y‖)‖ ≤ _
        simpa only [pi_norm_const,Real.norm_eq_abs] using (show |‖x‖-‖y‖| ≤ ‖x-y‖ from abs_norm_sub_norm_le x y)
      have hbnd := h'.abs (row x) (row y)
      rw [hr x,hr y] at hbnd
      exact hbnd.trans (mul_le_mul_of_nonneg_left hd (by positivity))
    have population (F G : NT.SiteValues 0 B → ℝ) (hf : NT.SitePL F) (hg : NT.SitePL G)
        (c : ℝ) (hfg : ∀ x, |F x-G x| ≤ c*W x) : |I F-I G| ≤ c*I W := by
      obtain ⟨z,hf',hg',hw'⟩ := ((limit F hf).and ((limit G hg).and (limit W hW))).exists
      exact le_of_tendsto_of_tendsto' (hf'.sub hg').abs (hw'.const_mul c)
        (fun n => E.frozen_sum_bound l (z n) F G W c hfg)
    refine ⟨u/2,half_pos hu,?_⟩
    filter_upwards [hbase, limit W hW] with z hz hzw
    have hM : I W < M := (le_abs_self (I W)).trans_lt (lt_add_one _)
    have hmw := hzw.eventually (Iio_mem_nhds hM)
    have hconst := ((tendsto_rpow_atTop (half_pos hu)).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
      (2*D*M+3^k)
    filter_upwards [hz,hmw,hconst,eventually_ge_atTop (1 : ℕ)] with n hn hm hc hn₁
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hpos := zero_lt_one.trans_le h₁
    let R := (n : ℝ)^u
    have hR : 1 ≤ R := Real.one_le_rpow h₁ hu.le
    have hp := zero_lt_one.trans_le hR
    intro F L hL h0 hF
    obtain ⟨G,hG0,hG,hdiff⟩ := frozen_lipschitz_truncation hL hF h0 hR
    let c := L*D/R
    have hc₀ : 0 ≤ c := div_nonneg (mul_nonneg hL hD) hp.le
    have hC : 0 ≤ L*(1+2*R)^k := mul_nonneg hL (pow_nonneg (by linarith) _)
    have hi : |I F-I G| ≤ c*M := (population F G ⟨_,_,hF⟩ ⟨_,_,hG⟩ c hdiff).trans
      (mul_le_mul_of_nonneg_left hM.le hc₀)
    have he : |eval n (z n) G-eval n (z n) F| ≤ c*M := by
      rw [abs_sub_comm]
      exact (E.frozen_sum_bound l (z n) F G W c hdiff).trans (mul_le_mul_of_nonneg_left hm.le hc₀)
    have hmiddle : |I G-eval n (z n) G| ≤ L*3^k/R := by
      calc
        _ ≤ (L*(1+2*R)^k)*(n : ℝ)^(-b) := hn G _ hC hG0 hG
        _ ≤ (L*(3*R)^k)*(n : ℝ)^(-b) := mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) k) hL)
          (Real.rpow_nonneg hpos.le _)
        _ = _ := by
          have hcombine : R^k * (n : ℝ)^(-b) = R⁻¹ := by
            change ((n : ℝ)^u)^k * (n : ℝ)^(-b) = ((n : ℝ)^u)⁻¹
            rw [← Real.rpow_mul_natCast hpos.le, ← Real.rpow_add hpos,
              show u*(k : ℝ) + -b = -u by linarith only [hprod], Real.rpow_neg hpos.le]
          rw [mul_pow, div_eq_mul_inv, ← hcombine]
          ring
    have ht : |I F-eval n (z n) F| ≤ c*M + L*3^k/R + c*M :=
      (abs_sub_le (I F) (I G) (eval n (z n) F)).trans ((add_le_add hi
        ((abs_sub_le (I G) (eval n (z n) G) (eval n (z n) F)).trans (add_le_add hmiddle he))).trans_eq
        (add_assoc _ _ _).symm)
    calc
      _ ≤ c*M + L*3^k/R + c*M := ht
      _ = L*(2*D*M+3^k)/R := by
        dsimp [c]
        ring
      _ ≤ L*(n : ℝ)^(u/2)/R := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hc hL) hp.le
      _ = _ := by
        rw [mul_div_assoc, ← Real.rpow_sub hpos, show u/2-u = -(u/2) by ring]
  exact E.frozen_lipschitz_rate l

/-- Freezing the error coordinates in the joint response costs a polynomial in their norm. -/
private theorem frozen_response_modulus (t : ℕ) (l : Layer H) (a : Fin B) :
    ∃ (C : ℝ) (k : ℕ), 0 ≤ C ∧ ∀ χ : Fin (t+1) → Rows B,
      Limits.PLn (fun v : NT.SiteValues 0 B => v (0,a) * NT.response E.Q l t χ v)
        (C * (1 + 2 * ‖χ‖) ^ k) k := by
  let m := (t+1)*B
  let idx : Fin (t+1) × Fin B ≃ Fin m := finProdFinEquiv
  let F (w : Rows (m+B)) := w (Fin.natAdd m a) * E.Q l t (fun u =>
    ∑ j, w ((idx (u,j)).castAdd B) * w (Fin.natAdd m j))
  have hF : Blocks.PLx F := (Blocks.PLx.coord _).mul
    (Blocks.PLx.comp_pl (E.optimizer.regular l t) fun u => Blocks.PLx.sum Finset.univ
      fun j _ => (Blocks.PLx.coord ((idx (u,j)).castAdd B)).mul (Blocks.PLx.coord (Fin.natAdd m j)))
  obtain ⟨L,k,hL⟩ := hF
  have h : Limits.PLn F L k := hL
  refine ⟨|L|, k, abs_nonneg _, ?_⟩
  intro χ
  let pack (v : NT.SiteValues 0 B) : Rows (m+B) :=
    Fin.append (fun j => χ (idx.symm j).1 (idx.symm j).2) (fun j => v (0,j))
  have hread (v) : F (pack v) = v (0,a) * NT.response E.Q l t χ v := by
    simp [F, pack, NT.response, NT.timeIndex]
  have hp (v) : ‖pack v‖ ≤ ‖χ‖ + ‖v‖ := by
    apply (Programs.norm_append_le _ _).trans
    exact add_le_add ((pi_norm_le_iff_of_nonneg (norm_nonneg χ)).2 fun j =>
      (norm_le_pi_norm _ (idx.symm j).2).trans (norm_le_pi_norm χ (idx.symm j).1))
      ((pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (0,j))
  have hd (v w) : ‖pack v - pack w‖ ≤ ‖v-w‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
    intro i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simp [pack]
    · simpa only [pack, Pi.sub_apply, Fin.append_right] using norm_le_pi_norm (v-w) (0,j)
  intro v w
  beta_reduce
  rw [← hread v, ← hread w]
  have hweight : 1 + ‖pack v‖ + ‖pack w‖ ≤ (1 + 2 * ‖χ‖) * (1 + ‖v‖ + ‖w‖) := by
    nlinarith only [hp v, hp w, mul_nonneg (norm_nonneg χ) (norm_nonneg v),
      mul_nonneg (norm_nonneg χ) (norm_nonneg w)]
  calc
    _ ≤ |L| * (1 + ‖pack v‖ + ‖pack w‖) ^ k * ‖pack v - pack w‖ := h.abs _ _
    _ ≤ |L| * ((1 + 2 * ‖χ‖) * (1 + ‖v‖ + ‖w‖)) ^ k * ‖v-w‖ :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hweight k)
        (abs_nonneg L)) (hd v w) (norm_nonneg _) (by positivity)
    _ = _ := by
      rw [mul_pow]
      ring

/-- The frozen empirical operator is uniformly accurate on a slowly growing cube of error histories. -/
private theorem frozen_contraction_cube (S : Schedule B) (t : ℕ) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ χ : Fin (t+1) → Rows B, ‖χ‖ ≤ (n : ℝ) ^ ε →
        ‖E.activeOperator p t χ - E.empiricalActiveOperator p S t χ (z n)‖ ≤ (n : ℝ) ^ (-ε) := by
  classical
  obtain ⟨a₀, _, _⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  let err (i : Layer H × Fin B) (n : ℕ) (z : Draw H d n) (χ : Fin (t+1) → Rows B) :=
    |NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q t χ (0,i.2) i.1 -
      NT.contraction E.φ E.data (E.routine S) 1 t χ ((0 : Fin 1),i.2) i.1 z|
  have h (i : Layer H × Fin B) : ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ χ, ‖χ‖ ≤ (n : ℝ) ^ e → err i n (z n) χ ≤ (n : ℝ) ^ (-e) := by
    obtain ⟨C,k,hC,hF⟩ := E.frozen_response_modulus t i.1 i.2
    obtain ⟨δ,hδ,hsite⟩ := E.frozen_site_discrepancy i.1 k
    obtain ⟨u,hu,hpoly⟩ := polynomial_cube C hC k (half_pos hδ)
    let e := min u (δ/2)
    refine ⟨e, lt_min hu (half_pos hδ), ?_⟩
    filter_upwards [hsite] with z hz
    filter_upwards [hz, hpoly, eventually_ge_atTop (1 : ℕ)] with n hn hp hn₁ χ hχ
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hx := hχ.trans (Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left u (δ/2)))
    have hmod : C * (1 + 2 * ‖χ‖) ^ k ≤ (n : ℝ) ^ (δ/2) := by
      apply le_trans _ hp
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hx]) _) hC
    have htest := hn (fun v => v (0,i.2) * NT.response E.Q i.1 t χ v) _
      (mul_nonneg hC (by positivity)) (by simp) (hF χ)
    calc
      err i n (z n) χ ≤ _ := htest
      _ ≤ (n : ℝ) ^ (δ/2) * (n : ℝ) ^ (-δ) := mul_le_mul_of_nonneg_right hmod (by positivity)
      _ ≤ _ := by
        rw [← Real.rpow_add (zero_lt_one.trans_le h₁)]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith [min_le_right u (δ/2)])
  let N := (H+1)+1
  have hN : 0 < (N : ℝ) := by dsimp [N]; positivity
  obtain ⟨e,he,hall⟩ := common_cube_rate (fun χ : Fin (t+1) → Rows B => ‖χ‖) err hN h
  refine ⟨e, he, ?_⟩
  filter_upwards [hall] with z hz
  filter_upwards [hz] with n hn χ hχ
  apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)).2
  intro a
  simp only [Pi.sub_apply, Real.norm_eq_abs, activeOperator, empiricalActiveOperator,
    ← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _ : Layer H, (n : ℝ) ^ (-e) / N := by
      apply Finset.sum_le_sum
      intro l _
      split_ifs
      · exact hn (l,a) χ hχ
      · simp [div_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _) hN.le]
    _ = _ := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (N : ℝ) * (_ / N) = _
      rw [← mul_div_assoc, mul_div_cancel_left₀ _ hN.ne']

private def prescribed (η : ℝ) (χ : ℕ → Rows B) : Schedule B :=
  ⟨η, fun t _ => χ t, fun _ _ => Blocks.PLx.const _⟩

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
      change Fin.snoc (α := fun _ => Weights H d n) _ _ = Fin.snoc (α := fun _ => Weights H d n) (past s) _
      rw [ih]
      congr 1
      rw [show rawUpdate p E.φ E.data (E.routine T) s (past s) =
        rawUpdate p E.φ E.data (E.routine S) s (past s) from funext (hraw s)]
      rfl
  change logits E.φ E.data (history p E.φ E.data (E.routine T) 0 (plain H d) z t (Fin.last t)) =
    logits E.φ E.data (past t (Fin.last t))
  rw [hh]

/-- Replace exactly one more physical tensor in the logit, in forward order. -/
private def layerIncrement (T : Schedule B) (s : ℕ) {n : ℕ} (z : Draw H d n)
    (a : Fin B) (l : Layer H) : ℝ :=
  let fₖ (k : ℕ) := logits E.φ E.data (fun e => if e.layer.val < k then
    E.weights p T (s+1) z e else E.weights p T s z e) a
  fₖ (l.val+1) - fₖ l.val

/-- The mixed-network increments telescope exactly on the same draw. -/
private theorem sum_layerIncrement (T : Schedule B) (s : ℕ) {n : ℕ} (z : Draw H d n) (a : Fin B) :
    ∑ l, E.layerIncrement p T s z a l = E.f p T (s+1) z a - E.f p T s z a := by
  let g (k : ℕ) := logits E.φ E.data (fun e => if e.layer.val < k then
    E.weights p T (s+1) z e else E.weights p T s z e) a
  change (∑ l : Layer H, (g (l.val+1) - g l.val)) = _
  rw [Fin.sum_univ_eq_sum_range (fun k => g (k+1) - g k), Finset.sum_range_sub]
  have hfull : g ((H+1)+1) = E.f p T (s+1) z a := by
    have hw : (fun e : Edge H d n => if e.layer.val < (H+1)+1 then
        E.weights p T (s+1) z e else E.weights p T s z e) = E.weights p T (s+1) z :=
      funext fun e => if_pos e.layer.isLt
    simp only [g, hw, f]
  have hstart : g 0 = E.f p T s z a := by simp only [g, Nat.not_lt_zero, if_false, f]
  exact congrArg₂ (fun x y : ℝ => x-y) hfull hstart

/-- Hidden Jacobians also read the trained readout in its initialization units. -/
private def freezeLoss (l : Layer H) : ℝ :=
  if l = Fin.last (H+1) then p.r else min p.r (p.c (Fin.last (H+1)) - p.b (Fin.last (H+1)))

/-- The tangent summands are exactly the layers with zero output exponent. -/
private theorem active_iff_zero_gain (l : Layer H) :
    ((l = Fin.last (H+1) ∧ p.radius l = 0) ∨
      (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1)) ↔ logitPower p l = 0 := by
  by_cases hl : l = Fin.last (H+1)
  · simp [logitPower, hl]
  · simp only [hl, false_and, not_false_eq_true, true_and, false_or, logitPower, if_false]
    constructor
    · intro h
      linarith
    · intro h
      exact ⟨hl, by linarith⟩

/-- Every layer has a strict loss from inactivity or from freezing its active Jacobian. -/
private theorem tangent_gain_gap (hb : p.TrainBounds) (hr : 0 < p.r) :
    ∃ g : ℝ, 0 < g ∧ ∀ l : Layer H, logitPower p l ≤ 0 ∧
      (logitPower p l = 0 → g ≤ freezeLoss p l) ∧ (logitPower p l ≠ 0 → logitPower p l ≤ -g) := by
  classical
  let o := Fin.last (H+1)
  have hrad (l : Layer H) (hl : l ≠ o) : p.r ≤ p.radius l := by
    obtain ⟨j, rfl⟩ := Fin.eq_castSucc_of_ne_last hl
    exact Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j)
  have hnon (l : Layer H) : logitPower p l ≤ 0 := by
    by_cases hl : l = o
    · rw [logitPower, if_pos hl]
      exact neg_nonpos.mpr (hb.1 l)
    · rw [logitPower, if_neg hl]
      linarith only [hrad l hl, hb.2.1]
  let gap (l : Layer H) := if logitPower p l = 0 then freezeLoss p l else -logitPower p l
  have hpos (l : Layer H) : 0 < gap l := by
    by_cases ha : logitPower p l = 0
    · have hg : gap l = freezeLoss p l := if_pos ha
      rw [hg, freezeLoss]
      by_cases hl : l = o
      · rw [if_pos hl]
        exact hr
      · rw [if_neg hl]
        apply lt_min hr
        have hactive := (active_iff_zero_gain p l).2 ha
        have hh := hactive.resolve_left (fun h => hl h.1)
        have hread := hb.1 o
        have ho : o.val ≠ 0 := Nat.succ_ne_zero H
        rw [AbcdParam.radius, if_neg ho] at hread
        have he : p.a o + p.b o + p.radius l = 1 := hh.2
        change 0 < p.c o - p.b o
        linarith only [he, hread, hrad l hl, hr]
    · have hg : gap l = -logitPower p l := if_neg ha
      rw [hg]
      exact neg_pos.mpr (lt_of_le_of_ne (hnon l) ha)
  let g := Finset.univ.inf' Finset.univ_nonempty gap
  obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty gap
  refine ⟨g, by rw [show g = gap j from hj]; exact hpos j, ?_⟩
  intro l
  have hle : g ≤ gap l := Finset.inf'_le gap (Finset.mem_univ l)
  refine ⟨hnon l, fun h => ?_, fun h => ?_⟩
  · simpa only [gap, if_pos h] using hle
  · have hg : gap l = -logitPower p l := if_neg h
    rw [hg] at hle
    linarith

/-- Size of a single tensor replacement and its freezing error, each in its own width units. -/
private def scaledSecantSize (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (χ : ℕ → Rows B) {n : ℕ} (z : Draw H d n) : ℝ :=
  let w := logitPower p l
  let D := E.layerIncrement p (prescribed S.η χ) s z a l
  let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l z
  max ((n : ℝ) ^ (-w) * |D|) ((n : ℝ) ^ (freezeLoss p l - w) * |D + S.η * (n : ℝ)^w * K|)

/-- The line segment joins two successive prefixes of the physical weight update. -/
private def secantPath (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) (t : ℝ) : ℝ :=
  let W (k : ℕ) (e : Edge H d n) :=
    if e.layer.val < k then E.weights p T (s+1) z e else E.weights p T s z e
  logits E.φ E.data (fun e => (1-t) * W l.val e + t * W (l.val+1) e) a

/-- The same interior slope gives both the increment and its difference from the frozen slope. -/
private theorem layerIncrement_eq_slope (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) :
    ∃ t ∈ Set.Ioo (0 : ℝ) 1, E.layerIncrement p T s z a l = deriv (E.secantPath p T s a l z) t := by
  let W (k : ℕ) (e : Edge H d n) :=
    if e.layer.val < k then E.weights p T (s+1) z e else E.weights p T s z e
  let U (t : ℝ) (e : Edge H d n) := (1-t) * W l.val e + t * W (l.val+1) e
  have hu (e : Edge H d n) : Differentiable ℝ (fun t => U t e) := by
    dsimp [U]
    fun_prop
  have hpre (j : ℕ) (i : Fin n) : Differentiable ℝ (fun t => preact E.φ E.data (U t) j a i) := by
    induction j generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one]
      exact Differentiable.fun_sum fun b _ => (hu _).mul (differentiable_const _)
    | succ j ih =>
      by_cases hj : j < H
      · simp only [preact, dif_pos hj, Ops.linear_apply, mul_one]
        exact Differentiable.fun_sum fun b _ => (hu _).mul (E.activation.diff.comp (ih b))
      · simpa only [preact, dif_neg hj, Pi.zero_apply] using
          (differentiable_const 0 : Differentiable ℝ (fun _ : ℝ => (0 : ℝ)))
  have hd : Differentiable ℝ (E.secantPath p T s a l z) := by
    change Differentiable ℝ (fun t => logits E.φ E.data (U t) a)
    simp only [logits, Ops.linear_apply, mul_one]
    exact Differentiable.fun_sum fun i _ => (hu _).mul (E.activation.diff.comp (hpre H i))
  obtain ⟨t, ht, he⟩ := exists_deriv_eq_slope (E.secantPath p T s a l z) (zero_lt_one : (0 : ℝ) < 1)
    hd.continuous.continuousOn hd.differentiableOn
  refine ⟨t, ht, ?_⟩
  simpa only [secantPath, layerIncrement, sub_zero, sub_self, zero_mul, one_mul,
    add_zero, zero_add, div_one] using he.symm

open private updatePrefix layerLogit layerLogit_deriv segmentWeights baseSamples edgeAverage
  edgeAverage_mono from TensorEngine.Proofs.TP4bLimits.NT.Limit
open private layerSum_eq_on from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- The head is the mixed Jacobian in optimizer units and the tail is the executed input history. -/
private def mixedSlopeSamples (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) (t : ℝ) (e : Edge H d n) : Rows ((s+1)+1) :=
  let U := segmentWeights (E.weights p T s z) (E.weights p T (s+1) z) l t
  let past := history p E.φ E.data (E.routine T) 0 (plain H d) z s
  Fin.cons ((n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data U a e)
    (fun u => optimizerInput p E.φ E.data (E.routine T) u.val (past u) e)

/-- Faithfulness converts the physical step on each tensor to its normalized edge average. -/
private theorem secantPath_deriv_eq (hg : p.InitFaithful) (T : Schedule B) (s : ℕ) (a : Fin B)
    (l : Layer H) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℝ) :
    let X := E.mixedSlopeSamples p T s a l z t
    deriv (E.secantPath p T s a l z) t = (-T.η * (n : ℝ)^(logitPower p l)) *
      edgeAverage l (fun e => X e 0 * E.Q l s (fun u => X e u.succ)) := by
  let W := fun u => E.weights p T u z
  let J := jacobian E.φ E.data (segmentWeights (W s) (W (s+1)) l t) a
  let X := E.mixedSlopeSamples p T s a l z t
  let f := fun e => X e 0 * E.Q l s (fun u => X e u.succ)
  let D := (n : ℝ)^(2 * NT.countExponent l)
  let c := (-T.η * (n : ℝ)^(logitPower p l)) / D
  have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hexp : logitPower p l + (p.d l - p.a l) - 2 * NT.countExponent l =
      -(p.a l + p.c l) := by
    by_cases ho : l = Fin.last (H+1)
    · subst l
      have hlast : (Fin.last (H+1)).val ≠ 0 := Nat.succ_ne_zero H
      simp [logitPower, NT.countExponent, AbcdParam.radius, hg.2, hlast] <;> ring
    · have hd : p.d l = p.a l + p.outInit := by
        obtain ⟨i, rfl⟩ := Fin.eq_castSucc_of_ne_last ho
        exact hg.1 i
      by_cases h₀ : l.val = 0 <;>
        simp [logitPower, NT.countExponent, AbcdParam.radius, ho, h₀, hd] <;> ring
  have hscale : (n : ℝ)^(-(p.a l + p.c l)) =
      ((n : ℝ)^(logitPower p l) * (n : ℝ)^(p.d l - p.a l)) / D := by
    dsimp only [D]
    rw [← Real.rpow_add hp, ← Real.rpow_sub hp, hexp]
  have path : E.secantPath p T s a l z = layerLogit E.φ E.data (W s) (W (s+1)) l a := by
    funext u
    dsimp only [secantPath, layerLogit]
    apply congrArg (fun A : Weights H d n => logits E.φ E.data A a)
    funext e
    change (1-u) * updatePrefix (W s) (W (s+1)) l.val e +
      u * updatePrefix (W s) (W (s+1)) (l.val+1) e =
      updatePrefix (W s) (W (s+1)) l.val e + u *
        (updatePrefix (W s) (W (s+1)) (l.val+1) e - updatePrefix (W s) (W (s+1)) l.val e)
    ring
  have he (e : Edge H d n) (hl : e.layer = l) :
      J e * (W (s+1) e - W s e) = c * f e := by
    let past := history p E.φ E.data (E.routine T) 0 (plain H d) z s
    have hstep : W (s+1) e - W s e = -(T.η * (n : ℝ)^(-(p.a e.layer + p.c e.layer)) *
        rawUpdate p E.φ E.data (E.routine T) s past e) := by
      change (history p E.φ E.data (E.routine T) 0 (plain H d) z (s+1) (Fin.last (s+1))) e -
        past (Fin.last s) e = _
      simp only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one, past, routine]
      ring
    rw [hstep]
    change J e * -(T.η * _ * E.Q e.layer s (fun u =>
      optimizerInput p E.φ E.data (E.routine T) u.val (past u) e)) =
      c * (((n : ℝ)^(p.d e.layer - p.a e.layer) * J e) *
        E.Q l s (fun u => optimizerInput p E.φ E.data (E.routine T) u.val (past u) e))
    rw [hl, hscale]
    dsimp only [c]
    ring
  rw [path, layerLogit_deriv E.φ E.activation.diff]
  change layerSum (fun e => J e * (W (s+1) e - W s e)) l =
    (-T.η * (n : ℝ)^(logitPower p l)) * (layerSum f l / D)
  calc
    _ = layerSum (fun e => c * f e) l := layerSum_eq_on l he
    _ = c * layerSum f l := by
      unfold layerSum
      split_ifs <;> simp only [Finset.mul_sum]
    _ = _ := by
      dsimp only [c]
      ring

/-- Young's inequality uses only a squared error moment for a pseudo-Lipschitz test. -/
private theorem slope_test_energy {j : ℕ} (F : Rows j → ℝ) (hF : Blocks.PLx F) (h₀ : F 0 = 0) :
    ∃ (L : ℝ) (m : ℕ), 0 ≤ L ∧ ∀ (x y : Rows j) (b : ℝ), 0 ≤ b →
      let G := (1 + ‖x‖ + ‖y‖)^m + (b * ‖x-y‖)^2
      |F x| ≤ L * G ∧ b * |F x - F y| ≤ L * G := by
  obtain ⟨L,q,h⟩ := hF
  have hpl : Limits.PLn F L q := h
  refine ⟨|L|, (q+1)*2, abs_nonneg _, ?_⟩
  intro x y b hb
  let A := 1 + ‖x‖ + ‖y‖
  let u := A^(q+1)
  let v := b * ‖x-y‖
  have hA : 1 ≤ A := by
    dsimp [A]
    linarith [norm_nonneg x, norm_nonneg y]
  have hu : 1 ≤ u := one_le_pow₀ hA
  have hq : A^q ≤ u := pow_le_pow_right₀ hA (Nat.le_succ q)
  have hv : 0 ≤ v := mul_nonneg hb (norm_nonneg _)
  change |F x| ≤ |L| * (A^((q+1)*2) + v^2) ∧
    b * |F x - F y| ≤ |L| * (A^((q+1)*2) + v^2)
  rw [pow_mul]
  change |F x| ≤ |L| * (u^2 + v^2) ∧ b * |F x - F y| ≤ |L| * (u^2 + v^2)
  constructor
  · have hsize : (1 + ‖x‖)^(q+1) ≤ u :=
      pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (norm_nonneg y)) _
    calc
      |F x| ≤ |L| * (1 + ‖x‖)^(q+1) := by
        simpa only [h₀, abs_zero, zero_add] using hpl.growth x
      _ ≤ |L| * u := mul_le_mul_of_nonneg_left hsize (abs_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by nlinarith only [sq_nonneg v, mul_nonneg (zero_le_one.trans hu) (sub_nonneg.mpr hu)])
        (abs_nonneg _)
  · calc
      b * |F x - F y| ≤ b * (|L| * A^q * ‖x-y‖) := mul_le_mul_of_nonneg_left (hpl.abs x y) hb
      _ = |L| * (A^q * v) := by
        dsimp only [v]
        ring
      _ ≤ |L| * (u*v) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hq hv) (abs_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by nlinarith only [sq_nonneg (u-v), sq_nonneg u, sq_nonneg v]) (abs_nonneg _)

/-- A positive edge average preserves a two-sided bound. -/
private theorem abs_edgeAverage_le {n : ℕ} (l : Layer H) {f g : Weights H d n}
    (h : ∀ e, |f e| ≤ g e) : |edgeAverage l f| ≤ edgeAverage l g := by
  apply abs_le.mpr
  constructor
  · rw [← map_neg]
    exact edgeAverage_mono l fun e => (abs_le.mp (h e)).1
  · exact edgeAverage_mono l fun e => (abs_le.mp (h e)).2

/-- One neuron index suffices at the boundary, while a square weight reads two neurons. -/
private def edgeRowMax {n : ℕ} (D : Rows n) : Edge H d n → ℝ
  | .input i _ => D i
  | .middle _ i j => max (D i) (D j)
  | .output i => D i

/-- Replicating a row on a square layer costs at most twice its empirical second moment. -/
private theorem edgeRowMax_energy {n : ℕ} (hn : 0 < n) (l : Layer H) (D : Rows n)
    {v : ℝ} (hv : 0 ≤ v) (hD : ∑ i, D i ^ 2 ≤ (n : ℝ) * v) :
    edgeAverage l (fun e : Edge H d n => edgeRowMax D e ^ 2) ≤ (d + 2 : ℝ) * v := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  change layerSum _ l / _ ≤ _
  by_cases h₀ : l.val = 0
  · have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, h₀]
    rw [he, Real.rpow_one, div_le_iff₀ hn']
    simp only [layerSum, dif_pos h₀, edgeRowMax, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
    nlinarith only [mul_le_mul_of_nonneg_left hD (Nat.cast_nonneg d), mul_nonneg hn'.le hv]
  by_cases hm : l.val ≤ H
  · have ho : l ≠ Fin.last (H+1) := by
      intro h
      subst l
      change H+1 ≤ H at hm
      omega
    have he : 2 * NT.countExponent l = 2 := by norm_num [NT.countExponent, h₀, ho]
    rw [he, Real.rpow_two, div_le_iff₀ (sq_pos_of_pos hn')]
    simp only [layerSum, dif_neg h₀, dif_pos hm, edgeRowMax]
    have hmax (i j : Fin n) : (max (D i) (D j))^2 ≤ D i^2 + D j^2 := by
      rcases le_total (D i) (D j) with h | h
      · rw [max_eq_right h]
        exact le_add_of_nonneg_left (sq_nonneg _)
      · rw [max_eq_left h]
        exact le_add_of_nonneg_right (sq_nonneg _)
    calc
      _ ≤ ∑ i, ∑ j, (D i^2 + D j^2) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hmax i j
      _ = 2 * (n : ℝ) * ∑ i, D i^2 := by
        simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.mul_sum]
        ring
      _ ≤ 2 * (n : ℝ) * ((n : ℝ) * v) := mul_le_mul_of_nonneg_left hD (by positivity)
      _ ≤ _ := by nlinarith only [mul_nonneg (Nat.cast_nonneg d) (mul_nonneg hv (sq_nonneg (n : ℝ)))]
  · have ho : l = Fin.last (H+1) := by
      apply Fin.ext
      have hl := l.isLt
      change l.val = H+1
      omega
    have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, ho]
    rw [he, Real.rpow_one, div_le_iff₀ hn']
    simp only [layerSum, dif_neg h₀, dif_neg hm, edgeRowMax]
    exact hD.trans (by nlinarith only [mul_nonneg (Nat.cast_nonneg d) (mul_nonneg hv hn'.le),
      mul_nonneg hv hn'.le])

/-- The reverse factor carries the optimizer's width units on each physical edge. -/
private def jacobianFactor {n : ℕ} (W : Weights H d n) (b : Fin B) (back : Bool)
    (e : Edge H d n) : ℝ :=
  if back then (n : ℝ) ^ (p.d e.layer - p.a e.layer) * (match e with
    | .input i _ => sensitivity E.φ E.data W 0 b i
    | .middle k i _ => sensitivity E.φ E.data W (k.val+1) b i
    | .output _ => 1)
  else match e with
    | .input _ j => E.data b j
    | .middle k _ j => E.φ (preact E.φ E.data W k.val b j)
    | .output j => E.φ (preact E.φ E.data W H b j)

/-- Multiplying the two row factors recovers the executed Jacobian in optimizer units. -/
private theorem jacobianFactor_mul {n : ℕ} (W : Weights H d n) (b : Fin B) (e : Edge H d n) :
    E.jacobianFactor p W b true e * E.jacobianFactor p W b false e =
      (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data W b e := by
  cases e <;> simp [jacobianFactor, jacobian, mul_assoc]

/-- The mixed pass occupies the head slot and each history slot reads its executed weights. -/
private def prescribedPasses (T : Schedule B) (s : ℕ) (l : Layer H) {n : ℕ}
    (z : Draw H d n) (t : ℝ) : Fin ((s+1)+1) → Weights H d n :=
  Fin.cons (segmentWeights (E.weights p T s z) (E.weights p T (s+1) z) l t)
    (history p E.φ E.data (E.routine T) 0 (plain H d) z s)

open private primitive_rows_succ RowLine RowLine.ofProgram RowLine.next RowLine.regValue
  vectorValue snocRow from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- Even on a Gaussian tail event, a finite primitive prefix grows at most polynomially. -/
private theorem primitive_coarse_rows {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 2 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ (z : Draw H d n) (c : Rows J) (x : ℝ),
      C ≤ x → (n : ℝ) ≤ x → ‖z‖ ≤ x → ‖c‖ ≤ x → ∀ i, ‖P.rows K c z i‖ ≤ x^q := by
  induction K with
  | zero =>
    refine ⟨2,0,le_rfl,?_⟩
    intro n hn z c x hx _ _ _ i
    exact (pi_norm_le_iff_of_nonneg (by simp : 0 ≤ x^0)).2 fun j => j.elim0
  | succ k ih =>
    obtain ⟨C,q,hC,ih⟩ := ih
    obtain ⟨L,b,hL⟩ := P.regular k
    let σ := match P.step k with
      | .matMul _ _ a => |a|
      | _ => 0
    let a := (q+2)*(b+1)+1
    refine ⟨max C (max (|P.kernel 0 k 0 0|+|L|) σ), a+3, hC.trans (le_max_left _ _), ?_⟩
    intro n hn z c x hcx hnx hzx hsc i
    have hxC := (le_max_left _ _).trans hcx
    have hx₂ := hC.trans hxC
    have hx : 1 ≤ x := by linarith
    have hx₀ := zero_le_one.trans hx
    have hs := (le_max_right _ _).trans hcx
    have hσ := (le_max_right _ _).trans hs
    have hbias := (le_max_left _ _).trans hs
    let w := MuSample.mk n hn c z
    let X := P.rows k c z
    let h := (RowLine.ofProgram P k).regValue w X
    have hX (j : Fin n) : ‖X j‖ ≤ x^(q+1) :=
      (ih n hn z c x hxC hnx hzx hsc j).trans (pow_le_pow_right₀ hx (Nat.le_succ q))
    have hxq : x ≤ x^(q+1) := by
      simpa only [pow_one] using pow_le_pow_right₀ hx (show 1 ≤ q+1 by omega)
    have hker (v : Slots k (P.order k)) (hv : ‖v‖ ≤ x^(q+1)) :
        |P.kernel c k v.1 v.2| ≤ x^a := by
      have hpair : ‖(c,v)‖ ≤ x^(q+1) := max_le (hsc.trans hxq) hv
      have hpow : 1+‖(c,v)‖ ≤ x^(q+2) := by
        rw [pow_succ x (q+1)]
        nlinarith only [hpair, one_le_pow₀ hx (n := q+1),
          mul_nonneg (pow_nonneg hx₀ (q+1)) (sub_nonneg.mpr hx₂)]
      calc
        _ ≤ (|P.kernel 0 k 0 0|+|L|)*(1+‖(c,v)‖)^(b+1) := hL.growth _
        _ ≤ x*(x^(q+2))^(b+1) := mul_le_mul hbias
          (pow_le_pow_left₀ (by positivity) hpow _) (by positivity) hx₀
        _ = x^a := by rw [← pow_mul, mul_comm, ← pow_succ]
    have hh (j : Fin n) : |h j| ≤ x^a := by
      let f := fun β : Fin (P.order k) → Fin n => match P.step k with
        | .input _ => (1 : ℝ)
        | _ => P.kernel c k (X j) (fun t => X (β t))
      have hpt (β) : |f β| ≤ x^a := by
        have he := hker (X j, fun t => X (β t)) (max_le (hX j)
          ((pi_norm_le_iff_of_nonneg (pow_nonneg hx₀ _)).2 fun t => hX (β t)))
        cases hstep : P.step k <;> simp only [f, hstep, abs_one] <;>
          first | exact he | exact one_le_pow₀ hx
      change |(∑ β, f β)/(n : ℝ)^(P.order k)| ≤ x^a
      rw [abs_div, abs_of_pos (pow_pos (Nat.cast_pos.mpr hn) _), div_le_iff₀ (pow_pos (Nat.cast_pos.mpr hn) _)]
      exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun β _ => hpt β).trans_eq (by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul,
          Nat.cast_pow, mul_comm]))
    have hG (j : Fin n) : |vectorValue (P.step k) w h j| ≤ x^(a+3) := by
      have hsum (v : Rows n) (hv : ∀ u, |v u| ≤ x^(a+2)) :
          |(∑ u, v u) * (1/√(n : ℝ))| ≤ x^(a+3) := by
        have hroot : 1 ≤ √(n : ℝ) := Real.one_le_sqrt.mpr (by exact_mod_cast hn)
        have hcoef : |1/√(n : ℝ)| ≤ 1 := by
          rw [abs_of_nonneg (by positivity)]
          simpa only [div_one] using one_div_le_one_div_of_le zero_lt_one hroot
        have ht : |∑ u, v u| ≤ ∑ _ : Fin n, x^(a+2) :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun u _ => hv u)
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at ht
        rw [abs_mul, pow_succ x (a+2)]
        exact (mul_le_mul_of_nonneg_left hcoef (abs_nonneg _)).trans (by
          rw [mul_one, mul_comm (x^(a+2))]
          exact ht.trans (mul_le_mul_of_nonneg_right hnx (pow_nonneg hx₀ _)))
      have noise (v : Programs.Idx H n) : |z.2 v| ≤ x :=
        (norm_le_pi_norm z.2 v).trans ((norm_snd_le z).trans hzx)
      cases hstep : P.step k with
      | register => simpa [vectorValue] using pow_nonneg hx₀ (a+3)
      | input v =>
        have hrow := (norm_le_pi_norm (z.1 j) v).trans ((norm_le_pi_norm z.1 j).trans ((norm_fst_le z).trans hzx))
        exact hrow.trans (by simpa only [pow_one] using pow_le_pow_right₀ hx (show 1 ≤ a+3 by omega))
      | matMul m tr v =>
        have hv : |v| ≤ x := by simpa only [σ,hstep] using hσ
        have hprod (i' j' u : Fin n) : |z.2 (m,i',j') * (v*h u)| ≤ x^(a+2) := by
          simp only [abs_mul]
          calc
            _ ≤ x*(x*x^a) := mul_le_mul (noise _) (mul_le_mul hv (hh u) (abs_nonneg _) hx₀)
              (mul_nonneg (abs_nonneg _) (abs_nonneg _)) hx₀
            _ = _ := by rw [pow_succ x (a+1), pow_succ]; ring
        cases tr with
        | false =>
          simp only [vectorValue, Bool.false_eq_true, if_false, Ops.linear_apply]
          exact hsum _ fun u => hprod j u u
        | true =>
          simp only [vectorValue, if_true, Ops.linearT_apply]
          apply hsum
          intro u
          change |(v*h u) * z.2 (m,u,j)| ≤ _
          rw [mul_comm (v*h u)]
          exact hprod u j u
    change ‖P.rows (k+1) w.c w.z i‖ ≤ _
    rw [primitive_rows_succ P k w]
    apply (pi_norm_le_iff_of_nonneg (pow_nonneg hx₀ _)).2
    have hold (j : Fin (k+k)) : |X i j| ≤ x^(a+3) :=
      (norm_le_pi_norm (X i) j).trans ((hX i).trans (pow_le_pow_right₀ hx (by
        dsimp only [a]
        nlinarith only [Nat.zero_le ((q+2)*b)])))
    intro j
    refine Fin.addCases (fun v => ?_) (fun v => ?_) j
    · refine Fin.lastCases ?_ (fun u => ?_) v
      · simpa only [RowLine.next, snocRow, Fin.append_left, Fin.snoc_last, Real.norm_eq_abs,
          RowLine.ofProgram] using hG i
      · simpa only [RowLine.next, snocRow, Fin.append_left, Fin.snoc_castSucc] using hold (u.castAdd k)
    · refine Fin.lastCases ?_ (fun u => ?_) v
      · simpa only [RowLine.next, snocRow, Fin.append_right, Fin.snoc_last] using
          (hh i).trans (pow_le_pow_right₀ hx (by omega : a ≤ a+3))
      · simpa only [RowLine.next, snocRow, Fin.append_right, Fin.snoc_castSucc] using hold (Fin.natAdd k u)

/-- The exponential Gaussian operator tail pays any fixed power of width. -/
private theorem pass_op_tail (m r : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
      Programs.matsLaw m n (Programs.NoRank.opBad m n) ≤ ENNReal.ofReal (C/(n : ℝ)^r) := by
  let ρ : ℝ := 81 * Real.exp (-8)
  have hp : 0 < ρ := by dsimp only [ρ]; positivity
  obtain ⟨D,hD⟩ := Programs.Univ.exists_bound_pow_mul r hp Programs.Stab.eighty_one_exp_lt_one
  refine ⟨(m : ℝ)*|D|, mul_nonneg (Nat.cast_nonneg _) (abs_nonneg _), ?_⟩
  intro n hn
  have hn₀ : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hρ : ρ^n ≤ |D|/(n : ℝ)^r := by
    apply (le_div_iff₀ (pow_pos hn₀ _)).2
    calc
      _ = (n : ℝ)^r * ρ^n := mul_comm _ _
      _ ≤ ((n : ℝ)+1)^r * ρ^n := mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ hn₀.le (le_add_of_nonneg_right zero_le_one) r) (pow_nonneg hp.le n)
      _ ≤ _ := (hD n).trans (le_abs_self _)
  refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun w _ =>
    (Programs.Stab.opNorm_bad_le m w n).trans (ENNReal.ofReal_le_ofReal hρ)).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg m), mul_div_assoc]

/-- P73 (26) on the unit cube transfers to the original primitive draws at every tail order. -/
private theorem primitive_cube_power_tail {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K j r : ℕ) :
    ∃ A C : ℝ, 1 ≤ A ∧ 0 ≤ C ∧ ∀ n : ℕ, 0 < n → primitiveLaw H (d+1) n
      {z | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, A*(n : ℝ) < ‖P.rows K c z i‖^j} ≤
        ENNReal.ofReal (C/(n : ℝ)^r) := by
  let m := (H+1)+(d+1)
  obtain ⟨t,C,hC,hcube⟩ := rowMoment_cube P.encoded K j r (B := 1) zero_le_one
  obtain ⟨D,hD,hop⟩ := pass_op_tail m r
  refine ⟨max 1 t,D+C,le_max_left _ _,add_nonneg hD hC,?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  let bad := {z : Draw H d n | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, max 1 t*(n : ℝ) < ‖P.rows K c z i‖^j}
  let A := {W : Programs.Idx m n → ℝ | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ t < Programs.Outer.momA j (P.encoded.rows K c n W)}
  obtain ⟨lift,hlift,hmatch⟩ := gaussian_completion H (d+1) n
  have hsub : Prod.fst ⁻¹' bad ⊆ lift ⁻¹' A := by
    rintro ⟨z,w⟩ ⟨c,hc,i,hi⟩
    refine ⟨c,hc,?_⟩
    rw [rows_of_completion P (hmatch z w)]
    apply (lt_div_iff₀ (Nat.cast_pos.mpr hn : (0 : ℝ) < n)).2
    have hsum := Finset.single_le_sum (s := Finset.univ)
      (f := fun i => (1+‖P.rows K c z i‖)^j) (fun _ _ => by positivity) (Finset.mem_univ i)
    exact (mul_le_mul_of_nonneg_right (le_max_right 1 t) (Nat.cast_nonneg n)).trans_lt
      (hi.trans_le ((pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) _).trans hsum))
  have hprob : μ bad ≤ Programs.matsLaw m n A := by
    calc
      _ = (μ.prod (Programs.matsLaw ((d+1)+1) n)) (Prod.fst ⁻¹' bad) := by
        rw [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one]
      _ ≤ _ := (measure_mono hsub).trans (hlift.measure_preimage_le A)
  exact hprob.trans ((hcube n hn).trans ((add_le_add_right (hop n hn) _).trans_eq (by
    rw [← ENNReal.ofReal_add (div_nonneg hD (pow_nonneg (Nat.cast_nonneg n) _))
      (div_nonneg hC (pow_nonneg (Nat.cast_nonneg n) _)), add_div])))

/-- The maximum primitive entry has at most a quadratic width cost in every moment. -/
private theorem primitive_noise_power (k : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n : ℕ, 0 < n →
      Integrable (fun z : Draw H d n => (max 1 ‖z‖)^k) (primitiveLaw H (d+1) n) ∧
      (∫ z : Draw H d n, (max 1 ‖z‖)^k ∂primitiveLaw H (d+1) n) ≤ A*(n : ℝ)^2 := by
  classical
  let γ := gaussianReal (0 : ℝ) 1
  let b := ∫ x : ℝ, |x|^k ∂γ
  have hb : 0 ≤ b := integral_nonneg fun x => pow_nonneg (abs_nonneg x) k
  refine ⟨1+((d+1 : ℕ) + (H : ℝ))*b, by positivity, ?_⟩
  intro n hn
  let I := (Fin n × Fin (d+1)) ⊕ Programs.Idx H n
  let coord (v : I) (z : Draw H d n) := v.elim (fun j => z.1 j.1 j.2) (fun j => z.2 j)
  let μ := primitiveLaw H (d+1) n
  have hcoord (v : I) : MeasurePreserving (coord v) μ γ := by
    cases v with
    | inl j => exact (measurePreserving_eval (fun _ : Fin (d+1) => γ) j.2).comp
        ((measurePreserving_eval (fun _ : Fin n => Programs.stdPi (d+1)) j.1).comp measurePreserving_fst)
    | inr j => exact (measurePreserving_eval (fun _ : Programs.Idx H n => γ) j).comp measurePreserving_snd
  have hiγ : Integrable (fun x : ℝ => |x| ^ k) γ := by
    simpa only [Real.norm_eq_abs, id_eq] using
      (memLp_id_gaussianReal' (μ := 0) (v := 1) (k : ℝ≥0∞) (ENNReal.natCast_ne_top k)).integrable_norm_pow'
  have hi (v : I) : Integrable (fun z => |coord v z|^k) μ :=
    (hcoord v).integrable_comp_of_integrable hiγ
  have he (v : I) : (∫ z, |coord v z|^k ∂μ) = b := by
    have hm := integral_map (μ := μ) (φ := coord v) (f := fun x : ℝ => |x|^k)
      (hcoord v).measurable.aemeasurable ((measurable_id.abs.pow_const k).aestronglyMeasurable)
    rw [(hcoord v).map_eq] at hm
    exact hm.symm
  letI : Nonempty I := ⟨Sum.inl (⟨0,hn⟩,0)⟩
  have hpoint (z : Draw H d n) : (max 1 ‖z‖)^k ≤ 1 + ∑ v : I, |coord v z|^k := by
    obtain ⟨v,hv⟩ := Finite.exists_max (fun v : I => |coord v z|)
    have hnorm : ‖z‖ ≤ |coord v z| := max_le
      ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun i =>
        (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => hv (Sum.inl (i,j)))
      ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => hv (Sum.inr j))
    rcases le_total ‖z‖ 1 with h | h
    · rw [max_eq_left h, one_pow]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => by positivity)
    · rw [max_eq_right h]
      exact (pow_le_pow_left₀ (norm_nonneg _) hnorm k).trans
        ((Finset.single_le_sum (fun u _ => pow_nonneg (abs_nonneg (coord u z)) k) (Finset.mem_univ v)).trans
          (le_add_of_nonneg_left zero_le_one))
  have hint := (integrable_const (μ := μ) (1 : ℝ)).add (integrable_finsetSum Finset.univ fun v _ => hi v)
  have hpow : Integrable (fun z : Draw H d n => (max 1 ‖z‖)^k) μ := by
    apply hint.mono' ((measurable_const.max measurable_norm).pow_const k).aestronglyMeasurable
    exact ae_of_all _ fun z => by
      rw [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (zero_le_one.trans (le_max_left (1 : ℝ) ‖z‖)) _)]
      exact hpoint z
  refine ⟨hpow, (integral_mono hpow hint hpoint).trans ?_⟩
  rw [integral_add (integrable_const _) (integrable_finsetSum _ fun v _ => hi v),
    integral_finsetSum _ fun v _ => hi v]
  simp only [he, integral_const, probReal_univ, one_smul, Finset.sum_const, Finset.card_univ,
    I, Programs.Idx, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_add, Nat.cast_one, Nat.cast_mul]
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hn₂ : (n : ℝ) ≤ (n : ℝ)^2 := by nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (sub_nonneg.mpr hn₁)]
  nlinarith only [hn₁,hn₂,mul_nonneg (sub_nonneg.mpr hn₂) (mul_nonneg
    (show 0 ≤ (d : ℝ)+1 by positivity) hb)]

/-- Arbitrary-order unit-cube tails absorb the polynomial cost on exceptional Gaussian draws. -/
private theorem unit_cube_power {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∃ U : Draw H d n → ℝ,
      Measurable U ∧ Integrable U (primitiveLaw H (d+1) n) ∧
      (∫ z, U z ∂primitiveLaw H (d+1) n) ≤ C * n ∧ ∀ z, 1 ≤ U z ∧
        ∀ c : Rows J, ‖c‖ ≤ 1 → ∀ i, ‖P.rows K c z i‖^k ≤ U z := by
  obtain ⟨D,q,hD,hcoarse⟩ := primitive_coarse_rows P K
  let m := q*k
  let r := 2*m+2
  obtain ⟨B₀,hB₀,hraw⟩ := primitive_noise_power (H := H) (d := d) (2*m)
  obtain ⟨A,C,hA,hC,htail⟩ := primitive_cube_power_tail P K k r
  have hD₀ : 0 ≤ D := by linarith
  let B₁ := D^(2*m)*B₀
  have hB₁ : 0 ≤ B₁ := mul_nonneg (pow_nonneg hD₀ _) hB₀
  refine ⟨A+B₁+C, by linarith, ?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  let Z := fun z : Draw H d n => max 1 ‖z‖
  let X := fun z : Draw H d n => (D*(n : ℝ))*Z z
  let S := {z : Draw H d n | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, A*(n : ℝ) < ‖P.rows K c z i‖^k}
  let T := toMeasurable μ S
  have hT : MeasurableSet T := measurableSet_toMeasurable _ _
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hn₀ : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hnr := pow_pos hn₀ r
  let s := (n : ℝ)^r
  let I := T.indicator (fun _ => (1 : ℝ))
  let U := fun z => A*n + (X z)^(2*m)/s + s * I z
  have hX : Measurable X := measurable_const.mul (measurable_const.max measurable_norm)
  have hI : Measurable I := measurable_const.indicator hT
  have hI₀ (z) : 0 ≤ I z := by
    by_cases hz : z ∈ T <;> simp [I,hz]
  have hX₀ (z) : 0 ≤ X z := mul_nonneg (mul_nonneg hD₀ hn₀.le) (zero_le_one.trans (le_max_left _ _))
  have hU₀ (z) : A*n ≤ U z := by
    dsimp only [U]
    linarith only [div_nonneg (pow_nonneg (hX₀ z) (2*m)) hnr.le, mul_nonneg hnr.le (hI₀ z)]
  obtain ⟨hiZ,hEZ⟩ := hraw n hn
  have hpow (z) : X z^(2*m) = (D*(n : ℝ))^(2*m)*Z z^(2*m) := mul_pow _ _ _
  have hiX : Integrable (fun z => X z^(2*m)) μ := by
    simpa only [hpow] using hiZ.const_mul ((D*(n : ℝ))^(2*m))
  have hEX : (∫ z, X z^(2*m) ∂μ) ≤ B₁*s := by
    simp_rw [hpow]
    rw [integral_const_mul]
    calc
      _ ≤ (D*(n : ℝ))^(2*m)*(B₀*(n : ℝ)^2) :=
        mul_le_mul_of_nonneg_left hEZ (pow_nonneg (mul_nonneg hD₀ hn₀.le) _)
      _ = _ := by simp only [B₁,s,r,pow_add,mul_pow]; ring
  have hiI : Integrable I μ := (integrable_const (1 : ℝ)).indicator hT
  have hET : μ.real T ≤ C/s := by
    rw [Measure.real, measure_toMeasurable]
    simpa only [ENNReal.toReal_ofReal (div_nonneg hC hnr.le)] using
      ENNReal.toReal_mono ENNReal.ofReal_ne_top (htail n hn)
  refine ⟨U, (measurable_const.add ((hX.pow_const _).div_const _)).add (measurable_const.mul hI),
    ((integrable_const _).add (hiX.div_const _)).add (hiI.const_mul _), ?_, ?_⟩
  · change (∫ z, A*n + X z^(2*m)/s + s * I z ∂μ) ≤ _
    rw [integral_add ((integrable_const _).add (hiX.div_const _)) (hiI.const_mul _),
      integral_add (integrable_const _) (hiX.div_const _), integral_div, integral_const_mul,
      integral_const, probReal_univ, one_smul, show (∫ z, I z ∂μ) = μ.real T by
        simpa only [I, smul_eq_mul, mul_one] using integral_indicator_const (μ := μ) (1 : ℝ) hT]
    have h₁ : (∫ z, X z^(2*m) ∂μ)/s ≤ B₁ := (div_le_iff₀ hnr).2 hEX
    have h₂ : s * μ.real T ≤ C := by
      rw [mul_comm]
      exact (le_div_iff₀ hnr).1 hET
    nlinarith only [h₁,h₂,mul_nonneg (add_nonneg hB₁ hC) (sub_nonneg.mpr hn₁)]
  · intro z
    refine ⟨(one_le_mul_of_one_le_of_one_le hA hn₁).trans (hU₀ z),?_⟩
    intro c hc i
    by_cases hz : z ∈ T
    · have hZ : 1 ≤ Z z := le_max_left _ _
      have hDn : 1 ≤ D*(n : ℝ) := one_le_mul_of_one_le_of_one_le (by linarith) hn₁
      have hxDn : D*(n : ℝ) ≤ X z := le_mul_of_one_le_right (mul_nonneg hD₀ hn₀.le) hZ
      have hxZ : Z z ≤ X z := le_mul_of_one_le_left (zero_le_one.trans hZ) hDn
      have he := hcoarse n hn z c (X z)
        ((le_mul_of_one_le_right hD₀ hn₁).trans hxDn)
        ((le_mul_of_one_le_left hn₀.le (by linarith : 1 ≤ D)).trans hxDn)
        ((le_max_right _ _).trans hxZ) (hc.trans (hZ.trans hxZ)) i
      have hval : ‖P.rows K c z i‖^k ≤ X z^m := by
        simpa only [m,pow_mul] using pow_le_pow_left₀ (norm_nonneg _) he k
      have ham : X z^m ≤ X z^(2*m)/s + s := by
        rw [Nat.mul_comm 2 m,pow_mul]
        have h' : X z^m*s ≤ (X z^m)^2 + s*s := by
          nlinarith only [sq_nonneg (X z^m-s),sq_nonneg (X z^m),sq_nonneg s]
        calc
          _ ≤ ((X z^m)^2 + s*s)/s := (le_div_iff₀ hnr).2 h'
          _ = _ := by rw [add_div, mul_div_cancel_right₀ _ hnr.ne']
      dsimp only [U,I]
      rw [Set.indicator_of_mem hz,mul_one]
      linarith only [hval,ham,mul_nonneg (zero_le_one.trans hA) hn₀.le]
    · exact (le_of_not_gt fun he => hz ((subset_toMeasurable μ S) ⟨c,hc,i,he⟩)).trans (hU₀ z)

/-- Reciprocal cutoff slots make the constant polynomial in the radius of the signal cube. -/
private theorem primitive_box_power {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ V : Draw H d n → ℝ, Measurable V ∧ Integrable V (primitiveLaw H (d+1) n) ∧
        (∫ z, V z ∂primitiveLaw H (d+1) n) ≤ (n : ℝ)*(C*(1+2*R)^q) ∧ ∀ z, 1 ≤ V z ∧
          ∀ c : Rows J, ‖c‖ ≤ R → ∀ i, ‖P.rows K c z i‖^k ≤ V z := by
  classical
  let Q := Classical.choice (cutoffProgram_exists P)
  let e := (∑ b : Fin K, Q.w b.val)+1
  let t := e*(k+1)
  have ht : 0 < t := Nat.mul_pos (Nat.succ_pos _) (Nat.succ_pos _)
  choose A hA ha using fun b : Fin (K+1) => unit_cube_power Q.program b.val t
  let C : ℝ := 1 + ∑ b, A b
  have hC : 0 ≤ C := add_nonneg zero_le_one (Finset.sum_nonneg fun b _ => hA b)
  refine ⟨C,t,hC,?_⟩
  intro n hn R hR
  choose U hUm hUi hUE hU using fun b => ha b n hn
  let S (z : Draw H d n) := 1 + ∑ b, U b z
  let F := (1+2*R)^t
  have hFR : 1 ≤ 1+2*R := by linarith
  have hF : 1 ≤ F := one_le_pow₀ hFR
  have hS (z) : 1 ≤ S z := le_add_of_nonneg_right (Finset.sum_nonneg
    fun b _ => zero_le_one.trans (hU b z).1)
  have hSi : Integrable S (primitiveLaw H (d+1) n) := (integrable_const _).add (integrable_finsetSum _ fun b _ => hUi b)
  refine ⟨fun z => F*S z, measurable_const.mul (measurable_const.add
    (Finset.measurable_sum _ fun b _ => hUm b)), hSi.const_mul _, ?_, ?_⟩
  · have hsum := Finset.sum_le_sum (s := Finset.univ) (fun b _ => hUE b)
    have hES : (∫ z, S z ∂primitiveLaw H (d+1) n) ≤ C*n := by
      dsimp only [S]
      rw [integral_add (integrable_const _) (integrable_finsetSum _ fun b _ => hUi b),
        integral_finsetSum _ fun b _ => hUi b, integral_const, probReal_univ, one_smul]
      simp only [C,add_mul,one_mul,Finset.sum_mul]
      exact add_le_add (by exact_mod_cast hn : 1 ≤ (n : ℝ)) hsum
    rw [integral_const_mul]
    exact (mul_le_mul_of_nonneg_left hES (zero_le_one.trans hF)).trans_eq (by dsimp only [F]; ring)
  · intro z
    refine ⟨one_le_mul_of_one_le_of_one_le hF (hS z),?_⟩
    intro c hc i
    let y := S z ^ (t : ℝ)⁻¹
    have hy : 1 ≤ y := Real.one_le_rpow (hS z) (inv_nonneg.mpr (Nat.cast_nonneg _))
    have hyp : y^t = S z := by
      exact Real.rpow_inv_natCast_pow (zero_le_one.trans (hS z)) ht.ne'
    let j := ⌈R*y⌉₊
    let a := (j : ℝ)+1
    have hRy := Nat.le_ceil (R*y)
    have haR : R ≤ a := (le_mul_of_one_le_right (zero_le_one.trans hR) hy).trans (by dsimp [a,j]; linarith)
    have hay : y ≤ a := (le_mul_of_one_le_left (zero_le_one.trans hy) hR).trans (by dsimp [a,j]; linarith)
    have ha₁ := hR.trans haR
    have hap := zero_lt_one.trans_le ha₁
    have ha' : a ≤ (1+2*R)*y := by
      have hlt := Nat.ceil_lt_add_one (mul_nonneg (zero_le_one.trans hR) (zero_le_one.trans hy))
      dsimp only [a,j]
      nlinarith only [hlt,hy,mul_nonneg (sub_nonneg.mpr hR) (zero_le_one.trans hy)]
    let v : Rows (J+1) := Fin.cons a⁻¹ (fun b => c b/a)
    have hv : ‖v‖ ≤ 1 := by
      apply (pi_norm_le_iff_of_nonneg zero_le_one).2
      intro b
      refine Fin.cases ?_ (fun b => ?_) b
      · simp only [v,Fin.cons_zero,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hap)]
        simpa only [one_div, inv_one] using one_div_le_one_div_of_le zero_lt_one ha₁
      · simp only [v,Fin.cons_succ,Real.norm_eq_abs,abs_div,abs_of_pos hap]
        exact (div_le_one hap).2 (((norm_le_pi_norm c b).trans hc).trans haR)
    have hbnd (m : ℕ) (hm : m ≤ K) (u : Fin n) : ‖Q.program.rows m v z u‖ ≤ a := by
      let b : Fin (K+1) := ⟨m,Nat.lt_succ_of_le hm⟩
      have hterm := Finset.single_le_sum (f := fun b => U b z) (fun b _ => zero_le_one.trans (hU b z).1)
        (Finset.mem_univ b)
      have hpow : ‖Q.program.rows m v z u‖^t ≤ y^t := by
        rw [hyp]
        exact ((hU b z).2 v hv u).trans (hterm.trans (le_add_of_nonneg_left zero_le_one))
      exact ((pow_le_pow_iff_left₀ (norm_nonneg _) (zero_le_one.trans hy) ht.ne').1 hpow).trans hay
    have hrow := Q.rows_eq j v (by simp [v,a]) (hv.trans ha₁) z K hbnd i
    have hdecode : (fun b : Fin J => ((j : ℝ)+1)*v b.succ) = c := by
      funext b
      change a*(c b/a) = c b
      field_simp [hap.ne']
    rw [hdecode] at hrow
    have hnorm : ‖P.rows K c z i‖ ≤ a^e := by
      rw [hrow]
      apply (pi_norm_le_iff_of_nonneg (pow_nonneg hap.le _)).2
      let w := Q.program.rows K v z i
      have term (b : Fin K) (u : Fin (K+K)) : |a^(Q.w b.val)*w u| ≤ a^e := by
        rw [abs_mul,abs_of_nonneg (pow_nonneg hap.le _)]
        exact (mul_le_mul (pow_le_pow_right₀ ha₁ (Finset.single_le_sum
          (f := fun b : Fin K => Q.w b.val) (fun _ _ => Nat.zero_le _) (Finset.mem_univ b)))
          ((norm_le_pi_norm w u).trans (hbnd K le_rfl i)) (abs_nonneg _) (pow_nonneg hap.le _)).trans_eq
            (pow_succ _ _).symm
      intro u
      refine Fin.addCases (fun b => ?_) (fun b => ?_) u
      · simpa only [unpackRow,Fin.addCases_left,Real.norm_eq_abs] using term b (b.castAdd K)
      · simpa only [unpackRow,Fin.addCases_right,Real.norm_eq_abs] using term b (Fin.natAdd K b)
    calc
      ‖P.rows K c z i‖^k ≤ (a^e)^k := pow_le_pow_left₀ (norm_nonneg _) hnorm k
      _ ≤ a^t := by rw [← pow_mul]; exact pow_le_pow_right₀ ha₁ (Nat.mul_le_mul_left e (Nat.le_succ k))
      _ ≤ ((1+2*R)*y)^t := pow_le_pow_left₀ hap.le ha' t
      _ = F*S z := by rw [mul_pow,hyp]

/-- One integrable bound covers the scalar cube, every primitive row, and the initial transposes. -/
private theorem pass_program_envelope {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ)
    (hi : p.InitStable) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ M : Draw H d n → ℝ, Integrable (fun z => M z^k) (primitiveLaw H (d+1) n) ∧
        (∫ z, M z^k ∂primitiveLaw H (d+1) n) ≤ (n : ℝ)*(C*(1+2*R)^q) ∧
        ∀ z, 2 ≤ M z ∧ max R (B : ℝ) ≤ M z ∧
          (∀ m : Fin H, Programs.Stab.OpNormLe (fun i j => initial p z (.middle m j i)) (M z)) ∧
          ∀ c : Rows J, ‖c‖ ≤ R → ∀ i, ‖P.rows K c z i‖ ≤ M z := by
  let t := k+1
  obtain ⟨C,q,hC,hP⟩ := primitive_box_power P K t
  obtain ⟨A,hA⟩ := Programs.Univ.integral_theta_pow_le (M := H) Programs.Univ.subG_gaussian
    Programs.Univ.hasSubgaussianMGF_gaussian (C₀ := 8) (by norm_num) (by norm_num) t
  let D := ((B : ℝ)+3)^t
  have hD : 0 ≤ D := pow_nonneg (by positivity) _
  refine ⟨D+|A|+C,max t q,by positivity,?_⟩
  intro n hn R hR
  let μ := primitiveLaw H (d+1) n
  let θ (z : Draw H d n) := Programs.Univ.Theta 8 n z.2
  let base := R+2+(B : ℝ)
  have hb : 1 ≤ base := by dsimp [base]; linarith [Nat.cast_nonneg (α := ℝ) B]
  let F := (1+2*R)^(max t q)
  have hR' : 1 ≤ 1+2*R := by linarith
  have hF : 1 ≤ F := one_le_pow₀ hR'
  have hbR : base^t ≤ D*F := calc
    _ ≤ (((B : ℝ)+3)*(1+2*R))^t := pow_le_pow_left₀ (zero_le_one.trans hb) (by
      dsimp [base]
      nlinarith only [hR, mul_nonneg (Nat.cast_nonneg (α := ℝ) B) (zero_le_one.trans hR)]) _
    _ ≤ _ := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hR' (le_max_left t q)) hD
  obtain ⟨V,hVm,hVi,hEV,hV⟩ := hP n hn R hR
  let Y := fun z => (base^t + θ z^t) + V z
  let M := fun z => Y z ^ (t : ℝ)⁻¹
  have hθ (z : Draw H d n) : 1 ≤ θ z := Programs.Univ.one_le_Theta (by norm_num) n z.2
  have hx (z) : 1 ≤ Y z := by
    dsimp only [Y]
    linarith only [one_le_pow₀ hb (n := t),pow_nonneg (zero_le_one.trans (hθ z)) t,(hV z).1]
  have hm (z) : 1 ≤ M z := Real.one_le_rpow (hx z) (inv_nonneg.mpr (Nat.cast_nonneg _))
  have he (z) : M z^t = Y z := by
    exact Real.rpow_inv_natCast_pow (zero_le_one.trans (hx z)) (Nat.succ_ne_zero k)
  have hle (z) : M z^k ≤ Y z := (pow_le_pow_right₀ (hm z) (Nat.le_succ k)).trans_eq (he z)
  have hθm : Measurable θ := (Programs.Univ.measurable_theta _).comp measurable_snd
  have hθi : Integrable (fun z => θ z^t) μ := (hA n).1.comp_snd _
  have hθE : (∫ z, θ z^t ∂μ) ≤ A := by
    change (∫ z : Draw H d n, (fun W => Programs.Univ.Theta 8 n W^t) z.2 ∂
      (Measure.pi (fun _ : Fin n => Programs.stdPi (d+1))).prod _) ≤ A
    rw [integral_fun_snd,probReal_univ,one_smul]
    exact (hA n).2
  have hYi : Integrable Y μ := ((integrable_const _).add hθi).add hVi
  have hYm : Measurable Y := (measurable_const.add (hθm.pow_const _)).add hVm
  have hMi : Integrable (fun z => M z^k) μ := hYi.mono'
    ((hYm.pow_const ((t : ℝ)⁻¹)).pow_const k).aestronglyMeasurable (ae_of_all _ fun z => by
      simpa only [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (zero_le_one.trans (hm z)) k)] using hle z)
  refine ⟨M,hMi,(integral_mono hMi hYi hle).trans ?_,?_⟩
  · change (∫ z, base^t+θ z^t+V z ∂μ) ≤ _
    rw [integral_add ((integrable_const _).add hθi) hVi, integral_add (integrable_const _) hθi,
      integral_const,probReal_univ,one_smul]
    have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
    have hbase := hbR.trans (le_mul_of_one_le_left (mul_nonneg hD (zero_le_one.trans hF)) hn₁)
    have htheta := hθE.trans ((le_abs_self A).trans (le_mul_of_one_le_left (abs_nonneg A)
      (one_le_mul_of_one_le_of_one_le hn₁ hF)))
    have hV' := hEV.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ hR' (le_max_right t q)) hC) (Nat.cast_nonneg n))
    change _ ≤ (n : ℝ)*((D+|A|+C)*F)
    linarith only [hbase,htheta,hV']
  · intro z
    have root {x : ℝ} (hx₀ : 0 ≤ x) (h : x^t ≤ Y z) : x ≤ M z :=
      (pow_le_pow_iff_left₀ hx₀ (zero_le_one.trans (hm z)) (Nat.succ_ne_zero k)).1 (h.trans_eq (he z).symm)
    have hbase : base ≤ M z := root (zero_le_one.trans hb) (by
      dsimp only [Y]; linarith only [pow_nonneg (zero_le_one.trans (hθ z)) t,(hV z).1])
    have htM : θ z ≤ M z := root (zero_le_one.trans (hθ z)) (by
      dsimp only [Y]; linarith only [pow_nonneg (zero_le_one.trans hb) t,(hV z).1])
    have hnB := Nat.cast_nonneg (α := ℝ) B
    refine ⟨(by dsimp [base] at hbase; linarith),max_le (by dsimp [base] at hbase; linarith)
      (by dsimp [base] at hbase; linarith),?_,?_⟩
    · intro m v
      have hop := Programs.Stab.opNormLe_transpose (Programs.Univ.opNormLe_theta (by norm_num : (0 : ℝ) ≤ 8) z.2 m)
      have heq (i j : Fin n) : initial p z (.middle m j i) = Programs.blk z.2 m j i / √(n : ℝ) := by
        have hinit : initial p z (.middle m j i) = (n : ℝ)^(-(1/2) : ℝ)*z.2 (m,j,i) :=
          initial_matrix_eq p hi z m false j i
        rw [hinit, Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow]
        change (√(n : ℝ))⁻¹ * z.2 (m,j,i) = z.2 (m,j,i) / √(n : ℝ)
        rw [div_eq_mul_inv,mul_comm]
      simp_rw [heq]
      exact (hop v).trans (mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ (zero_le_one.trans (hθ z)) htM 2) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    · intro c hc i
      exact root (norm_nonneg _) (((hV z).2 c hc i).trans
        (le_add_of_nonneg_left (add_nonneg (pow_nonneg (zero_le_one.trans hb) _)
          (pow_nonneg (zero_le_one.trans (hθ z)) _))))

/-- Hidden adjoints can change through either a hidden update or the normalized readout. -/
private def hiddenFreeze : ℝ :=
  min p.r (p.c (Fin.last (H+1)) - p.b (Fin.last (H+1)))

/-- The reverse recursion visits the gate of layer H − j at its j-th step. -/
private def passGate {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) (i : Fin n) : ℝ :=
  deriv E.φ (preact E.φ E.data W (H-j) b i)

/-- Local forcing terms for the reverse pass, before propagation through the frozen transposes. -/
private structure PassSources {n : ℕ} (W W₀ : Weights H d n) (M : ℝ) : Prop where
  ordinary : ∀ b back e, |E.jacobianFactor p W b back e| ≤ M ∧
    |E.jacobianFactor p W₀ b back e| ≤ M
  forward : ∀ (b : Fin B) (e : Edge H d n), (n : ℝ)^(freezeLoss p e.layer) *
    |E.jacobianFactor p W b false e - E.jacobianFactor p W₀ b false e| ≤ M
  readout : ∀ i, |(n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    (W (.output i) - W₀ (.output i)))| ≤ M
  gate : ∀ j ≤ H, ∀ b i, |E.passGate W j b i| ≤ M
  gateDrift : ∀ j ≤ H, ∀ b i, |(n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    upstream E.φ E.data W₀ j b i) * (E.passGate W j b i - E.passGate W₀ j b i)| ≤ M
  matrix : ∀ m : Fin H, Programs.Stab.OpNormLe (fun i v => W₀ (.middle m v i)) M
  update : ∀ j (hj : j < H) b i,
    |∑ v, (n : ℝ)^(hiddenFreeze p) * (W (.middle ⟨H-1-j, by omega⟩ v i) -
      W₀ (.middle ⟨H-1-j, by omega⟩ v i)) * ((n : ℝ)^p.outInit *
      upstream E.φ E.data W j b v * E.passGate W j b v)| ≤ M

/-- A diagonal gate and an additive row source cost at most two powers of the common bound. -/
private theorem pass_budget_step {M N : ℝ} (hM : 2 ≤ M) (hN : 0 ≤ N) (a : ℕ) :
    M * (N * M^a) + N * M ≤ N * M^(a+2) := by
  have h₁ : 1 ≤ M := by linarith
  have h₀ := zero_le_one.trans h₁
  have hterm : M ≤ M^(a+1) := by
    rw [pow_succ]
    simpa only [one_mul] using mul_le_mul_of_nonneg_right (one_le_pow₀ h₁ (n := a)) h₀
  calc
    _ = N * (M^(a+1) + M) := by rw [pow_succ]; ring
    _ ≤ N * (M^(a+1) * 2) := mul_le_mul_of_nonneg_left (by linarith only [hterm]) hN
    _ ≤ N * M^(a+2) := by
      rw [pow_succ M (a+1)]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hM (pow_nonneg h₀ _)) hN

/-- The executed adjoint error is propagated in Euclidean norm even for reused matrix draws. -/
private theorem pass_sensitivity_l2 {n : ℕ} {W W₀ : Weights H d n} {M : ℝ}
    (hM : 2 ≤ M) (h : E.PassSources p W W₀ M) (b : Fin B) (v : Fin (H+1)) :
    ProgramsAS.l2 (fun i => (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
      (sensitivity E.φ E.data W v.val b i - sensitivity E.φ E.data W₀ v.val b i))) ≤
      √(n : ℝ) * M^(4*H+3) := by
  let σ := (n : ℝ)^(hiddenFreeze p)
  let τ := (n : ℝ)^p.outInit
  let U (A : Weights H d n) (j : ℕ) := upstream E.φ E.data A j b
  let du (j : ℕ) := fun i => σ * (τ * (U W j i - U W₀ j i))
  let ds (j : ℕ) := fun i => σ * (τ * (U W j i * E.passGate W j b i -
    U W₀ j i * E.passGate W₀ j b i))
  have h₁ : 1 ≤ M := by linarith
  have h₀ := zero_le_one.trans h₁
  have hsqrt := Real.sqrt_nonneg (n : ℝ)
  have gateStep (j : ℕ) (hj : j ≤ H) :
      ProgramsAS.l2 (ds j) ≤ M * ProgramsAS.l2 (du j) + √(n : ℝ) * M := by
    let A := fun i => E.passGate W j b i * du j i
    let G := fun i => σ * (τ * U W₀ j i) * (E.passGate W j b i - E.passGate W₀ j b i)
    have he : ds j = A + G := by
      funext i
      dsimp only [ds, A, G, du, Pi.add_apply]
      ring
    have hA : ProgramsAS.l2 A ≤ M * ProgramsAS.l2 (du j) := by
      calc
        _ ≤ ProgramsAS.l2 (fun i => M * |du j i|) := ProgramsAS.l2_mono (fun i => by
          rw [show |A i| = |E.passGate W j b i| * |du j i| from abs_mul _ _]
          exact mul_le_mul_of_nonneg_right (h.gate j hj b i) (abs_nonneg _))
        _ = _ := by rw [ProgramsAS.l2_const_mul, abs_of_nonneg h₀, ProgramsAS.l2_abs]
    rw [he]
    exact (ProgramsAS.l2_add_le A G).trans (add_le_add hA
      (ProgramsAS.l2_le_of_abs_le (v := G) (h.gateDrift j hj b)))
  have ub (j : ℕ) (hj : j ≤ H) : ProgramsAS.l2 (du j) ≤ √(n : ℝ) * M^(4*j+1) := by
    induction j with
    | zero => simpa only [Nat.mul_zero, Nat.zero_add, pow_one] using
        (ProgramsAS.l2_le_of_abs_le (v := du 0) h.readout)
    | succ j ih =>
      have hj' : j < H := hj
      let m : Fin H := ⟨H-1-j, by omega⟩
      let A := fun i => ∑ w, W₀ (.middle m w i) * ds j w
      let F := fun i => ∑ w, σ * (W (.middle m w i) - W₀ (.middle m w i)) *
        (τ * U W j w * E.passGate W j b w)
      have he : du (j+1) = A + F := by
        funext i
        simp only [du, U, upstream, dif_pos hj', Ops.linearT_apply, mul_one, Pi.add_apply,
          A, F, ds, passGate, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro w _
        dsimp only [m, U]
        ring
      have hs := (gateStep j hj'.le).trans ((add_le_add_right
        (mul_le_mul_of_nonneg_left (ih hj'.le) h₀) _).trans
          (pass_budget_step hM hsqrt (4*j+1)))
      have hA := ProgramsAS.l2_mulVec_le h₀ (h.matrix m) (ds j)
      have hF := ProgramsAS.l2_le_of_abs_le (v := F) (h.update j hj' b)
      rw [he]
      calc
        _ ≤ ProgramsAS.l2 A + ProgramsAS.l2 F := ProgramsAS.l2_add_le _ _
        _ ≤ M * (√(n : ℝ) * M^(4*j+1+2)) + √(n : ℝ) * M :=
          add_le_add (hA.trans (mul_le_mul_of_nonneg_left hs h₀)) hF
        _ ≤ _ := by
          simpa only [show 4*j+1+2+2 = 4*(j+1)+1 by omega] using
            pass_budget_step hM hsqrt (4*j+1+2)
  let j := H-v.val
  have hj : j ≤ H := Nat.sub_le _ _
  have hv : H-j = v.val := by dsimp [j]; omega
  have he : (fun i => σ * (τ * (sensitivity E.φ E.data W v.val b i -
      sensitivity E.φ E.data W₀ v.val b i))) = ds j := by
    simp only [ds, U, passGate, hv, sensitivity]
  change ProgramsAS.l2 (fun i => σ * (τ * (sensitivity E.φ E.data W v.val b i -
    sensitivity E.φ E.data W₀ v.val b i))) ≤ _
  rw [he]
  exact (gateStep j hj).trans ((add_le_add_right (mul_le_mul_of_nonneg_left (ub j hj) h₀) _).trans
    ((pass_budget_step hM hsqrt (4*j+1)).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ h₁ (show 4*j+1+2 ≤ 4*H+3 by omega)) hsqrt)))

/-- Combining all reverse depths costs only the number of passes, columns, and layers. -/
private theorem pass_error_rows {n J : ℕ} (U : Fin J → Weights H d n) (W₀ : Weights H d n)
    {M : ℝ} (hM : 2 ≤ M) (hg : p.InitFaithful) (h : ∀ u, E.PassSources p (U u) W₀ M) :
    let N := (Fintype.card (Fin J × Fin B × Fin (H+1)) : ℝ) + 1
    ∃ D : Rows n, (∀ i, 1 ≤ D i) ∧ (∑ i, D i^2) ≤ (n : ℝ) * (N * M^(4*H+3))^2 ∧
      ∀ (u : Fin J) (b : Fin B) (back : Bool) (e : Edge H d n), (n : ℝ)^(freezeLoss p e.layer) *
        |E.jacobianFactor p (U u) b back e - E.jacobianFactor p W₀ b back e| ≤ edgeRowMax D e := by
  classical
  let I := Fin J × Fin B × Fin (H+1)
  let f (v : I) (i : Fin n) := (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    (sensitivity E.φ E.data (U v.1) v.2.2.val v.2.1 i - sensitivity E.φ E.data W₀ v.2.2.val v.2.1 i))
  let K := M^(4*H+3)
  let D (i : Fin n) := √(M^2 + ∑ v : I, f v i ^ 2)
  have hm : 1 ≤ M := by linarith
  have hm₀ := zero_le_one.trans hm
  have hK : M ≤ K := by
    simpa only [pow_one] using pow_le_pow_right₀ hm (show 1 ≤ 4*H+3 by omega)
  have hsum (i : Fin n) : 0 ≤ ∑ v : I, f v i^2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hD (i : Fin n) : M ≤ D i := Real.le_sqrt_of_sq_le (le_add_of_nonneg_right (hsum i))
  have hf (v : I) (i : Fin n) : |f v i| ≤ D i := by
    apply Real.le_sqrt_of_sq_le
    rw [sq_abs]
    exact (Finset.single_le_sum (fun a _ => sq_nonneg (f a i)) (Finset.mem_univ v)).trans
      (le_add_of_nonneg_left (sq_nonneg M))
  have henergy (v : I) : (∑ i, f v i^2) ≤ (n : ℝ)*K^2 := by
    have hb := E.pass_sensitivity_l2 p hM (h v.1) v.2.1 v.2.2
    have hs := pow_le_pow_left₀ (ProgramsAS.l2_nonneg (f v)) hb 2
    simpa only [ProgramsAS.l2, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
      mul_pow, Real.sq_sqrt (Nat.cast_nonneg n), f, K] using hs
  refine ⟨D, fun i => hm.trans (hD i), ?_, ?_⟩
  · have hsq (i : Fin n) : D i^2 = M^2 + ∑ v : I, f v i^2 :=
      Real.sq_sqrt (add_nonneg (sq_nonneg M) (hsum i))
    rw [Finset.sum_congr rfl (fun i _ => hsq i), Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ)
      (t := (Finset.univ : Finset I)) (f := fun i v => f v i ^ 2)]
    have htotal := Finset.sum_le_sum (s := (Finset.univ : Finset I)) (fun v _ => henergy v)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at htotal ⊢
    have hnum : 0 ≤ (Fintype.card I : ℝ) := Nat.cast_nonneg _
    have hcoeff : (Fintype.card I : ℝ)+1 ≤ ((Fintype.card I : ℝ)+1)^2 := by nlinarith [sq_nonneg (Fintype.card I : ℝ)]
    calc
      _ ≤ (n : ℝ)*K^2 + (Fintype.card I : ℝ)*((n : ℝ)*K^2) :=
        add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hm₀ hK 2) (Nat.cast_nonneg n)) htotal
      _ = (n : ℝ)*(((Fintype.card I : ℝ)+1)*K^2) := by ring
      _ ≤ (n : ℝ)*(((Fintype.card I : ℝ)+1)*K)^2 := by
        rw [mul_pow]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hcoeff (sq_nonneg K)) (Nat.cast_nonneg n)
  · intro u b back e
    have heM (a : Edge H d n) : M ≤ edgeRowMax D a := by
      cases a with
      | input i _ => exact hD i
      | middle _ i j => exact (hD i).trans (le_max_left _ _)
      | output i => exact hD i
    cases back with
    | false => exact ((h u).forward b e).trans (heM e)
    | true =>
      have hidden (v : Fin (H+1)) (i : Fin n) :
          (n : ℝ)^(freezeLoss p v.castSucc) *
            |(n : ℝ)^(p.d v.castSucc - p.a v.castSucc) * sensitivity E.φ E.data (U u) v.val b i -
             (n : ℝ)^(p.d v.castSucc - p.a v.castSucc) * sensitivity E.φ E.data W₀ v.val b i| ≤ D i := by
        have he : p.d v.castSucc - p.a v.castSucc = p.outInit := by rw [hg.1]; ring
        rw [freezeLoss, if_neg (Fin.castSucc_ne_last v), he, ← mul_sub]
        simpa only [f, hiddenFreeze, abs_mul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)] using
          hf (u,b,v) i
      cases e with
      | input i j => exact hidden 0 i
      | middle v i j => exact (hidden v.succ i).trans (le_max_left _ _)
      | output i =>
        simp only [jacobianFactor, if_true, sub_self, abs_zero, mul_zero]
        exact hm₀.trans (hD i)

private inductive PassSite (H d B : ℕ) where
  | data (b : Fin B) (j : Fin d)
  | feature (old : Bool) (v : Fin (H+1)) (b : Fin B)
  | forwardChange (v : Fin (H+1)) (b : Fin B)
  | adjoint (old : Bool) (v : Fin (H+1)) (b : Fin B)
  | readout
  | gate (v : Fin (H+1)) (b : Fin B)
  | gateChange (v : Fin (H+1)) (b : Fin B)
  | transposeUpdate (v : Fin H) (b : Fin B)
  deriving Fintype

/-- Each site is an ordinary row expression, including a PL majorant for the scaled gate error. -/
private def passValue (L : ℝ) (q : ℕ) {n : ℕ} (W W₀ : Weights H d n) (i : Fin n) :
    PassSite H d B → ℝ
  | .data b j => E.data b j
  | .feature old v b => E.feature true v (if old then W₀ else W) i b
  | .forwardChange v b => (n : ℝ)^p.r * (E.feature true v W i b - E.feature true v W₀ i b)
  | .adjoint old v b => (n : ℝ)^p.outInit * sensitivity E.φ E.data (if old then W₀ else W) v.val b i
  | .readout => (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit * (W (.output i)-W₀ (.output i)))
  | .gate v b => deriv E.φ (preact E.φ E.data W v.val b i)
  | .gateChange v b =>
      let x := preact E.φ E.data W v.val b i
      let y := preact E.φ E.data W₀ v.val b i
      |L|*(1+|x|+|y|)^q * ((n : ℝ)^(hiddenFreeze p)*(x-y)) *
        ((n : ℝ)^p.outInit * upstream E.φ E.data W₀ (H-v.val) b i)
  | .transposeUpdate v b => ∑ j, (n : ℝ)^(hiddenFreeze p) *
      (W (.middle v j i)-W₀ (.middle v j i)) * ((n : ℝ)^p.outInit * sensitivity E.φ E.data W v.succ.val b j)

/-- The scaled transpose acts on the current adjoint, and the gate comparison uses only its PL modulus. -/
private theorem pass_sources_of_values {n : ℕ} (hn : 0 < n) (hg : p.InitFaithful)
    {L : ℝ} {q : ℕ} (hL : Limits.PLn (fun z : Rows 1 => deriv E.φ (z 0)) L q)
    (W W₀ : Weights H d n) {M : ℝ} (hM : 2 ≤ M)
    (hop : ∀ v : Fin H, Programs.Stab.OpNormLe (fun i j => W₀ (.middle v j i)) M)
    (h : ∀ i s, |E.passValue p L q W W₀ i s| ≤ M) : E.PassSources p W W₀ M := by
  have he (v : Fin (H+1)) : p.d v.castSucc - p.a v.castSucc = p.outInit := by rw [hg.1]; ring
  have hread : p.d (Fin.last (H+1)) - p.a (Fin.last (H+1)) = 0 := sub_eq_zero.mpr hg.2
  have hM₀ : 0 ≤ M := by linarith
  constructor
  · intro b back e
    cases back <;> cases e with
    | input i j =>
      first
      | exact ⟨h i (.data b j), h i (.data b j)⟩
      | simpa only [jacobianFactor, if_true, Edge.layer, show p.d 0 - p.a 0 = p.outInit from he 0] using
          And.intro (h i (.adjoint false 0 b)) (h i (.adjoint true 0 b))
    | middle v i j =>
      first
      | exact ⟨h j (.feature false v.castSucc b), h j (.feature true v.castSucc b)⟩
      | simpa only [jacobianFactor, if_true, Edge.layer, he] using
          And.intro (h i (.adjoint false v.succ b)) (h i (.adjoint true v.succ b))
    | output i =>
      first
      | exact ⟨h i (.feature false (Fin.last H) b), h i (.feature true (Fin.last H) b)⟩
      | simp only [jacobianFactor, if_true, Edge.layer, hread, Real.rpow_zero, one_mul, abs_one,
          and_self]; linarith
  · intro b e
    have hd (v : Fin (H+1)) (i : Fin n) (g : ℝ) (hg' : g ≤ p.r) :
        (n : ℝ)^g * |E.feature true v W i b - E.feature true v W₀ i b| ≤ M := by
      have hpow := Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn : 1 ≤ (n : ℝ)) hg'
      refine (mul_le_mul_of_nonneg_right hpow (abs_nonneg _)).trans ?_
      simpa only [passValue,abs_mul,abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)] using h i (.forwardChange v b)
    cases e with
    | input i j => simpa [jacobianFactor] using hM₀
    | middle v i j => exact hd v.castSucc j _ (by
        rw [freezeLoss,if_neg (Fin.castSucc_ne_last v.succ)]; exact min_le_left _ _)
    | output i => exact hd (Fin.last H) i _ (by simp [Edge.layer,freezeLoss])
  · intro i
    exact h i .readout
  · intro j hj b i
    exact h i (.gate ⟨H-j,Nat.lt_succ_of_le (Nat.sub_le H j)⟩ b)
  · intro j hj b i
    let v : Fin (H+1) := ⟨H-j,Nat.lt_succ_of_le (Nat.sub_le H j)⟩
    let x := preact E.φ E.data W v.val b i
    let y := preact E.φ E.data W₀ v.val b i
    let g := |L|*(1+|x|+|y|)^q
    have hv : H-v.val = j := by dsimp only [v]; omega
    have hg₀ : 0 ≤ g := mul_nonneg (abs_nonneg _) (pow_nonneg (by positivity) _)
    have hgate : |deriv E.φ x - deriv E.φ y| ≤ g*|x-y| := by
      have heq : (fun _ : Fin 1 => x) - (fun _ : Fin 1 => y) = fun _ => x-y := rfl
      simpa [heq,g,Pi.norm_def,Real.norm_eq_abs] using hL.abs (fun _ : Fin 1 => x) (fun _ => y)
    let a := (n : ℝ)^(hiddenFreeze p)
    let u := (n : ℝ)^p.outInit * upstream E.φ E.data W₀ j b i
    change |a*u*(deriv E.φ x-deriv E.φ y)| ≤ M
    calc
      _ ≤ |a*u|*(g*|x-y|) := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hgate (abs_nonneg _)
      _ = |g*(a*(x-y))*u| := by simp only [abs_mul, abs_of_nonneg hg₀]; ring
      _ ≤ M := by simpa only [passValue,hv,g,a,u,x,y] using h i (.gateChange v b)
  · exact hop
  · intro j hj b i
    let v : Fin H := ⟨H-1-j,by omega⟩
    have hv : v.succ.val = H-j := by dsimp [v]; omega
    have hb' : H-(H-j) = j := by omega
    simpa only [passValue,sensitivity,hv,hb',passGate,mul_assoc] using h i (.transposeUpdate v b)

/-- A mixed weight tensor with stored changes has a register for each local source. -/
private theorem register_pass_value (hi : p.InitStable) (hb : p.TrainBounds)
    {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B} (hW : StoredChanges p ok W)
    (L : ℝ) (q : ℕ) (site : PassSite H d B) :
    Register ok (fun w i _ => E.passValue p L q (W w) (initial p w.z) i site) := by
  let V : DrawWeights H d B := fun w => initial p w.z
  have hV : StoredChanges p ok V := fun u => (Register.const 0).congr
    (fun w _ i j => by simp only [changeField,V,sub_self,mul_zero])
  let A (old : Bool) : DrawWeights H d B := if old then V else W
  have hA (old) : StoredChanges p ok (A old) := by cases old <;> first | exact hW | exact hV
  have pre (old : Bool) (v : Fin (H+1)) (b : Fin B) :
      Register ok (fun w i _ => preact E.φ E.data (A old w) v.val b i) :=
    (E.forward_registers p hi hb (hA old) b v.val (Nat.le_of_lt_succ v.isLt)).2
  have up (old : Bool) (v : Fin (H+1)) (b : Fin B) :=
    E.upstream_register p hi hb (hA old) b (H-v.val) (Nat.sub_le _ _)
  have sens (old : Bool) (v : Fin (H+1)) (b : Fin B) :
      Register ok (fun w i _ => (w.n : ℝ)^p.outInit * sensitivity E.φ E.data (A old w) v.val b i) := by
    simpa only [sensitivity,mul_assoc] using
      (up old v b).mul (Register.unary E.activation.derivative (pre old v b))
  have hrad (v : Fin (H+1)) : p.r ≤ p.radius v.castSucc :=
    Finset.inf'_le (fun j : Fin (H+1) => p.radius j.castSucc) (Finset.mem_univ v)
  have hθ : hiddenFreeze p ≤ p.r := min_le_left _ _
  have cut (v : Fin (H+1)) (b : Fin B) (r : ℝ) (hr : r ≤ p.r) (post : Bool) :=
    E.increment_register p hi hb hW b r v.val (Nat.le_of_lt_succ v.isLt)
      (fun j _ => hr.trans (hrad j)) post
  cases site with
  | data b j => exact Register.const _
  | feature old v b =>
    cases old with
    | false => exact Register.unary E.activation.pl (pre false v b)
    | true => exact Register.unary E.activation.pl (pre true v b)
  | forwardChange v b => exact cut v b p.r le_rfl true
  | adjoint old v b =>
    cases old with
    | false => exact sens false v b
    | true => exact sens true v b
  | gate v b => exact Register.unary E.activation.derivative (pre false v b)
  | readout =>
    let o := Fin.last (H+1)
    have hc : hiddenFreeze p + p.b o - p.c o ≤ 0 := by
      have ht : hiddenFreeze p ≤ p.c o - p.b o := min_le_right _ _
      linarith
    apply ((Register.power hc).mul (hW MuEdge.output)).congr
    intro w _ i _
    have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
    have hscale : (w.n : ℝ)^(hiddenFreeze p + p.b o - p.c o) * (w.n : ℝ)^(p.a o+p.c o) =
        (w.n : ℝ)^(hiddenFreeze p) * (w.n : ℝ)^p.outInit := by
      rw [← Real.rpow_add hn, ← Real.rpow_add hn]
      congr 1
      dsimp only [AbcdParam.outInit,o]
      ring
    change (w.n : ℝ)^(hiddenFreeze p + p.b o - p.c o) * ((w.n : ℝ)^(p.a o+p.c o)*_) =
      (w.n : ℝ)^(hiddenFreeze p) * ((w.n : ℝ)^p.outInit*_)
    rw [← mul_assoc,hscale,mul_assoc]
  | gateChange v b =>
    have ab {f : TrainingField H d B} (hf : Register ok f) : Register ok (fun w i j => |f w i j|) := by
      apply Register.unary (f := fun x : ℝ => |x|) _ hf
      obtain ⟨C,k,h⟩ := Blocks.PLx.coord (0 : Fin 1)
      exact ⟨C,k,fun u v => (abs_abs_sub_abs_le_abs_sub _ _).trans (h u v)⟩
    let base : TrainingField H d B := fun w i _ => 1 +
      |preact E.φ E.data (W w) v.val b i| + |preact E.φ E.data (V w) v.val b i|
    have hbase : Register ok base :=
      ((Register.const 1).add (ab (pre false v b))).add (ab (pre true v b))
    have hp (j : ℕ) : Register ok (fun w i l => base w i l^j) := by
      induction j with
      | zero => simpa only [pow_zero] using (Register.const (ok := ok) 1)
      | succ j ih => simpa only [pow_succ] using ih.mul hbase
    exact ((((Register.const |L|).mul (hp q)).mul (cut v b (hiddenFreeze p) hθ false)).mul (up true v b))
  | transposeUpdate v b =>
    exact change_action p hW v true (sens false v.succ b) (hiddenFreeze p) (hθ.trans (hrad v.succ))

/-- Restricting the batch to one column commutes with both finite passes. -/
private theorem pass_reindex {b c n : ℕ} (φ : ℝ → ℝ) (ξ : Fin b → Rows d)
    (π : Fin c → Fin b) (W : Weights H d n) :
    (∀ k a, preact φ (ξ ∘ π) W k a = preact φ ξ W k (π a)) ∧
    (∀ k a, upstream φ (ξ ∘ π) W k a = upstream φ ξ W k (π a)) := by
  have hp (k : ℕ) : ∀ a, preact φ (ξ ∘ π) W k a = preact φ ξ W k (π a) := by
    induction k with
    | zero => intro a; rfl
    | succ k ih => intro a; simp only [preact,ih]
  refine ⟨hp,?_⟩
  intro k
  induction k with
  | zero => intro a; rfl
  | succ k ih => intro a; simp only [upstream,hp,ih]

private def PassSite.map {c : ℕ} (f : Fin B → Fin c) : PassSite H d B → PassSite H d c
  | .data b j => .data (f b) j
  | .feature old v b => .feature old v (f b)
  | .forwardChange v b => .forwardChange v (f b)
  | .adjoint old v b => .adjoint old v (f b)
  | .readout => .readout
  | .gate v b => .gate v (f b)
  | .gateChange v b => .gateChange v (f b)
  | .transposeUpdate v b => .transposeUpdate v (f b)

/-- A prescribed pass uses only the signals through its final update. -/
private theorem prescribed_passes_congr (η : ℝ) {χ ψ : ℕ → Rows B} {s : ℕ}
    (hχ : ∀ j ≤ s, χ j = ψ j) (l : Layer H) {n : ℕ} (z : Draw H d n) (t : ℝ) :
    E.prescribedPasses p (prescribed η χ) s l z t = E.prescribedPasses p (prescribed η ψ) s l z t := by
  have hh (v : ℕ) (hv : v ≤ s+1) :
      history p E.φ E.data (E.routine (prescribed η χ)) 0 (plain H d) z v =
      history p E.φ E.data (E.routine (prescribed η ψ)) 0 (plain H d) z v := by
    induction v with
    | zero => rfl
    | succ v ih =>
      have he := ih (Nat.le_of_succ_le hv)
      have hu (j : Fin (v+1)) : χ j.val = ψ j.val := hχ _ (by have := j.isLt; omega)
      simp only [history,he]
      simp only [rawUpdate,optimizerInput,prescribed,routine,hu]
  simp only [prescribedPasses,weights,trained,hh s (Nat.le_succ s),hh (s+1) le_rfl]

/-- Linear interpolation between successive stored updates also has stored changes. -/
private theorem stored_pass_segment {ok : TrainingDraw H d B → Prop} {W U : DrawWeights H d B}
    (hW : StoredChanges p ok W) (hU : StoredChanges p ok U) (l : Layer H) :
    StoredChanges p ok (fun w => segmentWeights (W w) (U w) l w.η) := by
  intro m
  let field (k : ℕ) : TrainingField H d B := changeField p (fun w => updatePrefix (W w) (U w) k) m
  have hfield (k : ℕ) : Register ok (field k) := by
    have hl (w : TrainingDraw H d B) (i j : Fin w.n) :
        (MuEdge.atRow m i j).layer = MuEdge.layer m := by cases m <;> rfl
    by_cases hm : (MuEdge.layer m).val < k
    · exact (hU m).congr fun w _ i j => by simp only [field,changeField,updatePrefix,hl,if_pos hm]
    · exact (hW m).congr fun w _ i j => by simp only [field,changeField,updatePrefix,hl,if_neg hm]
  apply ((hfield l.val).add ((Register.scalar .rate).mul ((hfield (l.val+1)).sub (hfield l.val)))).congr
  intro w _ i j
  simp only [field,changeField,segmentWeights,TrainingScalar.value]
  ring

set_option maxHeartbeats 1000000 in
/-- Replay the prescribed history with a scalar slot for each signal and one for the segment parameter. -/
private theorem prescribed_pass_program (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (η : ℝ) (s : ℕ) (l : Layer H) :
    ∃ (J K : ℕ) (P : PrimitiveProgram H (d+1) J), ∀ n : ℕ, 0 < n → ∀ (z : Draw H d n) R,
      1 ≤ R → ∀ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) → ∀ t ∈ Set.Ioo (0 : ℝ) 1,
        ∃ c : Rows J, ‖c‖ ≤ R ∧ ∀ M, 2 ≤ M →
          (∀ m : Fin H, Programs.Stab.OpNormLe (fun i j => initial p z (.middle m j i)) M) →
          (∀ i, ‖P.rows K c z i‖ ≤ M) → ∀ u,
            E.PassSources p (E.prescribedPasses p (prescribed η χ) s l z t u) (initial p z) M := by
  classical
  let J := Fintype.card (Fin (s+1) × Fin B)
  let addr := Fintype.equivFin (Fin (s+1) × Fin B)
  let π (a : Fin J) := (addr.symm a).2
  let rep (a : Fin B) := addr (0,a)
  have hπ (a : Fin B) : π (rep a) = a := by simp [π,rep]
  let E' : Experiment H d J :=
    ⟨E.φ, E.data ∘ π, E.Q, E.activation, E.optimizer, by
      obtain ⟨a,j,h⟩ := E.nonzero
      exact ⟨rep a,j,by simpa only [Function.comp_apply,hπ] using h⟩⟩
  have pre {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) :
      preact E'.φ E'.data W j (rep b) = preact E.φ E.data W j b := by
    simpa only [E',hπ] using (pass_reindex E.φ E.data π W).1 j (rep b)
  have rev {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) :
      upstream E'.φ E'.data W j (rep b) = upstream E.φ E.data W j b := by
    simpa only [E',hπ] using (pass_reindex E.φ E.data π W).2 j (rep b)
  let ok := fun _ : TrainingDraw H d J => True
  let signal (w : TrainingDraw H d J) (j : ℕ) (b : Fin B) :=
    if hj : j ≤ s then w.b (addr (⟨j,Nat.lt_succ_of_le hj⟩,b)) else 0
  let W (v : ℕ) : DrawWeights H d J := fun w => E.weights p (prescribed η (signal w)) v w.z
  have grad (v : ℕ) (hv : v ≤ s) (hW : StoredChanges p ok (W v)) (m : MuEdge H d) :
      Register ok (fun w i j => optimizerInput p E.φ E.data (E.routine (prescribed η (signal w)))
        v (W v w) (MuEdge.atRow m i j)) := by
    have hsignal (b : Fin B) : Register ok (fun w _ _ => signal w v b) := by
      simpa only [signal,dif_pos hv,TrainingScalar.value] using
        (Register.scalar (ok := ok) (.baseline (addr (⟨v,Nat.lt_succ_of_le hv⟩,b))))
    have hpre (a : Fin (H+1)) (b : Fin B) :
        Register ok (fun w i _ => preact E.φ E.data (W v w) a.val b i) :=
      (E'.forward_registers p hi hb hW (rep b) a.val (Nat.le_of_lt_succ a.isLt)).2.congr
        fun w _ i _ => congrFun (pre _ _ _) i
    have hsens (a : Fin (H+1)) (b : Fin B) :
        Register ok (fun w i _ => (w.n : ℝ)^p.outInit * sensitivity E.φ E.data (W v w) a.val b i) := by
      have hu := E'.upstream_register p hi hb hW (rep b) (H-a.val) (Nat.sub_le _ _)
      apply (hu.mul (Register.unary E.activation.derivative (hpre a b))).congr
      intro w _ i _
      rw [rev]
      simp only [sensitivity,mul_assoc]
    have hx (a : Fin (H+1)) (b : Fin B) := Register.unary E.activation.pl (hpre a b)
    have he (a : Fin (H+1)) : p.d a.castSucc-p.a a.castSucc = p.outInit := by rw [hg.1]; ring
    cases m with
    | input j =>
      apply (Register.sum fun b => (hsignal b).mul ((hsens 0 b).mul (Register.const (E.data b j)))).congr
      intro w _ i _
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,
        show p.d 0-p.a 0 = p.outInit from he 0,Fin.val_zero,Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by ring
    | middle m =>
      apply (Register.sum fun b => (hsignal b).mul ((hsens m.succ b).mul (hx m.castSucc b).column)).congr
      intro w _ i j
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,he,
        Fin.val_succ,Fin.val_castSucc,Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by ring
    | output =>
      apply (Register.sum fun b => (hsignal b).mul (hx (Fin.last H) b)).congr
      intro w _ i _
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,hg.2,
        sub_self,Real.rpow_zero,one_mul,Fin.val_last]
  have stored (v : ℕ) : v ≤ s+1 → StoredChanges p ok (W v) := by
    induction v using Nat.strong_induction_on with
    | h v ih =>
      intro hv m
      cases v with
      | zero => exact (Register.const 0).congr fun w _ i j => by
          simp only [changeField,W,weights,trained,history,sub_self,mul_zero]
      | succ v =>
        have hvs : v ≤ s := by omega
        have hu := Register.map _ (E.optimizer.regular (MuEdge.layer m) v)
          (fun b : Fin (v+1) => grad b.val (by have := b.isLt; omega) (ih b.val b.isLt (by have := b.isLt; omega)) m)
        apply ((ih v (Nat.lt_succ_self v) (by omega) m).sub ((Register.const η).mul hu)).congr
        intro w _ i j
        let e := MuEdge.atRow m i j
        let a := MuEdge.layer m
        let T := prescribed η (signal w)
        have he : e.layer = a := by cases m <;> rfl
        let g := E.Q a v fun b => optimizerInput p E.φ E.data (E.routine T) b.val (W b.val w) e
        have step : W (v+1) w e = W v w e - η*(w.n : ℝ)^(-(p.a a+p.c a))*g := by
          change history p E.φ E.data (E.routine T) 0 (plain H d) w.z (v+1) (Fin.last (v+1)) e = _
          simp only [history,Fin.snoc_last,sub_zero,one_mul,plain,div_one,rawUpdate,he,
            E.history_entry p T w.z v] <;> rfl
        have hcancel : (w.n : ℝ)^(p.a a+p.c a) * (w.n : ℝ)^(-(p.a a+p.c a)) = 1 := by
          rw [← Real.rpow_add (Nat.cast_pos.mpr w.pos),add_neg_cancel,Real.rpow_zero]
        change (w.n : ℝ)^(p.a a+p.c a)*(W v w e-initial p w.z e) - η*g =
          (w.n : ℝ)^(p.a a+p.c a)*(W (v+1) w e-initial p w.z e)
        rw [step]
        linear_combination η*g*hcancel
  let U (u : Fin ((s+1)+1)) : DrawWeights H d J :=
    fun w => E.prescribedPasses p (prescribed η (signal w)) s l w.z w.η u
  have hU (u) : StoredChanges p ok (U u) := by
    refine Fin.cases ?_ (fun b => ?_) u
    · exact stored_pass_segment p (stored s (Nat.le_succ s)) (stored (s+1) le_rfl) l
    · intro m
      apply (stored b.val (by have := b.isLt; omega) m).congr
      intro w _ i j
      simp only [U,prescribedPasses,Fin.cons_succ,changeField,W,E.history_entry]
  obtain ⟨L,q,hL⟩ := E.activation.derivative
  let I := Fin ((s+1)+1) × PassSite H d B
  let field (j : I) : TrainingField H d J := fun w i _ => E.passValue p L q (U j.1 w) (initial p w.z) i j.2
  have hf (j : I) : Register ok (field j) := by
    apply (E'.register_pass_value p hi hb (hU j.1) L q (j.2.map rep)).congr
    intro w _ i _
    rcases j with ⟨u,j⟩
    cases j <;> simp only [field,PassSite.map,passValue,feature,if_true,sensitivity,pre,rev] <;>
      simp only [E',Function.comp_apply,hπ]
  obtain ⟨slots,hslots⟩ := Register.family hf
  obtain ⟨f,hf',hrepr⟩ := hslots slots (fun _ h => h)
  obtain ⟨P,K,idx,_,hP⟩ := compile_row_exprs f hf' (fun _ _ => 0)
    (fun _ _ _ _ _ => Blocks.PLx.const _)
  refine ⟨_,K,P,?_⟩
  intro n hn z R hR χ hχ t ht
  let w : TrainingDraw H d J := ⟨n,hn,z,t,fun b => χ (addr.symm b).1.val (addr.symm b).2⟩
  have herr (j : ℕ) (hj : j ≤ s) : signal w j = χ j := by
    funext b
    simp only [signal,dif_pos hj,w,Equiv.symm_apply_apply]
  have hw := E.prescribed_passes_congr p η herr l z t
  refine ⟨(w.sample slots).c,?_,?_⟩
  · apply (pi_norm_le_iff_of_nonneg (zero_le_one.trans hR)).2
    intro a
    change |((Fintype.equivFin slots).symm a).val.value t n w.b| ≤ R
    cases ((Fintype.equivFin slots).symm a).val with
    | baseline j =>
      exact (norm_le_pi_norm _ _).trans (hχ (addr.symm j).1.val (Nat.le_of_lt_succ (addr.symm j).1.isLt))
    | rate => exact (abs_of_pos ht.1).le.trans (ht.2.le.trans hR)
    | power a ha =>
      rw [TrainingScalar.value,abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
      exact (Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) (neg_nonpos.mpr ha)).trans hR
  · intro M hM hop hbnd u
    apply E.pass_sources_of_values p hn hg hL _ _ hM hop
    intro i j
    have hr := (hP (w.sample slots) i).1 (u,j)
    rw [hrepr w trivial i i (u,j)] at hr
    change P.rows K (w.sample slots).c z i (idx (u,j)) =
      E.passValue p L q (E.prescribedPasses p (prescribed η (signal w)) s l z t u) (initial p z) i j at hr
    rw [hw] at hr
    rw [← hr]
    exact (norm_le_pi_norm _ _).trans (hbnd i)

/-- The remaining Gaussian estimate concerns single-neuron forward and reverse factors. -/
private theorem prescribed_pass_row_moment (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (η : ℝ) (s : ℕ) (l : Layer H) (k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ V : Draw H d n → ℝ, Integrable (fun z => V z ^ k) (primitiveLaw H (d+1) n) ∧
        (∫ z, V z ^ k ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1+2*R)^q) ∧
        ∀ z, max R (B : ℝ) ≤ V z ∧ ∀ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1, ∃ D : Rows n, (∀ i, 1 ≤ D i) ∧
            (∑ i, D i^2) ≤ (n : ℝ) * V z^2 ∧
            ∀ (u : Fin ((s+1)+1)) (b : Fin B) (back : Bool) (e : Edge H d n),
              let W := E.prescribedPasses p (prescribed η χ) s l z t u
              let x := E.jacobianFactor p W b back e
              let y := E.jacobianFactor p (initial p z) b back e
              |x| ≤ V z ∧ |y| ≤ V z ∧
                (n : ℝ)^(freezeLoss p e.layer) * |x-y| ≤ edgeRowMax D e := by
  classical
  let a := 4*H+3
  let N := (Fintype.card (Fin ((s+1)+1) × Fin B × Fin (H+1)) : ℝ) + 1
  have hN : 1 ≤ N := le_add_of_nonneg_left (Nat.cast_nonneg _)
  obtain ⟨J,K,P,htape⟩ := E.prescribed_pass_program p hi hg hb η s l
  obtain ⟨C,q,hC,hprog⟩ := pass_program_envelope (B := B) p P K (a*k) hi
  have hNk := pow_nonneg (zero_le_one.trans hN) k
  refine ⟨N^k*C, q, mul_nonneg hNk hC, ?_⟩
  intro n hn R hR
  obtain ⟨M,hMi,hME,hM⟩ := hprog n hn R hR
  let V := fun z => N*M z^a
  have hp (z) : V z^k = N^k*M z^(a*k) := by simp only [V,mul_pow,pow_mul]
  refine ⟨V, ?_, ?_, ?_⟩
  · simpa only [hp] using hMi.const_mul (N^k)
  · simp_rw [hp]
    rw [integral_const_mul]
    exact (mul_le_mul_of_nonneg_left hME hNk).trans_eq (by ring)
  · intro z
    obtain ⟨hm,hbox,hop,hrow⟩ := hM z
    have hm₁ : 1 ≤ M z := by linarith
    have hMV : M z ≤ V z := calc
      _ ≤ M z^a := by
        simpa only [pow_one] using pow_le_pow_right₀ hm₁ (show 1 ≤ a by dsimp [a]; omega)
      _ ≤ _ := le_mul_of_one_le_left (pow_nonneg (zero_le_one.trans hm₁) _) hN
    refine ⟨hbox.trans hMV, ?_⟩
    intro χ hχ t ht
    obtain ⟨c,hc,hpass⟩ := htape n hn z R hR χ hχ t ht
    have hs := hpass (M z) hm hop (hrow c hc)
    obtain ⟨D,hD,he,hgap⟩ := E.pass_error_rows p
      (E.prescribedPasses p (prescribed η χ) s l z t) (initial p z) hm hg hs
    refine ⟨D,hD,he,?_⟩
    intro u b back e
    have h := (hs u).ordinary b back e
    exact ⟨h.1.trans hMV, h.2.trans hMV, hgap u b back e⟩

#print axioms prescribed_pass_row_moment

/-- A common scalar envelope survives the finite signal contraction and the head projection. -/
private def packJacobians {s : ℕ} (a : Fin B) (χ : Fin (s+1) → Rows B) :
    (Fin ((s+1)+1) → Rows B) →ₗ[ℝ] Rows ((s+1)+1) where
  toFun x := Fin.cons (x 0 a) (fun u => ∑ b, χ u b * x u.succ b)
  map_add' x y := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · simp only [Pi.add_apply, Fin.cons_succ, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · simp only [Pi.smul_apply, Fin.cons_succ, RingHom.id_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring

/-- The packing norm costs at most one factor each for batch size and signal amplitude. -/
private theorem packJacobians_bound {s : ℕ} (a : Fin B) (χ : Fin (s+1) → Rows B)
    {M A : ℝ} (hM : 1 ≤ M) (hB : (B : ℝ) ≤ M) (hχ : ∀ u b, |χ u b| ≤ M)
    (hA : 0 ≤ A) (x : Fin ((s+1)+1) → Rows B) (hx : ∀ u b, |x u b| ≤ A) :
    ‖packJacobians a χ x‖ ≤ M^2 * A := by
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg (sq_nonneg _) hA)).2
  refine Fin.cases ?_ (fun u => ?_)
  · change ‖x 0 a‖ ≤ _
    rw [Real.norm_eq_abs]
    exact (hx 0 a).trans (le_mul_of_one_le_left hA (one_le_pow₀ hM))
  · change ‖∑ b, χ u b * x u.succ b‖ ≤ _
    calc
      _ ≤ ∑ b, ‖χ u b * x u.succ b‖ := norm_sum_le _ _
      _ ≤ ∑ _ : Fin B, M * A := Finset.sum_le_sum fun b _ => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (hχ u b) (hx u.succ b) (abs_nonneg _) (zero_le_one.trans hM)
      _ = (B : ℝ) * (M * A) := by simp [nsmul_eq_mul]
      _ ≤ M * (M * A) := mul_le_mul_of_nonneg_right hB (mul_nonneg (zero_le_one.trans hM) hA)
      _ = _ := by ring


/-- A common moment envelope for the Jacobian histories and their scaled mean-square difference. -/
private theorem prescribed_jacobian_box_energy (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (m r : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ U : Draw H d n → ℝ, Integrable (fun z => U z ^ r) (primitiveLaw H (d+1) n) ∧
        (∫ z, U z ^ r ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1 + 2*R)^q) ∧
        ∀ (z : Draw H d n) (χ : ℕ → Rows B), (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1,
            let X := E.mixedSlopeSamples p (prescribed S.η χ) s a l z t
            let Y := baseSamples E.φ E.data s a (fun j => χ j.val) z
            edgeAverage l (fun e => (1 + ‖X e‖ + ‖Y e‖)^m +
              ((n : ℝ)^(freezeLoss p l) * ‖X e - Y e‖)^2) ≤ U z := by
  let K := 4*m+6
  let c : ℝ := (3^m+4) * ((d : ℝ)+2)
  have hc : 0 ≤ c := by
    dsimp [c]
    positivity
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_pass_row_moment p hi hg hb hr S.η s l ((K+2)*r)
  refine ⟨c^r*C, q, mul_nonneg (pow_nonneg hc _) hC, ?_⟩
  intro n hn R hR
  obtain ⟨V,hint,hI,hV⟩ := hbox n hn R hR
  have hpow (z : Draw H d n) : (c * V z^(K+2))^r = c^r * V z^((K+2)*r) := by
    rw [mul_pow, ← pow_mul]
  refine ⟨fun z => c * V z^(K+2), ?_, ?_, ?_⟩
  · simp_rw [hpow]
    exact hint.const_mul _
  · calc
      _ = c^r * (∫ z, V z^((K+2)*r) ∂primitiveLaw H (d+1) n) := by
        simp_rw [hpow]
        exact integral_const_mul _ _
      _ ≤ c^r * ((n : ℝ) * (C * (1+2*R)^q)) := mul_le_mul_of_nonneg_left hI (pow_nonneg hc _)
      _ = _ := by ring
  intro z χ hχ t ht
  let M := V z
  have hRM : R ≤ M := (le_max_left _ _).trans (hV z).1
  have hBM : (B : ℝ) ≤ M := (le_max_right _ _).trans (hV z).1
  have hM := hR.trans hRM
  have hM₀ := zero_le_one.trans hM
  obtain ⟨D,hD,hmean,hrows⟩ := (hV z).2 χ hχ t ht
  let G : Weights H d n := edgeRowMax D
  have hG (e : Edge H d n) : 1 ≤ G e := by
    cases e with
    | input i j => exact hD i
    | middle k i j => exact (hD i).trans (le_max_left _ _)
    | output i => exact hD i
  let T := prescribed S.η χ
  let W := E.prescribedPasses p T s l z t
  let P := AbcdParam.ntp (H+1)
  have hP : P.UniformConditions (1/2) := uniform_self (H := H) (1/2) (by norm_num) le_rfl
  let X := E.mixedSlopeSamples p T s a l z t
  let Y := baseSamples E.φ E.data s a (fun u => χ u.val) z
  let x (e : Edge H d n) (u : Fin ((s+1)+1)) (b : Fin B) :=
    (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (W u) b e
  let y (e : Edge H d n) (_ : Fin ((s+1)+1)) (b : Fin B) :=
    (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (initial p z) b e
  let L := packJacobians a (fun u : Fin (s+1) => χ u.val)
  have hX (e : Edge H d n) : X e = L (x e) := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · change (n : ℝ)^(p.d e.layer - p.a e.layer) *
          (∑ b, χ u.val b * jacobian E.φ E.data (W u.succ) b e) =
          ∑ b, χ u.val b * ((n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (W u.succ) b e)
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
  have hY (e : Edge H d n) : Y e = L (y e) := by
    have hbase (i : Fin 1) (u : Fin ((s+1)+1)) (b : Fin B) :
        NT.baseTangent (T := 0) E.φ E.data 1 z e (i,b) = y e u b := by
      simpa only [NT.baseTangent, one_pow, one_mul, y, P] using
        (E.probe_hidden_jacobian p hi hg hP.1 hP.2.1 hn z b e).symm
    funext j
    refine Fin.cases (hbase 0 0 a) (fun u => ?_) j
    exact Finset.sum_congr rfl fun b _ =>
      congrArg (χ u.val b * ·) (hbase (NT.timeIndex 0 u.val) u.succ b)
  let w (e : Edge H d n) := (n : ℝ)^(freezeLoss p e.layer)
  have hw (e : Edge H d n) : 0 ≤ w e := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have hpair (e : Edge H d n) (u : Fin ((s+1)+1)) (b : Fin B) :
      |x e u b| ≤ M^2 ∧ |y e u b| ≤ M^2 ∧ w e * |x e u b - y e u b| ≤ 2*M*G e := by
    let A := fun h => E.jacobianFactor p (W u) b h e
    let F := fun h => E.jacobianFactor p (initial p z) b h e
    have h (back : Bool) : |A back| ≤ M ∧ |F back| ≤ M ∧
        w e * |A back - F back| ≤ G e := hrows u b back e
    have hx : x e u b = A true * A false := (E.jacobianFactor_mul p (W u) b e).symm
    have hy : y e u b = F true * F false := (E.jacobianFactor_mul p (initial p z) b e).symm
    simp only [hx, hy, abs_mul, pow_two]
    refine ⟨mul_le_mul (h true).1 (h false).1 (abs_nonneg _) hM₀,
      mul_le_mul (h true).2.1 (h false).2.1 (abs_nonneg _) hM₀, ?_⟩
    rw [show A true*A false - F true*F false =
      (A true-F true)*A false + F true*(A false-F false) by ring]
    calc
      _ ≤ w e * (|(A true-F true)*A false| + |F true*(A false-F false)|) :=
        mul_le_mul_of_nonneg_left (abs_add_le _ _) (hw e)
      _ = (w e * |A true-F true|) * |A false| + |F true| * (w e * |A false-F false|) := by
        simp only [abs_mul]
        ring
      _ ≤ G e*M + M*G e := add_le_add
        (mul_le_mul (h true).2.2 (h false).1 (abs_nonneg _) (zero_le_one.trans (hG e)))
        (mul_le_mul (h true).2.1 (h false).2.2 (mul_nonneg (hw e) (abs_nonneg _)) hM₀)
      _ = _ := by ring
  have hsig (u : Fin (s+1)) (b : Fin B) : |χ u.val b| ≤ M := by
    simpa only [Real.norm_eq_abs] using
      (norm_le_pi_norm (χ u.val) b).trans ((hχ u.val (Nat.le_of_lt_succ u.isLt)).trans hRM)
  let A : ℝ := (3^m+4) * M^K
  have hA : 0 ≤ A := mul_nonneg (by positivity) (pow_nonneg hM₀ K)
  have hpoint (e : Edge H d n) :
      (1 + ‖X e‖ + ‖Y e‖)^m + (w e * ‖X e - Y e‖)^2 ≤ A * G e^2 := by
    have pack {Z : Fin ((s+1)+1) → Rows B} {a₀ : ℝ} (ha₀ : 0 ≤ a₀)
        (hZ : ∀ u b, |Z u b| ≤ a₀) : ‖L Z‖ ≤ M^2 * a₀ :=
      packJacobians_bound _ _ hM hBM hsig ha₀ Z hZ
    have hsize : 1 + ‖X e‖ + ‖Y e‖ ≤ 3*M^4 := by
      rw [hX, hY]
      nlinarith only [pack (sq_nonneg M) (fun u b => (hpair e u b).1),
        pack (sq_nonneg M) (fun u b => (hpair e u b).2.1), (one_le_pow₀ hM : 1 ≤ M^4)]
    have hdiff : w e * ‖X e - Y e‖ ≤ 2*M^3*G e := by
      have hz : 0 ≤ 2*M*G e := mul_nonneg (mul_nonneg (by norm_num) hM₀) (zero_le_one.trans (hG e))
      have hf := pack (Z := w e • (x e - y e)) hz (fun u b => by
        change |w e * (x e u b - y e u b)| ≤ _
        rw [abs_mul, abs_of_nonneg (hw e)]
        exact (hpair e u b).2.2)
      rw [map_smul, map_sub, ← hX, ← hY, norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw e)] at hf
      calc
        _ ≤ M^2 * (2*M*G e) := hf
        _ = _ := by ring
    have hK₁ : M^(4*m) ≤ M^K := pow_le_pow_right₀ hM (Nat.le_add_right _ _)
    have hK₂ : M^6 ≤ M^K := pow_le_pow_right₀ hM (Nat.le_add_left _ _)
    have hlarge : (1+‖X e‖+‖Y e‖)^m ≤ 3^m * (M^K * G e^2) := calc
      _ ≤ (3*M^4)^m := pow_le_pow_left₀ (by positivity) hsize _
      _ = 3^m * M^(4*m) := by rw [mul_pow, pow_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left (hK₁.trans
        (le_mul_of_one_le_right (pow_nonneg hM₀ _) (one_le_pow₀ (hG e)))) (by positivity)
    have hsmall : (w e * ‖X e - Y e‖)^2 ≤ 4 * (M^K * G e^2) := calc
      _ ≤ (2*M^3*G e)^2 := pow_le_pow_left₀ (mul_nonneg (hw e) (norm_nonneg _)) hdiff _
      _ = 4 * (M^6 * G e^2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hK₂ (sq_nonneg _)) (by norm_num)
    calc
      _ ≤ _ := add_le_add hlarge hsmall
      _ = _ := by
        dsimp only [A]
        ring
  let g : Weights H d n := fun e => G e^2
  calc
    _ = edgeAverage l (fun e => (1+‖X e‖+‖Y e‖)^m + (w e * ‖X e - Y e‖)^2) := by
      change layerSum _ l / _ = layerSum _ l / _
      apply congrArg (fun v : ℝ => v / (n : ℝ)^(2*NT.countExponent l))
      apply layerSum_eq_on l
      intro e he
      simp only [w, he]
    _ ≤ edgeAverage l (A • g) := edgeAverage_mono l hpoint
    _ = A * edgeAverage l g := map_smul (edgeAverage l) A g
    _ ≤ A * (((d : ℝ)+2) * M^2) := mul_le_mul_of_nonneg_left
      (edgeRowMax_energy hn l D (sq_nonneg M) hmean) hA
    _ = c * V z^(K+2) := by
      dsimp only [A,c,M]
      rw [pow_add (V z) K 2]
      ring

/-- Moment envelope for the normalized directional derivative and its frozen error on a finite signal box. -/
private theorem prescribed_slope_box_moment (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ M : Draw H d n → ℝ,
        Integrable (fun z => M z ^ 4) (primitiveLaw H (d+1) n) ∧
        (∫ z, M z ^ 4 ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1 + 2*R)^q) ∧
        ∀ (z : Draw H d n) (χ : ℕ → Rows B), (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1,
            let w := logitPower p l
            let v := deriv (E.secantPath p (prescribed S.η χ) s a l z) t
            let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l z
            (max ((n : ℝ)^(-w) * |v|) ((n : ℝ)^(freezeLoss p l-w) *
              |v + S.η * (n : ℝ)^w * K|))^k ≤ M z := by
  let F (x : Rows ((s+1)+1)) := x 0 * E.Q l s (fun u => x u.succ)
  have hF : Blocks.PLx F := (Blocks.PLx.coord 0).mul
    (Blocks.PLx.comp_pl (E.optimizer.regular l s) (s := fun u x => x u.succ)
      fun u => Blocks.PLx.coord u.succ)
  obtain ⟨L,m,hL,htest⟩ := slope_test_energy F hF (by simp [F])
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_jacobian_box_energy p hi hg hb hr S s a l m (k*4)
  let D := |S.η| * L
  let c := D^(k*4)
  have hc : 0 ≤ c := pow_nonneg (mul_nonneg (abs_nonneg S.η) hL) _
  refine ⟨c*C, q, mul_nonneg hc hC, ?_⟩
  intro n hn R hR
  obtain ⟨U,hint,hI,hU⟩ := hbox n hn R hR
  have hpow (z : Draw H d n) : ((D * U z)^k)^4 = c * U z^(k*4) := by
    rw [← pow_mul, mul_pow]
  refine ⟨fun z => (D * U z)^k, ?_, ?_, ?_⟩
  · simp_rw [hpow]
    exact hint.const_mul c
  · calc
      _ = c * (∫ z, U z^(k*4) ∂primitiveLaw H (d+1) n) := by
        simp_rw [hpow]
        exact integral_const_mul _ _
      _ ≤ c * ((n : ℝ) * (C * (1 + 2*R)^q)) := mul_le_mul_of_nonneg_left hI hc
      _ = _ := by ring
  · intro z χ hχ t ht
    let T := prescribed S.η χ
    let X := E.mixedSlopeSamples p T s a l z t
    let Y := baseSamples E.φ E.data s a (fun j => χ j.val) z
    let A : Weights H d n →ₗ[ℝ] ℝ := edgeAverage l
    let x : Weights H d n := fun e => F (X e)
    let y : Weights H d n := fun e => F (Y e)
    let b := (n : ℝ)^(freezeLoss p l)
    let G : Weights H d n := fun e => (1 + ‖X e‖ + ‖Y e‖)^m + (b * ‖X e - Y e‖)^2
    have hb₀ : 0 ≤ b := Real.rpow_nonneg (Nat.cast_nonneg _) _
    have hG : A G ≤ U z := hU z χ hχ t ht
    have bound (f : Weights H d n) (hf : ∀ e, |f e| ≤ L * G e) : |A f| ≤ L * U z := calc
      |A f| ≤ A (L • G) := abs_edgeAverage_le l hf
      _ = L * A G := map_smul A L G
      _ ≤ _ := mul_le_mul_of_nonneg_left hG hL
    have hx : |A x| ≤ L * U z := bound x fun e => (htest (X e) (Y e) b hb₀).1
    have hxy : b * |A x - A y| ≤ L * U z := by
      have h := bound (b • (x-y)) fun e => by
        change |b * (F (X e) - F (Y e))| ≤ L * G e
        rw [abs_mul, abs_of_nonneg hb₀]
        exact (htest (X e) (Y e) b hb₀).2
      simpa only [map_smul, map_sub, smul_eq_mul, abs_mul, abs_of_nonneg hb₀] using h
    let w := logitPower p l
    have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hv : deriv (E.secantPath p T s a l z) t = (-S.η * (n : ℝ)^w) * A x :=
      E.secantPath_deriv_eq p hg T s a l hn z t
    have hpair : (-S.η * (n : ℝ)^w) * A x + S.η * (n : ℝ)^w * A y =
        (-S.η * (n : ℝ)^w) * (A x - A y) := by ring
    have scale (v Z : ℝ) : (n : ℝ)^v * |(-S.η * (n : ℝ)^w) * Z| =
        |S.η| * ((n : ℝ)^(v+w) * |Z|) := by
      rw [abs_mul, abs_mul, abs_neg, abs_of_nonneg (Real.rpow_nonneg hp.le _), Real.rpow_add hp]
      ring
    change (max ((n : ℝ)^(-w) * |deriv (E.secantPath p T s a l z) t|)
      ((n : ℝ)^(freezeLoss p l-w) * |deriv (E.secantPath p T s a l z) t +
        S.η * (n : ℝ)^w * A y|))^k ≤ (D * U z)^k
    rw [hv, hpair, scale, scale, neg_add_cancel, sub_add_cancel, Real.rpow_zero, one_mul]
    apply pow_le_pow_left₀ ((mul_nonneg (abs_nonneg _) (abs_nonneg _)).trans (le_max_left _ _))
    change max (|S.η| * |A x|) (|S.η| * (b * |A x - A y|)) ≤ (|S.η| * L) * U z
    rw [mul_assoc]
    exact max_le (mul_le_mul_of_nonneg_left hx (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hxy (abs_nonneg _))

/-- A one-width tail for one normalized mixed-layer secant at a prescribed moment order. -/
private theorem prescribed_secant_moment_tail (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H) (k : ℕ) :
    ∃ e : ℝ, 0 < e ∧ Rate.SummableRate (fun n => primitiveLaw H (d+1) n
      {z | ∃ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ (n : ℝ)^e) ∧
        (n : ℝ) < (E.scaledSecantSize p S s a l χ z)^k}) := by
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_slope_box_moment p hi hg hb hr S s a l k
  let e : ℝ := 1 / ((q : ℝ) + 1)
  have he : 0 < e := by
    dsimp [e]
    positivity
  refine ⟨e, he, Rate.rateIdeal_summableRate.ofReal_inv_sq (fun _ => prob_le_one) (C := C * 3^q) ?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  let R := (n : ℝ)^e
  have hR : 1 ≤ R := Real.one_le_rpow h₁ he.le
  obtain ⟨M,hint,hI,hM⟩ := hbox n hn R hR
  have hRq : R^q ≤ n := by
    have hd : 0 < (q : ℝ) + 1 := by positivity
    have heq : e * (q : ℝ) ≤ 1 := by
      dsimp only [e]
      rw [one_div_mul_eq_div, div_le_one hd]
      linarith
    calc
      R^q = (n : ℝ)^(e * (q : ℝ)) := (Real.rpow_mul_natCast hp.le e q).symm
      _ ≤ (n : ℝ)^(1 : ℝ) := Real.rpow_le_rpow_of_exponent_le h₁ heq
      _ = _ := Real.rpow_one _
  have hpoly : C * (1 + 2*R)^q ≤ (C * 3^q) * n := by
    calc
      _ ≤ C * (3 * R)^q :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) q) hC
      _ = (C * 3^q) * R^q := by rw [mul_pow, mul_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left hRq (by positivity)
  let bad := {z : Draw H d n | (n : ℝ)^4 ≤ M z ^ 4}
  have hprob : μ.real bad ≤ C * 3^q / (n : ℝ)^2 := by
    have hm := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun z => M z ^ 4)
      (ae_of_all _ fun _ => by positivity) hint ((n : ℝ)^4)
    change (n : ℝ)^4 * μ.real bad ≤ _ at hm
    have hbnd := hm.trans (hI.trans (mul_le_mul_of_nonneg_left hpoly hp.le))
    apply (le_div_iff₀ (sq_pos_of_pos hp)).2
    apply le_of_mul_le_mul_left (a := (n : ℝ)^2) _ (sq_pos_of_pos hp)
    calc
      _ = (n : ℝ)^4 * μ.real bad := by ring
      _ ≤ _ := hbnd
      _ = _ := by ring
  have hsub : {z : Draw H d n | ∃ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) ∧
      (n : ℝ) < (E.scaledSecantSize p S s a l χ z)^k} ⊆ bad := by
    rintro z ⟨χ, hχ, hz⟩
    obtain ⟨t, ht, hv⟩ := E.layerIncrement_eq_slope p (prescribed S.η χ) s a l z
    have hm : (E.scaledSecantSize p S s a l χ z)^k ≤ M z := by
      simpa only [scaledSecantSize, hv] using hM z χ hχ t ht
    exact pow_le_pow_left₀ hp.le (hz.le.trans hm) 4
  calc
    _ ≤ μ bad := measure_mono hsub
    _ = ENNReal.ofReal (μ.real bad) := (ofReal_measureReal (measure_ne_top μ bad)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hprob

/-- A common width event gives quantitative secants throughout a fixed training horizon. -/
private theorem prescribed_layer_secants (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) {u : ℝ} (hu : 0 < u) :
    ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ s ≤ t, ∀ χ : ℕ → Rows B,
      (∀ j ≤ s, ‖χ j‖ ≤ (n : ℝ) ^ e) → ∀ (a : Fin B) (l : Layer H),
        let D := E.layerIncrement p (prescribed S.η χ) s (z n) a l
        let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l (z n)
        |D| ≤ (n : ℝ) ^ (logitPower p l + u) ∧
          |D + S.η * (n : ℝ) ^ (logitPower p l) * K| ≤
            (n : ℝ) ^ (logitPower p l + u - freezeLoss p l) := by
  classical
  obtain ⟨k,hk⟩ := exists_nat_gt (1/u)
  have hku : 1 ≤ u * ((k+1 : ℕ) : ℝ) := by
    have h := (div_lt_iff₀ hu).mp hk
    push_cast
    nlinarith
  let I := Fin (t+1) × Fin B × Layer H
  obtain ⟨a₀,_,_⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  have hi' (i : I) := E.prescribed_secant_moment_tail p hi hg hb hr S i.1.val i.2.1 i.2.2 (k+1)
  choose v hv ht using hi'
  let e := Finset.univ.inf' Finset.univ_nonempty v
  obtain ⟨i₀,_,he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty v
  refine ⟨e, by rw [show e = v i₀ from he]; exact hv i₀, ?_⟩
  let bad (i : I) (n : ℕ) := {z : Draw H d n | ∃ χ : ℕ → Rows B,
    (∀ j ≤ i.1.val, ‖χ j‖ ≤ (n : ℝ)^(v i)) ∧
      (n : ℝ) < (E.scaledSecantSize p S i.1.val i.2.1 i.2.2 χ z)^(k+1)}
  have hgood (i : I) := ProgramsAS.ae_eventually_of_summable (A := bad i) (ht i) (widthLaw H d)
    (fun n z => z n) (fun n => measurable_pi_apply n)
    (fun n => Measure.infinitePi_map_eval (primitiveLaw H (d+1)) n)
  filter_upwards [ae_all_iff.2 hgood] with z hz
  filter_upwards [Filter.eventually_all.2 hz, eventually_ge_atTop (1 : ℕ)]
    with n hn hn₁ s hs χ hχ a l
  let i : I := (⟨s, Nat.lt_succ_of_le hs⟩, a, l)
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := zero_lt_one.trans_le h₁
  have hle : e ≤ v i := Finset.inf'_le v (Finset.mem_univ i)
  let M := E.scaledSecantSize p S s a l χ (z n)
  have hm : M^(k+1) ≤ n := le_of_not_gt (fun h => hn i
    ⟨χ, fun j hj => (hχ j hj).trans (Real.rpow_le_rpow_of_exponent_le h₁ hle), h⟩)
  have hM : M ≤ (n : ℝ)^u := by
    have hnon : 0 ≤ M := (mul_nonneg (Real.rpow_nonneg hp.le _) (abs_nonneg _)).trans (le_max_left _ _)
    apply (pow_le_pow_iff_left₀ hnon (Real.rpow_nonneg hp.le _) (Nat.succ_ne_zero k)).mp
    calc
      M^(k+1) ≤ (n : ℝ) := hm
      _ = (n : ℝ) ^ (1 : ℝ) := (Real.rpow_one _).symm
      _ ≤ (n : ℝ) ^ (u * ((k+1 : ℕ) : ℝ)) := Real.rpow_le_rpow_of_exponent_le h₁ hku
      _ = _ := Real.rpow_mul_natCast hp.le _ _
  have scale (w x : ℝ) (h : (n : ℝ)^(-w) * |x| ≤ (n : ℝ)^u) : |x| ≤ (n : ℝ)^(w+u) := by
    rw [Real.rpow_add hp]
    calc
      |x| = (n : ℝ)^w * ((n : ℝ)^(-w) * |x|) := by
        rw [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero, one_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left h (Real.rpow_nonneg hp.le _)
  let w := logitPower p l
  let loss := freezeLoss p l
  let D := E.layerIncrement p (prescribed S.η χ) s (z n) a l
  let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l (z n)
  change max ((n : ℝ)^(-w) * |D|) ((n : ℝ)^(loss-w) * |D + S.η * (n : ℝ)^w * K|) ≤ _ at hM
  obtain ⟨hD,hK⟩ := max_le_iff.1 hM
  refine ⟨scale w D hD, ?_⟩
  rw [show loss-w = -(w-loss) by ring] at hK
  have h := scale (w-loss) _ hK
  rwa [show w-loss+u = w+u-loss by ring] at h

/-- Polynomial growth of each feedback coordinate gives a common input radius. -/
private theorem feedback_cube [Nonempty (Fin B)] (S : Schedule B) (t : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ v : ℝ, 0 < v ∧ ∀ᶠ n : ℕ in atTop, ∀ x : Rows B, ‖x‖ ≤ (n : ℝ) ^ v →
      ‖S.error t x‖ ≤ (n : ℝ) ^ b := by
  classical
  have h (a : Fin B) : ∃ v : ℝ, 0 < v ∧ ∀ᶠ n : ℕ in atTop, ∀ x : Rows B,
      ‖x‖ ≤ (n : ℝ) ^ v → |S.error t x a| ≤ (n : ℝ) ^ b := by
    obtain ⟨L,k,hk⟩ := S.regular t a
    have hp : Limits.PLn (fun x => S.error t x a) L k := hk
    obtain ⟨v,hv,hpoly⟩ := polynomial_cube (|S.error t 0 a| + |L|) (by positivity) (k+1) hb
    refine ⟨v,hv,?_⟩
    filter_upwards [hpoly] with n hn x hx
    apply (hp.growth x).trans
    apply le_trans _ hn
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith only [hx, norm_nonneg x]) _) (by positivity)
  choose v hv hh using h
  let u := Finset.univ.inf' Finset.univ_nonempty v
  obtain ⟨a,_,ha⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty v
  refine ⟨u, by rw [show u = v a from ha]; exact hv a, ?_⟩
  filter_upwards [Filter.eventually_all.2 hh, eventually_ge_atTop (1 : ℕ)] with n hn hn₁ x hx
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)).2
  intro a
  rw [Real.norm_eq_abs]
  exact hn a x (hx.trans (Real.rpow_le_rpow_of_exponent_le h₁ (Finset.inf'_le v (Finset.mem_univ a))))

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
  classical
  obtain ⟨a₀, _, _⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  obtain ⟨v,hv,hfeedback⟩ := feedback_cube S t hb'
  obtain ⟨g,hg₀,hgap⟩ := tangent_gain_gap p hb hr
  let u := min (v/2) (g/4)
  have hu : 0 < u := lt_min (half_pos hv) (by positivity)
  have huv : u ≤ v/2 := min_le_left _ _
  have hug : u ≤ g/4 := min_le_right _ _
  obtain ⟨e,he,hsec⟩ := E.prescribed_layer_secants p hi hg hb hr S t hu
  let ε := min e u
  have hεu : ε ≤ u := min_le_right _ _
  let N := (H+1)+1
  have hC := ((tendsto_rpow_atTop hu).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (1 + (t : ℝ) * N + N)
  refine ⟨ε, lt_min he hu, ?_⟩
  filter_upwards [hsec, E.initial_logit_subpower p hi S hu] with z hz hbase
  filter_upwards [hz, hbase, hC, hfeedback, eventually_ge_atTop (1 : ℕ)]
    with n hn h₀ hnC hfb hn₁ χ hprev
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := zero_lt_one.trans_le h₁
  let R := (n : ℝ) ^ u
  change 1 + (t : ℝ) * N + N ≤ R at hnC
  have hR : 0 ≤ R := Real.rpow_nonneg hp.le _
  let T := prescribed S.η χ
  let F (s : ℕ) := E.f p T s (z n)
  have hwide : (n : ℝ) ^ ε ≤ (n : ℝ) ^ e :=
    Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left _ _)
  have hstep (s : ℕ) (hs : s < t) (a : Fin B) :
      |F (s+1) a - F s a| ≤ (N : ℝ) * R := by
    have h := hn s hs.le χ fun j hj => (hprev j (hj.trans_lt hs)).trans hwide
    rw [show F (s+1) a - F s a = ∑ l, E.layerIncrement p T s (z n) a l from
      (E.sum_layerIncrement p T s (z n) a).symm]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _ : Layer H, R := Finset.sum_le_sum fun l _ =>
        (h a l).1.trans (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith only [(hgap l).1]))
      _ = _ := by simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, N]
  constructor
  · apply hfb
    apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg hp.le _)).2
    intro a
    change ‖F t a‖ ≤ _
    rw [Real.norm_eq_abs]
    have hinit : |F 0 a| ≤ R := by
      have h := (norm_le_pi_norm (F 0) a).trans h₀
      simpa only [Real.norm_eq_abs] using h
    have hsum : |F t a - F 0 a| ≤ (t : ℝ) * ((N : ℝ) * R) := by
      rw [← Finset.sum_range_sub (fun s => F s a) t]
      apply (Finset.abs_sum_le_sum_abs _ _).trans
      calc
        _ ≤ ∑ _ ∈ Finset.range t, (N : ℝ) * R :=
          Finset.sum_le_sum fun s hs => hstep s (Finset.mem_range.1 hs) a
        _ = _ := by simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    calc
      |F t a| ≤ |F t a - F 0 a| + |F 0 a| := by
        have h := abs_add_le (F t a - F 0 a) (F 0 a)
        rwa [sub_add_cancel] at h
      _ ≤ (t : ℝ) * ((N : ℝ) * R) + R := add_le_add hsum hinit
      _ = (1 + (t : ℝ)*N) * R := by ring
      _ ≤ R * R := mul_le_mul_of_nonneg_right (by linarith only [hnC, Nat.cast_nonneg (α := ℝ) N]) hR
      _ ≤ _ := by
        change (n : ℝ)^u * (n : ℝ)^u ≤ (n : ℝ)^v
        rw [← Real.rpow_add hp]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)
  · intro hlast
    have h := hn t le_rfl χ (fun j hj => by
      rcases lt_or_eq_of_le hj with hj | rfl
      · exact (hprev j hj).trans hwide
      · exact hlast.trans hwide)
    apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg hp.le _)).2
    intro a
    let K (l : Layer H) := NT.contraction E.φ E.data (E.routine S) 1 t (fun j => χ j.val)
      ((0 : Fin 1),a) l (z n)
    let D (l : Layer H) := E.layerIncrement p T t (z n) a l
    have herr (l : Layer H) : |D l + S.η * (if logitPower p l = 0 then K l else 0)| ≤
        (n : ℝ) ^ (u-g) := by
      by_cases ha : logitPower p l = 0
      · rw [if_pos ha]
        have hl := (h a l).2
        change |D l + S.η * (n : ℝ) ^ (logitPower p l) * K l| ≤ _ at hl
        rw [ha, Real.rpow_zero, mul_one, zero_add] at hl
        exact hl.trans (Real.rpow_le_rpow_of_exponent_le h₁
          (sub_le_sub_left ((hgap l).2.1 ha) u))
      · rw [if_neg ha, mul_zero, add_zero]
        exact (h a l).1.trans (Real.rpow_le_rpow_of_exponent_le h₁
          (by linarith only [(hgap l).2.2 ha]))
    change |F (t+1) a - F t a + S.η * E.empiricalActiveOperator p S t (fun j => χ j.val) (z n) a| ≤ _
    rw [show F (t+1) a - F t a = ∑ l, D l from (E.sum_layerIncrement p T t (z n) a).symm]
    simp only [empiricalActiveOperator, active_iff_zero_gain, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _ : Layer H, (n : ℝ) ^ (u-g) := Finset.sum_le_sum fun l _ => herr l
      _ = (N : ℝ) * (n : ℝ) ^ (u-g) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, N]
      _ ≤ R * (n : ℝ) ^ (u-g) := mul_le_mul_of_nonneg_right
        (by linarith only [hnC, mul_nonneg (Nat.cast_nonneg (α := ℝ) t) (Nat.cast_nonneg N)]) (by positivity)
      _ ≤ _ := by
        change (n : ℝ)^u * (n : ℝ)^(u-g) ≤ (n : ℝ)^(-ε)
        rw [← Real.rpow_add hp]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)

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
      E.probeLayerPair p a (Fin.last H) true id η n z +
        (η * (n : ℝ) ^ (-p.radius (Fin.last (H+1)))) *
          E.probeLayerPair p a (Fin.last H) false E.readoutResponse η n z := by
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
  simp only [probeLayerPair, if_pos rfl, Bool.false_eq_true, if_false, if_true]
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
        have h := ((tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop).const_mul η
        rw [mul_zero] at h
        rw [if_neg hz]
        exact h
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

/-- Strict slack in both readout powers absorbs the two row factors in each summand. -/
private theorem inactive_logit_decay (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (ho : ¬ p.ActiveOutput) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
  let o := p.radius (Fin.last (H+1))
  have hor : 0 < o := lt_of_le_of_ne (hb.1 _) (fun h => ho (Or.inl h.symm))
  have htr : 1 < p.outInit + p.r :=
    lt_of_le_of_ne hb.2.1 (fun h => ho (Or.inr h.symm))
  let ε := min o (p.outInit + p.r - 1) / 4
  have hε : 0 < ε := div_pos (lt_min hor (sub_pos.mpr htr)) (by norm_num)
  have h₁ : 2*ε-o < 0 := by
    dsimp [ε]
    linarith [min_le_left o (p.outInit+p.r-1)]
  have h₂ : 1+2*ε-p.outInit-p.r < 0 := by
    dsimp [ε]
    linarith [min_le_right o (p.outInit+p.r-1)]
  have hr : 0 ≤ p.r := (Finset.le_inf'_iff _ _).2 fun j _ => hb.1 j.castSucc
  have hl (j : Fin (H+1)) : p.r ≤ p.radius j.castSucc :=
    Finset.inf'_le _ (Finset.mem_univ j)
  filter_upwards [E.normalized_row_envelope p hi hg hb S t (Fin.last H) true hr
    (fun j _ => hl j) hε] with z hz
  apply squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) _
    (by simpa only [zero_add] using
      (AdamSdeLimit.tendsto_nat_rpow_zero h₁).add (AdamSdeLimit.tendsto_nat_rpow_zero h₂))
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hnpos
  apply (pi_norm_le_iff_of_nonneg (by positivity)).2
  intro a
  let W := E.weights p S t (z n)
  let V := initial p (z n)
  let x := fun i => E.feature true (Fin.last H) W i a
  let y := fun i => E.feature true (Fin.last H) V i a
  have hterm (i : Fin n) :
      |W (.output i) * x i - V (.output i) * y i| ≤
        (n : ℝ)^(ε-1-o) * (n : ℝ)^ε + (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r) := by
    rw [show W (.output i) * x i - V (.output i) * y i =
      (W (.output i)-V (.output i)) * x i + V (.output i) * (x i-y i) by ring]
    refine (abs_add_le _ _).trans ?_
    simp only [abs_mul]
    exact add_le_add
      (mul_le_mul (hn i).2.2 ((hn i).1 a).1 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
      (mul_le_mul (hn i).2.1 ((hn i).1 a).2.2 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
  rw [Real.norm_eq_abs]
  change |logits E.φ E.data W a - logits E.φ E.data V a| ≤ _
  simp only [logits, Ops.linear_apply, mul_one, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum (fun i _ => hterm i)).trans ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  apply le_of_eq
  calc
    _ = (n : ℝ)^(1 : ℝ) * ((n : ℝ)^(ε-1-o) * (n : ℝ)^ε +
        (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r)) := by rw [Real.rpow_one]
    _ = _ := by
      rw [mul_add, ← Real.rpow_add hn', ← Real.rpow_add hn',
        ← Real.rpow_add hn', ← Real.rpow_add hn']
      congr 1 <;> congr 1 <;> ring

/-- At a nonzero example a test dominating the Jacobian square has positive tangent integral. -/
private theorem tangent_test_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Layer H)
    (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) (hdom : ∀ v, v (0,a)^2 ≤ F v) :
    0 < ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l := by
  classical
  let q := AbcdParam.ntp (H+1)
  obtain ⟨hi, hg, hh, ho, _⟩ := uniform_self (H := H) (1/2) (by norm_num) (by norm_num)
  change q.InitStable at hi
  change q.InitFaithful at hg
  change ∀ j : Fin (H+1), q.radius j.castSucc = 1/2 at hh
  change q.radius (Fin.last (H+1)) = 0 at ho
  have hr : 1/2 ≤ q.r := (Finset.le_inf'_iff _ _).2 fun j _ => (hh j).ge
  have hb : q.TrainBounds := by
    refine ⟨?_, by linarith [hi.2], ?_⟩
    · intro j
      rcases Fin.eq_castSucc_or_eq_last j with ⟨k, rfl⟩ | rfl
      · rw [hh k]
        norm_num
      · exact ho.ge
    · norm_num [q, AbcdParam.ntp, AbcdParam.uniform, Fin.last]
  obtain ⟨ε, hε, hlow⟩ := E.attainable_optimizer_inputs q hi hg hb 0 a ha
  let S := singleProbe a (ε/2)
  obtain ⟨c, hc, hL⟩ := hlow _ (half_pos hε) (half_lt_self hε) 0 le_rfl l
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l F hF
  rw [← NT.jacobian_ket E.φ E.data (E.routine S) hs 1 l F hF A hA]
  have hZ (n : ℕ) : MeasurePreserving (fun z : (m : ℕ) → Draw H d m => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun m => primitiveLaw H (d+1) m) n
  obtain ⟨z, hz, hlim⟩ := (hL.and (A.ae _ hZ)).exists
  apply hc.trans_le (ge_of_tendsto hlim ?_)
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  let J := NT.baseTangent (T := 0) E.φ E.data 1 (z n)
  have hgrad (e : Edge H d n) :
      optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n)) e = -J e (0,a) := by
    simp [J, S, singleProbe, routine, optimizerInput, NT.baseTangent, q, ite_mul]
  change c ≤ layerMeanSq (optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n))) l at hn
  simp only [layerMeanSq, hgrad, neg_sq] at hn
  let N := layerSum (d := d) (n := n) (fun _ => 1) l
  let D := (n : ℝ) ^ (2 * NT.countExponent l)
  have hD : 0 < D := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
  have hcount : D ≤ N := by
    obtain ⟨j, _⟩ := ha
    have hdNat : 1 ≤ d := (Nat.zero_le j.val).trans_lt j.isLt
    have hd : (1 : ℝ) ≤ d := by exact_mod_cast hdNat
    have hhf : 2 * (1/2 : ℝ) = 1 := by norm_num
    by_cases h0 : l.val = 0
    · simpa [D, N, NT.countExponent, layerSum, h0, hhf, nsmul_eq_mul] using
        (le_mul_of_one_le_right (Nat.cast_nonneg n : (0 : ℝ) ≤ n) hd)
    · by_cases hmid : l.val ≤ H
      · have hne : l ≠ Fin.last (H+1) := by
          intro he
          rw [he] at hmid
          exact (Nat.not_succ_le_self H) hmid
        simp [D, N, NT.countExponent, layerSum, h0, hmid, hne, nsmul_eq_mul, Real.rpow_two, pow_two]
      · have he : l = Fin.last (H+1) := Fin.ext (by
          have := l.isLt
          change l.val = H+1
          omega)
        have hout : l.val = 0 ∨ l = Fin.last (H+1) := Or.inr he
        have hboundary : NT.countExponent l = 1/2 := if_pos hout
        simp [D, N, hboundary, layerSum, h0, hmid, hhf, nsmul_eq_mul]
  have hmono : layerSum (fun e => (J e (0,a))^2) l ≤ layerSum (fun e => F (J e)) l := by
    unfold layerSum
    split
    · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
    · split
      · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
      · exact Finset.sum_le_sum fun j _ => hdom _
  rw [hA n hnpos]
  apply (le_div_iff₀ hD).2
  exact (mul_le_mul_of_nonneg_left hcount hc.le).trans
    (((le_div_iff₀ (hD.trans_le hcount)).1 hn).trans hmono)

/-- A nonzero limiting logit coordinate witnesses nontriviality on the product law. -/
private theorem nontrivial_of_coordinate (S : Schedule B) (a : Fin B) {v : ℝ} (hv : v ≠ 0)
    (h : Vanishes (fun _ z => E.f p S 1 z a - E.f p S 0 z a - v)) : E.Nontrivial p := by
  refine ⟨S, 1, ?_⟩
  intro hzero
  obtain ⟨z, hz, hd⟩ := ((tends_of_vanishes_sub h).and hzero).exists
  have hvec : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hd
  exact hv (tendsto_nhds_unique hz (((continuous_apply a).tendsto (0 : Rows B)).comp hvec))

/-- A scalar optimizer applied to one masked column gives a PL diagonal test on the tangent field. -/
private theorem diagonal_site_pl (l : Layer H) (a : Fin B) (g : ℝ → ℝ)
    (hg : Blocks.PLx (fun w : Rows 1 => g (w 0))) :
    NT.SitePL (fun v : NT.SiteValues 0 B => v (0,a) * g (v (0,a))) := by
  classical
  let R : Routine H B := ⟨1, fun _ _ w => g (w 0), fun _ _ _ => 0⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  have hf := (NT.response_tests (T := 0) R l 0 hg χ).1 (0,a)
  simpa [NT.response, NT.timeIndex, R, χ, ite_mul] using hf

/-- Sign preservation gives a strictly positive diagonal contraction in each layer. -/
private theorem masked_operator_pos (l : Layer H) (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) :
    0 < NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0
      (fun _ b => if b = a then 1 else 0) (0,a) l := by
  classical
  let μ := NT.tangent H 0 E.φ E.data 1 l
  let g := fun x : ℝ => E.Q l 0 (fun _ => x)
  have hg : Blocks.PLx (fun w : Rows 1 => g (w 0)) :=
    Blocks.PLx.comp_pl (E.optimizer.regular l 0) (fun _ => Blocks.PLx.coord (0 : Fin 1))
  have hpos (x : ℝ) (hx : x ≠ 0) : 0 < x * g x := by
    have hsg : SignType.sign (g x) = SignType.sign x := E.optimizer.first l x
    rcases lt_or_gt_of_ne hx with h | h
    · exact mul_pos_of_neg_of_neg h (sign_eq_neg_one_iff.mp (hsg.trans (sign_neg h)))
    · exact mul_pos h (sign_eq_one_iff.mp (hsg.trans (sign_pos h)))
  have hnon (x : ℝ) : 0 ≤ x * g x := by
    by_cases h : x = 0
    · simp [h]
    · exact (hpos x h).le
  let J := fun v : NT.SiteValues 0 B => v (0,a)
  have h₁ : 0 < ∫ v, J v * J v ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a id (Blocks.PLx.coord 0))
      (fun v => by simp [J, pow_two])
  have h₂ : 0 < ∫ v, J v * (J v + g (J v)) ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a (fun x => x + g x)
      ((Blocks.PLx.coord (0 : Fin 1)).add hg)) (fun v => by
        change J v ^ 2 ≤ J v * (J v + g (J v))
        nlinarith only [hnon (J v)])
  have hi₁ : Integrable (fun v => J v * J v) μ := Integrable.of_integral_ne_zero h₁.ne'
  have hi₂ : Integrable (fun v => J v * (J v + g (J v))) μ := Integrable.of_integral_ne_zero h₂.ne'
  have hi : Integrable (fun v => J v * g (J v)) μ := (hi₂.sub hi₁).congr (ae_of_all _ fun v => by
    change J v * (J v + g (J v)) - J v * J v = J v * g (J v)
    ring)
  have hmass := (integral_pos_iff_support_of_nonneg (fun v => mul_self_nonneg (J v)) hi₁).1 h₁
  have hresponse : 0 < ∫ v, J v * g (J v) ∂μ := by
    apply (integral_pos_iff_support_of_nonneg (fun v => hnon (J v)) hi).2
    apply hmass.trans_le (measure_mono ?_)
    intro v hv
    change J v * J v ≠ 0 at hv
    exact (hpos _ (left_ne_zero_of_mul hv)).ne'
  simpa [J, g, μ, NT.operator, NT.response, NT.timeIndex, ite_mul] using hresponse

/-- At positive radius an active layer makes the masked tangent sum strictly positive. -/
private theorem active_probe_nontrivial (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (ha : p.ActiveOutput) : E.Nontrivial p := by
  classical
  obtain ⟨a, j, hj⟩ := E.nonzero
  let S : Schedule B := ⟨1, fun _ _ b => if b = a then 1 else 0, fun _ _ => Blocks.PLx.const _⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  let active (l : Layer H) := (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
    (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1)
  let term (l : Layer H) := if active l then
    NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0 χ (0,a) l else 0
  have hpos (l : Layer H) := E.masked_operator_pos l a ⟨j, hj⟩
  have hnon (l : Layer H) : 0 ≤ term l := by
    by_cases h : active l
    · simpa only [term, if_pos h] using (hpos l).le
    · simp only [term, if_neg h, le_refl]
  obtain ⟨l, hl⟩ : ∃ l, active l := by
    rcases ha with h | h
    · exact ⟨_, Or.inl ⟨rfl,h⟩⟩
    · obtain ⟨i, _, he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
        (fun i : Fin (H+1) => p.radius i.castSucc)
      change p.r = p.radius i.castSucc at he
      exact ⟨i.castSucc, Or.inr ⟨Fin.castSucc_ne_last i, he ▸ h⟩⟩
  have hK : 0 < E.activeOperator p 0 χ a := by
    change 0 < ∑ k, term k
    have ht : 0 < term l := by simpa only [term, if_pos hl] using hpos l
    exact ht.trans_le (Finset.single_le_sum (fun k _ => hnon k) (Finset.mem_univ l))
  apply E.nontrivial_of_coordinate p S a (neg_ne_zero.mpr hK.ne')
  have hlim := E.active_operator_update p hi hg hb hr S 0
  filter_upwards [hlim] with z hz
  have hv : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n) + E.activeOperator p 0 χ)
      atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    simpa only [S, Nat.zero_add, one_smul, χ] using hz
  have hva : Tendsto (fun n => E.f p S 1 (z n) a - E.f p S 0 (z n) a + E.activeOperator p 0 χ a)
      atTop (𝓝 0) := ((continuous_apply a).tendsto (0 : Rows B)).comp hv
  simpa only [sub_neg_eq_add] using hva

/-- The readout and transported feature terms are the two possible active terms [thm:nontrivial]. -/
theorem nontrivial_iff (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.Nontrivial p ↔ p.ActiveOutput := by
  constructor
  · rintro ⟨S, t, h⟩
    by_contra ho
    exact h (E.inactive_logit_decay p hi hg hb ho S t)
  · intro ha
    rcases p.exponent_dichotomy hb with hr | hr
    · obtain ⟨δ, hδ⟩ := E.activation.asymptote
      obtain ⟨a, j, hj⟩ := E.nonzero
      obtain ⟨F, c, hc, hF, hlim⟩ := E.one_step_output_power p hi hg hb ha hr δ hδ a ⟨j, hj⟩
      obtain ⟨η, hη, hratio⟩ := ((eventually_gt_atTop (0 : ℝ)).and
        (hlim.eventually (Ioi_mem_nhds hc))).exists
      have hne : F η ≠ 0 := by
        intro h
        simp [h] at hratio
      exact E.nontrivial_of_coordinate p (singleProbe a η) a hne (hF η hη)
    · exact E.active_probe_nontrivial p hi hg hb hr ha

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
