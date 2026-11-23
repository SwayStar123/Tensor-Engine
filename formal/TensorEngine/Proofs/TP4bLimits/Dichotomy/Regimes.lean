import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred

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
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation matrixEdge compile_row_exprs
  MuEdge MuEdge.layer MuEdge.atRow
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
  ⟨w.n, w.pos, fun j => ((Fintype.equivFin s).symm j).val.value w.η w.n w.b, w.z⟩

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
  exact ⟨_, .scalar (Blocks.PLx.coord j), fun w _ _ _ => by simp [TrainingDraw.sample, j]⟩

private theorem const (c : ℝ) : Register ok (fun _ _ _ => c) :=
  ⟨∅, fun _ _ => ⟨_, .scalar (Blocks.PLx.const c), fun _ _ _ _ => rfl⟩⟩

private theorem input (j : Fin (d+1)) : Register ok (fun w i _ => w.z.1 i j) :=
  ⟨∅, fun _ _ => ⟨_, .input j, fun _ _ _ _ => rfl⟩⟩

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
  exact ⟨_, .map hF hf, fun w hw i j => congrArg F (funext (he w hw i j))⟩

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
  exact ⟨_, .swap hf, fun w hw i j => he w hw j i⟩

private theorem column {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w _ j => x w j j) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, .column hf, fun w hw _ j => he w hw j j⟩

private theorem mean {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w i _ => (∑ j, x w i j) / w.n) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, .mean hf, fun w hw i _ => congrArg (fun m : ℝ => m / w.n)
    (Finset.sum_congr rfl fun j _ => he w hw i j)⟩

private theorem mat (k : Fin H) (tr : Bool) {x : TrainingField H d B} (hx : Register ok x) :
    Register ok (fun w i _ => ∑ j, ((w.n : ℝ) ^ (-(1/2) : ℝ) *
      (matrixEdge k tr i j : Edge H d w.n).noise w.z) * x w j j) := by
  obtain ⟨s, hs⟩ := hx
  refine ⟨s, fun u hu => ?_⟩
  obtain ⟨f, hf, he⟩ := hs u hu
  exact ⟨_, .mat k tr hf, fun w hw i _ => Finset.sum_congr rfl fun j _ =>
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
  apply le_trans (intervalIntegral.norm_integral_le_of_norm_le_const (C :=
    |C| * (1 + ‖v‖ + ‖w‖)^m * ‖v-w‖) ?_) (by simp)
  intro t ht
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
      (add_le_add (add_le_add_left (hA t ht' v) 1) (hA t ht' w)) _) (abs_nonneg _))
    hd (abs_nonneg _) (by positivity))

/-- Multiplying by the segment length gives the activation difference, including at length zero. -/
private theorem segmentSlope_step (x y : ℝ) :
    segmentSlope E.φ ![x,y] * (y-x) = E.φ y - E.φ x := by
  let A (t : ℝ) := (1-t)*x + t*y
  have hA (t : ℝ) : HasDerivAt A (y-x) t := by
    convert (((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_id t)).mul_const x).add
      ((hasDerivAt_id t).mul_const y) using 1 <;> simp [A] <;> ring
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
  cases tr <;> simp [matrixEdge, initial, Edge.layer, h]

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
    | false => exact hW (.middle k)
    | true => exact (hW (.middle k)).swap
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
  apply ((Register.power (sub_nonpos.mpr hq)).mul (hW (.input b))).congr
  intro w _ i _
  change (w.n : ℝ)^(q-p.radius 0) * ((w.n : ℝ)^(p.a 0 + p.c 0) * _) = _
  rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr w.pos)]
  have he : q - p.radius 0 + (p.a 0+p.c 0) = q := by
    simp only [AbcdParam.radius, Fin.val_zero, if_pos rfl, sub_zero]
    ring
  rw [he]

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
    apply ((Register.input (Fin.last d)).add ((Register.power he).mul (hW .output))).congr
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
    have hstep := ((hW .output).mul (Register.unary E.activation.pl hpre)).column.mean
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
      show p.d 0 - p.a 0 = p.outInit from he 0, routine, W]
    exact Finset.sum_congr rfl fun a _ => by ring
  | middle k =>
    apply (Register.sum fun a => (err a).mul ((sens k.succ a).mul (x k.castSucc a).column)).congr
    intro w _ i j
    simp only [optimizerInput, MuEdge.atRow, Edge.layer, jacobian, he, Finset.mul_sum, routine, W]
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
  simpa only [he w hw] using (hP (w.sample s) i).2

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
    | outputStep => exact hW .output
    | inputGradient j => exact E.gradient_register p hi hg hb S t t le_rfl hW (.input j)
    | outputGradient => exact E.gradient_register p hi hg hb S t t le_rfl hW .output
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
  obtain ⟨A,hA⟩ := E.normalized_history_registers p hi hg hb S t e he hle _ hF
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

/-- The only unbounded input to a completed training program is the initial Gaussian readout. -/
private theorem gaussian_baseline_program_tail (hi : p.InitStable) (ho : p.outInit < 1)
    (A : TrainingReadout H d B) (η : ℝ) :
    Rate.SummableRate (fun n => primitiveLaw H (d+1) n {z |
      (n : ℝ) < A.P.avg (fun row => row A.coord) (A.inputs η n (E.externalBaseline p z)) z}) := by
  -- Conditional on the hidden draw, each baseline coordinate is n^(1/2-outInit) sqrt(A) Z
  -- with A its initial column energy. init_column_cvI discards A above a fixed cutoff at
  -- summable cost. Gaussian moments then put the finite baseline in any n^α cube off summable sets.
  -- For a deterministic scalar mesh use P73 (26) at arbitrarily high order: the fixed-input
  -- moment induction grows polynomially in the cube radius. On polynomially bounded Gaussian
  -- arrays, PL propagation gives a polynomial Lipschitz bound for interpolating a fine mesh.
  -- Bound mesh cardinality first with α ≤ 1, then choose the moment order and finally shrink α.
  sorry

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
    rw [AbcdParam.radius, if_neg (Nat.succ_ne_zero H : (Fin.last (H+1)).val ≠ 0)]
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
    simp only [F, trainingRow, normalized_row_size, e, if_pos rfl, abs_mul,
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
      (fun n => (∑ i, G (preact E.φ E.data (initial p (z n)) k a i)) / n) atTop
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
  let v (j : BPIndex H B) : RowField H d 0 := fun w i _ => E.initialField p j w.z i
  have pre (k : ℕ) (hk : k ≤ H) (a : Fin B) :
      RowExpr (fun (w : MuSample H d 0) i _ => preact E.φ E.data (initial p w.z) k a i) := by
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
        congrArg (· * _) (initial_matrix_eq p hi w.z l false i j).symm
  have up (r : ℕ) (hr : r ≤ H) (a : Fin B) :
      RowExpr (fun (w : MuSample H d 0) i _ => (w.n : ℝ)^p.outInit *
        upstream E.φ E.data (initial p w.z) r a i) := by
    induction r with
    | zero =>
      apply RowExpr.congr (RowExpr.input (Fin.last d))
      intro w i _
      change _ = (w.n : ℝ)^p.outInit * ((w.n : ℝ)^(-p.outInit) * w.z.1 i (Fin.last d))
      rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr w.pos), add_neg_cancel, Real.rpow_zero, one_mul]
    | succ r ih =>
      let l : Fin H := ⟨H-1-r, by omega⟩
      have hd := RowExpr.map E.activation.derivative (v := fun _ =>
        fun (w : MuSample H d 0) i _ => preact E.φ E.data (initial p w.z) (H-r) a i)
        (fun _ => pre (H-r) (Nat.sub_le _ _) a)
      apply RowExpr.congr (RowExpr.mat l true (RowExpr.mul (ih (by omega)) hd))
      intro w i _
      simp only [upstream, dif_pos (show r < H from hr), Ops.linearT_apply, mul_one, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      rw [← initial_matrix_eq p hi w.z l true i j]
      simp only [l, matrixEdge, if_true]
      ring
  have hv (j : BPIndex H B) : RowExpr (v j) := by
    rcases j with ⟨k | r, b⟩
    · exact pre k.val (Nat.le_of_lt_succ k.isLt) b.2
    · exact up r.val (Nat.le_of_lt_succ r.isLt) b.2
  obtain ⟨P,K,loc,_,h⟩ := compile_row_exprs v hv (fun _ _ => 0) (fun _ _ _ _ => Blocks.PLx.const 0)
  exact ⟨P,K,loc,fun n hn z i => (h ⟨n,hn,0,z⟩ i).1⟩

/-- The same test has a given-space readout limit and the BP Gaussian probability limit. -/
private theorem initial_field_ae (hi : p.InitStable) (S : Schedule B)
    (F : Rows (Fintype.card (BPIndex H B)) → ℝ) (hF : Blocks.PLx F) :
    let idx := (Fintype.equivFin (BPIndex H B)).symm
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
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
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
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
  let U := fun i : NT.Site 0 B => (h i).toLp (fun v => v i)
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
    rw [← hmap, integral_map hm.aemeasurable ((measurable_pi_apply b).mul
      (measurable_pi_apply b)).aestronglyMeasurable]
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
      dsimp only [r]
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
    change ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => (∑ i, h n (z n) i) / n) atTop
      (𝓝 (∫ z, G (z.1 b) ∂μ.prod ν)) at hp
    rwa [he'] at hp
  have hpair : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
      (∑ i, h n (z n) i * (u n (z n) i)^2) / n) atTop (𝓝 (m * K b b)) := by
    have hp := E.initial_pair_ae p hi a l rev _ hGsq
    rw [hcov] at hp
    have he := integral_prod_mul (μ := μ) (ν := ν)
      (fun x : NT.SiteValues 0 B => G (x b)) (fun y => y b ^ 2)
    rw [hv] at he
    change (∫ z, G (z.1 b) * z.2 b ^ 2 ∂μ.prod ν) = m * K b b at he
    change ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => (∑ i, h n (z n) i *
      ((n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) rev.val a i)^2) / n) atTop
      (𝓝 (∫ z, G (z.1 b) * z.2 b ^ 2 ∂μ.prod ν)) at hp
    rwa [he,hr] at hp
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

/-- Compile the divided difference between two prefixes differing at a single weight layer. -/
private theorem probe_layer_secant_readout (hi : p.InitStable) (hg : p.InitFaithful)
    (a : Fin B) (q j : Layer H) (hj : j ≤ q)
    (hr : ∀ i : Fin (H+1), i.val < q.val → 0 ≤ p.radius i.castSucc) :
    ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.probeEval 0 n z = E.frozenProbe a j n z ∧ ∀ η : ℝ,
        E.probePrefix p a q (j.val+1) η n z - E.probePrefix p a q j.val η n z =
          η * ((n : ℝ) ^ (if q = Fin.last (H+1) then logitPower p j else -p.radius j) *
            A.probeEval η n z) := by
  -- Both prefixes have the same trained input at j. Apply the frozen signed update there
  -- and carry its unit displacement through the remaining initial matrices. At each
  -- intervening activation use v * ∫₀¹ φ'(u + s*t*v) ds, with t = η n^(-radius j).
  -- Interpolation of the two endpoints is 1-Lipschitz in their sup norm, uniformly in s,
  -- so integrating the PL derivative preserves its polynomial Lipschitz bound.
  -- At a hidden target stop before its activation and pair with its frozen sensitivity.
  -- At the readout use the original Gaussian output vector, or the updated input if j is
  -- the readout itself. The target's own unbounded gain is always factored out first.
  -- At η = 0 the secants are derivatives: transposing the remaining initial matrices
  -- gives exactly the frozen sensitivity at j, including the input-coordinate counting sum.
  sorry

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
      obtain rfl : u = (0 : Fin 1) := Subsingleton.elim _ _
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
  simp only [probePrefix, Nat.lt_succ_self, or_true, if_true]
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
        simp [K, X, Matrix.mul_apply, Matrix.conjTranspose_apply]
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
      rw [integral_map ha.aemeasurable ((measurable_pi_apply i).mul (measurable_pi_apply i)).aestronglyMeasurable]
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
    rw [integral_map hg.aemeasurable ((measurable_pi_apply i).mul (measurable_pi_apply i)).aestronglyMeasurable]
    simp only [gate, ← sq, mul_pow]
    rw [integral_prod_mul (fun x : NT.SiteValues 0 B => deriv E.φ (x i) ^ 2)
      (fun y : NT.SiteValues 0 B => y i ^ 2), (hd i).2, (hu i).2]

/-- The reverse Gaussian recursion gives one independent squared slope per remaining layer. -/
private theorem backLaw_probe_second (a : Fin B) (k : ℕ) (hk : k ≤ H) :
    (∫ v, v (0,a) ^ 2 ∂NT.backLaw H 0 E.φ E.data 1 (H-k)) =
      ∏ j ∈ Finset.Icc k H, E.slopeEnergy a j := by
  classical
  let m := NT.backLaw H 0 E.φ E.data 1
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
          simp [K, X, Matrix.mul_apply, Matrix.conjTranspose_apply, Fin.sum_univ_one]
        rw [he]
        exact Matrix.posSemidef_self_mul_conjTranspose X
      have hm : m 0 = E.probeGateLaw H K := by simp [m, NT.backLaw, probeGateLaw, NT.decayCov, K]
      rw [hm]
      simpa [K] using E.probe_gate_second H K hK
    | succ r ih =>
      intro hr
      let j := H-(r+1)
      have hj : j+1 = H-r := by
        dsimp [j]
        omega
      have hm : m (r+1) = E.probeGateLaw j (NT.second (m r)) := by
        simp [m, NT.backLaw, probeGateLaw, NT.decayCov, j]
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
      simpa only [hproj, mul_div_assoc, sub_self, e, q] using hlim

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
    (fun j _ => by simpa only [o, if_pos rfl] using
      (Finset.le_sup' (logitPower p) (Finset.mem_univ j)))
    (fun η n => (E.probe_measurable p a o η n).1)
  simpa only [probePrefix, Nat.lt_succ_self, or_true, if_true, o, if_pos rfl, Fin.val_last,
    f, weights, trained, history] using h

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

/-- Finite register representation of the masked forward prefix with a free noise multiplier. -/
private theorem probeRowMean_program (hi : p.InitStable) (hg : p.InitFaithful)
    (hr : ∀ i : Fin (H+1), 0 ≤ p.radius i.castSucc) (a : Fin B) (k : ℕ) (hk : k ≤ H)
    (G : Rows 3 → ℝ) (hG : Blocks.PLx G) :
    ∃ A : TrainingReadout H d B, ∀ η b n (z : Draw H d n),
      A.P.avg (fun u => u A.coord) (A.inputs η n (fun _ => b)) z =
        E.probeRowMean p a k G η b n z := by
  -- Store the frozen activations and n^outInit times each sensitivity using the same matrices.
  -- At the input, contract Q₀(-scaledSensitivity_i * data_j) against data_j by a fixed sum.
  -- At a square layer, apply the initial matrix to the trained incoming feature. Subtract
  -- η n^(-radius) times the row average of Q₀(-scaledSensitivity_i * initialFeature_j)
  -- times trainedFeature_j. Faithfulness gives these arguments exactly at positive width.
  -- A baseline slot carries b; multiply it by the original readout coordinate before G.
  -- Both empirical means are zero at width zero.
  sorry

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
      simpa only [E.lastRowStatistic_factor p, Y] using (hYm n).mul (hMm n)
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
  -- Run the masked one-step program at fixed rate and fold the independent upstream normal.
  -- Regress the current forward hat on the selected initial preactivation, retaining a zero
  -- residual variance if collinear. The active leading bar integrates -Q(-dX)Y against
  -- the previous joint row law (count the signed data coordinates at the input). Inactive
  -- propagation has dot coefficient E[D_prev Y]/E[d²], positive by prev. The same recursion
  -- on each other column needs only existence of its limit. After division by the prefix power,
  -- probe_activation_error gives a uniform postactivation error C/η^e for e>0; PL growth
  -- bounds all normalized halves by a fixed Gaussian polynomial for η≥1.
  sorry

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
    simpa only [if_pos ⟨hjl,hj⟩] using pow_pos hδ.1 (l.val+1-j.val)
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
      cases back <;> simp [F, probeColumnSample, probeColumnPower, ite_apply, mul_div_assoc])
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

/-- Polynomial dual-Lipschitz discrepancy of the frozen tangent entries at one layer. -/
private theorem frozen_site_discrepancy (l : Layer H) (k : ℕ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (F : NT.SiteValues 0 B → ℝ) (L : ℝ), 0 ≤ L → F 0 = 0 → Limits.PLn F L k →
        |(∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) -
          layerSum (fun e => F (NT.baseTangent E.φ E.data 1 (z n) e)) l /
            (n : ℝ) ^ (2 * NT.countExponent l)| ≤ L * (n : ℝ) ^ (-δ) := by
  -- Transfer PL tests to the iid ket rows by P74's normalized Frobenius coupling and R2's
  -- coordinate envelope. Partition the iid marginals on a box of radius n^u at mesh n^(-v).
  -- For dimension m choose m(u+v)<1/8. High even bin-count moments give simultaneous
  -- errors ≤ n^(-1/4) per cell off summable events. Choose u small relative to v and the
  -- degree of the site decoder: the PL mesh error and the weighted sum of bin errors decay.
  -- Higher moments handle the tails. Multiply the empirical marginals for a square layer
  -- (diagonal pairs included), and sum over the fixed input coordinates for the input layer.
  sorry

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
    ae_of_all _ fun _ _ _ => by simp [X]
  let m := AbcdParam.mup (H+1)
  obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  have hm₁ : m.outInit = 1 := by simpa only [sub_zero] using hmOut
  have hc (a : Fin B) : ∀ᵐ z ∂μ, ∀ᶠ n : ℕ in atTop,
      |logits E.φ E.data (initial p (z n)) a| ≤ (n : ℝ) ^ u := by
    let R := A 0 0 (.logit a)
    have hket : R.ket = 0 := E.mu_initial_ket_zero S hs A hA 0 a
    obtain ⟨L,k,hk⟩ := R.regular
    have ht : Limits.PLn R.test L k := hk
    have ht' := ht.comp_hom (AddMonoidHom.snd (Rows 0) (Rows (R.K+R.K))) norm_snd_le
    have hrate : Programs.OuterRate.ASRootRate μ (fun n z => R.eval (z n) - R.ket) :=
      Programs.OuterRate.nexort_scalar_rate_as R.program μ X hX hμ hzero R.K ht'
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
          (by linarith only [hm₁, hi.2])) (abs_nonneg _)
      _ ≤ _ := by
        rw [Real.rpow_add hp, mul_assoc]
        exact mul_le_of_le_one_right (Real.rpow_nonneg hp.le _) hn.le
  filter_upwards [ae_all_iff.2 hc] with z hz
  filter_upwards [Filter.eventually_all.2 hz] with n hn
  exact (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) u)).2
    fun a => by simpa only [Real.norm_eq_abs] using hn a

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
    constructor <;> intro h <;> linarith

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
    · rw [gap, if_pos ha, freezeLoss]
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
    · rw [gap, if_neg ha]
      exact neg_pos.mpr (lt_of_le_of_ne (hnon l) ha)
  let g := Finset.univ.inf' Finset.univ_nonempty gap
  obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty gap
  refine ⟨g, by rw [show g = gap j from hj]; exact hpos j, ?_⟩
  intro l
  have hle : g ≤ gap l := Finset.inf'_le gap (Finset.mem_univ l)
  refine ⟨hnon l, fun h => ?_, fun h => ?_⟩
  · simpa only [gap, if_pos h] using hle
  · rw [gap, if_neg h] at hle
    linarith

/-- Size of a single tensor replacement and its freezing error, each in its own width units. -/
private def scaledSecantSize (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (χ : ℕ → Rows B) {n : ℕ} (z : Draw H d n) : ℝ :=
  let w := logitPower p l
  let D := E.layerIncrement p (prescribed S.η χ) s z a l
  let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l z
  max ((n : ℝ) ^ (-w) * |D|) ((n : ℝ) ^ (freezeLoss p l - w) * |D + S.η * (n : ℝ)^w * K|)

/-- A one-width tail for one normalized mixed-layer secant at a prescribed moment order. -/
private theorem prescribed_secant_moment_tail (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H) (k : ℕ) :
    ∃ e : ℝ, 0 < e ∧ Rate.SummableRate (fun n => primitiveLaw H (d+1) n
      {z | ∃ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ (n : ℝ)^e) ∧
        (n : ℝ) < (E.scaledSecantSize p S s a l χ z)^k}) := by
  -- Interpolate tensor l between the two mixed networks. Dividing its slope by n^w gives
  -- a normalized pairing of the physical Jacobian with the optimizer bar. Store forward
  -- differences in units n^(-r), using v ∫₀¹ φ'(h+τεv) dτ for an increment εv.
  -- Control normalized reverse differences in empirical ℓ²: the initial transpose has bounded
  -- operator norm, the update has bounded Frobenius norm in its normalized units, and the PL
  -- bound on φ' controls the gate difference. This costs n^(-r) + n^(b_out-c_out) before
  -- normalization; the readout needs only forward differences. Apply Cauchy–Schwarz to the
  -- optimizer and Jacobian replacements. High moments of the actual and frozen registers bound
  -- their coordinate maxima. In the P73 (26) mesh argument include the interpolation coordinate
  -- in [0,1]; fix the mesh exponent and moment order at e ≤ 1, then shrink e to absorb constants.
  sorry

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
      |F t a| ≤ |F t a - F 0 a| + |F 0 a| := by simpa only [sub_add_cancel] using
        abs_add_le (F t a - F 0 a) (F 0 a)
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
