import TensorEngine.Proofs.TP4bLimits.NT.Kets
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.Plumbing
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Measurable
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import Mathlib.Probability.ProductMeasure

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped BigOperators MeasureTheory ProbabilityTheory

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

/-- A finite scalar observable and its ket are two readings of one primitive program. -/
structure Readout (H d : ℕ) where
  program : PrimitiveProgram H (d+1) 0
  K : ℕ
  test : Rows (K+K) → ℝ
  regular : Blocks.PLx test

def Readout.eval (A : Readout H d) {n : ℕ} (z : Draw H d n) : ℝ := A.program.avg A.test 0 z

def Readout.ket (A : Readout H d) : ℝ := A.program.encoded.ketAvg A.test 0

/-- Given-space readout of the MLP program [thm:MasterTheorem], P73 E1. -/
theorem Readout.ae (A : Readout H d) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => A.eval (Z n ω)) atTop (𝓝 A.ket) := by
  obtain ⟨C,p,h⟩ := A.regular
  have ha := nexort_ae A.program A.K hZ (θ := fun _ _ => 0) (c₀ := 0)
    (ae_of_all μ fun _ => tendsto_const_nhds)
  exact ha.mono fun _ hw => hw A.test C p h

namespace NT

def countExponent (l : Layer H) : ℝ :=
  if l.val = 0 ∨ l = Fin.last (H+1) then 1/2 else 1

/-- Physical Jacobian in the gradient units seen by Q [eqn:faithful_init]. -/
def baseTangent {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (e : Edge H d n) (i : Site T B) : ℝ :=
  let p := AbcdParam.ntp (H+1)
  let W := fun b => ρ ^ i.1.val * initial p z b
  (n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian φ ξ W i.2 e

/-- The two-index empirical contraction retains every diagonal collision [eqn:KQ, eqn:outernonlin]. -/
def contraction {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) (z : Draw H d n) : ℝ :=
  layerSum (fun e => baseTangent φ ξ ρ z e i *
    response R.Q l s χ (baseTangent (T := T) φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)

def SitePL {T B : ℕ} (F : SiteValues T B → ℝ) : Prop :=
  ∃ C p, Limits.PLn F C p

/-- A PL test of the normalized initial Jacobian is one finite outer readout [eqn:outernonlin]. -/
theorem jacobian_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F) :
    ∃ A : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l) := by
  sorry

/-- Identify the ket of the same readout by the forward and backward Gaussian recursions [TP4b:755–797]. -/
theorem jacobian_ket {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F)
    (A : Readout H d) (hA : ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)) :
    A.ket = ∫ v, F v ∂tangent H T φ ξ ρ l := by
  sorry

/-- The readout and squared norm use PL tests of the same Jacobian history [eqn:KQ, TP4b:2513–2520]. -/
theorem response_tests {T : ℕ} (R : Routine H B) (l : Layer H) (s : ℕ)
    (hq : Blocks.PLx (R.Q l s)) (χ : Fin (s+1) → Rows B) :
    (∀ i : Site T B, SitePL (fun v => v i * response R.Q l s χ v)) ∧
      SitePL (fun v : SiteValues T B => response R.Q l s χ v ^ 2) := by
  sorry

/-- Compile the frozen forward/backward contraction on the supplied Gaussian draws [lemma:dh|delh]. -/
theorem contraction_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) :
    ∃ A : Readout H d,
      (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z = contraction φ ξ R ρ s χ i l z) ∧
      A.ket = operator (tangent H T φ ξ ρ) R.Q s χ i l := by
  have hf := (response_tests R l s (hs.optimizer l s) χ).1 i
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l _ hf
  exact ⟨A,hA,jacobian_ket φ ξ R hs ρ l _ hf A hA⟩

/-- Read the frozen tangent contraction on the original network draws [thm:MasterTheorem, eqn:KQ]. -/
theorem contraction_ae {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => contraction φ ξ R ρ s χ i l (Z n ω)) atTop
      (𝓝 (operator (tangent H T φ ξ ρ) R.Q s χ i l)) := by
  obtain ⟨A,hA,hket⟩ := contraction_readout φ ξ R hs ρ s χ i l
  rw [← hket]
  filter_upwards [A.ae Z hZ] with ω hw
  apply hw.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (Z n ω)

def output (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  logits φ ξ (trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) t z)

abbrev Coupled (H d B T : ℕ) := ((n : ℕ) → Draw H d n) × EuclideanSpace ℝ (Site T B)

/-- The logits from evolving the initialization by decay alone. -/
private def baselineReadout {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) : SiteValues T B :=
  fun i => logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2

/-- Each decayed weight is a scaled primitive coordinate. -/
private theorem measurable_baseline_weight {n : ℕ} (c : ℝ) (e : Edge H d n) :
    Measurable (fun z : Draw H d n => c * initial (AbcdParam.ntp (H+1)) z e) := by
  have hn : Measurable (fun z : Draw H d n => e.noise z) := by
    cases e with
    | input j l =>
      exact (measurable_pi_apply l.castSucc).comp ((measurable_pi_apply j).comp measurable_fst)
    | middle k j l =>
      exact (measurable_pi_apply (k,j,l)).comp measurable_snd
    | output j =>
      exact (measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply j).comp measurable_fst)
  exact (hn.const_mul _).const_mul _

/-- The forward layer recursion is measurable in the primitive coordinates. -/
private theorem measurable_baseline_preact {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (c : ℝ) (a : Fin B) (k : ℕ) (j : Fin n) :
    Measurable (fun z : Draw H d n =>
      preact φ ξ (fun e => c * initial (AbcdParam.ntp (H+1)) z e) k a j) := by
  induction k generalizing j with
  | zero =>
    simp only [preact, Ops.linear_apply, mul_one]
    exact Finset.measurable_sum _ fun l _ => (measurable_baseline_weight c (.input j l)).mul_const _
  | succ k ih =>
    by_cases hk : k < H
    · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
      exact Finset.measurable_sum _ fun l _ =>
        (measurable_baseline_weight c (.middle ⟨k,hk⟩ j l)).mul (hφ.comp (ih l))
    · simpa only [preact, dif_neg hk] using (measurable_const : Measurable fun _ : Draw H d n => (0 : ℝ))

/-- The finite decay-only path is Borel in its primitive draws. -/
private theorem measurable_baseline (T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) (n : ℕ) :
    Measurable (baselineReadout (H := H) (T := T) (n := n) φ ξ ρ) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [baselineReadout, logits, Ops.linear_apply, mul_one]
  exact Finset.measurable_sum _ fun j _ =>
    (measurable_baseline_weight (ρ ^ i.1.val) (.output j)).mul
      (hφ.comp (measurable_baseline_preact φ ξ hφ (ρ ^ i.1.val) i.2 H j))

/-- Hidden activations of the decay-only copies at the final hidden layer. -/
private def baselineFeatures {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (j : Fin n) (i : Site T B) : ℝ :=
  φ (preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) H i.2 j)

/-- The final linear design includes the decay of the readout weights. -/
private def baselineDesign {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) : Matrix (Site T B) (Fin n) ℝ :=
  Matrix.of fun i j => ρ ^ i.1.val * (n : ℝ) ^ (-(1/2 : ℝ)) * baselineFeatures φ ξ ρ z j i

/-- Products of two site coordinates are pseudo-Lipschitz. -/
private theorem site_product_pl {T : ℕ} (a b : Site T B) :
    SitePL (fun v : SiteValues T B => v a * v b) := by
  refine ⟨1, 1, fun x y => ?_⟩
  have ha : |x a - y a| ≤ ‖x - y‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x - y) a
  have hb : |x b - y b| ≤ ‖x - y‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x - y) b
  have hx : |x b| ≤ ‖x‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x b
  have hy : |y a| ≤ ‖y‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm y a
  calc
    |x a * x b - y a * y b| = |(x a - y a) * x b + y a * (x b - y b)| := by
      congr 1
      ring
    _ ≤ |x a - y a| * |x b| + |y a| * |x b - y b| := by
      simpa only [abs_mul] using abs_add_le ((x a - y a) * x b) (y a * (x b - y b))
    _ ≤ ‖x - y‖ * ‖x‖ + ‖y‖ * ‖x - y‖ := by gcongr
    _ ≤ 1 * (1 + ‖x‖ + ‖y‖) ^ 1 * ‖x - y‖ := by
      rw [one_mul, pow_one]
      nlinarith [norm_nonneg (x - y)]

/-- At the readout, the frozen physical Jacobian is the final hidden feature. -/
private theorem output_tangent_eq_feature {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (z : Draw H d n) (j : Fin n) (i : Site T B) :
    baseTangent φ ξ ρ z (.output j) i = baselineFeatures φ ξ ρ z j i := by
  simp only [baseTangent, baselineFeatures, Edge.layer, AbcdParam.ntp, AbcdParam.uniform,
    if_pos rfl, sub_self, Real.rpow_zero, one_mul, jacobian]

/-- The empirical Gram of the decay-only readout has the forward ket covariance. -/
private theorem baseline_gram_ae {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) {S : Type*} [MeasurableSpace S]
    {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      baselineDesign (T := T) φ ξ ρ (Z n ω) * (baselineDesign φ ξ ρ (Z n ω)).transpose)
      atTop (𝓝 (baseCov H T φ ξ ρ)) := by
  let l : Layer H := Fin.last (H+1)
  have hl₀ : l.val ≠ 0 := by simp [l]
  have hlH : ¬ l.val ≤ H := by simp [l]
  have hlout : l = Fin.last (H+1) := rfl
  have hcount : 2 * countExponent l = 1 := by
    rw [countExponent, if_pos (Or.inr hlout)]
    norm_num
  have hentry (a b : Site T B) : ∀ᵐ ω ∂μ, Tendsto (fun n =>
      (baselineDesign φ ξ ρ (Z n ω) * (baselineDesign φ ξ ρ (Z n ω)).transpose) a b)
      atTop (𝓝 (baseCov H T φ ξ ρ a b)) := by
    obtain ⟨A, hA⟩ := jacobian_readout φ ξ R hs ρ l _ (site_product_pl a b)
    have hk := jacobian_ket φ ξ R hs ρ l _ (site_product_pl a b) A hA
    have hk' : A.ket = second (pushActivation φ (preLaw T φ ξ ρ H)) a b := by
      rw [tangent, if_neg hl₀, if_pos hlout] at hk
      exact hk
    filter_upwards [A.ae Z hZ] with ω hw
    rw [hk'] at hw
    change Tendsto _ atTop (𝓝 (ρ ^ (a.1.val + b.1.val) *
      second (pushActivation φ (preLaw T φ ξ ρ H)) a b))
    apply (hw.const_mul (ρ ^ (a.1.val + b.1.val))).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    rw [hA n hn]
    simp only [layerSum, dif_neg hl₀, dif_neg hlH, output_tangent_eq_feature, hcount,
      Real.rpow_one, Matrix.mul_apply, Matrix.transpose_apply, baselineDesign, Matrix.of_apply, pow_add]
    have hc : ((n : ℝ) ^ (-(1/2 : ℝ))) ^ 2 = (n : ℝ)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg n)]
      norm_num [Real.rpow_neg_one]
    simp only [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hc]
    ring
  have hentries := ae_all_iff.2 (fun a : Site T B => ae_all_iff.2 (hentry a))
  filter_upwards [hentries] with ω hω
  exact tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 (hω a)

/-- The forward coordinates and a fresh last column reconstruct a primitive draw. -/
private def appendReadout {n : ℕ} (p : PrimitiveDraw H d n × Rows n) : Draw H d n :=
  (Programs.snocCol (p.1.1, p.2), p.1.2)

/-- The independent readout column has the primitive product law. -/
private theorem measurePreserving_appendReadout (H d n : ℕ) :
    MeasurePreserving (appendReadout (H := H) (d := d) (n := n))
      ((primitiveLaw H d n).prod (Programs.stdPi n)) (primitiveLaw H (d+1) n) := by
  let A := Limits.weightLaw n d
  let M := Programs.matsLaw H n
  let G := Programs.stdPi n
  have h := ((Programs.measurePreserving_snocCol n d).prod (MeasurePreserving.id M)).comp
    ((measurePreserving_prodAssoc A G M).symm.comp
      (((MeasurePreserving.id A).prod (Measure.measurePreserving_swap (μ := M) (ν := G))).comp
        (measurePreserving_prodAssoc A M G)))
  first
  | exact h
  | convert h using 1
    funext p
    obtain ⟨⟨a, m⟩, w⟩ := p
    rfl

/-- The hidden recursion reads only the forward coordinates of the draw. -/
private theorem baselineDesign_appendReadout {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (x : PrimitiveDraw H d n) (w : Rows n) :
    baselineDesign (T := T) φ ξ ρ (appendReadout (x,w)) =
      baselineDesign φ ξ ρ (appendReadout (x,0)) := by
  ext i j
  have hp (k : ℕ) (l : Fin n) :
      preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (appendReadout (x,w)) e) k i.2 l =
      preact φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (appendReadout (x,0)) e) k i.2 l := by
    induction k generalizing l with
    | zero => simp only [preact, initial, Edge.noise, appendReadout, Programs.snocCol, Fin.snoc_castSucc]
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [ih m]
      · simp only [preact, dif_neg hk]
  simp only [baselineDesign, Matrix.of_apply, baselineFeatures, hp H j]

/-- The finite logit path is linear in the independent readout column. -/
private theorem baselineReadout_appendReadout {n T : ℕ} (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (x : PrimitiveDraw H d n) (w : Rows n) :
    baselineReadout (T := T) φ ξ ρ (appendReadout (x,w)) =
      (baselineDesign φ ξ ρ (appendReadout (x,0))) *ᵥ w := by
  rw [← baselineDesign_appendReadout (T := T) φ ξ ρ x w]
  funext i
  have hscale : (AbcdParam.ntp (H+1)).a (Fin.last (H+1)) +
      (AbcdParam.ntp (H+1)).b (Fin.last (H+1)) = 1/2 := by
    norm_num [AbcdParam.ntp, AbcdParam.uniform]
  simp only [baselineReadout, logits, Ops.linear_apply, mul_one, baselineDesign,
    Matrix.mulVec, dotProduct, Matrix.of_apply, baselineFeatures, initial, Edge.layer,
    Edge.noise, appendReadout, Programs.snocCol, Fin.snoc_last, hscale]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The Gram map is measurable in the hidden features. -/
private theorem measurable_baseline_gram {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) :
    Measurable (fun z : Draw H d n =>
      baselineDesign (T := T) φ ξ ρ z * (baselineDesign φ ξ ρ z).transpose) := by
  have hD (i : Site T B) (j : Fin n) :
      Measurable (fun z : Draw H d n => baselineDesign φ ξ ρ z i j) :=
    (hφ.comp (measurable_baseline_preact φ ξ hφ (ρ ^ i.1.val) i.2 H j)).const_mul _
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun b => ?_
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.measurable_sum _ fun j _ => (hD a j).mul (hD b j)

/-- The covariance square root acts measurably on a fresh standard vector. -/
private theorem measurable_baseline_sqrt {I : Type*} [Fintype I] [DecidableEq I] :
    Measurable (fun p : Matrix I I ℝ × (I → ℝ) => CFC.sqrt p.1 *ᵥ p.2) := by
  have hs : Measurable (CFC.sqrt : Matrix I I ℝ → Matrix I I ℝ) := by
    open scoped Matrix.Norms.L2Operator in exact CFC.measurable_sqrt
  refine measurable_pi_iff.2 fun a => ?_
  simp only [Matrix.mulVec, dotProduct]
  exact Finset.measurable_sum _ fun b _ =>
    ((measurable_pi_apply b).comp ((measurable_pi_apply a).comp (hs.comp measurable_fst))).mul
      ((measurable_pi_apply b).comp measurable_snd)

/-- Integrating the finite readout over its independent Gaussian column gives the Gram-square-root law. -/
private theorem baseline_readout_law {T n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hφ : Measurable φ) (ρ : ℝ) :
    ((primitiveLaw H (d+1) n).prod (Programs.stdG (Site T B))).map
      (fun p : Draw H d n × SiteValues T B =>
        CFC.sqrt (baselineDesign φ ξ ρ p.1 * (baselineDesign φ ξ ρ p.1).transpose) *ᵥ p.2) =
      (primitiveLaw H (d+1) n).map (baselineReadout φ ξ ρ) := by
  let P := primitiveLaw H d n
  let G := Programs.stdG (Site T B)
  let W := Programs.stdPi n
  let f (p : Draw H d n × SiteValues T B) :=
    CFC.sqrt (baselineDesign φ ξ ρ p.1 * (baselineDesign φ ξ ρ p.1).transpose) *ᵥ p.2
  have hf : Measurable f := measurable_baseline_sqrt.comp
    (((measurable_baseline_gram φ ξ hφ ρ).comp measurable_fst).prodMk measurable_snd)
  let F (p : PrimitiveDraw H d n × SiteValues T B) := f (appendReadout (p.1,0), p.2)
  have hJ := measurePreserving_appendReadout H d n
  have hF : Measurable F := hf.comp
    ((hJ.measurable.comp (measurable_fst.prodMk measurable_const)).prodMk measurable_snd)
  have hsplit := hJ.prod (MeasurePreserving.id G)
  have hdrop := (measurePreserving_fst (μ := P) (ν := W)).prod (MeasurePreserving.id G)
  have hsep : (fun p : (PrimitiveDraw H d n × Rows n) × SiteValues T B => f (appendReadout p.1, p.2)) =
      F ∘ (fun p => (p.1.1, p.2)) := by
    funext p
    simp only [F, f, Function.comp_apply, baselineDesign_appendReadout (T := T) φ ξ ρ p.1.1 p.1.2]
  change ((primitiveLaw H (d+1) n).prod G).map f =
    (primitiveLaw H (d+1) n).map (baselineReadout φ ξ ρ)
  rw [← hsplit.map_eq, Measure.map_map hf hsplit.measurable]
  change ((P.prod W).prod G).map (fun p => f (appendReadout p.1, p.2)) = _
  rw [hsep, ← Measure.map_map hF hdrop.measurable, hdrop.map_eq, ← hJ.map_eq,
    Measure.map_map (measurable_baseline T φ ξ hφ ρ n) hJ.measurable]
  apply Programs.map_prod_congr P G W hF ((measurable_baseline T φ ξ hφ ρ n).comp hJ.measurable)
  intro x
  let D := baselineDesign (T := T) φ ξ ρ (appendReadout (x,0))
  have hD : (D * D.transpose).PosSemidef := Blocks.posSemidef_mul_transpose D
  simp only [Function.comp_apply, baselineReadout_appendReadout]
  exact (Blocks.map_rows_eq D (CFC.sqrt (D * D.transpose)) (CLT.sqrt_mul_transpose hD).symm).symm

/-- Conditional draws at countably many widths can use independent kernels. -/
private def readoutProductKernel {S : Type*} {X : ℕ → Type*}
    [MeasurableSpace S] [∀ n, MeasurableSpace (X n)]
    (κ : (n : ℕ) → Kernel S (X n)) [∀ n, IsMarkovKernel (κ n)] :
    Kernel S ((n : ℕ) → X n) where
  toFun x := Measure.infinitePi (fun n => κ n x)
  measurable' := by
    letI : ∀ x : S, ∀ n, IsProbabilityMeasure (κ n x) := fun _ _ => inferInstance
    apply Measure.measurable_of_measurable_coe
    refine MeasurableSpace.induction_on_inter
      (C := fun s _ => Measurable (fun x : S => Measure.infinitePi (fun n => κ n x) s))
      (s := squareCylinders fun n => {t : Set (X n) | MeasurableSet t})
      generateFrom_squareCylinders.symm
      (isPiSystem_squareCylinders (fun _ => isPiSystem_measurableSet) (fun _ => MeasurableSet.univ))
      (by simp) ?_ ?_ ?_
    · rintro _ ⟨s, t, ht, rfl⟩
      have hm (n : ℕ) : MeasurableSet (t n) := ht n (Set.mem_univ n)
      simp_rw [Measure.infinitePi_pi _ (fun n _ => hm n)]
      exact Finset.measurable_prod _ fun n _ => Kernel.measurable_coe _ (hm n)
    · intro s hm hs
      simpa [measure_compl hm (measure_ne_top _ _)] using Measurable.const_sub hs 1
    · intro f hd hm hf
      simpa [measure_iUnion hd hm] using Measurable.tsum hf

/-- Disintegrating over the logits lifts their coupling to the primitive draws. -/
private theorem lift_readout_coupling {S E : Type*} {X : ℕ → Type*}
    [MeasurableSpace S] [MeasurableSpace E] [MeasurableEq E]
    [∀ n, MeasurableSpace (X n)] [∀ n, StandardBorelSpace (X n)] [∀ n, Nonempty (X n)]
    (ν : Measure S) [IsProbabilityMeasure ν] (π : (n : ℕ) → Measure (X n))
    [∀ n, IsProbabilityMeasure (π n)]
    (Y : (n : ℕ) → X n → E) (hY : ∀ n, Measurable (Y n))
    (U : ℕ → S → E) (hU : ∀ n, Measurable (U n))
    (hLaw : ∀ n, ν.map (U n) = (π n).map (Y n)) :
    ∃ λ₀ : Measure (S × ((n : ℕ) → X n)), MeasurePreserving Prod.fst λ₀ ν ∧
      (∀ n, MeasurePreserving (fun p => p.2 n) λ₀ (π n)) ∧
      ∀ᵐ p ∂λ₀, ∀ n, Y n (p.2 n) = U n p.1 := by
  have hpair (n : ℕ) : Measurable (fun z : X n => (Y n z, z)) := (hY n).prodMk measurable_id
  let J (n : ℕ) := (π n).map (fun z => (Y n z, z))
  letI : ∀ n, IsProbabilityMeasure (J n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hpair n).aemeasurable).2 (inferInstance : IsProbabilityMeasure (π n))
  let κ (n : ℕ) : Kernel S (X n) := (J n).condKernel.comap (U n) (hU n)
  letI : ∀ n, IsMarkovKernel (κ n) := fun n => inferInstanceAs
    (IsMarkovKernel ((J n).condKernel.comap (U n) (hU n)))
  let K := readoutProductKernel κ
  letI : IsMarkovKernel K := ⟨fun s => by
    letI : ∀ n, IsProbabilityMeasure (κ n s) := fun _ => inferInstance
    change IsProbabilityMeasure (Measure.infinitePi (fun n => κ n s))
    infer_instance⟩
  let λ₀ := ν ⊗ₘ K
  have hjfst (n : ℕ) : (J n).fst = ν.map (U n) := by
    rw [Measure.fst, J, Measure.map_map measurable_fst (hpair n)]
    exact (hLaw n).symm
  have hjoint (n : ℕ) : MeasurePreserving (fun p : S × ((n : ℕ) → X n) => (U n p.1, p.2 n)) λ₀ (J n) := by
    have hm : Measurable (fun p : S × ((k : ℕ) → X k) => (U n p.1, p.2 n)) :=
      ((hU n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
    refine ⟨hm, ?_⟩
    ext s hs
    rw [Measure.map_apply hm hs, λ₀, Measure.compProd_apply (hm hs)]
    conv_rhs =>
      rw [← (J n).disintegrate (J n).condKernel, Measure.compProd_apply hs, hjfst n,
        lintegral_map (Kernel.measurable_kernel_prodMk_left (κ := (J n).condKernel) hs) (hU n)]
    refine lintegral_congr fun x => ?_
    have hx : MeasurableSet (Prod.mk (U n x) ⁻¹' s) := measurable_prodMk_left hs
    letI : ∀ k, IsProbabilityMeasure (κ k x) := fun _ => inferInstance
    change Measure.infinitePi (fun k => κ k x)
      ((fun z : (k : ℕ) → X k => z n) ⁻¹' (Prod.mk (U n x) ⁻¹' s)) =
        κ n x (Prod.mk (U n x) ⁻¹' s)
    rw [← Measure.map_apply (measurable_pi_apply n) hx, Measure.infinitePi_map_eval]
  refine ⟨λ₀, ⟨measurable_fst, Measure.fst_compProd ν K⟩, ?_, ae_all_iff.2 fun n => ?_⟩
  · intro n
    have hsnd : MeasurePreserving Prod.snd (J n) (π n) := by
      refine ⟨measurable_snd, ?_⟩
      rw [J, Measure.map_map measurable_snd (hpair n), Measure.map_id]
    exact hsnd.comp (hjoint n)
  · have hgraph : ∀ᵐ p ∂J n, Y n p.2 = p.1 := by
      apply (ae_map_iff (hpair n).aemeasurable
        (measurableSet_eq_fun ((hY n).comp measurable_snd) measurable_fst)).2
      exact ae_of_all _ fun _ => rfl
    exact (hjoint n).quasiMeasurePreserving.ae hgraph

/-- Couple the last Gaussian weight by the square root of the empirical Gram, allowing singular Grams. -/
theorem baseline_coupling (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    ∃ μ : Measure (Coupled H d B T),
      (∀ n, MeasurePreserving (fun z : Coupled H d B T => z.1 n) μ (primitiveLaw H (d+1) n)) ∧
      MeasurePreserving Prod.snd μ (multivariateGaussian 0 (baseCov H T φ ξ ρ)) ∧
      ∀ᵐ z ∂μ, Tendsto (fun n (i : Site T B) =>
        logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (z.1 n) e) i.2)
        atTop (𝓝 z.2.ofLp) := by
  let π : (n : ℕ) → Measure (Draw H d n) := primitiveLaw H (d+1)
  letI : ∀ n, IsProbabilityMeasure (π n) := fun n =>
    inferInstanceAs (IsProbabilityMeasure (primitiveLaw H (d+1) n))
  let S := ((n : ℕ) → Draw H d n) × SiteValues T B
  let γ := Programs.stdG (Site T B)
  let ν : Measure S := (Measure.infinitePi π).prod γ
  letI : IsProbabilityMeasure ν := inferInstanceAs
    (IsProbabilityMeasure ((Measure.infinitePi π).prod γ))
  let C (n : ℕ) (z : Draw H d n) : Matrix (Site T B) (Site T B) ℝ :=
    baselineDesign φ ξ ρ z * (baselineDesign φ ξ ρ z).transpose
  let U (n : ℕ) (s : S) := CFC.sqrt (C n (s.1 n)) *ᵥ s.2
  let Y (n : ℕ) := baselineReadout (H := H) (T := T) (n := n) φ ξ ρ
  have hY : ∀ n, Measurable (Y n) := measurable_baseline T φ ξ hs.diff.continuous.measurable ρ
  have hP (n : ℕ) : MeasurePreserving (fun s : S => (s.1 n, s.2)) ν ((π n).prod γ) :=
    (measurePreserving_eval_infinitePi π n).prod (MeasurePreserving.id γ)
  have hZ (n : ℕ) : MeasurePreserving (fun s : S => s.1 n) ν (π n) :=
    (measurePreserving_fst (μ := π n) (ν := γ)).comp (hP n)
  have hsample (n : ℕ) : Measurable (fun p : Draw H d n × SiteValues T B =>
      CFC.sqrt (C n p.1) *ᵥ p.2) :=
    measurable_baseline_sqrt.comp
      (((measurable_baseline_gram φ ξ hs.diff.continuous.measurable ρ).comp measurable_fst).prodMk measurable_snd)
  have hU (n : ℕ) : Measurable (U n) := (hsample n).comp (hP n).measurable
  have hLaw (n : ℕ) : ν.map (U n) = (π n).map (Y n) := by
    calc
      _ = ((π n).prod γ).map (fun p => CFC.sqrt (C n p.1) *ᵥ p.2) := by
        rw [← (hP n).map_eq, Measure.map_map (hsample n) (hP n).measurable]
      _ = _ := baseline_readout_law φ ξ hs.diff.continuous.measurable ρ
  have hgram : ∀ᵐ s ∂ν, Tendsto (fun n => C n (s.1 n)) atTop (𝓝 (baseCov H T φ ξ ρ)) :=
    baseline_gram_ae φ ξ R hs ρ (fun n s => s.1 n) hZ
  have hC (n : ℕ) (z : Draw H d n) : (C n z).PosSemidef := Blocks.posSemidef_mul_transpose _
  let K := baseCov H T φ ξ ρ
  have hK : K.PosSemidef := by
    obtain ⟨s, h⟩ := hgram.exists
    exact CLT.isClosed_posSemidef.mem_of_tendsto h (Eventually.of_forall fun n => hC n (s.1 n))
  let g (s : S) : EuclideanSpace ℝ (Site T B) :=
    Blocks.matCLM (CFC.sqrt K) (WithLp.toLp 2 s.2)
  have hg : MeasurePreserving g ν (multivariateGaussian 0 K) := by
    have ht : MeasurePreserving (WithLp.toLp 2) γ (stdGaussian (EuclideanSpace ℝ (Site T B))) :=
      ⟨by fun_prop, Blocks.stdG_map_toLp⟩
    have hm : MeasurePreserving (Blocks.matCLM (CFC.sqrt K))
        (stdGaussian (EuclideanSpace ℝ (Site T B))) (multivariateGaussian 0 K) :=
      ⟨(Blocks.matCLM (CFC.sqrt K)).continuous.measurable,
        by rw [Blocks.rows_gauss, CLT.sqrt_mul_transpose hK]⟩
    exact hm.comp (ht.comp (measurePreserving_snd (μ := Measure.infinitePi π) (ν := γ)))
  have hlim : ∀ᵐ s ∂ν, Tendsto (fun n => U n s) atTop (𝓝 (g s).ofLp) := by
    filter_upwards [hgram] with s h
    have hc : Tendsto (fun n => C n (s.1 n)) atTop (𝓝[{A | A.PosSemidef}] K) :=
      tendsto_nhdsWithin_iff.2 ⟨h, Eventually.of_forall fun n => hC n (s.1 n)⟩
    have hm : Continuous (fun A : Matrix (Site T B) (Site T B) ℝ => A *ᵥ s.2) := by fun_prop
    exact (hm.tendsto _).comp ((CLT.continuousOn_sqrt_matrix K hK).tendsto.comp hc)
  obtain ⟨λ₀, hfst, hdraw, hpath⟩ := lift_readout_coupling ν π Y hY U hU hLaw
  let f (p : S × ((n : ℕ) → Draw H d n)) : Coupled H d B T := (p.2, g p.1)
  have hf : Measurable f := measurable_snd.prodMk (hg.measurable.comp measurable_fst)
  refine ⟨λ₀.map f, fun n => ?_, ?_, ?_⟩
  · have hm : Measurable (fun z : Coupled H d B T => z.1 n) :=
      (measurable_pi_apply n).comp measurable_fst
    exact ⟨hm, (Measure.map_map hm hf).trans (hdraw n).map_eq⟩
  · exact ⟨measurable_snd, (Measure.map_map measurable_snd hf).trans (hg.comp hfst).map_eq⟩
  · have hm : MeasurableSet {z : Coupled H d B T |
        Tendsto (fun n => Y n (z.1 n)) atTop (𝓝 z.2.ofLp)} :=
      measurableSet_tendsto_fun (fun n => (hY n).comp ((measurable_pi_apply n).comp measurable_fst))
        ((show Measurable (WithLp.ofLp : EuclideanSpace ℝ (Site T B) → SiteValues T B) by fun_prop).comp
          measurable_snd)
    apply (ae_map_iff hf.aemeasurable hm).2
    filter_upwards [hfst.quasiMeasurePreserving.ae hlim, hpath] with p hp heq
    exact hp.congr' (Eventually.of_forall fun n => (heq n).symm)

/-- Transport a pathwise limit through its two marginals [TP4b:843–856]. -/
theorem law_of_coupled_paths {I E : Type} [Fintype I] [DecidableEq I]
    [MetricSpace E] [SecondCountableTopology E] [MeasurableSpace E] [BorelSpace E]
    (K : Matrix I I ℝ) {S : Type} [MeasurableSpace S] (μ : Measure S)
    (Z : (n : ℕ) → S → Draw H d n) (g : S → EuclideanSpace ℝ I)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (hg : MeasurePreserving g μ (multivariateGaussian 0 K))
    (Y : (n : ℕ) → Draw H d n → E) (F : EuclideanSpace ℝ I → E)
    (hY : ∀ n, Measurable (Y n)) (hF : Measurable F)
    (ha : ∀ᵐ ω ∂μ, Tendsto (fun n => Y n (Z n ω)) atTop (𝓝 (F (g ω)))) :
    TendstoInDistribution Y atTop F (primitiveLaw H (d+1)) (multivariateGaussian 0 K) := by
  letI : IsProbabilityMeasure μ := ⟨calc
    μ Set.univ = (μ.map g) Set.univ := by
      rw [Measure.map_apply hg.measurable MeasurableSet.univ, Set.preimage_univ]
    _ = 1 := by rw [hg.map_eq, measure_univ]⟩
  have hYZ (n : ℕ) : Measurable (Y n ∘ Z n) := (hY n).comp (hZ n).measurable
  have hFg : Measurable (F ∘ g) := hF.comp hg.measurable
  have hc : TendstoInDistribution (fun n => Y n ∘ Z n) atTop (F ∘ g) (fun _ => μ) μ :=
    tendstoInDistribution_of_ae_tendsto (fun n => (hYZ n).aemeasurable) hFg.aemeasurable ha
  apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (hY n).aemeasurable) hF.aemeasurable).2
  intro f
  have hYn (n : ℕ) :
      (∫ z, f (Y n z) ∂primitiveLaw H (d+1) n) = ∫ ω, f (Y n (Z n ω)) ∂μ := by
    rw [← (hZ n).map_eq]
    exact integral_map (hZ n).measurable.aemeasurable
      (f.continuous.measurable.comp (hY n)).aestronglyMeasurable
  have hFn :
      (∫ z, f (F z) ∂multivariateGaussian 0 K) = ∫ ω, f (F (g ω)) ∂μ := by
    rw [← hg.map_eq]
    exact integral_map hg.measurable.aemeasurable
      (f.continuous.measurable.comp hF).aestronglyMeasurable
  simp_rw [hYn, hFn]
  exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (hYZ n).aemeasurable) hFg.aemeasurable).1 hc f

/-- Joint GP of the untrained, decayed copies, with their shared readout [TP4b:843–856,2369–2399]. -/
theorem baseline_gp (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    TendstoInDistribution (fun n (z : Draw H d n) (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2)
      atTop WithLp.ofLp (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  obtain ⟨μ, hZ, hg, ha⟩ := baseline_coupling H T φ ξ R hs ρ
  exact law_of_coupled_paths _ μ _ _ hZ hg _ _
    (measurable_baseline T φ ξ hs.diff.continuous.measurable ρ) (by fun_prop) ha

/-- Taylor transport of the frozen contractions through the finite error history [eq:Zzt, lemma:dh|delh]. -/
theorem transport_of_contractions (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    (∀ s < T, ∀ (χ : Fin (s+1) → Rows B) (a : Fin B) (l : Layer H), ∀ᵐ ω ∂μ,
      Tendsto (fun n => contraction φ ξ R 1 s χ ((0 : Fin 1),a) l (Z n ω)) atTop
        (𝓝 (operator (tangent H 0 φ ξ 1) R.Q s χ (0,a) l))) →
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) := by
  sorry

/-- Given-space NT trajectories after coupling the initial Gaussian logits [thm:memorylessNTK, TP4b:867–891]. -/
theorem nt_transport (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) :=
  transport_of_contractions φ ξ R hs Z hZ f₀ hf T
    (fun s _ χ a l => contraction_ae φ ξ R hs 1 s χ ((0 : Fin 1),a) l Z hZ)

/-- Finite compositions and integrals in the NT trajectory are Borel [assm:MLPsmooth]. -/
theorem nt_measurable (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site 0 B) =>
      trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T) := by
  sorry

/-- The joint NT trajectory is driven by one Gaussian logit and the history-valued operator [TP4b:867–891]. -/
theorem nt_memoryful (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H 0 φ ξ R hs 1
  obtain ⟨hm,hF⟩ := nt_measurable φ ξ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  apply nt_transport φ ξ R hs _ hZ
  filter_upwards [hbase] with z hz
  apply tendsto_pi_nhds.2
  intro a
  simpa [output, trained, history] using (tendsto_pi_nhds.1 hz (0,a))

/-- A single stationary update function acts on the current error signal [thm:memorylessNTK]. -/
theorem nt_memoryless (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (η : ℝ) (Q : ℝ → ℝ)
    (ε : ℕ → Rows B → Rows B)
    (hs : Smooth φ (⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩ : Routine H B)) (T : ℕ) :
    let R : Routine H B := ⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) :=
  nt_memoryful φ ξ _ hs T

end NT
end TensorEngine.TP4bLimits
