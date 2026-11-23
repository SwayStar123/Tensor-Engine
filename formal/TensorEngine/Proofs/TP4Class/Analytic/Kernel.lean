import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.NoRank.Initial.Encoding
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Training.Law
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GramPositive
import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Programs.Plumbing
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Soundness.RatesBasic
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.MeasureTheory.Measure.Prokhorov
import Mathlib.MeasureTheory.Constructions.BorelSpace.Real
import Mathlib.Topology.Metrizable.Urysohn
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter Matrix MeasureTheory ProbabilityTheory Programs
open scoped BigOperators MatrixOrder Topology ENNReal

abbrev Kernel (d : ℕ) := Input d → Input d → ℝ
variable {k d : ℕ}

def PositiveKernel (K : Kernel d) : Prop :=
  (∀ ξ ζ, K ξ ζ = K ζ ξ) ∧ ∀ m (xs : Fin m → Input d) (v : Fin m → ℝ),
    0 ≤ ∑ i, ∑ j, v i * K (xs i) (xs j) * v j

/-- Two-point Gaussian expectation, including singular covariances [MP:654–663]. -/
def gaussianPair (K : Kernel d) (g : ℝ → ℝ) : Kernel d := fun ξ ζ =>
  let a := Real.sqrt (K ξ ξ)
  let b := K ξ ζ / a
  ∫ z : Fin 2 → ℝ, g (a * z 0) * g (b * z 0 + Real.sqrt (K ζ ζ - b ^ 2) * z 1)
    ∂stdPi 2

def featureCov (φ : ℝ → ℝ) : ℕ → Kernel d
  | 0 => Training.gram
  | j + 1 => gaussianPair (featureCov φ j) φ

/-- The layer contribution Σᵐᴸ in thm:kerneldynamics, including the slope at the updated layer [MP:654–663]. -/
def bodyKernel (N : Network k d) (l : Layer k) : Kernel d := fun ξ ζ =>
  featureCov N.act l.val ξ ζ *
    ∏ j : Layer k, if l ≤ j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ζ else 1

/-- The surviving readout and hidden tangent blocks in thm:kerneldynamics [MP:725–736]. -/
def tangentKernel (N : Network k d) : Kernel d := fun ξ ζ =>
  (if N.param.stepCost (Fin.last _) = 1 then featureCov N.act (k + 1) ξ ζ else 0) +
    ∑ l : Layer k, if N.param.initCost (Fin.last _) + N.param.layerR l = 1 then bodyKernel N l ξ ζ else 0

def kernelPath (K : Kernel d) (u : Routine d) (g : Input d → ℝ) : ℕ → Input d → ℝ
  | 0 => g
  | t + 1 => fun ξ => kernelPath K u g t ξ -
      u.η * K ξ (u.sample t) * deriv (u.loss t) (kernelPath K u g t (u.sample t))

/-- Joint laws on every finite input panel and finite time horizon [MP:133–141]. -/
def PanelDynamics (N : Network k d) (K : Kernel d) (law : ProbabilityMeasure (Input d → ℝ)) : Prop :=
  ∀ (u : Routine d) (T m : ℕ) (xs : Fin m → Input d),
      TendstoInDistribution
        (fun n (z : Draw k d n) (t : Fin (T + 1)) (i : Fin m) => logits N u t.val (xs i) n z)
        atTop (fun g (t : Fin (T + 1)) (i : Fin m) => kernelPath K u g t.val (xs i))
        (drawLaw k d) law

def KernelDynamics (N : Network k d) (K : Kernel d) : Prop :=
  ∃ law, PanelDynamics N K law

def KernelRegime (N : Network k d) : Prop := ∃ K, PositiveKernel K ∧ KernelDynamics N K

/-- One-step errors vanish in probability, including at the GP boundary [MP:384–409, 725–765]. -/
structure KernelResidual (N : Network k d) (K : Kernel d) : Prop where
  measurable : ∀ (u : Routine d) t ξ n, AEMeasurable (logits N u t ξ n) (drawLaw k d n)
  error : ∀ (u : Routine d) t ξ (ε : ℝ), 0 < ε → Tendsto (fun n => drawLaw k d n
    {z | ε ≤ |logits N u (t+1) ξ n z - logits N u t ξ n z +
      u.η * K ξ (u.sample t) * deriv (u.loss t) (logits N u t (u.sample t) n z)|}) atTop (𝓝 0)

/-- The LR-weighted Gram of prediction gradients at initialization [MP:654–675, 725–736]. -/
def finiteTangent (N : Network k d) (ξ ζ : Input d) : Statistic k d := fun n z =>
  let w := initWeights N.param z
  let v := fun l => ∑ i, w.back N.act ξ l i * w.back N.act ζ l i
  let inputGram := fun (l : Layer k) => Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ) (fun j =>
    ∑ i, w.x N.act ξ j.castSucc i * w.x N.act ζ j.castSucc i) l
  widthScale n (N.param.stepCost (Fin.last _)) * (∑ i, w.x N.act ξ (Fin.last k) i * w.x N.act ζ (Fin.last k) i) +
    ∑ l : Layer k, widthScale n (N.param.stepCost l.castSucc) * v l * inputGram l

def predictionGradient (N : Network k d) (u : Routine d) (t : ℕ) : Statistic k d :=
  fun n z => deriv (u.loss t) (logits N u t (u.sample t) n z)

def InitialLaw (N : Network k d) (law : ProbabilityMeasure (Input d → ℝ)) : Prop :=
  ∀ m (xs : Fin m → Input d), TendstoInDistribution
    (fun n (z : Draw k d n) i => initialLogit N (xs i) n z) atTop
    (fun (g : Input d → ℝ) i => g (xs i)) (drawLaw k d) law

def GaussianInitialization (N : Network k d) (law : ProbabilityMeasure (Input d → ℝ)) : Prop :=
  ∀ m (xs : Fin m → Input d) (v : Fin m → ℝ),
    (law : Measure (Input d → ℝ)).map (fun g => ∑ i, v i * g (xs i)) = gaussianReal 0
      (if N.param.initCost (Fin.last _) = 1/2 then
        (∑ i, ∑ j, v i * featureCov N.act (k + 1) (xs i) (xs j) * v j).toNNReal else 0)

variable (N : Network k d)

/-- Positivity can be tested on the covariance matrix of each panel. -/
private lemma positiveKernel_iff_matrix (K : Kernel d) :
    PositiveKernel K ↔ ∀ m (xs : Fin m → Input d),
      (Matrix.of fun i j => K (xs i) (xs j)).PosSemidef := by
  constructor
  · intro h m xs
    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
    · apply Matrix.isHermitian_iff_isSymm.mpr
      ext i j
      exact h.1 (xs j) (xs i)
    · intro v
      simpa only [star_trivial, dotProduct, Matrix.mulVec, Matrix.of_apply,
        Finset.mul_sum, mul_assoc] using h.2 m xs v
  · intro h
    refine ⟨fun ξ ζ => ?_, fun m xs v => ?_⟩
    · have hs := Matrix.isHermitian_iff_isSymm.mp (h 2 ![ξ, ζ]).isHermitian
      exact congrArg (fun A : Matrix (Fin 2) (Fin 2) ℝ => A 1 0) hs
    · simpa only [star_trivial, dotProduct, Matrix.mulVec, Matrix.of_apply,
        Finset.mul_sum, mul_assoc] using (h m xs).dotProduct_mulVec_nonneg v

/-- The input Gram uses the same fan-in normalization as the forward pass. -/
private lemma positive_input_gram (d : ℕ) : PositiveKernel (Training.gram (d := d)) := by
  constructor
  · intro ξ ζ
    unfold Training.gram
    congr 1
    exact Finset.sum_congr rfl fun a _ => mul_comm (ξ a) (ζ a)
  · intro m xs v
    calc
      0 ≤ (∑ a : Fin d, (∑ i, v i * xs i a) ^ 2) / (d : ℝ) :=
        div_nonneg (Finset.sum_nonneg fun a _ => sq_nonneg (∑ i, v i * xs i a)) (Nat.cast_nonneg d)
      _ = _ := by
        simp only [Training.gram, pow_two, div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro j _
        apply Finset.sum_congr rfl
        intro a _
        ring

/-- A two-row marginal has the triangular factor used in the definition, even at rank loss. -/
private lemma gaussianPair_panel_entry {K : Kernel d} (hK : PositiveKernel K)
    {m : ℕ} (xs : Fin m → Input d) (A : Matrix (Fin m) (Fin m) ℝ)
    (hA : A * A.transpose = Matrix.of fun i j => K (xs i) (xs j))
    {g : ℝ → ℝ} (hg : Measurable g) (i j : Fin m) :
    gaussianPair K g (xs i) (xs j) =
      ∫ z, g ((A *ᵥ z) i) * g ((A *ᵥ z) j) ∂stdPi m := by
  have hGram (p q : Fin m) : (∑ a, A p a * A q a) = K (xs p) (xs q) := by
    simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply] using
      congrArg (fun M : Matrix (Fin m) (Fin m) ℝ => M p q) hA
  have hd (p : Fin m) : 0 ≤ K (xs p) (xs p) := by
    rw [← hGram p p]
    exact Finset.sum_nonneg fun a _ => mul_self_nonneg (A p a)
  let u := Real.sqrt (K (xs i) (xs i))
  let v := K (xs i) (xs j) / u
  let w := Real.sqrt (K (xs j) (xs j) - v ^ 2)
  have huu : u * u = K (xs i) (xs i) := Real.mul_self_sqrt (hd i)
  have hcs : K (xs i) (xs j) ^ 2 ≤ K (xs i) (xs i) * K (xs j) (xs j) := by
    simpa only [pow_two, hGram i i, hGram i j, hGram j j] using
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A i) (A j)
  have huv : u * v = K (xs i) (xs j) := by
    by_cases hu : u = 0
    · have hz : K (xs i) (xs i) = 0 := by rw [← huu, hu, zero_mul]
      rw [hz, zero_mul] at hcs
      have hzero : K (xs i) (xs j) ^ 2 = 0 := le_antisymm hcs (sq_nonneg _)
      rw [pow_two, mul_eq_zero] at hzero
      rw [hu, zero_mul, hzero.elim id id]
    · dsimp only [v]
      field_simp [hu] <;> ring
  have hw : 0 ≤ K (xs j) (xs j) - v ^ 2 := by
    by_cases hu : u = 0
    · simpa [v, hu] using hd j
    · rw [← huv, mul_pow, pow_two u, huu] at hcs
      have hpos : 0 < K (xs i) (xs i) := by
        rw [← huu, ← pow_two]
        exact sq_pos_of_ne_zero hu
      exact sub_nonneg.mpr (le_of_mul_le_mul_left hcs hpos)
  have hww : w * w = K (xs j) (xs j) - v ^ 2 := Real.mul_self_sqrt hw
  let L : Matrix (Fin 2) (Fin m) ℝ := fun p a => A (![i, j] p) a
  let B : Matrix (Fin 2) (Fin 2) ℝ := ![![u, 0], ![v, w]]
  have hLB : L * L.transpose = B * B.transpose := by
    ext a b
    fin_cases a <;> fin_cases b <;>
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]
    · change (∑ q, A i q * A i q) = u * u + 0 * 0
      rw [hGram, huu, mul_zero, add_zero]
    · change (∑ q, A i q * A j q) = u * v + 0 * w
      rw [hGram, huv, zero_mul, add_zero]
    · change (∑ q, A j q * A i q) = v * u + w * 0
      rw [hGram, mul_comm v u, huv, mul_zero, add_zero, hK.1 (xs j) (xs i)]
    · change (∑ q, A j q * A j q) = v * v + w * w
      rw [hGram, hww, pow_two]
      ring
  let F : (Fin 2 → ℝ) → ℝ := fun z => g (z 0) * g (z 1)
  have hF : Measurable F := (hg.comp (measurable_pi_apply 0)).mul (hg.comp (measurable_pi_apply 1))
  calc
    _ = ∫ z, F (B *ᵥ z) ∂stdPi 2 := by
      apply integral_congr_ae (ae_of_all _ fun z => ?_)
      simp only [F, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      change g (u * z 0) * g (v * z 0 + w * z 1) =
        g (u * z 0 + 0 * z 1) * g (v * z 0 + w * z 1)
      rw [zero_mul, add_zero]
    _ = ∫ z, F (L *ᵥ z) ∂stdPi m := by
      rw [← integral_map (Blocks.measurable_mulVec B).aemeasurable hF.aestronglyMeasurable,
        ← integral_map (Blocks.measurable_mulVec L).aemeasurable hF.aestronglyMeasurable]
      have he : (stdPi m).map (fun z => L *ᵥ z) = (stdPi 2).map (fun z => B *ᵥ z) :=
        Blocks.map_rows_eq L B hLB
      rw [he]
    _ = _ := rfl

/-- Gaussian features preserve positivity through their joint second moments. -/
private lemma positive_gaussianPair {K : Kernel d} (hK : PositiveKernel K)
    {g : ℝ → ℝ} {C : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz (fun z : Fin 1 → ℝ => g (z 0)) C p) :
    PositiveKernel (gaussianPair K g) := by
  have hgmeas : Measurable g := by
    have hc : Continuous (fun x : ℝ => fun _ : Fin 1 => x) := continuous_pi fun _ => continuous_id
    exact (hg.continuous.comp hc).measurable
  have hpanel (m : ℕ) (xs : Fin m → Input d) :
      ∃ A : Matrix (Fin m) (Fin m) ℝ, ∀ i j,
        gaussianPair K g (xs i) (xs j) =
          ∫ z, g ((A *ᵥ z) i) * g ((A *ᵥ z) j) ∂stdPi m := by
    let M : Matrix (Fin m) (Fin m) ℝ := Matrix.of fun i j => K (xs i) (xs j)
    have hM : M.PosSemidef := (positiveKernel_iff_matrix K).1 hK m xs
    let A := CFC.sqrt M
    have hAt : A.transpose = A :=
      Matrix.isHermitian_iff_isSymm.mp (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg M)).isHermitian
    have hA : A * A.transpose = M := by
      rw [hAt, ← pow_two]
      exact CFC.sq_sqrt M hM.nonneg
    exact ⟨A, gaussianPair_panel_entry hK xs A hA hgmeas⟩
  constructor
  · intro ξ ζ
    obtain ⟨A, hA⟩ := hpanel 2 ![ξ, ζ]
    calc
      gaussianPair K g ξ ζ = ∫ z, g ((A *ᵥ z) 0) * g ((A *ᵥ z) 1) ∂stdPi 2 := hA 0 1
      _ = ∫ z, g ((A *ᵥ z) 1) * g ((A *ᵥ z) 0) ∂stdPi 2 :=
        integral_congr_ae (ae_of_all _ fun z => mul_comm _ _)
      _ = gaussianPair K g ζ ξ := (hA 1 0).symm
  · intro m xs v
    obtain ⟨A, hA⟩ := hpanel m xs
    let f (i : Fin m) (z : Fin m → ℝ) := g ((A *ᵥ z) i)
    have hcoord (i : Fin m) :
        Limits.PseudoLipschitz (fun z : Fin m → ℝ => g (z i)) |C| p := by
      intro z z'
      have hnorm (z : Fin m → ℝ) : ‖fun _ : Fin 1 => z i‖ ≤ ‖z‖ :=
        (pi_norm_const_le _).trans (norm_le_pi_norm z i)
      calc
        _ ≤ |C| * (1 + ‖fun _ : Fin 1 => z i‖ + ‖fun _ : Fin 1 => z' i‖) ^ p *
            ‖(fun _ : Fin 1 => z i) - (fun _ : Fin 1 => z' i)‖ :=
          hg.abs_const (fun _ => z i) (fun _ => z' i)
        _ ≤ _ := by
          have hdiff : ‖(fun _ : Fin 1 => z i) - (fun _ : Fin 1 => z' i)‖ ≤ ‖z - z'‖ :=
            hnorm (z - z')
          gcongr <;> first | exact hnorm z | exact hnorm z' | exact hdiff
    have hf (i : Fin m) := Programs.PseudoLipschitz.comp_mv (hcoord i) A
    have hint (i j : Fin m) :
        Integrable (fun z => (v i * f i z) * (v j * f j z)) (stdPi m) := by
      have h := Limits.integrable_pi_gaussian
        (Programs.PseudoLipschitz.mul' (hf i) (hf j)) (fun _ => 1)
      have h' : Integrable (fun z => f i z * f j z) (stdPi m) := h
      have he : (fun z => (v i * f i z) * (v j * f j z)) =
          fun z => (v i * v j) * (f i z * f j z) := by
        funext z
        ring
      rw [he]
      exact h'.const_mul (v i * v j)
    have hexpand (z : Fin m → ℝ) :
        (∑ i, v i * f i z) ^ 2 = ∑ i, ∑ j, (v i * f i z) * (v j * f j z) := by
      rw [pow_two, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]
    calc
      0 ≤ ∫ z, (∑ i, v i * f i z) ^ 2 ∂stdPi m := integral_nonneg fun z => sq_nonneg _
      _ = _ := by
        simp_rw [hexpand]
        rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => hint i j)]
        apply Finset.sum_congr rfl
        intro i _
        rw [integral_finsetSum _ (fun j _ => hint i j)]
        apply Finset.sum_congr rfl
        intro j _
        rw [hA i j, ← integral_const_mul, ← integral_mul_const]
        apply integral_congr_ae (ae_of_all _ fun z => ?_)
        change (v i * f i z) * (v j * f j z) = (v i * (f i z * f j z)) * v j
        ring

/-- Pointwise multiplication is the Schur product on every panel. -/
private lemma positive_mul {K L : Kernel d} (hK : PositiveKernel K) (hL : PositiveKernel L) :
    PositiveKernel (fun ξ ζ => K ξ ζ * L ξ ζ) :=
  (positiveKernel_iff_matrix _).2 fun m xs =>
    ((positiveKernel_iff_matrix K).1 hK m xs).hadamard ((positiveKernel_iff_matrix L).1 hL m xs)

/-- Each surviving block is a product of positive covariance kernels [MP:654–663, 733–736]. -/
theorem tangent_positive (hφ : Smooth N.act) : PositiveKernel (tangentKernel N) := by
  classical
  obtain ⟨C, p, hφpl⟩ := hφ.2 N.act (by simp)
  obtain ⟨D, q, hderiv⟩ := hφ.2 (deriv N.act) (by simp)
  have hcov (l : ℕ) : PositiveKernel (featureCov (d := d) N.act l) := by
    induction l with
    | zero => exact positive_input_gram d
    | succ l ih => exact positive_gaussianPair ih hφpl
  have hOne : PositiveKernel (fun (_ _ : Input d) => 1) := by
    refine ⟨fun _ _ => rfl, fun _ _ v => ?_⟩
    simp only [mul_one, ← Finset.mul_sum, ← Finset.sum_mul]
    exact mul_self_nonneg _
  have hZero : PositiveKernel (fun (_ _ : Input d) => 0) := by simp [PositiveKernel]
  have hBody (l : Layer k) : PositiveKernel (bodyKernel N l) := by
    let slope (j : Layer k) : Kernel d := fun ξ ζ =>
      if l ≤ j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ζ else 1
    have hslope (j : Layer k) : PositiveKernel (slope j) := by
      by_cases hj : l ≤ j
      · simpa only [slope, if_pos hj] using positive_gaussianPair (hcov j.val) hderiv
      · simpa only [slope, if_neg hj] using hOne
    have hprod (s : Finset (Layer k)) :
        PositiveKernel (fun ξ ζ => ∏ j ∈ s, slope j ξ ζ) := by
      induction s using Finset.induction_on with
      | empty => simpa only [Finset.prod_empty] using hOne
      | insert j s hj ih =>
        simpa only [Finset.prod_insert hj] using positive_mul (hslope j) ih
    exact positive_mul (hcov l.val) (hprod Finset.univ)
  let O : Kernel d := fun ξ ζ =>
    if N.param.stepCost (Fin.last _) = 1 then featureCov N.act (k + 1) ξ ζ else 0
  have hO : PositiveKernel O := by
    by_cases ho : N.param.stepCost (Fin.last _) = 1
    · simpa only [O, if_pos ho] using hcov (k + 1)
    · simpa only [O, if_neg ho] using hZero
  let H (l : Layer k) : Kernel d := fun ξ ζ =>
    if N.param.initCost (Fin.last _) + N.param.layerR l = 1 then bodyKernel N l ξ ζ else 0
  have hH (l : Layer k) : PositiveKernel (H l) := by
    by_cases hl : N.param.initCost (Fin.last _) + N.param.layerR l = 1
    · simpa only [H, if_pos hl] using hBody l
    · simpa only [H, if_neg hl] using hZero
  apply (positiveKernel_iff_matrix _).2
  intro m xs
  have hsum := Matrix.posSemidef_sum Finset.univ
    (fun (l : Layer k) _ => (positiveKernel_iff_matrix (H l)).1 (hH l) m xs)
  convert ((positiveKernel_iff_matrix O).1 hO m xs).add hsum using 1
  ext i j
  simp only [tangentKernel, Matrix.of_apply, Matrix.add_apply, Matrix.sum_apply, O, H]

/-- Pullback along a width projection preserves the finite-width law. -/
private lemma width_map {E : Type*} [MeasurableSpace E] (n : ℕ) (X : Draw k d n → E)
    (hX : AEMeasurable X (drawLaw k d n)) :
    (widthLaw k d).map (fun z => X (z n)) = (drawLaw k d n).map X := by
  have hp : MeasurePreserving (fun z : Samples k d => z n) (widthLaw k d) (drawLaw k d n) :=
    measurePreserving_eval_infinitePi (drawLaw k d) n
  have hX' : AEMeasurable X ((widthLaw k d).map fun z => z n) := hp.map_eq.symm ▸ hX
  change (widthLaw k d).map (X ∘ fun z => z n) = _
  rw [← hX'.map_map_of_aemeasurable hp.measurable.aemeasurable, hp.map_eq]

/-- Euler's kernel recursion transfers a joint initialization law by continuous mapping [MP:133–141]. -/
theorem dynamics_of_residual {K : Kernel d} {law : ProbabilityMeasure (Input d → ℝ)}
    (hi : InitialLaw N law) (hr : KernelResidual N K) :
    PanelDynamics N K law := by
  classical
  intro u T m xs
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let P := Fin (m + T) → ℝ
  let E := Fin T → P
  let panel := Fin.append xs (fun s : Fin T => u.sample s.val)
  let train (s : ℕ) (hs : s < T) : Fin (m + T) := Fin.natAdd m ⟨s, hs⟩
  have htrain (s : ℕ) (hs : s < T) : panel (train s hs) = u.sample s := by
    exact Fin.append_right _ _ _
  let R (n : ℕ) (z : Draw k d n) : E := fun s i =>
    logits N u (s.val + 1) (panel i) n z - logits N u s.val (panel i) n z +
      u.η * K (panel i) (u.sample s.val) *
        deriv (u.loss s.val) (logits N u s.val (u.sample s.val) n z)
  have hR (n : ℕ) (s : Fin T) (i : Fin (m + T)) :
      AEMeasurable (fun z => R n z s i) (drawLaw k d n) :=
    ((hr.measurable u (s.val + 1) (panel i) n).sub (hr.measurable u s.val (panel i) n)).add
      (aemeasurable_const.mul ((u.continuousGrad s.val).measurable.comp_aemeasurable
        (hr.measurable u s.val (u.sample s.val) n)))
  have hp (n : ℕ) :
      MeasurePreserving (fun z : Samples k d => z n) (widthLaw k d) (drawLaw k d n) :=
    measurePreserving_eval_infinitePi (drawLaw k d) n
  have hR' : TendstoInMeasure (widthLaw k d) (fun n (z : Samples k d) => R n (z n))
      atTop (fun _ => (0 : E)) := by
    rw [tendstoInMeasure_iff_norm]
    intro ε hε
    let bad (n : ℕ) (p : Fin T × Fin (m + T)) : Set (Samples k d) :=
      {z | ε ≤ |R n (z n) p.1 p.2|}
    have hbad (p : Fin T × Fin (m + T)) :
        Tendsto (fun n => widthLaw k d (bad n p)) atTop (𝓝 0) := by
      have he (n : ℕ) : widthLaw k d (bad n p) =
          drawLaw k d n {z | ε ≤ |R n z p.1 p.2|} := by
        let B : Set ℝ := {r | ε ≤ |r|}
        have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
        calc
          _ = (widthLaw k d).map (fun z => R n (z n) p.1 p.2) B :=
            (Measure.map_apply_of_aemeasurable
              ((hR n p.1 p.2).comp_quasiMeasurePreserving (hp n).quasiMeasurePreserving) hB).symm
          _ = _ := by
            rw [width_map n _ (hR n p.1 p.2), Measure.map_apply_of_aemeasurable (hR n p.1 p.2) hB]
            rfl
      simpa only [he] using hr.error u p.1.val (panel p.2) ε hε
    have hsum : Tendsto (fun n => ∑ p, widthLaw k d (bad n p)) atTop (𝓝 0) := by
      simpa only [Finset.sum_const_zero] using
        tendsto_finsetSum Finset.univ (fun p _ => hbad p)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum
      (fun _ => zero_le) (fun n => ?_)
    calc
      _ ≤ widthLaw k d (⋃ p, bad n p) := measure_mono fun z hz => by
        by_contra hn
        have hsmall (s : Fin T) (i : Fin (m + T)) : |R n (z n) s i| < ε :=
          lt_of_not_ge fun h => hn (Set.mem_iUnion.mpr ⟨(s, i), h⟩)
        have hnrm : ‖R n (z n)‖ < ε :=
          (pi_norm_lt_iff hε).2 fun s => (pi_norm_lt_iff hε).2 fun i => by
            simpa only [Real.norm_eq_abs] using hsmall s i
        exact (not_le_of_gt hnrm) (by simpa only [Set.mem_setOf_eq, sub_zero] using hz)
      _ ≤ _ := measure_iUnion_fintype_le _ _
  let path (a : P × E) : ℕ → P := fun s =>
    Nat.rec a.1 (fun t prev i => if ht : t < T then
      prev i - u.η * K (panel i) (u.sample t) * deriv (u.loss t) (prev (train t ht)) +
        a.2 ⟨t, ht⟩ i else prev i) s
  have hc (s : ℕ) : Continuous (fun a => path a s) := by
    induction s with
    | zero => exact continuous_fst
    | succ s ih =>
      apply continuous_pi
      intro i
      change Continuous (fun a : P × E => if hs : s < T then
        path a s i - u.η * K (panel i) (u.sample s) *
          deriv (u.loss s) (path a s (train s hs)) + a.2 ⟨s, hs⟩ i else path a s i)
      by_cases hs : s < T
      · simp only [dif_pos hs]
        exact (((continuous_apply i).comp ih).sub (continuous_const.mul
          ((u.continuousGrad s).comp ((continuous_apply (train s hs)).comp ih)))).add
          ((continuous_apply i).comp ((continuous_apply (⟨s, hs⟩ : Fin T)).comp continuous_snd))
      · simp only [dif_neg hs]
        exact (continuous_apply i).comp ih
  let output (a : P × E) (s : Fin (T + 1)) (i : Fin m) := path a s.val (i.castAdd T)
  have hout : Continuous output :=
    continuous_pi fun s => continuous_pi fun i => (continuous_apply (i.castAdd T)).comp (hc s.val)
  have hinit := hi (m + T) panel
  have hX : TendstoInDistribution
      (fun n (z : Samples k d) i => initialLogit N (panel i) n (z n))
      atTop (fun (g : Input d → ℝ) i => g (panel i)) (fun _ => widthLaw k d) law := by
    refine ⟨fun n => (hinit.forall_aemeasurable n).comp_quasiMeasurePreserving
      (hp n).quasiMeasurePreserving, hinit.aemeasurable_limit, ?_⟩
    refine Tendsto.congr (fun n => ?_) hinit.tendsto
    exact Subtype.ext (width_map n _ (hinit.forall_aemeasurable n)).symm
  have hd := hX.continuous_comp_prodMk_of_tendstoInMeasure_const hout hR'
    (fun n => AEMeasurable.of_eval fun s => AEMeasurable.of_eval fun i =>
      (hR n s i).comp_quasiMeasurePreserving (hp n).quasiMeasurePreserving)
  have hfinite (n : ℕ) (z : Samples k d) (s : ℕ) (hs : s ≤ T) :
      path ((fun j => initialLogit N (panel j) n (z n)), R n (z n)) s =
        fun i => logits N u s (panel i) n (z n) := by
    let a : P × E := ((fun j => initialLogit N (panel j) n (z n)), R n (z n))
    change path a s = _
    induction s with
    | zero => rfl
    | succ s ih =>
      have hlt : s < T := hs
      funext i
      change (if ht : s < T then
        path a s i - u.η * K (panel i) (u.sample s) *
          deriv (u.loss s) (path a s (train s ht)) + R n (z n) ⟨s, ht⟩ i else path a s i) = _
      rw [dif_pos hlt, ih hlt.le]
      beta_reduce
      rw [htrain]
      dsimp only [R]
      ring
  have hlimit (g : Input d → ℝ) (s : ℕ) (hs : s ≤ T) :
      path ((fun j => g (panel j)), 0) s = fun i => kernelPath K u g s (panel i) := by
    let a : P × E := ((fun j => g (panel j)), 0)
    change path a s = _
    induction s with
    | zero => rfl
    | succ s ih =>
      have hlt : s < T := hs
      funext i
      change (if ht : s < T then
        path a s i - u.η * K (panel i) (u.sample s) *
          deriv (u.loss s) (path a s (train s ht)) + 0 else path a s i) = _
      rw [dif_pos hlt, ih hlt.le]
      beta_reduce
      rw [htrain, add_zero]
      rfl
  have hd' := hd.congr
    (Y := fun n (z : Samples k d) (s : Fin (T + 1)) (i : Fin m) => logits N u s.val (xs i) n (z n))
    (T := fun (g : Input d → ℝ) (s : Fin (T + 1)) (i : Fin m) => kernelPath K u g s.val (xs i))
    (fun n => ae_of_all _ fun z => funext fun s => funext fun i => by
      simpa only [output, panel, Fin.append_left] using
        congrFun (hfinite n z s.val (Nat.lt_succ_iff.mp s.isLt)) (i.castAdd T))
    (ae_of_all _ fun g => funext fun s => funext fun i => by
      simpa only [output, panel, Fin.append_left] using
        congrFun (hlimit g s.val (Nat.lt_succ_iff.mp s.isLt)) (i.castAdd T))
  have hm (n : ℕ) : AEMeasurable (fun (z : Draw k d n) (s : Fin (T + 1)) (i : Fin m) =>
      logits N u s.val (xs i) n z) (drawLaw k d n) :=
    AEMeasurable.of_eval fun s => AEMeasurable.of_eval fun i => hr.measurable u s.val (xs i) n
  refine ⟨hm, hd'.aemeasurable_limit, ?_⟩
  refine Tendsto.congr (fun n => ?_) hd'.tendsto
  exact Subtype.ext (width_map n _ (hm n))

/-- Normalize both adjoints by the standard deviation of the initial readout before averaging. -/
private def backGram (ξ ζ : Input d) (l : Layer k) : Statistic k d := fun n z =>
  let w := initWeights N.param z
  widthScale n (1 - 2 * N.param.initCost (Fin.last _)) *
    dotProduct (w.back N.act ξ l) (w.back N.act ζ l)

open private widthLaw_gaussianDraws widthScale_add widthScale_mean mean_const from
  TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Before applying the gate the backward signal is either the readout or a transposed matrix use. -/
private def incomingAdjoint {n : ℕ} (w : Weights k d n) (x : Input d) (l : Layer k) : Fin n → ℝ :=
  Fin.lastCases (motive := fun _ => Fin n → ℝ) w.readout
    (fun j => Ops.linearT 1 (w.hidden j) (w.back N.act x j.succ)) l

/-- The covariance source for a forward matrix use includes the fixed input normalization. -/
private def initialInputGram (ξ ζ : Input d) (l : Layer k) : Statistic k d := fun n z =>
  let w := initWeights N.param z
  Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
    (fun j => widthScale n 1 * dotProduct (w.x N.act ξ j.castSucc) (w.x N.act ζ j.castSucc)) l

/-- The BP test can inspect the incoming signal before either of the two gates is multiplied in. -/
private def initialPairTest (ξ ζ : Input d) (l : Layer k) (g : ℝ → ℝ) (f : (Fin 2 → ℝ) → ℝ) :
    Statistic k d := fun n z =>
  let w := initWeights N.param z
  let c := widthScale n (-N.param.initCost (Fin.last _))
  widthScale n 1 * ∑ i, g (w.h N.act ξ l i) * g (w.h N.act ζ l i) *
    f ![c * incomingAdjoint N w ξ l i, c * incomingAdjoint N w ζ l i]

open NoRank.Initial in
/-- A scalar-free tape witnesses both an exact finite statistic and its population value. -/
private def InitialMoment (s : Statistic k d) (a : ℝ) : Prop :=
  ∃ (T : ℕ) (P : Program k (d + 1) 0) (o : Readout 0 (d + 1) T),
    (∀ j < T, Joint (P.input j)) ∧ (∀ j ≤ T, Joint (P.ψ j)) ∧ o.Regular ∧
    (∀ n, 0 < n → ∀ z, P.eval o Fin.elim0 z = s n z) ∧ P.limit 0 1 o Fin.elim0 = a

open NoRank.Initial in
/-- Apply the initial-vector master on the actual product of width laws. -/
private lemma initialMoment_limit {s : Statistic k d} {a : ℝ} (h : InitialMoment s a) : AtLimit s a := by
  obtain ⟨T, P, o, hP, hψ, ho, he, hl⟩ := h
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  rw [← hl]
  filter_upwards [master_initial_ae P 0 1 hP (fun j hj => Or.inl (hψ j hj)) (widthLaw k d)
    (fun n z => z n) (widthLaw_gaussianDraws k d) (fun _ _ => Fin.elim0) Fin.elim0
    (ae_of_all _ fun _ => tendsto_const_nhds) o ho] with z hz
  exact hz.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => he n hn (z n))

open NoRank.Initial in
/-- A test of the Gaussian input columns alone needs no matrix instructions. -/
private lemma initialMoment_row {s : Statistic k d} (F : (Fin (d + 1) → ℝ) → ℝ) (hf : GenX.Plx F)
    (hs : ∀ n, 0 < n → ∀ z : Draw k d n, (∑ i, F (z.1 i)) / n = s n z) :
    InitialMoment s (∫ v, F v ∂stdPi (d + 1)) := by
  let P : Program k (d + 1) 0 := ⟨fun _ => none, fun _ => false, fun _ => 0, fun _ _ _ => 0, fun _ _ _ => 0⟩
  let o : Readout 0 (d + 1) 0 := .test fun _ v => F v
  obtain ⟨C, p, hp⟩ := hf.pl
  have ho : o.Regular := (LocPL.comp_pl hp (Θ := ℝ) (θ₀ := 0)
    (F := fun i (_ : ℝ) (u : Fin (1 + (d + 1)) → ℝ) => u (Fin.natAdd 1 i))
    (fun i => GenX.plx_coord _)).pl_at
  refine ⟨0, P, o, fun j hj => (Nat.not_lt_zero j hj).elim, fun j _ => (GenX.plx_const 0).pl, ho, ?_, ?_⟩
  · intro n hn z
    have hcols (u : Fin (d + 1) → ℝ) (v : Fin 0 → ℝ) : Fin.append u v = u := by
      funext j
      exact Fin.append_left u v j
    simpa only [o, Program.eval, hcols] using hs n hn z
  · change (∫ v, F (P.limitRow 0 1 0 Fin.elim0 v) ∂stdPi (d + 1)) = _
    apply integral_congr_ae
    filter_upwards with v
    apply congrArg F
    funext j
    change IV.zV _ _ _ _ _ _ _ 0 v (Fin.castAdd 0 j) = v j
    rw [IV.zV_init]
    simp [CFC.sqrt_one, Matrix.one_apply, ite_mul]

/-- Record the four linear projections of the BP tape before applying either final gate. -/
private def InitialBPPair (ξ ζ : Input d) (l : Layer k) : Prop :=
    let xs : Fin 2 → Input d := ![ξ, ζ]
    ∃ (m : ℕ) (A B : Matrix (Fin 2) (Fin m) ℝ), A * B.transpose = 0 ∧
      (∀ i j, InitialMoment (initialInputGram N (xs i) (xs j) l) ((A * A.transpose) i j)) ∧
      InitialMoment (fun n z => Fin.lastCases (motive := fun _ => ℝ) 1
        (fun j => backGram N ξ ζ j.succ n z) l)
        (∫ v, (B *ᵥ v) 0 * (B *ᵥ v) 1 ∂stdPi m) ∧
      ∀ (g : ℝ → ℝ) (f : (Fin 2 → ℝ) → ℝ),
        GenX.Plx (fun u : Fin 1 → ℝ => g (u 0)) → GenX.Plx f →
        InitialMoment (initialPairTest N ξ ζ l g f)
          (∫ v, (g ((A *ᵥ v) 0) * g ((A *ᵥ v) 1)) * f (B *ᵥ v) ∂stdPi m)

/-- The forward and transposed uses of each hidden matrix must share its tape index. -/
private lemma initial_bp_pair_encoding (hk : 0 < k) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ ζ : Input d) (l : Layer k) : InitialBPPair N ξ ζ l := by
  -- Run both inputs through each shared matrix, then both ungated reverse uses. Removing the
  -- readout scale leaves the last standard column. The joint readout/reverse flip is odd
  -- on transpose inputs and even on forward inputs (TP2 §9a-21). The covariance rule of
  -- netsor_bplike_inputs [F:179–189, 201–214] gives both source Grams and the zero cross block.
  sorry

/-- At one hidden layer both forward projections and the shared readout are Gaussian input columns. -/
private lemma initial_bp_input_encoding (M : Network 0 d) (hi : M.param.InitStable) (ξ ζ : Input d) :
    InitialBPPair M ξ ζ (Fin.last 0) := by
  let A : Matrix (Fin 2) (Fin (d + 1)) ℝ := fun i => Training.zCoef ξ ζ i.castSucc
  let B : Matrix (Fin 2) (Fin (d + 1)) ℝ := fun _ => Training.zCoef ξ ζ 2
  have hcoef (i j : Fin 3) : (∑ a, Training.zCoef ξ ζ i a * Training.zCoef ξ ζ j a) =
      Training.zCov ξ ζ i j := by
    have h := Training.rowZ_cov ξ ζ i j
    rw [← stdG_fin, cov_linear] at h
    simpa only [Training.coefOf_rowZ] using h
  have ha₀ (v) : (A *ᵥ v) 0 = Training.hrow ξ v := (Training.rowZ_apply ξ ζ v).1
  have ha₁ (v) : (A *ᵥ v) 1 = Training.hrow ζ v := (Training.rowZ_apply ξ ζ v).2.1
  have hb (v) (j : Fin 2) : (B *ᵥ v) j = Training.vrow v := (Training.rowZ_apply ξ ζ v).2.2
  have hc (c : ℝ) : InitialMoment (k := 0) (d := d) (fun _ _ => c) c := by
    simpa only [integral_const, probReal_univ, one_smul] using
      initialMoment_row (k := 0) (d := d) (s := fun _ _ => c) (fun _ => c) (GenX.plx_const c)
        (fun n hn _ => mean_const hn c)
  refine ⟨d + 1, A, B, ?_, ?_, ?_, ?_⟩
  · ext i j
    change (∑ a, Training.zCoef ξ ζ i.castSucc a * Training.zCoef ξ ζ 2 a) = 0
    rw [hcoef]
    fin_cases i <;> rfl
  · intro i j
    change InitialMoment _ (∑ a, Training.zCoef ξ ζ i.castSucc a * Training.zCoef ξ ζ j.castSucc a)
    rw [hcoef]
    fin_cases i <;> fin_cases j <;> exact hc _
  · simp only [hb, Training.vrow, integral_coord_mul, if_pos rfl, Fin.lastCases_last]
    exact hc 1
  · intro g f hg hf
    have lin (C : Matrix (Fin 2) (Fin (d + 1)) ℝ) (i : Fin 2) :
        GenX.Plx (fun v => (C *ᵥ v) i) :=
      LocPL.finset_sum (F := fun j (_ : ℝ) v => C i j * v j) Finset.univ
        (fun j _ => (GenX.plx_const _).mul (GenX.plx_coord j))
    obtain ⟨Lg, pg, hpg⟩ := hg.pl
    obtain ⟨Lf, pf, hpf⟩ := hf.pl
    have gA (i : Fin 2) : GenX.Plx (fun v => g ((A *ᵥ v) i)) :=
      LocPL.comp_pl hpg (F := fun _ (_ : ℝ) v => (A *ᵥ v) i) (fun _ => lin A i)
    have fB : GenX.Plx (fun v => f (B *ᵥ v)) :=
      LocPL.comp_pl hpf (F := fun i (_ : ℝ) v => (B *ᵥ v) i) (lin B)
    apply initialMoment_row _ (((gA 0).mul (gA 1)).mul fB)
    intro n hn z
    have h₀ : M.param.initCost 0 = 0 := by
      simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer 0)
    have hp (x : Input d) (i : Fin n) : (initWeights M.param z).h M.act x (Fin.last 0) i =
        Training.hrow x (z.1 i) := by
      change Training.hid (initWeights M.param z).input x i = _
      simp only [Training.hid, Ops.linear_apply, initWeights, h₀, widthScale, neg_zero,
        Real.rpow_zero, one_mul, Training.hrow, Training.Ue]
    let s := M.param.initCost (Fin.last (0 + 1))
    have hv (x : Input d) (i : Fin n) :
        widthScale n (-M.param.initCost (Fin.last (0 + 1))) * incomingAdjoint M (initWeights M.param z) x (Fin.last 0) i =
          Training.vrow (z.1 i) := by
      simp only [incomingAdjoint, Fin.lastCases_last]
      change widthScale n (-s) * (widthScale n s * Training.vrow (z.1 i)) = _
      rw [← mul_assoc, ← widthScale_add hn, neg_add_cancel, widthScale, neg_zero, Real.rpow_zero, one_mul]
    have hbv (v) : B *ᵥ v = ![Training.vrow v, Training.vrow v] := by
      funext i
      fin_cases i <;> exact hb v _
    simp only [initialPairTest, hp, hv, ha₀, ha₁, hbv, div_eq_inv_mul,
      show widthScale n 1 = (n : ℝ)⁻¹ from Real.rpow_neg_one _]

/-- A pair of adjoints in readout units contributes two inverse scale factors to its empirical mean. -/
private lemma gram_in_readout_units {n : ℕ} (hn : 0 < n) (m : ℝ) (x y : Fin n → ℝ) :
    Training.gram (fun i => widthScale n (-m) * x i) (fun i => widthScale n (-m) * y i) =
      widthScale n (1 - 2 * m) * dotProduct x y := by
  have hscale : widthScale n 1 * widthScale n (-m) * widthScale n (-m) =
      widthScale n (1 - 2 * m) := by
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    simp only [widthScale, ← Real.rpow_add hn']
    congr 1
    ring
  rw [← hscale, Training.gram, div_eq_inv_mul, ← show widthScale n 1 = (n : ℝ)⁻¹ from Real.rpow_neg_one _]
  simp only [dotProduct, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Restoring the readout scale after gating gives the exact normalized backward Gram. -/
private lemma initialPairTest_back (ξ ζ : Input d) (l : Layer k) {n : ℕ} (hn : 0 < n)
    (z : Draw k d n) :
    initialPairTest N ξ ζ l (deriv N.act) (fun u => u 0 * u 1) n z = backGram N ξ ζ l n z := by
  let s := N.param.initCost (Fin.last _)
  let w := initWeights N.param z
  have hb (x : Input d) (i : Fin n) : w.back N.act x l i =
      incomingAdjoint N w x l i * deriv N.act (w.h N.act x l i) := by
    cases l using Fin.lastCases <;>
      simp only [Weights.back, incomingAdjoint, Fin.reverseInduction_last,
        Fin.reverseInduction_castSucc, Fin.lastCases_last, Fin.lastCases_castSucc]
  change widthScale n 1 * (∑ i, deriv N.act (w.h N.act ξ l i) * deriv N.act (w.h N.act ζ l i) *
    ((widthScale n (-s) * incomingAdjoint N w ξ l i) * (widthScale n (-s) * incomingAdjoint N w ζ l i))) =
      widthScale n (1 - 2 * s) * dotProduct (w.back N.act ξ l) (w.back N.act ζ l)
  rw [← gram_in_readout_units hn s (w.back N.act ξ l) (w.back N.act ζ l), Training.gram, div_eq_inv_mul,
    ← show widthScale n 1 = (n : ℝ)⁻¹ from Real.rpow_neg_one _]
  apply congrArg (widthScale n 1 * ·)
  apply Finset.sum_congr rfl
  intro i _
  rw [hb ξ i, hb ζ i]
  ring

/-- Orthogonal coefficient rows separate the two nonlinear tests even at singular covariances. -/
private lemma orthogonal_pair_integral {m : ℕ} (A B : Matrix (Fin 2) (Fin m) ℝ)
    (hab : A * B.transpose = 0) {F G : (Fin 2 → ℝ) → ℝ} (hF : Measurable F) (hG : Measurable G) :
    (∫ z, F (A *ᵥ z) * G (B *ᵥ z) ∂stdPi m) =
      (∫ z, F (A *ᵥ z) ∂stdPi m) * ∫ z, G (B *ᵥ z) ∂stdPi m := by
  have hind : IndepFun (fun z => A *ᵥ z) (fun z => B *ᵥ z) (stdPi m) := by
    rw [← stdG_fin]
    apply indepFun_linear A.mulVecLin B.mulVecLin
    intro i j
    have he := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℝ => M i j) hab
    simpa only [coefOf, Matrix.mulVecLin_apply, Matrix.mulVec_single_one, Matrix.col_apply,
      Matrix.mul_apply, Matrix.transpose_apply, Matrix.zero_apply] using he
  exact (hind.comp hF hG).integral_fun_mul_eq_mul_integral
    (hF.comp (Blocks.measurable_mulVec A)).aestronglyMeasurable
    (hG.comp (Blocks.measurable_mulVec B)).aestronglyMeasurable

/-- Identify the two gate tests from the covariance of one forward prefix. -/
private lemma initial_gate_step (hφ : Smooth N.act) (hi : N.param.InitStable) (l : Layer k)
    (hQ : ∀ x y, AtLimit (initialInputGram N x y l) (featureCov N.act l.val x y)) (ξ ζ : Input d) :
    AtLimit (fun n z => let w := initWeights N.param z
      widthScale n 1 * dotProduct (w.x N.act ξ l) (w.x N.act ζ l))
        (featureCov N.act (l.val + 1) ξ ζ) ∧
    AtLimit (fun n z => backGram N ξ ζ l n z - gaussianPair (featureCov N.act l.val)
      (deriv N.act) ξ ζ * Fin.lastCases (motive := fun _ => ℝ) 1
        (fun j => backGram N ξ ζ j.succ n z) l) 0 := by
  let xs : Fin 2 → Input d := ![ξ, ζ]
  have hpair : InitialBPPair N ξ ζ l := by
    by_cases hk : k = 0
    · subst k
      rw [show l = Fin.last 0 from Fin.ext (by omega)]
      exact initial_bp_input_encoding N hi ξ ζ
    · exact initial_bp_pair_encoding N (Nat.pos_of_ne_zero hk) hφ hi ξ ζ l
  obtain ⟨m, A, B, hab, hin, hout, htest⟩ := hpair
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  have hA : A * A.transpose = Matrix.of fun i j => featureCov N.act l.val (xs i) (xs j) := by
    ext i j
    obtain ⟨z, ha, hq⟩ := ((initialMoment_limit (hin i j)).and (hQ (xs i) (xs j))).exists
    exact tendsto_nhds_unique ha hq
  obtain ⟨C, p, hact⟩ := hφ.2 N.act (by simp)
  obtain ⟨D, q, hder⟩ := hφ.2 (deriv N.act) (by simp)
  have hK (m : ℕ) : PositiveKernel (featureCov (d := d) N.act m) := by
    induction m with
    | zero => exact positive_input_gram d
    | succ m ih => exact positive_gaussianPair ih hact
  have gate (g : ℝ → ℝ) (hg : Measurable g) :
      (∫ z, g ((A *ᵥ z) 0) * g ((A *ᵥ z) 1) ∂stdPi m) =
        gaussianPair (featureCov N.act l.val) g ξ ζ := by
    let U := CFC.sqrt (A * A.transpose)
    have hU : U * U.transpose = A * A.transpose :=
      CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)
    let F (u : Fin 2 → ℝ) := g (u 0) * g (u 1)
    have hm : Measurable F := (hg.comp (measurable_pi_apply 0)).mul (hg.comp (measurable_pi_apply 1))
    calc
      _ = ∫ z, F (U *ᵥ z) ∂stdPi 2 := by
        change (∫ z, F (A *ᵥ z) ∂stdPi m) = _
        rw [← integral_map (Blocks.measurable_mulVec A).aemeasurable hm.aestronglyMeasurable,
            ← integral_map (Blocks.measurable_mulVec U).aemeasurable hm.aestronglyMeasurable]
        exact congrArg (fun μ => ∫ y, F y ∂μ) (Blocks.map_rows_eq A U hU.symm)
      _ = _ := (gaussianPair_panel_entry (hK l.val) xs U (hU.trans hA) hg 0 1).symm
  constructor
  · have h := initialMoment_limit (htest N.act (fun _ => 1) (LocPL.of_pl hact) (GenX.plx_const 1))
    simp only [mul_one, gate N.act hφ.1.continuous.measurable] at h
    simp only [featureCov]
    convert h using 1
    funext n z
    simp only [initialPairTest, Weights.x, dotProduct, mul_one]
  · have h := initialMoment_limit (htest (deriv N.act) (fun u => u 0 * u 1) (LocPL.of_pl hder)
      (LocPL.mul (GenX.plx_coord 0) (GenX.plx_coord 1)))
    have hm : Measurable (deriv N.act) :=
      (hder.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)).measurable
    have hF : Measurable (fun u : Fin 2 → ℝ => deriv N.act (u 0) * deriv N.act (u 1)) :=
      (hm.comp (measurable_pi_apply 0)).mul (hm.comp (measurable_pi_apply 1))
    have hG : Measurable (fun u : Fin 2 → ℝ => u 0 * u 1) :=
      (measurable_pi_apply 0).mul (measurable_pi_apply 1)
    rw [orthogonal_pair_integral A B hab hF hG, gate _ hm] at h
    filter_upwards [h, initialMoment_limit hout] with z hz hs
    have hb := hz.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn =>
      initialPairTest_back N ξ ζ l hn (z n))
    simpa only [sub_self] using hb.sub (hs.const_mul (gaussianPair (featureCov N.act l.val) (deriv N.act) ξ ζ))

/-- Opposite matrix orientations decouple the incoming adjoint from the current gate [MP:582–584]. -/
private lemma initial_bp_contractions (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ ζ : Input d) :
    ∀ᵐ z ∂widthLaw k d, ∀ l : Layer k,
      (Tendsto (fun n =>
        let w := initWeights N.param (z n)
        widthScale n 1 * dotProduct (w.x N.act ξ l) (w.x N.act ζ l)) atTop
        (𝓝 (featureCov N.act (l.val + 1) ξ ζ))) ∧
      Tendsto (fun n => backGram N ξ ζ l n (z n) -
        gaussianPair (featureCov N.act l.val) (deriv N.act) ξ ζ *
          Fin.lastCases (motive := fun _ => ℝ) 1
            (fun j => backGram N ξ ζ j.succ n (z n)) l) atTop (𝓝 0) := by
  have hQ (l : Layer k) : ∀ x y, AtLimit (initialInputGram N x y l) (featureCov N.act l.val x y) := by
    induction l using Fin.induction with
    | zero => exact fun x y => ae_of_all _ fun _ => tendsto_const_nhds
    | succ j ih => exact fun x y => (initial_gate_step N hφ hi j.castSucc ih x y).1
  apply ae_all_iff.2
  intro l
  obtain ⟨hf, hb⟩ := initial_gate_step N hφ hi l (hQ l) ξ ζ
  exact hf.and hb

/-- Iterating the one-layer contractions includes the gate of the updated layer itself. -/
private lemma initial_bp_grams (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ ζ : Input d) :
    ∀ᵐ z ∂widthLaw k d, ∀ l : Layer k,
      (Tendsto (fun n =>
        let w := initWeights N.param (z n)
        widthScale n 1 * dotProduct (w.x N.act ξ l) (w.x N.act ζ l)) atTop
        (𝓝 (featureCov N.act (l.val + 1) ξ ζ))) ∧
      Tendsto (fun n => backGram N ξ ζ l n (z n)) atTop
        (𝓝 (∏ j : Layer k, if l ≤ j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ζ
          else 1)) := by
  classical
  let D (j : Layer k) := gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ζ
  let P (l : Layer k) := ∏ j : Layer k, if l ≤ j then D j else 1
  have hlast : P (Fin.last k) = D (Fin.last k) := by
    have he (j : Layer k) : Fin.last k ≤ j ↔ j = Fin.last k :=
      ⟨fun h => le_antisymm (Fin.le_last j) h, fun h => h.ge⟩
    simp [P, he]
  have hsucc (i : Fin k) : P i.castSucc = D i.castSucc * P i.succ := by
    have hs (j : Layer k) : (if i.castSucc ≤ j then D j else 1) =
        (if j = i.castSucc then D j else 1) * (if i.succ ≤ j then D j else 1) := by
      by_cases hj : j = i.castSucc
      · subst j
        have hlt : ¬ i.succ ≤ i.castSucc := by
          change ¬ i.val + 1 ≤ i.val
          omega
        simp [hlt]
      · have hn : j.val ≠ i.val := fun h => hj (Fin.ext h)
        have he : i.castSucc ≤ j ↔ i.succ ≤ j := by
          change i.val ≤ j.val ↔ i.val + 1 ≤ j.val
          omega
        simp only [he, if_neg hj, one_mul]
    calc
      P i.castSucc = ∏ j : Layer k, (if j = i.castSucc then D j else 1) *
          (if i.succ ≤ j then D j else 1) := Finset.prod_congr rfl (fun j _ => hs j)
      _ = D i.castSucc * P i.succ := by
        rw [Finset.prod_mul_distrib]
        congr 1
        simp [Finset.prod_ite_eq']
  filter_upwards [initial_bp_contractions N hφ hi ξ ζ] with z hz
  intro l
  refine ⟨(hz l).1, ?_⟩
  let G (l : Layer k) (n : ℕ) := backGram N ξ ζ l n (z n)
  change Tendsto (G l) atTop (𝓝 (P l))
  induction l using Fin.reverseInduction
  · rw [hlast]
    have he : Tendsto (fun n => G (Fin.last k) n - D (Fin.last k)) atTop (𝓝 0) := by
      simpa only [G, D, Fin.lastCases_last, mul_one] using (hz (Fin.last k)).2
    simpa only [sub_add_cancel, zero_add] using he.add_const (D (Fin.last k))
  · rename_i i ih
    rw [hsucc]
    have he : Tendsto (fun n => G i.castSucc n - D i.castSucc * G i.succ n) atTop (𝓝 0) := by
      simpa only [G, D, Fin.lastCases_castSucc] using (hz i.castSucc).2
    simpa only [sub_add_cancel, zero_add] using he.add (ih.const_mul (D i.castSucc))

/-- A width exponent above the normalizing exponent kills a convergent empirical Gram. -/
private lemma reweight_gram {a b c : ℝ} {x : ℕ → ℝ} (hab : b ≤ a)
    (hx : Tendsto (fun n => widthScale n b * x n) atTop (𝓝 c)) :
    Tendsto (fun n => widthScale n a * x n) atTop (𝓝 (if a = b then c else 0)) := by
  by_cases he : a = b
  · subst a
    simpa using hx
  rw [if_neg he]
  have hd : Tendsto (fun n => widthScale n (a - b)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop (sub_pos.mpr (lt_of_le_of_ne hab (Ne.symm he)))).comp
      tendsto_natCast_atTop_atTop
  have h := hd.mul hx
  rw [zero_mul] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  change widthScale n (a - b) * (widthScale n b * x n) = _
  rw [← mul_assoc]
  unfold widthScale
  rw [← Real.rpow_add hn', show -(a - b) + -b = -a by ring]

/-- BP-like initialization contracts each active hidden block into Σᵐᴸ [MP:582–584, 654–675]. -/
theorem finite_tangent_limit (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r)
    (ξ ζ : Input d) : AtLimit (finiteTangent N ξ ζ) (tangentKernel N ξ ζ) := by
  classical
  unfold AtLimit
  filter_upwards [initial_bp_grams N hφ hp.1 ξ ζ] with z hz
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let w (n : ℕ) := initWeights N.param (z n)
  let X (l : Layer k) (n : ℕ) := dotProduct ((w n).x N.act ξ l) ((w n).x N.act ζ l)
  let B (l : Layer k) (n : ℕ) := dotProduct ((w n).back N.act ξ l) ((w n).back N.act ζ l)
  let I (l : Layer k) (n : ℕ) := Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
    (fun j => X j.castSucc n) l
  let fan (l : Layer k) := 1 - AbcParam.firstIndicator l
  have hI (l : Layer k) : Tendsto (fun n => widthScale n (fan l) * I l n) atTop
      (𝓝 (featureCov N.act l.val ξ ζ)) := by
    cases l using Fin.cases with
    | zero =>
        simpa [I, fan, AbcParam.firstIndicator, widthScale, featureCov] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => Training.gram ξ ζ) atTop _)
    | succ j =>
        simpa [I, fan, AbcParam.firstIndicator, X, w] using (hz j.castSucc).1
  have hbody (l : Layer k) : Tendsto
      (fun n => widthScale n (N.param.stepCost l.castSucc) * B l n * I l n) atTop
      (𝓝 (if s + N.param.layerR l = 1 then bodyKernel N l ξ ζ else 0)) := by
    let b := (1 - 2 * s) + fan l
    have hprod : Tendsto (fun n => widthScale n b * (B l n * I l n)) atTop
        (𝓝 (bodyKernel N l ξ ζ)) := by
      refine ((hI l).mul (hz l).2).congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
      change widthScale n (fan l) * I l n * (widthScale n (1 - 2 * s) * B l n) = _
      simp only [b, widthScale, neg_add, Real.rpow_add hn']
      ring
    have hmin : N.param.r ≤ N.param.layerR l := Finset.inf'_le _ (Finset.mem_univ l)
    have hface : 1 ≤ s + N.param.layerR l := by linarith only [hp.2.2.2, hmin]
    have hrate : N.param.layerR l = min s q + N.param.stepCost l.castSucc - fan l := by
      dsimp only [AbcParam.layerR, AbcParam.bodyCost, fan, s, q]
      ring
    have hle : b ≤ N.param.stepCost l.castSucc := by
      dsimp only [b]
      linarith only [hface, hrate, min_le_left s q]
    have he : N.param.stepCost l.castSucc = b ↔ s + N.param.layerR l = 1 := by
      dsimp only [b]
      by_cases hsq : s ≤ q
      · rw [min_eq_left hsq] at hrate
        constructor <;> intro h <;> linarith only [h, hrate]
      · have hq : 1 ≤ q := hp.2.2.1
        have hstrict : 1 < s + N.param.layerR l := by linarith only [hq, lt_of_not_ge hsq, hr, hmin]
        constructor <;> intro h <;> linarith only [h, hrate, hstrict, min_le_left s q]
    simpa only [he, mul_assoc] using reweight_gram hle hprod
  have hout := reweight_gram (a := q) hp.2.2.1 (hz (Fin.last k)).1
  exact hout.add (tendsto_finsetSum Finset.univ fun l _ => hbody l)

/-- The forward and adjoint sweeps preserve continuity in the weights. -/
private theorem continuous_weight_trace {Ω : Type*} [TopologicalSpace Ω] {n : ℕ}
    (w : Ω → Weights k d n) (ξ : Input d) (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act))
    (hu : ∀ i j, Continuous (fun z => (w z).input i j))
    (hw : ∀ l i j, Continuous (fun z => (w z).hidden l i j))
    (hv : ∀ i, Continuous (fun z => (w z).readout i)) :
    (∀ l i, Continuous (fun z => (w z).x N.act ξ l i)) ∧
    (∀ l i, Continuous (fun z => (w z).back N.act ξ l i)) ∧
    Continuous (fun z => (w z).f N.act ξ) := by
  have hh (l : Layer k) : ∀ i, Continuous (fun z => (w z).h N.act ξ l i) := by
    induction l using Fin.induction
    · intro i
      simp only [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply]
      exact (continuous_finsetSum Finset.univ fun j _ => (hu i j).mul
          (continuous_const : Continuous (fun _ : Ω => ξ j))).mul
          (continuous_const : Continuous (fun _ : Ω => 1 / Real.sqrt d))
    · rename_i l ih
      intro i
      simp only [Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one]
      exact continuous_finsetSum Finset.univ (fun j _ => (hw l i j).mul (hφ.comp (ih j)))
  have hx (l : Layer k) (i : Fin n) : Continuous (fun z => (w z).x N.act ξ l i) :=
    hφ.comp (hh l i)
  refine ⟨hx, ?_, ?_⟩
  · intro l
    induction l using Fin.reverseInduction
    · intro i
      simp only [Weights.back, Fin.reverseInduction_last]
      exact (hv i).mul (hdφ.comp (hh (Fin.last k) i))
    · rename_i l ih
      intro i
      simp only [Weights.back, Fin.reverseInduction_castSucc, Ops.linearT_apply, mul_one] at ih ⊢
      exact (continuous_finsetSum Finset.univ fun j _ => (ih j).mul (hw l j i)).mul
          (hdφ.comp (hh l.castSucc i))
  · simp only [Weights.f, Ops.linear_apply, mul_one]
    exact continuous_finsetSum Finset.univ (fun i _ => (hv i).mul (hx (Fin.last k) i))

/-- Initialization is a coordinate projection followed by a fixed rescaling. -/
private theorem continuous_init_weights (n : ℕ) :
    (∀ i j, Continuous (fun z : Draw k d n => (initWeights N.param z).input i j)) ∧
    (∀ l i j, Continuous (fun z : Draw k d n => (initWeights N.param z).hidden l i j)) ∧
    (∀ i, Continuous (fun z : Draw k d n => (initWeights N.param z).readout i)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    exact continuous_const.mul
      ((continuous_apply j.castSucc).comp ((continuous_apply i).comp continuous_fst))
  · intro l i j
    exact continuous_const.mul ((continuous_apply (l, i, j)).comp continuous_snd)
  · intro i
    exact continuous_const.mul
      ((continuous_apply (Fin.last d)).comp ((continuous_apply i).comp continuous_fst))

/-- Each SGD step composes the finite trace with the continuous loss slope. -/
private theorem continuous_logits (u : Routine d) (t : ℕ) (ξ : Input d) (n : ℕ)
    (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act)) :
    Continuous (logits N u t ξ n) := by
  have hstate (j : ℕ) :
      (∀ i a, Continuous (fun z : Draw k d n => (state N u j z).input i a)) ∧
      (∀ l i a, Continuous (fun z : Draw k d n => (state N u j z).hidden l i a)) ∧
      (∀ i, Continuous (fun z : Draw k d n => (state N u j z).readout i)) := by
    induction j with
    | zero => exact continuous_init_weights N n
    | succ j ih =>
        obtain ⟨hu, hw, hv⟩ := ih
        obtain ⟨hx, hb, hf⟩ :=
          continuous_weight_trace N (state N u j) (u.sample j) hφ hdφ hu hw hv
        have hg := (u.continuousGrad j).comp hf
        refine ⟨?_, ?_, ?_⟩
        · intro i a
          exact (hu i a).sub
            ((((continuous_const.mul hg).mul (hb 0 i)).mul continuous_const).mul continuous_const)
        · intro l i a
          exact (hw l i a).sub (((continuous_const.mul hg).mul (hb l.succ i)).mul (hx l.castSucc a))
        · intro i
          exact (hv i).sub ((continuous_const.mul hg).mul (hx (Fin.last k) i))
  obtain ⟨hu, hw, hv⟩ := hstate t
  exact (continuous_weight_trace N (state N u t) ξ hφ hdφ hu hw hv).2.2

/-- The finite tangent statistic is a sum of continuous Gram contractions. -/
private theorem continuous_finite_tangent (ξ ζ : Input d) (n : ℕ)
    (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act)) :
    Continuous (finiteTangent N ξ ζ n) := by
  let w : Draw k d n → Weights k d n := initWeights N.param
  obtain ⟨hu, hw, hv⟩ := continuous_init_weights N n
  obtain ⟨hx, hb, _⟩ := continuous_weight_trace N w ξ hφ hdφ hu hw hv
  obtain ⟨hx', hb', _⟩ := continuous_weight_trace N w ζ hφ hdφ hu hw hv
  let g (l : Layer k) (z : Draw k d n) := ∑ i, (w z).x N.act ξ l i * (w z).x N.act ζ l i
  have hg (l : Layer k) : Continuous (g l) :=
    continuous_finsetSum Finset.univ fun i _ => (hx l i).mul (hx' l i)
  let inputGram (l : Layer k) (z : Draw k d n) :=
    Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ) (fun j => g j.castSucc z) l
  have hi (l : Layer k) : Continuous (inputGram l) :=
    Fin.cases (motive := fun l => Continuous (inputGram l)) continuous_const (fun j => hg j.castSucc) l
  change Continuous (fun z => widthScale n (N.param.stepCost (Fin.last _)) * g (Fin.last k) z +
    ∑ l : Layer k, widthScale n (N.param.stepCost l.castSucc) *
      (∑ i, (w z).back N.act ξ l i * (w z).back N.act ζ l i) * inputGram l z)
  exact (continuous_const.mul (hg (Fin.last k))).add
    (continuous_finsetSum Finset.univ fun l _ =>
      (continuous_const.mul (continuous_finsetSum Finset.univ fun i _ => (hb l i).mul (hb' l i))).mul (hi l))

/-- Projecting the product coupling transfers convergence in probability to the width laws. -/
private theorem cvp_of_width_limit {s : Statistic k d} {a : ℝ} (hs : AtLimit s a)
    (hm : ∀ n, Measurable (s n)) : CvP (drawLaw k d) s a := by
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  have h : TendstoInMeasure (widthLaw k d) (fun n (z : Samples k d) => s n (z n))
      atTop (fun _ => a) :=
    tendstoInMeasure_of_tendsto_ae (fun n => ((hm n).comp (measurable_pi_apply n)).aestronglyMeasurable) hs
  intro ε hε
  have hl := tendstoInMeasure_iff_norm.mp h ε hε
  simp only [Real.norm_eq_abs] at hl
  refine hl.congr fun n => ?_
  have hset : MeasurableSet {z | ε ≤ |s n z - a|} :=
    measurableSet_le measurable_const ((hm n).sub_const a).abs
  rw [← Measure.infinitePi_map_eval (drawLaw k d) n]
  exact (Measure.map_apply (measurable_pi_apply n) hset).symm

/-- Two readout step sizes isolate the untrained feature Gram on the very same draw. -/
private lemma initial_feature_gram (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ ζ : Input d) :
    AtLimit (fun n z => Training.gram ((initWeights N.param z).x N.act ξ (Fin.last k))
      ((initWeights N.param z).x N.act ζ (Fin.last k))) (featureCov N.act (k + 1) ξ ζ) := by
  classical
  let cost (q : ℝ) (j : Fin (k + 2)) := if j = Fin.last (k + 1) then q else 4
  let M (q : ℝ) : Network k d :=
    ⟨⟨fun j => cost q j / 2, fun j => N.param.initCost j - cost q j / 2, 0⟩, N.act⟩
  have hc (q : ℝ) (j : Fin (k + 2)) : (M q).param.initCost j = N.param.initCost j := by
    change cost q j / 2 + (N.param.initCost j - cost q j / 2) = _
    ring
  have hstep (q : ℝ) (j : Fin (k + 2)) : (M q).param.stepCost j = cost q j := by
    change 2 * (cost q j / 2) + 0 = _
    ring
  have hbody (q : ℝ) (j : Layer k) : (M q).param.stepCost j.castSucc = 4 := by
    simp [hstep, cost, Fin.castSucc_ne_last]
  have hout (q : ℝ) : (M q).param.stepCost (Fin.last _) = q := by simp [hstep, cost]
  have hLayer (q : ℝ) (hq : 1 ≤ q) (j : Layer k) : 3 ≤ (M q).param.layerR j := by
    have hb : 0 ≤ AbcParam.firstIndicator j := by
      unfold AbcParam.firstIndicator
      split <;> norm_num
    have hm : 0 ≤ min (N.param.initCost (Fin.last _)) q :=
      le_min (by linarith [hi.2]) (by linarith)
    rw [AbcParam.layerR, AbcParam.bodyCost, hc, hout, hbody]
    linarith
  have hlim (q : ℝ) (hq : 1 ≤ q) : AtLimit (finiteTangent (M q) ξ ζ)
      (if q = 1 then featureCov N.act (k + 1) ξ ζ else 0) := by
    have hr : 3 ≤ (M q).param.r :=
      (Finset.le_inf'_iff Finset.univ_nonempty (M q).param.layerR).2 fun j _ => hLayer q hq j
    have hinit : (M q).param.InitStable := by simpa only [AbcParam.InitStable, hc] using hi
    have hp : (M q).param.Pseudostable := by
      refine ⟨hinit, ?_, ?_, ?_⟩
      · exact (by norm_num : (0 : ℝ) ≤ 3).trans hr
      · exact hq.trans_eq (hout q).symm
      · rw [hc]
        linarith [hi.2]
    have hoff (j : Layer k) : (M q).param.initCost (Fin.last _) + (M q).param.layerR j ≠ 1 := by
      rw [hc]
      intro he
      linarith [hLayer q hq j, hi.2]
    simpa [tangentKernel, hout, hoff] using
      finite_tangent_limit (M q) hφ hp (by linarith) ξ ζ
  have hw (q : ℝ) {n : ℕ} (z : Draw k d n) : initWeights (M q).param z = initWeights N.param z := by
    simp only [initWeights, hc]
  have h1 := hlim 1 le_rfl
  have h2 := hlim 2 (by norm_num)
  simp only [if_pos rfl] at h1
  rw [if_neg (by norm_num : (2 : ℝ) ≠ 1)] at h2
  have hinv : Tendsto (fun n : ℕ => (n : ℝ)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
  have hd : Tendsto (fun n : ℕ => 1 - (n : ℝ)⁻¹) atTop (𝓝 1) := by
    simpa only [sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub hinv
  filter_upwards [h1, h2] with z hz₁ hz₂
  have h := ((hz₁.sub hz₂).div hd one_ne_zero)
  simp only [sub_zero, div_one] at h
  refine h.congr' ((eventually_gt_atTop (1 : ℕ)).mono fun n hn => ?_)
  have hn' : (1 : ℝ) < n := by exact_mod_cast hn
  simp only [finiteTangent, hw, hbody, hout]
  have hact (q : ℝ) : (M q).act = N.act := rfl
  simp only [Pi.div_apply, hact]
  rw [add_sub_add_right_eq_sub]
  have hden : 1 - (n : ℝ)⁻¹ ≠ 0 := sub_ne_zero.mpr (ne_of_gt (inv_lt_one_of_one_lt₀ hn'))
  apply (div_eq_iff hden).2
  simp only [Training.gram, widthScale, Real.rpow_neg_one, Real.rpow_one,
    Real.rpow_neg (Nat.cast_nonneg n), Real.rpow_two]
  field_simp [ne_of_gt (zero_lt_one.trans hn')] <;> ring

/-- Replacing the last Gaussian column by an independent copy preserves the draw law. -/
private lemma refresh_readout_mp (n : ℕ) :
    MeasurePreserving (fun p : Draw k d n × (Fin n → ℝ) =>
      (snocCol (initCol p.1.1, p.2), p.1.2))
      ((drawLaw k d n).prod (stdPi n)) (drawLaw k d n) := by
  let μ := Limits.weightLaw n d
  let ν := matsLaw k n
  let γ := stdPi n
  have hdrop : MeasurePreserving initCol (Limits.weightLaw n (d + 1)) μ :=
    ⟨measurable_initCol n d, weightLaw_map_initCol n d⟩
  have ha := measurePreserving_prodAssoc μ ν γ
  have hb := (MeasurePreserving.id μ).prod (Measure.measurePreserving_swap (μ := ν) (ν := γ))
  have hc := (measurePreserving_prodAssoc μ γ ν).symm MeasurableEquiv.prodAssoc
  exact ((measurePreserving_snocCol n d).prod (MeasurePreserving.id ν)).comp
    (hc.comp (hb.comp (ha.comp ((hdrop.prod (MeasurePreserving.id ν)).prod (MeasurePreserving.id γ)))))

/-- The independent readout acts linearly on the original draw's hidden features. -/
private lemma refreshed_initial_logit {n : ℕ} (ξ : Input d) (z : Draw k d n) (v : Fin n → ℝ) :
    initialLogit N ξ n (snocCol (initCol z.1, v), z.2) =
      ∑ j, (widthScale n (N.param.initCost (Fin.last _)) *
        (initWeights N.param z).x N.act ξ (Fin.last k) j) * v j := by
  let z' : Draw k d n := (snocCol (initCol z.1, v), z.2)
  have h (l : Layer k) : (initWeights N.param z').h N.act ξ l = (initWeights N.param z).h N.act ξ l := by
    induction l using Fin.induction with
    | zero =>
      simp only [Weights.h, Fin.induction_zero, initWeights, Training.Ue, z', snocCol,
        Fin.snoc_castSucc, initCol, Fin.init]
    | succ j ih =>
      simp only [Weights.h, Fin.induction_succ] at ih ⊢
      rw [ih]
      rfl
  change (initWeights N.param z').f N.act ξ = _
  simp only [Weights.f, Ops.linear_apply, mul_one, Weights.x, h]
  apply Finset.sum_congr rfl
  intro j _
  simp only [initWeights, Training.ve, z', snocCol, Fin.snoc_last]
  ring

/-- Only the critical readout scale retains the last-layer covariance [MP:382–399]. -/
private def initialCovMatrix {m : ℕ} (xs : Fin m → Input d) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun i j => if N.param.initCost (Fin.last _) = 1 / 2 then
    featureCov N.act (k + 1) (xs i) (xs j) else 0

/-- Integrating out the fresh readout gives the joint limit, including singular panels. -/
private lemma initial_panel_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    {m : ℕ} (xs : Fin m → Input d)
    (hx : ∀ n ξ j, Continuous (fun z : Draw k d n => (initWeights N.param z).x N.act ξ (Fin.last k) j))
    (hf : ∀ ξ n, Continuous (initialLogit N ξ n)) :
    (initialCovMatrix N xs).PosSemidef ∧
    TendstoInDistribution (fun n (z : Draw k d n) i => initialLogit N (xs i) n z)
      atTop WithLp.ofLp (drawLaw k d) (multivariateGaussian 0 (initialCovMatrix N xs)) := by
  classical
  let s := N.param.initCost (Fin.last (k + 1))
  let b : ℝ := if s = 1 / 2 then 1 else 0
  have hs : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 - 2 * s)) atTop (𝓝 b) := by
    by_cases he : s = 1 / 2
    · have hz : 1 - 2 * s = 0 := by linarith
      simp only [hz, Real.rpow_zero, b, if_pos he]
      exact tendsto_const_nhds
    · have hpos : 0 < 2 * s - 1 := by
        have hlt : 1 / 2 < s := lt_of_le_of_ne hi.2 (Ne.symm he)
        linarith
      have hc := (tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop
      simp only [b, if_neg he]
      exact hc.congr fun n => by simp only [Function.comp, neg_sub]
  let A (n : ℕ) (z : Draw k d n) : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j =>
    widthScale n s * (initWeights N.param z).x N.act (xs i) (Fin.last k) j
  have ha (n : ℕ) (i : Fin m) (j : Fin n) : Measurable (fun z => A n z i j) :=
    measurable_const.mul (hx n (xs i) j).measurable
  have hA (n : ℕ) : Measurable (A n) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ha n i j
  have hgram (i j : Fin m) : CvP (drawLaw k d) (fun n z => (A n z * (A n z).transpose) i j)
      (initialCovMatrix N xs i j) := by
    apply cvp_of_width_limit
    · have hK : initialCovMatrix N xs i j = b * featureCov N.act (k + 1) (xs i) (xs j) := by
        change (if s = 1 / 2 then _ else 0) = _
        by_cases h : s = 1 / 2 <;> simp [b, h]
      rw [hK]
      filter_upwards [initial_feature_gram N hφ hi (xs i) (xs j)] with z hz
      refine (hs.mul hz).congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => ?_)
      have hn' : (0 : ℝ) < n := by exact_mod_cast hn
      have hscale : (n : ℝ) ^ (1 - 2 * s) / n = widthScale n s * widthScale n s := by
        calc
          _ = (n : ℝ) ^ (1 - 2 * s) / (n : ℝ) ^ (1 : ℝ) := by rw [Real.rpow_one]
          _ = _ := by
            rw [← Real.rpow_sub hn', widthScale, ← Real.rpow_add hn']
            congr 1
            ring
      simp only [Training.gram, Matrix.mul_apply, Matrix.transpose_apply, A, Matrix.of_apply]
      rw [show ∀ x : ℝ, (n : ℝ) ^ (1 - 2 * s) * (x / n) =
        ((n : ℝ) ^ (1 - 2 * s) / n) * x from fun x => by ring, hscale, Finset.mul_sum]
      exact Finset.sum_congr rfl fun a _ => by ring
    · intro n
      show Measurable fun z => ∑ a, A n z i a * A n z j a
      exact Finset.measurable_sum _ fun a _ => (ha n i a).mul (ha n j a)
  refine ⟨CLT.gram_limit_posSemidef A hgram, ?_⟩
  have h := CLT.gaussian_matrix_clt (drawLaw k d) A hA (initialCovMatrix N xs) hgram
  let X (n : ℕ) (z : Draw k d n) (i : Fin m) := initialLogit N (xs i) n z
  have hm (n : ℕ) : Measurable (X n) := measurable_pi_iff.2 fun i => (hf (xs i) n).measurable
  refine ⟨fun n => (hm n).aemeasurable, h.aemeasurable_limit, h.tendsto.congr fun n => ?_⟩
  apply Subtype.ext
  let f (p : Draw k d n × (Fin n → ℝ)) : Draw k d n := (snocCol (initCol p.1.1, p.2), p.1.2)
  have he : (fun p : Draw k d n × (Fin n → ℝ) => A n p.1 *ᵥ p.2) = X n ∘ f := by
    funext p i
    exact (refreshed_initial_logit N (xs i) p.1 p.2).symm
  have hmp := refresh_readout_mp (k := k) (d := d) n
  change (((drawLaw k d n).prod (stdPi n)).map _) = (drawLaw k d n).map (X n)
  rw [he, ← Measure.map_map (hm n) hmp.measurable, hmp.map_eq]

/-- A compactified path-law limit realizes all convergent real panel laws simultaneously. -/
private lemma realize_initial_panels
    (hc : ∀ ξ n, Continuous (initialLogit N ξ n)) :
    ∃ law : ProbabilityMeasure (Input d → ℝ), ∀ (m : ℕ) (xs : Fin m → Input d)
      (ν : ProbabilityMeasure (Fin m → ℝ)),
      TendstoInDistribution (fun n (z : Draw k d n) i => initialLogit N (xs i) n z) atTop
        id (drawLaw k d) ν →
      (law : Measure (Input d → ℝ)).map (fun g i => g (xs i)) = ν := by
  classical
  let C := Input d → EReal
  -- Compactness of probability measures uses the full Borel σ-algebra on this product.
  letI : MeasurableSpace C := borel C
  letI : BorelSpace C := ⟨rfl⟩
  let pack (n : ℕ) (z : Draw k d n) : C := fun ξ => (initialLogit N ξ n z : EReal)
  have hpack (n : ℕ) : Continuous (pack n) :=
    continuous_pi fun ξ => continuous_coe_real_ereal.comp (hc ξ n)
  let laws (n : ℕ) : ProbabilityMeasure C := ⟨(drawLaw k d n).map (pack n), inferInstance⟩
  let U := Ultrafilter.of (atTop : Filter ℕ)
  let P : ProbabilityMeasure C := (U.map laws).lim
  have hp : TendstoInDistribution pack (U : Filter ℕ) id (drawLaw k d) P := by
    refine ⟨fun n => (hpack n).measurable.aemeasurable, aemeasurable_id, ?_⟩
    have h0 : Tendsto laws (U : Filter ℕ) (𝓝 P) := (U.map laws).le_nhds_lim
    simp only [Measure.map_id]
    exact h0
  let decode (x : C) : Input d → ℝ := fun ξ => (x ξ).toReal
  have hd : Measurable decode := measurable_pi_iff.2 fun ξ =>
    measurable_ereal_toReal.comp (continuous_apply ξ : Continuous (fun x : C => x ξ)).measurable
  refine ⟨P.map decode, ?_⟩
  intro m xs ν hν
  let project (x : C) (i : Fin m) := x (xs i)
  let embed (v : Fin m → ℝ) (i : Fin m) := (v i : EReal)
  let unpack (v : Fin m → EReal) (i : Fin m) := (v i).toReal
  have he : Continuous embed := continuous_pi fun i => continuous_coe_real_ereal.comp (continuous_apply i)
  have hj : Continuous project := continuous_pi fun i => continuous_apply (xs i)
  have hu : Measurable unpack := measurable_pi_iff.2 fun i => measurable_ereal_toReal.comp (measurable_pi_apply i)
  have hν' := hν.continuous_comp he
  have hνU : TendstoInDistribution (fun n => project ∘ pack n) (U : Filter ℕ)
      embed (drawLaw k d) ν :=
    ⟨hν'.forall_aemeasurable, hν'.aemeasurable_limit, hν'.tendsto.mono_left (Ultrafilter.of_le _)⟩
  have heq : (P : Measure C).map project = (ν : Measure (Fin m → ℝ)).map embed :=
    tendstoInDistribution_unique _ (hp.continuous_comp hj) hνU
  have hi : unpack ∘ embed = id := by
    funext v i
    exact EReal.toReal_coe _
  change ((P : Measure C).map decode).map (fun g i => g (xs i)) = _
  calc
    _ = (P : Measure C).map (unpack ∘ project) :=
      Measure.map_map (g := fun (g : Input d → ℝ) i => g (xs i)) (f := decode)
        (measurable_pi_iff.2 fun i => measurable_pi_apply (xs i)) hd
    _ = ((P : Measure C).map project).map unpack := (Measure.map_map hu hj.measurable).symm
    _ = _ := by rw [heq, Measure.map_map hu he.measurable, hi, Measure.map_id]

/-- A linear readout of a centered panel Gaussian has its quadratic-form variance. -/
private lemma gaussian_panel_projection {m : ℕ} {K : Matrix (Fin m) (Fin m) ℝ}
    (hK : K.PosSemidef) (v : Fin m → ℝ) :
    (multivariateGaussian 0 K).map (fun y : EuclideanSpace ℝ (Fin m) => ∑ i, v i * y i) =
      gaussianReal 0 (∑ i, ∑ j, v i * K i j * v j).toNNReal := by
  let t : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 v
  let L := innerSL ℝ t
  have he : (fun y : EuclideanSpace ℝ (Fin m) => ∑ i, v i * y i) = ⇑L := by
    funext y
    change _ = inner ℝ t y
    simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have hv : Var[L; multivariateGaussian 0 K] = ∑ i, ∑ j, v i * K i j * v j := by
    change Var[fun y => inner ℝ t y; multivariateGaussian 0 K] = _
    rw [← covarianceBilin_self (μ := multivariateGaussian 0 K) IsGaussian.memLp_two_id t,
      covarianceBilin_multivariateGaussian hK]
    simp only [t, WithLp.ofLp_toLp, Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc]
  rw [he, IsGaussian.map_eq_gaussianReal, ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id L,
    integral_id_multivariateGaussian, map_zero, hv]

/-- Conditional Gaussian readout of the initialization Gram [MP:384–399]. -/
theorem initial_law (hφ : Smooth N.act) (hi : N.param.InitStable) :
    ∃ law, InitialLaw N law ∧ GaussianInitialization N law := by
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv N.act) (by simp)
  have hder : Continuous (deriv N.act) :=
    hd.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have htrace (ξ : Input d) (n : ℕ) :=
    continuous_weight_trace N (initWeights (n := n) N.param) ξ hφ.1.continuous hder
      (continuous_init_weights N n).1 (continuous_init_weights N n).2.1 (continuous_init_weights N n).2.2
  have hf (ξ : Input d) (n : ℕ) : Continuous (initialLogit N ξ n) := (htrace ξ n).2.2
  have panel {m : ℕ} (xs : Fin m → Input d) := initial_panel_limit N hφ hi xs
    (fun n ξ j => (htrace ξ n).1 (Fin.last k) j) hf
  let ν {m : ℕ} (xs : Fin m → Input d) : ProbabilityMeasure (Fin m → ℝ) :=
    ⟨(multivariateGaussian 0 (initialCovMatrix N xs)).map WithLp.ofLp, inferInstance⟩
  have hν {m : ℕ} (xs : Fin m → Input d) : TendstoInDistribution
      (fun n (z : Draw k d n) i => initialLogit N (xs i) n z) atTop id (drawLaw k d) (ν xs) := by
    have ht := (panel xs).2
    refine ⟨ht.forall_aemeasurable, aemeasurable_id, ?_⟩
    simp only [Measure.map_id]
    exact ht.tendsto
  obtain ⟨law, hlaw⟩ := realize_initial_panels N hf
  have hm {m : ℕ} (xs : Fin m → Input d) : Measurable (fun (g : Input d → ℝ) i => g (xs i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (xs i)
  have hmap {m : ℕ} (xs : Fin m → Input d) :
      (law : Measure (Input d → ℝ)).map (fun g i => g (xs i)) = ν xs :=
    hlaw m xs (ν xs) (hν xs)
  refine ⟨law, ?_, ?_⟩
  · intro m xs
    refine ⟨(hν xs).forall_aemeasurable, (hm xs).aemeasurable, ?_⟩
    have he : (⟨(law : Measure (Input d → ℝ)).map (fun g i => g (xs i)), inferInstance⟩ :
        ProbabilityMeasure (Fin m → ℝ)) = ν xs := Subtype.ext (hmap xs)
    rw [he]
    have h := (hν xs).tendsto
    simp only [Measure.map_id] at h
    exact h
  · intro m xs v
    let f (y : Fin m → ℝ) := ∑ i, v i * y i
    have hfm : Measurable f := Finset.measurable_sum _ fun i _ => measurable_const.mul (measurable_pi_apply i)
    change (law : Measure (Input d → ℝ)).map (f ∘ (fun g i => g (xs i))) = _
    rw [← Measure.map_map hfm (hm xs), hmap xs]
    change ((multivariateGaussian 0 (initialCovMatrix N xs)).map WithLp.ofLp).map f = _
    rw [Measure.map_map hfm (by fun_prop)]
    change (multivariateGaussian 0 (initialCovMatrix N xs)).map
      (fun y : EuclideanSpace ℝ (Fin m) => ∑ i, v i * y i) = _
    rw [gaussian_panel_projection (panel xs).1 v]
    by_cases h : N.param.initCost (Fin.last _) = 1 / 2 <;> simp [initialCovMatrix, one_div] at h ⊢ <;> simp [h]

/-- Scalar marginals of the initial process have tight absolute values. -/
private theorem tight_initial_logit {law : ProbabilityMeasure (Input d → ℝ)}
    (hi : InitialLaw N law) (ξ : Input d) :
    Tight (drawLaw k d) (fun n z => |initialLogit N ξ n z|) := by
  have hg : Continuous (fun v : Fin 1 → ℝ => |v 0|) := (continuous_apply (0 : Fin 1)).abs
  have h := (hi 1 (fun _ => ξ)).continuous_comp hg
  let ν := (law : Measure (Input d → ℝ)).map (fun g => |g ξ|)
  letI : IsFiniteMeasure ν := by
    unfold ν
    infer_instance
  let tail (B : ℕ) := Set.Ici (B : ℝ)
  have hempty : (⋂ B, tail B) = ∅ := by
    ext x
    constructor
    · intro hx
      obtain ⟨B, hB⟩ := exists_nat_gt x
      have hle : (B : ℝ) ≤ x := Set.mem_iInter.mp hx B
      exact (not_lt_of_ge hle hB).elim
    · simp
  have htail := tendsto_measure_iInter_atTop (μ := ν) (s := tail)
    (fun _ => isClosed_Ici.measurableSet.nullMeasurableSet)
    (fun _ _ hab => Set.Ici_subset_Ici.mpr (by exact_mod_cast hab)) ⟨0, measure_ne_top ν _⟩
  rw [hempty, measure_empty] at htail
  intro δ hδ
  obtain ⟨B, hB⟩ := ((tendsto_order.1 htail).2 δ hδ).exists
  have hlim := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto h.tendsto
    (F := Set.Ici (B : ℝ)) isClosed_Ici
  have hlim' := hlim.trans_lt hB
  refine ⟨(B : ℝ), (eventually_lt_of_limsup_lt hlim').mono fun n hn => ?_⟩
  change Measure.map _ (drawLaw k d n) (Set.Ici (B : ℝ)) < δ at hn
  rw [Measure.map_apply_of_aemeasurable (h.forall_aemeasurable n) isClosed_Ici.measurableSet] at hn
  exact (measure_mono fun z (hz : (B : ℝ) < |initialLogit N ξ n z|) => hz.le).trans hn.le

/-- A continuous real function is bounded on the compact intervals controlling a tight variable. -/
private theorem tight_continuous_abs {X : Statistic k d} {g : ℝ → ℝ} (hg : Continuous g)
    (hX : Tight (drawLaw k d) (fun n z => |X n z|)) :
    Tight (drawLaw k d) (fun n z => |g (X n z)|) := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hX δ hδ
  obtain ⟨C, hC⟩ := (isCompact_Icc (a := -B) (b := B)).image (continuous_abs.comp hg) |>.bddAbove
  refine ⟨C, hB.mono fun n hn => (measure_mono ?_).trans hn⟩
  intro z (hz : C < |g (X n z)|)
  change B < |X n z|
  by_contra! h
  exact (not_lt_of_ge (hC ⟨X n z, abs_le.mp h, rfl⟩)) hz

/-- Replay a history of slopes through the same finite SGD step. -/
private def frozenRoutine (u : Routine d) (a : ℕ → ℝ) : Routine d where
  η := u.η
  sample := u.sample
  loss j x := a j * x
  diff j := (differentiable_const (a j)).mul differentiable_id
  continuousGrad j := by
    rw [deriv_const_mul_id']
    exact continuous_const

/-- The state depends on each loss section only through the slope it supplied. -/
private lemma state_replay (u : Routine d) {n : ℕ} (z : Draw k d n) (t : ℕ) :
    state N (frozenRoutine u (fun j => predictionGradient N u j n z)) t z = state N u t z := by
  induction t with
  | zero => rfl
  | succ t ih =>
      change (state N _ t z).step N.act N.param _ t = (state N u t z).step N.act N.param u t
      rw [ih]
      simp only [Weights.step, frozenRoutine, deriv_const_mul_id', predictionGradient, logits]

/-- Interpolate the last rank-one update by varying its loss slope. -/
private def slopeWeights {n : ℕ} (u : Routine d) (t : ℕ) (w : Weights k d n) (v : ℝ) :=
  w.step N.act N.param (frozenRoutine u (fun _ => v)) t

/-- The final update is evaluated at a free scalar while its incoming weights stay fixed. -/
private def slopeResponse {n : ℕ} (u : Routine d) (t : ℕ) (ξ : Input d) (w : Weights k d n)
    (v : ℝ) := (slopeWeights N u t w v).f N.act ξ

/-- The readout block pairs the query and training features at their respective weights. -/
private def readoutGram {n : ℕ} (w w' : Weights k d n) (ξ ζ : Input d) : ℝ :=
  widthScale n (N.param.stepCost (Fin.last _)) *
    dotProduct (w.x N.act ξ (Fin.last k)) (w'.x N.act ζ (Fin.last k))

/-- Pair the trial readout with the directional derivative of its last feature row. -/
private def hiddenSlopeTerm {n : ℕ} (u : Routine d) (t : ℕ) (ξ : Input d)
    (w : Weights k d n) (v : ℝ) :=
  let W := slopeWeights N u t w
  dotProduct (W v).readout (fun i => deriv (fun a => (W a).x N.act ξ (Fin.last k) i) v)

/-- The product rule splits the exact first variation into the readout and hidden terms. -/
private lemma slopeResponse_hasDerivAt {n : ℕ} (hφ : Differentiable ℝ N.act) (u : Routine d)
    (t : ℕ) (ξ : Input d) (w : Weights k d n) (v : ℝ) :
    HasDerivAt (slopeResponse N u t ξ w)
      (-u.η * readoutGram N (slopeWeights N u t w v) w ξ (u.sample t) +
        hiddenSlopeTerm N u t ξ w v) v := by
  let W := slopeWeights N u t w
  let x (a : ℝ) := (W a).x N.act ξ (Fin.last k)
  let y := w.x N.act (u.sample t) (Fin.last k)
  let q := widthScale n (N.param.stepCost (Fin.last _))
  have hu (i j) : Differentiable ℝ (fun a => (W a).input i j) := by
    simp only [W, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id']
    fun_prop
  have hw (l i j) : Differentiable ℝ (fun a => (W a).hidden l i j) := by
    simp only [W, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id']
    fun_prop
  have hh (l : Layer k) : ∀ i, Differentiable ℝ (fun a => (W a).h N.act ξ l i) := by
    induction l using Fin.induction
    · intro i
      simp only [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply]
      exact (Differentiable.fun_sum (u := Finset.univ) fun j _ =>
        (hu i j).mul_const (ξ j)).mul_const _
    · rename_i l ih
      intro i
      simp only [Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one]
      exact Differentiable.fun_sum fun j _ => (hw l i j).mul (hφ.comp (ih j))
  let dx (i : Fin n) := deriv (fun a => x a i) v
  have hx (i : Fin n) : HasDerivAt (fun a => x a i) (dx i) v :=
    ((hφ.comp (hh (Fin.last k) i)) v).hasDerivAt
  have hv (i : Fin n) : HasDerivAt (fun a => (W a).readout i) (-(u.η * q) * y i) v := by
    have h := (((hasDerivAt_id v).const_mul (u.η * q)).mul_const (y i)).const_sub (w.readout i)
    simp only [W, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id', q, y,
      zero_sub, neg_mul]
    convert h using 1
    · rfl
    · ring
  have hsum := HasDerivAt.fun_sum (u := Finset.univ)
    (fun (i : Fin n) _ => (hv i).fun_mul (hx i))
  have hcoef : (∑ i, ((-(u.η * q) * y i) * x v i + (W v).readout i * dx i)) =
      -u.η * readoutGram N (W v) w ξ (u.sample t) + hiddenSlopeTerm N u t ξ w v := by
    rw [Finset.sum_add_distrib]
    refine congrArg₂ (· + ·) ?_ rfl
    change (∑ i, (-(u.η * q) * y i) * x v i) = -u.η * (q * ∑ i, x v i * y i)
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  change HasDerivAt (fun a => (W a).f N.act ξ) _ v
  simp only [Weights.f, Ops.linear_apply, mul_one]
  rw [← hcoef]
  exact hsum

/-- Control the two row contractions separately over a bounded box of prescribed slopes. -/
private def controlsSlopes (u : Routine d) (t : ℕ) (ξ : Input d) (B e : ℝ) {n : ℕ}
    (z : Draw k d n) : Prop :=
  ∀ a : ℕ → ℝ, (∀ j < t, |a j| ≤ B) → ∀ v : ℝ, |v| ≤ B →
    let w := state N (frozenRoutine u a) t z
    let w₀ := initWeights N.param z
    let O := readoutGram N w₀ w₀ ξ (u.sample t)
    |u.η * (O - readoutGram N (slopeWeights N u t w v) w ξ (u.sample t))| +
      |hiddenSlopeTerm N u t ξ w v + u.η * (finiteTangent N ξ (u.sample t) n z - O)| ≤ e

/-- The input block has fixed fan-in and each subsequent block reads the previous feature row. -/
private def mixedInputGram {n : ℕ} (w w' : Weights k d n) (ξ ζ : Input d) (l : Layer k) : ℝ :=
  Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
    (fun j => dotProduct (w.x N.act ξ j.castSucc) (w'.x N.act ζ j.castSucc)) l

/-- Each rank-one hidden update pairs two adjoints and two inputs at their respective weights. -/
private def mixedBodyGram {n : ℕ} (w w' : Weights k d n) (ξ ζ : Input d) : ℝ :=
  ∑ l : Layer k, widthScale n (N.param.stepCost l.castSucc) *
    dotProduct (w.back N.act ξ l) (w'.back N.act ζ l) * mixedInputGram N w w' ξ ζ l

/-- Differentiate the trial forward sweep and telescope it against the trial adjoints. -/
private lemma hiddenSlopeTerm_eq {n : ℕ} (hφ : Differentiable ℝ N.act) (u : Routine d)
    (t : ℕ) (ξ : Input d) (w : Weights k d n) (v : ℝ) :
    hiddenSlopeTerm N u t ξ w v =
      -u.η * mixedBodyGram N (slopeWeights N u t w v) w ξ (u.sample t) := by
  classical
  let W := slopeWeights N u t w
  let ζ := u.sample t
  let rate (l : Layer k) := u.η * widthScale n (N.param.stepCost l.castSucc)
  let gate (l : Layer k) (i : Fin n) := deriv N.act ((W v).h N.act ξ l i)
  let src (l : Layer k) (i : Fin n) :=
    -rate l * w.back N.act ζ l i * mixedInputGram N (W v) w ξ ζ l
  let dh : Layer k → Fin n → ℝ := Fin.induction (motive := fun _ => Fin n → ℝ) (src 0)
    (fun j prev i => src j.succ i +
      ∑ p, (W v).hidden j i p * (gate j.castSucc p * prev p))
  have derivEntry (b a : ℝ) : HasDerivAt (fun y : ℝ => b - a * y) (-a) v := by
    simpa using ((hasDerivAt_id v).const_mul a).const_sub b
  have hd (l : Layer k) (i : Fin n) : HasDerivAt (fun y => (W y).h N.act ξ l i) (dh l i) v := by
    induction l using Fin.induction generalizing i
    · have hu (p : Fin d) : HasDerivAt (fun y => (W y).input i p)
          (-rate 0 * w.back N.act ζ 0 i * ζ p * (1 / Real.sqrt d)) v := by
        convert derivEntry (w.input i p) (rate 0 * w.back N.act ζ 0 i * ζ p * (1 / Real.sqrt d)) using 1
        · funext y
          simp only [W, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id', rate, ζ]
          ring
        · ring
      have h := (HasDerivAt.fun_sum (u := Finset.univ) fun p _ => (hu p).mul_const (ξ p)).mul_const
        (1 / Real.sqrt d)
      have hfan : (1 / Real.sqrt (d : ℝ)) * (1 / Real.sqrt d) = 1 / (d : ℝ) := by
        simp only [one_div, ← _root_.mul_inv_rev, Real.mul_self_sqrt (Nat.cast_nonneg d)]
      have hcoef : (∑ p, (-rate 0 * w.back N.act ζ 0 i * ζ p * (1 / Real.sqrt d)) * ξ p) *
          (1 / Real.sqrt d) = src 0 i := by
        simp only [src, mixedInputGram, Fin.cases_zero, Training.gram, div_eq_mul_inv, one_mul,
          Finset.sum_mul, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro p _
        have hf : (Real.sqrt (d : ℝ))⁻¹ * (Real.sqrt (d : ℝ))⁻¹ = (d : ℝ)⁻¹ := by
          simpa only [one_div] using hfan
        calc
          _ = (-rate 0 * w.back N.act ζ 0 i * ζ p * ξ p) *
              ((Real.sqrt (d : ℝ))⁻¹ * (Real.sqrt (d : ℝ))⁻¹) := by ring
          _ = _ := by
            rw [hf]
            ring
      rw [hcoef] at h
      simpa only [Weights.h, Fin.induction_zero, dh, Training.hid, Ops.linear_apply] using h
    · rename_i j ih
      have hx (p : Fin n) : HasDerivAt (fun y => (W y).x N.act ξ j.castSucc p)
          (gate j.castSucc p * dh j.castSucc p) v :=
        (hφ ((W v).h N.act ξ j.castSucc p)).hasDerivAt.comp v (ih p)
      have hw (p : Fin n) : HasDerivAt (fun y => (W y).hidden j i p)
          (-rate j.succ * w.back N.act ζ j.succ i * w.x N.act ζ j.castSucc p) v := by
        convert derivEntry (w.hidden j i p)
          (rate j.succ * w.back N.act ζ j.succ i * w.x N.act ζ j.castSucc p) using 1
        · funext y
          simp only [W, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id', rate, ζ]
          ring
        · ring
      have h := HasDerivAt.fun_sum (u := Finset.univ) fun p _ => (hw p).fun_mul (hx p)
      have hcoef : (∑ p, (-rate j.succ * w.back N.act ζ j.succ i * w.x N.act ζ j.castSucc p *
          (W v).x N.act ξ j.castSucc p + (W v).hidden j i p * (gate j.castSucc p * dh j.castSucc p))) =
          dh j.succ i := by
        rw [Finset.sum_add_distrib]
        change _ = src j.succ i + _
        congr 1
        simp only [src, mixedInputGram, Fin.cases_succ, dotProduct, Finset.mul_sum]
        exact Finset.sum_congr rfl fun p _ => by ring
      rw [hcoef] at h
      simpa only [Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one, Weights.x] using h
  let b := (W v).back N.act ξ
  let A (l : Layer k) := dotProduct (b l) (dh l)
  let J (l : Layer k) := dotProduct (b l) (src l)
  have hzero : A 0 = J 0 := rfl
  have hsucc (j : Fin k) : A j.succ = J j.succ + A j.castSucc := by
    change (∑ i, b j.succ i * (src j.succ i +
      ∑ p, (W v).hidden j i p * (gate j.castSucc p * dh j.castSucc p))) = _
    simp only [mul_add, Finset.sum_add_distrib]
    refine congrArg₂ (· + ·) rfl ?_
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro p _
    have hb : b j.castSucc p = (∑ i, b j.succ i * (W v).hidden j i p) * gate j.castSucc p := by
      simp only [b, Weights.back, Fin.reverseInduction_castSucc, Ops.linearT_apply, mul_one, gate]
    change _ = b j.castSucc p * dh j.castSucc p
    rw [hb]
    simp only [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have htel : A (Fin.last k) = ∑ l, J l := by
    have h := (Fin.sum_univ_castSucc A).symm.trans (Fin.sum_univ_succ A)
    simp only [hsucc, Finset.sum_add_distrib, hzero] at h
    rw [Fin.sum_univ_succ J]
    linarith
  calc
    hiddenSlopeTerm N u t ξ w v = A (Fin.last k) := by
      show dotProduct _ _ = dotProduct _ _
      unfold dotProduct
      apply Finset.sum_congr rfl
      intro i _
      have hx := (hφ ((W v).h N.act ξ (Fin.last k) i)).hasDerivAt.comp v (hd (Fin.last k) i)
      have he : deriv (fun y => (W y).x N.act ξ (Fin.last k) i) v =
          gate (Fin.last k) i * dh (Fin.last k) i := hx.deriv
      change (W v).readout i * deriv (fun y => (W y).x N.act ξ (Fin.last k) i) v = _
      rw [he]
      simp only [b, Weights.back, Fin.reverseInduction_last, gate, mul_assoc]
    _ = ∑ l, J l := htel
    _ = _ := by
      unfold mixedBodyGram
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro l _
      simp only [J, src, dotProduct, rate, Finset.mul_sum, Finset.sum_mul, W, b, ζ]
      exact Finset.sum_congr rfl fun i _ => by ring

open NoRank.Initial in
/-- Moving just the last register by a vanishing amount is harmless uniformly on a compact cube. -/
private lemma uniform_snoc_gap {m : ℕ} {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    {ν : ∀ n, Measure (X n)} {T : ∀ n, (Fin (m + 1) → ℝ) → X n → ℝ}
    {F : (Fin (m + 1) → ℝ) → ℝ} (h : UniformLimit ν T F) {τ : ℕ → ℝ}
    (hτ : Tendsto τ atTop (𝓝 0)) {R ε : ℝ} (hR : 0 ≤ R) (hε : 0 < ε) :
    Tendsto (fun n => ν n {z | ∃ c : Fin m → ℝ, ‖c‖ ≤ R ∧
      ε < |T n (Fin.snoc c (τ n)) z - T n (Fin.snoc c 0) z|}) atTop (𝓝 0) := by
  let η := ε / 3
  have hη : 0 < η := div_pos hε (by norm_num)
  have hcompact := isCompact_closedBall (0 : Fin (m + 1) → ℝ) (R + 1)
  obtain ⟨δ, hδ, hmod⟩ := Metric.uniformContinuousOn_iff_le.1
    (hcompact.uniformContinuousOn_of_continuous h.1.continuousOn) η hη
  have hbad := ENNReal.tendsto_atTop_zero_of_tsum_ne_top (h.2 (R + 1) (by linarith) η hη)
  have habs : Tendsto (fun n => |τ n|) atTop (𝓝 0) := by simpa only [abs_zero] using hτ.abs
  rw [ENNReal.tendsto_nhds_zero] at hbad ⊢
  intro γ hγ
  filter_upwards [hbad γ hγ, habs.eventually (gt_mem_nhds (lt_min hδ one_pos))] with n hn ht
  refine (measure_mono ?_).trans hn
  rintro z ⟨c, hc, hfail⟩
  by_contra hgood
  have near (x : Fin (m + 1) → ℝ) (hx : ‖x‖ ≤ R + 1) : |T n x z - F x| ≤ η :=
    le_of_not_gt fun hlt => hgood ⟨x, hx, hlt⟩
  let x : Fin (m + 1) → ℝ := Fin.snoc c (τ n)
  let y : Fin (m + 1) → ℝ := Fin.snoc c 0
  have hx : ‖x‖ ≤ R + 1 := (Limits.norm_snoc_le c (τ n)).trans
    (add_le_add hc (ht.le.trans (min_le_right _ _)))
  have hy : ‖y‖ ≤ R + 1 := (Limits.norm_snoc_le c 0).trans
    (by simpa only [abs_zero, add_zero] using hc.trans (le_add_of_nonneg_right zero_le_one))
  have hd : dist x y ≤ δ := by
    rw [dist_eq_norm]
    exact (Limits.norm_snoc_sub_right c (τ n) 0).trans
      (by simpa only [sub_zero] using ht.le.trans (min_le_left _ _))
  have hf : |F x - F y| ≤ η := by
    simpa only [Real.dist_eq] using hmod x (mem_closedBall_zero_iff.2 hx) y (mem_closedBall_zero_iff.2 hy) hd
  have h₁ := near x hx
  have h₂ := near y hy
  have h₃ := abs_sub_le (T n x z) (F x) (T n y z)
  have h₄ := abs_sub_le (F x) (F y) (T n y z)
  rw [abs_sub_comm (F y) (T n y z)] at h₄
  change ε < |T n x z - T n y z| at hfail
  dsimp only [η] at h₁ h₂ hf
  linarith

/-- The free-slope program reads empirical means and nonnegative powers of the width. -/
private def normalizedBlockGram {n : ℕ} (body : Bool) (w w' : Weights k d n) (ξ ζ : Input d) : ℝ :=
  let q := N.param.stepCost (Fin.last _)
  let m := min (N.param.initCost (Fin.last _)) q
  if body then
    ∑ l : Layer k, widthScale n (m + N.param.layerR l - 1) *
      Training.gram (fun i => widthScale n (-m) * w.back N.act ξ l i)
        (fun i => widthScale n (-m) * w'.back N.act ζ l i) *
      Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
        (fun j => Training.gram (w.x N.act ξ j.castSucc) (w'.x N.act ζ j.castSucc)) l
  else widthScale n (q - 1) * Training.gram (w.x N.act ξ (Fin.last k)) (w'.x N.act ζ (Fin.last k))

/-- The finite fan-ins give the hidden power min(s,q)+layerR−1 and the readout power q−1. -/
private lemma normalizedBlockGram_eq {n : ℕ} (hn : 0 < n) (body : Bool) (w w' : Weights k d n)
    (ξ ζ : Input d) :
    normalizedBlockGram N body w w' ξ ζ = (if body then mixedBodyGram N else readoutGram N) w w' ξ ζ := by
  let q := N.param.stepCost (Fin.last _)
  let m := min (N.param.initCost (Fin.last _)) q
  have hmean (x y : Fin n → ℝ) : Training.gram x y = widthScale n 1 * dotProduct x y := by
    simp only [Training.gram, dotProduct, div_eq_inv_mul, widthScale, Real.rpow_neg_one]
  cases body with
  | false =>
    change widthScale n (q - 1) * Training.gram _ _ = widthScale n q * dotProduct _ _
    exact widthScale_mean hn q _
  | true =>
    show ∑ l : Layer k, _ = ∑ l : Layer k, _
    apply Finset.sum_congr rfl
    intro l _
    let fan := 1 - AbcParam.firstIndicator l
    have hfan : Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
        (fun j => Training.gram (w.x N.act ξ j.castSucc) (w'.x N.act ζ j.castSucc)) l =
        widthScale n fan * mixedInputGram N w w' ξ ζ l := by
      dsimp only [fan]
      cases l using Fin.cases with
      | zero => simp [AbcParam.firstIndicator, mixedInputGram, widthScale]
      | succ j =>
        simpa [AbcParam.firstIndicator, mixedInputGram] using hmean
          (w.x N.act ξ j.castSucc) (w'.x N.act ζ j.castSucc)
    have he : (m + N.param.layerR l - 1) + (1 - 2 * m) + fan = N.param.stepCost l.castSucc := by
      dsimp only [fan, m, q, AbcParam.layerR, AbcParam.bodyCost]
      ring
    have hcoef := congrArg (widthScale n) he
    rw [widthScale_add hn, widthScale_add hn] at hcoef
    rw [gram_in_readout_units hn, hfan, ← hcoef]
    ring

open NoRank.Initial in
/-- Encode a signed mixed-Gram change at two settings of one scalar on the same finite draw. -/
private lemma frozen_gram_encoding (hφ : Smooth N.act) (hi : N.param.InitStable)
    (u : Routine d) (t : ℕ) (ξ : Input d) {B α : ℝ} (hB : 0 < B) (hα : 0 < α)
    (hq : 1 ≤ N.param.stepCost (Fin.last _)) (hrow : ∀ l, α ≤ N.param.layerR l)
    (hbody : ∀ l, 0 ≤ min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)) +
      N.param.layerR l - 1)
    (hchart : α ≤ N.param.stepCost (Fin.last _) -
        min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)) ∨
      ∀ l, α ≤ min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)) +
        N.param.layerR l - 1) :
    ∃ (m H : ℕ) (P : Program k (d + 1) (m + 1)) (o : Readout (m + 1) (d + 1) H) (R : ℝ),
      0 ≤ R ∧ (∀ j < H, Joint (P.input j)) ∧ (∀ j ≤ H, Joint (P.ψ j)) ∧ o.Regular ∧
      ∀ n, 0 < n → ∀ (a : ℕ → ℝ), (∀ j < t, |a j| ≤ B) → ∀ v : ℝ, |v| ≤ B →
        ∀ body : Bool, ∃ c : Fin m → ℝ, ‖c‖ ≤ R ∧ ∀ z : Draw k d n,
          let w := state N (frozenRoutine u a) t z
          let w₀ := initWeights N.param z
          let G := normalizedBlockGram N (n := n) body
          P.eval o (Fin.snoc c (widthScale n α)) z - P.eval o (Fin.snoc c 0) z =
            u.η * (G w₀ w₀ ξ (u.sample t) - G (slopeWeights N u t w v) w ξ (u.sample t)) := by
  -- Use the slopes, the block selector, and nonnegative width powers as free registers.
  -- Normalize adjoints by n^-min(s,q). Expanding rank-one updates makes each hidden matrix
  -- correction a row times an empirical Gram with coefficient n^-layerR. Factor n^-α
  -- from those corrections. In the first chart also factor it from n^-(q-min(s,q))
  -- in the trained readout. Setting the register to zero then restores the original rows.
  -- In the second chart factor it from each n^-(min(s,q)+layerR-1) multiplying the
  -- difference of hidden blocks. Those blocks vanish at zero even if the adjoints move.
  -- The readout block uses the unchanged n^-(q-1) times the mixed feature Gram in both charts.
  sorry

/-- The mixed prediction-gradient Gram stays at initialization on a fixed slope box [MP:675–724]. -/
private lemma frozen_slope_variation (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) (u : Routine d) (t : ℕ) (ξ : Input d) {B e : ℝ}
    (hB : 0 < B) (he : 0 < e) :
    Tendsto (fun n => drawLaw k d n {z | ¬ controlsSlopes N u t ξ B e z}) atTop (𝓝 0) := by
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let r := N.param.r
  have hmin (l : Layer k) : r ≤ N.param.layerR l := Finset.inf'_le _ (Finset.mem_univ l)
  have hq : 1 ≤ q := hp.2.2.1
  have hs : 1 ≤ s + r := hp.2.2.2
  have hbody (l : Layer k) : 0 ≤ min s q + N.param.layerR l - 1 := by
    rcases le_total s q with h | h
    · rw [min_eq_left h]
      linarith [hmin l]
    · rw [min_eq_right h]
      linarith [hmin l, show 0 < r from hr]
  obtain ⟨α, hα, har, hchart⟩ : ∃ α : ℝ, 0 < α ∧ α ≤ r ∧
      (α ≤ q - min s q ∨ ∀ l, α ≤ min s q + N.param.layerR l - 1) := by
    by_cases h : s < q
    · refine ⟨min r (q - s), lt_min hr (sub_pos.mpr h), min_le_left _ _, Or.inl ?_⟩
      rw [min_eq_left h.le]
      exact min_le_right _ _
    · refine ⟨r, hr, le_rfl, Or.inr fun l => ?_⟩
      rw [min_eq_right (le_of_not_gt h)]
      linarith [hmin l]
  obtain ⟨m, H, P, o, R, hR, hP, hψ, ho, henc⟩ := frozen_gram_encoding N hφ hp.1 u t ξ hB hα hq
    (fun l => har.trans (hmin l)) hbody hchart
  have hlaw (n : ℕ) : drawLaw k d n = IV.ivLaw k n (0 : Fin (d + 1) → ℝ) 1 := by
    simpa only [widthLaw, Measure.infinitePi_map_eval] using (widthLaw_gaussianDraws k d).law n
  have hcube : NoRank.Initial.UniformLimit (drawLaw k d) (fun _ c z => P.eval o c z) (P.limit 0 1 o) := by
    simpa only [show drawLaw k d = (fun n => IV.ivLaw k n (0 : Fin (d + 1) → ℝ) 1) from funext hlaw]
      using NoRank.Initial.iv_readout_uniform P 0 1 hP hψ o ho
  have hτ : Tendsto (fun n : ℕ => widthScale n α) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hα).comp tendsto_natCast_atTop_atTop
  have hbad := uniform_snoc_gap hcube hτ hR (half_pos he)
  rw [ENNReal.tendsto_nhds_zero] at hbad ⊢
  intro δ hδ
  filter_upwards [hbad δ hδ, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  refine (measure_mono ?_).trans hn
  intro z hz
  by_contra hgood
  apply hz
  intro a ha v hv
  let w := state N (frozenRoutine u a) t z
  let w₀ := initWeights N.param z
  let W := slopeWeights N u t w v
  have block (body : Bool) :
      let G := if body then mixedBodyGram N (n := n) else readoutGram N (n := n)
      |u.η * (G w₀ w₀ ξ (u.sample t) - G W w ξ (u.sample t))| ≤ e / 2 := by
    obtain ⟨c, hc, hread⟩ := henc n hnpos a ha v hv body
    have hblock := hread z
    simp only [normalizedBlockGram_eq N hnpos] at hblock
    intro G
    have h : |P.eval o (Fin.snoc c (widthScale n α)) z - P.eval o (Fin.snoc c 0) z| ≤ e / 2 :=
      le_of_not_gt fun hlt => hgood ⟨c, hc, hlt⟩
    rw [hblock] at h
    exact h
  let O := readoutGram N w₀ w₀ ξ (u.sample t)
  have hk : finiteTangent N ξ (u.sample t) n z - O = mixedBodyGram N w₀ w₀ ξ (u.sample t) := by
    change O + mixedBodyGram N w₀ w₀ ξ (u.sample t) - O = _
    ring
  change |u.η * (O - readoutGram N W w ξ (u.sample t))| +
    |hiddenSlopeTerm N u t ξ w v + u.η * (finiteTangent N ξ (u.sample t) n z - O)| ≤ e
  rw [hiddenSlopeTerm_eq N hφ.1, hk]
  have hsplit : -u.η * mixedBodyGram N W w ξ (u.sample t) + u.η * mixedBodyGram N w₀ w₀ ξ (u.sample t) =
      u.η * (mixedBodyGram N w₀ w₀ ξ (u.sample t) - mixedBodyGram N W w ξ (u.sample t)) := by ring
  rw [hsplit]
  exact (add_le_add (block false) (block true)).trans_eq (add_halves e)

/-- Integrating the derivative error over the current scalar step costs at most its length. -/
private lemma slope_error_bound {F : ℝ → ℝ} {x B e K : ℝ} (hx : |x| ≤ B)
    (hF : ∀ v, |v| ≤ B → ∃ D : ℝ, HasDerivAt F D v ∧ |D + K| ≤ e) :
    |F x - F 0 + K * x| ≤ e * |x| := by
  let G (v : ℝ) := F v + K * v
  have hd (v : ℝ) (hv : v ∈ Set.Icc (-B) B) :
      DifferentiableAt ℝ G v ∧ ‖deriv G v‖ ≤ e := by
    obtain ⟨D, hD, hle⟩ := hF v (abs_le.mpr hv)
    have hK : HasDerivAt (fun y : ℝ => K * y) K v := hasDerivAt_const_mul K
    have hG : HasDerivAt G (D + K) v := hD.add hK
    exact ⟨hG.differentiableAt, by simpa only [hG.deriv, Real.norm_eq_abs] using hle⟩
  have h0 : (0 : ℝ) ∈ Set.Icc (-B) B := by
    have hB := (abs_nonneg x).trans hx
    exact ⟨neg_nonpos.mpr hB, hB⟩
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := G) (s := Set.Icc (-B) B)
    (fun v hv => (hd v hv).1) (fun v hv => (hd v hv).2)
    (convex_Icc (-B) B) h0 (abs_le.mp hx)
  calc
    |F x - F 0 + K * x| = ‖G x - G 0‖ := by
      rw [Real.norm_eq_abs]
      congr 1
      dsimp [G]
      ring
    _ ≤ e * |x| := by simpa only [sub_zero, Real.norm_eq_abs] using h

/-- Tight scalar histories allow the uniform derivative estimate to be evaluated on feedback. -/
private lemma linearization_of_tight_slopes (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) (u : Routine d) (t : ℕ) (ξ : Input d)
    (hχ : ∀ j ≤ t, Tight (drawLaw k d) (fun n z => |predictionGradient N u j n z|)) :
    CvP (drawLaw k d) (fun n z => logits N u (t+1) ξ n z - logits N u t ξ n z +
      u.η * finiteTangent N ξ (u.sample t) n z * predictionGradient N u t n z) 0 := by
  let S : Statistic k d := fun n z => ∑ j ∈ Finset.range (t+1), |predictionGradient N u j n z|
  have hS : Tight (drawLaw k d) S := Tight.sum (Finset.range (t+1))
    (Y := fun j n z => |predictionGradient N u j n z|)
    (fun j hj => hχ j (Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)))
  intro ε hε
  simp only [sub_zero]
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  have hhalf := ENNReal.half_pos hδ.ne'
  obtain ⟨A, hA⟩ := hS (δ/2) hhalf
  let B := max A 1
  have hB : 0 < B := zero_lt_one.trans_le (le_max_right _ _)
  let e := (ε / 2) / B
  have he : 0 < e := div_pos (half_pos hε) hB
  have hbad := ENNReal.tendsto_nhds_zero.1 (frozen_slope_variation N hφ hp hr u t ξ hB he)
    (δ/2) hhalf
  filter_upwards [hA, hbad] with n hnA hnBad
  refine (measure_mono (t := {z | A < S n z} ∪ {z | ¬ controlsSlopes N u t ξ B e z}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hnA hnBad).trans_eq (ENNReal.add_halves δ)))
  intro z hz
  by_cases hout : A < S n z
  · exact Or.inl hout
  right
  intro hgood
  let a (j : ℕ) := predictionGradient N u j n z
  have ha (j : ℕ) (hj : j ≤ t) : |a j| ≤ B :=
    (Finset.single_le_sum (f := fun i => |a i|) (fun i _ => abs_nonneg _)
      (Finset.mem_range.mpr (Nat.lt_succ_of_le hj))).trans
      ((le_of_not_gt hout).trans (le_max_left _ _))
  let F := slopeResponse N u t ξ (state N u t z)
  have hF (v : ℝ) (hv : |v| ≤ B) : ∃ D : ℝ, HasDerivAt F D v ∧
      |D + u.η * finiteTangent N ξ (u.sample t) n z| ≤ e := by
    let w := state N u t z
    let w₀ := initWeights N.param z
    let O := readoutGram N w₀ w₀ ξ (u.sample t)
    let A := readoutGram N (slopeWeights N u t w v) w ξ (u.sample t)
    let H := hiddenSlopeTerm N u t ξ w v
    let K := finiteTangent N ξ (u.sample t) n z
    have hc : |u.η * (O - A)| + |H + u.η * (K - O)| ≤ e := by
      simpa only [a, state_replay] using hgood a (fun j hj => ha j hj.le) v hv
    refine ⟨-u.η * A + H, slopeResponse_hasDerivAt N hφ.1 u t ξ w v, ?_⟩
    change |-u.η * A + H + u.η * K| ≤ e
    rw [show -u.η * A + H + u.η * K = u.η * (O - A) + (H + u.η * (K - O)) by ring]
    exact (abs_add_le _ _).trans hc
  have h0 : F 0 = logits N u t ξ n z := by
    simp only [F, slopeResponse, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id', deriv_const, mul_zero,
      zero_mul, sub_zero, logits]
  have h1 : F (a t) = logits N u (t+1) ξ n z := by
    change F (a t) = ((state N u t z).step N.act N.param u t).f N.act ξ
    simp only [F, slopeResponse, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id',
      a, predictionGradient, logits]
  have hbound := slope_error_bound (ha t le_rfl) hF
  rw [h0, h1] at hbound
  have hsmall : e * |a t| < ε := calc
    e * |a t| ≤ e * B := mul_le_mul_of_nonneg_left (ha t le_rfl) he.le
    _ = ε / 2 := div_mul_cancel₀ _ hB.ne'
    _ < ε := half_lt_self hε
  exact (not_lt_of_ge hz) (hbound.trans_lt hsmall)

/-- Freeze the loss slopes on a compact scalar set before linearizing the forward trace [MP:675–724]. -/
theorem tangent_linearization (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r)
    (u : Routine d) (t : ℕ) (ξ : Input d) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => drawLaw k d n {z | ε ≤ |logits N u (t+1) ξ n z - logits N u t ξ n z +
      u.η * finiteTangent N ξ (u.sample t) n z * predictionGradient N u t n z|}) atTop (𝓝 0) := by
  obtain ⟨law, hi, _⟩ := initial_law N hφ hp.1
  obtain ⟨_, _, hPL⟩ := hφ.2 (deriv N.act) (by simp)
  have hd : Continuous (deriv N.act) :=
    hPL.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hK (x y : Input d) : Tight (drawLaw k d) (fun n z => |finiteTangent N x y n z|) := by
    have h := cvp_of_width_limit (finite_tangent_limit N hφ hp hr x y)
      (fun n => (continuous_finite_tangent N x y n hφ.1.continuous hd).measurable)
    exact Soundness.tight_of_cvP (h.comp abs continuous_abs.continuousAt)
  have htight (j : ℕ) : ∀ x, Tight (drawLaw k d) (fun n z => |logits N u j x n z|) := by
    induction j using Nat.strong_induction_on with
    | h j ih =>
      cases j with
      | zero => exact tight_initial_logit N hi
      | succ j =>
        intro x
        have hχ (i : ℕ) (hi : i ≤ j) : Tight (drawLaw k d)
            (fun n z => |predictionGradient N u i n z|) :=
          tight_continuous_abs (u.continuousGrad i) (ih i (Nat.lt_succ_of_le hi) (u.sample i))
        let P : Statistic k d := fun n z => u.η * finiteTangent N x (u.sample j) n z *
          predictionGradient N u j n z
        let R : Statistic k d := fun n z => logits N u (j+1) x n z - logits N u j x n z + P n z
        have hR : CvP (drawLaw k d) R 0 := linearization_of_tight_slopes N hφ hp hr u j x hχ
        have hP := ((hK x (u.sample j)).mul (hχ j le_rfl) (fun _ _ => abs_nonneg _)).const_mul
          (abs_nonneg u.η)
        have herr := Soundness.tight_of_cvP (hR.comp abs continuous_abs.continuousAt)
        refine Tight.mono (Eventually.of_forall fun n z => ?_)
          (((ih j (Nat.lt_succ_self j) x).add hP).add herr)
        have heq : logits N u (j+1) x n z = (logits N u j x n z + -(P n z)) + R n z := by
          dsimp only [R]
          ring
        calc
          |logits N u (j+1) x n z| = |(logits N u j x n z + -(P n z)) + R n z| := congrArg abs heq
          _ ≤ (|logits N u j x n z| + |-(P n z)|) + |R n z| :=
            (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
          _ = _ := by simp only [P, abs_neg, abs_mul, mul_assoc]
  have h := linearization_of_tight_slopes N hφ hp hr u t ξ
    (fun j _ => tight_continuous_abs (u.continuousGrad j) (htight j (u.sample j)))
  simpa only [sub_zero] using h ε hε

/-- A vanishing factor times a bounded-in-probability factor still vanishes. -/
private theorem cvp_zero_mul_tight {X Y : Statistic k d} (hX : CvP (drawLaw k d) X 0)
    (hY : Tight (drawLaw k d) (fun n z => |Y n z|)) :
    CvP (drawLaw k d) (fun n z => X n z * Y n z) 0 := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  have hhalf : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hB⟩ := hY _ hhalf
  let C := max B 1
  have hC : 0 < C := zero_lt_one.trans_le (le_max_right _ _)
  have hsmall := ENNReal.tendsto_nhds_zero.1 (hX (ε / C) (div_pos hε hC)) (δ / 2) hhalf
  simp only [sub_zero] at hsmall ⊢
  filter_upwards [hB, hsmall] with n hnB hnX
  refine (measure_mono (t := {z | B < |Y n z|} ∪ {z | ε / C ≤ |X n z|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hnB hnX).trans_eq (ENNReal.add_halves δ)))
  intro z (hz : ε ≤ |X n z * Y n z|)
  by_contra hz'
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hz'
  have hYle : |Y n z| ≤ C := hz'.1.trans (le_max_left _ _)
  rw [abs_mul] at hz
  exact (not_lt_of_ge hz) ((mul_le_mul_of_nonneg_left hYle (abs_nonneg _)).trans_lt
    ((mul_lt_mul_of_pos_right hz'.2 hC).trans_eq (div_mul_cancel₀ _ hC.ne')))

/-- The first-order logit increment on the executed trajectory [MP:675–765, thm:kerneldynamics]. -/
theorem positive_r_residual (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r) :
    KernelResidual N (tangentKernel N) := by
  have hcφ := hφ.1.continuous
  obtain ⟨_, _, hPL⟩ := hφ.2 (deriv N.act) (by simp)
  have hdφ : Continuous (deriv N.act) :=
    hPL.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  obtain ⟨law, hi, _⟩ := initial_law N hφ hp.1
  have hK (ξ ζ : Input d) : CvP (drawLaw k d) (finiteTangent N ξ ζ) (tangentKernel N ξ ζ) :=
    cvp_of_width_limit (finite_tangent_limit N hφ hp hr ξ ζ)
      (fun n => (continuous_finite_tangent N ξ ζ n hcφ hdφ).measurable)
  refine ⟨fun u t ξ n => (continuous_logits N u t ξ n hcφ hdφ).measurable.aemeasurable, ?_⟩
  intro u
  let R (t : ℕ) (ξ : Input d) : Statistic k d := fun n z =>
    logits N u (t + 1) ξ n z - logits N u t ξ n z +
      u.η * finiteTangent N ξ (u.sample t) n z * predictionGradient N u t n z
  have hR (t : ℕ) (ξ : Input d) : CvP (drawLaw k d) (R t ξ) 0 := by
    intro ε hε
    simpa only [R, sub_zero] using tangent_linearization N hφ hp hr u t ξ ε hε
  have hlog (t : ℕ) : ∀ ξ, Tight (drawLaw k d) (fun n z => |logits N u t ξ n z|) := by
    induction t with
    | zero => exact tight_initial_logit N hi
    | succ t ih =>
        intro ξ
        have hg := tight_continuous_abs (u.continuousGrad t) (ih (u.sample t))
        have hk := Soundness.tight_of_cvP ((hK ξ (u.sample t)).comp abs continuous_abs.continuousAt)
        have hstep := (hk.mul hg fun _ _ => abs_nonneg _).const_mul (abs_nonneg u.η)
        have herr := Soundness.tight_of_cvP ((hR t ξ).comp abs continuous_abs.continuousAt)
        refine Tight.mono (Eventually.of_forall fun n z => ?_) (((ih ξ).add hstep).add herr)
        let a := logits N u t ξ n z
        let b := u.η * finiteTangent N ξ (u.sample t) n z * predictionGradient N u t n z
        have he : logits N u (t + 1) ξ n z = (a + -b) + R t ξ n z := by
          dsimp [a, b, R]
          ring
        have hb : |b| = |u.η| * (|finiteTangent N ξ (u.sample t) n z| *
            |deriv (u.loss t) (logits N u t (u.sample t) n z)|) := by
          simp only [b, predictionGradient, abs_mul, mul_assoc]
        rw [he]
        calc
          _ ≤ |a + -b| + |R t ξ n z| := abs_add_le _ _
          _ ≤ (|a| + |b|) + |R t ξ n z| := by
            gcongr
            exact (abs_add_le a (-b)).trans_eq (by rw [abs_neg])
          _ = _ := by rw [hb]
  intro t ξ ε hε
  have hg := tight_continuous_abs (u.continuousGrad t) (hlog t (u.sample t))
  have hcoef : CvP (drawLaw k d) (fun n z => u.η *
      (tangentKernel N ξ (u.sample t) - finiteTangent N ξ (u.sample t) n z)) 0 := by
    have h := (CvP.const u.η).mul
      ((CvP.const (tangentKernel N ξ (u.sample t))).sub (hK ξ (u.sample t)))
    exact h.congr_lim (by rw [sub_self, mul_zero])
  have he := (hR t ξ).add (cvp_zero_mul_tight hcoef hg)
  have he' : CvP (drawLaw k d) (fun n z => logits N u (t + 1) ξ n z - logits N u t ξ n z +
      u.η * tangentKernel N ξ (u.sample t) * predictionGradient N u t n z) 0 :=
    CvP.congr (fun n z => by
      dsimp [R, predictionGradient]
      ring)
      (he.congr_lim (add_zero (0 : ℝ)))
  simpa only [predictionGradient, sub_zero] using he' ε hε

/-- TP4 Thm 3.8, the sufficiency direction with its NTK-type kernel [MP:725–765]. -/
theorem positive_r_kernel (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r) :
    PositiveKernel (tangentKernel N) ∧ KernelDynamics N (tangentKernel N) := by
  obtain ⟨law, hi, _⟩ := initial_law N hφ hp.1
  exact ⟨tangent_positive N hφ, law, dynamics_of_residual N hi (positive_r_residual N hφ hp hr)⟩

/-- TP4 thm:main (5), cor:nngplimit with the readout-only kernel [MP:780–790]. -/
theorem readout_only_kernel (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r)
    (hh : 1 < N.param.initCost (Fin.last _) + N.param.r) (ho : N.param.stepCost (Fin.last _) = 1) :
    KernelDynamics N (featureCov N.act (k + 1)) := by
  have he : tangentKernel N = featureCov N.act (k + 1) := by
    funext ξ ζ
    have h (l : Layer k) : N.param.initCost (Fin.last _) + N.param.layerR l ≠ 1 := by
      have hm : N.param.r ≤ N.param.layerR l :=
        Finset.inf'_le _ (Finset.mem_univ l)
      intro heq
      linarith
    simp [tangentKernel, ho, h]
  rw [← he]
  exact (positive_r_kernel N hφ hp hr).2

end TensorEngine.TP4Class.Analytic
