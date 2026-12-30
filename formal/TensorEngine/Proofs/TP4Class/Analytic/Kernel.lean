import Mathlib.Probability.Independence.Integration
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.MeasureTheory.Measure.Prokhorov
import Mathlib.MeasureTheory.Constructions.BorelSpace.Real
import Mathlib.Topology.Metrizable.Urysohn
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.ProgramsAS.InitialCor
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Soundness.RatesBasic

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

/-- The two panel evaluations share a moment-free matrix schedule. -/
private structure BPSweep (k D : ℕ) where
  H : ℕ
  mat : ℕ → Fin k
  tr : ℕ → Bool
  input : (j : ℕ) → (Fin (D + j) → ℝ) → ℝ
  regular : ∀ j, GenX.Plx (input j)
  parity : IV.BPLikeV tr input (fun i => decide (i.val + 1 = D)) H

open NoRank.Initial in
/-- Use the same Gaussian block for both orientations of a scheduled matrix. -/
private def BPSweep.program {D : ℕ} (S : BPSweep k D) : Program k D 0 :=
  ⟨fun j => some (S.mat j), S.tr, fun _ => 1, fun j _ => S.input j, fun _ _ _ => 0⟩

/-- The covariance source of two tape columns according to their matrix and orientation [F:179–189]. -/
private def BPSweep.source {D : ℕ} (S : BPSweep k D) (a b : Fin (D + S.H))
    (x : Fin (D + S.H) → ℝ) : ℝ :=
  let arg (j : Fin S.H) := S.input j (fun i => x (Fin.castLE (Nat.add_le_add_left j.isLt.le D) i))
  Fin.append (fun i : Fin D => Fin.append (fun j : Fin D => if i = j then (1 : ℝ) else 0)
      (fun _ : Fin S.H => (0 : ℝ)))
    (fun i : Fin S.H => Fin.append (fun _ : Fin D => (0 : ℝ))
      (fun j : Fin S.H => if S.mat i = S.mat j ∧ S.tr i = S.tr j then arg i * arg j else 0)) a b

/-- Contract the column sources against two fixed linear projections of the tape. -/
private def BPSweep.pairSource {D : ℕ} (S : BPSweep k D) (u v : Fin (D + S.H) → ℝ)
    (x : Fin (D + S.H) → ℝ) : ℝ :=
  ∑ i, ∑ j, (u i * v j) * S.source i j x

/-- Restricting a row test to earlier columns preserves its pseudo-Lipschitz bound. -/
private lemma BPSweep.source_pl {D : ℕ} (S : BPSweep k D) (a b : Fin (D + S.H)) :
    GenX.Plx (S.source a b) := by
  have harg (j : Fin S.H) : GenX.Plx (fun x : Fin (D + S.H) → ℝ =>
      S.input j (fun i => x (Fin.castLE (Nat.add_le_add_left j.isLt.le D) i))) := by
    obtain ⟨C, p, h⟩ := (S.regular j).pl
    exact LocPL.comp_pl h (F := fun i (_ : ℝ) x => x (Fin.castLE (Nat.add_le_add_left j.isLt.le D) i))
      (fun i => GenX.plx_coord _)
  change GenX.Plx (fun x => S.source a b x)
  cases a using Fin.addCases <;> cases b using Fin.addCases <;>
    simp only [BPSweep.source, Fin.append_left, Fin.append_right]
  · exact GenX.plx_const _
  · exact GenX.plx_const _
  · exact GenX.plx_const _
  · rename_i i j
    by_cases h : S.mat i = S.mat j ∧ S.tr i = S.tr j
    · simpa only [if_pos h] using (harg i).mul (harg j)
    · simpa only [if_neg h] using (GenX.plx_const (0 : ℝ) : GenX.Plx (fun _ : Fin (D + S.H) → ℝ => 0))

/-- Contracting a finite source table is another regular row test. -/
private lemma BPSweep.pairSource_pl {D : ℕ} (S : BPSweep k D) (u v : Fin (D + S.H) → ℝ) :
    GenX.Plx (S.pairSource u v) :=
  GenX.plx_sum _ fun i => GenX.plx_sum _ fun j => (GenX.plx_const _).mul (S.source_pl i j)

/-- A linear projection of the Gaussian innovations is a regular row test. -/
private lemma bp_linear_pl {m : ℕ} (u : Fin m → ℝ) : GenX.Plx (fun x => dotProduct u x) :=
  GenX.plx_sum _ fun i => (GenX.plx_const (u i)).mul (GenX.plx_coord i)

/-- The BP master identifies the joint linear row and the source of every entry of its Gram. -/
private lemma BPSweep.population {D : ℕ} (S : BPSweep k D) :
    ∃ C : Matrix (Fin (D + S.H)) (Fin (D + S.H)) ℝ,
      (∀ x, S.program.limitRow 0 1 S.H Fin.elim0 x = C *ᵥ x) ∧
      ∀ i j, (∫ x, S.source i j (C *ᵥ x) ∂stdPi (D + S.H)) =
        ∫ x, (C *ᵥ x) i * (C *ᵥ x) j ∂stdPi (D + S.H) := by
  let P := S.program
  let ro (i : Fin D) := decide (i.val + 1 = D)
  let Z := IV.zBP P.matIndex S.tr (fun _ => 1) S.input (0 : Fin D → ℝ)
    (CFC.sqrt (1 : Matrix (Fin D) (Fin D) ℝ)) S.H
  have hμ : ∀ i, ro i = true → (0 : Fin D → ℝ) i = 0 := fun _ _ => rfl
  have hblock (i j : Fin D) (h : ro i ≠ ro j) : (1 : Matrix (Fin D) (Fin D) ℝ) i j = 0 := by
    exact if_neg (fun he => h (congrArg ro he))
  have hpl := fun j => (S.regular j).pl
  obtain ⟨⟨C, hC⟩, hin, hcross, hmat, _⟩ := ProgramsAS.netsor_bplike_inputs.{0}.2 P.matIndex S.tr
    (fun _ => 1) S.input 0 1 ro S.H hpl Matrix.PosSemidef.one hμ hblock S.parity
  have hz (x) : Z x = C *ᵥ x := by
    rw [show Z x = Fin.append (0 : Fin D → ℝ) (0 : Fin S.H → ℝ) + mv C x from hC x]
    have h0 : Fin.append (0 : Fin D → ℝ) (0 : Fin S.H → ℝ) = 0 := by
      funext i
      cases i using Fin.addCases <;> simp
    rw [h0, zero_add] <;> rfl
  have henc := IV.bplike_enc P.matIndex S.tr S.input hμ
    (by simpa only [CFC.sqrt_one] using hblock :
      ∀ i j, ro i ≠ ro j → CFC.sqrt (1 : Matrix (Fin D) (Fin D) ℝ) i j = 0) S.parity
  refine ⟨C, fun x => (IV.zV_eq_zBP P.matIndex S.tr (fun _ => 1) S.input hpl henc x).trans (hz x), ?_⟩
  intro i j
  simp_rw [← hz]
  cases i using Fin.addCases with
  | left i =>
    cases j using Fin.addCases with
    | left j =>
      simpa only [BPSweep.source, Fin.append_left, integral_const, probReal_univ, one_smul,
        Matrix.one_apply, Pi.zero_apply, sub_zero, Z] using (hin i j).symm
    | right j =>
      simpa only [BPSweep.source, Fin.append_left, Fin.append_right, integral_zero, Pi.zero_apply,
        sub_zero, Z] using (hcross i j).symm
  | right i =>
    cases j using Fin.addCases with
    | left j =>
      simpa only [BPSweep.source, Fin.append_left, Fin.append_right, integral_zero, Pi.zero_apply,
        sub_zero, Z, mul_comm] using (hcross j i).symm
    | right j =>
      by_cases h : S.mat i = S.mat j ∧ S.tr i = S.tr j
      · simpa only [BPSweep.source, Fin.append_right, P, BPSweep.program, NoRank.Initial.Program.matIndex,
          Fin.castSucc_inj, if_pos h, one_mul, Z] using (hmat i j).symm
      · simpa only [BPSweep.source, Fin.append_right, P, BPSweep.program, NoRank.Initial.Program.matIndex,
          Fin.castSucc_inj, if_neg h, integral_zero, Z] using (hmat i j).symm

/-- Integrate the bilinear source table before contracting against the two projections. -/
private lemma BPSweep.pairSource_integral {D : ℕ} (S : BPSweep k D)
    (C : Matrix (Fin (D + S.H)) (Fin (D + S.H)) ℝ)
    (h : ∀ i j, (∫ x, S.source i j (C *ᵥ x) ∂stdPi (D + S.H)) =
      ∫ x, (C *ᵥ x) i * (C *ᵥ x) j ∂stdPi (D + S.H))
    (u v : Fin (D + S.H) → ℝ) :
    (∫ x, S.pairSource u v (C *ᵥ x) ∂stdPi (D + S.H)) =
      ∫ x, dotProduct u (C *ᵥ x) * dotProduct v (C *ᵥ x) ∂stdPi (D + S.H) := by
  have reg (i j) : GenX.Plx (fun x => S.source i j (C *ᵥ x)) := by
    obtain ⟨L, p, hL⟩ := (S.source_pl i j).pl
    exact LocPL.comp_pl hL (F := fun i (_ : ℝ) x => (C *ᵥ x) i) (fun i => bp_linear_pl (C i))
  have term (i j) : Integrable (fun x => (u i * v j) * S.source i j (C *ᵥ x)) (stdPi (D + S.H)) :=
    GenX.integrable_mul_plx (GenX.plx_const _) (reg i j)
  have inner (i) : (∫ x, ∑ j, (u i * v j) * S.source i j (C *ᵥ x) ∂stdPi _) =
      ∑ j, (u i * v j) * ∫ x, (C *ᵥ x) i * (C *ᵥ x) j ∂stdPi _ := by
    rw [integral_finsetSum _ (fun j _ => term i j)]
    simp_rw [integral_const_mul, h]
  unfold BPSweep.pairSource
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => term i j)]
  simp_rw [inner]
  exact (Gram.integral_sum_mul_sum u v (fun i x => (C *ᵥ x) i) (fun j x => (C *ᵥ x) j)
    (fun i j => GenX.integrable_mul_plx (bp_linear_pl (C i)) (bp_linear_pl (C j)))).symm

/-- A row test on a moment-free tape reads both the finite rows and their common Gaussian limit. -/
private lemma BPSweep.moment (S : BPSweep k (d + 1))
    (C : Matrix (Fin (d + 1 + S.H)) (Fin (d + 1 + S.H)) ℝ)
    (hC : ∀ x, S.program.limitRow 0 1 S.H Fin.elim0 x = C *ᵥ x)
    {s : Statistic k d} (F : (Fin (d + 1 + S.H) → ℝ) → ℝ) (hf : GenX.Plx F)
    (he : ∀ n, 0 < n → ∀ z : Draw k d n,
      (∑ i, F (Fin.append (z.1 i) (S.program.rows S.H Fin.elim0 z i))) / n = s n z) :
    InitialMoment s (∫ x, F (C *ᵥ x) ∂stdPi (d + 1 + S.H)) := by
  have hj {a b : ℕ} (g : (Fin b → ℝ) → ℝ) (hg : GenX.Plx g) :
      NoRank.Initial.Joint (fun (_ : Fin a → ℝ) v => g v) := by
    obtain ⟨L, p, hL⟩ := hg.pl
    exact (LocPL.comp_pl hL (Θ := ℝ) (θ₀ := 0)
      (F := fun i _ (x : Fin (a + b) → ℝ) => x (Fin.natAdd a i)) (fun i => GenX.plx_coord _)).pl_at
  refine ⟨S.H, S.program, .test (fun _ v => F v), fun j _ => hj _ (S.regular j),
    fun _ _ => (GenX.plx_const 0).pl, hj F hf, he, ?_⟩
  change (∫ x, F (S.program.limitRow 0 1 S.H Fin.elim0 x) ∂stdPi _) = _
  simp_rw [hC]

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

/-- Each internal matrix has two forward slots followed, in reverse layer order, by two transpose slots. -/
private inductive PairOp (k : ℕ) where
  | fwd (j : Fin k) (i : Fin 2)
  | bwd (j : Fin k) (i : Fin 2)
  | stop

private def pairOp (k b : ℕ) : PairOp k :=
  let i : Fin 2 := ⟨b % 2, Nat.mod_lt _ (by omega)⟩
  if h : b < 2*k then .fwd ⟨b / 2, by omega⟩ i
  else if h : b < 4*k then .bwd ⟨2*k - 1 - b / 2, by omega⟩ i else .stop

private def fwdSlot (j : Fin k) (i : Fin 2) := 2 * j.val + i.val
private def bwdSlot (j : Fin k) (i : Fin 2) := 2 * (2*k - 1 - j.val) + i.val

/-- Decode the panel lane and the matrix label at a forward slot. -/
private lemma pairOp_fwd (j : Fin k) (i : Fin 2) : pairOp k (fwdSlot j i) = .fwd j i := by
  have hj := j.isLt
  have hi := i.isLt
  unfold pairOp fwdSlot
  split_ifs with h
  · dsimp only
    congr 1 <;> apply Fin.ext <;> dsimp <;> omega
  all_goals omega

/-- The reverse slots reuse the original matrix labels. -/
private lemma pairOp_bwd (j : Fin k) (i : Fin 2) : pairOp k (bwdSlot j i) = .bwd j i := by
  have hj := j.isLt
  have hi := i.isLt
  let b := bwdSlot j i
  have hb : 2*k ≤ b := by dsimp [b, bwdSlot]; omega
  have hb' : b < 4*k := by dsimp [b, bwdSlot]; omega
  change pairOp k b = _
  simp only [pairOp, dif_neg (not_lt.mpr hb), dif_pos hb']
  congr 1 <;> apply Fin.ext <;> dsimp [b, bwdSlot] <;> omega

private def pairTr (k b : ℕ) : Bool := match pairOp k b with
  | .bwd _ _ => true
  | _ => false

private def pairPre {b : ℕ} (xs : Fin 2 → Input d) (i : Fin 2) (l : Layer k)
    (v : Fin (d + 1 + b) → ℝ) : ℝ :=
  Fin.cases (motive := fun _ => ℝ) (Training.hrow (xs i) (fun a => v (Fin.castAdd b a)))
    (fun j => eg v (d + 1 + fwdSlot j i)) l

private def pairAdj {b : ℕ} (i : Fin 2) (l : Layer k) (v : Fin (d + 1 + b) → ℝ) : ℝ :=
  Fin.lastCases (motive := fun _ => ℝ) (v (Fin.castAdd b (Fin.last d)))
    (fun j => eg v (d + 1 + bwdSlot j i)) l

private def pairInput (xs : Fin 2 → Input d) (b : ℕ) (v : Fin (d + 1 + b) → ℝ) : ℝ :=
  match pairOp k b with
  | .fwd j i => N.act (pairPre xs i j.castSucc v)
  | .bwd j i => pairAdj i j.succ v * deriv N.act (pairPre xs i j.succ v)
  | .stop => 0

/-- Only the last initial column and the transposed slots change sign under the BP flip. -/
private lemma pair_parity (xs : Fin 2 → Input d) (b : ℕ) (v : Fin (d + 1 + b) → ℝ) :
    let flip := flipB (IV.oddV (fun a : Fin (d + 1) => decide (a.val + 1 = d + 1)) (pairTr k)) v
    pairInput N xs b flip = if pairTr k b then -pairInput N xs b v else pairInput N xs b v := by
  let ro (a : Fin (d + 1)) := decide (a.val + 1 = d + 1)
  let flip := flipB (IV.oddV ro (pairTr k)) v
  have seed (a : Fin d) : flip (Fin.castAdd b a.castSucc) = v (Fin.castAdd b a.castSucc) := by
    simp [flip, flipB, IV.oddV, ro, show a.val < d + 1 by omega, a.isLt.ne]
  have readout : flip (Fin.castAdd b (Fin.last d)) = -v (Fin.castAdd b (Fin.last d)) := by
    simp [flip, flipB, IV.oddV, ro]
  have slot (s : ℕ) : eg flip (d + 1 + s) =
      if pairTr k s then -eg v (d + 1 + s) else eg v (d + 1 + s) := by
    by_cases h : d + 1 + s < d + 1 + b
    · simp [eg, h, flip, flipB, IV.oddV, Nat.not_lt.mpr (Nat.le_add_right (d + 1) s)]
    · simp [eg, h]
  have hp (i : Fin 2) (l : Layer k) : pairPre xs i l flip = pairPre xs i l v := by
    cases l using Fin.cases with
    | zero => simp only [pairPre, Fin.cases_zero, Training.hrow, seed]
    | succ j => simp only [pairPre, Fin.cases_succ, slot, pairTr, pairOp_fwd, Bool.false_eq_true, if_false]
  have ha (i : Fin 2) (l : Layer k) : pairAdj i l flip = -pairAdj i l v := by
    cases l using Fin.lastCases with
    | last => simpa only [pairAdj, Fin.lastCases_last] using readout
    | cast j => simp only [pairAdj, Fin.lastCases_castSucc, slot, pairTr, pairOp_bwd, if_true]
  change pairInput N xs b flip = _
  cases h : pairOp k b <;> simp only [pairInput, h, pairTr, hp, ha, if_true, Bool.false_eq_true,
    if_false, neg_mul]

/-- Construct the BP schedule before choosing any terminal tests. -/
private def panelSweep (hk : 0 < k) (hφ : Smooth N.act) (xs : Fin 2 → Input d) : BPSweep k (d + 1) where
  H := 4*k
  mat b := match pairOp k b with
    | .fwd j _ | .bwd j _ => j
    | .stop => ⟨0, hk⟩
  tr := pairTr k
  input := pairInput N xs
  regular b := by
    have hcoord (s : ℕ) : GenX.Plx (fun v : Fin (d + 1 + b) → ℝ => eg v s) := by
      by_cases hs : s < d + 1 + b
      · simpa only [eg, dif_pos hs] using (GenX.plx_coord (⟨s, hs⟩ : Fin (d + 1 + b)))
      · simpa only [eg, dif_neg hs] using (GenX.plx_const (0 : ℝ) : GenX.Plx (fun _ : Fin (d + 1 + b) → ℝ => 0))
    have pre (i : Fin 2) (l : Layer k) : GenX.Plx (fun v : Fin (d + 1 + b) → ℝ => pairPre xs i l v) := by
      cases l using Fin.cases with
      | zero =>
        exact (GenX.plx_sum _ fun a : Fin d =>
          (GenX.plx_coord (Fin.castAdd b a.castSucc)).mul (GenX.plx_const (xs i a))).mul (GenX.plx_const _)
      | succ j => simpa only [pairPre, Fin.cases_succ] using hcoord (d + 1 + fwdSlot j i)
    have adj (i : Fin 2) (l : Layer k) : GenX.Plx (fun v : Fin (d + 1 + b) → ℝ => pairAdj i l v) := by
      cases l using Fin.lastCases with
      | last => simpa only [pairAdj, Fin.lastCases_last] using GenX.plx_coord (Fin.castAdd b (Fin.last d))
      | cast j => simpa only [pairAdj, Fin.lastCases_castSucc] using hcoord (d + 1 + bwdSlot j i)
    have comp (g : ℝ → ℝ) (hg : g = N.act ∨ g = deriv N.act) (i : Fin 2) (l : Layer k) :
        GenX.Plx (fun v : Fin (d + 1 + b) → ℝ => g (pairPre xs i l v)) := by
      obtain ⟨C, p, hp⟩ := hφ.2 g (by rcases hg with rfl | rfl <;> simp)
      exact LocPL.comp_pl hp (F := fun _ (_ : ℝ) v => pairPre xs i l v) (fun _ => pre i l)
    show GenX.Plx (fun v => pairInput N xs b v)
    cases h : pairOp k b with
    | stop => simpa only [pairInput, h] using (GenX.plx_const (0 : ℝ) : GenX.Plx (fun _ : Fin (d + 1 + b) → ℝ => 0))
    | fwd j i => simpa only [pairInput, h] using comp N.act (Or.inl rfl) i j.castSucc
    | bwd j i => simpa only [pairInput, h] using (adj i j.succ).mul (comp _ (Or.inr rfl) i j.succ)
  parity := fun b _ v => pair_parity N xs b v

/-- The backward row multiplies the incoming covector by the gate at this layer. -/
private lemma back_eq_incoming {n : ℕ} (w : Weights k d n) (x : Input d) (l : Layer k) (a : Fin n) :
    w.back N.act x l a = incomingAdjoint N w x l a * deriv N.act (w.h N.act x l a) := by
  cases l using Fin.lastCases <;> simp only [Weights.back, incomingAdjoint, Fin.reverseInduction_last,
    Fin.reverseInduction_castSucc, Fin.lastCases_last, Fin.lastCases_castSucc]

open private rows_prefix weights_h_zero weights_h_succ from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- The paired tape computes the untrained preactivations and incoming adjoints on every positive-width draw. -/
private lemma panelSweep_replay (hk : 0 < k) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (xs : Fin 2 → Input d) {n : ℕ} (hn : 0 < n) (z : Draw k d n) :
    let S := panelSweep N hk hφ xs
    let row := fun b i => Fin.append (z.1 i) (S.program.rows b Fin.elim0 z i)
    let w := initWeights N.param z
    let c := widthScale n (-N.param.initCost (Fin.last _))
    (∀ (i : Fin 2) (l : Layer k) (b : ℕ), 2*l.val ≤ b → ∀ a, pairPre xs i l (row b a) = w.h N.act (xs i) l a) ∧
    (∀ i (l : Layer k) b, 2*(2*k - l.val) ≤ b → ∀ a,
      pairAdj i l (row b a) = c * incomingAdjoint N w (xs i) l a) := by
  let S := panelSweep N hk hφ xs
  let P := S.program
  let w := initWeights N.param z
  let c := widthScale n (-N.param.initCost (Fin.last _))
  let row (b : ℕ) (a : Fin n) := Fin.append (z.1 a) (P.rows b Fin.elim0 z a)
  have col (s b : ℕ) (hs : s < b) (a : Fin n) :
      eg (row b a) (d + 1 + s) = P.rows (s + 1) Fin.elim0 z a (Fin.last s) := by
    rw [eg, dif_pos (Nat.add_lt_add_left hs (d + 1))]
    exact (Fin.append_right (z.1 a) (P.rows b Fin.elim0 z a) (⟨s, hs⟩ : Fin b)).trans
      (rows_prefix P Fin.elim0 z hs a (Fin.last s))
  have slot (b : ℕ) (a : Fin n) :
      P.rows (b + 1) Fin.elim0 z a (Fin.last b) =
        (if S.tr b then Ops.linearT (1 / Real.sqrt n) (blk z.2 (S.mat b)) (fun p => S.input b (row b p))
          else Ops.linear (1 / Real.sqrt n) (blk z.2 (S.mat b)) (fun p => S.input b (row b p))) a := by
    have hm : blk (NoRank.Initial.zeroExtend z.2) (P.matIndex b) = blk z.2 (S.mat b) := by
      funext p q
      simp only [P, BPSweep.program, NoRank.Initial.Program.matIndex, blk, NoRank.Initial.zeroExtend,
        Fin.snoc_castSucc]
    have hx : IV.inpV P.σ (NoRank.Initial.fixed P.input Fin.elim0) (NoRank.Initial.fixed P.ψ Fin.elim0)
        z.1 (P.rows b Fin.elim0 z) = fun p => S.input b (row b p) := by
      funext p
      exact one_mul _
    simp only [NoRank.Initial.Program.rows] at hx
    simp only [NoRank.Initial.Program.rows, IV.gvarsV, Fin.snoc_last, hm, hx] <;> rfl
  have scale (j : Fin k) : widthScale n (N.param.initCost j.succ.castSucc) = 1 / Real.sqrt n := by
    have h : N.param.initCost j.succ.castSucc = 1 / 2 := by
      simpa [AbcParam.firstIndicator] using hi.1 j.succ
    rw [h, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
    exact (one_div _).symm
  have pre (i : Fin 2) (l : Layer k) : ∀ b, 2*l.val ≤ b → ∀ a,
      pairPre xs i l (row b a) = w.h N.act (xs i) l a := by
    induction l using Fin.induction with
    | zero =>
      intro b _ a
      have h₀ : N.param.initCost 0 = 0 := by simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer k)
      simp only [pairPre, Fin.cases_zero, row, Fin.append_left, weights_h_zero, w, initWeights, h₀,
        widthScale, neg_zero, Real.rpow_zero, one_mul]
      exact (Training.hid_Ue z.1 (xs i) a).symm
    | succ j ih =>
      intro b hb a
      let s := fwdSlot j i
      have hs : s < b := by
        change 2 * (j.val + 1) ≤ b at hb
        dsimp [s, fwdSlot]
        omega
      have hin : (fun p => S.input s (row s p)) = w.x N.act (xs i) j.castSucc := by
        funext p
        simp only [S, panelSweep, pairInput, s, pairOp_fwd, Weights.x]
        exact congrArg N.act (ih s (by dsimp [s, fwdSlot]; omega) p)
      rw [pairPre, Fin.cases_succ, col s b hs a, slot s a, hin, weights_h_succ]
      simp only [S, panelSweep, pairTr, s, pairOp_fwd, Bool.false_eq_true, if_false,
        w, initWeights, scale, Ops.linear_apply, mul_one, Finset.sum_mul]
      exact Finset.sum_congr rfl fun p _ => by ring
  refine ⟨pre, ?_⟩
  intro i l
  induction l using Fin.reverseInduction with
  | last =>
    intro b _ a
    have hc : c * widthScale n (N.param.initCost (Fin.last _)) = 1 := by
      rw [show c = widthScale n (-N.param.initCost (Fin.last _)) from rfl, ← widthScale_add hn,
        neg_add_cancel, widthScale, neg_zero, Real.rpow_zero]
    simp only [pairAdj, Fin.lastCases_last, row, Fin.append_left, incomingAdjoint, w, initWeights,
      ← mul_assoc, hc, one_mul, Training.ve, Training.vrow]
    rw [show widthScale n (-N.param.initCost (Fin.last (k + 1))) *
      widthScale n (N.param.initCost (Fin.last (k + 1))) = 1 from hc, one_mul]
  | cast j ih =>
    intro b hb a
    let s := bwdSlot j i
    have hj := j.isLt
    have hi' := i.isLt
    have hs : s < b := by change 2*(2*k - j.val) ≤ b at hb; dsimp [s, bwdSlot]; omega
    have hin : (fun p => S.input s (row s p)) = fun p => c * w.back N.act (xs i) j.succ p := by
      funext p
      have hA := ih s (by dsimp [s, bwdSlot]; change 2*(2*k - (j.val+1)) ≤ _; omega) p
      have hP := pre i j.succ s (by dsimp [s, bwdSlot]; change 2*(j.val+1) ≤ _; omega) p
      change pairInput N xs s (row s p) = _
      simp only [pairInput, s, pairOp_bwd]
      rw [hA, hP, back_eq_incoming N w (xs i) j.succ p, mul_assoc]
    rw [pairAdj, Fin.lastCases_castSucc, col s b hs a, slot s a, hin, incomingAdjoint, Fin.lastCases_castSucc]
    simp only [S, panelSweep, s, pairTr, pairOp_bwd, if_true, Ops.linearT_apply, w, initWeights,
      scale, mul_one, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by ring

/-- A boundary signal is a linear form of the seed row, and an internal signal is a matrix slot. -/
private inductive SweepPort (D H : ℕ) where
  | seed (c : Fin D → ℝ)
  | slot (j : Fin H)

private def SweepPort.coeff {D H : ℕ} : SweepPort D H → Fin (D + H) → ℝ
  | .seed c => Fin.append c 0
  | .slot j => Fin.append 0 (Pi.single j 1)

/-- A sparse tape projection reads its designated seed form or matrix output. -/
private lemma sweepPort_read {D H : ℕ} (p : SweepPort D H) (x : Fin (D + H) → ℝ) :
    dotProduct p.coeff x = match p with
      | .seed c => dotProduct c (fun a => x (Fin.castAdd H a))
      | .slot j => x (Fin.natAdd D j) := by
  cases p <;> simp [SweepPort.coeff, dotProduct, Fin.sum_univ_add, Pi.single_apply, ite_mul]

/-- Seed and matrix sources are disjoint, including when the matrix uses the readout. -/
private lemma sweepPort_source {D : ℕ} (S : BPSweep k D) (p q : SweepPort D S.H) (x) :
    S.pairSource p.coeff q.coeff x = match p, q with
      | .seed c, .seed d => dotProduct c d
      | .slot i, .slot j => S.source (Fin.natAdd D i) (Fin.natAdd D j) x
      | _, _ => 0 := by
  cases p <;> cases q <;> simp [BPSweep.pairSource, SweepPort.coeff, Fin.sum_univ_add,
    BPSweep.source, dotProduct, Pi.single_apply, ite_mul, mul_ite]
  rename_i a b
  rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _) (fun c _ hc => by simp [hc])]
  simp

/-- A slot in the joint terminal row sees the same earlier columns as at execution time. -/
private lemma sweep_restrict (S : BPSweep k (d + 1)) (j : Fin S.H) {n : ℕ} (z : Draw k d n) (a : Fin n) :
    (fun i => (Fin.append (z.1 a) (S.program.rows S.H Fin.elim0 z a))
      (Fin.castLE (Nat.add_le_add_left j.isLt.le (d + 1)) i)) =
    Fin.append (z.1 a) (S.program.rows j.val Fin.elim0 z a) := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    change Fin.append _ _ (Fin.castAdd S.H i) = Fin.append _ _ (Fin.castAdd j.val i)
    simp only [Fin.append_left]
  | right i =>
    change Fin.append _ _ (Fin.natAdd (d + 1) (Fin.castLE j.isLt.le i)) = Fin.append _ _ (Fin.natAdd (d + 1) i)
    simp only [Fin.append_right, rows_prefix S.program Fin.elim0 z j.isLt.le]

/-- Wire the finite forward rows and ungated reverse rows to linear projections of one BP tape. -/
private lemma initial_bp_sweep (hk : 0 < k) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ ζ : Input d) (l : Layer k) :
    let xs : Fin 2 → Input d := ![ξ, ζ]
    ∃ (S : BPSweep k (d + 1)) (U V : Matrix (Fin 2) (Fin (d + 1 + S.H)) ℝ),
      (∀ i j x, S.pairSource (U i) (V j) x = 0) ∧
      ∀ n, 0 < n → ∀ z : Draw k d n,
        let row := fun i => Fin.append (z.1 i) (S.program.rows S.H Fin.elim0 z i)
        let w := initWeights N.param z
        (∀ i j, (U *ᵥ row i) j = w.h N.act (xs j) l i) ∧
        (∀ i j, (V *ᵥ row i) j = widthScale n (-N.param.initCost (Fin.last _)) *
          incomingAdjoint N w (xs j) l i) ∧
        (∀ i j, (∑ a, S.pairSource (U i) (U j) (row a)) / n = initialInputGram N (xs i) (xs j) l n z) ∧
        (∑ a, S.pairSource (V 0) (V 1) (row a)) / n =
          Fin.lastCases (motive := fun _ => ℝ) 1 (fun j => backGram N ξ ζ j.succ n z) l := by
  let xs : Fin 2 → Input d := ![ξ, ζ]
  let S := panelSweep N hk hφ xs
  let f (j : Fin k) (i : Fin 2) : Fin S.H := ⟨fwdSlot j i, by
    change 2*j.val + i.val < 4*k
    omega⟩
  let b (j : Fin k) (i : Fin 2) : Fin S.H := ⟨bwdSlot j i, by
    change 2*(2*k - 1 - j.val) + i.val < 4*k
    omega⟩
  let F (s : Layer k) (i : Fin 2) : SweepPort (d + 1) S.H :=
    Fin.cases (.seed (Training.zCoef ξ ζ i.castSucc)) (fun j => .slot (f j i)) s
  let B (s : Layer k) (i : Fin 2) : SweepPort (d + 1) S.H :=
    Fin.lastCases (.seed (Training.zCoef ξ ζ 2)) (fun j => .slot (b j i)) s
  have hcoef (i j : Fin 3) : dotProduct (Training.zCoef ξ ζ i) (Training.zCoef ξ ζ j) = Training.zCov ξ ζ i j := by
    have h := Training.rowZ_cov ξ ζ i j
    rw [← stdG_fin, cov_linear] at h
    simpa only [Training.coefOf_rowZ, dotProduct] using h
  have hin (i j : Fin 2) : Training.zCov ξ ζ i.castSucc j.castSucc = Training.gram (xs i) (xs j) := by
    fin_cases i <;> fin_cases j <;> rfl
  have hcross (i : Fin 2) : Training.zCov ξ ζ i.castSucc 2 = 0 := by fin_cases i <;> rfl
  have metaF (j : Fin k) (i : Fin 2) : S.mat (f j i) = j ∧ S.tr (f j i) = false := by
    simp [S, f, panelSweep, pairOp_fwd, pairTr]
  have metaB (j : Fin k) (i : Fin 2) : S.mat (b j i) = j ∧ S.tr (b j i) = true := by
    simp [S, b, panelSweep, pairOp_bwd, pairTr]
  refine ⟨S, fun i => (F l i).coeff, fun i => (B l i).coeff, ?_, ?_⟩
  · have sep (s t : Layer k) (i j : Fin 2) (x) :
        S.pairSource (F s i).coeff (B t j).coeff x = 0 := by
      rw [sweepPort_source]
      cases s using Fin.cases <;> cases t using Fin.lastCases <;>
        simp [F, B, hcoef, hcross, BPSweep.source, metaF, metaB]
    exact sep l l
  intro n hn z
  let w := initWeights N.param z
  let m := N.param.initCost (Fin.last _)
  let c := widthScale n (-m)
  let row (j : ℕ) (a : Fin n) := Fin.append (z.1 a) (S.program.rows j Fin.elim0 z a)
  obtain ⟨pre, adj⟩ := panelSweep_replay N hk hφ hi xs hn z
  have val (s : Fin S.H) (a : Fin n) : row S.H a (Fin.natAdd (d + 1) s) =
      eg (row S.H a) (d + 1 + s.val) := by
    rw [eg, dif_pos (Nat.add_lt_add_left s.isLt (d + 1))] <;> rfl
  have fseed (i : Fin 2) (v : Fin (d + 1) → ℝ) :
      dotProduct (Training.zCoef ξ ζ i.castSucc) v = Training.hrow (xs i) v := by
    fin_cases i
    · exact (Training.rowZ_apply ξ ζ v).1
    · exact (Training.rowZ_apply ξ ζ v).2.1
  have bseed (v : Fin (d + 1) → ℝ) :
      dotProduct (Training.zCoef ξ ζ 2) v = Training.vrow v := (Training.rowZ_apply ξ ζ v).2.2
  have Hpre (s : Layer k) (i : Fin 2) (a : Fin n) :
      dotProduct (F s i).coeff (row S.H a) = w.h N.act (xs i) s a := by
    rw [← pre i s S.H (by change 2*s.val ≤ 4*k; omega) a, sweepPort_read]
    cases s using Fin.cases with
    | zero =>
      simp only [F, Fin.cases_zero, pairPre, fseed]
      rfl
    | succ j => simpa only [F, Fin.cases_succ, pairPre] using val (f j i) a
  have Hadj (s : Layer k) (i : Fin 2) (a : Fin n) :
      dotProduct (B s i).coeff (row S.H a) = c * incomingAdjoint N w (xs i) s a := by
    rw [← adj i s S.H (by change 2*(2*k - s.val) ≤ 4*k; omega) a, sweepPort_read]
    cases s using Fin.lastCases with
    | last =>
      simp only [B, Fin.lastCases_last, pairAdj, bseed, Training.vrow]
      rfl
    | cast j => simpa only [B, Fin.lastCases_castSucc, pairAdj] using val (b j i) a
  have fx (j : Fin k) (i : Fin 2) (a : Fin n) : S.input (f j i) (row (f j i) a) =
      w.x N.act (xs i) j.castSucc a := by
    change pairInput N xs (fwdSlot j i) _ = _
    simp only [pairInput, pairOp_fwd, Weights.x]
    exact congrArg N.act (pre i j.castSucc (f j i).val (by
      change 2*j.val ≤ 2*j.val + i.val
      omega) a)
  have bx (j : Fin k) (i : Fin 2) (a : Fin n) : S.input (b j i) (row (b j i) a) =
      c * w.back N.act (xs i) j.succ a := by
    change pairInput N xs (bwdSlot j i) _ = _
    simp only [pairInput, pairOp_bwd]
    have hadj : 2*(2*k - j.succ.val) ≤ (b j i).val := by
      change 2*(2*k - (j.val+1)) ≤ 2*(2*k-1-j.val) + i.val
      omega
    have hpre : 2*j.succ.val ≤ (b j i).val := by
      change 2*(j.val+1) ≤ 2*(2*k-1-j.val) + i.val
      omega
    rw [adj i j.succ (b j i).val hadj a, pre i j.succ (b j i).val hpre a,
      back_eq_incoming N w (xs i) j.succ a, mul_assoc]
  refine ⟨fun a i => Hpre l i a, fun a i => Hadj l i a, ?_, ?_⟩
  · intro i j
    cases l using Fin.cases with
    | zero =>
      simpa only [F, Fin.cases_zero, sweepPort_source, hcoef, hin, initialInputGram] using
        mean_const hn (Training.gram (xs i) (xs j))
    | succ p =>
      have entry (a : Fin n) : S.pairSource (F p.succ i).coeff (F p.succ j).coeff (row S.H a) =
          w.x N.act (xs i) p.castSucc a * w.x N.act (xs j) p.castSucc a := by
        simp only [sweepPort_source, F, Fin.cases_succ, BPSweep.source, Fin.append_right,
          if_pos (And.intro ((metaF p i).1.trans (metaF p j).1.symm) ((metaF p i).2.trans (metaF p j).2.symm))]
        change S.input (f p i) _ * S.input (f p j) _ = _
        simp only [row, sweep_restrict]
        exact congrArg₂ (· * ·) (fx p i a) (fx p j a)
      change (∑ a, S.pairSource _ _ (row S.H a)) / n = _
      simp only [entry, initialInputGram, Fin.cases_succ, widthScale, Real.rpow_neg_one, dotProduct, div_eq_inv_mul, w]
      rfl
  · cases l using Fin.lastCases with
    | last =>
      simpa only [B, Fin.lastCases_last, sweepPort_source, hcoef, show Training.zCov ξ ζ 2 2 = 1 from rfl] using
        mean_const hn 1
    | cast p =>
      have entry (a : Fin n) : S.pairSource (B p.castSucc 0).coeff (B p.castSucc 1).coeff (row S.H a) =
          (c * w.back N.act ξ p.succ a) * (c * w.back N.act ζ p.succ a) := by
        simp only [sweepPort_source, B, Fin.lastCases_castSucc, BPSweep.source, Fin.append_right,
          if_pos (And.intro ((metaB p 0).1.trans (metaB p 1).1.symm) ((metaB p 0).2.trans (metaB p 1).2.symm))]
        change S.input (b p 0) _ * S.input (b p 1) _ = _
        simp only [row, sweep_restrict]
        exact congrArg₂ (· * ·) (bx p 0 a) (bx p 1 a)
      change (∑ a, S.pairSource _ _ (row S.H a)) / n = _
      simp only [entry, Fin.lastCases_castSucc]
      exact gram_in_readout_units hn m (w.back N.act ξ p.succ) (w.back N.act ζ p.succ)

/-- The forward and transposed uses of each hidden matrix must share its tape index. -/
private lemma initial_bp_pair_encoding (hk : 0 < k) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ ζ : Input d) (l : Layer k) : InitialBPPair N ξ ζ l := by
  obtain ⟨S, U, V, hsep, he⟩ := initial_bp_sweep N hk hφ hi ξ ζ l
  obtain ⟨C, hC, hcov⟩ := S.population
  let A := U * C
  let B := V * C
  have projected (L : Matrix (Fin 2) (Fin (d + 1 + S.H)) ℝ) (x) :
      L *ᵥ (C *ᵥ x) = (L * C) *ᵥ x := by rw [Matrix.mulVec_mulVec]
  have gram (L M : Matrix (Fin 2) (Fin (d + 1 + S.H)) ℝ) (i j : Fin 2) :
      (∫ x, ((L * C) *ᵥ x) i * ((M * C) *ᵥ x) j ∂stdPi (d + 1 + S.H)) =
        ((L * C) * (M * C).transpose) i j := by
    have hint (a b : Fin (d + 1 + S.H)) :
        Integrable (fun x : Fin (d + 1 + S.H) → ℝ => x a * x b) (stdPi _) :=
      GenX.integrable_mul_plx (GenX.plx_coord a) (GenX.plx_coord b)
    have h := Gram.integral_sum_mul_sum ((L * C) i) ((M * C) j)
      (fun a (x : Fin (d + 1 + S.H) → ℝ) => x a) (fun b x => x b) hint
    simpa only [Matrix.mulVec, dotProduct, integral_coord_mul, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq, Finset.mem_univ, if_true, Matrix.mul_apply, Matrix.transpose_apply] using h
  have source (L M : Matrix (Fin 2) (Fin (d + 1 + S.H)) ℝ) (i j : Fin 2) :
      (∫ x, S.pairSource (L i) (M j) (C *ᵥ x) ∂stdPi _) =
        ∫ x, ((L * C) *ᵥ x) i * ((M * C) *ᵥ x) j ∂stdPi _ := by
    rw [S.pairSource_integral C hcov]
    change (∫ x, (L *ᵥ (C *ᵥ x)) i * (M *ᵥ (C *ᵥ x)) j ∂stdPi _) = _
    simp_rw [projected]
  refine ⟨d + 1 + S.H, A, B, ?_, ?_, ?_, ?_⟩
  · ext i j
    change ((U * C) * (V * C).transpose) i j = 0
    rw [← gram, ← source]
    simp only [hsep, integral_zero]
  · intro i j
    rw [show (A * A.transpose) i j = _ from (gram U U i j).symm, ← source]
    exact S.moment C hC _ (S.pairSource_pl _ _) (fun n hn z => (he n hn z).2.2.1 i j)
  · rw [← source V V 0 1]
    exact S.moment C hC _ (S.pairSource_pl _ _) (fun n hn z => (he n hn z).2.2.2)
  · intro g f hg hf
    let F (x : Fin (d + 1 + S.H) → ℝ) := g ((U *ᵥ x) 0) * g ((U *ᵥ x) 1) * f (V *ᵥ x)
    obtain ⟨Lg, pg, hpg⟩ := hg.pl
    obtain ⟨Lf, pf, hpf⟩ := hf.pl
    have hgu (i : Fin 2) : GenX.Plx (fun x => g ((U *ᵥ x) i)) :=
      LocPL.comp_pl hpg (F := fun _ (_ : ℝ) x => (U *ᵥ x) i) (fun _ => bp_linear_pl (U i))
    have hfv : GenX.Plx (fun x => f (V *ᵥ x)) :=
      LocPL.comp_pl hpf (F := fun i (_ : ℝ) x => (V *ᵥ x) i) (fun i => bp_linear_pl (V i))
    have hF : GenX.Plx F := ((hgu 0).mul (hgu 1)).mul hfv
    have hlim (x) : F (C *ᵥ x) = g ((A *ᵥ x) 0) * g ((A *ᵥ x) 1) * f (B *ᵥ x) := by
      simp only [F, projected, A, B]
    simp_rw [← hlim]
    apply S.moment C hC F hF
    intro n hn z
    obtain ⟨hu, hv, _, _⟩ := he n hn z
    let row := fun i => Fin.append (z.1 i) (S.program.rows S.H Fin.elim0 z i)
    let w := initWeights N.param z
    let c := widthScale n (-N.param.initCost (Fin.last _))
    have hv' (i : Fin n) : V *ᵥ row i =
        ![c * incomingAdjoint N w ξ l i, c * incomingAdjoint N w ζ l i] := by
      funext j
      fin_cases j <;> exact hv i _
    change (∑ i, F (row i)) / n = _
    rw [initialPairTest, div_eq_inv_mul, show widthScale n 1 = (n : ℝ)⁻¹ from Real.rpow_neg_one _]
    apply congrArg (fun y : ℝ => (n : ℝ)⁻¹ * y)
    apply Finset.sum_congr rfl
    intro i _
    change g ((U *ᵥ row i) 0) * g ((U *ᵥ row i) 1) * f (V *ᵥ row i) = _
    rw [hu i 0, hu i 1, hv' i]
    rfl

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

/-- The forward preactivations vary continuously with the effective matrices. -/
theorem continuous_preactivation {Ω : Type*} [TopologicalSpace Ω] {n : ℕ}
    (w : Ω → Weights k d n) (ξ : Input d) (hφ : Continuous N.act)
    (hu : ∀ i j, Continuous (fun z => (w z).input i j))
    (hw : ∀ l i j, Continuous (fun z => (w z).hidden l i j))
    (l : Layer k) : ∀ i, Continuous (fun z => (w z).h N.act ξ l i) := by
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

/-- The forward and adjoint sweeps preserve continuity in the weights. -/
private theorem continuous_weight_trace {Ω : Type*} [TopologicalSpace Ω] {n : ℕ}
    (w : Ω → Weights k d n) (ξ : Input d) (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act))
    (hu : ∀ i j, Continuous (fun z => (w z).input i j))
    (hw : ∀ l i j, Continuous (fun z => (w z).hidden l i j))
    (hv : ∀ i, Continuous (fun z => (w z).readout i)) :
    (∀ l i, Continuous (fun z => (w z).x N.act ξ l i)) ∧
    (∀ l i, Continuous (fun z => (w z).back N.act ξ l i)) ∧
    Continuous (fun z => (w z).f N.act ξ) := by
  have hh := continuous_preactivation N w ξ hφ hu hw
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

/-- Each finite SGD iterate is continuous in the draw for a continuous loss slope. -/
theorem continuous_state_weights (u : Routine d) (j n : ℕ)
    (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act)) :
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

/-- Composing the evolved weights with the final forward pass gives a continuous logit. -/
private theorem continuous_logits (u : Routine d) (t : ℕ) (ξ : Input d) (n : ℕ)
    (hφ : Continuous N.act) (hdφ : Continuous (deriv N.act)) :
    Continuous (logits N u t ξ n) := by
  obtain ⟨hu, hw, hv⟩ := continuous_state_weights N u t n hφ hdφ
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

/-- Independent coefficients for an SGD step expressed in normalized readout units. -/
structure FrozenRates (k : ℕ) where
  initV : ℝ
  stepV : ℝ
  stepH : Layer k → ℝ
  gramV : ℝ
  gramH : Layer k → ℝ

/-- Changing the units of the readout leaves every forward hidden row fixed. -/
private def readoutUnits {n : ℕ} (w : Weights k d n) (c : ℝ) : Weights k d n :=
  { w with readout := fun i => c * w.readout i }

/-- The reverse sweep is homogeneous in its terminal covector. -/
private lemma back_readoutUnits {n : ℕ} (w : Weights k d n) (c : ℝ) (x : Input d) (l : Layer k) :
    (readoutUnits w c).back N.act x l = fun i => c * w.back N.act x l i := by
  induction l using Fin.reverseInduction with
  | last =>
    funext i
    simp only [Weights.back, Fin.reverseInduction_last]
    change c * w.readout i * deriv N.act (w.h N.act x (Fin.last k) i) =
      c * (w.readout i * deriv N.act (w.h N.act x (Fin.last k) i))
    ring
  | cast j ih =>
    funext i
    simp only [Weights.back, Fin.reverseInduction_castSucc] at ih ⊢
    rw [ih, Ops.linearT_smul, mul_assoc]
    rfl

/-- Only the internal hidden matrices have a width-sized fan-in. -/
private def frozenStep {n : ℕ} (b : FrozenRates k) (w : Weights k d n) (x : Input d) (g : ℝ) :
    Weights k d n :=
  let rate (l : Layer k) := b.stepH l * widthScale n (1 - AbcParam.firstIndicator l)
  ⟨fun i j => w.input i j - rate 0 * g * w.back N.act x 0 i * x j * (1 / Real.sqrt d),
   fun j i a => w.hidden j i a - rate j.succ * g * w.back N.act x j.succ i * w.x N.act x j.castSucc a,
   fun i => w.readout i - b.stepV * g * w.x N.act x (Fin.last k) i⟩

/-- The history uses one freely supplied slope per step, including the trial step. -/
private def frozenWalk {n : ℕ} (b : FrozenRates k) (u : Routine d) (a : ℕ → ℝ)
    (z : Draw k d n) : ℕ → Weights k d n
  | 0 => { initWeights N.param z with readout := fun i => b.initV * Training.ve z.1 i }
  | j + 1 => frozenStep N b (frozenWalk b u a z j) (u.sample j) (u.η * a j)

/-- Free block coefficients multiply empirical Grams of the normalized adjoints. -/
private def frozenGram {n : ℕ} (b : FrozenRates k) (w w' : Weights k d n) (ξ ζ : Input d) : ℝ :=
  b.gramV * Training.gram (w.x N.act ξ (Fin.last k)) (w'.x N.act ζ (Fin.last k)) +
    ∑ l : Layer k, b.gramH l * Training.gram (w.back N.act ξ l) (w'.back N.act ζ l) *
      Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ζ)
        (fun j => Training.gram (w.x N.act ξ j.castSucc) (w'.x N.act ζ j.castSucc)) l

/-- Both terms are evaluated with the same coefficients and Gaussian arrays. -/
private def frozenDifference {n : ℕ} (b : FrozenRates k) (u : Routine d) (t : ℕ) (ξ : Input d)
    (a : ℕ → ℝ) (z : Draw k d n) : ℝ :=
  let w := frozenWalk N b u a z
  u.η * (frozenGram N b (w 0) (w 0) ξ (u.sample t) -
    frozenGram N b (w (t + 1)) (w t) ξ (u.sample t))

/-- Row expressions of Def. 7.1 with a shared tuple of initial scalars. -/
inductive SweepRow {k d r : ℕ} : ((Fin r → ℝ) → Rows k d) → Prop where
  | initial (f : (Fin (d + 1) → ℝ) → ℝ) (hf : GenX.Plx f) :
      SweepRow (fun _ _ z i => f (z.1 i))
  | scalar (f : (Fin r → ℝ) → ℝ) (hf : GenX.Plx f) : SweepRow (fun c _ _ _ => f c)
  | map {v} (hv : SweepRow v) (f : ℝ → ℝ) (hf : GenX.Plx (fun x : Fin 1 → ℝ => f (x 0))) :
      SweepRow (fun c n z i => f (v c n z i))
  | add {v w} (hv : SweepRow v) (hw : SweepRow w) : SweepRow (fun c n z i => v c n z i + w c n z i)
  | sub {v w} (hv : SweepRow v) (hw : SweepRow w) : SweepRow (fun c n z i => v c n z i - w c n z i)
  | mul {v w} (hv : SweepRow v) (hw : SweepRow w) : SweepRow (fun c n z i => v c n z i * w c n z i)
  | sum {p : ℕ} {v : Fin p → (Fin r → ℝ) → Rows k d} (hv : ∀ j, SweepRow (v j)) :
      SweepRow (fun c n z i => ∑ j, v j c n z i)
  | gram {v w} (hv : SweepRow v) (hw : SweepRow w) :
      SweepRow (fun c n z _ => Training.gram (v c n z) (w c n z))
  | matrix {v} (hv : SweepRow v) (j : Fin k) (tr : Bool) :
      SweepRow (fun c n z => if tr then Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (v c n z)
        else Ops.linear (1 / Real.sqrt n) (blk z.2 j) (v c n z))
  | congr {v w} (hv : SweepRow v) (he : ∀ c n, 0 < n → ∀ z i, v c n z i = w c n z i) :
      SweepRow w

open private segmentKernel rowIndex segmentIndex scalarIndex_append joint_reindex appendStep
  appendStep_args appendStep_regular moments_prefix from TensorEngine.Proofs.TP4Class.Analytic.Program

section SweepCompiler
open NoRank.Initial

/-- A prefix can acquire further matrix instructions and moments on the same scalar registers. -/
private structure SweepTape (k d r : ℕ) where
  H : ℕ
  P : Program k (d + 1) r
  inputs : ∀ j, Joint (P.input j)
  moments : ∀ j, Joint (P.ψ j)

variable {r : ℕ}

/-- A terminal row decoder is exact for all register settings simultaneously. -/
private def SweepTape.Reads (T : SweepTape k d r) (v : (Fin r → ℝ) → Rows k d) : Prop :=
  ∃ f : Test r (d + 1) T.H, Joint f ∧ ∀ c n, 0 < n → ∀ z i,
    f (Fin.append c (fun j : Fin (T.H + 1) => T.P.momentAt T.H c z j.val))
      (Fin.append (z.1 i) (T.P.rows T.H c z i)) = v c n z i

/-- Every earlier decoder remains available when the requested row is appended. -/
private def SweepBuild (v : (Fin r → ℝ) → Rows k d) : Prop :=
  ∀ T : SweepTape k d r, ∃ Q : SweepTape k d r, (∀ w, T.Reads w → Q.Reads w) ∧ Q.Reads v

/-- A later terminal test can use precisely the arguments of an earlier instruction. -/
private lemma sweep_prefix_args {D b H n : ℕ} (P : Program k D r) (hb : b ≤ H)
    (f : NoRank.Initial.Kernel r D b) (c : Fin r → ℝ) (z : NoRank.Initial.Draw k D n) (i : Fin n) :
    segmentKernel id 0 (by omega : 0 + b ≤ H + 1) (by omega : 0 + b ≤ H) f
      (Fin.append c (fun j : Fin (H + 1) => P.momentAt H c z j.val))
      (Fin.append (z.1 i) (P.rows H c z i)) =
    f (Fin.append c (fun j : Fin b => P.momentAt b c z j.val))
      (Fin.append (z.1 i) (P.rows b c z i)) := by
  simp only [segmentKernel, rowIndex, scalarIndex_append, Function.comp_id]
  congr 1
  · apply congrArg (Fin.append c)
    funext j
    change P.momentAt H c z (0 + j.val) = _
    rw [Nat.zero_add]
    exact moments_prefix P c z hb j.isLt.le
  · apply congrArg (Fin.append (z.1 i))
    funext j
    change P.rows H c z i ⟨0 + j.val, _⟩ = _
    exact (congrArg (P.rows H c z i) (Fin.ext (Nat.zero_add j.val))).trans (rows_prefix P c z hb i j)

/-- The appended slot records its input mean and optionally applies a matrix to the same input. -/
private lemma sweep_emit {v : (Fin r → ℝ) → Rows k d} (hv : SweepBuild v)
    (w : Option (Fin k)) (tr : Bool) :
    SweepBuild (fun c n z => match w with
      | none => fun _ => (∑ i, v c n z i) / n
      | some j => if tr then Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (v c n z)
        else Ops.linear (1 / Real.sqrt n) (blk z.2 j) (v c n z)) := by
  intro T
  obtain ⟨B, hTB, f, hf, he⟩ := hv T
  let K := B.H
  let lift (g : Test r (d + 1) K) : NoRank.Initial.Kernel r (d + 1) (K + 1) :=
    segmentKernel id 0 (Nat.zero_add _).le (by omega) g
  let Q₀ := appendStep B.P K w (lift f) (lift f)
  let Q : Program k (d + 1) r := { Q₀ with tr := fun j => if j = K + 1 then tr else Q₀.tr j }
  have hlf : Joint (lift f) := joint_reindex hf _ _
  have hI := (appendStep_regular B.P w B.inputs (fun j => Or.inl (B.moments j)) hlf (Or.inl hlf)).1
  have hψ (j : ℕ) : Joint (Q.ψ j) := by
    by_cases h : j ≤ K
    · simpa only [Q, Q₀, appendStep, if_pos h] using B.moments j
    · by_cases hj : j = K + 1
      · subst j
        simpa [Q, Q₀, appendStep] using hlf
      · simp only [Q, Q₀, appendStep, if_neg h, dif_neg hj]
        exact (GenX.plx_const 0).pl
  let R : SweepTape k d r := ⟨K + 2, Q, hI, hψ⟩
  have rows (c) {n : ℕ} (z : Draw k d n) (j : ℕ) (hj : j ≤ K + 1) :
      Q.rows j c z = Q₀.rows j c z := by
    induction j with
    | zero => rfl
    | succ j ih =>
      have hr := ih (Nat.le_of_succ_le hj)
      have ht : Q.tr j = Q₀.tr j := if_neg (by omega)
      unfold Program.rows at hr ⊢
      simp only [IV.gvarsV, ht, hr] <;> rfl
  have args (g : Test r (d + 1) K) (c) {n : ℕ} (z : Draw k d n) (i : Fin n) :
      lift g (Fin.append c (fun j : Fin (K + 1) => Q.momentAt (K + 1) c z j.val))
        (Fin.append (z.1 i) (Q.rows (K + 1) c z i)) =
      g (Fin.append c (fun j : Fin (K + 1) => B.P.momentAt K c z j.val))
        (Fin.append (z.1 i) (B.P.rows K c z i)) := by
    unfold Program.momentAt
    rw [rows c z _ le_rfl]
    exact appendStep_args B.P w (lift f) (lift f) g c z i
  refine ⟨R, ?_, ?_⟩
  · intro x hx
    obtain ⟨g, hg, hge⟩ := hTB x hx
    let g' : Test r (d + 1) (K + 2) :=
      segmentKernel id 0 (by omega) (by omega) (lift g)
    refine ⟨g', joint_reindex (joint_reindex hg _ _) _ _, ?_⟩
    intro c n hn z i
    exact (sweep_prefix_args Q (Nat.le_succ (K + 1)) (lift g) c z i).trans
      ((args g c z i).trans (hge c n hn z i))
  · cases w with
    | none =>
      let j : Fin (K + 3) := ⟨K + 1, by omega⟩
      refine ⟨fun c _ => c (Fin.natAdd r j), (GenX.plx_coord _).pl, ?_⟩
      intro c n hn z i
      simp only [R, Fin.append_right]
      change Q.momentAt (K + 2) c z (K + 1) = _
      rw [moments_prefix Q c z (Nat.le_succ (K + 1)) le_rfl]
      change IV.momV _ _ _ (K + 1) = _
      rw [IV.momV_eq, dif_pos le_rfl]
      apply congrArg (fun s : ℝ => s / n)
      apply Finset.sum_congr rfl
      intro a _
      have hQ : Q.ψ (K + 1) = lift f := by simp [Q, Q₀, appendStep]
      change Q.ψ (K + 1) _ _ = _
      rw [hQ]
      exact (args f c z a).trans (he c n hn z a)
    | some a =>
      let j := Fin.last (K + 1)
      refine ⟨fun _ x => x (Fin.natAdd (d + 1) j), (GenX.plx_coord _).pl, ?_⟩
      intro c n hn z i
      simp only [R, Fin.append_right]
      have hw : blk (zeroExtend z.2) (Q.matIndex (K + 1)) = blk z.2 a := by
        have hm : Q.matIndex (K + 1) = a.castSucc := by simp [Q, Q₀, Program.matIndex, appendStep]
        rw [hm]
        funext u b
        simp only [blk, zeroExtend, Fin.snoc_castSucc]
      have hx : IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1 (Q.rows (K + 1) c z) = v c n z := by
        funext b
        have hi : Q.input (K + 1) = lift f := by simp [Q, Q₀, Program.input, appendStep]
        have hσ : Q.σ (K + 1) = 1 := by simp [Q, Q₀, appendStep]
        change Q.σ (K + 1) * Q.input (K + 1) _ _ = _
        rw [hi, hσ, one_mul]
        exact (args f c z b).trans (he c n hn z b)
      have ht : Q.tr (K + 1) = tr := if_pos rfl
      simp only [Program.rows, IV.gvarsV] at hx
      simp only [j, Program.rows, IV.gvarsV, Fin.snoc_last, ht, hw, hx]

/-- Thread two decoders through the same prefix before applying a binary row map. -/
private lemma sweep_binary {v w : (Fin r → ℝ) → Rows k d} (hv : SweepBuild v) (hw : SweepBuild w)
    (F : ℝ → ℝ → ℝ)
    (hF : ∀ {m} {f g : (Fin m → ℝ) → ℝ}, GenX.Plx f → GenX.Plx g → GenX.Plx (fun x => F (f x) (g x))) :
    SweepBuild (fun c n z i => F (v c n z i) (w c n z i)) := by
  intro T
  obtain ⟨B, hTB, h⟩ := hv T
  obtain ⟨Q, hBQ, g, hg, hge⟩ := hw B
  obtain ⟨f, hf, hfe⟩ := hBQ _ h
  refine ⟨Q, fun x hx => hBQ x (hTB x hx), fun c u => F (f c u) (g c u), ?_, ?_⟩
  · obtain ⟨L, p, h₁⟩ := hf
    obtain ⟨M, q, h₂⟩ := hg
    exact (hF (LocPL.of_pl h₁) (LocPL.of_pl h₂)).pl
  · intro c n hn z i
    beta_reduce
    rw [hfe c n hn z i, hge c n hn z i]

/-- Compile each row term starting after all previously requested terms. -/
private lemma sweep_build {v : (Fin r → ℝ) → Rows k d} (hv : SweepRow v) : SweepBuild v := by
  induction hv with
  | initial f hf =>
    intro T
    refine ⟨T, fun _ h => h, fun _ x => f (fun i => x (Fin.castAdd T.H i)), ?_, ?_⟩
    · obtain ⟨L, p, hp⟩ := hf.pl
      exact (LocPL.comp_pl hp (Θ := ℝ) (θ₀ := 0)
        (F := fun i _ x => x (Fin.natAdd (r + (T.H + 1)) (Fin.castAdd T.H i)))
        (fun i => GenX.plx_coord _)).pl_at
    · intro c n hn z i
      simp only [Fin.append_left]
  | scalar f hf =>
    intro T
    refine ⟨T, fun _ h => h, fun c _ => f (fun i => c (Fin.castAdd (T.H + 1) i)), ?_, ?_⟩
    · obtain ⟨L, p, hp⟩ := hf.pl
      exact (LocPL.comp_pl hp (Θ := ℝ) (θ₀ := 0)
        (F := fun i _ (x : Fin ((r + (T.H + 1)) + (d + 1 + T.H)) → ℝ) =>
          x (Fin.castAdd (d + 1 + T.H) (Fin.castAdd (T.H + 1) i)))
        (fun i => GenX.plx_coord _)).pl_at
    · intro c n hn z i
      simp only [Fin.append_left]
  | map _ f hf ih =>
    intro T
    obtain ⟨Q, hQ, g, hg, he⟩ := ih T
    refine ⟨Q, hQ, fun c x => f (g c x), ?_, fun c n hn z i => congrArg f (he c n hn z i)⟩
    obtain ⟨L, p, hp⟩ := hf.pl
    obtain ⟨M, q, hq⟩ := hg
    exact (LocPL.comp_pl hp (Θ := ℝ) (θ₀ := 0) (F := fun _ _ x => NoRank.stacked g x)
      (fun _ => LocPL.of_pl hq)).pl_at
  | add _ _ ih ih' => exact sweep_binary ih ih' (· + ·) (fun h g => h.add g)
  | sub _ _ ih ih' => exact sweep_binary ih ih' (· - ·) (fun h g => h.sub g)
  | mul _ _ ih ih' => exact sweep_binary ih ih' (· * ·) (fun h g => h.mul g)
  | @sum p v _ ih =>
    have h (s : Finset (Fin p)) : SweepBuild (fun c n z i => ∑ j ∈ s, v j c n z i) := by
      induction s using Finset.induction_on with
      | empty =>
        simp only [Finset.sum_empty]
        intro T
        exact ⟨T, fun _ h => h, fun _ _ => 0, (GenX.plx_const 0).pl, fun _ _ _ _ _ => rfl⟩
      | insert j s hj hs =>
        simpa only [Finset.sum_insert hj] using sweep_binary (ih j) hs (· + ·) (fun a b => a.add b)
    exact h Finset.univ
  | gram _ _ ih ih' =>
    exact sweep_emit (sweep_binary ih ih' (· * ·) (fun h g => h.mul g)) none false
  | matrix _ j tr ih => exact sweep_emit ih (some j) tr
  | congr _ he ih =>
    intro T
    obtain ⟨Q, hQ, f, hf, hfe⟩ := ih T
    exact ⟨Q, hQ, f, hf, fun c n hn z i => (hfe c n hn z i).trans (he c n hn z i)⟩

end SweepCompiler

open NoRank.Initial in
/-- Lower a shared-register row expression to a tape ending in its empirical mean. -/
private lemma sweepRow_mean {r : ℕ} {v : (Fin r → ℝ) → Rows k d} (hv : SweepRow v) :
    ∃ (H : ℕ) (P : Program k (d + 1) r) (o : Readout r (d + 1) H),
      (∀ j < H, Joint (P.input j)) ∧ (∀ j ≤ H, Joint (P.ψ j)) ∧ o.Regular ∧
      ∀ c n, 0 < n → ∀ z : Draw k d n, P.eval o c z = (∑ i, v c n z i) / n := by
  let P : Program k (d + 1) r := ⟨fun _ => none, fun _ => false, fun _ => 0,
    fun _ _ _ => 0, fun _ _ _ => 0⟩
  let T : SweepTape k d r := ⟨0, P, fun _ => (GenX.plx_const 0).pl, fun _ => (GenX.plx_const 0).pl⟩
  obtain ⟨Q, _, f, hf, he⟩ := sweep_build hv T
  refine ⟨Q.H, Q.P, .test f, fun j _ => Q.inputs j, fun j _ => Q.moments j, hf, ?_⟩
  intro c n hn z
  exact congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun i _ => he c n hn z i)

/-- Keep both actions of each trained matrix, so the next rank-one update needs only a Gram. -/
structure SweepActions {r : ℕ}
    (W : (Fin r → ℝ) → (n : ℕ) → Draw k d n → Weights k d n) : Prop where
  input (x : Input d) : SweepRow (fun c n z => Training.hid (W c n z).input x)
  hidden (j : Fin k) (tr : Bool) {v : (Fin r → ℝ) → Rows k d} (hv : SweepRow v) :
    SweepRow (fun c n z => if tr then Ops.linearT 1 ((W c n z).hidden j) (v c n z)
      else Ops.linear 1 ((W c n z).hidden j) (v c n z))
  readout : SweepRow (fun c n z => (W c n z).readout)

/-- Evaluate the forward sweep before using its gates in the reverse sweep. -/
lemma SweepActions.rows {r : ℕ} {W : (Fin r → ℝ) → (n : ℕ) → Draw k d n → Weights k d n}
    (hW : SweepActions W) (hφ : Smooth N.act) (x : Input d) (l : Layer k) :
    SweepRow (fun c n z => (W c n z).x N.act x l) ∧ SweepRow (fun c n z => (W c n z).back N.act x l) := by
  have reg (g) (hg : g = N.act ∨ g = deriv N.act) : GenX.Plx (fun y : Fin 1 → ℝ => g (y 0)) := by
    obtain ⟨L, p, hp⟩ := hφ.2 g (by rcases hg with rfl | rfl <;> simp)
    exact LocPL.of_pl hp
  have pre (j : Layer k) : SweepRow (fun c n z => (W c n z).h N.act x j) := by
    induction j using Fin.induction with
    | zero => simpa only [weights_h_zero] using hW.input x
    | succ j ih =>
      have h := hW.hidden j false (ih.map N.act (reg _ (Or.inl rfl)))
      simp only [Bool.false_eq_true, if_false] at h
      simp only [weights_h_succ]
      exact h
  refine ⟨(pre l).map N.act (reg _ (Or.inl rfl)), ?_⟩
  induction l using Fin.reverseInduction with
  | last =>
    simpa only [Weights.back, Fin.reverseInduction_last] using
      hW.readout.mul ((pre (Fin.last k)).map _ (reg _ (Or.inr rfl)))
  | cast j ih =>
    have ht := hW.hidden j true ih
    simpa only [if_true, Weights.back, Fin.reverseInduction_castSucc] using
      ht.mul ((pre j.castSucc).map _ (reg _ (Or.inr rfl)))

/-- A normalized rank-one update contracts against the probe through one empirical Gram. -/
private lemma frozenStep_hidden {n : ℕ} (b : FrozenRates k) (w : Weights k d n)
    (x : Input d) (g : ℝ) (j : Fin k) (tr : Bool) (v : Fin n → ℝ) (i : Fin n) :
    let W := frozenStep N b w x g
    (if tr then Ops.linearT 1 (W.hidden j) v else Ops.linear 1 (W.hidden j) v) i =
      (if tr then Ops.linearT 1 (w.hidden j) v else Ops.linear 1 (w.hidden j) v) i -
      b.stepH j.succ * g * (if tr then w.x N.act x j.castSucc i else w.back N.act x j.succ i) *
        Training.gram (if tr then w.back N.act x j.succ else w.x N.act x j.castSucc) v := by
  have hfan : widthScale n (1 - AbcParam.firstIndicator j.succ) = (n : ℝ)⁻¹ := by
    simp [AbcParam.firstIndicator, widthScale, Real.rpow_neg_one]
  cases tr <;> simp only [frozenStep, hfan, Bool.false_eq_true, if_false, if_true,
    Ops.linear_apply, Ops.linearT_apply, mul_one, Training.gram, sub_mul, mul_sub,
    Finset.sum_sub_distrib, div_eq_mul_inv]
  all_goals
    congr 1
    simp only [Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a _
    ring

/-- Input-layer contractions retain the fixed fan-in factor at both ends of the update. -/
private lemma frozenStep_input {n : ℕ} (b : FrozenRates k) (w : Weights k d n)
    (x y : Input d) (g : ℝ) (i : Fin n) :
    Training.hid (frozenStep N b w x g).input y i = Training.hid w.input y i -
      b.stepH 0 * g * w.back N.act x 0 i * ((∑ j, x j * y j) * (1 / Real.sqrt d) ^ 2) := by
  have hfan : widthScale n (1 - AbcParam.firstIndicator (0 : Layer k)) = 1 := by
    simp [AbcParam.firstIndicator, widthScale]
  simp only [Training.hid, Ops.linear_apply, frozenStep, hfan, mul_one, sub_mul, Finset.sum_sub_distrib]
  congr 1
  simp only [Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

open NoRank.Initial in
/-- Compile normalized rank-one SGD with arbitrary jointly PL coefficient registers. -/
private lemma frozen_rates_tape (hφ : Smooth N.act) (hi : N.param.InitStable) (u : Routine d)
    (t : ℕ) (ξ : Input d) {r : ℕ} (b : (Fin r → ℝ) → FrozenRates k)
    (a : ℕ → (Fin r → ℝ) → ℝ)
    (hiV : GenX.Plx (fun c => (b c).initV)) (hsV : GenX.Plx (fun c => (b c).stepV))
    (hsH : ∀ l, GenX.Plx (fun c => (b c).stepH l)) (hgV : GenX.Plx (fun c => (b c).gramV))
    (hgH : ∀ l, GenX.Plx (fun c => (b c).gramH l)) (ha : ∀ j ≤ t, GenX.Plx (a j)) :
    ∃ (H : ℕ) (P : Program k (d + 1) r) (o : Readout r (d + 1) H),
      (∀ j < H, Joint (P.input j)) ∧ (∀ j ≤ H, Joint (P.ψ j)) ∧ o.Regular ∧
      ∀ c n, 0 < n → ∀ z : Draw k d n, P.eval o c z =
        frozenDifference N (b c) u t ξ (fun j => a j c) z := by
  let W (j : ℕ) (c : Fin r → ℝ) (n : ℕ) (z : Draw k d n) :=
    frozenWalk N (b c) u (fun s => a s c) z j
  have actions (j : ℕ) (hj : j ≤ t + 1) : SweepActions (W j) := by
    induction j with
    | zero =>
      constructor
      · intro x
        have hf : GenX.Plx (Training.hrow x) :=
          (GenX.plx_sum _ fun i : Fin d => (GenX.plx_coord i.castSucc).mul (GenX.plx_const (x i))).mul
            (GenX.plx_const (1 / Real.sqrt d))
        apply (SweepRow.initial _ hf).congr
        intro c n hn z i
        have h₀ : N.param.initCost 0 = 0 := by simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer k)
        change Training.hrow x (z.1 i) = Training.hid (initWeights N.param z).input x i
        simpa only [initWeights, h₀, widthScale, neg_zero, Real.rpow_zero, one_mul] using
          (Training.hid_Ue z.1 x i).symm
      · intro l tr v hv
        apply (hv.matrix l tr).congr
        intro c n hn z i
        have hl : N.param.initCost l.succ.castSucc = 1 / 2 := by
          simpa [AbcParam.firstIndicator] using hi.1 l.succ
        have hp : widthScale n (N.param.initCost l.succ.castSucc) = 1 / Real.sqrt n := by
          rw [hl, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
          exact (one_div _).symm
        cases tr <;> simp only [W, frozenWalk, initWeights, hp, Bool.false_eq_true, if_false, if_true,
          Ops.linear_apply, Ops.linearT_apply, mul_one, Finset.sum_mul] <;>
          exact Finset.sum_congr rfl fun j _ => by ring
      · exact (SweepRow.scalar _ hiV).mul (SweepRow.initial Training.vrow (GenX.plx_coord _))
    | succ j ih =>
      have old := ih (Nat.le_of_succ_le hj)
      let x := u.sample j
      have g : SweepRow (k := k) (d := d) (fun c _ _ _ => u.η * a j c) :=
        SweepRow.scalar _ ((GenX.plx_const u.η).mul (ha j (Nat.le_of_succ_le_succ hj)))
      have rows := fun l => old.rows N hφ x l
      constructor
      · intro y
        let dot := (∑ p, x p * y p) * (1 / Real.sqrt d) ^ 2
        have coeff := (SweepRow.scalar _ (hsH 0)).mul g
        have corr := (coeff.mul (rows 0).2).mul (SweepRow.scalar (fun _ => dot) (GenX.plx_const _))
        exact ((old.input y).sub corr).congr fun c n _ z i =>
          (frozenStep_input N (b c) (W j c n z) x y (u.η * a j c) i).symm
      · intro l tr v hv
        have coeff := (SweepRow.scalar _ (hsH l.succ)).mul g
        cases tr with
        | false =>
          have corr := (coeff.mul (rows l.succ).2).mul (((rows l.castSucc).1).gram hv)
          exact ((old.hidden l false hv).sub corr).congr fun c n _ z i =>
            (frozenStep_hidden N (b c) (W j c n z) x (u.η * a j c) l false (v c n z) i).symm
        | true =>
          have corr := (coeff.mul (rows l.castSucc).1).mul (((rows l.succ).2).gram hv)
          exact ((old.hidden l true hv).sub corr).congr fun c n _ z i =>
            (frozenStep_hidden N (b c) (W j c n z) x (u.η * a j c) l true (v c n z) i).symm
      · exact old.readout.sub (((SweepRow.scalar _ hsV).mul g).mul (rows (Fin.last k)).1)
  have gram (j j' : ℕ) (hj : j ≤ t + 1) (hj' : j' ≤ t + 1) :
      SweepRow (fun c n z _ => frozenGram N (b c) (W j c n z) (W j' c n z) ξ (u.sample t)) := by
    have left := fun l => (actions j hj).rows N hφ ξ l
    have right := fun l => (actions j' hj').rows N hφ (u.sample t) l
    let l := Fin.last k
    have out := (SweepRow.scalar _ hgV).mul (((left l).1).gram (right l).1)
    apply out.add
    apply SweepRow.sum
    intro p
    apply ((SweepRow.scalar _ (hgH p)).mul (((left p).2).gram (right p).2)).mul
    cases p using Fin.cases with
    | zero =>
      exact SweepRow.scalar (fun _ => Training.gram ξ (u.sample t)) (GenX.plx_const _)
    | succ p => exact ((left p.castSucc).1).gram (right p.castSucc).1
  have diff := (SweepRow.scalar (fun _ : Fin r → ℝ => u.η) (GenX.plx_const _)).mul
    ((gram 0 0 (Nat.zero_le _) (Nat.zero_le _)).sub (gram (t + 1) t le_rfl (Nat.le_succ _)))
  obtain ⟨H, P, o, hP, hψ, ho, he⟩ := sweepRow_mean diff
  refine ⟨H, P, o, hP, hψ, ho, fun c n hn z => (he c n hn z).trans ?_⟩
  exact mean_const hn (frozenDifference N (b c) u t ξ (fun j => a j c) z)

/-- Reinsert the physical readout scale into one update on the very same draw. -/
private lemma frozenStep_live {n : ℕ} (hn : 0 < n) (b : FrozenRates k) (u : Routine d)
    (j : ℕ) (v : ℝ) (w : Weights k d n)
    (m : ℝ) (hm : m = min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)))
    (hH : ∀ l, b.stepH l = widthScale n (N.param.layerR l))
    (hV : b.stepV = widthScale n (N.param.stepCost (Fin.last _) - m)) :
    frozenStep N b (readoutUnits w (widthScale n (-m))) (u.sample j) (u.η * v) =
      readoutUnits (slopeWeights N u j w v) (widthScale n (-m)) := by
  have hrate (l : Layer k) :
      b.stepH l * widthScale n (1 - AbcParam.firstIndicator l) * widthScale n (-m) =
        widthScale n (N.param.stepCost l.castSucc) := by
    rw [hH, ← widthScale_add hn, ← widthScale_add hn]
    congr 1
    simp only [AbcParam.layerR, AbcParam.bodyCost, ← hm]
    ring
  have hout : b.stepV = widthScale n (-m) * widthScale n (N.param.stepCost (Fin.last _)) := by
    rw [hV, ← widthScale_add hn]
    congr 1
    ring
  have hx (x : Input d) (l : Layer k) :
      (readoutUnits w (widthScale n (-m))).x N.act x l = w.x N.act x l := rfl
  simp only [frozenStep, back_readoutUnits, hx, slopeWeights, Weights.step, frozenRoutine,
    deriv_const_mul_id']
  dsimp only [readoutUnits]
  congr 1
  · funext i a
    rw [← hrate (0 : Layer k)]
    ring
  · funext l i a
    rw [← hrate l.succ]
    ring
  · funext i
    rw [hout]
    ring

/-- With the hidden rates zero, readout motion can only affect a hidden block with nonzero weight. -/
private lemma frozenDifference_zero {n : ℕ} (b : FrozenRates k) (u : Routine d) (t : ℕ)
    (ξ : Input d) (a : ℕ → ℝ) (z : Draw k d n) (hh : ∀ l, b.stepH l = 0)
    (hv : b.stepV = 0 ∨ ∀ l, b.gramH l = 0) :
    frozenDifference N b u t ξ a z = 0 := by
  let w := frozenWalk N b u a z
  have hweights (j : ℕ) : (w j).input = (w 0).input ∧ (w j).hidden = (w 0).hidden ∧
      (b.stepV = 0 → (w j).readout = (w 0).readout) := by
    induction j with
    | zero => exact ⟨rfl, rfl, fun _ => rfl⟩
    | succ j ih =>
      change (frozenStep N b (w j) _ _).input = _ ∧ (frozenStep N b (w j) _ _).hidden = _ ∧
        (b.stepV = 0 → (frozenStep N b (w j) _ _).readout = _)
      simp only [frozenStep, hh, zero_mul, sub_zero]
      exact ⟨ih.1, ih.2.1, fun h => by simpa only [h, zero_mul, sub_zero] using ih.2.2 h⟩
  have hgram : frozenGram N b (w (t + 1)) (w t) ξ (u.sample t) =
      frozenGram N b (w 0) (w 0) ξ (u.sample t) := by
    rcases hv with h | h
    · have eqWeights (v v' : Weights k d n) (hU : v.input = v'.input) (hW : v.hidden = v'.hidden)
          (hr : v.readout = v'.readout) : v = v' := by
        cases v
        cases v'
        congr <;> assumption
      have hw (j : ℕ) : w j = w 0 := eqWeights _ _ (hweights j).1 (hweights j).2.1 ((hweights j).2.2 h)
      rw [hw (t + 1), hw t]
    · have hx (j : ℕ) : (w j).x N.act = (w 0).x N.act := by
        funext x l i
        simp only [Weights.x, Weights.h, (hweights j).1, (hweights j).2.1]
      simp only [frozenGram, h, zero_mul, Finset.sum_const_zero, add_zero]
      rw [hx (t + 1), hx t]
  change u.η * (_ - frozenGram N b (w (t + 1)) (w t) ξ (u.sample t)) = 0
  rw [hgram, sub_self, mul_zero]

/-- The live coefficients recover the actual pre-step and trial weights and their selected block. -/
private lemma frozenDifference_live {n : ℕ} (hn : 0 < n) (b : FrozenRates k) (u : Routine d)
    (t : ℕ) (ξ : Input d) (v : ℝ) (a a' : ℕ → ℝ) (z : Draw k d n) (body : Bool)
    (m : ℝ) (hm : m = min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)))
    (hiV : b.initV = widthScale n (N.param.initCost (Fin.last _) - m))
    (hsV : b.stepV = widthScale n (N.param.stepCost (Fin.last _) - m))
    (hsH : ∀ l, b.stepH l = widthScale n (N.param.layerR l))
    (hgV : b.gramV = if body then 0 else widthScale n (N.param.stepCost (Fin.last _) - 1))
    (hgH : ∀ l, b.gramH l = if body then widthScale n (m + N.param.layerR l - 1) else 0)
    (ha : ∀ j < t, a' j = a j) (ht : a' t = v) :
    frozenDifference N b u t ξ a' z =
      let w := state N (frozenRoutine u a) t z
      let w₀ := initWeights N.param z
      u.η * (normalizedBlockGram N body w₀ w₀ ξ (u.sample t) -
        normalizedBlockGram N body (slopeWeights N u t w v) w ξ (u.sample t)) := by
  let W := frozenWalk N b u a' z
  let U := fun w : Weights k d n => readoutUnits w (widthScale n (-m))
  have init : W 0 = U (initWeights N.param z) := by
    have he : N.param.initCost (Fin.last _) - m = -m + N.param.initCost (Fin.last _) := by ring
    simp only [W, U, frozenWalk, readoutUnits, initWeights, hiV, he, widthScale_add hn, mul_assoc]
  have hist (j : ℕ) (hj : j ≤ t) : W j = U (state N (frozenRoutine u a) j z) := by
    induction j with
    | zero => exact init
    | succ j ih =>
      change frozenStep N b (W j) (u.sample j) (u.η * a' j) = _
      rw [ih (Nat.le_of_succ_le hj), ha j (Nat.lt_of_succ_le hj)]
      change frozenStep N b (readoutUnits _ _) _ _ = _
      rw [frozenStep_live N hn b u j (a j) _ m hm hsH hsV]
      simp only [state, trajectory, slopeWeights, Weights.step, frozenRoutine, deriv_const_mul_id']
      rfl
  have trial : W (t + 1) = U (slopeWeights N u t (state N (frozenRoutine u a) t z) v) := by
    change frozenStep N b (W t) _ _ = _
    rw [hist t le_rfl, ht]
    exact frozenStep_live N hn b u t v _ m hm hsH hsV
  have gram (w w' : Weights k d n) : frozenGram N b (U w) (U w') ξ (u.sample t) =
      normalizedBlockGram N body w w' ξ (u.sample t) := by
    cases body <;> simp only [frozenGram, normalizedBlockGram, hgV, hgH, U, back_readoutUnits,
      Bool.false_eq_true, if_false, if_true, zero_mul, Finset.sum_const_zero, add_zero, zero_add, ← hm] <;> rfl
  change u.η * (frozenGram N b (W 0) (W 0) _ _ - frozenGram N b (W (t + 1)) (W t) _ _) = _
  rw [init, trial, hist t le_rfl, gram, gram]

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
  classical
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let m := min s q
  let first := α ≤ q - m
  let e (l : Layer k) := m + N.param.layerR l - 1
  let D := (t + 1) + ((k + 1) + ((k + 1) + 3))
  let I (j : ℕ) : Fin D := Fin.castAdd _ (⟨min j t, Nat.lt_succ_of_le (min_le_right j t)⟩ : Fin (t + 1))
  let J (l : Layer k) : Fin D := Fin.natAdd (t + 1) (Fin.castAdd _ l)
  let K (l : Layer k) : Fin D := Fin.natAdd (t + 1) (Fin.natAdd (k + 1) (Fin.castAdd 3 l))
  let L (i : Fin 3) : Fin D := Fin.natAdd (t + 1) (Fin.natAdd (k + 1) (Fin.natAdd (k + 1) i))
  let gain (split : Prop) [Decidable split] (x y : ℝ) := if split then x * y else y
  let rates (c : Fin (D + 1) → ℝ) : FrozenRates k :=
    ⟨c (L 0).castSucc, gain first (c (Fin.last D)) (c (L 1).castSucc),
     fun l => c (Fin.last D) * c (J l).castSucc, c (L 2).castSucc,
     fun l => gain (¬ first) (c (Fin.last D)) (c (K l).castSucc)⟩
  let slope (j : ℕ) (c : Fin (D + 1) → ℝ) := c (I j).castSucc
  have hgain (p : Prop) [Decidable p] (i : Fin D) :
      GenX.Plx (fun c : Fin (D + 1) → ℝ => gain p (c (Fin.last D)) (c i.castSucc)) := by
    by_cases h : p
    · simpa only [gain, if_pos h] using (GenX.plx_coord (Fin.last D)).mul (GenX.plx_coord i.castSucc)
    · simpa only [gain, if_neg h] using (GenX.plx_coord i.castSucc)
  obtain ⟨H, P, o, hP, hψ, ho, heval⟩ := frozen_rates_tape N hφ hi u t ξ rates slope
    (GenX.plx_coord _) (hgain first _) (fun l => (GenX.plx_coord _).mul (GenX.plx_coord _))
    (GenX.plx_coord _) (fun l => hgain (¬ first) _) (fun _ _ => GenX.plx_coord _)
  let R := max B 1
  refine ⟨D, H, P, o, R, zero_le_one.trans (le_max_right _ _), hP, hψ, ho, ?_⟩
  intro n hn a ha v hv body
  let pow (p : Prop) [Decidable p] (b : ℝ) := widthScale n (if p then b - α else b)
  let hist (j : Fin (t + 1)) := if j.val < t then a j.val else v
  let rows (l : Layer k) := widthScale n (N.param.layerR l - α)
  let blocks (l : Layer k) := if body then pow (¬ first) (e l) else 0
  let tail : Fin 3 → ℝ := ![widthScale n (s - m), pow first (q - m),
    if body then 0 else widthScale n (q - 1)]
  let c : Fin D → ℝ := Fin.append hist (Fin.append rows (Fin.append blocks tail))
  have bound {b : ℝ} (hb : 0 ≤ b) : ‖widthScale n b‖ ≤ R := by
    rw [Real.norm_eq_abs, widthScale, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
    exact (Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) (neg_nonpos.mpr hb)).trans
      (le_max_right _ _)
  have hq' : 0 ≤ q - m := sub_nonneg.mpr (min_le_right _ _)
  have he' (h : ¬ first) (l : Layer k) : α ≤ e l := hchart.resolve_left h l
  have hc : ‖c‖ ≤ R := by
    apply (pi_norm_le_iff_of_nonneg (zero_le_one.trans (le_max_right B 1))).2
    intro i
    refine Fin.addCases (fun j => ?_) (fun i => ?_) i
    · by_cases hj : j.val < t
      · simpa only [c, Fin.append_left, hist, if_pos hj, Real.norm_eq_abs] using
          (ha j.val hj).trans (le_max_left B 1)
      · simpa only [c, Fin.append_left, hist, if_neg hj, Real.norm_eq_abs] using
          hv.trans (le_max_left B 1)
    · refine Fin.addCases (fun l => ?_) (fun i => ?_) i
      · simp only [c, Fin.append_right, Fin.append_left, rows]
        exact bound (sub_nonneg.mpr (hrow l))
      · refine Fin.addCases (fun l => ?_) (fun i => ?_) i
        · simp only [c, Fin.append_right, Fin.append_left, blocks]
          cases body with
          | false => simpa using (zero_le_one.trans (le_max_right B 1))
          | true =>
            apply bound
            by_cases h : first
            · simpa [pow, h, e, m, s, q] using hbody l
            · simpa [pow, h] using sub_nonneg.mpr (he' h l)
        · simp only [c, Fin.append_right]
          fin_cases i
          · exact bound (sub_nonneg.mpr (min_le_left _ _))
          · apply bound
            by_cases h : first
            · simpa [pow, h] using sub_nonneg.mpr h
            · simpa [pow, h] using hq'
          · cases body with
            | false => exact bound (sub_nonneg.mpr hq)
            | true => simpa [tail, R] using (zero_le_one.trans (le_max_right B 1))
  refine ⟨c, hc, ?_⟩
  intro z
  let τ := widthScale n α
  have live (p : Prop) [Decidable p] (b : ℝ) : gain p τ (pow p b) = widthScale n b := by
    by_cases h : p
    · simp only [gain, pow, if_pos h, τ, ← widthScale_add hn,
        show α + (b - α) = b by ring]
    · simp only [gain, pow, if_neg h]
  have liveH (l : Layer k) : (rates (Fin.snoc c τ)).gramH l =
      if body then widthScale n (e l) else 0 := by
    cases body with
    | false =>
      simp only [rates, K, c, blocks, Fin.snoc_last, Fin.snoc_castSucc, Fin.append_left,
        Fin.append_right, Bool.false_eq_true, if_false]
      by_cases h : first <;> simp [gain, h]
    | true =>
      simpa only [rates, K, c, blocks, Fin.snoc_last, Fin.snoc_castSucc, Fin.append_left,
        Fin.append_right, if_true] using live (¬ first) (e l)
  have hh (j : ℕ) (hj : j < t) : slope j (Fin.snoc c τ) = a j := by
    simp only [slope, Fin.snoc_castSucc, I, c, Fin.append_left, hist]
    simp [min_eq_left hj.le, hj]
  have ht : slope t (Fin.snoc c τ) = v := by
    simp only [slope, Fin.snoc_castSucc, I, c, Fin.append_left, hist]
    simp
  have hlive := frozenDifference_live N hn (rates (Fin.snoc c τ)) u t ξ v a
    (fun j => slope j (Fin.snoc c τ)) z body m rfl
    (by
      simp only [rates, L, Fin.snoc_castSucc, c, Fin.append_right]
      rfl)
    (by
      simp only [rates, L, Fin.snoc_castSucc, Fin.snoc_last, c, Fin.append_right]
      exact live first (q - m))
    (fun l => by
      simp only [rates, J, Fin.snoc_castSucc, Fin.snoc_last, c, Fin.append_right, Fin.append_left, rows, τ]
      rw [← widthScale_add hn, show α + (N.param.layerR l - α) = N.param.layerR l by ring])
    (by
      simp only [rates, L, Fin.snoc_castSucc, c, Fin.append_right]
      rfl) liveH hh ht
  have hzero := frozenDifference_zero N (rates (Fin.snoc c 0)) u t ξ
    (fun j => slope j (Fin.snoc c 0)) z (fun l => by simp [rates])
    (by
      by_cases h : first
      · exact Or.inl (by simp [rates, gain, h])
      · exact Or.inr (fun l => by simp [rates, gain, h]))
  rw [heval _ n hn z, heval _ n hn z, hzero, sub_zero]
  exact hlive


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
    exact Programs.Tight.of_tendsto _ (h.comp abs continuous_abs.continuousAt)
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
        have herr := Programs.Tight.of_tendsto _ (hR.comp abs continuous_abs.continuousAt)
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
        have hk := Programs.Tight.of_tendsto _ ((hK ξ (u.sample t)).comp abs continuous_abs.continuousAt)
        have hstep := (hk.mul hg fun _ _ => abs_nonneg _).const_mul (abs_nonneg u.η)
        have herr := Programs.Tight.of_tendsto _ ((hR t ξ).comp abs continuous_abs.continuousAt)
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
