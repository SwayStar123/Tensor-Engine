import TensorEngine.Proofs.TP4Class.Analytic.Observables
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped BigOperators Topology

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

/-- Conditional Gaussian readout of the initialization Gram [MP:384–399]. -/
theorem initial_law (hφ : Smooth N.act) (hi : N.param.InitStable) :
    ∃ law, InitialLaw N law ∧ GaussianInitialization N law := by
  sorry

/-- Each surviving block is a product of positive covariance kernels [MP:654–663, 733–736]. -/
theorem tangent_positive (hφ : Smooth N.act) : PositiveKernel (tangentKernel N) := by
  sorry

/-- Euler's kernel recursion transfers a joint initialization law by continuous mapping [MP:133–141]. -/
theorem dynamics_of_residual {K : Kernel d} {law : ProbabilityMeasure (Input d → ℝ)}
    (hi : InitialLaw N law) (hr : KernelResidual N K) :
    PanelDynamics N K law := by
  sorry

/-- BP-like initialization contracts each active hidden block into Σᵐᴸ [MP:582–584, 654–675]. -/
theorem finite_tangent_limit (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r)
    (ξ ζ : Input d) : AtLimit (finiteTangent N ξ ζ) (tangentKernel N ξ ζ) := by
  sorry

/-- Freeze the loss slopes on a compact scalar set before linearizing the forward trace [MP:675–724]. -/
theorem tangent_linearization (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r)
    (u : Routine d) (t : ℕ) (ξ : Input d) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => drawLaw k d n {z | ε ≤ |logits N u (t+1) ξ n z - logits N u t ξ n z +
      u.η * finiteTangent N ξ (u.sample t) n z * predictionGradient N u t n z|}) atTop (𝓝 0) := by
  sorry

/-- The first-order logit increment on the executed trajectory [MP:675–765, thm:kerneldynamics]. -/
theorem positive_r_residual (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : 0 < N.param.r) :
    KernelResidual N (tangentKernel N) := by
  sorry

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
