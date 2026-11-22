import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Soundness.RatesBasic
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped BigOperators ENNReal Topology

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
      simpa only [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply] using
        (continuous_finsetSum Finset.univ fun j _ => (hu i j).mul
          (continuous_const : Continuous (fun _ : Ω => ξ j))).mul
          (continuous_const : Continuous (fun _ : Ω => 1 / Real.sqrt d))
    · rename_i l ih
      intro i
      simpa only [Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one] using
        continuous_finsetSum Finset.univ (fun j _ => (hw l i j).mul (hφ.comp (ih j)))
  have hx (l : Layer k) (i : Fin n) : Continuous (fun z => (w z).x N.act ξ l i) :=
    hφ.comp (hh l i)
  refine ⟨hx, ?_, ?_⟩
  · intro l
    induction l using Fin.reverseInduction
    · intro i
      simpa only [Weights.back, Fin.reverseInduction_last] using
        (hv i).mul (hdφ.comp (hh (Fin.last k) i))
    · rename_i l ih
      intro i
      simpa only [Weights.back, Fin.reverseInduction_castSucc, Ops.linearT_apply, mul_one] using
        (continuous_finsetSum Finset.univ fun j _ => (ih j).mul (hw l j i)).mul
          (hdφ.comp (hh l.castSucc i))
  · simpa only [Weights.f, Ops.linear_apply, mul_one] using
      continuous_finsetSum Finset.univ (fun i _ => (hv i).mul (hx (Fin.last k) i))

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
        rw [he]
        simpa only [a, b, predictionGradient, abs_neg, abs_mul, mul_assoc] using
          (abs_add_le (a + -b) (R t ξ n z)).trans
            (add_le_add_right (abs_add_le a (-b)) (|R t ξ n z|))
  intro t ξ ε hε
  have hg := tight_continuous_abs (u.continuousGrad t) (hlog t (u.sample t))
  have hcoef : CvP (drawLaw k d) (fun n z => u.η *
      (tangentKernel N ξ (u.sample t) - finiteTangent N ξ (u.sample t) n z)) 0 := by
    simpa only [sub_self, mul_zero] using
      (CvP.const u.η).mul ((CvP.const _).sub (hK ξ (u.sample t)))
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
