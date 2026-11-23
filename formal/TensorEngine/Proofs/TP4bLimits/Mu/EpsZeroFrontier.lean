import Mathlib.Probability.StrongLaw
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Routing
import TensorEngine.Proofs.TP4bLimits.Mu.EpsilonZero

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS

/-- Simultaneous held-out predictions for one hidden layer on every Gaussian coupling. -/
theorem adam_eps0_shallow_predictions {B d D T : ℕ} (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (φ : ℝ → ℝ) (hφ : SmoothActivation φ)
    (ξ : Fin B → Fin d → ℝ) (error : ℕ → (Fin B → ℝ) → Fin B → ℝ)
    (herr : ∀ t b, ∃ L p, Limits.PseudoLipschitz (fun z => error t z b) L p)
    (t : Fin D → Fin (T+1)) (test : Fin D → Fin d → ℝ) :
    let u : Routine 0 (d+1) 0 B := sharedRoutine c.η error (fun _ g => AdamMlp.adS c g)
    let o : Outputs 0 (d+1) 0 B := fun b => mlpOutput 0 φ (ξ b)
    let q : Selection 0 (d+1) 0 T D := fun j => (t j, mlpOutput 0 φ (test j))
    (∀ v, ∀ᵐ x ∂stdPi (d+1), population (stdPi (d+1)) ((reverseBatch u o 0 .init).vector v) x ≠ 0) →
    ∀ {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 (d+1) n),
      (∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 (d+1) n)) →
      ∀ᵐ ω ∂ν, Tendsto (fun n j => (mlpOutput 0 φ (test j)).mean
        (run u o (initial Fin.elim0 (X n ω)) (t j).val).1) atTop
        (𝓝 (fun j => particleLimit u o q (fun z => z j))) := by
  intro u o q h₀ Ω _ ν X hX
  have hc := adam_initial_nonzero (T := T) c he h₂ h₂' u o (fun _ _ _ => rfl) h₀
  filter_upwards [history_mu_limit u o (fun b => mlp_output_smooth φ hφ (ξ b))
    herr hc q (fun j => mlp_output_pl φ hφ (test j)) X hX] with ω hω
  exact tendsto_pi_nhds.2 fun j => hω _ 1 0 (pseudoLipschitz_coord j)

namespace EpsZeroFrontier

/-- The bias-corrected multiplier of the most recent gradient on the second step. -/
def lastGain (c : AdamMlp.Cfg) : ℝ := Real.sqrt (1 + c.β₂) / (1 + c.β₁)

/-- The two-entry update retains both moment buffers. -/
theorem adam_two (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₁ : 0 ≤ c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (x y : ℝ) :
    AdamMlp.adS c ![x,y] = lastGain c * (c.β₁ * x + y) / Real.sqrt (c.β₂ * x^2 + y^2) := by
  have cancel (b a z : ℝ) (hb : b < 1) (hb' : 0 ≤ b) :
      ((1-b)*b*a + (1-b)*z) / (1-b^2) = (b*a+z) / (1+b) := by
    have hden := (sub_pos.mpr (pow_lt_one₀ hb' hb (by decide : 2 ≠ 0))).ne'
    have hplus : 0 < 1+b := by linarith
    field_simp [hden, hplus.ne'] <;> ring
  unfold AdamMlp.adS Training.adamUpd AdamMlp.ema
  norm_num only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Fin.val_zero,
    Fin.val_one, Nat.reduceSub, pow_zero, pow_one, mul_one, he, add_zero]
  rw [cancel _ _ _ h₁' h₁, cancel _ _ _ h₂' h₂]
  simp only [show x*x = x^2 by ring, show y*y = y^2 by ring]
  rw [Real.sqrt_div (by positivity : 0 ≤ c.β₂ * x^2 + y^2)]
  unfold lastGain
  simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

/-- A vanishing relative first gradient has two directional limits at the zero history. -/
private theorem adam_two_ray {ι : Type*} {l : Filter ι} (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₁ : 0 ≤ c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1)
    {r : ι → ℝ} (hr : Tendsto r l (𝓝 0)) (x y : ℝ) (hy : y ≠ 0) :
    Tendsto (fun i => AdamMlp.adS c ![r i * x, y]) l (𝓝 (lastGain c * Real.sign y)) := by
  have hx : Tendsto (fun i => r i * x) l (𝓝 0) := by simpa using hr.mul_const x
  have hn : Tendsto (fun i => lastGain c * (c.β₁ * (r i*x) + y)) l (𝓝 (lastGain c * y)) := by
    simpa using (((hx.const_mul c.β₁).add_const y).const_mul (lastGain c))
  have hd : Tendsto (fun i => Real.sqrt (c.β₂ * (r i*x)^2 + y^2)) l (𝓝 |y|) := by
    have h := (Real.continuous_sqrt.tendsto _).comp (((hx.pow 2).const_mul c.β₂).add_const (y^2))
    simpa [Function.comp_def, Real.sqrt_sq_eq_abs] using h
  simp_rw [adam_two c he h₁ h₁' h₂ h₂']
  have hsign : y / |y| = Real.sign y := by simpa only [add_zero] using AdamMlp.div_abs_eq_sign y
  have h := hn.div hd (abs_ne_zero.mpr hy)
  rw [mul_div_assoc, hsign] at h
  exact h

/-- A fixed quartic loss has a double zero of its error at zero and a simple zero at nonzero m. -/
private theorem loss_derivative (m z : ℝ) :
    HasDerivAt (fun w : ℝ => w^4 / 4 - m * w^3 / 3) (z^2 * (z-m)) z := by
  convert ((hasDerivAt_pow 4 z).div_const 4).sub (((hasDerivAt_pow 3 z).const_mul m).div_const 3)
    using 1
  norm_num
  ring

/-- The input and readout after a positive first error with positive activation and derivative. -/
def firstRow (η u v : ℝ) : ℝ × ℝ := (u - η * Real.sign v, v - η)

/-- The row contribution to the logit for a signed second displacement. -/
def branchRow (φ : ℝ → ℝ) (a : ℝ) (p : ℝ × ℝ) : ℝ :=
  (p.2 - a) * φ (p.1 - a * Real.sign p.2)

/-- Every row separates the two possible logits, even at a zero readout weight. -/
private theorem branchRow_lt {φ : ℝ → ℝ} (hφ : Monotone φ) (hp : ∀ u, 0 < φ u)
    {a : ℝ} (ha : 0 < a) (p : ℝ × ℝ) : branchRow φ a p < branchRow φ (-a) p := by
  obtain ⟨u,v⟩ := p
  have hdiff := hφ (show u-a ≤ u+a by linarith)
  unfold branchRow
  rcases lt_trichotomy v 0 with hv | rfl | hv
  · simp only [Real.sign_of_neg hv, mul_neg_one, sub_neg_eq_add, neg_neg]
    nlinarith [mul_nonneg (neg_nonneg.mpr hv.le) (sub_nonneg.mpr hdiff),
      mul_pos ha (hp (u+a)), mul_pos ha (hp (u-a))]
  · simp only [Real.sign_zero, mul_zero, sub_zero, zero_sub, neg_neg]
    linarith [mul_pos ha (hp u)]
  · simp only [Real.sign_of_pos hv, mul_one, sub_neg_eq_add]
    nlinarith [mul_nonneg hv.le (sub_nonneg.mpr hdiff), mul_pos ha (hp (u+a)),
      mul_pos ha (hp (u-a))]

/-- A single unit input with both iid Gaussian columns trainable [eqn:UV1LP]. -/
def neuron (φ : ℝ → ℝ) : Outputs 0 2 0 1 := fun _ => mlpOutput 0 φ (![1] : Fin 1 → ℝ)

private theorem neuron_logit {n : ℕ} (φ : ℝ → ℝ) (w : Weights 0 2 0 n) :
    logits (neuron φ) w 0 = (∑ i, w.vector 1 i * φ (w.vector 0 i)) / n := by
  simp [neuron, logits, Row.mean, mlpOutput, preactivation, Row.times, Row.point, Row.eval,
    Fintype.sum_unique, Fin.sum_univ_one, show Fin.last 1 = (1 : Fin 2) from rfl,
    show (0 : Fin 1).castSucc = (0 : Fin 2) from rfl]

/-- Holding the loss cotangent fixed gives exactly the two scaled entrywise gradients. -/
private theorem neuron_gradient {n : ℕ} (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (w : Weights 0 2 0 n) (χ : Fin 1 → ℝ) (v : Fin 2) (i : Fin n) :
    (gradient (neuron φ) w χ).vector v i =
      χ 0 * (if v = 0 then w.vector 1 i * deriv φ (w.vector 0 i) else φ (w.vector 0 i)) := by
  let bump (a : ℝ) (k : Fin 2) (j : Fin n) :=
    w.vector k j + (if (k,j) = (v,i) then a else 0)
  let d := if v = 0 then w.vector 1 i * deriv φ (w.vector 0 i) else φ (w.vector 0 i)
  have hrow (j : Fin n) : HasDerivAt (fun a => bump a 1 j * φ (bump a 0 j))
      (if j = i then d else 0) 0 := by
    by_cases hj : j = i
    · subst j
      fin_cases v
      · have h := ((hφ (w.vector 0 i + 0)).hasDerivAt.comp 0
          ((hasDerivAt_id (0 : ℝ)).const_add (w.vector 0 i))).const_mul (w.vector 1 i)
        simpa [bump, d, Function.comp_def] using h
      · simpa [bump, d] using
          (((hasDerivAt_id (0 : ℝ)).const_add (w.vector 1 i)).mul_const (φ (w.vector 0 i)))
    · simpa [bump, hj, Prod.ext_iff] using
        (hasDerivAt_const (0 : ℝ) (w.vector 1 j * φ (w.vector 0 j)))
  have hs := (((HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hrow j).div_const
    (n : ℝ)).const_mul (χ 0)).deriv
  simp only [gradient, coordinateGradient, Fin.sum_univ_one, neuron_logit]
  change (n : ℝ) * deriv (fun a => χ 0 * ((∑ j, bump a 1 j * φ (bump a 0 j)) / n)) 0 = χ 0 * d
  rw [hs]
  rw [show (∑ j : Fin n, if j = i then d else 0) = d by simp]
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt (lt_of_le_of_lt (Nat.zero_le i.val) i.isLt))
  field_simp [hn] <;> ring

/-- Both trainable columns use the same scalar error and chronological Adam update. -/
def routine (c : AdamMlp.Cfg) (χ : ℝ → ℝ) : Routine 0 2 0 1 :=
  sharedRoutine c.η (fun _ z _ => χ (z 0)) (fun _ g => AdamMlp.adS c g)

private theorem first_step {n : ℕ} (c : AdamMlp.Cfg) (he : c.ε = 0) (h₁ : c.β₁ ≠ 1)
    (h₂ : c.β₂ ≠ 1) (χ φ : ℝ → ℝ) (hφ : Differentiable ℝ φ) (hp : ∀ x, 0 < φ x)
    (hd : ∀ x, 0 < deriv φ x) (w : Weights 0 2 0 n) (hχ : 0 < χ (logits (neuron φ) w 0))
    (i : Fin n) :
    let w₁ := (run (routine c χ) (neuron φ) w 1).1
    (w₁.vector 0 i, w₁.vector 1 i) = firstRow c.η (w.vector 0 i) (w.vector 1 i) := by
  dsimp only
  simp only [run, step, routine, sharedRoutine, AdamMlp.adS_one_eps0 he h₁ h₂,
    Fin.snoc_zero, neuron_gradient φ hφ, if_true, firstRow]
  have hmul (z a : ℝ) (ha : 0 < a) :
      Real.sign (χ (logits (neuron φ) w 0) * (z * a)) = Real.sign z := by
    rw [AdamMlp.sign_pos_mul hχ, mul_comm z a, AdamMlp.sign_pos_mul ha]
  simp [hmul (w.vector 1 i) _ (hd (w.vector 0 i)), Real.sign_of_pos (mul_pos hχ (hp (w.vector 0 i)))]

/-- The positive-error branch is an exact sample mean of one fixed function of the initial particles. -/
private theorem first_logit {n : ℕ} (c : AdamMlp.Cfg) (he : c.ε = 0) (h₁ : c.β₁ ≠ 1)
    (h₂ : c.β₂ ≠ 1) (χ φ : ℝ → ℝ) (hφ : Differentiable ℝ φ) (hp : ∀ x, 0 < φ x)
    (hd : ∀ x, 0 < deriv φ x) (w : Weights 0 2 0 n) (hχ : 0 < χ (logits (neuron φ) w 0)) :
    logits (neuron φ) (run (routine c χ) (neuron φ) w 1).1 0 =
      (∑ i, branchRow φ c.η (w.vector 0 i, w.vector 1 i)) / n := by
  rw [neuron_logit]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have h := first_step c he h₁ h₂ χ φ hφ hp hd w hχ i
  exact congrArg (fun p : ℝ × ℝ => p.2 * φ p.1) h

/-- The two signed-gradient histories evaluated by the second physical step. -/
def secondRow (c : AdamMlp.Cfg) (φ : ℝ → ℝ) (χ₀ χ₁ : ℝ) (z : ℝ × ℝ) : ℝ :=
  let p := firstRow c.η z.1 z.2
  (p.2 - c.η * AdamMlp.adS c ![χ₀ * φ z.1, χ₁ * φ p.1]) *
    φ (p.1 - c.η * AdamMlp.adS c ![χ₀ * (z.2 * deriv φ z.1), χ₁ * (p.2 * deriv φ p.1)])

/-- Both entries of each history are evaluated at their own executed weights. -/
private theorem second_logit {n : ℕ} (c : AdamMlp.Cfg) (he : c.ε = 0) (h₁ : c.β₁ ≠ 1)
    (h₂ : c.β₂ ≠ 1) (χ φ : ℝ → ℝ) (hφ : Differentiable ℝ φ) (hp : ∀ x, 0 < φ x)
    (hd : ∀ x, 0 < deriv φ x) (w : Weights 0 2 0 n) (hχ : 0 < χ (logits (neuron φ) w 0)) :
    let u := routine c χ
    let w₁ := (run u (neuron φ) w 1).1
    logits (neuron φ) (run u (neuron φ) w 2).1 0 =
      (∑ i, secondRow c φ (χ (logits (neuron φ) w 0)) (χ (logits (neuron φ) w₁ 0))
        (w.vector 0 i, w.vector 1 i)) / n := by
  intro u w₁
  let e (v : Weights 0 2 0 n) : Fin 1 → ℝ := fun _ => χ (logits (neuron φ) v 0)
  let g₀ := gradient (neuron φ) w (e w)
  let g₁ := gradient (neuron φ) w₁ (e w₁)
  have hvec (k : Fin 2) (i : Fin n) :
      (run u (neuron φ) w 2).1.vector k i =
        w₁.vector k i - c.η * AdamMlp.adS c ![g₀.vector k i, g₁.vector k i] := by
    change w₁.vector k i - c.η * AdamMlp.adS c
      (fun s : Fin 2 => (Fin.snoc (α := fun _ => Weights 0 2 0 n)
        (Fin.snoc (α := fun _ => Weights 0 2 0 n) Fin.elim0 g₀) g₁ s).vector k i) = _
    apply congrArg (fun f : Fin 2 → ℝ => w₁.vector k i - c.η * AdamMlp.adS c f)
    funext s
    refine Fin.lastCases ?_ (fun j => ?_) s
    · rw [Fin.snoc_last] <;> rfl
    · rw [Fin.snoc_castSucc, Fin.snoc_zero]
      have hj := Fin.fin_one_eq_zero j
      subst j
      rfl
  rw [neuron_logit]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have h := first_step c he h₁ h₂ χ φ hφ hp hd w hχ i
  have hU : w₁.vector 0 i = (firstRow c.η (w.vector 0 i) (w.vector 1 i)).1 := congrArg Prod.fst h
  have hV : w₁.vector 1 i = (firstRow c.η (w.vector 0 i) (w.vector 1 i)).2 := congrArg Prod.snd h
  simp [hvec, g₀, g₁, e, neuron_gradient φ hφ, hU, hV, secondRow]

open ProbabilityTheory GenX.NonSmooth

local instance : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero

/-- Ideal smooth softplus as used in the Gaussian μP example. -/
def softplus (u : ℝ) : ℝ := Real.log (1 + Real.exp u)

private theorem softplus_pos (x : ℝ) : 0 < softplus x := RoutingProofs.softplus_pos x

private theorem softplus_diff : Differentiable ℝ softplus :=
  fun u => (RoutingProofs.hasDerivAt_softplus u).differentiableAt

private theorem softplus_deriv_pos (x : ℝ) : 0 < deriv softplus x := by
  rw [show deriv softplus x = 1 / (1 + Real.exp (-x)) from (RoutingProofs.hasDerivAt_softplus x).deriv]
  exact RoutingProofs.sigma_pos x

/-- Both deterministic shifts act on the same Gaussian neuron. -/
def contribution (η a : ℝ) (z : Seed 2) : ℝ :=
  branchRow softplus a (firstRow η (z 0) (z 1))

/-- Gaussian expectation on a fixed branch. -/
def center (η a : ℝ) : ℝ := ∫ z, contribution η a z ∂stdPi 2

private theorem measurable_sign : Measurable Real.sign := by
  unfold Real.sign
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

private theorem sign_pb {f : Seed 2 → ℝ} (hf : Measurable f) : PB (fun z => Real.sign (f z)) := by
  have hs := measurable_sign
  refine ⟨hs.comp hf, 1, 0, zero_le_one, fun z => ?_⟩
  rcases Real.sign_apply_eq (f z) with h | h | h <;> norm_num [h]

private theorem contribution_pb (η a : ℝ) : PB (contribution η a) := by
  let U : Seed 2 → ℝ := fun z => z 0 - η * Real.sign (z 1)
  let V : Seed 2 → ℝ := fun z => z 1 - η
  have hu : PB U := (PB.coord 0).sub ((PB.const η).mul (sign_pb (measurable_pi_apply 1)))
  have hv : PB V := (PB.coord 1).sub (PB.const η)
  have hh := hu.sub ((PB.const a).mul (sign_pb hv.1))
  have hsp : Limits.PseudoLipschitz (fun x : Fin 1 → ℝ => softplus (x 0)) 1 0 := by
    intro x y
    simp only [pow_zero, mul_one, one_mul]
    have h := RoutingProofs.ideal_softplus_lipschitz (x 0) (y 0)
    exact (by simpa [softplus] using h : |softplus (x 0) - softplus (y 0)| ≤ |x 0 - y 0|).trans
      (by simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x-y) (0 : Fin 1))
  exact (hv.sub (PB.const a)).mul (PB.comp_pl hsp (f := fun _ : Fin 1 => fun z => U z - a * Real.sign (V z)) (fun _ => hh))

private theorem contribution_memLp (η a : ℝ) : MemLp (contribution η a) 2 (stdPi 2) := by
  have h := contribution_pb η a
  exact (memLp_two_iff_integrable_sq h.1.aestronglyMeasurable).2
    (by simpa [sq] using h.integrable_mul h)

private theorem center_zero : center 0 0 = 0 := by
  let γ := gaussianReal 0 1
  let e := MeasurableEquiv.piFinTwo (fun _ : Fin 2 => ℝ)
  have hmp : MeasurePreserving e (stdPi 2) (γ.prod γ) := measurePreserving_piFinTwo _
  have h := hmp.integral_comp' (fun p : ℝ × ℝ => softplus p.1 * p.2)
  dsimp only [γ] at h
  rw [integral_prod_mul softplus (fun v : ℝ => v), integral_id_gaussianReal, mul_zero] at h
  simpa [center, contribution, branchRow, firstRow, e, MeasurableEquiv.piFinTwo_apply,
    γ, mul_comm] using h

private theorem mean_lt {η a ξ b : ℝ} (h : ∀ z, contribution η a z < contribution ξ b z) :
    center η a < center ξ b := by
  have hf := (contribution_memLp η a).integrable (by norm_num)
  have hg := (contribution_memLp ξ b).integrable (by norm_num)
  have hs : Function.support (fun z => contribution ξ b z - contribution η a z) = Set.univ :=
    Set.eq_univ_of_forall fun z => (sub_pos.mpr (h z)).ne'
  have hp := (integral_pos_iff_support_of_nonneg (fun z => (sub_pos.mpr (h z)).le)
    (hg.sub hf)).2 (by
      rw [hs, measure_univ]
      exact zero_lt_one)
  exact sub_pos.mp (by simpa only [integral_sub hg hf, center] using hp)

/-- The first trained center is strictly negative and the two second-step branch means are separated. -/
private theorem softplus_centers {η a : ℝ} (hη : 0 < η) (ha : 0 < a) :
    center 0 η < 0 ∧ center η a < center η (-a) := by
  constructor
  · refine lt_of_lt_of_eq ?_ center_zero
    apply mean_lt
    intro z
    let u := z 0
    let v := z 1
    change (v - 0 - η) * softplus ((u - 0 * Real.sign v) - η * Real.sign (v - 0)) <
      (v - 0 - 0) * softplus ((u - 0 * Real.sign v) - 0 * Real.sign (v - 0))
    simp only [sub_zero, zero_mul]
    rcases lt_trichotomy v 0 with hv | hv | hv
    · rw [Real.sign_of_neg hv, mul_neg_one, sub_neg_eq_add]
      have h := RoutingProofs.softplus_mono (show u ≤ u+η by linarith)
      change softplus u ≤ softplus (u+η) at h
      nlinarith [mul_nonneg (neg_nonneg.mpr hv.le) (sub_nonneg.mpr h),
        mul_pos hη (show 0 < softplus (u+η) from softplus_pos _)]
    · rw [hv, Real.sign_zero, mul_zero, sub_zero, zero_sub, zero_mul]
      exact mul_neg_of_neg_of_pos (neg_lt_zero.mpr hη) (softplus_pos u)
    · rw [Real.sign_of_pos hv, mul_one]
      have h := RoutingProofs.softplus_mono (show u-η ≤ u by linarith)
      change softplus (u-η) ≤ softplus u at h
      nlinarith [mul_nonneg hv.le (sub_nonneg.mpr h), mul_pos hη (show 0 < softplus (u-η) from softplus_pos _)]
  · exact mean_lt fun z => branchRow_lt (fun _ _ h => RoutingProofs.softplus_mono h)
      softplus_pos ha (firstRow η (z 0) (z 1))

/-- Conditional on the input, each half of the Gaussian readout enters with a nonzero slope. -/
private theorem initial_branch_diffuse (a t : ℝ) :
    ∀ᵐ z ∂stdPi 2, contribution 0 a z ≠ t := by
  let γ := gaussianReal 0 1
  let e := MeasurableEquiv.piFinTwo (fun _ : Fin 2 => ℝ)
  have hmp : MeasurePreserving e (stdPi 2) (γ.prod γ) := measurePreserving_piFinTwo _
  let f (p : ℝ × ℝ) := branchRow softplus a p
  have hm : Measurable f := by
    have hs := measurable_sign
    exact (measurable_snd.sub_const a).mul (softplus_diff.continuous.measurable.comp
      (measurable_fst.sub ((hs.comp measurable_snd).const_mul a)))
  have ht : ∀ᵐ p ∂γ.prod γ, f p ≠ t := by
    apply (Measure.ae_prod_iff_ae_ae (measurableSet_eq_fun hm measurable_const).compl).2
    refine ae_of_all _ fun u => ?_
    have hn (s : ℝ) : ∀ᵐ v ∂γ, v ≠ a + t / softplus (u-a*s) := by
      rw [ae_iff]
      simpa [γ] using (measure_singleton (μ := gaussianReal 0 1) (a + t / softplus (u-a*s)))
    filter_upwards [hn (-1), hn 0, hn 1] with v hneg hzero hpos
    intro hv
    change (v-a) * softplus (u-a*Real.sign v) = t at hv
    have hval (s : ℝ) (hs : Real.sign v = s) : v = a + t / softplus (u-a*s) := by
      rw [hs] at hv
      have heq := (eq_div_iff (softplus_pos (u-a*s)).ne').2 hv
      linarith
    rcases Real.sign_apply_eq v with h | h | h
    · exact hneg (hval _ h)
    · exact hzero (hval _ h)
    · exact hpos (hval _ h)
  simpa [f, e, MeasurableEquiv.piFinTwo_apply, contribution, firstRow] using hmp.quasiMeasurePreserving.ae ht

/-- The first positive branch fluctuates on the central-limit scale with positive variance. -/
private theorem first_branch_clt (η : ℝ) :
    0 < Var[contribution 0 η; stdPi 2] ∧
    TendstoInDistribution
      (fun n (x : Fin n → Seed 2) => Real.sqrt n *
        ((∑ i, contribution 0 η (x i)) / n - center 0 η)) atTop id
      (fun n => Measure.pi fun _ : Fin n => stdPi 2)
      (gaussianReal 0 (Var[contribution 0 η; stdPi 2]).toNNReal) := by
  have h₂ := contribution_memLp 0 η
  constructor
  · refine lt_of_le_of_ne (variance_nonneg _ _) fun hzero => ?_
    have heq := ae_eq_integral_of_variance_eq_zero h₂ hzero.symm
    exact (heq.and (initial_branch_diffuse η (center 0 η))).exists.elim
      (fun _ h => h.2 h.1)
  · have h := CLT.iid_clt (stdPi 2) (contribution_pb 0 η).1 h₂
    have hf : CLT.fluctuation (stdPi 2) (contribution 0 η) = fun n (x : Fin n → Seed 2) =>
        Real.sqrt n * ((∑ i, contribution 0 η (x i)) / n - center 0 η) :=
      funext fun n => funext fun x => CLT.fluctuation_eq_sqrt_mean _ _ n x
    rwa [hf] at h

private theorem two_scale (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₁ : 0 ≤ c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1)
    {t : ℝ} (ht : 0 < t) (x y : ℝ) :
    AdamMlp.adS c ![t*x,t*y] = AdamMlp.adS c ![x,y] := by
  rw [adam_two c he h₁ h₁' h₂ h₂', adam_two c he h₁ h₁' h₂ h₂']
  rw [show c.β₂ * (t*x)^2 + (t*y)^2 = t^2 * (c.β₂*x^2 + y^2) by ring,
    Real.sqrt_mul (sq_nonneg t), Real.sqrt_sq ht.le,
    show lastGain c * (c.β₁*(t*x) + t*y) = t*(lastGain c*(c.β₁*x+y)) by ring,
    mul_div_mul_left _ _ ht.ne']

/-- The actual memoryful row approaches the signed branch when the newer error dominates. -/
private theorem secondRow_ray {ι : Type*} {l : Filter ι} (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₁ : 0 ≤ c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1)
    {r t : ι → ℝ} (hr : Tendsto r l (𝓝 0)) (ht : ∀ᶠ i in l, 0 < t i)
    (s : ℝ) (hs : s = 1 ∨ s = -1) (z : ℝ × ℝ) (hz : z.2 ≠ c.η) :
    Tendsto (fun i => secondRow c softplus (t i * r i) (t i * s) z) l
      (𝓝 (branchRow softplus (c.η * lastGain c * s) (firstRow c.η z.1 z.2))) := by
  let p := firstRow c.η z.1 z.2
  have hp : p.2 ≠ 0 := sub_ne_zero.mpr hz
  have hs' : s ≠ 0 := by rcases hs with h | h <;> simp [h]
  have update (x y : ℝ) (hy : y ≠ 0) :
      Tendsto (fun i => AdamMlp.adS c ![(t i*r i)*x, (t i*s)*y]) l
        (𝓝 (lastGain c * Real.sign (s*y))) := by
    apply (adam_two_ray c he h₁ h₁' h₂ h₂' hr x (s*y) (mul_ne_zero hs' hy)).congr'
    filter_upwards [ht] with i hi
    simpa only [mul_assoc] using (two_scale c he h₁ h₁' h₂ h₂' hi (r i*x) (s*y)).symm
  have hv := update (softplus z.1) (softplus p.1) (softplus_pos _).ne'
  have hu := update (z.2 * deriv softplus z.1) (p.2 * deriv softplus p.1)
    (mul_ne_zero hp (softplus_deriv_pos _).ne')
  have hvs : Real.sign (s * softplus p.1) = s := by
    rcases hs with rfl | rfl <;> simp [Real.sign_of_pos (softplus_pos p.1), Real.sign_neg]
  have hus : Real.sign (s * (p.2 * deriv softplus p.1)) = s * Real.sign p.2 := by
    rw [mul_comm p.2, mul_left_comm s, AdamMlp.sign_pos_mul (softplus_deriv_pos _)]
    rcases hs with rfl | rfl <;> simp [Real.sign_neg]
  rw [hvs] at hv
  rw [hus] at hu
  have h := (tendsto_const_nhds (x := p.2) |>.sub (hv.const_mul c.η)).mul
    (softplus_diff.continuous.continuousAt.tendsto.comp
      (tendsto_const_nhds (x := p.1) |>.sub (hu.const_mul c.η)))
  simpa only [secondRow, branchRow, p, mul_assoc, Function.comp_apply] using h

/-- One infinite Gaussian sample supplies all finite widths. -/
abbrev nestedLaw := Measure.infinitePi (fun _ : ℕ => stdPi 2)

private def avg (f : Seed 2 → ℝ) (n : ℕ) (ω : ℕ → Seed 2) : ℝ :=
  (∑ i : Fin n, f (ω i)) / n

private theorem avg_ae (f : Seed 2 → ℝ) (hm : Measurable f) (hi : Integrable f (stdPi 2)) :
    ∀ᵐ ω ∂nestedLaw, Tendsto (fun n => avg f n ω) atTop (𝓝 (∫ z, f z ∂stdPi 2)) := by
  let X (i : ℕ) (ω : ℕ → Seed 2) := f (ω i)
  have law (i : ℕ) : IdentDistrib (X i) f nestedLaw (stdPi 2) := by
    have h : IdentDistrib (fun ω : ℕ → Seed 2 => ω i) id nestedLaw (stdPi 2) :=
      ⟨(measurable_pi_apply i).aemeasurable, aemeasurable_id, by simp [nestedLaw, Measure.infinitePi_map_eval]⟩
    exact h.comp hm
  have h := strong_law_ae_real X ((law 0).integrable_iff.2 hi)
    (fun i j hij => (iIndepFun_infinitePi (P := fun _ : ℕ => stdPi 2) (fun _ => hm)).indepFun hij)
    (fun j => (law j).trans (law 0).symm)
  filter_upwards [h] with ω hω
  simpa only [avg, Fin.sum_univ_eq_sum_range (fun j => f (ω j)), X, (law 0).integral_eq] using hω

private theorem avg_diffuse (a t : ℝ) (n : ℕ) :
    ∀ᵐ ω ∂nestedLaw, avg (contribution 0 a) (n+1) ω ≠ t := by
  let f := contribution 0 a
  let R := Measure.pi (fun _ : Fin n => stdPi 2)
  let E := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n+1) => Seed 2) 0
  have he : MeasurePreserving E (Measure.pi fun _ : Fin (n+1) => stdPi 2) ((stdPi 2).prod R) :=
    measurePreserving_piFinSuccAbove _ _
  let S (r : Fin n → Seed 2) := ∑ i, f (r i)
  have hm : Measurable S := Finset.measurable_sum _ fun i _ =>
    (contribution_pb 0 a).1.comp (measurable_pi_apply i)
  have hf : Measurable f := (contribution_pb 0 a).1
  have h : ∀ᵐ p : (Fin n → Seed 2) × Seed 2 ∂R.prod (stdPi 2),
      f p.2 + S p.1 ≠ t * (n+1 : ℕ) := by
    apply (Measure.ae_prod_iff_ae_ae (measurableSet_eq_fun ((hf.comp measurable_snd).add
      (hm.comp measurable_fst)) measurable_const).compl).2
    refine ae_of_all _ fun r => ?_
    filter_upwards [initial_branch_diffuse a (t * (n+1 : ℕ) - S r)] with z hz
    exact fun eq => hz (eq_sub_of_add_eq eq)
  have h' := (Measure.measurePreserving_swap (μ := stdPi 2) (ν := R)).quasiMeasurePreserving.ae h
  have h'' := he.quasiMeasurePreserving.ae h'
  have hp : MeasurePreserving (fun ω : ℕ → Seed 2 => fun i : Fin (n+1) => ω i)
      nestedLaw (Measure.pi fun _ : Fin (n+1) => stdPi 2) :=
    ⟨by fun_prop, CLT.iid_prefix_law (stdPi 2) _⟩
  filter_upwards [hp.quasiMeasurePreserving.ae h''] with ω hω
  intro hmean
  have hn : (((n+1 : ℕ) : ℝ)) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero _)
  change (∑ i : Fin (n+1), f (ω i)) / (n+1 : ℕ) = t at hmean
  have heq := (div_eq_iff hn).mp hmean
  apply hω
  simpa [S, f, E, MeasurableEquiv.piFinSuccAbove_apply, Fin.sum_univ_succ, Fin.tail_def] using heq

/-- Truncating the nested particles realizes exactly the primitive initialization of the shallow MLP. -/
theorem nested_primitive_law (n : ℕ) :
    MeasurePreserving (fun ω : ℕ → Seed 2 =>
      (((fun i : Fin n => ω i.val), fun k => Fin.elim0 k.1) : PrimitiveDraw 0 2 n))
      nestedLaw (primitiveLaw 0 2 n) := by
  let draw (x : Fin n → Seed 2) : PrimitiveDraw 0 2 n := (x, fun k => Fin.elim0 k.1)
  have hx : MeasurePreserving (fun ω : ℕ → Seed 2 => fun i : Fin n => ω i.val) nestedLaw
      (Limits.weightLaw n 2) := by
    refine ⟨by fun_prop, ?_⟩
    rw [weightLaw_eq_pi]
    exact CLT.iid_prefix_law (stdPi 2) n
  have hf : MeasurePreserving Prod.fst (primitiveLaw 0 2 n) (Limits.weightLaw n 2) :=
    measurePreserving_fst
  have hd : Measurable draw := measurable_id.prodMk measurable_const
  have hid : draw ∘ Prod.fst = (id : PrimitiveDraw 0 2 n → _) := by
    funext z
    refine Prod.ext rfl ?_
    funext k
    exact Fin.elim0 k.1
  have hp : MeasurePreserving draw (Limits.weightLaw n 2) (primitiveLaw 0 2 n) := by
    refine ⟨hd, ?_⟩
    rw [← hf.map_eq, Measure.map_map hd hf.measurable, hid, Measure.map_id]
  exact hp.comp hx

/-- The same physical particle arrays are truncated to the first n rows at every width. -/
def atWidth (n : ℕ) (ω : ℕ → Seed 2) : Weights 0 2 0 n :=
  initial Fin.elim0 ((fun i => ω i), fun k => Fin.elim0 k.1)

/-- The stationary error has its second zero at the positive first branch’s mean. -/
def errorAt (η z : ℝ) : ℝ := z^2 * (z - center 0 η)

/-- The physical logit after t updates of both columns. -/
def prediction (c : AdamMlp.Cfg) (t n : ℕ) (ω : ℕ → Seed 2) : ℝ :=
  logits (neuron softplus) (run (routine c (errorAt c.η)) (neuron softplus) (atWidth n ω) t).1 0

private theorem prediction_zero (c : AdamMlp.Cfg) (n : ℕ) (ω : ℕ → Seed 2) :
    prediction c 0 n ω = avg (contribution 0 0) n ω := by
  simp [prediction, run, neuron_logit, avg, contribution, firstRow, branchRow, atWidth, initial]

/-- Along nested initialization the actual first trained logit eventually equals the iid branch average. -/
theorem first_trained_ae (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : c.β₁ ≠ 1) (h₂ : c.β₂ ≠ 1) :
    ∀ᵐ ω ∂nestedLaw,
      (∀ᶠ n in atTop, prediction c 1 n ω = avg (contribution 0 c.η) n ω) ∧
      Tendsto (fun n => prediction c 1 n ω) atTop (𝓝 (center 0 c.η)) := by
  have ll (a : ℝ) := avg_ae (contribution 0 a) (contribution_pb 0 a).1
    ((contribution_memLp 0 a).integrable (by norm_num))
  have hm := (softplus_centers hη hη).1
  have hz : ∀ᵐ ω ∂nestedLaw, ∀ n : ℕ, avg (contribution 0 0) (n+1) ω ≠ 0 :=
    ae_all_iff.2 (avg_diffuse 0 0)
  filter_upwards [ll 0, ll c.η, hz] with ω h0 h1 hnz
  have h0' : Tendsto (fun n => avg (contribution 0 0) n ω) atTop (𝓝 0) := by
    change Tendsto _ _ (𝓝 (center 0 0)) at h0
    rwa [center_zero] at h0
  have hpos := h0'.eventually (Ioi_mem_nhds hm)
  have heq : ∀ᶠ n : ℕ in atTop, prediction c 1 n ω = avg (contribution 0 c.η) n ω := by
    filter_upwards [hpos, eventually_gt_atTop (0 : ℕ)] with n hn hwidth
    obtain ⟨k,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (ne_of_gt hwidth)
    have her : 0 < errorAt c.η (prediction c 0 (k+1) ω) := by
      rw [prediction_zero]
      exact mul_pos (sq_pos_of_ne_zero (hnz k)) (sub_pos.mpr hn)
    have h := first_logit c he h₁ h₂ (errorAt c.η) softplus softplus_diff
      softplus_pos softplus_deriv_pos (atWidth (k+1) ω) her
    simpa only [prediction, avg, atWidth, initial, contribution, firstRow, zero_mul, sub_zero] using h
  exact ⟨heq, h1.congr' (heq.mono fun _ hn => hn.symm)⟩

/-- Every finite first gradient of both parameter columns is nonzero on the nested Gaussian space. -/
theorem initial_gradients_ae (η : ℝ) :
    ∀ᵐ ω ∂nestedLaw, ∀ (n : ℕ) (v : Fin 2) (i : Fin (n+1)),
      (gradient (neuron softplus) (atWidth (n+1) ω)
        (fun _ => errorAt η (logits (neuron softplus) (atWidth (n+1) ω) 0))).vector v i ≠ 0 := by
  have hv (j : ℕ) : ∀ᵐ ω ∂nestedLaw, ω j (1 : Fin 2) ≠ 0 := by
    have hz : ∀ᵐ v ∂gaussianReal 0 1, v ≠ 0 := by
      rw [ae_iff]
      simp
    have hp : MeasurePreserving (fun z : Seed 2 => z 1) (stdPi 2) (gaussianReal 0 1) :=
      measurePreserving_eval _ _
    exact (hp.comp (measurePreserving_eval_infinitePi _ j)).quasiMeasurePreserving.tendsto_ae hz
  filter_upwards [ae_all_iff.2 (avg_diffuse 0 0), ae_all_iff.2 (avg_diffuse 0 (center 0 η)),
    ae_all_iff.2 hv] with ω h0 hm hV
  intro n v i
  have hlog : logits (neuron softplus) (atWidth (n+1) ω) 0 = avg (contribution 0 0) (n+1) ω := by
    simp [neuron_logit, atWidth, initial, avg, contribution, firstRow, branchRow]
  rw [neuron_gradient softplus softplus_diff, hlog]
  apply mul_ne_zero (mul_ne_zero (pow_ne_zero 2 (h0 n)) (sub_ne_zero.mpr (hm n)))
  split
  · exact mul_ne_zero (hV i.val) (softplus_deriv_pos _).ne'
  · exact (softplus_pos _).ne'

private theorem measurable_prediction (c : AdamMlp.Cfg) (n t : ℕ) : Measurable (prediction c t n) := by
  let u := routine c (errorAt c.η)
  let o := neuron softplus
  let W (k : ℕ) (ω : ℕ → Seed 2) := run u o (atWidth n ω) k
  have had (k : ℕ) : Measurable (AdamMlp.adS c : (Fin k → ℝ) → ℝ) := by
    unfold AdamMlp.adS Training.adamUpd AdamMlp.ema
    fun_prop
  have hsp := softplus_diff.continuous.measurable
  have hdp : Measurable (deriv softplus) := by
    rw [show deriv softplus = fun z => 1/(1+Real.exp (-z)) from
      funext fun z => (RoutingProofs.hasDerivAt_softplus z).deriv]
    fun_prop
  have hread (k : ℕ) (hw : ∀ v i, Measurable fun ω => (W k ω).1.vector v i) :
      Measurable (fun ω => logits o (W k ω).1 0) := by
    simp only [o, neuron_logit]
    exact (Finset.measurable_sum _ fun i _ => (hw 1 i).mul (hsp.comp (hw 0 i))).div_const _
  have hstate : ∀ k, (∀ v i, Measurable fun ω => (W k ω).1.vector v i) ∧
      ∀ j v i, Measurable fun ω => ((W k ω).2 j).vector v i := by
    intro k
    induction k with
    | zero =>
      exact ⟨fun v i => (measurable_pi_apply v).comp (measurable_pi_apply i.val), fun j => Fin.elim0 j⟩
    | succ k ih =>
      let g (ω : ℕ → Seed 2) := gradient o (W k ω).1 (u.error k (logits o (W k ω).1))
      let hist (ω : ℕ → Seed 2) := Fin.snoc (α := fun _ => Weights 0 2 0 n) (W k ω).2 (g ω)
      have hg (v : Fin 2) (i : Fin n) : Measurable fun ω => (g ω).vector v i := by
        have hx := hread k ih.1
        change Measurable (fun ω => (gradient (neuron softplus) (W k ω).1
          (u.error k (logits o (W k ω).1))).vector v i)
        simp only [neuron_gradient softplus softplus_diff, u, routine, sharedRoutine, errorAt]
        have hcot := (hx.pow_const 2).mul (hx.sub_const (center 0 c.η))
        apply hcot.mul
        by_cases hv : v = 0
        · simp only [if_pos hv]
          exact (ih.1 1 i).mul (hdp.comp (ih.1 0 i))
        · simp only [if_neg hv]
          exact hsp.comp (ih.1 0 i)
      have hh (j : Fin (k+1)) (v : Fin 2) (i : Fin n) :
          Measurable fun ω => (hist ω j).vector v i := by
        refine Fin.lastCases ?_ (fun l => ?_) j
        · simpa [hist] using hg v i
        · simpa only [hist, Fin.snoc_castSucc] using ih.2 l v i
      have hnext (ω : ℕ → Seed 2) : W (k+1) ω = (step u k (W k ω).1 (hist ω), hist ω) := by
        cases h : run u o (atWidth n ω) k with
        | mk w past => simp [W, run, hist, g, h]
      simp only [hnext]
      refine ⟨fun v i => ?_, hh⟩
      exact (ih.1 v i).sub (((had (k+1)).comp (measurable_pi_iff.2 fun j => hh j v i)).const_mul _)
  exact hread t (hstate t).1

private theorem nested_branch_clt (a : ℝ) :
    TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (avg (contribution 0 a) n ω - center 0 a))
      atTop id (fun _ => nestedLaw) (gaussianReal 0 (Var[contribution 0 a; stdPi 2]).toNNReal) := by
  let f := contribution 0 a
  let A (n : ℕ) (ω : ℕ → Seed 2) := Real.sqrt n * (avg f n ω - center 0 a)
  have hF (n : ℕ) : Measurable (fun x : Fin n → Seed 2 =>
      Real.sqrt n * ((∑ i, f (x i)) / n - center 0 a)) := by
    have hm : Measurable f := (contribution_pb 0 a).1
    fun_prop
  have hA (n : ℕ) : Measurable (A n) := (hF n).comp
    (show Measurable (fun ω : ℕ → Seed 2 => fun i : Fin n => ω i) by fun_prop)
  apply CLT.tendstoInDistribution_of_map_eq (first_branch_clt a).2 (fun n => (hA n).aemeasurable)
  intro n
  rw [← CLT.iid_prefix_law (stdPi 2) n, Measure.map_map (hF n) (by fun_prop)] <;> rfl

/-- The CLT holds for the first physical prediction of the fixed-loss Adam run. -/
theorem first_trained_clt (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : c.β₁ ≠ 1) (h₂ : c.β₂ ≠ 1) :
    TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (prediction c 1 n ω - center 0 c.η))
      atTop id (fun _ => nestedLaw) (gaussianReal 0 (Var[contribution 0 c.η; stdPi 2]).toNNReal) := by
  let f := contribution 0 c.η
  let A (n : ℕ) (ω : ℕ → Seed 2) := Real.sqrt n * (avg f n ω - center 0 c.η)
  let B (n : ℕ) (ω : ℕ → Seed 2) := Real.sqrt n * (prediction c 1 n ω - center 0 c.η)
  have hclt := nested_branch_clt c.η
  have hA (n : ℕ) : AEMeasurable (A n) nestedLaw := hclt.forall_aemeasurable n
  have hB (n : ℕ) : Measurable (B n) :=
    ((measurable_prediction c n 1).sub_const _).const_mul _
  have hd : TendstoInMeasure nestedLaw (fun n => B n - A n) atTop (fun _ => 0) := by
    apply tendstoInMeasure_of_tendsto_ae fun n => ((hB n).aemeasurable.sub (hA n)).aestronglyMeasurable
    filter_upwards [first_trained_ae c he hη h₁ h₂] with ω hω
    apply (tendsto_const_nhds (x := (0 : ℝ))).congr'
    filter_upwards [hω.1] with n hn
    simp only [Pi.sub_apply, B, A, f, hn, sub_self]
  have h := hclt.add_of_tendstoInMeasure_const hd (fun n => ((hB n).aemeasurable.sub (hA n)))
  exact h.congr (fun n => ae_of_all _ fun ω => by
    change A n ω + (B n ω - A n ω) = B n ω
    ring) (ae_of_all _ fun z => add_zero z)

/-- The loss and activation meet the printed smoothness requirements of [TP4b:678–691]. -/
theorem example_smooth (η : ℝ) :
    SmoothActivation softplus ∧
    (∀ z : ℝ, HasDerivAt (fun w : ℝ => w^4/4 - center 0 η * w^3/3) (errorAt η z) z) ∧
    ∃ L p, Limits.PseudoLipschitz (fun z : Fin 1 → ℝ => errorAt η (z 0)) L p := by
  have hsp : deriv softplus = Ops.sigmoid := by
    funext x
    rw [show deriv softplus x = 1/(1+Real.exp (-x)) from (RoutingProofs.hasDerivAt_softplus x).deriv,
      Ops.sigmoid_real, Real.sigmoid_def, one_div]
  refine ⟨⟨softplus_diff, 1/4, 0, ?_⟩, loss_derivative (center 0 η), 3+|center 0 η|, 2, ?_⟩
  · intro x y
    rw [hsp, pow_zero, mul_one, Real.norm_eq_abs]
    exact abs_sub_le_of_deriv Coefficients.sigmoid_sups.1 Coefficients.sigmoid_sups.2.1 x y
  · intro x y
    let m := center 0 η
    let a := x 0
    let b := y 0
    let t := 1 + ‖x‖ + ‖y‖
    have ht : 1 ≤ t := by
      dsimp [t]
      linarith [norm_nonneg x,norm_nonneg y]
    have hx : |a| ≤ ‖x‖ := by simpa only [a, Real.norm_eq_abs] using norm_le_pi_norm x 0
    have hy : |b| ≤ ‖y‖ := by simpa only [b, Real.norm_eq_abs] using norm_le_pi_norm y 0
    have hA : |a| ≤ t := by
      dsimp [t]
      linarith [norm_nonneg y]
    have hB : |b| ≤ t := by
      dsimp [t]
      linarith [norm_nonneg x]
    have hsum : |a| + |b| ≤ t^2 := by
      have h : |a| + |b| ≤ t := by
        dsimp [t]
        linarith
      exact h.trans (by nlinarith [sq_nonneg (t-1)])
    have hcoeff : |a^2+a*b+b^2-m*(a+b)| ≤ (3+|m|)*t^2 := calc
      _ ≤ |a|^2 + |a| * |b| + |b|^2 + |m| * (|a| + |b|) := by
        calc
          _ ≤ |a^2+a*b+b^2| + |m*(a+b)| := abs_sub _ _
          _ ≤ (|a^2| + |a*b| + |b^2|) + |m| * (|a| + |b|) := by
            rw [abs_mul m]
            exact add_le_add ((abs_add_le _ _).trans
              (add_le_add (abs_add_le _ _) le_rfl)) (mul_le_mul_of_nonneg_left (abs_add_le _ _) (abs_nonneg _))
          _ = _ := by rw [abs_mul, abs_pow, abs_pow]
      _ ≤ t^2 + t*t + t^2 + |m| * t^2 := by gcongr
      _ = _ := by ring
    have hdist : |a-b| ≤ ‖x-y‖ := by
      simpa only [a, b, Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x-y) 0
    change |a^2*(a-m)-b^2*(b-m)| ≤ (3+|m|)*t^2*‖x-y‖
    rw [show a^2*(a-m)-b^2*(b-m) = (a^2+a*b+b^2-m*(a+b))*(a-b) by ring, abs_mul]
    exact mul_le_mul hcoeff hdist (abs_nonneg _) ((abs_nonneg _).trans hcoeff)

/-- At zero damping the first history map already violates the printed PL hypothesis. -/
theorem eps0_not_regularQ (c : AdamMlp.Cfg) (he : c.ε = 0) (h₁ : c.β₁ ≠ 1) (h₂ : c.β₂ ≠ 1) :
    ¬ RegularQ (fun _ g => AdamMlp.adS c g) := by
  intro h
  obtain ⟨L,p,hpl⟩ := h 0
  let f := fun a : ℝ => AdamMlp.adS c (fun _ : Fin 1 => a)
  have hf : Continuous f := hpl.continuous.comp (continuous_pi fun _ => continuous_id)
  have h0 : f 0 = 0 := by simp [f, AdamMlp.adS_one_eps0 he h₁ h₂]
  have hlim : Tendsto f (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [h0] using (hf.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
  have hone : Tendsto f (𝓝[>] (0 : ℝ)) (𝓝 1) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [self_mem_nhdsWithin] with x hx
    change 0 < x at hx
    simp [f, AdamMlp.adS_one_eps0 he h₁ h₂, Real.sign_of_pos hx]
  exact zero_ne_one (tendsto_nhds_unique hlim hone)

/-- An atom-free denominator in law suffices to divide a quantity vanishing in probability. -/
private theorem ratio_vanishes {Ω Λ : Type*} [MeasurableSpace Ω] [MeasurableSpace Λ]
    {μ : Measure Ω} [IsProbabilityMeasure μ] {ν : Measure Λ} [IsProbabilityMeasure ν]
    {X Y : ℕ → Ω → ℝ} {Z : Λ → ℝ}
    (hX : TendstoInMeasure μ X atTop (fun _ => 0)) (hm : ∀ n, AEMeasurable (X n) μ)
    (hY : TendstoInDistribution Y atTop Z (fun _ => μ) ν) (hz : ∀ᵐ w ∂ν, Z w ≠ 0) :
    TendstoInMeasure μ (fun n ω => X n ω / Y n ω) atTop (fun _ => 0) := by
  rw [tendstoInMeasure_iff_norm]
  intro ε hε
  let g (p : ℝ × ℝ) := |p.2| - ε * |p.1|
  have hg : Continuous g := continuous_snd.abs.sub (continuous_const.mul continuous_fst.abs)
  have h := hY.continuous_comp_prodMk_of_tendstoInMeasure_const hg hX hm
  let S := Set.Ici (0 : ℝ)
  have hS : (ν.map (fun z => g (Z z,0))) S = 0 := by
    rw [Measure.map_apply_of_aemeasurable h.aemeasurable_limit measurableSet_Ici]
    apply measure_mono_null _ (ae_iff.mp hz)
    rintro w hw hn
    change 0 ≤ |(0 : ℝ)| - ε * |Z w| at hw
    simp only [abs_zero, zero_sub, neg_nonneg] at hw
    exact (not_lt_of_ge hw) (mul_pos hε (abs_pos.mpr hn))
  have hbd : (ν.map (fun z => g (Z z,0))) (frontier S) = 0 :=
    measure_mono_null isClosed_Ici.frontier_subset hS
  have ht := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' h.tendsto hbd
  simp only [ProbabilityMeasure.coe_mk, hS] at ht
  simp only [S, Measure.map_apply_of_aemeasurable (h.forall_aemeasurable _)
    measurableSet_Ici] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ht
    (fun _ => zero_le) (fun n => measure_mono ?_)
  intro ω hω
  change 0 ≤ |X n ω| - ε * |Y n ω|
  have hω' : ε ≤ ‖X n ω / Y n ω - 0‖ := hω
  have hp : ε ≤ |X n ω / Y n ω| := by simpa only [sub_zero, Real.norm_eq_abs] using hω'
  by_cases hy : Y n ω = 0
  · simp [hy]
  · rw [abs_div, le_div_iff₀ (abs_pos.mpr hy)] at hp
    exact sub_nonneg.mpr hp

/-- The first error disappears relative to the most recent error for the single fixed loss. -/
theorem relative_first_error (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : c.β₁ ≠ 1) (h₂ : c.β₂ ≠ 1) :
    TendstoInMeasure nestedLaw (fun n ω =>
      errorAt c.η (prediction c 0 n ω) / errorAt c.η (prediction c 1 n ω)) atTop (fun _ => 0) := by
  let m := center 0 c.η
  let F := prediction c 0
  let G := prediction c 1
  let N (n : ℕ) (ω : ℕ → Seed 2) := Real.sqrt n * errorAt c.η (F n ω)
  let D (n : ℕ) (ω : ℕ → Seed 2) := Real.sqrt n * errorAt c.η (G n ω)
  let ν (a : ℝ) := gaussianReal 0 (Var[contribution 0 a; stdPi 2]).toNNReal
  have hFm (n : ℕ) : Measurable (F n) := measurable_prediction c n 0
  have hGm (n : ℕ) : Measurable (G n) := measurable_prediction c n 1
  have hF : ∀ᵐ ω ∂nestedLaw, Tendsto (fun n => F n ω) atTop (𝓝 0) := by
    have h := avg_ae _ (contribution_pb 0 0).1 ((contribution_memLp 0 0).integrable (by norm_num))
    change ∀ᵐ ω ∂nestedLaw, Tendsto _ atTop (𝓝 (center 0 0)) at h
    simpa only [F, prediction_zero, center_zero] using h
  have hG := first_trained_ae c he hη h₁ h₂
  have hFclt : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * F n ω) atTop id
      (fun _ => nestedLaw) (ν 0) := by
    simpa only [F, prediction_zero, center_zero, sub_zero, ν] using nested_branch_clt 0
  have hR : TendstoInMeasure nestedLaw (fun n ω => F n ω * (F n ω - m)) atTop (fun _ => 0) := by
    apply tendstoInMeasure_of_tendsto_ae fun n => ((hFm n).mul ((hFm n).sub_const m)).aestronglyMeasurable
    filter_upwards [hF] with ω hω
    simpa using hω.mul (hω.sub_const m)
  have hNlaw : TendstoInDistribution N atTop (fun _ : ℝ => (0 : ℝ)) (fun _ => nestedLaw) (ν 0) := by
    have h := hFclt.continuous_comp_prodMk_of_tendstoInMeasure_const
      (g := fun p : ℝ × ℝ => p.1 * p.2) (by fun_prop) hR
      (fun n => ((hFm n).mul ((hFm n).sub_const m)).aemeasurable)
    exact h.congr (fun n => ae_of_all _ fun ω => by
      dsimp [N, errorAt, m]
      ring)
      (ae_of_all _ fun _ => mul_zero _)
  have hN : TendstoInMeasure nestedLaw N atTop (fun _ => 0) := by
    rw [tendstoInMeasure_iff_dist]
    exact CLT.cvpDist_of_tendstoInDistribution_const hNlaw
  have hM : TendstoInMeasure nestedLaw (fun n ω => (G n ω)^2) atTop (fun _ => m^2) := by
    apply tendstoInMeasure_of_tendsto_ae fun n => ((hGm n).pow_const 2).aestronglyMeasurable
    filter_upwards [hG] with ω hω
    exact hω.2.pow 2
  have hD : TendstoInDistribution D atTop (fun z : ℝ => z*m^2) (fun _ => nestedLaw) (ν c.η) := by
    have h := (first_trained_clt c he hη h₁ h₂).continuous_comp_prodMk_of_tendstoInMeasure_const
      (g := fun p : ℝ × ℝ => p.1 * p.2) (by fun_prop) hM (fun n => ((hGm n).pow_const 2).aemeasurable)
    exact h.congr (fun n => ae_of_all _ fun ω => by
      dsimp [D, errorAt, G, m]
      ring)
      (ae_of_all _ fun _ => rfl)
  have hm : m ≠ 0 := (softplus_centers hη hη).1.ne
  letI : NullSingletonClass (ν c.η) := nullSingletonClass_gaussianReal
    (Real.toNNReal_pos.mpr (first_branch_clt c.η).1).ne'
  have hz : ∀ᵐ z ∂ν c.η, z ≠ (0 : ℝ) := by
    rw [ae_iff]
    simp [ν]
  have hd := ratio_vanishes hN hNlaw.forall_aemeasurable hD
    (hz.mono fun z h => mul_ne_zero h (pow_ne_zero 2 hm))
  refine TendstoInMeasure.congr' ?_ (Filter.EventuallyEq.rfl) hd
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact ae_of_all _ fun ω => mul_div_mul_left _ _ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)).ne'

/-- An iid average can use a shared vanishing scalar, even when it is computed from the same sample. -/
private theorem parametric_avg (f : ℝ × Seed 2 → ℝ) (hf : Measurable f)
    (H : Seed 2 → ℝ) (hH : Measurable H) (hI : Integrable H (stdPi 2))
    (hb : ∀ r z, |f (r,z)| ≤ H z) (hc : ∀ᵐ z ∂stdPi 2, Continuous (fun r => f (r,z)))
    (r : ℕ → (ℕ → Seed 2) → ℝ) (hrm : ∀ n, Measurable (r n))
    (hr : TendstoInMeasure nestedLaw r atTop (fun _ => 0)) :
    TendstoInMeasure nestedLaw (fun n ω => avg (fun z => f (r n ω,z)) n ω) atTop
      (fun _ => ∫ z, f (0,z) ∂stdPi 2) := by
  classical
  let F (ω : ℕ → Seed 2) (n : ℕ) := avg (fun z => f (r n ω,z)) n ω
  have hme (n : ℕ) : Measurable (fun ω => F ω n) :=
    (Finset.measurable_sum _ fun (i : Fin n) _ => hf.comp
      ((hrm n).prodMk (measurable_pi_apply (i : ℕ)))).div_const _
  let u (m : ℕ) : ℝ := 1 / ((m : ℝ) + 1)
  have hu : Tendsto u atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  let B (j m : ℕ) : Set (Seed 2) := {z | ∃ q : ℚ, |(q : ℝ)| < u m ∧
    u j < |f (q,z) - f (0,z)|}
  have hB (j m : ℕ) : MeasurableSet (B j m) := by
    change MeasurableSet {z | ∃ q : ℚ, _}
    simp only [Set.ofPred_exists]
    refine MeasurableSet.iUnion fun q => ?_
    by_cases hq : |(q : ℝ)| < u m
    · simp only [hq, true_and]
      exact measurableSet_lt measurable_const
        ((hf.comp (measurable_const.prodMk measurable_id)).sub
          (hf.comp (measurable_const.prodMk measurable_id))).abs
    · simp [hq]
  let tail (j m : ℕ) := (B j m).indicator (fun z => 2 * H z)
  have ht (j m : ℕ) : Integrable (tail j m) (stdPi 2) := (hI.const_mul 2).indicator (hB j m)
  have htm (j m : ℕ) : Measurable (tail j m) := (hH.const_mul 2).indicator (hB j m)
  have hnon (z : Seed 2) : 0 ≤ H z := (abs_nonneg _).trans (hb 0 z)
  have hlim (j : ℕ) : Tendsto (fun m => ∫ z, tail j m z ∂stdPi 2) atTop (𝓝 0) := by
    have hj : 0 < u j := by dsimp [u]; positivity
    have hbound (m : ℕ) : ∀ᵐ z ∂stdPi 2, ‖tail j m z‖ ≤ 2 * H z := by
      refine ae_of_all _ fun z => ?_
      by_cases hz : z ∈ B j m
      · simp only [tail, Set.indicator_of_mem hz, Real.norm_eq_abs]
        rw [abs_of_nonneg (mul_nonneg (by norm_num) (hnon z))]
      · simp only [tail, Set.indicator_of_notMem hz, norm_zero]
        exact mul_nonneg (by norm_num) (hnon z)
    have ha : ∀ᵐ z ∂stdPi 2, Tendsto (fun m => tail j m z) atTop (𝓝 0) := by
      filter_upwards [hc] with z hcz
      obtain ⟨δ,hδ,hcδ⟩ := (Metric.continuousAt_iff.mp (hcz.continuousAt (x := 0))) (u j) hj
      apply (tendsto_const_nhds (x := (0 : ℝ))).congr'
      filter_upwards [hu.eventually_lt_const hδ] with m hm
      have hz : z ∉ B j m := by
        rintro ⟨q,hq,hbad⟩
        have hq' : dist (q : ℝ) 0 < δ := by
          rw [Real.dist_eq, sub_zero]
          exact hq.trans hm
        exact (not_lt_of_ge (le_of_lt (hcδ hq'))) (by simpa [Real.dist_eq] using hbad)
      simp [tail, hz]
    simpa using tendsto_integral_of_dominated_convergence (fun z => 2*H z)
      (fun m => (htm j m).aestronglyMeasurable) (hI.const_mul 2) hbound ha
  have hfm : Measurable (fun z : Seed 2 => f (0,z)) := hf.comp (measurable_const.prodMk measurable_id)
  have hfi : Integrable (fun z : Seed 2 => f (0,z)) (stdPi 2) :=
    hI.mono' hfm.aestronglyMeasurable (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hb 0 z)
  have hcoord : ∀ᵐ ω ∂nestedLaw, ∀ k : ℕ, Continuous (fun t => f (t,ω k)) :=
    ae_all_iff.2 fun k => by
      have h := (measurePreserving_eval_infinitePi (fun _ : ℕ => stdPi 2) k).quasiMeasurePreserving.ae hc
      exact h
  have hLL := ae_all_iff.2 fun j => ae_all_iff.2 fun m => avg_ae _ (htm j m) (ht j m)
  apply (exists_seq_tendstoInMeasure_atTop_iff (fun n => (hme n).aestronglyMeasurable)).2
  intro ns hns
  obtain ⟨ks,hks,hrk⟩ := (exists_seq_tendstoInMeasure_atTop_iff
    (fun n => (hrm n).aestronglyMeasurable)).1 hr ns hns
  refine ⟨ks,hks,?_⟩
  filter_upwards [hrk, hLL, hcoord, avg_ae _ hfm hfi] with ω hw hll hcont hav
  let N := fun i => ns (ks i)
  have hN : Tendsto N atTop atTop := hns.tendsto_atTop.comp hks.tendsto_atTop
  apply Metric.tendsto_atTop.mpr
  intro ε hε
  have hε4 : 0 < ε/4 := by linarith
  obtain ⟨j,hj⟩ := (hu.eventually_lt_const hε4).exists
  obtain ⟨m,hm⟩ := ((hlim j).eventually_lt_const hε4).exists
  have hu' : 0 < u m := by dsimp [u]; positivity
  have hr' : ∀ᶠ i in atTop, |r (N i) ω| < u m := by
    have hw' : Tendsto (fun i => |r (N i) ω|) atTop (𝓝 0) := by simpa using hw.abs
    exact hw'.eventually_lt_const hu'
  have ha' := ((hll j m).comp hN).eventually_lt_const (lt_trans hm (by linarith : ε/4 < ε/2))
  have hf' := Metric.tendsto_nhds.mp (hav.comp hN) (ε/4) hε4
  apply Filter.eventually_atTop.1
  filter_upwards [hr', ha', hf', hN.eventually (eventually_gt_atTop 0)] with i hi ha hf0 hn
  have hdiff (k : Fin (N i)) : |f (r (N i) ω, ω k) - f (0,ω k)| ≤ u j + tail j m (ω k) := by
    by_cases hk : ω k ∈ B j m
    · have hpos : 0 ≤ u j := by dsimp [u]; positivity
      simp only [tail, Set.indicator_of_mem hk]
      linarith [abs_sub (f (r (N i) ω,ω k)) (f (0,ω k)),
        hb (r (N i) ω) (ω k), hb 0 (ω k)]
    · simp only [tail, Set.indicator_of_notMem hk, add_zero]
      by_contra! hbad
      let O : Set ℝ := {x | |x| < u m ∧ u j < |f (x,ω k) - f (0,ω k)|}
      have hop : IsOpen O := (isOpen_lt continuous_abs continuous_const).inter
        (isOpen_lt continuous_const (((hcont k).sub continuous_const).abs))
      obtain ⟨q,hq⟩ := Rat.denseRange_cast.exists_mem_open hop
        (show O.Nonempty from ⟨r (N i) ω, hi, hbad⟩)
      exact hk ⟨q,hq⟩
  have hnr : 0 < (N i : ℝ) := Nat.cast_pos.mpr hn
  have habs : |F ω (N i) - avg (fun z => f (0,z)) (N i) ω| ≤ u j + avg (tail j m) (N i) ω := by
    simp only [F, avg, ← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hnr]
    apply (div_le_iff₀ hnr).2
    calc
      _ ≤ _ := Finset.abs_sum_le_sum_abs _ _
      _ ≤ _ := Finset.sum_le_sum fun k _ => hdiff k
      _ = _ := by
        simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul]
        field_simp [hnr.ne'] <;> ring
  rw [Real.dist_eq] at hf0 ⊢
  simp only [Function.comp_apply] at ha hf0
  exact (abs_sub_le (F ω (N i)) (avg (fun z => f (0,z)) (N i) ω) _).trans_lt (by linarith)

private theorem two_bound (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ g : Fin 2 → ℝ, |AdamMlp.adS c g| ≤ K := by
  let C := ∑ j, |AdamMlp.wa c 2 j| / Real.sqrt (AdamMlp.wd c 2 j)
  have hC : 0 ≤ C := Finset.sum_nonneg fun _ _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  refine ⟨|1 / (1-c.β₁^2)| * C, mul_nonneg (abs_nonneg _) hC, fun g => ?_⟩
  rw [AdamMlp.adS_eq_ratio, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  set d := Real.sqrt (∑ j, AdamMlp.wd c 2 j * g j ^ 2) with hdd
  change |(∑ j, AdamMlp.wa c 2 j * g j) / (d + c.ε)| ≤ C
  rw [he, add_zero]
  have hd0 : 0 ≤ d := Real.sqrt_nonneg _
  clear_value d
  rcases hd0.eq_or_lt with hd | hd
  · rw [← hd, div_zero, abs_zero]
    exact hC
  · rw [abs_div, abs_of_pos hd, div_le_iff₀ hd, hdd]
    exact AdamMlp.ratio_num_le (a := AdamMlp.wa c 2) (AdamMlp.wd_pos h₂ h₂') g

private def template (c : AdamMlp.Cfg) (s : ℝ) (p : ℝ × Seed 2) : ℝ :=
  secondRow c softplus (s*p.1) s ((p.2) 0, (p.2) 1)

private theorem template_avg (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₁ : 0 ≤ c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (hη : 0 < c.η) (s : ℝ) (hs : s = 1 ∨ s = -1) (r : ℕ → (ℕ → Seed 2) → ℝ)
    (hrm : ∀ n, Measurable (r n)) (hr : TendstoInMeasure nestedLaw r atTop (fun _ => 0)) :
    TendstoInMeasure nestedLaw (fun n ω => avg (fun z => template c s (r n ω,z)) n ω) atTop
      (fun _ => center c.η (c.η * lastGain c * s)) := by
  have hsp := softplus_diff.continuous.measurable
  have hd : deriv softplus = fun z => 1 / (1 + Real.exp (-z)) :=
    funext fun z => (RoutingProofs.hasDerivAt_softplus z).deriv
  have hsmeas := measurable_sign
  have hf : Measurable (template c s) := by
    unfold template secondRow firstRow
    simp only [adam_two c he h₁ h₁' h₂.le h₂', hd]
    fun_prop
  obtain ⟨K,hK,hB⟩ := two_bound c he h₂ h₂'
  let A := c.η + c.η*K
  let H := fun z : Seed 2 => (|z 1|+A) * (|softplus 0|+|z 0|+A)
  have habspb (j : Fin 2) : PB (fun z : Seed 2 => |z j|) := by
    refine ⟨(measurable_pi_apply j).abs, 1, 1, zero_le_one, fun z => ?_⟩
    simp only [abs_abs, one_mul, pow_one]
    have h := norm_le_pi_norm z j
    rw [Real.norm_eq_abs] at h
    linarith
  have hH : PB H := ((habspb 1).add (PB.const A)).mul
    (((PB.const |softplus 0|).add (habspb 0)).add (PB.const A))
  have hi : Integrable H (stdPi 2) := by simpa using hH.integrable_mul (PB.const 1)
  have bound (x : ℝ) (z : Seed 2) : |template c s (x,z)| ≤ H z := by
    let p := firstRow c.η (z 0) (z 1)
    let v := AdamMlp.adS c ![(s*x)*softplus (z 0), s*softplus p.1]
    let u := AdamMlp.adS c ![(s*x)*(z 1 * deriv softplus (z 0)), s*(p.2*deriv softplus p.1)]
    have hv : |v| ≤ K := hB _
    have hu : |u| ≤ K := hB _
    have hshift (w b d : ℝ) (hb : |b| ≤ 1) (hh : |d| ≤ K) :
        |w-c.η*b-c.η*d| ≤ |w|+A := calc
      _ ≤ |w-c.η*b|+|c.η*d| := abs_sub _ _
      _ ≤ (|w|+|c.η*b|)+|c.η*d| := add_le_add (abs_sub _ _) le_rfl
      _ ≤ |w|+A := by
        rw [abs_mul, abs_mul, abs_of_pos hη]
        dsimp [A]
        nlinarith [mul_le_mul_of_nonneg_left hb hη.le, mul_le_mul_of_nonneg_left hh hη.le]
    have hsig : |Real.sign (z 1)| ≤ 1 := by
      rcases Real.sign_apply_eq (z 1) with h | h | h <;> simp [h]
    have hv' : |p.2-c.η*v| ≤ |z 1| + A := by
      simpa [p,firstRow] using hshift (z 1) 1 v (by norm_num) hv
    have hu' := hshift (z 0) _ u hsig hu
    have hl := RoutingProofs.ideal_softplus_lipschitz (p.1-c.η*u) 0
    change |softplus (p.1-c.η*u)-softplus 0| ≤ 1 * |(p.1-c.η*u)-0| at hl
    have hx : |softplus (p.1-c.η*u)| ≤ |softplus 0|+|z 0|+A := by
      change |p.1-c.η*u| ≤ |z 0|+A at hu'
      simp only [sub_zero, one_mul] at hl
      have htri := abs_add_le (softplus (p.1-c.η*u)-softplus 0) (softplus 0)
      rw [sub_add_cancel] at htri
      linarith
    change |(p.2-c.η*v) * softplus (p.1-c.η*u)| ≤ _
    rw [abs_mul]
    exact mul_le_mul hv' hx (abs_nonneg _) ((abs_nonneg _).trans hv')
  have hz : ∀ᵐ z ∂stdPi 2, z 1 ≠ c.η := by
    have h : ∀ᵐ v ∂gaussianReal 0 1, v ≠ c.η := by
      rw [ae_iff]
      simp
    exact (measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) 1).quasiMeasurePreserving.ae h
  have hs' : s ≠ 0 := by rcases hs with h | h <;> simp [h]
  have hc : ∀ᵐ z ∂stdPi 2, Continuous (fun x => template c s (x,z)) := by
    filter_upwards [hz] with z hne
    have cont (a b : ℝ) (hb : b ≠ 0) : Continuous (fun x : ℝ => AdamMlp.adS c ![(s*x)*a,b]) := by
      simp_rw [adam_two c he h₁ h₁' h₂.le h₂']
      apply Continuous.div (by fun_prop) (by fun_prop)
      intro x
      exact (Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos
        (mul_nonneg h₂.le (sq_nonneg _)) (sq_pos_of_ne_zero hb))).ne'
    let p := firstRow c.η (z 0) (z 1)
    have hv := cont (softplus (z 0)) _ (mul_ne_zero hs' (softplus_pos p.1).ne')
    have hu := cont (z 1 * deriv softplus (z 0)) _ (mul_ne_zero hs' (mul_ne_zero
      (show p.2 ≠ 0 from sub_ne_zero.mpr hne) (softplus_deriv_pos p.1).ne'))
    unfold template secondRow
    dsimp only
    exact (continuous_const.sub (continuous_const.mul hv)).mul
      (softplus_diff.continuous.comp (continuous_const.sub (continuous_const.mul hu)))
  have hmean : (∫ z, template c s (0,z) ∂stdPi 2) = center c.η (c.η * lastGain c * s) := by
    apply integral_congr_ae
    filter_upwards [hz] with z hne
    have h := secondRow_ray (l := atTop (α := ℕ)) c he h₁ h₁' h₂.le h₂'
      (r := fun _ => 0) (t := fun _ => 1) tendsto_const_nhds (Eventually.of_forall fun _ => zero_lt_one)
      s hs (z 0,z 1) hne
    simpa [template, contribution] using (tendsto_nhds_unique tendsto_const_nhds h)
  rw [← hmean]
  exact parametric_avg _ hf _ hH.1 hi bound hc r hrm hr

private def branchPrediction (c : AdamMlp.Cfg) (n : ℕ) (ω : ℕ → Seed 2) : ℝ :=
  let a := c.η * lastGain c
  if center 0 c.η < avg (contribution 0 c.η) n ω then center c.η a else center c.η (-a)

/-- With high probability the second physical logit follows the branch selected by the first fluctuation. -/
theorem second_tracks_branch (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : 0 < c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) :
    TendstoInMeasure nestedLaw (fun n ω => prediction c 2 n ω - branchPrediction c n ω)
      atTop (fun _ => 0) := by
  let m := center 0 c.η
  let a := c.η * lastGain c
  let χ := errorAt c.η
  let r (n : ℕ) (ω : ℕ → Seed 2) := χ (prediction c 0 n ω) / χ (prediction c 1 n ω)
  have herr : Measurable χ := by
    show Measurable fun z : ℝ => z^2 * (z - center 0 c.η)
    fun_prop
  have hm (n : ℕ) : Measurable (r n) := (herr.comp (measurable_prediction c n 0)).div
    (herr.comp (measurable_prediction c n 1))
  have ht := template_avg c he h₁.le h₁' h₂ h₂' hη
  have hr := relative_first_error c he hη h₁'.ne h₂'.ne
  let P (s : ℝ) (n : ℕ) (ω : ℕ → Seed 2) := avg (fun z => template c s (r n ω,z)) n ω
  have hP : TendstoInMeasure nestedLaw (P 1) atTop (fun _ => center c.η a) := by
    simpa only [P, a, mul_one] using ht 1 (Or.inl rfl) r hm hr
  have hM : TendstoInMeasure nestedLaw (P (-1)) atTop (fun _ => center c.η (-a)) := by
    simpa only [P, a, mul_neg_one] using ht (-1) (Or.inr rfl) r hm hr
  have hmB (n : ℕ) : Measurable (branchPrediction c n) := Measurable.ite
    (measurableSet_lt measurable_const ((Finset.measurable_sum _ fun i _ =>
      (contribution_pb 0 c.η).1.comp (measurable_pi_apply (i : Fin n).val)).div_const _))
    measurable_const measurable_const
  have hneg : m < 0 := (softplus_centers hη hη).1
  have hF := avg_ae _ (contribution_pb 0 0).1 ((contribution_memLp 0 0).integrable (by norm_num))
  change ∀ᵐ ω ∂nestedLaw, Tendsto _ atTop (𝓝 (center 0 0)) at hF
  rw [center_zero] at hF
  have hsum (s t b : ℝ) (htpos : 0 < t) (z : Seed 2) :
      secondRow c softplus (t * (s*b)) (t*s) (z 0,z 1) = template c s (b,z) := by
    simp only [template, secondRow, mul_assoc, two_scale c he h₁.le h₁' h₂.le h₂' htpos]
  have hpath : ∀ᵐ ω ∂nestedLaw, ∀ᶠ n in atTop,
      prediction c 2 n ω = if m < avg (contribution 0 c.η) n ω then P 1 n ω else P (-1) n ω := by
    filter_upwards [hF, first_trained_ae c he hη h₁'.ne h₂'.ne,
      ae_all_iff.2 (avg_diffuse 0 0), ae_all_iff.2 (avg_diffuse c.η m)] with ω hf hg h0 hmn
    filter_upwards [hf.eventually (Ioi_mem_nhds hneg), hg.2.eventually_lt_const hneg,
      hg.1, eventually_gt_atTop (0 : ℕ)] with n hf0 hg0 heq hn
    obtain ⟨j,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
    let n := j+1
    let x := prediction c 0 n ω
    let y := prediction c 1 n ω
    have hx : 0 < χ x := by
      rw [show x = avg (contribution 0 0) n ω from prediction_zero c n ω]
      exact mul_pos (sq_pos_of_ne_zero (h0 j)) (sub_pos.mpr hf0)
    have hy : y ≠ m := by
      change prediction c 1 (j+1) ω ≠ m
      rw [heq]
      exact hmn j
    have hy₀ : y ≠ 0 := hg0.ne
    have hfold := second_logit c he h₁'.ne h₂'.ne χ softplus softplus_diff
      softplus_pos softplus_deriv_pos (atWidth n ω) hx
    change prediction c 2 n ω = (∑ i : Fin n,
      secondRow c softplus (χ x) (χ y) ((ω i) 0,(ω i) 1)) / n at hfold
    rw [hfold, ← heq]
    by_cases h : m < y
    · rw [if_pos h]
      have htpos : 0 < χ y := mul_pos (sq_pos_of_ne_zero hy₀) (sub_pos.mpr h)
      apply congrArg (fun b : ℝ => b / n)
      refine Finset.sum_congr rfl fun i _ => ?_
      have h1 : χ y * (1 * r n ω) = χ x := by
        change χ y * (1 * (χ x / χ y)) = χ x
        field_simp [htpos.ne'] <;> ring
      simpa only [h1, mul_one] using hsum 1 (χ y) (r n ω) htpos (ω i)
    · rw [if_neg h]
      have htn : χ y < 0 := mul_neg_of_pos_of_neg (sq_pos_of_ne_zero hy₀) (sub_neg.mpr (lt_of_le_of_ne (le_of_not_gt h) hy))
      apply congrArg (fun b : ℝ => b / n)
      refine Finset.sum_congr rfl fun i _ => ?_
      have h1 : -(χ y) * (-1 * r n ω) = χ x := by
        change -(χ y) * (-1 * (χ x / χ y)) = χ x
        field_simp [htn.ne] <;> ring
      simpa only [h1, mul_neg_one, neg_neg] using hsum (-1) (-(χ y)) (r n ω) (neg_pos.mpr htn) (ω i)
  apply (exists_seq_tendstoInMeasure_atTop_iff
    (fun n => ((measurable_prediction c n 2).sub (hmB n)).aestronglyMeasurable)).2
  intro ns hns
  obtain ⟨ks,hks,hp⟩ := (hP.comp hns.tendsto_atTop).exists_seq_tendsto_ae
  obtain ⟨js,hjs,hn⟩ := (hM.comp (hns.comp hks).tendsto_atTop).exists_seq_tendsto_ae
  refine ⟨ks ∘ js,hks.comp hjs,?_⟩
  filter_upwards [hp, hn, hpath] with ω hpω hnω hw
  apply Metric.tendsto_nhds.mpr
  intro ε hε
  filter_upwards [Metric.tendsto_nhds.mp (hpω.comp hjs.tendsto_atTop) ε hε,
    Metric.tendsto_nhds.mp hnω ε hε, ((hns.comp hks).comp hjs).tendsto_atTop.eventually hw]
    with i hi hj hiw
  simp only [Function.comp_apply, Pi.sub_apply] at *
  rw [hiw]
  unfold branchPrediction
  split
  · simpa only [Real.dist_eq, sub_zero, m, a] using hi
  · simpa only [Real.dist_eq, sub_zero, m, a] using hj

/-- The Gaussian limit of the centered first-branch fluctuation. -/
abbrev fluctuationLaw (η : ℝ) := gaussianReal 0 (Var[contribution 0 η; stdPi 2]).toNNReal

/-- The two atoms are selected by the sign of a centered nondegenerate Gaussian. -/
def twoPoint (c : AdamMlp.Cfg) (z : ℝ) : ℝ :=
  if 0 < z then center c.η (c.η * lastGain c) else center c.η (-(c.η * lastGain c))

private theorem interval_mass {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {ν : Measure ℝ}
    [IsProbabilityMeasure ν] {X : ∀ n, Ω n → ℝ} (h : TendstoInDistribution X atTop id μ ν)
    {S : Set ℝ} (hS : MeasurableSet S) (hb : ν (frontier S) = 0) :
    Tendsto (fun n => μ n (X n ⁻¹' S)) atTop (𝓝 (ν S)) := by
  have hb' : (ν.map id) (frontier S) = 0 := by simpa only [Measure.map_id] using hb
  have ht := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' h.tendsto hb'
  simpa only [ProbabilityMeasure.coe_mk, Measure.map_id,
    Measure.map_apply_of_aemeasurable (h.forall_aemeasurable _) hS] using ht

private theorem integral_choice {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (s : Set Ω) [DecidablePred (· ∈ s)] (hs : MeasurableSet s) (a b : ℝ) :
    (∫ ω, if ω ∈ s then a else b ∂μ) = μ.real s * a + (1-μ.real s) * b := by
  classical
  change (∫ ω, s.piecewise (fun _ => a) (fun _ => b) ω ∂μ) = _
  rw [integral_piecewise hs (integrable_const _).integrableOn (integrable_const _).integrableOn]
  simp [setIntegral_const, measureReal_compl hs, probReal_univ, smul_eq_mul]

private theorem branch_law (c : AdamMlp.Cfg) :
    TendstoInDistribution (branchPrediction c) atTop (twoPoint c) (fun _ => nestedLaw)
      (fluctuationLaw c.η) := by
  classical
  let m := center 0 c.η
  let f := contribution 0 c.η
  let A (n : ℕ) := {ω : ℕ → Seed 2 | m < avg f n ω}
  have hA (n : ℕ) : MeasurableSet (A n) :=
    measurableSet_lt measurable_const ((Finset.measurable_sum _ fun (i : Fin n) _ =>
      (contribution_pb 0 c.η).1.comp (measurable_pi_apply i.val)).div_const _)
  let ν := fluctuationLaw c.η
  letI : NullSingletonClass ν := nullSingletonClass_gaussianReal
    (Real.toNNReal_pos.mpr (first_branch_clt c.η).1).ne'
  have hp : Tendsto (fun n => nestedLaw (A n)) atTop (𝓝 (ν (Set.Ioi 0))) := by
    apply (interval_mass (nested_branch_clt c.η) measurableSet_Ioi
      (by simpa only [frontier_Ioi] using measure_singleton (μ := ν) (0 : ℝ))).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    congr 1
    ext ω
    change 0 < Real.sqrt n * (avg f n ω-m) ↔ m < avg f n ω
    rw [mul_pos_iff_of_pos_left (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)), sub_pos]
  have hpR : Tendsto (fun n => nestedLaw.real (A n)) atTop (𝓝 (ν.real (Set.Ioi 0))) :=
    (ENNReal.tendsto_toReal (measure_ne_top _ _)).comp hp
  apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (Measurable.ite (hA n) measurable_const measurable_const).aemeasurable)
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const).aemeasurable).2
  intro g
  let a := g (center c.η (c.η * lastGain c))
  let b := g (center c.η (-(c.η * lastGain c)))
  have hi (n : ℕ) : (∫ ω, g (branchPrediction c n ω) ∂nestedLaw) =
      nestedLaw.real (A n) * a + (1 - nestedLaw.real (A n)) * b := by
    simpa only [branchPrediction, apply_ite, A, a, b, m, f, Set.mem_ofPred_eq] using
      integral_choice nestedLaw (A n) (hA n) a b
  have hi' : (∫ z, g (twoPoint c z) ∂ν) =
      ν.real (Set.Ioi 0) * a + (1 - ν.real (Set.Ioi 0)) * b := by
    simpa only [twoPoint, apply_ite, Set.mem_Ioi, a, b] using
      integral_choice ν (Set.Ioi 0) measurableSet_Ioi a b
  have hlim := (hpR.mul_const a).add (((tendsto_const_nhds (x := (1 : ℝ))).sub hpR).mul_const b)
  rw [← hi'] at hlim
  exact hlim.congr fun n => (hi n).symm

/-- The second trained logit has a genuine two-point weak limit at positive memory. -/
theorem second_trained_law (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : 0 < c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) :
    twoPoint c 1 < twoPoint c (-1) ∧
    TendstoInDistribution (prediction c 2) atTop (twoPoint c) (fun _ => nestedLaw) (fluctuationLaw c.η) := by
  have ha : 0 < c.η * lastGain c := mul_pos hη (div_pos (Real.sqrt_pos.mpr (by linarith)) (by linarith))
  refine ⟨?_, ?_⟩
  · simp only [twoPoint, if_pos (zero_lt_one' ℝ), if_neg (show ¬ (0:ℝ) < -1 by norm_num)]
    exact (softplus_centers hη ha).2
  · exact tendstoInDistribution_of_tendstoInMeasure_sub (prediction c 2) (twoPoint c) (branch_law c)
      (second_tracks_branch c he hη h₁ h₁' h₂ h₂') (fun n => (measurable_prediction c n 2).aemeasurable)

private theorem difference_in_measure {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {X Y : ℕ → Ω → ℝ} {Z : Ω → ℝ} (hx : TendstoInMeasure μ X atTop Z)
    (hy : TendstoInMeasure μ Y atTop Z) :
    TendstoInMeasure μ (fun n ω => X n ω - Y n ω) atTop (fun _ => 0) := by
  rw [tendstoInMeasure_iff_norm] at hx hy ⊢
  intro ε hε
  have hp := (hx (ε/2) (half_pos hε)).add (hy (ε/2) (half_pos hε))
  rw [add_zero] at hp
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hp
    (fun _ => zero_le) (fun n => le_trans (measure_mono ?_) (measure_union_le _ _))
  intro ω hw
  change ε ≤ ‖X n ω - Y n ω - 0‖ at hw
  by_cases h : ε/2 ≤ ‖X n ω-Z ω‖
  · exact Or.inl h
  · refine Or.inr ?_
    change ε/2 ≤ ‖Y n ω-Z ω‖
    by_contra! H
    simp only [Real.norm_eq_abs, sub_zero] at h H hw
    rw [abs_sub_comm (Y n ω) (Z ω)] at H
    linarith [abs_sub_le (X n ω) (Z ω) (Y n ω)]

/-- The first two adjacent blocks are independent with the same finite particle law. -/
private theorem adjacent_blocks (n : ℕ) :
    MeasurePreserving (fun ω : ℕ → Seed 2 =>
      ((fun i : Fin n => ω i), (fun i : Fin n => ω (n + i.val)))) nestedLaw
      ((Measure.pi fun _ : Fin n => stdPi 2).prod (Measure.pi fun _ : Fin n => stdPi 2)) := by
  let e : Fin n ⊕ Fin n → ℕ := Sum.elim Fin.val (fun i => n+i.val)
  have hei : Function.Injective e := by
    intro x y h
    cases x with
    | inl i =>
      cases y with
      | inl j => exact congrArg Sum.inl (Fin.ext h)
      | inr j =>
        change i.val = n+j.val at h
        omega
    | inr i =>
      cases y with
      | inl j =>
        change n+i.val = j.val at h
        omega
      | inr j =>
        change n+i.val = n+j.val at h
        exact congrArg Sum.inr (Fin.ext (Nat.add_left_cancel h))
  have hi : iIndepFun (fun j : Fin n ⊕ Fin n => fun ω : ℕ → Seed 2 => ω (e j)) nestedLaw :=
    (iIndepFun_infinitePi (P := fun _ : ℕ => stdPi 2) (X := fun _ x => x)
      (fun _ => measurable_id)).precomp hei
  have hm (j : Fin n ⊕ Fin n) : Measurable (fun ω : ℕ → Seed 2 => ω (e j)) := measurable_pi_apply _
  have h : MeasurePreserving (fun ω : ℕ → Seed 2 => fun j => ω (e j)) nestedLaw
      (Measure.pi fun _ : Fin n ⊕ Fin n => stdPi 2) := by
    refine ⟨measurable_pi_iff.2 hm, ?_⟩
    simpa only [nestedLaw, Measure.infinitePi_map_eval] using
      hi.map_fun_eq_pi_map (fun i => (hm i).aemeasurable)
  exact (measurePreserving_sumPiEquivProdPi (fun _ : Fin n ⊕ Fin n => stdPi 2)).comp h

/-- Independent adjacent blocks give an obstruction to probability convergence to any random logit. -/
theorem second_trained_not_in_probability (c : AdamMlp.Cfg) (he : c.ε = 0) (hη : 0 < c.η)
    (h₁ : 0 < c.β₁) (h₁' : c.β₁ < 1) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (L : (ℕ → Seed 2) → ℝ) : ¬ TendstoInMeasure nestedLaw (prediction c 2) atTop L := by
  intro hL
  let f := contribution 0 c.η
  let m := center 0 c.η
  let ν := fluctuationLaw c.η
  let ρ (n : ℕ) := Measure.pi fun _ : Fin n => stdPi 2
  let T := CLT.fluctuation (stdPi 2) f
  let S (n : ℕ) (l b : ℝ) := T n ⁻¹' Set.Ioo l b
  have hTm (n : ℕ) : Measurable (T n) := by
    have hf : Measurable f := (contribution_pb 0 c.η).1
    exact ((Finset.measurable_sum _ fun i _ => hf.comp (measurable_pi_apply i)).sub_const _).const_mul _
  have hv := (Real.toNNReal_pos.mpr (first_branch_clt c.η).1).ne'
  letI : NullSingletonClass ν := nullSingletonClass_gaussianReal hv
  letI : ν.IsOpenPosMeasure := (gaussianReal_absolutelyContinuous' 0 hv).isOpenPosMeasure
  have hclt := CLT.iid_clt (stdPi 2) (contribution_pb 0 c.η).1 (contribution_memLp 0 c.η)
  have hmass (l b : ℝ) (hlb : l < b) :
      Tendsto (fun n => ρ n (S n l b)) atTop (𝓝 (ν (Set.Ioo l b))) := by
    apply interval_mass hclt measurableSet_Ioo
    rw [frontier_Ioo hlb]
    change ν {l,b} = 0
    exact (Set.toFinite _).measure_zero ν
  have hprod := ((ENNReal.tendsto_toReal (measure_ne_top ν _)).comp (hmass 1 2 (by norm_num))).mul
    ((ENNReal.tendsto_toReal (measure_ne_top ν _)).comp (hmass (-4) (-3) (by norm_num)))
  have hpos (l b : ℝ) (h : l < b) : 0 < (ν (Set.Ioo l b)).toReal :=
    ENNReal.toReal_pos (isOpen_Ioo.measure_pos ν (Set.nonempty_Ioo.mpr h)).ne' (measure_ne_top _ _)
  let δ := twoPoint c (-1) - twoPoint c 1
  have hδ : 0 < δ := sub_pos.mpr (second_trained_law c he hη h₁ h₁' h₂ h₂').1
  have hphys : TendstoInMeasure nestedLaw (fun n ω => prediction c 2 n ω - L ω) atTop (fun _ => 0) := by
    simpa only [tendstoInMeasure_iff_norm, sub_zero] using hL
  have htrack := second_tracks_branch c he hη h₁ h₁' h₂ h₂'
  have hbranch : TendstoInMeasure nestedLaw (branchPrediction c) atTop L := by
    have h := difference_in_measure hphys htrack
    rw [tendstoInMeasure_iff_norm] at h ⊢
    have eqn (n : ℕ) (ω : ℕ → Seed 2) : (prediction c 2 n ω - L ω) -
        (prediction c 2 n ω - branchPrediction c n ω) = branchPrediction c n ω - L ω := by ring
    simpa only [sub_zero, eqn] using h
  have hdouble : Tendsto (fun n : ℕ => n+n) atTop atTop :=
    tendsto_atTop_mono (fun n => Nat.le_add_right n n) tendsto_id
  have hgap := (tendstoInMeasure_iff_norm.mp (difference_in_measure hbranch (hbranch.comp hdouble))) δ hδ
  have lower : ∀ᶠ n : ℕ in atTop, ρ n (S n 1 2) * ρ n (S n (-4) (-3)) ≤
      nestedLaw {ω | δ ≤ ‖branchPrediction c n ω - branchPrediction c (n+n) ω - 0‖} := by
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hS (l b : ℝ) : MeasurableSet (S n l b) := hTm n measurableSet_Ioo
    have hprob := (adjacent_blocks n).measure_preimage
      ((hS 1 2).prod (hS (-4) (-3))).nullMeasurableSet
    rw [Measure.prod_prod] at hprob
    rw [← hprob]
    apply measure_mono
    intro ω hw
    have hx : 1 < T n (fun i => ω i.val) := hw.1.1
    have hx' : T n (fun i => ω i.val) < 2 := hw.1.2
    have hy : T n (fun i => ω (n+i.val)) < -3 := hw.2.2
    let x := ∑ i : Fin n, f (ω i.val)
    let y := ∑ i : Fin n, f (ω (n+i.val))
    let b : ℝ := (Real.sqrt n)⁻¹
    have hb : 0 < b := inv_pos.mpr (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
    change 1 < b*(x-n*m) at hx
    change b*(x-n*m) < 2 at hx'
    change b*(y-n*m) < -3 at hy
    have hx₀ : 0 < x-n*m := (mul_pos_iff_of_pos_left hb).mp (by linarith)
    have hxy : x+y-(n+n : ℕ)*m < 0 := by
      have h : b*((x-n*m)+(y-n*m)) < 0 := by
        rw [mul_add]
        linarith
      have h' := neg_of_mul_neg_right h hb.le
      push_cast
      linarith
    have hsum : (∑ i : Fin (n+n), f (ω i.val)) = x+y := by
      dsimp only [x, y]
      rw [Fin.sum_univ_eq_sum_range (fun i => f (ω i)) (n+n),
        Fin.sum_univ_eq_sum_range (fun i => f (ω i)) n,
        Fin.sum_univ_eq_sum_range (fun i => f (ω (n+i))) n, Finset.sum_range_add]
    have ha : m < avg f n ω := (lt_div_iff₀ (Nat.cast_pos.mpr hn)).2 (by linarith)
    have ha' : ¬ m < avg f (n+n) ω := by
      change ¬ m < (∑ i : Fin (n+n), f (ω i.val)) / (n+n : ℕ)
      rw [hsum, lt_div_iff₀ (Nat.cast_pos.mpr (by omega : 0 < n + n))]
      linarith
    change δ ≤ ‖branchPrediction c n ω - branchPrediction c (n+n) ω - 0‖
    have hleft : branchPrediction c n ω = twoPoint c 1 := by
      have ha₂ : center 0 c.η < avg (contribution 0 c.η) n ω := ha
      simp only [branchPrediction, twoPoint, if_pos ha₂, if_pos (zero_lt_one' ℝ)]
    have hright : branchPrediction c (n+n) ω = twoPoint c (-1) := by
      have ha₂ : ¬ center 0 c.η < avg (contribution 0 c.η) (n+n) ω := ha'
      simp only [branchPrediction, twoPoint, if_neg ha₂, if_neg (show ¬ (0:ℝ) < -1 by norm_num)]
    rw [hleft, hright, sub_zero, Real.norm_eq_abs, abs_sub_comm,
      abs_of_pos (show 0 < twoPoint c (-1)-twoPoint c 1 from hδ)]
  have hgapR := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp hgap
  have lowR := lower.mono fun n hn => ENNReal.toReal_mono (measure_ne_top _ _) hn
  simp only [ENNReal.toReal_mul] at lowR
  have h := le_of_tendsto_of_tendsto hprod hgapR lowR
  exact (mul_pos (hpos 1 2 (by norm_num)) (hpos (-4) (-3) (by norm_num))).not_ge
    (by simpa only [ENNReal.toReal_zero] using h)

/-- The explicit positive-memory configuration uses the same smooth bounded-below loss twice. -/
def exampleCfg : AdamMlp.Cfg :=
  ⟨softplus, deriv softplus, errorAt 1, 1, 1/2, 1/2, 0⟩

/-- Symmetry gives exactly half the Gaussian mass to each of the two branches. -/
theorem branch_mass (η : ℝ) : (fluctuationLaw η).real (Set.Ioi 0) = 1/2 := by
  let ν := fluctuationLaw η
  letI : NullSingletonClass ν := nullSingletonClass_gaussianReal
    (Real.toNNReal_pos.mpr (first_branch_clt η).1).ne'
  have hmap : ν.map (fun x => -x) = ν := by
    simpa only [ν, fluctuationLaw, neg_zero] using
      (gaussianReal_map_neg (μ := 0) (v := (Var[contribution 0 η; stdPi 2]).toNNReal))
  have hn : ν (Set.Iio 0) = ν (Set.Ioi 0) := calc
    _ = ν ((fun x : ℝ => -x) ⁻¹' Set.Ioi 0) := by congr 1; ext x; simp
    _ = ν (Set.Ioi 0) := by rw [← Measure.map_apply measurable_neg measurableSet_Ioi, hmap]
  have hclosed : ν (Set.Iic 0) = ν (Set.Iio 0) := measure_congr Iio_ae_eq_Iic.symm
  have hmass := measureReal_add_measureReal_compl (μ := ν) (measurableSet_Ioi (a := (0 : ℝ)))
  have hEq : ν.real (Set.Iic 0) = ν.real (Set.Ioi 0) := congrArg ENNReal.toReal (hclosed.trans hn)
  rw [Set.compl_Ioi, hEq, probReal_univ] at hmass
  change ν.real (Set.Ioi 0) = 1/2
  linarith

/- Assumption 2.3.2 [TP4b:678-679]: “Assume $\phi'$, $\eps_t$, and $Q^l_t$ for all $l,t$ are pseudo-Lipschitz.”
   Remark 2.8.4 [TP4b:1422]: “the pseudo-Lipschitz conditions can likely be relaxed to allow $\phi=\relu$ and $Q^l_t=\sgn$”.
   The second passage concerns §2.8. Here the input is 1. The input and readout columns have
   (a,b,c,d)=(0,0,0,1) and (1,0,0,1) [TP4b:907-926]. Both are trained. -/

/-- One trained Gaussian μP MLP has a deterministic first logit and a non-Cauchy second logit. -/
theorem adam_eps0_two_step_counterexample :
    (∀ᵐ ω ∂nestedLaw, Tendsto (fun n => prediction exampleCfg 1 n ω) atTop (𝓝 (center 0 1))) ∧
    twoPoint exampleCfg 1 < twoPoint exampleCfg (-1) ∧
    TendstoInDistribution (prediction exampleCfg 2) atTop (twoPoint exampleCfg) (fun _ => nestedLaw)
      (fluctuationLaw 1) ∧
    ∀ L : (ℕ → Seed 2) → ℝ, ¬ TendstoInMeasure nestedLaw (prediction exampleCfg 2) atTop L := by
  have h₁ : 0 < exampleCfg.β₁ := by norm_num [exampleCfg]
  have h₁' : exampleCfg.β₁ < 1 := by norm_num [exampleCfg]
  have h₂ : 0 < exampleCfg.β₂ := by norm_num [exampleCfg]
  have h₂' : exampleCfg.β₂ < 1 := by norm_num [exampleCfg]
  have hη : 0 < exampleCfg.η := zero_lt_one
  have h := second_trained_law exampleCfg rfl hη h₁ h₁' h₂ h₂'
  exact ⟨(first_trained_ae exampleCfg rfl hη h₁'.ne h₂'.ne).mono (fun _ hω => hω.2),
    h.1, h.2, second_trained_not_in_probability exampleCfg rfl hη h₁ h₁' h₂ h₂'⟩

/-- Adjoint reuse transfers the pairing with a sparse mask into a fourth-moment lower bound. -/
theorem sparse_adjoint_fourth {n : ℕ} (W : Fin n → Fin n → ℝ) (A : Finset (Fin n)) (h : Fin n → ℝ) :
    ((∑ j, Ops.linearT 1 W (fun i => if i ∈ A then 1 else 0) j * h j) / n)^4 ≤
      ((A.card : ℝ) / n)^3 * ((∑ i, (Ops.linear 1 W h i)^4) / n) := by
  classical
  let v := Ops.linear 1 W h
  have adj : (∑ j, Ops.linearT 1 W (fun i => if i ∈ A then 1 else 0) j * h j) = ∑ i ∈ A, v i := by
    have ht (j : Fin n) : Ops.linearT 1 W (fun i => if i ∈ A then 1 else 0) j =
        ∑ i ∈ A, W i j := by
      simp [Ops.linearT_apply, ite_mul, Finset.sum_ite_mem_eq]
    simp only [ht, Finset.sum_mul]
    rw [Finset.sum_comm]
    simp [v, Ops.linear_apply]
  have cs₁ := sq_sum_le_card_mul_sum_sq (s := A) (f := v)
  have cs₂ := sq_sum_le_card_mul_sum_sq (s := A) (f := fun i => (v i)^2)
  have hfour : (∑ i ∈ A, v i)^4 ≤ (A.card : ℝ)^3 * ∑ i, (v i)^4 := calc
    (∑ i ∈ A, v i)^4 = ((∑ i ∈ A, v i)^2)^2 := by ring
    _ ≤ ((A.card : ℝ) * ∑ i ∈ A, (v i)^2)^2 := pow_le_pow_left₀ (sq_nonneg _) cs₁ 2
    _ = (A.card : ℝ)^2 * (∑ i ∈ A, (v i)^2)^2 := mul_pow _ _ _
    _ ≤ (A.card : ℝ)^2 * ((A.card : ℝ) * ∑ i ∈ A, ((v i)^2)^2) :=
      mul_le_mul_of_nonneg_left cs₂ (sq_nonneg _)
    _ ≤ (A.card : ℝ)^3 * ∑ i, (v i)^4 := by
      have hsub := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ A)
        (f := fun i => (v i)^4) (fun i _ _ => by positivity)
      simp only [← pow_mul]
      calc
        _ = (A.card : ℝ)^3 * ∑ i ∈ A, (v i)^4 := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hsub (by positivity)
  rw [adj, div_pow, div_pow]
  change _ ≤ ((A.card : ℝ)^3 / (n : ℝ)^3) * ((∑ i, (v i)^4) / n)
  rw [div_mul_div_comm, ← pow_succ]
  exact div_le_div_of_nonneg_right hfour (by positivity)

end EpsZeroFrontier
end TensorEngine.Programs.Mu

#print axioms TensorEngine.Programs.Mu.adam_eps0_shallow_predictions
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.adam_two
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.nested_primitive_law
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.first_trained_ae
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.initial_gradients_ae
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.first_trained_clt
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.example_smooth
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.eps0_not_regularQ
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.relative_first_error
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.second_tracks_branch
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.second_trained_law
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.second_trained_not_in_probability
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.branch_mass
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.adam_eps0_two_step_counterexample
#print axioms TensorEngine.Programs.Mu.EpsZeroFrontier.sparse_adjoint_fourth
