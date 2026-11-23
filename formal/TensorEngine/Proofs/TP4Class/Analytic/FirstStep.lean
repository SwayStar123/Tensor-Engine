import TensorEngine.Proofs.TP4Class.Analytic.Stability
import TensorEngine.Proofs.TP4Class.Analytic.Kernel
import TensorEngine.Proofs.TP4Class.Analytic.Activation
import TensorEngine.Proofs.Programs.Stein
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped Topology BigOperators

variable {k d : ℕ}

def probe (ξ : Input d) (a : ℝ) : Routine d where
  η := a
  sample := fun _ => ξ
  loss := fun _ => id
  diff := fun _ => differentiable_id
  continuousGrad := fun _ => by simpa using continuous_const

/-- Same-input moments in eq:Gammal and the coefficient in lem:Z1decomp [MP:802–843]. -/
structure FirstMoments where
  energyH : ℝ
  energyX : ℝ
  overlap : ℝ
  slopeOverlap : ℝ
  beta : ℝ

def firstLayerMoments (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k)
    (v : FirstMoments) : FirstMoments :=
  let q := featureCov N.act l.val ξ ξ
  let a := Real.sqrt q
  let b := v.overlap / a
  let backVar := ∏ j : Layer k, if l < j then
    gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ else 1
  let β := (if N.param.layerR l = 0 then -v.overlap else 0) + v.beta * v.slopeOverlap
  let h₀ := fun (z : Fin 3 → ℝ) => a * z 0
  let h₁ := fun (z : Fin 3 → ℝ) =>
    b * z 0 + Real.sqrt (v.energyX - b ^ 2) * z 1 +
      η * β * Real.sqrt backVar * z 2 * deriv N.act (h₀ z)
  ⟨∫ z, h₁ z ^ 2 ∂stdPi 3, ∫ z, N.act (h₁ z) ^ 2 ∂stdPi 3,
   ∫ z, N.act (h₀ z) * N.act (h₁ z) ∂stdPi 3,
   ∫ z, deriv N.act (h₀ z) * deriv N.act (h₁ z) ∂stdPi 3, β⟩

def firstMoments (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) : FirstMoments :=
  let q := Training.gram ξ ξ
  Fin.induction (motive := fun _ => FirstMoments) (firstLayerMoments N ξ η 0 ⟨q, q, q, 1, 0⟩)
    (fun j prev => firstLayerMoments N ξ η j.succ prev) l

def energy (kind : Feature) (v : FirstMoments) : ℝ :=
  match kind with
  | .pre => v.energyH
  | .post => v.energyX

/-- The old readout contracts every surviving hidden update in βᴸ [MP:824–843, 1009–1019]. -/
def firstLogit (N : Network k d) (ξ : Input d) (η : ℝ) : ℝ :=
  let v := firstMoments N ξ η (Fin.last k)
  η * ((if N.param.initCost (Fin.last _) = 1 then v.beta * v.slopeOverlap else 0) -
       (if N.param.stepCost (Fin.last _) = 1 then v.overlap else 0))

/-- Same-input specialization of eq:Zzt, including singular Gaussian pairs [MP:510–597, 824–843]. -/
theorem first_energy_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)) (ξ : Input d) (η : ℝ)
    (kind : Feature) (l : Layer k) :
    AtLimit (gramChange N kind (probe ξ η) 1 l ξ ξ)
      (energy kind (firstMoments N ξ η l) - energy kind (firstMoments N ξ 0 l)) := by
  sorry

/-- Final readout by Gaussian integration by parts, thm:geluFunctionMoves [MP:1009–1019]. -/
theorem first_logit_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)) (ξ : Input d) (η : ℝ) :
    AtLimit (logits N (probe ξ η) 1 ξ) (firstLogit N ξ η) := by
  sorry

/-- Frozen Gaussian tests in [MP:848–850, 947–957]. -/
private inductive GaussianTest
  | variance | nextVariance | slope | energyVar | energyNoise | overlapVar | overlapNoise
  | slopeVar | slopeNoise | slopeCross | weight

/-- The weight is one for tanh and σ for the singular slope curvatures of σ-GELU. -/
private def frozenTests (φ : ℝ → ℝ) (q w : ℝ) : GaussianTest → ℝ :=
  let E := fun f => Limits.gaussAvg f q.toNNReal
  let s := deriv φ
  let t := iteratedDeriv 2 φ
  let u := iteratedDeriv 3 φ
  let e := iteratedDeriv 2 (fun x => φ x ^ 2)
  fun
  | .variance => q
  | .nextVariance => ∫ z : Fin 2 → ℝ, φ (Real.sqrt q * z 0) ^ 2 ∂stdPi 2
  | .slope => E (fun x => s x ^ 2)
  | .energyVar => E e / 2
  | .energyNoise => E (fun x => e x * s x ^ 2)
  | .overlapVar => E (fun x => φ x * t x) / 2
  | .overlapNoise => E (fun x => φ x * t x * s x ^ 2)
  | .slopeVar => w * E (fun x => s x * u x) / 2
  | .slopeNoise => w * E (fun x => u x * s x ^ 3)
  | .slopeCross => w * E (fun x => t x ^ 2)
  | .weight => w

private abbrev TestTable (k : ℕ) := Layer k → GaussianTest → ℝ

private def layerTests (φ : ℝ → ℝ) (ξ : Input d) (w : ℝ) : TestTable k :=
  fun l => frozenTests φ (featureCov φ l.val ξ ξ) w

/-- The last two entries track βγ₁₁ at zero and its weighted second derivative. -/
private inductive Variation
  | pre | post | overlap | oldValue | oldSecond

/-- The centered adjoint contributes its variance D exactly once to each second variation. -/
private def advanceVariation (p : AbcParam (k + 1)) (a : TestTable k) (l : Layer k)
    (v : Variation → ℝ) : Variation → ℝ :=
  let c := a l
  let b := (if p.layerR l = 0 then -c .variance else 0) + v .oldValue
  let b₂ := (if p.layerR l = 0 then -(c .weight * v .overlap) else 0) + v .oldSecond
  let D := b ^ 2 * ∏ j : Layer k, if l < j then a j .slope else 1
  let s₂ := c .slopeNoise * D + c .slopeVar * v .post + c .slopeCross * v .overlap
  fun
  | .pre => v .post + 2 * D * c .slope
  | .post => c .energyVar * v .post + c .energyNoise * D
  | .overlap => c .overlapVar * v .post + c .overlapNoise * D + c .slope * v .overlap
  | .oldValue => b * c .slope
  | .oldSecond => b₂ * c .slope + b * s₂

private def firstVariation (p : AbcParam (k + 1)) (a : TestTable k) (l : Layer k) : Variation → ℝ :=
  Fin.induction (motive := fun _ => Variation → ℝ) (advanceVariation p a 0 (fun _ => 0))
    (fun j prev => advanceVariation p a j.succ prev) l

/-- The old readout depends on the product βγ₁₁, including updates below the current layer. -/
private def oldReadout (v : FirstMoments) : ℝ := v.beta * v.slopeOverlap

private abbrev PaperMap (φ : ℝ → ℝ) := φ = Real.tanh ∨ ∃ σ : ℝ, 0 < σ ∧ φ = sigmaGelu σ

/-- Data passed between Gaussian expectations, including feasibility of the covariance path. -/
private structure MomentJet (w q : ℝ) (v : ℝ → FirstMoments) (a : Variation → ℝ) : Prop where
  variance_pos : 0 < q
  post_zero : (v 0).energyX = q
  overlap_zero : (v 0).overlap = q
  feasible : ∀ η, (v η).overlap ^ 2 ≤ q * (v η).energyX
  value : oldReadout (v 0) = a .oldValue
  regular : ∀ f ∈ ({FirstMoments.energyH, FirstMoments.energyX, FirstMoments.overlap, oldReadout} :
    Set (FirstMoments → ℝ)), ContDiffAt ℝ 3 (fun η => f (v η)) 0
  stationary : ∀ f ∈ ({FirstMoments.energyX, FirstMoments.overlap, oldReadout} :
    Set (FirstMoments → ℝ)), deriv (fun η => f (v η)) 0 = 0
  pre : iteratedDeriv 2 (fun η => (v η).energyH) 0 = a .pre
  post : iteratedDeriv 2 (fun η => (v η).energyX) 0 = a .post
  overlap : iteratedDeriv 2 (fun η => (v η).overlap) 0 = a .overlap
  oldSecond : w * iteratedDeriv 2 (fun η => oldReadout (v η)) 0 = a .oldSecond

/-- One Price differentiation step at a possibly rank-one forward covariance [MP:891–957]. -/
private theorem gaussian_layer_jet (N : Network k d) (hφ : PaperMap N.act) (ξ : Input d)
    (w : ℝ) (l : Layer k) (v : ℝ → FirstMoments) (a : Variation → ℝ)
    (hv : MomentJet w (featureCov N.act l.val ξ ξ) v a) :
    MomentJet w (featureCov N.act (l.val + 1) ξ ξ)
      (fun η => firstLayerMoments N ξ η l (v η))
      (advanceVariation N.param (layerTests N.act ξ w) l a) := by
  -- Condition on H. The conditional mean is overlap * H / q and the variance is
  -- energyX - overlap²/q + η² β² backVar φ'(H)². Feasibility makes both summands nonnegative.
  -- For a test g, the heat average at variance t has j-th t-derivative E[g^(2j)] / 2^j.
  -- Extend to t < 0 by the degree-three Taylor polynomial at zero. Gaussian domination
  -- gives a C³ extension in mean and variance for each fixed activation and scale.
  -- Equivalently apply CLT.gaussMean_hasGradientWithinAt_smooth on the PSD covariance of
  -- (H,Y,ηβV), first to (x,y,u) ↦ f(x)g(y+uφ'(x)), then to its Hessian entries twice.
  -- Stein cancels the overlap'' terms for g(y)=y²,φ(y)². For f(H)g(y) their coefficient
  -- is E[f'g']. The η² term contributes D E[f g'' φ'²].
  -- Cauchy–Schwarz on the new feature pair supplies feasibility for the next layer.
  sorry

/-- Iterating the Gaussian step starts from a constant input Gram and zero tangent. -/
private theorem first_moment_jet (N : Network k d) (hφ : PaperMap N.act) (ξ : Input d)
    (hq : 0 < Training.gram ξ ξ) (w : ℝ) (l : Layer k) :
    MomentJet w (featureCov N.act (l.val + 1) ξ ξ) (fun η => firstMoments N ξ η l)
      (firstVariation N.param (layerTests N.act ξ w) l) := by
  induction l using Fin.induction with
  | zero =>
    let q := Training.gram ξ ξ
    let v : ℝ → FirstMoments := fun _ => ⟨q, q, q, 1, 0⟩
    have hbase : MomentJet w q v (fun _ => 0) := by
      refine ⟨hq, rfl, rfl, fun _ => ?_, ?_, fun _ _ => contDiffAt_const, fun _ _ => ?_,
        ?_, ?_, ?_, ?_⟩
      · exact le_of_eq (pow_two q)
      · simp [v, oldReadout]
      · simp [v]
      all_goals simp [v, oldReadout, iteratedDeriv_const]
    simpa only [firstMoments, firstVariation, Fin.induction_zero] using
      gaussian_layer_jet N hφ ξ w 0 v (fun _ => 0) hbase
  | succ j ih =>
    simpa only [firstMoments, firstVariation, Fin.induction_succ] using
      gaussian_layer_jet N hφ ξ w j.succ (fun η => firstMoments N ξ η j.castSucc)
        (firstVariation N.param (layerTests N.act ξ w) j.castSucc) ih

/-- Signs of the frozen tests at tanh or in the rescaled σ-GELU limit [MP:978–990, 1038–1051]. -/
private structure TestSigns (c : GaussianTest → ℝ) : Prop where
  variance : 0 < c .variance
  nextVariance : 0 < c .nextVariance
  slope : 0 < c .slope
  energyVar : 0 ≤ c .energyVar
  energyNoise : 0 < c .energyNoise
  overlapVar : c .overlapVar ≤ 0
  overlapNoise : c .overlapNoise ≤ 0
  slopeVar : c .slopeVar ≤ 0
  slopeNoise : c .slopeNoise < 0
  slopeCross : 0 ≤ c .slopeCross
  weight : 0 ≤ c .weight

/-- Stein applied to tanh times a slope power handles all four weighted energy and slope tests. -/
private theorem tanh_weighted_curvature (v : NNReal) (hv : v ≠ 0) (j : ℕ) :
    let s := fun x => 1 - Real.tanh x ^ 2
    0 < Limits.gaussAvg (fun x => (2 * s x - 4 * Real.tanh x ^ 2) * s x ^ (j + 1)) v := by
  let u := Real.tanh
  let s := fun x => 1 - u x ^ 2
  let f := fun x => 2 * u x * s x ^ (j + 1)
  let M := fun (a x : ℝ) => (2 * s x - 4 * a * u x ^ 2) * s x ^ (j + 1)
  let n : ℝ := (j : ℝ) + 1
  have hn : 1 ≤ n := by
    dsimp only [n]
    linarith only [Nat.cast_nonneg (α := ℝ) j]
  have hu : Continuous u := continuous_iff_continuousAt.mpr fun x => (GenX.hasDerivAt_tanh x).continuousAt
  have hs : Continuous s := continuous_const.sub (hu.pow 2)
  have hc : Continuous f := (continuous_const.mul hu).mul (hs.pow _)
  have hM (a : ℝ) : Continuous (M a) :=
    ((continuous_const.mul hs).sub (continuous_const.mul (hu.pow 2))).mul (hs.pow _)
  have hsq (x : ℝ) : 0 < s x := sub_pos.mpr (Real.tanh_sq_lt_one x)
  have hsle (x : ℝ) : s x ≤ 1 := sub_le_self _ (sq_nonneg _)
  have hpow (x : ℝ) : |s x ^ (j + 1)| ≤ 1 := by
    rw [abs_of_pos (pow_pos (hsq x) _)]
    exact pow_le_one₀ (hsq x).le (hsle x)
  have hf (x : ℝ) : |f x| ≤ 2 := by
    change |2 * u x * s x ^ (j + 1)| ≤ 2
    rw [abs_mul, abs_mul, abs_two]
    calc
      _ ≤ 2 * |u x| := mul_le_of_le_one_right (by positivity) (hpow x)
      _ ≤ 2 := mul_le_of_le_one_right (by norm_num) (Real.abs_tanh_lt_one x).le
  have hbd {a : ℝ} (ha : 0 ≤ a) (x : ℝ) : |M a x| ≤ 2 + 4 * a := by
    have hprod : 0 ≤ a * u x ^ 2 := mul_nonneg ha (sq_nonneg _)
    have hprod' := mul_le_of_le_one_right ha (GenX.tanh_sq_le_one x)
    change |(2 * s x - 4 * a * u x ^ 2) * s x ^ (j + 1)| ≤ _
    rw [abs_mul]
    refine (mul_le_of_le_one_right (abs_nonneg _) (hpow x)).trans (abs_le.mpr ⟨?_, ?_⟩)
    · nlinarith only [(hsq x).le, hprod', ha]
    · nlinarith only [hsle x, hprod, ha]
  have hInt {a : ℝ} (ha : 0 ≤ a) : Integrable (M a) (gaussianReal 0 v) :=
    (integrable_const (2 + 4 * a)).mono' (hM a).aestronglyMeasurable
      (ae_of_all _ fun x => by simpa only [Real.norm_eq_abs] using hbd ha x)
  have hd (x : ℝ) : HasDerivAt f (M n x) x := by
    have h := ((GenX.hasDerivAt_tanh x).const_mul 2).mul ((GenX.hasDerivAt_dtanh x).pow (j + 1))
    refine h.congr_deriv ?_
    change 2 * s x * s x ^ (j + 1) +
      (2 * u x) * (((j + 1 : ℕ) : ℝ) * s x ^ (j + 1 - 1) * -(2 * u x * s x)) = M n x
    simp only [M, n, Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel, pow_succ]
    ring
  have hstein := stein_gaussianReal v hd (C := 2 + 4 * n) (q := 0)
    (fun x => by simpa only [pow_zero, mul_one] using (hf x).trans (by linarith only [hn] : 2 ≤ 2 + 4 * n))
    (fun x => by simpa only [pow_zero, mul_one] using hbd (zero_le_one.trans hn) x)
  have hHd : Continuous (fun x : ℝ => x * f x) := continuous_id.mul hc
  have hHi : Integrable (fun x : ℝ => x * f x) (gaussianReal 0 v) := by
    refine Limits.integrable_of_growth hHd.measurable (C := 2) (p := 1) ?_ v
    intro x
    rw [abs_mul, pow_one]
    nlinarith only [mul_le_mul_of_nonneg_left (hf x) (abs_nonneg x)]
  have hxu (x : ℝ) (hx : x ≠ 0) : 0 < x * u x := by
    change 0 < x * Real.tanh x
    rw [Real.tanh_eq_sinh_div_cosh]
    rcases lt_or_gt_of_ne hx with h | h
    · exact mul_pos_of_neg_of_neg h (div_neg_of_neg_of_pos (Real.sinh_neg_iff.2 h) (Real.cosh_pos x))
    · exact mul_pos h (div_pos (Real.sinh_pos_iff.2 h) (Real.cosh_pos x))
  have hpositive (x : ℝ) (hx : x ≠ 0) : 0 < x * f x := by
    calc
      0 < (2 * (x * u x)) * s x ^ (j + 1) := mul_pos (mul_pos (by norm_num) (hxu x hx)) (pow_pos (hsq x) _)
      _ = x * f x := by
        dsimp only [f]
        ring
  have hop : IsOpen (Function.support (fun x : ℝ => x * f x)) := isOpen_ne_fun hHd continuous_const
  have hvol := hop.measure_pos volume (show (Function.support (fun x : ℝ => x * f x)).Nonempty
    from ⟨1, (hpositive 1 one_ne_zero).ne'⟩)
  have hleft : 0 < ∫ x, x * f x ∂gaussianReal 0 v := by
    have hnonneg (x : ℝ) : 0 ≤ x * f x := by
      by_cases hx : x = 0
      · simp [hx]
      · exact (hpositive x hx).le
    exact (integral_pos_iff_support_of_nonneg hnonneg hHi).2
      (pos_iff_ne_zero.mpr fun h => hvol.ne' (gaussianReal_absolutelyContinuous' 0 hv h))
  have hder : 0 < ∫ x, M n x ∂gaussianReal 0 v :=
    pos_of_mul_pos_right (hstein ▸ hleft) v.2
  have hle : ∀ x, M n x ≤ M 1 x := by
    intro x
    apply mul_le_mul_of_nonneg_right _ (pow_nonneg (hsq x).le _)
    have hp := mul_le_mul_of_nonneg_right hn (sq_nonneg (u x))
    nlinarith only [hp]
  simpa only [M, mul_one, Limits.gaussAvg] using
    hder.trans_le (integral_mono (hInt (zero_le_one.trans hn)) (hInt zero_le_one) hle)

/-- One-dimensional tanh tests in the nondegenerate diagonal Gaussian [MP:1038–1051]. -/
private theorem tanh_diagonal_tests (q : ℝ) (hq : 0 < q) :
    TestSigns (frozenTests Real.tanh q 1) := by
  let u := Real.tanh
  let s := fun x => 1 - u x ^ 2
  let A := fun x => (2 * s x - 4 * u x ^ 2) * s x
  have hv : q.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hq).ne'
  have hu : Continuous u := continuous_iff_continuousAt.mpr fun x => (GenX.hasDerivAt_tanh x).continuousAt
  have hs : Continuous s := continuous_const.sub (hu.pow 2)
  have hs₀ (x : ℝ) : 0 ≤ s x := sub_nonneg.mpr (GenX.tanh_sq_le_one x)
  have h₁ : deriv u = s := funext fun x => (GenX.hasDerivAt_tanh x).deriv
  have h₂ : iteratedDeriv 2 u = fun x => -(2 * u x * s x) := by
    change iteratedDeriv (1 + 1) u = _
    rw [iteratedDeriv_succ, iteratedDeriv_one, h₁]
    exact funext fun x => (GenX.hasDerivAt_dtanh x).deriv
  have hd (x : ℝ) : HasDerivAt (fun y => 2 * u y * s y) (A x) x := by
    refine (((GenX.hasDerivAt_tanh x).const_mul 2).mul (GenX.hasDerivAt_dtanh x)).congr_deriv ?_
    change 2 * s x * s x + 2 * u x * -(2 * u x * s x) = _
    dsimp only [A]
    ring
  have h₃ : iteratedDeriv 3 u = fun x => -A x := by
    change iteratedDeriv (2 + 1) u = _
    rw [iteratedDeriv_succ, h₂]
    exact funext fun x => (hd x).neg.deriv
  have hE : iteratedDeriv 2 (fun x => u x ^ 2) = A := by
    have hfirst : deriv (fun x => u x ^ 2) = fun x => 2 * u x * s x := by
      funext x
      simpa using ((GenX.hasDerivAt_tanh x).pow 2).deriv
    change iteratedDeriv (1 + 1) (fun x => u x ^ 2) = A
    rw [iteratedDeriv_succ, iteratedDeriv_one, hfirst]
    exact funext fun x => (hd x).deriv
  have hw (j : ℕ) : 0 < Limits.gaussAvg (fun x => A x * s x ^ j) q.toNNReal := by
    have hfun : (fun x => A x * s x ^ j) = fun x => (2 * s x - 4 * u x ^ 2) * s x ^ (j+1) := by
      funext x
      rw [pow_succ (s x) j]
      dsimp only [A]
      ring
    rw [hfun]
    exact tanh_weighted_curvature q.toNNReal hv j
  have hneg (j : ℕ) : Limits.gaussAvg (fun x => -A x * s x ^ j) q.toNNReal < 0 := by
    simpa only [Limits.gaussAvg, neg_mul, integral_neg, neg_lt_zero] using hw j
  change TestSigns (frozenTests u q 1)
  constructor
  · exact hq
  · have hm := ((hu.comp (continuous_const.mul continuous_id)).pow 2
        : Continuous (fun x : ℝ => u (Real.sqrt q * x) ^ 2)).measurable
    change 0 < ∫ z : Fin 2 → ℝ, u (Real.sqrt q * z 0) ^ 2 ∂stdPi 2
    rw [integral_stdPi_coord (0 : Fin 2) hm]
    have he := Limits.gaussAvg_eq_std (fun x => u x ^ 2) (hu.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at he
    rw [← he]
    exact Limits.gaussAvg_sq_pos hu (C := 1) (p := 0)
      (fun x => by simpa using (show |u x| ≤ 1 + 1 from (Real.abs_tanh_lt_one x).le.trans (by norm_num)))
      GenX.tanh_ne_zero_somewhere hv
  · change 0 < Limits.gaussAvg (fun x => deriv u x ^ 2) q.toNNReal
    rw [h₁]
    exact Limits.gaussAvg_sq_pos hs (C := 1) (p := 0)
      (fun x => by simpa using (show |s x| ≤ 1 + 1 from (GenX.abs_dtanh_le_one x).trans (by norm_num)))
      GenX.dtanh_ne_zero_somewhere hv
  · change 0 ≤ Limits.gaussAvg (iteratedDeriv 2 (fun x => u x ^ 2)) q.toNNReal / 2
    rw [hE]
    exact div_nonneg (by simpa only [pow_zero, mul_one] using (hw 0).le) (by norm_num)
  · simpa only [frozenTests, hE, h₁] using hw 2
  · change Limits.gaussAvg (fun x => u x * iteratedDeriv 2 u x) q.toNNReal / 2 ≤ 0
    rw [h₂]
    apply div_nonpos_of_nonpos_of_nonneg _ (by norm_num)
    exact integral_nonpos fun x => by nlinarith only [mul_nonneg (sq_nonneg (u x)) (hs₀ x)]
  · simp only [frozenTests, h₂, h₁]
    apply integral_nonpos
    intro x
    exact mul_nonpos_of_nonpos_of_nonneg
      (by nlinarith only [mul_nonneg (sq_nonneg (u x)) (hs₀ x)]) (sq_nonneg _)
  · simp only [frozenTests, h₁, h₃, one_mul]
    apply div_nonpos_of_nonpos_of_nonneg _ (by norm_num)
    simpa only [pow_one, mul_comm] using (hneg 1).le
  · simpa only [frozenTests, h₁, h₃, one_mul] using hneg 3
  · exact mul_nonneg zero_le_one (integral_nonneg fun _ => sq_nonneg _)
  · exact zero_le_one

/-- Squaring the unit-scale smoothing density leaves a Gaussian of variance one quarter. -/
private def geluLimitTests (v : ℝ) : GaussianTest → ℝ :=
  let C := 1 / (Real.pi * Real.sqrt (4 * v))
  let J := Limits.gaussAvg (fun y => Ops.normCdf (Real.sqrt 2 * y) ^ 2) (1 / 4)
  fun
  | .variance => v
  | .nextVariance => v / 2
  | .slope | .energyVar => 1 / 2
  | .energyNoise => 1
  | .overlapVar | .overlapNoise | .weight => 0
  | .slopeVar => -C / 2
  | .slopeNoise => -3 * C * J
  | .slopeCross => C

open private geluSlope geluDensity hasDerivAt_sigmaGelu iteratedDeriv_two_sigmaGelu
  iteratedDeriv_two_sigmaGelu_sq geluSlope_pow_limit gaussian_ae_ne_zero tendsto_gaussAvg_geluSlope_pow
  from TensorEngine.Proofs.TP4Class.Analytic.Activation

/-- The effective smoothing at positive limiting input variance tends to zero from the right. -/
private theorem gelu_relative_scale (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) :
    Tendsto (fun σ => σ / Real.sqrt (q σ)) (𝓝[>] 0) (𝓝[>] 0) := by
  have hσ : Tendsto (fun σ : ℝ => σ) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · simpa only [zero_div] using hσ.div hq.sqrt (Real.sqrt_pos.mpr hv).ne'
  · filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0),
      hq.eventually_const_lt hv] with σ hσ' hq'
    exact div_pos hσ' (Real.sqrt_pos.mpr hq')

/-- A scale-invariant integrand sees the moving variance only through the smoothing scale σ/√q. -/
private theorem gelu_mean_rescale (q : ℝ → ℝ) {v b : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) (F : ℝ → ℝ → ℝ)
    (hm : ∀ σ, 0 < σ → Measurable (F σ))
    (hscale : ∀ σ a, 0 < σ → 0 < a → ∀ x, F σ (a * x) = F (σ / a) x)
    (hlim : Tendsto (fun σ => Limits.gaussAvg (F σ) 1) (𝓝[>] 0) (𝓝 b)) :
    Tendsto (fun σ => Limits.gaussAvg (F σ) (q σ).toNNReal) (𝓝[>] 0) (𝓝 b) := by
  refine (hlim.comp (gelu_relative_scale q hv hq)).congr' ?_
  filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0),
    hq.eventually_const_lt hv] with σ hσ' hq'
  change Limits.gaussAvg (F (σ / Real.sqrt (q σ))) 1 = Limits.gaussAvg (F σ) (q σ).toNNReal
  rw [Limits.gaussAvg_eq_std (F σ) (hm σ hσ') (q σ).toNNReal, Real.coe_sqrt, Real.coe_toNNReal _ hq'.le]
  exact integral_congr_ae (ae_of_all _ fun x => (hscale σ _ hσ' (Real.sqrt_pos.mpr hq') x).symm)

/-- Rescaling the Gaussian argument preserves the slope and the product of activation and density. -/
private theorem gelu_scale_tests {σ a : ℝ} (hσ : 0 < σ) (ha : 0 < a) (x : ℝ) :
    geluSlope σ (a * x) = geluSlope (σ/a) x ∧
    sigmaGelu σ (a * x) = a * sigmaGelu (σ/a) x ∧
    sigmaGelu σ (a * x) * geluDensity σ (a * x) = sigmaGelu (σ/a) x * geluDensity (σ/a) x := by
  have harg : Real.sqrt 2 * (a * x) / σ = Real.sqrt 2 * x / (σ / a) := by
    field_simp [hσ.ne', ha.ne'] <;> ring
  have hy : a * x / σ = x / (σ / a) := by field_simp [hσ.ne', ha.ne'] <;> ring
  refine ⟨congrArg Ops.normCdf harg, ?_, ?_⟩
  all_goals simp only [sigmaGelu, geluDensity, harg, hy]
  all_goals field_simp [hσ.ne', ha.ne', (Real.sqrt_pos.mpr Real.pi_pos).ne'] <;> ring

/-- Standardization transfers the fixed-variance Gaussian limits of the energy and overlap tests. -/
private theorem gelu_scale_free_limits (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) (t : GaussianTest)
    (ht : t ∈ ({.slope, .energyVar, .energyNoise, .overlapVar, .overlapNoise} : Set GaussianTest)) :
    Tendsto (fun σ => frozenTests (sigmaGelu σ) (q σ) σ t) (𝓝[>] 0) (𝓝 (geluLimitTests v t)) := by
  let S := fun σ => deriv (sigmaGelu σ)
  let E := fun σ => iteratedDeriv 2 (fun x => sigmaGelu σ x ^ 2)
  let X := fun σ x => sigmaGelu σ x * iteratedDeriv 2 (sigmaGelu σ) x
  have hs {σ : ℝ} (hσ : 0 < σ) : S σ = geluSlope σ :=
    funext fun x => (hasDerivAt_sigmaGelu hσ x).deriv
  have scale (σ a : ℝ) (hσ : 0 < σ) (ha : 0 < a) (x : ℝ) :
      S σ (a*x) = S (σ/a) x ∧ E σ (a*x) = E (σ/a) x ∧ X σ (a*x) = X (σ/a) x := by
    have hr := div_pos hσ ha
    obtain ⟨h₁, _, h₂⟩ := gelu_scale_tests hσ ha x
    simp only [hs hσ, hs hr, E, X, iteratedDeriv_two_sigmaGelu_sq hσ, iteratedDeriv_two_sigmaGelu_sq hr,
      iteratedDeriv_two_sigmaGelu hσ, iteratedDeriv_two_sigmaGelu hr, h₁, h₂, eq_self, and_self]
  have mS (σ : ℝ) : Measurable (S σ) := measurable_deriv _
  have mE (σ : ℝ) : Measurable (E σ) := by
    change Measurable (iteratedDeriv (1 + 1) (fun x => sigmaGelu σ x ^ 2))
    rw [iteratedDeriv_succ]
    exact measurable_deriv _
  have mX (σ : ℝ) (hσ : 0 < σ) : Measurable (X σ) := by
    have hm : Continuous (sigmaGelu σ) :=
      continuous_iff_continuousAt.mpr fun x => (hasDerivAt_sigmaGelu hσ x).continuousAt
    apply hm.measurable.mul
    change Measurable (iteratedDeriv (1 + 1) (sigmaGelu σ))
    rw [iteratedDeriv_succ]
    exact measurable_deriv _
  obtain ⟨hE, hES, hXS, hX, _, _⟩ := gelu_square_limits 1 zero_lt_one
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ht
  rcases ht with rfl | rfl | rfl | rfl | rfl
  · have hfix : Tendsto (fun σ => Limits.gaussAvg (fun x => S σ x ^ 2) 1) (𝓝[>] 0) (𝓝 (1/2)) := by
      refine (tendsto_gaussAvg_geluSlope_pow 1 zero_lt_one (k := 2) (by norm_num)).congr' ?_
      filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ hσ
      rw [hs hσ]
    exact gelu_mean_rescale q hv hq _ (fun σ _ => (mS σ).pow_const 2)
      (fun σ a hσ ha x => congrArg (· ^ 2) (scale σ a hσ ha x).1) hfix
  · exact (gelu_mean_rescale q hv hq E (fun σ _ => mE σ)
      (fun σ a hσ ha x => (scale σ a hσ ha x).2.1) hE).div_const 2
  · exact gelu_mean_rescale q hv hq (fun σ x => E σ x * S σ x ^ 2)
      (fun σ _ => (mE σ).mul ((mS σ).pow_const 2))
      (fun σ a hσ ha x => by rw [(scale σ a hσ ha x).2.1, (scale σ a hσ ha x).1]) hES
  · have h := (gelu_mean_rescale q hv hq X mX (fun σ a hσ ha x => (scale σ a hσ ha x).2.2) hX).div_const 2
    simpa only [zero_div] using h
  · exact gelu_mean_rescale q hv hq (fun σ x => X σ x * S σ x ^ 2)
      (fun σ hσ => (mX σ hσ).mul ((mS σ).pow_const 2))
      (fun σ a hσ ha x => by rw [(scale σ a hσ ha x).2.2, (scale σ a hσ ha x).1]) hXS

/-- Dominated convergence on the initialization draw gives the ReLU second moment. -/
private theorem gelu_unit_variance :
    Tendsto (fun σ => Limits.gaussAvg (fun x => sigmaGelu σ x ^ 2) 1) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  let den := 2 * Real.sqrt Real.pi
  let R := fun σ x : ℝ => σ * Real.exp (-(x/σ)^2) / den
  have hd : 0 < den := by
    dsimp only [den]
    positivity
  have hσ : Tendsto (fun σ : ℝ => σ) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have hp : ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ := eventually_mem_nhdsWithin
  have hr {σ : ℝ} (h : 0 < σ) (x : ℝ) : 0 ≤ R σ x ∧ R σ x ≤ σ / den := by
    have he : Real.exp (-(x/σ)^2) ≤ 1 := by
      simpa only [Real.exp_zero] using Real.exp_le_exp.mpr (neg_nonpos.mpr (sq_nonneg (x/σ)))
    exact ⟨div_nonneg (mul_nonneg h.le (Real.exp_pos _).le) hd.le,
      div_le_div_of_nonneg_right (mul_le_of_le_one_right h.le he) hd.le⟩
  have hR (x : ℝ) : Tendsto (fun σ => R σ x) (𝓝[>] 0) (𝓝 0) := by
    apply squeeze_zero' (hp.mono fun σ h => (hr h x).1) (hp.mono fun σ h => (hr h x).2)
    simpa only [zero_div] using hσ.div_const den
  have hpt : ∀ᵐ x ∂gaussianReal 0 1, Tendsto (fun σ => sigmaGelu σ x ^ 2) (𝓝[>] 0) (𝓝 (Ops.relu x ^ 2)) := by
    filter_upwards [gaussian_ae_ne_zero 1 zero_lt_one] with x hx
    have hS : Tendsto (fun σ => geluSlope σ x) (𝓝[>] 0) (𝓝 (Ops.reluVjp 1 x ^ 2)) := by
      simpa only [pow_one] using geluSlope_pow_limit hx (k := 1) one_ne_zero
    have he : x * Ops.reluVjp 1 x ^ 2 = Ops.relu x := by
      rw [ActLower.reluVjp_one_sq]
      by_cases h : 0 < x
      · simp [Ops.relu_real, h, max_eq_right h.le, max_eq_left h.le]
      · simp [Ops.relu_real, h, max_eq_left (le_of_not_gt h), max_eq_right (le_of_not_gt h)]
    change Tendsto (fun σ => (x * geluSlope σ x + R σ x) ^ 2) _ _
    simpa only [add_zero, he] using ((hS.const_mul x).add (hR x)).pow 2
  have hbound : ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ᵐ x ∂gaussianReal 0 1,
      ‖sigmaGelu σ x ^ 2‖ ≤ (1 + |x|)^2 := by
    filter_upwards [hp, hσ.eventually_lt_const hd] with σ hpos hle
    apply ae_of_all
    intro x
    have h₁ : |x * geluSlope σ x| ≤ |x| := by
      have hF : 0 ≤ geluSlope σ x := Gelu.normCdf_nonneg _
      rw [abs_mul, abs_of_nonneg hF]
      exact mul_le_of_le_one_right (abs_nonneg _) (Gelu.normCdf_le_one _)
    have h₂ : |R σ x| ≤ 1 := by
      rw [abs_of_nonneg (hr hpos x).1]
      exact (hr hpos x).2.trans ((div_le_one hd).mpr hle.le)
    have hb : |sigmaGelu σ x| ≤ 1 + |x| :=
      (abs_add_le (x * geluSlope σ x) (R σ x)).trans ((add_le_add h₁ h₂).trans_eq (add_comm _ _))
    simpa only [Real.norm_eq_abs, abs_pow] using pow_le_pow_left₀ (abs_nonneg _) hb 2
  have h := tendsto_integral_filter_of_dominated_convergence (μ := gaussianReal 0 1)
    (F := fun σ x => sigmaGelu σ x ^ 2) (f := fun x => Ops.relu x ^ 2) (fun x => (1 + |x|)^2)
    (hp.mono fun σ h => ((continuous_iff_continuousAt.mpr fun x =>
      (hasDerivAt_sigmaGelu h x).continuousAt).pow 2).aestronglyMeasurable) hbound
    (Limits.integrable_one_add_abs_pow 2 1) hpt
  simpa only [Limits.gaussAvg, gaussian_relu_sq, NNReal.coe_one, one_mul] using h

/-- The next Gaussian variance scales quadratically with the current standard deviation. -/
private theorem gelu_next_variance (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) :
    Tendsto (fun σ => frozenTests (sigmaGelu σ) (q σ) σ .nextVariance) (𝓝[>] 0) (𝓝 (v/2)) := by
  let a := fun σ => Real.sqrt (q σ)
  have hρ := gelu_relative_scale q hv hq
  have hlim := hq.mul (gelu_unit_variance.comp hρ)
  rw [show v * (1/2) = v/2 by ring] at hlim
  refine hlim.congr' ?_
  filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0),
    hq.eventually_const_lt hv] with σ hσ' hq'
  have hc : Continuous (sigmaGelu σ) := continuous_iff_continuousAt.mpr fun x =>
    (hasDerivAt_sigmaGelu hσ' x).continuousAt
  have hm := ((hc.comp (continuous_const.mul continuous_id)).pow 2 :
    Continuous (fun x : ℝ => sigmaGelu σ (a σ * x) ^ 2)).measurable
  change q σ * (∫ x, sigmaGelu (σ / a σ) x ^ 2 ∂gaussianReal 0 1) =
    ∫ z : Fin 2 → ℝ, sigmaGelu σ (a σ * z 0) ^ 2 ∂stdPi 2
  rw [integral_stdPi_coord (0 : Fin 2) hm, ← integral_const_mul]
  apply integral_congr_ae
  apply ae_of_all
  intro x
  rw [(gelu_scale_tests hσ' (Real.sqrt_pos.mpr hq') x).2.1, mul_pow, Real.sq_sqrt hq'.le]

/-- Weighted third-derivative integrals in the shrinking smoothing region [MP:978–990]. -/
private theorem gelu_boundary_limits (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) (t : GaussianTest)
    (ht : t = .slopeVar ∨ t = .slopeNoise) :
    Tendsto (fun σ => frozenTests (sigmaGelu σ) (q σ) σ t) (𝓝[>] 0) (𝓝 (geluLimitTests v t)) := by
  -- In σ E[φ'''(φ')^j], substituting x=σy leaves φ₁''' (φ₁')^j times the density at σy.
  -- Dominate by const * |y| exp(-y²), then integrate by parts in y for j=1,3.
  -- The remaining (φ₁'')² is the density of N(0,1/4) divided by √(2π).
  sorry

/-- The exact density-square formula remains bounded after multiplying by the smoothing scale. -/
private theorem gelu_diagonal_tests (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) :
    ∃ c, TestSigns c ∧ Tendsto (fun σ => frozenTests (sigmaGelu σ) (q σ) σ) (𝓝[>] 0) (𝓝 c) := by
  let C := 1 / (Real.pi * Real.sqrt (4 * v))
  have hC : 0 < C := by
    dsimp only [C]
    positivity
  have hJ : 0 < Limits.gaussAvg (fun y => Ops.normCdf (Real.sqrt 2 * y) ^ 2) (1 / 4) := by
    apply Limits.gaussAvg_sq_pos (Gelu.continuous_normCdf.comp (continuous_const.mul continuous_id))
      (C := 1) (p := 0)
    · intro x
      rw [abs_of_nonneg (Gelu.normCdf_nonneg _), pow_zero, one_mul]
      exact (Gelu.normCdf_le_one _).trans (by norm_num)
    · exact ⟨0, (Gelu.normCdf_pos _).ne'⟩
    · norm_num
  refine ⟨geluLimitTests v, ?_, tendsto_pi_nhds.mpr fun t => ?_⟩
  · exact ⟨hv, half_pos hv, by norm_num [geluLimitTests], by norm_num [geluLimitTests],
      zero_lt_one, le_rfl, le_rfl, div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hC.le) (by norm_num),
      mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (by norm_num) hC) hJ, hC.le, le_rfl⟩
  · have hσ : Tendsto (fun σ : ℝ => σ) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
    cases t
    case variance => exact hq
    case weight => exact hσ
    case slopeCross =>
      have hs : Tendsto (fun σ => σ ^ 2 + 4 * q σ) (𝓝[>] 0) (𝓝 (4 * v)) := by
        simpa only [zero_pow (by norm_num : (2 : ℕ) ≠ 0), zero_add] using (hσ.pow 2).add (hq.const_mul 4)
      have hd : Tendsto (fun σ => 1 / (Real.pi * Real.sqrt (σ ^ 2 + 4 * q σ))) (𝓝[>] 0) (𝓝 C) :=
        tendsto_const_nhds.div (hs.sqrt.const_mul Real.pi)
          (mul_pos Real.pi_pos (Real.sqrt_pos.mpr (by positivity))).ne'
      refine hd.congr' ?_
      filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0),
        hq.eventually_const_lt hv] with σ hσ' hq'
      have hpos : 0 < σ := hσ'
      have hx := (gelu_square_limits (q σ).toNNReal (Real.toNNReal_pos.mpr hq')).2.2.2.2.2 σ hpos
      change 1 / _ = σ * Limits.gaussAvg _ (q σ).toNNReal
      rw [hx, Real.coe_toNNReal _ hq'.le]
      field_simp [Real.pi_pos.ne', hpos.ne', (Real.sqrt_pos.mpr
        (show 0 < σ ^ 2 + 4 * q σ by positivity)).ne'] <;> ring
    case nextVariance => exact gelu_next_variance q hv hq
    case slopeVar => exact gelu_boundary_limits q hv hq _ (by simp)
    case slopeNoise => exact gelu_boundary_limits q hv hq _ (by simp)
    all_goals exact gelu_scale_free_limits q hv hq _ (by simp)

/-- The two-dimensional Gram on the diagonal is a single Gaussian second moment. -/
private theorem diagonal_feature_succ (φ : ℝ → ℝ) (ξ : Input d) (j : ℕ)
    (hq : 0 < featureCov φ j ξ ξ) :
    featureCov φ (j + 1) ξ ξ =
      ∫ z : Fin 2 → ℝ, φ (Real.sqrt (featureCov φ j ξ ξ) * z 0) ^ 2 ∂stdPi 2 := by
  let q := featureCov φ j ξ ξ
  have hb : q / Real.sqrt q = Real.sqrt q := by
    apply (div_eq_iff (Real.sqrt_pos.mpr hq).ne').2
    rw [← pow_two, Real.sq_sqrt hq.le]
  change (∫ z : Fin 2 → ℝ, φ (Real.sqrt q * z 0) *
    φ (q / Real.sqrt q * z 0 + Real.sqrt (q - (q / Real.sqrt q) ^ 2) * z 1) ∂stdPi 2) = _
  simp only [hb, Real.sq_sqrt hq.le, sub_self, Real.sqrt_zero, zero_mul, add_zero, ← pow_two]

/-- Positive and zero limiting variances are distinguished before taking the next Gaussian mean. -/
private theorem gelu_test_table (ξ : Input d) (hq : 0 < Training.gram ξ ξ) :
    ∃ a : TestTable k, (∀ l, TestSigns (a l)) ∧
      Tendsto (fun σ => layerTests (k := k) (sigmaGelu σ) ξ σ) (𝓝[>] 0) (𝓝 a) := by
  have hvar (j : ℕ) : ∃ v : ℝ, 0 < v ∧
      Tendsto (fun σ => featureCov (sigmaGelu σ) j ξ ξ) (𝓝[>] 0) (𝓝 v) := by
    induction j with
    | zero => exact ⟨_, hq, tendsto_const_nhds⟩
    | succ j ih =>
      obtain ⟨v, hv, hlim⟩ := ih
      obtain ⟨c, hc, htests⟩ := gelu_diagonal_tests _ hv hlim
      refine ⟨_, hc.nextVariance, ((tendsto_pi_nhds.mp htests) .nextVariance).congr' ?_⟩
      filter_upwards [hlim.eventually_const_lt hv] with σ hσ
      exact (diagonal_feature_succ (sigmaGelu σ) ξ j hσ).symm
  have hrow (l : Layer k) : ∃ c, TestSigns c ∧
      Tendsto (fun σ => layerTests (sigmaGelu σ) ξ σ l) (𝓝[>] 0) (𝓝 c) := by
    obtain ⟨v, hv, hlim⟩ := hvar l.val
    exact gelu_diagonal_tests _ hv hlim
  choose a ha ht using hrow
  exact ⟨a, ha, tendsto_pi_nhds.mpr ht⟩

/-- A live block is detected even when a later block's own update vanishes. -/
private abbrev LivePrefix (p : AbcParam (k + 1)) (l : Layer k) :=
  ∃ i, i ≤ l ∧ p.layerR i = 0

private structure VariationSigns (v : Variation → ℝ) (live : Prop) : Prop where
  oldValue : v .oldValue ≤ 0
  oldSecond : 0 ≤ v .oldSecond
  post : 0 ≤ v .post
  overlap : v .overlap ≤ 0
  strict : live → v .oldValue < 0 ∧ 0 < v .pre ∧ 0 < v .post ∧ 0 < v .oldSecond

/-- At a live prefix, β < 0 makes the weighted slope curvature contribute strictly to the old readout. -/
private theorem advance_signs (p : AbcParam (k + 1)) (a : TestTable k)
    (ha : ∀ j, TestSigns (a j)) (l : Layer k) {v : Variation → ℝ} {P Q : Prop}
    (hs : VariationSigns v P) (hgate : Q → p.layerR l = 0 ∨ P) :
    VariationSigns (advanceVariation p a l v) Q := by
  let c := a l
  have hc : TestSigns c := ha l
  let b := (if p.layerR l = 0 then -c .variance else 0) + v .oldValue
  let b₂ := (if p.layerR l = 0 then -(c .weight * v .overlap) else 0) + v .oldSecond
  let B := ∏ j : Layer k, if l < j then a j .slope else 1
  have hB : 0 < B := Finset.prod_pos fun j _ => by
    by_cases h : l < j
    · simpa only [if_pos h] using (ha j).slope
    · simp only [if_neg h, zero_lt_one]
  have hb : b ≤ 0 := by
    by_cases h : p.layerR l = 0
    · simpa only [b, if_pos h] using add_nonpos (neg_nonpos.mpr hc.variance.le) hs.oldValue
    · simpa only [b, if_neg h, zero_add] using hs.oldValue
  have hb₂ : 0 ≤ b₂ := by
    by_cases h : p.layerR l = 0
    · simpa only [b₂, if_pos h] using add_nonneg
        (neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos hc.weight hs.overlap)) hs.oldSecond
    · simpa only [b₂, if_neg h, zero_add] using hs.oldSecond
  let D := b ^ 2 * B
  have hD : 0 ≤ D := mul_nonneg (sq_nonneg _) hB.le
  let s₂ := c .slopeNoise * D + c .slopeVar * v .post + c .slopeCross * v .overlap
  have hprop := mul_nonpos_of_nonpos_of_nonneg hc.slopeVar hs.post
  have hcross := mul_nonpos_of_nonneg_of_nonpos hc.slopeCross hs.overlap
  have hs₂ : s₂ ≤ 0 := add_nonpos (add_nonpos
    (mul_nonpos_of_nonpos_of_nonneg hc.slopeNoise.le hD) hprop) hcross
  refine ⟨mul_nonpos_of_nonpos_of_nonneg hb hc.slope.le,
    add_nonneg (mul_nonneg hb₂ hc.slope.le) (mul_nonneg_of_nonpos_of_nonpos hb hs₂),
    add_nonneg (mul_nonneg hc.energyVar hs.post) (mul_nonneg hc.energyNoise.le hD),
    add_nonpos (add_nonpos (mul_nonpos_of_nonpos_of_nonneg hc.overlapVar hs.post)
      (mul_nonpos_of_nonpos_of_nonneg hc.overlapNoise hD))
      (mul_nonpos_of_nonneg_of_nonpos hc.slope.le hs.overlap), ?_⟩
  intro hQ
  have hb' : b < 0 := by
    by_cases h : p.layerR l = 0
    · simpa only [b, if_pos h] using add_neg_of_neg_of_nonpos (neg_neg_of_pos hc.variance) hs.oldValue
    · simpa only [b, if_neg h, zero_add] using (hs.strict ((hgate hQ).resolve_left h)).1
  have hD' : 0 < D := mul_pos (sq_pos_of_ne_zero hb'.ne) hB
  have hs₂' : s₂ < 0 := add_neg_of_neg_of_nonpos
    (add_neg_of_neg_of_nonpos (mul_neg_of_neg_of_pos hc.slopeNoise hD') hprop) hcross
  exact ⟨mul_neg_of_neg_of_pos hb' hc.slope,
    add_pos_of_nonneg_of_pos hs.post (mul_pos (mul_pos (by norm_num) hD') hc.slope),
    add_pos_of_nonneg_of_pos (mul_nonneg hc.energyVar hs.post) (mul_pos hc.energyNoise hD'),
    add_pos_of_nonneg_of_pos (mul_nonneg hb₂ hc.slope.le) (mul_pos_of_neg_of_neg hb' hs₂')⟩

/-- The signed recurrence propagates strictness from any earlier zero rate. -/
private theorem variation_signs (p : AbcParam (k + 1)) (a : TestTable k)
    (ha : ∀ j, TestSigns (a j)) (l : Layer k) :
    VariationSigns (firstVariation p a l) (LivePrefix p l) := by
  induction l using Fin.induction with
  | zero =>
    have hbase : VariationSigns (fun _ => 0) False :=
      ⟨le_rfl, le_rfl, le_rfl, le_rfl, False.elim⟩
    simp only [firstVariation, Fin.induction_zero]
    apply advance_signs p a ha 0 hbase
    rintro ⟨i, hi, hr⟩
    have he : i = 0 := le_antisymm hi (Fin.zero_le i)
    exact Or.inl (he ▸ hr)
  | succ j ih =>
    simp only [firstVariation, Fin.induction_succ]
    apply advance_signs p a ha j.succ ih
    rintro ⟨i, hi, hr⟩
    by_cases he : i = j.succ
    · exact Or.inl (he ▸ hr)
    · have hlt : i < j.succ := lt_of_le_of_ne hi he
      exact Or.inr ⟨i, Nat.le_of_lt_succ (show i.val < j.val + 1 from hlt), hr⟩

/-- All layer operations on the frozen coefficients are polynomial. -/
private theorem continuous_variation (p : AbcParam (k + 1)) (l : Layer k) :
    Continuous (fun a : TestTable k => firstVariation p a l) := by
  have step (j : Layer k) (v : TestTable k → Variation → ℝ) (hv : Continuous v) :
      Continuous (fun a => advanceVariation p a j (v a)) := by
    have hB : Continuous (fun a : TestTable k => ∏ i : Layer k, if j < i then a i .slope else 1) := by
      apply continuous_finsetProd
      intro i _
      by_cases h : j < i
      · simp only [if_pos h]
        fun_prop
      · simp only [if_neg h]
        exact continuous_const
    apply continuous_pi
    intro s
    cases s <;> by_cases h : p.layerR j = 0 <;> simp only [advanceVariation, h, eq_self, if_true, if_false]
      <;> fun_prop
  induction l using Fin.induction with
  | zero =>
    simpa only [firstVariation, Fin.induction_zero] using step 0 (fun _ _ => 0) continuous_const
  | succ j ih =>
    simpa only [firstVariation, Fin.induction_succ] using step j.succ _ ih

/-- Strict inequalities persist from the normalized coefficients to positive smoothing scales. -/
private theorem paper_variation (p : AbcParam (k + 1)) (ξ : Input d) (hq : 0 < Training.gram ξ ξ)
    (l : Layer k) (hl : LivePrefix p l) :
    ∀ᶠ φ in paperActivations, ∃ w : ℝ, PaperMap φ ∧
      let v := firstVariation p (layerTests φ ξ w) l
      0 < v .pre ∧ 0 < v .post ∧ 0 < v .oldSecond ∧ w * v .overlap < v .oldSecond := by
  let good := fun a : TestTable k =>
    let v := firstVariation p a l
    0 < v .pre ∧ 0 < v .post ∧ 0 < v .oldSecond ∧ a l .weight * v .overlap < v .oldSecond
  have good_of_signs {a : TestTable k} (ha : ∀ j, TestSigns (a j)) : good a := by
    have hv := variation_signs p a ha l
    obtain ⟨_, hpre, hpost, hold⟩ := hv.strict hl
    exact ⟨hpre, hpost, hold,
      (mul_nonpos_of_nonneg_of_nonpos (ha l).weight hv.overlap).trans_lt hold⟩
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  constructor
  · refine ⟨1, Or.inl rfl, good_of_signs ?_⟩
    intro j
    apply tanh_diagonal_tests
    induction j using Fin.induction with
    | zero => exact hq
    | succ j _ =>
      exact (first_moment_jet (model p d Real.tanh) (Or.inl rfl) ξ hq 1 j.castSucc).variance_pos
  · change ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∃ w : ℝ, PaperMap (sigmaGelu σ) ∧ _
    obtain ⟨a, ha, ht⟩ := gelu_test_table (k := k) ξ hq
    have cv (s : Variation) : Continuous (fun a => firstVariation p a l s) :=
      (continuous_apply s).comp (continuous_variation p l)
    have cw : Continuous (fun a : TestTable k => a l .weight) := by fun_prop
    have hopen : IsOpen {a | good a} :=
      (isOpen_lt continuous_const (cv .pre)).inter
        ((isOpen_lt continuous_const (cv .post)).inter
          ((isOpen_lt continuous_const (cv .oldSecond)).inter
            (isOpen_lt (cw.mul (cv .overlap)) (cv .oldSecond))))
    have hg : ∀ᶠ σ in 𝓝[>] (0 : ℝ), good (layerTests (sigmaGelu σ) ξ σ) :=
      ht.eventually (hopen.mem_nhds (good_of_signs ha))
    filter_upwards [hg, eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ h hσ
    exact ⟨σ, Or.inr ⟨σ, hσ, rfl⟩, h⟩

/-- The all-ones probe has unit input variance at every positive input dimension. -/
private theorem unit_probe_gram (d : ℕ) [NeZero d] : 0 < Training.gram (1 : Input d) 1 := by
  change 0 < (∑ _i : Fin d, (1 : ℝ) * 1) / (d : ℝ)
  simp [NeZero.ne d]

/-- A positive second variation of the executed limit energy [MP:918–969, 992–1002, 1053–1062]. -/
theorem first_energy_curvature (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∃ ξ : Input d, ξ ≠ 0 ∧ ∀ kind,
      let F := fun η => energy kind (firstMoments (model p d φ) ξ η l)
      ContDiffAt ℝ 2 F 0 ∧ 0 < iteratedDeriv 2 F 0 := by
  obtain ⟨i, hi, he⟩ := Finset.exists_mem_eq_inf'
    (show (Finset.univ.filter (· ≤ l)).Nonempty from ⟨l, by simp⟩) p.layerR
  have live : LivePrefix p l := ⟨i, (Finset.mem_filter.mp hi).2, he.symm.trans hl⟩
  filter_upwards [paper_variation p (1 : Input d) (unit_probe_gram d) l live] with φ h
  obtain ⟨w, hφ, hpre, hpost, _⟩ := h
  have J := first_moment_jet (model p d φ) hφ (1 : Input d) (unit_probe_gram d) w l
  refine ⟨1, one_ne_zero, ?_⟩
  intro kind
  cases kind with
  | pre =>
    exact ⟨(J.regular FirstMoments.energyH (by simp)).of_le (by norm_num), J.pre.symm ▸ hpre⟩
  | post =>
    exact ⟨(J.regular FirstMoments.energyX (by simp)).of_le (by norm_num), J.post.symm ▸ hpost⟩

/-- Only the first derivative of the learning-rate prefactor survives Leibniz's formula at zero. -/
private theorem cubic_rate_mul {g : ℝ → ℝ} (hg : ContDiffAt ℝ 3 g 0) :
    iteratedDeriv 3 (fun η => η * g η) 0 = 3 * iteratedDeriv 2 g 0 := by
  change iteratedDeriv 3 (id * g) 0 = _
  rw [iteratedDeriv_mul (contDiffAt_id : ContDiffAt ℝ 3 id (0 : ℝ)) hg]
  norm_num [Finset.sum_range_succ, iteratedDeriv_id, Nat.choose]

/-- The cubic coefficient includes the product-rule factor three [MP:1019, 1073]. -/
theorem first_logit_cubic (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight) (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∃ ξ : Input d, ξ ≠ 0 ∧
      ContDiffAt ℝ 3 (firstLogit (model p d φ) ξ) 0 ∧ iteratedDeriv 3 (firstLogit (model p d φ) ξ) 0 ≠ 0 := by
  obtain ⟨i, _, he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
  have live : LivePrefix p (Fin.last k) := ⟨i, Fin.le_last i, he.symm.trans hr⟩
  have hinit : p.initCost (Fin.last _) = 1 := by
    rcases hf with hi | hu
    · simpa [AbcParam.ReadoutMaxInit, hr] using hi
    · have hlo := hp.2.2.2
      change p.stepCost (Fin.last _) = 1 at hu
      rw [hr, add_zero] at hlo
      exact le_antisymm (hn.trans_eq hu) hlo
  filter_upwards [paper_variation p (1 : Input d) (unit_probe_gram d) (Fin.last k) live] with φ h
  obtain ⟨w, hφ, _, _, hold, hgap⟩ := h
  let N := model p d φ
  let v := fun η => firstMoments N (1 : Input d) η (Fin.last k)
  let old := fun η => oldReadout (v η)
  let cross := fun η => (v η).overlap
  have J := first_moment_jet N hφ (1 : Input d) (unit_probe_gram d) w (Fin.last k)
  have hO : ContDiffAt ℝ 3 old 0 := J.regular oldReadout (by simp)
  have hC : ContDiffAt ℝ 3 cross 0 := J.regular FirstMoments.overlap (by simp)
  refine ⟨1, one_ne_zero, ?_⟩
  by_cases hu : p.stepCost (Fin.last _) = 1
  · have hfun : firstLogit N 1 = fun η => η * (old - cross) η := by
      funext η
      simp only [firstLogit, N, model, if_pos hinit, if_pos hu, old, cross, oldReadout, v, Pi.sub_apply]
    rw [hfun]
    refine ⟨contDiffAt_id.mul (hO.sub hC), ?_⟩
    have hO₂ : ContDiffAt ℝ 2 old 0 := hO.of_le (by norm_num)
    have hC₂ : ContDiffAt ℝ 2 cross 0 := hC.of_le (by norm_num)
    rw [cubic_rate_mul (hO.sub hC), iteratedDeriv_sub hO₂ hC₂]
    apply mul_ne_zero (by norm_num)
    apply sub_ne_zero.mpr
    intro heq
    have hw : w * iteratedDeriv 2 cross 0 < w * iteratedDeriv 2 old 0 := by
      rw [show iteratedDeriv 2 cross 0 = _ from J.overlap,
        show w * iteratedDeriv 2 old 0 = _ from J.oldSecond]
      exact hgap
    rw [heq] at hw
    exact lt_irrefl _ hw
  · have hfun : firstLogit N 1 = fun η => η * old η := by
      funext η
      simp only [firstLogit, N, model, if_pos hinit, if_neg hu, sub_zero, old, oldReadout, v]
    rw [hfun]
    refine ⟨contDiffAt_id.mul hO, ?_⟩
    rw [cubic_rate_mul hO]
    apply mul_ne_zero (by norm_num)
    intro heq
    have hw : 0 < w * iteratedDeriv 2 old 0 := J.oldSecond.symm ▸ hold
    rw [heq, mul_zero] at hw
    exact lt_irrefl _ hw

end TensorEngine.TP4Class.Analytic
