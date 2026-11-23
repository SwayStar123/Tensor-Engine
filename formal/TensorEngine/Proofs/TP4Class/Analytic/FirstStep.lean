import Batteries.Tactic.OpenPrivate
import Mathlib.Analysis.Calculus.ContDiff.WithLp
import Mathlib.Analysis.Distribution.TemperateGrowth
import TensorEngine.AbsInt.Moments
import TensorEngine.Proofs.CLT.GaussianCovSmooth
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.TP4Class.Analytic.Kernel
import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Stability
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import TensorEngine.Proofs.TP4Class.Analytic.Activation
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs ProbabilityTheory
open scoped Topology BigOperators MatrixOrder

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

/-- The input plays the role of the preceding feature at the first hidden layer. -/
private def firstIncoming (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) : FirstMoments :=
  let q := Training.gram ξ ξ
  Fin.cases (motive := fun _ => FirstMoments) ⟨q, q, q, 1, 0⟩
    (fun j => firstMoments N ξ η j.castSucc) l

/-- Expose one step of the moment recursion at any hidden layer. -/
private lemma firstMoments_unfold (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) :
    firstMoments N ξ η l = firstLayerMoments N ξ η l (firstIncoming N ξ η l) := by
  refine Fin.cases ?_ (fun j => ?_) l
  · rfl
  · simp only [firstMoments, firstIncoming, Fin.cases_succ, Fin.induction_succ]

/-- The suffix above the layer supplies the variance of the standardized upstream derivative. -/
private def firstBackVar (N : Network k d) (ξ : Input d) (l : Layer k) : ℝ :=
  ∏ j : Layer k, if l < j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ else 1

/-- The upstream derivative before the local activation slope, in units of the initial readout. -/
private def firstAdjoint (N : Network k d) (ξ : Input d) (l : Layer k) : Rows k d := fun n z =>
  let w := initWeights N.param z
  Fin.lastCases (motive := fun _ => Fin n → ℝ) (Training.ve z.1)
    (fun j i => Ops.linearT 1 (w.hidden j) (w.back N.act ξ j.succ) i /
      widthScale n (N.param.initCost (Fin.last _))) l

/-- An empirical test of the old and new preactivation together with their upstream derivative. -/
private def firstTest (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k)
    (F : (Fin 3 → ℝ) → ℝ) : Statistic k d := fun n z =>
  (∑ i, F ![(initWeights N.param z).h N.act ξ l i,
    (state N (probe ξ η) 1 z).h N.act ξ l i, firstAdjoint N ξ l n z i]) / n

/-- Add the coherent part of the reused matrix and the local SGD outer product [MP:824–843]. -/
private def shiftedRow (φ : ℝ → ℝ) (t : ℝ) (g : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ![g 0, g 1 + t * g 2 * deriv φ (g 0), g 2]

/-- Three independent coordinates realize the row used in the moment integrals. -/
private def firstRow (φ : ℝ → ℝ) (a b c s t : ℝ) (z : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ![a * z 0, b * z 0 + c * z 1 + t * s * z 2 * deriv φ (a * z 0), s * z 2]

/-- Insert the layer's incoming Gram and suffix variance into the three-coordinate row. -/
private def firstGaussian (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) :
    (Fin 3 → ℝ) → Fin 3 → ℝ :=
  let v := firstIncoming N ξ η l
  let a := Real.sqrt (featureCov N.act l.val ξ ξ)
  let b := v.overlap / a
  firstRow N.act a b (Real.sqrt (v.energyX - b ^ 2)) (Real.sqrt (firstBackVar N ξ l))
    (η * (firstMoments N ξ η l).beta)

/-- Every pseudo-Lipschitz test reads the same three-coordinate law at a layer. -/
private def FirstRowLaw (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) : Prop :=
  ∀ (F : (Fin 3 → ℝ) → ℝ), GenX.Plx F →
    AtLimit (firstTest N ξ η l F) (∫ z, F (firstGaussian N ξ η l z) ∂stdPi 3)

/-- At the input the Gram is deterministic; internal matmuls inherit the preceding joint law. -/
private def FirstIncomingLaw (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) : Prop :=
  Fin.cases (motive := fun _ => Prop) True (fun j => FirstRowLaw N ξ η j.castSucc) l

/-- Compose a tested row with the activation or its first derivative. -/
private lemma first_comp_pl {m : ℕ} {φ g : ℝ → ℝ} (hφ : Smooth φ)
    (hg : g ∈ ({φ, deriv φ} : Set (ℝ → ℝ))) {f : (Fin m → ℝ) → ℝ} (hf : GenX.Plx f) :
    GenX.Plx (fun z => g (f z)) := by
  obtain ⟨C, p, h⟩ := hφ.2 g hg
  exact LocPL.comp_pl h (F := fun _ _ z => f z) fun _ => hf

open ProbabilityTheory in
/-- Stein on an affine slice allows arbitrary gain, including zero. -/
private lemma first_affine_stein {φ : ℝ → ℝ} (hφ : Smooth φ) (u b : ℝ) :
    (∫ x, x * φ (u + b * x) ∂gaussianReal 0 1) =
      ∫ x, b * deriv φ (u + b * x) ∂gaussianReal 0 1 := by
  let f := fun x => φ (u + b * x)
  let g := fun x => b * deriv φ (u + b * x)
  have ha := (GenX.plx_const u).add ((GenX.plx_const b).mul (GenX.plx_coord (0 : Fin 1)))
  have hf : GenX.Plx (fun z : Fin 1 → ℝ => f (z 0)) := first_comp_pl (g := φ) hφ (by simp) ha
  have hg : GenX.Plx (fun z : Fin 1 → ℝ => g (z 0)) :=
    (GenX.plx_const b).mul (first_comp_pl (g := deriv φ) hφ (by simp) ha)
  let B := fun x => f x * f x + g x * g x + 1
  have hB : GenX.Plx (fun z : Fin 1 → ℝ => B (z 0)) :=
    ((hf.mul hf).add (hg.mul hg)).add (GenX.plx_const 1)
  obtain ⟨L, p, hpl⟩ := hB.pl
  have hb (x : ℝ) : B x ≤ (|B 0| + |L|) * (1 + |x|) ^ (p + 1) := by
    apply (le_abs_self _).trans
    simpa using hpl.growth (fun _ : Fin 1 => x)
  have hbound (x y : ℝ) : |x| ≤ x * x + y * y + 1 := by
    apply abs_le.mpr
    constructor <;> nlinarith [sq_nonneg (x + 1), sq_nonneg (x - 1), sq_nonneg x, sq_nonneg y]
  have hd (x : ℝ) : HasDerivAt f (g x) x := by
    simpa [f, g, Function.comp_def, mul_comm] using
      (hφ.1 (u + b * x)).hasDerivAt.comp x (((hasDerivAt_id x).const_mul b).const_add u)
  have h := stein_gaussianReal 1 hd (fun x => (hbound (f x) (g x)).trans (hb x))
    (fun x => (hbound (g x) (f x)).trans (by simpa only [B, add_comm (g x * g x) (f x * f x)] using hb x))
  simpa only [NNReal.coe_one, one_mul] using h

/-- The upstream Stein contraction carries its variance, including when it vanishes. -/
private lemma first_row_stein {φ : ℝ → ℝ} (hφ : Smooth φ) (a b c s t : ℝ) :
    let R := firstRow φ a b c s t
    (∫ z, R z 2 * φ (R z 1) ∂stdPi 3) =
      (t * s ^ 2) * ∫ z, deriv φ (R z 0) * deriv φ (R z 1) ∂stdPi 3 := by
  let M := fun z : Fin 3 → ℝ => b * z 0 + c * z 1
  let S := fun z : Fin 3 → ℝ => t * s * deriv φ (a * z 0)
  let H := fun z : Fin 3 → ℝ => M z + S z * z 2
  have hm : GenX.Plx M := ((GenX.plx_const b).mul (GenX.plx_coord 0)).add
    ((GenX.plx_const c).mul (GenX.plx_coord 1))
  have hs : GenX.Plx S := (GenX.plx_const (t * s)).mul
    (first_comp_pl (g := deriv φ) hφ (by simp) ((GenX.plx_const a).mul (GenX.plx_coord 0)))
  have hh : GenX.Plx H := hm.add (hs.mul (GenX.plx_coord 2))
  obtain ⟨_, _, hf⟩ := ((GenX.plx_coord 2).mul (first_comp_pl (g := φ) hφ (by simp) hh)).pl
  obtain ⟨_, _, hg⟩ := (hs.mul (first_comp_pl (g := deriv φ) hφ (by simp) hh)).pl
  have h : (∫ z : Fin 3 → ℝ, z 2 * φ (H z) ∂stdPi 3) =
      ∫ z, S z * deriv φ (H z) ∂stdPi 3 := by
    rw [integral_stdPi_insertNth (Fin.last 2) (Limits.integrable_pi_gaussian hf (fun _ => 1)),
      integral_stdPi_insertNth (Fin.last 2) (Limits.integrable_pi_gaussian hg (fun _ => 1))]
    apply integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [Fin.insertNth_last']
    have h₀ (x : ℝ) : Fin.snoc (α := fun _ => ℝ) y x (0 : Fin 3) = y 0 :=
      Fin.snoc_castSucc (α := fun _ => ℝ) x y (0 : Fin 2)
    have h₁ (x : ℝ) : Fin.snoc (α := fun _ => ℝ) y x (1 : Fin 3) = y 1 :=
      Fin.snoc_castSucc (α := fun _ => ℝ) x y (1 : Fin 2)
    have h₂ (x : ℝ) : Fin.snoc (α := fun _ => ℝ) y x (2 : Fin 3) = x :=
      Fin.snoc_last (α := fun _ => ℝ) x y
    simpa only [H, S, M, h₀, h₁, h₂] using
      first_affine_stein hφ (b * y 0 + c * y 1) (t * s * deriv φ (a * y 0))
  have hfactor : (∫ z, S z * deriv φ (H z) ∂stdPi 3) =
      (t * s) * ∫ z, deriv φ (a * z 0) * deriv φ (H z) ∂stdPi 3 := by
    rw [← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun z => mul_assoc _ _ _)
  calc
    _ = s * (∫ z : Fin 3 → ℝ, z 2 * φ (H z) ∂stdPi 3) := by
      rw [← integral_const_mul]
      apply integral_congr_ae (ae_of_all _ fun z => ?_)
      simp [firstRow, H, M, S, mul_assoc, mul_left_comm, mul_comm]
    _ = _ := by
      rw [h, hfactor]
      simp [firstRow, H, M, S, pow_two, mul_assoc, mul_left_comm, mul_comm]

/-- The mixed slope moment is the coefficient in the unnormalized reverse contraction. -/
private lemma first_reverse_moment (N : Network k d) (hφ : Smooth N.act) (ξ : Input d)
    (η : ℝ) (l : Layer k) :
    let R := firstGaussian N ξ η l
    let v := firstMoments N ξ η l
    (∫ z, R z 2 * N.act (R z 1) ∂stdPi 3) =
      (η * v.beta * (Real.sqrt (firstBackVar N ξ l)) ^ 2) * v.slopeOverlap := by
  let R := firstGaussian N ξ η l
  have hslope : (∫ z, deriv N.act (R z 0) * deriv N.act (R z 1) ∂stdPi 3) =
      (firstMoments N ξ η l).slopeOverlap := by
    dsimp only [R, firstGaussian]
    rw [firstMoments_unfold N ξ η l] <;> rfl
  change (∫ z, R z 2 * N.act (R z 1) ∂stdPi 3) =
    (η * (firstMoments N ξ η l).beta * (Real.sqrt (firstBackVar N ξ l)) ^ 2) *
      (firstMoments N ξ η l).slopeOverlap
  rw [← hslope]
  exact first_row_stein hφ _ _ _ _ _

/-- The reused matrix projects its new input onto the preceding reverse innovation. -/
private def firstReuseGain (N : Network k d) (ξ : Input d) (η : ℝ) (l : Layer k) : ℝ :=
  Fin.cases (motive := fun _ => ℝ) 0 (fun j =>
    let R := firstGaussian N ξ η j.castSucc
    (∫ z, R z 2 * N.act (R z 1) ∂stdPi 3) / (Real.sqrt (firstBackVar N ξ j.castSucc)) ^ 2) l

open Matrix in
/-- At a zero reverse pivot both coherent shifts multiply the same null row. -/
private lemma first_reuse_shift (N : Network k d) (hφ : Smooth N.act) (ξ : Input d) (η : ℝ)
    (l : Layer k) {m : ℕ} (A : Matrix (Fin 3) (Fin m) ℝ)
    (hzero : ∀ j : Fin k, l = j.succ → Real.sqrt (firstBackVar N ξ j.castSucc) = 0 →
      ∀ᵐ z ∂stdPi m, (A *ᵥ z) 2 * deriv N.act ((A *ᵥ z) 0) = 0) :
    let v := firstIncoming N ξ η l
    let localGain := if N.param.layerR l = 0 then -v.overlap else 0
    ∀ᵐ z ∂stdPi m, shiftedRow N.act (η * localGain + firstReuseGain N ξ η l) (A *ᵥ z) =
      shiftedRow N.act (η * (firstMoments N ξ η l).beta) (A *ᵥ z) := by
  cases l using Fin.cases with
  | zero =>
    apply ae_of_all _ fun z => ?_
    rw [firstMoments_unfold N ξ η 0]
    simp [firstLayerMoments, firstIncoming, firstReuseGain]
  | succ j =>
    by_cases hs : Real.sqrt (firstBackVar N ξ j.castSucc) = 0
    · filter_upwards [hzero j rfl hs] with z hz
      simp only [shiftedRow, mul_assoc, hz, mul_zero]
    · have hg : firstReuseGain N ξ η j.succ =
          η * (firstMoments N ξ η j.castSucc).beta * (firstMoments N ξ η j.castSucc).slopeOverlap := by
        rw [firstReuseGain, Fin.cases_succ]
        dsimp only
        rw [first_reverse_moment N hφ ξ η j.castSucc]
        apply (div_eq_iff (pow_ne_zero 2 hs)).2
        ring
      apply ae_of_all _ fun z => ?_
      apply congrArg (fun t => shiftedRow N.act t (A *ᵥ z))
      rw [hg, firstMoments_unfold N ξ η j.succ]
      simp only [firstLayerMoments, firstIncoming, Fin.cases_succ, mul_add, mul_assoc]

open Matrix Programs.NoRank.Initial in
/-- The executed trace and the evaluator share three terminal rows, with the displayed hat Gram. -/
private lemma first_trace_gram (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _))
    (ξ : Input d) (η : ℝ) (l : Layer k) (hin : FirstIncomingLaw N ξ η l) :
    let v := firstIncoming N ξ η l
    let q := featureCov N.act l.val ξ ξ
    ∃ (r K : ℕ) (e : Fin r → ℝ) (P : Program k (d + 1) r) (R : Fin 3 → Test r (d + 1) K)
        (A : Matrix (Fin 3) (Fin (d + 1 + K)) ℝ),
      (∀ j, 0 ≤ e j) ∧ (∀ j < K, Joint (P.input j)) ∧
      (∀ j ≤ K, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ (∀ j, Joint (R j)) ∧
      A * A.transpose = ![![q, v.overlap, 0], ![v.overlap, v.energyX, 0],
        ![0, 0, firstBackVar N ξ l]] ∧
      (∀ n, 0 < n → ∀ (z : Draw k d n) i, let c := fun j => widthScale n (e j)
        (fun j => R j (Fin.append c fun b : Fin (K + 1) => P.momentAt K c z b)
          (Fin.append (z.1 i) (P.rows K c z i))) =
        ![(initWeights N.param z).h N.act ξ l i, (state N (probe ξ η) 1 z).h N.act ξ l i,
          firstAdjoint N ξ l n z i]) ∧
      (∀ j : Fin k, l = j.succ → Real.sqrt (firstBackVar N ξ j.castSucc) = 0 →
        ∀ᵐ z ∂stdPi (d + 1 + K), (A *ᵥ z) 2 * deriv N.act ((A *ᵥ z) 0) = 0) ∧
      (let c := fun j => if e j = 0 then (1 : ℝ) else 0
       let localGain := if N.param.layerR l = 0 then -v.overlap else 0
       ∀ᵐ z ∂stdPi (d + 1 + K), (fun j => R j
         (Fin.append c fun b : Fin (K + 1) => P.starMoment 0 1 K c b) (P.limitRow 0 1 K c z)) =
           shiftedRow N.act (η * localGain + firstReuseGain N ξ η l) (A *ᵥ z)) := by
  -- Compile the old forward pass, the initialization adjoints, and the new forward pass.
  -- Use Training.hrow at the input and hin for the preceding feature and slope tests.
  -- Readout oddness kills the initialization transpose corrections. The reverse hat is
  -- orthogonal to both forward hats and its variance is the suffix product of slope squares.
  -- Transfer the initial-vector evaluator to GenX to read off the raw projection. Its
  -- old-feature subtraction has zero reverse contraction by independence and centering.
  -- A zero pivot is the vanishing L² norm of the reverse input. The local outer product
  -- supplies −overlap only at layerR = 0. Keep the last readout column itself.
  sorry

/-- Each deterministic power register selects exactly its zero-exponent face. -/
private lemma first_scale_limit {e : ℝ} (he : 0 ≤ e) :
    Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 (if e = 0 then (1 : ℝ) else 0)) := by
  by_cases hz : e = 0
  · simp [hz, widthScale]
  · rw [if_neg hz]
    exact (tendsto_rpow_neg_atTop (lt_of_le_of_ne he (Ne.symm hz))).comp tendsto_natCast_atTop_atTop

open Matrix Programs.NoRank.Initial in
/-- Apply the given-space master to the three rows on the original product draw. -/
private lemma first_trace_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _))
    (ξ : Input d) (η : ℝ) (l : Layer k) (hin : FirstIncomingLaw N ξ η l)
    (F : (Fin 3 → ℝ) → ℝ) (hF : GenX.Plx F) :
    let v := firstIncoming N ξ η l
    let q := featureCov N.act l.val ξ ξ
    ∃ (m : ℕ) (A : Matrix (Fin 3) (Fin m) ℝ),
      A * A.transpose = ![![q, v.overlap, 0], ![v.overlap, v.energyX, 0],
        ![0, 0, firstBackVar N ξ l]] ∧ AtLimit (firstTest N ξ η l F)
          (∫ z, F (shiftedRow N.act (η * (firstMoments N ξ η l).beta) (A *ᵥ z)) ∂stdPi m) := by
  obtain ⟨r, K, e, P, R, A, he, hi, hψ, hR, hA, hfinite, hzero, hrow⟩ :=
    first_trace_gram N hφ hp hr hn ξ η l hin
  refine ⟨_, A, hA, ?_⟩
  let c := fun j => if e j = 0 then (1 : ℝ) else 0
  let θ := fun (n : ℕ) (j : Fin r) => widthScale n (e j)
  have hθ : Tendsto θ atTop (𝓝 c) := tendsto_pi_nhds.mpr fun j => first_scale_limit (he j)
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  have hQ : GaussianDraws (fun _ => widthLaw k d) (0 : Fin (d + 1) → ℝ) 1
      (fun n (z : Samples k d) => z n) := by
    refine ⟨Matrix.PosSemidef.one, fun n => measurable_pi_apply n, fun n => ?_⟩
    rw [widthLaw, Measure.infinitePi_map_eval]
    have hrow₀ : IV.ivRow (0 : Fin (d + 1) → ℝ) 1 = stdPi (d + 1) := by
      rw [IV.ivRow_eq]
      have hid : (fun u : Fin (d + 1) → ℝ => (0 : Fin (d + 1) → ℝ) +
          CFC.sqrt (1 : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ) *ᵥ u) = id := by
        funext u
        simp [CFC.sqrt_one]
      rw [hid, Measure.map_id]
    simp only [drawLaw, Limits.weightLaw, IV.ivLaw, hrow₀, stdPi]
  obtain ⟨_, _, hpl⟩ := hF.pl
  have h := master_initial_vectors_ae P 0 1 hi hψ (widthLaw k d) (fun n z => z n) hQ
    (fun n _ => θ n) c (ae_of_all _ fun _ => hθ) R hR hpl
  let o : Readout r (d + 1) K := .test (fun a u => F (fun j => R j a u))
  have hshift := first_reuse_shift N hφ ξ η l A hzero
  have hval : P.limit 0 1 o c = ∫ z,
      F (shiftedRow N.act (η * (firstMoments N ξ η l).beta) (A *ᵥ z)) ∂stdPi (d + 1 + K) :=
    integral_congr_ae ((hrow.and hshift).mono fun _ hEq => congrArg F (hEq.1.trans hEq.2))
  rw [← hval]
  unfold AtLimit
  filter_upwards [h] with z hz
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hpos
  exact congrArg (fun s : ℝ => s / n)
    (Finset.sum_congr rfl fun i _ => congrArg F (hfinite n hpos (z n) i))

/-- A triangular factor for the two forward hats and the independent reverse innovation. -/
private def firstFactor (q c e v : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  let a := Real.sqrt q
  let b := c / a
  ![![a, 0, 0], ![b, Real.sqrt (e - b ^ 2), 0], ![0, 0, Real.sqrt v]]

open Matrix in
/-- The factor has the same Gaussian law at zero pivots and at perfect correlation. -/
private lemma firstFactor_law {m : ℕ} (A : Matrix (Fin 3) (Fin m) ℝ) {q c e v : ℝ}
    (hA : A * A.transpose = ![![q, c, 0], ![c, e, 0], ![0, 0, v]]) :
    (stdPi m).map (fun z => A *ᵥ z) = (stdPi 3).map (fun z => firstFactor q c e v *ᵥ z) := by
  have entry (i j : Fin 3) := congrArg (fun M : Matrix (Fin 3) (Fin 3) ℝ => M i j) hA
  have hq : (∑ a, A 0 a * A 0 a) = q := entry 0 0
  have hc : (∑ a, A 0 a * A 1 a) = c := entry 0 1
  have he : (∑ a, A 1 a * A 1 a) = e := entry 1 1
  have hv : (∑ a, A 2 a * A 2 a) = v := entry 2 2
  have diag (i : Fin 3) : 0 ≤ ∑ a, A i a * A i a := Finset.sum_nonneg fun a _ => mul_self_nonneg _
  have hcs : c ^ 2 ≤ q * e := by
    rw [← hq, ← he, ← hc]
    simpa only [pow_two] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A 0) (A 1)
  let a := Real.sqrt q
  let b := c / a
  have haa : a ^ 2 = q := Real.sq_sqrt (hq ▸ diag 0)
  have hab : a * b = c := by
    by_cases ha : a = 0
    · have hz : q = 0 := by simpa [ha] using haa.symm
      rw [hz, zero_mul] at hcs
      have hzero : c * c = 0 := by simpa only [pow_two] using le_antisymm hcs (sq_nonneg c)
      have : c = 0 := (mul_eq_zero.mp hzero).elim id id
      rw [ha, zero_mul, this]
    · dsimp only [b]
      field_simp [ha] <;> ring
  have hres : 0 ≤ e - b ^ 2 := by
    by_cases ha : a = 0
    · simpa [b, ha] using (he ▸ diag 1 : 0 ≤ e)
    · rw [← hab, mul_pow, haa] at hcs
      exact sub_nonneg.mpr (le_of_mul_le_mul_left hcs (haa ▸ sq_pos_of_ne_zero ha))
  have hbb : b * b + Real.sqrt (e - b ^ 2) * Real.sqrt (e - b ^ 2) = e := by
    rw [Real.mul_self_sqrt hres, ← pow_two]
    ring
  have hvv : Real.sqrt v * Real.sqrt v = v := Real.mul_self_sqrt (hv ▸ diag 2)
  apply Blocks.map_rows_eq
  rw [hA]
  have haa' : Real.sqrt q * Real.sqrt q = q := by simpa only [pow_two] using haa
  have hab' : Real.sqrt q * (c / Real.sqrt q) = c := hab
  have hba' : c / Real.sqrt q * Real.sqrt q = c := (mul_comm _ _).trans hab
  have hbb' : c / Real.sqrt q * (c / Real.sqrt q) +
      Real.sqrt (e - (c / Real.sqrt q) ^ 2) * Real.sqrt (e - (c / Real.sqrt q) ^ 2) = e := hbb
  ext i j
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply, Fin.sum_univ_three]
  fin_cases i <;> fin_cases j <;>
    simp [firstFactor, haa', hab', hba', hbb', hvv]

open Matrix in
/-- Propagate the joint law through the layers, including singular forward or reverse Grams. -/
private lemma first_test_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _))
    (ξ : Input d) (η : ℝ) (l : Layer k) : FirstRowLaw N ξ η l := by
  suffices step : ∀ j, FirstIncomingLaw N ξ η j → FirstRowLaw N ξ η j by
    induction l using Fin.induction with
    | zero => exact step 0 trivial
    | succ j ih => exact step j.succ (by simpa only [FirstIncomingLaw, Fin.cases_succ] using ih)
  intro l hin F hF
  let v := firstIncoming N ξ η l
  let q := featureCov N.act l.val ξ ξ
  let D := firstBackVar N ξ l
  let t := η * (firstMoments N ξ η l).beta
  let B := firstFactor q v.overlap v.energyX D
  let G := fun y => F (shiftedRow N.act t y)
  obtain ⟨m, A, hA, htest⟩ := first_trace_limit N hφ hp hr hn ξ η l hin F hF
  obtain ⟨_, _, hpl⟩ := hF.pl
  have hm : Measurable G := by
    apply hpl.continuous.measurable.comp
    refine measurable_pi_iff.mpr fun i => ?_
    fin_cases i
    · exact measurable_pi_apply 0
    · exact (measurable_pi_apply 1).add ((measurable_const.mul (measurable_pi_apply 2)).mul
        ((measurable_deriv N.act).comp (measurable_pi_apply 0)))
    · exact measurable_pi_apply 2
  have hmap : (stdPi m).map (fun z => A *ᵥ z) = (stdPi 3).map (fun z => B *ᵥ z) :=
    firstFactor_law A hA
  have heq : (∫ z, G (A *ᵥ z) ∂stdPi m) = ∫ z, G (B *ᵥ z) ∂stdPi 3 := by
    rw [← integral_map (Blocks.measurable_mulVec A).aemeasurable hm.aestronglyMeasurable,
      ← integral_map (Blocks.measurable_mulVec B).aemeasurable hm.aestronglyMeasurable, hmap]
  have H : AtLimit (firstTest N ξ η l F) (∫ z, G (B *ᵥ z) ∂stdPi 3) := heq ▸ htest
  convert H using 1
  apply integral_congr_ae (ae_of_all _ fun z => ?_)
  apply congrArg F
  funext i
  fin_cases i <;> simp [firstGaussian, firstRow, shiftedRow, B, firstFactor, Matrix.mulVec, dotProduct,
    Fin.sum_univ_three, G, v, q, D, t, mul_assoc]

/-- Squaring one tested coordinate gives the executed raw energy at step one. -/
private lemma first_state_energy (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _))
    (ξ : Input d) (η : ℝ) (kind : Feature) (l : Layer k) :
    AtLimit (fun _ z => let x := vector N kind (state N (probe ξ η) 1 z) l ξ
      Training.gram x x) (energy kind (firstMoments N ξ η l)) := by
  have H := first_test_limit N hφ hp hr hn ξ η l
  have hc := GenX.plx_coord (1 : Fin 3)
  have ha := first_comp_pl (g := N.act) hφ (by simp) hc
  cases kind with
  | pre =>
    have h := H _ (hc.mul hc)
    dsimp only [firstGaussian] at h
    rw [firstMoments_unfold N ξ η l] at h ⊢
    convert h using 1
    · funext n z
      simp [firstTest, vector, Training.gram]
    · simp [firstRow, energy, firstLayerMoments, firstBackVar, firstIncoming, pow_two]
  | post =>
    have h := H _ (ha.mul ha)
    dsimp only [firstGaussian] at h
    rw [firstMoments_unfold N ξ η l] at h ⊢
    convert h using 1
    · funext n z
      simp [firstTest, vector, Weights.x, Training.gram]
    · simp [firstRow, energy, firstLayerMoments, firstBackVar, firstIncoming, pow_two]

/-- Same-input specialization of eq:Zzt, including singular Gaussian pairs [MP:510–597, 824–843]. -/
theorem first_energy_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)) (ξ : Input d) (η : ℝ)
    (kind : Feature) (l : Layer k) :
    AtLimit (gramChange N kind (probe ξ η) 1 l ξ ξ)
      (energy kind (firstMoments N ξ η l) - energy kind (firstMoments N ξ 0 l)) := by
  have hzero {n : ℕ} (z : Draw k d n) : state N (probe ξ 0) 1 z = initWeights N.param z := by
    simp [state, trajectory, Weights.step, probe]
  have h₁ := first_state_energy N hφ hp hr hn ξ η kind l
  have h₀ := first_state_energy N hφ hp hr hn ξ 0 kind l
  unfold AtLimit at h₁ h₀ ⊢
  filter_upwards [h₁, h₀] with z hz₁ hz₀
  simpa only [gramChange, hzero] using hz₁.sub hz₀

/-- The two last-layer tests use the same new feature and the same initialization draw. -/
private lemma first_readout_moments (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _))
    (ξ : Input d) (η : ℝ) :
    let l := Fin.last k
    let v := firstMoments N ξ η l
    AtLimit (firstTest N ξ η l (fun y => y 2 * N.act (y 1))) (η * v.beta * v.slopeOverlap) ∧
      AtLimit (firstTest N ξ η l (fun y => N.act (y 0) * N.act (y 1))) v.overlap := by
  let l := Fin.last k
  have hend (j : Layer k) : ¬ l < j := not_lt_of_ge (Fin.le_last j)
  have hv : firstBackVar N ξ l = 1 := by simp [firstBackVar, hend]
  have H := first_test_limit N hφ hp hr hn ξ η l
  have ha (i : Fin 3) := first_comp_pl (g := N.act) hφ (by simp) (GenX.plx_coord i)
  have hV := H _ ((GenX.plx_coord 2).mul (ha 1))
  have hX := H _ ((ha 0).mul (ha 1))
  constructor
  · rw [first_reverse_moment N hφ ξ η l] at hV
    simpa only [hv, Real.sqrt_one, one_pow, mul_one] using hV
  · change AtLimit _ (firstMoments N ξ η l).overlap
    dsimp only [firstGaussian] at hX
    rw [firstMoments_unfold N ξ η l] at hX ⊢
    exact hX

open private widthScale_mean from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Expanding the updated readout recovers its two empirical means at every positive width. -/
private lemma first_logit_split (N : Network k d) (ξ : Input d) (η : ℝ) {n : ℕ} (hn : 0 < n)
    (z : Draw k d n) :
    let l := Fin.last k
    let o := Fin.last (k + 1)
    logits N (probe ξ η) 1 ξ n z =
      widthScale n (N.param.initCost o - 1) * firstTest N ξ η l (fun y => y 2 * N.act (y 1)) n z -
      η * (widthScale n (N.param.stepCost o - 1) *
        firstTest N ξ η l (fun y => N.act (y 0) * N.act (y 1)) n z) := by
  let l := Fin.last k
  let o := Fin.last (k + 1)
  let x₀ := (initWeights N.param z).x N.act ξ l
  let w := state N (probe ξ η) 1 z
  let x₁ := w.x N.act ξ l
  have hw (i : Fin n) : w.readout i = widthScale n (N.param.initCost o) * Training.ve z.1 i -
      η * widthScale n (N.param.stepCost o) * x₀ i := by
    simp only [w, state, trajectory, Weights.step, probe, deriv_id, mul_one, initWeights, x₀, l, o]
  have hv : firstAdjoint N ξ l n z = Training.ve z.1 := by
    simp only [firstAdjoint, l, Fin.lastCases_last]
  simp only [logits, Weights.f, Ops.linear_apply, mul_one]
  change (∑ i, w.readout i * x₁ i) =
    widthScale n (N.param.initCost o - 1) * ((∑ i, firstAdjoint N ξ l n z i * x₁ i) / n) -
    η * (widthScale n (N.param.stepCost o - 1) * ((∑ i, x₀ i * x₁ i) / n))
  rw [hv, widthScale_mean hn, widthScale_mean hn]
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [hw]
  ring

/-- Final readout by Gaussian integration by parts, thm:geluFunctionMoves [MP:1009–1019]. -/
theorem first_logit_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hn : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)) (ξ : Input d) (η : ℝ) :
    AtLimit (logits N (probe ξ η) 1 ξ) (firstLogit N ξ η) := by
  let o := Fin.last (k + 1)
  have hs : 1 ≤ N.param.initCost o := by simpa only [hr, add_zero] using hp.2.2.2
  have hq : 1 ≤ N.param.stepCost o := hp.2.2.1
  have gate (s : ℝ) (h : 1 ≤ s) :
      Tendsto (fun n : ℕ => widthScale n (s - 1)) atTop (𝓝 (if s = 1 then (1 : ℝ) else 0)) := by
    simpa only [sub_eq_zero] using first_scale_limit (sub_nonneg.mpr h)
  obtain ⟨hV, hX⟩ := first_readout_moments N hφ hp hr hn ξ η
  unfold AtLimit at hV hX ⊢
  filter_upwards [hV, hX] with z hzV hzX
  have hη : Tendsto (fun _ : ℕ => η) atTop (𝓝 η) := tendsto_const_nhds
  have h := ((gate _ hs).mul hzV).sub (hη.mul ((gate _ hq).mul hzX))
  have hval : (if N.param.initCost o = 1 then (1 : ℝ) else 0) *
        (η * (firstMoments N ξ η (Fin.last k)).beta * (firstMoments N ξ η (Fin.last k)).slopeOverlap) -
      η * ((if N.param.stepCost o = 1 then (1 : ℝ) else 0) * (firstMoments N ξ η (Fin.last k)).overlap) =
        firstLogit N ξ η := by
    unfold firstLogit
    dsimp only [o]
    split_ifs <;> ring
  rw [← hval]
  apply h.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hpos
  exact (first_logit_split N ξ η hpos (z n)).symm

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

section GaussianJet

open Function Matrix

open private geluSlope geluDensity hasDerivAt_geluSlope from TensorEngine.Proofs.TP4Class.Analytic.Activation

/-- Differentiating a temperate test shifts its polynomial bounds by one order. -/
private lemma jet_fderiv_growth {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E → F} (hf : f.HasTemperateGrowth) :
    (fderiv ℝ f).HasTemperateGrowth := by
  refine ⟨hf.1.fderiv_right (m := ∞) (by simp), fun n => ?_⟩
  simpa only [norm_iteratedFDeriv_fderiv] using hf.2 (n + 1)

/-- Coordinate evaluation preserves temperate growth of a Gaussian test's Hessian. -/
private lemma jet_hess_growth {ι : Type*} [Fintype ι] [DecidableEq ι]
    {f : (ι → ℝ) → ℝ} (hf : f.HasTemperateGrowth) (a b : ι) :
    (fun u => fderiv ℝ (fderiv ℝ f) u (Pi.single a 1) (Pi.single b 1)).HasTemperateGrowth := by
  let A := ContinuousLinearMap.apply ℝ ((ι → ℝ) →L[ℝ] ℝ) (Pi.single a (1 : ℝ))
  let B := ContinuousLinearMap.apply ℝ ℝ (Pi.single b (1 : ℝ))
  exact B.hasTemperateGrowth.comp (A.hasTemperateGrowth.comp (jet_fderiv_growth (jet_fderiv_growth hf)))

/-- A common growth bound for derivatives of orders zero through two supplies Price's hypotheses. -/
private lemma jet_smooth_growth {ι : Type*} [Fintype ι]
    {f : (ι → ℝ) → ℝ} (hf : f.HasTemperateGrowth) : ∃ C p, CLT.SmoothGrowth f C p := by
  obtain ⟨m, C, hC, h⟩ := hf.norm_iteratedFDeriv_le_uniform 2
  refine ⟨C * 2 ^ m, m, hf.1.of_le (by simp), fun x => ?_⟩
  have hb : (1 + ‖x‖) ^ m ≤ (2 : ℝ) ^ m * (1 + ‖x‖ ^ m) := by
    by_cases hx : ‖x‖ ≤ 1
    · calc
        _ ≤ (2 : ℝ)^m := pow_le_pow_left₀ (by positivity) (by linarith) m
        _ ≤ _ := le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (pow_nonneg (norm_nonneg _) _))
    · have h₁ : 1 + ‖x‖ ≤ 2 * ‖x‖ := by linarith [le_of_not_ge hx]
      calc
        _ ≤ (2 * ‖x‖) ^ m := pow_le_pow_left₀ (by positivity) h₁ m
        _ ≤ _ := by
          rw [mul_pow]
          exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity)
  have bound (i : ℕ) (hi : i ≤ 2) := (h i hi x).trans
    ((mul_le_mul_of_nonneg_left hb hC).trans_eq (mul_assoc _ _ _).symm)
  refine ⟨?_, ?_, ?_⟩
  · simpa only [norm_iteratedFDeriv_zero, Real.norm_eq_abs] using bound 0 (by decide)
  · simpa only [norm_iteratedFDeriv_one] using bound 1 (by decide)
  · have h₂ := bound 2 le_rfl
    rw [← norm_iteratedFDeriv_fderiv (n := 1), norm_iteratedFDeriv_one] at h₂
    exact h₂

/-- Symmetric positive semidefinite covariances are the allowable arguments of the Gaussian mean. -/
private def jetCovariances (ι : Type*) [Fintype ι] [DecidableEq ι] :
    Set (EuclideanSpace ℝ (ι × ι)) :=
  {v | ∃ S : Matrix ι ι ℝ, S.PosSemidef ∧ CLT.covVec S = v}

/-- Repeated Price differentiation stays within the covariance cone, including at rank loss. -/
private lemma jet_gauss_regular {ι : Type*} [Fintype ι] [DecidableEq ι] (n : ℕ)
    {f : (ι → ℝ) → ℝ} (hf : f.HasTemperateGrowth) :
    ContDiffOn ℝ n (fun z => CLT.gaussMean f (CLT.covMat z)) (jetCovariances ι) := by
  classical
  have sub : jetCovariances ι ⊆ {z | (CLT.covMat z).PosSemidef} := by
    rintro _ ⟨S, hS, rfl⟩
    change (CLT.covMat (CLT.covVec S)).PosSemidef
    rwa [CLT.covMat_covVec hS.isHermitian.isSymm]
  induction n generalizing f with
  | zero =>
    rw [Nat.cast_zero, contDiffOn_zero]
    rintro _ ⟨S, hS, rfl⟩
    obtain ⟨_, _, h⟩ := jet_smooth_growth hf
    exact ((CLT.gaussMean_hasGradientWithinAt_smooth h hS).hasFDerivWithinAt.mono sub).continuousWithinAt
  | succ n ih =>
    intro u hu
    rw [Nat.cast_succ, contDiffWithinAt_succ_iff_hasFDerivWithinAt (by simp), Set.insert_eq_of_mem hu]
    refine ⟨_, self_mem_nhdsWithin, by simp, fun z =>
      InnerProductSpace.toDual ℝ _ (CLT.gaussHessGrad f (CLT.covMat z)), ?_, ?_⟩
    · rintro _ ⟨S, hS, rfl⟩
      rw [CLT.covMat_covVec hS.isHermitian.isSymm]
      obtain ⟨_, _, h⟩ := jet_smooth_growth hf
      exact (CLT.gaussMean_hasGradientWithinAt_smooth h hS).hasFDerivWithinAt.mono sub
    · have hc : ContDiffWithinAt ℝ n (fun z => CLT.gaussHessGrad f (CLT.covMat z))
          (jetCovariances ι) u := by
        apply (contDiffWithinAt_piLp 2).2
        intro ij
        exact (ih (jet_hess_growth hf ij.1 ij.2) u hu).div_const 2
      exact (InnerProductSpace.toDual ℝ _).toContinuousLinearEquiv.contDiff.comp_contDiffWithinAt hc

/-- Taking a scalar derivative evaluates the temperate Fréchet derivative on one. -/
private lemma jet_deriv_growth {f : ℝ → ℝ} (hf : f.HasTemperateGrowth) :
    (deriv f).HasTemperateGrowth :=
  (ContinuousLinearMap.apply ℝ ℝ (1 : ℝ)).hasTemperateGrowth.comp (jet_fderiv_growth hf)

/-- The smoothed ReLU density has polynomially bounded derivatives at every fixed scale. -/
private lemma jet_gelu_density (σ : ℝ) : (geluDensity σ).HasTemperateGrowth := by
  let u := fun x : ℝ => -(x / σ)^2
  have hu : u.HasTemperateGrowth := by
    simpa only [u, div_eq_mul_inv] using
      (((Function.HasTemperateGrowth.id' (E := ℝ)).mul (.const (σ⁻¹))).pow 2).neg
  have hiter (i : ℕ) : iteratedDeriv i Real.exp = Real.exp := by
    induction i with
    | zero => simp only [iteratedDeriv_zero]
    | succ n ih => rw [iteratedDeriv_succ, ih, Real.deriv_exp]
  have hRange : Set.range u ⊆ Set.Iic 0 := by
    rintro _ ⟨x, rfl⟩
    exact neg_nonpos.mpr (sq_nonneg _)
  have he : (Real.exp ∘ u).HasTemperateGrowth := by
    apply Function.HasTemperateGrowth.comp' hRange (uniqueDiffOn_Iic 0) Real.contDiff_exp.contDiffOn _ hu
    intro n
    refine ⟨0, 1, zero_le_one, fun i _ x hx => ?_⟩
    have hd : ContDiffAt ℝ i Real.exp x := Real.contDiff_exp.contDiffAt
    rw [norm_iteratedFDerivWithin_eq_norm_iteratedDerivWithin,
      iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Iic 0) hd hx, hiter]
    simpa [Real.norm_eq_abs, abs_of_pos (Real.exp_pos x), Real.exp_zero] using Real.exp_le_exp.mpr hx
  simpa only [geluDensity, Function.comp_def, u, div_eq_mul_inv] using
    he.mul (.const (σ * Real.sqrt Real.pi)⁻¹)

/-- Both paper activations and their derivatives are temperate at each fixed smoothing scale. -/
private lemma jet_activation_growth {φ : ℝ → ℝ} (hφ : PaperMap φ) : φ.HasTemperateGrowth := by
  rcases hφ with rfl | ⟨σ, hσ, rfl⟩
  · refine ⟨Univ.contDiff_tanh, fun n => ?_⟩
    obtain ⟨C, hC⟩ := Univ.iteratedDeriv_tanh_bound n
    exact ⟨0, C, fun x => by
      simpa only [norm_iteratedFDeriv_eq_norm_iteratedDeriv, Real.norm_eq_abs, pow_zero, mul_one] using hC x⟩
  · have hD := jet_gelu_density σ
    have hder : deriv (geluSlope σ) = geluDensity σ := funext fun x => (hasDerivAt_geluSlope hσ x).deriv
    have hS : (geluSlope σ).HasTemperateGrowth := by
      refine ⟨contDiff_infty_iff_deriv.mpr ⟨fun x => (hasDerivAt_geluSlope hσ x).differentiableAt,
        by simpa only [hder] using hD.1⟩, fun n => ?_⟩
      cases n with
      | zero =>
        exact ⟨0, 1, fun x => by simp only [norm_iteratedFDeriv_zero, Real.norm_eq_abs, pow_zero,
          one_mul, abs_of_nonneg (Gelu.normCdf_nonneg _)]; exact Gelu.normCdf_le_one _⟩
      | succ n =>
        obtain ⟨m, C, hC⟩ := hD.2 n
        exact ⟨m, C, fun x => by
          rw [norm_iteratedFDeriv_eq_norm_iteratedDeriv, iteratedDeriv_succ', hder]
          simpa only [norm_iteratedFDeriv_eq_norm_iteratedDeriv] using hC x⟩
    have heq : sigmaGelu σ = fun x => x * geluSlope σ x + (σ^2 / 2) * geluDensity σ x := by
      funext x
      dsimp only [sigmaGelu, geluSlope, geluDensity]
      field_simp [hσ.ne', (Real.sqrt_pos.mpr Real.pi_pos).ne'] <;> ring
    rw [heq]
    exact (Function.HasTemperateGrowth.id'.mul hS).add ((Function.HasTemperateGrowth.const _).mul hD)

/-- Scale the independent adjoint coordinate without taking the square root of its moving variance. -/
private def jetFactor (q c e t : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  Function.update (firstFactor q c e 0) 2 ![0, 0, t]

/-- Feasibility identifies the Gram of the realized three Gaussian coordinates. -/
private lemma jetFactor_gram {q c e : ℝ} (hq : 0 < q) (hcs : c^2 ≤ q * e) (t : ℝ) :
    let A := jetFactor q c e t
    A * A.transpose = ![![q,c,0], ![c,e,0], ![0,0,t^2]] := by
  let a := Real.sqrt q
  let b := c / a
  have hden : 0 < a := Real.sqrt_pos.mpr hq
  have ha : a * a = q := Real.mul_self_sqrt hq.le
  have hab : a * b = c := by dsimp only [b]; field_simp [hden.ne'] <;> ring
  have hba : b * a = c := (mul_comm _ _).trans hab
  have hr : 0 ≤ e - b^2 := by
    rw [← hab, mul_pow, show a ^ 2 = q by rwa [pow_two]] at hcs
    exact sub_nonneg.mpr (le_of_mul_le_mul_left hcs hq)
  have he : b * b + Real.sqrt (e - b^2) * Real.sqrt (e - b^2) = e := by
    rw [Real.mul_self_sqrt hr, ← pow_two]
    ring
  dsimp only [a, b] at ha hab hba he
  dsimp only
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [jetFactor, firstFactor, Matrix.mul_apply, Fin.sum_univ_three, Matrix.transpose_apply,
      ha, hab, hba, he] <;> ring

open scoped InnerProductSpace in
/-- A stationary covariance curve pairs its acceleration with the Price gradient at the base point. -/
private lemma jet_gauss_curve {ι : Type*} [Fintype ι] [DecidableEq ι]
    (S : ℝ → Matrix ι ι ℝ) (hS : ∀ y, (S y).PosSemidef)
    (hC : ContDiffAt ℝ 3 (fun y => CLT.covVec (S y)) 0)
    (h₁ : deriv (fun y => CLT.covVec (S y)) 0 = 0)
    {f : (ι → ℝ) → ℝ} (hf : f.HasTemperateGrowth) :
    let M := fun y => CLT.gaussMean f (S y)
    ContDiffAt ℝ 3 M 0 ∧ deriv M 0 = 0 ∧
      iteratedDeriv 2 M 0 = ⟪CLT.gaussHessGrad f (S 0), iteratedDeriv 2 (fun y => CLT.covVec (S y)) 0⟫_ℝ := by
  let z := fun y => CLT.covVec (S y)
  change ContDiffAt ℝ 3 z 0 at hC
  change deriv z 0 = 0 at h₁
  let g := fun y => CLT.gaussHessGrad f (S y)
  have hz (y : ℝ) : CLT.covMat (z y) = S y := CLT.covMat_covVec (hS y).isHermitian.isSymm
  have hm (y : ℝ) : z y ∈ jetCovariances ι := ⟨S y, hS y, rfl⟩
  have hc {ψ : (ι → ℝ) → ℝ} (hψ : ψ.HasTemperateGrowth) :
      ContDiffAt ℝ 3 (fun y => CLT.gaussMean ψ (S y)) 0 := by
    have H := (jet_gauss_regular 3 hψ (z 0) (hm 0)).comp (s := Set.univ) 0
      hC.contDiffWithinAt (fun y _ => hm y)
    simpa only [contDiffWithinAt_univ, Function.comp_apply, Function.comp_def, hz] using H
  have hg : ContDiffAt ℝ 3 g 0 := by
    apply (contDiffAt_piLp 2).2
    intro ij
    exact (hc (jet_hess_growth hf ij.1 ij.2)).div_const 2
  have hreg : ∀ᶠ y in 𝓝 (0 : ℝ), DifferentiableAt ℝ z y := by
    filter_upwards [hC.eventually (by simp)] with y hy
    exact hy.differentiableAt (by norm_num)
  obtain ⟨_, _, hgrowth⟩ := jet_smooth_growth hf
  have hd {y : ℝ} (hy : DifferentiableAt ℝ z y) :
      HasDerivAt (fun x => CLT.gaussMean f (S x)) ⟪g y, deriv z y⟫_ℝ y := by
    have H := (CLT.gaussMean_hasGradientWithinAt_smooth hgrowth (hS y)).hasFDerivWithinAt.comp_hasDerivAt y
      hy.hasDerivAt (Eventually.of_forall (fun x => show (CLT.covMat (z x)).PosSemidef by rw [hz]; exact hS x))
    simpa only [Function.comp_def, hz, InnerProductSpace.toDual_apply_apply, g] using H
  have hd₀ := (hd (y := 0) (hC.differentiableAt (by norm_num))).deriv
  have Hder : deriv (fun y => CLT.gaussMean f (S y)) =ᶠ[𝓝 0] fun y => ⟪g y, deriv z y⟫_ℝ :=
    hreg.mono fun y hy => (hd hy).deriv
  have hdz : ContDiffAt ℝ 2 (deriv z) 0 := hC.derivWithin (by norm_num)
  have hz₀ : deriv z 0 = 0 := h₁
  refine ⟨hc hf, by simpa only [hz₀, inner_zero_right] using hd₀, ?_⟩
  simp only [show (2 : ℕ) = 1 + 1 from rfl, iteratedDeriv_succ, iteratedDeriv_one]
  change deriv (deriv (fun y => CLT.gaussMean f (S y))) 0 = ⟪g 0, deriv (deriv z) 0⟫_ℝ
  rw [Hder.deriv_eq]
  simpa only [hz₀, inner_zero_right, zero_add, add_zero] using
    ((hg.differentiableAt (by norm_num)).hasDerivAt.inner ℝ
      ((hdz.differentiableAt (by norm_num)).hasDerivAt)).deriv

/-- A continuous linear readout commutes with the second derivative of a smooth curve. -/
private lemma jet_project_second {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {z : ℝ → E} (hz : ContDiffAt ℝ 3 z 0) (P : E →L[ℝ] ℝ) :
    P (iteratedDeriv 2 z 0) = iteratedDeriv 2 (fun x => P (z x)) 0 := by
  have hd : deriv (fun x => P (z x)) =ᶠ[𝓝 0] fun x => P (deriv z x) := by
    filter_upwards [hz.eventually (by simp)] with x hx
    exact (P.hasFDerivAt.comp_hasDerivAt x (hx.differentiableAt (by norm_num)).hasDerivAt).deriv
  have hdz : ContDiffAt ℝ 2 (deriv z) 0 := hz.derivWithin (by norm_num)
  rw [show (2 : ℕ) = 1+1 from rfl]
  simp only [iteratedDeriv_succ, iteratedDeriv_zero, iteratedDeriv_one, hd.deriv_eq]
  exact (P.hasFDerivAt.comp_hasDerivAt 0 (hdz.differentiableAt (by norm_num)).hasDerivAt).deriv.symm

/-- The law of the old preactivation, new forward Gaussian and scaled adjoint has a smooth covariance. -/
private lemma jet_row_price {q : ℝ} {c e t : ℝ → ℝ} (hq : 0 < q)
    (hcs : ∀ η, (c η)^2 ≤ q * e η)
    (hc : ContDiffAt ℝ 3 c 0) (he : ContDiffAt ℝ 3 e 0) (ht : ContDiffAt ℝ 3 t 0)
    (hc₁ : deriv c 0 = 0) (he₁ : deriv e 0 = 0) (ht₀ : t 0 = 0)
    {F : (Fin 3 → ℝ) → ℝ} (hF : F.HasTemperateGrowth) :
    let A := fun η => jetFactor q (c η) (e η) (t η)
    let M := fun η => ∫ z, F (A η *ᵥ z) ∂stdPi 3
    let J := fun i j : Fin 3 => ∫ z, fderiv ℝ (fderiv ℝ F) (A 0 *ᵥ z)
      (Pi.single i 1) (Pi.single j 1) ∂stdPi 3
    ContDiffAt ℝ 3 M 0 ∧ deriv M 0 = 0 ∧ iteratedDeriv 2 M 0 =
      (J 0 1 + J 1 0) / 2 * iteratedDeriv 2 c 0 + J 1 1 / 2 * iteratedDeriv 2 e 0 +
        J 2 2 / 2 * iteratedDeriv 2 (fun η => t η ^ 2) 0 := by
  let A := fun η => jetFactor q (c η) (e η) (t η)
  let S := fun η => A η * (A η).transpose
  let z := fun η => CLT.covVec (S η)
  have hs (η : ℝ) : (S η).PosSemidef := Blocks.posSemidef_mul_transpose (A η)
  have hGram (η : ℝ) : A η * (A η).transpose =
      ![![q,c η,0], ![c η,e η,0], ![0,0,(t η)^2]] := jetFactor_gram hq (hcs η) (t η)
  have hzreg : ContDiffAt ℝ 3 z 0 := by
    apply (contDiffAt_piLp 2).2
    rintro ⟨i,j⟩
    change ContDiffAt ℝ 3 (fun η => (A η * (A η).transpose) i j) 0
    simp_rw [hGram]
    fin_cases i <;> fin_cases j <;> first | exact hc | exact he | exact ht.pow 2 | exact contDiffAt_const
  let P := fun ij : Fin 3 × Fin 3 => PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 3 × Fin 3 => ℝ) ij
  have hz₁ : deriv z 0 = 0 := by
    ext ij
    change P ij (deriv z 0) = 0
    rw [← ((P ij).hasFDerivAt.comp_hasDerivAt 0 (hzreg.differentiableAt (by norm_num)).hasDerivAt).deriv]
    rcases ij with ⟨i,j⟩
    change deriv (fun η => (A η * (A η).transpose) i j) 0 = 0
    simp_rw [hGram]
    have ht₁ : deriv (fun η => t η ^ 2) 0 = 0 := by
      simpa only [ht₀, pow_one, mul_zero, zero_mul] using
        (((ht.differentiableAt (by norm_num)).hasDerivAt).pow 2).deriv
    fin_cases i <;> fin_cases j <;> first | exact hc₁ | exact he₁ | exact ht₁ | exact deriv_const _ _
  have heq (f : (Fin 3 → ℝ) → ℝ) (hf : Measurable f) (η : ℝ) :
      CLT.gaussMean f (S η) = ∫ x, f (A η *ᵥ x) ∂stdPi 3 :=
    (Blocks.integral_mulVec_stdG (A η) f hf).symm
  obtain ⟨hreg, hstat, hsec⟩ := jet_gauss_curve S hs hzreg hz₁ hF
  simp only [heq F hF.1.continuous.measurable] at hreg hstat hsec
  refine ⟨hreg, hstat, hsec.trans ?_⟩
  let acc : Matrix (Fin 3) (Fin 3) ℝ := ![![0,iteratedDeriv 2 c 0,0],
    ![iteratedDeriv 2 c 0,iteratedDeriv 2 e 0,0], ![0,0,iteratedDeriv 2 (fun η => t η^2) 0]]
  have hacc (i j : Fin 3) : iteratedDeriv 2 z 0 (i,j) = acc i j := by
    rw [show iteratedDeriv 2 z 0 (i,j) = _ from jet_project_second hzreg (P (i,j))]
    change iteratedDeriv 2 (fun η => (A η * (A η).transpose) i j) 0 = _
    simp_rw [hGram]
    fin_cases i <;> fin_cases j <;> simp [acc, iteratedDeriv_const]
  have hess (i j : Fin 3) : CLT.gaussHessGrad F (S 0) (i,j) =
      (∫ x, fderiv ℝ (fderiv ℝ F) (A 0 *ᵥ x) (Pi.single i 1) (Pi.single j 1) ∂stdPi 3) / 2 :=
    congrArg (· / 2) (heq _ (jet_hess_growth hF i j).1.continuous.measurable 0)
  change inner ℝ (CLT.gaussHessGrad F (S 0)) (iteratedDeriv 2 z 0) = _
  simp only [PiLp.inner_apply, Fintype.sum_prod_type, Fin.sum_univ_three, RCLike.inner_apply,
    conj_trivial, hess, hacc]
  simp [acc] <;> ring

/-- The mixed test first conditions on the old preactivation. -/
private def jetMixed (f g s : ℝ → ℝ) (x : Fin 3 → ℝ) : ℝ :=
  f (x 0) * g (x 1 + x 2 * s (x 0))

/-- Products of the scalar tests with the row shift remain temperate. -/
private lemma jet_mixed_growth {f g s : ℝ → ℝ} (hf : f.HasTemperateGrowth)
    (hg : g.HasTemperateGrowth) (hs : s.HasTemperateGrowth) : (jetMixed f g s).HasTemperateGrowth := by
  have hc (i : Fin 3) : (fun x : Fin 3 → ℝ => x i).HasTemperateGrowth :=
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i).hasTemperateGrowth
  exact (hf.comp (hc 0)).mul (hg.comp ((hc 1).add ((hc 2).mul (hs.comp (hc 0)))))

/-- A derivative on a coordinate line evaluates the Fréchet derivative on that coordinate. -/
private lemma jet_on_line {f : (Fin 3 → ℝ) → ℝ} (hf : f.HasTemperateGrowth)
    (x : Fin 3 → ℝ) (i : Fin 3) {b : ℝ}
    (h : HasDerivAt (fun t : ℝ => f (x + t • Pi.single i (1 : ℝ))) b 0) :
    fderiv ℝ f x (Pi.single i 1) = b := by
  have hline : HasDerivAt (fun t : ℝ => x + t • Pi.single i (1 : ℝ)) (Pi.single i 1) 0 := by
    simpa only [one_smul] using ((hasDerivAt_id' (0 : ℝ)).smul_const
      (Pi.single i (1 : ℝ) : Fin 3 → ℝ)).const_add x
  exact ((hf.1.differentiable (by simp) x).hasFDerivAt.comp_hasDerivAt_of_eq 0 hline
    (by simp)).unique h

/-- At a diagonal row, the only Hessian entries seen by the changing covariance are 01, 11 and 22. -/
private lemma jet_mixed_hessian {f g s : ℝ → ℝ} (hf : f.HasTemperateGrowth)
    (hg : g.HasTemperateGrowth) (hs : s.HasTemperateGrowth) (u : ℝ) :
    let J := fun i j : Fin 3 => fderiv ℝ (fderiv ℝ (jetMixed f g s)) ![u,u,0]
      (Pi.single i 1) (Pi.single j 1)
    J 0 1 = deriv f u * deriv g u ∧ J 1 0 = deriv f u * deriv g u ∧
      J 1 1 = f u * iteratedDeriv 2 g u ∧ J 2 2 = f u * iteratedDeriv 2 g u * s u ^ 2 := by
  let F := jetMixed f g s
  let x : Fin 3 → ℝ := ![u,u,0]
  let Y := fun z : Fin 3 → ℝ => z 1 + z 2 * s (z 0)
  have hF := jet_mixed_growth hf hg hs
  have hdg (a : ℝ) := (hg.1.differentiable (by simp) a).hasDerivAt
  have hg' := jet_deriv_growth hg
  have hg₂ (a : ℝ) : HasDerivAt (deriv g) (iteratedDeriv 2 g a) a := by
    change HasDerivAt (deriv g) (iteratedDeriv (1+1) g a) a
    rw [iteratedDeriv_succ, iteratedDeriv_one]
    exact (hg'.1.differentiable (by simp) a).hasDerivAt
  have h1 (z : Fin 3 → ℝ) : fderiv ℝ F z (Pi.single 1 1) = f (z 0) * deriv g (Y z) := by
    apply jet_on_line hF
    have eqn (t : ℝ) : F (z + t • Pi.single 1 1) = f (z 0) * g (Y z + t) := by
      simp [F, jetMixed, Y, Pi.single_apply, add_assoc, add_left_comm, add_comm]
    simp_rw [eqn]
    have harg := (hasDerivAt_id' (0 : ℝ)).const_add (Y z)
    simpa [Function.comp_def] using ((hdg (Y z)).comp_of_eq 0 harg (by simp)).const_mul (f (z 0))
  have h2 (z : Fin 3 → ℝ) : fderiv ℝ F z (Pi.single 2 1) = f (z 0) * deriv g (Y z) * s (z 0) := by
    apply jet_on_line hF
    have eqn (t : ℝ) : F (z + t • Pi.single 2 1) = f (z 0) * g (Y z + t * s (z 0)) := by
      simp [F, jetMixed, Y, Pi.single_apply, add_mul, add_assoc]
    simp_rw [eqn]
    have harg := ((hasDerivAt_id' (0 : ℝ)).mul_const (s (z 0))).const_add (Y z)
    simpa [Function.comp_def, mul_assoc] using
      ((hdg (Y z)).comp_of_eq 0 harg (by simp)).const_mul (f (z 0))
  have hp (j : Fin 3) : (fun z => fderiv ℝ F z (Pi.single j 1)).HasTemperateGrowth :=
    (ContinuousLinearMap.apply ℝ ℝ (Pi.single j (1 : ℝ) : Fin 3 → ℝ)).hasTemperateGrowth.comp
      (jet_fderiv_growth hF)
  have hh (i j : Fin 3) :
      fderiv ℝ (fderiv ℝ F) x (Pi.single i 1) (Pi.single j 1) =
      fderiv ℝ (fun z => fderiv ℝ F z (Pi.single j 1)) x (Pi.single i 1) := by
    let L := ContinuousLinearMap.apply ℝ ℝ (Pi.single j (1 : ℝ) : Fin 3 → ℝ)
    have H := (L.hasFDerivAt.comp x ((jet_fderiv_growth hF).1.differentiable (by simp) x).hasFDerivAt).fderiv
    exact (congrArg (fun l : (Fin 3 → ℝ) →L[ℝ] ℝ => l (Pi.single i 1)) H).symm
  let J := fun i j : Fin 3 => fderiv ℝ (fderiv ℝ F) x (Pi.single i 1) (Pi.single j 1)
  have h01 : J 0 1 = deriv f u * deriv g u := by
    rw [show J 0 1 = _ from hh 0 1]
    apply jet_on_line (hp 1)
    simp only [h1]
    simpa [x, Y, Pi.single_apply, Function.comp_def] using
      (((hf.1.differentiable (by simp) u).hasDerivAt.comp_of_eq 0
        ((hasDerivAt_id' (0 : ℝ)).const_add u) (by simp)).mul_const (deriv g u))
  have h11 : J 1 1 = f u * iteratedDeriv 2 g u := by
    rw [show J 1 1 = _ from hh 1 1]
    apply jet_on_line (hp 1)
    simp only [h1]
    simpa [x, Y, Pi.single_apply, Function.comp_def] using
      (((hg₂ u).comp_of_eq 0 ((hasDerivAt_id' (0 : ℝ)).const_add u) (by simp)).const_mul (f u))
  have h22 : J 2 2 = f u * iteratedDeriv 2 g u * s u ^ 2 := by
    rw [show J 2 2 = _ from hh 2 2]
    apply jet_on_line (hp 2)
    simp only [h2]
    have harg := ((hasDerivAt_id' (0 : ℝ)).mul_const (s u)).const_add u
    simpa [x, Y, Pi.single_apply, Function.comp_def, pow_two, mul_assoc] using
      ((((hg₂ u).comp_of_eq 0 harg (by simp)).const_mul (f u)).mul_const (s u))
  have symm : J 1 0 = J 0 1 := (hF.1.contDiffAt (x := x)).isSymmSndFDerivAt (by simp) (Pi.single 1 1) (Pi.single 0 1)
  exact ⟨h01, symm.trans h01, h11, h22⟩

/-- Freeze the old activation and test the perturbed preactivation in the same Gaussian row. -/
private def jetPairMean (q : ℝ) (c e t : ℝ → ℝ) (f g s : ℝ → ℝ) (η : ℝ) : ℝ :=
  ∫ z, jetMixed f g s (jetFactor q (c η) (e η) (t η) *ᵥ z) ∂stdPi 3

/-- On the diagonal the three Price coefficients are ordinary one-dimensional Gaussian means. -/
private lemma jet_pair_price {q : ℝ} {c e t : ℝ → ℝ} (hq : 0 < q)
    (hcs : ∀ η, (c η)^2 ≤ q * e η) (hc : ContDiffAt ℝ 3 c 0) (he : ContDiffAt ℝ 3 e 0)
    (ht : ContDiffAt ℝ 3 t 0) (hc₀ : c 0 = q) (he₀ : e 0 = q) (ht₀ : t 0 = 0)
    (hc₁ : deriv c 0 = 0) (he₁ : deriv e 0 = 0)
    {f g s : ℝ → ℝ} (hf : f.HasTemperateGrowth) (hg : g.HasTemperateGrowth) (hs : s.HasTemperateGrowth) :
    let E := fun F => Limits.gaussAvg F q.toNNReal
    let M := jetPairMean q c e t f g s
    ContDiffAt ℝ 3 M 0 ∧ deriv M 0 = 0 ∧ iteratedDeriv 2 M 0 =
      E (fun x => deriv f x * deriv g x) * iteratedDeriv 2 c 0 +
      E (fun x => f x * iteratedDeriv 2 g x) / 2 * iteratedDeriv 2 e 0 +
      E (fun x => f x * iteratedDeriv 2 g x * s x ^ 2) / 2 * iteratedDeriv 2 (fun η => t η ^ 2) 0 := by
  let F := jetMixed f g s
  let H := fun z : Fin 3 → ℝ => Real.sqrt q * z 0
  let A := jetFactor q (c 0) (e 0) (t 0)
  have hb : q / Real.sqrt q = Real.sqrt q := by
    apply (div_eq_iff (Real.sqrt_pos.mpr hq).ne').2
    rw [Real.mul_self_sqrt hq.le]
  have hA (z : Fin 3 → ℝ) : A *ᵥ z = ![H z,H z,0] := by
    ext i
    fin_cases i <;>
      simp [A, jetFactor, firstFactor, hc₀, he₀, ht₀, hb, Real.sq_sqrt hq.le,
        Matrix.mulVec, dotProduct, Fin.sum_univ_three, H]
  let J := fun i j : Fin 3 => ∫ z, fderiv ℝ (fderiv ℝ F) (A *ᵥ z)
    (Pi.single i 1) (Pi.single j 1) ∂stdPi 3
  have diag (i j : Fin 3) (G : ℝ → ℝ) (hG : Continuous G)
      (h : ∀ x : ℝ, fderiv ℝ (fderiv ℝ F) ![x,x,0] (Pi.single i 1) (Pi.single j 1) = G x) :
      J i j = Limits.gaussAvg G q.toNNReal := by
    have hstd := Limits.gaussAvg_eq_std G hG.measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at hstd
    calc
      J i j = ∫ z, G (H z) ∂stdPi 3 := by
        apply integral_congr_ae (ae_of_all _ fun z => ?_)
        rw [hA, h]
      _ = _ := by
        rw [integral_stdPi_coord (0 : Fin 3) (hG.comp (continuous_const.mul continuous_id)).measurable]
        exact hstd.symm
  have ht₂ : (iteratedDeriv 2 g).HasTemperateGrowth := by
    change (iteratedDeriv (1+1) g).HasTemperateGrowth
    rw [iteratedDeriv_succ, iteratedDeriv_one]
    exact jet_deriv_growth (jet_deriv_growth hg)
  have hG := (jet_deriv_growth hf).1.continuous.mul (jet_deriv_growth hg).1.continuous
  have hI := hf.1.continuous.mul ht₂.1.continuous
  have hj := jet_mixed_hessian hf hg hs
  have h01 := diag 0 1 _ hG (fun x => (hj x).1)
  have h10 := diag 1 0 _ hG (fun x => (hj x).2.1)
  have h11 := diag 1 1 _ hI (fun x => (hj x).2.2.1)
  have h22 := diag 2 2 _ (hI.mul (hs.1.continuous.pow 2)) (fun x => (hj x).2.2.2)
  obtain ⟨hreg, hstat, hsec⟩ := jet_row_price hq hcs hc he ht hc₁ he₁ ht₀ (jet_mixed_growth hf hg hs)
  refine ⟨hreg, hstat, hsec.trans ?_⟩
  change (J 0 1 + J 1 0) / 2 * _ + J 1 1 / 2 * _ + J 2 2 / 2 * _ = _
  rw [h01, h10, h11, h22]
  ring

/-- Only three Leibniz terms enter the second variation of the old-readout contraction. -/
private lemma jet_product_second {f g : ℝ → ℝ} (hf : ContDiffAt ℝ 3 f 0) (hg : ContDiffAt ℝ 3 g 0) :
    iteratedDeriv 2 (fun x => f x * g x) 0 =
      iteratedDeriv 2 f 0 * g 0 + 2 * deriv f 0 * deriv g 0 + f 0 * iteratedDeriv 2 g 0 := by
  have h₂f : ContDiffAt ℝ 2 f 0 := hf.of_le (by norm_num)
  have h₂g : ContDiffAt ℝ 2 g 0 := hg.of_le (by norm_num)
  rw [iteratedDeriv_fun_mul h₂f h₂g]
  norm_num [Finset.sum_range_succ, Nat.choose, iteratedDeriv_one, iteratedDeriv_zero] <;> ring

/-- A Gaussian pair on one input reduces to the same scalar Gaussian on both sides. -/
private lemma jet_diag_pair (K : Kernel d) (ξ : Input d) {g : ℝ → ℝ} (hg : Continuous g) :
    gaussianPair K g ξ ξ = Limits.gaussAvg (fun x => g x ^ 2) (K ξ ξ).toNNReal := by
  let q := K ξ ξ
  by_cases hq : 0 < q
  · have hb : q / Real.sqrt q = Real.sqrt q := by
      apply (div_eq_iff (Real.sqrt_pos.mpr hq).ne').2
      rw [Real.mul_self_sqrt hq.le]
    have he := Limits.gaussAvg_eq_std (fun x => g x ^ 2) (hg.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at he
    change (∫ z : Fin 2 → ℝ, g (Real.sqrt q * z 0) * g (q / Real.sqrt q * z 0 +
      Real.sqrt (q - (q / Real.sqrt q)^2) * z 1) ∂stdPi 2) = _
    rw [hb, Real.sq_sqrt hq.le]
    simp only [sub_self, Real.sqrt_zero, zero_mul, add_zero, ← pow_two]
    rw [integral_stdPi_coord (0 : Fin 2) (((hg.comp (continuous_const.mul continuous_id)).pow 2).measurable)]
    exact he.symm
  · have hn : K ξ ξ ≤ 0 := le_of_not_gt hq
    simp [gaussianPair, Real.sqrt_eq_zero_of_nonpos hn, Real.toNNReal_eq_zero.mpr hn,
      Limits.gaussAvg, pow_two]

/-- Old and new rows agree at zero learning rate, including their slope contraction. -/
private lemma jet_layer_origin (N : Network k d) (hφ : PaperMap N.act) (ξ : Input d)
    (w : ℝ) (l : Layer k) (v : ℝ → FirstMoments) (a : Variation → ℝ)
    (hv : MomentJet w (featureCov N.act l.val ξ ξ) v a) :
    let q' := featureCov N.act (l.val + 1) ξ ξ
    let u := firstLayerMoments N ξ 0 l (v 0)
    0 < q' ∧ u.energyX = q' ∧ u.overlap = q' ∧ u.slopeOverlap = layerTests N.act ξ w l .slope ∧
      oldReadout u =
      advanceVariation N.param (layerTests N.act ξ w) l a .oldValue := by
  let q := featureCov N.act l.val ξ ξ
  have hq : 0 < q := hv.variance_pos
  have hφg := jet_activation_growth hφ
  have hb : q / Real.sqrt q = Real.sqrt q := by
    apply (div_eq_iff (Real.sqrt_pos.mpr hq).ne').2
    rw [Real.mul_self_sqrt hq.le]
  have diag (g : ℝ → ℝ) (hg : Continuous g) :
      (∫ z : Fin 3 → ℝ, g (Real.sqrt q * z 0)^2 ∂stdPi 3) =
          Limits.gaussAvg (fun x => g x^2) q.toNNReal := by
    have he := Limits.gaussAvg_eq_std (fun x => g x ^ 2) (hg.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at he
    rw [integral_stdPi_coord (0 : Fin 3) (((hg.comp (continuous_const.mul continuous_id)).pow 2).measurable)]
    exact he.symm
  have hnext : featureCov N.act (l.val+1) ξ ξ =
      Limits.gaussAvg (fun x => N.act x ^ 2) q.toNNReal :=
    jet_diag_pair (featureCov N.act l.val) ξ hφg.1.continuous
  have hpos : 0 < Limits.gaussAvg (fun x => N.act x ^ 2) q.toNNReal := by
    have hne : ∃ x, N.act x ≠ 0 := by
      rcases hφ with h | ⟨σ, hσ, h⟩
      · rw [h]; exact GenX.tanh_ne_zero_somewhere
      · refine ⟨0, ?_⟩
        rw [h]
        simp only [sigmaGelu, zero_mul, zero_div, ne_eq, zero_add, zero_pow (by decide : 2 ≠ 0),
          neg_zero, Real.exp_zero, mul_one]
        positivity
    have hlift : (fun z : Fin 1 → ℝ => N.act (z 0)).HasTemperateGrowth := hφg.comp
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0).hasTemperateGrowth
    obtain ⟨C, m, hbnd⟩ := jet_smooth_growth hlift
    refine Limits.gaussAvg_sq_pos hφg.1.continuous (C := C) (p := m) ?_ hne (Real.toNNReal_pos.mpr hq).ne'
    intro x
    simpa [Real.norm_eq_abs] using (hbnd.2 (fun _ : Fin 1 => x)).1
  have hc : (v 0).overlap = q := hv.overlap_zero
  have he : (v 0).energyX = q := hv.post_zero
  dsimp only
  rw [hnext]
  refine ⟨hpos, ?_, ?_, ?_, ?_⟩
  all_goals simp only [firstLayerMoments, ← show q = featureCov N.act l.val ξ ξ from rfl,
    he, hc, hb, Real.sq_sqrt hq.le, sub_self, Real.sqrt_zero, zero_mul, add_zero,
    oldReadout, advanceVariation, layerTests, frozenTests, ← pow_two, diag N.act hφg.1.continuous,
    diag (deriv N.act) (jet_deriv_growth hφg).1.continuous,
    show (v 0).beta * (v 0).slopeOverlap = a .oldValue from hv.value]

/-- Cauchy–Schwarz preserves feasibility of the feature Gram at every learning rate. -/
private lemma jet_layer_feasible (N : Network k d) (hφ : PaperMap N.act) (ξ : Input d)
    (η : ℝ) (l : Layer k) (v : FirstMoments) (hvar : 0 < featureCov N.act l.val ξ ξ) :
    let u := firstLayerMoments N ξ η l v
    u.overlap ^ 2 ≤ featureCov N.act (l.val + 1) ξ ξ * u.energyX := by
  let q := featureCov N.act l.val ξ ξ
  let a := Real.sqrt q
  let b := v.overlap / a
  let s := Real.sqrt (v.energyX - b ^ 2)
  let t := η * (firstLayerMoments N ξ η l v).beta * Real.sqrt (firstBackVar N ξ l)
  let H := fun z : Fin 3 → ℝ => a * z 0
  let Y := fun z : Fin 3 → ℝ => b * z 0 + s * z 1 + t * z 2 * deriv N.act (H z)
  let X := fun z => N.act (H z)
  let Z := fun z => N.act (Y z)
  have hact := jet_activation_growth hφ
  have coord (i : Fin 3) : (fun z : Fin 3 → ℝ => z i).HasTemperateGrowth :=
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i).hasTemperateGrowth
  have hH : H.HasTemperateGrowth := (Function.HasTemperateGrowth.const a).mul (coord 0)
  have hX : X.HasTemperateGrowth := hact.comp hH
  have hZ : Z.HasTemperateGrowth := hact.comp
    ((((Function.HasTemperateGrowth.const b).mul (coord 0)).add
      ((Function.HasTemperateGrowth.const s).mul (coord 1))).add
      (((Function.HasTemperateGrowth.const t).mul (coord 2)).mul ((jet_deriv_growth hact).comp hH)))
  have hi {g : (Fin 3 → ℝ) → ℝ} (hg : g.HasTemperateGrowth) : Integrable g (stdPi 3) := by
    obtain ⟨p, C, hp⟩ := hg.2 0
    exact integrable_stdPi_of_growth hg.1.continuous.aestronglyMeasurable
      (C := C) (r := p) fun z => by simpa only [norm_iteratedFDeriv_zero, Real.norm_eq_abs] using hp z
  have hxx : Integrable (fun z => X z^2) (stdPi 3) := hi (hX.pow 2)
  have hzz : Integrable (fun z => Z z^2) (stdPi 3) := hi (hZ.pow 2)
  have mx : MemLp X 2 (stdPi 3) := (memLp_two_iff_integrable_sq hX.1.continuous.aestronglyMeasurable).2 hxx
  have mz : MemLp Z 2 (stdPi 3) := (memLp_two_iff_integrable_sq hZ.1.continuous.aestronglyMeasurable).2 hzz
  have hcs := AbsInt.integral_mul_le_sqrt (fun z => abs_nonneg (X z)) (fun z => abs_nonneg (Z z)) mx.abs mz.abs
  have hb : |∫ z, X z * Z z ∂stdPi 3| ≤ Real.sqrt (∫ z, X z ^ 2 ∂stdPi 3) *
      Real.sqrt (∫ z, Z z ^ 2 ∂stdPi 3) := by
    apply abs_integral_le_integral_abs.trans
    simpa only [abs_mul, sq_abs] using hcs
  have hsq := pow_le_pow_left₀ (abs_nonneg _) hb 2
  rw [sq_abs, mul_pow, Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _),
    Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)] at hsq
  have hq : (∫ z, X z ^ 2 ∂stdPi 3) = featureCov N.act (l.val + 1) ξ ξ := by
    rw [featureCov, jet_diag_pair _ _ hact.1.continuous]
    have hstd := Limits.gaussAvg_eq_std (fun x => N.act x^2) (hact.1.continuous.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hvar.le] at hstd
    change (∫ z : Fin 3 → ℝ, N.act (a * z 0)^2 ∂stdPi 3) = _
    rw [integral_stdPi_coord (0 : Fin 3)
      (((hact.1.continuous.comp (continuous_const.mul continuous_id)).pow 2).measurable)]
    exact hstd.symm
  rw [hq] at hsq
  exact hsq

/-- One Price differentiation step at a possibly rank-one forward covariance [MP:891–957]. -/
private theorem gaussian_layer_jet (N : Network k d) (hφ : PaperMap N.act) (ξ : Input d)
    (w : ℝ) (l : Layer k) (v : ℝ → FirstMoments) (a : Variation → ℝ)
    (hv : MomentJet w (featureCov N.act l.val ξ ξ) v a) :
    MomentJet w (featureCov N.act (l.val + 1) ξ ξ)
      (fun η => firstLayerMoments N ξ η l (v η))
      (advanceVariation N.param (layerTests N.act ξ w) l a) := by
  let q := featureCov N.act l.val ξ ξ
  let c := fun η => (v η).overlap
  let e := fun η => (v η).energyX
  let o := fun η => oldReadout (v η)
  let β := fun η => (if N.param.layerR l = 0 then -c η else 0) + o η
  let B := firstBackVar N ξ l
  let t := fun η : ℝ => η * β η * Real.sqrt B
  let u := fun η => firstLayerMoments N ξ η l (v η)
  let s := deriv N.act
  let T := layerTests (k := k) N.act ξ w
  let D := β 0 ^ 2 * B
  have hφg := jet_activation_growth hφ
  have hs := jet_deriv_growth hφg
  have hc : ContDiffAt ℝ 3 c 0 := hv.regular FirstMoments.overlap (by simp)
  have he : ContDiffAt ℝ 3 e 0 := hv.regular FirstMoments.energyX (by simp)
  have ho : ContDiffAt ℝ 3 o 0 := hv.regular oldReadout (by simp)
  have hc₁ : deriv c 0 = 0 := hv.stationary FirstMoments.overlap (by simp)
  have he₁ : deriv e 0 = 0 := hv.stationary FirstMoments.energyX (by simp)
  have ho₁ : deriv o 0 = 0 := hv.stationary oldReadout (by simp)
  have hc₂ : iteratedDeriv 2 c 0 = a .overlap := hv.overlap
  have he₂ : iteratedDeriv 2 e 0 = a .post := hv.post
  have hβ₀ : β 0 = (if N.param.layerR l = 0 then -(T l .variance) else 0) + a .oldValue := by
    simp only [β, o, c, hv.overlap_zero, hv.value, T, layerTests, frozenTests]
  have hβ : ContDiffAt ℝ 3 β 0 ∧ deriv β 0 = 0 ∧
      w * iteratedDeriv 2 β 0 =
        (if N.param.layerR l = 0 then -(T l .weight * a .overlap) else 0) + a .oldSecond := by
    by_cases h : N.param.layerR l = 0
    · have eqn : β = fun η => o η - c η := funext fun η => by simp [β, h] <;> ring
      rw [eqn, if_pos h]
      refine ⟨ho.sub hc, ?_, ?_⟩
      · simpa only [ho₁, hc₁, sub_zero] using
          ((ho.differentiableAt (by norm_num)).hasDerivAt.sub (hc.differentiableAt (by norm_num)).hasDerivAt).deriv
      · have hsub : iteratedDeriv 2 (fun η => o η - c η) 0 =
            iteratedDeriv 2 o 0 - iteratedDeriv 2 c 0 :=
          iteratedDeriv_sub (ho.of_le (by norm_num)) (hc.of_le (by norm_num))
        rw [hsub, mul_sub, hc₂, show w * iteratedDeriv 2 o 0 = _ from hv.oldSecond]
        change a .oldSecond - w * a .overlap = -(w * a .overlap) + a .oldSecond
        ring
    · have eqn : β = o := funext fun η => by simp only [β, if_neg h, zero_add]
      rw [eqn, if_neg h, zero_add]
      exact ⟨ho, ho₁, hv.oldSecond⟩
  have hB : B = ∏ j : Layer k, if l < j then T j .slope else 1 := by
    unfold B firstBackVar
    apply Finset.prod_congr rfl
    intro j _
    split_ifs
    · exact jet_diag_pair (featureCov N.act j.val) ξ hs.1.continuous
    · rfl
  have hB₀ : 0 ≤ B := by
    rw [hB]
    apply Finset.prod_nonneg
    intro j _
    split_ifs
    · exact integral_nonneg fun _ => sq_nonneg _
    · exact zero_le_one
  have ht : ContDiffAt ℝ 3 t 0 := (contDiffAt_id.mul hβ.1).mul contDiffAt_const
  have ht₀ : t 0 = 0 := by simp [t]
  have ht₁ : deriv t 0 = β 0 * Real.sqrt B := by
    simpa only [one_mul, zero_mul, add_zero, id_eq] using
      (((hasDerivAt_id' (0 : ℝ)).mul (hβ.1.differentiableAt (by norm_num)).hasDerivAt).mul_const
        (Real.sqrt B)).deriv
  -- The half in Price's identity contracts this 2D to D in the nonlinear terms [MP:918–957].
  have ht₂ : iteratedDeriv 2 (fun η => t η^2) 0 = 2 * D := by
    simp only [pow_two, jet_product_second ht ht, ht₀, ht₁, zero_mul, mul_zero, zero_add, add_zero]
    dsimp only [D]
    nlinarith only [show (β 0)^2 * (Real.sqrt B)^2 = (β 0)^2 * B by rw [Real.sq_sqrt hB₀]]
  have pair (f g : ℝ → ℝ) (hf : f.HasTemperateGrowth) (hg : g.HasTemperateGrowth) :=
    jet_pair_price (q := q) (c := c) (e := e) (t := t) hv.variance_pos hv.feasible hc he ht
      hv.overlap_zero hv.post_zero ht₀ hc₁ he₁ hf hg hs
  have pair_eq (f g : ℝ → ℝ) (η : ℝ) :
      jetPairMean q c e t f g s η =
        ∫ z : Fin 3 → ℝ, f (Real.sqrt q * z 0) * g
          (c η / Real.sqrt q * z 0 + Real.sqrt (e η - (c η / Real.sqrt q)^2) * z 1 +
            t η * z 2 * s (Real.sqrt q * z 0)) ∂stdPi 3 := by
    unfold jetPairMean
    apply integral_congr_ae (ae_of_all _ fun z => ?_)
    simp [jetMixed, jetFactor, firstFactor, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  have hpre := pair (fun _ => 1) (fun x => x^2) (.const 1) (Function.HasTemperateGrowth.id'.pow 2)
  have hpost := pair (fun _ => 1) (fun x => N.act x ^ 2) (.const 1) (hφg.pow 2)
  have hcross := pair N.act N.act hφg hφg
  have hslope := pair s s hs hs
  have preEq : jetPairMean q c e t (fun _ => 1) (fun x => x^2) s = fun η => (u η).energyH := by
    funext η
    simp only [pair_eq, one_mul] <;> rfl
  have postEq : jetPairMean q c e t (fun _ => 1) (fun x => N.act x^2) s = fun η => (u η).energyX := by
    funext η
    simp only [pair_eq, one_mul] <;> rfl
  have crossEq : jetPairMean q c e t N.act N.act s = fun η => (u η).overlap := by
    funext η
    exact pair_eq _ _ _
  let S := fun η => (u η).slopeOverlap
  have slopeEq : jetPairMean q c e t s s s = S := funext fun η => pair_eq _ _ η
  dsimp only at hpre hpost hcross hslope
  rw [preEq] at hpre
  rw [postEq] at hpost
  rw [crossEq] at hcross
  rw [slopeEq] at hslope
  obtain ⟨hq', hpost₀, hcross₀, hS₀, hold₀⟩ := jet_layer_origin N hφ ξ w l v a hv
  have hS : S 0 = T l .slope := hS₀
  have s' : deriv s = iteratedDeriv 2 N.act := by
    change deriv (deriv N.act) = iteratedDeriv (1+1) N.act
    rw [iteratedDeriv_succ, iteratedDeriv_one]
  have s'' : iteratedDeriv 2 s = iteratedDeriv 3 N.act := (iteratedDeriv_succ' (n := 2) (f := N.act)).symm
  have hs₂ : w * iteratedDeriv 2 S 0 =
      T l .slopeNoise * D + T l .slopeVar * a .post + T l .slopeCross * a .overlap := by
    rw [hslope.2.2, hc₂, he₂, ht₂, s', s'']
    have hnoise : (fun x => s x * iteratedDeriv 3 N.act x * s x^2) =
        fun x => iteratedDeriv 3 N.act x * s x^3 := funext fun x => by ring
    rw [hnoise]
    simp only [← pow_two, T, layerTests, frozenTests, s, q]
    ring
  have holdEq : (fun η => oldReadout (u η)) = fun η => β η * S η := rfl
  have holdReg : ContDiffAt ℝ 3 (fun η => oldReadout (u η)) 0 := hβ.1.mul hslope.1
  have hold₁ : deriv (fun η => oldReadout (u η)) 0 = 0 := by
    rw [holdEq]
    simpa only [hβ.2.1, hslope.2.1, zero_mul, mul_zero, add_zero] using
      ((hβ.1.differentiableAt (by norm_num)).hasDerivAt.mul
        (hslope.1.differentiableAt (by norm_num)).hasDerivAt).deriv
  have hD : D = ((if N.param.layerR l = 0 then -(T l .variance) else 0) + a .oldValue)^2 *
      ∏ j : Layer k, if l < j then T j .slope else 1 := by
    rw [← hB, ← hβ₀]
  refine ⟨hq', hpost₀, hcross₀, fun η => jet_layer_feasible N hφ ξ η l (v η) hv.variance_pos,
    hold₀, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro f hf
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hf
    rcases hf with rfl | rfl | rfl | rfl
    exacts [hpre.1, hpost.1, hcross.1, holdReg]
  · intro f hf
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hf
    rcases hf with rfl | rfl | rfl
    exacts [hpost.2.1, hcross.2.1, hold₁]
  · change iteratedDeriv 2 (fun η => (u η).energyH) 0 = a .post + 2 * _ * T l .slope
    rw [← hD, hpre.2.2, ht₂, hc₂, he₂]
    have hsq : iteratedDeriv 2 (fun x : ℝ => x^2) = fun _ => 2 := by
      change iteratedDeriv (1+1) (fun x : ℝ => x^2) = _
      rw [iteratedDeriv_succ, iteratedDeriv_one, show deriv (fun x : ℝ => x^2) = fun x => 2*x from
        funext fun x => by simpa using (hasDerivAt_pow 2 x).deriv]
      exact funext fun x => by simpa using ((hasDerivAt_id' x).const_mul 2).deriv
    simp only [hsq, deriv_const, zero_mul, one_mul, Limits.gaussAvg, integral_zero, zero_add,
      integral_const, probReal_univ, one_smul, integral_const_mul, T, layerTests, frozenTests, s, q]
    ring
  · change iteratedDeriv 2 (fun η => (u η).energyX) 0 = T l .energyVar * a .post + T l .energyNoise * _
    rw [← hD, hpost.2.2, ht₂, hc₂, he₂]
    simp only [deriv_const, zero_mul, one_mul, Limits.gaussAvg, integral_zero, zero_add,
      T, layerTests, frozenTests, s, q]
    ring
  · change iteratedDeriv 2 (fun η => (u η).overlap) 0 = T l .overlapVar * a .post +
      T l .overlapNoise * _ + T l .slope * a .overlap
    rw [← hD, hcross.2.2, ht₂, hc₂, he₂]
    simp only [T, layerTests, frozenTests, s, q, ← pow_two]
    ring
  · rw [holdEq, jet_product_second hβ.1 hslope.1]
    simp only [hβ.2.1, hslope.2.1, mul_zero, zero_mul, add_zero]
    calc
      _ = (w * iteratedDeriv 2 β 0) * S 0 + β 0 * (w * iteratedDeriv 2 S 0) := by ring
      _ = _ := by rw [hβ.2.2, hS, hs₂, hD, hβ₀] <;> rfl

end GaussianJet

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
      refine ⟨hq, rfl, rfl, fun _ => ?_, ?_, fun f _ => by simp only [v]; exact contDiffAt_const, fun _ _ => ?_,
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
      refine (((GenX.hasDerivAt_tanh x).pow 2).deriv).trans ?_
      norm_num [s, u]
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
  · have hm : Measurable (fun x : ℝ => u (Real.sqrt q * x) ^ 2) :=
      ((hu.comp (continuous_const.mul continuous_id)).pow 2).measurable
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
    exact integral_nonpos fun x => by
      dsimp only [Pi.zero_apply]
      nlinarith only [mul_nonneg (sq_nonneg (u x)) (hs₀ x)]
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
  · have h := hσ.div hq.sqrt (Real.sqrt_pos.mpr hv).ne'
    rw [zero_div] at h
    exact h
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
    rw [zero_div] at h
    exact h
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
  have hm : Measurable (fun x : ℝ => sigmaGelu σ (a σ * x) ^ 2) :=
    ((hc.comp (continuous_const.mul continuous_id)).pow 2).measurable
  change q σ * (∫ x, sigmaGelu (σ / a σ) x ^ 2 ∂gaussianReal 0 1) =
    ∫ z : Fin 2 → ℝ, sigmaGelu σ (a σ * z 0) ^ 2 ∂stdPi 2
  rw [integral_stdPi_coord (0 : Fin 2) hm, ← integral_const_mul]
  apply integral_congr_ae
  apply ae_of_all
  intro x
  change q σ * sigmaGelu (σ / Real.sqrt (q σ)) x ^ 2 = sigmaGelu σ (Real.sqrt (q σ) * x) ^ 2
  rw [(gelu_scale_tests hσ' (Real.sqrt_pos.mpr hq') x).2.1, mul_pow, Real.sq_sqrt hq'.le]

open private hasDerivAt_geluSlope continuous_geluSlope geluSlope_pow_norm_le geluDensity_le
  from TensorEngine.Proofs.TP4Class.Analytic.Activation

/-- The unit-scale second derivative is the density of a Gaussian of variance one half. -/
private lemma gelu_half_pdf (y : ℝ) :
    gaussianPDFReal 0 (1 / 2) y = geluDensity 1 y := by
  simp only [gaussianPDFReal, geluDensity, sub_zero, div_one, one_mul]
  rw [show ((1 / 2 : NNReal) : ℝ) = 1 / 2 by norm_num]
  rw [show 2 * Real.pi * (1 / 2) = Real.pi by ring,
    show (2 : ℝ) * (1 / 2) = 1 by norm_num, div_one]
  ring

/-- Rescale the third derivative before taking the limit of the input Gaussian density. -/
private lemma gelu_boundary_rescale {σ r : ℝ} (hσ : 0 < σ) (hr : 0 < r) (j : ℕ) :
    σ * Limits.gaussAvg (fun x => iteratedDeriv 3 (sigmaGelu σ) x * geluSlope σ x ^ j)
        r.toNNReal =
      (-2 / Real.sqrt (2 * Real.pi * r)) * ∫ y,
        y * geluSlope 1 y ^ j * Real.exp (-(σ * y) ^ 2 / (2 * r)) ∂gaussianReal 0 (1/2) := by
  have hd (y : ℝ) : iteratedDeriv 3 (sigmaGelu σ) (σ * y) =
      -2 * y / σ ^ 2 * geluDensity 1 y := by
    change iteratedDeriv (2 + 1) (sigmaGelu σ) (σ * y) = _
    rw [iteratedDeriv_succ, iteratedDeriv_two_sigmaGelu hσ]
    have he := (((((hasDerivAt_id' (σ * y)).div_const σ).pow 2).neg.exp).div_const
      (σ * Real.sqrt Real.pi)).deriv
    change deriv (fun x : ℝ => Real.exp (-(x / σ) ^ 2) / (σ * Real.sqrt Real.pi)) (σ * y) = _
    refine he.trans ?_
    have hy : σ * y / σ = y := by field_simp [hσ.ne'] <;> ring
    simp only [geluDensity, div_one, one_mul, Pi.pow_apply, Pi.neg_apply, id_eq,
      hy]
    norm_num <;> field_simp [hσ.ne', (Real.sqrt_pos.mpr Real.pi_pos).ne'] <;> ring
  have hs (y : ℝ) : geluSlope σ (σ * y) = geluSlope 1 y := by
    unfold geluSlope
    congr 1
    field_simp [hσ.ne'] <;> ring
  let F := fun x => gaussianPDFReal 0 r.toNNReal x *
    (iteratedDeriv 3 (sigmaGelu σ) x * geluSlope σ x ^ j)
  calc
    _ = σ ^ 2 * ∫ y, F (σ * y) := by
      rw [Measure.integral_comp_mul_left, Limits.gaussAvg,
        integral_gaussianReal_eq_integral_smul (Real.toNNReal_pos.mpr hr).ne']
      simp only [F, smul_eq_mul, abs_inv, abs_of_pos hσ]
      field_simp [hσ.ne'] <;> ring
    _ = _ := by
      rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1/2 : NNReal) ≠ 0),
        ← integral_const_mul, ← integral_const_mul]
      apply integral_congr_ae (ae_of_all _ fun y => ?_)
      simp only [F, hd, hs, gelu_half_pdf, smul_eq_mul]
      simp only [gaussianPDFReal, sub_zero,
        Real.coe_toNNReal _ hr.le]
      field_simp [hσ.ne'] <;> ring

/-- Stein's identity changes the remaining slope power into a variance-one-quarter average. -/
private lemma gelu_boundary_moment (j : ℕ) :
    (∫ y, y * geluSlope 1 y ^ (j + 1) ∂gaussianReal 0 (1/2)) =
      (1/2 : ℝ) * (j + 1 : ℕ) * (Real.sqrt (Real.pi / 2) / Real.pi) *
        Limits.gaussAvg (fun y => geluSlope 1 y ^ j) (1/4) := by
  let n : ℝ := ((j + 1 : ℕ) : ℝ)
  let K := Real.sqrt (Real.pi / 2) / Real.pi
  have hn : 0 ≤ n := Nat.cast_nonneg _
  have hd (y : ℝ) : HasDerivAt (fun x => geluSlope 1 x ^ (j + 1))
      (n * (geluSlope 1 y ^ j * geluDensity 1 y)) y := by
    simpa only [n, Nat.add_sub_cancel, mul_assoc] using
      (hasDerivAt_geluSlope zero_lt_one y).pow (j + 1)
  have hD (y : ℝ) : |geluDensity 1 y| ≤ 1 / Real.sqrt Real.pi := by
    simpa only [one_mul] using geluDensity_le zero_lt_one y
  have hJ (m : ℕ) (y : ℝ) : |geluSlope 1 y ^ m| ≤ 1 := by
    simpa only [Real.norm_eq_abs] using geluSlope_pow_norm_le 1 y m
  have hC : 1 ≤ 1 + n * (1 / Real.sqrt Real.pi) :=
    le_add_of_nonneg_right (mul_nonneg hn (by positivity))
  have h := stein_gaussianReal (1/2) hd (q := 0) (C := 1 + n * (1 / Real.sqrt Real.pi))
    (fun y => by simpa only [pow_zero, mul_one] using (hJ (j + 1) y).trans hC)
    (fun y => by
      simp only [pow_zero, mul_one, abs_mul, abs_of_nonneg hn]
      calc
        _ ≤ n * (1 * (1 / Real.sqrt Real.pi)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul (hJ j y) (hD y) (abs_nonneg _) zero_le_one) hn
        _ ≤ _ := by rw [one_mul]; linarith)
  have hprod (y : ℝ) : gaussianPDFReal 0 (1/2) y * geluDensity 1 y =
      K * gaussianPDFReal 0 (1/4) y := by
    rw [gelu_half_pdf]
    simp only [K, geluDensity, gaussianPDFReal, div_one, one_mul, sub_zero]
    rw [show ((1 / 4 : NNReal) : ℝ) = 1 / 4 by norm_num]
    rw [show 2 * Real.pi * (1/4) = Real.pi / 2 by ring,
      show -y ^ 2 / (2 * (1/4 : ℝ)) = -y ^ 2 + -y ^ 2 by ring, Real.exp_add]
    rw [div_mul_div_comm, Real.mul_self_sqrt Real.pi_pos.le]
    field_simp [Real.pi_pos.ne', (Real.sqrt_pos.mpr (by positivity : 0 < Real.pi / 2)).ne'] <;> ring
  have htilt : (∫ y, geluSlope 1 y ^ j * geluDensity 1 y ∂gaussianReal 0 (1/2)) =
      K * Limits.gaussAvg (fun y => geluSlope 1 y ^ j) (1/4) := by
    rw [Limits.gaussAvg, integral_gaussianReal_eq_integral_smul (by norm_num : (1/2 : NNReal) ≠ 0),
      integral_gaussianReal_eq_integral_smul (by norm_num : (1/4 : NNReal) ≠ 0), ← integral_const_mul]
    apply integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [smul_eq_mul]
    linear_combination geluSlope 1 y ^ j * hprod y
  rw [h, integral_const_mul, htilt]
  rw [show ((1 / 2 : NNReal) : ℝ) = 1 / 2 by norm_num]
  dsimp only [K, n]
  ring

/-- After the boundary change of variables the moving exponential is bounded by one. -/
private lemma gelu_boundary_power (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) (j : ℕ) :
    Tendsto (fun σ => σ * Limits.gaussAvg (fun x =>
      iteratedDeriv 3 (sigmaGelu σ) x * geluSlope σ x ^ (j + 1)) (q σ).toNNReal)
      (𝓝[>] 0) (𝓝 (-((j + 1 : ℕ) : ℝ) * (1 / (Real.pi * Real.sqrt (4 * v))) *
        Limits.gaussAvg (fun y => geluSlope 1 y ^ j) (1/4))) := by
  let f := fun y => y * geluSlope 1 y ^ (j + 1)
  let e := fun σ y => Real.exp (-(σ * y) ^ 2 / (2 * q σ))
  have hσ : Tendsto (fun σ : ℝ => σ) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have hpt (y : ℝ) : Tendsto (fun σ => e σ y) (𝓝[>] 0) (𝓝 1) := by
    simpa [e] using (Real.continuous_exp.continuousAt.tendsto.comp
      ((((hσ.mul_const y).pow 2).neg).div (hq.const_mul 2) (by positivity : 2 * v ≠ 0)))
  have hc : Continuous f := continuous_id.mul ((continuous_geluSlope 1).pow _)
  have hi := tendsto_integral_filter_of_dominated_convergence (μ := gaussianReal 0 (1/2))
    (F := fun σ y => f y * e σ y) (f := f) (fun y => (1 + |y|) ^ 1)
    (Eventually.of_forall fun σ => (hc.mul (by dsimp only [e]; fun_prop)).aestronglyMeasurable)
    (by
      filter_upwards [hq.eventually_const_lt hv] with σ h
      apply ae_of_all _ fun y => ?_
      have he : e σ y ≤ 1 := by
        rw [← Real.exp_zero]
        exact Real.exp_le_exp.mpr (div_nonpos_of_nonpos_of_nonneg
          (neg_nonpos.mpr (sq_nonneg _)) (by positivity))
      simp only [f, e, Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _), pow_one]
      calc
        _ ≤ |y| * |geluSlope 1 y ^ (j + 1)| :=
          mul_le_of_le_one_right (by positivity) he
        _ ≤ |y| := mul_le_of_le_one_right (abs_nonneg _) (by
          simpa only [Real.norm_eq_abs] using geluSlope_pow_norm_le 1 y (j+1))
        _ ≤ _ := le_add_of_nonneg_left zero_le_one)
    (Limits.integrable_one_add_abs_pow 1 (1/2))
    (ae_of_all _ fun y => by simpa only [mul_one] using (hpt y).const_mul (f y))
  have hden := (hq.const_mul (2 * Real.pi)).sqrt
  have hcoef : Tendsto (fun σ => -2 / Real.sqrt (2 * Real.pi * q σ)) (𝓝[>] 0)
      (𝓝 (-2 / Real.sqrt (2 * Real.pi * v))) := tendsto_const_nhds.div hden (by positivity)
  have hs : Real.sqrt (2 * Real.pi * v) = Real.sqrt (Real.pi/2) * Real.sqrt (4*v) := by
    rw [← Real.sqrt_mul (by positivity : 0 ≤ Real.pi/2)]
    congr 1 <;> ring
  have hval : (-2 / Real.sqrt (2 * Real.pi * v)) * (∫ y, f y ∂gaussianReal 0 (1/2)) =
      -((j + 1 : ℕ) : ℝ) * (1 / (Real.pi * Real.sqrt (4*v))) *
        Limits.gaussAvg (fun y => geluSlope 1 y ^ j) (1/4) := by
    dsimp only [f]
    rw [gelu_boundary_moment, hs]
    field_simp [(Real.sqrt_pos.mpr (by positivity : 0 < Real.pi/2)).ne',
      (Real.sqrt_pos.mpr (by positivity : 0 < 4*v)).ne', Real.pi_pos.ne'] <;> ring
  rw [← hval]
  refine (hcoef.mul hi).congr' ?_
  filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0),
    hq.eventually_const_lt hv] with σ hpos hr
  exact (gelu_boundary_rescale hpos hr (j + 1)).symm

/-- Weighted third-derivative integrals in the shrinking smoothing region [MP:978–990]. -/
private theorem gelu_boundary_limits (q : ℝ → ℝ) {v : ℝ} (hv : 0 < v)
    (hq : Tendsto q (𝓝[>] 0) (𝓝 v)) (t : GaussianTest)
    (ht : t = .slopeVar ∨ t = .slopeNoise) :
    Tendsto (fun σ => frozenTests (sigmaGelu σ) (q σ) σ t) (𝓝[>] 0) (𝓝 (geluLimitTests v t)) := by
  have hp : ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ := eventually_mem_nhdsWithin
  have hs {σ : ℝ} (h : 0 < σ) : deriv (sigmaGelu σ) = geluSlope σ :=
    funext fun x => (hasDerivAt_sigmaGelu h x).deriv
  rcases ht with rfl | rfl
  · have h := (gelu_boundary_power q hv hq 0).div_const 2
    simp only [Nat.zero_add, Nat.cast_one, pow_zero, pow_one, Limits.gaussAvg,
      integral_const, probReal_univ, one_smul, neg_one_mul, mul_one] at h
    refine h.congr' ?_
    filter_upwards [hp] with σ hσ
    simp only [frozenTests, hs hσ, Limits.gaussAvg, mul_comm]
  · have h := gelu_boundary_power q hv hq 2
    norm_num only [Nat.reduceAdd, Nat.cast_ofNat] at h
    simp only [geluSlope, div_one] at h
    refine h.congr' ?_
    filter_upwards [hp] with σ hσ
    simp only [frozenTests, hs hσ, geluSlope]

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
      change |Ops.normCdf (Real.sqrt 2 * x)| ≤ 1 * (1 + |x| ^ 0)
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
      beta_reduce at hx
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
  have hs : Real.sqrt q ^ 2 = q := Real.sq_sqrt hq.le
  simp only [hb, hs, sub_self, Real.sqrt_zero, zero_mul, add_zero, ← pow_two]
  rfl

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
  rw [iteratedDeriv_fun_mul (f := fun x : ℝ => x) contDiffAt_id hg]
  norm_num [Finset.sum_range_succ, iteratedDeriv_fun_id, Nat.choose]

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
  · have hfun : firstLogit N 1 = fun η => η * (old η - cross η) := by
      funext η
      simp only [firstLogit, N, model, if_pos hinit, if_pos hu, old, cross, oldReadout, v]
    rw [hfun]
    refine ⟨contDiffAt_id.mul (hO.sub hC), ?_⟩
    have hO₂ : ContDiffAt ℝ 2 old 0 := hO.of_le (by norm_num)
    have hC₂ : ContDiffAt ℝ 2 cross 0 := hC.of_le (by norm_num)
    have hsub : iteratedDeriv 2 (fun η => old η - cross η) 0 =
        iteratedDeriv 2 old 0 - iteratedDeriv 2 cross 0 := iteratedDeriv_sub hO₂ hC₂
    rw [cubic_rate_mul (g := fun η => old η - cross η) (hO.sub hC), hsub]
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
