import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.TP4Class.Analytic.Kernel
import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Stability
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs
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
        rw [firstReuseGain, Fin.cases_succ, first_reverse_moment N hφ ξ η j.castSucc]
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
    exact (tendsto_rpow_neg_atTop (lt_of_le_of_ne he hz.symm)).comp tendsto_natCast_atTop_atTop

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
  have haa' : a * a = q := by simpa only [pow_two] using haa
  have hba : b * a = c := (mul_comm _ _).trans hab
  have hfactor : firstFactor q c e v =
      ![![a, 0, 0], ![b, Real.sqrt (e - b ^ 2), 0], ![0, 0, Real.sqrt v]] := rfl
  rw [hfactor]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_three, haa', hab, hba, hbb, hvv]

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
    simpa [firstTest, firstRow, energy, firstLayerMoments, firstBackVar, vector,
      Training.gram, pow_two] using h
  | post =>
    have h := H _ (ha.mul ha)
    dsimp only [firstGaussian] at h
    rw [firstMoments_unfold N ξ η l] at h ⊢
    simpa [firstTest, firstRow, energy, firstLayerMoments, firstBackVar, vector,
      Weights.x, Training.gram, pow_two] using h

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

/-- A positive second variation of the executed limit energy [MP:918–969, 992–1002, 1053–1062]. -/
theorem first_energy_curvature (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∃ ξ : Input d, ξ ≠ 0 ∧ ∀ kind,
      let F := fun η => energy kind (firstMoments (model p d φ) ξ η l)
      ContDiffAt ℝ 2 F 0 ∧ 0 < iteratedDeriv 2 F 0 := by
  sorry

/-- The cubic coefficient includes the product-rule factor three [MP:1019, 1073]. -/
theorem first_logit_cubic (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight) (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∃ ξ : Input d, ξ ≠ 0 ∧
      ContDiffAt ℝ 3 (firstLogit (model p d φ) ξ) 0 ∧ iteratedDeriv 3 (firstLogit (model p d φ) ξ) 0 ≠ 0 := by
  sorry

end TensorEngine.TP4Class.Analytic
