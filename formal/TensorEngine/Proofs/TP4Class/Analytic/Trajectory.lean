import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.TP4Class.Classification
import TensorEngine.OpsReal
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Tactic.Ring

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Programs

abbrev Input (d : ℕ) := Fin d → ℝ
abbrev Layer (k : ℕ) := Fin (k + 1)

/-- Labels are absorbed into the time-indexed sections of the C¹ loss [MP:25–27]. -/
structure Routine (d : ℕ) where
  η : ℝ
  sample : ℕ → Input d
  loss : ℕ → ℝ → ℝ
  diff : ∀ t, Differentiable ℝ (loss t)
  continuousGrad : ∀ t, Continuous (deriv (loss t))

/-- Effective matrices, with the fixed input fan-in factor in Training.hid [TP4:284]. -/
structure Weights (k d n : ℕ) where
  input : Fin n → Fin d → ℝ
  hidden : Fin k → Fin n → Fin n → ℝ
  readout : Fin n → ℝ

abbrev Draw (k d n : ℕ) := Programs.NoRank.Initial.Draw k (d + 1) n

variable {k d n : ℕ}

def widthScale (n : ℕ) (e : ℝ) := (n : ℝ) ^ (-e)

/-- A standard normal entry gets standard deviation n⁻ᵇ before the multiplier n⁻ᵃ [MP:25–27]. -/
def initWeights (p : AbcParam (k + 1)) (z : Draw k d n) : Weights k d n :=
  ⟨fun i j => widthScale n (p.initCost 0) * Training.Ue z.1 i j,
   fun l i j => widthScale n (p.initCost l.succ.castSucc) * blk z.2 l i j,
   fun i => widthScale n (p.initCost (Fin.last _)) * Training.ve z.1 i⟩

namespace Weights

variable (w : Weights k d n) (φ : ℝ → ℝ)

def h (ξ : Input d) (l : Layer k) : Fin n → ℝ :=
  Fin.induction (motive := fun _ => Fin n → ℝ) (Training.hid w.input ξ)
    (fun j prev => Ops.linear 1 (w.hidden j) (fun i => φ (prev i))) l

def x (ξ : Input d) (l : Layer k) (i : Fin n) : ℝ := φ (w.h φ ξ l i)

def f (ξ : Input d) : ℝ :=
  Ops.linear 1 (fun _ : Fin 1 => w.readout) (w.x φ ξ (Fin.last k)) 0

/-- Unscaled derivative of the logit with respect to each preactivation [MP:355–361]. -/
def back (ξ : Input d) (l : Layer k) : Fin n → ℝ :=
  Fin.reverseInduction (motive := fun _ => Fin n → ℝ)
    (fun i => w.readout i * deriv φ (w.h φ ξ (Fin.last k) i))
    (fun j next i => Ops.linearT 1 (w.hidden j) next i * deriv φ (w.h φ ξ j.castSucc i)) l

/-- Simultaneous SGD in effective coordinates, from eq:delWl and eq:delW1 [MP:357–361]. -/
def step (p : AbcParam (k + 1)) (u : Routine d) (t : ℕ) : Weights k d n :=
  let ξ := u.sample t
  let g := deriv (u.loss t) (w.f φ ξ)
  let b := w.back φ ξ
  let rate := fun l : Layer k => u.η * widthScale n (p.stepCost l.castSucc)
  ⟨fun i j => w.input i j - rate 0 * g * b 0 i * ξ j * (1 / Real.sqrt d),
   fun j i v => w.hidden j i v - rate j.succ * g * b j.succ i * w.x φ ξ j.castSucc v,
   fun i => w.readout i - u.η * widthScale n (p.stepCost (Fin.last _)) * g * w.x φ ξ (Fin.last k) i⟩

end Weights

def trajectory (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (u : Routine d) (z : Draw k d n) :
    ℕ → Weights k d n
  | 0 => initWeights p z
  | t + 1 => (trajectory p φ u z t).step φ p u t

/-- A common SGD shift gives the identical effective trajectory on the same draw [TP4:658–666]. -/
theorem trajectory_shift (p : AbcParam (k + 1)) (θ : ℝ) (φ : ℝ → ℝ) (u : Routine d)
    (z : Draw k d n) (t : ℕ) : trajectory (p.shift θ) φ u z t = trajectory p φ u z t := by
  obtain ⟨hi, hs⟩ := p.costs_shift θ
  induction t with
  | zero => simp only [trajectory, initWeights, ← hi]
  | succ t ih => simp only [trajectory, ih, Weights.step, ← hs]

def hiddenUpdate (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) (l : Layer k) : Fin n → ℝ :=
  Fin.cases (motive := fun _ => Fin n → ℝ) (Training.hid (w.input - v.input) ξ)
    (fun j => Ops.linear 1 (w.hidden j - v.hidden j) (w.x φ ξ j.castSucc)) l

def readoutUpdate (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) : ℝ :=
  ∑ i, (w.readout i - v.readout i) * w.x φ ξ (Fin.last k) i

def readoutOnFeatureChange (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) : ℝ :=
  ∑ i, v.readout i * (w.x φ ξ (Fin.last k) i - v.x φ ξ (Fin.last k) i)

/-- The two readout terms in eq:deltaf are evaluated on the same training history [TP4:516–519]. -/
theorem logit_change (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) :
    w.f φ ξ - v.f φ ξ = readoutUpdate v w φ ξ + readoutOnFeatureChange v w φ ξ := by
  simp only [Weights.f, Ops.linear_apply, mul_one, readoutUpdate, readoutOnFeatureChange,
    sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring

/-- At one hidden layer the effective abc trajectory specializes to Training.traj [TP4:1035–1043]. -/
theorem trajectory_mup (φ : ℝ → ℝ) (u : Routine d) (ξ : Input d) (loss : ℝ → ℝ)
    (hs : ∀ t, u.sample t = ξ) (hl : ∀ t, u.loss t = loss) (hn : 0 < n)
    (z : Draw 0 d n) (t : ℕ) :
    let p := muP 1
    let w := trajectory p φ u z t
    let v := Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1 t
    w.input = v.1 ∧ w.readout = (fun i => (1 / n : ℝ) * v.2 i) ∧
      ∀ ζ, w.f φ ζ = Training.out φ (1 / n) v.1 v.2 ζ := by
  have ha₀ : (muP 1).a 0 = -(1 / 2 : ℝ) := by
    change Fin.lastCases (motive := fun _ => ℝ) (1 / 2)
      (fun i : Fin 1 => 0 - AbcParam.firstIndicator i / 2) (Fin.castSucc (0 : Fin 1)) = _
    rw [Fin.lastCases_castSucc]
    norm_num [AbcParam.firstIndicator]
  have ha₁ : (muP 1).a (Fin.last 1) = (1 / 2 : ℝ) := by
    simp only [muP, uniform, Fin.lastCases_last]
  have hinit₀ : (muP 1).initCost 0 = 0 := by
    change (muP 1).a 0 + (1 / 2 - 0) = 0
    norm_num [ha₀]
  have hinit₁ : (muP 1).initCost (Fin.last 1) = 1 := by
    change (muP 1).a (Fin.last 1) + (1 / 2 - 0) = 1
    norm_num [ha₁]
  have hstep₀ : widthScale n ((muP 1).stepCost 0) = (n : ℝ) := by
    have hcost : (muP 1).stepCost 0 = -1 := by
      change 2 * (muP 1).a 0 + 0 = -1
      norm_num [ha₀]
    rw [hcost, widthScale, neg_neg, Real.rpow_one]
  have hscale₁ : widthScale n 1 = (1 / n : ℝ) := by
    rw [widthScale, Real.rpow_neg_one, one_div]
  have hstep₁ : (muP 1).stepCost (Fin.last 1) = 1 := by
    change 2 * (muP 1).a (Fin.last 1) + 0 = 1
    norm_num [ha₁]
  have hlast : Fin.last 0 = (0 : Layer 0) := rfl
  have hid_eq (w : Weights 0 d n) (ζ : Input d) :
      w.h φ ζ (Fin.last 0) = Training.hid w.input ζ := by
    rw [hlast, Weights.h, Fin.induction_zero]
  have out_eq (w : Weights 0 d n) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
      (hU : w.input = U) (hv : w.readout = fun i => (1 / n : ℝ) * v i) (ζ : Input d) :
      w.f φ ζ = Training.out φ (1 / n) U v ζ := by
    simp only [Weights.f, Weights.x, Training.out, Ops.linear_apply, hid_eq, hU, hv, mul_one]
    rw [mul_comm _ (1 / (n : ℝ)), Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => mul_assoc _ _ _)
  let w := trajectory (muP 1) φ u z
  let v := Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1
  change (w t).input = (v t).1 ∧ (w t).readout = (fun i => (1 / n : ℝ) * (v t).2 i) ∧
    ∀ ζ, (w t).f φ ζ = Training.out φ (1 / n) (v t).1 (v t).2 ζ
  suffices h : (w t).input = (v t).1 ∧ (w t).readout = (fun i => (1 / n : ℝ) * (v t).2 i) by
    exact ⟨h.1, h.2, out_eq (w t) (v t).1 (v t).2 h.1 h.2⟩
  induction t with
  | zero =>
    constructor
    · simp only [w, v, trajectory, initWeights, Training.traj, hinit₀, widthScale, neg_zero,
        Real.rpow_zero, one_mul]
    · simp only [w, v, trajectory, initWeights, Training.traj, hinit₁, hscale₁]
  | succ t ih =>
    obtain ⟨hU, hv⟩ := ih
    have hf := out_eq (w t) (v t).1 (v t).2 hU hv ξ
    have hb (i : Fin n) : (w t).back φ ξ 0 i =
        ((1 / n : ℝ) * (v t).2 i) * deriv φ (Training.hid (v t).1 ξ i) := by
      rw [← hlast, Weights.back, Fin.reverseInduction_last, hv, hid_eq, hU]
    constructor
    · change ((w t).step φ (muP 1) u t).input =
        Training.stepU φ (deriv φ) (deriv loss) (1 / n) (u.η * n) (v t).1 (v t).2 ξ
      funext i j
      simp only [Weights.step, Fin.castSucc_zero, hs t, hl t, hstep₀, hU, hb, hf,
        Training.stepU, Training.gradU, Training.chi]
      ring
    · change ((w t).step φ (muP 1) u t).readout = fun i => (1 / n : ℝ) *
        Training.stepV φ (deriv loss) (1 / n) (u.η * n) (v t).1 (v t).2 ξ i
      have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
      have hcancel : (n : ℝ) * (1 / n : ℝ) = 1 := mul_div_cancel₀ 1 hnR
      have hrate (g x : ℝ) : u.η * (n : ℝ) * (g * (1 / n : ℝ) * x) = u.η * g * x := by
        calc
          _ = ((n : ℝ) * (1 / n : ℝ)) * (u.η * g * x) := by ring
          _ = _ := by rw [hcancel, one_mul]
      funext i
      simp only [Weights.step, Weights.x, hs t, hl t, hid_eq, hv, hU, hf, hstep₁, hscale₁,
        Training.stepV, Training.gradV, Training.chi, hrate]
      ring

end TensorEngine.TP4Class.Analytic
