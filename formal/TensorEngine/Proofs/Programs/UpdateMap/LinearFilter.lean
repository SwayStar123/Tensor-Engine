import TensorEngine.Proofs.Programs.UpdateMap
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Topology.Algebra.Ring.Basic

noncomputable section

namespace TensorEngine.Programs

/-- Scalar retention and signed taps on the coherent gradient history. -/
structure LinearFilter where
  decay : ℕ → ℝ
  tap : (t : ℕ) → Fin (t + 1) → ℝ

namespace LinearFilter

/-- The entry map of a linear filter. -/
def ent (u : LinearFilter) : EntMap :=
  fun t v g => u.decay t * v + ∑ r, u.tap t r * g r

/-- The matrix map of a linear filter. -/
def mat (u : LinearFilter) : MatMap :=
  fun n t W G i j => u.decay t * W i j + (∑ r, u.tap t r * G r i j) / Real.sqrt n

/-- The diagonal span coefficients do not depend on the Gram moments. -/
def span (u : LinearFilter) (B t : ℕ) : u.mat.SpanForm B t where
  c := u.decay t
  K p q _ := if p = q then u.tap t p.1 else 0
  eq n W d h := by
    funext i j
    simp [mat, outerHist, ite_mul, Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]

/-- Linear entry filters have constant derivative. -/
theorem ent_regular (u : LinearFilter) : u.ent.Regular := by
  intro t
  let A : (Fin (t + 2) → ℝ) →L[ℝ] ℝ :=
    u.decay t • ContinuousLinearMap.proj 0 +
      ∑ r : Fin (t + 1), u.tap t r • ContinuousLinearMap.proj r.succ
  have he : (A : (Fin (t + 2) → ℝ) → ℝ) =
      fun x => u.ent t (x 0) (fun r => x r.succ) := by
    funext x
    simp [A, ent, _root_.sum_apply, smul_eq_mul]
  change C11Wn _
  rw [← he]
  exact ⟨A.differentiable, 0, 0, fun x y => by simp [A.fderiv]⟩

/-- Linear matrix filters have locally constant span coefficients. -/
theorem mat_regular (u : LinearFilter) (B : ℕ) : u.mat.Regular B :=
  fun t => ⟨u.span B t, fun p q => by
    change LocC11 (fun _ : FactorGram t B => if p = q then u.tap t p.1 else 0)
    exact ⟨differentiable_const _, fun _ => ⟨1, zero_lt_one, 0, fun _ _ _ _ => by simp⟩⟩⟩

/-- Initial-weight multiplier after t steps. -/
def base (u : LinearFilter) : ℕ → ℝ
  | 0 => 1
  | t + 1 => u.decay t * u.base t

/-- Accumulated coefficient of gradient r after t steps. -/
def weight (u : LinearFilter) : (t : ℕ) → Fin t → ℝ
  | 0 => Fin.elim0
  | t + 1 => Fin.lastCases (u.tap t (Fin.last t))
      (fun r => u.decay t * u.weight t r + u.tap t r.castSucc)

@[simp] theorem weight_last (u : LinearFilter) (t : ℕ) :
    u.weight (t + 1) (Fin.last t) = u.tap t (Fin.last t) := by
  simp only [weight, Fin.lastCases_last]

@[simp] theorem weight_castSucc (u : LinearFilter) (t : ℕ) (r : Fin t) :
    u.weight (t + 1) r.castSucc = u.decay t * u.weight t r + u.tap t r.castSucc := by
  simp only [weight, Fin.lastCases_castSucc]

/-- Unroll one more step of the scalar filter. -/
theorem unroll (u : LinearFilter) (t : ℕ) (v : ℝ) (g : Fin (t + 1) → ℝ) :
    u.ent t (u.base t * v + ∑ r : Fin t, u.weight t r * g r.castSucc) g =
      u.base (t + 1) * v + ∑ r, u.weight (t + 1) r * g r := by
  rw [ent, base, Fin.sum_univ_castSucc (f := fun r => u.tap t r * g r),
    Fin.sum_univ_castSucc (f := fun r => u.weight (t + 1) r * g r)]
  simp only [weight_castSucc, weight_last, add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  ring

/-- Each matrix coordinate filters its own rescaled gradient history. -/
theorem mat_apply (u : LinearFilter) (n t : ℕ) (W : Fin n → Fin n → ℝ)
    (G : Fin (t + 1) → Fin n → Fin n → ℝ) (i j : Fin n) :
    u.mat n t W G i j = u.ent t (W i j) (fun r => G r i j * (1 / Real.sqrt n)) := by
  simp only [mat, ent, div_eq_mul_inv, one_mul, Finset.sum_mul, mul_assoc]

/-- Unroll one more matrix step. -/
theorem mat_unroll (u : LinearFilter) (t : ℕ) {n : ℕ}
    (A : Fin n → Fin n → ℝ) (g : Fin (t + 1) → Fin n → Fin n → ℝ) (i j : Fin n) :
    u.mat n t (fun i j => u.base t * A i j +
      (∑ s : Fin t, u.weight t s * g s.castSucc i j) / Real.sqrt n) g i j =
      u.base (t + 1) * A i j + (∑ s, u.weight (t + 1) s * g s i j) / Real.sqrt n := by
  rw [mat_apply]
  simpa only [div_eq_mul_inv, one_mul, mul_assoc, Finset.sum_mul] using
    u.unroll t (A i j) (fun s => g s i j * (1 / Real.sqrt n))

/-- A constant learning rate, no decay and only the most recent gradient. -/
def sgd (η : ℝ) : LinearFilter :=
  ⟨fun _ => 1, fun t r => if r = Fin.last t then -η else 0⟩

@[simp] theorem base_sgd (η : ℝ) (t : ℕ) : (sgd η).base t = 1 := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [base, ih]
    simp [sgd]

@[simp] theorem weight_sgd (η : ℝ) (t : ℕ) (r : Fin t) : (sgd η).weight t r = -η := by
  induction t with
  | zero => exact Fin.elim0 r
  | succ t ih =>
    refine Fin.lastCases ?_ (fun r => ?_) r
    · simp [sgd]
    · rw [weight_castSucc, ih]
      simp [sgd, Fin.castSucc_ne_last]

@[simp] theorem ent_sgd (η : ℝ) : (sgd η).ent = sgdEnt η := by
  funext t v g
  simp [ent, sgd, sgdEnt, ite_mul, sub_eq_add_neg]

@[simp] theorem mat_sgd (η : ℝ) : (sgd η).mat = sgdMat η := by
  funext n t W G i j
  simp [mat, sgd, sgdMat, ite_mul, sub_eq_add_neg]
  ring

theorem ent_sgd_scaled (η a : ℝ) (t : ℕ) (w : ℝ) (g : Fin (t + 1) → ℝ) :
    (sgd η).ent t w (fun r => a * g r) = w - η * a * g (Fin.last t) := by
  rw [ent_sgd, sgdEnt]
  ring

theorem mat_sgd_scaled (η : ℝ) (n t : ℕ) (W : Fin n → Fin n → ℝ)
    (G : Fin (t + 1) → Fin n → Fin n → ℝ) :
    (sgd η).mat n t W (fun r i j => n * Real.sqrt n * G r i j) =
      fun i j => W i j - η * n * G (Fin.last t) i j := by
  funext i j
  rw [mat_sgd, sgdMat]
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
  field_simp

/-- Heavy ball with decoupled weight decay. -/
def heavyBall (η β wd : ℝ) : LinearFilter :=
  ⟨fun _ => 1 - η * wd, fun t r => -η * β ^ (t - (r : ℕ))⟩

theorem ent_heavyBall (η β wd : ℝ) : (heavyBall η β wd).ent = heavyBallEnt η β wd := by
  funext t v g
  simp only [ent, heavyBall, heavyBallEnt, ← Finset.mul_sum, mul_assoc]
  ring

theorem mat_heavyBall (η β wd : ℝ) : (heavyBall η β wd).mat = heavyBallMat η β wd := by
  funext n t W G i j
  simp only [mat, heavyBall, heavyBallMat, mul_assoc, ← Finset.mul_sum]
  ring

/-- The step coefficients are continuous as functions of the external parameter. -/
structure ContinuousAt {P : Type*} [TopologicalSpace P]
    (F : P → LinearFilter) (p : P) : Prop where
  decay : ∀ t, _root_.ContinuousAt (fun x => (F x).decay t) p
  tap : ∀ t s, _root_.ContinuousAt (fun x => (F x).tap t s) p

theorem ContinuousAt.base {P : Type*} [TopologicalSpace P]
    {F : P → LinearFilter} {p : P} (h : ContinuousAt F p) :
    ∀ t, _root_.ContinuousAt (fun x => (F x).base t) p
  | 0 => continuousAt_const
  | t + 1 => (h.decay t).mul (h.base t)

theorem ContinuousAt.weight {P : Type*} [TopologicalSpace P]
    {F : P → LinearFilter} {p : P} (h : ContinuousAt F p) :
    ∀ t s, _root_.ContinuousAt (fun x => (F x).weight t s) p
  | 0, s => Fin.elim0 s
  | t + 1, s => Fin.lastCases (by simpa only [weight_last] using h.tap t (Fin.last t))
      (fun r => by
        simp only [weight_castSucc]
        exact ((h.decay t).mul (h.weight t r)).add (h.tap t r.castSucc)) s

theorem continuousAt_const {P : Type*} [TopologicalSpace P] (u : LinearFilter) (p : P) :
    ContinuousAt (fun _ => u) p :=
  ⟨fun _ => _root_.continuousAt_const, fun _ _ => _root_.continuousAt_const⟩

theorem sgd_continuousAt (η : ℝ) : ContinuousAt sgd η := by
  refine ⟨fun _ => _root_.continuousAt_const, fun t s => ?_⟩
  by_cases h : s = Fin.last t
  · simpa [sgd, h] using (continuous_neg.continuousAt (x := η))
  · simp [sgd, h]
    exact _root_.continuousAt_const

theorem heavyBall_continuousAt (β wd η : ℝ) :
    ContinuousAt (fun r => heavyBall r β wd) η :=
  ⟨fun _ => (continuous_const.sub (continuous_id.mul continuous_const)).continuousAt,
    fun _ _ => (continuous_neg.mul continuous_const).continuousAt⟩

end LinearFilter
end TensorEngine.Programs
