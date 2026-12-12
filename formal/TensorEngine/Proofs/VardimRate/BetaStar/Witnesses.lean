import TensorEngine.Proofs.VardimRate.BetaStar.Model

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Safe indexing of a finite padded history. -/
def readAt {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : ℝ := if h : i < k then u ⟨i, h⟩ else 0

/-- A square witness on one class, with an optional terminal scalar register. -/
def square {C : Type} (c : C) (D : ℕ) (key : ℕ → ℕ) (tr : ℕ → Bool) (reads : ℕ → Finset ℕ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (j : ℕ) (f : ℝ → ℝ) (terminal : Bool)
    (scalarTest : ℝ → ℝ) : Program C where
  T := D + 1
  steps := range D
  spec := {
    M := D + 1
    source := fun _ => c
    target := fun _ => c
    mat := fun k => if h : key k < D + 1 then ⟨key k, h⟩ else 0
    tr := tr
    σ := fun _ => 1
    φ := fun k _ u => if k < D then φ k u else 0
    ψ := fun k _ u => if terminal && decide (k = D) then f (readAt u j) else 0
    momentClass := fun _ => c
  }
  inputReads := fun t => ⟨reads t, ∅⟩
  momentReads := fun k => ⟨if terminal && decide (k = D) then {j} else ∅, ∅⟩
  testReads := if terminal then ⟨∅, {D}⟩ else ⟨{j}, ∅⟩
  testClass := c
  test := fun v => if terminal then scalarTest (v (Fin.castAdd (D+1) (Fin.last D)))
    else f (readAt (fun i : Fin (D+1) => v (Fin.natAdd (D+1) i)) j)

/-- A bounded-width obstruction with one linear Gaussian average, padded to the same depth. -/
def linear {C : Type} (c : C) (D : ℕ) (terminal : Bool) : Program C :=
  square c D id (fun _ => false) (fun _ => ∅) (fun _ _ => 1) (D-1) id terminal id

/-- Thresholded polynomial gate. -/
def reluPow (p : ℕ) (T x : ℝ) : ℝ := max (x-T) 0 ^ (p+1)

/-- Refocusing chain through fresh Aᵀ, then A, with an optional repeated final query. -/
def chain {C : Type} (c : C) (D p : ℕ) (f : ℝ → ℝ) (terminal : Bool)
    (scalarTest : ℝ → ℝ) : Program C :=
  let last := D - 1
  let eff := fun t => if t = last ∧ D % 2 = 0 then t - 1 else t
  square c D (fun t => (eff t + 1) / 2) (fun t => decide (eff t % 2 = 1))
    (fun t => if eff t = 0 then ∅ else {eff t - 1})
    (fun t u => if eff t = 0 then 1 else if eff t % 2 = 1 then
      reluPow p 0 (readAt u (eff t - 1)) else readAt u (eff t - 1))
    last f terminal scalarTest

/-- Terminal factor in family C, normalized to have limit mean one. -/
def powerWitness {C : Type} [DecidableEq C] (c : C) (D p q : ℕ) (T : ℝ)
    (terminal : Bool) : Program C :=
  let base := chain c D p (reluPow q T) false id
  let κ := (base.center (fun _ => 1))⁻¹
  chain c D p (fun x => κ * reluPow q T x) terminal (fun x => min x 2)

/-- A variance-amplifying final nonlinearity, optionally followed by clipping and a fresh MatMul. -/
def varianceWitness {C : Type} [DecidableEq C] (c : C) (D p : ℕ)
    (T : ℝ) (terminal : Bool) : Program C :=
  let j := 2 * (D / 2) - 1
  let base := chain c j p (fun x => reluPow p T x ^ 2) false id
  let κ := (Real.sqrt (base.center (fun _ => 1)))⁻¹
  square c D (fun t => if t < j then (t+1)/2 else t+1)
    (fun t => decide (t < j ∧ t % 2 = 1))
    (fun t => if t = 0 then ∅ else {t-1})
    (fun t u =>
      let x := readAt u (t-1)
      if t = 0 then 1 else if t < j then (if t % 2 = 1 then reluPow p 0 x else x)
      else if t = j then κ * reluPow p T x else max (-1) (min 1 x))
    (D-1) (fun x => min |x| 1) terminal id

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A square witness lower bound in its own width, even off the balanced box. -/
def LocalLower (P : Program C) (β a ε : ℝ) : Prop :=
  ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n,
    (∀ c, 0 < n c) → N ≤ n P.testClass →
    ENNReal.ofReal (k * Real.exp (-(a * (n P.testClass : ℝ) ^ β))) ≤ P.tail ε n

/-- A balanced box lets the active width replace the minimum at cost R^β. -/
theorem box_exp_le {R β a k : ℝ} {n : C → ℕ} (hn : Balanced n R (minDim n)) (c : C)
    (hR : 1 ≤ R) (hβ : 0 < β) (ha : 0 < a) (hk : 0 < k) :
    ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ β))) ≤
      ENNReal.ofReal (k * Real.exp (-(a / R ^ β * (n c : ℝ) ^ β))) := by
  apply ENNReal.ofReal_le_ofReal
  apply mul_le_mul_of_nonneg_left _ hk.le
  apply Real.exp_le_exp.mpr
  apply neg_le_neg
  have hRp : 0 < R ^ β := Real.rpow_pos_of_pos (zero_lt_one.trans_le hR) _
  calc
    (a / R ^ β) * (n c : ℝ) ^ β ≤
        (a / R ^ β) * (R * (minDim n : ℝ)) ^ β :=
      mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (hn.upper _) hβ.le)
        (div_nonneg ha.le hRp.le)
    _ = a * (minDim n : ℝ) ^ β := by
      rw [Real.mul_rpow (zero_le_one.trans hR) (by positivity), ← mul_assoc,
        div_mul_cancel₀ _ hRp.ne']

/-- Geometric rescaling of a one-class bound on the balanced box. -/
theorem local_to_box (P : Program C) (R β a ε : ℝ) (hR : 1 ≤ R) (hβ : 0 < β) (ha : 0 < a)
    (h : LocalLower P β (a / R ^ β) ε) : Lower P R β a ε := by
  obtain ⟨k, hk, N, h⟩ := h
  refine ⟨k, hk, N, ?_⟩
  intro n hn hN
  have hnc : N ≤ n P.testClass := hN.trans (Nat.cast_le.mp (hn.lower _))
  exact le_trans (box_exp_le hn P.testClass hR hβ ha hk) (h n hn.pos hnc)


end TensorEngine.VardimReal.BetaStar
