import TensorEngine.Proofs.ChainBudget
import TensorEngine.Proofs.SinkhornSensitivity.HessianBase
import TensorEngine.Proofs.SinkhornSensitivity.HessianStep
import TensorEngine.Proofs.SinkhornSensitivity.HessianCross
/-! Uniform second-derivative bounds for all executed Sinkhorn potential iterates. -/

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- Second derivatives of consecutive potential iterates are bounded uniformly in the iteration. -/
theorem potDeriv_second_uniform [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ)
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ t i j, HasDerivAt
      (fun r => logInput ε (fun a b => Z a b + r * E a b) i j) (B1 t i j) t)
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (B2 : Fin n → Fin n → ℝ) (s : ℝ)
    (hB2 : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 i j) s)
    (hB2b : ∀ i j, |B2 i j| ≤ 2)
    (hs : ∀ i j, |Z i j + s * E i j| ≤ H) :
    ∀ k, ∃ v v' : State n,
      (∀ i, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).1 i) (v.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).2 j) (v.2 j) s) ∧
      (∀ i, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) r).1 i)
        (v'.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) r).2 j)
        (v'.2 j) s) ∧
      OscLe v (sinkV ε H) ∧
      ∀ j, |v'.2 j - v.2 j| ≤ sinkV ε H + 2 * sinkSecondForce ε H := by
  classical
  let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
  have hH : 0 ≤ H := le_trans
    (abs_nonneg (Z (Classical.choice inferInstance) (Classical.choice inferInstance) +
      s * E (Classical.choice inferInstance) (Classical.choice inferInstance))) (hs _ _)
  have hgap := (sinkGap_general hε0 hε1 hH).1
  have hgap1 := (sinkGap_general hε0 hε1 hH).2
  let A := 4 * sinkSecondForce ε H
  have hA : 20 ≤ A := by
    have : 0 ≤ 8 / sinkGap ε H := div_nonneg (by norm_num) hgap.le
    dsimp only [A, sinkSecondForce, sinkSecondSpan]
    nlinarith [sq_nonneg (8 / sinkGap ε H)]
  let P := fun (k : ℕ) (d : ℝ) => ∃ v : State n,
      (∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).1 i) (v.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).2 j) (v.2 j) s) ∧
      OscLe v d
  have h0 : P 0 A := by
    obtain ⟨v, hvx, hvy, hv0, hv10⟩ :=
      potDeriv_zero_second ε hε0.le Bs B1 (fun _ => B2) s
        (by simpa [Bs] using hB) (by simpa using hB2) (hB1 s) hB2b
    have hb (p : Fin n ⊕ Fin n) : |Sum.elim v.1 v.2 p| ≤ 10 := by
      rcases p with i | j
      · simp [hv0]
      · exact hv10 j
    exact ⟨v, hvx, hvy, fun a b => (abs_sub _ _).trans (by linarith [hb a, hb b])⟩
  have hstep : ∀ k d, P k d → P (k + 1) (sinkQ ε H * d + A) := by
    rintro k d ⟨v, hvx, hvy, hvosc⟩
    obtain ⟨v', hvx', hvy', hvosc', _⟩ := potDeriv_second_step ε H hε0 hε1 Z E
      B1 hB hB1 B2 s hB2 hB2b hs k v (by simpa [Bs] using hvx)
      (by simpa [Bs] using hvy) d hvosc
      (potDeriv_cross ε H hε0 hε1 Z E B1 hB hB1 s hs k)
    exact ⟨v', by simpa [Bs] using hvx', by simpa [Bs] using hvy', hvosc'⟩
  have hall (k : ℕ) : P k (sinkV ε H) := by
    simpa only [sinkV, A, sinkQ, sub_sub_cancel] using Chain.contractive_invariant (P := P)
      (by rw [sinkQ]; linarith) (by rw [sinkQ]; linarith) (by linarith)
      (fun _ _ _ h ⟨v, hx, hy, ho⟩ => ⟨v, hx, hy, fun a b => (ho a b).trans h⟩) h0 hstep k
  intro k
  obtain ⟨v, hvx, hvy, hvosc⟩ := hall k
  obtain ⟨v', hvx', hvy', _, hdiff⟩ := potDeriv_second_step ε H hε0 hε1 Z E
    B1 hB hB1 B2 s hB2 hB2b hs k v (by simpa [Bs] using hvx)
    (by simpa [Bs] using hvy) (sinkV ε H) hvosc
    (potDeriv_cross ε H hε0 hε1 Z E B1 hB hB1 s hs k)
  exact ⟨v, v', by simpa [Bs] using hvx, by simpa [Bs] using hvy,
    by simpa [Bs] using hvx', by simpa [Bs] using hvy', hvosc, hdiff⟩


end TensorEngine.SinkhornSensitivity
