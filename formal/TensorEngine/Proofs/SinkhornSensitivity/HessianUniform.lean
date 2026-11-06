import TensorEngine.Proofs.SinkhornSensitivity.HessianBase
import TensorEngine.Proofs.SinkhornSensitivity.HessianStep
import TensorEngine.Proofs.SinkhornSensitivity.HessianCross

/-! Uniform second-derivative bounds for all executed Sinkhorn potential iterates. -/

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- Second derivatives of consecutive potential iterates are bounded uniformly in the iteration. -/
theorem potDeriv_second_uniform [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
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
  have hV0 := (sinkV_nonneg ε H hgap).2
  have hfixed : sinkQ ε H * sinkV ε H + 4 * sinkSecondForce ε H = sinkV ε H := by
    rw [sinkQ, sinkV]
    field_simp [ne_of_gt hgap]
    ring
  have hlarge : 20 ≤ sinkV ε H := by
    have hspan4 : 4 ≤ sinkSecondSpan ε H := by
      rw [sinkSecondSpan]
      have : 0 ≤ 8 / sinkGap ε H := div_nonneg (by norm_num) hgap.le
      linarith
    have hf6 : 6 ≤ sinkSecondForce ε H := by
      rw [sinkSecondForce]
      nlinarith [sq_nonneg (sinkSecondSpan ε H - 4)]
    rw [sinkV]
    have hd : 4 * sinkSecondForce ε H ≤
        4 * sinkSecondForce ε H / sinkGap ε H := by
      apply (le_div_iff₀ hgap).2
      nlinarith
    linarith
  have hall : ∀ k, ∃ v : State n,
      (∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).1 i) (v.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).2 j) (v.2 j) s) ∧
      OscLe v (sinkV ε H) := by
    intro k
    induction k with
    | zero =>
        obtain ⟨v, hvx, hvy, hv0, hv10⟩ :=
          potDeriv_zero_second ε hε0.le Bs B1 (fun _ => B2) s
            (by simpa [Bs] using hB) (by simpa using hB2) (hB1 s) hB2b
        refine ⟨v, hvx, hvy, ?_⟩
        intro a b
        rcases a with i | j <;> rcases b with i' | j'
        · change |v.1 i - v.1 i'| ≤ _
          simp [hv0, hV0]
        · change |v.1 i - v.2 j'| ≤ _
          simpa [hv0] using (hv10 j').trans (show 10 ≤ sinkV ε H by linarith)
        · change |v.2 j - v.1 i'| ≤ _
          simpa [hv0] using (hv10 j).trans (show 10 ≤ sinkV ε H by linarith)
        · change |v.2 j - v.2 j'| ≤ _
          calc
            _ ≤ |v.2 j| + |v.2 j'| := abs_sub _ _
            _ ≤ 20 := by linarith [hv10 j, hv10 j']
            _ ≤ _ := hlarge
    | succ k ih =>
        obtain ⟨v, hvx, hvy, hvosc⟩ := ih
        obtain ⟨v', hvx', hvy', hvosc', _⟩ := potDeriv_second_step ε H hε0 hε1 Z E hE
          B1 hB hB1 B2 s hB2 hB2b hs k v (by simpa [Bs] using hvx)
          (by simpa [Bs] using hvy) (sinkV ε H) hV0 hvosc
          (potDeriv_cross ε H hε0 hε1 Z E hE B1 hB hB1 B2 s hB2 hB2b hs k)
        refine ⟨v', ?_, ?_, ?_⟩
        · simpa [Bs] using hvx'
        · simpa [Bs] using hvy'
        · rwa [hfixed] at hvosc'
  intro k
  obtain ⟨v, hvx, hvy, hvosc⟩ := hall k
  obtain ⟨v', hvx', hvy', _, hdiff⟩ := potDeriv_second_step ε H hε0 hε1 Z E hE
    B1 hB hB1 B2 s hB2 hB2b hs k v (by simpa [Bs] using hvx)
    (by simpa [Bs] using hvy) (sinkV ε H) hV0 hvosc
    (potDeriv_cross ε H hε0 hε1 Z E hE B1 hB hB1 B2 s hB2 hB2b hs k)
  exact ⟨v, v', by simpa [Bs] using hvx, by simpa [Bs] using hvy,
    by simpa [Bs] using hvx', by simpa [Bs] using hvy', hvosc, hdiff⟩

#print axioms potDeriv_second_uniform

end TensorEngine.SinkhornSensitivity
