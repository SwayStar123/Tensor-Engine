import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.SweepHessian
import TensorEngine.Proofs.SinkhornSensitivity.Uniform
import TensorEngine.Proofs.SinkhornSensitivity.HessianBlock
/-! The column half of the second-derivative estimate for potential iterates. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- A column sweep has the required affine second derivative with bounded forcing. -/
theorem potDeriv_second_col [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε) (hε1 : ε < 1)
    (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
    (Bs : ℝ → Fin n → Fin n → ℝ)
    (hBs : Bs = fun t => logInput ε (fun a b => Z a b + t * E a b))
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ t i j, HasDerivAt (fun r => Bs r i j) (B1 t i j) t)
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (B2 : Fin n → Fin n → ℝ) (s : ℝ)
    (hB2d : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 i j) s)
    (hB2 : ∀ i j, |B2 i j| ≤ 2)
    (hs : ∀ i j, |Z i j + s * E i j| ≤ H) (k : ℕ)
    (v : State n)
    (hvx : ∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).1 i) (v.1 i) s)
    (hvy : ∀ j, HasDerivAt (fun r => (potDeriv ε Bs B1 k r).2 j) (v.2 j) s)
    (x2 : Fin n → ℝ)
    (hx2 : ∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).1 i) (x2 i) s)
    (hcross : ∀ i j, |(potDeriv ε Bs B1 (k + 1) s).1 i - B1 s i j -
      (potDeriv ε Bs B1 k s).2 j| ≤ sinkSecondSpan ε H) :
    let z := pot ε (Bs s) k
    let X := scaled (Bs s) z
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let Y := scaled (Bs s) (rowPot ε (Bs s) z.1 z.2, z.2)
    let β := fun j => ε / ((∑ l, Y l j) + ε)
    let Q := fun j i => Y i j / ∑ l, Y l j
    ∃ fy : Fin n → ℝ, (∀ j, |fy j| ≤ sinkSecondForce ε H) ∧
      ∀ j, HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).2 j)
        (β j * v.2 j + (1 - β j) * ∑ i, Q j i * x2 i + fy j) s := by
  classical
  subst Bs
  dsimp only
  let BB : ℝ → Fin n → Fin n → ℝ :=
    fun t => logInput ε (fun a b => Z a b + t * E a b)
  let zc : ℝ → State n := fun r => pot ε (BB r) k
  let xc : ℝ → Fin n → ℝ := fun r => rowPot ε (BB r) (zc r).1 (zc r).2
  let vd : ℝ → State n := fun r => potDeriv ε BB B1 k r
  let xd : ℝ → Fin n → ℝ := fun r => (potDeriv ε BB B1 (k + 1) r).1
  have hp := pot_hasDerivAt ε hε0.le BB B1 hB
  have hxc : ∀ t i, HasDerivAt (fun r => xc r i) (xd t i) t := by
    intro t i
    have hr := rowPot_hasDerivAt ε hε0.le t BB (fun r => (zc r).1) (fun r => (zc r).2)
      (B1 t) (vd t).1 (vd t).2 (hB t) (hp k t).1 (hp k t).2 i
    simpa [xc, xd, zc, vd, potDeriv] using hr
  have hosc : OscLe (potDeriv ε BB B1 (k + 1) s) (8 / sinkGap ε H) :=
    potDeriv_osc ε H hε0 hε1 Z E hE B1 (by simpa [BB] using hB) hB1 s hs (k + 1)
  let d := sinkSecondSpan ε H
  have hd (j : Fin n) : ∀ l m : Fin n ⊕ Unit,
      |Sum.elim (fun i => xd s i - B1 s i j) (fun _ => (vd s).2 j) l -
       Sum.elim (fun i => xd s i - B1 s i j) (fun _ => (vd s).2 j) m| ≤ d := by
    intro l m
    cases l with
    | inl i =>
      cases m with
      | inl i' =>
        have ho := hosc (Sum.inl i) (Sum.inl i')
        have hbi := hB1 s i j
        have hbi' := hB1 s i' j
        dsimp [xd] at ho ⊢
        dsimp [d, sinkSecondSpan]
        rw [abs_sub_le_iff] at ho ⊢
        rw [abs_le] at hbi hbi'
        constructor <;> linarith [ho.1, ho.2, hbi.1, hbi.2, hbi'.1, hbi'.2]
      | inr u => simpa [xd, vd, d, BB] using hcross i j
    | inr u =>
      cases m with
      | inl i => simpa [xd, vd, d, BB, abs_sub_comm] using hcross i j
      | inr u' =>
        have hg := sinkGap_general hε0 hε1 (by
          exact le_trans (abs_nonneg (Z (Classical.choice inferInstance) (Classical.choice inferInstance) + s * E (Classical.choice inferInstance) (Classical.choice inferInstance))) (hs _ _))
        have : 0 ≤ d := by
          dsimp [d, sinkSecondSpan]
          exact add_nonneg (by norm_num) (div_nonneg (by norm_num) hg.1.le)
        simpa using this
  choose V hV0 hVle hderiv using fun j => colPot_second ε hε0.le s d BB xc
    (fun r => (zc r).2) B1 xd (fun r => (vd r).2) B2 x2 v.2 hB hxc
    (fun t j => (hp k t).2 j) hB2d hx2 hvy j (hd j)
  let fy : Fin n → ℝ := fun j => -(∑ i, colW ε (BB s) (xc s) (zc s).2 j i * B2 i j) - V j
  refine ⟨fy, ?_, ?_⟩
  · intro j
    have hw := (weighted_abs_le ε hε0.le (BB s) (zc s).1 (zc s).2 B2 2 hB2).2 j
    rw [sinkSecondForce]
    dsimp [fy]
    calc
      |-(∑ i, colW ε (BB s) (xc s) (zc s).2 j i * B2 i j) - V j| ≤
          |∑ i, colW ε (BB s) (xc s) (zc s).2 j i * B2 i j| + V j := by
            rw [show -_ - V j = -( _ + V j) by ring, abs_neg]
            exact le_trans (abs_add_le _ _) (by rw [abs_of_nonneg (hV0 j)])
      _ ≤ 2 + d ^ 2 / 4 := add_le_add hw (hVle j)
      _ = _ := by rfl
  · intro j
    have heq := col_expr_block ε hε0.le (BB s) (zc s).1 (zc s).2 B2 x2 v.2 j
    have hh := hderiv j
    dsimp [fy, xc, zc, vd, xd, BB] at heq hh ⊢
    convert hh using 1
    · funext r
      simp [potDeriv]
    · rw [heq]
      ring


end TensorEngine.SinkhornSensitivity
