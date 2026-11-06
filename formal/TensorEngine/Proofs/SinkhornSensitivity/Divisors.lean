/- Summability of the oscillations of the executed Sinkhorn divisors. -/
import TensorEngine.Proofs.SinkhornSensitivity.Contraction
import TensorEngine.Proofs.SinkhornSensitivity.Uniform

open scoped BigOperators
open Finset

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- The logarithm of a row divisor is the corresponding row-potential increment. -/
theorem log_row_divisor [Nonempty (Fin n)] (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (z : State n) (i : Fin n) :
    Real.log ((∑ j, scaled B z i j) + ε) =
      rowPot ε B z.1 z.2 i - z.1 i := by
  have hs : 0 < ∑ j, Real.exp (B i j + z.2 j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp : 0 < (∑ j, Real.exp (B i j + z.2 j)) + ε * Real.exp (z.1 i) := by
    positivity
  have he : Real.exp (z.1 i) ≠ 0 := (Real.exp_pos _).ne'
  simp only [scaled, rowPot]
  have hsum : (∑ j, Real.exp (B i j - z.1 i + z.2 j)) + ε =
      ((∑ j, Real.exp (B i j + z.2 j)) + ε * Real.exp (z.1 i)) /
        Real.exp (z.1 i) := by
    apply (eq_div_iff he).2
    rw [add_mul, Finset.sum_mul]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hsum, Real.log_div hp.ne' he, Real.log_exp]

/-- The logarithm of a column divisor is minus its column-potential increment. -/
theorem log_col_divisor [Nonempty (Fin n)] (hε : 0 ≤ ε)
    (B : Fin n → Fin n → ℝ) (z : State n) (j : Fin n) :
    Real.log ((∑ i, scaled B (rowPot ε B z.1 z.2, z.2) i j) + ε) =
      -(colPot ε B (rowPot ε B z.1 z.2) z.2 j - z.2 j) := by
  let x := rowPot ε B z.1 z.2
  have hs : 0 < ∑ i, Real.exp (B i j - x i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp : 0 < (∑ i, Real.exp (B i j - x i)) + ε * Real.exp (-z.2 j) := by
    positivity
  have he : Real.exp (-z.2 j) ≠ 0 := (Real.exp_pos _).ne'
  simp only [scaled, colPot]
  have hsum : (∑ i, Real.exp (B i j - x i + z.2 j)) + ε =
      ((∑ i, Real.exp (B i j - x i)) + ε * Real.exp (-z.2 j)) /
        Real.exp (-z.2 j) := by
    apply (eq_div_iff he).2
    rw [add_mul, Finset.sum_mul]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    rw [← Real.exp_add]
    congr 1
    ring
  change Real.log ((∑ i, Real.exp (B i j - x i + z.2 j)) + ε) = _
  rw [hsum, Real.log_div hp.ne' he, Real.log_exp]
  dsimp [x]
  ring

/-- The oscillations of all executed row and column log-divisors have a finite geometric budget. -/
theorem sinkhorn_divisor_osc_summable (hn : 1 ≤ n) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hZ : ∀ a b, |Z a b| ≤ H) (N : ℕ) (i i' j j' : ℕ → Fin n) :
    let dR := fun k i => ∑ l, Ops.sinkhorn (k + 1) ε Z i l + ε
    let dC := fun k j => ∑ l, Ops.sinkhornRows ε (Ops.sinkhorn (k + 1) ε Z) l j + ε
    ∑ k ∈ Finset.range N,
        (|Real.log (dR k (i k)) - Real.log (dR k (i' k))| +
          |Real.log (dC k (j k)) - Real.log (dC k (j' k))|) ≤
      2 * (1 + sinkQ ε H) * sinkD ε H / sinkGap ε H := by
  classical
  dsimp
  let B := logInput ε Z
  let q := sinkQ ε H
  let C := (1 + q) * sinkD ε H
  have hi : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  letI : Nonempty (Fin n) := hi
  have hH : 0 ≤ H := by
    exact le_trans (abs_nonneg (Z ⟨0, hn⟩ ⟨0, hn⟩)) (hZ _ _)
  obtain ⟨zstar, a, b, _hab, ha0, hb0, habD, hfix, hrowfix, hinit, hpots,
      _hhalves, hmarg⟩ := executed_interval hn ε H Z hε0 hε1 hZ
  have hstar : InInterval zstar a b zstar := by
    constructor
    · intro r; constructor <;> linarith
    · intro s; constructor <;> linarith
  have hhalf : (rowPot ε B zstar.1 zstar.2, zstar.2) = zstar := by
    exact Prod.ext hrowfix rfl
  have hfloor : ∀ w, InInterval zstar a b w →
      (∀ r, sinkFloor ε H ≤ ∑ s, scaled B w r s) ∧
      (∀ s, sinkFloor ε H ≤ ∑ r, scaled B w r s) := by
    intro w hw
    exact ⟨(hmarg w hw).1, (hmarg w hw).2.1⟩
  have hcontract := (pot_contract hn ε H Z hε0 hε1 hZ zstar a b habD hfix hhalf
    hinit hstar hpots hfloor).2
  have hterm (k : ℕ) :
      |Real.log ((∑ l, Ops.sinkhorn (k + 1) ε Z (i k) l) + ε) -
          Real.log ((∑ l, Ops.sinkhorn (k + 1) ε Z (i' k) l) + ε)| +
        |Real.log ((∑ l, Ops.sinkhornRows ε (Ops.sinkhorn (k + 1) ε Z) l (j k)) + ε) -
          Real.log ((∑ l, Ops.sinkhornRows ε (Ops.sinkhorn (k + 1) ε Z) l (j' k)) + ε)| ≤
        2 * C * q ^ k := by
    rw [sinkhorn_eq_scaled k ε hε0.le hn Z]
    rw [← scaled_rowPot ε B (pot ε B k) hε0.le]
    rw [log_row_divisor (ε := ε) hε0.le B (pot ε B k) (i k),
      log_row_divisor (ε := ε) hε0.le B (pot ε B k) (i' k),
      log_col_divisor (ε := ε) hε0.le B (pot ε B k) (j k),
      log_col_divisor (ε := ε) hε0.le B (pot ε B k) (j' k)]
    have hsweep : pot ε B (k + 1) = sweep ε B (pot ε B k) := by
      simp [pot, Function.iterate_succ_apply']
    have hc := hcontract k
    have hr := hc (Sum.inl (i k)) (Sum.inl (i' k))
    have hcol := hc (Sum.inr (j k)) (Sum.inr (j' k))
    simp only [Prod.fst_sub, Prod.snd_sub, Pi.sub_apply, Sum.elim_inl,
      Sum.elim_inr] at hr hcol
    rw [hsweep] at hr hcol
    dsimp [sweep] at hr hcol ⊢
    dsimp [B] at hr hcol ⊢
    have hcol' :
        |-(colPot ε B (rowPot ε B (pot ε B k).1 (pot ε B k).2) (pot ε B k).2 (j k) -
            (pot ε B k).2 (j k)) -
          -(colPot ε B (rowPot ε B (pot ε B k).1 (pot ε B k).2) (pot ε B k).2 (j' k) -
            (pot ε B k).2 (j' k))| ≤
          (1 + sinkQ ε H) * sinkD ε H * sinkQ ε H ^ k := by
      dsimp [B]
      let A := colPot ε (logInput ε Z)
        (rowPot ε (logInput ε Z) (pot ε (logInput ε Z) k).1 (pot ε (logInput ε Z) k).2)
        (pot ε (logInput ε Z) k).2 (j k) - (pot ε (logInput ε Z) k).2 (j k)
      let D := colPot ε (logInput ε Z)
        (rowPot ε (logInput ε Z) (pot ε (logInput ε Z) k).1 (pot ε (logInput ε Z) k).2)
        (pot ε (logInput ε Z) k).2 (j' k) - (pot ε (logInput ε Z) k).2 (j' k)
      change |-A - -D| ≤ _
      change |A - D| ≤ _ at hcol
      rw [show -A - -D = -(A - D) by ring, abs_neg]
      exact hcol
    calc
      _ ≤ ((1 + sinkQ ε H) * sinkD ε H * sinkQ ε H ^ k) +
          ((1 + sinkQ ε H) * sinkD ε H * sinkQ ε H ^ k) := add_le_add hr hcol'
      _ = 2 * C * q ^ k := by dsimp [C, q]; ring
  calc
    ∑ k ∈ Finset.range N,
        (|Real.log ((∑ l, Ops.sinkhorn (k + 1) ε Z (i k) l) + ε) -
            Real.log ((∑ l, Ops.sinkhorn (k + 1) ε Z (i' k) l) + ε)| +
          |Real.log ((∑ l, Ops.sinkhornRows ε (Ops.sinkhorn (k + 1) ε Z) l (j k)) + ε) -
            Real.log ((∑ l, Ops.sinkhornRows ε (Ops.sinkhorn (k + 1) ε Z) l (j' k)) + ε)|)
        ≤ ∑ k ∈ Finset.range N, 2 * C * q ^ k :=
          Finset.sum_le_sum fun k _ => hterm k
    _ = 2 * C * ∑ k ∈ Finset.range N, q ^ k := by
      rw [← Finset.mul_sum]
    _ ≤ 2 * C * (1 / sinkGap ε H) := by
      have hq := sinkQ_general hε0 hε1 hH
      have hgeom : ∑ k ∈ Finset.range N, q ^ k ≤ 1 / (1 - q) := by
        have hne : q ≠ 1 := ne_of_lt hq.2
        rw [geom_sum_eq hne]
        rw [show (q ^ N - 1) / (q - 1) = (1 - q ^ N) / (1 - q) by
          field_simp [hne, sub_ne_zero.mpr hne]
          ring]
        exact div_le_div_of_nonneg_right (by nlinarith [pow_nonneg hq.1 N])
          (sub_pos.mpr hq.2).le
      have hC : 0 ≤ 2 * C := by
        dsimp [C, q]
        exact mul_nonneg (by positivity) (mul_nonneg (by linarith [hq.1])
          (sinkD_general hε0 hε1 hH))
      apply mul_le_mul_of_nonneg_left _ hC
      simpa [q, sinkQ] using hgeom
    _ = 2 * (1 + sinkQ ε H) * sinkD ε H / sinkGap ε H := by
      dsimp [C, q]
      ring

#print axioms log_row_divisor
#print axioms log_col_divisor
#print axioms sinkhorn_divisor_osc_summable

end TensorEngine.SinkhornSensitivity
