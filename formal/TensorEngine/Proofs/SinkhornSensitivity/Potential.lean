import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.StreamMix
import TensorEngine.OpsReal.SinkhornFacts

open scoped BigOperators
open Finset

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- The initial potential represents the executed initial column normalization. -/
theorem scaled_initPot (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε) :
    scaled B (initPot ε B) = Ops.sinkhornCols ε (fun i j => Real.exp (B i j)) := by
  funext i j
  rw [Ops.sinkhornCols_apply]
  simp only [scaled, initPot, Pi.zero_apply, sub_zero]
  rw [show B i j + -Real.log (∑ k, Real.exp (B k j) + ε) = B i j - Real.log (∑ k, Real.exp (B k j) + ε) by ring, Real.exp_sub]
  have hsum : 0 < ∑ k, Real.exp (B k j) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  have hd : 0 < (∑ k, Real.exp (B k j)) + ε := by positivity
  rw [Real.exp_log hd]

/-- A row-potential half step represents row normalization. -/
theorem scaled_rowPot (ε : ℝ) (B : Fin n → Fin n → ℝ) (z : State n)
    (hε : 0 ≤ ε) :
    scaled B (rowPot ε B z.1 z.2, z.2) = Ops.sinkhornRows ε (scaled B z) := by
  funext i j
  rw [Ops.sinkhornRows_apply]
  simp only [scaled, rowPot]
  have hsum : 0 < ∑ k, Real.exp (B i k + z.2 k) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  have hs : 0 < (∑ k, Real.exp (B i k + z.2 k)) + ε * Real.exp (z.1 i) := by positivity
  rw [show B i j - Real.log ((∑ k, Real.exp (B i k + z.2 k)) + ε * Real.exp (z.1 i)) + z.2 j = (B i j + z.2 j) - Real.log ((∑ k, Real.exp (B i k + z.2 k)) + ε * Real.exp (z.1 i)) by ring, Real.exp_sub, Real.exp_log hs]
  have he : Real.exp (z.1 i) ≠ 0 := ne_of_gt (Real.exp_pos _)
  rw [show (∑ k, Real.exp (B i k - z.1 i + z.2 k)) + ε =
      ((∑ k, Real.exp (B i k + z.2 k)) + ε * Real.exp (z.1 i)) / Real.exp (z.1 i) by
    apply (eq_div_iff he).2
    rw [add_mul, Finset.sum_mul]
    congr 1
    · apply Finset.sum_congr rfl
      intro k _
      rw [← Real.exp_add]
      congr 1
      ring]
  field_simp
  rw [← Real.exp_add]
  congr 1
  ring

/-- A column-potential half step represents column normalization. -/
theorem scaled_colPot (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ)
    (hε : 0 ≤ ε) :
    scaled B (x, colPot ε B x y) = Ops.sinkhornCols ε (scaled B (x, y)) := by
  funext i j
  rw [Ops.sinkhornCols_apply]
  simp only [scaled, colPot]
  have hsum : 0 < ∑ k, Real.exp (B k j - x k) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  have hs : 0 < (∑ k, Real.exp (B k j - x k)) + ε * Real.exp (-y j) := by positivity
  rw [show B i j - x i + -Real.log ((∑ k, Real.exp (B k j - x k)) + ε * Real.exp (-y j)) = (B i j - x i) - Real.log ((∑ k, Real.exp (B k j - x k)) + ε * Real.exp (-y j)) by ring, Real.exp_sub, Real.exp_log hs]
  have he : Real.exp (-y j) ≠ 0 := ne_of_gt (Real.exp_pos _)
  rw [show (∑ k, Real.exp (B k j - x k + y j)) + ε =
      ((∑ k, Real.exp (B k j - x k)) + ε * Real.exp (-y j)) / Real.exp (-y j) by
    apply (eq_div_iff he).2
    rw [add_mul, Finset.sum_mul]
    congr 1
    · apply Finset.sum_congr rfl
      intro k _
      rw [← Real.exp_add]
      congr 1
      ring]
  field_simp
  rw [← Real.exp_add]
  congr 1
  ring

/-- One potential sweep represents one executed row-then-column round. -/
theorem scaled_sweep (ε : ℝ) (B : Fin n → Fin n → ℝ) (z : State n)
    (hε : 0 ≤ ε) (hn : 1 ≤ n) :
    scaled B (sweep ε B z) = Ops.sinkhornCols ε (Ops.sinkhornRows ε (scaled B z)) := by
  rw [sweep, scaled_colPot ε B _ _ hε, ← scaled_rowPot ε B z hε]

private theorem rounds_eq_iterate (k : ℕ) (ε : ℝ) (X : Fin n → Fin n → ℝ) :
    Ops.sinkhornRounds ε k X = (fun Y => Ops.sinkhornCols ε (Ops.sinkhornRows ε Y))^[k] X := by
  induction k generalizing X with
  | zero => rfl
  | succ k ih =>
    rw [Ops.sinkhornRounds, ih, Function.iterate_succ_apply]

/-- The potential iterate represents the executed Sinkhorn output. -/
theorem sinkhorn_eq_scaled (k : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (hn : 1 ≤ n)
    (Z : Fin n → Fin n → ℝ) :
    Ops.sinkhorn (k + 1) ε Z = scaled (logInput ε Z) (pot ε (logInput ε Z) k) := by
  simp only [Ops.sinkhorn, Nat.add_sub_cancel, pot, rounds_eq_iterate]
  have hinput : Ops.sinkhornSoftmax ε Z = fun i j => Real.exp (logInput ε Z i j) := by
    funext i j
    simp only [logInput]
    rw [Real.exp_log]
    simp only [Ops.sinkhornSoftmax]
    exact add_pos_of_pos_of_nonneg (by
      simp only [Ops.softmaxRow, Ops.exp_real, Ops.sumFin_eq_sum]
      apply div_pos (Real.exp_pos _)
      exact Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩) hε
  rw [hinput, ← scaled_initPot ε _ hε]
  have hinter : ∀ m (z : State n),
      (fun Y => Ops.sinkhornCols ε (Ops.sinkhornRows ε Y))^[m] (scaled (logInput ε Z) z) =
        scaled (logInput ε Z) ((sweep ε (logInput ε Z))^[m] z) := by
    intro m
    induction m with
    | zero => intro z; rfl
    | succ m ih =>
      intro z
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih,
        ← scaled_sweep ε _ _ hε hn]
  exact hinter k _

/-- Row potentials commute with a common additive gauge shift. -/
theorem rowPot_shift (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (c : ℝ) (hε : 0 ≤ ε) :
    rowPot ε B (fun i => x i + c) (fun j => y j + c) = fun i => rowPot ε B x y i + c := by
  funext i
  simp only [rowPot]
  have heq : (∑ j, Real.exp (B i j + (y j + c))) + ε * Real.exp (x i + c) =
      Real.exp c * ((∑ j, Real.exp (B i j + y j)) + ε * Real.exp (x i)) := by
    rw [mul_add, mul_sum]
    congr 1
    · apply Finset.sum_congr rfl
      intro j _
      rw [← Real.exp_add]
      congr 1 <;> ring
    · rw [Real.exp_add]
      ring
  have hb : 0 < (∑ j, Real.exp (B i j + y j)) + ε * Real.exp (x i) := by
    have : 0 < ∑ j, Real.exp (B i j + y j) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
    positivity
  rw [heq, Real.log_mul (Real.exp_ne_zero c) hb.ne', Real.log_exp]
  ring

/-- Column potentials commute with a common additive gauge shift. -/
theorem colPot_shift (ε : ℝ) (B : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (c : ℝ) (hε : 0 ≤ ε) :
    colPot ε B (fun i => x i + c) (fun j => y j + c) = fun j => colPot ε B x y j + c := by
  funext j
  simp only [colPot]
  have heq : (∑ i, Real.exp (B i j - (x i + c))) + ε * Real.exp (-(y j + c)) =
      Real.exp (-c) * ((∑ i, Real.exp (B i j - x i)) + ε * Real.exp (-y j)) := by
    rw [mul_add, mul_sum]
    congr 1
    · apply Finset.sum_congr rfl
      intro i _
      rw [← Real.exp_add]
      congr 1 <;> ring
    · rw [show -(y j + c) = -c + -y j by ring, Real.exp_add]
      ring
  have hb : 0 < (∑ i, Real.exp (B i j - x i)) + ε * Real.exp (-y j) := by
    have : 0 < ∑ i, Real.exp (B i j - x i) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
    positivity
  rw [heq, Real.log_mul (Real.exp_ne_zero (-c)) hb.ne', Real.log_exp]
  ring

/-- A full sweep commutes with a common additive gauge shift. -/
theorem sweep_shift (ε : ℝ) (B : Fin n → Fin n → ℝ) (z : State n) (c : ℝ) (hε : 0 ≤ ε) :
    sweep ε B (fun i => z.1 i + c, fun j => z.2 j + c) =
      (fun i => (sweep ε B z).1 i + c, fun j => (sweep ε B z).2 j + c) := by
  rw [sweep, rowPot_shift ε B _ _ c hε, colPot_shift ε B _ _ c hε]
  rfl

/-- Row potentials are coordinatewise monotone in both state arguments. -/
theorem rowPot_mono (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    {x x' y y' : Fin n → ℝ} (hx : x ≤ x') (hy : y ≤ y') :
    rowPot ε B x y ≤ rowPot ε B x' y' := by
  intro i
  have hs : 0 < ∑ j, Real.exp (B i j + y j) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  apply Real.log_le_log (by positivity)
  exact add_le_add
    (Finset.sum_le_sum fun j _ => Real.exp_le_exp.mpr (add_le_add_right (hy j) (B i j)))
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hx i)) hε)

/-- Column potentials are coordinatewise monotone in both state arguments. -/
theorem colPot_mono (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    {x x' y y' : Fin n → ℝ} (hx : x ≤ x') (hy : y ≤ y') :
    colPot ε B x y ≤ colPot ε B x' y' := by
  intro j
  simp only [colPot, neg_le_neg_iff]
  have hs : 0 < ∑ i, Real.exp (B i j - x' i) := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  apply Real.log_le_log (by positivity)
  exact add_le_add
    (Finset.sum_le_sum fun i _ => Real.exp_le_exp.mpr (sub_le_sub_left (hx i) _))
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg (hy j))) hε)

/-- A full sweep is coordinatewise monotone. -/
theorem sweep_mono (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    {z z' : State n} (hz : z ≤ z') : sweep ε B z ≤ sweep ε B z' := by
  constructor
  · exact rowPot_mono ε B hε hz.1 hz.2
  · exact colPot_mono ε B hε (rowPot_mono ε B hε hz.1 hz.2) hz.2


/-- A balanced positive scaling makes the row half-step fixed. -/
theorem rowPot_fixed (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε0 : 0 ≤ ε) (hε1 : ε < 1)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hbal : (∀ i, ∑ j, Real.exp (B i j) / (p i * q j) = 1 - ε) ∧
      ∀ j, ∑ i, Real.exp (B i j) / (p i * q j) = 1 - ε) :
    rowPot ε B (fun i => Real.log (p i)) (fun j => -Real.log (q j)) =
      fun i => Real.log (p i) := by
  funext i
  simp only [rowPot]
  rw [show (∑ j, Real.exp (B i j + -Real.log (q j))) + ε * Real.exp (Real.log (p i)) = p i by
    rw [Real.exp_log (hp i)]
    have heq : ∀ j, Real.exp (B i j + -Real.log (q j)) =
        p i * (Real.exp (B i j) / (p i * q j)) := by
      intro j
      rw [Real.exp_add, Real.exp_neg, Real.exp_log (hq j)]
      field_simp [(hp i).ne', (hq j).ne']
      <;> ring
    simp_rw [heq, ← Finset.mul_sum]
    rw [hbal.1 i]
    ring]

/-- A balanced positive scaling is fixed by a complete potential sweep. -/
theorem sweep_fixed (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε0 : 0 ≤ ε) (hε1 : ε < 1)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hbal : (∀ i, ∑ j, Real.exp (B i j) / (p i * q j) = 1 - ε) ∧
      ∀ j, ∑ i, Real.exp (B i j) / (p i * q j) = 1 - ε) :
    sweep ε B (fun i => Real.log (p i), fun j => -Real.log (q j)) =
      (fun i => Real.log (p i), fun j => -Real.log (q j)) := by
  have hr := rowPot_fixed ε B hε0 hε1 p q hp hq hbal
  apply Prod.ext hr
  funext j
  simp only [sweep, colPot, hr]
  rw [show (∑ i, Real.exp (B i j - Real.log (p i))) +
      ε * Real.exp (- -Real.log (q j)) = q j by
    rw [show - -Real.log (q j) = Real.log (q j) by ring, Real.exp_log (hq j)]
    have heq : ∀ i, Real.exp (B i j - Real.log (p i)) =
        q j * (Real.exp (B i j) / (p i * q j)) := by
      intro i
      rw [Real.exp_sub, Real.exp_log (hp i)]
      field_simp [(hp i).ne', (hq j).ne']
      <;> ring
    simp_rw [heq, ← Finset.mul_sum]
    rw [hbal.2 j]
    ring]

/-- A fixed half-step preserves every order interval around the fixed state. -/
theorem row_interval_invariant (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    (z zstar : State n) (a b : ℝ)
    (hfix : (rowPot ε B zstar.1 zstar.2, zstar.2) = zstar)
    (hlo : (fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤ z)
    (hhi : z ≤ (fun i => zstar.1 i + b, fun j => zstar.2 j + b)) :
    (fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤
        (rowPot ε B z.1 z.2, z.2) ∧
      (rowPot ε B z.1 z.2, z.2) ≤
        (fun i => zstar.1 i + b, fun j => zstar.2 j + b) := by
  have hmlo := rowPot_mono ε B hε hlo.1 hlo.2
  have hmhi := rowPot_mono ε B hε hhi.1 hhi.2
  rw [rowPot_shift ε B _ _ a hε] at hmlo
  change rowPot ε B z.1 z.2 ≤ rowPot ε B (fun i => zstar.1 i + b) (fun j => zstar.2 j + b) at hmhi
  rw [rowPot_shift ε B _ _ b hε] at hmhi
  have hx : rowPot ε B zstar.1 zstar.2 = zstar.1 := congrArg Prod.fst hfix
  rw [hx] at hmlo hmhi
  exact ⟨⟨hmlo, hlo.2⟩, ⟨hmhi, hhi.2⟩⟩

/-- A fixed sweep preserves every coordinatewise order interval around its gauge orbit. -/
theorem interval_invariant (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    (z zstar : State n) (a b : ℝ) (hab : a ≤ b)
    (hfix : sweep ε B zstar = zstar)
    (hhalf : (rowPot ε B zstar.1 zstar.2, zstar.2) = zstar)
    (hlo : (fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤ z)
    (hhi : z ≤ (fun i => zstar.1 i + b, fun j => zstar.2 j + b)) :
    ((fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤ sweep ε B z ∧
      sweep ε B z ≤ (fun i => zstar.1 i + b, fun j => zstar.2 j + b)) ∧
    ((fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤
        (rowPot ε B z.1 z.2, z.2) ∧
      (rowPot ε B z.1 z.2, z.2) ≤
        (fun i => zstar.1 i + b, fun j => zstar.2 j + b)) := by
  have hmlo := sweep_mono ε B hε hlo
  have hmhi := sweep_mono ε B hε hhi
  rw [sweep_shift ε B zstar a hε] at hmlo
  change sweep ε B z ≤ sweep ε B (fun i => zstar.1 i + b, fun j => zstar.2 j + b) at hmhi
  rw [sweep_shift ε B zstar b hε, hfix] at hmhi
  rw [hfix] at hmlo
  exact ⟨⟨hmlo, hmhi⟩, row_interval_invariant ε B hε z zstar a b hhalf hlo hhi⟩

/-- Every potential iterate remains in an invariant interval containing the initialization. -/
theorem pot_interval_invariant (ε : ℝ) (B : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
    (zstar : State n) (a b : ℝ) (hab : a ≤ b)
    (hfix : sweep ε B zstar = zstar)
    (hhalf : (rowPot ε B zstar.1 zstar.2, zstar.2) = zstar)
    (hlo : (fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤ initPot ε B)
    (hhi : initPot ε B ≤ (fun i => zstar.1 i + b, fun j => zstar.2 j + b)) :
    ∀ k, (fun i => zstar.1 i + a, fun j => zstar.2 j + a) ≤ pot ε B k ∧
      pot ε B k ≤ (fun i => zstar.1 i + b, fun j => zstar.2 j + b) := by
  intro k
  induction k with
  | zero => exact ⟨hlo, hhi⟩
  | succ k ih =>
    rw [pot, Function.iterate_succ_apply']
    exact (interval_invariant ε B hε _ zstar a b hab hfix hhalf ih.1 ih.2).1

#print axioms scaled_initPot
#print axioms scaled_rowPot
#print axioms scaled_colPot
#print axioms scaled_sweep
#print axioms sinkhorn_eq_scaled
#print axioms rowPot_shift
#print axioms colPot_shift
#print axioms sweep_shift
#print axioms rowPot_mono
#print axioms colPot_mono
#print axioms sweep_mono
#print axioms rowPot_fixed
#print axioms sweep_fixed
#print axioms row_interval_invariant
#print axioms interval_invariant
#print axioms pot_interval_invariant

end TensorEngine.SinkhornSensitivity
