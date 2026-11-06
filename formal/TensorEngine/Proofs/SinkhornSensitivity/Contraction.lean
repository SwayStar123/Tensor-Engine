import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.Conditional
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian
import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc
import TensorEngine.Proofs.SinkhornSensitivity.Segment
import TensorEngine.Proofs.SinkhornSensitivity.Constants
/-! Contraction estimates for executed Sinkhorn sweeps. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

private lemma oscillation_triangle (u v : State n) (c d : ℝ)
    (hu : OscLe u c) (hv : OscLe v d) : OscLe (u + v) (c + d) := by
  intro r s
  have hr (t : Fin n ⊕ Fin n) :
      Sum.elim (u + v).1 (u + v).2 t = Sum.elim u.1 u.2 t + Sum.elim v.1 v.2 t := by
    cases t <;> rfl
  rw [hr, hr]
  exact le_trans (by rw [show (_ + _) - (_ + _) =
    (Sum.elim u.1 u.2 r - Sum.elim u.1 u.2 s) +
    (Sum.elim v.1 v.2 r - Sum.elim v.1 v.2 s) by ring]; exact abs_add_le _ _)
    (add_le_add (hu r s) (hv r s))

private lemma interval_width_osc (z zstar : State n) (a b D : ℝ)
    (hz : InInterval zstar a b z) (hD : b - a ≤ D) : OscLe (z - zstar) D := by
  intro r s
  have hbnd (t : Fin n ⊕ Fin n) :
      a ≤ Sum.elim (z - zstar).1 (z - zstar).2 t ∧
        Sum.elim (z - zstar).1 (z - zstar).2 t ≤ b := by
    cases t with
    | inl i =>
      have hi := hz.1 i
      simp only [Prod.fst_sub, Pi.sub_apply, Sum.elim_inl]
      constructor <;> linarith
    | inr j =>
      have hj := hz.2 j
      simp only [Prod.snd_sub, Pi.sub_apply, Sum.elim_inr]
      constructor <;> linarith
  rw [abs_le]
  constructor <;> linarith [hbnd r |>.1, hbnd r |>.2, hbnd s |>.1, hbnd s |>.2]

/-- One executed potential sweep contracts oscillation on its invariant interval. -/
theorem sweep_contract (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (zstar : State n) (a b : ℝ)
    (hhalf : (rowPot ε (logInput ε Z) zstar.1 zstar.2, zstar.2) = zstar)
    (hfloor : ∀ w, InInterval zstar a b w →
      (∀ i, sinkFloor ε H ≤ ∑ j, scaled (logInput ε Z) w i j) ∧
      (∀ j, sinkFloor ε H ≤ ∑ i, scaled (logInput ε Z) w i j)) :
    ∀ z z' d, InInterval zstar a b z → InInterval zstar a b z' →
      OscLe (z - z') d →
      OscLe (sweep ε (logInput ε Z) z - sweep ε (logInput ε Z) z')
        (sinkQ ε H * d) := by
  classical
  let h := sinkFloor ε H
  let A := ε / (h + ε)
  let τ := sinkTau H
  have hi : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  haveI : Nonempty (Fin n) := hi
  have hH : 0 ≤ H := by
    have hz := hZ ⟨0, hn⟩ ⟨0, hn⟩
    exact le_trans (abs_nonneg _) hz
  have hD0 : 0 ≤ sinkD ε H := by
    unfold sinkD sinkR
    have hlog : Real.log (Real.exp (2 * H)) = 2 * H := Real.log_exp _
    rw [hlog]
    have hm : 0 ≤ max (-Real.log (1 - ε)) (Real.log (1 + ε * Real.exp (2 * H))) :=
      le_trans (Real.log_nonneg (by nlinarith [mul_pos hε0 (Real.exp_pos (2 * H))])) (le_max_right _ _)
    linarith
  have hh : 0 < h := by
    dsimp [h, sinkFloor]
    positivity
  have hden : 0 < h + ε := add_pos hh hε0
  have hA0 : 0 ≤ A := (div_nonneg hε0.le hden.le)
  have hA1 : A ≤ 1 := (div_le_one hden).2 (by linarith [hh])
  have hτ0 : 0 ≤ τ := by
    dsimp [τ, sinkTau, sinkR]
    exact div_nonneg (sub_nonneg.mpr (Real.one_le_exp (by linarith))) (by positivity)
  have hτ1 : τ ≤ 1 := by
    dsimp [τ, sinkTau, sinkR]
    apply (div_le_one (by positivity)).2
    linarith
  intro z z' d hz hz' hd
  let xs : ℝ → Fin n → ℝ := fun s i => z'.1 i + s * (z.1 i - z'.1 i)
  let ys : ℝ → Fin n → ℝ := fun s j => z'.2 j + s * (z.2 j - z'.2 j)
  let v : State n := z - z'
  have hseg (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) :
      InInterval zstar a b (xs s, ys s) := by
    simpa [xs, ys] using interval_convex zstar a b z z' hz hz' s hs
  have hrowseg (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) :
      InInterval zstar a b (rowPot ε (logInput ε Z) (xs s) (ys s), ys s) := by
    have hr := row_interval_invariant ε (logInput ε Z) hε0.le (xs s, ys s)
      zstar a b hhalf
      ⟨fun i => (hseg s hs).1 i |>.1, fun j => (hseg s hs).2 j |>.1⟩
      ⟨fun i => (hseg s hs).1 i |>.2, fun j => (hseg s hs).2 j |>.2⟩
    exact ⟨fun i => ⟨hr.1.1 i, hr.2.1 i⟩, fun j => ⟨hr.1.2 j, hr.2.2 j⟩⟩
  let F : Fin n ⊕ Fin n → ℝ → ℝ := fun r s =>
    Sum.elim (sweep ε (logInput ε Z) (xs s, ys s)).1
      (sweep ε (logInput ε Z) (xs s, ys s)).2 r
  let F' : Fin n ⊕ Fin n → ℝ → ℝ := fun r s =>
    let X := scaled (logInput ε Z) (xs s, ys s)
    let xp := rowPot ε (logInput ε Z) (xs s) (ys s)
    let Y := scaled (logInput ε Z) (xp, ys s)
    let α := fun i => ε / (∑ l, X i l + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / (∑ k, Y k j + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    let vx := fun i => α i * v.1 i + (1 - α i) * ∑ j, P i j * v.2 j
    let vy := fun j => β j * v.2 j + (1 - β j) * ∑ i, Q j i * vx i
    Sum.elim vx vy r
  have hderiv : ∀ r s, s ∈ Set.Icc (0 : ℝ) 1 → HasDerivAt (F r) (F' r s) s := by
    intro r s hs
    have hsweep := sweep_state_osc ε hε0.le s (logInput ε Z) xs ys v.1 v.2
      (fun i => by
        convert (hasDerivAt_const s (z'.1 i)).add
          ((hasDerivAt_id s).mul_const (z.1 i - z'.1 i)) using 1
        · funext t; rfl
        · simp [v])
      (fun j => by
        convert (hasDerivAt_const s (z'.2 j)).add
          ((hasDerivAt_id s).mul_const (z.2 j - z'.2 j)) using 1
        · funext t; rfl
        · simp [v])
    cases r with
    | inl i => simpa [F, F'] using hsweep.1 i
    | inr j => simpa [F, F'] using hsweep.2 j
  have hbound : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ r r', |F' r s - F' r' s| ≤ sinkQ ε H * d := by
    intro s hs
    let X := scaled (logInput ε Z) (xs s, ys s)
    let xp := rowPot ε (logInput ε Z) (xs s) (ys s)
    let Y := scaled (logInput ε Z) (xp, ys s)
    let α := fun i => ε / (∑ l, X i l + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / (∑ k, Y k j + ε)
    let Q := fun j i => Y i j / ∑ k, Y k j
    have hXpos : ∀ i j, 0 < X i j := fun i j => Real.exp_pos _
    have hYpos : ∀ i j, 0 < Y i j := fun i j => Real.exp_pos _
    have hXs : ∀ i, 0 < ∑ j, X i j := fun i => Finset.sum_pos (fun _ _ => hXpos _ _) ⟨Classical.choice hi, Finset.mem_univ _⟩
    have hYs : ∀ j, 0 < ∑ i, Y i j := fun j => Finset.sum_pos (fun _ _ => hYpos _ _) ⟨Classical.choice hi, Finset.mem_univ _⟩
    have hP0 : ∀ i j, 0 ≤ P i j := fun i j => div_nonneg (hXpos i j).le (hXs i).le
    have hP1 : ∀ i, ∑ j, P i j = 1 := fun i => by simp [P, div_eq_mul_inv, ← Finset.sum_mul, (hXs i).ne']
    have hQ0 : ∀ j i, 0 ≤ Q j i := fun j i => div_nonneg (hYpos i j).le (hYs j).le
    have hQ1 : ∀ j, ∑ i, Q j i = 1 := fun j => by simp [Q, div_eq_mul_inv, ← Finset.sum_mul, (hYs j).ne']
    have hα : ∀ i, 0 ≤ α i ∧ α i ≤ A := by
      intro i
      constructor
      · exact div_nonneg hε0.le (add_pos (hXs i) hε0).le
      · apply (div_le_div_iff₀ (add_pos (hXs i) hε0) hden).2
        have := (hfloor (xs s, ys s) (hseg s hs)).1 i
        dsimp [X, h] at this ⊢
        nlinarith
    have hβ : ∀ j, 0 ≤ β j ∧ β j ≤ A := by
      intro j
      constructor
      · exact div_nonneg hε0.le (add_pos (hYs j) hε0).le
      · apply (div_le_div_iff₀ (add_pos (hYs j) hε0) hden).2
        have := (hfloor (xp, ys s) (hrowseg s hs)).2 j
        dsimp [Y, xp, h] at this ⊢
        nlinarith
    have htv : ∀ i k, ∑ j, max (P i j - P k j) 0 ≤ τ := by
      simpa [P, X, τ, sinkTau, sinkR] using state_row_tv ε H Z hn hε0.le hZ (xs s, ys s)
    have hb := block_jacobian_osc τ A d P Q α β v.1 v.2 hτ0 hτ1 hA0 hA1
      hP0 hP1 htv hQ0 hQ1 hα hβ hd
    have hqeq : 1 - (1 - A) ^ 2 * (1 - τ) = sinkQ ε H := by
      dsimp [A, h, τ]
      unfold sinkQ sinkGap
      have heq : 1 - ε / (sinkFloor ε H + ε) =
          sinkFloor ε H / (sinkFloor ε H + ε) := by
        have hnz : sinkFloor ε H + ε ≠ 0 := by simpa [h] using hden.ne'
        field_simp [hnz]
        ring
      rw [heq]
    intro r r'
    rw [← hqeq]
    exact hb r r'
  apply (oscLe_of_pairs _ _ _).1
  intro r r'
  have hm := pair_mvt F F' (sinkQ ε H * d) hderiv hbound r r'
  simpa [F, xs, ys] using hm

/-- Executed potential iterates contract geometrically, and consecutive iterates obey the corresponding bound. -/
theorem pot_contract (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (zstar : State n) (a b : ℝ) (habD : b - a ≤ sinkD ε H)
    (hfix : sweep ε (logInput ε Z) zstar = zstar)
    (hhalf : (rowPot ε (logInput ε Z) zstar.1 zstar.2, zstar.2) = zstar)
    (hinit : InInterval zstar a b (initPot ε (logInput ε Z)))
    (hstar : InInterval zstar a b zstar)
    (hpots : ∀ k, InInterval zstar a b (pot ε (logInput ε Z) k))
    (hfloor : ∀ w, InInterval zstar a b w →
      (∀ i, sinkFloor ε H ≤ ∑ j, scaled (logInput ε Z) w i j) ∧
      (∀ j, sinkFloor ε H ≤ ∑ i, scaled (logInput ε Z) w i j)) :
    (∀ k, OscLe (pot ε (logInput ε Z) k - zstar) (sinkD ε H * sinkQ ε H ^ k)) ∧
    ∀ k, OscLe (pot ε (logInput ε Z) (k + 1) - pot ε (logInput ε Z) k)
      ((1 + sinkQ ε H) * sinkD ε H * sinkQ ε H ^ k) := by
  have hc := sweep_contract hn ε H Z hε0 hε1 hZ zstar a b hhalf hfloor
  have hfirst : ∀ k, OscLe (pot ε (logInput ε Z) k - zstar)
      (sinkD ε H * sinkQ ε H ^ k) := by
    intro k
    induction k with
    | zero => simpa [pot] using interval_width_osc _ _ _ _ _ hinit habD
    | succ k ih =>
      have h := hc (pot ε (logInput ε Z) k) zstar
        (sinkD ε H * sinkQ ε H ^ k) (hpots k)
        hstar ih
      simpa [pot, Function.iterate_succ_apply', hfix, pow_succ, mul_assoc, mul_left_comm,
        mul_comm] using h
  refine ⟨hfirst, ?_⟩
  intro k
  have hnext := hfirst (k + 1)
  have hcur := hfirst k
  have hneg : OscLe (-(pot ε (logInput ε Z) k - zstar))
      (sinkD ε H * sinkQ ε H ^ k) := by
    intro r s
    have helim (t : Fin n ⊕ Fin n) :
        Sum.elim (-(pot ε (logInput ε Z) k - zstar)).1
          (-(pot ε (logInput ε Z) k - zstar)).2 t =
        -Sum.elim (pot ε (logInput ε Z) k - zstar).1
          (pot ε (logInput ε Z) k - zstar).2 t := by
      cases t <;> rfl
    rw [helim, helim, show -Sum.elim (pot ε (logInput ε Z) k - zstar).1
      (pot ε (logInput ε Z) k - zstar).2 r -
      -Sum.elim (pot ε (logInput ε Z) k - zstar).1
      (pot ε (logInput ε Z) k - zstar).2 s =
      -(Sum.elim (pot ε (logInput ε Z) k - zstar).1
      (pot ε (logInput ε Z) k - zstar).2 r -
      Sum.elim (pot ε (logInput ε Z) k - zstar).1
      (pot ε (logInput ε Z) k - zstar).2 s) by ring, abs_neg]
    exact hcur r s
  have ht := oscillation_triangle
    (pot ε (logInput ε Z) (k + 1) - zstar)
    (-(pot ε (logInput ε Z) k - zstar))
    (sinkD ε H * sinkQ ε H ^ (k + 1)) (sinkD ε H * sinkQ ε H ^ k) hnext hneg
  convert ht using 1 <;> simp [pow_succ] <;> ring


end TensorEngine.SinkhornSensitivity
