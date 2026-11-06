import TensorEngine.Proofs.SinkhornSensitivity.HessianRow
import TensorEngine.Proofs.SinkhornSensitivity.HessianCol

/-! A uniform second-derivative estimate for one complete Sinkhorn sweep. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- One differentiated sweep contracts oscillation, up to the second-order forcing. -/
theorem potDeriv_second_step [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ t i j, HasDerivAt
      (fun r => logInput ε (fun a b => Z a b + r * E a b) i j) (B1 t i j) t)
    (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (B2 : Fin n → Fin n → ℝ) (s : ℝ)
    (hB2 : ∀ i j, HasDerivAt (fun r => B1 r i j) (B2 i j) s)
    (hB2b : ∀ i j, |B2 i j| ≤ 2)
    (hs : ∀ i j, |Z i j + s * E i j| ≤ H) (k : ℕ) (v : State n)
    (hvx : ∀ i, HasDerivAt (fun r =>
      (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).1 i)
      (v.1 i) s)
    (hvy : ∀ j, HasDerivAt (fun r =>
      (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k r).2 j)
      (v.2 j) s)
    (Vk : ℝ) (hVk0 : 0 ≤ Vk) (hv : OscLe v Vk)
    (hcross : ∀ i j, |(potDeriv ε
      (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) s).1 i -
      B1 s i j - (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k s).2 j| ≤
      sinkSecondSpan ε H) :
    ∃ v' : State n,
      (∀ i, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) r).1 i)
        (v'.1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (potDeriv ε
        (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) r).2 j)
        (v'.2 j) s) ∧
      OscLe v' (sinkQ ε H * Vk + 4 * sinkSecondForce ε H) ∧
      ∀ j, |v'.2 j - v.2 j| ≤ Vk + 2 * sinkSecondForce ε H := by
  classical
  let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
  let Zs := fun i j => Z i j + s * E i j
  let z := pot ε (Bs s) k
  let X := scaled (Bs s) z
  let xr := rowPot ε (Bs s) z.1 z.2
  let Y := scaled (Bs s) (xr, z.2)
  let h := sinkFloor ε H
  let a := ε / (h + ε)
  let α := fun i => ε / ((∑ l, X i l) + ε)
  let P := fun i j => X i j / ∑ l, X i l
  let β := fun j => ε / ((∑ l, Y l j) + ε)
  let Q := fun j i => Y i j / ∑ l, Y l j
  have hn : 1 ≤ n := Fin.pos_iff_nonempty.mpr inferInstance
  have hH : 0 ≤ H := le_trans (abs_nonneg (Zs (Classical.choice inferInstance)
    (Classical.choice inferInstance))) (hs _ _)
  have hh : 0 < h := by dsimp [h, sinkFloor]; positivity
  have ha0 : 0 ≤ a := by positivity
  have ha1 : a ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have hR : 1 ≤ sinkR H := Real.one_le_exp (by simp; linarith)
  have hτ0 : 0 ≤ sinkTau H := by rw [sinkTau]; positivity
  have hτ1 : sinkTau H ≤ 1 := by
    rw [sinkTau]
    apply (div_le_one (by positivity)).2
    linarith
  obtain ⟨_zstar, _lo, _hi, _hlohi, _hlo, _hhi, _hwidth, _hfix, _hrowfix,
      _hinit, hpot, hhalf, hmarg⟩ := executed_interval hn ε H Zs hε0 hε1 hs
  have hXm := (hmarg z (hpot k)).1
  have hYm := (hmarg (xr, z.2) (hhalf k)).2.1
  have hα : ∀ i, 0 ≤ α i ∧ α i ≤ a := by
    intro i
    constructor
    · dsimp [α]
      exact div_nonneg hε0.le
        (add_nonneg (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) hε0.le)
    · dsimp [α, a]
      apply div_le_div_of_nonneg_left hε0.le (by positivity)
      simpa [h, sinkFloor, sinkD, sinkR, X, Bs, Zs, Real.log_exp] using hXm i
  have hβ : ∀ j, 0 ≤ β j ∧ β j ≤ a := by
    intro j
    constructor
    · dsimp [β]
      exact div_nonneg hε0.le
        (add_nonneg (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) hε0.le)
    · dsimp [β, a]
      apply div_le_div_of_nonneg_left hε0.le (by positivity)
      simpa [h, sinkFloor, sinkD, sinkR, Y, xr, Bs, Zs, Real.log_exp] using hYm j
  have hP0 : ∀ i j, 0 ≤ P i j := fun i j =>
    div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  have hP1 : ∀ i, ∑ j, P i j = 1 := by
    intro i
    dsimp [P]
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt (Finset.sum_pos' (fun _ _ => (Real.exp_pos _).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩))
  have hQ0 : ∀ j i, 0 ≤ Q j i := fun j i =>
    div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  have hQ1 : ∀ j, ∑ i, Q j i = 1 := by
    intro j
    dsimp [Q]
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt (Finset.sum_pos' (fun _ _ => (Real.exp_pos _).le)
      ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩))
  have htv : ∀ i l, ∑ j, max (P i j - P l j) 0 ≤ sinkTau H := by
    simpa [P, X, Bs, Zs, sinkTau, sinkR] using
      state_row_tv ε H Zs hn hε0.le hs z
  obtain ⟨fx, hfx, hdx⟩ := potDeriv_second_row ε H hε0 hε1 Z E hE B1 hB hB1
    B2 s hB2 hB2b hs k v hvx hvy
  let x2 := fun i => α i * v.1 i + (1 - α i) * ∑ j, P i j * v.2 j + fx i
  have hx2 : ∀ i, HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).1 i)
      (x2 i) s := by simpa [Bs, z, X, α, P, x2] using hdx
  obtain ⟨fy, hfy, hdy⟩ := potDeriv_second_col ε H hε0 hε1 Z E hE Bs rfl B1
    (by simpa [Bs] using hB) hB1 B2 s hB2 hB2b hs k v
    (by simpa [Bs] using hvx) (by simpa [Bs] using hvy) x2 hx2
    (by simpa [Bs] using hcross)
  let y2 := fun j => β j * v.2 j + (1 - β j) * ∑ i, Q j i * x2 i + fy j
  let v' : State n := (x2, y2)
  refine ⟨v', ?_, ?_, ?_, ?_⟩
  · simpa [v', Bs] using hx2
  · simpa [v', Bs, z, X, xr, Y, α, P, β, Q, y2] using hdy
  · have ho := block_forced_osc (sinkTau H) a Vk (sinkSecondForce ε H)
      P Q α β v.1 v.2 fx fy hτ0 hτ1 ha0 ha1 hP0 hP1 htv hQ0 hQ1 hα hβ hv
      (by rw [sinkSecondForce]; positivity) hfx hfy
    have hcoef : 1 - (1 - a) ^ 2 * (1 - sinkTau H) = sinkQ ε H := by
      have hone : 1 - a = h / (h + ε) := by
        dsimp [a]
        field_simp [ne_of_gt (by positivity : 0 < h + ε)]
        ring
      rw [hone]
      rfl
    rw [hcoef] at ho
    simpa [v', x2, y2] using ho
  · have havg := forced_avg Vk (sinkSecondForce ε H) P Q α β v.1 v.2 fx fy
      hP0 hP1 hQ0 hQ1
      (fun i => ⟨(hα i).1, (hα i).2.trans ha1⟩)
      (fun j => ⟨(hβ j).1, (hβ j).2.trans ha1⟩) hv
      (by rw [sinkSecondForce]; positivity) hfx hfy
    simpa [v', x2, y2] using havg.1

#print axioms potDeriv_second_step

end TensorEngine.SinkhornSensitivity
