/- First derivatives of the executed Sinkhorn potentials. -/
import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.Conditional
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian
import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc
import TensorEngine.Proofs.SinkhornSensitivity.BlockForced
import TensorEngine.Proofs.SinkhornSensitivity.LogSumExp
import TensorEngine.Proofs.SinkhornSensitivity.Constants
import TensorEngine.Proofs.SinkhornSensitivity.Scalar
import TensorEngine.Proofs.SinkhornSensitivity.SweepDeriv

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

/-- The explicitly differentiated potential iteration along a differentiable input curve. -/
noncomputable def potDeriv (ε : ℝ) (B : ℝ → Fin n → Fin n → ℝ)
    (B1 : ℝ → Fin n → Fin n → ℝ) : ℕ → ℝ → State n
  | 0, s =>
      (0, fun j => -(∑ i, Real.exp (B s i j) * B1 s i j) /
        ((∑ i, Real.exp (B s i j)) + ε))
  | k + 1, s =>
      let z := pot ε (B s) k
      let v := potDeriv ε B B1 k s
      let vx := fun i =>
        (∑ j, rowW ε (B s) z.1 z.2 i j * (B1 s i j + v.2 j)) +
          rowA ε (B s) z.1 z.2 i * v.1 i
      let vy := fun j =>
        (∑ i, colW ε (B s) (rowPot ε (B s) z.1 z.2) z.2 j i *
          (vx i - B1 s i j)) +
          colA ε (B s) (rowPot ε (B s) z.1 z.2) z.2 j * v.2 j
      (vx, vy)

/-- The explicit recursion `potDeriv` differentiates every executed potential iterate. -/
theorem pot_hasDerivAt [Nonempty (Fin n)] (ε : ℝ) (hε : 0 ≤ ε)
    (B B1 : ℝ → Fin n → Fin n → ℝ)
    (hB : ∀ s i j, HasDerivAt (fun r => B r i j) (B1 s i j) s) :
    ∀ k s,
      (∀ i, HasDerivAt (fun r => (pot ε (B r) k).1 i)
        ((potDeriv ε B B1 k s).1 i) s) ∧
      (∀ j, HasDerivAt (fun r => (pot ε (B r) k).2 j)
        ((potDeriv ε B B1 k s).2 j) s) := by
  classical
  intro k
  induction k with
  | zero =>
      intro s
      constructor
      · intro i
        simpa [pot, initPot, potDeriv] using (hasDerivAt_const s (0 : ℝ))
      · intro j
        have H := colPot_hasDerivAt ε hε s B
          (fun _ _ => 0) (fun _ _ => 0) (B1 s)
          (fun _ => 0) (fun _ => 0) (hB s)
          (fun i => hasDerivAt_const s (0 : ℝ))
          (fun j => hasDerivAt_const s (0 : ℝ)) j
        convert H using 1
        · simp [pot, initPot, colPot]
        · simp [potDeriv, colW, colA, div_mul_eq_mul_div, ← Finset.sum_div]
          ring
  | succ k ih =>
      intro s
      have hk := ih s
      let z : ℝ → State n := fun r => pot ε (B r) k
      let v : State n := potDeriv ε B B1 k s
      let vx : Fin n → ℝ := fun i =>
        (∑ j, rowW ε (B s) (z s).1 (z s).2 i j * (B1 s i j + v.2 j)) +
          rowA ε (B s) (z s).1 (z s).2 i * v.1 i
      have hx : ∀ i, HasDerivAt (fun r => rowPot ε (B r) (z r).1 (z r).2 i)
          (vx i) s := fun i => rowPot_hasDerivAt ε hε s B
            (fun r => (z r).1) (fun r => (z r).2) (B1 s) v.1 v.2
            (hB s) hk.1 hk.2 i
      constructor
      · intro i
        simpa [pot, Function.iterate_succ_apply', sweep, potDeriv, z, v, vx] using hx i
      · intro j
        have hy := colPot_hasDerivAt ε hε s B
          (fun r => rowPot ε (B r) (z r).1 (z r).2) (fun r => (z r).2)
          (B1 s) vx v.2 (hB s) hx hk.2 j
        simpa [pot, Function.iterate_succ_apply', sweep, potDeriv, z, v, vx] using hy

#print axioms pot_hasDerivAt

/-- The derivatives of every potential iterate have uniformly bounded oscillation. -/
theorem potDeriv_osc [Nonempty (Fin n)] (ε H : ℝ) (hε0 : 0 < ε) (hε1 : ε < 1)
    (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ 1)
    (B1 : ℝ → Fin n → Fin n → ℝ)
    (hBd : ∀ t i j, HasDerivAt (fun r => logInput ε (fun a b => Z a b + r * E a b) i j)
      (B1 t i j) t) (hB1 : ∀ t i j, |B1 t i j| ≤ 2)
    (s : ℝ) (hs : ∀ i j, |Z i j + s * E i j| ≤ H) :
    ∀ k, OscLe
      (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k s)
      (8 / sinkGap ε H) := by
  classical
  let Zs : Fin n → Fin n → ℝ := fun i j => Z i j + s * E i j
  let Bs := logInput ε Zs
  let h := sinkFloor ε H
  let a := ε / (h + ε)
  let q := sinkQ ε H
  have hn : 1 ≤ n := Fin.pos_iff_nonempty.mpr inferInstance
  have hH : 0 ≤ H := le_trans (abs_nonneg (Zs (Classical.choice inferInstance)
    (Classical.choice inferInstance))) (hs _ _)
  have hR : 1 ≤ sinkR H := Real.one_le_exp (by simp [sinkR]; linarith)
  have hτ0 : 0 ≤ sinkTau H := by
    rw [sinkTau]; positivity
  have hτ1 : sinkTau H ≤ 1 := by
    rw [sinkTau]; apply (div_le_one (by positivity)).2; linarith
  have hh : 0 < h := by
    dsimp [h, sinkFloor]
    positivity
  have ha0 : 0 ≤ a := by positivity
  have ha1 : a ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have hgap0 : 0 < sinkGap ε H := by
    rw [sinkGap]
    have : 0 < 1 - sinkTau H := by
      rw [sinkTau]
      have hd : 0 < sinkR H + 1 := by positivity
      rw [show 1 - (sinkR H - 1) / (sinkR H + 1) = 2 / (sinkR H + 1) by field_simp; ring]
      positivity
    positivity
  have hgap1 : sinkGap ε H ≤ 1 := by
    rw [sinkGap]
    have hr0 : 0 ≤ h / (h + ε) := by positivity
    have hr1 : h / (h + ε) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
    have hsquare : (h / (h + ε)) ^ 2 ≤ 1 := by nlinarith
    have ht : 0 ≤ 1 - sinkTau H ∧ 1 - sinkTau H ≤ 1 := by constructor <;> linarith
    have hm := mul_le_mul hsquare ht.2 ht.1 (by norm_num : 0 ≤ (1 : ℝ))
    nlinarith
  have hq0 : 0 ≤ q := by dsimp [q, sinkQ]; linarith
  have hC0 : 0 ≤ 8 / sinkGap ε H := div_nonneg (by norm_num) hgap0.le
  have hC2 : 2 ≤ 8 / sinkGap ε H := by
    apply (le_div_iff₀ hgap0).2
    nlinarith [hgap1]
  have hC4 : 4 ≤ 8 / sinkGap ε H := by
    apply (le_div_iff₀ hgap0).2
    nlinarith [hgap1]
  obtain ⟨zstar, lo, hi, hlohi, _hlo, _hhi, hwidth, hfix, hrowfix, hinit, hpot, hhalf, hmarg⟩ :=
    executed_interval hn ε H Zs hε0 hε1 hs
  have hbase : OscLe (potDeriv ε (fun t => logInput ε
      (fun a b => Z a b + t * E a b)) B1 0 s) (8 / sinkGap ε H) := by
    intro r r'
    have hy (j : Fin n) : |(potDeriv ε (fun t => logInput ε
        (fun a b => Z a b + t * E a b)) B1 0 s).2 j| ≤ 2 := by
      simp only [potDeriv]
      let S := ∑ i, Real.exp (Bs i j)
      have hS0 : 0 ≤ S := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
      calc
        |-(∑ i, Real.exp (Bs i j) * B1 s i j) / (S + ε)|
            ≤ (∑ i, Real.exp (Bs i j) * 2) / (S + ε) := by
              rw [abs_div, abs_neg, abs_of_pos (by positivity : 0 < S + ε)]
              apply div_le_div_of_nonneg_right _ (by positivity)
              calc
                |∑ i, Real.exp (Bs i j) * B1 s i j| ≤
                    ∑ i, |Real.exp (Bs i j) * B1 s i j| := Finset.abs_sum_le_sum_abs _ _
                _ ≤ ∑ i, Real.exp (Bs i j) * 2 := Finset.sum_le_sum fun i _ => by
                  rw [abs_mul, abs_of_pos (Real.exp_pos _)]
                  gcongr
                  exact hB1 s i j
        _ ≤ 2 := by
          rw [← Finset.sum_mul]
          apply (div_le_iff₀ (by positivity : 0 < S + ε)).2
          dsimp [S]
          nlinarith
    cases r with
    | inl i =>
      cases r' with
      | inl i' => simpa [potDeriv] using hC0
      | inr j =>
        simp only [Sum.elim_inl, Sum.elim_inr, potDeriv, Prod.fst, Prod.snd, zero_sub,
          abs_neg]
        simpa [potDeriv] using (hy j).trans hC2
    | inr j =>
      cases r' with
      | inl i =>
        simp only [Sum.elim_inr, Sum.elim_inl, potDeriv, Prod.fst, Prod.snd, sub_zero]
        simpa [potDeriv] using (hy j).trans hC2
      | inr j' =>
        calc
          |_ - _| ≤ |(potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 0 s).2 j| +
              |(potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 0 s).2 j'| := abs_sub _ _
          _ ≤ 2 + 2 := add_le_add (hy j) (hy j')
          _ ≤ 8 / sinkGap ε H := by norm_num at hC4 ⊢; exact hC4
  intro k
  induction k with
  | zero => exact hbase
  | succ k ih =>
    let z := pot ε Bs k
    let v := potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 k s
    let X := scaled Bs z
    let xr := rowPot ε Bs z.1 z.2
    let Y := scaled Bs (xr, z.2)
    let α := fun i => ε / ((∑ l, X i l) + ε)
    let P := fun i j => X i j / ∑ l, X i l
    let β := fun j => ε / ((∑ l, Y l j) + ε)
    let Q := fun j i => Y i j / ∑ l, Y l j
    let fx := fun i => ∑ j, rowW ε Bs z.1 z.2 i j * B1 s i j
    let vx := fun i => α i * v.1 i + (1 - α i) * ∑ j, P i j * v.2 j + fx i
    let fy := fun j => -∑ i, colW ε Bs xr z.2 j i * B1 s i j
    have hXm := (hmarg z (hpot k)).1
    have hYm := (hmarg (xr, z.2) (hhalf k)).2.1
    have hα : ∀ i, 0 ≤ α i ∧ α i ≤ a := by
      intro i; constructor
      · dsimp [α]
        exact div_nonneg hε0.le (add_nonneg (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) hε0.le)
      · dsimp [α, a]; apply div_le_div_of_nonneg_left hε0.le (by positivity)
        simpa [h, sinkFloor, sinkD, sinkR, X, Bs, Zs, Real.log_exp] using hXm i
    have hβ : ∀ j, 0 ≤ β j ∧ β j ≤ a := by
      intro j; constructor
      · dsimp [β]
        exact div_nonneg hε0.le (add_nonneg (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) hε0.le)
      · dsimp [β, a]; apply div_le_div_of_nonneg_left hε0.le (by positivity)
        simpa [h, sinkFloor, sinkD, sinkR, Y, xr, Bs, Zs, Real.log_exp] using hYm j
    have hP0 : ∀ i j, 0 ≤ P i j := fun i j => div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    have hP1 : ∀ i, ∑ j, P i j = 1 := by
      intro i; dsimp [P]; rw [← Finset.sum_div]; exact div_self (ne_of_gt (Finset.sum_pos' (fun _ _ => (Real.exp_pos _).le) ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩))
    have hQ0 : ∀ j i, 0 ≤ Q j i := fun j i => div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    have hQ1 : ∀ j, ∑ i, Q j i = 1 := by
      intro j; dsimp [Q]; rw [← Finset.sum_div]; exact div_self (ne_of_gt (Finset.sum_pos' (fun _ _ => (Real.exp_pos _).le) ⟨Classical.choice inferInstance, Finset.mem_univ _, Real.exp_pos _⟩))
    have htv : ∀ i l, ∑ j, max (P i j - P l j) 0 ≤ sinkTau H := by
      simpa [P, X, Bs, Zs, sinkTau, sinkR] using state_row_tv ε H Zs hn hε0.le hs z
    have hforce : (∀ i, |fx i| ≤ 2) ∧ ∀ j, |fy j| ≤ 2 := by
      have hd := (sweep_hasDerivAt ε hε0.le s 2
        (fun t => logInput ε (fun a b => Z a b + t * E a b))
        (fun _ => z.1) (fun _ => z.2) (B1 s) (fun _ => 0) (fun _ => 0)
        (hBd s)
        (fun i => hasDerivAt_const s _) (fun j => hasDerivAt_const s _)).2.2
      simpa [fx, fy, Bs, Zs, xr] using hd (hB1 s)
    have hout := block_forced_osc (sinkTau H) a (8 / sinkGap ε H) 2 P Q α β
      v.1 v.2 fx fy hτ0 hτ1 ha0 ha1 hP0 hP1 htv hQ0 hQ1 hα hβ ih
      (by norm_num) hforce.1 hforce.2
    have hcoef : 1 - (1 - a) ^ 2 * (1 - sinkTau H) = q := by
      have hone : 1 - a = h / (h + ε) := by
        dsimp [a]
        field_simp [ne_of_gt (by positivity : 0 < h + ε)]
        ring
      rw [hone]
      rfl
    have hpall := pot_hasDerivAt ε hε0.le
      (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 hBd
    have hsweep := sweep_hasDerivAt ε hε0.le s 2
      (fun t => logInput ε (fun a b => Z a b + t * E a b))
      (fun t => (pot ε (logInput ε (fun a b => Z a b + t * E a b)) k).1)
      (fun t => (pot ε (logInput ε (fun a b => Z a b + t * E a b)) k).2)
      (B1 s) v.1 v.2 (hBd s) (hpall k s).1 (hpall k s).2
    have hvx (i) : vx i = (potDeriv ε (fun t => logInput ε
        (fun a b => Z a b + t * E a b)) B1 (k + 1) s).1 i := by
      have hd : HasDerivAt (fun r => (pot ε (logInput ε
          (fun a b => Z a b + r * E a b)) (k + 1)).1 i) (vx i) s := by
        simpa [pot, Function.iterate_succ_apply', sweep, vx, α, P, fx, v, z, X, Bs, Zs]
          using hsweep.1 i
      exact HasDerivAt.unique hd ((hpall (k + 1) s).1 i)
    have hvy (j) : β j * v.2 j + (1 - β j) * ∑ i, Q j i * vx i + fy j =
        (potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) s).2 j := by
      have hd : HasDerivAt (fun r => (pot ε (logInput ε
          (fun a b => Z a b + r * E a b)) (k + 1)).2 j)
          (β j * v.2 j + (1 - β j) * ∑ i, Q j i * vx i + fy j) s := by
        simpa [pot, Function.iterate_succ_apply', sweep, vx, α, P, fx, X, β, Q, fy, v, Y, xr, z, Bs, Zs]
          using hsweep.2.1 j
      exact HasDerivAt.unique hd ((hpall (k + 1) s).2 j)
    rw [hcoef] at hout
    have : q * (8 / sinkGap ε H) + 4 * 2 = 8 / sinkGap ε H := by
      dsimp [q, sinkQ]
      field_simp [ne_of_gt hgap0]
      ring
    rw [this] at hout
    have hstate :
        (fun i => α i * v.1 i + (1 - α i) * ∑ j, P i j * v.2 j + fx i,
          fun j => β j * v.2 j + (1 - β j) * ∑ i, Q j i *
            (α i * v.1 i + (1 - α i) * ∑ l, P i l * v.2 l + fx i) + fy j) =
        potDeriv ε (fun t => logInput ε (fun a b => Z a b + t * E a b)) B1 (k + 1) s := by
      apply Prod.ext
      · funext i; exact hvx i
      · funext j; simpa [vx] using hvy j
    rw [hstate] at hout
    exact hout


/-- Each executed Sinkhorn log-entry has dimension-free directional sensitivity. -/
theorem sinkhorn_log_sensitivity (hn : 1 ≤ n) (ε H : ℝ) (hε0 : 0 < ε)
    (hε1 : ε < 1) (Z E : Fin n → Fin n → ℝ) (hZ : ∀ i j, |Z i j| ≤ H)
    (hE : ∀ i j, |E i j| ≤ 1) (K : ℕ) (hK : 1 ≤ K) (i j : Fin n) :
    ∃ d, HasDerivAt (fun s => Real.log (Ops.sinkhorn K ε
      (fun a b => Z a b + s * E a b) i j)) d 0 ∧
      |d| ≤ 2 + 8 / sinkGap ε H := by
  let B := fun s => logInput ε (fun a b => Z a b + s * E a b)
  choose B1 B2 hline using fun i j => logInput_line ε 1 hε0.le Z E hE i j
  have hBd : ∀ s i j, HasDerivAt (fun r => B r i j) (B1 i j s) s := fun s i j => (hline i j s).1
  let D : ℝ → Fin n → Fin n → ℝ := fun s i j => B1 i j s
  have hDb : ∀ s i j, |D s i j| ≤ 2 := fun s i j => by simpa [D] using (hline i j s).2.2.1
  let k := K - 1
  have hK' : K = k + 1 := by omega
  let v := potDeriv ε B D k 0
  letI : Nonempty (Fin n) := ⟨i⟩
  have hp := pot_hasDerivAt ε hε0.le B D hBd k 0
  have ho := potDeriv_osc ε H hε0 hε1 Z E hE D hBd hDb 0 (by simpa using hZ) k
  let d := D 0 i j - v.1 i + v.2 j
  refine ⟨d, ?_, ?_⟩
  · have heq (s : ℝ) : Ops.sinkhorn K ε (fun a b => Z a b + s * E a b) i j =
        Real.exp (B s i j - (pot ε (B s) k).1 i + (pot ε (B s) k).2 j) := by
      rw [hK', sinkhorn_eq_scaled k ε hε0.le hn]
      rfl
    have hd := ((hBd 0 i j).sub (hp.1 i)).add (hp.2 j)
    convert hd.exp.log (Real.exp_ne_zero _) using 1
    · funext s; rw [heq]; simp
    · simp [d, v, D]
  · have hov := ho (Sum.inr j) (Sum.inl i)
    dsimp [d, v]
    change |D 0 i j - (potDeriv ε B D k 0).1 i + (potDeriv ε B D k 0).2 j| ≤ _
    calc
      |D 0 i j - (potDeriv ε B D k 0).1 i + (potDeriv ε B D k 0).2 j|
          ≤ |D 0 i j| + |(potDeriv ε B D k 0).2 j - (potDeriv ε B D k 0).1 i| := by
            convert abs_add_le (D 0 i j)
              ((potDeriv ε B D k 0).2 j - (potDeriv ε B D k 0).1 i) using 1 <;> ring
      _ ≤ 2 + 8 / sinkGap ε H := add_le_add (hDb 0 i j) hov

#print axioms potDeriv_osc
#print axioms sinkhorn_log_sensitivity

end TensorEngine.SinkhornSensitivity
