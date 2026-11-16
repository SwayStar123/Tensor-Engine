/- NE⊗OR⊤ programs: bounded G-var moments give bounded moments of the registers. A register is a V-statistic of a
   pseudo-Lipschitz kernel, so |h^c_α| ≤ C (1 + ‖R_α‖)^(p+1) (momA (p+1))^(r_c) (`reg_abs_le`), and by induction over
   the lines every moment of the rows (g_α, h_α) is bounded in probability when those of the G-vars are
   (`momBdd_rows`). -/
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.Outer.Limit
import TensorEngine.Proofs.Programs.Outer.Vstat

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Outer

variable {r : ℕ → ℕ} {ψ : Kern r} {n : ℕ}

/-- A register is bounded by its row and the row moments. -/
lemma reg_abs_le {a c : ℕ} {L : ℝ} {p : ℕ}
    (hc : PLn (fun q : (Fin (c + c) → ℝ) × (Fin (r c) → Fin (c + c) → ℝ) => ψ c q.1 q.2) L p)
    (G : Fin n → Fin a → ℝ) (h : c ≤ a) (α : Fin n) :
    |reg r ψ G c α| ≤ (|ψ c 0 0| + |L|) * (1 + ‖row r ψ G c h α‖) ^ (p + 1)
      * momA (p + 1) (row r ψ G c h) ^ r c := by
  rw [reg_of_le r ψ G h α]
  exact vstat_abs_le (g := fun z => (1 + ‖z‖) ^ (p + 1)) (fun w => hc.growth_split (row r ψ G c h α) w)
    (row r ψ G c h)

/-- The row of line c + 1 is bounded by the G-var row, the row of line c and register c. -/
lemma norm_row_succ_le {a c : ℕ} (G : Fin n → Fin a → ℝ) (h : c + 1 ≤ a) (α : Fin n) :
    ‖row r ψ G (c + 1) h α‖ ≤ ‖G α‖ + ‖row r ψ G c (Nat.le_of_succ_le h) α‖ + |reg r ψ G c α| := by
  have h0 := norm_nonneg (G α)
  have h1 := norm_nonneg (row r ψ G c (Nat.le_of_succ_le h) α)
  have h2 := abs_nonneg (reg r ψ G c α)
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun d => ?_) (fun d => ?_) i
  · have e : row r ψ G (c + 1) h α (Fin.castAdd (c + 1) d) = G α (Fin.castLE h d) := by
      simp only [row, Fin.append_left]
    rw [e]
    linarith [norm_le_pi_norm (G α) (Fin.castLE h d)]
  · have e : row r ψ G (c + 1) h α (Fin.natAdd (c + 1) d) = reg r ψ G d α := by
      simp only [row, Fin.append_right]
    rw [e]
    rcases Fin.eq_castSucc_or_eq_last d with ⟨d, rfl⟩ | rfl
    · have e2 : row r ψ G c (Nat.le_of_succ_le h) α (Fin.natAdd c d) = reg r ψ G d α := by
        simp only [row, Fin.append_right]
      have := norm_le_pi_norm (row r ψ G c (Nat.le_of_succ_le h) α) (Fin.natAdd c d)
      rw [e2] at this
      exact this.trans (by linarith)
    · rw [Real.norm_eq_abs]
      exact le_add_of_nonneg_left (by positivity)

lemma one_add_pow_le (x : ℝ) (hx : 0 ≤ x) (q : ℕ) : (1 + x) ^ q ≤ 2 ^ q * (1 + x ^ q) := by
  rcases le_total x 1 with h | h
  · calc (1 + x) ^ q ≤ 2 ^ q := pow_le_pow_left₀ (by linarith) (by linarith) q
      _ ≤ 2 ^ q * (1 + x ^ q) := le_mul_of_one_le_right (by positivity) (by linarith [pow_nonneg hx q])
  · calc (1 + x) ^ q ≤ (2 * x) ^ q := pow_le_pow_left₀ (by linarith) (by linarith) q
      _ = 2 ^ q * x ^ q := mul_pow _ _ _
      _ ≤ 2 ^ q * (1 + x ^ q) := by gcongr; linarith

variable {M : ℕ}

/-- Bounded moments of an array bound its moment averages. -/
lemma tight_momA {k : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} (hB : NoRank.MomBdd G) (q : ℕ) :
    Stab.BddInProb fun n Ws => momA q (G n Ws) := by
  refine Tight.mono (Eventually.of_forall fun n Ws => ?_) (((tight_const 1).add (hB q)).const_mul
    (by positivity : (0 : ℝ) ≤ 2 ^ q))
  unfold momA
  calc (∑ i, (1 + ‖G n Ws i‖) ^ q) / n ≤ (∑ i, 2 ^ q * (1 + ‖G n Ws i‖ ^ q)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => one_add_pow_le _ (norm_nonneg _) q) (Nat.cast_nonneg n)
    _ = 2 ^ q * ((∑ _i : Fin n, (1 : ℝ)) / n + (∑ i, ‖G n Ws i‖ ^ q) / n) := by
        rw [← mul_sum, sum_add_distrib, mul_div_assoc, add_div]
    _ ≤ 2 ^ q * (1 + (∑ i, ‖G n Ws i‖ ^ q) / n) := by
        gcongr
        exact avg_const_le zero_le_one

/-- Bounded moment averages give bounded moments. -/
lemma momBdd_of_tight {k : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    (h : ∀ q, Stab.BddInProb fun n Ws => momA q (G n Ws)) : NoRank.MomBdd G := fun q =>
  Tight.mono (Eventually.of_forall fun n Ws => div_le_div_of_nonneg_right (sum_le_sum fun i _ =>
    pow_le_pow_left₀ (norm_nonneg _) (by linarith [norm_nonneg (G n Ws i)]) q) (Nat.cast_nonneg n)) (h q)

/-- The moments of the rows of line c + 1 are bounded, pathwise, by those of the G-vars and of the rows of line c. -/
lemma momA_row_succ_le {a c : ℕ} {L : ℝ} {p : ℕ}
    (hc : PLn (fun q : (Fin (c + c) → ℝ) × (Fin (r c) → Fin (c + c) → ℝ) => ψ c q.1 q.2) L p)
    (G : Fin n → Fin a → ℝ) (h : c + 1 ≤ a) (q : ℕ) :
    momA q (row r ψ G (c + 1) h) ≤ (1 + (|ψ c 0 0| + |L|) * momA (p + 1) (row r ψ G c (Nat.le_of_succ_le h)) ^ r c) ^ q *
      (momA (2 * q) G + momA (2 * q * (p + 1)) (row r ψ G c (Nat.le_of_succ_le h))) := by
  set C := |ψ c 0 0| + |L|
  set m := C * momA (p + 1) (row r ψ G c (Nat.le_of_succ_le h)) ^ r c
  have hm : 0 ≤ m := by
    have := momA_nonneg (p + 1) (row r ψ G c (Nat.le_of_succ_le h))
    positivity
  have hα : ∀ α, (1 + ‖row r ψ G (c + 1) h α‖) ^ q ≤ (1 + m) ^ q
      * ((1 + ‖G α‖) ^ (2 * q) + (1 + ‖row r ψ G c (Nat.le_of_succ_le h) α‖) ^ (2 * q * (p + 1))) :=
    fun α => by
      set x := ‖G α‖
      set y := ‖row r ψ G c (Nat.le_of_succ_le h) α‖
      have hx : 0 ≤ x := norm_nonneg _
      have hy : 0 ≤ y := norm_nonneg _
      have hreg : |reg r ψ G c α| ≤ m * (1 + y) ^ (p + 1) := by
        have := reg_abs_le hc G (Nat.le_of_succ_le h) α
        simp only [m]
        linarith
      have hy1 : 1 ≤ (1 + y) ^ (p + 1) := one_le_pow₀ (by linarith)
      have hb : 1 + ‖row r ψ G (c + 1) h α‖ ≤ (1 + m) * ((1 + x) * (1 + y) ^ (p + 1)) := by
        have := norm_row_succ_le (ψ := ψ) G h α
        set Y := (1 + y) ^ (p + 1)
        have hY : 1 + y ≤ Y := le_self_pow₀ (by linarith) (by omega)
        have h1 : (1 + x) * (1 + y) ≤ (1 + x) * Y := mul_le_mul_of_nonneg_left hY (by linarith)
        have h2 : 0 ≤ m * x * Y := mul_nonneg (mul_nonneg hm hx) (by linarith)
        nlinarith [mul_nonneg hx hy]
      calc (1 + ‖row r ψ G (c + 1) h α‖) ^ q ≤ ((1 + m) * ((1 + x) * (1 + y) ^ (p + 1))) ^ q :=
            pow_le_pow_left₀ (by positivity) hb q
        _ = (1 + m) ^ q * ((1 + x) ^ q * (1 + y) ^ (q * (p + 1))) := by rw [mul_pow, mul_pow, ← pow_mul,
            mul_comm (p + 1) q]
        _ ≤ (1 + m) ^ q * ((1 + x) ^ (2 * q) + (1 + y) ^ (2 * q * (p + 1))) := by
            gcongr
            have e1 : (1 + x) ^ (2 * q) = ((1 + x) ^ q) ^ 2 := by rw [← pow_mul, mul_comm]
            have e2 : (1 + y) ^ (2 * q * (p + 1)) = ((1 + y) ^ (q * (p + 1))) ^ 2 := by
              rw [← pow_mul]
              ring_nf
            rw [e1, e2]
            nlinarith [sq_nonneg ((1 + x) ^ q - (1 + y) ^ (q * (p + 1))),
              pow_nonneg (by linarith : (0 : ℝ) ≤ 1 + x) q,
              pow_nonneg (by linarith : (0 : ℝ) ≤ 1 + y) (q * (p + 1))]
  unfold momA
  calc (∑ α, (1 + ‖row r ψ G (c + 1) h α‖) ^ q) / n
      ≤ (∑ α, (1 + m) ^ q * ((1 + ‖G α‖) ^ (2 * q)
          + (1 + ‖row r ψ G c (Nat.le_of_succ_le h) α‖) ^ (2 * q * (p + 1)))) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun α _ => hα α) (Nat.cast_nonneg n)
    _ = (1 + m) ^ q * ((∑ α, (1 + ‖G α‖) ^ (2 * q)) / n
          + (∑ α, (1 + ‖row r ψ G c (Nat.le_of_succ_le h) α‖) ^ (2 * q * (p + 1))) / n) := by
        rw [← mul_sum, mul_div_assoc, sum_add_distrib, add_div]

/-- **Bounded G-var moments give bounded row moments**: every moment of the rows (g_α, h_α) of the first c lines is
    bounded in probability when those of the G-vars are, for pseudo-Lipschitz kernels. -/
theorem momBdd_rows (hψ : KernPL r ψ) {a : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin a → ℝ}
    (hB : NoRank.MomBdd G) : ∀ c (h : c ≤ a), NoRank.MomBdd fun n Ws => row r ψ (G n Ws) c h := by
  suffices ∀ c (h : c ≤ a) q, Stab.BddInProb fun n Ws => momA q (row r ψ (G n Ws) c h) from
    fun c h => momBdd_of_tight (this c h)
  intro c
  induction c with
  | zero =>
      intro h q
      refine Tight.mono (Eventually.of_forall fun n Ws => ?_) (tight_const 1)
      have e : ∀ α, ‖row r ψ (G n Ws) 0 h α‖ = 0 := fun α => by
        rw [norm_eq_zero]
        funext i
        exact i.elim0
      simp only [momA, e, add_zero, one_pow]
      exact avg_const_le zero_le_one
  | succ c ih =>
      intro h q
      obtain ⟨L, p, hc⟩ := hψ c
      have hC : 0 ≤ |ψ c 0 0| + |L| := by positivity
      have hM := ((ih (Nat.le_of_succ_le h) (p + 1)).pow (fun _ _ => momA_nonneg _ _) (r c)).const_mul hC
      refine Tight.mono (Eventually.of_forall fun n Ws => momA_row_succ_le hc (G n Ws) h q)
        (((tight_const 1).add hM).pow (fun n Ws => by
          have := momA_nonneg (p + 1) (row r ψ (G n Ws) c (Nat.le_of_succ_le h))
          positivity) q |>.mul ((tight_momA hB (2 * q)).add (ih (Nat.le_of_succ_le h) (2 * q * (p + 1))))
          fun n Ws => add_nonneg (momA_nonneg _ _) (momA_nonneg _ _))

end TensorEngine.Programs.Outer
