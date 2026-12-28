/- P479 Corollary 2*(1): the Yang links are bounded by the refocusing sums, and the hat controls of Lemma 2* follow from
   the program and its size by one induction over the prefix. -/
import TensorEngine.Proofs.DyckTracking.Coef
import TensorEngine.Proofs.DyckTracking.PathCompare

open MeasureTheory ProbabilityTheory Finset Real
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Paths

variable {bw b' : ℕ → ℕ → ℝ} {Λ : ℝ} {m : ℕ}

/-- Enlarging every transition weight by a factor `Λ ≥ 1` enlarges the path weight at `k` by `Λ ^ k`. -/
lemma pathW_le_pow_mul (hΛ : 1 ≤ Λ) (hnn : ∀ k < m, ∀ j, 0 ≤ bw k j) (hb : ∀ k < m, ∀ j, 0 ≤ b' k j)
    (hle : ∀ k < m, ∀ j, bw k j ≤ Λ * b' k j) (t : ℕ) : ∀ k < m, pathW bw t k ≤ Λ ^ k * pathW b' t k := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    have hΛ0 : 0 ≤ Λ := zero_le_one.trans hΛ
    rw [pathW_rec, pathW_rec]
    have h1 : (if k = t then (1 : ℝ) else 0) ≤ Λ ^ k * if k = t then 1 else 0 := by
      split_ifs
      · simpa using one_le_pow₀ hΛ
      · simp
    have h2 : ∑ j ∈ range k, pathW bw t j * bw k j ≤ Λ ^ k * ∑ j ∈ range k, pathW b' t j * b' k j := by
      rw [mul_sum]
      refine sum_le_sum fun j hj => ?_
      have hjk := mem_range.1 hj
      have hP : 0 ≤ pathW b' t j := pathW_nonneg fun k' hk' => hb k' (hk'.trans_lt (hjk.trans hk))
      calc pathW bw t j * bw k j ≤ (Λ ^ j * pathW b' t j) * (Λ * b' k j) :=
            mul_le_mul (ih j hjk (hjk.trans hk)) (hle k hk j) (hnn k hk j) (by positivity)
        _ = Λ ^ (j + 1) * (pathW b' t j * b' k j) := by ring
        _ ≤ Λ ^ k * (pathW b' t j * b' k j) := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hΛ hjk)
            (mul_nonneg hP (hb k hk j))
    rw [mul_add]
    exact add_le_add h1 h2

/-- The budget through weights enlarged by `Λ ≥ 1` is at most `Λ ^ k` times the original. -/
lemma wbudget_le_pow_mul (hΛ : 1 ≤ Λ) (hnn : ∀ k' < m, ∀ j, 0 ≤ bw k' j) (hb : ∀ k' < m, ∀ j, 0 ≤ b' k' j)
    (hle : ∀ k' < m, ∀ j, bw k' j ≤ Λ * b' k' j) {t : ℕ} {w : ℕ → ℝ} (hw : ∀ j, 0 ≤ w j) :
    wbudget bw m t w ≤ Λ ^ m * wbudget b' m t w := by
  rw [wbudget, wbudget, mul_sum]
  refine sum_le_sum fun j hj => ?_
  have hjm := mem_range.1 hj
  have hP : 0 ≤ pathW b' t j := pathW_nonneg fun k' hk' => hb k' (hk'.trans_lt hjm)
  calc pathW bw t j * w j ≤ (Λ ^ j * pathW b' t j) * w j :=
        mul_le_mul_of_nonneg_right (pathW_le_pow_mul hΛ hnn hb hle t j hjm) (hw j)
    _ ≤ Λ ^ m * (pathW b' t j * w j) := by
        rw [← mul_assoc]
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hΛ hjm.le) hP) (hw j)

end Paths

section Yang

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j k : ℕ} {U : Usage C M 0} {n : PosProfile C}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

variable (U N ρ) in
/-- The Yang links of the first `k` returns are bounded by the refocusing sums, uniformly polynomially in the size. -/
def YangBound (k : ℕ) : Prop :=
  ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, ∀ j < k, ∀ t, yangW U (N i) j t ≤ B * ρ i ^ c * U.refocusSum (N i) j t

omit [Fintype C] [Nonempty C] in
lemma YangBound.zero : YangBound U N ρ 0 := ⟨0, 0, le_rfl, fun _ _ hj => absurd hj (Nat.not_lt_zero _)⟩

omit [Fintype C] [Nonempty C] in
/-- A relative bound on the Yang weights into a prefix gives the same bound on its transferred weights. -/
lemma yangT_le {Λ : ℝ} {j : ℕ} (hy : ∀ r, yangW U n j r ≤ Λ * U.refocusSum n j r) (l : ℕ) :
    yangT U n j l ≤ Λ * transfer U n j l := by
  simp only [yangT, transferWith, transfer, mul_sum]
  refine sum_le_sum fun r _ => ?_
  split_ifs
  · exact hy r
  · simp

variable (h : FreeReusable U K)
include h

lemma measurable_gate (hk : k < K) : Measurable (gate₀ U k) := by
  obtain ⟨A, d, -, hg⟩ := h.gate_osc₀ hk
  exact hg.meas

/-- The Yang coefficient is the Cameron–Martin pairing of the dual coordinate with the next input. -/
lemma yang_eq_integral (hk : k < K) (hp : ∀ j < k, 0 < pivot U n j) (t : Fin k) :
    yang U n k t = ∫ x, dualAt U n k t x * gate₀ U k (rowOf U n k x) ∂hatLaw U n k := by
  have hm : Measurable fun x : Row k => dualAt U n k t x * gate₀ U k (rowOf U n k x) :=
    (CameronMartin.measurable_dual _ t).mul ((measurable_gate h hk).comp (measurable_rowOf h hk.le))
  rw [CameronMartin.integral_gaussLaw _ hm]
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  have e : xAt U n k k ξ = gate₀ U k (rowOf U n k (hatMat U n k *ᵥ ξ)) := by
    rw [← row_eq h hk.le hp ξ]
    exact inpAt_eq le_rfl _
  beta_reduce
  rw [e]

/-- Lemma 2* at the next input: the Yang weight into the coordinate `k` is bounded by the refocusing sum of its use. -/
lemma yangBound_step (hk : k < K) (H : HatCtl U N ρ k) (hY : YangBound U N ρ k)
    (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, ∀ t, yangW U (N i) k t ≤ B * ρ i ^ c * U.refocusSum (N i) k t := by
  obtain ⟨A, d, -, hg⟩ := h.gate_osc_all
  obtain ⟨Bd, cd, hBd, hdual⟩ := dual_hat h hk.le H hρ d
  obtain ⟨By, cy, hBy, hyb⟩ := hY
  have hA := (hg k hk).nonneg
  refine ⟨Bd * A * (1 + By) ^ k, cd + cy * k, by positivity, fun i t => ?_⟩
  have hρ0 : 1 ≤ ρ i := one_le_size.trans (hρ i)
  have hρp : 0 < ρ i := zero_lt_one.trans_le hρ0
  by_cases ht : U.Opp t k
  swap
  · rw [yangW_eq_zero ht]
    exact mul_nonneg (by positivity) (refocus_nonneg U _ _ _)
  set Λ0 := By * ρ i ^ cy with hΛ0
  have hΛ0n : 0 ≤ Λ0 := by positivity
  have hle : ∀ j < k, ∀ l, yangT U (N i) j l ≤ (1 + Λ0) * transfer U (N i) j l := fun j hj l =>
    (yangT_le (fun r => hyb i j hj r) l).trans (by nlinarith [transfer_nonneg U (N i) j l])
  have hbud : wbudget (yangT U (N i)) k t (touched U k) ≤ (1 + Λ0) ^ k * budget U (N i) k t (touched U k) :=
    wbudget_le_pow_mul (by linarith) (fun j _ l => transferWith_nonneg U (fun k r => yangW_nonneg k r) j l)
      (fun j _ l => transfer_nonneg U (N i) j l) hle fun l => (touched_bounds U k l).1
  have hyang : |yang U (N i) k ⟨t, ht.1⟩| ≤ Bd * ρ i ^ cd * A * wbudget (yangT U (N i)) k t (touched U k) := by
    rw [yang_eq_integral h hk (H.positive i)]
    exact hdual ⟨t, ht.1⟩ i A (touched U k) (gate₀ U k) (hg k hk)
  have hγ : 0 ≤ U.edgeRatio k (N i) := (U.edgeRatio_pos k (N i)).le
  have hw : yangW U (N i) k t = U.edgeRatio k (N i) * |yang U (N i) k ⟨t, ht.1⟩| := by
    simp only [yangW, ht.1, dite_true, yangLink]
    rw [ite_eq_left ht.2, abs_mul]
    exact congrArg (· * |yang U (N i) k ⟨t, ht.1⟩|) (abs_of_nonneg hγ)
  have h5 : (1 + Λ0) ^ k ≤ (1 + By) ^ k * ρ i ^ (cy * k) := by
    rw [pow_mul, ← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ k
    nlinarith [one_le_pow₀ (n := cy) hρ0]
  calc yangW U (N i) k t ≤ U.edgeRatio k (N i) *
        (Bd * ρ i ^ cd * A * ((1 + Λ0) ^ k * budget U (N i) k t (touched U k))) :=
        hw ▸ mul_le_mul_of_nonneg_left (hyang.trans (mul_le_mul_of_nonneg_left hbud (by positivity))) hγ
    _ = (Bd * ρ i ^ cd * A * (1 + Λ0) ^ k) * (U.edgeRatio k (N i) * budget U (N i) k t (touched U k)) := by ring
    _ = (Bd * ρ i ^ cd * A * (1 + Λ0) ^ k) * U.refocusSum (N i) k t := by rw [budget_close ht]
    _ ≤ (Bd * A * (1 + By) ^ k * ρ i ^ (cd + cy * k)) * U.refocusSum (N i) k t := by
        refine mul_le_mul_of_nonneg_right ?_ (refocus_nonneg U _ _ _)
        calc Bd * ρ i ^ cd * A * (1 + Λ0) ^ k ≤ Bd * ρ i ^ cd * A * ((1 + By) ^ k * ρ i ^ (cy * k)) :=
              mul_le_mul_of_nonneg_left h5 (by positivity)
          _ = _ := by
            rw [pow_add]
            ring

omit h [Fintype C] [Nonempty C] in
lemma YangBound.succ (h1 : ∀ i, 1 ≤ ρ i) (hY : YangBound U N ρ k)
    (hn : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, ∀ t, yangW U (N i) k t ≤ B * ρ i ^ c * U.refocusSum (N i) k t) :
    YangBound U N ρ (k + 1) := by
  obtain ⟨B, c, hB, hb⟩ := hY
  obtain ⟨B', c', hB', hb'⟩ := hn
  refine ⟨B + B', c + c', add_nonneg hB hB', fun i j hj t => ?_⟩
  have hρ0 : 0 ≤ ρ i := zero_le_one.trans (h1 i)
  rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
  · refine (hb i j hj t).trans (mul_le_mul_of_nonneg_right ?_ (refocus_nonneg U _ _ _))
    exact mul_le_mul (by linarith) (pow_le_pow_right₀ (h1 i) (by omega)) (pow_nonneg hρ0 _) (by linarith)
  · refine (hb' i t).trans (mul_le_mul_of_nonneg_right ?_ (refocus_nonneg U _ _ _))
    exact mul_le_mul (by linarith) (pow_le_pow_right₀ (h1 i) (by omega)) (pow_nonneg hρ0 _) (by linarith)

omit h [Fintype C] [Nonempty C] in
/-- Keep the last refocusing mass separate from the polynomial cost of the earlier prefix. -/
lemma YangBound.link (hY : YangBound U N ρ (k + 1)) (h1 : ∀ i, 1 ≤ ρ i) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, (∑ t : Fin k, |yangLink U (N i) k t|) ≤
      B * ρ i ^ c * refocusMass U (k + 1) (N i) := by
  obtain ⟨B, c, hB, hb⟩ := hY
  refine ⟨k * B, c, by positivity, fun i => ?_⟩
  have hρ0 := zero_le_one.trans (h1 i)
  calc ∑ t : Fin k, |yangLink U (N i) k t| ≤ ∑ _t : Fin k, B * ρ i ^ c * refocusMass U (k + 1) (N i) :=
        sum_le_sum fun t _ => by
          have e : |yangLink U (N i) k t| = yangW U (N i) k t := by simp [yangW, t.isLt]
          rw [e]
          exact (hb i k (Nat.lt_succ_self k) t).trans
            (mul_le_mul_of_nonneg_left (refocusSum_le_mass (Nat.lt_succ_self k) t.isLt) (by positivity))
    _ = _ := by
        simp
        ring

omit h [Fintype C] [Nonempty C] in
/-- The Yang links into the coordinate `k` are controlled by the size. -/
lemma ctl_link (hY : YangBound U N ρ (k + 1)) (hρ : ∀ i, size U (k + 1) (N i) ≤ ρ i) :
    Ctl ρ fun i => ∑ t : Fin k, |yangLink U (N i) k t| := by
  have h1 i := one_le_size.trans (hρ i)
  obtain ⟨B, c, hB, hb⟩ := hY.link h1
  refine ⟨B, c + 1, hB, fun i => ?_⟩
  rw [abs_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _), pow_succ, ← mul_assoc]
  have hρ0 := zero_le_one.trans (h1 i)
  exact (hb i).trans (mul_le_mul_of_nonneg_left (refocusMass_le_size.trans (hρ i)) (by positivity))

section Moments

variable {A : ℝ} {d : ℕ}

/-- The pivot is controlled by the moment of the row. -/
lemma ctl_pivot (hk : k < K) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r)) (h1 : ∀ i, 1 ≤ ρ i)
    (hp : ∀ i, ∀ j ≤ k, 0 < pivot U (N i) j) (hm : Ctl ρ fun i => hatMoment U (N i) k (2 * d)) :
    Ctl ρ fun i => pivot U (N i) k :=
  ((Ctl.const ρ (A ^ 2)).mul h1 hm).mono fun i => by
    rw [abs_of_pos (hp i k le_rfl)]
    exact (pivot_le_popGram h hk).trans ((popGram_le_hatMoment h hk (fun j hj => hp i j hj.le) hg le_rfl).trans
      (le_abs_self _))

/-- The regression coefficients are controlled by the moments and the pivots. -/
lemma ctl_coef (hk : k < K) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r)) (h1 : ∀ i, 1 ≤ ρ i)
    (hp : ∀ i, ∀ j < k, 0 < pivot U (N i) j) (hρ : ∀ i, size U k (N i) ≤ ρ i)
    (hm : Ctl ρ fun i => hatMoment U (N i) k (2 * d)) :
    Ctl ρ fun i => ∑ a, |hatCoef U (N i) k a| := by
  have hΛ i : 0 ≤ A ^ 2 * hatMoment U (N i) k (2 * d) :=
    mul_nonneg (sq_nonneg A) (integral_nonneg fun x => by positivity)
  have hD i : 0 ≤ (√(pivotFloor U k (N i)))⁻¹ := inv_nonneg.2 (sqrt_nonneg _)
  have hC := (((Ctl.const ρ 1).add h1 (((ctl_inv_sqrt_pivotFloor h1 hρ).mul h1 ((Ctl.const ρ 1).add h1
    ((Ctl.const ρ (A ^ 2)).mul h1 hm)))))).pow h1 k
  refine hC.mono fun i => ?_
  rw [abs_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)]
  refine (sum_abs_hatCoef_le h hk (hΛ i) (hD i) (fun t ht => (popGram_le_hatMoment h hk (hp i) hg ht))
    fun j hj => ?_).trans (le_abs_self _)
  have hf := pivotFloor_pos (U := U) (k := k) (n := N i)
  have hs : √(pivotFloor U k (N i)) ≤ √(pivot U (N i) j) := sqrt_le_sqrt (pivotFloor_le_pivot hj (hp i j hj))
  rw [inv_mul_eq_div, le_div_iff₀ (sqrt_pos.2 hf)]
  linarith

omit h in
/-- The new hat and the new row slot stay polynomial in the earlier hats, row and the fresh noise. -/
lemma hatStep_moment_le (hk : k < K) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r)) (x : Row k)
    (ξ : ℝ) (p : ℕ) :
    (1 + ‖hatStep U n k (x, ξ)‖ + ‖rowOf U n (k + 1) (hatStep U n k (x, ξ))‖) ^ p ≤
      (1 + 2 * ∑ a, |hatCoef U n k a| + 2 * √(pivot U n k) + (∑ t : Fin k, |yangLink U n k t|) * A) ^ p *
        (1 + ‖x‖ + ‖rowOf U n k x‖) ^ (d * p) * (1 + |ξ|) ^ p := by
  have hA : 0 ≤ A := (hg k hk).nonneg
  set Cc := ∑ a, |hatCoef U n k a| with hCc
  set s := √(pivot U n k) with hs
  set Λ := ∑ t : Fin k, |yangLink U n k t| with hΛ
  set z := rowOf U n k x with hz
  set y := hatCoef U n k ⬝ᵥ x + s * ξ with hy
  set X := 1 + ‖x‖ + ‖z‖ with hX
  have hCc0 : 0 ≤ Cc := sum_nonneg fun _ _ => abs_nonneg _
  have hs0 : 0 ≤ s := sqrt_nonneg _
  have hΛ0 : 0 ≤ Λ := sum_nonneg fun _ _ => abs_nonneg _
  have hX1 : 1 ≤ X := by linarith [norm_nonneg x, norm_nonneg z]
  have hXd : X ≤ X ^ d := by simpa using pow_le_pow_right₀ hX1 hd
  have h1d : 1 ≤ X ^ d := one_le_pow₀ hX1
  have hξ := abs_nonneg ξ
  have hyb : |y| ≤ Cc * ‖x‖ + s * |ξ| :=
    (abs_add_le _ _).trans (add_le_add (CameronMartin.abs_dot_le le_rfl x) (by rw [abs_mul, abs_of_nonneg hs0]))
  have hyS : |yangShift U n k z| ≤ Λ * (A * X ^ d) := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    rw [hΛ, sum_mul]
    refine sum_le_sum fun t _ => ?_
    rw [abs_mul, inpAt_eq t.isLt.le]
    refine mul_le_mul_of_nonneg_left (((hg t (t.isLt.trans hk)).growth _).trans ?_) (abs_nonneg _)
    have hr := norm_restrRow_le t.isLt.le z
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg x]) d) hA
  have e : hatStep U n k (x, ξ) = append x y := rfl
  have hT : 1 + ‖hatStep U n k (x, ξ)‖ + ‖rowOf U n (k + 1) (hatStep U n k (x, ξ))‖ ≤
      (1 + 2 * Cc + 2 * s + Λ * A) * X ^ d * (1 + |ξ|) := by
    rw [e, rowOf_append]
    have h2 := Limits.norm_snoc_le x y
    have h3 := Limits.norm_snoc_le z (y + yangShift U n k z)
    have h4 := abs_add_le y (yangShift U n k z)
    simp only [append]
    have key : 1 + ‖Fin.snoc (α := fun _ => ℝ) x y‖ + ‖Fin.snoc (α := fun _ => ℝ) z (y + yangShift U n k z)‖ ≤
        X + 2 * |y| + |yangShift U n k z| := by
      linarith
    have hW1 : 1 + |ξ| ≤ X ^ d * (1 + |ξ|) := le_mul_of_one_le_left (by positivity) h1d
    have f1 : X ≤ X ^ d * (1 + |ξ|) := hXd.trans (le_mul_of_one_le_right (by positivity) (by linarith))
    have f3 : X ^ d ≤ X ^ d * (1 + |ξ|) := le_mul_of_one_le_right (by positivity) (by linarith)
    have f4 : ‖x‖ ≤ X ^ d * (1 + |ξ|) := by linarith [norm_nonneg z]
    have f2 : |ξ| ≤ X ^ d * (1 + |ξ|) := by linarith
    have c1 := mul_le_mul_of_nonneg_left f4 hCc0
    have c2 := mul_le_mul_of_nonneg_left f2 hs0
    have c3 := mul_le_mul_of_nonneg_left f3 (mul_nonneg hΛ0 hA)
    nlinarith [key, hyb, hyS]
  calc _ ≤ ((1 + 2 * Cc + 2 * s + Λ * A) * X ^ d * (1 + |ξ|)) ^ p := pow_le_pow_left₀ (by positivity) hT p
    _ = _ := by
        rw [mul_pow, mul_pow, ← pow_mul, mul_comm d p]

/-- Integrating the new hat out: the moments of the next level are polynomial in those of this one. -/
lemma hatMoment_succ_le (hk : k < K) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r)) (p : ℕ) :
    hatMoment U n (k + 1) p ≤
      (1 + 2 * ∑ a, |hatCoef U n k a| + 2 * √(pivot U n k) + (∑ t : Fin k, |yangLink U n k t|) * A) ^ p *
        hatMoment U n k (d * p) * ∫ ξ, (1 + |ξ|) ^ p ∂gaussianReal 0 1 := by
  have hm : Measurable fun x : Row (k + 1) => (1 + ‖x‖ + ‖rowOf U n (k + 1) x‖) ^ p := by
    have := measurable_rowOf h hk (n := n)
    fun_prop
  rw [hatMoment, hat_kernel h hk, integral_map (measurable_hatStep k).aemeasurable hm.aestronglyMeasurable]
  have hi : Integrable (fun q : Row k × ℝ => (1 + ‖q.1‖ + ‖rowOf U n k q.1‖) ^ (d * p) * (1 + |q.2|) ^ p)
      ((hatLaw U n k).prod (gaussianReal 0 1)) :=
    (integrable_moment h hk.le (d * p)).mul_prod (Limits.integrable_one_add_abs_pow p 1)
  calc _ ≤ ∫ q, (1 + 2 * ∑ a, |hatCoef U n k a| + 2 * √(pivot U n k) + (∑ t : Fin k, |yangLink U n k t|) * A) ^ p *
        ((1 + ‖q.1‖ + ‖rowOf U n k q.1‖) ^ (d * p) * (1 + |q.2|) ^ p) ∂(hatLaw U n k).prod (gaussianReal 0 1) :=
        integral_mono_of_nonneg (ae_of_all _ fun q => by positivity) (hi.const_mul _)
          (ae_of_all _ fun q => by
            refine (hatStep_moment_le hk hd hg q.1 q.2 p).trans (le_of_eq ?_)
            ring)
    _ = _ := by
        rw [integral_const_mul, integral_prod_mul (fun x : Row k => (1 + ‖x‖ + ‖rowOf U n k x‖) ^ (d * p))
          (fun ξ : ℝ => (1 + |ξ|) ^ p)]
        ring

/-- The moments of the next level are controlled by the controls of this one. -/
lemma ctl_hatMoment_succ (hk : k < K) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r))
    (h1 : ∀ i, 1 ≤ ρ i) (hp : ∀ i, 0 < pivot U (N i) k) (Hc : Ctl ρ fun i => ∑ a, |hatCoef U (N i) k a|)
    (Hs : Ctl ρ fun i => pivot U (N i) k) (Hl : Ctl ρ fun i => ∑ t : Fin k, |yangLink U (N i) k t|)
    (Hm : ∀ p, Ctl ρ fun i => hatMoment U (N i) k p) (p : ℕ) :
    Ctl ρ fun i => hatMoment U (N i) (k + 1) p := by
  have hQ := (((((Ctl.const ρ 1).add h1 ((Ctl.const ρ 2).mul h1 Hc)).add h1
    ((Ctl.const ρ 2).mul h1 (Ctl.sqrt h1 Hs fun i => (hp i).le))).add h1 (Hl.mul h1 (Ctl.const ρ A)))).pow h1 p
  refine ((hQ.mul h1 (Hm (d * p))).mul h1 (Ctl.const ρ (∫ ξ, (1 + |ξ|) ^ p ∂gaussianReal 0 1))).mono fun i => ?_
  rw [abs_of_nonneg (integral_nonneg fun x => by positivity)]
  exact (hatMoment_succ_le h hk hd hg p).trans (le_abs_self _)

end Moments

variable (U N ρ) in
/-- The controls of the hat recursion and the Yang bound on the first `k` returns. -/
structure ReusePopulation (k : ℕ) : Prop where
  hat : HatCtl U N ρ k
  yang : YangBound U N ρ k

omit h [Fintype C] [Nonempty C] in
lemma ReusePopulation.zero : ReusePopulation U N ρ 0 := by
  refine ⟨⟨fun _ j hj => absurd hj (Nat.not_lt_zero _), fun j hj => absurd hj (Nat.not_lt_zero _),
    fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj p => ?_⟩,
    YangBound.zero⟩
  obtain rfl : j = 0 := Nat.le_zero.1 hj
  refine (Ctl.const ρ 1).mono fun i => ?_
  have hn : ∀ y : Row 0, ‖y‖ = 0 := fun y => by rw [Subsingleton.elim y 0, norm_zero]
  simp [hatMoment, hn]

/-- One step of the induction over the prefix. -/
theorem ReusePopulation.succ (hk : k < K) (hz : ∀ i, ∀ j < k + 1, 0 < pivot U (N i) j)
    (hρ : ∀ i, size U (k + 1) (N i) ≤ ρ i) (H : ReusePopulation U N ρ k) : ReusePopulation U N ρ (k + 1) := by
  have h1 : ∀ i, 1 ≤ ρ i := fun i => one_le_size.trans (hρ i)
  have hρk : ∀ i, size U k (N i) ≤ ρ i := fun i => (size_mono (Nat.le_succ k)).trans (hρ i)
  obtain ⟨A, d, hd, hg⟩ := h.gate_osc_all
  have hY := H.yang.succ h1 (yangBound_step h hk H.hat H.yang hρk)
  have hlink := ctl_link hY hρ
  have hscale := ctl_pivot h hk hg h1 (fun i j hj => hz i j (Nat.lt_succ_of_le hj)) (H.hat.moment k le_rfl (2 * d))
  have hcoef := ctl_coef h hk hg h1 (fun i j hj => hz i j (hj.trans (Nat.lt_succ_self k))) hρk
    (H.hat.moment k le_rfl (2 * d))
  have hmom := ctl_hatMoment_succ h hk hd hg h1 (fun i => hz i k (Nat.lt_succ_self k)) hcoef hscale hlink
    (H.hat.moment k le_rfl)
  refine ⟨⟨hz, fun j hj => ?_, fun j hj => ?_, fun j hj => ?_, fun j hj => ?_⟩, hY⟩
  · rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    exacts [H.hat.scale j hj, hscale]
  · rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    exacts [H.hat.coef j hj, hcoef]
  · rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    exacts [H.hat.link j hj, hlink]
  · intro p
    rcases Nat.lt_succ_iff_lt_or_eq.1 (Nat.lt_succ_of_le hj) with hj | rfl
    exacts [H.hat.moment j (Nat.le_of_lt_succ hj) p, hmom p]

/-- **Corollary 2*(1)**: the Yang links are bounded by the refocusing sums and the hat controls of Lemma 2* hold, for
every reusable prefix without a zero pivot, polynomially in the size. -/
theorem reuse_population (hk : k ≤ K) (hz : ∀ i, ∀ j < k, 0 < pivot U (N i) j)
    (hρ : ∀ i, size U k (N i) ≤ ρ i) : ReusePopulation U N ρ k := by
  induction k with
  | zero => exact ReusePopulation.zero
  | succ k ih =>
    exact (ih (Nat.le_of_succ_le hk) (fun i j hj => hz i j (hj.trans (Nat.lt_succ_self k)))
      (fun i => (size_mono (Nat.le_succ k)).trans (hρ i))).succ h hk hz hρ

/-- **Lemma 2*, unconditionally**: the dual cancellation for every reusable prefix without a zero pivot. -/
theorem dual_reuse (hk : k ≤ K) (hz : ∀ i, ∀ j < k, 0 < pivot U (N i) j) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    DualCancellation U N ρ k :=
  dual_hat h hk (reuse_population h hk hz hρ).hat hρ

end Yang

end TensorEngine.DyckTracking
