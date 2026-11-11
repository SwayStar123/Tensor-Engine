import TensorEngine.Proofs.DepthRay.LooA
/-! Init stream limit on the truncated weights: leave-two-out block sign flips in L² (`init_fwd_L2`), with the shared L² helpers. -/

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

section Helpers

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ : ℝ} {n : ℕ}

lemma nrm_y_sub (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (x x' : Fin n → ℝ) :
    nrm (fun j => act (nz ε γ x j) - act (nz ε γ x' j)) ≤ A * (2 * |γ| / Real.sqrt ε) * nrm (fun i => x i - x' i) :=
  (nrm_act_sub_le hb _ _).trans (by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (nrm_nz_sub_le hε γ x x') hb.hA)

lemma nrm_self_sub (x : Fin n → ℝ) : nrm (fun i => x i - x i) = 0 := by
  simp [nrm, Programs.Stab.ms]

lemma nrm_sub3_le (x y z : Fin n → ℝ) :
    nrm (fun i => x i - z i) ≤ nrm (fun i => x i - y i) + nrm (fun i => y i - z i) := by
  have e : (fun i => x i - z i) = fun i => (x i - y i) + (y i - z i) := funext fun i => by ring
  rw [e]
  exact nrm_add_le _ _

lemma sq_le_two_mul_add {x a b : ℝ} (hx : 0 ≤ x) (h : x ≤ a + b) : x ^ 2 ≤ 2 * a ^ 2 + 2 * b ^ 2 := by
  nlinarith [sq_nonneg (a - b)]

lemma sqrt_div_sq {C : ℝ} (hC : 0 ≤ C) {L : ℝ} (hL : 0 < L) : (Real.sqrt C / Real.sqrt L) ^ 2 = C / L := by
  rw [div_pow, Real.sq_sqrt hC, Real.sq_sqrt hL.le]

/-- Minkowski in L² for five terms dominating a nonnegative function. -/
lemma l2_five {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {h f1 f2 f3 f4 f5 : Ω → ℝ} {a1 a2 a3 a4 a5 : ℝ}
    (m1 : MemLp f1 2 μ) (m2 : MemLp f2 2 μ) (m3 : MemLp f3 2 μ) (m4 : MemLp f4 2 μ) (m5 : MemLp f5 2 μ)
    (h1 : ∫ ω, f1 ω ^ 2 ∂μ ≤ a1 ^ 2) (h2 : ∫ ω, f2 ω ^ 2 ∂μ ≤ a2 ^ 2) (h3 : ∫ ω, f3 ω ^ 2 ∂μ ≤ a3 ^ 2)
    (h4 : ∫ ω, f4 ω ^ 2 ∂μ ≤ a4 ^ 2) (h5 : ∫ ω, f5 ω ^ 2 ∂μ ≤ a5 ^ 2) (ha1 : 0 ≤ a1) (ha2 : 0 ≤ a2)
    (ha3 : 0 ≤ a3) (ha4 : 0 ≤ a4) (ha5 : 0 ≤ a5) (h0 : ∀ ω, 0 ≤ h ω)
    (hle : ∀ ω, h ω ≤ f1 ω + f2 ω + f3 ω + f4 ω + f5 ω) :
    ∫ ω, h ω ^ 2 ∂μ ≤ (a1 + a2 + a3 + a4 + a5) ^ 2 := by
  have hs := l2_sum (Finset.univ : Finset (Fin 5)) (f := ![f1, f2, f3, f4, f5]) (a := ![a1, a2, a3, a4, a5])
    (fun i _ => by fin_cases i <;> assumption) (fun i _ => by fin_cases i <;> assumption)
    (fun i _ => by fin_cases i <;> assumption)
  simp only [Fin.sum_univ_five, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three,
    Matrix.cons_val_four] at hs
  exact (l2_mono ((((m1.add m2).add m3).add m4).add m5) h0 hle).trans hs

/-- The leave-two-out sum bound at j ≤ L blocks of size a₀/L and approximation error d₀/L². -/
lemma flip_bound_le {j L : ℕ} (hj : j ≤ L) (hL : 0 < L) {a0 d0 : ℝ} (ha0 : 0 ≤ a0) (hd0 : 0 ≤ d0) :
    (j : ℝ) * (a0 / L) ^ 2 + 2 * (j : ℝ) ^ 2 * (a0 / L * (d0 / (L : ℝ) ^ 2)) ≤ (a0 ^ 2 + 2 * (a0 * d0)) / L := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hjL : (j : ℝ) / L ≤ 1 := (div_le_one hLr).2 (by exact_mod_cast hj)
  have hj0 : 0 ≤ (j : ℝ) / L := by positivity
  have e : (j : ℝ) * (a0 / L) ^ 2 + 2 * (j : ℝ) ^ 2 * (a0 / L * (d0 / (L : ℝ) ^ 2))
      = (j / L) * (a0 ^ 2 / L) + (j / L) ^ 2 * (2 * (a0 * d0) / L) := by
    field_simp
  rw [e, add_div]
  have h1 : (j / L : ℝ) ^ 2 ≤ 1 := by nlinarith
  gcongr
  · exact (mul_le_of_le_one_left (by positivity) hjL)
  · exact (mul_le_of_le_one_left (by positivity) h1)

end Helpers

section InitFwd

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ c0 R : ℝ}

/-- **Init stream limit on the truncated weights:** E ms(x_j⁰ − u) ≤ C/L for every j ≤ L and n (α = 1). -/
theorem init_fwd_L2 (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u : Fin n → ℝ, ∀ j ≤ L,
      ∫ Ws, nrm (fun i => netX act ε γ (c0 / L) (tW R ∅ Ws) u j i - u i) ^ 2 ∂matsLaw L n ≤ C / L := by
  have hA := hb.hA
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Kx := Real.exp (c0 * R * A * K) * (R * (A * |γ|))
  have hKx : 0 ≤ Kx := by positivity
  set a0 := c0 * (R * (A * |γ|))
  set d0 := c0 * (R * (A * K)) * (2 * (c0 * Kx))
  have ha0 : 0 ≤ a0 := by positivity
  have hd0 : 0 ≤ d0 := by positivity
  refine ⟨a0 ^ 2 + 2 * (a0 * d0), by positivity, ?_⟩
  intro L n hL hn u j hj
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  set y : (Fin n → ℝ) → Fin n → ℝ := fun x j => act (nz ε γ x j)
  set N : ℕ → (Idx L n → ℝ) → Fin n → ℝ := fun l Ws i =>
    c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (netX act ε γ c (tW R ∅ Ws) u l)) i with hNdef
  set P : ℕ → ℕ → (Idx L n → ℝ) → Fin n → ℝ := fun l m Ws i =>
    c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (netX act ε γ c (tW R (insert l (insert m ∅)) Ws) u l)) i
    with hPdef
  have hsum : ∀ Ws j, ∑ l ∈ range j, N l Ws = fun i => netX act ε γ c (tW R ∅ Ws) u j i - u i := by
    intro Ws j
    induction j with
    | zero => funext i; simp [netX]
    | succ j ih =>
      rw [sum_range_succ, ih]
      funext i
      simp only [Pi.add_apply, hNdef, netX_succ_apply]
      ring
  have hXm : ∀ (S : Finset ℕ) l i, Measurable fun Ws : Idx L n → ℝ => netX act ε γ c (tW R S Ws) u l i :=
    fun S => netX_meas_of (measurable_act hb) (fun k i j => tW_meas S k i j) (u := fun _ => u)
      fun _ => measurable_const
  have hlin : ∀ (S : Finset ℕ) l i, Measurable fun Ws : Idx L n → ℝ =>
      c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (netX act ε γ c (tW R S Ws) u l)) i := fun S l i => by
    simp only [Ops.linear_apply, y]
    exact measurable_const.mul ((Finset.measurable_sum _ fun j _ => (tW_meas ∅ l i j).mul
      ((measurable_act hb).comp (measurable_nz (hXm S l) j))).mul_const _)
  have hbd : ∀ (S : Finset ℕ) l (Ws : Idx L n → ℝ),
      nrm (fun i => c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (netX act ε γ c (tW R S Ws) u l)) i)
        ≤ a0 / L := fun S l Ws => by
    rw [nrm_smul, abs_of_nonneg hc]
    have h1 := nrm_linear_le_R (tW_opNormLe R ∅ Ws l) (y (netX act ε γ c (tW R S Ws) u l))
    rw [abs_of_nonneg hR] at h1
    have h2 := nrm_branch_le0 (γ := γ) hε.le hb (netX act ε γ c (tW R S Ws) u l)
    calc c * nrm (Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (netX act ε γ c (tW R S Ws) u l)))
        ≤ c * (R * (A * |γ|)) := mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left h2 hR)) hc
      _ = a0 / L := by simp only [c, a0]; ring
  have hms : ∀ (S : Finset ℕ) l, ∫ Ws, Programs.Stab.ms (fun i => c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l)
      (y (netX act ε γ c (tW R S Ws) u l)) i) ∂matsLaw L n ≤ (a0 / L) ^ 2 := fun S l =>
    integral_le_of_le (fun _ => ms_nonneg' _) fun Ws => by
      rw [← nrm_sq]
      exact pow_le_pow_left₀ (nrm_nonneg _) (hbd S l Ws) 2
  have hlinflip : ∀ (W : Fin n → Fin n → ℝ) (z : Fin n → ℝ),
      (fun i => c * Ops.linear (1 / Real.sqrt n) (fun a b => -W a b) z i)
        = -fun i => c * Ops.linear (1 / Real.sqrt n) W z i := fun W z => by
    funext i
    simp [Ops.linear_apply, Finset.sum_neg_distrib]
  have hF := flip_sum_ms (μ := matsLaw L n) (fun l => flipBlk l) (fun l => flipBlk_mp l) N P
    (fun l => L2v_of_nrm hn (hlin ∅ l) (hbd ∅ l)) (fun l m => L2v_of_nrm hn (hlin _ l) (hbd _ l))
    (fun l m _ Ws => by
      simp only [hPdef]
      rw [tW_flip_mem (mem_insert_self l _), tW_flip_self (Finset.notMem_empty l), hlinflip])
    (fun l m hlm Ws => by
      simp only [hPdef]
      rw [tW_flip_mem (mem_insert_of_mem (mem_insert_self l ∅)), tW_flip_ne (Ne.symm hlm)])
    (a := a0 / L) (d := d0 / (L : ℝ) ^ 2) (by positivity) (by positivity) (fun l => hms ∅ l) (fun l m _ => hms _ l) (fun l m _ => by
      refine integral_le_of_le (fun _ => ms_nonneg' _) fun Ws => ?_
      rw [← nrm_sq]
      refine pow_le_pow_left₀ (nrm_nonneg _) ?_ 2
      by_cases hl : l ≤ L
      · have e : (N l Ws - P l m Ws) = fun i => c * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l)
            (fun j => y (netX act ε γ c (tW R ∅ Ws) u l) j - y (netX act ε γ c
              (tW R (insert l (insert m ∅)) Ws) u l) j) i := by
          funext i
          simp only [Pi.sub_apply, hNdef, hPdef, Ops.linear_apply]
          rw [← mul_sub, ← sub_mul, ← Finset.sum_sub_distrib]
          simp only [mul_sub]
        rw [e, nrm_smul, abs_of_nonneg hc]
        have h1 := nrm_linear_le_R (tW_opNormLe R ∅ Ws l) (fun j => y (netX act ε γ c (tW R ∅ Ws) u l) j
          - y (netX act ε γ c (tW R (insert l (insert m ∅)) Ws) u l) j)
        rw [abs_of_nonneg hR] at h1
        have h2 := nrm_y_sub (γ := γ) hε hb (netX act ε γ c (tW R ∅ Ws) u l)
          (netX act ε γ c (tW R (insert l (insert m ∅)) Ws) u l)
        have h3 := (nrm_sub3_le _ _ _).trans (add_le_add (nrm_tX_diff_le (γ := γ) (c := c) u ∅ m Ws hε hb hc hcL hR l hl)
          (nrm_tX_diff_le (γ := γ) (c := c) u (insert m ∅) l Ws hε hb hc hcL hR l hl))
        calc c * nrm (Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) _)
            ≤ c * (R * (A * K * (c * Kx + c * Kx))) :=
              mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left (h2.trans
                (mul_le_mul_of_nonneg_left h3 (by positivity))) hR)) hc
          _ = d0 / (L : ℝ) ^ 2 := by simp only [c, d0, Kx, K]; field_simp; ring
      · have e : N l Ws - P l m Ws = 0 := by
          funext i
          simp [hNdef, hPdef, tW_ge (R := R) (S := ∅) (Nat.lt_of_not_le hl).le Ws, Ops.linear_apply]
        rw [e]
        simpa [nrm, Programs.Stab.ms] using by positivity) j
  calc _ = ∫ Ws, Programs.Stab.ms (∑ l ∈ range j, N l Ws) ∂matsLaw L n := by
        simp_rw [hsum, nrm_sq]
    _ ≤ _ := hF
    _ ≤ _ := flip_bound_le hj hL ha0 hd0

end InitFwd

end TensorEngine.DepthRay
