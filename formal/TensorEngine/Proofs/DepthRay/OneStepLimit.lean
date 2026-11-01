/- The α = 1 trained one-step limit of the executed single-matrix pre-norm stack (c = c₀/L, η_W = η₀L).

   On the truncated weights (`tW`, blocks with ‖W_k/√n‖ ≤ R), every n:
   * the init stream and backward signals converge to their zero-branch values in L² at rate L^-1/2
     (`init_fwd_L2`, `init_bwd_L2`), by leave-two-out block sign flips (`flip_sum_ms`): the increment of block l is
     odd under flipping block l once its coefficient is computed with blocks l, m removed, and that changes it by
     O(c²) in L² (`nrm_tX_diff_le`, `netDk_loo_L2`, `hadamard_loo`);
   * the step-1 stream has O(c) leave-one-out sensitivity in L² (`x1_loo_L2`), so its init-weight noise
     Σ_l c(1 − ω) W_l y(x¹_l)/√n is O(L^-1/2) in L² (`noise_L2`);
   * Gronwall around the noise (`gronwall_noise`) gives the trained one-step stream and output within O(L^-1/2) in L²
     of the zero-init-branch network (`d1_one_step`), which is an exact Euler scheme (`zero_branch_one_step`). -/
import TensorEngine.Proofs.DepthRay.LooA

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)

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
  have s1 := l2_add m1 m2 ha1 ha2 h1 h2
  have s2 := l2_add (m1.add m2) m3 (add_nonneg ha1 ha2) ha3 s1 h3
  have s3 := l2_add ((m1.add m2).add m3) m4 (by positivity) ha4 s2 h4
  have s4 := l2_add (((m1.add m2).add m3).add m4) m5 (by positivity) ha5 s3 h5
  exact (l2_mono ((((m1.add m2).add m3).add m4).add m5) h0 hle).trans s4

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
    have h1 := nrm_linear_le_R (tW_opNormLe hR ∅ Ws l) (y (netX act ε γ c (tW R S Ws) u l))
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
        have h1 := nrm_linear_le_R (tW_opNormLe hR ∅ Ws l) (fun j => y (netX act ε γ c (tW R ∅ Ws) u l) j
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

section InitBwd

variable {act dact dl : ℝ → ℝ} {A Bd Bd2 Bl Bl2 ε γ c R : ℝ} {L n : ℕ}

/-- The block flipped by the i-th backward increment: L − 1 − i for i < L, out of range (L + i) otherwise; injective. -/
def bwdBlk (L i : ℕ) : ℕ := if i < L then L - 1 - i else L + i

lemma bwdBlk_inj {L i i' : ℕ} (h : i ≠ i') : bwdBlk L i ≠ bwdBlk L i' := by
  unfold bwdBlk
  split_ifs <;> omega

/-- The backward increment through the kept truncated block b at the stream and signal of the family with S removed. -/
def bInc (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (R : ℝ) (u v : Fin n → ℝ) (S : Finset ℕ) (b k : ℕ)
    (Ws : Idx L n → ℝ) : Fin n → ℝ := fun i =>
  Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c (tW R ∅ Ws b) (netX act ε γ c (tW R S Ws) u b)
    (netDk act dact dl ε γ c L (tW R S Ws) u v k)) (netX act ε γ c (tW R S Ws) u b) i

variable (u v : Fin n → ℝ)

lemma bInc_flip_odd {S : Finset ℕ} {b : ℕ} (h : b ∈ S) (k : ℕ) (Ws : Idx L n → ℝ) :
    bInc act dact dl ε γ c L R u v S b k (flipBlk b Ws) = -bInc act dact dl ε γ c L R u v S b k Ws := by
  unfold bInc
  rw [tW_flip_mem h, tW_flip_self (Finset.notMem_empty b), branchGrad_neg, vjp_neg]
  rfl

lemma bInc_flip_inv {S : Finset ℕ} {b b' : ℕ} (h : b' ∈ S) (hbb : b ≠ b') (k : ℕ) (Ws : Idx L n → ℝ) :
    bInc act dact dl ε γ c L R u v S b k (flipBlk b' Ws) = bInc act dact dl ε γ c L R u v S b k Ws := by
  unfold bInc
  rw [tW_flip_mem h, tW_flip_ne hbb]

lemma bInc_meas (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (S : Finset ℕ) (b k : ℕ) (i : Fin n) :
    Measurable fun Ws : Idx L n → ℝ => bInc act dact dl ε γ c L R u v S b k Ws i :=
  vjp_branch_meas (measurable_of_lip hd2) (tW_meas ∅ b)
    (netX_meas_of (measurable_act hb) (fun k i j => tW_meas S k i j) (u := fun _ => u) (fun _ => measurable_const) b)
    (netDk_meas_of (measurable_act hb) (measurable_of_lip hd2) (measurable_of_lip hl2) (fun k i j => tW_meas S k i j)
      (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const) k) i

lemma nrm_bInc_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) (hR : 0 ≤ R) {Db : ℝ}
    (S : Finset ℕ) (b k : ℕ) (Ws : Idx L n → ℝ) (hDb : nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db) :
    nrm (bInc act dact dl ε γ c L R u v S b k Ws) ≤ c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db) := by
  refine (nrm_vjp_le hε γ _ _).trans ?_
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  calc 2 * |γ| / Real.sqrt ε * nrm (branchGrad dact ε γ c (tW R ∅ Ws b) _ _)
      ≤ 2 * |γ| / Real.sqrt ε * (c * Bd * R * Db) :=
        mul_le_mul_of_nonneg_left ((nrm_branchGrad_le hc hb hR (tW_opNormLe hR ∅ Ws b) _ _).trans
          (mul_le_mul_of_nonneg_left hDb (mul_nonneg (mul_nonneg hc hb.hBd) hR))) hK
    _ = _ := by ring

/-- The increment difference (`loo_incr`), with the signal difference split through an intermediate signal δ₁. -/
lemma bwd_incr_pw (hε : 0 < ε) (hc : 0 ≤ c) (hb : Bounds act dact dl A Bd Bl) (hR : 0 ≤ R)
    {W : Fin n → Fin n → ℝ} (hW : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R)
    (x x' δ δ₁ δ' : Fin n → ℝ) {Db Kx : ℝ} (hδ' : nrm δ' ≤ Db) (hx : nrm (fun i => x i - x' i) ≤ c * Kx) :
    nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x δ) x i
        - Ops.rmsnormGainVjp ε (fun _ => γ) (branchGrad dact ε γ c W x' δ') x' i)
      ≤ c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * nrm (fun i => δ i - δ₁ i)
        + c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * nrm (fun i => δ₁ i - δ' i)
        + c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c
        + c * (2 * |γ| / Real.sqrt ε) * nrm (fun j => (dact (nz ε γ x j) - dact (nz ε γ x' j))
            * Ops.linearT (1 / Real.sqrt n) W δ' j) := by
  have h := loo_incr (γ := γ) hε hc hb hR hW x x' δ δ' δ'
  rw [nrm_self_sub, mul_zero, add_zero] at h
  have hκ : 0 ≤ c * (Bd * (2 * |γ| / Real.sqrt ε) * R) := by have := hb.hBd; positivity
  have t1 := mul_le_mul_of_nonneg_left (nrm_sub3_le δ δ₁ δ') hκ
  have hJ : 0 ≤ 6 * |γ| / ε * (Bd * R) := by have := hb.hBd; positivity
  have t2 : c * (6 * |γ| / ε * (Bd * R * nrm δ') * nrm (fun i => x i - x' i))
      ≤ c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c := by
    have := mul_le_mul (mul_le_mul_of_nonneg_left hδ' hJ) hx (nrm_nonneg _)
      (mul_nonneg hJ ((nrm_nonneg _).trans hδ'))
    calc _ = c * (6 * |γ| / ε * (Bd * R) * nrm δ' * nrm (fun i => x i - x' i)) := by ring
      _ ≤ c * (6 * |γ| / ε * (Bd * R) * Db * (c * Kx)) := mul_le_mul_of_nonneg_left this hc
      _ = _ := by ring
  rw [mul_add] at t1
  linarith

/-- The leave-two-out error of one backward increment, in L² (abstract constants): with blocks b and b' removed from
    its coefficients, the increment of block b moves by c κ (2B) + c² J B_d R D̄ K_x + c² K B_d2 K K_x D̄. -/
theorem bwd_pair_L2 (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hn : 0 < n) (hc : 0 ≤ c) (hR : 0 ≤ R) {Db Kx B : ℝ}
    (hDb0 : 0 ≤ Db) (hKx0 : 0 ≤ Kx) (hB0 : 0 ≤ B)
    (hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db)
    (hX : ∀ (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ), ∀ l ≤ L,
      nrm (fun i => netX act ε γ c (tW R S Ws) u l i - netX act ε γ c (tW R (insert m S) Ws) u l i) ≤ c * Kx)
    (hloo : ∀ (S : Finset ℕ) (m : ℕ), m ∉ S → ∀ k ≤ L,
      ∫ Ws, Programs.Stab.ms (looD act dact dl ε γ c L R u v S m k Ws) ∂matsLaw L n ≤ B ^ 2)
    {b b' k : ℕ} (hbL : b < L) (hbb : b ≠ b') (hk : k ≤ L) :
    ∫ Ws, Programs.Stab.ms (bInc act dact dl ε γ c L R u v ∅ b k Ws
        - bInc act dact dl ε γ c L R u v (insert b (insert b' ∅)) b k Ws) ∂matsLaw L n
      ≤ (c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B + c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B
        + c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c
        + c * (2 * |γ| / Real.sqrt ε) * (c * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx) * Db)) ^ 2 := by
  have hBd := hb.hBd
  have hBd2 := lip_nonneg hd2
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set T := insert b (insert b' (∅ : Finset ℕ))
  have hbS : b ∉ insert b' (∅ : Finset ℕ) := by simp [hbb]
  have hXT : ∀ Ws : Idx L n → ℝ, netX act ε γ c (tW R T Ws) u b = netX act ε γ c (tW R (insert b' ∅) Ws) u b :=
    fun Ws => netX_congr u b fun k hk => tW_insert_ne (Nat.ne_of_lt hk) Ws
  have hWm : ∀ (S : Finset ℕ) k i j, Measurable fun Ws : Idx L n → ℝ => tW R S Ws k i j := fun S => tW_meas S
  have hXm : ∀ (S : Finset ℕ) l i, Measurable fun Ws : Idx L n → ℝ => netX act ε γ c (tW R S Ws) u l i :=
    fun S => netX_meas_of (measurable_act hb) (hWm S) (u := fun _ => u) fun _ => measurable_const
  have hDm : ∀ (S : Finset ℕ) k i, Measurable fun Ws : Idx L n → ℝ =>
      netDk act dact dl ε γ c L (tW R S Ws) u v k i :=
    fun S => netDk_meas_of (measurable_act hb) (measurable_of_lip hd2) (measurable_of_lip hl2) (hWm S) (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hH := hadamard_loo (γ := γ) (c := c) (R := R) hε hd2 hBd2 (measurable_act hb)
    (measurable_of_lip hd2) (measurable_of_lip hl2) hn u v (S := ∅) (m := b') (k := k) hbL
    (Finset.notMem_empty b) (fun Ws => hDb _ Ws k hk) (fun Ws => hX ∅ b' Ws b hbL.le)
  simp_rw [← hXT] at hH
  have hHm : MemLp (fun Ws => nrm (fun j => (dact (nz ε γ (netX act ε γ c (tW R ∅ Ws) u b) j)
      - dact (nz ε γ (netX act ε γ c (tW R T Ws) u b) j))
      * Ops.linearT (1 / Real.sqrt n) (tW R ∅ Ws b) (netDk act dact dl ε γ c L (tW R T Ws) u v k) j)) 2
      (matsLaw L n) := by
    refine memLp_nrm (fun j => ?_) (B := 2 * Bd * (R * Db)) fun Ws =>
      (nrm_hadamard_le hb hR (tW_opNormLe hR ∅ Ws b) _ _ _).trans (by gcongr; exact hDb _ Ws k hk)
    simp only [Ops.linearT_apply]
    exact (((measurable_of_lip hd2).comp (measurable_nz (hXm ∅ b) j)).sub
      ((measurable_of_lip hd2).comp (measurable_nz (hXm _ b) j))).mul
      ((Finset.measurable_sum _ fun i' _ => (hDm _ k i').mul (hWm ∅ b i' j)).mul_const _)
  have hlm : ∀ (S : Finset ℕ) m, MemLp (fun Ws => nrm (looD act dact dl ε γ c L R u v S m k Ws)) 2
      (matsLaw L n) := fun S m =>
    memLp_nrm (fun j => (hDm S k j).sub (hDm (insert m S) k j)) (B := Db + Db) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb S Ws k hk) (hDb _ Ws k hk))
  have hpw : ∀ Ws, nrm (bInc act dact dl ε γ c L R u v ∅ b k Ws - bInc act dact dl ε γ c L R u v T b k Ws)
      ≤ c * (Bd * K * R) * nrm (looD act dact dl ε γ c L R u v ∅ b' k Ws)
        + c * (Bd * K * R) * nrm (looD act dact dl ε γ c L R u v (insert b' ∅) b k Ws)
        + c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c
        + c * K * nrm (fun j => (dact (nz ε γ (netX act ε γ c (tW R ∅ Ws) u b) j)
          - dact (nz ε γ (netX act ε γ c (tW R T Ws) u b) j))
          * Ops.linearT (1 / Real.sqrt n) (tW R ∅ Ws b) (netDk act dact dl ε γ c L (tW R T Ws) u v k) j) :=
    fun Ws => by
      have hx := hX ∅ b' Ws b hbL.le
      rw [← hXT Ws] at hx
      exact bwd_incr_pw hε hc hb hR (tW_opNormLe hR ∅ Ws b) _ _ _
        (netDk act dact dl ε γ c L (tW R (insert b' ∅) Ws) u v k) _ (hDb _ Ws k hk) hx
  have i1 : ∫ Ws, (c * (Bd * K * R) * nrm (looD act dact dl ε γ c L R u v ∅ b' k Ws)) ^ 2 ∂matsLaw L n
      ≤ (c * (Bd * K * R) * B) ^ 2 :=
    l2_smul (by simp_rw [nrm_sq]; exact hloo ∅ b' (Finset.notMem_empty _) k hk)
  have i2 : ∫ Ws, (c * (Bd * K * R) * nrm (looD act dact dl ε γ c L R u v (insert b' ∅) b k Ws)) ^ 2
      ∂matsLaw L n ≤ (c * (Bd * K * R) * B) ^ 2 :=
    l2_smul (by simp_rw [nrm_sq]; exact hloo (insert b' ∅) b hbS k hk)
  have m1 := (hlm ∅ b').const_mul (c * (Bd * K * R))
  have m2 := (hlm (insert b' ∅) b).const_mul (c * (Bd * K * R))
  have m3 := memLp_const (μ := matsLaw L n) (p := 2) (c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c)
  have m4 := hHm.const_mul (c * K)
  have s1 := l2_add m1 m2 (by positivity) (by positivity) i1 i2
  have s2 := l2_add (m1.add m2) m3 (by positivity) (by positivity) s1 (l2_const _)
  have s3 := l2_add ((m1.add m2).add m3) m4 (by positivity) (by positivity) s2 (l2_smul hH)
  calc _ = ∫ Ws, nrm (bInc act dact dl ε γ c L R u v ∅ b k Ws - bInc act dact dl ε γ c L R u v T b k Ws) ^ 2
        ∂matsLaw L n := by simp_rw [nrm_sq]
    _ ≤ _ := (l2_mono (((m1.add m2).add m3).add m4) (fun _ => nrm_nonneg _) hpw).trans s3

/-- The output leave-one-out of the init backward signal: ‖δ_L − ℓ'(⟨v, u⟩_n) v‖ ≤ B_ℓ2 V² ‖x_L − u‖. -/
lemma nrm_dk0_le (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) {V : ℝ} (hV : 0 ≤ V) (hv : nrm v ≤ V)
    (W : ℕ → Fin n → Fin n → ℝ) :
    nrm (fun i => netDk act dact dl ε γ c L W u v 0 i - dl (crossN v u) * v i)
      ≤ Bl2 * V * V * nrm (fun i => netX act ε γ c W u L i - u i) := by
  have hBl2 := lip_nonneg hl2
  have e : (fun i => netDk act dact dl ε γ c L W u v 0 i - dl (crossN v u) * v i)
      = fun i => (dl (netOut act ε γ c L W u v) - dl (crossN v u)) * v i := funext fun i => by
    show dl _ * v i - _ = _
    ring
  have hf : |netOut act ε γ c L W u v - crossN v u| ≤ V * nrm (fun i => netX act ε γ c W u L i - u i) := by
    rw [netOut_eq, crossN, ← sub_div, ← sum_sub_distrib]
    simp_rw [← mul_sub]
    exact (abs_avg_le _ _).trans (mul_le_mul_of_nonneg_right hv (nrm_nonneg _))
  rw [e, nrm_smul]
  calc |dl (netOut act ε γ c L W u v) - dl (crossN v u)| * nrm v
      ≤ Bl2 * (V * nrm (fun i => netX act ε γ c W u L i - u i)) * V :=
        mul_le_mul ((hl2 _ _).trans (mul_le_mul_of_nonneg_left hf hBl2)) hv (nrm_nonneg _)
          (mul_nonneg hBl2 (mul_nonneg hV (nrm_nonneg _)))
    _ = _ := by ring

/-- The backward init noise by leave-two-out flips (abstract constants): E ms(δ_(L−k) − δ_L) ≤ k a² + 2k² a d with
    a = c κ D̄ the size of one increment and d its leave-two-out error (`bwd_pair_L2`). -/
theorem bwd_sum_L2 (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hn : 0 < n) (hc : 0 ≤ c) (hR : 0 ≤ R) {Db Kx B : ℝ}
    (hDb0 : 0 ≤ Db) (hKx0 : 0 ≤ Kx) (hB0 : 0 ≤ B)
    (hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db)
    (hX : ∀ (S : Finset ℕ) (m : ℕ) (Ws : Idx L n → ℝ), ∀ l ≤ L,
      nrm (fun i => netX act ε γ c (tW R S Ws) u l i - netX act ε γ c (tW R (insert m S) Ws) u l i) ≤ c * Kx)
    (hloo : ∀ (S : Finset ℕ) (m : ℕ), m ∉ S → ∀ k ≤ L,
      ∫ Ws, Programs.Stab.ms (looD act dact dl ε γ c L R u v S m k Ws) ∂matsLaw L n ≤ B ^ 2) {k : ℕ} (hk : k ≤ L) :
    ∫ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
        - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i) ^ 2 ∂matsLaw L n
      ≤ k * (c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db)) ^ 2 + 2 * k ^ 2 * (c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db)
        * (c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B + c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B
          + c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c
          + c * (2 * |γ| / Real.sqrt ε) * (c * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx * Db)))) := by
  have hBd := hb.hBd
  have hBd2 := lip_nonneg hd2
  set a := c * (Bd * (2 * |γ| / Real.sqrt ε) * R * Db)
  have ha : 0 ≤ a := by positivity
  set dp := c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B + c * (Bd * (2 * |γ| / Real.sqrt ε) * R) * B
    + c * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c
    + c * (2 * |γ| / Real.sqrt ε) * (c * (Bd2 * (2 * |γ| / Real.sqrt ε) * Kx * Db))
  have hdp : 0 ≤ dp := by positivity
  set N : ℕ → (Idx L n → ℝ) → Fin n → ℝ := fun i Ws =>
    if i < L then bInc act dact dl ε γ c L R u v ∅ (bwdBlk L i) i Ws else 0 with hNdef
  set P : ℕ → ℕ → (Idx L n → ℝ) → Fin n → ℝ := fun i i' Ws =>
    if i < L then bInc act dact dl ε γ c L R u v (insert (bwdBlk L i) (insert (bwdBlk L i') ∅)) (bwdBlk L i) i Ws
    else 0 with hPdef
  have hz : ∀ (F : (Idx L n → ℝ) → Fin n → ℝ) {C : ℝ}, (∀ Ws, nrm (F Ws) ≤ C) →
      ∫ Ws, Programs.Stab.ms (F Ws) ∂matsLaw L n ≤ C ^ 2 := fun F C hF =>
    integral_le_of_le (fun _ => ms_nonneg' _) fun Ws => by
      rw [← nrm_sq]
      exact pow_le_pow_left₀ (nrm_nonneg _) (hF Ws) 2
  have h0 : nrm (0 : Fin n → ℝ) = 0 := by simp [nrm, Programs.Stab.ms]
  have hL2 : ∀ (S : Finset ℕ) b i, L2v (matsLaw L n)
      (fun Ws => if i < L then bInc act dact dl ε γ c L R u v S b i Ws else 0) := fun S b i => by
    by_cases hi : i < L
    · simp only [hi, ↓reduceIte]
      exact L2v_of_nrm hn (bInc_meas u v hb hd2 hl2 S b i) fun Ws => nrm_bInc_le u v hε hb hc hR S b i Ws
        (hDb S Ws i hi.le)
    · simp only [hi, ↓reduceIte]
      exact L2v_of_nrm hn (fun _ => measurable_const) (B := 0) fun _ => h0.le
  have hNb : ∀ (S : Finset ℕ) b i (Ws : Idx L n → ℝ),
      nrm (if i < L then bInc act dact dl ε γ c L R u v S b i Ws else 0) ≤ a := fun S b i Ws => by
    by_cases hi : i < L
    · simp only [hi, ↓reduceIte]
      exact nrm_bInc_le u v hε hb hc hR S b i Ws (hDb S Ws i hi.le)
    · simp only [hi, ↓reduceIte, h0]
      exact ha
  have hsum : ∀ j ≤ L, ∀ Ws, ∑ i ∈ range j, N i Ws = fun i' => netDk act dact dl ε γ c L (tW R ∅ Ws) u v j i'
      - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i' := by
    intro j
    induction j with
    | zero => intro _ Ws; funext i; simp
    | succ j ih =>
      intro hj Ws
      rw [sum_range_succ, ih (by omega) Ws]
      have hjL : j < L := by omega
      have hbj : bwdBlk L j = L - (j + 1) := by simp only [bwdBlk, hjL, ↓reduceIte]; omega
      funext i
      simp only [Pi.add_apply, hNdef, hjL, ↓reduceIte, hbj, netDk_succ_apply, bInc]
      ring
  have hF := flip_sum_ms (μ := matsLaw L n) (fun i => flipBlk (bwdBlk L i)) (fun i => flipBlk_mp _) N P
    (fun i => hL2 ∅ _ i) (fun i i' => hL2 _ _ i)
    (fun i i' _ Ws => by
      by_cases hi : i < L
      · simp only [hPdef, hi, ↓reduceIte]
        exact bInc_flip_odd u v (mem_insert_self _ _) i Ws
      · simp [hPdef, hi])
    (fun i i' hii' Ws => by
      by_cases hi : i' < L
      · simp only [hPdef, hi, ↓reduceIte]
        exact bInc_flip_inv u v (mem_insert_of_mem (mem_insert_self _ ∅)) (bwdBlk_inj (Ne.symm hii')) i' Ws
      · simp [hPdef, hi])
    (a := a) (d := dp) ha hdp (fun i => hz _ fun Ws => hNb ∅ _ i Ws) (fun i i' _ => hz _ fun Ws => hNb _ _ i Ws)
    (fun i i' hii' => by
      by_cases hi : i < L
      · simp only [hNdef, hPdef, hi, ↓reduceIte]
        exact (bwd_pair_L2 u v hε hb hd2 hl2 hn hc hR hDb0 hKx0 hB0 hDb hX hloo (b := bwdBlk L i)
          (b' := bwdBlk L i') (by simp only [bwdBlk, hi, ↓reduceIte]; omega) (bwdBlk_inj hii') hi.le).trans
          (le_of_eq (by simp only [dp]; ring))
      · simp only [hNdef, hPdef, hi, ↓reduceIte, sub_zero]
        exact (hz _ (C := 0) fun _ => h0.le).trans (pow_le_pow_left₀ le_rfl hdp 2)) k
  calc _ = ∫ Ws, Programs.Stab.ms (∑ i ∈ range k, N i Ws) ∂matsLaw L n := by simp_rw [hsum k hk, nrm_sq]
    _ ≤ _ := hF

/-- **Init backward limit on the truncated weights:** E ms(δ_(L−k)⁰ − ℓ'(⟨v, u⟩_n) v) ≤ C/L for every k ≤ L and n
    (α = 1, c = c₀/L). -/
theorem init_bwd_L2 (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hV : 0 ≤ V) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V → ∀ k ≤ L,
      ∫ Ws, nrm (fun i => netDk act dact dl ε γ (c0 / L) L (tW R ∅ Ws) u v k i - dl (crossN v u) * v i) ^ 2
        ∂matsLaw L n ≤ C / L := by
  obtain ⟨Cl, hCl0, hCl⟩ := netDk_loo_L2 hb hd2 hl2 γ hε hc0 hR (V := V)
  obtain ⟨CI, hCI0, hCI⟩ := init_fwd_L2 hb hε hc0 hR (γ := γ) (dl := dl)
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hBd2 := lip_nonneg hd2
  have hBl2 := lip_nonneg hl2
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Kx := Real.exp (c0 * R * A * K) * (R * (A * |γ|))
  have hKx : 0 ≤ Kx := by positivity
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V)
  have hDb0 : 0 ≤ Db := by positivity
  set a0 := c0 * (Bd * K * R * Db)
  set d0 := c0 * (Bd * K * R) * Cl + c0 * (Bd * K * R) * Cl + c0 * (6 * |γ| / ε * (Bd * R * Db) * Kx) * c0
    + c0 * K * (c0 * (Bd2 * K * Kx * Db))
  have ha0 : 0 ≤ a0 := by positivity
  have hd0 : 0 ≤ d0 := by positivity
  refine ⟨2 * (a0 ^ 2 + 2 * (a0 * d0)) + 2 * ((Bl2 * V * V) ^ 2 * CI), by positivity, ?_⟩
  intro L n hL hn u v hv k hk
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L,
      nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db := fun S Ws k hk =>
    (nrm_tD_le u v S Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V)
      gcongr)
  have hsum := bwd_sum_L2 u v hε hb hd2 hl2 hn hc hR hDb0 hKx (div_nonneg hCl0 hLr.le) hDb
    (fun S m Ws => nrm_tX_diff_le (γ := γ) u S m Ws hε hb hc hcL hR) (fun S m hm k hk => hCl L n hL hn u v hv S m hm k hk) hk
  have hsum' : ∫ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i) ^ 2 ∂matsLaw L n ≤ (a0 ^ 2 + 2 * (a0 * d0)) / L := by
    refine hsum.trans (le_of_eq_of_le ?_ (flip_bound_le hk hL ha0 hd0))
    simp only [c, a0, d0, K]
    field_simp
  have hXm : Measurable fun Ws : Idx L n → ℝ => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i) :=
    measurable_nrm fun i => (netX_meas_of (measurable_act hb) (fun k i j => tW_meas ∅ k i j) (u := fun _ => u)
      (fun _ => measurable_const) L i).sub measurable_const
  have hD0 := fun Ws : Idx L n → ℝ => nrm_dk0_le (act := act) (dact := dact) (ε := ε) (γ := γ) (c := c) (L := L) u v hl2 hV hv
    (tW R ∅ Ws)
  have hmX : MemLp (fun Ws => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) 2 (matsLaw L n) :=
    MemLp.of_bound hXm.aestronglyMeasurable (nrm u + c0 * A * |γ| * R + nrm u) (ae_of_all _ fun Ws => by
      rw [Real.norm_eq_abs, abs_of_nonneg (nrm_nonneg _)]
      exact (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
        (fun l _ => tW_opNormLe hR ∅ Ws l) hR (by rwa [abs_of_nonneg hc]) (by simp [mul_comm]) L le_rfl) le_rfl))
  have hDm : ∀ k i, Measurable fun Ws : Idx L n → ℝ => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i :=
    netDk_meas_of (measurable_act hb) (measurable_of_lip hd2) (measurable_of_lip hl2)
      (fun k i j => tW_meas ∅ k i j) (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hmA : MemLp (fun Ws => nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i)) 2 (matsLaw L n) :=
    memLp_nrm (fun i => (hDm k i).sub (hDm 0 i)) (B := Db + Db) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb ∅ Ws k hk) (hDb ∅ Ws 0 (Nat.zero_le _)))
  have hB : ∫ Ws, (Bl2 * V * V * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) ^ 2 ∂matsLaw L n
      ≤ (Bl2 * V * V) ^ 2 * CI / L := by
    simp_rw [mul_pow (Bl2 * V * V)]
    rw [integral_const_mul, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (hCI L n hL hn u L le_rfl) (sq_nonneg _)
  have hpw : ∀ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i - dl (crossN v u) * v i) ^ 2
      ≤ 2 * nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
          - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i) ^ 2
        + 2 * (Bl2 * V * V * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) ^ 2 := fun Ws => by
    exact sq_le_two_mul_add (nrm_nonneg _) ((nrm_sub3_le (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k)
      (netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0) _).trans (add_le_add le_rfl (hD0 Ws)))
  have i1 := hmA.integrable_sq.const_mul 2
  have i2 := (hmX.const_mul (Bl2 * V * V)).integrable_sq.const_mul 2
  calc _ ≤ ∫ Ws, (2 * nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
          - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i) ^ 2
        + 2 * (Bl2 * V * V * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) ^ 2) ∂matsLaw L n :=
        integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) (i1.add i2) (ae_of_all _ hpw)
    _ = 2 * ∫ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
          - netDk act dact dl ε γ c L (tW R ∅ Ws) u v 0 i) ^ 2 ∂matsLaw L n
        + 2 * ∫ Ws, (Bl2 * V * V * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) ^ 2 ∂matsLaw L n := by
        rw [integral_add i1 i2, integral_const_mul, integral_const_mul]
    _ ≤ 2 * ((a0 ^ 2 + 2 * (a0 * d0)) / L) + 2 * ((Bl2 * V * V) ^ 2 * CI / L) := by gcongr
    _ = _ := by ring

end InitBwd

section Step1

/-! ### The step-1 stream: leave-one-out sensitivity in L² -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ c ηu ηW ηv ω : ℝ} {L n : ℕ}

lemma stepW_eq (hn : 0 < n) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (l : ℕ) :
    (fun i j => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 l i j / Real.sqrt n)
      = fun i j => (1 - ω) * (W l i j / Real.sqrt n) + (-(ηW * c)) *
        (netDk act dact dl ε γ c L W u v (L - (l + 1)) i * act (nz ε γ (netX act ε γ c W u l) j) / n) :=
  funext fun i => funext fun j => stepWD_W act dact dl ε γ c L ηu ηW ηv ω hn (u, W, v) l i j

/-- The trained block after one step has ‖W¹_l/√n‖ ≤ |1 − ω| R + |η_W c| D̄ A|γ|. -/
lemma stepW_opNormLe (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {R Db : ℝ} (hR : 0 ≤ R)
    (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (l : ℕ)
    (hW : Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) R)
    (hDb : nrm (netDk act dact dl ε γ c L W u v (L - (l + 1))) ≤ Db) :
    Programs.Stab.OpNormLe (fun i j => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 l i j / Real.sqrt n)
      (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) := by
  rw [stepW_eq hn]
  refine opNormLe_mono (opNormLe_step hn hW hR ω (ηW * c) _ _) (add_nonneg (mul_nonneg (abs_nonneg _) hR)
    (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))) ?_
  rw [abs_neg]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (mul_le_mul hDb (nrm_branch_le0 hε.le hb _) (nrm_nonneg _)
    ((nrm_nonneg _).trans hDb)) (abs_nonneg _))

/-- The difference of two trained blocks after one step. -/
lemma stepW_diff_opNormLe (hn : 0 < n) {E : ℝ} (hE : 0 ≤ E) (W W' : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (l : ℕ) (hWW : Programs.Stab.OpNormLe (fun i j => (W' l i j - W l i j) / Real.sqrt n) E) :
    Programs.Stab.OpNormLe (fun i j => ((stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).2.1 l i j
        - (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 l i j) / Real.sqrt n)
      (|1 - ω| * E + |ηW * c| * (nrm (fun i => netDk act dact dl ε γ c L W' u v (L - (l + 1)) i
          - netDk act dact dl ε γ c L W u v (L - (l + 1)) i) * nrm (fun j => act (nz ε γ (netX act ε γ c W' u l) j))
        + nrm (netDk act dact dl ε γ c L W u v (L - (l + 1))) * nrm (fun j => act (nz ε γ (netX act ε γ c W' u l) j)
          - act (nz ε γ (netX act ε γ c W u l) j)))) := by
  set δ := netDk act dact dl ε γ c L W u v (L - (l + 1))
  set δ' := netDk act dact dl ε γ c L W' u v (L - (l + 1))
  set y := fun j => act (nz ε γ (netX act ε γ c W u l) j)
  set y' := fun j => act (nz ε γ (netX act ε γ c W' u l) j)
  have e : (fun i j => ((stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).2.1 l i j
      - (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 l i j) / Real.sqrt n)
      = fun i j => (1 - ω) * ((W' l i j - W l i j) / Real.sqrt n) + (-(ηW * c)) *
        ((δ' i - δ i) * y' j / n + δ i * (y' j - y j) / n) := by
    funext i j
    have h1 := congrFun (congrFun (stepW_eq (act := act) (dact := dact) (dl := dl) (ε := ε) (γ := γ) (c := c)
      (L := L) (ηu := ηu) (ηW := ηW) (ηv := ηv) (ω := ω) hn W' u v l) i) j
    have h2 := congrFun (congrFun (stepW_eq (act := act) (dact := dact) (dl := dl) (ε := ε) (γ := γ) (c := c)
      (L := L) (ηu := ηu) (ηW := ηW) (ηv := ηv) (ω := ω) hn W u v l) i) j
    rw [sub_div, h1, h2]
    simp only [δ, δ', y, y']
    ring
  rw [e]
  have hr := opNormLe_add hn (opNormLe_rankOne hn (fun i => δ' i - δ i) y') (opNormLe_rankOne hn δ
    (fun j => y' j - y j)) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _))
  have h0 : 0 ≤ nrm (fun i => δ' i - δ i) * nrm y' + nrm δ * nrm (fun j => y' j - y j) :=
    add_nonneg (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _))
  have h := opNormLe_add hn (opNormLe_smul hn (1 - ω) hWW hE) (opNormLe_smul hn (-(ηW * c)) hr h0)
    (mul_nonneg (abs_nonneg _) hE) (mul_nonneg (abs_nonneg _) h0)
  rwa [abs_neg] at h

/-- The step-1 streams from two init families that differ only in block m (both blocks with ‖W_k/√n‖ ≤ R), pathwise:
    the difference is governed by the init backward leave-one-out differences e_k (through u¹ and the rank-one
    updates), the init forward leave-one-out (≤ c K_x) and block m itself. -/
theorem x1_diff_pw (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) {c0 R : ℝ}
    (hcL : c * L ≤ c0) (hR : 0 ≤ R) (u v : Fin n → ℝ) {W W' : ℕ → Fin n → Fin n → ℝ} {m : ℕ}
    (hW : ∀ k, Programs.Stab.OpNormLe (fun i j => W k i j / Real.sqrt n) R)
    (hW' : ∀ k, Programs.Stab.OpNormLe (fun i j => W' k i j / Real.sqrt n) R) (hne : ∀ k, k ≠ m → W' k = W k)
    {Db Kx : ℝ} (hDb0 : 0 ≤ Db) (hKx : 0 ≤ Kx) (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L W u v k) ≤ Db)
    (hX : ∀ l ≤ L, nrm (fun i => netX act ε γ c W' u l i - netX act ε γ c W u l i) ≤ c * Kx) :
    ∀ l ≤ L, nrm (fun i => netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).1 l i
        - netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l i)
      ≤ Real.exp (c0 * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) * A * (2 * |γ| / Real.sqrt ε))
        * (|ηu| * nrm (fun i => netDk act dact dl ε γ c L W' u v L i - netDk act dact dl ε γ c L W u v L i)
          + c * (A * |γ|) * (2 * |1 - ω| * R)
          + c * (A * |γ|) * |ηW * c| * (A * |γ|) * ∑ k ∈ range L, nrm (fun i =>
              netDk act dact dl ε γ c L W' u v (L - (k + 1)) i - netDk act dact dl ε γ c L W u v (L - (k + 1)) i)
          + c * (A * |γ|) * |ηW * c| * (L * (Db * (A * (2 * |γ| / Real.sqrt ε) * (c * Kx))))) := by
  intro l hl
  have hA := hb.hA
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set R1 := |1 - ω| * R + |ηW * c| * (Db * (A * |γ|))
  have hR1 : 0 ≤ R1 := by positivity
  set e : ℕ → ℝ := fun k => nrm (fun i => netDk act dact dl ε γ c L W' u v (L - (k + 1)) i
    - netDk act dact dl ε γ c L W u v (L - (k + 1)) i)
  set E : ℕ → ℝ := fun k => |1 - ω| * (if k = m then 2 * R else 0)
    + |ηW * c| * (e k * (A * |γ|) + Db * (A * K * (c * Kx)))
  have hE : ∀ k, 0 ≤ E k := fun k => by
    have : 0 ≤ (if k = m then 2 * R else 0) := by split_ifs <;> positivity
    have := nrm_nonneg (fun i => netDk act dact dl ε γ c L W' u v (L - (k + 1)) i
      - netDk act dact dl ε γ c L W u v (L - (k + 1)) i)
    positivity
  have hD : ∀ k < L, Programs.Stab.OpNormLe (fun i j =>
      ((stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).2.1 k i j
        - (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 k i j) / Real.sqrt n) (E k) := fun k hk => by
    have h0 : Programs.Stab.OpNormLe (fun i j => (W' k i j - W k i j) / Real.sqrt n) (if k = m then 2 * R else 0) := by
      by_cases hkm : k = m
      · simp only [hkm, ↓reduceIte]
        simp_rw [sub_div]
        have := opNormLe_sub hn (hW' m) (hW m) hR hR
        rwa [← two_mul] at this
      · simp only [hkm, ↓reduceIte, hne k hkm, sub_self, zero_div]
        exact opNormLe_zero
    refine opNormLe_mono (stepW_diff_opNormLe hn (by split_ifs <;> positivity) W W' u v k h0)
      (add_nonneg (mul_nonneg (abs_nonneg _) (by split_ifs <;> positivity)) (mul_nonneg (abs_nonneg _)
        (add_nonneg (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _))))) ?_
    refine add_le_add le_rfl (mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (abs_nonneg _))
    · exact mul_le_mul_of_nonneg_left (nrm_branch_le0 hε.le hb _) (nrm_nonneg _)
    · exact mul_le_mul (hDb _ (by omega)) ((nrm_y_sub hε hb _ _).trans (mul_le_mul_of_nonneg_left
        (hX k hk.le) (by positivity))) (nrm_nonneg _) hDb0
  have h := nrm_netX_diff_le (c := c) (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).1 hε.le hK hb (fun _ => R1) E (fun _ => hR1) hE
    (fun k hk => stepW_opNormLe hn hε hb hR W u v k (hW k) (hDb _ (by omega))) hD l hl
    fun _ _ => nrm_nz_sub_le hε γ _ _
  have hu : nrm (fun i => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W', v)).1 i
      - (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 i)
      = |ηu| * nrm (fun i => netDk act dact dl ε γ c L W' u v L i - netDk act dact dl ε γ c L W u v L i) := by
    rw [← abs_neg ηu, ← nrm_smul]
    congr 1
    funext i
    rw [stepWD_u, stepWD_u]
    ring
  have hs1 : |c| * ∑ _k ∈ range l, R1 ≤ c0 * R1 := by
    rw [abs_of_nonneg hc, sum_const, card_range, nsmul_eq_mul, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left (Nat.cast_le.2 hl) hc).trans hcL) hR1
  have hsE : ∑ k ∈ range l, E k ≤ 2 * |1 - ω| * R + |ηW * c| * (A * |γ|) * ∑ k ∈ range L, e k
      + |ηW * c| * (L * (Db * (A * K * (c * Kx)))) := by
    have h1 : ∑ k ∈ range l, E k ≤ ∑ k ∈ range L, E k :=
      sum_le_sum_of_subset_of_nonneg (range_mono hl) fun k _ _ => hE k
    refine h1.trans (le_of_le_of_eq (b := |1 - ω| * (2 * R) + (|ηW * c| * (A * |γ|) * ∑ k ∈ range L, e k
      + |ηW * c| * (L * (Db * (A * K * (c * Kx)))))) ?_ (by ring))
    simp only [E, sum_add_distrib, ← mul_sum, sum_ite_eq', sum_const, card_range, nsmul_eq_mul]
    refine add_le_add (mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)) (le_of_eq ?_)
    · split_ifs
      · exact le_rfl
      · positivity
    · rw [mul_add, ← sum_mul]
      ring
  refine h.trans ?_
  rw [hu]
  have hex : Real.exp ((|c| * ∑ _k ∈ range l, R1) * A * K) ≤ Real.exp (c0 * R1 * A * K) :=
    Real.exp_le_exp.2 (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hs1 hA) hK)
  have hS0 : 0 ≤ ∑ k ∈ range l, E k := sum_nonneg fun k _ => hE k
  calc _ ≤ Real.exp (c0 * R1 * A * K) * (|ηu| * nrm (fun i => netDk act dact dl ε γ c L W' u v L i
        - netDk act dact dl ε γ c L W u v L i) + (|c| * (2 * |1 - ω| * R + |ηW * c| * (A * |γ|) * ∑ k ∈ range L, e k
          + |ηW * c| * (L * (Db * (A * K * (c * Kx)))))) * (A * |γ|)) :=
        mul_le_mul hex (add_le_add le_rfl (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsE (abs_nonneg c))
          (by positivity))) (add_nonneg (mul_nonneg (abs_nonneg _) (nrm_nonneg _)) (mul_nonneg (mul_nonneg
            (abs_nonneg _) hS0) (by positivity))) (Real.exp_pos _).le
    _ = _ := by
        rw [abs_of_nonneg hc]
        simp only [e, R1, K]
        ring

/-- The stream after one SGD step from the truncated weights with the blocks in S removed (`xRun … 1`). -/
def x1 (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω R : ℝ) (u v : Fin n → ℝ) (S : Finset ℕ)
    (Ws : Idx L n → ℝ) (l : ℕ) : Fin n → ℝ :=
  netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).1 l

lemma x1_meas (hb : Bounds act dact dl A Bd Bl) {Bd2 Bl2 : ℝ} (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (R : ℝ) (u v : Fin n → ℝ) (S : Finset ℕ) (l : ℕ) (i : Fin n) :
    Measurable fun Ws : Idx L n → ℝ => x1 act dact dl ε γ c L ηu ηW ηv ω R u v S Ws l i := by
  have hWm : ∀ k i j, Measurable fun Ws : Idx L n → ℝ => tW R S Ws k i j := tW_meas S
  have hX := netX_meas_of (ε := ε) (γ := γ) (c := c) (measurable_act hb) hWm (u := fun _ => u)
    fun _ => measurable_const
  have hD := netDk_meas_of (ε := ε) (γ := γ) (c := c) (L := L) (measurable_act hb) (measurable_of_lip hd2)
    (measurable_of_lip hl2) hWm (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  refine netX_meas_of (measurable_act hb) (fun k i j => ?_) (fun i => ?_) l i
  · show Measurable fun Ws => (tW R S Ws k i j - ηW * n * gradW act dact dl ε γ c L (tW R S Ws) u v k i j)
      - ω * tW R S Ws k i j
    simp only [gradW]
    exact ((hWm k i j).sub (measurable_const.mul ((((measurable_const.mul (hD _ i)).mul
      ((measurable_act hb).comp (measurable_nz (hX k) j))).mul_const _)))).sub (measurable_const.mul (hWm k i j))
  · simp only [stepWD_u]
    exact measurable_const.sub (measurable_const.mul (hD L i))

/-- **Step-1 forward leave-one-out in L²** (α = 1: c = c₀/L, η_W = η₀L): removing one more block moves the step-1
    stream by O(1/L) in L², every n. -/
theorem x1_loo_L2 (hb : Bounds act dact dl A Bd Bl) {Bd2 Bl2 : ℝ} (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (hV : 0 ≤ V) (η0 : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V → ∀ (S : Finset ℕ) (m : ℕ), m ∉ S →
      ∀ l ≤ L, ∫ Ws, nrm (fun i => x1 act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω R u v S Ws l i
          - x1 act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω R u v (insert m S) Ws l i) ^ 2 ∂matsLaw L n
        ≤ (C / L) ^ 2 := by
  obtain ⟨Cl, hCl0, hCl⟩ := netDk_loo_L2 hb hd2 hl2 γ hε hc0 hR (V := V)
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Kx := Real.exp (c0 * R * A * K) * (R * (A * |γ|))
  have hKx : 0 ≤ Kx := by positivity
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V)
  have hDb0 : 0 ≤ Db := by positivity
  set H := |η0 * c0|
  set E1 := Real.exp (c0 * (|1 - ω| * R + H * (Db * (A * |γ|))) * A * K)
  refine ⟨E1 * (|ηu| * Cl + c0 * (A * |γ|) * (2 * |1 - ω| * R) + c0 * (A * |γ|) * H * (A * |γ|) * Cl
    + c0 * (A * |γ|) * H * (Db * (A * K * (c0 * Kx)))), by positivity, ?_⟩
  intro L n hL hn u v hv S m hmS l hl
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hηc : η0 * L * c = η0 * c0 := by simp only [c]; field_simp
  have hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L,
      nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db := fun S Ws k hk =>
    (nrm_tD_le u v S Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V)
      gcongr)
  have hpw : ∀ Ws, nrm (fun i => x1 act dact dl ε γ c L ηu (η0 * L) ηv ω R u v S Ws l i
      - x1 act dact dl ε γ c L ηu (η0 * L) ηv ω R u v (insert m S) Ws l i)
      ≤ E1 * |ηu| * nrm (looD act dact dl ε γ c L R u v S m L Ws) + E1 * (c * (A * |γ|) * (2 * |1 - ω| * R))
        + E1 * (c * (A * |γ|) * H * (A * |γ|)) * ∑ k ∈ range L, nrm (looD act dact dl ε γ c L R u v S m (L - (k + 1)) Ws)
        + E1 * (c * (A * |γ|) * H * (L * (Db * (A * K * (c * Kx))))) := fun Ws => by
    rw [nrm_sub_comm]
    have h := x1_diff_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hc hcL hR u v
      (W := tW R S Ws) (W' := tW R (insert m S) Ws) (m := m) (tW_opNormLe hR S Ws) (tW_opNormLe hR _ Ws)
      (fun k hk => tW_insert_ne hk Ws) hDb0 hKx (hDb S Ws)
      (fun l hl => by rw [nrm_sub_comm]; exact nrm_tX_diff_le (γ := γ) u S m Ws hε hb hc hcL hR l hl) l hl
    rw [hηc] at h
    have e : ∀ k, nrm (fun i => netDk act dact dl ε γ c L (tW R (insert m S) Ws) u v k i
        - netDk act dact dl ε γ c L (tW R S Ws) u v k i) = nrm (looD act dact dl ε γ c L R u v S m k Ws) :=
      fun k => nrm_sub_comm _ _
    simp only [e] at h
    refine h.trans (le_of_eq ?_)
    simp only [E1, H]
    ring
  have hDm : ∀ (S : Finset ℕ) k i, Measurable fun Ws : Idx L n → ℝ =>
      netDk act dact dl ε γ c L (tW R S Ws) u v k i := fun S =>
    netDk_meas_of (measurable_act hb) (measurable_of_lip hd2) (measurable_of_lip hl2) (fun k i j => tW_meas S k i j) (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hlm : ∀ k, k ≤ L → MemLp (fun Ws => nrm (looD act dact dl ε γ c L R u v S m k Ws)) 2 (matsLaw L n) :=
    fun k hk => memLp_nrm (fun j => (hDm S k j).sub (hDm (insert m S) k j)) (B := Db + Db) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb S Ws k hk) (hDb _ Ws k hk))
  have hl2k : ∀ k, k ≤ L → ∫ Ws, nrm (looD act dact dl ε γ c L R u v S m k Ws) ^ 2 ∂matsLaw L n ≤ (Cl / L) ^ 2 :=
    fun k hk => by simp_rw [nrm_sq]; exact hCl L n hL hn u v hv S m hmS k hk
  have m1 := (hlm L le_rfl).const_mul (E1 * |ηu|)
  have m2 := memLp_const (μ := matsLaw L n) (p := 2) (E1 * (c * (A * |γ|) * (2 * |1 - ω| * R)))
  have m3s : MemLp (fun Ws => ∑ k ∈ range L, nrm (looD act dact dl ε γ c L R u v S m (L - (k + 1)) Ws)) 2
      (matsLaw L n) := memLp_finsetSum _ fun k _ => hlm _ (by omega)
  have m3 := m3s.const_mul (E1 * (c * (A * |γ|) * H * (A * |γ|)))
  have m4 := memLp_const (μ := matsLaw L n) (p := 2) (E1 * (c * (A * |γ|) * H * (L * (Db * (A * K * (c * Kx))))))
  have i3s : ∫ Ws, (∑ k ∈ range L, nrm (looD act dact dl ε γ c L R u v S m (L - (k + 1)) Ws)) ^ 2 ∂matsLaw L n
      ≤ (∑ _k ∈ range L, Cl / L) ^ 2 :=
    l2_sum _ (fun k _ => hlm _ (by omega)) (fun _ _ => by positivity) fun k _ => hl2k _ (by omega)
  have s1 := l2_add m1 m2 (by positivity) (by positivity) (l2_smul (hl2k L le_rfl)) (l2_const _)
  have s2 := l2_add (m1.add m2) m3 (by positivity) (by positivity) s1 (l2_smul i3s)
  have s3 := l2_add ((m1.add m2).add m3) m4 (by positivity) (by positivity) s2 (l2_const _)
  refine (l2_mono (((m1.add m2).add m3).add m4) (fun _ => nrm_nonneg _) hpw).trans (s3.trans (le_of_eq ?_))
  congr 1
  rw [sum_const, card_range, nsmul_eq_mul]
  simp only [c]
  field_simp

lemma x1_flip_mem {R : ℝ} (u v : Fin n → ℝ) {S : Finset ℕ} {b : ℕ} (h : b ∈ S) (Ws : Idx L n → ℝ) (l : ℕ) :
    x1 act dact dl ε γ c L ηu ηW ηv ω R u v S (flipBlk b Ws) l = x1 act dact dl ε γ c L ηu ηW ηv ω R u v S Ws l := by
  unfold x1
  rw [tW_flip_mem h]

/-- The step-1 stream is bounded: nrm x¹_l ≤ |1 − ω| nrm u + |η_u| D̄ + c₀ A|γ| R₁. -/
lemma nrm_x1_le (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) {c0 R Db : ℝ}
    (hcL : c * L ≤ c0) (hR : 0 ≤ R) (u v : Fin n → ℝ) (S : Finset ℕ) (Ws : Idx L n → ℝ)
    (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db) (hDb0 : 0 ≤ Db) :
    ∀ l ≤ L, nrm (x1 act dact dl ε γ c L ηu ηW ηv ω R u v S Ws l)
      ≤ |1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) := by
  intro l hl
  have hR1 : 0 ≤ |1 - ω| * R + |ηW * c| * (Db * (A * |γ|)) := by have := hb.hA; positivity
  have hcL' : |c| * L ≤ c0 := by rw [abs_of_nonneg hc]; exact hcL
  have hsum : ∑ _k ∈ range L, (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|)))
      ≤ (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) * L := by
    rw [sum_const, card_range, nsmul_eq_mul, mul_comm]
  have h := nrm_netX_le_avg (γ := γ) (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).1 (fun _ => |1 - ω| * R + |ηW * c| * (Db * (A * |γ|)))
    hε.le hb (fun _ => hR1) (fun k _ => stepW_opNormLe hn hε hb hR _ u v k (tW_opNormLe hR S Ws k) (hDb _ (by omega)))
    hR1 hcL' hsum l hl
  have hu : nrm (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).1 ≤ |1 - ω| * nrm u + |ηu| * Db := by
    have e : (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R S Ws, v)).1
        = fun i => (1 - ω) * u i + (-ηu) * netDk act dact dl ε γ c L (tW R S Ws) u v L i := by
      funext i
      rw [stepWD_u]
      ring
    rw [e]
    refine (nrm_add_le _ _).trans ?_
    rw [nrm_smul, nrm_smul, abs_neg]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hDb L le_rfl) (abs_nonneg _))
  exact h.trans (by linarith)

/-- **The step-1 init-weight noise** Σ_{l<j} c (1 − ω) W_l y(x¹_l)/√n is O(L^-1/2) in L², every n (α = 1): leave-two-out
    flips with the step-1 leave-one-out bound `x1_loo_L2`. -/
theorem noise_L2 (hb : Bounds act dact dl A Bd Bl) {Bd2 Bl2 : ℝ} (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (hV : 0 ≤ V) (η0 : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V → ∀ j ≤ L,
      ∫ Ws, Programs.Stab.ms (∑ l ∈ range j, fun i => c0 / L * ((1 - ω) * Ops.linear (1 / Real.sqrt n)
          (tW R ∅ Ws l) (fun j => act (nz ε γ (x1 act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω R u v ∅ Ws l) j)) i))
        ∂matsLaw L n ≤ C / L := by
  obtain ⟨C1, hC10, hC1⟩ := x1_loo_L2 (ηu := ηu) (ηv := ηv) (ω := ω) (γ := γ) hb hd2 hl2 hε hc0 hR hV η0
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set a0 := c0 * (|1 - ω| * (R * (A * |γ|)))
  set d0 := c0 * (|1 - ω| * (R * (A * K))) * (C1 + C1)
  have ha0 : 0 ≤ a0 := by positivity
  have hd0 : 0 ≤ d0 := by positivity
  refine ⟨a0 ^ 2 + 2 * (a0 * d0), by positivity, ?_⟩
  intro L n hL hn u v hv j hj
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V)
  have hDb0 : 0 ≤ Db := by positivity
  have hDb : ∀ (S : Finset ℕ) (Ws : Idx L n → ℝ), ∀ k ≤ L,
      nrm (netDk act dact dl ε γ c L (tW R S Ws) u v k) ≤ Db := fun S Ws k hk =>
    (nrm_tD_le u v S Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V)
      gcongr)
  set y : (Fin n → ℝ) → Fin n → ℝ := fun x j => act (nz ε γ x j)
  set X1 : Finset ℕ → (Idx L n → ℝ) → ℕ → Fin n → ℝ := fun S Ws l =>
    x1 act dact dl ε γ c L ηu (η0 * L) ηv ω R u v S Ws l with hX1
  set F : Finset ℕ → ℕ → (Idx L n → ℝ) → Fin n → ℝ := fun S l Ws i =>
    c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (X1 S Ws l)) i) with hF
  set B1 := |1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * L * c| * (Db * (A * |γ|)))
  have hX1b : ∀ S Ws l, l ≤ L → nrm (X1 S Ws l) ≤ B1 := fun S Ws l hl =>
    nrm_x1_le hn hε hb hc hcL hR u v S Ws (hDb S Ws) hDb0 l hl
  have hFm : ∀ S l i, Measurable fun Ws => F S l Ws i := fun S l i => by
    simp only [hF, Ops.linear_apply, y]
    exact measurable_const.mul (measurable_const.mul ((Finset.measurable_sum _ fun j _ => (tW_meas ∅ l i j).mul
      ((measurable_act hb).comp (measurable_nz (x1_meas hb hd2 hl2 R u v S l) j))).mul_const _))
  have hFb : ∀ S l (Ws : Idx L n → ℝ), nrm (F S l Ws) ≤ a0 / L := fun S l Ws => by
    have e : F S l Ws = fun i => (c * (1 - ω)) * Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (X1 S Ws l)) i :=
      funext fun i => by simp only [hF]; ring
    rw [e, nrm_smul, abs_mul, abs_of_nonneg hc]
    have h1 := nrm_linear_le_R (tW_opNormLe hR ∅ Ws l) (y (X1 S Ws l))
    rw [abs_of_nonneg hR] at h1
    calc c * |1 - ω| * nrm (Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (y (X1 S Ws l)))
        ≤ c * |1 - ω| * (R * (A * |γ|)) := mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left
          (nrm_branch_le0 hε.le hb _) hR)) (by positivity)
      _ = a0 / L := by simp only [c, a0]; ring
  have hms : ∀ S l, ∫ Ws, Programs.Stab.ms (F S l Ws) ∂matsLaw L n ≤ (a0 / L) ^ 2 := fun S l =>
    integral_le_of_le (fun _ => ms_nonneg' _) fun Ws => by
      rw [← nrm_sq]
      exact pow_le_pow_left₀ (nrm_nonneg _) (hFb S l Ws) 2
  have hlinflip : ∀ (W : Fin n → Fin n → ℝ) (z : Fin n → ℝ),
      (fun i => c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (fun a b => -W a b) z i))
        = -fun i => c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) W z i) := fun W z => by
    funext i
    simp only [Ops.linear_apply, neg_mul, Finset.sum_neg_distrib, Pi.neg_apply]
    ring
  have hFl := flip_sum_ms (μ := matsLaw L n) (fun l => flipBlk l) (fun l => flipBlk_mp l) (F ∅)
    (fun l m => F (insert l (insert m ∅)) l)
    (fun l => L2v_of_nrm hn (hFm ∅ l) (hFb ∅ l)) (fun l m => L2v_of_nrm hn (hFm _ l) (hFb _ l))
    (fun l m _ Ws => by
      simp only [hF, hX1]
      rw [x1_flip_mem u v (mem_insert_self l _), tW_flip_self (Finset.notMem_empty l), hlinflip])
    (fun l m hlm Ws => by
      simp only [hF, hX1]
      rw [x1_flip_mem u v (mem_insert_of_mem (mem_insert_self l ∅)), tW_flip_ne (Ne.symm hlm)])
    (a := a0 / L) (d := d0 / (L : ℝ) ^ 2) (by positivity) (by positivity) (fun l => hms ∅ l)
    (fun l m _ => hms _ l) (fun l m hlm => by
      by_cases hl : l ≤ L
      · have hpw : ∀ Ws, nrm (F ∅ l Ws - F (insert l (insert m ∅)) l Ws)
            ≤ c * (|1 - ω| * (R * (A * K))) * nrm (fun i => X1 ∅ Ws l i - X1 (insert m ∅) Ws l i)
              + c * (|1 - ω| * (R * (A * K))) * nrm (fun i => X1 (insert m ∅) Ws l i
                - X1 (insert l (insert m ∅)) Ws l i) := fun Ws => by
          have e : F ∅ l Ws - F (insert l (insert m ∅)) l Ws = fun i => (c * (1 - ω)) * Ops.linear (1 / Real.sqrt n)
              (tW R ∅ Ws l) (fun j => y (X1 ∅ Ws l) j - y (X1 (insert l (insert m ∅)) Ws l) j) i := by
            funext i
            simp only [Pi.sub_apply, hF, Ops.linear_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]
            ring
          rw [e, nrm_smul, abs_mul, abs_of_nonneg hc]
          have h1 := nrm_linear_le_R (tW_opNormLe hR ∅ Ws l) (fun j => y (X1 ∅ Ws l) j
            - y (X1 (insert l (insert m ∅)) Ws l) j)
          rw [abs_of_nonneg hR] at h1
          have h2 := (nrm_y_sub (γ := γ) hε hb (X1 ∅ Ws l) (X1 (insert l (insert m ∅)) Ws l)).trans
            (mul_le_mul_of_nonneg_left (nrm_sub3_le _ (X1 (insert m ∅) Ws l) _) (by positivity))
          calc c * |1 - ω| * nrm (Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) _)
              ≤ c * |1 - ω| * (R * (A * K * (nrm (fun i => X1 ∅ Ws l i - X1 (insert m ∅) Ws l i)
                + nrm (fun i => X1 (insert m ∅) Ws l i - X1 (insert l (insert m ∅)) Ws l i)))) :=
                mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left h2 hR)) (by positivity)
            _ = _ := by ring
        have hm1 : ∀ (S : Finset ℕ) (m : ℕ), MemLp (fun Ws => nrm (fun i => X1 S Ws l i - X1 (insert m S) Ws l i)) 2
            (matsLaw L n) := fun S m =>
          memLp_nrm (fun i => (x1_meas hb hd2 hl2 R u v S l i).sub (x1_meas hb hd2 hl2 R u v (insert m S) l i))
            (B := B1 + B1) fun Ws => (nrm_sub_le _ _).trans (add_le_add (hX1b S Ws l hl) (hX1b _ Ws l hl))
        have hlm' : l ∉ insert m (∅ : Finset ℕ) := by simp [hlm]
        have i1 := l2_smul (a := c * (|1 - ω| * (R * (A * K)))) (hC1 L n hL hn u v hv ∅ m (Finset.notMem_empty m) l hl)
        have i2 := l2_smul (a := c * (|1 - ω| * (R * (A * K)))) (hC1 L n hL hn u v hv (insert m ∅) l hlm' l hl)
        have s := l2_add ((hm1 ∅ m).const_mul _) ((hm1 (insert m ∅) l).const_mul _) (by positivity) (by positivity)
          i1 i2
        calc _ = ∫ Ws, nrm (F ∅ l Ws - F (insert l (insert m ∅)) l Ws) ^ 2 ∂matsLaw L n := by simp_rw [nrm_sq]
          _ ≤ _ := (l2_mono (((hm1 ∅ m).const_mul _).add ((hm1 (insert m ∅) l).const_mul _))
              (fun _ => nrm_nonneg _) hpw).trans s
          _ = _ := by
              congr 1
              simp only [c, d0]
              field_simp
      · have e : ∀ Ws, F ∅ l Ws - F (insert l (insert m ∅)) l Ws = 0 := fun Ws => by
          funext i
          simp [hF, tW_ge (R := R) (S := ∅) (Nat.lt_of_not_le hl).le Ws, Ops.linear_apply]
        simp only [e]
        exact integral_le_of_le (fun _ => ms_nonneg' _) fun _ =>
          (le_of_eq (by simp [Programs.Stab.ms])).trans (sq_nonneg _)) j
  exact hFl.trans (flip_bound_le hj hL ha0 hd0)

/-- The step-1 stream's increment: the decayed init branch plus the rank-one update along δ⁰_(l+1). -/
lemma step1_succ (hn : 0 < n) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (l : ℕ) (i : Fin n) :
    netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 (l + 1) i
      = netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
          (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l i
        + c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c
            (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j)) i)
        + c * (-(ηW * c) * (crossN (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
            (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
          * netDk act dact dl ε γ c L W u v (L - (l + 1)) i)) := by
  set s := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)
  set y1 : Fin n → ℝ := fun j => act (nz ε γ (netX act ε γ c s.2.1 s.1 l) j)
  set y0 : Fin n → ℝ := fun j => act (nz ε γ (netX act ε γ c W u l) j)
  set δ := netDk act dact dl ε γ c L W u v (L - (l + 1))
  have hW1 : ∀ j, s.2.1 l i j / Real.sqrt n = (1 - ω) * (W l i j / Real.sqrt n) + (-(ηW * c)) * (δ i * y0 j / n) :=
    fun j => congrFun (congrFun (stepW_eq hn W u v l) i) j
  rw [netX_succ_apply, add_assoc, ← mul_add]
  congr 2
  simp only [Ops.linear_apply, crossN]
  have e : (∑ j, s.2.1 l i j * y1 j) * (1 / Real.sqrt n)
      = ∑ j, ((1 - ω) * (1 / Real.sqrt n) * (W l i j * y1 j) + (-(ηW * c)) * δ i / n * (y0 j * y1 j)) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := hW1 j
    rw [div_eq_mul_one_div] at this
    rw [mul_assoc, mul_comm (y1 j), ← mul_assoc, this]
    ring
  rw [e, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  ring

/-- Gronwall around a noise sum S (S₀ = 0): if e_(l+1) = e_l + (S_(l+1) − S_l) + c g_l with ‖g_l‖ ≤ Λ‖e_l‖ + ρ_l, then
    ‖e_j‖ ≤ ‖S_j‖ + exp(c Λ j) (‖e₀‖ + c Σ_(l<j) (Λ ‖S_l‖ + ρ_l)). -/
lemma gronwall_noise {e S g : ℕ → Fin n → ℝ} {ρ : ℕ → ℝ} {Λ : ℝ} (hc : 0 ≤ c) (hΛ : 0 ≤ Λ) (hρ : ∀ l, 0 ≤ ρ l)
    (hS0 : S 0 = fun _ => 0) (hrec : ∀ l, e (l + 1) = fun i => e l i + (S (l + 1) i - S l i) + c * g l i)
    (hg : ∀ l, nrm (g l) ≤ Λ * nrm (e l) + ρ l) (j : ℕ) :
    nrm (e j) ≤ nrm (S j) + Real.exp (c * Λ * j) * (nrm (e 0) + c * ∑ l ∈ range j, (Λ * nrm (S l) + ρ l)) := by
  have hstep : ∀ k < j, nrm (fun i => e (k + 1) i - S (k + 1) i)
      ≤ (1 + c * Λ) * nrm (fun i => e k i - S k i) + c * (Λ * nrm (S k) + ρ k) := fun k _ => by
    have e1 : (fun i => e (k + 1) i - S (k + 1) i) = fun i => (e k i - S k i) + c * g k i := by
      rw [hrec k]
      funext i
      ring
    rw [e1]
    have h1 := nrm_add_le (fun i => e k i - S k i) (fun i => c * g k i)
    rw [nrm_smul, abs_of_nonneg hc] at h1
    have h2 : nrm (e k) ≤ nrm (fun i => e k i - S k i) + nrm (S k) := by
      have := nrm_add_le (fun i => e k i - S k i) (S k)
      simpa using this
    have h3 := mul_le_mul_of_nonneg_left ((hg k).trans (add_le_add (mul_le_mul_of_nonneg_left h2 hΛ) le_rfl)) hc
    nlinarith
  have h := gronwall_var (a := fun k => nrm (fun i => e k i - S k i)) (r := fun _ => c * Λ)
    (κ := fun k => c * (Λ * nrm (S k) + ρ k)) (fun _ => nrm_nonneg _) (fun _ => by positivity)
    (fun k => by have := hρ k; have := nrm_nonneg (S k); positivity) j hstep
  have h0 : (fun i => e 0 i - S 0 i) = e 0 := by rw [hS0]; funext i; ring
  simp only [h0, sum_const, card_range, nsmul_eq_mul, ← mul_sum] at h
  have hej : nrm (e j) ≤ nrm (S j) + nrm (fun i => e j i - S j i) := by
    have := nrm_add_le (S j) (fun i => e j i - S j i)
    simpa using this
  refine hej.trans (add_le_add le_rfl (h.trans (le_of_eq ?_)))
  ring_nf

lemma nrm_sum_le {ι : Type*} (s : Finset ι) (f : ι → Fin n → ℝ) :
    nrm (∑ i ∈ s, f i) ≤ ∑ i ∈ s, nrm (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [nrm, Programs.Stab.ms]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (nrm_add_le (f a) (∑ i ∈ s, f i)).trans (add_le_add le_rfl ih)

/-- The rank-one coefficient of the trained vs the zero-branch step:
    ‖⟨y⁰, y¹⟩δ − ⟨ỹ⁰, ỹ¹⟩δ̃‖ ≤ A|γ|·AK·D̄ ‖x¹ − x̃¹‖ + AK·A|γ|·D̄ ‖x⁰ − u‖ + (A|γ|)² ‖δ − δ̃‖. -/
lemma coef_diff_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {Db : ℝ} (x0 x1 u xt δ δt : Fin n → ℝ)
    (hδ : nrm δ ≤ Db) :
    nrm (fun i => crossN (fun j => act (nz ε γ x0 j)) (fun j => act (nz ε γ x1 j)) * δ i
        - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ xt j)) * δt i)
      ≤ A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db * nrm (fun i => x1 i - xt i)
        + (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db * nrm (fun i => x0 i - u i)
          + (A * |γ|) ^ 2 * nrm (fun i => δ i - δt i)) := by
  have hA := hb.hA
  set y : (Fin n → ℝ) → Fin n → ℝ := fun x j => act (nz ε γ x j)
  have hy : ∀ x, nrm (y x) ≤ A * |γ| := fun x => nrm_branch_le0 hε.le hb x
  have hc1 : |crossN (y x0) (y x1) - crossN (y u) (y xt)|
      ≤ A * (2 * |γ| / Real.sqrt ε) * nrm (fun i => x0 i - u i) * (A * |γ|)
        + A * |γ| * (A * (2 * |γ| / Real.sqrt ε) * nrm (fun i => x1 i - xt i)) := by
    have e : crossN (y x0) (y x1) - crossN (y u) (y xt)
        = (∑ i, (y x0 i - y u i) * y x1 i) / n + (∑ i, y u i * (y x1 i - y xt i)) / n := by
      simp only [crossN, ← add_div, ← Finset.sum_add_distrib, ← sub_div, ← Finset.sum_sub_distrib]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e]
    refine (abs_add_le _ _).trans (add_le_add ((abs_avg_le _ _).trans ?_) ((abs_avg_le _ _).trans ?_))
    · exact mul_le_mul (nrm_y_sub hε hb x0 u) (hy x1) (nrm_nonneg _)
        (mul_nonneg (by positivity) (nrm_nonneg _))
    · exact mul_le_mul (hy u) (nrm_y_sub hε hb x1 xt) (nrm_nonneg _) (by positivity)
  have hc2 : |crossN (y u) (y xt)| ≤ (A * |γ|) ^ 2 :=
    (abs_avg_le _ _).trans (by rw [sq]; exact mul_le_mul (hy u) (hy xt) (nrm_nonneg _) (by positivity))
  have e : (fun i => crossN (y x0) (y x1) * δ i - crossN (y u) (y xt) * δt i)
      = fun i => (crossN (y x0) (y x1) - crossN (y u) (y xt)) * δ i + crossN (y u) (y xt) * (δ i - δt i) :=
    funext fun i => by ring
  rw [e]
  refine (nrm_add_le _ _).trans ?_
  rw [nrm_smul, nrm_smul]
  have hDb0 : 0 ≤ Db := (nrm_nonneg _).trans hδ
  have t1 := mul_le_mul hc1 hδ (nrm_nonneg _) (add_nonneg (mul_nonneg (mul_nonneg (by positivity)
    (nrm_nonneg _)) (by positivity)) (mul_nonneg (by positivity) (mul_nonneg (by positivity) (nrm_nonneg _))))
  have t2 := mul_le_mul_of_nonneg_right hc2 (nrm_nonneg (fun i => δ i - δt i))
  nlinarith [nrm_nonneg (fun i => x0 i - u i), nrm_nonneg (fun i => x1 i - xt i)]

/-- The trained minus the zero-init-branch step-1 stream. -/
def eS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l i
  - netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l i

/-- The init-weight noise of block l at step 1: c (1 − ω) W_l y(x¹_l)/√n. -/
def nS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  c * ((1 - ω) * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (nz ε γ (netX act ε γ c
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j)) i)

/-- The rank-one coefficient gap of block l at step 1 (trained minus zero branch), times −η_W c. -/
def gS (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u : Fin n → ℝ)
    (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) (l : ℕ) : Fin n → ℝ := fun i =>
  -(ηW * c) * (crossN (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
    * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
    - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ (netX act ε γ c
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) j)) * (dl (crossN v u) * v i))

lemma eS_succ (hn : 0 < n) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (l : ℕ) :
    eS act dact dl ε γ c L ηu ηW ηv ω u W v (l + 1) = fun i => eS act dact dl ε γ c L ηu ηW ηv ω u W v l i
      + nS act dact dl ε γ c L ηu ηW ηv ω u W v l i + c * gS act dact dl ε γ c L ηu ηW ηv ω u W v l i := by
  funext i
  have h2 := step1_succ (act := act) (dact := dact) (dl := dl) (ε := ε) (γ := γ) (c := c) (L := L) (ηu := ηu)
    (ηW := ηW) (ηv := ηv) (ω := ω) hn (fun _ _ _ => 0) u v l i
  rw [netX_zero, netDk_zero] at h2
  simp only [Ops.linear_apply, mul_zero, Finset.sum_const_zero, zero_mul, add_zero] at h2
  simp only [eS, nS, gS]
  rw [step1_succ hn W u v l i, h2]
  ring

lemma eS_zero (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) :
    nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v 0)
      = |ηu| * nrm (fun i => netDk act dact dl ε γ c L W u v L i - dl (crossN v u) * v i) := by
  rw [← abs_neg ηu, ← nrm_smul]
  congr 1
  funext i
  simp only [eS, netX, stepWD_u, netDk_zero]
  ring

lemma nrm_gS_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ)
    {Db : ℝ} (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L W u v k) ≤ Db) (l : ℕ) :
    nrm (gS act dact dl ε γ c L ηu ηW ηv ω u W v l)
      ≤ |ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db) * nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v l)
        + |ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db * nrm (fun i => netX act ε γ c W u l i - u i)
          + (A * |γ|) ^ 2 * nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)) := by
  have e1 : gS act dact dl ε γ c L ηu ηW ηv ω u W v l = fun i => (-(ηW * c)) * (crossN
      (fun j => act (nz ε γ (netX act ε γ c W u l) j)) (fun j => act (nz ε γ (netX act ε γ c
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) j))
      * netDk act dact dl ε γ c L W u v (L - (l + 1)) i
      - crossN (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ (netX act ε γ c
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) j)) * (dl (crossN v u) * v i)) := rfl
  rw [e1, nrm_smul, abs_neg]
  have h := coef_diff_le (γ := γ) hε hb (netX act ε γ c W u l) (netX act ε γ c
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).2.1 (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, W, v)).1 l) u
    (netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
      (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1 l) _ (fun i => dl (crossN v u) * v i)
    (hDb (L - (l + 1)) (by omega))
  refine (mul_le_mul_of_nonneg_left h (abs_nonneg _)).trans (le_of_eq ?_)
  unfold eS
  ring

/-- The trained step-1 stream against the zero-init-branch one, pathwise (Gronwall around the noise
    S_j = Σ_(l<j) nS_l): the gap is the noise plus the init-to-zero-branch gaps of u¹ (through δ⁰_L), of the streams x⁰_l
    and of the signals δ⁰. -/
theorem stream1_pw (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hc : 0 ≤ c) {c0 : ℝ}
    (hcL : c * L ≤ c0) (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) {Db : ℝ} (hDb0 : 0 ≤ Db)
    (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L W u v k) ≤ Db) {j : ℕ} (hj : j ≤ L) :
    nrm (eS act dact dl ε γ c L ηu ηW ηv ω u W v j)
      ≤ nrm (∑ l ∈ range j, nS act dact dl ε γ c L ηu ηW ηv ω u W v l)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db))) * |ηu|
          * nrm (fun i => netDk act dact dl ε γ c L W u v L i - dl (crossN v u) * v i)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * ∑ l ∈ range j, nrm (∑ l' ∈ range l, nS act dact dl ε γ c L ηu ηW ηv ω u W v l')
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db)))
          * ∑ l ∈ range j, nrm (fun i => netX act ε γ c W u l i - u i)
        + Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)))
          * (c * (|ηW * c| * (A * |γ|) ^ 2))
          * ∑ l ∈ range j, nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i) := by
  have hA := hb.hA
  have hK : 0 ≤ 2 * |γ| / Real.sqrt ε := by positivity
  have hΛ : 0 ≤ |ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db) := by positivity
  have hρ : ∀ l, 0 ≤ |ηW * c| * (A * (2 * |γ| / Real.sqrt ε) * (A * |γ|) * Db
      * nrm (fun i => netX act ε γ c W u l i - u i) + (A * |γ|) ^ 2
      * nrm (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)) := fun l => by
    have := nrm_nonneg (fun i => netX act ε γ c W u l i - u i)
    have := nrm_nonneg (fun i => netDk act dact dl ε γ c L W u v (L - (l + 1)) i - dl (crossN v u) * v i)
    positivity
  have hG := gronwall_noise (e := eS act dact dl ε γ c L ηu ηW ηv ω u W v)
    (S := fun j => ∑ l ∈ range j, nS act dact dl ε γ c L ηu ηW ηv ω u W v l) hc hΛ hρ
    (by simp only [range_zero, sum_empty]; rfl) (fun l => by
      rw [eS_succ hn u v W l, sum_range_succ]
      funext i
      simp only [Pi.add_apply]
      ring) (nrm_gS_le hε hb u v W hDb) j
  rw [eS_zero] at hG
  have hE : Real.exp (c * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db)) * j)
      ≤ Real.exp (c0 * (|ηW * c| * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * Db))) := Real.exp_le_exp.2 (by
    have : c * j ≤ c0 := (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hj) hc).trans hcL
    nlinarith)
  refine hG.trans (le_of_le_of_eq (add_le_add le_rfl (mul_le_mul_of_nonneg_right hE (add_nonneg
    (mul_nonneg (abs_nonneg _) (nrm_nonneg _)) (mul_nonneg hc (sum_nonneg fun l _ =>
      add_nonneg (mul_nonneg hΛ (nrm_nonneg _)) (hρ l)))))) ?_)
  simp only [sum_add_distrib, ← mul_sum]
  ring

/-- **The trained step-1 stream against the zero-init-branch stream, in L²** (truncated weights, α = 1: c = c₀/L,
    η_W = η₀L): E ms(x¹_j − x̃¹_j) ≤ C/L for every j ≤ L and every n. -/
theorem stream1_L2 (hb : Bounds act dact dl A Bd Bl) {Bd2 Bl2 : ℝ} (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (hV : 0 ≤ V) (η0 : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm v ≤ V → ∀ j ≤ L,
      ∫ Ws, nrm (eS act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v j) ^ 2 ∂matsLaw L n ≤ C / L := by
  obtain ⟨CI, hCI0, hCI⟩ := init_fwd_L2 hb hε hc0 hR (γ := γ) (dl := dl)
  obtain ⟨Cb, hCb0, hCb⟩ := init_bwd_L2 hb hd2 hl2 hε hc0 hR hV (γ := γ)
  obtain ⟨Cn, hCn0, hCn⟩ := noise_L2 (ηu := ηu) (ηv := ηv) (ω := ω) (γ := γ) hb hd2 hl2 hε hc0 hR hV η0
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set K := 2 * |γ| / Real.sqrt ε
  have hK : 0 ≤ K := by positivity
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V)
  have hDb0 : 0 ≤ Db := by positivity
  set H := |η0 * c0|
  set Λ := H * (A * |γ| * (A * K) * Db)
  set E2 := Real.exp (c0 * Λ)
  set M := Real.sqrt Cn + E2 * |ηu| * Real.sqrt Cb + E2 * Λ * c0 * Real.sqrt Cn
    + E2 * (H * (A * K * (A * |γ|) * Db)) * c0 * Real.sqrt CI + E2 * (H * (A * |γ|) ^ 2) * c0 * Real.sqrt Cb
  refine ⟨M ^ 2, sq_nonneg _, ?_⟩
  intro L n hL hn u v hv j hj
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hcj : c * j ≤ c0 := (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hj) hc).trans hcL
  have hηc : η0 * L * c = η0 * c0 := by simp only [c]; field_simp
  have hDb : ∀ (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db :=
    fun Ws k hk => (nrm_tD_le u v ∅ Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V)
      gcongr)
  have hpw := fun Ws : Idx L n → ℝ => stream1_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hc hcL u v
    (tW R ∅ Ws) hDb0 (hDb Ws) hj
  simp only [hηc] at hpw
  -- measurability and bounds of the five terms
  have hWm : ∀ k i j, Measurable fun Ws : Idx L n → ℝ => tW R ∅ Ws k i j := tW_meas ∅
  have hXm := netX_meas_of (ε := ε) (γ := γ) (c := c) (measurable_act hb) hWm (u := fun _ => u)
    fun _ => measurable_const
  have hDm := netDk_meas_of (ε := ε) (γ := γ) (c := c) (L := L) (measurable_act hb) (measurable_of_lip hd2)
    (measurable_of_lip hl2) hWm (u := fun _ => u) (v := fun _ => v) (fun _ => measurable_const) (fun _ => measurable_const)
  have hnSm : ∀ l i, Measurable fun Ws : Idx L n → ℝ =>
      nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l i := fun l i => by
    simp only [nS, Ops.linear_apply]
    exact measurable_const.mul (measurable_const.mul ((Finset.measurable_sum _ fun j _ => (hWm l i j).mul
      ((measurable_act hb).comp (measurable_nz (x1_meas hb hd2 hl2 R u v ∅ l) j))).mul_const _))
  have hnSb : ∀ l (Ws : Idx L n → ℝ), nrm (nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l)
      ≤ c * |1 - ω| * (R * (A * |γ|)) := fun l Ws => by
    have e : nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l = fun i => (c * (1 - ω)) *
        Ops.linear (1 / Real.sqrt n) (tW R ∅ Ws l) (fun j => act (nz ε γ (x1 act dact dl ε γ c L ηu (η0 * L) ηv ω
          R u v ∅ Ws l) j)) i := funext fun i => by simp only [nS, x1]; ring
    rw [e, nrm_smul, abs_mul, abs_of_nonneg hc]
    have h1 := nrm_linear_le_R (tW_opNormLe hR ∅ Ws l) (fun j => act (nz ε γ (x1 act dact dl ε γ c L ηu (η0 * L)
      ηv ω R u v ∅ Ws l) j))
    rw [abs_of_nonneg hR] at h1
    exact mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left (nrm_branch_le0 hε.le hb _) hR))
      (by positivity)
  have hSm : ∀ l, MemLp (fun Ws : Idx L n → ℝ => nrm (∑ l' ∈ range l,
      nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l')) 2 (matsLaw L n) := fun l =>
    memLp_nrm (fun i => by
      simp only [Finset.sum_apply]
      exact Finset.measurable_sum _ fun l' _ => hnSm l' i)
      (B := ∑ _l' ∈ range l, c * |1 - ω| * (R * (A * |γ|))) fun Ws =>
        (nrm_sum_le _ _).trans (sum_le_sum fun l' _ => hnSb l' Ws)
  have hδm : ∀ k, k ≤ L → MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - dl (crossN v u) * v i)) 2 (matsLaw L n) := fun k hk =>
    memLp_nrm (fun i => (hDm k i).sub measurable_const) (B := Db + nrm (fun i => dl (crossN v u) * v i)) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (hDb Ws k hk) le_rfl)
  have hxm : ∀ l, l ≤ L → MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u l i - u i)) 2
      (matsLaw L n) := fun l hl =>
    memLp_nrm (fun i => (hXm l i).sub measurable_const) (B := nrm u + c0 * A * |γ| * R + nrm u) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
        (fun l _ => tW_opNormLe hR ∅ Ws l) hR (by rwa [abs_of_nonneg hc])
        (le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])) l hl) le_rfl)
  -- the L² bounds of the inputs
  have iS : ∀ l, l ≤ L → ∫ Ws, nrm (∑ l' ∈ range l, nS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v l') ^ 2
      ∂matsLaw L n ≤ (Real.sqrt Cn / Real.sqrt L) ^ 2 := fun l hl => by
    rw [sqrt_div_sq hCn0 hLr]
    simp_rw [nrm_sq]
    exact hCn L n hL hn u v hv l hl
  have iδ : ∀ k, k ≤ L → ∫ Ws, nrm (fun i => netDk act dact dl ε γ c L (tW R ∅ Ws) u v k i
      - dl (crossN v u) * v i) ^ 2 ∂matsLaw L n ≤ (Real.sqrt Cb / Real.sqrt L) ^ 2 := fun k hk => by
    rw [sqrt_div_sq hCb0 hLr]
    exact hCb L n hL hn u v hv k hk
  have ix : ∀ l, l ≤ L → ∫ Ws, nrm (fun i => netX act ε γ c (tW R ∅ Ws) u l i - u i) ^ 2 ∂matsLaw L n
      ≤ (Real.sqrt CI / Real.sqrt L) ^ 2 := fun l hl => by
    rw [sqrt_div_sq hCI0 hLr]
    exact hCI L n hL hn u l hl
  have hs : ∀ (a : ℝ), 0 ≤ a → ∀ (f : ℕ → (Idx L n → ℝ) → ℝ), (∀ l, l < j → MemLp (f l) 2 (matsLaw L n)) →
      (∀ l, l < j → ∫ Ws, f l Ws ^ 2 ∂matsLaw L n ≤ a ^ 2) →
      ∫ Ws, (∑ l ∈ range j, f l Ws) ^ 2 ∂matsLaw L n ≤ (j * a) ^ 2 := fun a ha f hf hfa => by
    have := l2_sum (range j) (f := f) (a := fun _ => a) (fun l hl => hf l (mem_range.1 hl)) (fun _ _ => ha)
      (fun l hl => hfa l (mem_range.1 hl))
    rwa [sum_const, card_range, nsmul_eq_mul] at this
  have hsq : ∀ C, 0 ≤ C → 0 ≤ Real.sqrt C / Real.sqrt L := fun C _ => by positivity
  have hBnd := l2_five (μ := matsLaw L n) (hSm j) ((hδm L le_rfl).const_mul (E2 * |ηu|))
    ((memLp_finsetSum _ fun l _ => hSm l).const_mul (E2 * (c * Λ)))
    ((memLp_finsetSum _ fun l hl => hxm l (by have := mem_range.1 hl; omega)).const_mul
      (E2 * (c * (H * (A * K * (A * |γ|) * Db)))))
    ((memLp_finsetSum _ fun l _ => hδm (L - (l + 1)) (by omega)).const_mul (E2 * (c * (H * (A * |γ|) ^ 2))))
    (iS j hj) (l2_smul (iδ L le_rfl))
    (l2_smul (hs _ (hsq Cn hCn0) _ (fun l _ => hSm l) fun l hl => iS l (by omega)))
    (l2_smul (hs _ (hsq CI hCI0) _ (fun l hl => hxm l (by omega)) fun l hl => ix l (by omega)))
    (l2_smul (hs _ (hsq Cb hCb0) _ (fun l _ => hδm (L - (l + 1)) (by omega)) fun l _ => iδ _ (by omega)))
    (hsq Cn hCn0) (by have := hsq Cb hCb0; positivity) (by have := hsq Cn hCn0; positivity)
    (by have := hsq CI hCI0; positivity) (by have := hsq Cb hCb0; positivity) (fun _ => nrm_nonneg _)
    (fun Ws => (hpw Ws).trans (le_of_eq (by simp only [Λ, H, E2, K, Db, mul_assoc])))
  refine hBnd.trans ?_
  have hΛ0 : 0 ≤ Λ := by positivity
  have hM0 : 0 ≤ M := by
    have := Real.sqrt_nonneg Cn
    have := Real.sqrt_nonneg Cb
    have := Real.sqrt_nonneg CI
    have := (Real.exp_pos (c0 * Λ)).le
    have : 0 ≤ H * (A * K * (A * |γ|) * Db) := by positivity
    have : 0 ≤ H * (A * |γ|) ^ 2 := by positivity
    simp only [M, E2]
    positivity
  rw [← sqrt_div_sq (sq_nonneg M) hLr, Real.sqrt_sq hM0]
  refine pow_le_pow_left₀ (by have := hsq Cn hCn0; have := hsq Cb hCb0; have := hsq CI hCI0; positivity) ?_ 2
  have hjc : c * j * (1 / Real.sqrt L) ≤ c0 * (1 / Real.sqrt L) :=
    mul_le_mul_of_nonneg_right hcj (by positivity)
  simp only [M, add_div]
  have hΛ := hΛ0
  have t3 : E2 * (c * Λ) * (j * (Real.sqrt Cn / Real.sqrt L)) ≤ E2 * Λ * c0 * Real.sqrt Cn / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le hΛ) (Real.sqrt_nonneg Cn))
    calc _ = E2 * Λ * Real.sqrt Cn * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * Λ * Real.sqrt Cn * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t4 : E2 * (c * (H * (A * K * (A * |γ|) * Db))) * (j * (Real.sqrt CI / Real.sqrt L))
      ≤ E2 * (H * (A * K * (A * |γ|) * Db)) * c0 * Real.sqrt CI / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le
      (by positivity : 0 ≤ H * (A * K * (A * |γ|) * Db))) (Real.sqrt_nonneg CI))
    calc _ = E2 * (H * (A * K * (A * |γ|) * Db)) * Real.sqrt CI * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * (H * (A * K * (A * |γ|) * Db)) * Real.sqrt CI * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t5 : E2 * (c * (H * (A * |γ|) ^ 2)) * (j * (Real.sqrt Cb / Real.sqrt L))
      ≤ E2 * (H * (A * |γ|) ^ 2) * c0 * Real.sqrt Cb / Real.sqrt L := by
    have := mul_le_mul_of_nonneg_left hjc (mul_nonneg (mul_nonneg (Real.exp_pos (c0 * Λ)).le
      (by positivity : 0 ≤ H * (A * |γ|) ^ 2)) (Real.sqrt_nonneg Cb))
    calc _ = E2 * (H * (A * |γ|) ^ 2) * Real.sqrt Cb * (c * j * (1 / Real.sqrt L)) := by ring
      _ ≤ E2 * (H * (A * |γ|) ^ 2) * Real.sqrt Cb * (c0 * (1 / Real.sqrt L)) := this
      _ = _ := by ring
  have t2 : E2 * |ηu| * (Real.sqrt Cb / Real.sqrt L) = E2 * |ηu| * Real.sqrt Cb / Real.sqrt L := by ring
  linarith

/-- The step-1 output, trained against zero-init-branch, pathwise:
    |f¹ − f̃¹| ≤ P₁ ‖x⁰_L − u‖ + P₂ ‖x¹_L − x̃¹_L‖ (v¹ − ṽ¹ is driven by x⁰_L − u). -/
lemma out1_pw (hn : 0 < n) (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {Bl2 : ℝ}
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hc : 0 ≤ c) {c0 R U V Db : ℝ} (hcL : c * L ≤ c0) (hR : 0 ≤ R)
    (u v : Fin n → ℝ) (hu : nrm u ≤ U) (hv : nrm v ≤ V) (Ws : Idx L n → ℝ) (hDb0 : 0 ≤ Db)
    (hDb : ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db) :
    |netOut act ε γ c L (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)).2.2
      - netOut act ε γ c L (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.2|
      ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl)
          * (|1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))))
          * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)
        + (|1 - ω| * V + |ηv| * Bl * U) * nrm (eS act dact dl ε γ c L ηu ηW ηv ω u (tW R ∅ Ws) v L) := by
  have hA := hb.hA
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  have hU : 0 ≤ U := (nrm_nonneg _).trans hu
  have hV : 0 ≤ V := (nrm_nonneg _).trans hv
  set s := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v)
  set s0 := stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)
  set x0 := netX act ε γ c (tW R ∅ Ws) u L
  have hc0 : 0 ≤ c0 := (mul_nonneg hc (Nat.cast_nonneg L)).trans hcL
  have hcL' : |c| * L ≤ c0 := by rw [abs_of_nonneg hc]; exact hcL
  have hsR : ∑ _l ∈ range L, R ≤ R * L := le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])
  have hx0 : nrm x0 ≤ U + c0 * A * |γ| * R := by
    have := nrm_netX_le_avg (γ := γ) (c := c) (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
      (fun l _ => tW_opNormLe hR ∅ Ws l) hR hcL' hsR L le_rfl
    linarith
  have hx1 : nrm (netX act ε γ c s.2.1 s.1 L)
      ≤ |1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|))) :=
    (nrm_x1_le hn hε hb hc hcL hR u v ∅ Ws hDb hDb0 L le_rfl).trans (by
      have := mul_le_mul_of_nonneg_left hu (abs_nonneg (1 - ω))
      linarith)
  have hv1 : s.2.2 = fun i => (1 - ω) * v i - ηv * (dl (netOut act ε γ c L (tW R ∅ Ws) u v) * x0 i) :=
    funext fun i => stepWD_v act dact dl ε γ c L ηu ηW ηv ω (u, tW R ∅ Ws, v) i
  have hv0 : s0.2.2 = fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i) := by
    funext i
    rw [stepWD_v]
    simp only [netX_zero]
    rw [netOut_eq, netX_zero]
    rfl
  have hf0 : |netOut act ε γ c L (tW R ∅ Ws) u v - crossN v u| ≤ V * nrm (fun i => x0 i - u i) := by
    rw [netOut_eq, crossN, ← sub_div, ← sum_sub_distrib]
    simp_rw [← mul_sub]
    exact (abs_avg_le _ _).trans (mul_le_mul_of_nonneg_right hv (nrm_nonneg _))
  have hdv : nrm (fun i => s.2.2 i - s0.2.2 i) ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl)
      * nrm (fun i => x0 i - u i) := by
    have e : (fun i => s.2.2 i - s0.2.2 i) = fun i => (-ηv) * ((dl (netOut act ε γ c L (tW R ∅ Ws) u v)
        - dl (crossN v u)) * x0 i + dl (crossN v u) * (x0 i - u i)) := by
      rw [hv1, hv0]
      funext i
      ring
    rw [e, nrm_smul, abs_neg]
    refine (mul_le_mul_of_nonneg_left (nrm_add_le _ _) (abs_nonneg _)).trans ?_
    rw [nrm_smul, nrm_smul]
    have h1 : |dl (netOut act ε γ c L (tW R ∅ Ws) u v) - dl (crossN v u)| * nrm x0
        ≤ Bl2 * V * (U + c0 * A * |γ| * R) * nrm (fun i => x0 i - u i) := by
      have := mul_le_mul ((hl2 _ _).trans (mul_le_mul_of_nonneg_left hf0 hBl2)) hx0 (nrm_nonneg _)
        (mul_nonneg hBl2 (mul_nonneg hV (nrm_nonneg _)))
      linarith
    have h2 := mul_le_mul_of_nonneg_right (hb.bddl (crossN v u)) (nrm_nonneg (fun i => x0 i - u i))
    nlinarith [abs_nonneg ηv]
  have hv0b : nrm s0.2.2 ≤ |1 - ω| * V + |ηv| * Bl * U := by
    rw [hv0]
    have e : (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
        = fun i => (1 - ω) * v i + (-(ηv * dl (crossN v u))) * u i := funext fun i => by ring
    rw [e]
    refine (nrm_add_le _ _).trans ?_
    rw [nrm_smul, nrm_smul, abs_neg, abs_mul]
    have := mul_le_mul (mul_le_mul_of_nonneg_left (hb.bddl (crossN v u)) (abs_nonneg ηv)) hu (nrm_nonneg _)
      (by positivity)
    have := mul_le_mul_of_nonneg_left hv (abs_nonneg (1 - ω))
    linarith
  have e : netOut act ε γ c L s.2.1 s.1 s.2.2 - netOut act ε γ c L s0.2.1 s0.1 s0.2.2
      = (∑ i, (s.2.2 i - s0.2.2 i) * netX act ε γ c s.2.1 s.1 L i) / n
        + (∑ i, s0.2.2 i * eS act dact dl ε γ c L ηu ηW ηv ω u (tW R ∅ Ws) v L i) / n := by
    rw [netOut_eq, netOut_eq, ← add_div, ← sub_div, ← sum_add_distrib, ← sum_sub_distrib]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [eS]
    ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ((abs_avg_le _ _).trans ?_) ((abs_avg_le _ _).trans ?_))
  · calc _ ≤ |ηv| * (Bl2 * V * (U + c0 * A * |γ| * R) + Bl) * nrm (fun i => x0 i - u i)
          * (|1 - ω| * U + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |ηW * c| * (Db * (A * |γ|)))) :=
          mul_le_mul hdv hx1 (nrm_nonneg _) (mul_nonneg (mul_nonneg (abs_nonneg _) (add_nonneg (mul_nonneg
            (mul_nonneg hBl2 hV) (add_nonneg hU (mul_nonneg (mul_nonneg (mul_nonneg hc0 hA) (abs_nonneg _)) hR)))
            hBl)) (nrm_nonneg _))
      _ = _ := by ring
  · exact mul_le_mul_of_nonneg_right hv0b (nrm_nonneg _)

end Step1

section Main

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bd2 Bl2 ε γ : ℝ}

/-- **(d1) The α = 1 trained one-step limit** (c = c₀/L, η_W = η₀L, the engine's α = 1 rates of
    `depth_ray_sgd_exponents`): on the event that every block has ‖W_k/√n‖ ≤ R, the executed network after one SGD
    step is within O(L^-1/2) in L² of the one-step network grown from zero init branches (same u, v):
    E[1_E ms(x¹_l − x̃¹_l)] + E[1_E |f¹ − f̃¹|²] ≤ C/L for every l ≤ L and every width n. -/
theorem d1_one_step (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R U V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (ηu η0 ηv ω : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm u ≤ U → nrm v ≤ V → ∀ l ≤ L,
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1 l i
            - xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1 l i)) Ws ∂matsLaw L n
        + ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => (netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
            - netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.2) ^ 2) Ws
          ∂matsLaw L n ≤ C / L := by
  set U' := max U 0
  set V' := max V 0
  have hU' : 0 ≤ U' := le_max_right _ _
  have hV' : 0 ≤ V' := le_max_right _ _
  obtain ⟨Cs, hCs0, hCs⟩ := stream1_L2 (ηu := ηu) (ηv := ηv) (ω := ω) (γ := γ) hb hd2 hl2 hε hc0 hR hV' η0
  obtain ⟨CI, hCI0, hCI⟩ := init_fwd_L2 hb hε hc0 hR (γ := γ) (dl := dl)
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  set K := 2 * |γ| / Real.sqrt ε
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V')
  have hDb0 : 0 ≤ Db := by positivity
  set P1 := |ηv| * (Bl2 * V' * (U' + c0 * A * |γ| * R) + Bl)
    * (|1 - ω| * U' + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * c0| * (Db * (A * |γ|))))
  set P2 := |1 - ω| * V' + |ηv| * Bl * U'
  refine ⟨Cs + (2 * (P1 ^ 2 * CI) + 2 * (P2 ^ 2 * Cs)), by positivity, ?_⟩
  intro L n hL hn u v hu hv l hl
  have hu' : nrm u ≤ U' := hu.trans (le_max_left _ _)
  have hv' : nrm v ≤ V' := hv.trans (le_max_left _ _)
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hηc : η0 * L * c = η0 * c0 := by simp only [c]; field_simp
  have hDb : ∀ (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db :=
    fun Ws k hk => (nrm_tD_le u v ∅ Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V')
      gcongr)
  set E := {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}
  -- integrability of the dominating terms
  have heS : ∀ j, j ≤ L → MemLp (fun Ws => nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v j)) 2
      (matsLaw L n) := fun j hj =>
    memLp_nrm (fun i => (x1_meas hb hd2 hl2 R u v ∅ j i).sub measurable_const)
      (B := |1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * L * c| * (Db * (A * |γ|)))
        + nrm (fun i => netX act ε γ c (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.1
          (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).1 j i))
      fun Ws => (nrm_sub_le _ _).trans (add_le_add (nrm_x1_le hn hε hb hc hcL hR u v ∅ Ws (hDb Ws) hDb0 j hj) le_rfl)
  have hx0 : MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) 2 (matsLaw L n) :=
    memLp_nrm (fun i => (netX_meas_of (measurable_act hb) (fun k i j => tW_meas ∅ k i j) (u := fun _ => u)
      (fun _ => measurable_const) L i).sub measurable_const) (B := nrm u + c0 * A * |γ| * R + nrm u) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
        (fun l _ => tW_opNormLe hR ∅ Ws l) hR (by rwa [abs_of_nonneg hc])
        (le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])) L le_rfl) le_rfl)
  -- the stream
  have h1 : ∫ Ws, E.indicator (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ c L ηu (η0 * L) ηv ω
        (u, wOf Ws, v) 1 l i - xRun act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1 l i)) Ws
      ∂matsLaw L n ≤ Cs / L := by
    refine (integral_mono_of_nonneg (ae_of_all _ fun Ws => Set.indicator_nonneg (fun _ _ => ms_nonneg' _) Ws)
      (heS l hl).integrable_sq (ae_of_all _ fun Ws => ?_)).trans (hCs L n hL hn u v hv' l hl)
    dsimp only
    by_cases hW : Ws ∈ E
    · rw [Set.indicator_of_mem hW, ← tW_empty_eq hW, ← nrm_sq]
      exact le_rfl
    · rw [Set.indicator_of_notMem hW]
      exact sq_nonneg _
  -- the output
  have hf : ∀ Ws, |netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.2
      - netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.2|
      ≤ P1 * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)
        + P2 * nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v L) := fun Ws => by
    have := out1_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hl2 hc hcL hR u v hu' hv' Ws hDb0 (hDb Ws)
    rwa [hηc] at this
  have i1 := ((hx0.const_mul P1).integrable_sq.const_mul 2)
  have i2 := (((heS L le_rfl).const_mul P2).integrable_sq.const_mul 2)
  have h2 : ∫ Ws, E.indicator (fun Ws => (netOut act ε γ c L (run act dact dl ε γ c L ηu (η0 * L) ηv ω
          (u, wOf Ws, v) 1).2.1 (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
        - netOut act ε γ c L (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.2) ^ 2) Ws ∂matsLaw L n
      ≤ 2 * (P1 ^ 2 * CI) / L + 2 * (P2 ^ 2 * Cs) / L := by
    refine (integral_mono_of_nonneg (ae_of_all _ fun Ws => Set.indicator_nonneg (fun _ _ => sq_nonneg _) Ws)
      (i1.add i2) (ae_of_all _ fun Ws => ?_)).trans ?_
    · by_cases hW : Ws ∈ E
      · rw [Set.indicator_of_mem hW, ← tW_empty_eq hW]
        have h0 := hf Ws
        have := sq_le_two_mul_add (abs_nonneg _) h0
        rw [sq_abs] at this
        exact this
      · rw [Set.indicator_of_notMem hW]
        have := sq_nonneg (P1 * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i))
        have := sq_nonneg (P2 * nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v L))
        simp only [Pi.add_apply]
        positivity
    · simp only [Pi.add_apply]
      rw [integral_add i1 i2, integral_const_mul, integral_const_mul]
      simp_rw [mul_pow P1, mul_pow P2]
      rw [integral_const_mul, integral_const_mul, mul_div_assoc, mul_div_assoc, mul_div_assoc, mul_div_assoc]
      gcongr
      · exact hCI L n hL hn u L le_rfl
      · exact hCs L n hL hn u v hv' L le_rfl
  calc _ ≤ Cs / L + (2 * (P1 ^ 2 * CI) / L + 2 * (P2 ^ 2 * Cs) / L) := add_le_add h1 h2
    _ = _ := by ring

/-- The zero-init-branch network's output after one step, in closed form: f̃¹ = ⟨ṽ¹, (1 − ω)u + β_L v⟩_n with
    ṽ¹ = (1 − ω)v − η_v ℓ'(⟨v, u⟩_n) u (`zero_branch_one_step`). -/
lemma zero_branch_out (hn : 0 < n) (c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u v : Fin n → ℝ) :
    netOut act ε γ c L (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).2.1
        (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).1
        (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).2.2
      = crossN (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
          (fun i => (1 - ω) * u i + zbeta act dl ε γ c ηu ηW ω u v L * v i) := by
  have hx := zero_branch_one_step act dact dl ε γ c L ηu ηW ηv ω hn u v L
  have h0 : netOut act ε γ c L (fun _ _ _ => 0) u v = crossN v u := by
    rw [netOut_eq, netX_zero]
    rfl
  unfold xRun at hx
  rw [netOut_eq, hx, crossN]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  show (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.2 i * _ = _
  rw [stepWD_v]
  simp only [h0, netX_zero]

/-- **The first trained-limit statement** (α = 1, every n): on the operator-norm event the one-step trained stream is
    within O(L^-1/2) in L² of the explicit Euler stream (1 − ω)u + β_l v (`zbeta`, the Euler scheme of
    β' = −c₀²η₀ ℓ'(f̃⁰) κ_n(β)), and the output of ⟨ṽ¹, (1 − ω)u + β_L v⟩_n. -/
theorem d1_euler (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R U V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (ηu η0 ηv ω : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm u ≤ U → nrm v ≤ V → ∀ l ≤ L,
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1 l i
            - ((1 - ω) * u i + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l * v i))) Ws ∂matsLaw L n ≤ C / L ∧
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => (netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
            - crossN (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
                (fun i => (1 - ω) * u i + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v L * v i)) ^ 2) Ws
          ∂matsLaw L n ≤ C / L := by
  obtain ⟨C, hC0, hC⟩ := d1_one_step (γ := γ) (U := U) (V := V) hb hd2 hl2 hε hc0 hR ηu η0 ηv ω
  refine ⟨C, hC0, fun L n hL hn u v hu hv l hl => ?_⟩
  have h := hC L n hL hn u v hu hv l hl
  rw [zero_branch_one_step act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω hn u v l,
    zero_branch_out hn (c0 / L) L ηu (η0 * L) ηv ω u v] at h
  exact ⟨le_trans (le_add_of_nonneg_right (integral_nonneg fun Ws => Set.indicator_nonneg
    (fun _ _ => sq_nonneg _) Ws)) h, le_trans (le_add_of_nonneg_left (integral_nonneg fun Ws =>
      Set.indicator_nonneg (fun _ _ => ms_nonneg' _) Ws)) h⟩

end Main

end TensorEngine.DepthRay

