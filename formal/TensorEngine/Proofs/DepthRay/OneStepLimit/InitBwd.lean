import TensorEngine.Proofs.DepthRay.OneStepLimit.InitFwd
/-! Init backward signals converge to their zero-branch values in L² (`init_bwd_L2`). -/

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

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
        mul_le_mul_of_nonneg_left ((nrm_branchGrad_le hc hb hR (tW_opNormLe R ∅ Ws b) _ _).trans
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
      (nrm_hadamard_le hb hR (tW_opNormLe R ∅ Ws b) _ _ _).trans (by gcongr; exact hDb _ Ws k hk)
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
      exact bwd_incr_pw hε hc hb hR (tW_opNormLe R ∅ Ws b) _ _ _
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
        (fun l _ => tW_opNormLe R ∅ Ws l) hR (by rwa [abs_of_nonneg hc]) (by simp [mul_comm]) L le_rfl) le_rfl))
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

end TensorEngine.DepthRay
