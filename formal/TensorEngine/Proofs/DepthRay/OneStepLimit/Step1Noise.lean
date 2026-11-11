import TensorEngine.Proofs.DepthRay.OneStepLimit.InitFwd
/-! The step-1 stream: leave-one-out sensitivity in L² (`x1_loo_L2`) and the init-weight noise (`noise_L2`). -/

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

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
      (W := tW R S Ws) (W' := tW R (insert m S) Ws) (m := m) (tW_opNormLe R S Ws) (tW_opNormLe R _ Ws)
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
    hε.le hb (fun _ => hR1) (fun k _ => stepW_opNormLe hn hε hb hR _ u v k (tW_opNormLe R S Ws k) (hDb _ (by omega)))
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
    have h1 := nrm_linear_le_R (tW_opNormLe R ∅ Ws l) (y (X1 S Ws l))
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
          have h1 := nrm_linear_le_R (tW_opNormLe R ∅ Ws l) (fun j => y (X1 ∅ Ws l) j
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


end Step1

end TensorEngine.DepthRay
