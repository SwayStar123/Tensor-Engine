/- The α = 1 depth limit of the executed single-matrix pre-norm stack (S2b, task 45).

   (d1) at t = 0: the init stream x_l⁰ − u = c Σ_{k<l} W_k y_k/√n has increments orthogonal to the past
   (`StreamScale.block_orth`); the vector Kolmogorov inequality (`kolmogorov_orth_vec`) gives
   P(∃ l ≤ L, ms(x_l⁰ − u) ≥ t) ≤ c² L Y / t = c₀² Y/(L t) at c = c₀/L, every n (`netX_init_limit_ray`).
   Pieces of (d1) at t = 1, where the noise is no martingale (block l is seen by the backward pass): the leave-two-out
   bound by block sign flips (`flip_sum_ms`, with `flipBlk`, the truncated blocks `tblk`/`tW`), the conditional
   variance of the transposed branch gradient (`hadamard_transpose`: the backward act'(nz x) ⊙ term is O(c) only in L²)
   and the Lipschitz norm backward (`nrm_vjp_sub_le`). (d2)'s discrete side: with W⁰ = 0 one SGD step gives the
   stream (1 − ω)u + β_l v with β an Euler scheme (`zero_branch_one_step`). -/
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.DepthRay.TStep

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

section KolmogorovVec

variable {I J : Type*} [Fintype I] [Fintype J] (S : ℕ → Set I) (N : ℕ → J → (I → ℝ) → ℝ)

/-- Kolmogorov's inequality for a vector process (coordinates j ∈ J) whose increments are orthogonal to the past:
    P(∃ l ≤ L, Σ_j N_l,j² ≥ t) ≤ E Σ_j N_L,j² / t. -/
theorem kolmogorov_orth_vec (L : ℕ) (hmono : ∀ j l, j ≤ l → l ≤ L → S j ⊆ S l)
    (hNm : ∀ l ≤ L, ∀ a, Measurable (N l a)) (hNd : ∀ l ≤ L, ∀ a, Det (S l) (N l a))
    (hN2 : ∀ l ≤ L, ∀ a, MemLp (N l a) 2 (Programs.stdG I))
    (horth : ∀ l ≤ L, ∀ a G, Det (S l) G → Measurable G → MemLp G 2 (Programs.stdG I) →
      ∫ w, (N L a w - N l a w) * G w ∂Programs.stdG I = 0)
    {t : ℝ} (ht : 0 < t) :
    Programs.stdG I {w | ∃ l ≤ L, t ≤ ∑ a, N l a w ^ 2}
      ≤ ENNReal.ofReal ((∫ w, ∑ a, N L a w ^ 2 ∂Programs.stdG I) / t) := by
  classical
  set μ := Programs.stdG I
  set Q : ℕ → (I → ℝ) → ℝ := fun l w => ∑ a, N l a w ^ 2 with hQ
  have hQm : ∀ l ≤ L, Measurable (Q l) := fun l hl =>
    Finset.measurable_sum _ fun a _ => (hNm l hl a).pow_const 2
  have hQi : ∀ l ≤ L, Integrable (Q l) μ := fun l hl =>
    integrable_finsetSum _ fun a _ => (hN2 l hl a).integrable_sq
  set A : ℕ → Set (I → ℝ) := fun l => {w | t ≤ Q l w ∧ ∀ j < l, Q j w < t} with hA
  have hAm : ∀ l ≤ L, MeasurableSet (A l) := fun l hl => by
    have : A l = {w | t ≤ Q l w} ∩ ⋂ j ∈ Finset.range l, {w | Q j w < t} := by
      ext w
      simp [hA]
    rw [this]
    refine (measurableSet_le measurable_const (hQm l hl)).inter
      (Finset.measurableSet_biInter _ fun j hj => measurableSet_lt (hQm j ?_) measurable_const)
    exact (Finset.mem_range.1 hj).le.trans hl
  have hAd : ∀ l ≤ L, ∀ w w', (∀ p ∈ S l, w p = w' p) → (w ∈ A l ↔ w' ∈ A l) := fun l hl w w' hw => by
    have hj : ∀ j ≤ l, Q j w = Q j w' := fun j hj => by
      simp only [hQ]
      exact Finset.sum_congr rfl fun a _ => by
        rw [hNd j (hj.trans hl) a w w' fun p hp => hw p (hmono j l hj hl hp)]
    simp only [hA, Set.mem_ofPred_eq, hj l le_rfl]
    exact and_congr_right fun _ => forall_congr' fun j => forall_congr' fun hjl => by rw [hj j hjl.le]
  have hdisj : ∀ l l', l < l' → Disjoint (A l) (A l') := fun l l' hll' =>
    Set.disjoint_left.2 fun w hw hw' => absurd (hw'.2 l hll') (not_lt.2 hw.1)
  -- first passage at l: the cross term ⟨N_l, N_L − N_l⟩ on A l integrates to 0
  have key : ∀ l ≤ L, t * μ.real (A l) ≤ ∫ w in A l, Q L w ∂μ := fun l hl => by
    have hI3 : ∀ a, Integrable (fun w => N l a w * (N L a w - N l a w)) μ := fun a =>
      (hN2 l hl a).integrable_mul ((hN2 L le_rfl a).sub (hN2 l hl a))
    have hG0 : ∀ a, ∫ w in A l, N l a w * (N L a w - N l a w) ∂μ = 0 := fun a => by
      have hGd : Det (S l) ((A l).indicator (N l a)) := fun w w' hw => by
        by_cases h : w ∈ A l
        · rw [Set.indicator_of_mem h, Set.indicator_of_mem ((hAd l hl w w' hw).1 h), hNd l hl a w w' hw]
        · rw [Set.indicator_of_notMem h, Set.indicator_of_notMem (fun h' => h ((hAd l hl w w' hw).2 h'))]
      have := horth l hl a _ hGd ((hNm l hl a).indicator (hAm l hl)) ((hN2 l hl a).indicator (hAm l hl))
      rw [← integral_indicator (hAm l hl), ← this]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      by_cases h : w ∈ A l <;> simp [h, mul_comm]
    have hsplit : ∫ w in A l, (Q l w + 2 * ∑ a, N l a w * (N L a w - N l a w)) ∂μ = ∫ w in A l, Q l w ∂μ := by
      rw [integral_add (hQi l hl).integrableOn
        ((integrable_finsetSum _ fun a _ => hI3 a).integrableOn.const_mul 2), integral_const_mul,
        integral_finsetSum _ fun a _ => (hI3 a).integrableOn]
      simp [hG0]
    calc t * μ.real (A l) = ∫ w in A l, t ∂μ := by rw [setIntegral_const, smul_eq_mul, mul_comm]
      _ ≤ ∫ w in A l, Q l w ∂μ :=
          setIntegral_mono_on (integrableOn_const (by simp [μ])) (hQi l hl).integrableOn (hAm l hl)
            fun w hw => hw.1
      _ = ∫ w in A l, (Q l w + 2 * ∑ a, N l a w * (N L a w - N l a w)) ∂μ := hsplit.symm
      _ ≤ ∫ w in A l, Q L w ∂μ := by
          refine setIntegral_mono_on ((hQi l hl).integrableOn.add
            ((integrable_finsetSum _ fun a _ => hI3 a).integrableOn.const_mul 2)) (hQi L le_rfl).integrableOn
            (hAm l hl) fun w _ => ?_
          simp only [hQ, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_le_sum fun a _ => by nlinarith [sq_nonneg (N L a w - N l a w)]
  have hcover : {w | ∃ l ≤ L, t ≤ Q l w} ⊆ ⋃ l ∈ Finset.range (L + 1), A l := fun w ⟨l, hl, hw⟩ => by
    have hex : ∃ m, t ≤ Q m w := ⟨l, hw⟩
    have hm := Nat.find_spec hex
    refine Set.mem_biUnion (x := Nat.find hex) (Finset.mem_range.2 ?_) ⟨hm, fun j hj => ?_⟩
    · exact Nat.lt_succ_of_le ((Nat.find_min' hex hw).trans hl)
    · exact not_le.1 (Nat.find_min hex hj)
  have hpd : (↑(Finset.range (L + 1)) : Set ℕ).PairwiseDisjoint A := fun l _ l' _ hll' => by
    rcases lt_or_gt_of_ne hll' with h | h
    · exact hdisj l l' h
    · exact (hdisj l' l h).symm
  have hAm' : ∀ l ∈ Finset.range (L + 1), MeasurableSet (A l) := fun l hl =>
    hAm l (Nat.lt_succ_iff.1 (Finset.mem_range.1 hl))
  have hQ0 : ∀ w, 0 ≤ Q L w := fun w => Finset.sum_nonneg fun a _ => sq_nonneg _
  have hsum : ∑ l ∈ Finset.range (L + 1), (∫ w in A l, Q L w ∂μ) ≤ ∫ w, Q L w ∂μ := by
    rw [← integral_biUnion_finset (Finset.range (L + 1)) hAm' hpd fun l _ => (hQi L le_rfl).integrableOn]
    exact setIntegral_le_integral (hQi L le_rfl) (Filter.Eventually.of_forall hQ0)
  have hreal : t * μ.real (⋃ l ∈ Finset.range (L + 1), A l) ≤ ∫ w, Q L w ∂μ := by
    rw [measureReal_biUnion_finset hpd hAm', Finset.mul_sum]
    exact (Finset.sum_le_sum fun l hl => key l (Nat.lt_succ_iff.1 (Finset.mem_range.1 hl))).trans hsum
  calc μ {w | ∃ l ≤ L, t ≤ Q l w} ≤ μ (⋃ l ∈ Finset.range (L + 1), A l) := measure_mono hcover
    _ = ENNReal.ofReal (μ.real (⋃ l ∈ Finset.range (L + 1), A l)) := (ofReal_measureReal (measure_ne_top _ _)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal (by rw [le_div_iff₀ ht]; linarith)

end KolmogorovVec

section InitLimit

open Programs (Idx matsLaw)

variable {L n : ℕ} {c Y : ℝ} {u : Fin n → ℝ} {y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ}

/-- The displacement x_l − u of the stream from the embedding. -/
def disp (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) (l : ℕ) (i : Fin n)
    (Ws : Idx (2 * L) n → ℝ) : ℝ :=
  gstream c u y Ws l i - u i

section Data

variable (hy : Causal Y y) (hn : 0 < n)
include hy hn

omit hn in
lemma disp_meas (l : ℕ) (i : Fin n) : Measurable (disp c u y l i) :=
  ((measurable_pi_apply i).comp (gs_meas hy l)).sub_const _

omit hn in
lemma disp_det {l : ℕ} (hl : l ≤ L) (i : Fin n) : Det (past L n l) (disp c u y l i) := fun w w' hw => by
  simp only [disp, gs_det hy l hl w w' hw]

lemma disp_memLp {l : ℕ} (hl : l ≤ L) (i : Fin n) : MemLp (disp c u y l i) 2 (Programs.stdG (Idx (2 * L) n)) :=
  (gs_memLp hy hn l hl i).sub (memLp_const _)

/-- E[c (B_k y_k/√n)_i G] = 0 for every L²-function G of the past of block k. -/
lemma bvec_orth {k : ℕ} (hk : k < L) (i : Fin n) {G : (Idx (2 * L) n → ℝ) → ℝ} (hGd : Det (past L n k) G)
    (hGm : Measurable G) (hG : MemLp G 2 (Programs.stdG (Idx (2 * L) n))) :
    ∫ Ws, bvec c u y Ws k i * G Ws ∂Programs.stdG (Idx (2 * L) n) = 0 := by
  have := block_orth (S := past L n k) (q := fun j => bq L n k hk i j)
    (h := fun j Ws => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) (fun j => bq_notMem hk i j)
    (fun j => row_det hy hn hk.le j) (fun j => row_meas hy hn k j) (fun j => row_memLp hy hn k j) hGd hGm hG
  simpa only [← bvec_eq_block hk] using this

lemma disp_orth {l : ℕ} (hl : l ≤ L) (i : Fin n) {G : (Idx (2 * L) n → ℝ) → ℝ} (hGd : Det (past L n l) G)
    (hGm : Measurable G) (hG : MemLp G 2 (Programs.stdG (Idx (2 * L) n))) :
    ∫ Ws, (disp c u y L i Ws - disp c u y l i Ws) * G Ws ∂Programs.stdG (Idx (2 * L) n) = 0 := by
  have e : ∀ Ws, disp c u y L i Ws - disp c u y l i Ws = ∑ k ∈ Finset.Ico l L, c * bvec c u y Ws k i := by
    intro Ws
    have h : ∀ m, gstream c u y Ws m i = u i + ∑ k ∈ Finset.range m, c * bvec c u y Ws k i := fun m => by
      induction m with
      | zero => simp [gstream]
      | succ m ih => rw [gstream_succ, ih, Finset.sum_range_succ]; ring
    simp only [disp, h]
    rw [Finset.sum_Ico_eq_sub _ hl]
    ring
  simp_rw [e, Finset.sum_mul]
  rw [integral_finsetSum]
  · refine Finset.sum_eq_zero fun k hk => ?_
    have hk' := Finset.mem_Ico.1 hk
    simp_rw [mul_assoc]
    rw [integral_const_mul, bvec_orth hy hn hk'.2 i (hGd.mono (past_mono hk'.1)) hGm hG, mul_zero]
  · intro k hk
    exact (((bvec_memLp hy hn (Finset.mem_Ico.1 hk).2 i).const_mul c).integrable_mul hG)

/-- E Σ_i (x_l − u)_i² ≤ l c² n Y. -/
lemma integral_disp_sq_le : ∀ l ≤ L,
    ∫ Ws, ∑ i, disp c u y l i Ws ^ 2 ∂Programs.stdG (Idx (2 * L) n) ≤ l * (c ^ 2 * (n * Y)) := by
  intro l
  induction l with
  | zero => intro _; simp [disp, gstream]
  | succ l ih =>
    intro hl
    have hl' : l < L := by omega
    have hD := fun i => disp_memLp hy hn (c := c) (u := u) hl'.le i
    have hB := fun i => bvec_memLp hy hn (c := c) (u := u) hl' i
    have e : ∀ Ws, ∑ i, disp c u y (l + 1) i Ws ^ 2 = ∑ i, disp c u y l i Ws ^ 2
        + ∑ i, 2 * c * (bvec c u y Ws l i * disp c u y l i Ws) + ∑ i, c ^ 2 * bvec c u y Ws l i ^ 2 := fun Ws => by
      simp only [disp, gstream_succ, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp_rw [e]
    have i1 : Integrable (fun Ws => ∑ i, disp c u y l i Ws ^ 2) (Programs.stdG (Idx (2 * L) n)) :=
      integrable_finsetSum _ fun i _ => (hD i).integrable_sq
    have i2 : ∀ i, Integrable (fun Ws => 2 * c * (bvec c u y Ws l i * disp c u y l i Ws))
        (Programs.stdG (Idx (2 * L) n)) := fun i => ((hB i).integrable_mul (hD i)).const_mul _
    have i3 : ∀ i, Integrable (fun Ws => c ^ 2 * bvec c u y Ws l i ^ 2) (Programs.stdG (Idx (2 * L) n)) :=
      fun i => (hB i).integrable_sq.const_mul _
    have i12 : Integrable (fun Ws => ∑ i, disp c u y l i Ws ^ 2
        + ∑ i, 2 * c * (bvec c u y Ws l i * disp c u y l i Ws)) (Programs.stdG (Idx (2 * L) n)) :=
      i1.add (integrable_finsetSum _ fun i _ => i2 i)
    rw [integral_add i12 (integrable_finsetSum _ fun i _ => i3 i),
      integral_add i1 (integrable_finsetSum _ fun i _ => i2 i), integral_finsetSum _ fun i _ => i2 i,
      integral_finsetSum _ fun i _ => i3 i]
    have h0 : ∀ i, ∫ Ws, 2 * c * (bvec c u y Ws l i * disp c u y l i Ws) ∂Programs.stdG (Idx (2 * L) n) = 0 :=
      fun i => by
        rw [integral_const_mul, bvec_orth hy hn hl' i (disp_det hy hl'.le i) (disp_meas hy l i) (hD i),
          mul_zero]
    have h3 : ∑ i, ∫ Ws, c ^ 2 * bvec c u y Ws l i ^ 2 ∂Programs.stdG (Idx (2 * L) n) ≤ c ^ 2 * (n * Y) := by
      simp_rw [integral_const_mul, integral_bvec_sq hy hn hl', ← Finset.mul_sum]
      refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg c)
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_left (ms_yk_le hy hn l) (Nat.cast_nonneg n)
    simp only [h0, Finset.sum_const_zero, add_zero]
    push_cast
    nlinarith [ih hl'.le]

end Data

/-- **The init stream converges to the embedding as L → ∞ at c² L → 0** (vector Kolmogorov): for causal blocks of mean
    square ≤ Y, P(∃ l ≤ L, ms(x_l − u) ≥ t) ≤ c² L Y / t, uniform in n. -/
theorem stream_init_limit {L n : ℕ} (hn : 0 < n) {c Y t : ℝ} (ht : 0 < t) (u : Fin n → ℝ)
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hym : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2))
    (hyc : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, ((p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)) → Ws p = Ws' p) →
      y k Ws x = y k Ws' x)
    (hyb : ∀ k Ws x, Programs.Stab.ms (y k Ws x) ≤ Y) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, t ≤ Programs.Stab.ms (fun i => gstream c u y Ws l i - u i)}
      ≤ ENNReal.ofReal (c ^ 2 * L * Y / t) := by
  have hy : Causal Y y := ⟨hym, hyc, hyb⟩
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hK := kolmogorov_orth_vec (past L n) (fun l i => disp c u y l i) L (fun j l hjl _ => past_mono hjl)
    (fun l _ i => disp_meas hy l i) (fun l hl i => disp_det hy hl i) (fun l hl i => disp_memLp hy hn hl i)
    (fun l hl i G hGd hGm hG => disp_orth hy hn hl i hGd hGm hG) (mul_pos hn' ht)
  refine (measure_mono ?_).trans (hK.trans (ENNReal.ofReal_le_ofReal ?_))
  · rintro Ws ⟨l, hl, hlt⟩
    refine ⟨l, hl, ?_⟩
    unfold Programs.Stab.ms at hlt
    rw [le_div_iff₀ hn'] at hlt
    simpa [disp, mul_comm] using hlt
  · have hI := integral_disp_sq_le hy hn L le_rfl (c := c) (u := u)
    rw [div_le_div_iff₀ (mul_pos hn' ht) ht]
    calc _ ≤ (L * (c ^ 2 * (n * Y))) * t := mul_le_mul_of_nonneg_right hI ht.le
      _ = _ := by ring

/-- **α = 1 init limit of the executed network** (engine: the α = 1 `prop` entry L^-1/2 of `depth_ray_sgd_exponents`,
    the init-weight channel vanishing in the depth limit): at c = c₀/L, P(∃ l ≤ L, ms(x_l⁰ − u) ≥ t) ≤ c₀² A²γ²/(L t)
    for every n, so x_l⁰ → u uniformly in l on every ray with L → ∞. -/
theorem netX_init_limit_ray {L n : ℕ} (hn : 0 < n) {act : ℝ → ℝ} {A ε γ c₀ t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t)
    (hA : 0 ≤ A) (h0 : act 0 = 0) (hlip : ∀ x y, |act x - act y| ≤ A * |x - y|) (hm : Measurable act)
    (hL : 0 < L) (u : Fin n → ℝ) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, t ≤ Programs.Stab.ms
        (fun i => Programs.PreNorm.netX act ε γ (c₀ / L) (wOf Ws) u l i - u i)}
      ≤ ENNReal.ofReal (c₀ ^ 2 * (A ^ 2 * γ ^ 2) / (L * t)) := by
  have hb : Programs.ResNet.Bounds act (fun _ => 0) (fun _ => 0) A 0 0 :=
    ⟨hA, le_rfl, le_rfl, h0, hlip, fun _ => by simp, fun _ => by simp⟩
  simp only [netX_eq_gstream]
  refine (stream_init_limit (Y := A ^ 2 * γ ^ 2) hn ht u _ (fun k => ?_) (fun _ _ _ _ _ => rfl)
    (fun k Ws x => ?_)).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  · refine measurable_pi_iff.2 fun j => hm.comp ?_
    exact (nz_meas ε γ j).comp measurable_snd
  · have h1 := Programs.PreNorm.nrm_branch_le0 (γ := γ) (dact := fun _ => 0) (dl := fun _ => 0)
      (Bd := 0) (Bl := 0) hε hb x
    rw [← Programs.ResNet.nrm_sq]
    calc _ ≤ (A * |γ|) ^ 2 := by gcongr; exact Programs.ResNet.nrm_nonneg _
      _ = A ^ 2 * γ ^ 2 := by rw [mul_pow, sq_abs]
  · have hL' : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
    field_simp

end InitLimit

section Flip

/-! ### Leave-two-out by sign flips

The one-step noise sums Σ_l N_l are not martingales (N_l's coefficients see later blocks through the backward pass).
If each N_l is within d (in L²) of an approximant P_lm that is odd under the flip σ_l of block l, with P_ml invariant
under σ_l, the cross terms are E⟨N_l, N_m⟩ ≤ 2ad (`flip_sum_ms`). -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ}

open Programs.Stab (ms)

/-- ⟨x, y⟩_n = (1/n) Σ_i x_i y_i, so ms x = ⟨x, x⟩_n. -/
def ipn (x y : Fin n → ℝ) : ℝ := (∑ i, x i * y i) / n

/-- Every coordinate is in L². -/
def L2v (μ : Measure Ω) (X : Ω → Fin n → ℝ) : Prop := ∀ i, MemLp (fun ω => X ω i) 2 μ

lemma L2v.ipn_integrable {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) :
    Integrable (fun ω => ipn (X ω) (Y ω)) μ :=
  (integrable_finsetSum _ fun i _ => (hX i).integrable_mul (hY i)).div_const _

lemma L2v.ms_integrable {X : Ω → Fin n → ℝ} (hX : L2v μ X) : Integrable (fun ω => ms (X ω)) μ :=
  (integrable_finsetSum _ fun i _ => (hX i).integrable_sq).div_const _

lemma L2v.sub {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) : L2v μ (fun ω => X ω - Y ω) :=
  fun i => (hX i).sub (hY i)

lemma ms_eq_ipn (x : Fin n → ℝ) : ms x = ipn x x := by
  simp [Programs.Stab.ms, ipn, sq]

lemma ms_add_smul (x y : Fin n → ℝ) (t : ℝ) :
    ms (fun i => x i + t * y i) = ms x + 2 * t * ipn x y + t ^ 2 * ms y := by
  simp only [Programs.Stab.ms, ipn]
  have e : ∑ i, (x i + t * y i) ^ 2 = ∑ i, x i ^ 2 + 2 * t * ∑ i, x i * y i + t ^ 2 * ∑ i, y i ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  ring

/-- Cauchy–Schwarz in L²(μ; ℝⁿ): E⟨X, Y⟩_n ≤ a d when E ms X ≤ a² and E ms Y ≤ d². -/
lemma integral_ipn_le {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) {a d : ℝ} (ha : 0 ≤ a) (hd : 0 ≤ d)
    (hXa : ∫ ω, ms (X ω) ∂μ ≤ a ^ 2) (hYd : ∫ ω, ms (Y ω) ∂μ ≤ d ^ 2) :
    ∫ ω, ipn (X ω) (Y ω) ∂μ ≤ a * d := by
  set p := ∫ ω, ms (X ω) ∂μ
  set q := ∫ ω, ipn (X ω) (Y ω) ∂μ
  set r := ∫ ω, ms (Y ω) ∂μ
  have hp : 0 ≤ p := integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
  have hr : 0 ≤ r := integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
  have hquad : ∀ t : ℝ, 0 ≤ r * (t * t) + (2 * q) * t + p := fun t => by
    have h0 : 0 ≤ ∫ ω, ms (fun i => X ω i + t * Y ω i) ∂μ :=
      integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
    simp_rw [ms_add_smul] at h0
    have i1 : Integrable (fun ω => ms (X ω) + 2 * t * ipn (X ω) (Y ω)) μ :=
      hX.ms_integrable.add ((hX.ipn_integrable hY).const_mul (2 * t))
    rw [integral_add i1 (hY.ms_integrable.const_mul _), integral_add hX.ms_integrable
      ((hX.ipn_integrable hY).const_mul _), integral_const_mul, integral_const_mul] at h0
    nlinarith
  have hdis := discrim_le_zero hquad
  unfold discrim at hdis
  have hpr : p * r ≤ a ^ 2 * d ^ 2 := mul_le_mul hXa hYd hr (sq_nonneg a)
  by_contra h
  push Not at h
  nlinarith [mul_nonneg ha hd]

/-- A flip-odd inner product integrates to 0. -/
lemma integral_ipn_flip {σ : Ω → Ω} (hσ : MeasurePreserving σ μ μ) {X Y : Ω → Fin n → ℝ} (hX : L2v μ X)
    (hY : L2v μ Y) (h : ∀ ω, ipn (X (σ ω)) (Y (σ ω)) = -ipn (X ω) (Y ω)) :
    ∫ ω, ipn (X ω) (Y ω) ∂μ = 0 := by
  have h1 : ∫ ω, ipn (X ω) (Y ω) ∂μ = ∫ ω, ipn (X (σ ω)) (Y (σ ω)) ∂μ := by
    conv_lhs => rw [← hσ.map_eq]
    refine integral_map hσ.measurable.aemeasurable ?_
    rw [hσ.map_eq]
    exact (hX.ipn_integrable hY).aestronglyMeasurable
  simp_rw [h, integral_neg] at h1
  linarith

lemma ms_sum (j : ℕ) (v : ℕ → Fin n → ℝ) :
    ms (∑ l ∈ range j, v l) = ∑ l ∈ range j, ∑ m ∈ range j, ipn (v l) (v m) := by
  simp only [Programs.Stab.ms, ipn, Finset.sum_apply, sq, Finset.sum_mul_sum, ← Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_comm

/-- **Leave-two-out second moment.** If E ms N_l ≤ a², and for l ≠ m an approximant P_lm with E ms P_lm ≤ a²,
    E ms(N_l − P_lm) ≤ d², P_lm odd under the measure-preserving flip σ_l and P_ml invariant under it, then
    E ms(Σ_{l<j} N_l) ≤ j a² + 2 j² a d. At α = 1 the noises have a = O(c) and d = O(c²), so the bound is O(1/L). -/
theorem flip_sum_ms (σ : ℕ → Ω → Ω) (hσ : ∀ l, MeasurePreserving (σ l) μ μ) (N : ℕ → Ω → Fin n → ℝ)
    (P : ℕ → ℕ → Ω → Fin n → ℝ) (hN : ∀ l, L2v μ (N l)) (hP : ∀ l m, L2v μ (P l m))
    (hodd : ∀ l m, l ≠ m → ∀ ω, P l m (σ l ω) = -P l m ω) (hinv : ∀ l m, l ≠ m → ∀ ω, P m l (σ l ω) = P m l ω)
    {a d : ℝ} (ha : 0 ≤ a) (hd : 0 ≤ d) (hNa : ∀ l, ∫ ω, ms (N l ω) ∂μ ≤ a ^ 2)
    (hPa : ∀ l m, l ≠ m → ∫ ω, ms (P l m ω) ∂μ ≤ a ^ 2)
    (hD : ∀ l m, l ≠ m → ∫ ω, ms (N l ω - P l m ω) ∂μ ≤ d ^ 2) (j : ℕ) :
    ∫ ω, ms (∑ l ∈ range j, N l ω) ∂μ ≤ j * a ^ 2 + 2 * j ^ 2 * (a * d) := by
  simp_rw [ms_sum]
  rw [integral_finsetSum _ fun l _ => integrable_finsetSum _ fun m _ => (hN l).ipn_integrable (hN m)]
  have hterm : ∀ l m, ∫ ω, ipn (N l ω) (N m ω) ∂μ ≤ (if l = m then a ^ 2 else 0) + 2 * (a * d) := by
    intro l m
    by_cases hlm : l = m
    · subst hlm
      simp only [↓reduceIte]
      simp_rw [← ms_eq_ipn]
      nlinarith [hNa l, mul_nonneg ha hd]
    · simp only [hlm, ↓reduceIte, zero_add]
      have hDl := (hN l).sub (hP l m)
      have hDm := (hN m).sub (hP m l)
      have e : ∀ ω, ipn (N l ω) (N m ω) = ipn (P l m ω) (P m l ω) + ipn (P l m ω) (N m ω - P m l ω)
          + ipn (N l ω - P l m ω) (N m ω) := fun ω => by
        simp only [ipn, Pi.sub_apply, ← add_div, ← Finset.sum_add_distrib]
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring
      simp_rw [e]
      have i1 : Integrable (fun ω => ipn (P l m ω) (P m l ω) + ipn (P l m ω) (N m ω - P m l ω)) μ :=
        ((hP l m).ipn_integrable (hP m l)).add ((hP l m).ipn_integrable hDm)
      rw [integral_add i1 (hDl.ipn_integrable (hN m)), integral_add ((hP l m).ipn_integrable (hP m l))
        ((hP l m).ipn_integrable hDm)]
      have h0 : ∫ ω, ipn (P l m ω) (P m l ω) ∂μ = 0 := integral_ipn_flip (hσ l) (hP l m) (hP m l) fun ω => by
        rw [hodd l m hlm, hinv l m hlm]
        simp [ipn, neg_div, Finset.sum_neg_distrib]
      have h1 := integral_ipn_le (hP l m) hDm ha hd (hPa l m hlm) (hD m l (Ne.symm hlm))
      have h2 := integral_ipn_le hDl (hN m) hd ha (hD l m hlm) (hNa m)
      linarith
  calc ∑ l ∈ range j, ∫ ω, ∑ m ∈ range j, ipn (N l ω) (N m ω) ∂μ
      = ∑ l ∈ range j, ∑ m ∈ range j, ∫ ω, ipn (N l ω) (N m ω) ∂μ :=
        Finset.sum_congr rfl fun l _ =>
          integral_finsetSum _ fun m _ => (hN l).ipn_integrable (hN m)
    _ ≤ ∑ l ∈ range j, ∑ m ∈ range j, ((if l = m then a ^ 2 else 0) + 2 * (a * d)) :=
        Finset.sum_le_sum fun l _ => Finset.sum_le_sum fun m _ => hterm l m
    _ = j * a ^ 2 + 2 * j ^ 2 * (a * d) := by
        simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_range, Finset.sum_const,
          Finset.card_range, nsmul_eq_mul]
        rw [Finset.sum_ite_of_true fun x hx => Finset.mem_range.1 hx]
        simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

end Flip

section BlockFlip

/-! ### Block flips, truncated blocks, and the transposed Hadamard bound -/

open Programs (Idx matsLaw)
open Programs.Stab (ms OpNormLe)

variable {M n : ℕ}

/-- Negate block k. -/
def flipBlk (k : ℕ) (Ws : Idx M n → ℝ) : Idx M n → ℝ := fun p => if (p.1 : ℕ) = k then -Ws p else Ws p

lemma flipBlk_mp (k : ℕ) : MeasurePreserving (flipBlk (M := M) (n := n) k) (matsLaw M n) (matsLaw M n) := by
  let g : Idx M n → ℝ → ℝ := fun p => if (p.1 : ℕ) = k then (fun x => -x) else id
  have hg : ∀ p, MeasurePreserving (g p) (gaussianReal 0 1) (gaussianReal 0 1) := fun p => by
    by_cases hp : (p.1 : ℕ) = k
    · simp only [g, hp, ↓reduceIte]
      refine ⟨measurable_neg, ?_⟩
      rw [gaussianReal_map_neg, neg_zero]
    · simp only [g, hp, ↓reduceIte]
      exact MeasurePreserving.id _
  have h := measurePreserving_pi (fun _ : Idx M n => gaussianReal 0 1) (fun _ => gaussianReal 0 1) hg
  have e : (fun (a : Idx M n → ℝ) (p : Idx M n) => g p (a p)) = flipBlk k := by
    funext a p
    by_cases hp : (p.1 : ℕ) = k <;> simp [g, flipBlk, hp]
  rw [e] at h
  exact h

lemma wOf_apply' {k : ℕ} (hk : k < M) (Ws : Idx M n → ℝ) (i j : Fin n) : wOf Ws k i j = Ws (⟨k, hk⟩, i, j) := by
  simp [wOf, hk, Programs.blk]

lemma wOf_cont (k : ℕ) (i j : Fin n) : Continuous fun Ws : Idx M n → ℝ => wOf Ws k i j := by
  by_cases hk : k < M
  · simp_rw [wOf_apply' hk]
    fun_prop
  · simp only [wOf, hk, dite_false]
    exact continuous_const

lemma wOf_flip_self (k : ℕ) (Ws : Idx M n → ℝ) : wOf (flipBlk k Ws) k = fun i j => -wOf Ws k i j := by
  funext i j
  by_cases hk : k < M <;> simp [wOf, hk, Programs.blk, flipBlk]

lemma wOf_flip_ne {k k' : ℕ} (h : k' ≠ k) (Ws : Idx M n → ℝ) : wOf (flipBlk k Ws) k' = wOf Ws k' := by
  funext i j
  by_cases hk : k' < M <;> simp [wOf, hk, Programs.blk, flipBlk, h]

lemma opNormLe_neg {A : Fin n → Fin n → ℝ} {C : ℝ} : OpNormLe (fun i j => -A i j) C ↔ OpNormLe A C := by
  have e : ∀ v : Fin n → ℝ, ∑ i, (∑ j, -A i j * v j) ^ 2 = ∑ i, (∑ j, A i j * v j) ^ 2 := fun v =>
    Finset.sum_congr rfl fun i _ => by simp [neg_mul, Finset.sum_neg_distrib]
  simp only [OpNormLe, e]

open Classical in
/-- Block k truncated to its operator-norm event: W_k if ‖W_k/√n‖ ≤ R, else 0. -/
def tblk (R : ℝ) (Ws : Idx M n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R then wOf Ws k else 0

lemma tblk_eq {R : ℝ} {Ws : Idx M n → ℝ} {k : ℕ} (h : OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R) :
    tblk R Ws k = wOf Ws k := by
  simp [tblk, h]

lemma tblk_opNormLe (R : ℝ) (Ws : Idx M n → ℝ) (k : ℕ) :
    OpNormLe (fun i j => tblk R Ws k i j / Real.sqrt n) R := by
  unfold tblk
  split_ifs with h
  · exact h
  · intro v
    simp only [Pi.zero_apply, zero_div, zero_mul, Finset.sum_const_zero]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero]
    positivity

lemma tblk_flip_self (R : ℝ) (k : ℕ) (Ws : Idx M n → ℝ) :
    tblk R (flipBlk k Ws) k = fun i j => -tblk R Ws k i j := by
  have hiff : OpNormLe (fun i j => wOf (flipBlk k Ws) k i j / Real.sqrt n) R
      ↔ OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R := by
    rw [wOf_flip_self]
    simp_rw [neg_div]
    exact opNormLe_neg
  unfold tblk
  by_cases h : OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hiff.2 h)), ite_eq_left_of_eq_true _ _ (eq_true h), wOf_flip_self]
  · rw [ite_eq_right_of_eq_false _ _ (eq_false fun h' => h (hiff.1 h')), ite_eq_right_of_eq_false _ _ (eq_false h)]
    funext i j
    simp

lemma tblk_flip_ne (R : ℝ) {k k' : ℕ} (h : k' ≠ k) (Ws : Idx M n → ℝ) :
    tblk R (flipBlk k Ws) k' = tblk R Ws k' := by
  unfold tblk
  rw [wOf_flip_ne h]

/-- The truncated weights with the blocks in S removed: a function of the blocks outside S only. -/
def tW (R : ℝ) (S : Finset ℕ) (Ws : Idx M n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if k ∈ S then 0 else tblk R Ws k

/-- Removing block l makes the weights invariant under its flip. -/
lemma tW_flip_mem (R : ℝ) {S : Finset ℕ} {l : ℕ} (hl : l ∈ S) (Ws : Idx M n → ℝ) :
    tW R S (flipBlk l Ws) = tW R S Ws := by
  funext k
  unfold tW
  by_cases hk : k ∈ S
  · simp [hk]
  · have hkl : k ≠ l := fun h => hk (h ▸ hl)
    simp [hk, tblk_flip_ne R hkl]

/-- On the event that every block has ‖W_k/√n‖ ≤ R, the truncated weights are the weights. -/
lemma tW_empty_eq {R : ℝ} {Ws : Idx M n → ℝ} (h : ∀ k, OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R) :
    tW R ∅ Ws = wOf Ws := by
  funext k
  simp [tW, tblk_eq (h k)]

lemma measurableSet_opNormLe (R : ℝ) (k : ℕ) :
    MeasurableSet {Ws : Idx M n → ℝ | OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R} := by
  have : {Ws : Idx M n → ℝ | OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R} = ⋂ v : Fin n → ℝ,
      {Ws | ∑ i, (∑ j, wOf Ws k i j / Real.sqrt n * v j) ^ 2 ≤ R ^ 2 * ∑ j, v j ^ 2} := by
    ext Ws
    simp [OpNormLe]
  rw [this]
  refine (isClosed_iInter fun v => isClosed_le ?_ continuous_const).measurableSet
  have := fun i j => wOf_cont (M := M) (n := n) k i j
  fun_prop

lemma tblk_meas (R : ℝ) (k : ℕ) (i j : Fin n) : Measurable fun Ws : Idx M n → ℝ => tblk R Ws k i j := by
  classical
  have e : (fun Ws : Idx M n → ℝ => tblk R Ws k i j) = fun Ws =>
      if Ws ∈ {Ws : Idx M n → ℝ | OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R} then wOf Ws k i j else 0 := by
    funext Ws
    unfold tblk
    split_ifs <;> simp_all
  rw [e]
  exact Measurable.ite (measurableSet_opNormLe R k) (wOf_cont k i j).measurable measurable_const

/-- Row j of the transposed branch gradient of block k against fields Δ, v of the other blocks: a Gaussian block
    combination with E (Δ_j (W_kᵀv)_j/√n)² = E Δ_j² ms v. -/
lemma hadamard_row (hn : 0 < n) {k : ℕ} (hk : k < M) {Δ v : (Idx M n → ℝ) → Fin n → ℝ}
    (hΔd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => Δ Ws j)
    (hvd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => v Ws j)
    (hΔm : ∀ j, Measurable fun Ws => Δ Ws j) (hvm : ∀ j, Measurable fun Ws => v Ws j) {BΔ Bv : ℝ}
    (hΔb : ∀ Ws, ms (Δ Ws) ≤ BΔ) (hvb : ∀ Ws, ms (v Ws) ≤ Bv) (j : Fin n) :
    MemLp (fun Ws => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j) 2 (matsLaw M n) ∧
      ∫ Ws, (Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j) ^ 2 ∂matsLaw M n
        = ∫ Ws, Δ Ws j ^ 2 * ms (v Ws) ∂matsLaw M n := by
  have hs : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  set S : Set (Idx M n) := {p | (p.1 : ℕ) ≠ k}
  set h : Fin n → Fin n → (Idx M n → ℝ) → ℝ := fun j i Ws => Δ Ws j * v Ws i * (1 / Real.sqrt n) with hh
  have hbd : ∀ j i Ws, |h j i Ws| ≤ Real.sqrt (n * BΔ) * Real.sqrt (n * Bv) * |1 / Real.sqrt n| := fun j i Ws => by
    simp only [hh, abs_mul]
    gcongr
    · exact abs_le_of_ms hn (hΔb Ws) j
    · exact abs_le_of_ms hn (hvb Ws) i
  have hm : ∀ j i, Measurable (h j i) := fun j i => ((hΔm j).mul (hvm i)).mul_const _
  have hl : ∀ j i, MemLp (h j i) 2 (Programs.stdG (Idx M n)) := fun j i =>
    MemLp.of_bound (hm j i).aestronglyMeasurable _ (ae_of_all _ fun Ws => by
      simpa [Real.norm_eq_abs] using hbd j i Ws)
  have hd : ∀ j i, Det S (h j i) := fun j i w w' hw => by
    simp only [hh, hΔd j w w' hw, hvd i w w' hw]
  have hq : ∀ j, Function.Injective fun i : Fin n => ((⟨k, hk⟩, i, j) : Idx M n) := fun j a b hab => by
    simpa using hab
  have hS : ∀ j (i : Fin n), ((⟨k, hk⟩, i, j) : Idx M n) ∉ S := fun j i => by simp [S]
  have hrow : ∀ Ws j, Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j
      = ∑ i, Ws (⟨k, hk⟩, i, j) * h j i Ws := fun Ws j => by
    simp only [Ops.linearT_apply, wOf_apply' hk, hh, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  refine ⟨?_, ?_⟩
  · simp_rw [hrow]
    exact block_memLp (hS j) (hd j) (hm j) (hl j)
  · simp_rw [hrow]
    rw [← Programs.stdG_idx, block_sq (hq j) (hS j) (hd j) (hm j) (hl j),
      ← integral_finsetSum _ fun i _ => (hl j i).integrable_sq]
    refine integral_congr_ae (ae_of_all _ fun Ws => ?_)
    have e : ∀ i, h j i Ws ^ 2 = Δ Ws j ^ 2 * v Ws i ^ 2 / n := fun i => by
      simp only [hh, mul_pow, div_pow, one_pow, hs]
      ring
    simp only [e, Programs.Stab.ms, ← Finset.sum_div, ← Finset.mul_sum]
    ring

/-- The transposed branch gradient of block k against fields Δ, v of the other blocks:
    E ms(Δ ⊙ W_kᵀv/√n) = E[ms Δ · ms v] (the coordinates of W_kᵀv/√n have conditional variance ms v). This is the
    estimate that replaces the (false, n-dependent) pathwise bound of the act'(nz x) ⊙ term in the backward pass. -/
theorem hadamard_transpose (hn : 0 < n) {k : ℕ} (hk : k < M) {Δ v : (Idx M n → ℝ) → Fin n → ℝ}
    (hΔd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => Δ Ws j)
    (hvd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => v Ws j)
    (hΔm : ∀ j, Measurable fun Ws => Δ Ws j) (hvm : ∀ j, Measurable fun Ws => v Ws j) {BΔ Bv : ℝ}
    (hΔb : ∀ Ws, ms (Δ Ws) ≤ BΔ) (hvb : ∀ Ws, ms (v Ws) ≤ Bv) :
    ∫ Ws, ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j) ∂matsLaw M n
      = ∫ Ws, ms (Δ Ws) * ms (v Ws) ∂matsLaw M n := by
  have hrow := hadamard_row hn hk hΔd hvd hΔm hvm hΔb hvb
  have hint := fun j => (hrow j).1.integrable_sq
  have e2 : ∀ Ws, ms (Δ Ws) * ms (v Ws) = (∑ j, Δ Ws j ^ 2 * ms (v Ws)) / n := fun Ws => by
    simp only [Programs.Stab.ms, ← Finset.sum_mul]
    ring
  have hvi : Integrable (fun Ws => ms (v Ws)) (matsLaw M n) := by
    refine Integrable.mono' (integrable_const Bv) ?_ (ae_of_all _ fun Ws => ?_)
    · unfold Programs.Stab.ms
      exact (Finset.measurable_sum _ fun i _ => (hvm i).pow_const 2).div_const _ |>.aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (Programs.ResNet.ms_nonneg' _)]
      exact hvb Ws
  have hji : ∀ j, Integrable (fun Ws => Δ Ws j ^ 2 * ms (v Ws)) (matsLaw M n) := fun j => by
    refine hvi.bdd_mul (c := n * BΔ) ((hΔm j).pow_const 2).aestronglyMeasurable (ae_of_all _ fun Ws => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
    have h1 := abs_le_of_ms hn (hΔb Ws) j
    have h2 : 0 ≤ n * BΔ := mul_nonneg (Nat.cast_nonneg n) ((Programs.ResNet.ms_nonneg' _).trans (hΔb Ws))
    calc |Δ Ws j| ^ 2 ≤ Real.sqrt (n * BΔ) ^ 2 := by gcongr
      _ = n * BΔ := Real.sq_sqrt h2
  simp_rw [e2]
  conv_lhs => simp only [Programs.Stab.ms]
  rw [integral_div, integral_finsetSum _ fun j _ => hint j, integral_div, integral_finsetSum _ fun j _ => hji j]
  exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => (hrow j).2)

/-- `hadamard_transpose` for the truncated block (an upper bound: the truncation only removes mass). -/
theorem hadamard_transpose_trunc (hn : 0 < n) {k : ℕ} (hk : k < M) (R : ℝ) {Δ v : (Idx M n → ℝ) → Fin n → ℝ}
    (hΔd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => Δ Ws j)
    (hvd : ∀ j, Det {p : Idx M n | (p.1 : ℕ) ≠ k} fun Ws => v Ws j)
    (hΔm : ∀ j, Measurable fun Ws => Δ Ws j) (hvm : ∀ j, Measurable fun Ws => v Ws j) {BΔ Bv : ℝ}
    (hΔb : ∀ Ws, ms (Δ Ws) ≤ BΔ) (hvb : ∀ Ws, ms (v Ws) ≤ Bv) :
    ∫ Ws, ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (tblk R Ws k) (v Ws) j) ∂matsLaw M n
      ≤ ∫ Ws, ms (Δ Ws) * ms (v Ws) ∂matsLaw M n := by
  rw [← hadamard_transpose hn hk hΔd hvd hΔm hvm hΔb hvb]
  have hle : ∀ Ws, ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (tblk R Ws k) (v Ws) j)
      ≤ ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j) := fun Ws => by
    unfold tblk
    split_ifs
    · exact le_rfl
    · have h0 : ms (fun _ : Fin n => (0 : ℝ)) = 0 := by simp [Programs.Stab.ms]
      simp only [Ops.linearT_apply, Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_mul, h0]
      exact Programs.ResNet.ms_nonneg' _
  have hint : Integrable (fun Ws => ms (fun j => Δ Ws j * Ops.linearT (1 / Real.sqrt n) (wOf Ws k) (v Ws) j))
      (matsLaw M n) := by
    simp only [Programs.Stab.ms]
    exact (integrable_finsetSum _ fun j _ =>
      (hadamard_row hn hk hΔd hvd hΔm hvm hΔb hvb j).1.integrable_sq).div_const _
  refine integral_mono_of_nonneg (ae_of_all _ fun Ws => Programs.ResNet.ms_nonneg' _) hint (ae_of_all _ hle)

end BlockFlip

section VjpLip

/-! ### The norm backward is Lipschitz in the stream point (ε > 0) -/

open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_smul nrm_add_le abs_avg_le)

variable {n : ℕ} {ε : ℝ}

lemma nrm_vjp_sub_le_of (hε : 0 < ε) (γ : ℝ) (g x y : Fin n → ℝ) (hqr : rr ε y ≤ rr ε x) :
    nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i - Ops.rmsnormGainVjp ε (fun _ => γ) g y i)
      ≤ 6 * |γ| / ε * nrm g * nrm (fun i => x i - y i) := by
  have hx0 : 0 < rr ε x := (Real.sqrt_pos.2 hε).trans_le (rr_ge hε x)
  have hy0' : 0 < rr ε y := (Real.sqrt_pos.2 hε).trans_le (rr_ge hε y)
  have e : (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i - Ops.rmsnormGainVjp ε (fun _ => γ) g y i)
      = fun i => (γ * (1 / rr ε x - 1 / rr ε y)) * g i
        + (-(γ * ((∑ j, g j * x j) / n) / rr ε x ^ 3)) * (x i - y i)
        + (-(γ * ((∑ j, g j * x j) / n - (∑ j, g j * y j) / n) / rr ε x ^ 3)) * y i
        + (-(γ * ((∑ j, g j * y j) / n) * (1 / rr ε x ^ 3 - 1 / rr ε y ^ 3))) * y i := by
    funext i
    rw [vjp_apply, vjp_apply]
    field_simp
    ring
  rw [e]
  set r := rr ε x
  set q := rr ε y
  set G := nrm g
  set D := nrm (fun i => x i - y i)
  set a := (∑ j, g j * x j) / n
  set b := (∑ j, g j * y j) / n
  have hs : 0 < Real.sqrt ε := Real.sqrt_pos.2 hε
  have hr : Real.sqrt ε ≤ r := rr_ge hε x
  have hq : Real.sqrt ε ≤ q := rr_ge hε y
  have hq0 : 0 < q := hs.trans_le hq
  have hr0 : 0 < r := hq0.trans_le hqr
  have hrq : ε ≤ r * q := by
    calc ε = Real.sqrt ε * Real.sqrt ε := (Real.mul_self_sqrt hε.le).symm
      _ ≤ r * q := mul_le_mul hr hq hs.le hr0.le
  have hr2 : ε ≤ r ^ 2 := by
    calc ε = Real.sqrt ε * Real.sqrt ε := (Real.mul_self_sqrt hε.le).symm
      _ ≤ r * r := mul_le_mul hr hr hs.le hr0.le
      _ = r ^ 2 := (sq r).symm
  have hG := nrm_nonneg g
  have hD := nrm_nonneg (fun i => x i - y i)
  have hxr : nrm x ≤ r := nrm_le_rr0 hε.le x
  have hyq : nrm y ≤ q := nrm_le_rr0 hε.le y
  have hy0 := nrm_nonneg y
  have hdr : r - q ≤ D := by
    have := abs_rr_sub_le0 hε.le x y
    exact (le_abs_self _).trans this
  have hdq : 0 ≤ r - q := by linarith
  have hab : |a - b| ≤ G * D := by
    have e : a - b = (∑ j, g j * (x j - y j)) / n := by
      simp only [a, b, ← sub_div, ← Finset.sum_sub_distrib, mul_sub]
    rw [e]
    exact abs_avg_le g _
  have hb : |b| ≤ G * nrm y := abs_avg_le g y
  have ha : |a| ≤ G * nrm x := abs_avg_le g x
  have h4 : ∀ v₁ v₂ v₃ v₄ : Fin n → ℝ, nrm (fun i => v₁ i + v₂ i + v₃ i + v₄ i)
      ≤ nrm v₁ + nrm v₂ + nrm v₃ + nrm v₄ := fun v₁ v₂ v₃ v₄ => by
    have h1 := nrm_add_le (fun i => v₁ i + v₂ i + v₃ i) v₄
    have h2 := nrm_add_le (fun i => v₁ i + v₂ i) v₃
    have h3 := nrm_add_le v₁ v₂
    linarith
  refine (h4 (fun i => (γ * (1 / r - 1 / q)) * g i) (fun i => (-(γ * a / r ^ 3)) * (x i - y i))
    (fun i => (-(γ * (a - b) / r ^ 3)) * y i) (fun i => (-(γ * b * (1 / r ^ 3 - 1 / q ^ 3))) * y i)).trans ?_
  rw [nrm_smul, nrm_smul, nrm_smul, nrm_smul]
  -- T1: |γ| |1/r - 1/q| G ≤ |γ| G D/ε
  have t1 : |γ * (1 / r - 1 / q)| * G ≤ |γ| * G * D / ε := by
    have e1 : |1 / r - 1 / q| = (r - q) / (r * q) := by
      rw [show 1 / r - 1 / q = -((r - q) / (r * q)) by field_simp; ring, abs_neg,
        abs_of_nonneg (div_nonneg hdq (by positivity))]
    rw [abs_mul, e1]
    have : (r - q) / (r * q) ≤ D / ε := by
      rw [div_le_div_iff₀ (by positivity) hε]
      exact mul_le_mul hdr hrq hε.le hD
    calc |γ| * ((r - q) / (r * q)) * G ≤ |γ| * (D / ε) * G := by gcongr
      _ = |γ| * G * D / ε := by ring
  -- T2: |γ a / r³| D ≤ |γ| G D/ε
  have t2 : |-(γ * a / r ^ 3)| * D ≤ |γ| * G * D / ε := by
    rw [abs_neg, abs_div, abs_mul, abs_of_pos (by positivity : 0 < r ^ 3)]
    have : |a| / r ^ 3 ≤ G / ε := by
      rw [div_le_div_iff₀ (by positivity) hε]
      calc |a| * ε ≤ (G * r) * r ^ 2 :=
            mul_le_mul (ha.trans (mul_le_mul_of_nonneg_left hxr hG)) hr2 hε.le (by positivity)
        _ = G * r ^ 3 := by ring
    calc |γ| * |a| / r ^ 3 * D = |γ| * (|a| / r ^ 3) * D := by ring
      _ ≤ |γ| * (G / ε) * D := by gcongr
      _ = |γ| * G * D / ε := by ring
  -- T3: |γ (a − b)/r³| nrm y ≤ |γ| G D/ε
  have t3 : |-(γ * (a - b) / r ^ 3)| * nrm y ≤ |γ| * G * D / ε := by
    rw [abs_neg, abs_div, abs_mul, abs_of_pos (by positivity : 0 < r ^ 3)]
    have : |a - b| * nrm y / r ^ 3 ≤ G * D / ε := by
      rw [div_le_div_iff₀ (by positivity) hε]
      have h1 : |a - b| * nrm y ≤ G * D * r := mul_le_mul hab (hyq.trans hqr) hy0 (by positivity)
      calc |a - b| * nrm y * ε ≤ (G * D * r) * r ^ 2 := mul_le_mul h1 hr2 hε.le (by positivity)
        _ = G * D * r ^ 3 := by ring
    calc |γ| * |a - b| / r ^ 3 * nrm y = |γ| * (|a - b| * nrm y / r ^ 3) := by ring
      _ ≤ |γ| * (G * D / ε) := by gcongr
      _ = |γ| * G * D / ε := by ring
  -- T4: |γ b (1/r³ − 1/q³)| nrm y ≤ 3 |γ| G D/ε
  have t4 : |-(γ * b * (1 / r ^ 3 - 1 / q ^ 3))| * nrm y ≤ 3 * (|γ| * G * D / ε) := by
    have e4 : |1 / r ^ 3 - 1 / q ^ 3| = (r - q) * (r ^ 2 + r * q + q ^ 2) / (r ^ 3 * q ^ 3) := by
      rw [show 1 / r ^ 3 - 1 / q ^ 3 = -((r - q) * (r ^ 2 + r * q + q ^ 2) / (r ^ 3 * q ^ 3)) by field_simp; ring,
        abs_neg, abs_of_nonneg (div_nonneg (mul_nonneg hdq (by positivity)) (by positivity))]
    rw [abs_neg, abs_mul, abs_mul, e4]
    have hby : |b| * nrm y ≤ G * q ^ 2 := by
      calc |b| * nrm y ≤ (G * q) * q :=
            mul_le_mul (hb.trans (mul_le_mul_of_nonneg_left hyq hG)) hyq hy0 (by positivity)
        _ = G * q ^ 2 := by ring
    have hsum : r ^ 2 + r * q + q ^ 2 ≤ 3 * r ^ 2 := by
      have h1 : r * q ≤ r * r := mul_le_mul_of_nonneg_left hqr hr0.le
      have h2 : q * q ≤ r * r := mul_le_mul hqr hqr hq0.le hr0.le
      linarith [sq r, sq q]
    have : |b| * nrm y * ((r - q) * (r ^ 2 + r * q + q ^ 2) / (r ^ 3 * q ^ 3)) ≤ 3 * (G * D / ε) := by
      rw [mul_div_assoc', div_le_iff₀ (by positivity)]
      have h1 : |b| * nrm y * ((r - q) * (r ^ 2 + r * q + q ^ 2)) ≤ G * q ^ 2 * (D * (3 * r ^ 2)) :=
        mul_le_mul hby (mul_le_mul hdr hsum (by positivity) hD) (by positivity) (by positivity)
      have h2 : G * q ^ 2 * (D * (3 * r ^ 2)) = 3 * (G * D) * (r * q) * (r * q) := by ring
      have h3 : 3 * (G * D) * (r * q) * (r * q) * ε ≤ 3 * (G * D) * (r * q) * (r * q) * (r * q) := by
        have : 0 ≤ 3 * (G * D) * (r * q) * (r * q) := by positivity
        exact mul_le_mul_of_nonneg_left hrq this
      have h5 : 3 * (G * D / ε) * (r ^ 3 * q ^ 3) = 3 * (G * D) * (r * q) * (r * q) * (r * q) / ε := by ring
      rw [h5, le_div_iff₀ hε]
      calc |b| * nrm y * ((r - q) * (r ^ 2 + r * q + q ^ 2)) * ε ≤ G * q ^ 2 * (D * (3 * r ^ 2)) * ε :=
            mul_le_mul_of_nonneg_right h1 hε.le
        _ = 3 * (G * D) * (r * q) * (r * q) * ε := by rw [h2]
        _ ≤ _ := h3
    calc |γ| * |b| * ((r - q) * (r ^ 2 + r * q + q ^ 2) / (r ^ 3 * q ^ 3)) * nrm y
        = |γ| * (|b| * nrm y * ((r - q) * (r ^ 2 + r * q + q ^ 2) / (r ^ 3 * q ^ 3))) := by ring
      _ ≤ |γ| * (3 * (G * D / ε)) := by gcongr
      _ = 3 * (|γ| * G * D / ε) := by ring
  calc _ ≤ |γ| * G * D / ε + (|γ| * G * D / ε + (|γ| * G * D / ε + 3 * (|γ| * G * D / ε))) := by
        linarith
    _ = 6 * |γ| / ε * G * D := by ring

/-- The executed norm backward map is (6|γ|/ε) nrm g-Lipschitz in its stream point, uniformly in n: the deterministic
    ingredient of the backward leave-one-out bound (the secant of the norm VJP between x_k and a perturbed x_k). -/
theorem nrm_vjp_sub_le (hε : 0 < ε) (γ : ℝ) (g x y : Fin n → ℝ) :
    nrm (fun i => Ops.rmsnormGainVjp ε (fun _ => γ) g x i - Ops.rmsnormGainVjp ε (fun _ => γ) g y i)
      ≤ 6 * |γ| / ε * nrm g * nrm (fun i => x i - y i) := by
  rcases le_total (rr ε y) (rr ε x) with h | h
  · exact nrm_vjp_sub_le_of hε γ g x y h
  · have := nrm_vjp_sub_le_of hε γ g y x h
    rw [nrm_sub_comm, nrm_sub_comm y x] at this
    exact this

end VjpLip

section ZeroBranch

/-! ### The zero-init-branch network after one step: an exact scalar Euler recursion -/

open Programs.PreNorm

variable (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) {n : ℕ}

lemma netX_zero (u : Fin n → ℝ) (l : ℕ) : netX act ε γ c (fun _ _ _ => 0) u l = u := by
  induction l with
  | zero => rfl
  | succ l ih =>
    funext i
    simp [netX, blockMap, ih, Ops.residualAdd, Ops.linear_apply]

lemma netDk_zero (u v : Fin n → ℝ) (k : ℕ) :
    netDk act dact dl ε γ c L (fun _ _ _ => 0) u v k = fun i => dl (ipn v u) * v i := by
  have hf : netOut act ε γ c L (fun _ _ _ => 0) u v = ipn v u := by
    rw [netOut_eq, netX_zero]
    rfl
  induction k with
  | zero => funext i; simp [netDk, hf]
  | succ k ih =>
    funext i
    have hb : ∀ x δ : Fin n → ℝ, branchGrad dact ε γ c (fun _ _ => 0) x δ = fun _ => 0 := fun x δ => by
      funext j
      simp [branchGrad]
    simp only [netDk, ih, hb]
    rw [vjp_apply]
    simp

/-- κ_n(β) = ⟨act(nz u), act(nz((1 − ω)u + βv))⟩_n. -/
def kap (u v : Fin n → ℝ) (β : ℝ) : ℝ :=
  ipn (fun j => act (nz ε γ u j)) (fun j => act (nz ε γ (fun i => (1 - ω) * u i + β * v i) j))

/-- The coefficient β_l of v in the zero-init-branch stream after one step:
    β₀ = −η_u ℓ'(⟨v, u⟩_n), β_(l+1) = β_l − c² η_W ℓ'(⟨v, u⟩_n) κ_n(β_l). -/
def zbeta (u v : Fin n → ℝ) : ℕ → ℝ
  | 0 => -(ηu * dl (ipn v u))
  | l + 1 => zbeta u v l - c ^ 2 * ηW * dl (ipn v u) * kap act ε γ ω u v (zbeta u v l)

/-- **The zero-init-branch network after one SGD step is an Euler scheme** (the depth-limit object of the engine's
    α = 1 `valsSGD`, once the init channel is removed by (d1)): with every W_l⁰ = 0, x̃¹_l = (1 − ω)u + β_l v exactly,
    β_l the scalar recursion `zbeta`; at c = c₀/L, η_W = η₀L its step is (c₀² η₀/L) ℓ'(f̃⁰) κ_n(β), the Euler step of
    β' = −c₀²η₀ ℓ'(f̃⁰) κ_n(β) on τ ∈ [0, 1]. -/
theorem zero_branch_one_step (hn : 0 < n) (u v : Fin n → ℝ) (l : ℕ) :
    xRun act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1 l
      = fun i => (1 - ω) * u i + zbeta act dl ε γ c ηu ηW ω u v l * v i := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs0 : Real.sqrt n ≠ 0 := by positivity
  set st : State n := (u, fun _ _ _ => 0, v)
  have hrun : run act dact dl ε γ c L ηu ηW ηv ω st 1 = stepWD act dact dl ε γ c L ηu ηW ηv ω st := rfl
  have hW : ∀ k i j, (stepWD act dact dl ε γ c L ηu ηW ηv ω st).2.1 k i j
      = -(ηW * c * dl (ipn v u) * v i * act (nz ε γ u j) / Real.sqrt n) := fun k i j => by
    simp only [stepWD, netStep, gradW, st, netDk_zero, netX_zero]
    field_simp
    ring
  induction l with
  | zero =>
    funext i
    simp only [xRun, hrun, netX, stepWD_u, st, netDk_zero, zbeta]
    ring
  | succ l ih =>
    funext i
    have ih' : netX act ε γ c (stepWD act dact dl ε γ c L ηu ηW ηv ω st).2.1
        (stepWD act dact dl ε γ c L ηu ηW ηv ω st).1 l
        = fun i => (1 - ω) * u i + zbeta act dl ε γ c ηu ηW ω u v l * v i := ih
    simp only [xRun, hrun, netX, blockMap, Ops.residualAdd, Ops.linear_apply, hW, ih', zbeta, kap]
    set y : Fin n → ℝ := fun j => act (nz ε γ (fun i => (1 - ω) * u i + zbeta act dl ε γ c ηu ηW ω u v l * v i) j)
    set K := ηW * c * dl (ipn v u)
    have e : ∑ j, -(K * v i * act (nz ε γ u j) / Real.sqrt n) * y j
        = -(K * v i / Real.sqrt n) * ∑ j, act (nz ε γ u j) * y j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hs : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
    rw [e]
    simp only [K, ipn]
    field_simp
    rw [hs]
    ring

end ZeroBranch

end TensorEngine.DepthRay
