/- The α = 1 depth limit of the executed single-matrix pre-norm stack.

   At t = 0 the init stream x_l⁰ − u = c Σ_{k<l} W_k y_k/√n has increments orthogonal to the past
   (`StreamScale.block_orth`); the vector Kolmogorov inequality (`kolmogorov_orth_vec`) gives
   P(∃ l ≤ L, ms(x_l⁰ − u) ≥ t) ≤ c² L Y / t = c₀² Y/(L t) at c = c₀/L, every n (`netX_init_limit_ray`).
   Tools toward t = 1, where the noise is no martingale: the leave-two-out bound by block sign flips (`flip_sum_ms`)
   and the conditional variance of the transposed branch gradient (`hadamard_transpose`). With W⁰ = 0 one SGD step gives
   the stream (1 − ω)u + β_l v with β an Euler scheme (`zero_branch_one_step`). -/
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.DepthRay.TStep

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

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

/-! ### The transposed Hadamard bound -/

open Programs (Idx matsLaw)
open Programs.Stab (ms)

variable {M n : ℕ}

lemma wOf_apply' {k : ℕ} (hk : k < M) (Ws : Idx M n → ℝ) (i j : Fin n) : wOf Ws k i j = Ws (⟨k, hk⟩, i, j) := by
  simp [wOf, hk, Programs.blk]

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

end BlockFlip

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
