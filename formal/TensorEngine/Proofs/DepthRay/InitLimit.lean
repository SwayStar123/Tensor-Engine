/- The stream mean square at init as a joint width-depth limit.

   A residual stream whose block k adds c (B_k/√n) y_k(stream), with y_k reading only the blocks before k and the side
   blocks L, ..., L + k (the side block L + k being Gaussian and independent of everything the stream has seen), obeys
   ms(x_{l+1}) = ms(x_l) + c² F(ms x_l) + D_l with F the exact conditional mean of ms(y). D = A + c² B splits into
   A_k = 2c⟨x_k, B_k y_k/√n⟩_n + c²(ms(B_k y_k/√n) − ms y_k), centred given everything but block k (Gaussian row
   moments of `rowA`), and B_k = ms y_k − F(ms x_k), centred given everything but the side block L + k. Resampling a
   block (`resample_map`) turns both into conditional-expectation statements, N_l = Σ_{k<l} D_k is a martingale with
   E N_L² ≤ L (4c²Y(ms u + c²LY) + 2c⁴Y² + c⁴C_v)/n, Kolmogorov (`kolmogorov_orth`) bounds its maximum, and a discrete
   Gronwall argument on [m, ∞) compares ms(x_l) with the Euler iterates `qseq` of q' = c² F(q) (`qseq_euler`: error
   O(1/L) on the ray c = c₀/√L). The generic statement is `stream_ms_init_limit_gap` (e^{c²LΛ}t < ms u − m keeps ms(x_l) in [m, ∞)). The instance
   `two_matrix_init_limit` is the engine's two-matrix block relu ∘ W_a ∘ rmsnorm_ε (`yRaw`): F(M) = M/(2(M + ε)),
   Y = 1, C_v = 5/4 from the Gaussian moments E relu(g)² = σ²/2 and E relu(g)⁴ = 3σ⁴/2, and `two_matrix_joint_ray` is
   the joint-ray limit. It verifies the forward α = ½ stream reading (`Rules.PreNorm.valsHalf`: the stream is Θ(1) at
   every depth) as an order-independent width-depth limit at init. -/
import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.DepthRay.InitLimit.Euler
import TensorEngine.Proofs.DepthRay.InitLimit.Row
import TensorEngine.Proofs.DepthRay.InitLimit.Core
import TensorEngine.Proofs.DepthRay.InitLimit.Moments
import TensorEngine.Proofs.DepthRay.InitLimit.ReluRow

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

section Core

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

section Main

/-- Mean square of the pre-norm-type stream at init on the joint width-depth ray (generic form): with c² L fixed and the
    Gronwall factor times t below the gap ms u − m, ms(x_l) stays within e^{c²LΛ} t of the Euler iterates q_l of
    q' = c² F(q) except with probability O(1/(n t²)), uniformly in L: ms(x_l) cannot leave [m, ∞) before the martingale N
    does (engine: forward α = ½ stream reading of `Rules.PreNorm.valsHalf`, order-independent width-depth limit). -/
theorem stream_ms_init_limit_gap (hn : 0 < n) {c Y Cv Λ m t : ℝ} (ht : 0 < t) (hY : 0 ≤ Y) (hCv : 0 ≤ Cv)
    (hΛ : 0 ≤ Λ) (u : Fin n → ℝ) (hgap : Real.exp (c ^ 2 * L * Λ) * t < ms u - m) (F : ℝ → ℝ)
    (hFm : Measurable F) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m))
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hym : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2))
    (hyc : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, ((p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k)) →
      Ws p = Ws' p) → y k Ws x = y k Ws' x)
    (hint : ∀ k (hk : k < L) Ws x, Integrable
      (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2) (stdG (Fin n × Fin n)))
    (hmean : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ∂(stdG (Fin n × Fin n)) = F (ms x))
    (hvar : ∀ k (hk : k < L) Ws x,
      ∫ Z, (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - F (ms x)) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Cv / n)
    (hsq : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Y ^ 2) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L,
        Real.exp (c ^ 2 * L * Λ) * t < |ms (gstream c u y Ws l) - qseq c F (ms u) l|}
      ≤ ENNReal.ofReal ((4 * c ^ 2 * L * Y * (ms u + c ^ 2 * L * Y) + 2 * c ^ 4 * L * Y ^ 2
            + c ^ 4 * L * Cv) / (n * t ^ 2)) := by
  have hreg : KReg y := ⟨hym, fun k Ws Ws' x h => hyc k Ws Ws' x fun p hp => h p (by
    simp only [kn, Set.mem_ofPred_eq]
    omega)⟩
  have hs : Side Y Cv F y := ⟨hreg, hFm, hF0, hFY, hint, hmean, hvar, hsq⟩
  refine (measure_mono ?_).trans (Nsum_tail hs hY hCv hn (c := c) (u := u) ht)
  rintro Ws ⟨l, hl, hlt⟩
  by_contra hcon
  simp only [Set.mem_ofPred_eq, not_exists, not_and, not_le] at hcon
  have hb := path_boot (Ms := fun k => ms (gstream c u y Ws k)) (N := fun k => Nsum F c u y Ws k) (c := c)
    (T := t) hΛ hFL hF0 (fun k => by
      rw [Nsum_succ]
      exact Mk_succ F Ws k) Nsum_zero (fun i hi => (hcon i hi).le) hgap l hl
  exact absurd hlt (not_lt.2 hb.2)

end Main

end Core

section Instance

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

/-- The drift of the relu block on rmsnorm_ε: F(M) = M⁺ / (2 (M⁺ + ε)). -/
def reluF (ε M : ℝ) : ℝ := max M 0 / (2 * (max M 0 + ε))

lemma reluF_nonneg {ε : ℝ} (hε : 0 ≤ ε) (M : ℝ) : 0 ≤ reluF ε M := by
  unfold reluF
  have := le_max_right M 0
  positivity

lemma reluF_le {ε : ℝ} (hε : 0 ≤ ε) (M : ℝ) : reluF ε M ≤ 1 / 2 := by
  unfold reluF
  have h0 := le_max_right M 0
  rcases h0.eq_or_lt with h | h
  · rw [← h]
    simp
  · rw [div_le_iff₀ (by positivity)]
    linarith

lemma measurable_reluF (ε : ℝ) : Measurable (reluF ε) := by
  unfold reluF
  exact (measurable_id.max measurable_const).div ((measurable_id.max measurable_const).add_const ε |>.const_mul 2)

lemma reluF_lip {ε m : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) :
    LipschitzOnWith (Real.toNNReal (1 / (8 * m))) (reluF ε) (Set.Ici m) := by
  refine LipschitzOnWith.of_dist_le_mul fun a ha b hb => ?_
  have ha' : m ≤ a := ha
  have hb' : m ≤ b := hb
  rw [Real.coe_toNNReal _ (by positivity), Real.dist_eq, Real.dist_eq]
  simp only [reluF, max_eq_left (hm.le.trans ha'), max_eq_left (hm.le.trans hb')]
  have hA : 0 < a + ε := by linarith
  have hB : 0 < b + ε := by linarith
  have e : a / (2 * (a + ε)) - b / (2 * (b + ε)) = ε * (a - b) / (2 * ((a + ε) * (b + ε))) := by
    field_simp
    ring
  rw [e, abs_div, abs_mul, abs_of_nonneg hε, abs_of_pos (by positivity : 0 < 2 * ((a + ε) * (b + ε)))]
  rw [div_le_iff₀ (by positivity)]
  have h4 : 4 * m * ε ≤ (a + ε) * (b + ε) := by
    have h1 : (m + ε) * (m + ε) ≤ (a + ε) * (b + ε) := mul_le_mul (by linarith) (by linarith) (by linarith) hA.le
    nlinarith [sq_nonneg (m - ε)]
  have h5 := mul_le_mul_of_nonneg_right (by linarith : 8 * m * ε ≤ 2 * ((a + ε) * (b + ε))) (abs_nonneg (a - b))
  calc ε * |a - b| = 1 / (8 * m) * (8 * m * ε * |a - b|) := by field_simp
    _ ≤ 1 / (8 * m) * (2 * ((a + ε) * (b + ε)) * |a - b|) := by gcongr
    _ = _ := by ring

/-- F(ms x) = ms(rmsnorm_ε x)/2. -/
lemma reluF_ms {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : reluF ε (ms x) = ms (Ops.rmsnorm ε x) / 2 := by
  rw [ms_rmsnorm hε, reluF, max_eq_left (ms_nonneg x)]
  rw [div_div, mul_comm, ← div_div]

lemma yRaw_setBlk (ε : ℝ) {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (x : Fin n → ℝ) :
    yRaw ε k (setBlk Ws ⟨L + k, by omega⟩ Z) x = fun i => Ops.relu (rowg (Ops.rmsnorm ε x) Z i) := by
  funext i
  have hw : ∀ i j, wOf (setBlk Ws ⟨L + k, by omega⟩ Z) (L + k) i j = Z (i, j) := fun i j => by
    simp [wOf, show L + k < 2 * L by omega, Programs.blk, setBlk]
  simp only [yRaw, Ops.relu_real, Ops.linear_apply, hw, rowg]

lemma ms_yRaw_setBlk (ε : ℝ) {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ)
    (x : Fin n → ℝ) : ms (yRaw ε k (setBlk Ws ⟨L + k, by omega⟩ Z) x) = reluM (Ops.rmsnorm ε x) Z := by
  rw [yRaw_setBlk ε hk]
  rfl

lemma yRaw_meas (ε : ℝ) (k : ℕ) :
    Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => yRaw ε k p.1 p.2) := by
  have hw : ∀ i j, Measurable fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => wOf p.1 (L + k) i j :=
    fun i j => (measurable_wOf (L + k) i j).comp measurable_fst
  refine measurable_pi_iff.2 fun i => ?_
  simp only [yRaw, Ops.relu_real, Ops.linear_apply, Ops.rmsnorm_apply, Ops.meanSquare_eq]
  fun_prop

lemma yRaw_causal (ε : ℝ) (k : ℕ) (Ws Ws' : Idx (2 * L) n → ℝ) (x : Fin n → ℝ)
    (h : ∀ p : Idx (2 * L) n, (p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k) → Ws p = Ws' p) :
    yRaw ε k Ws x = yRaw ε k Ws' x := by
  have hw : wOf Ws (L + k) = wOf Ws' (L + k) := by
    funext i j
    by_cases hk : L + k < 2 * L
    · simp only [wOf, hk, dite_true, Programs.blk]
      exact h _ (Or.inr ⟨by simp, by simp⟩)
    · simp [wOf, hk]
  unfold yRaw
  rw [hw]

/-- The relu ∘ W_a ∘ rmsnorm_ε branch satisfies the side hypotheses of the generic init limit, with
    F = `reluF ε`, Y = 1 (n ≥ 2) and C_v = 5/4. -/
theorem two_matrix_init_limit (hn : 2 ≤ n) {ε c m t : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (ht : 0 < t)
    (u : Fin n → ℝ) (hgap : Real.exp (c ^ 2 * L * (1 / (8 * m))) * t < ms u - m) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, Real.exp (c ^ 2 * L * (1 / (8 * m))) * t
        < |ms (gstream c u (yRaw ε) Ws l) - qseq c (reluF ε) (ms u) l|}
      ≤ ENNReal.ofReal ((4 * c ^ 2 * L * (ms u + c ^ 2 * L) + 2 * c ^ 4 * L + 5 / 4 * c ^ 4 * L) / (n * t ^ 2)) := by
  have hn0 : 0 < n := by omega
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have h := stream_ms_init_limit_gap hn0 (c := c) (Y := 1) (Cv := 5 / 4) (Λ := 1 / (8 * m)) (m := m) (t := t) ht
    zero_le_one (by norm_num) (by positivity) u hgap (reluF ε) (measurable_reluF ε) (reluF_nonneg hε) (fun M => (reluF_le hε M).trans (by norm_num))
    (reluF_lip hε hm) (yRaw ε) (yRaw_meas ε) (yRaw_causal ε)
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      exact integrable_reluM_sq hn0 _)
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [integral_reluM hn0, reluF_ms hε])
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [reluF_ms hε, integral_reluM_var hn0]
      have h1 := ms_rmsnorm_le_one hε x
      have h2 := ms_nonneg (Ops.rmsnorm ε x)
      have : ms (Ops.rmsnorm ε x) ^ 2 ≤ 1 := by nlinarith
      exact div_le_div_of_nonneg_right (by linarith) (by positivity))
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [integral_reluM_sq hn0]
      have h1 := ms_rmsnorm_le_one hε x
      have h2 := ms_nonneg (Ops.rmsnorm ε x)
      have h3 : ms (Ops.rmsnorm ε x) ^ 2 ≤ 1 := by nlinarith
      have h4 : 5 / 4 * ms (Ops.rmsnorm ε x) ^ 2 / n ≤ 5 / 8 := by
        rw [div_le_iff₀ (by positivity)]
        nlinarith
      nlinarith)
  convert h using 3
  ring

/-- Joint width-depth limit of the stream mean square at init on the ray c = c₀/√L: with q the solution of
    q' = c₀² F(q), q(0) = ms u, the deviation of ms(x_l) from q(l/L) stays below δ for all l ≤ L with probability
    1 − O(1/(n δ²)), uniformly in L ≥ 2E/δ. -/
theorem two_matrix_joint_ray (hn : 2 ≤ n) (hL : 0 < L) {ε c₀ m δ : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (hδ : 0 < δ)
    (u : Fin n → ℝ) (hδu : δ < ms u - m) {q : ℝ → ℝ} (hq0 : q 0 = ms u)
    (hq : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c₀ ^ 2 * reluF ε (q s)) (Set.Icc 0 1) s)
    (hLδ : 2 * (c₀ ^ 4 * (1 / (8 * m)) * (1 / 2) * Real.exp (c₀ ^ 2 * (1 / (8 * m)))) ≤ δ * L) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, δ < |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L)|}
      ≤ ENNReal.ofReal (4 * Real.exp (2 * (c₀ ^ 2 * (1 / (8 * m)))) *
          (4 * c₀ ^ 2 * (ms u + c₀ ^ 2) + 4 * c₀ ^ 4) / (n * δ ^ 2)) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hc2 : (c₀ / Real.sqrt L) ^ 2 * L = c₀ ^ 2 := by
    rw [div_pow, Real.sq_sqrt hL'.le]
    field_simp
  set Λ : ℝ := 1 / (8 * m) with hΛ
  have hΛ0 : 0 ≤ Λ := by positivity
  set E : ℝ := c₀ ^ 4 * Λ * (1 / 2) * Real.exp (c₀ ^ 2 * Λ) with hE
  have hE0 : 0 ≤ E := by positivity
  have hexp : Real.exp ((c₀ / Real.sqrt L) ^ 2 * L * Λ) = Real.exp (c₀ ^ 2 * Λ) := by rw [hc2]
  have hEL : E / L ≤ δ / 2 := by
    rw [div_le_iff₀ hL']
    linarith
  set t : ℝ := (δ - E / L) / Real.exp (c₀ ^ 2 * Λ) with ht
  have hexp0 := Real.exp_pos (c₀ ^ 2 * Λ)
  have htpos : 0 < t := div_pos (by linarith) hexp0
  have hgap : Real.exp ((c₀ / Real.sqrt L) ^ 2 * L * Λ) * t < ms u - m := by
    rw [hexp, ht, mul_div_cancel₀ _ hexp0.ne']
    have : 0 ≤ E / L := by positivity
    linarith
  have hmain := two_matrix_init_limit hn (L := L) (c := c₀ / Real.sqrt L) hε hm htpos u hgap
  have heuler := qseq_euler hL hΛ0 (Y := 1 / 2) (m := m) (c0 := c₀) (reluF ε) (reluF_nonneg hε) (reluF_le hε)
    (reluF_lip hε hm) (q := q) (by rw [hq0]; linarith) hq
  refine (measure_mono ?_).trans (hmain.trans (ENNReal.ofReal_le_ofReal ?_))
  · rintro Ws ⟨l, hl, hlt⟩
    refine ⟨l, hl, ?_⟩
    have h1 := heuler l hl
    rw [hq0] at h1
    have h2 : c₀ ^ 4 * Λ * (1 / 2) * Real.exp (c₀ ^ 2 * Λ) / L = E / L := by rw [hE]
    rw [h2] at h1
    rw [hexp, ht, mul_div_cancel₀ _ hexp0.ne']
    have h3 := abs_sub_abs_le_abs_sub (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L))
      (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l)
    have h4 : |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L)|
        ≤ |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l|
          + |qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l - q (l / L)| := by
      have := abs_add_le (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l)
        - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l) (qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l - q (l / L))
      rwa [sub_add_sub_cancel] at this
    linarith
  · have hn1 : (0 : ℝ) < n := by exact_mod_cast (by omega : 0 < n)
    have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
    have hA2 : (c₀ / Real.sqrt L) ^ 2 = c₀ ^ 2 / L := by rw [div_pow, Real.sq_sqrt hL'.le]
    have hA4 : (c₀ / Real.sqrt L) ^ 4 * L ≤ c₀ ^ 4 := by
      have : (c₀ / Real.sqrt L) ^ 4 * L = c₀ ^ 4 / L := by
        rw [show (c₀ / Real.sqrt L) ^ 4 = ((c₀ / Real.sqrt L) ^ 2) ^ 2 by ring, hA2]
        field_simp
      rw [this, div_le_iff₀ hL']
      nlinarith [pow_nonneg (sq_nonneg c₀) 2]
    have hms := ms_nonneg u
    set B : ℝ := 4 * c₀ ^ 2 * (ms u + c₀ ^ 2) + 4 * c₀ ^ 4 with hB
    have hB0 : 0 ≤ B := by positivity
    have hN : 4 * (c₀ / Real.sqrt L) ^ 2 * L * (ms u + (c₀ / Real.sqrt L) ^ 2 * L)
        + 2 * (c₀ / Real.sqrt L) ^ 4 * L + 5 / 4 * (c₀ / Real.sqrt L) ^ 4 * L ≤ B := by
      have e : 4 * (c₀ / Real.sqrt L) ^ 2 * L * (ms u + (c₀ / Real.sqrt L) ^ 2 * L)
          = 4 * ((c₀ / Real.sqrt L) ^ 2 * L) * (ms u + (c₀ / Real.sqrt L) ^ 2 * L) := by ring
      rw [e, hc2]
      nlinarith [hA4, pow_nonneg (sq_nonneg c₀) 2, mul_nonneg (pow_nonneg (sq_nonneg (c₀ / Real.sqrt L)) 2) hL'.le]
    have hδt : δ ≤ 2 * Real.exp (c₀ ^ 2 * Λ) * t := by
      have : 2 * Real.exp (c₀ ^ 2 * Λ) * t = 2 * (δ - E / L) := by
        rw [ht]
        field_simp
      linarith
    have hexp2 : Real.exp (2 * (c₀ ^ 2 * Λ)) = Real.exp (c₀ ^ 2 * Λ) ^ 2 := by
      rw [two_mul, Real.exp_add]
      ring
    rw [hexp2]
    calc _ ≤ B / (n * t ^ 2) := div_le_div_of_nonneg_right hN (by positivity)
      _ ≤ _ := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        have : δ ^ 2 ≤ (2 * Real.exp (c₀ ^ 2 * Λ) * t) ^ 2 := pow_le_pow_left₀ hδ.le hδt 2
        nlinarith [mul_nonneg hB0 hn1.le, mul_le_mul_of_nonneg_left this (mul_nonneg hB0 hn1.le)]

/-- The two-matrix block keeps the embedding's scale at init: ms(x_l) ≥ ms u − t for every l ≤ L except with probability
    e^{c²L/(2(ms u − t))} N/(n t²), N the numerator of `two_matrix_init_limit`. The Euler iterates are nondecreasing
    (F ≥ 0), so ms(x_l) < ms u − t puts ms(x_l) at distance t from them; no truncation of the blocks. -/
theorem two_matrix_min_ms (hn : 2 ≤ n) {ε c t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t) (u : Fin n → ℝ) (htu : t < ms u) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, ms (gstream c u (yRaw ε) Ws l) < ms u - t}
      ≤ ENNReal.ofReal (Real.exp (c ^ 2 * L / (2 * (ms u - t))) *
          (4 * c ^ 2 * L * (ms u + c ^ 2 * L) + 2 * c ^ 4 * L + 5 / 4 * c ^ 4 * L) / (n * t ^ 2)) := by
  have hn1 : (0 : ℝ) < n := by exact_mod_cast (by omega : 0 < n)
  set m : ℝ := (ms u - t) / 2 with hm
  have hm0 : 0 < m := by linarith
  set E : ℝ := Real.exp (c ^ 2 * L * (1 / (8 * m))) with hE
  have hE0 : 0 < E := Real.exp_pos _
  have ht' : 0 < t / E := div_pos ht hE0
  have hgap : E * (t / E) < ms u - m := by
    rw [mul_div_cancel₀ _ hE0.ne']
    linarith
  refine (measure_mono ?_).trans ((two_matrix_init_limit hn (L := L) (c := c) hε hm0 ht' u hgap).trans
    (ENNReal.ofReal_le_ofReal ?_))
  · rintro Ws ⟨l, hl, hlt⟩
    refine ⟨l, hl, ?_⟩
    rw [mul_div_cancel₀ _ hE0.ne']
    have hq := le_qseq (c := c) (reluF_nonneg hε) (ms u) l
    have h1 : t < qseq c (reluF ε) (ms u) l - ms (gstream c u (yRaw ε) Ws l) := by linarith
    exact lt_of_lt_of_le h1 (by rw [abs_sub_comm]; exact le_abs_self _)
  · have hE2 : E ^ 2 = Real.exp (c ^ 2 * L / (2 * (ms u - t))) := by
      rw [hE, ← Real.exp_nat_mul]
      congr 1
      rw [hm]
      field_simp
      ring
    rw [← hE2]
    refine le_of_eq ?_
    field_simp

end Instance

end TensorEngine.DepthRay
