/- The NETSOR master theorem for layered programs under Haar-orthogonal matrices (task 41), with the SAME (Gaussian)
   limit, for test functions of every degree: `netsor_layered_haar`. On the Gaussian space, G-var k of the program on
   the coupled family √n·O (`Haar/Layered.lean`) is σ O x^H, that of the Gaussian program σ W x^G/√n, so their
   difference is σ O (x^H − x^G) (O a contraction, x Lipschitz in the earlier G-vars) plus σ (O x^G − W x^G/√n), of
   mean square ≤ σ² D ms(x^G): the defect D → 0 in probability (`defect_tendsto`) and ms(x^G) is bounded in
   probability (the Gaussian theorem), `msToZero_of_le_mul`. By induction every G-var difference → 0 in mean square
   (`msToZero_coupled`), and degree-1 averages transfer (`avg_limit_transfer`, `convDeg_coupled`). Degree p: x^H reads
   only the blocks < mat k while O is Haar given them, so mom_{2r}(O x^H) ≤ B (ms x^H)^r outside probability ε
   (`haar_mom_le`); the row moments are bounded in probability (`bddInProb_mom_coupled`) and `convDeg_of_weakTailUI`
   lifts degree 1 to degree p. -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Stability.Inputs
import TensorEngine.Proofs.Programs.Univ.Haar.Moment
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory InnerProductSpace WithLp Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open Stab (ms MsToZero BddInProb)
open StableDeg (mom ConvDeg)

/-- The N(0, 1) entry law. -/
local notation "γ" => gaussianReal 0 1

variable {M : ℕ}

/-! ### Mean squares -/

lemma ms_mul_coord {n : ℕ} (a : ℝ) (v : E n) : ms (fun i => a * v i) = a ^ 2 * (‖v‖ ^ 2 / n) := by
  simp only [ms, mul_pow, EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs, ← mul_sum, mul_div_assoc]

/-- ms V ≤ D · Y with D → 0 and Y ≥ 0 bounded in probability: V → 0 in mean square. -/
lemma msToZero_of_le_mul {P : (n : ℕ) → Measure (Idx M n → ℝ)} {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}
    {D Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} (hle : ∀ n W, ms (V n W) ≤ D n W * Y n W) (hY0 : ∀ n W, 0 ≤ Y n W)
    (hD : ∀ δ : ℝ, 0 < δ → Tendsto (fun n => P n {W | δ ≤ D n W}) atTop (𝓝 0)) (hY : BddInProb Y P) :
    MsToZero V P := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB' : 0 < |B| + 1 := by positivity
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hD (ε / (|B| + 1)) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {W | B < Y n W} ∪ {W | ε / (|B| + 1) ≤ D n W}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro W hW
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hc
  have hw : ε ≤ ms (V n W) := hW
  have hYB : Y n W ≤ |B| + 1 := by linarith [le_abs_self B, hc.1]
  have hle' := hle n W
  rcases le_or_gt (D n W) 0 with hD0 | hD0
  · nlinarith [hY0 n W]
  · have h3 : D n W * Y n W ≤ D n W * (|B| + 1) := mul_le_mul_of_nonneg_left hYB hD0.le
    have h4 : D n W * (|B| + 1) < ε := (lt_div_iff₀ hB').1 hc.2
    linarith

lemma msToZero_swap {P : (n : ℕ) → Measure (Idx M n → ℝ)} {a b : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}
    (h : MsToZero (fun n W i => a n W i - b n W i) P) : MsToZero (fun n W i => b n W i - a n W i) P :=
  Stab.msToZero_of_le (c := 1) (fun n W => le_of_eq (by
    simp only [ms, one_mul]
    congr 1
    exact sum_congr rfl fun i _ => by ring)) h

/-! ### The G-vars as matrix-vector products -/

variable (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {K : ℕ}

/-- The input of instruction k as a vector of ℝⁿ. -/
abbrev xin (n k : ℕ) (Ws : Idx M n → ℝ) : E n := toLp 2 fun j => φ k (gvarsR mat σ φ n k Ws j)

lemma gvarsR_eq_lin {n k : ℕ} (hk : k < K) (Ws : Idx M n → ℝ) (i : Fin n) :
    gvarsR mat σ φ n K Ws i ⟨k, hk⟩
      = σ k * ((Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of (blk Ws (mat k))) (xin mat σ φ n k Ws)) i := by
  rw [gvarsR_apply]
  simp only [Ops.linear_apply, PiLp.smul_apply, smul_eq_mul, toEuclideanLin_apply]
  ring

lemma gvarsR_scaled {n k : ℕ} (hk : k < K) (Os : Fin M → Matrix (Fin n) (Fin n) ℝ) (i : Fin n) :
    gvarsR mat σ φ n K (scaled n Os) i ⟨k, hk⟩
      = σ k * Matrix.toEuclideanLin (Os (mat k)) (xin mat σ φ n k (scaled n Os)) i := by
  have hn : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  rw [gvarsR_apply]
  simp only [Ops.linear_apply, Matrix.toLpLin_apply, Matrix.mulVec, dotProduct, blk, scaled]
  rw [show ∑ j, Real.sqrt n * Os (mat k) i j * φ k (gvarsR mat σ φ n k (scaled n Os) j)
      = Real.sqrt n * ∑ j, Os (mat k) i j * φ k (gvarsR mat σ φ n k (scaled n Os) j) by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring]
  field_simp

/-! ### Closeness of the Gaussian and the coupled programs -/

variable {mat φ}

/-- The Gram-Schmidt defect of the coupling of matrix m vanishes in probability. -/
lemma defect_tendsto (hL : Layered mat φ K) (hφm : ∀ k, Measurable (φ k)) (m : Fin M) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => matsLaw M n {W | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W m))
      (inputs mat σ φ K W m)}) atTop (𝓝 0) := by
  obtain ⟨C, hC⟩ := defect_le K hδ
  have hS : ∀ n, MeasurableSet {W : Idx M n → ℝ | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W m))
      (inputs mat σ φ K W m)} := fun n => by
    have h1 := measurable_gsDefect (n := n) (K := K) (Real.sqrt n)⁻¹
    have h2 : Measurable fun W : Idx M n → ℝ => (Matrix.of (blk W m), inputs mat σ φ K W m) :=
      (measurable_blk m).prodMk (measurable_inputs σ hφm m)
    have h3 := h1.comp h2
    exact measurableSet_le measurable_const h3
  have hbound : ∀ n, 0 < n → matsLaw M n {W | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W m))
      (inputs mat σ φ K W m)} ≤ ENNReal.ofReal (C / n) := by
    intro n hn
    rw [matsLaw_eq_iidLaw, measure_split (μ := γ) m (hS n)]
    refine (lintegral_mono fun b => ?_).trans (by rw [lintegral_const, measure_univ, mul_one])
    have hset : {a | join m a b ∈ {W : Idx M n → ℝ | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W m))
        (inputs mat σ φ K W m)}} = {a | δ ≤ gsDefect (Real.sqrt n)⁻¹ (Matrix.of a)
          (inputs mat σ φ K (join m 0 b) m)} := by
      ext a
      rw [Set.mem_ofPred_eq, Set.mem_ofPred_eq, Set.mem_ofPred_eq, blk_join_self,
        inputs_congr σ hL fun w hw i j => join_eq_of_ne (ne_of_lt hw) a 0 b i j]
    rw [hset, ← ofReal_measureReal]
    exact ENNReal.ofReal_le_ofReal (hC n hn _)
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (C / n)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat C)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn using hbound n hn

section Lipschitz

variable (hφ : ∀ k, ∃ L, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖)
include hφ

/-- Lipschitz nonlinearities are pseudo-Lipschitz (of degree 0). -/
lemma pseudoLipschitz_of_lipschitz (k : ℕ) : ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p :=
  let ⟨L, h⟩ := hφ k
  ⟨L, 0, fun u v => by simpa using h u v⟩

lemma measurable_of_lipschitz (k : ℕ) : Measurable (φ k) :=
  let ⟨_, _, h⟩ := pseudoLipschitz_of_lipschitz hφ k
  h.continuous.measurable

end Lipschitz

variable (hL : Layered mat φ K) (hφ : ∀ k, ∃ L, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖)
include hL hφ

/-- One instruction: if the earlier G-vars of the two programs are close in mean square, so is G-var k. -/
lemma msToZero_step {k : ℕ} (hk : k < K)
    (ih : ∀ s : Fin K, (s : ℕ) < k → MsToZero fun n W i =>
      gvarsR mat σ φ n K W i s - gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s) :
    MsToZero fun n W i =>
      gvarsR mat σ φ n K W i ⟨k, hk⟩ - gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i ⟨k, hk⟩ := by
  obtain ⟨Lk, hLk⟩ := hφ k
  have hPL := pseudoLipschitz_of_lipschitz hφ
  set T : (n : ℕ) → (Idx M n → ℝ) → Idx M n → ℝ := fun n W => scaled n (coupled mat σ φ K W)
  set xG := fun n (W : Idx M n → ℝ) => xin mat σ φ n k W
  set xH := fun n (W : Idx M n → ℝ) => xin mat σ φ n k (T n W)
  -- the inputs are close
  have hx : MsToZero fun n W i => xH n W i - xG n W i := by
    refine Stab.msToZero_comm.1 (Stab.msToZero_rowwise (φ k) hLk (fun n W => gvarsR mat σ φ n k W)
      (fun n W => gvarsR mat σ φ n k (T n W)) fun s => ?_)
    simpa only [gvarsR_castLE] using ih (Fin.castLE hk.le s) s.isLt
  -- the Gaussian inputs are bounded
  have hY : BddInProb fun n W => σ k ^ 2 * ms (fun i => xG n W i) := by
    obtain ⟨L, p, hpl⟩ := hPL k
    exact Programs.Tight.const_mul (Stab.bddInProb_of_tendsto (∫ ξ, φ k (mv (limStage mat σ φ k) ξ) ^ 2 ∂stdPi k)
      fun ε hε => netsor_master_reuse_free mat σ φ hPL k _ _ _ hpl.sq ε hε) (sq_nonneg _)
  -- the decomposition H − G = σ O (x^H − x^G) + σ (O x^G − W x^G/√n)
  set A1 := fun n (W : Idx M n → ℝ) (i : Fin n) =>
    σ k * Matrix.toEuclideanLin (coupled mat σ φ K W (mat k)) (xH n W - xG n W) i
  set A2 := fun n (W : Idx M n → ℝ) (i : Fin n) =>
    σ k * (Matrix.toEuclideanLin (coupled mat σ φ K W (mat k)) (xG n W)
      - (Real.sqrt n)⁻¹ • Matrix.toEuclideanLin (Matrix.of (blk W (mat k))) (xG n W)) i
  have hdec : (fun n W i => gvarsR mat σ φ n K (T n W) i ⟨k, hk⟩ - gvarsR mat σ φ n K W i ⟨k, hk⟩)
      = fun n W i => A1 n W i + A2 n W i := by
    funext n W i
    rw [gvarsR_scaled, gvarsR_eq_lin]
    simp only [A1, A2, xH, xG, T, coupled, map_sub, PiLp.sub_apply]
    ring
  have hxk : ∀ n (W : Idx M n → ℝ), inputs mat σ φ K W (mat k) ⟨k, hk⟩ = xG n W := fun n W => by
    simp [inputs, xG]
  have h1 : MsToZero A1 := by
    refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n W => ?_) hx
    rw [ms_mul_coord, show (fun i => xH n W i - xG n W i) = fun i => 1 * (xH n W - xG n W) i by
      funext i
      simp, ms_mul_coord, one_pow, one_mul]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (norm_couple_sq_le _ _ _) (Nat.cast_nonneg n))
      (sq_nonneg _)
  have h2 : MsToZero A2 := by
    refine msToZero_of_le_mul (D := fun n W => gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W (mat k)))
      (inputs mat σ φ K W (mat k))) (fun n W => ?_) (fun n W => mul_nonneg (sq_nonneg _) (Stab.ms_nonneg _))
      (fun δ hδ => defect_tendsto σ hL (measurable_of_lipschitz hφ) (mat k) hδ) hY
    have hb := norm_couple_sub_sq_le (Matrix.of (blk W (mat k))) (inputs mat σ φ K W (mat k)) (Real.sqrt n)⁻¹
      ⟨k, hk⟩
    rw [hxk] at hb
    rw [ms_mul_coord, show (fun i => xG n W i) = fun i => 1 * xG n W i by simp, ms_mul_coord, one_pow, one_mul]
    calc σ k ^ 2 * (‖_‖ ^ 2 / n) ≤ σ k ^ 2 * (gsDefect (Real.sqrt n)⁻¹ (Matrix.of (blk W (mat k)))
          (inputs mat σ φ K W (mat k)) * ‖xG n W‖ ^ 2 / n) :=
        mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hb (Nat.cast_nonneg n)) (sq_nonneg _)
      _ = _ := by ring
  have hsum : MsToZero fun n W i => A1 n W i + A2 n W i := Stab.msToZero_add h1 h2
  rw [← hdec] at hsum
  exact msToZero_swap hsum

/-- **The coupled program is close to the Gaussian one**: every G-var difference → 0 in mean square. -/
theorem msToZero_coupled : ∀ s : Fin K, MsToZero fun n W i =>
    gvarsR mat σ φ n K W i s - gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s := by
  have key : ∀ k, ∀ s : Fin K, (s : ℕ) < k → MsToZero fun n W i =>
      gvarsR mat σ φ n K W i s - gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s := by
    intro k
    induction k with
    | zero => exact fun s hs => absurd hs (Nat.not_lt_zero _)
    | succ k ih =>
        intro s hs
        rcases (Nat.lt_succ_iff.1 hs).lt_or_eq with hlt | heq
        · exact ih s hlt
        · obtain ⟨s, hsK⟩ := s
          simp only at heq
          subst heq
          exact msToZero_step σ hL hφ hsK ih
  exact fun s => key (s + 1) s (Nat.lt_succ_self _)

/-- **Degree 1 on the Gaussian space**: the coupled program's averages converge to the Gaussian limit. -/
theorem convDeg_coupled :
    ConvDeg 1 (fun n W => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W))) (mv (limStage mat σ φ K)) :=
  fun ψ L hψ ε hε => by
    have hmaster := netsor_master_reuse_free mat σ φ (pseudoLipschitz_of_lipschitz hφ) K
    exact Stab.avg_limit_transfer _ _ (msToZero_coupled σ hL hφ) _
      (fun ε hε => hmaster _ _ _ Stab.pseudoLipschitz_normSq ε hε) hψ _ (fun ε hε => hmaster ψ L 1 hψ ε hε) ε hε

/-! ### Moments of the coupled program -/

omit hφ in
/-- The input of instruction k of the coupled program reads only the Gaussian blocks < mat k. -/
lemma xin_coupled_congr {n k : ℕ} (hk : k < K) {W W' : Idx M n → ℝ}
    (h : ∀ w < mat k, ∀ i j, W (w, i, j) = W' (w, i, j)) :
    xin mat σ φ n k (scaled n (coupled mat σ φ K W)) = xin mat σ φ n k (scaled n (coupled mat σ φ K W')) := by
  have e : ∀ W : Idx M n → ℝ, xin mat σ φ n k (scaled n (coupled mat σ φ K W))
      = inputs mat σ φ K (scaled n (coupled mat σ φ K W)) (mat k) ⟨k, hk⟩ := fun W => by
    simp [inputs, xin]
  rw [e, e, inputs_congr σ hL fun w hw i j => ?_]
  simp only [scaled]
  rw [coupled_congr σ hL fun v hv => h v (hv.trans_lt hw)]

/-- The mean square of the input of instruction k of the coupled program is bounded in probability. -/
lemma bddInProb_ms_xin {k : ℕ} (hk : k < K) :
    BddInProb fun n W => ‖xin mat σ φ n k (scaled n (coupled mat σ φ K W))‖ ^ 2 / n := by
  obtain ⟨Lk, hLk⟩ := hφ k
  set f : (Fin K → ℝ) → ℝ := fun u => φ k (fun t => u (Fin.castLE hk.le t))
  have hres : ∀ u u' : Fin K → ℝ, ‖(fun t : Fin k => u (Fin.castLE hk.le t)) - fun t => u' (Fin.castLE hk.le t)‖
      ≤ ‖u - u'‖ := fun u u' =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => norm_le_pi_norm (u - u') _
  have hfL : Limits.PseudoLipschitz f |Lk| 0 := fun u u' => by
    simp only [pow_zero, mul_one]
    exact (hLk _ _).trans (mul_le_mul (le_abs_self Lk) (hres u u') (norm_nonneg _) (abs_nonneg Lk))
  have hsum : ∀ n (W : Idx M n → ℝ), ‖xin mat σ φ n k (scaled n (coupled mat σ φ K W))‖ ^ 2
      = ∑ i, f (gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i) ^ 2 := fun n W => by
    simp only [f, EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
    refine sum_congr rfl fun i _ => ?_
    congr 2
    funext t
    exact (gvarsR_castLE mat σ φ n hk.le _ i t).symm
  refine Stab.bddInProb_of_tendsto (∫ ξ, f (mv (limStage mat σ φ K) ξ) ^ 2 ∂stdPi K) fun ε hε => ?_
  simp only [hsum]
  exact convDeg_coupled σ hL hφ _ _ hfL.sq ε hε

/-- The empirical 2r-th moments of the G-vars of the coupled program are bounded in probability. -/
theorem bddInProb_mom_coupled {r : ℕ} (hr : r ≠ 0) (s : Fin K) :
    BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s := by
  obtain ⟨k, hk⟩ := s
  have hφm := measurable_of_lipschitz hφ
  set m := mat k
  set x := fun n (W : Idx M n → ℝ) => xin mat σ φ n k (scaled n (coupled mat σ φ K W))
  have hG : ∀ n (W : Idx M n → ℝ),
      (mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i ⟨k, hk⟩)
        = |σ k| ^ (2 * r) * mom (2 * r) fun i => Matrix.toEuclideanLin (coupled mat σ φ K W m) (x n W) i := by
    intro n W
    rw [← StableDeg.mom_smul]
    congr 1
    funext i
    rw [gvarsR_scaled]
    rfl
  simp_rw [hG]
  refine Tight.const_mul (tight_of_bad (bddInProb_ms_xin σ hL hφ hk) (fun n W => by positivity) r
    fun ε hε => ?_) (by positivity)
  obtain ⟨B, hB0, hB⟩ := haar_mom_le hr hε
  refine ⟨B, hB0, hB.mono fun n hn => ?_⟩
  have hx : Measurable (x n) := measurable_of_coord fun j => (hφm k).comp ((measurable_pi_apply j).comp
    ((measurable_gvarsR mat σ hφm k).comp (measurable_scaled.comp (measurable_coupled σ hφm))))
  have hS : MeasurableSet {W : Idx M n → ℝ | B * (‖x n W‖ ^ 2 / n) ^ r
      < mom (2 * r) fun i => Matrix.toEuclideanLin (coupled mat σ φ K W m) (x n W) i} :=
    measurableSet_lt (measurable_const.mul (((hx.norm.pow_const 2).div_const _).pow_const r))
      (measurable_mom_mulVec ((measurable_pi_apply m).comp (measurable_coupled σ hφm)) hx _)
  rw [matsLaw_eq_iidLaw, measure_split (μ := γ) m hS]
  refine (lintegral_mono fun b => ?_).trans (by rw [lintegral_const, measure_univ, mul_one])
  have hset : {a | join m a b ∈ {W : Idx M n → ℝ | B * (‖x n W‖ ^ 2 / n) ^ r
      < mom (2 * r) fun i => Matrix.toEuclideanLin (coupled mat σ φ K W m) (x n W) i}}
      = {a | couple (Matrix.of a) (inputs mat σ φ K (join m 0 b) m) ∈ {O | B * (‖x n (join m 0 b)‖ ^ 2 / n) ^ r
          < mom (2 * r) fun i => Matrix.toEuclideanLin O (x n (join m 0 b)) i}} := by
    ext a
    have hxa : x n (join m a b) = x n (join m 0 b) :=
      xin_coupled_congr σ hL hk fun w hw i j => join_eq_of_ne (ne_of_lt hw) a 0 b i j
    rw [Set.mem_ofPred_eq, Set.mem_ofPred_eq, hxa, coupled, blk_join_self,
      inputs_congr σ hL fun w hw i j => join_eq_of_ne (ne_of_lt hw) a 0 b i j]
    exact Iff.rfl
  rw [hset, blockLaw_couple_mem _ (measurableSet_lt_mom _ _ _)]
  exact hn _

omit hL hφ

/-! ### The master theorem -/

/-- **NETSOR master theorem for layered programs under Haar-orthogonal matrices** (entries √n·O, the engine's
    `init_law="orthogonal"` at entry RMS 1), with the Gaussian limit: Lipschitz nonlinearities, pseudo-Lipschitz test
    functions of every degree. -/
theorem netsor_layered_haar {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (hL : Layered mat φ K) (hφ : ∀ k, ∃ L, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖)
    (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hψ : Limits.PseudoLipschitz ψ L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => haarMats M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n
        - ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  have hφm := measurable_of_lipschitz hφ
  set G := fun n (W : Idx M n → ℝ) => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W))
  have hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun ξ => mv (limStage mat σ φ K) ξ c) L p :=
    fun c => ⟨_, 0, Programs.PseudoLipschitz.comp_mv (pseudoLipschitz_coord c) _⟩
  have hmom : BddInProb fun n W => (∑ i, ‖G n W i‖ ^ (2 * (p + 1))) / n := by
    refine Tight.mono (Eventually.of_forall fun n W => ?_)
      (Tight.sum univ fun s _ => bddInProb_mom_coupled σ hL hφ (Nat.succ_ne_zero p) s)
    simp only [StableDeg.mom, ← sum_div]
    rw [sum_comm]
    exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => Stab.norm_pow_le_sum _ (by omega)) (Nat.cast_nonneg n)
  have h := StableDeg.convDeg_of_weakTailUI hZ (convDeg_coupled σ hL hφ) p
    (StableDeg.weakTailUI_of_bdd_moment hmom) ψ L hψ ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  have hS : MeasurableSet {Ws : Idx M n → ℝ | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n
      - ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K)|} :=
    measurableSet_le measurable_const (((Finset.measurable_sum _ fun i _ => hψ.continuous.measurable.comp
      ((measurable_pi_apply i).comp (measurable_gvarsR mat σ hφm K))).div_const _).sub_const _).abs
  have hT : Measurable fun W : Idx M n → ℝ => scaled n (coupled mat σ φ K W) :=
    measurable_scaled.comp (measurable_coupled σ hφm)
  beta_reduce
  rw [haarMats_eq_map σ hφm hL, Measure.map_apply hT hS]
  rfl

end TensorEngine.Programs.Univ.Haar
