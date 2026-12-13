/- Empirical moments of the coupled program (`Haar/Layered.lean`) for pseudo-Lipschitz nonlinearities of any degree
   (task 41). G-var k of the coupled program is σ_k O x^H_k with x^H_k = φ_k(earlier G-vars) and O Haar given the
   blocks < mat k, so mom_{2r}(σ_k O x^H_k) ≤ B (ms x^H_k)^r outside probability ε (`haar_mom_le`). By the growth of
   φ_k, ms x^H_k is bounded by the moments of order 2(d+1) of the earlier G-vars (`ms_xin_le`): induction over the
   instructions bounds EVERY empirical moment of EVERY G-var in probability (`bddInProb_mom_coupled`), with no
   convergence input. -/
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.Programs.Univ.Haar.Moment

open MeasureTheory ProbabilityTheory InnerProductSpace WithLp Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open Stab (ms BddInProb)
open StableDeg (mom)

/-- The N(0, 1) entry law. -/
local notation "γ" => gaussianReal 0 1

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {K : ℕ}

/-- The input of instruction k as a vector of ℝⁿ. -/
abbrev xin (n k : ℕ) (Ws : Idx M n → ℝ) : E n := toLp 2 fun j => φ k (gvarsR mat σ φ n k Ws j)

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

variable {mat φ}

lemma measurable_of_pl (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (k : ℕ) :
    Measurable (φ k) :=
  let ⟨_, _, h⟩ := hφ k
  h.continuous.measurable

/-! ### The mean square of an input -/

/-- A pseudo-Lipschitz function of degree d: f(u)² ≤ C (1 + Σ_t |u_t|^(2(d+1))). -/
lemma sq_pl_le {k d : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} (hf : Limits.PseudoLipschitz f L d) (u : Fin k → ℝ) :
    f u ^ 2 ≤ (|f 0| + |L|) ^ 2 * 2 ^ (2 * d + 1) * (1 + ∑ t, |u t| ^ (2 * (d + 1))) := by
  have hg := hf.growth u
  have h1 : f u ^ 2 ≤ (|f 0| + |L|) ^ 2 * (1 + ‖u‖) ^ (2 * (d + 1)) := by
    rw [← sq_abs, pow_mul', ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) hg 2
  have h2 : (1 + ‖u‖) ^ (2 * (d + 1)) ≤ 2 ^ (2 * d + 1) * (1 + ‖u‖ ^ (2 * (d + 1))) := by
    have := add_pow_le zero_le_one (norm_nonneg u) (2 * (d + 1))
    rwa [one_pow, show 2 * (d + 1) - 1 = 2 * d + 1 by omega] at this
  have h3 : ‖u‖ ^ (2 * (d + 1)) ≤ ∑ t, |u t| ^ (2 * (d + 1)) := Stab.norm_pow_le_sum u (by omega)
  calc f u ^ 2 ≤ (|f 0| + |L|) ^ 2 * (2 ^ (2 * d + 1) * (1 + ‖u‖ ^ (2 * (d + 1)))) :=
        h1.trans (mul_le_mul_of_nonneg_left h2 (sq_nonneg _))
    _ ≤ (|f 0| + |L|) ^ 2 * (2 ^ (2 * d + 1) * (1 + ∑ t, |u t| ^ (2 * (d + 1)))) := by gcongr
    _ = _ := by ring

/-- ms x^k is at most C (1 + Σ_t mom_{2(d+1)} G_t), for the first k G-vars of any weights. -/
lemma ms_xin_le (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (k : ℕ) :
    ∃ (C : ℝ) (d : ℕ), 0 ≤ C ∧ ∀ n (Ws : Idx M n → ℝ), ‖xin mat σ φ n k Ws‖ ^ 2 / n
      ≤ C * (1 + ∑ t : Fin k, mom (2 * (d + 1)) fun i => gvarsR mat σ φ n k Ws i t) := by
  obtain ⟨L, d, hpl⟩ := hφ k
  refine ⟨(|φ k 0| + |L|) ^ 2 * 2 ^ (2 * d + 1), d, by positivity, fun n Ws => ?_⟩
  set C := (|φ k 0| + |L|) ^ 2 * 2 ^ (2 * d + 1)
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Nat.cast_zero, div_zero]
    exact mul_nonneg (by positivity) (add_nonneg zero_le_one (sum_nonneg fun t _ => StableDeg.mom_nonneg _ _))
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsum : ‖xin mat σ φ n k Ws‖ ^ 2 ≤ ∑ i, C * (1 + ∑ t, |gvarsR mat σ φ n k Ws i t| ^ (2 * (d + 1))) := by
    simp only [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
    exact sum_le_sum fun i _ => sq_pl_le hpl _
  have e1 : ∀ t : Fin k, (mom (2 * (d + 1)) fun i => gvarsR mat σ φ n k Ws i t) * n
      = ∑ i, |gvarsR mat σ φ n k Ws i t| ^ (2 * (d + 1)) := fun t => by
    simp only [StableDeg.mom]
    exact div_mul_cancel₀ _ hn'.ne'
  have e2 : ∑ i, C * (1 + ∑ t, |gvarsR mat σ φ n k Ws i t| ^ (2 * (d + 1)))
      = C * (n + ∑ t, ∑ i, |gvarsR mat σ φ n k Ws i t| ^ (2 * (d + 1))) := by
    rw [← mul_sum, sum_add_distrib, sum_comm]
    simp
  rw [div_le_iff₀ hn']
  calc ‖xin mat σ φ n k Ws‖ ^ 2 ≤ _ := hsum
    _ = C * (n + ∑ t, ∑ i, |gvarsR mat σ φ n k Ws i t| ^ (2 * (d + 1))) := e2
    _ = C * (1 + ∑ t : Fin k, mom (2 * (d + 1)) fun i => gvarsR mat σ φ n k Ws i t) * n := by
      rw [mul_assoc C, add_mul, one_mul, sum_mul]
      simp only [e1]

variable (hL : Layered mat φ K) (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p)
include hL hφ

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

omit hL in
/-- The mean square of the input of instruction k of the coupled program is bounded in probability, given the
    moments of the earlier G-vars. -/
lemma bddInProb_ms_xin {k : ℕ} (hk : k < K)
    (ih : ∀ s : Fin K, (s : ℕ) < k → ∀ r : ℕ, r ≠ 0 →
      BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s) :
    BddInProb fun n W => ‖xin mat σ φ n k (scaled n (coupled mat σ φ K W))‖ ^ 2 / n := by
  obtain ⟨C, d, hC, hle⟩ := ms_xin_le (mat := mat) (σ := σ) hφ k
  refine Tight.mono (Eventually.of_forall fun n W => hle n _) (Tight.const_mul (Tight.add (tight_const 1)
    (Tight.sum univ fun t _ => ?_)) hC)
  have e : ∀ n (W : Idx M n → ℝ), (mom (2 * (d + 1)) fun i => gvarsR mat σ φ n k (scaled n (coupled mat σ φ K W)) i t)
      = mom (2 * (d + 1)) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i (Fin.castLE hk.le t) :=
    fun n W => by simp only [gvarsR_castLE mat σ φ n hk.le]
  simp only [e]
  exact ih (Fin.castLE hk.le t) (by simp) (d + 1) (Nat.succ_ne_zero d)

/-- One instruction: given the moments of the earlier G-vars, those of G-var k are bounded in probability. -/
lemma bddInProb_mom_step {k : ℕ} (hk : k < K)
    (ih : ∀ s : Fin K, (s : ℕ) < k → ∀ r : ℕ, r ≠ 0 →
      BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s)
    {r : ℕ} (hr : r ≠ 0) :
    BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i ⟨k, hk⟩ := by
  have hφm := measurable_of_pl hφ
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
  refine Tight.const_mul (tight_of_bad (bddInProb_ms_xin σ hφ hk ih) (fun n W => by positivity) r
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

/-- **Every empirical moment of every G-var of the coupled program is bounded in probability.** -/
theorem bddInProb_mom_coupled {r : ℕ} (hr : r ≠ 0) (s : Fin K) :
    BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i s := by
  have key : ∀ k (hk : k < K) {r : ℕ}, r ≠ 0 →
      BddInProb fun n W => mom (2 * r) fun i => gvarsR mat σ φ n K (scaled n (coupled mat σ φ K W)) i ⟨k, hk⟩ := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk r hr
      exact bddInProb_mom_step σ hL hφ hk (fun s hs _ hr' => ih s hs s.isLt hr') hr
  exact key s s.isLt hr

end TensorEngine.Programs.Univ.Haar
