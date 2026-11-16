/- NE⊗OR⊤ programs, clipping (P71 (4.4) for outer nonlinearities): the K-clipped kernel ψ^K reads every argument
   clipped to [-K, K] (`clipK`). It is Lipschitz with constant |L| (1 + 2K)^p and bounded by (|ψ 0| + |L|)(1 + K)^(p+1),
   and it differs from ψ by |L| (1 + 2‖x‖)^(p+1+s) / K^s for every s (`clipK_lip`, `clipK_abs_le`, `clipK_defect`). -/
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.Programs.Outer.Lang

open Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (clip)
/-- Coordinatewise clipping of a vector. -/
def clipV (K : ℝ) {m : ℕ} (u : Fin m → ℝ) : Fin m → ℝ := fun i => clip K (u i)

/-- Coordinatewise clipping of the joint argument (outer row, summed rows) of kernel b. -/
def clipJ (K : ℝ) {m r : ℕ} (x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) : (Fin m → ℝ) × (Fin r → Fin m → ℝ) :=
  (clipV K x.1, fun l => clipV K (x.2 l))

/-- The K-clipped kernels. -/
def clipK {r : ℕ → ℕ} (K : ℝ) (ψ : Kern r) : Kern r := fun b u w => ψ b (clipV K u) fun l => clipV K (w l)

section ClipNorms

variable {K : ℝ} {m r : ℕ}

lemma norm_clipV_sub (u v : Fin m → ℝ) : ‖clipV K u - clipV K v‖ ≤ ‖u - v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => by
    simpa [clipV, Real.norm_eq_abs] using (Limits.clip_lipschitz K (u i) (v i)).trans (by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - v) i)

lemma norm_clipV_le (hK : 0 ≤ K) (u : Fin m → ℝ) : ‖clipV K u‖ ≤ K := Limits.norm_clip_le hK u

lemma norm_sub_clipV (hK : 0 ≤ K) (u : Fin m → ℝ) : ‖u - clipV K u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => by
    simpa [clipV, Real.norm_eq_abs] using (Limits.abs_sub_clip_le K (u i) hK).trans (by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm u i)

lemma clipV_of_norm_le {u : Fin m → ℝ} (h : ‖u‖ ≤ K) : clipV K u = u :=
  funext fun i => Limits.clip_of_abs_le (by
    have := norm_le_pi_norm u i
    rw [Real.norm_eq_abs] at this
    exact this.trans h)

lemma norm_clipJ_sub (x y : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) : ‖clipJ K x - clipJ K y‖ ≤ ‖x - y‖ := by
  simp only [clipJ, Prod.norm_def, Prod.fst_sub, Prod.snd_sub]
  refine max_le_max (norm_clipV_sub _ _) ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun l => ?_)
  exact (norm_clipV_sub _ _).trans (norm_le_pi_norm (x.2 - y.2) l)

lemma norm_clipJ_le (hK : 0 ≤ K) (x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) : ‖clipJ K x‖ ≤ K := by
  simp only [clipJ, Prod.norm_def]
  exact max_le (norm_clipV_le hK _) ((pi_norm_le_iff_of_nonneg hK).2 fun l => norm_clipV_le hK _)

lemma norm_sub_clipJ (hK : 0 ≤ K) (x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) : ‖x - clipJ K x‖ ≤ ‖x‖ := by
  simp only [clipJ, Prod.norm_def, Prod.fst_sub, Prod.snd_sub]
  refine max_le_max (norm_sub_clipV hK _) ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun l => ?_)
  exact (norm_sub_clipV hK _).trans (norm_le_pi_norm x.2 l)

lemma clipJ_of_norm_le {x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)} (h : ‖x‖ ≤ K) : clipJ K x = x := by
  rw [Prod.norm_def] at h
  refine Prod.ext (clipV_of_norm_le (le_of_max_le_left h)) (funext fun l => clipV_of_norm_le ?_)
  exact (norm_le_pi_norm x.2 l).trans (le_of_max_le_right h)

end ClipNorms

section Kernel

variable {m r : ℕ} {Q : (Fin m → ℝ) × (Fin r → Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} {K : ℝ}

/-- The clipped kernel is Lipschitz with constant |L| (1 + 2K)^p. -/
lemma clipK_lip (hQ : PLn Q L p) (hK : 0 ≤ K) (x y : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) :
    |Q (clipJ K x) - Q (clipJ K y)| ≤ |L| * (1 + 2 * K) ^ p * ‖x - y‖ := by
  refine (hQ.abs _ _).trans ?_
  have h1 := norm_clipJ_le hK x
  have h2 := norm_clipJ_le hK y
  have h3 : (1 + ‖clipJ K x‖ + ‖clipJ K y‖) ^ p ≤ (1 + 2 * K) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith) p
  exact mul_le_mul (mul_le_mul_of_nonneg_left h3 (abs_nonneg L)) (norm_clipJ_sub x y) (norm_nonneg _)
    (by positivity)

/-- The clipped kernel is bounded. -/
lemma clipK_abs_le (hQ : PLn Q L p) (hK : 0 ≤ K) (x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) :
    |Q (clipJ K x)| ≤ (|Q 0| + |L|) * (1 + K) ^ (p + 1) :=
  (hQ.growth _).trans (by
    gcongr
    exact norm_clipJ_le hK x)

/-- **Clipping defect** (P71 (4.2)): |ψ(x) − ψ^K(x)| ≤ |L| (1 + 2‖x‖)^(p+1+s) / K^s for K ≥ 1. -/
lemma clipK_defect (hQ : PLn Q L p) (hK : 1 ≤ K) (s : ℕ) (x : (Fin m → ℝ) × (Fin r → Fin m → ℝ)) :
    |Q x - Q (clipJ K x)| ≤ |L| * (1 + 2 * ‖x‖) ^ (p + 1 + s) / K ^ s := by
  have hK0 : 0 < K := by linarith
  have hx := norm_nonneg x
  rcases le_or_gt ‖x‖ K with h | h
  · rw [clipJ_of_norm_le h, sub_self, abs_zero]
    positivity
  have h1 := hQ.abs x (clipJ K x)
  have hc : ‖clipJ K x‖ ≤ ‖x‖ := (norm_clipJ_le hK0.le x).trans h.le
  have hb : (1 + ‖x‖ + ‖clipJ K x‖) ^ p * ‖x - clipJ K x‖ ≤ (1 + 2 * ‖x‖) ^ (p + 1) := by
    rw [pow_succ]
    exact mul_le_mul (pow_le_pow_left₀ (by positivity) (by linarith) p)
      ((norm_sub_clipJ hK0.le x).trans (by linarith)) (norm_nonneg _) (by positivity)
  have hs : 1 ≤ (1 + 2 * ‖x‖) ^ s / K ^ s := by
    rw [le_div_iff₀ (pow_pos hK0 s), one_mul]
    exact pow_le_pow_left₀ hK0.le (by linarith) s
  calc |Q x - Q (clipJ K x)| ≤ |L| * ((1 + ‖x‖ + ‖clipJ K x‖) ^ p * ‖x - clipJ K x‖) := by
        rw [← mul_assoc]
        exact h1
    _ ≤ |L| * (1 + 2 * ‖x‖) ^ (p + 1) * 1 := by
        rw [mul_one]
        exact mul_le_mul_of_nonneg_left hb (abs_nonneg L)
    _ ≤ |L| * (1 + 2 * ‖x‖) ^ (p + 1) * ((1 + 2 * ‖x‖) ^ s / K ^ s) := by gcongr
    _ = _ := by
        rw [pow_add]
        ring

end Kernel

end TensorEngine.Programs.Outer
