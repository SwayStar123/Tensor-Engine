/- Non-vacuity of the sublayer-stack theorem: a NON-TRIVIAL sublayer meeting the four bounds at every width, length and
   depth. The "norm-only" sublayer b(x) = c rmsnorm_eps(x) per token, whose prop change is c (rmsnorm(x + v) - rmsnorm(x))
   and whose shared and local changes are zero, has output mxs <= c² (F = c²), U0 = U1 = 0 and the prop Lipschitz constant
   Λ = c² / eps (`ms_rmsnorm_change`), along EVERY trajectory. With the multiplier k = 1/L (alpha = 1) the conclusion of
   `substack_ss_uniform` holds for every n, T and depth L >= 1 with the same constant. -/
import TensorEngine.Proofs.TrainedDeep.BasicClaims
import TensorEngine.Proofs.TrainedStack.SubStack

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-- The norm-only sublayer, per token. -/
noncomputable def normSub (T n : ℕ) (eps c : ℝ) : Sub T n :=
  { b := fun x i a => c * Ops.rmsnorm eps (x i) a
    db := fun x v ch i a =>
      if ch = 2 then c * (Ops.rmsnorm eps (fun j => x i j + v i j) a - Ops.rmsnorm eps (x i) a) else 0 }

theorem normSub_ok {T n : ℕ} {eps : ℝ} (heps : 0 < eps) (c k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (l : ℕ) :
    SubOK (fun _ => normSub T n eps c) k x0 s0 (c ^ 2) 0 0 (c ^ 2 * (1 / eps)) l := by
  have hc : 0 ≤ c ^ 2 := sq_nonneg c
  set x := subx (fun _ => normSub T n eps c) k x0 s0 l
  set s := subs (fun _ => normSub T n eps c) k x0 s0 l
  have hz : ∀ ch : Fin 3, ch ≠ 2 → mxs T n ((normSub T n eps c).db x s ch) ≤ 0 := fun ch hch => by
    refine mxs_le (fun i => le_of_eq ?_) le_rfl
    have : (normSub T n eps c).db x s ch i = fun _ => 0 := by funext a; simp [normSub, hch]
    rw [this, ms_zero']
  refine ⟨mxs_le (fun i => ?_) hc, hz 0 (by decide), hz 1 (by decide), mxs_le (fun i => ?_) (by
    have := mxs_nonneg s; positivity)⟩
  · show ms n (fun a => c * Ops.rmsnorm eps (x i) a) ≤ c ^ 2
    rw [ms_smul]
    nlinarith [ms_rmsnorm_le n eps heps.le (x i)]
  · show ms n (fun a => if (2 : Fin 3) = 2 then c * (Ops.rmsnorm eps (fun j => x i j + s i j) a
      - Ops.rmsnorm eps (x i) a) else 0) ≤ c ^ 2 * (1 / eps) * mxs T n s
    simp only [if_true]
    rw [ms_smul]
    have h1 := ms_rmsnorm_change n eps heps (x i) (s i)
    have h2 := mul_le_mul_of_nonneg_left (ms_le_mxs s i) (by positivity : (0 : ℝ) ≤ 1 / eps)
    calc
      _ ≤ c ^ 2 * (1 / eps * ms n (s i)) := mul_le_mul_of_nonneg_left h1 hc
      _ ≤ c ^ 2 * (1 / eps * mxs T n s) := mul_le_mul_of_nonneg_left h2 hc
      _ = _ := by ring

/-- At positive epsilon the real norm-only sublayer verifies the uniform stream-change bound at k = 1/L.
    Positive length and width and a nonzero c give a nonlinear, nonzero sublayer.
    The exponential factor is controlled when c² / eps is bounded at the relevant scale. -/
theorem substack_normSub (T n : ℕ) (L : ℕ) (hL : 0 < L) {eps : ℝ} (heps : 0 < eps) (c : ℝ) (x0 s0 : Fin T → Fin n → ℝ) :
    ∀ j ≤ L, mxs T n (subs (fun _ => normSub T n eps c) (1 / (L : ℝ)) x0 s0 j) ≤
      (4 * mxs T n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (1 / eps))) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hΛ : 0 ≤ c ^ 2 * (1 / eps) := by positivity
  refine substack_ss_uniform (fun _ => normSub T n eps c) (1 / (L : ℝ)) x0 s0 (F := c ^ 2) (U0 := 0) (U1 := 0)
    (Λ := c ^ 2 * (1 / eps)) (c1 := c ^ 2 * (1 / eps)) (c2 := 0)
    (S0 := (4 * mxs T n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (1 / eps)))) L hL le_rfl le_rfl hΛ ?_ ?_ le_rfl
    (fun l _ _ => normSub_ok heps c _ x0 s0 l)
  · have : (1 / (L : ℝ)) ^ 2 * (L : ℝ) ^ 2 = 1 := by field_simp
    rw [this, one_mul]
  · simp

end TensorEngine.Rules.TrainedDeep
