/- Non-vacuity of the sublayer-stack theorem: a NON-TRIVIAL sublayer meeting the four bounds at every width and depth. The
   "norm-only" sublayer b(x) = c rmsnorm_eps(x), whose prop change is c (rmsnorm(x + v) - rmsnorm(x)) and whose shared and
   local changes are zero, has output ms <= c² (F = c²), U0 = U1 = 0 and the prop Lipschitz constant Λ = 4 c² / eps
   (`ms_rmsnorm_change`), along EVERY trajectory. With the multiplier k = 1/L (alpha = 1) the conclusion of
   `substack_ss_uniform` holds for every n and every depth L >= 1 with the same constant: the hypotheses are satisfiable on a
   ray where width and depth grow. (The sublayer is nonlinear and nonzero; it is not attention.) -/
import TensorEngine.Proofs.TrainedDeep.BasicClaims
import TensorEngine.Proofs.TrainedStack.SubStack

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-- The norm-only sublayer. -/
noncomputable def normSub (n : ℕ) (eps c : ℝ) : Sub n :=
  { b := fun x i => c * Ops.rmsnorm eps x i
    db := fun x v ch i =>
      if ch = 2 then c * (Ops.rmsnorm eps (fun j => x j + v j) i - Ops.rmsnorm eps x i) else 0 }

theorem normSub_db_zero {n : ℕ} (eps c : ℝ) (x v : Fin n → ℝ) : (normSub n eps c).db x v 0 = fun _ => 0 := by
  funext i; simp [normSub]

theorem normSub_db_one {n : ℕ} (eps c : ℝ) (x v : Fin n → ℝ) : (normSub n eps c).db x v 1 = fun _ => 0 := by
  funext i; simp [normSub]

theorem normSub_db_two {n : ℕ} (eps c : ℝ) (x v : Fin n → ℝ) :
    (normSub n eps c).db x v 2 = fun i => c * (Ops.rmsnorm eps (fun j => x j + v j) i - Ops.rmsnorm eps x i) := by
  funext i; simp [normSub]

theorem normSub_ok {n : ℕ} {eps : ℝ} (heps : 0 < eps) (c k : ℝ) (x0 s0 : Fin n → ℝ) (l : ℕ) :
    SubOK (fun _ => normSub n eps c) k x0 s0 (c ^ 2) 0 0 (c ^ 2 * (4 / eps)) l := by
  have hc : 0 ≤ c ^ 2 := sq_nonneg c
  set x := subx (fun _ => normSub n eps c) k x0 s0 l with hx
  set s := subs (fun _ => normSub n eps c) k x0 s0 l with hs
  refine ⟨?_, ?_, ?_, ?_⟩
  · show ms n (fun i => c * Ops.rmsnorm eps x i) ≤ c ^ 2
    rw [ms_smul]
    nlinarith [ms_rmsnorm_le n eps heps.le x]
  · show ms n ((normSub n eps c).db x s 0) ≤ 0
    rw [normSub_db_zero, ms_zero']
  · show ms n ((normSub n eps c).db x s 1) ≤ 0
    rw [normSub_db_one, ms_zero']
  · show ms n ((normSub n eps c).db x s 2) ≤ c ^ 2 * (4 / eps) * ms n s
    rw [normSub_db_two, ms_smul]
    have := ms_rmsnorm_change n eps heps x s
    nlinarith

/-- **The sublayer-stack theorem has instances at every width and depth**: the norm-only sublayer at the multiplier
    k = 1/L satisfies all hypotheses of `substack_ss_uniform` with c1 = c² 4/eps, c2 = 0, S0 the Gronwall bound. -/
theorem substack_normSub (n : ℕ) (L : ℕ) (hL : 0 < L) {eps : ℝ} (heps : 0 < eps) (c : ℝ) (x0 s0 : Fin n → ℝ) :
    ∀ j ≤ L, ms n (subs (fun _ => normSub n eps c) (1 / (L : ℝ)) x0 s0 j) ≤
      (4 * ms n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (4 / eps))) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hΛ : 0 ≤ c ^ 2 * (4 / eps) := by positivity
  refine substack_ss_uniform (fun _ => normSub n eps c) (1 / (L : ℝ)) x0 s0 (F := c ^ 2) (U0 := 0) (U1 := 0)
    (Λ := c ^ 2 * (4 / eps)) (c1 := c ^ 2 * (4 / eps)) (c2 := 0)
    (S0 := (4 * ms n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (4 / eps)))) L hL le_rfl le_rfl hΛ ?_ ?_ le_rfl
    (fun l hl _ => normSub_ok heps c _ x0 s0 l)
  · have : (1 / (L : ℝ)) ^ 2 * (L : ℝ) ^ 2 = 1 := by field_simp
    rw [this, one_mul]
  · simp

end TensorEngine.Rules.TrainedDeep
