import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.Programs.Outer.MomBdd

open Filter Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The moment and input kernels of the interleaved program read projections of the joint arguments. -/
theorem Outer.kernPL_kernM (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) :
    Outer.KernPL Outer.ordM (Outer.kernM φ ψ) := by
  sorry

/-- P71 Proposition 9 and Corollary 10 give the square moment bound used by TP3 [A:215-227]. -/
theorem NoRank.netsor_moment_mom_bdd_jointPL (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    NoRank.MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have hB := Outer.momBdd_xO (mat := Outer.matM mat) (tr := Outer.trM tr) (σ := Outer.sigM σ)
    (Outer.kernPL_kernM φ ψ hφ hψ) (2 * K)
  intro q
  refine Tight.mono (Eventually.of_forall fun n Ws => div_le_div_of_nonneg_right
    (sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) ?_ q) (Nat.cast_nonneg n)) (hB q)
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
  intro b
  let odd : Fin (2 * K) := ⟨2 * (b : ℕ) + 1, by omega⟩
  let row : Fin (2 * K) → ℝ := GenX.gvarsT (Outer.matM mat) (Outer.trM tr)
    (Outer.xO Outer.ordM (Outer.kernM φ ψ) (Outer.sigM σ)) n (2 * K) Ws i
  -- Both programs use the same draw, so column b is exactly the odd entry of the embedded row.
  have hcol : row odd = GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i b :=
    Outer.gvarsT_embed mat tr σ φ ψ Ws (b : ℕ) odd.isLt b.isLt i
  calc
    _ = ‖row odd‖ := congrArg (fun x : ℝ => ‖x‖) hcol.symm
    _ ≤ ‖row‖ := norm_le_pi_norm row odd

end TensorEngine.Programs
