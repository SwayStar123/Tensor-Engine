/- NE⊗OR⊤ master theorem for programs that use every matrix in one orientation (forward only, or transposed only),
   with no rank or moment hypothesis: the registers have bounded mean squares once the earlier G-vars have bounded
   moments, so `NoRank.momBdd_oneOrientation` gives bounded G-var moments by induction over the lines, and
   `master_of_momBdd` applies. -/
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.Programs.Outer.Master

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Outer

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {r : ℕ → ℕ} {ψ : Kern r}

/-- A pseudo-Lipschitz kernel is measurable. -/
lemma KernPL.meas (hψ : KernPL r ψ) : KernMeas r ψ := fun b =>
  (hψ b).choose_spec.choose_spec.continuous.measurable

/-- Register k has a bounded mean square once the G-vars of the first k lines have bounded moments. -/
lemma reg_ms_bdd (hψ : KernPL r ψ) {k : ℕ} (hB : NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n k Ws) :
    Stab.BddInProb fun n Ws => Stab.ms (GenX.xin (xO r ψ σ) (exG mat tr σ r ψ n k Ws) k) := by
  obtain ⟨L, p, hc⟩ := hψ k
  set C := |ψ k 0 0| + |L|
  have hR := momBdd_rows hψ hB k le_rfl
  have hM := ((tight_momA hR (p + 1)).pow (fun _ _ => momA_nonneg _ _) (2 * r k)).mul (tight_momA hR (2 * p + 2))
    fun _ _ => momA_nonneg _ _
  refine Tight.mono (Eventually.of_forall fun n Ws => ?_) (hM.const_mul (by positivity : (0 : ℝ) ≤ σ k ^ 2 * C ^ 2))
  set G := exG mat tr σ r ψ n k Ws
  set m := momA (p + 1) (row r ψ G k le_rfl)
  have hα : ∀ α, (σ k * reg r ψ G k α) ^ 2
      ≤ σ k ^ 2 * C ^ 2 * m ^ (2 * r k) * (1 + ‖row r ψ G k le_rfl α‖) ^ (2 * p + 2) := fun α => by
    have h := reg_abs_le hc G le_rfl α
    have h2 : reg r ψ G k α ^ 2 ≤ (C * (1 + ‖row r ψ G k le_rfl α‖) ^ (p + 1) * m ^ r k) ^ 2 := by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) h 2
    calc (σ k * reg r ψ G k α) ^ 2 = σ k ^ 2 * reg r ψ G k α ^ 2 := by ring
      _ ≤ σ k ^ 2 * (C * (1 + ‖row r ψ G k le_rfl α‖) ^ (p + 1) * m ^ r k) ^ 2 := by gcongr
      _ = σ k ^ 2 * C ^ 2 * m ^ (2 * r k) * (1 + ‖row r ψ G k le_rfl α‖) ^ (2 * p + 2) := by ring
  rw [xin_xO _ _ le_rfl]
  unfold Stab.ms
  calc (∑ α, (σ k * reg r ψ G k α) ^ 2) / n
      ≤ (∑ α, σ k ^ 2 * C ^ 2 * m ^ (2 * r k) * (1 + ‖row r ψ G k le_rfl α‖) ^ (2 * p + 2)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun α _ => hα α) (Nat.cast_nonneg n)
    _ = σ k ^ 2 * C ^ 2 * (m ^ (2 * r k) * momA (2 * p + 2) (row r ψ G k le_rfl)) := by
        rw [← mul_sum, momA]
        ring

/-- **One orientation per matrix: bounded G-var moments**, for pseudo-Lipschitz kernels, no other hypothesis. -/
theorem momBdd_oneOrientation (hψ : KernPL r ψ) {K : ℕ}
    (hone : ∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) :
    NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n K Ws := by
  induction K using Nat.strong_induction_on with
  | _ K ih =>
  exact NoRank.momBdd_oneOrientation mat tr (xO r ψ σ) (meas_xO σ hψ.meas) K hone fun k hk =>
    reg_ms_bdd hψ (ih k hk fun u j huj hj => hone u j huj (hj.trans hk))

/-- **NE⊗OR⊤ master theorem, one orientation per matrix** (in probability, every degree, outer nonlinearities of
    every order, no rank or moment hypothesis): every pseudo-Lipschitz average of the ket rows (g_α, h_α) converges
    in probability to its expectation under the limit ket. -/
theorem master_oneOrientation (hψ : KernPL r ψ) {K : ℕ}
    (hone : ∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) :
    LawConv (fun n => matsLaw M n) (exRows mat tr σ r ψ K) (ket mat tr σ r ψ K K) :=
  (master_of_momBdd hψ (momBdd_oneOrientation hψ hone)).2.2

end TensorEngine.Programs.Outer
