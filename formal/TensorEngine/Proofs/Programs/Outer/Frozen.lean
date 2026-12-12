/- NE⊗OR⊤ programs: the frozen program (registers replaced by the frozen registers `frz`) is a jointly
   pseudo-Lipschitz moment-free NETSOR⊤ program, so it obeys the master theorem at every stage, with no rank
   hypothesis (`GenX.good_frozen_of_jointPL`), for its G-vars and its ket rows (g, H(g)) (`frozen_ket`). -/
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Outer.Limit

open MeasureTheory ProbabilityTheory Filter Topology

open TensorEngine.Programs.GenX.NonSmooth (psi0)

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Kern r)

/-- The input map of the frozen program (horizon K): x̃^a = σ_a H_a(g^(<a)) for a < K. -/
def phiFz (K : ℕ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := phiMF (trunc (frz mat tr σ r ψ K) K)

variable {mat tr σ r ψ}

lemma phiFrozen_phiFz (K : ℕ) : GenX.phiFrozen mat tr σ (phiFz mat tr σ r ψ K) psi0 K = phiFz mat tr σ r ψ K := by
  funext a m u
  unfold GenX.phiFrozen phiFz phiMF trunc
  split_ifs <;> rfl

lemma zG_phiFz {K k : ℕ} (hk : k ≤ K) :
    GenX.zG mat tr σ (phiFz mat tr σ r ψ K) k (GenX.thetaStarG mat tr σ (phiFz mat tr σ r ψ K) psi0 K k)
      = zRow mat tr σ K k (frz mat tr σ r ψ K) :=
  zRow_congr K fun _ ha => trunc_eq (ha.trans_le hk)

/-- **The frozen program obeys the master theorem at every stage k ≤ K**, with the limit row map `zRow`. -/
theorem frozen_good (hψ : KernPL r ψ) {K k : ℕ} (hk : k ≤ K) :
    GenX.Good (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ (phiFz mat tr σ r ψ K) psi0) n k Ws)
      (zRow mat tr σ K k (frz mat tr σ r ψ K)) := by
  have hJ : GenX.JointPL (phiFz mat tr σ r ψ K) :=
    jointPL_phiMF _ (pl_trunc fun a _ => frz_pl r ψ hψ K a)
  have h0 : GenX.JointPL psi0 := jointPL_psi0
  rw [← phiFrozen_phiFz] at hJ
  have h := GenX.good_frozen_of_jointPL mat tr σ (φ := phiFz mat tr σ r ψ K) (ψ := psi0) h0 hJ hk
  rw [phiFrozen_phiFz, zG_phiFz hk] at h
  exact h

/-- The frozen ket: every pseudo-Lipschitz average of the frozen rows (g_α, H(g_α)) ∈ ℝ^(K + K) converges in
    probability to its expectation under the limit ket (Z, H(Z)). -/
theorem frozen_ket (hψ : KernPL r ψ) (K : ℕ) (f : (Fin (K + K) → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : CvP (fun n => matsLaw M n)
      (fun n Ws => (∑ i, f (rowF (frz mat tr σ r ψ K) K
        (GenX.gvarsT mat tr (GenX.xM σ (phiFz mat tr σ r ψ K) psi0) n K Ws i))) / n)
      (∫ ξ, f (rowF (frz mat tr σ r ψ K) K (zRow mat tr σ K K (frz mat tr σ r ψ K) ξ)) ∂(stdPi K)) := by
  obtain ⟨L', p', h⟩ := StableDeg.pl_comp_Z (coordPL_rowF fun a _ => frz_pl r ψ hψ K a) hf
  intro ε hε
  exact (frozen_good hψ le_rfl).2 (fun u => f (rowF (frz mat tr σ r ψ K) K u)) L' p' h ε hε

end TensorEngine.Programs.Outer
