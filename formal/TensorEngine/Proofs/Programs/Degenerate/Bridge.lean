/- Resampling and the rank-free master theorem for row-wise inputs. -/
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.General.Instance

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Exact resampling with arbitrary matrix reuse and transposition. -/
theorem resampleGen_law {n : ℕ} (hφ : ∀ k, Measurable (φ k)) (k : ℕ) :
    (matsLaw M n).map (gvarsT mat tr σ φ n k) = (Limits.weightLaw n k).map (resGen mat tr σ φ k) := by
  rw [gvarsT_eq_rowX]
  exact GenX.resampleGen_law mat tr (rowX σ φ) (meas_rowX hφ) k

lemma momentFree_phiMF : GenX.MomentFree (phiMF φ) := fun _ _ _ _ => rfl

lemma jointPL_phiMF (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) : GenX.JointPL (phiMF φ) := by
  intro a
  obtain ⟨L, p, h⟩ := hφ a
  have : GenX.Plx fun v : Fin (a + a) → ℝ => φ a (fun c => v (Fin.natAdd a c)) :=
    LocPL.comp_pl h (F := fun c _ v => v (Fin.natAdd a c)) fun c => GenX.plx_coord _
  exact this.pl

lemma jointPL_psi0 : GenX.JointPL psi0 := fun a =>
  ⟨0, 0, fun u u' => by simp [psi0]⟩

/-- **Master theorem for general NETSOR⊤ programs, no nondegeneracy hypothesis.** -/
theorem netsorGen_master_free (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (K : ℕ) :
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n
          - ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have hMF := momentFree_phiMF φ
  have hφ' := jointPL_phiMF φ hφ
  have hOK := GenX.pivotsOK_of_rankStable mat tr σ
    (GenX.rankStableG_of_momentFree mat tr σ hφ' jointPL_psi0 hMF K) K
  simp_rw [gvarsT_eq_genX mat tr σ φ]
  exact GenX.netsorGenM_master_deg mat tr σ hφ' jointPL_psi0 le_rfl hOK ψ L p hψ ε hε

end TensorEngine.Programs
