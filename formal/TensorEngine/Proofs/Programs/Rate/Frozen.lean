/- The frozen program (moments replaced by their limits, `phiFrozen`) obeys the master theorem with bad events in a
   rate ideal I at every stage (`good_frozen_I`): it is moment-free, hence its degenerate uses are rank stable for
   every I (`rankStableI_of_degMomentFree`), and `netsorGenM_master_I` applies. Consequences: the frozen moment
   averages converge to the limit moments (`frozen_mom_I`) and so do the weight averages the stability estimates
   use (`frozen_weights_I`). The in-probability `good_frozen_of_jointPL`, `good_frozen`, `frozen_mom_lln` are the
   instances I = `ProbRate`. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.Programs.Rate.Rank

open MeasureTheory

noncomputable section

namespace TensorEngine.Rate

open Limits (PseudoLipschitz pseudoLipschitz_one_add_norm_pow)
open Programs (Idx matsLaw stdPi)
open Programs.GenX (JointPL gvarsT xM zG thetaStarG momStar pg phiFrozen psiFrozen momentFree_phiFrozen pg_star4_eq
  thetaStar_frozen zG_frozen thetaStar_psiFrozen phiFrozen_psiFrozen jointPL_of_pl jointPL_phiFrozen_of_pl
  degMomentFree_of_momentFree)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ENNReal) → Prop}

/-- The width-indexed array G obeys the master theorem with limit row map Z under the law `P` of the matrices
    (default Gaussian), with bad events in I: the limit row map has pseudo-Lipschitz coordinates and averages of
    every pseudo-Lipschitz test function converge to their Gaussian expectation. `GoodI ProbRate` is
    `Programs.GenX.Good`. -/
def GoodI (I : (ℕ → ENNReal) → Prop) {k j : ℕ} (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (Z : (Fin j → ℝ) → Fin k → ℝ) (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  (∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) ∧
  ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    CvI I P (fun n Ws => (∑ i, f (G n Ws i)) / n) (∫ ξ, f (Z ξ) ∂(stdPi j))

/-- **The frozen program obeys the master theorem at every stage with bad events in I**, for any jointly
    pseudo-Lipschitz frozen program. -/
theorem good_frozen_I_of_jointPL {s : ℕ} (hI : RateIdeal I s) (hψ : JointPL ψ) {K : ℕ}
    (hφF : JointPL (phiFrozen mat tr σ φ ψ K)) {k : ℕ} (hk : k ≤ K) :
    GoodI I (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) := by
  have hOK := pivotsOKI_of_rankStableI mat tr σ
    (rankStableI_of_degMomentFree mat tr σ hI.zero hφF hψ
      (degMomentFree_of_momentFree mat tr σ _ ψ (momentFree_phiFrozen mat tr σ φ ψ K) K)) k
  have h4 : ∀ b < k, pg (thetaStarG mat tr σ φ ψ K k) 4 b b = momStar mat tr σ φ ψ K b := fun b hb =>
    pg_star4_eq mat tr σ φ ψ hb
  have hZ := zG_frozen mat tr σ φ ψ hk _ h4
  have hT := thetaStar_frozen mat tr σ φ ψ k hk
  refine ⟨fun c => ?_, fun f L p hf ε hε => ?_⟩
  · obtain ⟨L, p, h⟩ := (Programs.GenX.locPL_stGM mat tr σ _ hφF k (thetaStarG mat tr σ φ ψ K k) c 0).pl_at
    refine ⟨L, p, fun u v => ?_⟩
    have := h u v
    rw [← hZ]
    exact this
  · have h := netsorGenM_master_I mat tr σ hI hφF hψ hk hOK f L p hf ε hε
    rw [hT, hZ] at h
    exact h

/-- The frozen program obeys the master theorem at every stage with bad events in I, for nonlinearities
    pseudo-Lipschitz in the row at the limit moments (no joint regularity in the moments). -/
theorem good_frozen_I {s : ℕ} (hI : RateIdeal I s) {K : ℕ}
    (hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p)
    (hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p)
    {k : ℕ} (hk : k ≤ K) :
    GoodI I (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) := by
  have hψF : JointPL (psiFrozen mat tr σ φ ψ K) := jointPL_of_pl (P := (· ≤ K)) hψP
  have hφF : JointPL (phiFrozen mat tr σ φ (psiFrozen mat tr σ φ ψ K) K) := by
    rw [phiFrozen_psiFrozen]
    exact jointPL_phiFrozen_of_pl mat tr σ hφP
  have h := good_frozen_I_of_jointPL mat tr σ hI hψF hφF hk
  rw [phiFrozen_psiFrozen, thetaStar_psiFrozen mat tr σ φ ψ hk] at h
  exact h

/-- The frozen moment averages converge to the limit moments with bad events in I, under any law `P`, when the frozen
    arrays are good under `P` and the moment integrand is pseudo-Lipschitz at the limit moments. -/
lemma frozen_mom_I {K b : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}
    (hG : GoodI I (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b)) P)
    (hψ : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p) :
    CvI I P (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b) := by
  obtain ⟨L, p, h⟩ := hψ
  have hm : ∫ ξ, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b) = momStar mat tr σ φ ψ K b := by
    show _ = ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)
    congr 1
    funext ξ
    congr 2
    funext c
    exact (pg_star4_eq mat tr σ φ ψ c.isLt).symm
  have := hG.2 _ L p h
  rwa [hm] at this

/-- The weight averages of the frozen rows converge with bad events in I: (1/n) Σ_i (1 + ‖F_i‖)^(q+1) and
    (1/n) Σ_i ‖F_i‖² (sup norms), F the frozen G-vars at a stage k ≤ K, to their limit-row expectations. -/
theorem frozen_weights_I {s : ℕ} (hI : RateIdeal I s) {K : ℕ}
    (hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p)
    (hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p)
    {k : ℕ} (hk : k ≤ K) :
    (∀ q : ℕ, CvI I (fun n => matsLaw M n) (fun n Ws =>
        (∑ i, (1 + ‖gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i‖) ^ (q + 1)) / n)
      (∫ ξ, (1 + ‖zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ‖) ^ (q + 1) ∂(stdPi k))) ∧
    CvI I (fun n => matsLaw M n) (fun n Ws =>
        (∑ i, ‖gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i‖ ^ 2) / n)
      (∫ ξ, ‖zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ‖ ^ 2 ∂(stdPi k)) := by
  have hG := good_frozen_I mat tr σ hI hφP hψP hk
  exact ⟨fun q => hG.2 (fun u => (1 + ‖u‖) ^ (q + 1)) _ _ (pseudoLipschitz_one_add_norm_pow q),
    hG.2 (fun u => ‖u‖ ^ 2) _ _ Programs.Stab.pseudoLipschitz_normSq⟩

end TensorEngine.Rate
