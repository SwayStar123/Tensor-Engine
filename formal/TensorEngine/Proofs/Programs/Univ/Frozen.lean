/- The frozen route under non-Gaussian entries (task 41): the NETSOR⊤+ master theorem for mean-square stable
   nonlinearities (`GenX.master_frozen_of_good`) holds under `mixLaw μ S` for a standardised sub-Gaussian μ and
   any S. The operator-norm bound is `opNormBound_mixLaw`. The frozen program is a moment-free NETSOR⊤ program
   (`gvarsT_xM_momentFree`), so its arrays are good under `mixLaw μ S` with the Gaussian limit: the master theorem
   under the mixed law (`master_univ_mix`) and the Gaussian one (`netsorGen_master_free`) give the same limit, which
   `good_of_same_limit` identifies with the limit row map of `good_frozen`. -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.InProb.Prob
import TensorEngine.Proofs.Programs.Univ.General

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-- The G-vars of a program that ignores the moments are those of the general NETSOR⊤ program, whatever ψ is. -/
theorem gvarsT_xM_momentFree {φ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : GenX.MomentFree φ')
    (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (n k : ℕ) :
    GenX.gvarsT mat tr (GenX.xM σ φ' ψ) n k = gvarsT mat tr σ (fun a u => φ' a 0 u) n k := by
  have hx : (fun {n} => GenX.xM σ φ' ψ (n := n)) = fun {n} => GenX.xM σ (phiMF fun a u => φ' a 0 u) psi0 (n := n) := by
    funext n a G j
    exact congrArg (σ a * ·) (hφ a _ 0 _)
  rw [hx]
  exact (gvarsT_eq_genX mat tr σ _ n k).symm

/-- Arrays that converge to the same limit under `P` as under the Gaussian law, and are good under the latter, are
    good under `P`. -/
theorem good_of_same_limit {k j : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {Z : (Fin j → ℝ) → Fin k → ℝ} {P : (n : ℕ) → Measure (Idx M n → ℝ)} [∀ n, IsProbabilityMeasure (P n)]
    (hG : GenX.Good G Z) (r : ((Fin k → ℝ) → ℝ) → ℝ)
    (hP : ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvP P (fun n Ws => (∑ i, f (G n Ws i)) / n) (r f))
    (hM : ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, f (G n Ws i)) / n) (r f)) : GenX.Good G Z P := by
  refine ⟨hG.1, fun f L p hf => ?_⟩
  have h : ∫ ξ, f (Z ξ) ∂(stdPi j) = r f :=
    le_antisymm (InProb.le_of_toConst (hG.2 f L p hf) (hM f L p hf) fun _ _ => le_rfl)
      (InProb.le_of_toConst (hM f L p hf) (hG.2 f L p hf) fun _ _ => le_rfl)
  rw [h]
  exact hP f L p hf

variable {μ : Measure ℝ} {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℕ}

/-- The frozen program's inputs are PolySmooth when the program's are at the limit moments. -/
theorem polySmooth_phiFrozen (hPS : ∀ k < K, PolySmooth (φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c)))
    (a : ℕ) : PolySmooth fun u => GenX.phiFrozen mat tr σ φ ψ K a 0 u := by
  unfold GenX.phiFrozen
  split_ifs with h
  · exact hPS a h
  · exact polySmooth_const 0

/-- **The frozen program's arrays are good under `mixLaw μ S`**, with the Gaussian limit row map. -/
theorem good_frozen_univ (hμ : Std μ) (hs : SubG μ) (S : Finset (Fin M))
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c))
    (hPS : ∀ k < K, PolySmooth (φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))) {k : ℕ} (hk : k ≤ K) :
    GenX.Good (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (GenX.zG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k)) (fun n => mixLaw μ S n) := by
  have := hμ.prob
  have hφ0 := polySmooth_phiFrozen mat tr σ hPS
  have hGe : (fun n (Ws : Idx M n → ℝ) => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      = fun n Ws => gvarsT mat tr σ (fun a u => GenX.phiFrozen mat tr σ φ ψ K a 0 u) n k Ws :=
    funext fun n => gvarsT_xM_momentFree mat tr σ (GenX.momentFree_phiFrozen mat tr σ φ ψ K) ψ n k
  rw [hGe]
  refine good_of_same_limit (hGe ▸ GenX.good_frozen mat tr σ hφS hψS hk)
    (fun f => ∫ ξ, f (zG mat tr σ (fun a u => GenX.phiFrozen mat tr σ φ ψ K a 0 u) k
      (thetaStarG mat tr σ (fun a u => GenX.phiFrozen mat tr σ φ ψ K a 0 u) k k) ξ) ∂(stdPi k))
    (fun f L p hf ε hε => master_univ_mix hμ hs.integrable_abs_pow S mat tr σ _ hφ0 k f L p hf ε hε)
    fun f L p hf ε hε => netsorGen_master_free mat tr σ _ (fun a => polySmooth_pseudoLipschitz (hφ0 a)) k f L p hf ε hε

/-- **Master theorem for mean-square stable NETSOR⊤+ programs under non-Gaussian matrices**: the matrices in S have
    iid standardised sub-Gaussian entries, the others are Gaussian, and the program's inputs are PolySmooth at the
    limit moments. The conclusions and the limit are those of the Gaussian `netsorGenM_master_frozen`. -/
theorem master_frozen_univ (hμ : Std μ) (hs : SubG μ) (S : Finset (Fin M))
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c))
    (hPS : ∀ k < K, PolySmooth (φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |(∑ i, f (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => mixLaw μ S n {Ws | ε ≤ |GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b
          - GenX.momStar mat tr σ φ ψ K b|}) atTop (𝓝 0)) := by
  have := hμ.prob
  obtain ⟨c, hc⟩ := hs
  exact GenX.master_frozen_of_good mat tr σ (fun n => mixLaw μ S n) (opNormBound_mixLaw hc S) hφS hψS
    fun k hk => good_frozen_univ mat tr σ hμ ⟨c, hc⟩ S hφS hψS hPS hk

end TensorEngine.Programs.Univ
