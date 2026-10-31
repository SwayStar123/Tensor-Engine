/- The mean-square stable route (`MsStab` / `AvgStab`) at every test degree.

   `StableDeg.stable_master_degree` makes degree p equivalent to empirical uniform integrability of the (p+1)-th powers
   of the executed rows. Bounded empirical moments of every order imply the (weak) tail condition at every degree
   (`weakTailUI_of_momBdd`), so `stable_master_all_degrees`: stable programs with bounded moments obey the master
   theorem at every degree. Without transposes the moments are bounded automatically (`momBdd_noTr`), once the executed
   inputs have bounded mean squares; under the stable hypotheses these are close in mean square to the frozen program's
   inputs, whose mean squares converge (`bddInProb_ms_xin_stable`): `stable_master_noTr`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Close
import TensorEngine.Proofs.Programs.NoRank.Forward
import TensorEngine.Proofs.StableDegree.Stable

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **The stable master theorem at every degree, given bounded moments.** -/
theorem stable_master_all_degrees {K : ℕ}
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c))
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)) (p : ℕ) :
    StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
      (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)) :=
  StableDeg.convDeg_of_weakTailUI (GenX.good_frozen mat tr σ hφS hψS (le_refl K)).1
    (fun f L hf ε hε => (GenX.netsorGenM_master_frozen mat tr σ hφS hψS).1 f L hf ε hε) p (weakTailUI_of_momBdd hB p)

/-- The executed input of a stable program has mean square bounded in probability: it is close in mean square to
    the frozen program's, which converges. -/
lemma bddInProb_ms_xin_stable {K : ℕ}
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c)) {k : ℕ} (hk : k < K) :
    Stab.BddInProb fun n Ws => Stab.ms (GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k) := by
  obtain ⟨hcl, hm⟩ := GenX.frozen_close_stab mat tr σ hφS hψS
  have hGk := GenX.good_frozen mat tr σ hφS hψS hk.le
  have cols := Stab.cols_restrict mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) (GenX.xM σ φ ψ) hk.le
    fun s _ => hcl s
  have hmk : ∀ b ≤ k, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) b) (GenX.momStar mat tr σ φ ψ K b) := by
    intro b hb
    have e : ∀ (n : ℕ) (Ws : Idx M n → ℝ), GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) b
        = GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b := fun n Ws => by
      rw [← GenX.gvarsT_restrictD mat tr (GenX.xM σ φ ψ) hk.le Ws]
      exact GenX.momF_restrict ψ _ hk.le b hb
    simp_rw [e]
    exact hm b (hb.trans hk.le)
  have h := (hφS k hk).2 _ _ hGk (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws)
    (fun n Ws (c : Fin k) => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c) cols
    fun c => hmk c c.isLt.le
  have e1 : ∀ (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n),
      GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
        (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k j
      = σ k * φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c)
        (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws j) := fun n Ws j => by
    rw [GenX.xin_xM σ _ ψ _ le_rfl j]
    simp only [GenX.phiFrozen, hk, ↓reduceIte]
    rfl
  have e2 : ∀ (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n),
      GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k j
      = σ k * φ k (fun c : Fin k => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c)
        (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws j) := fun n Ws j => by
    rw [GenX.xin_xM σ φ ψ _ le_rfl j]
    rfl
  -- the executed input is close to the frozen input in mean square
  have hd : Stab.MsToZero (fun n Ws => GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k
      - GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
        (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k) := by
    refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) h
    unfold Stab.ms
    rw [mul_div_assoc', mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    rw [Pi.sub_apply, e1, e2]
    ring
  -- the frozen input has a convergent mean square
  have hF := hGk.cvp (F := fun u => (σ k * φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c) u) ^ 2)
    (GenX.plx_sq ((GenX.plx_const (σ k)).mul (hφS k hk).plx))
  have hFb : Stab.BddInProb fun n Ws => Stab.ms (GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
      (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k) :=
    Stab.bddInProb_of_tendsto _ fun ε hε => by
      simpa [Stab.ms, e1] using hF ε hε
  have hdb : Stab.BddInProb fun n Ws => Stab.ms (GenX.xin (GenX.xM σ φ ψ)
      (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k - GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
        (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k) :=
    Stab.bddInProb_of_tendsto 0 fun ε hε => by
      simpa [abs_of_nonneg (Stab.ms_nonneg _)] using hd ε hε
  refine Tight.mono (Eventually.of_forall fun n Ws => ?_)
    ((hFb.const_mul (a := 2) zero_le_two).add (hdb.const_mul (a := 2) zero_le_two))
  have := Stab.ms_add_le (GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
      (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k)
    (GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k
      - GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
        (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k)
  rwa [add_sub_cancel] at this

/-- **The stable master theorem at every degree for programs without transposes**, with no rank and no moment
    hypothesis; the input map is assumed measurable (not implied by stability at one moment vector, which has no
    regularity in the moments). -/
theorem stable_master_noTr {K : ℕ}
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c))
    (hX : GenX.Meas (GenX.xM σ φ ψ)) (htr : ∀ k < K, tr k = false) (p : ℕ) :
    StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
      (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)) :=
  stable_master_all_degrees mat tr σ φ ψ hφS hψS
    (momBdd_noTr mat tr _ hX K htr fun _ hk => bddInProb_ms_xin_stable mat tr σ φ ψ hφS hψS hk) p

end TensorEngine.Programs.NoRank
