/- The limit of a moment slot (`momLim`: its summand's expectation over the limit rows of `Ostar`) and the stored
   limit moments of the ideal program at any stage, which agree with those of the whole program (`pMom_mStar`) and
   equal it (`pMom_eq`). -/
import TensorEngine.Proofs.AttentionAdam.PivotInit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable {S d : ℕ}

/-- The limit of the moment of slot s: its summand's expectation over the limit rows of `Ostar`. -/
def momLim (c : Cfg S d) (T : ℕ) (s : Slot S d) : ℝ :=
  ∫ ξ, psiSlot c s (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) ∂(stdPi (K S d T))

variable {c : Cfg S d} {T : ℕ}

/-- The stored limit moments of a stage agree below it with those of the whole program. -/
lemma pMom_mStar {u : ℕ} (hu : u ≤ K S d T) : Agree u (pMom c T u) (mStar c T (Ostar c T)) := fun i hi => by
  simp only [mStar, thStar, eg, hi, ↓reduceDIte]
  exact (pg_thetaStarGM_stage (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T))
    (idealPsi c (Ostar c T)) hu 4 hi hi).symm

variable (hc : Reg c)
include hc

lemma plx_pRow (u b : ℕ) : Plx fun ξ : Fin u → ℝ => pRow c T u ξ b := by
  dsimp only [pRow, eg]
  by_cases hb : b < u
  · simp only [hb, ↓reduceDIte]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T))
      (jointPL_idealPhi hc (outerPL_star T hc)) (pTh c T u) (Programs.pseudoLipschitz_coord ⟨b, hb⟩))
    exact LocPL.of_pl hpl
  · simp only [hb, ↓reduceDIte]
    exact plx_const 0

/-- **The stored limit moment of slot s at any later stage is its limit `momLim`.** -/
lemma pMom_eq {u : ℕ} (hu : u ≤ K S d T) (s : Slot S d) (hs : idx s < u) : pMom c T u (idx s) = momLim c T s := by
  have hbK : idx s ≤ K S d T := (hs.trans_le hu).le
  have h1 : pMom c T u (idx s) = ∫ ζ, psiRow c (idx s) (pRow c T (idx s) ζ)
      (idealZ c (Ostar c T) (pRow c T (idx s) ζ) (pMom c T (idx s))) ∂(stdPi (idx s)) := by
    simp only [pMom, eg, hs, ↓reduceDIte]
    exact momStar_eq (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) hs
  have hF : Continuous fun ζ => psiRow c (idx s) (pRow c T (idx s) ζ)
      (idealZ c (Ostar c T) (pRow c T (idx s) ζ) (pMom c T (idx s))) := by
    obtain ⟨_, _, hpl⟩ := (plx_ideal_psiRow hc (outerPL_star T hc) (plx_pRow hc (T := T) (idx s))
      (M := fun _ => pMom c T (idx s)) (fun _ => plx_const _) (idx s)).pl
    exact hpl.continuous
  rw [h1, momLim, ← integral_restr hbK hF]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  -- the stage-K row and moments agree with the stage-b ones below b
  have hrow : Agree (idx s) (pRow c T (idx s) (restrRow hbK ξ)) (uStar c T (Ostar c T) ξ) := fun i hi => by
    simp only [uStar, eg, hi, (hi.trans_le hbK), ↓reduceDIte]
    exact (zG_stage (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) hbK ξ
      ⟨i, hi⟩).symm
  dsimp only
  rw [← psiRow_idx s]
  exact psiRow_congr (idx s) hrow fun e he => idealZ_congr _ e (hrow.mono he.le) ((pMom_mStar hbK).mono (by omega))

lemma mStar_momLim {s : Slot S d} (hs : idx s < K S d T) : mStar c T (Ostar c T) (idx s) = momLim c T s :=
  ((pMom_mStar le_rfl) _ hs).symm.trans (pMom_eq hc le_rfl s hs)

end TensorEngine.Programs.AttentionAdam.Prog
