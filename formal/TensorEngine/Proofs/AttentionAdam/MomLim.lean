/- The limit of a moment slot (`momLim`: its summand's expectation over the limit rows of `Ostar`), the stored limit
   moment of the program (`mStar_momLim`), and the stored limit moments at any stage, which agree with those of the
   whole program (`pMom_mStar`). -/
import TensorEngine.Proofs.AttentionAdam.IdealExec
import TensorEngine.Proofs.AttentionAdam.PivotInit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable {S d : ℕ}

/-- The limit of the moment of slot s: its summand's expectation over the limit rows of `Ostar`. -/
def momLim (c : Cfg S d) [AdamMlp.Plan c.adam] (T : ℕ) (s : Slot S d) : ℝ :=
  ∫ ξ, psiSlot c s (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) ∂(stdPi (K S d T))

variable {c : Cfg S d} [AdamMlp.Plan c.adam] {T : ℕ}

/-- The stored limit moments of a stage agree below it with those of the whole program. -/
lemma pMom_mStar {u : ℕ} (hu : u ≤ K S d T) : Agree u (pMom c T u) (mStar c T (Ostar c T)) := fun i hi => by
  simp only [mStar, thStar, eg, hi, ↓reduceDIte]
  exact (pg_thetaStarGM_stage (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T))
    (idealPsi c (Ostar c T)) hu 4 hi hi).symm

variable (hc : EntryReg c)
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

lemma mStar_momLim {s : Slot S d} (hs : idx s < K S d T) : mStar c T (Ostar c T) (idx s) = momLim c T s :=
  mStar_int hc T (outerPL_star T hc) s hs

end TensorEngine.Programs.AttentionAdam.Prog
