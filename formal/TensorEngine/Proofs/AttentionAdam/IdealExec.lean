/- The ideal attention Adam program of a family Of at width n, frozen: its inputs read the limit moments m*
   (`mStar`) in place of its own (`GenX.phiFrozen`), so it is moment-free and obeys the master theorem with no rank
   hypothesis (`GenX.good_frozen_of_jointPL`), with the limit rows of the moment program (`uStar`, `zStar`). Its rows
   and events (`idA`, `idZ`; the moment events are m*, `idZ_mom`), its inputs in terms of the row functions
   (`xin_ideal`), its outer events as limits of the outer forms under consistency (`idZ_outer`), the stored limit
   moments as expectations over the limit rows (`mStar_int`), and the law of large numbers for vectors of ideal row
   quantities (`ideal_rows_lln`). Mirrors `AdamBatch.IdealProg`. -/
import TensorEngine.Proofs.AttentionAdam.Consistent

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits InProb

variable {S d : ℕ}

/-- The moment slots: scores, outputs and ⟨gA, V⟩_n. -/
def IsMom : Slot S d → Prop
  | .sc _ _ _ => True
  | .fm _ _ => True
  | .dp _ _ _ => True
  | _ => False

section Prog

variable (c : Cfg S d) [AdamMlp.Plan c.adam] (T : ℕ) (Of : OuterFns S) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Of) (idealPsi c Of)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K S d T) → ℝ := GenX.gvarsT (aMat S d T) (aTr S d) (idX c T Of) n (K S d T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Of Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Of (idA c T Of Ws i) (mStar c T Of)

lemma xin_ideal {k : ℕ} (hk : k < K S d T) (j : Fin n) :
    GenX.xin (idX c T Of) (GenX.gvarsT (aMat S d T) (aTr S d) (idX c T Of) n k Ws) k j
      = phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j) :=
  (xin_frozen_rowPhi (aMat S d T) (aTr S d) (fun _ => 1) (idealPsi c Of) (phiRow c) (idealZ c Of) hk
    (fun _ _ => rfl) (fun _ _ _ _ hu hm => phiRow_congr c k hu fun e he => idealZ_congr Of e (Agree.mono hu he.le)
      (Agree.mono hm (by omega))) Ws j).trans (one_mul _)

/-- The ideal event of a moment slot is its limit moment. -/
lemma idZ_mom {s : Slot S d} (hs : IsMom s) (i : Fin n) : idZ c T Of Ws i (idx s) = mStar c T Of (idx s) := by
  show idealZ c Of _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [dec_idx]
  cases s <;> first | rfl | exact absurd hs id

/-- Under consistency, the ideal outer event is the limit of the outer form at the row. -/
lemma idZ_outer (hcons : Consistent c T Of) (o : Outer S) (t : ℕ) (i : Fin n) :
    idZ c T Of Ws i (idx (oSlot o t : Slot S d)) = Outer.outerLim (stdPi (K S d T)) (PhiRow c T Of o t) (Q c t)
      (oRow c o t (idA c T Of Ws i) (idZ c T Of Ws i)) := by
  show idealZ c Of _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [dec_idx]
  have h : ∀ k, embA (oHist c o t (idA c T Of Ws i) (idealZ c Of (idA c T Of Ws i) (mStar c T Of))) (iA k)
      = oRow c o t (idA c T Of Ws i) (idZ c T Of Ws i) (iA k) := fun k => by rw [embA_iA, oRow_iA]
  cases o <;>
  · simp only [oSlot, evIdealSlot]
    rw [hcons]
    unfold Form Outer.outerLim
    congr 1
    funext ξ
    exact Q_congr t h _

end Prog

/-! ### The limit moments and the LLN for ideal rows -/

section LLN

variable {c : Cfg S d} [AdamMlp.Plan c.adam] (hc : EntryReg c) (T : ℕ) {Of : OuterFns S} (hO : OuterPL Of)
include hc hO

/-- **The stored limit moment of a slot is its summand's expectation over the limit rows.** -/
lemma mStar_int (s : Slot S d) (hs : idx s < K S d T) :
    mStar c T Of (idx s) = ∫ ξ, psiSlot c s (uStar c T Of ξ) (zStar c T Of ξ) ∂(stdPi (K S d T)) := by
  simp only [← psiRow_idx s]
  rw [show mStar c T Of (idx s) = GenX.momStar (aMat S d T) (aTr S d) (fun _ => 1)
    (idealPhi c Of) (idealPsi c Of) (K S d T) (idx s) from GenX.pg_star4_eq _ _ _ _ _ hs]
  exact GenX.momStar_rowPhi (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPhi hc hO) (psiRow c) (idealZ c Of) hs
    (fun u u' z z' hu hz => psiRow_congr (idx s) hu hz)
    (fun e u u' m m' hu hm => idealZ_congr Of e hu fun i hi => hm i (Nat.lt_succ_iff.1 hi))
    fun mS U hU => plx_ideal_psiRow hc hO hU (M := fun _ => mS) (fun _ => plx_const _) (idx s)

/-- **LLN for vectors of ideal row quantities**: for row functionals q_x that are pseudo-Lipschitz through the events
    and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen program is
    moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ x, GenPL (q x))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K S d T + 4) (fun n Ws => (∑ i, f (fun x => q x (idA c T Of Ws i) (idZ c T Of Ws i))) / n)
      (∫ ξ, f (fun x => q x (uStar c T Of ξ) (zStar c T Of ξ)) ∂(stdPi (K S d T))) := by
  exact GenX.frozen_rows_lln (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPhi hc hO)
    (jointPL_idealPsi hc hO) (fun u => idealZ c Of u (mStar c T Of))
    (fun _ hU => plx_idealZ hc hO hU fun _ => plx_const _) q hq f hf

end LLN

end TensorEngine.Programs.AttentionAdam.Prog
