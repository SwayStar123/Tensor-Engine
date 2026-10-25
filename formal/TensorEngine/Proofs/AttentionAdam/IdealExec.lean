/- The ideal attention Adam program of a family Of at width n: its rows, moments and events (`idA`, `idMo`, `idZ`),
   its inputs in terms of the row functions (`xin_ideal`), its moment events as averages over the ideal rows
   (`idZ_mom`), its outer events as limits of the outer forms under consistency (`idZ_outer`), and the law of
   large numbers for vectors of ideal row quantities (`ideal_rows_lln`, from `InProb.lln_mom`). Mirrors
   `AdamMlp.IdealProg`. -/
import TensorEngine.Proofs.AttentionAdam.Consistent
import TensorEngine.Proofs.AttentionAdam.Cols
import TensorEngine.Proofs.Programs.Adam.IdealProg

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

variable (c : Cfg S d) (T : ℕ) (Of : OuterFns S) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idealPhi c Of) (idealPsi c Of)

/-- Its G-vars, moments, rows and events. -/
abbrev idG : Fin n → Fin (K S d T) → ℝ := GenX.gvarsT (aMat S d T) (aTr S d) (idX c Of) n (K S d T) Ws
abbrev idMo : Fin (K S d T) → ℝ := fun b => GenX.momF (idealPsi c Of) (idG c T Of Ws) b
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Of Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Of (idA c T Of Ws i) (eg (idMo c T Of Ws))

lemma xin_ideal {k : ℕ} (hk : k ≤ K S d T) (j : Fin n) :
    GenX.xin (idX c Of) (GenX.gvarsT (aMat S d T) (aTr S d) (idX c Of) n k Ws) k j
      = phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j) := by
  rw [xin_xM_gvarsT (aMat S d T) (aTr S d) Ws _ _ _ hk j, one_mul]
  unfold idealPhi
  have hu : Agree k (eg fun c' => idG c T Of Ws j (Fin.castLE hk c')) (idA c T Of Ws j) :=
    fun b hb => AdamMlp.eg_castLE' hk _ hb
  have hm : Agree k (eg fun b' : Fin k => GenX.momF (idealPsi c Of) (idG c T Of Ws) b') (eg (idMo c T Of Ws)) :=
    fun b hb => by rw [AdamMlp.eg_fin _ hb, AdamMlp.eg_fin _ (lt_of_lt_of_le hb hk)]
  refine phiRow_congr c k hu fun e he => ?_
  exact idealZ_congr Of e (hu.mono he.le) (hm.mono (by omega))

lemma idA_col {k : ℕ} (hk : k < K S d T) (i : Fin n) :
    idA c T Of Ws i k = (if aTr S d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat S d T k))
        (fun j => phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat S d T k))
        (fun j => phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j))) i := by
  show eg (idG c T Of Ws i) k = _
  simp only [eg, hk, ↓reduceDIte]
  show GenX.gvarsT (aMat S d T) (aTr S d) (idX c Of) n (K S d T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat S d T) (aTr S d) (idX c Of) Ws hk i, funext (xin_ideal c T Of Ws hk.le)]

/-- A moment of the ideal program is the average of its summand over the ideal rows. -/
lemma idMo_idx (s : Slot S d) (hs : idx s < K S d T) :
    eg (idMo c T Of Ws) (idx s) = (∑ i, psiSlot c s (idA c T Of Ws i) (idZ c T Of Ws i)) / n := by
  rw [AdamMlp.eg_fin _ hs, momF_eq]
  simp only [hs.le, ↓reduceDIte]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have hu : Agree (idx s) (eg fun c' => idG c T Of Ws i (Fin.castLE hs.le c')) (idA c T Of Ws i) :=
    fun b hb => AdamMlp.eg_castLE' hs.le _ hb
  have hm : Agree (idx s) (eg fun b' : Fin (idx s) => GenX.momF (idealPsi c Of) (idG c T Of Ws) b')
      (eg (idMo c T Of Ws)) := fun b hb => by
    rw [AdamMlp.eg_fin _ hb, AdamMlp.eg_fin _ (lt_of_lt_of_le hb hs.le)]
  exact (psiRow_congr (idx s) hu fun e he => idealZ_congr Of e (hu.mono he.le) (hm.mono (by omega))).trans
    (psiRow_idx _ _ _)

/-- The ideal event of a moment slot is the program's moment. -/
lemma idZ_mom {s : Slot S d} (hs : IsMom s) (i : Fin n) : idZ c T Of Ws i (idx s) = eg (idMo c T Of Ws) (idx s) := by
  show idealZ c Of _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [dec_idx]
  cases s <;> first | rfl | exact absurd hs id

/-- Under consistency, the ideal outer event is the limit of the outer form at the row. -/
lemma idZ_outer (hcons : Consistent c T Of) (o : Outer) (t : ℕ) (p : Fin S) (i : Fin n) :
    idZ c T Of Ws i (idx (oSlot o t p : Slot S d)) = Outer.outerLim (stdPi (K S d T)) (PhiRow c T Of o t p) (Q c t)
      (oRow c o t p (idA c T Of Ws i) (idZ c T Of Ws i)) := by
  show idealZ c Of _ _ _ = _
  rw [idealZ_eq]
  unfold evIdeal
  rw [dec_idx]
  have h : ∀ k, embA (oHist c o t (idA c T Of Ws i) (idealZ c Of (idA c T Of Ws i) (eg (idMo c T Of Ws)))) (iA k)
      = oRow c o t p (idA c T Of Ws i) (idZ c T Of Ws i) (iA k) := fun k => by rw [embA_iA, oRow_iA]
  cases o <;>
  · simp only [oSlot, evIdealSlot]
    rw [hcons]
    unfold Form Outer.outerLim
    congr 1
    funext ξ
    exact Q_congr t h _

end Prog

/-! ### The LLN for ideal rows -/

section LLN

variable {c : Cfg S d} (hc : Reg c) (T : ℕ) {Of : OuterFns S} (hO : OuterPL Of)
  (hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T))

/-- A row functional is ideal-PL: pseudo-Lipschitz in (moments, row) through the ideal events. -/
def IdealPL (c : Cfg S d) (Of : OuterFns S) (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ a, Plx fun v : Fin (a + a) → ℝ => q (eg fun j : Fin a => v (Fin.natAdd a j))
    (idealZ c Of (eg fun j : Fin a => v (Fin.natAdd a j)) (eg fun j : Fin a => v (Fin.castAdd a j)))

include hc hO hRS

/-- **LLN for vectors of ideal row quantities**: for ideal-PL row functionals q_d and pseudo-Lipschitz f,
    (1/n) Σ_i f(q(row i)) → E f(q(limit row)). -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ x, IdealPL c Of (q x))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K S d T + 4) (fun n Ws => (∑ i, f (fun x => q x (idA c T Of Ws i) (idZ c T Of Ws i))) / n)
      (∫ ξ, f (fun x => q x (uStar c T Of ξ) (zStar c T Of ξ)) ∂(stdPi (K S d T))) := by
  set H : (Fin (K S d T + K S d T) → ℝ) → ℝ := fun v => f fun x => q x (eg fun j : Fin (K S d T) =>
    v (Fin.natAdd (K S d T) j)) (idealZ c Of (eg fun j : Fin (K S d T) => v (Fin.natAdd (K S d T) j))
      (eg fun j : Fin (K S d T) => v (Fin.castAdd (K S d T) j)))
  have hH : Plx H := AdamMlp.Plx.comp_vec hf fun x => hq x (K S d T)
  obtain ⟨L, p, hHpl⟩ := hH.pl
  have h := lln_mom (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPhi hc hO) (jointPL_idealPsi hc hO)
    (K S d T) hRS H hHpl
  have hm : (eg fun j : Fin (K S d T) => GenX.pg (GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1)
      (idealPhi c Of) (idealPsi c Of) (K S d T) (K S d T)) 4 j j) = mStar c T Of := by
    funext b
    unfold eg mStar thStar
    split_ifs with hb
    · rfl
    · unfold GenX.pg
      simp only [hb, ↓reduceDIte]
  have hlim : (∫ ξ, H (Fin.append (fun b : Fin (K S d T) => GenX.pg (GenX.thetaStarG (aMat S d T) (aTr S d)
        (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) (K S d T)) 4 b b)
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (K S d T) (GenX.thetaStarG (aMat S d T)
        (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) (K S d T)) ξ)) ∂(stdPi (K S d T)))
      = ∫ ξ, f (fun x => q x (uStar c T Of ξ) (zStar c T Of ξ)) ∂(stdPi (K S d T)) := by
    congr 1
    funext ξ
    simp only [H, Fin.append_right, Fin.append_left, hm]
    rfl
  rw [hlim] at h
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, H, Fin.append_left, Fin.append_right]

end LLN

end TensorEngine.Programs.AttentionAdam.Prog
