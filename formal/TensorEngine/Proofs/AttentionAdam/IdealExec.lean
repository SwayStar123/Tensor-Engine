/- The ideal attention Adam program of a family Of at width n, frozen: its inputs read the limit moments m*
   (`mStar`) in place of its own (`GenX.phiFrozen`), so it is moment-free and obeys the master theorem with no rank
   hypothesis (`GenX.good_frozen_of_jointPL`), with the limit rows of the moment program (`uStar`, `zStar`). Its rows
   and events (`idA`, `idZ`; the moment events are m*, `idZ_mom`), its inputs in terms of the row functions
   (`xin_ideal`), its outer events as limits of the outer forms under consistency (`idZ_outer`), the stored limit
   moments as expectations over the limit rows (`mStar_int`), and the law of large numbers for vectors of ideal row
   quantities (`ideal_rows_lln`). Mirrors `AdamBatch.IdealProg`. -/
import TensorEngine.Proofs.AttentionAdam.Consistent
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.General.X.MCalc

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

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Of) (idealPsi c Of)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K S d T) → ℝ := GenX.gvarsT (aMat S d T) (aTr S d) (idX c T Of) n (K S d T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Of Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Of (idA c T Of Ws i) (mStar c T Of)

/-- The frozen moments are the stored limit moments. -/
lemma eg_momStar {k : ℕ} (hk : k ≤ K S d T) : Agree k (eg fun b : Fin k => GenX.momStar (aMat S d T) (aTr S d)
    (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) b) (mStar c T Of) := fun b hb => by
  rw [AdamMlp.eg_fin _ hb]
  exact (GenX.pg_star4_eq _ _ _ _ _ (lt_of_lt_of_le hb hk)).symm

lemma xin_ideal {k : ℕ} (hk : k < K S d T) (j : Fin n) :
    GenX.xin (idX c T Of) (GenX.gvarsT (aMat S d T) (aTr S d) (idX c T Of) n k Ws) k j
      = phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j) := by
  rw [xin_xM_gvarsT (aMat S d T) (aTr S d) Ws _ _ _ hk.le j, one_mul]
  unfold idPhi GenX.phiFrozen
  rw [ite_eq_left hk]
  unfold idealPhi
  have hu : Agree k (eg fun c' => idG c T Of Ws j (Fin.castLE hk.le c')) (idA c T Of Ws j) :=
    fun b hb => AdamMlp.eg_castLE' hk.le _ hb
  refine phiRow_congr c k hu fun e he => ?_
  exact idealZ_congr Of e (hu.mono he.le) ((eg_momStar c T Of hk.le).mono (by omega))

lemma idA_col {k : ℕ} (hk : k < K S d T) (i : Fin n) :
    idA c T Of Ws i k = (if aTr S d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat S d T k))
        (fun j => phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat S d T k))
        (fun j => phiRow c k (idA c T Of Ws j) (idZ c T Of Ws j))) i := by
  show eg (idG c T Of Ws i) k = _
  simp only [eg, hk, ↓reduceDIte]
  show GenX.gvarsT (aMat S d T) (aTr S d) (idX c T Of) n (K S d T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat S d T) (aTr S d) (idX c T Of) Ws hk i, funext (xin_ideal c T Of Ws hk)]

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

/-- q is pseudo-Lipschitz in v whenever the row and the events are. -/
def GenPL (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ (m : ℕ) (U Zs : (Fin m → ℝ) → ℕ → ℝ), (∀ b, Plx fun v => U v b) → (∀ e, Plx fun v => Zs v e) →
    Plx fun v => q (U v) (Zs v)

section LLN

variable {c : Cfg S d} (hc : Reg c) (T : ℕ) {Of : OuterFns S} (hO : OuterPL Of)
include hc hO

/-- **The stored limit moment of a slot is its summand's expectation over the limit rows.** -/
lemma mStar_int (s : Slot S d) (hs : idx s < K S d T) :
    mStar c T Of (idx s) = ∫ ξ, psiSlot c s (uStar c T Of ξ) (zStar c T Of ξ) ∂(stdPi (K S d T)) := by
  have hφ := jointPL_idealPhi hc hO
  set θ := GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) (idx s)
  set R : (Fin (idx s) → ℝ) → ℕ → ℝ := fun ζ => eg (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of)
    (idx s) θ ζ)
  have hR : ∀ b, Plx fun ζ => R ζ b := fun b => by
    dsimp only [R, eg]
    by_cases hb : b < idx s
    · simp only [hb, ↓reduceDIte]
      obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) hφ θ
        (Programs.pseudoLipschitz_coord ⟨b, hb⟩))
      exact LocPL.of_pl hpl
    · simp only [hb, ↓reduceDIte]
      exact plx_const 0
  have hm : Agree (idx s) (eg fun b : Fin (idx s) => GenX.pg θ 4 b b) (mStar c T Of) := fun b hb => by
    rw [AdamMlp.eg_fin (fun x => GenX.pg θ 4 x x) hb]
    exact (GenX.pg_thetaStarGM_stage (aMat S d T) (aTr S d) _ _ _ hs.le 4 hb hb).symm
  have h1 : mStar c T Of (idx s) = ∫ ζ, psiRow c (idx s) (R ζ) (idealZ c Of (R ζ) (mStar c T Of))
      ∂(stdPi (idx s)) := by
    rw [show mStar c T Of (idx s) = GenX.momStar (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of)
      (K S d T) (idx s) from GenX.pg_star4_eq _ _ _ _ _ hs, GenX.momStar]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
    show psiRow c (idx s) (R ζ) (idealZ c Of (R ζ) (eg fun b : Fin (idx s) => GenX.pg θ 4 b b)) = _
    exact psiRow_congr (idx s) (fun _ _ => rfl) fun e he => idealZ_congr Of e (fun _ _ => rfl) (hm.mono (by omega))
  have hF : Continuous fun ζ => psiRow c (idx s) (R ζ) (idealZ c Of (R ζ) (mStar c T Of)) := by
    obtain ⟨_, _, hpl⟩ := (plx_ideal_psiRow hc hO hR (M := fun _ => mStar c T Of) (fun _ => plx_const _) (idx s)).pl
    exact hpl.continuous
  rw [h1, ← integral_restr hs.le hF]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  -- the stage-K row agrees with the stage-(idx s) one below idx s
  have hrow : Agree (idx s) (R (restrRow hs.le ξ)) (uStar c T Of ξ) := fun i hi => by
    simp only [R, uStar, eg, hi, (hi.trans hs), ↓reduceDIte]
    exact (zG_stage (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) hs.le ξ ⟨i, hi⟩).symm
  dsimp only
  rw [← psiRow_idx s]
  exact psiRow_congr (idx s) hrow fun e he => idealZ_congr _ e (hrow.mono he.le) fun _ _ => rfl

/-- **LLN for vectors of ideal row quantities**: for row functionals q_x that are pseudo-Lipschitz through the events
    and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen program is
    moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ x, GenPL (q x))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K S d T + 4) (fun n Ws => (∑ i, f (fun x => q x (idA c T Of Ws i) (idZ c T Of Ws i))) / n)
      (∫ ξ, f (fun x => q x (uStar c T Of ξ) (zStar c T Of ξ)) ∂(stdPi (K S d T))) := by
  have hU : ∀ b, Plx fun v : Fin (K S d T) → ℝ => eg v b := fun b => by
    by_cases hb : b < K S d T
    · simp only [eg, hb, ↓reduceDIte]
      exact plx_coord _
    · simp only [eg, hb, ↓reduceDIte]
      exact plx_const 0
  have hH : Plx fun v : Fin (K S d T) → ℝ => f fun x => q x (eg v) (idealZ c Of (eg v) (mStar c T Of)) :=
    AdamMlp.Plx.comp_vec hf fun x => hq x _ _ _ hU (plx_idealZ hc hO hU fun _ => plx_const _)
  obtain ⟨L, p, hpl⟩ := hH.pl
  have h := (GenX.good_frozen_of_jointPL (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPsi hc hO)
    (GenX.jointPL_phiFrozen_of _ _ _ (jointPL_idealPhi hc hO)) le_rfl).2 _ L p hpl
  unfold zStar uStar
  exact h

end LLN

end TensorEngine.Programs.AttentionAdam.Prog
