/- The ideal program of a pair (Fs, Gs) at width n, frozen: its inputs read the limit moments m* (`mStar`) in place of
   its own (`GenX.phiFrozen`), so it is moment-free and obeys the master theorem with no rank hypothesis
   (`GenX.good_frozen_of_jointPL`), with the limit rows of the moment program (`uStar`, `zStar`). Its rows and events
   (`idA`, `idZ`), its inputs in terms of the row functions (`xin_ideal`), the limit outputs (`mStar_oI`), and the law
   of large numbers for vectors of ideal row quantities (`ideal_rows_lln`, from `GenX.frozen_rows_lln`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits Stab InProb

variable {d : ℕ}

section Prog

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Fs Gs) (idealPsi c Fs Gs)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K c.B d T) → ℝ := GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n (K c.B d T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (mStar c T Fs Gs)

lemma xin_ideal {k : ℕ} (hk : k < K c.B d T) (j : Fin n) :
    GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := by
  rw [xin_xM_gvarsT (aMat c.B d T) (aTr d) Ws _ _ _ hk.le j, one_mul]
  unfold idPhi GenX.phiFrozen
  rw [if_pos hk]
  unfold idealPhi
  have hu : ∀ b < k, eg (fun c' => idG c T Fs Gs Ws j (Fin.castLE hk.le c')) b = idA c T Fs Gs Ws j b :=
    fun b hb => AdamMlp.eg_castLE' hk.le _ hb
  have hm := fun b (hb : b < k) => GenX.eg_momStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hk.le hb
  refine phiRow_congr k _ _ _ _ hu fun e he => ?_
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma idA_col {k : ℕ} (hk : k < K c.B d T) (i : Fin n) :
    idA c T Fs Gs Ws i k = (if aTr d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat c.B d T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat c.B d T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))) i := by
  show eg (idG c T Fs Gs Ws i) k = _
  simp only [eg, dif_pos hk]
  show GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n (K c.B d T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat c.B d T) (aTr d) (idX c T Fs Gs) Ws hk i]
  have hx : GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n k Ws) k
      = fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := funext (xin_ideal c T Fs Gs Ws hk)
  rw [hx]

end Prog

/-! ### The limit outputs -/

section Out

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- The stored limit moment of the output instruction is the stated limit output E[v*_t act(h2*_(t,b))] (stage
    invariance of the limit parameters and of the row map, `GenX.momStar_full`). -/
lemma mStar_oI (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    mStar c T Fs Gs (oI c.B d t b) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)) := by
  have hk := oI_lt_K (d := d) ht hb
  have h := GenX.momStar_full (aMat c.B d T) (aTr d) (fun _ => 1) hk
    (GenX.measurable_psi_zG _ _ _ (jointPL_idealPhi hc hF hG) (jointPL_idealPsi hc hF hG) _ _)
  rw [← GenX.pg_star4_eq _ _ _ _ _ hk] at h
  have key : mStar c T Fs Gs (oI c.B d t b)
      = ∫ ξ, psiRow c (oI c.B d t b) (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K c.B d T)) := by
    refine h.trans (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
    have hu : ∀ i < oI c.B d t b, eg (fun j : Fin (oI c.B d t b) => GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1)
        (idealPhi c Fs Gs) (K c.B d T) (thStar c T Fs Gs) ξ (Fin.castLE hk.le j)) i = uStar c T Fs Gs ξ i :=
      fun i hi => AdamMlp.eg_castLE' hk.le _ hi
    exact psiRow_congr _ _ _ _ _ hu fun e he => idealZ_congr Fs Gs _ _ _ _ e (fun i hi => hu i (by omega))
      fun i hi => GenX.eg_momStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hk.le
        (by omega)
  rw [key]
  simp only [psiRow_oI c hb]

end Out

/-! ### The LLN for ideal rows -/

section LLN

variable {c : Cfg d} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **LLN for vectors of ideal row quantities**: for row functionals q_e that are pseudo-Lipschitz through the
    events and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen
    program is moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ e, GenPL (q e))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K c.B d T + 1) (fun n Ws => (∑ i, f (fun e => q e (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))) / n)
      (∫ ξ, f (fun e => q e (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K c.B d T))) :=
  GenX.frozen_rows_lln (aMat c.B d T) (aTr d) (fun _ => 1) (jointPL_idealPhi hc hF hG) (jointPL_idealPsi hc hF hG)
    (fun u => idealZ c Fs Gs u (mStar c T Fs Gs)) (fun _ hU => plx_idealZ hc hF hG hU fun _ => plx_const _) q hq f hf

end LLN

end TensorEngine.Programs.AdamBatch
