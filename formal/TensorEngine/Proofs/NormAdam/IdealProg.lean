/- The ideal NormAdam program of a pair (Fs, Gs) at width n: its rows, moments and events (`idA`, `idMo`, `idZ`), its
   inputs and moments in terms of the row functions (`xin_ideal`, `idMo_eq`: the moments μ_t, f_t, τ_t are averages
   over the ideal rows), and the law of large numbers for vectors of ideal row quantities (`ideal_rows_lln`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.NormAdam.Exec
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits Stab InProb AdamMlp

section Prog

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

abbrev idX : InMap := xM (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs)

abbrev idG : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (idX c Fs Gs) n (K T) Ws
abbrev idMo : Fin (K T) → ℝ := fun b => momF (idealPsi c Fs Gs) (idG c T Fs Gs Ws) b
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (eg (idMo c T Fs Gs Ws))

lemma xin_ideal {k : ℕ} (hk : k ≤ K T) (j : Fin n) :
    GenX.xin (idX c Fs Gs) (GenX.gvarsT (aMat T) aTr (idX c Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := by
  rw [xin_xM_gvarsT (aMat T) aTr Ws _ _ _ hk j, one_mul]
  unfold idealPhi
  have hu : ∀ b < k, eg (fun c' => idG c T Fs Gs Ws j (Fin.castLE hk c')) b = idA c T Fs Gs Ws j b :=
    fun b hb => eg_castLE' hk _ hb
  have hm : ∀ b < k, eg (fun b' : Fin k => momF (idealPsi c Fs Gs) (idG c T Fs Gs Ws) b') b
      = eg (idMo c T Fs Gs Ws) b := fun b hb => by
    rw [eg_fin _ hb, eg_fin _ (lt_of_lt_of_le hb hk)]
  refine phiRow_congr k _ _ _ _ hu fun e he => ?_
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma idA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    idA c T Fs Gs Ws i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))) i := by
  show eg (idG c T Fs Gs Ws i) k = _
  simp only [eg, dif_pos hk]
  show GenX.gvarsT (aMat T) aTr (idX c Fs Gs) n (K T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat T) aTr (idX c Fs Gs) Ws hk i]
  have hx : GenX.xin (idX c Fs Gs) (GenX.gvarsT (aMat T) aTr (idX c Fs Gs) n k Ws) k
      = fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := funext (xin_ideal c T Fs Gs Ws hk.le)
  rw [hx]

/-- The ideal moment of instruction k is the average of its moment summand over the ideal rows. -/
lemma idMo_eq {k : ℕ} (hk : k < K T) :
    eg (idMo c T Fs Gs Ws) k = (∑ i, psiRow c k (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) / n := by
  rw [eg_fin _ hk, momF_eq, dif_pos hk.le]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have hu : ∀ b < k, eg (fun c' => idG c T Fs Gs Ws i (Fin.castLE hk.le c')) b = idA c T Fs Gs Ws i b :=
    fun b hb => eg_castLE' hk.le _ hb
  have hm : ∀ b < k, eg (fun b' : Fin k => momF (idealPsi c Fs Gs) (idG c T Fs Gs Ws) b') b
      = eg (idMo c T Fs Gs Ws) b := fun b hb => by
    rw [eg_fin _ hb, eg_fin _ (lt_of_lt_of_le hb hk.le)]
  exact psiRow_congr (c := c) k _ _ _ _ hu fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

end Prog

/-! ### The LLN for ideal rows -/

section LLN

variable {c : Cfg} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))

/-- A row functional is ideal-PL: pseudo-Lipschitz in (moments, row) through the ideal events. -/
def IdealPL (c : Cfg) (Fs Gs : OuterFns) (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  ∀ a, Plx fun v : Fin (a + a) → ℝ => q (eg fun j : Fin a => v (Fin.natAdd a j))
    (idealZ c Fs Gs (eg fun j : Fin a => v (Fin.natAdd a j)) (eg fun j : Fin a => v (Fin.castAdd a j)))

include hc hF hG hRS

/-- **LLN for vectors of ideal row quantities**: for ideal-PL row functionals q_d and pseudo-Lipschitz f,
    (1/n) Σ_i f(q(row i)) → E f(q(limit row)). -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ d, IdealPL c Fs Gs (q d))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f (fun d => q d (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))) / n)
      (∫ ξ, f (fun d => q d (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T))) := by
  set H : (Fin (K T + K T) → ℝ) → ℝ := fun v => f fun d => q d (eg fun j : Fin (K T) => v (Fin.natAdd (K T) j))
    (idealZ c Fs Gs (eg fun j : Fin (K T) => v (Fin.natAdd (K T) j)) (eg fun j : Fin (K T) => v (Fin.castAdd (K T) j)))
  have hH : Plx H := AdamMlp.Plx.comp_vec hf fun d => hq d (K T)
  obtain ⟨L, p, hHpl⟩ := hH.pl
  have h := lln_mom (aMat T) aTr (fun _ => 1) (jointPL_idealPhi hc hF hG) (jointPL_idealPsi hc hF hG) (K T) hRS H hHpl
  have hlim : (∫ ξ, H (Fin.append (fun b : Fin (K T) => GenX.pg (GenX.thetaStarG (aMat T) aTr (fun _ => 1)
        (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)) 4 b b)
      (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (GenX.thetaStarG (aMat T) aTr (fun _ => 1)
        (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)) ξ)) ∂(stdPi (K T)))
      = ∫ ξ, f (fun d => q d (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T)) := by
    congr 1
    funext ξ
    have hm : (eg fun j : Fin (K T) => GenX.pg (GenX.thetaStarG (aMat T) aTr (fun _ => 1)
        (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)) 4 j j) = mStar c T Fs Gs := by
      funext b
      unfold eg mStar thStar
      split_ifs with hb
      · rfl
      · unfold GenX.pg; rw [dif_neg hb]
    simp only [H, Fin.append_right, Fin.append_left, hm]
    rfl
  rw [hlim] at h
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq, H, Fin.append_left, Fin.append_right]

end LLN

end TensorEngine.Programs.NormAdamExec
