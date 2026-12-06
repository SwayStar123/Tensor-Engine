/- The limit output f*_t that the transposed pivots read (`fLim`, a stored moment of the ideal program) is the
   stated limit E[v*_t act(h2*_t)] of the executed output (`fLim_eq`: stage invariance of the limit parameters), so
   the condition ℓ'(f*_t) ≠ 0 of the pivot theorems can be stated on the executed output's limit (`dl_fLim`). -/
import TensorEngine.Proofs.Programs.Adam.IdealPW
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX.NonSmooth

variable {c : Cfg} {T : ℕ} {e : PExpr 1} {Fs Gs : OuterFns}

/-- The stated limit output E[v*_t act(h2*_t)] over the limit rows of the pair (Fs, Gs). -/
abbrev outStar (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : ℝ :=
  ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t)
    ∂(stdPi (K T))

/-- **The limit output read by the transposed pivots is the stated limit of the executed output.** -/
lemma fLim_eq (H : PairHyp c e Fs Gs) {t : ℕ} (ht : t ≤ T) : fLim c T Fs Gs t = outStar c T Fs Gs t := by
  unfold outStar
  rw [← mStar_oI H ht]
  have hkb : oI t < bI t := by
    unfold oI bI
    omega
  show eg (fun i : Fin (bI t) => GenX.pg (pTh c T Fs Gs (bI t)) 4 i i) _ = GenX.pg (thStar c T Fs Gs) 4 _ _
  rw [eg_fin (fun j => GenX.pg (pTh c T Fs Gs (bI t)) 4 j j) hkb, thStar,
    GenX.momStar_eq _ _ _ _ _ (oI_lt_K ht), GenX.momStar_eq _ _ _ _ _ hkb]

/-- ℓ' nonzero at the stated limit outputs is ℓ' nonzero at the outputs the pivot theorems read. -/
lemma dl_fLim (H : PairHyp c e Fs Gs) (hdl : ∀ t < T, c.dl (outStar c T Fs Gs t) ≠ 0) :
    ∀ t < T, c.dl (fLim c T Fs Gs t) ≠ 0 := fun t ht => by
  rw [fLim_eq H ht.le]
  exact hdl t ht

/-- The ideal forward outer event of step 0 reads an empty history: a constant. -/
lemma idealZ_zero (u m : ℕ → ℝ) : idealZ c Fs Gs u m 0 = Fs 0 Fin.elim0 := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by omega)]
  show Fs 0 _ = Fs 0 Fin.elim0
  congr 1
  funext i
  exact i.elim0

/-- **The step-0 limit output is 0** (act continuous): f*_0 = E[ξ_1 act(P ξ_2 − η F_0)], since v*_0 = ξ_1 and h2*_0
    reads the first use of W only (u_2 = pivot · ξ_2); the integrand is odd in the readout coordinate ξ_1. -/
lemma outStar_zero (hact : Continuous c.act) : outStar c T Fs Gs 0 = 0 := by
  have hK1 : 1 < K T := by
    unfold K
    omega
  have hK2 : 2 < K T := by
    unfold K
    omega
  set r1 : Fin (K T) := ⟨1, hK1⟩ with hr1
  set r2 : Fin (K T) := ⟨2, hK2⟩ with hr2
  set P := GenX.pg (thStar c T Fs Gs) 0 2 2 with hP
  have hfirst : ∀ s < 2, aMat T s ≠ aMat T 2 := fun s hs hm => by
    have hnW : ¬ IsW s := by
      unfold IsW
      omega
    have hne := piv_aMat_ne_zero T (show s < K T by omega) hnW
    have h0 : aMat T 2 = 0 := aMat_fI (T := T) 0
    rw [hm, h0] at hne
    simp at hne
  have hu1 : ∀ ξ, uStar c T Fs Gs ξ 1 = ξ r1 := fun ξ => piv_row_first c T Fs Gs (k := 1) (by norm_num) hK1 ξ
  have hu2 : ∀ ξ, uStar c T Fs Gs ξ 2 = P * ξ r2 := fun ξ => by
    simp only [uStar, eg, dif_pos hK2]
    exact GenX.zG_first_use (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) hfirst (K T) hK2 (thStar c T Fs Gs) ξ
  have hint : ∀ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) 0
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) 0)
      = ξ r1 * c.act (P * ξ r2 - c.η * Fs 0 Fin.elim0) := fun ξ => by
    unfold vv h2
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero, vCarry_adam, mCarry_adam]
    rw [hu1, show fI 0 = 2 from rfl, hu2, show zStar c T Fs Gs ξ 0 = Fs 0 Fin.elim0 from idealZ_zero _ _]
  unfold outStar
  simp_rw [hint]
  refine integral_odd_zero {r1} ((continuous_apply r1).mul (hact.comp
    ((continuous_const.mul (continuous_apply r2)).sub continuous_const))) fun ξ => ?_
  have hne : r2 ≠ r1 := by simp [hr1, hr2]
  simp [flipA, hne]

end TensorEngine.Programs.AdamMlp
