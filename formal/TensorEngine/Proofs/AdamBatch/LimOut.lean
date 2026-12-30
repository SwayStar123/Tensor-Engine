/- The limit output f*_(t,b) that the transposed pivots read (`fLim`, a stored moment of the ideal program) is the
   stated limit E[v*_t act(h2*_(t,b))] of the executed output (`fLim_eq`, `fLim_eq_pair`: stage invariance of the limit parameters and
   of the row map, and the marginal of N(0, I_K) on the first coordinates), and it is at most 1 + |η| B in absolute
   value when |act| ≤ 1 and the Adam readout update is bounded by B (`abs_outLim_le`: v*_t = ξ_d − η Uf). -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamBatch.Pivots
import TensorEngine.Proofs.AdamBatch.RowPW
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- The stored limit output is the stated limit output E[v*_t act(h2*_(t,b))] (stage invariance of the limit
    parameters and of the row map, `GenX.momStar_full`). -/
lemma mStar_oI {e : NonSmooth.PExpr 1} (H : PairHyp c e Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    mStar c T Fs Gs (oI c.B d t b) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)) := by
  have hk := oI_lt_K (d := d) ht hb
  have h := GenX.momStar_full (aMat c.B d T) (aTr d) (fun _ => 1) hk (H.prog.measurable_psi _ _ _)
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

/-- The stated limit output E[v*_t act(h2*_(t,b))] over the limit rows of the pair (Fs, Gs). -/
abbrev outStar (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (t b : ℕ) : ℝ :=
  ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
    * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T))

/-- **The limit output read by the transposed pivots is the stated limit of the executed output** (any pair
    satisfying `PairHyp`, e.g. relu). -/
lemma fLim_eq_pair {e : NonSmooth.PExpr 1} (H : PairHyp c e Fs Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    fLim c T Fs Gs t b = outStar c T Fs Gs t b := by
  unfold outStar
  rw [← mStar_oI H ht hb]
  have hkb : oI c.B d t b < bI c.B d t b := by
    unfold oI bI
    omega
  show eg (fun i : Fin (bI c.B d t b) => GenX.pg ((limP c T Fs Gs).star (bI c.B d t b)) 4 i i) _ = GenX.pg (thStar c T Fs Gs) 4 _ _
  rw [AdamMlp.eg_fin (fun j => GenX.pg ((limP c T Fs Gs).star (bI c.B d t b)) 4 j j) hkb, thStar,
    GenX.momStar_eq _ _ _ _ _ (oI_lt_K ht hb), GenX.momStar_eq _ _ _ _ _ hkb]

/-- **The same under `Reg c`.** -/
lemma fLim_eq (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    fLim c T Fs Gs t b = outStar c T Fs Gs t b :=
  fLim_eq_pair (e := NonSmooth.fnE c.dact (.var 0)) ⟨hc.regA, (AdamMlp.lipWF_fnE hc.dact).wf, fun _ => rfl, hF, hG⟩ ht hb

/-- ℓ'_b nonzero at the stated limit outputs is ℓ'_b nonzero at the outputs the pivot theorems read. -/
lemma dl_fLim_pair {e : NonSmooth.PExpr 1} (H : PairHyp c e Fs Gs)
    (hdl : ∀ t < T, ∀ b < c.B, c.dl b (outStar c T Fs Gs t b) ≠ 0) :
    ∀ t < T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0 := fun t ht b hb => by
  rw [fLim_eq_pair H ht.le hb]
  exact hdl t ht b hb

/-- **The limit output is at most 1 + |η| B** when |act| ≤ 1 and the Adam readout update is bounded by B. -/
lemma abs_outLim_le (h1 : ∀ x, |c.act x| ≤ 1) {t b : ℕ} {B0 : ℝ}
    (hB0 : ∀ p : Fin t → ℝ, |AdamMlp.Uf c.ad t p| ≤ B0) (hd : d < K c.B d T) :
    |∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T))| ≤ 1 + |c.η| * B0 := by
  have hpt : ∀ ξ : Fin (K c.B d T) → ℝ, ‖vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b)‖ ≤ (1 + ξ ⟨d, hd⟩ ^ 2) / 2 + |c.η| * B0 := by
    intro ξ
    have hd0 : uStar c T Fs Gs ξ d = ξ ⟨d, hd⟩ := piv_row_first c T Fs Gs (k := d) (by omega) hd ξ
    have hv : vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t = ξ ⟨d, hd⟩
        - c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r) := by
      rw [← hd0]
      rfl
    have hU := hB0 (fun r : Fin t => gV c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r)
    rw [Real.norm_eq_abs, abs_mul, hv]
    have ha := h1 (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b)
    have hs := abs_sub (ξ ⟨d, hd⟩) (c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c (uStar c T Fs Gs ξ)
      (zStar c T Fs Gs ξ) r))
    rw [abs_mul] at hs
    have hηU := mul_le_mul_of_nonneg_left hU (abs_nonneg c.η)
    have hx : |ξ ⟨d, hd⟩| ≤ (1 + ξ ⟨d, hd⟩ ^ 2) / 2 := by
      nlinarith [sq_nonneg (|ξ ⟨d, hd⟩| - 1), sq_abs (ξ ⟨d, hd⟩)]
    calc _ ≤ |ξ ⟨d, hd⟩ - c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c (uStar c T Fs Gs ξ)
          (zStar c T Fs Gs ξ) r)| * 1 := mul_le_mul_of_nonneg_left ha (abs_nonneg _)
      _ ≤ _ := by linarith
  have hsq : Integrable (fun ξ : Fin (K c.B d T) → ℝ => ξ ⟨d, hd⟩ ^ 2) (stdPi (K c.B d T)) :=
    (memLp_coord (A := Fin (K c.B d T)) ⟨d, hd⟩).integrable_sq
  have h1i : Integrable (fun ξ : Fin (K c.B d T) → ℝ => 1 + ξ ⟨d, hd⟩ ^ 2) (stdPi (K c.B d T)) :=
    (integrable_const 1).add hsq
  have hai : Integrable (fun ξ : Fin (K c.B d T) → ℝ => (1 + ξ ⟨d, hd⟩ ^ 2) / 2) (stdPi (K c.B d T)) :=
    h1i.div_const 2
  have hint : Integrable (fun ξ : Fin (K c.B d T) → ℝ => (1 + ξ ⟨d, hd⟩ ^ 2) / 2 + |c.η| * B0)
      (stdPi (K c.B d T)) :=
    hai.add (integrable_const _)
  have h2' : ∫ ξ, ξ ⟨d, hd⟩ ^ 2 ∂(stdPi (K c.B d T)) = 1 := by
    simpa [sq] using integral_coord_mul (K c.B d T) ⟨d, hd⟩ ⟨d, hd⟩
  have hval : ∫ ξ, (1 + ξ ⟨d, hd⟩ ^ 2) / 2 + |c.η| * B0 ∂(stdPi (K c.B d T)) = 1 + |c.η| * B0 := by
    rw [integral_add hai (integrable_const _), integral_div, integral_add (integrable_const 1) hsq, h2']
    simp
  rw [← Real.norm_eq_abs, ← hval]
  exact norm_integral_le_of_norm_le hint (Filter.Eventually.of_forall hpt)

end TensorEngine.Programs.AdamBatch
