/- The limit output f*_(t,b) that the transposed pivots read (`fLim`, a stored moment of the ideal program) is the
   stated limit E[v*_t act(h2*_(t,b))] of the executed output (`fLim_eq`: stage invariance of the limit parameters and
   of the row map, and the marginal of N(0, I_K) on the first coordinates), and it is at most 1 + |η| B in absolute
   value when |act| ≤ 1 and the Adam readout update is bounded by B (`abs_outLim_le`: v*_t = ξ_d − η Uf). -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamBatch.Pivots
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- **The limit output read by the transposed pivots is the stated limit of the executed output.** -/
lemma fLim_eq (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    fLim c T Fs Gs t b = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) ∂(stdPi (K c.B d T)) := by
  have hφ := jointPL_idealPhi hc hF hG
  have hψ := jointPL_idealPsi hc hF hG
  obtain ⟨k, hk⟩ : ∃ k, k = oI c.B d t b := ⟨_, rfl⟩
  have hkK : k < K c.B d T := hk ▸ oI_lt_K ht hb
  have hkb : k < bI c.B d t b := by rw [hk]; unfold oI bI; omega
  set θk := GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) k
  set G : (Fin k → ℝ) → ℝ := fun ζ => idealPsi c Fs Gs k (fun i => GenX.pg θk 4 i i)
    (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ) with hGdef
  have hL : fLim c T Fs Gs t b = ∫ ζ, G ζ ∂(stdPi k) := by
    show eg (fun i : Fin (bI c.B d t b) => GenX.pg (pTh c T Fs Gs (bI c.B d t b)) 4 i i) (oI c.B d t b) = _
    rw [← hk, AdamMlp.eg_fin (fun j => GenX.pg (pTh c T Fs Gs (bI c.B d t b)) 4 j j) hkb]
    exact GenX.momStar_eq (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hkb
  have hcont : Continuous G := by
    obtain ⟨L, p, hpl⟩ := hψ k
    have hz := GenX.continuous_zGM (aMat c.B d T) (aTr d) (fun _ => 1) hφ θk
    have happ : Continuous fun ζ : Fin k → ℝ =>
        (Fin.append (fun i => GenX.pg θk 4 i i) (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ)
          : Fin (k + k) → ℝ) := by
      refine continuous_pi fun i => ?_
      refine Fin.addCases (fun a => ?_) (fun a => ?_) i
      · simp only [Fin.append_left]
        exact continuous_const
      · simp only [Fin.append_right]
        exact (continuous_apply a).comp hz
    have e : G = (fun v : Fin (k + k) → ℝ => idealPsi c Fs Gs k (fun a => v (Fin.castAdd k a))
        (fun a => v (Fin.natAdd k a))) ∘ fun ζ => (Fin.append (fun i => GenX.pg θk 4 i i)
          (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk ζ) : Fin (k + k) → ℝ) :=
      funext fun ζ => GenX.jointPL_apply (f := idealPsi c Fs Gs) k _ _
    rw [e]
    exact hpl.continuous.comp happ
  have hu : ∀ ξ : Fin (K c.B d T) → ℝ, ∀ i < k, uStar c T Fs Gs ξ i
      = eg (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k θk
        (fun j => ξ (Fin.castLE hkK.le j))) i := by
    intro ξ i hi
    unfold uStar
    rw [← AdamMlp.eg_castLE' hkK.le _ hi]
    congr 1
    funext j
    exact GenX.zG_stage (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hkK.le ξ j
  have hm : ∀ i < k, mStar c T Fs Gs i = eg (fun j : Fin k => GenX.pg θk 4 j j) i := by
    intro i hi
    rw [AdamMlp.eg_fin (fun j => GenX.pg θk 4 j j) hi]
    unfold mStar thStar
    exact GenX.pg_thetaStarGM_stage (aMat c.B d T) (aTr d) _ _ _ hkK.le 4 hi hi
  have hpt : ∀ ξ : Fin (K c.B d T) → ℝ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b) = G (fun j => ξ (Fin.castLE hkK.le j)) := by
    intro ξ
    rw [← psiRow_oI c hb t, ← hk]
    refine psiRow_congr k _ _ _ _ (hu ξ) fun e he => ?_
    unfold zStar
    exact idealZ_congr Fs Gs _ _ _ _ e (fun b' hb' => hu ξ b' (by omega)) (fun b' hb' => hm b' (by omega))
  rw [hL, integral_congr_ae (Filter.Eventually.of_forall hpt), integral_stdPi_castLE hkK.le hcont]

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
