/- The limit of T executed Muon steps with the clip internal to the proof.

   Hypothesis: the limit Frobenius moments τ*_w of the Nesterov inputs (computed from the EXECUTED program's limit
   moments) are positive for 1 ≤ w < T; τ*_0 > 0 is proved (`tau0_pos`), and every τ*_w > 0 in `TauPos.lean`
   (`tau_exec_pos`), which removes the hypothesis (`muon_exec_limit_full`). Inside the proof κ is any positive number
   below every τ*_w: the clipped program (normalisation 1/(√max(τ, κ) + ε0)) then has the same limit as the executed
   one (`thetaStarG_congr`: the two agree at the limit moments), it is nondegenerate (`muon_nonDegenerate`, round 2's
   act hypotheses), and `muon_exec_limit` transfers its limit to the executed program. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Limit
import TensorEngine.Proofs.Programs.Muon.Pivots
import TensorEngine.Proofs.Programs.Muon.LimCongr

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

open Limits (PseudoLipschitz)

section Final

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar T μ ks (nzExec ε0) act dact dl η lam

/-- The stored limit moments of the executed program at stage a. -/
local notation "ME" a:max => fun b : Fin a => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1)
  (muPhi T μ ks (nzExec ε0) act dact dl η lam) (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) a) 4 b b

lemma stepOf_eq_zero {a : ℕ} (ha : a < bS T 1) : stepOf T a = 0 := by
  have := bsz_pos T
  unfold stepOf
  apply Nat.div_eq_of_lt
  unfold bS at ha
  omega

/-- At the executed program's limit moments of stage a, the executed and the clipped maps agree when the clip is
    inactive at the cores the stage reads. -/
lemma clip_agree (κ : ℝ) {a : ℕ} (ha : a < tK T) (hc : ∀ w < stepOf T a, κ ≤ tauM T μ MS w) (u : Fin a → ℝ) :
    muPhi T μ ks (nzExec ε0) act dact dl η lam a (ME a) u = muPhi T μ ks (nzClip κ ε0) act dact dl η lam a (ME a) u ∧
    muPsi T μ ks (nzExec ε0) act dact dl η lam a (ME a) u = muPsi T μ ks (nzClip κ ε0) act dact dl η lam a (ME a) u := by
  have hcore : ∀ w < stepOf T a, core T μ ks (nzExec ε0) (eg (ME a)) w = core T μ ks (nzClip κ ε0) (eg (ME a)) w := by
    intro w hw
    have h2a : 2 ≤ a := by
      by_contra h
      unfold stepOf at hw
      rw [show a - 2 = 0 by omega, Nat.zero_div] at hw
      omega
    have hwT : w < T := lt_of_lt_of_le hw (stepOf_le_of_lt_tK ha)
    refine (core_clip_eq _ w ?_).symm
    rw [tauM_congr _ MS hwT.le fun b hb => ?_]
    · exact hc w hw
    · have hba : b < a := lt_of_lt_of_le hb ((bS_le_bS (T := T) hw).trans (bS_stepOf_le h2a))
      simp only [eg, dif_pos hba]
      exact momStar_eq (tMat T) (tTr T) (fun _ => 1) _ _ hba
  exact ⟨muPhi_nz _ _ a _ u hcore, muPsi_nz _ _ a _ u hcore⟩

lemma theta_clip_eq (κ : ℝ) {k : ℕ} (hk : k ≤ tK T) (hc : ∀ a < k, ∀ w < stepOf T a, κ ≤ tauM T μ MS w) :
    thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
        (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T) k
      = thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
        (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) k :=
  thetaStarG_congr (tMat T) (tTr T) (fun _ => 1) (tK T) k fun a ha u =>
    clip_agree κ (lt_of_lt_of_le ha hk) (hc a ha) u

lemma zG_clip_eq (κ : ℝ) {k : ℕ} (hk : k ≤ tK T) (hc : ∀ a < k, ∀ w < stepOf T a, κ ≤ tauM T μ MS w) :
    zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam) k
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
          (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T) k)
      = zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam) k
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
          (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) k) := by
  rw [theta_clip_eq κ hk hc]
  refine (zG_congr_phi (tMat T) (tTr T) (fun _ => 1) _ fun a ha u => ?_).symm
  have hm : (fun b : Fin a => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1)
      (muPhi T μ ks (nzExec ε0) act dact dl η lam) (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) k) 4 b b)
      = ME a := funext fun b => pg_thetaStarGM_stage (tMat T) (tTr T) (fun _ => 1) _ _ ha.le 4 b.isLt b.isLt
  rw [hm]
  exact (clip_agree κ (lt_of_lt_of_le ha hk) (hc a ha) u).1

lemma momStar_clip_eq (κ : ℝ) {b : ℕ} (hb : b < tK T) (hc : ∀ a ≤ b, ∀ w < stepOf T a, κ ≤ tauM T μ MS w) :
    muMomStar T μ ks (nzClip κ ε0) act dact dl η lam b = MS b := by
  unfold muMomStar
  rw [zG_clip_eq κ hb.le fun a ha => hc a ha.le, theta_clip_eq κ hb.le fun a ha => hc a ha.le]
  congr 1
  funext ξ
  exact (clip_agree κ hb (hc b le_rfl) _).2.symm

/-- A finite family of positive numbers has a positive strict lower bound. -/
lemma exists_pos_lt (f : ℕ → ℝ) : ∀ T, (∀ w < T, 0 < f w) → ∃ κ, 0 < κ ∧ ∀ w < T, κ < f w
  | 0, _ => ⟨1, one_pos, fun w hw => absurd hw (Nat.not_lt_zero w)⟩
  | T + 1, h => by
      obtain ⟨κ, hκ, hlt⟩ := exists_pos_lt f T fun w hw => h w (hw.trans (Nat.lt_succ_self T))
      have hT := h T (Nat.lt_succ_self T)
      refine ⟨min κ (f T / 2), lt_min hκ (by linarith), fun w hw => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hw with hw | rfl
      · exact lt_of_le_of_lt (min_le_left _ _) (hlt w hw)
      · exact lt_of_le_of_lt (min_le_right _ _) (by linarith)

/-! ### τ*_0 > 0 -/

lemma gramTr_one (p q c : ℝ) :
    gramTr (Matrix.of fun _ _ : Fin 1 => p) (Matrix.of fun _ _ : Fin 1 => q) (Matrix.diagonal fun _ : Fin 1 => c)
      = c * p * c * q := by
  simp [gramTr, Matrix.trace, Matrix.mul_apply]

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hε : 0 ≤ ε0)

include ha in
/-- E[act(ξ_0)²] > 0: the limit moment ⟨x_0, x_0⟩ (act injective, so not identically 0). -/
lemma momStar_x00_pos (hT : 0 < T) (hinj : Function.Injective act) : 0 < MS (pIdx T 0 0) := by
  have hb : pIdx T 0 0 < tK T := idx_lt_tK T (by unfold bsz; omega) (Nat.zero_le T)
  rw [← momStar_clip_eq 1 hb fun a ha w hw => by
    rw [stepOf_eq_zero (lt_of_le_of_lt ha (by unfold pIdx bS bsz; omega))] at hw
    exact absurd hw (Nat.not_lt_zero w)]
  set b := pIdx T 0 0 with hbdef
  have hb0 : 0 < b := by rw [hbdef]; unfold pIdx; omega
  unfold muMomStar
  have hint : ∀ ξ : Fin b → ℝ,
      muPsi T μ ks (nzClip 1 ε0) act dact dl η lam b
          (fun c : Fin b => pg (muTh T μ ks (nzClip 1 ε0) act dact dl η lam b) 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip 1 ε0) act dact dl η lam) b
            (muTh T μ ks (nzClip 1 ε0) act dact dl η lam b) ξ)
        = act (ξ ⟨0, hb0⟩) * act (ξ ⟨0, hb0⟩) := by
    intro ξ
    have hp : posOf T b = 0 := posOf_eq T (by unfold bsz; omega)
    have hs : stepOf T b = 0 := stepOf_eq T (by unfold bsz; omega)
    unfold muPsi
    rw [hp, hs, if_pos ⟨by rw [hbdef]; unfold pIdx; omega, hT, le_rfl⟩, h1M_zero]
    have := muRow_first T μ ks (nzClip 1 ε0) act dact dl η lam (k := 0) (by norm_num) hb0 ξ
    simp only [muRow] at this
    rw [this]
  obtain ⟨x0, hx0⟩ : ∃ x, act x ≠ 0 := by
    by_cases h0 : act 0 = 0
    · exact ⟨1, fun h1 => one_ne_zero (hinj (h1.trans h0.symm))⟩
    · exact ⟨0, h0⟩
  have hpl : Plx fun ξ : Fin b → ℝ => act (ξ ⟨0, hb0⟩) := (plx_coord _).comp ha
  obtain ⟨L, p, hpl'⟩ := hpl.pl
  have := isOpenPosMeasure_stdPi b
  exact lt_of_lt_of_eq (integral_pos_of_integrable_nonneg_nonzero (μ := stdPi b) (x := fun _ => x0)
    (hpl'.continuous.mul hpl'.continuous) (integrable_sq_of_pl hpl') (fun ξ => mul_self_nonneg _) (mul_ne_zero hx0 hx0))
    (integral_congr_ae (ae_of_all _ fun ξ => (hint ξ).symm))

include hd in
/-- E[δ_0²] > 0: the limit moment ⟨δ_0, δ_0⟩ (ℓ' ≠ 0, act' ≠ 0, v_0 = ξ_1). -/
lemma momStar_d00_pos (hT : 0 < T) (hdact : ∀ x, dact x ≠ 0) (hdl : ∀ f, dl f ≠ 0) : 0 < MS (qIdx T 0 0) := by
  have hb : qIdx T 0 0 < tK T := idx_lt_tK T (by unfold bsz; omega) (Nat.zero_le T)
  rw [← momStar_clip_eq 1 hb fun a ha w hw => by
    rw [stepOf_eq_zero (lt_of_le_of_lt ha (by unfold qIdx bS bsz; omega))] at hw
    exact absurd hw (Nat.not_lt_zero w)]
  set b := qIdx T 0 0 with hbdef
  have hf : fIdx T 0 < b := by rw [hbdef]; unfold fIdx qIdx; omega
  have h1 : 1 < b := by rw [hbdef]; unfold qIdx; omega
  have hfirst : ∀ s < fIdx T 0, tMat T s ≠ tMat T (fIdx T 0) := by
    intro s hs hm
    rw [tMat_fIdx] at hm
    have hsK : s < tK T := hs.trans (fIdx_lt_tK T (Nat.zero_le T))
    refine tMat_ne_zero T hsK (fun hW => ?_) hm
    rcases (isW_iff T).1 hW with ⟨t, rfl⟩ | ⟨t, _, rfl⟩
    · exact absurd hs (not_lt.2 (by unfold fIdx; have := Nat.zero_le (bsz T * t); omega))
    · exact absurd hs (not_lt.2 (by unfold fIdx bIdx; have := Nat.zero_le (bsz T * t); omega))
  set θ := muTh T μ ks (nzClip 1 ε0) act dact dl η lam b
  set c := pg θ 4 (outIdx T 0) (outIdx T 0)
  set Lf := pg θ 0 (fIdx T 0) (fIdx T 0)
  have hint : ∀ ξ : Fin b → ℝ,
      muPsi T μ ks (nzClip 1 ε0) act dact dl η lam b (fun c : Fin b => pg θ 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip 1 ε0) act dact dl η lam) b θ ξ)
        = (dl c * ξ ⟨1, h1⟩ * dact (Lf * ξ ⟨fIdx T 0, hf⟩)) * (dl c * ξ ⟨1, h1⟩ * dact (Lf * ξ ⟨fIdx T 0, hf⟩)) := by
    intro ξ
    have hp : posOf T b = T + 2 := posOf_eq T (by unfold bsz; omega)
    have hs : stepOf T b = 0 := stepOf_eq T (by unfold bsz; omega)
    unfold muPsi
    rw [hp, hs, if_neg (by omega), if_neg (by omega), if_pos ⟨by rw [hbdef]; unfold qIdx; omega, le_rfl, by omega,
      by omega⟩, show T + 2 - (T + 2) = 0 by omega]
    have hv : ∀ (u m : ℕ → ℝ), d2M T μ ks (nzClip 1 ε0) act dact dl η lam u m 0
        = dl (m (outIdx T 0)) * u 1 * dact (u (fIdx T 0)) := by
      intro u m
      unfold d2M vM
      rw [h2M_eq]
      simp
    rw [hv]
    have hx1 := muRow_first T μ ks (nzClip 1 ε0) act dact dl η lam (k := 1) (by norm_num) h1 ξ
    simp only [muRow] at hx1
    have hzf : eg (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip 1 ε0) act dact dl η lam) b θ ξ) (fIdx T 0)
        = Lf * ξ ⟨fIdx T 0, hf⟩ := by
      simp only [eg, dif_pos hf]
      exact zG_first_use (tMat T) (tTr T) (fun _ => 1) _ hfirst b hf θ ξ
    have hmo : eg (fun c : Fin b => pg θ 4 c c) (outIdx T 0) = c := by
      simp only [eg, dif_pos (show outIdx T 0 < b by rw [hbdef]; unfold outIdx qIdx; omega)]
      rfl
    rw [hx1, hzf, hmo]
  unfold muMomStar
  have hpl : Plx fun ξ : Fin b → ℝ => dl c * ξ ⟨1, h1⟩ * dact (Lf * ξ ⟨fIdx T 0, hf⟩) :=
    ((plx_const _).mul (plx_coord _)).mul (((plx_const _).mul (plx_coord _)).comp hd)
  obtain ⟨L, p, hpl'⟩ := hpl.pl
  have := isOpenPosMeasure_stdPi b
  have hne : dl c * (fun _ : Fin b => (1 : ℝ)) ⟨1, h1⟩ * dact (Lf * (fun _ : Fin b => (1 : ℝ)) ⟨fIdx T 0, hf⟩) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (hdl c) one_ne_zero) (hdact _)
  exact lt_of_lt_of_eq (integral_pos_of_integrable_nonneg_nonzero (μ := stdPi b) (x := fun _ => 1)
    (hpl'.continuous.mul hpl'.continuous) (integrable_sq_of_pl hpl') (fun ξ => mul_self_nonneg _) (mul_ne_zero hne hne))
    (integral_congr_ae (ae_of_all _ fun ξ => (hint ξ).symm))

include ha hd in
/-- **τ*_0 > 0**: the limit Frobenius moment of the first Nesterov input is (1 + μ)² E[δ_0²] E[x_0²]. -/
theorem tau0_pos (hT : 0 < T) (hμ : μ ≠ -1) (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0)
    (hdl : ∀ f, dl f ≠ 0) : 0 < tauM T μ MS 0 := by
  have hgd : gd T MS 0 = Matrix.of fun _ _ : Fin 1 => MS (qIdx T 0 0) := by
    ext r s; simp [gd, Fin.fin_one_eq_zero r, Fin.fin_one_eq_zero s]
  have hgx : gx T MS 0 = Matrix.of fun _ _ : Fin 1 => MS (pIdx T 0 0) := by
    ext r s; simp [gx, Fin.fin_one_eq_zero r, Fin.fin_one_eq_zero s]
  have hn : nest μ 0 = Matrix.diagonal fun _ : Fin 1 => 1 + μ := by
    unfold nest; congr 1; funext s; simp [Fin.fin_one_eq_zero s]
  unfold tauM
  rw [hgd, hgx, hn, gramTr_one]
  have hc : 1 + μ ≠ 0 := fun h => hμ (by linarith)
  have hP := momStar_d00_pos (μ := μ) (ks := ks) (η := η) (lam := lam) (ε0 := ε0) (act := act) (dl := dl) hd hT hdact hdl
  have hQ := momStar_x00_pos (μ := μ) (ks := ks) (η := η) (lam := lam) (ε0 := ε0) (dact := dact) (dl := dl) ha hT hinj
  have := mul_pos (mul_pos (mul_self_pos.2 hc) hP) hQ
  nlinarith [this]

include ha hd hl hε in
/-- **T executed Muon steps in the limit, the clip internal.** Round 2's hypotheses on act, act', ℓ' (Lipschitz;
    act injective and bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0), ε0 ≥ 0, μ ≠ −1 and τ*_w > 0 for
    1 ≤ w < T: every moment and pseudo-Lipschitz G-var average of the executed program and the executed network's
    output after t ≤ T steps converge in probability to the executed program's limit row map values. -/
theorem muon_exec_limit_final (hη : η ≠ 0) (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0)
    (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B) (hμ : μ ≠ -1)
    (hτ : ∀ w, 1 ≤ w → w < T → 0 < tauM T μ MS w) :
    (∀ b < tK T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |muMo T μ ks (nzExec ε0) act dact dl η lam Ws b
        - MS b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (muG T μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
              (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ) ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ t ≤ T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
        (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1
        (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0] - MS (outIdx T t)|}) atTop (𝓝 0)) := by
  have hpos : ∀ w < T, 0 < tauM T μ MS w := by
    intro w hw
    rcases Nat.eq_zero_or_pos w with rfl | hw1
    · exact tau0_pos ha hd hw hμ hinj hdact hdl
    · exact hτ w hw1 hw
  obtain ⟨κ, hκ, hlt⟩ := exists_pos_lt (fun w => tauM T μ MS w) T hpos
  have hc : ∀ a < tK T, ∀ w < stepOf T a, κ ≤ tauM T μ MS w := fun a ha w hw =>
    (hlt w (lt_of_lt_of_le hw (stepOf_le_of_lt_tK ha))).le
  have hnz := lip_nzClip (ε0 := ε0) hκ hε
  have hND := muon_nonDegenerate (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam)
    (jointPL_muPhi ha hd hl hnz) hη hinj hdact hdact2 hdl hbd
  have hmom : ∀ b < tK T, muMomStar T μ ks (nzClip κ ε0) act dact dl η lam b = MS b := fun b hb =>
    momStar_clip_eq κ hb fun a ha => hc a (lt_of_le_of_lt ha hb)
  have hτc : ∀ w < T, κ < tauM T μ (muMomStar T μ ks (nzClip κ ε0) act dact dl η lam) w := by
    intro w hw
    rw [tauM_congr _ MS hw.le fun b hb => hmom b (lt_of_lt_of_le hb (by
      have := Nat.mul_le_mul_left (bsz T) (show w + 1 ≤ T + 1 by omega)
      unfold bS tK; omega))]
    exact hlt w hw
  obtain ⟨h1, h2, h3⟩ := muon_exec_limit ha hd hl hκ hε hND hτc
  refine ⟨fun b hb => ?_, fun f L p hf => ?_, fun t ht => ?_⟩
  · rw [← hmom b hb]; exact h1 b hb
  · have hz := zG_clip_eq κ (le_refl (tK T)) hc
    have h := h2 f L p hf
    rw [hz] at h
    exact h
  · have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) ht
    rw [← hmom _ hk]; exact h3 t ht

end Final

end TensorEngine.Programs.GenX.Muon
