/- Nonzero limit pivots of the relu NormAdam program (every use of W), the slopes of the no-atom proofs of
   `ReluNull.lean`.

   The tanh proof (`Pivots.lean`) used continuity of the residual (act injective, act' never 0), which relu violates.
   The pivot is the L² norm of the Gram-Schmidt residual
   (`NonSmooth.pivot_ne_pw`), nonzero as soon as the residual is nonzero on a set of positive Gaussian measure, which
   Fubini (`stdPi_pos_of_sections`) reduces to sections along the coordinate of the previous use:
   * forward use of W at step t ≥ 1: along the coordinate of the transposed use at step t − 1, on the event
     {h1_(t-1) > R} (positive measure, `pos_h1_R`) the input x1_t = g_t h1_t s(μ_t) is a continuous function of the row
     value y of that coordinate, and it is not constant (`fwd_form`): the product of the trained gain and the
     first-layer pre-activation, each moved by Adam's newest entry, has different limits as y → ±∞
     (`AdamMlp.gain_sep`);
   * transposed use at step t: along the coordinate of the forward use at step t, the input ℓ'(f_t) v_t relu'(h2_t)
     jumps (h2_t affine in it with slope the forward pivot) on {v_t ≠ 0}, which has positive measure
     (v_t ≥ ξ_1 − |η| · bound). -/
import TensorEngine.Proofs.NormAdam.AdamLimit
import TensorEngine.Proofs.NormAdam.ReluPos
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

lemma sc_ideal (u m : ℕ → ℝ) (t : ℕ) : sc c (idealZ c Fs Gs u m) t = c.scale (m (muI t)) := by
  unfold sc
  rw [idealZ_mu]

/-- η_G H + η σ G ≠ 0 for H beyond |η| B_g/|η_G| (B_g bounds |G|; G = γ ≠ 0 when η_G = 0), σ = ±1, when η ≠ 0 or
    η_G ≠ 0. -/
lemma sep_cond {ηG η γ G H Bg σ : ℝ} (hη : η ≠ 0 ∨ ηG ≠ 0) (hγ : γ ≠ 0) (hG : ηG = 0 → G = γ) (hGb : |G| ≤ Bg)
    (hH : |η| * Bg / |ηG| < H) (hσ : σ = 1 ∨ σ = -1) : ηG * H + η * σ * G ≠ 0 := by
  have hσ1 : |σ| = 1 := by rcases hσ with rfl | rfl <;> simp
  by_cases hηG : ηG = 0
  · rw [hηG, zero_mul, zero_add, hG hηG]
    exact mul_ne_zero (mul_ne_zero (hη.resolve_right fun h => h hηG) (by
      rintro rfl
      simp at hσ1)) hγ
  · intro h
    have h1 : |ηG * H| = |η * σ * G| := by rw [show ηG * H = -(η * σ * G) by linarith, abs_neg]
    rw [abs_mul, abs_mul, abs_mul, hσ1, mul_one] at h1
    have h2 : |η| * Bg < |ηG| * H := by
      rw [div_lt_iff₀ (abs_pos.2 hηG)] at hH
      linarith
    have h3 : |η| * |G| ≤ |η| * Bg := mul_le_mul_of_nonneg_left hGb (abs_nonneg _)
    have hHpos : 0 ≤ H := by
      by_contra hneg
      push Not at hneg
      have : |η| * Bg / |ηG| < 0 := hH.trans hneg
      have hBg : 0 ≤ Bg := (abs_nonneg G).trans hGb
      exact absurd this (not_lt.2 (by positivity))
    rw [abs_of_nonneg hHpos] at h1
    linarith

section Fwd

variable (H0 : ReluHyp c Fs Gs)

include H0

/-- **The first layer and the gain after the step at the transposed use of step t'** (rows agreeing below bI t', h1_t'
    > 0), as functions of the row value y = u'(bI t'): the newest entry of each history is affine in y. -/
lemma succ_form {u0 u' m : ℕ → ℝ} {t' : ℕ} (hu : ∀ i < bI t', u0 i = u' i)
    (hpos : 0 < h1 c u0 (idealZ c Fs Gs u0 m) t') :
    h1 c u' (idealZ c Fs Gs u' m) (t' + 1) = h1 c u0 (idealZ c Fs Gs u0 m) t' - c.η * AdamMlp.adNew c.adam
        (fun r : Fin (t' + 1) => c.dact (h1 c u0 (idealZ c Fs Gs u0 m) r) * dA c u0 (idealZ c Fs Gs u0 m) r)
        (gm c u0 (idealZ c Fs Gs u0 m) t' * sc c (idealZ c Fs Gs u0 m) t' * u' (bI t')
          + (-(gm c u0 (idealZ c Fs Gs u0 m) t' * sc c (idealZ c Fs Gs u0 m) t' * c.η
              * idealZ c Fs Gs u0 m (5 * t' + 3))
            - h1 c u0 (idealZ c Fs Gs u0 m) t' * idealZ c Fs Gs u0 m (5 * t' + 4)
              * sc c (idealZ c Fs Gs u0 m) t' ^ 3)) ∧
    gm c u' (idealZ c Fs Gs u' m) (t' + 1) = gm c u0 (idealZ c Fs Gs u0 m) t' - c.ηG * AdamMlp.adNew c.adam
        (fun r : Fin (t' + 1) => gG c u0 (idealZ c Fs Gs u0 m) r)
        (h1 c u0 (idealZ c Fs Gs u0 m) t' * sc c (idealZ c Fs Gs u0 m) t' * u' (bI t')
          + -(c.η * idealZ c Fs Gs u0 m (5 * t' + 3) * h1 c u0 (idealZ c Fs Gs u0 m) t'
            * sc c (idealZ c Fs Gs u0 m) t')) := by
  have hDh : c.dact (h1 c u0 (idealZ c Fs Gs u0 m) t') = 1 := by
    rw [H0.dact]
    exact ite_eq_left hpos
  have hAa : aa c u0 (idealZ c Fs Gs u0 m) t' = h1 c u0 (idealZ c Fs Gs u0 m) t' := by
    rw [aa, H0.act, Ops.relu_real, max_eq_left hpos.le]
  constructor
  · rw [piv_h1_succ u0 u' m t' hu]
    unfold AdamMlp.adNew
    simp only [hDh, hAa]
    congr 3
    funext r
    split_ifs
    · ring
    · rfl
  · rw [piv_gm_succ u0 u' m t' hu]
    unfold AdamMlp.adNew
    simp only [hAa]
    congr 3
    funext r
    split_ifs
    · ring
    · rfl

/-- **The forward input at step t' + 1 along the coordinate of the transposed use at step t'**: where
    h1_t' > R, x1_(t'+1) of the row with that coordinate moved is a continuous nonconstant function Φ of the row
    value y of the coordinate (η ≠ 0 or η_G ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1). -/
theorem fwd_form (hη : c.η ≠ 0 ∨ c.ηG ≠ 0) (hγ : c.γ ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (t' : ℕ) :
    ∃ R, ∀ {u : ℕ} (hj : bI t' < u) (ξ : Fin u → ℝ),
      R < h1 c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t' →
      ∃ Φ : ℝ → ℝ, Continuous Φ ∧ (∃ y1 y2, Φ y1 ≠ Φ y2) ∧ ∀ x : ℝ,
        x1 c ((limP c T Fs Gs).pRow u (Function.update ξ ⟨bI t', hj⟩ x))
          (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ ⟨bI t', hj⟩ x)) ((limP c T Fs Gs).pMom u)) (t' + 1)
        = Φ ((limP c T Fs Gs).pRow u ξ (bI t') + GenX.pg ((limP c T Fs Gs).star u) 0 (bI t') (bI t') * (x - ξ ⟨bI t', hj⟩)) := by
  obtain ⟨Bd, hBd0, hBd⟩ := AdamMlp.adS_bound H0.hc.β₂pos H0.hc.β₂lt H0.hc.εAdam (c := c.adam) (t' + 1)
  obtain ⟨Bg, hBg0, hBg⟩ := gm_bound H0.hc t'
  refine ⟨|c.η| * Bd + |c.η| * Bg / |c.ηG| + 1, fun {u} hj ξ hR => ?_⟩
  set j : Fin u := ⟨bI t', hj⟩ with hjdef
  set m := (limP c T Fs Gs).pMom u with hm
  set u0 := (limP c T Fs Gs).pRow u ξ with hu0
  set L := GenX.pg ((limP c T Fs Gs).star u) 0 (bI t') (bI t') with hLdef
  have hR0 : 0 ≤ |c.η| * Bd + |c.η| * Bg / |c.ηG| + 1 := by positivity
  have hHpos : 0 < h1 c u0 (idealZ c Fs Gs u0 m) t' := lt_of_le_of_lt hR0 hR
  have hGb := hBg u0 (idealZ c Fs Gs u0 m)
  have hGinit : c.ηG = 0 → gm c u0 (idealZ c Fs Gs u0 m) t' = c.γ := fun h => gm_eq_init (Or.inl h)
  have hform : ∀ x : ℝ, _ ∧ _ := fun x => by
    have := succ_form H0 (u' := (limP c T Fs Gs).pRow u (Function.update ξ j x)) (m := m)
      (fun i hi => (ParamControlled.Spec.pRow_update_lt ξ j x hi).symm) hHpos
    rwa [ParamControlled.Spec.pRow_update_self ξ j x] at this
  have hsc1 : ∀ x : ℝ, sc c (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ j x)) m) (t' + 1)
      = c.scale (m (muI (t' + 1))) := fun x => sc_ideal _ _ _
  have hS1 : c.scale (m (muI (t' + 1))) ≠ 0 := (H0.hc.scalePos _).ne'
  have hs : 0 < sc c (idealZ c Fs Gs u0 m) t' := H0.hc.scalePos _
  have hx1 : ∀ x : ℝ, 0 < h1 c ((limP c T Fs Gs).pRow u (Function.update ξ j x))
      (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ j x)) m) (t' + 1) → x1 c ((limP c T Fs Gs).pRow u
        (Function.update ξ j x)) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ j x)) m) (t' + 1)
      = gm c ((limP c T Fs Gs).pRow u (Function.update ξ j x))
          (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ j x)) m) (t' + 1)
        * h1 c ((limP c T Fs Gs).pRow u (Function.update ξ j x))
          (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ j x)) m) (t' + 1) * c.scale (m (muI (t' + 1))) :=
    fun x hx => by
      unfold x1 aa
      rw [hsc1 x, H0.act, Ops.relu_real, max_eq_left hx.le]
  generalize hG : gm c u0 (idealZ c Fs Gs u0 m) t' = G at *
  generalize hH : h1 c u0 (idealZ c Fs Gs u0 m) t' = H at *
  generalize hs' : sc c (idealZ c Fs Gs u0 m) t' = s at *
  generalize hZ3 : idealZ c Fs Gs u0 m (5 * t' + 3) = Z3 at *
  generalize hτ : idealZ c Fs Gs u0 m (5 * t' + 4) = τ at *
  generalize hgh : (fun r : Fin (t' + 1) => c.dact (h1 c u0 (idealZ c Fs Gs u0 m) r)
    * dA c u0 (idealZ c Fs Gs u0 m) r) = gh at *
  generalize hgg : (fun r : Fin (t' + 1) => gG c u0 (idealZ c Fs Gs u0 m) r) = gg at *
  have hcg := AdamMlp.adNew_continuous (c := c.adam) H0.hc.β₂pos H0.hc.β₂lt H0.hc.εAdam gg
  have hch := AdamMlp.adNew_continuous (c := c.adam) H0.hc.β₂pos H0.hc.β₂lt H0.hc.εAdam gh
  have hηBd : ∀ q, |c.η * AdamMlp.adNew c.adam gh q| ≤ |c.η| * Bd := fun q =>
    (abs_mul _ _).trans_le (mul_le_mul_of_nonneg_left (hBd _) (abs_nonneg _))
  have hH1 : ∀ q, 0 < H - c.η * AdamMlp.adNew c.adam gh q := fun q => by
    have := (abs_le.1 (hηBd q)).2
    have : 0 ≤ |c.η| * Bg / |c.ηG| := by positivity
    linarith
  refine ⟨fun y => (G - c.ηG * AdamMlp.adNew c.adam gg (H * s * y + -(c.η * Z3 * H * s)))
      * (H - c.η * AdamMlp.adNew c.adam gh (G * s * y + (-(G * s * c.η * Z3) - H * τ * s ^ 3)))
      * c.scale (m (muI (t' + 1))), ?_, ?_, fun x => ?_⟩
  · exact ((continuous_const.sub (continuous_const.mul (hcg.comp (by fun_prop)))).mul
      (continuous_const.sub (continuous_const.mul (hch.comp (by fun_prop))))).mul continuous_const
  · have hHR : |c.η| * Bg / |c.ηG| < H := by
      have : 0 ≤ |c.η| * Bd := by positivity
      linarith
    have hsepc : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → c.ηG * H + c.η * σ * G ≠ 0 := fun σ hσ =>
      sep_cond hη hγ hGinit hGb hHR hσ
    obtain ⟨y1, y2, hy⟩ := AdamMlp.gain_sep (c := c.adam) hβ0 hβ1 H0.hc.β₂pos H0.hc.β₂lt gh gg
      (a₁ := G * s) (a₂ := H * s) (b₁ := -(G * s * c.η * Z3) - H * τ * s ^ 3) (b₂ := -(c.η * Z3 * H * s))
      (H := H) (G := G) (η := c.η) (ηG := c.ηG) (mul_pos (hR0.trans_lt hR) hs) (by
        rcases lt_trichotomy G 0 with hGn | hG0 | hGp
        · exact Or.inl ⟨-1, Or.inr ⟨rfl, mul_neg_of_neg_of_pos hGn hs⟩, hsepc _ (Or.inr rfl)⟩
        · refine Or.inr ⟨by rw [hG0, zero_mul], mul_ne_zero ?_ (hH1 _).ne'⟩
          exact fun h0 => hγ ((hGinit h0).symm.trans hG0)
        · exact Or.inl ⟨1, Or.inl ⟨rfl, mul_pos hGp hs⟩, hsepc _ (Or.inl rfl)⟩)
    exact ⟨y1, y2, fun h => hy (mul_right_cancel₀ hS1 h)⟩
  · obtain ⟨hh1, hgm1⟩ := hform x
    rw [hx1 x (by
      rw [hh1]
      exact hH1 _), hh1, hgm1]

end Fwd

/-! ### The pivots of all uses of W -/

section Piv

variable (H0 : ReluHyp c Fs Gs)

include H0

omit H0 in
lemma inp_fI {t u : ℕ} (hu : u = fI t) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
      = x1 c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t := by
  rw [piv_inp]
  have h := phiRow_fI c t ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u))
  rw [← hu] at h
  exact h

omit H0 in
lemma inp_bI {t u : ℕ} (hu : u = bI t) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
      = dd c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t := by
  rw [piv_inp]
  have h := phiRow_bI c t ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u))
  rw [← hu] at h
  exact h

omit H0 in
lemma ne_scaled {k B y : ℝ} (hk : k ≠ 0) : k * y - B ≠ 0 ↔ y - B / k ≠ 0 := by
  rw [sub_ne_zero, sub_ne_zero, Ne, Ne, eq_div_iff hk, mul_comm]

/-- The transposed use of W at step t < T has a nonzero pivot when the forward use at step t and every use at an
    earlier step have, and ℓ'(f*_t) ≠ 0. -/
theorem piv_bwd {t u : ℕ} (hdl : c.dl (fLim c T Fs Gs t) ≠ 0) (hu : u = bI t) (htT : t < T)
    (hF : (limP c T Fs Gs).piv (fI t)) (ih : ∀ m < t, (limP c T Fs Gs).piv (fI m) ∧ (limP c T Fs Gs).piv (bI m)) : (limP c T Fs Gs).piv u := by
  have hdl' : c.dl ((limP c T Fs Gs).pMom u (oI t)) ≠ 0 := by
    rw [hu]
    exact hdl
  have hBK : u < K T := by
    rw [hu]
    exact bI_lt_K htT
  have hjlt : fI t < u := by
    rw [hu]
    unfold fI bI
    omega
  have h1u : 1 < u := by
    rw [hu]
    unfold bI
    omega
  have hL : GenX.pg ((limP c T Fs Gs).star u) 0 (fI t) (fI t) ≠ 0 := piv_slope_pw H0.pair.prog hjlt hF
  have hprev : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → (limP c T Fs Gs).piv s := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) (hu ▸ hcl)
    have hst : s = bI ((s - 3) / 5) := by
      unfold bI
      omega
    have ht' : (s - 3) / 5 < t := by
      rw [hu] at hs
      unfold bI at hs
      omega
    rw [hst]
    exact (ih _ ht').2
  have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < (⟨fI t, hjlt⟩ : Fin u) := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) (hu ▸ hcl)
    show s < fI t
    rw [hu] at hs
    unfold bI at hs
    unfold fI
    omega
  obtain ⟨Bv, hBv0, hBv⟩ := AdamMlp.Uf_bound H0.hc.adam t
  have hne1 : (⟨1, h1u⟩ : Fin u) ≠ ⟨fI t, hjlt⟩ := by
    intro h
    have := congrArg Fin.val h
    simp only at this
    unfold fI at this
    omega
  refine piv_of_resid_pos H0.pair.prog hBK hprev ?_
  have hAm : MeasurableSet {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩} :=
    measurableSet_lt measurable_const (measurable_pi_apply _)
  have hApos : stdPi u {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩} ≠ 0 := by
    refine stdPi_pos_of_sections (⟨1, h1u⟩ : Fin u) hAm MeasurableSet.univ (fun _ _ => by simp) (by simp)
      fun ξ _ => ?_
    have e : {x : ℝ | Function.update ξ (⟨1, h1u⟩ : Fin u) x ∈ {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩}}
        = {x : ℝ | 0 < 1 * x + (-(|c.η| * Bv))} := by
      ext x
      simp only [Set.mem_ofPred_eq, Function.update_self]
      constructor <;> intro hx <;> linarith
    rw [e]
    exact volume_affine_pos_ne one_ne_zero
  refine stdPi_pos_of_sections (⟨fI t, hjlt⟩ : Fin u) ((meas_res H0 u) (measurableSet_singleton 0).compl) hAm
    (fun ξ x => ?_) hApos fun ξ hξ => ?_
  · simp only [Set.mem_ofPred_eq]
    rw [Function.update_of_ne hne1]
  · replace hξ : |c.η| * Bv < ξ ⟨1, h1u⟩ := hξ
    have hone : (limP c T Fs Gs).pRow u ξ 1 = ξ ⟨1, h1u⟩ := piv_row_first c T Fs Gs (k := 1) (by norm_num) h1u ξ
    have hv0 : vv c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t ≠ 0 := by
      have hvv : vv c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t
          = (limP c T Fs Gs).pRow u ξ 1 - c.η * AdamMlp.Uf c.adam t (fun r : Fin t => gV c ((limP c T Fs Gs).pRow u ξ)
              (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) r) := rfl
      rw [hvv, hone]
      have hb := (abs_le.1 ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_left (hBv (fun r : Fin t =>
        gV c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) r)) (abs_nonneg c.η)))).2
      intro h0
      linarith
    set r0 := (limP c T Fs Gs).pRow u ξ
    set mo := (limP c T Fs Gs).pMom u
    set L := GenX.pg ((limP c T Fs Gs).star u) 0 (fI t) (fI t) with hLdef
    have hdd : ∀ x : ℝ, dd c ((limP c T Fs Gs).pRow u (Function.update ξ ⟨fI t, hjlt⟩ x))
        (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ ⟨fI t, hjlt⟩ x)) mo) t
        = c.dl (idealZ c Fs Gs r0 mo (5 * t + 2)) * vv c r0 (idealZ c Fs Gs r0 mo) t
          * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t - L * ξ ⟨fI t, hjlt⟩)) := by
      intro x
      have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 ((limP c T Fs Gs).pRow u (Function.update ξ ⟨fI t, hjlt⟩ x))
        mo t (L * (x - ξ ⟨fI t, hjlt⟩)) (fun i hi => (ParamControlled.Spec.pRow_update_lt ξ ⟨fI t, hjlt⟩ x hi).symm)
        (ParamControlled.Spec.pRow_update_self ξ ⟨fI t, hjlt⟩ x)
      unfold dd
      rw [hsh.1, hsh.2.1, hsh.2.2, H0.dact]
      congr 2
      ring
    have e : {x : ℝ | Function.update ξ (⟨fI t, hjlt⟩ : Fin u) x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1)
          (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
        = {x : ℝ | c.dl (idealZ c Fs Gs r0 mo (5 * t + 2)) * vv c r0 (idealZ c Fs Gs r0 mo) t
            * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t - L * ξ ⟨fI t, hjlt⟩))
          - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u u
            (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
          - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ) ≠ 0} := by
      ext x
      simp only [Set.mem_ofPred_eq]
      rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) ⟨fI t, hjlt⟩ hj ξ x,
        inp_bI hu, hdd x]
    rw [e]
    rw [idealZ_oI]
    exact vol_heav_ne (mul_ne_zero hdl' hv0) hL

variable (hη : c.η ≠ 0 ∨ c.ηG ≠ 0) (hγ : c.γ ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)

include hη hγ hβ0 hβ1

/-- The forward use of W at step t ≤ T has a nonzero pivot when every use at an earlier step has. -/
theorem piv_fwd {t u : ℕ} (hu : u = fI t) (htT : t ≤ T)
    (ih : ∀ m < t, (limP c T Fs Gs).piv (fI m) ∧ (limP c T Fs Gs).piv (bI m)) : (limP c T Fs Gs).piv u := by
  have hFK : u < K T := by
    rw [hu]
    exact fI_lt_K htT
  have hprev : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → (limP c T Fs Gs).piv s := by
    intro s hs hcl
    have hcs := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
    have hst : s = fI ((s - 3) / 5) := by
      unfold fI
      omega
    have ht' : (s - 3) / 5 < t := by
      rw [hu] at hs
      unfold fI at hs
      omega
    rw [hst]
    exact (ih _ ht').1
  refine piv_of_resid_pos H0.pair.prog hFK hprev ?_
  cases t with
  | zero =>
      have h0u : 0 < u := by
        rw [hu]
        unfold fI
        omega
      have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < (⟨0, h0u⟩ : Fin u) := by
        intro s hs hcl
        have := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
        rw [hu] at hs
        unfold fI at hs
        omega
      refine stdPi_pos_of_sections (⟨0, h0u⟩ : Fin u) ((meas_res H0 u) (measurableSet_singleton 0).compl)
        MeasurableSet.univ (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have hx1 : ∀ x : ℝ, x1 c ((limP c T Fs Gs).pRow u (Function.update ξ ⟨0, h0u⟩ x))
          (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ ⟨0, h0u⟩ x)) ((limP c T Fs Gs).pMom u)) 0
          = (c.γ * c.scale ((limP c T Fs Gs).pMom u (muI 0))) * Ops.relu x := fun x => by
        unfold x1 aa
        rw [gm_zero, h1_zero, sc_ideal, H0.act, piv_row_first c T Fs Gs (k := 0) (by norm_num) h0u]
        simp only [Function.update_self]
        ring
      have hk : c.γ * c.scale ((limP c T Fs Gs).pMom u (muI 0)) ≠ 0 := mul_ne_zero hγ (H0.hc.scalePos _).ne'
      have e : {x : ℝ | Function.update ξ (⟨0, h0u⟩ : Fin u) x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1)
            (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
          = {x : ℝ | Ops.relu (1 * x + 0) - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u u
              (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
            - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ)
              / (c.γ * c.scale ((limP c T Fs Gs).pMom u (muI 0))) ≠ 0} := by
        ext x
        simp only [Set.mem_ofPred_eq, one_mul, add_zero]
        rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) ⟨0, h0u⟩ hj ξ x,
          inp_fI hu, hx1 x]
        exact ne_scaled hk
      rw [e]
      exact vol_relu_ne one_ne_zero
  | succ t' =>
      have hjlt : bI t' < u := by
        rw [hu]
        unfold bI fI
        omega
      have hBp : (limP c T Fs Gs).piv (bI t') := (ih t' (Nat.lt_succ_self t')).2
      have hu0 : 0 < u := by omega
      have hL : GenX.pg ((limP c T Fs Gs).star u) 0 (bI t') (bI t') ≠ 0 := piv_slope_pw H0.pair.prog hjlt hBp
      obtain ⟨R, hRs⟩ := fwd_form (T := T) H0 hη hγ hβ0 hβ1 t'
      have hA := pos_h1_R H0 hu0 t' (fun s' hs' => ⟨by
        rw [hu]
        unfold bI fI
        omega, (ih s' (by omega)).2⟩) R
      have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < (⟨bI t', hjlt⟩ : Fin u) := by
        intro s hs hcl
        have := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
        show s < bI t'
        rw [hu] at hs
        unfold fI at hs
        unfold bI
        omega
      refine stdPi_pos_of_sections (⟨bI t', hjlt⟩ : Fin u) ((meas_res H0 u) (measurableSet_singleton 0).compl)
        (measurableSet_lt measurable_const (meas_h1 H0 u t')) (fun ξ x => ?_) hA fun ξ hξ => ?_
      · simp only [Set.mem_ofPred_eq]
        rw [h1_update ξ ⟨bI t', hjlt⟩ x t' (show muI t' ≤ bI t' by
          unfold muI bI
          omega)]
      · obtain ⟨Φ, hcont, ⟨y1, y2, hne⟩, hform⟩ := hRs hjlt ξ hξ
        set y0 := (limP c T Fs Gs).pRow u ξ (bI t')
        set L := GenX.pg ((limP c T Fs Gs).star u) 0 (bI t') (bI t') with hLdef
        have e : {x : ℝ | Function.update ξ (⟨bI t', hjlt⟩ : Fin u) x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1)
              (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
            = {x : ℝ | Φ (y0 + L * (x - ξ ⟨bI t', hjlt⟩)) - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs)
                ((limP c T Fs Gs).star u) u u (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
              - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ) ≠ 0} := by
          ext x
          simp only [Set.mem_ofPred_eq]
          rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) ⟨bI t', hjlt⟩ hj ξ x,
            inp_fI hu, hform x]
        rw [e]
        refine vol_ne_of_cont (x1 := ξ ⟨bI t', hjlt⟩ + (y1 - y0) / L)
          (x2 := ξ ⟨bI t', hjlt⟩ + (y2 - y0) / L) (hcont.comp (by fun_prop)) ?_ _
        have h1 : y0 + L * (ξ ⟨bI t', hjlt⟩ + (y1 - y0) / L - ξ ⟨bI t', hjlt⟩) = y1 := by
          field_simp
          ring
        have h2 : y0 + L * (ξ ⟨bI t', hjlt⟩ + (y2 - y0) / L - ξ ⟨bI t', hjlt⟩) = y2 := by
          field_simp
          ring
        simp only [Function.comp_apply, h1, h2]
        exact hne

/-- **Every pivot of W used again is nonzero** (forward and transposed use at every step t < T), when
    ℓ'(f*_t) ≠ 0 for t < T. -/
theorem relu_piv_all (hdl : ∀ t < T, c.dl (fLim c T Fs Gs t) ≠ 0) :
    ∀ t < T, (limP c T Fs Gs).piv (fI t) ∧ (limP c T Fs Gs).piv (bI t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hF := piv_fwd H0 hη hγ hβ0 hβ1 (u := fI t) rfl htT.le fun m hm => ih m hm (hm.trans htT)
  exact ⟨hF, piv_bwd H0 (hdl t htT) rfl htT hF fun m hm => ih m hm (hm.trans htT)⟩

/-- The last forward use of W (step T, not used again) also has a nonzero pivot. -/
theorem relu_piv_last (hdl : ∀ t < T, c.dl (fLim c T Fs Gs t) ≠ 0) : (limP c T Fs Gs).piv (fI T) :=
  piv_fwd H0 hη hγ hβ0 hβ1 (u := fI T) rfl le_rfl fun m hm => relu_piv_all H0 hη hγ hβ0 hβ1 hdl m hm

end Piv

end TensorEngine.Programs.NormAdamExec
