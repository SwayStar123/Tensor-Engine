/- Nondegeneracy of the relu Adam program: every limit pivot that `NonDegenerateG` asks for is nonzero.

   The tanh proof (`Programs/Adam/Pivots.lean`) used `GenX.pivot_ne_of_dep` (continuity of the residual: act
   injective, act' never 0, bounded), which relu violates. As for relu with SGD (`NonSmooth/TrainPiv.lean`) the
   pivot is the L² norm of the Gram-Schmidt residual (`pivot_ne_pw`), nonzero as soon as the residual is nonzero on
   a set of positive Gaussian measure, which Fubini (`stdPi_pos_of_sections`) reduces to sections along the
   coordinate of the previous use:
   * forward use of W at step t ≥ 1: along the coordinate ξ_j of the transposed use at step t − 1, on the event
     {h1_(t-1) > |η| · bound} (positive measure, `pos_h1_R`) h1_t = h1_(t-1) − η adS(…, newest entry affine in ξ_j)
     stays positive, so the input relu(h1_t) is a continuous function of ξ_j that is not constant: Adam's update
     separates a newest gradient entry from its negative (`piv_adS_flip`, 0 ≤ β₁ < 1);
   * transposed use at step t: along the coordinate of the forward use at step t, the input ℓ'(f_t) v_t relu'(h2_t)
     jumps (h2_t affine in it with slope the forward pivot) on {v_t ≠ 0}, which has positive measure
     (v_t ≥ ξ_1 − |η| · bound). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.PivPos
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-- A continuous function with two different values is not a.e. constant: {h ≠ B} has positive length. -/
lemma vol_ne_of_cont {h : ℝ → ℝ} (hc : Continuous h) {x1 x2 : ℝ} (hne : h x1 ≠ h x2) (B : ℝ) :
    volume {x : ℝ | h x - B ≠ 0} ≠ 0 := by
  intro h0
  have hae : (fun x => h x) =ᵐ[volume] fun _ => B := by
    rw [Filter.EventuallyEq, ae_iff]
    simpa [sub_eq_zero] using h0
  have h := (Continuous.ae_eq_iff_eq volume hc continuous_const).1 hae
  exact hne ((congrFun h x1).trans (congrFun h x2).symm)

section Piv

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

include H0 in
lemma inp_fI' {t u : ℕ} (hu : u = fI t) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = Ops.relu (h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t) := by
  rw [piv_inp]
  have h := phiRow_fI c t (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u))
  rw [← hu] at h
  rw [h]
  unfold x1
  rw [H0.hc.act]

lemma inp_bI' {t u : ℕ} (hu : u = bI t) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = dd c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t := by
  rw [piv_inp]
  have h := phiRow_bI c t (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u))
  rw [← hu] at h
  exact h

variable (hη : c.η ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)

include H0 hη hβ0 hβ1

/-- The forward use of W at step t ≤ T has a nonzero pivot when every use at an earlier step has. -/
theorem piv_fwd_relu {t u : ℕ} (hu : u = fI t) (htT : t ≤ T)
    (ih : ∀ m < t, pPiv c T Fs Gs (fI m) ∧ pPiv c T Fs Gs (bI m)) : pPiv c T Fs Gs u := by
  have hFK : u < K T := by rw [hu]; unfold fI K; omega
  have hprev : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → pPiv c T Fs Gs s := by
    intro s hs hcl
    have hcs := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
    have hst : s = fI ((s - 2) / 3) := by unfold fI; omega
    have ht' : (s - 2) / 3 < t := by rw [hu] at hs; unfold fI at hs; omega
    rw [hst]
    exact (ih _ ht').1
  refine piv_of_pos H0 hFK hprev ?_
  cases t with
  | zero =>
      have h0u : 0 < u := by rw [hu]; unfold fI; omega
      set j : Fin u := ⟨0, h0u⟩ with hjdef
      have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < j := by
        intro s hs hcl
        have := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
        rw [hu] at hs
        unfold fI at hs
        omega
      refine stdPi_pos_of_sections j ((meas_res H0 u) (measurableSet_singleton 0).compl) MeasurableSet.univ
        (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs)
          (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
          = {x : ℝ | Ops.relu (1 * x + 0) - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
              (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
            - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ) ≠ 0} := by
        ext x
        simp only [Set.mem_setOf_eq]
        rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) j hj ξ x,
          inp_fI' H0 hu (Function.update ξ j x), h1_zero,
          piv_row_first c T Fs Gs (k := 0) (by norm_num) h0u]
        simp [hjdef]
      rw [e]
      exact vol_relu_ne one_ne_zero
  | succ t' =>
      have hjlt : bI t' < u := by rw [hu]; unfold bI fI; omega
      have hBp : pPiv c T Fs Gs (bI t') := (ih t' (Nat.lt_succ_self t')).2
      have hu0 : 0 < u := by omega
      set j : Fin u := ⟨bI t', hjlt⟩ with hjdef
      have hL : GenX.pg (pTh c T Fs Gs u) 0 (bI t') (bI t') ≠ 0 := piv_slope_pw H0 hjlt hBp
      obtain ⟨Bd, hBd0, hBd⟩ := adS_bound H0.hc.β₂pos H0.hc.β₂lt H0.hc.εpos (c := c) (t' + 1)
      have hA := pos_h1_R H0 hu0 t' (fun s' hs' => ⟨by rw [hu]; unfold bI fI; omega,
        (ih s' (by omega)).2⟩) (|c.η| * Bd)
      have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < j := by
        intro s hs hcl
        have hcs := piv_cls_fI T (hs.trans hFK) (hu ▸ hcl)
        show s < bI t'
        rw [hu] at hs
        unfold fI at hs
        unfold bI
        omega
      refine stdPi_pos_of_sections j ((meas_res H0 u) (measurableSet_singleton 0).compl)
        (measurableSet_lt (measurable_const (a := |c.η| * Bd)) (meas_h1 H0 u t')) (fun ξ x => ?_) hA
        fun ξ hξ => ?_
      · simp only [Set.mem_setOf_eq]
        rw [h1_update ξ j x t' (show fI t' ≤ bI t' by unfold fI bI; omega)]
      · replace hξ : |c.η| * Bd < h1 c (pRow c T Fs Gs u ξ)
            (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t' := hξ
        have hpos : 0 < h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t' :=
          lt_of_le_of_lt (by positivity) hξ
        have hDh : c.dact (h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ)
            (pMom c T Fs Gs u)) t') = 1 := by
          rw [H0.hc.dact]
          exact if_pos hpos
        obtain ⟨Lp, hLp⟩ := H0.hc.adS_pl (t' + 1)
        set hist : ℝ → Fin (t' + 1) → ℝ := fun y r => if (r : ℕ) = t' then y else
          d1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) r
            * c.dact (h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) r)
          with hhist
        set hY : ℝ → ℝ := fun y => h1 c (pRow c T Fs Gs u ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t' - c.η * adS c (hist y) with hYdef
        set Z := idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u) (3 * t' + 2) with hZ
        set L := GenX.pg (pTh c T Fs Gs u) 0 (bI t') (bI t') with hLdef
        have hh : ∀ x : ℝ, h1 c (pRow c T Fs Gs u (Function.update ξ j x))
            (idealZ c Fs Gs (pRow c T Fs Gs u (Function.update ξ j x)) (pMom c T Fs Gs u)) (t' + 1)
            = hY (pRow c T Fs Gs u ξ (bI t') + L * (x - ξ j) - c.η * Z) := by
          intro x
          rw [piv_h1_succ (pRow c T Fs Gs u ξ) _ (pMom c T Fs Gs u) t'
            (fun i hi => (piv_row_update_lt ξ j x hi).symm), piv_row_update_self ξ j x]
          simp only [hYdef, hhist, hDh, mul_one]
          rfl
        have hYc : Continuous hY := by
          have hadc : Continuous (fun g : Fin (t' + 1) → ℝ => adS c g) := hLp.continuous
          have hhc : Continuous hist := continuous_pi fun r => by
            simp only [hhist]
            split_ifs
            · exact continuous_id
            · exact continuous_const
          exact continuous_const.sub (continuous_const.mul (hadc.comp hhc))
        have hYpos : ∀ y, 0 < hY y := fun y => by
          have hb : |c.η * adS c (hist y)| ≤ |c.η| * Bd := by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (hBd _) (abs_nonneg _)
          have := (abs_le.1 hb).2
          simp only [hYdef]
          linarith
        have hc2 : Continuous (fun x : ℝ => hY (pRow c T Fs Gs u ξ (bI t') + L * (x - ξ j) - c.η * Z)) :=
          hYc.comp (by fun_prop)
        have hne : hY 1 ≠ hY (-1) := by
          intro h
          refine piv_adS_flip (c := tame c) H0.hc.reg hβ0 hβ1
            (fun r : Fin (t' + 1) => d1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ)
              (pMom c T Fs Gs u)) r * c.dact (h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ)
              (pMom c T Fs Gs u)) r)) (a := 1) one_ne_zero ?_
          have h' : c.η * adS c (hist 1) = c.η * adS c (hist (-1)) := by
            simp only [hYdef] at h
            linarith
          exact mul_left_cancel₀ hη h'
        have hx1 : pRow c T Fs Gs u ξ (bI t') + L * ((ξ j + (1 + c.η * Z - pRow c T Fs Gs u ξ (bI t')) / L) - ξ j)
            - c.η * Z = 1 := by
          field_simp
          ring
        have hx2 : pRow c T Fs Gs u ξ (bI t') + L * ((ξ j + (-1 + c.η * Z - pRow c T Fs Gs u ξ (bI t')) / L) - ξ j)
            - c.η * Z = -1 := by
          field_simp
          ring
        have hne' : (fun x : ℝ => hY (pRow c T Fs Gs u ξ (bI t') + L * (x - ξ j) - c.η * Z))
            (ξ j + (1 + c.η * Z - pRow c T Fs Gs u ξ (bI t') ) / L)
            ≠ (fun x : ℝ => hY (pRow c T Fs Gs u ξ (bI t') + L * (x - ξ j) - c.η * Z))
            (ξ j + (-1 + c.η * Z - pRow c T Fs Gs u ξ (bI t')) / L) := by
          simp only [hx1, hx2]
          exact hne
        have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs)
            (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
            = {x : ℝ | (fun x : ℝ => hY (pRow c T Fs Gs u ξ (bI t') + L * (x - ξ j) - c.η * Z)) x
              - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
                (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
              - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ) ≠ 0} := by
          ext x
          simp only [Set.mem_setOf_eq]
          rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) j hj ξ x,
            inp_fI' H0 hu (Function.update ξ j x), hh x, Ops.relu_real, max_eq_left (hYpos _).le]
        rw [e]
        exact vol_ne_of_cont hc2 hne' _

/-- The transposed use of W at step t < T has a nonzero pivot when the forward use at step t and every use at an
    earlier step have (ℓ' never 0). -/
theorem piv_bwd_relu (hdl : ∀ f, c.dl f ≠ 0) {t u : ℕ} (hu : u = bI t) (htT : t < T)
    (hF : pPiv c T Fs Gs (fI t)) (ih : ∀ m < t, pPiv c T Fs Gs (fI m) ∧ pPiv c T Fs Gs (bI m)) :
    pPiv c T Fs Gs u := by
  have hBK : u < K T := by rw [hu]; unfold bI K; omega
  have hjlt : fI t < u := by rw [hu]; unfold fI bI; omega
  have h1u : 1 < u := by rw [hu]; unfold bI; omega
  set j : Fin u := ⟨fI t, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs u) 0 (fI t) (fI t) ≠ 0 := piv_slope_pw H0 hjlt hF
  have hprev : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → pPiv c T Fs Gs s := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) (hu ▸ hcl)
    have hst : s = bI ((s - 2) / 3) := by unfold bI; omega
    have ht' : (s - 2) / 3 < t := by rw [hu] at hs; unfold bI at hs; omega
    rw [hst]
    exact (ih _ ht').2
  have hj : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → s < j := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) (hu ▸ hcl)
    show s < fI t
    rw [hu] at hs
    unfold bI at hs
    unfold fI
    omega
  obtain ⟨Bv, hBv0, hBv0'⟩ := Uf_bound H0.hc.reg t
  have hBv : ∀ p : Fin t → ℝ, |Uf c t p| ≤ Bv := fun p => by
    rw [← Uf_tame]
    exact hBv0' p
  have hne1 : (⟨1, h1u⟩ : Fin u) ≠ j := by
    intro h
    have := congrArg Fin.val h
    simp only [hjdef] at this
    unfold fI at this
    omega
  refine piv_of_pos H0 hBK hprev ?_
  have hAm : MeasurableSet {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩} :=
    measurableSet_lt measurable_const (measurable_pi_apply _)
  have hApos : stdPi u {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩} ≠ 0 := by
    refine stdPi_pos_of_sections (⟨1, h1u⟩ : Fin u) hAm MeasurableSet.univ (fun _ _ => by simp) (by simp)
      fun ξ _ => ?_
    have e : {x : ℝ | Function.update ξ (⟨1, h1u⟩ : Fin u) x ∈ {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨1, h1u⟩}}
        = {x : ℝ | 0 < 1 * x + (-(|c.η| * Bv))} := by
      ext x
      simp only [Set.mem_setOf_eq, Function.update_self]
      constructor <;> intro hx <;> linarith
    rw [e]
    exact volume_affine_pos_ne one_ne_zero
  refine stdPi_pos_of_sections j ((meas_res H0 u) (measurableSet_singleton 0).compl) hAm
    (fun ξ x => ?_) hApos fun ξ hξ => ?_
  · simp only [Set.mem_setOf_eq]
    rw [Function.update_of_ne hne1]
  · replace hξ : |c.η| * Bv < ξ ⟨1, h1u⟩ := hξ
    have hone : pRow c T Fs Gs u ξ 1 = ξ ⟨1, h1u⟩ := piv_row_first c T Fs Gs (k := 1) (by norm_num) h1u ξ
    have hv0 : vv c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t ≠ 0 := by
      have hvv : vv c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t
          = pRow c T Fs Gs u ξ 1 - c.η * Uf c t (fun r : Fin t => gV c (pRow c T Fs Gs u ξ)
              (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) r) := rfl
      rw [hvv, hone]
      have hb : |c.η * Uf c t (fun r : Fin t => gV c (pRow c T Fs Gs u ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) r)| ≤ |c.η| * Bv := by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (hBv _) (abs_nonneg _)
      have := (abs_le.1 hb).2
      intro h0
      linarith
    set r0 := pRow c T Fs Gs u ξ
    set mo := pMom c T Fs Gs u
    set L := GenX.pg (pTh c T Fs Gs u) 0 (fI t) (fI t) with hLdef
    have hdd : ∀ x : ℝ, dd c (pRow c T Fs Gs u (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs u (Function.update ξ j x)) mo) t
        = c.dl (idealZ c Fs Gs r0 mo (3 * t + 1)) * vv c r0 (idealZ c Fs Gs r0 mo) t
          * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t - L * ξ j)) := by
      intro x
      have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 (pRow c T Fs Gs u (Function.update ξ j x)) mo t
        (L * (x - ξ j)) (fun i hi => (piv_row_update_lt ξ j x hi).symm) (piv_row_update_self ξ j x)
      unfold dd
      rw [hsh.1, hsh.2.1, hsh.2.2, H0.hc.dact]
      congr 2
      ring
    have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs)
        (idealPsi c Fs Gs) (K T) u ξ ≠ 0}}
        = {x : ℝ | c.dl (idealZ c Fs Gs r0 mo (3 * t + 1)) * vv c r0 (idealZ c Fs Gs r0 mo) t
            * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t - L * ξ j))
          - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
            (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
          - resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ) ≠ 0} := by
      ext x
      simp only [Set.mem_setOf_eq]
      rw [resStar_update (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) j hj ξ x,
        inp_bI' hu (Function.update ξ j x), hdd x]
    rw [e]
    exact vol_heav_ne (mul_ne_zero (hdl _) hv0) hL

/-- **Every pivot `NonDegenerateG` needs is nonzero** (forward and transposed use of W at every step t < T). -/
theorem relu_piv_all (hdl : ∀ f, c.dl f ≠ 0) : ∀ t < T, pPiv c T Fs Gs (fI t) ∧ pPiv c T Fs Gs (bI t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hF := piv_fwd_relu H0 hη hβ0 hβ1 (u := fI t) rfl htT.le fun m hm => ih m hm (hm.trans htT)
  exact ⟨hF, piv_bwd_relu H0 hη hβ0 hβ1 hdl rfl htT hF fun m hm => ih m hm (hm.trans htT)⟩

/-- The last forward use of W (step T, not used again) also has a nonzero pivot. -/
theorem relu_piv_last (hdl : ∀ f, c.dl f ≠ 0) : pPiv c T Fs Gs (fI T) :=
  piv_fwd_relu H0 hη hβ0 hβ1 (u := fI T) rfl le_rfl fun m hm => relu_piv_all H0 hη hβ0 hβ1 hdl m hm

/-- **`NonDegenerateG` of the relu Adam program.** -/
theorem relu_nonDegenerate (hdl : ∀ f, c.dl f ≠ 0) :
    GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) := by
  have hpiv := relu_piv_all (T := T) H0 hη hβ0 hβ1 hdl
  intro u j huj hj hm
  have hu : u < K T := huj.trans hj
  by_cases hWu : IsW u
  · have hu2 : 2 ≤ u ∧ (u - 2) % 3 ≠ 1 := hWu
    by_cases hf : (u - 2) % 3 = 0
    · have hut : u = fI ((u - 2) / 3) := by unfold fI; omega
      have htT : (u - 2) / 3 < T := by
        by_contra hT
        have hWj : ¬ IsW j := by
          intro hWj
          have hj2 : 2 ≤ j ∧ (j - 2) % 3 ≠ 1 := hWj
          unfold K at hj
          omega
        have h1 := piv_aMat_ne_zero T hj hWj
        have h2 : aMat T u = 0 := by unfold aMat; rw [if_pos hWu]
        have h3 : (aMat T j : ℕ) = 0 := by rw [← hm, h2]; simp
        omega
      rw [hut]
      exact (hpiv _ htT).1
    · have hut : u = bI ((u - 2) / 3) := by unfold bI; omega
      have htT : (u - 2) / 3 < T := by unfold bI K at *; omega
      rw [hut]
      exact (hpiv _ htT).2
  · exfalso
    have h1 := piv_aMat_ne_zero T hu hWu
    by_cases hWj : IsW j
    · have h2 : aMat T j = 0 := by unfold aMat; rw [if_pos hWj]
      have h3 : (aMat T u : ℕ) = 0 := by rw [hm, h2]; simp
      omega
    · have h2 := piv_aMat_ne_zero T hj hWj
      rw [hm] at h1
      omega

end Piv

end TensorEngine.Programs.AdamRelu
