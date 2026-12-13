import TensorEngine.Proofs.Blocks.CDCZdotReindex
import TensorEngine.Proofs.ParamControlled.DrivenPath
import TensorEngine.Proofs.ParamControlled.DrivenTightAux
import TensorEngine.Proofs.Programs.Rate.Param
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

open DrivenTightAux

set_option maxHeartbeats 1000000 in
/-- Exact resampling of the parameter-free selected prefix supplies the new tight coordinate. -/
lemma driven_grow_tight (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hf : PrefixFree e S) (hS : DrivenOpp e W Θ S) (hx : DrivenInputClose e W Θ a) :
    MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)) := by
  intro j hj r
  by_cases hj' : (j : ℕ) < a
  · let b : Fin a := ⟨j, hj'⟩
    have heq (n : ℕ) (ω : Ω) (i : Fin n) :
        (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i j =
          (e.atParam (Θ n ω)).rows a n (W.weights n ω) i b :=
      congrFun (congrFun (gvarsT_restrictD e.mat e.tr _ (Nat.le_succ a) (W.weights n ω)) i) b
    exact (h.2.2 b hj r).mono (Eventually.of_forall fun n ω => by simp_rw [heq]; exact le_rfl)
  have hj0 : j = Fin.last a := Fin.ext (by simpa using show (j : ℕ) = a by omega)
  subst j
  let p := e.limit
  let X : InMap := fun {d} => xM p.σ p.φ p.ψ (n := d)
  let Y (n : ℕ) (w : Idx M n → ℝ) (t : ℕ) := xin X (p.rows a n w) t
  let Cl := cls e.mat e.tr
  let c := oppClass e.mat e.tr a
  let Γ (n : ℕ) (w : Idx M n → ℝ) := empGram X (p.rows a n w)
  let Γ₀ := gramG p.mat p.tr p.σ p.φ a (p.star a)
  have hφ (t : ℕ) : Measurable (Function.uncurry (p.φ t)) :=
    (he.measPhi t).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hψ (t : ℕ) : Measurable (Function.uncurry (p.ψ t)) :=
    (he.measPsi t).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hX : Meas X := meas_xM_of_meas p.σ hφ hψ
  have hφs (t : ℕ) : Measurable (stacked (p.φ t)) := by
    let split (v : Fin (t+t) → ℝ) : (Fin t → ℝ) × (Fin t → ℝ) :=
      (fun i => v (Fin.castAdd t i), fun j => v (Fin.natAdd t j))
    have hs : Measurable split :=
      (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd t i)).prodMk
        (measurable_pi_iff.2 fun j => measurable_pi_apply (Fin.natAdd t j))
    change Measurable (Function.uncurry (p.φ t) ∘ split)
    exact (hφ t).comp hs
  have hY (n t : ℕ) : Measurable fun w => Y n w t :=
    measurable_xin_of hX (measurable_gvarsX p.mat p.tr hX a) t
  have hΓ (n i j : ℕ) : Measurable fun w => Γ n w i j :=
    measurable_empGram_of _ hX (measurable_gvarsX p.mat p.tr hX a) i j
  have hpivm (n t : ℕ) : Measurable fun w => p.pivot n t w :=
    measurable_cholRec Cl (Γ := fun w => empGram X (p.rows t n w))
      (fun i j => measurable_empGram_of _ hX (measurable_gvarsX p.mat p.tr hX t) i j) t t
  have hrow (k : ℕ) (hk : k ≤ a+1) (n : ℕ) (ω : Ω) :
      (e.atParam (Θ n ω)).rows k n (W.weights n ω) = p.rows k n (W.weights n ω) :=
    prefixFree_rows e hf ha hj (Θ n ω) hk (W.weights n ω)
  have hxEq {t : ℕ} (ht : t ≤ a) (n : ℕ) (ω : Ω) :
      xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ) (drivenRows e W Θ a n ω) t =
        Y n (W.weights n ω) t := by
    change xin _ ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) t = _
    rw [hrow a (Nat.le_succ a)]
    unfold Y xin
    rw [dif_pos ht, dif_pos ht]
    funext i
    have heq := hf a ha hj t ht (Θ n ω) n
      (fun l (j : Fin t) => p.rows a n (W.weights n ω) l (Fin.castLE ht j)) i
    simp only [Stab.xin_self] at heq
    exact heq
  have hxObs {t : ℕ} (ht : t ≤ a) (n : ℕ) (ω : Ω) (i : Fin n) :
      scaledPrefixInput e ht (drivenParams e W Θ a n ω) (drivenRows e W Θ a n ω i) =
        Y n (W.weights n ω) t i := by
    have hh := congrFun (hxEq ht n ω) i
    rw [xin_xM _ _ _ _ ht] at hh
    exact hh
  have hxStar {t : ℕ} (ht : t ≤ a) (ξ : Fin a → ℝ) :
      scaledPrefixInput e ht ((fun b => p.mstar b), e.center) (p.row a ξ) =
        inpM p.σ p.φ (p.star a) a t (p.row a ξ) := by
    have hM : (fun b : Fin t => pg (p.star a) 4 b b) = fun b : Fin t => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ht)
    rw [inpM, dif_pos ht, hM] <;> rfl
  have hfree (t : ℕ) (ht : t < a) (hc : Cl t = c) :
      (p.pivotStar t ≠ 0 ∨ ProbRate (fun n => matsLaw M n {w | p.pivot n t w ≠ 0})) ∧
      PureGrowth (e.φ t) ((fun b => p.mstar b), e.center) S := by
    obtain ⟨hp, hg⟩ := hS a ha hj t ht hc
    refine ⟨hp.imp id fun h => ?_, hg⟩
    have he (n : ℕ) : P {ω | (e.atParam (Θ n ω)).pivot n t (W.weights n ω) ≠ 0} =
        matsLaw M n {w | p.pivot n t w ≠ 0} := by
      have hp (ω : Ω) : (e.atParam (Θ n ω)).pivot n t (W.weights n ω) =
          p.pivot n t (W.weights n ω) := by
        change cholRec Cl (empGram _ ((e.atParam (Θ n ω)).rows t n (W.weights n ω))) t t = _
        rw [hrow t (ht.le.trans (Nat.le_succ a))]
        refine cholRec_congr Cl t (fun i j hi hj' => ?_) t
        unfold empGram
        have hXin (b : ℕ) (hb : b ≤ t) :
            xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ) (p.rows t n (W.weights n ω)) b =
              xin X (p.rows t n (W.weights n ω)) b := by
          unfold xin
          rw [dif_pos hb, dif_pos hb]
          funext i
          have heq := hf a ha hj b (hb.trans ht.le) (Θ n ω) n
            (fun q (l : Fin b) => p.rows t n (W.weights n ω) q (Fin.castLE hb l)) i
          simp only [Stab.xin_self] at heq
          exact heq
        exact congrArg₂ ip (hXin i hi) (hXin j hj')
      simp_rw [hp]
      exact width_preimage W n ((measurableSet_singleton 0).compl.preimage (hpivm n t))
    simpa only [he] using h
  have hpure (t : ℕ) (ht : t ≤ a) (hc : Cl t = c) :
      PureGrowth (scaledPrefixInput e ht) ((fun b => p.mstar b), e.center) S := by
    have hta : t < a := ht.lt_of_ne fun heq => by
      subst t
      exact cls_ne_opp e.mat e.tr a hc
    exact scaledPrefixInput_pure e ht (hfree t hta hc).2
  have hA := extLocal_freeze e he
  have hF := coupled_frozen_readout e W hA (frozen_readout p hA ha.le)
  have hnear := driven_params_close e W Θ hΘ h
  have hGram {i j : ℕ} (hi : i ≤ a) (hj' : j ≤ a) (hci : Cl i = c) (hcj : Cl j = c) :
      CvI ProbRate (matsLaw M) (fun n w => Γ n w i j) (Γ₀ i j) := by
    let f := fun m u => scaledPrefixInput e hi m u * scaledPrefixInput e hj' m u
    have h₁ := scaledPrefixInput_local e hi (hi.trans_lt ha) he
    have h₂ := scaledPrefixInput_local e hj' (hj'.trans_lt ha) he
    obtain ⟨δ₁, hδ₁, C₁, d₁, hC₁, hb₁⟩ := hpure i hi hci
    obtain ⟨δ₂, hδ₂, C₂, d₂, hC₂, hb₂⟩ := hpure j hj' hcj
    let δ := min δ₁ δ₂
    have hδ : 0 < δ := lt_min hδ₁ hδ₂
    let C := C₁*C₂
    have hC : 0 ≤ C := mul_nonneg hC₁ hC₂
    have hbase (u : Fin a → ℝ) : 0 ≤ 1 + maskedNorm S u := add_nonneg zero_le_one (norm_nonneg _)
    have hB (m : (Fin a → ℝ) × (Fin l → ℝ)) (u : Fin a → ℝ)
        (hm : ‖m - ((fun b : Fin a => p.mstar b), e.center)‖ ≤ δ) :
        |f m u| ≤ C*(1+maskedNorm S u)^(d₁+d₂) := by
      unfold f C
      rw [abs_mul, pow_add]
      exact (mul_le_mul (hb₁ m u (hm.trans (min_le_left _ _)))
        (hb₂ m u (hm.trans (min_le_right _ _))) (abs_nonneg _)
        (mul_nonneg hC₁ (pow_nonneg (hbase u) _))).trans_eq (by ring)
    have hLoc : LocalRegAt f ((fun b => p.mstar b), e.center) (p.row a) := by
      refine ⟨h₁.measurable.mul h₂.measurable, ?_, δ, hδ, C, d₁+d₂, hC, ?_⟩
      · filter_upwards [h₁.continuous, h₂.continuous] with ξ hξ hη
        exact hξ.mul hη
      · intro m u hm
        exact (hB _ _ hm).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hbase u)
          (add_le_add le_rfl (maskedNorm_le S u)) _) hC)
    have hadm : Admissible S 1 f ((fun b => p.mstar b), e.center) (p.row a) := by
      refine ⟨hLoc, δ, hδ, C, 0, d₁+d₂, 0, hC, le_rfl, by norm_num, ?_⟩
      intro m u hm
      apply (hB _ _ hm).trans
      refine mul_le_mul_of_nonneg_left ?_ hC
      have hn : 0 ≤ 1 + maskedNorm Sᶜ u := add_nonneg zero_le_one (norm_nonneg _)
      have h0 : 0 ≤ Real.rpow (1 + maskedNorm Sᶜ u) 0 := Real.rpow_nonneg hn _
      have h2 : 0 ≤ Real.rpow (1 + maskedNorm Sᶜ u) (2 / (↑(1 : ℕ) : ℝ)) :=
        Real.rpow_nonneg hn _
      rw [pow_zero, one_mul]
      linarith
    have hh := admissible_average_cvI hadm hF (limit_row_integrable e ha.le hA) hnear h.2.1 h.2.2
    have hlim : (∫ ξ, f ((fun b => p.mstar b), e.center) (p.row a ξ) ∂(stdPi a)) = Γ₀ i j := by
      apply integral_congr_ae
      exact Eventually.of_forall fun ξ => congrArg₂ (· * ·) (hxStar hi ξ) (hxStar hj' ξ)
    refine cvI_of_widths W (fun n => hΓ n i j) ((hh.congr_lim hlim).congr fun n ω => ?_)
    unfold Γ empGram ip f
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun t _ =>
      congrArg₂ (· * ·) (hxObs hi n ω t) (hxObs hj' n ω t))
  have hpiv_eq (t : ℕ) (ht : t ≤ a) (n : ℕ) (w : Idx M n → ℝ) :
      cholRec Cl (Γ n w) t t = p.pivot n t w :=
    empPivot_stage p.mat p.tr p.σ p.φ p.ψ ht w
  have hpiv₀_eq (t : ℕ) (ht : t ≤ a) : cholRec Cl Γ₀ t t = p.pivotStar t := by
    have hEq (i j : ℕ) (hi : i ≤ t) (hj' : j ≤ t) :
        Γ₀ i j = gramG p.mat p.tr p.σ p.φ t (p.star t) i j :=
      gramA_stage p.mat p.tr p.σ hφs (ψ := p.ψ) (K := p.K) ht hi hj'
    exact cholRec_congr Cl t hEq t
  have hInv (t : ℕ) (ht : t < a) (hc : Cl t = c) :
      Stab.BddInProb (fun n w => (p.pivot n t w)⁻¹) := by
    let restrictClass (Q : ℕ → ℕ → ℝ) (i j : ℕ) :=
      if i ≤ a ∧ j ≤ a ∧ Cl i = c ∧ Cl j = c then Q i j else 0
    have hΓc (n : ℕ) (w : Idx M n → ℝ) {i j : ℕ} (hi : Cl i = c) (hj' : Cl j = c) :
        restrictClass (Γ n w) i j = Γ n w i j := by
      by_cases hil : i ≤ a
      · by_cases hjl : j ≤ a
        · simp [restrictClass, hil, hjl, hi, hj']
        · simp [restrictClass, hjl, Γ, empGram, ip, xin, hil]
      · simp [restrictClass, hil, Γ, empGram, ip, xin]
    have hΓ₀c {i j : ℕ} (hi : Cl i = c) (hj' : Cl j = c) : restrictClass Γ₀ i j = Γ₀ i j := by
      by_cases hil : i ≤ a
      · by_cases hjl : j ≤ a
        · simp [restrictClass, hil, hjl, hi, hj']
        · simp [restrictClass, hjl, Γ₀, gramG, inpM, hil]
      · simp [restrictClass, hil, Γ₀, gramG, inpM]
    have hpiv (b : ℕ) (hb : b ≤ a) (hbc : Cl b = c) (n : ℕ) (w : Idx M n → ℝ) :
        cholRec Cl (restrictClass (Γ n w)) b b = p.pivot n b w :=
      (Blocks.CDC.cholRec_congr_class (c := Cl) b (fun _ _ _ _ hi hj' => hΓc n w (hi.trans hbc) (hj'.trans hbc)) b).trans (hpiv_eq b hb n w)
    have hpiv₀ (b : ℕ) (hb : b ≤ a) (hbc : Cl b = c) :
        cholRec Cl (restrictClass Γ₀) b b = p.pivotStar b :=
      (Blocks.CDC.cholRec_congr_class (c := Cl) b (fun _ _ _ _ hi hj' => hΓ₀c (hi.trans hbc) (hj'.trans hbc)) b).trans (hpiv₀_eq b hb)
    have hgram (i j : ℕ) :
        CvI ProbRate (matsLaw M) (fun n w => restrictClass (Γ n w) i j) (restrictClass Γ₀ i j) := by
      by_cases hh : i ≤ a ∧ j ≤ a ∧ Cl i = c ∧ Cl j = c
      · simpa only [restrictClass, if_pos hh] using hGram hh.1 hh.2.1 hh.2.2.1 hh.2.2.2
      · simpa only [restrictClass, if_neg hh] using (CvI.const (μ := matsLaw M) rateClosed_probRate 0)
    have hpC := cholRec_cvI_deg Cl rateClosed_probRate _ _ hgram t (fun s hs hcs => by
      have hsc := hcs.trans hc
      rw [hpiv₀ s ((hs.trans ht).le) hsc]
      simpa only [hpiv s ((hs.trans ht).le) hsc] using (hfree s (hs.trans ht) hsc).1) t
    have hP : CvI ProbRate (matsLaw M) (fun n w => p.pivot n t w) (p.pivotStar t) :=
      (hpC.congr (hpiv t ht.le hc)).congr_lim (hpiv₀ t ht.le hc)
    exact Stab.bddInProb_of_tendsto _ (inv_pivot_cvI_deg rateClosed_probRate hP (hfree t ht hc).1)
  have hMom (t : ℕ) (ht : t < a) (hc : Cl t = c) (q : ℕ) :
      Stab.BddInProb (fun n w => StableDeg.mom q (Y n w t)) := by
    obtain ⟨δ, hδ, C, d, hC, hb⟩ := hpure t ht.le hc
    have hT := (tight_add_one_masked_pow h.2.2 (d*q)).const_mul (a := C^q) (by positivity)
    have hz : Tight (fun _ => P) (fun n ω => StableDeg.mom q (Y n (W.weights n ω) t)) := by
      refine tight_off_tail (E := fun n => {ω | δ ≤ ‖drivenParams e W Θ a n ω -
        ((fun b : Fin a => p.mstar b),e.center)‖}) (hnear δ hδ) hT fun n ω hn => ?_
      unfold StableDeg.mom
      rw [← mul_div_assoc, Finset.mul_sum]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
      rw [← hxObs ht.le n ω i]
      have hh := hb (drivenParams e W Θ a n ω) (drivenRows e W Θ a n ω i) (lt_of_not_ge hn).le
      exact (pow_le_pow_left₀ (abs_nonneg _) hh q).trans_eq (by rw [mul_pow, ← pow_mul])
    exact tight_of_widths W (fun n => StableDeg.measurable_mom _ (hY n t)) hz
  have hIP : Stab.BddInProb (fun n w => ip (Y n w a) (Y n w a)) := by
    let X' : InMap := fun {d} => xM p.σ (phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K) p.ψ (n := d)
    let Z (n : ℕ) (w : Idx M n → ℝ) := xin X' (p.frozenRows a n w) a
    let g (u : Fin a → ℝ) := p.σ a * p.frozen a u
    have hp : PB g := by
      obtain ⟨δ, hδ, C, q, hC, hgr⟩ := (hA.input a ha).growth
      have hG : PB (p.frozen a) := by
        have heq : p.frozen a = p.φ a (fun b => p.mstar b) := funext fun _ => ite_eq_left ha
        rw [heq]
        exact ⟨(hφ a).comp (measurable_const.prodMk measurable_id), C, q, hC,
          fun u => hgr _ u (show ‖(fun b : Fin a => p.mstar b) - (fun b : Fin a => p.mstar b)‖ ≤ δ by
            simpa only [sub_self, norm_zero] using hδ.le)⟩
      exact (PB.const _).mul hG
    have hZ : Tight (fun _ => P) (fun n ω => Stab.ms (Z n (W.weights n ω))) := by
      have hB := tight_of_cvI_prob (hF _ (hp.mul hp))
      refine hB.mono (Eventually.of_forall fun n ω => le_of_eq ?_)
      unfold Stab.ms Z
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [xin_xM _ _ _ _ le_rfl]
      have hpa : a < p.K := ha
      simp [g, Spec.frozen, phiFrozen, hpa, Fin.castLE_refl, pow_two, drivenFrozen] <;> rfl
    have herr : Tight (fun _ => P) (fun n ω => Stab.ms (Y n (W.weights n ω) a - Z n (W.weights n ω))) := by
      have hh := tight_of_cvI_prob hx
      refine hh.mono (Eventually.of_forall fun n ω => le_of_eq ?_)
      have he := hxEq (t := a) le_rfl n ω
      simp only [Stab.ms, Pi.sub_apply, ← he, sq_abs, Z, X', drivenRows, drivenFrozen, p] <;> rfl
    have hS : Tight (fun _ => P) (fun n ω => ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a)) := by
      refine ((herr.add hZ).const_mul (a := 2) (by norm_num)).mono (Eventually.of_forall fun n ω => ?_)
      have h := Stab.ms_add_le (Y n (W.weights n ω) a - Z n (W.weights n ω)) (Z n (W.weights n ω))
      rw [sub_add_cancel] at h
      change ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a) ≤ _
      rw [show ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a) = Stab.ms (Y n (W.weights n ω) a) by
        simp [ip, Stab.ms, sq]]
      linarith
    exact tight_of_widths W (fun n => measurable_ip (hY n a) (hY n a)) hS
  let Xfull (n : ℕ) (w : Idx M n → ℝ) := xin X (p.rows (a+1) n w)
  have heq (n : ℕ) (w : Idx M n → ℝ) {t : ℕ} (ht : t ≤ a) : Xfull n w t = Y n w t :=
    xin_gvarsT_stage p.mat p.tr X ht (Nat.le_succ a) w
  have hdir (t : ℕ) (ht : t < a) (hc : Cl t = c) (q : ℕ) :
      Stab.BddInProb (fun n w => StableDeg.mom (2*q) (gsDir Cl (Xfull n w) t)) := by
    refine StableDeg.gsDir_mom_bdd Cl t q (fun b hb hbc => ?_) (fun b hb hbc => ?_)
    · have h := hMom b (hb.trans_lt ht) (hbc.trans hc)
      refine ⟨(h (2*q)).mono (Eventually.of_forall fun n w => by rw [heq n w (hb.trans ht.le)]), ?_⟩
      refine (h 2).mono (Eventually.of_forall fun n w => le_of_eq ?_)
      simp [heq n w (hb.trans ht.le), ip, StableDeg.mom, sq_abs, sq]
    · refine (hInv b (hb.trans_lt ht) (hbc.trans hc)).mono (Eventually.of_forall fun n w => le_of_eq ?_)
      have hgs := (gs_chol Cl (Xfull n w) b).2
      rw [hgs]
      exact congrArg Inv.inv (empPivot_stage p.mat p.tr p.σ p.φ p.ψ (hb.trans (ht.le.trans (Nat.le_succ a))) w)
  have hxFull : Stab.BddInProb (fun n w => ip (Xfull n w a) (Xfull n w a)) :=
    hIP.mono (Eventually.of_forall fun n w => by rw [heq n w le_rfl])
  have hNew := StableDeg.gvar_mom_bdd p.mat p.tr hX (K := a+1) (Nat.lt_succ_self a) (r+1)
    hxFull (fun t ht hc => hdir t ht hc (r+1))
  have hLift : Tight (fun _ => P) (fun n ω => StableDeg.mom (2*(r+1))
      (fun i => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a))) := by
    intro ε hε
    obtain ⟨B, hB⟩ := hNew ε hε
    refine ⟨B, hB.mono fun n hn => ?_⟩
    let F (w : Idx M n → ℝ) : ℝ := StableDeg.mom (2*(r+1))
      (fun i => p.rows (a+1) n w i (Fin.last a))
    have hm : Measurable F :=
      StableDeg.measurable_mom _ (measurable_pi_iff.2 fun i =>
        (measurable_pi_apply _).comp ((measurable_pi_apply i).comp (measurable_gvarsX p.mat p.tr hX (a+1))))
    refine (measure_mono (t := W.weights n ⁻¹' {w | B < F w}) ?_).trans
      ((width_preimage W n (measurableSet_lt measurable_const hm)).le.trans hn)
    intro ω hω
    change B < F (W.weights n ω)
    have heq : StableDeg.mom (2*(r+1)) (fun i =>
        (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a)) = F (W.weights n ω) := by
      rw [hrow (a+1) le_rfl] <;> rfl
    rw [← heq]
    exact hω
  refine ((tight_const (μ := fun _ => P) 1).add hLift).mono (Eventually.of_forall fun n ω => ?_)
  let x (i : Fin n) := |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a)|
  have hpow (i : Fin n) : x i^r ≤ 1+x i^(2*(r+1)) := by
    by_cases hx : x i ≤ 1
    · exact (pow_le_one₀ (abs_nonneg _) hx).trans (le_add_of_nonneg_right (by positivity))
    · exact (pow_le_pow_right₀ (le_of_not_ge hx) (by omega)).trans (le_add_of_nonneg_left zero_le_one)
  calc
    _ ≤ (∑ i, (1+x i^(2*(r+1)))) / (n : ℝ) :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hpow i) (Nat.cast_nonneg _)
    _ = (n : ℝ) / n + (∑ i, x i^(2*(r+1))) / n := by
      rw [Finset.sum_add_distrib, add_div]
      simp
    _ ≤ _ := add_le_add (div_self_le_one _) le_rfl

end TensorEngine.Programs.GenX.ParamControlled
