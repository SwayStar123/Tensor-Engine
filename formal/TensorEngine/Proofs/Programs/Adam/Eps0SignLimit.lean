/- **One ε = 0 Adam step at infinite width, nondegenerate limit gradient.** Under `SgReg` (ε = 0, β₁, β₂ ≠ 1, act,
   act', ℓ' Lipschitz, act' bounded, ℓ'(0) ≠ 0, act and act' vanish only on null sets) the executed network after
   t ≤ 1 steps converges in probability to the limit of the sign program (`Eps0SignDefs.lean`): the output to the
   limit moment f*_t = E[v*_t act(h2*_t)] (f*_0 = 0), and every degree-1 pseudo-Lipschitz average of the trained
   quantities to its expectation over the limit row (`adam_eps0_one_step_limit`). Proof: the network is the sign
   program (`sg_out`, `sg_netQ`), a program with piecewise nonlinearities whose kinks have no atom
   (`sgPW`), stable along its frozen program (`Eps0SignStab.lean`): `netsorPW_master_frozen`,
   `netsorPW_avg_frozen`. Nondegenerate witness: tanh with the logistic loss (`sgReg_tanh_logistic`). -/
import TensorEngine.Proofs.Programs.Adam.Eps0SignStab
import TensorEngine.Proofs.Programs.Adam.TanhAdam

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {c : Cfg} (hc : SgReg c)

omit hc in
/-- The moments of the sign program by index, read at its horizon. -/
lemma eg_sgMo {n : ℕ} (Ws : Idx (K 1 + 1) n → ℝ) :
    eg (fun b : Fin (K 1) => momF (sgPsi c) (sgG c Ws) b) = sgMo c Ws := by
  funext b
  by_cases hb : b < K 1
  · exact eg_fin _ hb
  · rw [eg, dite_eq_right hb, sgMo, momF_eq]
    by_cases hb' : b ≤ K 1
    · obtain rfl : b = K 1 := by omega
      simp [sgPsi, K]
    · rw [dite_eq_right hb']

omit hc in
lemma sgM_eq (b : ℕ) (hb : b < K 1) :
    sgM c b = momStar (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) b :=
  GenX.pg_star4_eq _ _ _ _ _ hb

include hc

/-- **The limit output after t ≤ 1 steps is E[v*_t act(h2*_t)] over the limit row.** -/
lemma sgM_out {t : ℕ} (ht : t ≤ 1) :
    sgM c (oI t) = ∫ ξ, trainQ c 3 t (sgU c ξ) (sgZ c (sgU c ξ) (sgM c))
      * c.act (trainQ c 2 t (sgU c ξ) (sgZ c (sgU c ξ) (sgM c))) ∂(stdPi (K 1)) := by
  have hb : oI t < K 1 := by
    unfold oI K
    omega
  rw [sgM_eq _ hb, momStar_full _ _ _ hb ((sgWF hc).measurable_psi _ _ _)]
  refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
  simp only [trainQ_sg hc.eps hc.β₁ hc.β₂ _ _ _ ht]
  generalize hw : (fun x : Fin (oI t) => GenX.zG (aMat 1) aTr (fun _ => 1) (sgPhi c) (K 1) (sgTh c (K 1)) ξ
    (Fin.castLE hb.le x)) = w
  generalize hmo : (fun x : Fin (oI t) => momStar (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) x) = mo
  have hu : ∀ j < oI t, eg w j = sgU c ξ j := fun j hj => by
    rw [← hw]
    exact eg_castLE' hb.le _ hj
  have hm : ∀ j < oI t, eg mo j = sgM c j := fun j hj => by
    rw [← hmo, eg_fin _ hj, sgM_eq _ (hj.trans hb)]
  clear hw hmo
  revert w mo
  interval_cases t
  · show ∀ w mo : Fin 3 → ℝ, (∀ j < 3, eg w j = sgU c ξ j) → (∀ j < 3, eg mo j = sgM c j) →
      sgPsi c 3 mo w = _
    intro w mo hu _
    simp only [sgPsi, ite_true, hu 1 (by norm_num), hu 2 (by norm_num)]
    simp [sgQ]
  · show ∀ w mo : Fin 6 → ℝ, (∀ j < 6, eg w j = sgU c ξ j) → (∀ j < 6, eg mo j = sgM c j) →
      sgPsi c 6 mo w = _
    intro w mo hu hm
    simp only [sgPsi, show (6 : ℕ) ≠ 3 by norm_num, show (6 : ℕ) ≠ 5 by norm_num, ite_false, ite_true, sgV1, sgH2,
      sgD0, hu 1 (by norm_num), hu 2 (by norm_num), hu 5 (by norm_num), hm 3 (by norm_num), hm 5 (by norm_num)]
    simp [sgQ, sgV1, sgH2, sgD0]

/-- **The executed network after t ≤ 1 ε = 0 Adam steps converges to the limit of the sign program**: the output to
    f*_t = sgM (oI t), every degree-1 pseudo-Lipschitz average of the trained quantities to its expectation over the
    limit row (events `sgZ`). -/
theorem adam_eps0_one_step_limit :
    (∀ t : ℕ, t ≤ 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (K 1 + 1) n {Ws | ε ≤ |netOut c.act (run c (init c 1 Ws) t).W
          (run c (init c 1 Ws) t).U (run c (init c 1 Ws) t).v x0 - sgM c (oI t)|}) atTop (𝓝 0)) ∧
    (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ 1) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
      PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (K 1 + 1) n {Ws | ε ≤ |(∑ i, f fun d => netQ c 1 Ws (sel d).1 (sel d).2 i) / n
        - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (sgU c ξ) (sgZ c (sgU c ξ) (sgM c))) ∂(stdPi (K 1))|})
        atTop (𝓝 0)) := by
  set H := sgPW hc
  have hm := netsorPW_master_frozen (pwf_eφ H) (pwf_eψ H) (kinksOK_eφ H)
  have ha := netsorPW_avg_frozen (pwf_eφ H) (pwf_eψ H) (kinksOK_eφ H)
  rw [pwFun_eφ, pwFun_eψ] at hm ha
  have hφS := fun k (hk : k < K 1) => sg_stabPhi hc hk
  have hψS := fun b (hb : b ≤ K 1) => sg_avgPsi hc hb
  refine ⟨fun t ht ε hε => ?_, fun sel hsel f L hf ε hε => ?_⟩
  · have hb : oI t < K 1 := by
      unfold oI K
      omega
    have h := (hm hφS hψS).2 (oI t) hb.le ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_ofPred_eq, sg_out hc.eps hc.β₁ hc.β₂ Ws ht, sgM_eq _ hb]
  · have hT := fun d => sg_trained hc (sel d) (hsel d)
    obtain ⟨e, hwf, hnk, heq⟩ := PW.comp ⟨L, 1, hf⟩ (F := fun d => atV (sgQF c (sel d))) fun d => (hT d).2
    have hF : AvgStabAlong (sgFrz c (K 1)) (fun m u => f fun d => sgQF c (sel d) m u) (sgMst c (K 1)) :=
      avgStabAlong_pl (fun d => (hT d).1) (fun d => sg_reg hc le_rfl (hT d).2) hf
    have h := ha hφS hψS hF e hwf (sg_lift hc le_rfl hwf hnk) (fun m u => by simp only [heq, atV_append]) ε hε
    rw [limPt_eφ] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_ofPred_eq, heq, eg_sgMo, sgQF]
    have hl : ∀ ξ, (fun d => atV (sgQF c (sel d)) (sgPt c (K 1) le_rfl ξ))
        = fun d => trainQ c (sel d).1 (sel d).2 (sgU c ξ) (sgZ c (sgU c ξ) (sgM c)) := fun ξ => by
      funext d
      rw [trainQ_sg hc.eps hc.β₁ hc.β₂ _ _ _ (hsel d)]
      simp only [atV, sgQF]
      rfl
    simp only [hl, sg_netQ hc.eps hc.β₁ hc.β₂ Ws (hsel _)]

/-- **The iid network law**: the same limits when U, W, v have iid N(0, 1) entries (`netLawD 2`) and the Adam
    moments start at 0. -/
theorem adam_eps0_one_step_limit_netLaw :
    (∀ t : ℕ, t ≤ 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => netLawD 2 n {θ | ε ≤ |netOut c.act (run c (networkState θ) t).W (run c (networkState θ) t).U
        (run c (networkState θ) t).v x0 - sgM c (oI t)|}) atTop (𝓝 0)) ∧
    (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ 1) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
      PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => netLawD 2 n {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i)
          / n - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (sgU c ξ) (sgZ c (sgU c ξ) (sgM c))) ∂(stdPi (K 1))|})
        atTop (𝓝 0)) := by
  have hm := fun g (hg : Lip g) => (Lip.continuous hg).measurable
  refine ⟨fun t ht => out_netLaw (hm _ hc.act) (hm _ hc.dact) (hm _ hc.dl)
    fun ε hε => (adam_eps0_one_step_limit hc).1 t ht ε hε, fun sel hsel f L hf => avg_netLaw (hm _ hc.act)
    (hm _ hc.dact) (hm _ hc.dl) sel hf.continuous fun ε hε => (adam_eps0_one_step_limit hc).2 sel hsel f L hf ε hε⟩

omit hc

/-- **Nondegenerate witness**: tanh with the logistic loss, any η, β₁ ≠ 1, β₂ ≠ 1, ε = 0. -/
theorem sgReg_tanh_logistic {η β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) :
    SgReg ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, dlogistic, η, β₁, β₂, 0⟩ := by
  have hc := reg_tanhCfg (η := η) (β₁ := β₁) (β₂ := 1 / 2) (ε := 1) (by norm_num) (by norm_num) one_pos
  refine ⟨rfl, hβ₁, hβ₂, lip_tanh, lip_dtanh, hc.dactB, lip_dlogistic, ?_, ?_, ?_⟩
  · simp [dlogistic]
  · have h : {x : ℝ | Real.tanh x = 0} = {0} := by
      ext x
      simp only [Set.mem_ofPred_eq, Set.mem_singleton_iff]
      exact ⟨fun h => Real.tanh_injective (h.trans Real.tanh_zero.symm), fun h => h ▸ Real.tanh_zero⟩
    rw [h, Real.volume_singleton]
  · have h : {x : ℝ | 1 - Real.tanh x ^ 2 = 0} = ∅ := by
      ext x
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      have h1 := Real.abs_tanh_lt_one x
      have h2 : Real.tanh x ^ 2 < 1 := by
        rw [← sq_abs]
        nlinarith [abs_nonneg (Real.tanh x)]
      intro h0
      linarith
    rw [h, measure_empty]

end TensorEngine.Programs.AdamMlp
