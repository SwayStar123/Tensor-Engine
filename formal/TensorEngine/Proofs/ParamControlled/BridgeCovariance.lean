import TensorEngine.Proofs.ParamControlled.Defs
import TensorEngine.Proofs.Programs.General.RowCvp
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Measurable.IdentifyAdjoint
import TensorEngine.Proofs.Programs.Measurable.TestClass
import TensorEngine.Proofs.Programs.NonSmooth.Master

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

/-- Frozen nonlinearity in the four-slot syntax. -/
def Spec.frozen (a : ℕ) (u : Fin a → ℝ) : ℝ :=
  phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K a 0 u

/-- Four-slot star row of the frozen program. -/
abbrev Spec.frozenRow (k : ℕ) :=
  Programs.zG p.mat p.tr p.σ p.frozen k (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K k)

/-- Adjoining an arbitrary moment slot does not change the first four slots of moment-free inputs. -/
lemma rel_thetaStarG_gen (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k : ℕ) :
    RelP (Programs.thetaStarG mat tr σ φ K k)
      (thetaStarG mat tr σ (phiMF φ) ψ K k) := by
  induction k with
  | zero => exact fun s => s.elim0
  | succ k ih =>
    refine RelP.growP ih _ _ fun t q => ?_
    fin_cases q
    · change cholRec (cls mat tr) (Programs.gramG mat tr σ φ k (Programs.thetaStarG mat tr σ φ K k)) k t =
        cholRec (cls mat tr) (gramG mat tr σ (phiMF φ) k (thetaStarG mat tr σ (phiMF φ) ψ K k)) k t
      rw [gramG_rel ih]
    · rfl
    · change Programs.newRowStar mat tr σ φ K k (Programs.thetaStarG mat tr σ φ K k) t 2 =
        newRowStar mat tr σ (phiMF φ) ψ K k (thetaStarG mat tr σ (phiMF φ) ψ K k) t 2
      simp only [Programs.newRowStar, newRowStar]
      simp only [aRow_rel ih, stG_rel k ih, zG_rel ih, gramG_rel ih, inp_eq_inpM σ φ
        (thetaStarG mat tr σ (phiMF φ) ψ K k)]
      rfl
    · change (if (t : ℕ) = k ∧ usedLater mat K k then
        (cholRec (cls mat tr) (Programs.gramG mat tr σ φ k (Programs.thetaStarG mat tr σ φ K k)) k k)⁻¹ else 0) = _
      rw [gramG_rel ih]
      rfl

lemma phiMF_frozen : phiMF p.frozen = phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K := by
  funext a m u
  rfl

/-- The starred parameter and pointwise row comparisons for frozen moments. -/
theorem frozen_star_bridge {k : ℕ} (hk : k ≤ p.K) :
    RelP (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K k) (p.star k) ∧
    p.frozenRow k = p.row k := by
  have hr := rel_thetaStarG_gen p.mat p.tr p.σ (φ := p.frozen) p.ψ p.K k
  have hz := fun e => zG_rel (mat := p.mat) (tr := p.tr) (σ := p.σ) (φ := p.frozen) hr e
  rw [phiMF_frozen p, thetaStar_frozen p.mat p.tr p.σ p.φ p.ψ (K := p.K) k hk] at hr hz
  exact ⟨hr, funext fun e => (hz e).trans
    (congrFun (zG_frozen p.mat p.tr p.σ p.φ p.ψ hk (p.star k)
      (fun b hb => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ hb)) e)⟩

/-- The residual covariance formula needs integrability, not pseudo-Lipschitz inputs. -/
private lemma frozen_slot_covariance {q : Spec M} {k t : ℕ} (ht : t < k)
    (hc : cls q.mat q.tr t = oppClass q.mat q.tr k)
    (hX : Integrable (fun ξ => ξ ⟨t, ht⟩ * inpM q.σ q.φ (q.star k) k k (q.row k ξ)) (stdPi k))
    (hD : ∀ u : Fin k, Integrable (fun ξ => ξ ⟨t, ht⟩ *
      sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 u) (stdPi k)) :
    pg (q.star (k+1)) 2 k t =
      ∫ ξ, ξ ⟨t, ht⟩ * resStar q.mat q.tr q.σ q.φ q.ψ q.K k ξ ∂(stdPi k) := by
  let L := cholRec (cls q.mat q.tr) (gramG q.mat q.tr q.σ q.φ k (q.star k))
  let D (u : Fin k) (ξ : Fin k → ℝ) := sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 u
  rw [pg_star_new q.mat q.tr q.σ q.ψ (Nat.lt_succ_self k) (ht.trans (Nat.lt_succ_self k)) 2]
  change (if cls q.mat q.tr t = oppClass q.mat q.tr k then
    (∫ ξ, aRow q.mat q.tr (q.star k) (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) (eg ξ) t *
      inpM q.σ q.φ (q.star k) k k (q.row k ξ) ∂(stdPi k)) -
      ∑ u : Fin k, if cls q.mat q.tr u = cls q.mat q.tr k then L k u *
        ∫ ξ, aRow q.mat q.tr (q.star k) (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) (eg ξ) t *
          D u ξ ∂(stdPi k) else 0 else 0) = _
  simp only [hc, if_true, aRow_star, eg_fin _ ht]
  have hint (u : Fin k) : Integrable (fun ξ : Fin k → ℝ => ξ ⟨t, ht⟩ *
      (if cls q.mat q.tr u = cls q.mat q.tr k then L k u * D u ξ else 0)) (stdPi k) := by
    by_cases hu : cls q.mat q.tr u = cls q.mat q.tr k
    · simp only [hu, if_true]
      exact ((hD u).const_mul (L k u)).congr (Eventually.of_forall fun ξ => by ring)
    · simp only [hu, if_false, mul_zero]
      exact integrable_zero _ _ _
  unfold resStar
  simp_rw [mul_sub, Finset.mul_sum]
  rw [integral_sub hX (integrable_finset_sum _ fun u _ => hint u), integral_finsetSum _ fun u _ => hint u]
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases hu : cls q.mat q.tr u = cls q.mat q.tr k
  · simp only [hu, if_true]
    rw [← integral_const_mul]
    apply integral_congr_ae
    exact Eventually.of_forall fun ξ => by ring
  · simp [hu]

lemma starred_direction_memLp {q : Spec M} {k : ℕ}
    (hX : ∀ t < k, MemLp (fun ξ => inpM q.σ q.φ (q.star k) k t (q.row k ξ)) 2 (stdPi k)) :
    ∀ s < k, MemLp (fun ξ => sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 s) 2 (stdPi k) := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro hs
    have hsum : MemLp (fun ξ => ∑ t : Fin s, if cls q.mat q.tr t = cls q.mat q.tr s then
        pg (q.star k) 0 s t * sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 t else 0) 2 (stdPi k) := by
      refine memLp_finsetSum Finset.univ fun t _ => ?_
      by_cases ht : cls q.mat q.tr t = cls q.mat q.tr s
      · simpa only [if_pos ht] using ((ih t t.isLt (t.isLt.trans hs)).const_mul (pg (q.star k) 0 s t))
      · simp only [if_neg ht]
        exact MemLp.zero
    have h := ((hX s hs).sub hsum).const_mul (pg (q.star k) 3 s s)
    exact MemLp.ae_eq (Eventually.of_forall fun ξ => (sg_dir_rec q.mat q.tr q.σ q.φ hs (q.star k) ξ).symm) h

lemma starred_direction_ae_gs {q : Spec M} {k : ℕ} (c : Fin (2*M))
    (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a)))
    (hused : ∀ a < k, cls q.mat q.tr a = c → usedLater q.mat q.K a)
    (X : ℕ → Programs.Measurable.l2Fun k)
    (hX : ∀ a < k, (fun ξ => inpM q.σ q.φ (q.star k) k a (q.row k ξ)) =ᵐ[stdPi k] (X a : (Fin k → ℝ) → ℝ))
    (hΓ : ∀ a b, a < k → b < k → gramB (Programs.Measurable.l2B k) X a b =
      gramG q.mat q.tr q.σ q.φ k (q.star k) a b) :
    ∀ s < k, cls q.mat q.tr s = c →
      (fun ξ => sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 s) =ᵐ[stdPi k]
        (gsVec (Programs.Measurable.l2B k) (cls q.mat q.tr) X c s).val := by
  let cl := cls q.mat q.tr
  let B := Programs.Measurable.l2B k
  let Γ := gramB B X
  let D := gsVec B cl X c
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro hs hc
    have hL (t : ℕ) (ht : t ≤ s) : pg (q.star k) 0 s t = cholRec cl Γ s t := by
      rw [pg_star_own_chol q.mat q.tr q.σ q.ψ hs ht]
      exact cholRec_congr cl s (fun a b ha hb =>
        (NonSmooth.gramA_stage q.mat q.tr q.σ hφ hs.le ha hb).symm.trans
          ((hΓ a b (ha.trans_lt hs) (hb.trans_lt hs)).symm)) t
    have hInvSlot : pg (q.star k) 3 s s = (cholRec cl Γ s s)⁻¹ := by
      rw [pg_star_own_inv q.mat q.tr q.σ q.ψ hs (hused s hs hc)]
      exact congrArg Inv.inv (cholRec_congr cl s (fun a b ha hb =>
        (NonSmooth.gramA_stage q.mat q.tr q.σ hφ hs.le ha hb).symm.trans
          ((hΓ a b (ha.trans_lt hs) (hb.trans_lt hs)).symm)) s)
    have he (t : Fin s) : ∀ᵐ ξ ∂(stdPi k), cl t = c →
        sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 t = (D t : (Fin k → ℝ) → ℝ) ξ := by
      by_cases ht : cl t = c
      · exact (ih t t.isLt (t.isLt.trans hs) ht).mono fun ξ he _ => he
      · exact Eventually.of_forall fun _ h => (ht h).elim
    filter_upwards [hX s hs, ae_all_iff.2 he] with ξ hξ hD
    rw [sg_dir_rec q.mat q.tr q.σ q.φ hs, hInvSlot, hξ]
    change _ = (gsVec B cl X c s).val ξ
    rw [gsVec_eq]
    simp only [Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cl t = c
    · have hh : cls q.mat q.tr t = cls q.mat q.tr s := ht.trans hc.symm
      simp only [ht, hh, if_true]
      rw [hL t t.isLt.le, hD t ht] <;> rfl
    · have hh : cls q.mat q.tr t ≠ cls q.mat q.tr s := fun h => ht (h.trans hc)
      simp [ht, hh]

private lemma starred_residual_restrict {q : Spec M} {k s : ℕ}
    (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a))) (hs : s < k) (ξ : Fin k → ℝ) :
    resU q.mat q.tr q.σ q.φ q.ψ q.K k s ξ =
      resStar q.mat q.tr q.σ q.φ q.ψ q.K s (restrRow hs.le ξ) := by
  unfold resU resStar
  rw [inpM_stage q.mat q.tr q.σ q.φ q.ψ hs.le ξ]
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  have hpg : pg (q.star k) 0 s t =
      cholRec (cls q.mat q.tr) (gramG q.mat q.tr q.σ q.φ s (q.star s)) s t :=
    pg_star_own_chol q.mat q.tr q.σ q.ψ hs t.isLt.le
  rw [hpg]
  have hsg : sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 t =
      sg (stG q.mat q.tr q.σ q.φ s (q.star s) (restrRow hs.le ξ)) 1 t := by
    rw [sg, sg, dif_pos (t.isLt.trans hs), dif_pos t.isLt]
    exact stG_stage q.mat q.tr q.σ q.φ q.ψ hs.le ξ t 1
  rw [hsg]

private lemma starred_residual_measurable {q : Spec M} (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a)))
    (s : ℕ) : Measurable (resStar q.mat q.tr q.σ q.φ q.ψ q.K s) := by
  unfold resStar
  refine (NonSmooth.measurable_inp_zGA q.mat q.tr q.σ hφ (q.star s) s).sub
    (Finset.measurable_sum _ fun j _ => ?_)
  by_cases hj : cls q.mat q.tr j = cls q.mat q.tr s
  · simp only [hj, if_true]
    refine measurable_const.mul ?_
    simp only [sg, dif_pos j.isLt]
    exact NonSmooth.measurable_stG q.mat q.tr q.σ q.φ
      (fun a m => NonSmooth.measurable_of_stacked_right (hφ a) m) s (q.star s) j 1
  · simp only [hj, if_false]
    exact measurable_const

lemma starred_direction_covariance {q : Spec M}
    (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a))) {k s t : ℕ} (hs : s < k) (ht : t < k)
    (hc : cls q.mat q.tr t = oppClass q.mat q.tr s)
    (hX : ∀ a ≤ s, MemLp (fun ξ => inpM q.σ q.φ (q.star s) s a (q.row s ξ)) 2 (stdPi s)) :
    (∫ ξ, eg ξ t * sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 s ∂(stdPi k)) =
      pg (q.star k) 3 s s * pg (q.star k) 2 s t := by
  have he (ξ : Fin k → ℝ) : eg ξ t * sg (stG q.mat q.tr q.σ q.φ k (q.star k) ξ) 1 s =
      pg (q.star k) 3 s s * (ξ ⟨t, ht⟩ * resStar q.mat q.tr q.σ q.φ q.ψ q.K s (restrRow hs.le ξ)) := by
    rw [eg_fin _ ht, sg_dir_rec q.mat q.tr q.σ q.φ hs]
    change ξ ⟨t, ht⟩ * (pg (q.star k) 3 s s * resU q.mat q.tr q.σ q.φ q.ψ q.K k s ξ) = _
    rw [starred_residual_restrict hφ hs]
    ring
  simp_rw [he]
  rw [integral_const_mul]
  congr 1
  by_cases hts : t < s
  · have hcoord := Programs.Measurable.memLp_l2Fun (Programs.Measurable.coordL ⟨t, hts⟩)
    have h := frozen_slot_covariance (q := q) hts hc (hcoord.integrable_mul (hX s le_rfl))
      (fun u => hcoord.integrable_mul (starred_direction_memLp (fun a ha => hX a ha.le) u u.isLt))
    rw [pg_thetaStarGM_stage q.mat q.tr q.σ q.φ q.ψ (Nat.succ_le_of_lt hs) 2 (Nat.lt_succ_self s)
      (hts.trans (Nat.lt_succ_self s)), h]
    have hm : Measurable (fun ξ : Fin s → ℝ => ξ ⟨t, hts⟩ * resStar q.mat q.tr q.σ q.φ q.ψ q.K s ξ) :=
      (measurable_pi_apply _).mul (starred_residual_measurable hφ s)
    rw [← stdPi_map_restr hs.le, integral_map (measurable_restrRow hs.le).aemeasurable hm.aestronglyMeasurable] <;> rfl
  · rw [pg_star_two_ge q.mat q.tr q.σ q.φ q.ψ k s t (le_of_not_gt hts)]
    exact Programs.Measurable.integral_coord_mul_restrRow hs.le ⟨t, ht⟩ (le_of_not_gt hts)
      (starred_residual_measurable hφ s)

lemma starred_covariance_later {q : Spec M} {k u t : ℕ}
    (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a))) (hku : k < u) (ht : t < k)
    (hc : cls q.mat q.tr t = oppClass q.mat q.tr k)
    (hX : ∀ a ≤ k, MemLp (fun ξ => inpM q.σ q.φ (q.star k) k a (q.row k ξ)) 2 (stdPi k)) :
    pg (q.star u) 2 k t =
      ∫ ξ, eg ξ t * resU q.mat q.tr q.σ q.φ q.ψ q.K u k ξ ∂(stdPi u) := by
  have hcoord := Programs.Measurable.memLp_l2Fun (Programs.Measurable.coordL ⟨t, ht⟩)
  have h := frozen_slot_covariance (q := q) ht hc (hcoord.integrable_mul (hX k le_rfl))
    (fun i => hcoord.integrable_mul (starred_direction_memLp (fun a ha => hX a ha.le) i i.isLt))
  rw [pg_thetaStarGM_stage q.mat q.tr q.σ q.φ q.ψ (Nat.succ_le_of_lt hku) 2 (Nat.lt_succ_self k) (ht.trans (Nat.lt_succ_self k)), h]
  have hm : Measurable (fun ξ : Fin k → ℝ => ξ ⟨t, ht⟩ * resStar q.mat q.tr q.σ q.φ q.ψ q.K k ξ) :=
    (measurable_pi_apply _).mul (starred_residual_measurable hφ k)
  rw [← stdPi_map_restr hku.le, integral_map (measurable_restrRow hku.le).aemeasurable hm.aestronglyMeasurable]
  apply integral_congr_ae
  exact Eventually.of_forall fun ξ => by
    change restrRow hku.le ξ ⟨t, ht⟩ * resStar q.mat q.tr q.σ q.φ q.ψ q.K k (restrRow hku.le ξ) =
      eg ξ t * resU q.mat q.tr q.σ q.φ q.ψ q.K u k ξ
    rw [starred_residual_restrict hφ hku, eg_fin _ (ht.trans hku)] <;> rfl

end TensorEngine.Programs.GenX.ParamControlled
