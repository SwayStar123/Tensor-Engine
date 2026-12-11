-- owner: S-G5b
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

/-- P447b Lemma 3.3a(1): both the parameter bridge and the pointwise row bridge. -/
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

private lemma starred_direction_memLp {q : Spec M} {k : ℕ}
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

private lemma starred_direction_ae_gs {q : Spec M} {k : ℕ} (c : Fin (2*M))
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

private lemma starred_direction_covariance {q : Spec M}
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

private lemma starred_covariance_later {q : Spec M} {k u t : ℕ}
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

private lemma starred_last_decomposition {q : Spec M} {k : ℕ} (hk : k < q.K)
    (hφ : ∀ a, Measurable (NonSmooth.stacked (q.φ a)))
    (hX : ∀ s ≤ k, ∀ a ≤ s, MemLp (fun ξ => inpM q.σ q.φ (q.star s) s a (q.row s ξ)) 2 (stdPi s))
    (ξ : Fin (k+1) → ℝ) :
    q.row (k+1) ξ (Fin.last k) =
      (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then pg (q.star (k+1)) 0 k s * eg ξ s else 0)
      + pg (q.star (k+1)) 0 k k * eg ξ k
      + ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then
        cxU q.mat q.tr q.σ q.φ q.ψ q.K (k+1) k t *
          sg (stG q.mat q.tr q.σ q.φ (k+1) (q.star (k+1)) ξ) 1 t else 0 := by
  let θ := q.star (k+1)
  let S (ζ : Fin (k+1) → ℝ) := stG q.mat q.tr q.σ q.φ (k+1) θ ζ
  let X (a : ℕ) (ζ : Fin (k+1) → ℝ) := inpM q.σ q.φ θ (k+1) a (q.row (k+1) ζ)
  have hX' (a : ℕ) (ha : a ≤ k) : MemLp (X a) 2 (stdPi (k+1)) := by
    have hPres : MeasurePreserving (restrRow (ha.trans (Nat.le_succ k))) (stdPi (k+1)) (stdPi a) :=
      ⟨measurable_restrRow _, stdPi_map_restr _⟩
    exact MemLp.ae_eq (Eventually.of_forall fun ζ =>
      (inpM_stage q.mat q.tr q.σ q.φ q.ψ (ha.trans (Nat.le_succ k)) ζ).symm)
      ((hX a ha a le_rfl).comp_measurePreserving hPres)
  have hD := starred_direction_memLp (q := q) (k := k+1) (fun a ha => hX' a (Nat.lt_succ_iff.mp ha))
  have hL {s t : ℕ} (hs : s ≤ k) (ht : t ≤ s) : pg θ 0 s t =
      cholRec (cls q.mat q.tr) (gramG q.mat q.tr q.σ q.φ (k+1) θ) s t := by
    rw [pg_star_own_chol q.mat q.tr q.σ q.ψ (Nat.lt_succ_of_le hs) ht]
    exact cholRec_congr _ s (fun a b ha hb =>
      (NonSmooth.gramA_stage q.mat q.tr q.σ hφ (hs.trans (Nat.le_succ k)) ha hb).symm) t
  have hInvSlot (s : Fin k) (hs : cls q.mat q.tr s = cls q.mat q.tr k) :
      pg θ 3 s s = (pg θ 0 s s)⁻¹ := by
    have hu : usedLater q.mat q.K s := ⟨k, Finset.mem_Ioo.2 ⟨s.isLt, hk⟩,
      ((cls_eq_iff q.mat q.tr).1 hs).1.symm⟩
    rw [pg_star_own_inv q.mat q.tr q.σ q.ψ (s.isLt.trans (Nat.lt_succ_self k)) hu,
      pg_star_own_chol q.mat q.tr q.σ q.ψ (s.isLt.trans (Nat.lt_succ_self k)) le_rfl]
  have hCov (t : Fin k) (ht : cls q.mat q.tr t = oppClass q.mat q.tr k) :
      cxU q.mat q.tr q.σ q.φ q.ψ q.K (k+1) k t =
        pg θ 2 k t + ∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
          pg θ 0 k s * (pg θ 3 s s * pg θ 2 s t) else 0 := by
    let Y (s : Fin k) (ζ : Fin (k+1) → ℝ) := if cls q.mat q.tr s = cls q.mat q.tr k then
      pg θ 0 k s * sg (S ζ) 1 s else 0
    have hξ := Programs.Measurable.memLp_l2Fun
      (Programs.Measurable.coordL (Fin.castSucc t))
    have heg (ζ : Fin (k+1) → ℝ) : eg ζ t = ζ (Fin.castSucc t) :=
      eg_fin _ (t.isLt.trans (Nat.lt_succ_self k))
    have hY (s : Fin k) : Integrable (fun ζ => eg ζ t * Y s ζ) (stdPi (k+1)) := by
      by_cases hs : cls q.mat q.tr s = cls q.mat q.tr k
      · have hi : Integrable (fun ζ => ζ (Fin.castSucc t) * sg (S ζ) 1 s) (stdPi (k+1)) :=
          hξ.integrable_mul (hD s (s.isLt.trans (Nat.lt_succ_self k)))
        refine (hi.const_mul (pg θ 0 k s)).congr (Eventually.of_forall fun ζ => ?_)
        change pg θ 0 k s * (ζ (Fin.castSucc t) * sg (S ζ) 1 s) = eg ζ t * Y s ζ
        simp only [heg, Y, if_pos hs]
        ring
      · simp only [Y, if_neg hs, mul_zero]
        exact integrable_zero _ _ _
    have hRest : Integrable (fun ζ => eg ζ t * resU q.mat q.tr q.σ q.φ q.ψ q.K (k+1) k ζ) (stdPi (k+1)) := by
      change Integrable (fun ζ => eg ζ t * (X k ζ - ∑ s, Y s ζ)) (stdPi (k+1))
      simp_rw [mul_sub, Finset.mul_sum]
      have hi : Integrable (fun ζ => ζ (Fin.castSucc t) * X k ζ) (stdPi (k+1)) :=
        hξ.integrable_mul (hX' k le_rfl)
      exact (by simpa only [heg] using hi :
        Integrable (fun ζ => eg ζ t * X k ζ) (stdPi (k+1))).sub (integrable_finset_sum _ fun s _ => hY s)
    have hsplit (ζ : Fin (k+1) → ℝ) : eg ζ t * X k ζ =
        eg ζ t * resU q.mat q.tr q.σ q.φ q.ψ q.K (k+1) k ζ + ∑ s, eg ζ t * Y s ζ := by
      rw [← Finset.mul_sum, ← mul_add]
      change _ = eg ζ t * (X k ζ - (∑ s, Y s ζ) + ∑ s, Y s ζ)
      rw [sub_add_cancel]
    change (∫ ζ, eg ζ t * X k ζ ∂(stdPi (k+1))) = _
    simp_rw [hsplit]
    rw [integral_add hRest (integrable_finset_sum _ fun s _ => hY s),
      integral_finsetSum _ fun s _ => hY s,
      ← starred_covariance_later hφ (Nat.lt_succ_self k) t.isLt ht (hX k le_rfl)]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : cls q.mat q.tr s = cls q.mat q.tr k
    · have hcs := ht.trans (oppClass_eq_of_cls q.mat q.tr hs).symm
      simp only [Y, hs, if_true]
      calc
        _ = pg θ 0 k s * ∫ ζ, eg ζ t * sg (S ζ) 1 s ∂(stdPi (k+1)) := by
          rw [← integral_const_mul]
          exact integral_congr_ae (Eventually.of_forall fun ζ => by ring)
        _ = _ := by
          rw [starred_direction_covariance hφ
            (s.isLt.trans (Nat.lt_succ_self k)) (t.isLt.trans (Nat.lt_succ_self k)) hcs (hX s s.isLt.le)]
    · simp [Y, hs]
  change zG q.mat q.tr q.σ q.φ (k+1) θ ξ ⟨k, Nat.lt_succ_self k⟩ = _
  rw [zG_rec q.mat q.tr q.σ q.φ (Nat.lt_succ_self k) θ ξ, aRow_star q.mat q.tr q.σ q.φ q.ψ]
  have hrow (s : Fin k) (hs : cls q.mat q.tr s = cls q.mat q.tr k) :
      pg θ 0 k s * gamRow q.mat q.tr θ (S ξ) (eg ξ) s =
        pg θ 0 k s * eg ξ s + pg θ 0 k s * pg θ 3 s s *
          ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then pg θ 2 s t * sg (S ξ) 1 t else 0 := by
    have ho := oppClass_eq_of_cls q.mat q.tr hs
    have hsum : (∑ t : Fin s, if cls q.mat q.tr t = oppClass q.mat q.tr s then pg θ 2 s t * sg (S ξ) 1 t else 0)
        = ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then pg θ 2 s t * sg (S ξ) 1 t else 0 := by
      rw [ho]
      refine sum_fin_extend s.isLt.le (fun t => if cls q.mat q.tr t = oppClass q.mat q.tr k then
        pg θ 2 s t * sg (S ξ) 1 t else 0) fun t ht => ?_
      simp [θ, pg_star_two_ge q.mat q.tr q.σ q.φ q.ψ (k+1) s t ht]
    unfold gamRow
    rw [aRow_star q.mat q.tr q.σ q.φ q.ψ, hsum, hInvSlot s hs]
    by_cases hz : pg θ 0 s s = 0
    · have hh := hL s.isLt.le le_rfl
      rw [hz] at hh
      have hz' : pg θ 0 k s = 0 := by
        rw [hL le_rfl s.isLt.le, cholRec_lt_same _ _ s.isLt hs, ← hh, div_zero]
      simp [hz']
    · field_simp
  have hr : (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
      pg θ 0 k s * gamRow q.mat q.tr θ (S ξ) (eg ξ) s else 0) =
      (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then pg θ 0 k s * eg ξ s else 0) +
      ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then
        (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
          pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg (S ξ) 1 t else 0 := by
    have he : (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
        pg θ 0 k s * gamRow q.mat q.tr θ (S ξ) (eg ξ) s else 0) =
        ∑ s : Fin k, ((if cls q.mat q.tr s = cls q.mat q.tr k then pg θ 0 k s * eg ξ s else 0) +
          ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then
            (if cls q.mat q.tr s = cls q.mat q.tr k then pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg (S ξ) 1 t else 0) := by
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : cls q.mat q.tr s = cls q.mat q.tr k
      · simp only [hs, if_true]
        rw [hrow s hs, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
      · simp [hs]
    rw [he, Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
      (f := fun s t : Fin k => if cls q.mat q.tr t = oppClass q.mat q.tr k then
        (if cls q.mat q.tr s = cls q.mat q.tr k then pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) *
        sg (S ξ) 1 t else 0)]
    congr 1
    exact Finset.sum_congr rfl fun t _ => by split_ifs <;> simp [Finset.sum_mul]
  change (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
      pg θ 0 k s * gamRow q.mat q.tr θ (S ξ) (eg ξ) s else 0) + pg θ 0 k k * eg ξ k +
      (∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then pg θ 2 k t * sg (S ξ) 1 t else 0) = _
  rw [hr]
  have hc : (∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then
      cxU q.mat q.tr q.σ q.φ q.ψ q.K (k+1) k t * sg (S ξ) 1 t else 0) =
      (∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then
        (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
          pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg (S ξ) 1 t else 0) +
      ∑ t : Fin k, if cls q.mat q.tr t = oppClass q.mat q.tr k then pg θ 2 k t * sg (S ξ) 1 t else 0 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cls q.mat q.tr t = oppClass q.mat q.tr k
    · simp only [ht, if_true, hCov t ht]
      have hm : (∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
          pg θ 0 k s * (pg θ 3 s s * pg θ 2 s t) else 0) =
           ∑ s : Fin k, if cls q.mat q.tr s = cls q.mat q.tr k then
             pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0 := by
        exact Finset.sum_congr rfl fun s _ => by split_ifs <;> ring
      rw [hm]
      ring
    · simp [ht]
  rw [hc]
  ring

open Programs.Measurable in
/-- The last-coordinate calculation uses Gram identification and equality of adjoints in the opposite span. -/
lemma frozen_last_eq_zRow {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k < p.K)
    (ih : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k) :
    (fun e => p.frozenRow (k + 1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k + 1) e (Fin.last k) := by
  classical
  let u := k+1
  have hOne : (1 : ℕ → ℝ) = fun _ => 1 := rfl
  let q : Spec M := ⟨p.mat, p.tr, p.σ, phiMF p.frozen, psi0, p.K⟩
  let w := oppClass p.mat p.tr k
  let cl := cls p.mat p.tr
  let θ := q.star u
  let X (a : ℕ) := xL p.mat p.tr p.σ (fun _ => 1) hφ hT u a
  let B := l2B u
  let Γ := gramB B X
  let D := gsVec B cl X w
  have hq (m : ℕ) (ξ : Fin m → ℝ) : p.frozenRow m ξ = q.row m ξ :=
    zG_rel (rel_thetaStarG_gen p.mat p.tr p.σ (φ := p.frozen) psi0 p.K m) ξ
  have hφq (a : ℕ) : Measurable (NonSmooth.stacked (q.φ a)) :=
    (hφ a).comp (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.natAdd a i))
  have hBase (a : ℕ) : MemLp (fun ξ => inpM q.σ q.φ (q.star k) k a (q.row k ξ)) 2 (stdPi k) := by
    refine MemLp.ae_eq ?_ (memLp_l2Fun (xL p.mat p.tr p.σ (fun _ => 1) hφ hT k a))
    filter_upwards [ih] with ξ hξ
    change Programs.inp p.σ p.frozen k a (zRow p.mat p.tr p.σ p.frozen 1 k ξ) =
      inpM q.σ q.φ (q.star k) k a (q.row k ξ)
    rw [← hξ, hq k ξ]
    exact inp_eq_inpM p.σ p.frozen (q.star k) k a (q.row k ξ)
  have hXsmall (s : ℕ) (hs : s ≤ k) (a : ℕ) (ha : a ≤ s) :
      MemLp (fun ξ => inpM q.σ q.φ (q.star s) s a (q.row s ξ)) 2 (stdPi s) := by
    let F (ξ : Fin s → ℝ) := inpM q.σ q.φ (q.star s) s a (q.row s ξ)
    have hm : Measurable F := NonSmooth.measurable_inp_zGA q.mat q.tr q.σ hφq (q.star s) a
    have h : MemLp F 2 ((stdPi k).map (restrRow hs)) := by
      have hm' : AEStronglyMeasurable F ((stdPi k).map (restrRow hs)) := hm.aestronglyMeasurable
      apply (memLp_map_measure_iff hm' (measurable_restrRow hs).aemeasurable).2
      refine MemLp.ae_eq (Eventually.of_forall fun ξ => ?_) (hBase a)
      change inpM q.σ q.φ (q.star k) k a (q.row k ξ) = F (restrRow hs ξ)
      unfold F
      rw [inpM_stage q.mat q.tr q.σ q.φ q.ψ (ha.trans hs), inpM_stage q.mat q.tr q.σ q.φ q.ψ ha]
      rfl
    rwa [stdPi_map_restr] at h
  have hprior : ∀ᵐ ξ ∂(stdPi u), q.row k (Fin.init ξ) = zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init ξ) := by
    have hp : ∀ᵐ ξ ∂(stdPi u), p.frozenRow k (Fin.init ξ) = zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init ξ) :=
      ae_of_ae_map (p := fun e => p.frozenRow k e = zRow p.mat p.tr p.σ p.frozen 1 k e)
        (Programs.measurable_init k).aemeasurable (by rw [Programs.stdPi_map_init]; exact ih)
    filter_upwards [hp] with ξ hξ
    rwa [← hq k (Fin.init ξ)]
  have hInput (a : ℕ) (ha : a < u) :
      (fun ξ => inpM q.σ q.φ θ u a (q.row u ξ)) =ᵐ[stdPi u] (X a : (Fin u → ℝ) → ℝ) := by
    have ha' : a ≤ k := Nat.lt_succ_iff.mp ha
    filter_upwards [hprior] with ξ hξ
    change inpM p.σ (phiMF p.frozen) θ u a (q.row u ξ) =
      Programs.inp p.σ p.frozen u a (zRow p.mat p.tr p.σ p.frozen 1 u ξ)
    rw [← inp_eq_inpM p.σ p.frozen θ u a]
    rw [Programs.inp_init _ _ ha', Programs.inp_init _ _ ha', init_zRow]
    have hqinit : Fin.init (q.row u ξ) = q.row k (Fin.init ξ) := by
      change Fin.init (zG q.mat q.tr q.σ q.φ (k+1) (q.star (k+1)) ξ) = _
      rw [init_zGM]
      exact congrArg (fun θ => zG q.mat q.tr q.σ q.φ k θ (Fin.init ξ)) (restP_growP _ _)
    rw [hqinit, hξ]
  have hΓ (a b : ℕ) (ha : a < u) (hb : b < u) :
      Γ a b = gramG q.mat q.tr q.σ q.φ u θ a b := by
    change (∫ ξ, (X a : (Fin u → ℝ) → ℝ) ξ * (X b : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u)) = _
    apply integral_congr_ae
    filter_upwards [hInput a ha, hInput b hb] with ξ h₁ h₂
    exact congrArg₂ (· * ·) h₁.symm h₂.symm
  have hΓpop (a b : ℕ) (ha : a ≤ k) (hb : b ≤ k) :
      Γ a b = popGram p.σ p.frozen (limLaw p.mat p.tr p.σ p.frozen 1 u) a b :=
    (popGram_eq_integral hφ le_rfl (ha.trans (Nat.le_succ k)) (hb.trans (Nat.le_succ k))).symm
  have hL (a b : ℕ) (ha : a ≤ k) :
      cholRec cl Γ a b = cholStar p.mat p.tr p.σ p.frozen 1 u a b :=
    cholRec_congr cl a (fun i j hi hj => hΓpop i j (hi.trans ha) (hj.trans ha)) b
  have hslot (a b : ℕ) (ha : a ≤ k) (hb : b ≤ a) :
      pg θ 0 a b = cholStar p.mat p.tr p.σ p.frozen 1 u a b := by
    rw [pg_star_own_chol q.mat q.tr q.σ q.ψ (Nat.lt_succ_of_le ha) hb]
    refine (cholRec_congr cl a (fun i j hi hj => ?_) b).trans (hL a b ha)
    exact (NonSmooth.gramA_stage q.mat q.tr q.σ hφq (ha.trans (Nat.le_succ k)) hi hj).symm.trans
      (hΓ i j (Nat.lt_succ_of_le (hi.trans ha)) (Nat.lt_succ_of_le (hj.trans ha))).symm
  have hused (a : ℕ) (ha : a < u) (hc : cl a = w) : usedLater q.mat q.K a := by
    have hae : a ≠ k := by
      intro hh
      subst a
      exact cls_ne_opp p.mat p.tr k hc
    have hak : a < k := lt_of_le_of_ne (Nat.lt_succ_iff.mp ha) hae
    exact ⟨k, Finset.mem_Ioo.2 ⟨hak, hk⟩, ((cls_eq_opp_iff p.mat p.tr).1 hc).1.symm⟩
  have hDir := starred_direction_ae_gs w hφq hused X hInput hΓ
  let O := oppSpan p.mat p.tr p.σ (fun _ => 1) hφ hT u k
  let β (t : Fin k) := cxU q.mat q.tr q.σ q.φ q.ψ q.K u k t
  let Y : l2Fun u := ∑ t : Fin k, if cl t = w then β t • D t else 0
  have hspanD (t : ℕ) (ht : t < k) (htc : cl t = w) : D t ∈ O := by
    induction t using Nat.strong_induction_on with
    | _ t ih =>
      change gsVec B cl X w t ∈ O
      rw [gsVec_eq]
      refine O.smul_mem _ (O.sub_mem ?_ (Submodule.sum_mem _ fun s _ => ?_))
      · exact Submodule.subset_span ⟨(⟨⟨t, ht⟩, htc⟩ : oppIdx p.mat p.tr k), rfl⟩
      · by_cases hs : cl s = w
        · simp only [hs, if_true]
          exact O.smul_mem _ (ih s s.isLt (s.isLt.trans ht) hs)
        · simp [hs]
  have hspan : Y ∈ O := by
    unfold Y
    refine Submodule.sum_mem _ fun t _ => ?_
    by_cases ht : cl t = w
    · simp only [ht, if_true]
      exact O.smul_mem _ (hspanD t t.isLt ht)
    · simp [ht]
  have hcross (a t : Fin k) (ha : cl a = w) (ht : cl t = w) :
      B (X a) (D t) = cholStar p.mat p.tr p.σ p.frozen 1 u a t := by
    have hsym (x y : l2Fun u) : B x y = B y x := by
      simp only [B, l2B_apply, mul_comm]
    have hpos (x : l2Fun u) : 0 ≤ B x x := integral_nonneg fun _ => mul_self_nonneg _
    exact (gs_bilin0_cross (B := B) (c := cl) (X := X) hsym hpos (m := k) (w := w) D
      (fun s _ _ => gsVec_eq B cl X w s) a a.isLt ha t t.isLt ht).trans (hL a t a.isLt.le)
  have hβ (t : Fin k) : β t = B (coordL (Fin.castSucc t)) (X k) := by
    unfold β cxU
    rw [show B (coordL (Fin.castSucc t)) (X k) =
      ∫ ξ, ξ (Fin.castSucc t) * (X k : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) from rfl]
    apply integral_congr_ae
    filter_upwards [hInput k (Nat.lt_succ_self k)] with ξ hξ
    rw [eg_fin _ (t.isLt.trans (Nat.lt_succ_self k)), hξ]
    exact congrArg (fun i : Fin u => ξ i * (X k).val ξ) (Fin.ext rfl)
  have hY (a : Fin k) (ha : cl a = w) :
      B (X a) Y = B (hatL p.mat p.tr p.σ p.frozen (fun _ => 1) u a) (X k) := by
    unfold Y B
    rw [map_sum, l2B_hatL, Fin.sum_univ_castSucc]
    have hlast : cholStar p.mat p.tr p.σ p.frozen (fun _ => 1) u a (Fin.last k) = 0 := cholStar_gt a.isLt
    rw [hlast, zero_mul, add_zero]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cl t = w
    · rw [if_pos ht, map_smul, smul_eq_mul]
      change β t * B (X a) (D t) =
        cholStar p.mat p.tr p.σ p.frozen (fun _ => 1) u a t * B (coordL (Fin.castSucc t)) (X k)
      rw [hcross a t ha ht, hβ t, hOne]
      exact mul_comm _ _
    · have hne : cl t ≠ cl a := fun h => ht (h.trans ha)
      simp [ht, cholStar_of_ne hne]
  let W : l2Fun u := dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u k
  have hTspan : W ∈ O := dotL_mem_oppSpan hφ hT k (Nat.lt_succ_self k)
  let V := Y - W
  have hVspan : V ∈ O := O.sub_mem hspan hTspan
  have hV (a : oppIdx p.mat p.tr k) : B (X a) V = 0 := by
    have hAdj := adjoint (θ := fun _ => 1) hφ hT (fun _ _ _ => rfl) (K := u) k (Nat.lt_succ_self k) a
      (a.1.isLt.trans (Nat.lt_succ_self k)) a.2
    change B (X a) (Y-W) = 0
    rw [map_sub, hY a a.2]
    simpa only [B, W, X, one_mul] using
      (sub_eq_zero.mpr hAdj.symm)
  have hV0 : B V V = 0 := l2B_eq_zero_of_mem_span hVspan (by
    rintro _ ⟨a, rfl⟩
    exact hV a)
  have hYae : (Y : (Fin u → ℝ) → ℝ) =ᵐ[stdPi u] (W : (Fin u → ℝ) → ℝ) := by
    change (∫ ξ, (V : (Fin u → ℝ) → ℝ) ξ * (V : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u)) = 0 at hV0
    have hVae := (integral_eq_zero_iff_of_nonneg
      (f := fun ξ => V.val ξ * V.val ξ) (fun ξ => mul_self_nonneg _)
      ((memLp_l2Fun V).integrable_mul (memLp_l2Fun V))).mp hV0
    filter_upwards [hVae] with ξ hξ
    change V.val ξ * V.val ξ = 0 at hξ
    have h := mul_self_eq_zero.mp hξ
    change Y.val ξ - W.val ξ = 0 at h
    exact sub_eq_zero.mp h
  have hDir' (t : Fin k) : ∀ᵐ ξ ∂(stdPi u), cl t = w →
      sg (stG q.mat q.tr q.σ q.φ u θ ξ) 1 t = (D t : (Fin u → ℝ) → ℝ) ξ := by
    by_cases ht : cl t = w
    · exact (hDir t (t.isLt.trans (Nat.lt_succ_self k)) ht).mono fun _ h _ => h
    · exact Eventually.of_forall fun _ h => (ht h).elim
  filter_upwards [hYae, ae_all_iff.2 hDir'] with ξ hy hdir
  have hHat : (∑ s : Fin k, if cl s = cl k then pg θ 0 k s * eg ξ s else 0)
      + pg θ 0 k k * eg ξ k = zHat p.mat p.tr p.σ p.frozen 1 u k ξ := by
    unfold zHat
    rw [Fin.sum_univ_castSucc, Fin.val_last, ← hslot k k le_rfl le_rfl]
    rw [eg_fin _ (Nat.lt_succ_self k)]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : cl s = cl k
    · rw [if_pos hs, hslot k s le_rfl s.isLt.le, eg_fin _ (s.isLt.trans (Nat.lt_succ_self k))]
      exact congrArg (fun i : Fin u => cholStar p.mat p.tr p.σ p.frozen 1 u k s * ξ i) (Fin.ext rfl)
    · have hz : cholStar p.mat p.tr p.σ p.frozen 1 u k (Fin.castSucc s) = 0 :=
        cholStar_of_ne (show cls p.mat p.tr (Fin.castSucc s) ≠ cls p.mat p.tr k from hs)
      rw [if_neg hs, hz, zero_mul]
  have hDot : (∑ t : Fin k, if cl t = w then β t * sg (stG q.mat q.tr q.σ q.φ u θ ξ) 1 t else 0) =
      (Y : (Fin u → ℝ) → ℝ) ξ := by
    unfold Y
    simp only [Submodule.coe_sum, Finset.sum_apply]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cl t = w
    · simp only [ht, if_true, Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, hdir t ht]
    · simp [ht]
  rw [hq u ξ, starred_last_decomposition (q := q) hk hφq hXsmall ξ, hHat, hDot, hy]
  change zHat p.mat p.tr p.σ p.frozen (fun _ => 1) u k ξ +
    (dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u (Fin.last k)).val ξ = _
  have hW : (dotL p.mat p.tr p.σ (fun _ => 1) hφ hT u (Fin.last k)).val ξ =
      zRow p.mat p.tr p.σ p.frozen (fun _ => 1) u ξ (Fin.last k) -
        zHat p.mat p.tr p.σ p.frozen (fun _ => 1) u k ξ :=
    coe_dotL (θ := fun _ => 1) (K := u) hφ hT (Fin.last k) ξ
  rw [hW, hOne]
  ring

/-- Assemble the previous rows via stdPi_map_init and ae_of_ae_map. -/
lemma frozen_snoc_ae {k : ℕ} (hk : k < p.K)
    (h : p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k)
    (hl : (fun e => p.frozenRow (k+1) e (Fin.last k)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) e (Fin.last k)) :
    p.frozenRow (k+1) =ᵐ[stdPi (k+1)] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 (k+1) := by
  have hi : (fun e : Fin (k+1) → ℝ => p.frozenRow k (Fin.init e)) =ᵐ[stdPi (k+1)]
      fun e => Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init e) := by
    change ∀ᵐ e ∂(stdPi (k+1)), p.frozenRow k (Fin.init e) =
      Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k (Fin.init e)
    exact ae_of_ae_map (μ := stdPi (k+1))
      (p := fun e => p.frozenRow k e = Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k e)
      (Programs.measurable_init k).aemeasurable (by rw [Programs.stdPi_map_init]; exact h)
  filter_upwards [hi, hl] with e he hlast
  have hf : Fin.init (p.frozenRow (k+1) e) = p.frozenRow k (Fin.init e) := by
    change Fin.init (Programs.zG p.mat p.tr p.σ p.frozen (k+1)
      (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K (k+1)) e) = _
    rw [Programs.init_zG] <;> exact congrArg (fun θ => Programs.zG p.mat p.tr p.σ p.frozen k θ (Fin.init e)) (Programs.restP_growP _ _)
  funext j
  refine Fin.lastCases hlast (fun i => ?_) j
  exact congrFun (hf.trans (he.trans (Programs.Measurable.init_zRow (mat := p.mat)
    (tr := p.tr) (σ := p.σ) (φ := p.frozen) (θ := 1) k e).symm)) i

/-- P447b Lemma 3.3a(2), equality of the Gaussian row maps almost everywhere. -/
theorem zG_eq_zRow_ae {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) : ∀ k ≤ p.K,
    p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k := by
  intro k hk
  induction k with
  | zero => exact Filter.Eventually.of_forall fun _ => funext fun i => i.elim0
  | succ k ih =>
    have h := ih (Nat.le_of_succ_le hk)
    exact frozen_snoc_ae p hk h (frozen_last_eq_zRow p hT hφ hφT hk h)

/-- P447b Lemma 3.3a(2), law identification for a frozen program admitting a TestClass. -/
theorem limLaw_frozen_eq_map_zG {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hφ : ∀ a, Measurable (p.frozen a))
    (hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hk : k ≤ p.K) :
    Programs.Measurable.limLaw p.mat p.tr p.σ p.frozen 1 k = (stdPi k).map (p.row k) := by
  rw [Programs.Measurable.limLaw_eq_map_zRow (mat := p.mat) (tr := p.tr) (σ := p.σ) (φ := p.frozen) (θ := 1) hφ,
    ← (frozen_star_bridge p hk).2]
  exact Measure.map_congr (zG_eq_zRow_ae p hT hφ hφT k hk).symm

#print axioms frozen_star_bridge
#print axioms zG_eq_zRow_ae
#print axioms limLaw_frozen_eq_map_zG

end TensorEngine.Programs.GenX.ParamControlled
