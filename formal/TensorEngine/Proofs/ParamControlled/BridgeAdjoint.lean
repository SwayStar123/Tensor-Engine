import TensorEngine.Proofs.ParamControlled.BridgeCovariance

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

lemma starred_last_decomposition {q : Spec M} {k : ℕ} (hk : k < q.K)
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

end TensorEngine.Programs.GenX.ParamControlled
