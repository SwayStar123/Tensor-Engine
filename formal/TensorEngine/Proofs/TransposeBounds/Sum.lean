/- P51 §4.5 on the executed program (the sum lemma): at a gradient fan-in whose consumers are distinct certified
   sources with a common input dimension, globally ordered, the summed transposed vector g = Σ_k T_kᵀ δ_k does not
   cancel: (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D, D = Σ_k ‖δ_k‖², R = Σ_k m_k/d, and its share along a common forward
   input y is at most 1 − (1 − ε)/(1 + R), for every site at once with probability ≥ 1 − δ. Route: `ansR_law`,
   the consumers' forward events and the two site events (`site_tail_perp`, `site_tail_span`), `site_resampled`,
   `site_exec`, a union bound. -/
import TensorEngine.Proofs.TransposeBounds.SumEvent
import TensorEngine.Proofs.TransposeBounds.SumExec

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The failure of a site's band is a measurable event of the answers. -/
lemma measurableSet_siteBad (hX : Meas X) (S : Finset (Fin K)) (ε R : ℝ) (d a : ℕ) :
    MeasurableSet {A : Fin N → Fin K → ℝ | ¬ SiteOK ε R d (∑ k ∈ S, ∑ i, xin X (Fprog mat tr X K A) k i ^ 2)
      (xin X (Fprog mat tr X K A) a)
      (fun j => ∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K A) k j else 0)} := by
  have hF := measurable_Fprog mat tr X hX (n := N) K
  have hx := fun k => measurable_xin_of hX hF k
  have hg := fun k => measurable_colOf_of hF k
  have hD : Measurable fun A : Fin N → Fin K → ℝ =>
      ∑ k ∈ S, ∑ i, xin X (Fprog mat tr X K A) k i ^ 2 := by
    refine Finset.measurable_sum _ fun k _ => Finset.measurable_sum _ fun i _ => ?_
    exact ((measurable_pi_apply i).comp (hx k)).pow_const 2
  have hΓ : ∀ j : Fin N, Measurable fun A : Fin N → Fin K → ℝ =>
      ∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K A) k j else 0 := by
    intro j
    refine Finset.measurable_sum _ fun k _ => ?_
    by_cases hj : (j : ℕ) < d
    · simp only [hj, ite_true]
      exact measurable_const.mul ((measurable_pi_apply j).comp (hg k))
    · simp only [hj, ite_false]
      exact measurable_const
  have hΓ2 : Measurable fun A : Fin N → Fin K → ℝ =>
      ∑ j : Fin N, (∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K A) k j else 0) ^ 2 :=
    Finset.measurable_sum _ fun j _ => (hΓ j).pow_const 2
  have hdot : Measurable fun A : Fin N → Fin K → ℝ =>
      ∑ j : Fin N, xin X (Fprog mat tr X K A) a j *
        (∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K A) k j else 0) :=
    Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (hx a)).mul (hΓ j)
  have hy2 : Measurable fun A : Fin N → Fin K → ℝ =>
      ∑ j : Fin N, if (j : ℕ) < d then xin X (Fprog mat tr X K A) a j ^ 2 else 0 := by
    refine Finset.measurable_sum _ fun j _ => ?_
    by_cases hj : (j : ℕ) < d
    · simp only [hj, ite_true]
      exact ((measurable_pi_apply j).comp (hx a)).pow_const 2
    · simp only [hj, ite_false]
      exact measurable_const
  have hb : Measurable fun A : Fin N → Fin K → ℝ =>
      SiteOK ε R d (∑ k ∈ S, ∑ i, xin X (Fprog mat tr X K A) k i ^ 2)
        (xin X (Fprog mat tr X K A) a)
        (fun j => ∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K A) k j else 0) := by
    unfold SiteOK
    exact (measurableSet_setOfPred.1 (measurableSet_le (measurable_const.mul hD) (hΓ2.div_const _))).and
      ((measurableSet_setOfPred.1 (measurableSet_le (hΓ2.div_const _) (measurable_const.mul hD))).and
        (measurableSet_setOfPred.1
          (measurableSet_le (hdot.pow_const 2) ((measurable_const.mul hy2).mul hΓ2))))
  exact measurableSet_setOfPred.2 hb.not

/-- **P51 §4.5 on the executed program.** Sources w ∈ Wc as in `event_program` (top-left m_w × d_w
    blocks, forward inputs supported on the first d_w coordinates, transposed ones on the first m_w, at most `cap`
    forward uses). Sites v: transposed uses `site v` of distinct sources with d_w = dv v, whose consumer set is
    globally ordered (`GOrdered`), with at most `capS` forward and `capS` transposed uses in all, and a target
    y = x̃^(a v) that is a forward input of some consumer. If u ≥ capS, (|Wc| 2·9^cap + V 4·9^capS) e^{-u} ≤ δ and
    u/dv ≤ ε²/(1024 J (1 + R_v)) with |site v| ≤ J, then with probability ≥ 1 − δ every site has
    (1 − ε) D_v ≤ ‖g_v‖² ≤ (1 + R_v + ε) D_v and ⟨y_v, g_v⟩² ≤ (1 − (1 − ε)/(1 + R_v)) ‖y_v‖² ‖g_v‖², for
    g_v = `siteGrad`, D_v = `siteIn`, R_v = `siteRho`. capS counts every use of every consumer (each token and batch
    row), so the width needed grows with them. A norm-free residual stream's skip unrolls into such a sum, with J = depth, so the width needed grows with depth; a norm
    Jacobian on the stream (pre-norm blocks) does not, nor do copies and fold sums, stored batch and position sums, a
    source used twice at one site (`hdist`), tied embeddings and multi-step programs (`GOrdered` fails), or trained
    matrices. -/
theorem transpose_sum_program (hX : Meas X) (Wc : Finset (Fin M)) (m d : Fin M → ℕ)
    (hpF : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d w ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    (cap : ℕ) (hcap : ∀ w ∈ Wc, (uses mat tr w false K).card ≤ cap)
    {V : ℕ} (site : Fin V → Finset (Fin K)) (dv : Fin V → ℕ) (a : Fin V → ℕ)
    (hdv : ∀ v, 0 < dv v ∧ dv v ≤ N)
    (hsW : ∀ v, ∀ k ∈ site v, mat k ∈ Wc ∧ tr k = true ∧ d (mat k) = dv v)
    (hdist : ∀ v, Set.InjOn (fun k : Fin K => mat k) (site v : Set (Fin K)))
    (hG : ∀ v, GOrdered mat tr (consumers mat (site v)) K)
    (hy : ∀ v, ∀ G : Fin N → Fin K → ℝ, (site v).Nonempty →
      ∃ f : Fin K, mat f ∈ consumers mat (site v) ∧ tr f = false ∧ xin X G f = xin X G (a v))
    (capS J : ℕ)
    (hcapS : ∀ v, (∑ w ∈ consumers mat (site v), (uses mat tr w false K).card) ≤ capS ∧
      (∑ w ∈ consumers mat (site v), (uses mat tr w true K).card) ≤ capS)
    (hJ : ∀ v, (site v).card ≤ J) (hJ1 : 1 ≤ J)
    {u ε δ : ℝ} (huS : (capS : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hδ : ((Wc.card : ℝ) * (2 * 9 ^ cap) + V * (4 * 9 ^ capS)) * Real.exp (-u) ≤ δ)
    (hsite : ∀ v, u / dv v ≤ ε ^ 2 / (1024 * J * (1 + siteRho mat m (dv v) (site v)))) :
    matsLaw M N {W | ∃ v, ¬ (
      (1 - ε) * siteIn mat tr X m (site v) W ≤ ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2 ∧
      ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2
        ≤ (1 + siteRho mat m (dv v) (site v) + ε) * siteIn mat tr X m (site v) W ∧
      (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) (a v)) j * siteGrad mat tr X m (dv v) (site v) W j) ^ 2
        ≤ (1 - (1 - ε) / (1 + siteRho mat m (dv v) (site v)))
          * (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) (a v)) j ^ 2)
          * ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2)}
      ≤ ENNReal.ofReal δ := by
  have hu0 : 0 ≤ u := (Nat.cast_nonneg capS).trans huS
  have hCW : ∀ v, ∀ w ∈ consumers mat (site v), w ∈ Wc ∧ d w = dv v := by
    intro v w hw
    obtain ⟨k, hk, rfl⟩ := mem_image.1 hw
    exact ⟨(hsW v k hk).1, (hsW v k hk).2.2⟩
  set Sbad : Set (Fin N → Fin K → ℝ) := ⋃ v, {A | ¬ SiteOK ε (siteRho mat m (dv v) (site v)) (dv v)
    (∑ k ∈ site v, ∑ i, xin X (Fprog mat tr X K A) k i ^ 2) (xin X (Fprog mat tr X K A) (a v))
    (fun j => ∑ k ∈ site v, if (j : ℕ) < dv v then √N * colOf (Fprog mat tr X K A) k j else 0)} with hSbad
  have hSm : MeasurableSet Sbad :=
    MeasurableSet.iUnion fun v => measurableSet_siteBad mat tr X hX (site v) ε _ (dv v) (a v)
  -- the event is an event on the executed answers
  refine le_trans (measure_mono (t := ansR mat tr X K ⁻¹' Sbad) ?_) ?_
  · rintro W ⟨v, hnot⟩
    simp only [Set.mem_preimage, hSbad, Set.mem_iUnion]
    refine ⟨v, fun hOK => hnot ?_⟩
    rw [← (gvarsT_eq_Fprog mat tr X W K).1] at hOK
    exact site_exec mat tr X W (site v) m (hdv v).2 (fun k hk => (hsW v k hk).2.1)
      (fun k hk => hpB (mat k) (hsW v k hk).1 _ k k.isLt rfl (hsW v k hk).2.1) hOK
  rw [← Measure.map_apply (measurable_ansR mat tr X hX K) hSm, ansR_law mat tr X hX K,
    Measure.map_apply (measurable_ansS mat tr X hX K) hSm]
  -- off the consumers' forward events and the two events of every site, every site is in its band
  set bad1 : Fin M → Set (Fin N → Fin K → ℝ) := fun w => {E | GramBad (4 * √(m w * u) + 4 * u)
    (projC (∅ : Finset (Fin 0)) 0 (m w)) (fun i l => E i (enum (uses mat tr w false K) l))}
  set bad3 : Fin V → Set (Fin N → Fin K → ℝ) := fun v => {E | GramBad (4 * √(dv v * u) + 4 * u)
    (projC (usesC mat tr (consumers mat (site v)) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat (site v))) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (dv v))
    (fun i l => E i (enum (usesC mat tr (consumers mat (site v)) true K) l))}
  set bad4 : Fin V → Set (Fin N → Fin K → ℝ) := fun v => {E | GramBad (4 * √(capS * u) + 4 * u)
    (projS (usesC mat tr (consumers mat (site v)) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat (site v))) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t))
    (fun i l => E i (enum (usesC mat tr (consumers mat (site v)) true K) l))}
  have hsub : ansS mat tr X K ⁻¹' Sbad ⊆ (⋃ w ∈ Wc, bad1 w) ∪ ⋃ v, (bad3 v ∪ bad4 v) := by
    intro E hE
    simp only [Set.mem_preimage, hSbad, Set.mem_iUnion, Set.mem_ofPred_eq] at hE
    obtain ⟨v, hnot⟩ := hE
    by_contra hc
    have hc1 : ∀ w ∈ Wc, E ∉ bad1 w := fun w hw hb => hc (Or.inl (Set.mem_iUnion₂.2 ⟨w, hw, hb⟩))
    have hc3 : E ∉ bad3 v := fun hb => hc (Or.inr (Set.mem_iUnion.2 ⟨v, Or.inl hb⟩))
    have hc4 : E ∉ bad4 v := fun hb => hc (Or.inr (Set.mem_iUnion.2 ⟨v, Or.inr hb⟩))
    refine hnot (site_resampled mat tr X (site v) m (hdv v).2 (hdv v).1 (fun k hk => (hsW v k hk).2.1) (hdist v)
      (hG v)
      (fun w hw G t ht hmt htt i hi => hpF w (hCW v w hw).1 G t ht hmt htt i (by
        rw [(hCW v w hw).2]
        exact hi))
      (fun w hw => hpB w (hCW v w hw).1) (hy v) (hJ v) hJ1 ?_ huS hε hε1 (hsite v) E
      (fun w hw => hc1 w (hCW v w hw).1) hc3 hc4)
    rw [card_usesC]
    exact (hcapS v).1
  have h9 : ∀ c r : ℕ, r ≤ c →
      ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) ≤ ENNReal.ofReal (2 * 9 ^ c * Real.exp (-u)) :=
    fun c r hr => ENNReal.ofReal_le_ofReal (by
      gcongr
      norm_num)
  have hb1 : ∀ w ∈ Wc, Limits.weightLaw N K (bad1 w) ≤ ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) := by
    intro w hw
    refine (table_tail (fun _ => projC (∅ : Finset (Fin 0)) 0 (m w)) measurable_const ∅ (fun _ _ _ => rfl)
      (enum (uses mat tr w false K)) (enum_injective _) (fun l => notMem_empty _)
      (fun _ => isProjLe_projC (by simp) (by simp)) hu0).trans (h9 _ _ (hcap w hw))
  have hb3 : ∀ v, Limits.weightLaw N K (bad3 v) ≤ ENNReal.ofReal (2 * 9 ^ capS * Real.exp (-u)) := fun v =>
    (site_tail_perp mat tr X hX (hG v)
      (fun G t ht hm htt i hi => hpF (mat t) (hCW v _ hm).1 G t ht rfl htt i (by
        rw [(hCW v _ hm).2]
        exact hi)) hu0).trans (h9 _ _ (by
          rw [card_usesC]
          exact (hcapS v).2))
  have hb4 : ∀ v, Limits.weightLaw N K (bad4 v) ≤ ENNReal.ofReal (2 * 9 ^ capS * Real.exp (-u)) := fun v =>
    (site_tail_span mat tr X hX (hG v) (by
      rw [card_usesC]
      exact (hcapS v).1) hu0).trans (h9 _ _ (by
        rw [card_usesC]
        exact (hcapS v).2))
  have e1 : Limits.weightLaw N K (⋃ w ∈ Wc, bad1 w)
      ≤ ENNReal.ofReal (Wc.card * (2 * 9 ^ cap * Real.exp (-u))) :=
    (measure_biUnion_finset_le Wc _).trans (by
      calc ∑ w ∈ Wc, Limits.weightLaw N K (bad1 w)
          ≤ ∑ _w ∈ Wc, ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) := sum_le_sum hb1
        _ = ENNReal.ofReal (Wc.card * (2 * 9 ^ cap * Real.exp (-u))) := by
            rw [sum_const, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast])
  have e2 : Limits.weightLaw N K (⋃ v, (bad3 v ∪ bad4 v))
      ≤ ENNReal.ofReal (V * (2 * (2 * 9 ^ capS * Real.exp (-u)))) :=
    (measure_iUnion_fintype_le _ _).trans (by
      calc ∑ v, Limits.weightLaw N K (bad3 v ∪ bad4 v)
          ≤ ∑ _v : Fin V, ENNReal.ofReal (2 * (2 * 9 ^ capS * Real.exp (-u))) := sum_le_sum fun v _ =>
            (measure_union_le _ _).trans (by
              rw [two_mul (2 * 9 ^ capS * Real.exp (-u)), ENNReal.ofReal_add (by positivity) (by positivity)]
              exact add_le_add (hb3 v) (hb4 v))
        _ = ENNReal.ofReal (V * (2 * (2 * 9 ^ capS * Real.exp (-u)))) := by
            rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _),
              ENNReal.ofReal_natCast])
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add e1 e2).trans ?_))
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h0 : 0 ≤ (Wc.card : ℝ) * (2 * 9 ^ cap * Real.exp (-u)) := by positivity
  nlinarith [h0, hδ]

end TensorEngine.TransposeBounds
