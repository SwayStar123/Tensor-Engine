import TensorEngine.Proofs.RankFree.LipExchange
import TensorEngine.Proofs.RankFree.LipGaussian
import TensorEngine.Proofs.RankFree.LipMomentNorm
import TensorEngine.Proofs.RankFree.OpNorm

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal NNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma fixed_concentration {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (h : ∀ n > 0, ∀ k < K, ∀ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n,
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
          GenX.colOf (P.fixedRows a (k + 1) n V) k) ≤ B * euclid (W - V)) :
    ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))) := by
  intro k hk r hr
  let hOp : Rate.FastRate (fun n => matsLaw M n (opEvent M n)ᶜ) := by
    simpa only [opEvent, Set.compl_setOf, not_forall] using (fast_op_norm_eight (M := M))
  obtain ⟨N, hN⟩ := eventually_atTop.1
    ((Rate.rateIdeal_invSqRate.null hOp.invSqRate).eventually
      (Iic_mem_nhds (by norm_num : (0 : ℝ≥0∞) < 1 / 2)))
  let C := ((r : ℝ) * B + 2 * B + 2 * Real.pi * B) ^ (2 * r)
  let U := 4 * C + 1
  let T := max ((B * √(N : ℝ)) ^ (2 * r)) ((U + 2 * Real.pi * B + 1) ^ (2 * r))
  let c := 2 / (Real.pi ^ 2 * B ^ 2)
  have hC : 0 < C := by dsimp [C]; positivity
  have hU : 0 < U := by dsimp [U]; positivity
  refine ⟨T, (by dsimp [T]; exact lt_of_lt_of_le (by positivity) (le_max_right _ _)),
    2, by norm_num, c, by dsimp [c]; positivity, fun n hn a ha => ?_⟩
  let Y (W : Draw M n) := GenX.colOf (P.fixedRows a (k + 1) n W) k
  let S := opEvent M n
  let μ := matsLaw M n
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hSm : MeasurableSet S := measurableSet_opEvent M n
  have hY (W : Draw M n) (hW : W ∈ S) : euclid (Y W) ≤ B * √(n : ℝ) :=
    (h n hn k hk a ha W hW W hW).1
  have hLip (W : Draw M n) (hW : W ∈ S) (V : Draw M n) (hV : V ∈ S) :
      euclid (Y W - Y V) ≤ B * euclid (W - V) := (h n hn k hk a ha W hW V hV).2
  by_cases hsmall : n < N
  · have H (W : Draw M n) (hW : W ∈ S) : mom (2 * r) (Y W) ≤ T := by
      have hle : (n : ℝ) ≤ (N : ℝ) := by exact_mod_cast hsmall.le
      have hnorm := (momentNorm_le_euclid hr (Y W)).trans ((hY W hW).trans
        (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hle) hB.le))
      have he : mom (2 * r) (Y W) = momentNorm r (Y W) ^ (2 * r) / n := by rw [momentNorm_pow hr, mom]
      rw [he]
      exact ((div_le_self (pow_nonneg (momentNorm_nonneg r (Y W)) _) hn1).trans
        (pow_le_pow_left₀ (momentNorm_nonneg _ _) hnorm _)).trans (le_max_left _ _)
    have hEmpty : {W | W ∈ S ∧ T < mom (2 * r) (Y W)} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun W hW => (not_lt_of_ge (H W hW.1)) hW.2
    change μ {W | W ∈ S ∧ T < mom (2 * r) (Y W)} ≤ _
    rw [hEmpty, measure_empty]
    exact bot_le
  have hmass : (1 : ℝ≥0∞) / 2 ≤ μ S := by
    have hle := hN n (not_lt.mp hsmall)
    rw [prob_compl_eq_one_sub hSm] at hle
    have hh := ENNReal.toReal_mono (by finiteness : (1 : ℝ≥0∞) / 2 ≠ ∞) hle
    rw [ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top] at hh
    have hr : (1 / 2 : ℝ) ≤ (μ S).toReal := by norm_num at hh ⊢; linarith
    simpa [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 2), ENNReal.ofReal_toReal (measure_ne_top μ S)]
      using ENNReal.ofReal_le_ofReal hr
  let BNN : ℝ≥0 := ⟨B, hB.le⟩
  have hBNN : 0 < BNN := NNReal.coe_pos.1 hB
  have hcoord (i : Fin n) :
      ∃ F : Eucl (Idx M n) → ℝ, LipschitzWith BNN F ∧
        Set.EqOn (fun W => F (WithLp.toLp 2 W)) (fun W => Y W i) S := by
    apply raw_lip_extension hB.le
    intro W hW V hV
    exact (ClipMom.abs_le_vn (Y W - Y V) i).trans (by
      rw [← euclid_eq_vn]
      exact hLip W hW V hV)
  choose F hF hEq₀ using hcoord
  have hEq (i : Fin n) (W : Draw M n) (hW : W ∈ S) :
      F i (WithLp.toLp 2 W) = Y W i := hEq₀ i hW
  have hμ : RawGaussian (Idx M n) = μ := rfl
  have hm (i : Fin n) (p : ℕ) : Measurable (S.indicator fun W => |Y W i| ^ p) := by
    have he : S.indicator (fun W => |Y W i| ^ p) =
        S.indicator (fun W => |F i (WithLp.toLp 2 W)| ^ p) :=
      Set.indicator_congr (fun W hW => by rw [hEq i W hW])
    rw [he]
    exact (((hF i).continuous.measurable.comp (MeasurableEquiv.toLp 2 _).measurable).abs.pow_const _).indicator hSm
  have hi (i : Fin n) (p : ℕ) : Integrable (S.indicator fun W => |Y W i| ^ p) μ := by
    have he : S.indicator (fun W => |Y W i| ^ p) =
        S.indicator (fun W => |F i (WithLp.toLp 2 W)| ^ p) :=
      Set.indicator_congr (fun W hW => by rw [hEq i W hW])
    rw [he]
    rw [← hμ]
    exact (by simpa only [sub_zero] using raw_integrable_abs_pow (hF i) 0 p :
      Integrable (fun W => |F i (WithLp.toLp 2 W)| ^ p) (RawGaussian (Idx M n))).indicator hSm
  have hpow (i : Fin n) : ∫ W, |F i (WithLp.toLp 2 W)| ^ (2 * r) ∂μ ≤ C := by
    let g := S.indicator (fun W => |Y W i| ^ 2)
    have hg : ∫ W, g W ∂μ ≤ B ^ 2 := by
      have hI j : Integrable (S.indicator (fun W => (Y W j) ^ 2)) μ := by
        simpa only [sq_abs] using hi j 2
      simpa only [g, sq_abs] using coordinate_energy_on_op (k := k) P a hn hB.le hY hI i
    have hh := typical_of_integral hmass (hm i 2) (hi i 2)
      (fun W =>
      Set.indicator_nonneg (fun _ _ => by positivity) W) (sq_pos_of_pos hB) hg
    rw [← hμ]
    refine raw_even_moment_of_typical (hF i) hBNN (show 0 ≤ 2 * B by positivity) hh ?_ r hr
    rintro W ⟨hW, hw⟩
    rw [hEq i W hW]
    change g W ≤ 4 * B ^ 2 at hw
    rw [show g W = |Y W i| ^ 2 from Set.indicator_of_mem hW _] at hw
    exact le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (by positivity) (hw.trans_eq (by ring))
  let g (W : Draw M n) := (∑ i, S.indicator (fun V => |Y V i| ^ (2 * r)) W) / n
  have hgm : Measurable g := (Finset.measurable_sum _ (fun i _ => hm i _)).div_const _
  have hgi : Integrable g μ := (integrable_finsetSum _ (fun i _ => hi i _)).div_const _
  have hg0 (W : Draw M n) : 0 ≤ g W :=
    div_nonneg (sum_nonneg fun i _ => Set.indicator_nonneg (fun _ _ => by positivity) W) hn'.le
  have hg (W : Draw M n) (hw : W ∈ S) : g W = mom (2 * r) (Y W) := by
    simp only [g, mom, Set.indicator_of_mem hw]
  have hb : ∫ W, g W ∂μ ≤ C := by
    unfold g
    rw [integral_div, integral_finsetSum _ (fun i _ => hi i _)]
    apply (div_le_iff₀ hn').2
    calc
      _ ≤ ∑ _i : Fin n, C := ?_
      _ = _ := by simp [nsmul_eq_mul, mul_comm]
    apply sum_le_sum
    intro i _
    have he := raw_integrable_abs_pow (hF i) 0 (2 * r)
    simp only [sub_zero, hμ] at he
    refine (integral_mono_of_nonneg (Filter.Eventually.of_forall fun W =>
      Set.indicator_nonneg (fun _ _ => by positivity) W)
      he (Filter.Eventually.of_forall fun W => ?_)).trans (hpow i)
    by_cases hW : W ∈ S
    · simp only [Set.indicator_of_mem hW, hEq i W hW, le_rfl]
    · simpa [Set.indicator_of_notMem hW] using (pow_nonneg (abs_nonneg (F i (WithLp.toLp 2 W))) (2 * r))
  let V : ℝ := (n : ℝ) ^ (((2 * r : ℕ) : ℝ)⁻¹)
  have hV : 0 < V := Real.rpow_pos_of_pos hn' _
  have hV1 : 1 ≤ V := Real.one_le_rpow hn1 (by positivity)
  have hVp : V ^ (2 * r) = n := Real.rpow_inv_natCast_pow hn'.le (by omega)
  let Q (W : Draw M n) := momentNorm r (Y W) / V
  have hQ (W : Draw M n) : Q W ^ (2 * r) = mom (2 * r) (Y W) := by
    dsimp only [Q]
    rw [div_pow, hVp, momentNorm_pow hr, mom]
  have hQL : ∀ W ∈ S, ∀ W' ∈ S, |Q W - Q W'| ≤ (B / V) * euclid (W - W') := by
    intro W hW W' hW'
    dsimp only [Q]
    rw [← sub_div, abs_div, abs_of_pos hV]
    refine (div_le_div_of_nonneg_right ((abs_momentNorm_sub_le hr _ _).trans (hLip W hW W' hW')) hV.le).trans_eq ?_
    ring
  let ANN : ℝ≥0 := ⟨B / V, div_nonneg hB.le hV.le⟩
  have hANN : 0 < ANN := NNReal.coe_pos.1 (div_pos hB hV)
  obtain ⟨Z, hZ, hZQ⟩ := raw_lip_extension (div_nonneg hB.le hV.le) hQL
  have hZQ' (W : Draw M n) (hW : W ∈ S) : Z (WithLp.toLp 2 W) = Q W := hZQ hW
  have hmass4 := typical_of_integral hmass hgm hgi hg0 hC hb
  have htyp (W : Draw M n) (hw : W ∈ {W | W ∈ S ∧ g W ≤ 4 * C}) :
      |Z (WithLp.toLp 2 W)| ≤ U := by
    rw [hZQ' W hw.1, abs_of_nonneg (div_nonneg (momentNorm_nonneg _ _) hV.le)]
    have hm := hw.2
    rw [hg W hw.1, ← hQ] at hm
    refine le_of_pow_le_pow_left₀ (by omega : 2 * r ≠ 0) hU.le (hm.trans ?_)
    have hu1 : 1 ≤ U := by dsimp [U]; linarith
    exact (show 4 * C ≤ U by dsimp [U]; linarith).trans
      (by simpa only [pow_one] using pow_le_pow_right₀ hu1 (show 1 ≤ 2 * r by omega))
  have hmean := raw_mean_le_of_typical hZ hANN hmass4 htyp
  let m := ∫ x, Z x ∂stdGaussian (Eucl (Idx M n))
  have hmean' : m ≤ U + 2 * Real.pi * B := by
    refine (le_abs_self m).trans (hmean.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ (by positivity)) _))
    exact div_le_self hB.le hV1
  have htail := raw_gaussian_tail hZ hANN (show (0 : ℝ) ≤ 1 by norm_num)
  have hV2 : V ^ 2 = (n : ℝ) ^ (1 / (r : ℝ)) := by
    dsimp [V]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn'.le]
    congr 1
    push_cast
    field_simp
  have hrate : -(2 * (1 : ℝ) ^ 2 / (Real.pi ^ 2 * (ANN : ℝ) ^ 2)) =
      -c * (n : ℝ) ^ (1 / (r : ℝ)) := by
    rw [← hV2]
    change -(2 * (1 : ℝ) ^ 2 / (Real.pi ^ 2 * (B / V) ^ 2)) =
      -(2 / (Real.pi ^ 2 * B ^ 2)) * V ^ 2
    field_simp [hB.ne', hV.ne', Real.pi_ne_zero]
  rw [hrate] at htail
  refine (measure_mono ?_).trans htail
  rintro W ⟨hW, hw⟩
  change 1 ≤ |Z (WithLp.toLp 2 W) - m|
  rw [hZQ' W hW]
  have hc : U + 2 * Real.pi * B + 1 < Q W := lt_of_pow_lt_pow_left₀ (2 * r)
    (div_nonneg (momentNorm_nonneg _ _) hV.le) (by rw [hQ]; exact (le_max_right _ _).trans_lt hw)
  exact (show 1 ≤ Q W - m by linarith only [hc, hmean']).trans (le_abs_self _)

end TensorEngine.Programs.RankFree
