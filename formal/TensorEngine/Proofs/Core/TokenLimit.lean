/- Rounded families need not meet an exact monomial inequality at every
   finite build. On every covered ray the leading-size premise suffices
   for the limiting band, for any polynomial number of tokens. -/
import TensorEngine.Proofs.Core.TokenReading

namespace TensorEngine.Core.Cert.Spectral

open Filter Topology TensorEngine.Rules MeasureTheory
noncomputable section

private theorem log_small {d : ℕ → ℕ} {a : ℝ} {k : ℕ} (h : GrowsAs d k a)
    (hk : 0 < (k : ℝ)) (ha : 0 < a) (c : ℝ) :
    Tendsto (fun i : ℕ => errorAt (c * Real.log i / d i)) atTop (𝓝 0) := by
  have ht : Tendsto (fun i : ℕ => Real.log i / (i : ℝ) ^ a) atTop (𝓝 0) :=
    (isLittleO_log_rpow_atTop ha).tendsto_div_nhds_zero.comp tendsto_natCast_atTop_atTop
  have hq : Tendsto (fun i : ℕ => c * Real.log i / d i) atTop (𝓝 0) := by
    have H := (ht.const_mul c).div h hk.ne'
    simp only [mul_zero, zero_div] at H
    refine H.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with i hi
    have hi' : 0 < (i : ℝ) ^ a := Real.rpow_pos_of_pos (by positivity) _
    simp only [Pi.div_apply]
    field_simp
  simpa [errorAt] using (hq.sqrt.const_mul 2).add (hq.const_mul 2)

/-- A polynomial union bound that vanishes even at growing token counts. -/
private theorem polynomial_tail (i Q : ℕ) {b : ℝ} (hi : 0 < (i : ℝ)) (hq : (Q : ℝ) ≤ (i : ℝ)^b) :
    3 * (Q : ℝ) * Real.exp (-((b+1) * Real.log i)) ≤ 3 / i := by
  rw [Real.exp_neg, mul_comm (b+1), ← Real.rpow_def_of_pos hi, Real.rpow_add_one hi.ne']
  have hp := Real.rpow_pos_of_pos hi b
  rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) hi]
  nlinarith [mul_le_mul_of_nonneg_right hq hi.le]

private theorem ratio_eventually {n m : ℕ → ℕ} {u v : ℝ} {a b : ℕ} (hn : GrowsAs n a u)
    (hm : GrowsAs m b v) (ha : 0 < (a : ℝ)) (hb : 0 < (b : ℝ)) (hle : v ≤ u) :
    ∀ᶠ i in atTop, 0 < (n i : ℝ) ∧ 0 < (m i : ℝ) ∧
      (m i : ℝ) / n i ≤ 4 * (b : ℝ) / a := by
  unfold GrowsAs at hn hm
  filter_upwards [hn.eventually (lt_mem_nhds (show (a : ℝ)/2 < a by linarith)),
    hm.eventually (gt_mem_nhds (show (b : ℝ) < 2*b by linarith)),
    hm.eventually (lt_mem_nhds hb), eventually_ge_atTop 1] with i hn hm hp hi
  have hi' : 1 ≤ (i : ℝ) := by exact_mod_cast hi
  have he := Real.rpow_le_rpow_of_exponent_le hi' hle
  have hn' := (lt_div_iff₀ (by positivity : 0 < (i : ℝ)^u)).mp hn
  have hm' := (div_lt_iff₀ (by positivity : 0 < (i : ℝ)^v)).mp hm
  have hpos : 0 < (n i : ℝ) := lt_trans (by positivity) hn'
  refine ⟨hpos, (div_pos_iff_of_pos_right (by positivity : 0 < (i : ℝ)^v)).mp hp, ?_⟩
  rw [div_le_div_iff₀ hpos ha]
  have h1 := mul_le_mul_of_nonneg_right (hm'.le.trans (mul_le_mul_of_nonneg_left he
    (by positivity : 0 ≤ 2*(b:ℝ)))) ha.le
  nlinarith [mul_le_mul_of_nonneg_left hn'.le hb.le]

/-- Every positive ray supported on the checked axes, not just the ray in
    the current solve. At any positive error tolerance we eventually have
    the two-sided comparison (at ε < 1), with bounded aspect, outside an
    event of probability at most 3/i. The threshold is uniform over the
    token inputs, all downstream functions in the model and all Q ≤ i^b. -/
theorem Site.limit {c : Cert} {j : ℕ} {g : GOp} {p : String} {d : Family} {t : Tokens}
    (site : Site c j g p d t) (r : String → ℝ) (hr : ∀ x, 0 ≤ r x) (hpos : ∃ x ∈ t.axes, 0 < r x)
    {n m : ℕ → ℕ} (hi : Realizes t.axes.toFinset r d.cols n) (ho : Realizes t.axes.toFinset r d.rows m)
    {ε b : ℝ} (he : 0 < ε) (hb : 0 ≤ b) :
    ∀ᶠ i in atTop, (m i : ℝ) / n i ≤ 4 * (d.fans.rows : ℝ) / d.fans.cols ∧
      ∀ Q : ℕ, (Q : ℝ) ≤ (i : ℝ)^b →
        ∀ {Θ : Type} [MeasurableSpace Θ] (ν : Measure Θ) [IsProbabilityMeasure ν]
          (h : Fin Q → Θ → Fin (n i) → ℝ) (P : Θ → Token.Model Q (m i)),
          (∀ q, Measurable (h q)) → Token.PullMeasurable P g.tokenOp ((c.ops.map GOp.tokenOp).drop (j+1)) →
          ((Limits.weightLaw (m i) (n i)).prod ν)
            (Token.bad h P g.tokenOp ((c.ops.map GOp.tokenOp).drop (j+1)) ε) ≤ ENNReal.ofReal (3 / i) := by
  obtain ⟨ha, heq⟩ := site.growth.ray hr hpos
  have h1 := site.growth.inp.1
  have h2 := site.growth.out.1
  have hu : Tendsto (fun i : ℕ => (b+1) * Real.log i) atTop atTop :=
    (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop).const_mul_atTop (by linarith)
  filter_upwards [eventually_gt_atTop 0, hu.eventually (eventually_ge_atTop 1),
    ratio_eventually hi.product ho.product h1 h2 heq,
    (log_small hi.product h1 (ha.trans_le heq) (b+1)).eventually (gt_mem_nhds he),
    (log_small ho.product h2 ha (b+1)).eventually (gt_mem_nhds he)] with i hi0 hu hratio hlow hhigh
  refine ⟨hratio.2.2, ?_⟩
  intro Q hQ Θ _ ν _ h P hh hm
  have hw := window_of_ratio hratio.1 hratio.2.1 hu hlow.le hhigh.le
  exact (Token.signal_band ν h P _ _
    (fun o h => site.pointwise o (List.drop_subset_drop_left _ (Nat.le_succ j) h)) hh hm hw).trans
      (ENNReal.ofReal_le_ofReal (polynomial_tail _ _ (by positivity) hQ))

end
end TensorEngine.Core.Cert.Spectral
