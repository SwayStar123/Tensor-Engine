/- Rejection of σ_out and the lexicographic assembly: every exponent vector that agrees with x* before a coordinate of
   `order k` and raises it is not executed-stable, at every depth. σ_out is rejected through the readout's coherent
   output change, transferred from x* by the readout-free trajectory. -/
import TensorEngine.Soundness.RejectBasic
import TensorEngine.Soundness.Stable

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight)

section WP6

variable {k d : ℕ} (S : Setup k d)

namespace Setup

private lemma probe_change_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.change .out) n z = |S.f1 p z - S.f0 p z| := by
  show rms (fun i : Fin 1 => S.out (S.θ1 p z) (S.θ1 p z) i - S.out (S.init p z) (S.init p z) i) = _
  rw [rms_fin_one]
  rfl

/-- The output change: the readout's init times the change of its input, plus its own step times the new input. -/
private lemma f1_sub_f0 (p : Coord k → ℝ) {n : ℕ} (hn : 0 < n) (z : Par k d n → ℝ) :
    S.f1 p z - S.f0 p z = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * (n * S.coh p z) +
      ∑ j, S.step p (S.init p z) (.inr (.inr j)) * S.φ (S.hStep p z (k - 1) j) := by
  have hcoh : (n : ℝ) * S.coh p z =
      ∑ j, z (.inr (.inr j)) * (S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j)) := by
    have : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
    unfold coh
    field_simp
  rw [hcoh, Finset.mul_sum]
  simp only [f1, f0, hStep, hInit, θ1, out_eq, Pi.add_apply]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  show _ = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * (z (.inr (.inr j)) * _) + _
  simp only [init, layer]
  ring

end Setup

/-- σ_out > -1: the readout's coherent output change `c n^(σ_out+1) coh` grows (any μ_out ≤ -1 leaves the
    readout's own step O_P(1); μ_out > -1 is rejected by its action). -/
theorem reject_out_sigma (hS : Hyp S) (hDI : DeepInit k) (hND : NonDeg k) (hCoh : Coherence k)
    {p : Coord k → ℝ} (hpre : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))
    (hp : -1 < p (Fin.last k, .sigma)) : ¬ S.Stable p := by
  intro hst
  by_cases hμ : -1 < p (Fin.last k, .mu)
  · exact reject_out_mu S hS hDI hND hpre hμ hst
  push Not at hμ
  have hk := hS.depth
  obtain ⟨L, hL⟩ := hS.lip
  have hC : ∀ s : ℝ, s ≠ 0 →
      AboveP (law k d) (fun _ z => |(S.withLinLoss s).coh (xstar k) z|) fun _ _ => 1 :=
    fun s hs => hCoh d _ (S.hyp_withLinLoss hS hs)
  have hX : AboveP (law k d) (fun _ z => |S.coh p z|) fun _ _ => 1 := by
    refine aboveP_of_bad (aboveP_min (hC 1 one_ne_zero) (hC (-1) (by norm_num))) ?_
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      ((hND d S hS).2 p fun m hm => hpre m hm .sigma) (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    refine measure_mono fun z hz => ?_
    by_contra hc
    have h := S.coh_readout_free hS hpre hn z hc
    simp only [Set.mem_ofPred_eq] at hz
    rcases Real.sign_apply_eq_of_ne_zero _ hc with hs | hs <;> rw [hs] at h <;> rw [h] at hz
    · exact absurd hz (not_lt.2 (min_le_right _ _))
    · exact absurd hz (not_lt.2 (min_le_left _ _))
  have hR0 : Tight (law k d) fun _ z => rms (S.hInit (xstar k) z (k - 1)) :=
    bigOP_zero_iff.1 (bigOP_hInit S hS _)
  have hR1 := bigOP_zero_iff.1 (bigOP_change S hS hpre (k - 1))
  have hV := (hR0.add hR1).const_mul (mul_nonneg (hS.consts (Fin.last k, .mu)).le L.2)
  have hcongr : ∀ {n : ℕ} (z : Par k d n → ℝ), S.hInit p z (k - 1) = S.hInit (xstar k) z (k - 1) :=
    fun z => S.hInit_congr (k - 1) (fun l hl => hpre l (ne_last_of_le hk hl) .sigma) z
  have he : 0 < p (Fin.last k, .sigma) + 1 := by linarith
  refine not_tight_of_ge (tendsto_mul_rpow (hS.consts (Fin.last k, .sigma)) he) hX hV ?_
    (bigOP_zero_iff.1 (hst (.change .out)))
  filter_upwards [eventually_gt_atTop 0] with n hn z
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [S.probe_change_out, S.f1_sub_f0 p hn z]
  obtain ⟨A, hA⟩ : ∃ A, A = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * (n * S.coh p z) :=
    ⟨_, rfl⟩
  obtain ⟨R, hR⟩ : ∃ R, R = ∑ j, S.step p (S.init p z) (.inr (.inr j)) * S.φ (S.hStep p z (k - 1) j) :=
    ⟨_, rfl⟩
  rw [← hA, ← hR]
  have hAabs : |A| = S.c (Fin.last k, .sigma) * (n : ℝ) ^ (p (Fin.last k, .sigma) + 1) * |S.coh p z| := by
    rw [hA, Real.rpow_add_one hn'.ne', abs_mul, abs_mul, abs_mul,
      abs_of_nonneg (hS.consts (Fin.last k, .sigma)).le, abs_of_nonneg (Real.rpow_nonneg hn'.le _),
      abs_of_nonneg hn'.le]
    ring
  have hμn : (n : ℝ) ^ p (Fin.last k, .mu) * n ≤ 1 := by
    rw [← Real.rpow_add_one hn'.ne']
    exact Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) (by linarith)
  have hc := (hS.consts (Fin.last k, .mu)).le
  have hRle : |R| ≤ S.c (Fin.last k, .mu) * L * (rms (S.hInit (xstar k) z (k - 1)) +
      rms fun i => S.hStep p z (k - 1) i - S.hInit p z (k - 1) i) := by
    have h1 := abs_dot_le (fun j => S.step p (S.init p z) (.inr (.inr j))) (S.φ ∘ S.hStep p z (k - 1))
      (mul_nonneg hc (Real.rpow_nonneg hn'.le _)) (S.step_out_sq hS (S.init p z))
    have h2 := S.rms_phi_le hS hL (S.hStep p z (k - 1))
    have h3 : rms (S.hStep p z (k - 1)) ≤ rms (S.hInit (xstar k) z (k - 1)) +
        rms fun i => S.hStep p z (k - 1) i - S.hInit p z (k - 1) i := by
      rw [← hcongr z]
      refine le_trans (le_of_eq ?_)
        (rms_add_le (S.hInit p z (k - 1)) fun i => S.hStep p z (k - 1) i - S.hInit p z (k - 1) i)
      congr 1
      funext i
      ring
    have hr0 := rms_nonneg (S.φ ∘ S.hStep p z (k - 1))
    calc |R| ≤ S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu) * n * rms (S.φ ∘ S.hStep p z (k - 1)) := by
          rw [hR]
          exact h1
      _ = S.c (Fin.last k, .mu) * ((n : ℝ) ^ p (Fin.last k, .mu) * n) * rms (S.φ ∘ S.hStep p z (k - 1)) := by ring
      _ ≤ S.c (Fin.last k, .mu) * 1 * rms (S.φ ∘ S.hStep p z (k - 1)) := by gcongr
      _ ≤ _ := by
        rw [mul_one, mul_assoc]
        exact mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left h3 L.2)) hc
  have := abs_add_le (A + R) (-R)
  rw [abs_neg, add_neg_cancel_right] at this
  calc _ ≤ S.c (Fin.last k, .sigma) * (n : ℝ) ^ (p (Fin.last k, .sigma) + 1) * |S.coh p z| - |R| :=
        sub_le_sub_left hRle _
    _ = |A| - |R| := by rw [hAabs]
    _ ≤ |A + R| := by linarith

/-- Every layer is the input, a hidden weight or the readout. -/
private lemma layer_cases {l : Fin (k + 1)} : l = 0 ∨ l = Fin.last k ∨ ∃ m : Fin (k - 1), hidL m = l := by
  by_cases h0 : l = 0
  · exact Or.inl h0
  by_cases hl : l = Fin.last k
  · exact Or.inr (Or.inl hl)
  have h1 : 0 < l.val := Nat.pos_of_ne_zero fun h => h0 (Fin.ext h)
  have h2 := Fin.val_lt_last hl
  exact Or.inr (Or.inr ⟨⟨l.val - 1, by omega⟩, Fin.ext (by simp only [hidL]; omega)⟩)

theorem reject (hS : Hyp S) (hF : DeepFacts k) :
    ∀ (j : ℕ) (hj : j < (order k).length), ∀ p ∈ {p | S.Stable p},
      (∀ i ∈ (order k).take j, p i = xstar k i) → p (order k)[j] ≤ xstar k (order k)[j] := by
  obtain ⟨hDI, -, hBD, hND, hCoh, -, -⟩ := hF
  intro j hj p hst hpre
  have hk := hS.depth
  by_contra hlt
  push Not at hlt
  obtain ⟨l, κ, hrk, hlk⟩ : ∃ (l : Fin (k + 1)) (κ : Kind), rank (l, κ) = j ∧ (order k)[j] = (l, κ) := by
    have := rank_getElem hj
    rw [order_getElem hj] at this ⊢
    exact ⟨_, _, this, rfl⟩
  rw [hlk] at hlt
  have hall : ∀ l' : Fin (k + 1), l'.val < l.val → ∀ κ', p (l', κ') = xstar k (l', κ') := fun l' hl' κ' =>
    hpre _ (mem_take_of_rank_lt hj.le (by rcases κ' <;> rcases κ <;> simp [rank] at hrk ⊢ <;> omega))
  have hsig : κ = .mu → p (l, .sigma) = xstar k (l, .sigma) := fun h =>
    hpre _ (mem_take_of_rank_lt hj.le (by subst h; simp [rank] at hrk ⊢; omega))
  rcases layer_cases (l := l) with rfl | rfl | ⟨m, rfl⟩ <;> rcases κ with _ | _
  · exact reject_in_sigma S hS (by rwa [xstar_zero_sigma] at hlt) hst
  · exact reject_in_mu S hS hND hBD (by rw [hsig rfl, xstar_zero_sigma])
      (by rwa [xstar_zero_mu] at hlt) hst
  · exact reject_out_sigma S hS hDI hND hCoh (fun l' h κ' => hall l' (Fin.val_lt_last h) κ')
      (by rwa [xstar_last_sigma hk] at hlt) hst
  · exact reject_out_mu S hS hDI hND (fun l' h κ' => hall l' (Fin.val_lt_last h) κ')
      (by rwa [xstar_last_mu hk] at hlt) hst
  · exact reject_hid_sigma S hS hDI m (fun l' hl' κ' => hall l' (by simp only [hidL]; omega) κ')
      (by rwa [xstar_hid_sigma] at hlt) hst
  · exact reject_hid_mu S hS hDI hND hBD m (fun l' hl' κ' => hall l' (by simp only [hidL]; omega) κ')
      (by rw [hsig rfl, xstar_hid_sigma]) (by rwa [xstar_hid_mu] at hlt) hst

end WP6

end TensorEngine.Soundness
