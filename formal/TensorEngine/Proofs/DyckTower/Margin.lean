import TensorEngine.Proofs.DyckTower.Path

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

private lemma logStep {r : ℝ} (hr : 1 < r) (j : ℕ) :
    ∀ᶠ n : ℕ in atTop, ∀ E : List ℕ, E.length = j+1 → E.getLastD 0 = n →
      ∀ p : ℝ, 0 < p → p ≤ exp (-(r * log^[j+1] (n:ℝ))) → rare 0 E p := by
  have ht := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hg := tendsto_exp_atTop.comp (ht.const_mul_atTop (sub_pos.mpr hr))
  induction j with
  | zero =>
    filter_upwards [hg.eventually (eventually_ge_atTop 2), eventually_gt_atTop 0] with n he hn
    intro E hE hn' p _ hp
    obtain ⟨a,rfl⟩ := List.length_eq_one_iff.mp hE
    change a = n at hn'
    subst a
    change 2 ≤ exp ((r-1) * log n) at he
    rw [rare, le_div_iff₀ (by norm_num : (0:ℝ) < 2)]
    calc
      _ ≤ n * exp (-(r * log n)) * exp ((r-1) * log n) := by
          change p ≤ exp (-(r * log n)) at hp
          gcongr
      _ = 1 := by
        rw [mul_assoc, ← exp_add, show -(r * log n) + (r-1) * log n = -log n by ring,
          exp_neg, exp_log (by positivity), mul_inv_cancel₀ (by positivity)]
  | succ j ih =>
    have ht' := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
    have hg' := tendsto_exp_atTop.comp (ht'.const_mul_atTop (sub_pos.mpr hr))
    filter_upwards [ih ht' hg', hg.eventually (eventually_ge_atTop (2*r*exp 2)),
      ht'.eventually (eventually_gt_atTop 0)] with n ih' he hn
    intro E hE hn' p h₀ hp
    match E with
    | [] => simp at hE
    | [_] => simp at hE
    | a :: m :: ns =>
      rw [rare]
      refine ih' (m :: ns) (Nat.succ.inj hE) hn' _ (exp_pos _) ?_
      let y := log^[j+1] (n:ℝ)
      change 0 < y at hn
      change 2*r*exp 2 ≤ exp ((r-1) * log^[j+1+1] (n:ℝ)) at he
      rw [Function.iterate_succ_apply'] at he hp
      have hc : cap 0 a p = exp 2 * p := by simp [cap, (mul_pos (exp_pos 2) h₀).le]
      rw [tailP, hc, exp_le_exp, neg_div, neg_le_neg_iff, le_div_iff₀ (by positivity)]
      change r * y * (2 * (exp 2 * p)) ≤ 1
      calc
        _ = (2*r*exp 2) * y * p := by ring
        _ ≤ exp ((r-1)*log y) * y * exp (-(r*log y)) :=
          mul_le_mul (mul_le_mul_of_nonneg_right he hn.le) hp h₀.le (by positivity)
        _ = 1 := by
          rw [mul_right_comm, ← exp_add, show (r-1)*log y + -(r*log y) = -log y by ring,
            exp_neg, exp_log hn, inv_mul_cancel₀ hn.ne']

/-- The window margin absorbs both the two-unit loss and the pivot slack. -/
lemma logMargin {δ : ℝ} (hδ : 0 < δ) (j : ℕ) :
    ∃ r : ℝ, 1 < r ∧ ∀ᶠ n : ℕ in atTop, ∀ E : List ℕ, E.length = j+1 → E.getLastD 0 = n →
      ∀ M q : ℝ, 0 ≤ M → 1 ≤ q → 2*q*(1+δ)*log^[j+1] (n:ℝ) ≤ M^2 →
      2 < M ∧ rare 0 E (exp (-(M-2)^2 / (2*(q*r)))) := by
  obtain ⟨r,h₀,hr,hδ'⟩ := exists_pow_btwn (n := 4) (by decide)
    (show (1:ℝ) < 1+δ by linarith) (by positivity)
  have hr' : 1 < r := lt_of_not_ge fun h => hr.not_ge (pow_le_one₀ h₀.le h)
  refine ⟨r, hr', ?_⟩
  have ht := (tendsto_log_atTop.iterate (j+1)).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hs : 0 < r-1 := by linarith
  filter_upwards [logStep hr' j, ht.eventually (eventually_gt_atTop ((2*r/(r-1))^2))]
    with n h hn
  intro E hE hn' M q hm hq hw
  let y := log^[j+1] (n:ℝ)
  change (2*r/(r-1))^2 < y at hn
  change 2*q*(1+δ)*y ≤ M^2 at hw
  have hy : 0 < y := lt_of_le_of_lt (sq_nonneg _) hn
  have hq' : 0 < q := by linarith
  have hM : 2*r/(r-1) < M := by
    have := hn.trans_le ((le_mul_of_one_le_left hy.le
      (by nlinarith : 1 ≤ 2*q*(1+δ))).trans hw)
    nlinarith [show 0 < 2*r/(r-1) by positivity]
  rw [div_lt_iff₀ hs] at hM
  have h₂ : 2 < M := by nlinarith
  refine ⟨h₂,h E hE hn' _ (exp_pos _) ?_⟩
  rw [exp_le_exp, neg_div, neg_le_neg_iff, le_div_iff₀ (by positivity)]
  apply le_of_mul_le_mul_left _ (sq_pos_of_pos h₀)
  calc
    _ = 2*q*r^4*y := by
      unfold y
      ring
    _ ≤ 2*q*(1+δ)*y := by gcongr
    _ ≤ M^2 := hw
    _ ≤ _ := by
      rw [← mul_pow]
      gcongr
      linarith

end TensorEngine.BorelFeedback.VarDim.Tower
