/- Layer averages at random parameters, with a possible random function close to its limit in weighted sup norm. -/
import TensorEngine.Soundness.LawK
import TensorEngine.Soundness.RatesRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.GenX.NonSmooth

section RowsLln

variable {k d : ℕ} {q r : ℕ}

/-- The row average of an L² function on layer u + 1's rows. -/
lemma cvP_rowAvgUp (u : Fin (k - 1)) {g : (Fin 3 → ℝ) → ℝ} (hg : MemLp g 2 (stdPi 3)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, g (Q.2 u i)) / n) (∫ x, g x ∂(stdPi 3)) :=
  (CvP.pi_mean _ hg).transport (μ' := rowsLaw k d) (f := fun _ Q => Q.2 u) (fun _ => by fun_prop) fun n => by
    have e : (fun Q : RowsK k d n => Q.2 u) = (fun f : Fin (k - 1) → Fin n → Fin 3 → ℝ => f u) ∘ Prod.snd := rfl
    rw [rowsLaw, e, ← Measure.map_map (measurable_pi_apply u) measurable_snd, Measure.map_snd_prod, measure_univ,
      one_smul]
    exact (measurePreserving_eval (fun _ : Fin (k - 1) => Limits.weightLaw n 3) u).map_eq

/-- The row average of an L² function on layer 0's rows. -/
lemma cvP_rowAvgBot {g : (Fin (d + 1) → ℝ) → ℝ} (hg : MemLp g 2 (stdPi (d + 1))) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, g (Q.1 j)) / n) (∫ x, g x ∂(stdPi (d + 1))) :=
  (CvP.pi_mean _ hg).transport (μ' := rowsLaw k d) (f := fun _ Q => Q.1) (fun _ => measurable_fst) fun n => by
    rw [rowsLaw, Measure.map_fst_prod, measure_univ, one_smul, Programs.weightLaw_eq_pi]

/-- Layer u + 1's row average at random parameters, no random function. -/
theorem cvP_upAvg0 (u : Fin (k - 1)) {Ψ : (Fin r → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocReg Ψ θs)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (Q.2 u i)) / n) (∫ x, Ψ θs x ∂(stdPi 3)) :=
  lln_param_reg_of_rows (μ := rowsLaw k d) hΨ (fun _ Q => Q.2 u) (fun hg => cvP_rowAvgUp u hg)
    θ fun _ hδ => tendsto_norm_of_cvP (θ := θ) (θs := θs) hθ hδ

/-- Layer 0's row average at random parameters. -/
theorem cvP_botAvg {Ψ : (Fin r → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocReg Ψ θs)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, Ψ (θ n Q) (Q.1 j)) / n) (∫ x, Ψ θs x ∂(stdPi (d + 1))) :=
  lln_param_reg_of_rows (μ := rowsLaw k d) hΨ (fun _ Q => Q.1) (fun hg => cvP_rowAvgBot hg)
    θ fun _ hδ => tendsto_norm_of_cvP (θ := θ) (θs := θs) hθ hδ

/-- Random functions need a Lipschitz bound only near their limit. -/
theorem cvP_upAvgLoc (u : Fin (k - 1)) {Ψ : (Fin r → ℝ) → (ℝ → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin r → ℝ} {Fl : ℝ → ℝ}
    (hΨ : LocReg (fun θ x => Ψ θ Fl x) θs) {K₂ : (Fin 3 → ℝ) → ℝ} (hK₂ : MemLp K₂ 2 (stdPi 3))
    (hlipF : ∀ θ f x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → δ ≤ 1 → (∀ t, |f t - Fl t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ Fl x| ≤ δ * K₂ x)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} {F : ∀ n, RowsK k d n → ℝ → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) (hF : SupCvP (rowsLaw k d) F Fl) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (F n Q) (Q.2 u i)) / n) (∫ x, Ψ θs Fl x ∂(stdPi 3)) := by
  -- Truncate the weighted distance above the local radius, so it is finite even for unbounded errors.
  let ρ (a : Fin r → ℝ) (f : ℝ → ℝ) := max ‖a - θs‖ (⨆ t, min (|f t - Fl t| / (1 + |t|)) 2)
  have hρ (a f) : 0 ≤ ρ a f := (norm_nonneg _).trans (le_max_left _ _)
  have near {a f δ} (h : ρ a f ≤ δ) (hδ : δ ≤ 1) (t : ℝ) : |f t - Fl t| ≤ δ * (1 + |t|) := by
    have ht := (le_ciSup (f := fun s => min (|f s - Fl s| / (1 + |s|)) 2)
      (⟨2, Set.forall_mem_range.mpr fun _ => min_le_right _ _⟩) t).trans (max_le_iff.mp h).2
    exact (div_le_iff₀ (by positivity)).mp ((min_le_iff.mp ht).resolve_right (by linarith))
  let test (b : ℝ) (z : (Fin r → ℝ) × (ℝ → ℝ) × (Fin 3 → ℝ)) :=
    Ψ z.1 (if ρ z.1 z.2.1 ≤ ‖b‖ then z.2.1 else Fl) z.2.2
  have base (a f x) : test 0 (a, f, x) = Ψ a Fl x := by
    simp only [test, norm_zero]
    exact congrArg (fun g => Ψ a g x) (ite_eq_right_iff.mpr fun h => funext fun t =>
      sub_eq_zero.mp (abs_nonpos_iff.mp (by simpa using near h zero_le_one t)))
  let b := ∫ x, |K₂ x| ∂stdPi 3
  have hd : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1) * b) atTop (𝓝 0) := by
    simpa using tendsto_one_div_add_atTop_nhds_zero_nat.mul_const b
  refine CvP.congr ?_ (Rate.lln_envelope Rate.rateIdeal_probRate (μ := rowsLaw k d)
    (F := test) (θ₀ := 0) (D := fun j z => 1 / ((j : ℝ) + 1) * |K₂ z.2.2|) ?_ hd
    (fun n Q i => (θ n Q, F n Q, Q.2 u i)) (fun n Q => ρ (θ n Q) (F n Q)) ?_ ?_ ?_)
  · exact fun n Q => by simp [test, Real.norm_eq_abs, abs_of_nonneg (hρ _ _)]
  · rintro j t ⟨a, f, x⟩ ht
    rw [sub_zero] at ht
    rw [base]
    dsimp only [test]
    split_ifs with h
    · refine (hlipF _ _ _ _ ((max_le_iff.mp (h.trans ht)).1.trans (inv_succ_le_one j))
        (by positivity) (inv_succ_le_one j) (near (h.trans ht) (inv_succ_le_one j))).trans ?_
      exact mul_le_mul_of_nonneg_left (le_abs_self _) (by positivity)
    · rw [sub_self, abs_zero]
      positivity
  · simp only [base]
    exact cvP_upAvg0 u (Ψ := fun a x => Ψ a Fl x) (θ := θ) hΨ hθ
  · intro j
    rw [← integral_const_mul]
    exact cvP_rowAvgUp (d := d) u (g := fun x => 1 / ((j : ℝ) + 1) * |K₂ x|) (hK₂.abs.const_mul _)
  · intro δ hδ
    refine Rate.rateIdeal_probRate.mono (fun n => (measure_mono ?_).trans (measure_union_le _ _))
      (Rate.rateIdeal_probRate.add (tendsto_norm_of_cvP hθ (half_pos hδ)) (hF _ (half_pos hδ)))
    intro Q hQ
    simp only [Set.mem_ofPred_eq, Set.mem_union, sub_zero, Real.norm_eq_abs, abs_of_nonneg (hρ _ _)] at hQ ⊢
    by_contra! h
    exact (not_lt.mpr hQ) (lt_of_le_of_lt (max_le h.1.le (ciSup_le fun t =>
      (min_le_left _ _).trans ((div_le_iff₀ (by positivity)).mpr (h.2 t)))) (half_lt_self hδ))

end RowsLln

end TensorEngine.Soundness
