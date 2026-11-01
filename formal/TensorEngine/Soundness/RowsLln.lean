/- Row LLNs on one layer's factor of `rowsLaw`: the iid-rows laws of `RatesRows` / `RatesJoint` read on one coordinate
   block of the rows, with random parameters and a random function (`cvP_upAvgLoc`: its Lipschitz hypothesis is only
   asked near the limit function, which polynomial test functions need). -/
import TensorEngine.Soundness.LawK
import TensorEngine.Soundness.RatesJoint

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (lln_memLp)

section RowsLln

variable {k d : ℕ} {q r : ℕ}

/-- The row average of an L² function on layer u + 1's rows. -/
lemma cvP_rowAvgUp (u : Fin (k - 1)) {g : (Fin 3 → ℝ) → ℝ} (hg : MemLp g 2 (stdPi 3)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, g (Q.2 u i)) / n) (∫ x, g x ∂(stdPi 3)) :=
  (lln_memLp hg).transport (μ' := rowsLaw k d) (f := fun _ Q => Q.2 u) (fun _ => by fun_prop) fun n => by
    have e : (fun Q : RowsK k d n => Q.2 u) = (fun f : Fin (k - 1) → Fin n → Fin 3 → ℝ => f u) ∘ Prod.snd := rfl
    rw [rowsLaw, e, ← Measure.map_map (measurable_pi_apply u) measurable_snd, Measure.map_snd_prod, measure_univ,
      one_smul]
    exact (measurePreserving_eval (fun _ : Fin (k - 1) => Limits.weightLaw n 3) u).map_eq

/-- The row average of an L² function on layer 0's rows. -/
lemma cvP_rowAvgBot {g : (Fin (d + 1) → ℝ) → ℝ} (hg : MemLp g 2 (stdPi (d + 1))) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, g (Q.1 j)) / n) (∫ x, g x ∂(stdPi (d + 1))) :=
  (lln_memLp hg).transport (μ' := rowsLaw k d) (f := fun _ Q => Q.1) (fun _ => measurable_fst) fun n => by
    rw [rowsLaw, Measure.map_fst_prod, measure_univ, one_smul]

/-- A random function may be replaced by its limit inside a row average, `Ψ θ f x` being Lipschitz in `f` near `Fl`
    (for the weighted sup norm, closeness at most one). -/
private lemma avg_sub_randFunLoc {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X : Type*}
    (Ψ : (Fin r → ℝ) → (ℝ → ℝ) → X → ℝ) (θs : Fin r → ℝ) (Fl : ℝ → ℝ) (K : X → ℝ)
    (hlip : ∀ θ f x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → δ ≤ 1 → (∀ t, |f t - Fl t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ Fl x| ≤ δ * K x)
    (s : ∀ n, Ω n → Fin n → X) {θ : ∀ n, Ω n → Fin r → ℝ} {F : ∀ n, Ω n → ℝ → ℝ} {b : ℝ}
    (hB : CvP μ (fun n ω => (∑ i, K (s n ω i)) / n) b) (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c))
    (hF : SupCvP μ F Fl) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n) 0 := by
  intro ε hε
  set δ : ℝ := min 1 (ε / (2 * (|b| + 1))) with hδ
  have hδ0 : 0 < δ := lt_min one_pos (div_pos hε (by positivity))
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have hδb : δ * (|b| + 1) ≤ ε / 2 := by
    have h1 : δ ≤ ε / (2 * (|b| + 1)) := min_le_right _ _
    calc δ * (|b| + 1) ≤ ε / (2 * (|b| + 1)) * (|b| + 1) := by gcongr
      _ = ε / 2 := by field_simp
  have hsub : ∀ n, {ω : Ω n | ε ≤ |(∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n - 0|}
      ⊆ ({ω | ∃ t, δ * (1 + |t|) < |F n ω t - Fl t|} ∪ {ω | 1 ≤ ‖θ n ω - θs‖})
        ∪ {ω | 1 ≤ |(∑ i, K (s n ω i)) / n - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, not_exists, not_lt] at hc hω
    obtain ⟨⟨hF', hθ'⟩, hB'⟩ := hc
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (s n ω i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hdiff : |(∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n|
        ≤ δ * ((∑ i, K (s n ω i)) / n) := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun i _ => hlip _ _ _ _ hθ'.le hδ0.le hδ1 hF')) hn
    have h1 : δ * ((∑ i, K (s n ω i)) / n) ≤ δ * (|b| + 1) := mul_le_mul_of_nonneg_left hBle hδ0.le
    rw [sub_zero] at hω
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using ((hF δ hδ0).add (tendsto_norm_of_cvP hθ one_pos)).add (hB 1 one_pos))
    (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)))

/-- `lln_param_randFun` with the function Lipschitz hypothesis only near the limit function. -/
private lemma lln_param_randFunLoc {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : Type*} (Ψ : (Fin r → ℝ) → (ℝ → ℝ) → X → ℝ) (θs : Fin r → ℝ) (Fl : ℝ → ℝ) (K₁ K₂ : X → ℝ)
    (hlipθ : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ Fl x - Ψ θs Fl x| ≤ ‖θ - θs‖ * K₁ x)
    (hlipF : ∀ θ f x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → δ ≤ 1 → (∀ t, |f t - Fl t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ Fl x| ≤ δ * K₂ x)
    (s : ∀ n, Ω n → Fin n → X) {θ : ∀ n, Ω n → Fin r → ℝ} {F : ∀ n, Ω n → ℝ → ℝ} {a b₁ b₂ : ℝ}
    (hA : CvP μ (fun n ω => (∑ i, Ψ θs Fl (s n ω i)) / n) a)
    (hB₁ : CvP μ (fun n ω => (∑ i, K₁ (s n ω i)) / n) b₁)
    (hB₂ : CvP μ (fun n ω => (∑ i, K₂ (s n ω i)) / n) b₂)
    (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) (hF : SupCvP μ F Fl) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n) a := by
  have h1 := lln_param_of_cvP (μ := μ) (fun θ x => Ψ θ Fl x) θs K₁ hlipθ s hA hB₁ hθ
  have h2 := avg_sub_randFunLoc Ψ θs Fl K₂ hlipF s hB₂ hθ hF
  refine CvP.congr_lim (add_zero a) (CvP.congr (fun n ω => ?_) (h1.add h2))
  ring

/-- `lln_randFun_snd` on layer u + 1's rows, with the function Lipschitz hypothesis only near `Fl`. -/
theorem cvP_upAvgLoc (u : Fin (k - 1)) {Ψ : (Fin r → ℝ) → (ℝ → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin r → ℝ} {Fl : ℝ → ℝ}
    (hΨ : LocPolyF r (fun θ x => Ψ θ Fl x) θs) {K₂ : (Fin 3 → ℝ) → ℝ} (hK₂ : MemLp K₂ 2 (stdPi 3))
    (hlipF : ∀ θ f x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → δ ≤ 1 → (∀ t, |f t - Fl t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ Fl x| ≤ δ * K₂ x)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} {F : ∀ n, RowsK k d n → ℝ → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) (hF : SupCvP (rowsLaw k d) F Fl) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (F n Q) (Q.2 u i)) / n) (∫ x, Ψ θs Fl x ∂(stdPi 3)) := by
  obtain ⟨hΨ', K₁, hK₁, hlipθ⟩ := hΨ.lip
  exact lln_param_randFunLoc (μ := rowsLaw k d) Ψ θs Fl K₁ K₂ hlipθ hlipF (fun _ Q i => Q.2 u i)
    (a := ∫ x, Ψ θs Fl x ∂(stdPi 3)) (b₁ := ∫ x, K₁ x ∂(stdPi 3)) (b₂ := ∫ x, K₂ x ∂(stdPi 3))
    (cvP_rowAvgUp u hΨ') (cvP_rowAvgUp u hK₁) (cvP_rowAvgUp u hK₂) hθ hF

/-- `lln_randFun_snd` on layer u + 1's rows. -/
theorem cvP_upAvg (u : Fin (k - 1)) {Ψ : (Fin r → ℝ) → (ℝ → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin r → ℝ} {Fl : ℝ → ℝ}
    (hΨ : LocPolyF r (fun θ x => Ψ θ Fl x) θs) {K₂ : (Fin 3 → ℝ) → ℝ} (hK₂ : MemLp K₂ 2 (stdPi 3))
    (hlipF : ∀ θ f g x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K₂ x)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} {F : ∀ n, RowsK k d n → ℝ → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) (hF : SupCvP (rowsLaw k d) F Fl) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (F n Q) (Q.2 u i)) / n) (∫ x, Ψ θs Fl x ∂(stdPi 3)) :=
  cvP_upAvgLoc u hΨ hK₂ (fun θ f x δ h0 h1 _ hf => hlipF θ f Fl x δ h0 h1 hf) hθ hF

/-- Layer u + 1's row average at random parameters, no random function. -/
theorem cvP_upAvg0 (u : Fin (k - 1)) {Ψ : (Fin r → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocPolyF r Ψ θs)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (Q.2 u i)) / n) (∫ x, Ψ θs x ∂(stdPi 3)) := by
  obtain ⟨hΨ', K, hK, hlip⟩ := hΨ.lip
  exact lln_param_of_cvP (μ := rowsLaw k d) Ψ θs K hlip (fun _ Q i => Q.2 u i) (cvP_rowAvgUp u hΨ')
    (cvP_rowAvgUp u hK) hθ

/-- `lln_locPolyF_fst` on layer 0's rows. -/
theorem cvP_botAvg {Ψ : (Fin r → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocPolyF r Ψ θs)
    {θ : ∀ n, RowsK k d n → Fin r → ℝ} (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, Ψ (θ n Q) (Q.1 j)) / n) (∫ x, Ψ θs x ∂(stdPi (d + 1))) := by
  obtain ⟨hΨ', K, hK, hlip⟩ := hΨ.lip
  exact lln_param_of_cvP (μ := rowsLaw k d) Ψ θs K hlip (fun _ Q j => Q.1 j) (cvP_rowAvgBot hΨ')
    (cvP_rowAvgBot hK) hθ

end RowsLln

end TensorEngine.Soundness
