/- Moments of tensors over the draw: mean squares as averages of entry moments, centred and independent entries,
   Cauchy–Schwarz in expectation, and law facts at a larger exponent. -/
import TensorEngine.AbsInt.Law

namespace TensorEngine.AbsInt

open MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A sum over `range d` is `d` times its mean. -/
theorem mul_sum_div (d : ℕ) (f : ℕ → ℝ) : (d : ℝ) *
    ((∑ j ∈ Finset.range d, f j) / d) = ∑ j ∈ Finset.range d, f j := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp
  · exact mul_div_cancel₀ _ (by positivity)

/-- Row-major reindexing of `range (m n)`. -/
theorem sum_range_mul (m n : ℕ) (f : ℕ → ℝ) :
    ∑ j ∈ Finset.range (m * n), f j = ∑ i ∈ Finset.range m, ∑ l ∈ Finset.range n, f (i * n + l) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]

/-- A sum over the entries, member by member through `ix : G × n ≃ d`. -/
theorem sum_member {G n d : ℕ} (ix : Fin G × Fin n ≃ Fin d) (f : Fin d → ℝ) :
    ∑ g : Fin G, ∑ l : Fin n, f (ix (g, l)) = ∑ j, f j := by
  rw [← Fintype.sum_prod_type' (f := fun g l => f (ix (g, l))), Equiv.sum_comp ix f]

/-- A Gaussian mixture is centred. -/
theorem integral_gaussMix_eq_zero {μ : Measure Ω} {X : Ω → ℝ} {ρ : Measure NNReal}
    (h : HasLaw X (gaussMix ρ) μ) :
    ∫ ω, X ω ∂μ = 0 := by
  have hn := hasLaw_gaussMix_const_mul h (-1)
  have hρ : (ρ.map fun v => ((-1 : ℝ) ^ 2).toNNReal * v) = ρ := by simp
  rw [hρ] at hn
  have e1 := h.integral_eq
  have e2 := hn.integral_eq
  simp only [neg_one_mul, integral_neg] at e2
  linarith

/-- Independent entries one of them centred are orthogonal. -/
theorem integral_mul_eq_zero_of_indep {μ : Measure Ω} {X Y : Ω → ℝ} (h : IndepFun X Y μ)
    (hX : AEStronglyMeasurable X μ) (hY : AEStronglyMeasurable Y μ)
        (h0 : ∫ ω, X ω ∂μ = 0 ∨ ∫ ω, Y ω ∂μ = 0) :
    ∫ ω, X ω * Y ω ∂μ = 0 := by
  rw [h.integral_fun_mul_eq_mul_integral hX hY]
  rcases h0 with h0 | h0 <;> simp [h0]

/-- The expected mean square is the average of the entries' second moments. -/
theorem ms_integral {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ}
    (h : ∀ j < d, Integrable (fun ω => v ω j ^ 2) μ) :
    Integrable (fun ω => ms d (v ω)) μ ∧
        ∫ ω, ms d (v ω) ∂μ = (∑ j ∈ Finset.range d, ∫ ω, v ω j ^ 2 ∂μ) / d := by
  have hint : ∀ j ∈ Finset.range d, Integrable (fun ω => v ω j ^ 2) μ := fun j hj => h j (Finset.mem_range.mp hj)
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  simp only [ms]
  rw [integral_div, integral_finsetSum _ hint]

omit [MeasurableSpace Ω] in
/-- An entry of a vector measurable for `m` is measurable for `m`. -/
theorem measurable_entry {m : MeasurableSpace Ω} {d : ℕ} {v : Ω → ℕ → ℝ}
    (h : Measurable[m] fun ω (j : Fin d) => v ω j) {j : ℕ} (hj : j < d) : Measurable[m] fun ω => v ω j :=
  (measurable_pi_apply (⟨j, hj⟩ : Fin d)).comp h

omit [MeasurableSpace Ω] in
/-- A measurable map applied entrywise to a vector measurable for `m` is measurable for `m`. -/
theorem measurable_comp_vec {m : MeasurableSpace Ω} {φ : ℝ → ℝ} (hφ : Measurable φ) {d : ℕ}
    {x : Ω → ℕ → ℝ}
    (hm : Measurable[m] fun ω (j : Fin d) => x ω j) : Measurable[m] fun ω (j : Fin d) => φ (x ω j) :=
  measurable_pi_iff.mpr fun j => hφ.comp ((measurable_pi_apply j).comp hm)

/-- Tensors of disjoint sources are independent (`Sources`). -/
theorem indepFun_of_disjoint {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (hS : Sources S μ) {N : ℝ}
    {Da Db : List String} (hD : ∀ l ∈ Da, l ∉ Db) {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ]
        {f : Ω → β}
    {g : Ω → γ} (hf : Measurable[⨆ l ∈ Da, S l N] f)
        (hg : Measurable[⨆ l ∈ Db, S l N] g) : IndepFun f g μ := by
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le ((hS N).2 {l | l ∈ Da} {l | l ∈ Db} (Set.disjoint_left.mpr hD)) hf.comap_le hg.comap_le

/-- A function of source `p` and one of the sources `D ∌ p` are independent (`indepFun_of_disjoint`, `[p]`). -/
theorem indepFun_of_sources {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (hS : Sources S μ) {N : ℝ}
    {p : String} {D : List String} (hp : p ∉ D) {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ]
        {f : Ω → β}
    {g : Ω → γ} (hf : Measurable[S p N] f) (hg : Measurable[⨆ l ∈ D, S l N] g) : IndepFun f g μ :=
  indepFun_of_disjoint hS (Da := [p]) (by simpa using hp)
    (hf.mono (le_iSup₂ (f := fun l (_ : l ∈ [p]) => S l N) p (List.mem_singleton_self p)) le_rfl) hg

/-- `ms` is the executed `Ops.meanSquare` of the first `d` entries. -/
theorem ms_eq_meanSquare (d : ℕ) (v : ℕ → ℝ) : ms d v = Ops.meanSquare d (fun i : Fin d => v i) := by
  rw [Ops.meanSquare_eq, ms, Finset.sum_range]

/-- An entry of a certified tensor (with the certificate's integrable mean square, measurable entries) is in L². -/
theorem memLp_entry {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (hms : Integrable (fun ω => ms d (v ω)) μ)
    (hm : Measurable fun ω (j : Fin d) => v ω j) {j : ℕ} (hj : j < d) : MemLp (fun ω => v ω j) 2 μ :=
  memLp_of_ms hms hj (measurable_entry hm hj).aestronglyMeasurable

/-- A Gaussian-mixture law fact centres the entries beyond its threshold. -/
theorem centred_of_gmix {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e N0 T : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hT : L.gmix = some T) {N : ℝ} (hN : 1 ≤ N) (hN0 : N0 ≤ N) :
    ∀ j < d N, ∫ ω, v N ω j ∂μ = 0 := by
  obtain ⟨ρ, hρ⟩ := h.2.1 T hT N hN hN0
  exact fun j hj => integral_gaussMix_eq_zero (hρ j hj).1

/-- The sum of a list of integrable functions: integrable, of the sum of their integrals. -/
theorem integral_list_sum {α : Type*} {μ : Measure Ω} (l : List α) (f : α → Ω → ℝ)
    (h : ∀ a ∈ l, Integrable (f a) μ) : Integrable (fun ω => (l.map fun a => f a ω).sum) μ ∧
      ∫ ω, (l.map fun a => f a ω).sum ∂μ = (l.map fun a => ∫ ω, f a ω ∂μ).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨i, e⟩ := ih fun b hb => h b (List.mem_cons_of_mem _ hb)
    have ha := h a List.mem_cons_self
    simp only [List.map_cons, List.sum_cons]
    exact ⟨ha.add i, by rw [integral_add ha i, e]⟩

/-- Law facts at an exponent value hold at any larger one. -/
theorem lawHolds_raise {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e e' N0 : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hle : e ≤ e') : LawHolds μ d v e' N0 L := by
  refine ⟨fun M hM N hN hN0 => ?_, fun T hT N hN hN0 => ?_, h.2.2⟩
  · obtain ⟨hi, h4⟩ := h.1 M hM N hN hN0
    exact ⟨hi, h4.trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith))
      (m4_nonneg h hM))⟩
  · obtain ⟨ρ, hρ⟩ := h.2.1 T hT N hN hN0
    have hmono : ENNReal.ofReal (T * N ^ (2 * e)) ≤ ENNReal.ofReal (T * N ^ (2 * e')) := by
      rcases le_or_gt 0 T with hT0 | hT0
      · exact ENNReal.ofReal_le_ofReal
          (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith)) hT0)
      · rw [ENNReal.ofReal_of_nonpos (mul_nonpos_iff.mpr (Or.inr ⟨hT0.le, Real.rpow_nonneg (by linarith) _⟩))]
        exact zero_le
    exact ⟨ρ, fun i hi => ⟨(hρ i hi).1, (hρ i hi).2.1, (hρ i hi).2.2.trans (by gcongr)⟩⟩

/-- Cauchy–Schwarz in expectation for nonnegative `L²` functions. -/
theorem integral_mul_le_sqrt {μ : Measure Ω} {f g : Ω → ℝ} (hf0 : ∀ ω, 0 ≤ f ω) (hg0 : ∀ ω, 0 ≤ g ω)
    (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ ω, f ω * g ω ∂μ ≤ √(∫ ω, f ω ^ 2 ∂μ) * √(∫ ω, g ω ^ 2 ∂μ) := by
  have := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two (ae_of_all _ hf0) (ae_of_all _ hg0)
    (by simpa using hf) (by simpa using hg)
  simpa [Real.sqrt_eq_rpow, Real.rpow_two] using this

/-- Cauchy–Schwarz for nonnegative `a`, `b`: `(E[a b])² ≤ E a · E[a b²]`. -/
theorem integral_mul_sq_le {μ : Measure Ω} {a b : Ω → ℝ} (ha0 : ∀ ω, 0 ≤ a ω) (hb0 : ∀ ω, 0 ≤ b ω)
    (ha : Integrable a μ) (hb : AEStronglyMeasurable b μ) (hab : Integrable (fun ω => a ω * b ω ^ 2) μ) :
    (∫ ω, a ω * b ω ∂μ) ^ 2 ≤ (∫ ω, a ω ∂μ) * ∫ ω, a ω * b ω ^ 2 ∂μ := by
  have hsm : AEStronglyMeasurable (fun ω => √(a ω)) μ :=
    Real.continuous_sqrt.comp_aestronglyMeasurable ha.aestronglyMeasurable
  have hf : MemLp (fun ω => √(a ω)) 2 μ := (memLp_two_iff_integrable_sq hsm).mpr
    (ha.congr (Filter.Eventually.of_forall fun ω => (Real.sq_sqrt (ha0 ω)).symm))
  have hg : MemLp (fun ω => √(a ω) * b ω) 2 μ := (memLp_two_iff_integrable_sq (hsm.mul hb)).mpr
    (hab.congr (Filter.Eventually.of_forall fun ω => by simp only [Pi.mul_apply, mul_pow, Real.sq_sqrt (ha0 ω)]))
  have h := integral_mul_le_sqrt (fun ω => Real.sqrt_nonneg _) (fun ω => mul_nonneg (Real.sqrt_nonneg _) (hb0 ω))
    hf hg
  have e1 : ∀ ω, √(a ω) * (√(a ω) * b ω) = a ω * b ω := fun ω =>
      by rw [← mul_assoc, Real.mul_self_sqrt (ha0 ω)]
  have e2 : ∀ ω, √(a ω) ^ 2 = a ω := fun ω => Real.sq_sqrt (ha0 ω)
  have e3 : ∀ ω, (√(a ω) * b ω) ^ 2 = a ω * b ω ^ 2 := fun ω => by rw [mul_pow, e2]
  simp only [e1, e2, e3] at h
  calc _ ≤ (√(∫ ω, a ω ∂μ) * √(∫ ω, a ω * b ω ^ 2 ∂μ)) ^ 2 :=
        pow_le_pow_left₀ (integral_nonneg fun ω => mul_nonneg (ha0 ω) (hb0 ω)) h 2
    _ = _ := by
        rw [mul_pow, Real.sq_sqrt (integral_nonneg ha0),
          Real.sq_sqrt (integral_nonneg fun ω => mul_nonneg (ha0 ω) (sq_nonneg _))]

omit [MeasurableSpace Ω] in
/-- Cauchy–Schwarz over the entries: `ms(a ⊙ b) ≤ √ms4(a) √ms4(b)`. -/
theorem ms_mul_le (d : ℕ) (a b : ℕ → ℝ) : ms d (fun i => a i * b i) ≤ √(ms4 d a) * √(ms4 d b) := by
  have hA : 0 ≤ ∑ i ∈ Finset.range d, a i ^ 4 := Finset.sum_nonneg fun _ _ => by positivity
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range d) (fun i => a i ^ 2) (fun i => b i ^ 2)
  have h' : ∑ i ∈ Finset.range d, (a i * b i) ^ 2 ≤
      √(∑ i ∈ Finset.range d, a i ^ 4) * √(∑ i ∈ Finset.range d, b i ^ 4) := by
    rw [← Real.sqrt_mul hA]
    refine Real.le_sqrt_of_sq_le ?_
    simpa only [mul_pow, ← pow_mul] using h
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp only [ms, ms4, Nat.cast_zero, div_zero]
    positivity
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  rw [ms, ms4, ms4, Real.sqrt_div' _ hd'.le, Real.sqrt_div' _ hd'.le, div_mul_div_comm, Real.mul_self_sqrt hd'.le]
  exact div_le_div_of_nonneg_right h' hd'.le

/-- Cauchy–Schwarz over the draw: `E[√X √Y] ≤ √(E X) √(E Y)`, the product integrable. -/
theorem integral_sqrt_mul_le {μ : Measure Ω} {X Y : Ω → ℝ} (hX0 : ∀ ω, 0 ≤ X ω) (hY0 : ∀ ω, 0 ≤ Y ω)
    (hX : Integrable X μ) (hY : Integrable Y μ) :
    Integrable (fun ω => √(X ω) * √(Y ω)) μ ∧
        ∫ ω, √(X ω) * √(Y ω) ∂μ ≤ √(∫ ω, X ω ∂μ) * √(∫ ω, Y ω ∂μ) := by
  have hm : ∀ {Z : Ω → ℝ}, Integrable Z μ → AEStronglyMeasurable (fun ω => √(Z ω)) μ := fun hZ =>
    Real.continuous_sqrt.comp_aestronglyMeasurable hZ.aestronglyMeasurable
  have hL : ∀ {Z : Ω → ℝ}, (∀ ω, 0 ≤ Z ω) → Integrable Z μ → MemLp (fun ω => √(Z ω)) 2 μ :=
      fun hZ0 hZ =>
    (memLp_two_iff_integrable_sq (hm hZ)).mpr (hZ.congr (ae_of_all _ fun ω => (Real.sq_sqrt (hZ0 ω)).symm))
  refine ⟨((hX.add hY).div_const 2).mono' ((hm hX).mul (hm hY)) (ae_of_all _ fun ω => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), Pi.add_apply]
    nlinarith [sq_nonneg (√(X ω) - √(Y ω)), Real.sq_sqrt (hX0 ω), Real.sq_sqrt (hY0 ω)]
  have h := integral_mul_le_sqrt (fun ω => Real.sqrt_nonneg (X ω)) (fun ω => Real.sqrt_nonneg (Y ω)) (hL hX0 hX)
    (hL hY0 hY)
  simpa only [Real.sq_sqrt (hX0 _), Real.sq_sqrt (hY0 _)] using h

end TensorEngine.AbsInt
