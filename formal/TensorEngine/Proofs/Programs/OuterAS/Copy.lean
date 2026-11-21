import TensorEngine.Proofs.Programs.OuterAS.Master

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterAS

/-- P73 Prop. 2.1 broadcasts any chosen initial scalar without a MatMul. -/
def copyProgram (M V : ℕ) {d : ℕ} (a : Fin d) : PrimitiveProgram M V d where
  step := fun _ => .register
  order := fun _ => 0
  kernel := fun c _ _ _ => c a
  regular := fun _ => ⟨1, 0, fun x y => by
    simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm (x.1 - y.1) a).trans (norm_fst_le (x - y))⟩

abbrev copyTest (u : Fin (1 + 1) → ℝ) : ℝ := u (Fin.natAdd 1 (0 : Fin 1))

theorem copy_values (M V : ℕ) {d : ℕ} (a : Fin d) (c : Fin d → ℝ) :
    (∀ n, 1 ≤ n → ∀ x : PrimitiveDraw M V n, (copyProgram M V a).avg (K := 1) copyTest c x = c a) ∧
    (copyProgram M V a).encoded.ketAvg (K := 1) copyTest c = c a := by
  let P := copyProgram M V a
  constructor
  · intro n hn x
    have hrow (i : Fin n) : copyTest (P.rows 1 c x i) = c a := by
      simp only [copyTest, PrimitiveProgram.rows, Outer.row, Fin.append_right]
      -- The projected Fin 1 coordinate indexes register zero in the stage-one array.
      change Outer.reg P.order (P.lineKernel c) (P.gvars c x 1) 0 i = c a
      calc
        -- The order-zero kernel returns the chosen scalar for the unique empty tuple.
        _ = (∑ _ : Fin 0 → Fin n, c a) / (n : ℝ) ^ 0 :=
          Outer.reg_of_le P.order (P.lineKernel c) (P.gvars c x 1) (Nat.zero_le 1) i
        _ = c a := by rw [Fintype.sum_unique, pow_zero, div_one]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    change (∑ i, copyTest (P.rows 1 c x i)) / (n : ℝ) = c a
    simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ hn'
  · have hket (ξ : Fin 1 → ℝ) : copyTest (Outer.ket P.encoded.mat P.encoded.tr P.encoded.scale
        P.encoded.order (P.encoded.kernel c) 1 1 ξ) = c a := by
      simp only [copyTest, Outer.ket, Outer.rowF, Fin.append_right]
      exact (Outer.frz_eq _ _ _ _ _).trans (by rfl)
    change P.encoded.ketAvg (K := 1) copyTest c = c a
    simp [ScalarProgram.ketAvg, hket]

universe u

/-- Testing complete convergence on all programs forces it on each input coordinate (P73 Prop. 2.2). -/
theorem complete_inputs_of_all_programs {M V d : ℕ} {Ω : ℕ → Type u} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    (X : ∀ n, Ω n → PrimitiveDraw M V n) (θ : ∀ n, Ω n → Fin d → ℝ) (c₀ : Fin d → ℝ)
    (hall : ∀ (P : PrimitiveProgram M V d) (K : ℕ) (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz f L p → Rate.CvI Rate.SummableRate μ
        (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀)) :
    ∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a) := by
  intro a ε hε
  have h := hall (copyProgram M V a) 1 copyTest 1 0 (Outer.pl_coord (Fin.natAdd 1 (0 : Fin 1)))
  rw [(copy_values M V a c₀).2] at h
  refine Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_ (h ε hε)
  filter_upwards [eventually_ge_atTop 1] with n hn
  exact measure_mono fun ω hω => by
    change ε ≤ |(copyProgram M V a).avg (K := 1) copyTest (θ n ω) (X n ω) - c₀ a|
    rwa [(copy_values M V a (θ n ω)).1 n hn]

/-- P73 Prop. 2.2 characterizes the input laws that work for all programs under every coupling. -/
theorem nexort_ae_every_coupling_iff {M V d : ℕ} {Ω : ℕ → Type u} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    {θ : ∀ n, Ω n → Fin d → ℝ} (hm : ∀ n, Measurable (θ n)) (c₀ : Fin d → ℝ) :
    (∀ (P : PrimitiveProgram M V d) (K : ℕ) (S : Type u) [MeasurableSpace S]
      (ν : Measure S) (U : ∀ n, S → Ω n), (∀ n, MeasurePreserving (U n) ν (μ n)) →
      ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
        Tendsto (fun n => P.avg f (θ n (U n ω)) (X n (U n ω))) atTop (𝓝 (P.encoded.ketAvg f c₀))) ↔
    ∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a) := by
  constructor
  · intro hall a
    apply (ProgramsAS.ae_tendsto_product_iff (μ := μ) (fun n => (measurable_pi_apply a).comp (hm n))).1
    have h := hall (copyProgram M V a) 1 (∀ n, Ω n) (Measure.infinitePi μ)
      (fun n ω => ω n) (measurePreserving_eval_infinitePi μ)
    filter_upwards [h] with ω hω
    have hlim := hω copyTest 1 0 (Outer.pl_coord (Fin.natAdd 1 (0 : Fin 1)))
    rw [(copy_values M V a c₀).2] at hlim
    exact hlim.congr' ((eventually_ge_atTop 1).mono fun n hn => (copy_values M V a (θ n (ω n))).1 n hn _)
  · intro hc P K S _ ν U hU
    exact nexort_ae_every_coupling P K hX hc ν U hU

#print axioms copy_values
#print axioms complete_inputs_of_all_programs

end TensorEngine.Programs.OuterAS
