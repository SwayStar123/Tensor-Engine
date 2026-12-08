/- Lemma 0 of the staged vector rate (task 136, G10 S7 §2.4(2)): under Setup 2.6.4 draws, every moment of every
   executed row of a staged primitive program at fixed scalars is bounded uniformly in the width and the row
   (`staged_row_moments`), so the largest row is Õ(1) (`staged_maxRow`). A run's MatMul sums n entries of its
   matrix against coefficients read from rows that matrix does not reach: resampling those entries
   (`measurePreserving_extend`) and `integral_wsum_pow_le` bound it, without Rosenthal or truncation. -/
import TensorEngine.Proofs.Programs.OuterNG.OTilde
import TensorEngine.Proofs.Programs.OuterNG.Setup
import TensorEngine.Proofs.Programs.OuterNG.Staged.Defs
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Moment

open MeasureTheory ProbabilityTheory Function
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

/-- Resampling the coordinates J of a product law: replacing W_(Jβ) by an independent r_β keeps the law. -/
theorem measurePreserving_extend {ι : Type*} [Fintype ι] [DecidableEq ι] {ν : ι → Measure ℝ}
    [∀ i, IsProbabilityMeasure (ν i)] {n : ℕ} {J : Fin n → ι} (hJ : Injective J) :
    MeasurePreserving (fun p : (ι → ℝ) × (Fin n → ℝ) => extend J p.2 p.1)
      ((Measure.pi ν).prod (Measure.pi fun β => ν (J β))) (Measure.pi ν) := by
  classical
  have hm : Measurable (fun p : (ι → ℝ) × (Fin n → ℝ) => extend J p.2 p.1) := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases h : ∃ β, J β = i
    · obtain ⟨β, rfl⟩ := h
      simp only [hJ.extend_apply]
      exact (measurable_pi_apply β).comp measurable_snd
    · simp only [extend_apply' _ _ _ h]
      exact (measurable_pi_apply i).comp measurable_fst
  refine ⟨hm, (Measure.pi_eq fun s hs => ?_).symm⟩
  let T : Finset ι := Finset.univ.image J
  let t : ∀ i, Set ℝ := fun i => if i ∈ T then Set.univ else s i
  have hT (i : ι) : i ∈ T ↔ ∃ β, J β = i := by simp [T]
  have hpre : (fun p : (ι → ℝ) × (Fin n → ℝ) => extend J p.2 p.1) ⁻¹' Set.univ.pi s =
      Set.univ.pi t ×ˢ Set.univ.pi fun β => s (J β) := by
    ext ⟨W, r⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    constructor
    · intro h
      refine ⟨fun i => ?_, fun β => by simpa only [hJ.extend_apply] using h (J β)⟩
      by_cases hi : i ∈ T
      · simp only [t, hi, ↓reduceIte, Set.mem_univ]
      · simpa only [t, hi, ↓reduceIte, extend_apply' _ _ _ (mt (hT i).2 hi)] using h i
    · rintro ⟨h₁, h₂⟩ i
      by_cases hi : ∃ β, J β = i
      · obtain ⟨β, rfl⟩ := hi
        simpa only [hJ.extend_apply] using h₂ β
      · simpa only [extend_apply' _ _ _ hi, t, mt (hT i).1 hi, ↓reduceIte] using h₁ i
  have h₁ : ∏ i ∈ T, ν i (t i) = 1 := Finset.prod_eq_one fun i hi => by simp only [t, hi, ↓reduceIte, measure_univ]
  have h₂ : ∏ i ∈ Tᶜ, ν i (t i) = ∏ i ∈ Tᶜ, ν i (s i) :=
    Finset.prod_congr rfl fun i hi => by simp only [t, Finset.mem_compl.1 hi, ↓reduceIte]
  have h₃ : ∏ β, ν (J β) (s (J β)) = ∏ i ∈ T, ν i (s i) := (Finset.prod_image (s := Finset.univ) (f := fun i => ν i (s i)) fun a _ b _ h => hJ h).symm
  rw [Measure.map_apply hm (MeasurableSet.univ_pi hs), hpre, Measure.prod_prod, Measure.pi_pi, Measure.pi_pi,
    ← Finset.prod_mul_prod_compl T (fun i => ν i (s i)), ← Finset.prod_mul_prod_compl T (fun i => ν i (t i)), h₁,
    h₂, h₃, one_mul, mul_comm]

/-- `integral_wsum_pow_le` for the lower integral of |Σ_j a_j w_j|^(2q). -/
private lemma lintegral_wsum_le {m : ℕ → ℝ} {n : ℕ} {ν : Fin n → Measure ℝ} (hν : ∀ i, Univ.InClass m (ν i)) (q : ℕ)
    (a : Fin n → ℝ) : ∫⁻ w, ‖∑ j, a j * w j‖ₑ ^ (2 * q) ∂Measure.pi ν ≤
      ENNReal.ofReal ((2 * q).factorial * Univ.momBound m (2 * q) ^ (2 * q) * (∑ j, a j ^ 2) ^ q) := by
  obtain ⟨hint, hle⟩ := Univ.integral_wsum_pow_le hν q a
  have hpow (w : Fin n → ℝ) : ‖∑ j, a j * w j‖ₑ ^ (2 * q) = ENNReal.ofReal ((∑ j, a j * w j) ^ (2 * q)) := by
    rw [Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _), pow_mul, sq_abs, ← pow_mul]
  simp_rw [hpow]
  rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun w => by
    simp only [Pi.zero_apply, pow_mul]
    positivity)]
  exact ENNReal.ofReal_le_ofReal hle

/-- E|Σ_β a_β W_(Jβ)|^(2q) ≤ (2q)! B^(2q) E(Σ_β a_β²)^q when the coefficients a do not read the entries W_(Jβ). -/
theorem lintegral_wsum_le_of_local {Ω₀ ι : Type*} [MeasurableSpace Ω₀] [Fintype ι] [DecidableEq ι]
    (μ₀ : Measure Ω₀) [IsProbabilityMeasure μ₀] {m : ℕ → ℝ} {ν : ι → Measure ℝ} (hν : ∀ i, Univ.InClass m (ν i))
    {n : ℕ} {J : Fin n → ι} (hJ : Injective J) {a : Ω₀ × (ι → ℝ) → Fin n → ℝ} (ha : Measurable a)
    (hloc : ∀ x (u : ι → ℝ), (∀ i, i ∉ Set.range J → u i = x.2 i) → a (x.1, u) = a x) (q : ℕ) :
    ∫⁻ x, ‖∑ β, a x β * x.2 (J β)‖ₑ ^ (2 * q) ∂μ₀.prod (Measure.pi ν) ≤
      ENNReal.ofReal ((2 * q).factorial * Univ.momBound m (2 * q) ^ (2 * q)) *
        ∫⁻ x, ENNReal.ofReal ((∑ β, a x β ^ 2) ^ q) ∂μ₀.prod (Measure.pi ν) := by
  have := fun i => (hν i).prob
  have hK : 0 ≤ ((2 * q).factorial : ℝ) * Univ.momBound m (2 * q) ^ (2 * q) := by
    have := Univ.one_le_momBound m (2 * q)
    positivity
  let Φ : (Ω₀ × (ι → ℝ)) × (Fin n → ℝ) → Ω₀ × (ι → ℝ) := fun p => (p.1.1, extend J p.2 p.1.2)
  have hΦ : MeasurePreserving Φ ((μ₀.prod (Measure.pi ν)).prod (Measure.pi fun β => ν (J β)))
      (μ₀.prod (Measure.pi ν)) :=
    ((MeasurePreserving.id μ₀).prod (measurePreserving_extend hJ)).comp (measurePreserving_prodAssoc _ _ _)
  have hf : Measurable fun x : Ω₀ × (ι → ℝ) => ‖∑ β, a x β * x.2 (J β)‖ₑ ^ (2 * q) :=
    (Finset.measurable_sum _ fun β _ => ((measurable_pi_apply β).comp ha).mul
      ((measurable_pi_apply (J β)).comp measurable_snd)).enorm.pow_const _
  have hΦx (x : Ω₀ × (ι → ℝ)) (r : Fin n → ℝ) :
      ‖∑ β, a (Φ (x, r)) β * (Φ (x, r)).2 (J β)‖ₑ ^ (2 * q) = ‖∑ β, a x β * r β‖ₑ ^ (2 * q) := by
    have ha' : a (x.1, extend J r x.2) = a x := hloc x _ fun i hi => extend_apply' _ _ _ hi
    show ‖∑ β, a (x.1, extend J r x.2) β * extend J r x.2 (J β)‖ₑ ^ (2 * q) = _
    simp only [ha', hJ.extend_apply]
  rw [← hΦ.lintegral_comp hf, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine (lintegral_prod_le _).trans (lintegral_mono fun x => ?_)
  simp only [hΦx]
  refine (lintegral_wsum_le (fun β => hν (J β)) q (a x)).trans_eq ?_
  rw [ENNReal.ofReal_mul hK]

/-- `eLpNorm` at a natural exponent N, raised to N, is the N-th absolute moment. -/
private lemma eLpNorm_pow_eq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    (hf : AEStronglyMeasurable f μ) {N : ℕ} (hN : N ≠ 0) : eLpNorm f N μ ^ N = ∫⁻ x, ‖f x‖ₑ ^ N ∂μ := by
  have h := eLpNorm_nnreal_pow_eq_lintegral (μ := μ) (p := (N : NNReal)) (by exact_mod_cast hN) hf
  simpa only [ENNReal.coe_natCast, NNReal.coe_natCast, ENNReal.rpow_natCast] using h

/-- The average of functions of bounded Lᵖ norm keeps the bound. -/
private lemma eLpNorm_avg_le {Ω τ : Type*} [MeasurableSpace Ω] [Fintype τ] [Nonempty τ] {μ : Measure Ω}
    {p : ℝ≥0∞} (hp : 1 ≤ p) {f : τ → Ω → ℝ} {B : ℝ≥0∞} (hf : ∀ t, eLpNorm (f t) p μ ≤ B) :
    eLpNorm (fun x => (∑ t, f t x) / Fintype.card τ) p μ ≤ B := by
  have hc : (0 : ℝ) < Fintype.card τ := by exact_mod_cast Fintype.card_pos
  rw [show (fun x => (∑ t, f t x) / Fintype.card τ) = (Fintype.card τ : ℝ)⁻¹ • ∑ t, f t by
    funext x
    simp only [Pi.smul_apply, Finset.sum_apply, smul_eq_mul, div_eq_inv_mul], eLpNorm_const_smul]
  calc
    _ ≤ ‖(Fintype.card τ : ℝ)⁻¹‖ₑ * ∑ t, eLpNorm (f t) p μ := mul_le_mul' le_rfl (eLpNorm_sum_le hp)
    _ ≤ ‖(Fintype.card τ : ℝ)⁻¹‖ₑ * ∑ _t : τ, B := mul_le_mul' le_rfl (Finset.sum_le_sum fun t _ => hf t)
    _ = B := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← mul_assoc, Real.enorm_of_nonneg (by positivity),
        ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), inv_mul_cancel₀ hc.ne',
        ENNReal.ofReal_one, one_mul]

variable {M V d : ℕ} {P : PrimitiveProgram M V d} {K : ℕ}

/-- One more line moves a row by at most its new G-var and register. -/
private lemma norm_next_le_add {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
    (X : Fin n → Fin (k + k) → ℝ) (α : Fin n) :
    ‖ℓ.next c x X α‖ ≤ ‖X α‖ + ‖stepValue ℓ.step x (ℓ.reg c X) α‖ + ‖ℓ.reg c X α‖ := by
  have h₀ := norm_nonneg (X α)
  have h₁ := norm_nonneg (stepValue ℓ.step x (ℓ.reg c X) α)
  have h₂ := norm_nonneg (ℓ.reg c X α)
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · rw [Line.next, Fin.append_left]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last]
      linarith
    · rw [Fin.snoc_castSucc]
      linarith [norm_le_pi_norm (X α) (Fin.castAdd k j)]
  · rw [Line.next, Fin.append_right]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last]
      linarith
    · rw [Fin.snoc_castSucc]
      linarith [norm_le_pi_norm (X α) (Fin.natAdd k j)]

private lemma measurable_rows (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => P.rows k c x :=
  (measurable_primitive_rows P k n).comp (measurable_id.prodMk measurable_const)

private lemma measurable_reg (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => (P.line k).reg c (P.rows k c x) := by
  refine measurable_pi_iff.2 fun α => ?_
  have he : (fun x => (P.line k).reg c (P.rows k c x) α) =
      fun x => P.rows (k + 1) c x α (Fin.natAdd (k + 1) (Fin.last k)) :=
    funext fun x => by rw [rows_succ, next_last_reg]
  rw [he]
  exact (measurable_pi_apply _).comp ((measurable_pi_apply α).comp (measurable_rows P (k + 1) c n))

private lemma measurable_gvar (P : PrimitiveProgram M V d) (k : ℕ) (c : Fin d → ℝ) (n : ℕ) (α : Fin n) :
    Measurable fun x : PrimitiveDraw M V n => stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) α := by
  have he : (fun x => stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) α) =
      fun x => P.rows (k + 1) c x α (Fin.castAdd (k + 1) (Fin.last k)) :=
    funext fun x => by rw [rows_succ, next_last_gvar]; rfl
  rw [he]
  exact (measurable_pi_apply _).comp ((measurable_pi_apply α).comp (measurable_rows P (k + 1) c n))

/-- A line's register has uniformly bounded moments when the rows it reads do: it averages kernel values that grow
    polynomially in the scalars, its own row and the summed rows. -/
private lemma reg_moments {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {μ : ∀ n, Measure (PrimitiveDraw M V n)}
    [∀ n, IsProbabilityMeasure (μ n)] {R : ∀ n, PrimitiveDraw M V n → Fin n → Fin (k + k) → ℝ}
    (hRm : ∀ n, Measurable (R n)) (hreg : ∀ n α, AEStronglyMeasurable (fun x => ℓ.reg c (R n x) α) (μ n))
    (hR : UnifMoments μ fun n α x => ‖R n x α‖) : UnifMoments μ fun n α x => ℓ.reg c (R n x) α := by
  intro p hp
  obtain ⟨L, p₀, hpl⟩ := ℓ.regular
  obtain ⟨G, hG⟩ : ∃ G : ℝ, G = 1 + |ℓ.kernel 0 0 0| + |L| := ⟨_, rfl⟩
  have hG₀ : |ℓ.kernel 0 0 0| + |L| ≤ G := by rw [hG]; linarith
  have hG₁ : 1 ≤ G := by rw [hG]; linarith [abs_nonneg (ℓ.kernel 0 0 0), abs_nonneg L]
  have hD : (0 : ℝ) < (p₀ + 1 : ℕ) := by positivity
  have hpD : 1 ≤ p * (p₀ + 1 : ℕ) := one_le_mul_of_one_le_of_one_le hp (by exact_mod_cast Nat.succ_pos p₀)
  obtain ⟨C, hC⟩ := hR _ hpD
  obtain ⟨B, hB⟩ : ∃ B : ℝ, B = 1 + ‖c‖ + max C 0 + ℓ.order * max C 0 := ⟨_, rfl⟩
  refine ⟨G * B ^ (p₀ + 1), fun n α => ?_⟩
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos α
  have hC' (γ : Fin n) : eLpNorm (fun x => ‖R n x γ‖) (ENNReal.ofReal (p * (p₀ + 1 : ℕ))) (μ n) ≤
      ENNReal.ofReal (max C 0) := (hC n γ).trans (ENNReal.ofReal_le_ofReal (le_max_left C 0))
  let base (β : Fin ℓ.order → Fin n) (x : PrimitiveDraw M V n) : ℝ :=
    1 + ‖c‖ + ‖R n x α‖ + ∑ l, ‖R n x (β l)‖
  have hb (β : Fin ℓ.order → Fin n) (x : PrimitiveDraw M V n) : 1 ≤ base β x := by
    have := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => norm_nonneg (R n x (β l))
    dsimp only [base]
    linarith [norm_nonneg c, norm_nonneg (R n x α)]
  -- Each summand is at most G base^(p₀+1).
  have hterm (β : Fin ℓ.order → Fin n) (x : PrimitiveDraw M V n) :
      |stepKernel ℓ.step (ℓ.kernel c) (R n x α) fun l => R n x (β l)| ≤ G * base β x ^ (p₀ + 1) := by
    have hsum := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => norm_nonneg (R n x (β l))
    have hz : ‖((c, (R n x α, fun l => R n x (β l))) : (Fin d → ℝ) × Slots k ℓ.order)‖ ≤
        ‖c‖ + ‖R n x α‖ + ∑ l, ‖R n x (β l)‖ := by
      refine norm_prod_le_iff.2 ⟨by linarith [norm_nonneg (R n x α)], norm_prod_le_iff.2 ⟨by linarith [norm_nonneg c],
        (pi_norm_le_iff_of_nonneg (by positivity)).2 fun l => ?_⟩⟩
      have := Finset.single_le_sum (f := fun l => ‖R n x (β l)‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ l)
      linarith [norm_nonneg c, norm_nonneg (R n x α)]
    have hκ : |ℓ.kernel c (R n x α) fun l => R n x (β l)| ≤ G * base β x ^ (p₀ + 1) := by
      refine (hpl.growth (c, (R n x α, fun l => R n x (β l)))).trans
        (mul_le_mul hG₀ (pow_le_pow_left₀ (by positivity) ?_ _) (by positivity) (by linarith))
      dsimp only [base]
      linarith
    rcases ℓ.step with _ | _ | _ <;> simp only [stepKernel]
    · exact hκ
    · exact hκ
    · rw [abs_one]
      exact one_le_mul_of_one_le_of_one_le hG₁ (one_le_pow₀ (hb β x))
  have hpt (x : PrimitiveDraw M V n) : ‖ℓ.reg c (R n x) α‖ ≤
      (∑ β, G * base β x ^ (p₀ + 1)) / Fintype.card (Fin ℓ.order → Fin n) := by
    rw [Real.norm_eq_abs, Line.reg, abs_div, abs_of_pos (pow_pos hn _), Fintype.card_fun, Fintype.card_fin,
      Fintype.card_fin, Nat.cast_pow]
    gcongr
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun β _ => hterm β x)
  have : Nonempty (Fin ℓ.order → Fin n) := ⟨fun _ => α⟩
  refine (eLpNorm_mono_real (hreg n α) hpt).trans (eLpNorm_avg_le (ENNReal.one_le_ofReal.2 hp) fun β => ?_)
  have hbm : AEStronglyMeasurable (base β) (μ n) :=
    ((measurable_const.add ((measurable_pi_apply α).comp (hRm n)).norm).add (Finset.measurable_sum _ fun l _ =>
      ((measurable_pi_apply (β l)).comp (hRm n)).norm)).aestronglyMeasurable
  -- Minkowski: base has Lᵖ⁽ᵖ⁰⁺¹⁾ norm at most B.
  have hbase : eLpNorm (base β) (ENNReal.ofReal (p * (p₀ + 1 : ℕ))) (μ n) ≤ ENNReal.ofReal B := by
    have h1 : (1 : ℝ≥0∞) ≤ ENNReal.ofReal (p * (p₀ + 1 : ℕ)) := ENNReal.one_le_ofReal.2 hpD
    have hsplit : base β = (fun _ => 1 + ‖c‖) + (fun x => ‖R n x α‖) + ∑ l, fun x => ‖R n x (β l)‖ := by
      funext x
      simp only [base, Pi.add_apply, Finset.sum_apply]
    have hc : eLpNorm (fun _ : PrimitiveDraw M V n => 1 + ‖c‖) (ENNReal.ofReal (p * (p₀ + 1 : ℕ))) (μ n) ≤
        ENNReal.ofReal (1 + ‖c‖) := by
      refine (eLpNorm_le_of_ae_bound aestronglyMeasurable_const
        (ae_of_all _ fun _ => (Real.norm_of_nonneg (by positivity)).le)).trans_eq ?_
      rw [measure_univ, ENNReal.one_rpow, one_mul]
    rw [hsplit]
    refine (eLpNorm_add_le h1).trans ((add_le_add (eLpNorm_add_le h1) (eLpNorm_sum_le h1)).trans ?_)
    calc
      _ ≤ ENNReal.ofReal (1 + ‖c‖) + ENNReal.ofReal (max C 0) + ∑ _l : Fin ℓ.order, ENNReal.ofReal (max C 0) :=
        add_le_add (add_le_add hc (hC' α)) (Finset.sum_le_sum fun l _ => hC' (β l))
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
          ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
          ← ENNReal.ofReal_add (by positivity) (by positivity), hB]
  have hfun : (fun x => G * base β x ^ (p₀ + 1)) = G • fun x => ‖base β x‖ ^ ((p₀ + 1 : ℕ) : ℝ) := by
    funext x
    rw [Pi.smul_apply, smul_eq_mul, Real.rpow_natCast, Real.norm_of_nonneg (zero_le_one.trans (hb β x))]
  have hB₀ : 0 ≤ B := by rw [hB]; positivity
  rw [hfun, eLpNorm_const_smul, eLpNorm_norm_rpow _ hbm hD, ← ENNReal.ofReal_mul (by linarith),
    ENNReal.rpow_natCast, Real.enorm_of_nonneg (by linarith), ENNReal.ofReal_mul (p := G) (by linarith),
    ENNReal.ofReal_pow hB₀]
  exact mul_le_mul' le_rfl (pow_le_pow_left₀ zero_le hbase _)

/-- An initial-vector G-var is a standard Gaussian coordinate. -/
private lemma input_moments (E : EntryLaws M) (v : Fin V) :
    UnifMoments (fun n => drawLaw E V n) fun n (α : Fin n) (x : PrimitiveDraw M V n) => x.1 α v := by
  intro p hp
  refine ⟨(eLpNorm id (ENNReal.ofReal p) (gaussianReal 0 1)).toReal, fun n α => ?_⟩
  have : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
  have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
    unfold Univ.prodLaw
    infer_instance
  have hfst : MeasurePreserving Prod.fst (drawLaw E V n) (Measure.pi fun _ : Fin n => stdPi V) :=
    measurePreserving_fst
  have hF : MeasurePreserving (fun x : PrimitiveDraw M V n => x.1 α v) (drawLaw E V n) (gaussianReal 0 1) :=
    (measurePreserving_eval (fun _ : Fin V => gaussianReal 0 1) v).comp
      ((measurePreserving_eval (fun _ : Fin n => stdPi V) α).comp hfst)
  rw [ENNReal.ofReal_toReal (memLp_id_gaussianReal' _ ENNReal.ofReal_ne_top).eLpNorm_lt_top.ne]
  exact (eLpNorm_comp_measurePreserving aestronglyMeasurable_id hF).le

/-- A run's G-var has uniformly bounded moments when its register does: the register does not read the entries of the
    run's matrix that the G-var sums (`Stage.run_reg_eq`, `Stage.rows_congr`). -/
private lemma matMul_moments (S : Stage P K) (E : EntryLaws M) (c : Fin d → ℝ) {k : ℕ} (hk : k < K) {w : Fin M}
    {t : Bool} {s : ℝ} (hs : P.step k = .matMul w t s)
    (hreg : UnifMoments (fun n => drawLaw E V n) fun _ α x => (P.line k).reg c (P.rows k c x) α) :
    UnifMoments (fun n => drawLaw E V n) fun _ α x =>
      stepValue (.matMul w t s) x ((P.line k).reg c (P.rows k c x)) α := by
  obtain ⟨m, hm⟩ := E.moments
  obtain ⟨h₁, h₂⟩ := S.only k hk w t s hs
  refine UnifMoments.of_nat fun N hN => ?_
  have hN₀ : N ≠ 0 := by omega
  obtain ⟨C, hC⟩ := hreg ((2 * N : ℕ) : ℝ) (by exact_mod_cast (by omega : 1 ≤ 2 * N))
  obtain ⟨Kq, hKq⟩ : ∃ Kq : ℝ, Kq = (2 * N).factorial * Univ.momBound m (2 * N) ^ (2 * N) := ⟨_, rfl⟩
  have hKq₁ : 1 ≤ Kq := by
    rw [hKq]
    exact one_le_mul_of_one_le_of_one_le (by exact_mod_cast (2 * N).factorial_pos)
      (one_le_pow₀ (Univ.one_le_momBound m _))
  refine ⟨Kq * (1 + |s|) * (1 + max C 0), fun n α => ?_⟩
  have : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
  let h (x : PrimitiveDraw M V n) : Fin n → ℝ := (P.line k).reg c (P.rows k c x)
  have hhm : Measurable h := measurable_reg P k c n
  let J (β : Fin n) : Idx M n := if t then (w, β, α) else (w, α, β)
  have hJ : Injective J := fun β γ hβγ => by cases t <;> simpa [J] using hβγ
  let a (x : PrimitiveDraw M V n) (β : Fin n) : ℝ := s * h x β * (1 / Real.sqrt n)
  have ha : Measurable a := measurable_pi_iff.2 fun β =>
    (measurable_const.mul ((measurable_pi_apply β).comp hhm)).mul measurable_const
  -- The register reads no entry of row (or column) α of the run's matrix.
  have hloc (x : PrimitiveDraw M V n) (u : Idx M n → ℝ) (hu : ∀ i, i ∉ Set.range J → u i = x.2 i) :
      a (x.1, u) = a x := by
    have hx : h (x.1, u) = h x := by
      simp only [h]
      rw [S.run_reg_eq c (x.1, u) h₁ h₂, S.run_reg_eq c x h₁ h₂,
        S.rows_congr (x := (x.1, u)) (x' := x) c (h₁.trans hk.le) rfl fun w' hw' => ?_]
      funext i j
      refine hu (w', i, j) ?_
      rintro ⟨β, hβ⟩
      have hw : w = w' := by
        cases t <;> simp only [J, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hβ <;> exact hβ.1
      subst hw
      exact lt_irrefl _ hw'
    simp only [a, hx]
  have hval (x : PrimitiveDraw M V n) : stepValue (.matMul w t s) x (h x) α = ∑ β, a x β * x.2 (J β) := by
    cases t <;>
    · simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, Ops.linearT_apply, Finset.sum_mul]
      refine Finset.sum_congr rfl fun β _ => ?_
      simp only [a, J, blk, Bool.false_eq_true, ↓reduceIte]
      ring
  have hgm : AEStronglyMeasurable (fun x => stepValue (.matMul w t s) x (h x) α) (drawLaw E V n) := by
    have := measurable_gvar P k c n α
    rw [hs] at this
    exact this.aestronglyMeasurable
  -- E (Σ a²)^N ≤ (s² C²)^N: Σ a² averages (s h_β)² over the rows β.
  have hsq : eLpNorm (fun x => ∑ β, a x β ^ 2) N (drawLaw E V n) ≤ ENNReal.ofReal ((|s| * max C 0) ^ 2) := by
    have hα : Nonempty (Fin n) := ⟨α⟩
    have he : (fun x => ∑ β, a x β ^ 2) = fun x => (∑ β, (s * h x β) ^ 2) / Fintype.card (Fin n) := by
      funext x
      rw [Fintype.card_fin, Finset.sum_div]
      refine Finset.sum_congr rfl fun β _ => ?_
      simp only [a]
      rw [mul_pow, one_div, inv_pow, Real.sq_sqrt (Nat.cast_nonneg n), div_eq_mul_inv]
    rw [he]
    refine eLpNorm_avg_le (by exact_mod_cast hN) fun β => ?_
    have hβm : AEStronglyMeasurable (fun x => s * h x β) (drawLaw E V n) :=
      (measurable_const.mul ((measurable_pi_apply β).comp hhm)).aestronglyMeasurable
    have hfun : (fun x => (s * h x β) ^ 2) = fun x => ‖s * h x β‖ ^ (2 : ℝ) := by
      funext x
      rw [Real.rpow_two, Real.norm_eq_abs, sq_abs]
    have h2N : (N : ℝ≥0∞) * ENNReal.ofReal 2 = ENNReal.ofReal ((2 * N : ℕ) : ℝ) := by
      rw [ENNReal.ofReal_natCast, ENNReal.ofReal_ofNat]
      push_cast
      ring
    rw [hfun, eLpNorm_norm_rpow _ hβm two_pos, h2N, ENNReal.rpow_two,
      ENNReal.ofReal_pow (mul_nonneg (abs_nonneg s) (le_max_right C 0))]
    refine pow_le_pow_left₀ zero_le ?_ 2
    change eLpNorm (s • fun x => h x β) _ _ ≤ _
    rw [eLpNorm_const_smul, Real.enorm_eq_ofReal_abs, ENNReal.ofReal_mul (abs_nonneg s)]
    exact mul_le_mul' le_rfl ((hC n β).trans (ENNReal.ofReal_le_ofReal (le_max_left C 0)))
  -- The 2N-th moment of the G-var.
  have hmom : eLpNorm (fun x => stepValue (.matMul w t s) x (h x) α) ((2 * N : ℕ) : ℝ≥0∞) (drawLaw E V n) ^ (2 * N) ≤
      ENNReal.ofReal (Kq * (1 + |s|) * (1 + max C 0)) ^ (2 * N) := by
    rw [eLpNorm_pow_eq hgm (by omega)]
    simp only [hval]
    calc
      _ ≤ ENNReal.ofReal Kq * ∫⁻ x, ENNReal.ofReal ((∑ β, a x β ^ 2) ^ N) ∂drawLaw E V n := by
        rw [hKq]
        exact lintegral_wsum_le_of_local (Measure.pi fun _ : Fin n => stdPi V) (fun e => hm n e) hJ ha hloc N
      _ = ENNReal.ofReal Kq * eLpNorm (fun x => ∑ β, a x β ^ 2) N (drawLaw E V n) ^ N := by
        have hsm : AEStronglyMeasurable (fun x => ∑ β, a x β ^ 2) (drawLaw E V n) :=
          (Finset.measurable_sum _ fun β _ => ((measurable_pi_apply β).comp ha).pow_const 2).aestronglyMeasurable
        rw [eLpNorm_pow_eq hsm hN₀]
        congr 1
        refine lintegral_congr fun x => ?_
        rw [Real.enorm_of_nonneg (by positivity), ENNReal.ofReal_pow (by positivity)]
      _ ≤ ENNReal.ofReal Kq * ENNReal.ofReal ((|s| * max C 0) ^ 2) ^ N := mul_le_mul' le_rfl (pow_le_pow_left₀ zero_le hsq N)
      _ ≤ _ := by
        have hK₀ : 0 ≤ Kq := zero_le_one.trans hKq₁
        have hsc₀ : 0 ≤ |s| * max C 0 := mul_nonneg (abs_nonneg s) (le_max_right C 0)
        have hsc : |s| * max C 0 ≤ (1 + |s|) * (1 + max C 0) := by nlinarith [abs_nonneg s, le_max_right C 0]
        rw [← ENNReal.ofReal_pow (sq_nonneg (|s| * max C 0)), ← ENNReal.ofReal_mul hK₀,
          ← ENNReal.ofReal_pow (mul_nonneg (mul_nonneg hK₀ (by positivity)) (by positivity))]
        refine ENNReal.ofReal_le_ofReal ?_
        calc
          Kq * ((|s| * max C 0) ^ 2) ^ N = Kq * (|s| * max C 0) ^ (2 * N) := by rw [← pow_mul]
          _ ≤ Kq ^ (2 * N) * ((1 + |s|) * (1 + max C 0)) ^ (2 * N) :=
            mul_le_mul (le_self_pow₀ hKq₁ (by omega)) (pow_le_pow_left₀ hsc₀ hsc _) (pow_nonneg hsc₀ _)
              (pow_nonneg hK₀ _)
          _ = _ := by rw [← mul_pow, mul_assoc]
  refine (eLpNorm_le_eLpNorm_of_exponent_le (by exact_mod_cast (by omega : N ≤ 2 * N))).trans
    ((ENNReal.pow_le_pow_left_iff (by omega)).1 hmom)

/-- Lemma 0 [s7 §2.4(2)]: under Setup 2.6.4 draws, every moment of every executed row of a staged program at fixed
    scalars is bounded uniformly in the width and the row. -/
theorem staged_row_moments (hP : Staged P K) (E : EntryLaws M) (c : Fin d → ℝ) {k : ℕ} (hk : k ≤ K) :
    UnifMoments (fun n => drawLaw E V n) fun n (α : Fin n) x => ‖P.rows k c x α‖ := by
  obtain ⟨S⟩ := hP
  induction k with
  | zero =>
    refine fun p hp => ⟨0, fun n α => ?_⟩
    have h0 : (fun x : PrimitiveDraw M V n => ‖P.rows 0 c x α‖) = fun _ => 0 :=
      funext fun x => by rw [show P.rows 0 c x α = 0 from funext fun j => Fin.elim0 j, norm_zero]
    show eLpNorm (fun x => ‖P.rows 0 c x α‖) _ _ ≤ _
    rw [h0, eLpNorm_fun_zero, ENNReal.ofReal_zero]
  | succ k ih =>
    have hkK : k < K := hk
    have hrows := ih hkK.le
    have hreg : UnifMoments (fun n => drawLaw E V n) fun n α x => (P.line k).reg c (P.rows k c x) α :=
      reg_moments (P.line k) c (fun n => measurable_rows P k c n)
        (fun n α => ((measurable_pi_apply α).comp (measurable_reg P k c n)).aestronglyMeasurable) hrows
    have hgvar : UnifMoments (fun n => drawLaw E V n) fun n α x =>
        stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) α := by
      cases hs : P.step k with
      | register => exact fun p hp => ⟨0, fun n α => by simp [stepValue]⟩
      | input v => exact input_moments E v
      | matMul w t s => exact matMul_moments S E c hkK hs hreg
    refine ((hrows.add (hgvar.norm fun n α => (measurable_gvar P k c n α).aestronglyMeasurable)).add
      (hreg.norm fun n α => ((measurable_pi_apply α).comp (measurable_reg P k c n)).aestronglyMeasurable)).mono
      (fun n α => ((measurable_pi_apply α).comp (measurable_rows P (k + 1) c n)).norm.aestronglyMeasurable)
      fun n α x => ?_
    rw [abs_norm, rows_succ]
    exact norm_next_le_add (P.line k) c x (P.rows k c x) α

/-- The largest executed row of a staged program at fixed scalars is Õ(1) under Setup 2.6.4 draws. -/
theorem staged_maxRow (hP : Staged P K) (E : EntryLaws M) (c : Fin d → ℝ) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => ‖P.rows K c x‖ := by
  refine (OTilde.sup_of_bounded (fun n α => ((measurable_pi_apply α).comp (measurable_rows P K c n)).norm)
    (staged_row_moments hP E c le_rfl)).mono (fun n => (measurable_rows P K c n).norm.aestronglyMeasurable)
    fun _ x => ?_
  rw [abs_norm]
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α =>
    (norm_norm _).symm.le.trans (norm_le_pi_norm (fun α => ‖P.rows K c x α‖) α)

end TensorEngine.Programs.OuterNG
