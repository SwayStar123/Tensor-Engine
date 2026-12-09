/- Setup 2.6.3's executed rows grow polynomially in the scalars, the draw and the width, so their moments, the draw's
   and those of iid ket rows grow polynomially in the width. -/
import TensorEngine.Proofs.Programs.OuterNG.PolyMoments
import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.OuterRate.Projection

open MeasureTheory Filter Topology ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

/-- A line's register is polynomially bounded in the scalars and the rows before it. -/
private lemma abs_reg_le {k : ℕ} (ℓ : Line M V d k) :
    ∃ B : ℝ, 0 ≤ B ∧ ∃ D : ℕ, ∀ (c : Fin d → ℝ) {n : ℕ} (X : Fin n → Fin (k + k) → ℝ) (α : Fin n),
      |ℓ.reg c X α| ≤ B * (1 + ‖c‖ + ‖X‖) ^ D := by
  obtain ⟨L, p, hp⟩ := ℓ.regular
  let G : ℝ := |ℓ.kernel 0 0 0| + |L|
  refine ⟨1 + G, by positivity, p + 1, fun c n X α => ?_⟩
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos α
  have h1 : 1 ≤ (1 + ‖c‖ + ‖X‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg c, norm_nonneg X])
  have hterm (β : Fin ℓ.order → Fin n) :
      |stepKernel ℓ.step (ℓ.kernel c) (X α) (fun l => X (β l))| ≤ (1 + G) * (1 + ‖c‖ + ‖X‖) ^ (p + 1) := by
    have hz : ‖((c, (X α, fun l => X (β l))) : (Fin d → ℝ) × Slots k ℓ.order)‖ ≤ ‖c‖ + ‖X‖ :=
      norm_prod_le_iff.2 ⟨le_add_of_nonneg_right (norm_nonneg X), norm_prod_le_iff.2
        ⟨(norm_le_pi_norm X α).trans (le_add_of_nonneg_left (norm_nonneg c)),
          (pi_norm_le_iff_of_nonneg (by positivity)).2 fun l =>
            (norm_le_pi_norm X (β l)).trans (le_add_of_nonneg_left (norm_nonneg c))⟩⟩
    have hG : (1 + ‖((c, (X α, fun l => X (β l))) : (Fin d → ℝ) × Slots k ℓ.order)‖) ^ (p + 1) ≤
        (1 + ‖c‖ + ‖X‖) ^ (p + 1) := pow_le_pow_left₀ (by positivity) (by linarith) _
    have hκ : |ℓ.kernel c (X α) (fun l => X (β l))| ≤ (1 + G) * (1 + ‖c‖ + ‖X‖) ^ (p + 1) := calc
      _ ≤ G * (1 + ‖c‖ + ‖X‖) ^ (p + 1) :=
        (hp.growth (c, (X α, fun l => X (β l)))).trans (mul_le_mul_of_nonneg_left hG (by positivity))
      _ ≤ _ := by gcongr; linarith
    rcases ℓ.step with _ | _ | _ <;> simp only [stepKernel]
    · exact hκ
    · exact hκ
    · rw [abs_one]
      exact one_le_mul_of_one_le_of_one_le (by linarith [show 0 ≤ G by positivity]) h1
  calc
    |ℓ.reg c X α| = |∑ β : Fin ℓ.order → Fin n, stepKernel ℓ.step (ℓ.kernel c) (X α) (fun l => X (β l))| /
        (n : ℝ) ^ ℓ.order := by
      rw [Line.reg, abs_div, abs_of_pos (pow_pos hn _)]
    _ ≤ (∑ _β : Fin ℓ.order → Fin n, (1 + G) * (1 + ‖c‖ + ‖X‖) ^ (p + 1)) / (n : ℝ) ^ ℓ.order := by
      gcongr
      exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun β _ => hterm β)
    _ = _ := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul,
        Nat.cast_pow]
      field_simp

/-- A normalized MatMul entry: n terms of size |s| ‖h‖ ‖x‖, scaled by 1/√n ≤ 1. -/
private lemma abs_matMul_le {n : ℕ} (hn : 0 < n) (u : Fin n → ℝ) {b : ℝ} (hu : ∀ j, |u j| ≤ b) :
    |(∑ j, u j) * (1 / Real.sqrt n)| ≤ (n + 1) * b := by
  have hb : 0 ≤ b := (abs_nonneg _).trans (hu ⟨0, hn⟩)
  have hs : |1 / Real.sqrt n| ≤ 1 := by
    rw [abs_of_nonneg (by positivity)]
    exact div_le_one_of_le₀ (Real.one_le_sqrt.2 (by exact_mod_cast hn)) (Real.sqrt_nonneg _)
  calc
    _ ≤ (n * b) * 1 := by
      rw [abs_mul]
      refine mul_le_mul ?_ hs (abs_nonneg _) (by positivity)
      refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => hu j).trans_eq ?_)
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ ≤ _ := by nlinarith

/-- A step's G-var is polynomially bounded in the width, the draw and its register. -/
private lemma abs_stepValue_le (s : PrimitiveStep M V) : ∃ S : ℝ, 0 ≤ S ∧ ∀ {n : ℕ} (x : PrimitiveDraw M V n)
    (h : Fin n → ℝ) (α : Fin n), |stepValue s x h α| ≤ S * ((n + 1) * (‖x‖ * (1 + ‖h‖))) := by
  have hx {n : ℕ} (x : PrimitiveDraw M V n) (w : Fin M) (i j : Fin n) : |blk x.2 w i j| ≤ ‖x‖ :=
    (norm_le_pi_norm x.2 (w, i, j)).trans (norm_snd_le x)
  rcases s with _ | ⟨w, t, σ⟩ | v
  · exact ⟨0, le_rfl, fun x h α => by simp⟩
  · refine ⟨|σ|, abs_nonneg σ, fun {n} x h α => ?_⟩
    have hn : 0 < n := Fin.pos α
    have hterm (a b : ℝ) (ha : |a| ≤ ‖x‖) (j : Fin n) : |σ * h j * a| ≤ |σ| * (‖x‖ * (1 + ‖h‖)) := by
      rw [abs_mul, abs_mul]
      have := (norm_le_pi_norm h j).trans (le_add_of_nonneg_left zero_le_one)
      rw [Real.norm_eq_abs] at this
      calc
        _ ≤ |σ| * (1 + ‖h‖) * ‖x‖ := by gcongr
        _ = _ := by ring
    have hb := abs_matMul_le (b := |σ| * (‖x‖ * (1 + ‖h‖))) hn
    cases t
    · simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
      refine (hb _ fun j => ?_).trans_eq (by ring)
      rw [mul_comm]
      exact hterm _ 0 (hx x w α j) j
    · simp only [stepValue, ↓reduceIte, Ops.linearT_apply]
      exact (hb _ fun j => hterm _ 0 (hx x w j α) j).trans_eq (by ring)
  · refine ⟨1, zero_le_one, fun {n} x h α => ?_⟩
    simp only [stepValue, one_mul]
    have h1 := (norm_le_pi_norm (x.1 α) v).trans ((norm_le_pi_norm x.1 α).trans (norm_fst_le x))
    rw [Real.norm_eq_abs] at h1
    have : ‖x‖ ≤ (n + 1) * (‖x‖ * (1 + ‖h‖)) := calc
      ‖x‖ = ‖x‖ * 1 := (mul_one _).symm
      _ ≤ ‖x‖ * ((n + 1) * (1 + ‖h‖)) := mul_le_mul_of_nonneg_left (one_le_mul_of_one_le_of_one_le
        (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]) (by linarith [norm_nonneg h])) (norm_nonneg x)
      _ = _ := by ring
    exact h1.trans this

/-- One more line keeps the rows polynomially bounded in the scalars, the draw, the rows and the width. -/
private lemma norm_next_le {k : ℕ} (ℓ : Line M V d k) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ D : ℕ, ∀ (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n)
      (X : Fin n → Fin (k + k) → ℝ), ‖ℓ.next c x X‖ ≤ A * ((1 + ‖c‖ + ‖x‖ + ‖X‖) * (n + 1)) ^ D := by
  obtain ⟨B, hB, D₀, hreg⟩ := abs_reg_le ℓ
  obtain ⟨S, hS, hstep⟩ := abs_stepValue_le (M := M) (V := V) ℓ.step
  refine ⟨1 + B + S * (1 + B), by positivity, D₀ + 2, fun c n x X => ?_⟩
  set T := (1 + ‖c‖ + ‖x‖ + ‖X‖) * (n + 1)
  have hc := norm_nonneg c
  have hxn := norm_nonneg x
  have hXn := norm_nonneg X
  have hT : 1 ≤ T := one_le_mul_of_one_le_of_one_le (by linarith) (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)])
  have hT₀ : 0 ≤ T := zero_le_one.trans hT
  have hTD : T ^ D₀ ≤ T ^ (D₀ + 2) := pow_le_pow_right₀ hT (by omega)
  have hT1 : 1 ≤ T ^ D₀ := one_le_pow₀ hT
  have hbase : 1 + ‖c‖ + ‖X‖ ≤ T := by
    nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  have hr (α : Fin n) : |ℓ.reg c X α| ≤ B * T ^ D₀ :=
    (hreg c X α).trans (by gcongr)
  have hrn : ‖ℓ.reg c X‖ ≤ B * T ^ D₀ := (pi_norm_le_iff_of_nonneg (by positivity)).2 fun α => hr α
  have hA : B * T ^ D₀ ≤ (1 + B + S * (1 + B)) * T ^ (D₀ + 2) :=
    (mul_le_mul_of_nonneg_left hTD hB).trans (by gcongr; nlinarith)
  have hX : ‖X‖ ≤ (1 + B + S * (1 + B)) * T ^ (D₀ + 2) := calc
    ‖X‖ ≤ T := by nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    _ ≤ 1 * T ^ (D₀ + 2) := by rw [one_mul]; exact le_self_pow₀ hT (by omega)
    _ ≤ _ := by gcongr; nlinarith
  have hv (α : Fin n) : |stepValue ℓ.step x (ℓ.reg c X) α| ≤ (1 + B + S * (1 + B)) * T ^ (D₀ + 2) := by
    have hnx : (n + 1) * ‖x‖ ≤ T := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    calc
      _ ≤ S * ((n + 1) * (‖x‖ * (1 + ‖ℓ.reg c X‖))) := hstep x _ α
      _ ≤ S * (T * ((1 + B) * T ^ D₀)) := by
        have h1 : 1 + ‖ℓ.reg c X‖ ≤ (1 + B) * T ^ D₀ := calc
          _ ≤ T ^ D₀ + B * T ^ D₀ := add_le_add hT1 hrn
          _ = _ := by ring
        rw [← mul_assoc (n + 1 : ℝ)]
        exact mul_le_mul_of_nonneg_left (mul_le_mul hnx h1 (by positivity) hT₀) hS
      _ = S * (1 + B) * T ^ (D₀ + 1) := by ring
      _ ≤ S * (1 + B) * T ^ (D₀ + 2) := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hT (by omega)) (by positivity)
      _ ≤ _ := by gcongr; linarith
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun α => (pi_norm_le_iff_of_nonneg (by positivity)).2
    fun j => ?_
  rw [Real.norm_eq_abs]
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · rw [Line.next, Fin.append_left]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last]
      exact hv α
    · rw [Fin.snoc_castSucc, ← Real.norm_eq_abs]
      exact ((norm_le_pi_norm (X α) _).trans (norm_le_pi_norm X α)).trans hX
  · rw [Line.next, Fin.append_right]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Fin.snoc_last]
      exact (hr α).trans hA
    · rw [Fin.snoc_castSucc, ← Real.norm_eq_abs]
      exact ((norm_le_pi_norm (X α) _).trans (norm_le_pi_norm X α)).trans hX

/-- Executed rows grow polynomially in the scalars, the draw and the width. -/
private theorem norm_rows_le (P : PrimitiveProgram M V d) (K : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ D : ℕ, ∀ (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n),
      ‖P.rows K c x‖ ≤ A * ((1 + ‖c‖ + ‖x‖) * (n + 1)) ^ D := by
  induction K with
  | zero =>
    exact ⟨0, le_rfl, 0, fun c n x => by
      rw [zero_mul]
      exact (pi_norm_le_iff_of_nonneg le_rfl).2 fun α => (pi_norm_le_iff_of_nonneg le_rfl).2 fun j =>
        Fin.elim0 j⟩
  | succ K ih =>
    obtain ⟨A₀, hA₀, D₀, h₀⟩ := ih
    obtain ⟨A₁, hA₁, D₁, h₁⟩ := norm_next_le (P.line K)
    refine ⟨A₁ * (1 + A₀) ^ D₁, by positivity, (D₀ + 1) * D₁, fun c n x => ?_⟩
    set U := (1 + ‖c‖ + ‖x‖) * (n + 1)
    have hU : 1 ≤ U := one_le_mul_of_one_le_of_one_le (by linarith [norm_nonneg c, norm_nonneg x])
      (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)])
    have hn1 : (n : ℝ) + 1 ≤ U := by
      dsimp only [U]
      nlinarith [norm_nonneg c, norm_nonneg x, (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have hstep : (1 + ‖c‖ + ‖x‖ + ‖P.rows K c x‖) * (n + 1) ≤ (1 + A₀) * U ^ (D₀ + 1) := by
      have hr := h₀ c x
      have hpow : U ≤ U ^ (D₀ + 1) := le_self_pow₀ hU (by omega)
      calc
        _ = U + ‖P.rows K c x‖ * (n + 1) := by ring
        _ ≤ U ^ (D₀ + 1) + A₀ * U ^ D₀ * U := by
          gcongr
        _ = _ := by ring
    rw [rows_succ]
    refine (h₁ c x _).trans ?_
    calc
      _ ≤ A₁ * ((1 + A₀) * U ^ (D₀ + 1)) ^ D₁ := by
        gcongr
      _ = _ := by rw [mul_pow, ← pow_mul]; ring

/-- A row map with pseudo-Lipschitz coordinates has every Lᵖ norm under N(0, I). -/
private theorem eLpNorm_coordPL_ne_top {j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {p : ℝ}
    (hp : 1 ≤ p) : eLpNorm (fun ξ => ‖Φ ξ‖) (ENNReal.ofReal p) (stdPi j) ≠ ∞ := by
  have hp₀ : 0 < p := zero_lt_one.trans_le hp
  have hc : Continuous fun ξ => ‖Φ ξ‖ := hΦ.continuous.norm
  have hint : Integrable (fun ξ => ‖‖Φ ξ‖‖ ^ (ENNReal.ofReal p).toReal) (stdPi j) := by
    rw [ENNReal.toReal_ofReal hp₀.le]
    refine (hΦ.integrable_pow ⌈p⌉₊).mono' (hc.norm.rpow_const fun _ => Or.inr hp₀.le).aestronglyMeasurable
      (Eventually.of_forall fun ξ => ?_)
    have h1 : 1 ≤ 1 + ‖Φ ξ‖ := le_add_of_nonneg_right (norm_nonneg _)
    rw [norm_norm, Real.norm_of_nonneg (by positivity)]
    calc
      ‖Φ ξ‖ ^ p ≤ (1 + ‖Φ ξ‖) ^ p := Real.rpow_le_rpow (norm_nonneg _) (by linarith) hp₀.le
      _ ≤ (1 + ‖Φ ξ‖) ^ (⌈p⌉₊ : ℝ) := Real.rpow_le_rpow_of_exponent_le h1 (Nat.le_ceil p)
      _ = _ := Real.rpow_natCast _ _
  exact ((integrable_norm_rpow_iff hc.aestronglyMeasurable (by simp [hp₀]) ENNReal.ofReal_ne_top).1
    hint).eLpNorm_lt_top.ne

/-- Setup 2.6.3's draws have polynomially growing moments: iid Gaussian entries, polynomially many. -/
theorem polyMoments_draw : PolyMoments (fun n => primitiveLaw M V n) fun _ x => ‖x‖ := by
  have hvec : PolyMoments (fun n => Measure.pi fun _ : Fin n => stdPi V) fun _ x => ‖x‖ :=
    polyMoments_pi (a := 1) (b := 1) (fun n => by simp) (stdPi V) fun _ hp =>
      eLpNorm_coordPL_ne_top (Φ := id) (fun c => ⟨1, 0, Outer.pl_coord c⟩) hp
  have hmat : PolyMoments (fun n => matsLaw M n) fun _ x => ‖x‖ :=
    polyMoments_pi (ι := fun n => Idx M n) (a := M) (b := 2) (fun n => by
      simp only [Idx, Fintype.card_prod, Fintype.card_fin]
      exact Nat.mul_le_mul_left _ (by nlinarith)) (gaussianReal 0 1) fun _ _ => by
      change eLpNorm (fun y => ‖id y‖) _ _ ≠ ∞
      rw [eLpNorm_norm id aestronglyMeasurable_id]
      exact (memLp_id_gaussianReal' _ ENNReal.ofReal_ne_top).eLpNorm_lt_top.ne
  have h₁ := (PolyMoments.comp_iff (ν := fun n => primitiveLaw M V n) (F := fun _ => Prod.fst)
    (fun _ => measurable_fst.aemeasurable) (fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul])
    fun _ => continuous_norm.aestronglyMeasurable).1 hvec
  have h₂ := (PolyMoments.comp_iff (ν := fun n => primitiveLaw M V n) (F := fun _ => Prod.snd)
    (fun _ => measurable_snd.aemeasurable) (fun n => by rw [Measure.map_snd_prod, measure_univ, one_smul])
    fun _ => continuous_norm.aestronglyMeasurable).1 hmat
  refine (h₁.add h₂).mono (fun _ => continuous_norm.aestronglyMeasurable) fun n x => ?_
  rw [abs_norm, abs_of_nonneg (by positivity)]
  exact norm_prod_le_iff.2 ⟨le_add_of_nonneg_right (norm_nonneg _), le_add_of_nonneg_left (norm_nonneg _)⟩

/-- Executed rows have polynomially growing moments under Setup 2.6.3 draws and scalars of polynomial moments. -/
theorem polyMoments_rows (P : PrimitiveProgram M V d) (K : ℕ) {ν : ∀ n, Measure (VectorInput M V d n)}
    [∀ n, IsProbabilityMeasure (ν n)] (hν : ∀ n, (ν n).map Prod.fst = primitiveLaw M V n)
    (hc : PolyMoments ν fun _ x => ‖x.2‖) : PolyMoments ν fun _ x => ‖P.rows K x.2 x.1‖ := by
  obtain ⟨A, hA, D, hrows⟩ := norm_rows_le P K
  have hx := (PolyMoments.comp_iff (F := fun _ => Prod.fst) (fun _ => measurable_fst.aemeasurable) hν
    fun _ => continuous_norm.aestronglyMeasurable).1 polyMoments_draw
  have hZ := (((PolyMoments.const (ν := ν) 1).add hc).add hx).pow
    (fun _ => (by fun_prop : Continuous fun x : VectorInput M V d _ => 1 + ‖x.2‖ + ‖x.1‖).aestronglyMeasurable) D
  refine (hZ.width_mul A D).mono (fun n => (measurable_primitive_rows P K n).norm.aestronglyMeasurable)
    fun n x => ?_
  have hb : 0 ≤ 1 + ‖x.2‖ + ‖x.1‖ := by positivity
  rw [abs_norm, abs_of_nonneg hb, abs_of_nonneg (by positivity), ← mul_pow, mul_comm _ (1 + ‖x.2‖ + ‖x.1‖)]
  exact hrows x.2 x.1

/-- Iid ket rows have polynomially growing moments. -/
theorem polyMoments_ket (P : ScalarProgram M d) (K : ℕ) :
    PolyMoments (fun n => Measure.pi fun _ : Fin n => ketLaw P 0 K) fun _ B => ‖B‖ := by
  have hk := ketRow_coordPL P (K := K)
  have : IsProbabilityMeasure (ketLaw P 0 K) :=
    (Measure.isProbabilityMeasure_map_iff hk.continuous.aemeasurable).2 inferInstance
  refine polyMoments_pi (a := 1) (b := 1) (fun n => by simp) _ fun _ hp => ?_
  rw [ketLaw, eLpNorm_map_measure continuous_norm.aestronglyMeasurable hk.continuous.aemeasurable]
  exact eLpNorm_coordPL_ne_top hk hp

end TensorEngine.Programs.OuterNG
