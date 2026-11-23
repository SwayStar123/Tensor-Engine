import TensorEngine.Proofs.Programs.Outer.Fresh
import TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeSim

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS
open Programs (CvP)
open Programs.Outer (LawConv CoordPL Vanish momA)
open Limits (PLn PseudoLipschitz)

section Probability

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A deterministic convergent sequence converges in probability. -/
private theorem cvp_det {e : ℕ → ℝ} {c : ℝ} (h : Tendsto e atTop (𝓝 c)) :
    CvP μ (fun n _ => e n) c := by
  intro ε hε
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [h.eventually (Metric.ball_mem_nhds c hε)] with n hn
  have he : {_ω : Ω n | ε ≤ |e n - c|} = ∅ := by
    ext ω
    simpa [Real.dist_eq] using hn
  simp [he]

/-- Domination by a variable vanishing in probability. -/
private theorem cvp_zero_of_le {Y Z : ∀ n, Ω n → ℝ} (hZ : CvP μ Z 0)
    (h : ∀ n ω, |Y n ω| ≤ Z n ω) : CvP μ Y 0 :=
  Programs.cvp_zero_of_le_on (G := fun _ => Set.univ) hZ (by simp)
    (Eventually.of_forall fun n ω _ => h n ω)

/-- Cancel a factor whose limit in probability is nonzero. -/
private theorem cvp_of_mul {A X : ∀ n, Ω n → ℝ} {a x : ℝ} (hx : x ≠ 0)
    (hAX : CvP μ (fun n ω => A n ω * X n ω) (a * x)) (hX : CvP μ X x) : CvP μ A a := by
  have hz : CvP μ (fun n ω => |A n ω * X n ω / X n ω - a|) 0 := by
    refine (((hAX.div hX hx).sub (Programs.CvP.const a)).comp (fun t => |t|)
      continuous_abs.continuousAt).congr_lim ?_
    rw [mul_div_cancel_right₀ _ hx, sub_self, abs_zero]
  have hzero : CvP μ (fun n ω => A n ω - a) 0 := by
    refine Programs.cvp_zero_of_le_on (G := fun n => {ω | X n ω ≠ 0}) hz ?_
      (Eventually.of_forall fun n ω hω => ?_)
    · refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hX |x| (abs_pos.2 hx))
        (fun _ => zero_le) (fun n => measure_mono fun ω hω => ?_)
      have h0 : X n ω = 0 := not_not.1 hω
      change |x| ≤ |X n ω - x|
      rw [h0, zero_sub, abs_neg]
    · rw [mul_div_cancel_right₀ _ hω]
  exact ((hzero.add (Programs.CvP.const a)).congr fun n ω => sub_add_cancel _ _).congr_lim (zero_add a)

/-- Rows proportional to tested rows through a vanishing relative coefficient have vanishing moments. -/
private theorem cvp_ratio_moment {w e : ∀ n, Ω n → Fin n → ℝ} {X V : ∀ n, Ω n → ℝ} {γ x m : ℝ}
    {q : ℕ} (hq : q ≠ 0) (hx : x ≠ 0)
    (he : ∀ n ω i, e n ω i * X n ω = w n ω i * (V n ω - γ * X n ω))
    (hw : CvP μ (fun n ω => (∑ i, |w n ω i| ^ q) / n) m) (hX : CvP μ X x) (hV : CvP μ V (γ * x)) :
    CvP μ (fun n ω => (∑ i, |e n ω i| ^ q) / n) 0 := by
  have hc : CvP μ (fun n ω => |V n ω - γ * X n ω| ^ q) 0 := by
    refine ((hV.sub ((Programs.CvP.const γ).mul hX)).comp (fun t => |t| ^ q)
      (continuous_abs.pow q).continuousAt).congr_lim ?_
    rw [sub_self, abs_zero, zero_pow hq]
  have hXq : CvP μ (fun n ω => |X n ω| ^ q) (|x| ^ q) :=
    hX.comp (fun t => |t| ^ q) (continuous_abs.pow q).continuousAt
  refine cvp_of_mul (pow_ne_zero q (abs_ne_zero.2 hx)) ?_ hXq
  refine ((hw.mul hc).congr fun n ω => ?_).congr_lim (by rw [mul_zero, zero_mul])
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, Finset.sum_mul, Finset.sum_mul]
  refine congrArg (fun t : ℝ => t / n) (Finset.sum_congr rfl fun i _ => ?_)
  rw [← mul_pow, ← mul_pow, ← abs_mul, ← abs_mul, he]

end Probability

section Cross

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  {kb k jb j : ℕ} {b : ∀ n, Ω n → Fin n → Fin kb → ℝ} {R : ∀ n, Ω n → Fin n → Fin k → ℝ}
  {Φ : (Fin jb → ℝ) → Fin kb → ℝ} {W : (Fin j → ℝ) → Fin k → ℝ}
  {Q : (Fin kb → ℝ) × (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- Kernel row averages at the rows of a second family converge in mean square with tight moments. -/
private theorem ms_cross (hb : LawConv μ b Φ) (hW : CoordPL W) (hR : LawConv μ R W) (hQ : PLn Q L p) :
    let dev := fun n ω i => (∑ l, Q (b n ω i, R n ω l)) / n - ∫ ξ, Q (b n ω i, W ξ) ∂Programs.stdPi j
    CvP μ (fun n ω => (∑ i, dev n ω i ^ 2) / n) 0 ∧
      ∀ q : ℕ, ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |dev n ω i| ^ q) / n} := by
  intro dev
  have hF := hQ.integral (μ := Programs.stdPi j) hW.continuous.aestronglyMeasurable
    (hW.integrable_pow (p + 1))
  set LF := |L| * ∫ ξ, (1 + 2 * ‖W ξ‖) ^ p ∂Programs.stdPi j
  set F := fun u : Fin kb → ℝ => ∫ ξ, Q (u, W ξ) ∂Programs.stdPi j
  set A := ∫ ξ, (1 + ‖W ξ‖) ^ (p + 1) ∂Programs.stdPi j
  have hA : 0 ≤ A := integral_nonneg fun _ => by positivity
  set K1 := (|Q 0| + |L|) * (A + 1) + (|F 0| + |LF|)
  have hK1 : 0 ≤ K1 := by positivity
  have hpt (n : ℕ) (ω : Ω n) (hm : momA (p + 1) (R n ω) < A + 1) (i : Fin n) :
      |dev n ω i| ≤ K1 * (1 + ‖b n ω i‖) ^ (p + 1) := by
    have h1 : |(∑ l, Q (b n ω i, R n ω l)) / n| ≤
        (|Q 0| + |L|) * (1 + ‖b n ω i‖) ^ (p + 1) * momA (p + 1) (R n ω) := by
      rw [abs_div, Nat.abs_cast, momA, mul_div_assoc', Finset.mul_sum]
      refine div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun l _ => ?_)) (Nat.cast_nonneg n)
      refine (hQ.growth _).trans ?_
      rw [mul_assoc, ← mul_pow]
      gcongr
      exact Programs.Outer.one_add_norm_prod_le _ _
    have h2 : |F (b n ω i)| ≤ (|F 0| + |LF|) * (1 + ‖b n ω i‖) ^ (p + 1) := hF.growth _
    calc |dev n ω i| ≤ _ := abs_sub _ _
      _ ≤ (|Q 0| + |L|) * (1 + ‖b n ω i‖) ^ (p + 1) * (A + 1) +
          (|F 0| + |LF|) * (1 + ‖b n ω i‖) ^ (p + 1) :=
        add_le_add (h1.trans (mul_le_mul_of_nonneg_left hm.le (by positivity))) h2
      _ = _ := by ring
  constructor
  · intro ε hε
    set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ (2 * p + 2 + 1) ∂Programs.stdPi jb
    have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
    set ε0 := min 1 (ε / 2)
    have hε0 : 0 < ε0 := lt_min one_pos (by positivity)
    set ρ := 2 * K1 ^ 2 * (B + 1) / ε
    have hρ : 0 ≤ ρ := by positivity
    have htail : K1 ^ 2 * (B + 1) / (1 + ρ) < ε / 2 := by
      rw [div_lt_div_iff₀ (by linarith) (by norm_num)]
      have : ε * ρ = 2 * K1 ^ 2 * (B + 1) := by
        simp only [ρ]
        field_simp
      nlinarith
    refine ((Programs.Outer.unif_lln hW hR hQ ρ ε0 hε0).union
      ((Programs.Outer.CvP.vanish_gt (hR.momA p)).union
        (Programs.Outer.CvP.vanish_gt (hb.momA (2 * p + 2))))).mono fun n ω hω => ?_
    by_contra hnot
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_exists, not_and, not_le] at hnot
    obtain ⟨hI, hm1, hm2⟩ := hnot
    have hα (i : Fin n) : dev n ω i ^ 2 ≤
        ε0 + K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := by
      have hw : 0 ≤ K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := by positivity
      by_cases hin : ‖b n ω i‖ ≤ ρ
      · have h := hI (b n ω i) hin
        have h1 : ε0 ≤ 1 := min_le_left _ _
        have h0 : dev n ω i ^ 2 ≤ ε0 := by
          rw [← sq_abs]
          nlinarith [abs_nonneg (dev n ω i)]
        linarith
      · have hsq : dev n ω i ^ 2 ≤ K1 ^ 2 * (1 + ‖b n ω i‖) ^ (2 * p + 2) := by
          rw [← sq_abs, show 2 * p + 2 = (p + 1) * 2 by ring, pow_mul, ← mul_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hpt n ω hm1 i) 2
        have hw' := Programs.Outer.tail_weight hρ (not_le.1 hin) (2 * p + 1)
        have : K1 ^ 2 * (1 + ‖b n ω i‖) ^ (2 * p + 2) ≤
            K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) :=
          mul_le_mul_of_nonneg_left hw' (by positivity)
        linarith
    have hms : (∑ i, dev n ω i ^ 2) / n < ε := by
      refine (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hα i)
        (Nat.cast_nonneg n)).trans_lt ?_
      rw [Finset.sum_add_distrib, add_div]
      have hc := Programs.Outer.avg_const_le (n := n) hε0.le
      have he : (∑ i, K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ))) / n =
          K1 ^ 2 * momA (2 * p + 2 + 1) (b n ω) / (1 + ρ) := by
        rw [← Finset.mul_sum, ← Finset.sum_div, momA]
        ring
      rw [he]
      have : K1 ^ 2 * momA (2 * p + 2 + 1) (b n ω) / (1 + ρ) ≤ K1 ^ 2 * (B + 1) / (1 + ρ) := by
        gcongr
      have : ε0 ≤ ε / 2 := min_le_right _ _
      linarith
    have hge : ε ≤ |(∑ i, dev n ω i ^ 2) / n - 0| := hω
    rw [sub_zero, abs_of_nonneg (by positivity)] at hge
    exact absurd hge (not_le.2 hms)
  · intro q
    set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ ((p + 1) * q + 1) ∂Programs.stdPi jb
    refine ⟨K1 ^ q * (B + 1) + 1, ((Programs.Outer.CvP.vanish_gt (hR.momA p)).union
      (Programs.Outer.CvP.vanish_gt (hb.momA ((p + 1) * q)))).mono fun n ω hω => ?_⟩
    by_contra hnot
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hnot
    obtain ⟨hm1, hm2⟩ := hnot
    have hle : (∑ i, |dev n ω i| ^ q) / n ≤ K1 ^ q * momA ((p + 1) * q + 1) (b n ω) := by
      rw [momA, mul_div_assoc', Finset.mul_sum]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      have h1 : (1 : ℝ) ≤ 1 + ‖b n ω i‖ := by linarith [norm_nonneg (b n ω i)]
      calc |dev n ω i| ^ q ≤ (K1 * (1 + ‖b n ω i‖) ^ (p + 1)) ^ q :=
            pow_le_pow_left₀ (abs_nonneg _) (hpt n ω hm1 i) q
        _ = K1 ^ q * (1 + ‖b n ω i‖) ^ ((p + 1) * q) := by rw [mul_pow, ← pow_mul]
        _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h1 (Nat.le_succ _)) (by positivity)
    have hlt : K1 ^ q * momA ((p + 1) * q + 1) (b n ω) ≤ K1 ^ q * (B + 1) :=
      mul_le_mul_of_nonneg_left hm2.le (by positivity)
    have hC : K1 ^ q * (B + 1) + 1 ≤ (∑ i, |dev n ω i| ^ q) / n := hω
    linarith

end Cross

section Drift

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

private theorem plx_abs_pow {r : ℕ} {f : Rows r → ℝ} (hf : Blocks.PLx f) (q : ℕ) :
    Blocks.PLx (fun v => |f v| ^ q) := by
  have habs : Blocks.PLx (fun v => |f v|) :=
    Blocks.PLx.comp_lip (g := fun z : Rows 1 => |z 0|) 1 (fun u u' => by
      rw [one_mul]
      exact (abs_abs_sub_abs_le (u 0) (u' 0)).trans (norm_le_pi_norm (u - u') 0)) (fun _ => hf)
  induction q with
  | zero => simpa only [pow_zero] using Blocks.PLx.const (n := r) 1
  | succ q ih => simpa only [pow_succ] using ih.mul habs

private theorem abs_add_pow_le (x y : ℝ) (q : ℕ) : |x + y| ^ q ≤ 2 ^ q * (|x| ^ q + |y| ^ q) := by
  have h : |x + y| ≤ 2 * max |x| |y| :=
    (abs_add_le x y).trans (by linarith [le_max_left |x| |y|, le_max_right |x| |y|])
  have hx := pow_nonneg (abs_nonneg x) q
  have hy := pow_nonneg (abs_nonneg y) q
  calc
    _ ≤ (2 * max |x| |y|) ^ q := pow_le_pow_left₀ (abs_nonneg _) h q
    _ = 2 ^ q * max |x| |y| ^ q := mul_pow _ _ _
    _ ≤ _ := by
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      rcases max_cases |x| |y| with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> linarith

/-- Mean-square vanishing is stable under sums of rows. -/
private theorem ms_add {e e' : ∀ n, Ω n → Fin n → ℝ}
    (h : CvP μ (fun n ω => (∑ i, e n ω i ^ 2) / n) 0)
    (h' : CvP μ (fun n ω => (∑ i, e' n ω i ^ 2) / n) 0) :
    CvP μ (fun n ω => (∑ i, (e n ω i + e' n ω i) ^ 2) / n) 0 := by
  refine cvp_zero_of_le (((h.add h').comp (fun t => 2 * t) (by fun_prop)).congr_lim (by simp))
    fun n ω => ?_
  rw [abs_of_nonneg (by positivity), ← add_div, ← Finset.sum_add_distrib, mul_div_assoc',
    Finset.mul_sum]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  nlinarith [sq_nonneg (e n ω i - e' n ω i)]

/-- Tight absolute moments are stable under sums of rows. -/
private theorem tight_add {q : ℕ} {e e' : ∀ n, Ω n → Fin n → ℝ}
    (h : ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |e n ω i| ^ q) / n})
    (h' : ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |e' n ω i| ^ q) / n}) :
    ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |e n ω i + e' n ω i| ^ q) / n} := by
  obtain ⟨C,hC⟩ := h
  obtain ⟨C',hC'⟩ := h'
  refine ⟨2 ^ q * (C + C'), (hC.union hC').mono fun n ω hω => ?_⟩
  by_contra hnot
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hnot
  have hle : (∑ i, |e n ω i + e' n ω i| ^ q) / n ≤
      2 ^ q * ((∑ i, |e n ω i| ^ q) / n + (∑ i, |e' n ω i| ^ q) / n) := by
    rw [← add_div, ← Finset.sum_add_distrib, mul_div_assoc', Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => abs_add_pow_le _ _ q)
      (Nat.cast_nonneg n)
  have hlt := mul_lt_mul_of_pos_left (add_lt_add hnot.1 hnot.2) (pow_pos (two_pos : (0 : ℝ) < 2) q)
  have hω' : 2 ^ q * (C + C') ≤ (∑ i, |e n ω i + e' n ω i| ^ q) / n := hω
  linarith

private theorem tight_of_cvp {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) :
    ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ X n ω} :=
  ⟨c + 1, Programs.Outer.CvP.vanish_gt h⟩

variable [∀ n, IsProbabilityMeasure (μ n)] {b : ∀ n, Ω n → Fin n → Rows 2}
  {R : ∀ n, Ω n → Fin n → Rows 3} {W : Rows 3 → Rows 3} {σ τ t c₁ : ℝ}

omit [∀ n, IsProbabilityMeasure (μ n)] in
/-- The conditional standard deviation of the third response converges to the Schur complement root. -/
private theorem spread_limit (hR : LawConv μ R W) (hσ : σ ≠ 0) {s : ℝ}
    (hX : ∫ w, W w 0 ^ 2 ∂Programs.stdPi 3 = σ ^ 2) (hT : ∫ w, W w 0 * W w 2 ∂Programs.stdPi 3 = t)
    (hY : ∫ w, W w 2 ^ 2 ∂Programs.stdPi 3 = s) {A β : ∀ n, Ω n → ℝ}
    (hA : ∀ n ω, A n ω * ((∑ j, R n ω j 0 ^ 2) / n) = ((∑ j, R n ω j 0 * R n ω j 2) / n) ^ 2)
    (hβ : ∀ᶠ n in atTop, ∀ ω, β n ω = Real.sqrt ((∑ j, R n ω j 2 ^ 2) / n - A n ω)) :
    CvP μ β (Real.sqrt (s - (t/σ) ^ 2)) := by
  have c0 (i : Fin 3) := Blocks.PLx.coord (n := 3) i
  have avgR (f : Rows 3 → ℝ) (hf : Blocks.PLx f) :
      CvP μ (fun n ω => (∑ j, f (R n ω j)) / n) (∫ w, f (W w) ∂Programs.stdPi 3) := by
    obtain ⟨L,q,h⟩ := hf
    exact hR f L q h
  have hXn := (avgR (fun u => u 0 ^ 2) (by simpa only [pow_two] using (c0 0).mul (c0 0))).congr_lim hX
  have hTn := (avgR (fun u => u 0 * u 2) ((c0 0).mul (c0 2))).congr_lim hT
  have hYn := (avgR (fun u => u 2 ^ 2) (by simpa only [pow_two] using (c0 2).mul (c0 2))).congr_lim hY
  have hAn : CvP μ A (t ^ 2 / σ ^ 2) := cvp_of_mul (pow_ne_zero 2 hσ)
    (((hTn.comp (fun x => x ^ 2) (by fun_prop)).congr fun n ω => (hA n ω).symm).congr_lim
      (div_mul_cancel₀ _ (pow_ne_zero 2 hσ)).symm) hXn
  refine (((hYn.sub hAn).sqrt).congr_ae (hβ.mono fun n h => ae_of_all _ fun ω => (h ω).symm)).congr_lim ?_
  rw [div_pow]

/-- The drift of the third response is its limiting regression up to rows with vanishing moments. -/
private theorem drift_error (hW : CoordPL W) (hσ : σ ≠ 0)
    (hb : LawConv μ b (fun w : Rows 2 => ![σ * w 0, τ * w 1])) (hR : LawConv μ R W)
    {φ' : ℝ → ℝ} (hφ' : Blocks.PLx (fun z : Rows 1 => φ' (z 0))) {K : Rows 1 → ℝ} (hK : Blocks.PLx K)
    (η : ℝ) {rad : ℝ} (hrad : 0 ≤ rad) {energy : ℝ} (he : energy ≠ 0)
    (hX : ∫ w, W w 0 ^ 2 ∂Programs.stdPi 3 = σ ^ 2) (hT : ∫ w, W w 0 * W w 2 ∂Programs.stdPi 3 = t)
    (hC : ∫ w, W w 1 * W w 2 ∂Programs.stdPi 3 = c₁)
    (hG : ∫ w, (τ * w 1 * φ' (σ * w 0)) ^ 2 ∂Programs.stdPi 2 = energy)
    (hGP : ∫ w, (τ * w 1 * φ' (σ * w 0)) * (σ * w 0) ∂Programs.stdPi 2 = 0)
    {e₁ e₂ m : ∀ n, Ω n → Fin n → ℝ} {U : ∀ n, Ω n → ℝ}
    (h₁ : ∀ n ω i, e₁ n ω i * ((∑ j, R n ω j 0 ^ 2) / n) = b n ω i 0 *
      ((∑ j, R n ω j 0 * R n ω j 2) / n - t/σ^2 * ((∑ j, R n ω j 0 ^ 2) / n)))
    (h₂ : ∀ n ω i, e₂ n ω i * ((∑ j, (b n ω j 1 * φ' (b n ω j 0)) ^ 2) / n) =
      (b n ω i 1 * φ' (b n ω i 0)) * (((∑ j, R n ω j 1 * R n ω j 2) / n - U n ω) -
        c₁/energy * ((∑ j, (b n ω j 1 * φ' (b n ω j 0)) ^ 2) / n)))
    (hU : ∀ n ω, U n ω * ((∑ j, R n ω j 0 ^ 2) / n) =
      ((∑ j, R n ω j 0 * R n ω j 2) / n) * ((∑ j, R n ω j 1 * R n ω j 0) / n))
    (hS : ∀ᶠ n in atTop, ∀ ω, (∑ j, R n ω j 1 * R n ω j 0) / n =
      (∑ i, (b n ω i 1 * φ' (b n ω i 0)) * b n ω i 0) / n)
    (hm : ∀ n ω i, m n ω i = t/σ^2 * b n ω i 0 + e₁ n ω i +
      (b n ω i 1 * φ' (b n ω i 0)) * (c₁ / energy) + e₂ n ω i + η * (n : ℝ)^(-rad) *
        ((∑ j, -K (fun _ => -((b n ω i 1 * φ' (b n ω i 0)) * R n ω j 0)) * R n ω j 2) / n)) :
    let M := fun u : Rows 2 => t/σ^2 * u 0 + (u 1 * φ' (u 0)) * (c₁ / energy) +
      if rad = 0 then η * ∫ w, -K (fun _ => -((u 1 * φ' (u 0)) * W w 0)) * W w 2 ∂Programs.stdPi 3
      else 0
    Blocks.PLx M ∧ CvP μ (fun n ω => (∑ i, (m n ω i - M (b n ω i)) ^ 2) / n) 0 ∧
      ∀ q : ℕ, ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |m n ω i - M (b n ω i)| ^ q) / n} := by
  intro M
  let gate (u : Rows 2) := u 1 * φ' (u 0)
  let Φ (w : Rows 2) : Rows 2 := ![σ * w 0, τ * w 1]
  have hgate : Blocks.PLx gate :=
    (Blocks.PLx.coord 1).mul (Blocks.PLx.comp_pl hφ' (fun _ => Blocks.PLx.coord 0))
  have avgR (f : Rows 3 → ℝ) (hf : Blocks.PLx f) :
      CvP μ (fun n ω => (∑ j, f (R n ω j)) / n) (∫ w, f (W w) ∂Programs.stdPi 3) := by
    obtain ⟨L,q,h⟩ := hf
    exact hR f L q h
  have avgB (f : Rows 2 → ℝ) (hf : Blocks.PLx f) :
      CvP μ (fun n ω => (∑ i, f (b n ω i)) / n) (∫ w, f (Φ w) ∂Programs.stdPi 2) := by
    obtain ⟨L,q,h⟩ := hf
    exact hb f L q h
  have c0 (i : Fin 3) := Blocks.PLx.coord (n := 3) i
  have hXn := (avgR (fun u => u 0 ^ 2) (by simpa only [pow_two] using (c0 0).mul (c0 0))).congr_lim hX
  have hTn := (avgR (fun u => u 0 * u 2) ((c0 0).mul (c0 2))).congr_lim hT
  have hSn := avgR (fun u => u 1 * u 0) ((c0 1).mul (c0 0))
  have hCn := (avgR (fun u => u 1 * u 2) ((c0 1).mul (c0 2))).congr_lim hC
  have hGn := (avgB (fun u => gate u ^ 2) (by simpa only [pow_two] using hgate.mul hgate)).congr_lim hG
  have hGPn := (avgB (fun u => gate u * u 0) (hgate.mul (Blocks.PLx.coord 0))).congr_lim hGP
  have hc₀ : ∫ w, W w 1 * W w 0 ∂Programs.stdPi 3 = 0 :=
    (hSn.congr_ae (hS.mono fun n h => ae_of_all _ h)).unique hGPn
  have hUn : CvP μ U 0 := cvp_of_mul (pow_ne_zero 2 hσ)
    (((hTn.mul hSn).congr fun n ω => (hU n ω).symm).congr_lim (by rw [hc₀, mul_zero, zero_mul])) hXn
  have hVn := (hCn.sub hUn).congr_lim (sub_zero c₁)
  have hE₁ (q : ℕ) (hq : q ≠ 0) : CvP μ (fun n ω => (∑ i, |e₁ n ω i| ^ q) / n) 0 :=
    cvp_ratio_moment hq (pow_ne_zero 2 hσ) h₁
      (avgB (fun u => |u 0| ^ q) (plx_abs_pow (Blocks.PLx.coord 0) q)) hXn
      (hTn.congr_lim (div_mul_cancel₀ t (pow_ne_zero 2 hσ)).symm)
  have hE₂ (q : ℕ) (hq : q ≠ 0) : CvP μ (fun n ω => (∑ i, |e₂ n ω i| ^ q) / n) 0 :=
    cvp_ratio_moment (w := fun n ω i => gate (b n ω i)) hq he h₂
      (avgB (fun u => |gate u| ^ q) (plx_abs_pow hgate q)) hGn
      (hVn.congr_lim (div_mul_cancel₀ c₁ he).symm)
  let Kf (v : Rows (2+3)) : ℝ := -K (fun _ => -((v 1 * φ' (v 0)) * v 2)) * v 4
  have hKf : Blocks.PLx Kf := by
    have hg : Blocks.PLx (fun v : Rows (2+3) => v 1 * φ' (v 0)) :=
      (Blocks.PLx.coord 1).mul (Blocks.PLx.comp_pl hφ' (fun _ => Blocks.PLx.coord 0))
    have hk := Blocks.PLx.comp_pl hK (fun _ : Fin 1 => (hg.mul (Blocks.PLx.coord 2)).const_mul (-1))
    simpa only [Kf, neg_one_mul] using (hk.const_mul (-1)).mul (Blocks.PLx.coord 4)
  let pack : Rows 2 × Rows 3 →+ Rows (2+3) :=
    { toFun := fun x => Fin.append x.1 x.2
      map_zero' := by
        funext j
        refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
          simp only [Fin.append_left, Fin.append_right, Prod.fst_zero, Prod.snd_zero, Pi.zero_apply]
      map_add' := fun x y => Programs.Univ.append_add x.1 y.1 x.2 y.2 }
  obtain ⟨LK,qK,hKpl⟩ := hKf
  have hQ : PLn (fun x : Rows 2 × Rows 3 => Kf (pack x)) |LK| qK :=
    (show PLn Kf LK qK from hKpl).comp_hom pack (fun x => Programs.Univ.norm_append_le x.1 x.2)
  have happ (u : Rows 2) (w : Rows 3) : Kf (pack (u,w)) = -K (fun _ => -(gate u * w 0)) * w 2 := rfl
  obtain ⟨hdev2,hdevq⟩ := ms_cross hb hW hR hQ
  let lim (u : Rows 2) := ∫ ξ, Kf (pack (u, W ξ)) ∂Programs.stdPi 3
  have hlim : Blocks.PLx lim :=
    ⟨_, _, hQ.integral hW.continuous.aestronglyMeasurable (hW.integrable_pow (qK+1))⟩
  let dev (n : ℕ) (ω : Ω n) (i : Fin n) := (∑ l, Kf (pack (b n ω i, R n ω l))) / n - lim (b n ω i)
  let ρ (n : ℕ) := (n : ℝ)^(-rad)
  let ι : ℝ := if rad = 0 then 1 else 0
  have hM : Blocks.PLx M := by
    have h₀ := ((Blocks.PLx.coord (0 : Fin 2)).const_mul (t/σ^2)).add (hgate.mul_const (c₁/energy))
    by_cases h : rad = 0
    · have hfun : M = fun u => t/σ^2 * u 0 + gate u * (c₁/energy) + η * lim u := by
        funext u
        simp only [M, if_pos h]
        rfl
      rw [hfun]
      exact h₀.add (hlim.const_mul η)
    · have hfun : M = fun u => t/σ^2 * u 0 + gate u * (c₁/energy) := by
        funext u
        simp only [M, if_neg h, add_zero]
        rfl
      rw [hfun]
      exact h₀
  have hsplit (n : ℕ) (ω : Ω n) (i : Fin n) : m n ω i - M (b n ω i) =
      (e₁ n ω i + e₂ n ω i) + (η * ρ n * dev n ω i + η * (ρ n - ι) * lim (b n ω i)) := by
    have hmi : m n ω i = t/σ^2 * b n ω i 0 + e₁ n ω i + gate (b n ω i) * (c₁ / energy) + e₂ n ω i +
        η * ρ n * ((∑ l, Kf (pack (b n ω i, R n ω l))) / n) := hm n ω i
    have hMi : M (b n ω i) = t/σ^2 * b n ω i 0 + gate (b n ω i) * (c₁ / energy) +
        ι * (η * lim (b n ω i)) := by
      change _ + (if rad = 0 then η * lim (b n ω i) else 0) = _
      dsimp only [ι]
      split_ifs <;> ring
    rw [hmi, hMi]
    change _ = (e₁ n ω i + e₂ n ω i) + (η * ρ n * ((∑ l, Kf (pack (b n ω i, R n ω l))) / n -
      lim (b n ω i)) + η * (ρ n - ι) * lim (b n ω i))
    ring
  have hρ (n : ℕ) (hn : 0 < n) : 0 ≤ ρ n ∧ ρ n ≤ 1 :=
    ⟨Real.rpow_nonneg (Nat.cast_nonneg n) _, Real.rpow_le_one_of_one_le_of_nonpos
      (by exact_mod_cast hn) (neg_nonpos.2 hrad)⟩
  have hAle (q : ℕ) (n : ℕ) (ω : Ω n) : (∑ i, |η * ρ n * dev n ω i| ^ q) / n ≤
      |η| ^ q * ((∑ i, |dev n ω i| ^ q) / n) := by
    rw [mul_div_assoc', Finset.mul_sum]
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    obtain ⟨h0,h1⟩ := hρ n i.pos
    rw [abs_mul, abs_mul, mul_pow, mul_pow, abs_of_nonneg h0]
    calc
      _ ≤ |η| ^ q * 1 * |dev n ω i| ^ q := by
        gcongr
        exact pow_le_one₀ h0 h1
      _ = _ := by rw [mul_one]
  have hA₂ : CvP μ (fun n ω => (∑ i, (η * ρ n * dev n ω i) ^ 2) / n) 0 := by
    refine cvp_zero_of_le (((Programs.CvP.const (|η| ^ 2)).mul hdev2).congr_lim (mul_zero _))
      fun n ω => ?_
    rw [abs_of_nonneg (by positivity)]
    simpa only [sq_abs] using hAle 2 n ω
  have hAq (q : ℕ) : ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |η * ρ n * dev n ω i| ^ q) / n} := by
    obtain ⟨C,hC⟩ := hdevq q
    refine ⟨|η| ^ q * C + 1, hC.mono fun n ω hω => ?_⟩
    by_contra hnot
    have hlt : (∑ i, |dev n ω i| ^ q) / n ≤ C := (not_le.1 hnot).le
    have hmul := mul_le_mul_of_nonneg_left hlt (pow_nonneg (abs_nonneg η) q)
    have hω' : |η| ^ q * C + 1 ≤ (∑ i, |η * ρ n * dev n ω i| ^ q) / n := hω
    linarith [hAle q n ω]
  have hBq (q : ℕ) (hq : q ≠ 0) :
      CvP μ (fun n ω => (∑ i, |η * (ρ n - ι) * lim (b n ω i)| ^ q) / n) 0 := by
    have hdet : Tendsto (fun n : ℕ => |η| ^ q * |ρ n - ι| ^ q) atTop (𝓝 0) := by
      by_cases h0 : rad = 0
      · have hz : (fun n : ℕ => |η| ^ q * |ρ n - ι| ^ q) = fun _ => 0 := by
          funext n
          simp [ρ, ι, h0, hq]
        rw [hz]
        exact tendsto_const_nhds
      · have hρ0 : Tendsto ρ atTop (𝓝 0) :=
          (tendsto_rpow_neg_atTop (lt_of_le_of_ne hrad (Ne.symm h0))).comp tendsto_natCast_atTop_atTop
        simpa [ι, h0, hq] using (hρ0.abs.pow q).const_mul (|η| ^ q)
    refine (((cvp_det hdet).mul (avgB (fun u => |lim u| ^ q) (plx_abs_pow hlim q))).congr
      fun n ω => ?_).congr_lim (zero_mul _)
    rw [mul_div_assoc', Finset.mul_sum]
    refine congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => ?_)
    rw [abs_mul, abs_mul, mul_pow, mul_pow]
  have sq (e : ∀ n, Ω n → Fin n → ℝ) (h : CvP μ (fun n ω => (∑ i, |e n ω i| ^ 2) / n) 0) :
      CvP μ (fun n ω => (∑ i, e n ω i ^ 2) / n) 0 := h.congr fun n ω => by simp only [sq_abs]
  refine ⟨hM, ?_, fun q => ?_⟩
  · refine (ms_add (ms_add (sq e₁ (hE₁ 2 two_ne_zero)) (sq e₂ (hE₂ 2 two_ne_zero)))
      (ms_add hA₂ (sq _ (hBq 2 two_ne_zero)))).congr fun n ω => ?_
    exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => by rw [hsplit])
  · rcases eq_or_ne q 0 with rfl | hq
    · refine ⟨2, ?_⟩
      have hempty (n : ℕ) : {ω : Ω n | 2 ≤ (∑ i, |m n ω i - M (b n ω i)| ^ 0) / n} = ∅ := by
        ext ω
        have := Programs.Outer.avg_const_le (n := n) (zero_le_one : (0 : ℝ) ≤ 1)
        simp only [pow_zero, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_le]
        linarith
      simp only [Vanish, hempty, measure_empty]
      exact tendsto_const_nhds
    · obtain ⟨C,hC⟩ := tight_add (tight_add (tight_of_cvp (hE₁ q hq)) (tight_of_cvp (hE₂ q hq)))
        (tight_add (hAq q) (tight_of_cvp (hBq q hq)))
      exact ⟨C, by simpa only [hsplit] using hC⟩

end Drift

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private fieldCov from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private initial_pair_ae probe_pre_marginal from TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

/-- The readout coordinate is the scaled upstream derivative of the last hidden layer. -/
private theorem back_coord (a : Fin B) (l : Fin (H+1)) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (i : Fin n) :
    (if l = Fin.last H then z.1 i (Fin.last d)
      else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i) =
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i := by
  split_ifs with h
  · subst h
    have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    rw [Fin.val_last, Nat.sub_self]
    change _ = (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * z.1 i (Fin.last d))
    rw [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero, one_mul]
  · rfl

/-- The upstream normal behind a hidden layer carries the slope energies of the later layers. -/
private theorem reverse_marginal (a : Fin B) (k : Fin H) :
    ∃ r : Fin (H+1), r.val = H-(k.val+1) ∧
      (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r))).map (fun y => y (0,a)) =
        (gaussianReal 0 1).map
          (fun u => Real.sqrt (∏ j ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a j) * u) := by
  classical
  by_cases hk : k.val+1 = H
  · refine ⟨⟨0, Nat.succ_pos H⟩, by simp [hk], ?_⟩
    let X : Matrix (NT.Site 0 B) (Fin 1) ℝ := fun _ _ => 1
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (⟨0, Nat.succ_pos H⟩ : Fin (H+1))) =
        X * X.transpose := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [fieldCov, NT.decayCov, X]
    rw [he, probe_normal_coord (Blocks.posSemidef_mul_transpose X)]
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    simp [X, Finset.Icc_eq_empty_of_lt (show H < k.val+2 by omega)]
  · have hlt : k.val+2 ≤ H := by
      have := k.isLt
      omega
    let t := H-(k.val+2)
    let K := NT.second (NT.backLaw H 0 E.φ E.data 1 t)
    have ht : t+1 < H+1 := by
      dsimp only [t]
      omega
    have hr : t+1 = H-(k.val+1) := by
      dsimp only [t]
      omega
    refine ⟨⟨t+1, ht⟩, hr, ?_⟩
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (⟨t+1, ht⟩ : Fin (H+1))) = K := by
      ext i j
      simp [fieldCov, K, NT.decayCov]
    have hv : K (0,a) (0,a) = ∏ j ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a j := by
      simpa only [K, NT.second, pow_two] using E.backLaw_probe_second a (k.val+2) hlt
    rw [he, probe_normal_coord (E.initial_back_psd a t (Nat.sub_le _ _))]
    exact congrArg (fun s => (gaussianReal 0 1).map (fun y => Real.sqrt s * y)) hv

/-- A hidden preactivation and its scaled upstream derivative are independent centered normals. -/
private theorem init_pair_law (hi : p.InitStable) (a : Fin B) (k : Fin H) (f : Rows 2 → ℝ)
    (hf : Blocks.PLx f) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, f ![preact E.φ E.data (initial p (z n)) (k.val+1) a i,
        (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H-(k.val+1)) a i]) / n) atTop
      (𝓝 (∫ w, f ![E.initDeviation a (k.val+1) * w 0,
        Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m) * w 1] ∂Programs.stdPi 2)) := by
  classical
  obtain ⟨r, hr, hν⟩ := E.reverse_marginal a k
  let b : NT.Site 0 B := (0,a)
  let σ := E.initDeviation a (k.val+1)
  let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m)
  let μ := NT.preLaw 0 E.φ E.data 1 (k.val+1)
  let ν := NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r))
  let N := gaussianReal 0 1
  haveI : IsFiniteMeasure μ := Measure.isFiniteMeasure_map _ _
  haveI : IsFiniteMeasure ν := Measure.isFiniteMeasure_map _ _
  have hμ : μ.map (fun v => v b) = N.map (fun y => σ * y) := probe_pre_marginal E (k.val+1) b
  let g (x : ℝ × ℝ) := f ![x.1, x.2]
  obtain ⟨_, _, hpl⟩ := hf
  have hg : Measurable g := hpl.continuous.measurable.comp (measurable_pi_iff.2 fun j => by
    fin_cases j
    · exact measurable_fst
    · exact measurable_snd)
  let ev (xy : NT.SiteValues 0 B × NT.SiteValues 0 B) : ℝ × ℝ := (xy.1 b, xy.2 b)
  let sc (x : ℝ × ℝ) : ℝ × ℝ := (σ * x.1, τ * x.2)
  have hev : Measurable ev := ((measurable_pi_apply b).comp measurable_fst).prodMk
    ((measurable_pi_apply b).comp measurable_snd)
  have hsc : Measurable sc := (measurable_fst.const_mul σ).prodMk (measurable_snd.const_mul τ)
  have hlaw : (μ.prod ν).map ev = (N.prod N).map sc := by
    have h₁ := Measure.map_prod_map μ ν (measurable_pi_apply b) (measurable_pi_apply b)
    have h₂ := Measure.map_prod_map N N (measurable_const_mul σ) (measurable_const_mul τ)
    exact h₁.symm.trans ((congrArg₂ Measure.prod hμ hν).trans h₂)
  have hlim : (∫ xy, f ![xy.1 b, xy.2 b] ∂μ.prod ν) = ∫ w, f ![σ * w 0, τ * w 1] ∂Programs.stdPi 2 := by
    calc
      _ = ∫ x, g x ∂(μ.prod ν).map ev := (integral_map hev.aemeasurable hg.aestronglyMeasurable).symm
      _ = ∫ x, g (sc x) ∂N.prod N := by
        rw [hlaw]
        exact integral_map hsc.aemeasurable hg.aestronglyMeasurable
      _ = _ := ((measurePreserving_finTwoArrow N).integral_comp' (fun x => g (sc x))).symm
  have hp := initial_pair_ae E p hi a k.succ r f ⟨_, _, hpl⟩
  rw [← hlim]
  filter_upwards [hp] with z hz
  simpa only [Fin.val_succ, hr] using hz

open private probe_replay_forward probe_replay_reverse probeQueryMatrix ProbeRest probeJoin
  probe_join_law probe_operands_measurable probeSquareRow probeDirection probeReverseResponse
  from TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeSim

section Replay

variable {n : ℕ} (a : Fin B) (k : Fin H)

/-- Initial weights away from the reused matrix ignore its entries. -/
private theorem join_off (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) (j : Fin H) (hj : j ≠ k)
    (i s : Fin n) :
    initial p (probeJoin k r A) (.middle j i s) = initial p (probeJoin k r C) (.middle j i s) := by
  simp [initial, Edge.noise, probeJoin, Programs.Univ.join, hj]

/-- The reused initial matrix is the scaled inserted block. -/
private theorem join_cut (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i j : Fin n) :
    initial p (probeJoin k r A) (.middle k i j) =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * A (i,j) := by
  simp [initial, Edge.noise, Edge.layer, probeJoin, Programs.Univ.join]

/-- The forward pass below the reused matrix ignores its entries. -/
private theorem join_prefix (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) :
    preact E.φ E.data (initial p (probeJoin k r A)) k.val a =
      preact E.φ E.data (initial p (probeJoin k r C)) k.val a :=
  E.preact_congr_prefix k.val a (fun _ _ => rfl)
    (fun j hj => join_off p k r A C j (fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)))

/-- The new preactivation is the first query scaled by the incoming norm. -/
private theorem join_forward (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i : Fin n) :
    preact E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a i =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) *
        Real.sqrt (∑ j, E.feature true k.castSucc (initial p (probeJoin k r 0)) j a ^ 2) *
        Soundness.rowLin (probeDirection E p a k r) A i := by
  let x (j : Fin n) := E.feature true k.castSucc (initial p (probeJoin k r 0)) j a
  let c := (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc))
  simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, join_cut, E.join_prefix p a k r A 0]
  change (∑ j, (c * A (i,j)) * x j) = c * Real.sqrt (∑ j, x j ^ 2) * ∑ j, A (i,j) * Soundness.unitDir x j
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hx : x j = Real.sqrt (∑ j, x j ^ 2) * Soundness.unitDir x j := Soundness.eq_sqrt_mul_unitDir x j
  linear_combination (c * A (i,j)) * hx

/-- Matching the first query replays the forward pass and the later upstream rows. -/
private theorem join_replay (r : ProbeRest d n k) {A C : Fin n × Fin n → ℝ}
    (h : Soundness.rowLin (probeDirection E p a k r) A = Soundness.rowLin (probeDirection E p a k r) C) :
    (∀ t, preact E.φ E.data (initial p (probeJoin k r A)) t a =
      preact E.φ E.data (initial p (probeJoin k r C)) t a) ∧
    upstream E.φ E.data (initial p (probeJoin k r A)) (H-(k.val+1)) a =
      upstream E.φ E.data (initial p (probeJoin k r C)) (H-(k.val+1)) a := by
  have hf : preact E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a =
      preact E.φ E.data (initial p (probeJoin k r C)) (k.val+1) a := by
    funext i
    rw [E.join_forward, E.join_forward, h]
  have hpre := probe_replay_forward E (W := initial p (probeJoin k r A))
    (V := initial p (probeJoin k r C)) a k (fun _ _ => rfl) (join_off p k r A C) hf
  refine ⟨hpre, probe_replay_reverse E (W := initial p (probeJoin k r A))
    (V := initial p (probeJoin k r C)) a k (fun _ => rfl) (join_off p k r A C) hpre (H-(k.val+1))
    (fun h => ?_)⟩
  have := k.isLt
  omega

/-- The earlier upstream row is the second query scaled by the initialization. -/
private theorem join_reverse (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i : Fin n) :
    upstream E.φ E.data (initial p (probeJoin k r A)) (H-k.val) a i =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * Soundness.colLin
        (sensitivity E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a) A i := by
  have hk := k.isLt
  have hrev : H-k.val = (H-(k.val+1))+1 := by omega
  have hidx : (⟨H-1-(H-(k.val+1)), by omega⟩ : Fin H) = k := Fin.ext (by
    dsimp only
    omega)
  simp only [hrev, upstream, dif_pos (show H-(k.val+1) < H by omega), Ops.linearT_apply,
    mul_one, hidx, join_cut, show H-(H-(k.val+1)) = k.val+1 by omega,
    Soundness.colLin, LinearMap.coe_mk, AddHom.coe_mk]
  change (∑ j, _) = _ * ∑ j, _
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  change (_ * _) * (_ * _) = _ * (_ * (_ * _))
  ring

/-- The cut matrix answers the first query with the prescribed response. -/
private theorem cut_first (u g : Rows n) (hu : ∑ j, u j ^ 2 = 1) :
    Soundness.rowLin u (probeQueryMatrix u g 0 0) = g := by
  funext i
  change (∑ j, (g i * u j + (0 / ∑ l, (0 : Rows n) l ^ 2) * Soundness.perp u 0 j) * u j) = g i
  calc
    _ = g i * ∑ j, u j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    _ = g i := by rw [hu, mul_one]

/-- The draw whose reused matrix answers only the first query. -/
private def cutDraw (s : ProbeRest d n k × Rows n) : Draw H d n :=
  probeJoin k s.1 (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0)

/-- Removing and reinserting the reused matrix recovers the draw. -/
private theorem join_split (z : Draw H d n) :
    probeJoin k (z.1, fun j => z.2 j.val) (fun ij => z.2 (k,ij)) = z := by
  refine Prod.ext rfl ?_
  funext ⟨j,i,b⟩
  by_cases h : j = k <;> simp [probeJoin, Programs.Univ.join, h]

end Replay

section Past

variable {n : ℕ} (a : Fin B) (k : Fin H)

/-- Law of the past of the reused matrix: the other draws, the first response and the reverse noise. -/
private def pastLaw (d n : ℕ) (k : Fin H) : Measure ((ProbeRest d n k × Rows n) × Rows n) :=
  ((probeRestLaw d n k).prod (Programs.stdG (Fin n))).prod (Programs.stdG (Fin n))

private instance pastLaw_isProbability (d n : ℕ) (k : Fin H) : IsProbabilityMeasure (pastLaw d n k) := by
  dsimp [pastLaw, probeRestLaw, Limits.weightLaw, Programs.stdG]
  infer_instance

/-- Answers of the first two matrix queries on the true draw. -/
private def trueQueries (x : ProbeRest d n k × (Fin n × Fin n → ℝ)) :
    (ProbeRest d n k × Rows n) × Rows n :=
  ((x.1, Soundness.rowLin (probeDirection E p a k x.1) x.2), Soundness.colLin
    (sensitivity E.φ E.data (initial p (probeJoin k x.1 x.2)) (k.val+1) a) x.2)

/-- Answers of the first two queries rebuilt from the past. -/
private def simQueries (D : ProbeRest d n k × Rows n → Rows n)
    (s : (ProbeRest d n k × Rows n) × Rows n) : (ProbeRest d n k × Rows n) × Rows n :=
  (s.1, Soundness.lawVec (probeDirection E p a k s.1.1) s.1.2 (D s.1) s.2)

private theorem measurable_direction : Measurable (probeDirection E p a k (n := n)) :=
  measurable_pi_iff.2 (Soundness.measurable_unitDir (fun i =>
    E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p k.val a i).comp
      ((probe_join_law d n k).measurable.comp (measurable_id.prodMk measurable_const)))))

private theorem measurable_simQueries {D : ProbeRest d n k × Rows n → Rows n} (hD : Measurable D) :
    Measurable (E.simQueries p a k D) :=
  measurable_fst.prodMk (Soundness.measurable_lawVec
    ((E.measurable_direction p a k).comp (measurable_fst.comp measurable_fst))
    (measurable_snd.comp measurable_fst) (hD.comp measurable_fst) measurable_snd)

/-- Replay data of one reused hidden matrix at one width. -/
private structure ReplayAt (η e : ℝ) (n : ℕ) (D : ProbeRest d n k × Rows n → Rows n)
    (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n) : Prop where
  mD : Measurable D
  mY : Measurable Y
  spec : ∀ r A,
    let z := probeJoin k r A
    let d₀ := sensitivity E.φ E.data (initial p z) (k.val+1) a
    D (r, Soundness.rowLin (probeDirection E p a k r) A) = d₀ ∧
    Y ((r, Soundness.rowLin (probeDirection E p a k r) A), Soundness.colLin d₀ A) =
      fun i => E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i a / η^e
  mTrue : Measurable (E.trueQueries p a k (n := n))
  past : 0 < n → ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n))).map (E.trueQueries p a k) =
    (pastLaw d n k).map (E.simQueries p a k D)
  mSample : Measurable (E.probeColumnSample p a a k.succ false η e (n := n))
  mSim : Measurable (E.probeSquareSim p a k η e D Y)
  law : 0 < n → (primitiveLaw H (d+1) n).map (E.probeColumnSample p a a k.succ false η e) =
    (probeNoiseLaw d n k).map (E.probeSquareSim p a k η e D Y)

/-- The two exposed queries of a reused hidden matrix can be replayed at every width. -/
private theorem replay_at (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (η e : ℝ) (n : ℕ) :
    ∃ (D : ProbeRest d n k × Rows n → Rows n) (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n),
      E.ReplayAt p a k η e n D Y := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have h0 {X : Type} [MeasurableSpace X] {m : ℕ} (f : X → Fin 0 → Rows m) : Measurable f :=
      measurable_pi_iff.2 fun i => i.elim0
    refine ⟨fun _ => 0, fun _ => 0, measurable_const, measurable_const,
      fun r A => ⟨Subsingleton.elim _ _, Subsingleton.elim _ _⟩, ?_, fun h => absurd h (lt_irrefl 0),
      h0 _, h0 _, fun h => absurd h (lt_irrefl 0)⟩
    exact (measurable_fst.prodMk (measurable_pi_iff.2 fun i => i.elim0)).prodMk
      (measurable_pi_iff.2 fun i => i.elim0)
  obtain ⟨D,Y,hD,hY,replay,queries,hsample,hsim,simLaw⟩ :=
    E.probe_hidden_queries p hi hg hb a a k η e hn
  let u := probeDirection E p a k (n := n)
  let d₀ (z : Draw H d n) := sensitivity E.φ E.data (initial p z) (k.val+1) a
  let y (z : Draw H d n) (i : Fin n) :=
    E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i a / η^e
  have hj := (probe_join_law d n k).measurable
  have hu : Measurable u := E.measurable_direction p a k
  obtain ⟨hd,hy⟩ := probe_operands_measurable E p hi hg hb a a k η hn
  have hy' : Measurable y := measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp hy).div_const _
  have hd' := hd.comp hj
  have hu' : Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => u s.1) := hu.comp measurable_fst
  have hA (i j : Fin n) : Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => s.2 (i,j)) :=
    (measurable_pi_apply (i,j)).comp measurable_snd
  have htrue : Measurable (E.trueQueries p a k (n := n)) := by
    refine (measurable_fst.prodMk (measurable_pi_iff.2 (fun i => ?_))).prodMk
      (measurable_pi_iff.2 (fun j => ?_))
    · change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => ∑ j, s.2 (i,j) * u s.1 j)
      exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp hu')
    · change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) =>
        ∑ i, s.2 (i,j) * d₀ (probeJoin k s.1 s.2) i)
      exact Finset.measurable_sum _ fun i _ => (hA i j).mul ((measurable_pi_apply i).comp hd')
  let obs (s : ProbeRest d n k × (Fin n × Fin n → ℝ)) :=
    (E.trueQueries p a k s, Soundness.rowLin (y (probeJoin k s.1 s.2)) s.2)
  let sim (q : ProbeNoise d n k) :=
    let t := E.simQueries p a k D q.1
    let x := Y t
    (t, fun i => (∑ j, u q.1.1.1 j * x j) * q.1.1.2 i +
      Soundness.lawVec (Soundness.unitDir (D q.1.1)) q.1.2 (Soundness.perp (u q.1.1.1) x) q.2 i)
  have hobs : Measurable obs := by
    refine htrue.prodMk (measurable_pi_iff.2 (fun i => ?_))
    change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) =>
      ∑ j, s.2 (i,j) * y (probeJoin k s.1 s.2) j)
    exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp (hy'.comp hj))
  have hsq := E.measurable_simQueries p a k hD
  have hsimF : Measurable sim := by
    have hs : Measurable (fun q : ProbeNoise d n k => q.1.1) := measurable_fst.comp measurable_fst
    have h₁ := hu.comp (measurable_fst.comp hs)
    have ht : Measurable (fun q : ProbeNoise d n k => E.simQueries p a k D q.1) := hsq.comp measurable_fst
    have hx := hY.comp ht
    have hout := Soundness.measurable_lawVec ((Soundness.measurable_unitDir_Y hD).comp hs)
      (measurable_snd.comp measurable_fst) (Soundness.measurable_perp h₁ hx) measurable_snd
    refine ht.prodMk (measurable_pi_iff.2 fun i => ?_)
    exact ((Finset.measurable_sum _ fun j _ => (((measurable_pi_apply j).comp h₁).mul
      ((measurable_pi_apply j).comp hx))).mul ((measurable_pi_apply i).comp (measurable_snd.comp hs))).add
      ((measurable_pi_apply i).comp hout)
  have hq : ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n))).map obs =
      (probeNoiseLaw d n k).map sim := queries
  refine ⟨D,Y,hD,hY,replay,htrue,fun _ => ?_,hsample,hsim,fun _ => simLaw⟩
  have h := congrArg (Measure.map Prod.fst) hq
  rw [Measure.map_map measurable_fst hobs, Measure.map_map measurable_fst hsimF] at h
  refine h.trans ?_
  change ((pastLaw d n k).prod (Programs.stdG (Fin n))).map (E.simQueries p a k D ∘ Prod.fst) = _
  rw [← Measure.map_map hsq measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]

variable {a k} {η e : ℝ} {D : ∀ n, ProbeRest d n k × Rows n → Rows n}
  {Y : ∀ n, (ProbeRest d n k × Rows n) × Rows n → Rows n}

/-- An almost sure width limit of a functional of the two queries holds in probability on the past. -/
private theorem transfer_past (hR : ∀ n, E.ReplayAt p a k η e n (D n) (Y n))
    (Ψ : ∀ n, (ProbeRest d n k × Rows n) × Rows n → ℝ) (hΨ : ∀ n, Measurable (Ψ n))
    (T : Observable H d) (L : ℝ)
    (hT : ∀ n, 0 < n → ∀ x, Ψ n (E.trueQueries p a k x) = T n (probeJoin k x.1 x.2))
    (hlim : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => T n (z n)) atTop (𝓝 L)) :
    CvP (fun n => pastLaw d n k) (fun n s => Ψ n (E.simQueries p a k (D n) s)) L := by
  intro ε hε
  let bad (n : ℕ) := {t : (ProbeRest d n k × Rows n) × Rows n | ε ≤ |Ψ n t - L|}
  have hbad (n : ℕ) : MeasurableSet (bad n) :=
    measurableSet_le measurable_const ((hΨ n).sub_const L).abs
  let split {n : ℕ} (z : Draw H d n) : ProbeRest d n k × (Fin n × Fin n → ℝ) :=
    ((z.1, fun j => z.2 j.val), fun ij => z.2 (k,ij))
  have hsplit (n : ℕ) : Measurable (split (n := n)) := by
    dsimp only [split]
    fun_prop
  have hjoin {n : ℕ} (z : Draw H d n) : probeJoin k (split z).1 (split z).2 = z := join_split k z
  let S (n : ℕ) : Set (Draw H d n) := (fun z => E.trueQueries p a k (split z)) ⁻¹' bad n
  have hS (n : ℕ) : MeasurableSet (S n) := ((hR n).mTrue.comp (hsplit n)) (hbad n)
  have hw : Tendsto (fun n => primitiveLaw H (d+1) n (S n)) atTop (𝓝 0) := by
    apply ProgramsAS.tendsto_zero_of_ae_eventually (widthLaw H d) (fun n z => z n)
      (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
      (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq) hS
    filter_upwards [hlim] with z hz
    filter_upwards [Metric.tendsto_nhds.mp hz ε hε, eventually_gt_atTop 0] with n hn hpos
    change ¬ ε ≤ |Ψ n (E.trueQueries p a k (split (z n))) - L|
    rw [hT n hpos, hjoin]
    exact not_le.mpr (by simpa only [Real.dist_eq] using hn)
  refine hw.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hpre : (fun x : ProbeRest d n k × (Fin n × Fin n → ℝ) => probeJoin k x.1 x.2) ⁻¹' S n =
      E.trueQueries p a k ⁻¹' bad n := by
    ext x
    change ε ≤ |Ψ n (E.trueQueries p a k (split (probeJoin k x.1 x.2))) - L| ↔
      ε ≤ |Ψ n (E.trueQueries p a k x) - L|
    rw [hT n hn, hT n hn, hjoin]
  rw [← (probe_join_law d n k).map_eq, Measure.map_apply (probe_join_law d n k).measurable (hS n),
    hpre, ← Measure.map_apply (hR n).mTrue (hbad n), (hR n).past hn,
    Measure.map_apply (E.measurable_simQueries p a k (hR n).mD) (hbad n)]
  rfl

end Past

section Rows

variable {n : ℕ} (a : Fin B) (k : Fin H)

/-- Initial preactivation and scaled upstream derivative behind the reused matrix. -/
private def baseRow (s : ProbeRest d n k × Rows n) (i : Fin n) : Rows 2 :=
  let z := E.cutDraw p a k s
  ![preact E.φ E.data (initial p z) (k.val+1) a i,
    if k.succ = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-k.succ.val) a i]

/-- Old feature, scaled upstream derivative and new feature entering the reused matrix. -/
private def inRow (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n)
    (t : (ProbeRest d n k × Rows n) × Rows n) (j : Fin n) : Rows 3 :=
  ![E.feature true k.castSucc (initial p (E.cutDraw p a k t.1)) j a,
    (n : ℝ)^p.outInit * ((n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * t.2 j), Y t j]

private theorem measurable_cutDraw : Measurable (E.cutDraw p a k (n := n)) := by
  have hu := (E.measurable_direction p a k (n := n)).comp
    (measurable_fst : Measurable (Prod.fst : ProbeRest d n k × Rows n → _))
  refine (probe_join_law d n k).measurable.comp (measurable_fst.prodMk (measurable_pi_iff.2 fun ij => ?_))
  have hp := (measurable_pi_apply ij.2).comp (Soundness.measurable_perp hu
    (measurable_const : Measurable fun _ : ProbeRest d n k × Rows n => (0 : Rows n)))
  exact (((measurable_pi_apply ij.1).comp measurable_snd).mul ((measurable_pi_apply ij.2).comp hu)).add
    (measurable_const.mul hp)

private theorem measurable_baseRow (hi : p.InitStable) : Measurable (E.baseRow p a k (n := n)) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact measurable_pi_iff.2 fun i => i.elim0
  have hz := E.measurable_cutDraw p a k (n := n)
  obtain ⟨P,K,loc,hP⟩ := E.initial_field_program p hi
  let j : BPIndex H B := (.inr ⟨H-k.succ.val, by omega⟩,(0,a))
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun c => ?_
  fin_cases c
  · exact (E.measurable_initial_preact p (k.val+1) a i).comp hz
  · dsimp only [baseRow, Matrix.cons_val_one, Matrix.cons_val_zero]
    split
    · exact ((measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply i).comp measurable_fst)).comp hz
    · have hm : Measurable (fun t => P.rows K 0 (E.cutDraw p a k t) i (loc j)) :=
        (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
          ((Programs.OuterRate.measurable_primitive_rows P K n).comp (hz.prodMk measurable_const)))
      convert hm using 1
      exact funext fun t => (hP n hn (E.cutDraw p a k t) i j).symm

private theorem measurable_inRow {Y : (ProbeRest d n k × Rows n) × Rows n → Rows n} (hY : Measurable Y) :
    Measurable (E.inRow p a k Y) := by
  refine measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun c => ?_
  fin_cases c
  · exact E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p k.val a j).comp
      ((E.measurable_cutDraw p a k).comp measurable_fst))
  · exact (((measurable_pi_apply j).comp measurable_snd).const_mul _).const_mul _
  · exact (measurable_pi_apply j).comp hY

variable {a k}

/-- The cut draw replays the forward pass and the later upstream rows of the true draw. -/
private theorem cut_replay (hn : 0 < n) (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) :
    let s := (r, Soundness.rowLin (probeDirection E p a k r) A)
    (∀ t, preact E.φ E.data (initial p (E.cutDraw p a k s)) t a =
      preact E.φ E.data (initial p (probeJoin k r A)) t a) ∧
    upstream E.φ E.data (initial p (E.cutDraw p a k s)) (H-(k.val+1)) a =
      upstream E.φ E.data (initial p (probeJoin k r A)) (H-(k.val+1)) a :=
  E.join_replay p a k r (cut_first _ _ (Soundness.sum_sq_unitDir hn _))

end Rows

section Laws

variable {a : Fin B} {k : Fin H} {η e : ℝ} {D : ∀ n, ProbeRest d n k × Rows n → Rows n}
  {Y : ∀ n, (ProbeRest d n k × Rows n) × Rows n → Rows n}

/-- The simulated new-layer rows keep their independent Gaussian initialization law. -/
private theorem base_law (hi : p.InitStable) (hR : ∀ n, E.ReplayAt p a k η e n (D n) (Y n)) :
    LawConv (fun n => pastLaw d n k) (fun _ s i => E.baseRow p a k s.1 i)
      (fun w : Rows 2 => ![E.initDeviation a (k.val+1) * w 0,
        Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m) * w 1]) := by
  intro f L q hf
  have hfm : Measurable f := hf.continuous.measurable
  refine E.transfer_past p hR (fun n t => (∑ i, f (E.baseRow p a k t.1 i)) / n)
    (fun n => (Finset.measurable_sum _ fun i _ => hfm.comp ((measurable_pi_apply i).comp
      ((E.measurable_baseRow p a k hi).comp measurable_fst))).div_const _)
    (fun n z => (∑ i, f ![preact E.φ E.data (initial p z) (k.val+1) a i,
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-(k.val+1)) a i]) / n) _
    (fun n hn x => ?_) (E.init_pair_law p hi a k f ⟨L,q,hf⟩)
  obtain ⟨hpre,hup⟩ := E.cut_replay p hn x.1 x.2
  refine congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => congrArg f ?_)
  funext c
  fin_cases c
  · exact congrFun (hpre (k.val+1)) i
  · exact (E.back_coord p a k.succ hn _ i).trans (congrArg (fun v : Rows n => (n : ℝ)^p.outInit * v i) hup)

/-- The simulated incoming rows keep the empirical law of the true incoming rows. -/
private theorem in_law (hR : ∀ n, E.ReplayAt p a k η e n (D n) (Y n)) {W : Rows 3 → Rows 3}
    (hin : ∀ G : Rows 3 → ℝ, Blocks.PLx G → ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ j, G ![E.feature true k.castSucc (initial p (z n)) j a,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H - k.val) a j,
          E.feature true k.castSucc (E.weights p (singleProbe a η) 1 (z n)) j a / η^e]) / n) atTop
        (𝓝 (∫ w, G (W w) ∂Programs.stdPi 3))) :
    LawConv (fun n => pastLaw d n k)
      (fun n s j => E.inRow p a k (Y n) (E.simQueries p a k (D n) s) j) W := by
  intro G L q hG
  have hGm : Measurable G := hG.continuous.measurable
  refine E.transfer_past p hR (fun n t => (∑ j, G (E.inRow p a k (Y n) t j)) / n)
    (fun n => (Finset.measurable_sum _ fun j _ => hGm.comp ((measurable_pi_apply j).comp
      (E.measurable_inRow p a k (hR n).mY))).div_const _)
    (fun n z => (∑ j, G ![E.feature true k.castSucc (initial p z) j a,
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H - k.val) a j,
      E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j a / η^e]) / n)
    (∫ w, G (W w) ∂Programs.stdPi 3) (fun n hn x => ?_) (hin G ⟨L,q,hG⟩)
  obtain ⟨hpre,-⟩ := E.cut_replay p hn x.1 x.2
  refine congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun j _ => congrArg G ?_)
  funext c
  fin_cases c
  · exact congrArg E.φ (congrFun (hpre k.val) j)
  · exact congrArg (fun v : ℝ => (n : ℝ)^p.outInit * v) (E.join_reverse p a k x.1 x.2 j).symm
  · exact congrFun ((hR n).spec x.1 x.2).2 j

end Laws

section Sim

variable {n : ℕ} (a : Fin B) (k : Fin H) (η e : ℝ) (D : ProbeRest d n k × Rows n → Rows n)
  (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n)

/-- Mean of the simulated third response given the past. -/
private def simDrift (s : (ProbeRest d n k × Rows n) × Rows n) (i : Fin n) : ℝ :=
  let l := k.succ.castSucc
  let u := probeDirection E p a k s.1.1
  let d₀ := D s.1
  let t := E.simQueries p a k D s
  let y := Y t
  let S := ∑ j, d₀ j ^ 2
  (n : ℝ)^(-(p.a l+p.b l)) * ((∑ j, u j * y j) * s.1.2 i +
      (if S = 0 then Soundness.unitDir d₀ i * ∑ j, s.2 j * Soundness.perp u y j
        else d₀ i * (∑ j, t.2 j * Soundness.perp u y j) / S)) -
    η * (n : ℝ)^(-(p.a l+p.c l)) * ∑ j, E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) *
      jacobian E.φ E.data (initial p (E.cutDraw p a k s.1)) a (.middle k i j))) * y j

/-- Conditional standard deviation of the simulated third response. -/
private def simSpread (s : (ProbeRest d n k × Rows n) × Rows n) : ℝ :=
  let u := probeDirection E p a k s.1.1
  let y := Y (E.simQueries p a k D s)
  (n : ℝ)^(-(p.a k.succ.castSucc+p.b k.succ.castSucc)) *
    Real.sqrt ((∑ j, y j ^ 2) - (∑ j, u j * y j) ^ 2)

/-- Read the sample row from the base row and the third response. -/
private def postRow (w : Rows 3) : Rows 4 := ![E.φ (w 0), w 1, w 2, w 2 - E.φ (w 0) / η^e]

/-- The simulated sample row is the base row followed by drift plus projected fresh noise. -/
private theorem sim_row (q : ProbeNoise d n k) (i : Fin n) :
    E.probeSquareSim p a k η e D Y q i = E.postRow η e (Fin.snoc (α := fun _ => ℝ)
      (E.baseRow p a k q.1.1 i) (E.simDrift p a k η D Y q.1 i + E.simSpread p a k D Y q.1 *
        (q.2 i - Soundness.unitDir (D q.1.1) i * ∑ l, Soundness.unitDir (D q.1.1) l * q.2 l))) := by
  have key (c A m v z o w : ℝ) :
      c * (A + (m + v * z)) - o - w = (c * (A + m) - o + c * v * z) - w := by ring
  funext c
  fin_cases c
  · rfl
  · rfl
  · exact sub_left_injective (key _ _ _ _ _ _ 0)
  · exact key _ _ _ _ _ _ _

end Sim

section Algebra

variable {n : ℕ} {a : Fin B} {k : Fin H} {η e : ℝ} {D : ProbeRest d n k × Rows n → Rows n}
  {Y : (ProbeRest d n k × Rows n) × Rows n → Rows n}

/-- The reverse query keeps the adjoint pairing with the first response. -/
private theorem lawVec_dot (u g y ζ : Rows n) (hu : ∑ j, u j ^ 2 = 1) :
    ∑ j, Soundness.lawVec u g y ζ j * u j = ∑ i, g i * y i := by
  let A := ∑ i, g i * y i
  let C := ∑ l, u l * ζ l
  let r := Real.sqrt (∑ i, y i ^ 2)
  have h (j : Fin n) : Soundness.lawVec u g y ζ j * u j = A * u j ^ 2 + r * (ζ j * u j) - r * C * u j ^ 2 := by
    change (u j * A + r * (ζ j - u j * C)) * u j = _
    ring
  have hC : ∑ j, ζ j * u j = C := Finset.sum_congr rfl fun _ _ => mul_comm _ _
  rw [Finset.sum_congr rfl fun j _ => h j, Finset.sum_sub_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, hu, hC]
  ring

/-- The replayed reverse operand is the sensitivity of the cut draw. -/
private theorem cut_sens (hR : E.ReplayAt p a k η e n D Y) (hn : 0 < n) (s : ProbeRest d n k × Rows n) :
    D s = sensitivity E.φ E.data (initial p (E.cutDraw p a k s)) (k.val+1) a := by
  have h := (hR.spec s.1 (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0)).1
  have hc : Soundness.rowLin (probeDirection E p a k s.1)
      (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0) = s.2 :=
    cut_first _ _ (Soundness.sum_sq_unitDir hn _)
  rw [hc] at h
  exact h

/-- The cut draw's new preactivation is the first response scaled by the incoming norm. -/
private theorem cut_forward (hn : 0 < n) (s : ProbeRest d n k × Rows n) :
    let x := fun j => E.feature true k.castSucc (initial p (E.cutDraw p a k s)) j a
    probeDirection E p a k s.1 = Soundness.unitDir x ∧
      ∀ i, preact E.φ E.data (initial p (E.cutDraw p a k s)) (k.val+1) a i =
        (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * Real.sqrt (∑ j, x j ^ 2) * s.2 i := by
  intro x
  have hx : (fun j => E.feature true k.castSucc (initial p (probeJoin k s.1 0)) j a) = x :=
    funext fun j => congrArg E.φ (congrFun (E.join_prefix p a k s.1 0 _) j)
  refine ⟨congrArg Soundness.unitDir hx, fun i => ?_⟩
  have h := E.join_forward p a k s.1 (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0) i
  have hc : Soundness.rowLin (probeDirection E p a k s.1)
      (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0) = s.2 :=
    cut_first _ _ (Soundness.sum_sq_unitDir hn _)
  rw [hc] at h
  rw [← hx]
  exact h

/-- Algebra of the simulated drift and spread at one width. -/
private theorem sim_algebra (hi : p.InitStable) (hg : p.InitFaithful)
    (hR : E.ReplayAt p a k η e n D Y) (hn : 0 < n) (s : (ProbeRest d n k × Rows n) × Rows n)
    (γ₁ γ₂ : ℝ) :
    let l := k.succ.castSucc
    let c := (n : ℝ)^(-(p.a l+p.b l))
    let u := probeDirection E p a k s.1.1
    let t := E.simQueries p a k D s
    let R := fun j => E.inRow p a k Y t j
    let b := fun i => E.baseRow p a k s.1 i
    let gate := fun i => b i 1 * deriv E.φ (b i 0)
    let uy := ∑ j, u j * R j 2
    let X := (∑ j, R j 0 ^ 2) / n
    let T := (∑ j, R j 0 * R j 2) / n
    let S := (∑ j, R j 1 * R j 0) / n
    let C := (∑ j, R j 1 * R j 2) / n
    let G := (∑ j, gate j ^ 2) / n
    let U := uy * (∑ j, R j 1 * u j) / n
    let Sd := ∑ j, D s.1 j ^ 2
    let mr := fun i => if Sd = 0 then Soundness.unitDir (D s.1) i * ∑ j, s.2 j * Soundness.perp u (Y t) j
      else D s.1 i * (∑ j, t.2 j * Soundness.perp u (Y t) j) / Sd
    (∀ i, (c * uy * s.1.2 i - γ₁ * b i 0) * X = b i 0 * (T - γ₁ * X)) ∧
    (∀ i, (c * mr i - gate i * γ₂) * G = gate i * ((C - U) - γ₂ * G)) ∧
    U * X = T * S ∧ S = (∑ i, gate i * b i 0) / n ∧ uy ^ 2 / n * X = T ^ 2 ∧
    (∀ i, E.simDrift p a k η D Y s i = γ₁ * b i 0 + (c * uy * s.1.2 i - γ₁ * b i 0) + gate i * γ₂ +
      (c * mr i - gate i * γ₂) + η * (n : ℝ)^(-p.radius l) *
        ((∑ j, -E.Q l 0 (fun _ => -(gate i * R j 0)) * R j 2) / n)) ∧
    E.simSpread p a k D Y s = Real.sqrt ((∑ j, R j 2 ^ 2) / n - uy ^ 2 / n) := by
  intro l c u t R b gate uy X T S C G U Sd mr
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  let x := fun j => E.feature true k.castSucc (initial p (E.cutDraw p a k s.1)) j a
  let N := Real.sqrt (∑ j, x j ^ 2)
  let N₀ := (n : ℝ)^p.outInit
  obtain ⟨hu,hpre⟩ := E.cut_forward p hn s.1
  have hu1 : ∑ j, u j ^ 2 = 1 := Soundness.sum_sq_unitDir hn _
  have hxu (j : Fin n) : R j 0 = N * u j :=
    (Soundness.eq_sqrt_mul_unitDir x j).trans (congrArg (fun v : Rows n => N * v j) hu.symm)
  have hN : (∑ j, R j 0 ^ 2) = N ^ 2 :=
    (Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (x j))).symm
  have hb0 (i : Fin n) : b i 0 = c * N * s.1.2 i := hpre i
  have hXY : (∑ j, R j 0 * R j 2) = N * uy := by
    change _ = N * ∑ j, u j * R j 2
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [hxu j, mul_assoc]
  have hR1x : (∑ j, R j 1 * R j 0) = N * ∑ j, R j 1 * u j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by
      rw [hxu j]
      ring
  have hD : D s.1 = sensitivity E.φ E.data (initial p (E.cutDraw p a k s.1)) (k.val+1) a :=
    E.cut_sens p hR hn s.1
  have hgate (i : Fin n) : gate i = N₀ * D s.1 i := by
    have hb1 : b i 1 = N₀ * upstream E.φ E.data (initial p (E.cutDraw p a k s.1)) (H-(k.val+1)) a i :=
      E.back_coord p a k.succ hn _ i
    change b i 1 * deriv E.φ (preact E.φ E.data (initial p (E.cutDraw p a k s.1)) (k.val+1) a i) = _
    rw [hb1, hD, sensitivity]
    ring
  have hG : G = N₀ ^ 2 * Sd / n := by
    change (∑ j, gate j ^ 2) / n = N₀ ^ 2 * (∑ j, D s.1 j ^ 2) / n
    rw [Finset.mul_sum]
    exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun j _ => by
      rw [hgate j]
      ring)
  have hR1 (j : Fin n) : R j 1 = N₀ * (c * t.2 j) := rfl
  have hvu : ∑ j, t.2 j * u j = ∑ i, s.1.2 i * D s.1 i := lawVec_dot u s.1.2 (D s.1) s.2 hu1
  refine ⟨fun i => ?_, fun i => ?_, ?_, ?_, ?_, fun i => ?_, ?_⟩
  · change (c * uy * s.1.2 i - γ₁ * b i 0) * ((∑ j, R j 0 ^ 2) / n) =
      b i 0 * ((∑ j, R j 0 * R j 2) / n - γ₁ * ((∑ j, R j 0 ^ 2) / n))
    rw [hN, hXY, hb0]
    ring
  · let P := ∑ j, t.2 j * Soundness.perp u (Y t) j
    have hperp (j : Fin n) : Soundness.perp u (Y t) j = R j 2 - uy * u j := rfl
    have hsum : N₀ * c * P = (∑ j, R j 1 * R j 2) - uy * ∑ j, R j 1 * u j := by
      change N₀ * c * ∑ j, t.2 j * Soundness.perp u (Y t) j = _
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by
        rw [hperp j, hR1 j]
        ring
    have hCU : C - U = N₀ * c * P / n := by
      change (∑ j, R j 1 * R j 2) / n - uy * (∑ j, R j 1 * u j) / n = _
      rw [← sub_div, hsum]
    have key : c * mr i * G = gate i * (C - U) := by
      rw [hCU, hG, hgate i]
      by_cases h0 : Sd = 0
      · have hd : D s.1 i = 0 := by
          have h := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (D s.1 j))).1 h0 i
            (Finset.mem_univ i)
          exact (pow_eq_zero_iff two_ne_zero).mp h
        rw [hd, h0]
        ring
      · have hmr : mr i = D s.1 i * P / Sd := if_neg h0
        rw [hmr]
        field_simp
    linear_combination key
  · change uy * (∑ j, R j 1 * u j) / n * ((∑ j, R j 0 ^ 2) / n) =
      (∑ j, R j 0 * R j 2) / n * ((∑ j, R j 1 * R j 0) / n)
    rw [hN, hXY, hR1x]
    ring
  · change (∑ j, R j 1 * R j 0) / n = _
    refine congrArg (fun v : ℝ => v / n) ?_
    have h₁ : ∑ j, R j 1 * R j 0 = N₀ * c * N * ∑ j, t.2 j * u j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by
        rw [hxu j, hR1 j]
        ring
    have h₂ : ∑ i, gate i * b i 0 = N₀ * c * N * ∑ i, s.1.2 i * D s.1 i := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by
        rw [hgate i, hb0 i]
        ring
    rw [h₁, h₂, hvu]
  · change uy ^ 2 / n * ((∑ j, R j 0 ^ 2) / n) = ((∑ j, R j 0 * R j 2) / n) ^ 2
    rw [hN, hXY]
    ring
  · have hda : p.d l - p.a l = p.outInit := by
      change p.d k.succ.castSucc - p.a k.succ.castSucc = _
      rw [hg.1 k.succ]
      ring
    have hrad : (n : ℝ)^(-(p.a l + p.c l)) = (n : ℝ)^(-p.radius l) / n := by
      have hr : p.radius l = p.c l + p.a l - 1 := by simp [AbcdParam.radius, l]
      rw [hr, show -(p.a l + p.c l) = -(p.c l + p.a l - 1) - 1 by ring, Real.rpow_sub hnpos,
        Real.rpow_one]
    have hjac (j : Fin n) : (n : ℝ)^(p.d l - p.a l) *
        jacobian E.φ E.data (initial p (E.cutDraw p a k s.1)) a (.middle k i j) = gate i * R j 0 := by
      rw [hda, hgate i, hD]
      exact (mul_assoc _ _ _).symm
    have hneg : (∑ j, -E.Q l 0 (fun _ => -(gate i * R j 0)) * R j 2) =
        -∑ j, E.Q l 0 (fun _ => -(gate i * R j 0)) * R j 2 := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun j _ => neg_mul _ _
    change c * (uy * s.1.2 i + mr i) - η * (n : ℝ)^(-(p.a l + p.c l)) *
      ∑ j, E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) *
        jacobian E.φ E.data (initial p (E.cutDraw p a k s.1)) a (.middle k i j))) * R j 2 = _
    simp only [hjac]
    rw [hneg, hrad]
    ring
  · have hab : p.a l + p.b l = 1/2 := by
      have h := hi.1 k.succ
      simpa [l] using h
    change (n : ℝ)^(-(p.a l + p.b l)) * Real.sqrt ((∑ j, R j 2 ^ 2) - uy ^ 2) = _
    rw [hab, ← sub_div, Real.sqrt_div' _ hnpos.le, Real.rpow_neg hnpos.le, ← Real.sqrt_eq_rpow]
    ring

end Algebra

/-- The standard normal law on three coordinates is invariant under exchanging the last two. -/
private theorem integral_swap (G : Rows 3 → ℝ) :
    ∫ w, G ![w 0, w 2, w 1] ∂Programs.stdPi 3 = ∫ w, G w ∂Programs.stdPi 3 := by
  have h := measurePreserving_piCongrLeft (fun _ : Fin 3 => gaussianReal 0 1) (Equiv.swap (1 : Fin 3) 2)
  have he (w : Rows 3) :
      MeasurableEquiv.piCongrLeft (fun _ : Fin 3 => ℝ) (Equiv.swap (1 : Fin 3) 2) w = ![w 0, w 2, w 1] := by
    funext c
    fin_cases c
    · exact Equiv.piCongrLeft_apply_apply (fun _ : Fin 3 => ℝ) (Equiv.swap (1 : Fin 3) 2) w 0
    · exact Equiv.piCongrLeft_apply_apply (fun _ : Fin 3 => ℝ) (Equiv.swap (1 : Fin 3) 2) w 2
    · exact Equiv.piCongrLeft_apply_apply (fun _ : Fin 3 => ℝ) (Equiv.swap (1 : Fin 3) 2) w 1
  have hc := h.integral_comp' G
  simp only [he] at hc
  exact hc

/-- Width limit of the first-step preactivation row behind a reused hidden matrix [TP4b:3207–3218]. -/
theorem probe_hidden_transition (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (k : Fin H) (η e : ℝ) (_hη : 0 < η)
    (W : Rows 3 → Rows 3) (hW : ∀ j, Blocks.PLx (fun w => W w j))
    (hin : ∀ G : Rows 3 → ℝ, Blocks.PLx G → Vanishes (fun n (z : Draw H d n) =>
      (∑ j, G ![E.feature true k.castSucc (initial p z) j a,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H - k.val) a j,
          E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j a / η^e]) / n -
        ∫ w, G (W w) ∂Programs.stdPi 3)) :
    let σ := E.initDeviation a (k.val+1)
    let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m)
    let energy := ∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m
    let t := ∫ w, W w 0 * W w 2 ∂Programs.stdPi 3
    let s := ∫ w, (W w 2)^2 ∂Programs.stdPi 3
    let c₁ := ∫ w, W w 1 * W w 2 ∂Programs.stdPi 3
    let shift (u : Rows 2) : ℝ :=
      let gate := u 1 * deriv E.φ (u 0)
      gate * c₁ / energy + if p.radius k.succ.castSucc = 0 then
        η * ∫ w, -E.Q k.succ.castSucc 0 (fun _ => -(gate * W w 0)) * W w 2 ∂Programs.stdPi 3 else 0
    let row (w : Rows 3) : Rows 4 :=
      let x := E.φ (σ * w 0)
      let h := (t/σ) * w 0 + Real.sqrt (s - (t/σ)^2) * w 1 + shift ![σ * w 0, τ * w 2]
      ![x, τ * w 2, h, h - x / η^e]
    ∀ F : Rows 4 → ℝ, Blocks.PLx F → Vanishes (fun n (z : Draw H d n) =>
      (∑ i, F (E.probeColumnSample p a a k.succ false η e z i)) / n -
        ∫ w, F (row w) ∂Programs.stdPi 3) := by
  intro σ τ energy t s c₁ shift row F hF
  classical
  choose D Y hR using fun n => E.replay_at p a k hi hg hb η e n
  let l := k.succ.castSucc
  have hσ : 0 < σ := E.initDeviation_pos a ha _
  have henergy : 0 < energy := Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m
  have hWc : CoordPL W := hW
  have hin' (G : Rows 3 → ℝ) (hG : Blocks.PLx G) := tends_of_vanishes_sub (hin G hG)
  have hX : ∫ w, W w 0 ^ 2 ∂Programs.stdPi 3 = σ ^ 2 := by
    have hsq : Blocks.PLx (fun u : Rows 3 => u 0 ^ 2) := by
      simpa only [pow_two] using (Blocks.PLx.coord (0 : Fin 3)).mul (Blocks.PLx.coord 0)
    have hφ : Blocks.PLx (fun u : Rows 1 => E.φ (u 0) ^ 2) := by
      simpa only [pow_two] using E.activation.pl.mul E.activation.pl
    obtain ⟨z,h₁,h₂⟩ := ((hin' _ hsq).and
      (E.init_column_ae p hi a k.val k.isLt.le (G := fun x => E.φ x ^ 2) hφ)).exists
    have he : σ^2 = ∫ u, E.φ (E.initDeviation a k.val * u)^2 ∂gaussianReal 0 1 :=
      Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)
    rw [he]
    exact tendsto_nhds_unique h₁ h₂
  have hG : ∫ w, (τ * w 1 * deriv E.φ (σ * w 0)) ^ 2 ∂Programs.stdPi 2 = energy := by
    let f (u : Rows 2) := (u 1 * deriv E.φ (u 0)) ^ 2
    have hd := (Blocks.PLx.coord (1 : Fin 2)).mul
      (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord (0 : Fin 2)))
    have hf : Blocks.PLx f := by simpa only [f, pow_two] using hd.mul hd
    obtain ⟨z,h₁,h₂⟩ := ((E.init_pair_law p hi a k f hf).and
      (E.initial_sensitivity_moment p hi a (k.val+1) (Nat.succ_le_of_lt k.isLt))).exists
    refine tendsto_nhds_unique h₁ (h₂.congr fun n => ?_)
    refine congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun i _ => ?_)
    have key (x y z : ℝ) : (x * (y * z)) ^ 2 = (x * y * z) ^ 2 := by ring
    exact key _ _ _
  have hGP : ∫ w, (τ * w 1 * deriv E.φ (σ * w 0)) * (σ * w 0) ∂Programs.stdPi 2 = 0 := by
    let N := gaussianReal 0 1
    let g (x : ℝ × ℝ) := (τ * x.2 * deriv E.φ (σ * x.1)) * (σ * x.1)
    have h := (measurePreserving_finTwoArrow N).integral_comp' g
    have h₂ : ∫ x, g x ∂N.prod N = (∫ x, deriv E.φ (σ * x) * (σ * x) ∂N) * ∫ y, τ * y ∂N := by
      rw [← integral_prod_mul]
      exact integral_congr_ae (ae_of_all _ fun x => by
        simp only [g]
        ring)
    calc
      _ = ∫ x, g x ∂N.prod N := h
      _ = 0 := by rw [h₂, integral_const_mul, integral_id_gaussianReal, mul_zero, mul_zero]
  let Φ (w : Rows 2) : Rows 2 := ![σ * w 0, τ * w 1]
  have hΦ : CoordPL Φ := fun c => by
    fin_cases c
    · exact (Blocks.PLx.coord (0 : Fin 2)).const_mul σ
    · exact (Blocks.PLx.coord (1 : Fin 2)).const_mul τ
  let P (n : ℕ) := pastLaw d n k
  let bb (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) (i : Fin n) : Rows 2 := E.baseRow p a k ω.1 i
  let Rr (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) (j : Fin n) : Rows 3 :=
    E.inRow p a k (Y n) (E.simQueries p a k (D n) ω) j
  have hbl : LawConv P bb Φ := E.base_law p hi hR
  have hRl : LawConv P Rr W := E.in_law p hR hin'
  let c (n : ℕ) := (n : ℝ)^(-(p.a l+p.b l))
  let uy (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) :=
    ∑ j, probeDirection E p a k ω.1.1 j * Rr n ω j 2
  let mr (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) (i : Fin n) : ℝ :=
    let u := probeDirection E p a k ω.1.1
    let q := E.simQueries p a k (D n) ω
    if (∑ j, D n ω.1 j ^ 2) = 0 then
      Soundness.unitDir (D n ω.1) i * ∑ j, ω.2 j * Soundness.perp u (Y n q) j
    else D n ω.1 i * (∑ j, q.2 j * Soundness.perp u (Y n q) j) / ∑ j, D n ω.1 j ^ 2
  let U (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) :=
    uy n ω * (∑ j, Rr n ω j 1 * probeDirection E p a k ω.1.1 j) / n
  have alg (n : ℕ) (hn : 0 < n) (ω : (ProbeRest d n k × Rows n) × Rows n) :=
    E.sim_algebra p hi hg (hR n) hn ω (t/σ^2) (c₁/energy)
  let M (u : Rows 2) : ℝ := t/σ^2 * u 0 + (u 1 * deriv E.φ (u 0)) * (c₁ / energy) +
    if p.radius l = 0 then
      η * ∫ w, -E.Q l 0 (fun _ => -((u 1 * deriv E.φ (u 0)) * W w 0)) * W w 2 ∂Programs.stdPi 3
    else 0
  let m (n : ℕ) (ω : (ProbeRest d n k × Rows n) × Rows n) (i : Fin n) :=
    E.simDrift p a k η (D n) (Y n) ω i
  have hde : Blocks.PLx M ∧ CvP P (fun n ω => (∑ i, (m n ω i - M (bb n ω i)) ^ 2) / n) 0 ∧
      ∀ q : ℕ, ∃ C : ℝ, Vanish P fun n => {ω | C ≤ (∑ i, |m n ω i - M (bb n ω i)| ^ q) / n} :=
    drift_error (μ := P) (b := bb) (R := Rr) hWc hσ.ne' hbl hRl E.activation.derivative
      (E.optimizer.regular l 0) η (hb.1 l) henergy.ne' hX rfl rfl hG hGP
      (e₁ := fun n ω i => c n * uy n ω * ω.1.2 i - t/σ^2 * bb n ω i 0)
      (e₂ := fun n ω i => c n * mr n ω i - (bb n ω i 1 * deriv E.φ (bb n ω i 0)) * (c₁/energy))
      (U := U) (fun n ω i => (alg n i.pos ω).1 i) (fun n ω i => (alg n i.pos ω).2.1 i)
      (fun n ω => by
        rcases Nat.eq_zero_or_pos n with rfl | hn
        · simp
        · exact (alg n hn ω).2.2.1)
      ((eventually_gt_atTop 0).mono fun n hn ω => (alg n hn ω).2.2.2.1)
      (fun n ω i => (alg n i.pos ω).2.2.2.2.2.1 i)
  obtain ⟨⟨LM,qM,hMp⟩,hdrift,hmom⟩ := hde
  let β₀ := Real.sqrt (s - (t/σ)^2)
  have hβ : CvP P (fun n ω => E.simSpread p a k (D n) (Y n) ω) β₀ :=
    spread_limit (R := Rr) hRl hσ.ne' hX rfl rfl (A := fun n ω => uy n ω ^ 2 / n)
      (fun n ω => by
        rcases Nat.eq_zero_or_pos n with rfl | hn
        · simp
        · exact (alg n hn ω).2.2.2.2.1)
      ((eventually_gt_atTop 0).mono fun n hn ω => (alg n hn ω).2.2.2.2.2.2)
  have hlaw := Programs.Outer.lawConv_fresh P bb
    (fun n => (E.measurable_baseRow p a k hi).comp measurable_fst) Φ hΦ hbl m M hMp hdrift hmom
    (fun n ω => E.simSpread p a k (D n) (Y n) ω) β₀ hβ
    (fun n ω => Soundness.unitDir (D n ω.1))
    (fun n => (Soundness.measurable_unitDir_Y (hR n).mD).comp measurable_fst)
    (fun n ω => by
      rcases Nat.eq_zero_or_pos n with rfl | hn
      · simp
      · exact (Soundness.sum_sq_unitDir hn _).le)
  let f (w : Rows 3) := F (E.postRow η e w)
  have hφ₀ : Blocks.PLx (fun w : Rows 3 => E.φ (w 0)) :=
    Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (0 : Fin 3))
  have hf : Blocks.PLx f := by
    apply Blocks.PLx.comp_pl hF (s := fun j w => E.postRow η e w j)
    intro j
    fin_cases j
    · exact hφ₀
    · exact Blocks.PLx.coord 1
    · exact Blocks.PLx.coord 2
    · change Blocks.PLx (fun w : Rows 3 => w 2 - E.φ (w 0) / η^e)
      simpa only [div_eq_mul_inv] using (Blocks.PLx.coord (2 : Fin 3)).sub (hφ₀.mul_const (η^e)⁻¹)
  obtain ⟨Lf,qf,hfp⟩ := hf
  let Ψ (w : Rows 3) : Rows 3 := Fin.snoc (α := fun _ => ℝ) (Φ (Fin.init w))
    (M (Φ (Fin.init w)) + β₀ * w (Fin.last 2))
  let mean {n : ℕ} (v : Fin n → Rows 4) := (∑ i, F (v i)) / n
  haveI (n : ℕ) : IsProbabilityMeasure (probeNoiseLaw d n k) := by
    dsimp [probeNoiseLaw, probeRestLaw, Limits.weightLaw, Programs.stdG]
    infer_instance
  have hsim : CvP (fun n => probeNoiseLaw d n k)
      (fun n q => mean (E.probeSquareSim p a k η e (D n) (Y n) q)) (∫ w, f (Ψ w) ∂Programs.stdPi 3) :=
    (hlaw f Lf qf hfp).congr fun n q => congrArg (fun v : ℝ => v / n)
      (Finset.sum_congr rfl fun i _ => congrArg F (E.sim_row p a k η e (D n) (Y n) q i).symm)
  obtain ⟨A,hA⟩ := E.probe_column_pre_readout p hi hg hb a a k.succ η e F hF
  let moment := A.P.encoded.ketAvg (fun w => w A.coord) (A.center η)
  have hwidth : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n =>
      mean (E.probeColumnSample p a a k.succ false η e (z n))) atTop (𝓝 moment) := by
    filter_upwards [probeEval_ae A η] with z hz
    exact hz.congr' ((eventually_gt_atTop 0).mono fun n hn => hA n hn (z n))
  have hsimW : CvP (fun n => probeNoiseLaw d n k)
      (fun n q => mean (E.probeSquareSim p a k η e (D n) (Y n) q)) moment := by
    have hFm : Measurable F := by
      obtain ⟨_,_,hpl⟩ := hF
      exact hpl.continuous.measurable
    intro ε hε
    let bad (n : ℕ) := {v : Fin n → Rows 4 | ε ≤ |mean v - moment|}
    have hm (n : ℕ) : MeasurableSet (bad n) := measurableSet_le measurable_const
      (((Finset.measurable_sum _ fun i _ => hFm.comp
        (measurable_pi_apply i)).div_const (n : ℝ)).sub_const moment).abs
    have hw : Tendsto (fun n => (primitiveLaw H (d+1) n)
        ((E.probeColumnSample p a a k.succ false η e) ⁻¹' bad n)) atTop (𝓝 0) := by
      apply ProgramsAS.tendsto_zero_of_ae_eventually (widthLaw H d) (fun n z => z n)
        (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
        (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
        (fun n => (hR n).mSample (hm n))
      filter_upwards [hwidth] with z hz
      filter_upwards [Metric.tendsto_nhds.mp hz ε hε] with n hn
      exact not_le.mpr (by simpa only [Real.dist_eq] using hn)
    refine hw.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have he := congrArg (fun ν : Measure (Fin n → Rows 4) => ν (bad n)) ((hR n).law hn)
    rwa [Measure.map_apply (hR n).mSample (hm n), Measure.map_apply (hR n).mSim (hm n)] at he
  have hmoment : moment = ∫ w, f (Ψ w) ∂Programs.stdPi 3 := hsimW.unique hsim
  have hrow : (∫ w, f (Ψ w) ∂Programs.stdPi 3) = ∫ w, F (row w) ∂Programs.stdPi 3 := by
    rw [← integral_swap (fun w => F (row w))]
    refine integral_congr_ae (ae_of_all _ fun w => congrArg F ?_)
    have key (G I x y : ℝ) : t/σ^2 * (σ * x) + G * (c₁/energy) + I + β₀ * y =
        t/σ * x + β₀ * y + (G * c₁/energy + I) := by
      field_simp
      ring
    funext j
    fin_cases j
    · rfl
    · rfl
    · exact key _ _ _ _
    · exact congrArg (fun v : ℝ => v - E.φ (σ * w 0) / η^e) (key _ _ _ _)
  change ∀ᵐ z ∂widthLaw H d, Tendsto _ atTop (𝓝 0)
  filter_upwards [hwidth] with z hz
  have h := hz.sub_const (∫ w, F (row w) ∂Programs.stdPi 3)
  rw [hmoment, hrow, sub_self] at h
  exact h

end Experiment

end TensorEngine.TP4bLimits
