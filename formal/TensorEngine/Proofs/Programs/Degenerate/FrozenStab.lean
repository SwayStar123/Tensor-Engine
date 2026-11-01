/- Mean-square stable nonlinearities (`MsStab`, `AvgStab`, `Good` in `FrozenDefs.lean`): the calculus.

   * scalars "→ 0 in probability" (`ToZeroAbove`) and "bounded in probability" (`Stab.BddInProb`): sums, domination,
     products bounded × vanishing; a continuous function of moments converging in probability converges;
   * a good array (`Good G Z P`): averages converge, mean squares are bounded in probability, and the values of a
     pseudo-Lipschitz function of the rows are empirically uniformly integrable (`Stab.EmpUI`, via cutoffs);
   * `MsStab`: Lipschitz functions of the row, sums, Lipschitz compositions, scalar coefficients continuous in the
     moments, products with a bounded stable factor (truncation); `AvgStab`: products of two stable functions
     (Cauchy-Schwarz). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Stability.Inputs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-! ### Scalars in probability -/

/-- A width-indexed random scalar tends to 0 in probability (read from above: P(ε ≤ Y) → 0). -/
def ToZeroAbove (Y : (n : ℕ) → (Idx M n → ℝ) → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n {Ws | ε ≤ Y n Ws}) atTop (𝓝 0)

lemma toZeroAbove_add {Y1 Y2 : (n : ℕ) → (Idx M n → ℝ) → ℝ} (h1 : ToZeroAbove Y1 P) (h2 : ToZeroAbove Y2 P) :
    ToZeroAbove (fun n Ws => Y1 n Ws + Y2 n Ws) P := by
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws (hw : ε ≤ Y1 n Ws + Y2 n Ws) => ?_)
    (h1 (ε / 2) (by linarith)) (h2 (ε / 2) (by linarith))
  by_contra hc
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc
  linarith [hc.1, hc.2]

lemma toZeroAbove_of_le {Y Y' : (n : ℕ) → (Idx M n → ℝ) → ℝ} (h : ToZeroAbove Y P) (hY : ∀ n Ws, 0 ≤ Y n Ws) (c : ℝ)
    (hle : ∀ n Ws, Y' n Ws ≤ c * Y n Ws) : ToZeroAbove Y' P := by
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ Y' n Ws) => ?_) (h (ε / (|c| + 1)) (by positivity))
  exact Stab.le_of_le_mul_abs (hY n Ws) (hw.trans (hle n Ws))

lemma bdd_of_toZeroAbove {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} (h : ToZeroAbove Y P) : Stab.BddInProb Y P := by
  intro δ hδ
  refine ⟨1, ?_⟩
  have := ENNReal.tendsto_nhds_zero.1 (h 1 one_pos) δ hδ
  filter_upwards [this] with n hn
  exact (measure_mono fun Ws (hw : 1 < Y n Ws) => hw.le).trans hn

/-- Vanishing times bounded in probability vanishes. -/
lemma toZeroAbove_mul_bdd {X Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} (hX : ToZeroAbove X P) (hX0 : ∀ n Ws, 0 ≤ X n Ws)
    (hY : Stab.BddInProb Y P) : ToZeroAbove (fun n Ws => X n Ws * Y n Ws) P := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  set B' := max B 1 with hB'
  have hB'0 : 0 < B' := lt_of_lt_of_le one_pos (le_max_right _ _)
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hX (ε / B') (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {Ws | B < Y n Ws} ∪ {Ws | ε / B' ≤ X n Ws}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws (hw : ε ≤ X n Ws * Y n Ws)
  by_contra hc
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_lt, not_le] at hc
  obtain ⟨hYB, hXs⟩ := hc
  have hYB' : Y n Ws ≤ B' := hYB.trans (le_max_left _ _)
  have h3 : X n Ws * Y n Ws ≤ X n Ws * B' := mul_le_mul_of_nonneg_left hYB' (hX0 n Ws)
  have h4 : X n Ws * B' < ε := by rwa [lt_div_iff₀ hB'0] at hXs
  linarith

lemma toZeroAbove_bdd_mul {X Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} (hX : Stab.BddInProb X P) (hY : ToZeroAbove Y P)
    (hY0 : ∀ n Ws, 0 ≤ Y n Ws) : ToZeroAbove (fun n Ws => X n Ws * Y n Ws) P := by
  have h := toZeroAbove_mul_bdd hY hY0 hX
  intro ε hε
  simpa only [mul_comm] using h ε hε

lemma toZeroAbove_sq_of_cvp {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {c : ℝ} (h : CvP P X c) :
    ToZeroAbove (fun n Ws => (X n Ws - c) ^ 2) P := by
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ (X n Ws - c) ^ 2) => ?_)
    (h (Real.sqrt ε) (Real.sqrt_pos.2 hε))
  show Real.sqrt ε ≤ |X n Ws - c|
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt hw

lemma cvp_zero_of_toZeroAbove_sq {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} (h : ToZeroAbove (fun n Ws => X n Ws ^ 2) P) :
    CvP P X 0 := by
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |X n Ws - 0|) => ?_) (h (ε ^ 2) (by positivity))
  show ε ^ 2 ≤ X n Ws ^ 2
  rw [sub_zero] at hw
  rw [← sq_abs (X n Ws)]
  exact pow_le_pow_left₀ hε.le hw 2

-- Re-proved inline, for any measure family `P`: X² need not converge in `P` (`Stab.bddInProb_of_tendsto` needs that), only X → c.
lemma bdd_sq_of_cvp {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {c : ℝ} (h : CvP P X c) :
    Stab.BddInProb (fun n Ws => X n Ws ^ 2) P := by
  intro δ hδ
  refine ⟨2 * c ^ 2 + 2, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 (h 1 one_pos) δ hδ] with n hn
  refine (measure_mono fun Ws (hw : 2 * c ^ 2 + 2 < X n Ws ^ 2) => ?_).trans hn
  show 1 ≤ |X n Ws - c|
  by_contra hlt
  have h1 : (X n Ws - c) ^ 2 < 1 := by
    rw [← sq_abs]
    nlinarith [abs_nonneg (X n Ws - c), not_le.1 hlt]
  nlinarith [sq_nonneg (X n Ws - 2 * c)]

lemma msToZero_of_toZero {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ}
    (h : ToZeroAbove Y P) (hle : ∀ n Ws, Stab.ms (V n Ws) ≤ Y n Ws) : Stab.MsToZero V P := fun ε hε =>
  Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ Stab.ms (V n Ws)) => hw.trans (hle n Ws)) (h ε hε)

/-- A function continuous at m0 of moments converging in probability to m0 converges in probability. -/
lemma cvp_comp_vec {a : ℕ} {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hm : ∀ b, CvP P (fun n Ws => m n Ws b) (m0 b)) {c : (Fin a → ℝ) → ℝ}
    (hc : ContinuousAt c m0) : CvP P (fun n Ws => c (m n Ws)) (c m0) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp hc ε hε
  have hsub : ∀ n, {Ws : Idx M n → ℝ | ε ≤ |c (m n Ws) - c m0|}
      ⊆ ⋃ b : Fin a, {Ws | δ / 2 ≤ |m n Ws b - m0 b|} := by
    intro n Ws hw
    by_contra hcon
    simp only [Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hcon
    have hd : dist (m n Ws) m0 < δ := by
      rw [dist_pi_lt_iff hδ]
      intro b
      rw [Real.dist_eq]
      linarith [hcon b]
    have := hball hd
    rw [Real.dist_eq] at this
    exact absurd hw (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ b : Fin a, P n {Ws | δ / 2 ≤ |m n Ws b - m0 b|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum univ fun b _ => hm b (δ / 2) (by positivity)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
    fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

/-! ### Good arrays and regular values -/

section GoodArr

variable {k j : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} {Z : (Fin j → ℝ) → Fin k → ℝ}

lemma Good.plx_comp (hG : Good G Z P) {F : (Fin k → ℝ) → ℝ} (hF : Plx F) : Plx fun ξ => F (Z ξ) := by
  obtain ⟨L, p, h⟩ := hF.pl
  exact LocPL.comp_pl h (F := fun c (_ : ℝ) ξ => Z ξ c) fun c => by
    obtain ⟨Lc, pc, hc⟩ := hG.1 c
    exact LocPL.of_pl hc

lemma Good.cvp (hG : Good G Z P) {F : (Fin k → ℝ) → ℝ} (hF : Plx F) :
    CvP P (fun n Ws => (∑ i, F (G n Ws i)) / n) (∫ ξ, F (Z ξ) ∂(stdPi j)) := by
  obtain ⟨L, p, h⟩ := hF.pl
  exact hG.2 F L p h

lemma plx_sq {F : (Fin k → ℝ) → ℝ} (hF : Plx F) : Plx fun u => F u ^ 2 := by
  simpa only [sq] using hF.mul hF

/-- The values q(G_i) along the array G have mean squares bounded in probability and are empirically uniformly
    integrable. -/
def RegAlong (G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (q : (Fin k → ℝ) → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  Stab.BddInProb (fun n Ws => Stab.ms fun i => q (G n Ws i)) P ∧ Stab.EmpUI (fun n Ws i => q (G n Ws i)) P

/-- Regular values from a law of large numbers: averages of pseudo-Lipschitz functions of q(G_i) converge to their
    expectations over a limit with a finite second moment. -/
lemma regAlong_of_lln {q : (Fin k → ℝ) → ℝ} (hint : Integrable (fun ξ => q (Z ξ) ^ 2) (stdPi j))
    (hl : ∀ f : ℝ → ℝ, Plx (fun v : Fin 1 → ℝ => f (v 0)) →
      CvP P (fun n Ws => (∑ i, f (q (G n Ws i))) / n) (∫ ξ, f (q (Z ξ)) ∂(stdPi j))) :
    RegAlong G q P := by
  have hsq : Plx fun v : Fin 1 → ℝ => v 0 ^ 2 := plx_sq (plx_coord 0)
  refine ⟨Stab.bddInProb_of_tendsto (∫ ξ, q (Z ξ) ^ 2 ∂(stdPi j)) fun ε hε => ?_, ?_⟩
  · simpa only [Stab.ms] using hl (fun x => x ^ 2) hsq ε hε
  · refine Stab.empUI_of_tendsto _ (fun R => ∫ ξ, max (q (Z ξ) ^ 2 - R ^ 2) 0 ∂(stdPi j)) (fun R ε hε => ?_)
      (Stab.exists_cutoff_integral_lt hint)
    have hlip : Lip fun x : ℝ => max (x - R ^ 2) 0 := ⟨1, zero_le_one, fun x y => by
      rw [one_mul]
      have := abs_max_sub_max_le_abs (x - R ^ 2) (y - R ^ 2) 0
      simpa using this⟩
    exact hl (fun x => max (x ^ 2 - R ^ 2) 0) (hsq.comp hlip) ε hε

lemma Good.regAlong (hG : Good G Z P) {F : (Fin k → ℝ) → ℝ} (hF : Plx F) : RegAlong G F P := by
  obtain ⟨L, p, h⟩ := (hG.plx_comp hF).pl
  have hi : Integrable (fun ξ => F (Z ξ) ^ 2) (stdPi j) := by simpa only [sq] using integrable_sq_of_pl h
  refine regAlong_of_lln hi fun f hf => ?_
  obtain ⟨Lf, pf, hpf⟩ := hf.pl
  have hc : Plx fun u => f (F u) := LocPL.comp_pl hpf (F := fun (_ : Fin 1) (_ : ℝ) u => F u) fun _ => hF
  exact hG.cvp (F := fun u => f (F u)) hc

end GoodArr

/-! ### Stability along an array -/

section StabAlongCalc

variable {a k : ℕ} {m0 : Fin a → ℝ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}

lemma ms_sub_le_two {n : ℕ} (x y : Fin n → ℝ) :
    Stab.ms (fun i => x i + y i) ≤ 2 * Stab.ms x + 2 * Stab.ms y := by
  unfold Stab.ms
  rw [mul_div_assoc', mul_div_assoc', ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (x i - y i)]

/-- A Lipschitz function of the row is stable. -/
lemma stabAlong_lip {r : (Fin k → ℝ) → ℝ} {L : ℝ} (hr : ∀ u v, |r u - r v| ≤ L * ‖u - v‖) :
    StabAlong G (fun (_ : Fin a → ℝ) u => r u) m0 P := fun G' _ hd _ => by
  have h := Stab.msToZero_rowwise r hr G' G (P := P) (fun s => ?_)
  · exact h
  · refine Stab.msToZero_of_le (c := 1) (fun n Ws => ?_) (hd s)
    rw [one_mul]
    exact le_of_eq (by unfold Stab.ms; congr 1; refine sum_congr rfl fun i _ => by ring)

lemma stabAlong_add {h1 h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s1 : StabAlong G h1 m0 P) (s2 : StabAlong G h2 m0 P) :
    StabAlong G (fun m u => h1 m u + h2 m u) m0 P := fun G' m hd hm => by
  have e1 := s1 G' m hd hm
  have e2 := s2 G' m hd hm
  refine msToZero_of_toZero (toZeroAbove_add (toZeroAbove_of_le e1 (fun _ _ => Stab.ms_nonneg _) 2 fun _ _ => le_rfl)
    (toZeroAbove_of_le e2 (fun _ _ => Stab.ms_nonneg _) 2 fun _ _ => le_rfl)) fun n Ws => ?_
  have := ms_sub_le_two (fun i => h1 (m n Ws) (G' n Ws i) - h1 m0 (G n Ws i))
    (fun i => h2 (m n Ws) (G' n Ws i) - h2 m0 (G n Ws i))
  refine le_of_eq_of_le ?_ this
  unfold Stab.ms
  congr 1
  exact sum_congr rfl fun i _ => by ring

lemma stabAlong_smulc (c : ℝ) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : StabAlong G h m0 P) :
    StabAlong G (fun m u => c * h m u) m0 P := fun G' m hd hm => by
  refine Stab.msToZero_of_le (c := c ^ 2) (fun n Ws => le_of_eq ?_) (s G' m hd hm)
  unfold Stab.ms
  rw [mul_div_assoc', mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

lemma stabAlong_sub {h1 h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s1 : StabAlong G h1 m0 P) (s2 : StabAlong G h2 m0 P) :
    StabAlong G (fun m u => h1 m u - h2 m u) m0 P := fun G' m hd hm => by
  simpa [sub_eq_add_neg] using stabAlong_add s1 (stabAlong_smulc (-1) s2) G' m hd hm

lemma stabAlong_congr {h h' : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : StabAlong G h m0 P) (he : ∀ m u, h m u = h' m u) :
    StabAlong G h' m0 P := by
  have : h = h' := funext fun m => funext fun u => he m u
  rw [← this]
  exact s

lemma stabAlong_finset_sum {ι : Type*} (S : Finset ι) {h : ι → (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s : ∀ i ∈ S, StabAlong G (h i) m0 P) : StabAlong G (fun m u => ∑ i ∈ S, h i m u) m0 P := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using stabAlong_lip (G := G) (a := a) (m0 := m0) (r := fun _ => (0 : ℝ)) (L := 0) fun u v => by simp
  | insert x S hx ih =>
      refine stabAlong_congr (stabAlong_add (s x (mem_insert_self x S)) (ih fun i hi => s i (mem_insert_of_mem hi)))
        fun m u => ?_
      rw [sum_insert hx]

/-- A Lipschitz function of a stable function is stable. -/
lemma stabAlong_comp {g : ℝ → ℝ} (hg : Lip g) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : StabAlong G h m0 P) :
    StabAlong G (fun m u => g (h m u)) m0 P := fun G' m hd hm => by
  obtain ⟨L, _, hL⟩ := hg
  refine Stab.msToZero_of_le (c := L ^ 2) (fun n Ws => ?_) (s G' m hd hm)
  unfold Stab.ms
  rw [mul_div_assoc', mul_sum]
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  have h1 := hL (h (m n Ws) (G' n Ws i)) (h m0 (G n Ws i))
  beta_reduce
  calc (g (h (m n Ws) (G' n Ws i)) - g (h m0 (G n Ws i))) ^ 2
      = |g (h (m n Ws) (G' n Ws i)) - g (h m0 (G n Ws i))| ^ 2 := (sq_abs _).symm
    _ ≤ (L * |h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    _ = L ^ 2 * (h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) ^ 2 := by rw [mul_pow, sq_abs]

/-- A coefficient continuous in the moments times a stable function with regular values is stable. -/
lemma stabAlong_smul {c : (Fin a → ℝ) → ℝ} (hc : ContinuousAt c m0) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (hr : RegAlong G (h m0) P) (s : StabAlong G h m0 P) : StabAlong G (fun m u => c m * h m u) m0 P := fun G' m hd hm => by
  have hcv := cvp_comp_vec hm hc
  have hΔ := s G' m hd hm
  have t1 : ToZeroAbove (fun n Ws => (c (m n Ws)) ^ 2 * Stab.ms (fun i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i))) P :=
    toZeroAbove_bdd_mul (bdd_sq_of_cvp hcv) (fun ε hε => hΔ ε hε) (fun _ _ => Stab.ms_nonneg _)
  have t2 : ToZeroAbove (fun n Ws => (c (m n Ws) - c m0) ^ 2 * Stab.ms (fun i => h m0 (G n Ws i))) P :=
    toZeroAbove_mul_bdd (toZeroAbove_sq_of_cvp hcv) (fun _ _ => sq_nonneg _) hr.1
  refine msToZero_of_toZero (toZeroAbove_add
    (toZeroAbove_of_le t1 (fun _ _ => mul_nonneg (sq_nonneg _) (Stab.ms_nonneg _)) 2 fun _ _ => le_rfl)
    (toZeroAbove_of_le t2 (fun _ _ => mul_nonneg (sq_nonneg _) (Stab.ms_nonneg _)) 2 fun _ _ => le_rfl)) fun n Ws => ?_
  set cm := c (m n Ws)
  set c0 := c m0
  have key : Stab.ms (fun i => cm * h (m n Ws) (G' n Ws i) - c0 * h m0 (G n Ws i))
      ≤ 2 * (cm ^ 2 * Stab.ms (fun i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)))
        + 2 * ((cm - c0) ^ 2 * Stab.ms (fun i => h m0 (G n Ws i))) := by
    unfold Stab.ms
    rw [mul_div_assoc', mul_div_assoc', mul_div_assoc', mul_div_assoc', ← add_div]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    rw [mul_sum, mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    set x := h (m n Ws) (G' n Ws i)
    set y := h m0 (G n Ws i)
    nlinarith [sq_nonneg (cm * (x - y) - (cm - c0) * y)]
  exact key

/-- A bounded stable function times a stable function with regular values is stable (truncation with empirical
    uniform integrability). -/
lemma stabAlong_mul_bdd {β h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sβ : StabAlong G β m0 P) {B : ℝ}
    (hB : ∀ m u, |β m u| ≤ B) (hr : RegAlong G (h m0) P) (s : StabAlong G h m0 P) :
    StabAlong G (fun m u => β m u * h m u) m0 P := fun G' m hd hm => by
  have hβΔ := sβ G' m hd hm
  have hhΔ := s G' m hd hm
  have hui := hr.2
  intro ε hε
  set c3 : ℝ := 8 * B ^ 2 with hc3
  have hc30 : 0 ≤ c3 := by positivity
  obtain ⟨R, hR⟩ := hui (ε / (3 * (c3 + 1))) (by positivity)
  set c1 : ℝ := 2 * B ^ 2 with hc1
  set c2 : ℝ := 2 * R ^ 2 with hc2
  have h1 := hhΔ (ε / 3 / (|c1| + 1)) (by positivity)
  have h2 := hβΔ (ε / 3 / (|c2| + 1)) (by positivity)
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws hw => ?_) h1 (Stab.tendsto_measure_zero_of_subset
    (fun n Ws hw => hw) h2 hR)
  have hw' : ε ≤ Stab.ms (fun i => β (m n Ws) (G' n Ws i) * h (m n Ws) (G' n Ws i)
      - β m0 (G n Ws i) * h m0 (G n Ws i)) := hw
  set T1 := Stab.ms (fun i => h (m n Ws) (G' n Ws i) - h m0 (G n Ws i))
  set T2 := Stab.ms (fun i => β (m n Ws) (G' n Ws i) - β m0 (G n Ws i))
  set T3 := (∑ i, if R < |h m0 (G n Ws i)| then h m0 (G n Ws i) ^ 2 else 0) / n
  have hle : Stab.ms (fun i => β (m n Ws) (G' n Ws i) * h (m n Ws) (G' n Ws i)
      - β m0 (G n Ws i) * h m0 (G n Ws i)) ≤ c1 * T1 + c2 * T2 + c3 * T3 := by
    have key : ∀ i, (β (m n Ws) (G' n Ws i) * h (m n Ws) (G' n Ws i) - β m0 (G n Ws i) * h m0 (G n Ws i)) ^ 2
        ≤ c1 * (h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) ^ 2
          + c2 * (β (m n Ws) (G' n Ws i) - β m0 (G n Ws i)) ^ 2
          + c3 * (if R < |h m0 (G n Ws i)| then h m0 (G n Ws i) ^ 2 else 0) := by
      intro i
      have hq := Stab.sq_mul_sub_le (B := B) (L := 1) (R := R) (a := h m0 (G n Ws i))
        (a' := h (m n Ws) (G' n Ws i)) (β := β m0 (G n Ws i)) (β' := β (m n Ws) (G' n Ws i))
        (d := |β m0 (G n Ws i) - β (m n Ws) (G' n Ws i)|) (hB _ _) (hB _ _) (by rw [one_mul])
      have e1 : (β (m n Ws) (G' n Ws i) * h (m n Ws) (G' n Ws i) - β m0 (G n Ws i) * h m0 (G n Ws i)) ^ 2
          = (β m0 (G n Ws i) * h m0 (G n Ws i) - β (m n Ws) (G' n Ws i) * h (m n Ws) (G' n Ws i)) ^ 2 := by ring
      have e2 : (h m0 (G n Ws i) - h (m n Ws) (G' n Ws i)) ^ 2 = (h (m n Ws) (G' n Ws i) - h m0 (G n Ws i)) ^ 2 := by
        ring
      have e3 : |β m0 (G n Ws i) - β (m n Ws) (G' n Ws i)| ^ 2
          = (β (m n Ws) (G' n Ws i) - β m0 (G n Ws i)) ^ 2 := by rw [sq_abs]; ring
      rw [e1]
      rw [e2, one_pow, mul_one, e3] at hq
      simp only [hc1, hc2, hc3]
      linarith
    unfold Stab.ms
    simp only [T1, T2, T3, Stab.ms]
    rw [mul_div_assoc', mul_div_assoc', mul_div_assoc', ← add_div, ← add_div]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_le_sum fun i _ => key i
  have hT1 : 0 ≤ T1 := Stab.ms_nonneg _
  have hT2 : 0 ≤ T2 := Stab.ms_nonneg _
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨hn1, hn2, hn3⟩ := hcon
  have e1 : c1 * T1 < ε / 3 := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < |c1| + 1)).1 hn1
    have := mul_le_mul_of_nonneg_right (le_abs_self c1) hT1
    nlinarith
  have e2 : c2 * T2 < ε / 3 := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < |c2| + 1)).1 hn2
    have := mul_le_mul_of_nonneg_right (le_abs_self c2) hT2
    nlinarith
  have e3 : c3 * T3 ≤ ε / 3 := by
    have h := mul_le_mul_of_nonneg_left hn3.le hc30
    have h' : c3 * (ε / (3 * (c3 + 1))) ≤ ε / 3 := by
      rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith
    linarith
  linarith

/-! ### Stable averages -/

/-- A product of two stable functions with regular values has stable averages. -/
theorem avgStabAlong_mul {F H : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sF : StabAlong G F m0 P) (sH : StabAlong G H m0 P)
    (rF : RegAlong G (F m0) P) (rH : RegAlong G (H m0) P) : AvgStabAlong G (fun m u => F m u * H m u) m0 P :=
    fun G' m hd hm => by
  refine cvp_zero_of_toZeroAbove_sq ?_
  have hF := sF G' m hd hm
  have hH := sH G' m hd hm
  set dF := fun n Ws => Stab.ms (fun i => F (m n Ws) (G' n Ws i) - F m0 (G n Ws i))
  set dH := fun n Ws => Stab.ms (fun i => H (m n Ws) (G' n Ws i) - H m0 (G n Ws i))
  set F0 := fun n Ws => Stab.ms (fun i => F m0 (G n Ws i))
  set H0 := fun n Ws => Stab.ms (fun i => H m0 (G n Ws i))
  have tF : ToZeroAbove dF P := fun ε hε => hF ε hε
  have tH : ToZeroAbove dH P := fun ε hε => hH ε hε
  have t1 : ToZeroAbove (fun n Ws => dF n Ws * H0 n Ws) P := toZeroAbove_mul_bdd tF (fun _ _ => Stab.ms_nonneg _) rH.1
  have t2 : ToZeroAbove (fun n Ws => dF n Ws * dH n Ws) P := toZeroAbove_mul_bdd tF (fun _ _ => Stab.ms_nonneg _)
    (bdd_of_toZeroAbove tH)
  have t3 : ToZeroAbove (fun n Ws => F0 n Ws * dH n Ws) P := toZeroAbove_bdd_mul rF.1 tH (fun _ _ => Stab.ms_nonneg _)
  have tsum := toZeroAbove_add (toZeroAbove_add t1 t2) t3
  refine toZeroAbove_of_le tsum (fun n Ws => ?_) 4 fun n Ws => ?_
  · have := Stab.ms_nonneg (fun i => F (m n Ws) (G' n Ws i) - F m0 (G n Ws i))
    have := Stab.ms_nonneg (fun i => H (m n Ws) (G' n Ws i) - H m0 (G n Ws i))
    have := Stab.ms_nonneg (fun i => F m0 (G n Ws i))
    have := Stab.ms_nonneg (fun i => H m0 (G n Ws i))
    positivity
  · set x := fun i => F (m n Ws) (G' n Ws i) - F m0 (G n Ws i)
    set y := fun i => H (m n Ws) (G' n Ws i) - H m0 (G n Ws i)
    set f0 := fun i => F m0 (G n Ws i)
    set h0 := fun i => H m0 (G n Ws i)
    have e : (∑ i, F (m n Ws) (G' n Ws i) * H (m n Ws) (G' n Ws i)) / n - (∑ i, F m0 (G n Ws i) * H m0 (G n Ws i)) / n
        = (∑ i, x i * h0 i) / n + (∑ i, x i * y i) / n + (∑ i, f0 i * y i) / n := by
      rw [← add_div, ← add_div, ← sub_div, ← sum_add_distrib, ← sum_add_distrib, ← sum_sub_distrib]
      congr 1
      exact sum_congr rfl fun i _ => by simp only [x, y, f0, h0]; ring
    rw [e]
    have c1 := Stab.avg_mul_sq_le x h0
    have c2 := Stab.avg_mul_sq_le x y
    have c3 := Stab.avg_mul_sq_le f0 y
    have hsq : ∀ p q r : ℝ, (p + q + r) ^ 2 ≤ 4 * (p ^ 2 + q ^ 2 + r ^ 2) := fun p q r => by
      nlinarith [sq_nonneg (p - q), sq_nonneg (q - r), sq_nonneg (p - r)]
    have := hsq ((∑ i, x i * h0 i) / n) ((∑ i, x i * y i) / n) ((∑ i, f0 i * y i) / n)
    simp only [dF, dH, F0, H0]
    nlinarith

lemma avgStabAlong_congr {h h' : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : AvgStabAlong G h m0 P)
    (he : ∀ m u, h m u = h' m u) : AvgStabAlong G h' m0 P := by
  have : h = h' := funext fun m => funext fun u => he m u
  rw [← this]
  exact s

lemma avgStabAlong_const_zero : AvgStabAlong G (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => (0 : ℝ)) m0 P :=
  fun _ _ _ _ ε hε => by simp [not_le.mpr hε]

end StabAlongCalc

/-! ### Mean-square stable functions -/

section MsStabCalc

variable {a k : ℕ} {m0 : Fin a → ℝ}

lemma MsStab.plx {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (hh : MsStab h m0) : Plx (h m0) := by
  obtain ⟨L, p, hp⟩ := hh.1
  exact LocPL.of_pl hp

/-- A Lipschitz function of the row is stable. -/
theorem msStab_lip {r : (Fin k → ℝ) → ℝ} {L : ℝ} (hr : ∀ u v, |r u - r v| ≤ L * ‖u - v‖) :
    MsStab (fun (_ : Fin a → ℝ) u => r u) m0 :=
  ⟨⟨L, 0, fun u v => by simpa using hr u v⟩, fun _ _ _ => stabAlong_lip hr⟩

lemma msStab_const (c : ℝ) : MsStab (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => c) m0 :=
  msStab_lip (r := fun _ => c) (L := 0) fun u v => by simp

lemma msStab_add {h1 h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s1 : MsStab h1 m0) (s2 : MsStab h2 m0) :
    MsStab (fun m u => h1 m u + h2 m u) m0 :=
  ⟨(s1.plx.add s2.plx).pl, fun G Z hG => stabAlong_add (s1.2 G Z hG) (s2.2 G Z hG)⟩

lemma msStab_smulc (c : ℝ) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) :
    MsStab (fun m u => c * h m u) m0 :=
  ⟨((plx_const c).mul s.plx).pl, fun G Z hG => stabAlong_smulc c (s.2 G Z hG)⟩

lemma msStab_sub {h1 h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s1 : MsStab h1 m0) (s2 : MsStab h2 m0) :
    MsStab (fun m u => h1 m u - h2 m u) m0 :=
  ⟨(s1.plx.sub s2.plx).pl, fun G Z hG => stabAlong_sub (s1.2 G Z hG) (s2.2 G Z hG)⟩

lemma msStab_congr {h h' : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) (he : ∀ m u, h m u = h' m u) :
    MsStab h' m0 := by
  have : h = h' := funext fun m => funext fun u => he m u
  rw [← this]
  exact s

lemma msStab_finset_sum {ι : Type*} (S : Finset ι) {h : ι → (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s : ∀ i ∈ S, MsStab (h i) m0) : MsStab (fun m u => ∑ i ∈ S, h i m u) m0 := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using msStab_const (a := a) (k := k) (m0 := m0) 0
  | insert x S hx ih =>
      refine msStab_congr (msStab_add (s x (mem_insert_self x S)) (ih fun i hi => s i (mem_insert_of_mem hi)))
        fun m u => ?_
      rw [sum_insert hx]

/-- A Lipschitz function of a stable function is stable. -/
lemma msStab_comp {g : ℝ → ℝ} (hg : Lip g) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) :
    MsStab (fun m u => g (h m u)) m0 :=
  ⟨(s.plx.comp hg).pl, fun G Z hG => stabAlong_comp hg (s.2 G Z hG)⟩

/-- A coefficient continuous in the moments times a stable function is stable. -/
lemma msStab_smul {c : (Fin a → ℝ) → ℝ} (hc : ContinuousAt c m0) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s : MsStab h m0) : MsStab (fun m u => c m * h m u) m0 :=
  ⟨((plx_const (c m0)).mul s.plx).pl, fun G Z hG => stabAlong_smul hc (hG.regAlong s.plx) (s.2 G Z hG)⟩

/-- A bounded stable function times a stable function is stable. -/
lemma msStab_mul_bdd {β h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sβ : MsStab β m0) {B : ℝ} (hB : ∀ m u, |β m u| ≤ B)
    (s : MsStab h m0) : MsStab (fun m u => β m u * h m u) m0 :=
  ⟨(sβ.plx.mul s.plx).pl, fun G Z hG => stabAlong_mul_bdd (sβ.2 G Z hG) hB (hG.regAlong s.plx) (s.2 G Z hG)⟩

/-- A product of two stable functions has stable averages. -/
theorem avgStab_mul {F H : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sF : MsStab F m0) (sH : MsStab H m0) :
    AvgStab (fun m u => F m u * H m u) m0 :=
  ⟨(sF.plx.mul sH.plx).pl, fun G Z hG => avgStabAlong_mul (sF.2 G Z hG) (sH.2 G Z hG) (hG.regAlong sF.plx)
    (hG.regAlong sH.plx)⟩

lemma avgStab_congr {h h' : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : AvgStab h m0) (he : ∀ m u, h m u = h' m u) :
    AvgStab h' m0 := by
  have : h = h' := funext fun m => funext fun u => he m u
  rw [← this]
  exact s

lemma avgStab_const_zero : AvgStab (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => (0 : ℝ)) m0 :=
  ⟨⟨0, 0, fun u v => by simp⟩, fun _ _ _ => avgStabAlong_const_zero⟩

end MsStabCalc

end TensorEngine.Programs.GenX
