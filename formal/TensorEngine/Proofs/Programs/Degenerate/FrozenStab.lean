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
import TensorEngine.Proofs.Limits.Clip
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

lemma bdd_sq_of_cvp {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {c : ℝ} (h : CvP P X c) :
    Stab.BddInProb (fun n Ws => X n Ws ^ 2) P :=
  Stab.bddInProb_of_tendsto (c ^ 2) (h.comp (fun x => x ^ 2) (continuous_pow 2).continuousAt)

lemma msToZero_of_toZero {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ}
    (h : ToZeroAbove Y P) (hle : ∀ n Ws, Stab.ms (V n Ws) ≤ Y n Ws) : Stab.MsToZero V P := fun ε hε =>
  Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ Stab.ms (V n Ws)) => hw.trans (hle n Ws)) (h ε hε)

/-- A function continuous at m0 of moments converging in probability to m0 converges in probability. -/
lemma cvp_comp_vec {a : ℕ} {m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ} {m0 : Fin a → ℝ}
    (hm : ∀ b, CvP P (fun n Ws => m n Ws b) (m0 b)) {c : (Fin a → ℝ) → ℝ}
    (hc : ContinuousAt c m0) : CvP P (fun n Ws => c (m n Ws)) (c m0) :=
  Rate.CvI.comp_pi Rate.rateClosed_probRate (X := fun b n W => m n W b) hm c hc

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

/-- A Lipschitz function of the row is stable. -/
lemma stabAlong_lip {r : (Fin k → ℝ) → ℝ} {L : ℝ} (hr : ∀ u v, |r u - r v| ≤ L * ‖u - v‖) :
    StabAlong G (fun (_ : Fin a → ℝ) u => r u) m0 P := fun G' _ hd _ =>
  Stab.msToZero_comm.mp (Stab.msToZero_rowwise r hr G G' hd)

lemma stabAlong_add {h1 h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s1 : StabAlong G h1 m0 P) (s2 : StabAlong G h2 m0 P) :
    StabAlong G (fun m u => h1 m u + h2 m u) m0 P := fun G' m hd hm => by
  simpa only [Pi.add_def, add_sub_add_comm] using Stab.msToZero_add (s1 G' m hd hm) (s2 G' m hd hm)

lemma stabAlong_smulc (c : ℝ) {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : StabAlong G h m0 P) :
    StabAlong G (fun m u => c * h m u) m0 P := fun G' m hd hm => by
  refine Stab.msToZero_of_le (c := c ^ 2) (fun n Ws => le_of_eq ?_) (s G' m hd hm)
  unfold Stab.ms
  simp only [← mul_sub, mul_pow, ← mul_sum, mul_div_assoc]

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
  obtain ⟨L, hL0, hL⟩ := hg
  refine Stab.msToZero_rowwise (fun v : Fin 1 → ℝ => g (v 0)) (L := L) ?_
    (fun n W i _ => h (m n W) (G' n W i)) (fun n W i _ => h m0 (G n W i)) (fun _ => s G' m hd hm)
  intro x y
  refine (hL _ _).trans (mul_le_mul_of_nonneg_left ?_ hL0)
  simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (x - y) 0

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
  let x := fun i => h (m n Ws) (G' n Ws i)
  let y := fun i => h m0 (G n Ws i)
  have he : (fun i => cm * x i - c0 * y i) =
      (fun i => cm * (x i - y i)) + (fun i => (cm - c0) * y i) := by
    funext i
    rw [Pi.add_apply, mul_sub, sub_mul]
    ring
  change Stab.ms (fun i => cm * x i - c0 * y i) ≤ _
  rw [he]
  simpa only [Stab.ms, mul_pow, ← mul_sum, mul_div_assoc] using
    Stab.ms_add_le (fun i => cm * (x i - y i)) (fun i => (cm - c0) * y i)

private lemma pair_cols {F H : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (sF : StabAlong G F m0 P) (sH : StabAlong G H m0 P)
    (G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ) (m : (n : ℕ) → (Idx M n → ℝ) → Fin a → ℝ)
    (hd : ∀ s, Stab.MsToZero (fun n W i => G n W i s - G' n W i s) P)
    (hm : ∀ b, CvP P (fun n W => m n W b) (m0 b)) :
    ∀ j : Fin 2, Stab.MsToZero (fun n W i => ![F m0 (G n W i), H m0 (G n W i)] j -
      ![F (m n W) (G' n W i), H (m n W) (G' n W i)] j) P := by
  intro j
  fin_cases j
  · exact Stab.msToZero_comm.mp (sF G' m hd hm)
  · exact Stab.msToZero_comm.mp (sH G' m hd hm)

/-- A bounded stable function times a stable function with regular values is stable (truncation with empirical
    uniform integrability). -/
lemma stabAlong_mul_bdd {β h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sβ : StabAlong G β m0 P) {B : ℝ}
    (hB : ∀ m u, |β m u| ≤ B) (hr : RegAlong G (h m0) P) (s : StabAlong G h m0 P) :
    StabAlong G (fun m u => β m u * h m u) m0 P := fun G' m hd hm => by
  have hB0 := (abs_nonneg _).trans (hB m0 0)
  have hlip : ∀ u v : Fin 2 → ℝ, |Limits.clip B (u 0) - Limits.clip B (v 0)| ≤ 1 * ‖u - v‖ := by
    intro u v
    refine (Limits.clip_lipschitz B _ _).trans ?_
    simpa only [one_mul, Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u - v) 0
  have hc := Stab.msToZero_bddLip_mul (fun u : Fin 2 → ℝ => Limits.clip B (u 0))
    (fun u => Limits.abs_clip_le hB0 _) hlip 1 _ _ (pair_cols sβ s G' m hd hm) hr.2
  have hclip (z u) := Limits.clip_of_abs_le (hB z u)
  simpa [Pi.sub_def, hclip] using Stab.msToZero_comm.mp hc

/-! ### Stable averages -/

/-- A product of two stable functions with regular values has stable averages. -/
theorem avgStabAlong_mul {F H : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sF : StabAlong G F m0 P) (sH : StabAlong G H m0 P)
    (rF : RegAlong G (F m0) P) (rH : RegAlong G (H m0) P) : AvgStabAlong G (fun m u => F m u * H m u) m0 P :=
    fun G' m hd hm => by
  have hp := Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord (0 : Fin 2)) (pseudoLipschitz_coord 1)
  have hb : Stab.BddInProb (fun n W =>
      (∑ i, ‖![F m0 (G n W i), H m0 (G n W i)]‖ ^ 2) / n) P := by
    refine Tight.mono (Eventually.of_forall fun n W => ?_) (rF.1.add rH.1)
    unfold Stab.ms
    rw [← add_div, ← sum_add_distrib]
    refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    simpa [Fin.sum_univ_two] using Stab.norm_sq_le_sum_sq ![F m0 (G n W i), H m0 (G n W i)]
  intro ε hε
  simp only [sub_zero]
  exact Stab.avg_transfer _ _ (pair_cols sF sH G' m hd hm) hb hp ε hε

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
