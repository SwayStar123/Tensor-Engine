/- Part (II) and the master theorem with matrix reuse.

   In the resampled program the rows E i of the array are iid N(0, I_k) and G i = L̂(E) E i with a random
   lower-triangular coefficient matrix L̂ (`resG_eq_mv`). Its entries are continuous functions (`cholRec`) of
   empirical averages of pseudo-Lipschitz functions of the rows, so by induction over instructions L̂ → L* in
   probability (`Lmat_cvp`; nondegenerate pivots are needed for the divisions), and a law of large numbers
   with a random parameter (`lln_mv`) gives (1/n) Σ_i ψ(G i) → E ψ(L* ξ). Exact resampling (part I) transfers
   this to the executed program (`netsor_master_reuse`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.ResampleLaw
import TensorEngine.Proofs.Limits.Netsor

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

/-! ### Matrix-vector products and pseudo-Lipschitz functions -/

lemma norm_mv_le {k : ℕ} (C : Fin k → Fin k → ℝ) (u : Fin k → ℝ) :
    ‖mv C u‖ ≤ (∑ a, ∑ b, |C a b|) * ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
  rw [Real.norm_eq_abs]
  calc |mv C u a| = |∑ b, C a b * u b| := rfl
    _ ≤ ∑ b, |C a b * u b| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ b, |C a b| * ‖u‖ := sum_le_sum fun b _ => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (by simpa [Real.norm_eq_abs] using norm_le_pi_norm u b) (abs_nonneg _)
    _ = (∑ b, |C a b|) * ‖u‖ := by rw [sum_mul]
    _ ≤ (∑ a, ∑ b, |C a b|) * ‖u‖ :=
        mul_le_mul_of_nonneg_right (single_le_sum (f := fun a => ∑ b, |C a b|)
          (fun a _ => sum_nonneg fun b _ => abs_nonneg _) (mem_univ a)) (norm_nonneg _)

lemma mv_sub_left {k : ℕ} (C D : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : mv C u - mv D u = mv (C - D) u := by
  funext a
  simp only [mv, Pi.sub_apply, sub_mul, sum_sub_distrib]

lemma mv_sub_right {k : ℕ} (C : Fin k → Fin k → ℝ) (u v : Fin k → ℝ) : mv C u - mv C v = mv C (u - v) := by
  funext a
  simp only [mv, Pi.sub_apply, mul_sub, sum_sub_distrib]

lemma PseudoLipschitz.comp_mv {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (C : Fin k → Fin k → ℝ) :
    PseudoLipschitz (fun u => ψ (mv C u)) (|L| * max 1 (∑ a, ∑ b, |C a b|) ^ p * (∑ a, ∑ b, |C a b|)) p := by
  intro u u'
  set A := ∑ a, ∑ b, |C a b|
  have hA : 0 ≤ A := by positivity
  have h := hψ.abs_const (mv C u) (mv C u')
  have h1 := norm_mv_le C u
  have h2 := norm_mv_le C u'
  have h3 : ‖mv C u - mv C u'‖ ≤ A * ‖u - u'‖ := by rw [mv_sub_right]; exact norm_mv_le C _
  have hm : 1 + ‖mv C u‖ + ‖mv C u'‖ ≤ max 1 A * (1 + ‖u‖ + ‖u'‖) := by
    have := le_max_left 1 A
    have := le_max_right 1 A
    nlinarith [norm_nonneg u, norm_nonneg u']
  calc |ψ (mv C u) - ψ (mv C u')| ≤ |L| * (1 + ‖mv C u‖ + ‖mv C u'‖) ^ p * ‖mv C u - mv C u'‖ := h
    _ ≤ |L| * (max 1 A * (1 + ‖u‖ + ‖u'‖)) ^ p * (A * ‖u - u'‖) := by gcongr
    _ = |L| * max 1 A ^ p * A * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by rw [mul_pow]; ring

lemma PseudoLipschitz.mul' {k : ℕ} {f g : (Fin k → ℝ) → ℝ} {Lf Lg : ℝ} {pf pg : ℕ}
    (hf : PseudoLipschitz f Lf pf) (hg : PseudoLipschitz g Lg pg) :
    PseudoLipschitz (fun u => f u * g u) ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) (pf + pg + 1) := by
  intro u u'
  set s := 1 + ‖u‖ + ‖u'‖
  have hs1 : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hfu : |f u| ≤ (|f 0| + |Lf|) * s ^ (pf + 1) :=
    (hf.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u']) _) (by positivity))
  have hgu : |g u'| ≤ (|g 0| + |Lg|) * s ^ (pg + 1) :=
    (hg.growth u').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) _) (by positivity))
  have hdf := hf.abs_const u u'
  have hdg := hg.abs_const u u'
  calc |f u * g u - f u' * g u'| = |f u * (g u - g u') + g u' * (f u - f u')| := by ring_nf
    _ ≤ |f u| * |g u - g u'| + |g u'| * |f u - f u'| := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
    _ ≤ ((|f 0| + |Lf|) * s ^ (pf + 1)) * (|Lg| * s ^ pg * ‖u - u'‖)
        + ((|g 0| + |Lg|) * s ^ (pg + 1)) * (|Lf| * s ^ pf * ‖u - u'‖) := by
        gcongr
    _ = ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) * s ^ (pf + pg + 1) * ‖u - u'‖ := by
        ring

lemma pseudoLipschitz_zero {k : ℕ} : PseudoLipschitz (fun _ : Fin k → ℝ => (0 : ℝ)) 0 0 := by
  intro u u'
  simp

lemma norm_comp_castLE_le {k a : ℕ} (h : a ≤ k) (u : Fin k → ℝ) : ‖(fun i : Fin a => u (Fin.castLE h i))‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _

lemma pseudoLipschitz_inp {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k a : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (inp σ φ k a) L p := by
  by_cases h : a ≤ k
  · obtain ⟨L, p, hL⟩ := hφ a
    refine ⟨|σ a| * |L|, p, fun u u' => ?_⟩
    simp only [inp, dif_pos h]
    have hb := hL.abs_const (fun i => u (Fin.castLE h i)) (fun i => u' (Fin.castLE h i))
    have hd : ‖(fun i : Fin a => u (Fin.castLE h i)) - (fun i => u' (Fin.castLE h i))‖ ≤ ‖u - u'‖ :=
      norm_comp_castLE_le h (u - u')
    rw [← mul_sub, abs_mul]
    calc |σ a| * |φ a (fun i => u (Fin.castLE h i)) - φ a (fun i => u' (Fin.castLE h i))|
        ≤ |σ a| * (|L| * (1 + ‖(fun i : Fin a => u (Fin.castLE h i))‖ + ‖(fun i : Fin a => u' (Fin.castLE h i))‖) ^ p
            * ‖(fun i : Fin a => u (Fin.castLE h i)) - (fun i => u' (Fin.castLE h i))‖) :=
          mul_le_mul_of_nonneg_left hb (abs_nonneg _)
      _ ≤ |σ a| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) := by
          gcongr
          · exact norm_comp_castLE_le h u
          · exact norm_comp_castLE_le h u'
      _ = |σ a| * |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by ring
  · refine ⟨0, 0, fun u u' => ?_⟩
    simp [inp, dif_neg h]

/-! ### Laws of large numbers for the rows of an iid Gaussian array -/

lemma weightLaw_eq_pi (n k : ℕ) : Limits.weightLaw n k = Measure.pi fun _ : Fin n => stdPi k := rfl

lemma memLp_two_of_pl {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    MemLp f 2 (stdPi k) := by
  rw [memLp_two_iff_integrable_sq hf.continuous.aestronglyMeasurable]
  exact Limits.integrable_pi_gaussian hf.sq (fun _ => 1)

/-- LLN for the rows: (1/n) Σ_i f(E i) → E f(ξ) in probability, f pseudo-Lipschitz. -/
lemma lln_rows {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ ξ, f ξ ∂(stdPi k)) := by
  refine CvP.of_le (fun ε n => ENNReal.ofReal (Var[f; stdPi k] / (n * ε ^ 2))) (fun ε hε => ?_)
    (fun ε hε => ?_)
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => Var[f; stdPi k] / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  · filter_upwards [eventually_gt_atTop 0] with n hn
    rw [weightLaw_eq_pi]
    exact lln_pi_gen (stdPi k) (memLp_two_of_pl hf) hn hε

/-- **LLN with a random coefficient matrix.** If C n E → Cs entrywise in probability, then
    (1/n) Σ_i ψ(C (E i)) → E ψ(Cs ξ), ξ ~ N(0, I_k), for pseudo-Lipschitz ψ. -/
theorem lln_mv {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (C : ∀ n, (Fin n → Fin k → ℝ) → Fin k → Fin k → ℝ) (Cs : Fin k → Fin k → ℝ)
    (hC : ∀ a b, CvP (fun n => Limits.weightLaw n k) (fun n E => C n E a b) (Cs a b)) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, ψ (mv (C n E) (E i))) / n)
      (∫ ξ, ψ (mv Cs ξ) ∂(stdPi k)) := by
  intro ε hε
  set c := ∫ ξ, ψ (mv Cs ξ) ∂(stdPi k)
  set A : ℝ := (∑ a, ∑ b, |Cs a b|) + k * k with hAdef
  have hA : 0 ≤ A := by positivity
  set B : (Fin k → ℝ) → ℝ := fun u => (1 + ‖u‖) ^ (p + 1) with hBdef
  have hB : PseudoLipschitz B (p + 1) p := Limits.pseudoLipschitz_one_add_norm_pow p
  set mB := ∫ u, B u ∂(stdPi k)
  set K1 : ℝ := |L| * (1 + 2 * A) ^ p * (k * k) with hK1
  have hK1nn : 0 ≤ K1 := by positivity
  set η : ℝ := min 1 (ε / (2 * (K1 * (|mB| + 1) + 1))) with hη
  have hη0 : 0 < η := lt_min one_pos (div_pos hε (by positivity))
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηK : K1 * η * (|mB| + 1) ≤ ε / 2 := by
    have h1 : η ≤ ε / (2 * (K1 * (|mB| + 1) + 1)) := min_le_right _ _
    have hpos : 0 ≤ K1 * (|mB| + 1) := by positivity
    calc K1 * η * (|mB| + 1) = (K1 * (|mB| + 1)) * η := by ring
      _ ≤ (K1 * (|mB| + 1)) * (ε / (2 * (K1 * (|mB| + 1) + 1))) := mul_le_mul_of_nonneg_left h1 hpos
      _ ≤ ε / 2 := by
          rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
          nlinarith
  -- the pointwise estimate when every entry of D is within η of Cs
  have hpt : ∀ D : Fin k → Fin k → ℝ, (∀ a b, |D a b - Cs a b| < η) →
      ∀ e, |ψ (mv D e) - ψ (mv Cs e)| ≤ K1 * η * B e := by
    intro D hD e
    have hsumD : (∑ a, ∑ b, |D a b|) ≤ A := by
      rw [hAdef]
      have : ∀ a b, |D a b| ≤ |Cs a b| + 1 := by
        intro a b
        have := hD a b
        have := abs_sub_abs_le_abs_sub (D a b) (Cs a b)
        linarith
      calc (∑ a, ∑ b, |D a b|) ≤ ∑ a, ∑ b, (|Cs a b| + 1) := sum_le_sum fun a _ => sum_le_sum fun b _ => this a b
        _ = (∑ a, ∑ b, |Cs a b|) + k * k := by simp [sum_add_distrib]
    have hsumCs : (∑ a, ∑ b, |Cs a b|) ≤ A := by rw [hAdef]; nlinarith [Nat.cast_nonneg (α := ℝ) k]
    have hsumDiff : (∑ a, ∑ b, |(D - Cs) a b|) ≤ k * k * η := by
      calc (∑ a, ∑ b, |(D - Cs) a b|) ≤ ∑ a : Fin k, ∑ b : Fin k, η :=
            sum_le_sum fun a _ => sum_le_sum fun b _ => (hD a b).le
        _ = k * k * η := by simp; ring
    have n1 : ‖mv D e‖ ≤ A * ‖e‖ := (norm_mv_le D e).trans (mul_le_mul_of_nonneg_right hsumD (norm_nonneg e))
    have n2 : ‖mv Cs e‖ ≤ A * ‖e‖ := (norm_mv_le Cs e).trans (mul_le_mul_of_nonneg_right hsumCs (norm_nonneg e))
    have n3 : ‖mv D e - mv Cs e‖ ≤ k * k * η * ‖e‖ := by
      rw [mv_sub_left]
      exact (norm_mv_le _ e).trans (mul_le_mul_of_nonneg_right hsumDiff (norm_nonneg e))
    have hb1 : 1 + ‖mv D e‖ + ‖mv Cs e‖ ≤ (1 + 2 * A) * (1 + ‖e‖) := by
      nlinarith [norm_nonneg e, mul_nonneg hA (norm_nonneg e)]
    have hb2 : ‖e‖ ≤ 1 + ‖e‖ := by linarith
    calc |ψ (mv D e) - ψ (mv Cs e)| ≤ |L| * (1 + ‖mv D e‖ + ‖mv Cs e‖) ^ p * ‖mv D e - mv Cs e‖ :=
          hψ.abs_const _ _
      _ ≤ |L| * ((1 + 2 * A) * (1 + ‖e‖)) ^ p * (k * k * η * (1 + ‖e‖)) := by
          gcongr
          exact n3.trans (mul_le_mul_of_nonneg_left hb2 (by positivity))
      _ = K1 * η * B e := by
          rw [hK1, hBdef, mul_pow]
          ring
  -- the events
  set E1 : ∀ n, Set (Fin n → Fin k → ℝ) := fun n => ⋃ a, ⋃ b, {E | η ≤ |C n E a b - Cs a b|}
  set E2 : ∀ n, Set (Fin n → Fin k → ℝ) := fun n => {E | 1 ≤ |(∑ i, B (E i)) / n - mB|}
  set E3 : ∀ n, Set (Fin n → Fin k → ℝ) := fun n => {E | ε / 2 ≤ |(∑ i, ψ (mv Cs (E i))) / n - c|}
  have hsub : ∀ n, 0 < n → {E : Fin n → Fin k → ℝ | ε ≤ |(∑ i, ψ (mv (C n E) (E i))) / n - c|}
      ⊆ E1 n ∪ E2 n ∪ E3 n := by
    intro n hn E hE
    by_contra hc
    simp only [Set.mem_union, not_or, E1, E2, E3, Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hc
    obtain ⟨⟨h1, h2⟩, h3⟩ := hc
    simp only [Set.mem_setOf_eq] at hE
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hdiff : |(∑ i, ψ (mv (C n E) (E i))) / n - (∑ i, ψ (mv Cs (E i))) / n|
        ≤ K1 * η * ((∑ i, B (E i)) / n) := by
      rw [← sub_div, abs_div, abs_of_pos hn', ← sum_sub_distrib, mul_div_assoc', mul_sum]
      refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hpt (C n E) h1 (E i))) hn'.le
    have hBavg : (∑ i, B (E i)) / n ≤ |mB| + 1 := by
      have := (abs_lt.mp h2).2
      linarith [le_abs_self mB]
    have hK : K1 * η * ((∑ i, B (E i)) / n) ≤ ε / 2 :=
      (mul_le_mul_of_nonneg_left hBavg (by positivity)).trans hηK
    have := abs_sub_le ((∑ i, ψ (mv (C n E) (E i))) / n) ((∑ i, ψ (mv Cs (E i))) / n) c
    linarith
  -- each event has vanishing probability
  have hE1 : Tendsto (fun n => Limits.weightLaw n k (E1 n)) atTop (𝓝 0) := by
    have hsum : Tendsto (fun n => ∑ a, ∑ b, Limits.weightLaw n k {E | η ≤ |C n E a b - Cs a b|})
        atTop (𝓝 0) := by
      have := tendsto_finset_sum (Finset.univ : Finset (Fin k)) fun a _ =>
        tendsto_finset_sum (Finset.univ : Finset (Fin k)) fun b _ => hC a b η hη0
      simpa using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le)
      (fun n => ?_)
    refine (measure_iUnion_fintype_le _ _).trans (sum_le_sum fun a _ => measure_iUnion_fintype_le _ _)
  have hE2 := lln_rows hB 1 one_pos
  have hE3 := lln_rows (PseudoLipschitz.comp_mv hψ Cs) (ε / 2) (by linarith)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hE1.add hE2).add hE3) (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  refine (measure_mono (hsub n hn)).trans ((measure_union_le _ _).trans ?_)
  gcongr
  exact measure_union_le _ _

/-! ### The random coefficient matrix of the resampled program -/

section Coef

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ)

/-- The coefficient matrix of the resampled program after k instructions (lower triangular). -/
def Lmat : (k : ℕ) → (Fin n → Fin k → ℝ) → Fin k → Fin k → ℝ
  | 0 => fun _ a => Fin.elim0 a
  | k + 1 => fun E a t => Fin.lastCases (motive := fun _ => ℝ)
      (cholRec mat (empGram σ φ (resG mat σ φ n k (initCol E))) k t)
      (fun a' => if h : (t : ℕ) < k then Lmat k (initCol E) a' ⟨t, h⟩ else 0) a

/-- The resampled G-vars are the coefficient matrix applied to the rows of the array. -/
theorem resG_eq_mv : ∀ (k : ℕ) (E : Fin n → Fin k → ℝ) (i : Fin n),
    resG mat σ φ n k E i = mv (Lmat mat σ φ n k E) (E i)
  | 0, E, i => funext fun a => a.elim0
  | k + 1, E, i => by
      funext a
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · show Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k (initCol E) i) _ (Fin.last k) = _
        simp only [Fin.snoc_last, mv, Lmat, Fin.lastCases_last]
        rfl
      · show Fin.snoc (α := fun _ => ℝ) (resG mat σ φ n k (initCol E) i) _ (Fin.castSucc a') = _
        rw [Fin.snoc_castSucc, resG_eq_mv k (initCol E) i]
        simp only [mv, Lmat, Fin.lastCases_castSucc]
        rw [Fin.sum_univ_castSucc]
        simp only [Fin.coe_castSucc, Fin.is_lt, dif_pos, Fin.val_last, lt_irrefl, dif_neg, not_false_eq_true,
          zero_mul, add_zero]
        rfl

end Coef

end TensorEngine.Programs
