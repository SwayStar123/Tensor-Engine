/- The VarDim forward program as a design of the measurable induction (gaps G5a, G9; target (a) of the non-PL VarDim
   problem).

   At a positive profile n the executed program is the padded square program of width N = max n (`resampled_law`),
   whose input of matrix a is x̃_a scaled by √N/√n_s on the first n_s rows of its source class s and 0 below
   (`rowWeighted_paddedInput`). With windows n_c (and N), rate width min n, no opposite-class uses, this is a design
   (`vardimDesign`), so every class-c average of a Borel test of the class converges at rate (min n)⁻² to its mean
   under the regression law μ_T (`borel_class_rate`). -/
import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.VardimRate.Forward

open MeasureTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ}

/-- The padded weight of input a in row i: √N/√n_s on the first n_s rows of the source class s of a's matrix. -/
def padWeight (n : C → ℕ) (a i : ℕ) : ℝ :=
  if i < n (S.source (S.mat a)) then √(outerWidth n : ℝ) / √(n (S.source (S.mat a)) : ℝ) else 0

/-- The padded input is the row-wise input x̃_a = rowGate_a weighted per row, one weight per matrix. -/
lemma rowWeighted_paddedInput (hf : S.Forward T) (n : C → ℕ) :
    RowWeighted S.mat (fun _ => false) (fun _ => 1) (rowGate S T) (paddedInput S T n) (outerWidth n)
      (padWeight S n) := by
  refine ⟨fun k G a i => ?_, fun a b hab => ?_⟩
  · unfold GenX.xin inp paddedInput padWeight
    by_cases ha : a ≤ k
    · simp only [ha, ↓reduceDIte, one_mul]
      by_cases haT : a < T
      · have hc : S.inputClass a = S.source (S.mat a) := by simp [Spec.inputClass, hf a haT]
        rw [hc]
        split_ifs <;> simp
      · simp [rowGate, haT]
    · simp [ha]
  · funext i
    simp only [padWeight, (cls_false_iff S.mat).1 hab]

omit [DecidableEq C] in
/-- (1/N) Σ_i w_a(i)² g_i is the average of g over the first n_s rows. -/
lemma padWeight_sq {n : C → ℕ} (hn : ∀ c, 0 < n c) (a : ℕ) (g : Fin (outerWidth n) → ℝ) :
    (outerWidth n : ℝ)⁻¹ * ∑ i : Fin (outerWidth n), padWeight S n a i ^ 2 * g i
      = winAvg (n (S.source (S.mat a))) g := by
  set s := S.source (S.mat a)
  have hs : (0 : ℝ) < n s := Nat.cast_pos.2 (hn s)
  have hN : (0 : ℝ) < outerWidth n := Nat.cast_pos.2 ((hn s).trans_le (le_sup (mem_univ s)))
  have e : ∀ i : Fin (outerWidth n), padWeight S n a i ^ 2 * g i
      = (outerWidth n / n s : ℝ) * (if (i : ℕ) < n s then g i else 0) := fun i => by
    unfold padWeight
    split_ifs
    · rw [div_pow, Real.sq_sqrt hN.le, Real.sq_sqrt hs.le]
    · simp
  rw [winAvg, sum_congr rfl fun i _ => e i, ← mul_sum, ← mul_assoc]
  congr 1
  field_simp

omit [DecidableEq C] in
lemma le_outerWidth (n : C → ℕ) (c : C) : n c ≤ outerWidth n := le_sup (mem_univ c)

variable [Nonempty C]

omit [DecidableEq C] in
lemma minDim_pos {n : C → ℕ} (hn : ∀ c, 0 < n c) : 0 < minDim n :=
  (lt_inf'_iff _).2 fun c _ => hn c

omit [DecidableEq C] in
lemma minDim_le (n : C → ℕ) (c : C) : minDim n ≤ n c := inf'_le _ (mem_univ c)

/-- **The VarDim design**: profiles n > 0, width max n, class windows n_c (none: the full width), rate width min n. -/
def vardimDesign (P : MeasProgram S T) (hf : S.Forward T) :
    Design S.mat (fun _ => false) (fun _ => 1) (rowGate S T) where
  ι := {n : C → ℕ // ∀ c, 0 < n c}
  O := Option C
  N z := outerWidth z.1
  m z := minDim z.1
  r z o := o.elim (outerWidth z.1) z.1
  full := none
  oIn a := some (S.source (S.mat a))
  wt z := padWeight S z.1
  X z := paddedInput S T z.1
  meas z := measurable_paddedInput S P z.1
  weighted z := rowWeighted_paddedInput S hf z.1
  wt_sq z a g := padWeight_sq S z.2 a g
  opp _ a t h := absurd (congrArg Fin.val h) (by simp [cls, oppClass, bClass]; omega)
  r_full _ := rfl
  m_pos z := minDim_pos z.2
  m_le z o := by
    cases o with
    | none => exact (minDim_le z.1 (Classical.arbitrary C)).trans (le_outerWidth z.1 _)
    | some c => exact minDim_le z.1 c
  r_le z o := by
    cases o with
    | none => exact le_rfl
    | some c => exact le_outerWidth z.1 c

omit [Nonempty C] in
/-- On the class-c rows the cropped history is the masked padded row. -/
lemma empiricalAverage_crop (n : C → ℕ) {k : ℕ} (G : Seeds n k) (c : C) (ψ : (Fin k → ℝ) → ℝ) :
    empiricalAverage S n (cropHistory S n G) c ψ = winAvg (n c) fun i => classTest S c ψ (G i) := by
  rw [winAvg_eq (le_outerWidth n c), empiricalAverage, div_eq_inv_mul]
  refine congrArg _ (sum_congr rfl fun i _ => congrArg ψ (funext fun t => ?_))
  by_cases ht : S.outputClass t = c
  · have hi : (i : ℕ) < n (S.outputClass t) := by simpa only [ht] using i.isLt
    simp only [history, if_pos ht, cropHistory, dif_pos hi]
    exact congrArg (fun r => G r t) (Fin.ext rfl)
  · simp only [history, ht, ↓reduceIte]

omit [Fintype C] [Nonempty C] in
lemma measurable_classTest {k : ℕ} (c : C) {ψ : (Fin k → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable (classTest S c ψ) :=
  hψ.comp (measurable_pi_iff.2 fun t => by
    split_ifs
    exacts [measurable_pi_apply t, measurable_const])

omit [Nonempty C] [DecidableEq C] in
lemma prefixRows_self (n : C → ℕ) (E : Seeds n T) : prefixRows T E = E :=
  funext fun i => funext fun t => eg_of_lt (E i) t

/-- **The class rate on the regression law**: for a forward moment-free program with Borel inputs and a test class
    containing the inputs, every class-c average of a Borel test in the class is within ε of its regression-law mean
    except with probability ≤ K (min n)⁻², at every positive profile. -/
theorem borel_class_rate (P : MeasProgram S T) (hf : S.Forward T) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) Tc) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Tc T (classTest S c ψ)) {ε : ℝ} (hε : 0 < ε) :
    ProfileBound 2 fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      ∫ u, classTest S c ψ u ∂limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) T|} := by
  set D := vardimDesign S P hf
  set a := ∫ u, classTest S c ψ u ∂limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) T
  have hcm := measurable_classTest S c hψm
  obtain ⟨K, hK, h⟩ := (prefixInvariant_all D (measurable_rowGate S P) hT T).rate _ hcm hψ (some c) ε hε
  refine ⟨K.toNNReal, fun n hn => ?_⟩
  let B : Set (Fin T → ℕ → ℝ) := {H | ε ≤ |empiricalAverage S n H c ψ - a|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((measurable_empiricalAverage_history S n c hψm).sub_const a).abs
  have e : law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|}
      = Limits.weightLaw (D.N ⟨n, hn⟩) T (devEvent D T ⟨n, hn⟩ (some c) (classTest S c ψ) ε) := by
    change law S n ((fun W => execute S n W T) ⁻¹' B) = _
    rw [← Measure.map_apply (measurable_execute S P n le_rfl) hB, resampled_law S P hf le_rfl n hn,
      Measure.map_apply (measurable_cropped_resampled S P n) hB]
    congr 1
    ext E
    simp only [B, Set.mem_preimage, Set.mem_ofPred_eq, empiricalAverage_crop, resampled, prefixRows_self]
    rfl
  refine le_of_eq_of_le e ?_
  rw [ENNReal.coe_toNNReal hK, ← ENNReal.inv_pow, ← div_eq_mul_inv]
  exact h ⟨n, hn⟩

end TensorEngine.VardimReal.Forward
