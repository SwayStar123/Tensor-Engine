/- The NETSOR master theorem for layered programs under Haar-orthogonal matrices (task 41), with the Gaussian limit.
   On the Gaussian space (`matsLaw`), matrix m is coupled with the orthogonal matrix `couple W_m X_m` (`coupled`),
   X_m the inputs of the uses of m in the Gaussian program, which in a layered program read only the matrices < m
   (`inputs_congr`). Matrix by matrix (`measure_split`) the coupled family is iid Haar (`map_coupled`), so the program
   on √n·O has law `haarMats`. Each Haar G-var differs from the Gaussian one by σ O (x^H − x^G) (O a contraction) plus
   σ (O x^G − W x^G/√n), of mean square ≤ σ² D ms(x^G) with the defect D → 0 in probability (`defect_le`) and
   ms(x^G) bounded (the Gaussian theorem); by induction the G-vars are close in mean square (`msToZero_coupled`), and
   the averages transfer (`avg_limit_transfer`): `netsor_layered_haar`. -/
import TensorEngine.Proofs.Programs.Univ.Haar.Defect
import TensorEngine.Proofs.Programs.Univ.Layered.Defs
import TensorEngine.Proofs.Programs.Stability.Inputs
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.ResampleLaw

open MeasureTheory ProbabilityTheory InnerProductSpace WithLp Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open Stab (ms MsToZero)

/-- The law of M independent Haar-orthogonal n × n matrices, entries scaled by √n (entry RMS 1, as `matsLaw`). -/
def haarMats (M n : ℕ) : Measure (Idx M n → ℝ) :=
  (Measure.pi fun _ : Fin M => haarLaw n).map (fun Os e => Real.sqrt n * Os e.1 e.2.1 e.2.2)

/-- The N(0, 1) entry law. -/
local notation "γ" => gaussianReal 0 1

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) {n : ℕ}

/-- The inputs of the uses of matrix m among the first K instructions (0 at the other instructions). -/
def inputs (W : Idx M n → ℝ) (m : Fin M) : Fin K → E n :=
  fun k => if mat k = m then toLp 2 fun j => φ k (gvarsR mat σ φ n k W j) else 0

/-- The orthogonal matrices coupled with the Gaussian family W. -/
def coupled (W : Idx M n → ℝ) (m : Fin M) : Matrix (Fin n) (Fin n) ℝ :=
  couple (Matrix.of (blk W m)) (inputs mat σ φ K W m)

/-- The family with entries √n O. -/
def scaled (n : ℕ) (Os : Fin M → Matrix (Fin n) (Fin n) ℝ) : Idx M n → ℝ :=
  fun e => Real.sqrt n * Os e.1 e.2.1 e.2.2

lemma haarMats_eq (M n : ℕ) : haarMats M n = (Measure.pi fun _ : Fin M => haarLaw n).map (scaled n) := rfl

/-! ### Dependence and measurability -/

variable {mat φ K}

/-- In a layered program the inputs of matrix m read only the matrices < m. -/
lemma inputs_congr (hL : Layered mat φ K) {m : Fin M} {W W' : Idx M n → ℝ}
    (h : ∀ w < m, ∀ i j, W (w, i, j) = W' (w, i, j)) : inputs mat σ φ K W m = inputs mat σ φ K W' m := by
  funext k
  unfold inputs
  split_ifs with hk
  · congr 2
    funext j
    refine hL k k.isLt _ _ fun s hs => ?_
    rw [← gvarsR_castLE mat σ φ n k.isLt.le W j s, ← gvarsR_castLE mat σ φ n k.isLt.le W' j s]
    exact gvarsR_indep_block σ n hL s (s.isLt.trans k.isLt) W W'
      (fun w (hw : w ≤ mat s) => h w (hw.trans_lt (hk ▸ hs))) j
  · rfl

lemma coupled_congr (hL : Layered mat φ K) {m : Fin M} {W W' : Idx M n → ℝ}
    (h : ∀ w ≤ m, ∀ i j, W (w, i, j) = W' (w, i, j)) : coupled mat σ φ K W m = coupled mat σ φ K W' m := by
  have hb : blk W m = blk W' m := funext fun i => funext fun j => h m le_rfl i j
  rw [coupled, coupled, hb, inputs_congr σ hL fun w hw => h w hw.le]

variable (hφm : ∀ k, Measurable (φ k))
include hφm

lemma measurable_inputs (m : Fin M) : Measurable fun W : Idx M n → ℝ => inputs mat σ φ K W m := by
  refine measurable_pi_iff.2 fun k => ?_
  unfold inputs
  split_ifs
  · exact measurable_of_coord fun j =>
      (hφm k).comp ((measurable_pi_apply j).comp (measurable_gvarsR mat σ hφm k))
  · exact measurable_const

omit hφm in
lemma measurable_blk (m : Fin M) : Measurable fun W : Idx M n → ℝ => Matrix.of (blk W m) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (m, i, j)

lemma measurable_coupled : Measurable fun W : Idx M n → ℝ => coupled mat σ φ K W := by
  refine measurable_pi_iff.2 fun m => ?_
  have h := measurable_couple (n := n) (K := K)
  have h2 : Measurable fun W : Idx M n → ℝ => (Matrix.of (blk W m), inputs mat σ φ K W m) :=
    (measurable_blk m).prodMk (measurable_inputs σ hφm m)
  have h3 := h.comp h2
  exact h3

omit hφm in
lemma measurable_scaled : Measurable (scaled (M := M) n) :=
  measurable_pi_iff.2 fun e => measurable_const.mul
    ((measurable_pi_apply e.2.2).comp ((measurable_pi_apply e.2.1).comp (measurable_pi_apply e.1)))

/-! ### The coupled family is iid Haar -/

omit hφm

lemma measurable_of : Measurable fun a : Fin n → Fin n → ℝ => Matrix.of a :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => (measurable_pi_apply j).comp (measurable_pi_apply i)

lemma blockLaw_map_of : (blockLaw γ n).map (fun a => Matrix.of a) = gaussMat n := by
  rw [← (measurePreserving_curry γ).map_eq, Measure.map_map measurable_of (MeasurableEquiv.curry _ _ _).measurable]
  rfl

/-- One block of a Gaussian array, coupled with fixed inputs, is Haar. -/
lemma blockLaw_couple_mem (X : Fin K → E n) {s : Set (Matrix (Fin n) (Fin n) ℝ)} (hs : MeasurableSet s) :
    blockLaw γ n {a | couple (Matrix.of a) X ∈ s} = haarLaw n s := by
  have hc := measurable_couple_left X
  rw [← map_couple X, Measure.map_apply hc hs, ← blockLaw_map_of, Measure.map_apply measurable_of (hc hs)]
  rfl

lemma join_eq_of_ne {m w : Fin M} (hw : w ≠ m) (a a' : Fin n → Fin n → ℝ) (b : Rest M n m → ℝ) (i j : Fin n) :
    join m a b (w, i, j) = join m a' b (w, i, j) := by
  simp [join, hw]

lemma blk_join_self (m : Fin M) (a : Fin n → Fin n → ℝ) (b : Rest M n m → ℝ) : blk (join m a b) m = a := by
  funext i j
  simp [blk, join]

include hφm

/-- **The coupled matrices are iid Haar.** -/
theorem map_coupled (hL : Layered mat φ K) :
    (matsLaw M n).map (fun W => coupled mat σ φ K W) = Measure.pi fun _ : Fin M => haarLaw n := by
  have hmeas := measurable_coupled σ hφm (mat := mat) (n := n) (K := K)
  refine (Measure.pi_eq fun s hs => ?_).symm
  set E : ℕ → Set (Idx M n → ℝ) := fun k => {W | ∀ m : Fin M, (m : ℕ) < k → coupled mat σ φ K W m ∈ s m}
  have hE : ∀ k, MeasurableSet (E k) := fun k => by
    have : E k = ⋂ m ∈ univ.filter (fun m : Fin M => (m : ℕ) < k),
        (fun W => coupled mat σ φ K W m) ⁻¹' s m := by
      ext W
      simp [E]
    rw [this]
    exact MeasurableSet.biInter (Set.toFinite _).countable fun m _ =>
      (measurable_pi_iff.1 hmeas m) (hs m)
  have key : ∀ k ≤ M, matsLaw M n (E k) = ∏ m : Fin M, if (m : ℕ) < k then haarLaw n (s m) else 1 := by
    intro k
    induction k with
    | zero => intro _; simp [E]
    | succ k ih =>
      intro hk
      set m0 : Fin M := ⟨k, hk⟩
      have hsplit : ∀ F, MeasurableSet F → matsLaw M n F
          = ∫⁻ b, blockLaw γ n {a | join m0 a b ∈ F} ∂restLaw γ M n m0 := fun F hF =>
        measure_split (μ := γ) m0 hF
      have hpt : ∀ b, blockLaw γ n {a | join m0 a b ∈ E (k + 1)}
          = blockLaw γ n {a | join m0 a b ∈ E k} * haarLaw n (s m0) := by
        intro b
        have hrest : ∀ a, (join m0 a b ∈ E k ↔ join m0 0 b ∈ E k) := fun a => by
          refine forall_congr' fun m => imp_congr_right fun hm => ?_
          rw [coupled_congr σ hL fun w hw i j => join_eq_of_ne (ne_of_lt (hw.trans_lt hm)) a 0 b i j]
        have hm0 : ∀ a, coupled mat σ φ K (join m0 a b) m0 = couple (Matrix.of a) (inputs mat σ φ K (join m0 0 b) m0) :=
          fun a => by
            rw [coupled, blk_join_self, inputs_congr σ hL fun w hw i j => join_eq_of_ne (ne_of_lt hw) a 0 b i j]
        have hsucc : ∀ a, (join m0 a b ∈ E (k + 1) ↔ join m0 a b ∈ E k ∧ coupled mat σ φ K (join m0 a b) m0 ∈ s m0) :=
          fun a => by
            simp only [E, Set.mem_ofPred_eq, Nat.lt_succ_iff_lt_or_eq, or_imp, forall_and]
            refine and_congr_right fun _ => ⟨fun h => h m0 rfl, fun h m hm => ?_⟩
            rwa [show m = m0 from Fin.ext hm]
        by_cases hb : join m0 0 b ∈ E k
        · have h1 : {a | join m0 a b ∈ E k} = Set.univ := Set.eq_univ_of_forall fun a => (hrest a).2 hb
          rw [h1, measure_univ, one_mul]
          simp_rw [hsucc, hm0, hrest, hb, true_and]
          exact blockLaw_couple_mem _ (hs m0)
        · have h1 : {a | join m0 a b ∈ E (k + 1)} = ∅ :=
            Set.eq_empty_of_forall_notMem fun a ha => hb ((hrest a).1 ((hsucc a).1 ha).1)
          have h2 : {a | join m0 a b ∈ E k} = ∅ := Set.eq_empty_of_forall_notMem fun a ha => hb ((hrest a).1 ha)
          rw [h1, h2, measure_empty, zero_mul]
      rw [hsplit _ (hE _), lintegral_congr fun b => hpt b, lintegral_mul_const' _ _ (measure_ne_top _ _),
        ← hsplit _ (hE _), ih (Nat.le_of_succ_le hk)]
      have hif : ∀ m : Fin M, (if (m : ℕ) < k + 1 then haarLaw n (s m) else 1)
          = (if (m : ℕ) < k then haarLaw n (s m) else 1) * (if m = m0 then haarLaw n (s m) else 1) := by
        intro m
        by_cases h1 : (m : ℕ) < k
        · simp [h1, Nat.lt_succ_of_lt h1, show m ≠ m0 from fun h => by simp [h, m0] at h1]
        · by_cases h2 : m = m0
          · simp [h2, m0]
          · have : ¬ (m : ℕ) < k + 1 := fun h => h2 (Fin.ext (by simp [m0]; omega))
            simp [h1, h2, this]
      rw [prod_congr rfl fun m _ => hif m, prod_mul_distrib, prod_ite_eq' univ m0, ite_eq_left (mem_univ m0)]
  rw [Measure.map_apply hmeas (MeasurableSet.univ_pi hs)]
  have hEM : (fun W => coupled mat σ φ K W) ⁻¹' Set.univ.pi s = E M := by
    ext W
    simp [E]
  rw [hEM, key M le_rfl]
  exact prod_congr rfl fun m _ => ite_eq_left m.isLt

/-- The program on the coupled family has the law of the program under `haarMats`. -/
theorem haarMats_eq_map (hL : Layered mat φ K) :
    haarMats M n = (matsLaw M n).map fun W => scaled n (coupled mat σ φ K W) := by
  rw [haarMats_eq, ← map_coupled σ hφm hL]
  exact Measure.map_map measurable_scaled (measurable_coupled σ hφm (mat := mat))

end TensorEngine.Programs.Univ.Haar
