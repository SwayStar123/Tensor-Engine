import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.StableDegree.Moments.Alg
import TensorEngine.Proofs.VardimPL.Energy

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {C : Type}

/-- A sum recursion e_j ≤ A + B Σ_(l<j) e_l gives e_k ≤ A (1 + B)^k. -/
lemma rec_bound {e : ℕ → ℝ} {A B : ℝ} (hB : 0 ≤ B) {k : ℕ}
    (h : ∀ j ≤ k, e j ≤ A + B * ∑ l ∈ range j, e l) : e k ≤ A * (1 + B) ^ k := by
  have key : ∀ j ≤ k, A + B * ∑ l ∈ range j, e l ≤ A * (1 + B) ^ j := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
        intro hj
        have h1 := ih (by omega)
        have h2 := h j (by omega)
        rw [sum_range_succ, pow_succ]
        nlinarith [mul_le_mul_of_nonneg_left h2 hB]
  exact (h k le_rfl).trans (key k le_rfl)

/-- An input map and its observed columns on the rectangular Gaussian seed. -/
structure ProfileRun (S : Spec C) (N : C → ℕ) where
  input : (k : ℕ) → (Fin k → ℕ → ℝ) → ℕ → ℝ
  col : (WIdx S N → ℝ) → (k : ℕ) → Fin (N (S.outputClass k)) → ℝ

namespace ProfileRun

variable {S : Spec C} {N : C → ℕ} (F : ProfileRun S N)

/-- The evaluator reads the zero-padded prefix in the native class of each column. -/
def paddedHistory (W : WIdx S N → ℝ) (k : ℕ) : Fin k → ℕ → ℝ := fun b => eg (F.col W b)

/-- The two obligations connecting observed columns to the shipped matrix primitives. -/
structure Executes (T : ℕ) : Prop where
  step : ∀ W k, k < T → ∀ i, F.col W k i = applyOp S N W k (F.input k (F.paddedHistory W k)) i
  meas : ∀ k < T, ∀ i, Measurable fun W => F.col W k i

/-- Clipped inputs are bounded and Lipschitz in Euclidean column norms, with exchangeable outputs in each class. -/
structure BoundedLip (T : ℕ) (ℓ : ℝ) (β : ℝ := ℓ) : Prop extends Executes F T where
  nonneg : 0 ≤ ℓ
  β_nonneg : 0 ≤ β
  bounded : ∀ k < T, ∀ G (i : Fin (N (S.inputClass k))), |F.input k G i| ≤ β
  lip : ∀ k < T, ∀ G G' : Fin k → ℕ → ℝ,
    rowNorm N (S.inputClass k) (F.input k G - F.input k G') ≤
      ℓ * ∑ b : Fin k, rowNorm N (S.outputClass b) (G b - G' b)
  perm : ∀ k < T, ∀ (π : CoordinatePerm N) W i,
    F.col (permuteWeights S π W) k i = F.col W k (π (S.outputClass k) i)

/-- The fourth power of the input defect is charged only to earlier columns of the original run. -/
structure Clipping (Fc : ℝ → ProfileRun S N) (T : ℕ) (Λ : ℝ) (P : ℕ)
    (D : ℕ → ℝ) (m : ℕ → ℕ) : Prop extends Executes F T where
  clipped : ∀ K : ℝ, 1 ≤ K → (Fc K).BoundedLip T (Λ * K ^ P)
  defect : ∀ s (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
    rowSize N (S.inputClass k) (F.input k (F.paddedHistory W k) - (Fc K).input k (F.paddedHistory W k)) ^ 4 ≤
      D s / K ^ s * (1 + ∑ b : Fin k, StableDeg.mom (m s) (F.col W b))

variable {F} {T : ℕ} {ℓ β A R ν : ℝ}

/-- P71 (4.7), (4.12) with the fan-in of the original matrix in either orientation. -/
theorem BoundedLip.col_energy (h : F.BoundedLip T ℓ β) (hB : Balanced N R ν) {k : ℕ} (hk : k < T)
    (W : WIdx S N → ℝ) : vn (F.col W k) ≤ opNormMax S N W * (β * Real.sqrt (R * ν)) := by
  sorry

/-- P71 Lemma 6, unnormalised column differences on the operator event. -/
theorem BoundedLip.col_seed_lipschitz (h : F.BoundedLip T ℓ β) (hB : Balanced N R ν) {k : ℕ} (hk : k < T)
    {H : ℝ} (hH : 0 ≤ H) {W W' : WIdx S N → ℝ} (hW : opNormMax S N W ≤ H) :
    vn (F.col W k - F.col W' k) ≤
      Real.sqrt R * β * Real.sqrt (∑ x, (W x - W' x) ^ 2) * (1 + H * ℓ) ^ k := by
  sorry

/-- P71 (4.13)–(4.14) bound a coordinate's conditional mean by the class energy. -/
theorem BoundedLip.eventMean_col (h : F.BoundedLip T ℓ β) (hB : Balanced N R ν) {k : ℕ} (hk : k < T)
    {H : ℝ} (hH : 0 ≤ H) (i : Fin (N (S.outputClass k))) :
    |eventMean S N H (fun W => F.col W k i)| ≤ Real.sqrt R * H * β := by
  sorry

/-- P71 (4.18)–(4.20) propagate input defects measured on the original prefix under the same seed. -/
theorem BoundedLip.col_gap_sq {Y : ProfileRun S N} (hy : Y.BoundedLip T ℓ β) (hx : F.Executes T)
    (hB : Balanced N R ν) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    StableDeg.mom 2 (F.col W k - Y.col W k) ≤
      R * (k + 1) * (1 + ℓ) ^ (2 * k) * (1 + opNormMax S N W) ^ (2 * (k + 1)) *
        ∑ l ∈ range (k + 1), rowSize N (S.inputClass l)
          (F.input l (F.paddedHistory W l) - Y.input l (F.paddedHistory W l)) ^ 2 := by
  sorry

theorem col_energy (h : F.BoundedLip T A) (hB : Balanced N R ν) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    vn (F.col W k) ≤ opNormMax S N W * (A * Real.sqrt (R * ν)) :=
  h.col_energy hB hk W

theorem col_seed_lipschitz (h : F.BoundedLip T A) (hB : Balanced N R ν) {k : ℕ} (hk : k < T)
    {H : ℝ} (hH : 0 ≤ H) {W W' : WIdx S N → ℝ} (hW : opNormMax S N W ≤ H) :
    vn (F.col W k - F.col W' k) ≤
      Real.sqrt R * A * Real.sqrt (∑ x, (W x - W' x) ^ 2) * (1 + H * A) ^ k :=
  h.col_seed_lipschitz hB hk hH hW

theorem eventMean_col (h : F.BoundedLip T A) (hB : Balanced N R ν) {k : ℕ} (hk : k < T)
    {H : ℝ} (hH : 0 ≤ H) (i : Fin (N (S.outputClass k))) :
    |eventMean S N H (fun W => F.col W k i)| ≤ Real.sqrt R * H * A :=
  h.eventMean_col hB hk hH i

theorem col_gap_sq {Y : ProfileRun S N} (hx : F.Executes T) (hy : Y.BoundedLip T A)
    (hB : Balanced N R ν) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    StableDeg.mom 2 (F.col W k - Y.col W k) ≤
      R * (k + 1) * (1 + A) ^ (2 * k) * (1 + opNormMax S N W) ^ (2 * (k + 1)) *
        ∑ l ∈ range (k + 1), rowSize N (S.inputClass l)
          (F.input l (F.paddedHistory W l) - Y.input l (F.paddedHistory W l)) ^ 2 :=
  hy.col_gap_sq hx hB hk W

end ProfileRun
end TensorEngine.Programs.ClipMom
