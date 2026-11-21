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
  let x := F.input k (F.paddedHistory W k)
  have hin : vn (fun i : Fin (N (S.inputClass k)) => x i) ≤ β * Real.sqrt (N (S.inputClass k)) :=
    vn_le_of_abs_le h.β_nonneg fun i => h.bounded k hk (F.paddedHistory W k) i
  have hwidth := Real.sqrt_le_sqrt (hB.upper (S.inputClass k))
  have hM := opNormMax_nonneg S N W
  have hW : W ∈ operatorEvent S N (opNormMax S N W) := (mem_operatorEvent_iff S N hM).2 le_rfl
  -- The executed orientation uses the same operator bound for the original matrix.
  have hcol : F.col W k = fun i => applyOp S N W k x i := funext (h.step W k hk)
  rw [hcol]
  calc
    _ ≤ opNormMax S N W * vn (fun i : Fin (N (S.inputClass k)) => x i) :=
      oriented_operator_bound S W k x hM (hW (S.mat k))
    _ ≤ _ := mul_le_mul_of_nonneg_left (hin.trans (mul_le_mul_of_nonneg_left hwidth h.β_nonneg)) hM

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
  classical
  let n := N (S.outputClass k)
  let E := operatorEvent S N H
  let B := Real.sqrt R * H * β
  have hn : (0 : ℝ) < n := by exact_mod_cast hB.pos (S.outputClass k)
  have hB0 : 0 ≤ B := mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) hH) h.β_nonneg
  -- The output width absorbs the balance floor in the energy estimate.
  have henergy (W : WIdx S N → ℝ) (hW : W ∈ E) : vn (F.col W k) ≤ Real.sqrt n * B := by
    calc
      vn (F.col W k) ≤ opNormMax S N W * (β * Real.sqrt (R * ν)) := h.col_energy hB hk W
      _ ≤ H * (β * Real.sqrt (R * ν)) := mul_le_mul_of_nonneg_right
        ((mem_operatorEvent_iff S N hH).1 hW) (mul_nonneg h.β_nonneg (Real.sqrt_nonneg _))
      _ = Real.sqrt ν * B := by
        rw [Real.sqrt_mul (zero_le_one.trans hB.R_one_le)]
        dsimp only [B]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (hB.lower (S.outputClass k))) hB0
  have hint (j : Fin n) : IntegrableOn (fun W => F.col W k j) E (law S N) :=
    integrableOn_of_bounded S (h.meas k hk j) H fun W hW =>
      (abs_le_vn (F.col W k) j).trans (henergy W hW)
  -- Cauchy–Schwarz bounds the signed sum by the width times the mean bound.
  have hsum (W : WIdx S N → ℝ) (hW : W ∈ E) : ‖∑ j : Fin n, F.col W k j‖ ≤ (n : ℝ) * B := by
    rw [Real.norm_eq_abs]
    refine (abs_sum_le_sum_abs _ _).trans ((sum_abs_le_vn (F.col W k)).trans ?_)
    calc
      _ ≤ Real.sqrt n * (Real.sqrt n * B) := mul_le_mul_of_nonneg_left (henergy W hW) (Real.sqrt_nonneg _)
      _ = _ := by rw [← mul_assoc, Real.mul_self_sqrt hn.le]
  -- Swapping j and i preserves the restricted law and exchanges their integrals.
  let I (j : Fin n) := ∫ W in E, F.col W k j ∂law S N
  have hswap (j : Fin n) : I j = I i := by
    let π : CoordinatePerm N := swapPerm (S.outputClass k) j i
    calc
      I j = ∫ W in E, F.col (permuteWeights S π W) k j ∂law S N :=
        (setIntegral_permute S π H (h.meas k hk j)).symm
      _ = I i := by simp only [I, h.perm k hk, π, swapPerm_self, Equiv.swap_apply_left]
  have htotal : (∫ W in E, ∑ j : Fin n, F.col W k j ∂law S N) = (n : ℝ) * I i := by
    calc
      _ = ∑ j : Fin n, I j := integral_finsetSum univ fun j _ => hint j
      _ = ∑ _j : Fin n, I i := sum_congr rfl fun j _ => hswap j
      _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  -- Integrate the sum and cancel the positive number of output coordinates.
  have hb := norm_setIntegral_le_of_norm_le_const (μ := law S N) (s := E)
    (f := fun W => ∑ j : Fin n, F.col W k j) (measure_lt_top _ _) hsum
  rw [htotal, Real.norm_eq_abs, abs_mul, abs_of_pos hn, mul_assoc] at hb
  have hI : |I i| ≤ B * (law S N E).toReal := le_of_mul_le_mul_left hb hn
  change |I i / (law S N E).toReal| ≤ B
  rcases (ENNReal.toReal_nonneg (a := law S N E)).eq_or_lt with h0 | hpos
  · rw [← h0, div_zero, abs_zero]
    exact hB0
  · rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    exact hI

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
