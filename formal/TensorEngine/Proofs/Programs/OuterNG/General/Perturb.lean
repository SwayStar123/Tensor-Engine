/- Deterministic perturbation and W-free post-processing bounds for G10 (Part I §§1.1, 8): full-matrix perturbation
   (`lemma_trunc_a`) and the Π-Lipschitz bound for the W-free replay `Φ(x⁰, S)` (`wFreeRows_lipschitz`). -/
import TensorEngine.Proofs.Programs.OuterNG.Staged.Defs
import TensorEngine.Proofs.Programs.OuterNG.Staged.Moments
import TensorEngine.Proofs.Programs.OuterNG.Staged.Pathwise

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

/-- Scaled operator norm `‖W_w / √n‖_op` of matrix `w` in draw `x` (Part I §1.1). -/
def matOpNorm {n : ℕ} (x : PrimitiveDraw M V n) (w : Fin M) : ℝ :=
  Univ.opNorm fun i j => blk x.2 w i j / Real.sqrt n

/-- Scaled operator norm `‖(W_w − W'_w) / √n‖_op` across draws `x, x'` (Part I §8). -/
def matOpNormDiff {n : ℕ} (x x' : PrimitiveDraw M V n) (w : Fin M) : ℝ :=
  Univ.opNorm fun i j => (blk x.2 w i j - blk x'.2 w i j) / Real.sqrt n

/-- Sum of scaled matrix operator norms `Σ_w ‖W_w / √n‖_op` (Part I §1.1). -/
def sumOpNorm {n : ℕ} (x : PrimitiveDraw M V n) : ℝ :=
  ∑ w : Fin M, matOpNorm x w

/-- Maximum scaled operator-norm difference `max_w ‖(W_w − W'_w) / √n‖_op` (Part I §8). -/
def maxOpNormDiff {n : ℕ} (x x' : PrimitiveDraw M V n) : ℝ :=
  ‖fun w : Fin M => matOpNormDiff x x' w‖

/-- Size parameter `Λ(x) = 1 + Σ_w ‖W_w / √n‖_op + ‖P.rows K c x‖` (Part I §1.1). -/
def Lambda (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) : ℝ :=
  1 + sumOpNorm x + ‖P.rows K c x‖

lemma matOpNorm_nonneg {n : ℕ} (x : PrimitiveDraw M V n) (w : Fin M) : 0 ≤ matOpNorm x w :=
  Univ.opNorm_nonneg _

lemma matOpNormDiff_nonneg {n : ℕ} (x x' : PrimitiveDraw M V n) (w : Fin M) : 0 ≤ matOpNormDiff x x' w :=
  Univ.opNorm_nonneg _

lemma sumOpNorm_nonneg {n : ℕ} (x : PrimitiveDraw M V n) : 0 ≤ sumOpNorm x :=
  Finset.sum_nonneg fun w _ => matOpNorm_nonneg x w

lemma maxOpNormDiff_nonneg {n : ℕ} (x x' : PrimitiveDraw M V n) : 0 ≤ maxOpNormDiff x x' :=
  norm_nonneg _

lemma matOpNorm_le_sumOpNorm {n : ℕ} (x : PrimitiveDraw M V n) (w : Fin M) : matOpNorm x w ≤ sumOpNorm x :=
  Finset.single_le_sum (f := matOpNorm x) (fun _ _ => matOpNorm_nonneg x _) (Finset.mem_univ w)

lemma matOpNormDiff_le_maxOpNormDiff {n : ℕ} (x x' : PrimitiveDraw M V n) (w : Fin M) :
    matOpNormDiff x x' w ≤ maxOpNormDiff x x' := by
  rw [← Real.norm_of_nonneg (matOpNormDiff_nonneg x x' w)]
  exact norm_le_pi_norm (fun w => matOpNormDiff x x' w) w

lemma one_le_Lambda (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    1 ≤ Lambda P K c x := by
  unfold Lambda
  linarith [sumOpNorm_nonneg x, norm_nonneg (P.rows K c x)]

/-- Adding lines only appends slots, so `‖P.rows k c x‖` is monotone in `k`. -/
lemma norm_rows_mono (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n k K : ℕ} (hk : k ≤ K)
    (x : PrimitiveDraw M V n) : ‖P.rows k c x‖ ≤ ‖P.rows K c x‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  rw [← rows_mapSlot P c x hk α j]
  exact (norm_le_pi_norm (P.rows K c x α) _).trans (norm_le_pi_norm (P.rows K c x) α)

/-- The scalar multiplier of a step: `|σ|` for a MatMul, `0` otherwise. -/
private def stepScale (s : PrimitiveStep M V) : ℝ :=
  match s with
  | .matMul _ _ σ => |σ|
  | _ => 0

private lemma stepScale_nonneg (s : PrimitiveStep M V) : 0 ≤ stepScale s := by
  cases s with
  | register => exact le_rfl
  | matMul _ _ σ => exact abs_nonneg σ
  | input _ => exact le_rfl

private lemma opFactor_le_stepScale_mul (s : PrimitiveStep M V) {n : ℕ} (x : PrimitiveDraw M V n) :
    opFactor s x ≤ stepScale s * sumOpNorm x := by
  cases s with
  | register => simp [opFactor, stepScale]
  | input _ => simp [opFactor, stepScale]
  | matMul w _ σ =>
    simp only [opFactor, stepScale]
    exact mul_le_mul_of_nonneg_left (matOpNorm_le_sumOpNorm x w) (abs_nonneg σ)

/-- Across draws sharing `x⁰`, a step's G-var moves by at most `stepScale · maxOpNormDiff · ‖h‖`. -/
private lemma sqrt_ms_stepValue_sub_draw_le (s : PrimitiveStep M V) {n : ℕ} {x x' : PrimitiveDraw M V n}
    (hx : x.1 = x'.1) (h : Fin n → ℝ) :
    Real.sqrt (Stab.ms fun α => stepValue s x h α - stepValue s x' h α) ≤
      stepScale s * maxOpNormDiff x x' * ‖h‖ := by
  cases s with
  | register => simp [Stab.ms, stepScale]
  | input v => simp [Stab.ms, stepScale, hx]
  | matMul w t σ =>
    let B : Fin n → Fin n → ℝ := fun i j => (blk x.2 w i j - blk x'.2 w i j) / Real.sqrt n
    have hB : Univ.opNorm B ≤ maxOpNormDiff x x' := matOpNormDiff_le_maxOpNormDiff x x' w
    have hrms : Real.sqrt (Stab.ms h) ≤ ‖h‖ := sqrt_ms_le_norm h
    have hfin (h1 : Real.sqrt (Stab.ms fun α => stepValue (.matMul w t σ) x h α -
        stepValue (.matMul w t σ) x' h α) ≤ |σ| * Univ.opNorm B * Real.sqrt (Stab.ms h)) :
        Real.sqrt (Stab.ms fun α => stepValue (.matMul w t σ) x h α -
          stepValue (.matMul w t σ) x' h α) ≤ stepScale (.matMul w t σ) * maxOpNormDiff x x' * ‖h‖ := by
      refine h1.trans ?_
      simp only [stepScale]
      exact mul_le_mul (mul_le_mul_of_nonneg_left hB (abs_nonneg σ)) hrms (Real.sqrt_nonneg _)
        (mul_nonneg (abs_nonneg σ) (maxOpNormDiff_nonneg x x'))
    cases t
    · refine hfin ?_
      have he : (fun α => stepValue (.matMul w false σ) x h α - stepValue (.matMul w false σ) x' h α) =
          fun α => σ * ∑ j, B α j * h j := by
        funext α
        simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
        rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [B]
        ring
      rw [he]
      exact sqrt_ms_mul_le σ B h
    · refine hfin ?_
      have he : (fun α => stepValue (.matMul w true σ) x h α - stepValue (.matMul w true σ) x' h α) =
          fun α => σ * ∑ j, B j α * h j := by
        funext α
        simp only [stepValue, ↓reduceIte, Ops.linearT_apply]
        rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [B]
        ring
      rw [he]
      refine (sqrt_ms_mul_le σ (fun i j => B j i) h).trans_eq ?_
      rw [Univ.opNorm_transpose]

/-- **Lemma TRUNC(a)** (Part I §8, Theorem T step-2 input): across two draws sharing `x⁰`, rows move in
    `traceDistance` by at most a polynomial in `1 + ‖c‖ + Λ(x) + Λ(x')` times `maxOpNormDiff x x'`. -/
theorem lemma_trunc_a (P : PrimitiveProgram M V d) (K : ℕ) :
    ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧
      ∀ (c : Fin d → ℝ) {n : ℕ} (x x' : PrimitiveDraw M V n), x.1 = x'.1 →
        traceDistance (P.rows K c x) (P.rows K c x') ≤
          A * (1 + ‖c‖ + Lambda P K c x + Lambda P K c x') ^ D * maxOpNormDiff x x' := by
  induction K with
  | zero =>
    refine ⟨0, 0, le_rfl, fun c n x x' _ => ?_⟩
    rw [traceDistance, Finset.sum_eq_zero fun j _ => Fin.elim0 j, Real.sqrt_zero, zero_mul, zero_mul]
  | succ k ih =>
    obtain ⟨A₀, D₀, hA₀, hih⟩ := ih
    obtain ⟨L, hL, p, hreg⟩ := abs_reg_sub_le (P.line k)
    let s := stepScale (P.step k)
    have hs : 0 ≤ s := stepScale_nonneg (P.step k)
    let C₁ : ℝ := 1 + (1 + s) * (L * (2 : ℝ) ^ p * (1 + (P.line k).order))
    have hC₁0 : 0 ≤ C₁ := by
      dsimp only [C₁]
      positivity
    let A : ℝ := C₁ * A₀ + s
    have hA : 0 ≤ A := by
      dsimp only [A]
      positivity
    let D : ℕ := D₀ + p + 1
    refine ⟨A, D, hA, fun c n x x' hx => ?_⟩
    set X := P.rows k c x
    set X' := P.rows k c x'
    set U := 1 + ‖c‖ + Lambda P (k + 1) c x + Lambda P (k + 1) c x'
    set U₀ := 1 + ‖c‖ + Lambda P k c x + Lambda P k c x'
    have hU₀1 : 1 ≤ U₀ := by
      dsimp only [U₀]
      linarith [norm_nonneg c, one_le_Lambda P k c x, one_le_Lambda P k c x']
    have hUle : U₀ ≤ U := by
      dsimp only [U₀, U, Lambda]
      linarith [norm_rows_mono P c k.le_succ x, norm_rows_mono P c k.le_succ x']
    have hU1 : 1 ≤ U := hU₀1.trans hUle
    have hU0 : 0 ≤ U := zero_le_one.trans hU1
    have hΔ : traceDistance X X' ≤ A₀ * U ^ D₀ * maxOpNormDiff x x' :=
      (hih c x x' hx).trans (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hU₀1) hUle D₀) hA₀)
        (maxOpNormDiff_nonneg x x'))
    -- Register move R via `abs_reg_sub_le` at equal scalars.
    let u : Fin n → ℝ := fun α => ‖X α - X' α‖
    have hu : Real.sqrt (Stab.ms u) ≤ traceDistance X X' := sqrt_ms_norm_le X X'
    have hmean : (∑ γ, u γ) / n ≤ traceDistance X X' := (mean_le_sqrt_ms u).trans hu
    have hbase : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖ ≤ 2 * U := by
      dsimp only [U, Lambda, X, X']
      linarith [norm_nonneg c, sumOpNorm_nonneg x, sumOpNorm_nonneg x',
        norm_rows_mono P c k.le_succ x, norm_rows_mono P c k.le_succ x']
    set E := L * (2 * U) ^ p
    have hE₀ : 0 ≤ E := by
      dsimp only [E]
      positivity
    set R := Real.sqrt (Stab.ms fun α => (P.line k).reg c X α - (P.line k).reg c X' α)
    have hR : R ≤ E * (1 + (P.line k).order) * traceDistance X X' := by
      have hpt (α : Fin n) : |(P.line k).reg c X α - (P.line k).reg c X' α| ≤
          E * ((P.line k).order * ((∑ γ, u γ) / n)) + E * u α := by
        refine (hreg c c X X' α).trans ?_
        rw [sub_self, norm_zero, zero_add]
        have hLle : L * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p ≤ E :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p) hL
        have hsum0 : 0 ≤ u α + (P.line k).order * ((∑ γ, u γ) / n) := by
          have : 0 ≤ u α := norm_nonneg _
          have : 0 ≤ ∑ γ, u γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity
        calc _ ≤ E * (u α + (P.line k).order * ((∑ γ, u γ) / n)) := mul_le_mul_of_nonneg_right hLle hsum0
          _ = _ := by ring
      have hms := sqrt_ms_le (A := E * ((P.line k).order * ((∑ γ, u γ) / n))) (B := E) (u := u)
        (by
          have : 0 ≤ ∑ γ, u γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity)
        hE₀ (fun _ => norm_nonneg _) hpt
      calc R ≤ _ := hms
        _ ≤ E * ((P.line k).order * traceDistance X X') + E * traceDistance X X' :=
          add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg _)) hE₀)
            (mul_le_mul_of_nonneg_left hu hE₀)
        _ = _ := by ring
    -- Register sup norm is bounded by ‖P.rows (k + 1) c x‖ ≤ U.
    have hregNorm : ‖(P.line k).reg c X‖ ≤ U := by
      have h1 : ‖(P.line k).reg c X‖ ≤ ‖P.rows (k + 1) c x‖ := by
        refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α => ?_
        have heq : (P.line k).reg c X α = P.rows (k + 1) c x α (Fin.natAdd (k + 1) (Fin.last k)) := by
          dsimp only [X]
          rw [rows_succ, next_last_reg]
        rw [heq]
        exact (norm_le_pi_norm (P.rows (k + 1) c x α) _).trans (norm_le_pi_norm (P.rows (k + 1) c x) α)
      dsimp only [U, Lambda]
      linarith [norm_nonneg c, sumOpNorm_nonneg x, sumOpNorm_nonneg x', norm_nonneg (P.rows (k + 1) c x')]
    -- G-var move split across draws and across registers.
    have hG : Real.sqrt (Stab.ms fun α => stepValue (P.line k).step x ((P.line k).reg c X) α -
        stepValue (P.line k).step x' ((P.line k).reg c X') α) ≤ s * maxOpNormDiff x x' * U + s * U * R := by
      have h1 := sqrt_ms_stepValue_sub_le_two (P.step k) x x' ((P.line k).reg c X) ((P.line k).reg c X')
      have h2 : Real.sqrt (Stab.ms fun α => stepValue (P.step k) x ((P.line k).reg c X) α -
          stepValue (P.step k) x' ((P.line k).reg c X) α) ≤ s * maxOpNormDiff x x' * U :=
        (sqrt_ms_stepValue_sub_draw_le (P.step k) hx _).trans
          (mul_le_mul_of_nonneg_left hregNorm (mul_nonneg hs (maxOpNormDiff_nonneg x x')))
      have h3 : opFactor (P.step k) x' ≤ s * U := by
        refine (opFactor_le_stepScale_mul (P.step k) x').trans (mul_le_mul_of_nonneg_left ?_ hs)
        dsimp only [U, Lambda]
        linarith [norm_nonneg c, sumOpNorm_nonneg x, norm_nonneg (P.rows (k + 1) c x),
          norm_nonneg (P.rows (k + 1) c x')]
      exact h1.trans (add_le_add h2 (mul_le_mul_of_nonneg_right h3 (Real.sqrt_nonneg _)))
    have h1Up1 : 1 ≤ U ^ (p + 1) := one_le_pow₀ hU1
    have hD0 : D ≠ 0 := by
      dsimp only [D]
      omega
    have hUD : U ≤ U ^ D := le_self_pow₀ hU1 hD0
    have hT0 : 0 ≤ traceDistance X X' := Real.sqrt_nonneg _
    have h1sU : 1 + s * U ≤ (1 + s) * U := by
      rw [add_mul, one_mul]
      linarith
    have hstep : traceDistance (P.rows (k + 1) c x) (P.rows (k + 1) c x') ≤
        traceDistance X X' + (1 + s * U) * R + s * U * maxOpNormDiff x x' := by
      rw [rows_succ, rows_succ]
      calc traceDistance ((P.line k).next c x X) ((P.line k).next c x' X')
          ≤ traceDistance X X' +
              Real.sqrt (Stab.ms fun α => stepValue (P.line k).step x ((P.line k).reg c X) α -
                stepValue (P.line k).step x' ((P.line k).reg c X') α) + R :=
            traceDistance_next_le (P.line k) c c x x' X X'
        _ ≤ traceDistance X X' + (s * maxOpNormDiff x x' * U + s * U * R) + R :=
            add_le_add (add_le_add le_rfl hG) le_rfl
        _ = traceDistance X X' + (1 + s * U) * R + s * U * maxOpNormDiff x x' := by ring
    calc traceDistance (P.rows (k + 1) c x) (P.rows (k + 1) c x')
        ≤ traceDistance X X' + (1 + s) * U * (E * (1 + (P.line k).order) * traceDistance X X') +
            s * U * maxOpNormDiff x x' := by
          refine hstep.trans (add_le_add (add_le_add le_rfl ?_) le_rfl)
          exact mul_le_mul h1sU hR (Real.sqrt_nonneg _) (mul_nonneg (by linarith) hU0)
      _ = (1 + (1 + s) * (L * (2 : ℝ) ^ p * (1 + (P.line k).order)) * U ^ (p + 1)) * traceDistance X X' +
            s * U * maxOpNormDiff x x' := by
          dsimp only [E]
          rw [mul_pow, pow_succ]
          ring
      _ ≤ (C₁ * U ^ (p + 1)) * traceDistance X X' + s * U ^ D * maxOpNormDiff x x' := by
          refine add_le_add (mul_le_mul_of_nonneg_right ?_ hT0)
            (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hUD hs) (maxOpNormDiff_nonneg x x'))
          dsimp only [C₁]
          rw [add_mul, one_mul]
          exact add_le_add h1Up1 le_rfl
      _ ≤ (C₁ * U ^ (p + 1)) * (A₀ * U ^ D₀ * maxOpNormDiff x x') + s * U ^ D * maxOpNormDiff x x' :=
          add_le_add (mul_le_mul_of_nonneg_left hΔ (mul_nonneg hC₁0 (pow_nonneg hU0 _))) le_rfl
      _ = A * U ^ D * maxOpNormDiff x x' := by
          have hUexp : U ^ (p + 1) * U ^ D₀ = U ^ D := by
            dsimp only [D]
            rw [← pow_add]
            congr 1
            omega
          dsimp only [A]
          calc (C₁ * U ^ (p + 1)) * (A₀ * U ^ D₀ * maxOpNormDiff x x') + s * U ^ D * maxOpNormDiff x x'
              = C₁ * A₀ * (U ^ (p + 1) * U ^ D₀) * maxOpNormDiff x x' + s * U ^ D * maxOpNormDiff x x' := by ring
            _ = C₁ * A₀ * U ^ D * maxOpNormDiff x x' + s * U ^ D * maxOpNormDiff x x' := by rw [hUexp]
            _ = (C₁ * A₀ + s) * U ^ D * maxOpNormDiff x x' := by ring

/-- W-free G-var of a step: `0` on a register, `x⁰` on an input, and `s` on a MatMul. -/
def wFreeStepValue (st : PrimitiveStep M V) {n : ℕ} (x₀ : Fin n → Fin V → ℝ) (s : Fin n → ℝ) (α : Fin n) : ℝ :=
  match st with
  | .register => 0
  | .input v => x₀ α v
  | .matMul _ _ _ => s α

/-- One line of the W-free replay `Φ(x⁰, S)`: inputs from `x⁰`, MatMul outputs from `s` (Part I §§1.1, 8). -/
def Line.nextWFree {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ} (x₀ : Fin n → Fin V → ℝ)
    (s : Fin n → ℝ) (X : Rows n (k + k)) (α : Fin n) : Fin ((k + 1) + (k + 1)) → ℝ :=
  Fin.append (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.castAdd k j)) (wFreeStepValue ℓ.step x₀ s α))
    (Fin.snoc (α := fun _ => ℝ) (fun j => X α (Fin.natAdd k j)) (ℓ.reg c X α))

/-- W-free replay `Φ(x⁰, S)` of the first `k` lines from initial vectors `x⁰` and MatMul outputs `S` (Part I §8). -/
def wFreeRows (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x₀ : Fin n → Fin V → ℝ)
    (S : Rows n K) : (k : ℕ) → Rows n (k + k)
  | 0 => fun _ => Fin.elim0
  | k + 1 => (P.line k).nextWFree c x₀ (fun α => if h : k < K then S α ⟨k, h⟩ else 0) (wFreeRows P K c x₀ S k)

/-- MatMul outputs `S(x)` of `P` up to line `K`, zero on non-MatMul lines (Part I §1.1). -/
def matMulOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x : PrimitiveDraw M V n) : Rows n K :=
  fun α k => match P.step k with
    | .matMul _ _ _ => P.rows K c x α (Fin.castAdd K k)
    | _ => 0

lemma measurable_matMulOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => matMulOutputs P K c x := by
  refine measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun k => ?_
  dsimp only [matMulOutputs]
  cases P.step k with
  | register => exact measurable_const
  | input _ => exact measurable_const
  | matMul _ _ _ =>
    exact (measurable_pi_apply _).comp ((measurable_pi_apply α).comp (measurable_rows P K c n))

/-- A line's register is a continuous function of the earlier rows. -/
private lemma continuous_line_reg {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) (n : ℕ) (α : Fin n) :
    Continuous fun X : Rows n (k + k) => ℓ.reg c X α := by
  obtain ⟨L, p₀, hpl⟩ := ℓ.regular
  refine (continuous_finsetSum _ fun β _ => ?_).div_const _
  cases ℓ.step with
  | input _ => exact continuous_const
  | register =>
    exact hpl.continuous.comp (continuous_const.prodMk ((continuous_apply α).prodMk
      (continuous_pi fun l => continuous_apply (β l))))
  | matMul _ _ _ =>
    exact hpl.continuous.comp (continuous_const.prodMk ((continuous_apply α).prodMk
      (continuous_pi fun l => continuous_apply (β l))))

/-- `Φ(x⁰, S)` is continuous in `(x⁰, S)`. -/
lemma continuous_wFreeRows (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (n k : ℕ) :
    Continuous fun p : (Fin n → Fin V → ℝ) × Rows n K => wFreeRows P K c p.1 p.2 k := by
  induction k with
  | zero => exact continuous_pi fun _ => continuous_pi fun j => Fin.elim0 j
  | succ k ih =>
    refine continuous_pi fun α => continuous_pi fun j => ?_
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [wFreeRows, Line.nextWFree, wFreeStepValue, Fin.append_left, Fin.snoc_last]
        cases (P.line k).step with
        | register => exact continuous_const
        | input v => exact (continuous_apply v).comp ((continuous_apply α).comp continuous_fst)
        | matMul _ _ _ =>
          by_cases hk : k < K
          · simp only [dif_pos hk]
            exact (continuous_apply ⟨k, hk⟩).comp ((continuous_apply α).comp continuous_snd)
          · simp only [dif_neg hk]
            exact continuous_const
      · simp only [wFreeRows, Line.nextWFree, Fin.append_left, Fin.snoc_castSucc]
        exact (continuous_apply _).comp ((continuous_apply α).comp ih)
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [wFreeRows, Line.nextWFree, Fin.append_right, Fin.snoc_last]
        exact (continuous_line_reg (P.line k) c n α).comp ih
      · simp only [wFreeRows, Line.nextWFree, Fin.append_right, Fin.snoc_castSucc]
        exact (continuous_apply _).comp ((continuous_apply α).comp ih)

lemma measurable_wFreeRows (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (n k : ℕ) :
    Measurable fun p : (Fin n → Fin V → ℝ) × Rows n K => wFreeRows P K c p.1 p.2 k :=
  (continuous_wFreeRows P K c n k).measurable

/-- Exact replay: feeding `S(x)` into `Φ(x⁰, ·)` recovers `P.rows k c x` for every `k ≤ K` (Part I §§1.1, 8). -/
theorem wFreeRows_matMulOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x : PrimitiveDraw M V n) {k : ℕ} (hk : k ≤ K) :
    wFreeRows P K c x.1 (matMulOutputs P K c x) k = P.rows k c x := by
  induction k with
  | zero => exact funext fun _ => funext fun j => Fin.elim0 j
  | succ k ih =>
    have hkK : k < K := hk
    rw [wFreeRows, rows_succ, ih hkK.le]
    funext α j
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [Line.nextWFree, Line.next, Fin.append_left, Fin.snoc_last, dif_pos hkK]
        cases hs : (P.line k).step with
        | register => rfl
        | input v => rfl
        | matMul w t s =>
          have hstep : P.step k = .matMul w t s := hs
          simp only [wFreeStepValue, matMulOutputs, Fin.val_mk, hstep]
          have hslot : Fin.castAdd K (⟨k, hkK⟩ : Fin K) =
              mapSlot (Fin.castLE hk) (Fin.castAdd (k + 1) (Fin.last k)) := by
            simp only [mapSlot, Fin.addCases_left]
            rfl
          rw [hslot, rows_mapSlot P c x hk, rows_succ, next_last_gvar, hs]
      · simp only [Line.nextWFree, Line.next, Fin.append_left, Fin.snoc_castSucc]
    · simp only [Line.nextWFree, Line.next, Fin.append_right]

private lemma norm_wFreeRows_succ_le (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x₀ : Fin n → Fin V → ℝ) (S : Rows n K) (k : ℕ) :
    ‖wFreeRows P K c x₀ S k‖ ≤ ‖wFreeRows P K c x₀ S (k + 1)‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  have hslot : wFreeRows P K c x₀ S (k + 1) α (mapSlot Fin.castSucc j) = wFreeRows P K c x₀ S k α j := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simp only [wFreeRows, Line.nextWFree, mapSlot, Fin.addCases_left, Fin.append_left, Fin.snoc_castSucc]
    · simp only [wFreeRows, Line.nextWFree, mapSlot, Fin.addCases_right, Fin.append_right, Fin.snoc_castSucc]
  rw [← hslot]
  exact (norm_le_pi_norm (wFreeRows P K c x₀ S (k + 1) α) _).trans (norm_le_pi_norm (wFreeRows P K c x₀ S (k + 1)) α)

/-- One line of `Φ(x⁰, S)` adds at most the MatMul-slot difference and the register difference to `traceDistance`. -/
private lemma traceDistance_nextWFree_le {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ}
    (x₀ : Fin n → Fin V → ℝ) (s s' : Fin n → ℝ) (X X' : Rows n (k + k)) :
    traceDistance (ℓ.nextWFree c x₀ s X) (ℓ.nextWFree c x₀ s' X') ≤ traceDistance X X' +
      Real.sqrt (Stab.ms fun α => s α - s' α) +
      Real.sqrt (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c X' α) := by
  have hsum : ∑ j, Stab.ms (fun α => ℓ.nextWFree c x₀ s X α j - ℓ.nextWFree c x₀ s' X' α j) =
      traceDistance X X' ^ 2 +
        Stab.ms (fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α) +
        Stab.ms (fun α => ℓ.reg c X α - ℓ.reg c X' α) := by
    rw [traceDistance, Real.sq_sqrt (Finset.sum_nonneg fun j _ => Stab.ms_nonneg _)]
    simp only [Fin.sum_univ_add, Fin.sum_univ_castSucc, Line.nextWFree, Fin.append_left, Fin.append_right,
      Fin.snoc_castSucc, Fin.snoc_last]
    ring
  have hg : Stab.ms (fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α) ≤
      Stab.ms (fun α => s α - s' α) := by
    cases ℓ.step with
    | register =>
      calc _ = (0 : ℝ) := by simp [wFreeStepValue, Stab.ms]
        _ ≤ _ := Stab.ms_nonneg _
    | input _ =>
      calc _ = (0 : ℝ) := by simp [wFreeStepValue, Stab.ms]
        _ ≤ _ := Stab.ms_nonneg _
    | matMul _ _ _ => exact le_rfl
  have htri : Real.sqrt (traceDistance X X' ^ 2 +
      Stab.ms (fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α) +
      Stab.ms (fun α => ℓ.reg c X α - ℓ.reg c X' α)) ≤
      traceDistance X X' +
        Real.sqrt (Stab.ms fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α) +
        Real.sqrt (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c X' α) := by
    have hT : 0 ≤ traceDistance X X' := Real.sqrt_nonneg _
    have h1 := Real.sqrt_nonneg (Stab.ms fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α)
    have h2 := Real.sqrt_nonneg (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c X' α)
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    nlinarith [
      Real.sq_sqrt (Stab.ms_nonneg fun α => wFreeStepValue ℓ.step x₀ s α - wFreeStepValue ℓ.step x₀ s' α),
      Real.sq_sqrt (Stab.ms_nonneg fun α => ℓ.reg c X α - ℓ.reg c X' α),
      mul_nonneg hT h1, mul_nonneg hT h2, mul_nonneg h1 h2]
  rw [traceDistance, hsum]
  exact htri.trans (add_le_add (add_le_add le_rfl (Real.sqrt_le_sqrt hg)) le_rfl)

private lemma sqrt_ms_col_le_traceDistance {n K : ℕ} (S S' : Rows n K) (k : Fin K) :
    Real.sqrt (Stab.ms fun α => S α k - S' α k) ≤ traceDistance S S' :=
  Real.sqrt_le_sqrt (Finset.single_le_sum (f := fun j : Fin K => Stab.ms fun α => S α j - S' α j)
    (fun _ _ => Stab.ms_nonneg _) (Finset.mem_univ k))

/-- **Π-Lipschitz post-processing** (Part I §8): `Φ(x⁰, S)` is polynomially Lipschitz in `S` with constant
    depending only on `1 + ‖c‖ + ‖Φ(x⁰, S)‖ + ‖Φ(x⁰, S')‖` (no matrix operator norms). -/
theorem wFreeRows_lipschitz (P : PrimitiveProgram M V d) (K : ℕ) :
    ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧
      ∀ (c : Fin d → ℝ) {n : ℕ} (x₀ : Fin n → Fin V → ℝ) (S S' : Rows n K),
        traceDistance (wFreeRows P K c x₀ S K) (wFreeRows P K c x₀ S' K) ≤
          A * (1 + ‖c‖ + ‖wFreeRows P K c x₀ S K‖ + ‖wFreeRows P K c x₀ S' K‖) ^ D *
            traceDistance S S' := by
  suffices h : ∀ k ≤ K, ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧
      ∀ (c : Fin d → ℝ) {n : ℕ} (x₀ : Fin n → Fin V → ℝ) (S S' : Rows n K),
        traceDistance (wFreeRows P K c x₀ S k) (wFreeRows P K c x₀ S' k) ≤
          A * (1 + ‖c‖ + ‖wFreeRows P K c x₀ S k‖ + ‖wFreeRows P K c x₀ S' k‖) ^ D *
            traceDistance S S' from h K le_rfl
  intro k hk
  induction k with
  | zero =>
    refine ⟨0, 0, le_rfl, fun c n x₀ S S' => ?_⟩
    rw [traceDistance, Finset.sum_eq_zero fun j _ => Fin.elim0 j, Real.sqrt_zero, zero_mul, zero_mul]
  | succ k ih =>
    have hkK : k < K := hk
    obtain ⟨A₀, D₀, hA₀, hih⟩ := ih hkK.le
    obtain ⟨L, hL, p, hreg⟩ := abs_reg_sub_le (P.line k)
    let C₁ : ℝ := 1 + L * (2 : ℝ) ^ p * (1 + (P.line k).order)
    have hC₁0 : 0 ≤ C₁ := by
      dsimp only [C₁]
      positivity
    let A : ℝ := C₁ * A₀ + 1
    have hA : 0 ≤ A := by
      dsimp only [A]
      positivity
    let D : ℕ := D₀ + p
    refine ⟨A, D, hA, fun c n x₀ S S' => ?_⟩
    set X := wFreeRows P K c x₀ S k
    set X' := wFreeRows P K c x₀ S' k
    set U := 1 + ‖c‖ + ‖wFreeRows P K c x₀ S (k + 1)‖ + ‖wFreeRows P K c x₀ S' (k + 1)‖
    set U₀ := 1 + ‖c‖ + ‖X‖ + ‖X'‖
    have hU₀1 : 1 ≤ U₀ := by
      dsimp only [U₀]
      linarith [norm_nonneg c, norm_nonneg X, norm_nonneg X']
    have hUle : U₀ ≤ U := by
      dsimp only [U₀, U, X, X']
      linarith [norm_wFreeRows_succ_le P K c x₀ S k, norm_wFreeRows_succ_le P K c x₀ S' k]
    have hU1 : 1 ≤ U := hU₀1.trans hUle
    have hU0 : 0 ≤ U := zero_le_one.trans hU1
    have hΔ : traceDistance X X' ≤ A₀ * U ^ D₀ * traceDistance S S' :=
      (hih c x₀ S S').trans (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hU₀1) hUle D₀) hA₀) (Real.sqrt_nonneg _))
    let u : Fin n → ℝ := fun α => ‖X α - X' α‖
    have hu : Real.sqrt (Stab.ms u) ≤ traceDistance X X' := sqrt_ms_norm_le X X'
    have hmean : (∑ γ, u γ) / n ≤ traceDistance X X' := (mean_le_sqrt_ms u).trans hu
    have hbase : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖ ≤ 2 * U := by
      dsimp only [U, X, X']
      linarith [norm_nonneg c, norm_wFreeRows_succ_le P K c x₀ S k, norm_wFreeRows_succ_le P K c x₀ S' k]
    set E := L * (2 * U) ^ p
    have hE₀ : 0 ≤ E := by
      dsimp only [E]
      positivity
    set R := Real.sqrt (Stab.ms fun α => (P.line k).reg c X α - (P.line k).reg c X' α)
    have hR : R ≤ E * (1 + (P.line k).order) * traceDistance X X' := by
      have hpt (α : Fin n) : |(P.line k).reg c X α - (P.line k).reg c X' α| ≤
          E * ((P.line k).order * ((∑ γ, u γ) / n)) + E * u α := by
        refine (hreg c c X X' α).trans ?_
        rw [sub_self, norm_zero, zero_add]
        have hLle : L * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p ≤ E :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p) hL
        have hsum0 : 0 ≤ u α + (P.line k).order * ((∑ γ, u γ) / n) := by
          have : 0 ≤ u α := norm_nonneg _
          have : 0 ≤ ∑ γ, u γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity
        calc _ ≤ E * (u α + (P.line k).order * ((∑ γ, u γ) / n)) := mul_le_mul_of_nonneg_right hLle hsum0
          _ = _ := by ring
      have hms := sqrt_ms_le (A := E * ((P.line k).order * ((∑ γ, u γ) / n))) (B := E) (u := u)
        (by
          have : 0 ≤ ∑ γ, u γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity)
        hE₀ (fun _ => norm_nonneg _) hpt
      calc R ≤ _ := hms
        _ ≤ E * ((P.line k).order * traceDistance X X') + E * traceDistance X X' :=
          add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg _)) hE₀)
            (mul_le_mul_of_nonneg_left hu hE₀)
        _ = _ := by ring
    have hS : Real.sqrt (Stab.ms fun α =>
        (if h : k < K then S α ⟨k, h⟩ else 0) - (if h : k < K then S' α ⟨k, h⟩ else 0)) ≤ traceDistance S S' := by
      simp only [dif_pos hkK]
      exact sqrt_ms_col_le_traceDistance S S' ⟨k, hkK⟩
    have h1Up : 1 ≤ U ^ p := one_le_pow₀ hU1
    have h1UD : 1 ≤ U ^ D := one_le_pow₀ hU1
    have hT0 : 0 ≤ traceDistance X X' := Real.sqrt_nonneg _
    have hS0 : 0 ≤ traceDistance S S' := Real.sqrt_nonneg _
    calc traceDistance (wFreeRows P K c x₀ S (k + 1)) (wFreeRows P K c x₀ S' (k + 1))
        ≤ traceDistance X X' +
            Real.sqrt (Stab.ms fun α =>
              (if h : k < K then S α ⟨k, h⟩ else 0) - (if h : k < K then S' α ⟨k, h⟩ else 0)) + R :=
          traceDistance_nextWFree_le (P.line k) c x₀ _ _ X X'
      _ ≤ traceDistance X X' + traceDistance S S' + E * (1 + (P.line k).order) * traceDistance X X' :=
          add_le_add (add_le_add le_rfl hS) hR
      _ = (1 + L * (2 : ℝ) ^ p * (1 + (P.line k).order) * U ^ p) * traceDistance X X' + traceDistance S S' := by
          dsimp only [E]
          rw [mul_pow]
          ring
      _ ≤ (C₁ * U ^ p) * traceDistance X X' + 1 * U ^ D * traceDistance S S' := by
          refine add_le_add (mul_le_mul_of_nonneg_right ?_ hT0) ?_
          · dsimp only [C₁]
            rw [add_mul, one_mul]
            exact add_le_add h1Up le_rfl
          · rw [one_mul]
            exact le_mul_of_one_le_left hS0 h1UD
      _ ≤ (C₁ * U ^ p) * (A₀ * U ^ D₀ * traceDistance S S') + 1 * U ^ D * traceDistance S S' :=
          add_le_add (mul_le_mul_of_nonneg_left hΔ (mul_nonneg hC₁0 (pow_nonneg hU0 _))) le_rfl
      _ = A * U ^ D * traceDistance S S' := by
          dsimp only [A, D]
          rw [pow_add]
          ring

/-- One more line moves the rows in sup norm by at most the previous move plus its new G-var and register moves. -/
private lemma norm_next_sub_le {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ}
    (x x' : PrimitiveDraw M V n) (X X' : Fin n → Fin (k + k) → ℝ) :
    ‖ℓ.next c x X - ℓ.next c x' X'‖ ≤
      ‖X - X'‖ + ‖stepValue ℓ.step x (ℓ.reg c X) - stepValue ℓ.step x' (ℓ.reg c X')‖ +
        ‖ℓ.reg c X - ℓ.reg c X'‖ := by
  have h₀ : 0 ≤ ‖X - X'‖ := norm_nonneg _
  have h₁ : 0 ≤ ‖stepValue ℓ.step x (ℓ.reg c X) - stepValue ℓ.step x' (ℓ.reg c X')‖ := norm_nonneg _
  have h₂ : 0 ≤ ‖ℓ.reg c X - ℓ.reg c X'‖ := norm_nonneg _
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun α =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [Pi.sub_apply, Line.next, Fin.append_left, Fin.snoc_last]
      have hle : ‖stepValue ℓ.step x (ℓ.reg c X) α - stepValue ℓ.step x' (ℓ.reg c X') α‖ ≤
          ‖stepValue ℓ.step x (ℓ.reg c X) - stepValue ℓ.step x' (ℓ.reg c X')‖ :=
        norm_le_pi_norm (stepValue ℓ.step x (ℓ.reg c X) - stepValue ℓ.step x' (ℓ.reg c X')) α
      linarith
    · simp only [Pi.sub_apply, Line.next, Fin.append_left, Fin.snoc_castSucc]
      have hle : ‖X α (Fin.castAdd k j) - X' α (Fin.castAdd k j)‖ ≤ ‖X - X'‖ :=
        (norm_le_pi_norm ((X - X') α) (Fin.castAdd k j)).trans (norm_le_pi_norm (X - X') α)
      linarith
  · refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [Pi.sub_apply, Line.next, Fin.append_right, Fin.snoc_last]
      have hle : ‖ℓ.reg c X α - ℓ.reg c X' α‖ ≤ ‖ℓ.reg c X - ℓ.reg c X'‖ :=
        norm_le_pi_norm (ℓ.reg c X - ℓ.reg c X') α
      linarith
    · simp only [Pi.sub_apply, Line.next, Fin.append_right, Fin.snoc_castSucc]
      have hle : ‖X α (Fin.natAdd k j) - X' α (Fin.natAdd k j)‖ ≤ ‖X - X'‖ :=
        (norm_le_pi_norm ((X - X') α) (Fin.natAdd k j)).trans (norm_le_pi_norm (X - X') α)
      linarith

/-- Each coordinate of a matrix-vector product is at most `‖A‖_op · (n + 1) · ‖v‖`. -/
private lemma abs_matVec_le {n : ℕ} (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) (α : Fin n) :
    |∑ j, A α j * v j| ≤ Univ.opNorm A * ((n : ℝ) + 1) * ‖v‖ := by
  have hsq : (∑ j, A α j * v j) ^ 2 ≤ (Univ.opNorm A * ((n : ℝ) + 1) * ‖v‖) ^ 2 := by
    have hv : ∑ j, v j ^ 2 ≤ (n : ℝ) * ‖v‖ ^ 2 := by
      calc ∑ j, v j ^ 2 ≤ ∑ _j : Fin n, ‖v‖ ^ 2 := Finset.sum_le_sum fun j _ => by
            have hj : |v j| ≤ ‖v‖ := by
              rw [← Real.norm_eq_abs]
              exact norm_le_pi_norm v j
            rw [← sq_abs (v j)]
            exact pow_le_pow_left₀ (abs_nonneg _) hj 2
        _ = (n : ℝ) * ‖v‖ ^ 2 := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hn : (n : ℝ) ≤ ((n : ℝ) + 1) ^ 2 := by
      nlinarith [sq_nonneg (n : ℝ), Nat.cast_nonneg (α := ℝ) n]
    calc (∑ j, A α j * v j) ^ 2
        ≤ ∑ i, (∑ j, A i j * v j) ^ 2 :=
          Finset.single_le_sum (f := fun i => (∑ j, A i j * v j) ^ 2)
            (fun _ _ => sq_nonneg _) (Finset.mem_univ α)
      _ ≤ Univ.opNorm A ^ 2 * ∑ j, v j ^ 2 := Univ.opNormLe_opNorm A v
      _ ≤ Univ.opNorm A ^ 2 * ((n : ℝ) * ‖v‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hv (sq_nonneg _)
      _ ≤ Univ.opNorm A ^ 2 * (((n : ℝ) + 1) ^ 2 * ‖v‖ ^ 2) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hn (sq_nonneg _)) (sq_nonneg _)
      _ = (Univ.opNorm A * ((n : ℝ) + 1) * ‖v‖) ^ 2 := by ring
  refine (Real.abs_le_sqrt hsq).trans_eq ?_
  exact Real.sqrt_sq (mul_nonneg (mul_nonneg (Univ.opNorm_nonneg A) (by positivity)) (norm_nonneg v))

/-- Across draws sharing the matrices, a step's G-var moves in sup norm by at most
    `‖x.1 - x'.1‖ + stepScale s * sumOpNorm x * (n + 1) * ‖h - h'‖`. -/
private lemma norm_stepValue_sub_le (s : PrimitiveStep M V) {n : ℕ} {x x' : PrimitiveDraw M V n}
    (hx : x.2 = x'.2) (h h' : Fin n → ℝ) :
    ‖stepValue s x h - stepValue s x' h'‖ ≤
      ‖x.1 - x'.1‖ + stepScale s * sumOpNorm x * ((n : ℝ) + 1) * ‖h - h'‖ := by
  have hRHS : 0 ≤ ‖x.1 - x'.1‖ + stepScale s * sumOpNorm x * ((n : ℝ) + 1) * ‖h - h'‖ := by
    have hs := stepScale_nonneg s
    have hop := sumOpNorm_nonneg x
    positivity
  cases s with
  | register =>
    simpa only [stepValue, sub_self, norm_zero] using hRHS
  | input v =>
    refine (pi_norm_le_iff_of_nonneg hRHS).2 fun α => ?_
    rw [Pi.sub_apply]
    have hα : ‖stepValue (.input v) x h α - stepValue (.input v) x' h' α‖ ≤ ‖x.1 - x'.1‖ := by
      change ‖(x.1 - x'.1) α v‖ ≤ ‖x.1 - x'.1‖
      exact (norm_le_pi_norm ((x.1 - x'.1) α) v).trans (norm_le_pi_norm (x.1 - x'.1) α)
    have h2 : 0 ≤ stepScale (.input v : PrimitiveStep M V) * sumOpNorm x * ((n : ℝ) + 1) * ‖h - h'‖ := by
      have hs := stepScale_nonneg (.input v : PrimitiveStep M V)
      have hop := sumOpNorm_nonneg x
      positivity
    exact hα.trans (le_add_of_nonneg_right h2)
  | matMul w t σ =>
    let B : Fin n → Fin n → ℝ := fun i j => blk x.2 w i j / Real.sqrt n
    have hB : Univ.opNorm B ≤ sumOpNorm x := matOpNorm_le_sumOpNorm x w
    have hfin (A : Fin n → Fin n → ℝ) (hA : Univ.opNorm A = Univ.opNorm B)
        (he : ∀ α, stepValue (.matMul w t σ) x h α - stepValue (.matMul w t σ) x' h' α =
          σ * ∑ j, A α j * (h - h') j) :
        ‖stepValue (.matMul w t σ) x h - stepValue (.matMul w t σ) x' h'‖ ≤
          ‖x.1 - x'.1‖ + stepScale (.matMul w t σ : PrimitiveStep M V) * sumOpNorm x * ((n : ℝ) + 1) * ‖h - h'‖ := by
      refine (pi_norm_le_iff_of_nonneg hRHS).2 fun α => ?_
      rw [Pi.sub_apply, Real.norm_eq_abs, he α, abs_mul]
      have h1 : |σ| * |∑ j, A α j * (h - h') j| ≤
          |σ| * (Univ.opNorm A * ((n : ℝ) + 1) * ‖h - h'‖) :=
        mul_le_mul_of_nonneg_left (abs_matVec_le A (h - h') α) (abs_nonneg σ)
      have h2 : |σ| * (Univ.opNorm B * ((n : ℝ) + 1) * ‖h - h'‖) ≤
          stepScale (.matMul w t σ : PrimitiveStep M V) * sumOpNorm x * ((n : ℝ) + 1) * ‖h - h'‖ := by
        simp only [stepScale]
        rw [← mul_assoc, ← mul_assoc]
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hB (abs_nonneg σ)) (by positivity))
          (norm_nonneg _)
      rw [hA] at h1
      exact (h1.trans h2).trans (le_add_of_nonneg_left (norm_nonneg _))
    cases t
    · refine hfin B rfl fun α => ?_
      simp only [stepValue, hx, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, Pi.sub_apply]
      rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [B, hx]
      ring
    · refine hfin (fun i j => B j i) (Univ.opNorm_transpose B) fun α => ?_
      simp only [stepValue, hx, ↓reduceIte, Ops.linearT_apply, Pi.sub_apply]
      rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [B, hx]
      ring

/-- **Lemma TRUNC(x⁰)** (Part I §8, Theorem T gluing): across two draws sharing the matrices, rows move in sup norm
    by at most a width polynomial times a polynomial in one endpoint's `Λ` times the `x⁰` move, if that is `≤ 1`. -/
theorem lemma_trunc_x0 (P : PrimitiveProgram M V d) (K : ℕ) :
    ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧
      ∀ (c : Fin d → ℝ) {n : ℕ} (x x' : PrimitiveDraw M V n), x.2 = x'.2 → ‖x.1 - x'.1‖ ≤ 1 →
        ‖P.rows K c x - P.rows K c x'‖ ≤
          A * ((n : ℝ) + 1) ^ D * (1 + ‖c‖ + Lambda P K c x) ^ D * ‖x.1 - x'.1‖ := by
  induction K with
  | zero =>
    refine ⟨0, 0, le_rfl, fun c n x x' _ _ => ?_⟩
    have h0 : P.rows 0 c x = P.rows 0 c x' := funext fun _ => funext fun j => Fin.elim0 j
    rw [h0, sub_self, norm_zero, zero_mul, zero_mul, zero_mul]
  | succ k ih =>
    obtain ⟨A₀, D₀, hA₀, hih⟩ := ih
    obtain ⟨L, hL, p, hreg⟩ := abs_reg_sub_le (P.line k)
    let s := stepScale (P.step k)
    have hs : 0 ≤ s := stepScale_nonneg (P.step k)
    let B : ℝ := 2 + A₀
    have hB0 : 0 ≤ B := by
      dsimp only [B]
      positivity
    let Creg : ℝ := L * B ^ p * (1 + (P.line k).order)
    have hCreg0 : 0 ≤ Creg := by
      dsimp only [Creg]
      positivity
    let A : ℝ := A₀ + 1 + (s + 1) * (Creg * A₀)
    have hA : 0 ≤ A := by
      dsimp only [A]
      positivity
    let D : ℕ := (D₀ + 1) * p + D₀ + 1
    refine ⟨A, D, hA, fun c n x x' hx hε => ?_⟩
    set X := P.rows k c x
    set X' := P.rows k c x'
    set N : ℝ := (n : ℝ) + 1
    set U := 1 + ‖c‖ + Lambda P (k + 1) c x
    set U₀ := 1 + ‖c‖ + Lambda P k c x
    set ε := ‖x.1 - x'.1‖
    have hN1 : 1 ≤ N := by
      dsimp only [N]
      linarith [Nat.cast_nonneg (α := ℝ) n]
    have hN0 : 0 ≤ N := zero_le_one.trans hN1
    have hU₀1 : 1 ≤ U₀ := by
      dsimp only [U₀]
      linarith [norm_nonneg c, one_le_Lambda P k c x]
    have hUle : U₀ ≤ U := by
      dsimp only [U₀, U, Lambda]
      linarith [norm_rows_mono P c k.le_succ x]
    have hU1 : 1 ≤ U := hU₀1.trans hUle
    have hU0 : 0 ≤ U := zero_le_one.trans hU1
    have hε0 : 0 ≤ ε := norm_nonneg _
    have hΔ : ‖X - X'‖ ≤ A₀ * N ^ D₀ * U ^ D₀ * ε :=
      (hih c x x' hx hε).trans (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (zero_le_one.trans hU₀1) hUle D₀)
          (mul_nonneg hA₀ (pow_nonneg hN0 D₀))) hε0)
    have hΔ1 : ‖X - X'‖ ≤ A₀ * N ^ D₀ * U ^ D₀ := by
      calc ‖X - X'‖ ≤ A₀ * N ^ D₀ * U ^ D₀ * ε := hΔ
        _ ≤ A₀ * N ^ D₀ * U ^ D₀ * 1 :=
          mul_le_mul_of_nonneg_left hε (mul_nonneg (mul_nonneg hA₀ (pow_nonneg hN0 D₀)) (pow_nonneg hU0 D₀))
        _ = A₀ * N ^ D₀ * U ^ D₀ := mul_one _
    -- Control the second endpoint's row norm by `‖X‖ + ‖X - X'‖`.
    have hbase : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖ ≤ B * N ^ (D₀ + 1) * U ^ (D₀ + 1) := by
      have hX' : ‖X'‖ ≤ ‖X‖ + ‖X - X'‖ := norm_le_insert X X'
      have h2U : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X‖ ≤ 2 * U := by
        dsimp only [U, Lambda, X]
        linarith [sumOpNorm_nonneg x, norm_rows_mono P c k.le_succ x]
      have hUterm : 2 * U ≤ 2 * N ^ (D₀ + 1) * U ^ (D₀ + 1) := by
        have h1N : 1 ≤ N ^ (D₀ + 1) := one_le_pow₀ hN1
        have hUU : U ≤ U ^ (D₀ + 1) := le_self_pow₀ hU1 (Nat.succ_ne_zero D₀)
        calc 2 * U = 2 * 1 * U := by ring
          _ ≤ 2 * N ^ (D₀ + 1) * U ^ (D₀ + 1) :=
            mul_le_mul (mul_le_mul_of_nonneg_left h1N (by norm_num : (0 : ℝ) ≤ 2)) hUU hU0
              (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (pow_nonneg hN0 _))
      have hΔterm : A₀ * N ^ D₀ * U ^ D₀ ≤ A₀ * N ^ (D₀ + 1) * U ^ (D₀ + 1) :=
        mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hN1 D₀.le_succ) hA₀)
          (pow_le_pow_right₀ hU1 D₀.le_succ) (pow_nonneg hU0 D₀) (mul_nonneg hA₀ (pow_nonneg hN0 _))
      calc 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖
          ≤ 1 + ‖c‖ + ‖c‖ + ‖X‖ + (‖X‖ + ‖X - X'‖) := by linarith
        _ ≤ 2 * U + A₀ * N ^ D₀ * U ^ D₀ := by linarith
        _ ≤ 2 * N ^ (D₀ + 1) * U ^ (D₀ + 1) + A₀ * N ^ (D₀ + 1) * U ^ (D₀ + 1) :=
          add_le_add hUterm hΔterm
        _ = B * N ^ (D₀ + 1) * U ^ (D₀ + 1) := by
          dsimp only [B]
          ring
    -- Register difference in sup norm via `abs_reg_sub_le`.
    set R := ‖(P.line k).reg c X - (P.line k).reg c X'‖
    have hR0 : 0 ≤ R := norm_nonneg _
    have hR : R ≤ Creg * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) * ‖X - X'‖ := by
      have hRHS : 0 ≤ Creg * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) * ‖X - X'‖ := by
        have hΔ0 := norm_nonneg (X - X')
        positivity
      refine (pi_norm_le_iff_of_nonneg hRHS).2 fun α => ?_
      rw [Pi.sub_apply, Real.norm_eq_abs]
      have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos α
      have hα : ‖X α - X' α‖ ≤ ‖X - X'‖ := norm_le_pi_norm (X - X') α
      have hmean : (∑ γ : Fin n, ‖X γ - X' γ‖) / n ≤ ‖X - X'‖ := by
        rw [div_le_iff₀ hn]
        calc ∑ γ : Fin n, ‖X γ - X' γ‖
            ≤ ∑ _γ : Fin n, ‖X - X'‖ := Finset.sum_le_sum fun γ _ => norm_le_pi_norm (X - X') γ
          _ = ‖X - X'‖ * n := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
      have hLle : L * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p ≤
          L * B ^ p * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) := by
        calc L * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p
            ≤ L * (B * N ^ (D₀ + 1) * U ^ (D₀ + 1)) ^ p :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p) hL
          _ = L * B ^ p * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) := by
              rw [mul_pow, mul_pow, ← pow_mul, ← pow_mul]
              ring
      have hsum : ‖X α - X' α‖ + (P.line k).order * ((∑ γ : Fin n, ‖X γ - X' γ‖) / n) ≤
          (1 + (P.line k).order) * ‖X - X'‖ := by
        calc ‖X α - X' α‖ + (P.line k).order * ((∑ γ : Fin n, ‖X γ - X' γ‖) / n)
            ≤ ‖X - X'‖ + (P.line k).order * ‖X - X'‖ :=
              add_le_add hα (mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg _))
          _ = (1 + (P.line k).order) * ‖X - X'‖ := by ring
      have hsum0 : 0 ≤ ‖X α - X' α‖ + (P.line k).order * ((∑ γ : Fin n, ‖X γ - X' γ‖) / n) := by
        have h1 : 0 ≤ ‖X α - X' α‖ := norm_nonneg _
        have h2 : 0 ≤ ∑ γ : Fin n, ‖X γ - X' γ‖ := Finset.sum_nonneg fun _ _ => norm_nonneg _
        positivity
      refine (hreg c c X X' α).trans ?_
      rw [sub_self, norm_zero, zero_add]
      calc L * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p *
            (‖X α - X' α‖ + (P.line k).order * ((∑ γ : Fin n, ‖X γ - X' γ‖) / n))
          ≤ (L * B ^ p * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p)) *
              ((1 + (P.line k).order) * ‖X - X'‖) :=
            mul_le_mul hLle hsum hsum0 (by positivity)
        _ = Creg * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) * ‖X - X'‖ := by
            dsimp only [Creg]
            ring
    have hRε : R ≤ Creg * A₀ * N ^ ((D₀ + 1) * p + D₀) * U ^ ((D₀ + 1) * p + D₀) * ε := by
      calc R ≤ Creg * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) * ‖X - X'‖ := hR
        _ ≤ Creg * N ^ ((D₀ + 1) * p) * U ^ ((D₀ + 1) * p) * (A₀ * N ^ D₀ * U ^ D₀ * ε) :=
            mul_le_mul_of_nonneg_left hΔ (by positivity)
        _ = Creg * A₀ * N ^ ((D₀ + 1) * p + D₀) * U ^ ((D₀ + 1) * p + D₀) * ε := by
            rw [pow_add, pow_add]
            ring
    -- G-var difference in sup norm via `norm_stepValue_sub_le`.
    have hsumU : sumOpNorm x ≤ U := by
      dsimp only [U, Lambda]
      linarith [norm_nonneg c, norm_nonneg (P.rows (k + 1) c x)]
    have hG : ‖stepValue (P.line k).step x ((P.line k).reg c X) -
        stepValue (P.line k).step x' ((P.line k).reg c X')‖ ≤ ε + s * U * N * R := by
      refine (norm_stepValue_sub_le (P.step k) hx _ _).trans (add_le_add le_rfl ?_)
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsumU hs) hN0) hR0
    -- Combine previous rows, G-var, and register bounds at common exponent `D`.
    have hΔD : ‖X - X'‖ ≤ A₀ * N ^ D * U ^ D * ε := by
      have hD₀D : D₀ ≤ D := (Nat.le_add_left D₀ ((D₀ + 1) * p)).trans (Nat.le_succ _)
      refine hΔ.trans (mul_le_mul_of_nonneg_right ?_ hε0)
      exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hN1 hD₀D) hA₀)
        (pow_le_pow_right₀ hU1 hD₀D) (pow_nonneg hU0 D₀) (mul_nonneg hA₀ (pow_nonneg hN0 D))
    have hεD : ε ≤ 1 * N ^ D * U ^ D * ε := by
      have h1ND : 1 ≤ N ^ D := one_le_pow₀ hN1
      have h1UD : 1 ≤ U ^ D := one_le_pow₀ hU1
      have h1NU : 1 ≤ 1 * N ^ D * U ^ D := by
        rw [one_mul]
        exact one_le_mul_of_one_le_of_one_le h1ND h1UD
      exact le_mul_of_one_le_left hε0 h1NU
    have h1sNU : s * U * N + 1 ≤ (s + 1) * N * U := by
      have h1NU : 1 ≤ N * U := one_le_mul_of_one_le_of_one_le hN1 hU1
      calc s * U * N + 1 ≤ s * U * N + N * U := add_le_add le_rfl h1NU
        _ = (s + 1) * N * U := by ring
    have hRD : (s * U * N + 1) * R ≤ (s + 1) * (Creg * A₀) * N ^ D * U ^ D * ε := by
      calc (s * U * N + 1) * R
          ≤ ((s + 1) * N * U) * R := mul_le_mul_of_nonneg_right h1sNU hR0
        _ ≤ ((s + 1) * N * U) * (Creg * A₀ * N ^ ((D₀ + 1) * p + D₀) * U ^ ((D₀ + 1) * p + D₀) * ε) :=
            mul_le_mul_of_nonneg_left hRε (by positivity)
        _ = (s + 1) * (Creg * A₀) * N ^ D * U ^ D * ε := by
            dsimp only [D]
            rw [pow_succ, pow_succ]
            ring
    rw [rows_succ, rows_succ]
    calc ‖(P.line k).next c x X - (P.line k).next c x' X'‖
        ≤ ‖X - X'‖ + ‖stepValue (P.line k).step x ((P.line k).reg c X) -
            stepValue (P.line k).step x' ((P.line k).reg c X')‖ + R :=
          norm_next_sub_le (P.line k) c x x' X X'
      _ ≤ ‖X - X'‖ + (ε + s * U * N * R) + R := add_le_add (add_le_add le_rfl hG) le_rfl
      _ = ‖X - X'‖ + ε + (s * U * N + 1) * R := by ring
      _ ≤ A₀ * N ^ D * U ^ D * ε + 1 * N ^ D * U ^ D * ε + (s + 1) * (Creg * A₀) * N ^ D * U ^ D * ε :=
          add_le_add (add_le_add hΔD hεD) hRD
      _ = A * N ^ D * U ^ D * ε := by
          dsimp only [A]
          ring

/-- MatMul outputs are columns of the rows, so their sup norm is at most the rows'. -/
lemma norm_matMulOutputs_le (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x : PrimitiveDraw M V n) : ‖matMulOutputs P K c x‖ ≤ ‖P.rows K c x‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun k => ?_
  dsimp only [matMulOutputs]
  cases P.step k with
  | register =>
    dsimp only
    rw [norm_zero]
    exact norm_nonneg _
  | input _ =>
    dsimp only
    rw [norm_zero]
    exact norm_nonneg _
  | matMul _ _ _ =>
    dsimp only
    exact (norm_le_pi_norm (P.rows K c x α) (Fin.castAdd K k)).trans (norm_le_pi_norm (P.rows K c x) α)

/-- `traceDistance` of MatMul outputs is at most `√K` times the sup-norm distance of the rows. -/
lemma traceDistance_matMulOutputs_le (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x x' : PrimitiveDraw M V n) :
    traceDistance (matMulOutputs P K c x) (matMulOutputs P K c x') ≤ Real.sqrt K * ‖P.rows K c x - P.rows K c x'‖ := by
  have hcol (k : Fin K) :
      Stab.ms (fun α => matMulOutputs P K c x α k - matMulOutputs P K c x' α k) ≤
        ‖P.rows K c x - P.rows K c x'‖ ^ 2 := by
    have hv : ‖fun α => matMulOutputs P K c x α k - matMulOutputs P K c x' α k‖ ≤
        ‖P.rows K c x - P.rows K c x'‖ := by
      refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α => ?_
      dsimp only [matMulOutputs]
      cases P.step k with
      | register =>
        dsimp only
        rw [sub_self, norm_zero]
        exact norm_nonneg _
      | input _ =>
        dsimp only
        rw [sub_self, norm_zero]
        exact norm_nonneg _
      | matMul _ _ _ =>
        dsimp only
        change ‖(P.rows K c x - P.rows K c x') α (Fin.castAdd K k)‖ ≤ _
        exact (norm_le_pi_norm ((P.rows K c x - P.rows K c x') α) (Fin.castAdd K k)).trans
          (norm_le_pi_norm (P.rows K c x - P.rows K c x') α)
    have hsq : Real.sqrt (Stab.ms fun α => matMulOutputs P K c x α k - matMulOutputs P K c x' α k) ≤
        ‖P.rows K c x - P.rows K c x'‖ := (sqrt_ms_le_norm _).trans hv
    calc Stab.ms (fun α => matMulOutputs P K c x α k - matMulOutputs P K c x' α k)
        = Real.sqrt (Stab.ms fun α => matMulOutputs P K c x α k - matMulOutputs P K c x' α k) ^ 2 :=
          (Real.sq_sqrt (Stab.ms_nonneg _)).symm
      _ ≤ ‖P.rows K c x - P.rows K c x'‖ ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) hsq 2
  unfold traceDistance
  rw [← Real.sqrt_sq (norm_nonneg (P.rows K c x - P.rows K c x')), ← Real.sqrt_mul (Nat.cast_nonneg K)]
  refine Real.sqrt_le_sqrt ((Finset.sum_le_sum fun k _ => hcol k).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

end TensorEngine.Programs.OuterNG
