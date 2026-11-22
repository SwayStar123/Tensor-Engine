/- Execution, seed sensitivity and clipping-gap propagation on balanced width profiles. -/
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
  -- Restrict the matrix output to the finite row indices of the observed column.
  have hcol : F.col W k = fun i : Fin (N (S.outputClass k)) => applyOp S N W k x i.val :=
    funext (h.step W k hk)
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
  let gap (j : ℕ) := vn (F.col W j - F.col W' j)
  let d := Real.sqrt (∑ x, (W x - W' x) ^ 2)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hEvent := (mem_operatorEvent_iff S N hH).2 hW
  -- P71 (4.9) sums the earlier column gaps with coefficient H ℓ.
  refine rec_bound (e := gap) (A := Real.sqrt R * β * d) (mul_nonneg hH h.nonneg) fun j hj => ?_
  have hjT : j < T := lt_of_le_of_lt hj hk
  let x := F.input j (F.paddedHistory W j)
  let y := F.input j (F.paddedHistory W' j)
  -- Restricting a padded history to its native width recovers the column.
  have hpad (b : Fin j) :
      rowNorm N (S.outputClass b) (F.paddedHistory W j b - F.paddedHistory W' j b) = gap b := by
    change vn (fun i : Fin (N (S.outputClass b)) => eg (F.col W b) i - eg (F.col W' b) i) =
      vn (F.col W b - F.col W' b)
    apply congrArg vn
    funext i
    simp only [eg, dif_pos i.isLt, Pi.sub_apply]
  have hinput : rowNorm N (S.inputClass j) (x - y) ≤ ℓ * ∑ b ∈ range j, gap b := by
    rw [← Fin.sum_univ_eq_sum_range gap]
    simpa only [hpad] using h.lip j hjT (F.paddedHistory W j) (F.paddedHistory W' j)
  -- The history perturbation passes through the operator at W.
  have hhistory : rowNorm N (S.outputClass j) (applyOp S N W j (x - y)) ≤
      H * ℓ * ∑ b ∈ range j, gap b := calc
    _ ≤ H * rowNorm N (S.inputClass j) (x - y) :=
      oriented_operator_bound S W j (x - y) hH (hEvent (S.mat j))
    _ ≤ H * (ℓ * ∑ b ∈ range j, gap b) := mul_le_mul_of_nonneg_left hinput hH
    _ = _ := (mul_assoc _ _ _).symm
  -- The matrix used at j contributes at most the full seed's Frobenius distance.
  let f := factor S N (S.mat j)
  have hf : 0 ≤ f := one_div_nonneg.2 (Real.sqrt_nonneg _)
  have hmatrix : ∀ v, ‖linearE f (matrix S (W - W') (S.mat j)) v‖ ≤ f * d * ‖v‖ := fun v =>
    (linearE_frobenius hf _ v).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (matrix_sq_le S (W - W') (S.mat j))) hf)
      (norm_nonneg v))
  have hy : rowNorm N (S.inputClass j) y ≤ β * Real.sqrt (R * ν) := calc
    _ ≤ β * Real.sqrt (N (S.inputClass j)) :=
      vn_le_of_abs_le (x := fun i : Fin (N (S.inputClass j)) => y i) h.β_nonneg
        (h.bounded j hjT (F.paddedHistory W' j))
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (hB.upper _)) h.β_nonneg
  -- In (4.8) the original fan-in absorbs the bounded input's width in either orientation.
  have hdirect : rowNorm N (S.outputClass j) (applyOp S N (W - W') j y) ≤ Real.sqrt R * β * d := calc
    _ ≤ f * d * rowNorm N (S.inputClass j) y :=
      oriented_operator_bound S (W - W') j y (mul_nonneg hf hd) hmatrix
    _ ≤ f * d * (β * Real.sqrt (R * ν)) := mul_le_mul_of_nonneg_left hy (mul_nonneg hf hd)
    _ = (f * Real.sqrt (R * ν)) * (β * d) := by ring
    _ ≤ Real.sqrt R * (β * d) := mul_le_mul_of_nonneg_right
      (factor_mul_sqrt_le S hB (S.mat j)) (mul_nonneg h.β_nonneg hd)
    _ = _ := (mul_assoc _ _ _).symm
  -- Split the executed difference before taking its Euclidean norm.
  have hcol : F.col W j - F.col W' j = fun i : Fin (N (S.outputClass j)) =>
      (applyOp S N W j x - applyOp S N W' j y) i := by
    funext i
    change F.col W j i - F.col W' j i = applyOp S N W j x i - applyOp S N W' j y i
    rw [h.step W j hjT i, h.step W' j hjT i]
  calc
    gap j ≤ rowNorm N (S.outputClass j) (applyOp S N W j (x - y)) +
        rowNorm N (S.outputClass j) (applyOp S N (W - W') j y) := by
      change vn (F.col W j - F.col W' j) ≤ _
      rw [hcol, applyOp_sub]
      exact vn_add_le (fun i : Fin (N (S.outputClass j)) => applyOp S N W j (x - y) i)
        (fun i => applyOp S N (W - W') j y i)
    _ ≤ H * ℓ * (∑ b ∈ range j, gap b) + Real.sqrt R * β * d := add_le_add hhistory hdirect
    _ = _ := add_comm _ _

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
  let V := opNormMax S N W
  let I := range (k + 1)
  let δ (j : ℕ) := F.input j (F.paddedHistory W j) - Y.input j (F.paddedHistory W j)
  let d (j : ℕ) := rowNorm N (S.inputClass j) (δ j)
  let rms (j : ℕ) := rowSize N (S.inputClass j) (δ j)
  let e (j : ℕ) := vn (F.col W j - Y.col W j)
  have hV : 0 ≤ V := opNormMax_nonneg S N W
  have hℓ := hy.nonneg
  have hd (j : ℕ) : 0 ≤ d j := norm_nonneg _
  -- Propagate the unnormalised gaps so intermediate width ratios never enter the recursion.
  have hrec : e k ≤ (V * ∑ l ∈ I, d l) * (1 + V * ℓ) ^ k := by
    refine rec_bound (e := e) (mul_nonneg hV hℓ) fun j hj => ?_
    have hjT : j < T := lt_of_le_of_lt hj hk
    let x := F.input j (F.paddedHistory W j)
    let z := Y.input j (F.paddedHistory W j)
    let y := Y.input j (Y.paddedHistory W j)
    -- With the same seed, the difference of the two matrix actions is the action on x - y.
    have hzero : applyOp S N (W - W) j y = 0 := by
      funext i
      unfold applyOp eg
      split_ifs <;> simp [matrix, Ops.linear_apply, Ops.linearT_apply]
    have hsub := applyOp_sub S W W j x y
    rw [hzero, add_zero] at hsub
    have hcol : F.col W j - Y.col W j =
        fun i : Fin (N (S.outputClass j)) => applyOp S N W j (x - y) i := by
      funext i
      change F.col W j i - Y.col W j i = _
      rw [hx.step W j hjT i, hy.step W j hjT i]
      exact congrFun hsub (i : ℕ)
    have hop : e j ≤ V * rowNorm N (S.inputClass j) (x - y) := by
      change vn (F.col W j - Y.col W j) ≤ _
      rw [hcol]
      exact oriented_operator_bound S W j (x - y) hV
        (((mem_operatorEvent_iff S N hV).2 le_rfl) (S.mat j))
    -- Restricting a padded history to its own class recovers that column exactly.
    have hhist (b : Fin j) : rowNorm N (S.outputClass b)
        (F.paddedHistory W j b - Y.paddedHistory W j b) = e b := by
      change vn (fun i : Fin (N (S.outputClass b)) => eg (F.col W b) i - eg (Y.col W b) i) =
        vn (F.col W b - Y.col W b)
      apply congrArg vn
      funext i
      simp only [eg, dif_pos i.isLt, Pi.sub_apply]
    have hlip : rowNorm N (S.inputClass j) (z - y) ≤ ℓ * ∑ l ∈ range j, e l := by
      rw [← Fin.sum_univ_eq_sum_range e]
      simpa only [hhist] using hy.lip j hjT (F.paddedHistory W j) (Y.paddedHistory W j)
    -- Split at the clipped input on the original prefix, as in (4.18).
    have hsplit : rowNorm N (S.inputClass j) (x - y) ≤ d j + rowNorm N (S.inputClass j) (z - y) :=
      vn_sub_le (fun i : Fin (N (S.inputClass j)) => x i) (fun i => z i) (fun i => y i)
    have hjd : d j ≤ ∑ l ∈ I, d l :=
      single_le_sum (fun l _ => hd l) (mem_range.2 (Nat.lt_succ_of_le hj))
    calc e j ≤ V * rowNorm N (S.inputClass j) (x - y) := hop
      _ ≤ V * ((∑ l ∈ I, d l) + ℓ * ∑ l ∈ range j, e l) :=
        mul_le_mul_of_nonneg_left (hsplit.trans (add_le_add hjd hlip)) hV
      _ = _ := by ring
  -- Separate the Lipschitz and operator factors before squaring the recurrence.
  have hbase : 1 + V * ℓ ≤ (1 + ℓ) * (1 + V) := by nlinarith only [hV, hℓ]
  have hfac : V * (1 + V * ℓ) ^ k ≤ (1 + ℓ) ^ k * (1 + V) ^ (k + 1) := calc
    V * (1 + V * ℓ) ^ k ≤ (1 + V) * ((1 + ℓ) * (1 + V)) ^ k :=
      mul_le_mul (by linarith) (pow_le_pow_left₀ (by positivity) hbase k)
        (by positivity) (by positivity)
    _ = _ := by
      rw [mul_pow, pow_succ (1 + V)]
      ring
  let Q := (1 + ℓ) ^ k * (1 + V) ^ (k + 1)
  have he : e k ≤ Q * ∑ l ∈ I, d l := calc
    _ ≤ (V * ∑ l ∈ I, d l) * (1 + V * ℓ) ^ k := hrec
    _ = (V * (1 + V * ℓ) ^ k) * ∑ l ∈ I, d l := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right hfac (sum_nonneg fun l _ => hd l)
  let n : ℝ := N (S.outputClass k)
  have hn : 0 < n := Nat.cast_pos.mpr (hB.pos _)
  have hR : 0 ≤ R := zero_le_one.trans hB.R_one_le
  -- Each squared Euclidean defect costs its input width, at most R times the final output width.
  have hwidth (l : ℕ) : d l ^ 2 ≤ R * n * rms l ^ 2 := by
    have hi : (0 : ℝ) < N (S.inputClass l) := Nat.cast_pos.mpr (hB.pos _)
    have hratio : (N (S.inputClass l) : ℝ) ≤ R * n :=
      (hB.upper _).trans (mul_le_mul_of_nonneg_left (hB.lower (S.outputClass k)) hR)
    calc d l ^ 2 = (N (S.inputClass l) : ℝ) * rms l ^ 2 := by
            change d l ^ 2 = (N (S.inputClass l) : ℝ) * (d l / Real.sqrt (N (S.inputClass l))) ^ 2
            rw [div_pow, Real.sq_sqrt hi.le, mul_comm (N (S.inputClass l) : ℝ), div_mul_cancel₀ _ hi.ne']
      _ ≤ _ := mul_le_mul_of_nonneg_right hratio (sq_nonneg _)
  -- Cauchy–Schwarz charges one term for each of the k + 1 local defects.
  have hsum : (∑ l ∈ I, d l) ^ 2 ≤ (k + 1) * (R * n * ∑ l ∈ I, rms l ^ 2) := by
    have hcs : (∑ l ∈ I, d l) ^ 2 ≤ (k + 1) * ∑ l ∈ I, d l ^ 2 := by
      simpa [I] using sum_mul_sq_le_sq_mul_sq (range (k + 1)) (fun _ => (1 : ℝ)) d
    refine hcs.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    rw [mul_sum]
    exact sum_le_sum fun l _ => hwidth l
  -- Divide the squared column gap by its positive output width to obtain the empirical moment.
  have hm : StableDeg.mom 2 (F.col W k - Y.col W k) = e k ^ 2 / n := by
    simp only [StableDeg.mom, sq_abs, e, vn_sq, n]
  rw [hm, div_le_iff₀ hn]
  change e k ^ 2 ≤ R * (k + 1) * (1 + ℓ) ^ (2 * k) * (1 + V) ^ (2 * (k + 1)) *
    (∑ l ∈ I, rms l ^ 2) * n
  calc e k ^ 2 ≤ (Q * ∑ l ∈ I, d l) ^ 2 := pow_le_pow_left₀ (vn_nonneg _) he 2
    _ = Q ^ 2 * (∑ l ∈ I, d l) ^ 2 := mul_pow _ _ _
    _ ≤ Q ^ 2 * ((k + 1) * (R * n * ∑ l ∈ I, rms l ^ 2)) :=
      mul_le_mul_of_nonneg_left hsum (sq_nonneg Q)
    _ = _ := by
      simp only [Q, mul_pow, ← pow_mul, Nat.cast_add, Nat.cast_one]
      ring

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
