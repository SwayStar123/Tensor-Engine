/- Execution, seed sensitivity and clipping-gap propagation on balanced width profiles. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.StableDegree.Moments.Alg
import TensorEngine.Proofs.VardimPL.Energy

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

/-- `(Σ f)^(q+1) ≤ |s|^q Σ f^(q+1)` for nonnegative `f`. -/
theorem sum_pow_le {ι : Type*} (s : Finset ι) {f : ι → ℝ} (hf : ∀ i ∈ s, 0 ≤ f i) (q : ℕ) :
    (∑ i ∈ s, f i) ^ (q + 1) ≤ (s.card : ℝ) ^ q * ∑ i ∈ s, f i ^ (q + 1) := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  · have h := pow_sum_div_card_le_sum_pow hf q
    rwa [div_le_iff₀' (pow_pos (Nat.cast_pos.2 hs.card_pos) q)] at h

section Integrals

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

theorem lintegral_ofReal_mul_le {f : Ω → ℝ} {b c : ℝ} (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (c * f ω) ∂μ ≤ ENNReal.ofReal (c * b) := by
  simp_rw [ENNReal.ofReal_mul hc]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  gcongr

theorem lintegral_ofReal_add_le {f g : Ω → ℝ} {a b : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω)
    (hg0 : ∀ ω, 0 ≤ g ω) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h1 : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal a)
    (h2 : ∫⁻ ω, ENNReal.ofReal (g ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (f ω + g ω) ∂μ ≤ ENNReal.ofReal (a + b) := by
  simp_rw [ENNReal.ofReal_add (hf0 _) (hg0 _)]
  rw [lintegral_add_left hf.ennreal_ofReal, ENNReal.ofReal_add ha hb]
  exact add_le_add h1 h2

theorem lintegral_ofReal_sum_le {ι : Type*} (s : Finset ι) {f : ι → Ω → ℝ} {b : ι → ℝ}
    (hf : ∀ i ∈ s, Measurable (f i)) (hf0 : ∀ i ∈ s, ∀ ω, 0 ≤ f i ω) (hb : ∀ i ∈ s, 0 ≤ b i)
    (h : ∀ i ∈ s, ∫⁻ ω, ENNReal.ofReal (f i ω) ∂μ ≤ ENNReal.ofReal (b i)) :
    ∫⁻ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) ∂μ ≤ ENNReal.ofReal (∑ i ∈ s, b i) := by
  have e : ∀ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) = ∑ i ∈ s, ENNReal.ofReal (f i ω) :=
    fun ω => ENNReal.ofReal_sum_of_nonneg fun i hi => hf0 i hi ω
  simp_rw [e]
  rw [lintegral_finsetSum s fun i hi => (hf i hi).ennreal_ofReal, ENNReal.ofReal_sum_of_nonneg hb]
  exact sum_le_sum h

end Integrals

end TensorEngine.VardimReal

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

/-- P71 (4.18)–(4.19) at seed `W`: input and scalar gaps are a defect `τ` plus `ℓ` times the earlier gaps. -/
structure GapRec (Y : ProfileRun S N) (W : WIdx S N → ℝ) (ν ℓ : ℝ) (τ g : ℕ → ℝ) (k : ℕ) : Prop where
  τ_nonneg : ∀ j, 0 ≤ τ j
  g_nonneg : ∀ j, 0 ≤ g j
  input : ∀ j ≤ k, rowNorm N (S.inputClass j) (F.input j (F.paddedHistory W j) - Y.input j (Y.paddedHistory W j)) /
    Real.sqrt ν ≤ τ j + ℓ * ∑ l ∈ range j, (vn (F.col W l - Y.col W l) / Real.sqrt ν + g l)
  scalar : ∀ j ≤ k, g j ≤ τ j + ℓ * ∑ l ∈ range j, (vn (F.col W l - Y.col W l) / Real.sqrt ν + g l)

variable {F} {T : ℕ} {ℓ β R ν : ℝ}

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

/-- P71 (4.18)–(4.20), pathwise: the column gap is `(1 + V)^(k+2) (1 + ℓ)^(k+1)` times the summed defects. -/
theorem Executes.col_gap_le {Y : ProfileRun S N} (hx : F.Executes T) (hy : Y.Executes T) {k : ℕ} (hk : k < T)
    {W : WIdx S N → ℝ} {τ g : ℕ → ℝ} (hℓ : 0 ≤ ℓ) (h : F.GapRec Y W ν ℓ τ g k) :
    vn (F.col W k - Y.col W k) / Real.sqrt ν ≤
      (1 + opNormMax S N W) ^ (k + 2) * (1 + ℓ) ^ (k + 1) * ∑ j ∈ range (k + 1), τ j := by
  set V := opNormMax S N W
  let a (j : ℕ) := vn (F.col W j - Y.col W j) / Real.sqrt ν
  have hV : 0 ≤ V := opNormMax_nonneg S N W
  have ha (j : ℕ) : 0 ≤ a j := div_nonneg (vn_nonneg _) (Real.sqrt_nonneg _)
  -- With the same seed, the column gap is the operator at `W` applied to the input gap.
  have hop (j : ℕ) (hj : j < T) : a j ≤ V * (rowNorm N (S.inputClass j)
      (F.input j (F.paddedHistory W j) - Y.input j (Y.paddedHistory W j)) / Real.sqrt ν) := by
    let x := F.input j (F.paddedHistory W j)
    let y := Y.input j (Y.paddedHistory W j)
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
      rw [hx.step W j hj i, hy.step W j hj i]
      exact congrFun hsub (i : ℕ)
    have he : vn (F.col W j - Y.col W j) ≤ V * rowNorm N (S.inputClass j) (x - y) := by
      rw [hcol]
      exact oriented_operator_bound S W j (x - y) hV (((mem_operatorEvent_iff S N hV).2 le_rfl) (S.mat j))
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right he (Real.sqrt_nonneg _)
  -- The vector and scalar gaps together grow by at most (1 + V) ℓ per earlier instruction.
  have hr : ∀ j < k + 1, a j + g j ≤ (1 + V) * ℓ * ∑ l ∈ range j, (a l + g l) + (1 + V) * τ j := by
    intro j hj
    let s := ℓ * ∑ l ∈ range j, (a l + g l)
    calc a j + g j ≤ V * (τ j + s) + (τ j + s) :=
          add_le_add ((hop j (by omega)).trans (mul_le_mul_of_nonneg_left (h.input j (by omega)) hV))
            (h.scalar j (by omega))
      _ = _ := by ring
  have hsum := sum_recursion_bound (mul_nonneg (by linarith) hℓ)
    (fun j _ => mul_nonneg (by linarith) (h.τ_nonneg j)) hr (k + 1) le_rfl
  have hak : a k ≤ ∑ j ∈ range (k + 1), (a j + g j) :=
    (le_add_of_nonneg_right (h.g_nonneg k)).trans (single_le_sum (f := fun j => a j + g j)
      (fun j _ => add_nonneg (ha j) (h.g_nonneg j)) (mem_range.2 k.lt_succ_self))
  have hgrow : 1 + (1 + V) * ℓ ≤ (1 + V) * (1 + ℓ) := by nlinarith only [hV, hℓ]
  calc a k ≤ (1 + (1 + V) * ℓ) ^ (k + 1) * ∑ j ∈ range (k + 1), (1 + V) * τ j := hak.trans hsum
    _ ≤ ((1 + V) * (1 + ℓ)) ^ (k + 1) * ((1 + V) * ∑ j ∈ range (k + 1), τ j) := by
      rw [← mul_sum]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) hgrow _)
        (mul_nonneg (by linarith) (sum_nonneg fun j _ => h.τ_nonneg j))
    _ = _ := by
      rw [mul_pow]
      ring

end ProfileRun
end TensorEngine.Programs.ClipMom
