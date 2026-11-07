/- Shared key/value projections of one input stream (gpt-6-pro p26, Thm 9), for the executed scan without erasure
   and with decay 1 (erasing or decaying scans are not covered): the state has E S_ij² = σk² σv² Σ_{p,q} β_p β_q C_pq²,
   C = Gram/d, the read with an independent query E o_j² = n σq² σk² σv² Σ_{p,q} β_p β_q C_pq², and
   Σ β_p β_q C_pq² ≥ (Σ β)²/d whenever ‖x_s‖² = d. Over a stream of a fixed-size input (rank r fixed) the floor
   (Σ β)²/r is the count's square: the engine's coherent reading of the memory sum
   (`Dependence.across`, claims.DELTA_RULE_SHARED_PROJECTION) rests on it. -/
import Mathlib.Probability.Independence.Integration
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.DeltaMemory.Step
import TensorEngine.Proofs.Recurrence

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DeltaMemory

open TensorEngine.Ops

/-- `wᵀ (C ∘ C) w` with `C_pq = x_p · x_q / d`. -/
def gramQuad {T d : ℕ} (x : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : ℝ :=
  ∑ p, ∑ q, w p * w q * ((∑ a, x p a * x q a) / d) ^ 2

/-- `wᵀ (C ∘ C) w = ‖B‖_F²` for `B = Σ_s w_s x_s x_sᵀ / d`. -/
lemma gramQuad_eq_frobenius {T d : ℕ} (x : Fin T → Fin d → ℝ) (w : Fin T → ℝ) :
    gramQuad x w = ∑ a, ∑ b, (∑ s, w s * x s a * x s b / d) ^ 2 := by
  set F := fun (p q : Fin T) (a b : Fin d) => w p * w q * (x p a * x q a) * (x p b * x q b) / (d : ℝ) ^ 2
  have hL : ∀ a b, (∑ s, w s * x s a * x s b / d) ^ 2 = ∑ p, ∑ q, F p q a b := fun a b => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by simp only [F]; ring
  have hR : ∀ p q, w p * w q * ((∑ a, x p a * x q a) / d) ^ 2 = ∑ a, ∑ b, F p q a b := fun p q => by
    have h : ∀ a b, F p q a b = w p * w q / (d : ℝ) ^ 2 * ((x p a * x q a) * (x p b * x q b)) := fun a b => by
      ring
    simp_rw [h, ← Finset.mul_sum, ← Finset.sum_mul]
    ring
  simp_rw [gramQuad, hL, hR]
  calc ∑ p, ∑ q, ∑ a, ∑ b, F p q a b = ∑ p, ∑ a, ∑ q, ∑ b, F p q a b :=
        Finset.sum_congr rfl fun p _ => Finset.sum_comm
    _ = ∑ p, ∑ a, ∑ b, ∑ q, F p q a b :=
        Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun a _ => Finset.sum_comm
    _ = ∑ a, ∑ p, ∑ b, ∑ q, F p q a b := Finset.sum_comm
    _ = ∑ a, ∑ b, ∑ p, ∑ q, F p q a b := Finset.sum_congr rfl fun a _ => Finset.sum_comm

/-- **p26 Thm 9, the T²/d floor.** For inputs of squared norm `d`, `wᵀ (C ∘ C) w ≥ (Σ w)² / d` for any weights
    (`(tr B)² ≤ d ‖B‖_F²`, no spectral theorem). -/
theorem gramQuad_ge_sq_sum_div {T d : ℕ} (x : Fin T → Fin d → ℝ) (hx : ∀ s, ∑ a, x s a ^ 2 = d)
    (w : Fin T → ℝ) : (∑ s, w s) ^ 2 / d ≤ gramQuad x w := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp [gramQuad]
  have hdR : (0 : ℝ) < d := Nat.cast_pos.2 hd
  set B := fun a b => ∑ s, w s * x s a * x s b / d
  have htr : ∑ a, B a a = ∑ s, w s := by
    simp only [B]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    have h : ∑ a, w s * x s a * x s a / d = w s * (∑ a, x s a ^ 2) / d := by
      rw [Finset.mul_sum, Finset.sum_div]
      exact Finset.sum_congr rfl fun a _ => by ring
    rw [h, hx s]
    field_simp
  have hcs : (∑ a, B a a) ^ 2 ≤ d * ∑ a, B a a ^ 2 := by
    simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun a => B a a)
  have hdiag : ∑ a, B a a ^ 2 ≤ ∑ a, ∑ b, B a b ^ 2 := Finset.sum_le_sum fun a _ =>
    Finset.single_le_sum (f := fun b => B a b ^ 2) (fun b _ => sq_nonneg _) (Finset.mem_univ a)
  rw [gramQuad_eq_frobenius, div_le_iff₀ hdR, ← htr]
  nlinarith

/-- `gramQuad` is the claim's `wᵀ (C ∘ C) w` for the unit vectors `y_s = x_s / √d`. -/
lemma gramQuad_eq_unit {T d : ℕ} (x : Fin T → Fin d → ℝ) (w : Fin T → ℝ) :
    gramQuad x w = ∑ s, ∑ t, w s * w t * (∑ i, x s i / Real.sqrt d * (x t i / Real.sqrt d)) ^ 2 := by
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
  congr 2
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg d)]

/-- The bounds of p26 Thm 9 for nonnegative weights, from the claim `delta_rule_shared_projection` part (2) at
    `y_s = x_s / √d`: `Σ w² ≤ wᵀ (C ∘ C) w ≤ (Σ w)² ≤ d wᵀ (C ∘ C) w`. -/
theorem gramQuad_bounds {T d : ℕ} (hd : 0 < d) (x : Fin T → Fin d → ℝ) (hx : ∀ s, ∑ a, x s a ^ 2 = d)
    (w : Fin T → ℝ) (hw : ∀ s, 0 ≤ w s) :
    ∑ s, w s ^ 2 ≤ gramQuad x w ∧ gramQuad x w ≤ (∑ s, w s) ^ 2 ∧ (∑ s, w s) ^ 2 ≤ d * gramQuad x w := by
  have hy : ∀ s, ∑ i, (x s i / Real.sqrt d) ^ 2 = 1 := fun s => by
    simp_rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg d), ← Finset.sum_div, hx s]
    exact div_self (Nat.cast_pos.2 hd).ne'
  rw [gramQuad_eq_unit]
  exact delta_rule_shared_projection_identity_holds.{0}.2 T d w (fun s i => x s i / Real.sqrt d) _ hw hy fun _ _ => rfl

/-- Inputs `(1,1), (1,−1), (1,1)`: `d = 2`, `T = 3`, squared norms 2. -/
def gramInputs : Fin 3 → Fin 2 → ℝ := ![![1, 1], ![1, -1], ![1, 1]]

/-- Witness: for `gramInputs` and unit weights, `wᵀ (C ∘ C) w = 5 > 9/2 = (Σ w)²/d > 3 = Σ w²`: the floor is strict,
    nonzero and above the diagonal bound. -/
theorem gramQuad_witness :
    (∀ s, ∑ a, gramInputs s a ^ 2 = 2) ∧ gramQuad gramInputs (fun _ => 1) = 5 ∧
      (∑ _s : Fin 3, (1 : ℝ)) ^ 2 / 2 = 9 / 2 ∧ ∑ _s : Fin 3, (1 : ℝ) ^ 2 = 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro s
    fin_cases s <;> simp [gramInputs, Fin.sum_univ_two] <;> norm_num
  · simp [gramQuad, gramInputs, Fin.sum_univ_three, Fin.sum_univ_two]
    norm_num
  · simp
    norm_num
  · simp

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- The projection `(W x)_i = Σ_a W[i, a] x_a` of a random matrix. -/
def proj {n d : ℕ} (W : Ω → Fin n → Fin d → ℝ) (i : Fin n) (x : Fin d → ℝ) (ω : Ω) : ℝ := ∑ a, W ω i a * x a

/-- The weights of the positions before `s` (the executed scan's state after `s` positions). -/
def maskBeta {T : ℕ} (s : ℕ) (beta : Fin T → ℝ) (p : Fin T) : ℝ := if p.val < s then beta p else 0

/-- `E[(W x)_i (W y)_i'] = c Σ_a x_a y_a` when `E[W[i,a] W[i',b]] = c δ_ab`. -/
lemma integral_proj_mul_proj {n d : ℕ} {W : Ω → Fin n → Fin d → ℝ} {i i' : Fin n}
    (hW : ∀ a, MemLp (fun ω => W ω i a) 2 P) (hW' : ∀ a, MemLp (fun ω => W ω i' a) 2 P) (c : ℝ)
    (hcov : ∀ a b, ∫ ω, W ω i a * W ω i' b ∂P = if a = b then c else 0) (x y : Fin d → ℝ) :
    ∫ ω, proj W i x ω * proj W i' y ω ∂P = c * ∑ a, x a * y a := by
  have hint : ∀ a b, Integrable (fun ω => x a * y b * (W ω i a * W ω i' b)) P := fun a b =>
    ((hW a).integrable_mul (hW' b)).const_mul _
  have hpt : ∀ ω, proj W i x ω * proj W i' y ω = ∑ a, ∑ b, x a * y b * (W ω i a * W ω i' b) := by
    intro ω
    rw [proj, proj, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  simp_rw [hpt]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => hint a b]
  simp only [integral_const_mul, hcov, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

lemma memLp_proj {n d : ℕ} {W : Ω → Fin n → Fin d → ℝ} {i : Fin n} (hW : ∀ a, MemLp (fun ω => W ω i a) 2 P)
    (x : Fin d → ℝ) : MemLp (proj W i x) 2 P := by
  unfold proj
  exact memLp_finsetSum _ fun a _ => (hW a).mul_const (x a)

omit [MeasurableSpace Ω] in
/-- The executed no-erasure, no-decay scan's state after `s ≤ T` positions as the weighted sum of shared-projection
    writes `Σ_p β_p (W_k x_p)_i (W_v x_p)_j` over `p < s`. -/
lemma state_eq_proj_sum {T n m d : ℕ} (Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (x : Fin T → Fin d → ℝ) (beta : Fin T → ℝ) {s : ℕ} (hs : s ≤ T) (i : Fin n) (j : Fin m) (ω : Ω) :
    deltaRuleState false (fun p c => ∑ a, Wk ω c a * x p a) (fun p c => ∑ a, Wv ω c a * x p a)
        (fun _ _ => 1) beta (fun _ _ => 0) s i j
      = ∑ p, maskBeta s beta p * proj Wk i (x p) ω * proj Wv j (x p) ω := by
  rw [deltaRuleState_noErase _ _ _ hs]
  exact Finset.sum_congr rfl fun p _ => by unfold maskBeta proj; split_ifs <;> simp [mul_assoc]

/-- A state entry `Σ_p w_p (M_k x_p)_i (M_v x_p)_j` as a function of the key and value matrices. -/
def projState {T n m d : ℕ} (x : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (i : Fin n) (j : Fin m)
    (M : (Fin n → Fin d → ℝ) × (Fin m → Fin d → ℝ)) : ℝ :=
  ∑ p, w p * (∑ a, M.1 i a * x p a) * ∑ a, M.2 j a * x p a

lemma measurable_projState {T n m d : ℕ} (x : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (i : Fin n) (j : Fin m) :
    Measurable (projState x w i j) := by
  unfold projState
  fun_prop

lemma measurable_proj_mul {n d : ℕ} (i i' : Fin n) (x y : Fin d → ℝ) :
    Measurable fun M : Fin n → Fin d → ℝ => (∑ a, M i a * x a) * ∑ a, M i' a * y a := by
  fun_prop

/-- Key-row and value-row products of independent projections are independent, and their product integrable. -/
lemma proj_kkvv {n m d : ℕ} {Wk : Ω → Fin n → Fin d → ℝ} {Wv : Ω → Fin m → Fin d → ℝ} (hind : IndepFun Wk Wv P)
    {i i' : Fin n} {j : Fin m} (hki : ∀ a, MemLp (fun ω => Wk ω i a) 2 P)
    (hki' : ∀ a, MemLp (fun ω => Wk ω i' a) 2 P) (hvj : ∀ a, MemLp (fun ω => Wv ω j a) 2 P) (x y : Fin d → ℝ) :
    IndepFun (fun ω => proj Wk i x ω * proj Wk i' y ω) (fun ω => proj Wv j x ω * proj Wv j y ω) P ∧
      Integrable (fun ω => proj Wk i x ω * proj Wk i' y ω * (proj Wv j x ω * proj Wv j y ω)) P := by
  have h : IndepFun (fun ω => proj Wk i x ω * proj Wk i' y ω) (fun ω => proj Wv j x ω * proj Wv j y ω) P :=
    hind.comp (measurable_proj_mul i i' x y) (measurable_proj_mul j j x y)
  exact ⟨h, h.integrable_mul ((memLp_proj hki x).integrable_mul (memLp_proj hki' y))
    ((memLp_proj hvj x).integrable_mul (memLp_proj hvj y))⟩

/-- The fourth moment factors: `E[k_s k_r v_s v_r] = (σk² C_sr)(σv² C_sr)` (`C = Gram/d`), the moment hypothesis of
    `delta_rule_shared_projection` (1). -/
lemma proj_fourth_moment {n m d : ℕ} {Wk : Ω → Fin n → Fin d → ℝ} {Wv : Ω → Fin m → Fin d → ℝ}
    (hind : IndepFun Wk Wv P) {i : Fin n} {j : Fin m} (hki : ∀ a, MemLp (fun ω => Wk ω i a) 2 P)
    (hvj : ∀ a, MemLp (fun ω => Wv ω j a) 2 P) (σk σv : ℝ)
    (hkcov : ∀ a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0) (x y : Fin d → ℝ) :
    ∫ ω, proj Wk i x ω * proj Wk i y ω * (proj Wv j x ω * proj Wv j y ω) ∂P
      = (σk ^ 2 * ((∑ a, x a * y a) / d)) * (σv ^ 2 * ((∑ a, x a * y a) / d)) := by
  rw [(proj_kkvv hind hki hki hvj x y).1.integral_fun_mul_eq_mul_integral
      ((memLp_proj hki x).aestronglyMeasurable.mul (memLp_proj hki y).aestronglyMeasurable)
      ((memLp_proj hvj x).aestronglyMeasurable.mul (memLp_proj hvj y).aestronglyMeasurable),
    integral_proj_mul_proj hki hki _ hkcov, integral_proj_mul_proj hvj hvj _ hvcov]
  ring

/-- **p26 Thm 9, the state identity** (no erasure, decay 1; erasing scans are not covered), from the claim `delta_rule_shared_projection` part (1). Keys `W_k x_p`, values
    `W_v x_p` of one deterministic input stream, `W_k ⊥ W_v`, `E[W_k[i,a] W_k[i,b]] = δ_ab σk²/d`,
    `E[W_v[j,a] W_v[j,b]] = δ_ab σv²/d` (Gaussian init, or any such law): the executed scan's state after `s ≤ T`
    positions has `E S_ij² = σk² σv² Σ_{p,q<s} β_p β_q C_pq²`. -/
theorem shared_projection_state_moment [IsProbabilityMeasure P] {T n m d : ℕ} (Wk : Ω → Fin n → Fin d → ℝ)
    (Wv : Ω → Fin m → Fin d → ℝ) (hind : IndepFun Wk Wv P)
    (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 P) (hv2 : ∀ j a, MemLp (fun ω => Wv ω j a) 2 P)
    (σk σv : ℝ) (i : Fin n) (j : Fin m)
    (hkcov : ∀ a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0)
    (x : Fin T → Fin d → ℝ) (beta : Fin T → ℝ) {s : ℕ} (hs : s ≤ T) :
    ∫ ω, deltaRuleState false (fun p c => ∑ a, Wk ω c a * x p a) (fun p c => ∑ a, Wv ω c a * x p a)
        (fun _ _ => 1) beta (fun _ _ => 0) s i j ^ 2 ∂P = σk ^ 2 * σv ^ 2 * gramQuad x (maskBeta s beta) := by
  let _ : MeasureSpace Ω := ⟨P⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := ‹IsProbabilityMeasure P›
  have h1 := delta_rule_shared_projection_identity_holds.1 T (maskBeta s beta) (fun p => proj Wk i (x p))
    (fun p => proj Wv j (x p)) (fun p q => σk ^ 2 * ((∑ a, x p a * x q a) / d))
    (fun p q => σv ^ 2 * ((∑ a, x p a * x q a) / d))
    (fun p q => (proj_kkvv hind (hk2 i) (hk2 i) (hv2 j) (x p) (x q)).2)
    (fun p q => proj_fourth_moment hind (hk2 i) (hv2 j) σk σv hkcov hvcov (x p) (x q))
  simp_rw [state_eq_proj_sum Wk Wv x beta hs i j]
  refine h1.trans ?_
  rw [gramQuad, Finset.mul_sum]
  exact Finset.sum_congr rfl fun p _ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun q _ => by ring

/-- The `T²/d` floor on the executed scan (no erasure, decay 1): for inputs of squared norm `d`,
    `E S_ij² ≥ σk² σv² (Σ_{p<s} β_p)² / d`, whatever the signs of the betas. -/
theorem shared_projection_state_floor [IsProbabilityMeasure P] {T n m d : ℕ} (Wk : Ω → Fin n → Fin d → ℝ)
    (Wv : Ω → Fin m → Fin d → ℝ) (hind : IndepFun Wk Wv P)
    (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 P) (hv2 : ∀ j a, MemLp (fun ω => Wv ω j a) 2 P)
    (σk σv : ℝ) (i : Fin n) (j : Fin m)
    (hkcov : ∀ a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0)
    (x : Fin T → Fin d → ℝ) (hx : ∀ p, ∑ a, x p a ^ 2 = d) (beta : Fin T → ℝ) {s : ℕ} (hs : s ≤ T) :
    σk ^ 2 * σv ^ 2 * ((∑ p, maskBeta s beta p) ^ 2 / d) ≤
      ∫ ω, deltaRuleState false (fun p c => ∑ a, Wk ω c a * x p a) (fun p c => ∑ a, Wv ω c a * x p a)
        (fun _ _ => 1) beta (fun _ _ => 0) s i j ^ 2 ∂P := by
  rw [shared_projection_state_moment Wk Wv hind hk2 hv2 σk σv i j hkcov hvcov x beta hs]
  exact mul_le_mul_of_nonneg_left (gramQuad_ge_sq_sum_div x hx _) (by positivity)

/-- **p26 Thm 9, the read** (no erasure, decay 1). With an independent query projection `q_t = W_q x_t`,
    `W_q ⊥ (W_k, W_v)`, `E[W_q[i,a] W_q[i',b]] = δ_ii' δ_ab σq²/d` and `‖x_t‖² = d`: the executed scan's read has
    `E o_j² = n σq² σk² σv² Σ_{p,q≤t} β_p β_q C_pq²`. -/
theorem shared_projection_read_moment [IsProbabilityMeasure P] {T n m d : ℕ} (Wq Wk : Ω → Fin n → Fin d → ℝ)
    (Wv : Ω → Fin m → Fin d → ℝ) (hindq : IndepFun Wq (fun ω => (Wk ω, Wv ω)) P) (hind : IndepFun Wk Wv P)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 P) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 P)
    (hv2 : ∀ j a, MemLp (fun ω => Wv ω j a) 2 P) (σq σk σv : ℝ) (j : Fin m)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂P = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0)
    (x : Fin T → Fin d → ℝ) (beta : Fin T → ℝ) (t : Fin T) (hd : 0 < d) (hx : ∑ a, x t a ^ 2 = d) :
    ∫ ω, deltaRuleScan false (fun p c => ∑ a, Wq ω c a * x p a) (fun p c => ∑ a, Wk ω c a * x p a)
        (fun p c => ∑ a, Wv ω c a * x p a) (fun _ _ => 1) beta t j ^ 2 ∂P
      = n * σq ^ 2 * σk ^ 2 * σv ^ 2 * gramQuad x (maskBeta (t.val + 1) beta) := by
  set w := maskBeta (t.val + 1) beta
  have hs : t.val + 1 ≤ T := t.isLt
  -- the state row i as a function of (W_k, W_v)
  set G : Fin n → (Fin n → Fin d → ℝ) × (Fin m → Fin d → ℝ) → ℝ := fun i => projState x w i j with hGdef
  have hG : ∀ i ω, deltaRuleState false (fun p c => ∑ a, Wk ω c a * x p a) (fun p c => ∑ a, Wv ω c a * x p a)
      (fun _ _ => 1) beta (fun _ _ => 0) (t.val + 1) i j = G i (Wk ω, Wv ω) := fun i ω => by
    rw [state_eq_proj_sum _ _ _ _ hs]
    simp only [hGdef, projState, proj]
    rfl
  have hpt : ∀ ω, deltaRuleScan false (fun p c => ∑ a, Wq ω c a * x p a) (fun p c => ∑ a, Wk ω c a * x p a)
      (fun p c => ∑ a, Wv ω c a * x p a) (fun _ _ => 1) beta t j ^ 2
        = ∑ i, ∑ i', (proj Wq i (x t) ω * proj Wq i' (x t) ω) * (G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω)) := fun ω => by
    rw [deltaRuleScan_eq_state, sq, Finset.sum_mul_sum]
    simp only [hG]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun i' _ => by unfold proj; ring
  have hGG : ∀ i i', Integrable (fun ω => G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω)) P := fun i i' => by
    have h : ∀ ω, G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω) = ∑ p, ∑ q, w p * w q *
        (proj Wk i (x p) ω * proj Wk i' (x q) ω * (proj Wv j (x p) ω * proj Wv j (x q) ω)) := fun ω => by
      simp only [hGdef, projState, Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by unfold proj; ring
    simp_rw [h]
    exact integrable_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ =>
      (proj_kkvv hind (hk2 i) (hk2 i') (hv2 j) (x p) (x q)).2.const_mul _
  have hindqq : ∀ i i', IndepFun (fun ω => proj Wq i (x t) ω * proj Wq i' (x t) ω)
      (fun ω => G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω)) P := fun i i' =>
    hindq.comp (measurable_proj_mul i i' (x t) (x t))
      ((measurable_projState x w i j).mul (measurable_projState x w i' j))
  have hQQ : ∀ i i', Integrable (fun ω => proj Wq i (x t) ω * proj Wq i' (x t) ω) P := fun i i' =>
    (memLp_proj (hq2 i) (x t)).integrable_mul (memLp_proj (hq2 i') (x t))
  have hS2 : ∀ i, ∫ ω, G i (Wk ω, Wv ω) * G i (Wk ω, Wv ω) ∂P = σk ^ 2 * σv ^ 2 * gramQuad x w := fun i => by
    rw [← shared_projection_state_moment Wk Wv hind hk2 hv2 σk σv i j (hkcov i) hvcov x beta hs]
    simp_rw [hG, sq]
  have hQ : ∀ i i', ∫ ω, proj Wq i (x t) ω * proj Wq i' (x t) ω ∂P = if i = i' then σq ^ 2 else 0 :=
    fun i i' => by
      rw [integral_proj_mul_proj (hq2 i) (hq2 i') (if i = i' then σq ^ 2 / d else 0)
        (fun a b => by rw [hqcov]; by_cases h : i = i' <;> by_cases h' : a = b <;> simp [h, h'])]
      simp_rw [← sq, hx]
      by_cases h : i = i' <;> simp [h, (Nat.cast_pos.2 hd).ne']
  have hterm : ∀ i i', ∫ ω, (proj Wq i (x t) ω * proj Wq i' (x t) ω) * (G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω)) ∂P
      = (if i = i' then σq ^ 2 else 0) * ∫ ω, G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω) ∂P := fun i i' => by
    rw [(hindqq i i').integral_fun_mul_eq_mul_integral (hQQ i i').aestronglyMeasurable
      (hGG i i').aestronglyMeasurable, hQ]
  have hI : ∀ i i', Integrable (fun ω => (proj Wq i (x t) ω * proj Wq i' (x t) ω) *
      (G i (Wk ω, Wv ω) * G i' (Wk ω, Wv ω))) P := fun i i' => (hindqq i i').integrable_mul (hQQ i i') (hGG i i')
  simp_rw [hpt]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => hI i i',
    Finset.sum_congr rfl fun i _ => (integral_finsetSum _ fun i' _ => hI i i').trans
      (Finset.sum_congr rfl fun i' _ => hterm i i')]
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, hS2, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

end TensorEngine.DeltaMemory
