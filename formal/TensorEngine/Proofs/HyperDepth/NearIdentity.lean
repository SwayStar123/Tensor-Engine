/- Near-identity hyper-connection stacks (`Ops.hyperUpdate`, mixing I + D_l): the stream's deviation from any
   comparison path is CHAIN's near-identity response, e^c times the start plus the comparison's per-block defects, when
   the mixers' feedback operators have RMS gains q_l with Σ q_l ≤ c. For an unconstrained mixer I + L^a (H L^r) U_l
   with stored steps |U| ≤ K L^s this holds with c = n H K whenever r ≤ -1 - a - s (`hyper_stack_lr`; uniform in depth,
   not in the stream count n), and the sign-like step U ≡ K L^s grows a feature by n H K L^(a + r + s + 1)
   (`hyper_stack_lr_sharp`), so -1 - a - s is the largest depth-uniform lr exponent over steps with that envelope. The
   mixers and writes are those of the run, held along the comparison path: a state-dependent mixer's feedback is not
   covered. Not yet read by the engine. -/
import TensorEngine.Proofs.ChainBudget
import TensorEngine.Proofs.HyperFeedback.Executed
import TensorEngine.Proofs.HyperFeedback.Rms

open Finset

namespace TensorEngine.HyperDepth

open HyperFeedback

variable {n d : ℕ}

private theorem rms_add (X Y : Fin n → Fin d → ℝ) : stateRMS (X + Y) ≤ stateRMS X + stateRMS Y := by
  rw [stateRMS_eq, stateRMS_eq, stateRMS_eq, map_add, ← add_div]
  exact div_le_div_of_nonneg_right (norm_add_le _ _) (Real.sqrt_nonneg _)

/-- A mixer perturbation of l2 operator gain q (in action order D^T) moves the state's RMS by at most q times it. -/
theorem feedback_rms_of_op {D : Fin n → Fin n → ℝ} {q : ℝ} (hq : 0 ≤ q)
    (hop : ∀ v : Fin n → ℝ, ∑ k, (∑ j, D j k * v j) ^ 2 ≤ q ^ 2 * ∑ j, v j ^ 2) (X : Fin n → Fin d → ℝ) :
    stateRMS (feedbackPart D X) ≤ q * stateRMS X := by
  rw [stateRMS_eq, stateRMS_eq, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ((sq_le_sq₀ (norm_nonneg _) (by positivity)).1 ?_) (Real.sqrt_nonneg _)
  rw [norm_l2State_sq, mul_pow, norm_l2State_sq]
  calc ∑ k, ∑ r, feedbackPart D X k r ^ 2 = ∑ r, ∑ k, (∑ j, D j k * X j r) ^ 2 := sum_comm
    _ ≤ ∑ r, q ^ 2 * ∑ j, X j r ^ 2 := sum_le_sum fun r _ => hop fun j => X j r
    _ = q ^ 2 * ∑ k, ∑ r, X k r ^ 2 := by rw [← mul_sum, sum_comm]

/-- Entries at most u give gain n u (Frobenius). -/
theorem feedback_rms_of_entries {D : Fin n → Fin n → ℝ} {u : ℝ} (hu : 0 ≤ u) (hD : ∀ j k, |D j k| ≤ u)
    (X : Fin n → Fin d → ℝ) : stateRMS (feedbackPart D X) ≤ (n * u) * stateRMS X := by
  refine feedback_rms_of_op (by positivity) (fun v => ?_) X
  have hc (k : Fin n) : ∑ j, D j k ^ 2 ≤ n * u ^ 2 := by
    calc ∑ j, D j k ^ 2 ≤ ∑ _j : Fin n, u ^ 2 :=
          sum_le_sum fun j _ => by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hD j k) 2
      _ = _ := by simp
  calc ∑ k, (∑ j, D j k * v j) ^ 2 ≤ ∑ _k : Fin n, (n * u ^ 2) * ∑ j, v j ^ 2 :=
        sum_le_sum fun k _ => (sum_mul_sq_le_sq_mul_sq univ (fun j => D j k) v).trans
          (mul_le_mul_of_nonneg_right (hc k) (sum_nonneg fun _ _ => sq_nonneg _))
    _ = (n * u) ^ 2 * ∑ j, v j ^ 2 := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

private theorem split_block (σ : ℝ) (X Y Z : Fin n → Fin d → ℝ) (M D : Fin n → Fin n → ℝ) (w : Fin n → ℝ)
    (b : Fin d → ℝ) (hmix : ∀ j k, M j k = (if j = k then 1 else 0) + D j k) :
    Ops.hyperUpdate σ X M w b - Z = (X - Y + feedbackPart D (X - Y)) + (Ops.hyperUpdate σ Y M w b - Z) := by
  funext k r
  simp only [Pi.sub_apply, Pi.add_apply, Ops.hyperUpdate_apply, feedbackPart, hmix, add_mul, ite_mul, one_mul,
    zero_mul, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, mul_sub, sum_sub_distrib]
  ring

/-- **The near-identity stack.** X_{l+1} = hyperUpdate(X_l, I + D_l, ...), D_l of RMS gain q_l, Σ_{l<T} q_l ≤ c: for
    any comparison path Y, RMS(X_T - Y_T) ≤ e^c (RMS(X_0 - Y_0) + Σ_{l<T} RMS(Y's defect at l)). -/
theorem hyper_stack_budget (σ : ℕ → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ) (M D : ℕ → Fin n → Fin n → ℝ)
    (w : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (q : ℕ → ℝ) {c : ℝ} {T : ℕ}
    (hrun : ∀ l, X (l + 1) = Ops.hyperUpdate (σ l) (X l) (M l) (w l) (b l))
    (hmix : ∀ l j k, M l j k = (if j = k then 1 else 0) + D l j k) (hq : ∀ l, 0 ≤ q l)
    (hbudget : ∑ l ∈ range T, q l ≤ c)
    (hgain : ∀ l (U : Fin n → Fin d → ℝ), stateRMS (feedbackPart (D l) U) ≤ q l * stateRMS U) :
    stateRMS (X T - Y T) ≤ Real.exp c * (stateRMS (X 0 - Y 0) +
      ∑ l ∈ range T, stateRMS (Ops.hyperUpdate (σ l) (Y l) (M l) (w l) (b l) - Y (l + 1))) := by
  let f := fun l => stateRMS (Ops.hyperUpdate (σ l) (Y l) (M l) (w l) (b l) - Y (l + 1))
  let a := fun t => if t = 0 then stateRMS (X 0 - Y 0) else f (t - 1)
  have ha (t : ℕ) : 0 ≤ a t := by dsimp only [a, f]; split <;> exact Real.sqrt_nonneg _
  have hchain := Chain.chain_bound (e := fun l => stateRMS (X l - Y l)) (ρ := fun l => 1 + q l) (a := a)
    (fun l => by linarith [hq l]) (by simp [a]) (T := T) (fun l _ => by
      simp only [a, Nat.add_one_ne_zero, ite_false, Nat.add_sub_cancel, f]
      rw [hrun l, split_block (σ l) (X l) (Y l) (Y (l + 1)) (M l) (D l) (w l) (b l) (hmix l)]
      refine (rms_add _ _).trans (add_le_add ((rms_add _ _).trans ?_) le_rfl)
      linarith [hgain l (X l - Y l)])
  refine hchain.trans ((Chain.near_identity_budget hq (fun l => ⟨by linarith [hq l], le_rfl⟩) hbudget ha).trans_eq ?_)
  rw [sum_range_succ']
  simp [a, f, add_comm]

/-- Mixers I + B_l / L (action order B) with ‖B_l‖₂ ≤ c: the near-identity stack over T ≤ L blocks with budget c. -/
theorem hyper_stack_near_identity (σ : ℕ → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ) (M B : ℕ → Fin n → Fin n → ℝ)
    (w : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) {c : ℝ} {L T : ℕ} (hL : 1 ≤ L) (hT : T ≤ L) (hc : 0 ≤ c)
    (hrun : ∀ l, X (l + 1) = Ops.hyperUpdate (σ l) (X l) (M l) (w l) (b l))
    (hmix : ∀ l j k, M l j k = (if j = k then 1 else 0) + B l k j / L)
    (hop : ∀ l (v : Fin n → ℝ), ∑ k, (∑ j, B l k j * v j) ^ 2 ≤ c ^ 2 * ∑ j, v j ^ 2) :
    stateRMS (X T - Y T) ≤ Real.exp c * (stateRMS (X 0 - Y 0) +
      ∑ l ∈ range T, stateRMS (Ops.hyperUpdate (σ l) (Y l) (M l) (w l) (b l) - Y (l + 1))) := by
  have hL0 : (0 : ℝ) < L := by exact_mod_cast hL
  refine hyper_stack_budget σ X Y M (fun l j k => B l k j / L) w b (fun _ => c / L) hrun hmix
    (fun _ => by positivity) ?_ fun l U => feedback_rms_of_op (by positivity) (fun v => ?_) U
  · rw [sum_const, card_range, nsmul_eq_mul, ← mul_div_assoc, div_le_iff₀ hL0]
    exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hT : (T : ℝ) ≤ L) hc).trans_eq (mul_comm _ _)
  · have he (k : Fin n) : ∑ j, B l k j / L * v j = (∑ j, B l k j * v j) / L := by
      rw [sum_div]; exact sum_congr rfl fun j _ => by ring
    simp_rw [he, div_pow, ← sum_div]
    rw [div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (hop l v) (sq_nonneg _)

/-- **The mixer lr exponent.** An unconstrained mixer I + L^a (H L^r) U_l (gauge a, lr H L^r) whose stored steps
    have entries |U| ≤ K L^s is a near-identity stack with budget n H K over the L blocks when r ≤ -1 - a - s. -/
theorem hyper_stack_lr (σ : ℕ → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ) (M U : ℕ → Fin n → Fin n → ℝ)
    (w : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) {a r s H K : ℝ} {L T : ℕ} (hL : 1 ≤ L) (hT : T ≤ L)
    (hH : 0 ≤ H) (hK : 0 ≤ K) (hr : r ≤ -1 - a - s)
    (hrun : ∀ l, X (l + 1) = Ops.hyperUpdate (σ l) (X l) (M l) (w l) (b l))
    (hmix : ∀ l j k, M l j k = (if j = k then 1 else 0) + (L : ℝ) ^ a * (H * (L : ℝ) ^ r) * U l j k)
    (hstep : ∀ l j k, |U l j k| ≤ K * (L : ℝ) ^ s) :
    stateRMS (X T - Y T) ≤ Real.exp (n * (H * K)) * (stateRMS (X 0 - Y 0) +
      ∑ l ∈ range T, stateRMS (Ops.hyperUpdate (σ l) (Y l) (M l) (w l) (b l) - Y (l + 1))) := by
  have h1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have h0 : (0 : ℝ) < L := by linarith
  refine hyper_stack_budget σ X Y M (fun l j k => (L : ℝ) ^ a * (H * (L : ℝ) ^ r) * U l j k) w b
    (fun _ => n * (H * K / L)) hrun hmix (fun _ => by positivity) ?_
    fun l V => feedback_rms_of_entries (by positivity) (fun j k => ?_) V
  · rw [sum_const, card_range, nsmul_eq_mul]
    calc (T : ℝ) * (n * (H * K / L)) = n * (H * K) * (T / L) := by ring
      _ ≤ n * (H * K) * 1 := mul_le_mul_of_nonneg_left
          ((div_le_one h0).2 (by exact_mod_cast hT)) (by positivity)
      _ = _ := mul_one _
  · rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (L : ℝ) ^ a * (H * (L : ℝ) ^ r))]
    calc _ ≤ (L : ℝ) ^ a * (H * (L : ℝ) ^ r) * (K * (L : ℝ) ^ s) :=
          mul_le_mul_of_nonneg_left (hstep l j k) (by positivity)
      _ = H * K * (L : ℝ) ^ (a + r + s) := by rw [Real.rpow_add h0, Real.rpow_add h0]; ring
      _ ≤ H * K * (L : ℝ) ^ (-1 : ℝ) :=
          mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le h1 (by linarith)) (by positivity)
      _ = H * K / L := by rw [Real.rpow_neg_one, div_eq_mul_inv]

/-- Sharpness: mixer perturbations with every entry at least t ≥ 0 and writes at least u ≥ 0 on a feature where the
    start is at least 1 grow it by m (n t + u) over m blocks. -/
theorem hyper_stack_lower (σ : ℕ → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (M D : ℕ → Fin n → Fin n → ℝ)
    (w : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (r : Fin d) {t u : ℝ} (ht : 0 ≤ t) (hu : 0 ≤ u)
    (hrun : ∀ l, X (l + 1) = Ops.hyperUpdate (σ l) (X l) (M l) (w l) (b l))
    (hmix : ∀ l j k, M l j k = (if j = k then 1 else 0) + D l j k)
    (hstart : ∀ k, 1 ≤ X 0 k r) (hpos : ∀ l j k, t ≤ D l j k) (hwrite : ∀ l k, u ≤ σ l * (w l k * b l r)) :
    ∀ (m : ℕ) k, 1 + (m : ℝ) * (n * t + u) ≤ X m k r := by
  intro m
  induction m with
  | zero => simpa using hstart
  | succ m ih =>
    intro k
    have hx (j : Fin n) : 1 ≤ X m j r := le_trans (le_add_of_nonneg_right (by positivity)) (ih j)
    have hs : (n : ℝ) * t ≤ ∑ j, D m j k * X m j r :=
      calc (n : ℝ) * t = ∑ _j : Fin n, t * 1 := by simp
        _ ≤ _ := sum_le_sum fun j _ => mul_le_mul (hpos m j k) (hx j) zero_le_one (ht.trans (hpos m j k))
    rw [hrun m, Ops.hyperUpdate_apply]
    simp only [hmix m, add_mul, ite_mul, one_mul, zero_mul, sum_add_distrib, sum_ite_eq', mem_univ, ite_true,
      Nat.cast_succ]
    linarith [ih k, hwrite m k]

/-- **The exponent is sharp.** The sign-like step U ≡ K L^s in a mixer I + L^a (H L^r) U, nonnegative writes and a
    feature starting at 1 or more: after the L blocks it is at least 1 + n H K L^(a + r + s + 1), unbounded in L
    whenever r > -1 - a - s and n H K > 0. -/
theorem hyper_stack_lr_sharp (σ : ℕ → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ) (w : ℕ → Fin n → ℝ)
    (b : ℕ → Fin d → ℝ) (r : Fin d) {a ρ s H K : ℝ} {L : ℕ} (hL : 1 ≤ L) (hH : 0 ≤ H) (hK : 0 ≤ K)
    (hrun : ∀ l, X (l + 1) = Ops.hyperUpdate (σ l) (X l) (M l) (w l) (b l))
    (hmix : ∀ l j k, M l j k = (if j = k then 1 else 0) + (L : ℝ) ^ a * (H * (L : ℝ) ^ ρ) * (K * (L : ℝ) ^ s))
    (hstart : ∀ k, 1 ≤ X 0 k r) (hwrite : ∀ l k, 0 ≤ σ l * (w l k * b l r)) (k : Fin n) :
    1 + n * H * K * (L : ℝ) ^ (a + ρ + s + 1) ≤ X L k r := by
  have h0 : (0 : ℝ) < L := by exact_mod_cast hL
  have h := hyper_stack_lower σ X M _ w b r (by positivity) le_rfl hrun hmix hstart (fun _ _ _ => le_rfl) hwrite L k
  rw [Real.rpow_add h0, Real.rpow_add h0, Real.rpow_add h0, Real.rpow_one]
  linarith

end TensorEngine.HyperDepth
