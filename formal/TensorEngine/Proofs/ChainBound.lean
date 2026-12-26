/- CHAIN: a perturbed linear iteration along an axis (positions, iterations, depth), e_{t+1} ≤ ρ_t e_t + a_{t+1},
   accumulates at most `response` = Σ_t (Π_{s>t} ρ_s) a_t, and its three regimes: contractive (memory 1 / (1 - r),
   uniform in the count), marginal (the count) and near-identity (e^c times the marginal bound). The norm form reads a
   recurrence S_{t+1} = A_t S_t + w_t whose maps contract by ρ_t; `Core/Memory.lean` decides its exponent. -/
import Mathlib.Analysis.SpecialFunctions.Exp

namespace TensorEngine.Chain

open Finset

/-- Σ_{t ≤ T} (Π_{t ≤ s < T} ρ_s) a_t. -/
noncomputable def response (ρ a : ℕ → ℝ) (T : ℕ) : ℝ := ∑ t ∈ range (T + 1), (∏ s ∈ Ico t T, ρ s) * a t

theorem response_zero (ρ a : ℕ → ℝ) : response ρ a 0 = a 0 := by simp [response]

theorem response_succ (ρ a : ℕ → ℝ) (T : ℕ) : response ρ a (T + 1) = ρ T * response ρ a T + a (T + 1) := by
  rw [response, sum_range_succ, Ico_self, prod_empty, one_mul, response, mul_sum]
  congr 1
  refine sum_congr rfl fun t ht => ?_
  rw [prod_Ico_succ_top (by have := mem_range.1 ht; omega)]
  ring

/-- More ratio and more forcing, more response. -/
theorem response_mono {ρ ρ' a a' : ℕ → ℝ} (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ ρ' t) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ a' t)
    (T : ℕ) : response ρ a T ≤ response ρ' a' T :=
  sum_le_sum fun t _ => mul_le_mul (prod_le_prod₀ (fun s _ => (hρ s).1) fun s _ => (hρ s).2) (ha t).2 (ha t).1
    (prod_nonneg fun s _ => (hρ s).1.trans (hρ s).2)

theorem response_const (ρ : ℕ → ℝ) (B : ℝ) (T : ℕ) :
    response ρ (fun _ => B) T = B * response ρ (fun _ => 1) T := by
  simp [response, mul_sum, mul_comm]

/-- **The chain bound.** -/
theorem chain_bound {ρ a e : ℕ → ℝ} (hρ : ∀ t, 0 ≤ ρ t) (h0 : e 0 ≤ a 0)
    (hstep : ∀ t, e (t + 1) ≤ ρ t * e t + a (t + 1)) (T : ℕ) : e T ≤ response ρ a T := by
  induction T with
  | zero => simpa [response_zero] using h0
  | succ T ih =>
    rw [response_succ]
    nlinarith [hstep T, mul_le_mul_of_nonneg_left ih (hρ T)]

/-- A recurrence S_{t+1} = A_t S_t + w_t from S_0 = 0 whose maps contract by ρ_t is a chain in its norm: the forcing
    at t + 1 is ‖w_t‖. -/
theorem norm_chain {E : Type*} [SeminormedAddCommGroup E] {A : ℕ → E → E} {w S : ℕ → E} {ρ : ℕ → ℝ}
    (hρ : ∀ t, 0 ≤ ρ t) (hA : ∀ t x, ‖A t x‖ ≤ ρ t * ‖x‖) (h0 : S 0 = 0) (hS : ∀ t, S (t + 1) = A t (S t) + w t)
    (T : ℕ) : ‖S T‖ ≤ response ρ (fun t => if t = 0 then 0 else ‖w (t - 1)‖) T :=
  chain_bound (e := fun t => ‖S t‖) hρ (by simp [h0]) (fun t => by
    simp only [Nat.add_one_ne_zero, ite_false, Nat.add_sub_cancel, hS]
    exact (norm_add_le _ _).trans (add_le_add_left (hA t (S t)) _)) T

section regimes

variable {ρ a : ℕ → ℝ} {T : ℕ}

theorem products_nonneg (hρ : ∀ t, 0 ≤ ρ t) (t : ℕ) : 0 ≤ ∏ s ∈ Ico t T, ρ s := prod_nonneg fun s _ => hρ s

/-- Marginal (‖A_t‖ ≤ 1): at most the forcings' sum, the count times their bound. -/
theorem marginal (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1) (ha : ∀ t, 0 ≤ a t) :
    response ρ a T ≤ ∑ t ∈ range (T + 1), a t :=
  sum_le_sum fun t _ => mul_le_of_le_one_left (ha t) (prod_le_one₀ (fun s _ => (hρ s).1) fun s _ => (hρ s).2)

/-- Contractive (‖A_t‖ ≤ r < 1): at most A / (1 - r), uniformly in the count. -/
theorem contractive {r A : ℝ} (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ r) (hr : r < 1) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ A) :
    response ρ a T ≤ A / (1 - r) := by
  have hr0 : 0 ≤ r := (hρ 0).1.trans (hρ 0).2
  have hA : 0 ≤ A := (ha 0).1.trans (ha 0).2
  have hpos : 0 < 1 - r := by linarith
  calc response ρ a T ≤ ∑ t ∈ range (T + 1), A * r ^ (T - t) := sum_le_sum fun t _ => by
        have hp : ∏ s ∈ Ico t T, ρ s ≤ r ^ (T - t) := by
          simpa using prod_le_prod₀ (s := Ico t T) (g := fun _ => r) (fun s _ => (hρ s).1) fun s _ => (hρ s).2
        nlinarith [(ha t).1, (ha t).2, products_nonneg (T := T) (fun s => (hρ s).1) t, pow_nonneg hr0 (T - t)]
    _ = A * ∑ l ∈ range (T + 1), r ^ l := by
        rw [← mul_sum, ← sum_range_reflect (fun l => r ^ l) (T + 1)]
        exact congrArg _ (sum_congr rfl fun l _ => by simp)
    _ ≤ A * (1 / (1 - r)) := by
        refine mul_le_mul_of_nonneg_left ?_ hA
        rw [le_div_iff₀ hpos, mul_comm, mul_neg_geom_sum]
        linarith [pow_nonneg hr0 (T + 1)]
    _ = A / (1 - r) := by ring

/-- Contractive, as an invariant: a property monotone in its bound that holds at A and passes from d to r d + A holds
    at A / (1 - r) at every step. -/
theorem contractive_invariant {P : ℕ → ℝ → Prop} {r A : ℝ} (hr : 0 ≤ r) (hr1 : r < 1) (hA : 0 ≤ A)
    (hmono : ∀ t d d', d ≤ d' → P t d → P t d') (h0 : P 0 A) (hs : ∀ t d, P t d → P (t + 1) (r * d + A)) (t : ℕ) :
    P t (A / (1 - r)) := by
  have hresp : ∀ t, P t (response (fun _ => r) (fun _ => A) t) := fun t => by
    induction t with
    | zero => simpa [response_zero] using h0
    | succ t ih => simpa only [response_succ] using hs t _ ih
  exact hmono t _ _ (contractive (fun _ => ⟨hr, le_rfl⟩) hr1 (fun _ => ⟨hA, le_rfl⟩)) (hresp t)

/-- Near-identity with a budget (‖A_t‖ ≤ 1 + q_t, Σ_{t<T} q_t ≤ c, discrete Grönwall): at most e^c times the
    marginal bound. -/
theorem near_identity_budget {q : ℕ → ℝ} {c : ℝ} (hq : ∀ t, 0 ≤ q t) (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1 + q t)
    (hc : ∑ t ∈ range T, q t ≤ c) (ha : ∀ t, 0 ≤ a t) :
    response ρ a T ≤ Real.exp c * ∑ t ∈ range (T + 1), a t := by
  rw [mul_sum]
  refine sum_le_sum fun t _ => mul_le_mul_of_nonneg_right ?_ (ha t)
  calc ∏ s ∈ Ico t T, ρ s ≤ ∏ s ∈ Ico t T, Real.exp (q s) :=
        prod_le_prod₀ (fun s _ => (hρ s).1) fun s _ => (hρ s).2.trans (by linarith [Real.add_one_le_exp (q s)])
    _ = Real.exp (∑ s ∈ Ico t T, q s) := (Real.exp_sum _ _).symm
    _ ≤ Real.exp c := Real.exp_le_exp.2 <| (sum_le_sum_of_subset_of_nonneg
        (fun s hs => mem_range.2 (mem_Ico.1 hs).2) fun s _ _ => hq s).trans hc

/-- Near-identity (‖A_t‖ ≤ 1 + c / T): at most e^c times the marginal bound. -/
theorem near_identity {c : ℝ} (hc : 0 ≤ c) (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1 + c / T) (ha : ∀ t, 0 ≤ a t) :
    response ρ a T ≤ Real.exp c * ∑ t ∈ range (T + 1), a t :=
  near_identity_budget (fun _ => div_nonneg hc T.cast_nonneg) hρ (by
    rw [sum_const, card_range, nsmul_eq_mul]
    rcases Nat.eq_zero_or_pos T with h | h
    · simp [h, hc]
    · rw [mul_div_cancel₀ _ (by exact_mod_cast h.ne')]) ha

end regimes

theorem list_prod_le_one {xs : List ℝ} (h : ∀ y ∈ xs, 0 ≤ y ∧ y ≤ 1) : xs.prod ≤ 1 := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    rw [List.prod_cons]
    have hy := h y (by simp)
    nlinarith [List.prod_nonneg fun z (hz : z ∈ ys) => (h z (by simp [hz])).1, ih fun z hz => h z (by simp [hz])]

/-- A product of norms in [0, 1] one of which is at most 1 - g is at most 1 - g (`gap_of_comp`). -/
theorem gap_of_comp {xs : List ℝ} {x g : ℝ} (hx : x ∈ xs) (hg : x ≤ 1 - g) (h : ∀ y ∈ xs, 0 ≤ y ∧ y ≤ 1) :
    xs.prod ≤ 1 - g := by
  induction xs with
  | nil => simp at hx
  | cons y ys ih =>
    rw [List.prod_cons]
    have hy := h y (by simp)
    have hys : 0 ≤ ys.prod ∧ ys.prod ≤ 1 :=
      ⟨List.prod_nonneg fun z hz => (h z (by simp [hz])).1, list_prod_le_one fun z hz => h z (by simp [hz])⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · nlinarith
    · nlinarith [ih hx fun z hz => h z (by simp [hz])]

end TensorEngine.Chain
