import TensorEngine.Core.Mehler
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.Nat.Choose.Basic

/-! Soundness of the Mehler tail checker (`Core/Mehler.lean`): the enclosure `answer` returns holds Σ_k a_k ρ^k for
every nonnegative series whose leading coefficients and falling-factorial totals lie in the given intervals (`sound`).
That the caller's a_k and M_j are the Hermite quantities of Mehler's formula and Parseval's identity is the caller's
premise, not part of this statement. -/

open Finset

noncomputable section

namespace TensorEngine.Core.Mehler

lemma sumTo_eq (f : ℕ → ℚ) (n : ℕ) : sumTo f n = ∑ i ∈ range n, f i := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp [sumTo, ih, sum_range_succ]

lemma fall_eq (k j : ℕ) : fall k j = k.descFactorial j := by
  induction j with
  | zero => simp [fall]
  | succ j ih => simp [fall, Nat.descFactorial_succ, ih]

lemma descFactorial_step (k j : ℕ) :
    (k + 1).descFactorial (j + 1) = k.descFactorial (j + 1) + (j + 1) * k.descFactorial j := by
  simp only [Nat.descFactorial_eq_factorial_mul_choose, Nat.choose_succ_succ', Nat.factorial_succ]
  ring

lemma ev_eq (c : List ℚ) (k : ℕ) : ev c k = ∑ j ∈ range c.length, coef c j * (k.descFactorial j : ℚ) := by
  simp [ev, sumTo_eq, fall_eq]

lemma length_dif (c : List ℚ) : (dif c).length = c.length - 1 := by simp [dif]

lemma coef_dif (c : List ℚ) {j : ℕ} (h : j < c.length - 1) :
    coef (dif c) j = ((j + 1 : ℕ) : ℚ) * coef c (j + 1) := by
  simp [coef, dif, h]

/-- A polynomial's value one step on is its value plus its difference's. -/
lemma ev_succ (c : List ℚ) (k : ℕ) : ev c (k + 1) = ev c k + ev (dif c) k := by
  by_cases h0 : c = []
  · subst h0
    simp [ev, sumTo, dif]
  obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (List.length_pos_iff.mpr h0).ne'
  have hd : ∑ j ∈ range m, coef (dif c) j * (k.descFactorial j : ℚ) =
      ∑ j ∈ range m, ((j + 1 : ℕ) : ℚ) * coef c (j + 1) * (k.descFactorial j : ℚ) :=
    sum_congr rfl fun j hj => by rw [coef_dif c (by
          rw [hm]
          simpa using mem_range.mp hj)]
  rw [ev_eq, ev_eq, ev_eq, length_dif, hm, Nat.succ_sub_one, hd, sum_range_succ' _ m, sum_range_succ' _ m]
  simp only [descFactorial_step, Nat.descFactorial_zero, Nat.cast_add, Nat.cast_mul, Nat.cast_one]
  have : ∀ j ∈ range m, coef c (j + 1) * (((k.descFactorial (j + 1) : ℕ) : ℚ) + ((j : ℚ) + 1) * k.descFactorial j) =
      coef c (j + 1) * k.descFactorial (j + 1) + ((j : ℚ) + 1) * coef c (j + 1) * k.descFactorial j := by
    intro j _
    ring
  rw [sum_congr rfl this, sum_add_distrib]
  ring

lemma ev_nil (k : ℕ) : ev [] k = 0 := by simp [ev, sumTo]

lemma length_difs (i : ℕ) : ∀ p : List ℚ, (difs i p).length = p.length - i := by
  induction i with
  | zero =>
    intro p
    simp [difs]
  | succ i ih =>
    intro p
    rw [difs, ih, length_dif]
    omega

/-- Newton's forward formula: φ(K + t) = Σ_i C(t, i) Δ^i φ(K). -/
lemma ev_newton (K : ℕ) : ∀ (t : ℕ) (p : List ℚ) (F : ℕ), p.length ≤ F →
    ev p (K + t) = ∑ i ∈ range F, (t.choose i : ℚ) * ev (difs i p) K := by
  intro t
  induction t with
  | zero =>
    intro p F hF
    cases F with
    | zero =>
      obtain rfl : p = [] := List.length_eq_zero_iff.mp (Nat.le_zero.mp hF)
      simp [ev_nil]
    | succ F => simp [sum_range_succ', difs]
  | succ t ih =>
    intro p F hF
    have hd : (dif p).length ≤ F := by
      rw [length_dif]
      omega
    rw [← add_assoc, ev_succ, ih p F hF, ih (dif p) F hd]
    cases F with
    | zero =>
      obtain rfl : p = [] := List.length_eq_zero_iff.mp (Nat.le_zero.mp hF)
      simp
    | succ F =>
      have hz : ev (difs (F + 1) p) K = 0 := by
        have : (difs (F + 1) p).length = 0 := by
          rw [length_difs]
          omega
        rw [List.length_eq_zero_iff.mp this, ev_nil]
      have e : ∀ i, difs i (dif p) = difs (i + 1) p := fun i => rfl
      simp only [e]
      rw [sum_range_succ' (fun i => (t.choose i : ℚ) * ev (difs i p) K) F,
        sum_range_succ (fun i => (t.choose i : ℚ) * ev (difs (i + 1) p) K) F,
        sum_range_succ' (fun i => ((t + 1).choose i : ℚ) * ev (difs i p) K) F, hz]
      simp only [Nat.choose_succ_succ', Nat.cast_add, add_mul, sum_add_distrib, Nat.choose_zero_right, mul_zero,
        add_zero]
      ring

/-- Σ_(i<r) C(t, i) x^i. -/
def binomSum (x : ℚ) (r t : ℕ) : ℚ := ∑ i ∈ range r, (t.choose i : ℚ) * x ^ i

lemma binomSum_zero (x : ℚ) (r : ℕ) : binomSum x r 0 = if r = 0 then 0 else 1 := by
  cases r <;> simp [binomSum, sum_range_succ']

lemma binomSum_succ (x : ℚ) (r t : ℕ) : binomSum x (r + 1) (t + 1) = binomSum x (r + 1) t + x * binomSum x r t := by
  simp only [binomSum]
  rw [sum_range_succ' _ r, sum_range_succ' _ r, mul_sum]
  simp only [Nat.choose_succ_succ', Nat.cast_add, add_mul, sum_add_distrib]
  have : ∀ i ∈ range r, x * ((t.choose i : ℚ) * x ^ i) = (t.choose i : ℚ) * x ^ (i + 1) := fun i _ => by ring
  rw [sum_congr rfl this]
  simp only [Nat.choose_zero_right, Nat.cast_one]
  ring

/-- Bonferroni: for b in [0, 1], the odd binomSum sums of (1 − (1 − b))^t's binomial series bound b^t above, the even
    ones below. -/
lemma bonferroni {b : ℚ} (h0 : 0 ≤ b) (h1 : b ≤ 1) : ∀ t r : ℕ,
    (r % 2 = 1 → b ^ t ≤ binomSum (b - 1) r t) ∧ (r % 2 = 0 → binomSum (b - 1) r t ≤ b ^ t) := by
  intro t
  induction t with
  | zero =>
    intro r
    rw [binomSum_zero]
    by_cases hr : r = 0
    · subst hr
      simp
    · simp [hr]
  | succ t ih =>
    intro r
    cases r with
    | zero => simp [binomSum, pow_nonneg h0]
    | succ r =>
      rw [binomSum_succ, pow_succ]
      have hx : b - 1 ≤ 0 := by linarith
      rcases Nat.mod_two_eq_zero_or_one r with hr | hr
      · have ⟨h1', _⟩ := ih (r + 1)
        have ⟨_, h2'⟩ := ih r
        constructor
        · intro _
          nlinarith [mul_le_mul_of_nonpos_left (h2' hr) hx, h1' (by omega)]
        · intro h
          omega
      · have ⟨_, h2'⟩ := ih (r + 1)
        have ⟨h1', _⟩ := ih r
        constructor
        · intro h
          omega
        · intro _
          nlinarith [mul_le_mul_of_nonpos_left (h1' hr) hx, h2' (by omega)]

lemma coef_map (s : ℚ) (c : List ℚ) (j : ℕ) : coef (c.map (s * ·)) j = s * coef c j := by
  simp only [coef, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases c[j]? <;> simp

@[simp] lemma sgn_true : sgn true = 1 := by simp [sgn, sgnI]

@[simp] lemma sgn_false : sgn false = -1 := by simp [sgn, sgnI]

lemma ev_scaled (c : Cert) (k : ℕ) : ev (scaled c) k = sgn c.up * ev c.coeffs k := by
  simp [scaled, ev_eq, coef_map, mul_sum, mul_assoc]

lemma absQ_eq (x : ℚ) : absQ x = |x| := by
  unfold absQ
  split_ifs with h
  · exact (abs_of_neg h).symm
  · exact (abs_of_nonneg (not_lt.mp h)).symm

/-- From the cutoff on, σ ρ^k stays below σ φ. -/
lemma tail_ev {ρ : ℚ} (hρ : absQ ρ ≤ 1) {c : Cert} (h : tail ρ c = true) (t : ℕ) :
    sgn c.up * ρ ^ (c.cutoff + t) ≤ ev (scaled c) (c.cutoff + t) := by
  simp only [tail, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  obtain ⟨hpar, hall⟩ := h
  rw [absQ_eq] at hρ
  have hb0 : 0 ≤ |ρ| := abs_nonneg ρ
  set p := scaled c
  have hrF : c.order ≤ max p.length c.order := le_max_right _ _
  have hN := ev_newton c.cutoff t p (max p.length c.order) (le_max_left _ _)
  have hlow : ∑ i ∈ range (max p.length c.order), (t.choose i : ℚ) * lead ρ c i ≤
      ev p (c.cutoff + t) := by
    rw [hN]
    exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hall i (mem_range.mp hi)) (Nat.cast_nonneg _)
  have hsum : ∑ i ∈ range (max p.length c.order), (t.choose i : ℚ) * lead ρ c i =
      sgn (plus ρ c) * |ρ| ^ c.cutoff * binomSum (|ρ| - 1) c.order t := by
    rw [← sum_subset (range_subset_range.2 hrF) fun i _ hi => by
      rw [mem_range, not_lt] at hi
      simp [lead, not_lt.mpr hi]]
    simp only [binomSum, mul_sum]
    refine sum_congr rfl fun i hi => ?_
    simp only [lead, mem_range.mp hi, ite_true, absQ_eq]
    ring
  rw [hsum] at hlow
  by_cases hp : plus ρ c = true
  · simp only [hp, sgn_true, one_mul] at hlow
    have hodd : c.order % 2 = 1 := by simpa [hp] using hpar
    have hbon := (bonferroni hb0 hρ t c.order).1 hodd
    calc sgn c.up * ρ ^ (c.cutoff + t) ≤ |sgn c.up * ρ ^ (c.cutoff + t)| := le_abs_self _
      _ = |ρ| ^ c.cutoff * |ρ| ^ t := by
          rw [abs_mul, abs_pow, ← pow_add]
          cases c.up <;> simp
      _ ≤ |ρ| ^ c.cutoff * binomSum (|ρ| - 1) c.order t := mul_le_mul_of_nonneg_left hbon (pow_nonneg hb0 _)
      _ ≤ _ := hlow
  · simp only [Bool.not_eq_true] at hp
    obtain ⟨hup, hnn⟩ : c.up = false ∧ 0 ≤ ρ := by simpa [plus] using hp
    have heven : c.order % 2 = 0 := by simpa [hp] using hpar
    have hbon := (bonferroni hb0 hρ t c.order).2 heven
    simp only [hp, sgn_false, abs_of_nonneg hnn] at hlow
    simp only [hup, sgn_false, abs_of_nonneg hnn] at hbon ⊢
    rw [pow_add]
    nlinarith [mul_le_mul_of_nonneg_left hbon (pow_nonneg hnn c.cutoff)]

lemma cross {σ pn : ℤ} {pd : ℕ} {e : ℚ} (hpd : 0 < pd) (h : σ * pn * (e.den : ℤ) ≤ e.num * (pd : ℤ)) :
    (σ : ℚ) * ((pn : ℚ) / pd) ≤ e := by
  have hd : (0 : ℚ) < e.den := by exact_mod_cast e.den_pos
  have hp : (0 : ℚ) < pd := by exact_mod_cast hpd
  have h' : (σ : ℚ) * pn * e.den ≤ e.num * pd := by exact_mod_cast h
  calc (σ : ℚ) * (pn / pd) = σ * pn / pd := by ring
    _ ≤ e.num / e.den := (div_le_div_iff₀ hp hd).2 h'
    _ = e := Rat.num_div_den e

lemma windowFrom_sound {ρ : ℚ} {n : ℕ} {p : List ℚ} {σ : ℤ} {K : ℕ} :
    ∀ (fuel k : ℕ) (pn : ℤ) (pd : ℕ), K + 1 - k ≤ fuel → pn = ρ.num ^ k → pd = ρ.den ^ k →
      windowFrom ρ n p σ K k pn pd = true → ∀ j, k ≤ j → j ≤ K → n ≤ j → (σ : ℚ) * ρ ^ j ≤ ev p j := by
  intro fuel
  induction fuel with
  | zero =>
    intro k pn pd hf _ _ _ j hkj hjK
    omega
  | succ f ih =>
    intro k pn pd hf hpn hpd h j hkj hjK hnj
    rw [windowFrom] at h
    have hk : ¬ K < k := by omega
    simp only [hk, ite_false, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases Nat.eq_or_lt_of_le hkj with rfl | hlt
    · rcases h.1 with h1 | h1
      · omega
      · have hρk : ρ ^ k = (pn : ℚ) / pd := by
          rw [hpn, hpd]
          push_cast
          rw [← div_pow, Rat.num_div_den]
        rw [hρk]
        exact cross (by
            rw [hpd]
            exact pow_pos ρ.den_pos _) h1
    · exact ih (k + 1) (pn * ρ.num) (pd * ρ.den) (by omega) (by rw [hpn, pow_succ]) (by rw [hpd, pow_succ]) h.2 j hlt
        hjK hnj

/-- An accepted certificate dominates σ ρ^k at every k from n on. -/
lemma accepted_ev {ρ : ℚ} {as ms : List (ℚ × ℚ)} {c : Cert} (hρ : absQ ρ ≤ 1)
    (h : accepted ρ as ms c = true) {k : ℕ} (hk : as.length ≤ k) : sgn c.up * ρ ^ k ≤ ev (scaled c) k := by
  simp only [accepted, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨_, _⟩, _⟩, hw⟩, ht⟩ := h
  by_cases hkK : k ≤ c.cutoff
  · exact windowFrom_sound (c.cutoff + 1) 0 1 1 (by omega) (pow_zero _).symm (pow_zero _).symm hw k (Nat.zero_le _)
      hkK hk
  · obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le (not_le.mp hkK).le
    exact tail_ev hρ ht t

/-- The premises on the series: nonnegative a, its leading coefficients and falling-factorial totals M_j (sums of
    k^(j) a_k) inside the intervals. -/
def Fits (as ms : List (ℚ × ℚ)) (a M : ℕ → ℝ) : Prop :=
  (∀ k, 0 ≤ a k) ∧ (∀ k < as.length, ((as.getD k (0, 0)).1 : ℝ) ≤ a k ∧ a k ≤ (as.getD k (0, 0)).2) ∧
  ∀ j < ms.length, HasSum (fun k => a k * (k.descFactorial j : ℝ)) (M j) ∧
    ((ms.getD j (0, 0)).1 : ℝ) ≤ M j ∧ M j ≤ (ms.getD j (0, 0)).2

lemma endOf_up {x : ℚ} {iv : ℚ × ℚ} {a : ℝ} (h1 : (iv.1 : ℝ) ≤ a) (h2 : a ≤ iv.2) :
    a * x ≤ ((x * endOf x iv true : ℚ) : ℝ) := by
  by_cases hx : 0 < x
  · have hx' : (0 : ℝ) ≤ x := by exact_mod_cast hx.le
    simp only [endOf, hx, decide_true, beq_self_eq_true, ite_true]
    push_cast
    nlinarith [mul_le_mul_of_nonneg_left h2 hx']
  · have hx' : (x : ℝ) ≤ 0 := by exact_mod_cast not_lt.mp hx
    simp [endOf, hx]
    nlinarith [mul_nonneg (sub_nonneg.2 h1) (neg_nonneg.2 hx')]

lemma endOf_low {x : ℚ} {iv : ℚ × ℚ} {a : ℝ} (h1 : (iv.1 : ℝ) ≤ a) (h2 : a ≤ iv.2) :
    ((x * endOf x iv false : ℚ) : ℝ) ≤ a * x := by
  by_cases hx : 0 < x
  · have hx' : (0 : ℝ) ≤ x := by exact_mod_cast hx.le
    simp [endOf, hx]
    nlinarith [mul_le_mul_of_nonneg_left h1 hx']
  · have hx' : (x : ℝ) ≤ 0 := by exact_mod_cast not_lt.mp hx
    simp [endOf, hx]
    nlinarith [mul_nonneg (sub_nonneg.2 h2) (neg_nonneg.2 hx')]

lemma cast_ev (c : List ℚ) (k : ℕ) :
    ((ev c k : ℚ) : ℝ) = ∑ j ∈ range c.length, (coef c j : ℝ) * (k.descFactorial j : ℝ) := by
  rw [ev_eq]
  push_cast
  rfl

/-- An accepted certificate bounds the series on its side. -/
theorem bound_sound {ρ : ℚ} {as ms : List (ℚ × ℚ)} {c : Cert} {a M : ℕ → ℝ} {x : ℝ} (hρ : absQ ρ ≤ 1)
    (hc : accepted ρ as ms c = true) (hf : Fits as ms a M) (hx : HasSum (fun k => a k * (ρ : ℝ) ^ k) x) :
    (c.up = true → x ≤ (bound ρ as ms c : ℝ)) ∧ (c.up = false → (bound ρ as ms c : ℝ) ≤ x) := by
  obtain ⟨ha0, haI, hM⟩ := hf
  have hlen : c.coeffs.length ≤ ms.length := by
    simp only [accepted, Bool.and_eq_true, decide_eq_true_eq] at hc
    exact hc.1.1.1.1
  have hφ : HasSum (fun k => a k * (ev c.coeffs k : ℝ))
      (∑ j ∈ range c.coeffs.length, (coef c.coeffs j : ℝ) * M j) := by
    have := hasSum_sum (s := range c.coeffs.length)
      (f := fun j k => (coef c.coeffs j : ℝ) * (a k * (k.descFactorial j : ℝ)))
      (a := fun j => (coef c.coeffs j : ℝ) * M j)
      (fun j hj => (hM j (lt_of_lt_of_le (mem_range.mp hj) hlen)).1.mul_left _)
    convert this using 1
    funext k
    rw [cast_ev, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have hdiff : HasSum (fun k => a k * ((ρ : ℝ) ^ k - ev c.coeffs k))
      (x - ∑ j ∈ range c.coeffs.length, (coef c.coeffs j : ℝ) * M j) := by
    convert hx.sub hφ using 1
    funext k
    ring
  have hhead : HasSum (fun k => if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0)
      (∑ k ∈ range as.length, a k * ((ρ : ℝ) ^ k - ev c.coeffs k)) := by
    have h0 : HasSum (fun k => if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0)
        (∑ k ∈ range as.length, if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0) :=
      hasSum_sum_of_ne_finset_zero fun k hk => by
        simp only [mem_range, not_lt] at hk
        simp [not_lt.mpr hk]
    have e : (∑ k ∈ range as.length, if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0) =
        ∑ k ∈ range as.length, a k * ((ρ : ℝ) ^ k - ev c.coeffs k) :=
      sum_congr rfl fun k hk => by simp [mem_range.mp hk]
    rwa [e] at h0
  have hψ : ∀ k, as.length ≤ k → sgn c.up * ρ ^ k ≤ sgn c.up * ev c.coeffs k := fun k hk => by
    simpa [ev_scaled] using accepted_ev hρ hc hk
  have hcast : ∀ k, (((ρ ^ k - ev c.coeffs k : ℚ)) : ℝ) = (ρ : ℝ) ^ k - ev c.coeffs k := fun k => by
    push_cast
    rfl
  have hbound : (bound ρ as ms c : ℝ) =
      ∑ k ∈ range as.length,
        (((ρ ^ k - ev c.coeffs k) * endOf (ρ ^ k - ev c.coeffs k) (as.getD k (0, 0)) c.up : ℚ) : ℝ) +
      ∑ j ∈ range c.coeffs.length,
        ((coef c.coeffs j * endOf (coef c.coeffs j) (ms.getD j (0, 0)) c.up : ℚ) : ℝ) := by
    simp only [bound, sumTo_eq, Rat.cast_add, Rat.cast_sum]
  constructor
  · intro hu
    have hψ' : ∀ k, as.length ≤ k → (ρ : ℝ) ^ k ≤ ev c.coeffs k := fun k hk => by
      have q : ρ ^ k ≤ ev c.coeffs k := by
        have := hψ k hk
        simp [hu] at this
        linarith
      exact_mod_cast q
    have hpt : ∀ k, a k * ((ρ : ℝ) ^ k - ev c.coeffs k) ≤
        if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0 := fun k => by
      by_cases hk : k < as.length
      · simp [hk]
      · simp only [hk, ite_false]
        exact mul_nonpos_of_nonneg_of_nonpos (ha0 k) (sub_nonpos.2 (hψ' k (not_lt.mp hk)))
    have hle := hasSum_le hpt hdiff hhead
    have h1 : ∑ k ∈ range as.length, a k * ((ρ : ℝ) ^ k - ev c.coeffs k) ≤
        ∑ k ∈ range as.length,
          (((ρ ^ k - ev c.coeffs k) * endOf (ρ ^ k - ev c.coeffs k) (as.getD k (0, 0)) c.up : ℚ) : ℝ) :=
      sum_le_sum fun k hk => by
        have := endOf_up (x := ρ ^ k - ev c.coeffs k) (haI k (mem_range.mp hk)).1 (haI k (mem_range.mp hk)).2
        rw [hcast] at this
        rwa [hu]
    have h2 : ∑ j ∈ range c.coeffs.length, (coef c.coeffs j : ℝ) * M j ≤
        ∑ j ∈ range c.coeffs.length, ((coef c.coeffs j * endOf (coef c.coeffs j) (ms.getD j (0, 0)) c.up : ℚ) : ℝ) :=
      sum_le_sum fun j hj => by
        have hj' := lt_of_lt_of_le (mem_range.mp hj) hlen
        have := endOf_up (x := coef c.coeffs j) (hM j hj').2.1 (hM j hj').2.2
        rw [hu]
        linarith [mul_comm (M j) (coef c.coeffs j : ℝ)]
    rw [hbound]
    linarith
  · intro hu
    have hψ' : ∀ k, as.length ≤ k → (ev c.coeffs k : ℝ) ≤ (ρ : ℝ) ^ k := fun k hk => by
      have q : ev c.coeffs k ≤ ρ ^ k := by
        have := hψ k hk
        simp [hu] at this
        linarith
      exact_mod_cast q
    have hpt : ∀ k, (if k < as.length then a k * ((ρ : ℝ) ^ k - ev c.coeffs k) else 0) ≤
        a k * ((ρ : ℝ) ^ k - ev c.coeffs k) := fun k => by
      by_cases hk : k < as.length
      · simp [hk]
      · simp only [hk, ite_false]
        exact mul_nonneg (ha0 k) (sub_nonneg.2 (hψ' k (not_lt.mp hk)))
    have hle := hasSum_le hpt hhead hdiff
    have h1 : ∑ k ∈ range as.length,
        (((ρ ^ k - ev c.coeffs k) * endOf (ρ ^ k - ev c.coeffs k) (as.getD k (0, 0)) c.up : ℚ) : ℝ) ≤
        ∑ k ∈ range as.length, a k * ((ρ : ℝ) ^ k - ev c.coeffs k) :=
      sum_le_sum fun k hk => by
        have := endOf_low (x := ρ ^ k - ev c.coeffs k) (haI k (mem_range.mp hk)).1 (haI k (mem_range.mp hk)).2
        rw [hcast] at this
        rwa [hu]
    have h2 : ∑ j ∈ range c.coeffs.length,
        ((coef c.coeffs j * endOf (coef c.coeffs j) (ms.getD j (0, 0)) c.up : ℚ) : ℝ) ≤
        ∑ j ∈ range c.coeffs.length, (coef c.coeffs j : ℝ) * M j :=
      sum_le_sum fun j hj => by
        have hj' := lt_of_lt_of_le (mem_range.mp hj) hlen
        have := endOf_low (x := coef c.coeffs j) (hM j hj').2.1 (hM j hj').2.2
        rw [hu]
        linarith [mul_comm (M j) (coef c.coeffs j : ℝ)]
    rw [hbound]
    linarith

lemma foldl_larger {y : ℝ} : ∀ (ls : List ℚ) (l : ℚ), (l : ℝ) ≤ y → (∀ b ∈ ls, (b : ℝ) ≤ y) →
    ((ls.foldl larger l : ℚ) : ℝ) ≤ y := by
  intro ls
  induction ls with
  | nil =>
    intro l hl _
    simpa using hl
  | cons b ls ih =>
    intro l hl hb
    refine ih _ ?_ fun b' hb' => hb b' (List.mem_cons_of_mem _ hb')
    have := hb b (List.mem_cons_self ..)
    unfold larger
    split_ifs <;> assumption

lemma foldl_smaller {y : ℝ} : ∀ (ls : List ℚ) (l : ℚ), y ≤ (l : ℝ) → (∀ b ∈ ls, y ≤ (b : ℝ)) →
    y ≤ ((ls.foldl smaller l : ℚ) : ℝ) := by
  intro ls
  induction ls with
  | nil =>
    intro l hl _
    simpa using hl
  | cons b ls ih =>
    intro l hl hb
    refine ih _ ?_ fun b' hb' => hb b' (List.mem_cons_of_mem _ hb')
    have := hb b (List.mem_cons_self ..)
    unfold smaller
    split_ifs <;> assumption

/-- Whenever `answer` returns an enclosure it holds Σ_k a_k ρ^k, for every nonnegative a with the leading
    coefficients in `as` (k < as.length) and falling-factorial totals M_j = Σ_k a_k k^(j) in `ms` (j < ms.length). -/
theorem sound {ρ : ℚ} {as ms : List (ℚ × ℚ)} {certs : List Cert} {lo hi : ℚ}
    (h : answer ρ as ms certs = .ok (lo, hi)) {a M : ℕ → ℝ} (hf : Fits as ms a M) {x : ℝ}
    (hx : HasSum (fun k => a k * (ρ : ℝ) ^ k) x) : (lo : ℝ) ≤ x ∧ x ≤ hi := by
  unfold answer at h
  split_ifs at h with hρ hinv
  have hρ' : absQ ρ ≤ 1 := not_lt.mp hρ
  have hends : ∀ up, ∀ b ∈ ends ρ as ms certs up, ∃ c, accepted ρ as ms c = true ∧ c.up = up ∧ b = bound ρ as ms c := by
    intro up b hb
    simp only [ends, List.mem_map, List.mem_filter, beq_iff_eq] at hb
    obtain ⟨c, ⟨⟨_, hu⟩, hc⟩, rfl⟩ := hb
    exact ⟨c, hc, hu, rfl⟩
  have hlow : ∀ b ∈ ends ρ as ms certs false, (b : ℝ) ≤ x := fun b hb => by
    obtain ⟨c, hc, hu, rfl⟩ := hends false b hb
    exact (bound_sound hρ' hc hf hx).2 hu
  have hup : ∀ b ∈ ends ρ as ms certs true, x ≤ (b : ℝ) := fun b hb => by
    obtain ⟨c, hc, hu, rfl⟩ := hends true b hb
    exact (bound_sound hρ' hc hf hx).1 hu
  rcases hl : ends ρ as ms certs false with _ | ⟨l, ls⟩ <;> rcases hu : ends ρ as ms certs true with _ | ⟨u, us⟩ <;>
    simp [hl, hu] at h
  obtain ⟨rfl, rfl⟩ := h
  rw [hl] at hlow
  rw [hu] at hup
  exact ⟨foldl_larger ls l (hlow l (List.mem_cons_self ..)) fun b hb => hlow b (List.mem_cons_of_mem _ hb),
    foldl_smaller us u (hup u (List.mem_cons_self ..)) fun b hb => hup b (List.mem_cons_of_mem _ hb)⟩

end TensorEngine.Core.Mehler
