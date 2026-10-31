/- The Tame calculus of the a-priori bounds (task 41), G4. A family of functions of the matrix entries is `Tame` if
   it is C^∞ and its scaled partials of every order have every moment bounded uniformly in the width, in the index
   and in every entry law of the class. Tame is closed under reindexing, unions, constants, sums, products and
   composition with `PolySmooth` functions; each closure peels one derivative (`TameUpTo.succ_of`) and applies the
   product / chain rule of `Deriv.lean`. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Programs.Univ.Apriori.Deriv

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- The q-th absolute moment of F under P is integrable and at most B. -/
def MomLe {n : ℕ} (P : Measure (Idx M n → ℝ)) (F : (Idx M n → ℝ) → ℝ) (q : ℕ) (B : ℝ) : Prop :=
  Integrable (fun W => |F W| ^ q) P ∧ ∫ W, |F W| ^ q ∂P ≤ B

/-- Moments of every order of all scaled partials of order ≤ R are bounded uniformly in `n`, the index and the
    entry laws of the class. -/
def TameUpTo (m : ℕ → ℝ) (R : ℕ) {ι : ℕ → Type}
    (F : (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ) : Prop :=
  ∀ q : ℕ, ∃ B : ℝ, ∀ (n : ℕ) (ν : Idx M n → Measure ℝ), (∀ e, InClass m (ν e)) →
    ∀ (i : ι n) (es : List (Idx M n)), es.length ≤ R → MomLe (prodLaw ν) (spd es (F n i)) q B

/-- C^∞ with scaled partials of every order tame. -/
def Tame (m : ℕ → ℝ) {ι : ℕ → Type} (F : (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ) : Prop :=
  (∀ n i, ContDiff ℝ ∞ (F n i)) ∧ ∀ R, TameUpTo m R F

/-! ### Moment bounds -/

section Moments

variable {n : ℕ} {P : Measure (Idx M n → ℝ)} {q : ℕ} {F G H g : (Idx M n → ℝ) → ℝ} {B : ℝ}

/-- Absolute powers of a finite sum, against the powers of the summands. -/
theorem abs_sum_pow_le {ι : Type*} (s : Finset ι) (a : ι → ℝ) (q : ℕ) :
    |∑ i ∈ s, a i| ^ q ≤ ((s.card : ℝ) + 1) ^ q * (1 + ∑ i ∈ s, |a i| ^ q) := by
  have hS : 0 ≤ ∑ i ∈ s, |a i| ^ q := Finset.sum_nonneg fun i _ => by positivity
  have hc : (0 : ℝ) ≤ s.card := Nat.cast_nonneg _
  rcases q with _ | q
  · simp
  calc |∑ i ∈ s, a i| ^ (q + 1) ≤ (∑ i ∈ s, |a i|) ^ (q + 1) :=
        pow_le_pow_left₀ (abs_nonneg _) (Finset.abs_sum_le_sum_abs _ _) _
    _ ≤ (s.card : ℝ) ^ q * ∑ i ∈ s, |a i| ^ (q + 1) :=
        pow_sum_le_card_mul_sum_pow (fun i _ => abs_nonneg (a i)) q
    _ ≤ ((s.card : ℝ) + 1) ^ (q + 1) * (1 + ∑ i ∈ s, |a i| ^ (q + 1)) := by
        refine mul_le_mul ?_ (by linarith) (by simpa using hS) (by positivity)
        exact (pow_le_pow_left₀ hc (by linarith) q).trans (pow_le_pow_right₀ (by linarith) q.le_succ)

theorem MomLe.mono (h : MomLe P F q B) {B' : ℝ} (hB : B ≤ B') : MomLe P F q B' :=
  ⟨h.1, h.2.trans hB⟩

/-- A continuous function dominated by an integrable one. -/
theorem MomLe.of_le (hH : Continuous H) (hg : Integrable g P) (hle : ∀ W, |H W| ^ q ≤ g W)
    (hB : ∫ W, g W ∂P ≤ B) : MomLe P H q B := by
  have hm : AEStronglyMeasurable (fun W => |H W| ^ q) P :=
    ((continuous_abs.comp hH).pow q).aestronglyMeasurable
  have hi : Integrable (fun W => |H W| ^ q) P :=
    hg.mono' hm (ae_of_all _ fun W => by
      rw [Real.norm_of_nonneg (by positivity)]
      exact hle W)
  exact ⟨hi, (integral_mono hi hg hle).trans hB⟩

theorem MomLe.const_mul {c C : ℝ} (hc : |c| ≤ C) (hF : Continuous F) (h : MomLe P F q B) :
    MomLe P (fun W => c * F W) q (C ^ q * B) := by
  have hC : 0 ≤ C := (abs_nonneg c).trans hc
  refine MomLe.of_le (continuous_const.mul hF) (h.1.const_mul (C ^ q)) (fun W => ?_) ?_
  · rw [abs_mul, mul_pow]
    gcongr
  · rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left h.2 (pow_nonneg hC q)

theorem MomLe.mul (hF : Continuous F) (hG : Continuous G) (h₁ : MomLe P F (2 * q) B)
    {B₂ : ℝ} (h₂ : MomLe P G (2 * q) B₂) : MomLe P (fun W => F W * G W) q ((B + B₂) / 2) := by
  refine MomLe.of_le (g := fun W => (|F W| ^ (2 * q) + |G W| ^ (2 * q)) / 2) (hF.mul hG)
    ((h₁.1.add h₂.1).div_const 2) (fun W => ?_) ?_
  · have := two_mul_le_add_sq (|F W| ^ q) (|G W| ^ q)
    rw [abs_mul, mul_pow, pow_mul' _ 2 q, pow_mul' _ 2 q]
    linarith
  · rw [integral_div, integral_add h₁.1 h₂.1]
    linarith [h₁.2, h₂.2]

theorem MomLe.sum [IsProbabilityMeasure P] {κ : Type} [Fintype κ] {F : κ → (Idx M n → ℝ) → ℝ}
    {B : κ → ℝ}
    (hF : ∀ l, Continuous (F l)) (h : ∀ l, MomLe P (F l) q (B l)) :
    MomLe P (fun W => ∑ l, F l W) q (((Fintype.card κ : ℝ) + 1) ^ q * (1 + ∑ l, B l)) := by
  have hsum : Integrable (fun W => ∑ l, |F l W| ^ q) P := integrable_finsetSum _ fun l _ => (h l).1
  refine MomLe.of_le (g := fun W => ((Fintype.card κ : ℝ) + 1) ^ q * (1 + ∑ l, |F l W| ^ q))
    (continuous_finsetSum _ fun l _ => hF l) (((integrable_const (1 : ℝ)).add hsum).const_mul _)
    (fun W => ?_) ?_
  · simpa using abs_sum_pow_le Finset.univ (fun l => F l W) q
  · rw [integral_const_mul, integral_add (integrable_const _) hsum, integral_finsetSum _ fun l _ => (h l).1]
    simp only [integral_const, probReal_univ, smul_eq_mul, mul_one]
    gcongr with l
    exact (h l).2

theorem MomLe.add [IsProbabilityMeasure P] (hF : Continuous F) (hG : Continuous G) (h₁ : MomLe P F q B)
    {B₂ : ℝ} (h₂ : MomLe P G q B₂) : MomLe P (fun W => F W + G W) q (3 ^ q * (1 + (B + B₂))) := by
  have h := MomLe.sum (P := P) (κ := Bool) (F := fun b => if b then F else G) (B := fun b => if b then B else B₂)
    (fun b => by cases b <;> simpa) fun b => by cases b <;> simpa
  simp only [Fintype.sum_bool, Fintype.card_bool, ite_true, Bool.false_eq_true, ite_false, Nat.cast_ofNat] at h
  convert h using 2
  norm_num

end Moments

/-! ### Constants and a bound on `f ∘ u` -/

section Comp

/-- `(1 + ‖y‖)^N` against `1 + ‖y‖^N`. -/
private theorem one_add_norm_pow_le {j : ℕ} (y : Fin j → ℝ) (N : ℕ) :
    (1 + ‖y‖) ^ N ≤ 2 ^ N * (1 + ‖y‖ ^ N) := by
  have := add_pow_le zero_le_one (norm_nonneg y) N
  rw [one_pow] at this
  exact this.trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (Nat.sub_le N 1)) (by positivity))

/-- The sup norm against the sum of the coordinate powers. -/
private theorem norm_pow_le {j : ℕ} (y : Fin j → ℝ) (N : ℕ) :
    ‖y‖ ^ N ≤ ((j : ℝ) + 1) ^ N * (1 + ∑ a, |y a| ^ N) := by
  have hS : 0 ≤ ∑ a, |y a| := Finset.sum_nonneg fun a _ => abs_nonneg _
  have h1 : ‖y‖ ≤ ∑ a, |y a| := (pi_norm_le_iff_of_nonneg hS).2 fun a => by
    simpa using Finset.single_le_sum (f := fun a => |y a|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
  calc ‖y‖ ^ N ≤ (∑ a, |y a|) ^ N := pow_le_pow_left₀ (norm_nonneg _) h1 N
    _ = (abs (∑ a, |y a|)) ^ N := by rw [abs_of_nonneg hS]
    _ ≤ _ := by simpa using abs_sum_pow_le Finset.univ (fun a => |y a|) N

/-- Polynomial growth turns bounded `N`-th moments of the `u a` into a bounded `q`-th moment of `f ∘ u`. -/
theorem PolySmooth.momLe_comp {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : PolySmooth f) (q : ℕ) :
    ∃ (N : ℕ) (K₁ K₂ : ℝ), 0 ≤ K₂ ∧ ∀ {n : ℕ} (P : Measure (Idx M n → ℝ)) [IsProbabilityMeasure P]
      (u : Fin j → (Idx M n → ℝ) → ℝ), (∀ a, Continuous (u a)) → ∀ B : ℝ,
      (∀ a, MomLe P (u a) N B) →
      MomLe P (fun W => f fun a => u a W) q (K₁ + K₂ * B) := by
  obtain ⟨C, p, hC⟩ := hf.growth
  refine ⟨p * q, |C| ^ q * 2 ^ (p * q) * (1 + ((j : ℝ) + 1) ^ (p * q)),
    |C| ^ q * 2 ^ (p * q) * ((j : ℝ) + 1) ^ (p * q) * j, by positivity, fun {n} P _ u hu B hB => ?_⟩
  have hint : ∀ a, Integrable (fun W => |u a W| ^ (p * q)) P := fun a => (hB a).1
  have hsum : Integrable (fun W => ∑ a, |u a W| ^ (p * q)) P := integrable_finsetSum _ fun a _ => hint a
  refine MomLe.of_le
    (g := fun W => |C| ^ q * 2 ^ (p * q) * (1 + ((j : ℝ) + 1) ^ (p * q))
      + |C| ^ q * 2 ^ (p * q) * ((j : ℝ) + 1) ^ (p * q) * ∑ a, |u a W| ^ (p * q))
    (hf.1.continuous.comp (continuous_pi hu))
    ((integrable_const _).add (hsum.const_mul (|C| ^ q * 2 ^ (p * q) * ((j : ℝ) + 1) ^ (p * q))))
    (fun W => ?_) ?_
  · set y : Fin j → ℝ := fun a => u a W
    have h1 : |f y| ^ q ≤ (|C| * (1 + ‖y‖) ^ p) ^ q :=
      pow_le_pow_left₀ (abs_nonneg _) ((hC y).trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))) q
    have h2 := one_add_norm_pow_le y (p * q)
    have h3 := norm_pow_le y (p * q)
    have hC0 : 0 ≤ |C| ^ q := by positivity
    calc |f y| ^ q ≤ |C| ^ q * (1 + ‖y‖) ^ (p * q) := by
          rw [mul_pow, ← pow_mul] at h1
          exact h1
      _ ≤ |C| ^ q * (2 ^ (p * q) * (1 + ((j : ℝ) + 1) ^ (p * q) * (1 + ∑ a, |y a| ^ (p * q)))) := by
          gcongr
          exact h2.trans (by gcongr)
      _ = _ := by ring
  · rw [integral_add (integrable_const _) (hsum.const_mul _), integral_const, integral_const_mul,
      integral_finsetSum _ fun a _ => hint a]
    simp only [probReal_univ, smul_eq_mul, one_mul]
    have hS : ∑ a, ∫ W, |u a W| ^ (p * q) ∂P ≤ j * B := by
      simpa using Finset.sum_le_sum (s := Finset.univ) fun a _ => (hB a).2
    have hK : 0 ≤ |C| ^ q * 2 ^ (p * q) * ((j : ℝ) + 1) ^ (p * q) := by positivity
    nlinarith [mul_le_mul_of_nonneg_left hS hK]

end Comp

/-! ### Basic closure -/

variable {m : ℕ → ℝ} {R : ℕ} {ι ι' : ℕ → Type} {F G : (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ}

theorem TameUpTo.mono (h : TameUpTo m R F) {R' : ℕ} (hR : R' ≤ R) : TameUpTo m R' F := fun q =>
  let ⟨B, hB⟩ := h q
  ⟨B, fun n ν hν i es hes => hB n ν hν i es (hes.trans hR)⟩

theorem TameUpTo.reindex (g : ∀ n, ι' n → ι n) (h : TameUpTo m R F) :
    TameUpTo m R (fun n i => F n (g n i)) := fun q =>
  let ⟨B, hB⟩ := h q
  ⟨B, fun n ν hν i es hes => hB n ν hν (g n i) es hes⟩

/-- Peeling one derivative: the first scaled partials of an order-`R+1` tame family are order-`R` tame. -/
theorem TameUpTo.dirs (h : TameUpTo m (R + 1) F) :
    TameUpTo m R (fun n (p : ι n × Idx M n) => dir p.2 (F n p.1)) := fun q =>
  let ⟨B, hB⟩ := h q
  ⟨B, fun n ν hν p es hes => hB n ν hν p.1 (p.2 :: es) (by simpa using hes)⟩

theorem TameUpTo.succ_of (h₀ : TameUpTo m 0 F)
    (h₁ : TameUpTo m R (fun n (p : ι n × Idx M n) => dir p.2 (F n p.1))) : TameUpTo m (R + 1) F := by
  intro q
  obtain ⟨B₀, hB₀⟩ := h₀ q
  obtain ⟨B₁, hB₁⟩ := h₁ q
  refine ⟨max B₀ B₁, fun n ν hν i es hes => ?_⟩
  cases es with
  | nil => exact (hB₀ n ν hν i [] le_rfl).mono (le_max_left _ _)
  | cons κ es => exact (hB₁ n ν hν (i, κ) es (by simpa using hes)).mono (le_max_right _ _)

theorem TameUpTo.union_fin {L : ℕ} {F : Fin L → (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ}
    (h : ∀ l, TameUpTo m R (F l)) : TameUpTo m R (fun n (p : ι n × Fin L) => F p.2 n p.1) := by
  intro q
  choose B hB using fun l => h l q
  refine ⟨∑ l, |B l|, fun n ν hν p es hes => (hB p.2 n ν hν p.1 es hes).mono ?_⟩
  exact (le_abs_self _).trans
    (Finset.single_le_sum (f := fun l => |B l|) (fun _ _ => abs_nonneg _) (Finset.mem_univ p.2))

theorem TameUpTo.sum_elim {G : (n : ℕ) → ι' n → (Idx M n → ℝ) → ℝ} (hF : TameUpTo m R F)
    (hG : TameUpTo m R G) : TameUpTo m R (fun n (i : ι n ⊕ ι' n) => Sum.elim (F n) (G n) i) := by
  intro q
  obtain ⟨B₁, hB₁⟩ := hF q
  obtain ⟨B₂, hB₂⟩ := hG q
  refine ⟨max B₁ B₂, fun n ν hν i es hes => ?_⟩
  rcases i with i | i
  · exact (hB₁ n ν hν i es hes).mono (le_max_left _ _)
  · exact (hB₂ n ν hν i es hes).mono (le_max_right _ _)

theorem TameUpTo.const_mul {C : ℝ} (c : (n : ℕ) → ι n → ℝ) (hc : ∀ n i, |c n i| ≤ C)
    (hs : ∀ n i, ContDiff ℝ ∞ (F n i)) (h : TameUpTo m R F) :
    TameUpTo m R (fun n i W => c n i * F n i W) := by
  intro q
  obtain ⟨B, hB⟩ := h q
  refine ⟨C ^ q * B, fun n ν hν i es hes => ?_⟩
  have e : spd es (fun W => c n i * F n i W) = fun W => c n i * spd es (F n i) W := spd_const_mul _ (hs n i) es
  beta_reduce
  rw [e]
  exact MomLe.const_mul (hc n i) ((hs n i).spd es).continuous (hB n ν hν i es hes)

theorem TameUpTo.sum_univ {κ : Type} [Fintype κ] {F : κ → (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ}
    (hs : ∀ l n i, ContDiff ℝ ∞ (F l n i)) (h : ∀ l, TameUpTo m R (F l)) :
    TameUpTo m R (fun n i W => ∑ l, F l n i W) := by
  intro q
  choose B hB using fun l => h l q
  refine ⟨((Fintype.card κ : ℝ) + 1) ^ q * (1 + ∑ l, B l), fun n ν hν i es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  have e : spd es (fun W => ∑ l, F l n i W) = fun W => ∑ l, spd es (F l n i) W :=
    spd_sum Finset.univ (fun l _ => hs l n i) es
  beta_reduce
  rw [e]
  exact MomLe.sum (fun l => ((hs l n i).spd es).continuous) fun l => hB l n ν hν i es hes

theorem TameUpTo.add (hF : ∀ n i, ContDiff ℝ ∞ (F n i)) (hG : ∀ n i, ContDiff ℝ ∞ (G n i))
    (h₁ : TameUpTo m R F) (h₂ : TameUpTo m R G) : TameUpTo m R (fun n i W => F n i W + G n i W) := by
  have h := TameUpTo.sum_univ (κ := Bool) (F := fun b n i => if b then F n i else G n i)
    (fun b n i => by cases b <;> simp [hF, hG]) fun b => by cases b <;> simpa using ‹_›
  simpa [Fintype.sum_bool] using h

/-! ### Products -/

private theorem TameUpTo.mul_zero (hF : ∀ n i, ContDiff ℝ ∞ (F n i)) (hG : ∀ n i, ContDiff ℝ ∞ (G n i))
    (h₁ : TameUpTo m 0 F) (h₂ : TameUpTo m 0 G) : TameUpTo m 0 (fun n i W => F n i W * G n i W) := by
  intro q
  obtain ⟨B₁, hB₁⟩ := h₁ (2 * q)
  obtain ⟨B₂, hB₂⟩ := h₂ (2 * q)
  refine ⟨(B₁ + B₂) / 2, fun n ν hν i es hes => ?_⟩
  obtain rfl : es = [] := List.length_eq_zero_iff.1 (Nat.le_zero.1 hes)
  exact MomLe.mul (hF n i).continuous (hG n i).continuous (hB₁ n ν hν i [] hes) (hB₂ n ν hν i [] hes)

theorem TameUpTo.mul : ∀ (R : ℕ) {ι : ℕ → Type} {F G : (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ},
    (∀ n i, ContDiff ℝ ∞ (F n i)) → (∀ n i, ContDiff ℝ ∞ (G n i)) → TameUpTo m R F →
      TameUpTo m R G →
      TameUpTo m R (fun n i W => F n i W * G n i W) := by
  intro R
  induction R with
  | zero => exact fun hF hG h₁ h₂ => TameUpTo.mul_zero hF hG h₁ h₂
  | succ R ih =>
    intro ι F G hF hG h₁ h₂
    refine TameUpTo.succ_of (TameUpTo.mul_zero hF hG (h₁.mono (Nat.zero_le _)) (h₂.mono (Nat.zero_le _))) ?_
    have e : (fun n (p : ι n × Idx M n) => dir p.2 (fun W => F n p.1 W * G n p.1 W))
        = fun n p W => dir p.2 (F n p.1) W * G n p.1 W + F n p.1 W * dir p.2 (G n p.1) W := by
      funext n p
      exact dir_mul (hF n p.1) (hG n p.1) p.2
    rw [e]
    exact TameUpTo.add (fun n p => ((hF n p.1).dir p.2).mul (hG n p.1))
      (fun n p => (hF n p.1).mul ((hG n p.1).dir p.2))
      (ih (ι := fun n => ι n × Idx M n) (fun n p => (hF n p.1).dir p.2) (fun n p => hG n p.1) h₁.dirs
        ((h₂.mono R.le_succ).reindex fun n (p : ι n × Idx M n) => p.1))
      (ih (ι := fun n => ι n × Idx M n) (fun n p => hF n p.1) (fun n p => (hG n p.1).dir p.2)
        ((h₁.mono R.le_succ).reindex fun n (p : ι n × Idx M n) => p.1) h₂.dirs)

/-! ### Composition with `PolySmooth` functions -/

section Compose

variable {j : ℕ} {u : (n : ℕ) → ι n → Fin j → (Idx M n → ℝ) → ℝ}

private theorem TameUpTo.comp_zero (hu : ∀ n i a, ContDiff ℝ ∞ (u n i a))
    (h : TameUpTo m 0 (fun n (p : ι n × Fin j) => u n p.1 p.2)) {f : (Fin j → ℝ) → ℝ} (hf : PolySmooth f) :
    TameUpTo m 0 (fun n i W => f fun a => u n i a W) := by
  intro q
  obtain ⟨N, K₁, K₂, -, hmom⟩ := hf.momLe_comp q
  obtain ⟨B, hB⟩ := h N
  refine ⟨K₁ + K₂ * B, fun n ν hν i es hes => ?_⟩
  obtain rfl : es = [] := List.length_eq_zero_iff.1 (Nat.le_zero.1 hes)
  have := isProbabilityMeasure_prodLaw hν
  exact hmom (prodLaw ν) (fun a => u n i a) (fun a => (hu n i a).continuous) B
    fun a => hB n ν hν (i, a) [] hes

theorem TameUpTo.comp (hu : Tame m (fun n (p : ι n × Fin j) => u n p.1 p.2)) :
    ∀ (R : ℕ) {f : (Fin j → ℝ) → ℝ}, PolySmooth f → TameUpTo m R (fun n i W => f fun a => u n i a W) := by
  have hs : ∀ n i a, ContDiff ℝ ∞ (u n i a) := fun n i a => hu.1 n (i, a)
  intro R
  induction R with
  | zero => exact fun hf => TameUpTo.comp_zero hs (hu.2 0) hf
  | succ R ih =>
    intro f hf
    refine TameUpTo.succ_of (TameUpTo.comp_zero hs (hu.2 0) hf) ?_
    have e : (fun n (p : ι n × Idx M n) => dir p.2 (fun W => f fun a => u n p.1 a W))
        = fun n p W => ∑ a, pdv f a (fun b => u n p.1 b W) * dir p.2 (u n p.1 a) W := by
      funext n p
      exact dir_comp hf.1 (hs n p.1) p.2
    have hpd : ∀ a n (p : ι n × Idx M n), ContDiff ℝ ∞ fun W => pdv f a fun b => u n p.1 b W :=
      fun a n p => (hf.pdv a).1.comp (contDiff_pi.2 (hs n p.1))
    rw [e]
    refine TameUpTo.sum_univ
      (F := fun a n (p : ι n × Idx M n) W => pdv f a (fun b => u n p.1 b W) * dir p.2 (u n p.1 a) W)
      (fun a n p => (hpd a n p).mul ((hs n p.1 a).dir p.2)) fun a => ?_
    exact TameUpTo.mul (ι := fun n => ι n × Idx M n) R (hpd a) (fun n p => (hs n p.1 a).dir p.2)
      ((ih (hf.pdv a)).reindex fun n (p : ι n × Idx M n) => p.1)
      ((hu.2 (R + 1)).dirs.reindex fun n (p : ι n × Idx M n) => ((p.1, a), p.2))

end Compose

/-! ### The `Tame` closure lemmas -/

theorem Tame.reindex (g : ∀ n, ι' n → ι n) (h : Tame m F) : Tame m (fun n i => F n (g n i)) :=
  ⟨fun n i => h.1 n (g n i), fun R => (h.2 R).reindex g⟩

theorem Tame.union_fin (L : ℕ) {F : Fin L → (n : ℕ) → ι n → (Idx M n → ℝ) → ℝ}
    (h : ∀ l, Tame m (F l)) :
    Tame m (fun n (p : ι n × Fin L) => F p.2 n p.1) :=
  ⟨fun n p => (h p.2).1 n p.1, fun R => TameUpTo.union_fin fun l => (h l).2 R⟩

theorem Tame.sum_elim {G : (n : ℕ) → ι' n → (Idx M n → ℝ) → ℝ} (hF : Tame m F) (hG : Tame m G) :
    Tame m (fun n (i : ι n ⊕ ι' n) => Sum.elim (F n) (G n) i) :=
  ⟨fun n i => by
    rcases i with i | i
    exacts [hF.1 n i, hG.1 n i], fun R => (hF.2 R).sum_elim (hG.2 R)⟩

private theorem dir_const (c : ℝ) (κ : Idx M n) : dir κ (fun _ => c) = fun _ => 0 := by
  funext W
  simp [dir]

private theorem spd_const_zero (es : List (Idx M n)) : spd es (fun _ => (0 : ℝ)) = fun _ => 0 := by
  induction es with
  | nil => rfl
  | cons κ es ih => exact (congrArg (spd es) (dir_const 0 κ)).trans ih

private theorem spd_const_cons (c : ℝ) (κ : Idx M n) (es : List (Idx M n)) :
    spd (κ :: es) (fun _ => c) = fun _ => 0 :=
  (congrArg (spd es) (dir_const c κ)).trans (spd_const_zero es)

theorem Tame.const (c : ℝ) : Tame m (fun (n : ℕ) (_ : ι n) (_ : Idx M n → ℝ) => c) := by
  refine ⟨fun n i => contDiff_const, fun R q => ⟨|c| ^ q, fun n ν hν i es _ => ?_⟩⟩
  have := isProbabilityMeasure_prodLaw hν
  refine MomLe.of_le (((contDiff_const : ContDiff ℝ ∞ fun _ : Idx M n → ℝ => c).spd es).continuous)
    (integrable_const (|c| ^ q)) (fun W => ?_) (by simp)
  cases es with
  | nil => exact le_rfl
  | cons κ es =>
    rw [spd_const_cons]
    exact pow_le_pow_left₀ (abs_nonneg _) (by simp) q

theorem Tame.const_mul {C : ℝ} (c : (n : ℕ) → ι n → ℝ) (hc : ∀ n i, |c n i| ≤ C) (h : Tame m F) :
    Tame m (fun n i W => c n i * F n i W) :=
  ⟨fun n i => contDiff_const.mul (h.1 n i), fun R => TameUpTo.const_mul c hc h.1 (h.2 R)⟩

theorem Tame.add (hF : Tame m F) (hG : Tame m G) : Tame m (fun n i W => F n i W + G n i W) :=
  ⟨fun n i => (hF.1 n i).add (hG.1 n i), fun R => TameUpTo.add hF.1 hG.1 (hF.2 R) (hG.2 R)⟩

theorem Tame.sum_fin (L : ℕ) (hF : Tame m F) :
    Tame m (fun n (g : Fin L → ι n) W => ∑ l, F n (g l) W) :=
  ⟨fun n g => ContDiff.sum fun l _ => hF.1 n (g l), fun R => by
    let G : Fin L → (n : ℕ) → (Fin L → ι n) → (Idx M n → ℝ) → ℝ := fun l n g => F n (g l)
    exact TameUpTo.sum_univ (F := G) (fun l n g => hF.1 n (g l))
      fun l => (hF.2 R).reindex fun n (g : Fin L → ι n) => g l⟩

theorem Tame.mul (hF : Tame m F) (hG : Tame m G) : Tame m (fun n i W => F n i W * G n i W) :=
  ⟨fun n i => (hF.1 n i).mul (hG.1 n i), fun R => TameUpTo.mul R hF.1 hG.1 (hF.2 R) (hG.2 R)⟩

theorem Tame.prod_fin (L : ℕ) (hF : Tame m F) :
    Tame m (fun n (g : Fin L → ι n) W => ∏ l, F n (g l) W) := by
  induction L with
  | zero =>
    have e : (fun n (g : Fin 0 → ι n) (W : Idx M n → ℝ) => ∏ l, F n (g l) W) = fun _ _ _ => 1 := by
      funext n g W
      simp
    rw [e]
    exact Tame.const 1
  | succ L ih =>
    have e : (fun n (g : Fin (L + 1) → ι n) (W : Idx M n → ℝ) => ∏ l, F n (g l) W)
        = fun n g W => F n (g 0) W * ∏ l : Fin L, F n (g l.succ) W := by
      funext n g W
      exact Fin.prod_univ_succ _
    rw [e]
    exact (hF.reindex fun n (g : Fin (L + 1) → ι n) => g 0).mul
      (ih.reindex fun n (g : Fin (L + 1) → ι n) => g ∘ Fin.succ)

theorem Tame.shift (r : ℕ) (hF : Tame m F) :
    Tame m (fun n (p : ι n × {es : List (Idx M n) // es.length ≤ r}) => spd p.2.1 (F n p.1)) := by
  refine ⟨fun n p => (hF.1 n p.1).spd p.2.1, fun R q => ?_⟩
  obtain ⟨B, hB⟩ := hF.2 (r + R) q
  refine ⟨B, fun n ν hν p es hes => ?_⟩
  have := hB n ν hν p.1 (p.2.1 ++ es) (by simpa using add_le_add p.2.2 hes)
  rwa [spd_append] at this

theorem Tame.comp {j : ℕ} {u : (n : ℕ) → ι n → Fin j → (Idx M n → ℝ) → ℝ}
    (hu : Tame m (fun n (p : ι n × Fin j) => u n p.1 p.2)) {f : (Fin j → ℝ) → ℝ} (hf : PolySmooth f) :
    Tame m (fun n i W => f fun a => u n i a W) :=
  ⟨fun n i => hf.1.comp (contDiff_pi.2 fun a => hu.1 n (i, a)), fun R => TameUpTo.comp hu R hf⟩

end TensorEngine.Programs.Univ
