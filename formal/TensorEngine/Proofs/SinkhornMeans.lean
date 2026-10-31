/- Weighted log-exponential means `s log Σ_k ω_k exp (s a_k)` (s = ±1) and the oscillation contraction they give
   with a weight floor: the engine of `Proofs/SinkhornColumnSum.lean`, where every executed Sinkhorn increment and
   its sensitivity is such a mean of the previous ones. -/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.Option

open Finset

namespace TensorEngine

namespace SinkhornMeans

variable {ι : Type*} [Fintype ι]

/-- Probability weights. -/
def IsProb (ω : ι → ℝ) : Prop := (∀ k, 0 ≤ ω k) ∧ ∑ k, ω k = 1

/-- `log Σ_k ω_k exp a_k`. -/
noncomputable def lse (ω a : ι → ℝ) : ℝ := Real.log (∑ k, ω k * Real.exp (a k))

/-- The mean `s lse ω (s a)`: arithmetic in `exp` for `s = 1`, harmonic for `s = -1`. -/
noncomputable def mean (s : ℝ) (ω a : ι → ℝ) : ℝ := s * lse ω (fun k => s * a k)

/-- `u` is pulled from both ends of `[lo, hi]` toward `c` with weight `γ`. -/
def Squeezed (γ lo hi c u : ℝ) : Prop :=
  Real.exp u ≤ (1 - γ) * Real.exp hi + γ * Real.exp c ∧
    Real.exp (-u) ≤ (1 - γ) * Real.exp (-lo) + γ * Real.exp (-c)

/-- A bulk of `n` values and one self value, as a function on `Option (Fin n)`. -/
def opt {n : ℕ} (a₀ : ℝ) (a : Fin n → ℝ) : Option (Fin n) → ℝ := fun o => o.elim a₀ a

@[simp] lemma opt_none {n : ℕ} (a₀ : ℝ) (a : Fin n → ℝ) : opt a₀ a none = a₀ := rfl

@[simp] lemma opt_some {n : ℕ} (a₀ : ℝ) (a : Fin n → ℝ) (k : Fin n) : opt a₀ a (some k) = a k := rfl

lemma sum_opt {n : ℕ} (f : Option (Fin n) → ℝ) : ∑ o, f o = f none + ∑ k, f (some k) :=
  Fintype.sum_option f

lemma IsProb.le_one {ω : ι → ℝ} (h : IsProb ω) (k : ι) : ω k ≤ 1 := by
  rw [← h.2]
  exact Finset.single_le_sum (fun l _ => h.1 l) (Finset.mem_univ k)

lemma IsProb.exists_pos {ω : ι → ℝ} (h : IsProb ω) : ∃ k, 0 < ω k := by
  by_contra hneg
  push Not at hneg
  have := Finset.sum_nonpos (s := Finset.univ) (fun k _ => hneg k)
  linarith [h.2]

lemma IsProb.sum_exp_pos {ω : ι → ℝ} (h : IsProb ω) (a : ι → ℝ) : 0 < ∑ k, ω k * Real.exp (a k) := by
  obtain ⟨k, hk⟩ := h.exists_pos
  exact Finset.sum_pos' (fun l _ => mul_nonneg (h.1 l) (Real.exp_pos _).le)
    ⟨k, Finset.mem_univ k, mul_pos hk (Real.exp_pos _)⟩

lemma exp_lse {ω : ι → ℝ} (h : IsProb ω) (a : ι → ℝ) : Real.exp (lse ω a) = ∑ k, ω k * Real.exp (a k) :=
  Real.exp_log (h.sum_exp_pos a)

/-- `Σ ω f ≤ B` for `f ≤ B`, lowered by `η γ (B - C)` where a weight `≥ η` has `f ≤ (1 - γ) B + γ C`. -/
lemma weighted_le {ω f : ι → ℝ} (h : IsProb ω) (s : Finset ι) {η γ B C : ℝ} (hη : η ≤ ∑ k ∈ s, ω k)
    (hγ : 0 ≤ γ) (hCB : C ≤ B) (hf : ∀ k, f k ≤ B) (hs : ∀ k ∈ s, f k ≤ (1 - γ) * B + γ * C) :
    ∑ k, ω k * f k ≤ (1 - η * γ) * B + η * γ * C := by
  classical
  rw [← Finset.sum_add_sum_compl s]
  have h1 : ∑ k ∈ s, ω k * f k ≤ ∑ k ∈ s, ω k * ((1 - γ) * B + γ * C) :=
    Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (hs k hk) (h.1 k)
  have h2 : ∑ k ∈ sᶜ, ω k * f k ≤ ∑ k ∈ sᶜ, ω k * B :=
    Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hf k) (h.1 k)
  have htot : ∑ k ∈ s, ω k + ∑ k ∈ sᶜ, ω k = 1 := by rw [Finset.sum_add_sum_compl s, h.2]
  rw [← Finset.sum_mul] at h1 h2
  rw [show ∑ i ∈ sᶜ, ω i = 1 - ∑ i ∈ s, ω i by linarith] at h2
  nlinarith [mul_le_mul_of_nonneg_right hη (mul_nonneg hγ (sub_nonneg.mpr hCB))]

/-- `(Σ ω e^a)(Σ ω e^{-a}) ≥ 1`, from `e^x ≥ 1 + x` on the double sum. -/
lemma one_le_sum_exp_mul {ω : ι → ℝ} (h : IsProb ω) (a : ι → ℝ) :
    1 ≤ (∑ k, ω k * Real.exp (a k)) * ∑ k, ω k * Real.exp (-a k) := by
  rw [Finset.sum_mul_sum]
  have e1 : ∑ k, ∑ l, ω k * ω l * a k = ∑ k, ω k * a k := by
    simp_rw [show ∀ k l, ω k * ω l * a k = ω k * a k * ω l from fun k l => by ring, ← Finset.mul_sum, h.2,
      mul_one]
  have e2 : ∑ k, ∑ l, ω k * ω l * a l = ∑ l, ω l * a l := by
    simp_rw [mul_assoc, ← Finset.mul_sum, ← Finset.sum_mul, h.2, one_mul]
  have hanti : ∑ k, ∑ l, ω k * ω l * (a k - a l) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, e1, e2, sub_self]
  have hone : ∑ k, ∑ l, ω k * ω l = 1 := by
    rw [← Finset.sum_mul_sum, h.2, one_mul]
  calc (1 : ℝ) = ∑ k, ∑ l, ω k * ω l * (1 + (a k - a l)) := by
        simp only [mul_add, mul_one, Finset.sum_add_distrib, hanti, hone, add_zero]
    _ ≤ ∑ k, ∑ l, ω k * Real.exp (a k) * (ω l * Real.exp (-a l)) :=
        Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun l _ => by
          have he : Real.exp (a k) * Real.exp (-a l) = Real.exp (a k - a l) := by
            rw [← Real.exp_add, sub_eq_add_neg]
          have h1 := Real.add_one_le_exp (a k - a l)
          have hω := mul_nonneg (h.1 k) (h.1 l)
          calc ω k * ω l * (1 + (a k - a l)) ≤ ω k * ω l * Real.exp (a k - a l) :=
                mul_le_mul_of_nonneg_left (by linarith) hω
            _ = _ := by rw [← he]; ring

lemma exp_neg_lse_le {ω : ι → ℝ} (h : IsProb ω) (a : ι → ℝ) :
    Real.exp (-lse ω a) ≤ ∑ k, ω k * Real.exp (-a k) := by
  rw [Real.exp_neg, exp_lse h, inv_le_iff_one_le_mul₀' (h.sum_exp_pos a)]
  exact one_le_sum_exp_mul h a

lemma lse_mem {ω : ι → ℝ} (h : IsProb ω) {a : ι → ℝ} {lo hi : ℝ} (ha : ∀ k, lo ≤ a k ∧ a k ≤ hi) :
    lo ≤ lse ω a ∧ lse ω a ≤ hi := by
  have hS := h.sum_exp_pos a
  have hlo : Real.exp lo ≤ ∑ k, ω k * Real.exp (a k) := by
    calc Real.exp lo = ∑ k, ω k * Real.exp lo := by rw [← Finset.sum_mul, h.2, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (ha k).1) (h.1 k)
  have hhi : ∑ k, ω k * Real.exp (a k) ≤ Real.exp hi := by
    calc ∑ k, ω k * Real.exp (a k) ≤ ∑ k, ω k * Real.exp hi := Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (ha k).2) (h.1 k)
      _ = Real.exp hi := by rw [← Finset.sum_mul, h.2, one_mul]
  exact ⟨(Real.le_log_iff_exp_le hS).mpr hlo, (Real.log_le_iff_le_exp hS).mpr hhi⟩

/-- A weight `≥ η` on squeezed values squeezes the mean with weight `η γ`. -/
lemma lse_squeezed {ω : ι → ℝ} (h : IsProb ω) {a : ι → ℝ} {lo hi c γ η : ℝ} (s : Finset ι)
    (ha : ∀ k, lo ≤ a k ∧ a k ≤ hi) (hc : lo ≤ c ∧ c ≤ hi) (hγ : 0 ≤ γ) (hη : η ≤ ∑ k ∈ s, ω k)
    (hs : ∀ k ∈ s, Squeezed γ lo hi c (a k)) : Squeezed (η * γ) lo hi c (lse ω a) := by
  constructor
  · rw [exp_lse h]
    exact weighted_le h s hη hγ (Real.exp_le_exp.mpr hc.2)
      (fun k => Real.exp_le_exp.mpr (ha k).2) fun k hk => (hs k hk).1
  · exact (exp_neg_lse_le h a).trans (weighted_le h s hη hγ (Real.exp_le_exp.mpr (neg_le_neg hc.1))
      (fun k => Real.exp_le_exp.mpr (neg_le_neg (ha k).1)) fun k hk => (hs k hk).2)

lemma squeezed_neg {γ lo hi c u : ℝ} : Squeezed γ lo hi c u ↔ Squeezed γ (-hi) (-lo) (-c) (-u) := by
  simp only [Squeezed, neg_neg]
  exact and_comm

lemma squeezed_self (lo hi c : ℝ) : Squeezed 1 lo hi c c := by
  simp [Squeezed]

lemma squeezed_mono {γ γ' lo hi c u : ℝ} (h : Squeezed γ lo hi c u) (hγ' : γ' ≤ γ)
    (hc : lo ≤ c ∧ c ≤ hi) : Squeezed γ' lo hi c u := by
  have h1 := Real.exp_le_exp.mpr hc.2
  have h2 := Real.exp_le_exp.mpr (neg_le_neg hc.1)
  exact ⟨h.1.trans (by nlinarith), h.2.trans (by nlinarith)⟩

lemma mean_one (ω a : ι → ℝ) : mean 1 ω a = lse ω a := by simp [mean]

lemma mean_neg_one (ω a : ι → ℝ) : mean (-1) ω a = -lse ω (fun k => -a k) := by simp [mean]

lemma mean_mem {s : ℝ} (hs : s = 1 ∨ s = -1) {ω : ι → ℝ} (h : IsProb ω) {a : ι → ℝ} {lo hi : ℝ}
    (ha : ∀ k, lo ≤ a k ∧ a k ≤ hi) : lo ≤ mean s ω a ∧ mean s ω a ≤ hi := by
  rcases hs with rfl | rfl
  · rw [mean_one]
    exact lse_mem h ha
  · rw [mean_neg_one]
    have := lse_mem h (a := fun k => -a k) (lo := -hi) (hi := -lo)
      fun k => ⟨neg_le_neg (ha k).2, neg_le_neg (ha k).1⟩
    constructor <;> linarith [this.1, this.2]

lemma mean_squeezed {s : ℝ} (hs : s = 1 ∨ s = -1) {ω : ι → ℝ} (h : IsProb ω) {a : ι → ℝ}
    {lo hi c γ η : ℝ} (t : Finset ι) (ha : ∀ k, lo ≤ a k ∧ a k ≤ hi) (hc : lo ≤ c ∧ c ≤ hi) (hγ : 0 ≤ γ)
    (hη : η ≤ ∑ k ∈ t, ω k) (ht : ∀ k ∈ t, Squeezed γ lo hi c (a k)) :
    Squeezed (η * γ) lo hi c (mean s ω a) := by
  rcases hs with rfl | rfl
  · rw [mean_one]
    exact lse_squeezed h t ha hc hγ hη ht
  · rw [mean_neg_one, squeezed_neg, neg_neg]
    exact lse_squeezed h t (fun k => ⟨neg_le_neg (ha k).2, neg_le_neg (ha k).1⟩)
      ⟨neg_le_neg hc.2, neg_le_neg hc.1⟩ hγ hη fun k hk => squeezed_neg.mp (ht k hk)

/-- A mean moves by at most the largest change of its values. -/
lemma mean_lipschitz {s : ℝ} (hs : s = 1 ∨ s = -1) {ω : ι → ℝ} (h : IsProb ω) {a b : ι → ℝ} {δ : ℝ}
    (hab : ∀ k, |a k - b k| ≤ δ) : |mean s ω a - mean s ω b| ≤ δ := by
  have key : ∀ a b : ι → ℝ, (∀ k, a k ≤ b k + δ) → lse ω a ≤ lse ω b + δ := by
    intro a b hle
    rw [lse, lse, ← Real.log_exp δ, ← Real.log_mul (h.sum_exp_pos b).ne' (Real.exp_pos δ).ne']
    refine Real.log_le_log (h.sum_exp_pos a) ?_
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun k _ => by
      rw [mul_assoc, ← Real.exp_add]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hle k)) (h.1 k)
  have hle : ∀ k, a k ≤ b k + δ ∧ b k ≤ a k + δ := fun k => by
    constructor <;> linarith [(abs_le.mp (hab k)).1, (abs_le.mp (hab k)).2]
  rcases hs with rfl | rfl
  · rw [mean_one, mean_one, abs_le]
    constructor <;> linarith [key a b (fun k => (hle k).1), key b a (fun k => (hle k).2)]
  · rw [mean_neg_one, mean_neg_one, abs_le]
    have h1 := key (fun k => -a k) (fun k => -b k) (fun k => by linarith [(hle k).2])
    have h2 := key (fun k => -b k) (fun k => -a k) (fun k => by linarith [(hle k).1])
    constructor <;> linarith

/-- The weights of a mean tilted at `a`. -/
noncomputable def tilt (s : ℝ) (ω a : ι → ℝ) : ι → ℝ :=
  fun k => ω k * Real.exp (s * a k) / ∑ l, ω l * Real.exp (s * a l)

lemma tilt_isProb {ω : ι → ℝ} (h : IsProb ω) (s : ℝ) (a : ι → ℝ) : IsProb (tilt s ω a) := by
  have hS := h.sum_exp_pos (fun k => s * a k)
  refine ⟨fun k => div_nonneg (mul_nonneg (h.1 k) (Real.exp_pos _).le) hS.le, ?_⟩
  simp only [tilt]
  rw [← Finset.sum_div, div_self hS.ne']

/-- Tilted weights keep the original ones up to `exp (-2 Θ)` when the tilt point lies in `[-Θ, Θ]`. -/
lemma tilt_ge {ω : ι → ℝ} (h : IsProb ω) {s : ℝ} (hs : s = 1 ∨ s = -1) {a : ι → ℝ} {Θ : ℝ}
    (ha : ∀ k, |a k| ≤ Θ) (k : ι) : ω k * Real.exp (-(2 * Θ)) ≤ tilt s ω a k := by
  have hsa : ∀ l, -Θ ≤ s * a l ∧ s * a l ≤ Θ := fun l => by
    rcases hs with rfl | rfl <;> constructor <;> linarith [(abs_le.mp (ha l)).1, (abs_le.mp (ha l)).2]
  have hS := h.sum_exp_pos (fun l => s * a l)
  have hSle : ∑ l, ω l * Real.exp (s * a l) ≤ Real.exp Θ := by
    rw [← exp_lse h]
    exact Real.exp_le_exp.mpr (lse_mem h (a := fun l => s * a l) hsa).2
  rw [tilt, le_div_iff₀ hS]
  have he : Real.exp (-(2 * Θ)) * Real.exp Θ = Real.exp (-Θ) := by rw [← Real.exp_add]; ring_nf
  calc ω k * Real.exp (-(2 * Θ)) * ∑ l, ω l * Real.exp (s * a l)
      ≤ ω k * Real.exp (-(2 * Θ)) * Real.exp Θ :=
        mul_le_mul_of_nonneg_left hSle (mul_nonneg (h.1 k) (Real.exp_pos _).le)
    _ = ω k * Real.exp (-Θ) := by rw [mul_assoc, he]
    _ ≤ ω k * Real.exp (s * a k) :=
        mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hsa k).1) (h.1 k)

/-- The change of a mean is the tilted mean of the change. -/
lemma mean_sub {s : ℝ} (hs : s = 1 ∨ s = -1) {ω : ι → ℝ} (h : IsProb ω) (a a' : ι → ℝ) :
    mean s ω a' - mean s ω a = mean s (tilt s ω a) (fun k => a' k - a k) := by
  have hss : s * s = 1 := by rcases hs with rfl | rfl <;> norm_num
  have hS := h.sum_exp_pos (fun k => s * a k)
  have hS' := h.sum_exp_pos (fun k => s * a' k)
  simp only [mean, lse, tilt]
  rw [← mul_sub, ← Real.log_div hS'.ne' hS.ne']
  congr 2
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [div_mul_eq_mul_div, mul_assoc, ← Real.exp_add]
  congr 3
  ring

/-- `|log x - log y| ≤ |x - y| / m` for `x, y ≥ m > 0`. -/
lemma abs_log_sub_le {x y m : ℝ} (hm : 0 < m) (hx : m ≤ x) (hy : m ≤ y) :
    |Real.log x - Real.log y| ≤ |x - y| / m := by
  have hx0 : 0 < x := hm.trans_le hx
  have hy0 : 0 < y := hm.trans_le hy
  have h1 : Real.log x - Real.log y ≤ (x - y) / y := by
    rw [← Real.log_div hx0.ne' hy0.ne']
    have := Real.log_le_sub_one_of_pos (div_pos hx0 hy0)
    rw [sub_div, div_self hy0.ne']
    exact this
  have h2 : Real.log y - Real.log x ≤ (y - x) / x := by
    rw [← Real.log_div hy0.ne' hx0.ne']
    have := Real.log_le_sub_one_of_pos (div_pos hy0 hx0)
    rw [sub_div, div_self hx0.ne']
    exact this
  have h3 : (x - y) / y ≤ |x - y| / m :=
    (div_le_div_of_nonneg_right (le_abs_self _) hy0.le).trans
      (div_le_div_of_nonneg_left (abs_nonneg _) hm hy)
  have h4 : (y - x) / x ≤ |x - y| / m :=
    (div_le_div_of_nonneg_right (by rw [abs_sub_comm]; exact le_abs_self _) hx0.le).trans
      (div_le_div_of_nonneg_left (abs_nonneg _) hm hx)
  rw [abs_le]
  constructor <;> linarith

/-- Changing the weights by `τ` in total variation moves a mean of values near zero by at most
    `exp Θ τ μ`, with `|exp (± a) - 1| ≤ μ` and `|a| ≤ Θ`. -/
lemma mean_weights {s : ℝ} (hs : s = 1 ∨ s = -1) {ω ω' : ι → ℝ} (h : IsProb ω) (h' : IsProb ω')
    {a : ι → ℝ} {Θ τ μ : ℝ} (ha : ∀ k, |a k| ≤ Θ) (hτ : ∑ k, |ω' k - ω k| ≤ τ)
    (hμ : ∀ k, |Real.exp (s * a k) - 1| ≤ μ) :
    |mean s ω' a - mean s ω a| ≤ Real.exp Θ * (τ * μ) := by
  have hsa : ∀ k, -Θ ≤ s * a k ∧ s * a k ≤ Θ := fun k => by
    rcases hs with rfl | rfl <;> constructor <;> linarith [(abs_le.mp (ha k)).1, (abs_le.mp (ha k)).2]
  have hlo : ∀ w : ι → ℝ, IsProb w → Real.exp (-Θ) ≤ ∑ k, w k * Real.exp (s * a k) := fun w hw =>
    (Real.exp_le_exp.mpr (lse_mem hw (a := fun k => s * a k) hsa).1).trans_eq (exp_lse hw _)
  have hdiff : |∑ k, ω' k * Real.exp (s * a k) - ∑ k, ω k * Real.exp (s * a k)| ≤ τ * μ := by
    have heq : ∑ k, ω' k * Real.exp (s * a k) - ∑ k, ω k * Real.exp (s * a k) =
        ∑ k, (ω' k - ω k) * (Real.exp (s * a k) - 1) := by
      simp only [sub_mul, mul_sub, mul_one, Finset.sum_sub_distrib, h.2, h'.2]
      ring
    have hμ0 : 0 ≤ μ := (abs_nonneg _).trans (hμ h.exists_pos.choose)
    rw [heq]
    calc |∑ k, (ω' k - ω k) * (Real.exp (s * a k) - 1)| ≤ ∑ k, |ω' k - ω k| * μ :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => by
            rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hμ k) (abs_nonneg _))
      _ ≤ τ * μ := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right hτ hμ0
  have hlog := abs_log_sub_le (Real.exp_pos (-Θ)) (hlo ω' h') (hlo ω h)
  have hss : |s| = 1 := by rcases hs with rfl | rfl <;> norm_num
  simp only [mean, lse]
  rw [← mul_sub, abs_mul, hss, one_mul]
  refine hlog.trans ?_
  rw [div_eq_mul_inv, ← Real.exp_neg, neg_neg, mul_comm]
  exact mul_le_mul_of_nonneg_left hdiff (Real.exp_pos _).le

/-- Total variation of two probability vectors on a bulk plus one self weight, from a relative bulk bound. -/
lemma tv_opt {n : ℕ} {ω ω' : Option (Fin n) → ℝ} (h : IsProb ω) (h' : IsProb ω') {d : ℝ} (hd0 : 0 ≤ d)
    (hd : ∀ k, |ω' (some k) - ω (some k)| ≤ d * ω (some k)) : ∑ o, |ω' o - ω o| ≤ 2 * d := by
  have hsum : ∀ w : Option (Fin n) → ℝ, IsProb w → w none = 1 - ∑ k, w (some k) := fun w hw => by
    have := hw.2
    rw [sum_opt] at this
    linarith
  have hle : ∑ k, ω (some k) ≤ 1 := by linarith [hsum ω h, h.1 none]
  have hbulk : ∑ k, |ω' (some k) - ω (some k)| ≤ d :=
    (Finset.sum_le_sum fun k _ => hd k).trans (by rw [← Finset.mul_sum]; exact mul_le_of_le_one_right hd0 hle)
  have hnone : |ω' none - ω none| ≤ ∑ k, |ω' (some k) - ω (some k)| := by
    rw [hsum ω' h', hsum ω h, show ∀ x y : ℝ, (1 - x) - (1 - y) = -(x - y) from fun x y => by ring, abs_neg,
      ← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _
  rw [sum_opt]
  linarith

/-- Two values squeezed toward one `c` differ by at most `log (γ + (1 - γ) exp (hi - lo))`. -/
lemma squeezed_pair {γ lo hi c u u' : ℝ} (h : Squeezed γ lo hi c u) (h' : Squeezed γ lo hi c u')
    (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (hc : lo ≤ c ∧ c ≤ hi) :
    u - u' ≤ Real.log (γ + (1 - γ) * Real.exp (hi - lo)) := by
  set P := Real.exp (hi - c)
  set Q := Real.exp (c - lo)
  have hP : 1 ≤ P := Real.one_le_exp_iff.mpr (by linarith)
  have hQ : 1 ≤ Q := Real.one_le_exp_iff.mpr (by linarith)
  have hhi : Real.exp hi = P * Real.exp c := by rw [← Real.exp_add]; ring_nf
  have hlo : Real.exp (-lo) = Q * Real.exp (-c) := by rw [← Real.exp_add]; ring_nf
  have hc1 : Real.exp c * Real.exp (-c) = 1 := by rw [← Real.exp_add]; simp
  have hPQ : Real.exp (hi - lo) = P * Q := by rw [← Real.exp_add]; ring_nf
  have hPQ1 : 1 ≤ P * Q := one_le_mul_of_one_le_of_one_le hP hQ
  have hpos : 0 < γ + (1 - γ) * Real.exp (hi - lo) := by
    rw [hPQ]
    nlinarith [mul_nonneg (sub_nonneg.mpr hγ1) (sub_nonneg.mpr hPQ1)]
  have hA : 0 ≤ (1 - γ) * Real.exp hi + γ * Real.exp c :=
    add_nonneg (mul_nonneg (sub_nonneg.mpr hγ1) (Real.exp_pos _).le) (mul_nonneg hγ0 (Real.exp_pos _).le)
  rw [Real.le_log_iff_exp_le hpos, sub_eq_add_neg, Real.exp_add]
  calc Real.exp u * Real.exp (-u')
      ≤ ((1 - γ) * Real.exp hi + γ * Real.exp c) * ((1 - γ) * Real.exp (-lo) + γ * Real.exp (-c)) :=
        mul_le_mul h.1 h'.2 (Real.exp_pos _).le hA
    _ = ((1 - γ) * P + γ) * ((1 - γ) * Q + γ) := by
        rw [hhi, hlo]
        linear_combination ((1 - γ) * P + γ) * ((1 - γ) * Q + γ) * hc1
    _ ≤ γ + (1 - γ) * Real.exp (hi - lo) := by
        rw [hPQ]
        nlinarith [mul_nonneg (mul_nonneg hγ0 (sub_nonneg.mpr hγ1))
          (mul_nonneg (sub_nonneg.mpr hP) (sub_nonneg.mpr hQ))]

/-- The squeeze contracts every spread `o ≤ R` by the factor `1 - γ exp (-R)`. -/
lemma log_contract {γ o R : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (ho : 0 ≤ o) (hoR : o ≤ R) :
    Real.log (γ + (1 - γ) * Real.exp o) ≤ (1 - γ * Real.exp (-R)) * o := by
  have he : 0 < Real.exp (-o) := Real.exp_pos _
  have hmul : Real.exp o * Real.exp (-o) = 1 := by rw [← Real.exp_add]; simp
  have he1 : Real.exp (-o) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hy : 0 < γ * Real.exp (-o) + (1 - γ) := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hγ1) (sub_nonneg.mpr he1)]
  have hsplit : γ + (1 - γ) * Real.exp o = Real.exp o * (γ * Real.exp (-o) + (1 - γ)) := by
    linear_combination (-γ) * hmul
  rw [hsplit, Real.log_mul (Real.exp_pos o).ne' hy.ne', Real.log_exp]
  have h1 := Real.log_le_sub_one_of_pos hy
  have h2 : o * Real.exp (-o) ≤ 1 - Real.exp (-o) := by
    nlinarith [mul_le_mul_of_nonneg_right (Real.add_one_le_exp o) he.le]
  have h3 : Real.exp (-R) ≤ Real.exp (-o) := Real.exp_le_exp.mpr (by linarith)
  nlinarith [mul_le_mul_of_nonneg_left h3 (mul_nonneg hγ0 ho), mul_le_mul_of_nonneg_left h2 hγ0]

/-- Every two coordinates of the pair of blocks `P`, `Q` differ by at most `o`. -/
def Spread {n : ℕ} (P Q : Fin n → ℝ) (o : ℝ) : Prop :=
  (∀ i i', P i - P i' ≤ o) ∧ (∀ j j', Q j - Q j' ≤ o) ∧ (∀ i j, P i - Q j ≤ o) ∧ ∀ i j, Q j - P i ≤ o

lemma Spread.swap {n : ℕ} {P Q : Fin n → ℝ} {o : ℝ} (h : Spread P Q o) : Spread Q P o :=
  ⟨h.2.1, h.1, fun i j => h.2.2.2 j i, fun i j => h.2.2.1 j i⟩

lemma Spread.mono {n : ℕ} {P Q : Fin n → ℝ} {o o' : ℝ} (h : Spread P Q o) (ho : o ≤ o') : Spread P Q o' :=
  ⟨fun i i' => (h.1 i i').trans ho, fun j j' => (h.2.1 j j').trans ho, fun i j => (h.2.2.1 i j).trans ho,
    fun i j => (h.2.2.2 i j).trans ho⟩

lemma Spread.min {n : ℕ} {P Q : Fin n → ℝ} {o o' : ℝ} (h : Spread P Q o) (h' : Spread P Q o') :
    Spread P Q (min o o') :=
  ⟨fun i i' => le_min (h.1 i i') (h'.1 i i'), fun j j' => le_min (h.2.1 j j') (h'.2.1 j j'),
    fun i j => le_min (h.2.2.1 i j) (h'.2.2.1 i j), fun i j => le_min (h.2.2.2 i j) (h'.2.2.2 i j)⟩

/-- A spread is realised by a window `[lo, lo + o]`. -/
lemma Spread.window {n : ℕ} {P Q : Fin n → ℝ} {o : ℝ} (h : Spread P Q o) (k₀ : Fin n) :
    ∃ lo, (∀ i, lo ≤ P i ∧ P i ≤ lo + o) ∧ ∀ j, lo ≤ Q j ∧ Q j ≤ lo + o := by
  have : Nonempty (Fin n) := ⟨k₀⟩
  obtain ⟨i₀, hi₀⟩ := Finite.exists_min P
  obtain ⟨j₀, hj₀⟩ := Finite.exists_min Q
  rcases le_total (P i₀) (Q j₀) with hle | hle
  · exact ⟨P i₀, fun i => ⟨hi₀ i, by linarith [h.1 i i₀]⟩,
      fun j => ⟨hle.trans (hj₀ j), by linarith [h.2.2.2 i₀ j]⟩⟩
  · exact ⟨Q j₀, fun i => ⟨hle.trans (hi₀ i), by linarith [h.2.2.1 i j₀]⟩,
      fun j => ⟨hj₀ j, by linarith [h.2.1 j j₀]⟩⟩

/-- One round of two half steps, each a mean (types `s₁`, `s₂`) up to an error `δ`: the first updates `Q` from the
    bulk `P` (weight `≥ γ` on `P k₀`), the second `P` from the new `Q` (bulk weight `≥ η`). The spread contracts. -/
lemma round_spread {n : ℕ} {s₁ s₂ : ℝ} (hs₁ : s₁ = 1 ∨ s₁ = -1) (hs₂ : s₂ = 1 ∨ s₂ = -1)
    (W1 W2 : Fin n → Option (Fin n) → ℝ) (P Q P' Q' : Fin n → ℝ) (k₀ : Fin n) {γ η o R δ : ℝ}
    (hW1 : ∀ j, IsProb (W1 j)) (hW2 : ∀ i, IsProb (W2 i)) (hγ : 0 ≤ γ) (hη : 0 ≤ η) (hη1 : η ≤ 1)
    (hfloor : ∀ j, γ ≤ W1 j (some k₀)) (hbulk : ∀ i, η ≤ ∑ k, W2 i (some k))
    (ho : 0 ≤ o) (hoR : o ≤ R) (hspread : Spread P Q o)
    (hQ' : ∀ j, |Q' j - mean s₁ (W1 j) (opt (Q j) P)| ≤ δ)
    (hP' : ∀ i, |P' i - mean s₂ (W2 i) (opt (P i) (fun j => mean s₁ (W1 j) (opt (Q j) P)))| ≤ δ) :
    Spread P' Q' ((1 - η * γ * Real.exp (-R)) * o + 2 * δ) := by
  obtain ⟨lo, hP, hQ⟩ := hspread.window k₀
  set Qh := fun j => mean s₁ (W1 j) (opt (Q j) P)
  set c := P k₀
  have hc : lo ≤ c ∧ c ≤ lo + o := hP k₀
  have hγ1 : γ ≤ 1 := (hfloor k₀).trans ((hW1 k₀).le_one _)
  have hopt1 : ∀ j k, lo ≤ opt (Q j) P k ∧ opt (Q j) P k ≤ lo + o := fun j k => by
    cases k with
    | none => exact hQ j
    | some k => exact hP k
  have hQhmem : ∀ j, lo ≤ Qh j ∧ Qh j ≤ lo + o := fun j => mean_mem hs₁ (hW1 j) (hopt1 j)
  have hQhsq : ∀ j, Squeezed γ lo (lo + o) c (Qh j) := fun j => by
    have := mean_squeezed (η := γ) (γ := 1) hs₁ (hW1 j) {some k₀} (hopt1 j) hc zero_le_one
      (by rw [Finset.sum_singleton]; exact hfloor j) fun k hk => by
        rw [Finset.mem_singleton.mp hk]
        exact squeezed_self _ _ _
    rwa [mul_one] at this
  have hopt2 : ∀ i k, lo ≤ opt (P i) Qh k ∧ opt (P i) Qh k ≤ lo + o := fun i k => by
    cases k with
    | none => exact hP i
    | some k => exact hQhmem k
  have hPhsq : ∀ i, Squeezed (η * γ) lo (lo + o) c (mean s₂ (W2 i) (opt (P i) Qh)) := fun i =>
    mean_squeezed hs₂ (hW2 i) (Finset.univ.map ⟨some, Option.some_injective _⟩) (hopt2 i) hc hγ
      (by rw [Finset.sum_map]; exact hbulk i) fun k hk => by
        obtain ⟨k', _, rfl⟩ := Finset.mem_map.mp hk
        exact hQhsq k'
  have hQhsq' : ∀ j, Squeezed (η * γ) lo (lo + o) c (Qh j) := fun j =>
    squeezed_mono (hQhsq j) (by nlinarith) hc
  have hηγ0 : 0 ≤ η * γ := mul_nonneg hη hγ
  have hηγ1 : η * γ ≤ 1 := by nlinarith
  have key : ∀ u u' uh uh' : ℝ, |u - uh| ≤ δ → |u' - uh'| ≤ δ → Squeezed (η * γ) lo (lo + o) c uh →
      Squeezed (η * γ) lo (lo + o) c uh' → u - u' ≤ (1 - η * γ * Real.exp (-R)) * o + 2 * δ := by
    intro u u' uh uh' hu hu' hsq hsq'
    have hpair := squeezed_pair hsq hsq' hηγ0 hηγ1 hc
    rw [show lo + o - lo = o by ring] at hpair
    have hcon := log_contract hηγ0 hηγ1 ho hoR
    linarith [(abs_le.mp hu).1, (abs_le.mp hu).2, (abs_le.mp hu').1, (abs_le.mp hu').2]
  exact ⟨fun i i' => key _ _ _ _ (hP' i) (hP' i') (hPhsq i) (hPhsq i'),
    fun j j' => key _ _ _ _ (hQ' j) (hQ' j') (hQhsq' j) (hQhsq' j'),
    fun i j => key _ _ _ _ (hP' i) (hQ' j) (hPhsq i) (hQhsq' j),
    fun i j => key _ _ _ _ (hQ' j) (hP' i) (hQhsq' j) (hPhsq i)⟩

/-- If `Σ_i (exp x'_i - exp x_i) + ε Σ_j (exp y'_j - exp y_j) = 0`, the changes take both signs, so each is at
    most their spread. -/
lemma pinned {n : ℕ} (k₀ : Fin n) {ε o : ℝ} (hε : 0 ≤ ε) {x x' y y' : Fin n → ℝ}
    (hsum : ∑ i, (Real.exp (x' i) - Real.exp (x i)) + ε * ∑ j, (Real.exp (y' j) - Real.exp (y j)) = 0)
    (hs : Spread (fun i => x' i - x i) (fun j => y' j - y j) o) :
    (∀ i, |x' i - x i| ≤ o) ∧ ∀ j, |y' j - y j| ≤ o := by
  have hlow : (∃ i, x' i - x i ≤ 0) ∨ ∃ j, y' j - y j ≤ 0 := by
    by_contra hcon
    push Not at hcon
    have h1 : 0 < ∑ i, (Real.exp (x' i) - Real.exp (x i)) := Finset.sum_pos
      (fun i _ => sub_pos.mpr (Real.exp_lt_exp.mpr (by linarith [hcon.1 i]))) ⟨k₀, Finset.mem_univ _⟩
    have h2 : 0 ≤ ∑ j, (Real.exp (y' j) - Real.exp (y j)) := Finset.sum_nonneg
      fun j _ => (sub_pos.mpr (Real.exp_lt_exp.mpr (by linarith [hcon.2 j]))).le
    nlinarith [mul_nonneg hε h2]
  have hhigh : (∃ i, 0 ≤ x' i - x i) ∨ ∃ j, 0 ≤ y' j - y j := by
    by_contra hcon
    push Not at hcon
    have h1 : ∑ i, (Real.exp (x' i) - Real.exp (x i)) < 0 := Finset.sum_neg
      (fun i _ => sub_neg.mpr (Real.exp_lt_exp.mpr (by linarith [hcon.1 i]))) ⟨k₀, Finset.mem_univ _⟩
    have h2 : ∑ j, (Real.exp (y' j) - Real.exp (y j)) ≤ 0 := Finset.sum_nonpos
      fun j _ => (sub_neg.mpr (Real.exp_lt_exp.mpr (by linarith [hcon.2 j]))).le
    nlinarith [mul_nonneg hε (neg_nonneg.mpr h2)]
  obtain ⟨h1, h2, h3, h4⟩ := hs
  simp only at h1 h2 h3 h4
  constructor
  · intro i
    rw [abs_le]
    constructor
    · rcases hhigh with ⟨k, hk⟩ | ⟨k, hk⟩
      · linarith [h1 k i]
      · linarith [h4 i k]
    · rcases hlow with ⟨k, hk⟩ | ⟨k, hk⟩
      · linarith [h1 i k]
      · linarith [h3 i k]
  · intro j
    rw [abs_le]
    constructor
    · rcases hhigh with ⟨k, hk⟩ | ⟨k, hk⟩
      · linarith [h3 k j]
      · linarith [h2 k j]
    · rcases hlow with ⟨k, hk⟩ | ⟨k, hk⟩
      · linarith [h4 k j]
      · linarith [h2 j k]

lemma pinned_zero {n : ℕ} (k₀ : Fin n) {ε o : ℝ} (hε : 0 ≤ ε) {x y : Fin n → ℝ}
    (hsum : ∑ i, (Real.exp (x i) - 1) + ε * ∑ j, (Real.exp (y j) - 1) = 0) (hs : Spread x y o) :
    (∀ i, |x i| ≤ o) ∧ ∀ j, |y j| ≤ o := by
  have h := pinned k₀ hε (x := fun _ => 0) (y := fun _ => 0) (x' := x) (y' := y) (by simpa using hsum)
    (by simpa using hs)
  simpa using h

lemma spread_of_abs {n : ℕ} {P Q : Fin n → ℝ} {b : ℝ} (hP : ∀ i, |P i| ≤ b) (hQ : ∀ j, |Q j| ≤ b) :
    Spread P Q (2 * b) := by
  have hp := fun i => abs_le.mp (hP i)
  have hq := fun j => abs_le.mp (hQ j)
  exact ⟨fun i i' => by linarith [(hp i).2, (hp i').1], fun j j' => by linarith [(hq j).2, (hq j').1],
    fun i j => by linarith [(hp i).2, (hq j).1], fun i j => by linarith [(hq j).2, (hp i).1]⟩

lemma spread_of_cross {n : ℕ} {P Q : Fin n → ℝ} {b : ℝ} (k₀ : Fin n) (h : ∀ i j, |Q j - P i| ≤ b) :
    Spread P Q (2 * b) := by
  have hb := fun i j => abs_le.mp (h i j)
  have hb0 : 0 ≤ b := (abs_nonneg _).trans (h k₀ k₀)
  exact ⟨fun i i' => by linarith [(hb i k₀).1, (hb i' k₀).2],
    fun j j' => by linarith [(hb k₀ j).2, (hb k₀ j').1],
    fun i j => by linarith [(hb i j).1], fun i j => by linarith [(hb i j).2]⟩

end SinkhornMeans

end TensorEngine
