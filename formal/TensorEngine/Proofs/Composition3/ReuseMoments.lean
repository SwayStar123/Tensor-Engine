/- The moments of W W^T dy (all entries independent): the lemmas behind `transpose_reuse_action` (area Steps),
   moved here from `Proofs/Steps.lean` unchanged so that the round-3 Steps claims (`ReuseRound3.lean`) can use them
   and `Proofs/Steps.lean` can import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import both. -/
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### The transpose-reuse action -/

section Random

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The executed backward of a random matrix is in L² when its column is. -/
lemma memLp_backward {m p : ℕ} (k : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ) (j : Fin m)
    (hW : ∀ a, MemLp (W a j) 2) :
    MemLp (fun ω => Ops.linearT k (fun a j' => W a j' ω) dy j) 2 := by
  simp only [linearT_apply]
  have h : MemLp (fun ω => ∑ a, dy a * W a j ω) 2 := memLp_finsetSum _ fun a _ => (hW a).const_mul (dy a)
  exact h.mul_const k

/-- E[W_ij (W^T dy)_j k] = k s² dy_i: the entry meets itself inside the backward signal (only the a = i term
    survives; needs only E[W_ij W_aj] = s² [a = i]). -/
lemma entry_mul_backward_mean {m p : ℕ} (k s : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ)
    (i : Fin p) (j : Fin m) (hW : ∀ a, MemLp (W a j) 2)
    (horth : ∀ a, a ≠ i → ∫ ω, W i j ω * W a j ω = 0) (hvar : ∫ ω, (W i j ω) ^ 2 = s ^ 2) :
    ∫ ω, W i j ω * Ops.linearT k (fun a j' => W a j' ω) dy j = k * s ^ 2 * dy i := by
  have hcross : ∀ a, ∫ ω, W i j ω * W a j ω = if a = i then s ^ 2 else 0 := by
    intro a
    split_ifs with h
    · subst h; simpa [sq] using hvar
    · exact horth a h
  have hexp : ∀ ω, W i j ω * Ops.linearT k (fun a j' => W a j' ω) dy j
      = ∑ a, (dy a * k) * (W i j ω * W a j ω) := by
    intro ω
    simp only [linearT_apply, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => by ring
  have hint : ∀ a, Integrable (fun ω => W i j ω * W a j ω) := fun a => (hW i).integrable_mul (hW a)
  simp_rw [hexp]
  rw [integral_finsetSum _ fun a _ => (hint a).const_mul _]
  simp only [integral_const_mul, hcross, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  ring

/-- Part (1) of `transpose_reuse_action` under the weaker hypotheses it needs (entries in L², E[W_ij W_aj] =
    s² [a = i]; no independence, no fourth moment): E[(W W^T dy)_i] k² = k² m s² dy_i. -/
theorem transpose_reuse_mean {m p : ℕ} (k s : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ) (i : Fin p)
    (hW : ∀ a j, MemLp (W a j) 2) (horth : ∀ a j, a ≠ i → ∫ ω, W i j ω * W a j ω = 0)
    (hvar : ∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) :
    ∫ ω, Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i
      = k ^ 2 * ((m : ℝ) * s ^ 2) * dy i := by
  have hint : ∀ j, Integrable (fun ω => W i j ω * Ops.linearT k (fun i' j => W i' j ω) dy j) :=
    fun j => (hW i j).integrable_mul (memLp_backward k W dy j fun a => hW a j)
  simp only [linear_apply]
  rw [integral_mul_const, integral_finsetSum _ fun j _ => hint j]
  simp only [fun j => entry_mul_backward_mean k s W dy i j (fun a => hW a j) (fun a h => horth a j h) (hvar j),
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

end Random

/-! ### Fourth moments of W W^T dy (all entries independent) -/

/-- Hölder exponents 1/4 + 1/4 = 1/2 (a product of two L⁴ variables is in L²). -/
instance holderTriple_four_four_two : ENNReal.HolderTriple 4 4 2 := ⟨by
  rw [show (4 : ENNReal) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), ← two_mul,
    ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]⟩

section Fourth

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- A product of four L⁴ variables, grouped as (f g)(h l), is integrable (Hölder twice). -/
lemma integrable_mul4 {f g h l : Ω → ℝ} (hf : MemLp f 4) (hg : MemLp g 4) (hh : MemLp h 4)
    (hl : MemLp l 4) : Integrable (fun ω => f ω * g ω * (h ω * l ω)) :=
  (hf.mul hg : MemLp (f * g) 2).integrable_mul (hh.mul hl : MemLp (h * l) 2)

variable {p m : ℕ} (W : Fin p → Fin m → Ω → ℝ)

/-- Two distinct entries: E[f(W_q) g(W_r)] = E[f(W_q)] E[g(W_r)]. -/
lemma indep_pair_integral (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmeas : ∀ i j, AEMeasurable (W i j)) {i a : Fin p} {j b : Fin m} (hne : (i, j) ≠ (a, b))
    {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) :
    ∫ ω, f (W i j ω) * g (W a b ω) = (∫ ω, f (W i j ω)) * ∫ ω, g (W a b ω) :=
  (hind.indepFun hne).integral_fun_comp_mul_comp (hmeas i j) (hmeas a b)
    hf.aestronglyMeasurable hg.aestronglyMeasurable

/-- A pair of entries and a third one: E[F(W_q1, W_q2) g(W_r)] = E[F(W_q1, W_q2)] E[g(W_r)]. -/
lemma indep_triple_integral (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmeas : ∀ i j, AEMeasurable (W i j)) {i a c : Fin p} {j b d : Fin m}
    (h1 : (i, j) ≠ (c, d)) (h2 : (a, b) ≠ (c, d)) {F : ℝ × ℝ → ℝ} {g : ℝ → ℝ} (hF : Continuous F)
    (hg : Continuous g) :
    ∫ ω, F (W i j ω, W a b ω) * g (W c d ω) = (∫ ω, F (W i j ω, W a b ω)) * ∫ ω, g (W c d ω) :=
  (hind.indepFun_prodMk₀ (fun q => hmeas q.1 q.2) (i, j) (a, b) (c, d) h1 h2).integral_fun_comp_mul_comp
    ((hmeas i j).prodMk (hmeas a b)) (hmeas c d) hF.aestronglyMeasurable hg.aestronglyMeasurable

/-- Two disjoint pairs of entries: E[F(W_q1, W_q2) G(W_q3, W_q4)] = E[F(..)] E[G(..)]. -/
lemma indep_pairs_integral (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmeas : ∀ i j, AEMeasurable (W i j)) {i a c e : Fin p} {j b d f : Fin m}
    (h13 : (i, j) ≠ (c, d)) (h14 : (i, j) ≠ (e, f)) (h23 : (a, b) ≠ (c, d)) (h24 : (a, b) ≠ (e, f))
    {F G : ℝ × ℝ → ℝ} (hF : Continuous F) (hG : Continuous G) :
    ∫ ω, F (W i j ω, W a b ω) * G (W c d ω, W e f ω)
      = (∫ ω, F (W i j ω, W a b ω)) * ∫ ω, G (W c d ω, W e f ω) :=
  (hind.indepFun_prodMk_prodMk₀ (fun q => hmeas q.1 q.2) (i, j) (a, b) (c, d) (e, f) h13 h14 h23 h24
    ).integral_fun_comp_mul_comp ((hmeas i j).prodMk (hmeas a b)) ((hmeas c d).prodMk (hmeas e f))
    hF.aestronglyMeasurable hG.aestronglyMeasurable

/-- Second moments within a column: E[W_ij W_aj] = s² [a = i]. -/
lemma column_second_moment (s : ℝ) (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmeas : ∀ i j, AEMeasurable (W i j)) (hmean : ∀ i j, ∫ ω, W i j ω = 0)
    (hvar : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) (i a : Fin p) (j : Fin m) :
    ∫ ω, W i j ω * W a j ω = if a = i then s ^ 2 else 0 := by
  split_ifs with h
  · subst h; simpa [sq] using hvar a j
  · have hne : (i, j) ≠ (a, j) := fun h' => h (congrArg Prod.fst h').symm
    have := indep_pair_integral W hind hmeas hne (f := fun x => x) (g := fun x => x) continuous_id
      continuous_id
    simpa [hmean] using this

/-- The mixed fourth moments E[W_ij W_aj W_ij' W_bj'] for independent mean-zero entries. -/
lemma fourth_mixed_moment (s μ4 : ℝ) (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hmeas : ∀ i j, AEMeasurable (W i j)) (hmean : ∀ i j, ∫ ω, W i j ω = 0)
    (hvar : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) (h4 : ∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4)
    (i a b : Fin p) (j j' : Fin m) :
    ∫ ω, W i j ω * W a j ω * (W i j' ω * W b j' ω)
      = if j = j' then (if a = b then (if a = i then μ4 else s ^ 4) else 0)
        else (if a = i then s ^ 2 else 0) * (if b = i then s ^ 2 else 0) := by
  have m2 := column_second_moment W s hind hmeas hmean hvar
  have ne_row : ∀ {a c : Fin p} {j : Fin m}, a ≠ c → ((a, j) : Fin p × Fin m) ≠ (c, j) :=
    fun h h' => h (congrArg Prod.fst h')
  by_cases hjj : j = j'
  · rw [← hjj]
    simp only [↓reduceIte]
    by_cases ha : a = i <;> by_cases hb : b = i
    · rw [ha, hb]
      simp only [↓reduceIte]
      rw [← h4 i j]
      congr 1; ext ω; ring
    · rw [ha]
      simp only [Ne.symm hb, ↓reduceIte]
      have e : ∫ ω, W i j ω * W i j ω * (W i j ω * W b j ω)
          = ∫ ω, (fun x => x ^ 3) (W i j ω) * (fun x => x) (W b j ω) := by
        congr 1; ext ω; ring
      rw [e]
      refine (indep_pair_integral W hind hmeas (ne_row (Ne.symm hb)) (f := fun x => x ^ 3)
        (g := fun x => x) (continuous_pow 3) continuous_id).trans ?_
      simp [hmean]
    · rw [hb]
      simp only [ha, ↓reduceIte]
      have e : ∫ ω, W i j ω * W a j ω * (W i j ω * W i j ω)
          = ∫ ω, (fun x => x ^ 3) (W i j ω) * (fun x => x) (W a j ω) := by
        congr 1; ext ω; ring
      rw [e]
      refine (indep_pair_integral W hind hmeas (ne_row (Ne.symm ha)) (f := fun x => x ^ 3)
        (g := fun x => x) (continuous_pow 3) continuous_id).trans ?_
      simp [hmean]
    · by_cases hab : a = b
      · rw [← hab]
        simp only [ha, ↓reduceIte]
        have e : ∫ ω, W i j ω * W a j ω * (W i j ω * W a j ω)
            = ∫ ω, (fun x => x ^ 2) (W i j ω) * (fun x => x ^ 2) (W a j ω) := by
          congr 1; ext ω; ring
        rw [e]
        refine (indep_pair_integral W hind hmeas (ne_row (Ne.symm ha)) (f := fun x => x ^ 2)
          (g := fun x => x ^ 2) (continuous_pow 2) (continuous_pow 2)).trans ?_
        simp only [hvar]
        ring
      · simp only [hab, ↓reduceIte]
        have e : ∫ ω, W i j ω * W a j ω * (W i j ω * W b j ω)
            = ∫ ω, (fun z : ℝ × ℝ => z.1 ^ 2 * z.2) (W i j ω, W a j ω) * (fun x => x) (W b j ω) := by
          congr 1; ext ω; ring
        rw [e]
        refine (indep_triple_integral W hind hmeas (ne_row (Ne.symm hb)) (ne_row hab)
          (F := fun z : ℝ × ℝ => z.1 ^ 2 * z.2) (g := fun x => x)
          ((continuous_fst.pow 2).mul continuous_snd) continuous_id).trans ?_
        simp [hmean]
  · simp only [hjj, ↓reduceIte]
    have ne_col : ∀ {a c : Fin p}, ((a, j) : Fin p × Fin m) ≠ (c, j') :=
      fun h' => hjj (congrArg Prod.snd h')
    have e : ∫ ω, W i j ω * W a j ω * (W i j' ω * W b j' ω)
        = ∫ ω, (fun z : ℝ × ℝ => z.1 * z.2) (W i j ω, W a j ω)
            * (fun z : ℝ × ℝ => z.1 * z.2) (W i j' ω, W b j' ω) := rfl
    rw [e]
    refine (indep_pairs_integral W hind hmeas ne_col ne_col ne_col ne_col
      (F := fun z : ℝ × ℝ => z.1 * z.2) (G := fun z : ℝ × ℝ => z.1 * z.2)
      (continuous_fst.mul continuous_snd) (continuous_fst.mul continuous_snd)).trans ?_
    exact congrArg₂ (· * ·) (m2 i a j) (m2 i b j')

/-- The sums of the mixed fourth moments. -/
lemma fourth_sum_algebra (s μ4 : ℝ) (dy : Fin p → ℝ) :
    ∑ i : Fin p, ∑ j : Fin m, ∑ j' : Fin m, ∑ a, ∑ b, dy a * dy b *
      (if j = j' then (if a = b then (if a = i then μ4 else s ^ 4) else 0)
        else (if a = i then s ^ 2 else 0) * (if b = i then s ^ 2 else 0))
    = (m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2) := by
  have same : ∀ i : Fin p, ∑ a, ∑ b, dy a * dy b * (if a = b then (if a = i then μ4 else s ^ 4) else 0)
      = s ^ 4 * ∑ a, dy a ^ 2 + (μ4 - s ^ 4) * dy i ^ 2 := by
    intro i
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    have : ∀ a, (if a = i then dy a * dy a * μ4 else dy a * dy a * s ^ 4)
        = s ^ 4 * dy a ^ 2 + (if a = i then (μ4 - s ^ 4) * dy a ^ 2 else 0) := by
      intro a; split_ifs <;> ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true, Finset.mul_sum]
  have diff : ∀ i : Fin p, ∑ a, ∑ b, dy a * dy b * ((if a = i then s ^ 2 else 0) * (if b = i then s ^ 2 else 0))
      = s ^ 4 * dy i ^ 2 := by
    intro i
    have : ∀ a b, dy a * dy b * ((if a = i then s ^ 2 else 0) * (if b = i then s ^ 2 else 0))
        = (dy a * (if a = i then s ^ 2 else 0)) * (dy b * (if b = i then s ^ 2 else 0)) := by
      intro a b; ring
    rw [Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => this a b, ← Finset.sum_mul_sum]
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  have inner : ∀ (i : Fin p) (j j' : Fin m), ∑ a, ∑ b, dy a * dy b *
      (if j = j' then (if a = b then (if a = i then μ4 else s ^ 4) else 0)
        else (if a = i then s ^ 2 else 0) * (if b = i then s ^ 2 else 0))
      = s ^ 4 * dy i ^ 2 + (if j = j' then s ^ 4 * ∑ a, dy a ^ 2 + (μ4 - 2 * s ^ 4) * dy i ^ 2 else 0) := by
    intro i j j'
    split_ifs
    · rw [same]; ring
    · rw [diff]; ring
  simp only [inner, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
  ring

/-- The second moment of z = k² W W^T dy, summed over its p coordinates. -/
theorem transpose_reuse_second_moment (k s μ4 : ℝ) (dy : Fin p → ℝ) (hW : ∀ i j, MemLp (W i j) 4)
    (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2)) (hmean : ∀ i j, ∫ ω, W i j ω = 0)
    (hvar : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) (h4 : ∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) :
    ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i) ^ 2
      = k ^ 4 * ((m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2)) := by
  have hmeas : ∀ i j, AEMeasurable (W i j) := fun i j => (hW i j).aestronglyMeasurable.aemeasurable
  have hc4 : ∀ j, MemLp (fun ω => ∑ a, dy a * W a j ω) 4 :=
    fun j => memLp_finsetSum _ fun a _ => (hW a j).const_mul (dy a)
  have per_i : ∀ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i) ^ 2
      = k ^ 4 * ∑ j, ∑ j', ∑ a, ∑ b, dy a * dy b * ∫ ω, W i j ω * W a j ω * (W i j' ω * W b j' ω) := by
    intro i
    set T : Fin m → Ω → ℝ := fun j ω => W i j ω * ∑ a, dy a * W a j ω with hT
    have hz : ∀ ω, (Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i) ^ 2
        = k ^ 4 * (∑ j, T j ω) ^ 2 := by
      intro ω
      simp only [linear_apply, linearT_apply, hT]
      rw [show (∑ j, W i j ω * ((∑ a, dy a * W a j ω) * k)) = k * ∑ j, W i j ω * ∑ a, dy a * W a j ω by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring]
      ring
    have hTL2 : ∀ j, MemLp (T j) 2 := fun j => ((hW i j).mul (hc4 j) : MemLp (W i j * _) 2)
    have hTT : ∀ j j' ω, T j ω * T j' ω
        = ∑ a, ∑ b, dy a * dy b * (W i j ω * W a j ω * (W i j' ω * W b j' ω)) := by
      intro j j' ω
      show (W i j ω * ∑ a, dy a * W a j ω) * (W i j' ω * ∑ b, dy b * W b j' ω) = _
      rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    have hint4 : ∀ (a b : Fin p) (j j' : Fin m),
        Integrable (fun ω => W i j ω * W a j ω * (W i j' ω * W b j' ω)) :=
      fun a b j j' => integrable_mul4 (hW i j) (hW a j) (hW i j') (hW b j')
    simp_rw [hz]
    rw [integral_const_mul, integral_sq_sum T fun j j' => (hTL2 j).integrable_mul (hTL2 j')]
    congr 1
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun j' _ => ?_
    simp_rw [hTT j j']
    rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hint4 a b j j').const_mul _]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finsetSum _ fun b _ => (hint4 a b j j').const_mul _]
    exact Finset.sum_congr rfl fun b _ => integral_const_mul _ _
  simp only [per_i, fourth_mixed_moment W s μ4 hind hmeas hmean hvar h4]
  rw [← Finset.mul_sum, fourth_sum_algebra s μ4 dy]

end Fourth

end TensorEngine
