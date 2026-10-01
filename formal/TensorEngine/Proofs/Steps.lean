/- Proofs of the generated claim statements of area Steps (`TensorEngine/Generated/Steps.lean`, generated
   from `tensor_engine/claims/steps.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Steps.lean` checks they use no
   `sorry`. -/
import TensorEngine.Generated.Steps
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Linearity of the executed linear map -/

lemma linear_sub_weight {m n : ℕ} (k η : ℝ) (A B : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) :
    Ops.linear k (fun i' j => A i' j - η * B i' j) x i = Ops.linear k A x i - η * Ops.linear k B x i := by
  simp only [linear_apply]
  rw [show (∑ j, (A i j - η * B i j) * x j) = ∑ j, A i j * x j - η * ∑ j, B i j * x j by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring]
  ring

lemma linear_add_weight {m n : ℕ} (k t : ℝ) (A B : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) :
    Ops.linear k (fun i' j => A i' j + t * B i' j) x i = Ops.linear k A x i + t * Ops.linear k B x i := by
  have h := linear_sub_weight k (-t) A B x i
  simp only [neg_mul, sub_neg_eq_add] at h
  exact h

lemma linear_sub_input {m n : ℕ} (k η : ℝ) (W : Fin m → Fin n → ℝ) (x v : Fin n → ℝ) (i : Fin m) :
    Ops.linear k W (fun j => x j - η * v j) i = Ops.linear k W x i - η * Ops.linear k W v i := by
  simp only [linear_apply]
  rw [show (∑ j, W i j * (x j - η * v j)) = ∑ j, W i j * x j - η * ∑ j, W i j * v j by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring]
  ring

/-- A rank-one weight a b^T c acts as a (b . x) c k. -/
lemma linear_outer {m n : ℕ} (k c : ℝ) (a : Fin m → ℝ) (b x : Fin n → ℝ) (i : Fin m) :
    Ops.linear k (fun i' j => a i' * b j * c) x i = k * c * a i * ∑ j, b j * x j := by
  simp only [linear_apply]
  rw [show (∑ j, a i * b j * c * x j) = a i * c * ∑ j, b j * x j by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring]
  ring

/-! ### One SGD step on a two-layer linear net -/

/-- t ↦ a + t b has derivative b at 0. -/
lemma hasDerivAt_affine (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

theorem sgd_step_two_layer_identity_holds : sgd_step_two_layer_identity := by
  intro n m p k1 k2 η1 η2 W1 V1 W2 V2 x dy
  set h := Ops.linear k1 W1 x with hh
  set u := Ops.linearT k2 W2 dy with hu
  -- <h, u> = <dy, y> (adjoint)
  have hadj : ∑ j, h j * u j = ∑ i, dy i * Ops.linear k2 W2 h i := by
    rw [linear_adjoint k2 W2 dy h]
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  refine ⟨?_, ?_, ?_, hadj⟩
  · -- the W2 direction: t ↦ <dy, y> is affine
    have hlin : ∀ t : ℝ, ∑ i, dy i * Ops.linear k2 (fun i' j => W2 i' j + t * V2 i' j) h i
        = ∑ i, dy i * Ops.linear k2 W2 h i + t * ∑ i, dy i * Ops.linear k2 V2 h i := by
      intro t
      simp only [linear_add_weight, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp_rw [hlin]
    convert hasDerivAt_affine (∑ i, dy i * Ops.linear k2 W2 h i) (∑ i, dy i * Ops.linear k2 V2 h i) using 1
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [linear_apply, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  · -- the W1 direction
    set v := Ops.linear k1 V1 x with hv
    have hlin : ∀ t : ℝ, ∑ i, dy i * Ops.linear k2 W2 (Ops.linear k1 (fun j l => W1 j l + t * V1 j l) x) i
        = ∑ i, dy i * Ops.linear k2 W2 h i + t * ∑ i, dy i * Ops.linear k2 W2 v i := by
      intro t
      have hx : Ops.linear k1 (fun j l => W1 j l + t * V1 j l) x = fun j => h j - (-t) * v j := by
        funext j; rw [linear_add_weight]; ring
      simp only [hx, linear_sub_input, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp_rw [hlin]
    convert hasDerivAt_affine (∑ i, dy i * Ops.linear k2 W2 h i) (∑ i, dy i * Ops.linear k2 W2 v i) using 1
    rw [linear_adjoint k2 W2 dy v]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hv, linear_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  · intro i
    -- layer 1's new output: h' = h - η1 k1² |x|² u (an aligned update action)
    have hh' : Ops.linear k1 (fun j l => W1 j l - η1 * (u j * x l * k1)) x
        = fun j => h j - (η1 * (k1 ^ 2 * ∑ l, x l ^ 2)) * u j := by
      funext j
      rw [linear_sub_weight, linear_outer]
      simp only [sq]
      ring
    rw [hh', linear_sub_weight, linear_sub_input, linear_outer]
    have hsum : ∀ c : ℝ, ∑ j, h j * (h j - c * u j) = ∑ j, h j ^ 2 - c * ∑ j, h j * u j := by
      intro c
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsum, hadj]
    ring

/-- Layer 1 after an SGD step with gradient u x^T k1 (any u): h' = h - η1 k1² |x|² u. -/
lemma layer1_step {m n : ℕ} (k1 η1 : ℝ) (W1 : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (u : Fin m → ℝ) :
    Ops.linear k1 (fun j l => W1 j l - η1 * (u j * x l * k1)) x
      = fun j => Ops.linear k1 W1 x j - (η1 * (k1 ^ 2 * ∑ l, x l ^ 2)) * u j := by
  funext j
  rw [linear_sub_weight, linear_outer]
  simp only [sq]
  ring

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


theorem transpose_reuse_action_identity_holds : transpose_reuse_action_identity := by
  intro Ω _ _ m p k s μ4 W dy hW hind hmean hvar h4
  have hmeas : ∀ i j, AEMeasurable (W i j) := fun i j => (hW i j).aestronglyMeasurable.aemeasurable
  have hW2 : ∀ i j, MemLp (W i j) 2 := fun i j => (hW i j).mono_exponent (by norm_num)
  have m2 := column_second_moment W s hind hmeas hmean hvar
  have hcol : ∀ i a j, a ≠ i → ∫ ω, W i j ω * W a j ω = 0 := fun i a j h => by
    simp [m2, h]
  -- E[W_ij W_ij'] = 0 within a row (j ≠ j')
  have hrow : ∀ i j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0 := by
    intro i j j' h
    have hne : ((i, j) : Fin p × Fin m) ≠ (i, j') := fun h' => h (congrArg Prod.snd h')
    have := indep_pair_integral W hind hmeas hne (f := fun x => x) (g := fun x => x) continuous_id
      continuous_id
    simpa [hmean] using this
  refine ⟨fun i => transpose_reuse_mean k s W dy i hW2 (fun a j h => hcol i a j h) (fun j => hvar i j),
    ?_, transpose_reuse_second_moment W k s μ4 dy hW hind hmean hvar h4, ?_, ?_⟩
  · -- the backward CLT
    intro j
    have h := second_moment_weighted_uncorr s (fun a => W a j) dy (fun a => hW2 a j)
      (fun a a' h => by simp [m2 a a' j, Ne.symm h]) (fun a => hvar a j)
    simp only [linearT_apply]
    calc ∫ ω, ((∑ a, dy a * W a j ω) * k) ^ 2 = ∫ ω, k ^ 2 * (∑ a, W a j ω * dy a) ^ 2 := by
          congr 1; ext ω
          rw [show (∑ a, dy a * W a j ω) = ∑ a, W a j ω * dy a from
            Finset.sum_congr rfl fun a _ => mul_comm _ _]
          ring
      _ = k ^ 2 * (s ^ 2 * ∑ i, dy i ^ 2) := by rw [integral_const_mul, h]
  · -- s⁴ ≤ μ4: 0 ≤ E[(W² - s²)²] = μ4 - s⁴
    intro hp hm
    have i : Fin p := ⟨0, hp⟩
    have j : Fin m := ⟨0, hm⟩
    have h0 : 0 ≤ ∫ ω, (W i j ω ^ 2 - s ^ 2) ^ 2 := integral_nonneg fun ω => sq_nonneg _
    have hexp : ∀ ω, (W i j ω ^ 2 - s ^ 2) ^ 2
        = W i j ω * W i j ω * (W i j ω * W i j ω) + (-(2 * s ^ 2) * W i j ω ^ 2 + s ^ 4) := fun ω => by ring
    have h4' : ∫ ω, W i j ω * W i j ω * (W i j ω * W i j ω) = μ4 := by
      rw [← h4 i j]; congr 1; ext ω; ring
    have hI2 : Integrable (fun ω => -(2 * s ^ 2) * W i j ω ^ 2) := (hW2 i j).integrable_sq.const_mul _
    have hI1 : Integrable (fun ω => -(2 * s ^ 2) * W i j ω ^ 2 + s ^ 4) := hI2.add (integrable_const _)
    have hI0 : Integrable (fun ω => W i j ω * W i j ω * (W i j ω * W i j ω)) :=
      integrable_mul4 (hW i j) (hW i j) (hW i j) (hW i j)
    simp_rw [hexp] at h0
    rw [integral_add hI0 hI1, integral_add hI2 (integrable_const _), integral_const_mul, h4', hvar i j]
      at h0
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at h0
    nlinarith [h0]
  · -- contrast: an input independent of W with the same second moments (the init CLT lemma)
    intro X hX hXind hXvar
    have per_i : ∀ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => X j ω) i) ^ 2
        = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (X j ω) ^ 2) := by
      intro i
      refine linear_init_forward_pairwise p m k s W X i (fun j => hW2 i j) hX (hrow i)
        (fun j => hvar i j) fun j j' => ?_
      exact hXind.comp ((measurable_pi_apply (i, j)).mul (measurable_pi_apply (i, j')))
        ((measurable_pi_apply j).mul (measurable_pi_apply j'))
    simp only [per_i, hXvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring

theorem transpose_reuse_action_scaling_holds : transpose_reuse_action_scaling := by
  intro N σ fi fo υ κ r hN hM hP hr
  have e0 : N ^ fi * N ^ fi / N ^ fo = N ^ (fi + fi - fo) := by rw [Real.rpow_sub hN, Real.rpow_add hN]
  have e1 : (N ^ ((1 : ℝ) * σ + (1 : ℝ) * fi + ((-1 : ℝ) / 2) * fo + (1 : ℝ) * υ + (1 : ℝ) * κ)) ^ 2
      = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ υ) ^ 2 * (N ^ fi * N ^ fi / N ^ fo) := by
    rw [e0, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN,
      ← Real.rpow_add hN, ← Real.rpow_add hN]
    congr 1; ring
  have e2 : (N ^ ((1 : ℝ) * σ + ((1 : ℝ) / 2) * fi + (1 : ℝ) * υ + (1 : ℝ) * κ)) ^ 2
      = (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ υ) ^ 2 * N ^ fi := by
    rw [rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN,
      ← Real.rpow_add hN, ← Real.rpow_add hN]
    congr 1; ring
  rw [e1, e2]
  set A := (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ υ) ^ 2 with hA
  set M := N ^ fi with hMdef
  set P := N ^ fo with hPdef
  have hA0 : 0 < A := by positivity
  have hM0 : 0 < M := by linarith
  have hQ : M / P ≤ M := div_le_self hM0.le hP
  have hQ0 : 0 < M / P := div_pos hM0 (by linarith)
  have e3 : M * M / P = M * (M / P) := mul_div_assoc _ _ _
  have e4 : (r - 2) * M / P = (r - 2) * (M / P) := mul_div_assoc _ _ _
  rw [e3, e4]
  set Q := M / P
  have inner1 : (M * Q + M) / 2 ≤ M * Q + M + (r - 2) * Q := by nlinarith
  have inner2 : M * Q + M + (r - 2) * Q ≤ r * (M * Q + M) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hr) (mul_nonneg hQ0.le (sub_nonneg.2 hM)),
      mul_nonneg (sub_nonneg.2 hr) hM0.le]
  constructor
  · calc (A * (M * Q) + A * M) / 2 = A * ((M * Q + M) / 2) := by ring
      _ ≤ A * (M * Q + M + (r - 2) * Q) := mul_le_mul_of_nonneg_left inner1 hA0.le
  · calc A * (M * Q + M + (r - 2) * Q) ≤ A * (r * (M * Q + M)) := mul_le_mul_of_nonneg_left inner2 hA0.le
      _ = r * (A * (M * Q) + A * M) := by ring

/-! ### Where independence fails -/

theorem sgd_step_correlation_identity_holds : sgd_step_correlation_identity := by
  intro Ω _ _ n m p k1 k2 η1 s W1 W2 x dy i hW horth hmean hvar
  set c := η1 * (k1 ^ 2 * ∑ l, x l ^ 2) with hc
  set u : Ω → Fin m → ℝ := fun ω => Ops.linearT k2 (fun a j'' => W2 a j'' ω) dy with hu
  set H : Ω → Fin m → ℝ := fun ω => Ops.linear k1 (fun j' l => W1 j' l - η1 * (u ω j' * x l * k1)) x
    with hH
  have hstep : ∀ ω j, H ω j = Ops.linear k1 W1 x j - c * u ω j := fun ω j => by
    rw [hH]; exact congrFun (layer1_step k1 η1 W1 x (u ω)) j
  have huL2 : ∀ j, MemLp (fun ω => u ω j) 2 := fun j => memLp_backward k2 W2 dy j fun a => hW a j
  have hHL2 : ∀ j, MemLp (fun ω => H ω j) 2 := by
    intro j
    simp only [hstep]
    exact (memLp_const _).sub ((huL2 j).const_mul c)
  have hinit : ∀ j, ∫ ω, W2 i j ω * Ops.linear k1 W1 x j = 0 := by
    intro j; rw [integral_mul_const, hmean j, zero_mul]
  -- E[W2_ij h'_j] = -c k2 s² dy_i
  have hcov : ∀ j, ∫ ω, W2 i j ω * H ω j = -(η1 * k1 ^ 2 * k2 * (∑ l, x l ^ 2) * s ^ 2 * dy i) := by
    intro j
    have hsplit : ∀ ω, W2 i j ω * H ω j = W2 i j ω * Ops.linear k1 W1 x j - c * (W2 i j ω * u ω j) :=
      fun ω => by rw [hstep]; ring
    have hi1 : Integrable (fun ω => W2 i j ω * Ops.linear k1 W1 x j) :=
      ((hW i j).integrable one_le_two).mul_const _
    have hi2 : Integrable (fun ω => W2 i j ω * u ω j) := (hW i j).integrable_mul (huL2 j)
    simp_rw [hsplit]
    rw [integral_sub hi1 (hi2.const_mul c), integral_const_mul, hinit j,
      entry_mul_backward_mean k2 s W2 dy i j (fun a => hW a j) (fun a h => horth a j h) (hvar j), hc]
    ring
  refine ⟨hinit, hcov, ?_, ?_⟩
  · -- if they were independent, E[W2_ij h'_j] = E[W2_ij] E[h'_j] = 0
    intro j hne hind
    have h0 : ∫ ω, W2 i j ω * H ω j = (∫ ω, W2 i j ω) * ∫ ω, H ω j :=
      hind.integral_fun_mul_eq_mul_integral (hW i j).aestronglyMeasurable (hHL2 j).aestronglyMeasurable
    rw [hcov j, hmean j, zero_mul] at h0
    apply hne
    have h1 : η1 * k1 ^ 2 * k2 * (∑ l, x l ^ 2) * s ^ 2 * dy i = 0 := by linarith
    have h2 : (η1 * k1 * k2 * s * dy i * ∑ l, x l ^ 2) * (k1 * s) = 0 := by
      rw [← h1]; ring
    rcases mul_eq_zero.1 h2 with h | h
    · exact h
    · rcases mul_eq_zero.1 h with h | h <;> simp [h]
  · -- the second step's forward mean through the init part of W2
    show ∫ ω, Ops.linear k2 (fun a j => W2 a j ω) (H ω) i = _
    have hint : ∀ j, Integrable (fun ω => W2 i j ω * H ω j) := fun j => (hW i j).integrable_mul (hHL2 j)
    simp only [linear_apply]
    rw [integral_mul_const, integral_finsetSum _ fun j _ => hint j]
    simp only [hcov, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring

/-! ### Sign of a rank-one gradient -/

lemma real_sign_mul (a b : ℝ) : Real.sign (a * b) = Real.sign a * Real.sign b := by
  rcases lt_trichotomy a 0 with ha | ha | ha <;> rcases lt_trichotomy b 0 with hb | hb | hb
  · rw [Real.sign_of_pos (mul_pos_of_neg_of_neg ha hb), Real.sign_of_neg ha, Real.sign_of_neg hb]; norm_num
  · simp [hb]
  · rw [Real.sign_of_neg (mul_neg_of_neg_of_pos ha hb), Real.sign_of_neg ha, Real.sign_of_pos hb]; norm_num
  · simp [ha]
  · simp [ha]
  · simp [ha]
  · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg ha hb), Real.sign_of_pos ha, Real.sign_of_neg hb]; norm_num
  · simp [hb]
  · rw [Real.sign_of_pos (mul_pos ha hb), Real.sign_of_pos ha, Real.sign_of_pos hb]; norm_num

lemma div_sqrt_sq_eq_sign (g : ℝ) : g / Real.sqrt (g ^ 2) = Real.sign g := by
  rw [Real.sqrt_sq_eq_abs]
  rcases lt_trichotomy g 0 with hg | hg | hg
  · rw [Real.sign_of_neg hg, abs_of_neg hg, div_neg, div_self hg.ne]
  · simp [hg]
  · rw [Real.sign_of_pos hg, abs_of_pos hg, div_self hg.ne']

lemma self_mul_real_sign' (r : ℝ) : Real.sign r * r = |r| := by
  rcases lt_trichotomy r 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]; ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]; ring

theorem sign_rank_one_action_identity_holds : sign_rank_one_action_identity := by
  intro m n k a b x i
  have hsx : ∀ y : Fin n → ℝ, Ops.linear k (fun i' j => Real.sign (a i' * b j)) y i
      = k * (Real.sign (a i) * ∑ j, Real.sign (b j) * y j) := by
    intro y
    simp only [linear_apply, real_sign_mul, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  refine ⟨fun j => real_sign_mul _ _, fun j => div_sqrt_sq_eq_sign _, hsx x, ?_⟩
  rw [hsx b]
  congr 2
  exact Finset.sum_congr rfl fun j _ => self_mul_real_sign' (b j)

theorem sign_rank_one_action_scaling_holds : sign_rank_one_action_scaling := by
  intro N f ξ hN
  rw [← Real.rpow_add hN]
  congr 1; ring

end TensorEngine
