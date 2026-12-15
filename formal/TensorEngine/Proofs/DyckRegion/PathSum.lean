import TensorEngine.Proofs.DyckRegion.Unfold

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

variable {C : Type} {M L : ℕ}
variable (U : Usage C M L)

/-- The Stein ratio `γ_j = √(n_{input class} / n_{output class})` of an instruction. -/
def Usage.edgeRatio (j : ℕ) (n : PosProfile C) : ℝ :=
  √((n.1 (U.skeleton.inputClass j) : ℝ) / n.1 (U.skeleton.outputClass j))

/-- The weight of a derivation: the product of the ratios at its closing instructions. -/
def Derivation.weight {k r : ℕ} (D : Derivation U k r) (n : PosProfile C) : ℝ :=
  (D.right.map fun j => U.edgeRatio j n).prod

/-- The tree sum `M̄_k` of a return `k` against the earlier opposite use `r`. -/
def Usage.refocusSum (n : PosProfile C) (k r : ℕ) : ℝ :=
  ∑ T : Refocusing U k r, T.monomial U n

/-- The sum of `Π M̄_{s_l}` over the chains of `L` returns `s_1 < … < s_L = v` linked through reads of
their partners, `t ∈ in(t(s_1))` and `s_{l-1} ∈ in(t(s_l))`; for `L = 0` the single point `v = t`. -/
def Usage.pathTerm (n : PosProfile C) (t : ℕ) : ℕ → ℕ → ℝ
  | 0, v => if v = t then 1 else 0
  | L + 1, v => ∑ r ∈ U.partners v, U.refocusSum n v r * ∑ w ∈ U.reads r, pathTerm n t L w

/-- The path weight `S_t(v)`: the sum over all chains from the first use `t` to `v`. -/
def Usage.pathWeight (n : PosProfile C) (t v : ℕ) : ℝ :=
  ∑ L ∈ range (v + 1), U.pathTerm n t L v

lemma Derivation.weight_leaf {k r : ℕ} (h : r ∈ U.reads k) (n : PosProfile C) :
    (Derivation.leaf h).weight U n = 1 := by
  simp [Derivation.weight, Derivation.right]

lemma Derivation.weight_node {k r s t : ℕ} (hs : s ∈ U.reads k) (ho : U.Opp t s)
    (D₁ : Derivation U s t) (D₂ : Derivation U t r) (n : PosProfile C) :
    (Derivation.node hs ho D₁ D₂).weight U n = U.edgeRatio s n * D₁.weight U n * D₂.weight U n := by
  simp only [Derivation.weight, Derivation.right, List.map_append, List.map_singleton,
    List.prod_append, List.prod_singleton]
  ring

lemma Refocusing.monomial_eq {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) :
    T.monomial U n = U.edgeRatio k n * T.derive.weight U n := by
  simp only [Refocusing.monomial, Refocusing.right, Derivation.weight, Usage.edgeRatio,
    List.map_append, List.map_singleton, List.prod_append, List.prod_singleton]
  ring

lemma Usage.edgeRatio_pos (j : ℕ) (n : PosProfile C) : 0 < U.edgeRatio j n :=
  Real.sqrt_pos.2 (div_pos (Nat.cast_pos.2 (n.2 _)) (Nat.cast_pos.2 (n.2 _)))

lemma Derivation.weight_pos {k r : ℕ} (D : Derivation U k r) (n : PosProfile C) : 0 < D.weight U n := by
  apply List.prod_pos
  intro x hx
  obtain ⟨j,_,rfl⟩ := List.mem_map.1 hx
  exact U.edgeRatio_pos j n

lemma Refocusing.monomial_pos {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) :
    0 < T.monomial U n := by
  rw [T.monomial_eq]
  exact mul_pos (U.edgeRatio_pos k n) (T.derive.weight_pos U n)

/-- With the root in place, refocusing trees are derivations. -/
def Refocusing.equiv {k r : ℕ} (h : U.Opp r k) : Refocusing U k r ≃ Derivation U k r where
  toFun := Refocusing.derive
  invFun D := ⟨h, D⟩
  left_inv _ := rfl
  right_inv _ := rfl

lemma sum_refocusing {k r : ℕ} (h : U.Opp r k) (n : PosProfile C) :
    ∑ T : Refocusing U k r, T.monomial U n = U.edgeRatio k n * ∑ D : Derivation U k r, D.weight U n := by
  rw [mul_sum]
  exact Fintype.sum_equiv (Refocusing.equiv U h) _ _ fun T => T.monomial_eq U n

lemma Usage.pathTerm_eq_zero (n : PosProfile C) (t : ℕ) :
    ∀ L v, v < L → U.pathTerm n t L v = 0 := by
  intro L
  induction L with
  | zero =>
    intro v hv
    omega
  | succ L ih =>
    intro v hv
    refine sum_eq_zero fun r hr => ?_
    have hrv := mem_range.1 (mem_filter.1 hr).1
    rw [sum_eq_zero fun w hw => ih w ((U.causal r w hw).1.trans (hrv.trans_le (Nat.lt_succ_iff.1 hv))),
      mul_zero]

lemma Usage.pathWeight_rec (n : PosProfile C) (t v : ℕ) :
    U.pathWeight n t v = (if v = t then 1 else 0) +
      ∑ r ∈ U.partners v, U.refocusSum n v r * ∑ w ∈ U.reads r, U.pathWeight n t w := by
  have hw : ∀ r ∈ U.partners v, ∀ w ∈ U.reads r,
      ∑ L ∈ range v, U.pathTerm n t L w = U.pathWeight n t w := by
    intro r hr w hw
    have hrv := mem_range.1 (mem_filter.1 hr).1
    have hwr := (U.causal r w hw).1
    refine (Finset.sum_subset (range_subset_range.2 (by omega)) fun L hL hn => ?_).symm
    exact U.pathTerm_eq_zero n t L w (by simpa using hn)
  rw [Usage.pathWeight, sum_range_succ' _ v, add_comm]
  congr 1
  simp only [Usage.pathTerm]
  rw [sum_comm]
  refine sum_congr rfl fun r hr => ?_
  rw [← mul_sum, sum_comm]
  exact congrArg _ (sum_congr rfl fun w hw' => hw r hr w hw')

lemma sum_derivation (n : PosProfile C) (t k : ℕ) :
    ∑ D : Derivation U k t, D.weight U n = ∑ v ∈ U.reads k, U.pathWeight n t v := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    rw [← (Derivation.unfoldEquiv U k t).symm.sum_comp, Fintype.sum_sum_type]
    have hnode : ∀ (s : U.reads k) (t' : U.partners s.1) (D₁ : Derivation U s.1 t'.1)
        (D₂ : Derivation U t'.1 t),
        ((Derivation.unfoldEquiv U k t).symm (Sum.inr ⟨s, t', D₁, D₂⟩)).weight U n =
          U.edgeRatio s.1 n * D₁.weight U n * D₂.weight U n := fun s t' D₁ D₂ =>
      Derivation.weight_node U s.2 ((U.mem_partners).1 t'.2) D₁ D₂ n
    have hleaf : ∑ h : PLift (t ∈ U.reads k),
        ((Derivation.unfoldEquiv U k t).symm (Sum.inl h)).weight U n =
          if t ∈ U.reads k then 1 else 0 := by
      by_cases h : t ∈ U.reads k
      · simp [h, Derivation.unfoldEquiv, Derivation.weight_leaf]
      · simp [h]
    have hpair : ∀ (s : U.reads k) (t' : U.partners s.1),
        ∑ D : Derivation U s.1 t'.1 × Derivation U t'.1 t,
          ((Derivation.unfoldEquiv U k t).symm (Sum.inr ⟨s, t', D⟩)).weight U n =
        U.refocusSum n s.1 t'.1 * ∑ w ∈ U.reads t'.1, U.pathWeight n t w := by
      intro s t'
      have ho := (U.mem_partners).1 t'.2
      have hts := ho.1.trans (U.causal k s.1 s.2).1
      calc ∑ D : Derivation U s.1 t'.1 × Derivation U t'.1 t,
            ((Derivation.unfoldEquiv U k t).symm (Sum.inr ⟨s, t', D⟩)).weight U n
          = ∑ D : Derivation U s.1 t'.1 × Derivation U t'.1 t,
            U.edgeRatio s.1 n * D.1.weight U n * D.2.weight U n :=
            sum_congr rfl fun D _ => hnode s t' D.1 D.2
        _ = (U.edgeRatio s.1 n * ∑ D₁ : Derivation U s.1 t'.1, D₁.weight U n) *
            ∑ D₂ : Derivation U t'.1 t, D₂.weight U n := by
            rw [Fintype.sum_prod_type, Finset.mul_sum _ _ (U.edgeRatio s.1 n), sum_mul_sum]
        _ = _ := by
            rw [← sum_refocusing U ho n, ← ih t'.1 hts]
            rfl
    have hin : ∀ s : U.reads k,
        ∑ t' : U.partners s.1, U.refocusSum n s.1 t'.1 * ∑ w ∈ U.reads t'.1, U.pathWeight n t w =
          ∑ r ∈ U.partners s.1, U.refocusSum n s.1 r * ∑ w ∈ U.reads r, U.pathWeight n t w :=
      fun s => Finset.sum_coe_sort (U.partners s.1)
        (fun r => U.refocusSum n s.1 r * ∑ w ∈ U.reads r, U.pathWeight n t w)
    rw [hleaf]
    simp only [Fintype.sum_sigma, hpair, hin]
    rw [Finset.sum_coe_sort (U.reads k) (fun s =>
      ∑ r ∈ U.partners s, U.refocusSum n s r * ∑ w ∈ U.reads r, U.pathWeight n t w),
      sum_congr rfl fun v _ => U.pathWeight_rec n t v, sum_add_distrib, sum_ite_eq']

/-- Lemma 1 (tree identity): the path weights from the first use `t` of a return `k` sum, with the
closing ratio of `k`, to the tree sum `M̄_k`. -/
theorem refocusing_path_sum {t k : ℕ} (h : U.Opp t k) (n : PosProfile C) :
    U.edgeRatio k n * ∑ v ∈ U.reads k, U.pathWeight n t v = ∑ T : Refocusing U k t, T.monomial U n := by
  rw [sum_refocusing U h n, sum_derivation U n t k]

end TensorEngine.BorelFeedback.VarDim
