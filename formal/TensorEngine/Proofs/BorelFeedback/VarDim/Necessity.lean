import TensorEngine.Proofs.BorelFeedback.VarDim.DirectNecessity
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}

variable (U : Usage C M)

/-- The support recursion is represented by its finite derivation trees. -/
inductive Derivation (U : Usage C M) : ℕ → ℕ → Type
  | leaf {k r} : r ∈ U.reads k → Derivation U k r
  | node {k r s t} : s ∈ U.reads k → U.Opp t s →
      Derivation U s t → Derivation U t r → Derivation U k r

/-- A rooted refocusing tree closes an opposite use reached by a derivation. -/
structure Refocusing (k r : ℕ) where
  root : U.Opp r k
  derive : Derivation U k r

/-- The chronological instruction chain of a derivation. -/
def Derivation.chain {k r : ℕ} : Derivation U k r → List ℕ
  | .leaf _ => [r]
  | .node (s := s) _ _ T₁ T₂ => T₂.chain ++ T₁.chain ++ [s]

/-- The right ends of the Dyck pairs in the derivation. -/
def Derivation.right {k r : ℕ} : Derivation U k r → List ℕ
  | .leaf _ => []
  | .node (s := s) _ _ T₁ T₂ => T₂.right ++ T₁.right ++ [s]

/-- The chain including the final root instruction. -/
def Refocusing.chain {k r : ℕ} (T : Refocusing U k r) : List ℕ := T.derive.chain ++ [k]

/-- The closing instructions including the root. -/
def Refocusing.right {k r : ℕ} (T : Refocusing U k r) : List ℕ := T.derive.right ++ [k]

/-- The signed input/output multiplicity of a class in the refocusing monomial. -/
def Refocusing.exponent {k r : ℕ} (T : Refocusing U k r) (a : C) : ℤ :=
  ((T.right.filter fun j => U.skeleton.inputClass j == a).length : ℤ) -
    (T.right.filter fun j => U.skeleton.outputClass j == a).length

/-- Product of actual cross ratios over the closing instructions. -/
def Refocusing.monomial {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) : ℝ :=
  (T.right.map fun j => √((n.1 (U.skeleton.inputClass j) : ℝ) / n.1 (U.skeleton.outputClass j))).prod

/-- Tightness of all finite-width marginals of a schedule. -/
def ScheduleTight (n : ℕ → PosProfile C) (x : ∀ j, Draw M (n j) → ℝ) : Prop :=
  ∀ ε : ℝ≥0∞, 0 < ε → ∃ B : ℝ, ∀ j, matsLaw M (Width (n j)) {W | B < |x j W|} ≤ ε

/-- The Dyck list is strictly increasing, and each consecutive pair is a direct syntactic read. -/
lemma refocusing_chain_order {k r : ℕ} (T : Refocusing U k r) :
    T.chain.Pairwise (· < ·) ∧ T.chain.length = 2 * T.right.length ∧
      T.chain.IsChain (fun a b => a ∈ U.reads b) := by
  have aux {b a : ℕ} (D : Derivation U b a) :
      D.chain.head? = some a ∧ D.chain.length = 2 * D.right.length + 1 ∧
        (D.chain ++ [b]).IsChain (fun x y => x ∈ U.reads y) := by
    induction D with
    | leaf h => simpa [Derivation.chain, Derivation.right, List.isChain_pair] using h
    | @node b a s t hs _ D₁ D₂ ih₁ ih₂ =>
      obtain ⟨hh₁, hl₁, hc₁⟩ := ih₁
      obtain ⟨hh₂, hl₂, hc₂⟩ := ih₂
      refine ⟨by simp [Derivation.chain, hh₂], ?_, ?_⟩
      · simp only [Derivation.chain, Derivation.right, List.length_append, List.length_singleton]
        omega
      · have hj : ((D₂.chain ++ D₁.chain) ++ [s]).IsChain (fun x y => x ∈ U.reads y) := by
          rw [List.append_assoc]
          cases he : D₁.chain with
          | nil => simp [he] at hh₁
          | cons x xs =>
            have hx : x = t := by simpa [he] using hh₁
            subst x
            simpa only [List.append_assoc, List.cons_append, List.nil_append] using
              (List.IsChain.append_overlap (l₂ := [t]) (l₃ := xs ++ [s]) hc₂
                (by simpa [he] using hc₁) (by simp))
        have hlink : ∀ x ∈ ((D₂.chain ++ D₁.chain) ++ [s]).getLast?,
            ∀ y ∈ ([b] : List ℕ).head?, x ∈ U.reads y := by
          simpa using hs
        simpa only [Derivation.chain, List.append_assoc] using
          (hj.append (List.IsChain.singleton b) hlink)
  obtain ⟨_, hl, hc⟩ := aux T.derive
  have ho : T.chain.IsChain (· < ·) :=
    hc.imp fun a b h => (U.causal b a h).1
  refine ⟨List.isChain_iff_pairwise.1 ho, ?_, hc⟩
  simp only [Refocusing.chain, Refocusing.right, List.length_append, List.length_singleton]
  omega

/-- Nonnegative Wick terms include the Dyck pairing contributing exactly the refocusing monomial. -/
lemma refocusing_wick {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) :
    Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n) := by
  sorry

/-- Gaussian polynomial hypercontractivity plus Paley–Zygmund gives the uniform lower tail. -/
lemma refocusing_lower_tail {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C)
    (hm : Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n)) :
    (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width n) {W | Refocusing.monomial U T n / 2 ≤ |chainMean U T.chain k n W|} := by
  sorry

/-- An unbounded monomial and its positive lower tail rule out tightness, not moving-centre tracking. -/
lemma refocusing_not_tight {k r : ℕ} (T : Refocusing U k r) (n : ℕ → PosProfile C)
    (hm : Tendsto (fun j => Refocusing.monomial U T (n j)) atTop atTop)
    (hl : ∀ j, (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width (n j)) {W | Refocusing.monomial U T (n j) / 2 ≤ |chainMean U T.chain k (n j) W|}) :
    ¬ ScheduleTight n (fun j => chainMean U T.chain k (n j)) := by
  intro ht
  let d : ℝ≥0∞ := 1 / (16 * 9 ^ (2*T.right.length-1))
  have hd : 0 < d := ENNReal.div_pos one_ne_zero (by
    apply ENNReal.mul_ne_top (by norm_num)
    exact ENNReal.pow_ne_top (by norm_num))
  obtain ⟨B, hB⟩ := ht (d / 2) (ENNReal.div_pos hd.ne' (by norm_num))
  obtain ⟨j, hj⟩ := (tendsto_atTop.1 hm (2 * B + 1)).exists
  have hsub : {W | Refocusing.monomial U T (n j) / 2 ≤ |chainMean U T.chain k (n j) W|} ⊆
      {W | B < |chainMean U T.chain k (n j) W|} := by
    intro W hW
    simp only [Set.mem_setOf_eq] at hW ⊢
    linarith
  have hb : d ≤ d / 2 := (hl j).trans ((measure_mono hsub).trans (hB j))
  have hfin : d ≠ ⊤ := by
    unfold d
    exact ENNReal.div_ne_top (by norm_num) (by positivity)
  exact (not_lt_of_ge hb) (ENNReal.half_lt_self hd.ne' hfin)

/-- Grow one width quadratically and all others linearly. -/
def wideClass (a : C) (j : ℕ) : PosProfile C :=
  ⟨fun x => if x = a then (j+1)^2 else j+1,
    fun x => by
      change 0 < (if x = a then (j+1)^2 else j+1)
      split_ifs <;> positivity⟩

/-- The one-class growing schedule realizes the exponent, even when the root edge is a self-loop. -/
lemma refocusing_exponent_schedule {k r : ℕ} (T : Refocusing U k r) (a : C)
    (ha : 0 < Refocusing.exponent U T a) : Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop := by
  have h : ∀ j (l : List ℕ),
      (l.map fun i => √(((wideClass a j).1 (U.skeleton.inputClass i) : ℝ) /
        (wideClass a j).1 (U.skeleton.outputClass i))).prod =
        √((j : ℝ) + 1) ^ (((l.filter fun i => U.skeleton.inputClass i == a).length : ℤ) -
          (l.filter fun i => U.skeleton.outputClass i == a).length) := by
    intro j l
    let x := √((j : ℝ) + 1)
    have hx : 0 < x := Real.sqrt_pos.2 (by positivity)
    have hxx : x ^ 2 = (j : ℝ) + 1 := Real.sq_sqrt (by positivity)
    have hw (c : C) : ((wideClass a j).1 c : ℝ) = if c = a then (x ^ 2) ^ 2 else x ^ 2 := by
      simp [wideClass, hxx, Nat.cast_ite]
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.map_cons, List.prod_cons, ih, hw, hw]
      change _ * x ^ _ = x ^ _
      simp only [List.filter_cons, beq_iff_eq]
      have hx2 : x ^ 2 ≠ 0 := pow_ne_zero _ hx.ne'
      by_cases hi : U.skeleton.inputClass i = a
      · by_cases ho : U.skeleton.outputClass i = a
        · simp only [hi, ho, if_true, div_self (pow_ne_zero _ hx2), Real.sqrt_one, one_mul,
            List.length_cons, Nat.cast_add, Nat.cast_one]
          congr 1
          omega
        · simp only [hi, ho, if_true, if_false, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [pow_two (x ^ 2), mul_div_cancel_right₀ _ hx2, Real.sqrt_sq_eq_abs, abs_of_pos hx]
          nth_rewrite 1 [← zpow_one x]
          rw [← zpow_add₀ hx.ne']
          congr 1
          omega
      · by_cases ho : U.skeleton.outputClass i = a
        · simp only [hi, ho, if_true, if_false, List.length_cons, Nat.cast_add, Nat.cast_one]
          rw [show x ^ 2 / (x ^ 2) ^ 2 = (x ^ 2)⁻¹ by field_simp, Real.sqrt_inv,
            Real.sqrt_sq_eq_abs, abs_of_pos hx, ← zpow_neg_one, ← zpow_add₀ hx.ne']
          congr 1
          omega
        · simp [hi, ho, hx2]
  simp only [Refocusing.monomial, h]
  exact (tendsto_zpow_atTop_atTop ha).comp
    (Real.tendsto_sqrt_atTop.comp
      (tendsto_atTop_mono (fun j : ℕ => le_add_of_nonneg_right (zero_le_one (α := ℝ)))
        tendsto_natCast_atTop_atTop))

/-- Only a distinct endpoint is needed to deduce divergence of the edge ratio itself. -/
lemma distinct_edge_schedule (a b : C) (hab : a ≠ b) :
    Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop := by
  apply tendsto_atTop_mono (fun j => ?_) (tendsto_natCast_atTop_atTop (R := ℝ))
  simp only [wideClass, ite_true, if_neg hab.symm, Nat.cast_pow, Nat.cast_add, Nat.cast_one]
  rw [pow_two, mul_div_cancel_right₀ _ (by positivity : (j : ℝ) + 1 ≠ 0)]
  linarith

/-- P449 7.1-Nec(2): monomial obstruction for all trees; the per-edge ratio conclusion requires distinct endpoints. -/
theorem vardim_stein_monomial_necessity {k r : ℕ} (T : Refocusing U k r) :
    ChainAdmissible U T.chain k ∧
    (∀ n : PosProfile C, Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n)) ∧
    (∀ n : PosProfile C, (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width n) {W | Refocusing.monomial U T n / 2 ≤ |chainMean U T.chain k n W|}) ∧
    (∀ n, Tendsto (fun j => Refocusing.monomial U T (n j)) atTop atTop →
      ¬ ScheduleTight n (fun j => chainMean U T.chain k (n j))) ∧
    (∀ a, 0 < Refocusing.exponent U T a →
      Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop) ∧
    (∀ a b, U.skeleton.edge k = (a,b) → a ≠ b → 0 < Refocusing.exponent U T a →
      Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop ∧
      ¬ ScheduleTight (wideClass a) (fun j => chainMean U T.chain k (wideClass a j))) := by
  have hw := refocusing_wick U T
  have hl := fun n => refocusing_lower_tail U T n (hw n)
  have hn := fun n hm => refocusing_not_tight U T n hm (fun j => hl (n j))
  have he := refocusing_exponent_schedule U T
  obtain ⟨ho, _, hc⟩ := refocusing_chain_order U T
  exact ⟨chain_admissible U _ _ hc ho.nodup, hw, hl, hn, he, fun a b _ hab ha => ⟨distinct_edge_schedule a b hab, hn (wideClass a) (he a ha)⟩⟩

end TensorEngine.BorelFeedback.VarDim
