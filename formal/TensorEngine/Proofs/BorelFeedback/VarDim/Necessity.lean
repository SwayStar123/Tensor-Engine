import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}

/-- The syntactic matrix uses and admissible direct input reads of a moment-free program. -/
structure Usage (C : Type) (M : ℕ) where
  skeleton : Program C M 0
  reads : ℕ → Finset ℕ
  causal : ∀ k, ∀ j ∈ reads k, j < k ∧ skeleton.outputClass j = skeleton.inputClass k

variable (U : Usage C M)

/-- An earlier opposite use. -/
def Usage.Opp (j k : ℕ) : Prop :=
  j < k ∧ cls U.skeleton.mat U.skeleton.tr j = oppClass U.skeleton.mat U.skeleton.tr k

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

/-- Read a predecessor in the chain, or use 1 at its head and 0 at inactive instructions. -/
def chainGate (chain : List ℕ) (k : ℕ) (u : Row k) : ℝ :=
  match chain with
  | [] => 0
  | a :: t =>
    if k = a then 1
    else (List.zip (a :: t) t).foldl (fun x e => if k = e.2 then eg u e.1 else x) 0

/-- The smooth gates of the necessity witness, on the given usage graph. -/
def chainProgram (chain : List ℕ) : Program C M 0 :=
  {U.skeleton with toProgram := {U.skeleton.toProgram with φ := fun k x => chainGate chain k x.1}}

/-- The class mean at the terminal instruction of the witness chain. -/
def chainMean (chain : List ℕ) (k : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  (chainProgram U chain).average .input n (U.skeleton.outputClass k)
    (fun x : Row (k+1) × Row 0 => x.1 (Fin.last k)) W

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

/-- Linear witness gates read only the specified predecessors and are Borel with polynomial growth. -/
lemma chain_regular (chain : List ℕ) (hchain : chain.IsChain fun a b => a ∈ U.reads b)
    (hnodup : chain.Nodup) :
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    MomentFreeRegular (chainProgram U chain) := by
  have hz : ∀ (l : List ℕ), l.IsChain (fun a b => a ∈ U.reads b) →
      ∀ e ∈ l.zip l.tail, e.1 ∈ U.reads e.2 := by
    intro l h
    induction l with
    | nil => simp
    | cons a l ih =>
      cases l with
      | nil => simp
      | cons b l =>
        intro e he
        change e ∈ (a, b) :: (b :: l).zip l at he
        rcases List.mem_cons.1 he with rfl | he
        · exact h.rel
        · exact ih h.tail e he
  have select (j : ℕ) :
      (∃ x, ∀ u t, (chainProgram U chain).gate j u t = x) ∨
      ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u t, (chainProgram U chain).gate j u t = u i := by
    let masked := U.skeleton.mask (U.skeleton.inputClass j) (k := j)
    have fold (l : List (ℕ × ℕ)) (hl : ∀ e ∈ l, e.1 ∈ U.reads e.2) (g : Row j → ℝ)
        (hg : (∃ x, ∀ u, g u = x) ∨ ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u, g u = u i) :
        (∃ x, ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = x) ∨
        ∃ i : Fin j, i.val ∈ U.reads j ∧
          ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = u i := by
      induction l generalizing g with
      | nil => exact hg
      | cons e l ih =>
        have ht : ∀ e ∈ l, e.1 ∈ U.reads e.2 := fun a ha => hl _ (List.mem_cons_of_mem _ ha)
        simp only [List.foldl_cons]
        apply ih ht
        by_cases hj : j = e.2
        · have he : e.1 ∈ U.reads j := by rw [hj]; exact hl e (by simp)
          have hc := U.causal j e.1 he
          exact Or.inr ⟨⟨e.1, hc.1⟩, he, fun u => by
            rw [if_pos hj]
            simp [eg, hc.1, masked, Program.mask, hc.2]⟩
        · simpa only [if_neg hj] using hg
    cases chain with
    | nil => exact Or.inl ⟨0, fun _ _ => rfl⟩
    | cons a l =>
      by_cases hj : j = a
      · exact Or.inl ⟨1, fun u t => by
          simp [Program.gate, chainProgram, TensorEngine.BorelFeedback.Program.input, chainGate, hj]⟩
      · obtain h | ⟨i, hi, h⟩ :=
          fold ((a :: l).zip l) (hz _ hchain) (fun _ => 0) (Or.inl ⟨0, fun _ => rfl⟩)
        · obtain ⟨x, hx⟩ := h
          exact Or.inl ⟨x, fun u t => by
            change chainGate (a :: l) j (masked u) = x
            simpa only [chainGate, if_neg hj] using hx u⟩
        · exact Or.inr ⟨i, hi, fun u t => by
            change chainGate (a :: l) j (masked u) = u i
            simpa only [chainGate, if_neg hj] using h u⟩
  refine ⟨?_, ?_, ?_⟩
  · intro j u v t h
    rcases select j with ⟨x, hx⟩ | ⟨i, hi, hx⟩
    · rw [hx, hx]
    · rw [hx, hx, h i hi]
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · simpa only [hx] using (measurable_const : Measurable (fun _ : Row j => x))
    · simpa only [hx] using measurable_pi_apply i
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · exact ⟨|x|, 0, fun u => by simp [hx]⟩
    · refine ⟨1, 1, fun u => ?_⟩
      simpa [hx] using
        (norm_le_pi_norm u i).trans (le_add_of_nonneg_left (zero_le_one (α := ℝ)))

/-- The witness lies inside the moment-free sufficient class at every edge parameter. -/
def ChainAdmissible (chain : List ℕ) (k : ℕ) : Prop :=
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    MomentFreeRegular (chainProgram U chain) ∧
    ∀ g, ConstantHyp (chainProgram U chain) ((chainProgram U chain).edgeScales g) (k+1)

lemma chain_admissible (chain : List ℕ) (k : ℕ)
    (hc : chain.IsChain fun a b => a ∈ U.reads b) (hn : chain.Nodup) :
    ChainAdmissible U chain k := by
  obtain ⟨hreads, hm, hp⟩ := chain_regular U chain hc hn
  refine ⟨hreads, ⟨hm, hp⟩, ?_⟩
  intro g
  let P := chainProgram U chain
  let p := P.edgeScales g
  let f : (a : ℕ) → Row a → ℝ := fun a u => P.gate a u 0
  have hf (a : ℕ) : P.freeze p a = f a := by
    funext u
    change P.gate a u (P.pop p a).θ = P.gate a u 0
    rw [Subsingleton.elim (P.pop p a).θ 0]
  have hg0 (a : ℕ) (u : Row a) (t : Row 0) : P.gate a u t = f a u := by
    rw [Subsingleton.elim t 0]
  have hfreeze : P.freeze p = f := funext hf
  refine ⟨⟨1, fun _ => one_ne_zero, rfl⟩, ⟨fun j => j.elim0, fun j => j.elim0⟩,
    ⟨?_, fun j => j.elim0⟩, ?_⟩
  · intro a ha
    change H1 (P.pop p a).law (P.pop p a).θ (fun x => P.gate a x.1 x.2)
    rw [show (fun x : Row a × Row 0 => P.gate a x.1 x.2) = (fun x => f a x.1) from
      funext fun x => hg0 a x.1 x.2]
    exact h1_parameterFree (hm a) (hp a) (P.pop p a).law (P.pop p a).θ
  · intro a ha hz
    let ν := (P.pop p a).law
    let R := resStar P.mat P.tr p.σ f ν
    have hν : ν = limLaw P.mat P.tr p.σ f p.γ a :=
      pop_law_of_frozen P p f (fun i _ => (hf i).symm)
    have hT : TestClass P.mat P.tr p.σ f p.γ (fun _ => PolyBounded) := polyClass hm hp
    have hmR : Measurable R := measurable_resStar hm
    have hInt : Integrable (fun u => R u ^ 2) ν := by
      simpa only [R, hν] using hT.integrable_resStar_sq (k := a) hm
    have hq : qStar P.mat P.tr p.σ f ν = 0 := by
      change qStar P.mat P.tr p.σ (P.freeze p) ν = 0 at hz
      rwa [hfreeze] at hz
    have hAE := resStar_ae_zero hInt hq
    refine ⟨1, one_pos, {u | R u ≠ 0}, (measurableSet_eq_fun hmR measurable_const).compl,
      ae_iff.mp hAE, ?_⟩
    intro u hu t _
    have hzero : R u = 0 := not_not.mp hu
    have hrel := sub_eq_zero.mp hzero
    change inp p.σ f a a u =
      ∑ j ∈ retained P.mat P.tr p.σ f ν (cls P.mat P.tr a),
        cStar P.mat P.tr p.σ f ν j * inp p.σ f a j u at hrel
    change P.gate a u t = ∑ j ∈ P.keep p a (cls P.mat P.tr a),
      P.coef p a j * (if h : j ≤ a then P.gate j (GenX.restrRow h u) t else 0)
    simp only [Program.keep, Program.coef, hfreeze, hg0]
    have hscale (j : ℕ) : p.σ j = 1 := rfl
    have hinp (j : ℕ) : inp p.σ f a j u =
        if h : j ≤ a then f j (GenX.restrRow h u) else 0 := by
      simp only [inp, hscale, one_mul] <;> rfl
    have hself : GenX.restrRow (le_rfl : a ≤ a) u = u := by
      funext i
      exact congrArg u (Fin.ext rfl)
    simpa only [hinp, dite_eq_left le_rfl, hself] using hrel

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

/-- Direct reuse on the same vector gives the exact scaled chi-square law of its class mean. -/
lemma direct_stein_mean {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k) (n : PosProfile C) :
    (matsLaw M (Width n)).map (chainMean U [r,k] k n) =
      (stdPi (n.1 (U.skeleton.inputClass k))).map (fun x =>
        √((n.1 (U.skeleton.inputClass k) : ℝ) / n.1 (U.skeleton.outputClass k)) *
          winAvg (n.1 (U.skeleton.inputClass k)) (fun i => x i ^ 2)) := by
  sorry

/-- Chi-square concentration on a divergent direct edge. -/
lemma direct_stein_divergence {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k)
    (n : ℕ → PosProfile C)
    (h : Tendsto (fun j => ((n j).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop)
    (hm : Tendsto (fun j => minDim (n j).1) atTop atTop) :
    ∀ B : ℝ, Tendsto (fun j => matsLaw M (Width (n j)) {W | chainMean U [r,k] k (n j) W ≤ B}) atTop (𝓝 0) := by
  intro B
  let Q := chainProgram U [r,k]
  let m := fun j => (n j).1 (U.skeleton.inputClass k)
  let γ := fun j => √((m j : ℝ) / (n j).1 (U.skeleton.outputClass k))
  have hγ : Tendsto γ atTop atTop := Real.tendsto_sqrt_atTop.comp h
  have hm' : Tendsto m atTop atTop :=
    tendsto_atTop_mono (fun j => minDim_le (n j).1 _) hm
  have hGate := (chain_regular U [r,k] (List.isChain_pair.2 hread) (by simp [hr.1.ne])).2.1
  have hmean (j : ℕ) : Measurable (chainMean U [r,k] k (n j)) := by
    have hX : GenX.Meas (Q.paddedWith .input (n j) (fun _ => none)) := by
      intro q a
      apply measurable_pi_iff.2
      intro i
      dsimp only [Program.paddedWith]
      split_ifs
      · have h0 : ∀ G : Fin q → Row a, Q.scalarsWith (n j) (fun _ => none) G = 0 :=
          fun _ => Subsingleton.elim _ _
        simp only [h0]
        exact measurable_const.mul ((hGate a).comp (measurable_pi_apply i))
      · exact measurable_const
    have hrun : Measurable (Q.run .input (n j) (k+1)) :=
      ClipMom.measurable_gvarsT (mat := Q.mat) (tr := Q.tr) hX _
    change Measurable (fun W => winAvg ((n j).1 (Q.outputClass k))
      fun i => Q.mask (Q.outputClass k) (Q.run .input (n j) (k+1) W i) (Fin.last k))
    have hc : Q.outputClass (Fin.last k) = Q.outputClass k := rfl
    simp only [Program.mask, hc, ite_true]
    exact measurable_winAvg _ fun i =>
      (measurable_pi_apply (Fin.last k)).comp ((measurable_pi_apply i).comp hrun)
  let ψ := fun x : ℝ => x ^ 2
  have hψ : MemLp ψ 2 (ProbabilityTheory.gaussianReal 0 1) := Limits.memLp_sq_gaussianReal 1
  have hμ : ∫ x, ψ x ∂ProbabilityTheory.gaussianReal 0 1 = 1 := by
    simpa [ψ] using integral_sq_gaussianReal_zero 1
  have hvar : ProbabilityTheory.variance ψ (ProbabilityTheory.gaussianReal 0 1) = 2 := by
    simpa [ψ] using Limits.variance_sq_gaussianReal 1
  have hbound : Tendsto (fun j => ENNReal.ofReal (8 / (m j : ℝ))) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero, Function.comp_apply] using ENNReal.tendsto_ofReal
      ((tendsto_const_div_atTop_nhds_zero_nat 8).comp hm')
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [tendsto_atTop.1 hγ (max 1 (2 * B))] with j hj
  let Y := fun x : Row (m j) => γ j * winAvg (m j) (fun i => ψ (x i))
  have hY : Measurable Y := measurable_const.mul
    (measurable_winAvg _ fun i => (measurable_pi_apply i).pow_const 2)
  have hmap : (matsLaw M (Width (n j))).map (chainMean U [r,k] k (n j)) =
      (stdPi (m j)).map Y := direct_stein_mean U hr hread (n j)
  have hset := congrArg (fun μ : Measure ℝ => μ (Set.Iic B)) hmap
  rw [Measure.map_apply (hmean j) measurableSet_Iic, Measure.map_apply hY measurableSet_Iic] at hset
  change (matsLaw M (Width (n j))) {W | chainMean U [r,k] k (n j) W ≤ B} =
    (stdPi (m j)) {x | γ j * winAvg (m j) (fun i => ψ (x i)) ≤ B} at hset
  rw [hset]
  have hγpos : 0 < γ j := zero_lt_one.trans_le ((le_max_left _ _).trans hj)
  have hB : B ≤ γ j / 2 := by linarith [(le_max_right 1 (2 * B)).trans hj]
  refine (measure_mono (t := {x | (1/2 : ℝ) ≤ |(∑ i, ψ (x i)) / (m j : ℝ) - 1|}) ?_).trans ?_
  · intro x hx
    change γ j * winAvg (m j) (fun i => ψ (x i)) ≤ B at hx
    have hav : winAvg (m j) (fun i => ψ (x i)) ≤ B / γ j :=
      (le_div_iff₀ hγpos).2 (by simpa only [mul_comm] using hx)
    have hhalf : B / γ j ≤ 1/2 := (div_le_iff₀ hγpos).2 (by linarith)
    have ha := hav.trans hhalf
    rw [winAvg_self, ← div_eq_inv_mul] at ha
    change (1/2 : ℝ) ≤ |(∑ i, ψ (x i)) / (m j : ℝ) - 1|
    exact le_abs.mpr (Or.inr (by linarith))
  · have hlln := Limits.lln_pi (ProbabilityTheory.gaussianReal 0 1) hψ
      ((n j).2 (U.skeleton.inputClass k)) (show 0 < (1/2 : ℝ) by norm_num)
    rw [hμ, hvar] at hlln
    refine hlln.trans_eq ?_
    congr 1
    ring

/-- The bounded cosine test, evaluated in the final active window of a direct reuse. -/
def directCos (r k : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  (chainProgram U [r,k]).average .input n (U.skeleton.outputClass k)
    (fun x : Row (k+1) × Row 0 => Real.cos (x.1 (Fin.last k))) W

/-- The two cosine phase subsequences have different limiting empirical means. -/
def CosOscillates {r k : ℕ} (n : ℕ → PosProfile C) : Prop :=
  ∀ (left right : ℕ → ℕ), StrictMono left → StrictMono right →
    let γ := fun j => √(((n j).1 (U.skeleton.inputClass k) : ℝ) / (n j).1 (U.skeleton.outputClass k))
    Tendsto (fun j => Real.cos (γ (left j))) atTop (𝓝 1) →
    Tendsto (fun j => Real.cos (γ (right j))) atTop (𝓝 (-1)) →
      Tendsto (fun j => ∫ W, directCos U r k (n (left j)) W ∂matsLaw M (Width (n (left j)))) atTop
        (𝓝 (Real.exp (-1/2))) ∧
      Tendsto (fun j => ∫ W, directCos U r k (n (right j)) W ∂matsLaw M (Width (n (right j)))) atTop
        (𝓝 (-Real.exp (-1/2)))

/-- Chi-square phase concentration and projected Gaussian moments give the two bounded-test limits. -/
lemma direct_stein_cos {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k)
    (n : ℕ → PosProfile C)
    (h : Tendsto (fun j => ((n j).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop)
    (hm : Tendsto (fun j => minDim (n j).1) atTop atTop) : CosOscillates U (r := r) (k := k) n := by
  sorry

/-- P449 7.1-Nec(1): explicit linear witness with a divergent mean on every divergent direct-edge schedule. -/
theorem vardim_stein_direct_necessity {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k) :
    ChainAdmissible U [r,k] k ∧
    (∀ n : PosProfile C, (matsLaw M (Width n)).map (chainMean U [r,k] k n) =
      (stdPi (n.1 (U.skeleton.inputClass k))).map (fun x =>
        √((n.1 (U.skeleton.inputClass k) : ℝ) / n.1 (U.skeleton.outputClass k)) *
          winAvg (n.1 (U.skeleton.inputClass k)) (fun i => x i ^ 2))) ∧
    (∀ n, Tendsto (fun j => ((n j : PosProfile C).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop →
      Tendsto (fun j => minDim (n j).1) atTop atTop →
      (∀ B : ℝ, Tendsto (fun j => matsLaw M (Width (n j)) {W | chainMean U [r,k] k (n j) W ≤ B}) atTop (𝓝 0)) ∧
      CosOscillates U (r := r) (k := k) n) :=
  ⟨chain_admissible U _ _ (List.isChain_pair.2 hread) (by simp [hr.1.ne]), direct_stein_mean U hr hread, fun n h hm =>
    ⟨direct_stein_divergence U hr hread n h hm, direct_stein_cos U hr hread n h hm⟩⟩

end TensorEngine.BorelFeedback.VarDim
