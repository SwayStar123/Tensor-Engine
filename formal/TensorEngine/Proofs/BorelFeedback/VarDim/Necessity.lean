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
  sorry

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
  sorry

/-- Grow one width quadratically and all others linearly. -/
def wideClass (a : C) (j : ℕ) : PosProfile C :=
  ⟨fun x => if x = a then (j+1)^2 else j+1,
    fun x => by
      change 0 < (if x = a then (j+1)^2 else j+1)
      split_ifs <;> positivity⟩

/-- The one-class growing schedule realizes the exponent, even when the root edge is a self-loop. -/
lemma refocusing_exponent_schedule {k r : ℕ} (T : Refocusing U k r) (a : C)
    (ha : 0 < Refocusing.exponent U T a) : Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop := by
  sorry

/-- Only a distinct endpoint is needed to deduce divergence of the edge ratio itself. -/
lemma distinct_edge_schedule (a b : C) (hab : a ≠ b) :
    Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop := by
  apply tendsto_atTop_mono (fun j => ?_) (tendsto_natCast_atTop_atTop (R := ℝ))
  simp only [wideClass, if_pos rfl, if_neg hab.symm, Nat.cast_pow, Nat.cast_add, Nat.cast_one]
  rw [pow_two, mul_div_cancel_right₀ _ (by positivity : (j : ℝ) + 1 ≠ 0)]
  linarith

/-- Linear witness gates read only the specified predecessors and are Borel with polynomial growth. -/
lemma chain_regular (chain : List ℕ) (hchain : chain.IsChain fun a b => a ∈ U.reads b)
    (hnodup : chain.Nodup) :
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    MomentFreeRegular (chainProgram U chain) := by
  sorry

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
  refine ⟨hreads, ⟨hm, hp⟩, fun g => moment_free_constant _ _ (fun i _ => hm i) (fun i _ => hp i) ?_⟩
  exact ⟨1, fun _ => one_ne_zero, rfl⟩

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
  sorry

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
