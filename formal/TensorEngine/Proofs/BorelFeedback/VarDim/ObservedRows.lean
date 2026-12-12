import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C)

/-- Class rows at active indices, together with their scalar parameters. -/
def Program.observe {k : ℕ} (n : PosProfile C) (W : Draw M n) (i : Fin (Width n)) : Row k × Row L :=
  (P.mask c (P.run v n k W i), P.parameters v n k W)

/-- Uniform null-set avoidance, with the constant outside the quantifier over tests. -/
def ZeroStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ (∀ᶠ n in F, ∀ N : Set (Row K), MeasurableSet N → μ N = 0 →
    matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
      (Program.observe P v c (k := K) n W i).1 ∈ N} ≤ A / (minDim n.1 : ℝ≥0∞) ^ s)

variable {P v c} {k : ℕ}

/-- A compact family of local support certificates has one bound for the common null sets. -/
lemma zero_stable_cover {α : Type*} [TopologicalSpace α] {G : Set α} {B : Set (PosProfile C)}
    {r : PosProfile C → α} {μ : α → Measure (Row k)} {ν : Measure (Row k)}
    (hG : IsCompact G) (hr : ∀ n ∈ B, r n ∈ G)
    (hA : ∀ a ∈ G, μ a ≪ ν)
    (hl : ∀ a ∈ G, ZeroStable P v c k (comap r (𝓝 a)) (μ a)) :
    ZeroStable P v c k (Filter.principal B) ν := by
  classical
  intro s
  let Bad (n : PosProfile C) (N : Set (Row k)) :=
    {W | ∃ i : Fin (Width n), i.val < n.1 c ∧ (Program.observe P v c (k := k) n W i).1 ∈ N}
  have hloc (a : G) : ∃ U : Set α, IsOpen U ∧ a.val ∈ U ∧
      ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ ∀ n, r n ∈ U →
        ∀ N : Set (Row k), MeasurableSet N → ν N = 0 →
          matsLaw M (Width n) (Bad n N) ≤ A / (minDim n.1 : ℝ≥0∞) ^ s := by
    obtain ⟨A,hA',ht⟩ := hl a.val a.property s
    obtain ⟨U,hU,hsub⟩ := mem_comap.1 ht
    refine ⟨interior U,isOpen_interior,mem_interior_iff_mem_nhds.2 hU,A,hA',?_⟩
    intro n hn N hN hzero
    have hh := hsub (show n ∈ r ⁻¹' U from interior_subset (s := U) hn)
    exact hh N hN (hA a.val a.property hzero)
  choose U hU hUa A hA' htail using hloc
  have hcover : G ⊆ ⋃ a : G, U a := fun a ha => Set.mem_iUnion.2 ⟨⟨a,ha⟩,hUa ⟨a,ha⟩⟩
  obtain ⟨J,hJ⟩ := hG.elim_finite_subcover U hU hcover
  refine ⟨∑ a ∈ J, A a, ENNReal.sum_ne_top.2 (fun a _ => hA' a), Filter.mem_principal.2 ?_⟩
  intro n hn N hN hzero
  obtain ⟨a,ha,hnU⟩ := Set.mem_iUnion₂.1 (hJ (hr n hn))
  exact (htail a n hnU N hN hzero).trans
    (ENNReal.div_le_div_right (Finset.single_le_sum (f := A) (fun a _ => bot_le) ha) _)

end TensorEngine.BorelFeedback.VarDim
