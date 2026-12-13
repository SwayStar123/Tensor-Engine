import TensorEngine.Proofs.BorelFeedback.PopulationRetained

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L}

/-- The executed input at instruction k satisfies its limit relation. -/
def Program.ExactAt (P : Program M L) {n K : ℕ} (G : Fin n → Row K) (k : ℕ) : Prop :=
  GenX.xin P.X G k = ∑ a ∈ P.same k, P.coef k a • GenX.xin P.X G a

/-- The executed inputs satisfy every zero-pivot relation with the limit coefficients. -/
def Program.execExact (P : Program M L) {n K : ℕ} (G : Fin n → Row K) : Prop :=
  ∀ k < K, P.pivot k = 0 → P.ExactAt G k

/-- Parameter-free polynomially bounded Borel functions of the positive-pivot coordinates concentrate at rate. -/
def Program.PRate (P : Program M L) (K : ℕ) : Prop :=
  ∀ g : Row (Fintype.card ↑(P.pos K)) → ℝ, Measurable g → PolyBounded g →
    TestRate P (fun _ => Set.univ) (fun x : Row K × Row L => g (pick (P.pos K) x.1))

/-- The limit-coefficient combination of the earlier coordinates of a row. -/
def Program.regressed (P : Program M L) (k : ℕ) {d : ℕ} (u : Row d) : ℝ :=
  ∑ a ∈ P.same k, P.coef k a * eg u a

lemma pivot_nonneg (P : Program M L) (k : ℕ) : 0 ≤ P.pivot k :=
  integral_nonneg fun _ => sq_nonneg _

lemma pivot_eq_zero_of_not_pos (P : Program M L) (k : ℕ) (h : ¬ 0 < P.pivot k) : P.pivot k = 0 :=
  le_antisymm (not_lt.1 h) (pivot_nonneg P k)

/-- A retained input is an earlier positive-pivot input of the same class. -/
lemma mem_same_iff (h : Standing P K) {k a : ℕ} (hk : k < K) :
    a ∈ P.same k ↔ a < k ∧ cls P.mat P.tr a = cls P.mat P.tr k ∧ 0 < P.pivot a :=
  mem_retained_population h hk

/-- A relation among executed same-class inputs is the same relation among their G-var coordinates. -/
lemma run_coord_of_comb (h : Standing P K) {n : ℕ} (W : Idx M n → ℝ) {k : ℕ} (hk : k < K) (b : ℕ → ℝ)
    (hex : GenX.xin P.X (P.run n K W) k = ∑ a ∈ P.same k, b a • GenX.xin P.X (P.run n K W) a)
    (i : Fin n) :
    eg (P.run n K W i) k = ∑ a ∈ P.same k, b a * eg (P.run n K W i) a := by
  have hmem : ∀ {a : ℕ}, a ∈ P.same k → a < k ∧ cls P.mat P.tr a = cls P.mat P.tr k ∧ 0 < P.pivot a :=
    fun ha => (mem_same_iff h hk).1 ha
  let β : ℕ → ℝ := fun s => if s ∈ P.same k then b s else 0
  have hrange (f : ℕ → ℝ) : (∑ s : Fin k, if cls P.mat P.tr s = cls P.mat P.tr k then β s * f s else 0) =
      ∑ a ∈ P.same k, b a * f a := by
    rw [Fin.sum_univ_eq_sum_range (fun s => if cls P.mat P.tr s = cls P.mat P.tr k then β s * f s else 0)]
    rw [← Finset.sum_subset (s₁ := P.same k) (s₂ := range k)]
    · refine Finset.sum_congr rfl fun a ha => ?_
      simp only [(hmem ha).2.1, ite_true, β, ha]
    · intro a ha
      exact mem_range.2 (hmem ha).1
    · intro a _ ha
      simp [β, ha]
  have hstage (a : ℕ) (ha : a ≤ k) :
      GenX.xin P.X (P.run n K W) a = GenX.xin P.X (GenX.gvarsT P.mat P.tr P.X n k W) a :=
    GenX.xin_gvarsT_stage P.mat P.tr P.X ha hk.le W
  have hin : ∀ j, GenX.xin P.X (GenX.gvarsT P.mat P.tr P.X n k W) k j =
      ∑ s : Fin k, if cls P.mat P.tr s = cls P.mat P.tr k then
        β s * GenX.xin P.X (GenX.gvarsT P.mat P.tr P.X n k W) s j else 0 := by
    intro j
    rw [hrange (fun s => GenX.xin P.X (GenX.gvarsT P.mat P.tr P.X n k W) s j)]
    rw [← hstage k le_rfl]
    have := congrFun hex j
    rw [this, Finset.sum_apply]
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [hstage a (hmem ha).1.le]
    rfl
  have := GenX.gvar_rel_of_input_rel P.mat P.tr P.X hk W β hin i
  change eg (GenX.gvarsT P.mat P.tr P.X n K W i) k = _
  rw [this]
  exact hrange (eg (GenX.gvarsT P.mat P.tr P.X n K W i))

/-- At a zero pivot the frozen reconstruction of a row reads the limit regression of its earlier coordinates. -/
lemma frozenEmbed_coord (h : Standing P K) {k : ℕ} (hk : k < K) (hz : P.pivot k = 0) (u : Row K) :
    P.frozenEmbed K (pick (P.pos K) u) ⟨k, hk⟩ = P.regressed k u := by
  have hT : P.deadAt (∅ : Set ℕ) K = ∅ := by simp [Program.deadAt, zeroSlots]
  have hp : (⟨k, hk⟩ : Fin K) ∉ P.pos K := by simp [Program.pos, positiveSlots, hz]
  simp only [Program.frozenEmbed, Program.embed, rebuildRow, hp, hT, Finset.notMem_empty, ite_false]
  refine Finset.sum_congr rfl fun a ha => ?_
  obtain ⟨ha1, -, ha3⟩ := (mem_same_iff h hk).1 ha
  have haK : a < K := ha1.trans hk
  have hap : (⟨a, haK⟩ : Fin K) ∈ P.pos K := by simp [Program.pos, positiveSlots, ha3]
  rw [show picked (P.pos K) (pick (P.pos K) u) a = u ⟨a, haK⟩ from picked_pick_of_mem _ _ ⟨a, haK⟩ hap,
    eg_of_lt _ ⟨a, haK⟩]

/-- Exact executed zero pivots make each executed row the frozen reconstruction of its positive coordinates. -/
lemma run_row_eq_frozenEmbed (h : Standing P K) {n : ℕ} (W : Idx M n → ℝ)
    (hex : P.execExact (P.run n K W)) (i : Fin n) :
    P.frozenEmbed K (pick (P.pos K) (P.run n K W i)) = P.run n K W i := by
  funext c
  by_cases hp : c ∈ P.pos K
  · simp [Program.frozenEmbed, Program.embed, rebuildRow, hp, picked_pick_of_mem _ _ c hp]
  · have hz : P.pivot c.val = 0 :=
      pivot_eq_zero_of_not_pos P _ (fun hpos => hp (by simp [Program.pos, positiveSlots, hpos]))
    have hrel := run_coord_of_comb h W c.isLt (P.coef c.val) (hex c.val c.isLt hz) i
    rw [← eg_of_lt (P.run n K W i) c]
    exact (frozenEmbed_coord h c.isLt hz _).trans hrel.symm

end TensorEngine.BorelFeedback
