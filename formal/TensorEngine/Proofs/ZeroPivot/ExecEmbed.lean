import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.Programs.Degenerate.Exact

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L}

/-- The executed inputs satisfy every zero-pivot relation with the limit coefficients. -/
def Program.execExact (P : Program M L) {n K : ℕ} (G : Fin n → Row K) : Prop :=
  ∀ k < K, P.pivot k = 0 → GenX.xin P.X G k = ∑ a ∈ P.same k, P.coef k a • GenX.xin P.X G a

/-- Parameter-free polynomially bounded Borel functions of the positive-pivot coordinates concentrate at rate. -/
def Program.PRate (P : Program M L) (K : ℕ) : Prop :=
  ∀ g : Row (Fintype.card ↑(P.pos K)) → ℝ, Measurable g → PolyBounded g →
    TestRate P (fun _ => Set.univ) (fun x : Row K × Row L => g (pick (P.pos K) x.1))

lemma pivot_nonneg (P : Program M L) (k : ℕ) : 0 ≤ P.pivot k :=
  integral_nonneg fun _ => sq_nonneg _

lemma pivot_eq_zero_of_not_pos (P : Program M L) (k : ℕ) (h : ¬ 0 < P.pivot k) : P.pivot k = 0 :=
  le_antisymm (not_lt.1 h) (pivot_nonneg P k)

/-- A retained input is an earlier positive-pivot input of the same class. -/
lemma mem_same_iff (h : Standing P K) {k a : ℕ} (hk : k < K) :
    a ∈ P.same k ↔ a < k ∧ cls P.mat P.tr a = cls P.mat P.tr k ∧ 0 < P.pivot a :=
  mem_retained_population h hk

/-- A relation among executed same-class inputs is the same relation among their G-var coordinates. -/
lemma run_coord_of_exec (h : Standing P K) {n : ℕ} (W : Idx M n → ℝ) {k : ℕ} (hk : k < K)
    (hex : GenX.xin P.X (P.run n K W) k = ∑ a ∈ P.same k, P.coef k a • GenX.xin P.X (P.run n K W) a)
    (i : Fin n) :
    eg (P.run n K W i) k = ∑ a ∈ P.same k, P.coef k a * eg (P.run n K W i) a := by
  have hmem : ∀ {a : ℕ}, a ∈ P.same k → a < k ∧ cls P.mat P.tr a = cls P.mat P.tr k ∧ 0 < P.pivot a :=
    fun ha => (mem_same_iff h hk).1 ha
  let β : ℕ → ℝ := fun s => if s ∈ P.same k then P.coef k s else 0
  have hrange (f : ℕ → ℝ) : (∑ s : Fin k, if cls P.mat P.tr s = cls P.mat P.tr k then β s * f s else 0) =
      ∑ a ∈ P.same k, P.coef k a * f a := by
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

end TensorEngine.BorelFeedback
