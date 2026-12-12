/- The earlier same-class columns and the rank criterion for a zero empirical pivot. -/
import TensorEngine.Proofs.ProgramsAS.YangDefs
import TensorEngine.Proofs.Programs.Degenerate.Exact

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx cls cholRec matsLaw stdPi LocPL)
open Programs.GenX

/-! ### Linear algebra -/

/-- Adding an index u whose row and column of Γ are the same combination of those of S keeps the rank of Γ. -/
lemma rank_insert_of_rel (Γ : ℕ → ℕ → ℝ) (S : Finset ℕ) {u : ℕ} (β : ℕ → ℝ)
    (hcol : ∀ a, Γ a u = ∑ s ∈ S, β s * Γ a s) (hrow : ∀ b, Γ u b = ∑ s ∈ S, β s * Γ s b) :
    (Matrix.of fun a b : (insert u S : Finset ℕ) => Γ a b).rank = (Matrix.of fun a b : S => Γ a b).rank := by
  classical
  set A := Matrix.of fun a b : (insert u S : Finset ℕ) => Γ a b
  set B := Matrix.of fun a b : S => Γ a b
  let ι : S → (insert u S : Finset ℕ) := fun s => ⟨s, mem_insert_of_mem s.2⟩
  let P : Matrix S (insert u S : Finset ℕ) ℝ := Matrix.of fun s a => if (a : ℕ) = u then β s else
    if (a : ℕ) = s then 1 else 0
  have hP : ∀ g : ℕ → ℝ, g u = ∑ s ∈ S, β s * g s → ∀ a : (insert u S : Finset ℕ), ∑ s : S, P s a * g s = g a := by
    intro g hg a
    by_cases ha : (a : ℕ) = u
    · simp only [P, Matrix.of_apply, ha, ite_true]
      rw [hg, ← Finset.sum_coe_sort S]
    · have haS : (a : ℕ) ∈ S := (mem_insert.1 a.2).resolve_left ha
      simp only [P, Matrix.of_apply, ha, ite_false, ite_mul, one_mul, zero_mul]
      rw [Finset.sum_coe_sort S (fun s => if (a : ℕ) = s then g s else 0), Finset.sum_ite_eq]
      simp [haS]
  have hA : A = P.transpose * B * P := by
    ext a b
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    have hin : ∀ t : S, ∑ s : S, P s a * B s t = Γ a t := fun t =>
      hP (fun x => Γ x t) (hrow t) a
    simp only [hin]
    rw [show ∑ t : S, Γ a t * P t b = ∑ t : S, P t b * Γ a t from sum_congr rfl fun _ _ => mul_comm _ _]
    exact (hP (fun x => Γ a x) (hcol a) b).symm
  refine le_antisymm ?_ ?_
  · rw [hA]
    exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)
  · exact Matrix.rank_submatrix_le A ι ι

/-- If adding x_u keeps the rank of the columns (x_t)_(t ∈ S), x_u is a combination of them. -/
lemma mem_span_of_rank_eq {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) (u : ℕ)
    (h : (Matrix.of fun (j : Fin n) (t : (insert u S : Finset ℕ)) => x t j).rank
      = (Matrix.of fun (j : Fin n) (t : S) => x t j).rank) :
    ∃ c : S → ℝ, ∑ s, c s • x s = x u := by
  classical
  rw [Matrix.rank_eq_finrank_span_cols, Matrix.rank_eq_finrank_span_cols] at h
  have hle : Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : S) => x t j).transpose)
      ≤ Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : (insert u S : Finset ℕ)) => x t j).transpose) :=
    Submodule.span_mono fun v ⟨s, hs⟩ => ⟨⟨s, mem_insert_of_mem s.2⟩, hs⟩
  have heq := Submodule.eq_of_le_of_finrank_eq hle h.symm
  have hu : x u ∈ Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : S) => x t j).transpose) := by
    rw [heq]
    exact Submodule.subset_span ⟨⟨u, mem_insert_self u S⟩, rfl⟩
  exact (Submodule.mem_span_range_iff_exists_fun ℝ).1 hu

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- The earlier uses of the class of u. -/
def earlier (u : ℕ) : Finset ℕ := (range u).filter fun s => cls mat tr s = cls mat tr u

lemma sum_earlier {u : ℕ} (F : ℕ → ℝ) :
    (∑ s : Fin u, if cls mat tr s = cls mat tr u then F s else 0) = ∑ s ∈ earlier mat tr u, F s := by
  rw [earlier, sum_filter, Finset.sum_range (fun s => if cls mat tr s = cls mat tr u then F s else 0)]

/-- If the executed input preserves rank, its empirical pivot vanishes. -/
lemma pivot_zero_of_executed_rank_eq {n u : ℕ} (Ws : Idx M n → ℝ)
    (h : (Matrix.of fun (j : Fin n) (t : (insert u (earlier mat tr u) : Finset ℕ)) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank =
      (Matrix.of fun (j : Fin n) (t : earlier mat tr u) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank) :
    empPivot mat tr σ φ ψ n u Ws = 0 := by
  set x := xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws)
  obtain ⟨c, hc⟩ := mem_span_of_rank_eq x (earlier mat tr u) u
    h
  classical
  refine empPivot_eq_zero_of_rel mat tr σ φ ψ Ws
    (fun s => if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) fun j => ?_
  show x u j = _
  rw [sum_earlier mat tr (fun s => (if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) * x s j), ← hc,
    Finset.sum_apply, ← Finset.sum_coe_sort (earlier mat tr u)]
  exact sum_congr rfl fun s _ => by simp

lemma earlier_cls {u : ℕ} : ∀ t ∈ earlier mat tr u, t ≤ u ∧ cls mat tr t = cls mat tr u := fun t ht => by
  obtain ⟨h1, h2⟩ := mem_filter.1 ht
  exact ⟨(mem_range.1 h1).le, h2⟩

lemma insert_earlier_cls {u : ℕ} : ∀ t ∈ insert u (earlier mat tr u), t ≤ u ∧ cls mat tr t = cls mat tr u :=
  fun t ht => by
    rcases mem_insert.1 ht with rfl | ht
    · exact ⟨le_rfl, rfl⟩
    · exact earlier_cls mat tr t ht

end TensorEngine.ProgramsAS
