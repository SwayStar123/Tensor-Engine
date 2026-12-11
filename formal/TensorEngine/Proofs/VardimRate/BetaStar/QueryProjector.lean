-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.QueryOrthogonality

open Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- One oriented matrix's query slots through a prefix. -/
def orientedHistory (m : M) (b : Bool) (t : ℕ) : Finset ℕ :=
  (range t).filter (fun s => Q.key s = m ∧ Q.tr s = b)

private theorem earlier_same_subset {t s : ℕ} {m : M} {b : Bool}
    (hs : s ∈ Q.orientedHistory m b t) : Q.prev s false ⊆ Q.orientedHistory m b t := by
  intro r hr
  obtain ⟨hrs,hrm,hrb⟩ := Q.mem_prev_same.mp hr
  obtain ⟨hst,hs'⟩ := mem_filter.mp hs
  exact mem_filter.mpr ⟨mem_range.mpr (hrs.trans (mem_range.mp hst)),
    hrm.trans hs'.1,hrb.trans hs'.2⟩

/-- The normalized directions have the same common orthogonal complement as the original queries. -/
theorem unit_orthogonal_iff_input (h : ℕ → Vec I) (m : M) (b : Bool) (t : ℕ) (v : Vec I) :
    (∀ s ∈ Q.orientedHistory m b t, ⟪Q.unit h s,v⟫_ℝ = 0) ↔
      ∀ s ∈ Q.orientedHistory m b t, ⟪h s,v⟫_ℝ = 0 := by
  constructor
  · intro hU s hs
    rw [Q.input_split h s,inner_add_left,real_inner_smul_left,hU s hs,mul_zero,add_zero]
    unfold project
    simp only [sum_inner,real_inner_smul_left]
    exact sum_eq_zero fun j hj => by rw [hU j (Q.earlier_same_subset hs hj),mul_zero]
  · intro hi s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
      intro hs
      have hproj : ⟪project (Q.prev s false) (Q.unit h) (h s),v⟫_ℝ = 0 := by
        unfold project
        simp only [sum_inner,real_inner_smul_left]
        exact sum_eq_zero fun j hj => by
          rw [ih j (Q.mem_prev_same.mp hj).1 (Q.earlier_same_subset hs hj),mul_zero]
      rw [Q.unit_eq_normalize,real_inner_smul_left,inner_sub_left,hi s hs,hproj,sub_self,mul_zero]

/-- The padded Gram–Schmidt projector matrix is the sum of the active rank-one projectors. -/
def orientedProjector (h : ℕ → Vec I) (m : M) (b : Bool) (t : ℕ) : Matrix I I ℝ :=
  ∑ s ∈ Q.orientedHistory m b t, Matrix.of fun i j => (Q.unit h s).ofLp i*(Q.unit h s).ofLp j

theorem orientedProjector_mulVec (h : ℕ → Vec I) (m : M) (b : Bool) (t : ℕ) (v : Vec I) :
    mv (Q.orientedProjector h m b t) v = project (Q.orientedHistory m b t) (Q.unit h) v := by
  apply WithLp.ofLp_injective 2
  funext i
  simp only [mv,WithLp.ofLp_toLp,orientedProjector,project,Matrix.mulVec_apply_eq_sum,
    Matrix.sum_apply,Finset.sum_mul,WithLp.ofLp_sum,WithLp.ofLp_smul,Finset.sum_apply,Pi.smul_apply,
    smul_eq_mul,PiLp.inner_apply,RCLike.inner_apply,conj_trivial]
  rw [sum_comm]
  refine sum_congr rfl fun s _ => ?_
  exact sum_congr rfl fun j _ => by simp only [Matrix.of_apply]; ring

private theorem unit_inner_own_project (h : ℕ → Vec I) (m : M) (b : Bool) (t : ℕ)
    (s : ℕ) (hs : s ∈ Q.orientedHistory m b t) (v : Vec I) :
    ⟪Q.unit h s, project (Q.orientedHistory m b t) (Q.unit h) v⟫_ℝ = ⟪Q.unit h s,v⟫_ℝ := by
  by_cases hz : Q.unit h s = 0
  · simp [hz]
  simp only [project,inner_sum,real_inner_smul_right]
  rw [sum_eq_single s]
  · rw [real_inner_self_eq_norm_sq,Q.norm_unit_of_ne_zero h s hz]
    simp
  · intro j hj hne
    have hi := (mem_filter.mp hs).2
    have hj := (mem_filter.mp hj).2
    rw [Q.unit_inner_eq_zero_of_same h hne.symm (hi.1.trans hj.1.symm) (hi.2.trans hj.2.symm),mul_zero]
  · exact fun h => (h hs).elim

/-- The fixed family projector is an orthogonal projection with the original query kernel. -/
theorem orientedProjector_spec (h : ℕ → Vec I) (m : M) (b : Bool) (t : ℕ) :
    let A := Q.orientedProjector h m b t
    A.transpose = A ∧ A*A = A ∧
      ∀ v : Vec I, mv A v = 0 ↔ ∀ s ∈ Q.orientedHistory m b t, ⟪h s,v⟫_ℝ = 0 := by
  let A := Q.orientedProjector h m b t
  let S := Q.orientedHistory m b t
  have hsym : A.transpose = A := by
    unfold A orientedProjector
    simp only [Matrix.transpose_sum]
    refine sum_congr rfl fun j _ => ?_
    ext r s
    simp only [Matrix.transpose_apply,Matrix.of_apply,mul_comm]
  have hproj (v : Vec I) : project S (Q.unit h) (project S (Q.unit h) v) =
      project S (Q.unit h) v := by
    change (∑ s ∈ S, ⟪Q.unit h s, project S (Q.unit h) v⟫_ℝ • Q.unit h s) =
      (∑ s ∈ S, ⟪Q.unit h s,v⟫_ℝ • Q.unit h s)
    exact sum_congr rfl fun s hs => by rw [Q.unit_inner_own_project h m b t s hs v]
  refine ⟨hsym,?_,fun v => ?_⟩
  · apply Matrix.mulVec_injective
    funext v
    have h (B : Matrix I I ℝ) : (mv B (WithLp.toLp 2 v)).ofLp = B.mulVec v := rfl
    rw [← h (A*A),← h A]
    have hm (x : Vec I) : mv (A*A) x = mv A (mv A x) := by
      unfold mv
      rw [WithLp.ofLp_toLp,Matrix.mulVec_mulVec]
    rw [hm]
    simp only [A,Q.orientedProjector_mulVec]
    exact congrArg WithLp.ofLp (hproj _)
  · change mv (Q.orientedProjector h m b t) v = 0 ↔ _
    rw [Q.orientedProjector_mulVec,← Q.unit_orthogonal_iff_input]
    constructor
    · intro hh s hs
      rw [← Q.unit_inner_own_project h m b t s hs,hh,inner_zero_right]
    · intro hh
      exact sum_eq_zero fun j hj => by rw [hh j hj,zero_smul]

end TensorEngine.VardimReal.BetaStar.Queries
