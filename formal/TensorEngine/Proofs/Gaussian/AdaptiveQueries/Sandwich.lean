import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Adaptive
import Mathlib.Analysis.Matrix.MeasurableSpace

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A : Type*} [Fintype A] [DecidableEq A]

private def fixedQueries (A : Type*) (k : ℕ) : Queries A (Fin k → A → ℝ) where
  coeff i z := if hi : i < k then z.1 ⟨i, hi⟩ else 0
  measurable_coeff i := by
    by_cases hi : i < k
    · simp only [dite_eq_left hi]
      exact (measurable_pi_apply _).comp measurable_fst
    · simp only [dite_eq_right hi]
      exact measurable_const

/-- Orthogonal projection onto the span of a finite family, without a rank hypothesis. -/
def spanProjection {k : ℕ} (u : Fin k → A → ℝ) : Matrix A A ℝ :=
  projection (fixedQueries A k) u k 0

/-- The kernel is the orthogonal complement of the span; symmetry determines the image. -/
def ProjectsOnto {k : ℕ} (P : Matrix A A ℝ) (u : Fin k → A → ℝ) : Prop :=
  P.transpose = P ∧ P * P = P ∧
    ∀ v, P.mulVec v = 0 ↔ ∀ i, dotProduct (u i) v = 0

lemma spanProjection_spec {k : ℕ} (u : Fin k → A → ℝ) : ProjectsOnto (spanProjection u) u := by
  simpa only [ProjectsOnto, spanProjection, fixedQueries, dite_eq_left (Fin.isLt _), Fin.eta]
    using projection_spec (fixedQueries A k) u k 0

/-- A projection onto a span fixes each generator. -/
lemma ProjectsOnto.fixes {k : ℕ} {u : Fin k → A → ℝ} {P : Matrix A A ℝ}
    (h : ProjectsOnto P u) (j : Fin k) : P.mulVec (u j) = u j := by
  let v := u j
  let d := v - P.mulVec v
  have hs : P.transpose = P := h.1
  have hp : P*P = P := h.2.1
  have hPd : P.mulVec d = 0 := by simp [d,Matrix.mulVec_sub,hp]
  have hdv : dotProduct v d = 0 := (h.2.2 d).1 hPd j
  have hdd : dotProduct d d = 0 := by
    rw [dotProduct_comm d d, show d = v - P.mulVec v from rfl,sub_dotProduct,
      ← dot_comm_mulVec hs,hPd,hdv,dotProduct_zero,sub_self]
  exact (sub_eq_zero.1 (dotProduct_self_eq_zero.1 hdd)).symm

omit [DecidableEq A] in
lemma measurable_spanProjection (k : ℕ) : Measurable (spanProjection (A := A) (k := k)) :=
  (measurable_projection (fixedQueries A k) k).comp (measurable_id.prodMk measurable_const)

variable {M N : Type*} [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N]

/-- Read a flattened array as a matrix. -/
def ofFlat (z : M × N → ℝ) : Matrix M N ℝ := Matrix.of fun i j => z (i,j)

omit [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N] in
lemma measurable_ofFlat : Measurable (ofFlat (M := M) (N := N)) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (i,j)

private def sandwichMatrix (L : Matrix M M ℝ) (R : Matrix N N ℝ) :
    Matrix (M × N) (M × N) ℝ :=
  Matrix.of fun i j => L i.1 j.1 * R i.2 j.2

omit [DecidableEq M] [DecidableEq N] in
private lemma sandwichMatrix_mulVec (L : Matrix M M ℝ) (R : Matrix N N ℝ) (hR : R.transpose = R)
    (z : M × N → ℝ) :
    ofFlat ((sandwichMatrix L R).mulVec z) = L * ofFlat z * R := by
  ext i j
  have hr (a b : N) : R a b = R b a := congrFun (congrFun hR b) a
  simp only [ofFlat, sandwichMatrix, Matrix.of_apply, Matrix.mulVec, dotProduct,
    Fintype.sum_prod_type_right, Matrix.mul_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun r _ => by rw [hr j c]; ring

omit [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N] in
private lemma sandwichMatrix_symm {L : Matrix M M ℝ} {R : Matrix N N ℝ}
    (hL : L.transpose = L) (hR : R.transpose = R) :
    (sandwichMatrix L R).transpose = sandwichMatrix L R := by
  ext i j
  exact congrArg₂ (· * ·) (congrFun (congrFun hL i.1) j.1) (congrFun (congrFun hR i.2) j.2)

omit [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N] in
private lemma ofFlat_injective : Function.Injective (ofFlat (M := M) (N := N)) := by
  intro f g h
  funext ⟨i,j⟩
  exact congrFun (congrFun h i) j

/-- A flattened orthogonal projection onto the two null constraints acts by a sandwich. -/
lemma sandwich_of_projects {k : ℕ} {u : Fin k → N → ℝ} {v : Fin k → M → ℝ}
    {P : Matrix N N ℝ} {Q : Matrix M M ℝ} (hP : ProjectsOnto P u) (hQ : ProjectsOnto Q v)
    (T : Matrix (M × N) (M × N) ℝ) (hT : T.transpose = T)
    (hfix : ∀ z, T.mulVec z = z ↔
      ∀ i, (ofFlat z).mulVec (u i) = 0 ∧ (ofFlat z).transpose.mulVec (v i) = 0)
    (hidem : ∀ z, T.mulVec (T.mulVec z) = T.mulVec z) (z : M × N → ℝ) :
    ofFlat (T.mulVec z) = (1 - Q) * ofFlat z * (1 - P) := by
  let L := 1 - Q
  let R := 1 - P
  have hL : L.transpose = L := by simp [L, hQ.1]
  have hR : R.transpose = R := by simp [R, hP.1]
  have hLL : L * L = L := (show IsIdempotentElem Q from hQ.2.1).one_sub
  have hRR : R * R = R := (show IsIdempotentElem P from hP.2.1).one_sub
  have left (W : Matrix M N ℝ) :
      L * W = W ↔ ∀ i, W.transpose.mulVec (v i) = 0 := by
    have hi (j : N) : L.mulVec (fun r => W r j) = (fun r => W r j) ↔
        ∀ i, W.transpose.mulVec (v i) j = 0 := by
      rw [complement_mulVec_eq_self, hQ.2.2]
      simp only [Matrix.mulVec, Matrix.transpose_apply]
      exact forall_congr' fun i => by rw [dotProduct_comm]
    constructor
    · intro h i
      funext j
      exact (hi j).1 (funext fun r => congrFun (congrFun h r) j) i
    · intro h
      ext r j
      exact congrFun ((hi j).2 fun i => congrFun (h i) j) r
  have right (W : Matrix M N ℝ) :
      W * R = W ↔ ∀ i, W.mulVec (u i) = 0 := by
    have hi (r : M) : R.mulVec (W r) = W r ↔ ∀ i, W.mulVec (u i) r = 0 := by
      rw [complement_mulVec_eq_self, hP.2.2]
      simp only [Matrix.mulVec, dotProduct_comm (W r)]
    have he (r : M) : R.mulVec (W r) = (W * R) r := by
      calc
        R.mulVec (W r) = R.transpose.mulVec (W r) := congrArg (·.mulVec (W r)) hR.symm
        _ = Matrix.vecMul (W r) R := Matrix.mulVec_transpose R (W r)
        _ = (W * R) r := rfl
    constructor
    · intro h i
      funext r
      exact (hi r).1 (by rw [he, h]) i
    · intro h
      ext r j
      have hr := (hi r).2 fun i => congrFun (h i) r
      rw [he] at hr
      exact congrFun hr j
  let S := sandwichMatrix L R
  have hS (w : M × N → ℝ) : ofFlat (S.mulVec w) = L * ofFlat w * R :=
    sandwichMatrix_mulVec L R hR w
  have ht : T = S := by
    apply eq_of_mutual_fix hT (sandwichMatrix_symm hL hR)
    · intro w
      apply (hfix _).2
      have hl : L * ofFlat (S.mulVec w) = ofFlat (S.mulVec w) := by
        rw [hS, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hLL]
      have hr : ofFlat (S.mulVec w) * R = ofFlat (S.mulVec w) := by
        rw [hS, Matrix.mul_assoc, hRR]
      exact fun i => ⟨(right _).1 hr i, (left _).1 hl i⟩
    · intro w
      have h := (hfix _).1 (hidem w)
      apply ofFlat_injective
      rw [hS, (left _).2 (fun i => (h i).2), (right _).2 (fun i => (h i).1)]
  rw [ht, hS]

end TensorEngine.Gaussian.AdaptiveQueries
