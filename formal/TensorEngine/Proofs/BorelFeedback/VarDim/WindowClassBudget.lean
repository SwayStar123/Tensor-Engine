import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ}
variable {P : Program C M L} {p : Scales} {b : Coefficients L} {dead : Set ℕ}

/-- The frozen surrogate uses only the retained coordinates in the same output class. -/
lemma surrogate_blockDiagonal (dead : Set ℕ) :
    BlockDiagonal P (P.pos p k) (P.deadAt p dead k) (P.surrogate p dead k) := by
  intro c u u' hu i hi
  have h (x : Row (Fintype.card ↑(P.pos p k))) :
      P.surrogate p dead k x (Fintype.equivFin _ i) =
        ∑ a ∈ P.keep p i.val (cls P.mat P.tr i.val), P.coef p i.val a * picked (P.pos p k) x a := by
    have he := surrogate_picked_coordinate (P := P) (p := p) dead x i.val i.property
    simpa only [picked,dite_eq_left i.val.isLt,dite_eq_left i.property] using he
  rw [h,h]
  apply Finset.sum_congr rfl
  intro a ha
  have hak := (mem_retained_iff.1 ha).1.trans i.val.isLt
  unfold picked
  rw [dite_eq_left hak,dite_eq_left hak]
  by_cases hm : (⟨a,hak⟩ : Fin k) ∈ P.pos p k
  · simp only [dite_eq_left hm]
    rw [hu ⟨⟨a,hak⟩,hm⟩ ((outputClass_eq_of_same (P := P) (mem_retained_iff.1 ha).2.1).trans hi)]
  · simp only [dite_eq_right hm]

/-- The free singular slots of one output class. -/
def classDead (P : Program C M L) (p : Scales) (dead : Set ℕ) (k : ℕ) (c : C) : Finset (Fin k) :=
  (P.deadAt p dead k).filter (fun j => P.outputClass j = c)

/-- The class surrogate is the coordinate compression of the canonical full-row surrogate. -/
def classSurrogate (P : Program C M L) (p : Scales) (dead : Set ℕ) (k : ℕ) (c : C) :
    Row (Fintype.card ↑(classPos P p k c)) →L[ℝ] Row (Fintype.card ↑(classDead P p dead k c)) :=
  (selectedPrefix (classDead P p dead k c) (P.deadAt p dead k)).comp
    ((P.surrogate p dead k).comp (selectedPrefix (P.pos p k) (classPos P p k c)))

/-- Reconstruct a tested class from its own retained and free coordinates. -/
def classEmbed (P : Program C M L) (p : Scales) (dead : Set ℕ) (b : Coefficients L)
    (k : ℕ) (c : C) (u : Row (Fintype.card ↑(classPos P p k c)))
    (z : Row (Fintype.card ↑(classDead P p dead k c))) (t : Row L) : Row k :=
  P.mask c (P.embed p dead b k t (selectedPrefix (P.pos p k) (classPos P p k c) u)
    (selectedPrefix (P.deadAt p dead k) (classDead P p dead k c) z))

/-- Full-row reconstruction restricted to a class agrees with class-only reconstruction. -/
lemma classEmbed_picks (c : C) (u : Row k) (t : Row L) :
    classEmbed P p dead b k c (pick (classPos P p k c) u) (pick (classDead P p dead k c) u) t =
      P.mask c (P.embed p dead b k t (pick (P.pos p k) u) (pick (P.deadAt p dead k) u)) := by
  unfold classEmbed
  apply embed_same_class
  · intro a ha
    let j : ↑(classPos P p k c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
    rw [selectedPrefix_at_mem _ _ a j rfl]
    simp [pick,j]
  · intro a ha
    let j : ↑(classDead P p dead k c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
    rw [selectedPrefix_at_mem _ _ a j rfl]
    simp [pick,j]

/-- The class surrogate evaluated on class picks agrees with the corresponding
    selected coordinates of the full surrogate. -/
lemma classSurrogate_picks (c : C) (u : Row k) :
    classSurrogate P p dead k c (pick (classPos P p k c) u) =
      selectedPrefix (classDead P p dead k c) (P.deadAt p dead k)
        (P.surrogate p dead k (pick (P.pos p k) u)) := by
  funext i
  let a := (Fintype.equivFin ↑(classDead P p dead k c)).symm i
  obtain ⟨ha,hc⟩ := Finset.mem_filter.1 a.property
  let a' : ↑(P.deadAt p dead k) := ⟨a.val,ha⟩
  have he : (Fintype.equivFin ↑(classDead P p dead k c) a) = i := Equiv.apply_symm_apply _ _
  rw [← he]
  change selectedPrefix (classDead P p dead k c) (P.deadAt p dead k)
    (P.surrogate p dead k (selectedPrefix (P.pos p k) (classPos P p k c) (pick (classPos P p k c) u)))
      (Fintype.equivFin ↑(classDead P p dead k c) a) = _
  rw [selectedPrefix_at_mem _ _ a a' rfl,selectedPrefix_at_mem _ _ a a' rfl]
  apply surrogate_blockDiagonal (P := P) (p := p) dead c _ _ _ a' hc
  intro j hj
  let j' : ↑(classPos P p k c) := ⟨j.val,Finset.mem_filter.2 ⟨j.property,hj⟩⟩
  rw [selectedPrefix_at_mem _ _ j j' rfl]
  simp [pick,j']

/-- Masking twice in the same output class leaves a row unchanged. -/
lemma mask_idempotent (P : Program C M L) (c : C) (u : Row k) :
    P.mask c (P.mask c u) = P.mask c u := by
  funext i
  by_cases h : P.outputClass i = c <;> simp [Program.mask,h]

/-- The sup-norm power is bounded by the sum of coordinate powers, including empty blocks. -/
lemma supNorm_pow_le_coordinate_sum {m e : ℕ} (he : 0 < e) (x : Row m) :
    ‖x‖^e ≤ ∑ i, |x i|^e := by
  let T := ∑ i, |x i|^e
  have hT : 0 ≤ T := Finset.sum_nonneg fun _ _ => pow_nonneg (abs_nonneg _) _
  have e0 : (e : ℝ) ≠ 0 := Nat.cast_ne_zero.2 he.ne'
  have hR : 0 ≤ T ^ (e : ℝ)⁻¹ := Real.rpow_nonneg hT _
  have hX : ‖x‖ ≤ T ^ (e : ℝ)⁻¹ := by
    refine (pi_norm_le_iff_of_nonneg hR).2 fun i => ?_
    have h := Finset.single_le_sum
      (f := fun i : Fin m => |x i|^e) (fun j _ => pow_nonneg (abs_nonneg _) _) (Finset.mem_univ i)
    have h' := Real.rpow_le_rpow (pow_nonneg (abs_nonneg (x i)) _) h
      (inv_nonneg.2 (Nat.cast_nonneg e))
    rw [← Real.rpow_natCast_mul (abs_nonneg (x i)) e, mul_inv_cancel₀ e0,Real.rpow_one] at h'
    simpa only [Real.norm_eq_abs] using h'
  have hPow := pow_le_pow_left₀ (norm_nonneg x) hX e
  rwa [← Real.rpow_mul_natCast hT, inv_mul_cancel₀ e0,Real.rpow_one] at hPow

end TensorEngine.BorelFeedback.VarDim
