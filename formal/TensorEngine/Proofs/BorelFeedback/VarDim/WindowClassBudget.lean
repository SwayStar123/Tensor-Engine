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

/-- The polynomial input bound at a reconstructed row reads only the live and dead
    slots of the tested class. Other paddings play no part in the norm. -/
lemma masked_window_growth {c : C} {f : Row k × Row L → ℝ}
    (h : P.osc p dead b (P.classTest c f)) :
    ∃ r > (0 : ℝ), ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ u t,
      u = P.embed p dead b k t (pick (P.pos p k) u) (pick (P.deadAt p dead k) u) →
      ‖t-(P.pop p k).θ‖ ≤ r →
      |f (P.mask c u,t)| ≤ A*(1+‖pick (P.pos p k) (P.mask c u)‖ +
        ‖pick (P.deadAt p dead k) (P.mask c u)‖)^d := by
  obtain ⟨r,A,d,N,D,hO⟩ := h.2
  have hA : 0 ≤ A := by
    have hr := hO.growth 0 0 (P.pop p k).θ (by simpa using hO.envelope.positive.le)
    exact (abs_nonneg _).trans (by simpa using hr)
  refine ⟨r,hO.envelope.positive,A,hA,d,fun u t hu ht => ?_⟩
  let g := P.mask c u
  have he := class_block_reconstruction (P := P) (p := p) dead b t u g c (mask_idempotent P c u).symm
  have hm : P.mask c u = P.mask c (P.embed p dead b k t (pick (P.pos p k) g) (pick (P.deadAt p dead k) g)) :=
    (congrArg (P.mask c) hu).trans he
  calc
    |f (P.mask c u,t)| = |f (P.mask c (P.embed p dead b k t (pick (P.pos p k) g) (pick (P.deadAt p dead k) g)),t)| :=
      congrArg (fun w => |f (w,t)|) hm
    _ ≤ _ := hO.growth (pick (P.pos p k) g) (pick (P.deadAt p dead k) g) t ht

/-- The surrogate restricted to one class agrees with the full surrogate in that
    class and vanishes in the other output classes. -/
lemma masked_surrogate_coordinate (c : C) (u : Row k)
    (i : ↑(P.deadAt p dead k)) :
    P.surrogate p dead k (pick (P.pos p k) (P.mask c u)) (Fintype.equivFin ↑(P.deadAt p dead k) i) =
      if P.outputClass i.val = c then
        P.surrogate p dead k (pick (P.pos p k) u) (Fintype.equivFin ↑(P.deadAt p dead k) i)
      else 0 := by
  have hD := surrogate_blockDiagonal (P := P) (p := p) (k := k) dead
  by_cases hc : P.outputClass i.val = c
  · rw [if_pos hc]
    apply hD c _ _ _ i hc
    intro j hj
    simp [pick,Program.mask,hj]
  · rw [if_neg hc]
    have he := hD (P.outputClass i.val) (pick (P.pos p k) (P.mask c u)) 0 (by
      intro j hj
      have hj' : P.outputClass j.val ≠ c := hj.trans_ne hc
      simp [pick,Program.mask,hj']) i rfl
    rw [map_zero,Pi.zero_apply] at he
    exact he

/-- Reading the masked dead residual retains precisely the corresponding class error. -/
lemma masked_dead_error_coordinate (c : C) (u : Row k)
    (i : ↑(P.deadAt p dead k)) :
    (pick (P.deadAt p dead k) (P.mask c u) -
      P.surrogate p dead k (pick (P.pos p k) (P.mask c u))) (Fintype.equivFin ↑(P.deadAt p dead k) i) =
    if P.outputClass i.val = c then
      u i.val - picked (P.deadAt p dead k) (P.surrogate p dead k (pick (P.pos p k) u)) i.val
    else 0 := by
  rw [Pi.sub_apply,masked_surrogate_coordinate]
  by_cases h : P.outputClass i.val = c
  · simp [h,pick,Program.mask,picked,i.val.isLt,i.property]
  · simp [h,pick,Program.mask]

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

/-- The masked singular-block norm is controlled by the class-only residual moment
    appearing in the shared hybrid invariant. -/
lemma masked_dead_power_le (c : C) (u : Row k) {s : ℕ} (hs : 0 < s) :
    ‖pick (P.deadAt p dead k) (P.mask c u) -
      P.surrogate p dead k (pick (P.pos p k) (P.mask c u))‖^(2*s) ≤
    ∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
      |u j - picked (P.deadAt p dead k) (P.surrogate p dead k (pick (P.pos p k) u)) j|^(2*s) else 0 := by
  let g := pick (P.deadAt p dead k) (P.mask c u) -
    P.surrogate p dead k (pick (P.pos p k) (P.mask c u))
  refine (supNorm_pow_le_coordinate_sum (by omega) g).trans_eq ?_
  rw [← Finset.sum_coe_sort (P.deadAt p dead k)]
  apply Fintype.sum_equiv (Fintype.equivFin ↑(P.deadAt p dead k)).symm
  intro i
  let a := (Fintype.equivFin ↑(P.deadAt p dead k)).symm i
  have he : Fintype.equivFin ↑(P.deadAt p dead k) a = i := Equiv.apply_symm_apply _ _
  rw [← he]
  change |g (Fintype.equivFin ↑(P.deadAt p dead k) a)|^(2*s) = _
  dsimp only [g]
  rw [masked_dead_error_coordinate c u a,Equiv.symm_apply_apply]
  split_ifs <;> simp [show (2*s) ≠ 0 by omega]

end TensorEngine.BorelFeedback.VarDim
