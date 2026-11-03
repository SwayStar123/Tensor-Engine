/- Scalar CDC regularity lifts to the exact block evaluator; a nonzero transpose-reuse witness. -/
import TensorEngine.Proofs.Blocks.CDCLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

/-- Keep the scalar moments and the selected coordinate's history in its own CDC. -/
def jointSelector {k : ℕ} (S : Spec C D) (c : C) (b : Fin D) (v : Fin (k + k * D) → ℝ) :
    Fin (k + k) → ℝ := Fin.append (viewM v) (S.history c (viewB v) b)

lemma jointSelector_zero {k : ℕ} (c : C) (b : Fin D) :
    jointSelector S c b (0 : Fin (k + k * D) → ℝ) = 0 := by
  funext i
  refine Fin.addCases (fun t => ?_) (fun t => ?_) i
  · simp only [jointSelector, Fin.append_left, viewM, Pi.zero_apply]
  · simp only [jointSelector, Fin.append_right, Spec.history, viewB, Pi.zero_apply, ite_self]

lemma jointSelector_lip {k : ℕ} (c : C) (b : Fin D) (v v' : Fin (k + k * D) → ℝ) :
    ‖jointSelector S c b v - jointSelector S c b v'‖ ≤ ‖v - v'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.addCases (fun t => ?_) (fun t => ?_) i
  · simpa only [jointSelector, Pi.sub_apply, Fin.append_left, viewM] using
      norm_le_pi_norm (v - v') (Fin.castAdd (k * D) t)
  · simp only [jointSelector, Pi.sub_apply, Fin.append_right, Spec.history]
    split_ifs
    · exact norm_le_pi_norm (v - v') (Fin.natAdd k (finProdFinEquiv (t, b)))
    · simp

lemma scalar_jointPL {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hf : JointPL f) (k : ℕ) (c : C) (b : Fin D) :
    PLx (fun v : Fin (k + k * D) → ℝ => f k (viewM v) (S.history c (viewB v) b)) := by
  obtain ⟨L, p, hp⟩ := hf k
  have h := pl_comp_lin hp (jointSelector S c b) 1 le_rfl (jointSelector_zero c b)
    (fun v v' => by simpa using jointSelector_lip c b v v')
  refine ⟨|L| * 1 ^ (p + 1), p, ?_⟩
  simpa only [jointSelector, Fin.append_left, Fin.append_right] using h

/-- The CDC theorem needs only the scalar nonlinearities' intrinsic joint pseudo-Lipschitz regularity. -/
theorem blockPL_of_jointPL (hφ : JointPL S.φ) (hψ : JointPL S.ψ) : BlockPL S.blocks := by
  intro k
  refine ⟨fun b => scalar_jointPL hφ k (S.inputClass k) b, ?_⟩
  have h : PLx (fun v : Fin (k + k * D) → ℝ => ∑ b : Fin D,
      if b.val < S.size (S.momentClass k) then S.ψ k (viewM v) (S.history (S.momentClass k) (viewB v) b)
      else 0) := by
    apply PLx.sum
    intro b _
    split_ifs
    · exact scalar_jointPL hψ k (S.momentClass k) b
    · exact PLx.const 0
  change PLx (fun v : Fin (k + k * D) → ℝ => S.moment k (viewM v) (viewB v))
  simpa only [Spec.moment, div_eq_mul_inv] using
    h.mul_const ((S.size (S.momentClass k) : ℝ)⁻¹)

theorem momentFree_blocks (hφ : MomentFree S.φ) : BlockMomentFree S.blocks :=
  fun k μ μ' u b => hφ k μ μ' (S.history (S.inputClass k) u b)

/-- Two classes of dimensions m and d m; the same matrix is used forward, then transposed. -/
def expansion (d : ℕ) (hd : 0 < d) : Spec Bool d where
  M := 1
  size c := if c then d else 1
  source _ := false
  target _ := true
  mat _ := 0
  tr k := decide (k = 1)
  σ _ := 1
  φ k _ u := if k = 1 then (if h : 0 < k then u ⟨0, h⟩ else 0) else if k = 0 then 1 else 0
  ψ _ _ _ := 0
  momentClass _ := false
  hD := hd
  size_pos c := by cases c <;> simp [hd]
  size_le c := by cases c <;> simp only [Bool.false_eq_true, ite_false, ite_true] <;> omega

lemma expansion_input (d : ℕ) (hd : 0 < d) :
    (expansion d hd).input = (expSpec d hd).Φ := by
  funext k μ u b
  by_cases h1 : k = 1
  · subst k
    simp [Spec.input, Spec.history, Spec.inputClass, Spec.outputClass, expansion]
  · simp [Spec.input, expansion, h1]

/-- The typed CDC witness is exactly the existing executed expansion/backprop program. -/
theorem expansion_blocks (d : ℕ) (hd : 0 < d) : (expansion d hd).blocks = expSpec d hd := by
  have hψ : (expansion d hd).moment = (expSpec d hd).Ψ := by
    funext k μ u
    simp [Spec.moment, expansion]
  unfold Spec.blocks
  rw [expansion_input, hψ]
  rfl

lemma expansion_jointPL (d : ℕ) (hd : 0 < d) : JointPL (expansion d hd).φ ∧ JointPL (expansion d hd).ψ := by
  constructor
  · intro k
    by_cases h1 : k = 1
    · subst k
      exact ⟨1, 0, by simpa [expansion] using pl_coord (1 : Fin 2)⟩
    · by_cases h0 : k = 0
      · exact ⟨0, 0, by simpa [expansion, h1, h0] using pl_const (n := k + k) 1⟩
      · exact ⟨0, 0, by simpa [expansion, h1, h0] using pl_const (n := k + k) 0⟩
  · intro k
    exact ⟨0, 0, pl_const 0⟩

lemma expansion_momentFree (d : ℕ) (hd : 0 < d) : MomentFree (expansion d hd).φ := by
  intro k μ μ' u
  rfl

/-- The CDC limit is genuinely nonzero: the transposed output's mean is the expansion ratio d. -/
theorem expansion_classLimit (d : ℕ) (hd : 0 < d) :
    classLimit (expansion d hd) 2 false (fun u => u 1) = d := by
  have ht : classTest (expansion d hd) false (fun u : Fin 2 → ℝ => u 1) = expTest d hd := by
    funext u
    simp only [classTest, expansion, Bool.false_eq_true, ite_false]
    rw [sum_fin_pad 1 hd]
    simp [Spec.history, Spec.outputClass, expTest]
    rfl
  unfold classLimit
  rw [expansion_blocks, ht, exp_blockLimit]

/-- The witness's actual class-coordinate average converges to its nonzero transpose correction. -/
theorem expansion_master (d : ℕ) (hd : 0 < d) :
    CvP (fun m => (denseLaw (expansion d hd).blocks m).map (classRows (expansion d hd) m 2 false))
      (fun m x => (∑ q : Fin (m * (expansion d hd).size false), x q 1) /
        (m * (expansion d hd).size false : ℕ)) (d : ℝ) := by
  have h := classRows_master
    (blockPL_of_jointPL (expansion_jointPL d hd).1 (expansion_jointPL d hd).2)
    (momentFree_blocks (expansion_momentFree d hd)) 2 false (fun u => u 1) (PLx.coord 1)
  rw [expansion_classLimit] at h
  exact h

#print axioms blockPL_of_jointPL
#print axioms momentFree_blocks
#print axioms expansion_blocks
#print axioms expansion_classLimit
#print axioms expansion_master

end TensorEngine.Blocks.CDC
