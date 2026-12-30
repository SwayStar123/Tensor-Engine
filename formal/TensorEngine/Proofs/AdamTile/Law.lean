/- Joint initialization law. First prove an exact bijection for all entries
   of all matrices. Include free vector inits in the same iid family: AdamNet
   obtains them from disjoint normalized row sums, not single entries. -/
import TensorEngine.Proofs.AdamTile.Pass
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamTile

open AdamNet GenX

variable {Tag Mat Vec : Type} {p q : Mat → ℕ} {n : ℕ}

abbrev Entry (p q : Mat → ℕ) (Vec : Type) (n : ℕ) :=
  (Σ k, Fin (n * p k) × Fin (n * q k)) ⊕ Vec × Fin n

abbrev Cell (p q : Mat → ℕ) (Vec : Type) (n : ℕ) :=
  (Block p q × Fin n × Fin n) ⊕ Vec × Fin n

def address : Entry p q Vec n ≃ Cell p q Vec n where
  toFun
    | .inl ⟨k, u, v⟩ =>
      let i := finProdFinEquiv.symm u
      let j := finProdFinEquiv.symm v
      .inl (⟨k, i.2, j.2⟩, i.1, j.1)
    | .inr z => .inr z
  invFun
    | .inl (⟨k, a, b⟩, i, j) => .inl ⟨k, finProdFinEquiv (i, a), finProdFinEquiv (j, b)⟩
    | .inr z => .inr z
  left_inv := by
    rintro (⟨k, u, v⟩ | z)
    · simp only [Prod.mk.eta, Equiv.apply_symm_apply]
    · rfl
  right_inv := by
    rintro (⟨⟨k, a, b⟩, i, j⟩ | z) <;> simp

def denseW (z : Entry p q Vec n → ℝ) : Dense p q n := fun k i j => z (.inl ⟨k, i, j⟩)

def seedV (z : Entry p q Vec n → ℝ) : Vec → Fin n → ℝ := fun v i => z (.inr (v, i))

lemma split_cell (z : Entry p q Vec n → ℝ) (k : Block p q) (i j : Fin n) :
    splitW (denseW z) k i j = z (address.symm (.inl (k, i, j))) := rfl

variable [Fintype Mat] [Fintype Vec]

/-- Joint product law, not just Gaussian marginals. In particular take
    ν constant within each matrix, gaussianReal 0 (σ k ^ 2). -/
theorem split_iid (ν : Entry p q Vec n → Measure ℝ) [∀ x, IsProbabilityMeasure (ν x)] :
    MeasurePreserving (fun (z : Entry p q Vec n → ℝ) (x : Cell p q Vec n) => z (address.symm x))
      (Measure.pi ν) (Measure.pi fun x => ν (address.symm x)) :=
  (measurePreserving_piCongrLeft ν address.symm).symm

namespace Grid

variable [Fintype Tag] {K : Type} [Fintype K] (A : Net Tag K Vec) (ι : Block p q ↪ K) (T : ℕ)

def squareSeed (Ws : Idx (A.nMat T) n → ℝ) : Cell p q Vec n → ℝ
  | .inl (k, i, j) => A.W0 T Ws (ι k) i j
  | .inr (v, i) => A.g0 T Ws v i

def seed (Ws : Idx (A.nMat T) n → ℝ) : Entry p q Vec n → ℝ :=
  squareSeed A ι T Ws ∘ address

private def sel : Cell p q Vec n → Finset (Idx (A.nMat T) n)
  | .inl (k, i, j) => {(A.matIdx T (ι k), i, j)}
  | .inr (v, i) => rowSel (A.freshIdx T (A.vslot v)) i

omit [Fintype Mat] in
private lemma disjoint (x y : Cell p q Vec n) (h : x ≠ y) : Disjoint (sel A ι T x) (sel A ι T y) := by
  rw [Finset.disjoint_left]
  rintro ⟨m, i, j⟩ h₁ h₂
  rcases x with ⟨k, a, b⟩ | ⟨v, a⟩ <;> rcases y with ⟨l, u, w⟩ | ⟨v', u⟩ <;>
    simp only [sel, mem_singleton, Prod.mk.injEq, mem_rowSel] at h₁ h₂
  · exact h (by rw [ι.injective (Net.matIdx_inj (h₁.1.symm.trans h₂.1)), ← h₁.2.1, ← h₂.2.1, ← h₁.2.2, ← h₂.2.2])
  · exact Net.matIdx_ne_freshIdx _ _ (h₁.1.symm.trans h₂.1)
  · exact Net.matIdx_ne_freshIdx _ _ (h₂.1.symm.trans h₁.1)
  · exact h (by rw [Net.freshIdx_vslot_inj (h₁.1.symm.trans h₂.1), ← h₁.2, ← h₂.2])

theorem square_law (n : ℕ) :
    (matsLaw (A.nMat T) n).map (squareSeed A ι T) = stdG (Cell p q Vec n) := by
  classical
  refine map_matsLaw_sel (sel A ι T) ?_ (disjoint A ι T) (shape := id) measurable_id (Measure.map_id) ?_ ?_
  · intro hn x
    rcases x with ⟨k, i, j⟩ | ⟨v, i⟩ <;> simp [sel, card_rowSel, hn]
  · intro hn
    subst n
    infer_instance
  · intro Ws
    funext x
    rcases x with ⟨k, i, j⟩ | ⟨v, i⟩
    · simp [sel, squareSeed, Net.W0, blk]
    · simp [sel, squareSeed, Net.g0, Ops.linear_apply, rowSel, blk, div_eq_mul_inv]
      exact Or.inl rfl

/-- Any injective tile allocation, including one padded to a common cap,
    gives the joint iid law over rectangular matrices and vector seeds. -/
theorem seed_law (n : ℕ) :
    (matsLaw (A.nMat T) n).map (seed A ι T) = stdG (Entry p q Vec n) := by
  have hm : Measurable (squareSeed (n := n) A ι T) := by
    refine measurable_pi_iff.mpr fun x => ?_
    rcases x with ⟨k, i, j⟩ | ⟨v, i⟩
    · exact measurable_pi_apply _
    · exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)
  have he := (measurePreserving_piCongrLeft (fun _ : Cell p q Vec n => gaussianReal 0 1)
    (address : Entry p q Vec n ≃ Cell p q Vec n)).symm
  exact (he.comp (show MeasurePreserving (squareSeed A ι T) (matsLaw _ n) (stdG _) from
    ⟨hm, square_law A ι T n⟩)).map_eq

end Grid

namespace Rect

variable [Fintype Tag] (R : Rect p q Tag Vec) (T : ℕ)

def seed (Ws : Idx (R.compile.nMat T) n → ℝ) : Entry p q Vec n → ℝ :=
  Grid.seed R.compile (Function.Embedding.refl _) T Ws

lemma split_seed (Ws : Idx (R.compile.nMat T) n → ℝ) :
    splitW (denseW (R.seed T Ws)) = R.compile.W0 T Ws := by
  funext k i j
  rw [split_cell]
  simp only [seed, Grid.seed, Function.comp_apply, Equiv.apply_symm_apply]
  rfl

theorem seed_law (n : ℕ) :
    (matsLaw (R.compile.nMat T) n).map (R.seed T) = stdG (Entry p q Vec n) :=
  Grid.seed_law R.compile (Function.Embedding.refl _) T n

end Rect
end TensorEngine.Programs.AdamTile
