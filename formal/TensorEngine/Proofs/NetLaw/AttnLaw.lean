/- The iid law of an attention network and its transport from program arrays: W_Q, W_K, W_V (n × n) and the network
   law `netLawD` (embedding U (n × d), W_O as its W, readout v), all entries iid N(0, 1) (`attnLawD`). Reading
   W_Q, W_K, W_V, W_O from blocks 0-3, U's columns from blocks 4, ..., d + 3 and v from block d + 4 (`stdAttnD`)
   pushes the array law forward to `attnLawD` (`matsLaw_map_stdAttnD`: normalised row sums of disjoint coordinate
   sets, `Blocks.map_sel_sum_var`), so program-array limits hold under it (`attnLawD_tendsto`). -/
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-- The weights of an attention network: W_Q, W_K, W_V and (U, W_O, v). -/
abbrev AttnW (d n : ℕ) : Type :=
  (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → Fin n → ℝ) ×
    ((Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))

/-- The iid attention network law: all entries independent N(0, 1). -/
def attnLawD (d n : ℕ) : Measure (AttnW d n) :=
  (Limits.weightLaw n n).prod ((Limits.weightLaw n n).prod ((Limits.weightLaw n n).prod (netLawD d n)))

variable {M n d : ℕ} (hM : d + 4 < M)

/-- The standard read-off: W_Q, W_K, W_V, W_O = blocks 0-3, U's column j = block j + 4, v = block d + 4. -/
def stdAttnD (Ws : Idx M n → ℝ) : AttnW d n :=
  (blk Ws ⟨0, by omega⟩, blk Ws ⟨1, by omega⟩, blk Ws ⟨2, by omega⟩,
    blockNetworkD Ws ⟨3, by omega⟩ ⟨d + 4, hM⟩ fun j => ⟨j + 4, by omega⟩)

/-- The index set of the attention weights' entries. -/
abbrev AttnIdx (d n : ℕ) : Type :=
  (Fin n × Fin n) ⊕ ((Fin n × Fin n) ⊕ ((Fin n × Fin n) ⊕ ((Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n))))

-- instance search gives up on the five nested sums
instance : DecidableEq (AttnIdx d n) := instDecidableEqSum

/-- The coordinates of the array that each attention weight sums. -/
def selA : AttnIdx d n → Finset (Idx M n)
  | .inl (i, j) => {(⟨0, by omega⟩, i, j)}
  | .inr (.inl (i, j)) => {(⟨1, by omega⟩, i, j)}
  | .inr (.inr (.inl (i, j))) => {(⟨2, by omega⟩, i, j)}
  | .inr (.inr (.inr k)) => selD ⟨3, by omega⟩ ⟨d + 4, hM⟩ (fun j => ⟨j + 4, by omega⟩) k

/-- Reshape the entries into the attention weights. -/
def shapeA (y : AttnIdx d n → ℝ) : AttnW d n :=
  (fun i j => y (.inl (i, j)), fun i j => y (.inr (.inl (i, j))), fun i j => y (.inr (.inr (.inl (i, j)))),
    shapeD fun k => y (.inr (.inr (.inr k))))

lemma stdG_map_shapeA : (stdG (AttnIdx d n)).map shapeA = attnLawD d n := by
  have hW : MeasurePreserving (fun (x : Fin n × Fin n → ℝ) (i : Fin n) (j : Fin n) => x (i, j))
      (stdG (Fin n × Fin n)) (Limits.weightLaw n n) := ⟨by fun_prop, Blocks.stdG_nested n n⟩
  have hD : MeasurePreserving shapeD (stdG ((Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n))) (netLawD d n) :=
    ⟨by unfold shapeD; fun_prop, stdG_map_shapeD⟩
  have h3 := measurePreserving_sumPiEquivProdPi
    (X := fun _ : (Fin n × Fin n) ⊕ ((Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)) => ℝ) fun _ => gaussianReal 0 1
  have h2 := measurePreserving_sumPiEquivProdPi
    (X := fun _ : (Fin n × Fin n) ⊕ ((Fin n × Fin n) ⊕ ((Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n))) => ℝ)
    fun _ => gaussianReal 0 1
  have h1 := measurePreserving_sumPiEquivProdPi (X := fun _ : AttnIdx d n => ℝ) fun _ => gaussianReal 0 1
  exact ((hW.prod ((hW.prod ((hW.prod hD).comp h3)).comp h2)).comp h1).map_eq

lemma measurable_stdAttnD : Measurable (stdAttnD (n := n) (d := d) hM) :=
  (measurable_blk _).prodMk ((measurable_blk _).prodMk ((measurable_blk _).prodMk (measurable_blockNetworkD _ _ _)))

variable {hM}

lemma selA_card (hn : 0 < n) (k : AttnIdx d n) : 0 < (selA (M := M) hM k).card := by
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | ⟨i, j⟩ | k
  · simp [selA]
  · simp [selA]
  · simp [selA]
  · exact selD_card hn k

/-- The block of every coordinate of a network entry is 3, d + 4 or j + 4. -/
lemma selD_block {k : (Fin n × Fin d) ⊕ ((Fin n × Fin n) ⊕ Fin n)} {a : Idx M n}
    (h : a ∈ selD ⟨3, by omega⟩ ⟨d + 4, hM⟩ (fun j => ⟨j + 4, by omega⟩) k) : 3 ≤ (a.1 : ℕ) := by
  rw [mem_selD] at h
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | i <;> simp only [selP] at h
  · rw [h.1]
    simp
  · rw [h]
  · rw [h.1]
    simp

lemma selA_disjoint (k k' : AttnIdx d n) (hk : k ≠ k') : Disjoint (selA (M := M) hM k) (selA hM k') := by
  rw [Finset.disjoint_left]
  intro a h h'
  rcases k with ⟨i, j⟩ | ⟨i, j⟩ | ⟨i, j⟩ | k <;> rcases k' with ⟨i', j'⟩ | ⟨i', j'⟩ | ⟨i', j'⟩ | k' <;>
    simp only [selA, Finset.mem_singleton] at h h' <;>
    first
    | (subst h; simp only [Prod.mk.injEq, Fin.ext_iff] at h'; omega)
    | (subst h; have := selD_block h'; simp at this)
    | (subst h'; have := selD_block h; simp at this)
    | (subst h; simp only [Prod.mk.injEq] at h'; exact hk (by rw [h'.2.1, h'.2.2]))
    | exact Finset.disjoint_left.1 (selD_disjoint (fun a b h => Fin.ext (by simpa using h))
        (fun j h => by simp [Fin.ext_iff] at h) (fun j h => by simp [Fin.ext_iff] at h; omega)
        (by simp [Fin.ext_iff]) k k' (fun h => hk (by rw [h]))) h h'

/-- **The standard read-off has the iid attention network law.** -/
theorem matsLaw_map_stdAttnD : (matsLaw M n).map (stdAttnD (d := d) hM) = attnLawD d n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : IsProbabilityMeasure ((matsLaw M 0).map (stdAttnD (d := d) hM)) := inferInstance
    have : IsProbabilityMeasure (attnLawD d 0) := by
      unfold attnLawD netLawD Limits.weightLaw
      infer_instance
    ext s -
    rcases s.eq_empty_or_nonempty with rfl | hs
    · simp
    · rw [Subsingleton.eq_univ_of_nonempty hs, measure_univ, measure_univ]
  have hsum := Blocks.map_sel_sum_var (selA hM) (selA_card hn) selA_disjoint
  have e : stdAttnD (d := d) hM =
      shapeA ∘ fun (x : Idx M n → ℝ) k => (∑ a ∈ selA hM k, x a) / Real.sqrt (selA hM k).card := by
    funext Ws
    refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext (funext fun i => funext fun j => ?_)
      (Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext (funext fun i => funext fun j => ?_)
      (Prod.ext (funext fun i => funext fun j => ?_) (funext fun i => ?_))))) <;>
      simp [stdAttnD, shapeA, selA, blockNetworkD, shapeD, selD, gaussianColumn, blk, div_eq_mul_inv] <;>
      exact Or.inl rfl
  rw [e, ← Measure.map_map (by unfold shapeA shapeD; fun_prop) (by fun_prop), ← stdG_idx, hsum, stdG_map_shapeA]

/-- **Transfer to the iid attention network law**: convergence in probability of a measurable observable of the
    network read off the program's array holds under `attnLawD`. -/
theorem attnLawD_tendsto (F : ∀ n, AttnW d n → ℝ) (hF : ∀ n, Measurable (F n)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |F n (stdAttnD hM Ws) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |F n θ - L|}) atTop (𝓝 0) := by
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  dsimp only
  rw [← matsLaw_map_stdAttnD (hM := hM), Measure.map_apply (measurable_stdAttnD hM)
    (measurableSet_le measurable_const (((hF n).sub_const _).abs))]
  rfl

end TensorEngine.Programs.GenX
