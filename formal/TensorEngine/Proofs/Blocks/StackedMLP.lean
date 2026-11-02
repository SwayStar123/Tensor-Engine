/- Broadcast head stacks use one `Ops.linear` per member. Flattening their rows is
   exactly one dense matrix, including the sum of the members' backward actions.
   This is the broadcast einsum of `torch_ops.grouped`, checked by the engine tests. -/
import TensorEngine.Proofs.Blocks.RectMLP

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks.StackedMLP

open Programs

/-- A broadcast stack: every head reads the same input. -/
def broadcast {H dh n : ℕ} (scale : ℝ) (W : Fin H → Fin dh → Fin n → ℝ)
    (x : Fin n → ℝ) : Fin H → Fin dh → ℝ := fun h => Ops.linear scale (W h) x

/-- The group and output-coordinate axes become the dense output axis. -/
def flattenWeights {H dh n : ℕ} (W : Fin H → Fin dh → Fin n → ℝ) :
    Fin (H * dh) → Fin n → ℝ := fun p => W (finProdFinEquiv.symm p).1 (finProdFinEquiv.symm p).2

/-- Exact forward reshape, for arbitrary activation, weights and inputs. -/
theorem flatten_broadcast {H dh n : ℕ} (scale : ℝ) (W : Fin H → Fin dh → Fin n → ℝ)
    (x : Fin n → ℝ) (act : ℝ → ℝ) :
    flatIn H dh (fun h a => act (broadcast scale W x h a)) =
      fun p => act (Ops.linear scale (flattenWeights W) x p) := by
  funext p
  obtain ⟨⟨h, a⟩, rfl⟩ := finProdFinEquiv.surjective p
  rw [flatIn_flat le_rfl]
  simp only [Fin.castLE_refl, broadcast, Ops.linear_apply, flattenWeights, Equiv.symm_apply_apply]

/-- The broadcast input gradient sums the headwise transposed matrix actions. -/
theorem transpose_broadcast {H dh n : ℕ} (scale : ℝ) (W : Fin H → Fin dh → Fin n → ℝ)
    (y : Fin H → Fin dh → ℝ) (i : Fin n) :
    Ops.linearT scale (flattenWeights W) (flatIn H dh y) i =
      ∑ h, Ops.linearT scale (W h) (y h) i := by
  rw [Ops.linearT_apply, sum_flat]
  simp_rw [flatIn_flat le_rfl]
  simp only [flattenWeights, Equiv.symm_apply_apply, Fin.castLE_refl, Ops.linearT_apply]
  rw [Finset.sum_mul]

variable (dh : ℕ) (hdh : 0 < dh)

/-- The m independent head matrices, each of shape dh × m. -/
def up (m : ℕ) (W : DIdx (RectMLP.spec dh hdh) m → ℝ) : Fin m → Fin dh → Fin (m * 1) → ℝ :=
  fun h a i => wblk W 0 (finProdFinEquiv (h, a)) i

/-- Reading the head stack preserves the iid Gaussian entry law. -/
theorem up_law (m : ℕ) :
    (denseLaw (RectMLP.spec dh hdh) m).map (fun W (x : Fin m × Fin dh × Fin (m * 1)) =>
      up dh hdh m W x.1 x.2.1 x.2.2) = stdG (Fin m × Fin dh × Fin (m * 1)) := by
  apply stdG_map_comp (g := fun x : Fin m × Fin dh × Fin (m * 1) =>
    (⟨0, finProdFinEquiv (x.1, x.2.1), x.2.2⟩ : DIdx (RectMLP.spec dh hdh) m))
  intro a b h
  have hpair := eq_of_heq (Sigma.mk.inj_iff.1 h).2
  have hrow := finProdFinEquiv.injective (Prod.mk.inj hpair).1
  exact Prod.ext (Prod.mk.inj hrow).1 (Prod.ext (Prod.mk.inj hrow).2 (Prod.mk.inj hpair).2)

/-- Per-head projections, coordinatewise ReLU, merge, and dense down projection. -/
def run (m : ℕ) (W : DIdx (RectMLP.spec dh hdh) m → ℝ) : Fin (m * 1) → ℝ :=
  Ops.linear (1 / Real.sqrt (m * dh : ℕ)) (wblk W 1)
    (flatIn m dh (fun h a => Ops.relu
      (broadcast (1 / Real.sqrt (m * 1 : ℕ)) (up dh hdh m W) (fun _ => 1) h a)))

/-- Equality with the dense network at every width and every value of the weights. -/
theorem executed (m : ℕ) (W : DIdx (RectMLP.spec dh hdh) m → ℝ) :
    run dh hdh m W = RectMLP.run dh hdh m W := by
  unfold run
  rw [flatten_broadcast]
  have hW : flattenWeights (up dh hdh m W) = wblk W 0 := by
    funext p i
    exact congrArg (fun q : Fin (m * dh) => wblk W 0 q i) (finProdFinEquiv.apply_symm_apply p)
  rw [hW]
  rfl

/-- Fixed head dimension dh > 0, m growing heads: the executed output energy tends to 1/2. -/
theorem master (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (RectMLP.spec dh hdh) m {W |
      ε ≤ |Ops.meanSquare (m * 1) (run dh hdh m W) - 1 / 2|}) atTop (𝓝 0) := by
  simpa only [executed] using RectMLP.master_meanSquare dh hdh ε hε

#print axioms flatten_broadcast
#print axioms transpose_broadcast
#print axioms up_law
#print axioms executed
#print axioms master

end TensorEngine.Blocks.StackedMLP
