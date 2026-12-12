/- A dense rectangular two-weight ReLU MLP: m → d m → m. The executed output's
   empirical second moment converges to 1/2 for every fixed positive expansion d. -/
import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.Proofs.Blocks.SingleUse
import TensorEngine.Proofs.Blocks.Moe
import TensorEngine.Proofs.Blocks.GaussLin
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks.RectMLP

open Programs Programs.GenX Programs.GenX.NonSmooth

/-- Independent up and down matrices, both using their own fan-in normalization. -/
abbrev spec (d : ℕ) (hd : 0 < d) : Spec d :=
  Spec.mk' 2 (fun w => if w = 0 then d else 1) (fun w => if w = 0 then 1 else d)
    (fun k => if k = 0 then 0 else 1) (fun _ => false) (fun _ => 1)
    (fun k _ u b => if k = 0 then 1 else if k = 1 then Ops.relu (rdc u 0 b) else 0)
    (fun _ _ _ => 0) hd (fun _ => by split_ifs <;> omega) (fun _ => by split_ifs <;> omega)

variable (d : ℕ) (hd : 0 < d)

lemma regular : BlockPL (spec d hd) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * d) → ℝ =>
    if k = 0 then 1 else if k = 1 then Ops.relu (rdc (viewB v) 0 b) else 0)
  split_ifs
  · exact PLx.const 1
  · apply plx_lip_rdc _ _ _ _ Ops.relu 1 zero_le_one
    intro x y
    simpa only [Ops.relu_real, one_mul] using abs_max_sub_max_le_abs x y 0
  · exact PLx.const 0

lemma momentFree : BlockMomentFree (spec d hd) := fun _ _ _ _ _ => rfl

lemma singleUse : SingleUse (spec d hd) 2 := by
  constructor
  · intro w w' a a' b b' h
    have h1 := finProdFinEquiv.injective h
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  · intro k k' hkk hk'
    have hk : k = 0 := by omega
    have hk' : k' = 1 := by omega
    subst k
    subst k'
    norm_num [spec, Spec.mk']

/-- The finite-width executed network, with input the constant vector 1. -/
def run (m : ℕ) (W : DIdx (spec d hd) m → ℝ) : Fin (m * 1) → ℝ :=
  Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
    (fun p => Ops.relu (Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0) (fun _ => 1) p))

lemma hidden (m : ℕ) (W : DIdx (spec d hd) m → ℝ) (j : Fin m) (b : Fin d) :
    bvars (spec d hd) m W 1 j 0 b =
      Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0) (fun _ => 1) (finProdFinEquiv (j, b)) := by
  change bnext (spec d hd) m W (bvars (spec d hd) m W 0) j b = _
  have hi : binp (spec d hd) m (bvars (spec d hd) m W 0) = fun _ _ => 1 := by
    funext j b
    simp [binp]
  change readOut m d (Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0)
    (flatIn m 1 (binp (spec d hd) m (bvars (spec d hd) m W 0)))) j b = _
  rw [hi, flatIn_const m d hd]
  simp only [readOut, dite_true, b.isLt, Fin.eta]
  rfl

/-- The block semantics is exactly the two dense executed `Ops.linear` calls. -/
theorem executed (m : ℕ) (W : DIdx (spec d hd) m → ℝ) (j : Fin m) :
    bvars (spec d hd) m W 2 j 1 ⟨0, hd⟩ = run d hd m W (finProdFinEquiv (j, (0 : Fin 1))) := by
  change bnext (spec d hd) m W (bvars (spec d hd) m W 1) j ⟨0, hd⟩ = _
  have hi : flatIn m d (binp (spec d hd) m (bvars (spec d hd) m W 1)) =
      fun p => Ops.relu (Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0) (fun _ => 1) p) := by
    funext p
    obtain ⟨⟨j, b⟩, rfl⟩ := finProdFinEquiv.surjective p
    rw [flatIn_flat le_rfl]
    change 1 * Ops.relu (rdc (bvars (spec d hd) m W 1 j) 0 (Fin.castLE le_rfl b)) = _
    simp only [one_mul, Fin.castLE_refl, rdc, Nat.zero_lt_one, b.isLt, dite_true, Fin.eta]
    exact congrArg Ops.relu (hidden d hd m W j b)
  change readOut m 1 (Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
    (flatIn m d (binp (spec d hd) m (bvars (spec d hd) m W 1)))) j ⟨0, hd⟩ = _
  rw [hi]
  rfl

lemma first_bell (a b : Fin d) :
    bell (spec d hd) (b + d * a) = if b = ⟨0, hd⟩ then 1 else 0 := by
  have h := bell_embed (S := spec d hd) (by intros; rfl) rfl rfl a b
  change bell (spec d hd) (0 * (d * d) + (b + d * a)) =
    (if (a : ℕ) < d ∧ (b : ℕ) < 1 then 1 else 0) at h
  simp only [Nat.zero_mul, Nat.zero_add, a.isLt, true_and, Nat.lt_one_iff] at h
  convert h using 1
  simp only [Fin.ext_iff]

lemma first_row {N : ℕ} (hN : d * d ≤ N) (ξ : Fin N → ℝ) (a : Fin d) :
    asmRow d (diagRow (bell (spec d hd)) ξ) 0 a =
      ξ ⟨d * a, by have := a.isLt; nlinarith⟩ := by
  unfold asmRow
  have hterm : ∀ b : Fin d,
      rd (diagRow (bell (spec d hd)) ξ) (0 * (d * d) + (b + d * a)) =
      if b = ⟨0, hd⟩ then ξ ⟨d * a, by have := a.isLt; nlinarith⟩ else 0 := by
    intro b
    have hi : (b : ℕ) + d * a < N := by
      have := b.isLt
      have := a.isLt
      nlinarith
    simp only [Nat.zero_mul, Nat.zero_add, rd, dite_eq_left hi, diagRow, first_bell]
    split_ifs with hb
    · subst b
      simp
    · simp
  simp_rw [hterm]
  simp

lemma second_bell_sq (b : Fin d) :
    bell (spec d hd) (d * d + b) ^ 2 = 1 / (2 * (d : ℝ)) := by
  have he : eσ (spec d hd) (d * d + b) = 1 / Real.sqrt d := by
    have h := block_div hd 1 (⟨0, hd⟩ : Fin d) b
    simpa [eσ, spec, Spec.mk'] using congrArg (fun k => (1 : ℝ) /
      Real.sqrt ((spec d hd).dI ((spec d hd).mat k))) h
  have hp : ∀ u : Fin (d * d + b) → ℝ, eφ (spec d hd) (d * d + b) 0 u =
      Ops.relu (asmRow d u 0 b) := by
    intro u
    have hv : (d * d + (b : ℕ)) / (d * d) = 1 := by
      simpa using block_div hd 1 (⟨0, hd⟩ : Fin d) b
    have hs : (spec d hd).sub (d * d + b) = (⟨0, hd⟩, b) := by
      simpa using sub_block (spec d hd) 1 (⟨0, hd⟩ : Fin d) b
    unfold eφ
    simp only [hv, hs]
    simp [Spec.outD, Spec.inD, rdc, b.isLt, Nat.ne_of_gt hd]
  rw [bell_eq, Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)]
  simp_rw [he, hp, first_row d hd (Nat.le_add_right _ _), mul_pow]
  rw [integral_const_mul]
  have hc : ∫ ξ : Fin (d * d + b) → ℝ,
      Ops.relu (ξ ⟨d * b, by have := b.isLt; nlinarith⟩) ^ 2 ∂stdPi (d * d + b) = 1 / 2 := by
    have hm := map_coord (⟨d * b, by have := b.isLt; nlinarith⟩ : Fin (d * d + b))
    have hi := integral_map (μ := stdG (Fin (d * d + b)))
      (φ := fun ξ : Fin (d * d + b) → ℝ => ξ ⟨d * b, by have := b.isLt; nlinarith⟩)
      (f := fun x : ℝ => Ops.relu x ^ 2) (measurable_pi_apply _).aemeasurable
      (measurable_relu.pow_const 2).aestronglyMeasurable
    rw [hm] at hi
    exact hi.symm.trans (by simpa using Core.Moment.relu_second 1)
  rw [hc, div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
  ring

/-- A test of the output's empirical second moment. -/
def energy (r : Fin 2 → Fin d → ℝ) : ℝ := r 1 ⟨0, hd⟩ ^ 2

lemma energy_pl : PLx (blockFlat (energy d hd)) := by
  change PLx (fun v : Fin (2 * d) → ℝ => v (finProdFinEquiv ((1 : Fin 2), (⟨0, hd⟩ : Fin d))) ^ 2)
  simpa only [sq] using
    (PLx.coord (finProdFinEquiv ((1 : Fin 2), (⟨0, hd⟩ : Fin d)))).mul
      (PLx.coord (finProdFinEquiv ((1 : Fin 2), (⟨0, hd⟩ : Fin d))))

/-- The rectangular program's Gaussian-limit output energy is exactly 1/2. -/
theorem limit_energy : blockLimit (spec d hd) 2 (energy d hd) = 1 / 2 := by
  have hr : ∀ ξ : Fin (2 * (d * d)) → ℝ,
      energy d hd (blockZ (spec d hd) 2 ξ) =
      (∑ b : Fin d, bell (spec d hd) (d * d + b) *
        ξ ⟨d * d + b, by have := b.isLt; nlinarith⟩) ^ 2 := by
    intro ξ
    unfold energy
    rw [blockZ_singleUse (singleUse d hd) (by intros; rfl)]
    congr 1
    unfold asmRow
    refine Finset.sum_congr rfl fun b _ => ?_
    have hi : d * d + (b : ℕ) < 2 * (d * d) := by have := b.isLt; nlinarith
    simp [rd, diagRow, hi]
  unfold blockLimit
  simp_rw [hr, sq]
  rw [integral_lin_mul_lin (e := fun b : Fin d =>
    (⟨d * d + b, by have := b.isLt; nlinarith⟩ : Fin (2 * (d * d))))
    (fun a b h => Fin.ext (by
      have hh := congrArg Fin.val h
      change d * d + (a : ℕ) = d * d + (b : ℕ) at hh
      omega))]
  have hb : ∀ b : Fin d, bell (spec d hd) (d * d + b) * bell (spec d hd) (d * d + b) =
      1 / (2 * (d : ℝ)) := fun b => (pow_two _).symm.trans (second_bell_sq d hd b)
  simp_rw [hb]
  have hd' : (d : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The executed m → d m → m ReLU MLP has empirical output energy tending to 1/2 in probability. -/
theorem master (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (spec d hd) m {W |
      ε ≤ |(∑ j : Fin m, run d hd m W (finProdFinEquiv (j, (0 : Fin 1))) ^ 2) / m - 1 / 2|})
      atTop (𝓝 0) := by
  have h := block_master_free (spec d hd) (regular d hd) (momentFree d hd) 2
    (energy d hd) (energy_pl d hd) ε hε
  rw [limit_energy] at h
  simpa only [energy, executed] using h

/-- The same limit, stated with the executed mean-square reduction. -/
theorem master_meanSquare (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (spec d hd) m {W |
      ε ≤ |Ops.meanSquare (m * 1) (run d hd m W) - 1 / 2|}) atTop (𝓝 0) := by
  have h := master d hd ε hε
  have hm : ∀ m (W : DIdx (spec d hd) m → ℝ), Ops.meanSquare (m * 1) (run d hd m W) =
      (∑ j : Fin m, run d hd m W (finProdFinEquiv (j, (0 : Fin 1))) ^ 2) / m := by
    intro m W
    rw [Ops.meanSquare_eq, sum_flat]
    simp
  simpa only [hm] using h

#print axioms executed
#print axioms limit_energy
#print axioms master
#print axioms master_meanSquare

end TensorEngine.Blocks.RectMLP
