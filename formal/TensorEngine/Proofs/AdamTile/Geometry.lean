/- The fixed-ratio width ray and the actual flat contractions. The coordinate order is
   that of Blocks: coordinate (i,a) is channel a at growing index i. -/
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.Blocks.Embed

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamTile

open AttentionAdam Blocks

/-- On positive growing extents, the coarsest common square tiling. Include the
    group count among the extents when groups must stay local to a row. -/
def width (ds : List ℕ) := ds.foldr Nat.gcd 0

lemma width_dvd {ds : List ℕ} {d : ℕ} (h : d ∈ ds) : width ds ∣ d := by
  induction ds with
  | nil => simp at h
  | cons a ds ih =>
    change Nat.gcd a (width ds) ∣ d
    rcases List.mem_cons.mp h with rfl | hd
    · exact Nat.gcd_dvd_left _ _
    · exact dvd_trans (Nat.gcd_dvd_right _ _) (ih hd)

/-- Derive the square width from the shapes themselves; all tile counts
    computed from the unit trace work unchanged on the entire integer ray. -/
theorem width_ray (ds : List ℕ) (r : ℕ) :
    width (ds.map (r * ·)) = r * width ds ∧
    ∀ d ∈ ds, r * d = width (ds.map (r * ·)) * (d / width ds) := by
  have hw : width (ds.map (r * ·)) = r * width ds := by
    induction ds with
    | nil => simp [width]
    | cons a ds ih =>
      change Nat.gcd (r * a) (width (ds.map (r * ·))) = r * Nat.gcd a (width ds)
      rw [ih, Nat.gcd_mul_left]
  refine ⟨hw, fun d hd => ?_⟩
  rw [hw, mul_assoc, Nat.mul_div_cancel' (width_dvd hd)]

/-- Fan-in gauge with any fixed init constant. The forward AND transpose
    use the input channel count, not the output channel count. -/
theorem fan_gauge (n q : ℕ) (σ : ℝ) :
    σ / Real.sqrt (↑(n * q : ℕ)) = (σ / Real.sqrt q) / Real.sqrt n := by
  rw [div_eq_mul_one_div σ, scale_eq]
  ring

/-- Alternatively the caller has the engine's width exponent −1/2 and
    a tuned base std, rather than a fan-normalized coefficient. -/
theorem ray_gauge {ds : List ℕ} {d : ℕ} (h : d ∈ ds) (hd : 0 < d) (r : ℕ) (σ : ℝ) :
    σ * (r : ℝ) ^ (-(1 / 2 : ℝ)) =
      (σ * Real.sqrt (width ds)) / Real.sqrt (width (ds.map (r * ·))) := by
  have hw : 0 < width ds := Nat.pos_of_dvd_of_pos (width_dvd h) hd
  have hs : Real.sqrt (width ds) ≠ 0 := by positivity
  rw [(width_ray ds r).1, Nat.cast_mul, Real.sqrt_mul (Nat.cast_nonneg _),
    Real.rpow_neg (Nat.cast_nonneg r), ← Real.sqrt_eq_rpow, mul_div_mul_right _ _ hs, div_eq_mul_inv]

variable {n p q : ℕ}

/-- A square tile is shared by all uses in either orientation. -/
def tile (a : Fin p) (b : Fin q) (W : Fin (n * p) → Fin (n * q) → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => W (finProdFinEquiv (i, a)) (finProdFinEquiv (j, b))

lemma forward (W : Fin (n * p) → Fin (n * q) → ℝ) (c : ℝ) (x : Fin n → Fin q → ℝ)
    (i : Fin n) (a : Fin p) :
    Ops.linear (c / Real.sqrt n) W (flatIn n q x) (finProdFinEquiv (i, a)) =
      c * ∑ b, Ops.linear (1 / Real.sqrt n) (tile a b W) (fun j => x j b) i := by
  simp only [Ops.linear_apply, tile]
  rw [sum_flat, Finset.sum_comm, ← Finset.sum_mul]
  simp only [flatIn_flat (le_refl q), Fin.castLE_refl]
  ring

lemma transpose (W : Fin (n * p) → Fin (n * q) → ℝ) (c : ℝ) (x : Fin n → Fin p → ℝ)
    (j : Fin n) (b : Fin q) :
    Ops.linearT (c / Real.sqrt n) W (flatIn n p x) (finProdFinEquiv (j, b)) =
      c * ∑ a, Ops.linearT (1 / Real.sqrt n) (tile a b W) (fun i => x i a) j := by
  simp only [Ops.linearT_apply, tile]
  rw [sum_flat, Finset.sum_comm, ← Finset.sum_mul]
  simp only [flatIn_flat (le_refl p), Fin.castLE_refl]
  ring

def stateTile (a : Fin p) (b : Fin q) (S : MatrixState (n * p) (n * q)) : MatrixState n n :=
  ⟨tile a b S.weight, tile a b S.first, tile a b S.second⟩

/-- No rescaling, mixing or restart of moments, for arbitrary pre-step state. -/
theorem step_tile (a : Fin p) (b : Fin q) (cfg : AdamMlp.Cfg) (lr : ℝ) (s : ℕ)
    (g : Fin (n * p) → Fin (n * q) → ℝ) (S : MatrixState (n * p) (n * q)) :
    stateTile a b (matrixStep cfg lr s g S) =
      matrixStep cfg lr s (tile a b g) (stateTile a b S) := rfl

end TensorEngine.Programs.AdamTile
