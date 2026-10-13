/- Non-vacuity witness for the TrainedDeep theorems, part 1: a concrete pre-norm stack on a ray where WIDTH AND DEPTH
   grow. Axes "width" and "depth", both with rate 1; sizes d0 = d3 = 1, n = m = ceil(N) + 1 (Theta(N), exponent width^1),
   L = ceil(N) + 1 blocks (Theta(N), exponent depth^1); independent standard Gaussian init matrices at the engine's
   scales (W_e = Z, the blocks' W_a, W_b = N^(-1/2) Z, W_out = N^(-1) Z), input 1, norm eps 1, a trivial training
   history for `net1` / `netH` (every grown part and step is zero: Adam with learning rate 0; `Hist` allows others). The branch multiplier is a parameter:
   depth^-1 (alpha = 1) or depth^-1/2 (alpha = 1/2). The probability space of width N is the product of one standard
   Gaussian per entry of the 2 L(N) + 2 matrices. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedRules.WitnessSpace

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory
open scoped Classical

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-! ### sizes, ray -/

def d0 : ℝ → ℕ := fun _ => 1
noncomputable def n : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
noncomputable def m : ℝ → ℕ := n
def d3 : ℝ → ℕ := fun _ => 1
noncomputable def Lb : ℝ → ℕ := fun N => ⌈N⌉₊ + 1

/-- The ray: two axes, "width" and "depth", both growing like N. -/
def A : Finset String := {"width", "depth"}
def r : String → ℝ := fun _ => 1

theorem val_width (q : ℚ) : val A r (PreNorm.width q) = q := by
  simp [Exp.val, A, r, PreNorm.width, Exp.get, Finset.sum_pair]

theorem val_depth (q : ℚ) : val A r (PreNorm.depth q) = q := by
  simp [Exp.val, A, r, PreNorm.depth, Exp.get, Finset.sum_pair]

theorem theta_n : SizeTheta A r n (PreNorm.width 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_width]
  simp only [Rat.cast_one, Real.rpow_one, n, Nat.cast_add, Nat.cast_one, one_mul]
  refine ⟨?_, ?_⟩
  · linarith [Nat.le_ceil N]
  · linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]

theorem theta_m : SizeTheta A r m (PreNorm.width 1) := theta_n

theorem theta_L : SizeTheta A r Lb (PreNorm.depth 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_depth]
  simp only [Rat.cast_one, Real.rpow_one, Lb, Nat.cast_add, Nat.cast_one, one_mul]
  refine ⟨?_, ?_⟩
  · linarith [Nat.le_ceil N]
  · linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]

theorem theta_d0 : SizeTheta A r d0 Exp.one :=
  ⟨1, 1, one_pos, one_pos, fun N hN => by simp [d0, val_one]⟩

theorem theta_d3 : SizeTheta A r d3 Exp.one :=
  ⟨1, 1, one_pos, one_pos, fun N hN => by simp [d3, val_one]⟩

theorem r_nonneg : ∀ a, 0 ≤ r a := fun a => by simp [r]

/-! ### the probability spaces -/

abbrev Idx (N : ℝ) : Type :=
  (Fin (n N) × Fin (d0 N)) ⊕ (Fin (Lb N) × Fin (m N) × Fin (n N)) ⊕ (Fin (Lb N) × Fin (n N) × Fin (m N)) ⊕
    (Fin (d3 N) × Fin (n N))

/-- Independent standard Gaussians, one per entry of the 2 L(N) + 2 init matrices. -/
def Om (N : ℝ) : Type := Idx N → ℝ

instance (N : ℝ) : MeasurableSpace (Om N) := inferInstanceAs (MeasurableSpace (Idx N → ℝ))

noncomputable instance (N : ℝ) : MeasureSpace (Om N) := ⟨gaussPi (Idx N)⟩

instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om N)) :=
  inferInstanceAs (IsProbabilityMeasure (gaussPi (Idx N)))

def Ze (N : ℝ) (i : Fin (n N)) (j : Fin (d0 N)) (ω : Om N) : ℝ := ω (Sum.inl (i, j))

/-- The blocks' first matrices (zero for l ≥ L(N): unused). -/
noncomputable def Za (l : ℕ) (N : ℝ) (i : Fin (m N)) (j : Fin (n N)) (ω : Om N) : ℝ :=
  if h : l < Lb N then ω (Sum.inr (Sum.inl (⟨l, h⟩, i, j))) else 0

noncomputable def Zb (l : ℕ) (N : ℝ) (i : Fin (n N)) (j : Fin (m N)) (ω : Om N) : ℝ :=
  if h : l < Lb N then ω (Sum.inr (Sum.inr (Sum.inl (⟨l, h⟩, i, j)))) else 0

def Zo (N : ℝ) (i : Fin (d3 N)) (j : Fin (n N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inr (Sum.inr (i, j))))

theorem measurable_Ze (N : ℝ) (i j) : Measurable (Ze N i j) := measurable_pi_apply _
theorem measurable_Zo (N : ℝ) (i j) : Measurable (Zo N i j) := measurable_pi_apply _
theorem measurable_Za (l : ℕ) (N : ℝ) (i j) : Measurable (Za l N i j) := by
  unfold Za; split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const
theorem measurable_Zb (l : ℕ) (N : ℝ) (i j) : Measurable (Zb l N i j) := by
  unfold Zb; split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const

theorem Za_eq {l : ℕ} {N : ℝ} (h : l < Lb N) (i j) :
    Za l N i j = fun ω : Om N => ω (Sum.inr (Sum.inl (⟨l, h⟩, i, j))) := by
  funext ω; simp [Za, h]

theorem Zb_eq {l : ℕ} {N : ℝ} (h : l < Lb N) (i j) :
    Zb l N i j = fun ω : Om N => ω (Sum.inr (Sum.inr (Sum.inl (⟨l, h⟩, i, j)))) := by
  funext ω; simp [Zb, h]

theorem hasLaw_Ze (N : ℝ) (i j) : HasLaw (Ze N i j) (gaussianReal 0 1) := hasLaw_coord (ι := Idx N) (Sum.inl (i, j))
theorem hasLaw_Zo (N : ℝ) (i j) : HasLaw (Zo N i j) (gaussianReal 0 1) :=
  hasLaw_coord (ι := Idx N) (Sum.inr (Sum.inr (Sum.inr (i, j))))
theorem hasLaw_Za {l : ℕ} {N : ℝ} (h : l < Lb N) (i j) : HasLaw (Za l N i j) (gaussianReal 0 1) := by
  rw [Za_eq h]; exact hasLaw_coord (ι := Idx N) _
theorem hasLaw_Zb {l : ℕ} {N : ℝ} (h : l < Lb N) (i j) : HasLaw (Zb l N i j) (gaussianReal 0 1) := by
  rw [Zb_eq h]; exact hasLaw_coord (ι := Idx N) _

theorem indep_Ze (N : ℝ) : iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (n N) × Fin (d0 N) => (Sum.inl q : Idx N)) (fun _ _ h => Sum.inl.inj h)
    (iIndep_coord (ι := Idx N))
theorem indep_Zo (N : ℝ) : iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (d3 N) × Fin (n N) => (Sum.inr (Sum.inr (Sum.inr q)) : Idx N))
    (fun _ _ h => Sum.inr.inj (Sum.inr.inj (Sum.inr.inj h))) (iIndep_coord (ι := Idx N))
theorem indep_Za {l : ℕ} {N : ℝ} (h : l < Lb N) :
    iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2) := by
  have e : (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2) =
      fun q ω => ω ((fun q : Fin (m N) × Fin (n N) => (Sum.inr (Sum.inl (⟨l, h⟩, q)) : Idx N)) q) := by
    funext q ω; simp [Za, h]
  rw [e]
  exact iIndepFun.precomp (g := fun q : Fin (m N) × Fin (n N) => (Sum.inr (Sum.inl (⟨l, h⟩, q)) : Idx N))
    (fun a b hab => (Prod.ext_iff.1 (Sum.inl.inj (Sum.inr.inj hab))).2)
    (iIndep_coord (ι := Idx N))
theorem indep_Zb {l : ℕ} {N : ℝ} (h : l < Lb N) :
    iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2) := by
  have e : (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2) =
      fun q ω => ω ((fun q : Fin (n N) × Fin (m N) => (Sum.inr (Sum.inr (Sum.inl (⟨l, h⟩, q))) : Idx N)) q) := by
    funext q ω; simp [Zb, h]
  rw [e]
  exact iIndepFun.precomp (g := fun q : Fin (n N) × Fin (m N) => (Sum.inr (Sum.inr (Sum.inl (⟨l, h⟩, q))) : Idx N))
    (fun a b hab => (Prod.ext_iff.1 (Sum.inl.inj (Sum.inr.inj (Sum.inr.inj hab)))).2)
    (iIndep_coord (ι := Idx N))

/-! ### the network -/

/-- A training history: steps and grown parts per layer group (the embedding, the blocks' two matrices, the
    readout), the same at every entry and every draw (functions of the width). The zero history is Adam with learning
    rate 0; a nonzero one is Adam on a frozen gradient (`Hist.adam`, Witness5). -/
structure Hist where
  stE : ℝ → ℝ
  grE : ℝ → ℝ
  stA : ℝ → ℝ
  grA : ℝ → ℝ
  stB : ℝ → ℝ
  grB : ℝ → ℝ
  stO : ℝ → ℝ
  grO : ℝ → ℝ

def Hist.zero : Hist :=
  ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩

noncomputable def layE (hs : Hist) : LinLayer Om n d0 :=
  { kf := fun _ => 1, sd := fun _ => 1, W0 := fun N i j ω => 1 * Ze N i j ω, G := fun N _ _ _ => hs.grE N,
    ΔW := fun N _ _ _ => hs.stE N }

noncomputable def layA (hs : Hist) (l : ℕ) : LinLayer Om m n :=
  { kf := fun _ => 1, sd := fun N => N ^ (-(1 / 2 : ℝ)), W0 := fun N i j ω => N ^ (-(1 / 2 : ℝ)) * Za l N i j ω,
    G := fun N _ _ _ => hs.grA N, ΔW := fun N _ _ _ => hs.stA N }

noncomputable def layB (hs : Hist) (l : ℕ) : LinLayer Om n m :=
  { kf := fun _ => 1, sd := fun N => N ^ (-(1 / 2 : ℝ)), W0 := fun N i j ω => N ^ (-(1 / 2 : ℝ)) * Zb l N i j ω,
    G := fun N _ _ _ => hs.grB N, ΔW := fun N _ _ _ => hs.stB N }

noncomputable def layO (hs : Hist) : LinLayer Om d3 n :=
  { kf := fun _ => 1, sd := fun N => N ^ (-1 : ℝ), W0 := fun N i j ω => N ^ (-1 : ℝ) * Zo N i j ω,
    G := fun N _ _ _ => hs.grO N, ΔW := fun N _ _ _ => hs.stO N }

/-- The witness network with branch multiplier `κ` and training history `hs`: input 1, norm ε = 1, the layers above. -/
noncomputable def wnet (κ : ℝ → ℝ) (hs : Hist) : PNNet Om d0 n m d3 :=
  { X0 := fun _ _ _ => 1, We := layE hs, Wa := layA hs, Wb := layB hs, Wo := layO hs, kres := κ, eps := 1 }

/-- Alpha = 1: the branch multiplier N^-1 (depth^-1); no training. -/
noncomputable def net1 : PNNet Om d0 n m d3 := wnet (fun N => N ^ (-1 : ℝ)) Hist.zero

/-- Alpha = 1/2: the branch multiplier N^-1/2 (depth^-1/2); no training. -/
noncomputable def netH : PNNet Om d0 n m d3 := wnet (fun N => N ^ (-(1 / 2 : ℝ))) Hist.zero

theorem wnet_isGauss (κ : ℝ → ℝ) (hs : Hist) : PNIsGauss (wnet κ hs) Lb Ze Za Zb Zo :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

end TensorEngine.Rules.TrainedDeep.Witness
