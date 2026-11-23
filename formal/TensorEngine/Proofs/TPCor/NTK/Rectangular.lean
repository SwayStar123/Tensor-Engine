import Mathlib.Analysis.Calculus.FDeriv.Pow
import TensorEngine.Proofs.TPCor.NTK.VariableWidth

open MeasureTheory ProbabilityTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.NTK.Rectangular

open Programs VardimReal VariableWidth

/-- Classes 0, 1, 2. Slot 0 seeds the readout v ∈ 2, h¹ = W¹ 1 ∈ 1, h² = W² (h¹)² ∈ 2, and the backward pass
reads W²ᵀ (2 v h²) ∈ 1 through the rectangular transpose. -/
abbrev spec : Spec (Fin 3) where
  M := 3
  source := ![2, 0, 1]
  target := ![2, 1, 2]
  mat := fun k => if k = 0 then 0 else if k = 1 then 1 else 2
  tr := fun k => decide (k = 3)
  σ := fun _ => 1
  φ
    | 2, _, u => u 1 ^ 2
    | 3, _, u => 2 * u 0 * u 2
    | _, _, _ => 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => 0

def rd (w : Fin 3) : Bool := decide (w = 0)

private def slot : (Σ c : Fin 3, Fin (![0, 0, 1] c)) ≃ Fin 1 where
  toFun _ := 0
  invFun _ := ⟨2, ⟨0, by decide⟩⟩
  left_inv := by
    rintro ⟨c, i⟩
    fin_cases c
    · exact (Nat.not_lt_zero _ i.isLt).elim
    · exact (Nat.not_lt_zero _ i.isLt).elim
    · obtain ⟨_ | k, hk⟩ := i
      · rfl
      · simp at hk
  right_inv _ := Subsingleton.elim _ _

/-- The readout seed has law N(0,1); no other class has an input G-var. -/
def seeds : ClassSeeds spec 1 4 where
  prefix_le := by decide
  dim := ![0, 0, 1]
  slot := slot
  source_eq := by decide
  target_eq := by decide
  forward := by decide
  distinct := fun _ _ _ => Subsingleton.elim _ _
  reserved := by decide
  mean := fun _ _ => 0
  cov := fun _ => 1
  psd := fun _ => Matrix.PosSemidef.one

private theorem constant_pl {k : ℕ} (c : ℝ) : Limits.PseudoLipschitz (fun _ : Fin k → ℝ => c) 2 1 := by
  intro u v
  rw [sub_self, abs_zero]
  positivity

private theorem double_pl {k : ℕ} (i j : Fin k) :
    Limits.PseudoLipschitz (fun v : Fin k → ℝ => 2 * v i * v j) 2 1 := by
  have h := (pseudoLipschitz_mul_coord i j).const_mul 2
  norm_num only [abs_one, mul_one] at h
  simpa only [mul_assoc] using h

private theorem sq_pl {k : ℕ} (i : Fin k) : Limits.PseudoLipschitz (fun v : Fin k → ℝ => v i ^ 2) 2 1 :=
  (by simpa only [pow_two] using pseudoLipschitz_mul_coord i i : Limits.PseudoLipschitz _ 1 1).mono
    (by norm_num) le_rfl

theorem regular : FeedbackPLProgram seeds.body 4 2 1 ∧ seeds.body.MomentPL 4 := by
  refine ⟨⟨by norm_num, ?_, fun b _ => by simpa [ClassSeeds.body, spec] using constant_pl (k := b + b) 0⟩,
    ⟨2, 1, by simpa [ClassSeeds.body, spec] using constant_pl (k := 4 + 4) 0⟩⟩
  intro k hk
  interval_cases k
  · exact constant_pl (1 * 1)
  · exact constant_pl (1 * 1)
  · change Limits.PseudoLipschitz (fun v : Fin 4 → ℝ => 1 * v 3 ^ 2) 2 1
    simpa only [one_mul] using sq_pl (3 : Fin 4)
  · change Limits.PseudoLipschitz (fun v : Fin 6 → ℝ => 1 * (2 * v 3 * v 5)) 2 1
    simpa only [one_mul] using double_pl (3 : Fin 6) 5

/-- The readout seed and the transposed use are odd; h¹, h² and the constant input are even. -/
theorem backprop : seeds.BPLike rd := by
  refine seeds.bplike_of_signed rd (fun _ => false) (fun _ _ _ => rfl)
    (fun c i j h => (h (congrArg (fun s : Fin 1 => rd (spec.mat s)) (Subsingleton.elim _ _))).elim)
    (by intro k hk hD; interval_cases k <;> decide) ⟨?_, ?_⟩
  · intro k hk m u
    interval_cases k
    · exact (one_mul (1 : ℝ)).symm
    · exact (one_mul (1 : ℝ)).symm
    · change (u ⟨1, by decide⟩) ^ 2 = 1 * u ⟨1, by decide⟩ ^ 2
      ring
    · change 2 * (-u ⟨0, by decide⟩) * u ⟨2, by decide⟩ = (-1) * (2 * u ⟨0, by decide⟩ * u ⟨2, by decide⟩)
      ring
  · intro k hk m u
    simp [ClassSeeds.body, spec, pm]

private abbrev axes : Axes (Fin 3) 2 1 := ⟨![1, 2], ![0, 1], ![2]⟩

abbrev Param (N : Fin 3 → ℕ) := axes.Parameter N

private def ix1 (N : Fin 3 → ℕ) (j : Fin (N 1)) (k : Fin (N 0)) : Param N := .inl ⟨0, j, k⟩
private def ix2 (N : Fin 3 → ℕ) (i : Fin (N 2)) (j : Fin (N 1)) : Param N := .inl ⟨1, i, j⟩
private def ixv (N : Fin 3 → ℕ) (i : Fin (N 2)) : Param N := .inr ⟨0, i⟩

private theorem keep (w : Fin 3) (hw : w ≠ 0) : ∀ s : Fin 1, w ≠ spec.mat s := by
  intro s
  rw [Subsingleton.elim s 0]
  exact hw

/-- Raw W¹, W² entries and the readout v, read from the native sample. -/
def parameters (N : Fin 3 → ℕ) (q : seeds.Sample N) : Param N → ℝ
  | .inl ⟨0, i, j⟩ => q.2 ⟨⟨(1 : Fin 3), i, j⟩, keep 1 (by decide)⟩
  | .inl ⟨1, i, j⟩ => q.2 ⟨⟨(2 : Fin 3), i, j⟩, keep 2 (by decide)⟩
  | .inr ⟨0, i⟩ => q.1 2 i ⟨0, by decide⟩

private def pre (N : Fin 3 → ℕ) (j : Fin (N 1)) : (Param N → ℝ) →L[ℝ] ℝ :=
  (1 / Real.sqrt (N 0)) • ∑ k, ContinuousLinearMap.proj (ix1 N j k)

private def hidden (N : Fin 3 → ℕ) (i : Fin (N 2)) (w : Param N → ℝ) : ℝ :=
  (1 / Real.sqrt (N 1)) * ∑ j, w (ix2 N i j) * pre N j w ^ 2

/-- f = vᵀ (h²)² / √N₂ with h¹ = W¹ 1 / √N₀ and h² = W² (h¹)² / √N₁; W¹, W² and v are trained. -/
def output (N : Fin 3 → ℕ) (w : Param N → ℝ) (_ : Fin 1) : ℝ :=
  (1 / Real.sqrt (N 2)) * ∑ i, w (ixv N i) * hidden N i w ^ 2

private def plain (f : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ) (hf : JointRowPL f) : Read (Fin 3) 4 :=
  ⟨f, hf, fun _ => 1, fun _ _ _ => rfl, fun _ _ => continuousAt_const⟩

private def one : Read (Fin 3) 4 := plain (fun _ _ => 1) ⟨2, 1, constant_pl 1⟩
private def square (t : Fin 4) : Read (Fin 3) 4 :=
  plain (fun _ z => z t ^ 2) ⟨2, 1, sq_pl (Fin.natAdd 4 t)⟩
private def readoutAdjoint : Read (Fin 3) 4 :=
  plain (fun _ z => 2 * z 0 * z 2) ⟨2, 1, double_pl (Fin.natAdd 4 0) (Fin.natAdd 4 2)⟩

/-- The scaled adjoint of h¹ is √(N₁/N₂) (2 h¹) W²ᵀ(2 v h²): the transpose keeps W²'s fan-in N₁. -/
private def transposeAdjoint : Read (Fin 3) 4 where
  val := fun _ z => 2 * z 1 * z 3
  regular := ⟨2, 1, double_pl (Fin.natAdd 4 1) (Fin.natAdd 4 3)⟩
  scale := fun r => Real.sqrt (r 1 / r 2)
  homogeneous := by
    intro t r ht
    simp only [Pi.smul_apply, smul_eq_mul, mul_div_mul_left _ _ ht.ne']
  continuous := fun r hr =>
    Real.continuous_sqrt.continuousAt.comp ((continuous_apply 1).continuousAt.div
      (continuous_apply 2).continuousAt (hr 2).ne')

private abbrev tape : BackwardPass (Read (Fin 3) 4) 1 where
  matrices := 2
  uses := 2
  vectors := 1
  owner := id
  source := fun _ => ![one, square 1]
  adjoint := fun _ => ![transposeAdjoint, readoutAdjoint]
  vector := fun _ _ => square 2

/-- (W²ᵀ (2 v h²)) / √N₁, the transposed use with W²'s own fan-in. -/
private def back (N : Fin 3 → ℕ) (w : Param N → ℝ) (j : Fin (N 1)) : ℝ :=
  (∑ i, 2 * w (ixv N i) * hidden N i w * w (ix2 N i j)) * (1 / Real.sqrt (N 1))

section Execution

variable (N : Fin 3 → ℕ) (q : seeds.Sample N)

private theorem run_at (k t : ℕ) (ht : t + 1 ≤ k) :
    seeds.run N q k ⟨t, ht⟩ = seeds.run N q (t + 1) (Fin.last t) :=
  seeds.run_cast N q ht (Fin.last t)

private theorem slot0 (i : Fin (N 2)) : seeds.run N q (0 + 1) (Fin.last 0) i = parameters N q (ixv N i) := by
  rw [ClassSeeds.run, Fin.snoc_last, dif_pos Nat.zero_lt_one]
  change eg (fun j : Fin (N 2) => q.1 2 j ⟨0, by decide⟩) i = _
  rw [eg, dif_pos i.isLt]
  rfl

private theorem slot1 (j : Fin (N 1)) : seeds.run N q (1 + 1) (Fin.last 1) j = pre N j (parameters N q) := by
  rw [ClassSeeds.run, Fin.snoc_last, dif_neg (lt_irrefl 1)]
  change eg (Ops.linear _ _ _) j = _
  rw [eg, dif_pos (show (j : ℕ) < N (seeds.body.target (seeds.body.mat 1)) from j.isLt), Ops.linear_apply]
  simp only [pre, ContinuousLinearMap.smul_apply, ContinuousLinearMap.coe_sum', Finset.sum_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul]
  change (∑ k : Fin (N 0), (if h : ∀ s : Fin 1, (⟨(1 : Fin 3), j, k⟩ : WIdx spec N).1 ≠ spec.mat s then
      q.2 ⟨⟨(1 : Fin 3), j, k⟩, h⟩ else 0) * (1 * 1)) * (1 / Real.sqrt (N 0)) =
    (1 / Real.sqrt (N 0)) * ∑ k : Fin (N 0), q.2 ⟨⟨(1 : Fin 3), j, k⟩, keep 1 (by decide)⟩
  rw [mul_comm]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [dif_pos, mul_one, mul_one]
  all_goals exact keep 1 (by decide)

private theorem slot2 (i : Fin (N 2)) :
    seeds.run N q (2 + 1) (Fin.last 2) i = hidden N i (parameters N q) := by
  rw [ClassSeeds.run, Fin.snoc_last, dif_neg (by decide : ¬ (2 < 1))]
  change eg (Ops.linear _ _ _) i = _
  rw [eg, dif_pos (show (i : ℕ) < N (seeds.body.target (seeds.body.mat 2)) from i.isLt), Ops.linear_apply]
  refine (mul_comm _ _).trans ?_
  show _ = 1 / Real.sqrt (N 1) * ∑ j, parameters N q (ix2 N i j) * pre N j (parameters N q) ^ 2
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  show 1 * (if spec.outputClass 1 = 1 then seeds.run N q 2 ⟨1, by decide⟩ j else 0) ^ 2 = _
  rw [if_pos (show spec.outputClass 1 = 1 by decide), run_at N q 2 1 (by decide), one_mul]
  exact congrArg (· ^ 2) (slot1 N q j)

private theorem slot3 (j : Fin (N 1)) :
    seeds.run N q (3 + 1) (Fin.last 3) j = back N (parameters N q) j := by
  rw [ClassSeeds.run, Fin.snoc_last, dif_neg (by decide : ¬ (3 < 1))]
  change eg (Ops.linearT _ _ _) j = _
  rw [eg, dif_pos (show (j : ℕ) < N (seeds.body.source (seeds.body.mat 3)) from j.isLt), Ops.linearT_apply]
  show _ = (∑ i, 2 * parameters N q (ixv N i) * hidden N i (parameters N q) * parameters N q (ix2 N i j)) *
    (1 / Real.sqrt (N 1))
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  show 1 * (2 * (if spec.outputClass 0 = 2 then seeds.run N q 3 ⟨0, by decide⟩ i else 0) *
    (if spec.outputClass 2 = 2 then seeds.run N q 3 ⟨2, by decide⟩ i else 0)) = _
  rw [if_pos (show spec.outputClass 0 = 2 by decide), if_pos (show spec.outputClass 2 = 2 by decide),
    run_at N q 3 0 (by decide), run_at N q 3 2 (by decide), one_mul]
  exact congrArg₂ (fun a b => 2 * a * b) (slot0 N q i) (slot2 N q i)

private theorem signal_transpose (r : Fin (N 1)) :
    signalAt seeds N q 1 r transposeAdjoint =
      Real.sqrt ((N 1 : ℝ) / N 2) * (2 * pre N r (parameters N q) * back N (parameters N q) r) := by
  change Real.sqrt ((N 1 : ℝ) / N 2) * (2 * (if spec.outputClass 1 = 1 then seeds.run N q 4 ⟨1, by decide⟩ r else 0) *
    (if spec.outputClass 3 = 1 then seeds.run N q 4 ⟨3, by decide⟩ r else 0)) = _
  rw [if_pos (show spec.outputClass 1 = 1 by decide), if_pos (show spec.outputClass 3 = 1 by decide),
    run_at N q 4 1 (by decide), run_at N q 4 3 (by decide), slot1,
    slot3]

private theorem signal_readout (r : Fin (N 2)) :
    signalAt seeds N q 2 r readoutAdjoint =
      1 * (2 * parameters N q (ixv N r) * hidden N r (parameters N q)) := by
  change 1 * (2 * (if spec.outputClass 0 = 2 then seeds.run N q 4 ⟨0, by decide⟩ r else 0) *
    (if spec.outputClass 2 = 2 then seeds.run N q 4 ⟨2, by decide⟩ r else 0)) = _
  rw [if_pos (show spec.outputClass 0 = 2 by decide), if_pos (show spec.outputClass 2 = 2 by decide),
    run_at N q 4 0 (by decide), run_at N q 4 2 (by decide), slot0,
    slot2]

private theorem signal_square_one (j : Fin (N 1)) :
    signalAt seeds N q 1 j (square 1) = 1 * pre N j (parameters N q) ^ 2 := by
  change 1 * (if spec.outputClass 1 = 1 then seeds.run N q 4 ⟨1, by decide⟩ j else 0) ^ 2 = _
  rw [if_pos (show spec.outputClass 1 = 1 by decide), run_at N q 4 1 (by decide), slot1]

private theorem signal_square_two (i : Fin (N 2)) :
    signalAt seeds N q 2 i (square 2) = 1 * hidden N i (parameters N q) ^ 2 := by
  change 1 * (if spec.outputClass 2 = 2 then seeds.run N q 4 ⟨2, by decide⟩ i else 0) ^ 2 = _
  rw [if_pos (show spec.outputClass 2 = 2 by decide), run_at N q 4 2 (by decide), slot2]

private theorem signal_one (k : Fin (N 0)) : signalAt seeds N q 0 k one = 1 * 1 := rfl

end Execution

private theorem param_cases (N : Fin 3 → ℕ) (p : Param N) :
    (∃ r j, p = ix1 N r j) ∨ (∃ r j, p = ix2 N r j) ∨ ∃ r, p = ixv N r := by
  rcases p with ⟨⟨_ | _ | _, hk⟩, r, j⟩ | ⟨⟨_ | _, hv⟩, r⟩
  · exact Or.inl ⟨r, j, rfl⟩
  · exact Or.inr (Or.inl ⟨r, j, rfl⟩)
  · exact absurd hk (by omega)
  · exact Or.inr (Or.inr ⟨r, rfl⟩)
  · exact absurd hv (by omega)

private theorem single_apply (N : Fin 3 → ℕ) (p p' : Param N) :
    Pi.single (M := fun _ => ℝ) p 1 p' = if p' = p then 1 else 0 :=
  Pi.single_apply p 1 p'

private theorem pre_single (N : Fin 3 → ℕ) (j : Fin (N 1)) (p : Param N) :
    pre N j (Pi.single p 1) = (1 / Real.sqrt (N 0)) * ∑ k, if ix1 N j k = p then 1 else 0 := by
  simp only [pre, ContinuousLinearMap.smul_apply, ContinuousLinearMap.coe_sum', Finset.sum_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul, single_apply]

private theorem ix_eq (N : Fin 3 → ℕ) :
    (∀ a b r k, ix1 N a b = ix1 N r k ↔ b = k ∧ a = r) ∧ (∀ a b r k, ix2 N a b = ix2 N r k ↔ b = k ∧ a = r) ∧
    (∀ a r, ixv N a = ixv N r ↔ a = r) ∧ (∀ a b r k, ix2 N a b ≠ ix1 N r k) ∧ (∀ a b r, ix1 N a b ≠ ixv N r) ∧
    (∀ a b r, ix2 N a b ≠ ixv N r) ∧ (∀ a r k, ixv N a ≠ ix1 N r k) ∧ (∀ a r k, ixv N a ≠ ix2 N r k) ∧
    (∀ a b r k, ix1 N a b ≠ ix2 N r k) := by
  refine ⟨fun a b r k => ?_, fun a b r k => ?_, fun a r => ?_, fun a b r k h => ?_, fun _ _ _ h => ?_,
    fun _ _ _ h => ?_, fun _ _ _ h => ?_, fun _ _ _ h => ?_, fun a b r k h => ?_⟩
  · refine ⟨fun h => ?_, fun ⟨h1, h2⟩ => h1 ▸ h2 ▸ rfl⟩
    have h' := eq_of_heq (Sigma.mk.inj (Sum.inl.inj h)).2
    exact ⟨congrArg Prod.snd h', congrArg Prod.fst h'⟩
  · refine ⟨fun h => ?_, fun ⟨h1, h2⟩ => h1 ▸ h2 ▸ rfl⟩
    have h' := eq_of_heq (Sigma.mk.inj (Sum.inl.inj h)).2
    exact ⟨congrArg Prod.snd h', congrArg Prod.fst h'⟩
  · simp only [ixv, Sum.inr.injEq]
    exact ⟨fun h => eq_of_heq (Sigma.mk.inj h).2, fun h => h ▸ rfl⟩
  · have := congrArg Sigma.fst (Sum.inl.inj h)
    exact absurd this (by simp)
  · exact Sum.inl_ne_inr h
  · exact Sum.inl_ne_inr h
  · exact Sum.inr_ne_inl h
  · exact Sum.inr_ne_inl h
  · have := congrArg Sigma.fst (Sum.inl.inj h)
    exact absurd this (by simp)

private theorem coordinate_ix1 (N : Fin 3 → ℕ) (q : seeds.Sample N) (r : Fin (N 1)) (k : Fin (N 0)) :
    Axes.coordinate tape axes N (signalAt seeds N q) 0 (ix1 N r k) =
      signalAt seeds N q 1 r transposeAdjoint * signalAt seeds N q 0 k one /
        (Real.sqrt (N 1) * Real.sqrt (N 0)) := by
  simp [Axes.coordinate, ix1, Fin.sum_univ_two]

private theorem coordinate_ix2 (N : Fin 3 → ℕ) (q : seeds.Sample N) (r : Fin (N 2)) (j : Fin (N 1)) :
    Axes.coordinate tape axes N (signalAt seeds N q) 0 (ix2 N r j) =
      signalAt seeds N q 2 r readoutAdjoint * signalAt seeds N q 1 j (square 1) /
        (Real.sqrt (N 2) * Real.sqrt (N 1)) := by
  simp [Axes.coordinate, ix2, Fin.sum_univ_two]

private theorem coordinate_ixv (N : Fin 3 → ℕ) (q : seeds.Sample N) (r : Fin (N 2)) :
    Axes.coordinate tape axes N (signalAt seeds N q) 0 (ixv N r) =
      signalAt seeds N q 2 r (square 2) / Real.sqrt (N 2) := rfl

private theorem output_coordinates (N : Fin 3 → ℕ) (q : seeds.Sample N) :
    HasCoordinates (fun w => output N w 0) (parameters N q)
      (Axes.coordinate tape axes N (signalAt seeds N q) 0) := by
  classical
  let w := parameters N q
  obtain ⟨e11, e22, evv, e21, e1v, e2v, ev1, ev2, e12⟩ := ix_eq N
  have hb (i : Fin (N 2)) : HasFDerivAt (hidden N i) _ w := (HasFDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    (hasFDerivAt_apply (𝕜 := ℝ) (ix2 N i j) w).fun_mul (((pre N j).hasFDerivAt (x := w)).pow 2)).const_mul
      (1 / Real.sqrt (N 1))
  have hf := (HasFDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    (hasFDerivAt_apply (𝕜 := ℝ) (ixv N i) w).fun_mul ((hb i).pow 2)).const_mul (1 / Real.sqrt (N 2))
  refine ⟨_, hf, fun p => ?_⟩
  simp only [ContinuousLinearMap.smul_apply, ContinuousLinearMap.add_apply, ContinuousLinearMap.coe_sum',
    Finset.sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, nsmul_eq_mul, Nat.cast_ofNat,
    pre_single, single_apply, Nat.reduceSub, pow_one]
  obtain ⟨r, k, rfl⟩ | ⟨r, k, rfl⟩ | ⟨r, rfl⟩ := param_cases N p
  · have h0 : Real.sqrt (N 0) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast k.pos)
    have h1 : Real.sqrt (N 1) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast r.pos)
    rw [coordinate_ix1, signal_transpose, signal_one, Real.sqrt_div' _ (Nat.cast_nonneg _)]
    simp only [e11, e21, ev1, ite_and, Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true, if_false,
      mul_ite, mul_one, mul_zero, add_zero]
    simp only [back, Finset.mul_sum, Finset.sum_mul, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h2 : Real.sqrt (N 2) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast i.pos)
    field_simp
    ring
  · have h1 : Real.sqrt (N 1) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast k.pos)
    have h2 : Real.sqrt (N 2) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast r.pos)
    rw [coordinate_ix2, signal_readout, signal_square_one]
    simp only [e22, e12, ev2, ite_and, Finset.sum_ite_eq,
      Finset.sum_ite_eq', Finset.mem_univ, if_true, if_false, mul_ite, mul_one, mul_zero, add_zero, zero_add,
      Finset.sum_const_zero, ite_self]
    field_simp
    ring
  · have h2 : Real.sqrt (N 2) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast r.pos)
    rw [coordinate_ixv, signal_square_two]
    simp only [evv, e1v, e2v, Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true, if_false,
      mul_ite, mul_one, mul_zero, add_zero, zero_add, Finset.sum_const_zero, ite_self]
    field_simp
    rfl

section Limit

variable (ρ : Fin 3 → ℝ) (hc : seeds.Covariance ρ)

private abbrev gauss (c : Fin 3) :=
  multivariateGaussian (WithLp.toLp 2 (seeds.rowMean c)) (seeds.rowCov ρ c)

private theorem rowLaw_prob (c : Fin 3) : IsProbabilityMeasure (seeds.rowLaw ρ c) := by
  unfold ClassSeeds.rowLaw IV.ivRow
  exact (Measure.isProbabilityMeasure_map_iff (WithLp.measurable_ofLp 2 (Fin 4 → ℝ)).aemeasurable).2 inferInstance

private theorem read_law (c : Fin 3) {f : (Fin 4 → ℝ) → ℝ} (hf : Measurable f) :
    ∫ u, f u ∂(seeds.rowLaw ρ c) = ∫ z, f z.ofLp ∂(gauss ρ c) :=
  integral_map (μ := gauss ρ c) (WithLp.measurable_ofLp 2 (Fin 4 → ℝ)).aemeasurable hf.aestronglyMeasurable

include hc in
private theorem mean_zero (c : Fin 3) (t : Fin 4) : seeds.rowMean c t = 0 := by
  by_cases ht : t = 0
  · subst ht
    have h := hc.mean_inputs c 2 ⟨0, by decide⟩
    split_ifs at h <;> exact h
  · exact hc.mean_outputs c t (by omega)

include hc in
private theorem coord_integral (c : Fin 3) (i : Fin 4) {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ u, g (u i) ∂(seeds.rowLaw ρ c) = ∫ x, g x ∂gaussianReal 0 (seeds.rowCov ρ c i i).toNNReal := by
  have hmp := measurePreserving_eval_multivariateGaussian
    (μ := WithLp.toLp 2 (seeds.rowMean c)) (hc.psd c) (i := i)
  have hm : (WithLp.toLp 2 (seeds.rowMean c)).ofLp i = 0 := mean_zero ρ hc c i
  rw [hm] at hmp
  rw [read_law ρ c (f := fun u => g (u i)) (hg.comp (measurable_pi_apply i)), ← hmp.map_eq,
    integral_map hmp.measurable.aemeasurable (by rw [hmp.map_eq]; exact hg.aestronglyMeasurable)]

include hc in
private theorem second_moment (c : Fin 3) (i : Fin 4) :
    ∫ u, u i ^ 2 ∂(seeds.rowLaw ρ c) = seeds.rowCov ρ c i i := by
  rw [coord_integral ρ hc c i (g := fun x => x ^ 2) (by fun_prop)]
  exact (Limits.gaussAvg_sq _).trans (Real.coe_toNNReal _ (hc.psd c).diag_nonneg)

include hc in
private theorem fourth_moment (c : Fin 3) (i : Fin 4) :
    ∫ u, u i ^ 4 ∂(seeds.rowLaw ρ c) = 3 * seeds.rowCov ρ c i i ^ 2 := by
  rw [coord_integral ρ hc c i (g := fun x => x ^ 4) (by fun_prop), Limits.integral_pow_four_gaussianReal,
    Real.coe_toNNReal _ ((hc.psd c).diag_nonneg)]

include hc in
private theorem product_moment (c : Fin 3) (i j : Fin 4) (hij : seeds.rowCov ρ c i j = 0) :
    ∫ u, u i ^ 2 * u j ^ 2 ∂(seeds.rowLaw ρ c) = seeds.rowCov ρ c i i * seeds.rowCov ρ c j j := by
  have hpair : HasGaussianLaw (fun z : EuclideanSpace ℝ (Fin 4) => (z i, z j)) (gauss ρ c) :=
    IsGaussian.hasGaussianLaw_id.map_fun
      ((EuclideanSpace.proj (𝕜 := ℝ) i).prod (EuclideanSpace.proj j))
  have hind := hpair.indepFun_of_covariance_eq_zero
    ((covariance_eval_multivariateGaussian (μ := WithLp.toLp 2 (seeds.rowMean c)) (hc.psd c) i j).trans hij)
  have hsq : IndepFun (fun z : EuclideanSpace ℝ (Fin 4) => z i ^ 2) (fun z => z j ^ 2) (gauss ρ c) :=
    hind.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop) (by fun_prop)
  rw [read_law ρ c (by fun_prop), ← second_moment ρ hc c i, ← second_moment ρ hc c j,
    read_law ρ c (by fun_prop), read_law ρ c (by fun_prop)]
  exact hsq.integral_fun_mul_eq_mul_integral (by fun_prop) (by fun_prop)

include hc in
/-- The limiting rows: unit seed and h¹, Var h² = 3, and the transposed use has variance (ρ₂/ρ₁)·12. -/
private theorem limit_covariance (hρ : ∀ c, 0 < ρ c) :
    seeds.rowCov ρ 2 0 0 = 1 ∧ seeds.rowCov ρ 1 1 1 = 1 ∧ seeds.rowCov ρ 2 2 2 = 3 ∧
      seeds.rowCov ρ 2 0 2 = 0 ∧ seeds.rowCov ρ 1 1 3 = 0 ∧ seeds.rowCov ρ 1 3 3 = 12 * (ρ 2 / ρ 1) := by
  have h00 : seeds.rowCov ρ 2 0 0 = 1 := (hc.inputs 2 ⟨0, by decide⟩ ⟨0, by decide⟩).trans (Matrix.one_apply_eq _)
  have h02 : seeds.rowCov ρ 2 0 2 = 0 := hc.mixed 2 ⟨0, by decide⟩ 2 (by decide)
  have h111 : seeds.rowCov ρ 1 1 1 = 1 := by
    rw [hc.matmuls 1 1 1 (by decide) (by decide), if_pos ⟨by decide, rfl, rfl⟩]
    change ρ 0 / ρ 0 * ∫ u, (1 * 1) * (1 * 1) ∂(seeds.rowLaw ρ 0) = 1
    haveI := rowLaw_prob ρ 0
    simp [(hρ 0).ne']
  have h222 : seeds.rowCov ρ 2 2 2 = 3 := by
    rw [hc.matmuls 2 2 2 (by decide) (by decide), if_pos ⟨by decide, rfl, rfl⟩]
    change ρ 1 / ρ 1 * ∫ u, (1 * u 1 ^ 2) * (1 * u 1 ^ 2) ∂(seeds.rowLaw ρ 1) = 3
    have h := fourth_moment ρ hc 1 1
    rw [h111] at h
    simp only [one_mul, div_self (hρ 1).ne', ← pow_add]
    norm_num [h]
  have h113 : seeds.rowCov ρ 1 1 3 = 0 := by
    rw [hc.matmuls 1 1 3 (by decide) (by decide), if_neg fun h => absurd h.2.1 (by decide)]
  refine ⟨h00, h111, h222, h02, h113, ?_⟩
  rw [hc.matmuls 1 3 3 (by decide) (by decide), if_pos ⟨by decide, rfl, rfl⟩]
  change ρ 2 / ρ 1 * ∫ u, (1 * (2 * u 0 * u 2)) * (1 * (2 * u 0 * u 2)) ∂(seeds.rowLaw ρ 2) = _
  have h := product_moment ρ hc 2 0 2 h02
  rw [h00, h222] at h
  have he : (fun u : Fin 4 → ℝ => (1 * (2 * u 0 * u 2)) * (1 * (2 * u 0 * u 2))) =
      fun u => 4 * (u 0 ^ 2 * u 2 ^ 2) := by
    funext u
    ring
  rw [he, integral_const_mul, h]
  ring

include hc in
/-- The physical NTK limit: readout 27, W² 36 and W¹ 48, whatever the positive ratios. -/
private theorem transpose_kernel (hρ : ∀ c, 0 < ρ c) :
    kernel seeds tape axes ρ 0 0 = 111 := by
  obtain ⟨h00, h111, h222, h02, h113, h133⟩ := limit_covariance ρ hc hρ
  have hA : ∫ _u, (1 : ℝ) * 1 ∂(seeds.rowLaw ρ 0) = 1 := by
    haveI := rowLaw_prob ρ 0
    simp
  have hW1 : ∫ u, (2 * u 1 * u 3) * (2 * u 1 * u 3) ∂(seeds.rowLaw ρ 1) = 4 * (12 * (ρ 2 / ρ 1)) := by
    have he : (fun u : Fin 4 → ℝ => (2 * u 1 * u 3) * (2 * u 1 * u 3)) = fun u => 4 * (u 1 ^ 2 * u 3 ^ 2) := by
      funext u
      ring
    rw [he, integral_const_mul, product_moment ρ hc 1 1 3 h113, h111, h133, one_mul]
  have hW2a : ∫ u, (2 * u 0 * u 2) * (2 * u 0 * u 2) ∂(seeds.rowLaw ρ 2) = 12 := by
    have he : (fun u : Fin 4 → ℝ => (2 * u 0 * u 2) * (2 * u 0 * u 2)) = fun u => 4 * (u 0 ^ 2 * u 2 ^ 2) := by
      funext u
      ring
    rw [he, integral_const_mul, product_moment ρ hc 2 0 2 h02, h00, h222]
    norm_num
  have hW2b : ∫ u, u 1 ^ 2 * u 1 ^ 2 ∂(seeds.rowLaw ρ 1) = 3 := by
    simp only [← pow_add]
    rw [fourth_moment ρ hc 1 1, h111]
    norm_num
  have hv : ∫ u, u 2 ^ 2 * u 2 ^ 2 ∂(seeds.rowLaw ρ 2) = 27 := by
    simp only [← pow_add]
    rw [fourth_moment ρ hc 2 2, h222]
    norm_num
  have hs : Real.sqrt (ρ 1 / ρ 2) * Real.sqrt (ρ 1 / ρ 2) = ρ 1 / ρ 2 :=
    Real.mul_self_sqrt (div_nonneg (hρ 1).le (hρ 2).le)
  simp only [VariableWidth.kernel, Axes.contraction, assemble, Fin.sum_univ_two, Fin.sum_univ_one, tape,
    id, Matrix.cons_val_zero, Matrix.cons_val_one, productTest, transposeAdjoint, readoutAdjoint, one, square,
    plain, if_true, Fin.one_eq_zero_iff, Fin.zero_eq_one_iff, OfNat.ofNat_ne_one, if_false, add_zero, mul_zero]
  rw [hs, hW1, hA, hW2a, hW2b, hv]
  field_simp [(hρ 1).ne', (hρ 2).ne']
  ring

/-- TP2 [F:511-541] through a cross-class transposed use: the physical NTK tends to 111 at every positive
ratio, the transposed variance ρ₂/ρ₁ cancelling against the adjoint's width factor. -/
theorem transpose_ntk (hρ : ∀ c, 0 < ρ c) (N : ℕ → Fin 3 → ℕ) (w : ℕ → ℕ)
    (hw : Tendsto w atTop atTop) (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    CvP (fun m => seeds.sampleLaw (N m))
      (fun m q => tangentKernel (output (N m)) (parameters (N m) q) 0 0) 111 := by
  have ht := ntk_at_real_ratios seeds tape axes ρ regular.1 regular.2 hρ rd backprop N w hw hN
    (fun m => output (N m)) (fun m => parameters (N m))
    (fun m => ae_of_all _ fun q a => by
      rw [Subsingleton.elim a 0]
      exact output_coordinates (N m) q) 0 0
  have hc := (cdc_bplike_plus_master_real_ratios seeds ρ regular.1 regular.2 hρ rd backprop N w hw hN).1
  rwa [transpose_kernel ρ hc hρ] at ht
end Limit

end TensorEngine.TPCor.NTK.Rectangular
