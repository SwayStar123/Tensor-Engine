import TensorEngine.Proofs.ProgramsAS.ExecStable
import TensorEngine.Proofs.TPCor.TP2b.InitialMoment
import TensorEngine.Proofs.TPCor.TP2b.Network

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

/-- Fixed-width columns of the embedding matrices, body vectors and final readout. -/
abbrev RowKey (d e v : ℕ) := (Fin e × Fin d) ⊕ (Fin v ⊕ Unit)

def rowParameter {d e v M n : ℕ} (w : Parameters d e v M n → ℝ) (i : Fin n) : RowKey d e v → ℝ
  | .inl (a,j) => w (.inl (a,i,j))
  | .inr (.inl a) => w (.inr (.inr (.inl (a,i))))
  | .inr (.inr _) => w (.inr (.inr (.inr i)))

/-- A two-copy moment reads named raw parameter blocks from each of the two networks. -/
structure PairedMoment (d e v M : ℕ) where
  seeds : ℕ
  horizon : ℕ
  prog : Program (M + M) seeds 0
  loading : Fin seeds → Bool → RowKey d e v → ℝ
  inputs : ∀ k < horizon, Joint (prog.input k)
  moments : ∀ k ≤ horizon, Joint (prog.ψ k)
  read : Readout 0 seeds horizon
  regular : read.Regular

variable {d e v M n : ℕ} (E : PairedMoment d e v M)
local notation "I" => Parameters d e v M

def PairedMoment.draw (u w : I n → ℝ) : Draw (M + M) E.seeds n :=
  let rows := fun (i : Fin n) (a : Fin E.seeds) =>
    ∑ j, (E.loading a false j * rowParameter u i j + E.loading a true j * rowParameter w i j)
  let weights := fun j : Idx (M + M) n =>
    Fin.addCases (fun m => u (.inr (.inl (m,j.2)))) (fun m => w (.inr (.inl (m,j.2)))) j.1
  (rows, weights)

def PairedMoment.eval (u w : I n → ℝ) : ℝ := E.prog.eval E.read 0 (E.draw u w)

def PairedMoment.diagonalProgram : Program M E.seeds 0 where
  mat k := (E.prog.mat k).map (Fin.addCases (motive := fun _ => Fin M) id id)
  tr := E.prog.tr
  σ := E.prog.σ
  φ := E.prog.φ
  ψ := E.prog.ψ

def PairedMoment.diagonalDraw (w : I n → ℝ) : Draw M E.seeds n :=
  ((E.draw w w).1, fun j => w (.inr (.inl j)))

def PairedMoment.diagonalLoading : Matrix (Fin E.seeds) (RowKey d e v) ℝ :=
  fun a j => E.loading a false j + E.loading a true j

/-- One physical draw preserves every diagonal read, including the powers used by the reference event. -/
theorem diagonal_encoding :
    GaussianDraws (fun n => stdG (I n)) 0 (E.diagonalLoading * E.diagonalLoading.transpose)
      (fun n w => E.diagonalDraw (n := n) w) ∧
    (∀ j < E.horizon, Joint (E.diagonalProgram.input j)) ∧
    ∀ n (w : I n → ℝ) (o : Readout 0 E.seeds E.horizon),
      E.diagonalProgram.eval o 0 (E.diagonalDraw w) = E.prog.eval o 0 (E.draw w w) := by
  sorry

def sqDist {ι : Type*} [Fintype ι] (u w : ι → ℝ) : ℝ := ∑ i, (u i - w i) ^ 2

def PairedMoment.reference (w : I n → ℝ) (R : ℝ) : Prop :=
  let q := E.draw w w
  (∀ m : Fin M, Stab.OpNormLe (fun i j => w (.inr (.inl (m,i,j))) / Real.sqrt n) 8) ∧
    (∀ i, ‖q.1 i‖ ≤ R ∧ ‖E.prog.rows E.horizon 0 q i‖ ≤ R) ∧
    ∀ t : Fin (E.horizon + 1), |E.prog.momentAt E.horizon 0 q t| ≤ R

theorem reference_event (δ : ℝ) (hδ : 0 < δ)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ᶠ n in atTop, E.reference (u n ω) ((n : ℝ) ^ δ) := by
  sorry

theorem paired_perturbation :
    ∃ (A : ℝ) (D : ℕ), ∀ n (u p q : I n → ℝ) (R : ℝ), 1 ≤ R → R ≤ Real.sqrt n →
      E.reference u R → sqDist p u ≤ R ^ 2 → sqDist q u ≤ R ^ 2 →
      |E.eval p q - E.eval u u| ≤ A * R ^ D / Real.sqrt n := by
  sorry

/-- Two perturbed executions can be compared to one tied reference draw by P68 (9), (12)-(18), R1. -/
theorem paired_moment_stable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, ∀ R ε : ℝ, 0 < ε → ∀ᶠ n in atTop, ∀ p q : I n → ℝ,
      sqDist p (u n ω) ≤ R → sqDist q (u n ω) ≤ R →
      |E.eval p q - E.eval (u n ω) (u n ω)| < ε := by
  sorry

variable {s K : ℕ} (N : Network d s e v M K)

def mixedNTK (u w : I n → ℝ) (x y : Input s d) : ℝ :=
  ∑ j, direction N u x j * direction N w y j

/-- A reverse pass stores one scaled column signal and two row factors per use of a square parameter. -/
structure GradientTape (d e v M : ℕ) where
  seeds : ℕ
  horizon : ℕ
  prog : Program M seeds 0
  loading : Fin seeds → RowKey d e v → ℝ
  inputs : ∀ k < horizon, Joint (prog.input k)
  moments : ∀ k ≤ horizon, Joint (prog.ψ k)
  uses : ℕ
  owner : Fin uses → Fin M
  left : Fin uses → Test 0 seeds horizon
  right : Fin uses → Test 0 seeds horizon
  column : RowKey d e v → Test 0 seeds horizon
  leftPL : ∀ j, Joint (left j)
  rightPL : ∀ j, Joint (right j)
  columnPL : ∀ j, Joint (column j)

def GradientTape.signal (A : GradientTape d e v M) (f : Test 0 A.seeds A.horizon)
    (w : I n → ℝ) (i : Fin n) : ℝ :=
  let q : Draw M A.seeds n := (fun l a => ∑ j, A.loading a j * rowParameter w l j,
    fun j => w (.inr (.inl j)))
  f (Fin.append (0 : Fin 0 → ℝ) fun t : Fin (A.horizon + 1) => A.prog.momentAt A.horizon 0 q t)
    (Fin.append (q.1 i) (A.prog.rows A.horizon 0 q i))

def GradientTape.entry (A : GradientTape d e v M) (w : I n → ℝ) : I n → ℝ
  | .inl (a,i,j) => A.signal (A.column (.inl (a,j))) w i / Real.sqrt n
  | .inr (.inl (m,i,j)) => (∑ t, if A.owner t = m then
      A.signal (A.left t) w i * A.signal (A.right t) w j else 0) / n
  | .inr (.inr (.inl (a,i))) => A.signal (A.column (.inr (.inl a))) w i / Real.sqrt n
  | .inr (.inr (.inr i)) => A.signal (A.column (.inr (.inr ()))) w i / Real.sqrt n

/-- A shared Moment adjoint is broadcast back to rows, while row adjoints are summed into shared scalars [T:1576-1585]. -/
theorem gate_pullback {p q n : ℕ} (f g : (Fin p → ℝ) → (Fin q → ℝ) → ℝ)
    (hf : RegularGate f) (hg : RegularGate g) (r : Fin n → ℝ) (c : ℝ)
    (m dm : Fin p → ℝ) (z dz : Fin n → Fin q → ℝ) :
    let objective := fun a : (Fin p → ℝ) × (Fin n → Fin q → ℝ) =>
      (∑ i, (r i * f a.1 (a.2 i) + c * g a.1 (a.2 i))) / Real.sqrt n
    fderiv ℝ objective (m,z) (dm,dz) =
      (∑ i, (r i * fderiv ℝ (NoRank.stacked f) (Fin.append m (z i)) (Fin.append dm (dz i)) +
        c * fderiv ℝ (NoRank.stacked g) (Fin.append m (z i)) (Fin.append dm (dz i)))) / Real.sqrt n := by
  sorry

/-- The matrix pullback swaps its two factors for a transposed use and includes the factored-weight multiplier [T:1360,1530-1561]. -/
theorem matrix_pullback {n : ℕ} (tr : Bool) (σ : ℝ) (y x dx : Fin n → ℝ)
    (W dW : Fin n → Fin n → ℝ) :
    let run := fun (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) =>
      if tr then Ops.linearT (σ / Real.sqrt n) A v else Ops.linear (σ / Real.sqrt n) A v
    fderiv ℝ (fun p : (Fin n → Fin n → ℝ) × (Fin n → ℝ) => CLT.readout (run p.1 p.2) y)
      (W,x) (dW,dx) = CLT.readout (run dW x) y + CLT.readout (run W dx) y := by
  sorry

/-- Chain rule at the physical parameter slots, prior to contracting the gradients [T:1360,1517-1585]. -/
theorem executed_reverse_tape (hN : N.Regular) (x : Input s d) :
    ∃ A : GradientTape d e v M, ∀ n (w : I n → ℝ) j, A.entry w j = direction N w x j := by
  sorry

/-- Two fixed tapes can share a program prefix and take one Moment for each required row pairing. -/
theorem pair_gradient_tapes (A B : GradientTape d e v M) :
    ∃ E : PairedMoment d e v M, ∀ n (u w : I n → ℝ), E.eval u w = ∑ j, A.entry u j * B.entry w j := by
  sorry

/-- Reverse-mode tape for the full mixed Jacobian Gram, including transposed uses and Moment adjoints [T:1360,1517-1585]. -/
theorem mixed_ntk_encoding (hN : N.Regular) (x y : Input s d) :
    ∃ E : PairedMoment d e v M, ∀ n (u w : I n → ℝ), E.eval u w = mixedNTK N u w x y := by
  obtain ⟨A, hA⟩ := executed_reverse_tape N hN x
  obtain ⟨B, hB⟩ := executed_reverse_tape N hN y
  obtain ⟨E, hE⟩ := pair_gradient_tapes A B
  exact ⟨E, fun n u w => by simpa only [mixedNTK, hA n u, hB n w] using hE n u w⟩

end TensorEngine.TPCor.TP2b
