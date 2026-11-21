import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.NoRank.JointStab

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

abbrev Draw (M d n : ℕ) := (Fin n → Fin d → ℝ) × (Idx M n → ℝ)
abbrev Kernel (r d k : ℕ) := (Fin (r + k) → ℝ) → (Fin (d + k) → ℝ) → ℝ
abbrev Test (r d K : ℕ) := (Fin (r + (K + 1)) → ℝ) → (Fin (d + K) → ℝ) → ℝ

/-- A scalar kernel at a fixed stage, jointly pseudo-Lipschitz in all its arguments. -/
def Joint {a b : ℕ} (f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ) : Prop :=
  ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (stacked f) L p

/-- TP4 A3(1) permits an arbitrary continuous function of the scalar registers. -/
def ParameterOnly {r d k : ℕ} (f : Kernel r d k) : Prop :=
  ∃ F : (Fin (r + k) → ℝ) → ℝ, Continuous F ∧ ∀ a u, f a u = F a

/-- The IV evaluator's kernels with the initial scalars prepended to the earlier moments. -/
structure Program (M d r : ℕ) where
  /-- A matrix-free slot (`none`) appends the zero vector. -/
  mat : ℕ → Option (Fin M)
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → Kernel r d k
  ψ : (k : ℕ) → Kernel r d k

variable {M d r K : ℕ}

def fixed (f : (k : ℕ) → Kernel r d k) (c : Fin r → ℝ) (k : ℕ)
    (m : Fin k → ℝ) : (Fin (d + k) → ℝ) → ℝ := f k (Fin.append c m)

/-- A terminal Nonlin may depend on every Moment, including the one at stage K. -/
inductive Readout (r d K : ℕ) where
  | test (h : Test r d K)
  | moment (b : Fin (K + 1))

def Readout.Regular : Readout r d K → Prop
  | .test h => Joint h
  | .moment _ => True

variable (P : Program M d r)

/-- The last IV matrix index represents a zero instruction. -/
def Program.matIndex (k : ℕ) : Fin (M + 1) :=
  match P.mat k with
  | none => Fin.last M
  | some w => w.castSucc

/-- A matrix-free slot reads no row kernel, even when its unused φ is irregular. -/
def Program.input (k : ℕ) : Kernel r d k :=
  match P.mat k with
  | none => fun _ _ => 0
  | some _ => P.φ k

/-- Supply the virtual zero block deterministically on the caller's draw space. -/
def zeroExtend {n : ℕ} (W : Idx M n → ℝ) (i : Idx (M + 1) n) : ℝ :=
  Fin.snoc (α := fun _ => ℝ) (fun w : Fin M => W (w, i.2)) 0 i.1

abbrev Program.rows (K : ℕ) {n : ℕ} (c : Fin r → ℝ) (q : Draw M d n) :=
  IV.gvarsV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) n q.1 K (zeroExtend q.2)

/-- A matrix-free slot produces zero for every draw and either orientation. -/
theorem Program.rows_none {k n : ℕ} (hk : P.mat k = none) (c : Fin r → ℝ) (q : Draw M d n)
    (i : Fin n) : P.rows (k + 1) c q i (Fin.last k) = 0 := by
  cases ht : P.tr k <;>
    simp [Program.rows, IV.gvarsV, ht, IV.inpV, fixed, Program.input, hk, Ops.linear_apply, Ops.linearT_apply]

abbrev Program.momentAt (K : ℕ) {n : ℕ} (c : Fin r → ℝ) (q : Draw M d n) (b : ℕ) : ℝ :=
  IV.momV (fixed P.ψ c) q.1 (P.rows K c q) b

def Program.eval (o : Readout r d K) {n : ℕ} (c : Fin r → ℝ) (q : Draw M d n) : ℝ :=
  match o with
  | .test h => (∑ i, h (Fin.append c fun b : Fin (K + 1) => P.momentAt K c q b)
      (Fin.append (q.1 i) (P.rows K c q i))) / n
  | .moment b => P.momentAt K c q b

variable (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

abbrev Program.starMoment (K : ℕ) (c : Fin r → ℝ) (b : ℕ) : ℝ :=
  IV.momLimV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ (CFC.sqrt S) K b

abbrev Program.limitRow (K : ℕ) (c : Fin r → ℝ) :=
  IV.zV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ (CFC.sqrt S) K

def Program.limit (o : Readout r d K) (c : Fin r → ℝ) : ℝ :=
  match o with
  | .test h => ∫ ξ, h (Fin.append c fun b : Fin (K + 1) => P.starMoment μ S K c b)
      (P.limitRow μ S K c ξ) ∂(stdPi (d + K))
  | .moment b => P.starMoment μ S K c b

/-- Setup 7.2 with initial vectors independent of all matrices, as in P67 §1's fresh-matrix construction. -/
structure GaussianDraws {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (Q : ∀ n, Ω → Draw M d n) : Prop where
  covariance : S.PosSemidef
  measurable : ∀ n, Measurable (Q n)
  /-- Initial scalars may depend on the entire draw at this width. -/
  law : ∀ n, ν.map (Q n) = IV.ivLaw M n μ S

/-- One Gaussian event for each readout supports substitution of every convergent parameter sequence. -/
def PathLimits {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Q : ∀ n, Ω → Draw M d n)
    (K : ℕ) (c₀ : Fin r → ℝ) : Prop :=
  ∀ o : Readout r d K, o.Regular → ∀ᵐ ω ∂ν, ∀ c : ℕ → Fin r → ℝ,
    Tendsto c atTop (𝓝 c₀) → Tendsto (fun n => P.eval o (c n) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀))

end TensorEngine.Programs.NoRank.Initial
