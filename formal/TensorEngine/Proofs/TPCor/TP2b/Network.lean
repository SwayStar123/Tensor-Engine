import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.TPCor.NTK.Gradient

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

/-- In [T:530-538,581-588] only the body is a tensor program. Embeddings can share a trainable matrix. -/
structure Network (d s e v M K : ℕ) where
  embed : Fin s → Fin e
  body : Program M (s + v) 0
  last : Test 0 (s + v) K
  trainVector : Fin v → Bool

/-- A matrix-free body with one seed-row Moment and a terminal feature [T:566,937-951]. -/
def oneMomentNetwork {d s e : ℕ} (embed : Fin s → Fin e)
    (moment : (Fin (s + 0) → ℝ) → ℝ) (last : Test 0 (s + 0) 0) : Network d s e 0 0 0 where
  embed := embed
  body := {
    mat := fun _ => none
    tr := fun _ => false
    σ := fun _ => 0
    φ := fun _ _ _ => 0
    ψ := fun k _ u => moment (fun i => u (Fin.castAdd k i)) }
  last := last
  trainVector := Fin.elim0

abbrev Parameters (d e v M n : ℕ) :=
  (Fin e × Fin n × Fin d) ⊕ (Idx M n ⊕ ((Fin v × Fin n) ⊕ Fin n))

variable {d s e v M K : ℕ} (N : Network d s e v M K)

abbrev Input (s d : ℕ) := Fin s → Fin d → ℝ

def bodyDraw {n : ℕ} (w : Parameters d e v M n → ℝ) (x : Input s d) : Draw M (s + v) n :=
  (fun i => Fin.append
    (fun a : Fin s => Training.hid (fun l j => w (.inl (N.embed a,l,j))) (x a) i)
    (fun a : Fin v => w (.inr (.inr (.inl (a,i))))),
   fun j => w (.inr (.inl j)))

def feature {n : ℕ} (w : Parameters d e v M n → ℝ) (x : Input s d) (i : Fin n) : ℝ :=
  let q := bodyDraw N w x
  let c : Fin 0 → ℝ := Fin.elim0
  N.last (Fin.append c fun b : Fin (K + 1) => N.body.momentAt K c q b)
    (Fin.append (q.1 i) (N.body.rows K c q i))

def output {n : ℕ} (w : Parameters d e v M n → ℝ) (x : Input s d) : ℝ :=
  CLT.readout (feature N w x) (fun i => w (.inr (.inr (.inr i))))

def trainable {n : ℕ} : Parameters d e v M n → Bool
  | .inr (.inr (.inl (a,_))) => N.trainVector a
  | _ => true

def direction {n : ℕ} (w : Parameters d e v M n → ℝ) (x : Input s d)
    (j : Parameters d e v M n) : ℝ :=
  if trainable N j then NTK.gradient (output N) w x j else 0

def initNTK {n : ℕ} (w : Parameters d e v M n → ℝ) (x y : Input s d) : ℝ :=
  ∑ j, direction N w x j * direction N w y j

/-- The unrolled SGD iterates train the raw parameters with batch size and step size one [T:593-602]. -/
def iterate {n : ℕ} (w : Parameters d e v M n → ℝ) (sample : ℕ → Input s d)
    (slope : ℕ → ℝ → ℝ) : ℕ → Parameters d e v M n → ℝ
  | 0 => w
  | t + 1 =>
    let u := iterate w sample slope t
    fun j => u j - slope t (output N u (sample t)) * direction N u (sample t) j

/-- The signed update in TP2b `eq:ntkdynamics` [T:597-602]. -/
def kernelIterate {b : ℕ} (Θ : Matrix (Fin b) (Fin b) ℝ) (sample : ℕ → Fin b)
    (slope : ℕ → ℝ → ℝ) (z : Fin b → ℝ) : ℕ → Fin b → ℝ
  | 0 => z
  | t + 1 =>
    let g := kernelIterate Θ sample slope z t
    fun a => g a - Θ a (sample t) * slope t (g (sample t))

/-- Joint PL gates and joint PL partials include differentiable gates with polynomially bounded second derivatives. -/
def RegularGate {p q : ℕ} (f : (Fin p → ℝ) → (Fin q → ℝ) → ℝ) : Prop :=
  Differentiable ℝ (NoRank.stacked f) ∧ Joint f ∧
    ∀ i : Fin (p + q), ∃ C j, Limits.PseudoLipschitz
      (fun z => fderiv ℝ (NoRank.stacked f) z (Pi.single i 1)) C j

structure Network.Regular : Prop where
  inputGate : ∀ j < K, RegularGate (N.body.input j)
  momentGate : ∀ j ≤ K, RegularGate (N.body.ψ j)
  outputGate : RegularGate N.last

end TensorEngine.TPCor.TP2b
