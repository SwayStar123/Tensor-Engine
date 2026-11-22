import TensorEngine.Proofs.TPCor.NTK.Initialization
import TensorEngine.Proofs.TPCor.NTK.MLPModel

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs
open Programs.NoRank.Initial (Draw)

variable {d b : ℕ} (L : ℕ) (x : Fin b → Fin d → ℝ)

abbrev seeds (L d : ℕ) := d + L + 2

/-- The seed and physical matrix slots give exactly the trained parameters, also at L = 0. -/
def unpack {n : ℕ} (q : Draw L (seeds L d) n) : Param L d n → ℝ
  | .inl (i,j) => q.1 i ⟨j, by
      unfold seeds
      omega⟩
  | .inr (.inl (m,i,j)) => q.2 (m,i,j)
  | .inr (.inr (.inl (s,i))) => q.1 i ⟨d + s, by
      unfold seeds
      omega⟩
  | .inr (.inr (.inr i)) => q.1 i (Fin.last (d + L + 1))

def preRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  eg u (d + j) + if j = 0 then Training.hinit (x a) (fun i => eg u i)
    else eg u (seeds L d + (j - 1) * b + a)

def upstreamRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  if j = L then eg u (d + L + 1) else eg u (seeds L d + L * b + (L - 1 - j) * b + a)

def activationRead (φ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  φ (preRead L x j a u)

def adjointRead (Dφ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  Dφ (preRead L x j a u) * upstreamRead L j a u

def layerIndex (b t : ℕ) := if t < L * b then t / b else L - 1 - (t - L * b) / b

def gate (φ Dφ : ℝ → ℝ) (t : ℕ) (u : Fin (seeds L d + t) → ℝ) : ℝ :=
  if ha : t % b < b then
    let a : Fin b := ⟨t % b, ha⟩
    let j := layerIndex L b t
    if t < L * b then activationRead L x φ j a u
    else if t < 2 * (L * b) then adjointRead L x Dφ (j + 1) a u
    else 0
  else 0

variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ)

include h in
theorem gate_regular (t : ℕ) :
    let regular := fun f : (Fin (seeds L d + t) → ℝ) → ℝ => Measurable f ∧ Programs.Measurable.PolyBounded f
    regular (gate L x φ Dφ t) ∧ ∀ j ≤ L, ∀ a : Fin b,
      regular (activationRead L x φ j a) ∧ regular (adjointRead L x Dφ j a) := by
  sorry

def trace : RowProgram L (seeds L d) where
  mat t := ⟨layerIndex L b t % (L + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
  tr t := decide (L * b ≤ t ∧ t < 2 * (L * b))
  σ := fun _ => 1
  φ := gate L x φ Dφ
  borel := fun t => (gate_regular L x h t).1.1
  μ := 0
  S := 1
  psd := Matrix.PosSemidef.one

local notation "P" => trace L x h
local notation "k₀" => 2 * (L * b)

theorem unpack_law (n : ℕ) : MeasurePreserving (unpack (d := d) L (n := n))
    (IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1) (stdG (Param L d n)) := by
  sorry

theorem trace_backprop :
    (P).BackpropLike (fun i => decide (i.val = d + L + 1)) k₀ := by
  sorry

theorem trace_execution {n : ℕ} (q : Draw L (seeds L d) n) (s : ℕ) (hs : s ≤ L)
    (a : Fin b) (i : Fin n) :
    let u := (P).row k₀ q i
    preRead L x s a u = pre φ (unpack L q) (x a) s i ∧
    adjointRead L x Dφ s a u = delta φ Dφ (unpack L q) (x a) (L - s) i := by
  sorry

/-- The forward preactivations use the preceding activation Gram and the shared bias [M:220-227]. -/
theorem forward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) =
      cov φ x (s + 1) i j := by
  sorry

/-- Independent forward and reverse Gaussian classes factor each derivative pairing [M:247-258,F:179-189]. -/
theorem backward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u =>
      adjointRead L x Dφ s i u * adjointRead L x Dφ s j u) = backwardCov φ Dφ x L (L - s) i j := by
  sorry

/- TP2 eq:MLPGradKernelRec [M:254-257], verbatim from maintext.tex:
(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc}
    C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\
    C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi})
    \end{array}\right)+1\right)
   The derivative arguments at [M:242] are h^l and h̄^l.
   One hidden layer, one scalar input ξ = 0, unit Gaussian weights and bias, φ(z) = z² and Dφ(z) = 2z
   satisfy [M:165-172,651-660]. Then h¹ has variance 1, C¹ = 3 and D² = 1. -/
/-- TP2 [M:249-257] evaluates the derivative on the preactivation, with covariance C^{l-1}+1. -/
theorem quadratic_gate_covariance_index :
    let x : Fin 1 → Fin 1 → ℝ := 0
    let C₁ := cov (fun z => z ^ 2) x 1
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (0,i)))) ^ 2) 4 ∧
      backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 0 0 0 0 = 4 ∧
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₁ a a' + 1) = 16 := by
  sorry

end TensorEngine.TPCor.NTK.MLP
