import Mathlib.Algebra.FreeAlgebra
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.TPCor.RMT.GaussianWords

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- Each polynomial uses one Gaussian and its transpose, or finitely many external generators [F:10–27]. -/
inductive Block (M D : ℕ) where
  | weight (w : Fin M) (p : FreeAlgebra ℝ Bool)
  | external (p : FreeAlgebra ℝ (Fin D))

def Block.color {M D : ℕ} : Block M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

def Block.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Block M D → Square n
  | .weight w p => (FreeAlgebra.lift ℝ (fun t : Bool => if t then (W w).conjTranspose else W w)) p
  | .external p => (FreeAlgebra.lift ℝ B) p

def center {n : ℕ} (A : Square n) : Square n := A - normalizedTrace A • (1 : Square n)

/-- Fresh independent probes implement the Moment centering at each program step [FP:210–225, eq:MixedMomentConverges]. -/
theorem centered_trace_probes {n t : ℕ} (A : Fin t → Square n) :
    normalizedTrace ((List.ofFn fun j => center (A j)).reverse.prod) =
      ∫ u : Fin t → Fin n → ℝ, ∫ v : Fin n → ℝ,
        let out := (List.finRange t).foldl (fun z j =>
          let a := (∑ i, u j i * ((A j).mulVec (u j)) i) / n
          fun i => ((A j).mulVec z) i - a * z i) v
        (∑ i, v i * out i) / n ∂(Programs.stdPi n) ∂(Measure.pi fun _ => Programs.stdPi n) := by
  sorry

def centeredTrace {M D n : ℕ} (v : List (Block M D)) (W : Fin M → Square n)
    (B : Fin D → Square n) : ℝ :=
  normalizedTrace ((v.reverse.map fun a => center (a.eval W B)).prod)

variable {Ω : Type*} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]

def AsymptoticallyFree (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v : List (Block M D), v ≠ [] → v.IsChain (fun a b => a.color ≠ b.color) →
    ASLimit P (fun n ω => centeredTrace v (W n ω) (B n ω)) 0

def Letter.color {M D : ℕ} : Letter M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

/-- Expand the product of centered monomials using the planar trace for each scalar coefficient. -/
def centeredPlanar {n : ℕ} (B : Fin D → Square n) (prefixWord : List (Letter M D)) :
    List (List (Letter M D)) → ℝ
  | [] => planarTrace prefixWord B
  | w :: ws => centeredPlanar B (prefixWord ++ w) ws - planarTrace w B * centeredPlanar B prefixWord ws

theorem alternating_planar_zero {n : ℕ} (hn : 0 < n) (B : Fin D → Square n)
    (v : List (Option (Fin M) × List (Letter M D))) (hv : v ≠ [])
    (hc : v.IsChain (fun a b => a.1 ≠ b.1))
    (hl : ∀ pair ∈ v, ∀ a ∈ pair.2, a.color = pair.1) :
    centeredPlanar B [] (v.map Prod.snd) = 0 := by
  sorry

/-- Planar circular pairings annihilate alternating centered polynomials [F:10–27, FP:199–211]. -/
theorem free_of_planar {W : (n : ℕ) → Ω → Fin M → Square (n + 1)}
    {B : (n : ℕ) → Ω → Fin D → Square (n + 1)} (h : PlanarAS P W B)
    (R : ℝ) (hB : ∀ n ω d, Programs.Stab.OpNormLe (B n ω d) R) :
    AsymptoticallyFree P W B := by
  sorry

/-- The deterministic-matrix specialization uses one external algebra and the centering of [F:10–27]. -/
theorem gaussian_deterministic_free (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    AsymptoticallyFree P X.weight (fun n _ => B n) :=
  free_of_planar (deterministic_planarAS X B R hB) R (fun n _ d => hB n d)

theorem diagonal_opNormLe {n : ℕ} (a : Fin n → ℝ) (R : ℝ) (h : ∀ i, |a i| ≤ R) :
    Programs.Stab.OpNormLe (Matrix.diagonal a) R := by
  sorry

/-- All bounded diagonal images share one colour in TP3 [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem gaussian_diagonal_free (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    AsymptoticallyFree P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  exact free_of_planar (diagonal_planarAS X b R hb) R
    (fun n ω d => diagonal_opNormLe _ R (hb n ω d))

/-- The square NETSOR⊤ free independence principle [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem netsor_asymptotically_free (X : SquareDraw P M)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (ψ : Fin D → (Fin K → ℝ) → ℝ) (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R) :
    AsymptoticallyFree P X.weight (fun n ω d => Matrix.diagonal fun i =>
      ψ d (Programs.gvarsT mat tr σ φ (n + 1) K (X.raw n ω) i)) :=
  gaussian_diagonal_free X _ R (fun n ω d i => hb d _)

def signGate (x : ℝ) : ℝ := if 0 ≤ x then 1 else -1

/-- Two standard Gaussian input vectors, sampled as two independent row sums. -/
def signInput {n : ℕ} (G : Programs.Idx 2 n → ℝ) (w : Fin 2) : Fin n → ℝ :=
  Ops.linear ((Real.sqrt n)⁻¹) (Programs.blk G w) (fun _ => 1)

theorem sign_input_joint_law (X : SquareDraw P 2) (n : ℕ) (i : Fin (n + 1)) :
    MeasurePreserving (fun ω w => signInput (X.raw n ω) w i) P (Programs.stdPi 2) := by
  sorry

/- [J:67–69, cor:NNFreeIndependence] “Furthermore, for any mutually independent partition
   $\mathcal{X}_{1},\ldots,\mathcal{X}_{k}$ of $\{Z^{x}:x\in\pi\}$, the random diagonal matrix collections
   $\mathcal D(\{x: Z^{x}\in\mathcal{X}_{1}\}),\ldots,\mathcal D(\{x:Z^{x}\in\mathcal{X}_{k}\})$
   are asymptotically free.” Take the two independent Gaussian input registers above, no Nonlin,
   and the bounded sign image in each collection. ABAB alternates and has limit one. -/
theorem independent_sign_diagonals_counterexample (X : SquareDraw P 2) :
    ASLimit P (fun n ω =>
      let D := fun w : Fin 2 => center (Matrix.diagonal fun i => signGate (signInput (X.raw n ω) w i))
      normalizedTrace (D 0 * D 1 * D 0 * D 1)) 1 := by
  sorry

/-- The true joint diagonal law is the ordinary joint row law [N:186–200, J:67–69 corrected]. -/
theorem diagonal_joint_moments (X : SquareDraw P M)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k))
    (ψ : Fin D → (Fin K → ℝ) → ℝ) (hψ : ∀ d, Measurable (ψ d))
    (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R) (v : List (Fin D)) :
    ASLimit P (fun n ω => normalizedTrace ((v.map fun d => Matrix.diagonal fun i =>
      ψ d (Programs.gvarsT mat tr σ φ (n + 1) K (X.raw n ω) i)).prod))
      (∫ u, (v.map fun d => ψ d u).prod ∂(Programs.Measurable.limLaw mat tr σ φ K)) := by
  sorry

end TensorEngine.TPCor.RMT
