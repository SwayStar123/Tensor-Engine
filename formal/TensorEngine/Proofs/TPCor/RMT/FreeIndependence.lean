import Mathlib.Algebra.FreeAlgebra
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Programs.Initial.Defs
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

/-- The first listed factor acts first, as in [F:25]. -/
def centeredTrace {n : ℕ} (factors : List (Square n)) : ℝ :=
  normalizedTrace ((factors.map center).reverse.prod)

/-- Fresh independent probes implement the Moment centering at each program step [FP:210–225, eq:MixedMomentConverges]. -/
theorem centered_trace_probes {n t : ℕ} (A : Fin t → Square n) :
    centeredTrace (List.ofFn A) =
      ∫ u : Fin t → Fin n → ℝ, ∫ v : Fin n → ℝ,
        let out := (List.finRange t).foldl (fun z j =>
          let a := (∑ i, u j i * ((A j).mulVec (u j)) i) / n
          fun i => ((A j).mulVec z) i - a * z i) v
        (∑ i, v i * out i) / n ∂(Programs.stdPi n) ∂(Measure.pi fun _ => Programs.stdPi n) := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]

/-- The fixed-length alternating trace test of [F:20–25] for a family of coloured factors. -/
def CenteredWordsVanish {β ι : Type*} (P : Measure Ω) (color : β → ι)
    (A : (n : ℕ) → Ω → β → Square (n + 1)) (k : ℕ) : Prop :=
  ∀ v : List β, v.length = k → v.IsChain (fun a b => color a ≠ color b) →
    ASLimit P (fun n ω => centeredTrace (v.map (A n ω))) 0

def AsymptoticallyFree (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ k, 0 < k → CenteredWordsVanish P (Block.color (M := M) (D := D))
    (fun n ω => Block.eval (W n ω) (B n ω)) k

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

/-- Each weight's fixed initialization scale can be substituted into its two polynomial generators. -/
theorem free_of_planar {W : (n : ℕ) → Ω → Fin M → Square (n + 1)}
    {B : (n : ℕ) → Ω → Fin D → Square (n + 1)} (h : PlanarAS P W B)
    (R : ℝ) (hB : ∀ n ω d, Programs.Stab.OpNormLe (B n ω d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • W n ω w) B := by
  sorry

/-- The deterministic-matrix specialization uses one external algebra and the centering of [F:10–27]. -/
theorem gaussian_deterministic_free (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n _ => B n) :=
  free_of_planar (deterministic_planarAS X B R hB) R (fun n _ d => hB n d) σ

theorem diagonal_opNormLe {n : ℕ} (a : Fin n → ℝ) (R : ℝ) (h : ∀ i, |a i| ≤ R) :
    Programs.Stab.OpNormLe (Matrix.diagonal a) R := by
  sorry

/-- All bounded diagonal images share one colour in TP3 [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem gaussian_diagonal_free (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w)
      (fun n ω d => Matrix.diagonal (b n ω d)) := by
  exact free_of_planar (diagonal_planarAS X b R hb) R
    (fun n ω d => diagonal_opNormLe _ R (hb n ω d)) σ

/-- The square NETSOR⊤ free independence principle [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem netsor_asymptotically_free {I : ℕ} (X : SquareDraw P M)
    (V : (n : ℕ) → Ω → Fin (n + 1) → Fin I → ℝ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : Fin M → ℝ)
    (φ : (k : ℕ) → (Fin (I + k) → ℝ) → ℝ) (K : ℕ)
    (ψ : Fin D → (Fin (I + K) → ℝ) → ℝ) (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n ω d =>
      let rows := Programs.IV.gvarsV mat tr (fun k => σ (mat k)) (fun k _ => φ k)
        (fun _ _ _ => 0) (n + 1) (V n ω) K (X.raw n ω)
      Matrix.diagonal fun i => ψ d (Fin.append (V n ω i) (rows i))) :=
  gaussian_diagonal_free X _ R (fun n ω d i => hb d _) σ

def signGate (x : ℝ) : ℝ := if 0 ≤ x then 1 else -1

/-- Four inputs 2eⱼ to the same linear first layer give the four NETSOR input vectors [N:60–63]. -/
def signInput {n : ℕ} (G : Fin n → Fin 4 → ℝ) (w : Fin 4) : Fin n → ℝ :=
  Limits.pre 4 n 1 id (Pi.single w 2) 0 ((), G)

theorem sign_input_joint_law (n : ℕ) :
    MeasurePreserving (fun (G : Fin n → Fin 4 → ℝ) i w => signInput G w i)
      (Limits.weightLaw n 4) (Measure.pi fun _ : Fin n => Programs.stdPi 4) := by
  sorry

/- [J:67–69, cor:NNFreeIndependence]
Furthermore, for any mutually independent partition $\mathcal{X}_{1},\ldots,\mathcal{X}_{k}$ of $\{Z^{x}:x\in\pi\}$, the random diagonal matrix collections
$\mathcal D(\{x: Z^{x}\in\mathcal{X}_{1}\}),\ldots,\mathcal D(\{x:Z^{x}\in\mathcal{X}_{k}\})$
are asymptotically free.
The program consists of the four first-layer vectors in [N:63], with singleton partition and no Nonlin.
Their entire row array has the product law above. Sign is a bounded image [F:44]. The projection
polynomials use colours 1,0,1,0 from right to left. Both the family and word have size four [F:11–25]. -/
theorem independent_sign_diagonals_counterexample
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)) :
    let A := fun n ω (w : Fin 4) => Matrix.diagonal fun i => signGate (signInput (G n ω) w i)
    let word : List (Fin 4) := [1, 0, 1, 0]
    ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 ∧
      ¬ CenteredWordsVanish P id A 4 := by
  sorry

/-- The true joint diagonal law is the ordinary joint row law [N:186–200, J:67–69 corrected]. -/
theorem diagonal_joint_moments (X : SquareDraw P M)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k))
    (ψ : Fin D → (Fin K → ℝ) → ℝ) (hψ : ∀ d, Measurable (ψ d))
    (hψb : ∀ d, Programs.Measurable.PolyBounded (ψ d)) (v : List (Fin D)) :
    let μ := Programs.Measurable.limLaw mat tr σ φ K
    let T := fun n ω => normalizedTrace ((v.map fun d => Matrix.diagonal fun i =>
      ψ d (Programs.gvarsT mat tr σ φ (n + 1) K (X.raw n ω) i)).prod)
    ASLimit P T (∫ u, (v.map fun d => ψ d u).prod ∂μ) ∧
      (ProbabilityTheory.iIndepFun ψ μ →
        ASLimit P T (∏ d, ∫ u, (ψ d u) ^ v.count d ∂μ)) := by
  sorry

end TensorEngine.TPCor.RMT
