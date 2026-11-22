import TensorEngine.Proofs.Rates.PairDefs
import TensorEngine.Proofs.TPCor.NTK.Gradient
import TensorEngine.Proofs.TPCor.Rows

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)

/-- A coordinate of a forward activation or a scaled reverse-mode adjoint [M:340-365]. -/
structure Signal (l : ℕ) where
  val : (Fin l → ℝ) → ℝ
  borel : Measurable val
  bound : Programs.Measurable.PolyBounded val

/-- The reverse pass emits an outer product per use and one accumulated adjoint per vector parameter. -/
structure BackwardPass (α : Type) (b : ℕ) where
  matrices : ℕ
  uses : ℕ
  vectors : ℕ
  owner : Fin uses → Fin matrices
  source : Fin b → Fin uses → α
  adjoint : Fin b → Fin uses → α
  vector : Fin b → Fin vectors → α

def assemble {u m v : ℕ} (owner : Fin u → Fin m) (D C : Fin u → Fin u → ℝ) (V : Fin v → ℝ) : ℝ :=
  (∑ s, ∑ t, if owner s = owner t then D s t * C s t else 0) + ∑ j, V j

/-- Physical axes of the trainable tensors in [M:340-365]. -/
structure Axes (C : Type) (m v : ℕ) where
  dst : Fin m → C
  src : Fin m → C
  vec : Fin v → C

namespace Axes

variable {α C : Type} {b m v : ℕ}

abbrev Parameter (A : Axes C m v) (N : C → ℕ) :=
  (Σ w : Fin m, Fin (N (A.dst w)) × Fin (N (A.src w))) ⊕ (Σ j : Fin v, Fin (N (A.vec j)))

variable (B : BackwardPass α b) (A : Axes C B.matrices B.vectors)

def coordinate (N : C → ℕ) (read : (c : C) → Fin (N c) → α → ℝ) (a : Fin b) :
    A.Parameter N → ℝ
  | .inl ⟨w, i, j⟩ =>
    (∑ s, if B.owner s = w then
      read (A.dst w) i (B.adjoint a s) * read (A.src w) j (B.source a s) else 0) /
      (Real.sqrt (N (A.dst w)) * Real.sqrt (N (A.src w)))
  | .inr ⟨v, i⟩ => read (A.vec v) i (B.vector a v) / Real.sqrt (N (A.vec v))

/-- Shared parameters contribute all ordered pairs of uses on their physical axes [M:382-384]. -/
def contraction (pair : C → α → α → ℝ) (a a' : Fin b) : ℝ :=
  assemble B.owner (fun s t => pair (A.dst (B.owner s)) (B.adjoint a s) (B.adjoint a' t))
    (fun s t => pair (A.src (B.owner s)) (B.source a s) (B.source a' t))
    (fun v => pair (A.vec v) (B.vector a v) (B.vector a' v))

end Axes

/-- Factor the finite Gram in physical parameter coordinates, including rectangular and empty blocks. -/
theorem empirical_eq_contraction {α C : Type} {b : ℕ} (B : BackwardPass α b)
    (A : Axes C B.matrices B.vectors) (N : C → ℕ) (read : (c : C) → Fin (N c) → α → ℝ)
    (a a' : Fin b) :
    (∑ j, Axes.coordinate B A N read a j * Axes.coordinate B A N read a' j) =
      Axes.contraction B A (fun c x y =>
        Rates.meanProd (N c) (fun i => read c i x) (fun i => read c i y)) a a' := by
  sorry

variable {M d k b : ℕ} (P : RowProgram M d) (B : BackwardPass (Signal (d + k)) b)

private abbrev squareAxes (m v : ℕ) : Axes Unit m v := ⟨fun _ => (), fun _ => (), fun _ => ()⟩

abbrev Parameter (m v n : ℕ) := (squareAxes m v).Parameter (fun _ => n)

def coordinate {n : ℕ} (q : Draw M d n) (a : Fin b) : Parameter B.matrices B.vectors n → ℝ :=
  Axes.coordinate B (squareAxes _ _) (fun _ => n) (fun _ i f => f.val (P.row k q i)) a

def empirical {n : ℕ} (q : Draw M d n) (a a' : Fin b) : ℝ :=
  ∑ j, coordinate P B q a j * coordinate P B q a' j

def contraction {α : Type} {b : ℕ} (B : BackwardPass α b) (pair : α → α → ℝ) :=
  Axes.contraction B (squareAxes _ _) (fun _ => pair)

def samplePair {n : ℕ} (q : Draw M d n) (x y : Signal (d + k)) : ℝ :=
  Rates.meanProd n (fun i => x.val (P.row k q i)) (fun i => y.val (P.row k q i))

def limitPair (x y : Signal (d + k)) : ℝ := P.meanTest (fun u => x.val u * y.val u)

variable {ro : Fin d → Bool} (hb : P.BackpropLike ro k)
  (hφ : ∀ t < k, Programs.Measurable.PolyBounded (P.φ t))
  {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ n, Ω → Draw M d n)
  (hq : GaussianDraws (fun _ => ν) P.μ P.S q)

include hb hφ hq in
theorem signal_pair_ae (x y : Signal (d + k)) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => samplePair P (q n ω) x y) atTop (𝓝 (limitPair P x y)) := by
  have hm := x.borel.mul y.borel
  have h := P.polynomial_test_rate hφ hm (x.bound.mul y.bound)
  rw [P.regressionMean_eq hm (P.backprop_row_law hφ hb)] at h
  exact P.testRate_ae h ν q hq

theorem contraction_ae (h : ∀ x y : Signal (d + k), ∀ᵐ ω ∂ν,
    Tendsto (fun n => samplePair P (q n ω) x y) atTop (𝓝 (limitPair P x y))) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => empirical P B (q n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) := by
  sorry

include hb hφ hq in
/-- The Gram assembled from the BP-like tape converges on every coupling [F:201-214]. -/
theorem bplike_ntk_at_init :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => empirical P B (q n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) :=
  contraction_ae P B ν q (signal_pair_ae P hb hφ ν q hq)

/-- The interpretation of a backward program as a derivative is a finite-width chain-rule identity [M:345-365]. -/
theorem tangentKernel_eq_empirical {n : ℕ} {u : Parameter B.matrices B.vectors n → ℝ}
    {f : (Parameter B.matrices B.vectors n → ℝ) → Fin b → ℝ} {z : Draw M d n}
    (h : ∀ a j, gradient f u a j = coordinate P B z a j) (a a' : Fin b) :
    tangentKernel f u a a' = empirical P B z a a' := by
  simp only [tangentKernel, h, empirical]

include hb hφ hq in
/-- TP2 `cor:NTKConvergence` [M:651-660] for a network represented by its forward and reverse program. -/
theorem network_ntk_at_init
    (f : ∀ n, (Parameter B.matrices B.vectors n → ℝ) → Fin b → ℝ)
    (u : ∀ n, Ω → Parameter B.matrices B.vectors n → ℝ)
    (hgrad : ∀ n, ∀ᵐ ω ∂ν, ∀ a, HasCoordinates (fun w => f n w a) (u n ω) (coordinate P B (q n ω) a)) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => tangentKernel (f n) (u n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) := by
  filter_upwards [ae_all_iff.2 hgrad, bplike_ntk_at_init P B hb hφ ν q hq] with ω hg hK
  intro a a'
  exact (hK a a').congr' (Filter.Eventually.of_forall fun n =>
    (tangentKernel_eq_empirical P B (fun i j => (hg n i).gradient_eq j) a a').symm)

end TensorEngine.TPCor.NTK
