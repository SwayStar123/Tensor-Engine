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

variable {M d k b : ℕ} (P : RowProgram M d) (B : BackwardPass (Signal (d + k)) b)

def matrixGradient {n : ℕ} (q : Draw M d n) (a : Fin b) (w : Fin B.matrices)
    (i j : Fin n) : ℝ :=
  (∑ s : Fin B.uses, if B.owner s = w then
    (B.adjoint a s).val (P.row k q i) * (B.source a s).val (P.row k q j) else 0) / n

def vectorGradient {n : ℕ} (q : Draw M d n) (a : Fin b) (v : Fin B.vectors) (i : Fin n) : ℝ :=
  (B.vector a v).val (P.row k q i) / Real.sqrt n

/-- Gram of the finite gradients with respect to the factored trainable parameters [M:345-347]. -/
def empirical {n : ℕ} (q : Draw M d n) : Matrix (Fin b) (Fin b) ℝ := fun a a' =>
  (∑ w, ∑ i, ∑ j, matrixGradient P B q a w i j * matrixGradient P B q a' w i j) +
    ∑ v, ∑ i, vectorGradient P B q a v i * vectorGradient P B q a' v i

def assemble {u m v : ℕ} (owner : Fin u → Fin m) (D C : Fin u → Fin u → ℝ) (V : Fin v → ℝ) : ℝ :=
  (∑ s, ∑ t, if owner s = owner t then D s t * C s t else 0) + ∑ j, V j

/-- Shared weights contribute all ordered pairs of uses in TP2's `eqn:NTKlimit` [M:382-384]. -/
def contraction {α : Type} {b : ℕ} (B : BackwardPass α b) (pair : α → α → ℝ) (a a' : Fin b) : ℝ :=
  assemble B.owner (fun s t => pair (B.adjoint a s) (B.adjoint a' t))
    (fun s t => pair (B.source a s) (B.source a' t)) (fun v => pair (B.vector a v) (B.vector a' v))

def samplePair {n : ℕ} (q : Draw M d n) (x y : Signal (d + k)) : ℝ :=
  Rates.meanProd n (fun i => x.val (P.row k q i)) (fun i => y.val (P.row k q i))

def limitPair (x y : Signal (d + k)) : ℝ := P.meanTest (fun u => x.val u * y.val u)

/-- Factor the executed weight-gradient Gram before taking limits [M:359-365]. -/
theorem empirical_eq_contraction {n : ℕ} (q : Draw M d n) (a a' : Fin b) :
    empirical P B q a a' = contraction B (samplePair P q) a a' := by
  sorry

variable {ro : Fin d → Bool} (hb : P.BackpropLike ro k)
  (hφ : ∀ t, Programs.Measurable.PolyBounded (P.φ t))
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
/-- TP2 `cor:NTKConvergence` [M:651-660], for a finite batch's BP-like gradient program [F:201-214]. -/
theorem bplike_ntk_at_init :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => empirical P B (q n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) :=
  contraction_ae P B ν q (signal_pair_ae P hb hφ ν q hq)

/-- An embedding matrix of fixed fan-in contributes one vector block per input coordinate. -/
abbrev Parameter (m v n : ℕ) := Idx m n ⊕ (Fin v × Fin n)

def coordinate {n : ℕ} (z : Draw M d n) (a : Fin b) :
    Parameter B.matrices B.vectors n → ℝ
  | .inl (m,i,j) => matrixGradient P B z a m i j
  | .inr (v,i) => vectorGradient P B z a v i

/-- The interpretation of a backward program as a derivative is a finite-width chain-rule identity [M:345-365]. -/
theorem tangentKernel_eq_empirical {n : ℕ} {u : Parameter B.matrices B.vectors n → ℝ}
    {f : (Parameter B.matrices B.vectors n → ℝ) → Fin b → ℝ} {z : Draw M d n}
    (h : ∀ a j, gradient f u a j = coordinate P B z a j) (a a' : Fin b) :
    tangentKernel f u a a' = empirical P B z a a' := by
  classical
  simp only [tangentKernel, h, Fintype.sum_sum_type, Fintype.sum_prod_type, coordinate, empirical]

include hb hφ hq in
/-- TP2 `cor:NTKConvergence` [M:651-660] for a network represented by its forward and reverse program. -/
theorem network_ntk_at_init
    (f : ∀ n, (Parameter B.matrices B.vectors n → ℝ) → Fin b → ℝ)
    (u : ∀ n, Ω → Parameter B.matrices B.vectors n → ℝ)
    (hgrad : ∀ n, ∀ᵐ ω ∂ν, ∀ a j, gradient (f n) (u n ω) a j = coordinate P B (q n ω) a j) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => tangentKernel (f n) (u n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) := by
  filter_upwards [ae_all_iff.2 hgrad, bplike_ntk_at_init P B hb hφ ν q hq] with ω hg hK
  intro a a'
  exact (hK a a').congr' (Filter.Eventually.of_forall fun n =>
    (tangentKernel_eq_empirical P B (hg n) a a').symm)

end TensorEngine.TPCor.NTK
