-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Model
import Mathlib.Analysis.InnerProductSpace.PiL2

open MeasureTheory ProbabilityTheory Finset
open scoped InnerProductSpace Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The ambient Euclidean coordinate space, including disjoint class blocks. -/
abbrev Vec (I : Type) [Fintype I] := EuclideanSpace ℝ I

/-- Query order and source normalization, independently of how queries are chosen. -/
structure Queries (M : Type) where
  key : ℕ → M
  tr : ℕ → Bool
  width : M → ℕ

namespace Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- Earlier queries to the same matrix in the specified relative orientation. -/
def prev (t : ℕ) (opposite : Bool) : Finset ℕ :=
  (range t).filter fun s => Q.key s = Q.key t ∧ (Q.tr s != Q.tr t) = opposite

/-- Matrix of the current query, using its literal transpose when requested. -/
def orient (A : M → Matrix I I ℝ) (t : ℕ) : Matrix I I ℝ :=
  if Q.tr t then (A (Q.key t)).transpose else A (Q.key t)

/-- Apply a matrix in Euclidean coordinates. -/
def mv (A : Matrix I I ℝ) (x : Vec I) : Vec I := WithLp.toLp 2 (A *ᵥ x.ofLp)

/-- Projection represented by an orthonormal family with zero placeholders. -/
def project (S : Finset ℕ) (u : ℕ → Vec I) (x : Vec I) : Vec I :=
  ∑ s ∈ S, ⟪u s, x⟫_ℝ • u s

/-- Gram–Schmidt prefix with zero rather than a reciprocal pivot at a dependent query. -/
def units (h : ℕ → Vec I) : ℕ → List (Vec I)
  | 0 => []
  | t+1 =>
    let prior : List (Vec I) := units h t
    let atSlot (s : ℕ) : Vec I := prior[s]?.getD 0
    let v := h t - project (Q.prev t false) atSlot (h t)
    prior ++ [‖v‖⁻¹ • v]

/-- The unit (or zero) direction at a query. -/
def unit (h : ℕ → Vec I) (t : ℕ) : Vec I := (Q.units h (t+1)).getLastD 0

/-- The normalized innovation length. -/
def diag (h : ℕ → Vec I) (t : ℕ) : ℝ :=
  ‖h t - project (Q.prev t false) (Q.unit h) (h t)‖ / Real.sqrt (Q.width (Q.key t))

/-- The source-normalized projection coefficient. -/
def coeff (h : ℕ → Vec I) (t s : ℕ) : ℝ :=
  ⟪Q.unit h s, h t⟫_ℝ / Real.sqrt (Q.width (Q.key t))

/-- Complete the projected Gaussian innovation with independent auxiliary noise. -/
def innovation (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) : Vec I :=
  if Q.unit h t = 0 then ξ t else
    let x := Real.sqrt (Q.width (Q.key t)) • mv (Q.orient A t) (Q.unit h t)
    x - project (Q.prev t true) (Q.unit h) x + project (Q.prev t true) (Q.unit h) (ξ t)

/-- The unobserved Frobenius projector after t queries. -/
def residual (h : ℕ → Vec I) (t : ℕ) (m : M) (A : Matrix I I ℝ) : Matrix I I ℝ :=
  let U := (range t).filter fun s => Q.key s = m ∧ Q.tr s = false
  let V := (range t).filter fun s => Q.key s = m ∧ Q.tr s = true
  let compl := fun S : Finset ℕ => (1 : Matrix I I ℝ) -
    ∑ s ∈ S, Matrix.of fun i j => (Q.unit h s).ofLp i * (Q.unit h s).ofLp j
  compl V * A * compl U

/-- The two sides of the inverse-free Bolthausen identity (2.1). -/
def InverseEq (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ) : Prop :=
    let u := Q.unit h
    let G := Q.innovation A h ξ
    let a := Q.coeff h
    let diagLen := Q.diag h t
    mv (Q.orient A t) (h t) =
      (∑ r ∈ Q.prev t false, a t r • G r) + diagLen • G t +
      ∑ s ∈ Q.prev t true,
        (⟪G s, h t⟫_ℝ / Real.sqrt (Q.width (Q.key t)) -
          ∑ r ∈ Q.prev s true, a t r * ⟪u r, G s⟫_ℝ) • u s -
      ∑ s ∈ Q.prev t true,
        ((∑ r ∈ (Q.prev t false).filter (s < ·), a t r * ⟪u s, G r⟫_ℝ) +
          diagLen * ⟪u s, G t⟫_ℝ) • u s

/-- Pointwise inverse-free identity (2.1); zero padding does not change it. -/
theorem inverse_free (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ)
    (hn : 0 < Q.width (Q.key t)) : Q.InverseEq A h ξ t := by
  sorry

end Queries

namespace Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- The ambient index for padded rectangular vectors. -/
abbrev Coord := Σ c : C, Fin (n c)

/-- The matrix query schedule of the shipped Spec. -/
def queries : Queries (Fin P.spec.M) := ⟨P.spec.mat, P.spec.tr, n ∘ P.spec.source⟩

/-- Extend a vector by zero outside its width class. -/
def embed (c : C) (x : Fin (n c) → ℝ) : Vec (Coord n) :=
  WithLp.toLp 2 fun i => if h : i.1 = c then x (h ▸ i.2) else 0

/-- Pad rectangular matrices by zero, retaining original source fan-in. -/
def weights (W : WIdx P.spec n → ℝ) (m : Fin P.spec.M) : Matrix (Coord n) (Coord n) ℝ :=
  Matrix.of fun i j =>
    if hi : i.1 = P.spec.target m then
      if hj : j.1 = P.spec.source m then factor P.spec n m * W ⟨m, hi ▸ i.2, hj ▸ j.2⟩ else 0
    else 0

/-- The actual scaled input, extended by zero. -/
def inputs (W : WIdx P.spec n → ℝ) (t : ℕ) : Vec (Coord n) :=
  embed n (P.spec.inputClass t) (fun i => input P.spec n (execute P.spec n W t) i)

/-- The actual output, extended by zero. -/
def outputs (W : WIdx P.spec n → ℝ) (t : ℕ) : Vec (Coord n) :=
  Queries.mv ((P.queries n).orient (P.weights n W) t) (P.inputs n W t)

/-- The padded matrix query agrees with the repository's actual execution. -/
theorem output_execute (W : WIdx P.spec n → ℝ) (t : ℕ) :
    P.outputs n W t = embed n (P.spec.outputClass t) (fun i => execute P.spec n W (t+1) (Fin.last t) i) := by
  sorry

/-- First t outputs and fresh auxiliary vectors, in the enlarged observation filtration. -/
def observations (W : WIdx P.spec n → ℝ) (ξ : ℕ → Vec (Coord n)) (t : ℕ) :
    Fin t → Vec (Coord n) × Vec (Coord n) :=
  fun i => (P.outputs n W i, ξ i)

/-- The canonical product space of the shipped weights and the auxiliary output rows. -/
abbrev Sample := (WIdx P.spec n → ℝ) × (Fin P.T → Coord n → ℝ)

/-- Standard Gaussians before output-class masking. -/
def sampleLaw : Measure (P.Sample n) :=
  (law P.spec n).prod (Measure.pi fun _ : Fin P.T => Measure.pi fun _ : Coord n => gaussianReal 0 1)

/-- Extra Gaussian rows on the query's output class. -/
def noise (x : P.Sample n) (t : ℕ) : Vec (Coord n) :=
  if ht : t < P.T then embed n (P.spec.outputClass t) (fun i => x.2 ⟨t, ht⟩ ⟨_, i⟩) else 0

/-- Innovation in the enlarged execution. -/
def G (x : P.Sample n) (t : ℕ) : Vec (Coord n) :=
  (P.queries n).innovation (P.weights n x.1) (P.inputs n x.1) (P.noise n x) t

/-- Joint law (⋆ₜ) of observations and residuals before and after replacing the weights. -/
def ResidualEq (t : ℕ) : Prop :=
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let O := fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
    P.observations n x.1.1 (P.noise n x.1) t
  let residual := fun (x : P.Sample n) W m =>
    (P.queries n).residual (P.inputs n x.1) t m (P.weights n W m)
  μ.map (fun x => (O x, residual x.1 x.1.1)) =
    μ.map (fun x => (O x, residual x.1 x.2))

/-- The empty transcript leaves both independent copies unobserved. -/
theorem residual_zero : P.ResidualEq n 0 := by
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let F (W : WIdx P.spec n → ℝ) :
      (Fin 0 → Vec (Coord n) × Vec (Coord n)) ×
        (Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ) :=
    (Fin.elim0, P.weights n W)
  have hw : Measurable (fun W => P.weights n W) := by
    refine Measurable.of_eval fun m => Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
    simp only [weights, Matrix.of_apply]
    split_ifs
    all_goals fun_prop
  have hF : Measurable F := measurable_const.prodMk hw
  have hfirst : (P.sampleLaw n).map Prod.fst = law P.spec n := by
    unfold sampleLaw
    exact measurePreserving_fst.map_eq
  have hleft : μ.map (Prod.fst ∘ Prod.fst) = law P.spec n := by
    rw [← Measure.map_map measurable_fst measurable_fst, measurePreserving_fst.map_eq, hfirst]
  have hright : μ.map Prod.snd = law P.spec n := by
    letI : IsProbabilityMeasure (P.sampleLaw n) := by unfold sampleLaw; infer_instance
    exact measurePreserving_snd.map_eq
  unfold ResidualEq
  have h₁ : (fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      (P.observations n x.1.1 (P.noise n x.1) 0,
        fun m => (P.queries n).residual (P.inputs n x.1.1) 0 m (P.weights n x.1.1 m))) =
        F ∘ (fun x => x.1.1) := by
    funext x
    apply Prod.ext (Subsingleton.elim _ _)
    simp [F, Queries.residual]
  have h₂ : (fun x : P.Sample n × (WIdx P.spec n → ℝ) =>
      (P.observations n x.1.1 (P.noise n x.1) 0,
        fun m => (P.queries n).residual (P.inputs n x.1.1) 0 m (P.weights n x.2 m))) =
        F ∘ Prod.snd := by
    funext x
    apply Prod.ext (Subsingleton.elim _ _)
    simp [F, Queries.residual]
  dsimp only
  rw [h₁, h₂]
  change μ.map (F ∘ (Prod.fst ∘ Prod.fst)) = μ.map (F ∘ Prod.snd)
  rw [← Measure.map_map hF (measurable_fst.comp measurable_fst),
    ← Measure.map_map hF measurable_snd, hleft, hright]

/-- Conditioning induction step: the new observed and unobserved components are Frobenius-orthogonal. -/
theorem residual_step (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t < P.T)
    (hprev : P.ResidualEq n t) : P.ResidualEq n (t+1) := by
  sorry

/-- Conditioning induction (⋆ₜ), simultaneously for every underlying rectangular matrix. -/
theorem residual_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t ≤ P.T) :
    P.ResidualEq n t := by
  induction t with
  | zero => exact P.residual_zero n
  | succ t ih =>
    have ht' : t < P.T := Nat.lt_of_succ_le ht
    exact P.residual_step n p q hp hn t ht' (ih ht'.le)

/-- Innovations are Borel functions of the enlarged transcript, so the innovation filtration is smaller. -/
theorem innovation_observed (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) :
    ∃ f : (Fin (t.val+1) → Vec (Coord n) × Vec (Coord n)) → Vec (Coord n),
      Measurable f ∧ ∀ x, P.G n x t = f (P.observations n x.1 (P.noise n x) (t.val+1)) := by
  sorry

/-- The exact Gaussian innovations are independent of the entire observed prefix. -/
theorem innovation_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
    (hr : ∀ t ≤ P.T, P.ResidualEq n t)
    (t : Fin P.T) :
    let c := P.spec.outputClass t
    let g := fun x : P.Sample n => fun i : Fin (n c) => (P.G n x t).ofLp ⟨c, i⟩
    Measurable g ∧ (P.sampleLaw n).map g = (Measure.pi fun _ : Fin (n c) => gaussianReal 0 1) ∧
      IndepFun g (fun x => P.observations n x.1 (P.noise n x) t) (P.sampleLaw n) := by
  sorry

end Program
end TensorEngine.VardimReal.BetaStar
