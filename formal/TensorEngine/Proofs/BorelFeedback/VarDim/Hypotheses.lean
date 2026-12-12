import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import TensorEngine.Proofs.VardimRate.BorelLocal

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimRate VardimReal VardimReal.Forward

variable {C : Type} [DecidableEq C] {M L K : ℕ} (P : Program C M L) (p : Scales)

/-- The forward-only and one-orientation regimes share the unit-scale population recursion. -/
def unitScales : Scales := ⟨1, 1⟩

/-- Positive output coordinates of a population prefix. -/
def Program.pos (k : ℕ) : Finset (Fin k) := Finset.univ.filter (fun j => 0 < P.pivot p j)

/-- The selected singular coordinates, including all zero coordinates when dead = univ. -/
def Program.deadAt (dead : Set ℕ) (k : ℕ) : Finset (Fin k) :=
  Finset.univ.filter (fun j => P.pivot p j = 0 ∧ j.val ∈ dead)

/-- The innovation marginal of the population row law. -/
def Program.reducedLaw (k : ℕ) := (P.pop p k).law.map (pick (P.pos p k))

/-- Reconstruction from positive and dead coordinates and exact-step coefficients. -/
def Program.embed (dead : Set ℕ) (b : Coefficients L) (k : ℕ) (t : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (v : Row (Fintype.card ↑(P.deadAt p dead k))) : Row k :=
  fun j =>
    if j ∈ P.pos p k then picked (P.pos p k) u j
    else if j ∈ P.deadAt p dead k then picked (P.deadAt p dead k) v j
    else ∑ a ∈ P.keep p j (cls P.mat P.tr j), b j t a * picked (P.pos p k) u a

/-- The population linear reconstruction restricted to the selected zero coordinates. -/
def Program.surrogate (dead : Set ℕ) (k : ℕ) :
    Row (Fintype.card ↑(P.pos p k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt p dead k)) :=
  LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
    let m := ((Fintype.equivFin ↑(P.deadAt p dead k)).symm i).val.val
    let a := ((Fintype.equivFin ↑(P.pos p k)).symm j).val.val
    if a ∈ P.keep p m (cls P.mat P.tr m) then P.coef p m a else 0))

/-- The masked test lifted back to the joint padded row. -/
def Program.classTest {k : ℕ} (c : C) (f : Row k × Row L → ℝ) : Row k × Row L → ℝ :=
  fun x => f (P.mask c x.1, x.2)

/-- Class-masked gates and moment integrands are tested at their own prefixes. -/
def Program.integrands (D : (k : ℕ) → (Row k × Row L → ℝ) → Prop) (K : ℕ) : Prop :=
  (∀ k < K, D k (fun x => P.gate k x.1 x.2)) ∧
    ∀ j, match P.scalar j with
      | .map _ => True
      | .moment ψ => D (P.time j) (P.classTest (P.momentClass j) (momentTest j ψ))

/-- Scalar scheduling and Borel scalar maps continuous at their frozen inputs. -/
def Program.scalarRegular (K : ℕ) : Prop :=
  (∀ j, P.time j ≤ K) ∧ ∀ j, match P.scalar j with
    | .map Φ => Measurable Φ ∧ ContinuousAt Φ (prior j (P.pop p (P.time j)).θ)
    | .moment _ => True

/-- Measurability of effective input and scalar instructions on their windows. -/
def Program.jointBorel (K : ℕ) : Prop :=
  P.integrands (fun _ => Measurable) K ∧ ∀ j, match P.scalar j with
    | .map Φ => Measurable Φ
    | .moment _ => True

/-- Each matrix-orientation class uses a common nonzero population multiplier. -/
def ClassScales : Prop :=
  ∃ σc : Fin (2*M) → ℝ, (∀ w, σc w ≠ 0) ∧ p.σ = fun k => σc (cls P.mat P.tr k)

/-- Scales agree within each orientation on the executed prefix, with no tail constraint. -/
def PrefixScales (K : ℕ) : Prop :=
  ∃ σc : Fin (2*M) → ℝ, (∀ w, σc w ≠ 0) ∧
    (fun j : Fin K => p.σ j) = fun j : Fin K => σc (cls P.mat P.tr j)

lemma ClassScales.prefix {P : Program C M L} {p : Scales} (h : ClassScales P p) (K : ℕ) :
    PrefixScales P p K := by
  obtain ⟨σ,hn,he⟩ := h
  exact ⟨σ,hn,by rw [he]⟩

lemma PrefixScales.mono {P : Program C M L} {p : Scales} {k : ℕ}
    (h : PrefixScales P p K) (hk : k ≤ K) : PrefixScales P p k := by
  obtain ⟨σ,hn,he⟩ := h
  exact ⟨σ,hn,funext fun j => congrFun he (j.castLE hk)⟩

/-- One common exceptional set for the exact span identity, uniformly in free dead coordinates,
    with class-constant scales. -/
def Program.exact (dead : Set ℕ) (b : Coefficients L) (k : ℕ) : Prop :=
  ∃ r > (0 : ℝ), ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw p k N = 0 ∧
    PrefixScales P p (k+1) ∧ ∀ u ∉ N, ∀ v t, ‖t - (P.pop p k).θ‖ ≤ r →
      let w := P.embed p dead b k t u v
      P.gate k w t = ∑ a ∈ P.keep p k (cls P.mat P.tr k),
        b k t a * (if h : a ≤ k then P.gate a (GenX.restrRow h w) t else 0)

/-- H1-comp: polynomial envelope after parameter-dependent exact reconstruction. -/
def Program.compHyp (b : Coefficients L) {k : ℕ} (f : Row k × Row L → ℝ) : Prop :=
  Measurable f ∧ H1 (P.reducedLaw p k) (P.pop p k).θ
    (fun x => f (P.embed p ∅ b k x.2 x.1 0, x.2))

/-- DeadOsc: global polynomial growth in the free singular coordinates near the scalar centre. -/
def Program.osc (dead : Set ℕ) (b : Coefficients L) {k : ℕ} (f : Row k × Row L → ℝ) : Prop :=
  Measurable f ∧ H2b (P.reducedLaw p k) (P.surrogate p dead k) (P.pop p k).θ
    (fun x => f (P.embed p dead b k x.2 x.1.1 x.1.2, x.2))

/-- H2(b) with a global-in-row polynomial bound (the singular set is all zero pivots). -/
def Program.zeroOsc {k : ℕ} (f : Row k × Row L → ℝ) : Prop :=
  P.osc p Set.univ (fun j _ => P.coef p j) f

/-- Local growth and joint oscillation with the same specified row weight. -/
def WeightedHCont {k l : ℕ} (g : Row k → ℝ) (μ : Measure (Row k)) (θ : Row l)
    (f : Row k × Row l → ℝ) : Prop :=
  Measurable f ∧ ∃ r₀ > (0 : ℝ), ∃ A : ℝ, ∃ D,
    Envelope μ r₀ D ∧ (∀ r, 0 < r → r ≤ r₀ → ∀ u, D r u ≤ A * g u) ∧
    (∀ u t, ‖t - θ‖ ≤ r₀ → |f (u,t)| ≤ A * g u) ∧
    ∃ N : Set (Row k), MeasurableSet N ∧ μ N = 0 ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ v t, ‖v-u‖ ≤ r → ‖t-θ‖ ≤ r →
        |f (v,t) - f (u,θ)| ≤ D r u

/-- Joint oscillation of degree at most d. -/
abbrev HCont {k l : ℕ} (d : ℕ) (μ : Measure (Row k)) (θ : Row l) (f : Row k × Row l → ℝ) : Prop :=
  WeightedHCont (fun u => (1 + ‖u‖) ^ d) μ θ f

/-- Real-degree joint oscillation, without rounding the exponent in either bound. -/
abbrev RealHCont {k l : ℕ} (q : ℝ) (μ : Measure (Row k)) (θ : Row l) (f : Row k × Row l → ℝ) : Prop :=
  WeightedHCont (fun u => (1 + ‖u‖) ^ q) μ θ f

/-- The exact and dead branches share causality and exactness, with non-reuse only on the dead branch. -/
structure ExactCore (K : ℕ) (dead : Set ℕ) (b : Coefficients L) : Prop where
  scalar : P.scalarRegular p K
  causal : P.toProgram.Causal b K
  borel : ∀ k < K, ∀ a, Measurable fun t => b k t a
  zeros : ∀ k ∈ dead, k < K ∧ P.pivot p k = 0
  noReuse : ∀ k ∈ dead, ∀ j < K, k < j → P.mat k ≠ P.mat j
  exact : ∀ k < K, P.pivot p k = 0 → k ∉ dead → P.exact p dead b k

/-- The exact-composed feedback hypotheses, including the terminal test. -/
def ExactHyp (K : ℕ) (c : C) (f : Row K × Row L → ℝ) : Prop :=
  ∃ b, ExactCore P p K ∅ b ∧ P.integrands (fun _ => P.compHyp p b) K ∧
    P.compHyp p b (P.classTest c f)

/-- The hybrid hypotheses, with radius restriction encoded by common local neighborhoods. -/
def HybridHyp (K : ℕ) (c : C) (f : Row K × Row L → ℝ) : Prop :=
  ∃ dead b, ExactCore P p K dead b ∧ P.integrands (fun _ => P.osc p dead b) K ∧
    P.osc p dead b (P.classTest c f)

/-- Event-restricted feedback hypotheses. -/
def RestrictedHyp (K : ℕ) : Prop :=
  P.scalarRegular p K ∧ P.integrands (fun _ => P.zeroOsc p) K

/-- Rank-free feedback gates are linear-growth, and moments and tests are quadratic-growth. -/
def RankFreeHyp (K : ℕ) (c : C) (f : Row K × Row L → ℝ) : Prop :=
  P.scalarRegular p K ∧
    (∀ k < K, HCont 1 (P.pop p k).law (P.pop p k).θ (fun x => P.gate k x.1 x.2)) ∧
    (∀ j, match P.scalar j with
      | .map _ => True
      | .moment ψ => HCont 2 (P.pop p (P.time j)).law (P.pop p (P.time j)).θ
          (P.classTest (P.momentClass j) (momentTest j ψ))) ∧
    HCont 2 (P.pop p K).law (P.pop p K).θ (P.classTest c f)

/-- Constant coefficients and full-row H1 at all required program instructions. -/
def ConstantHyp (K : ℕ) : Prop :=
  PrefixScales P p K ∧ P.scalarRegular p K ∧ P.integrands (fun k => H1 (P.pop p k).law (P.pop p k).θ) K ∧
    ∀ k < K, P.pivot p k = 0 → ∃ r > (0 : ℝ), ∃ N : Set (Row k), MeasurableSet N ∧
      (P.pop p k).law N = 0 ∧ ∀ u ∉ N, ∀ t, ‖t - (P.pop p k).θ‖ ≤ r →
        P.gate k u t = ∑ a ∈ P.keep p k (cls P.mat P.tr k),
          P.coef p k a * (if h : a ≤ k then P.gate a (GenX.restrRow h u) t else 0)

/-- Joint growth is the existing polynomial predicate on the concatenated row and scalar block. -/
def GlobalPoly {k l : ℕ} (f : Row k × Row l → ℝ) : Prop :=
  PolyBounded (fun x : Row (k+l) =>
    f (fun i => x (Fin.castAdd l i), fun j => x (Fin.natAdd k j)))

/-- Global polynomial bounds, including those on the scalar maps. -/
def Program.globalPoly (K : ℕ) : Prop :=
  P.integrands (fun _ => GlobalPoly) K ∧ ∀ j, match P.scalar j with
    | .map Φ => PolyBounded Φ
    | .moment _ => True

variable [Fintype C] [Nonempty C]

/-- Balanced profiles as a subset of positive profiles. -/
def widthBox (R : ℝ) : Set (PosProfile C) := {n | ∀ c, (n.1 c : ℝ) ≤ R * minDim n.1}

/-- The compact normalized ratio box. -/
def ratioBox (R : ℝ) : Set (C → ℝ) :=
  {ρ | (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ ∃ c, ρ c = 1}

/-- Fixed-centre tails in a neighborhood of one normalized ratio. -/
abbrev LocalTails (ρ : C → ℝ) (c : C) (f : Row K × Row L → ℝ) (R : ∀ n : PosProfile C, Set (Draw M n)) :=
  P.Tails (ratioFilter C (normalise ρ)) .source K c f (fun _ => P.balanced ρ) R

/-- Moving-centre tails on the balanced box. -/
abbrev BoxTails (R : ℝ) (c : C) (f : Row K × Row L → ℝ) (A : ∀ n : PosProfile C, Set (Draw M n)) :=
  P.Tails (Filter.principal (widthBox R)) .source K c f (fun n => P.balanced (minimumRatios n.1)) A

/-- Continuity of terminal scalars and class expectations on a population parameter set. -/
def CentersContinuous {α : Type*} [TopologicalSpace α] (G : Set α) (p : α → Scales)
    (c : C) (f : Row K × Row L → ℝ) : Prop :=
  ContinuousOn (fun r => (P.pop (p r) K).θ) G ∧ ContinuousOn (fun r => P.realLimit (p r) c f) G

end TensorEngine.BorelFeedback.VarDim
