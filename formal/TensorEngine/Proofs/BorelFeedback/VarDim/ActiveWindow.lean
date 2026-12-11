import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses
import TensorEngine.Proofs.BorelFeedback.Stage

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

/-- The padded input's normalizing variance multiplier in one active window. -/
def gramScale (n : PosProfile C) (k : ℕ) : ℝ :=
  (n.1 (P.inputClass k) : ℝ) / (n.1 (P.normalizer v k) * p.σ k ^ 2)

/-- The cross multiplier uses the normalizer and population scale of an actual opposite use. -/
def crossWeight (n : PosProfile C) (k j : ℕ) : ℝ :=
  (n.1 (P.inputClass k) : ℝ) /
    (√(n.1 (P.normalizer v k) : ℝ) * √(n.1 (P.normalizer v j) : ℝ) * p.σ k * p.σ j)

/-- The active-window induction needs no comparison between the outer width and any window. -/
structure ActiveLimits (K : ℕ) : Prop where
  positive : ∀ k < K, 0 < p.σ k
  sameScale : ∀ j < K, ∀ k < K, cls P.mat P.tr j = cls P.mat P.tr k → p.σ j = p.σ k
  gram : ∀ k < K, Tendsto (fun n => gramScale P v p n k) F (𝓝 1)
  cross : ∀ k < K, ∀ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k →
    Tendsto (fun n => crossWeight P v p n k j) F (𝓝 (p.γ k))

/-- Population assumptions for the shared restricted or exact/dead policy. -/
def Valid (q : StagePolicy L) (K : ℕ) : Prop :=
  match q with
  | .restricted => RestrictedHyp P p K
  | .hybrid dead b => ExactCore P p K dead b ∧ P.integrands (fun _ => P.osc p dead b) K

/-- The terminal observable condition for the chosen induction policy. -/
def Admitted (q : StagePolicy L) {k : ℕ} (f : Row k × Row L → ℝ) : Prop :=
  match q with
  | .restricted => P.zeroOsc p f
  | .hybrid dead b => P.osc p dead b f

/-- The resampled prefix, with the same input map as the matrix-space execution. -/
def Program.resampled (n : PosProfile C) {k : ℕ} (E : Fin (Width n) → Row k) :=
  GenX.resGen P.mat P.tr (P.paddedWith v n (fun _ => none)) k E

/-- The restriction used in the resampling space. -/
def rankRows (n : PosProfile C) {k : ℕ} (G : Fin (Width n) → Row k) : Prop :=
  ∀ j < k, P.pivot p j = 0 → ∃ b : ℕ → ℝ,
    GenX.xin (P.paddedWith v n (fun _ => none)) G j =
      ∑ a ∈ P.keep p j (cls P.mat P.tr j), b a • GenX.xin (P.paddedWith v n (fun _ => none)) G a

/-- The resampled prefix event to which all tails are restricted. -/
def restrict (q : StagePolicy L) (n : PosProfile C) (k : ℕ) : Set (Fin (Width n) → Row k) :=
  match q with
  | .restricted => {E | rankRows P v p n (P.resampled v n E)}
  | .hybrid _ _ => Set.univ

/-- The same policy restriction in matrix space. -/
def restrictDraw (q : StagePolicy L) (k : ℕ) (n : PosProfile C) : Set (Draw M n) :=
  match q with
  | .restricted => P.rankEvent p v n k
  | .hybrid _ _ => Set.univ

/-- The class-wise retained coordinate set. -/
def classPos (k : ℕ) (c : C) : Finset (Fin k) := (P.pos p k).filter fun j => P.outputClass j = c

/-- The class-wise marginal in retained coordinates. -/
def classPosLaw (k : ℕ) (c : C) := (P.pop p k).law.map (pick (classPos P p k c))

/-- Every-order tails over the resampling space. -/
def resRate {k : ℕ} (A : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)) : Prop :=
  Rate F (fun n => Limits.weightLaw (Width n) k (A n))

/-- Good prefix support and Borel window-wise null-set avoidance. -/
structure WindowSupport (q : StagePolicy L) (k : ℕ) where
  good : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)
  measurable : ∀ n, MeasurableSet (good n)
  subset : ∀ n, good n ⊆ restrict P v p q n k
  rare : resRate (C := C) F (fun n => restrict P v p q n k \ good n)
  ac : ∀ n c, RestrictedAC (Limits.weightLaw (Width n) k) (classPosLaw P p k c) (good n)
    (fun i : {i : Fin (Width n) // i.val < n.1 c} => fun E =>
      pick (classPos P p k c) (P.resampled v n E i.val))

/-- A restricted reconstruction uses a Borel linear map converging on the rank event. -/
def RestrictedReconstruction {k : ℕ} (S : WindowSupport P v p F .restricted k) : Prop :=
  ∃ A : ∀ n : PosProfile C, (Fin (Width n) → Row (k - 1)) →
      (Row (Fintype.card ↑(P.pos p k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt p Set.univ k))),
    (∀ n, Measurable (A n)) ∧
    (∀ n E, E ∈ S.good n → ∀ i,
      let u := pick (P.pos p k) (P.resampled v n E i)
      P.resampled v n E i = P.embed p Set.univ (fun _ _ _ => 0) k 0 u (A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) u)) ∧
    ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p .restricted n k ∩
      {E | ε ≤ ‖A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) - P.surrogate p Set.univ k‖}

/-- A hybrid reconstruction is exact off the marked dead coordinates, whose empirical errors vanish. -/
def HybridReconstruction {k : ℕ} {dead : Set ℕ} {b : Coefficients L}
    (S : WindowSupport P v p F (.hybrid dead b) k) : Prop :=
  (∀ n E, E ∈ S.good n →
    let G := P.resampled v n E
    let t := P.scalars n G
    let X : GenX.InMap := P.paddedWith v n (fun _ => none)
    (∀ i, G i = P.embed p dead b k t (pick (P.pos p k) (G i)) (pick (P.deadAt p dead k) (G i))) ∧
    ∀ j < k, P.pivot p j = 0 → j ∉ dead →
      GenX.xin X G j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), b j t a • GenX.xin X G a) ∧
  ∀ c : C, ∀ q : ℕ, 0 < q → ∀ ε > (0 : ℝ), resRate F fun n =>
    {E | ε ≤ winAvg (n.1 c) fun i =>
      let u := P.resampled v n E i
      let v₀ := P.surrogate p dead k (pick (P.pos p k) u)
      (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
        |u j - picked (P.deadAt p dead k) v₀ j| ^ (2*q) else 0)}

/-- The same stage assertion for all three analytic branches. -/
def Reconstruction (q : StagePolicy L) {k : ℕ} :
    WindowSupport P v p F q k → Prop :=
  match q with
  | .restricted => RestrictedReconstruction P v p F
  | .hybrid _ _ => HybridReconstruction P v p F

/-- Parameter-free test induction on the retained rows. -/
def ReducedRatesFor (T : (j : ℕ) → (Row j → ℝ) → Prop) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ c : C, ∀ g : Row (Fintype.card ↑(classPos P p k c)) → ℝ, Measurable g → T _ g →
    ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n k ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i => g (pick (classPos P p k c) (P.resampled v n E i))) -
        ∫ u, g u ∂classPosLaw P p k c|}

/-- Polynomial tests instantiate the shared reduced-row interface. -/
abbrev ReducedRates := ReducedRatesFor P v p F (fun _ => PolyBounded)

/-- Scalar induction at the end of a prefix's scalar block. -/
def ScalarRates (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n k ∩
    {E | ε ≤ ‖P.scalars n (P.resampled v n E) - (P.pop p k).θ‖}

/-- Active-window version of the square feedback invariant. -/
def InvariantFor (T : (j : ℕ) → (Row j → ℝ) → Prop) (q : StagePolicy L) (k : ℕ) : Prop :=
  (∃ S : WindowSupport P v p F q k, Reconstruction P v p F q S) ∧
    ReducedRatesFor P v p F T q k ∧ ScalarRates P v p F q k

/-- The original hybrid and rank-restricted modes use polynomial test growth. -/
abbrev Invariant := InvariantFor P v p F (fun _ => PolyBounded)

end TensorEngine.BorelFeedback.VarDim
