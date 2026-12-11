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

/-- Index the empirical side independently of the frozen program and population. -/
structure WindowFamily (C : Type) (L : ℕ) [Fintype C] [Nonempty C] where
  Index : Type
  profile : Index → PosProfile C
  seed : Index → Fin L → Option ℝ
  rate : (Index → ℝ≥0∞) → Prop

/-- Events in either rate calculus may be dominated and combined without changing the order. -/
structure WindowRateAlgebra (D : WindowFamily C L) : Prop where
  mono : ∀ {a b : D.Index → ℝ≥0∞}, (∀ z, a z ≤ b z) → D.rate b → D.rate a
  add : ∀ {a b : D.Index → ℝ≥0∞}, D.rate a → D.rate b → D.rate (fun z => a z + b z)
  zero : D.rate (fun _ => 0)

/-- Fixed-program execution is the family with no injected seeds. -/
def WindowFamily.fixed : WindowFamily C L :=
  ⟨PosProfile C, id, fun _ _ => none, Rate F⟩

/-- The same constant works for every seed in the compact set within the tolerance radius. -/
def UniformSeedRate (F : Filter (PosProfile C)) (B : Set (Row L)) (x₀ : Row L)
    (b : PosProfile C × Row L → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ r > (0 : ℝ), ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ ∀ᶠ n in F,
    ∀ x ∈ B, ‖x - x₀‖ ≤ r → b (n,x) ≤ A / (minDim n.1 : ℝ≥0∞) ^ s

/-- The varying seed runs the same instruction stream; the population always uses the reference program. -/
def WindowFamily.seeded (F : Filter (PosProfile C)) (J : Finset (Fin L))
    (B : Set (Row L)) (x₀ : Row L) : WindowFamily C L :=
  ⟨PosProfile C × Row L, Prod.fst, fun z j => if j ∈ J then some (z.2 j) else none,
    UniformSeedRate F B x₀⟩

/-- Seeded slots override only designated stage-zero constants of the reference program. -/
def InitialSeedSlots (J : Finset (Fin L)) (x₀ : Row L) : Prop :=
  ∀ j ∈ J, P.time j = 0 ∧ P.scalar j = .map (fun _ => x₀ j)

/-- Programs in the empirical family can override initial slots, never newly computed scalars. -/
def OnlyInitialSeeds (D : WindowFamily C L) : Prop :=
  ∀ z : D.Index, ∀ j : Fin L, (D.seed z j).isSome → P.time j = 0

variable {P v p F}
variable (D : WindowFamily C L)

/-- The only empirical change in a family is which active profile and seed is used. -/
def familyResampled (z : D.Index) {k : ℕ} (E : Fin (Width (D.profile z)) → Row k) :=
  GenX.resGen P.mat P.tr (P.paddedWith v (D.profile z) (D.seed z)) k E

def familyRun (z : D.Index) (k : ℕ) :=
  GenX.gvarsT P.mat P.tr (P.paddedWith v (D.profile z) (D.seed z)) (Width (D.profile z)) k

def familyRankRows (z : D.Index) {k : ℕ} (G : Fin (Width (D.profile z)) → Row k) : Prop :=
  ∀ j < k, P.pivot p j = 0 → ∃ b : ℕ → ℝ,
    GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) G j =
      ∑ a ∈ P.keep p j (cls P.mat P.tr j), b a • GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) G a

def familyRestrict (q : StagePolicy L) (z : D.Index) (k : ℕ) : Set (Fin (Width (D.profile z)) → Row k) :=
  match q with
  | .restricted => {E | familyRankRows (P := P) (p := p) (v := v) D z (familyResampled (P := P) (v := v) D z E)}
  | .hybrid _ _ => Set.univ

def familyResRate {k : ℕ} (A : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)) : Prop :=
  D.rate fun z => Limits.weightLaw (Width (D.profile z)) k (A z)

variable (P v p)

/-- Good prefix support and class-wise Borel null-set avoidance for one empirical family. -/
structure WindowSupportFor (q : StagePolicy L) (k : ℕ) where
  good : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)
  measurable : ∀ z, MeasurableSet (good z)
  subset : ∀ z, good z ⊆ familyRestrict (P := P) (v := v) (p := p) D q z k
  rare : familyResRate D (fun z => familyRestrict (P := P) (v := v) (p := p) D q z k \ good z)
  ac : ∀ z c, RestrictedAC (Limits.weightLaw (Width (D.profile z)) k) (classPosLaw P p k c) (good z)
    (fun i : {i : Fin (Width (D.profile z)) // i.val < (D.profile z).1 c} => fun E =>
      pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E i.val))

/-- A retained-to-singular map acts independently on each pair of class blocks. -/
def BlockDiagonal {k : ℕ} (J D : Finset (Fin k))
    (A : Row (Fintype.card ↑J) →L[ℝ] Row (Fintype.card ↑D)) : Prop :=
  ∀ c (u u' : Row (Fintype.card ↑J)),
    (∀ j : ↑J, P.outputClass j.val = c →
      u (Fintype.equivFin ↑J j) = u' (Fintype.equivFin ↑J j)) →
    ∀ i : ↑D, P.outputClass i.val = c →
      A u (Fintype.equivFin ↑D i) = A u' (Fintype.equivFin ↑D i)

/-- The restricted map is class-diagonal, Borel, and close to the frozen reference. -/
def RestrictedReconstructionFor {k : ℕ} (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) .restricted k) : Prop :=
  ∃ A : ∀ z : D.Index, (Fin (Width (D.profile z)) → Row (k - 1)) →
      (Row (Fintype.card ↑(P.pos p k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt p Set.univ k))),
    (∀ z, Measurable (A z)) ∧
    (∀ z input, BlockDiagonal P (P.pos p k) (P.deadAt p Set.univ k) (A z input)) ∧
    (∀ z E, E ∈ S.good z → ∀ i,
      let G := familyResampled (P := P) (v := v) D z E
      let u := pick (P.pos p k) (G i)
      G i = P.embed p Set.univ (fun _ _ _ => 0) k 0 u (A z (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) u)) ∧
    ∀ ε > (0 : ℝ), familyResRate D (fun z => familyRestrict (P := P) (v := v) (p := p) D .restricted z k ∩
      {E | ε ≤ ‖A z (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) - P.surrogate p Set.univ k‖})

/-- Exact reconstruction, with residual moments on only the designated dead coordinates. -/
def HybridReconstructionFor {k : ℕ} {dead : Set ℕ} {b : Coefficients L}
    (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) (.hybrid dead b) k) : Prop :=
  (∀ z E, E ∈ S.good z →
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
    (∀ i, G i = P.embed p dead b k t (pick (P.pos p k) (G i)) (pick (P.deadAt p dead k) (G i))) ∧
    ∀ j < k, P.pivot p j = 0 → j ∉ dead →
      GenX.xin X G j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), b j t a • GenX.xin X G a) ∧
  ∀ c : C, ∀ q : ℕ, 0 < q → ∀ ε > (0 : ℝ), familyResRate D (fun z =>
    {E | ε ≤ winAvg ((D.profile z).1 c) fun i =>
      let u := familyResampled (P := P) (v := v) D z E i
      let v₀ := P.surrogate p dead k (pick (P.pos p k) u)
      (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
        |u j - picked (P.deadAt p dead k) v₀ j| ^ (2*q) else 0)})

/-- Both policies share the same empirical-family abstraction. -/
def ReconstructionFor (q : StagePolicy L) {k : ℕ} : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k → Prop :=
  match q with
  | .restricted => RestrictedReconstructionFor (D := D) (P := P) (v := v) (p := p)
  | .hybrid _ _ => HybridReconstructionFor (D := D) (P := P) (v := v) (p := p)

def FamilyReducedRates (T : (j : ℕ) → (Row j → ℝ) → Prop) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ c : C, ∀ g : Row (Fintype.card ↑(classPos P p k c)) → ℝ, Measurable g → T _ g →
    ∀ ε > (0 : ℝ), familyResRate D (fun z => familyRestrict (P := P) (v := v) (p := p) D q z k ∩
      {E | ε ≤ |winAvg ((D.profile z).1 c) (fun i =>
          g (pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E i))) -
        ∫ u, g u ∂classPosLaw P p k c|})

def FamilyScalarRates (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ ε > (0 : ℝ), familyResRate D (fun z => familyRestrict (P := P) (v := v) (p := p) D q z k ∩
    {E | ε ≤ ‖P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E) -
      (P.pop p k).θ‖})

/-- The sole prefix invariant: empirical rows may vary; population, null laws and tolerance centers do not. -/
def FamilyInvariant (T : (j : ℕ) → (Row j → ℝ) → Prop) (q : StagePolicy L) (k : ℕ) : Prop :=
  (∃ S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k, ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S) ∧
    FamilyReducedRates (D := D) (P := P) (v := v) (p := p) T q k ∧ FamilyScalarRates (D := D) (P := P) (v := v) (p := p) q k

/-- The original fixed-program interfaces are the constant-family instance. -/
abbrev WindowSupport (F : Filter (PosProfile C)) := WindowSupportFor (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p)
abbrev RestrictedReconstruction (F : Filter (PosProfile C)) {k : ℕ} (S : WindowSupport P v p F .restricted k) :=
  RestrictedReconstructionFor (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p) S
abbrev HybridReconstruction (F : Filter (PosProfile C)) {k : ℕ} {dead : Set ℕ} {b : Coefficients L}
    (S : WindowSupport P v p F (.hybrid dead b) k) :=
  HybridReconstructionFor (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p) S
abbrev Reconstruction (F : Filter (PosProfile C)) :=
  ReconstructionFor (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p)
abbrev ReducedRatesFor (F : Filter (PosProfile C)) := FamilyReducedRates (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p)
abbrev ReducedRates (F : Filter (PosProfile C)) := ReducedRatesFor P v p F (fun _ => PolyBounded)
abbrev ScalarRates (F : Filter (PosProfile C)) := FamilyScalarRates (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p)
abbrev InvariantFor (F : Filter (PosProfile C)) := FamilyInvariant (D := WindowFamily.fixed (L := L) F) (P := P) (v := v) (p := p)
abbrev Invariant (F : Filter (PosProfile C)) := InvariantFor P v p F (fun _ => PolyBounded)

end TensorEngine.BorelFeedback.VarDim
