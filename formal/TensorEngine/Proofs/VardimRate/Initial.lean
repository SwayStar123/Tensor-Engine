import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Proofs.VardimRate.Summability

open MeasureTheory Filter
open scoped Matrix ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Gaussian input coordinates grouped by dimension class, with a possibly singular factor per class. -/
structure GaussianInputs (C : Type) where
  d : ℕ
  cls : Fin d → C
  mean : Fin d → ℝ
  loading : Matrix (Fin d) (Fin d) ℝ

namespace GaussianInputs

variable {C : Type} [DecidableEq C] (I : GaussianInputs C)

def classMean (c : C) (j : Fin I.d) : ℝ := if I.cls j = c then I.mean j else 0

def classLoading (c : C) : Matrix (Fin I.d) (Fin I.d) ℝ := Matrix.of fun j b =>
  if I.cls j = c ∧ I.cls b = c then I.loading j b else 0

abbrev Rows (n : C → ℕ) := (c : C) → Fin (n c) → Fin I.d → ℝ

/-- Apply the class-specific affine map to the initial slots and copy the supplied history suffix. -/
def decode (c : C) {a : ℕ} (u : Fin a → ℝ) (k : ℕ) : Fin (I.d + k) → ℝ :=
  IV.encRow (I.classMean c) (I.classLoading c) u k

variable (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)

/-- Prepend one fresh square matrix on the constant input one for each Gaussian seed. -/
def encoded : Spec C where
  M := S.M + I.d
  source := Fin.addCases S.source I.cls
  target := Fin.addCases S.target I.cls
  mat := IV.encMat S.mat I.d
  tr := IV.encTr S.tr I.d
  σ := IV.encSig S.σ I.d
  φ a _ u := if I.d ≤ a then φ (a - I.d) (I.decode (S.inputClass (a - I.d)) u (a - I.d)) else 1
  ψ := fun _ _ _ => 0
  momentClass := fun a => if h : a < I.d then I.cls ⟨a, h⟩ else S.momentClass (a - I.d)

abbrev SeedVectors (n : C → ℕ) := (j : Fin I.d) → Fin (n (I.cls j)) → ℝ

/-- Read the fresh matrix-on-ones outputs and the original matrix blocks jointly. -/
def seedSplit (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ) : I.SeedVectors n × (WIdx S n → ℝ) :=
  (fun j i => execute (I.encoded S φ) n W I.d j i,
   fun a => W ⟨Fin.castAdd I.d a.1,
     Fin.cast (by simp only [encoded, Fin.addCases_left]) a.2.1,
     Fin.cast (by simp only [encoded, Fin.addCases_left]) a.2.2⟩)

def split (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ) : I.Rows n × (WIdx S n → ℝ) :=
  let q := I.seedSplit S φ n W
  (fun c i j => I.decode c (fun l : Fin I.d => eg (q.1 l) i) 0 (Fin.castAdd 0 j), q.2)

variable [Fintype C]

/-- The native product law on initial rows and rectangular program matrices. -/
def inputLaw (n : C → ℕ) : Measure (I.Rows n × (WIdx S n → ℝ)) :=
  (Measure.pi fun c : C => Measure.pi fun _ : Fin (n c) =>
    (stdPi I.d).map (fun ξ => I.classMean c + I.classLoading c *ᵥ ξ)).prod (law S n)

/-- R2 uses independent unit Gaussian seed vectors even at width one. -/
theorem seedSplit_law (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law (I.encoded S φ) n).map (I.seedSplit S φ n) =
      (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))).prod (law S n) := by
  sorry

/-- R2, the VarDim analogue of the joint finite-width law in netsor_initial_vectors. -/
theorem split_law (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law (I.encoded S φ) n).map (I.split S φ n) = I.inputLaw S n := by
  sorry

/-- Forward MatMul with explicit initial rows, using the same matrix at every reuse. -/
def executeWithInputs (n : C → ℕ) (V : I.Rows n) (W : WIdx S n → ℝ) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let G := executeWithInputs n V W k
    let c := S.source (S.mat k)
    Fin.snoc G (eg (Ops.linear (factor S n (S.mat k)) (matrix S W (S.mat k)) fun i =>
      S.σ k * φ k (Fin.append (V c i) (history S c G i))))

def inputAverage (n : C → ℕ) {T : ℕ} (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ)
    (q : I.Rows n × (WIdx S n → ℝ)) : ℝ :=
  (∑ i : Fin (n c), ψ (Fin.append (q.1 c i) (history S c (I.executeWithInputs S φ n q.1 q.2 T) i))) / n c

def encodedTest {T : ℕ} (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) (u : Fin (I.d + T) → ℝ) : ℝ :=
  ψ (I.decode c u T)

/-- R2, decoding commutes with every subsequent matrix use, including class changes and reuse. -/
theorem decode_execution {T : ℕ} (hf : S.Forward T) (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ)
    (c : C) (i : Fin (n c)) :
    let q := I.split S φ n W
    let A := I.encoded S φ
    I.decode c (history A c (execute A n W (I.d + T)) i) T =
      Fin.append (q.1 c i) (history S c (I.executeWithInputs S φ n q.1 q.2 T) i) := by
  sorry

/-- The affine decoder preserves the PL gate and test assumptions on the finite tape. -/
theorem encoded_regular {T : ℕ} (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    (I.encoded S φ).Forward (I.d + T) ∧ (∃ L p, PLProgram (I.encoded S φ) (I.d + T) L p) ∧
      ∃ L p, Limits.PseudoLipschitz (I.encodedTest c ψ) L p := by
  sorry

/-- Equality of the native and encoded deviation probabilities at each positive profile. -/
theorem input_deviation_eq {T : ℕ} (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : C → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} =
      law (I.encoded S φ) n {W | ε ≤ |empiricalAverage (I.encoded S φ) n
        (execute (I.encoded S φ) n W (I.d + T)) c (I.encodedTest c ψ) - a|} := by
  sorry

variable [Nonempty C] {T : ℕ} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)

include hf hφ hψ in
/-- P72 Theorem 1(2) with Gaussian initial rows and tests including the inputs (R2, TP1 [L:3771]). -/
theorem forward_rate (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} := by
  obtain ⟨hf', ⟨_, _, P⟩, _, _, hψ'⟩ := I.encoded_regular S φ hf hφ c ψ hψ
  obtain ⟨K, hK⟩ := vardim_forward_rate _ P hf' c _ hψ' ε hε s
  refine ⟨K, fun n hn => ?_⟩
  let a : ℝ := (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)
  -- Evaluate the profile predicate at n and transfer its probability to the encoded law.
  calc
    I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} =
        _ := I.input_deviation_eq S φ (T := T) hf hφ c ψ hψ n hn ε a
    _ ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := hK n hn

include hf hφ hψ in
/-- P72 Theorem 1(3) on every coupling of the native Gaussian inputs and weights (R2, TP1 [L:3811]). -/
theorem as_of_summable (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (q : ∀ m, Ω → I.Rows (n m) × (WIdx S (n m) → ℝ))
    (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, μ.map (q m) = I.inputLaw S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => I.inputAverage S φ (n m) c ψ (q m ω)) atTop
      (𝓝 ((I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ))) := by
  exact ProgramsAS.ae_tendsto_of_summable (X := fun m => I.inputAverage S φ (n m) c ψ)
    (fun ε hε => (I.forward_rate S φ hf hφ c ψ hψ ε hε s).tsum_ne_top n hn hs) μ q hq hlaw

#print axioms forward_rate
#print axioms as_of_summable

end GaussianInputs
end TensorEngine.VardimReal
