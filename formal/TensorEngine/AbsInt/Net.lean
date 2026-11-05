/- The concretisation: a tensor at ray parameter N as a function of a random draw, and what it means for it to lie
   within a certificate (`Conc`: given the certificate's stated assumptions, its mean square is integrable and its
   expectation `Holds`; `Facts`: its law fact and its sources hold). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.HasLaw
import Mathlib.Probability.Independence.Basic
import TensorEngine.AbsInt.Cert

namespace TensorEngine.AbsInt

open Rules MeasureTheory ProbabilityTheory

/-- A network's tensors: tensor `i` at ray parameter `N` has `dim i N` entries, entry `j` of the draw `ω` being
    `val i N ω j` (entries at or past `dim` are ignored). -/
structure Net (Ω : Type*) where
  dim : ℕ → ℝ → ℕ
  val : ℕ → ℝ → Ω → ℕ → ℝ

/-- An op's input tensors: their sizes and entries, in order. -/
structure Inputs (Ω : Type*) where
  dims : List (ℝ → ℕ)
  vals : List (ℝ → Ω → ℕ → ℝ)

/-- The mean square of the first `d` entries. -/
noncomputable def ms (d : ℕ) (v : ℕ → ℝ) : ℝ := (∑ j ∈ Finset.range d, v j ^ 2) / d

variable {Ω : Type*}

/-- Tensor `out` is the executed op `exec` (its weights drawn from `ω`) of tensors `inputs`. -/
def Net.Computes (X : Net Ω) (out : ℕ) (inputs : List ℕ) (exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ N ω, X.val out N ω = exec N ω (inputs.map fun j => X.val j N ω)

/-- The mean square is nonnegative. -/
theorem ms_nonneg (d : ℕ) (x : ℕ → ℝ) : 0 ≤ ms d x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- The pointwise Minkowski step: `s t (x+y)² − (s−t)(t x² − s y²) = (t x + s y)²`. -/
theorem ms_add_ge (d : ℕ) (x y : ℕ → ℝ) (s t : ℝ) :
    (s - t) * (t * ms d x - s * ms d y) ≤ s * t * ms d (fun j => x j + y j) := by
  have key : (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) ≤
      s * t * ∑ j ∈ Finset.range d, (x j + y j) ^ 2 := by
    rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (t * x j + s * y j)]
  unfold ms
  calc (s - t) * (t * ((∑ j ∈ Finset.range d, x j ^ 2) / d) - s * ((∑ j ∈ Finset.range d, y j ^ 2) / d))
      = (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) / d := by ring
    _ ≤ s * t * (∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d := div_le_div_of_nonneg_right key (Nat.cast_nonneg _)
    _ = s * t * ((∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d) := by ring

/-- The mean square of a constant. -/
theorem ms_const {d : ℕ} (hd : d ≠ 0) (c : ℝ) : ms d (fun _ => c) = c ^ 2 := by
  simp [ms, Finset.sum_const, hd]

/-- The tensors `js` of `X`, as an op's inputs. -/
def Net.inputs (X : Net Ω) (js : List ℕ) : Inputs Ω := ⟨js.map X.dim, js.map X.val⟩

variable [MeasurableSpace Ω]

/-- The mean square of a.e.-strongly measurable entries is a.e.-strongly measurable. -/
theorem aesm_ms {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (h : ∀ j, AEStronglyMeasurable (fun ω => v ω j) μ) :
    AEStronglyMeasurable (fun ω => ms d (v ω)) μ := by
  unfold ms
  have h2 : ∀ j, AEStronglyMeasurable (fun ω => v ω j ^ 2) μ := fun j => (h j).pow 2
  simp_rw [div_eq_mul_inv]
  exact (Finset.aestronglyMeasurable_fun_sum _ fun j _ => h2 j).mul_const _

/-- The expected mean square of a tensor of size `d` with entries `v`. -/
noncomputable def ems (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (N : ℝ) : ℝ := ∫ ω, ms (d N) (v N ω) ∂μ

/-- The expected mean square is nonnegative. -/
theorem ems_nonneg (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (N : ℝ) : 0 ≤ ems μ d v N :=
  integral_nonneg fun _ => ms_nonneg _ _

variable (A : Finset String) (r : String → ℝ) (asm : String → Prop)

/-- The tensor lies within `c`: if `c`'s stated assumptions hold (`asm` interprets them), its mean square is
    integrable at every `N ≥ 1` and its expectation `Holds` `c`. -/
def Conc (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (c : Cert) : Prop :=
  (∀ s ∈ c.stated, asm s) → (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (v N ω)) μ) ∧ Holds A r (ems μ d v) c

/-- The centred Gaussian scale mixture with mixing law `ρ` on the variance. -/
noncomputable def gaussMix (ρ : Measure NNReal) : Measure ℝ := ρ.bind fun v => gaussianReal 0 v

theorem measurable_gaussianReal_var : Measurable fun v : NNReal => gaussianReal 0 v :=
  measurable_gaussianReal.comp measurable_prodMk_left

/-- The law facts of a tensor of size `d`, entries `v`, at scale exponent value `e` beyond `N0` (`Law`). -/
def LawHolds (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (e N0 : ℝ) (L : Law) : Prop :=
  (∀ Q, L.q4 = some Q → ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Integrable (fun ω => ms (d N) (v N ω) ^ 2) μ ∧
      ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ ≤ Q * N ^ (4 * e)) ∧
  (∀ T, L.gmix = some T → ∀ N : ℝ, 1 ≤ N → N0 ≤ N → ∃ ρ : ℕ → Measure NNReal, ∀ i < d N,
      HasLaw (fun ω => v N ω i) (gaussMix (ρ i)) μ ∧ ∫⁻ t, ENNReal.ofReal t ∂ρ i ≠ ⊤ ∧
      ∫⁻ t, ENNReal.ofReal ((t : ℝ) ^ 2) ∂ρ i ≤ ENNReal.ofReal (T * N ^ (2 * e)) * ∫⁻ t, ENNReal.ofReal t ∂ρ i)

/-- UNKNOWN law facts hold. -/
theorem lawHolds_unknown (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (e N0 : ℝ) : LawHolds μ d v e N0 {} := by
  constructor <;> intro _ h <;> simp at h

/-- The tensor is a function of the sources `D` (`S l N`: the σ-algebra of source `l`'s draw at `N`): its first
    `d N` entries are measurable for their join. -/
def DepsHold (S : String → ℝ → MeasurableSpace Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) : Option (List String) → Prop
  | none => True
  | some D => ∀ N : ℝ, 1 ≤ N → Measurable[⨆ l ∈ D, S l N] (fun ω (j : Fin (d N)) => v N ω j)

/-- A function of the sources `D` is a function of any sources containing them. -/
theorem measurable_deps_mono {S : String → ℝ → MeasurableSpace Ω} {D D' : List String} (h : ∀ l ∈ D, l ∈ D')
    {N : ℝ} {β : Type*} [MeasurableSpace β] {f : Ω → β} (hf : Measurable[⨆ l ∈ D, S l N] f) :
    Measurable[⨆ l ∈ D', S l N] f :=
  hf.mono (iSup₂_mono' fun l hl => ⟨l, h l hl, le_rfl⟩) le_rfl

/-- The sources are sub-σ-algebras, the joins of disjoint sets of them independent (`Sources.of_iIndep`). -/
def Sources (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) : Prop :=
  ∀ N : ℝ, (∀ l, S l N ≤ ‹MeasurableSpace Ω›) ∧
    ∀ D D' : Set String, Disjoint D D' → Indep (⨆ l ∈ D, S l N) (⨆ l ∈ D', S l N) μ

/-- Mutually independent sources are `Sources`. -/
theorem Sources.of_iIndep {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω}
    (hle : ∀ l N, S l N ≤ ‹MeasurableSpace Ω›) (h : ∀ N, iIndep (S · N) μ) : Sources S μ := fun N =>
  ⟨fun l => hle l N, fun _ _ hD => indep_iSup_of_disjoint (fun l => hle l N) (h N) hD⟩

/-- A source is independent of the join of any set of others. -/
theorem Sources.indep_one {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (h : Sources S μ) (N : ℝ)
    {p : String} {D : Set String} (hp : p ∉ D) : Indep (S p N) (⨆ l ∈ D, S l N) μ := by
  simpa using (h N).2 {p} D (Set.disjoint_singleton_left.mpr hp)

/-- The certificate's law fact and sources hold, given its stated assumptions. -/
def Facts (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (c : Cert) :
    Prop :=
  (∀ s ∈ c.stated, asm s) → LawHolds μ d v (Exp.val A r c.exp) c.N0 c.law ∧ DepsHold S d v c.deps

/-- `Conc` and `Facts`: the tensor lies within the certificate with all its components. -/
def ConcF (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (c : Cert) :
    Prop :=
  Conc A r asm μ d v c ∧ Facts A r asm S μ d v c

/-- `ConcF` for a tensor's abstract value; UNKNOWN (`error`) holds trivially. -/
def ConcE (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) :
    Except String Cert → Prop
  | .ok c => ConcF A r asm S μ d v c
  | .error _ => True

end TensorEngine.AbsInt
