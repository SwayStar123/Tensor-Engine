/- The witnesses' draw: iid N(0, 1) coordinates `ω (i, j)`, sources as disjoint coordinate blocks (`W_h1`, `W_h2`,
   `input`), the growing ray `width ~ N` and the all-ones input. -/
import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.AbsInt.Deterministic
import TensorEngine.Rules.ExamplesBasic

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory

/-- iid N(0, 1) entries `ω (i, j)`. -/
noncomputable def gaussianEntries : Measure (ℕ × ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure gaussianEntries := by unfold gaussianEntries; infer_instance

theorem coord_hasLaw (q : ℕ × ℕ) : HasLaw (fun ω : ℕ × ℕ → ℝ => ω q)
    (gaussianReal 0 1) gaussianEntries :=
  ⟨(measurable_pi_apply q).aemeasurable, Measure.infinitePi_map_eval _ q⟩

theorem coord_iIndep : iIndepFun (fun q (ω : ℕ × ℕ → ℝ) => ω q) gaussianEntries :=
  iIndepFun_infinitePi (P := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => measurable_id

/-- The σ-algebra of the coordinates `B` of a draw `ω : ι → ℝ`. -/
@[instance_reducible]
def coordSigma {ι : Type*} (B : Set ι) : MeasurableSpace (ι → ℝ) :=
  ⨆ q ∈ B, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance

theorem measurable_coordSigma {ι : Type*} {B : Set ι} {q : ι} (hq : q ∈ B) :
    Measurable[coordSigma B] fun ω : ι → ℝ => ω q :=
  (comap_measurable _).mono
    (le_iSup₂ (f := fun q (_ : q ∈ B) => MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance) q hq)
        le_rfl

/-- **Disjoint coordinate blocks of independent coordinates are a source model**: source `l` at `N` draws the
    coordinates `B l N`. -/
theorem sources_of_blocks {ι : Type*} {μ : Measure (ι → ℝ)}
    (hind : iIndepFun (fun q (ω : ι → ℝ) => ω q) μ)
    (B : String → ℝ → Set ι) (hB : ∀ N l l', l ≠ l' → Disjoint (B l N) (B l' N)) :
    Sources (fun l N => coordSigma (B l N)) μ := by
  have hle : ∀ q, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance ≤
      (inferInstance : MeasurableSpace (ι → ℝ)) :=
    fun q => (measurable_pi_apply q).comap_le
  have hI := (iIndepFun_iff_iIndep _ _ μ).mp hind
  refine fun N => ⟨fun l => iSup₂_le fun q _ => hle q, fun D D' hD => ?_⟩
  have hsub : ∀ D : Set String, ⨆ l ∈ D, coordSigma (B l N) ≤
      ⨆ q ∈ ⋃ l ∈ D, B l N, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance :=
    fun D => iSup₂_le fun l hl => iSup₂_le fun q hq => le_iSup₂ (f := fun q (_ : q ∈ ⋃ l ∈ D, B l N) =>
      MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance) q (Set.mem_biUnion hl hq)
  refine indep_of_indep_of_le (indep_iSup_of_disjoint hle hI ?_) (hsub D) (hsub D')
  rw [Set.disjoint_left]
  intro q hq hq'
  obtain ⟨l, hl, hql⟩ := Set.mem_iUnion₂.mp hq
  obtain ⟨l', hl', hql'⟩ := Set.mem_iUnion₂.mp hq'
  exact Set.disjoint_left.mp (hB N l l' fun h => Set.disjoint_left.mp hD hl (h ▸ hl')) hql hql'

/-- The all-ones input's certificate: exponent 1, exact, entry fourth moment 1, deterministic. -/
def onesCert : Cert := ⟨Exp.one, 1, some 1, 1, [], { m4 := some 1 }, some []⟩

/-- The witness ray: width grows as `N`. -/
abbrev wA : Finset String := {"width"}

theorem val_wwidth (q : ℚ) : val wA (fun _ => 1) (Mlp2.width q) = q := by
  simp [val, Mlp2.width, Exp.get]

/-- The width `⌈N⌉`. -/
noncomputable abbrev wdim : ℝ → ℕ := fun N => ⌈N⌉₊

theorem wdim_pos {N : ℝ} (hN : 1 ≤ N) : 0 < wdim N := Nat.ceil_pos.mpr (by linarith)

/-- The all-ones input lies within `onesCert` (any sources: it is a function of none). -/
theorem onesCert_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace (ℕ × ℕ → ℝ)) :
    ConcF wA (fun _ => 1) asm S gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) onesCert :=
  constCert_conc asm S one_pos (fun N hN => ms_const (ceil_ne_zero hN) 1 |>.trans (one_pow 2))
    fun N hN => by simp [ms4, ceil_ne_zero hN]

/-- The witnesses' source blocks: `W_h1` draws the rows below `⌈N⌉`, `W_h2` the next `⌈N⌉`, `input` (a
    random graph input) the rest; no other source draws. -/
def witnessBlocks (l : String) (N : ℝ) : Set (ℕ × ℕ) :=
  if l = "W_h1" then {q | q.1 < ⌈N⌉₊} else if l = "W_h2" then {q | ⌈N⌉₊ ≤ q.1 ∧ q.1 < 2 * ⌈N⌉₊}
  else if l = "input" then {q | 2 * ⌈N⌉₊ ≤ q.1} else ∅

theorem witnessBlocks_disjoint (N : ℝ) (l l' : String) (h : l ≠ l') :
    Disjoint (witnessBlocks l N) (witnessBlocks l' N) := by
  unfold witnessBlocks
  rw [Set.disjoint_left]
  intro q hq hq'
  split_ifs at hq hq' <;> subst_vars
  all_goals first | exact h rfl | exact hq | exact hq' | (simp only [Set.mem_ofPred_eq] at hq hq'; omega)

/-- The witnesses' source model: each source draws its block's coordinates (`sources_of_blocks`). -/
@[instance_reducible]
def witnessSrc (l : String) (N : ℝ) : MeasurableSpace (ℕ × ℕ → ℝ) := coordSigma (witnessBlocks l N)

theorem witnessSrc_sources : Sources witnessSrc gaussianEntries :=
  sources_of_blocks coord_iIndep witnessBlocks witnessBlocks_disjoint

end TensorEngine.AbsInt
