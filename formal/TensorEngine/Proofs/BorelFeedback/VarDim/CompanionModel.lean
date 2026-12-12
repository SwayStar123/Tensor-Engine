import TensorEngine.Proofs.BorelFeedback.VarDim.Directed
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Matrices with a transposed use in the prefix. -/
def transposed (K : ℕ) : Finset (Fin M) := Finset.univ.filter fun m =>
  ∃ k < K, P.mat k = m ∧ P.tr k = true

/-- Convention I must also control the reciprocal after a transpose-to-forward reuse. -/
def conventionIEdges (K : ℕ) : Set (Edge C) :=
  {e | (∃ m ∈ transposed P K, e = (P.target m, P.source m)) ∨
    ∃ j < K, ∃ k < K, j < k ∧ P.mat j = P.mat k ∧ P.tr j = true ∧ P.tr k = false ∧ e = P.edge k}

/-- The convention-I transpose scale map and its compact range closure. -/
def transposeScales (K : ℕ) (n : PosProfile C) : Fin M → ℝ :=
  fun m => if m ∈ transposed P K then √((n.1 (P.target m) : ℝ) / n.1 (P.source m)) else 1

/-- Compact companion parameter space. -/
def sigmaBox (K : ℕ) (R : ℝ) : Set (Fin M → ℝ) :=
  closure (transposeScales P K '' directedBox (conventionIEdges P K) R)

/-- Convention-I population factors expressed in the transpose scales. -/
def sourceScales (σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k then σ (P.mat k) else 1,
   fun k => if P.tr k then σ (P.mat k) else (σ (P.mat k))⁻¹⟩

/-- The hybrid rescales only transposes whose reference scales vanish. -/
def diagonal (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) : Row k :=
  fun j => if P.tr j = true ∧ σ₀ (P.mat j) = 0 then σ (P.mat j) * u j else u j

/-- Hybrid scales vary with the evaluation ratios but not the choice of vanishing matrices. -/
def companionScales (σ₀ σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k = true ∧ σ₀ (P.mat k) = 0 then 1 else (sourceScales P σ).σ k,
    (sourceScales P σ).γ⟩

/-- Replace a designated scalar instruction by a constant map. -/
def Program.seededScalar (seed : Fin L → Option ℝ) (j : Fin L) : Scalar (P.time j) j.val :=
  match seed j with
  | none => P.scalar j
  | some a => .map (fun _ => a)

/-- Replace designated time-zero scalar instructions by deterministic constants. -/
def Program.seeded (η : Fin L → Option ℝ) : Program C M L :=
  {P with toProgram := {P.toProgram with scalar := P.seededScalar η}}

/-- Converging seed slots are fixed and initialized before the first G-var. -/
def InitialScalars (η : PosProfile C → Fin L → Option ℝ) (η₀ : Fin L → Option ℝ)
    (F : Filter (PosProfile C)) : Prop :=
  (∀ j, (η₀ j).isSome → P.time j = 0) ∧
  (∀ n j, (η n j).isSome = (η₀ j).isSome) ∧
  ∀ j, Tendsto (fun n => (η n j).getD 0) F (𝓝 ((η₀ j).getD 0))

/-- Substitute the vanishing transpose multipliers before evaluating the original row kernels. -/
def Program.companion (σ₀ σ : Fin M → ℝ) : Program C M L :=
  {P with toProgram := {P.toProgram with
    φ := fun k x => P.φ k (diagonal P σ₀ σ x.1, x.2)
    scalar := fun j => match P.scalar j with
      | .map Φ => .map Φ
      | .moment ψ => .moment fun x => ψ (diagonal P σ₀ σ x.1, x.2)}}

/-- The boundary reference is the correctly rescaled companion at its frozen initial scales. -/
def companionCenter (σ₀ : Fin M → ℝ) : Row L × ℝ :=
  let Q := P.companion σ₀ σ₀
  let p := companionScales P σ₀ σ₀
  ((Q.pop p K).θ, Q.realLimit p c (fun x => f (diagonal P σ₀ σ₀ x.1, x.2)))

/-- Prepend deterministic scale slots at stage zero. -/
def augmentedTime : Fin (M+L) → ℕ := Fin.addCases (fun _ => 0) P.time

/-- Read the original scalar block from the augmented scalar vector. -/
def companionDecode (t : Row (M+L)) : Row L := fun j => t (Fin.natAdd M j)

/-- Supply just the prepended scale slots. -/
def companionSeed (σ : Fin M → ℝ) : Fin (M+L) → Option ℝ :=
  Fin.addCases (fun j => some (σ j)) (fun _ => none)

lemma diagonal_mask (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) :
    diagonal P σ₀ σ (P.mask c u) = P.mask c (diagonal P σ₀ σ u) := by
  funext i
  simp only [diagonal, Program.mask]
  split_ifs <;> simp

/-- Evaluate a scalar instruction with either an empirical or population averaging operator. -/
def readScalar {a k d : ℕ} (s : Scalar a d) (h : a ≤ k) (t : Row d)
    (E : (Row k → ℝ) → ℝ) : ℝ :=
  match s with
  | .map Φ => Φ t
  | .moment ψ => E fun u => ψ (GenX.restrRow h u, t)

lemma population_read (p : Scales) {k : ℕ} (j : Fin L) (h : P.time j = k) :
    (P.pop p k).θ j = readScalar (P.scalar j) h.le (prior j (P.pop p k).θ)
      (fun g => ∫ u, g (P.mask (P.momentClass j) u) ∂(P.pop p k).law) := by
  refine (windowPopulation_instruction (P := P) p j h).trans ?_
  cases P.scalar j <;> rfl

def multiplier (σ₀ σ : Fin M → ℝ) (k : ℕ) :=
  if P.tr k = true ∧ σ₀ (P.mat k) = 0 then σ (P.mat k) else 1

lemma diagonal_apply (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) (i : Fin k) :
    diagonal P σ₀ σ u i = multiplier P σ₀ σ i * u i := by
  simp only [multiplier, diagonal]
  split <;> simp

lemma companion_read (σ₀ σ : Fin M → ℝ) (j : Fin L) {k : ℕ} (h : P.time j ≤ k)
    (z : Row L) (E : (Row k → ℝ) → ℝ) :
    readScalar ((P.companion σ₀ σ).scalar j) h (prior j z) E =
      readScalar (P.scalar j) h (prior j z) (fun g => E fun u => g (diagonal P σ₀ σ u)) := by
  simp only [Program.companion]
  cases P.scalar j <;> rfl

lemma companion_gate (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) (t : Row L) :
    (P.companion σ₀ σ).gate k u t = P.gate k (diagonal P σ₀ σ u) t := by
  change P.toProgram.input k (diagonal P σ₀ σ (P.mask (P.inputClass k) u)) t = _
  rw [diagonal_mask]
  rfl

/-- At a positive reference the companion is the original unscaled program. -/
lemma companion_center_positive (σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m) :
    companionCenter P c f σ = ((P.pop (sourceScales P σ) K).θ, P.realLimit (sourceScales P σ) c f) := by
  have hd {k : ℕ} (u : Row k) : diagonal P σ σ u = u := by
    funext j
    simp [diagonal, (hσ (P.mat j)).ne']
  have hφ : (fun (k : ℕ) (x : Row k × ({j : Fin L // P.time j ≤ k} → ℝ)) =>
      P.φ k (diagonal P σ σ x.1, x.2)) = P.φ := by
    funext k x
    rw [hd]
  have hs : (fun j => match P.scalar j with
      | .map Φ => .map Φ
      | .moment ψ => .moment fun x => ψ (diagonal P σ σ x.1, x.2)) = P.scalar := by
    funext j
    cases P.scalar j <;> simp [hd]
  have hP : P.companion σ σ = P := by
    simp only [Program.companion, hφ, hs]
  have hp : companionScales P σ σ = sourceScales P σ := by
    unfold companionScales
    rw [show (fun k => if P.tr k = true ∧ σ (P.mat k) = 0 then 1 else (sourceScales P σ).σ k) =
        (sourceScales P σ).σ by
      funext k
      simp [(hσ (P.mat k)).ne']]
  have htest : (fun x : Row K × Row L => f (diagonal P σ σ x.1, x.2)) = f := by
    funext x
    rw [hd]
  simp only [companionCenter, hP, hp, htest]

/-- Compactness and integer scaling patch the boundary companions. -/
lemma companion_box_cover {R : ℝ}
    (hl : ∀ σ₀ ∈ sigmaBox P K R, ∀ ε > (0 : ℝ),
      Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n => matsLaw M (Width n)
        {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
          ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖}) :
    ContinuousOn (companionCenter P c f) (sigmaBox P K R) ∧
    P.Tails (Filter.principal (directedBox (conventionIEdges P K) R)) .source K c f
      (sourceScales P ∘ transposeScales P K) (allDraws M) := by
  let S := transposeScales P K
  let G := sigmaBox P K R
  let B := directedBox (conventionIEdges P K) R
  let θ := fun σ => (companionCenter P c f σ).1
  let l := fun σ => (companionCenter P c f σ).2
  have hmap : ∀ n ∈ B, S n ∈ G := fun n hn => subset_closure ⟨n, hn, rfl⟩
  have hpos (n : PosProfile C) (m : Fin M) : 0 < S n m := by
    unfold S transposeScales
    split
    · exact Real.sqrt_pos.2 (div_pos (Nat.cast_pos.2 (n.2 _)) (Nat.cast_pos.2 (n.2 _)))
    · exact one_pos
  have hcpt : IsCompact G := by
    refine isCompact_Icc.of_isClosed_subset isClosed_closure
      (show G ⊆ Set.Icc (0 : Fin M → ℝ) (fun _ => max 1 (√R)) from ?_)
    apply closure_minimal _ isClosed_Icc
    rintro _ ⟨n, hn, rfl⟩
    refine ⟨fun m => (hpos n m).le, fun m => ?_⟩
    by_cases hm : m ∈ transposed P K
    · have hle := (div_le_iff₀ (Nat.cast_pos.2 (n.2 (P.source m)) :
          (0 : ℝ) < n.1 (P.source m))).2 (hn _ (Or.inl ⟨m, hm, rfl⟩))
      simpa only [transposeScales, ite_eq_left hm] using
        (Real.sqrt_le_sqrt hle).trans (le_max_right 1 _)
    · simpa only [transposeScales, ite_eq_right hm] using le_max_left (1 : ℝ) (√R)
  have hdense : ∀ a ∈ G, ∀ U ∈ 𝓝 a, ∀ m : ℕ, ∃ n : PosProfile C, S n ∈ U ∧ m ≤ minDim n.1 := by
    intro a ha U hU m
    obtain ⟨_, hu, n, _, rfl⟩ := (mem_closure_iff_nhds.1 ha) U hU
    have he : S (dilateProfile m n) = S n := by
      funext b
      simp only [S, transposeScales, dilateProfile, Nat.cast_mul,
        mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (Nat.succ_ne_zero m) : ((m + 1 : ℕ) : ℝ) ≠ 0)]
    exact ⟨dilateProfile m n, by rwa [he], minDim_dilate_ge m n⟩
  have hlocal : ∀ a ∈ G, centerTails P .source c f (comap S (𝓝 a))
      (fun _ => θ a) (fun _ => l a) (allDraws M) := by
    intro a ha
    simpa only [centerTails, allDraws, Set.univ_inter] using hl a ha
  have hc := centers_of_local_at P .source c f θ l hdense hlocal
  have ht := moving_of_local_at P .source c f (r := S) θ l hcpt hmap hc hlocal
  refine ⟨hc.1.prodMk hc.2, ?_⟩
  have he (n : PosProfile C) := companion_center_positive P c f (S n) (hpos n)
  simpa only [centerTails, Program.Tails, Function.comp_apply, θ, l, he] using ht

end TensorEngine.BorelFeedback.VarDim
