import TensorEngine.Proofs.BorelFeedback.VarDim.CompanionModel

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

private def retime {a b d : ℕ} (e : a = b) (s : Scalar a d) : Scalar b d := e ▸ s

/-- The canonical companion reads width multipliers from its prepended scalars. -/
def augmentedCompanion (σ₀ : Fin M → ℝ) : Program C M (M+L) where
  mat := P.mat
  tr := P.tr
  source := P.source
  target := P.target
  momentClass := Fin.addCases (fun _ => Classical.choice ‹Nonempty C›) P.momentClass
  time := augmentedTime P
  ordered := by
    intro i j
    refine Fin.addCases (fun _ => ?_) (fun a => ?_) i
    · simp [augmentedTime]
    · refine Fin.addCases (fun b => ?_) (fun b => ?_) j
      · intro hab
        have hh : M + a.val ≤ b.val := hab
        omega
      · intro hab
        have hh : M + a.val ≤ M + b.val := hab
        simpa [augmentedTime] using P.ordered (show a ≤ b from Nat.le_of_add_le_add_left hh)
  φ := fun k x =>
    P.φ k (diagonal P σ₀ (fun m => x.2 ⟨Fin.castAdd L m, by simp [augmentedTime]⟩) x.1,
      fun j => x.2 ⟨Fin.natAdd M j.val, by simpa [augmentedTime] using j.property⟩)
  scalar := by
    intro j
    refine Fin.addCases (fun _ => ?_) (fun i => ?_) j
    · exact .map (fun _ => 0)
    · let old (t : Row (M+i.val)) : Row i.val := fun a => t (Fin.natAdd M a)
      let scales (t : Row (M+i.val)) : Row M := fun m => t (Fin.castAdd i.val m)
      refine retime (a := P.time i) (by simp [augmentedTime]) ?_
      exact match P.scalar i with
      | .map Φ => .map (Φ ∘ old)
      | .moment ψ => .moment (fun x => ψ (diagonal P σ₀ (scales x.2) x.1, old x.2))

/-- Test the original coordinates after rescaling the selected transpose outputs. -/
def companionTest (σ₀ : Fin M → ℝ) (x : Row K × Row (M+L)) : ℝ :=
  f (diagonal P σ₀ (fun m => x.2 (Fin.castAdd L m)) x.1, companionDecode x.2)

/-- Use input normalization on the matrices with a vanishing transpose multiplier. -/
def companionConvention (σ₀ : Fin M → ℝ) : Convention :=
  .hybrid ((transposed P K).filter (fun m => σ₀ m = 0) |>.image Fin.val)

/-- The only hypothesis on the canonical companion is admissibility at its frozen seed. -/
def CompanionHyp (σ₀ : Fin M → ℝ) : Prop :=
  let Q := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
  let p := companionScales P σ₀ σ₀
  ExactHyp Q p K c (companionTest P f σ₀) ∨ HybridHyp Q p K c (companionTest P f σ₀)

/-- The canonical deterministic parameters converge in the ratio filter. -/
lemma companion_initial (σ₀ : Fin M → ℝ) :
    InitialScalars (augmentedCompanion P σ₀) (companionSeed ∘ transposeScales P K) (companionSeed σ₀)
      (comap (transposeScales P K) (𝓝 σ₀)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp [augmentedCompanion, augmentedTime]
    · simp [companionSeed]
  · intro n j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp [companionSeed, Function.comp_apply]
    · simp [companionSeed, Function.comp_apply]
  · have ht : Tendsto (transposeScales P K) (comap (transposeScales P K) (𝓝 σ₀)) (𝓝 σ₀) :=
      tendsto_comap
    intro j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simpa [companionSeed, Function.comp_apply] using (tendsto_pi_nhds.1 ht i)
    · simpa [companionSeed, Function.comp_apply] using
        (tendsto_const_nhds : Tendsto (fun _ : PosProfile C => (0 : ℝ))
          (comap (transposeScales P K) (𝓝 σ₀)) (𝓝 0))

private abbrev seededCompanion (σ₀ σ : Fin M → ℝ) :=
  (augmentedCompanion P σ₀).seeded (companionSeed σ)

private lemma augmented_gate (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) (t : Row (M+L))
    (ht : ∀ m, t (Fin.castAdd L m) = σ m) :
    (seededCompanion P σ₀ σ).gate k u t =
      P.gate k (diagonal P σ₀ σ u) (companionDecode t) := by
  change P.toProgram.input k (diagonal P σ₀ (fun m => t (Fin.castAdd L m))
    (P.mask (P.inputClass k) u)) (companionDecode t) = _
  rw [funext ht, diagonal_mask]
  rfl

private lemma read_retime {a b k d : ℕ} (e : a = b) (s : Scalar a d) (h : b ≤ k)
    (t : Row d) (E : (Row k → ℝ) → ℝ) :
    readScalar (retime e s) h t E = readScalar s (e ▸ h) t E := by
  subst b
  rfl

private lemma augmented_time (σ₀ σ : Fin M → ℝ) (j : Fin L) :
    (seededCompanion P σ₀ σ).time (Fin.natAdd M j) = P.time j := by
  simp only [seededCompanion, Program.seeded, augmentedCompanion, augmentedTime, Fin.addCases_right]

private lemma augmented_read (σ₀ σ : Fin M → ℝ) (j : Fin L) {k : ℕ} (h : P.time j ≤ k)
    (t : Row (M+L)) (z : Row L) (ht : ∀ m, t (Fin.castAdd L m) = σ m)
    (hz : ∀ i < j, t (Fin.natAdd M i) = z i) (E : (Row k → ℝ) → ℝ) :
    readScalar ((seededCompanion P σ₀ σ).scalar (Fin.natAdd M j))
      ((augmented_time P σ₀ σ j).le.trans h) (prior (Fin.natAdd M j) t) E =
      readScalar (P.scalar j) h (prior j z) (fun g => E fun u => g (diagonal P σ₀ σ u)) := by
  have ho : (fun a : Fin j.val => prior (Fin.natAdd M j) t (Fin.natAdd M a)) = prior j z := by
    funext a
    exact hz (Fin.castLT a (a.isLt.trans j.isLt)) a.isLt
  have hs : (fun m => prior (Fin.natAdd M j) t (Fin.castAdd j.val m)) = σ := funext ht
  simp only [seededCompanion, Program.seeded, Program.seededScalar, companionSeed, Fin.addCases_right,
    augmentedCompanion]
  erw [read_retime]
  cases P.scalar j with
  | moment ψ =>
    change E (fun u => ψ (diagonal P σ₀ (fun m => prior (Fin.natAdd M j) t (Fin.castAdd j.val m))
      (GenX.restrRow h u), fun a : Fin j.val => prior (Fin.natAdd M j) t (Fin.natAdd M a))) = _
    rw [ho, hs]
    rfl
  | map Φ =>
    change Φ (fun a : Fin j.val => prior (Fin.natAdd M j) t (Fin.natAdd M a)) = Φ (prior j z)
    rw [ho]

private lemma augmented_seed (σ₀ σ : Fin M → ℝ) (m : Fin M) :
    (seededCompanion P σ₀ σ).scalar (Fin.castAdd L m) = .map (fun _ => σ m) := by
  simp only [seededCompanion, Program.seeded, Program.seededScalar, companionSeed, Fin.addCases_left]

private lemma augmented_momentClass (σ₀ σ : Fin M → ℝ) (j : Fin L) :
    (seededCompanion P σ₀ σ).momentClass (Fin.natAdd M j) = P.momentClass j := by
  simp only [seededCompanion, Program.seeded, augmentedCompanion, Fin.addCases_right]

private lemma scalars_read (n : PosProfile C) {k : ℕ} (G : Fin (Width n) → Row k)
    (j : Fin L) (h : P.time j ≤ k) :
    P.scalars n G j = readScalar (P.scalar j) h (prior j (P.scalars n G))
      (fun g => winAvg (n.1 (P.momentClass j)) fun i => g (P.mask (P.momentClass j) (G i))) := by
  refine (windowScalars_instruction (P := P) n (fun _ => none) G j h).trans ?_
  cases P.scalar j <;> rfl

private lemma augmented_scalars (σ₀ σ : Fin M → ℝ) (n : PosProfile C) {k : ℕ}
    (G : Fin (Width n) → Row k) :
    let Q := seededCompanion P σ₀ σ
    (∀ m, Q.scalars n G (Fin.castAdd L m) = σ m) ∧
      companionDecode (Q.scalars n G) = P.scalars n (diagonal P σ₀ σ ∘ G) := by
  let Q := seededCompanion P σ₀ σ
  have ht (m : Fin M) : Q.scalars n G (Fin.castAdd L m) = σ m := by
    rw [scalars_read Q n G _ (by simp [Q, seededCompanion, Program.seeded, augmentedCompanion, augmentedTime])]
    simp only [Q, augmented_seed, readScalar]
  refine ⟨ht, ?_⟩
  funext j
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    change Q.scalars n G (Fin.natAdd M j) = _
    by_cases h : P.time j ≤ k
    · rw [scalars_read Q n G _ ((augmented_time P σ₀ σ j).le.trans h),
        scalars_read P n _ j h, augmented_read P σ₀ σ j h _ _ ht ih]
      have hmask (c : C) : Q.mask c (k := k) = P.mask c := rfl
      rw [augmented_momentClass P σ₀ σ j]
      simp only [hmask, Function.comp_apply, diagonal_mask]
    · have hf : k < Q.time (Fin.natAdd M j) := (lt_of_not_ge h).trans_eq (augmented_time P σ₀ σ j).symm
      exact (windowScalars_future_zero (P := Q) n (fun _ => none) G _ hf).trans
        (windowScalars_future_zero (P := P) n (fun _ => none) _ j (lt_of_not_ge h)).symm

lemma companion_normalizer (σ₀ : Fin M → ℝ) {k : ℕ} (hk : k < K) :
      (augmentedCompanion P σ₀).normalizer (companionConvention P (K := K) σ₀) k =
        if P.tr k = true ∧ σ₀ (P.mat k) = 0 then P.target (P.mat k) else P.source (P.mat k) := by
    have hmem (hk : k < K) (ht : P.tr k = true) : P.mat k ∈ transposed P K :=
      Finset.mem_filter.2 ⟨Finset.mem_univ _, k, hk, rfl, ht⟩
    have hsel (m : Fin M) :
        m.val ∈ ((transposed P K).filter fun b => σ₀ b = 0).image Fin.val ↔
          m ∈ transposed P K ∧ σ₀ m = 0 := by
      simp only [Finset.mem_image, Finset.mem_filter]
      constructor
      · rintro ⟨b, hb, he⟩
        obtain rfl : b = m := Fin.ext he
        exact hb
      · intro h
        exact ⟨m, h, rfl⟩
    change (if (P.mat k).val ∈ ((transposed P K).filter fun b => σ₀ b = 0).image Fin.val
      then P.inputClass k else P.source (P.mat k)) = _
    simp only [hsel]
    cases ht : P.tr k with
    | false => simp [Program.inputClass, ht]
    | true => simp [Program.inputClass, ht, hmem hk ht]

private lemma companion_pad (σ₀ : Fin M → ℝ) (n : PosProfile C) {k : ℕ} (hk : k < K)
    (G : Fin (Width n) → Row k) :
    let σ := transposeScales P K n
    let Q := seededCompanion P σ₀ σ
    let v := companionConvention P (K := K) σ₀
    P.paddedWith .source n (fun _ => none) k (diagonal P σ₀ σ ∘ G) =
      multiplier P σ₀ σ k • Q.paddedWith v n (fun _ => none) k G := by
  let σ := transposeScales P K n
  let Q := seededCompanion P σ₀ σ
  let v := companionConvention P (K := K) σ₀
  have hn : Q.normalizer v k =
      if P.tr k = true ∧ σ₀ (P.mat k) = 0 then P.target (P.mat k) else P.source (P.mat k) :=
    companion_normalizer P σ₀ hk
  have he : √((Width n : ℝ) / n.1 (P.source (P.mat k))) =
      multiplier P σ₀ σ k * √((Width n : ℝ) / n.1 (Q.normalizer v k)) := by
    rw [hn, multiplier]
    split_ifs with h
    · have hm : P.mat k ∈ transposed P K :=
        Finset.mem_filter.2 ⟨Finset.mem_univ _, k, hk, rfl, h.1⟩
      have ht : (n.1 (P.target (P.mat k)) : ℝ) ≠ 0 := (Nat.cast_pos.2 (n.2 _)).ne'
      simp only [σ, transposeScales, ite_eq_left hm, ← Real.sqrt_mul (by positivity :
        0 ≤ (n.1 (P.target (P.mat k)) : ℝ) / n.1 (P.source (P.mat k)))]
      congr 1
      field_simp
    · rw [one_mul]
  obtain ⟨ht, hz⟩ := augmented_scalars P σ₀ σ n G
  funext i
  change (if i.val < n.1 (P.inputClass k) then
      √((Width n : ℝ) / n.1 (P.source (P.mat k))) *
        P.gate k (diagonal P σ₀ σ (G i)) (P.scalars n (diagonal P σ₀ σ ∘ G)) else 0) =
    multiplier P σ₀ σ k * (if i.val < n.1 (P.inputClass k) then
      √((Width n : ℝ) / n.1 (Q.normalizer v k)) * Q.gate k (G i) (Q.scalars n G) else 0)
  rw [← hz, ← augmented_gate P σ₀ σ _ _ ht, he]
  split <;> simp only [Q, mul_zero, mul_assoc]

private lemma companion_run (σ₀ : Fin M → ℝ) (n : PosProfile C) (W : Draw M n) {k : ℕ} (hk : k ≤ K) :
    let σ := transposeScales P K n
    let Q := seededCompanion P σ₀ σ
    let v := companionConvention P (K := K) σ₀
    P.run .source n k W = diagonal P σ₀ σ ∘ Q.run v n k W := by
  let σ := transposeScales P K n
  let Q := seededCompanion P σ₀ σ
  let v := companionConvention P (K := K) σ₀
  change P.run .source n k W = diagonal P σ₀ σ ∘ Q.run v n k W
  induction k with
  | zero =>
    funext i
    exact Subsingleton.elim _ _
  | succ k ih =>
    have hprev := ih (Nat.le_of_succ_le hk)
    funext i j
    refine Fin.lastCases ?_ (fun a => ?_) j
    · rw [Function.comp_apply, diagonal_apply]
      have hlast (A : Program C M L) (w : Convention) :=
        congrFun (ClipMom.gvarsT_last (mat := A.mat) (tr := A.tr)
          (A.paddedWith w n (fun _ => none)) (k := k) W) i
      rw [show P.run .source n (k+1) W i (Fin.last k) =
        ClipMom.act P.mat P.tr W k (P.paddedWith .source n (fun _ => none) k (P.run .source n k W)) i
          from hlast P .source,
        show Q.run v n (k+1) W i (Fin.last k) =
        ClipMom.act P.mat P.tr W k (Q.paddedWith v n (fun _ => none) k (Q.run v n k W)) i
          from congrFun (ClipMom.gvarsT_last (mat := Q.mat) (tr := Q.tr)
            (Q.paddedWith v n (fun _ => none)) (k := k) W) i, hprev,
        companion_pad P σ₀ n (show k < K from hk)]
      change ClipMom.act P.mat P.tr W k (multiplier P σ₀ σ k • _) i =
        multiplier P σ₀ σ k * _
      unfold ClipMom.act
      split_ifs <;> simp only [Ops.linear_apply, Ops.linearT_apply, Pi.smul_apply, smul_eq_mul] <;>
        rw [← mul_assoc, Finset.mul_sum] <;> congr 1 <;> apply Finset.sum_congr rfl <;>
        intro j _ <;> ring
    · have ha := congrFun (congrFun hprev i) a
      simp only [Function.comp_apply, diagonal_apply] at ha ⊢
      simp only [Program.run, GenX.gvarsT, Fin.snoc_castSucc]
      exact ha

/-- Exact finite-width conjugation on the same Gaussian draw. -/
lemma companion_compatible (σ₀ : Fin M → ℝ) (n : PosProfile C) (W : Draw M n) :
    let Q := (augmentedCompanion P σ₀).seeded (companionSeed (transposeScales P K n))
    let v := companionConvention P (K := K) σ₀
    Q.average v n c (companionTest P f σ₀) W = P.average .source n c f W ∧
      companionDecode (Q.parameters v n K W) = P.parameters .source n K W := by
  let σ := transposeScales P K n
  let Q := seededCompanion P σ₀ σ
  let v := companionConvention P (K := K) σ₀
  let G := Q.run v n K W
  have he : P.run .source n K W = diagonal P σ₀ σ ∘ G := companion_run P σ₀ n W le_rfl
  obtain ⟨ht, hz⟩ := augmented_scalars P σ₀ σ n G
  refine ⟨?_, ?_⟩
  · change winAvg (n.1 c) (fun i => companionTest P f σ₀ (P.mask c (G i), Q.scalars n G)) = _
    unfold Program.average
    rw [he]
    simp only [companionTest, Function.comp_apply, diagonal_mask]
    erw [funext ht, hz]
  · unfold Program.parameters
    rw [he]
    exact hz

private lemma augmented_population (σ₀ σ : Fin M → ℝ) (p : Scales) (k : ℕ) :
    let Q := seededCompanion P σ₀ σ
    let A := P.companion σ₀ σ
    (Q.pop p k).law = (A.pop p k).law ∧
    (∀ m, (Q.pop p k).θ (Fin.castAdd L m) = σ m) ∧
      companionDecode (Q.pop p k).θ = (A.pop p k).θ := by
  let Q := seededCompanion P σ₀ σ
  let A := P.companion σ₀ σ
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have hlaw : (Q.pop p k).law = (A.pop p k).law := by
      refine (pop_law_of_frozen Q p (A.freeze p) ?_).trans
        (pop_law_of_frozen A p (A.freeze p) (fun _ _ => rfl)).symm
      intro a ha
      funext u
      obtain ⟨_, ht, hz⟩ := ih a ha
      unfold Program.freeze
      rw [companion_gate, augmented_gate P σ₀ σ _ _ ht, hz]
    have ht (m : Fin M) : (Q.pop p k).θ (Fin.castAdd L m) = σ m := by
      have he : Q.time (Fin.castAdd L m) = 0 := by
        simp [Q, seededCompanion, Program.seeded, augmentedCompanion, augmentedTime]
      rw [windowPopulation_slot_preserved p (Nat.zero_le k) _ he.le, population_read Q p _ he]
      simp only [Q, augmented_seed, readScalar]
    refine ⟨hlaw, ht, ?_⟩
    funext j
    induction j using WellFoundedLT.induction with
    | ind j hj =>
      change (Q.pop p k).θ (Fin.natAdd M j) = (A.pop p k).θ j
      have he : Q.time (Fin.natAdd M j) = A.time j := augmented_time P σ₀ σ j
      rcases lt_trichotomy (A.time j) k with h | h | h
      · rw [windowPopulation_slot_preserved p h.le _ he.le,
          windowPopulation_slot_preserved p h.le _ le_rfl]
        exact congrFun (ih _ h).2.2 j
      · rw [population_read Q p _ (he.trans h), population_read A p _ h, hlaw,
          augmented_read P σ₀ σ j h.le _ _ ht hj]
        erw [companion_read P σ₀ σ j, augmented_momentClass P σ₀ σ j]
        rfl
      · rw [windowPopulation_future_zero p _ (h.trans_eq he.symm), windowPopulation_future_zero p _ h]

/-- Drop the frozen seed slots; on the positive locus use companion_step_identify. -/
lemma companion_frozen (σ₀ : Fin M → ℝ) :
    let Q := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
    let p := companionScales P σ₀ σ₀
    (companionDecode (Q.pop p K).θ, Q.realLimit p c (companionTest P f σ₀)) = companionCenter P c f σ₀ := by
  let p := companionScales P σ₀ σ₀
  obtain ⟨hl, ht, hz⟩ := augmented_population P σ₀ σ₀ p K
  refine Prod.ext hz ?_
  change (seededCompanion P σ₀ σ₀).realLimit p c (companionTest P f σ₀) =
    (P.companion σ₀ σ₀).realLimit p c (fun x => f (diagonal P σ₀ σ₀ x.1, x.2))
  unfold Program.realLimit
  simp only [companionTest, hl, funext ht, hz]
  rfl

#print axioms companion_compatible
#print axioms companion_frozen

end TensorEngine.BorelFeedback.VarDim
