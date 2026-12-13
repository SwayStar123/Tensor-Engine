import TensorEngine.Proofs.BorelFeedback.VarDim.InitialWindowScalar
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- An empty exceptional event satisfies every-order bounds. -/
private lemma resRate_empty {j : ℕ} {A : ∀ n : PosProfile C, Set (Fin (Width n) → Row j)}
    (h : ∀ n, A n = ∅) : resRate F A := by
  intro s
  refine ⟨0, ENNReal.zero_ne_top, Filter.Eventually.of_forall fun n => ?_⟩
  change Limits.weightLaw (Width n) j (A n) ≤ _
  rw [h n, measure_empty]
  exact bot_le

private lemma classPosLaw_zero (c : C) :
    classPosLaw P p 0 c = Measure.dirac (pick (classPos P p 0 c) (Fin.elim0 : Row 0)) := by
  unfold classPosLaw
  change (Measure.dirac (Fin.elim0 : Row 0)).map (pick (classPos P p 0 c)) = _
  rw [Measure.map_dirac]

private lemma family_resRate_empty {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {j : ℕ} {A : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row j)}
    (h : ∀ z, A z = ∅) : familyResRate D A := by
  apply hD.mono _ hD.zero
  intro z
  rw [h z,measure_empty]

/-- The empty support event is universal and its reconstruction is the unique empty row. -/
lemma family_empty_support {D : WindowFamily C L} (hD : WindowRateAlgebra D) (q : StagePolicy L) :
    ∃ S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q 0,
      ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S := by
  have hr (z : D.Index) : familyRestrict (P := P) (p := p) (v := v) D q z 0 = Set.univ := by
    cases q <;> simp [familyRestrict, familyRankRows, Program.rowRankWith, rowRank]
  have hAC (z : D.Index) (c : C) :
      RestrictedAC (Limits.weightLaw (Width (D.profile z)) 0) (classPosLaw P p 0 c) Set.univ
        (fun i : {i : Fin (Width (D.profile z)) // i.val < (D.profile z).1 c} => fun E =>
          pick (classPos P p 0 c) (familyResampled (P := P) (v := v) D z E i.val)) := by
    intro B hB hn i
    rw [classPosLaw_zero] at hn
    have hnot : pick (classPos P p 0 c) (Fin.elim0 : Row 0) ∉ B := by
      intro h
      rw [Measure.dirac_apply' _ hB, Set.indicator_of_mem h, Pi.one_apply] at hn
      exact one_ne_zero hn
    have he : (fun E => pick (classPos P p 0 c) (familyResampled (P := P) (v := v) D z E i.val)) ⁻¹' B = ∅ := by
      ext E
      change (pick (classPos P p 0 c) (familyResampled (P := P) (v := v) D z E i.val) ∈ B) ↔ False
      rw [Subsingleton.elim (familyResampled (P := P) (v := v) D z E i.val) (Fin.elim0 : Row 0)]
      exact iff_false_intro hnot
    simp [he]
  let S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q 0 :=
    ⟨fun _ => Set.univ, fun _ => MeasurableSet.univ, fun z => (hr z).ge,
      family_resRate_empty hD (fun z => by simp), hAC⟩
  refine ⟨S, ?_⟩
  cases q with
  | restricted =>
    refine ⟨fun _ _ => 0, fun _ => measurable_const,
      fun _ _ _ _ _ _ _ _ => rfl, fun n E h i => Subsingleton.elim _ _, ?_⟩
    intro ε hε
    apply family_resRate_empty hD
    intro z
    have he : P.surrogate p Set.univ 0 = 0 := by
      ext u j
      have hd : P.deadAt p Set.univ 0 = ∅ := by ext i; exact Fin.elim0 i
      have hj : False := by
        have hh := j.isLt
        simpa [hd] using hh
      exact hj.elim
    simp [he, hε.not_ge]
  | hybrid dead b =>
    constructor
    · intro n E h
      exact ⟨fun i => Subsingleton.elim _ _, fun j hj => (Nat.not_lt_zero _ hj).elim⟩
    · intro c q hq ε hε
      apply family_resRate_empty hD
      intro z
      have hd : P.deadAt p dead 0 = ∅ := by ext i; exact Fin.elim0 i
      simp only [hd, Finset.sum_empty, winAvg_const ((D.profile z).2 c) (le_outerWidth (D.profile z).1 c),
        hε.not_ge, Set.setOf_false]

/-- Every reduced test agrees exactly with its mean on the empty prefix. -/
lemma family_empty_reduced {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (T : (j : ℕ) → (Row j → ℝ) → Prop) (q : StagePolicy L) :
    FamilyReducedRates (D := D) (P := P) (v := v) (p := p) T q 0 := by
  intro c g hm hg ε hε
  apply family_resRate_empty hD
  intro z
  rw [classPosLaw_zero]
  have he (E : Fin (Width (D.profile z)) → Row 0) (i : Fin (Width (D.profile z))) :
      familyResampled (P := P) (v := v) D z E i = Fin.elim0 := Subsingleton.elim _ _
  simp [he, winAvg_const ((D.profile z).2 c) (le_outerWidth (D.profile z).1 c), integral_dirac, hε.not_ge]

/-- Empty rows are exact under any seed law; only the deterministic initial scalar block remains. -/
lemma family_empty_of_scalars {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {T : (j : ℕ) → (Row j → ℝ) → Prop}
    (hs : FamilyScalarRates (D := D) (P := P) (v := v) (p := p) q 0) :
    FamilyInvariant (D := D) (P := P) (v := v) (p := p) T q 0 :=
  ⟨family_empty_support hD q, family_empty_reduced hD T q, hs⟩

/-- The uniform initial prefix certificate uses the same support as the fixed branch. -/
lemma active_empty_uniform (h : Valid P p q K) {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (hseed : InitialSeedSlots P J x₀) :
    FamilyInvariant (D := WindowFamily.seeded F J B x₀) (P := P) (v := v) (p := p)
      (fun _ => PolyBounded) q 0 :=
  family_empty_of_scalars (seeded_window_rate_algebra J B x₀) (uniform_stageZero_scalar_rates h hseed)

/-- The ordinary initial scalar block is the empty-slot instance of stage-zero continuity. -/
lemma window_scalars_at_zero (n : PosProfile C) (G : Fin (Width n) → Row 0) :
    P.scalars n G = (P.pop p 0).θ := by
  have hs : InitialSeedSlots P ∅ 0 := by simp [InitialSeedSlots]
  simpa only [Finset.notMem_empty,ite_false] using
    (empirical_stageZero (P := P) n (∅ : Finset (Fin L)) (0 : Row L) G).trans (stageZero_at_reference hs)

/-- Empty G-prefix and the initial scalar block. -/
lemma active_empty {T : (d : ℕ) → (Row d → ℝ) → Prop} : InvariantFor P v p F T q 0 := by
  apply family_empty_of_scalars fixed_window_rate_algebra
  intro ε hε
  apply resRate_empty
  intro n
  ext E
  change (E ∈ restrict P v p q n 0 ∧
    ε ≤ ‖P.scalars n (P.resampled v n E) - (P.pop p 0).θ‖) ↔ False
  rw [window_scalars_at_zero (p := p)]
  simp [hε.not_ge]

end TensorEngine.BorelFeedback.VarDim
