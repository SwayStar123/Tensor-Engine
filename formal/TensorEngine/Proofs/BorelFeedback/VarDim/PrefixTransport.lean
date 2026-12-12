import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore
import TensorEngine.Proofs.Programs.Measurable.ACStep

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Innovation projection commutes with each seed in the family. -/
lemma family_resampled_init (D : WindowFamily C L) (z : D.Index)
    (E : Fin (Width (D.profile z)) → Row (k+1)) :
    initCol (familyResampled (P := P) (v := v) D z E) =
      familyResampled (P := P) (v := v) D z (initCol E) :=
  funext (resGen_init (mat := P.mat) (tr := P.tr) (X := P.paddedWith v (D.profile z) (D.seed z)) E)

/-- The longer family rank event implies the corresponding earlier rank event. -/
lemma family_restrict_init (D : WindowFamily C L) (z : D.Index) {E : Fin (Width (D.profile z)) → Row (k+1)}
    (hE : E ∈ familyRestrict (P := P) (p := p) (v := v) D q z (k+1)) :
    initCol E ∈ familyRestrict (P := P) (p := p) (v := v) D q z k := by
  cases q with
  | hybrid _ _ => exact Set.mem_univ _
  | restricted =>
    change familyRankRows (P := P) (p := p) (v := v) D z (familyResampled (P := P) (v := v) D z E) at hE
    change familyRankRows (P := P) (p := p) (v := v) D z (familyResampled (P := P) (v := v) D z (initCol E))
    rw [← family_resampled_init]
    intro j hj hz
    obtain ⟨b,hb⟩ := hE j (hj.trans (Nat.lt_succ_self k)) hz
    let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    have he (a : ℕ) (ha : a ≤ k) : GenX.xin X (initCol G) a = GenX.xin X G a := by
      rw [GenX.xin, GenX.xin, dif_pos ha, dif_pos (ha.trans (Nat.le_succ k))]
      rfl
    refine ⟨b,?_⟩
    change GenX.xin X (initCol G) j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), b a • GenX.xin X (initCol G) a
    rw [he j hj.le, hb]
    exact Finset.sum_congr rfl fun a ha => by rw [he a ((mem_retained_iff.1 ha).1.trans hj).le]

/-- The innovation projection does not change the old resampled rows. -/
lemma window_resampled_init (n : PosProfile C) (E : Fin (Width n) → Row (k+1)) :
    initCol (P.resampled v n E) = P.resampled v n (initCol E) :=
  funext (resGen_init (mat := P.mat) (tr := P.tr) (X := P.paddedWith v n (fun _ => none)) E)

/-- Rank constraints at earlier instructions depend only on the projected prefix. -/
lemma restrict_init (n : PosProfile C) {E : Fin (Width n) → Row (k+1)}
    (hE : E ∈ restrict P v p q n (k+1)) : initCol E ∈ restrict P v p q n k := by
  cases q with
  | hybrid _ _ => exact Set.mem_univ _
  | restricted =>
    change rankRows P v p n (P.resampled v n E) at hE
    change rankRows P v p n (P.resampled v n (initCol E))
    rw [← window_resampled_init]
    intro j hj hz
    obtain ⟨b,hb⟩ := hE j (hj.trans (Nat.lt_succ_self k)) hz
    let X : GenX.InMap := P.paddedWith v n (fun _ => none)
    have he (a : ℕ) (ha : a ≤ k) :
        GenX.xin X (initCol (P.resampled v n E)) a = GenX.xin X (P.resampled v n E) a := by
      rw [GenX.xin, GenX.xin, dif_pos ha, dif_pos (ha.trans (Nat.le_succ k))]
      rfl
    refine ⟨b,?_⟩
    rw [he j hj.le, hb]
    exact Finset.sum_congr rfl fun a ha => by rw [he a ((mem_retained_iff.1 ha).1.trans hj).le]

/-- Prefix projection transports family rates, even for non-Borel exceptional sets. -/
lemma family_resRate_init {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {A : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)} (h : familyResRate D A) :
    familyResRate D (fun z => initCol ⁻¹' A z) := by
  apply hD.mono _ h
  intro z
  have hM := Measure.le_map_apply (μ := Limits.weightLaw (Width (D.profile z)) (k+1))
    (measurable_initCol (Width (D.profile z)) k).aemeasurable (A z)
  rwa [weightLaw_map_initCol] at hM

/-- Outer probability bounds may always be pulled back to the longer innovation prefix. -/
lemma window_resRate_init {A : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)}
    (h : resRate F A) : resRate F (fun n => initCol ⁻¹' A n) := by
  intro s
  obtain ⟨B,hB,h⟩ := h s
  refine ⟨B,hB,h.mono fun n hn => ?_⟩
  have hM := Measure.le_map_apply (μ := Limits.weightLaw (Width n) (k+1))
    (measurable_initCol (Width n) k).aemeasurable (A n)
  rw [weightLaw_map_initCol] at hM
  exact hM.trans hn

/-- Finite-horizon Borel gates suffice to make the frozen reference a probability law. -/
lemma population_probability (hB : P.jointBorel K) (hk : k ≤ K) :
    IsProbabilityMeasure (P.pop p k).law := by
  let g (a : ℕ) (u : Row a) := if a < K then P.freeze p a u else 0
  have hg (a : ℕ) : Measurable (g a) := by
    by_cases ha : a < K
    · have h := (hB.1.1 a ha).comp ((measurable_id (α := Row a)).prodMk
          (measurable_const (a := (P.pop p a).θ)))
      change Measurable (fun u : Row a => P.gate a u (P.pop p a).θ) at h
      simpa only [g,if_pos ha,Program.freeze] using h
    · simp [g, ha]
  rw [pop_law_of_frozen P p g (fun a ha => by simp [g,ha.trans_le hk])]
  exact isProbabilityMeasure_limLaw hg k

/-- The population marginal of the old coordinates is not changed by appending an innovation. -/
lemma population_map_init (hB : P.jointBorel K) (hk : k < K) :
    (P.pop p (k+1)).law.map (Fin.init : Row (k+1) → Row k) = (P.pop p k).law := by
  let g (a : ℕ) (u : Row a) := if a < K then P.freeze p a u else 0
  have hg (a : ℕ) : Measurable (g a) := by
    by_cases ha : a < K
    · have h := (hB.1.1 a ha).comp ((measurable_id (α := Row a)).prodMk
          (measurable_const (a := (P.pop p a).θ)))
      change Measurable (fun u : Row a => P.gate a u (P.pop p a).θ) at h
      simpa only [g,if_pos ha,Program.freeze] using h
    · simp [g, ha]
  have hp (j : ℕ) (hj : j ≤ K) : (P.pop p j).law = limLaw P.mat P.tr p.σ g p.γ j :=
    pop_law_of_frozen P p g (fun a ha => by simp [g,ha.trans_le hj])
  rw [hp (k+1) (Nat.succ_le_iff.2 hk), hp k hk.le]
  let μ := limLaw P.mat P.tr p.σ g p.γ k
  let step := stepRow P.mat P.tr p.σ g p.γ μ
  have hm : Measurable (Fin.init : Row (k+1) → Row k) :=
    measurable_pi_iff.2 fun j => measurable_pi_apply j.castSucc
  change (((μ.prod (gaussianReal 0 1)).map step).map Fin.init) = μ
  rw [Measure.map_map hm (measurable_stepRow hg μ)]
  have he : Fin.init ∘ step = Prod.fst := by
    funext x j
    simp [step, stepRow, Fin.init]
  rw [he, Measure.map_fst_prod, measure_univ, one_smul]

/-- Reindex the retained class coordinates when the newly appended G-var is absent from the block. -/
def classPosBeforeLast (c : C) (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c)) :
    ↑(classPos P p k c) ≃ ↑(classPos P p (k+1) c) := by
  let f (j : ↑(classPos P p k c)) : ↑(classPos P p (k+1) c) :=
    ⟨j.val.castSucc, by simpa [classPos, Program.pos] using j.property⟩
  apply Equiv.ofBijective f
  constructor
  · intro a b hab
    apply Subtype.ext
    exact Fin.castSucc_injective _ (congrArg Subtype.val hab)
  · intro a
    have ha : a.val.val < k := by
      by_contra! ha
      have he : a.val.val = k := Nat.le_antisymm (Nat.le_of_lt_succ a.val.isLt) ha
      apply h
      simpa [classPos, Program.pos, he] using a.property
    refine ⟨⟨⟨a.val,ha⟩, ?_⟩, Subtype.ext (Fin.ext rfl)⟩
    simpa [classPos, Program.pos] using a.property

/-- The coordinate transport is an isometric reindexing; polynomial growth is unchanged. -/
def carryClassPos (c : C) (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c)) :
    Row (Fintype.card ↑(classPos P p k c)) → Row (Fintype.card ↑(classPos P p (k+1) c)) :=
  fun x j => x (Fintype.equivFin _ ((classPosBeforeLast c h).symm ((Fintype.equivFin _).symm j)))

lemma pick_init_carry (c : C) (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c)) (u : Row (k+1)) :
    carryClassPos c h (pick (classPos P p k c) (Fin.init u)) = pick (classPos P p (k+1) c) u := by
  funext j
  unfold carryClassPos pick
  rw [Equiv.symm_apply_apply]
  let a := (Fintype.equivFin ↑(classPos P p (k+1) c)).symm j
  have ha := congrArg Subtype.val ((classPosBeforeLast c h).apply_symm_apply a)
  exact congrArg u ha

lemma classPosLaw_carry (hB : P.jointBorel K) (hk : k < K) (c : C)
    (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c)) :
    (classPosLaw P p k c).map (carryClassPos c h) = classPosLaw P p (k+1) c := by
  have hl : Measurable (carryClassPos c h) := measurable_pi_iff.2 fun j => measurable_pi_apply _
  have hpk : Measurable (pick (classPos P p k c)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hinit : Measurable (Fin.init : Row (k+1) → Row k) :=
    measurable_pi_iff.2 fun j => measurable_pi_apply j.castSucc
  unfold classPosLaw
  rw [← population_map_init hB hk,Measure.map_map hpk hinit,Measure.map_map hl (hpk.comp hinit)]
  congr 1
  exact funext (pick_init_carry c h)

/-- A class with no new retained coordinate inherits all its polynomial reduced rates. -/
lemma family_reducedRates_no_new_class {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {T : (j : ℕ) → (Row j → ℝ) → Prop}
    (hProj : ∀ {j l : ℕ} {f : Row l → ℝ} (A : Row j → Row l), T l f →
      (∀ u, ‖A u‖ ≤ ‖u‖) → T j (f ∘ A))
    (hB : P.jointBorel K) (hk : k < K)
    (hs : FamilyReducedRates (D := D) (P := P) (p := p) (v := v) T q k) (c : C)
    (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c))
    (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (hm : Measurable g) (hg : T _ g) (ε : ℝ) (hε : 0 < ε) :
    familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z (k+1) ∩
      {E | ε ≤ |winAvg ((D.profile z).1 c) (fun i =>
        g (pick (classPos P p (k+1) c) (familyResampled (P := P) (v := v) D z E i))) -
        ∫ u, g u ∂classPosLaw P p (k+1) c|}) := by
  let lift := carryClassPos c h
  have hl : Measurable lift := measurable_pi_iff.2 fun j => measurable_pi_apply _
  have hlo (u : Row (Fintype.card ↑(classPos P p k c))) : ‖lift u‖ ≤ ‖u‖ :=
    pi_norm_le_iff_of_nonneg (norm_nonneg u) |>.2 fun j => norm_le_pi_norm u _
  have hpoly := hProj lift hg hlo
  have hpop : (classPosLaw P p k c).map lift = classPosLaw P p (k+1) c := classPosLaw_carry hB hk c h
  have he : (∫ u, g u ∂classPosLaw P p (k+1) c) = ∫ u, g (lift u) ∂classPosLaw P p k c := by
    rw [← hpop, integral_map hl.aemeasurable hm.aestronglyMeasurable]
  have hR := family_resRate_init hD (hs c (g ∘ lift) (hm.comp hl) hpoly ε hε)
  apply hD.mono _ hR
  intro z
  apply measure_mono
  intro E hE
  refine ⟨family_restrict_init D z hE.1,?_⟩
  have hu (i : Fin (Width (D.profile z))) :
      lift (pick (classPos P p k c) (familyResampled (P := P) (v := v) D z (initCol E) i)) =
        pick (classPos P p (k+1) c) (familyResampled (P := P) (v := v) D z E i) := by
    rw [← family_resampled_init]
    exact pick_init_carry c h _
  simpa only [Set.mem_setOf_eq, Function.comp_apply, hu, ← he] using hE.2

/-- A class with no new retained coordinate inherits all its polynomial reduced rates. -/
lemma reducedRates_no_new_class (hB : P.jointBorel K) (hk : k < K)
    (hs : ReducedRates P v p F q k) (c : C)
    (h : ¬ (0 < P.pivot p k ∧ P.outputClass k = c))
    (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (hm : Measurable g) (hg : PolyBounded g) (ε : ℝ) (hε : 0 < ε) :
    resRate F (fun n => restrict P v p q n (k+1) ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i => g (pick (classPos P p (k+1) c) (P.resampled v n E i))) -
        ∫ u, g u ∂classPosLaw P p (k+1) c|}) :=
  family_reducedRates_no_new_class fixed_window_rate_algebra (fun A hf hA => hf.comp A hA) hB hk hs c h g hm hg ε hε

end TensorEngine.BorelFeedback.VarDim
