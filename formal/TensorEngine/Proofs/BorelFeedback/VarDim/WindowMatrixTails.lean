import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Pull back a Borel terminal event on the same family of matrix and innovation arrays. -/
lemma family_measure_terminal (D : WindowFamily C L) (hB : P.jointBorel K) (q : StagePolicy L)
    (c : C) {f : Row K × Row L → ℝ} (hf : Measurable (P.classTest c f))
    (z : D.Index) (ε : ℝ) :
    let n := D.profile z
    let run := familyRun (P := P) (v := v) D z K
    let res := familyResampled (P := P) (v := v) D z (k := K)
    let R (G : Fin (Width n) → Row K) := match q with
      | .restricted => familyRankRows (P := P) (p := p) (v := v) D z G
      | .hybrid _ _ => True
    let a (G : Fin (Width n) → Row K) := winAvg (n.1 c) fun i =>
      f (P.mask c (G i), P.scalarsWith n (D.seed z) G)
    let b (G : Fin (Width n) → Row K) := ‖P.scalarsWith n (D.seed z) G - (P.pop p K).θ‖
    matsLaw M (Width n) {W | R (run W) ∧
      (ε ≤ |a (run W) - P.realLimit p c f| ∨ ε ≤ b (run W))} ≤
    (Limits.weightLaw (Width n) K) (familyRestrict (P := P) (p := p) (v := v) D q z K ∩
      {E | ε ≤ |a (res E) - P.realLimit p c f|}) +
    (Limits.weightLaw (Width n) K) (familyRestrict (P := P) (p := p) (v := v) D q z K ∩
      {E | ε ≤ b (res E)}) := by
  dsimp only
  let n := D.profile z
  let run := familyRun (P := P) (v := v) D z K
  let res := familyResampled (P := P) (v := v) D z (k := K)
  let R : Set (Fin (Width n) → Row K) :=
    match q with
    | .restricted => {G | familyRankRows (P := P) (p := p) (v := v) D z G}
    | .hybrid _ _ => Set.univ
  have hR : MeasurableSet R := by
    cases q with
    | restricted => exact measurableSet_family_rankRows D hB le_rfl z
    | hybrid _ _ => exact MeasurableSet.univ
  let a (G : Fin (Width n) → Row K) : ℝ :=
    winAvg (n.1 c) fun i => f (P.mask c (G i), P.scalarsWith n (D.seed z) G)
  let b (G : Fin (Width n) → Row K) : ℝ := ‖P.scalarsWith n (D.seed z) G - (P.pop p K).θ‖
  let H : Set (Fin (Width n) → Row K) := R ∩ {G | ε ≤ |a G - P.realLimit p c f| ∨ ε ≤ b G}
  have ht := measurable_window_scalars_with hB n (D.seed z) (Width n) K
  have ha : Measurable a := by
    apply measurable_winAvg
    intro i
    exact hf.comp ((measurable_pi_apply i).prodMk ht)
  have hb : Measurable b := (ht.sub measurable_const).norm
  have hH : MeasurableSet H :=
    hR.inter ((measurableSet_le measurable_const (ha.sub measurable_const).abs).union
        (measurableSet_le measurable_const hb))
  have hW : {W | run W ∈ R ∧ (ε ≤ |a (run W)-P.realLimit p c f| ∨ ε ≤ b (run W))} = run ⁻¹' H := rfl
  have hE : res ⁻¹' H =
      (familyRestrict (P := P) (p := p) (v := v) D q z K ∩ {E | ε ≤ |a (res E) - P.realLimit p c f|}) ∪
        (familyRestrict (P := P) (p := p) (v := v) D q z K ∩ {E | ε ≤ b (res E)}) := by
    ext E
    cases q <;> exact and_or_left
  have hm : Measurable res := by
    unfold res familyResampled
    rw [← clip_resampling P.mat P.tr (P.paddedWith v n (D.seed z)) K (Width n) K le_rfl]
    exact GenX.measurable_resGen P.mat P.tr _ (measurable_clip_padded_with (v := v) hB n (D.seed z)) K
  have he : matsLaw M (Width n) {W | run W ∈ R ∧
      (ε ≤ |a (run W) - P.realLimit p c f| ∨ ε ≤ b (run W))} ≤
      Limits.weightLaw (Width n) K (familyRestrict (P := P) (p := p) (v := v) D q z K ∩
        {E | ε ≤ |a (res E)-P.realLimit p c f|}) +
      Limits.weightLaw (Width n) K (familyRestrict (P := P) (p := p) (v := v) D q z K ∩
        {E | ε ≤ b (res E)}) := by
    rw [hW, ← Measure.map_apply (measurable_family_run (v := v) D hB le_rfl z) hH,
      family_resampled_law D hB le_rfl z, Measure.map_apply hm hH, hE]
    exact measure_union_le (μ := Limits.weightLaw (Width n) K) _ _
  cases q <;> exact he

/-- Matrix tails at one reference population for any empirical seed family. -/
def FamilyMatrixTails (D : WindowFamily C L) (q : StagePolicy L) (c : C) (f : Row K × Row L → ℝ) : Prop :=
  ∀ ε > (0 : ℝ), D.rate fun z =>
    let n := D.profile z
    let G (W : Draw M n) := familyRun (P := P) (v := v) D z K W
    let t (W : Draw M n) := P.scalarsWith n (D.seed z) (G W)
    matsLaw M (Width n) {W |
      (match q with
      | .restricted => familyRankRows (P := P) (p := p) (v := v) D z (G W)
      | .hybrid _ _ => True) ∧
      (ε ≤ |winAvg (n.1 c) (fun i => f (P.mask c (G W i),t W)) - P.realLimit p c f| ∨
        ε ≤ ‖t W - (P.pop p K).θ‖)}

/-- Resampling-to-matrix assembly is uniform whenever the two input rates are;
    it never needs a second prefix induction or a compactness hypothesis. -/
lemma family_matrix_terminal_rate {D : WindowFamily C L} (hD : Rate.RateClosed D.rate)
    (hB : P.jointBorel K) (c : C) {f : Row K × Row L → ℝ}
    (hf : Measurable (P.classTest c f))
    (hR : FamilyTerminalRows (P := P) (v := v) (p := p) D q c f)
    (hS : FamilyScalarRates (D := D) P v p q K) :
    FamilyMatrixTails (P := P) (p := p) (v := v) D q c f := by
  intro ε hε
  exact hD.mono (fun z => family_measure_terminal (p := p) (v := v) D hB q c hf z ε)
    (hD.add (hR ε hε) (hS ε hε))

end TensorEngine.BorelFeedback.VarDim
