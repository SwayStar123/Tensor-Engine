import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.BorelFeedback.VarDim.Necessity
import TensorEngine.Proofs.BorelFeedback.VarDim.RankRestricted
import TensorEngine.Proofs.BorelFeedback.Counterexamples

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- A two-class profile with class-zero width a and class-one width b. -/
def twoWidths (a b : ℕ) : PosProfile (Fin 2) :=
  ⟨![a+1,b+1], fun i => by fin_cases i <;> simp⟩

/-- CE 6A approaches the endpoint (2,1) from within the box. -/
def profile6A (j : ℕ) := twoWidths (2*j+2) (j+1)

/-- CE 6B approaches the pivot change ρ = 3/2 from above. -/
def profile6B (j : ℕ) := twoWidths (2*j+1) (3*j+3)

/-- The CE 6B gate which turns off on the critical population ratio. -/
def criticalGate (z m : ℝ) : ℝ :=
  if m ≠ 3/2 ∧ |m-3/2|⁻¹ < z then 1 else 0

/-- Signed Hölder gate in the second multiply by the independent matrix. -/
def signedPower (α x : ℝ) : ℝ := Real.sign x * |x| ^ α

/-- Two matrices: A1, Aᵀg¹, B threshold(g²,m), Bᵀ signedPower(g³). -/
def program6B (α : ℝ) : Program (Fin 2) 2 1 where
  mat k := if k < 2 then 0 else 1
  tr k := decide (k = 1 ∨ k = 3)
  source _ := 0
  target _ := 1
  time _ := 2
  ordered := fun _ _ _ => le_rfl
  scalar _ := .moment fun x => x.1 1
  momentClass _ := 0
  φ k x :=
    if k = 0 then 1
    else if k = 1 then eg x.1 0
    else if h : k = 2 then criticalGate (eg x.1 1) (x.2 ⟨0, h.ge⟩)
    else if k = 3 then signedPower α (eg x.1 2)
    else 0

/-- The q-degree observable on the last transpose. -/
def test6B (q : ℝ) (x : Row 4 × Row 1) : ℝ := |x.1 3| ^ q

/-- Boundary C3: the fifth column changes its residual direction as the sample mean crosses 1/2. -/
def program6A (Φ : Row 3 → ℝ) : Program (Fin 2) 3 4 where
  mat k := if k < 2 then 0 else if k = 2 then 2 else 1
  source _ := 0
  target _ := 1
  tr k := decide (k = 1 ∨ k = 2)
  time j := if j = 0 then 2 else 5
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  momentClass j := if j = 0 then 0 else 1
  scalar j :=
    if j = 0 then .moment (fun x => eg x.1 1)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 3))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 4))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ k x :=
    if k = 1 then eg x.1 0
    else if h : k = 4 then
      let m := x.2 ⟨0, by simp [h]⟩
      1 + max (1/2-m) 0 * eg x.1 1 + max (m-1/2) 0 * eg x.1 2
    else if h : k = 5 then (1 + x.2 ⟨3, by simp [h]⟩) * eg x.1 1
    else 1

/-- The final column is steered into the fixed null selector set. -/
def test6A (q : ℕ ≃ ℚ) (x : Row 6 × Row 4) : ℝ :=
  if x.1 5 ∈ selectorTarget q then 1 else 0

/-- P446's multiset decoder and selector produce a Borel map flat at the population scalar locus. -/
lemma boundary_c3_decoder :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      Measurable Φ ∧ (∀ t, |Φ t| ≤ 1/2) ∧
      (∀ r ∈ ratioBox (C := Fin 2) 2,
        (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
          ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) ∧
      ∀ᶠ j in atTop, let n := profile6A j
        (1/3 : ℝ≥0∞) ≤ matsLaw 3 (Width n)
          {W | 1 ≤ |(program6A Φ).average .source n 1 (test6A q) W|} := by
  sorry

/-- Positive population pivots away from the endpoint and continuous scalar/observable centres. -/
lemma boundary_c3_population (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ)
    (h : ∀ r ∈ ratioBox (C := Fin 2) 2,
      (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
        ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    let P := program6A Φ
    let f := test6A q
    (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
    ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
    (∀ j, let n := profile6A j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) := by
  sorry

/-- CE 6A: the moving rank event can be universal on the bad schedule even with continuous zero centre. -/
theorem vardim_counterexample_6A :
    ∃ (P : Program (Fin 2) 3 4) (f : Row 6 × Row 4 → ℝ) (ε : ℝ) (η : ℝ≥0∞),
      0 < ε ∧ 0 < η ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
      ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
      (∀ j, let n := profile6A j
        n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) ∧
      (∀ᶠ j in atTop, let n := profile6A j
        η ≤ matsLaw 3 (Width n) {W | ε ≤ |P.average .source n 1 f W|}) := by
  obtain ⟨q, Φ, _, _, h, ht⟩ := boundary_c3_decoder
  obtain ⟨hp, hc, hr⟩ := boundary_c3_population q Φ h
  exact ⟨program6A Φ, test6A q, 1, 1/3, one_pos, ENNReal.div_pos one_ne_zero (by norm_num), hp, hc, hr, ht⟩

/-- At each ratio the threshold has an H-cont envelope; the zero-coordinate bound is global near the scalar. -/
def SpikeAdmissible (α q : ℝ) : Prop :=
  let P := program6B α
  let f := test6B q
  ∀ r ∈ ratioBox 2,
      (∀ k < 4, HCont 1 (P.pop (P.balanced r) k).law (P.pop (P.balanced r) k).θ
        (fun x => P.gate k x.1 x.2)) ∧
      HCont 2 (P.pop (P.balanced r) 2).law (P.pop (P.balanced r) 2).θ
        (fun x => x.1 1) ∧
      HCont ⌈q⌉₊ (P.pop (P.balanced r) 4).law (P.pop (P.balanced r) 4).θ (P.classTest 0 f) ∧
      RestrictedHyp P (P.balanced r) 4 ∧ P.zeroOsc (P.balanced r) (P.classTest 0 f)

/-- Conditional Gaussian envelopes at and away from the critical threshold. -/
lemma spike_admissible (q : ℝ) (hq : 2 < q) : SpikeAdmissible ((q-2)/(2*q)) q := by
  sorry

/-- The population spike has probability p and height proportional to p^((α-1)/2). -/
lemma spike_population (q : ℝ) (hq : 2 < q) :
    let P := program6B ((q-2)/(2*q))
    let f := test6B q
    P.realLimit (P.balanced ![1,3/2]) 0 f = 0 ∧
    Tendsto (fun j => P.realLimit (P.balanced (minimumRatios (profile6B j).1)) 0 f) atTop atTop ∧
    (∀ j, let n := profile6B j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 4 = Set.univ) := by
  sorry

/-- Chebyshev and Gaussian/chi-square tails put every finite row below the critical activation threshold. -/
lemma spike_finite_off (q : ℝ) (hq : 2 < q) :
    let P := program6B ((q-2)/(2*q))
    let f := test6B q
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | P.average .source n 0 f W = 0}) atTop (𝓝 1) := by
  sorry

/-- CE 6B: for every q > 2, a linearly bounded gate and degree-q test give blow-up only in the box claim. -/
theorem vardim_counterexample_6B (q : ℝ) (hq : 2 < q) :
    let α := (q-2)/(2*q)
    let P := program6B α
    let f := test6B q
    SpikeAdmissible α q ∧
    P.realLimit (P.balanced ![1,3/2]) 0 f = 0 ∧
    Tendsto (fun j => P.realLimit (P.balanced (minimumRatios (profile6B j).1)) 0 f) atTop atTop ∧
    (∀ j, let n := profile6B j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 4 = Set.univ) ∧
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | P.average .source n 0 f W = 0}) atTop (𝓝 1) := by
  obtain ⟨h₀, hb, hr⟩ := spike_population q hq
  exact ⟨spike_admissible q hq, h₀, hb, hr, spike_finite_off q hq⟩

/-- CE 7.6 square-vs-linear profile (classes c=0 and d=1). -/
def profile76 (j : ℕ) := twoWidths ((j+1)^2-1) j

/-- The paired encoder, amplitude and frequency are the only nonexplicit kernels in CE 7.6. -/
structure Decoder76 where
  paired : ℝ → ℝ → ℝ
  amplitude : Row 2 → ℝ
  frequency : Row 2 → ℝ

/-- The last G-input reads only the independent noise G-var directly, and reads the reused matrix via scalars. -/
def program76 (D : Decoder76) : Program (Fin 2) 2 4 where
  mat k := if k = 0 then 1 else 0
  tr k := decide (k = 2)
  source _ := 1
  target _ := 0
  time _ := 2
  ordered := fun _ _ _ => le_rfl
  momentClass _ := 0
  scalar j :=
    if j = 0 then .moment (fun x => D.paired (x.1 0) (x.1 1))
    else if j = 1 then .moment (fun x => x.1 0)
    else if j = 2 then .map (fun t => D.amplitude (fun i => eg t i.val))
    else .map (fun t => D.frequency (fun i => eg t i.val))
  φ k x := if h : k = 2 then
    let a := x.2 ⟨2, h.ge⟩
    let b := x.2 ⟨3, h.ge⟩
    1 + (if b = 0 then 0 else a * Real.sin (eg x.1 0 / b))
    else 1

/-- Moments of the paired encoder and the independent noise mean at a finite Gaussian sample. -/
def decoderInput76 (D : Decoder76) {n : ℕ} (u v : Row n) : Row 2 :=
  ![winAvg n (fun i => D.paired (u i) (v i)), winAvg n u]

/-- The scalar gate is locally continuous at its frozen pair, but can align sines with every sample sign. -/
def GoodDecoder76 (D : Decoder76) : Prop :=
  Measurable (fun uv : ℝ × ℝ => D.paired uv.1 uv.2) ∧
  (∀ u v, 0 ≤ D.paired u v ∧ D.paired u v ≤ 1) ∧
  Measurable D.amplitude ∧ Measurable D.frequency ∧
  (∀ t, 0 ≤ D.amplitude t ∧ D.amplitude t ≤ 1 ∧ 0 ≤ D.frequency t ∧ D.frequency t ≤ 1) ∧
  let t₀ : Row 2 := ![∫ u, ∫ v, D.paired u v ∂gaussianReal 0 1 ∂gaussianReal 0 1, 0]
  D.amplitude t₀ = 0 ∧ D.frequency t₀ = 0 ∧ ContinuousAt D.amplitude t₀ ∧ ContinuousAt D.frequency t₀ ∧
    ∀ n : ℕ, 1 ≤ n → ∀ᵐ uv ∂(stdPi n).prod (stdPi n),
      |(decoderInput76 D uv.1 uv.2) 1| > (2 : ℝ)⁻¹ ^ n →
      let t := decoderInput76 D uv.1 uv.2
      D.amplitude t = (Real.log (n+2))⁻¹ ∧ 0 < D.frequency t ∧
        ∀ i, Real.sin (uv.1 i / D.frequency t) * Real.sign (uv.2 i) > 1/2

/-- Multiset decoding of interleaved binary pairs and Kronecker density give the sign alignment. -/
lemma decoder76_exists : ∃ D : Decoder76, GoodDecoder76 D := by
  sorry

/-- The G-only graph has no refocusing trees despite feedback through the scalar DAG. -/
lemma decoder76_usage (D : Decoder76) :
    ∃ U : Usage (Fin 2) 2,
      let P := program76 D
      U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
      U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
      U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
      (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
      (∀ k < 3, ∀ (u v : Row k) (t : Row 4),
        (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) := by
  let P := program76 D
  let U : Usage (Fin 2) 2 :=
    { skeleton :=
        { mat := P.mat
          tr := P.tr
          source := P.source
          target := P.target
          time := Fin.elim0
          ordered := fun i => i.elim0
          scalar := fun i => i.elim0
          momentClass := Fin.elim0
          φ := fun _ _ => 0 }
      reads := fun j => if j = 2 then {0} else ∅
      causal := by
        intro j i hi
        by_cases hj : j = 2
        · subst j
          have hi₀ : i = 0 := by simpa using hi
          subst i
          exact ⟨by decide, rfl⟩
        · simp [hj] at hi }
  have hreads {a b : ℕ} (h : a ∈ U.reads b) : a = 0 ∧ b = 2 := by
    by_cases hb : b = 2
    · exact ⟨by simpa [U, hb] using h, hb⟩
    · simp [U, hb] at h
  refine ⟨U, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro k _ r hr
    refine ⟨fun T => ?_⟩
    cases T with
    | leaf h =>
      obtain ⟨rfl, rfl⟩ := hreads h
      have hne : cls U.skeleton.mat U.skeleton.tr 0 ≠
          oppClass U.skeleton.mat U.skeleton.tr 2 := by
        change cls (program76 D).mat (program76 D).tr 0 ≠
          oppClass (program76 D).mat (program76 D).tr 2
        simp [program76, cls, oppClass, fClass]
      exact hne hr.2
    | node h hs _ _ =>
      exact (Nat.not_lt_zero _) ((hreads h).1 ▸ hs.1)
  · intro k _ u v t h
    by_cases hk : k = 2
    · subst k
      have h0 := h (0 : Fin 2) (by simp [U])
      simpa [P, Program.gate, TensorEngine.BorelFeedback.Program.input, program76, eg,
        Program.mask, Program.outputClass, Program.inputClass, h0]
    · simp [P, Program.gate, TensorEngine.BorelFeedback.Program.input, program76, hk]

/-- Bounded scalar-amplitude perturbation satisfies H1 and leaves all population pivots positive. -/
lemma decoder76_population (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 := by
  sorry

/-- The cross correction dominates a diverging active-window absolute Gaussian mean. -/
lemma decoder76_drift (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : Row 3 × Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
      (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | ε ≤
          |P.average .input n 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0)) := by
  sorry

/-- CE 7.6: feedback can hide the opposite read in moment scalars although it is absent from the G-only graph. -/
theorem vardim_counterexample_76 :
    ∃ (P : Program (Fin 2) 2 4) (U : Usage (Fin 2) 2),
      U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
      U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
      U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
      (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
      (∀ k < 3, ∀ (u v : Row k) (t : Row 4),
        (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 ∧
      (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : Row 3 × Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
      (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | ε ≤
          |P.average .input n 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0)) := by
  obtain ⟨D, hD⟩ := decoder76_exists
  obtain ⟨U, hm, ht, hs, hd, hg₀, hg₁, hg₂, hopp, hread⟩ := decoder76_usage D
  obtain ⟨hpop, hpos, hz⟩ := decoder76_population D hD
  obtain ⟨hr, hb⟩ := decoder76_drift D hD
  exact ⟨program76 D, U, hm, ht, hs, hd, hg₀, hg₁, hg₂, hopp, hread, hpop, hpos, hz, hr, hb⟩

end TensorEngine.BorelFeedback.VarDim
