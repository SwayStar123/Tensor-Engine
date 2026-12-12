import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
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

/-- With zero cross-weight a fresh unit input appends an independent standard normal. -/
private lemma fresh_normal_step {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ}
    (P : Program C M L) (hnew : ∀ i < k, cls P.mat P.tr i ≠ cls P.mat P.tr k)
    (hgate : ∀ u, P.freeze (P.edgeScales 0) k u = 1)
    [IsProbabilityMeasure (P.pop (P.edgeScales 0) k).law] :
    let p := P.edgeScales 0
    P.pivot p k = 1 ∧ (P.pop p (k+1)).law =
      ((P.pop p k).law.prod (gaussianReal 0 1)).map
        (fun x => Fin.snoc (α := fun _ => ℝ) x.1 x.2) := by
  let p := P.edgeScales 0
  let μ := (P.pop p k).law
  let f := P.freeze p
  have hS : retained P.mat P.tr p.σ f μ (cls P.mat P.tr k) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hlt, hc, _⟩ := mem_retained_iff.1 hi
    exact hnew i hlt hc
  have hi (u : Row k) : inp p.σ f k k u = 1 := by
    rw [inp, dite_eq_left le_rfl, show f k = (fun _ => 1) from funext hgate]
    exact one_mul 1
  have hq : qStar P.mat P.tr p.σ f μ = 1 := by
    simp only [qStar, resStar, hS, Finset.sum_empty, sub_zero, hi]
    simp [μ, p]
  have hd (i : ℕ) : dStar P.mat P.tr p.σ f p.γ μ i = 0 := by
    have hg : p.γ k = 0 := rfl
    simp only [dStar, hg, zero_mul, solveMat]
    split
    · rw [show (fun _ : ↥(retained P.mat P.tr p.σ f μ (oppClass P.mat P.tr k)) => (0 : ℝ)) = 0
        from rfl, Matrix.mulVec_zero]
      rfl
    · rfl
  refine ⟨hq, ?_⟩
  rw [population_step_law]
  congr 1
  funext x
  change stepRow P.mat P.tr p.σ f p.γ μ x = _
  simp only [stepRow, meanStar, hS, Finset.sum_empty, hd, zero_mul, Finset.sum_const_zero,
    add_zero, hq, Real.sqrt_one, one_mul, zero_add]

private lemma decoder76_law (D : Decoder76) :
    let P := program76 D
    let p := P.edgeScales 0
    let N := gaussianReal 0 1
    P.pivot p 0 = 1 ∧ P.pivot p 1 = 1 ∧
      (P.pop p 2).law = (N.prod N).map (fun x => ![x.1,x.2]) := by
  let P := program76 D
  let p := P.edgeScales 0
  let N := gaussianReal 0 1
  letI : IsProbabilityMeasure (P.pop p 0).law :=
    inferInstanceAs (IsProbabilityMeasure (Measure.dirac (Fin.elim0 : Row 0)))
  obtain ⟨hq, hl⟩ := fresh_normal_step (k := 0) P (fun _ h => (Nat.not_lt_zero _ h).elim)
    (fun _ => rfl)
  let single (x : ℝ) : Row 1 := fun _ => x
  have hs : Measurable single := measurable_pi_iff.2 fun _ => measurable_id
  have h₁ : (P.pop p 1).law = N.map single := by
    rw [hl]
    have he : (fun x : Row 0 × ℝ => Fin.snoc (α := fun _ => ℝ) x.1 x.2) =
        single ∘ Prod.snd := by
      funext x i
      rw [show i = Fin.last 0 from Fin.fin_one_eq_zero i, Fin.snoc_last]
      rfl
    rw [he, ← Measure.map_map hs measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  letI : IsProbabilityMeasure (P.pop p 1).law := by
    rw [h₁]
    exact (Measure.isProbabilityMeasure_map_iff hs.aemeasurable).2 inferInstance
  have hnew : ∀ i < 1, cls P.mat P.tr i ≠ cls P.mat P.tr 1 := by
    intro i hi
    have : i = 0 := by omega
    subst i
    change (2 : Fin 4) ≠ 0
    decide
  obtain ⟨hq', hl'⟩ := fresh_normal_step P hnew (fun _ => rfl)
  refine ⟨hq, hq', ?_⟩
  have hprod := Measure.map_prod_map N N hs (measurable_id (α := ℝ))
  rw [Measure.map_id] at hprod
  rw [hl', h₁, hprod, Measure.map_map (measurable_snoc 1) (hs.prodMap measurable_id)]
  congr 1
  funext x i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · rw [Function.comp_apply, Fin.snoc_last]
    rfl
  · rw [Function.comp_apply, Fin.snoc_castSucc]
    fin_cases j
    rfl

private def decoderProj {l : ℕ} (t : Row l) : Row 2 := fun i => eg t i.val

private lemma continuous_decoderProj {l : ℕ} : Continuous (decoderProj (l := l)) := by
  refine continuous_pi fun i => ?_
  unfold decoderProj eg
  split
  · exact continuous_apply _
  · exact continuous_const

private lemma decoder76_theta (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    let p := P.edgeScales 0
    let t := (P.pop p 2).θ
    let z : Row 2 := ![∫ u, ∫ v, D.paired u v ∂gaussianReal 0 1 ∂gaussianReal 0 1, 0]
    decoderProj (prior (2 : Fin 4) t) = z ∧ decoderProj (prior (3 : Fin 4) t) = z ∧ t 2 = 0 := by
  let P := program76 D
  let p := P.edgeScales 0
  let t := (P.pop p 2).θ
  let N := gaussianReal 0 1
  let z : Row 2 := ![∫ u, ∫ v, D.paired u v ∂N ∂N, 0]
  let pair (x : ℝ × ℝ) : Row 2 := ![x.1,x.2]
  have hm : Measurable pair := by
    apply measurable_pi_iff.2
    intro i
    fin_cases i
    · exact measurable_fst
    · exact measurable_snd
  have hl : (P.pop p 2).law = (N.prod N).map pair := (decoder76_law D).2.2
  have h0 : t 0 = z 0 := by
    refine (windowPopulation_instruction (P := P) p 0 (k := 2) rfl).trans ?_
    change (∫ u : Row 2, D.paired (u 0) (u 1) ∂(P.pop p 2).law) =
      ∫ u, ∫ v, D.paired u v ∂N ∂N
    have hc : Measurable (fun u : Row 2 => (u 0, u 1)) :=
      (measurable_pi_apply 0).prodMk (measurable_pi_apply 1)
    have hf : Measurable (fun u : Row 2 => D.paired (u 0) (u 1)) := h.1.comp hc
    rw [hl, integral_map hm.aemeasurable hf.aestronglyMeasurable]
    apply integral_prod (fun x : ℝ × ℝ => D.paired x.1 x.2)
    exact Integrable.of_bound h.1.aestronglyMeasurable 1 (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (h.2.1 x.1 x.2).1]
      exact (h.2.1 x.1 x.2).2)
  have h1 : t 1 = z 1 := by
    refine (windowPopulation_instruction (P := P) p 1 (k := 2) rfl).trans ?_
    change (∫ u : Row 2, u 0 ∂(P.pop p 2).law) = 0
    rw [hl, integral_map hm.aemeasurable (measurable_pi_apply (0 : Fin 2)).aestronglyMeasurable]
    change (∫ x : ℝ × ℝ, x.1 ∂N.prod N) = 0
    have he := integral_map (μ := N.prod N) measurable_fst.aemeasurable (measurable_id (α := ℝ)).aestronglyMeasurable
    rw [Measure.map_fst_prod, measure_univ, one_smul] at he
    exact he.symm.trans integral_id_gaussianReal
  have h2 : decoderProj (prior (2 : Fin 4) t) = z := by
    funext i
    fin_cases i
    · exact h0
    · exact h1
  refine ⟨h2, ?_, ?_⟩
  · funext i
    fin_cases i
    · exact h0
    · exact h1
  · refine (windowPopulation_instruction (P := P) p 2 (k := 2) rfl).trans ?_
    change D.amplitude (decoderProj (prior (2 : Fin 4) t)) = 0
    rw [h2]
    exact h.2.2.2.2.2.1

private lemma decoder76_input (D : Decoder76) (u : Row 2) (t : Row 4) :
    (program76 D).gate 2 u t = 1 + t 2 * Real.sin (u 0 / t 3) := by
  change 1 + (if t 3 = 0 then 0 else t 2 * Real.sin (u 0 / t 3)) = _
  split
  · rename_i he
    simp [he]
  · rfl

private lemma decoder76_h1 (D : Decoder76) (μ : Measure (Row 2)) [IsProbabilityMeasure μ]
    (θ : Row 4) (hz : θ 2 = 0) :
    H1 μ θ (fun x => (program76 D).gate 2 x.1 x.2) := by
  simp only [decoder76_input]
  have hb (u : Row 2) (t : Row 4) : |t 2 * Real.sin (u 0 / t 3)| ≤ ‖t - θ‖ := by
    rw [abs_mul]
    refine (mul_le_of_le_one_right (abs_nonneg _) (Real.abs_sin_le_one _)).trans ?_
    simpa only [Pi.sub_apply, hz, sub_zero, Real.norm_eq_abs] using norm_le_pi_norm (t - θ) 2
  refine ⟨⟨by fun_prop, 1, one_pos, 2, 0, ?_⟩, 1, fun r _ => r, ?_, ∅,
    MeasurableSet.empty, measure_empty, ?_⟩
  · intro u t ht
    refine (abs_add_le _ _).trans ?_
    rw [abs_one, pow_zero, mul_one]
    linarith [hb u t]
  · refine ⟨one_pos, ⟨1, 0, fun r hr hr' => ⟨measurable_const, fun _ => ⟨hr.le, by simpa using hr'⟩⟩⟩,
      fun _ _ _ => integrable_const _, ?_⟩
    simp only [integral_const, probReal_univ, one_smul]
    exact nhdsWithin_le_nhds
  · intro r _ _ u _ t ht
    simpa only [hz, zero_mul, add_zero, add_sub_cancel_left] using (hb u t).trans ht

/-- Bounded scalar-amplitude perturbation satisfies H1 and leaves all population pivots positive. -/
lemma decoder76_population (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 := by
  let P := program76 D
  let p := P.edgeScales 0
  let N := gaussianReal 0 1
  let t := (P.pop p 2).θ
  obtain ⟨h0, h1, hl⟩ := decoder76_law D
  obtain ⟨ha, hb, hz⟩ := decoder76_theta D h
  letI : IsProbabilityMeasure (P.pop p 2).law := by
    rw [hl]
    have hm : Measurable (fun x : ℝ × ℝ => (![x.1, x.2] : Row 2)) := by
      apply measurable_pi_iff.2
      intro i
      fin_cases i
      · exact measurable_fst
      · exact measurable_snd
    exact (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have hgate (u : Row 2) : P.freeze p 2 u = 1 := by
    rw [Program.freeze, decoder76_input, hz, zero_mul, add_zero]
  have hnew : ∀ i < 2, cls P.mat P.tr i ≠ cls P.mat P.tr 2 := by
    intro i hi
    interval_cases i
    · change (2 : Fin 4) ≠ 1
      decide
    · change (0 : Fin 4) ≠ 1
      decide
  obtain ⟨h2, hl3⟩ := fresh_normal_step P hnew hgate
  have hpos : ∀ k < 3, 0 < P.pivot p k := by
    intro k hk
    interval_cases k
    · exact one_pos.trans_eq h0.symm
    · exact one_pos.trans_eq h1.symm
    · exact one_pos.trans_eq h2.symm
  have hs : P.scalarRegular p 3 := by
    refine ⟨fun _ => by exact (show 2 ≤ 3 by decide), ?_⟩
    intro j
    fin_cases j
    · trivial
    · trivial
    · change Measurable (D.amplitude ∘ decoderProj (l := 2)) ∧
        ContinuousAt (D.amplitude ∘ decoderProj) (prior (2 : Fin 4) t)
      refine ⟨h.2.2.1.comp continuous_decoderProj.measurable,
        ContinuousAt.comp ?_ continuous_decoderProj.continuousAt⟩
      rw [ha]
      exact h.2.2.2.2.2.2.2.1
    · change Measurable (D.frequency ∘ decoderProj (l := 3)) ∧
        ContinuousAt (D.frequency ∘ decoderProj) (prior (3 : Fin 4) t)
      refine ⟨h.2.2.2.1.comp continuous_decoderProj.measurable,
        ContinuousAt.comp ?_ continuous_decoderProj.continuousAt⟩
      rw [hb]
      exact h.2.2.2.2.2.2.2.2.1
  have hc : ConstantHyp P p 3 := by
    refine ⟨⟨1, fun _ => one_ne_zero, rfl⟩, hs, ⟨?_, ?_⟩, fun k hk he => ((hpos k hk).ne' he).elim⟩
    · intro k hk
      interval_cases k
      · exact h1_const _ _ 1
      · exact h1_const _ _ 1
      · exact decoder76_h1 D _ _ hz
    · intro j
      fin_cases j
      · change H1 (P.pop p 2).law t (fun x => D.paired (x.1 0) (x.1 1))
        refine h1_parameterFree (h.1.comp ((measurable_pi_apply 0).prodMk (measurable_pi_apply 1)))
          ⟨1, 0, fun u => ?_⟩ _ _
        simpa only [Function.comp_apply, pow_zero, mul_one, abs_of_nonneg (h.2.1 (u 0) (u 1)).1] using (h.2.1 (u 0) (u 1)).2
      · change H1 (P.pop p 2).law t (fun x => x.1 0)
        exact h1_parameterFree (measurable_pi_apply 0) (by simpa [eg] using (polyBounded_eg (k := 2) 0)) _ _
      · trivial
      · trivial
  refine ⟨constant_to_exact hc ?_, hpos, ?_⟩
  · change H1 (P.pop p 3).law (P.pop p 3).θ (fun x => x.1 2)
    exact h1_parameterFree (measurable_pi_apply 2) (by simpa [eg] using (polyBounded_eg (k := 3) 2)) _ _
  · change (∫ u : Row 3, u (Fin.last 2) ∂(P.pop p 3).law) = 0
    rw [hl3, integral_map (measurable_snoc 2).aemeasurable (measurable_pi_apply (Fin.last 2)).aestronglyMeasurable]
    simp only [Fin.snoc_last]
    have he := integral_map (μ := (P.pop p 2).law.prod N) (φ := Prod.snd) measurable_snd.aemeasurable
      (measurable_id (α := ℝ)).aestronglyMeasurable
    rw [Measure.map_snd_prod, measure_univ, one_smul] at he
    exact he.symm.trans integral_id_gaussianReal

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
