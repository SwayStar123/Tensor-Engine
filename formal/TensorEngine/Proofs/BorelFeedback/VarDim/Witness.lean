import TensorEngine.Proofs.BorelFeedback.VarDim.ReorderingWitness
import TensorEngine.Proofs.BorelFeedback.VarDim.Companion
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.Counterexamples

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Reuse C1's scalar block and first gates in a rectangular lift of the exact witness. -/
def rectWitness : Program (Fin 2) 1 1 where
  toProgram := {BorelFeedback.c1 with
    tr := fun k => decide (k = 2)
    φ := fun k x => if h : 2 ≤ k then
      (1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩) * eg x.1 0 else BorelFeedback.c1.φ k x}
  source _ := 0
  target _ := 1
  momentClass _ := 1

/-- Reuse C1b's scalar block, with a dead reuse followed by a fresh rectangular read. -/
def rectDeadWitness : Program (Fin 2) 2 1 where
  toProgram := {BorelFeedback.c1b with
    mat := fun k => if k < 2 then 0 else 1
    φ := fun k x => if h : 1 ≤ k then
      if k = 1 then 1 + x.2 ⟨0,h⟩ * eg x.1 0 else eg x.1 0 + eg x.1 1
      else BorelFeedback.c1b.φ k x}
  source _ := 0
  target m := if m = 0 then 0 else 1
  momentClass _ := 0

/-- The repaired hybrid witness has a genuine dead step, not just an exact partition. -/
lemma instance_dead_hybrid :
    ∀ r ∈ ratioBox 2,
    let p := rectDeadWitness.balanced r
    ∃ b, ExactCore rectDeadWitness p 3 {1} b ∧
      rectDeadWitness.integrands (fun _ => rectDeadWitness.osc p {1} b) 3 ∧
      rectDeadWitness.osc p {1} b (rectDeadWitness.classTest 1 (fun x : Row 3 × Row 1 => x.1 2)) ∧
      rectDeadWitness.pivot p 1 = 0 ∧ 0 < rectDeadWitness.pivot p 2 := by
  sorry

/-- The forward variant multiplies the third constant vector by a feedback scalar. -/
def controlledWitness : Program (Fin 2) 1 1 :=
  {rectWitness with toProgram := {rectWitness.toProgram with
    tr := fun _ => false
    φ := fun k x => if h : 2 ≤ k then 1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩ else 1}}

abbrev rectTest : Row 3 × Row 1 → ℝ := (fun x : Row 3 × Row 1 => x.1 2)

/-- Positive/zero/positive pivots make the exact, restricted, hybrid, and rank-free instances nonvacuous. -/
lemma instance_balanced_feedback :
    ∀ r ∈ ratioBox 2,
    let p := rectWitness.balanced r
    ExactHyp rectWitness p 3 0 rectTest ∧ HybridHyp rectWitness p 3 0 rectTest ∧
    ConstantHyp rectWitness p 3 ∧ RestrictedHyp rectWitness p 3 ∧
    rectWitness.zeroOsc p (rectWitness.classTest 0 rectTest) ∧ RankFreeHyp rectWitness p 3 0 rectTest ∧
    0 < rectWitness.pivot p 0 ∧ rectWitness.pivot p 1 = 0 ∧ 0 < rectWitness.pivot p 2 := by
  sorry

/-- The duplicate first input persists exactly, so the rank events have full mass on a genuine box. -/
lemma instance_box_rank :
    ConstantZeros rectWitness 3 2 ∧
    (∀ n, rectWitness.rankEvent (rectWitness.balanced 1) .source n 3 = Set.univ) ∧
    DominatesLocally rectWitness (allDraws 1) 3 2 ∧ FloorNonvanishing (C := Fin 2) (allDraws 1) 2 := by
  sorry

/-- The forward controlled instance has scalar feedback rather than just a frozen Gaussian column. -/
lemma instance_controlled :
    CtrlHyp controlledWitness 1 rectTest unitScales ∧ (∀ k < 3, controlledWitness.tr k = false) ∧
    0 < controlledWitness.pivot unitScales 0 ∧ controlledWitness.globalPoly 3 := by
  sorry

/-- Freeze the rectangular exact witness to get an explicitly nonzero moment-free instance. -/
abbrev momentFreeWitness := rectWitness.frozen (rectWitness.balanced 1)

/-- The same frozen gates certify the positive and zero pivots in the two-scale null theorem. -/
lemma instance_momentfree :
    MomentFreeRegular momentFreeWitness ∧
    0 < momentFreeWitness.pivot unitScales 0 ∧ momentFreeWitness.pivot unitScales 1 = 0 := by
  let P := momentFreeWitness
  let f := P.freeze unitScales
  have hgate (k : ℕ) (u : Row k) :
      P.gate k u 0 =
        if 2 ≤ k then (1 + (rectWitness.pop (rectWitness.balanced 1) k).θ 0) *
          eg (rectWitness.mask (rectWitness.inputClass k) (P.mask (P.inputClass k) u)) 0
        else 1 := by
    change rectWitness.gate k (P.mask (P.inputClass k) u) ((rectWitness.pop (rectWitness.balanced 1) k).θ) = _
    unfold Program.gate BorelFeedback.Program.input
    by_cases hk : 2 ≤ k
    · simp [rectWitness, hk]
    · simp [rectWitness, hk, BorelFeedback.c1]
  have hmask {j : ℕ} (Q : Program (Fin 2) 1 j) (a : Fin 2) (k : ℕ) :
      Measurable (Q.mask a : Row k → Row k) := by
    apply measurable_pi_iff.2
    intro i
    change Measurable fun u : Row k => if Q.outputClass i = a then u i else (0 : ℝ)
    split_ifs
    · exact measurable_pi_apply i
    · exact measurable_const
  have hnorm {j k : ℕ} (Q : Program (Fin 2) 1 j) (a : Fin 2) (u : Row k) :
      ‖Q.mask a u‖ ≤ ‖u‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => ?_
    change ‖(if Q.outputClass i = a then u i else (0 : ℝ))‖ ≤ ‖u‖
    split_ifs
    · exact norm_le_pi_norm u i
    · simp
  have hm (k : ℕ) : Measurable (fun u => P.gate k u 0) := by
    simp only [hgate]
    split_ifs
    · exact measurable_const.mul ((measurable_eg k 0).comp
        ((hmask rectWitness (rectWitness.inputClass k) k).comp (hmask P (P.inputClass k) k)))
    · exact measurable_const
  have hb (k : ℕ) : PolyBounded (fun u => P.gate k u 0) := by
    by_cases hk : 2 ≤ k
    · let a : ℝ := 1 + (rectWitness.pop (rectWitness.balanced 1) k).θ 0
      refine ⟨|a|, 1, fun u => ?_⟩
      change |P.gate k u 0| ≤ |a| * (1 + ‖u‖) ^ 1
      rw [hgate, if_pos hk, abs_mul, pow_one]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg a)
      have h : |eg (rectWitness.mask (rectWitness.inputClass k) (P.mask (P.inputClass k) u)) 0| ≤ ‖u‖ := by
        unfold eg
        split_ifs with hz
        · exact (by simpa [Real.norm_eq_abs] using
            norm_le_pi_norm (rectWitness.mask (rectWitness.inputClass k) (P.mask (P.inputClass k) u)) ⟨0, hz⟩ :
            |rectWitness.mask (rectWitness.inputClass k) (P.mask (P.inputClass k) u) ⟨0, hz⟩| ≤
            ‖rectWitness.mask (rectWitness.inputClass k) (P.mask (P.inputClass k) u)‖).trans
            ((hnorm rectWitness _ _).trans (hnorm P _ _))
        · simp
      linarith
    · refine ⟨1, 0, fun u => ?_⟩
      change |P.gate k u 0| ≤ 1 * (1 + ‖u‖) ^ 0
      rw [hgate, if_neg hk, abs_one, pow_zero, mul_one]
  have hf (k : ℕ) : f k = fun u => P.gate k u 0 := by
    funext u
    change P.gate k u (P.pop unitScales k).θ = P.gate k u 0
    rw [Subsingleton.elim (P.pop unitScales k).θ 0]
  have h0 (u : Row 0) : f 0 u = 1 := by
    rw [hf]
    exact (hgate 0 u).trans (if_neg (by decide))
  have h1 (u : Row 1) : f 1 u = 1 := by
    rw [hf]
    exact (hgate 1 u).trans (if_neg (by decide))
  have hp0 : P.pivot unitScales 0 = 1 := by
    change qStar P.mat P.tr unitScales.σ f (Measure.dirac Fin.elim0) = 1
    simp only [qStar, resStar, retained, Finset.range_zero, Finset.filter_empty, Finset.sum_empty, sub_zero]
    simp [inp, unitScales, h0]
  refine ⟨⟨hm, hb⟩, by rw [hp0]; exact one_pos, ?_⟩
  let ν := (P.pop unitScales 1).law
  have hf_meas (k : ℕ) : Measurable (f k) := by rw [hf]; exact hm k
  have hν : ν = limLaw P.mat P.tr unitScales.σ f unitScales.γ 1 :=
    pop_law_of_frozen P _ f (fun _ _ => rfl)
  letI : IsProbabilityMeasure ν := by
    rw [hν]
    exact isProbabilityMeasure_limLaw hf_meas 1
  let Γ := popGram unitScales.σ f ν
  have hΓ₀ : Γ 0 0 = 1 := by simp [Γ, popGram, inp, unitScales, h0]
  have hΓ₁ : Γ 0 1 = 1 := by simp [Γ, popGram, inp, unitScales, h0, h1]
  have hpiv : cholRec (cls P.mat P.tr) Γ 0 0 = 1 := by
    rw [cholRec]
    simp [hΓ₀]
  have hs : retained P.mat P.tr unitScales.σ f ν (cls P.mat P.tr 1) = {0} := by
    have hc : cls P.mat P.tr 0 = cls P.mat P.tr 1 := rfl
    ext j
    simp only [retained, Finset.mem_filter, Finset.mem_range, Finset.mem_singleton]
    constructor
    · exact fun h => by omega
    · rintro rfl
      exact ⟨by decide, hc, by change cholRec (cls P.mat P.tr) Γ 0 0 ≠ 0; simp [hpiv]⟩
  have hgram : gramMat Γ {0} = 1 := by
    ext i j
    have hi := Finset.mem_singleton.1 i.2
    have hj := Finset.mem_singleton.1 j.2
    have heq : i = j := Subtype.ext (hi.trans hj.symm)
    subst j
    simp [gramMat, hi, hΓ₀]
  have hc : cStar P.mat P.tr unitScales.σ f ν 0 = 1 := by
    rw [cStar, hs]
    change solveMat Γ {0} (fun j => Γ j 1) 0 = 1
    rw [solveMat, dite_eq_left (mem_singleton_self 0), hgram, inv_one, Matrix.one_mulVec]
    exact hΓ₁
  change qStar P.mat P.tr unitScales.σ f ν = 0
  simp only [qStar, resStar, hs, Finset.sum_singleton, hc, one_mul]
  simp [inp, unitScales, h0, h1]

/-- Both Convention-II box hypotheses are satisfied by the rectangular Gaussian feedback witness. -/
lemma instance_directed_feedback :
    (∀ g ∈ gammaBox (rectWitness.steinEdges 3) 2,
      ExactHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest ∧
      ConstantHyp rectWitness (rectWitness.edgeScales g) 3) ∧
    ∀ g ∈ gammaBox (rectWitness.allEdges 3) 2,
      RankFreeHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest := by
  sorry

/-- The directed companion of a forward/transpose pair has an actual vanishing-variance boundary. -/
lemma instance_companion :
    (∀ σ ∈ sigmaBox rectWitness 3 2, CompanionHyp rectWitness 0 rectTest σ) ∧
    ((0 : Fin 1 → ℝ) ∈ sigmaBox rectWitness 3 2) := by
  sorry

/-- A seeded Gaussian column whose scale actually uses the deterministic initial scalar. -/
def seededWitness : Program (Fin 2) 1 1 :=
  {controlledWitness with toProgram := {controlledWitness.toProgram with
    time := fun _ => 0
    ordered := fun _ _ _ => le_rfl
    scalar := fun _ => .map fun _ => 1
    φ := fun _ x => x.2 ⟨0, Nat.zero_le _⟩}}

private lemma h1_parameter {k l : ℕ} (μ : Measure (Row k)) [IsProbabilityMeasure μ]
    (θ : Row l) (i : Fin l) : H1 μ θ (fun x => x.2 i) := by
  have hdiff (t : Row l) : |t i - θ i| ≤ ‖t - θ‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (t - θ) i
  refine ⟨⟨(measurable_pi_apply i).comp measurable_snd, 1, one_pos, 1 + |θ i|, 0, ?_⟩,
    1, fun r _ => r, ?_, ∅, MeasurableSet.empty, measure_empty, ?_⟩
  · intro u t ht
    rw [pow_zero, mul_one]
    simpa only [sub_zero] using (abs_sub_le (t i) (θ i) 0).trans
      (add_le_add ((hdiff t).trans ht) le_rfl)
  · refine ⟨one_pos, ⟨1, 0, fun r hr hr' => ⟨measurable_const, fun _ => ⟨hr.le, by simpa using hr'⟩⟩⟩,
      fun _ _ _ => integrable_const _, ?_⟩
    simp only [integral_const, probReal_univ, one_smul]
    exact nhdsWithin_le_nhds
  · exact fun _ _ _ _ _ t ht => (hdiff t).trans ht

lemma instance_initial_scalars :
    let η := fun n : PosProfile (Fin 2) => fun _ : Fin 1 => some (1 + (minDim n.1 : ℝ)⁻¹)
    let p := unitScales
    let F := comap (fun n : PosProfile (Fin 2) => minDim n.1) atTop
    InitialScalars seededWitness η (fun _ => some 1) F ∧ ActiveLimits seededWitness .input p F 1 ∧
      ExactHyp (seededWitness.seeded (fun _ => some 1)) p 1 1 (fun x => x.1 0) ∧
      0 < (seededWitness.seeded (fun _ => some 1)).pivot p 0 := by
  let Q := seededWitness.seeded (fun _ => some 1)
  let F := comap (fun n : PosProfile (Fin 2) => minDim n.1) atTop
  have hθ : (Q.pop unitScales 0).θ 0 = 1 := by
    rw [windowPopulation_instruction (P := Q) unitScales 0 (k := 0) rfl]
    rfl
  have h0 (u : Row 0) : Q.freeze unitScales 0 u = 1 := hθ
  have hp : 0 < Q.pivot unitScales 0 := by
    change 0 < qStar Q.mat Q.tr unitScales.σ (Q.freeze unitScales) (Measure.dirac Fin.elim0)
    simp only [qStar, resStar, retained, Finset.range_zero, Finset.filter_empty, Finset.sum_empty, sub_zero]
    simp only [inp, h0, dite_eq_left le_rfl]
    simp [unitScales]
  refine ⟨⟨fun _ _ => rfl, fun _ _ => rfl, ?_⟩, ⟨fun _ _ => one_pos, fun _ _ _ _ _ => rfl, ?_, ?_⟩,
    ?_, hp⟩
  · intro j
    have hm : Tendsto (fun n : PosProfile (Fin 2) => minDim n.1) F atTop := tendsto_comap
    have ht : Tendsto (fun n : PosProfile (Fin 2) => (minDim n.1 : ℝ)⁻¹) F (𝓝 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.comp hm)
    change Tendsto (fun n : PosProfile (Fin 2) => 1 + (minDim n.1 : ℝ)⁻¹) F (𝓝 1)
    simpa only [add_zero] using ht.const_add 1
  · intro k _
    have he (n : PosProfile (Fin 2)) : gramScale seededWitness .input unitScales n k = 1 := by
      simp [gramScale, Program.normalizer, unitScales,
        (Nat.cast_pos.2 (n.2 (seededWitness.inputClass k)) :
          (0 : ℝ) < n.1 (seededWitness.inputClass k)).ne']
    simp only [he]
    exact tendsto_const_nhds
  · intro k hk j hj
    omega
  · apply constant_to_exact
    · refine ⟨⟨1, fun _ => one_ne_zero, rfl⟩,
        ⟨fun _ => Nat.zero_le _, fun _ => And.intro measurable_const continuousAt_const⟩,
        ⟨?_, fun _ => trivial⟩, ?_⟩
      · intro k hk
        have he : k = 0 := by omega
        subst k
        change H1 (Measure.dirac (Fin.elim0 : Row 0)) (Q.pop unitScales 0).θ (fun x => x.2 0)
        exact h1_parameter _ _ _
      · intro k hk hz
        have he : k = 0 := by omega
        subst k
        exact (hp.ne' hz).elim
    · have he : Q.classTest 1 (fun x : Row 1 × Row 1 => x.1 0) = (fun x => x.1 0) := by
        funext x
        rfl
      rw [he]
      exact h1_parameterFree (measurable_pi_apply 0) (by
        simpa [eg] using (polyBounded_eg (k := 1) 0)) _ _

/-- A two-use usage graph contains a direct Stein edge and its smallest refocusing tree. -/
def directUsage : Usage (Fin 2) 1 where
  skeleton := {momentFreeWitness with toProgram := {momentFreeWitness.toProgram with tr := fun k => decide (k = 1)}}
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · subst k
      simp at hj
      subst j
      exact ⟨Nat.zero_lt_one, rfl⟩
    · simp [hk] at hj

lemma instance_necessity :
    directUsage.Opp 0 1 ∧ 0 ∈ directUsage.reads 1 ∧ Nonempty (Refocusing directUsage 1 0) := by
  have hr : directUsage.Opp 0 1 := ⟨Nat.zero_lt_one, rfl⟩
  have hread : 0 ∈ directUsage.reads 1 := Finset.mem_singleton_self _
  exact ⟨hr, hread, ⟨⟨hr, .leaf hread⟩⟩⟩

/-- Matrix-orientation diagram A, B, C, Cᵀ, D, Dᵀ, Bᵀ, Aᵀ on classes a=0, x=1. -/
def erratumProgram : Program (Fin 2) 4 0 where
  mat k := if k = 0 ∨ k = 7 then 0 else if k = 1 ∨ k = 6 then 1
    else if k = 2 ∨ k = 3 then 2 else 3
  tr k := decide (k = 3 ∨ k = 5 ∨ k = 6 ∨ k = 7)
  source m := if m = 2 ∨ m = 3 then 1 else 0
  target m := if m = 1 then 1 else 0
  time := Fin.elim0
  ordered := fun i => Fin.elim0 i
  scalar := fun i => Fin.elim0 i
  φ := fun k x => if k = 0 then 1 else eg x.1 (k-1)
  momentClass := Fin.elim0

/-- Refocusing self-loop erratum: a positive exponent need not make its own edge ratio diverge. -/
theorem refocusing_self_loop_erratum :
    ∃ (U : Usage (Fin 2) 4) (T : Refocusing U 7 0),
      U.skeleton = erratumProgram ∧ U.skeleton.edge 7 = (0,0) ∧
      Refocusing.exponent U T 0 = 1 ∧
      (∀ j, Refocusing.monomial U T (wideClass 0 j) = √((j : ℝ)+1)) ∧
      (∀ j, ((wideClass (0 : Fin 2) j).1 0 : ℝ) / (wideClass (0 : Fin 2) j).1 0 = 1) := by
  let U : Usage (Fin 2) 4 :=
    { skeleton := erratumProgram
      reads := fun j => if j ∈ Finset.Icc (1 : ℕ) 7 then {j-1} else ∅
      causal := by
        intro j i hi
        by_cases hj : j ∈ Finset.Icc (1 : ℕ) 7
        · have he : i = j - 1 := by simpa [hj] using hi
          subst i
          obtain ⟨hlo, hhi⟩ := Finset.mem_Icc.1 hj
          interval_cases j <;> exact ⟨by decide, rfl⟩
        · simp [hj] at hi }
  let T : Refocusing U 7 0 :=
    ⟨⟨by decide, rfl⟩,
      .node (s := 6) (t := 1) (Finset.mem_singleton_self _) ⟨by decide, rfl⟩
        (.node (s := 5) (t := 4) (Finset.mem_singleton_self _) ⟨by decide, rfl⟩
          (.leaf (Finset.mem_singleton_self _))
          (.node (s := 3) (t := 2) (Finset.mem_singleton_self _) ⟨by decide, rfl⟩
            (.leaf (Finset.mem_singleton_self _)) (.leaf (Finset.mem_singleton_self _))))
        (.leaf (Finset.mem_singleton_self _))⟩
  refine ⟨U, T, rfl, rfl, rfl, ?_, ?_⟩
  · intro j
    let x := (j : ℝ) + 1
    have hx : 0 < x := by dsimp [x]; positivity
    have h0 : ((wideClass (0 : Fin 2) j).1 0 : ℝ) = x ^ 2 := by simp [wideClass, x]
    have h1 : ((wideClass (0 : Fin 2) j).1 1 : ℝ) = x := by simp [wideClass, x]
    change √(((wideClass (0 : Fin 2) j).1 0 : ℝ) / (wideClass (0 : Fin 2) j).1 1) *
      (√(((wideClass (0 : Fin 2) j).1 0 : ℝ) / (wideClass (0 : Fin 2) j).1 1) *
      (√(((wideClass (0 : Fin 2) j).1 1 : ℝ) / (wideClass (0 : Fin 2) j).1 0) *
      (√(((wideClass (0 : Fin 2) j).1 0 : ℝ) / (wideClass (0 : Fin 2) j).1 0) * 1))) = √x
    rw [h0, h1, show x ^ 2 / x = x by field_simp, show x / x ^ 2 = x⁻¹ by field_simp,
      div_self (pow_ne_zero _ hx.ne'), Real.sqrt_one, Real.sqrt_inv]
    field_simp [Real.sqrt_ne_zero'.2 hx]
  · intro j
    exact div_self (by exact_mod_cast ((wideClass (0 : Fin 2) j).2 0).ne')

/-- A positive-probability but nonuniversal rank event on an actual feedback program. -/
lemma instance_nontrivial_rank_event :
    ∃ (P : Program (Fin 2) 2 1) (f : Row 3 × Row 1 → ℝ),
      ConstantZeros P 3 2 ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 3 ∧
        P.zeroOsc (P.balanced r) (P.classTest 0 f)) ∧
      ∀ n ∈ widthBox 2, 2 ≤ n.1 0 →
        matsLaw 2 (Width n) (P.rankEvent (P.balanced 1) .source n 3) = 1/2 := by
  sorry

end TensorEngine.BorelFeedback.VarDim
