import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeDesign
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (c : C)

private lemma momentFree_xin (P₀ : Program C M 0) (n : PosProfile C) {j : ℕ} (hj : j < K)
    (G : Fin (Width n) → Row j) :
    GenX.xin (paddedInput P₀.toMomentFreeSpec K n.1) G =
      GenX.xin (P₀.paddedWith .source n (fun _ => none)) G := by
  funext a i
  unfold GenX.xin
  split_ifs with ha
  · let U : Fin (Width n) → Row a := fun i b => G i (Fin.castLE ha b)
    refine (paddedInput_momentFree P₀.toMomentFreeSpec (T := K) (fun _ _ _ _ _ => rfl) n.1 U i).trans ?_
    rw [momentFree_rowGate P₀ (ha.trans_lt hj)]
    have hθ : P₀.scalarsWith n (fun _ => none) U = 0 := Subsingleton.elim _ _
    change (if i.val < n.1 (P₀.inputClass a) then
      (√(Width n : ℝ) / √(n.1 (P₀.source (P₀.mat a)) : ℝ)) * P₀.gate a (U i) 0 else 0) =
      P₀.paddedWith .source n (fun _ => none) a U i
    simp only [Program.paddedWith,Program.normalizer,Real.sqrt_div (Nat.cast_nonneg _),hθ]
  · rfl

private lemma momentFree_resampling (P₀ : Program C M 0) (n : PosProfile C) :
    GenX.resGen P₀.mat P₀.tr (paddedInput P₀.toMomentFreeSpec K n.1) (n := Width n) K =
      P₀.resampled .source n (k := K) :=
  resampling_of_xin_eq _ _ _ _ K (Width n) K le_rfl (fun _ hj G => momentFree_xin P₀ n hj G)

private lemma momentFree_execution (P₀ : Program C M 0) (n : PosProfile C) :
    GenX.gvarsT P₀.mat P₀.tr (paddedInput P₀.toMomentFreeSpec K n.1) (Width n) K = P₀.run .source n K :=
  execution_of_xin_eq _ _ _ _ K (Width n) K le_rfl (fun _ hj G => momentFree_xin P₀ n hj G)

private lemma momentFree_population (P₀ : Program C M 0) (r : C → ℝ) :
    (P₀.pop (P₀.balanced r) K).law = limLaw P₀.mat P₀.tr
      (fun j => localScale P₀.toMomentFreeSpec r (cls P₀.mat P₀.tr j))
      (rowGate P₀.toMomentFreeSpec K) (localTheta P₀.toMomentFreeSpec P₀.tr r) K := by
  have hp : P₀.balanced r = ⟨fun j => localScale P₀.toMomentFreeSpec r (cls P₀.mat P₀.tr j),
      localTheta P₀.toMomentFreeSpec P₀.tr r⟩ := by
    rw [balanced_eq_local]
    rfl
  have h := pop_law_of_frozen (k := K) P₀ (P₀.balanced r) (rowGate P₀.toMomentFreeSpec K) (fun j hj => by
    funext u
    rw [momentFree_rowGate P₀ hj,Program.freeze,Subsingleton.elim (P₀.pop (P₀.balanced r) j).θ 0])
  simpa only [show (P₀.balanced r).σ = _ from congrArg Scales.σ hp,
    show (P₀.balanced r).γ = _ from congrArg Scales.γ hp] using h

/-- The moment-free population class laws have common null sets on the balanced ratio chart. -/
lemma moment_free_class_null (P₀ : Program C M 0)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0))
    {a b : C → ℝ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j) :
    SameNull (P₀.classLaw (P₀.balanced a) K c) (P₀.classLaw (P₀.balanced b) K c) := by
  let S := P₀.toMomentFreeSpec
  obtain ⟨hP,hgrowth⟩ := moment_free_design_hyps P₀ hm hg
  have hmeas := measurable_rowGate S hP
  unfold Program.classLaw
  rw [momentFree_population,momentFree_population]
  have hN := (vardim_null_ratio_invariance (mat := P₀.mat) (tr := P₀.tr)
    (σ := localScale S a) (τ := localScale S b) (γ := localTheta S P₀.tr a) (δ := localTheta S P₀.tr b)
    hmeas hgrowth (fun w => (localScale_pos (S := S) ha w).ne') (fun w => (localScale_pos (S := S) hb w).ne') K).1
  exact same_null_map hN (measurable_mask (P := P₀) c)

/-- Moment-free local test tails are P76's existing rectangular theorem after cropping. -/
lemma moment_free_local_test (P₀ : Program C M 0)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0))
    {a : C → ℝ} (ha : ∀ j, 0 < a j) {y : Row K → ℝ} (hy : Measurable y) (hY : PolyBounded y) :
    LocalTails P₀ a c (y ∘ Prod.fst) (allDraws M) := by
  let S := P₀.toMomentFreeSpec
  obtain ⟨hP,hG⟩ := moment_free_design_hyps P₀ hm hg
  have hφ (j : ℕ) (hj : j < K) : PolyBounded (fun u : Row j => S.σ j * S.φ j 0 u) := by
    simpa [S,Program.toMomentFreeSpec] using hg j hj
  have hc : P₀.realLimit (P₀.balanced a) c (y ∘ Prod.fst) = S.realLimit a c y := by
    unfold Program.realLimit
    rw [momentFree_population]
    exact integral_limLaw_eq_realLimit S (fun _ _ => rfl) hP ha
      (polyClass (measurable_rowGate S hP) hG) c hy
  intro ε hε s
  obtain ⟨U,hU,B,hB,hr⟩ := vardim_borel_local_rate S ha hP hφ c hy hY hε s
  refine ⟨ENNReal.ofReal B,ENNReal.ofReal_ne_top,?_⟩
  filter_upwards [((tendsto_comap : Tendsto (fun n : PosProfile C => minimumRatios n.1)
    (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 (normalise a))) (𝓝 (normalise a))).eventually hU)] with n hn
  let L := {W : WIdx S n.1 → ℝ | ε ≤ |executedAverage S n.1 c y W - S.realLimit a c y|}
  have hCrop : Measurable (cropWeights S n.1) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hA (W : Draw M n) : P₀.average .source n c (y ∘ Prod.fst) W =
      executedAverage S n.1 c y (cropWeights S n.1 W) := by
    unfold executedAverage
    have he := crop_execution S (T := K) (tr := P₀.tr) (fun _ _ => rfl) le_rfl n.1 n.2 W
    refine Eq.trans ?_ (congrArg (fun G => empiricalAverage S n.1 G c y) he)
    refine Eq.trans ?_ (empiricalAverage_crop S n.1 _ c y).symm
    exact congrArg (fun G : Fin (Width n) → Row K =>
      winAvg (n.1 c) (fun i => y (P₀.mask c (G i)))) (congrFun (momentFree_execution (K := K) P₀ n) W).symm
  have hθ (W : Draw M n) : ‖P₀.parameters .source n K W - (P₀.pop (P₀.balanced a) K).θ‖ = 0 := by
    rw [Subsingleton.elim (P₀.parameters .source n K W) (P₀.pop (P₀.balanced a) K).θ,sub_self,norm_zero]
  change matsLaw M (Width n) (Set.univ ∩
      {W | ε ≤ |P₀.average .source n c (y ∘ Prod.fst) W - P₀.realLimit (P₀.balanced a) c (y ∘ Prod.fst)| ∨
        ε ≤ ‖P₀.parameters .source n K W - (P₀.pop (P₀.balanced a) K).θ‖}) ≤ _
  simp only [Set.univ_inter,hA,hc,hθ,hε.not_ge,or_false]
  change matsLaw M (Width n) ((cropWeights S n.1) ⁻¹' L) ≤ _
  refine (Measure.le_map_apply hCrop.aemeasurable L).trans ?_
  refine (congrArg (fun m : Measure (WIdx S n.1 → ℝ) => m L) (cropWeights_law S n.1)).trans_le ?_
  have hh := hr n.1 n.2 hn
  have hn' : (0 : ℝ) < minDim n.1 := Nat.cast_pos.2 (minDim_pos n.2)
  rw [zpow_neg, zpow_natCast, ← div_eq_mul_inv, ENNReal.ofReal_div_of_pos (pow_pos hn' s),
    ENNReal.ofReal_pow hn'.le, ENNReal.ofReal_natCast] at hh
  exact hh

lemma moment_free_box_test (P₀ : Program C M 0) {R : ℝ}
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0))
    (y : Row K → ℝ) (hy : Measurable y) (hb : ∃ B : ℝ, ∀ u, |y u| ≤ B) :
    CentersContinuous P₀ (ratioBox R) P₀.balanced c (y ∘ Prod.fst) ∧
      BoxTails P₀ R c (y ∘ Prod.fst) (allDraws M) := by
  have hY : PolyBounded y := by
    obtain ⟨B,hB⟩ := hb
    exact ⟨B,0,fun u => by simpa only [pow_zero,mul_one] using hB u⟩
  obtain ⟨hC,hT,_⟩ := unconditional_box.{0} P₀ c (y ∘ Prod.fst) (R := R) (fun a ha =>
    moment_free_local_test c P₀ hm hg (fun x => zero_lt_one.trans_le (ha.1 x).1) hy hY)
  exact ⟨hC,hT⟩

/-- Crop the local prefix event, then cover the compact box using Lemma 2.2 for the null sets. -/
lemma moment_free_zero_from_prefix (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0))
    (hΩ : ∀ r ∈ ratioBox R, ∀ s, LocalPrefixSupport P₀.toMomentFreeSpec K r s) :
    ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) := by
  let S := P₀.toMomentFreeSpec
  have hgeom := balanced_geometry (C := C) R
  refine zero_stable_cover (μ := fun r => P₀.classLaw (P₀.balanced r) K c) hgeom.1 hgeom.2.1
    (fun r hr => (moment_free_class_null c P₀ hm hg (fun j => zero_lt_one.trans_le (hr.1 j).1)
      (fun _ => one_pos)).1) ?_
  intro r hr s
  have hρ (j : C) := zero_lt_one.trans_le (hr.1 j).1
  have hB := constant_jointBorel (moment_free_constant P₀ (P₀.balanced r) hm hg (balanced_class_scales P₀ hρ))
  obtain ⟨Ω,hΩm,hAC,U,hU,A,hA,hTail⟩ := hΩ r hr s
  refine ⟨A,hA,?_⟩
  filter_upwards [((tendsto_comap : Tendsto (fun n : PosProfile C => minimumRatios n.1)
    (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 r)) (𝓝 r)).eventually hU)] with n hn
  intro N hN hnull
  let L := P₀.mask c ⁻¹' N
  have hL : MeasurableSet L := hN.preimage (measurable_mask (P := P₀) c)
  have hLN : (P₀.pop (P₀.balanced r) K).law L = 0 := by
    rw [← Measure.map_apply (measurable_mask (P := P₀) c) hN]
    exact hnull
  let I := {i : Fin (Width n) // i.val < n.1 c}
  let A' : Set (Fin (Width n) → Row K) := ⋃ i : I, {G | G i.val ∈ L}
  have hA'm : MeasurableSet A' :=
    MeasurableSet.iUnion fun i => hL.preimage (measurable_pi_apply i.val)
  have hEq : {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
      (Program.observe P₀ .source c (k := K) n W i).1 ∈ N} = (P₀.run .source n K) ⁻¹' A' := by
    ext W
    constructor
    · rintro ⟨i,hi,h'⟩
      exact Set.mem_iUnion.2 ⟨⟨i,hi⟩,h'⟩
    · intro h'
      obtain ⟨i,hi⟩ := Set.mem_iUnion.1 h'
      exact ⟨i.val,i.property,hi⟩
  let D := WindowFamily.fixed (L := 0) (⊤ : Filter (PosProfile C))
  have hLaw := family_resampled_law (P := P₀) (v := .source) D hB (k := K) le_rfl n
  change (matsLaw M (Width n)).map (P₀.run .source n K) =
    (Limits.weightLaw (Width n) K).map (P₀.resampled .source n) at hLaw
  rw [hEq, ← Measure.map_apply (measurable_window_run hB le_rfl n) hA'm, hLaw,
    Measure.map_apply (measurable_window_resampled hB le_rfl n) hA'm]
  let Z : Set (Fin (Width n) → Row K) := ⋃ i : I, Ω n ∩ {E | P₀.resampled .source n E i.val ∈ L}
  have hZ0 : Limits.weightLaw (Width n) K Z = 0 := by
    apply measure_iUnion_null
    intro i
    rw [momentFree_population] at hLN
    have hh := hAC n L hL hLN i.val
    change Limits.weightLaw (Width n) K (Ω n ∩ {E |
      GenX.resGen P₀.mat P₀.tr (paddedInput S K n.1) K E i.val ∈ L}) = 0 at hh
    rw [momentFree_resampling] at hh
    exact hh
  have hsub : P₀.resampled .source n ⁻¹' A' ⊆ (Ω n)ᶜ ∪ Z := by
    intro E hE
    by_cases h : E ∈ Ω n
    · obtain ⟨i,hi⟩ := Set.mem_iUnion.1 hE
      exact Or.inr (Set.mem_iUnion.2 ⟨i,h,hi⟩)
    · exact Or.inl h
  exact ((measure_mono hsub).trans (measure_union_le _ _)).trans (by
    rw [hZ0,add_zero]
    exact hTail n hn)

end TensorEngine.BorelFeedback.VarDim
