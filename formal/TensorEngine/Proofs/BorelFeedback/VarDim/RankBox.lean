import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.RankModel

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C)

/-- Class rows at active indices, together with their scalar parameters. -/
def Program.observe {k : ℕ} (n : PosProfile C) (W : Draw M n) (i : Fin (Width n)) : Row k × Row L :=
  (P.mask c (P.run v n k W i), P.parameters v n k W)

/-- Uniform null-set avoidance, with the constant outside the quantifier over tests. -/
def ZeroStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ (∀ᶠ n in F, ∀ N : Set (Row K), MeasurableSet N → μ N = 0 →
    matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
      (Program.observe P v c (k := K) n W i).1 ∈ N} ≤ A / (minDim n.1 : ℝ≥0∞) ^ s)

/-- Exact parameter-free linear relations, including the same constant as null-set avoidance. -/
def RelationsStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ (∀ᶠ n in F, ∀ (d : ℕ)
    (y : Row K → ℝ) (Y : Row K → Row d) (b : Row d),
      Measurable y → Measurable Y → (∀ᵐ u ∂μ, y u = ∑ j, b j * Y u j) →
      matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
        let u := (Program.observe P v c (k := K) n W i).1
        y u ≠ ∑ j, b j * Y u j} ≤ A / (minDim n.1 : ℝ≥0∞) ^ s)

/-- The a.e. null space of an arbitrary Borel vector test, without a growth condition. -/
def AEKer {k d : ℕ} (μ : Measure (Row k)) (Y : Row k → Row d) : Set (Row d) :=
  {b | ∀ᵐ u ∂μ, ∑ j, b j * Y u j = 0}

/-- The empirical Gram on a specified output class. -/
def gram {k d : ℕ} (Y : Row k × Row L → Row d) (n : PosProfile C) (W : Draw M n) :
    Matrix (Fin d) (Fin d) ℝ := Matrix.of fun a b =>
  winAvg (n.1 c) fun i => Y (Program.observe P v c n W i) a * Y (Program.observe P v c n W i) b

/-- Kernel and rank stability for Borel vector tests; the kernel dimension fixes the rank. -/
def GramStable (K : ℕ) (F : Filter (PosProfile C)) (μ : Measure (Row K)) : Prop :=
  ∀ (d : ℕ) (Y : Row K → Row d), Measurable Y →
    ∃ N : Submodule ℝ (Row d), (N : Set (Row d)) = AEKer μ Y ∧ Rate F (fun n =>
      matsLaw M (Width n) {W |
        matrixKer (gram P v c (Y ∘ Prod.fst) n W) ≠ N ∨
        (gram P v c (Y ∘ Prod.fst) n W).rank ≠ d - Module.finrank ℝ N})

/-- Agreement of retained sets, zero pivots, and the zero-step regressions across population references. -/
def Rigid {α : Type*} (G : Set α) (p : α → Scales) (K : ℕ) : Prop :=
  ∀ a ∈ G, ∀ b ∈ G,
    (∀ k ≤ K, SameNull (P.pop (p a) k).law (P.pop (p b) k).law ∧
      ∀ c, SameNull (P.classLaw (p a) k c) (P.classLaw (p b) k c)) ∧
    ∀ k < K, (∀ w, P.keep (p a) k w = P.keep (p b) k w) ∧
      (P.pivot (p a) k = 0 ↔ P.pivot (p b) k = 0) ∧
      (P.pivot (p a) k = 0 → P.coef (p a) k = P.coef (p b) k)

/-- Uniform relation stability transfers the indicator of the exceptional Borel set. -/
lemma relations_from_zero {F : Filter (PosProfile C)} {μ : Measure (Row K)}
    (hz : ZeroStable P v c K F μ) : RelationsStable P v c K F μ := by
  sorry

/-- Bounded truncation preserves the population null space for a sufficiently large truncation level. -/
lemma gram_truncation {k d : ℕ} (μ : Measure (Row k)) (Y : Row k → Row d) (hy : Measurable Y) :
    ∃ A : ℕ, AEKer μ (fun u => if ‖Y u‖ ≤ A then Y u else 0) = AEKer μ Y := by
  sorry

/-- Compactness of population Gram spectra after truncation gives the empirical lower rank. -/
lemma gram_from_box {α : Type*} [TopologicalSpace α] {G : Set α} {B : Set (PosProfile C)}
    (p : α → Scales) (r : PosProfile C → α) {a : α} (ha : a ∈ G) (hG : IsCompact G)
    (hr : ∀ n ∈ B, r n ∈ G) (he : Rigid P G p K)
    (hz : ZeroStable P v c K (Filter.principal B) (P.classLaw (p a) K c))
    (ht : ∀ g : Row K → ℝ, Measurable g → (∃ D : ℝ, ∀ u, |g u| ≤ D) →
      CentersContinuous P G p c (g ∘ Prod.fst) ∧
      P.Tails (Filter.principal B) v K c (g ∘ Prod.fst) (fun n => p (r n)) (allDraws M)) :
    GramStable P v c K (Filter.principal B) (P.classLaw (p a) K c) := by
  sorry

/-- Moment-free population laws and retained bases reduce to Lemma 2.2. -/
lemma moment_free_rigid (P₀ : Program C M 0) {α : Type*} (G : Set α) (p : α → Scales)
    (hm : ∀ k, Measurable (fun u => P₀.gate k u 0)) (hg : ∀ k, PolyBounded (fun u => P₀.gate k u 0))
    (hs : ∀ a ∈ G, ∃ σc : Fin (2*M) → ℝ, (∀ w, σc w ≠ 0) ∧
      (p a).σ = fun k => σc (cls P₀.mat P₀.tr k)) :
    Rigid P₀ G p K := by
  sorry

/-- The constant-coefficient rigidity induction: clopen zero-pivot strata and identical graph maps. -/
lemma feedback_box_rigidity {R : ℝ}
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K) :
    Rigid P (ratioBox R) P.balanced K := by
  sorry

/-- Parameter-free local support bounds globalize by a finite cover and common null sets. -/
lemma feedback_box_zero {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (he : Rigid P (ratioBox R) P.balanced K) :
    ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) := by
  sorry

/-- Constant-coefficient feedback admits all bounded parameter-free Borel tests. -/
lemma feedback_box_bounded_tests {R : ℝ} (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (g : Row K → ℝ) (hm : Measurable g) (hb : ∃ D : ℝ, ∀ u, |g u| ≤ D) :
    CentersContinuous P (ratioBox R) P.balanced c (g ∘ Prod.fst) ∧
      BoxTails P R c (g ∘ Prod.fst) (allDraws M) := by
  sorry

/-- A Borel relation uniform on a scalar tube is transferred exactly there. -/
def TubeRelations {R : ℝ} (K : ℕ) : Prop :=
  ∀ (d : ℕ) (y : Row K × Row L → ℝ) (Y : Row K × Row L → Row d) (b : Row L → Row d),
    Measurable y → Measurable Y → Measurable b →
    ∀ δ > (0 : ℝ), (∃ N : Set (Row K), MeasurableSet N ∧ P.classLaw (P.balanced 1) K c N = 0 ∧
      ∀ u ∉ N, ∀ t, (∃ r ∈ ratioBox R, ‖t - (P.pop (P.balanced r) K).θ‖ ≤ δ) →
        y (u,t) = ∑ j, b t j * Y (u,t) j) →
    Rate (Filter.principal (widthBox R)) fun n => matsLaw M (Width n) {W |
      ∃ i : Fin (Width n), i.val < n.1 c ∧
        let x := Program.observe P .source c n W i
        y x ≠ ∑ j, b x.2 j * Y x j}

/-- The common null-set event and scalar tube guarantee transfer of the assumed relation. -/
lemma feedback_tube_transfer {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (hz : ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c)) :
    TubeRelations P c (R := R) K := by
  sorry

/-- Limit Gram at a ratio, including the frozen scalar parameters. -/
def popGramOf {k d : ℕ} (p : Scales) (Y : Row k × Row L → Row d) :
    Matrix (Fin d) (Fin d) ℝ := Matrix.of fun a b =>
  ∫ u, Y (u, (P.pop p k).θ) a * Y (u, (P.pop p k).θ) b ∂P.classLaw p k c

/-- Lifted Gram stability uses a continuous basis of kernels valid on a common scalar tube. -/
def TubeGram {R : ℝ} (K : ℕ) : Prop :=
  ∀ (d q : ℕ) (Y : Row K × Row L → Row d) (b : Fin q → Row L → Row d),
    Measurable Y → (∀ j, Continuous (b j)) →
    (∀ r ∈ ratioBox R, (∀ i : Fin d,
        H1 (P.classLaw (P.balanced r) K c) (P.pop (P.balanced r) K).θ (fun x => Y x i)) ∧
      Module.finrank ℝ (matrixKer (popGramOf P c (P.balanced r) Y)) = q ∧
      LinearIndependent ℝ (fun i => b i (P.pop (P.balanced r) K).θ)) →
    ∀ δ > (0 : ℝ), (∃ N : Set (Row K), MeasurableSet N ∧ P.classLaw (P.balanced 1) K c N = 0 ∧
      ∀ u ∉ N, ∀ t, (∃ r ∈ ratioBox R, ‖t - (P.pop (P.balanced r) K).θ‖ ≤ δ) →
        ∀ i, ∑ a, b i t a * Y (u,t) a = 0) →
    Rate (Filter.principal (widthBox R)) fun n => matsLaw M (Width n) {W |
      matrixKer (gram P .source c Y n W) ≠
        Submodule.span ℝ (Set.range (fun j => b j (P.parameters .source n K W))) ∨
      (gram P .source c Y n W).rank ≠ d-q}

/-- Tube relation transfer and spectral continuity yield the moving lifted kernel. -/
lemma feedback_tube_gram {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (hl : TubeRelations P c (R := R) K) : TubeGram P c (R := R) K := by
  sorry

/-- P446 3.3: constant-branch rigidity, parameter-free zero/relation/Gram stability, and scalar-tube transfer. -/
theorem vardim_feedback_rank_box {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K) :
    Rigid P (ratioBox R) P.balanced K ∧
    ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    RelationsStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    GramStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    TubeRelations P c (R := R) K ∧ TubeGram P c (R := R) K := by
  have he := feedback_box_rigidity P h
  have hz := feedback_box_zero P c hR h he
  have h1 : (1 : C → ℝ) ∈ ratioBox R := ⟨fun _ => ⟨le_rfl,hR⟩, Classical.choice ‹Nonempty C›, rfl⟩
  have hg := gram_from_box P .source c P.balanced (fun n => minimumRatios n.1)
    h1 (balanced_geometry (C := C) R).1 (balanced_geometry (C := C) R).2.1 he hz
      (feedback_box_bounded_tests P c h)
  have hl := feedback_tube_transfer P c hR h hz
  exact ⟨he, hz, relations_from_zero P .source c hz, hg, hl, feedback_tube_gram P c hR h hl⟩

/-- Moment-free gates give the constant-c* exactness hypothesis, including Borel gates. -/
lemma moment_free_constant (P₀ : Program C M 0) (p : Scales)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) (hs : ∀ k, p.σ k ≠ 0) :
    ConstantHyp P₀ p K := by
  sorry

/-- Convert a program with no scalars to the existing moment-free VarDim execution. -/
def Program.toMomentFreeSpec (P₀ : Program C M 0) : Spec C where
  M := M
  source := P₀.source
  target := P₀.target
  mat := P₀.mat
  tr := P₀.tr
  σ := 1
  φ k _ u := P₀.toProgram.input k u 0
  ψ _ _ _ := 0
  momentClass _ := Classical.choice ‹Nonempty C›

/-- The existing window design sees exactly the masked frozen gates. -/
lemma moment_free_design_hyps (P₀ : Program C M 0)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) :
    MeasProgram P₀.toMomentFreeSpec K ∧ ∀ k, PolyBounded (rowGate P₀.toMomentFreeSpec K k) := by
  sorry

/-- Crop the local prefix event, then cover the compact box using Lemma 2.2 for the null sets. -/
lemma moment_free_zero_from_prefix (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0))
    (hΩ : ∀ r ∈ ratioBox R, ∀ s, LocalPrefixSupport P₀.toMomentFreeSpec K r s) :
    ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) := by
  sorry

/-- P446 2.3: balanced moment-free null/linear/Gram stability, using AE-zero for nonnegative zero tests. -/
theorem vardim_borel_rank_box (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) :
    ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    RelationsStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    GramStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) := by
  have h (r : C → ℝ) (hr : r ∈ ratioBox R) : ConstantHyp P₀ (P₀.balanced r) K :=
    moment_free_constant P₀ _ hm hg (fun k => (Real.sqrt_pos.2 (div_pos
      (zero_lt_one.trans_le (hr.1 _).1) (zero_lt_one.trans_le (hr.1 _).1))).ne')
  obtain ⟨hm', hg'⟩ := moment_free_design_hyps P₀ hm hg
  have hΩ : ∀ r ∈ ratioBox R, ∀ s, LocalPrefixSupport P₀.toMomentFreeSpec K r s := by
    intro r hr s
    exact vardim_local_prefix_event hm' (fun b => zero_lt_one.trans_le (hr.1 b).1)
      (polyClass (measurable_rowGate P₀.toMomentFreeSpec hm') hg') s
  have hz := moment_free_zero_from_prefix c P₀ hR hm hg hΩ
  have he := feedback_box_rigidity P₀ h
  have h1 : (1 : C → ℝ) ∈ ratioBox R := ⟨fun _ => ⟨le_rfl,hR⟩, Classical.choice ‹Nonempty C›, rfl⟩
  exact ⟨hz, relations_from_zero P₀ .source c hz, gram_from_box P₀ .source c P₀.balanced
    (fun n => minimumRatios n.1) h1 (balanced_geometry (C := C) R).1 (balanced_geometry (C := C) R).2.1
    he hz (feedback_box_bounded_tests P₀ c h)⟩

end TensorEngine.BorelFeedback.VarDim
