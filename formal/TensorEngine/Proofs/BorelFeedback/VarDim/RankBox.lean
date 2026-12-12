import TensorEngine.Proofs.BorelFeedback.H1Projection
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeLocalization
import TensorEngine.Proofs.BorelFeedback.VarDim.RankGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.ConstantBoxRigidity
import TensorEngine.Proofs.BorelFeedback.VarDim.RankRestricted
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.RankData
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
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

/-- Moment-free population laws and retained bases reduce to Lemma 2.2. -/
lemma moment_free_rigid (P₀ : Program C M 0) {α : Type*} (G : Set α) (p : α → Scales)
    (hm : ∀ k, Measurable (fun u => P₀.gate k u 0)) (hg : ∀ k, PolyBounded (fun u => P₀.gate k u 0))
    (hs : ∀ a ∈ G, ∃ σc : Fin (2*M) → ℝ, (∀ w, σc w ≠ 0) ∧
      (p a).σ = fun k => σc (cls P₀.mat P₀.tr k)) :
    Rigid P₀ G p K := by
  intro a ha b hb
  obtain ⟨σ,hσ,hsa⟩ := hs a ha
  obtain ⟨τ,hτ,hsb⟩ := hs b hb
  let φ := fun k (u : Row k) => P₀.gate k u 0
  have hφ (r : α) : P₀.freeze (p r) = φ := by
    funext j u
    unfold Program.freeze φ
    rw [Subsingleton.elim (P₀.pop (p r) j).θ 0]
  have ha' k : (P₀.pop (p a) k).law = limLaw P₀.mat P₀.tr
      (fun j => σ (cls P₀.mat P₀.tr j)) φ (p a).γ k := by
    rw [← hsa]
    exact pop_law_of_frozen P₀ (p a) φ (fun j _ => congrFun (hφ a).symm j)
  have hb' k : (P₀.pop (p b) k).law = limLaw P₀.mat P₀.tr
      (fun j => τ (cls P₀.mat P₀.tr j)) φ (p b).γ k := by
    rw [← hsb]
    exact pop_law_of_frozen P₀ (p b) φ (fun j _ => congrFun (hφ b).symm j)
  have hnull k := vardim_null_ratio_invariance
    (mat := P₀.mat) (tr := P₀.tr) (φ := φ) (γ := (p a).γ) (δ := (p b).γ) hm hg hσ hτ k
  constructor
  · intro k _
    have h : SameNull (P₀.pop (p a) k).law (P₀.pop (p b) k).law := by
      rw [ha',hb']
      exact (hnull k).1
    refine ⟨h, fun c => ?_⟩
    exact same_null_map h (measurable_mask (P := P₀) c)
  · intro k _
    simp only [Program.keep, Program.pivot, Program.coef, hsa, hsb, hφ, ha', hb']
    exact ⟨(hnull k).2.1, (hnull k).2.2.1, (hnull k).2.2.2.1⟩

/-- The constant-coefficient rigidity induction: clopen zero-pivot strata and identical graph maps. -/
lemma feedback_box_rigidity {R : ℝ}
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K) :
    Rigid P (ratioBox R) P.balanced K := by
  let c₀ : C := Classical.choice ‹Nonempty C›
  let f : Row K → ℝ := fun _ => 0
  have ht := (unconditional_box.{0} P c₀ (f ∘ Prod.fst) (R := R) (fun r hr =>
    (vardim_feedback_local.{0} (fun a => zero_lt_one.trans_le (hr.1 a).1)
      (constant_bounded_exact (h r hr) c₀ f measurable_const ⟨0,fun _ => by simp [f]⟩)).1)).1.1
  exact rigid_constant_on_connected P P.balanced (balanced_preconnected R) h ht

/-- Parameter-free local support bounds globalize by a finite cover and common null sets. -/
lemma feedback_box_zero {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (he : Rigid P (ratioBox R) P.balanced K) :
    ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) := by
  have hG := balanced_geometry (C := C) R
  have h1 : (1 : C → ℝ) ∈ ratioBox R :=
    ⟨fun _ => ⟨le_rfl,hR⟩,Classical.choice ‹Nonempty C›,rfl⟩
  refine zero_stable_cover (μ := fun r => P.classLaw (P.balanced r) K c) hG.1 hG.2.1 ?_ ?_
  · intro r hr
    exact ((he r hr 1 h1).1 K le_rfl |>.2 c).1
  · intro r hr
    have hρ (a : C) : 0 < r a := zero_lt_one.trans_le (hr.1 a).1
    simpa only [ratioFilter, normalise_eq (fun a => (hr.1 a).1) hr.2] using
      (constant_local_zero (h r hr) (balanced_active_limits hρ) le_rfl c)

/-- Constant-coefficient feedback admits all bounded parameter-free Borel tests. -/
lemma feedback_box_bounded_tests {R : ℝ} (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (g : Row K → ℝ) (hm : Measurable g) (hb : ∃ D : ℝ, ∀ u, |g u| ≤ D) :
    CentersContinuous P (ratioBox R) P.balanced c (g ∘ Prod.fst) ∧
      BoxTails P R c (g ∘ Prod.fst) (allDraws M) := by
  obtain ⟨hc,ht,_⟩ := unconditional_box.{0} P c (g ∘ Prod.fst) (R := R) (fun r hr =>
    (vardim_feedback_local.{0} (fun b => zero_lt_one.trans_le (hr.1 b).1) (constant_bounded_exact (h r hr) c g hm hb)).1)
  exact ⟨hc,ht⟩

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
lemma feedback_tube_transfer {R : ℝ} (_hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K)
    (hz : ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c)) :
    TubeRelations P c (R := R) K := by
  intro d y Y b _ _ _ δ hδ H s
  obtain ⟨N,hN,hnull,hrel⟩ := H
  let y₀ : Row K → ℝ := fun _ => 0
  have hbox := (feedback_box_bounded_tests P c h y₀ measurable_const
    ⟨0,fun _ => by simp [y₀]⟩).2
  obtain ⟨A,hA,ha⟩ := hz s
  obtain ⟨B,hB,hb⟩ := hbox δ hδ s
  refine ⟨A+B,ENNReal.add_ne_top.2 ⟨hA,hB⟩,?_⟩
  refine Filter.eventually_principal.2 fun n hn => ?_
  let r := minimumRatios n.1
  let Bad₁ : Set (Draw M n) := {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
      (Program.observe P .source c (k := K) n W i).1 ∈ N}
  let Bad₂ : Set (Draw M n) := {W | δ ≤ ‖P.parameters .source n K W - (P.pop (P.balanced r) K).θ‖}
  have h₁ : matsLaw M (Width n) Bad₁ ≤ A / (minDim n.1 : ℝ≥0∞)^s :=
    (Filter.eventually_principal.1 ha n hn) N hN hnull
  have h₂ : matsLaw M (Width n) Bad₂ ≤ B / (minDim n.1 : ℝ≥0∞)^s := by
    apply le_trans (measure_mono ?_) (Filter.eventually_principal.1 hb n hn)
    exact fun W hW => ⟨Set.mem_univ _,Or.inr hW⟩
  have hsub : {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
      let x := Program.observe P .source c n W i
      y x ≠ ∑ j, b x.2 j * Y x j} ⊆ Bad₁ ∪ Bad₂ := by
    rintro W ⟨i,hi,hne⟩
    by_cases hw : W ∈ Bad₁
    · exact Or.inl hw
    right
    by_contra hbad
    let x := Program.observe P .source c (k := K) n W i
    have hnot : x.1 ∉ N := fun he => hw ⟨i,hi,he⟩
    have ht : ‖x.2 - (P.pop (P.balanced r) K).θ‖ ≤ δ := (lt_of_not_ge hbad).le
    exact hne (hrel x.1 hnot x.2 ⟨r, (balanced_geometry R).2.1 n hn, ht⟩)
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add h₁ h₂).trans_eq ENNReal.add_div.symm))

/-- Limit Gram at a ratio, including the frozen scalar parameters. -/
def popGramOf {k d : ℕ} (p : Scales) (Y : Row k × Row L → Row d) :
    Matrix (Fin d) (Fin d) ℝ := Matrix.of fun a b =>
  ∫ u, Y (u, (P.pop p k).θ) a * Y (u, (P.pop p k).θ) b ∂P.classLaw p k c

/-- Lifted Gram stability uses a basis continuous at the population centres of kernels valid on a common scalar tube. -/
def TubeGram {R : ℝ} (K : ℕ) : Prop :=
  ∀ (d q : ℕ) (Y : Row K × Row L → Row d) (b : Fin q → Row L → Row d),
    Measurable Y → ((∀ j, Measurable (b j)) ∧
      ∀ r ∈ ratioBox R, ∀ j, ContinuousAt (b j) (P.pop (P.balanced r) K).θ) →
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

open scoped Matrix.Norms.Elementwise in
/-- Moving kernels are determined by entrywise tracking, independence at the centres
    and simultaneous transfer of the lifted null relations. -/
lemma lifted_kernel_of_rates {α : Type*} [TopologicalSpace α] {G : Set α}
    {filt : Filter (PosProfile C)} (scl : α → Scales) (R : PosProfile C → α)
    (hG : IsCompact G) (hR : ∀ᶠ n in filt, R n ∈ G)
    {d q : ℕ} (Y : Row K × Row L → Row d) (b : Fin q → Row L → Row d)
    (hY : Measurable Y)
    (hb : ∀ a ∈ G, ∀ j, ContinuousAt (b j) (P.pop (scl a) K).θ)
    (h : ∀ a ∈ G, Module.finrank ℝ (matrixKer (popGramOf P c (scl a) Y)) = q ∧
      LinearIndependent ℝ (fun j => b j (P.pop (scl a) K).θ))
    (hTail : ∀ i j, let f := fun x => Y x i * Y x j
      CentersContinuous P G scl c f ∧ P.Tails filt v K c f (scl ∘ R) (allDraws M))
    (hΘ : CentersContinuous P G scl c (fun _ : Row K × Row L => 0) ∧
      P.Tails filt v K c (fun _ => 0) (scl ∘ R) (allDraws M))
    (hRel : ∀ i, Rate filt fun n => matsLaw M (Width n) {W |
      ∃ j : Fin (Width n), j.val < n.1 c ∧
        let x := Program.observe P v c (k := K) n W j
        (∑ l, b i x.2 l * Y x l) ≠ 0}) :
    Rate filt fun n => matsLaw M (Width n) {W |
      matrixKer (gram P v c Y n W) ≠
        Submodule.span ℝ (Set.range (fun j => b j (P.parameters v n K W))) ∨
      (gram P v c Y n W).rank ≠ d-q} := by
  classical
  let θ (a : α) := (P.pop (scl a) K).θ
  let A (a : α) := popGramOf P c (scl a) Y
  let Emp (n : PosProfile C) (W : Draw M n) := gram P v c Y n W
  let F (i j : Fin d) (u : Row K × Row L) := Y u i * Y u j
  have hLim (a : α) (i j : Fin d) : P.realLimit (scl a) c (F i j) = A a i j := by
    have hm : Measurable (fun u => F i j (u, θ a)) :=
      (((measurable_pi_apply i).comp (hY.comp (measurable_id.prodMk measurable_const))).mul
        ((measurable_pi_apply j).comp (hY.comp (measurable_id.prodMk measurable_const))))
    exact (integral_map (μ := (P.pop (scl a) K).law) (measurable_mask (P := P) c).aemeasurable
      hm.aestronglyMeasurable).symm
  have hAcont : ContinuousOn A G := by
    apply continuousOn_pi.2
    intro i
    apply continuousOn_pi.2
    intro j
    exact (hTail i j).1.2.congr (fun x _ => (hLim x i j).symm)
  obtain ⟨τ,hτ,hRank⟩ := compact_matrix_rank_tolerance hG hAcont (d-q)
    (fun a ha => by rw [gram_rank_of_kernel_eq (A a) _ rfl,(h a ha).1])
  obtain ⟨η,hη,hIndep⟩ := compact_basis_parameter_tolerance hG hΘ.1.1 b hb (fun a ha => (h a ha).2)
  let D := WindowFamily.fixed (C := C) (L := L) filt
  have hD : WindowRateAlgebra D := fixed_window_rate_algebra
  let badRel (i : Fin q) (n : PosProfile C) : Set (Draw M n) :=
    {W | ∃ j : Fin (Width n), j.val < n.1 c ∧
      let x := Program.observe P v c (k := K) n W j
      (∑ j, b i x.2 j * Y x j) ≠ 0}
  have hRelAll := family_rate_biUnion hD (fun n => matsLaw M (Width n))
    (Finset.univ : Finset (Fin q)) badRel (fun i _ => hRel i)
  have hSmall : D.rate (fun n => matsLaw M (Width n) {W | τ ≤ ‖Emp n W - A (R n)‖}) := by
    have hE (i j : Fin d) : D.rate (fun n =>
        matsLaw M (Width n) {W | τ ≤ |Emp n W i j - A (R n) i j|}) := by
      apply hD.mono _ ((hTail i j).2 τ hτ)
      intro n
      apply measure_mono
      intro W hW
      refine ⟨Set.mem_univ _,Or.inl ?_⟩
      change τ ≤ |P.average v n c (F i j) W - P.realLimit (scl (R n)) c (F i j)|
      rw [hLim]
      exact hW
    exact matrix_rate_of_entries (F := filt) hτ Emp (A ∘ R) hE
  have hClose : D.rate (fun n => matsLaw M (Width n)
      {W | η ≤ ‖P.parameters v n K W - θ (R n)‖}) := by
    apply hD.mono _ (hΘ.2 η hη)
    intro n
    apply measure_mono
    exact fun W hW => ⟨Set.mem_univ _,Or.inr hW⟩
  intro s
  obtain ⟨B₁,hB₁,hR₁⟩ := hRelAll s
  obtain ⟨B₂,hB₂,hR₂⟩ := hSmall s
  obtain ⟨B₃,hB₃,hR₃⟩ := hClose s
  refine ⟨B₁+B₂+B₃, ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨hB₁,hB₂⟩,hB₃⟩,?_⟩
  filter_upwards [hR₁,hR₂,hR₃,hR] with n h₁ h₂ h₃ hn
  rw [ENNReal.add_div,ENNReal.add_div]
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans
    (add_le_add ((measure_union_le _ _).trans (add_le_add h₁ h₂)) h₃))
  intro W hW
  by_contra H
  have hnorm : ‖Emp n W - A (R n)‖ < τ := lt_of_not_ge fun hno => H (Or.inl (Or.inr hno))
  have hscalar : ‖P.parameters v n K W - θ (R n)‖ < η := lt_of_not_ge fun hno => H (Or.inr hno)
  have hr : R n ∈ G := hn
  have hRank := hRank (R n) hr (Emp n W) hnorm
  let span := Submodule.span ℝ (Set.range (fun i => b i (P.parameters v n K W)))
  have hSpan : Module.finrank ℝ span = q := by
    simpa only [span,Fintype.card_fin] using finrank_span_eq_card (hIndep (R n) hr _ hscalar)
  have hIncl : span ≤ matrixKer (Emp n W) := by
    apply Submodule.span_le.2
    rintro _ ⟨i,rfl⟩
    apply (active_gram_kernel (n.2 c) (le_outerWidth n.1 c)
      (fun j => Y (Program.observe P v c (k := K) n W j)) _).2
    intro j
    by_contra hfalse
    have hre : W ∈ badRel i n := ⟨_,j.isLt,hfalse⟩
    exact H (Or.inl (Or.inl (Set.mem_iUnion₂.2 ⟨i,Finset.mem_univ _,hre⟩)))
  have hQ : q ≤ d := by
    simpa only [hSpan,Module.finrank_fintype_fun_eq_card,Fintype.card_fin] using span.finrank_le
  have hDim : Module.finrank ℝ (matrixKer (Emp n W)) ≤ Module.finrank ℝ span := by
    rw [gram_rank_of_kernel_eq (Emp n W) _ rfl] at hRank
    have hD : Module.finrank ℝ (matrixKer (Emp n W)) ≤ d := by
      simpa only [Module.finrank_fintype_fun_eq_card,Fintype.card_fin] using (matrixKer (Emp n W)).finrank_le
    omega
  have hKer := (Submodule.eq_of_le_of_finrank_le hIncl hDim).symm
  have hR := gram_rank_of_kernel_eq (Emp n W) span hKer
  rw [hSpan] at hR
  exact hW.elim (fun hn => hn hKer) (fun hn => hn hR)

open scoped Matrix.Norms.Elementwise in
/-- Tube relation transfer and spectral continuity yield the moving lifted kernel. -/
lemma feedback_tube_gram {R₀ : ℝ} (hR : 1 ≤ R₀)
    (hC : ∀ r ∈ ratioBox R₀, ConstantHyp P (P.balanced r) K)
    (hl : TubeRelations P c (R := R₀) K) : TubeGram P c (R := R₀) K := by
  classical
  intro d q Y b hY hb h δ hδ hLift
  let θ (a : C → ℝ) := (P.pop (P.balanced a) K).θ
  let G := ratioBox (C := C) R₀
  let B := widthBox (C := C) R₀
  let z : Row K → ℝ := fun _ => 0
  have hGeom := balanced_geometry (C := C) R₀
  have hPoly (a : C → ℝ) (ha : a ∈ G) : PolyMoments (P.classLaw (P.balanced a) K c) := by
    exact classLaw_polyMoments (polynomial_population (constant_jointBorel (hC a ha))
      (fun j hj => constant_frozen_growth (hC a ha) hj) le_rfl) c
  let F (i j : Fin d) (u : Row K × Row L) := Y u i * Y u j
  have hF (a : C → ℝ) (ha : a ∈ G) (i j : Fin d) :
      H1 (P.classLaw (P.balanced a) K c) (θ a) (F i j) :=
    h1_product (hPoly a ha) ((h a ha).1 i) ((h a ha).1 j)
  have hTail (i j : Fin d) :
      CentersContinuous P G P.balanced c (F i j) ∧ BoxTails P R₀ c (F i j) (allDraws M) := by
    obtain ⟨hc,ht,_⟩ := unconditional_box.{0} P c (F i j) (R := R₀) (fun a ha => by
      have hf := h1_projection (measurable_mask (P := P) c) (norm_window_mask_le (P := P) c)
        (show (P.pop (P.balanced a) K).law.map (P.mask c) = P.classLaw (P.balanced a) K c from rfl)
        measurable_id (show id (θ a) = θ a from rfl) (fun _ => le_rfl) (hF a ha i j)
      exact (vardim_feedback_local.{0} (fun x => zero_lt_one.trans_le (ha.1 x).1)
        (constant_to_exact (f := F i j) (c := c) (hC a ha) hf)).1)
    exact ⟨hc,ht⟩
  have hΘ := feedback_box_bounded_tests P c hC z measurable_const ⟨0,fun _ => by simp [z]⟩
  refine lifted_kernel_of_rates P .source c P.balanced (fun n => minimumRatios n.1)
    hGeom.1 (Filter.eventually_principal.2 hGeom.2.1) Y b hY hb.2
    (fun a ha => (h a ha).2) hTail hΘ ?_
  intro i
  have hu := hl d (fun _ => 0) Y (b i) measurable_const hY (hb.1 i) δ hδ (by
    obtain ⟨N,hNm,hN,hEq⟩ := hLift
    exact ⟨N,hNm,hN,fun u hu t ht => (hEq u hu t ht i).symm⟩)
  apply (fixed_window_rate_algebra (L := L) (F := Filter.principal B)).mono _ hu
  intro n
  apply measure_mono
  rintro W ⟨j,hj,hn⟩
  exact ⟨j,hj,Ne.symm hn⟩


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

end TensorEngine.BorelFeedback.VarDim
