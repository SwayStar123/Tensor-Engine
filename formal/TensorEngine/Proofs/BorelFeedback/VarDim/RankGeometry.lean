import TensorEngine.Proofs.BorelFeedback.VarDim.RankData
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.GramCore
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarRates

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C)

/-- Uniform null-set avoidance gives the simultaneous inclusion of the entire population kernel. -/
lemma gram_kernel_inclusion_of_zero {F : Filter (PosProfile C)} {μ : Measure (Row K)}
    (hz : ZeroStable P v c K F μ) {d : ℕ} (Y : Row K → Row d) (hY : Measurable Y) :
    Rate F (fun n => matsLaw M (Width n) {W |
      ¬ aeKerSubmodule μ Y ≤ matrixKer (gram P v c (Y ∘ Prod.fst) n W)}) := by
  classical
  let N := aeKerSubmodule μ Y
  let b := Module.finBasis ℝ N
  let N' (j : Fin (Module.finrank ℝ N)) : Set (Row K) :=
    {u | ∑ a, (b j : Row d) a * Y u a ≠ 0}
  let Z := ⋃ j, N' j
  have hZm : MeasurableSet Z := by
    apply MeasurableSet.iUnion
    intro j
    have hm : Measurable (fun u => ∑ a, (b j : Row d) a * Y u a) :=
      Finset.measurable_sum _ fun a _ => measurable_const.mul ((measurable_pi_apply a).comp hY)
    exact (measurableSet_eq_fun hm measurable_const).compl
  have hZ0 : μ Z = 0 := measure_iUnion_null fun j => by
    have hh : (b j : Row d) ∈ N := (b j).property
    change ∀ᵐ u ∂μ, ∑ a, (b j : Row d) a * Y u a = 0 at hh
    exact ae_iff.1 hh
  intro s
  obtain ⟨A,hA,hr⟩ := hz s
  refine ⟨A,hA,hr.mono fun n hn => (measure_mono ?_).trans (hn Z hZm hZ0)⟩
  intro W hW
  by_contra hZ
  apply hW
  intro w hw
  let u : N := ⟨w,hw⟩
  have hrepr : w = ∑ j, (b.repr u j) • (b j : Row d) := by
    have he := congrArg (fun t : N => (t : Row d)) (b.sum_repr u)
    simpa only [Submodule.coe_sum, Submodule.coe_smul_of_tower] using he.symm
  rw [hrepr]
  apply Submodule.sum_mem
  intro j _
  apply Submodule.smul_mem
  apply (active_gram_kernel (n.2 c) (le_outerWidth n.1 c)
    (fun i => Y (Program.observe P v c (k := K) n W i).1) _).2
  intro i
  by_contra hI
  exact hZ ⟨Fin.castLE (le_outerWidth n.1 c) i, i.isLt,Set.mem_iUnion.2 ⟨j,hI⟩⟩

private lemma population_finite (P : Program C M L) (p : Scales) (k : ℕ) :
    IsFiniteMeasure (P.pop p k).law := by
  induction k with
  | zero =>
    change IsFiniteMeasure (Measure.dirac (Fin.elim0 : Row 0))
    infer_instance
  | succ k ih =>
    letI : IsFiniteMeasure (P.pop p k).law := ih
    simp only [Program.pop, Program.popWith] at ih ⊢
    infer_instance

open scoped Matrix.Norms.Elementwise in
/-- A fixed-size Gram matrix inherits the common tail rate of its entries. -/
lemma matrix_rate_of_entries {d : ℕ} {F : Filter (PosProfile C)} {δ : ℝ} (hδ : 0 < δ)
    (Emp : ∀ n : PosProfile C, Draw M n → Matrix (Fin d) (Fin d) ℝ)
    (Pop : PosProfile C → Matrix (Fin d) (Fin d) ℝ)
    (hEntry : ∀ i j, Rate F (fun n =>
      matsLaw M (Width n) {W | δ ≤ |Emp n W i j - Pop n i j|})) :
    Rate F (fun n => matsLaw M (Width n) {W | δ ≤ ‖Emp n W - Pop n‖}) := by
  let D := WindowFamily.fixed (L := 0) F
  have hD : WindowRateAlgebra D := fixed_window_rate_algebra
  apply hD.mono _ (family_rate_biUnion hD (fun n => matsLaw M (Width n))
    (Finset.univ : Finset (Fin d × Fin d))
    (fun j n => {W | δ ≤ |Emp n W j.1 j.2 - Pop n j.1 j.2|})
    (fun j _ => hEntry j.1 j.2))
  intro n
  apply measure_mono
  intro W hW
  by_contra H
  have H' (i j : Fin d) : |Emp n W i j - Pop n i j| < δ :=
    lt_of_not_ge fun h => H (Set.mem_iUnion₂.2 ⟨(i,j),Finset.mem_univ _,h⟩)
  exact (not_lt_of_ge hW) ((Matrix.norm_lt_iff hδ).2 fun i j => by
    simpa only [Matrix.sub_apply,Real.norm_eq_abs] using H' i j)

open scoped Matrix.Norms.Elementwise in
/-- Compactness of population Gram spectra after truncation gives the empirical lower rank. -/
lemma gram_from_box_of_null {α : Type*} [TopologicalSpace α] {G : Set α} {B : Set (PosProfile C)}
    (p : α → Scales) (r : PosProfile C → α) {a : α} (ha : a ∈ G) (hG : IsCompact G)
    (hr : ∀ n ∈ B, r n ∈ G)
    (he : ∀ x ∈ G, SameNull (P.classLaw (p x) K c) (P.classLaw (p a) K c))
    (hz : ZeroStable P v c K (Filter.principal B) (P.classLaw (p a) K c))
    (ht : ∀ g : Row K → ℝ, Measurable g → (∃ D : ℝ, ∀ u, |g u| ≤ D) →
      CentersContinuous P G p c (g ∘ Prod.fst) ∧
      P.Tails (Filter.principal B) v K c (g ∘ Prod.fst) (fun n => p (r n)) (allDraws M)) :
    GramStable P v c K (Filter.principal B) (P.classLaw (p a) K c) := by
  classical
  intro d Y hY
  let μ (x : α) := P.classLaw (p x) K c
  let N := aeKerSubmodule (μ a) Y
  let R := d - Module.finrank ℝ N
  obtain ⟨m,hm⟩ := gram_truncation (μ a) Y hY
  let Y' (u : Row K) := if ‖Y u‖ ≤ (m : ℝ) then Y u else 0
  let M₀ : ℝ := m + 1
  have hM₀ : 0 < M₀ := by
    dsimp [M₀]
    positivity
  let Z (u : Row K) (i : Fin d) := Y' u i / M₀
  have hYm : Measurable Y' :=
    Measurable.ite (measurableSet_le hY.norm measurable_const) hY measurable_const
  have hZm : Measurable Z :=
    measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp hYm).div_const _
  have hZB (u : Row K) (i : Fin d) : |Z u i| ≤ 1 := by
    by_cases hu : ‖Y u‖ ≤ (m : ℝ)
    · simp only [Z,Y',if_pos hu,abs_div,abs_of_pos hM₀]
      apply (div_le_iff₀ hM₀).2
      rw [one_mul]
      have hb : |Y u i| ≤ ‖Y u‖ := by
        simpa only [Real.norm_eq_abs] using norm_le_pi_norm (Y u) i
      exact (hb.trans hu).trans (le_add_of_nonneg_right zero_le_one)
    · simp [Z,Y',hu]
  have hsum (u : Row K) (v : Row d) : (∑ i, v i * Z u i) =
      (∑ i, v i * Y' u i) / M₀ := by
    simp only [Z,mul_div_assoc,Finset.sum_div]
  have hker : AEKer (μ a) Z = AEKer (μ a) Y := by
    refine Eq.trans ?_ hm
    ext v
    change (∀ᵐ u ∂(μ a), ∑ i, v i * Z u i = 0) ↔ (∀ᵐ u ∂(μ a), ∑ i, v i * Y' u i = 0)
    simp only [hsum,div_eq_zero_iff,hM₀.ne',or_false]
  let Pop (x : α) : Matrix (Fin d) (Fin d) ℝ := Matrix.of fun i j => ∫ u, Z u i * Z u j ∂μ x
  let Emp (n : PosProfile C) (W : Draw M n) := gram P v c (Z ∘ Prod.fst) n W
  have hPop (x : α) (hx : x ∈ G) : matrixKer (Pop x) = N := by
    letI : IsFiniteMeasure (P.pop (p x) K).law := population_finite P (p x) K
    letI : IsFiniteMeasure (μ x) := inferInstanceAs (IsFiniteMeasure ((P.pop (p x) K).law.map (P.mask c)))
    have hnull : SameNull (μ x) (μ a) := he x hx
    ext w
    change w ∈ matrixKer (Pop x) ↔ w ∈ AEKer (μ a) Y
    rw [← hker]
    unfold Pop
    rw [bounded_window_population_kernel (μ x) hZm hZB]
    exact ⟨fun hw => hnull.2.ae_le hw,fun hw => hnull.1.ae_le hw⟩
  let g (i j : Fin d) (u : Row K) := Z u i * Z u j
  have hg (i j : Fin d) : Measurable (g i j) :=
    ((measurable_pi_apply i).comp hZm).mul ((measurable_pi_apply j).comp hZm)
  have hgB (i j : Fin d) : ∃ A : ℝ, ∀ u, |g i j u| ≤ A :=
    ⟨1,fun u => by
      simp only [g,abs_mul]
      simpa only [one_mul] using mul_le_mul (hZB u i) (hZB u j) (abs_nonneg _) zero_le_one⟩
  have hLim (x : α) (i j : Fin d) : P.realLimit (p x) c (g i j ∘ Prod.fst) = Pop x i j := by
    change _ = ∫ u, g i j u ∂(P.pop (p x) K).law.map (P.mask c)
    exact (integral_map (measurable_mask (P := P) c).aemeasurable
      (hg i j).aestronglyMeasurable).symm
  have hPopCont : ContinuousOn Pop G := by
    apply continuousOn_pi.2
    intro i
    apply continuousOn_pi.2
    intro j
    exact (ht (g i j) (hg i j) (hgB i j)).1.2.congr (fun x _ => (hLim x i j).symm)
  obtain ⟨δ,hδ,hClose⟩ := compact_matrix_rank_tolerance hG hPopCont R (fun x hx =>
    (gram_rank_of_kernel_eq (Pop x) N (hPop x hx)).ge)
  have hEntry (i j : Fin d) : Rate (Filter.principal B) (fun n =>
      matsLaw M (Width n) {W | δ ≤ |Emp n W i j - Pop (r n) i j|}) := by
    intro s
    obtain ⟨A,hA,htail⟩ := (ht (g i j) (hg i j) (hgB i j)).2 δ hδ s
    refine ⟨A,hA,htail.mono fun n hn => (measure_mono ?_).trans hn⟩
    intro W hW
    refine ⟨Set.mem_univ _,Or.inl ?_⟩
    rw [hLim]
    exact hW
  have hLower := matrix_rate_of_entries (F := Filter.principal B) hδ Emp (Pop ∘ r) hEntry
  refine ⟨N,rfl,?_⟩
  intro s
  obtain ⟨A,hA,hN⟩ := gram_kernel_inclusion_of_zero P v c hz Y hY s
  obtain ⟨A',hA',hL⟩ := hLower s
  refine ⟨A+A',ENNReal.add_ne_top.2 ⟨hA,hA'⟩,?_⟩
  filter_upwards [hN,hL,(Filter.mem_principal.2 (Set.Subset.rfl : B ⊆ B))] with n h1 h2 hn
  rw [ENNReal.add_div]
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans (add_le_add h1 h2))
  intro W hW
  by_contra H
  have hinc : N ≤ matrixKer (gram P v c (Y ∘ Prod.fst) n W) := by
    by_contra hno
    exact H (Or.inl hno)
  have hnear : ‖Emp n W - Pop (r n)‖ < δ := lt_of_not_ge fun hno => H (Or.inr hno)
  have hRank : R ≤ (Emp n W).rank := hClose (r n) (hr n hn) (Emp n W) hnear
  have hSmall : matrixKer (gram P v c (Y ∘ Prod.fst) n W) ≤ matrixKer (Emp n W) := by
    intro w hw
    have hOriginal := (active_gram_kernel (n.2 c) (le_outerWidth n.1 c)
      (fun i => Y (Program.observe P v c (k := K) n W i).1) w).1 hw
    apply (active_gram_kernel (n.2 c) (le_outerWidth n.1 c)
      (fun i => Z (Program.observe P v c (k := K) n W i).1) w).2
    intro i
    rw [hsum]
    by_cases hi : ‖Y (Program.observe P v c (k := K) n W (Fin.castLE (le_outerWidth n.1 c) i)).1‖ ≤ (m : ℝ)
    · simp only [Y',if_pos hi,hOriginal i,zero_div]
    · simp [Y',hi]
  have hDim : Module.finrank ℝ (matrixKer (Emp n W)) ≤ Module.finrank ℝ N := by
    rw [gram_rank_of_kernel_eq (Emp n W) _ rfl] at hRank
    unfold R at hRank
    have hD : Module.finrank ℝ (matrixKer (Emp n W)) ≤ d := by
      simpa only [Module.finrank_fintype_fun_eq_card,Fintype.card_fin] using (matrixKer (Emp n W)).finrank_le
    omega
  have hFinal : N = matrixKer (gram P v c (Y ∘ Prod.fst) n W) :=
    Submodule.eq_of_le_of_finrank_le hinc ((Submodule.finrank_mono hSmall).trans hDim)
  exact hW.elim (fun h => h hFinal.symm)
    (fun h => h (gram_rank_of_kernel_eq _ _ hFinal.symm))

/-- The full rigidity hypothesis supplies the common class null law used by the Gram argument. -/
lemma gram_from_box {α : Type*} [TopologicalSpace α] {G : Set α} {B : Set (PosProfile C)}
    (p : α → Scales) (r : PosProfile C → α) {a : α} (ha : a ∈ G) (hG : IsCompact G)
    (hr : ∀ n ∈ B, r n ∈ G) (he : Rigid P G p K)
    (hz : ZeroStable P v c K (Filter.principal B) (P.classLaw (p a) K c))
    (ht : ∀ g : Row K → ℝ, Measurable g → (∃ D : ℝ, ∀ u, |g u| ≤ D) →
      CentersContinuous P G p c (g ∘ Prod.fst) ∧
      P.Tails (Filter.principal B) v K c (g ∘ Prod.fst) (fun n => p (r n)) (allDraws M)) :
    GramStable P v c K (Filter.principal B) (P.classLaw (p a) K c) :=
  gram_from_box_of_null P v c p r ha hG hr
    (fun x hx => (he x hx a ha).1 K le_rfl |>.2 c) hz ht

end TensorEngine.BorelFeedback.VarDim
