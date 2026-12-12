import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.ParamControlled.Regularity
import TensorEngine.Proofs.Programs.Measurable.PopGS
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.ProgramsAS.YangBase

open Filter MeasureTheory Topology
open scoped ENNReal

open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- Star input map viewed on the Gaussian prefix space. -/
abbrev Spec.starInput (u a : ℕ) (ξ : Fin u → ℝ) := inpM p.σ p.φ (p.star u) u a (p.row u ξ)

/-- Executed input map, including the input at stage u itself. -/
abbrev Spec.input (u a n : ℕ) (W : Idx M n → ℝ) := xin (xM p.σ p.φ p.ψ) (p.rows u n W) a

/-- Each coordinate of the globally regular starred row is polynomially bounded. -/
lemma pb_global_row {p : Spec M} (hA : p.Global) {u : ℕ} (hu : u ≤ p.K) (i : Fin u) :
    PB (fun ξ => p.row u ξ i) := by
  have hloc := locReg_stGA p.mat p.tr p.σ hA.1 u (p.star u)
    (contAt_star p.mat p.tr p.σ hA hu) i 0
  obtain ⟨hmeas, C, d, _, hC, hb, _⟩ := hloc
  exact ⟨hmeas, C, d, hC, fun ξ => hb (p.star u) ξ (by simp)⟩

/-- Moment clamping leaves the starred row unchanged, giving the same bound in the local class. -/
lemma pb_local_row {p : Spec M} (hA : ClassALoc p) {u : ℕ} (hu : u ≤ p.K) (i : Fin u) :
    PB (fun ξ => p.row u ξ i) := by
  obtain ⟨δ, hδ, hR⟩ := exists_commonRadius p hA
  have h := pb_global_row (classA_clamp p hA hδ hR) hu i
  rw [((thetaStarG_clamp p hδ).1 u hu).2] at h
  exact h

lemma pb_starInput (hA : ClassALoc p) {u a : ℕ} (hu : u ≤ p.K) (ha : a ≤ u) (haK : a < p.K) :
    PB (p.starInput u a) := by
  let m (b : Fin a) := p.mstar b
  have hA' := hA.input a haK
  have hφ : PB (p.φ a m) := by
    obtain ⟨δ, hδ, C, q, hC, hb⟩ := hA'.growth
    exact ⟨hA'.measurable.comp (measurable_const.prodMk measurable_id), C, q, hC,
      fun v => hb m v (show ‖m - m‖ ≤ δ by simpa only [sub_self, norm_zero] using hδ.le)⟩
  have hstar : (fun b : Fin a => pg (p.star u) 4 b b) = m :=
    funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
  have heq : p.starInput u a = fun ξ => p.σ a * p.φ a m (fun b => p.row u ξ (Fin.castLE ha b)) := by
    funext ξ
    simp only [Spec.starInput, inpM, dif_pos ha, hstar]
  rw [heq]
  exact (PB.const _).mul (pb_comp_pb (fun b : Fin a => pb_local_row hA hu (Fin.castLE ha b)) hφ)

/-- Zero pivot gives an L² relation in the earlier same-class inputs. -/
lemma limit_span_of_pb {u : ℕ} (hu : u < p.K) (h0 : p.pivotStar u = 0)
    (hPB : ∀ a ≤ u, PB (p.starInput u a)) :
    ∃ β : (t : ℕ) → ℝ, ∀ᵐ ξ ∂(stdPi u), p.starInput u u ξ =
      ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.starInput u s ξ := by
  classical
  have hL (a : ℕ) : MemLp (p.starInput u a) 2 (stdPi u) := by
    by_cases ha : a ≤ u
    · apply (memLp_two_iff_integrable_sq (hPB a ha).1.aestronglyMeasurable).2
      simpa only [pow_two] using (hPB a ha).integrable_mul (hPB a ha)
    · have heq : p.starInput u a = fun _ => 0 := funext fun ξ => by
        simp [Spec.starInput, inpM, ha]
      rw [heq]
      exact MemLp.zero
  let X (a : ℕ) := (hL a).toLp (p.starInput u a)
  have hG : gramB (innerₗ _) X = gramG p.mat p.tr p.σ p.φ u (p.star u) := by
    funext a b
    change ⟪X a, X b⟫ = _
    rw [L2.inner_def]
    apply integral_congr_ae
    filter_upwards [(hL a).coeFn_toLp, (hL b).coeFn_toLp] with ξ h1 h2
    change ⟪X a ξ, X b ξ⟫ = p.starInput u a ξ * p.starInput u b ξ
    rw [show X a ξ = p.starInput u a ξ from h1, show X b ξ = p.starInput u b ξ from h2,
      real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real, mul_comm]
  have hmem := Programs.Measurable.mem_span_retSet_of_pivot_zero
    (c := cls p.mat p.tr) (X := X) u (by rw [hG]; exact h0)
  let S := ProgramsAS.earlier p.mat p.tr u
  have hsub : X '' Programs.Measurable.retSet (cls p.mat p.tr) (gramB (innerₗ _) X)
      (cls p.mat p.tr u) u ⊆ Set.range (fun s : S => X s) := by
    rintro _ ⟨j, hj, rfl⟩
    exact ⟨⟨j, Finset.mem_filter.2 ⟨Finset.mem_range.2 hj.1, hj.2.1⟩⟩, rfl⟩
  obtain ⟨b, hb⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1
    (Submodule.span_mono hsub hmem)
  let β (j : ℕ) : ℝ := if h : j ∈ S then b ⟨j, h⟩ else 0
  have heq : ∑ j ∈ S, β j • X j = X u := by
    rw [← Finset.sum_coe_sort, ← hb]
    exact Finset.sum_congr rfl fun j _ => by simp [β, j.property]
  refine ⟨β, ?_⟩
  filter_upwards [(hL u).coeFn_toLp, Programs.Measurable.coeFn_sum_smul S β X,
    ae_all_iff.2 fun j => (hL j).coeFn_toLp] with ξ hU hS hX
  rw [heq] at hS
  change X u ξ = p.starInput u u ξ at hU
  rw [← hU, hS]
  exact Finset.sum_congr rfl fun j _ => congrArg (β j * ·) (hX j)

/-- Zero pivot gives an L² relation in the earlier same-class inputs. -/
lemma limit_span_A (hA : ClassALoc p) {u : ℕ} (hu : u < p.K) (h0 : p.pivotStar u = 0) :
    ∃ β : (t : ℕ) → ℝ, ∀ᵐ ξ ∂(stdPi u), p.starInput u u ξ =
      ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.starInput u s ξ := by
  exact limit_span_of_pb p hu h0 (fun a ha => pb_starInput p hA hu.le ha (ha.trans_lt hu))

/-- Exact empirical linear relation, with failures in the rate ideal. -/
def ExactInI (I : (ℕ → ℝ≥0∞) → Prop) (u : ℕ) (β : ℕ → ℝ) : Prop :=
  I fun n => matsLaw M n {W | ¬ ∀ i, p.input u u n W i =
    ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.input u s n W i}

lemma limit_grel_A (hI : RateIdeal I order) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I (u+1)) {β : ℕ → ℝ} (hb : ExactInI p I u β) :
    ∀ᵐ ξ ∂(stdPi (u+1)), eg (p.row (u+1) ξ) u =
      ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * eg (p.row (u+1) ξ) s := by
  let L : (Fin (u+1) → ℝ) → ℝ := fun z =>
    eg z u - ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * eg z s
  have hL : Plx L := LocPL.sub (locPL_eg u)
    (LocPL.finset_sum _ fun s _ => LocPL.mul (LocPL.const (β s)) (locPL_eg s))
  let f z := L z * L z
  obtain ⟨C, q, hpl⟩ := (hL.mul hL).pl
  have hreg : RegAt f (p.row (u+1)) :=
    ⟨(PB.of_pl hpl).2, ae_of_all _ fun _ => hpl.continuous.continuousAt⟩
  let c := ∫ ξ, f (p.row (u+1) ξ) ∂(stdPi (u+1))
  have havg := ((global_stage_rate hI).1 p hA (u+1) hu hOK).2.1 f hpl.continuous.measurable hreg
  have hzero : c = 0 := by
    by_contra hne
    have hdev := havg |c| (abs_pos.2 hne)
    have hs := hI.null (hI.add hdev hb)
    have hcover (n : ℕ) : (1 : ℝ≥0∞) ≤
        matsLaw M n {W | |c| ≤ |(∑ i, f (p.rows (u+1) n W i)) / n - c|} +
        matsLaw M n {W | ¬ ∀ i, p.input u u n W i =
          ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.input u s n W i} := by
      refine (le_of_eq (measure_univ (μ := matsLaw M n)).symm).trans
        ((measure_mono (s := Set.univ) ?_).trans (measure_union_le _ _))
      intro W _
      by_cases hgood : ∀ i, p.input u u n W i =
          ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.input u s n W i
      · apply Or.inl
        have hinput (i : Fin n) : p.input u u n W i =
            ∑ s : Fin u, if cls p.mat p.tr s = cls p.mat p.tr u then β s * p.input u s n W i else 0 := by
          exact (hgood i).trans ((ProgramsAS.sum_earlier p.mat p.tr
            (u := u) (fun s => β s * p.input u s n W i)).symm)
        have hrow (i : Fin n) : L (p.rows (u+1) n W i) = 0 := by
          have hrel := gvar_rel_of_input_rel p.mat p.tr (xM p.σ p.φ p.ψ) (Nat.lt_succ_self u) W β hinput i
          exact sub_eq_zero.mpr (hrel.trans (ProgramsAS.sum_earlier p.mat p.tr
            (u := u) (fun s => β s * eg (p.rows (u+1) n W i) s)))
        simp [f, hrow]
      · exact Or.inr hgood
    obtain ⟨n, hn⟩ := (ENNReal.tendsto_nhds_zero.1 hs (1/2) (by norm_num)).exists
    exact (not_le_of_gt (by norm_num : (1/2 : ℝ≥0∞) < 1)) ((hcover n).trans hn)
  have hpb : PB (fun ξ => L (p.row (u+1) ξ)) :=
    PB.comp_pl hL.pl.choose_spec.choose_spec (fun i => pb_global_row hA hu i)
  have h0 := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg _)
    (hpb.integrable_mul hpb)).1 hzero
  filter_upwards [h0] with ξ hξ
  exact sub_eq_zero.mp (mul_self_eq_zero.mp hξ)

lemma exactInI_implies_pivot {u : ℕ} {β : ℕ → ℝ} (hI : RateIdeal I order)
    (h : ExactInI p I u β) : I (fun n => matsLaw M n {W | p.pivot n u W ≠ 0}) := by
  refine hI.mono (b := fun n => matsLaw M n {W | ¬ ∀ i, p.input u u n W i =
    ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.input u s n W i}) ?_ h
  intro n
  apply measure_mono
  intro W hW hrel
  apply hW
  exact empPivot_eq_zero_of_rel p.mat p.tr p.σ p.φ p.ψ W β fun i =>
    (hrel i).trans ((ProgramsAS.sum_earlier p.mat p.tr
      (u := u) (fun s => β s * p.input u s n W i)).symm)

end TensorEngine.Programs.GenX.ParamControlled
