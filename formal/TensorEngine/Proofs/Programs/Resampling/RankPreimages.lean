/- Polynomial control of exceptional columns in the Gaussian preimage construction. -/
import TensorEngine.Proofs.Programs.Resampling.RankChart
import TensorEngine.Proofs.Programs.Resampling.RankRelations

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- Earlier uses with a zero limit pivot satisfy the displayed limit output relations. -/
def EarlierLimitRelations (u : ℕ) (β : ℕ → ℕ → ℝ) : Prop :=
  ∀ a < u, p.pivotStar a = 0 → ∀ᵐ ξ ∂(stdPi (a+1)), eg (p.row (a+1) ξ) a =
    ∑ s ∈ ProgramsAS.earlier p.mat p.tr a, β a s * eg (p.row (a+1) ξ) s

set_option maxHeartbeats 1000000 in
/-- Rate-ideal control of the chart exclusions by the finite-column union. -/
lemma chartBad_in_rate (hI : RateIdeal I order) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I u) (β : ℕ → ℕ → ℝ)
    (hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a))
    (hL : EarlierLimitRelations p u β) :
    I (fun n => Limits.weightLaw n u (chartBad (n := n) p β u)) := by
  classical
  let X : InMap := fun {d} => xM p.σ p.φ p.ψ (n := d)
  have hX : Meas X := meas_xM_A p.σ hA.1 hA.2.1
  have hθ := (global_stage_rate hI).2 p hA u hu.le hOK
  have pull {k : ℕ} {A : ∀ n, Set (Fin n → Fin k → ℝ)}
      (hA : I fun n => Limits.weightLaw n k (A n)) :
      I fun n => Limits.weightLaw n (k+1) (initCol ⁻¹' A n) := by
    refine hI.mono (fun n => ?_) hA
    have h := Measure.le_map_apply (μ := Limits.weightLaw n (k+1))
      (measurable_initCol n k).aemeasurable (A n)
    rwa [weightLaw_map_initCol] at h
  have hmeasRel {k : ℕ} : MeasurableSet {z : Fin (k+1) → ℝ | RelAt p.mat p.tr β k z} := by
    refine measurableSet_eq_fun (Programs.Measurable.measurable_eg _ _) (Finset.measurable_sum _ fun s _ => ?_)
    by_cases hs : cls p.mat p.tr s = cls p.mat p.tr k
    · simpa only [if_pos hs] using (Programs.Measurable.measurable_eg (k+1) s).const_mul (β k s)
    · simpa only [if_neg hs] using (measurable_const : Measurable fun _ : Fin (k+1) → ℝ => (0 : ℝ))
  suffices hall : ∀ k ≤ u, I (fun n => Limits.weightLaw n k (chartBad (n := n) p β k)) from hall u le_rfl
  intro j
  induction j with
  | zero =>
    intro _
    simp only [chartBad, measure_empty]
    exact hI.zero
  | succ k ih =>
    intro hk
    have hku : k < u := hk
    have hkK := hku.trans hu
    let A1 (n : ℕ) := initCol ⁻¹' chartBad (n := n) p β k
    let A2 (n : ℕ) := {E : Fin n → Fin (k+1) → ℝ | ∃ i, initCol E ∉ chartGood p i k}
    let A3 (n : ℕ) := {E : Fin n → Fin (k+1) → ℝ |
      p.pivotStar k = 0 ∧ ∃ i, ¬ RelAt p.mat p.tr β k (resGen p.mat p.tr X (k+1) E i)}
    let N := {ξ : Fin (k+1) → ℝ | p.pivotStar k = 0 ∧ ¬ RelAt p.mat p.tr β k (p.row (k+1) ξ)}
    let A4 (n : ℕ) := ⋃ i : Fin n, {E : Fin n → Fin (k+1) → ℝ |
      E ∈ allGood (chartGood p i) (k+1) ∧ colRow (chartCoordinate p i) (k+1) E ∈ N}
    have h1 : I fun n => Limits.weightLaw n (k+1) (A1 n) := pull (ih hku.le)
    have h2 : I fun n => Limits.weightLaw n (k+1) (A2 n) := by
      by_cases h0 : p.pivotStar k = 0
      · refine hI.of_eq_zero fun n => ?_
        rw [show A2 n = ∅ from Set.eq_empty_of_forall_notMem fun E ⟨i, hi⟩ =>
          hi ⟨hkK, fun hn => (hn h0).elim⟩, measure_empty]
      let θ (n : ℕ) (E : Fin n → Fin k → ℝ) := thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E
      let T (t : Fin k) (θ : ParG k) (ξ : Fin k → ℝ) :=
        if cls p.mat p.tr t = oppClass p.mat p.tr k then sg (stG p.mat p.tr p.σ p.φ k θ ξ) 1 t ^ 2 else 0
      let Q (θ : ParG k) (ξ : Fin k → ℝ) := (∑ t, T t θ ξ)^2
      have hS := locReg_stGA p.mat p.tr p.σ hA.1 k (p.star k) (contAt_star p.mat p.tr p.σ hA hkK.le)
      have hT (t : Fin k) : LocReg (T t) (p.star k) := by
        have ht := locReg_sg hS 1 t
        exact LocReg.ite_const _ (by simpa only [sq] using ht.mul ht)
      have hSum := LocReg.finset_sum Finset.univ fun t _ => hT t
      have hQ : LocReg Q (p.star k) := LocReg.congr (fun θ ξ => (sq _).symm) (hSum.mul hSum)
      have hL' := lln_param_reg_I hI hQ θ (cvI_norm_parGM hI (hθ k hku.le))
      let c := ∫ ξ, Q (p.star k) ξ ∂(stdPi k)
      let Mass (n : ℕ) := {E : Fin n → Fin k → ℝ |
        ∃ i, oppMass p.mat p.tr p.σ p.φ p.ψ p.K k E i = 1}
      have hMass : I fun n => Limits.weightLaw n k (Mass n) := by
        refine hI.mono_eventually (fun _ => prob_le_one) ?_ (hL' 1 one_pos)
        filter_upwards [eventually_ge_atTop ⌈c+1⌉₊] with n hn
        refine measure_mono fun E ⟨i, hi⟩ => ?_
        have hn0 : 0 < (n : ℝ) := Nat.cast_pos.2 (Fin.pos i)
        have hSi : (∑ t, T t (θ n E) (E i)) = (n : ℝ) := by
          have hh : oppMass p.mat p.tr p.σ p.φ p.ψ p.K k E i = (∑ t, T t (θ n E) (E i)) / n := by
            rw [Finset.sum_div]
            unfold oppMass
            exact Finset.sum_congr rfl fun t _ => by
              by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k <;> simp [T, θ, dirHat, ht]
          rwa [hh, div_eq_one_iff_eq hn0.ne'] at hi
        have hle : (n : ℝ) ≤ (∑ j, Q (θ n E) (E j)) / n := by
          rw [le_div_iff₀ hn0, ← sq]
          have hh : Q (θ n E) (E i) = (n : ℝ)^2 := by simp only [Q, hSi]
          rw [← hh]
          exact Finset.single_le_sum (f := fun j => Q (θ n E) (E j))
            (fun j _ => sq_nonneg _) (Finset.mem_univ i)
        have hC : c + 1 ≤ (n : ℝ) := (Nat.le_ceil _).trans (by exact_mod_cast hn)
        exact (by
          change (1 : ℝ) ≤ |(∑ j, Q (θ n E) (E j)) / n - c|
          exact (show (1 : ℝ) ≤ _ by linarith).trans (le_abs_self _))
      have hstar : p.star (k+1) (Fin.last k) (Fin.last k) 0 = p.pivotStar k := by
        rw [← pivotStar_last p k]
        simp only [pg, dite_eq_left (Nat.lt_succ_self k)] <;> rfl
      have hP := (hθ (k+1) hk (Fin.last k) (Fin.last k) 0).congr_lim hstar
      let D (n : ℕ) : Set (Fin n → Fin (k+1) → ℝ) := {E |
        |p.pivotStar k| ≤ |thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K (k+1) E
          (Fin.last k) (Fin.last k) 0 - p.pivotStar k|}
      have hD : I fun n => Limits.weightLaw n (k+1) (D n) := hP _ (abs_pos.2 h0)
      refine hI.mono (fun n => (measure_mono (s := A2 n) (t := D n ∪ initCol ⁻¹' Mass n) ?_).trans
        (measure_union_le _ _)) (hI.add hD (pull hMass))
      intro E hE
      obtain ⟨i, hi⟩ := hE
      have hEq : NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i (initCol E) (Function.update 0 i 1) =
          NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i (initCol E) (Function.update 0 i 0) := by
        by_contra hn
        exact hi ⟨hkK, fun _ => hn⟩
      rw [newCoord_update p.mat p.tr p.σ p.φ p.ψ hkK i (initCol E) 0 1, mul_one] at hEq
      have hh : pivHat p.mat p.tr p.σ p.φ p.ψ p.K k (initCol E) *
          (1 - oppMass p.mat p.tr p.σ p.φ p.ψ p.K k (initCol E) i) = 0 := by linarith
      rcases mul_eq_zero.mp hh with hp | hm
      · apply Or.inl
        change |p.pivotStar k| ≤ |thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K (k+1) E
          (Fin.last k) (Fin.last k) 0 - p.pivotStar k|
        have heq : thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K (k+1) E
            (Fin.last k) (Fin.last k) 0 = pivHat p.mat p.tr p.σ p.φ p.ψ p.K k (initCol E) := by
          change growP _ _ (Fin.last k) (Fin.last k) 0 = _
          rw [growP_lastM] <;> rfl
        rw [heq, hp, zero_sub, abs_neg]
      · exact Or.inr ⟨i, by linarith⟩
    have h3 : I fun n => Limits.weightLaw n (k+1) (A3 n) := by
      by_cases h0 : p.pivotStar k = 0
      · refine hI.mono (fun n => ?_) (hb k hku h0)
        let S : Set (Fin n → Fin (k+1) → ℝ) := ⋃ i, (fun G : Fin n → Fin (k+1) → ℝ => G i) ⁻¹'
          {z | RelAt p.mat p.tr β k z}ᶜ
        have hSm : MeasurableSet S := MeasurableSet.iUnion fun i => hmeasRel.compl.preimage (measurable_pi_apply i)
        have hA3 : A3 n = resGen p.mat p.tr X (k+1) ⁻¹' S := by
          ext E
          simp only [A3, S, h0, true_and, Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_iUnion, Set.mem_compl_iff]
        rw [hA3, ← Measure.map_apply (measurable_resGen p.mat p.tr X hX (k+1)) hSm,
          ← resampleGen_law p.mat p.tr X hX (k+1), Measure.map_apply (measurable_gvarsTM p.mat p.tr p.σ hX (k+1)) hSm]
        refine measure_mono fun W hW hrel => ?_
        obtain ⟨i, hi⟩ := Set.mem_iUnion.1 hW
        apply hi
        have hinput (i : Fin n) : p.input k k n W i =
            ∑ s : Fin k, if cls p.mat p.tr s = cls p.mat p.tr k then β k s * p.input k s n W i else 0 := by
          exact (hrel i).trans ((ProgramsAS.sum_earlier p.mat p.tr
            (u := k) (fun s => β k s * p.input k s n W i)).symm)
        exact gvar_rel_of_input_rel p.mat p.tr X (Nat.lt_succ_self k) W (β k) hinput i
      · refine hI.of_eq_zero fun n => ?_
        rw [show A3 n = ∅ from Set.eq_empty_of_forall_notMem fun E hE => h0 hE.1, measure_empty]
    have hNm : MeasurableSet N :=
      (MeasurableSet.const _).inter (hmeasRel.compl.preimage
        (measurable_pi_iff.2 fun j => (pb_global_row hA hkK j).1))
    have hN0 : stdPi (k+1) N = 0 := by
      by_cases h0 : p.pivotStar k = 0
      · apply measure_eq_zero_iff_ae_notMem.2
        filter_upwards [hL k hku h0] with ξ hξ
        intro hN
        exact hN.2 (by
          exact hξ.trans ((ProgramsAS.sum_earlier p.mat p.tr (u := k)
            (fun s => β k s * eg (p.row (k+1) ξ) s)).symm))
      · rw [show N = ∅ from Set.eq_empty_of_forall_notMem fun ξ hξ => h0 hξ.1, measure_empty]
    have h4 : I fun n => Limits.weightLaw n (k+1) (A4 n) :=
      hI.of_eq_zero fun n => measure_iUnion_null fun i =>
        colRow_null (chartCoordinate_measurable p hA i) (chartGood_measurable p hA i)
          (chartCoordinate_affine p i) (k+1) N hNm hN0
    refine hI.mono (fun n => ?_) (hI.add (hI.add (hI.add h1 h2) h3) h4)
    have hsub : chartBad (n := n) p β (k+1) ⊆ A1 n ∪ A2 n ∪ A3 n ∪ A4 n := by
      intro E hE
      simp only [chartBad, Set.mem_ofPred_eq] at hE
      by_cases hprev : initCol E ∈ chartBad p β k
      · exact Or.inl (Or.inl (Or.inl hprev))
      by_cases hGood : ∃ i, initCol E ∉ chartGood p i k
      · exact Or.inl (Or.inl (Or.inr hGood))
      obtain ⟨i, hi⟩ := hE.resolve_left hprev
      rcases hi with hi | hi | hi
      · exact (hGood ⟨i, hi⟩).elim
      · exact Or.inl (Or.inr ⟨hi.1, i, hi.2⟩)
      · exact Or.inr (Set.mem_iUnion.2 ⟨i,
          ⟨chart_allGood p β i k (initCol E) hprev, not_not.mp (fun h => hGood ⟨i, h⟩)⟩, hi⟩)
    exact (measure_mono hsub).trans ((measure_union_le _ _).trans
      (add_le_add ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)) le_rfl))

/-- Off a rate-ideal event, each resampled row has a Gaussian preimage avoiding the given null set. -/
lemma gaussian_preimages_off_rate (hI : RateIdeal I order) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I u) (β : ℕ → ℕ → ℝ)
    (hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a))
    (hL : EarlierLimitRelations p u β) (N : Set (Fin u → ℝ))
    (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    I (fun n => Limits.weightLaw n u {E | ∃ i, ¬ ∃ ξ ∉ N,
      p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i}) := by
  refine hI.mono (fun n => ?_) (chartBad_in_rate p hI hA hu hOK β hb hL)
  let μ := Limits.weightLaw n u
  let B := chartBad (n := n) p β u
  let Q : Fin n → Set (Fin n → Fin u → ℝ) := fun i =>
    {E | E ∉ B ∧ NonSmooth.colRow (chartCoordinate p i) u E ∈ N}
  have hQ : μ (⋃ i, Q i) = 0 :=
    measure_iUnion_null fun i => chartRow_null p hA β u i N hN hnull
  have hsub : {E | ∃ i, ¬ ∃ ξ ∉ N,
      p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i} ⊆ B ∪ ⋃ i, Q i := by
    rintro E ⟨i, hi⟩
    by_cases hB : E ∈ B
    · exact Or.inl hB
    · refine Or.inr (Set.mem_iUnion.2 ⟨i, hB, ?_⟩)
      by_contra hnot
      exact hi ⟨_, hnot, chartRow_exact p β hu.le E hB i⟩
  exact (measure_mono (μ := μ) hsub).trans ((measure_union_le _ _).trans_eq (by rw [hQ, add_zero]))

/-- On a row admitting a nonexceptional Gaussian preimage, moment independence transfers the limit input relation. -/
lemma exact_from_preimages (hI : RateIdeal I order) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) (hz : p.pivotStar u = 0)
    (β : ℕ → ℝ)
    (hpre : ∀ (N : Set (Fin u → ℝ)), MeasurableSet N → stdPi u N = 0 →
      I (fun n => Limits.weightLaw n u {E | ∃ i, ¬ ∃ ξ ∉ N,
        p.row u ξ = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i}))
    (hspan : ∀ᵐ ξ ∂(stdPi u), p.starInput u u ξ =
       ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.starInput u s ξ) :
    ExactInI p I u β := by
  let S := ProgramsAS.earlier p.mat p.tr u
  let X : InMap := fun {d} => xM p.σ p.φ p.ψ (n := d)
  let N := {ξ | p.starInput u u ξ ≠ ∑ s ∈ S, β s * p.starInput u s ξ}
  have hp (a : ℕ) : Measurable (p.starInput u a) :=
    NonSmooth.measurable_inp_zGA p.mat p.tr p.σ hA.1 (p.star u) a
  have hNm : MeasurableSet N :=
    (measurableSet_eq_fun (hp u) (Finset.measurable_sum _ fun s _ => measurable_const.mul (hp s))).compl
  have hN0 : stdPi u N = 0 := by
    rw [ae_iff] at hspan
    exact hspan
  have hX : Meas X := NonSmooth.meas_xM_A p.σ hA.1 hA.2.1
  obtain ⟨hU, hS⟩ := hMF u hu hz
  refine hI.mono (fun n => ?_) (hpre N hNm hN0)
  let A : Set (Fin n → Fin u → ℝ) :=
    ⋃ i : Fin n, {G | xin X G u i ≠ ∑ s ∈ S, β s * xin X G s i}
  have hxin (a : ℕ) (i : Fin n) : Measurable fun G : Fin n → Fin u → ℝ => xin X G a i :=
    (measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)
  have hAm : MeasurableSet A := MeasurableSet.iUnion fun i =>
    (measurableSet_eq_fun (hxin u i)
      (Finset.measurable_sum _ fun s _ => measurable_const.mul (hxin s i))).compl
  have heq : {W | ¬ ∀ i, p.input u u n W i = ∑ s ∈ S, β s * p.input u s n W i} =
      p.rows u n ⁻¹' A := by
    ext W
    simp only [A, Set.mem_preimage, Set.mem_iUnion, Set.mem_ofPred_eq, not_forall, Spec.input] <;> rfl
  rw [heq]
  calc
    _ = ((matsLaw M n).map (p.rows u n)) A :=
      (Measure.map_apply (measurable_gvarsTM p.mat p.tr p.σ hX u) hAm).symm
    _ = ((Limits.weightLaw n u).map (resGen p.mat p.tr X u)) A :=
      congrArg (fun μ : Measure _ => μ A) (resampleGen_law p.mat p.tr X hX u)
    _ = Limits.weightLaw n u (resGen p.mat p.tr X u ⁻¹' A) :=
      Measure.map_apply (measurable_resGen p.mat p.tr X hX u) hAm
    _ ≤ _ := by
      refine measure_mono fun E hE => ?_
      obtain ⟨i, hi⟩ := Set.mem_iUnion.1 hE
      refine ⟨i, ?_⟩
      rintro ⟨ξ, hξ, hrow⟩
      have hsame (a : ℕ) (ha : a ≤ u) (hm : MomentFreeAt p.φ a) :
          xin X (resGen p.mat p.tr X u E) a i = p.starInput u a ξ := by
        rw [xin_xM p.σ p.φ p.ψ _ ha]
        unfold Spec.starInput inpM
        rw [dif_pos ha]
        exact congrArg (p.σ a * ·)
          ((hm _ _ _).trans (congrArg (fun v => p.φ a _ (fun b => v (Fin.castLE ha b))) hrow.symm))
      apply hi
      rw [hsame u le_rfl hU]
      have hr : p.starInput u u ξ = ∑ s ∈ S, β s * p.starInput u s ξ := not_not.mp hξ
      rw [hr]
      refine Finset.sum_congr rfl fun s hs => ?_
      obtain ⟨hsu, hcls⟩ := Finset.mem_filter.1 hs
      exact congrArg (β s * ·) ((hsame s (Finset.mem_range.1 hsu).le
        (hS s (Finset.mem_range.1 hsu) hcls)).symm)

end TensorEngine.Programs.GenX.ParamControlled
