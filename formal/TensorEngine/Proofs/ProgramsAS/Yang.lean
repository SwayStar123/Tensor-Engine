-- owner: S-G5b
/- Yang's rank stability (`YangRankStable`) gives the rank hypotheses of the NETSOR⊤+ theorems: a zero limit pivot
   makes the limit Gram matrix of the class keep its rank when the use is added (`rank_insert_of_rel`), so a.s. for
   large n the executed input is in the span of the earlier ones and its empirical pivot is 0
   (`ae_eventually_pivot_zero`). Under any coupling this gives `RankStableG` (a.s. eventually ⇒ in probability);
   under the independent product coupling it gives `RankStableI SummableRate` (second Borel–Cantelli). -/
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.YangDefs
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx cls cholRec matsLaw stdPi LocPL)
open Programs.GenX

/-! ### Linear algebra -/

/-- Adding an index u whose row and column of Γ are the same combination of those of S keeps the rank of Γ. -/
lemma rank_insert_of_rel (Γ : ℕ → ℕ → ℝ) (S : Finset ℕ) {u : ℕ} (β : ℕ → ℝ)
    (hcol : ∀ a, Γ a u = ∑ s ∈ S, β s * Γ a s) (hrow : ∀ b, Γ u b = ∑ s ∈ S, β s * Γ s b) :
    (Matrix.of fun a b : (insert u S : Finset ℕ) => Γ a b).rank = (Matrix.of fun a b : S => Γ a b).rank := by
  classical
  set A := Matrix.of fun a b : (insert u S : Finset ℕ) => Γ a b
  set B := Matrix.of fun a b : S => Γ a b
  let ι : S → (insert u S : Finset ℕ) := fun s => ⟨s, mem_insert_of_mem s.2⟩
  let P : Matrix S (insert u S : Finset ℕ) ℝ := Matrix.of fun s a => if (a : ℕ) = u then β s else
    if (a : ℕ) = s then 1 else 0
  have hP : ∀ g : ℕ → ℝ, g u = ∑ s ∈ S, β s * g s → ∀ a : (insert u S : Finset ℕ), ∑ s : S, P s a * g s = g a := by
    intro g hg a
    by_cases ha : (a : ℕ) = u
    · simp only [P, Matrix.of_apply, ha, ite_true]
      rw [hg, ← Finset.sum_coe_sort S]
    · have haS : (a : ℕ) ∈ S := (mem_insert.1 a.2).resolve_left ha
      simp only [P, Matrix.of_apply, ha, ite_false, ite_mul, one_mul, zero_mul]
      rw [Finset.sum_coe_sort S (fun s => if (a : ℕ) = s then g s else 0), Finset.sum_ite_eq]
      simp [haS]
  have hA : A = P.transpose * B * P := by
    ext a b
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    have hin : ∀ t : S, ∑ s : S, P s a * B s t = Γ a t := fun t =>
      hP (fun x => Γ x t) (hrow t) a
    simp only [hin]
    rw [show ∑ t : S, Γ a t * P t b = ∑ t : S, P t b * Γ a t from sum_congr rfl fun _ _ => mul_comm _ _]
    exact (hP (fun x => Γ a x) (hcol a) b).symm
  refine le_antisymm ?_ ?_
  · rw [hA]
    exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)
  · exact Matrix.rank_submatrix_le A ι ι

/-- If adding x_u keeps the rank of the columns (x_t)_(t ∈ S), x_u is a combination of them. -/
lemma mem_span_of_rank_eq {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) (u : ℕ)
    (h : (Matrix.of fun (j : Fin n) (t : (insert u S : Finset ℕ)) => x t j).rank
      = (Matrix.of fun (j : Fin n) (t : S) => x t j).rank) :
    ∃ c : S → ℝ, ∑ s, c s • x s = x u := by
  classical
  rw [Matrix.rank_eq_finrank_span_cols, Matrix.rank_eq_finrank_span_cols] at h
  have hle : Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : S) => x t j).transpose)
      ≤ Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : (insert u S : Finset ℕ)) => x t j).transpose) :=
    Submodule.span_mono fun v ⟨s, hs⟩ => ⟨⟨s, mem_insert_of_mem s.2⟩, hs⟩
  have heq := Submodule.eq_of_le_of_finrank_eq hle h.symm
  have hu : x u ∈ Submodule.span ℝ (Set.range (Matrix.of fun (j : Fin n) (t : S) => x t j).transpose) := by
    rw [heq]
    exact Submodule.subset_span ⟨⟨u, mem_insert_self u S⟩, rfl⟩
  exact (Submodule.mem_span_range_iff_exists_fun ℝ).1 hu

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- The earlier uses of the class of u. -/
def earlier (u : ℕ) : Finset ℕ := (range u).filter fun s => cls mat tr s = cls mat tr u

lemma sum_earlier {u : ℕ} (F : ℕ → ℝ) :
    (∑ s : Fin u, if cls mat tr s = cls mat tr u then F s else 0) = ∑ s ∈ earlier mat tr u, F s := by
  rw [earlier, sum_filter, Finset.sum_range (fun s => if cls mat tr s = cls mat tr u then F s else 0)]

/-- If the executed input preserves rank, its empirical pivot vanishes. -/
lemma pivot_zero_of_executed_rank_eq {n u : ℕ} (Ws : Idx M n → ℝ)
    (h : (Matrix.of fun (j : Fin n) (t : (insert u (earlier mat tr u) : Finset ℕ)) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank =
      (Matrix.of fun (j : Fin n) (t : earlier mat tr u) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank) :
    empPivot mat tr σ φ ψ n u Ws = 0 := by
  set x := xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws)
  obtain ⟨c, hc⟩ := mem_span_of_rank_eq x (earlier mat tr u) u
    h
  classical
  refine empPivot_eq_zero_of_rel mat tr σ φ ψ Ws
    (fun s => if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) fun j => ?_
  show x u j = _
  rw [sum_earlier mat tr (fun s => (if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) * x s j), ← hc,
    Finset.sum_apply, ← Finset.sum_coe_sort (earlier mat tr u)]
  exact sum_congr rfl fun s _ => by simp

/-- **A zero limit pivot keeps the rank of the limit Gram matrix** of the earlier inputs of its class. -/
lemma limit_rank_eq (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0) :
    (Matrix.of fun a b : (insert u (earlier mat tr u) : Finset ℕ) =>
        gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b).rank
      = (Matrix.of fun a b : earlier mat tr u => gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b).rank := by
  set θ := thetaStarG mat tr σ φ ψ K u
  obtain ⟨β, hβ⟩ := limit_span_of_pivot_zero mat tr σ ψ hφ hu h0
  have hX : ∀ a, Plx fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  have hrel : ∀ ξ, inpM σ φ θ u u (zG mat tr σ φ u θ ξ)
      = ∑ s ∈ earlier mat tr u, β s * inpM σ φ θ u s (zG mat tr σ φ u θ ξ) := fun ξ => by
    rw [hβ ξ, sum_earlier mat tr (fun s => β s * inpM σ φ θ u s (zG mat tr σ φ u θ ξ))]
  have hlin : ∀ a, gramG mat tr σ φ u θ a u = ∑ s ∈ earlier mat tr u, β s * gramG mat tr σ φ u θ a s := fun a => by
    unfold gramG
    simp_rw [hrel, Finset.mul_sum]
    rw [integral_finsetSum _ fun s _ => ?_]
    · refine sum_congr rfl fun s _ => ?_
      rw [← integral_const_mul]
      exact integral_congr_ae (Eventually.of_forall fun ξ => by simp only; ring)
    · exact (integrable_mul_plx (hX a) (hX s)).const_mul (β s) |>.congr
        (Eventually.of_forall fun ξ => by simp only; ring)
  refine rank_insert_of_rel _ _ β hlin fun b => ?_
  rw [show gramG mat tr σ φ u θ u b = gramG mat tr σ φ u θ b u from
    integral_congr_ae (Eventually.of_forall fun ξ => mul_comm _ _), hlin b]
  exact sum_congr rfl fun s _ => by
    rw [show gramG mat tr σ φ u θ b s = gramG mat tr σ φ u θ s b from
      integral_congr_ae (Eventually.of_forall fun ξ => mul_comm _ _)]

lemma earlier_cls {u : ℕ} : ∀ t ∈ earlier mat tr u, t ≤ u ∧ cls mat tr t = cls mat tr u := fun t ht => by
  obtain ⟨h1, h2⟩ := mem_filter.1 ht
  exact ⟨(mem_range.1 h1).le, h2⟩

lemma insert_earlier_cls {u : ℕ} : ∀ t ∈ insert u (earlier mat tr u), t ≤ u ∧ cls mat tr t = cls mat tr u :=
  fun t ht => by
    rcases mem_insert.1 ht with rfl | ht
    · exact ⟨le_rfl, rfl⟩
    · exact earlier_cls mat tr t ht

/-- **A zero limit pivot and executed ranks equal to the limit Gram ranks (with and without u) make the empirical
    pivot 0**: adding u keeps the limit rank (`limit_rank_eq`), hence the executed one, so x̃^u is in the span. -/
lemma pivot_zero_of_ranks (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0) {n : ℕ}
    (Ws : Idx M n → ℝ)
    (e1 : (Matrix.of fun (j : Fin n) (t : (insert u (earlier mat tr u) : Finset ℕ)) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank
      = (Matrix.of fun a b : (insert u (earlier mat tr u) : Finset ℕ) =>
        gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b).rank)
    (e2 : (Matrix.of fun (j : Fin n) (t : earlier mat tr u) =>
        xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) t j).rank
      = (Matrix.of fun a b : earlier mat tr u => gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b).rank) :
    empPivot mat tr σ φ ψ n u Ws = 0 :=
  pivot_zero_of_executed_rank_eq mat tr σ Ws
    (e1.trans ((limit_rank_eq mat tr σ hφ hu h0).trans e2.symm))

/-- **Yang's rank stability makes the empirical pivot of a zero-limit-pivot use vanish, a.s. for large n.** -/
theorem ae_eventually_pivot_zero (hφ : JointPL φ) {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {W : ∀ n, Ω → Idx M n → ℝ} {K : ℕ} (hY : YangRankStable mat tr σ φ ψ P W K) {u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, empPivot mat tr σ φ ψ n u (W n ω) = 0 := by
  filter_upwards [hY u hu _ (insert_earlier_cls mat tr), hY u hu _ (earlier_cls mat tr)] with ω h1 h2
  filter_upwards [h1, h2] with n e1 e2
  exact pivot_zero_of_ranks mat tr σ hφ hu h0 (W n ω) e1 e2

/-- The event of a nonzero empirical pivot is measurable. -/
lemma measurableSet_empPivot (hφ : JointPL φ) (hψ : JointPL ψ) (n u : ℕ) :
    MeasurableSet {Ws : Idx M n → ℝ | empPivot mat tr σ φ ψ n u Ws ≠ 0} := by
  have hX := meas_xM σ hφ hψ
  have hSm : MeasurableSet {G : Fin n → Fin u → ℝ | cholRec (cls mat tr) (empGram (xM σ φ ψ) G) u u ≠ 0} := by
    refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
    refine Programs.measurable_cholRec (cls mat tr) (Γ := fun G : Fin n → Fin u → ℝ => empGram (xM σ φ ψ) G)
      (fun a b => ?_) u u
    show Measurable fun G : Fin n → Fin u → ℝ => Programs.ip (xin (xM σ φ ψ) G a) (xin (xM σ φ ψ) G b)
    unfold Programs.ip
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
      ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
  exact (measurable_gvarsTM mat tr σ hX u) hSm

/-! ### Couplings -/

variable {mat tr σ}

/-- **Yang's rank stability under any coupling gives `RankStableG`.** -/
theorem rankStableG_of_yang (hφ : JointPL φ) (hψ : JointPL ψ) {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) {K : ℕ} (hY : YangRankStable mat tr σ φ ψ P W K) :
    RankStableG mat tr σ φ ψ K := fun u j huj hjK _ h0 =>
  tendsto_zero_of_ae_eventually P W hW hlaw (fun n => measurableSet_empPivot mat tr σ hφ hψ n u)
    (by simpa using ae_eventually_pivot_zero mat tr σ hφ hY (huj.trans hjK) h0)

/-- **Yang's rank stability under the independent product coupling gives `RankStableI SummableRate`.** -/
theorem rankStableI_summable_of_yang (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hY : YangRankStable mat tr σ φ ψ (Measure.infinitePi fun n => matsLaw M n) (fun n ω => ω n) K) :
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K := fun u j huj hjK _ h0 =>
  (summable_iff_ae_product (μ := fun n => matsLaw M n) (fun n => measurableSet_empPivot mat tr σ hφ hψ n u)).1
    (by simpa using ae_eventually_pivot_zero mat tr σ hφ hY (huj.trans hjK) h0)

/-! ### TP1/TP2's conditional form, under the product coupling -/

variable (mat tr σ)

/-- The empirical Gram matrix of the inputs converges with bad events in I (stage u ≤ K, under `PivotsOKI I K u`):
    by exact resampling it has the law of the row map's empirical Gram matrix with the empirical parameters, an
    average of a LocPL function (the LLN with a random parameter). -/
lemma empGram_cvI {I : (ℕ → ℝ≥0∞) → Prop} (hI : Rate.RateIdeal I 2) (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ}
    (hu : u ≤ K) (hOK : Rate.PivotsOKI I mat tr σ φ ψ K u) (a b : ℕ) :
    Rate.CvI I (fun n => matsLaw M n) (fun n Ws => empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) a b)
      (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b) := by
  intro ε hε
  have hX := meas_xM σ hφ hψ
  set θs := thetaStarG mat tr σ φ ψ K u
  have hθ := Rate.thetaHatGM_cvI_deg mat tr σ hI hφ hψ hu hOK u le_rfl
  have hlln := Rate.lln_param_I hI ((locPL_inp_zGM mat tr σ φ hφ θs a).mul (locPL_inp_zGM mat tr σ φ hφ θs b))
    (fun n E => thetaHatG mat tr σ φ ψ K u E) (Rate.cvI_norm_parGM hI hθ) ε hε
  convert hlln using 1
  funext n
  set c := gramG mat tr σ φ u θs a b
  have hS : MeasurableSet {G : Fin n → Fin u → ℝ | ε ≤ |empGram (xM σ φ ψ) G a b - c|} := by
    refine measurableSet_le measurable_const (Measurable.abs (Measurable.sub_const ?_ _))
    show Measurable fun G : Fin n → Fin u → ℝ => Programs.ip (xin (xM σ φ ψ) G a) (xin (xM σ φ ψ) G b)
    unfold Programs.ip
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
      ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
  beta_reduce
  rw [show {Ws : Idx M n → ℝ | ε ≤ |empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) a b - c|}
      = gvarsT mat tr (xM σ φ ψ) n u ⁻¹' {G | ε ≤ |empGram (xM σ φ ψ) G a b - c|} from rfl,
    ← Measure.map_apply (measurable_gvarsTM mat tr σ hX u) hS, resampleGen_law mat tr _ hX u,
    Measure.map_apply (measurable_resGen mat tr _ hX u) hS]
  congr 1
  ext E
  have hinv := rowInv_all mat tr σ φ ψ (n := n) (K := K) u hu E
  simp only [Set.mem_preimage, Set.mem_setOf_eq]
  have e : empGram (xM σ φ ψ) (resGen mat tr (xM σ φ ψ) u E) a b = empGramM σ φ (thetaHatG mat tr σ φ ψ K u E)
      (fun i => zG mat tr σ φ u (thetaHatG mat tr σ φ ψ K u E) (E i)) a b := by
    rw [empGramM_eq σ φ ψ _ _ hinv.2.2.2.2.2.2, hinv.1]
  rw [e]
  rfl

/-- **TP1/TP2's conditional rank stability under the product coupling gives `RankStableI SummableRate`**, by
    induction over the uses: if the zero-pivot events before u are summable, the Gram matrices at stage u converge
    summably (`empGram_cvI`), hence a.s. (first Borel–Cantelli), which is the premise with C̊ the limit Gram matrix;
    the conclusion makes the empirical pivot of u vanish a.s. for large n (`pivot_zero_of_ranks`), and the
    independent zero-pivot events are then summable (second Borel–Cantelli). -/
theorem rankStableI_summable_of_yangCond (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hY : YangRankStableCond mat tr σ φ ψ (Measure.infinitePi fun n => matsLaw M n) (fun n ω => ω n) K) :
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K := by
  have key : ∀ u ≤ K, Rate.PivotsOKI Rate.SummableRate mat tr σ φ ψ K u := by
    intro u
    induction u with
    | zero => exact fun _ _ _ _ _ h => absurd h (Nat.not_lt_zero _)
    | succ u ih =>
      intro hu u' j huj hjK hu' hm
      have hOK := ih (Nat.le_of_succ_le hu)
      rcases Nat.lt_succ_iff_lt_or_eq.1 hu' with hlt | rfl
      · exact hOK u' j huj hjK hlt hm
      by_cases h0 : cholRec (cls mat tr) (gramG mat tr σ φ u' (thetaStarG mat tr σ φ ψ K u')) u' u' = 0
      · refine Or.inr ?_
        have huK : u' < K := Nat.lt_of_succ_le hu
        have hgram : ∀ T : Finset ℕ, ∀ᵐ ω ∂(Measure.infinitePi fun n => matsLaw M n), ∀ a ∈ T, ∀ b ∈ T,
            Tendsto (fun n => empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u' (ω n)) a b) atTop
              (𝓝 (gramG mat tr σ φ u' (thetaStarG mat tr σ φ ψ K u') a b)) := fun T => by
          have h : ∀ a b, ∀ᵐ ω ∂(Measure.infinitePi fun n => matsLaw M n),
              Tendsto (fun n => empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u' (ω n)) a b) atTop
                (𝓝 (gramG mat tr σ φ u' (thetaStarG mat tr σ φ ψ K u') a b)) := fun a b =>
            ae_tendsto_of_summable (empGram_cvI mat tr σ Rate.rateIdeal_summableRate hφ hψ huK.le hOK a b) _
              (fun n (ω : ∀ n, Idx M n → ℝ) => ω n) (fun n => measurable_pi_apply n)
              (fun n => Measure.infinitePi_map_eval _ n)
          filter_upwards [ae_all_iff.2 fun a => ae_all_iff.2 (h a)] with ω hω a _ b _
          exact hω a b
        have hev : ∀ᵐ ω ∂(Measure.infinitePi fun n => matsLaw M n), ∀ᶠ n in atTop,
            empPivot mat tr σ φ ψ n u' (ω n) = 0 := by
          filter_upwards [hY u' huK _ (insert_earlier_cls mat tr) _ (hgram _),
            hY u' huK _ (earlier_cls mat tr) _ (hgram _)] with ω h1 h2
          filter_upwards [h1, h2] with n e1 e2
          exact pivot_zero_of_ranks mat tr σ hφ huK h0 (ω n) e1 e2
        exact (summable_iff_ae_product (μ := fun n => matsLaw M n)
          (fun n => measurableSet_empPivot mat tr σ hφ hψ n u')).1 (by simpa using hev)
      · exact Or.inl h0
  intro u j huj hjK hm h0
  rcases key K le_rfl u j huj hjK (huj.trans hjK) hm with h | h
  · exact absurd h0 h
  · exact h

end TensorEngine.ProgramsAS
