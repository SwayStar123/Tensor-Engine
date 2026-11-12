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

/-- **Yang's rank stability makes the empirical pivot of a zero-limit-pivot use vanish, a.s. for large n.** -/
theorem ae_eventually_pivot_zero (hφ : JointPL φ) {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {W : ∀ n, Ω → Idx M n → ℝ} {K : ℕ} (hY : YangRankStable mat tr σ φ ψ P W K) {u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, empPivot mat tr σ φ ψ n u (W n ω) = 0 := by
  have hS : ∀ t ∈ earlier mat tr u, t ≤ u ∧ cls mat tr t = cls mat tr u := fun t ht => by
    obtain ⟨h1, h2⟩ := mem_filter.1 ht
    exact ⟨(mem_range.1 h1).le, h2⟩
  have hI : ∀ t ∈ insert u (earlier mat tr u), t ≤ u ∧ cls mat tr t = cls mat tr u := fun t ht => by
    rcases mem_insert.1 ht with rfl | ht
    · exact ⟨le_rfl, rfl⟩
    · exact hS t ht
  filter_upwards [hY u hu _ hI, hY u hu _ hS] with ω h1 h2
  filter_upwards [h1, h2] with n e1 e2
  set x := xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u (W n ω))
  obtain ⟨c, hc⟩ := mem_span_of_rank_eq x (earlier mat tr u) u
    (e1.trans ((limit_rank_eq mat tr σ hφ hu h0).trans e2.symm))
  classical
  refine empPivot_eq_zero_of_rel mat tr σ φ ψ (W n ω)
    (fun s => if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) fun j => ?_
  show x u j = _
  rw [sum_earlier mat tr (fun s => (if h : s ∈ earlier mat tr u then c ⟨s, h⟩ else 0) * x s j), ← hc,
    Finset.sum_apply, ← Finset.sum_coe_sort (earlier mat tr u)]
  exact sum_congr rfl fun s _ => by simp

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

/-- Under any coupling, a.s. eventual avoidance of measurable bad sets gives bad-set probabilities → 0. -/
theorem tendsto_zero_of_ae_eventually {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') [IsFiniteMeasure P] (W : ∀ n, Ω' → Ω n)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = μ n) {A : ∀ n, Set (Ω n)}
    (hA : ∀ n, MeasurableSet (A n)) (h : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, W n ω ∉ A n) :
    Tendsto (fun n => μ n (A n)) atTop (𝓝 0) := by
  set B : ℕ → Set Ω' := fun n => ⋃ m ≥ n, W m ⁻¹' A m
  have hBm : ∀ n, MeasurableSet (B n) := fun n =>
    MeasurableSet.biUnion (Set.to_countable _) fun m _ => (hW m) (hA m)
  have hanti : Antitone B := fun n n' hnn' => Set.biUnion_subset_biUnion_left fun m hm => le_trans hnn' hm
  have h0 : P (⋂ n, B n) = 0 := by
    refine measure_eq_zero_iff_ae_notMem.2 ?_
    filter_upwards [h] with ω hω hmem
    obtain ⟨N, hN⟩ := eventually_atTop.1 hω
    obtain ⟨m, hm, hmA⟩ := Set.mem_iUnion₂.1 (Set.mem_iInter.1 hmem N)
    exact hN m hm hmA
  have hlim := tendsto_measure_iInter_atTop (μ := P) (fun n => (hBm n).nullMeasurableSet) hanti
    ⟨0, measure_ne_top P _⟩
  rw [h0] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
  rw [← hlaw n, Measure.map_apply (hW n) (hA n)]
  exact measure_mono (Set.subset_biUnion_of_mem (u := fun m => W m ⁻¹' A m) (le_refl n))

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

end TensorEngine.ProgramsAS
