-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankReadout
import TensorEngine.Proofs.ParamControlled.CovariateMeas
import TensorEngine.Proofs.ProgramsAS.ExecArrays
import TensorEngine.Proofs.ParamControlled.OffRankClamp

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

set_option maxHeartbeats 2000000 in
/-- Compare local and clamped readouts: the first moment escape controls their difference off rank failure. -/
lemma transfer_off_rank_clamp (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (he' : ExtLocal (e.clampedMoments r)) (hg : GlobalNear (e.clampedMoments r) r)
    (hs : ∀ k ≤ e.K, UniformStageOff (e.clampedMoments r) k)
    (hread : ∀ g : (e.clampedMoments r).Test, (e.clampedMoments r).LocalTest g →
      UniformOff (e.clampedMoments r) e.K
        (fun θ n E => resampledAverage (e.clampedMoments r) g θ n E) ((e.clampedMoments r).expect g))
    (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  classical
  let q := e.clampedMoments r
  have hstar := thetaStarG_clamp e.limit hr
  have hm : (fun b : Fin (e.K+1) => q.limit.mstar b) = fun b : Fin (e.K+1) => e.limit.mstar b :=
    funext fun b => hstar.2 b (Nat.lt_succ_iff.1 b.isLt)
  have hz : q.limit.row e.K = e.limit.row e.K := (hstar.1 e.K le_rfl).2
  have hf' : q.LocalTest f := by
    change LocalRegAt f ((fun b : Fin (e.K+1) => q.limit.mstar b), e.center) (q.limit.row e.K)
    rw [hm, hz]
    exact hf
  have hexp : q.expect f = e.expect f := by
    change (∫ ξ, f ((fun b : Fin (e.K+1) => q.limit.mstar b), e.center) (q.limit.row e.K ξ)
      ∂(stdPi e.K)) = ∫ ξ, f ((fun b : Fin (e.K+1) => e.limit.mstar b), e.center)
        (e.limit.row e.K ξ) ∂(stdPi e.K)
    rw [hm, hz]
  intro ε hε
  obtain ⟨η,hη,D,hD,hd⟩ := hread f hf' ε hε
  have htail : ∀ j : Fin (e.K+1), ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ-e.center‖ < δ →
      ∀ n ≥ 1, matsLaw M n ({W | r ≤ |(q.atParam θ).moment j j n W - e.limit.mstar j|} \
        q.badRank θ j n) ≤ C / (n : ℝ≥0∞)^2 := by
    intro j
    have hj : (j : ℕ) ≤ e.K := Nat.lt_succ_iff.1 j.isLt
    obtain ⟨δ,hδ,C,hC,hb⟩ := prefixMoment_uniform q he' hr hg hj (hs j hj) r hr
    refine ⟨δ,hδ,C,hC,fun θ hθ n hn => ?_⟩
    have hmj : q.limit.mstar j = e.limit.mstar j := hstar.2 j hj
    rw [← hmj, prefixMoment_transport q he' θ hj]
    exact hb θ hθ n hn
  choose δ hδ C hC ht using htail
  let d := Finset.univ.inf' Finset.univ_nonempty δ
  have hd0 : 0 < d := (Finset.lt_inf'_iff Finset.univ_nonempty).2 fun j _ => hδ j
  have hdj (j : Fin (e.K+1)) : d ≤ δ j := Finset.inf'_le _ (Finset.mem_univ j)
  have hsum : (∑ j, C j) ≠ ∞ := ENNReal.sum_ne_top.2 fun j _ => hC j
  refine ⟨min η d, lt_min hη hd0, (∑ j, C j)+D, ENNReal.add_ne_top.2 ⟨hsum,hD⟩, ?_⟩
  intro θ hθ n hn
  rw [← single_preimage_transport e he f hf θ n ε]
  let A (j : Fin (e.K+1)) : Set (Idx M n → ℝ) :=
    {W | r ≤ |(q.atParam θ).moment j j n W - e.limit.mstar j|} \ q.badRank θ j n
  let B : Set (Idx M n → ℝ) := {W | ε ≤ |q.average f θ n W - q.expect f|} \ q.badRank θ e.K n
  have hQ (j : ℕ) (hj : j ≤ e.K) (b : ℕ) (hb : b ≤ j) (W : Idx M n → ℝ) :
      (q.atParam θ).moment j b n W = (q.atParam θ).moment e.K b n W :=
    ProgramsAS.momF_gvarsT_restrict q.mat q.tr q.σ (q.atParam θ).φ (q.atParam θ).ψ hj W b hb
  have hRankTransfer (W : Idx M n → ℝ) (j : ℕ) (hj : j ≤ e.K)
      (hW : W ∉ e.badRank θ e.K n)
      (hgood : ∀ b < j, |(q.atParam θ).moment j b n W - e.limit.mstar b| < r) :
      W ∉ q.badRank θ j n := by
    rintro ⟨a,ha,hl,hz,hne⟩
    obtain ⟨_,_,hp⟩ := clamp_prefix_agree e hr θ W hgood
    apply hW
    exact ⟨a,ha.trans_le hj,hl,(clamp_starPivot e hr (ha.le.trans hj)).symm.trans hz,
      fun hz' => hne ((hp a ha.le).trans hz')⟩
  have hcover : ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n) ⊆
      (⋃ j, A j) ∪ B := by
    rintro W ⟨hdev,hW⟩
    by_cases hb : ∃ j ≤ e.K, r ≤ |(q.atParam θ).moment e.K j n W - e.limit.mstar j|
    · let j := Nat.find hb
      have hspec := Nat.find_spec hb
      have hgood b (hbj : b < j) : |(q.atParam θ).moment j b n W - e.limit.mstar b| < r := by
        rw [hQ j hspec.1 b hbj.le W]
        exact lt_of_not_ge fun h => Nat.find_min hb hbj ⟨hbj.le.trans hspec.1,h⟩
      exact Or.inl (Set.mem_iUnion.2 ⟨⟨j,Nat.lt_succ_iff.2 hspec.1⟩,
        by simpa only [A, Set.mem_sdiff, Set.mem_ofPred_eq, hQ j hspec.1 j le_rfl W] using
          And.intro hspec.2 (hRankTransfer W j hspec.1 hW hgood)⟩)
    · have hgood (b : ℕ) (hbk : b < e.K) : |(q.atParam θ).moment e.K b n W - e.limit.mstar b| < r :=
        lt_of_not_ge fun h => hb ⟨b,hbk.le,h⟩
      obtain ⟨hrow,hmom,_⟩ := clamp_prefix_agree e hr θ W hgood
      have havg : q.average f θ n W = e.average f θ n W := by
        have hM : (fun b : Fin (e.K+1) => (q.atParam θ).moment e.K b n W) =
            fun b : Fin (e.K+1) => (e.atParam θ).moment e.K b n W :=
          funext fun b => hmom b (Nat.lt_succ_iff.1 b.isLt)
        change ((∑ i, f ((fun b : Fin (e.K+1) => (q.atParam θ).moment e.K b n W), θ)
          ((q.atParam θ).rows e.K n W i)) / n) =
          (∑ i, f ((fun b : Fin (e.K+1) => (e.atParam θ).moment e.K b n W), θ)
            ((e.atParam θ).rows e.K n W i)) / n
        rw [hM,hrow]
      exact Or.inr ⟨by simpa only [B, Set.mem_ofPred_eq, havg, hexp] using hdev,
        hRankTransfer W e.K le_rfl hW hgood⟩
  have hB' : matsLaw M n B ≤ D / (n : ℝ≥0∞)^2 := by
    exact (single_preimage_transport q he' f hf' θ n ε).le.trans
      (hd θ (hθ.trans_le (min_le_left _ _)) n hn)
  refine (measure_mono hcover).trans ((measure_union_le _ _).trans ?_)
  refine (add_le_add (measure_iUnion_fintype_le _ _) hB').trans ?_
  rw [ENNReal.add_div, div_eq_mul_inv (∑ j, C j), Finset.sum_mul]
  refine add_le_add (Finset.sum_le_sum fun j _ => ?_) le_rfl
  rw [← div_eq_mul_inv]
  exact ht j θ (hθ.trans_le ((min_le_right η d).trans (hdj j))) n hn

lemma resampled_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  obtain ⟨r, hr, he', hg⟩ := ext_global_near_of_clamp e he
  have hs := uniform_stage_off_rank (e.clampedMoments r) he' hr hg
  exact transfer_off_rank_clamp e he hr he' hg hs
    (uniform_readout_of_stage (e.clampedMoments r) he' hr hg (hs e.K le_rfl)) f hf

/-- P447b Thm 2.3, uniform deterministic version (l = 0 gives the parameter-free version). -/
theorem uniform_off_rank (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ℝ≥0∞)^2 := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := resampled_off_rank e he f hf ε hε
  exact ⟨δ, hδ, C, hC, fun θ hθ n hn =>
    (single_preimage_transport e he f hf θ n ε).le.trans (hb θ hθ n hn)⟩

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- P447b Thm 2.3, random independent parameter version; no independence across widths. -/
theorem independent_off_rank (he : ExtLocal e) (hΘ : ∀ n, Measurable (Θ n))
    (hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (hf : e.LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2 := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := uniform_off_rank e he f hf ε hε
  exact ⟨δ, hδ, C, hC, integrate_off_rank_joint e W Θ he hΘ hInd f hf ε δ C hb⟩

#print axioms uniform_off_rank
#print axioms independent_off_rank

end TensorEngine.Programs.GenX.ParamControlled
