-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.ProgramResampling
import TensorEngine.Proofs.BorelFeedback.RankEventMeasurability
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.General.Algebra

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK popGram gramMat gramOn qF invNormF
  exists_seed_tol gsNrm_sq_eq_qF solveMat solveMat_of_not_mem)

/-- A Borel structural prefix event with the right retained bases and small leverage. -/
structure PositivePrefix (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  event : ∀ n, Set (Fin n → Row k)
  measurable : ∀ n, MeasurableSet (event n)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) \ event n
  basis : ∀ n E, E ∈ event n → GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E
  leverage : ∀ n E, E ∈ event n → ∀ i,
    projU (GenX.xin P.X (P.resampled E)) (P.opposite k) i i ≤ 1 / 2
  sub : ∀ n, event n ⊆ P.resampled ⁻¹' q.event P

/-- On the common support, every earlier zero input for the current matrix is in its own retained span. -/
lemma live_zero_input_span (h : q.Valid P K) (hk : k < K) {s : RowSupport P q k}
    (hc : q.Reconstruction P k s) {n : ℕ} {E : Fin n → Row k} (hE : E ∈ s.good n)
    {j : ℕ} (hj : j < k) (hj₀ : P.pivot j = 0) (hmat : P.mat j = P.mat k) :
    P.inSpan (P.resampled E) j := by
  cases q with
  | restricted =>
    have hRank : P.resampled E ∈ P.rankEvent := s.sub n hE
    exact hRank j hj hj₀
  | hybrid dead c =>
    have hnot : j ∉ dead := fun hdead => (h.noReuse j hdead k hk hj) hmat
    exact ⟨c j (P.evalScalars (P.resampled E)), (hc.1 n E hE).2 j hj hj₀ hnot⟩

/-- The earlier same and opposite retained spans used by the Gaussian update. -/
lemma feedback_earlier_spans (h : q.Valid P K) (hk : k < K) {s : RowSupport P q k}
    (hc : q.Reconstruction P k s) {n : ℕ} {E : Fin n → Row k} (hE : E ∈ s.good n) :
    let x := GenX.xin P.X (P.resampled E)
    (∀ j < k, cls P.mat P.tr j = cls P.mat P.tr k →
      ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.same k, a i • x i) ∧
    (∀ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k → j ∉ P.opposite k →
      ∃ a : ℕ → ℝ, x j = ∑ i ∈ P.opposite k with i < j, a i • x i) := by
  classical
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let x := GenX.xin P.X (P.resampled E)
  refine ⟨?_, ?_⟩
  · intro j hj hcl
    by_cases hj' : j ∈ P.same k
    · exact ⟨fun i => if i = j then 1 else 0, by simp [ite_smul, hj']⟩
    · have hz : P.pivot j = 0 := le_antisymm (le_of_not_gt fun hp =>
        hj' ((mem_retained_population hP hk).2 ⟨hj,hcl,hp⟩))
        (integral_nonneg fun _ => sq_nonneg _)
      have hmat := ((cls_eq_iff P.mat P.tr).1 hcl).1
      obtain ⟨a,ha⟩ := live_zero_input_span h hk hc hE hj hz hmat
      rw [retained_prefix_filter hP hk hj hcl] at ha
      refine ⟨fun i => if i < j then a i else 0, ?_⟩
      change x j = _ at ha ⊢
      rw [ha, Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i < j <;> simp [hi]
  · intro j hj hcl hj'
    have hz : P.pivot j = 0 := le_antisymm (le_of_not_gt fun hp =>
      hj' ((mem_retained_population hP hk).2 ⟨hj,hcl,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hmat := ((cls_eq_opp_iff P.mat P.tr).1 hcl).1
    obtain ⟨a,ha⟩ := live_zero_input_span h hk hc hE hj hz hmat
    rw [retained_prefix_filter hP hk hj hcl] at ha
    exact ⟨a,ha⟩

/-- Only the two retained blocks and the new same-class correlations enter the structural cutoff. -/
lemma feedback_seed_tol (h : Standing P K) (hk : k < K) (hp : 0 < P.pivot k) :
    ∃ δ > 0, ∃ H : ℝ, ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ insert k (P.same k) ∧ b ∈ insert k (P.same k)) ∨
        (a ∈ P.opposite k ∧ b ∈ P.opposite k) →
        |Γ a b - popGram 1 P.freeze (P.pop k).law a b| < δ) →
      IsUnit (gramMat Γ (P.same k)).det ∧ IsUnit (gramMat Γ (P.opposite k)).det ∧
        0 < qF (P.same k) k Γ ∧ invNormF (P.opposite k) Γ ≤ 2*H := by
  classical
  obtain ⟨δ, hδ, H, htol⟩ := exists_seed_tol (memLp_population_inp h k hk) hp
  refine ⟨δ,hδ,H,fun Γ hΓ => ?_⟩
  let R (a b : ℕ) : Prop := (a ∈ insert k (P.same k) ∧ b ∈ insert k (P.same k)) ∨
    (a ∈ P.opposite k ∧ b ∈ P.opposite k)
  let B (a b : ℕ) := if R a b then Γ a b else popGram 1 P.freeze (P.pop k).law a b
  have hB (a : ℕ) (_ : a < k+1) (b : ℕ) (_ : b < k+1) :
      |B a b - popGram 1 P.freeze (P.pop k).law a b| < δ := by
    by_cases hr : R a b
    · simpa [B,hr] using hΓ a b hr
    · simpa [B,hr] using hδ
  obtain ⟨h₁,h₂,h₃,h₄⟩ := htol B hB
  have hBX (a b : ℕ) (ha : a ∈ insert k (P.same k)) (hb : b ∈ insert k (P.same k)) :
      B a b = Γ a b := if_pos (Or.inl ⟨ha,hb⟩)
  have hX : gramMat B (P.same k) = gramMat Γ (P.same k) :=
    Matrix.ext fun a b => hBX a b (mem_insert_of_mem a.property) (mem_insert_of_mem b.property)
  have hU : gramMat B (P.opposite k) = gramMat Γ (P.opposite k) :=
    Matrix.ext fun a b => if_pos (Or.inr ⟨a.property,b.property⟩)
  have hXk (a : ℕ) (ha : a ∈ P.same k) : B a k = Γ a k :=
    hBX a k (mem_insert_of_mem ha) (mem_insert_self _ _)
  have hsolve : solveMat B (P.same k) (fun a => B a k) = solveMat Γ (P.same k) (fun a => Γ a k) := by
    unfold solveMat
    funext j
    split_ifs
    · rw [hX]
      congr 1
      exact funext fun a => hXk a a.property
    · rfl
  have hq : qF (P.same k) k B = qF (P.same k) k Γ := by
    unfold qF
    rw [hBX k k (mem_insert_self _ _) (mem_insert_self _ _), hsolve]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    by_cases hi : i ∈ P.same k
    · rw [hXk i hi]
    · rw [solveMat_of_not_mem hi, zero_mul, zero_mul]
  change IsUnit (gramMat B (P.same k)).det at h₁
  change IsUnit (gramMat B (P.opposite k)).det at h₂
  change 0 < qF (P.same k) k B at h₃
  change invNormF (P.opposite k) B ≤ 2*H at h₄
  rw [hX] at h₁
  rw [hU] at h₂
  rw [hq] at h₃
  have hInv : invNormF (P.opposite k) B = invNormF (P.opposite k) Γ := by
    simp only [invNormF,hU]
  rw [hInv] at h₄
  exact ⟨h₁,h₂,h₃,h₄⟩

/-- The existing Gram regression estimate applies once the exact spans and leverage are supplied. -/
lemma goodPrefix_of_feedback_grams (h : q.Valid P K) (hk : k < K) {s : RowSupport P q k}
    (hc : q.Reconstruction P k s) {n : ℕ} {E : Fin n → Row k} (hE : E ∈ s.good n)
    (hC : IsUnit (gramOn (GenX.xin P.X (P.resampled E)) (P.same k)).det)
    (hD : IsUnit (gramOn (GenX.xin P.X (P.resampled E)) (P.opposite k)).det)
    (hq : 0 < qF (P.same k) k (fun a b =>
      ip (GenX.xin P.X (P.resampled E) a) (GenX.xin P.X (P.resampled E) b)))
    (hLev : ∀ i, projU (GenX.xin P.X (P.resampled E)) (P.opposite k) i i ≤ 1/2) :
    GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E := by
  obtain ⟨hX,hU⟩ := feedback_earlier_spans h hk hc hE
  have hs := gsNrm_sq_eq_qF (cls P.mat P.tr) (GenX.xin P.X (P.resampled E))
    (fun j hj => (Programs.Measurable.mem_retained_iff.1 hj).imp_right And.left) hX hC
  refine ⟨hX,hU,hC,hD,fun h0 => ?_,fun i => (hLev i).trans_lt (by norm_num)⟩
  change gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled E)) k = 0 at h0
  rw [h0, zero_pow two_ne_zero] at hs
  exact hq.ne' hs.symm

/-- Seed tolerances imply Gram invertibility, retained membership and the leverage bound. -/
lemma positive_prefix_event (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (s : RowSupport P q k) (hc : q.Reconstruction P k s) (hseed : SeedRates P q k) :
    ∃ T : PositivePrefix P q k, ∀ n, T.event n ⊆ s.good n := by
  classical
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let X := insert k (P.same k)
  let U := P.opposite k
  let J := X ×ˢ X ∪ U ×ˢ U
  let F (j : ℕ × ℕ) (p : Row k × Row L) := P.inputAt j.1 p.1 p.2 * P.inputAt j.2 p.1 p.2
  let F₄ (p : Row k × Row L) := (∑ a ∈ U, P.inputAt a p.1 p.2 ^ 2)^2
  have hJ (a b : ℕ) : (a,b) ∈ J ↔ (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U) := by simp [J]
  have hF (j : ℕ × ℕ) (hj : j ∈ J) : F j ∈ SeedTest P k := by
    rcases (hJ _ _).1 hj with ⟨ha,hb⟩ | ⟨ha,hb⟩
    · exact Or.inl ⟨_,ha,_,hb,rfl⟩
    · exact Or.inr (Or.inl ⟨_,ha,_,hb,rfl⟩)
  have hF₄ : F₄ ∈ SeedTest P k := Or.inr (Or.inr (Or.inr rfl))
  obtain ⟨δ,hδ,H,hTol⟩ := feedback_seed_tol hP hk hp
  let Mf := P.center F₄ + 1
  let N := max 1 ⌈4*(2*H*Real.sqrt Mf)^2⌉₊
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P
  let B (j : ℕ × ℕ) (n : ℕ) := Q n ∩ {E | δ ≤ |P.stat (F j) (P.resampled E) - P.center (F j)|}
  let B₄ (n : ℕ) := Q n ∩ {E | 1 ≤ |P.stat F₄ (P.resampled E)-P.center F₄|}
  let G (n : ℕ) := s.good n \ ((⋃ j ∈ J, B j n) ∪ B₄ n ∪ {E | n < N})
  have hInput (a : ℕ) : Measurable (fun p : Row k × Row L => P.inputAt a p.1 p.2) := by
    unfold Program.inputAt Program.input
    split_ifs with ha
    · apply (hP.input a (ha.trans_lt hk)).comp
      exact (measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp measurable_fst).prodMk
        (measurable_pi_iff.2 fun j => (measurable_pi_apply j.val).comp measurable_snd)
    · exact measurable_const
  have hBorelStat (n : ℕ) {A : Row k × Row L → ℝ} (hA : Measurable A) :
      Measurable (fun E : Fin n → Row k => P.stat A (P.resampled E)) := by
    have hRes := measurable_resampled_before hP n k hk.le
    exact Programs.Measurable.measurable_winAvg n fun i => hA.comp
      (((measurable_pi_apply i).comp hRes).prodMk ((measurable_evalScalars hP n k).comp hRes))
  have hBad (n : ℕ) {A : Row k × Row L → ℝ} (hA : Measurable A) (ε : ℝ) :
      MeasurableSet (Q n ∩ {E | ε ≤ |P.stat A (P.resampled E) - P.center A|}) := by
    have hQ : MeasurableSet (Q n) := by
      refine MeasurableSet.preimage ?_ (measurable_resampled_before hP n k hk.le)
      cases q with
      | restricted => exact measurableSet_rankEvent_before hP n k hk.le
      | hybrid dead c => exact MeasurableSet.univ
    exact hQ.inter (measurableSet_le measurable_const ((hBorelStat n hA).sub_const _).abs)
  have hGm (n : ℕ) : MeasurableSet (G n) :=
    (s.borel n).diff (((MeasurableSet.biUnion (Finset.countable_toSet J) fun j _ => hBad n ((hInput j.1).mul (hInput j.2)) δ).union
      (hBad n ((Finset.measurable_sum _ fun j _ => (hInput j).pow_const 2).pow_const 2) 1)).union
      (MeasurableSet.const _))
  have hB : resRate (fun n => ⋃ j ∈ J, B j n) := by
    apply Rate.FastRate.mono (fun n _ => measure_biUnion_finset_le _ _) (Rate.FastRate.finset_sum J ?_)
    intro j hj
    exact hseed (F j) (hF j hj) δ hδ
  have hB₄ : resRate B₄ := hseed F₄ hF₄ 1 one_pos
  have hN : resRate (k := k) (fun n => {E | n < N}) := by
    apply Rate.FastRate.mono _ (Rate.FastRate.below N)
    intro n _
    by_cases hn : n < N
    · simpa [hn] using (prob_le_one : Limits.weightLaw n k {E | n < N} ≤ 1)
    · simp [hn]
  have hHigh : resRate (fun n => Q n \ G n) := by
    apply Rate.FastRate.mono _ (((s.high.add hB).add hB₄).add hN)
    intro n _
    refine (measure_mono (t := (((Q n \ s.good n) ∪ (⋃ j ∈ J, B j n)) ∪ B₄ n) ∪ {E | n < N}) ?_).trans
      ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
        (add_le_add (measure_union_le _ _) le_rfl)) le_rfl))
    intro E hE
    by_cases hgood : E ∈ s.good n
    · have hbad : E ∈ (⋃ j ∈ J, B j n) ∪ B₄ n ∪ {E | n < N} :=
        not_not.1 fun hn => hE.2 ⟨hgood,hn⟩
      rcases hbad with (hU | h4) | hn
      · exact Or.inl (Or.inl (Or.inr hU))
      · exact Or.inl (Or.inr h4)
      · exact Or.inr hn
    · exact Or.inl (Or.inl (Or.inl ⟨hE.1,hgood⟩))
  have hGood (n : ℕ) (E : Fin n → Row k) (he : E ∈ G n) :
      GoodPrefix P.mat P.tr P.X (P.same k) U E ∧
        ∀ i, projU (GenX.xin P.X (P.resampled E)) U i i ≤ 1/2 := by
    let x := GenX.xin P.X (P.resampled E)
    let Γ (a b : ℕ) := ip (x a) (x b)
    have hQ : E ∈ Q n := s.sub n he.1
    have hXk (a : ℕ) (ha : a ∈ X) : a ≤ k := by
      rcases Finset.mem_insert.1 ha with rfl | h
      · exact le_rfl
      · exact (Programs.Measurable.mem_retained_iff.1 h).1.le
    have hUk (a : ℕ) (ha : a ∈ U) : a ≤ k := (Programs.Measurable.mem_retained_iff.1 ha).1.le
    have hClose (a b : ℕ) (hab : (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U)) :
        |Γ a b-popGram 1 P.freeze (P.pop k).law a b| < δ := by
      have ha : a ≤ k := hab.elim (fun h => hXk _ h.1) (fun h => hUk _ h.1)
      have hb : b ≤ k := hab.elim (fun h => hXk _ h.2) (fun h => hUk _ h.2)
      have hc : P.center (F (a,b)) = popGram 1 P.freeze (P.pop k).law a b := by
        simp only [Program.center,F,popGram,inputAt_population P ha,inputAt_population P hb]
      have hstat : P.stat (F (a,b)) (P.resampled E) = Γ a b := by
        simp only [Program.stat,avg,Programs.Measurable.winAvg,F,Fin.isLt,if_true,Γ,ip,x,xin_eq_inputAt]
        ring
      rw [← hc, ← hstat]
      exact lt_of_not_ge fun hn => he.2 (Or.inl (Or.inl
        (Set.mem_iUnion₂.2 ⟨(a,b),(hJ a b).2 hab,hQ,hn⟩)))
    obtain ⟨hC,hD,hq,hInv⟩ := hTol Γ hClose
    have hM : (n:ℝ)⁻¹ * ∑ i, (∑ j ∈ U, x j i^2)^2 ≤ Mf := by
      have hh : |P.stat F₄ (P.resampled E) - P.center F₄| < 1 :=
        lt_of_not_ge fun hn => he.2 (Or.inl (Or.inr ⟨hQ,hn⟩))
      have hle : P.stat F₄ (P.resampled E) ≤ Mf := by
        dsimp [Mf]
        linarith [le_abs_self (P.stat F₄ (P.resampled E)-P.center F₄)]
      simpa only [F₄,Program.stat,avg,Programs.Measurable.winAvg,Fin.isLt,if_true,x,xin_eq_inputAt] using hle
    have hLo : N ≤ n := le_of_not_gt fun h => he.2 (Or.inr h)
    have hLev (i : Fin n) : projU x U i i ≤ 1/2 :=
      Programs.Measurable.projU_le_half x U hInv hM hLo i
    exact ⟨goodPrefix_of_feedback_grams h hk hc he.1 hC hD hq hLev, hLev⟩
  exact ⟨⟨G,hGm,hHigh,fun n E he => (hGood n E he).1,fun n E he => (hGood n E he).2,
    fun n _ he => s.sub n he.1⟩,
    fun n => Set.diff_subset⟩

end TensorEngine.BorelFeedback
