import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Measurable.IdentifyChol

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales}

/-- With all zero pivots kept as free coordinates, the partition reassembles any row. -/
lemma embed_all_picks (b : Coefficients L) (t : Row L) (u : Row k) :
    P.embed p Set.univ b k t (pick (P.pos p k) u) (pick (P.deadAt p Set.univ k) u) = u := by
  have he (S : Finset (Fin k)) (j : Fin k) (hj : j ∈ S) : picked S (pick S u) j = u j := by
    simp [picked, pick, j.isLt, hj]
  funext j
  by_cases hj : j ∈ P.pos p k
  · simp only [Program.embed, if_pos hj, he _ _ hj]
  · have hq : 0 ≤ P.pivot p j := integral_nonneg (fun _ => sq_nonneg _)
    have hz : P.pivot p j = 0 :=
      le_antisymm (le_of_not_gt fun hp => hj (by simp [Program.pos,hp])) hq
    have hd : j ∈ P.deadAt p Set.univ k := by simp [Program.deadAt,hz]
    simp only [Program.embed, if_neg hj, if_pos hd, he _ _ hd]

/-- On the restricted branch the joint polynomial bound yields global growth of every frozen gate. -/
lemma restricted_frozen_growth (h : RestrictedHyp P p K) (hk : k < K) :
    PolyBounded (P.freeze p k) := by
  obtain ⟨r,A,d,N,D,H⟩ := (h.2.1 k hk).2
  let θ := (P.pop p k).θ
  have hg (u : Row k) :=
    H.growth (pick (P.pos p k) u) (pick (P.deadAt p Set.univ k) u) θ
      (show ‖θ - (P.pop p k).θ‖ ≤ r from by
        change ‖θ-θ‖ ≤ r
        simpa only [sub_self,norm_zero] using H.envelope.positive.le)
  have hh (u : Row k) : |P.freeze p k u| ≤ A *
      (1+‖pick (P.pos p k) u‖+‖pick (P.deadAt p Set.univ k) u‖)^d := by
    simpa only [embed_all_picks, Program.freeze] using hg u
  have hA : 0 ≤ A := by
    have h := (abs_nonneg _).trans (H.growth 0 0 (P.pop p k).θ (by simpa using H.envelope.positive.le))
    simpa using h
  have hpick (S : Finset (Fin k)) (u : Row k) : ‖pick S u‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => norm_le_pi_norm u _
  refine ⟨A*2^d,d,fun u => (hh u).trans ?_⟩
  calc
    _ ≤ A * (2*(1+‖u‖))^d :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by
        linarith [hpick (P.pos p k) u, hpick (P.deadAt p Set.univ k) u]) _) hA
    _ = _ := by rw [mul_pow, mul_assoc]

private def clippedFrozen (P : Program C M L) (p : Scales) (K : ℕ) (a : ℕ) (u : Row a) : ℝ :=
  if a < K then P.freeze p a u else 0

private lemma clippedFrozen_before {a : ℕ} (ha : a < K) :
    clippedFrozen P p K a = P.freeze p a := by
  funext u
  exact if_pos ha

private lemma clippedFrozen_after {a : ℕ} (ha : ¬ a < K) :
    clippedFrozen P p K a = 0 := by
  funext u
  exact if_neg ha

private lemma measurable_clippedFrozen (hB : P.jointBorel K) (j : ℕ) :
    Measurable (clippedFrozen P p K j) := by
  by_cases hj : j < K
  · rw [clippedFrozen_before hj]
    exact (hB.1.1 j hj).comp ((measurable_id (α := Row j)).prodMk
      (measurable_const (a := (P.pop p j).θ)))
  · rw [clippedFrozen_after hj]
    exact measurable_const

private lemma polynomial_clippedFrozen (hg : ∀ j < K, PolyBounded (P.freeze p j)) (j : ℕ) :
    PolyBounded (clippedFrozen P p K j) := by
  by_cases hj : j < K
  · rw [clippedFrozen_before hj]
    exact hg j hj
  · rw [clippedFrozen_after hj]
    exact PolyBounded.const 0

private lemma inp_clippedFrozen_eq {a j : ℕ} (ha : a < K) :
    inp p.σ (clippedFrozen P p K) j a = inp p.σ (P.freeze p) j a := by
  funext u
  unfold inp
  split_ifs
  · rw [clippedFrozen_before ha]
  · rfl

/-- The reference population has every polynomial moment from its clipped finite prefix. -/
lemma polynomial_population (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k ≤ K) : PolyMoments (P.pop p k).law := by
  rw [pop_law_of_frozen P p (clippedFrozen P p K) (fun j hj => clippedFrozen_before (hj.trans_le hk))]
  exact polyMoments_limLaw (measurable_clippedFrozen (p := p) hB) (polynomial_clippedFrozen hg) k

lemma population_inp_memLp (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) (a : ℕ) : MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law := by
  by_cases ha : a ≤ k
  · rw [← inp_clippedFrozen_eq (ha.trans_lt hk)]
    have hm := Programs.Measurable.measurable_inp (σ := p.σ) (measurable_clippedFrozen (p := p) hB) k a
    have hp := polyBounded_inp (k := k) (σ := p.σ) (polynomial_clippedFrozen hg) a
    exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      ((polynomial_population hB hg hk.le).integrable (hm.pow_const 2).aestronglyMeasurable
        (by simpa only [sq] using hp.mul hp))
  · have he : inp p.σ (P.freeze p) k a = 0 := by
      funext u
      exact dif_neg ha
    rw [he]
    exact MemLp.zero

/-- Old frozen Gram entries are preserved by population prefix projection. -/
lemma scaled_population_gram_stage (hB : P.jointBorel K) {j k a b : ℕ} (hj : j ≤ k) (hk : k ≤ K)
    (hjK : j < K) (ha : a ≤ j) (hb : b ≤ j) :
    popGram p.σ (P.freeze p) (P.pop p j).law a b =
      popGram p.σ (P.freeze p) (P.pop p k).law a b := by
  have he (l : ℕ) :
      popGram p.σ (P.freeze p) (P.pop p l).law a b =
        popGram p.σ (clippedFrozen P p K) (P.pop p l).law a b := by
    simp only [popGram, inp_clippedFrozen_eq (ha.trans_lt hjK), inp_clippedFrozen_eq (hb.trans_lt hjK)]
  rw [he j, he k, pop_law_of_frozen P p (clippedFrozen P p K)
    (fun a ha => clippedFrozen_before ((ha.trans_le hj).trans_le hk)),
    pop_law_of_frozen P p (clippedFrozen P p K) (fun a ha => clippedFrozen_before (ha.trans_le hk))]
  exact popGram_stage (measurable_clippedFrozen (p := p) hB) hj ha hb

/-- The retained basis of each orientation is the same-class positive-pivot list. -/
lemma mem_keep_iff_positive_of_memLp (hB : P.jointBorel K) (hL : ∀ j < K, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hk : k < K) {j : ℕ} {w : Fin (2*M)} :
    j ∈ P.keep p k w ↔ j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot p j := by
  unfold Program.keep
  rw [mem_retained_iff]
  have he (hj : j < k) : P.pivot p j = cholRec (cls P.mat P.tr)
      (popGram p.σ (P.freeze p) (P.pop p k).law) j j ^ 2 := by
    unfold Program.pivot
    rw [qStar_eq_cholRec_sq (hL j (hj.trans hk))]
    rw [cholRec_congr (cls P.mat P.tr) j
      (fun a b ha hb => scaled_population_gram_stage hB hj.le hk.le (hj.trans hk) ha hb) j]
  refine ⟨fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩, fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩⟩
  · rw [he hj]
    exact sq_pos_of_ne_zero hp
  · intro hz
    rw [he hj, hz] at hp
    norm_num at hp

/-- The retained basis of each orientation is the same-class positive-pivot list. -/
lemma mem_keep_iff_positive (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) {j : ℕ} {w : Fin (2*M)} :
    j ∈ P.keep p k w ↔ j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot p j :=
  mem_keep_iff_positive_of_memLp hB (fun _ hj a => population_inp_memLp hB hg hj a) hk

/-- The frozen population recursion uses the actual finite prefix even when its unused tail is non-Borel. -/
lemma measurable_population_step (hB : P.jointBorel K) (hk : k < K) :
    Measurable (stepRow P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law) := by
  rw [scaled_stepRow_congr_prefix _ P.mat P.tr p.σ p.γ
    (g := clippedFrozen P p K) (fun a ha => (clippedFrozen_before (ha.trans_lt hk)).symm)]
  exact measurable_stepRow (measurable_clippedFrozen hB) _

lemma population_step_law :
    (P.pop p (k+1)).law =
      (((P.pop p k).law.prod (ProbabilityTheory.gaussianReal 0 1)).map
        (stepRow P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law)) := by
  change (((P.pop p k).law.prod (ProbabilityTheory.gaussianReal 0 1)).map
    (stepRow P.mat P.tr p.σ (P.pop p (k+1)).frozen p.γ (P.pop p k).law)) = _
  rw [scaled_stepRow_congr_prefix _ P.mat P.tr p.σ p.γ
    (fun a ha => frozen_at_prefix P p (Nat.lt_succ_of_le ha))]

lemma population_resStar_integrable_of_memLp (hL : ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law) :
    Integrable (fun u => resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ^ 2) (P.pop p k).law := by
  have hS : MemLp (fun u => ∑ a ∈ P.keep p k (cls P.mat P.tr k),
      P.coef p k a * inp p.σ (P.freeze p) k a u) 2 (P.pop p k).law :=
    memLp_finsetSum _ fun a _ => (hL a).const_mul _
  have hM : MemLp (resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law) 2 (P.pop p k).law := (hL k).sub hS
  exact (memLp_two_iff_integrable_sq hM.aestronglyMeasurable).1 hM

lemma population_resStar_integrable (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) :
    Integrable (fun u => resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ^ 2) (P.pop p k).law :=
  population_resStar_integrable_of_memLp (population_inp_memLp hB hg hk)

end TensorEngine.BorelFeedback.VarDim
