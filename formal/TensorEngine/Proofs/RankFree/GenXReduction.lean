import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.NoRank.Master
import TensorEngine.Proofs.RankFree.Embedding
import TensorEngine.Proofs.RankFree.LocalLip

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

private lemma local_of_joint_bound {k l p : ℕ} {f : Kernel k l} (θ : Row l)
    (hf : Measurable f) {C : ℝ} (hc : 0 ≤ C)
    (h : ∀ u v a b, |f (u, a) - f (v, b)| ≤
      C * (1 + ‖a‖ + ‖u‖ + ‖b‖ + ‖v‖) ^ p * (‖a - b‖ + ‖u - v‖)) :
    LocalPL p f θ := by
  let D := 5 + 2 * ‖θ‖
  have hd : 0 ≤ D := by
    unfold D
    positivity
  refine ⟨hf, 1, zero_lt_one, C * D ^ p, by positivity, fun u v a b ha hb => ?_⟩
  let r := max 1 (max ‖u‖ ‖v‖)
  have hr : 1 ≤ r := le_max_left ..
  have hu : ‖u‖ ≤ r := (le_max_left ..).trans (le_max_right ..)
  have hv : ‖v‖ ≤ r := (le_max_right ..).trans (le_max_right ..)
  have hp : r ^ p ≤ 1 + ‖u‖ ^ p + ‖v‖ ^ p := by
    unfold r
    rcases max_choice (1 : ℝ) (max ‖u‖ ‖v‖) with e | e
    · rw [e, one_pow]
      linarith [pow_nonneg (norm_nonneg u) p, pow_nonneg (norm_nonneg v) p]
    · rw [e]
      rcases max_choice ‖u‖ ‖v‖ with e | e <;> rw [e] <;>
        linarith [pow_nonneg (norm_nonneg u) p, pow_nonneg (norm_nonneg v) p]
  have hD : 1 + ‖a‖ + ‖u‖ + ‖b‖ + ‖v‖ ≤ D * r := by
    unfold D
    nlinarith [norm_sub_norm_le a θ, norm_sub_norm_le b θ, norm_nonneg θ]
  refine (h u v a b).trans ?_
  rw [add_comm ‖a - b‖, mul_right_comm (C * D ^ p), mul_assoc C (D ^ p)]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    ((pow_le_pow_left₀ (by positivity) hD p).trans (by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_left hp (by positivity))) hc) (by positivity)

private lemma genX_local {k l p : ℕ} {f : Row k → Row k → ℝ} {C : ℝ}
    (hf : Limits.PseudoLipschitz (NoRank.stacked f) C p) (s : ℝ) (θ : Row l) :
    LocalPL p (fun w : Row k × Row l => s * f (read w.2 k) w.1) θ := by
  have hm : Measurable (fun w : Row k × Row l => f (read w.2 k) w.1) := by
    have h := hf.continuous.measurable.comp (show Measurable
        (fun w : Row k × Row l => Fin.append (read w.2 k) w.1) by
      refine measurable_pi_iff.2 fun i => ?_
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · simp only [Fin.append_left]
        exact (Measurable.measurable_eg _ _).comp measurable_snd
      · simp only [Fin.append_right]
        exact (measurable_pi_apply _).comp measurable_fst)
    simpa only [Function.comp_def, NoRank.stacked, Fin.append_left, Fin.append_right] using h
  have hr (a : Row l) : ‖read a k‖ ≤ ‖a‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
    unfold read eg
    split
    · exact norm_le_pi_norm _ _
    · simp
  refine local_of_joint_bound θ (measurable_const.mul hm) (C := |s| * |C|) (by positivity) ?_
  intro u v a b
  rw [← mul_sub, abs_mul, mul_assoc |s|, mul_assoc |s|]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  refine (NoRank.jointPL_bound hf (read a k) (read b k) u v).trans ?_
  have he : read a k - read b k = read (a - b) k := by
    funext j
    by_cases hj : (j : ℕ) < l <;> simp [read, eg, hj]
  rw [he]
  gcongr <;> exact hr _

variable {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → Row k → Row k → ℝ}

local notation "P" => Program.ofGenX (K := K) mat tr σ φ ψ
local notation "m" => GenX.momStar mat tr σ φ ψ K
local notation "G" => GenX.gvarsT mat tr (GenX.xM σ φ ψ)

private lemma genX_scalar (hψ : GenX.JointPL ψ) : ∃ p, (P).scalarCont p := by
  choose C p h using hψ
  refine ⟨fun l => p l + 1, fun l _ => ?_⟩
  change HCont (p l + 1) (fun w : Row l × Row l => ψ l w.2 w.1) ((P).law l) (fun a => (P).star l a)
  have hr (a : Row l) : read a l = a := read_eq_restrRow le_rfl a
  apply local_pl_hcont
  simpa only [hr, one_mul] using genX_local (f := ψ l) (h l) 1 (fun a : Fin l => (P).star l a)

private lemma genX_gate (hφ : GenX.JointPL φ) : ∃ p, (P).gateCont p := by
  choose C p h using hφ
  exact ⟨fun k => p k + 1, fun k _ => local_pl_hcont (genX_local (f := φ k) (h k) (σ k) _)⟩

private lemma frozen_rows {k n : ℕ} (hk : k ≤ K) (hm : ∀ b < k, (P).star b b = m b)
    (hmix : (P).Mixed Set.univ) (W : Draw M n) :
    (P).frozenRows k n W = GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k W := by
  refine StableDeg.gvarsT_congr_X mat tr _ _ n W k fun a ha X i => ?_
  have haK := ha.trans_le hk
  have he : read (fun l : Fin (count (K+1) (P).stage a) => (P).star a l) a = fun l : Fin a => m l := by
    funext l
    have hl := l.isLt.trans ha
    have hc : l.val < count (K+1) (P).stage a := (P).lt_count_iff.2 ⟨by omega, l.isLt.le⟩
    simp only [read, eg, dite_eq_left hc]
    exact ((P).star_prefix_mixed hmix l.isLt.le haK.le ((P).lt_count_iff.2 ⟨
      Nat.lt_succ_of_lt (hl.trans_le hk), le_rfl⟩)).trans (hm l hl)
  rw [Measurable.rowX, (P).frozen_gate_eq K a haK, Pi.one_apply, one_mul, GenX.xM,
    GenX.phiFrozen, ite_eq_left haK]
  exact congrArg (fun t => σ a * φ a t (X i)) he

/-- Identify the centers by uniqueness of the two frozen LLNs on the same arrays. -/
lemma ofGenX_star (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (b : ℕ) (hb : b ≤ K) :
    (P).star b b = m b := by
  have hmix := all_degree_program_mixed P (genX_gate mat tr σ hφ) (genX_scalar mat tr σ hψ)
  induction b using Nat.strong_induction_on with
  | h b ih =>
    have prev : ∀ a < b, (P).star a a = m a := fun a ha => ih a ha (ha.trans_le hb).le
    have he : (fun a : Fin b => (P).star b a) = fun a : Fin b => m a := by
      funext a
      exact ((P).star_prefix_mixed hmix a.isLt.le hb ((P).lt_count_iff.2
        ⟨Nat.lt_succ_of_lt (a.isLt.trans_le hb), le_rfl⟩)).trans (prev a a.isLt)
    rw [star_eq_of_lt P (k := b) ((P).lt_count_iff.2 ⟨Nat.lt_succ_of_le hb, le_rfl⟩)]
    change (∫ u : Row b, ψ b (fun a : Fin b => (P).star b a) (read u b) ∂(P).law b) = _
    have hr (u : Row b) : read u b = u := read_eq_restrRow le_rfl u
    simp only [hr, he]
    obtain ⟨C, p, hf⟩ := hψ.pl_moments b (fun a : Fin b => m a)
    have h := (frozen_stats P hb (frozen_poly P _ hmix)).average _ hf.continuous.measurable
      (Measurable.PolyBounded.of_pseudoLipschitz hf)
    have hG := GenX.good_frozen_of_jointPL mat tr σ hψ (GenX.jointPL_phiFrozen_of mat tr σ hφ) hb
    refine CvP.unique (μ := matsLaw M) (X := fun n W => avg fun i =>
      ψ b (fun a : Fin b => m a) ((P).frozenRows b n W i)) (fun ε hε => Mode.probability.of_fast (h ε hε)) ?_
    exact CvP.congr (fun n W => by simp only [frozen_rows mat tr σ hb prev hmix W, avg])
      (GenX.frozen_mom_lln mat tr σ hG (LocPL.of_pl hf))

/-- Both frozen laws integrate every pseudo-Lipschitz test identically. -/
lemma ofGenX_integral (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {f : Row K → ℝ} {C : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f C p) :
    (∫ u, f u ∂(P).law K) = ∫ z, f (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) z) ∂stdPi K := by
  have hmix := all_degree_program_mixed P (genX_gate mat tr σ hφ) (genX_scalar mat tr σ hψ)
  have h := (frozen_stats P le_rfl (frozen_poly P _ hmix)).average _ hf.continuous.measurable
    (Measurable.PolyBounded.of_pseudoLipschitz hf)
  have hG := GenX.good_frozen_of_jointPL mat tr σ hψ (GenX.jointPL_phiFrozen_of mat tr σ hφ) (le_refl K)
  refine CvP.unique (μ := matsLaw M) (X := fun n W => avg fun i => f ((P).frozenRows K n W i))
    (fun ε hε => Mode.probability.of_fast (h ε hε)) ?_
  have prev := fun b (hb : b < K) => ofGenX_star mat tr σ hφ hψ b hb.le
  exact CvP.congr (fun n W => by simp only [frozen_rows mat tr σ le_rfl prev hmix W, avg]) (hG.2 f C p hf)

private lemma genX_moments :
    (P).momBdd .probability Set.univ K ↔ NoRank.MomBdd (fun n W => G n K W) := by
  have he (u : Row K) : mask Set.univ u = u := by
    funext j
    simp [mask]
  change NoRank.MomBdd (fun n W i => mask Set.univ ((P).rows K n W i)) ↔ _
  simp only [he, ofGenX_rows mat tr σ φ ψ (le_refl K)]

/-- Specialize the rank-free reduction to the one-moment schedule. -/
lemma genX_master (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ)
    (hb : NoRank.MomBdd (fun n W => G n K W)) :
    (∀ p, StableDeg.ConvDeg p (fun n W => G n K W)
      (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (matsLaw M) (fun n W => GenX.momF ψ (G n K W) b) (m b) := by
  have hg := genX_gate (K := K) (ψ := ψ) mat tr σ hφ
  have hs := genX_scalar (K := K) (φ := φ) mat tr σ hψ
  have h := (all_degree_reduction P .probability hg hs).1.mpr ((genX_moments mat tr σ).mpr hb)
  constructor
  · intro p f C hf
    let F : Kernel K (count (K+1) (P).stage K) := fun w => f w.1
    have hl : LocalPL p F (fun a => (P).star K a) := by
      refine local_of_joint_bound _ (hf.continuous.measurable.comp measurable_fst) (abs_nonneg C) ?_
      intro u v a b
      refine (Limits.PseudoLipschitz.abs_const hf u v).trans ?_
      have hbase : 1 + ‖u‖ + ‖v‖ ≤ 1 + ‖a‖ + ‖u‖ + ‖b‖ + ‖v‖ := by
        linarith [norm_nonneg a, norm_nonneg b]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p)
        (abs_nonneg C)) (le_add_of_nonneg_left (norm_nonneg _)) (norm_nonneg _) (by positivity)
    have ht := h.2.2 _ F (local_pl_hcont hl)
    rw [← ofGenX_integral mat tr σ hφ hψ hf]
    exact CvP.congr (fun n W => by simp only [F, avg, ofGenX_rows mat tr σ φ ψ (le_refl K)]) ht
  · intro b hbk
    have hmix := all_degree_program_mixed P hg hs
    have hbc : b < count (K+1) (P).stage b := (P).lt_count_iff.2 ⟨Nat.lt_succ_of_le hbk, le_rfl⟩
    rw [← ofGenX_star mat tr σ hφ hψ b hbk, ← (P).star_prefix_mixed hmix hbk le_rfl hbc]
    refine CvP.congr (fun n W => ?_) (h.2.1 b (hbc.trans_le ((P).count_mono hbk)))
    rw [ofGenX_rows mat tr σ φ ψ (le_refl K), ofGenX_emp mat tr σ φ ψ (le_refl K)]

/-- Degree-zero joint gates need no moment hypothesis, even with higher-degree scalar kernels. -/
lemma genX_lip_moments (hφ : ∀ k, ∃ C, Limits.PseudoLipschitz (NoRank.stacked (φ k)) C 0)
    (hψ : GenX.JointPL ψ) : NoRank.MomBdd (fun n W => G n K W) := by
  have hg : (P).gatePL 0 := fun k _ => genX_local (hφ k).choose_spec (σ k) _
  have h := (local_joint_lip_rate P hg (genX_scalar mat tr σ hψ)).2.2
  exact (genX_moments mat tr σ).mp (moments_of_all_degree P .probability
    ⟨fun ε hε => Mode.probability.of_fast (h.1 ε hε),
     fun l hl ε hε => Mode.probability.of_fast (h.2.1 l hl ε hε),
     fun p f hf ε hε => Mode.probability.of_fast (h.2.2 p f hf ε hε)⟩)

end TensorEngine.Programs.RankFree
