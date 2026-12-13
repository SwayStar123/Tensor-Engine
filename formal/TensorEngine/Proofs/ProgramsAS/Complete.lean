/- Complete convergence of a NETSOR⊤+ program with jointly pseudo-Lipschitz nonlinearities and no rank hypothesis,
   given bounded empirical moments (P68 (19)–(24)). The typical set (20): every matrix has ‖W_w / √n‖ ≤ 8, the
   empirical moment (1/n) Σ_i ‖g_i‖^(8D) is at most n (so every row is at most n^δ, δ = 1/(4D), (21)), the moments
   are within 1 of their limits, and the statistic within ε/2 of its limit; its complement has probability → 0
   (`NoRank.master_of_momBdd`, `opNormBoundC_eight`). Off it, `ExecStable` moves the statistic by at most
   C n^(δD) / √n = C n^(−1/4) on the Euclidean n^δ-neighbourhood, and `cvI_of_typical` concludes (24), (4)–(5):
   bad events in every rate ideal, hence a.s. under every coupling of the widths. -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.NoRank.Master
import TensorEngine.Proofs.ProgramsAS.Concentrate
import TensorEngine.Proofs.ProgramsAS.ExecStable
import TensorEngine.Proofs.ProgramsAS.InvSq

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw blk stdPi CvP Tight)
open Programs.Stab (OpNormLe opNormBoundC_eight)
open Programs.GenX (gvarsT xM momF momStar zG thetaStarG JointPL)
open Limits (PseudoLipschitz)
open Rate

/-- A tight sequence exceeds n with probability → 0. -/
lemma Tight.tendsto_gt_self {M : ℕ} {Y : ∀ n, (Idx M n → ℝ) → ℝ} (h : Tight (fun n => matsLaw M n) Y) :
    Tendsto (fun n => matsLaw M n {W | (n : ℝ) < Y n W}) atTop (𝓝 0) := by
  refine ENNReal.tendsto_atTop_zero.2 fun η hη => ?_
  obtain ⟨B, hB⟩ := h η hη
  obtain ⟨N, hN⟩ := eventually_atTop.1 hB
  refine ⟨max N ⌈B⌉₊, fun n hn => (measure_mono fun W hW => ?_).trans (hN n (le_of_max_le_left hn))⟩
  have : B ≤ n := (Nat.le_ceil B).trans (by exact_mod_cast le_of_max_le_right hn)
  exact lt_of_le_of_lt this hW

/-- (n^δ)^(4D) = n for δ = 1/(4D). -/
lemma rpow_pow_eq {D n : ℕ} (hD : 1 ≤ D) : ((n : ℝ) ^ (1 / (4 * D : ℝ))) ^ (4 * D) = n := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg n)]
  have : (1 / (4 * D : ℝ)) * ((4 * D : ℕ) : ℝ) = 1 := by
    push_cast
    field_simp
  rw [this, Real.rpow_one]

/-- Rows from a moment of order 8D: (1/n) Σ ‖G_i‖^(8D) ≤ n bounds every row by n^(1/(4D)). -/
lemma rows_le_of_rowMom {n k D : ℕ} (hD : 1 ≤ D) (hn : 1 ≤ n) {G : Fin n → Fin k → ℝ}
    (h : (∑ i, ‖G i‖ ^ (8 * D)) / n ≤ n) (i : Fin n) : ‖G i‖ ≤ (n : ℝ) ^ (1 / (4 * D : ℝ)) := by
  set ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hρ4 : ρ ^ (4 * D) = n := rpow_pow_eq hD
  have hρ0 : 0 ≤ ρ := by positivity
  have hq : ‖G i‖ ^ (8 * D) ≤ ρ ^ (8 * D) := by
    have h1 : ‖G i‖ ^ (8 * D) ≤ ∑ i, ‖G i‖ ^ (8 * D) :=
      single_le_sum (f := fun i => ‖G i‖ ^ (8 * D)) (fun _ _ => by positivity) (mem_univ i)
    have h2 : ∑ i, ‖G i‖ ^ (8 * D) ≤ (n : ℝ) * n := by
      have := (div_le_iff₀ (by exact_mod_cast hn : (0 : ℝ) < n)).1 h
      linarith
    have hρ8 : ρ ^ (8 * D) = n * n := by rw [show 8 * D = 4 * D * 2 by ring, pow_mul, hρ4, sq]
    exact h1.trans (h2.trans hρ8.ge)
  exact (pow_le_pow_iff_left₀ (norm_nonneg _) hρ0 (by omega)).1 hq

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

local notation "G" => gvarsT mat tr (xM σ φ ψ)

/-- **From convergence in probability to complete convergence** (P68 (20)–(24)): a statistic of the executed
program that is stable in the sense of `ExecStable` and converges in probability has bad events in every rate ideal, given
bounded empirical moments. -/
theorem cvI_of_stable {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : Programs.NoRank.MomBdd (fun n Ws => G n K Ws)) {T : ∀ n, (Idx M n → ℝ) → ℝ} {t : ℝ}
    (hst : ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n K W R → |T n V - T n W| ≤ C * R ^ D / √n)
    (hT : CvP (fun n => matsLaw M n) T t) : CvI I (fun n => matsLaw M n) T t := by
  obtain ⟨C, D, hC, hD, hs⟩ := hst
  have hmom := (Programs.NoRank.master_of_momBdd mat tr σ φ ψ hφ hψ K hB).2
  set δ : ℝ := 1 / (4 * D)
  have hδ : 0 < δ := by positivity
  refine cvI_of_typical hI hδ fun ε hε => ?_
  set q := 8 * D
  set Y : ∀ n, (Idx M n → ℝ) → ℝ := fun n W => (∑ i, ‖G n K W i‖ ^ q) / n
  set B : ∀ n, Set (Idx M n → ℝ) := fun n =>
    (⋃ w, {W | ¬ OpNormLe (fun i j => blk W w i j / √n) 8}) ∪ {W | (n : ℝ) < Y n W}
      ∪ (⋃ b : Fin K, {W | 1 ≤ |momF ψ (G n K W) b - momStar mat tr σ φ ψ K b|}) ∪ {W | ε / 2 ≤ |T n W - t|}
  refine ⟨B, ?_, ?_⟩
  · -- (22): the complement of the typical set has probability → 0
    have hsum : Tendsto (fun n => (∑ w, matsLaw M n {W | ¬ OpNormLe (fun i j => blk W w i j / √n) 8})
        + matsLaw M n {W | (n : ℝ) < Y n W}
        + (∑ b : Fin K, matsLaw M n {W | 1 ≤ |momF ψ (G n K W) b - momStar mat tr σ φ ψ K b|})
        + matsLaw M n {W | ε / 2 ≤ |T n W - t|}) atTop (𝓝 0) := by
      have h1 := tendsto_finsetSum (univ : Finset (Fin M)) fun w _ => opNormBoundC_eight M w
      have h3 := tendsto_finsetSum (univ : Finset (Fin K)) fun b _ => hmom b b.isLt.le 1 one_pos
      simpa using ((h1.add (Tight.tendsto_gt_self (hB q))).add h3).add (hT (ε / 2) (half_pos hε))
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) fun n => ?_
    refine (measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans (add_le_add
      ((measure_union_le _ _).trans (add_le_add (measure_iUnion_fintype_le _ _) le_rfl))
      (measure_iUnion_fintype_le _ _))) le_rfl)
  · -- (23)–(24): off the bad set, the neighbourhood of radius n^δ stays within ε of the limit
    set mx := ∑ b : Fin K, |momStar mat tr σ φ ψ K b|
    have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ δ) atTop atTop :=
      (tendsto_rpow_atTop hδ).comp tendsto_natCast_atTop_atTop
    filter_upwards [eventually_ge_atTop 1, hr.eventually_gt_atTop (mx + 1 + 2 * C / ε)] with n hn hrn W hW V hd
    set r := (n : ℝ) ^ δ
    have hr4 : r ^ (4 * D) = n := rpow_pow_eq hD
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hmx : 0 ≤ mx := sum_nonneg fun _ _ => abs_nonneg _
    have hCε : 0 ≤ 2 * C / ε := by positivity
    have hr1 : 1 ≤ r := by linarith
    have hsq : √(n : ℝ) = r ^ (2 * D) := by
      rw [← hr4, show 4 * D = 2 * D * 2 by ring, pow_mul, Real.sqrt_sq (by positivity)]
    simp only [B, Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le, not_lt, not_not] at hW
    obtain ⟨⟨⟨hop, hY⟩, hm⟩, hTW⟩ := hW
    have hrow := rows_le_of_rowMom hD hn hY
    have hmom' : ‖momV ψ (G n K W)‖ ≤ r := by
      refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun b => ?_
      rw [Real.norm_eq_abs]
      have h1 : |momStar mat tr σ φ ψ K b| ≤ mx :=
        single_le_sum (f := fun b : Fin K => |momStar mat tr σ φ ψ K b|) (fun _ _ => abs_nonneg _) (mem_univ b)
      have h2 := abs_sub_abs_le_abs_sub (momF ψ (G n K W) b) (momStar mat tr σ φ ψ K b)
      have h3 := hm b
      simp only [momV]
      linarith
    have hRn : r ≤ √n := by
      rw [hsq]
      exact le_self_pow₀ hr1 (by omega)
    have hst := hs n r W V hr1 hRn hd.le ⟨hop, hrow, hmom'⟩
    have hsmall : C * r ^ D / √n < ε / 2 := by
      rw [hsq, show 2 * D = D + D by ring, pow_add, ← div_div, mul_div_assoc, div_self (by positivity), mul_one,
        div_lt_iff₀ (by positivity)]
      have : r ≤ r ^ D := le_self_pow₀ hr1 (by omega)
      have : 2 * C / ε < r := by linarith
      rw [div_lt_iff₀ hε] at this
      nlinarith
    calc |T n V - t| ≤ |T n V - T n W| + |T n W - t| := abs_sub_le _ _ _
      _ < ε / 2 + ε / 2 := add_lt_add_of_le_of_lt (hst.trans hsmall.le) hTW
      _ = ε := add_halves ε

/-- Freezing the moments of a jointly pseudo-Lipschitz h gives a pseudo-Lipschitz function of the row (P68 (33)). -/
lemma pl_freeze {a k : ℕ} {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hh : PseudoLipschitz (Programs.NoRank.stacked h) L p) (m0 : Fin a → ℝ) :
    PseudoLipschitz (h m0) (|L| * (1 + 2 * ‖m0‖) ^ p) p := fun u u' => by
  have hb := Programs.NoRank.jointPL_bound hh m0 m0 u u'
  simp only [sub_self, norm_zero, zero_add] at hb
  have hm := norm_nonneg m0
  have hu := norm_nonneg u
  have hu' := norm_nonneg u'
  calc |h m0 u - h m0 u'| ≤ |L| * (1 + ‖m0‖ + ‖u‖ + ‖m0‖ + ‖u'‖) ^ p * ‖u - u'‖ := hb
    _ ≤ |L| * ((1 + 2 * ‖m0‖) * (1 + ‖u‖ + ‖u'‖)) ^ p * ‖u - u'‖ := by
        gcongr
        nlinarith
    _ = |L| * (1 + 2 * ‖m0‖) ^ p * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by
        rw [mul_pow]
        ring

/-- Joint averages (1/n) Σ_i h(m_<K; g_i) converge in probability to E h(m*; Z), given bounded moments: the
executed rows are close to the frozen ones (`NoRank.close_of_momBdd`, `NoRank.cvp_avg_jointPL`), which obey the master
theorem. -/
theorem jointAvg_cvp (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : Programs.NoRank.MomBdd (fun n Ws => G n K Ws)) {h : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hh : PseudoLipschitz (Programs.NoRank.stacked h) L p) :
    CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, h (momV ψ (G n K Ws)) (G n K Ws i)) / n)
      (∫ ξ, h (fun c => momStar mat tr σ φ ψ K c) (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)) := by
  obtain ⟨hcl, hm⟩ := Programs.NoRank.close_of_momBdd mat tr σ φ ψ hφ hψ le_rfl hB
  have hG := Programs.GenX.good_frozen_of_jointPL mat tr σ hψ (Programs.GenX.jointPL_phiFrozen_of mat tr σ hφ)
    (le_refl K)
  have h1 := Programs.NoRank.cvp_avg_jointPL hh hcl (m := fun n Ws => momV ψ (G n K Ws))
    (fun b => hm b b.isLt.le) (Programs.NoRank.weakTailUI_of_good hG (2 * p + 1))
    (Programs.NoRank.weakTailUI_of_momBdd hB (2 * p + 1))
  have h2 := hG.2 _ _ p (pl_freeze hh fun c => momStar mat tr σ φ ψ K c)
  have h3 := h1.add h2
  rw [zero_add] at h3
  exact h3.congr fun n Ws => sub_add_cancel _ _

/-- **NETSOR⊤+ master theorem, complete convergence, no rank hypothesis** (P68 (4)–(5), (24)): given bounded empirical
moments, every pseudo-Lipschitz average of the executed rows, every average of a jointly pseudo-Lipschitz function
of (moments m_<K, row) and every moment m_b, b ≤ K, has bad events in every rate ideal. -/
theorem master_complete_of_momBdd {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : Programs.NoRank.MomBdd (fun n Ws => G n K Ws)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvI I (fun n => matsLaw M n) (fun n Ws => (∑ i, f (G n K Ws i)) / n)
        (∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K))) ∧
    (∀ (h : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      PseudoLipschitz (fun v : Fin (K + K) → ℝ => h (fun b => v (Fin.castAdd K b)) (fun c => v (Fin.natAdd K c))) L p →
      CvI I (fun n => matsLaw M n) (fun n Ws => (∑ i, h (momV ψ (G n K Ws)) (G n K Ws i)) / n)
        (∫ ξ, h (fun c => momStar mat tr σ φ ψ K c) (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K))) ∧
    ∀ b ≤ K, CvI I (fun n => matsLaw M n) (fun n Ws => momF ψ (G n K Ws) b) (momStar mat tr σ φ ψ K b) := by
  have hm := Programs.NoRank.master_of_momBdd mat tr σ φ ψ hφ hψ K hB
  refine ⟨fun f L p hf => ?_, fun h L p hh => ?_, fun b hb => ?_⟩
  · exact cvI_of_stable mat tr σ φ ψ hI hφ hψ K hB (avg_stable mat tr σ φ ψ hφ hψ K hf) (hm.1 p f L hf)
  · exact cvI_of_stable mat tr σ φ ψ hI hφ hψ K hB
      (avgJ_stable mat tr σ φ ψ hφ hψ K (abs_nonneg L) (Programs.NoRank.jointPL_bound hh))
      (jointAvg_cvp mat tr σ φ ψ hφ hψ K hB hh)
  · exact cvI_of_stable mat tr σ φ ψ hI hφ hψ K hB (mom_stable mat tr σ φ ψ hφ hψ hb) (hm.2 b hb)

/-- **The same almost surely, under every coupling of the widths.** -/
theorem master_as_of_momBdd (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : Programs.NoRank.MomBdd (fun n Ws => G n K Ws))
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      ∀ᵐ ω ∂P, Tendsto (fun n => (∑ i, f (G n K (W n ω) i)) / n) atTop
        (𝓝 (∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)))) ∧
    (∀ (h : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      PseudoLipschitz (fun v : Fin (K + K) → ℝ => h (fun b => v (Fin.castAdd K b)) (fun c => v (Fin.natAdd K c))) L p →
      ∀ᵐ ω ∂P, Tendsto (fun n => (∑ i, h (momV ψ (G n K (W n ω))) (G n K (W n ω) i)) / n) atTop
        (𝓝 (∫ ξ, h (fun c => momStar mat tr σ φ ψ K c)
          (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Tendsto (fun n => momF ψ (G n K (W n ω)) b) atTop (𝓝 (momStar mat tr σ φ ψ K b)) := by
  have h := master_complete_of_momBdd mat tr σ φ ψ rateIdeal_invSqRate hφ hψ K hB
  exact ⟨fun f L p hf => ae_tendsto_of_invSq (h.1 f L p hf) P W hW hlaw,
    fun g L p hg => ae_tendsto_of_invSq (h.2.1 g L p hg) P W hW hlaw,
    ae_all_tendsto_of_invSq (X := fun b n Ws => momF ψ (G n K Ws) b) h.2.2 P W hW hlaw⟩

end TensorEngine.ProgramsAS
