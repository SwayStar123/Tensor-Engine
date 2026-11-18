/- Transfer from exact class sizes d_c m to class sizes n_c = d_c m + o(m) (`class_ray_transfer`). -/
import TensorEngine.Proofs.Blocks.RectZdot.RayExact
import TensorEngine.Proofs.Programs.Stability.Inputs
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### Convergence in probability: utilities -/

section Util

variable {M : ℕ}

lemma cvp_of_tendsto {e : ℕ → ℝ} {c : ℝ} (h : Tendsto e atTop (𝓝 c)) :
    CvP (fun n => matsLaw M n) (fun n _ => e n) c := by
  intro ε hε
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [h.eventually (Metric.ball_mem_nhds c hε)] with n hn
  have : {Ws : Idx M n → ℝ | ε ≤ |e n - c|} = ∅ := by
    ext Ws
    simpa [Real.dist_eq] using hn
  simp [this]

lemma cvp_congr_ev {X Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} {c : ℝ} (hXY : ∀ᶠ n in atTop, ∀ Ws, X n Ws = Y n Ws)
    (h : CvP (fun n => matsLaw M n) X c) : CvP (fun n => matsLaw M n) Y c := by
  intro ε hε
  refine (h ε hε).congr' ?_
  filter_upwards [hXY] with n hn
  have : {Ws : Idx M n → ℝ | ε ≤ |X n Ws - c|} = {Ws | ε ≤ |Y n Ws - c|} := by
    ext Ws
    simp only [Set.mem_ofPred_eq, hn Ws]
  rw [this]

lemma cvp_zero_of_msToZero {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (h : Stab.MsToZero V) :
    CvP (fun n => matsLaw M n) (fun n Ws => Stab.ms (V n Ws)) 0 := by
  intro ε hε
  simpa [abs_of_nonneg (Stab.ms_nonneg _)] using h ε hε

lemma msToZero_of_cvp {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ}
    (hY : CvP (fun n => matsLaw M n) Y 0) (hle : ∀ᶠ n in atTop, ∀ Ws, Stab.ms (V n Ws) ≤ Y n Ws) :
    Stab.MsToZero V := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hY ε hε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hle] with n hn
  refine measure_mono fun Ws (hw : ε ≤ Stab.ms (V n Ws)) => ?_
  show ε ≤ |Y n Ws - 0|
  rw [sub_zero]
  exact hw.trans ((hn Ws).trans (le_abs_self _))

lemma cvp_zero_le {Y Y' : (n : ℕ) → (Idx M n → ℝ) → ℝ} (hY : CvP (fun n => matsLaw M n) Y 0)
    (h0 : ∀ n Ws, 0 ≤ Y' n Ws) (hle : ∀ᶠ n in atTop, ∀ Ws, Y' n Ws ≤ Y n Ws) :
    CvP (fun n => matsLaw M n) Y' 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hY ε hε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hle] with n hn
  refine measure_mono fun Ws (hw : ε ≤ |Y' n Ws - 0|) => ?_
  show ε ≤ |Y n Ws - 0|
  rw [sub_zero, abs_of_nonneg (h0 n Ws)] at hw
  rw [sub_zero]
  exact hw.trans ((hn Ws).trans (le_abs_self _))

lemma bdd_of_le {Y Y' : (n : ℕ) → (Idx M n → ℝ) → ℝ} (hY : Stab.BddInProb Y) (hle : ∀ n Ws, Y' n Ws ≤ Y n Ws) :
    Stab.BddInProb Y' := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY δ hδ
  refine ⟨B, hB.mono fun n hn => le_trans (measure_mono fun Ws (hw : B < Y' n Ws) => ?_) hn⟩
  exact lt_of_lt_of_le hw (hle n Ws)

/-- The squares of an empirically uniformly integrable array carry a vanishing mass on index sets of vanishing
    fraction. -/
lemma cvp_zero_of_empUI {B : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (hB : Stab.EmpUI B) (S : (w : ℕ) → Finset (Fin w))
    (hS : Tendsto (fun w => ((S w).card : ℝ) / w) atTop (𝓝 0)) :
    CvP (fun n => matsLaw M n) (fun w Ws => (∑ i ∈ S w, B w Ws i ^ 2) / w) 0 := by
  intro ε hε
  obtain ⟨R, hR⟩ := hB (ε / 2) (half_pos hε)
  have hsmall : ∀ᶠ w : ℕ in atTop, R ^ 2 * (((S w).card : ℝ) / w) < ε / 2 := by
    have h0 : R ^ 2 * 0 < ε / 2 := by simpa using half_pos hε
    exact (hS.const_mul (R ^ 2)).eventually (gt_mem_nhds h0)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hR (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hsmall] with w hw
  refine measure_mono fun Ws (hws : ε ≤ |(∑ i ∈ S w, B w Ws i ^ 2) / w - 0|) => ?_
  show ε / 2 ≤ (∑ i : Fin w, if R < |B w Ws i| then B w Ws i ^ 2 else 0) / w
  rw [sub_zero, abs_of_nonneg (div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg w))] at hws
  have hpt : ∀ i, B w Ws i ^ 2 ≤ R ^ 2 + (if R < |B w Ws i| then B w Ws i ^ 2 else 0) := fun i => by
    split_ifs with h
    · nlinarith [sq_nonneg R]
    · have h0 := abs_nonneg (B w Ws i)
      have : |B w Ws i| ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ h0 (not_lt.1 h) 2
      rw [sq_abs] at this
      linarith
  have h1 : ∑ i ∈ S w, B w Ws i ^ 2 ≤ ∑ i ∈ S w, (R ^ 2 + (if R < |B w Ws i| then B w Ws i ^ 2 else 0)) :=
    Finset.sum_le_sum fun i _ => hpt i
  have h2 : ∑ i ∈ S w, (if R < |B w Ws i| then B w Ws i ^ 2 else 0)
      ≤ ∑ i : Fin w, (if R < |B w Ws i| then B w Ws i ^ 2 else 0) :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => by split_ifs <;> positivity
  rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at h1
  have hw0 : (0 : ℝ) ≤ w := Nat.cast_nonneg w
  rcases hw0.eq_or_lt with hz | hpos
  · rw [← hz, div_zero] at hws
    linarith
  · have h3 : ε * w ≤ ∑ i ∈ S w, B w Ws i ^ 2 := (le_div_iff₀ hpos).1 hws
    have h4 : R ^ 2 * (S w).card < ε / 2 * w := by
      have := mul_lt_mul_of_pos_right hw hpos
      rwa [mul_assoc, div_mul_cancel₀ _ hpos.ne'] at this
    rw [le_div_iff₀ hpos]
    nlinarith
end Util

/-! ### The setup: a class program of sizes n1 below the block program of sizes μ d, on square width w -/

section Setup

variable (P : CSpec)

/-- Class sizes d_c μ_w of the block program, as a function of the square width w. -/
abbrev blkSize (d : Fin P.C → ℕ) (μ : ℕ → ℕ) : ℕ → Fin P.C → ℕ := fun w c => μ w * d c

/-- Class sizes n1 (the class program) inside the exact sizes μ d (the block program) inside the width w, all of
    relative size ρ_c. -/
structure RaySetup (d : Fin P.C → ℕ) (μ : ℕ → ℕ) (n1 : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) : Prop where
  le12 : ∀ w c, n1 w c ≤ μ w * d c
  le2w : ∀ w c, μ w * d c ≤ w
  ρ_pos : ∀ c, 0 < ρ c
  r1 : ∀ c, Tendsto (fun w => (n1 w c : ℝ) / w) atTop (𝓝 (ρ c))
  r2 : ∀ c, Tendsto (fun w => ((μ w * d c : ℕ) : ℝ) / w) atTop (𝓝 (ρ c))
  hμ : Tendsto μ atTop atTop

end Setup

/-! ### Block facts at square width w -/

section BlockFacts

variable (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

/-- Coordinates of the limit row map are pseudo-Lipschitz in ξ. -/
lemma blockZ_pl (S : Spec D) (hPL : BlockPL S) {K : ℕ} {f : (Fin K → Fin D → ℝ) → ℝ}
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => f (blockZ S K ξ)) L p := by
  obtain ⟨L, p, hf'⟩ := pl_test S.hD hf
  exact (locPL_comp_zGM (eMat S) (eTr S) (eσ S) (eφ S) (jointPL_eφ S hPL)
    (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D))) hf').pl_at


/-- The cutoff limits of a block column vanish as the cutoff grows (uniform integrability of the limit row). -/
lemma cutoff_small (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (K : ℕ) (s : Fin K) (η : ℝ) (hη : 0 < η) :
    ∃ R : ℝ, blockLimit (toBlock P d hD hdD) K
      (classTest P d hdD (P.outC s) (fun u => max (u s ^ 2 - R ^ 2) 0)) < η := by
  set S := toBlock P d hD hdD with hS
  have hPL := toBlock_blockPL P d hD hdD hφ
  set c := P.outC s with hc
  have hZ : ∀ a : Fin D, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => blockZ S K ξ s a) L p := fun a =>
    blockZ_pl S hPL (f := fun r => r s a) (PLx.coord (finProdFinEquiv (s, a)))
  set T : (Fin (K * (D * D)) → ℝ) → ℝ := fun ξ => ∑ a : Fin (d c), (blockZ S K ξ s (Fin.castLE (hdD c) a)) ^ 2
    with hT
  have hTi : Integrable T (stdPi (K * (D * D))) :=
    integrable_finsetSum _ fun a _ => by
      obtain ⟨L, p, h⟩ := hZ (Fin.castLE (hdD c) a)
      simpa [sq] using integrable_sq_of_pl h
  have hTc : Continuous T := continuous_finsetSum _ fun a _ => by
    obtain ⟨L, p, h⟩ := hZ (Fin.castLE (hdD c) a)
    exact h.continuous.pow 2
  have hT0 : ∀ ξ, 0 ≤ T ξ := fun ξ => Finset.sum_nonneg fun a _ => sq_nonneg _
  have hsq : Integrable (fun ξ => Real.sqrt (T ξ) ^ 2) (stdPi (K * (D * D))) := by
    simpa only [Real.sq_sqrt (hT0 _)] using hTi
  obtain ⟨R, hR⟩ := Stab.exists_cutoff_integral_lt hsq η hη
  refine ⟨R, lt_of_le_of_lt ?_ hR⟩
  simp only [Real.sq_sqrt (hT0 _)]
  have hgi : Integrable (fun ξ => max (T ξ - R ^ 2) 0) (stdPi (K * (D * D))) := by
    refine hTi.mono' ((hTc.sub continuous_const).max continuous_const).aestronglyMeasurable
      (Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
    exact max_le (by nlinarith [sq_nonneg R, hT0 ξ]) (hT0 ξ)
  unfold blockLimit
  refine integral_mono_of_nonneg (Eventually.of_forall fun ξ => ?_) hgi (Eventually.of_forall fun ξ => ?_)
  · unfold classTest
    exact div_nonneg (Finset.sum_nonneg fun a _ => le_max_right _ _) (Nat.cast_nonneg _)
  · unfold classTest
    have hdpos : (0 : ℝ) < d c := by exact_mod_cast hd c
    rw [div_le_iff₀ hdpos]
    have : ∀ a : Fin (d c), max ((if P.outC s = c then blockZ S K ξ s (Fin.castLE (hdD c) a) else 0) ^ 2 - R ^ 2) 0
        ≤ max (T ξ - R ^ 2) 0 := fun a => by
      simp only [show P.outC s = c from rfl, ite_true]
      refine max_le_max (sub_le_sub_right ?_ _) le_rfl
      exact Finset.single_le_sum (f := fun a : Fin (d c) => (blockZ S K ξ s (Fin.castLE (hdD c) a)) ^ 2)
        (fun a _ => sq_nonneg _) (Finset.mem_univ a)
    refine (Finset.sum_le_sum fun a _ => this a).trans ?_
    simp [mul_comm]


variable {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ}

/-- The block master theorem at square width w: the class average of the block program's masked square run. -/
lemma cvp_block (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (H : RaySetup P d μ n1 ρ) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) :
    CvP (fun w => matsLaw P.M w)
      (fun w Ws => cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
  have h : CvP (fun w => cLaw P (blkSize P d μ w)) (fun w W => cAvg P (blkSize P d μ w) W K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
    intro ε hε
    have h2 := (cAvg_tendsto_blockLimit P d hD hdD hφ K c f L hf ε hε).comp H.hμ
    simp only [Function.comp_def] at h2
    exact h2
  have hmeas : ∀ w, Measurable (cRestrict P (blkSize P d μ w) (H.le2w w)) := fun w =>
    measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hmap : ∀ w, (matsLaw P.M w).map (cRestrict P (blkSize P d μ w) (H.le2w w)) = cLaw P (blkSize P d μ w) :=
    fun w => cLaw_restrict P (blkSize P d μ w) (H.le2w w)
  have := CvP.transport (Ω := fun w => CIdx P (blkSize P d μ w) → ℝ) (μ := fun w => cLaw P (blkSize P d μ w))
    (Ω' := fun w => Idx P.M w → ℝ) (μ' := fun w => matsLaw P.M w)
    (f := fun w => cRestrict P (blkSize P d μ w) (H.le2w w)) hmeas hmap h
  intro ε hε
  exact this ε hε

include hD hdD in
/-- The block program's columns (masked to their class sizes) are empirically uniformly integrable. -/
lemma block_empUI (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (K : ℕ) (s : Fin K) :
    Stab.EmpUI (fun w Ws i => if (i : ℕ) < blkSize P d μ w (P.outC s) then
      gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s else 0) := by
  refine Stab.empUI_of_tendsto _ (fun R => ρ (P.outC s) * blockLimit (toBlock P d hD hdD) K
    (classTest P d hdD (P.outC s) (fun u => max (u s ^ 2 - R ^ 2) 0))) (fun R ε hε => ?_) (fun η hη => ?_)
  · have h1 := (cvp_of_tendsto (M := P.M) (H.r2 (P.outC s))).mul
      (cvp_block P d hD hdD hφ H K (P.outC s) (fun u => max (u s ^ 2 - R ^ 2) 0) 1 (Stab.pseudoLipschitz_cutoff s R))
    have key : CvP (fun n => matsLaw P.M n) (fun w Ws => (∑ i : Fin w, max (((if (i : ℕ) < blkSize P d μ w (P.outC s)
        then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s else 0)) ^ 2 - R ^ 2) 0) / w)
        (ρ (P.outC s) * blockLimit (toBlock P d hD hdD) K
          (classTest P d hdD (P.outC s) (fun u => max (u s ^ 2 - R ^ 2) 0))) := by
      refine cvp_congr_ev (Eventually.of_forall fun w Ws => ?_) h1
      have hnw := H.le2w w (P.outC s)
      rw [cAvg_eq_gvarsT P (blkSize P d μ) (H.le2w w) Ws K (P.outC s) (fun u => max (u s ^ 2 - R ^ 2) 0)]
      have e1 : ∑ i : Fin w, max (((if (i : ℕ) < blkSize P d μ w (P.outC s)
          then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s else 0)) ^ 2 - R ^ 2) 0
          = ∑ q : Fin (blkSize P d μ w (P.outC s)),
            max (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws (Fin.castLE hnw q) s ^ 2 - R ^ 2) 0 := by
        rw [← sum_fin_lt hnw (fun j => max (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j s ^ 2 - R ^ 2) 0)]
        refine Finset.sum_congr rfl fun i _ => ?_
        split_ifs
        · rfl
        · exact max_eq_right (by nlinarith [sq_nonneg R])
      rw [e1]
      by_cases h0 : blkSize P d μ w (P.outC s) = 0
      · have : IsEmpty (Fin (blkSize P d μ w (P.outC s))) := by rw [h0]; infer_instance
        simp [Finset.univ_eq_empty]
      · have h0' : (blkSize P d μ w (P.outC s) : ℝ) ≠ 0 := by exact_mod_cast h0
        simp only [ite_true]
        rw [mul_div_assoc', mul_comm]
        have hw0 : (w : ℝ) ≠ 0 := by
          have : 0 < w := lt_of_lt_of_le (Nat.pos_of_ne_zero h0) hnw
          exact_mod_cast this.ne'
        have e : ((μ w * d (P.outC s) : ℕ) : ℝ) = (blkSize P d μ w (P.outC s) : ℕ) := rfl
        rw [e]
        field_simp
        rfl
    exact key ε hε
  · obtain ⟨R, hR⟩ := cutoff_small P d hD hdD hd hφ K s (η / ρ (P.outC s)) (div_pos hη (H.ρ_pos _))
    exact ⟨R, (lt_div_iff₀ (H.ρ_pos _)).1 hR |>.trans_eq' (mul_comm _ _) |>.trans_eq (by ring)⟩

end BlockFacts

/-! ### Deterministic estimates -/

section Det

/-- Pointwise bound of the input difference of two masked, rescaled rows (class sizes p1, p2). -/
lemma input_pt (a1 a2 σ u1 u2 : ℝ) (p1 p2 j : ℕ) :
    ((if j < p1 then a1 * (σ * u1) else 0) - (if j < p2 then a2 * (σ * u2) else 0)) ^ 2
      ≤ 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 + 2 * σ ^ 2 * (a1 - a2) ^ 2 * (if j < p2 then u2 ^ 2 else 0)
        + σ ^ 2 * a1 ^ 2 * (if p2 ≤ j ∧ j < p1 then u1 ^ 2 else 0)
        + σ ^ 2 * a2 ^ 2 * (if p1 ≤ j ∧ j < p2 then u2 ^ 2 else 0) := by
  have t1 : 0 ≤ 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 := by positivity
  have t2 : 0 ≤ 2 * σ ^ 2 * (a1 - a2) ^ 2 * u2 ^ 2 := by positivity
  have t3 : 0 ≤ σ ^ 2 * a1 ^ 2 * u1 ^ 2 := by positivity
  have t4 : 0 ≤ σ ^ 2 * a2 ^ 2 * u2 ^ 2 := by positivity
  by_cases hj1 : j < p1
  · by_cases hj2 : j < p2
    · have h3 : ¬ (p2 ≤ j ∧ j < p1) := fun h => absurd hj2 (not_lt.2 h.1)
      have h4 : ¬ (p1 ≤ j ∧ j < p2) := fun h => absurd hj1 (not_lt.2 h.1)
      simp only [h3, h4, ↓reduceIte]
      simp only [hj1, hj2, ↓reduceIte, mul_zero, add_zero]
      set x := σ * a1 * (u1 - u2)
      set y := σ * (a1 - a2) * u2
      have e : a1 * (σ * u1) - a2 * (σ * u2) = x + y := by simp only [x, y]; ring
      have e1 : 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 = 2 * x ^ 2 := by simp only [x]; ring
      have e2 : 2 * σ ^ 2 * (a1 - a2) ^ 2 * u2 ^ 2 = 2 * y ^ 2 := by simp only [y]; ring
      rw [e, e1, e2]
      nlinarith [sq_nonneg (x - y)]
    · have h3 : p2 ≤ j ∧ j < p1 := ⟨not_lt.1 hj2, hj1⟩
      have h4 : ¬ (p1 ≤ j ∧ j < p2) := fun h => absurd hj1 (not_lt.2 h.1)
      simp only [h4, ↓reduceIte]
      simp only [h3, and_self, hj2, ↓reduceIte, sub_zero, mul_zero, add_zero]
      have : (a1 * (σ * u1)) ^ 2 = σ ^ 2 * a1 ^ 2 * u1 ^ 2 := by ring
      rw [this]
      nlinarith [mul_nonneg (mul_nonneg (sq_nonneg σ) (sq_nonneg (a1 - a2))) (sq_nonneg u2)]
  · by_cases hj2 : j < p2
    · have h3 : ¬ (p2 ≤ j ∧ j < p1) := fun h => absurd hj2 (not_lt.2 h.1)
      have h4 : p1 ≤ j ∧ j < p2 := ⟨not_lt.1 hj1, hj2⟩
      simp only [h3, ↓reduceIte]
      simp only [h4, and_self, hj1, ↓reduceIte, zero_sub, neg_sq, mul_zero]
      have : (a2 * (σ * u2)) ^ 2 = σ ^ 2 * a2 ^ 2 * u2 ^ 2 := by ring
      rw [this]
      nlinarith
    · have h3 : ¬ (p2 ≤ j ∧ j < p1) := fun h => hj1 h.2
      have h4 : ¬ (p1 ≤ j ∧ j < p2) := fun h => hj2 h.2
      simp only [hj1, hj2, ite_false, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero,
        add_zero]
      positivity

lemma ms_input_le {w : ℕ} (p1 p2 : ℕ) (a1 a2 σ : ℝ) (u1 u2 : Fin w → ℝ) :
    Stab.ms (fun j : Fin w => (if (j : ℕ) < p1 then a1 * (σ * u1 j) else 0)
        - (if (j : ℕ) < p2 then a2 * (σ * u2 j) else 0))
      ≤ 2 * σ ^ 2 * a1 ^ 2 * Stab.ms (fun j => u1 j - u2 j)
        + 2 * σ ^ 2 * (a1 - a2) ^ 2 * ((∑ j : Fin w, if (j : ℕ) < p2 then u2 j ^ 2 else 0) / w)
        + σ ^ 2 * a1 ^ 2 * ((∑ j ∈ Finset.univ.filter (fun j : Fin w => p2 ≤ (j : ℕ) ∧ (j : ℕ) < p1), u1 j ^ 2) / w)
        + σ ^ 2 * a2 ^ 2 * ((∑ j ∈ Finset.univ.filter (fun j : Fin w => p1 ≤ (j : ℕ) ∧ (j : ℕ) < p2), u2 j ^ 2) / w) := by
  unfold Stab.ms
  rw [Finset.sum_filter, Finset.sum_filter]
  calc (∑ j : Fin w, ((if (j : ℕ) < p1 then a1 * (σ * u1 j) else 0)
          - (if (j : ℕ) < p2 then a2 * (σ * u2 j) else 0)) ^ 2) / w
      ≤ (∑ j : Fin w, (2 * σ ^ 2 * a1 ^ 2 * (u1 j - u2 j) ^ 2
          + 2 * σ ^ 2 * (a1 - a2) ^ 2 * (if (j : ℕ) < p2 then u2 j ^ 2 else 0)
          + σ ^ 2 * a1 ^ 2 * (if p2 ≤ (j : ℕ) ∧ (j : ℕ) < p1 then u1 j ^ 2 else 0)
          + σ ^ 2 * a2 ^ 2 * (if p1 ≤ (j : ℕ) ∧ (j : ℕ) < p2 then u2 j ^ 2 else 0))) / w :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => input_pt a1 a2 σ (u1 j) (u2 j) p1 p2 j)
          (Nat.cast_nonneg w)
    _ = _ := by
        simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
        ring

lemma lip_abs {K : ℕ} {f : (Fin K → ℝ) → ℝ} {Lf : NNReal} (hf : LipschitzWith Lf f) (u v : Fin K → ℝ) :
    |f u - f v| ≤ (Lf : ℝ) * ‖u - v‖ := by
  have := hf.dist_le_mul u v
  rwa [Real.dist_eq, dist_eq_norm] at this

/-- A Lipschitz function composed with a coordinate mask is Lipschitz (sup norm). -/
lemma lip_mask {k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : NNReal} (h : LipschitzWith L φ) (m : Fin k → Prop)
    [DecidablePred m] (u v : Fin k → ℝ) :
    |φ (fun t => if m t then u t else 0) - φ (fun t => if m t then v t else 0)| ≤ (L : ℝ) * ‖u - v‖ := by
  refine (lip_abs h _ _).trans (mul_le_mul_of_nonneg_left ?_ L.2)
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => ?_
  by_cases ht : m t
  · simpa [ht] using norm_le_pi_norm (u - v) t
  · simp [ht]

lemma abs_lip_le {k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : NNReal} (h : LipschitzWith L φ) (u : Fin k → ℝ) :
    |φ u| ≤ |φ 0| + L * ‖u‖ := by
  have h1 := lip_abs h u 0
  rw [sub_zero] at h1
  have := abs_sub_abs_le_abs_sub (φ u) (φ 0)
  linarith

lemma sq_lip_bound {k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : NNReal} (h : LipschitzWith L φ) (u : Fin k → ℝ) :
    φ u ^ 2 ≤ 2 * φ 0 ^ 2 + 2 * (L : ℝ) ^ 2 * ‖u‖ ^ 2 := by
  have h3 : φ u ^ 2 ≤ (|φ 0| + L * ‖u‖) ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_lip_le φ h u) 2
  nlinarith [sq_nonneg (|φ 0| - L * ‖u‖), sq_abs (φ 0)]

/-- The square of a Lipschitz function is pseudo-Lipschitz of degree 1. -/
lemma pl_sq_lip {k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : NNReal} (h : LipschitzWith L φ) :
    PseudoLipschitz (fun u => φ u ^ 2) ((L : ℝ) * (2 * |φ 0| + L)) 1 := by
  intro u v
  have hd := lip_abs h u v
  have bu := abs_lip_le φ h u
  have bv := abs_lip_le φ h v
  have hs : |φ u + φ v| ≤ (2 * |φ 0| + L) * (1 + ‖u‖ + ‖v‖) := by
    have := abs_add_le (φ u) (φ v)
    have h0 := abs_nonneg (φ 0)
    have hL : (0 : ℝ) ≤ L := L.2
    nlinarith [norm_nonneg u, norm_nonneg v, mul_nonneg h0 (norm_nonneg u), mul_nonneg h0 (norm_nonneg v)]
  have e : φ u ^ 2 - φ v ^ 2 = (φ u - φ v) * (φ u + φ v) := by ring
  rw [e, abs_mul, pow_one]
  calc |φ u - φ v| * |φ u + φ v| ≤ (L * ‖u - v‖) * ((2 * |φ 0| + L) * (1 + ‖u‖ + ‖v‖)) :=
        mul_le_mul hd hs (abs_nonneg _) (by positivity)
    _ = (L : ℝ) * (2 * |φ 0| + L) * (1 + ‖u‖ + ‖v‖) * ‖u - v‖ := by ring

end Det

/-! ### The inputs of the two programs are close -/

section Inputs

variable (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)
  {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ}

/-- The class sum of a degree-1 test of the block program's masked rows, normalised by the width. -/
lemma cvp_class_sum (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (H : RaySetup P d μ n1 ρ) (K : ℕ)
    (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) :
    CvP (fun n => matsLaw P.M n) (fun w Ws => (∑ j : Fin w, if (j : ℕ) < blkSize P d μ w c then
        f (fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
        else 0) / w)
      (ρ c * blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
  have h1 := (cvp_of_tendsto (M := P.M) (H.r2 c)).mul (cvp_block P d hD hdD hφ H K c f L hf)
  refine cvp_congr_ev (Eventually.of_forall fun w Ws => ?_) h1
  have hnw := H.le2w w c
  rw [cAvg_eq_gvarsT P (blkSize P d μ) (H.le2w w) Ws K c f]
  rw [sum_fin_lt hnw (fun j => f (fun t : Fin K => if P.outC t = c then
    gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0))]
  by_cases h0 : blkSize P d μ w c = 0
  · have : IsEmpty (Fin (blkSize P d μ w c)) := by rw [h0]; infer_instance
    simp [Finset.univ_eq_empty]
  · have hw0 : (w : ℝ) ≠ 0 := by
      have : 0 < w := lt_of_lt_of_le (Nat.pos_of_ne_zero h0) hnw
      exact_mod_cast this.ne'
    have h0' : (blkSize P d μ w c : ℝ) ≠ 0 := by exact_mod_cast h0
    have e : ((μ w * d c : ℕ) : ℝ) = (blkSize P d μ w c : ℕ) := rfl
    rw [e]
    field_simp
    rfl

/-- The rows of the block program that the class program lacks (class c): indices in [n1_c, μ d_c). -/
abbrev mmSet (d : Fin P.C → ℕ) (μ : ℕ → ℕ) (n1 : ℕ → Fin P.C → ℕ) (c : Fin P.C) (w : ℕ) : Finset (Fin w) :=
  Finset.univ.filter (fun j : Fin w => n1 w c ≤ (j : ℕ) ∧ (j : ℕ) < blkSize P d μ w c)

lemma card_frac (H : RaySetup P d μ n1 ρ) (c : Fin P.C) :
    Tendsto (fun w => ((mmSet P d μ n1 c w).card : ℝ) / w) atTop (𝓝 0) := by
  have hlim : Tendsto (fun w => ((blkSize P d μ w c : ℕ) : ℝ) / w - (n1 w c : ℝ) / w) atTop (𝓝 (ρ c - ρ c)) :=
    (H.r2 c).sub (H.r1 c)
  rw [sub_self] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim
    (fun w => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) fun w => ?_
  have hcard : (mmSet P d μ n1 c w).card ≤ blkSize P d μ w c - n1 w c := by
    have := Finset.card_le_card_of_injOn (s := mmSet P d μ n1 c w) (t := Finset.Ico (n1 w c) (blkSize P d μ w c))
      (fun j : Fin w => (j : ℕ)) (fun j hj => Finset.mem_Ico.2 (Finset.mem_filter.1 hj).2)
      (fun j _ j' _ h => Fin.ext h)
    simpa using this
  have hc : ((mmSet P d μ n1 c w).card : ℝ) ≤ (blkSize P d μ w c : ℝ) - n1 w c := by
    have := (Nat.cast_le (α := ℝ)).2 hcard
    rwa [Nat.cast_sub (H.le12 w c)] at this
  rw [← sub_div]
  exact div_le_div_of_nonneg_right hc (Nat.cast_nonneg w)

include hD hdD in
/-- The block program's mass on the mismatch rows vanishes. -/
lemma cvp_mismatch (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (K : ℕ) (c : Fin P.C) :
    CvP (fun n => matsLaw P.M n) (fun w Ws => (∑ j ∈ mmSet P d μ n1 c w,
      ‖(fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)‖ ^ 2) / w)
      0 := by
  have hsum := CvP.finset_sum (μ := fun n => matsLaw P.M n) (Finset.univ : Finset (Fin K)) (X := fun (t : Fin K) (w : ℕ) (Ws : Idx P.M w → ℝ) =>
      (∑ i ∈ mmSet P d μ n1 c w, (if (i : ℕ) < blkSize P d μ w (P.outC t) then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i t else 0) ^ 2) / w) (a := fun _ => 0)
    (fun t _ => cvp_zero_of_empUI (block_empUI P d hD hdD hd hφ H K t) (mmSet P d μ n1 c) (card_frac P d H c))
  rw [Finset.sum_const_zero] at hsum
  refine cvp_zero_le hsum (fun w Ws => div_nonneg (Finset.sum_nonneg fun j _ => sq_nonneg _) (Nat.cast_nonneg _))
    (Eventually.of_forall fun w Ws => ?_)
  rw [← Finset.sum_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg w)
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun j hj => (Stab.norm_sq_le_sum_sq _).trans (Finset.sum_le_sum fun t _ => ?_)
  by_cases ht : P.outC t = c
  · have hjc : (j : ℕ) < blkSize P d μ w c := (Finset.mem_filter.1 hj).2.2
    simp [ht, hjc]
  · simp [ht]; positivity

include hD hdD in
/-- **The inputs of the class program and of the block program are close in mean square** when their earlier
    G-vars are. -/
lemma input_close (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (k : ℕ)
    (hc : ∀ c : Fin k, Stab.MsToZero (fun w Ws i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
        - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)) :
    Stab.MsToZero (fun w Ws => xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k) := by
  obtain ⟨L, hL⟩ := hφ k
  have hρ := H.ρ_pos
  have hr1 : Tendsto (fun w : ℕ => (w : ℝ) / n1 w (P.colC (P.mat k))) atTop (𝓝 (ρ (P.colC (P.mat k)))⁻¹) := by
    simpa [inv_div] using (H.r1 (P.colC (P.mat k))).inv₀ (hρ _).ne'
  have hr2 : Tendsto (fun w : ℕ => (w : ℝ) / blkSize P d μ w (P.colC (P.mat k))) atTop
      (𝓝 (ρ (P.colC (P.mat k)))⁻¹) := by
    simpa [inv_div] using (H.r2 (P.colC (P.mat k))).inv₀ (hρ _).ne'
  have ha1 := hr1.sqrt
  have ha2 := hr2.sqrt
  have hsq : ∀ (w n : ℕ), Real.sqrt ((w : ℝ) / n) ^ 2 = (w : ℝ) / n := fun w n =>
    Real.sq_sqrt (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  let φ' : (Fin k → ℝ) → ℝ := fun u => P.φ k (fun t => if P.outC t = P.inC k then u t else 0)
  have hφ' : ∀ u v, |φ' u - φ' v| ≤ (L : ℝ) * ‖u - v‖ := fun u v => lip_mask (P.φ k) hL _ u v
  have hx : ∀ (w : ℕ) (Ws : Idx P.M w → ℝ),
      (xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k)
      = fun j : Fin w => (if (j : ℕ) < n1 w (P.inC k) then Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j)) else 0)
        - (if (j : ℕ) < blkSize P d μ w (P.inC k) then Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j)) else 0) := by
    intro w Ws
    funext j
    simp only [Pi.sub_apply, Stab.xin_self]
    rfl
  -- the three bounding quantities
  set σk := P.σ k with hσk
  set φ0 := P.φ k 0 with hφ0
  refine msToZero_of_cvp (Y := fun w Ws =>
      (2 * σk ^ 2 * ((w : ℝ) / n1 w (P.colC (P.mat k))) * (L : ℝ) ^ 2) * ∑ s : Fin k, Stab.ms (fun i =>
        gvarsT P.mat P.tr (cX P n1) w k Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s)
      + (2 * σk ^ 2 * (Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k)))
          - Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))) ^ 2) *
        ((∑ j : Fin w, if (j : ℕ) < blkSize P d μ w (P.inC k) then
          (P.φ k (fun t : Fin k => if P.outC t = P.inC k then
            gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)) ^ 2 else 0) / w)
      + (σk ^ 2 * ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))) *
        (2 * φ0 ^ 2 * (((mmSet P d μ n1 (P.inC k) w).card : ℝ) / w) + 2 * (L : ℝ) ^ 2 *
          ((∑ j ∈ mmSet P d μ n1 (P.inC k) w, ‖(fun t : Fin k => if P.outC t = P.inC k then
            gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)‖ ^ 2) / w))) ?_ ?_
  · -- convergence
    have hT1 := (cvp_of_tendsto (M := P.M) ((hr1.const_mul (2 * σk ^ 2)).mul_const ((L : ℝ) ^ 2))).mul
      (CvP.finset_sum (μ := fun n => matsLaw P.M n) (Finset.univ : Finset (Fin k))
        (X := fun (s : Fin k) (w : ℕ) (Ws : Idx P.M w → ℝ) => Stab.ms (fun i =>
          gvarsT P.mat P.tr (cX P n1) w k Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s))
        (a := fun _ => 0) (fun s _ => cvp_zero_of_msToZero (hc s)))
    have hc2 : Tendsto (fun w : ℕ => 2 * σk ^ 2 * (Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k)))
        - Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))) ^ 2) atTop (𝓝 0) := by
      have := ((ha1.sub ha2).pow 2).const_mul (2 * σk ^ 2)
      simpa using this
    have hY := cvp_class_sum P d hD hdD hφ H k (P.inC k) (fun u => P.φ k u ^ 2) _ (pl_sq_lip (P.φ k) hL)
    have hT2 := (cvp_of_tendsto (M := P.M) hc2).mul hY
    have hZb : CvP (fun n => matsLaw P.M n) (fun w Ws =>
        2 * φ0 ^ 2 * (((mmSet P d μ n1 (P.inC k) w).card : ℝ) / w) + 2 * (L : ℝ) ^ 2 *
          ((∑ j ∈ mmSet P d μ n1 (P.inC k) w, ‖(fun t : Fin k => if P.outC t = P.inC k then
            gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)‖ ^ 2) / w)) (0 + 2 * (L : ℝ) ^ 2 * 0) :=
      (cvp_of_tendsto (M := P.M) (by simpa using (card_frac P d H (P.inC k)).const_mul (2 * φ0 ^ 2))).add
        ((CvP.const (μ := fun n => matsLaw P.M n) (2 * (L : ℝ) ^ 2)).mul (cvp_mismatch P d hD hdD hd hφ H k (P.inC k)))
    have hc3 : Tendsto (fun w : ℕ => σk ^ 2 * ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))) atTop
        (𝓝 (σk ^ 2 * (ρ (P.colC (P.mat k)))⁻¹)) := hr2.const_mul _
    have hT3 := (cvp_of_tendsto (M := P.M) hc3).mul hZb
    have := (hT1.add hT2).add hT3
    refine this.congr_lim ?_
    simp
  · refine Eventually.of_forall fun w Ws => ?_
    rw [hx w Ws]
    have hE : Finset.univ.filter (fun j : Fin w => blkSize P d μ w (P.inC k) ≤ (j : ℕ) ∧ (j : ℕ) < n1 w (P.inC k))
        = ∅ :=
      Finset.filter_eq_empty_iff.2 fun j _ h => absurd h.2 (not_lt.2 (h.1.trans' (H.le12 w (P.inC k))))
    refine (ms_input_le (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) _ _ σk
      (fun j => φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j))
      (fun j => φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j))).trans ?_
    rw [hE, Finset.sum_empty, zero_div, mul_zero, add_zero]
    have hms := Stab.ms_rowwise_le φ' hφ' (gvarsT P.mat P.tr (cX P n1) w k Ws)
      (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws)
    have hA : 2 * σk ^ 2 * Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k))) ^ 2 * Stab.ms (fun j =>
        φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j) - φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j))
        ≤ (2 * σk ^ 2 * ((w : ℝ) / n1 w (P.colC (P.mat k))) * (L : ℝ) ^ 2) * ∑ s : Fin k, Stab.ms (fun i =>
          gvarsT P.mat P.tr (cX P n1) w k Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s) := by
      rw [hsq]
      calc _ ≤ 2 * σk ^ 2 * ((w : ℝ) / n1 w (P.colC (P.mat k))) * ((L : ℝ) ^ 2 * ∑ s : Fin k, Stab.ms (fun i =>
            gvarsT P.mat P.tr (cX P n1) w k Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s)) :=
          mul_le_mul_of_nonneg_left hms (by positivity)
        _ = _ := by ring
    have hZ : (∑ j ∈ mmSet P d μ n1 (P.inC k) w, φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j) ^ 2) / w
        ≤ 2 * φ0 ^ 2 * (((mmSet P d μ n1 (P.inC k) w).card : ℝ) / w) + 2 * (L : ℝ) ^ 2 *
          ((∑ j ∈ mmSet P d μ n1 (P.inC k) w, ‖(fun t : Fin k => if P.outC t = P.inC k then
            gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)‖ ^ 2) / w) := by
      calc _ ≤ (∑ j ∈ mmSet P d μ n1 (P.inC k) w, ((2 : ℝ) * φ0 ^ 2 + 2 * (L : ℝ) ^ 2 * ‖(fun t : Fin k =>
            if P.outC t = P.inC k then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)‖ ^ 2)) / (w : ℝ) :=
          div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => sq_lip_bound (P.φ k) hL _) (Nat.cast_nonneg w)
        _ = _ := by
          rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
          ring
    have hC : σk ^ 2 * Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k))) ^ 2 *
        ((∑ j ∈ mmSet P d μ n1 (P.inC k) w, φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j) ^ 2) / w)
        ≤ (σk ^ 2 * ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))) *
          (2 * φ0 ^ 2 * (((mmSet P d μ n1 (P.inC k) w).card : ℝ) / w) + 2 * (L : ℝ) ^ 2 *
            ((∑ j ∈ mmSet P d μ n1 (P.inC k) w, ‖(fun t : Fin k => if P.outC t = P.inC k then
              gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j t else 0)‖ ^ 2) / w)) := by
      rw [hsq]
      exact mul_le_mul_of_nonneg_left hZ (by positivity)
    exact add_le_add (add_le_add hA le_rfl) hC

end Inputs

/-! ### Averages -/

section Averages

variable (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)
  {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ}

lemma RaySetup.le1w {P : CSpec} {d : Fin P.C → ℕ} {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ}
    (H : RaySetup P d μ n1 ρ) (w : ℕ) (c : Fin P.C) : n1 w c ≤ w :=
  (H.le12 w c).trans (H.le2w w c)

include hD hdD in
/-- Every G-var column of the class program is close to that of the block program, in mean square. -/
lemma gvar_close (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (K : ℕ) (s : Fin K) :
    Stab.MsToZero (fun w Ws i => gvarsT P.mat P.tr (cX P n1) w K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s) :=
  Stab.gvars_msClose (Stab.opNormBound_holds _) P.mat P.tr (fun _ _ => cX P n1) (fun _ _ => cX P (blkSize P d μ)) K
    (fun k hk hs => input_close P d hD hdD hd hφ H k
      (Stab.cols_restrict P.mat P.tr (fun _ _ => cX P n1) (fun _ _ => cX P (blkSize P d μ)) hk.le hs)) s

/-- The array of the first n rows of a class-c masked array (other classes and rows read as 0). -/
def maskA (c : Fin P.C) (n : ℕ) {w K : ℕ} (G : Fin w → Fin K → ℝ) : Fin w → Fin K → ℝ :=
  fun (i : Fin w) (t : Fin K) => if P.outC t = c ∧ (i : ℕ) < n then G i t else 0

lemma maskA_of_lt (c : Fin P.C) {n : ℕ} {w K : ℕ} (G : Fin w → Fin K → ℝ) {i : Fin w} (hi : (i : ℕ) < n) :
    maskA P c n G i = fun t : Fin K => if P.outC t = c then G i t else 0 := by
  funext t
  simp [maskA, hi]

lemma maskA_of_ge (c : Fin P.C) {n : ℕ} {w K : ℕ} (G : Fin w → Fin K → ℝ) {i : Fin w} (hi : ¬ (i : ℕ) < n) :
    maskA P c n G i = 0 := by
  funext t
  simp [maskA, hi]

/-- Degree-1 pseudo-Lipschitz functions are bounded by a multiple of 1 + ‖u‖². -/
lemma pl1_bound {K : ℕ} {f : (Fin K → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) (u : Fin K → ℝ) :
    |f u| ≤ |f 0| + |L| + 2 * |L| * ‖u‖ ^ 2 := by
  have h := hf u 0
  simp only [norm_zero, add_zero, sub_zero, pow_one] at h
  have h1 : |f u| ≤ |f 0| + |L| * ((1 + ‖u‖) * ‖u‖) := by
    have := abs_sub_abs_le_abs_sub (f u) (f 0)
    have e : L * (1 + ‖u‖) * ‖u‖ ≤ |L| * ((1 + ‖u‖) * ‖u‖) := by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity)
    linarith
  have h2 : (1 + ‖u‖) * ‖u‖ ≤ 1 + 2 * ‖u‖ ^ 2 := by nlinarith [sq_nonneg (‖u‖ - 1)]
  have := mul_le_mul_of_nonneg_left h2 (abs_nonneg L)
  linarith

lemma cvp_zero_of_abs_le {M : ℕ} {X Y : (n : ℕ) → (Idx M n → ℝ) → ℝ}
    (hY : CvP (fun n => matsLaw M n) Y 0) (hle : ∀ᶠ n in atTop, ∀ Ws, |X n Ws| ≤ Y n Ws) :
    CvP (fun n => matsLaw M n) X 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hY ε hε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hle] with n hn
  refine measure_mono fun Ws (hw : ε ≤ |X n Ws - 0|) => ?_
  show ε ≤ |Y n Ws - 0|
  rw [sub_zero] at hw ⊢
  exact hw.trans ((hn Ws).trans (le_abs_self _))

include hD hdD in
/-- **The class averages of the class program converge in probability to the block limit**, on the width-w
    square matrices. -/
lemma avg_close (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ)
    (hf : PseudoLipschitz f L 1) :
    CvP (fun n => matsLaw P.M n) (fun w Ws => cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
  set ℓ := blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f) with hℓ
  have hρ := H.ρ_pos c
  -- the three normalised sums
  set Q1 : (w : ℕ) → (Idx P.M w → ℝ) → ℝ := fun w Ws => (∑ j : Fin w, if (j : ℕ) < n1 w c then
    f (fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0) else 0) / w with hQ1
  set Q2' : (w : ℕ) → (Idx P.M w → ℝ) → ℝ := fun w Ws => (∑ j : Fin w, if (j : ℕ) < n1 w c then
    f (fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
    else 0) / w with hQ2'
  set Q2 : (w : ℕ) → (Idx P.M w → ℝ) → ℝ := fun w Ws => (∑ j : Fin w, if (j : ℕ) < blkSize P d μ w c then
    f (fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
    else 0) / w with hQ2
  have hY2 := cvp_class_sum P d hD hdD hφ H K c f L hf
  -- (a) the class program against the block program on the first n1 rows
  have ha : CvP (fun n => matsLaw P.M n) (fun w Ws => Q1 w Ws - Q2' w Ws) 0 := by
    have hcol : ∀ s : Fin K, Stab.MsToZero (fun w Ws i =>
        maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws) i s
          - maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P n1) w K Ws) i s) := by
      intro s
      refine Stab.msToZero_of_le (c := 1) (fun w Ws => ?_) (Stab.msToZero_comm.1 (gvar_close P d hD hdD hd hφ H K s))
      rw [one_mul]
      unfold Stab.ms
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg w)
      unfold maskA
      by_cases h : P.outC s = c ∧ (i : ℕ) < n1 w c
      · simp only [h, and_self, ite_true]
        exact le_rfl
      · simp only [h, ite_false, sub_self]
        rw [zero_pow two_ne_zero]
        exact sq_nonneg _
    have hb : Stab.BddInProb (fun w Ws => (∑ i : Fin w,
        ‖maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws) i‖ ^ 2) / w) := by
      have hcv := cvp_class_sum P d hD hdD hφ H K c (fun u => ‖u‖ ^ 2) 1 Stab.pseudoLipschitz_normSq
      refine bdd_of_le (Stab.bddInProb_of_tendsto _ hcv) fun w Ws => ?_
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg w)
      by_cases hi : (i : ℕ) < n1 w c
      · rw [maskA_of_lt P c _ hi]
        simp [lt_of_lt_of_le hi (H.le12 w c)]
      · rw [maskA_of_ge P c _ hi]
        split_ifs <;> simp
    have h := Stab.avg_transfer (fun w Ws => maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws))
      (fun w Ws => maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P n1) w K Ws)) hcol hb hf
    intro ε hε
    have hsumeq : ∀ (w : ℕ) (Ws : Idx P.M w → ℝ),
        (∑ i : Fin w, f (maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P n1) w K Ws) i)) / w
          - (∑ i : Fin w, f (maskA P c (n1 w c) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws) i)) / w
          = Q1 w Ws - Q2' w Ws := by
      intro w Ws
      simp only [hQ1, hQ2', ← sub_div, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hi : (i : ℕ) < n1 w c
      · rw [maskA_of_lt P c _ hi, maskA_of_lt P c _ hi]
        simp [hi]
      · rw [maskA_of_ge P c _ hi, maskA_of_ge P c _ hi]
        simp [hi]
    have := h ε hε
    simp only [hsumeq] at this
    simpa using this
  -- (d) the rows [n1, μ d) of the block program carry vanishing mass
  have hd2 : CvP (fun n => matsLaw P.M n) (fun w Ws => Q2' w Ws - Q2 w Ws) 0 := by
    have hY := (cvp_of_tendsto (M := P.M) (c := 0)
      (by simpa using (card_frac P d H c).const_mul (|f 0| + |L|))).add
      ((CvP.const (μ := fun n => matsLaw P.M n) (2 * |L|)).mul (cvp_mismatch P d hD hdD hd hφ H K c))
    refine cvp_zero_of_abs_le (hY.congr_lim (by simp)) (Eventually.of_forall fun w Ws => ?_)
    have hw0 : (0 : ℝ) ≤ w := Nat.cast_nonneg w
    have key : Q2' w Ws - Q2 w Ws = -((∑ j ∈ mmSet P d μ n1 c w, f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)) / w) := by
      simp only [hQ2', hQ2, ← sub_div, ← neg_div, ← Finset.sum_sub_distrib, Finset.sum_filter]
      congr 1
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases h1 : (j : ℕ) < n1 w c
      · have h2 : (j : ℕ) < blkSize P d μ w c := lt_of_lt_of_le h1 (H.le12 w c)
        simp [h1, h2, not_le.2 h1]
      · by_cases h2 : (j : ℕ) < blkSize P d μ w c
        · simp [h1, h2, not_lt.1 h1]
        · simp [h1, h2]
    rw [key, abs_neg, abs_div, abs_of_nonneg hw0]
    have hS := Finset.abs_sum_le_sum_abs (fun j => f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)) (mmSet P d μ n1 c w)
    have hS2 : ∑ j ∈ mmSet P d μ n1 c w, |f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)|
        ≤ ∑ j ∈ mmSet P d μ n1 c w, ((|f 0| + |L|) + 2 * |L| * ‖(fun t : Fin K => if P.outC t = c then
          gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)‖ ^ 2) :=
      Finset.sum_le_sum fun j _ => by
        have := pl1_bound hf (fun t : Fin K => if P.outC t = c then
          gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
        linarith
    refine (div_le_div_of_nonneg_right (hS.trans hS2) hw0).trans_eq ?_
    rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
    ring
  -- (e) the class program's sum
  have hQ1c : CvP (fun n => matsLaw P.M n) Q1 (ρ c * ℓ) := by
    have := (ha.add hd2).add hY2
    refine (this.congr (fun w Ws => ?_)).congr_lim (by rw [hℓ]; simp)
    show Q1 w Ws - Q2' w Ws + (Q2' w Ws - Q2 w Ws) + Q2 w Ws = Q1 w Ws
    ring
  -- (f) normalise by the class size
  have hr : Tendsto (fun w : ℕ => (w : ℝ) / n1 w c) atTop (𝓝 (ρ c)⁻¹) := by
    simpa [inv_div] using (H.r1 c).inv₀ hρ.ne'
  have hfin := (cvp_of_tendsto (M := P.M) hr).mul hQ1c
  have hpos : ∀ᶠ w : ℕ in atTop, 0 < (n1 w c : ℝ) / w := (H.r1 c).eventually (lt_mem_nhds hρ)
  refine cvp_congr_ev ?_ (hfin.congr_lim (by field_simp))
  filter_upwards [hpos] with w hw Ws
  have hn0 : n1 w c ≠ 0 := fun h => by simp [h] at hw
  have hw0 : w ≠ 0 := fun h => by simp [h] at hw
  have hn0' : (n1 w c : ℝ) ≠ 0 := by exact_mod_cast hn0
  have hw0' : (w : ℝ) ≠ 0 := by exact_mod_cast hw0
  rw [cAvg_eq_gvarsT P n1 (H.le1w w) Ws K c f]
  simp only [hQ1]
  rw [sum_fin_lt (H.le1w w c) (fun j => f (fun t : Fin K => if P.outC t = c then
    gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0))]
  field_simp
  rfl

end Averages

/-! ### From the square matrices back to the class weights -/

section Core

variable (P : CSpec)

lemma measurable_cvars (hφm : ∀ k, Measurable (P.φ k)) (n : Fin P.C → ℕ) :
    ∀ (k : ℕ) (t : Fin k) (i : ℕ), Measurable (fun W : CIdx P n → ℝ => cvars P n W k t i) := by
  intro k
  induction k with
  | zero => intro t; exact t.elim0
  | succ k ih =>
    intro t i
    refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp only [cvars, Fin.snoc_last]
      have hin : ∀ q : ℕ, Measurable (fun W : CIdx P n → ℝ => cInp P (cvars P n W k) q) := fun q => by
        unfold cInp
        refine measurable_const.mul ((hφm k).comp (measurable_pi_iff.2 fun t => ?_))
        by_cases h : P.outC t = P.inC k
        · simp only [h, ite_true]
          exact ih t q
        · simp only [h, ite_false]
          exact measurable_const
      unfold cNext
      by_cases htr : P.tr k = true
      · simp only [htr, ite_true]
        by_cases hi : i < n (P.colC (P.mat k))
        · simp only [hi, dite_true, Ops.linearT_apply]
          refine Measurable.mul_const (Finset.measurable_sum _ fun p _ => ?_) _
          exact (hin p).mul (measurable_pi_apply (show CIdx P n from ⟨P.mat k, p, ⟨i, hi⟩⟩))
        · simp only [hi, dite_false]
          exact measurable_const
      · simp only [htr, ite_false, Bool.false_eq_true]
        by_cases hi : i < n (P.rowC (P.mat k))
        · simp only [hi, dite_true, Ops.linear_apply]
          refine Measurable.mul_const (Finset.measurable_sum _ fun q _ => ?_) _
          exact (measurable_pi_apply (show CIdx P n from ⟨P.mat k, ⟨i, hi⟩, q⟩)).mul (hin q)
        · simp only [hi, dite_false]
          exact measurable_const
    · simp only [cvars, Fin.snoc_castSucc]
      exact ih t' i

lemma measurable_cAvg (hφm : ∀ k, Measurable (P.φ k)) (n : Fin P.C → ℕ) (K : ℕ) (c : Fin P.C)
    {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) : Measurable (fun W : CIdx P n → ℝ => cAvg P n W K c f) := by
  unfold cAvg
  refine (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_iff.2 fun t => ?_)).div_const _
  by_cases h : P.outC t = c
  · simp only [h, ite_true]
    exact measurable_cvars P hφm n K t i
  · simp only [h, ite_false]
    exact measurable_const

variable {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)
  {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ}

include hD hdD in
/-- **The transfer along the widths w, for the class sizes n1 ≤ μ d**: the class average converges in probability
    to the block limit, in the class law. -/
theorem ray_core (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RaySetup P d μ n1 ρ) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun w => cLaw P (n1 w) {W | ε ≤ |cAvg P (n1 w) W K c f
        - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|}) atTop (𝓝 0) := by
  have hφm : ∀ k, Measurable (P.φ k) := fun k => by
    obtain ⟨L, hL⟩ := hφ k
    exact hL.continuous.measurable
  refine (avg_close P d hD hdD hd hφ H K c f L hf ε hε).congr fun w => ?_
  have hmeas : Measurable (cRestrict P (n1 w) (H.le1w w)) := measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hset : MeasurableSet {W : CIdx P (n1 w) → ℝ | ε ≤ |cAvg P (n1 w) W K c f
      - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp
      ((measurable_cAvg P hφm (n1 w) K c hf.continuous).sub measurable_const))
  rw [← cLaw_restrict P (n1 w) (H.le1w w), Measure.map_apply hmeas hset]
  rfl

end Core

/-! ### Reduction to strictly increasing widths -/

section Reduce

/-- The probability that the class-c average of the class program of sizes nn is ε away from ℓ. -/
def ClsDev (P : CSpec) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (ℓ ε : ℝ) (nn : Fin P.C → ℕ) : ENNReal :=
  cLaw P nn {W | ε ≤ |cAvg P nn W K c f - ℓ|}

open Classical in
/-- A sequence indexed by the strictly increasing widths W l, extended arbitrarily elsewhere, has the same limit. -/
lemma tendsto_extend {α : Type*} {F : Filter α} {W : ℕ → ℕ} (hW : StrictMono W) {a : ℕ → α} {b : ℕ → α}
    (ha : Tendsto a atTop F) (hb : Tendsto b atTop F) :
    Tendsto (fun w => if h : ∃ l, W l = w then b h.choose else a w) atTop F := by
  classical
  intro s hs
  obtain ⟨N1, hN1⟩ := Filter.eventually_atTop.1 (ha hs)
  obtain ⟨L1, hL1⟩ := Filter.eventually_atTop.1 (hb hs)
  refine Filter.eventually_atTop.2 ⟨max N1 (W L1), fun w hw => ?_⟩
  show (if h : ∃ l, W l = w then b h.choose else a w) ∈ s
  by_cases h : ∃ l, W l = w
  · simp only [h, dite_true]
    refine hL1 _ ?_
    have hle : W L1 ≤ W h.choose := by
      rw [h.choose_spec]
      exact (le_max_right _ _).trans hw
    exact hW.le_iff_le.1 hle
  · simp only [h, dite_false]
    exact hN1 w ((le_max_left _ _).trans hw)

lemma tendsto_floor_div {Dm : ℕ} (hDm : 0 < Dm) :
    Tendsto (fun w : ℕ => ((w / Dm : ℕ) : ℝ) / w) atTop (𝓝 (1 / (Dm : ℝ))) := by
  have hD : (0 : ℝ) < Dm := by exact_mod_cast hDm
  have hup : ∀ w : ℕ, ((w / Dm : ℕ) : ℝ) / w ≤ 1 / (Dm : ℝ) := fun w => by
    rcases Nat.eq_zero_or_pos w with rfl | hw
    · simp
    · rw [div_le_div_iff₀ (by exact_mod_cast hw) hD, one_mul]
      have := Nat.div_mul_le_self w Dm
      have h2 : ((w / Dm : ℕ) : ℝ) * Dm ≤ w := by exact_mod_cast this
      exact h2
  have hlow : ∀ w : ℕ, 0 < w → 1 / (Dm : ℝ) - 1 / w ≤ ((w / Dm : ℕ) : ℝ) / w := fun w hw => by
    have hw' : (0 : ℝ) < w := by exact_mod_cast hw
    have h1 := Nat.lt_div_mul_add (a := w) hDm
    have h2 : (w : ℝ) < ((w / Dm : ℕ) : ℝ) * Dm + Dm := by exact_mod_cast h1
    rw [div_sub_div _ _ hD.ne' hw'.ne', div_le_div_iff₀ (mul_pos hD hw') hw']
    nlinarith
  have hlim : Tendsto (fun w : ℕ => 1 / (Dm : ℝ) - 1 / w) atTop (𝓝 (1 / (Dm : ℝ))) := by
    simpa using (tendsto_const_nhds (x := 1 / (Dm : ℝ))).sub tendsto_one_div_atTop_nhds_zero_nat
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' hlim tendsto_const_nhds
    ((Filter.eventually_gt_atTop 0).mono hlow) (Eventually.of_forall hup)

lemma exists_strictMono_comp {a : ℕ → ℕ} (ha : Tendsto a atTop atTop) :
    ∃ g : ℕ → ℕ, StrictMono g ∧ StrictMono (fun j => a (g j)) := by
  have hex : ∀ j : ℕ, ∃ i, j < i ∧ a j < a i := fun j => by
    obtain ⟨i, hi⟩ := Filter.eventually_atTop.1 ((Filter.tendsto_atTop.1 ha (a j + 1)).and (Filter.eventually_gt_atTop j))
    exact ⟨i, (hi i le_rfl).2, (hi i le_rfl).1⟩
  choose h hh using hex
  refine ⟨fun n => h^[n] 0, strictMono_nat_of_lt_succ fun n => ?_, strictMono_nat_of_lt_succ fun n => ?_⟩
  · rw [Function.iterate_succ_apply']
    exact (hh _).1
  · simp only [Function.iterate_succ_apply']
    exact (hh _).2

section Seq

variable (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

open Classical in
include hD hdD in
/-- **The transfer along strictly increasing widths**: class sizes nn l ≤ ml l d inside the block program of sizes
    ml l d, inside the width Wl l, all of relative size d_c / Dm. -/
theorem ray_core_seq (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    {Dm : ℕ} (hDm : ∀ c, d c ≤ Dm) {Wl ml : ℕ → ℕ} (hW : StrictMono Wl) {nn : ℕ → Fin P.C → ℕ}
    (h12 : ∀ l c, nn l c ≤ ml l * d c) (h2w : ∀ l c, ml l * d c ≤ Wl l)
    (hr1 : ∀ c, Tendsto (fun l => (nn l c : ℝ) / Wl l) atTop (𝓝 ((d c : ℝ) / Dm)))
    (hr2 : ∀ c, Tendsto (fun l => ((ml l * d c : ℕ) : ℝ) / Wl l) atTop (𝓝 ((d c : ℝ) / Dm)))
    (hml : Tendsto ml atTop atTop) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ)
    (hf : PseudoLipschitz f L 1) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun l => ClsDev P K c f (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) ε (nn l))
      atTop (𝓝 0) := by
  have hDm0 : 0 < Dm := lt_of_lt_of_le (hd c) (hDm c)
  set μ : ℕ → ℕ := fun w => if h : ∃ l, Wl l = w then ml h.choose else w / Dm with hμ
  set n1 : ℕ → Fin P.C → ℕ := fun w => if h : ∃ l, Wl l = w then nn h.choose else fun c => (w / Dm) * d c
    with hn1
  have hin : ∀ l, μ (Wl l) = ml l ∧ n1 (Wl l) = nn l := by
    intro l
    have h : ∃ l', Wl l' = Wl l := ⟨l, rfl⟩
    have e : h.choose = l := hW.injective h.choose_spec
    simp only [hμ, hn1, h, dite_true, e, and_self]
  have hout : ∀ w, (¬ ∃ l, Wl l = w) → μ w = w / Dm ∧ n1 w = fun c => (w / Dm) * d c := by
    intro w h
    simp only [hμ, hn1, h, dite_false, and_self]
  have hcase : ∀ w, (∃ l, Wl l = w) → ∃ l, Wl l = w ∧ μ w = ml l ∧ n1 w = nn l := by
    intro w ⟨l, hl⟩
    subst hl
    exact ⟨l, rfl, hin l⟩
  have hDd : ∀ w c, (w / Dm) * d c ≤ w := fun w c =>
    (Nat.mul_le_mul_left _ (hDm c)).trans (Nat.div_mul_le_self w Dm |>.trans' (by rw [mul_comm]))
  have hfl : ∀ c, Tendsto (fun w : ℕ => (((w / Dm) * d c : ℕ) : ℝ) / w) atTop (𝓝 ((d c : ℝ) / Dm)) := by
    intro c
    have := (tendsto_floor_div hDm0).mul_const (d c : ℝ)
    have e : (1 / (Dm : ℝ)) * d c = d c / Dm := by ring
    rw [e] at this
    refine this.congr fun w => ?_
    push_cast
    ring
  have hset : RaySetup P d μ n1 (fun c => (d c : ℝ) / Dm) := by
    refine ⟨fun w c => ?_, fun w c => ?_, fun c => ?_, fun c => ?_, fun c => ?_, ?_⟩
    · by_cases h : ∃ l, Wl l = w
      · obtain ⟨l, hl, e1, e2⟩ := hcase w h
        rw [e1, e2]
        exact h12 l c
      · rw [(hout w h).2, (hout w h).1]
    · by_cases h : ∃ l, Wl l = w
      · obtain ⟨l, hl, e1, e2⟩ := hcase w h
        rw [e1, ← hl]
        exact h2w l c
      · rw [(hout w h).1]
        exact hDd w c
    · exact div_pos (by exact_mod_cast hd c) (by exact_mod_cast hDm0)
    · have hext := tendsto_extend hW (F := 𝓝 ((d c : ℝ) / Dm)) (a := fun w : ℕ => (((w / Dm) * d c : ℕ) : ℝ) / w)
        (b := fun l => (nn l c : ℝ) / Wl l) (hfl c) (hr1 c)
      refine hext.congr fun w => ?_
      by_cases h : ∃ l, Wl l = w
      · obtain ⟨l, hl, e1, e2⟩ := hcase w h
        simp only [h, dite_true]
        have hc : h.choose = l := hW.injective (h.choose_spec.trans hl.symm)
        rw [hc, e2, ← hl]
      · simp only [h, dite_false]
        rw [(hout w h).2]
    · have hext := tendsto_extend hW (F := 𝓝 ((d c : ℝ) / Dm)) (a := fun w : ℕ => (((w / Dm) * d c : ℕ) : ℝ) / w)
        (b := fun l => ((ml l * d c : ℕ) : ℝ) / Wl l) (hfl c) (hr2 c)
      refine hext.congr fun w => ?_
      by_cases h : ∃ l, Wl l = w
      · obtain ⟨l, hl, e1, e2⟩ := hcase w h
        simp only [h, dite_true]
        have hc : h.choose = l := hW.injective (h.choose_spec.trans hl.symm)
        rw [hc, e1, ← hl]
      · simp only [h, dite_false]
        rw [(hout w h).1]
    · have hext := tendsto_extend hW (F := atTop) (a := fun w : ℕ => w / Dm) (b := ml)
        (Nat.tendsto_div_const_atTop hDm0.ne') hml
      refine hext.congr fun w => ?_
      by_cases h : ∃ l, Wl l = w
      · obtain ⟨l, hl, e1, e2⟩ := hcase w h
        simp only [h, dite_true]
        have hc : h.choose = l := hW.injective (h.choose_spec.trans hl.symm)
        rw [hc, e1]
      · simp only [h, dite_false]
        rw [(hout w h).1]
  have hcore := ray_core P d hD hdD hd hφ hset K c f L hf ε hε
  have hcomp := hcore.comp hW.tendsto_atTop
  refine hcomp.congr fun l => ?_
  show ClsDev P K c f _ ε (n1 (Wl l)) = ClsDev P K c f _ ε (nn l)
  rw [(hin l).2]

end Seq

end Reduce

/-! ### The block count: the smallest m' with d_c m' ≥ n_c for every class -/

section BlockCount

/-- If n_c / m → d_c and m' is a block count with n_c ≤ m' d_c for all c and m' d_c ≤ n_c + d_c for some c,
    then m' / m → 1. -/
lemma ratio_mp {C : ℕ} (d : Fin C → ℕ) (hd : ∀ c, 0 < d c) (n : ℕ → Fin C → ℕ) (m mp : ℕ → ℕ)
    (hm : Tendsto m atTop atTop) (hr : ∀ c, Tendsto (fun N => (n N c : ℝ) / m N) atTop (𝓝 (d c)))
    (hlow : ∀ N c, (n N c : ℝ) ≤ mp N * d c) (hup : ∀ N, ∃ c, (mp N : ℝ) * d c ≤ n N c + d c) :
    Tendsto (fun N => (mp N : ℝ) / m N) atTop (𝓝 1) := by
  set ε : ℕ → ℝ := fun N => ∑ c, |(n N c : ℝ) / m N - d c| with hε
  have hε0 : Tendsto ε atTop (𝓝 0) := by
    have := tendsto_finsetSum (Finset.univ : Finset (Fin C)) fun c _ => ((hr c).sub_const (d c : ℝ)).abs
    simpa using this
  have hm1 : Tendsto (fun N => 1 / (m N : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop.comp hm)
  have hlo : Tendsto (fun N => 1 - ε N) atTop (𝓝 1) := by simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub hε0
  have hhi : Tendsto (fun N => 1 + ε N + 1 / (m N : ℝ)) atTop (𝓝 1) := by
    simpa using ((tendsto_const_nhds (x := (1 : ℝ))).add hε0).add hm1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlo hhi ?_ ?_
  · filter_upwards [hm.eventually_gt_atTop 0] with N hN
    obtain ⟨c0, -⟩ := hup N
    have hmN : (0 : ℝ) < m N := by exact_mod_cast hN
    have hdc : (1 : ℝ) ≤ d c0 := by exact_mod_cast hd c0
    have h1 : |(n N c0 : ℝ) / m N - d c0| ≤ ε N :=
      Finset.single_le_sum (f := fun c => |(n N c : ℝ) / m N - d c|) (fun c _ => abs_nonneg _) (Finset.mem_univ c0)
    have h2 := (abs_le.1 h1).1
    have h3 : (m N : ℝ) * (d c0 - ε N) ≤ n N c0 := by
      have := (le_div_iff₀ hmN).1 (by linarith : (d c0 : ℝ) - ε N ≤ n N c0 / m N)
      linarith
    have hε1 : 0 ≤ ε N := Finset.sum_nonneg fun c _ => abs_nonneg _
    have h4 := hlow N c0
    have hdpos : (0 : ℝ) < d c0 := by linarith
    have h5 : (d c0 : ℝ) * ((1 - ε N) * m N) ≤ d c0 * mp N := by
      nlinarith [mul_nonneg (sub_nonneg.2 hdc) (mul_nonneg hmN.le hε1)]
    rw [le_div_iff₀ hmN]
    exact le_of_mul_le_mul_left h5 hdpos
  · filter_upwards [hm.eventually_gt_atTop 0] with N hN
    obtain ⟨c0, hc0⟩ := hup N
    have hmN : (0 : ℝ) < m N := by exact_mod_cast hN
    have hdc : (1 : ℝ) ≤ d c0 := by exact_mod_cast hd c0
    have h1 : |(n N c0 : ℝ) / m N - d c0| ≤ ε N :=
      Finset.single_le_sum (f := fun c => |(n N c : ℝ) / m N - d c|) (fun c _ => abs_nonneg _) (Finset.mem_univ c0)
    have h2 := (abs_le.1 h1).2
    have h3 : (n N c0 : ℝ) ≤ m N * (d c0 + ε N) := by
      have := (div_le_iff₀ hmN).1 (by linarith : (n N c0 : ℝ) / m N ≤ d c0 + ε N)
      linarith
    have hε1 : 0 ≤ ε N := Finset.sum_nonneg fun c _ => abs_nonneg _
    have hdpos : (0 : ℝ) < d c0 := by linarith
    have h5 : (d c0 : ℝ) * mp N ≤ d c0 * (m N * (1 + ε N) + 1) := by
      nlinarith [mul_nonneg (sub_nonneg.2 hdc) (mul_nonneg hmN.le hε1)]
    have h6 := le_of_mul_le_mul_left h5 hdpos
    rw [div_le_iff₀ hmN, add_mul, add_mul, one_div, inv_mul_cancel₀ hmN.ne']
    linarith

variable (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

include hD hdD in
/-- **Transfer to inexact class sizes.** A dimension-class program with Lipschitz nonlinearities at class sizes
    n_c(N) = d_c m(N) + o(m(N)): the class-c average of any pseudo-Lipschitz (degree 1) test function converges in
    probability to the limit of the block program of exact sizes d_c m (`toBlock`, `classTest`). -/
theorem class_ray_transfer (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (n : ℕ → Fin P.C → ℕ) (m : ℕ → ℕ) (hm : Tendsto m atTop atTop)
    (hn : ∀ c, Tendsto (fun N => ((n N c : ℝ) - d c * m N) / m N) atTop (𝓝 0))
    (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => cLaw P (n N)
      {W | ε ≤ |cAvg P (n N) W K c f - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|})
      atTop (𝓝 0) := by
  classical
  set Dm : ℕ := Finset.univ.sup d with hDmdef
  have hDm : ∀ c, d c ≤ Dm := fun c => Finset.le_sup (Finset.mem_univ c)
  have hDm0 : 0 < Dm := lt_of_lt_of_le (hd c) (hDm c)
  set q : ℕ → Fin P.C → ℕ := fun N c => (n N c + d c - 1) / d c with hq
  set mp : ℕ → ℕ := fun N => Finset.univ.sup (q N) with hmp
  have hq1 : ∀ N c, n N c ≤ q N c * d c := fun N c => by
    have h1 := Nat.div_add_mod (n N c + d c - 1) (d c)
    have h2 := Nat.mod_lt (n N c + d c - 1) (hd c)
    show n N c ≤ (n N c + d c - 1) / d c * d c
    have : d c * ((n N c + d c - 1) / d c) = (n N c + d c - 1) / d c * d c := mul_comm _ _
    omega
  have hq2 : ∀ N c, q N c * d c ≤ n N c + d c := fun N c => by
    have := Nat.div_mul_le_self (n N c + d c - 1) (d c)
    show (n N c + d c - 1) / d c * d c ≤ n N c + d c
    omega
  have h12 : ∀ N c, n N c ≤ mp N * d c := fun N c =>
    (hq1 N c).trans (Nat.mul_le_mul_right _ (Finset.le_sup (f := q N) (Finset.mem_univ c)))
  have hup : ∀ N, ∃ c, (mp N : ℝ) * d c ≤ n N c + d c := fun N => by
    obtain ⟨c', -, hc'⟩ := Finset.exists_mem_eq_sup (Finset.univ : Finset (Fin P.C)) ⟨c, Finset.mem_univ c⟩ (q N)
    refine ⟨c', ?_⟩
    have : mp N * d c' ≤ n N c' + d c' := by
      show Finset.univ.sup (q N) * d c' ≤ _
      rw [hc']
      exact hq2 N c'
    exact_mod_cast this
  have hmne : ∀ᶠ N in atTop, m N ≠ 0 := (hm.eventually_gt_atTop 0).mono fun N h => h.ne'
  have hr : ∀ c, Tendsto (fun N => (n N c : ℝ) / m N) atTop (𝓝 (d c)) := fun c => by
    have := (hn c).add_const (d c : ℝ)
    rw [zero_add] at this
    refine this.congr' ?_
    filter_upwards [hmne] with N hN
    have : (m N : ℝ) ≠ 0 := by exact_mod_cast hN
    field_simp
    ring
  have hratio := ratio_mp d hd n m mp hm hr (fun N c => by exact_mod_cast h12 N c) hup
  have hmp : Tendsto mp atTop atTop := by
    refine tendsto_atTop.2 fun B => ?_
    filter_upwards [hratio.eventually (lt_mem_nhds (by norm_num : (1 / 2 : ℝ) < 1)),
      hm.eventually_ge_atTop (2 * B), hm.eventually_gt_atTop 0] with N h1 h2 h3
    have hmN : (0 : ℝ) < m N := by exact_mod_cast h3
    have h4 : (1 / 2 : ℝ) * m N ≤ mp N := by
      have := (lt_div_iff₀ hmN).1 h1
      linarith
    have h5 : (2 * B : ℝ) ≤ m N := by exact_mod_cast h2
    have : (B : ℝ) ≤ mp N := by linarith
    exact_mod_cast this
  have hmpne : ∀ᶠ N in atTop, mp N ≠ 0 := (hmp.eventually_gt_atTop 0).mono fun N h => h.ne'
  have hr1 : ∀ c, Tendsto (fun N => (n N c : ℝ) / ((Dm * mp N : ℕ) : ℝ)) atTop (𝓝 ((d c : ℝ) / Dm)) := fun c => by
    have := (hr c).div (tendsto_const_nhds.mul hratio : Tendsto (fun N => (Dm : ℝ) * ((mp N : ℝ) / m N)) atTop _)
      (by simpa using (by exact_mod_cast hDm0.ne' : (Dm : ℝ) ≠ 0))
    rw [mul_one] at this
    refine this.congr' ?_
    filter_upwards [hmne, hmpne] with N h1 h2
    have h1' : (m N : ℝ) ≠ 0 := by exact_mod_cast h1
    have h2' : (mp N : ℝ) ≠ 0 := by exact_mod_cast h2
    have h3 : (Dm : ℝ) ≠ 0 := by exact_mod_cast hDm0.ne'
    simp only [Pi.div_apply]
    push_cast
    field_simp
  have hr2 : ∀ c, Tendsto (fun N => ((mp N * d c : ℕ) : ℝ) / ((Dm * mp N : ℕ) : ℝ)) atTop
      (𝓝 ((d c : ℝ) / Dm)) := fun c => by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [hmpne] with N h2
    have h2' : (mp N : ℝ) ≠ 0 := by exact_mod_cast h2
    have h3 : (Dm : ℝ) ≠ 0 := by exact_mod_cast hDm0.ne'
    push_cast
    field_simp
  refine tendsto_of_subseq_tendsto fun ns hns => ?_
  obtain ⟨g, hg, hga⟩ := exists_strictMono_comp (a := fun j => Dm * mp (ns j))
    (tendsto_atTop_mono (fun j => Nat.le_mul_of_pos_left _ hDm0) (hmp.comp hns))
  refine ⟨g, ?_⟩
  exact ray_core_seq P d hD hdD hd hφ hDm (Wl := fun l => Dm * mp (ns (g l))) (ml := fun l => mp (ns (g l)))
    hga (nn := fun l => n (ns (g l))) (fun l c => h12 _ c)
    (fun l c => (Nat.mul_le_mul_left _ (hDm c)).trans_eq (mul_comm _ _))
    (fun c => (hr1 c).comp ((hns.comp hg.tendsto_atTop))) (fun c => (hr2 c).comp (hns.comp hg.tendsto_atTop))
    (hmp.comp (hns.comp hg.tendsto_atTop)) K c f L hf ε hε

end BlockCount

end TensorEngine.Blocks
