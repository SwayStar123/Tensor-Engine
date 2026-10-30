/- Transfer from exact class sizes d_c m to class sizes n_c = d_c m + o(m) (`class_ray_transfer'`). -/
import TensorEngine.Proofs.Blocks.RectZdot.RayExact
import TensorEngine.Proofs.Programs.Stability.Program
import TensorEngine.Proofs.Programs.Stability.Inputs
import TensorEngine.Proofs.Programs.Stability.Transfer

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

/-- Pointwise bound of the input difference of two masked, rescaled rows (class sizes p1 ≤ p2). -/
lemma input_pt {p1 p2 : ℕ} (hp : p1 ≤ p2) (a1 a2 σ u1 u2 : ℝ) (j : ℕ) :
    ((if j < p1 then a1 * (σ * u1) else 0) - (if j < p2 then a2 * (σ * u2) else 0)) ^ 2
      ≤ 4 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 + 4 * σ ^ 2 * (a1 - a2) ^ 2 * (if j < p2 then u2 ^ 2 else 0)
        + 2 * σ ^ 2 * a2 ^ 2 * (if p1 ≤ j ∧ j < p2 then u2 ^ 2 else 0) := by
  have h1 : 0 ≤ 4 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 := by positivity
  have h2 : 0 ≤ 4 * σ ^ 2 * (a1 - a2) ^ 2 * u2 ^ 2 := by positivity
  by_cases hj1 : j < p1
  · have hj2 : j < p2 := lt_of_lt_of_le hj1 hp
    have h3 : ¬ (p1 ≤ j ∧ j < p2) := fun h => absurd h.1 (not_le.2 hj1)
    simp only [hj1, hj2, h3, if_true, if_false, mul_zero, add_zero]
    set x := σ * a1 * (u1 - u2)
    set y := σ * (a1 - a2) * u2
    have e : a1 * (σ * u1) - a2 * (σ * u2) = x + y := by simp only [x, y]; ring
    have e1 : 4 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 = 4 * x ^ 2 := by simp only [x]; ring
    have e2 : 4 * σ ^ 2 * (a1 - a2) ^ 2 * u2 ^ 2 = 4 * y ^ 2 := by simp only [y]; ring
    rw [e, e1, e2]
    nlinarith [sq_nonneg (x - y)]
  · by_cases hj2 : j < p2
    · have h3 : p1 ≤ j ∧ j < p2 := ⟨not_lt.1 hj1, hj2⟩
      simp only [hj1, hj2, h3, if_true, if_false, and_self, sub_eq_zero, zero_sub, neg_sq, mul_pow]
      have : 0 ≤ σ ^ 2 * a2 ^ 2 * u2 ^ 2 := by positivity
      linarith [mul_pow a2 (σ * u2) 2, mul_pow σ u2 2]
    · simp only [hj1, hj2, if_false, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero,
        add_zero, and_false]
      positivity

lemma ms_input_le {w : ℕ} {p1 p2 : ℕ} (hp : p1 ≤ p2) (a1 a2 σ : ℝ) (u1 u2 : Fin w → ℝ) :
    Stab.ms (fun j : Fin w => (if (j : ℕ) < p1 then a1 * (σ * u1 j) else 0)
        - (if (j : ℕ) < p2 then a2 * (σ * u2 j) else 0))
      ≤ 4 * σ ^ 2 * a1 ^ 2 * Stab.ms (fun j => u1 j - u2 j)
        + 4 * σ ^ 2 * (a1 - a2) ^ 2 * ((∑ j : Fin w, if (j : ℕ) < p2 then u2 j ^ 2 else 0) / w)
        + 2 * σ ^ 2 * a2 ^ 2 * ((∑ j ∈ Finset.univ.filter (fun j : Fin w => p1 ≤ (j : ℕ) ∧ (j : ℕ) < p2), u2 j ^ 2) / w) := by
  unfold Stab.ms
  rw [← Finset.sum_filter, ← mul_div_assoc, ← mul_div_assoc, ← mul_div_assoc, ← add_div, ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg w)
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have := input_pt hp a1 a2 σ (u1 j) (u2 j) j
  have e : (∑ j ∈ Finset.univ.filter (fun j : Fin w => p1 ≤ (j : ℕ) ∧ (j : ℕ) < p2), u2 j ^ 2) =
      ∑ j : Fin w, if p1 ≤ (j : ℕ) ∧ (j : ℕ) < p2 then u2 j ^ 2 else 0 := Finset.sum_filter _ _
  sorry

end Det

end TensorEngine.Blocks
