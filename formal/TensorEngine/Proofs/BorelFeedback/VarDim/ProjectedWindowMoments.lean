import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveRegression
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open Set Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention}
  {D : WindowFamily C L} {q : StagePolicy L}

/-- Standardize the fresh projected innovation without dividing by the actual
    innovation scale, which may itself be zero. -/
def standardizedWindowNoise (z : D.Index) (E : Fin (Width (D.profile z)) → Row (k+1)) :
    Row (Width (D.profile z)) :=
  projStd (projU (familyInput (P := P) (v := v) D z (initCol E))
    (P.keep p k (oppClass P.mat P.tr k))) *ᵥ fun i => E i (Fin.last k)

/-- The cropped projected Gaussian moment cutoff is uniform over all admissible
    retained frames, including frames whose empirical residual is exactly zero. -/
lemma family_projected_power_cutoff (hD : Rate.RateClosed D.rate) (hClose : WindowOrderClosure D)
    (hB : P.jointBorel K) (hk : k < K) (T : FamilyFrameWindow D P v p q k (1/2))
    (c : C) (m : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ familyResRate D (fun z => initCol ⁻¹' T.event z ∩
      {E | H ≤ winAvg ((D.profile z).1 c) (fun i =>
        |standardizedWindowNoise (D := D) (P := P) (p := p) (v := v) z E i|^m)}) := by
  let φ (x : ℝ) := |x|^m
  let μ := ∫ x : ℝ, φ x ∂gaussianReal 0 1
  have hφ : Measurable φ := (measurable_id.abs).pow_const _
  have hφ₀ x : 0 ≤ φ x := pow_nonneg (abs_nonneg _) _
  have hμ : 0 ≤ μ := integral_nonneg (fun x => hφ₀ x)
  refine ⟨μ+1,by linarith,?_⟩
  apply hClose
  intro s
  let J := P.keep p k (oppClass P.mat P.tr k)
  let A := ∫ x : ℝ, |φ x|^(4*s+4) ∂gaussianReal 0 1
  refine ⟨fun _ => 0,hD.zero,ENNReal.ofReal (concG s A 1),ENNReal.ofReal_ne_top,?_⟩
  intro z
  let n := D.profile z
  let N := Width n
  let r := n.1 c
  let A₀ (G : Fin N → Row k) := projU (familyInput (P := P) (v := v) D z G) J
  let q (E : Fin N → Row (k+1)) := fun i => E i (Fin.last k)
  let B := initCol ⁻¹' T.event z ∩ {E : Fin N → Row (k+1) |
    μ+1 ≤ winAvg r (fun i => φ ((projStd (A₀ (initCol E)) *ᵥ q E) i))}
  change Limits.weightLaw N (k+1) B ≤ 0 + ENNReal.ofReal (concG s A 1)/(minDim n.1 : ℝ≥0∞)^s
  rw [zero_add]
  have hπ (j : ℕ) : Measurable (fun G : Fin N → Row k => familyInput (P := P) (v := v) D z G j) :=
    (measurable_pi_apply j).comp (measurable_family_input hB hk z)
  have hQ (i : Fin N) : Measurable (fun E : Fin N → Row (k+1) => q E i) :=
    (measurable_pi_apply (Fin.last k)).comp (measurable_pi_apply i)
  have hG := measurable_initCol N k
  have hA (i j : Fin N) : Measurable (fun E : Fin N → Row (k+1) => projStd (A₀ (initCol E)) i j) :=
    (measEntries_projStd hπ J i j).comp hG
  have hBm : MeasurableSet B := (hG (T.measurable z)).inter (measurableSet_le measurable_const
    (measurable_winAvg r fun i => hφ.comp
      (Finset.measurable_sum Finset.univ fun j _ => (hA i j).mul (hQ j))))
  rw [weightLaw_eq_snocCol,Measure.map_apply (measurable_snocCol N k) hBm,
    Measure.prod_apply ((measurable_snocCol N k) hBm)]
  have hBound (G : Fin N → Row k) :
      stdPi N (Prod.mk G ⁻¹' (snocCol ⁻¹' B)) ≤
        ENNReal.ofReal (concG s A 1)/(minDim n.1 : ℝ≥0∞)^s := by
    by_cases hG' : G ∈ T.event z
    · have hr : r ≤ N := le_outerWidth n.1 c
      let Q := A₀ G
      have hD' : IsUnit (gramOn (familyInput (P := P) (v := v) D z G) J).det := (T.frame z G hG').oppUnit
      have hM : winAvg r (fun _ : Fin N => A) ≤ A := by
        rw [winAvg_const (n.2 c) hr]
      have hlp : MemLp φ (4*s+4 : ℕ) (gaussianReal 0 1) := by
        apply memLp_of_le hφ (C := 1) (p := m)
        intro x
        dsimp [φ]
        rw [abs_of_nonneg (pow_nonneg (abs_nonneg _) _),one_mul]
        exact pow_le_pow_left₀ (abs_nonneg _) (by linarith) _
      have hTail := stdPi_projected_le (P := Q) (projU_transpose _ _)
        (projU_mul_self _ _ hD') (T.leverage z G hG') s (g := fun _ => φ)
        (fun _ => hφ) (fun _ => hlp) one_pos hr hM
      have hsub : Prod.mk G ⁻¹' (snocCol ⁻¹' B) ⊆
          {e : Row N | 1 ≤ |winAvg r (fun i => φ ((projStd Q *ᵥ e) i)-μ)|} := by
        intro e he
        change snocCol (G,e) ∈ B at he
        have h := he.2
        change μ+1 ≤ winAvg r (fun i => φ ((projStd (A₀ (initCol (snocCol (G,e)))) *ᵥ q (snocCol (G,e))) i)) at h
        rw [initCol_snocCol,show q (snocCol (G,e)) = e from funext fun i => by simp [q,snocCol]] at h
        change 1 ≤ |winAvg r (fun i => φ ((projStd Q *ᵥ e) i)-μ)|
        rw [winAvg_sub,winAvg_const (n.2 c) hr]
        exact (by dsimp only [Q]; linarith : (1 : ℝ) ≤ winAvg r (fun i => φ ((projStd Q *ᵥ e) i))-μ).trans
          (le_abs_self _)
      refine ((measure_mono hsub).trans hTail).trans ?_
      rw [Rate.ofReal_div_pow _ (n.2 c).ne' _]
      exact ENNReal.div_le_div_left (pow_le_pow_left' (by exact_mod_cast minDim_le n.1 c) _) _
    · have he : Prod.mk G ⁻¹' (snocCol ⁻¹' B) = ∅ := by
        apply Set.eq_empty_of_forall_notMem
        intro e he
        exact hG' (by simpa only [initCol_snocCol] using (show initCol (snocCol (G,e)) ∈ T.event z from he.1))
      rw [he,measure_empty]
      exact bot_le
  exact (lintegral_mono hBound).trans_eq (by rw [lintegral_const,measure_univ,mul_one])

end TensorEngine.BorelFeedback.VarDim
