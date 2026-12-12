/- One block step for programs (task 41): under the master statement for the first K0 instructions (iid law μ), the
   master statement holds for the first K0 + B instructions and C³ compactly supported tests ψ, with the limit
   `stepLim` (the Gaussian average over the last block, with covariance the limit Gram matrix of its inputs). The
   rows of the last block are `Fin.append (prefix) (rowS X (a i))` (`gvarsR_block`), so `block_step` applies over the
   rest-of-matrices sample space, with the three hypotheses of that lemma supplied by the induction hypothesis. -/
import TensorEngine.Proofs.Programs.General.X.RowWise
import TensorEngine.Proofs.Programs.Univ.Layered.Append
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Inputs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {μ : Measure ℝ} {K0 B : ℕ}
  {m : Fin M}

variable (mat σ φ μ) in
/-- The master statement for the first K0 instructions under iid entries μ. -/
def PrefixCvP (K0 : ℕ) : Prop :=
  ∀ {ψ0 : (Fin K0 → ℝ) → ℝ} {L : ℝ} {p : ℕ}, PseudoLipschitz ψ0 L p →
    CvP (iidLaw μ M) (fun n Ws => (∑ i, ψ0 (gvarsR mat σ φ n K0 Ws i)) / n)
      (∫ ξ, ψ0 (mv (limStage mat σ φ K0) ξ) ∂stdPi K0)

variable (mat σ φ) in
/-- The limit Gram matrix of the inputs of the last block. -/
def gramLim (K0 B : ℕ) (a d : Fin B) : ℝ :=
  ∫ ξ, inpFn σ φ K0 a (mv (limStage mat σ φ K0) ξ) * inpFn σ φ K0 d (mv (limStage mat σ φ K0) ξ) ∂stdPi K0

variable (mat σ φ) in
/-- The limit of the block step: the prefix limit Gaussian, then the last block Gaussian with the array Xs. -/
def stepLim (K0 : ℕ) {B n' : ℕ} (Xs : Fin n' → Fin B → ℝ) (ψ : (Fin (K0 + B) → ℝ) → ℝ) : ℝ :=
  ∫ ξ, ∫ g, ψ (Fin.append (mv (limStage mat σ φ K0) ξ) (rowS Xs g)) ∂stdPi n' ∂stdPi K0

/-- A C³ function with compact support is bounded with bounded derivatives of order 1, 2, 3. -/
lemma exists_deriv_bounds {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    ∃ C0 C1 C2 C3 : ℝ, (∀ x, |ψ x| ≤ C0) ∧ (∀ x, ‖fderiv ℝ ψ x‖ ≤ C1) ∧
      (∀ x, ‖iteratedFDeriv ℝ 2 ψ x‖ ≤ C2) ∧ (∀ x, ‖iteratedFDeriv ℝ 3 ψ x‖ ≤ C3) := by
  obtain ⟨C0, h0⟩ := hψ.continuous.bounded_above_of_compact_support hsupp
  obtain ⟨C1, h1⟩ := (hψ.continuous_fderiv (by norm_num)).bounded_above_of_compact_support (hsupp.fderiv ℝ)
  have hc2 := hψ.continuous_iteratedFDeriv (m := 2) (by exact_mod_cast (by norm_num : 2 ≤ 3))
  obtain ⟨C2, h2⟩ := hc2.bounded_above_of_compact_support (hsupp.iteratedFDeriv 2)
  obtain ⟨C3, h3⟩ := (hψ.continuous_iteratedFDeriv le_rfl).bounded_above_of_compact_support (hsupp.iteratedFDeriv 3)
  exact ⟨C0, C1, C2, C3, fun x => by simpa using h0 x, h1, h2, h3⟩

/-- The Gaussian average of ψ over the last block is Lipschitz in the prefix row. -/
lemma pl_gaussAvg {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ 1 ψ) {C0 C1 : ℝ} (h0 : ∀ x, |ψ x| ≤ C0)
    (h1 : ∀ x, ‖fderiv ℝ ψ x‖ ≤ C1) {n' : ℕ} (Xs : Fin n' → Fin B → ℝ) :
    PseudoLipschitz (fun r : Fin K0 → ℝ => ∫ g, ψ (Fin.append r (rowS Xs g)) ∂stdPi n') C1 0 := by
  intro r r'
  have hi : ∀ r : Fin K0 → ℝ, Integrable (fun g => ψ (Fin.append r (rowS Xs g))) (stdPi n') := fun r =>
    Integrable.of_bound ((hψ.continuous.comp ((Fin.continuous_append _ _).comp
      (continuous_const.prodMk (continuous_rowS Xs)))).aestronglyMeasurable) C0
      (ae_of_all _ fun g => by simpa using h0 _)
  rw [← integral_sub (hi r) (hi r')]
  have := norm_integral_le_of_norm_le_const (μ := stdPi n')
    (f := fun g => ψ (Fin.append r (rowS Xs g)) - ψ (Fin.append r' (rowS Xs g))) (C := C1 * ‖r - r'‖)
    (ae_of_all _ fun g => by
      have := convex_univ.norm_image_sub_le_of_norm_fderiv_le (f := ψ) (fun x _ => (hψ.differentiable (by norm_num) x))
        (fun x _ => h1 x) (Set.mem_univ (Fin.append r' (rowS Xs g))) (Set.mem_univ (Fin.append r (rowS Xs g)))
      exact this.trans (mul_le_mul_of_nonneg_left (norm_append_sub_le r r' _) ((norm_nonneg _).trans (h1 0))))
  simpa [Real.norm_eq_abs] using this


/-- An observable that depends only on the matrices other than m converges under the rest law as under the iid law. -/
lemma cvp_rest (hμ : Std μ) {Y : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ}
    (hY : ∀ n Ws Ws', AgreeOff m Ws Ws' → Y n Ws = Y n Ws') (h : CvP (iidLaw μ M) Y c) :
    CvP (fun n => restLaw μ M n m) (fun n ω => Y n (join m 0 ω)) c := by
  have := hμ.prob
  refine CvP.of_prod_snd (μ₁ := fun n => blockLaw μ n) ?_
  have := CvP.transport (μ' := fun n => (blockLaw μ n).prod (restLaw μ M n m))
    (f := fun n => (splitEquiv m).symm) (fun n => (splitEquiv m).symm.measurable)
    (fun n => ((measurePreserving_split μ m).symm (splitEquiv m)).map_eq) h
  refine CvP.congr (fun n q => ?_) this
  have hq : (splitEquiv m).symm q = join m q.1 q.2 := by
    simpa using splitEquiv_symm_apply m q.1 q.2
  show Y n ((splitEquiv m).symm q) = Y n (join m 0 q.2)
  rw [hq]
  exact hY n _ _ fun w hw i j => by simp [join, hw]

/-- The converse transfer: a limit under the product of the block law and the rest law is a limit under the iid law. -/
lemma cvp_full (hμ : Std μ) {obs : ∀ n, (Fin n → Fin n → ℝ) × (Rest M n m → ℝ) → ℝ} {c : ℝ}
    (h : CvP (fun n => (blockLaw μ n).prod (restLaw μ M n m)) obs c) :
    CvP (iidLaw μ M) (fun n Ws => obs n (splitEquiv m Ws)) c := by
  have := hμ.prob
  exact CvP.transport (f := fun n => splitEquiv m) (fun n => (splitEquiv m).measurable)
    (fun n => (measurePreserving_split μ m).map_eq) h


lemma measurable_join0 (n : ℕ) :
    Measurable (join m (0 : Fin n → Fin n → ℝ) : (Rest M n m → ℝ) → Idx M n → ℝ) :=
  measurable_pi_iff.2 fun e => by
    unfold join
    by_cases h : e.1 = m
    · simp [h]
    · simpa [h] using measurable_pi_apply (⟨e, h⟩ : Rest M n m)

/-- The induction hypothesis on the rest space: prefix row averages of PL tests converge under the rest law. -/
lemma restIH_of (hμ : Std μ) (hB : IsBlock mat φ K0 B m) (hIH : PrefixCvP mat σ φ μ K0)
    {u : (Fin K0 → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hu : PseudoLipschitz u L p) :
    CvP (fun n => restLaw μ M n m)
      (fun n ω => (∑ i, u (gvarsR mat σ φ n K0 (join m 0 ω) i)) / n)
      (∫ ξ, u (mv (limStage mat σ φ K0) ξ) ∂stdPi K0) :=
  cvp_rest hμ (Y := fun n Ws => (∑ i, u (gvarsR mat σ φ n K0 Ws i)) / n)
    (fun n Ws Ws' h => by simp only [prefix_eq hB h]) (hIH hu)

/-- **Block step, smooth tests.** -/
theorem step_smooth (hμ : Std μ) (hmom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) (hB : IsBlock mat φ K0 B m)
    (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (hIH : PrefixCvP mat σ φ μ K0)
    {n' : ℕ} (Xs : Fin n' → Fin B → ℝ) (hXs : ∀ a d, gram Xs a d = gramLim mat σ φ K0 B a d)
    {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    CvP (iidLaw μ M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n) (stepLim mat σ φ K0 Xs ψ) := by
  have hμp := hμ.prob
  have hφm : ∀ k, Measurable (φ k) := fun k =>
    (hφ k).elim fun L h => h.elim fun p hp => hp.continuous.measurable
  obtain ⟨C0, C1, C2, C3, h0, h1, h2, h3⟩ := exists_deriv_bounds hψ hsupp
  set pre : ∀ n, (Rest M n m → ℝ) → Fin n → (Fin K0 → ℝ) :=
    fun n ω i => gvarsR mat σ φ n K0 (join m 0 ω) i with hpre
  set X : ∀ n, (Rest M n m → ℝ) → Fin n → Fin B → ℝ :=
    fun n ω => inpX mat σ φ K0 B n (join m 0 ω) with hX
  have hjoin := fun n => measurable_join0 (m := m) n
  have hpre_m : ∀ n i, Measurable fun ω => pre n ω i := fun n i =>
    (measurable_pi_apply i).comp ((measurable_gvarsR mat σ hφm K0).comp (hjoin n))
  have hX_m : ∀ n, Measurable (X n) := fun n => by
    refine measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun b => ?_
    simp only [hX, inpX]
    exact measurable_const.mul ((hφm _).comp ((measurable_pi_apply j).comp
      ((measurable_gvarsR mat σ hφm (K0 + b)).comp (hjoin n))))
  have restIH : ∀ {u : (Fin K0 → ℝ) → ℝ} {L : ℝ} {p : ℕ}, PseudoLipschitz u L p →
      CvP (fun n => restLaw μ M n m) (fun n ω => (∑ i, u (pre n ω i)) / n)
        (∫ ξ, u (mv (limStage mat σ φ K0) ξ) ∂stdPi K0) := fun hu => restIH_of hμ hB hIH hu
  have hgram : ∀ a d : Fin B, CvP (fun n => restLaw μ M n m) (fun n ω => gram (X n ω) a d) (gram Xs a d) := by
    intro a d
    obtain ⟨La, pa, ha⟩ := pl_inpFn (σ := σ) hφ K0 a
    obtain ⟨Ld, pd, hd⟩ := pl_inpFn (σ := σ) hφ K0 d
    have := restIH (Programs.PseudoLipschitz.mul' ha hd)
    rw [hXs a d]
    exact (CvP.congr (fun n ω => (gram_inpX hB n (join m 0 ω) a d).symm) this)
  have hcube : CvP (fun n => restLaw μ M n m) (fun n ω => ∑ j, ‖X n ω j‖ ^ 3) 0 := by
    obtain ⟨G, q, hG, hGq⟩ := exists_inpFn_growth (σ := σ) hφ K0 B
    have hτ := restIH (Limits.pseudoLipschitz_one_add_norm_pow (k := K0) (3 * q))
    have hnn : ∀ n (ω : Rest M n m → ℝ), 0 ≤ (∑ i, (1 + ‖pre n ω i‖) ^ (3 * q + 1)) / n := fun n ω => by positivity
    have hZ := (CvP.const (μ := fun n => restLaw μ M n m) ((B * G) ^ 3)).mul (cvp_zero_of_sqrt hτ hnn)
    rw [mul_zero] at hZ
    refine CvP.of_abs_le hZ fun n ω => ?_
    rw [abs_of_nonneg (Finset.sum_nonneg fun _ _ => by positivity)]
    exact cube_le hB hG hGq n _
  have hfm : ∀ n i, Measurable fun q : (Rest M n m → ℝ) × (Fin B → ℝ) => ψ (Fin.append (pre n q.1 i) q.2) :=
    fun n i => hψ.continuous.measurable.comp ((Fin.continuous_append _ _).measurable.comp
      (((hpre_m n i).comp measurable_fst).prodMk measurable_snd))
  have hlim : CvP (fun n => restLaw μ M n m)
      (fun n ω => (∑ i, ∫ g, ψ (Fin.append (pre n ω i) (rowS Xs g)) ∂stdPi n') / n) (stepLim mat σ φ K0 Xs ψ) :=
    restIH (u := fun r : Fin K0 → ℝ => ∫ g, ψ (Fin.append r (rowS Xs g)) ∂stdPi n')
      (pl_gaussAvg (hψ.of_le (by norm_num)) h0 h1 Xs)
  have hblock := block_step (P := fun n => restLaw μ M n m) hμ hmom hX_m
    (f := fun n ω i s => ψ (Fin.append (pre n ω i) s)) hfm (C0 := C0) (C1 := C1) (C2 := C2) (C3 := C3)
    (fun n ω i => contDiff_comp_append hψ (pre n ω i)) (fun n ω i s => h0 _)
    (fun n ω i s => (norm_fderiv_comp_append_le (hψ.of_le (by norm_num)) _ s).trans (h1 _))
    (fun n ω i s => (norm_iteratedFDeriv_comp_append_le hψ _ (by norm_num) s).trans (h2 _))
    (fun n ω i s => (norm_iteratedFDeriv_comp_append_le hψ _ (by norm_num) s).trans (h3 _)) Xs hgram hcube hlim
  refine CvP.congr (fun n Ws => ?_) (cvp_full hμ hblock)
  have hW : join m (splitEquiv m Ws).1 (splitEquiv m Ws).2 = Ws := by
    have := (splitEquiv m).symm_apply_apply Ws
    rw [← this, ← splitEquiv_symm_apply, Prod.mk.eta]
    simp
  show (∑ i, ψ (Fin.append (pre n (splitEquiv m Ws).2 i) (rowS (X n (splitEquiv m Ws).2) ((splitEquiv m Ws).1 i)))) / n
    = (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n
  conv_rhs => rw [← hW]
  simp only [gvarsR_block hB, hpre, hX]

end TensorEngine.Programs.Univ
