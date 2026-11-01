/- The NETSOR⊤+ master theorem WITHOUT any rank or nondegeneracy hypothesis, with bad events in a rate ideal I and
   almost surely at rate n⁻², for Lipschitz-stable nonlinearities (`StableLipAt`): the rated form of
   `Programs.GenX.netsorGenM_master_frozen` with the abstract `MsStab` / `AvgStab` replaced by the deterministic
   estimates `ms_stableLip_le` / `avg_stableLip_le`. The executed program stays within o(1) of the frozen program (every
   moment replaced by its limit, `phiFrozen`) in mean square, with bad events in I (`frozen_close_I`, by induction over
   instructions with `gvars_msClose_I` and the moments), the frozen program obeys the master theorem at every stage
   with bad events in I and has the same limit (`good_frozen_I`), and degree-1 tests transfer deterministically
   (`avg_diff_sq_le`). The claim is `netsor_moment_master_stable_as`. -/
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.Programs.Rate.Frozen
import TensorEngine.Proofs.Programs.Rate.Stab
import TensorEngine.Proofs.ProgramsAS.StableCalc

open MeasureTheory
open scoped ENNReal
open Finset (sum_congr single_le_sum mem_univ)

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate

open Limits (PseudoLipschitz)
open Programs (Idx matsLaw stdPi)
open Programs.GenX (InMap gvarsT xM xin momF momStar zG thetaStarG phiFrozen xin_xM momF_eq)
open Programs.Stab (ms ms_nonneg ms_sub_comm gvars_restrict avg_diff_sq_le)

variable {I : (ℕ → ℝ≥0∞) → Prop}

section Calculus

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]

/-- The error profile of the mean-square estimates tends to 0 with rate I when its pieces converge. -/
lemma cvI_err (hI : RateIdeal I) {D Δ W2 W4 : ∀ n, Ω n → ℝ} {w2 w4 : ℝ} (hD : CvI I μ D 0) (hΔ : CvI I μ Δ 0)
    (h2 : CvI I μ W2 w2) (h4 : CvI I μ W4 w4) :
    CvI I μ (fun n ω => D n ω + Δ n ω * W2 n ω + √(W4 n ω) * √(D n ω)) 0 :=
  ((hD.add hI (hΔ.mul hI h2)).add hI ((h4.sqrt hI).mul hI (hD.sqrt hI))).congr_lim (by simp)

variable {a k : ℕ} {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {m0 : Fin a → ℝ} {r L : ℝ} {p : ℕ}
  {A B : ∀ n, Ω n → Fin n → Fin k → ℝ} {Mo : ∀ n, Ω n → Fin a → ℝ}

/-- Degree 0 (inputs): h(Mo; A) and h(m0; B) are close in mean square with rate I when the rows A, B are close in
    mean square, the moments Mo are close to m0 and the weight averages of B converge, all with rate I. -/
lemma cvI_ms_stableLip (hI : RateIdeal I) (hr : 0 < r) (hh : StableLipBnd 0 h m0 r L p)
    (hD : CvI I μ (fun n ω => (∑ i, ‖A n ω i - B n ω i‖ ^ 2) / n) 0)
    (hΔ : CvI I μ (fun n ω => ‖Mo n ω - m0‖) 0)
    (h2 : ∃ w, CvI I μ (fun n ω => (∑ i, (1 + ‖B n ω i‖) ^ (2 * p)) / n) w)
    (h4 : ∃ w, CvI I μ (fun n ω => (∑ i, (1 + ‖B n ω i‖) ^ (4 * p)) / n) w) :
    CvI I μ (fun n ω => ms fun i => h (Mo n ω) (A n ω i) - h m0 (B n ω i)) 0 := by
  obtain ⟨w2, h2⟩ := h2
  obtain ⟨w4, h4⟩ := h4
  have hY := ((CvI.const (μ := μ) hI (2 * L ^ 2)).mul hI (cvI_err hI hD hΔ h2 h4)).congr_lim (mul_zero _)
  refine CvI.of_dom hI (hΔ r hr) hY fun n ω hω => ?_
  have hm : ‖Mo n ω - m0‖ ≤ r := by
    simp only [Set.mem_ofPred_eq, sub_zero, abs_norm, not_le] at hω
    exact hω.le
  rw [abs_of_nonneg (ms_nonneg _)]
  exact ms_stableLip_le hh (A n ω) (B n ω) hm

/-- Degree 1 (moments): the averages of h(Mo; A) and h(m0; B) are close with rate I under the same conditions, and
    the mean squared norm of B converges. -/
lemma cvI_avg_stableLip (hI : RateIdeal I) (hr : 0 < r) (hh : StableLipBnd 1 h m0 r L p)
    (hD : CvI I μ (fun n ω => (∑ i, ‖A n ω i - B n ω i‖ ^ 2) / n) 0)
    (hΔ : CvI I μ (fun n ω => ‖Mo n ω - m0‖) 0)
    (h2 : ∃ w, CvI I μ (fun n ω => (∑ i, (1 + ‖B n ω i‖) ^ (2 * p)) / n) w)
    (h4 : ∃ w, CvI I μ (fun n ω => (∑ i, (1 + ‖B n ω i‖) ^ (4 * p)) / n) w)
    (hS : ∃ w, CvI I μ (fun n ω => (∑ i, ‖B n ω i‖ ^ 2) / n) w) :
    CvI I μ (fun n ω => (∑ i, h (Mo n ω) (A n ω i)) / n - (∑ i, h m0 (B n ω i)) / n) 0 := by
  obtain ⟨w2, h2⟩ := h2
  obtain ⟨w4, h4⟩ := h4
  obtain ⟨s, hs⟩ := hS
  have hE := cvI_err hI hD hΔ h2 h4
  have hT := (CvI.const (μ := μ) hI 3).mul hI (((CvI.const (μ := μ) hI 1).add hI
    ((CvI.const (μ := μ) hI 2).mul hI hD)).add hI ((CvI.const (μ := μ) hI 3).mul hI hs))
  have hZ := (((CvI.const (μ := μ) hI (L ^ 2)).mul hI hT).mul hI ((CvI.const (μ := μ) hI 2).mul hI hE)).sqrt hI
  refine CvI.of_dom hI (hΔ r hr) (hZ.congr_lim (by simp)) fun n ω hω => ?_
  have hm : ‖Mo n ω - m0‖ ≤ r := by
    simp only [Set.mem_ofPred_eq, sub_zero, abs_norm, not_le] at hω
    exact hω.le
  exact Real.abs_le_sqrt (avg_stableLip_le hh (A n ω) (B n ω) hm)

end Calculus

section Program

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- Columns s < k of the stage-K difference close with rate I give the stage-k columns close. -/
lemma cols_restrict_I (X X' : InMap) {k K : ℕ} (hk : k ≤ K)
    (hs : ∀ s : Fin K, (s : ℕ) < k → CvI I (fun n => matsLaw M n)
      (fun n Ws => ms fun i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s) 0) (c : Fin k) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => ms fun i => gvarsT mat tr X n k Ws i c - gvarsT mat tr X' n k Ws i c) 0 := by
  refine CvI.congr (fun n Ws => ?_) (hs (Fin.castLE hk c) c.isLt)
  congr 1
  funext i
  rw [← congrFun (congrFun (gvars_restrict mat tr X Ws hk) i) c, ← congrFun (congrFun (gvars_restrict mat tr X' Ws hk) i) c]

/-- The mean squared distance of the rows is controlled by the columns (rate I). -/
lemma cvI_rowDist {X X' : InMap} {k : ℕ} (hI : RateIdeal I)
    (hcols : ∀ c : Fin k, CvI I (fun n => matsLaw M n)
      (fun n Ws => ms fun i => gvarsT mat tr X n k Ws i c - gvarsT mat tr X' n k Ws i c) 0) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => (∑ i, ‖gvarsT mat tr X' n k Ws i - gvarsT mat tr X n k Ws i‖ ^ 2) / n) 0 := by
  refine CvI.zero_of_abs_le hI ((CvI.finset_sum hI Finset.univ fun c _ => hcols c).congr_lim (by simp)) fun n Ws => ?_
  rw [abs_of_nonneg (by positivity)]
  refine (avgNormSq_le_sum_ms _ _).trans (le_of_eq (sum_congr rfl fun c _ => ?_))
  exact ms_sub_comm (fun i => gvarsT mat tr X' n k Ws i c) (fun i => gvarsT mat tr X n k Ws i c)

/-- The weight averages (1/n) Σ_i (1 + ‖F_i‖)^(2(p+1)) and (…)^(4(p+1)) of the frozen rows converge with rate I. -/
lemma frozen_weights_pow_I (hI : RateIdeal I) {K : ℕ}
    (hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p)
    (hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p)
    {k : ℕ} (hk : k ≤ K) (p : ℕ) :
    (∃ w, CvI I (fun n => matsLaw M n) (fun n Ws =>
        (∑ i, (1 + ‖gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i‖) ^ (2 * (p + 1))) / n) w) ∧
    ∃ w, CvI I (fun n => matsLaw M n) (fun n Ws =>
        (∑ i, (1 + ‖gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i‖) ^ (4 * (p + 1))) / n) w := by
  have hw := frozen_weights_I mat tr σ hI hφP hψP hk
  have h2 := hw.1 (2 * p + 1)
  have h4 := hw.1 (4 * p + 3)
  rw [show 2 * p + 1 + 1 = 2 * (p + 1) by ring] at h2
  rw [show 4 * p + 3 + 1 = 4 * (p + 1) by ring] at h4
  exact ⟨⟨_, h2⟩, ⟨_, h4⟩⟩

/-- **The executed program stays close to its frozen program, with bad events in I**: every G-var column is close to
    the frozen one in mean square and every moment converges to its limit, for Lipschitz-stable nonlinearities. -/
theorem frozen_close_I (hI : RateIdeal I) {K : ℕ}
    (hφS : ∀ k < K, StableLipAt 0 (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, StableLipAt 1 (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ c : Fin K, CvI I (fun n => matsLaw M n) (fun n Ws =>
      ms fun i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i c - gvarsT mat tr (xM σ φ ψ) n K Ws i c) 0) ∧
    ∀ b ≤ K, CvI I (fun n => matsLaw M n) (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
      (momStar mat tr σ φ ψ K b) := by
  have hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p :=
    fun a ha => (hφS a ha).pl
  have hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p :=
    fun b hb => (hψS b hb).pl
  -- the moments of the executed program converge when its G-vars stay close to the frozen ones
  have hmom : ∀ k ≤ K, (∀ c : Fin k, CvI I (fun n => matsLaw M n) (fun n Ws =>
        ms fun i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i c
          - gvarsT mat tr (xM σ φ ψ) n k Ws i c) 0) →
      ∀ b ≤ k, CvI I (fun n => matsLaw M n) (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
        (momStar mat tr σ φ ψ K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    obtain ⟨r, L, p, hr, hbnd⟩ := hψS b (hb.trans hk)
    have hbnd' := hbnd.mono (L' := |L|) le_rfl le_rfl le_rfl (Nat.le_succ p)
    have hrP : ∀ n (Ws : Idx M n → ℝ), (fun i (c : Fin b) => gvarsT mat tr (xM σ φ ψ) n k Ws i (Fin.castLE hb c))
        = gvarsT mat tr (xM σ φ ψ) n b Ws := fun n Ws => gvars_restrict mat tr (xM σ φ ψ) Ws hb
    have colsb := cols_restrict_I mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (xM σ φ ψ) hb fun s _ => hcols s
    have hm : ∀ c : Fin b, CvI I (fun n => matsLaw M n)
        (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c) (momStar mat tr σ φ ψ K c) := fun c =>
      ih c c.isLt (c.isLt.le.trans hb)
    have hw := frozen_weights_I mat tr σ hI hφP hψP (hb.trans hk)
    have hW := frozen_weights_pow_I mat tr σ hI hφP hψP (hb.trans hk) p
    have hdiff := cvI_avg_stableLip hI hr hbnd'
      (A := fun n Ws => gvarsT mat tr (xM σ φ ψ) n b Ws)
      (B := fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws)
      (Mo := fun n Ws (c : Fin b) => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c)
      (cvI_rowDist mat tr hI colsb) (CvI.norm_pi hI (Z := fun c n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c) hm)
      hW.1 hW.2 ⟨_, hw.2⟩
    have hY := frozen_mom_I mat tr σ (good_frozen_I mat tr σ hI hφP hψP (hb.trans hk)) (hψP b (hb.trans hk))
    refine CvI.congr (fun n Ws => ?_) ((hdiff.add hI hY).congr_lim (zero_add _))
    rw [sub_add_cancel, momF_eq, dif_pos hb]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [← congrFun (hrP n Ws) i]
  -- stability: every G-var of the executed program stays close to the frozen one
  have hcl := gvars_msClose_I mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (xM σ φ ψ) hI K (fun k hk hs => by
    have cols := cols_restrict_I mat tr _ _ hk.le hs
    have hm := hmom k hk.le cols
    obtain ⟨r, L, p, hr, hbnd⟩ := hφS k hk
    have hbnd' := hbnd.mono (L' := |L|) le_rfl le_rfl le_rfl (Nat.le_succ p)
    have hW := frozen_weights_pow_I mat tr σ hI hφP hψP hk.le p
    have hdiff := cvI_ms_stableLip hI hr hbnd'
      (A := fun n Ws => gvarsT mat tr (xM σ φ ψ) n k Ws)
      (B := fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (Mo := fun n Ws (c : Fin k) => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c)
      (cvI_rowDist mat tr hI cols) (CvI.norm_pi hI (Z := fun c n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c)
        fun c => hm c c.isLt.le) hW.1 hW.2
    refine CvI.congr (fun n Ws => ?_) (((CvI.const hI (σ k ^ 2)).mul hI hdiff).congr_lim (mul_zero _))
    have e1 : ∀ j, xin (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k j
        = σ k * φ k (fun c : Fin k => momStar mat tr σ φ ψ K c)
          (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws j) := fun j => by
      rw [xin_xM σ _ ψ _ le_rfl j]
      simp only [phiFrozen, if_pos hk]
      rfl
    have e2 : ∀ j, xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k j
        = σ k * φ k (fun c : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c)
          (gvarsT mat tr (xM σ φ ψ) n k Ws j) := fun j => by
      rw [xin_xM σ φ ψ _ le_rfl j]
      rfl
    unfold ms
    rw [mul_div_assoc', Finset.mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    show _ = (xin (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k
      - xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k) j ^ 2
    rw [Pi.sub_apply, e1, e2]
    ring)
  exact ⟨hcl, fun b hb => hmom K le_rfl hcl b hb⟩

/-- **Master theorem for NETSOR⊤+ with Lipschitz-stable nonlinearities and bad events in I, no rank hypothesis.**
    Test functions of degree 1 and every moment. -/
theorem netsorGenM_master_stable_I (hI : RateIdeal I) {K : ℕ}
    (hφS : ∀ k < K, StableLipAt 0 (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, StableLipAt 1 (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε > 0,
      I fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) ∧
    (∀ b ≤ K, ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - momStar mat tr σ φ ψ K b|}) := by
  have hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p :=
    fun a ha => (hφS a ha).pl
  have hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)) L p :=
    fun b hb => (hψS b hb).pl
  obtain ⟨hcl, hm⟩ := frozen_close_I mat tr σ hI hφS hψS
  refine ⟨fun f L hf ε hε => ?_, fun b hb => hm b hb⟩
  have hG := good_frozen_I mat tr σ hI hφP hψP (le_refl K)
  have hΔ := (CvI.finset_sum hI Finset.univ fun s _ => hcl s).congr_lim (c' := 0) (by simp)
  have hS := (frozen_weights_I mat tr σ hI hφP hψP (le_refl K)).2
  have hZ := ((((CvI.const (μ := fun n => matsLaw M n) hI (L ^ 2)).mul hI
    ((CvI.const hI 3).mul hI (((CvI.const hI 1).add hI ((CvI.const hI 4).mul hI hS)).add hI hΔ))).mul hI hΔ)).sqrt hI
  have hdiff : CvI I (fun n => matsLaw M n) (fun n Ws =>
      (∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
        - (∑ i, f (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i)) / n) 0 :=
    CvI.zero_of_abs_le hI (hZ.congr_lim (by simp)) fun n Ws =>
      Real.abs_le_sqrt (avg_diff_sq_le (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws)
        (gvarsT mat tr (xM σ φ ψ) n K Ws) hf)
  exact (CvI.congr (fun n Ws => sub_add_cancel _ _) ((hdiff.add hI (hG.2 f L 1 hf)).congr_lim (zero_add _))) ε hε

end Program

/-- **NETSOR⊤+ with Lipschitz-stable nonlinearities, no rank hypothesis, almost surely at rate n⁻².** -/
theorem netsor_moment_master_stable_as : TensorEngine.netsor_moment_master_stable_as_identity := by
  intro M mat tr σ φ ψ K hφ hψ
  obtain ⟨h1, h2⟩ := netsorGenM_master_stable_I mat tr σ rateIdeal_invSqRate hφ hψ
  exact ⟨⟨fun f L hf ε hε => h1 f L hf ε hε, fun b hb ε hε => h2 b hb ε hε⟩, fun P W hW hlaw =>
    ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => matsLaw M n) (h1 f L hf) P W hW hlaw,
      ae_all_tendsto_of_invSq (K := K) (μ := fun n => matsLaw M n) h2 P W hW hlaw⟩⟩

end TensorEngine.ProgramsAS
