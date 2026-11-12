/- Initial scalars on the rank-free route: inputs and moments that read width-dependent scalars c n → c₀ (`xS`).
   (scalars, moments) form one coefficient vector (`joinS`), Lipschitz-stable at (c₀, m*), so the executed program
   stays close in mean square to the frozen program of the program at c₀ (`scalar_close_I`, the proof of
   `frozen_close_I` with the scalar errors added to the moment errors) and the master theorem of `netsor_moment_master_
   stable_as` holds with the limits of the program at c₀ (`netsor_scalar_master`). -/
import TensorEngine.Proofs.ProgramsAS.Stable

open MeasureTheory Filter Topology
open scoped ENNReal
open Finset (sum_congr)

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate

open Limits (PseudoLipschitz)
open Programs (Idx matsLaw stdPi)
open Programs.GenX (InMap gvarsT xM xin momF momStar zG thetaStarG phiFrozen xin_xM momF_eq)
open Programs.Stab (ms gvars_restrict avg_diff_sq_le)

variable {I : (ℕ → ℝ≥0∞) → Prop}

section Calculus

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]

/-- A deterministic convergent sequence converges with bad events in every rate ideal. -/
lemma CvI.of_tendsto (hI : RateIdeal I) {a : ℕ → ℝ} {c : ℝ} (h : Tendsto a atTop (𝓝 c)) :
    CvI I μ (fun n _ => a n) c := by
  intro ε hε
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 h ε hε
  refine hI.mono (fun n => ?_) (hI.inv_sq ((N : ℝ≥0∞) ^ 2) (by simp))
  by_cases hn : N ≤ n
  · have he : {ω : Ω n | ε ≤ |a n - c|} = ∅ := by
      ext ω
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_le]
      simpa only [Real.dist_eq] using hN n hn
    rw [he, measure_empty]
    exact zero_le
  · have h1 : ((n : ℝ≥0∞) + 1) ^ 2 ≤ (N : ℝ≥0∞) ^ 2 := by
      have : (n : ℝ≥0∞) + 1 ≤ N := by exact_mod_cast (show n + 1 ≤ N by omega)
      gcongr
    refine prob_le_one.trans ?_
    rw [ENNReal.le_div_iff_mul_le (Or.inl (by positivity)) (Or.inl (by simp)), one_mul]
    exact h1

/-- (c n, Z) → (c₀, z) in sup norm, with bad events in I. -/
lemma cvI_append (hI : RateIdeal I) {r k : ℕ} {c : ℕ → Fin r → ℝ} {c₀ : Fin r → ℝ} (hc : Tendsto c atTop (𝓝 c₀))
    {Z : Fin k → ∀ n, Ω n → ℝ} {z : Fin k → ℝ} (hZ : ∀ i, CvI I μ (Z i) (z i)) :
    CvI I μ (fun n ω => ‖Fin.append (c n) (fun i => Z i n ω) - Fin.append c₀ z‖) 0 := by
  refine CvI.norm_pi hI (Z := fun i n ω => Fin.append (c n) (fun i => Z i n ω) i) (z := Fin.append c₀ z) fun i => ?_
  induction i using Fin.addCases with
  | left i =>
    simp only [Fin.append_left]
    exact CvI.of_tendsto hI (tendsto_pi_nhds.1 hc i)
  | right i =>
    simp only [Fin.append_right]
    exact hZ i

end Calculus

section Program

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {c : ℕ → Fin r → ℝ} {c₀ : Fin r → ℝ}

lemma joinS_append (f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ} (x : Fin r → ℝ)
    (m u : Fin k → ℝ) : joinS f k (Fin.append x m) u = atS f x k m u := by
  simp only [joinS, atS, Fin.append_left, Fin.append_right]

lemma pl_of_stableLipAt {q : ℕ} (f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ}
    {m : Fin k → ℝ} (h : StableLipAt q (joinS f k) (Fin.append c₀ m)) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (atS f c₀ k m) L p := by
  obtain ⟨L, p, hp⟩ := h.pl
  refine ⟨L, p, fun u u' => ?_⟩
  have := hp u u'
  simpa only [joinS_append] using this

variable (hI : RateIdeal I) {K : ℕ} (hc : Tendsto c atTop (𝓝 c₀))
  (hφS : ∀ k < K, StableLipAt 0 (joinS φ k)
    (Fin.append c₀ fun b : Fin k => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b))
  (hψS : ∀ b ≤ K, StableLipAt 1 (joinS ψ b)
    (Fin.append c₀ fun b' : Fin b => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b'))
include hI hc hφS hψS

/-- **The program with scalars stays close to the frozen program at c₀, with bad events in I.** -/
theorem scalar_close_I :
    (∀ s : Fin K, CvI I (fun n => matsLaw M n) (fun n Ws =>
      ms fun i => gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n K Ws i s
        - gvarsT mat tr (xS σ φ ψ c) n K Ws i s) 0) ∧
    ∀ b ≤ K, CvI I (fun n => matsLaw M n) (fun n Ws => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n K Ws) b)
      (momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b) := by
  have hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ),
      PseudoLipschitz (atS φ c₀ a (fun b : Fin a => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b)) L p :=
    fun a ha => pl_of_stableLipAt φ (hφS a ha)
  have hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ),
      PseudoLipschitz (atS ψ c₀ b (fun b' : Fin b => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b')) L p :=
    fun b hb => pl_of_stableLipAt ψ (hψS b hb)
  -- the moments of the executed program converge when its G-vars stay close to the frozen ones
  have hmom : ∀ k ≤ K, (∀ s : Fin k, CvI I (fun n => matsLaw M n) (fun n Ws =>
        ms fun i => gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n k Ws i s
          - gvarsT mat tr (xS σ φ ψ c) n k Ws i s) 0) →
      ∀ b ≤ k, CvI I (fun n => matsLaw M n) (fun n Ws => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n k Ws) b)
        (momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    obtain ⟨ρ, L, p, hρ, hbnd⟩ := hψS b (hb.trans hk)
    have hbnd' := hbnd.mono (L' := |L|) le_rfl le_rfl le_rfl (Nat.le_succ p)
    have hrP : ∀ n (Ws : Idx M n → ℝ), (fun i (s : Fin b) => gvarsT mat tr (xS σ φ ψ c) n k Ws i (Fin.castLE hb s))
        = gvarsT mat tr (xS σ φ ψ c) n b Ws := fun n Ws => gvars_restrict mat tr (xS σ φ ψ c) Ws hb
    have colsb := cols_restrict_I mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀))
      (xS σ φ ψ c) hb fun s _ => hcols s
    have hm : ∀ s : Fin b, CvI I (fun n => matsLaw M n)
        (fun n Ws => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n k Ws) s)
        (momStar mat tr σ (atS φ c₀) (atS ψ c₀) K s) := fun s => ih s s.isLt (s.isLt.le.trans hb)
    have hw := frozen_weights_I mat tr σ hI hφP hψP (hb.trans hk)
    have hW := frozen_weights_pow_I mat tr σ hI hφP hψP (hb.trans hk) p
    have hdiff := cvI_avg_stableLip hI hρ hbnd'
      (A := fun n Ws => gvarsT mat tr (xS σ φ ψ c) n b Ws)
      (B := fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n b Ws)
      (Mo := fun n Ws => Fin.append (c n) fun s : Fin b => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n k Ws) s)
      (cvI_rowDist mat tr hI colsb) (cvI_append hI hc hm) hW.1 hW.2 ⟨_, hw.2⟩
    have hY := frozen_mom_I mat tr σ (good_frozen_I mat tr σ hI hφP hψP (hb.trans hk)) (hψP b (hb.trans hk))
    refine CvI.congr (fun n Ws => ?_) ((hdiff.add hI hY).congr_lim (zero_add _))
    simp only [joinS_append]
    rw [sub_add_cancel, momF_eq, dif_pos hb]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [← congrFun (hrP n Ws) i]
  -- stability: every G-var of the executed program stays close to the frozen one
  have hcl := gvars_msClose_I mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀))
      (xS σ φ ψ c) hI K (fun k hk hs => by
    have cols := cols_restrict_I mat tr _ _ hk.le hs
    have hm := hmom k hk.le cols
    obtain ⟨ρ, L, p, hρ, hbnd⟩ := hφS k hk
    have hbnd' := hbnd.mono (L' := |L|) le_rfl le_rfl le_rfl (Nat.le_succ p)
    have hW := frozen_weights_pow_I mat tr σ hI hφP hψP hk.le p
    have hdiff := cvI_ms_stableLip hI hρ hbnd'
      (A := fun n Ws => gvarsT mat tr (xS σ φ ψ c) n k Ws)
      (B := fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n k Ws)
      (Mo := fun n Ws => Fin.append (c n) fun s : Fin k => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n k Ws) s)
      (cvI_rowDist mat tr hI cols) (cvI_append hI hc fun s => hm s s.isLt.le) hW.1 hW.2
    refine CvI.congr (fun n Ws => ?_) (((CvI.const hI (σ k ^ 2)).mul hI hdiff).congr_lim (mul_zero _))
    have e1 : ∀ j, xin (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀))
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n k Ws) k j
        = σ k * atS φ c₀ k (fun s : Fin k => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K s)
          (gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n k Ws j) := fun j => by
      rw [xin_xM σ _ (atS ψ c₀) _ le_rfl j]
      simp only [phiFrozen, if_pos hk]
      rfl
    have e2 : ∀ j, xin (xS σ φ ψ c) (gvarsT mat tr (xS σ φ ψ c) n k Ws) k j
        = σ k * atS φ (c n) k (fun s : Fin k => momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n k Ws) s)
          (gvarsT mat tr (xS σ φ ψ c) n k Ws j) := fun j => by
      show xin (xM σ (atS φ (c n)) (atS ψ (c n))) (gvarsT mat tr (xS σ φ ψ c) n k Ws) k j = _
      rw [xin_xM σ (atS φ (c n)) (atS ψ (c n)) _ le_rfl j]
      rfl
    simp only [joinS_append]
    unfold ms
    rw [mul_div_assoc', Finset.mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    show _ = (xin (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀))
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n k Ws) k
      - xin (xS σ φ ψ c) (gvarsT mat tr (xS σ φ ψ c) n k Ws) k) j ^ 2
    rw [Pi.sub_apply, e1, e2]
    ring)
  exact ⟨hcl, fun b hb => hmom K le_rfl hcl b hb⟩

/-- **Master theorem with width-dependent scalars, bad events in I, no rank hypothesis.** Test functions of degree 1
    and every moment, against the limits of the program at c₀. -/
theorem scalar_master_I :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε > 0,
      I fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xS σ φ ψ c) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ (atS φ c₀) K (thetaStarG mat tr σ (atS φ c₀) (atS ψ c₀) K K) ξ) ∂(stdPi K)|}) ∧
    (∀ b ≤ K, ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF (atS ψ (c n)) (gvarsT mat tr (xS σ φ ψ c) n K Ws) b
          - momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b|}) := by
  have hφP : ∀ a < K, ∃ (L : ℝ) (p : ℕ),
      PseudoLipschitz (atS φ c₀ a (fun b : Fin a => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b)) L p :=
    fun a ha => pl_of_stableLipAt φ (hφS a ha)
  have hψP : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ),
      PseudoLipschitz (atS ψ c₀ b (fun b' : Fin b => momStar mat tr σ (atS φ c₀) (atS ψ c₀) K b')) L p :=
    fun b hb => pl_of_stableLipAt ψ (hψS b hb)
  obtain ⟨hcl, hm⟩ := scalar_close_I mat tr σ hI hc hφS hψS
  refine ⟨fun f L hf ε hε => ?_, fun b hb => hm b hb⟩
  have hG := good_frozen_I mat tr σ hI hφP hψP (le_refl K)
  have hΔ := (CvI.finset_sum hI Finset.univ fun s _ => hcl s).congr_lim (c' := 0) (by simp)
  have hS := (frozen_weights_I mat tr σ hI hφP hψP (le_refl K)).2
  have hZ := ((((CvI.const (μ := fun n => matsLaw M n) hI (L ^ 2)).mul hI
    ((CvI.const hI 3).mul hI (((CvI.const hI 1).add hI ((CvI.const hI 4).mul hI hS)).add hI hΔ))).mul hI hΔ)).sqrt hI
  have hdiff : CvI I (fun n => matsLaw M n) (fun n Ws =>
      (∑ i, f (gvarsT mat tr (xS σ φ ψ c) n K Ws i)) / n
        - (∑ i, f (gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n K Ws i)) / n) 0 :=
    CvI.zero_of_abs_le hI (hZ.congr_lim (by simp)) fun n Ws =>
      Real.abs_le_sqrt (avg_diff_sq_le
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ c₀) (atS ψ c₀) K) (atS ψ c₀)) n K Ws)
        (gvarsT mat tr (xS σ φ ψ c) n K Ws) hf)
  exact (CvI.congr (fun n Ws => sub_add_cancel _ _) ((hdiff.add hI (hG.2 f L 1 hf)).congr_lim (zero_add _))) ε hε

end Program

/-- **Master theorem with width-dependent scalars, no rank hypothesis, bad events in every rate ideal and a.s.** -/
theorem netsor_initial_scalars : TensorEngine.netsor_initial_scalars_identity := by
  intro M r mat tr σ φ ψ c c₀ K hc hφ hψ
  refine ⟨fun I hI => scalar_master_I mat tr σ hI hc hφ hψ, fun P W hW hlaw => ?_⟩
  obtain ⟨h1, h2⟩ := scalar_master_I mat tr σ rateIdeal_invSqRate hc hφ hψ
  exact ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => matsLaw M n) (h1 f L hf) P W hW hlaw,
    ae_all_tendsto_of_invSq (K := K) (μ := fun n => matsLaw M n) h2 P W hW hlaw⟩

end TensorEngine.ProgramsAS
