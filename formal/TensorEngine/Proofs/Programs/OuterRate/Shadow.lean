import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.Programs.OuterRate.Program

open MeasureTheory

open TensorEngine.Programs.GenX (psi0)

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {I : TailIdeal}

private lemma gaussian_mean_rootRate_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ}
    (hf : Continuous f) {C : ℝ} {q : ℕ} (hg : ∀ u, |f u| ≤ C * (1 + ‖u‖) ^ q) :
    RootRate I (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, f (E i)) / n - ∫ u, f u ∂(stdPi k) := by
  apply rootRate_of_even_moments
  intro p hp
  -- The iid estimate supplies integrability and the same numerator at every positive width.
  exact ⟨(2 * p : ℝ) ^ (2 * p) * (∫ u, |f u - ∫ v, f v ∂(stdPi k)| ^ (2 * p) ∂(stdPi k)),
    fun n hn => Rate.iid_mean_even_moment (stdPi k) hp hn
      (memLp_stdPi_of_growth (by positivity) hf.measurable hg)⟩

/-- Allowance 1/2 gives a fixed threshold. -/
private lemma fixed {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → ℝ} (h : RootRate I μ X) {r : ℝ} (hr : 0 < r) :
    I.rate fun m => μ (m + 1) {ω | r ≤ |X (m + 1) ω|} := by
  simpa only [neg_add_cancel, Real.rpow_zero, mul_one] using h (1 / 2) (by norm_num) r hr

/-- The linear bound at the limiting pair controls every moving threshold. -/
private def rootMode (I : TailIdeal) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) : Rate.CvMode Ω where
  Cv X x := RootRate I μ fun n ω => X n ω - x
  Small A := I.rate fun m => μ (m + 1) (A (m + 1))
  const c := by simpa only [sub_self] using rootRate_zero I μ
  zero {X} hz := by
    intro ε _ δ hδ
    refine I.ideal.subset (μ := fun m => μ (m + 1)) (fun m ω hω => ?_) hz
    intro he
    change δ * _ ≤ |X (m + 1) ω - 0| at hω
    rw [he, sub_self, abs_zero] at hω
    exact (not_le_of_gt (by positivity)) hω
  comp₂ {X Y a b} hx hy f hf := by
    obtain ⟨C, hC, hnear⟩ := Asymptotics.isBigO_iff'.mp hf.isBigO_sub
    obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.mp hnear
    intro ε hε δ hδ
    let ν (m : ℕ) := μ (m + 1)
    have hI := I.ideal.toRateClosed
    have hd := div_pos hδ hC
    refine hI.subset (μ := ν) (fun m ω hω => ?_)
      (hI.union (μ := ν) (hI.union (μ := ν) (fixed hx hr) (fixed hy hr))
        (hI.union (μ := ν) (hx ε hε _ hd) (hy ε hε _ hd)))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
    let z := (X (m + 1) ω, Y (m + 1) ω)
    have hdist : dist z (a, b) < r := by
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
      exact max_lt hc.1.1 hc.1.2
    have h := hball hdist
    rw [Real.norm_eq_abs, Prod.norm_def, Prod.fst_sub, Prod.snd_sub, Real.norm_eq_abs, Real.norm_eq_abs] at h
    have ht := h.trans_lt (mul_lt_mul_of_pos_left (max_lt hc.2.1 hc.2.2) hC)
    rw [← mul_assoc, mul_div_cancel₀ _ hC.ne'] at ht
    exact (not_le.mpr ht) hω

private theorem rootRate_norm_parGM {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {k : ℕ} {θ : ∀ n, Ω n → GenX.ParG k} {θs : GenX.ParG k}
    (h : ∀ s t q, RootRate I μ fun n ω => θ n ω s t q - θs s t q) :
    RootRate I μ fun n ω => ‖θ n ω - θs‖ := by
  intro ε hε δ hδ
  simp only [abs_norm]
  exact I.ideal.norm_parGM (μ := fun m => μ (m + 1)) (θ := fun m => θ (m + 1)) (θ₀ := θs)
    (d := fun m => δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε)) (fun _ => by positivity)
    (fun s t q => h s t q ε hε δ hδ)

/-- A fixed polynomial row multiplier controls a local change of parameter. -/
private lemma locPL_weight {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t) :
    ∃ w : (Fin k → ℝ) → ℝ, LocPL (fun (_ : ℝ) => w) 0 ∧
      ∀ p u, ‖p - t‖ ≤ 1 → |F p u - F t u| ≤ w u * ‖p - t‖ := by
  obtain ⟨L, q, hL, h⟩ := hF.abs
  refine ⟨fun u => L * 2 ^ q * (1 + ‖u‖) ^ (q + 1),
    (LocPL.const _).mul (LocPL.of_pl (Limits.pseudoLipschitz_one_add_norm_pow q)), ?_⟩
  intro p u hp
  have hb := h p t u u hp (by simp)
  simp only [sub_self, norm_zero, add_zero] at hb
  refine hb.trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
  calc L * (1 + ‖u‖ + ‖u‖) ^ q ≤ L * (2 * (1 + ‖u‖)) ^ q :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) q) hL
    _ ≤ _ := by
      rw [mul_pow, ← mul_assoc]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by simp) (Nat.le_succ q)) (by positivity)

private lemma rootRate_of_dom {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Y : ∀ n, Ω n → ℝ} {B : ∀ n, Set (Ω n)} (hB : I.rate fun m => μ (m+1) (B (m+1)))
    (hY : RootRate I μ Y) (h : ∀ n ω, ω ∉ B n → |X n ω| ≤ Y n ω) : RootRate I μ X := by
  intro ε hε δ hδ
  let ν (m : ℕ) := μ (m+1)
  refine I.ideal.subset (μ := ν) (fun m ω hω => ?_)
    (I.ideal.union (μ := ν) hB (hY ε hε δ hδ))
  exact or_iff_not_imp_left.mpr fun hb => ((hω.trans (h _ ω hb)).trans (le_abs_self _))

/-- P74 (1), a locally PL Gaussian row average can read its own root-rate parameter. -/
theorem locPL_mean_rootRate {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t)
    {θ : ∀ n, Rows n k → T}
    (hθ : RootRate I (fun n => Limits.weightLaw n k) fun n E => ‖θ n E - t‖) :
    RootRate I (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, F (θ n E) (E i)) / n - ∫ ξ, F t ξ ∂(stdPi k) := by
  let μ (n : ℕ) := Limits.weightLaw n k
  let m := rootMode I μ
  let avg (f : (Fin k → ℝ) → ℝ) (n : ℕ) (E : Rows n k) := (∑ i, f (E i)) / n
  let c := ∫ u, F t u ∂(stdPi k)
  obtain ⟨_, _, hfixed⟩ := hF.pl_at
  have hfrozen : m.Cv (avg (F t)) c := gaussian_mean_rootRate_of_growth hfixed.continuous hfixed.growth
  obtain ⟨w, hw, hloc⟩ := locPL_weight hF
  obtain ⟨_, _, hw⟩ := hw.pl_at
  have hW : m.Cv (avg w) (∫ u, w u ∂(stdPi k)) := gaussian_mean_rootRate_of_growth hw.continuous hw.growth
  have herr : m.Cv (fun n E => ‖θ n E - t‖) 0 := by
    simpa only [m, rootMode, sub_zero] using hθ
  have hprod : RootRate I μ fun n E => avg w n E * ‖θ n E - t‖ := by
    simpa only [m, rootMode, mul_zero, sub_zero] using m.mul hW herr
  let Δ (n : ℕ) (E : Rows n k) := avg (F (θ n E)) n E - avg (F t) n E
  have hΔ : m.Cv Δ 0 := by
    change RootRate I μ fun n E => Δ n E - 0
    simp only [sub_zero]
    refine rootRate_of_dom (B := fun n => {E | 1 ≤ |‖θ n E - t‖|}) (fixed hθ one_pos) hprod ?_
    intro n E he
    have ht : ‖θ n E - t‖ ≤ 1 := (le_abs_self _).trans (lt_of_not_ge he).le
    have h (i : Fin n) : |F (θ n E) (E i) - F t (E i)| ≤ w (E i) * ‖θ n E - t‖ := hloc _ _ ht
    simpa only [Δ, avg, ← Finset.sum_mul, ← div_mul_eq_mul_div, sub_self, abs_zero, add_zero] using
      Rate.abs_avg_sub_le_add h (avg (F t) n E)
  have := m.comp₂ hΔ hfrozen (· + ·) (differentiableAt_fst.add differentiableAt_snd)
  simpa only [m, rootMode, Δ, avg, c, zero_add, sub_add_cancel] using this

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

abbrev parameterRate (I : TailIdeal) (K k : ℕ) :=
  RootRate I (fun n => Limits.weightLaw n k) fun _ E =>
    ‖GenX.thetaHatG mat tr σ φ psi0 K k E - GenX.thetaStarG mat tr σ φ psi0 K k‖

/-- A single slot of the new row in the exact conditional Gaussian simulation. -/
abbrev newSlotRate (I : TailIdeal) (K k : ℕ) (t : Fin (k + 1)) (q : Fin 5) :=
  RootRate I (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
    GenX.newRowHat mat tr σ φ psi0 K k
      (GenX.thetaHatG mat tr σ φ psi0 K k (initCol E)) E t q -
    GenX.newRowStar mat tr σ φ psi0 K k
      (GenX.thetaStarG mat tr σ φ psi0 K k) t q

private theorem rootRate_initCol {k : ℕ} {X : ∀ n, Rows n k → ℝ}
    (h : RootRate I (fun n => Limits.weightLaw n k) X) :
    RootRate I (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) := by
  intro ε hε δ hδ
  refine I.ideal.mono (fun m => ?_) (h ε hε δ hδ)
  -- The preimage bound also applies to tails without a measurability hypothesis.
  have ht := Measure.le_map_apply (μ := Limits.weightLaw (m + 1) (k + 1))
    (measurable_initCol (m + 1) k).aemeasurable
    {E | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |X (m + 1) E|}
  rw [weightLaw_map_initCol (m + 1) k] at ht
  exact ht

private theorem momentFree_rowPivot_null (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k u : ℕ} (hk : k < K) (hu : u ≤ k)
    (h0 : cholRec (cls mat tr)
      (GenX.gramG mat tr σ φ k (GenX.thetaStarG mat tr σ φ psi0 K k)) u u = 0) (n : ℕ) :
    Limits.weightLaw n (k + 1) {E |
      let θ := GenX.thetaHatG mat tr σ φ psi0 K k (initCol E)
      cholRec (cls mat tr) (GenX.empGramM σ φ θ
        (fun i => GenX.zG mat tr σ φ k θ (Fin.init (E i)))) u u ≠ 0} = 0 := by
  -- Restrict the limit Gram block to the stage where the pivot was introduced.
  rw [cholRec_congr (cls mat tr) u
    (fun a b ha hb => GenX.gramGM_stage mat tr σ hφ hu ha hb) u] at h0
  have hdeg := GenX.degMomentFree_of_momentFree mat tr σ φ psi0 hm K
  have hψ : GenX.JointPL psi0 := jointPL_psi0
  obtain ⟨β, hβ⟩ := GenX.exact_of_momentFree mat tr σ hφ hψ hdeg
    u (hu.trans_lt hk) h0
  -- At every width the executed inputs satisfy the exact linear relation.
  rw [GenX.rowPivot_measure_init mat tr σ hφ hψ hk.le hu]
  have he : {Ws : Idx M n → ℝ | GenX.empPivot mat tr σ φ psi0 n u Ws ≠ 0} = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro Ws hWs
    exact hWs (GenX.empPivot_eq_zero_of_rel mat tr σ φ psi0 Ws β (hβ n Ws))
  rw [he, measure_empty]

set_option maxHeartbeats 1000000 in
/-- The locally PL tests and moment-free pivots give all five new slots. -/
private lemma momentFree_newRow (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ I K k) :
    ∀ t q, newSlotRate mat tr σ φ I K k t q := by
  let θ (n : ℕ) (E : Rows n k) := GenX.thetaHatG mat tr σ φ psi0 K k E
  let θs := GenX.thetaStarG mat tr σ φ psi0 K k
  let T (n : ℕ) (E : Rows n (k+1)) := θ n (initCol E)
  let m := rootMode I (fun n => Limits.weightLaw n (k+1))
  let emp (F : GenX.ParG k → (Fin k → ℝ) → ℝ) (n : ℕ) (E : Rows n (k+1)) :=
    (∑ i, F (T n E) (Fin.init (E i))) / n
  let pop (F : GenX.ParG k → (Fin k → ℝ) → ℝ) := ∫ ξ, F θs ξ ∂(stdPi k)
  have avg {F : GenX.ParG k → (Fin k → ℝ) → ℝ} (hF : LocPL F θs) : m.Cv (emp F) (pop F) :=
    rootRate_initCol (X := fun n E => (∑ i, F (θ n E) (E i)) / n - pop F)
      (locPL_mean_rootRate (θ := θ) hF ih)
  let G (n : ℕ) (E : Rows n (k+1)) := GenX.empGramM σ φ (T n E)
    (fun i => GenX.zG mat tr σ φ k (T n E) (Fin.init (E i)))
  let S := GenX.gramG mat tr σ φ k θs
  have hp (u : ℕ) (hu : u ≤ k) :
      m.Pivot (fun n E => cholRec (cls mat tr) (G n E) u u) (cholRec (cls mat tr) S u u) := by
    refine or_iff_not_imp_left.mpr fun h => I.ideal.of_eq_zero fun n => ?_
    exact momentFree_rowPivot_null mat tr σ φ hφ hm hk hu (not_not.mp h) (n + 1)
  have hi := GenX.locPL_inp_zGM mat tr σ φ hφ θs
  have hL := m.chol (cls mat tr) G S (fun a b => avg ((hi a).mul (hi b))) k
    (fun u hu _ => hp u hu.le) (.inr (hp k le_rfl))
  let dir (u : ℕ) (p : GenX.ParG k) (e : Fin k → ℝ) := sg (GenX.stG mat tr σ φ k p e) 1 u
  have hS := GenX.locPL_stGM mat tr σ φ hφ k θs
  have hD (u : ℕ) : LocPL (dir u) θs := locPL_sg hS 1 u
  intro t q
  fin_cases q
  · exact hL t
  · change m.Cv (fun n E => if cls mat tr t = oppClass mat tr k then
      (∑ i, dir t (T n E) (Fin.init (E i)) * E i (Fin.last k)) / n else 0) 0
    by_cases ht : cls mat tr t = oppClass mat tr k
    · simp only [ite_eq_left ht]
      have hd := (hD t).comp_lip (g := id) rfl (fun _ _ => le_rfl)
        (r := fun e : Fin (k+1) → ℝ => Fin.init e) norm_init_sub_le norm_init_le
      have h := locPL_mean_rootRate (θ := T)
        (hd.mul (LocPL.of_pl (pseudoLipschitz_coord (Fin.last k))))
        (rootRate_initCol (X := fun n E => ‖θ n E - θs‖) ih)
      simp only [id_eq] at h
      rw [integral_init_mul_last (hD t).continuous_at₀.measurable] at h
      exact h
    · simpa only [ite_eq_right ht] using m.const 0
  · let row (p : GenX.ParG k) (e : Fin k → ℝ) :=
      GenX.aRow mat tr p (GenX.stG mat tr σ φ k p e) (eg e) t
    let F (p : GenX.ParG k) (e : Fin k → ℝ) :=
      row p e * GenX.inpM σ φ p k k (GenX.zG mat tr σ φ k p e)
    let D (u : Fin k) (p : GenX.ParG k) (e : Fin k → ℝ) := row p e * dir u p e
    let U (u : Fin k) (n : ℕ) (E : Rows n (k+1)) :=
      if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (G n E) k u * emp (D u) n E else 0
    let B (u : Fin k) := if cls mat tr u = cls mat tr k then cholRec (cls mat tr) S k u * pop (D u) else 0
    change m.Cv (fun n E => if cls mat tr t = oppClass mat tr k then emp F n E - ∑ u, U u n E else 0)
      (if cls mat tr t = oppClass mat tr k then pop F - ∑ u, B u else 0)
    by_cases ht : cls mat tr t = oppClass mat tr k
    · simp only [ite_eq_left ht]
      have ha : LocPL row θs :=
        GenX.locPL_aRowM mat tr (P := id) (fun q a b => GenX.locPL_pgM (m := k) θs q a b)
          hS (fun s => locPL_eg s) t
      refine m.sub (avg (ha.mul (hi k))) (m.sum (Z := U) (z := B) ?_)
      intro u
      by_cases hu : cls mat tr u = cls mat tr k
      · simp only [U, B, ite_eq_left hu]
        exact m.mul (hL u) (avg (ha.mul (hD u)))
      · simpa only [U, B, ite_eq_right hu] using m.const 0
    · simpa only [ite_eq_right ht] using m.const 0
  · change m.Cv (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
      (cholRec (cls mat tr) (G n E) k k)⁻¹ else 0)
      (if (t : ℕ) = k ∧ usedLater mat K k then (cholRec (cls mat tr) S k k)⁻¹ else 0)
    by_cases ht : (t : ℕ) = k ∧ usedLater mat K k
    · simpa only [ite_eq_left ht] using m.inv (hL k) (hp k le_rfl)
    · simpa only [ite_eq_right ht] using m.const 0
  · change m.Cv (fun n E => if (t : ℕ) = k then emp (fun _ _ => 0) n E else 0)
      (if (t : ℕ) = k then pop (fun _ _ => 0) else 0)
    simpa only [emp, pop, Finset.sum_const_zero, zero_div, integral_zero, ite_self] using m.const 0

/-- P74 §4, empirical parameters and their deterministic counterparts on the same innovations. -/
theorem momentFree_parameters_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    ∀ k, k ≤ K → parameterRate mat tr σ φ I K k := by
  let θ (k n : ℕ) (E : Rows n k) := GenX.thetaHatG mat tr σ φ psi0 K k E
  let θs := GenX.thetaStarG mat tr σ φ psi0 K
  have entries (k : ℕ) (hk : k ≤ K) : ∀ s t q, RootRate I (fun n => Limits.weightLaw n k)
      fun n E => θ k n E s t q - θs k s t q := by
    induction k with
    | zero => exact fun s => s.elim0
    | succ k ih =>
      have old := ih (Nat.le_of_succ_le hk)
      have hr := momentFree_newRow mat tr σ φ hφ hm hk
        (rootRate_norm_parGM (θ := θ k) (θs := θs k) old)
      intro s t q
      simp only [θ, θs, GenX.thetaHatG, GenX.thetaStarG]
      refine Fin.lastCases ?_ (fun a => ?_) s
      · simp only [GenX.growP_lastM]
        exact hr t q
      · refine Fin.lastCases ?_ (fun b => ?_) t
        · simpa only [GenX.growP_padM, sub_self] using rootRate_zero I (fun n => Limits.weightLaw n (k+1))
        · simp only [GenX.growP_oldM]
          exact rootRate_initCol (X := fun n E => θ k n E a b q - θs k a b q) (old a b q)
  exact fun k hk => rootRate_norm_parGM (θ := θ k) (θs := θs k) (entries k hk)

/-- P74 §4.5, the empirical and limiting row maps use the very same Gaussian row. -/
theorem resampled_trace_of_parameterRate (hφ : GenX.JointPL φ) (K : ℕ)
    (hθ : parameterRate mat tr σ φ I K K) :
    TraceRate I (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ psi0 K K) (E i)) := by
  classical
  let t := GenX.thetaStarG mat tr σ φ psi0 K K
  let θ (n : ℕ) (E : Rows n K) := GenX.thetaHatG mat tr σ φ psi0 K K E
  let err (n : ℕ) (E : Rows n K) := ‖θ n E - t‖
  let Z := GenX.zG mat tr σ φ K
  let gap (n : ℕ) (E : Rows n K) := traceDistance
    (fun i => Z (θ n E) (E i)) (fun i => Z t (E i))
  change RootRate I (fun n => Limits.weightLaw n K) err at hθ
  -- Each simulated column uses the same innovation as its limiting column.
  have hrow (n : ℕ) (E : Rows n K) : GenX.resGen mat tr (GenX.xM σ φ psi0) K E =
      fun i => Z (θ n E) (E i) := funext (GenX.resGenM_eq_rowmap mat tr σ φ psi0 K E)
  simp only [TraceRate, hrow]
  change RootRate I (fun n => Limits.weightLaw n K) gap
  choose w hw hloc using fun c : Fin K => locPL_weight (GenX.locPL_stGM mat tr σ φ hφ K t c 0)
  let W (u : Fin K → ℝ) := ∑ c, (w c u) ^ 2
  let avg (n : ℕ) (E : Rows n K) := (∑ i, W (E i)) / n
  let b := ∫ u, W u ∂(stdPi K)
  have hb : 0 ≤ b := integral_nonneg fun u => Finset.sum_nonneg fun c _ => sq_nonneg _
  have hW : LocPL (fun (_ : ℝ) u => W u) 0 := by
    simpa only [W, sq] using LocPL.finset_sum Finset.univ (F := fun c (_ : ℝ) u =>
      w c u * w c u) (fun c _ => (hw c).mul (hw c))
  obtain ⟨_, _, hpl⟩ := hW.pl_at
  let m := rootMode I (fun n => Limits.weightLaw n K)
  have havg : m.Cv avg b := gaussian_mean_rootRate_of_growth hpl.continuous hpl.growth
  have herr : m.Cv err 0 := by simpa only [m, rootMode, sub_zero] using hθ
  -- Adding one keeps the square root smooth even for an identically zero envelope.
  have hbound : RootRate I (fun n => Limits.weightLaw n K) fun n E => Real.sqrt (avg n E + 1) * err n E := by
    have hd : DifferentiableAt ℝ (fun z : ℝ × ℝ => z.1 + 1) (b, 0) := by fun_prop
    have h := m.comp₂ havg herr (fun a x => Real.sqrt (a + 1) * x)
      ((hd.sqrt (show b + 1 ≠ 0 by positivity)).mul differentiableAt_snd)
    simpa only [m, rootMode, mul_zero, sub_zero] using h
  refine rootRate_of_dom (B := fun n => {E | 1 ≤ |err n E|}) (fixed hθ one_pos) hbound ?_
  intro n E he
  have ht : err n E ≤ 1 := (le_abs_self _).trans (lt_of_not_ge he).le
  have hpt (c : Fin K) (u : Fin K → ℝ) :
      |Z (θ n E) u c - Z t u c| ≤ w c u * err n E := hloc c _ _ ht
  have ha : 0 ≤ avg n E := div_nonneg
    (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun c _ => sq_nonneg _) (Nat.cast_nonneg _)
  rw [abs_of_nonneg (show 0 ≤ gap n E from Real.sqrt_nonneg _)]
  apply Real.sqrt_le_iff.mpr
  refine ⟨mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _), ?_⟩
  calc
    _ = (∑ i, ∑ c, (Z (θ n E) (E i) c - Z t (E i) c) ^ 2) / n := by
      simp only [Stab.ms, ← Finset.sum_div]
      rw [Finset.sum_comm]
    _ ≤ (∑ i, W (E i) * err n E ^ 2) / n := by
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      simp only [W, Finset.sum_mul]
      refine Finset.sum_le_sum fun c _ => ?_
      simpa only [sq_abs, mul_pow] using
        pow_le_pow_left₀ (abs_nonneg _) (hpt c (E i)) 2
    _ = avg n E * err n E ^ 2 := by
      rw [← Finset.sum_mul]
      dsimp only [avg]
      ring
    _ ≤ (avg n E + 1) * err n E ^ 2 :=
      mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (sq_nonneg _)
    _ = (Real.sqrt (avg n E + 1) * err n E) ^ 2 := by rw [mul_pow, Real.sq_sqrt (by positivity : 0 ≤ avg n E + 1)]

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate I (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
