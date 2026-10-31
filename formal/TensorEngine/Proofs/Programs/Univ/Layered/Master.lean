/- Universality of the master theorem for layered programs (task 41): `netsor_layered_univ`. For iid standardised
   sub-Gaussian entries, every layered NETSOR program (matrix reuse, any batch) with pseudo-Lipschitz nonlinearities has
   the same limit as under Gaussian entries, for pseudo-Lipschitz test functions of every degree.

   Strong induction on the number of instructions K. The last block (the uses of the last matrix m) is split off
   (`exists_block`, `Decomp`): given the statement for the K0 earlier instructions, `step_smooth` (conditional LLN over
   the rows, Lindeberg replacement by Gaussian weights, Gaussian interpolation of the covariance, see `Block`) gives the
   limit for C³ compactly supported tests; the same step run under Gaussian entries (where the master theorem holds)
   identifies the limit; row moments are tight (`Tail`); and `cvp_pl_of_smooth` extends to pseudo-Lipschitz tests. -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.Layered.Step
import TensorEngine.Proofs.Programs.Univ.Layered.Ref
import TensorEngine.Proofs.Programs.Univ.Layered.Tail
import TensorEngine.Proofs.Programs.Univ.Layered.Extend

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {μ : Measure ℝ} {K0 B : ℕ}
  {m : Fin M}

instance iidLaw_isProbabilityMeasure (μ : Measure ℝ) [IsProbabilityMeasure μ] (M n : ℕ) :
    IsProbabilityMeasure (iidLaw μ M n) := by
  unfold iidLaw
  infer_instance

/-- A C³ function with compact support is pseudo-Lipschitz of degree 0. -/
lemma pl_of_smooth {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    ∃ L : ℝ, PseudoLipschitz ψ L 0 := by
  obtain ⟨C1, h1⟩ := (hψ.continuous_fderiv (by norm_num)).bounded_above_of_compact_support (hsupp.fderiv ℝ)
  refine ⟨C1, fun u u' => ?_⟩
  have := convex_univ.norm_image_sub_le_of_norm_fderiv_le (f := ψ) (fun x _ => hψ.differentiable (by norm_num) x)
    (fun x _ => h1 x) (Set.mem_univ u') (Set.mem_univ u)
  simpa [Real.norm_eq_abs, mul_comm] using this

/-- Limits in probability are unique. -/
lemma cvp_unique_lim {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (P n)] {X : ∀ n, Ω n → ℝ} {c d : ℝ} (hc : CvP P X c) (hd : CvP P X d) : c = d := by
  by_contra hne
  have hε : 0 < |c - d| / 2 := half_pos (abs_pos.2 (sub_ne_zero.2 hne))
  refine CvP.false_of_cover (hc _ hε) (hd _ hε) fun n ω => ?_
  by_contra hω
  simp only [Set.mem_ofPred_eq, not_or, not_le] at hω
  have := abs_sub_le c (X n ω) d
  linarith [abs_lt.1 hω.1, abs_lt.1 hω.2, abs_sub_comm c (X n ω)]

/-- **Smooth tests at the last block.** The step limit is identified with the limit under Gaussian entries. -/
theorem smooth_level (hμ : Std μ) (hsub : SubG μ) (hB : IsBlock mat φ K0 B m)
    (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (hIH : PrefixCvP mat σ φ μ K0)
    {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    CvP (iidLaw μ M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n)
      (∫ ξ, ψ (mv (limStage mat σ φ (K0 + B)) ξ) ∂stdPi (K0 + B)) := by
  have hG : PrefixCvP mat σ φ (gaussianReal 0 1) K0 := fun {ψ0 L p} hu ε hε =>
    netsor_master_reuse_free mat σ φ hφ K0 ψ0 L p hu ε hε
  obtain ⟨n', Xs, hXs⟩ := exists_ref (mat := mat) (σ := σ) (K0 := K0) (B := B) hφ
  have h1 := step_smooth std_gaussian subG_gaussian hB hφ hG Xs hXs hψ hsupp (M := M)
  obtain ⟨L, hL⟩ := pl_of_smooth hψ hsupp
  have h2 : CvP (iidLaw (gaussianReal 0 1) M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n)
      (∫ ξ, ψ (mv (limStage mat σ φ (K0 + B)) ξ) ∂stdPi (K0 + B)) := fun ε hε =>
    netsor_master_reuse_free mat σ φ hφ (K0 + B) ψ L 0 hL ε hε
  have := std_gaussian.prob
  exact CvP.congr_lim (cvp_unique_lim (P := iidLaw (gaussianReal 0 1) M) h1 h2)
    (step_smooth hμ hsub hB hφ hIH Xs hXs hψ hsupp)


lemma pow_add_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (q : ℕ) : (x + y) ^ q ≤ 2 ^ q * (x ^ q + y ^ q) := by
  rcases le_total x y with h | h
  · calc (x + y) ^ q ≤ (2 * y) ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
      _ = 2 ^ q * y ^ q := mul_pow _ _ _
      _ ≤ _ := by gcongr; exact le_add_of_nonneg_left (by positivity)
  · calc (x + y) ^ q ≤ (2 * x) ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
      _ = 2 ^ q * x ^ q := mul_pow _ _ _
      _ ≤ _ := by gcongr; exact le_add_of_nonneg_right (by positivity)

lemma pow_one_add_norm_append_le {K0 B : ℕ} (r : Fin K0 → ℝ) (s : Fin B → ℝ) (q : ℕ) :
    (1 + ‖Fin.append r s‖) ^ q ≤ 2 ^ q * ((1 + ‖r‖) ^ q + (1 + ‖s‖) ^ q) := by
  have h1 : 1 + ‖Fin.append r s‖ ≤ (1 + ‖r‖) + (1 + ‖s‖) := by
    have := norm_append_le r s
    have := max_le_add_of_nonneg (norm_nonneg r) (norm_nonneg s)
    linarith
  exact (pow_le_pow_left₀ (by positivity) h1 q).trans (pow_add_le (by positivity) (by positivity) q)

lemma tight_prod_snd {Ω₁ Ω₂ : ℕ → Type*} [∀ n, MeasurableSpace (Ω₁ n)] [∀ n, MeasurableSpace (Ω₂ n)]
    {μ₁ : ∀ n, Measure (Ω₁ n)} [∀ n, IsProbabilityMeasure (μ₁ n)] {μ₂ : ∀ n, Measure (Ω₂ n)}
    [∀ n, SFinite (μ₂ n)] {Y : ∀ n, Ω₂ n → ℝ} (h : Tight μ₂ Y) :
    Tight (fun n => (μ₁ n).prod (μ₂ n)) (fun n q => Y n q.2) := by
  intro δ hδ
  obtain ⟨b, hb⟩ := h δ hδ
  refine ⟨b, hb.mono fun n hn => le_of_eq_of_le ?_ hn⟩
  have : {q : Ω₁ n × Ω₂ n | b < Y n q.2} = Set.univ ×ˢ {ω | b < Y n ω} := by
    ext q
    simp
  rw [this, Measure.prod_prod, measure_univ, one_mul]

lemma tight_split {μ : Measure ℝ} [IsProbabilityMeasure μ] {Y : ∀ n, (Fin n → Fin n → ℝ) × (Rest M n m → ℝ) → ℝ}
    (h : Tight (fun n => (blockLaw μ n).prod (restLaw μ M n m)) Y) :
    Tight (iidLaw μ M) (fun n Ws => Y n (splitEquiv m Ws)) := by
  intro δ hδ
  obtain ⟨b, hb⟩ := h δ hδ
  refine ⟨b, hb.mono fun n hn => le_trans ?_ hn⟩
  have := Measure.le_map_apply (μ := iidLaw μ M n) (splitEquiv m).measurable.aemeasurable {q | b < Y n q}
  rwa [(measurePreserving_split μ m).map_eq] at this


/-- **Tight row moments at the last block.** -/
theorem tight_level (hμ : Std μ) (hsub : SubG μ) (hB : IsBlock mat φ K0 B m)
    (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (hIH : PrefixCvP mat σ φ μ K0) (q : ℕ) :
    Tight (iidLaw μ M) (fun n Ws => (∑ i, (1 + ‖gvarsR mat σ φ n (K0 + B) Ws i‖) ^ q) / n) := by
  have hμp := hμ.prob
  have hφm : ∀ k, Measurable (φ k) := fun k =>
    (hφ k).elim fun L h => h.elim fun p hp => hp.continuous.measurable
  obtain ⟨G, qg, hG, hGq⟩ := exists_inpFn_growth (σ := σ) hφ K0 B
  set P : ∀ n, Measure (Rest M n m → ℝ) := fun n => restLaw μ M n m with hP
  set pre : ∀ n, (Rest M n m → ℝ) → Fin n → (Fin K0 → ℝ) :=
    fun n ω i => gvarsR mat σ φ n K0 (join m 0 ω) i with hpre
  set X : ∀ n, (Rest M n m → ℝ) → Fin n → Fin B → ℝ :=
    fun n ω => inpX mat σ φ K0 B n (join m 0 ω) with hX
  have hX_m : ∀ n, Measurable (X n) := fun n => by
    refine measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun b => ?_
    simp only [hX, inpX]
    exact measurable_const.mul ((hφm _).comp ((measurable_pi_apply j).comp
      ((measurable_gvarsR mat σ hφm (K0 + b)).comp (measurable_join0 n))))
  -- the prefix average of (1 + ‖R‖)^q
  have hA : Tight P (fun n ω => (∑ i, (1 + ‖pre n ω i‖) ^ q) / n) := by
    have := cvp_tight (restIH_of hμ hB hIH (Limits.pseudoLipschitz_one_add_norm_pow (k := K0) q))
    refine Tight.mono (Eventually.of_forall fun n ω => ?_) this
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    exact pow_le_pow_right₀ (by linarith [norm_nonneg (pre n ω i)]) (Nat.le_succ q)
  -- the second moments of the block inputs
  have hV : Tight P (fun n ω => ∑ j, ‖X n ω j‖ ^ 2) := by
    have := (cvp_tight (restIH_of hμ hB hIH
      (Limits.pseudoLipschitz_one_add_norm_pow (k := K0) (2 * qg)))).const_mul (sq_nonneg ((B : ℝ) * G))
    exact Tight.mono (Eventually.of_forall fun n ω => sq_le hB hG hGq n (join m 0 ω)) this
  have hZ := tight_rows hμ hsub hX_m hV q
  have hAQ := tight_prod_snd (μ₁ := fun n => blockLaw μ n) hA
  have hQ : Tight (fun n => (blockLaw μ n).prod (P n)) (fun n qq =>
      (∑ i, (1 + ‖Fin.append (pre n qq.2 i) (rowS (X n qq.2) (qq.1 i))‖) ^ q) / n) := by
    refine Tight.mono (Eventually.of_forall fun n qq => ?_) ((hAQ.add hZ).const_mul (by positivity : (0 : ℝ) ≤ 2 ^ q))
    rw [← add_div, ← Finset.sum_add_distrib, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      have := pow_one_add_norm_append_le (pre n qq.2 i) (rowS (X n qq.2) (qq.1 i)) q
      simpa using this
  have := tight_split (m := m) hQ
  refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) this
  have hW : join m (splitEquiv m Ws).1 (splitEquiv m Ws).2 = Ws := by
    have := (splitEquiv m).symm_apply_apply Ws
    rw [← this, ← splitEquiv_symm_apply, Prod.mk.eta]
    simp
  show (∑ i, (1 + ‖gvarsR mat σ φ n (K0 + B) Ws i‖) ^ q) / n = _
  conv_lhs => rw [← hW]
  simp only [gvarsR_block hB, hpre, hX]


/-- The last block of a layered program whose instructions are sorted by matrix: the uses of the last matrix. -/
lemma exists_block {K : ℕ} (hK : 0 < K) (hL : Layered mat φ K)
    (hmono : ∀ s k, s ≤ k → k < K → mat s ≤ mat k) :
    ∃ (K0 B : ℕ) (m : Fin M), K = K0 + B ∧ 0 < B ∧ IsBlock mat φ K0 B m := by
  classical
  have hex : ∃ k, mat k = mat (K - 1) := ⟨K - 1, rfl⟩
  have hspec : mat (Nat.find hex) = mat (K - 1) := Nat.find_spec hex
  have hle : Nat.find hex ≤ K - 1 := Nat.find_min' hex rfl
  refine ⟨Nat.find hex, K - Nat.find hex, mat (K - 1), by omega, by omega, ⟨?_, fun b => ?_, fun s hs => ?_⟩⟩
  · rw [show Nat.find hex + (K - Nat.find hex) = K by omega]
    exact hL
  · have hb := b.isLt
    have h1 := hmono (Nat.find hex) (Nat.find hex + b) (by omega) (by omega)
    have h2 := hmono (Nat.find hex + b) (K - 1) (by omega) (by omega)
    exact le_antisymm h2 (hspec.symm.le.trans h1)
  · exact lt_of_le_of_ne (hmono s (K - 1) (by omega) (by omega)) (Nat.find_min hex hs)

/-- **The induction.** -/
theorem univ_prefix (hμ : Std μ) (hsub : SubG μ) (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) :
    ∀ K, Layered mat φ K → (∀ s k, s ≤ k → k < K → mat s ≤ mat k) → PrefixCvP mat σ φ μ K := by
  intro K
  induction K using Nat.strong_induction_on with
  | _ K ih =>
  intro hL hmono
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · intro ψ L p hψ
    have hc : ∫ ξ, ψ (mv (limStage mat σ φ 0) ξ) ∂stdPi 0 = ψ Fin.elim0 := by
      have : ∀ ξ : Fin 0 → ℝ, ψ (mv (limStage mat σ φ 0) ξ) = ψ Fin.elim0 := fun ξ =>
        congrArg ψ (Subsingleton.elim _ _)
      have hp : IsProbabilityMeasure (stdPi 0) := by
        unfold stdPi
        infer_instance
      simp [this]
    refine CvP.of_le (fun _ _ => 0) (fun _ _ => tendsto_const_nhds) fun ε hε => ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    have hempty : {Ws : Idx M n → ℝ | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n 0 Ws i)) / n - ψ Fin.elim0|} = ∅ := by
      ext Ws
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      have : (∑ i : Fin n, ψ (gvarsR mat σ φ n 0 Ws i)) / n = ψ Fin.elim0 := by
        have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
        have : ∀ i : Fin n, ψ (gvarsR mat σ φ n 0 Ws i) = ψ Fin.elim0 := fun i => congrArg ψ (Subsingleton.elim _ _)
        simp [this, hn']
      rw [this, sub_self, abs_zero]
      exact hε
    rw [hc, hempty, measure_empty]
  · obtain ⟨K0, B, m, rfl, hB, hblk⟩ := exists_block hK hL hmono
    have hIH : PrefixCvP mat σ φ μ K0 :=
      ih K0 (by omega) (hL.mono (Nat.le_add_right _ _)) fun s k hs hk => hmono s k hs (by omega)
    intro ψ L p hψ
    have hZ : Measurable (mv (limStage mat σ φ (K0 + B))) := (continuous_mv _).measurable
    have hρ : ∀ q : ℕ, Integrable (fun ξ : Fin (K0 + B) → ℝ => (1 + ‖mv (limStage mat σ φ (K0 + B)) ξ‖) ^ q)
        (stdPi (K0 + B)) := fun q => by
      set A := ∑ a, ∑ b, |limStage mat σ φ (K0 + B) a b|
      refine integrable_stdPi_of_growth (C := max 1 A ^ q) (r := q)
        ((continuous_const.add (continuous_norm.comp (continuous_mv _))).pow q).aestronglyMeasurable fun ξ => ?_
      rw [abs_of_nonneg (by positivity), ← mul_pow]
      refine pow_le_pow_left₀ (by positivity) ?_ q
      have := norm_mv_le (limStage mat σ φ (K0 + B)) ξ
      have h1 := le_max_left 1 A
      have h2 := le_max_right 1 A
      nlinarith [norm_nonneg ξ, norm_nonneg (mv (limStage mat σ φ (K0 + B)) ξ)]
    exact cvp_pl_of_smooth (P := iidLaw μ M) hZ hρ (fun n Ws i => gvarsR mat σ φ n (K0 + B) Ws i)
      (fun q => tight_level hμ hsub hblk hφ hIH q)
      (fun g hg3 hgs => smooth_level hμ hsub hblk hφ hIH hg3 hgs) hψ

/-- **Universality of the master theorem for layered programs.** -/
theorem netsor_layered_univ (hμ : Std μ) (hsub : SubG μ) {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) (hL : Layered mat φ K)
    (hmono : ∀ s k, s ≤ k → k < K → mat s ≤ mat k) (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p)
    (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => iidLaw μ M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n K Ws i)) / n
        - ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) :=
  univ_prefix hμ hsub hφ K hL hmono hψ ε hε


/-- The batch feed-forward programs of `Layered/Defs` list their instructions sorted by matrix. -/
lemma blockMat_mono {L B : ℕ} [NeZero L] {K : ℕ} (hK : K ≤ L * B) :
    ∀ s k, s ≤ k → k < K → blockMat L B s ≤ blockMat L B k := by
  intro s k hsk hk
  have h1 : s / B < L := Nat.div_lt_of_lt_mul (by rw [mul_comm]; omega)
  have h2 : k / B < L := Nat.div_lt_of_lt_mul (by rw [mul_comm]; omega)
  simp only [blockMat, Fin.le_def, Fin.val_ofNat, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
  exact Nat.div_le_div_right hsk

end TensorEngine.Programs.Univ
