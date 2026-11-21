import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.NoRank.Initial.Uniform
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Proofs.Programs.K4

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

variable {M d r K : ℕ}

/-- The extra external scalar is reserved for the terminal test. -/
def encKernel (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K : ℕ) (init : ℝ)
    (f : (k : ℕ) → Kernel r d k) (a : ℕ) (x : Fin (r + 1) → ℝ) (m u : Fin a → ℝ) : ℝ :=
  if a < d then init else if a < d + K then IV.encPsi μ A (fixed f (Fin.init x)) a m u else 0

def encTest (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (h : Test r d K)
    (a : Fin ((r + 1) + (d + K)) → ℝ) (u : Fin (d + K) → ℝ) : ℝ :=
  let m := fun b : Fin K => a (Fin.natAdd (r + 1) (Fin.natAdd d b))
  let s := a (Fin.castAdd (d + K) (Fin.last r))
  h (Fin.append (fun i : Fin r => a (Fin.castAdd (d + K) i.castSucc)) (Fin.snoc m s)) (IV.encRow μ A u K)

/-- The encoding uses only affine row maps and coordinate selections in the scalar block. -/
theorem encoding_joint (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)
    (f : (k : ℕ) → Kernel r d k) (init : ℝ) (hf : ∀ k < K, Joint (f k))
    {h : Test r d K} (hh : Joint h) :
    ProgramsAS.JointPLS (encKernel μ A K init f) ∧
      ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (stacked (encTest μ A h)) L p := by
  sorry

variable (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

/-- Evaluate the terminal row test with a supplied value for its last Moment. -/
def Program.evalWith (h : Test r d K) {n : ℕ} (c : Fin r → ℝ) (s : ℝ) (q : Draw M d n) : ℝ :=
  let m := fun b : Fin K => P.momentAt K c q b
  (∑ i, h (Fin.append c (Fin.snoc m s)) (Fin.append (q.1 i) (P.rows K c q i))) / n

def Program.limitWith (h : Test r d K) (c : Fin r → ℝ) (s : ℝ) : ℝ :=
  let m := fun b : Fin K => P.starMoment μ S K c b
  ∫ ξ, h (Fin.append c (Fin.snoc m s)) (P.limitRow μ S K c ξ) ∂(stdPi (d + K))

private theorem snoc_moments (m : ℕ → ℝ) :
    Fin.snoc (α := fun _ => ℝ) (fun b : Fin K => m b) (m K) = fun b : Fin (K + 1) => m b :=
  Fin.snoc_init_self (q := fun b : Fin (K + 1) => m b)

/-- Substituting the realized Moment recovers the terminal Nonlin average at every width. -/
theorem eval_test_terminal (h : Test r d K) {n : ℕ} (c : Fin r → ℝ) (q : Draw M d n) :
    P.evalWith h c (P.momentAt K c q K) q = P.eval (.test h) c q := by
  simp only [Program.evalWith, Program.eval, snoc_moments (K := K) (P.momentAt K c q)]

/-- ZMoment supplies the last scalar to the same row function in the population. -/
theorem limit_test_terminal (h : Test r d K) (c : Fin r → ℝ) :
    P.limitWith μ S h c (P.starMoment μ S K c K) = P.limit μ S (.test h) c := by
  simp only [Program.limitWith, Program.limit, snoc_moments (K := K) (P.starMoment μ S K c)]

/-- Forgetting the virtual matrix preserves the full joint law of the user's vectors and matrices. -/
theorem ivLaw_dropMatrix (n : ℕ) :
    (IV.ivLaw (M + 1) n μ S).map (Prod.map id (IV.restr (M := M) (d := 1))) = IV.ivLaw M n μ S := by
  have hm : Measurable (IV.restr (M := M) (d := 1) (n := n)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd 1 i.1, i.2)
  have hw : (matsLaw (M + 1) n).map (IV.restr (d := 1)) = matsLaw M n := by
    apply stdG_map_comp (g := fun i : Idx M n => (Fin.castAdd 1 i.1, i.2))
    intro i j hij
    -- Project the embedded indices, then cancel the cast on the matrix coordinate.
    have hmat : Fin.castAdd 1 i.1 = Fin.castAdd 1 j.1 :=
      congrArg (fun x : Idx (M + 1) n => x.1) hij
    have hentry : i.2 = j.2 := congrArg (fun x : Idx (M + 1) n => x.2) hij
    exact Prod.ext (Fin.castAdd_injective M 1 hmat) hentry
  unfold IV.ivLaw IV.ivRow
  rw [← Measure.map_prod_map _ _ measurable_id hm, Measure.map_id, hw]

/-- Encoding commutes with both evaluators at fixed scalar values, including singular Gaussian inputs. -/
theorem encoded_test_eq (h : Test r d K) :
    let A := CFC.sqrt S
    let φ := encKernel μ A K 1 P.input
    let ψ := encKernel μ A K 0 P.ψ
    let H := encTest μ A h
    let mat := IV.encMat P.matIndex d
    let tr := IV.encTr P.tr d
    let σ := IV.encSig P.σ d
    (∀ n (c : Fin r → ℝ) (s : ℝ) (W : Idx ((M + 1) + d) n → ℝ),
      sampleAverage mat tr σ φ ψ (d + K) H n (Fin.snoc c s) W =
      P.evalWith h c s (IV.vOf μ A W, IV.restr (d := 1) (IV.restr (M := M + 1) W))) ∧
    ∀ c s, starAverage mat tr σ φ ψ (d + K) H (Fin.snoc c s) = P.limitWith μ S h c s := by
  sorry

/-- A Moment uses an earlier scalar coordinate or its defining kernel, independently of the supplied last value. -/
theorem moment_as_test (b : Fin (K + 1)) (hψ : Joint (P.ψ K)) :
    ∃ h : Test r d K, Joint h ∧
      (∀ n c s (q : Draw M d n), P.momentAt K c q b = P.evalWith h c s q) ∧
      ∀ c s, P.starMoment μ S K c b = P.limitWith μ S h c s := by
  sorry

/-- Readouts use the same extra scalar, evaluated by Moment in the sample and by ZMoment in the limit. -/
theorem readout_as_test (o : Readout r d K) (ho : o.Regular) (hψ : Joint (P.ψ K)) :
    ∃ h : Test r d K, Joint h ∧
      (∀ n c (q : Draw M d n), P.evalWith h c (P.momentAt K c q K) q = P.eval o c q) ∧
      ∀ c, P.limitWith μ S h c (P.starMoment μ S K c K) = P.limit μ S o c := by
  cases o with
  | test h => exact ⟨h, ho, fun _ c q => eval_test_terminal P h c q, limit_test_terminal P μ S h⟩
  | moment b =>
    obtain ⟨h, hh, he, hl⟩ := moment_as_test P μ S b hψ
    exact ⟨h, hh, fun n c q => (he n c (P.momentAt K c q K) q).symm,
      fun c => (hl c (P.starMoment μ S K c K)).symm⟩

/-- Regularity on the finite program gives joint continuity in the actual data and external parameters. -/
theorem continuous_eval (hφ : ∀ k < K, Joint (P.input k))
    (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) (n : ℕ) :
    Continuous fun x : (Fin r → ℝ) × Draw M d n => P.eval o x.1 x.2 := by
  sorry

/-- The zero slice supplies the last scalar on the same draw as the terminal test. -/
private theorem uniform_snoc_substitution {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    {ν : ∀ n, Measure (X n)} {U T : ∀ n, (Fin (r + 1) → ℝ) → X n → ℝ}
    {u t : (Fin (r + 1) → ℝ) → ℝ} (hU : UniformLimit ν U u) (hT : UniformLimit ν T t) :
    UniformLimit (r := r) ν (fun n c q => T n (Fin.snoc c (U n (Fin.snoc c 0) q)) q)
      (fun c => t (Fin.snoc c (u (Fin.snoc c 0)))) := by
  let m (c : Fin r → ℝ) := u (Fin.snoc c 0)
  let graph (c : Fin r → ℝ) : Fin (r + 1) → ℝ := Fin.snoc c (m c)
  have hm : Continuous m := hU.1.comp (Continuous.finSnoc (A := fun _ => ℝ) continuous_id continuous_const)
  have hg : Continuous graph := Continuous.finSnoc (A := fun _ => ℝ) continuous_id hm
  refine ⟨hT.1.comp hg, ?_⟩
  intro R hR ε hε
  -- A unit enlargement of a bound on the compact graph contains all sufficiently close substitutions.
  obtain ⟨B, hB, hbound⟩ :=
    ((isCompact_closedBall (0 : Fin r → ℝ) R).image hg).isBounded.exists_pos_norm_le
  have hcompact := isCompact_closedBall (0 : Fin (r + 1) → ℝ) (B + 1)
  obtain ⟨δ, hδ, hmod⟩ := Metric.uniformContinuousOn_iff_le.1
    (hcompact.uniformContinuousOn_of_continuous hT.1.continuousOn) (ε / 2) (half_pos hε)
  let η := min δ 1
  have hη : 0 < η := lt_min hδ one_pos
  -- Charge each bad draw to the scalar estimate or to the test estimate on the enlarged cube.
  refine Rate.rateIdeal_summableRate.mono (fun n => ?_) (Rate.rateIdeal_summableRate.add
    (hU.2 R hR η hη) (hT.2 (B + 1) (add_nonneg hB.le zero_le_one) (ε / 2) (half_pos hε)))
  refine (measure_mono ?_).trans (measure_union_le _ _)
  rintro q ⟨c, hc, hfail⟩
  let s := U n (Fin.snoc c 0) q
  by_cases hs : η < |s - m c|
  · left
    refine ⟨Fin.snoc c 0, ?_, hs⟩
    exact (Limits.norm_snoc_le c 0).trans (by simpa only [abs_zero, add_zero] using hc)
  right
  let y : Fin (r + 1) → ℝ := Fin.snoc c s
  have hgc : ‖graph c‖ ≤ B := hbound _ (Set.mem_image_of_mem graph (mem_closedBall_zero_iff.2 hc))
  -- Only the last coordinate moves, by at most the modulus and at most one.
  have hd : ‖y - graph c‖ ≤ η := (Limits.norm_snoc_sub_right c s (m c)).trans (le_of_not_gt hs)
  have hy : ‖y‖ ≤ B + 1 := (norm_le_norm_add_norm_sub' y (graph c)).trans
    (add_le_add hgc (hd.trans (min_le_right δ 1)))
  have hnear : dist y (graph c) ≤ δ := by simpa only [dist_eq_norm] using hd.trans (min_le_left δ 1)
  have hg' : graph c ∈ Metric.closedBall 0 (B + 1) :=
    mem_closedBall_zero_iff.2 (hgc.trans (le_add_of_nonneg_right zero_le_one))
  have hlim : |t y - t (graph c)| ≤ ε / 2 := by
    simpa only [Real.dist_eq] using hmod y (mem_closedBall_zero_iff.2 hy) (graph c) hg' hnear
  refine ⟨y, hy, lt_of_not_ge fun hsmall => ?_⟩
  apply (not_lt_of_ge ?_) hfail
  calc
    |T n y q - t (graph c)| ≤ |T n y q - t y| + |t y - t (graph c)| := abs_sub_le _ _ _
    _ ≤ ε / 2 + ε / 2 := add_le_add hsmall hlim
    _ = ε := add_halves ε

/-- The compact-cube estimate concerns only the Gaussian draw, so it passes through the IV law. -/
theorem iv_readout_uniform (hφ : ∀ k < K, Joint (P.input k)) (hψ : ∀ b ≤ K, Joint (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) :
    UniformLimit (fun n => IV.ivLaw M n μ S) (fun _ c q => P.eval o c q) (P.limit μ S o) := by
  obtain ⟨h, hh, he, hl⟩ := readout_as_test P μ S o ho (hψ K le_rfl)
  obtain ⟨g, hg, gm, gl⟩ := moment_as_test P μ S (Fin.last K) (hψ K le_rfl)
  let A := CFC.sqrt S
  let mat := IV.encMat P.matIndex d
  let tr := IV.encTr P.tr d
  let σ := IV.encSig P.σ d
  let φ := encKernel μ A K 1 P.input
  let ψ := encKernel μ A K 0 P.ψ
  let T (f : Test r d K) := sampleAverage mat tr σ φ ψ (d + K) (encTest μ A f)
  let t (f : Test r d K) := starAverage mat tr σ φ ψ (d + K) (encTest μ A f)
  let Q (n : ℕ) (W : Idx ((M + 1) + d) n → ℝ) : Draw M d n :=
    (IV.vOf μ A W, IV.restr (d := 1) (IV.restr (M := M + 1) W))
  -- Both tests see the same encoded matrices, with the extra scalar still free.
  have family (f : Test r d K) (hf : Joint f) : UniformLimit (matsLaw ((M + 1) + d)) (T f) (t f) := by
    obtain ⟨hφ', L, p, htest⟩ := encoding_joint μ A P.input 1 hφ hf
    have hψ' := (encoding_joint (K := K) μ A P.ψ 0 (fun k hk => hψ k hk.le) hf).1
    exact average_cube_complete mat tr σ φ ψ (d + K) (encTest μ A f) hφ' hψ' htest
  obtain ⟨ge, gz⟩ := encoded_test_eq P μ S g
  obtain ⟨te, tz⟩ := encoded_test_eq P μ S h
  -- The scalar test at zero returns the realized terminal Moment on this draw.
  have sample_eq (n : ℕ) (c : Fin r → ℝ) (W : Idx ((M + 1) + d) n → ℝ) :
      T h n (Fin.snoc c (T g n (Fin.snoc c 0) W)) W = P.eval o c (Q n W) := by
    have hm : T g n (Fin.snoc c 0) W = P.momentAt K c (Q n W) K :=
      (ge n c 0 W).trans (gm n c 0 (Q n W)).symm
    rw [hm]
    exact (te n c _ W).trans (he n c (Q n W))
  -- The identical substitution in the population supplies ZMoment.
  have limit_eq (c : Fin r → ℝ) : t h (Fin.snoc c (t g (Fin.snoc c 0))) = P.limit μ S o c := by
    have hm : t g (Fin.snoc c 0) = P.starMoment μ S K c K := (gz c 0).trans (gl c 0).symm
    rw [hm]
    exact (tz c _).trans (hl c)
  have hcube : UniformLimit (matsLaw ((M + 1) + d)) (fun n c W => P.eval o c (Q n W)) (P.limit μ S o) := by
    simpa only [sample_eq, limit_eq] using uniform_snoc_substitution (family g hg) (family h hh)
  refine ⟨hcube.1, ?_⟩
  intro R hR ε hε
  refine Rate.rateIdeal_summableRate.mono (fun n => le_of_eq ?_) (hcube.2 R hR ε hε)
  let E : Set (Draw M d n) := {q | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ ε < |P.eval o c q - P.limit μ S o c|}
  -- Each witness parameter gives an open neighborhood of the bad draw.
  have hE : MeasurableSet E := by
    apply IsOpen.measurableSet
    apply isOpen_iff_forall_mem_open.2
    rintro q ⟨c, hc, hq⟩
    have hcont : Continuous fun q' : Draw M d n => P.eval o c q' :=
      (continuous_eval P hφ (fun b hb => Or.inl (hψ b hb)) o ho n).comp (continuous_const.prodMk continuous_id)
    exact ⟨{q' : Draw M d n | ε < |P.eval o c q' - P.limit μ S o c|}, fun _ hx => ⟨c, hc, hx⟩,
      isOpen_lt continuous_const (hcont.sub continuous_const).abs, hq⟩
  -- Pull back the entire event through the virtual-matrix projection and then the Gaussian encoding.
  have hr : Measurable (IV.restr (M := M) (d := 1) (n := n)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd 1 i.1, i.2)
  have hd : Measurable (Prod.map (id : (Fin n → Fin d → ℝ) → _) (IV.restr (M := M) (d := 1) (n := n))) :=
    measurable_id.prodMap hr
  change IV.ivLaw M n μ S E = matsLaw ((M + 1) + d) n (Q n ⁻¹' E)
  rw [← ivLaw_dropMatrix (M := M) μ S n, Measure.map_apply hd hE]
  exact IV.ivLaw_apply μ S (hE.preimage hd)

/-- P68 R2 allows substitution on each good Gaussian path, at every rate of scalar convergence. -/
theorem pathLimits_joint {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Q : ∀ n, Ω → Draw M d n)
    (hQ : GaussianDraws ν μ S Q) (c₀ : Fin r → ℝ)
    (hφ : ∀ k < K, Joint (P.input k)) (hψ : ∀ b ≤ K, Joint (P.ψ b)) :
    PathLimits P μ S ν Q K c₀ := by
  intro o ho
  obtain ⟨ht, hbad⟩ := iv_readout_uniform P μ S hφ hψ o ho
  let R := ‖c₀‖ + 1
  have hR : 0 ≤ R := add_nonneg (norm_nonneg _) zero_le_one
  have hgood := fun j : ℕ => ProgramsAS.ae_eventually_of_summable
    (hbad R hR (1 / ((j : ℝ) + 1)) (by positivity)) ν Q hQ.measurable hQ.law
  filter_upwards [ae_all_iff.2 hgood] with ω hω
  intro c hc
  have hball : ∀ᶠ n in atTop, ‖c n‖ < R :=
    hc.norm.eventually (gt_mem_nhds (show ‖c₀‖ < R from lt_add_of_pos_right _ one_pos))
  have hlim := ht.continuousAt.tendsto.comp hc
  apply Metric.tendsto_atTop.2
  intro ε hε
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt (half_pos hε)
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hlim (ε / 2) (half_pos hε)
  apply eventually_atTop.1
  filter_upwards [hω j, hball, eventually_ge_atTop N] with n hn hcn hnN
  have he : |P.eval o (c n) (Q n ω) - P.limit μ S o (c n)| ≤ 1 / ((j : ℝ) + 1) :=
    le_of_not_gt fun h => hn ⟨c n, hcn.le, h⟩
  calc
    dist (P.eval o (c n) (Q n ω)) (P.limit μ S o c₀)
        ≤ dist (P.eval o (c n) (Q n ω)) (P.limit μ S o (c n)) +
          dist (P.limit μ S o (c n)) (P.limit μ S o c₀) := dist_triangle _ _ _
    _ < ε / 2 + ε / 2 := add_lt_add (by simpa only [Real.dist_eq] using he.trans_lt hj) (hN n hnN)
    _ = ε := add_halves ε

end TensorEngine.Programs.NoRank.Initial
