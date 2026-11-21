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

private theorem joint_init {a k : ℕ} {f : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (hf : Joint f) :
    Joint (fun (m : Fin (a + 1) → ℝ) u => f (Fin.init m) u) := by
  obtain ⟨L, p, hpl⟩ := hf
  -- Keep the first a scalars and every row coordinate in the stacked vector.
  let keep : Fin (a + k) → Fin ((a + 1) + k) :=
    Fin.append (fun i : Fin a => Fin.castAdd k i.castSucc) (Fin.natAdd (a + 1))
  have hp : GenX.Plx (fun x : Fin ((a + 1) + k) → ℝ => stacked f (fun j => x (keep j))) :=
    LocPL.comp_pl hpl (F := fun j (_ : ℝ) x => x (keep j)) (fun j => GenX.plx_coord (keep j))
  simpa only [Joint, stacked, keep, Fin.append_left, Fin.append_right, Fin.init] using hp.pl

/-- A Moment uses an earlier scalar coordinate or its defining kernel, independently of the supplied last value. -/
theorem moment_as_test (b : Fin (K + 1)) (hψ : Joint (P.ψ K)) :
    ∃ h : Test r d K, Joint h ∧
      (∀ n c s (q : Draw M d n), P.momentAt K c q b = P.evalWith h c s q) ∧
      ∀ c s, P.starMoment μ S K c b = P.limitWith μ S h c s := by
  refine Fin.lastCases ?_ (fun j => ?_) b
  · -- The terminal kernel reads exactly the scalar prefix preceding its own Moment.
    let h : Test r d K := fun m u => P.ψ K (Fin.init m) u
    refine ⟨h, joint_init hψ, ?_, ?_⟩
    · intro n c s q
      simpa only [Program.evalWith, h, Fin.append_snoc, Fin.init_snoc, Fin.val_last,
        dif_pos (le_refl K), Fin.castLE_refl, fixed] using
        (IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows K c q) K)
    · intro c s
      let A := CFC.sqrt S
      let θ := IV.thetaV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ A K (d + K)
      -- The encoded coefficient at d + j stores the population Moment at j.
      have hm (j : Fin K) : eg (fun t : Fin (d + K) => GenX.pg θ 4 t t) (d + j) =
          P.starMoment μ S K c j := by
        have hj : d + (j : ℕ) < d + K := Nat.add_lt_add_left j.isLt d
        rw [eg, dif_pos hj]
        exact GenX.pg_star4_eq (IV.encMat P.matIndex d) (IV.encTr P.tr d) (IV.encSig P.σ d)
          (IV.encPhi μ A (fixed P.input c)) (IV.encPsi μ A (fixed P.ψ c)) (K := d + K) hj
      -- ZMoment integrates the same kernel on the decoded row at horizon K.
      simp only [Program.limitWith, h, Fin.append_snoc, Fin.init_snoc, Fin.val_last]
      change IV.momLimV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ A K K = _
      rw [IV.momLimV]
      refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
      rw [IV.encPsi_add]
      exact congrArg (fun m : Fin K → ℝ => fixed P.ψ c K m (P.limitRow μ S K c ξ)) (funext hm)
  · -- An earlier Moment is already available at the same scalar coordinate in every row.
    let h : Test r d K := fun m _ => m (Fin.natAdd r j.castSucc)
    refine ⟨h, ⟨1, 0, pseudoLipschitz_coord (Fin.castAdd (d + K) (Fin.natAdd r j.castSucc))⟩, ?_, ?_⟩
    · intro n c s q
      by_cases hn : n = 0
      · -- At width zero the defining average of the earlier Moment also divides by zero.
        subst n
        simpa only [Program.evalWith, dif_pos j.isLt.le, Nat.cast_zero, div_zero] using
          (IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows K c q) j)
      · simp only [Program.evalWith, h, Fin.append_right, Fin.snoc_castSucc, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact (mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn : (n : ℝ) ≠ 0)).symm
    · intro c s
      simp only [Program.limitWith, h, Fin.append_right, Fin.snoc_castSucc, integral_const,
        probReal_univ, one_smul]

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

/-- The compact-cube estimate concerns only the Gaussian draw, so it passes through the IV law. -/
theorem iv_readout_uniform (hφ : ∀ k < K, Joint (P.input k)) (hψ : ∀ b ≤ K, Joint (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) :
    UniformLimit (fun n => IV.ivLaw M n μ S) (fun _ c q => P.eval o c q) (P.limit μ S o) := by
  obtain ⟨h, hh, he, hl⟩ := readout_as_test P μ S o ho (hψ K le_rfl)
  suffices hcube : UniformLimit (fun n => IV.ivLaw M n μ S)
      (fun _ c q => P.evalWith h c (P.momentAt K c q K) q)
      (fun c => P.limitWith μ S h c (P.starMoment μ S K c K)) by
    simpa only [he, hl] using hcube
  sorry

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
