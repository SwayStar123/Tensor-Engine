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

private theorem joint_encoded_args {a t k : ℕ} (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)
    {g : (Fin a → ℝ) → (Fin (d + k) → ℝ) → ℝ} (hg : Joint g)
    {C : (Fin (t + (d + k)) → ℝ) → Fin a → ℝ} (hC : ∀ i, GenX.Plx fun v => C v i) :
    ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz
      (fun v => g (C v) (IV.encRow μ A (fun i => v (Fin.natAdd t i)) k)) L p := by
  obtain ⟨L, p, hpl⟩ := hg
  -- Compose the original stacked kernel with its scalar coordinates and decoded row.
  have hc := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
    (F := fun j _ v => Fin.append (C v) (IV.encRow μ A (fun i => v (Fin.natAdd t i)) k) j) fun j => by
      refine Fin.addCases (fun i => ?_) (fun i => ?_) j
      · -- Plx uses the constant real parameter at zero in this LocPL goal.
        simpa only [GenX.Plx, Fin.append_left] using hC i
      · simp only [Fin.append_right]
        obtain ⟨L', p', hi⟩ := (IV.plx_encRow_self μ A k i).pl
        exact LocPL.comp_pl hi (F := fun b _ v => v (Fin.natAdd t b)) fun b => GenX.plx_coord _
  simpa only [stacked, Fin.append_left, Fin.append_right] using hc.pl_at

/-- The encoding uses only affine row maps and coordinate selections in the scalar block. -/
theorem encoding_joint (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)
    (f : (k : ℕ) → Kernel r d k) (init : ℝ) (hf : ∀ k < K, Joint (f k))
    {h : Test r d K} (hh : Joint h) :
    ProgramsAS.JointPLS (encKernel μ A K init f) ∧
      ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (stacked (encTest μ A h)) L p := by
  constructor
  · intro a
    by_cases hpre : a < d
    · simpa only [ProgramsAS.joinS, encKernel, if_pos hpre] using
        (GenX.plx_const (m := (r + 1) + a + a) init).pl
    by_cases hrun : a < d + K
    · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.1 hpre)
      -- At stage d + k, keep the first r scalars and the k moments after the fresh prefix.
      simp only [ProgramsAS.joinS, encKernel, if_neg hpre, if_pos hrun, IV.encPsi_add, fixed]
      apply joint_encoded_args (t := (r + 1) + (d + k)) μ A (hf k (by omega))
      intro j
      refine Fin.addCases (fun i => ?_) (fun b => ?_) j
      · simp only [Fin.append_left, Fin.init]
        exact GenX.plx_coord _
      · simp only [Fin.append_right, eg, dif_pos (Nat.add_lt_add_left b.isLt d)]
        exact GenX.plx_coord _
    · simpa only [ProgramsAS.joinS, encKernel, if_neg hpre, if_neg hrun] using
        (GenX.plx_const (m := (r + 1) + a + a) 0).pl
  · -- The supplied scalar becomes the last moment coordinate of the terminal test.
    change ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun v =>
      encTest μ A h (fun j => v (Fin.castAdd (d + K) j))
        (fun i => v (Fin.natAdd ((r + 1) + (d + K)) i))) L p
    simp only [encTest]
    apply joint_encoded_args (t := (r + 1) + (d + K)) μ A hh
    intro j
    refine Fin.addCases (fun i => ?_) (fun b => ?_) j
    · simp only [Fin.append_left]
      exact GenX.plx_coord _
    · simp only [Fin.append_right]
      refine Fin.lastCases ?_ (fun i => ?_) b
      · simp only [Fin.snoc_last]
        exact GenX.plx_coord _
      · simp only [Fin.snoc_castSucc]
        exact GenX.plx_coord _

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

private theorem rows_restrict (c : Fin r → ℝ) {n : ℕ} (V : Fin n → Fin d → ℝ)
    (W : Idx (M + 1) n → ℝ) (k : ℕ) :
    IV.gvarsV P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) n V k W =
      P.rows k c (V, IV.restr (d := 1) W) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    funext i
    simp only [Program.rows, IV.gvarsV]
    rw [ih]
    cases hm : P.mat k with
    | none =>
      -- Both orientations apply the reserved block to the zero input.
      cases ht : P.tr k <;>
        simp [ht, IV.inpV, fixed, Program.input, hm, Ops.linear_apply, Ops.linearT_apply]
    | some w =>
      -- Restriction followed by zero extension preserves every entry of the selected block.
      have hw : blk W (P.matIndex k) = blk (zeroExtend (IV.restr (d := 1) W)) (P.matIndex k) := by
        funext i j
        -- Both embeddings retain the numerical index of the original matrix.
        have he : Fin.castAdd 1 w = w.castSucc :=
          Fin.ext (by simp only [Fin.val_castAdd, Fin.val_castSucc])
        simp only [Program.matIndex, hm, blk, zeroExtend, Fin.snoc_castSucc, IV.restr, he]
      rw [hw]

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
  intro A φ ψ H mat tr σ
  let Φ (c : Fin r → ℝ) := IV.encPhi μ A (fixed P.input c)
  let Ψ (c : Fin r → ℝ) := IV.encPsi μ A (fixed P.ψ c)
  -- Fixing (c,s) reproduces both IV kernels at every stage used to build the final row.
  have agree (c : Fin r → ℝ) (s : ℝ) (a : ℕ) (ha : a < d + K) (m u : Fin a → ℝ) :
      Φ c a m u = ProgramsAS.atS φ (Fin.snoc c s) a m u ∧
      Ψ c a m u = ProgramsAS.atS ψ (Fin.snoc c s) a m u := by
    by_cases hd : a < d
    · simp [Φ, Ψ, φ, ψ, ProgramsAS.atS, encKernel, IV.encPhi, IV.encPsi, hd, not_le.mpr hd]
    · simp [Φ, Ψ, φ, ψ, ProgramsAS.atS, encKernel, IV.encPhi, IV.encPsi, hd, not_lt.mp hd, ha,
        Fin.init_snoc]
  constructor
  · intro n c s W
    let q : Draw M d n := (IV.vOf μ A W, IV.restr (d := 1) (IV.restr (M := M + 1) W))
    let G := ProgramsAS.gS mat tr σ φ ψ (Fin.snoc c s) n (d + K) W
    obtain ⟨hg, hm⟩ := GenX.gvarsT_moment_congr mat tr σ (Φ c) (Ψ c)
      (ProgramsAS.atS φ (Fin.snoc c s)) (ProgramsAS.atS ψ (Fin.snoc c s)) (d + K) W
      (fun a ha u => agree c s a ha _ u)
    have hr := rows_restrict P c (IV.vOf μ A W) (IV.restr (M := M + 1) W) K
    -- Decode the fresh Gaussian prefix and replace the reserved block in the resulting IV rows.
    have hIV := IV.gvarsT_enc P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ A W K
    rw [hr] at hIV
    have hrow (i : Fin n) : IV.encRow μ A (G i) K = Fin.append (q.1 i) (P.rows K c q i) :=
      (congrArg (fun g : Fin n → Fin (d + K) → ℝ => IV.encRow μ A (g i) K)
        (hg.trans hIV)).trans (IV.encRow_append μ A _ _)
    -- Only the shifted moment coordinates d + b enter the scalar block of the test.
    have hmom (b : Fin K) : GenX.momF (ProgramsAS.atS ψ (Fin.snoc c s)) G (d + b) =
        P.momentAt K c q b := by
      have hb := IV.mom_enc P.matIndex P.tr P.σ (fixed P.input c) (fixed P.ψ c) μ A K W b.isLt.le
      rw [hr] at hb
      exact (hm (d + b) (Nat.add_lt_add_left b.isLt d)).trans hb
    change (∑ i, H (ProgramsAS.coefS ψ (Fin.snoc c s) G) (G i)) / n = P.evalWith h c s q
    simp only [H, encTest, ProgramsAS.coefS, ProgramsAS.momV, Fin.append_left, Fin.append_right,
      Fin.snoc_castSucc, Fin.snoc_last, Fin.val_natAdd, hmom, hrow, Program.evalWith]
  · intro c s
    let φs := ProgramsAS.atS φ (Fin.snoc c s)
    let ψs := ProgramsAS.atS ψ (Fin.snoc c s)
    let θ := GenX.thetaStarG mat tr σ (Φ c) (Ψ c) (d + K) (d + K)
    -- Agreement below the horizon identifies its parameter array and its Gaussian row map.
    have hθ : GenX.thetaStarG mat tr σ φs ψs (d + K) (d + K) = θ :=
      GenX.thetaStarG_congr_at mat tr σ (d + K) (d + K) fun a ha u => agree c s a ha _ u
    have hz : GenX.zG mat tr σ φs (d + K) θ = GenX.zG mat tr σ (Φ c) (d + K) θ :=
      GenX.zG_congr_phi mat tr σ θ fun a ha u => (agree c s a ha _ u).1.symm
    have hrow (ξ : Fin (d + K) → ℝ) :
        IV.encRow μ A (GenX.zG mat tr σ (Φ c) (d + K) θ ξ) K = P.limitRow μ S K c ξ := rfl
    -- Read the earlier population moments from channel four of this same parameter array.
    have hmom (b : Fin K) : GenX.momStar mat tr σ φs ψs (d + K) (d + b) =
        P.starMoment μ S K c b := by
      have hb : d + (b : ℕ) < d + K := Nat.add_lt_add_left b.isLt d
      calc
        _ = GenX.pg (GenX.thetaStarG mat tr σ φs ψs (d + K) (d + K)) 4 (d + b) (d + b) :=
          (GenX.pg_star4_eq mat tr σ φs ψs hb).symm
        _ = GenX.pg θ 4 (d + b) (d + b) := by rw [hθ]
        _ = _ := GenX.pg_star4_eq mat tr σ (Φ c) (Ψ c) hb
    change (∫ ξ, H (Fin.append (Fin.snoc c s) fun b : Fin (d + K) => GenX.momStar mat tr σ φs ψs (d + K) b)
      (GenX.zG mat tr σ φs (d + K) (GenX.thetaStarG mat tr σ φs ψs (d + K) (d + K)) ξ) ∂(stdPi (d + K))) = _
    simp only [H, encTest, Fin.append_left, Fin.append_right, Fin.snoc_castSucc, Fin.snoc_last,
      Fin.val_natAdd, hmom, hθ, hz, hrow, Program.limitWith]

private theorem joint_init {a k : ℕ} {f : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (hf : Joint f) :
    Joint (fun (m : Fin (a + 1) → ℝ) u => f (Fin.init m) u) := by
  obtain ⟨L, p, hpl⟩ := hf
  -- Keep the first a scalars and every row coordinate in the stacked vector.
  let keep : Fin (a + k) → Fin ((a + 1) + k) :=
    Fin.append (fun i : Fin a => Fin.castAdd k i.castSucc) (Fin.natAdd (a + 1))
  have hp : GenX.Plx (fun x : Fin ((a + 1) + k) → ℝ => stacked f (fun j => x (keep j))) :=
    LocPL.comp_pl hpl (F := fun j (_ : ℝ) x => x (keep j)) (fun j => GenX.plx_coord (keep j))
  -- Expose the stacked function on its new domain before reducing the two blocks of keep.
  change ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun x : Fin ((a + 1) + k) → ℝ =>
    f (fun i => x (Fin.castAdd k i.castSucc)) (fun j => x (Fin.natAdd (a + 1) j))) L p
  simpa only [stacked, keep, Fin.append_left, Fin.append_right] using hp.pl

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
      -- Decode the kernel at this Gaussian draw before replacing its scalar coordinates.
      let z := GenX.zG (IV.encMat P.matIndex d) (IV.encTr P.tr d) (IV.encSig P.σ d)
        (IV.encPhi μ A (fixed P.input c)) (d + K) θ ξ
      exact (IV.encPsi_add (ψ := fixed P.ψ c) (μ := μ) (A := A) K (fun t => GenX.pg θ 4 t t) z).trans
        (congrArg (fun m : Fin K → ℝ => fixed P.ψ c K m (P.limitRow μ S K c ξ)) (funext hm))
  · -- An earlier Moment is already available at the same scalar coordinate in every row.
    let h : Test r d K := fun m _ => m (Fin.natAdd r j.castSucc)
    refine ⟨h, ⟨1, 0, pseudoLipschitz_coord (Fin.castAdd (d + K) (Fin.natAdd r j.castSucc))⟩, ?_, ?_⟩
    · intro n c s q
      by_cases hn : n = 0
      · -- At width zero the defining average of the earlier Moment also divides by zero.
        subst n
        simpa only [Program.evalWith, Program.momentAt, Fin.val_castSucc, dif_pos j.isLt.le,
          Nat.cast_zero, div_zero] using
          (IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows K c q) j)
      · simp only [Program.evalWith, h, Fin.append_right, Fin.snoc_castSucc, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact (mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn : (n : ℝ) ≠ 0)).symm
    · intro c s
      simp only [Program.limitWith, h, Fin.append_right, Fin.snoc_castSucc, Fin.val_castSucc,
        integral_const, probReal_univ, one_smul]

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

private theorem continuous_uncurry_of_joint {a b : ℕ} {f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ}
    (hf : Joint f) : Continuous fun p : (Fin a → ℝ) × (Fin b → ℝ) => f p.1 p.2 := by
  obtain ⟨L, t, h⟩ := hf
  -- Appending the two arguments reconstructs the vector on which the PL bound holds.
  simpa only [Function.comp_def, stacked, Fin.append_left, Fin.append_right] using
    h.continuous.comp (Fin.continuous_append a b)

/-- Regularity on the finite program gives joint continuity in the actual data and external parameters. -/
theorem continuous_eval (hφ : ∀ k < K, Joint (P.input k))
    (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) (n : ℕ) :
    Continuous fun x : (Fin r → ℝ) × Draw M d n => P.eval o x.1 x.2 := by
  let X := (Fin r → ℝ) × Draw M d n
  have hV (i : Fin n) : Continuous fun x : X => x.2.1 i :=
    (continuous_apply i).comp (continuous_fst.comp continuous_snd)
  -- Each extended matrix entry selects from the supplied entries followed by a constant zero.
  have hW (u : Idx (M + 1) n) : Continuous fun x : X => zeroExtend x.2.2 u := by
    have hw : Continuous fun x : X => fun w : Fin M => x.2.2 (w, u.2) :=
      continuous_pi fun w => (continuous_apply (w, u.2)).comp (continuous_snd.comp continuous_snd)
    exact (continuous_apply u.1).comp
      (Continuous.finSnoc (A := fun _ => ℝ) (g := fun _ : X => 0) hw continuous_const)
  have hψc (b : ℕ) (hb : b ≤ K) :
      Continuous fun p : (Fin (r + b) → ℝ) × (Fin (d + b) → ℝ) => P.ψ b p.1 p.2 := by
    rcases hψ b hb with hj | ⟨F, hF, heq⟩
    · exact continuous_uncurry_of_joint hj
    -- A parameter-only Moment factors through its scalar arguments.
    · simp only [heq]
      exact hF.comp continuous_fst
  -- At a fixed row prefix, strong induction supplies the earlier Moments read by each kernel.
  have moments (k : ℕ) (hk : k ≤ K)
      (hG : ∀ i : Fin n, Continuous fun x : X => P.rows k x.1 x.2 i) :
      ∀ b ≤ k, Continuous fun x : X => P.momentAt k x.1 x.2 b := by
    intro b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      have hm : Continuous fun x : X => fun c : Fin b => P.momentAt k x.1 x.2 c :=
        continuous_pi fun c => ih c c.isLt (c.isLt.le.trans hb)
      have step : (fun x : X => P.momentAt k x.1 x.2 b) = fun x =>
          (∑ j, P.ψ b (Fin.append x.1 fun c : Fin b => P.momentAt k x.1 x.2 c)
            (Fin.append (x.2.1 j) fun c : Fin b => P.rows k x.1 x.2 j (Fin.castLE hb c))) / n :=
        funext fun x =>
          (IV.momV_eq (ψ := fixed P.ψ x.1) x.2.1 (P.rows k x.1 x.2) b).trans (dif_pos hb)
      rw [step]
      refine (continuous_finsetSum _ fun j _ => ?_).div_const _
      have hg : Continuous fun x : X => fun c : Fin b => P.rows k x.1 x.2 j (Fin.castLE hb c) :=
        continuous_pi fun c => (continuous_apply (Fin.castLE hb c)).comp (hG j)
      exact (hψc b (hb.trans hk)).comp₂ ((Fin.continuous_append r b).comp₂ continuous_fst hm)
        ((Fin.continuous_append d b).comp₂ (hV j) hg)
  -- Extend each row by the next matrix product, using the Moments of its current prefix.
  have rows : ∀ k ≤ K, ∀ i : Fin n, Continuous fun x : X => P.rows k x.1 x.2 i := by
    intro k
    induction k with
    | zero => exact fun _ _ => continuous_const
    | succ k ih =>
      intro hsucc i
      have hk : k < K := Nat.lt_of_succ_le hsucc
      have hG := ih hk.le
      have hm : Continuous fun x : X => fun b : Fin k => P.momentAt k x.1 x.2 b :=
        continuous_pi fun b => moments k hk.le hG b b.isLt.le
      have hx (j : Fin n) : Continuous fun x : X =>
          IV.inpV P.σ (fixed P.input x.1) (fixed P.ψ x.1) x.2.1 (P.rows k x.1 x.2) j :=
        continuous_const.mul ((continuous_uncurry_of_joint (hφ k hk)).comp₂
          ((Fin.continuous_append r k).comp₂ continuous_fst hm)
          ((Fin.continuous_append d k).comp₂ (hV j) (hG j)))
      simp only [Program.rows, IV.gvarsV]
      refine Continuous.finSnoc (A := fun _ => ℝ) (hG i) ?_
      -- The orientation fixes the row or column used in this finite sum.
      by_cases ht : P.tr k = true
      · simp only [if_pos ht, Ops.linearT_apply, blk]
        exact (continuous_finsetSum Finset.univ fun j _ =>
          (hx j).mul (hW (P.matIndex k, j, i))).mul_const _
      · simp only [if_neg ht, Ops.linear_apply, blk]
        exact (continuous_finsetSum Finset.univ fun j _ =>
          (hW (P.matIndex k, i, j)).mul (hx j)).mul_const _
  have hG := rows K le_rfl
  -- The terminal test reads every Moment through K, including the one on the full row.
  have hm (b : Fin (K + 1)) : Continuous fun x : X => P.momentAt K x.1 x.2 b :=
    moments K le_rfl hG b (Nat.le_of_lt_succ b.isLt)
  cases o with
  | moment b => exact hm b
  | test h =>
    change Joint h at ho
    unfold Program.eval
    refine (continuous_finsetSum _ fun i _ => ?_).div_const _
    exact (continuous_uncurry_of_joint ho).comp₂
      ((Fin.continuous_append r (K + 1)).comp₂ continuous_fst (continuous_pi hm))
      ((Fin.continuous_append d K).comp₂ (hV i) (hG i))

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
