/- The one-class profile of a square input map preserves its execution, Lipschitz bound and clipping defects. -/
import TensorEngine.Proofs.Programs.ClipMom.Gap
import TensorEngine.Proofs.Programs.ClipMom.Profile

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- G-var k of the program with input map Y, as a function of the seed. -/
def col (Y : GenX.InMap) (n : ℕ) (W : Seed mat tr n) (k : ℕ) : Fin n → ℝ :=
  fun i => GenX.gvarsT mat tr Y n (k + 1) (mats mat tr W) i (Fin.last k)

variable {mat tr}

/-- Column b of the stage-k array is G-var b. -/
lemma stage_col (Y : GenX.InMap) {n k : ℕ} (W : Seed mat tr n) (b : Fin k) (i : Fin n) :
    GenX.gvarsT mat tr Y n k (mats mat tr W) i b = col mat tr Y n W b i := by
  have h := congrFun (congrFun (GenX.gvarsT_restrictD mat tr Y (Nat.succ_le_of_lt b.isLt) (mats mat tr W)) i)
    (Fin.last b)
  exact h

lemma col_eq (Y : GenX.InMap) {n : ℕ} (W : Seed mat tr n) (k : ℕ) :
    col mat tr Y n W k = act mat tr (mats mat tr W) k (Y k (GenX.gvarsT mat tr Y n k (mats mat tr W))) :=
  gvarsT_last Y _

lemma measurable_col {Y : GenX.InMap} (hY : GenX.Meas Y) {n : ℕ} (k : ℕ) (i : Fin n) :
    Measurable fun W : Seed mat tr n => col mat tr Y n W k i :=
  (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
    ((GenX.measurable_gvarsX mat tr hY (k + 1)).comp
      (toIdx_measurableEmbedding (S0 mat tr) n).measurable))

/-- Relabelling the seed relabels every G-var. -/
lemma col_permute {Y : GenX.InMap} (hY : Equivariant Y) {n : ℕ} (π : Equiv.Perm (Fin n))
    (W : Seed mat tr n) (k : ℕ) (i : Fin n) :
    col mat tr Y n (permuteWeights (S0 mat tr) (fun _ => π) W) k i = col mat tr Y n W k (π i) := by
  unfold col
  rw [mats_permute, gvarsT_perm hY]

section SquareRun

variable (mat tr)

/-- The abstract square input map reads the transpose of the column-indexed prefix. -/
def squareRun (X : GenX.InMap) (n : ℕ) : ProfileRun (S0 mat tr) (wd n) where
  input := fun k G => eg (X k (fun (i : Fin n) b => G b i))
  col := fun W k => col mat tr X n W k

/-- The one-class adapter preserves the square evaluator at every seed and width. -/
theorem squareRun_executes {X : GenX.InMap} (hx : GenX.Meas X) (n T : ℕ) :
    (squareRun mat tr X n).Executes T := by
  refine ⟨?_, fun k _ i => measurable_col (mat := mat) (tr := tr) hx k i⟩
  intro W k _ i
  -- Reading the padded prefix at a valid row recovers the stage-k array.
  have hprefix : (fun (j : Fin n) (b : Fin k) => (squareRun mat tr X n).paddedHistory W k b j) =
      GenX.gvarsT mat tr X n k (mats mat tr W) := by
    funext j b
    exact (eg_of_lt (col mat tr X n W b) j).trans (stage_col X W b j).symm
  change col mat tr X n W k i = applyOp (S0 mat tr) (wd n) W k
    (eg (X k (fun (j : Fin n) (b : Fin k) => (squareRun mat tr X n).paddedHistory W k b j))) i
  rw [hprefix, col_eq X W k]
  -- Both orientations use the same seed block and factor on the finite coordinates.
  let x : Fin n → ℝ := X k (GenX.gvarsT mat tr X n k (mats mat tr W))
  let A : Fin n → Fin n → ℝ := blk (mats mat tr W) (mat k)
  let c : ℝ := 1 / Real.sqrt n
  change (if tr k then Ops.linearT c A x else Ops.linear c A x) i =
    (if tr k then eg (Ops.linearT c A (fun j : Fin n => eg x j))
     else eg (Ops.linear c A (fun j : Fin n => eg x j))) i.val
  -- Restrict the padded input once, then read the selected operator's output at i.
  have hinput : (fun j : Fin n => eg x j) = x := funext (eg_of_lt x)
  by_cases ht : tr k = true
  · simpa only [if_pos ht, hinput] using (eg_of_lt (Ops.linearT c A x) i).symm
  · simpa only [if_neg ht, hinput] using (eg_of_lt (Ops.linear c A x) i).symm

/-- The column-difference bound (`BoundedLip.col_seed_lipschitz`) at one class has no loss from comparing source and
target widths. -/
theorem squareRun_boundedLip_of_blip {X : GenX.InMap} {T : ℕ} {ℓ β : ℝ} (h : BLip X T ℓ β) (n : ℕ) :
    (squareRun mat tr X n).BoundedLip T ℓ β := by
  refine
    { toExecutes := squareRun_executes mat tr h.meas n T
      nonneg := h.ℓ_nonneg
      β_nonneg := h.β_nonneg
      bounded := ?_
      lip := ?_
      perm := ?_ }
  · intro k hk G i
    change |eg (X k (fun (j : Fin n) b => G b j)) i| ≤ β
    rw [eg_of_lt]
    exact h.bdd n k hk _ i
  · intro k hk G G'
    -- Restrict each column to its finite coordinates and present the history row by row.
    let rows (H : Fin k → ℕ → ℝ) : Fin n → Fin k → ℝ := fun i b => H b i
    change vn (fun i : Fin n => eg (X k (rows G)) i - eg (X k (rows G')) i) ≤
      ℓ * ∑ b : Fin k, vn (fun i : Fin n => rows G i b - rows G' i b)
    -- On finite coordinates the padded difference is the vector difference used by BLip.
    have hdiff : (fun i : Fin n => eg (X k (rows G)) i - eg (X k (rows G')) i) =
        X k (rows G) - X k (rows G') := by
      funext i
      simp only [eg_of_lt, Pi.sub_apply]
    rw [hdiff]
    exact h.lip n k hk (rows G) (rows G')
  · intro k _ π W i
    -- A permutation family on the single class is constant.
    obtain ⟨σ, rfl⟩ : ∃ σ : Equiv.Perm (Fin n), π = fun _ => σ := by
      refine ⟨π (), ?_⟩
      funext c
      cases c
      rfl
    exact col_permute (mat := mat) (tr := tr) h.equiv σ W k i

theorem squareRun_boundedLip {X : GenX.InMap} {T : ℕ} {A : ℝ} (h : BLip X T A A) (n : ℕ) :
    (squareRun mat tr X n).BoundedLip T A :=
  squareRun_boundedLip_of_blip mat tr h n

/-- The square defect budget is unchanged when its mean square is written using the class norm. -/
theorem squareRun_clipping {X : GenX.InMap} {Xc : ℝ → GenX.InMap} {T P : ℕ} {Λ : ℝ}
    (h : Clippable X Xc T Λ P) :
    ∃ D m, ∀ n, 1 ≤ n →
      (squareRun mat tr X n).Clipping (fun K => squareRun mat tr (Xc K) n) T Λ P D m := by
  -- Choose the defect constant and moment order once for all widths.
  choose D m hD using h.defect
  refine ⟨D, m, ?_⟩
  intro n _
  refine
    { toExecutes := squareRun_executes mat tr h.meas n T
      clipped := fun K hK => squareRun_boundedLip mat tr (h.clipped K hK) n
      defect := ?_ }
  intro s K hK k hk W
  -- Both input maps read the same prefix of the original run.
  let G : Fin n → Fin k → ℝ := fun i b => (squareRun mat tr X n).paddedHistory W k b i
  let v : Fin n → ℝ := fun i => eg (X k G) i - eg (Xc K k G) i
  -- The fourth power of the RMS is the square of the empirical mean square.
  calc
    (vn v / Real.sqrt n) ^ 4 = ((vn v / Real.sqrt n) ^ 2) ^ 2 := pow_mul _ 2 2
    _ = ((∑ i, v i ^ 2) / n) ^ 2 := by
      rw [div_pow (vn v) _ 2, vn_sq, Real.sq_sqrt (Nat.cast_nonneg n)]
    _ ≤ _ := by
      simpa only [v, G, ProfileRun.paddedHistory, squareRun, eg_of_lt, StableDeg.mom] using
        (hD s).2 K hK n k hk G

end SquareRun

end TensorEngine.Programs.ClipMom
