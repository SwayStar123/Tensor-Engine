/- Clipping moments, the clipped program (P71 Lemmas 6–7): a NETSOR⊤ program whose input map is bounded, Lipschitz
   in the earlier G-vars and row-equivariant (`BLip`) has every coordinate Lipschitz in the seed on the operator
   event (`vn_col_sub_le`), coordinate means on the event all equal and bounded (`abs_eventMean_col_le`), hence
   width-uniform `L^{2a}` coordinate bounds polynomial in its constants (`eLpNorm_col_le`, by Gaussian Poincaré on the
   event and the operator tail off it) and the same empirical moment bounds (`lintegral_colMom_le`). -/
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.ClipMom.ProfileLip

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

/-- A bounded, Lipschitz, row-equivariant, measurable input map, on the inputs before T. -/
structure BLip (Y : GenX.InMap) (T : ℕ) (ℓ β : ℝ) : Prop where
  ℓ_nonneg : 0 ≤ ℓ
  β_nonneg : 0 ≤ β
  lip : ∀ n a, a < T → ∀ G G' : Fin n → Fin a → ℝ, vn (Y a G - Y a G') ≤ ℓ * ∑ b, vn fun i => G i b - G' i b
  bdd : ∀ n a, a < T → ∀ (G : Fin n → Fin a → ℝ) j, |Y a G j| ≤ β
  equiv : Equivariant Y
  meas : GenX.Meas Y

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
    ((measurable_gvarsT (mat := mat) (tr := tr) hY (k + 1)).comp
      (toIdx_measurableEmbedding (S0 mat tr) n).measurable))

/-- The sum of the column gaps of two stage-k arrays is the sum of the G-var gaps. -/
lemma sum_stage_gap (Y Y' : GenX.InMap) {n k : ℕ} (W W' : Seed mat tr n) :
    ∑ b : Fin k, vn (fun i => GenX.gvarsT mat tr Y n k (mats mat tr W) i b
        - GenX.gvarsT mat tr Y' n k (mats mat tr W') i b)
      = ∑ l ∈ range k, vn (col mat tr Y n W l - col mat tr Y' n W' l) := by
  rw [← Fin.sum_univ_eq_sum_range (fun l => vn (col mat tr Y n W l - col mat tr Y' n W' l))]
  refine sum_congr rfl fun b _ => ?_
  congr 1
  funext i
  rw [stage_col, stage_col]
  rfl

variable {Y : GenX.InMap} {T : ℕ} {ℓ β : ℝ}

lemma inv_sqrt_mul_le (n : ℕ) {β : ℝ} (hβ : 0 ≤ β) : 1 / Real.sqrt n * (β * Real.sqrt n) ≤ β := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using hβ
  · rw [mul_comm β, ← mul_assoc, one_div_mul_cancel (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne', one_mul]

/-- Every G-var is bounded by `opMax` times the input bound, in Euclidean norm. -/
lemma vn_col_le (hY : BLip Y T ℓ β) {n : ℕ} (W : Seed mat tr n) {k : ℕ} (hk : k < T) :
    vn (col mat tr Y n W k) ≤ opMax mat tr W * (β * Real.sqrt n) := by
  rw [col_eq]
  exact (vn_act_le W k _).trans (mul_le_mul_of_nonneg_left
    (vn_le_of_abs_le hY.β_nonneg fun i => hY.bdd n k hk _ i) (opNormMax_nonneg _ _ W))

variable (mat tr) in
/-- The operator event of the seed. -/
abbrev ev (n : ℕ) (K : ℝ) : Set (Seed mat tr n) := operatorEvent (S0 mat tr) (wd n) K

/-- Relabelling the seed relabels every G-var. -/
lemma col_permute (hY : Equivariant Y) {n : ℕ} (π : Equiv.Perm (Fin n)) (W : Seed mat tr n) (k : ℕ) (i : Fin n) :
    col mat tr Y n (permuteWeights (S0 mat tr) (fun _ => π) W) k i = col mat tr Y n W k (π i) := by
  unfold col
  rw [mats_permute, gvarsT_perm hY]

/-- The event means of the coordinates of a G-var all agree (exchangeability). -/
lemma eventMean_col_eq (hY : BLip Y T ℓ β) {n : ℕ} (K : ℝ) (k : ℕ) (i j : Fin n) :
    eventMean (S0 mat tr) (wd n) K (fun W => col mat tr Y n W k i) =
      eventMean (S0 mat tr) (wd n) K (fun W => col mat tr Y n W k j) := by
  unfold eventMean
  congr 1
  rw [← setIntegral_permute (S0 mat tr) (fun _ => Equiv.swap i j) K (measurable_col hY.meas k i)]
  simp only [col_permute hY.equiv, Equiv.swap_apply_left]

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

/-- P71 Lemma 6 at one class has no loss from comparing source and target widths. -/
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

end SquareRun

/-- **P71 Lemma 6**: on the operator event, G-var k is Lipschitz in the seed with constant β (1 + Kℓ)^k. -/
lemma vn_col_sub_le (hY : BLip Y T ℓ β) {n : ℕ} {K : ℝ} (hK : 0 ≤ K) {W W' : Seed mat tr n}
    (hW : opMax mat tr W ≤ K) {k : ℕ} (hk : k < T) :
    vn (col mat tr Y n W k - col mat tr Y n W' k) ≤
      β * Real.sqrt (∑ x, (W x - W' x) ^ 2) * (1 + K * ℓ) ^ k := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [vn_fin_zero]
    have hℓ := hY.ℓ_nonneg
    have hβ := hY.β_nonneg
    positivity
  · have h := squareRun_boundedLip_of_blip mat tr hY n
    simpa only [Real.sqrt_one, one_mul, squareRun] using
      h.col_seed_lipschitz (Balanced.const hn) hk hK hW (W' := W')

/-- **Coordinate means on the event**: |E[g_i | E]| ≤ K β. -/
lemma abs_eventMean_col_le (hY : BLip Y T ℓ β) {n : ℕ} (hn : 1 ≤ n) {K : ℝ} (hK : 0 ≤ K) {k : ℕ} (hk : k < T)
    (i : Fin n) : |eventMean (S0 mat tr) (wd n) K (fun W => col mat tr Y n W k i)| ≤ K * β := by
  have h := squareRun_boundedLip_of_blip mat tr hY n
  simpa only [Real.sqrt_one, one_mul, squareRun] using h.eventMean_col (Balanced.const hn) hk hK i

/-- The `L^{2a}` bound of the clipped program: Poincaré part, mean part, complement part. -/
def lipM (M : ℕ) (ℓ β : ℝ) (k a : ℕ) : ℝ :=
  lipMAt (Kstar 1 (M + 1)) ℓ β k a

lemma lipM_nonneg (M : ℕ) {ℓ β : ℝ} (hℓ : 0 ≤ ℓ) (hβ : 0 ≤ β) (k a : ℕ) : 0 ≤ lipM M ℓ β k a := by
  have := Kstar_nonneg 1 (M + 1)
  unfold lipM lipMAt
  positivity

/-- **P71 Lemma 7**: width-uniform `L^{2a}` bounds of every coordinate of the clipped program. -/
theorem eLpNorm_col_le (hY : BLip Y T ℓ β) {n : ℕ} (hn : 1 ≤ n) {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a)
    (i : Fin n) :
    eLpNorm (fun W => col mat tr Y n W k i) (2 * a : ℕ) (sLaw mat tr n) ≤ ENNReal.ofReal (lipM M ℓ β k a) := by
  have h := squareRun_boundedLip_of_blip mat tr hY n
  simpa only [Real.sqrt_one, one_mul, lipM, squareRun] using
    h.clipped_coordinate_norm_le (Balanced.const hn) (Nat.le_refl M) hk ha i

/-- Empirical form: E[(1/n) Σ_i |g_i^k|^{2a}] ≤ lipM^{2a}. -/
theorem lintegral_colMom_le (hY : BLip Y T ℓ β) {n : ℕ} (hn : 1 ≤ n) {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a) :
    ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr Y n W k i| ^ (2 * a)) / n) ∂sLaw mat tr n ≤
      ENNReal.ofReal (lipM M ℓ β k a ^ (2 * a)) := by
  have hM0 := lipM_nonneg M hY.ℓ_nonneg hY.β_nonneg k a
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hn' : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn0.ne'
  have hm : ∀ i : Fin n, Measurable fun W : Seed mat tr n => col mat tr Y n W k i := fun i =>
    measurable_col hY.meas k i
  have hpt : ∀ W : Seed mat tr n, ENNReal.ofReal ((∑ i, |col mat tr Y n W k i| ^ (2 * a)) / n) =
      (∑ i, ‖col mat tr Y n W k i‖ₑ ^ (2 * a)) * (n : ℝ≥0∞)⁻¹ := fun W => by
    rw [div_eq_mul_inv, ENNReal.ofReal_mul (sum_nonneg fun i _ => by positivity),
      ENNReal.ofReal_sum_of_nonneg (fun i _ => by positivity), ENNReal.ofReal_inv_of_pos hn0,
      ENNReal.ofReal_natCast]
    simp_rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_pow (abs_nonneg _)]
  simp_rw [hpt]
  rw [lintegral_mul_const' _ _ (ENNReal.inv_ne_top.2 hn'),
    lintegral_finsetSum _ fun i _ => (hm i).enorm.pow_const _]
  calc (∑ i, ∫⁻ W, ‖col mat tr Y n W k i‖ₑ ^ (2 * a) ∂sLaw mat tr n) * (n : ℝ≥0∞)⁻¹
      ≤ (∑ _i : Fin n, ENNReal.ofReal (lipM M ℓ β k a) ^ (2 * a)) * (n : ℝ≥0∞)⁻¹ := by
        gcongr with i _
        exact lintegral_enorm_pow_le (hm i) (by omega) (eLpNorm_col_le hY hn hk ha i)
    _ = ENNReal.ofReal (lipM M ℓ β k a ^ (2 * a)) := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm, ← mul_assoc,
          ENNReal.inv_mul_cancel hn' (ENNReal.natCast_ne_top n), one_mul, ENNReal.ofReal_pow hM0]

end TensorEngine.Programs.ClipMom
