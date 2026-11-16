/- Random initial scalars, bounded moments (P67 §7, Theorem 2 first half): for a program jointly pseudo-Lipschitz in
   (scalars, moments, row) and initial scalars θ_n that are only tight, with ANY dependence on the matrices, the
   executed G-vars have bounded empirical moments of every order (`momBdd_random_scalars`). The repo's replacement of
   P67's Schatten concentration (42): around the typical set {‖W_w / √n‖ ≤ 8, (1/n) Σ ‖row‖^(8D) ≤ n, moment ≤ 4μ}
   (probability ≥ ½ by Markov on the bounds uniform over the cube, `integral_rowMom_unif`), execution stability
   (`avgS_stable`) and the Gaussian distance moments (`deviation_le_of_typical`) give tails O(n^-k) for every k,
   uniformly over a cube of scalars (`rowMom_tail`). A grid of mesh 1/n has O(n^r) points; execution stability in the
   scalars interpolates between them, so the supremum over the cube is bounded in probability (`rowMom_sup`, P67
   (48)–(51)), and plugging in θ_n needs no conditioning (P67 (52)). -/
import TensorEngine.Proofs.Programs.NoRank.ScalarMom
import TensorEngine.Proofs.ProgramsAS.Complete
import TensorEngine.Proofs.ProgramsAS.ScalarExec

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw blk Tight)
open Programs.Stab (OpNormLe opNormBoundC_eight)
open Programs.NoRank (stacked)
open Limits (PseudoLipschitz)

/-- A pseudo-Lipschitz function of the row, read as a function of the stacked (coefficients, row). -/
lemma pl_stacked_row {a k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (stacked fun (_ : Fin a → ℝ) u => f u) |L| p := fun v v' => by
  have h1 := Programs.NoRank.norm_natAdd_le v
  have h2 := Programs.NoRank.norm_natAdd_le v'
  have h3 := Programs.NoRank.norm_natAdd_le (v - v')
  calc |stacked (fun (_ : Fin a → ℝ) u => f u) v - stacked (fun (_ : Fin a → ℝ) u => f u) v'|
      ≤ |L| * (1 + ‖fun c => v (Fin.natAdd a c)‖ + ‖fun c => v' (Fin.natAdd a c)‖) ^ p
        * ‖fun c => (v - v') (Fin.natAdd a c)‖ := hf.abs_const _ _
    _ ≤ |L| * (1 + ‖v‖ + ‖v'‖) ^ p * ‖v - v'‖ := by gcongr

/-- ‖row‖^q is pseudo-Lipschitz. -/
lemma pl_normPow (k q : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun u : Fin k → ℝ => ‖u‖ ^ q) L p := by
  cases q with
  | zero => exact ⟨0, 0, fun u u' => by simp⟩
  | succ q => exact ⟨_, _, Programs.StableDeg.pseudoLipschitz_normPow q⟩

/-- Rows from a moment of order 8D: (1/n) Σ ‖G_i‖^(8D) ≤ n bounds every row by n^(1/(4D)). -/
lemma rows_le_of_rowMom {n k D : ℕ} (hD : 1 ≤ D) (hn : 1 ≤ n) {G : Fin n → Fin k → ℝ}
    (h : (∑ i, ‖G i‖ ^ (8 * D)) / n ≤ n) (i : Fin n) : ‖G i‖ ≤ (n : ℝ) ^ (1 / (4 * D : ℝ)) := by
  set ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hρ4 : ρ ^ (4 * D) = n := rpow_pow_eq hD
  have hρ0 : 0 ≤ ρ := by positivity
  have hq : ‖G i‖ ^ (8 * D) ≤ ρ ^ (8 * D) := by
    have h1 : ‖G i‖ ^ (8 * D) ≤ ∑ i, ‖G i‖ ^ (8 * D) :=
      single_le_sum (f := fun i => ‖G i‖ ^ (8 * D)) (fun _ _ => by positivity) (mem_univ i)
    have h2 : ∑ i, ‖G i‖ ^ (8 * D) ≤ (n : ℝ) * n := by
      have := (div_le_iff₀ (by exact_mod_cast hn : (0 : ℝ) < n)).1 h
      linarith
    have hρ8 : ρ ^ (8 * D) = n * n := by rw [show 8 * D = 4 * D * 2 by ring, pow_mul, hρ4, sq]
    exact h1.trans (h2.trans hρ8.ge)
  exact (pow_le_pow_iff_left₀ (norm_nonneg _) hρ0 (by omega)).1 hq

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

local notation "GS" => gS mat tr σ φ ψ

variable (φ ψ) in
/-- The empirical moment (1/n) Σ_i ‖row_i‖^q of the program at scalars c. -/
abbrev rowMom (K q : ℕ) (c : Fin r → ℝ) (n : ℕ) (W : Idx M n → ℝ) : ℝ := (∑ i, ‖GS c n K W i‖ ^ q) / n

/-- The matrices whose operator norm (scaled by 1/√n) exceeds 8. -/
def opBad (M n : ℕ) : Set (Idx M n → ℝ) := ⋃ w, {W | ¬ OpNormLe (fun i j => blk W w i j / √n) 8}

lemma opBad_tendsto (M : ℕ) : Tendsto (fun n => matsLaw M n (opBad M n)) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa using tendsto_finsetSum (univ : Finset (Fin M)) fun w _ => opNormBoundC_eight M w)
    (fun _ => zero_le) fun _ => measure_iUnion_fintype_le _ _

lemma opOk {n : ℕ} {W : Idx M n → ℝ} (h : W ∉ opBad M n) : ∀ w, OpNormLe (fun i j => blk W w i j / √n) 8 := by
  simpa [opBad] using h

/-- Row moments are stable in (scalars, matrices) given the rows. -/
lemma rowMom_stable (hφ : JointPLS φ) (hψ : JointPLS ψ) (K q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin r → ℝ) (W V : Idx M n → ℝ), 1 ≤ R →
      C * R ^ D ≤ √n → (∀ w, OpNormLe (fun i j => blk W w i j / √n) 8) → ‖c‖ ≤ R → (∀ i, ‖GS c n K W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
        |rowMom mat tr σ φ ψ K q c' n V - rowMom mat tr σ φ ψ K q c n W| ≤ C * R ^ D / √n := by
  obtain ⟨L, p, hf⟩ := pl_normPow K q
  exact avgS_stable hφ hψ K (h := fun (_ : Fin (r + K) → ℝ) u => ‖u‖ ^ q) (pl_stacked_row hf)

/-- With n^(1/(4D)) > C the stability bound C ρ^D / √n is below 1 and C ρ^D ≤ √n, ρ = n^(1/(4D)). -/
lemma stab_small {n D : ℕ} {C : ℝ} (hD : 1 ≤ D) (hρ : C < (n : ℝ) ^ (1 / (4 * D : ℝ))) (hC : 1 ≤ C) :
    C * ((n : ℝ) ^ (1 / (4 * D : ℝ))) ^ D ≤ √n ∧ C * ((n : ℝ) ^ (1 / (4 * D : ℝ))) ^ D / √n < 1 := by
  set ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hρ1 : 1 ≤ ρ := by linarith
  have hρ4 : ρ ^ (4 * D) = n := rpow_pow_eq hD
  have hsq : √(n : ℝ) = ρ ^ D * ρ ^ D := by
    rw [← hρ4, show 4 * D = 2 * D * 2 by ring, pow_mul, Real.sqrt_sq (by positivity), two_mul, pow_add]
  have hρD : ρ ≤ ρ ^ D := le_self_pow₀ hρ1 (by omega)
  have hpos : 0 < ρ ^ D := by positivity
  have hlt : C * ρ ^ D < ρ ^ D * ρ ^ D := by nlinarith
  refine ⟨hsq ▸ hlt.le, ?_⟩
  rw [hsq, div_lt_one (by positivity)]
  exact hlt

/-- **Tails of a row moment, uniformly over a cube of scalars** (replacing P67 (42)): P(t ≤ (1/n) Σ ‖row‖^q) ≤ C / n^k
eventually, for every c with ‖c‖ ≤ R0. -/
theorem rowMom_tail (hφ : JointPLS φ) (hψ : JointPLS ψ) (K q : ℕ) {R0 : ℝ} (hR0 : 0 ≤ R0) (k : ℕ) :
    ∃ t C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R0 →
      matsLaw M n {W | t ≤ rowMom mat tr σ φ ψ K q c n W} ≤ ENNReal.ofReal (C / (n : ℝ) ^ k) := by
  obtain ⟨Cs, Ds, hCs, hDs, hs⟩ := rowMom_stable mat tr σ hφ hψ K q
  obtain ⟨B, hB⟩ := Programs.NoRank.integral_rowMom_unif mat tr σ hφ hψ K hR0 q
  obtain ⟨B8, hB8⟩ := Programs.NoRank.integral_rowMom_unif mat tr σ hφ hψ K hR0 (8 * Ds)
  set k' := 2 * Ds * k
  set t := 4 * (|B| + 1) + 1
  refine ⟨t, (k' + √2) ^ (2 * k'), by positivity, ?_⟩
  have hρ : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * Ds : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  have hop := (opBad_tendsto M).eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num : (0 : ℝ) < 1 / 8)))
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈8 * |B8|⌉₊, hop,
    hρ.eventually_gt_atTop (Cs + R0 + 1)] with n hn hn8 hopn hρn c hc
  set ρ := (n : ℝ) ^ (1 / (4 * Ds : ℝ))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hρ1 : 1 ≤ ρ := by linarith
  obtain ⟨hCn, hsmall⟩ := stab_small hDs (show Cs < ρ by linarith) hCs
  set bad := opBad M n ∪ {W | (n : ℝ) < rowMom mat tr σ φ ψ K (8 * Ds) c n W}
    ∪ {W | 4 * (|B| + 1) < rowMom mat tr σ φ ψ K q c n W}
  -- the typical set has probability at least ½ (Markov)
  have hmk : ∀ (Q : ℕ) (b s : ℝ), 0 < s → (Integrable (rowMom mat tr σ φ ψ K Q c n) (matsLaw M n) ∧
      ∫ W, rowMom mat tr σ φ ψ K Q c n W ∂matsLaw M n ≤ b) →
      matsLaw M n {W | s < rowMom mat tr σ φ ψ K Q c n W} ≤ ENNReal.ofReal (b / s) := fun Q b s hs hQ =>
    (measure_mono fun W (hW : s < _) => hW.le).trans ((Programs.Univ.meas_ge_le_ofReal_integral hQ.1
      (fun W => by positivity) hs).trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hQ.2 hs.le)))
  have h8 : matsLaw M n {W | (n : ℝ) < rowMom mat tr σ φ ψ K (8 * Ds) c n W} ≤ ENNReal.ofReal (1 / 8) := by
    refine (hmk _ _ _ hn' (hB8 c hc n hn)).trans (ENNReal.ofReal_le_ofReal ?_)
    rw [div_le_iff₀ hn']
    have : (⌈8 * |B8|⌉₊ : ℝ) ≤ n := by exact_mod_cast hn8
    linarith [Nat.le_ceil (8 * |B8|), le_abs_self B8]
  have hq : matsLaw M n {W | 4 * (|B| + 1) < rowMom mat tr σ φ ψ K q c n W} ≤ ENNReal.ofReal (1 / 4) := by
    refine (hmk _ _ _ (by positivity) (hB c hc n hn)).trans (ENNReal.ofReal_le_ofReal ?_)
    rw [div_le_iff₀ (by positivity)]
    linarith [le_abs_self B]
  have hbad : (matsLaw M n).real bad ≤ 1 / 2 := by
    have hsum : matsLaw M n bad ≤ ENNReal.ofReal (1 / 2) := by
      refine (measure_union_le _ _).trans ((add_le_add ((measure_union_le _ _).trans
        (add_le_add hopn.le h8)) hq).trans ?_)
      rw [← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by norm_num)]
      norm_num
    exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top hsum).trans_eq (ENNReal.toReal_ofReal (by norm_num))
  have hA : 1 / 2 ≤ (matsLaw M n).real badᶜ := by
    have h1 := measureReal_union_le (μ := matsLaw M n) bad badᶜ
    rw [Set.union_compl_self, probReal_univ] at h1
    linarith
  -- off the bad set, the n^(1/(4D))-neighbourhood stays below t
  have hdev := deviation_le_of_typical k' (T := rowMom mat tr σ φ ψ K q c n) (t := 0) (ε := t) (r := ρ) (by positivity) hA
    fun W hW V hd => by
      simp only [bad, Set.mem_compl_iff, Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hW
      obtain ⟨⟨hW1, hW2⟩, hW3⟩ := hW
      have hst := hs n ρ c c W V hρ1 hCn (opOk hW1) (hc.trans (by linarith))
        (rows_le_of_rowMom hDs hn hW2) hd.le (by simp; linarith)
      have h0 : 0 ≤ rowMom mat tr σ φ ψ K q c n V := by positivity
      rw [sub_zero, abs_of_nonneg h0]
      linarith [abs_le.1 hst, hsmall]
  have hρk : ρ ^ (2 * k') = (n : ℝ) ^ k := by
    rw [show 2 * k' = 4 * Ds * k by ring, pow_mul, rpow_pow_eq hDs]
  rw [← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal ((measureReal_mono fun W (hW : t ≤ _) => ?_).trans (hρk ▸ hdev))
  show t ≤ |rowMom mat tr σ φ ψ K q c n W - 0|
  rw [sub_zero]
  exact hW.trans (le_abs_self _)

/-- The grid point of index z at width n: z_i / n − R0. -/
def gridPt (n : ℕ) (R0 : ℝ) {N : ℕ} (z : Fin r → Fin N) : Fin r → ℝ := fun i => (z i : ℝ) / n - R0

/-- Every c with ‖c‖ ≤ R0 is within 1/n of a point of the grid of mesh 1/n. -/
lemma exists_gridPt {n : ℕ} (hn : 1 ≤ n) {R0 : ℝ} {c : Fin r → ℝ} (hc : ‖c‖ ≤ R0) :
    ∃ z : Fin r → Fin (2 * ⌈(n : ℝ) * R0⌉₊ + 1), ‖c - gridPt n R0 z‖ ≤ 1 / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hci : ∀ i, |c i| ≤ R0 := fun i => by simpa [Real.norm_eq_abs] using (norm_le_pi_norm c i).trans hc
  have hx : ∀ i, 0 ≤ (n : ℝ) * (c i + R0) := fun i => by nlinarith [neg_abs_le (c i), hci i]
  have hlt : ∀ i, ⌊(n : ℝ) * (c i + R0)⌋₊ < 2 * ⌈(n : ℝ) * R0⌉₊ + 1 := fun i => by
    have h1 := Nat.floor_le (hx i)
    have h2 : (n : ℝ) * (c i + R0) ≤ 2 * ((n : ℝ) * R0) := by nlinarith [le_abs_self (c i), hci i]
    have h3 := Nat.le_ceil ((n : ℝ) * R0)
    have : (⌊(n : ℝ) * (c i + R0)⌋₊ : ℝ) < 2 * ⌈(n : ℝ) * R0⌉₊ + 1 := by linarith
    exact_mod_cast this
  refine ⟨fun i => ⟨_, hlt i⟩, (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_⟩
  have h1 := Nat.floor_le (hx i)
  have h2 := Nat.lt_floor_add_one ((n : ℝ) * (c i + R0))
  have e : c i - ((⌊(n : ℝ) * (c i + R0)⌋₊ : ℝ) / n - R0)
      = ((n : ℝ) * (c i + R0) - ⌊(n : ℝ) * (c i + R0)⌋₊) / n := by
    field_simp
    ring
  rw [Real.norm_eq_abs, Pi.sub_apply]
  simp only [gridPt]
  rw [e, abs_le]
  constructor
  · have := div_nonneg (sub_nonneg.2 h1) hn'.le
    linarith [show 0 ≤ 1 / (n : ℝ) by positivity]
  · exact div_le_div_of_nonneg_right (by linarith) hn'.le

/-- The grid points lie in the cube of radius R0 + 2. -/
lemma norm_gridPt_le {n : ℕ} (hn : 1 ≤ n) {R0 : ℝ} (hR0 : 0 ≤ R0) (z : Fin r → Fin (2 * ⌈(n : ℝ) * R0⌉₊ + 1)) :
    ‖gridPt n R0 z‖ ≤ R0 + 2 := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun i => ?_
  have hz : ((z i : ℕ) : ℝ) ≤ 2 * ⌈(n : ℝ) * R0⌉₊ := by
    have := (z i).isLt
    have : (z i : ℕ) ≤ 2 * ⌈(n : ℝ) * R0⌉₊ := by omega
    exact_mod_cast this
  have hc := Nat.ceil_lt_add_one (show 0 ≤ (n : ℝ) * R0 by positivity)
  have hz0 : 0 ≤ ((z i : ℕ) : ℝ) / n := by positivity
  have hzn : ((z i : ℕ) : ℝ) / n ≤ 2 * R0 + 2 := by
    rw [div_le_iff₀ hn']
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    nlinarith
  rw [Real.norm_eq_abs, abs_le]
  simp only [gridPt]
  constructor <;> linarith

/-- The grid has at most ((2 R0 + 3) n)^r points: their tails of order n^-(r+1) sum to O(1/n). -/
lemma grid_card_le {n : ℕ} (hn : 1 ≤ n) {R0 : ℝ} (hR0 : 0 ≤ R0) {y : ℝ} (hy : 0 ≤ y) :
    ((2 * ⌈(n : ℝ) * R0⌉₊ + 1 : ℕ) : ℝ) ^ r * (y / (n : ℝ) ^ (r + 1)) ≤ (2 * R0 + 3) ^ r * y / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 : ((2 * ⌈(n : ℝ) * R0⌉₊ + 1 : ℕ) : ℝ) ≤ (2 * R0 + 3) * n := by
    have hc := Nat.ceil_lt_add_one (show 0 ≤ (n : ℝ) * R0 by positivity)
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    push_cast
    nlinarith
  calc ((2 * ⌈(n : ℝ) * R0⌉₊ + 1 : ℕ) : ℝ) ^ r * (y / (n : ℝ) ^ (r + 1))
      ≤ ((2 * R0 + 3) * n) ^ r * (y / (n : ℝ) ^ (r + 1)) := by gcongr
    _ = (2 * R0 + 3) ^ r * y / n := by
        rw [mul_pow, pow_succ]
        field_simp

/-- **The supremum of a row moment over a cube of scalars is bounded in probability** (P67 (48)–(51)). -/
theorem rowMom_sup (hφ : JointPLS φ) (hψ : JointPLS ψ) (K q : ℕ) {R0 : ℝ} (hR0 : 0 ≤ R0) :
    ∃ t : ℝ, Tendsto (fun n => matsLaw M n {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R0 ∧ t < rowMom mat tr σ φ ψ K q c n W})
      atTop (𝓝 0) := by
  obtain ⟨Cs, Ds, hCs, hDs, hs⟩ := rowMom_stable mat tr σ hφ hψ K q
  obtain ⟨tQ, CQ, hCQ, hQ⟩ := rowMom_tail mat tr σ hφ hψ K (8 * Ds) (show 0 ≤ R0 + 2 by linarith) (r + 1)
  obtain ⟨tq, Cq, hCq, hq⟩ := rowMom_tail mat tr σ hφ hψ K q (show 0 ≤ R0 + 2 by linarith) (r + 1)
  refine ⟨tq + 1, ?_⟩
  set A := (2 * R0 + 3) ^ r * (CQ + Cq)
  have hρ : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * Ds : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  have hlim : Tendsto (fun n : ℕ => matsLaw M n (opBad M n) + ENNReal.ofReal (A / n)) atTop (𝓝 0) := by
    simpa using (opBad_tendsto M).add (ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat A))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (Eventually.of_forall fun _ => zero_le)
    ?_
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈tQ⌉₊, hQ, hq,
    hρ.eventually_gt_atTop (Cs + R0 + 2)] with n hn hnQ hQn hqn hρn
  set ρ := (n : ℝ) ^ (1 / (4 * Ds : ℝ))
  set N := ⌈(n : ℝ) * R0⌉₊
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hρ1 : 1 ≤ ρ := by linarith
  obtain ⟨hCn, hsmall⟩ := stab_small hDs (show Cs < ρ by linarith) hCs
  -- the grid points carry the bounds; the scalars between them follow by stability
  have hsub : {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R0 ∧ tq + 1 < rowMom mat tr σ φ ψ K q c n W} ⊆ opBad M n ∪
      ⋃ z : Fin r → Fin (2 * N + 1), ({W | tQ ≤ rowMom mat tr σ φ ψ K (8 * Ds) (gridPt n R0 z) n W}
        ∪ {W | tq ≤ rowMom mat tr σ φ ψ K q (gridPt n R0 z) n W}) := by
    rintro W ⟨c, hc, hct⟩
    by_contra hW
    simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le] at hW
    obtain ⟨hop, hz⟩ := hW
    obtain ⟨z, hcz⟩ := exists_gridPt hn hc
    have hrow := rows_le_of_rowMom hDs hn (G := GS (gridPt n R0 z) n K W)
      ((hz z).1.le.trans (by linarith [Nat.le_ceil tQ, show (⌈tQ⌉₊ : ℝ) ≤ n by exact_mod_cast hnQ]))
    have hcc : √n * ‖c - gridPt n R0 z‖ ≤ ρ := by
      have h1 : √(n : ℝ) * (1 / n) ≤ 1 := by
        rw [mul_one_div, div_le_one hn']
        have h1 := Real.one_le_sqrt.2 (show (1 : ℝ) ≤ n by exact_mod_cast hn)
        have h2 := Real.mul_self_sqrt hn'.le
        nlinarith
      nlinarith [Real.sqrt_nonneg (n : ℝ)]
    have hst := hs n ρ (gridPt n R0 z) c W W hρ1 hCn (opOk hop)
      ((norm_gridPt_le hn hR0 z).trans (by linarith)) hrow (by simp; linarith) hcc
    linarith [abs_le.1 hst, (hz z).2]
  have hterm : ∀ z : Fin r → Fin (2 * N + 1), matsLaw M n
      ({W | tQ ≤ rowMom mat tr σ φ ψ K (8 * Ds) (gridPt n R0 z) n W}
        ∪ {W | tq ≤ rowMom mat tr σ φ ψ K q (gridPt n R0 z) n W})
      ≤ ENNReal.ofReal ((CQ + Cq) / (n : ℝ) ^ (r + 1)) := fun z => by
    have hz0 := norm_gridPt_le hn hR0 z
    refine (measure_union_le _ _).trans ((add_le_add (hQn _ hz0) (hqn _ hz0)).trans ?_)
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_div]
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl
    ((measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun z _ => hterm z).trans ?_))))
  rw [sum_const, card_univ, Fintype.card_fun]
  simp only [Fintype.card_fin]
  rw [nsmul_eq_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  push_cast
  have := grid_card_le (r := r) hn hR0 (y := CQ + Cq) (by positivity)
  push_cast at this
  exact this

/-- **Bounded moments with random initial scalars** (P67 Theorem 2, (52)): if the scalars θ_n are tight, with any
dependence on the matrices, the executed G-vars have bounded empirical moments of every order. -/
theorem momBdd_random_scalars (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ}
    (hθ : Tight (fun n => matsLaw M n) fun n W => ‖θ n W‖) :
    Programs.NoRank.MomBdd (fun n W => GS (θ n W) n K W) := fun q δ hδ => by
  obtain ⟨R1, hR1⟩ := hθ (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨t, ht⟩ := rowMom_sup mat tr σ hφ hψ K q (le_max_right R1 0)
  refine ⟨t, ?_⟩
  filter_upwards [hR1, ht.eventually (ge_mem_nhds (ENNReal.half_pos hδ.ne'))] with n h1 h2
  refine (measure_mono fun W (hW : t < rowMom mat tr σ φ ψ K q (θ n W) n W) => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans_eq (ENNReal.add_halves δ)))
  by_cases hc : ‖θ n W‖ ≤ max R1 0
  · exact Or.inr ⟨θ n W, hc, hW⟩
  · exact Or.inl (lt_of_le_of_lt (le_max_left R1 0) (not_le.1 hc))

end TensorEngine.ProgramsAS
