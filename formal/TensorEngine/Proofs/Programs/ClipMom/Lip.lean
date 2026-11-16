/- Clipping moments, the clipped program (P71 Lemmas 6–7): a NETSOR⊤ program whose input map is bounded, Lipschitz
   in the earlier G-vars and row-equivariant (`BLip`) has every coordinate Lipschitz in the seed on the operator
   event (`vn_col_sub_le`), coordinate means on the event all equal and bounded (`abs_eventMean_col_le`), hence
   width-uniform `L^{2a}` coordinate bounds polynomial in its constants (`eLpNorm_col_le`, by Gaussian Poincaré on the
   event and the operator tail off it) and the same empirical moment bounds (`lintegral_colMom_le`). -/
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.VardimPL.Bridge
import TensorEngine.Proofs.VardimReal.UniformMoments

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

/-- A sum recursion e_j ≤ A + B Σ_(l<j) e_l gives e_k ≤ A (1 + B)^k. -/
lemma rec_bound {e : ℕ → ℝ} {A B : ℝ} (hB : 0 ≤ B) {k : ℕ}
    (h : ∀ j ≤ k, e j ≤ A + B * ∑ l ∈ range j, e l) : e k ≤ A * (1 + B) ^ k := by
  have key : ∀ j ≤ k, A + B * ∑ l ∈ range j, e l ≤ A * (1 + B) ^ j := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
        intro hj
        have h1 := ih (by omega)
        have h2 := h j (by omega)
        rw [sum_range_succ, pow_succ]
        nlinarith [mul_le_mul_of_nonneg_left h2 hB]
  exact (h k le_rfl).trans (key k le_rfl)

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
  (measurable_pi_apply _).comp ((measurable_pi_apply i).comp ((measurable_gvarsT (mat := mat) (tr := tr) hY (k + 1)).comp
    (ProgramsModes.toIdx_measurableEmbedding mat tr 0 (fun _ _ => 0) n).measurable))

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

/-- A pointwise bound is an `L^p` bound under a probability measure. -/
lemma eLpNorm_le_of_forall_le {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {g : Ω → ℝ} {c : ℝ} (p : ℝ≥0∞) (hg : Measurable g) (h : ∀ ω, ‖g ω‖ ≤ c) :
    eLpNorm g p P ≤ ENNReal.ofReal c := by
  simpa using eLpNorm_le_of_ae_bound (μ := P) (p := p) hg.aestronglyMeasurable (Filter.Eventually.of_forall h)

lemma inv_sqrt_mul_le (n : ℕ) {β : ℝ} (hβ : 0 ≤ β) : 1 / Real.sqrt n * (β * Real.sqrt n) ≤ β := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using hβ
  · rw [mul_comm β, ← mul_assoc, one_div_mul_cancel (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne', one_mul]

/-- **P71 Lemma 6**: on the operator event, G-var k is Lipschitz in the seed with constant β (1 + Kℓ)^k. -/
lemma vn_col_sub_le (hY : BLip Y T ℓ β) {n : ℕ} {K : ℝ} (hK : 0 ≤ K) {W W' : Seed mat tr n}
    (hW : opMax mat tr W ≤ K) {k : ℕ} (hk : k < T) :
    vn (col mat tr Y n W k - col mat tr Y n W' k) ≤
      β * Real.sqrt (∑ x, (W x - W' x) ^ 2) * (1 + K * ℓ) ^ k := by
  have hD := Real.sqrt_nonneg (∑ x, (W x - W' x) ^ 2)
  refine rec_bound (e := fun j => vn (col mat tr Y n W j - col mat tr Y n W' j))
    (mul_nonneg hK hY.ℓ_nonneg) fun j hj => ?_
  set x := Y j (GenX.gvarsT mat tr Y n j (mats mat tr W))
  set x' := Y j (GenX.gvarsT mat tr Y n j (mats mat tr W'))
  have hjT : j < T := lt_of_le_of_lt hj hk
  have h1 : vn (act mat tr (mats mat tr W) j x - act mat tr (mats mat tr W) j x') ≤ K * (ℓ *
      ∑ l ∈ range j, vn (col mat tr Y n W l - col mat tr Y n W' l)) := by
    rw [act_sub, ← sum_stage_gap]
    exact (vn_act_le W j _).trans (mul_le_mul hW (hY.lip n j hjT _ _) (vn_nonneg _) hK)
  have h2 : vn (act mat tr (mats mat tr W) j x' - act mat tr (mats mat tr W') j x') ≤
      β * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
    refine (vn_act_sub_le W W' j x').trans ?_
    have hx : vn x' ≤ β * Real.sqrt n := vn_le_of_abs_le hY.β_nonneg fun i => hY.bdd n j hjT _ i
    calc 1 / Real.sqrt n * Real.sqrt (∑ x, (W x - W' x) ^ 2) * vn x'
        ≤ 1 / Real.sqrt n * Real.sqrt (∑ x, (W x - W' x) ^ 2) * (β * Real.sqrt n) := by gcongr
      _ = 1 / Real.sqrt n * (β * Real.sqrt n) * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by ring
      _ ≤ β * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
          gcongr
          exact inv_sqrt_mul_le n hY.β_nonneg
  show vn (col mat tr Y n W j - col mat tr Y n W' j) ≤ _
  rw [col_eq, col_eq]
  refine (vn_sub_le _ (act mat tr (mats mat tr W) j x') _).trans ?_
  linarith

/-- Every G-var is bounded by `opMax` times the input bound, in Euclidean norm. -/
lemma vn_col_le (hY : BLip Y T ℓ β) {n : ℕ} (W : Seed mat tr n) {k : ℕ} (hk : k < T) :
    vn (col mat tr Y n W k) ≤ opMax mat tr W * (β * Real.sqrt n) := by
  rw [col_eq]
  exact (vn_act_le W k _).trans (mul_le_mul_of_nonneg_left
    (vn_le_of_abs_le hY.β_nonneg fun i => hY.bdd n k hk _ i) (opNormMax_nonneg _ _ W))

variable (mat tr) in
/-- The operator event of the seed. -/
abbrev ev (n : ℕ) (K : ℝ) : Set (Seed mat tr n) := operatorEvent (S0 mat tr) (ProgramsModes.wd n) K

/-- Relabelling the seed relabels every G-var. -/
lemma col_permute (hY : Equivariant Y) {n : ℕ} (π : Equiv.Perm (Fin n)) (W : Seed mat tr n) (k : ℕ) (i : Fin n) :
    col mat tr Y n (permuteWeights (S0 mat tr) (fun _ => π) W) k i = col mat tr Y n W k (π i) := by
  unfold col
  rw [mats_permute, gvarsT_perm hY]

/-- The event means of the coordinates of a G-var all agree (exchangeability). -/
lemma eventMean_col_eq (hY : BLip Y T ℓ β) {n : ℕ} (K : ℝ) (k : ℕ) (i j : Fin n) :
    eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i) =
      eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k j) := by
  unfold eventMean
  congr 1
  rw [← setIntegral_permute (S0 mat tr) (fun _ => Equiv.swap i j) K (measurable_col hY.meas k i)]
  simp only [col_permute hY.equiv, Equiv.swap_apply_left]

/-- **Coordinate means on the event**: |E[g_i | E]| ≤ K β. -/
lemma abs_eventMean_col_le (hY : BLip Y T ℓ β) {n : ℕ} (hn : 1 ≤ n) {K : ℝ} (hK : 0 ≤ K) {k : ℕ} (hk : k < T)
    (i : Fin n) : |eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i)| ≤ K * β := by
  set E := ev mat tr n K
  set μ := sLaw mat tr n
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hKβ : 0 ≤ K * β := mul_nonneg hK hY.β_nonneg
  have hbd : ∀ W ∈ E, ∀ j, |col mat tr Y n W k j| ≤ K * β * Real.sqrt n := fun W hW j => by
    have hW' := (mem_operatorEvent_iff (S0 mat tr) (ProgramsModes.wd n) hK).1 hW
    refine (abs_le_vn _ j).trans ((vn_col_le hY W hk).trans ?_)
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_right hW' (mul_nonneg hY.β_nonneg (Real.sqrt_nonneg _))
  have hint : ∀ j, IntegrableOn (fun W => col mat tr Y n W k j) E μ := fun j =>
    integrableOn_of_bounded (S0 mat tr) (measurable_col hY.meas k j) K fun W hW => hbd W hW j
  have hsum : ∀ W ∈ E, ‖∑ j, col mat tr Y n W k j‖ ≤ n * (K * β) := fun W hW => by
    rw [Real.norm_eq_abs]
    refine (abs_sum_le_sum_abs _ _).trans ((sum_abs_le_vn _).trans ?_)
    have hW' := (mem_operatorEvent_iff (S0 mat tr) (ProgramsModes.wd n) hK).1 hW
    calc Real.sqrt n * vn (col mat tr Y n W k) ≤ Real.sqrt n * (K * (β * Real.sqrt n)) :=
          mul_le_mul_of_nonneg_left ((vn_col_le hY W hk).trans
            (mul_le_mul_of_nonneg_right hW' (mul_nonneg hY.β_nonneg (Real.sqrt_nonneg _)))) (Real.sqrt_nonneg _)
      _ = (Real.sqrt n * Real.sqrt n) * (K * β) := by ring
      _ = n * (K * β) := by rw [Real.mul_self_sqrt hn0.le]
  have hI := norm_setIntegral_le_of_norm_le_const (μ := μ) (s := E) (measure_lt_top _ _) hsum
  rw [integral_finsetSum _ fun j _ => hint j] at hI
  have hall : (n : ℝ) * eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i) =
      (∑ j, ∫ W in E, col mat tr Y n W k j ∂μ) / (μ E).toReal := by
    rw [sum_div]
    have e : ∀ j, (∫ W in E, col mat tr Y n W k j ∂μ) / (μ E).toReal =
        eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i) := fun j =>
      (eventMean_col_eq hY K k i j).symm
    simp only [e, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases (ENNReal.toReal_nonneg (a := μ E)).eq_or_lt with h0 | hpos
  · have : eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i) = 0 := by
      unfold eventMean
      rw [← h0, div_zero]
    rw [this, abs_zero]
    exact hKβ
  · have h2 : |(n : ℝ) * eventMean (S0 mat tr) (ProgramsModes.wd n) K (fun W => col mat tr Y n W k i)| ≤
        n * (K * β) := by
      rw [hall, abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
      simpa [Measure.real] using hI
    rw [abs_mul, abs_of_pos hn0] at h2
    exact le_of_mul_le_mul_left h2 hn0

/-- The `L^{2a}` bound of the clipped program: Poincaré part, mean part, complement part. -/
def lipM (M : ℕ) (ℓ β : ℝ) (k a : ℕ) : ℝ :=
  (a + Real.sqrt 2) * (β * (1 + Kstar 1 (M + 1) * ℓ) ^ k) + Kstar 1 (M + 1) * β +
    Real.sqrt a * β * (1 + Kstar 1 (M + 1) + 2 * Real.sqrt (2 * (1 * (2 * a) : ℕ)))

lemma lipM_nonneg (M : ℕ) {ℓ β : ℝ} (hℓ : 0 ≤ ℓ) (hβ : 0 ≤ β) (k a : ℕ) : 0 ≤ lipM M ℓ β k a := by
  have := Kstar_nonneg 1 (M + 1)
  unfold lipM
  positivity

/-- **P71 Lemma 7**: width-uniform `L^{2a}` bounds of every coordinate of the clipped program. -/
theorem eLpNorm_col_le (hY : BLip Y T ℓ β) {n : ℕ} (hn : 1 ≤ n) {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a)
    (i : Fin n) :
    eLpNorm (fun W => col mat tr Y n W k i) (2 * a : ℕ) (sLaw mat tr n) ≤ ENNReal.ofReal (lipM M ℓ β k a) := by
  have hB : Balanced (ProgramsModes.wd n) 1 n := Balanced.const hn
  have hJ : ((S0 mat tr).M : ℝ) ≤ M + 1 := by
    show (M : ℝ) ≤ M + 1
    linarith
  have hJ1 : (1 : ℝ) ≤ M + 1 := by linarith [Nat.cast_nonneg (α := ℝ) M]
  have hK := Kstar_nonneg 1 (M + 1)
  have hℓ := hY.ℓ_nonneg
  have hβ := hY.β_nonneg
  set K := Kstar 1 (M + 1)
  set A := ev mat tr n K
  set f : Seed mat tr n → ℝ := fun W => col mat tr Y n W k i
  set μ := eventMean (S0 mat tr) (ProgramsModes.wd n) K f
  have hAm : MeasurableSet A := measurableSet_operatorEvent _ _ K
  have hf : Measurable f := measurable_col hY.meas k i
  have hp : (1 : ℝ≥0∞) ≤ (2 * a : ℕ) := by exact_mod_cast (show 1 ≤ 2 * a by omega)
  have hsplit : f = A.indicator (fun W => f W - μ) + A.indicator (fun _ => μ) + Aᶜ.indicator f := by
    funext W
    by_cases hW : W ∈ A <;> simp [hW]
  have h1 := eLpNorm_event_centered_le (S0 mat tr) hB hJ hJ1 (f := f) (D := β * (1 + K * ℓ) ^ k)
    (by positivity) (fun W hW W' _ => by
      have hW' := (mem_operatorEvent_iff (S0 mat tr) (ProgramsModes.wd n) hK).1 hW
      refine (abs_le_vn (col mat tr Y n W k - col mat tr Y n W' k) i).trans ?_
      refine (vn_col_sub_le hY hK hW' hk).trans (le_of_eq ?_)
      ring) a ha
  have h2 : eLpNorm (A.indicator fun _ => μ) (2 * a : ℕ) (sLaw mat tr n) ≤ ENNReal.ofReal (K * β) := by
    have hμ := abs_eventMean_col_le (mat := mat) (tr := tr) hY hn hK hk i
    refine eLpNorm_le_of_forall_le _ (measurable_const.indicator hAm) fun W => ?_
    by_cases hW : W ∈ A
    · simpa [hW] using hμ
    · simpa [hW] using mul_nonneg hK hβ
  have h3 := eLpNorm_complement_le (P := sLaw mat tr n) (measurable_opNormMax _ _) measurable_const hf
    (opNormMax_nonneg _ _) (fun _ => zero_le_one) (indepFun_const_right _ 1) (R := 1) (ν := n) (K := K)
    (Ecoef := β) (Ip := 1) (d := 1) zero_le_one (Nat.cast_nonneg n) ha le_rfl hβ zero_le_one (by positivity)
    (opNormMax_tail_Kstar_zero _ _ hB hJ hJ1)
    (fun W => by
      rw [mul_one, pow_one, one_mul]
      refine (abs_le_vn _ i).trans ((vn_col_le hY W hk).trans ?_)
      have := opNormMax_nonneg (S0 mat tr) (ProgramsModes.wd n) W
      have := Real.sqrt_nonneg n
      nlinarith)
    (eLpNorm_add_opNormMax_le _ _ hB hJ hJ1 (a := 1 * (2 * a)) (by omega) zero_le_one)
    (eLpNorm_le_of_forall_le _ measurable_const fun _ => by simp)
  rw [← compl_operatorEvent_eq _ _ hK] at h3
  have e1 : Real.sqrt (1 * ((2 * a : ℕ) : ℝ) / 2) = Real.sqrt a := by
    congr 1
    push_cast
    ring
  rw [e1] at h3
  have hsum : eLpNorm f (2 * a : ℕ) (sLaw mat tr n) ≤
      eLpNorm (A.indicator fun W => f W - μ) (2 * a : ℕ) (sLaw mat tr n) +
        eLpNorm (A.indicator fun _ => μ) (2 * a : ℕ) (sLaw mat tr n) +
        eLpNorm (Aᶜ.indicator f) (2 * a : ℕ) (sLaw mat tr n) := by
    conv_lhs => rw [hsplit]
    exact (eLpNorm_add_le hp).trans (add_le_add (eLpNorm_add_le hp) le_rfl)
  refine hsum.trans ((add_le_add (add_le_add h1 h2) h3).trans_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  unfold lipM
  ring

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
