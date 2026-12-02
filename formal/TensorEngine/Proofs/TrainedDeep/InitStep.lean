/- One block's step at Gaussian init, on the block coordinates, with moments kept in [0, ∞] (`mq`, the L^q norm of a
   nonnegative function, so mq q (ms v) is the squared L^(2q) norm of rms v). A fresh Gaussian matrix costs
   2 a² m (1 + 2q/n) (`mq_fresh`); block l's two matrices are integrated in turn (`block_step_val`, `block_step`). -/
import TensorEngine.Proofs.TrainedDeep.GaussShift
import TensorEngine.Proofs.TrainedDeep.InitLaw

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Trained.Witness

/-- The L^q norm (∫ f^q)^(1/q) of a nonnegative f, in [0, ∞]. -/
noncomputable def mq {α : Type*} [MeasurableSpace α] (μ : Measure α) (q : ℕ) (f : α → ℝ) : ℝ≥0∞ :=
  (∫⁻ x, ENNReal.ofReal (f x) ^ q ∂μ) ^ (1 / (q : ℝ))

section Mq

variable {α : Type*} [MeasurableSpace α] {μ : Measure α} {q : ℕ}

theorem mq_mono {f g : α → ℝ} (h : ∀ x, f x ≤ g x) : mq μ q f ≤ mq μ q g :=
  ENNReal.rpow_le_rpow (lintegral_mono fun x => pow_le_pow_left₀ bot_le (ENNReal.ofReal_le_ofReal (h x)) q)
    (by positivity)

theorem rpow_pow_inv {x : ℝ≥0∞} (hq : 0 < q) : (x ^ q) ^ (1 / (q : ℝ)) = x := by
  rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul, mul_one_div_cancel (by exact_mod_cast hq.ne'), ENNReal.rpow_one]

theorem mq_const_mul {c : ℝ} (hc : 0 ≤ c) (hq : 0 < q) (f : α → ℝ) :
    mq μ q (fun x => c * f x) = ENNReal.ofReal c * mq μ q f := by
  simp only [mq, ENNReal.ofReal_mul hc, mul_pow]
  rw [lintegral_const_mul' _ _ (ENNReal.pow_ne_top ENNReal.ofReal_ne_top),
    ENNReal.mul_rpow_of_nonneg _ _ (by positivity), rpow_pow_inv hq]

theorem mq_const [IsProbabilityMeasure μ] {c : ℝ} (hq : 0 < q) : mq μ q (fun _ => c) = ENNReal.ofReal c := by
  simp only [mq, lintegral_const, measure_univ, mul_one]
  exact rpow_pow_inv hq

/-- Minkowski at q, with a constant on the second term. -/
theorem mq_add_le {f g : α → ℝ} (hf : Measurable f) (hg : Measurable g) (hf0 : ∀ x, 0 ≤ f x)
    (hg0 : ∀ x, 0 ≤ g x) {c : ℝ} (hc : 0 ≤ c) (hq : 0 < q) :
    mq μ q (fun x => f x + c * g x) ≤ mq μ q f + ENNReal.ofReal c * mq μ q g := by
  rw [← mq_const_mul hc hq]
  have hm := ENNReal.lintegral_Lp_add_le (μ := μ) (p := q) (ENNReal.measurable_ofReal.comp hf).aemeasurable
    (ENNReal.measurable_ofReal.comp (hg.const_mul c)).aemeasurable (by exact_mod_cast hq)
  simp only [Pi.add_apply, Function.comp_apply, ENNReal.rpow_natCast] at hm
  simp only [mq]
  convert hm using 4 with x
  rw [ENNReal.ofReal_add (hf0 x) (mul_nonneg hc (hg0 x))]

end Mq

/-! ### a fresh Gaussian matrix -/

theorem ms_eq_sumSq (n : ℕ) (v : Fin n → ℝ) : ms n v = Ops.sumSq n v / n := by
  rw [Ops.sumSq_eq]
  exact Ops.meanSquare_eq n v

theorem sumSq_eq_ms (m : ℕ) (b : Fin m → ℝ) : Ops.sumSq m b = m * ms m b := by
  rcases Nat.eq_zero_or_pos m with h | h
  · subst h
    simp [Ops.sumSq_eq]
  · rw [ms_eq_sumSq, mul_div_cancel₀ _ (by exact_mod_cast h.ne')]

/-- **A fresh standard Gaussian matrix on a fixed vector**: E ms(z + a G b)^q ≤ (ms z + 2 a² m (1 + 2q/n) ms b)^q. -/
theorem lintegral_act_le {n m : ℕ} (hn : 0 < n) (z : Fin n → ℝ) (b : Fin m → ℝ) (a : ℝ) (q : ℕ) :
    ∫⁻ G, ENNReal.ofReal (ms n (fun i => z i + a * ∑ j, G (i, j) * b j)) ^ q ∂gaussPi (Fin n × Fin m) ≤
      ENNReal.ofReal (ms n z + 2 * a ^ 2 * m * (1 + 2 * q / n) * ms m b) ^ q := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  let φ : (Fin n → ℝ) → ℝ≥0∞ := fun v => ENNReal.ofReal (ms n (fun i => z i + a * v i)) ^ q
  have hφ : Measurable φ :=
    ((ENNReal.continuous_ofReal.comp (cont_ms.comp (continuous_pi fun i => by fun_prop))).measurable).pow_const q
  have hact : Measurable fun G : Fin n × Fin m → ℝ => fun i => ∑ j, G (i, j) * b j :=
    (continuous_pi fun i => by fun_prop).measurable
  have hsm : Measurable fun g : Fin n → ℝ => Real.sqrt (Ops.sumSq m b) • g := (continuous_const_smul _).measurable
  let a' := a * Real.sqrt (Ops.sumSq m b)
  let F : (Fin n → ℝ) → ℝ := fun g => Ops.sumSq n (z + a' • g) ^ q / (n : ℝ) ^ q
  have hshift := gauss_shift_even z a' q
  have hF : ∀ g, φ (Real.sqrt (Ops.sumSq m b) • g) = ENNReal.ofReal (F g) := fun g => by
    have e : (fun i => z i + a * (Real.sqrt (Ops.sumSq m b) • g) i) = z + a' • g := by
      funext i
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, a']
      ring
    simp only [φ, F, e, ms_eq_sumSq, ← div_pow]
    exact (ENNReal.ofReal_pow (div_nonneg (Ops.sumSq_nonneg _ _) hnR.le) q).symm
  have hs : 0 ≤ Ops.sumSq m b := Ops.sumSq_nonneg m b
  calc ∫⁻ G, φ (fun i => ∑ j, G (i, j) * b j) ∂gaussPi (Fin n × Fin m)
      = ∫⁻ v, φ v ∂(Programs.stdPi n).map (fun g => Real.sqrt (Ops.sumSq m b) • g) := by
        rw [← act_law, lintegral_map hφ hact]
    _ = ∫⁻ g, ENNReal.ofReal (F g) ∂Programs.stdPi n := by
        rw [lintegral_map hφ hsm]
        exact lintegral_congr fun g => hF g
    _ = ENNReal.ofReal (∫ g, F g ∂Programs.stdPi n) :=
        (ofReal_integral_eq_lintegral_ofReal (hshift.1.div_const _)
          (ae_of_all _ fun g => div_nonneg (pow_nonneg (Ops.sumSq_nonneg _ _) q)
            (pow_nonneg hnR.le q))).symm
    _ ≤ ENNReal.ofReal ((Ops.sumSq n z + 2 * a' ^ 2 * ((n : ℝ) + 2 * q)) ^ q / (n : ℝ) ^ q) := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [integral_div]
        exact div_le_div_of_nonneg_right hshift.2 (pow_nonneg hnR.le q)
    _ = _ := by
        have h0 := ms_nonneg n z
        have h1 := ms_nonneg m b
        rw [← div_pow, ← ENNReal.ofReal_pow (by positivity)]
        congr 2
        simp only [a', mul_pow, Real.sq_sqrt hs]
        rw [sumSq_eq_ms m b, ms_eq_sumSq n z]
        field_simp

/-- **One fresh matrix**: if Z and h read only S and the block e avoids S, adding a G h costs
    2 a² m (1 + 2q/n) mq(ms h). -/
theorem mq_fresh {ι : Type} [Fintype ι] [DecidableEq ι] {n m q : ℕ} (hn : 0 < n) (hq : 0 < q) (S : Finset ι)
    {e : Fin n × Fin m → ι} (he : Function.Injective e) (hS : ∀ c, e c ∉ S) {Z : (ι → ℝ) → Fin n → ℝ}
    {h : (ι → ℝ) → Fin m → ℝ} (hZ : Measurable Z) (hh : Measurable h) (hZd : ReadsOnly S Z) (hhd : ReadsOnly S h)
    (a : ℝ) :
    mq (gaussPi ι) q (fun ω => ms n (fun i => Z ω i + a * ∑ j, ω (e (i, j)) * h ω j)) ≤
      mq (gaussPi ι) q (fun ω => ms n (Z ω)) +
        ENNReal.ofReal (2 * a ^ 2 * m * (1 + 2 * q / n)) * mq (gaussPi ι) q (fun ω => ms m (h ω)) := by
  have hκ : 0 ≤ 2 * a ^ 2 * m * (1 + 2 * q / n) := by positivity
  let f : ((Fin n → ℝ) × (Fin m → ℝ)) × (Fin n × Fin m → ℝ) → ℝ≥0∞ := fun p =>
    ENNReal.ofReal (ms n (fun i => p.1.1 i + a * ∑ j, p.2 (i, j) * p.1.2 j)) ^ q
  have hf : Measurable f :=
    ((ENNReal.continuous_ofReal.comp (cont_ms.comp (continuous_pi fun i => by fun_prop))).measurable).pow_const q
  have hsplit := lintegral_fresh S he hS (hZ.prodMk hh) (hZd.pair hhd) hf
  have hle : ∫⁻ ω, ENNReal.ofReal (ms n (fun i => Z ω i + a * ∑ j, ω (e (i, j)) * h ω j)) ^ q ∂gaussPi ι ≤
      ∫⁻ ω, ENNReal.ofReal (ms n (Z ω) + 2 * a ^ 2 * m * (1 + 2 * q / n) * ms m (h ω)) ^ q ∂gaussPi ι := by
    refine (le_of_eq hsplit).trans (lintegral_mono fun ω => ?_)
    exact lintegral_act_le hn (Z ω) (h ω) a q
  refine (ENNReal.rpow_le_rpow hle (by positivity)).trans ?_
  have hadd := mq_add_le (μ := gaussPi ι) (cont_ms.measurable.comp hZ) (cont_ms.measurable.comp hh)
    (fun ω => ms_nonneg n (Z ω)) (fun ω => ms_nonneg m (h ω)) hκ hq
  simp only [mq, Function.comp_apply] at hadd
  simpa only [mq, mul_assoc] using hadd

/-! ### one block on the canonical coordinates -/

theorem linear_coords {p q' : ℕ} {ι : Type} (k s : ℝ) (ω : ι → ℝ) (e : Fin p × Fin q' → ι) (x : Fin q' → ℝ)
    (i : Fin p) : Ops.linear k (fun i j => s * ω (e (i, j))) x i = k * s * ∑ j, ω (e (i, j)) * x j := by
  simp only [Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

private theorem linear_sub {p q' : ℕ} (k : ℝ) (W : Fin p → Fin q' → ℝ) (u v : Fin q' → ℝ) :
    (fun i => Ops.linear k W u i - Ops.linear k W v i) = Ops.linear k W (fun j => u j - v j) :=
  funext fun i => by simp only [Ops.linear_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

/-- The step envelope uses a squared gain of four over positive epsilon for the real RMSNorm change.
    Positive epsilon guarantees regular endpoints, for example distinct nonzero inputs at init or in training. -/
theorem ms_rmsnorm_diff_le {k : ℕ} {eps : ℝ} (heps : 0 < eps) (y y' : Fin k → ℝ) :
    ms k (fun j => Ops.rmsnorm eps y j - Ops.rmsnorm eps y' j) ≤ 4 / eps * ms k (fun j => y j - y' j) := by
  have h := ms_rmsnorm_change k eps heps y' (fun j => y j - y' j)
  simp only [add_sub_cancel] at h
  exact h.trans
    (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by norm_num) heps.le) (ms_nonneg _ _))

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's mq-cost of one step: the product of its two matrices' `mq_fresh` costs. -/
noncomputable def kap (N : ℝ) (q l : ℕ) : ℝ :=
  2 * (M.kres N * (M.Wb l).kf N * (M.Wb l).sd N) ^ 2 * m N * (1 + 2 * q / n N) *
    (2 * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 * n N * (1 + 2 * q / m N))

theorem kap_nonneg (N : ℝ) (q l : ℕ) : 0 ≤ M.kap N q l := by
  unfold kap
  positivity

variable {N : ℝ} {L : ℕ}

theorem cB_eq (l : Fin L) (ω : BlkIdx L (n N) (m N) → ℝ) :
    M.cB N ω l = fun i j => (M.Wb l).sd N * ω (eB l (i, j)) := rfl

/-- The branch's change is the second matrix on the hidden change. -/
theorem cU_sub (l : Fin L) (ω : BlkIdx L (n N) (m N) → ℝ) (y y' : Fin (n N) → ℝ) :
    (fun i => M.cU N ω l y i - M.cU N ω l y' i) =
      Ops.linear ((M.Wb l).kf N) (M.cB N ω l) (fun j => M.cH N ω l y j - M.cH N ω l y' j) :=
  linear_sub _ _ _ _

/-- **The first matrix of block l on a vector read from the earlier blocks.** -/
theorem mq_hidden (hm : 0 < m N) (l : Fin L) {q : ℕ} (hq : 0 < q) {u : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ}
    (hu : Measurable u) (hud : ReadsOnly (past L (n N) (m N) (2 * l)) u) :
    mq (gaussPi _) q (fun ω => ms (m N) (Ops.linear ((M.Wa l).kf N) (M.cA N ω l) (u ω))) ≤
      ENNReal.ofReal (2 * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 * n N * (1 + 2 * q / m N)) *
        mq (gaussPi _) q (fun ω => ms (n N) (u ω)) := by
  have h := mq_fresh hm hq _ (eA_inj l) (eA_notMem l) (Z := fun _ _ => 0) measurable_const hu
    (ReadsOnly.const _) hud ((M.Wa l).kf N * (M.Wa l).sd N)
  have e0 : mq (gaussPi (BlkIdx L (n N) (m N))) q (fun _ => ms (m N) (fun _ => (0 : ℝ))) = 0 := by
    rw [mq_const hq, ms_zero', ENNReal.ofReal_zero]
  rw [e0, zero_add] at h
  refine le_of_eq_of_le ?_ h
  congr 1
  funext ω
  congr 1
  funext i
  rw [zero_add]
  exact linear_coords _ _ ω (eA l) (u ω) i

/-- **The second matrix of block l on a hidden vector** read from the earlier blocks and block l's first matrix. -/
theorem mq_branch (hn : 0 < n N) (l : Fin L) {q : ℕ} (hq : 0 < q) {Z : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ}
    {h : (BlkIdx L (n N) (m N) → ℝ) → Fin (m N) → ℝ} (hZ : Measurable Z) (hh : Measurable h)
    (hZd : ReadsOnly (past L (n N) (m N) (2 * l)) Z) (hhd : ReadsOnly (past L (n N) (m N) (2 * l + 1)) h) :
    mq (gaussPi _) q (fun ω => ms (n N) (fun i => Z ω i + M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω l) (h ω) i)) ≤
      mq (gaussPi _) q (fun ω => ms (n N) (Z ω)) +
        ENNReal.ofReal (2 * (M.kres N * (M.Wb l).kf N * (M.Wb l).sd N) ^ 2 * m N * (1 + 2 * q / n N)) *
          mq (gaussPi _) q (fun ω => ms (m N) (h ω)) := by
  have e : ∀ ω, (fun i => Z ω i + M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω l) (h ω) i) =
      fun i => Z ω i + M.kres N * (M.Wb l).kf N * (M.Wb l).sd N * ∑ j, ω (eB l (i, j)) * h ω j :=
    fun ω => funext fun i => by
      rw [cB_eq, linear_coords]
      ring
  simp only [e]
  exact mq_fresh hn hq _ (eB_inj l) (eB_notMem l) hZ hh (hZd.mono (past_mono (by omega))) hhd _

/-- The block's hidden vector costs at most the first matrix on the normalised input. -/
theorem mq_cH_le (heps : 0 < M.eps) (hm : 0 < m N) (l : Fin L) {q : ℕ} (hq : 0 < q)
    {X : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ} (hX : Measurable X)
    (hXd : ReadsOnly (past L (n N) (m N) (2 * l)) X) :
    mq (gaussPi _) q (fun ω => ms (m N) (M.cH N ω l (X ω))) ≤
      ENNReal.ofReal (2 * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 * n N * (1 + 2 * q / m N)) := by
  refine (mq_mono fun ω => ms_relu_le _ _).trans ?_
  refine (M.mq_hidden hm l hq ((cont_rmsnorm heps).measurable.comp hX)
    fun ω ω' h => congrArg (Ops.rmsnorm M.eps) (hXd ω ω' h)).trans ?_
  refine (mul_le_mul' le_rfl (mq_mono fun ω => ms_rmsnorm_le _ _ heps.le (X ω))).trans ?_
  rw [mq_const hq, ENNReal.ofReal_one, mul_one]

/-- relu is 1-Lipschitz: the hidden change is at most the first matrix on the normalised inputs' change. -/
theorem ms_cH_sub_le (l : Fin L) (ω : BlkIdx L (n N) (m N) → ℝ) (y y' : Fin (n N) → ℝ) :
    ms (m N) (fun j => M.cH N ω l y j - M.cH N ω l y' j) ≤
      ms (m N) (Ops.linear ((M.Wa l).kf N) (M.cA N ω l)
        (fun j => Ops.rmsnorm M.eps y j - Ops.rmsnorm M.eps y' j)) := by
  rw [← linear_sub]
  have h := ms_relu_change (m N) (Ops.linear ((M.Wa l).kf N) (M.cA N ω l) (Ops.rmsnorm M.eps y'))
    (fun i => Ops.linear ((M.Wa l).kf N) (M.cA N ω l) (Ops.rmsnorm M.eps y) i -
      Ops.linear ((M.Wa l).kf N) (M.cA N ω l) (Ops.rmsnorm M.eps y') i)
  simp only [add_sub_cancel] at h
  exact h

/-- The block's hidden change costs at most (4/ε) times the inputs' difference, through the first matrix. -/
theorem mq_cH_sub_le (heps : 0 < M.eps) (hm : 0 < m N) (l : Fin L) {q : ℕ} (hq : 0 < q)
    {X Y : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ} (hX : Measurable X) (hY : Measurable Y)
    (hXd : ReadsOnly (past L (n N) (m N) (2 * l)) X) (hYd : ReadsOnly (past L (n N) (m N) (2 * l)) Y) :
    mq (gaussPi _) q (fun ω => ms (m N) (fun j => M.cH N ω l (X ω) j - M.cH N ω l (Y ω) j)) ≤
      ENNReal.ofReal (2 * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 * n N * (1 + 2 * q / m N)) *
        (ENNReal.ofReal (4 / M.eps) * mq (gaussPi _) q (fun ω => ms (n N) (fun i => X ω i - Y ω i))) := by
  have hu : Measurable fun ω j => Ops.rmsnorm M.eps (X ω) j - Ops.rmsnorm M.eps (Y ω) j :=
    ((cont_rmsnorm heps).measurable.comp hX).sub ((cont_rmsnorm heps).measurable.comp hY)
  have hud : ReadsOnly (past L (n N) (m N) (2 * l)) fun ω j =>
      Ops.rmsnorm M.eps (X ω) j - Ops.rmsnorm M.eps (Y ω) j := fun ω ω' h => by
    simp only [hXd ω ω' h, hYd ω ω' h]
  refine (mq_mono fun ω => M.ms_cH_sub_le l ω (X ω) (Y ω)).trans
    ((M.mq_hidden hm l hq hu hud).trans (mul_le_mul' le_rfl ?_))
  exact (mq_mono fun ω => ms_rmsnorm_diff_le heps (X ω) (Y ω)).trans (le_of_eq (mq_const_mul (by positivity) hq _))

/-- **Block l's value step**: Z and X read from the earlier blocks; adding k B_l relu(A_l N(X)) costs `kap`. -/
theorem block_step_val (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) (l : Fin L) {q : ℕ} (hq : 0 < q)
    {Z X : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ} (hZ : Measurable Z) (hX : Measurable X)
    (hZd : ReadsOnly (past L (n N) (m N) (2 * l)) Z) (hXd : ReadsOnly (past L (n N) (m N) (2 * l)) X) :
    mq (gaussPi _) q (fun ω => ms (n N) (fun i => Z ω i + M.kres N * M.cU N ω l (X ω) i)) ≤
      mq (gaussPi _) q (fun ω => ms (n N) (Z ω)) + ENNReal.ofReal (M.kap N q l) := by
  have hhd : ReadsOnly (past L (n N) (m N) (2 * l + 1)) fun ω => M.cH N ω l (X ω) := fun ω ω' h => by
    show M.cH N ω l (X ω) = M.cH N ω' l (X ω')
    rw [hXd.mono (past_mono (by omega)) ω ω' h]
    exact M.cH_congr l (fun c => h _ (eA_mem l c)) _
  refine (M.mq_branch hn l hq (h := fun ω => M.cH N ω l (X ω)) hZ
    ((M.cont_cH heps l).measurable.comp (measurable_id.prodMk hX)) hZd hhd).trans
    (add_le_add le_rfl ((mul_le_mul' le_rfl (M.mq_cH_le heps hm l hq hX hXd)).trans (le_of_eq ?_)))
  rw [← ENNReal.ofReal_mul (by positivity)]
  rfl

/-- **Block l's difference step**: Z, X, Y read from the earlier blocks; adding k (B_l relu(A_l N(X)) -
    B_l relu(A_l N(Y))) costs `kap` (4/ε) times the mq difference of X and Y (ε = `M.eps`). -/
theorem block_step (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) (l : Fin L) {q : ℕ} (hq : 0 < q)
    {Z X Y : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ} (hZ : Measurable Z) (hX : Measurable X)
    (hY : Measurable Y) (hZd : ReadsOnly (past L (n N) (m N) (2 * l)) Z)
    (hXd : ReadsOnly (past L (n N) (m N) (2 * l)) X) (hYd : ReadsOnly (past L (n N) (m N) (2 * l)) Y) :
    mq (gaussPi _) q (fun ω => ms (n N) (fun i => Z ω i + M.kres N * (M.cU N ω l (X ω) i - M.cU N ω l (Y ω) i))) ≤
      mq (gaussPi _) q (fun ω => ms (n N) (Z ω)) +
        ENNReal.ofReal (M.kap N q l * (4 / M.eps)) * mq (gaussPi _) q (fun ω => ms (n N) (fun i => X ω i - Y ω i)) := by
  let h : (BlkIdx L (n N) (m N) → ℝ) → Fin (m N) → ℝ := fun ω j => M.cH N ω l (X ω) j - M.cH N ω l (Y ω) j
  have hh : Measurable h := ((M.cont_cH heps l).measurable.comp (measurable_id.prodMk hX)).sub
    ((M.cont_cH heps l).measurable.comp (measurable_id.prodMk hY))
  have hsub : past L (n N) (m N) (2 * l) ⊆ past L (n N) (m N) (2 * l + 1) := past_mono (by omega)
  have hhd : ReadsOnly (past L (n N) (m N) (2 * l + 1)) h := fun ω ω' hω => by
    simp only [h, hXd.mono hsub ω ω' hω, hYd.mono hsub ω ω' hω,
      M.cH_congr l (fun c => hω _ (eA_mem l c)) (X ω'), M.cH_congr l (fun c => hω _ (eA_mem l c)) (Y ω')]
  have e : ∀ ω, (fun i => Z ω i + M.kres N * (M.cU N ω l (X ω) i - M.cU N ω l (Y ω) i)) =
      fun i => Z ω i + M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω l) (h ω) i :=
    fun ω => funext fun i => by
      rw [← congrFun (M.cU_sub l ω (X ω) (Y ω)) i]
  simp only [e]
  refine (M.mq_branch hn l hq hZ hh hZd hhd).trans (add_le_add le_rfl ((mul_le_mul' le_rfl
    (M.mq_cH_sub_le heps hm l hq hX hY hXd hYd)).trans (le_of_eq ?_)))
  rw [← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
  rfl

end PNNet

end TensorEngine.Rules.TrainedDeep
