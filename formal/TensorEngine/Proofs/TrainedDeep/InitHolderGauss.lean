/- P154 B3 and the assembly: `PNInitHolder` at Gaussian init. On the block coordinates under the product Gaussian, the
   flow of the canonical init maps over d steps from deterministic x, y is built one block at a time (`block_step`):
   its difference grows by at most (1 + κ 4/ε) per step in mq, its displacement by κ, and the difference of
   displacements by κ (4/ε) (1 + κ 4/ε)^d |x - y|² (`flow_moments`), with κ = k² κ0 the per-block cost. With
   k² L ≤ Bc and the grid of 2^⌈log₂ L⌉ ≤ 2L steps this is every dyadic displacement's moment bound (6) at
   p = 2q, with a constant that depends on Bc, κ0 and ε only (`dyMom_Fcan`). Each draw's displacements are bounded
   and Lipschitz (`drawRegular_Fcan`), so the chaining (`dyadicHolder_of_moments`) gives a Hölder constant K with an
   L^p bound at every draw; pulled back through the block law, it is `PNInitHolder` (`pnInitHolder_of_blockLaw`). -/
import TensorEngine.Proofs.TrainedDeep.BallHolder
import TensorEngine.Proofs.TrainedDeep.InitStep

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Trained.Witness

theorem rmsSN_apply (n : ℕ) (v : Fin n → ℝ) : rmsSN n v = Real.sqrt (ms n v) := rfl

/-! ### L^p bounds from mq -/

section PB

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

theorem PBound.mono {p : ℕ} {f : α → ℝ} {C C' : ℝ} (h : PBound μ p f C) (hC : C ≤ C') : PBound μ p f C' :=
  ⟨h.1, h.2.trans hC⟩

theorem PBound.min {p : ℕ} {f : α → ℝ} {C C' : ℝ} (h : PBound μ p f C) (h' : PBound μ p f C') :
    PBound μ p f (min C C') :=
  ⟨h.1, le_min h.2 h'.2⟩

/-- An mq bound on ms D is an L^(2q) bound on rms D. -/
theorem pbound_of_mq {n q : ℕ} (hq : 0 < q) {D : α → Fin n → ℝ} (hD : Measurable D) {b : ℝ} (hb : 0 ≤ b)
    (h : mq μ q (fun ω => ms n (D ω)) ≤ ENNReal.ofReal b) :
    PBound μ (2 * q) (fun ω => rmsSN n (D ω)) (Real.sqrt b) := by
  have hm : AEStronglyMeasurable (fun ω => rmsSN n (D ω)) μ :=
    ((Real.continuous_sqrt.comp cont_ms).measurable.comp hD).aestronglyMeasurable
  have hp0 : ((2 * q : ℕ) : ℝ≥0∞) ≠ 0 := by exact_mod_cast (by omega : 2 * q ≠ 0)
  have he : eLpNorm (fun ω => rmsSN n (D ω)) ((2 * q : ℕ) : ℝ≥0∞) μ =
      mq μ q (fun ω => ms n (D ω)) ^ (1 / 2 : ℝ) := by
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hp0 (ENNReal.natCast_ne_top _) hm, mq, ← ENNReal.rpow_mul,
      ENNReal.toReal_natCast]
    congr 1
    · refine lintegral_congr fun ω => ?_
      rw [rmsSN_apply, Real.enorm_eq_ofReal (Real.sqrt_nonneg _), ENNReal.rpow_natCast,
        ← ENNReal.ofReal_pow (Real.sqrt_nonneg _), ← ENNReal.ofReal_pow (ms_nonneg n (D ω)), pow_mul,
        Real.sq_sqrt (ms_nonneg n (D ω))]
    · push_cast
      field_simp
  have key : eLpNorm (fun ω => rmsSN n (D ω)) ((2 * q : ℕ) : ℝ≥0∞) μ ≤ ENNReal.ofReal (Real.sqrt b) := by
    rw [he, Real.sqrt_eq_rpow, ← ENNReal.ofReal_rpow_of_nonneg hb (by norm_num)]
    exact ENNReal.rpow_le_rpow h (by norm_num)
  exact ⟨key.trans_lt ENNReal.ofReal_lt_top, ENNReal.toReal_le_of_le_ofReal (Real.sqrt_nonneg _) key⟩

/-- The mq recursion's step in reals: a ≤ b + c d with b, d bounded gives a ≤ u + c' v. -/
theorem le_ofReal_step {a b d : ℝ≥0∞} {u v c c' : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (hc : 0 ≤ c) (hcc : c ≤ c')
    (h : a ≤ b + ENNReal.ofReal c * d) (hb : b ≤ ENNReal.ofReal u) (hd : d ≤ ENNReal.ofReal v) :
    a ≤ ENNReal.ofReal (u + c' * v) := by
  refine h.trans ((add_le_add hb (mul_le_mul' (ENNReal.ofReal_le_ofReal hcc) hd)).trans (le_of_eq ?_))
  rw [← ENNReal.ofReal_mul (hc.trans hcc), ← ENNReal.ofReal_add hu (mul_nonneg (hc.trans hcc) hv)]

end PB

/-! ### the flow of the canonical maps -/

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3) {N : ℝ} {L : ℕ}

theorem Fcan_of_lt {l : ℕ} (hl : l < L) (ω : BlkIdx L (n N) (m N) → ℝ) (y : Fin (n N) → ℝ) :
    M.Fcan N L ω l y = fun i => y i + M.kres N * M.cU N ω ⟨l, hl⟩ y i := by
  unfold Fcan
  rw [dif_pos hl]

theorem Fcan_of_ge {l : ℕ} (hl : ¬l < L) (ω : BlkIdx L (n N) (m N) → ℝ) (y : Fin (n N) → ℝ) :
    M.Fcan N L ω l y = y := by
  unfold Fcan
  rw [dif_neg hl]

theorem cont_Fcan (heps : 0 < M.eps) (l : ℕ) :
    Continuous fun p : (BlkIdx L (n N) (m N) → ℝ) × (Fin (n N) → ℝ) => M.Fcan N L p.1 l p.2 := by
  by_cases hl : l < L
  · simp only [M.Fcan_of_lt hl]
    exact continuous_pi fun i => ((continuous_apply i).comp continuous_snd).add
      (continuous_const.mul ((continuous_apply i).comp (M.cont_cU heps ⟨l, hl⟩)))
  · simp only [M.Fcan_of_ge hl]
    exact continuous_snd

theorem cont_flow (heps : 0 < M.eps) (a : ℕ) : ∀ i,
    Continuous fun p : (BlkIdx L (n N) (m N) → ℝ) × (Fin (n N) → ℝ) => Sewing.flow (M.Fcan N L p.1) a i p.2
  | 0 => continuous_snd
  | i + 1 => (M.cont_Fcan heps (a + i)).comp (continuous_fst.prodMk (cont_flow heps a i))

theorem measurable_flow (heps : 0 < M.eps) (a i : ℕ) (x : Fin (n N) → ℝ) :
    Measurable fun ω : BlkIdx L (n N) (m N) → ℝ => Sewing.flow (M.Fcan N L ω) a i x :=
  (M.cont_flow heps a i).measurable.comp (measurable_id.prodMk measurable_const)

/-- Block l's map reads only the coordinates of blocks ≤ l. -/
theorem Fcan_congr (l : ℕ) {ω ω' : BlkIdx L (n N) (m N) → ℝ}
    (h : ∀ c ∈ past L (n N) (m N) (2 * l + 2), ω c = ω' c) : M.Fcan N L ω l = M.Fcan N L ω' l := by
  funext y
  by_cases hl : l < L
  · have hA : M.cA N ω ⟨l, hl⟩ = M.cA N ω' ⟨l, hl⟩ := funext fun i => funext fun j => by
      simp only [cA]
      rw [h _ (by simp [past])]
    have hB : M.cB N ω ⟨l, hl⟩ = M.cB N ω' ⟨l, hl⟩ := funext fun i => funext fun j => by
      simp only [cB]
      rw [h _ (by simp [past])]
    simp only [M.Fcan_of_lt hl, cU, cH, hA, hB]
  · simp only [M.Fcan_of_ge hl]

/-- The flow over steps a, …, a + i - 1 reads only the coordinates of blocks < a + i. -/
theorem flow_reads (a : ℕ) (x : Fin (n N) → ℝ) : ∀ i,
    ReadsOnly (past L (n N) (m N) (2 * (a + i))) fun ω => Sewing.flow (M.Fcan N L ω) a i x
  | 0 => fun _ _ _ => rfl
  | i + 1 => fun ω ω' h => by
      show M.Fcan N L ω (a + i) (Sewing.flow (M.Fcan N L ω) a i x) =
        M.Fcan N L ω' (a + i) (Sewing.flow (M.Fcan N L ω') a i x)
      have e : Sewing.flow (M.Fcan N L ω) a i x = Sewing.flow (M.Fcan N L ω') a i x :=
        flow_reads a x i ω ω' fun c hc => h c (past_mono (by omega) hc)
      rw [e, M.Fcan_congr (a + i) fun c hc => h c (past_mono (by omega) hc)]

theorem readsOnly_sub {t : ℕ} {X Y : (BlkIdx L (n N) (m N) → ℝ) → Fin (n N) → ℝ}
    (hX : ReadsOnly (past L (n N) (m N) t) X) (hY : ReadsOnly (past L (n N) (m N) t) Y) :
    ReadsOnly (past L (n N) (m N) t) fun ω j => X ω j - Y ω j := fun ω ω' h => by
  show (fun j => X ω j - Y ω j) = fun j => X ω' j - Y ω' j
  rw [hX ω ω' h, hY ω ω' h]

/-- **The flow's moments** from deterministic x, y over i steps from a, with every block's cost at most κ:
    mq|X - Y|² ≤ ρ^i |x - y|², mq|X - x|² ≤ i κ, mq|(X - x) - (Y - y)|² ≤ i κ (4/ε) ρ^i |x - y|², ρ = 1 + κ 4/ε. -/
theorem flow_moments (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) {q : ℕ} (hq : 0 < q) {κ : ℝ}
    (hκ0 : 0 ≤ κ) (hκ : ∀ l < L, M.kap N q l ≤ κ) (a : ℕ) (x y : Fin (n N) → ℝ) : ∀ i : ℕ,
    mq (gaussPi (BlkIdx L (n N) (m N))) q (fun ω => ms (n N) (fun j =>
        Sewing.flow (M.Fcan N L ω) a i x j - Sewing.flow (M.Fcan N L ω) a i y j)) ≤
      ENNReal.ofReal ((1 + κ * (4 / M.eps)) ^ i * ms (n N) (fun j => x j - y j)) ∧
    mq (gaussPi (BlkIdx L (n N) (m N))) q (fun ω => ms (n N) (fun j => Sewing.flow (M.Fcan N L ω) a i x j - x j)) ≤
      ENNReal.ofReal (i * κ) ∧
    mq (gaussPi (BlkIdx L (n N) (m N))) q (fun ω => ms (n N) (fun j =>
        (Sewing.flow (M.Fcan N L ω) a i x j - x j) - (Sewing.flow (M.Fcan N L ω) a i y j - y j))) ≤
      ENNReal.ofReal (i * (κ * (4 / M.eps)) * (1 + κ * (4 / M.eps)) ^ i * ms (n N) (fun j => x j - y j))
  | 0 => by
    simp only [Sewing.flow, sub_self, ms_zero', mq_const hq, pow_zero, one_mul, CharP.cast_eq_zero, zero_mul,
      le_refl, and_self]
  | i + 1 => by
    obtain ⟨hD, hV, hW⟩ := flow_moments heps hn hm hq hκ0 hκ a x y i
    have hε : 0 ≤ 4 / M.eps := by positivity
    have hκε : 0 ≤ κ * (4 / M.eps) := mul_nonneg hκ0 hε
    have hρ : 1 ≤ 1 + κ * (4 / M.eps) := le_add_of_nonneg_right hκε
    have hms := ms_nonneg (n N) (fun j => x j - y j)
    have hρi : (1 + κ * (4 / M.eps)) ^ i ≤ (1 + κ * (4 / M.eps)) ^ (i + 1) := pow_le_pow_right₀ hρ (by omega)
    have hρ0 : 0 ≤ (1 + κ * (4 / M.eps)) ^ i := pow_nonneg (by linarith) i
    have hi0 : (0 : ℝ) ≤ i := Nat.cast_nonneg i
    push_cast
    by_cases hl : a + i < L
    · let X := fun ω : BlkIdx L (n N) (m N) → ℝ => Sewing.flow (M.Fcan N L ω) a i x
      let Y := fun ω : BlkIdx L (n N) (m N) → ℝ => Sewing.flow (M.Fcan N L ω) a i y
      let l : Fin L := ⟨a + i, hl⟩
      have hX : Measurable X := M.measurable_flow heps a i x
      have hY : Measurable Y := M.measurable_flow heps a i y
      have hXd : ReadsOnly (past L (n N) (m N) (2 * l)) X := M.flow_reads a x i
      have hYd : ReadsOnly (past L (n N) (m N) (2 * l)) Y := M.flow_reads a y i
      have hsucc : ∀ (z : Fin (n N) → ℝ) ω, Sewing.flow (M.Fcan N L ω) a (i + 1) z =
          fun j => Sewing.flow (M.Fcan N L ω) a i z j + M.kres N * M.cU N ω l (Sewing.flow (M.Fcan N L ω) a i z) j :=
        fun z ω => M.Fcan_of_lt hl ω _
      have hk := hκ l hl
      have hk0 := M.kap_nonneg N q l
      have hx : ReadsOnly (past L (n N) (m N) (2 * l)) fun _ : BlkIdx L (n N) (m N) → ℝ => x := fun _ _ _ => rfl
      have hy : ReadsOnly (past L (n N) (m N) (2 * l)) fun _ : BlkIdx L (n N) (m N) → ℝ => y := fun _ _ _ => rfl
      refine ⟨?_, ?_, ?_⟩
      · have hs := M.block_step heps hn hm l hq (hX.sub hY) hX hY (readsOnly_sub hXd hYd) hXd hYd
        have e : (fun ω => ms (n N) (fun j => Sewing.flow (M.Fcan N L ω) a (i + 1) x j -
            Sewing.flow (M.Fcan N L ω) a (i + 1) y j)) = fun ω => ms (n N) (fun j =>
              (X ω j - Y ω j) + M.kres N * (M.cU N ω l (X ω) j - M.cU N ω l (Y ω) j)) := by
          funext ω
          rw [hsucc x ω, hsucc y ω]
          congr 1
          funext j
          ring
        rw [e]
        refine (le_ofReal_step (mul_nonneg hρ0 hms) (mul_nonneg hρ0 hms) (mul_nonneg hk0 hε)
          (mul_le_mul_of_nonneg_right hk hε) hs hD hD).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
        ring
      · have hs := M.block_step_val heps hn hm l hq (hX.sub (measurable_const (a := x))) hX
          (readsOnly_sub hXd hx) hXd
        have e : (fun ω => ms (n N) (fun j => Sewing.flow (M.Fcan N L ω) a (i + 1) x j - x j)) =
            fun ω => ms (n N) (fun j => (X ω j - x j) + M.kres N * M.cU N ω l (X ω) j) := by
          funext ω
          rw [hsucc x ω]
          congr 1
          funext j
          ring
        rw [e]
        refine (le_ofReal_step (mul_nonneg hi0 hκ0) zero_le_one hk0 hk (d := 1) (by rw [mul_one]; exact hs)
          hV (by rw [ENNReal.ofReal_one])).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
        ring
      · have hs := M.block_step heps hn hm l hq
          ((hX.sub (measurable_const (a := x))).sub (hY.sub (measurable_const (a := y)))) hX hY
          (readsOnly_sub (readsOnly_sub hXd hx) (readsOnly_sub hYd hy)) hXd hYd
        have e : (fun ω => ms (n N) (fun j => (Sewing.flow (M.Fcan N L ω) a (i + 1) x j - x j) -
            (Sewing.flow (M.Fcan N L ω) a (i + 1) y j - y j))) = fun ω => ms (n N) (fun j =>
              ((X ω j - x j) - (Y ω j - y j)) + M.kres N * (M.cU N ω l (X ω) j - M.cU N ω l (Y ω) j)) := by
          funext ω
          rw [hsucc x ω, hsucc y ω]
          congr 1
          funext j
          ring
        rw [e]
        refine (le_ofReal_step (by positivity) (mul_nonneg hρ0 hms) (mul_nonneg hk0 hε)
          (mul_le_mul_of_nonneg_right hk hε) hs hW hD).trans (ENNReal.ofReal_le_ofReal ?_)
        have : 0 ≤ κ * (4 / M.eps) * ms (n N) (fun j => x j - y j) := mul_nonneg hκε hms
        nlinarith [mul_le_mul_of_nonneg_left hρi (mul_nonneg (add_nonneg hi0 zero_le_one) this)]
    · have hsucc : ∀ (z : Fin (n N) → ℝ) ω, Sewing.flow (M.Fcan N L ω) a (i + 1) z =
          Sewing.flow (M.Fcan N L ω) a i z := fun z ω => M.Fcan_of_ge hl ω _
      simp only [hsucc]
      refine ⟨hD.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right hρi hms)),
        hV.trans (ENNReal.ofReal_le_ofReal (by nlinarith)), hW.trans (ENNReal.ofReal_le_ofReal ?_)⟩
      have : 0 ≤ κ * (4 / M.eps) * ms (n N) (fun j => x j - y j) := mul_nonneg hκε hms
      nlinarith [mul_le_mul_of_nonneg_left hρi (mul_nonneg hi0 this),
        mul_nonneg (mul_nonneg (mul_nonneg hi0 hκε) hρ0) hms]

/-- The padded grid has at most 2L steps. -/
theorem two_pow_clog_le (hL : 0 < L) : (2 : ℕ) ^ Nat.clog 2 L ≤ 2 * L := by
  by_cases h : 1 < L
  · have hr : 0 < Nat.clog 2 L := Nat.clog_pos (by norm_num) h
    have hprev : (2 : ℕ) ^ (Nat.clog 2 L).pred < L := Nat.pow_pred_clog_lt_self (by norm_num) h
    calc (2 : ℕ) ^ Nat.clog 2 L = 2 ^ ((Nat.clog 2 L).pred + 1) :=
          congrArg (fun t : ℕ => (2 : ℕ) ^ t) (Nat.succ_pred_eq_of_pos hr).symm
      _ = 2 ^ (Nat.clog 2 L).pred * 2 := pow_succ _ _
      _ ≤ 2 * L := by omega
  · have h1 : L = 1 := by omega
    subst h1
    norm_num

theorem ms_sub_le (n : ℕ) (u v : Fin n → ℝ) : ms n (fun i => u i - v i) ≤ 2 * ms n u + 2 * ms n v := by
  have h := ms_add2 n u (fun i => -1 * v i)
  rw [ms_smul] at h
  simpa [sub_eq_add_neg] using h

/-- **P137 (6) for the canonical maps on the padded grid** at p = 2q: with k² L ≤ Bc and every block's cost at most
    k² κ0, every dyadic displacement has L^p size C √h and increment C √h min(1, |x - y|), C depending on Bc, κ0
    and ε only. -/
theorem dyMom_Fcan (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) (hL : 0 < L) {q : ℕ} (hq : 0 < q)
    {Bc κ0 : ℝ} (hκ0 : 0 ≤ κ0) (hBc : M.kres N ^ 2 * L ≤ Bc) (hkap : ∀ l < L, M.kap N q l ≤ M.kres N ^ 2 * κ0) :
    DyMom (gaussPi (BlkIdx L (n N) (m N))) (M.Fcan N L) (Nat.clog 2 L) (2 * q)
      (Real.sqrt (2 * Bc * κ0) * max 2 (Real.sqrt (4 / M.eps) * Real.exp (4 * Bc * κ0 / M.eps))) := by
  intro s k hsk x y
  set r := Nat.clog 2 L
  set κ := M.kres N ^ 2 * κ0 with hκdef
  set c1 := Real.sqrt (2 * Bc * κ0)
  set e := Real.exp (4 * Bc * κ0 / M.eps)
  set h := Sewing.hl r s
  set d : ℝ := ((2 ^ s : ℕ) : ℝ)
  have hκ : 0 ≤ κ := mul_nonneg (sq_nonneg _) hκ0
  have hBc0 : 0 ≤ Bc := (mul_nonneg (sq_nonneg _) (Nat.cast_nonneg L)).trans hBc
  have hε : 0 ≤ 4 / M.eps := by positivity
  have hc1 : 0 ≤ c1 := Real.sqrt_nonneg _
  have hr0 : (0 : ℝ) < 2 ^ r := by positivity
  have hdh : d = h * 2 ^ r := by
    simp only [d, h, Sewing.hl]
    push_cast
    field_simp
  have hsr : (2 : ℕ) ^ s ≤ 2 ^ r := le_trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos k)) hsk
  have hh0 : 0 ≤ h := by
    simp only [h, Sewing.hl]
    positivity
  have hh1 : h ≤ 1 := by
    simp only [h, Sewing.hl]
    rw [div_le_one hr0]
    exact_mod_cast hsr
  have hrL : (2 : ℝ) ^ r ≤ 2 * L := by exact_mod_cast two_pow_clog_le hL
  have hdκ : d * κ ≤ 2 * Bc * κ0 * h := by
    rw [hdh]
    calc h * 2 ^ r * κ = h * κ0 * (M.kres N ^ 2 * 2 ^ r) := by ring
      _ ≤ h * κ0 * (M.kres N ^ 2 * (2 * L)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrL (sq_nonneg _)) (mul_nonneg hh0 hκ0)
      _ ≤ h * κ0 * (2 * Bc) := mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg hh0 hκ0)
      _ = 2 * Bc * κ0 * h := by ring
  have hd0 : 0 ≤ d := Nat.cast_nonneg _
  have hdκ0 : 0 ≤ d * κ := mul_nonneg hd0 hκ
  have hkap' : ∀ l < L, M.kap N q l ≤ κ := hkap
  obtain ⟨-, hVx, hW⟩ := M.flow_moments heps hn hm hq hκ hkap' (k * 2 ^ s) x y (2 ^ s)
  obtain ⟨-, hVy, -⟩ := M.flow_moments heps hn hm hq hκ hkap' (k * 2 ^ s) y y (2 ^ s)
  have hmeas : ∀ z : Fin (n N) → ℝ, Measurable fun ω : BlkIdx L (n N) (m N) → ℝ => disp (M.Fcan N L) s k ω z :=
    fun z => (M.measurable_flow heps _ _ z).sub measurable_const
  have hval : ∀ z : Fin (n N) → ℝ, (mq (gaussPi _) q fun ω => ms (n N) (fun j =>
      Sewing.flow (M.Fcan N L ω) (k * 2 ^ s) (2 ^ s) z j - z j)) ≤ ENNReal.ofReal (d * κ) →
      PBound (gaussPi _) (2 * q) (fun ω => rmsSN (n N) (disp (M.Fcan N L) s k ω z)) (c1 * Real.sqrt h) := by
    intro z hz
    refine (pbound_of_mq hq (hmeas z) hdκ0 hz).mono ?_
    rw [← Real.sqrt_mul (by positivity)]
    exact Real.sqrt_le_sqrt (by linarith)
  have hmax : 2 ≤ max 2 (Real.sqrt (4 / M.eps) * e) := le_max_left _ _
  have hC : c1 * Real.sqrt h ≤ c1 * max 2 (Real.sqrt (4 / M.eps) * e) * Real.sqrt h := by
    have := mul_le_mul_of_nonneg_left (by linarith : (1 : ℝ) ≤ max 2 (Real.sqrt (4 / M.eps) * e)) hc1
    nlinarith [Real.sqrt_nonneg h]
  refine ⟨(hval x (by exact_mod_cast hVx)).mono hC, ?_⟩
  have hρ : (1 + κ * (4 / M.eps)) ^ (2 ^ s) ≤ e ^ 2 := by
    calc (1 + κ * (4 / M.eps)) ^ (2 ^ s) ≤ Real.exp (κ * (4 / M.eps)) ^ (2 ^ s) :=
          pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (κ * (4 / M.eps))]) _
      _ = Real.exp (d * (κ * (4 / M.eps))) := by rw [← Real.exp_nat_mul]
      _ ≤ Real.exp (4 * Bc * κ0 / M.eps * 2) := by
          refine Real.exp_le_exp.2 ?_
          have : d * κ * (4 / M.eps) ≤ 2 * Bc * κ0 * 1 * (4 / M.eps) :=
            mul_le_mul_of_nonneg_right (hdκ.trans (mul_le_mul_of_nonneg_left hh1 (by positivity))) hε
          calc d * (κ * (4 / M.eps)) = d * κ * (4 / M.eps) := by ring
            _ ≤ _ := this
            _ = _ := by ring
      _ = e ^ 2 := by rw [← Real.exp_nat_mul]; ring_nf
  have hms := ms_nonneg (n N) (fun j => x j - y j)
  have hBk : 0 ≤ 2 * Bc * κ0 := by positivity
  have hW' : mq (gaussPi (BlkIdx L (n N) (m N))) q
      (fun ω => ms (n N) (disp (M.Fcan N L) s k ω x - disp (M.Fcan N L) s k ω y)) ≤
      ENNReal.ofReal (d * (κ * (4 / M.eps)) * (1 + κ * (4 / M.eps)) ^ (2 ^ s) * ms (n N) (fun j => x j - y j)) :=
    hW
  have hA : PBound (gaussPi _) (2 * q)
      (fun ω => rmsSN (n N) (disp (M.Fcan N L) s k ω x - disp (M.Fcan N L) s k ω y))
      (c1 * (Real.sqrt (4 / M.eps) * e) * Real.sqrt h * rmsSN (n N) (x - y)) := by
    have hb : d * (κ * (4 / M.eps)) * (1 + κ * (4 / M.eps)) ^ (2 ^ s) * ms (n N) (fun j => x j - y j) ≤
        2 * Bc * κ0 * (4 / M.eps) * h * ms (n N) (fun j => x j - y j) * e ^ 2 := by
      have h1 : d * (κ * (4 / M.eps)) ≤ 2 * Bc * κ0 * (4 / M.eps) * h := by
        calc d * (κ * (4 / M.eps)) = d * κ * (4 / M.eps) := by ring
          _ ≤ 2 * Bc * κ0 * h * (4 / M.eps) := mul_le_mul_of_nonneg_right hdκ hε
          _ = _ := by ring
      have h2 := mul_le_mul h1 hρ (by positivity) (by positivity)
      have h3 := mul_le_mul_of_nonneg_right h2 hms
      linarith
    refine (pbound_of_mq hq ((hmeas x).sub (hmeas y)) (by positivity) (hW'.trans
      (ENNReal.ofReal_le_ofReal hb))).mono (le_of_eq ?_)
    rw [rmsSN_apply, Real.sqrt_mul (by positivity), Real.sqrt_sq (Real.exp_pos _).le,
      Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_mul hBk]
    change _ = _ * Real.sqrt (ms (n N) (fun j => x j - y j))
    ring
  have hB : PBound (gaussPi _) (2 * q)
      (fun ω => rmsSN (n N) (disp (M.Fcan N L) s k ω x - disp (M.Fcan N L) s k ω y)) (2 * (c1 * Real.sqrt h)) := by
    have hu := cont_ms.measurable.comp (hmeas x)
    have hv := cont_ms.measurable.comp (hmeas y)
    have hsum : mq (gaussPi (BlkIdx L (n N) (m N))) q
        (fun ω => ms (n N) (disp (M.Fcan N L) s k ω x - disp (M.Fcan N L) s k ω y)) ≤
        ENNReal.ofReal (2 * (d * κ) + 2 * (d * κ)) := by
      refine (mq_mono fun ω => ms_sub_le _ _ _).trans ?_
      refine (mq_add_le (hu.const_mul 2) hv (fun ω => mul_nonneg zero_le_two (ms_nonneg _ _))
        (fun ω => ms_nonneg _ _) zero_le_two hq).trans ?_
      rw [mq_const_mul zero_le_two hq]
      refine (add_le_add (mul_le_mul' le_rfl (by exact_mod_cast hVx)) (mul_le_mul' le_rfl (by exact_mod_cast hVy))).trans
        (le_of_eq ?_)
      rw [← ENNReal.ofReal_mul zero_le_two, ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine (pbound_of_mq hq ((hmeas x).sub (hmeas y)) (by positivity) hsum).mono ?_
    rw [show 2 * (d * κ) + 2 * (d * κ) = 2 ^ 2 * (d * κ) by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_sq zero_le_two, ← Real.sqrt_mul hBk]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hdκ) zero_le_two
  refine (hA.min hB).mono ?_
  have hr0' : 0 ≤ rmsSN (n N) (x - y) := apply_nonneg _ _
  rw [mul_min_of_nonneg _ _ (by positivity)]
  refine le_min ((min_le_right _ _).trans ?_) ((min_le_left _ _).trans ?_)
  · rw [mul_one]
    nlinarith [Real.sqrt_nonneg h, mul_le_mul_of_nonneg_left hmax hc1]
  · have := mul_le_mul_of_nonneg_left (le_max_right 2 (Real.sqrt (4 / M.eps) * e)) hc1
    have := mul_le_mul_of_nonneg_right this (mul_nonneg (Real.sqrt_nonneg h) hr0')
    nlinarith

end PNNet

end TensorEngine.Rules.TrainedDeep
