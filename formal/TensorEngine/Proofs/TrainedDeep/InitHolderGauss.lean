/- `PNInitHolder` at Gaussian init: the canonical maps' flow moments (`flow_moments`) give every dyadic displacement's
   moment bound (`dyMom_Fcan`), the chaining (`dyadicHolder_of_moments`) a Hölder constant on the block coordinates,
   and the block law pulls it back to the network (`pnInitHolder_of_blockLaw`, `prenorm_trained_half_gauss`). -/
import TensorEngine.Proofs.TrainedAttention.Det
import TensorEngine.Proofs.TrainedDeep.BallHolder
import TensorEngine.Proofs.TrainedDeep.InitStep

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained.Witness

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

/-- A flow of maps with displacement at most β_l and Lipschitz constant λ_l has displacement at most Σ β and Lipschitz
    constant Π λ. -/
theorem flow_reg {n : ℕ} {F : ℕ → (Fin n → ℝ) → Fin n → ℝ} {β lam : ℕ → ℝ}
    (hβ : ∀ l y, rmsSN n (F l y - y) ≤ β l) (hlam : ∀ l y y', rmsSN n (F l y - F l y') ≤ lam l * rmsSN n (y - y'))
    (hlam0 : ∀ l, 0 ≤ lam l) (a : ℕ) : ∀ i,
    (∀ x, rmsSN n (Sewing.flow F a i x - x) ≤ ∑ j ∈ range i, β (a + j)) ∧
      ∀ x y, rmsSN n (Sewing.flow F a i x - Sewing.flow F a i y) ≤ (∏ j ∈ range i, lam (a + j)) * rmsSN n (x - y)
  | 0 => ⟨fun x => by simp [Sewing.flow], fun x y => by simp [Sewing.flow]⟩
  | i + 1 => by
    obtain ⟨h1, h2⟩ := flow_reg hβ hlam hlam0 a i
    refine ⟨fun x => ?_, fun x y => ?_⟩
    · show rmsSN n (F (a + i) (Sewing.flow F a i x) - x) ≤ _
      rw [Finset.sum_range_succ]
      calc rmsSN n (F (a + i) (Sewing.flow F a i x) - x)
          = rmsSN n ((F (a + i) (Sewing.flow F a i x) - Sewing.flow F a i x) + (Sewing.flow F a i x - x)) := by
            rw [sub_add_sub_cancel]
        _ ≤ β (a + i) + ∑ j ∈ range i, β (a + j) := (map_add_le_add _ _ _).trans (add_le_add (hβ _ _) (h1 x))
        _ = _ := add_comm _ _
    · show rmsSN n (F (a + i) (Sewing.flow F a i x) - F (a + i) (Sewing.flow F a i y)) ≤ _
      rw [Finset.prod_range_succ]
      calc _ ≤ lam (a + i) * rmsSN n (Sewing.flow F a i x - Sewing.flow F a i y) := hlam _ _ _
        _ ≤ lam (a + i) * ((∏ j ∈ range i, lam (a + j)) * rmsSN n (x - y)) :=
            mul_le_mul_of_nonneg_left (h2 x y) (hlam0 _)
        _ = _ := by ring

end PB

/-- The padded grid has at most 2L steps. -/
theorem two_pow_clog_le {L : ℕ} (hL : 0 < L) : (2 : ℕ) ^ Nat.clog 2 L ≤ 2 * L := by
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

/-! ### the flow of the canonical maps -/

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3) {N : ℝ} {L : ℕ}

theorem cont_flow (heps : 0 < M.eps) (a : ℕ) : ∀ i,
    Continuous fun p : (BlkIdx L (n N) (m N) → ℝ) × (Fin (n N) → ℝ) => Sewing.flow (M.Fcan N L p.1) a i p.2
  | 0 => continuous_snd
  | i + 1 => (M.cont_Fcan heps (a + i)).comp (continuous_fst.prodMk (cont_flow heps a i))

theorem measurable_flow (heps : 0 < M.eps) (a i : ℕ) (x : Fin (n N) → ℝ) :
    Measurable fun ω : BlkIdx L (n N) (m N) → ℝ => Sewing.flow (M.Fcan N L ω) a i x :=
  (M.cont_flow heps a i).measurable.comp (measurable_id.prodMk measurable_const)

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
      · have hs := M.block_step heps hn hm l hq (hX.sub hY) hX hY (ReadsOnly.sub hXd hYd) hXd hYd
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
          (ReadsOnly.sub hXd hx) hXd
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
          (ReadsOnly.sub (ReadsOnly.sub hXd hx) (ReadsOnly.sub hYd hy)) hXd hYd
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

/-- **Every dyadic displacement's moments** on the padded grid, at p = 2q: with k² L ≤ Bc and every block's cost at
    most k² κ0, L^p size C √h and increment C √h min(1, |x - y|), C depending on Bc, κ0 and ε only. -/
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
      refine (mq_mono fun ω => (TrainedAttn.ms_sub _ _ _).trans (le_of_eq (mul_add _ _ _))).trans ?_
      refine (mq_add_le (hu.const_mul 2) hv (fun ω => mul_nonneg zero_le_two (ms_nonneg _ _))
        (fun ω => ms_nonneg _ _) zero_le_two hq).trans ?_
      rw [mq_const_mul zero_le_two hq]
      refine (add_le_add (mul_le_mul' le_rfl (by exact_mod_cast hVx))
        (mul_le_mul' le_rfl (by exact_mod_cast hVy))).trans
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

/-- **Each draw's maps are bounded displacements and Lipschitz**, with constants of the draw. -/
theorem Fcan_reg (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) (ω : BlkIdx L (n N) (m N) → ℝ) :
    ∃ β lam : ℕ → ℝ, (∀ l y, rmsSN (n N) (M.Fcan N L ω l y - y) ≤ β l) ∧
      (∀ l y y', rmsSN (n N) (M.Fcan N L ω l y - M.Fcan N L ω l y') ≤ lam l * rmsSN (n N) (y - y')) ∧
      ∀ l, 0 ≤ lam l := by
  let S := ∑ c, |ω c|
  let G : ℕ → ℝ := fun l => M.kres N ^ 2 * ((M.Wb l).kf N ^ 2 * (|(M.Wb l).sd N| * S) ^ 2 * (m N : ℝ) ^ 2) *
    ((M.Wa l).kf N ^ 2 * (|(M.Wa l).sd N| * S) ^ 2 * (n N : ℝ) ^ 2)
  have hG : ∀ l, 0 ≤ G l := fun l => by positivity
  have hent : ∀ (s : ℝ) (c : BlkIdx L (n N) (m N)), |s * ω c| ≤ |s| * S := fun s c => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (Finset.single_le_sum (f := fun c' => |ω c'|) (fun _ _ => abs_nonneg _) (Finset.mem_univ c)) (abs_nonneg s)
  -- the branch through both matrices, for any hidden input bound
  have hU : ∀ (l : ℕ) (hl : l < L) (h : Fin (n N) → ℝ) (u : Fin (m N) → ℝ),
      ms (m N) u ≤ (M.Wa l).kf N ^ 2 * (|(M.Wa l).sd N| * S) ^ 2 * (n N : ℝ) ^ 2 * ms (n N) h →
      ms (n N) (fun i => M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩) u i) ≤ G l * ms (n N) h := by
    intro l hl h u hu
    rw [ms_smul]
    have hB := ms_linear_le_of_entries hn ((M.Wb l).kf N) (|(M.Wb l).sd N| * S) (M.cB N ω ⟨l, hl⟩)
      (fun i j => hent _ _) u
    have h0 : 0 ≤ (M.Wb l).kf N ^ 2 * (|(M.Wb l).sd N| * S) ^ 2 * (m N : ℝ) ^ 2 := by positivity
    calc M.kres N ^ 2 * ms (n N) (Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩) u)
        ≤ M.kres N ^ 2 * ((M.Wb l).kf N ^ 2 * (|(M.Wb l).sd N| * S) ^ 2 * (m N : ℝ) ^ 2 *
          ((M.Wa l).kf N ^ 2 * (|(M.Wa l).sd N| * S) ^ 2 * (n N : ℝ) ^ 2 * ms (n N) h)) :=
          mul_le_mul_of_nonneg_left (hB.trans (mul_le_mul_of_nonneg_left hu h0)) (sq_nonneg _)
      _ = G l * ms (n N) h := by ring
  have hA : ∀ (l : ℕ) (hl : l < L) (v : Fin (n N) → ℝ),
      ms (m N) (Ops.linear ((M.Wa l).kf N) (M.cA N ω ⟨l, hl⟩) v) ≤
        (M.Wa l).kf N ^ 2 * (|(M.Wa l).sd N| * S) ^ 2 * (n N : ℝ) ^ 2 * ms (n N) v :=
    fun l hl v => ms_linear_le_of_entries hm _ _ _ (fun i j => hent _ _) v
  refine ⟨fun l => Real.sqrt (G l), fun l => 1 + Real.sqrt (G l * (4 / M.eps)), fun l y => ?_, fun l y y' => ?_,
    fun l => by positivity⟩
  · by_cases hl : l < L
    · rw [M.Fcan_of_lt hl, rmsSN_apply]
      refine Real.sqrt_le_sqrt ?_
      have e : ((fun i => y i + M.kres N * M.cU N ω ⟨l, hl⟩ y i) - y) =
          fun i => M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩) (M.cH N ω ⟨l, hl⟩ y) i := by
        funext i
        simp only [Pi.sub_apply, cU, add_sub_cancel_left]
      rw [e]
      refine (hU l hl _ _ ((ms_relu_le _ _).trans (hA l hl _))).trans ?_
      simpa using mul_le_mul_of_nonneg_left (ms_rmsnorm_le (n N) M.eps heps.le y) (hG l)
    · rw [M.Fcan_of_ge hl, sub_self, map_zero]
      positivity
  · by_cases hl : l < L
    · rw [M.Fcan_of_lt hl, M.Fcan_of_lt hl]
      have e : ((fun i => y i + M.kres N * M.cU N ω ⟨l, hl⟩ y i) - fun i => y' i + M.kres N * M.cU N ω ⟨l, hl⟩ y' i) =
          (y - y') + fun i => M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩)
            (fun j => M.cH N ω ⟨l, hl⟩ y j - M.cH N ω ⟨l, hl⟩ y' j) i := by
        funext i
        have hc : M.cU N ω ⟨l, hl⟩ y i - M.cU N ω ⟨l, hl⟩ y' i = Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩)
            (fun j => M.cH N ω ⟨l, hl⟩ y j - M.cH N ω ⟨l, hl⟩ y' j) i := congrFun (M.cU_sub ⟨l, hl⟩ ω y y') i
        simp only [Pi.sub_apply, Pi.add_apply]
        linear_combination M.kres N * hc
      rw [e]
      refine (map_add_le_add _ _ _).trans ?_
      have hb : rmsSN (n N) (fun i => M.kres N * Ops.linear ((M.Wb l).kf N) (M.cB N ω ⟨l, hl⟩)
          (fun j => M.cH N ω ⟨l, hl⟩ y j - M.cH N ω ⟨l, hl⟩ y' j) i) ≤
          Real.sqrt (G l * (4 / M.eps)) * rmsSN (n N) (y - y') := by
        rw [rmsSN_apply, rmsSN_apply, ← Real.sqrt_mul (by positivity)]
        refine Real.sqrt_le_sqrt ((hU l hl _ _ ((M.ms_cH_sub_le ⟨l, hl⟩ ω y y').trans (hA l hl _))).trans ?_)
        calc G l * ms (n N) (fun j => Ops.rmsnorm M.eps y j - Ops.rmsnorm M.eps y' j)
            ≤ G l * (4 / M.eps * ms (n N) (fun j => y j - y' j)) :=
              mul_le_mul_of_nonneg_left (ms_rmsnorm_diff_le heps y y') (hG l)
          _ = G l * (4 / M.eps) * ms (n N) (y - y') := by rw [← mul_assoc]; rfl
      linarith
    · rw [M.Fcan_of_ge hl, M.Fcan_of_ge hl]
      have := Real.sqrt_nonneg (G l * (4 / M.eps))
      have := apply_nonneg (rmsSN (n N)) (y - y')
      nlinarith

/-- **Each draw's dyadic displacements are jointly measurable, bounded and Lipschitz.** -/
theorem drawRegular_Fcan (heps : 0 < M.eps) (hn : 0 < n N) (hm : 0 < m N) (r : ℕ) :
    DrawRegular (M.Fcan N L) r := by
  intro s k _
  refine ⟨?_, fun ω => ?_⟩
  · exact (M.cont_flow heps _ _).measurable.sub measurable_snd
  obtain ⟨β, lam, hβ, hlam, hlam0⟩ := M.Fcan_reg heps hn hm ω
  obtain ⟨h1, h2⟩ := flow_reg hβ hlam hlam0 (k * 2 ^ s) (2 ^ s)
  refine ⟨⟨_, h1⟩, (∏ j ∈ range (2 ^ s), lam (k * 2 ^ s + j)) + 1, fun x y => ?_⟩
  show rmsSN (n N) ((Sewing.flow (M.Fcan N L ω) (k * 2 ^ s) (2 ^ s) x - x) -
    (Sewing.flow (M.Fcan N L ω) (k * 2 ^ s) (2 ^ s) y - y)) ≤ _
  rw [sub_sub_sub_comm]
  refine (map_sub_le_add _ _ _).trans ?_
  have := h2 x y
  rw [add_mul, one_mul]
  exact add_le_add this le_rfl

end PNNet

/-! ### assembly -/

/-- E(1 + K)^12 ≤ (1 + C)^12 from an L^p bound C on K ≥ 0, p ≥ 12, on a probability space. -/
theorem twelfth_le {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ] {p : ℕ} (hp : 12 ≤ p)
    {K : α → ℝ} (hK0 : ∀ x, 0 ≤ K x) {C : ℝ} (hK : PBound μ p K C) :
    Integrable (fun x => (1 + K x) ^ 12) μ ∧ ∫ x, (1 + K x) ^ 12 ∂μ ≤ (1 + C) ^ 12 := by
  have hC0 : 0 ≤ C := ENNReal.toReal_nonneg.trans hK.2
  have hp' : (12 : ℝ≥0∞) ≤ (p : ℝ≥0∞) := by exact_mod_cast hp
  have h12 : MemLp K 12 μ := hK.1.mono_exponent hp'
  have hf : MemLp (fun x => 1 + K x) 12 μ := (memLp_const (1 : ℝ)).add h12
  have hnorm : ∀ x, ‖1 + K x‖ ^ 12 = (1 + K x) ^ 12 := fun x => by
    rw [Real.norm_of_nonneg (by linarith [hK0 x])]
  have hint : Integrable (fun x => (1 + K x) ^ 12) μ := by
    have h := hf.integrable_norm_pow (p := 12) (by norm_num)
    simpa only [hnorm] using h
  refine ⟨hint, ?_⟩
  have hKp : eLpNorm K p μ ≤ ENNReal.ofReal C := by
    rw [← ENNReal.ofReal_toReal hK.1.eLpNorm_ne_top]
    exact ENNReal.ofReal_le_ofReal hK.2
  have hE : eLpNorm (fun x => 1 + K x) 12 μ ≤ ENNReal.ofReal (1 + C) := by
    calc eLpNorm (fun x => 1 + K x) 12 μ ≤ eLpNorm (fun _ => (1 : ℝ)) 12 μ + eLpNorm K 12 μ :=
          eLpNorm_add_le (f := fun _ => (1 : ℝ)) (by norm_num)
      _ ≤ 1 + ENNReal.ofReal C := by
          refine add_le_add (le_of_eq ?_) ((eLpNorm_le_eLpNorm_of_exponent_le hp').trans hKp)
          rw [eLpNorm_const _ (by norm_num) (IsProbabilityMeasure.ne_zero μ)]
          simp
      _ = ENNReal.ofReal (1 + C) := by rw [ENNReal.ofReal_add zero_le_one hC0, ENNReal.ofReal_one]
  have hlin : ∫⁻ x, ENNReal.ofReal ((1 + K x) ^ 12) ∂μ = eLpNorm (fun x => 1 + K x) 12 μ ^ (12 : ℝ) := by
    rw [eLpNorm_eq_eLpNorm' (by norm_num) (by norm_num) hf.aestronglyMeasurable, ENNReal.toReal_ofNat,
      ← lintegral_rpow_enorm_eq_rpow_eLpNorm' (by norm_num)]
    refine lintegral_congr fun x => ?_
    rw [Real.enorm_eq_ofReal (by linarith [hK0 x]), ENNReal.ofReal_rpow_of_nonneg (by linarith [hK0 x])
      (by norm_num)]
    norm_cast
  rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun x => by positivity) hint.aestronglyMeasurable, hlin]
  have h := ENNReal.rpow_le_rpow hE (by norm_num : (0 : ℝ) ≤ 12)
  rw [ENNReal.ofReal_rpow_of_nonneg (by positivity) (by norm_num)] at h
  refine (ENNReal.toReal_le_toReal (ne_top_of_le_ne_top ENNReal.ofReal_ne_top h) ENNReal.ofReal_ne_top).2 h
    |>.trans (le_of_eq ?_)
  rw [ENNReal.toReal_ofReal (by positivity)]
  norm_cast

section Assembly

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

omit [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] in
/-- The per-block cost at q = 17n (1 + 2q/n = 35): kap = 140 k² (n a)(b m + 34 n b), a and b the two matrices'
    (kf sd)², so the scale bounds m ≤ B n, n a ≤ B, n b ≤ B give at most k² 140 B (B² + 34 B). -/
theorem kap_le (M : PNNet Ω d0 n m d3) {N : ℝ} {l : ℕ} (hn : 0 < n N) (hm : 0 < m N) {B : ℝ} (hB : 0 ≤ B)
    (hmn : (m N : ℝ) ≤ B * n N) (hA : (n N : ℝ) * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 ≤ B)
    (hB' : (n N : ℝ) * ((M.Wb l).kf N * (M.Wb l).sd N) ^ 2 ≤ B) :
    M.kap N (17 * n N) l ≤ M.kres N ^ 2 * (140 * B * (B ^ 2 + 34 * B)) := by
  have hnR : (0 : ℝ) < n N := by exact_mod_cast hn
  have hmR : (0 : ℝ) < m N := by exact_mod_cast hm
  set a := ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2
  set b := ((M.Wb l).kf N * (M.Wb l).sd N) ^ 2
  have ha : 0 ≤ a := sq_nonneg _
  have hb : 0 ≤ b := sq_nonneg _
  have e : M.kap N (17 * n N) l = M.kres N ^ 2 * (140 * (n N * a) * (b * m N + 34 * (n N * b))) := by
    simp only [PNNet.kap, a, b]
    push_cast
    field_simp
    ring
  rw [e]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  have hbm : b * m N ≤ B ^ 2 := by
    calc b * m N ≤ b * (B * n N) := mul_le_mul_of_nonneg_left hmn hb
      _ = B * (n N * b) := by ring
      _ ≤ B * B := mul_le_mul_of_nonneg_left hB' hB
      _ = B ^ 2 := by ring
  have h1 : 0 ≤ n N * a := mul_nonneg hnR.le ha
  have h2 : 0 ≤ b * m N + 34 * (n N * b) := by positivity
  calc 140 * (n N * a) * (b * m N + 34 * (n N * b)) ≤ 140 * B * (b * m N + 34 * (n N * b)) := by
        nlinarith
    _ ≤ 140 * B * (B ^ 2 + 34 * B) := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        linarith

omit [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] in
/-- **`PNInitHolder` at Gaussian init**: block init matrices sd Z with Z iid standard Gaussian (`hg`, `hlaw`: the law of
    the blocks' Z alone), ε > 0, k² L = O(1) and the scale bounds m ≤ B n, n (kf sd)² ≤ B give it for every event
    family E. The witness K is a function of the block matrices, Hölder at every draw, and E(1 + K)^12 ≤
    (1 + 300 C)^12 with C = exp(O(Bc B³ / ε)) free of width and depth: only the exponents are certified (the size of
    the constant: `prenorm_adam_trained_alpha_half_gauss`). -/
theorem pnInitHolder_of_blockLaw {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ} (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hlaw : ∀ N : ℝ, 1 ≤ N → HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume)
    (heps : 0 < M.eps) (hdim : ∀ N : ℝ, 1 ≤ N → 0 < n N ∧ 0 < m N ∧ 0 < Lb N)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hsc : ∃ B : ℝ, ∀ N : ℝ, 1 ≤ N → (m N : ℝ) ≤ B * n N ∧ ∀ l < Lb N,
      (n N : ℝ) * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 ≤ B ∧ (n N : ℝ) * ((M.Wb l).kf N * (M.Wb l).sd N) ^ 2 ≤ B)
    (E : ∀ N, Set (Ω N)) : PNInitHolder M Lb E := by
  obtain ⟨Bc, hBc0, hBc⟩ := UB.bound0 hk
  obtain ⟨B0, hB0⟩ := hsc
  set B := max B0 0
  have hB : 0 ≤ B := le_max_right _ _
  -- q = 17n makes p = 2q = 34n ≥ 33n (`dyadicHolder_of_moments`); κ0 bounds kap there (`kap_le`)
  set κ0 := 140 * B * (B ^ 2 + 34 * B)
  have hκ0 : 0 ≤ κ0 := by positivity
  set C := Real.sqrt (2 * Bc * κ0) * max 2 (Real.sqrt (4 / M.eps) * Real.exp (4 * Bc * κ0 / M.eps))
  have hC : 0 ≤ C := mul_nonneg (Real.sqrt_nonneg _) ((zero_le_two).trans (le_max_left _ _))
  have hex : ∀ N : ℝ, 1 ≤ N → ∃ K : (BlkIdx (Lb N) (n N) (m N) → ℝ) → ℝ, Measurable K ∧ (∀ ω, 0 ≤ K ω) ∧
      (∀ ω, Sewing.DyadicHolder (rmsSN (n N)) (M.Fcan N (Lb N) ω) (Nat.clog 2 (Lb N)) (K ω)) ∧
      PBound (gaussPi _) (2 * (17 * n N)) K (300 * C) := fun N hN => by
    obtain ⟨hn, hm, hL⟩ := hdim N hN
    obtain ⟨hmn, hblk⟩ := hB0 N hN
    have hkap : ∀ l < Lb N, M.kap N (17 * n N) l ≤ M.kres N ^ 2 * κ0 := fun l hl =>
      kap_le M hn hm hB (hmn.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (Nat.cast_nonneg _)))
        ((hblk l hl).1.trans (le_max_left _ _)) ((hblk l hl).2.trans (le_max_left _ _))
    exact dyadicHolder_of_moments hn (by omega) _ hC (M.drawRegular_Fcan heps hn hm _)
      (M.dyMom_Fcan heps hn hm hL (by omega) hκ0 (hBc N hN) hkap)
  choose Kc hKm hK0 hKH hKp using hex
  -- below the ray (N < 1) `PNInitHolder` asks nothing; K = 0 there
  refine ⟨fun N ω => if h : 1 ≤ N then Kc N h (blocks Za Zb (Lb N) N ω) else 0, fun N ω => ?_, fun N hN ω _ => ?_,
    fun N hN => ?_, ⟨(1 + 300 * C) ^ 12, by positivity, fun N hN => ?_⟩⟩
  · show 0 ≤ if h : 1 ≤ N then Kc N h (blocks Za Zb (Lb N) N ω) else 0
    split_ifs with h
    exacts [hK0 N h _, le_rfl]
  · simp only [hN, ↓reduceDIte, PNNet.InitHolder, Fpad_eq_Fcan hg]
    exact hKH N hN _
  · have h := (twelfth_le (by have := (hdim N hN).1; omega) (hK0 N hN) (hKp N hN)).1
    simp only [hN, ↓reduceDIte]
    exact (hlaw N hN).integrable_comp h
  · have h := (twelfth_le (by have := (hdim N hN).1; omega) (hK0 N hN) (hKp N hN)).2
    simp only [hN, ↓reduceDIte, Real.rpow_zero, mul_one]
    refine le_of_eq_of_le ?_ h
    exact (hlaw N hN).integral_comp (f := fun K => (1 + Kc N hN K) ^ 12)
      ((((hKm N hN).const_add 1).pow_const 12).aestronglyMeasurable)

variable {A : Finset String} {r : String → ℝ}

omit [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] in
/-- A layer whose kf² is O(1) and sd² O(width^-1/2) has n (kf sd)² = O(1) at fan-in n of order width. -/
theorem ub_nscale {m' nn k : ℝ → ℕ} {Ly : LinLayer Ω m' nn} (hn : SizeTheta A r k (PreNorm.width 1))
    (hk : Upper A r (fun N => Ly.kf N ^ 2) one) (hs : Upper A r (fun N => Ly.sd N ^ 2) (PreNorm.width (-1/2))) :
    UB (fun N => (k N : ℝ) * (Ly.kf N * Ly.sd N) ^ 2) 0 := by
  have v1 : val A r (PreNorm.width (-1/2)) = -1/2 * val A r (PreNorm.width 1) := by
    rw [val_width]
    push_cast
    ring
  have hk' := ub_of_upper hk
  rw [val_one] at hk'
  have hs' := ub_of_upper hs
  rw [v1] at hs'
  have h := UB.mul (UB.mul (ub_size hn) hk' (size_nonneg _) fun N _ => sq_nonneg _) hs'
    (fun N _ => mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _)) fun N _ => sq_nonneg _
  exact (h.mono (by linarith)).of_le fun N _ => le_of_eq (by ring)

/-- `pnInitHolder_of_blockLaw` with its scale hypotheses from the alpha = 1/2 base hypotheses `PNBase0`. -/
theorem pnInitHolder_of_gauss {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (H : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2))) (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hlaw : ∀ N : ℝ, 1 ≤ N → HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume)
    (E : ∀ N, Set (Ω N)) : PNInitHolder M Lb E := by
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]
    push_cast
    ring
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 :=
    (UB.mul (ub_of_upper H.kres) (ub_size H.hL) (fun N _ => sq_nonneg _) (size_nonneg _)).mono
      (by rw [hvd]; linarith)
  obtain ⟨C1, hC1, h1⟩ := UB.bound0 ((UB.mul (ub_size H.hm) (ub_size_inv H.hn) (size_nonneg _)
    (fun N _ => by positivity)).mono (by linarith) : UB (fun N => (m N : ℝ) * (1 / (n N : ℝ))) 0)
  obtain ⟨CA, hCA, hA⟩ := UB.bound0 (ub_nscale H.hn H.kA H.sA)
  obtain ⟨CB, hCB, hB⟩ := UB.bound0 (ub_nscale H.hn H.kB H.sB)
  have hsc : ∃ B : ℝ, ∀ N : ℝ, 1 ≤ N → (m N : ℝ) ≤ B * n N ∧ ∀ l < Lb N,
      (n N : ℝ) * ((M.Wa l).kf N * (M.Wa l).sd N) ^ 2 ≤ B ∧ (n N : ℝ) * ((M.Wb l).kf N * (M.Wb l).sd N) ^ 2 ≤ B := by
    refine ⟨C1 + CA + CB, fun N hN => ⟨?_, fun l _ => ?_⟩⟩
    · have hn : (0 : ℝ) < n N := by exact_mod_cast (H.pos N).2.1
      have h := h1 N hN
      rw [mul_one_div, div_le_iff₀ hn] at h
      nlinarith
    · rw [(H.blkA l).1, (H.blkA l).2, (H.blkB l).1, (H.blkB l).2]
      exact ⟨by linarith [hA N hN], by linarith [hB N hN]⟩
  exact pnInitHolder_of_blockLaw hg hlaw H.heps (fun N _ => ⟨(H.pos N).2.1, (H.pos N).2.2.1, (H.pos N).2.2.2.2⟩) hk
    hsc E

/-- **alpha = 1/2 at Gaussian init**: `prenorm_trained_half_flow` with `PNInitHolder` discharged from the blocks'
    Gaussian law (`pnInitHolder_of_gauss`). HDEPTH is no longer a hypothesis; `PNBase` (with its event E), `PNMeas`,
    HORTH and E's measurability still are. -/
theorem prenorm_trained_half_gauss (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (hmeas : PNMeas M)
    (horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
    (hEm : ∀ N, MeasurableSet (E N)) (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hlaw : ∀ N : ℝ, 1 ≤ N → HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_trained_half_flow hr H hmeas horth hEm (pnInitHolder_of_gauss H.toPNBase0 hg hlaw E)

/-- **alpha = 1/2 at Gaussian init, natural form**: `prenorm_trained_half_gauss` on the operator-norm event `PNEvent`
    of the Gaussian matrices, with HDEPTH (κ = 0, `hdepth_of_initHolder`) and the event's union bound. Beyond `PNBase0`,
    the init laws and measurability, HORTH on `PNEvent` (init-only: it reads the base-point stream and branch) is
    assumed. -/
theorem prenorm_trained_half_gauss_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hlaw : ∀ N : ℝ, 1 ≤ N → HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume)
    (hmeas : PNMeas M)
    (horth : ∀ N, ∀ l < Lb N,
      ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧ PNHDepth M Lb (PNEvent Lb Ze Za Zb Zo) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_gauss hr ⟨H0, pnHop_of_gauss hg⟩ hmeas horth (measurableSet_pnEvent hme hma hmb hmo) hg hlaw,
    hdepth_of_initHolder hr ⟨H0, pnHop_of_gauss hg⟩ (pnInitHolder_of_gauss H0 hg hlaw _),
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end Assembly

end TensorEngine.Rules.TrainedDeep
