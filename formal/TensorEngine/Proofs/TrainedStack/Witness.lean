/- Non-vacuity witness for the Muon theorems of the trained pre-norm stack: the growing width-and-depth ray of
   `TrainedDeep.Witness1` (n = m = L = ceil(N) + 1, Gaussian init at the engine's scales, input 1, norm eps 1) with a
   NONZERO Muon history: every layer is stepped t >= 1 times by the executed Muon direction of the frozen all-ones
   gradient (rank one, so `orthogonalise_rank_one` gives its entries nsPoly^[ks](√(ab)/(√(ab)+ε)) / √(ab)) with the
   learning rates c N^a √(fan_out / fan_in) saturating `PNMuon`'s flat-gain scales (blocks a = 0 at alpha = 1, a = -1/2 at
   alpha = 1/2). All hypotheses of `prenorm_trained_one_muon_natural` and `prenorm_trained_half_muon_sym_natural` hold
   on it (the history is deterministic, so the sign symmetry holds), and their conclusions are instantiated. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.StepConstants.Gain
import TensorEngine.Proofs.TrainedDeep.Witness6
import TensorEngine.Proofs.TrainedStack.CoreC

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- `PNBase0` forgets to `PNCore0` (drops the Adam field). -/
theorem core0_of_base0 {M : PNNet Om d0 n m d3} {Lb : ℝ → ℕ} {A : Finset String} {r : String → ℝ} {mu kexp : Exp}
    (H : PNBase0 M Lb A r mu kexp) : PNCore0 M Lb A r kexp :=
  ⟨H.pos, H.hd0, H.hn, H.hm, H.hd3, H.hL, H.blkA, H.blkB, H.kE, H.kA, H.kB, H.kO, H.sE, H.sA, H.sB, H.sO, H.kres,
    H.heps, H.hX, H.hWo2, H.horthO, H.hsdO, H.hindO, H.hfm⟩

/-- The witness's core hypotheses hold for every history (only the readout's independence and measurability read it). -/
theorem wnet_core0 (κ : ℝ → ℝ) (hs : Hist) {kexp : Exp} (hκ : Upper A r (fun N => κ N ^ 2) kexp) :
    PNCore0 (wnet κ hs) Lb A r kexp :=
  { core0_of_base0 (wnet_base0 κ Hist.zero (PreNorm.width (-1)) kexp hκ (wnet_adam_zero _ _)) with
    hindO := wnet_hindO κ hs
    hfm := fun N j =>
      ((continuous_apply j).measurable.comp ((wnet κ hs).meas_f (wnet_measM κ hs) one_pos (Lb N) N)).aestronglyMeasurable }

/-! ### Muon on the frozen all-ones gradient -/

/-- The entry of Muon's executed direction on the all-ones a × b matrix (rank one, singular value √(ab)). -/
noncomputable def oOnes (ks : ℕ) (ε : ℝ) (a b : ℕ) : ℝ :=
  Updates.nsPoly^[ks] (√((a : ℝ) * b) / (√((a : ℝ) * b) + ε)) / √((a : ℝ) * b)

theorem sum_inv_sqrt_sq {k : ℕ} (hk : 0 < k) : ∑ _ : Fin k, (1 / √(k : ℝ)) ^ 2 = 1 := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  simp [div_pow, Real.sq_sqrt hk'.le, hk'.ne']

theorem ones_rank_one {a b : ℕ} (ha : 0 < a) (hb : 0 < b) :
    (fun (_ : Fin a) (_ : Fin b) => (1 : ℝ)) = fun i j => √((a : ℝ) * b) * (fun _ => 1 / √(a : ℝ)) i *
      (fun _ => 1 / √(b : ℝ)) j := by
  have ha' : (0 : ℝ) < √(a : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast ha)
  have hb' : (0 : ℝ) < √(b : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hb)
  funext i j
  rw [Real.sqrt_mul (Nat.cast_nonneg _)]
  field_simp

theorem orth_ones {a b : ℕ} (ha : 0 < a) (hb : 0 < b) (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) :
    Ops.orthogonalise ks ε (fun (_ : Fin a) (_ : Fin b) => (1 : ℝ)) = fun _ _ => oOnes ks ε a b := by
  have hab : (0 : ℝ) < √((a : ℝ) * b) := Real.sqrt_pos.2 (by positivity)
  rw [ones_rank_one ha hb, StepConstants.orthogonalise_rank_one a b ks ε _ _ _ hε hab (sum_inv_sqrt_sq ha)
    (sum_inv_sqrt_sq hb)]
  funext i j
  have ha' : (0 : ℝ) < √(a : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast ha)
  have hb' : (0 : ℝ) < √(b : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hb)
  unfold oOnes
  rw [Real.sqrt_mul (Nat.cast_nonneg _)]
  field_simp

theorem oOnes_ne_zero {a b : ℕ} (ha : 0 < a) (hb : 0 < b) (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) : oOnes ks ε a b ≠ 0 := by
  intro h0
  have hab : (0 : ℝ) < √((a : ℝ) * b) := Real.sqrt_pos.2 (by positivity)
  apply StepConstants.orthogonalise_rank_one_ne_zero a b ks ε _ _ _ hε hab (sum_inv_sqrt_sq ha) (sum_inv_sqrt_sq hb)
  rw [← ones_rank_one ha hb, orth_ones ha hb ks hε, h0]
  rfl

/-- Muon's learning rate for a fan_out × fan_in matrix, saturating `PNMuon`'s flat gain: c N^a √(fan_out / fan_in). -/
noncomputable def mlr (c a : ℝ) (fo fi : ℝ → ℕ) (N : ℝ) : ℝ := c * N ^ a * √((fo N : ℝ) / fi N)

/-- The step at count t and the grown part (the t - 1 earlier steps) of Muon on the frozen all-ones gradient. -/
noncomputable def mst (ks : ℕ) (ε c a : ℝ) (fo fi : ℝ → ℕ) (N : ℝ) : ℝ :=
  -(mlr c a fo fi N) * oOnes ks ε (fo N) (fi N)
noncomputable def mgr (ks : ℕ) (ε : ℝ) (t : ℕ) (c a : ℝ) (fo fi : ℝ → ℕ) (N : ℝ) : ℝ :=
  -∑ s ∈ Finset.Ico 1 t, mlr c a fo fi N * oOnes ks ε (fo N) (fi N)

/-- The Muon history: embedding and readout at a = 0, the blocks at N^a. -/
noncomputable def Hist.muon (ks : ℕ) (ε : ℝ) (t : ℕ) (c a : ℝ) : Hist :=
  ⟨mst ks ε c 0 n d0, mgr ks ε t c 0 n d0, mst ks ε c a m n, mgr ks ε t c a m n, mst ks ε c a n m,
    mgr ks ε t c a n m, mst ks ε c 0 d3 n, mgr ks ε t c 0 d3 n⟩

noncomputable def muonNet (ks : ℕ) (ε : ℝ) (t : ℕ) (c : ℝ) : PNNet Om d0 n m d3 :=
  wnet (fun N => N ^ (-1 : ℝ)) (Hist.muon ks ε t c 0)
noncomputable def muonNetH (ks : ℕ) (ε : ℝ) (t : ℕ) (c : ℝ) : PNNet Om d0 n m d3 :=
  wnet (fun N => N ^ (-(1 / 2 : ℝ))) (Hist.muon ks ε t c (-(1 / 2)))

theorem pos_n (N : ℝ) : 0 < n N := Nat.succ_pos _
theorem pos_d0 (N : ℝ) : 0 < d0 N := one_pos
theorem pos_d3 (N : ℝ) : 0 < d3 N := one_pos

theorem muonStep_ones {fo fi : ℝ → ℕ} (hfo : ∀ N, 0 < fo N) (hfi : ∀ N, 0 < fi N) {L : LinLayer Om fo fi} {ks : ℕ}
    {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} {c a : ℝ} (hΔ : ∀ N ω i j, L.ΔW N ω i j = mst ks ε c a fo fi N)
    (hG : ∀ N ω i j, L.G N ω i j = mgr ks ε t c a fo fi N) : MuonStep L ks ε t (fun _ => mlr c a fo fi) :=
  ⟨fun _ _ _ _ _ => 1, fun N ω i j => by simp only [hΔ, orth_ones (hfo N) (hfi N) ks hε, mst],
    fun N ω i j => by simp only [hG, orth_ones (hfo N) (hfi N) ks hε, mgr]⟩

theorem ub_mlr (c a : ℝ) {fo fi : ℝ → ℕ} (hfo : ∀ N, 0 < fo N) (hfi : ∀ N, 0 < fi N) {v : ℝ} (hv : v = 2 * a) :
    UB (fun N => (1 : ℝ) ^ 2 * (121 / 100 * |mlr c a fo fi N|) ^ 2 * ((fi N : ℝ) / fo N)) v := by
  refine ⟨(121 / 100) ^ 2 * c ^ 2, by positivity, fun N hN => le_of_eq ?_⟩
  have hfo' : (0 : ℝ) < fo N := by exact_mod_cast hfo N
  have hfi' : (0 : ℝ) < fi N := by exact_mod_cast hfi N
  show 1 ^ 2 * (121 / 100 * |mlr c a fo fi N|) ^ 2 * ((fi N : ℝ) / fo N) = (121 / 100) ^ 2 * c ^ 2 * N ^ v
  rw [hv, mul_pow, sq_abs, mlr, mul_pow, mul_pow, Real.sq_sqrt (by positivity), rpow_sq' N a (by linarith)]
  field_simp

/-- **The frozen-gradient history is Muon's**, with the engine's Muon learning-rate scales (blocks N^a, uS = 2a). -/
theorem hist_muon (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c a : ℝ) (κ : ℝ → ℝ) {uS : ℝ}
    (hu : uS = 2 * a) : PNMuon (wnet κ (Hist.muon ks ε t c a)) A r uS :=
  ⟨ks, ε, t, fun _ => mlr c 0 n d0, fun _ => mlr c a m n, fun _ => mlr c a n m, fun _ => mlr c 0 d3 n,
    fun N => |mlr c 0 n d0 N|, fun N => |mlr c a m n N|, fun N => |mlr c a n m N|, fun N => |mlr c 0 d3 n N|, hε, ht,
    fun s _ _ N => ⟨le_rfl, le_rfl, le_rfl, le_rfl⟩,
    muonStep_ones pos_n pos_d0 hε (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => muonStep_ones pos_n pos_n hε (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => muonStep_ones pos_n pos_n hε (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    muonStep_ones pos_d3 pos_n hε (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    ub_mlr c 0 pos_n pos_d0 (by ring), ub_mlr c a pos_n pos_n hu, ub_mlr c a pos_n pos_n hu,
    ub_mlr c 0 pos_d3 pos_n (by ring)⟩

theorem mst_ne_zero {fo fi : ℝ → ℕ} (hfo : ∀ N, 0 < fo N) (hfi : ∀ N, 0 < fi N) (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε)
    {c : ℝ} (hc : c ≠ 0) (a : ℝ) {N : ℝ} (hN : 0 < N) : mlr c a fo fi N * oOnes ks ε (fo N) (fi N) ≠ 0 := by
  have hfo' : (0 : ℝ) < fo N := by exact_mod_cast hfo N
  have hfi' : (0 : ℝ) < fi N := by exact_mod_cast hfi N
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero hc (Real.rpow_pos_of_pos hN a).ne')
    (Real.sqrt_pos.2 (div_pos hfo' hfi')).ne') (oOnes_ne_zero (hfo N) (hfi N) ks hε)

theorem mgr_ne_zero {fo fi : ℝ → ℕ} (hfo : ∀ N, 0 < fo N) (hfi : ∀ N, 0 < fi N) (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε)
    {t : ℕ} (ht : 2 ≤ t) {c : ℝ} (hc : c ≠ 0) (a : ℝ) {N : ℝ} (hN : 0 < N) : mgr ks ε t c a fo fi N ≠ 0 := by
  unfold mgr
  simp only [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
  have : (0 : ℝ) < (t - 1 : ℕ) := by exact_mod_cast (by omega : 0 < t - 1)
  exact neg_ne_zero.2 (mul_ne_zero this.ne' (mst_ne_zero hfo hfi ks hε hc a hN))

/-- **The Muon steps are nonzero**: for c ≠ 0 every group's step at every width N > 0, and every grown part when t >= 2. -/
theorem hist_muon_nonzero (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) (t : ℕ) {c : ℝ} (hc : c ≠ 0) (a : ℝ) {N : ℝ} (hN : 0 < N) :
    (Hist.muon ks ε t c a).stE N ≠ 0 ∧ (Hist.muon ks ε t c a).stA N ≠ 0 ∧
    (Hist.muon ks ε t c a).stB N ≠ 0 ∧ (Hist.muon ks ε t c a).stO N ≠ 0 ∧
    (2 ≤ t → (Hist.muon ks ε t c a).grE N ≠ 0 ∧ (Hist.muon ks ε t c a).grA N ≠ 0 ∧
      (Hist.muon ks ε t c a).grB N ≠ 0 ∧ (Hist.muon ks ε t c a).grO N ≠ 0) := by
  have st : ∀ {fo fi : ℝ → ℕ}, (∀ N, 0 < fo N) → (∀ N, 0 < fi N) → ∀ a', mst ks ε c a' fo fi N ≠ 0 :=
    fun hfo hfi a' => by rw [mst, neg_mul]; exact neg_ne_zero.2 (mst_ne_zero hfo hfi ks hε hc a' hN)
  exact ⟨st pos_n pos_d0 0, st pos_n pos_n a, st pos_n pos_n a, st pos_d3 pos_n 0, fun h2 =>
    ⟨mgr_ne_zero pos_n pos_d0 ks hε h2 hc 0 hN, mgr_ne_zero pos_n pos_n ks hε h2 hc a hN,
      mgr_ne_zero pos_n pos_n ks hε h2 hc a hN, mgr_ne_zero pos_d3 pos_n ks hε h2 hc 0 hN⟩⟩

theorem muonNet_core0 (ks : ℕ) (ε : ℝ) (t : ℕ) (c : ℝ) : PNCore0 (muonNet ks ε t c) Lb A r (PreNorm.depth (-1)) :=
  wnet_core0 _ _ upper_kres_one
theorem muonNetH_core0 (ks : ℕ) (ε : ℝ) (t : ℕ) (c : ℝ) :
    PNCore0 (muonNetH ks ε t c) Lb A r (PreNorm.depth (-1/2)) :=
  wnet_core0 _ _ upper_kres_half

theorem muonNet_muon (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    PNMuon (muonNet ks ε t c) A r 0 :=
  hist_muon ks hε ht c 0 _ (by ring)
theorem muonNetH_muon (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    PNMuon (muonNetH ks ε t c) A r (2 * val A r (PreNorm.depth (-1/2))) :=
  hist_muon ks hε ht c _ _ (by rw [val_depth]; push_cast; ring)

/-- **`prenorm_trained_one_muon_natural` has instances with a nonzero Muon history**, on a ray where width and depth
    grow. -/
theorem witness_one_muon (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r ((muonNet ks ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_muon_natural r_nonneg (muonNet_core0 ks ε t c) (muonNet_muon ks hε ht c) (wnet_isGauss _ _)
    indep_Ze hasLaw_Ze (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-- **`prenorm_trained_half_muon_sym_natural` has instances with a nonzero Muon history.** -/
theorem witness_half_muon (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((muonNetH ks ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_sym_natural r_nonneg (muonNetH_core0 ks ε t c) (muonNetH_muon ks hε ht c)
    (wnet_isGauss _ _) measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo
    indep_Ze hasLaw_Ze (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun N l hl => wnet_bsym _ _ N l hl)

end TensorEngine.Rules.TrainedDeep.Witness
