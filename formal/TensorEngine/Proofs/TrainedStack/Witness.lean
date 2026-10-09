/- Non-vacuity witness for the Muon theorems of the trained pre-norm stack: the growing width-and-depth ray of
   `TrainedDeep.Witness1` (n = m = L = ceil(N) + 1, Gaussian init at the engine's scales, input 1, norm eps 1) with the zero
   history, which is Muon's: the step is -η orthogonalise(0) = 0 for the learning rate η = 0 (`orthogonalise_zero`). All
   hypotheses of `prenorm_trained_one_muon_natural` and `prenorm_trained_half_muon_sym_natural` hold on it, for both
   depth exponents, so their conclusions are instantiated (the hypotheses are jointly satisfiable on a growing ray with
   Gaussian init; a nonzero Muon history is not constructed here). -/
import TensorEngine.Proofs.TrainedStack.CoreC
import TensorEngine.Proofs.TrainedDeep.Witness6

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

/-- The zero history is Muon's (orthogonalise of the zero matrix is zero; the learning rate is 0). -/
theorem muon_zero (κ : ℝ → ℝ) (uS : ℝ) : PNMuon (wnet κ Hist.zero) A r uS := by
  have z : ∀ (f : ℝ → ℝ) (v : ℝ), (∀ N, f N = 0) → UB f v := fun f v hf => ⟨0, le_rfl, fun N hN => by simp [hf N]⟩
  have ms0 : ∀ {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn), (∀ N ω i j, L.ΔW N ω i j = 0) → (∀ N ω i j, L.G N ω i j = 0) →
      MuonStep L 0 0 1 (fun _ _ => 0) := fun L hΔ hG =>
    ⟨fun _ _ _ _ _ => 0, fun N ω i j => by simp [hΔ N ω i j], fun N ω i j => by simp [hG N ω i j]⟩
  refine ⟨0, 0, 1, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
    fun _ => 0, le_rfl, le_rfl, fun s _ _ N => by simp, ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    fun l => ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl), ms0 _ (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl),
    z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp), z _ _ (fun N => by simp)⟩

/-- One step of Muon on the frozen rank-one all-ones gradient, with group learning rates `e`, `b`, and `o`. -/
noncomputable def Hist.muonRankOne (e b o : ℝ → ℝ) : Hist :=
  { stE := fun N => -e N / (Real.sqrt (n N * d0 N) + 1), grE := fun _ => 0
    stA := fun N => -b N / (Real.sqrt (m N * n N) + 1), grA := fun _ => 0
    stB := fun N => -b N / (Real.sqrt (n N * m N) + 1), grB := fun _ => 0
    stO := fun N => -o N / (Real.sqrt (d3 N * n N) + 1), grO := fun _ => 0 }

private theorem muonStep_ones {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (c : ℝ → ℝ)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -c N / (Real.sqrt (m' N * nn N) + 1))
    (hG : ∀ N ω i j, L.G N ω i j = 0) :
    MuonStep L 0 1 1 (fun _ N => c N) := by
  refine ⟨fun _ _ _ _ _ => 1, ?_, ?_⟩
  · intro N ω i j
    rw [hΔ]
    simp [Ops.orthogonalise, Ops.orthogonaliseStored, Ops.nsIter, Ops.nsFrob, Ops.Stored.get_ofFn]
  · intro N ω i j
    rw [hG]
    simp

theorem hist_muonRankOne (κ e b o : ℝ → ℝ) (mE mB mO : ℝ → ℝ)
    (he : ∀ N, |e N| ≤ mE N) (hb : ∀ N, |b N| ≤ mB N) (ho : ∀ N, |o N| ≤ mO N)
    (uS : ℝ)
    (uE : UB (fun N => (121 / 100 * mE N) ^ 2 * ((d0 N : ℝ) / n N)) 0)
    (uB : UB (fun N => (121 / 100 * mB N) ^ 2 * ((n N : ℝ) / m N)) uS)
    (uB' : UB (fun N => (121 / 100 * mB N) ^ 2 * ((m N : ℝ) / n N)) uS)
    (uO : UB (fun N => (121 / 100 * mO N) ^ 2 * ((n N : ℝ) / d3 N)) 0) :
    PNMuon (wnet κ (Hist.muonRankOne e b o)) A r uS := by
  refine ⟨0, 1, 1, fun _ => e, fun _ => b, fun _ => b, fun _ => o, mE, mB, mB, mO, by norm_num,
    le_rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro s hs hst N
    exact ⟨he N, hb N, hb N, ho N⟩
  · exact muonStep_ones _ e (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
  · intro l
    exact muonStep_ones _ b (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
  · intro l
    exact muonStep_ones _ b (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
  · exact muonStep_ones _ o (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
  · simpa [wnet, layE] using uE
  · simpa [wnet, layA] using uB
  · simpa [wnet, layB] using uB'
  · simpa [wnet, layO] using uO

noncomputable def muonReadoutRate (N : ℝ) : ℝ := 1 / Real.sqrt (n N)

theorem muonRankOne_nonzero (e b o : ℝ → ℝ) (he : ∀ N, e N ≠ 0) (hb : ∀ N, b N ≠ 0)
    (ho : ∀ N, o N ≠ 0) (N : ℝ) :
    (Hist.muonRankOne e b o).stE N ≠ 0 ∧ (Hist.muonRankOne e b o).stA N ≠ 0 ∧
    (Hist.muonRankOne e b o).stB N ≠ 0 ∧ (Hist.muonRankOne e b o).stO N ≠ 0 := by
  have den : ∀ a : ℕ, Real.sqrt a + 1 ≠ 0 := fun a => ne_of_gt (by positivity)
  simp only [Hist.muonRankOne]
  exact ⟨div_ne_zero (neg_ne_zero.2 (he N)) (den _), div_ne_zero (neg_ne_zero.2 (hb N)) (den _),
    div_ne_zero (neg_ne_zero.2 (hb N)) (den _), div_ne_zero (neg_ne_zero.2 (ho N)) (den _)⟩

private theorem muon_rank_one_alpha_one :
    PNMuon (wnet (fun N => N ^ (-1 : ℝ))
      (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate)) A r 0 := by
  have hn : ∀ N, (0 : ℝ) < n N := fun N => by exact_mod_cast (Nat.succ_pos _)
  have hq : ∀ N, |muonReadoutRate N| = muonReadoutRate N := fun N => abs_of_pos (by simp [muonReadoutRate, hn])
  have uE : UB (fun N => (121 / 100 * (1 : ℝ)) ^ 2 * ((d0 N : ℝ) / n N)) 0 := by
    refine ⟨(121 / 100) ^ 2, sq_nonneg _, fun N hN => ?_⟩
    simp only [d0, Nat.cast_one, Real.rpow_zero, mul_one]
    have hn1 : (1 : ℝ) ≤ n N := by exact_mod_cast (Nat.one_le_iff_ne_zero.2 (Nat.succ_ne_zero _))
    nlinarith [sq_nonneg (121 / 100 : ℝ)]
  have uB : UB (fun N => (121 / 100 * (1 : ℝ)) ^ 2 * ((n N : ℝ) / m N)) 0 := by
    refine ⟨(121 / 100) ^ 2, sq_nonneg _, fun N hN => ?_⟩
    simp [m, hn N]
  have uO : UB (fun N => (121 / 100 * muonReadoutRate N) ^ 2 * ((n N : ℝ) / d3 N)) 0 := by
    refine ⟨(121 / 100) ^ 2, sq_nonneg _, fun N hN => ?_⟩
    rw [show muonReadoutRate N ^ 2 * (n N : ℝ) = 1 by
      simp [muonReadoutRate, div_pow, Real.sq_sqrt (hn N).le]]
    simp [d3]
  exact hist_muonRankOne _ _ _ _ _ _ _ (fun N => by simp) (fun N => by simp) (fun N => le_of_eq (hq N)) 0
    uE uB (by simpa [m] using uB) uO

/-- **The Muon hypothesis has a nondegenerate instance at every width**: every group takes a nonzero step obtained by
    orthogonalising a rank-one all-ones direction, with the natural `α = 1` learning-rate scales. -/
theorem muon_nonzero_history :
    PNMuon (wnet (fun N => N ^ (-1 : ℝ))
      (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate)) A r 0 ∧
    ∀ N, (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate).stE N ≠ 0 ∧
      (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate).stA N ≠ 0 ∧
      (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate).stB N ≠ 0 ∧
      (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate).stO N ≠ 0 := by
  refine ⟨muon_rank_one_alpha_one, fun N => muonRankOne_nonzero _ _ _ (fun _ => one_ne_zero)
    (fun _ => one_ne_zero) ?_ N⟩
  intro M
  simp [muonReadoutRate]
  exact Real.sqrt_ne_zero'.2 (by exact_mod_cast (Nat.succ_pos (Nat.ceil M)))

noncomputable def muonNet1 : PNNet Om d0 n m d3 :=
  wnet (fun N => N ^ (-1 : ℝ)) (Hist.muonRankOne (fun _ => 1) (fun _ => 1) muonReadoutRate)

theorem muonNet1_core0 : PNCore0 muonNet1 Lb A r (PreNorm.depth (-1)) := by
  refine { net1_core0 with hindO := ?_, hfm := ?_ }
  · exact wnet_hindO _ _
  · intro N j
    exact ((continuous_apply j).measurable.comp
      ((wnet _ _).meas_f (wnet_measM _ _) one_pos (Lb N) N)).aestronglyMeasurable

/-- **The `α = 1` Muon depth bound has a nondegenerate instance**: the same Gaussian growing-width/depth ray as
    `witness_one_muon`, but every matrix group takes a nonzero executed rank-one Muon step. -/
theorem witness_one_muon_nonzero :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (muonNet1.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_muon_natural r_nonneg muonNet1_core0 muon_rank_one_alpha_one (wnet_isGauss _ _)
    indep_Ze hasLaw_Ze (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl)
    (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo


theorem net1_core0 : PNCore0 net1 Lb A r (PreNorm.depth (-1)) := core0_of_base0 net1_base0
theorem netH_core0 : PNCore0 netH Lb A r (PreNorm.depth (-1/2)) := core0_of_base0 netH_base0

/-- **`prenorm_trained_one_muon_natural` has instances**, on a ray where width and depth grow. -/
theorem witness_one_muon :
    (∀ i (hi : i < PreNorm.vals.length), ChangeR A r (net1.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_muon_natural r_nonneg net1_core0 (muon_zero _ 0) (wnet_isGauss _ _) indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-- **`prenorm_trained_half_muon_sym_natural` has instances.** -/
theorem witness_half_muon :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (netH.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_sym_natural r_nonneg netH_core0 (muon_zero _ _) (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun N l hl => wnet_bsym _ _ N l hl)

end TensorEngine.Rules.TrainedDeep.Witness
