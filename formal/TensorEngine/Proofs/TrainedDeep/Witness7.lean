/- Non-vacuity witness, part 7 (alpha = 1/2): a draw-dependent history with HORTH and HDEPTH from the joint init law.
   Every layer is trained by Adam for t >= 1 steps on the frozen gradient
   gamma(omega), the sum over the blocks of the first entry of each block's second Gaussian matrix (every layer reads
   every block's last matrix, as backpropagation does), with the learning rates of `Hist.adamHalf`. Adam's direction
   gamma / (|gamma| + epsilon) is odd in gamma, so no block has the sign symmetry (`drawNet_not_bsym`).
   The jointly iid init coordinates and constant input give `drawNet_jointLaw` and hence `witness_half_gauss`. -/
import TensorEngine.Proofs.TrainedDeep.HorthGauss
import TensorEngine.Proofs.TrainedDeep.Witness6

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

theorem measurable_initZ_w : ∀ N, Measurable (initZ Lb Ze Za Zb Zo N) := by
  intro N
  refine measurable_pi_iff.2 ?_
  rintro (q | (q | (⟨l, i, j⟩ | ⟨l, i, j⟩)))
  · exact measurable_Zo N q.1 q.2
  · exact measurable_Ze N q.1 q.2
  · exact measurable_Za l N i j
  · exact measurable_Zb l N i j

theorem n_pos (N : ℝ) : 0 < n N := Nat.succ_pos _

/-- The frozen gradient of draw ω: the sum over the blocks of the first entry of each block's second matrix. -/
noncomputable def gDraw (N : ℝ) (ω : Om N) : ℝ := ∑ l ∈ Finset.range (Lb N), Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω

theorem measurable_gDraw (N : ℝ) : Measurable (gDraw N) :=
  show Measurable fun ω : Om N => ∑ l ∈ Finset.range (Lb N), Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω from
    Finset.measurable_sum _ fun l _ => measurable_Zb l N _ _

/-- The draw with a single 1, at the first entry of block l's second matrix. -/
noncomputable def oneAt {N : ℝ} {l : ℕ} (hl : l < Lb N) : Om N := fun s =>
  if s = Sum.inr (Sum.inr (Sum.inl (⟨l, hl⟩, ⟨0, n_pos N⟩, ⟨0, n_pos N⟩))) then 1 else 0

theorem Zb_oneAt {N : ℝ} {l : ℕ} (hl : l < Lb N) (j : ℕ) :
    Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (oneAt hl) = if j = l then 1 else 0 := by
  unfold Zb oneAt
  split_ifs <;> simp_all

theorem gDraw_oneAt {N : ℝ} {l : ℕ} (hl : l < Lb N) : gDraw N (oneAt hl) = 1 := by
  simp [gDraw, Zb_oneAt, hl]

theorem measurable_adamDir (b1 b2 ε : ℝ) (s : ℕ) :
    Measurable fun γ : ℝ => Actions.adamDir b1 b2 ε (fun _ => γ) s := by
  have e : (fun γ : ℝ => Actions.adamDir b1 b2 ε (fun _ => γ) s) =
      fun γ => γ * (1 - b1 ^ s) / (1 - b1 ^ s) / (Real.sqrt (γ ^ 2 * (1 - b2 ^ s) / (1 - b2 ^ s)) + ε) := by
    funext γ
    unfold Actions.adamDir
    rw [mom1_frozen, mom2_frozen]
  rw [e]
  exact ((measurable_id.mul_const _).div_const _).div
    ((((measurable_id.pow_const 2).mul_const _).div_const _).sqrt.add_const _)

/-- Layer `L` trained by Adam for t steps with learning rate η on the frozen gradient `gDraw` at every entry. -/
noncomputable def adamLay {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (b1 b2 ε : ℝ) (t : ℕ) (η : ℝ → ℝ) :
    LinLayer Om m' nn :=
  { L with
    G := fun N ω _ _ => -∑ s ∈ Finset.Ico 1 t, η N * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) s
    ΔW := fun N ω _ _ => -η N * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) t }

theorem adamLay_measM {m' nn : ℝ → ℕ} {L : LinLayer Om m' nn} (hW : ∀ N, Measurable fun ω => L.W0' N ω)
    (b1 b2 ε : ℝ) (t : ℕ) (η : ℝ → ℝ) : LayMeasM (adamLay L b1 b2 ε t η) := fun N => by
  have hg : ∀ s, Measurable fun ω : Om N => Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) s := fun s =>
    (measurable_adamDir b1 b2 ε s).comp (measurable_gDraw N)
  refine ⟨hW N, measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_,
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_⟩
  · show Measurable fun ω : Om N => -∑ s ∈ Finset.Ico 1 t, η N * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) s
    exact (Finset.measurable_sum _ fun s _ => (hg s).const_mul (η N)).neg
  · show Measurable fun ω : Om N => -η N * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) t
    exact (hg t).const_mul _

/-- `netH` (init, input, branch multiplier, ε) with every layer trained by Adam on the draw's frozen gradient `gDraw`,
    at `Hist.adamHalf`'s learning rates: c (embedding), c N^(-3/2) (blocks), c N^-1 (readout). -/
noncomputable def drawNet (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : PNNet Om d0 n m d3 :=
  { netH with
    We := adamLay netH.We b1 b2 ε t fun _ => c
    Wa := fun l => adamLay (netH.Wa l) b1 b2 ε t fun N => c * N ^ (-(3 / 2) : ℝ)
    Wb := fun l => adamLay (netH.Wb l) b1 b2 ε t fun N => c * N ^ (-(3 / 2) : ℝ)
    Wo := adamLay netH.Wo b1 b2 ε t fun N => c * N ^ (-1 : ℝ) }

variable {b1 b2 ε : ℝ} {t : ℕ} {c : ℝ}

/-- The witness has independent Gaussian init coordinates and constant input. -/
theorem drawNet_jointLaw : PNJointInitLaw (drawNet b1 b2 ε t c) Lb Ze Za Zb Zo := by
  intro N
  let e : InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N) → Idx N := fun
    | .inl q => .inr (.inr (.inr q))
    | .inr (.inl q) => .inl q
    | .inr (.inr (.inl q)) => .inr (.inl q)
    | .inr (.inr (.inr q)) => .inr (.inr (.inl q))
  have he : Function.Injective e := by
    rintro (q | (q | (q | q))) (q' | (q' | (q' | q'))) h
    all_goals simp_all [e]
  have heq : initZ Lb Ze Za Zb Zo N = fun ω c => ω (e c) := by
    funext ω q
    rcases q with q | (q | (⟨l, i, j⟩ | ⟨l, i, j⟩))
    · rfl
    · rfl
    · simp [initZ, blocks, Za, e, l.isLt]
    · simp [initZ, blocks, Zb, e, l.isLt]
  have hZ : HasLaw (initZ Lb Ze Za Zb Zo N) (gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N))) volume := by
    rw [heq]
    classical
    exact hasLaw_gaussPi_restrict (Z := fun ω : Om N => ω) ⟨aemeasurable_id, Measure.map_id⟩ he
  let x : Fin (d0 N) → ℝ := fun _ => 1
  have hX : HasLaw ((drawNet b1 b2 ε t c).X0 N) (Measure.dirac x) volume := by
    change HasLaw (fun _ : Om N => x) (Measure.dirac x) volume
    exact ⟨measurable_const.aemeasurable, by rw [Measure.map_const, measure_univ, one_smul]⟩
  change HasLaw (fun ω => (initZ Lb Ze Za Zb Zo N ω, (drawNet b1 b2 ε t c).X0 N ω)) _ _
  rw [hX.map_eq]
  exact (indepFun_iff_hasLaw_prodMk_prod hZ hX).1 (indepFun_const_right (initZ Lb Ze Za Zb Zo N) x)

/-! ### the base point is `netH`'s -/

theorem drawNet_xs (N : ℝ) (ω : Om N) : ∀ l, (drawNet b1 b2 ε t c).xs N ω l = netH.xs N ω l
  | 0 => rfl
  | l + 1 => by
    have e : ∀ x, (drawNet b1 b2 ε t c).bb l N ω x = netH.bb l N ω x := fun _ => rfl
    calc (drawNet b1 b2 ε t c).xs N ω (l + 1)
        = fun i => (drawNet b1 b2 ε t c).xs N ω l i
          + netH.kres N * (drawNet b1 b2 ε t c).bb l N ω ((drawNet b1 b2 ε t c).xs N ω l) i := rfl
      _ = fun i => netH.xs N ω l i + netH.kres N * netH.bb l N ω (netH.xs N ω l) i := by
        rw [drawNet_xs N ω l, e]
      _ = netH.xs N ω (l + 1) := rfl

theorem drawNet_f : (drawNet b1 b2 ε t c).f = netH.f := by
  funext L N ω
  exact congrArg (Ops.rmsnorm netH.eps) (drawNet_xs N ω L)

/-! ### the base hypotheses -/

theorem drawNet_isGauss : PNIsGauss (drawNet b1 b2 ε t c) Lb Ze Za Zb Zo :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

theorem drawNet_measM : PNMeasM (drawNet b1 b2 ε t c) :=
  have H := wnet_measM (fun N => N ^ (-(1 / 2 : ℝ))) Hist.zero
  ⟨fun _ => measurable_const, adamLay_measM (fun N => (H.hE N).1) _ _ _ _ _,
    fun l => adamLay_measM (fun N => (H.hA l N).1) _ _ _ _ _, fun l => adamLay_measM (fun N => (H.hB l N).1) _ _ _ _ _,
    adamLay_measM (fun N => (H.hO N).1) _ _ _ _ _⟩

/-- Training by Adam on the draw's frozen gradient is Adam's step form with the alpha = 1/2 scales. -/
theorem drawNet_adam (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) :
    PNAdam (drawNet b1 b2 ε t c) A r muHalf := by
  have hu : 2 * val A r muHalf = 2 * (-(3 / 2) : ℝ) := by rw [val_muHalf]; ring
  have hup := upper_abs_rpow_sq c (-(3 / 2)) muHalf hu
  have huO : 2 * val A r (PreNorm.width (-1)) = 2 * (-1 : ℝ) := by rw [val_width]; push_cast; ring
  have hupO := upper_abs_rpow_sq c (-1) _ huO
  have hst : ∀ {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (η : ℝ → ℝ),
      AdamStep (adamLay L b1 b2 ε t η) b1 b2 ε t fun _ => η :=
    fun _ _ => ⟨fun N ω _ _ _ => gDraw N ω, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩
  exact ⟨b1, b2, ε, t, fun _ _ => c, fun _ N => c * N ^ (-(3 / 2) : ℝ), fun _ N => c * N ^ (-(3 / 2) : ℝ),
    fun _ N => c * N ^ (-1 : ℝ), fun _ => |c|, fun N => |c * N ^ (-(3 / 2) : ℝ)|, fun N => |c * N ^ (-(3 / 2) : ℝ)|,
    fun N => |c * N ^ (-1 : ℝ)|, hb1, hb1', hb2, hb2', hε, ht, fun _ _ _ _ => ⟨le_rfl, le_rfl, le_rfl, le_rfl⟩,
    hst netH.We fun _ => c, fun l => hst (netH.Wa l) fun N => c * N ^ (-(3 / 2) : ℝ),
    fun l => hst (netH.Wb l) fun N => c * N ^ (-(3 / 2) : ℝ), hst netH.Wo fun N => c * N ^ (-1 : ℝ),
    upper_const_sq |c|, hup, hup, hupO⟩

theorem drawNet_base0 (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) :
    PNBase0 (drawNet b1 b2 ε t c) Lb A r muHalf (PreNorm.depth (-1/2)) := by
  have H := netH_base0
  exact
    { pos := H.pos, hd0 := H.hd0, hn := H.hn, hm := H.hm, hd3 := H.hd3, hL := H.hL, blkA := H.blkA, blkB := H.blkB
      kE := H.kE, kA := H.kA, kB := H.kB, kO := H.kO, sE := H.sE, sA := H.sA, sB := H.sB, sO := H.sO
      kres := H.kres, heps := H.heps, hX := H.hX, adam := drawNet_adam hb1 hb1' hb2 hb2' hε ht
      hWo2 := H.hWo2, horthO := H.horthO, hsdO := H.hsdO
      hindO := fun N i => by
        rw [drawNet_f]
        exact H.hindO N i
      hfm := fun N j => by
        rw [drawNet_f]
        exact H.hfm N j }

/-! ### the history is draw-dependent -/

/-- The steps are nonzero wherever the frozen gradient is. -/
theorem adamLay_step_ne {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2)
    (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) {η : ℝ → ℝ} {N : ℝ} (hη : η N ≠ 0) {ω : Om N} (hω : gDraw N ω ≠ 0)
    (i j) : (adamLay L b1 b2 ε t η).ΔW N ω i j ≠ 0 := by
  show -η N * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) t ≠ 0
  rw [adamDir_frozen hb1 hb1' hb2 hb2' ht]
  exact mul_ne_zero (neg_ne_zero.2 hη) (div_ne_zero hω (add_pos_of_pos_of_nonneg (abs_pos.2 hω) hε).ne')

theorem drawNet_step_ne (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) {ω : Om N} (hω : gDraw N ω ≠ 0) :
    (∀ i j, (drawNet b1 b2 ε t c).We.ΔW N ω i j ≠ 0) ∧ (∀ l i j, ((drawNet b1 b2 ε t c).Wa l).ΔW N ω i j ≠ 0) ∧
      (∀ l i j, ((drawNet b1 b2 ε t c).Wb l).ΔW N ω i j ≠ 0) ∧ ∀ i j, (drawNet b1 b2 ε t c).Wo.ΔW N ω i j ≠ 0 :=
  have h32 : c * N ^ (-(3 / 2) : ℝ) ≠ 0 := mul_ne_zero hc (Real.rpow_pos_of_pos hN _).ne'
  ⟨adamLay_step_ne netH.We hb1 hb1' hb2 hb2' hε ht (η := fun _ => c) hc hω,
    fun l => adamLay_step_ne (netH.Wa l) hb1 hb1' hb2 hb2' hε ht (η := fun N => c * N ^ (-(3 / 2) : ℝ)) h32 hω,
    fun l => adamLay_step_ne (netH.Wb l) hb1 hb1' hb2 hb2' hε ht (η := fun N => c * N ^ (-(3 / 2) : ℝ)) h32 hω,
    adamLay_step_ne netH.Wo hb1 hb1' hb2 hb2' hε ht (η := fun N => c * N ^ (-1 : ℝ))
      (mul_ne_zero hc (Real.rpow_pos_of_pos hN _).ne') hω⟩

/-- **No block has the sign symmetry**: for c ≠ 0 no flip of block l's second init matrix fixes the history, since it
    moves the frozen gradient from 1 to -1 at the draw `oneAt` and Adam's direction is odd. -/
theorem drawNet_not_bsym (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) (E : ∀ N, Set (Om N)) {l : ℕ} (hl : l < Lb N) :
    ¬ BSym (drawNet b1 b2 ε t c) E N l := by
  rintro ⟨τ, hτ⟩
  have hsd : N ^ (-(1 / 2 : ℝ)) ≠ 0 := (Real.rpow_pos_of_pos hN _).ne'
  have hsum : ∀ ω : Om N, gDraw N (τ ω) = gDraw N ω - 2 * Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω := fun ω => by
    have hfix : ∀ j, j ≠ l → Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (τ ω) = Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω :=
      fun j hj => by
        have h : N ^ (-(1 / 2 : ℝ)) * Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (τ ω)
            = N ^ (-(1 / 2 : ℝ)) * Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω :=
          congrFun (congrFun (hτ.fb j hj ω).1 ⟨0, n_pos N⟩) ⟨0, n_pos N⟩
        exact mul_left_cancel₀ hsd h
    have hflip : Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (τ ω) = -Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω := by
      have h : N ^ (-(1 / 2 : ℝ)) * Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (τ ω)
          = -(N ^ (-(1 / 2 : ℝ)) * Zb l N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω) :=
        congrFun (congrFun (hτ.flip ω).1 ⟨0, n_pos N⟩) ⟨0, n_pos N⟩
      exact mul_left_cancel₀ hsd (h.trans (mul_neg _ _).symm)
    have herase : ∑ j ∈ (Finset.range (Lb N)).erase l, Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ (τ ω)
        = ∑ j ∈ (Finset.range (Lb N)).erase l, Zb j N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω :=
      Finset.sum_congr rfl fun j hj => hfix j (Finset.ne_of_mem_erase hj)
    unfold gDraw
    rw [← Finset.add_sum_erase _ _ (Finset.mem_range.2 hl), ← Finset.add_sum_erase _ _ (Finset.mem_range.2 hl),
      herase, hflip]
    ring
  have hst : -c * Actions.adamDir b1 b2 ε (fun _ => gDraw N (τ (oneAt hl))) t
      = -c * Actions.adamDir b1 b2 ε (fun _ => gDraw N (oneAt hl)) t :=
    congrFun (congrFun ((hτ.fe (oneAt hl)).2.2) ⟨0, n_pos N⟩) ⟨0, Nat.one_pos⟩
  have e1 : (1 : ℝ) - 2 * 1 = -1 := by norm_num
  rw [hsum (oneAt hl), gDraw_oneAt hl, Zb_oneAt hl l, ite_eq_left rfl, e1, adamDir_frozen hb1 hb1' hb2 hb2' ht,
    adamDir_frozen hb1 hb1' hb2 hb2' ht, abs_neg, abs_one] at hst
  have hd : -c * (-1 / (1 + ε)) - -c * (1 / (1 + ε)) = 2 * c / (1 + ε) := by ring
  rw [hst, sub_self] at hd
  exact div_ne_zero (mul_ne_zero two_ne_zero hc) (add_pos_of_pos_of_nonneg one_pos hε).ne' hd.symm

/-- **`prenorm_trained_half_gauss_natural` has an instance with a draw-dependent history** in which no block has the
    sign symmetry (`drawNet_not_bsym`): the engine's alpha = 1/2 exponents bound every tensor and change, HDEPTH holds,
    and the event fails with probability at most the union bound. -/
theorem witness_half_gauss (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((drawNet b1 b2 ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    PNHDepthAdd (drawNet b1 b2 ε t c) Lb (PNEvent Lb Ze Za Zb Zo) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_gauss_natural r_nonneg (drawNet_base0 hb1 hb1' hb2 hb2' hε ht).toPNStruct
    (drawNet_adam hb1 hb1' hb2 hb2' hε ht) drawNet_isGauss drawNet_measM.toAE measurable_initZ_w drawNet_jointLaw

end TensorEngine.Rules.TrainedDeep.Witness
