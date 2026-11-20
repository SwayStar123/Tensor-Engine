/- Non-vacuity witness, part 7 (alpha = 1/2): a training history that DEPENDS ON THE DRAW, with HDEPTH from the blocks'
   Gaussian law. Every layer of the alpha = 1/2 witness is trained by Adam for t >= 1 steps on the frozen gradient
   gamma(omega), the first entry of block 0's second Gaussian matrix, with the learning rates of `Hist.adamHalf`.
   Adam's direction gamma / (|gamma| + epsilon) is odd in gamma, so the sign flip of that matrix negates the history and
   block 0 has no sign symmetry (`drawNet_not_bsym`): `prenorm_trained_half_sym` does not apply, while
   `prenorm_trained_half_gauss_natural` does (`witness_half_gauss`). The base point reads only the init matrices, so the
   base-point facts (HORTH, the readout's independence) are those of the untrained witness. -/
import TensorEngine.Proofs.TrainedDeep.InitHolderGauss
import TensorEngine.Proofs.TrainedDeep.Witness6

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- The witness's block coordinates are entries of its draw, so their law is the product Gaussian. -/
theorem blocks_hasLaw (N : ℝ) : HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume := by
  let e : BlkIdx (Lb N) (n N) (m N) → Idx N := Sum.elim (fun c => .inr (.inl c)) (fun c => .inr (.inr (.inl c)))
  have he : Function.Injective e := by
    rintro (c | c) (c' | c') h <;> simp_all [e]
  have hb : blocks Za Zb (Lb N) N = fun ω c => ω (e c) := by
    funext ω c
    rcases c with ⟨l, i, j⟩ | ⟨l, i, j⟩
    · simp [blocks, Za, e, l.isLt]
    · simp [blocks, Zb, e, l.isLt]
  rw [hb]
  classical
  exact ⟨(measurable_pi_iff.2 fun c => measurable_pi_apply (e c)).aemeasurable, gaussPi_map_restrict he⟩

theorem n_pos (N : ℝ) : 0 < n N := Nat.succ_pos _

/-- The frozen gradient of draw ω: the first entry of block 0's second Gaussian matrix. -/
noncomputable def gDraw (N : ℝ) (ω : Om N) : ℝ := Zb 0 N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩ ω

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
    (measurable_adamDir b1 b2 ε s).comp (measurable_Zb 0 N ⟨0, n_pos N⟩ ⟨0, n_pos N⟩)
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

theorem drawNet_b (N : ℝ) (ω : Om N) (l : ℕ) : (drawNet b1 b2 ε t c).b N ω l = netH.b N ω l :=
  (congrArg ((drawNet b1 b2 ε t c).bb l N ω) (drawNet_xs N ω l)).trans rfl

theorem drawNet_f : (drawNet b1 b2 ε t c).f = netH.f := by
  funext L N ω
  exact congrArg (Ops.rmsnorm netH.eps) (drawNet_xs N ω L)

/-- HORTH, from the sign flip of `netH` (the base point does not read the history). -/
theorem drawNet_horth (N : ℝ) (l : ℕ) (hl : l < Lb N) :
    ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
      (fun ω => crossN ((drawNet b1 b2 ε t c).xs N ω l) ((drawNet b1 b2 ε t c).b N ω l)) ω = 0 := by
  simp only [drawNet_xs, drawNet_b]
  exact wnet_horth (fun N => N ^ (-(1 / 2 : ℝ))) Hist.zero N l hl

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

/-- **No sign symmetry for block 0**: for c ≠ 0 no flip of block 0's second init matrix fixes the history, since it
    negates the frozen gradient and Adam's direction is odd. -/
theorem drawNet_not_bsym (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) (E : ∀ N, Set (Om N)) : ¬ BSym (drawNet b1 b2 ε t c) E N 0 := by
  rintro ⟨τ, hτ⟩
  have key : ∀ ω : Om N, gDraw N ω ≠ 0 → False := fun ω hω0 => by
    have hW : N ^ (-(1 / 2 : ℝ)) * gDraw N (τ ω) = -(N ^ (-(1 / 2 : ℝ)) * gDraw N ω) :=
      congrFun (congrFun (hτ.flip ω).1 ⟨0, n_pos N⟩) ⟨0, n_pos N⟩
    have hg : gDraw N (τ ω) = -gDraw N ω :=
      mul_left_cancel₀ (Real.rpow_pos_of_pos hN _).ne' (hW.trans (mul_neg _ _).symm)
    have hst : -c * Actions.adamDir b1 b2 ε (fun _ => gDraw N (τ ω)) t
        = -c * Actions.adamDir b1 b2 ε (fun _ => gDraw N ω) t :=
      congrFun (congrFun ((hτ.fe ω).2.2) ⟨0, n_pos N⟩) ⟨0, Nat.one_pos⟩
    rw [adamDir_frozen hb1 hb1' hb2 hb2' ht, adamDir_frozen hb1 hb1' hb2 hb2' ht, hg, abs_neg] at hst
    have hd : -c * (-gDraw N ω / (|gDraw N ω| + ε)) - -c * (gDraw N ω / (|gDraw N ω| + ε))
        = 2 * c * gDraw N ω / (|gDraw N ω| + ε) := by ring
    rw [hst, sub_self] at hd
    exact div_ne_zero (mul_ne_zero (mul_ne_zero two_ne_zero hc) hω0)
      (add_pos_of_pos_of_nonneg (abs_pos.2 hω0) hε).ne' hd.symm
  exact key (fun _ => (1 : ℝ) : Idx N → ℝ) (by simp [gDraw, Zb, Lb])

/-- **`prenorm_trained_half_gauss_natural` has an instance with a draw-dependent history** that the sign-symmetry route
    does not cover (`drawNet_not_bsym`): the engine's alpha = 1/2 exponents bound every tensor and change, and the
    event fails with probability at most the union bound. -/
theorem witness_half_gauss (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((drawNet b1 b2 ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_gauss_natural r_nonneg (drawNet_base0 hb1 hb1' hb2 hb2' hε ht) drawNet_isGauss
    (fun N _ => blocks_hasLaw N) drawNet_measM.toAE (fun N l hl => drawNet_horth N l hl) measurable_Ze
    (fun N l _ => measurable_Za l N) (fun N l _ => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun _ _ hl => indep_Za hl) (fun _ _ hl => hasLaw_Za hl) (fun _ _ hl => indep_Zb hl) (fun _ _ hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo

end TensorEngine.Rules.TrainedDeep.Witness
