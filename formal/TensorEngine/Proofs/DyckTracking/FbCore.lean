/- P485 Theorem 3′: the tracking rate of the observable and of the scalars of a feedback program on the good event,
   at every profile of a family whose gates are all dead or all live, for observables with a polynomial θ-jet
   envelope. -/
import TensorEngine.Proofs.DyckTracking.ChkTheorem
import TensorEngine.Proofs.DyckTracking.FbWitness
import TensorEngine.Proofs.DyckTracking.Matrices

open MeasureTheory Finset Filter Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}

/-- Fit data with the size over the inactivity radius as the controlling quantity and the cube radius `r`, with
pairwise distinct slope, scale and scalar coordinates in a cube of `2K+2+L` parameters. -/
def fbFit {ι : Type} (U : Usage C M L) (N : ι → PosProfile C) (r : ι → ℝ) (K : ℕ) (a : C) (tt : ℕ → ℕ)
    (Γ : ∀ j, Row j → Mask L → Row L → ℝ) : FitData U N (2 * K + 2 + L) where
  cls := a
  tt := tt
  B := fun _ => 1
  c := fun _ => 0
  ρ := fun i => size U K (N i) / r i
  κ := fun j => ⟨min j K, by omega⟩
  κ' := fun j => ⟨K + 1 + min j K, by omega⟩
  κθ := fun ℓ => ⟨2 * K + 2 + ℓ, by omega⟩
  rθ := r
  Γ := Γ

omit [Fintype C] [Nonempty C] in
/-- The pairwise distinctness of the cube coordinates of `fbFit`. -/
lemma fbFit_distinct {ι : Type} {U : Usage C M L} (N : ι → PosProfile C) (r : ι → ℝ) (a : C) (tt : ℕ → ℕ)
    (Γ : ∀ j, Row j → Mask L → Row L → ℝ) :
    (∀ j < K, ∀ j' < K, (fbFit U N r K a tt Γ).κ j = (fbFit U N r K a tt Γ).κ j' → j = j') ∧
    (∀ j < K, ∀ j' < K, (fbFit U N r K a tt Γ).κ' j = (fbFit U N r K a tt Γ).κ' j' → j = j') ∧
    (∀ j < K, ∀ j' < K, (fbFit U N r K a tt Γ).κ j ≠ (fbFit U N r K a tt Γ).κ' j') ∧
    (∀ ℓ, ∀ j < K, (fbFit U N r K a tt Γ).κθ ℓ ≠ (fbFit U N r K a tt Γ).κ j) ∧
    (∀ ℓ, ∀ j < K, (fbFit U N r K a tt Γ).κθ ℓ ≠ (fbFit U N r K a tt Γ).κ' j) ∧
    StrictMono (fbFit U N r K a tt Γ).κθ := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals first
    | exact fun ℓ ℓ' hℓ => by
        simp only [fbFit, Fin.mk_lt_mk]
        omega
    | (intro j hj j' hj' he
       have := congrArg Fin.val he
       simp only [fbFit] at this
       omega)
    | (intro ℓ j hj he
       have := congrArg Fin.val he
       simp only [fbFit] at this
       omega)

/-- Every step of an admissible program has a θ-jet of its link feature: some scalar jets make `fbFit` jet-regular. -/
lemma fbFit_jets {ι : Type} {U : Usage C M L} (N : ι → PosProfile C) {r : ι → ℝ} (hb : JetBoxes U K N r)
    (h : Reusable U K) (a : C) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) :
    ∃ Γ, (fbFit U N r K a tt Γ).Jets K := by
  have H : ∀ j, ∃ Γ : Row j → Mask L → Row L → ℝ, j < K → (∃ (S : Set (Row L)) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      (∀ i, Metric.closedBall (thetaStar U (N i) j) (r i) ⊆ S) ∧ ∀ (c : Row L) (r : ℝ), 0 < r → r ≤ 1 →
        Metric.closedBall c r ⊆ S → TJet (A * (2 + ‖c‖) ^ e) d c r (fun u θ => feature U j (tt j) θ u) Γ) ∧
      (∀ u v : Row j, (∀ i : Fin j, i.val ∈ U.reads (tt j) → u i = v i) → Γ u = Γ v) ∧
      (tt j = j → ∀ u a θ, Γ u a θ = 0) := fun j => by
    by_cases hj : j < K
    · obtain ⟨S, Γ, A, d, e, hA, hd, hB, hT, hS, hz⟩ := (htt j hj).tjet hb h hj
      exact ⟨Γ, fun _ => ⟨⟨S, A, d, e, hA, hd, hB, hT⟩, hS, hz⟩⟩
    · exact ⟨fun _ _ _ => 0, fun hj' => absurd hj' hj⟩
  choose Γ hΓ using H
  have hd := fbFit_distinct (U := U) (K := K) N r a tt Γ
  exact ⟨Γ, hd.2.2.2.2.2, fun l j hj => ⟨hd.2.2.2.1 l j hj, hd.2.2.2.2.1 l j hj⟩, hb.pos,
    fun i => by
      simp only [fbFit]
      rw [mul_div_cancel₀ _ (hb.pos i).1.ne']
      exact one_le_size,
    hb, fun j hj => (hΓ j hj).1, fun j hj => (hΓ j hj).2.1, fun j hj => (hΓ j hj).2.2⟩

omit [Fintype C] [Nonempty C] in
/-- The observable of a class has the polynomial θ-jet envelope of the observable. -/
lemma polyJetBy_observe {U : Usage C M L} {S : Set (Row L)} {A : ℝ} {q e : ℕ} {F : Observable K L}
    (hF : PolyJetBy A q e S fun u θ => F (u, θ)) (a : C) :
    PolyJetBy A q e S fun (u : Row K) θ => observe U a F θ u := by
  obtain ⟨Γ, hT, -⟩ := classJet (U := U) hF a (g' := fun u θ => observe U a F θ u) fun _ _ => rfl
  refine ⟨?_, Γ, hT⟩
  have hm : Measurable fun z : Row K × Row L => (keepRow (classRead U a K) z.1, z.2) :=
    ((measurable_keepRow _).comp measurable_fst).prodMk measurable_snd
  have e : (fun z : Row K × Row L => observe U a F z.2 z.1) =
      fun z => F (keepRow (classRead U a K) z.1, z.2) := funext fun z => by simp [observe, mask_eq_keepRow]
  show Measurable fun z : Row K × Row L => observe U a F z.2 z.1
  rw [e]
  exact hF.1.comp hm

omit [Fintype C] [Nonempty C] in
lemma reads_observe {U : Usage C M L} (a : C) (F : Observable K L) (θ : Row L) :
    Reads U a fun u => observe U a F θ u := fun u v h => by
  have he : U.skeleton.mask a u = U.skeleton.mask a v := funext fun i => by
    unfold VarDim.Program.mask
    split_ifs with hi
    exacts [h i hi, rfl]
  simp only [observe, he]

variable {U : Usage C M L}

/-- The constants of a schedule at a profile of controlled size: moments multiply by `Cm ρ^cm` and maps by their
polynomial Lipschitz modulus at the population scalars. -/
lemma exists_sched_consts {ι : Type} {N : ι → PosProfile C} {ρ : ι → ℝ} (hp : PolyMaps U)
    (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) (h1 : ∀ i, 1 ≤ ρ i) (hθ : Ctl ρ fun i => ‖thetaStar U (N i) K‖)
    (Cm : Fin L → ℝ) (cm : Fin L → ℕ) :
    ∃ (Q : ℝ) (E : ℕ) (ω : ι → Fin L → ℝ → ℝ), 1 ≤ Q ∧ (∀ i, MapModulus U (N i) 1 (ω i)) ∧
      ∀ (i : ι) (ε₀ : ℝ), 0 ≤ ε₀ → ∀ σ : Sched U ε₀ (ρ i) Cm cm (ω i), σ.τ L ≤ Q * ρ i ^ E * ε₀ := by
  obtain ⟨Zθ, cθ, hZθ0, hZθ⟩ := hθ
  have hmapd : ∀ ℓ : Fin L, ∃ (Am : ℝ) (em : ℕ), 0 ≤ Am ∧ ∀ Φ, U.skeleton.scalar ℓ = .map Φ →
      ∀ x y : Row ℓ.val, |Φ x - Φ y| ≤ Am * (1 + ‖x‖ + ‖y‖) ^ em * ‖x - y‖ := fun ℓ => by
    cases hs : U.skeleton.scalar ℓ with
    | moment ψ => exact ⟨0, 0, le_rfl, fun Φ h' => by cases h'⟩
    | map Φ =>
      obtain ⟨Am, em, hAm, -, hlip⟩ := hp ℓ Φ hs
      refine ⟨Am, em, hAm, fun Φ' h' x y => ?_⟩
      cases h'
      exact hlip x y
  choose Am em hAm hlip using hmapd
  set Kn : ℕ → ℝ := fun n => if hn : n < L then |Cm ⟨n, hn⟩| + Am ⟨n, hn⟩ * (2 + 2 * Zθ) ^ em ⟨n, hn⟩ else 0 with hKn
  set en : ℕ → ℕ := fun n => if hn : n < L then cm ⟨n, hn⟩ + cθ * em ⟨n, hn⟩ else 0 with hen
  have hKℓ (ℓ : Fin L) : Kn ℓ = |Cm ℓ| + Am ℓ * (2 + 2 * Zθ) ^ em ℓ := by simp [hKn, ℓ.2]
  have heℓ (ℓ : Fin L) : en ℓ = cm ℓ + cθ * em ℓ := by simp [hen, ℓ.2]
  have hZ0 := hZθ0
  refine ⟨∏ j ∈ range L, max 1 (Kn j), ∑ j ∈ range L, en j, fun i ℓ t => Am ℓ * (2 + 2 *
      ‖thetaStar U (N i) K‖) ^ em ℓ * t,
    Finset.prod_induction _ (fun x => 1 ≤ x) (fun a b ha hb => one_le_mul_of_one_le_of_one_le ha hb) le_rfl
      (fun j _ => le_max_left _ _), fun i ℓ Φ hΦ t ht0 ht1 y hy => ?_, fun i ε₀ h0 σ => ?_⟩
  · have hyn : ‖y - prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖ ≤ t :=
      (pi_norm_le_iff_of_nonneg ht0).2 fun l => by simpa using hy l
    have hstar : ‖prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖ ≤ ‖thetaStar U (N i) K‖ :=
      (norm_prior_le _ _).trans (norm_thetaStar_le (U := U) (N i) (htime ℓ))
    have hy1 : ‖y‖ ≤ ‖prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖ + 1 := by
      calc ‖y‖ = ‖(y - prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))) +
            prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖ := by rw [sub_add_cancel]
        _ ≤ _ := (norm_add_le _ _).trans (by linarith)
    refine (hlip ℓ Φ hΦ y _).trans ?_
    have hb : 1 + ‖y‖ + ‖prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖ ≤ 2 + 2 * ‖thetaStar U (N i) K‖ := by
      linarith
    exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) (hAm ℓ)) hyn
      (norm_nonneg _) (by
        have := hAm ℓ
        positivity)
  · have hρ1 := h1 i
    have hρ0 : 0 ≤ ρ i := by linarith
    have hnorm : 2 + 2 * ‖thetaStar U (N i) K‖ ≤ (2 + 2 * Zθ) * ρ i ^ cθ := by
      have := (le_abs_self _).trans (hZθ i)
      have h2 : 1 ≤ ρ i ^ cθ := one_le_pow₀ hρ1
      nlinarith [mul_le_mul_of_nonneg_left h2 hZ0]
    refine σ.le_poly h0 hρ1 Kn en (fun j => ?_) (fun ℓ ψ hψ => ?_) (fun ℓ Φ hΦ t ht => ?_)
    · by_cases hj : j < L
      · simp only [hKn, dif_pos hj]
        have := hAm ⟨j, hj⟩
        positivity
      · simp [hKn, hj]
    · rw [hKℓ, heℓ, pow_add]
      have : 0 ≤ Am ℓ * (2 + 2 * Zθ) ^ em ℓ := by
        have := hAm ℓ
        positivity
      have h3 : 1 ≤ ρ i ^ (cθ * em ℓ) := one_le_pow₀ hρ1
      have h4 : 0 ≤ ρ i ^ cm ℓ := by positivity
      nlinarith [mul_nonneg (abs_nonneg (Cm ℓ)) h4, mul_nonneg this h4,
          mul_le_mul_of_nonneg_left h3 (abs_nonneg (Cm ℓ)),
        le_abs_self (Cm ℓ), mul_nonneg (abs_nonneg (Cm ℓ)) (mul_nonneg h4 (sub_nonneg.2 h3))]
    · rw [hKℓ, heℓ, pow_add]
      have hA' := hAm ℓ
      calc Am ℓ * (2 + 2 * ‖thetaStar U (N i) K‖) ^ em ℓ * t ≤
            Am ℓ * ((2 + 2 * Zθ) * ρ i ^ cθ) ^ em ℓ * t :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hnorm _) hA') ht
        _ = Am ℓ * (2 + 2 * Zθ) ^ em ℓ * ρ i ^ (cθ * em ℓ) * t := by
          rw [mul_pow, ← pow_mul]
          ring
        _ ≤ _ := by
          refine mul_le_mul_of_nonneg_right ?_ ht
          have h3 : 0 ≤ ρ i ^ cm ℓ := by positivity
          have h5 : 0 ≤ ρ i ^ (cθ * em ℓ) := by positivity
          have h6 : 0 ≤ Am ℓ * (2 + 2 * Zθ) ^ em ℓ := by positivity
          nlinarith [mul_nonneg (abs_nonneg (Cm ℓ)) (mul_nonneg h3 h5), mul_nonneg h6 h5,
            one_le_pow₀ (n := cm ℓ) hρ1, mul_le_mul_of_nonneg_left (one_le_pow₀ (n := cm ℓ) hρ1) (mul_nonneg h6 h5)]


/-- P485 Theorem 3 at one profile with the schedule's end left to the caller: constants from the chains and
`chk_rate`, then for each `s` a `Ks` such that, for a schedule `σs` started at `ν^(-3/8)` whose end `τ` is within the
inactivity radius, has `τ` times the step polynomial bound at most one and `(|Mf| + 1) ρ^cf τ` below the error
threshold `X`, the probability that the observable or the final scalars are off by `X` is at most `Ks / ν^s`. -/
theorem fb_bad {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K)
    (hg : PolyMaps U ∨ ∃ s, ∀ i, size U K (N i) / r i ≤ s) (hI : InactiveRadius U K N r) (hb : JetBoxes U K N r)
    (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) (hbr : ∀ j < K, Branched U N (fun i => size U K (N i) / r i) j)
    {S₀ : Set (Row L)} (hS₀ : ∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) (a : C) (A : ℝ) (q e : ℕ) :
    ∃ (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (Mf : ℝ) (cf c₀ : ℕ) (C₀ Zp : ℝ) (Ep : ℕ),
      (∀ i, 1 ≤ size U K (N i) / r i) ∧ Ctl (fun i => size U K (N i) / r i) (fun i => ‖thetaStar U (N i) K‖) ∧
      0 < c₀ ∧ 1 ≤ C₀ ∧ 0 ≤ Zp ∧ 32 * Ep ≤ c₀ ∧ Zp ^ 32 ≤ C₀ ∧
      ∀ s : ℕ, ∃ Ks : ℝ, ∀ (ω : Fin L → ℝ → ℝ) (F : ι → Observable K L),
        (∀ i, PolyJetBy A q e S₀ fun u θ => F i (u, θ)) → ∀ (i : ι) (X : ℝ)
        (σs : Sched U ((minDim (N i).val : ℝ) ^ (-(3 / 8) : ℝ)) (size U K (N i) / r i) Cm cm ω),
        2 ≤ (minDim (N i).val : ℝ) → (size U K (N i) / r i) ^ c₀ ≤ √(minDim (N i).val : ℝ) / C₀ →
        MapModulus U (N i) (r i) ω → (minDim (N i).val : ℝ) ^ (-(3 / 8) : ℝ) ≤ σs.τ L →
        σs.τ L * (Zp * (size U K (N i) / r i) ^ Ep) ≤ 1 → σs.τ L ≤ r i →
        (|Mf| + 1) * (size U K (N i) / r i) ^ cf * σs.τ L < X →
        matsLaw M (Width (N i)) {W | X ≤ |U.skeleton.average .input (N i) a (F i) W -
            U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
          X ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
          ENNReal.ofReal (Ks / (minDim (N i).val : ℝ) ^ s) := by
  choose! tt htt using fun j : ℕ => Link.exists U j
  have hr := hI.pos
  obtain ⟨Γ, hJ⟩ := fbFit_jets N hb h.toReusable a (fun j _ => htt j)
  set D := fbFit U N r K a tt Γ with hD
  have hρ1 : ∀ i, 1 ≤ D.ρ i := fun i =>
    one_le_size.trans (le_div_self (zero_le_one.trans one_le_size) (hr i).1 (hr i).2)
  have hρ : ∀ i, size U K (N i) ≤ D.ρ i := fun i =>
    le_div_self (zero_le_one.trans one_le_size) (hr i).1 (hr i).2
  have H : Population U N D.ρ K := dyck_population h hb.jetted hg hbr le_rfl hρ
  obtain ⟨hκ, hκ', hκκ', -⟩ := fbFit_distinct (U := U) (K := K) N r a tt Γ
  have hF : D.Fitted K := ⟨h, hg, hJ, fun j _ => htt j, fun _ => one_pos, hκ, hκ', hκκ'⟩
  obtain ⟨B, c, σ, Cm, cm, Mf, cf, hB, hch⟩ := D.exists_fb_chains (R := ⊤) hF hρ1 hρ H hbr hS₀ A q e
  obtain ⟨c₀, C₀, Zp, Ep, hc₀, hC₀, hZp, hEp, hZpC, hstep, Hs⟩ :=
    chk_rate (R := ⊤) (E := D.withB B c) (hF.withB c hB) hρ1 hρ H hI σ
  refine ⟨Cm, cm, Mf, cf, c₀, C₀, Zp, Ep, hρ1, D.ctl_thetaStar H le_rfl, hc₀, hC₀, hZp, hEp, hZpC, fun s => ?_⟩
  obtain ⟨Ks, hK⟩ := Hs s
  refine ⟨Ks, fun ω F hFJ i X σs hν hsz hmapi hTlow hcapτ hεr hX => ?_⟩
  have hν0 : 0 < (minDim (N i).val : ℝ) := by linarith
  have hρi : 1 ≤ D.ρ i := hρ1 i
  have hT0 : 0 ≤ σs.τ L := (Real.rpow_nonneg hν0.le _).trans hTlow
  have hFi := polyJetBy_observe (U := U) (hFJ i) a
  obtain ⟨ch, hσ, hw⟩ := hch hFi (fun θ => reads_observe a (F i) θ)
  have hcapP (k : ℕ) (hk : k < K) : σs.τ L * stepPoly (D.withB B c) ch.bounds ⟨k, hk⟩ i ≤ 1 :=
    (mul_le_mul_of_nonneg_left (hstep ch hσ i k hk) hT0).trans hcapτ
  let reg : Region U K ⊤ := ⟨N i, fun _ _ _ _ => le_top⟩
  obtain ⟨thr, ε', Ens, S, hprob⟩ := hK ch hσ i reg rfl hν hsz (σs.τ L) Cm cm ω σs hTlow hcapP hεr hεr le_rfl
    (hw i).1 hmapi
  have hmeas : Measurable (F i) := (hFJ i).1
  rw [on_matrices h a reg (F i) hmeas]
  refine le_trans (measure_mono (t := (ChkSet (i := reg) ch i thr (EnergyOk Ens) K)ᶜ) ?_) hprob
  intro e he hc
  obtain ⟨hb1, hb2⟩ := fb_good_error (hF.withB c hB) S σs le_rfl hεr (hw i).1 hmapi htime
    (fun u θ => observe U a (F i) θ u) (hw i).2 hc
  have hM : Mf * D.ρ i ^ cf * σs.τ L ≤ (|Mf| + 1) * D.ρ i ^ cf * σs.τ L :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith [le_abs_self Mf]) (by positivity)) hT0
  have hTX : σs.τ L ≤ (|Mf| + 1) * D.ρ i ^ cf * σs.τ L := by
    have : 1 ≤ (|Mf| + 1) * D.ρ i ^ cf :=
      one_le_mul_of_one_le_of_one_le (by linarith [abs_nonneg Mf]) (one_le_pow₀ hρi)
    nlinarith
  rcases he with he | he
  · exact absurd (he.trans (hb1.trans hM)) (not_le.2 hX)
  · have : ‖thetaHat (⟨reg, e⟩ : Sample U K ⊤ K) - thetaStar U (N i) K‖ ≤ σs.τ L :=
      (pi_norm_le_iff_of_nonneg hT0).2 fun ℓ => hb2 ℓ
    exact absurd (he.trans (this.trans hTX)) (not_le.2 hX)

/-- P485 Theorem 3′: on a family of profiles whose gates are all dead or all live, every observable with the
polynomial θ-jet envelope `(A, q, e)` and every scalar is within `ν^(-κ) (size/r)^cc` of its limit except on probability
`K' / ν^s`, for `ν ≥ 2` and `(size/r)^c₀ ≤ √ν / C₀`; the constants depend on the program, the class and the envelope,
`K'` also on `s`, and none on `κ` or the observables. -/
theorem fb_rate_core {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K) (hp : PolyMaps U)
    (hI : InactiveRadius U K N r) (hb : JetBoxes U K N r) {S₀ : Set (Row L)}
    (hS₀ : ∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (hbr : ∀ j < K, Branched U N (fun i => size U K (N i) / r i) j) (a : C) (A : ℝ) (q e : ℕ) :
    ∃ (cc c₀ : ℕ) (C₀ : ℝ), 0 < C₀ ∧ ∀ s : ℕ, ∃ K' : ℝ, ∀ κ : ℝ, 0 < κ → κ < 1 / 8 →
      ∀ F : ι → Observable K L, (∀ i, PolyJetBy A q e S₀ fun u θ => F i (u, θ)) → ∀ i : ι,
      2 ≤ (minDim (N i).val : ℝ) → (size U K (N i) / r i) ^ c₀ ≤ √(minDim (N i).val : ℝ) / C₀ →
      matsLaw M (Width (N i)) {W | (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
          |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
        (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
          ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
        ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  have hr := hI.pos
  obtain ⟨Cm, cm, Mf, cf, c₀', C₀', Zp, Ep, hρ1, hctl, hc₀', hC₀', hZp, hEp, hZpC, hbad⟩ :=
    fb_bad h (Or.inl hp) hI hb htime hbr hS₀ a A q e
  obtain ⟨Q, E, ω, hQ, hmap, hτ⟩ := exists_sched_consts hp htime hρ1 hctl Cm cm
  set Z : ℝ := (|Mf| + 1) * Q with hZ
  have hZ1 : 1 ≤ Z := one_le_mul_of_one_le_of_one_le (by linarith [abs_nonneg Mf]) hQ
  refine ⟨cf + E, c₀' + 32 * (E + 1), max (max 1 C₀') (Z ^ 32), lt_max_of_lt_left (lt_max_of_lt_left one_pos),
    fun s => ?_⟩
  obtain ⟨Ks, hK⟩ := hbad s
  refine ⟨Ks, fun κ hκ0 hκ1 F hFJ i hν hsz => ?_⟩
  set C₀ : ℝ := max (max 1 C₀') (Z ^ 32) with hC₀
  set c₀ : ℕ := c₀' + 32 * (E + 1) with hc₀
  set ν : ℝ := (minDim (N i).val : ℝ) with hνd
  set ρ : ℝ := size U K (N i) / r i with hρd
  have hρi : 1 ≤ ρ := hρ1 i
  have hρ0 : 0 < ρ := by linarith
  have hC : 1 ≤ C₀ := (le_max_left _ _).trans (le_max_left _ _)
  have hC' : C₀' ≤ C₀ := (le_max_right _ _).trans (le_max_left _ _)
  have hc0 : 0 < c₀ := by omega
  have hν1 : 1 < ν := by linarith
  have hν0 : 0 < ν := by linarith
  have hsz' : ρ ^ c₀' ≤ √ν / C₀' :=
    ((pow_le_pow_right₀ hρi (by omega : c₀' ≤ c₀)).trans hsz).trans
      (div_le_div_of_nonneg_left (Real.sqrt_nonneg _) (by linarith) hC')
  have hZ0 : 0 ≤ Z := by linarith
  have hZC : Z ^ 32 ≤ C₀ := le_max_right _ _
  have hgen (e' : ℕ) (he' : 32 * e' ≤ c₀) : Q * ρ ^ e' * ν ^ (-(3 / 8) : ℝ) ≤ ν ^ (-(5 / 16) : ℝ) := by
    have h1 := poly_le hc0 hρi hC hsz hZ0 hZC he'
    have h2 : Q * ρ ^ e' ≤ Z * ρ ^ e' := mul_le_mul_of_nonneg_right
      (by nlinarith [abs_nonneg Mf]) (by positivity)
    calc _ ≤ ν ^ (1 / 16 : ℝ) * ν ^ (-(3 / 8) : ℝ) :=
          mul_le_mul_of_nonneg_right (h2.trans h1) (Real.rpow_nonneg hν0.le _)
      _ = _ := by
        rw [← Real.rpow_add hν0]
        norm_num
  have hε₀ : 0 ≤ ν ^ (-(3 / 8) : ℝ) := Real.rpow_nonneg hν0.le _
  set σs : Sched U (ν ^ (-(3 / 8) : ℝ)) ρ Cm cm (ω i) := Sched.ofData U _ ρ Cm cm (ω i) with hσs
  have hTup : σs.τ L ≤ Q * ρ ^ E * ν ^ (-(3 / 8) : ℝ) := hτ i _ hε₀ σs
  have hTlow : ν ^ (-(3 / 8) : ℝ) ≤ σs.τ L := by
    have := σs.mono (Nat.zero_le L) le_rfl
    rwa [σs.τ0] at this
  have hT0 : 0 ≤ σs.τ L := hε₀.trans hTlow
  have hn1 : ν ^ (-(5 / 16) : ℝ) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hν1.le (by norm_num)
  have hT2 : σs.τ L * ρ ≤ 1 := by
    calc σs.τ L * ρ ≤ Q * ρ ^ E * ν ^ (-(3 / 8) : ℝ) * ρ := mul_le_mul_of_nonneg_right hTup hρ0.le
      _ = Q * ρ ^ (E + 1) * ν ^ (-(3 / 8) : ℝ) := by ring
      _ ≤ _ := (hgen (E + 1) (by omega)).trans hn1
  have hεr : σs.τ L ≤ r i := by
    have hrρ : r i * ρ = size U K (N i) := by
      rw [hρd]
      exact mul_div_cancel₀ _ (hr i).1.ne'
    have : σs.τ L * ρ ≤ r i * ρ := by
      rw [hrρ]
      exact hT2.trans one_le_size
    exact le_of_mul_le_mul_right this hρ0
  have hεc2 : σs.τ L ≤ ν ^ (-(1 / 16) : ℝ) :=
    (hTup.trans (hgen E (by omega))).trans (Real.rpow_le_rpow_of_exponent_le hν1.le (by norm_num))
  have hcapτ : σs.τ L * (Zp * ρ ^ Ep) ≤ 1 :=
    calc _ ≤ ν ^ (-(1 / 16) : ℝ) * ν ^ (1 / 16 : ℝ) :=
          mul_le_mul hεc2 (poly_le hc₀' hρi hC₀' hsz' hZp hZpC hEp) (mul_nonneg hZp (pow_nonneg hρ0.le _))
            (Real.rpow_nonneg hν0.le _)
      _ = 1 := by
        rw [← Real.rpow_add hν0]
        simp
  have hmapi : MapModulus U (N i) (r i) (ω i) := fun ℓ Φ hΦ t ht0 htr y hy =>
    hmap i ℓ Φ hΦ t ht0 (htr.trans (hr i).2) y hy
  have hX : (|Mf| + 1) * ρ ^ cf * σs.τ L < ν ^ (-κ) * ρ ^ (cf + E) := by
    calc (|Mf| + 1) * ρ ^ cf * σs.τ L ≤ (|Mf| + 1) * ρ ^ cf * (Q * ρ ^ E * ν ^ (-(3 / 8) : ℝ)) :=
          mul_le_mul_of_nonneg_left hTup (by positivity)
      _ = ρ ^ (cf + E) * ((|Mf| + 1) * Q * ν ^ (-(3 / 8) : ℝ)) := by ring
      _ ≤ ρ ^ (cf + E) * ν ^ (-(5 / 16) : ℝ) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          have h1 := poly_le hc0 hρi hC hsz hZ0 hZC (e := 0) (by omega)
          rw [pow_zero, mul_one] at h1
          calc _ ≤ ν ^ (1 / 16 : ℝ) * ν ^ (-(3 / 8) : ℝ) := mul_le_mul_of_nonneg_right h1 hε₀
            _ = _ := by
              rw [← Real.rpow_add hν0]
              norm_num
      _ < ρ ^ (cf + E) * ν ^ (-κ) :=
          mul_lt_mul_of_pos_left (Real.rpow_lt_rpow_of_exponent_lt hν1 (by linarith)) (by positivity)
      _ = _ := by ring
  exact hK (ω i) F hFJ i _ σs hν hsz' hmapi hTlow hcapτ hεr hX

end TensorEngine.DyckTracking
