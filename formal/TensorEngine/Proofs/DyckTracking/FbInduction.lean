import TensorEngine.Proofs.DyckTracking.Good
import TensorEngine.Proofs.DyckTracking.Sched

/-! P485 §7 (Theorem 7.1): the forward induction on the quantitative record. At forward tolerances `σ.ev k` the record
of every prefix, the scalar errors of program order and the leverage bound hold on the good event; a moment scalar is
read through the fitted slot chain of its function (`theta_test_close`), a map through its modulus. -/

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C} {E : FitData U N p} {ix : ι}

section Step

variable {ch : Chains E K R} {i : Region U K R} {ε₀ εc : ℝ} {thr ε' : ℕ → TestIdx L → ℕ → ℝ}
  {En : ∀ k, Sample U K R k → Prop}

/-- The error of a function of the scalars below `m` at a good sample at tolerance `t` is `t` times a polynomial,
through the fitted slot chain `sl` of step `k`: the cube parameter is placed at the sample's scalars by `exists_param`,
which only needs the scalars below `m` within `t`. -/
theorem slot_error (hF : E.Fitted K) (S : ChkSetup ch i ix ε₀ εc thr ε' En) {t : ℝ} (h0 : ε₀ ≤ t) (hc : t ≤ εc)
    (hrθ : εc ≤ E.rθ ix) (hkK : k ≤ K) {e : StageSeed i k} (hch : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k))
    (hr : Record E.B E.c t (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k))
    (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R k)) {m : ℕ}
    (hmk : ∀ ℓ : Fin L, ℓ.val < m → U.skeleton.time ℓ ≤ k) (hm : ∀ ℓ, U.skeleton.time ℓ < k → ℓ.val < m)
    (hθ : ∀ ℓ : Fin L, ℓ.val < m → θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ t) {g : Row k → Row L → ℝ}
    (hg : ∀ u θ θ', (∀ ℓ : Fin L, ℓ.val < m → θ ℓ = θ' ℓ) → g u θ = g u θ') {sl : Fin (L + 1)} {a : C}
    (ha : testClass U E.cls k (sl.natAdd 4) = a) {F : Row k → Jet p}
    (hFg : ∀ u z, F u (base p) z = g u (E.thz k ix z)) {Cb : ℝ} (hCb : 0 ≤ Cb)
    (hG : SlotTest K R E ix a k ((ch.pkg k (Nat.lt_succ_of_le hkK)).G (sl.natAdd 4) ix) F Cb) :
    |emp (⟨i, e⟩ : Sample U K R k) a (fun u => g u (thetaHat (⟨i, e⟩ : Sample U K R k))) -
        pop i (fun u => g u (thetaStar U i.val k))| ≤
      t * (1 + p * Cb * (E.ρ ix + ∑ j ∈ range k, E.coef ix j * E.ρ ix)) := by
  subst ha
  have hρ1 := S.rho.1
  have hρ0 : 0 < E.ρ ix := zero_lt_one.trans_le hρ1
  have hε0 : 0 ≤ t := S.eps_nonneg.trans h0
  have S' := S.at (fun j => (hF.pos j).le) h0 hc
  obtain ⟨hr0, hr1⟩ := hF.jets.boxes.pos ix
  have htr : t ≤ E.rθ ix := hc.trans hrθ
  have hinv := hF.jets.inv_rad ix
  set Dθ : ℝ := E.ρ ix + ∑ j ∈ range k, E.coef ix j * E.ρ ix with hDθ
  have hsum : 0 ≤ ∑ j ∈ range k, E.coef ix j * E.ρ ix :=
    sum_nonneg fun j _ => mul_nonneg (E.coef_nonneg hF.pos hρ0.le j) hρ0.le
  have hDρ : E.ρ ix ≤ Dθ := le_add_of_nonneg_right hsum
  set d : ℝ := min (1 / 2) (t * Dθ) with hd
  have hd1 : t / 2 ≤ d := le_min (by linarith) (by nlinarith)
  have hdh : d ≤ 1 / 2 := min_le_left _ _
  have hdD : d ≤ t * Dθ := min_le_right _ _
  have hd0 : 0 ≤ d := le_min (by norm_num) (by positivity)
  have he : t ≤ 2 * E.rθ ix * d := by
    rw [hd, mul_min_of_nonneg _ _ (by positivity)]
    exact le_min (by linarith) (by nlinarith)
  have hcj : ∀ j < k, E.coef ix j * t * E.ρ ix ≤ d := fun j hj => by
    have hjK : j < K := hj.trans_le hkK
    have hcoef := E.coef_nonneg hF.pos hρ0.le j
    refine le_min ?_ ?_
    · calc E.coef ix j * t * E.ρ ix ≤ E.coef ix j * εc * E.ρ ix := by gcongr
        _ ≤ 1 / (2 * E.ρ ix) * E.ρ ix := by
          gcongr
          exact (S.lev j hjK).1
        _ = 1 / 2 := by field_simp
    · calc E.coef ix j * t * E.ρ ix = t * (E.coef ix j * E.ρ ix) := by ring
        _ ≤ t * Dθ := by
          gcongr
          exact (single_le_sum (f := fun j => E.coef ix j * E.ρ ix) (fun j _ => mul_nonneg
            (E.coef_nonneg hF.pos hρ0.le j) hρ0.le) (mem_range.2 hj)).trans (le_add_of_nonneg_left hρ0.le)
  obtain ⟨z, hin, hzd, hzt, hmat⟩ := E.exists_param hF ix hρ1 (S.site ▸ S.rho.2) hε0 hd1 hdh he
    (⟨i, e⟩ : Sample U K R k) S.site hkK hcj hr (Chk.deadFit _ hch) (fun ℓ => ℓ.val < m) hm
    (fun ℓ hℓ _ => hθ ℓ hℓ)
  have hlg := localGood_of_chk S' (Nat.lt_succ_of_le hkK) (sl.natAdd 4) k le_rfl e hch hr
    (fun ℓ hℓ => hθ ℓ (hm ℓ hℓ)) hl
  have hT := hG ⟨i, e⟩ S.site _ _ z d hin hzd hmat hlg fun j => S.nonneg k _ j
  have hne : sl.natAdd 4 ≠ tagged L := fun h' => by
    have := congrArg Fin.val h'
    simp [tagged] at this
    omega
  have hsum' := (S'.sums k hkK).1 _ hne
  obtain ⟨e1, e2⟩ := E.test_eq (Q := fun ℓ => ℓ.val < m) hr0 hFg hg (⟨i, e⟩ : Sample U K R k) S.site hzt hmk
  have e1' := congrArg (emp (⟨i, e⟩ : Sample U K R k) (testClass U E.cls k (sl.natAdd 4))) e1
  have e2' := congrArg (pop i) e2
  rw [e1', e2'] at hT
  refine hT.trans ?_
  have hp : (0 : ℝ) ≤ p := Nat.cast_nonneg p
  calc _ ≤ t + p * Cb * (t * Dθ) := add_le_add hsum' (by gcongr)
    _ = _ := by ring

/-- The fitted slot of every moment scalar of the profile `ix`: a parametrised test of its function read through the
chain of its slot at its own step (`theta_test_close`), with polynomial coefficient `Cm * ρ ^ cm` dominating
`1 + p * Cb * (ρ + Σ_{j<k} coef_j ρ)`. -/
def MomentSlot (K : ℕ) (R : WithTop ℝ) (E : FitData U N p) (ch : Chains E K R) (ix : ι) (Cm : Fin L → ℝ)
    (cm : Fin L → ℕ) : Prop :=
  ∀ (ℓ : Fin L) (hℓ : U.skeleton.time ℓ ≤ K) ψ, U.skeleton.scalar ℓ = .moment ψ →
    ∃ (F : Row (U.skeleton.time ℓ) → Jet p) (Cb : ℝ), 0 ≤ Cb ∧
      1 + p * Cb * (E.ρ ix + ∑ j ∈ range (U.skeleton.time ℓ), E.coef ix j * E.ρ ix) ≤ Cm ℓ * E.ρ ix ^ cm ℓ ∧
      (∀ u z, F u (base p) z = ψ (GenX.restrRow le_rfl (U.skeleton.mask (U.skeleton.momentClass ℓ) u),
        prior ℓ (E.thz (U.skeleton.time ℓ) ix z))) ∧
      SlotTest K R E ix (U.skeleton.momentClass ℓ) (U.skeleton.time ℓ)
        ((ch.pkg _ (Nat.lt_succ_of_le hℓ)).G ((ℓ.castSucc).natAdd 4) ix) F Cb

/-- The fitted slot of the observable `f` at the profile `ix`: a parametrised test of `f` at the last step's scalars,
read through the chain of the last slot, with polynomial coefficient `Mf * ρ ^ cf`. -/
def ObservableSlot (K : ℕ) (R : WithTop ℝ) (E : FitData U N p) (ch : Chains E K R) (ix : ι) (f : Row K → Row L → ℝ)
    (Mf : ℝ) (cf : ℕ) : Prop :=
  ∃ (F : Row K → Jet p) (Cb : ℝ), 0 ≤ Cb ∧
    1 + p * Cb * (E.ρ ix + ∑ j ∈ range K, E.coef ix j * E.ρ ix) ≤ Mf * E.ρ ix ^ cf ∧
    (∀ u z, F u (base p) z = f u (E.thz K ix z)) ∧
    SlotTest K R E ix E.cls K ((ch.pkg K (Nat.lt_succ_self K)).G ((Fin.last L).natAdd 4) ix) F Cb

/-- A modulus `ω` of the scalar maps, valid on `[0, r]` around their population inputs at the profile `n`. -/
def MapModulus (U : Usage C M L) (n : PosProfile C) (r : ℝ) (ω : Fin L → ℝ → ℝ) : Prop :=
  ∀ (ℓ : Fin L) Φ, U.skeleton.scalar ℓ = .map Φ → ∀ t, 0 ≤ t → t ≤ r → ∀ y : Row ℓ.val,
    (∀ l, |y l - prior ℓ (thetaStar U n (U.skeleton.time ℓ)) l| ≤ t) →
      |Φ y - Φ (prior ℓ (thetaStar U n (U.skeleton.time ℓ)))| ≤ ω ℓ t

variable {Cm : Fin L → ℝ} {cm : Fin L → ℕ} {ω : Fin L → ℝ → ℝ}

/-- One scalar in program order, at its own step: with the earlier scalars within `τ ℓ` and the record at `τ ℓ`, its
error is at most `τ (ℓ + 1)`. A moment is read through the fitted slot chain, a map through its modulus. -/
theorem theta_step (hF : E.Fitted K) (S : ChkSetup ch i ix ε₀ εc thr ε' En) (σ : Sched U ε₀ (E.ρ ix) Cm cm ω)
    (hcap : σ.τ L ≤ εc) (hrθ : εc ≤ E.rθ ix) (hmom : MomentSlot K R E ch ix Cm cm)
    (hmap : MapModulus U (N ix) (E.rθ ix) ω) {ℓ : Fin L} (hkK : U.skeleton.time ℓ ≤ K)
    {e : StageSeed i (U.skeleton.time ℓ)} (hch : Chk ch ix thr En (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)))
    (hr : Record E.B E.c (σ.τ ℓ) (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)))
    (hθ : ∀ ℓ' : Fin L, ℓ'.val < ℓ.val → θerr (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)) ℓ' ≤ σ.τ (ℓ'.val + 1))
    (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ))) :
    θerr (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)) ℓ ≤ σ.τ (ℓ.val + 1) := by
  have hε0 : 0 ≤ ε₀ := S.eps_nonneg
  have hnn : 0 ≤ σ.τ ℓ := σ.tol_nonneg hε0 ℓ.2.le
  have h0 : ε₀ ≤ σ.τ ℓ := by
    have := σ.mono (Nat.zero_le ℓ.val) ℓ.2.le
    rwa [σ.τ0] at this
  have hθt : ∀ ℓ' : Fin L, ℓ'.val < ℓ.val → θerr (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)) ℓ' ≤ σ.τ ℓ :=
    fun ℓ' h' => (hθ ℓ' h').trans (σ.mono h' ℓ.2.le)
  cases hs : U.skeleton.scalar ℓ with
  | moment ψ =>
    obtain ⟨F, Cb, hCb, hcoef, hFg, hG⟩ := hmom ℓ hkK ψ hs
    have hb := slot_error hF S h0 (σ.tol_le_cap hcap ℓ.2.le) hrθ hkK hch hr hl (m := ℓ.val)
      (fun ℓ' h' => U.skeleton.ordered (Fin.le_def.2 h'.le))
      (fun ℓ' h' => by
        by_contra hn
        exact absurd (U.skeleton.ordered (Fin.le_def.2 (not_lt.1 hn))) (not_le.2 h'))
      hθt (g := fun u θ => ψ (GenX.restrRow le_rfl (U.skeleton.mask (U.skeleton.momentClass ℓ) u), prior ℓ θ))
      (fun u θ θ' hθθ => by
        have : prior ℓ θ = prior ℓ θ' := funext fun l => hθθ _ l.2
        simp only [this])
      (sl := ℓ.castSucc) (by simp [slotClass]) hFg hCb hG
    have e1 := thetaHat_moment (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)) hs le_rfl
    have e2 := thetaStar_moment i hs rfl
    rw [θerr, e1, show (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)).i.val = i.val from rfl, e2]
    refine hb.trans ?_
    rw [σ.mom ℓ ψ hs]
    refine le_max_of_le_right ?_
    calc _ ≤ σ.τ ℓ * (Cm ℓ * E.ρ ix ^ cm ℓ) := mul_le_mul_of_nonneg_left hcoef hnn
      _ = _ := by ring
  | map Φ =>
    have e1 := thetaHat_map (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)) hs le_rfl
    have e2 := thetaStar_map i.val hs rfl (U := U) (k := U.skeleton.time ℓ)
    rw [θerr, e1, show (⟨i, e⟩ : Sample U K R (U.skeleton.time ℓ)).i.val = i.val from rfl, e2]
    have hm := hmap ℓ Φ hs (σ.τ ℓ) hnn ((σ.tol_le_cap hcap ℓ.2.le).trans hrθ) (prior ℓ (thetaHat (⟨i, e⟩ : Sample U K R
      (U.skeleton.time ℓ)))) fun l => by
        have := hθt (Fin.castLT l (l.2.trans ℓ.2)) l.2
        rw [θerr, S.site] at this
        exact this
    rw [S.site]
    refine hm.trans ?_
    rw [σ.map ℓ Φ hs]
    exact le_max_right _ _

/-- Program order over the scalars of one step: with the record at `τ n`, the scalars below `n` within their `τ` and
every scalar from `n` on executed at step `k` or later, all scalars executed by step `k` are within their `τ`. -/
theorem scalar_errors (hF : E.Fitted K) (S : ChkSetup ch i ix ε₀ εc thr ε' En) (σ : Sched U ε₀ (E.ρ ix) Cm cm ω)
    (hcap : σ.τ L ≤ εc) (hrθ : εc ≤ E.rθ ix) (hmom : MomentSlot K R E ch ix Cm cm)
    (hmap : MapModulus U (N ix) (E.rθ ix) ω) (hkK : k ≤ K) {e : StageSeed i k}
    (hch : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k))
    {n : ℕ} (hr : Record E.B E.c (σ.τ n) (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k))
    (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R k))
    (hold : ∀ ℓ : Fin L, ℓ.val < n → θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ σ.τ (ℓ.val + 1))
    (hnew : ∀ ℓ : Fin L, n ≤ ℓ.val → k ≤ U.skeleton.time ℓ) :
    ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ k → θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ σ.τ (ℓ.val + 1) := by
  suffices H : ∀ v (ℓ : Fin L), ℓ.val = v → U.skeleton.time ℓ ≤ k →
      θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ σ.τ (ℓ.val + 1) from fun ℓ => H _ ℓ rfl
  intro v
  induction v using Nat.strong_induction_on with
  | _ v ih =>
    intro ℓ hv hℓk
    by_cases hlt : ℓ.val < n
    · exact hold ℓ hlt
    · have hnℓ : n ≤ ℓ.val := not_lt.1 hlt
      have hkℓ : U.skeleton.time ℓ = k := le_antisymm hℓk (hnew ℓ hnℓ)
      subst hkℓ
      exact theta_step hF S σ hcap hrθ hmom hmap hkK hch (hr.mono (fun j => (hF.pos j).le) (zero_le_one.trans S.rho.1)
        (σ.mono hnℓ ℓ.2.le) _) (fun ℓ' hℓ' => ih ℓ'.val (hv ▸ hℓ') ℓ' rfl
        (U.skeleton.ordered (Fin.le_def.2 hℓ'.le))) hl

/-- Lemma 12.1 at forward tolerances: on the good event, the record of every prefix at the tolerance `σ.ev k`, the
errors of the scalars executed by step `k` (each within its `τ`) and the leverage bound at every prefix step. -/
theorem fb_record (hF : E.Fitted K) (S : ChkSetup ch i ix ε₀ εc thr ε' En) (σ : Sched U ε₀ (E.ρ ix) Cm cm ω)
    (hcap : σ.τ L ≤ εc) (hrθ : εc ≤ E.rθ ix) (hmom : MomentSlot K R E ch ix Cm cm)
    (hmap : MapModulus U (N ix) (E.rθ ix) ω) :
    ∀ k, k ≤ K → ∀ e : StageSeed i k, Chk ch ix thr En (⟨i, e⟩ : Sample U K R k) →
      Record E.B E.c (σ.ev k) (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k) ∧
      (∀ ℓ : Fin L, U.skeleton.time ℓ ≤ k → θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ σ.τ (ℓ.val + 1)) ∧
      LevOk E.tt (⟨i, e⟩ : Sample U K R k)
  | 0, hk, e, hc =>
    ⟨trivial, scalar_errors hF S σ hcap hrθ hmom hmap hk hc (n := 0) trivial trivial
      (fun ℓ hℓ => absurd hℓ (Nat.not_lt_zero _)) (fun ℓ _ => Nat.zero_le _), trivial⟩
  | k+1, hk, e, hc => by
    obtain ⟨hr, hθ, hl⟩ := fb_record hF S σ hcap hrθ hmom hmap k (Nat.le_of_succ_le hk) (initCol e) hc.1
    have S' := S.at (fun j => (hF.pos j).le) (σ.le_ev k) (σ.ev_le_cap hcap k)
    obtain ⟨hstep, hlev⟩ := chk_step hF.adm hF.link S' hk hc.1 hc.2.1.2 hr
      (fun ℓ hℓ => (hθ ℓ hℓ).trans (σ.succ_le_ev hℓ)) hl
    have hrec : Record E.B E.c (σ.ev k) (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R (k+1)) := ⟨hstep, hr⟩
    have hlv : LevOk E.tt (⟨i, e⟩ : Sample U K R (k+1)) := ⟨hlev, hl⟩
    have hs := scalar_errors hF S σ hcap hrθ hmom hmap hk hc (n := cnt U k) hrec hlv (fun ℓ hℓ =>
      have hℓ' := (lt_cnt_iff k ℓ).1 hℓ
      (θerr_prev (⟨i, e⟩ : Sample U K R (k+1)) hℓ').trans_le (hθ ℓ hℓ')) fun ℓ hℓ => by
      by_contra hn
      exact absurd ((lt_cnt_iff k ℓ).2 (Nat.lt_succ_iff.1 (not_le.1 hn))) (not_lt.2 hℓ)
    exact ⟨hrec.mono (fun j => (hF.pos j).le) (zero_le_one.trans S.rho.1) (σ.ev_mono k.le_succ), hs, hlv⟩

/-- The final observable `f` of class `E.cls`, read at the last slot of step `K` through its fitted chain, is within
`Mf * ρ ^ cf * τ L` of its population value, and every scalar is within `τ L`. -/
theorem fb_good_error (hF : E.Fitted K) (S : ChkSetup ch i ix ε₀ εc thr ε' En) (σ : Sched U ε₀ (E.ρ ix) Cm cm ω)
    (hcap : σ.τ L ≤ εc) (hrθ : εc ≤ E.rθ ix) (hmom : MomentSlot K R E ch ix Cm cm)
    (hmap : MapModulus U (N ix) (E.rθ ix) ω) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) (f : Row K → Row L → ℝ)
    {Mf : ℝ} {cf : ℕ}
    (hf : ObservableSlot K R E ch ix f Mf cf)
    {e : StageSeed i K} (hch : Chk ch ix thr En (⟨i, e⟩ : Sample U K R K)) :
    |emp (⟨i, e⟩ : Sample U K R K) E.cls (fun u => f u (thetaHat (⟨i, e⟩ : Sample U K R K))) -
        pop i (fun u => f u (thetaStar U i.val K))| ≤ Mf * E.ρ ix ^ cf * σ.τ L ∧
      ∀ ℓ : Fin L, θerr (⟨i, e⟩ : Sample U K R K) ℓ ≤ σ.τ L := by
  obtain ⟨hr, hθ, hl⟩ := fb_record hF S σ hcap hrθ hmom hmap K le_rfl e hch
  have hev : σ.ev K = σ.τ L := by rw [Sched.ev, cnt_eq htime]
  rw [hev] at hr
  have hθL : ∀ ℓ : Fin L, θerr (⟨i, e⟩ : Sample U K R K) ℓ ≤ σ.τ L := fun ℓ =>
    (hθ ℓ (htime ℓ)).trans (σ.mono ℓ.2 le_rfl)
  refine ⟨?_, hθL⟩
  obtain ⟨F, Cb, hCb, hcoef, hFg, hG⟩ := hf
  have h0 : ε₀ ≤ σ.τ L := by
    have := σ.mono (Nat.zero_le L) le_rfl
    rwa [σ.τ0] at this
  have hb := slot_error hF S h0 hcap hrθ le_rfl hch hr hl (m := L) (fun ℓ _ => htime ℓ) (fun ℓ _ => ℓ.2)
    (fun ℓ _ => hθL ℓ) (g := f) (fun u θ θ' h' => congrArg (f u) (funext fun ℓ => h' ℓ ℓ.2))
    (sl := Fin.last L) (by rw [testClass_natAdd, slotClass_last]) hFg hCb hG
  refine hb.trans ?_
  have hnn : 0 ≤ σ.τ L := σ.tol_nonneg S.eps_nonneg le_rfl
  calc _ ≤ σ.τ L * (Mf * E.ρ ix ^ cf) := mul_le_mul_of_nonneg_left hcoef hnn
    _ = _ := by ring

end Step

end TensorEngine.DyckTracking
