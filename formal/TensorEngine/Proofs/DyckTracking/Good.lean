/- P483 §14, P484 §13: the good event of a sample and its probability. A record with leverage at most one half at
   every prefix step lies on the stopped event of the integrated energy moments. -/
import TensorEngine.Proofs.DyckTracking.Avoid
import TensorEngine.Proofs.DyckTracking.FitPackage
import TensorEngine.Proofs.DyckTracking.Leverage
import TensorEngine.Proofs.DyckTracking.Moment

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C}

/-- Every prefix step of a sample has leverage at most one half. -/
def LevOk (tt : ℕ → ℕ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ j, proj x.prev (tt k) j j ≤ 1/2) ∧ LevOk tt x.prev

/-- A record with leverage at most one half at every prefix step is on the stopped event of its constants. -/
lemma Record.mem_stopped {B : ℕ → ℝ} {c : ℕ → ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} :
    ∀ {k} (x : Sample U K R k), Record B c ε ρ tt x → LevOk tt x →
      x.e ∈ stopped x.i tt (fun j => B j * ρ ^ c j) (fun j => B j * ρ ^ c j) k
  | 0, _, _, _ => Set.mem_univ _
  | k+1, x, h, hl => ⟨Record.mem_stopped x.prev h.prev hl.2, hl.1, h.step.slope_ctl, h.step.scale_ctl⟩

/-- An empirical Gram value of zero gives zero leverage. -/
lemma proj_zero_of_zero {y : Sample U K R k} {t : ℕ} (hz : empiricalD y t = 0) (j) : proj y t j j = 0 := by
  rw [proj_D, hz, mul_zero, div_zero]

/-- The record of a step bounds the leverage by `2 ρ √(B ρ^c) / √width`: a dead feature has empirical Gram zero, a
live one has the Gram floor `1/(2ρ)`. -/
lemma StepRecord.proj_le (h : Admissible U K) {t : ℕ} (hk : k < K) (ht : Link U k t) {B ε ρ : ℝ} {c : ℕ}
    {y : Sample U K R k} (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y)
    (hdead : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ)) (j) :
    proj y t j j ≤ 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) := by
  have hρ0 : 0 < ρ := zero_lt_one.trans_le hρ
  have hw := width_pos y.i (U.skeleton.outputClass k)
  have hR : 0 ≤ 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) := by positivity
  rcases ht with ⟨he, -⟩ | hopp
  · rw [proj_zero_of_zero (by simp [empiricalD, emp, feature_first he, winAvg]) j]
    exact hR
  have htk := hopp.1
  rcases (h.pivot_nonneg (htk.trans hk) y.i.val).lt_or_eq with hP | hP
  · have hl : 1 / ρ ≤ pop y.i fun u => feature U k t (thetaStar U y.i.val k) u ^ 2 := by
      rw [opp_gram hopp h hk y.i, div_le_iff₀ hρ0, mul_comm]
      exact (one_le_size_mul_pivot (htk.trans hk) hP).trans (mul_le_mul_of_nonneg_right hsz hP.le)
    have hD : 1 / (2 * ρ) ≤ empiricalD y t := by
      have := (abs_le.mp hr.gram).1
      have e : 1 / (2 * ρ) = 1 / ρ - 1 / (2 * ρ) := by field_simp; ring
      linarith
    refine (proj_diag_le (by positivity) hD hr.fourth j).trans_eq ?_
    have : 0 < √(width y.i (U.skeleton.outputClass k)) := sqrt_pos.mpr hw
    field_simp
  · rw [proj_zero_of_zero (hdead hopp hP.symm) j]
    exact hR

variable {p : ℕ}

/-- The chains of every step up to the end `K`, the four tests of each step below `K` with the claim they prove for the
step record. -/
structure Chains (E : FitData U N p) (K : ℕ) (R : WithTop ℝ) where
  pkg : ∀ k, k < K + 1 → FitData.ChainPkg U p E.ρ E.cls k
  claims : ∀ k (hk : k < K), (pkg k (Nat.lt_succ_of_lt hk)).Claims E K R (E.B k) (E.c k)

/-- The controlled constants of the chains of every step. -/
abbrev Chains.bounds {E : FitData U N p} (ch : Chains E K R) : Fin (K + 1) → FitData.PkgBounds L :=
  fun m => (ch.pkg m m.2).toPkgBounds

/-- Constants of the first `K` steps and the constants of their chains, which depend on the slot chains only through
their constants, which read only the slope-cube constants of the earlier steps: for slot chains of the given
constants, chains with the given slot chains at every step. -/
lemma exists_chains (D : FitData U N p) (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j))
    (h1 : ∀ m, 1 ≤ D.ρ m) (hρ : ∀ m, size U K (N m) ≤ D.ρ m) (H : Population U N D.ρ K)
    (hbr : ∀ j < K, Branched U N D.ρ j) (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K,
        D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j')
    (b : (ℕ → ℝ) → (ℕ → ℕ) → ℕ → Fin (L + 1) → FitData.SlotBounds)
    (hb : ∀ B B' c c' k, (∀ j < k, B' j = B j ∧ c' j = c j) → b B' c' k = b B c k) :
    ∃ (B : ℕ → ℝ) (c : ℕ → ℕ), (∀ j, 0 < B j) ∧ ∃ σ : Fin (K + 1) → FitData.PkgBounds L,
      ∀ S : ∀ k, FitData.Slots U p D.ρ D.cls k, (∀ k x, (S k x).toSlotBounds = b B c k x) →
        ∃ ch : Chains (D.withB B c) K R, ch.bounds = σ ∧ ∀ k hk x, (ch.pkg k hk).G (x.natAdd 4) = (S k x).G := by
  obtain ⟨B, c, Q, hB, hS⟩ := D.exists_consts (R := R) hJ h htt h1 hρ H hbr hκ hκ' hκκ' b hb K le_rfl
  refine ⟨B, c, hB, fun m => if m.1 < K then Q m else FitData.PkgBounds.ofSlots (b B c m), fun S hb' => ?_⟩
  refine ⟨⟨fun k _ => if hk : k < K then (hS k hk (S k) (hb' k)).choose else FitData.ChainPkg.ofSlots (S k),
    fun k hk => ?_⟩, funext fun m => ?_, fun k hk x => ?_⟩
  · rw [dif_pos hk]
    exact (hS k hk (S k) (hb' k)).choose_spec.2.2
  · by_cases hm : m.1 < K
    · simp only [Chains.bounds, dif_pos hm, if_pos hm]
      exact (hS m hm (S m) (hb' m)).choose_spec.1
    · simp only [Chains.bounds, dif_neg hm, if_neg hm, FitData.ChainPkg.ofSlots, FitData.ChainPkg.ofFour, hb']
      rfl
  · dsimp only
    by_cases hkK : k < K
    · rw [dif_pos hkK]
      exact (hS k hkK (S k) (hb' k)).choose_spec.2.1 x
    · simp [dif_neg hkK, FitData.ChainPkg.ofSlots, FitData.ChainPkg.ofFour]

/-- The dead steps of the prefix of a sample: zero fitted scale and slope at a dead gate, zero Gram at a dead
feature. -/
def Dead (tt : ℕ → ℕ) (y : Sample U K R k) : Prop :=
  (pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (tt k) = 0) ∧
    (U.Opp (tt k) k → pivot U y.i.val (tt k) = 0 → empiricalD y (tt k) = 0)

variable {E : FitData U N p} {ix : ι}

/-- No local sampling failure at step `k` for any chain of a later step reading the class of step `k`: the
floor `thr` of the step error is not reached, uniformly on the cube. -/
def NoBad (ch : Chains E K R) (ix : ι) (thr : ℕ → TestIdx L → ℕ → ℝ) {k : ℕ} (x : Sample U K R (k+1)) : Prop :=
  ∀ m (hm : m < K + 1) (i : TestIdx L), k < m → testClass U E.cls m i = U.skeleton.outputClass k →
    ¬ thr m i k ≤ ⨆ y : {y : Param p // inside y}, |emp x (U.skeleton.outputClass k)
        (fun u => (ch.pkg m hm).G i ix (k+1) u (base p) y) -
      predict x.prev (E.tt k) (fun u => (ch.pkg m hm).G i ix (k+1) u (base p) y)|

/-- The good event of a sample: at every prefix the checks `En`, the dead steps and the local sampling events. -/
def Chk (ch : Chains E K R) (ix : ι) (thr : ℕ → TestIdx L → ℕ → ℝ) (En : ∀ k, Sample U K R k → Prop) :
    ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => Chk ch ix thr En x.prev ∧ (En k x.prev ∧ Dead E.tt x.prev) ∧ NoBad ch ix thr x

lemma Chk.deadFit {ch : Chains E K R} {thr : ℕ → TestIdx L → ℕ → ℝ} {En : ∀ k, Sample U K R k → Prop} :
    ∀ {k} (x : Sample U K R k), Chk ch ix thr En x → DeadFit E.tt x
  | 0, _, _ => trivial
  | k+1, x, h => ⟨h.2.1.2.1, Chk.deadFit x.prev h.1⟩

/-- The numerical facts at one profile under which a good sample has a record, at tolerances `ε₀ ≤ εc`. -/
structure ChkSetup (ch : Chains E K R) (i : Region U K R) (ix : ι) (ε₀ εc : ℝ) (thr ε' : ℕ → TestIdx L → ℕ → ℝ)
    (En : ∀ k, Sample U K R k → Prop) : Prop where
  site : i.val = N ix
  eps_nonneg : 0 ≤ ε₀
  small : ∀ k (hk : k < K), εc *
    ((ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ ix ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm) ≤ 1
  nonneg : ∀ m a j, 0 ≤ thr m a j + ε' m a j
  sums : ∀ m, m ≤ K → (∀ a, a ≠ tagged L → ∑ j ∈ range m, (thr m a j + ε' m a j) ≤ ε₀) ∧
    U.edgeRatio m i.val * ∑ j ∈ range m, (thr m (tagged L) j + ε' m (tagged L) j) ≤
      ε₀ * floorScale i (U.skeleton.outputClass m)
  rho : 1 ≤ E.ρ ix ∧ size U K i.val ≤ E.ρ ix
  lev : ∀ k, k < K → E.coef ix k * εc ≤ 1 / (2 * E.ρ ix) ∧
    2 * E.ρ ix * √(E.coef ix k) / √(width i (U.skeleton.outputClass k)) ≤ 1 / 2
  gap : ∀ m (hm : m < K + 1) a, ∀ n' < m, testClass U E.cls m a = U.skeleton.outputClass n' → ∀ e : StageSeed i n',
    En n' ⟨i, e⟩ → Dead E.tt (⟨i, e⟩ : Sample U K R n') →
    StepRecord (E.B n') (E.c n') εc (E.ρ ix) (E.tt n') (⟨i, e⟩ : Sample U K R n') →
    ThetaRecord εc (⟨i, e⟩ : Sample U K R n') → ∀ z, inside z →
      |predict (⟨i, e⟩ : Sample U K R n') (E.tt n') (fun u => (ch.pkg m hm).G a ix (n'+1) u (base p) z) -
        common (⟨i, e⟩ : Sample U K R n') (E.tt n') (fun u => (ch.pkg m hm).G a ix (n'+1) u (base p) z)| ≤
        ε' m a n'

/-- The facts of a setup at tolerances `ε₀ ≤ εc` hold at every tolerance `e` between them. -/
lemma ChkSetup.at {ch : Chains E K R} {i : Region U K R} {ε₀ εc e : ℝ} {thr ε' : ℕ → TestIdx L → ℕ → ℝ}
    {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ix ε₀ εc thr ε' En) (hB : ∀ j, 0 ≤ E.B j) (h0 : ε₀ ≤ e)
    (h1 : e ≤ εc) : ChkSetup ch i ix e e thr ε' En where
  site := S.site
  eps_nonneg := S.eps_nonneg.trans h0
  small k hk := (mul_le_mul_of_nonneg_right h1 (by
    have := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have := zero_le_one.trans S.rho.1
    positivity)).trans (S.small k hk)
  nonneg := S.nonneg
  sums m hm := ⟨fun a ha => ((S.sums m hm).1 a ha).trans h0,
    ((S.sums m hm).2).trans (mul_le_mul_of_nonneg_right h0 (floor_pos _ _).le)⟩
  rho := S.rho
  lev k hk := ⟨(mul_le_mul_of_nonneg_left h1 (by
    have := hB k
    have := zero_le_one.trans S.rho.1
    positivity)).trans (S.lev k hk).1, (S.lev k hk).2⟩
  gap m hm a n' hn' hcl e' hEn hd hr hθ z hz :=
    S.gap m hm a n' hn' hcl e' hEn hd (hr.mono (hB n') (zero_le_one.trans S.rho.1) h1) (hθ.mono h1) z hz

/-- The error of an executed scalar is the same for a sample and its prefix. -/
lemma θerr_prev (x : Sample U K R (k+1)) {ℓ : Fin L} (hℓ : U.skeleton.time ℓ ≤ k) : θerr x ℓ = θerr x.prev ℓ := by
  have e : thetaStar U x.i.val (k + 1) ℓ = thetaStar U x.i.val k ℓ :=
    windowPopulation_slot_preserved (moving U x.i.val) k.le_succ ℓ hℓ
  rw [θerr, θerr, thetaHat_prev x hℓ, e]
  rfl

/-- A good sample with a record, leverage conditions and the scalars of earlier steps within `ε` has the good local events
of every chain of a later step. -/
lemma localGood_of_chk {ch : Chains E K R} {i : Region U K R} {ε : ℝ} {thr ε' : ℕ → TestIdx L → ℕ → ℝ}
    {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ix ε ε thr ε' En) {m : ℕ} (hm : m < K + 1) (a : TestIdx L) :
    ∀ n, n ≤ m → ∀ e : StageSeed i n, Chk ch ix thr En (⟨i, e⟩ : Sample U K R n) →
      Record E.B E.c ε (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R n) →
      (∀ ℓ, U.skeleton.time ℓ < n → θerr (⟨i, e⟩ : Sample U K R n) ℓ ≤ ε) → LevOk E.tt (⟨i, e⟩ : Sample U K R n) →
      LocalGood (testClass U E.cls m a) E.tt ((ch.pkg m hm).G a ix) (thr m a) (ε' m a) (⟨i, e⟩ : Sample U K R n)
  | 0, _, _, _, _, _, _ => trivial
  | n+1, hn, e, hc, hr, hθ, hl => ⟨fun hcl => ⟨hl.1, hc.2.2 m hm a (Nat.lt_of_succ_le hn) hcl.symm,
      S.gap m hm a n (Nat.lt_of_succ_le hn) hcl.symm (initCol e) hc.2.1.1 hc.2.1.2 hr.step fun ℓ hℓ =>
        (θerr_prev (⟨i, e⟩ : Sample U K R (n+1)) hℓ).symm.trans_le (hθ ℓ (Nat.lt_succ_of_le hℓ))⟩,
    localGood_of_chk S hm a n (Nat.le_of_succ_le hn) (initCol e) hc.1 hr.prev (fun ℓ hℓ =>
      (θerr_prev (⟨i, e⟩ : Sample U K R (n+1)) hℓ.le).symm.trans_le (hθ ℓ (hℓ.trans (Nat.lt_succ_self n)))) hl.2⟩

/-- A good sample with a record, leverage conditions and dead steps has the record of its next step and its leverage. -/
lemma chk_step (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {ch : Chains E K R} {i : Region U K R}
    {ε : ℝ} {thr ε' : ℕ → TestIdx L → ℕ → ℝ} {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ix ε ε thr ε' En)
    {k : ℕ} (hkK : k < K) {e : StageSeed i k} (hc : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k))
    (hd : Dead E.tt (⟨i, e⟩ : Sample U K R k)) (hr : Record E.B E.c ε (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k))
    (hθ : ThetaRecord ε (⟨i, e⟩ : Sample U K R k)) (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R k)) :
    StepRecord (E.B k) (E.c k) ε (E.ρ ix) (E.tt k) (⟨i, e⟩ : Sample U K R k) ∧
      ∀ j, proj (⟨i, e⟩ : Sample U K R k) (E.tt k) j j ≤ 1 / 2 := by
  have hs := (S.sums k hkK.le)
  have hstep := (ch.claims k hkK) (⟨i, e⟩ : Sample U K R k) S.site (thr k) (ε' k) ε S.eps_nonneg (S.small k hkK) hr hθ
    (Chk.deadFit _ hc)
    (fun a => localGood_of_chk S (Nat.lt_succ_of_lt hkK) (a.castAdd (L + 1)) k le_rfl e hc hr (fun ℓ hℓ => hθ ℓ hℓ.le) hl)
    (fun a j => S.nonneg k (a.castAdd (L + 1)) j)
    (fun a ha => hs.1 (a.castAdd (L + 1)) fun h' => ha (Fin.castAdd_injective _ _ h')) hs.2 hd.1 hd.2
  exact ⟨hstep, fun j => (StepRecord.proj_le (y := (⟨i, e⟩ : Sample U K R k)) h hkK (htt k hkK) S.rho.2 S.rho.1
    hstep hd.2 (S.lev k hkK).1 j).trans (S.lev k hkK).2⟩

section Recursion

variable {ch : Chains E K R} {thr : ℕ → TestIdx L → ℕ → ℝ} {En : ∀ k, Sample U K R k → Prop} (i : Region U K R)

/-- The good seeds of the first `k` steps. -/
def ChkSet (ch : Chains E K R) (ix : ι) (thr : ℕ → TestIdx L → ℕ → ℝ) (En : ∀ k, Sample U K R k → Prop) (k : ℕ) :
    Set (StageSeed i k) := {e | Chk ch ix thr En (⟨i, e⟩ : Sample U K R k)}

/-- The checks of the prefix of a step and its dead steps. -/
def PreSet (En : ∀ k, Sample U K R k → Prop) (E : FitData U N p) (k : ℕ) : Set (StageSeed i k) :=
  {e | En k (⟨i, e⟩ : Sample U K R k) ∧ Dead E.tt (⟨i, e⟩ : Sample U K R k)}

lemma chkSet_succ (k : ℕ) : ChkSet i ch ix thr En (k+1) =
    initCol ⁻¹' (ChkSet i ch ix thr En k ∩ PreSet i En E k) ∩
      {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))} := by
  ext e
  exact and_assoc.symm

end Recursion

/-- One step of the failure recursion: the new events fail with fibre probability at most `b` over the seeds on which
the earlier events and the checks `Pre` of the prefix hold, and `Pre` fails on the earlier good event with probability
at most `c`. -/
lemma seedLaw_step (i : Region U K R) {Gd Pre : Set (StageSeed i k)} {New : Set (StageSeed i (k+1))}
    (hGd : MeasurableSet Gd) (hPre : MeasurableSet Pre) (hNew : MeasurableSet New) {b c : ℝ≥0∞}
    (hb : ∀ e ∈ Gd ∩ Pre, stdPi (Width i.val) {z | snocCol (e, z) ∈ Newᶜ} ≤ b)
    (hc : seedLaw i k (Gd ∩ Preᶜ) ≤ c) :
    seedLaw i (k+1) (initCol ⁻¹' (Gd ∩ Pre) ∩ New)ᶜ ≤ seedLaw i k Gdᶜ + c + b := by
  have hD : MeasurableSet (initCol ⁻¹' (Gd ∩ Pre) ∩ New)ᶜ :=
    (((measurable_initCol _ _) (hGd.inter hPre)).inter hNew).compl
  have h1 := seedLaw_cond i hD (Gd ∩ Pre) (b := b) fun e he => by
    refine le_trans (measure_mono fun z hz => ?_) (hb e he)
    simp only [Set.mem_ofPred_eq, Set.mem_compl_iff, Set.mem_inter_iff, Set.mem_preimage, initCol_snocCol] at hz ⊢
    exact fun hn => hz ⟨he, hn⟩
  have h2 : seedLaw i k (Gd ∩ Pre)ᶜ ≤ seedLaw i k Gdᶜ + c := by
    refine le_trans (measure_mono fun e he => ?_) ((measure_union_le _ _).trans (add_le_add le_rfl hc))
    by_cases hg : e ∈ Gd
    · exact Or.inr ⟨hg, fun hp => he ⟨hg, hp⟩⟩
    · exact Or.inl hg
  calc _ ≤ seedLaw i k (Gd ∩ Pre)ᶜ + b := h1
    _ ≤ seedLaw i k Gdᶜ + c + b := add_le_add h2 le_rfl

/-- Failure probabilities `q` of the good event and `δ` of its dead checks, with `q k` at most `k` local failures plus
the earlier dead failures and `δ k` at most the earlier failures times `2^(k+1)`, are all at most a constant times
`β`. -/
lemma rec_bound (K : ℕ) : ∃ N : ℕ, ∀ (β : ℝ≥0∞) (q δ : ℕ → ℝ≥0∞),
    (∀ k ≤ K, q k ≤ k * β + ∑ j ∈ range k, δ j) → (∀ k < K, δ k ≤ 2 * 2 ^ k * ∑ j ∈ range k, (q j + δ j)) →
      (∀ k ≤ K, q k ≤ N * β) ∧ ∀ k < K, δ k ≤ N * β := by
  induction K with
  | zero =>
    refine ⟨0, fun β q δ hq _ => ⟨fun k hk => ?_, fun k hk => absurd hk (Nat.not_lt_zero k)⟩⟩
    obtain rfl := Nat.le_zero.mp hk
    have := hq 0 le_rfl
    simp only [Nat.cast_zero, zero_mul, range_zero, sum_empty, add_zero] at this ⊢
    exact this
  | succ K ih =>
    obtain ⟨N, hN⟩ := ih
    refine ⟨N + 4 * 2 ^ K * K * N + (K + 1) + K * N + 4 * 2 ^ K * K * N, fun β q δ hq hδ => ?_⟩
    obtain ⟨hq', hδ'⟩ := hN β q δ (fun k hk => hq k (hk.trans (Nat.le_succ K)))
      (fun k hk => hδ k (hk.trans (Nat.lt_succ_self K)))
    have hc : ((N + 4 * 2 ^ K * K * N + (K + 1) + K * N + 4 * 2 ^ K * K * N : ℕ) : ℝ≥0∞) =
        N + 4 * 2 ^ K * K * N + (K + 1) + K * N + 4 * 2 ^ K * K * N := by
      push_cast
      ring
    have hs : ∑ j ∈ range K, (q j + δ j) ≤ K * ((N : ℝ≥0∞) * β + N * β) := by
      refine (sum_le_sum fun j hj => add_le_add (hq' j (mem_range.mp hj).le) (hδ' j (mem_range.mp hj))).trans_eq ?_
      rw [sum_const, card_range, nsmul_eq_mul]
    have hδK : δ K ≤ (4 * 2 ^ K * K * N : ℝ≥0∞) * β :=
      (hδ K (Nat.lt_succ_self K)).trans ((mul_le_mul' le_rfl hs).trans_eq (by ring))
    have hsδ : ∑ j ∈ range K, δ j ≤ K * ((N : ℝ≥0∞) * β) :=
      (sum_le_sum fun j hj => hδ' j (mem_range.mp hj)).trans_eq (by rw [sum_const, card_range, nsmul_eq_mul])
    have hqK : q (K + 1) ≤ ((K + 1 : ℝ≥0∞) + K * N + 4 * 2 ^ K * K * N) * β := by
      refine (hq (K + 1) le_rfl).trans ?_
      rw [sum_range_succ, Nat.cast_succ]
      calc _ ≤ ((K : ℝ≥0∞) + 1) * β + (K * ((N : ℝ≥0∞) * β) + (4 * 2 ^ K * K * N : ℝ≥0∞) * β) :=
            by
              rw [← add_assoc]
              exact add_le_add le_rfl (add_le_add hsδ hδK) |>.trans_eq' (by ring)
        _ = _ := by ring
    rw [hc]
    refine ⟨fun k hk => ?_, fun k hk => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp (Nat.lt_succ_of_le hk) with hk' | rfl
      · refine (hq' k (Nat.le_of_lt_succ hk')).trans (mul_le_mul' ?_ le_rfl)
        calc (N : ℝ≥0∞) ≤ N + (4 * 2 ^ K * K * N + (K + 1) + K * N + 4 * 2 ^ K * K * N) := le_self_add
          _ = _ := by ring
      · refine hqK.trans (mul_le_mul' ?_ le_rfl)
        calc ((K + 1 : ℝ≥0∞) + K * N + 4 * 2 ^ K * K * N) ≤
            (N + 4 * 2 ^ K * K * N) + ((K + 1 : ℝ≥0∞) + K * N + 4 * 2 ^ K * K * N) := le_add_self
          _ = _ := by ring
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk' | rfl
      · refine (hδ' k hk').trans (mul_le_mul' ?_ le_rfl)
        calc (N : ℝ≥0∞) ≤ N + (4 * 2 ^ K * K * N + (K + 1) + K * N + 4 * 2 ^ K * K * N) := le_self_add
          _ = _ := by ring
      · exact hδK.trans (mul_le_mul' le_add_self le_rfl)

/-- The average energies of the output class of step `k` stay below their thresholds, as a finite list of
`(degree, threshold)` pairs. -/
def EnergyOk (Ens : ℕ → Finset (ℕ × ℝ)) (k : ℕ) (y : Sample U K R k) : Prop :=
  ∀ pr ∈ Ens k, emp y (U.skeleton.outputClass k) (energy (k := k) U (U.skeleton.outputClass k) pr.1) ≤ pr.2

section ZeroScalars

variable {U : Usage C M 0} {E : FitData U N p} {ix : ι}

/-- A good sample at a profile satisfying the numerical facts has a record and leverage at most one half. -/
theorem chk_record (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {ch : Chains E K R} {i : Region U K R}
    {ε : ℝ} {thr ε' : ℕ → TestIdx 0 → ℕ → ℝ} {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ix ε ε thr ε' En) :
    ∀ k, k ≤ K → ∀ e : StageSeed i k, Chk ch ix thr En (⟨i, e⟩ : Sample U K R k) →
      Record E.B E.c ε (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k) ∧ LevOk E.tt (⟨i, e⟩ : Sample U K R k)
  | 0, _, _, _ => ⟨trivial, trivial⟩
  | k+1, hk, e, hc => by
    obtain ⟨hr, hl⟩ := chk_record h htt S k (Nat.le_of_succ_le hk) (initCol e) hc.1
    obtain ⟨hstep, hlv⟩ := chk_step h htt S hk hc.1 hc.2.1.2 hr (fun ℓ => ℓ.elim0) hl
    exact ⟨⟨hstep, hr⟩, hlv, hl⟩

section Measurable

variable (h : Admissible U K) {ch : Chains E K R} {thr : ℕ → TestIdx 0 → ℕ → ℝ} (i : Region U K R)
include h

/-- The dead-step checks of a prefix are a measurable set of seeds. -/
lemma measurableSet_dead (hk : k < K) (ht : Link U k (E.tt k)) :
    MeasurableSet {e : StageSeed i k | Dead E.tt (⟨i, e⟩ : Sample U K R k)} := by
  have hs := measurable_scaleHat h hk i
  have hsl := measurable_slopeHat h hk ht i
  have hD : Measurable fun e : StageSeed i k => empiricalD (⟨i, e⟩ : Sample U K R k) (E.tt k) :=
    emp_meas h hk.le i _ ((measurable_feature h hk ht).pow_const 2)
  have h1 := (measurableSet_eq_fun hs (measurable_const (a := (0 : ℝ)))).inter
    (measurableSet_eq_fun hsl (measurable_const (a := (0 : ℝ))))
  have h2 := measurableSet_eq_fun hD (measurable_const (a := (0 : ℝ)))
  have e : {e : StageSeed i k | Dead E.tt (⟨i, e⟩ : Sample U K R k)} =
      {e | pivot U i.val k = 0 → e ∈ {e : StageSeed i k | scaleHat (⟨i, e⟩ : Sample U K R k) = 0} ∩
        {e | slopeHat (⟨i, e⟩ : Sample U K R k) (E.tt k) = 0}} ∩
      {e | (U.Opp (E.tt k) k ∧ pivot U i.val (E.tt k) = 0) →
        e ∈ {e : StageSeed i k | empiricalD (⟨i, e⟩ : Sample U K R k) (E.tt k) = 0}} := by
    ext e
    simp only [Dead, Set.mem_ofPred_eq, Set.mem_inter_iff, and_imp]
  rw [e]
  exact ((MeasurableSet.const _).imp h1).inter ((MeasurableSet.const _).imp h2)

/-- The local sampling checks of a step are a measurable set of seeds. -/
lemma measurableSet_noBad (hk : k < K) (ht : Link U k (E.tt k)) :
    MeasurableSet {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))} := by
  have hlast : Measurable (lastCol (n := Width i.val) (k := k)) :=
    measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp (measurable_pi_apply j)
  have hA (m : ℕ) (hm : m < K + 1) (a : TestIdx 0) (hkm : k < m) (hcl : testClass U E.cls m a = U.skeleton.outputClass k) :
      MeasurableSet {e : StageSeed i (k+1) | thr m a k ≤ ⨆ y : {y : Param p // inside y},
        |emp (⟨i, e⟩ : Sample U K R (k+1)) (U.skeleton.outputClass k)
          (fun u => (ch.pkg m hm).G a ix (k+1) u (base p) y) -
        predict (⟨i, e⟩ : Sample U K R (k+1)).prev (E.tt k)
          (fun u => (ch.pkg m hm).G a ix (k+1) u (base p) y)|} := by
    have hF := (ch.pkg m hm).fam a ix (k+1) hkm
    have hr : ∀ a' y, inside y → Reads U (U.skeleton.outputClass k)
        fun u => (ch.pkg m hm).G a ix (k+1) u a' y := fun a' y hy =>
      hcl ▸ (ch.pkg m hm).reads a ix (k+1) hkm a' y hy
    have hJ := (measurableSet_local_bad_joint h hk ht i hF hr (thr m a k)).preimage
      ((measurable_initCol _ _).prodMk hlast)
    have e1 (e : StageSeed i (k+1)) : push (⟨i, initCol e⟩ : Sample U K R k) (lastCol e) = ⟨i, e⟩ :=
      push_prev (⟨i, e⟩ : Sample U K R (k+1))
    simp only [Set.preimage_ofPred_eq, e1] at hJ
    exact hJ
  have e : {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))} =
      ⋂ m, ⋂ (hm : m < K + 1), ⋂ a : TestIdx 0, ⋂ (hkm : k < m), ⋂ (hcl : testClass U E.cls m a = U.skeleton.outputClass k),
        {e : StageSeed i (k+1) | thr m a k ≤ ⨆ y : {y : Param p // inside y},
          |emp (⟨i, e⟩ : Sample U K R (k+1)) (U.skeleton.outputClass k)
            (fun u => (ch.pkg m hm).G a ix (k+1) u (base p) y) -
          predict (⟨i, e⟩ : Sample U K R (k+1)).prev (E.tt k)
            (fun u => (ch.pkg m hm).G a ix (k+1) u (base p) y)|}ᶜ := by
    ext e
    simp only [NoBad, Set.mem_ofPred_eq, Set.mem_iInter, Set.mem_compl_iff]
  rw [e]
  exact MeasurableSet.iInter fun m => MeasurableSet.iInter fun hm => MeasurableSet.iInter fun a =>
    MeasurableSet.iInter fun hkm => MeasurableSet.iInter fun hcl => (hA m hm a hkm hcl).compl

end Measurable

section Probability

variable {ch : Chains E K R} {thr : ℕ → TestIdx 0 → ℕ → ℝ} {En : ∀ k, Sample U K R k → Prop} (i : Region U K R)

lemma measurableSet_chkSet (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j))
    (hEn : ∀ k < K, MeasurableSet {e : StageSeed i k | En k (⟨i, e⟩ : Sample U K R k)}) :
    ∀ k ≤ K, MeasurableSet (ChkSet i ch ix thr En k)
  | 0, _ => by simp [ChkSet, Chk]
  | k+1, hk => by
    rw [chkSet_succ]
    exact (measurable_initCol _ _ ((measurableSet_chkSet h htt hEn k (Nat.le_of_succ_le hk)).inter
      ((hEn k hk).inter (measurableSet_dead h i hk (htt k hk))))).inter (measurableSet_noBad h i hk (htt k hk))

/-- The failure probability of the good event is the sum over steps of the failures of the checks `En`, of the dead
steps, and of the local sampling events given the earlier good seeds. -/
theorem chk_prob (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j))
    (hEn : ∀ k < K, MeasurableSet {e : StageSeed i k | En k (⟨i, e⟩ : Sample U K R k)}) {cE cD bN : ℕ → ℝ≥0∞}
    (hE : ∀ k < K, seedLaw i k (ChkSet i ch ix thr En k ∩ {e | ¬ En k (⟨i, e⟩ : Sample U K R k)}) ≤ cE k)
    (hD : ∀ k < K, seedLaw i k (ChkSet i ch ix thr En k ∩ {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)}) ≤ cD k)
    (hN : ∀ k < K, ∀ e ∈ ChkSet i ch ix thr En k ∩ PreSet i En E k, stdPi (Width i.val) {z | snocCol (e, z) ∈
      {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ≤ bN k) :
    ∀ k ≤ K, seedLaw i k (ChkSet i ch ix thr En k)ᶜ ≤ ∑ j ∈ range k, (cE j + cD j + bN j)
  | 0, _ => by simp [ChkSet, Chk]
  | k+1, hk => by
    have hkK : k < K := hk
    have hG := measurableSet_chkSet (ch := ch) (ix := ix) (thr := thr) i h htt hEn k hkK.le
    have hP := (hEn k hkK).inter (measurableSet_dead h i hkK (htt k hkK))
    have hstep := seedLaw_step i hG hP (measurableSet_noBad h i hkK (htt k hkK)) (hN k hkK)
      (c := cE k + cD k) (by
        refine le_trans (measure_mono fun e he => ?_) ((measure_union_le _ _).trans (add_le_add (hE k hkK) (hD k hkK)))
        obtain ⟨hg, hp⟩ := he
        by_cases h1 : En k (⟨i, e⟩ : Sample U K R k)
        · exact Or.inr ⟨hg, fun h2 => hp ⟨h1, h2⟩⟩
        · exact Or.inl ⟨hg, h1⟩)
    rw [chkSet_succ, sum_range_succ]
    exact hstep.trans (by
      rw [add_assoc, add_comm (cE k + cD k)]
      exact add_le_add (chk_prob h htt hEn hE hD hN k hkK.le) le_rfl)

end Probability

section Energy

variable {ch : Chains E K R} {thr ε' : ℕ → TestIdx 0 → ℕ → ℝ} {ε : ℝ} (i : Region U K R)

lemma measurableSet_energyOk (h : Admissible U K) (Ens : ℕ → Finset (ℕ × ℝ)) {k : ℕ} (hk : k ≤ K) :
    MeasurableSet {e : StageSeed i k | EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)} := by
  have e : {e : StageSeed i k | EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)} =
      ⋂ pr ∈ Ens k, {e | emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
        (energy (k := k) U (U.skeleton.outputClass k) pr.1) ≤ pr.2} := by
    ext e
    simp [EnergyOk]
  rw [e]
  exact Finset.measurableSet_biInter _ fun pr _ => measurableSet_le
    (emp_meas h hk i _ (measurable_energy U _ _)) measurable_const

/-- The good seeds on which an energy check fails are bounded by the stopped moments over the thresholds. -/
theorem energy_prob (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (Ens : ℕ → Finset (ℕ × ℝ))
    (hT : ∀ k, ∀ pr ∈ Ens k, 0 < pr.2) (S : ChkSetup ch i ix ε ε thr ε' (EnergyOk Ens)) {V : ℕ → ℝ} {d : ℕ → ℕ}
    (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j) (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) 0 u| ≤ V j * (1 + ‖u‖)^(d j))
    (hB : ∀ j, 0 ≤ E.B j) {k : ℕ} (hk : k ≤ K) :
    seedLaw i k (ChkSet i ch ix thr (EnergyOk Ens) k ∩ {e | ¬ EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)}) ≤
      ∑ pr ∈ Ens k, ENNReal.ofReal (momConst (E.coef ix) V (E.coef ix) d k pr.1 / pr.2) := by
  have hρ0 : 0 ≤ E.ρ ix := zero_le_one.trans S.rho.1
  have hs : ∀ j, 0 ≤ E.coef ix j := fun j => mul_nonneg (hB j) (pow_nonneg hρ0 _)
  have hsub : ChkSet i ch ix thr (EnergyOk Ens) k ∩ {e | ¬ EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)} ⊆
      ⋃ pr ∈ Ens k,
        {e | e ∈ stopped i E.tt (E.coef ix) (E.coef ix) k ∧
        pr.2 < emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
          (energy (k := k) U (U.skeleton.outputClass k) pr.1)} := by
    rintro e ⟨hc, hn⟩
    simp only [EnergyOk, not_forall, not_le, exists_prop] at hn
    obtain ⟨pr, hpr, hlt⟩ := hn
    simp only [Set.mem_iUnion]
    obtain ⟨hr, hl⟩ := chk_record h htt S k hk e hc
    exact ⟨pr, hpr, Record.mem_stopped (⟨i, e⟩ : Sample U K R k) hr hl, hlt⟩
  exact (measure_mono hsub).trans ((measure_biUnion_finset_le _ _).trans (sum_le_sum fun pr hpr =>
    stopped_markov h htt i hd hs hV hs hv hk _ pr.1 (hT k pr hpr)))

end Energy

section Dead

/-- At a dead feature the empirical Gram is exactly zero, off the bad steps of the earlier prefixes. -/
theorem dead_feature_prob {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R)
    (hk : k < K) (hopp : U.Opp (tt k) k) (hz : pivot U i.val (tt k) = 0) (hpoly : PolyMoments (laws U K R k i)) :
    seedLaw i k {e | ¬ empiricalD (⟨i, e⟩ : Sample U K R k) (tt k) = 0} ≤
      2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R j)} := by
  obtain ⟨A, d, e, -, -, ho'⟩ := (htt k hk).feature_osc h hk
  have ho := ho' 0
  have hm := ho.meas
  have hae : feature U k (tt k) 0 =ᵐ[laws U K R k i] 0 := by
    have H' := (opp_gram hopp h hk i).trans hz
    simp only [pop, sq, thetaStar_zero] at H'
    have h' := (integral_eq_zero_iff_of_nonneg (fun _ => mul_self_nonneg _)
      (hpoly.integrable (hm.mul hm).aestronglyMeasurable (PolyBounded.mul ⟨_, d, ho.growth⟩ ⟨_, d, ho.growth⟩))).mp H'
    exact h'.mono fun u hu => mul_self_eq_zero.mp hu
  have hA := avoid_prob (ε := 0) h htt i (DeadNull.zero h 0 i) k hk.le
    (U.skeleton.outputClass k) (feature U k (tt k) 0) hm ((htt k hk).read 0) hae
  simp only [stepFail_zero] at hA
  refine le_trans (measure_mono fun e he => ?_) hA
  by_contra hc
  refine he ?_
  unfold empiricalD emp
  simp only [thetaHat_zero]
  rw [winAvg_congr _ (h := fun _ => 0) fun j hj => ?_]
  · simp [winAvg]
  · have := by_contra fun hx => hc ⟨j, hj, hx⟩
    simpa using this

/-- The dead-step checks of a prefix fail with probability at most twice the earlier bad steps. -/
theorem dead_prob (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (i : Region U K R) (hk : k < K)
    (hpoly : PolyMoments (laws U K R k i)) :
    seedLaw i k {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)} ≤
      2 * (2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk E.tt (⟨i, e⟩ : Sample U K R j)}) := by
  set Q := 2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk E.tt (⟨i, e⟩ : Sample U K R j)}
  have hG := fun hz => by
    simpa only [stepFail_zero, thetaRecord_zero, not_true, Set.setOf_false, measure_empty, add_zero] using
      dead_zero (ε := 0) h htt i (DeadNull.zero h 0 i) hk hz (E.tt k)
  have hF := fun (hz : U.Opp (E.tt k) k ∧ pivot U i.val (E.tt k) = 0) =>
    dead_feature_prob h htt i hk hz.1 hz.2 hpoly
  have h2 : Q ≤ 2 * Q := le_mul_of_one_le_left' (by norm_num)
  by_cases h1 : pivot U i.val k = 0 <;> by_cases h3 : U.Opp (E.tt k) k ∧ pivot U i.val (E.tt k) = 0
  · calc _ ≤ seedLaw i k {e | ¬ (scaleHat (⟨i, e⟩ : Sample U K R k) = 0 ∧
          slopeHat (⟨i, e⟩ : Sample U K R k) (E.tt k) = 0)} +
            seedLaw i k {e | ¬ empiricalD (⟨i, e⟩ : Sample U K R k) (E.tt k) = 0} := by
          refine le_trans (measure_mono fun e he => ?_) (measure_union_le _ _)
          by_contra hn
          simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_not] at hn he
          exact he ⟨fun _ => hn.1, fun ho hz => hn.2⟩
      _ ≤ Q + Q := add_le_add (hG h1) (hF h3)
      _ = 2 * Q := (two_mul Q).symm
  · refine le_trans (measure_mono fun e he => ?_) (le_trans (hG h1) h2)
    by_contra hn
    simp only [Set.mem_ofPred_eq, not_not] at hn he
    exact he ⟨fun _ => hn, fun ho hz => (h3 ⟨ho, hz⟩).elim⟩
  · refine le_trans (measure_mono fun e he => ?_) (le_trans (hF h3) h2)
    by_contra hn
    simp only [Set.mem_ofPred_eq, not_not] at hn he
    exact he ⟨fun hz => (h1 hz).elim, fun ho hz => hn⟩
  · refine le_trans (measure_mono (t := ∅) fun e he => ?_) (by simp)
    exact he ⟨fun hz => (h1 hz).elim, fun ho hz => (h3 ⟨ho, hz⟩).elim⟩

end Dead

end ZeroScalars

end TensorEngine.DyckTracking
