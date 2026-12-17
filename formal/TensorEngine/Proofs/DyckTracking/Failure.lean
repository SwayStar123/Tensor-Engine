/- P483 §13 probability accounting at forward tolerances: the failure probability of the good event of a sample from the
   failure probabilities of its energy checks, dead steps and local sampling events, on a good prefix whose scalars are
   within the schedule. -/
import TensorEngine.Proofs.DyckTracking.Avoid
import TensorEngine.Proofs.DyckTracking.FbInduction

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C} {E : FitData U N p} {ix : ι} {ch : Chains E K R} {thr ε' : ℕ → TestIdx L → ℕ → ℝ}
  {ε₀ εc : ℝ} {En : ∀ k, Sample U K R k → Prop} {Cm : Fin L → ℝ} {cm : Fin L → ℕ} {ω : Fin L → ℝ → ℝ}

/-- The constant of the failure recursion of `K` steps. -/
def recConst (K : ℕ) : ℕ := (rec_bound K).choose

/-- Everything a good sample at a profile needs to have its record, its scalar errors in program order and its
leverage bound at forward tolerances `σ.ev k`, within the cap `εc`. -/
structure FbSetup (ch : Chains E K R) (i : Region U K R) (ix : ι) (ε₀ εc : ℝ) (thr ε' : ℕ → TestIdx L → ℕ → ℝ)
    (En : ∀ k, Sample U K R k → Prop) (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (ω : Fin L → ℝ → ℝ) where
  fitted : E.Fitted K
  setup : ChkSetup ch i ix ε₀ εc thr ε' En
  σ : Sched U ε₀ (E.ρ ix) Cm cm ω
  cap : σ.τ L ≤ εc
  rθ : εc ≤ E.rθ ix
  mom : MomentSlot K R E ch ix Cm cm
  map : MapModulus U (N ix) (E.rθ ix) ω

variable {i : Region U K R}

namespace FbSetup

variable (F : FbSetup ch i ix ε₀ εc thr ε' En Cm cm ω)
include F

/-- The jets hold at the population scalars of the profile. -/
lemma jet : Jetted U K (fun _ : Unit => i.val) := by
  rw [F.setup.site]
  exact (F.fitted.jets.boxes.comap fun _ : Unit => ix).jetted

lemma record {k : ℕ} (hk : k ≤ K) {e : StageSeed i k} (hc : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k)) :
    Record E.B E.c (F.σ.ev k) (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k) ∧
      ThetaRecord (F.σ.ev k) (⟨i, e⟩ : Sample U K R k) ∧ LevOk E.tt (⟨i, e⟩ : Sample U K R k) := by
  obtain ⟨hr, hθ, hl⟩ := fb_record F.fitted F.setup F.σ F.cap F.rθ F.mom F.map k hk e hc
  exact ⟨hr, fun ℓ hℓ => (hθ ℓ hℓ).trans (F.σ.succ_le_ev hℓ), hl⟩

/-- A good sample has its scalars within the cap. -/
lemma theta_cap {k : ℕ} (hk : k ≤ K) {e : StageSeed i k} (hc : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k)) :
    ThetaRecord εc (⟨i, e⟩ : Sample U K R k) := fun ℓ hℓ =>
  ((F.record hk hc).2.1 ℓ hℓ).trans (F.σ.ev_le_cap F.cap k)

/-- The good seeds lie on the stopped event of the cap. -/
lemma mem_stopped : ∀ k ≤ K, ∀ e : StageSeed i k, Chk ch ix thr En (⟨i, e⟩ : Sample U K R k) →
    e ∈ stopped i E.tt (E.coef ix) (E.coef ix) εc k
  | 0, _, _, _ => Set.mem_univ _
  | k+1, hk, e, hc => by
    obtain ⟨hr, -, hl⟩ := F.record hk hc
    refine ⟨mem_stopped k (Nat.le_of_succ_le hk) (initCol e) hc.1, ?_, hl.1, hr.1.slope_ctl, hr.1.scale_ctl⟩
    intro ℓ hℓ
    have := F.theta_cap hk hc ℓ (hℓ.trans k.le_succ)
    rwa [θerr_prev (⟨i, e⟩ : Sample U K R (k+1)) hℓ] at this

end FbSetup

/-- A good prefix has its dead steps: every earlier prefix of the sample is a sample with the same rows restricted
and the same earlier scalars, and it is dead where its pivot is zero. -/
lemma chk_prefix : ∀ k (x : Sample U K R k), Chk ch ix thr En x → ∀ t (ht : t < k), ∃ e' : StageSeed x.i t,
    Dead E.tt (⟨x.i, e'⟩ : Sample U K R t) ∧ (∀ j, rows (⟨x.i, e'⟩ : Sample U K R t) j =
        GenX.restrRow ht.le (rows x j)) ∧
      ∀ ℓ, U.skeleton.time ℓ ≤ t → thetaHat (⟨x.i, e'⟩ : Sample U K R t) ℓ = thetaHat x ℓ
  | 0, _, _, t, ht => absurd ht (Nat.not_lt_zero t)
  | k+1, x, hc, t, ht => by
    have hrows (j) : rows x.prev j = Fin.init (rows x j) :=
      (congrFun (family_resampled_init (P := U.skeleton) (v := .input) (WindowFamily.fixed (L := L) ⊤)
        x.i.val x.e) j).symm
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht' | rfl
    · obtain ⟨e', hd, hr, hθ⟩ := chk_prefix k x.prev hc.1 t ht'
      exact ⟨e', hd, fun j => (hr j).trans (congrArg _ (hrows j)), fun ℓ hℓ =>
        (hθ ℓ hℓ).trans (thetaHat_prev x (hℓ.trans ht'.le)).symm⟩
    · exact ⟨initCol x.e, hc.2.1.2, fun j => hrows j, fun ℓ hℓ => (thetaHat_prev x hℓ).symm⟩

/-- At a dead feature the empirical Gram is exactly zero on a good sample: it is the fitted scale of the dead earlier
step. -/
lemma chk_gram_zero {k t : ℕ} {x : Sample U K R k} (hc : Chk ch ix thr En x) (hopp : U.Opp t k)
    (hz : pivot U x.i.val t = 0) : empiricalD x t = 0 := by
  obtain ⟨e', hd, hr, hθ⟩ := chk_prefix k x hc t hopp.1
  have hs : scaleHat (⟨x.i, e'⟩ : Sample U K R t) = 0 := (hd.1 hz).1
  have he : emp (⟨x.i, e'⟩ : Sample U K R t) (U.skeleton.inputClass t)
      (fun u => gate U t u (thetaHat (⟨x.i, e'⟩ : Sample U K R t)) ^ 2) = 0 := by
    have h0 := emp_square (⟨x.i, e'⟩ : Sample U K R t) (U.skeleton.inputClass t)
      (fun u => gate U t u (thetaHat (⟨x.i, e'⟩ : Sample U K R t)))
    exact le_antisymm (Real.sqrt_eq_zero'.1 hs) h0
  rw [← he]
  unfold empiricalD emp
  rw [← (opp_classes hopp).1]
  refine congrArg _ (funext fun j => ?_)
  simp only [feature, dif_pos hopp.1]
  rw [hr j, gate_visible U t _ (θ' := thetaHat (⟨x.i, e'⟩ : Sample U K R t)) fun ℓ hℓ => (hθ ℓ hℓ).symm]

namespace FbSetup

variable (F : FbSetup ch i ix ε₀ εc thr ε' En Cm cm ω)
include F

/-- The facts of the setup at the forward tolerance of step `k`. -/
def localSetup (k : ℕ) : ChkSetup ch i ix (F.σ.ev k) (F.σ.ev k) thr ε' En :=
  F.setup.at (fun j => (F.fitted.pos j).le) (F.σ.le_ev k) (F.σ.ev_le_cap F.cap k)

/-- A good sample with its dead steps has an ok step. -/
lemma stepOk {k : ℕ} (hk : k < K) {e : StageSeed i k} (hc : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k))
    (hd : Dead E.tt (⟨i, e⟩ : Sample U K R k)) : StepOk E.tt (⟨i, e⟩ : Sample U K R k) := by
  obtain ⟨hr, hθ, hl⟩ := F.record hk.le hc
  obtain ⟨hstep, hlv⟩ := chk_step F.fitted.adm F.fitted.link (F.localSetup k) hk hc hd hr hθ hl
  exact fun hp => ⟨hlv, hstep.pos.mpr hp⟩

/-- The good prefixes fail their dead checks with probability at most the earlier failed steps: the gate part by the
null relations, the feature part never. -/
theorem dead_prob (hdn : DeadNull U K R εc i) {k : ℕ} (hk : k < K) :
    seedLaw i k (ChkSet i ch ix thr En k ∩ {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)}) ≤
      2 ^ k * ∑ j ∈ range k, StepFail E.tt εc i j := by
  by_cases hz : pivot U i.val k = 0
  · refine le_trans (measure_mono fun e ⟨hc, hn⟩ => ?_)
      (dead_zero F.fitted.adm F.fitted.link i F.jet hdn hk hz (E.tt k))
    refine ⟨F.theta_cap hk.le hc, fun hg => hn ⟨fun _ => hg, fun ho hz' => ?_⟩⟩
    exact chk_gram_zero hc ho hz'
  · refine le_trans (measure_mono (t := ∅) fun e ⟨hc, hn⟩ => ?_) (by simp)
    exact hn ⟨fun h => (hz h).elim, fun ho hz' => chk_gram_zero hc ho hz'⟩

end FbSetup

/-- The good seeds on which an energy check fails are bounded by the stopped moments over the thresholds. -/
theorem FbSetup.energy_prob {Ens : ℕ → Finset (ℕ × ℝ)} (F : FbSetup ch i ix ε₀ εc thr ε' (EnergyOk Ens) Cm cm ω)
    (hT : ∀ k, ∀ pr ∈ Ens k, 0 < pr.2) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : FeatBound i E.tt V d εc) {k : ℕ} (hk : k ≤ K) :
    seedLaw i k (ChkSet i ch ix thr (EnergyOk Ens) k ∩ {e | ¬ EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)}) ≤
      ∑ pr ∈ Ens k, ENNReal.ofReal (momConst (E.coef ix) V (E.coef ix) d k pr.1 / pr.2) := by
  have hρ0 : 0 ≤ E.ρ ix := zero_le_one.trans F.setup.rho.1
  have hs : ∀ j, 0 ≤ E.coef ix j := fun j => mul_nonneg (F.fitted.pos j).le (pow_nonneg hρ0 _)
  have hsub : ChkSet i ch ix thr (EnergyOk Ens) k ∩ {e | ¬ EnergyOk Ens k (⟨i, e⟩ : Sample U K R k)} ⊆
      ⋃ pr ∈ Ens k,
        {e | e ∈ stopped i E.tt (E.coef ix) (E.coef ix) εc k ∧
        pr.2 < emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
          (energy (k := k) U (U.skeleton.outputClass k) pr.1)} := by
    rintro e ⟨hc, hn⟩
    simp only [EnergyOk, not_forall, not_le, exists_prop] at hn
    obtain ⟨pr, hpr, hlt⟩ := hn
    simp only [Set.mem_iUnion]
    exact ⟨pr, hpr, F.mem_stopped k hk e hc, hlt⟩
  exact (measure_mono hsub).trans ((measure_biUnion_finset_le _ _).trans (sum_le_sum fun pr hpr =>
    stopped_markov F.fitted.adm F.fitted.link i hd hs hV hs hv hk _ pr.1 (hT k pr hpr)))

/-- The good event fails with probability at most `recConst K` times `β`, when at every step the energy checks fail
and the local sampling events fail on the earlier good seeds with total probability at most `β`. -/
theorem chk_fail {Ens : ℕ → Finset (ℕ × ℝ)} (F : FbSetup ch i ix ε₀ εc thr ε' (EnergyOk Ens) Cm cm ω)
    (hdn : DeadNull U K R εc i) (hT : ∀ k, ∀ pr ∈ Ens k, 0 < pr.2) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j)
    (hV : ∀ j, 0 ≤ V j) (hv : FeatBound i E.tt V d εc) {bN : ℕ → ℝ≥0∞}
    (hN : ∀ k < K, ∀ e ∈ ChkSet i ch ix thr (EnergyOk Ens) k ∩ PreSet i (EnergyOk Ens) E k,
      stdPi (Width i.val) {z | snocCol (e, z) ∈ {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R
          (k+1))}ᶜ} ≤
        bN k) {β : ℝ≥0∞}
    (hβ : ∀ k < K, ∑ pr ∈ Ens k, ENNReal.ofReal (momConst (E.coef ix) V
      (E.coef ix) d k pr.1 / pr.2) + bN k ≤ β) :
    seedLaw i K (ChkSet i ch ix thr (EnergyOk Ens) K)ᶜ ≤ recConst K * β := by
  have h := F.fitted.adm
  set q : ℕ → ℝ≥0∞ := fun k => seedLaw i k (ChkSet i ch ix thr (EnergyOk Ens) k)ᶜ with hq
  set δ : ℕ → ℝ≥0∞ := fun k => seedLaw i k (ChkSet i ch ix thr (EnergyOk Ens) k ∩
    {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)}) with hδ
  have hEn := fun k (hk : k < K) => measurableSet_energyOk i h Ens hk.le
  have hstepOk (j : ℕ) (hj : j < K) : seedLaw i j {e | ¬ StepOk E.tt (⟨i, e⟩ : Sample U K R j)} ≤ q j + δ j := by
    refine (measure_mono fun e he => ?_).trans (measure_union_le _ _)
    by_cases hc : e ∈ ChkSet i ch ix thr (EnergyOk Ens) j
    · exact Or.inr ⟨hc, fun hd' => he (F.stepOk hj hc hd')⟩
    · exact Or.inl hc
  have hθ (j : ℕ) (hj : j < K) : seedLaw i j {e | ¬ ThetaRecord εc (⟨i, e⟩ : Sample U K R j)} ≤ q j :=
    measure_mono fun e he hc => he (F.theta_cap hj.le hc)
  have hE (k : ℕ) (hk : k < K) := F.energy_prob hT hd hV hv hk.le
  have hprob := chk_prob i h F.fitted.link hEn hE (fun k hk => le_rfl) hN
  have hq1 (k : ℕ) (hk : k ≤ K) : q k ≤ k * β + ∑ j ∈ range k, δ j := by
    refine (hprob k hk).trans ?_
    calc _ = ∑ j ∈ range k, (∑ pr ∈ Ens j, ENNReal.ofReal (momConst (E.coef ix) V
          (E.coef ix) d j pr.1 / pr.2) + bN j) + ∑ j ∈ range k, δ j := by
          rw [← sum_add_distrib]
          exact sum_congr rfl fun j _ => by ring
      _ ≤ k * β + ∑ j ∈ range k, δ j := by
          refine add_le_add ?_ le_rfl
          refine (sum_le_sum fun j hj => hβ j ((mem_range.mp hj).trans_le hk)).trans ?_
          rw [sum_const, card_range, nsmul_eq_mul]
  have hδ1 (k : ℕ) (hk : k < K) : δ k ≤ 2 * 2 ^ k * ∑ j ∈ range k, (q j + δ j) := by
    calc δ k ≤ 2 ^ k * ∑ j ∈ range k, StepFail E.tt εc i j := F.dead_prob hdn hk
      _ ≤ 2 ^ k * ∑ j ∈ range k, 2 * (q j + δ j) := by
          refine mul_le_mul' le_rfl (sum_le_sum fun j hj => ?_)
          have hjK := (mem_range.mp hj).trans hk
          refine (add_le_add (hstepOk j hjK) (hθ j hjK)).trans ?_
          calc q j + δ j + q j ≤ (q j + δ j) + (q j + δ j) := by
                gcongr
                exact le_add_right le_rfl
            _ = 2 * (q j + δ j) := (two_mul _).symm
      _ = _ := by
        rw [← mul_sum]
        ring
  exact ((rec_bound K).choose_spec β q δ hq1 hδ1).1 K le_rfl

/-- The probability bound of `local_floor_energy` for a test of growth `A`, degree `q`, fitted shift and scale bounds
`a`, `S`, feature growth `V` and empirical energy bound `Eg`, at floor `η √(mL / width)` and moment order `s`. -/
def floorBound (p s mL : ℕ) (η A a V S Eg : ℝ) (q : ℕ) : ℝ≥0∞ :=
  ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * (rawMoment A a V S q (4*s+4) * Eg) / η^2) / mL^s)

/-- The row scales of a step are at most its fitted scale. -/
lemma rowScale_le {x : Sample U K R k} {t : ℕ} {S : ℝ} (hS : scaleHat x ≤ S)
    (j : Fin (width x.i (U.skeleton.outputClass k))) : 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S := by
  have h0 := proj_nonneg x t j
  have hy : √(1 - proj x t j j) ≤ 1 := sqrt_le_one.mpr (by linarith)
  refine ⟨mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _), (mul_le_of_le_one_right (sqrt_nonneg _) hy).trans hS⟩

/-- The local sampling events of the later chains reading the class of step `k` fail, given a good prefix with its
checks, with probability at most the sum of their floor bounds. -/
theorem noBad_prob (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {ε : ℝ}
    (S : ChkSetup ch i ix ε ε thr ε' En) (hk : k < K)
    {e : StageSeed i k} (hc : Chk ch ix thr En (⟨i, e⟩ : Sample U K R k)) (hd : Dead E.tt (⟨i, e⟩ : Sample U K R k))
    {V : ℝ} {dk : ℕ} (hdk : 1 ≤ dk) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k (E.tt k) (thetaHat (⟨i, e⟩ : Sample U K R k)) u| ≤
        V * (1 + ‖u‖)^dk)
    (s : ℕ → TestIdx L → ℕ) {mL : ℕ} (hmL : 0 < mL) (η : ℕ → TestIdx L → ℝ) (hη : ∀ m a, 0 < η m a)
    (hthr : ∀ m a, k < m → testClass U E.cls m a = U.skeleton.outputClass k →
      thr m a k = η m a * √((mL : ℝ) / width i (U.skeleton.outputClass k))) (Eg : ℕ → TestIdx L → ℝ)
    (hE : ∀ m : Fin (K + 1), ∀ a, k < m.val → testClass U E.cls m a = U.skeleton.outputClass k →
      emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
        (energy U (U.skeleton.outputClass k) ((4 * s m a + 4) * dk * (ch.pkg m m.2).r a (k+1))) ≤ Eg m a)
    (hr : Record E.B E.c ε (E.ρ ix) E.tt (⟨i, e⟩ : Sample U K R k))
    (hθ : ThetaRecord ε (⟨i, e⟩ : Sample U K R k)) (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R k)) :
    stdPi (Width i.val) {z | snocCol (e, z) ∈
        {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ≤
      ∑ m : Fin (K + 1), ∑ a : TestIdx L, if k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k then
        floorBound p (s m a) mL (η m a) ((ch.pkg m m.2).gcoef a (E.ρ ix))
          (E.coef ix k) V (E.coef ix k) (Eg m a) ((ch.pkg m m.2).r a (k+1)) else 0 := by
  obtain ⟨hstep, hlev⟩ := chk_step h htt S hk hc hd hr hθ hl
  set T : Fin (K + 1) → TestIdx L → Set (Row (Width i.val)) := fun m a =>
    if k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k then
      {z | thr m a k ≤ ⨆ y : {y : Param p // inside y}, |emp (push (⟨i, e⟩ : Sample U K R k) z)
          (U.skeleton.outputClass k) (fun u => (ch.pkg m m.2).G a ix (k+1) u (base p) y) -
        predict (⟨i, e⟩ : Sample U K R k) (E.tt k) (fun u => (ch.pkg m m.2).G a ix (k+1) u (base p) y)|}
          else ∅ with hT
  have hsub : {z | snocCol (e, z) ∈ {e : StageSeed i (k+1) | NoBad ch ix thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ⊆
      ⋃ m, ⋃ a, T m a := by
    intro z hz
    simp only [Set.mem_ofPred_eq, Set.mem_compl_iff, NoBad, not_forall, not_not] at hz
    obtain ⟨m, hm, a, hkm, hcl, hge⟩ := hz
    simp only [Set.mem_iUnion]
    refine ⟨⟨m, hm⟩, a, ?_⟩
    have hcond : k < m ∧ testClass U E.cls m a = U.skeleton.outputClass k := ⟨hkm, hcl⟩
    have e1 : (⟨i, snocCol (e, z)⟩ : Sample U K R (k+1)).prev = ⟨i, e⟩ := by
      simp only [Sample.prev, initCol_snocCol]
    rw [e1] at hge
    simp only [hT, hcond, and_self, ite_true, Set.mem_ofPred_eq]
    exact hge
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans (sum_le_sum fun m _ => ?_))
  refine (measure_iUnion_fintype_le _ _).trans (sum_le_sum fun a _ => ?_)
  by_cases hcond : k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k
  · simp only [hT, hcond, and_self, ite_true]
    have hF := (ch.pkg m m.2).fam a ix (k+1) hcond.1
    have hR : ∀ a' y, inside y → Reads U (U.skeleton.outputClass k) fun u => (ch.pkg m m.2).G a ix (k+1) u a' y :=
      fun a' y hy => hcond.2 ▸ (ch.pkg m m.2).reads a ix (k+1) hcond.1 a' y hy
    have H := local_floor_energy (htt k hk) h hk (x := (⟨i, e⟩ : Sample U K R k)) hF hR hlev hmL (hη m a) hdk hV hv
      hstep.slope_ctl (rowScale_le hstep.scale_ctl) (hE m a hcond.1 hcond.2)
    rw [hthr m a hcond.1 hcond.2]
    exact H
  · simp [hT, hcond]

end TensorEngine.DyckTracking
