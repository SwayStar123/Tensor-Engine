/- Local soundness at step t of a linear op with a live parameter on an unchanged input, under
   `Pre.linearStepUpdate`: the init part from `Kinds/Linear.lean`; the change is `kf U x0`, of exact second moment
   `kf² u² n_in E ms(x0)` (`linear_ems` with the update's rows), and the engine's change rule (`Gen.linearDelta`, read
   through `delta_linear_eq`) puts the update's action `mu + gain + factor + x` in the shared channel. -/
import TensorEngine.AbsInt.Kinds.Linear
import TensorEngine.AbsInt.StepLocal
import TensorEngine.AbsInt.Pre.StepLinear

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}

/-- The linear change rule's channels on one input, for a use not under a route: the update's action
    `m + (gu + k) + x` is a shared term, and on an unchanged input it is the only term of any channel. -/
theorem linear_step_channels {op : OpInfo} (hk : op.kind = "linear") {ctx : Ctx} {st : String}
    (hst : structureOf op ctx.assumptions = pure st) {rk : Option RankSetting} (hrank : rankOf op ctx.assumptions = pure rk)
    {gu : Exp} (hug : linearUpdateGains op st rk = pure [gu]) {pg k : Exp}
    (hf : ctx.factor = some k)
    (hpg : ∀ d, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hpl : Plain op) {x σ m : Exp} {g dS dL dP dG : Option Exp} {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op [x] [dS] [dL] [dP] [dG] (some ⟨some σ, some m, g⟩) ctx).run {} = .ok ((tS, tL, tP, tG), de)) :
    (m.add (gu.add k)).add x ∈ tS ∧
      (dS = none → dL = none → dP = none → dG = none → tS = [(m.add (gu.add k)).add x] ∧ tL = [] ∧ tP = [] ∧
        tG = []) := by
  have hrows (dx : Option Exp) : dx = none ∨ st ≠ "flat" ∨ op.routedOutputSize = none :=
    .inr (.inr (OpInfo.routedOutputSize_of_no_support hpl))
  have e1 := delta_linear_eq op hk { ctx with channel := "shared" } st hst rk hrank [gu] hug pg k hf x σ (some m)
    g dS (fun d _ => hpg d) (hrows dS) [] [] (.inl hpl)
  have e2 := delta_linear_eq op hk { ctx with channel := "local" } st hst rk hrank [gu] hug pg k hf x σ none g dL
    (fun d _ => hpg d) (hrows dL) [] [] (.inl hpl)
  have e3 := delta_linear_eq op hk { ctx with channel := "prop" } st hst rk hrank [gu] hug pg k hf x σ none g dP
    (fun d _ => hpg d) (hrows dP) [] [] (.inl hpl)
  have e4 := delta_linear_eq op hk { ctx with channel := "prop_grown" } st hst rk hrank [gu] hug pg k hf x σ none
    g dG (fun d _ => hpg d) (hrows dG) [] [] (.inl hpl)
  simp [deltaChannels, e1, e2, e3, e4] at h
  obtain ⟨hts, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hts
  refine ⟨?_, ?_⟩
  · simp [linearUpdates, keep, sumOpt]
  · rintro rfl rfl rfl rfl
    cases g <;> simp [linearUpdates, linearInit, linearGrown, keep, sumOpt]

/-- The channels' scale is at least the shared channel's term. -/
theorem chanSum_ge_shared {c : DCert} {e : Exp} (h : c.chans.1 = some e) {N : ℝ} (hN : 0 ≤ N) :
    N ^ ((c.order : ℝ) * val A r e) ≤ chanSum A r c N := by
  rcases c with ⟨⟨a, b, c', e'⟩, _, _, _, _, _⟩
  simp only at h
  subst h
  simp only [chanSum, List.filterMap_cons, id, List.map_cons, List.sum_cons]
  exact le_add_of_nonneg_right (List.sum_nonneg fun y hy => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hy
    exact Real.rpow_nonneg hN _)

/-- A change certificate whose shared channel holds `e0`: a change within `[lo, hi] N^E`, `E ≤ 2 val e0`, lies
    within it, two-sided where `e0` is the only channel and `E = 2 val e0`. -/
theorem dconc_shared (hr : ∀ a, 0 ≤ r a) {μ : Measure Ω} {t : Tensor Ω} {tS tL tP tG : List Exp} {e0 : Exp}
    {E hi N0 : ℝ} {lo : Option ℝ} {st : List String} (hmem : e0 ∈ tS) (hE : E ≤ 2 * val A r e0)
    (hone : lo.isSome → tS = [e0] ∧ tL = [] ∧ tP = [] ∧ tG = [] ∧ E = 2 * val A r e0)
    (h : (∀ s ∈ st, asm s) → (∀ N : ℝ, 1 ≤ N → N0 ≤ N → Integrable (dmom 2 t N) μ) ∧
      Within hi lo N0 (fun N => N ^ E) fun N => ∫ ω, dmom 2 t N ω ∂μ) :
    DConc A r asm μ t ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ := by
  intro hasm
  obtain ⟨hint, hl0, hh⟩ := h hasm
  refine ⟨hint, hl0, fun N hN hN0 => ?_⟩
  obtain ⟨hu, hl⟩ := hh N hN hN0
  have hNp : 0 < N := by linarith
  refine ⟨hu.trans (mul_le_mul_of_nonneg_left ?_ (nonneg_of_mul_nonneg_left
    ((integral_nonneg fun ω => dmom_nonneg _ _ _ ω).trans hu) (Real.rpow_pos_of_pos hNp _))), fun l hlo => ?_⟩
  · obtain ⟨eS, heS⟩ : ∃ eS, maxList tS = some eS := Option.isSome_iff_exists.mp (by
      cases tS with
      | nil => simp at hmem
      | cons _ _ => rfl)
    refine (Real.rpow_le_rpow_of_exponent_le hN (hE.trans ?_)).trans (chanSum_ge_shared heS hNp.le)
    push_cast
    exact mul_le_mul_of_nonneg_left (val_le_maxList A r hr heS e0 hmem) (by norm_num)
  · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := hone (Option.isSome_iff_exists.mpr ⟨l, hlo⟩)
    simpa [chanSum, maxList] using hl l hlo

omit [MeasurableSpace Ω] in
/-- The change of a linear op whose weights move by `R`, on an unchanged input, is the op by `R`. -/
theorem linear_step_dmom (od n : ℝ → ℕ) (kf : ℝ → ℝ) (W R : ℝ → Ω → ℕ → ℕ → ℝ) (x : ℝ → Ω → ℕ → ℝ) (N : ℝ) :
    dmom 2 ⟨od, fun N ω => linearExec od n kf W N ω [x N ω], fun N ω => linearExec od n kf
      (fun N ω i l => W N ω i l + R N ω i l) N ω [x N ω]⟩ N = fun ω => ms (od N) (linearExec od n kf R N ω [x N ω]) :=
  funext fun ω => by
    simp only [dmom, ms, sq_abs]
    congr 1
    refine Finset.sum_congr rfl fun i hi => ?_
    simp only [linearExec, Finset.mem_range.mp hi, dite_true, Ops.linear_apply, List.headD_cons, add_mul,
      Finset.sum_add_distrib]
    ring

/-- **A linear op with a live parameter at step t**, on an unchanged input `x0` (`Pre.linearStepUpdate`): the change
    is `kf U x0`, with `E dmom₂ = kf² u² n_in E ms(x0)` exactly, of exponent `m + fan_in/2 + k + x`. The engine's rule
    gives the shared channel `m + gu + k + x` (`gu` the update gain of the declared structure, e.g. `fan_in/2` for
    "independent", `fan_in` for "aligned"), so the certificate is an upper bound when `val fan_in ≤ 2 val gu`
    (constant `b sHi kHi hi`, threshold `max N0 CΔ.N0`), loose by `N^(2 val gu − val fan_in)` in the second moment,
    and two-sided only when `two` (`2 val gu = val fan_in`: the "independent" structure; lower constant
    `a sLo kLo lo`) and the input's change certificate is unchanged (else other channels may dominate). U's rows are
    independent of `x0` (an independence model, not a gradient update `g x0ᵀ`: `linear_step_aligned_kindSound`),
    and the proof uses the precondition's `u²` bounds, not `d.MomentSat` / `d.CrossSat`. -/
theorem linear_step_kindSound (C CΔ : LinearConsts) (two : Bool) :
    StepKindSound "linear" (Pre.linearStepUpdate (Ω := Ω) C CΔ two) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, g, p, k, st, rk, gu, pg, kf, u, W, gauss, rfl, hpre, hvt, hp,
    hpn, hf, hord, -, hst, hrk, hug, hpg, hpl, hexec, hexT, hκΔ, ha, hsLo, hkLo, hrows, hgu, hgu2, hb⟩ - - cs c hcs hm
    hc
  obtain ⟨c0, f, ch, κ, rfl, h0, -, -, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (linear_init_kindSound C gauss A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  have : IsProbabilityMeasure μ := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, -, -, -, -, -, -, -, -, -, -, -, h, -⟩ := hpre
    exact h
  refine ⟨by simpa using hinit, ?_⟩
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hmem, hzero⟩ := linear_step_channels hkind hst hrk hug hf hpg hpl hdc
  show DConc A r asm μ ⟨od, fun N ω => n.exec N ω [t.v0 N ω], fun N ω => n.execT U N ω [t.vt N ω]⟩ _
  rw [hκΔ] at hk
  cases hk
  rw [hexec, hexT, hvt, hord]
  simp only [linearκ, List.map_cons, List.map_nil]
  set vf := val A r (fans n.op.op).1
  have hv0 : 2 * val A r ((m.add (gu.add k)).add c0.1.exp) =
      2 * val A r m + 2 * val A r gu + 2 * val A r k + 2 * val A r c0.1.exp := by simp; ring
  refine dconc_shared hr hmem (E := 2 * val A r m + vf + 2 * val A r k + 2 * val A r c0.1.exp)
    (by rw [hv0]; linarith) (fun h => ?_) fun hasm => ?_
  · split_ifs at h with h1 h2
    · obtain ⟨hS, hL, hP, hG⟩ : c0.2.chans.1 = none ∧ c0.2.chans.2.1 = none ∧ c0.2.chans.2.2.1 = none ∧
          c0.2.chans.2.2.2 = none := by
        simpa [DCert.changed, and_assoc] using
          StepNode.unchanged_of_twoSided (p := p) (by simp [StepNode.live, hp, hpn]) h1
      obtain ⟨h1, h2', h3, h4⟩ := hzero hS hL hP hG
      exact ⟨h1, h2', h3, h4, by rw [hv0]; linarith [hgu2 h2]⟩
    all_goals simp at h
  have hst0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  obtain ⟨hxint, hxhold⟩ := h0.1 hst0
  have hfr : ∀ N : ℝ, 1 ≤ N → max c0.1.N0 CΔ.N0 ≤ N →
      FreshRows μ t.dim od t.v0 (updateRows U p t.dim) u N :=
    fun N hN hN0 => ⟨fun l => memLp_entry (hxint N hN ((le_max_left _ _).trans hN0)) ((h0.2 hst0).2.2 N hN) l.2,
      hrows N hN⟩
  simp only [linear_step_dmom]
  refine ⟨fun N hN hN0 => (linear_ems (hfr N hN hN0)).1, Within.mul hxhold (fun N => kf N ^ 2 * u N ^ 2 * t.dim N)
    (fun N => N ^ (2 * val A r m) * N ^ vf * N ^ (2 * val A r k)) (b := CΔ.a * CΔ.sLo * CΔ.kLo) (le_max_left _ _)
    rfl (fun l hl => ?_) (fun _ => by positivity) fun N hN hN0 => ?_⟩
  · split_ifs at hl
    exact lo_map _ hl
  have hNp : 0 < N := by linarith
  have hbN := hb N hN ((le_max_right _ _).trans hN0)
  obtain ⟨hn, hup, hlo⟩ := linear_gain_bounds ha hsLo (by positivity) (by positivity) hbN
  exact ⟨((linear_ems (kf := kf) (hfr N hN hN0)).2 hbN.1 hn).trans (by ring), by
    rw [Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp], ems_nonneg _ _ _ _, by positivity, by positivity,
    hup, fun _ => hlo⟩

end TensorEngine.AbsInt
