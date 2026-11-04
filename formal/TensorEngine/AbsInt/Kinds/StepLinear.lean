/- Local soundness at step t of a linear op with a live parameter on an unchanged input, under
   `Pre.linearStepUpdate`: the init part from `Kinds/Linear.lean`; the change is `kf U x0`, of exact second moment
   `kf² u² n_in E ms(x0)` (`linear_ems` with the update's rows), and the engine's change rule (`Gen.linearDelta`, read
   through `delta_linear_eq`) puts the update's action `mu + gain + factor + x` in the shared channel. -/
import TensorEngine.AbsInt.Pre.StepLinear
import TensorEngine.AbsInt.Kinds.Linear
import TensorEngine.AbsInt.Kinds.StepShape

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}

/-- The linear change rule's channels on one input: the update's action `m + (gu + k) + x` is a shared term, and on
    an unchanged input it is the only term of any channel. -/
theorem linear_step_channels {op : OpInfo} (hk : op.kind = "linear") {ctx : Ctx} {st : String}
    (hst : structureOf op ctx.assumptions = pure st) {rk : Option Exp} (hrank : rankOf op ctx.assumptions = pure rk)
    {gu : Exp} (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure [gu]) {pg k : Exp}
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    {x σ m : Exp} {g dS dL dP dG : Option Exp} {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op [x] [dS] [dL] [dP] [dG] (some ⟨some σ, some m, g⟩) ctx).run {} = .ok ((tS, tL, tP, tG), de)) :
    (m.add (gu.add k)).add x ∈ tS ∧
      (dS = none → dL = none → dP = none → dG = none → tS = [(m.add (gu.add k)).add x] ∧ tL = [] ∧ tP = [] ∧
        tG = []) := by
  have e1 := delta_linear_eq op hk { ctx with channel := "shared" } st hst rk hrank [gu] hug pg k hf hpg x σ (some m)
    g dS [] []
  have e2 := delta_linear_eq op hk { ctx with channel := "local" } st hst rk hrank [gu] hug pg k hf hpg x σ none g dL
    [] []
  have e3 := delta_linear_eq op hk { ctx with channel := "prop" } st hst rk hrank [gu] hug pg k hf hpg x σ none g dP
    [] []
  have e4 := delta_linear_eq op hk { ctx with channel := "prop_grown" } st hst rk hrank [gu] hug pg k hf hpg x σ none
    g dG [] []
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
  rintro A r hr asm d n μ U ins od hkind ⟨j, t, σ, m, g, p, k, st, rk, gu, pg, kf, u, W, rfl, hpre, hvt, hp, hpn, hf,
    hord, -, hst, hrk, hug, hpg, hexec, hexT, hκΔ, ha, hsLo, hkLo, hrows, hgu, hgu2, hb⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, rfl, h0, -, -, he, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (linear_init_kindSound C A r hr asm n.toNode μ _ od hkind hpre) h0 he
  have : IsProbabilityMeasure μ := by
    obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, h, -⟩ := hpre
    exact h
  refine ⟨by simpa using hinit, ?_⟩
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hmem, hzero⟩ := linear_step_channels hkind hst hrk hug hf hpg hdc
  have hlive : n.live = some p := by simp [StepNode.live, hp, hpn]
  have hun : n.twoSided d [c0] = true → c0.2.changed = false := fun h => by
    cases hc0 : c0.2.changed
    · rfl
    · simp [StepNode.twoSided, hlive, hc0] at h
  set e0 := (m.add (gu.add k)).add c0.1.exp
  obtain ⟨eS, heS⟩ : ∃ eS, maxList tS = some eS := Option.isSome_iff_exists.mp (by
    cases tS with
    | nil => simp at hmem
    | cons _ _ => rfl)
  show DConc A r asm μ ⟨od, fun N ω => n.exec N ω [t.v0 N ω], fun N ω => n.execT U N ω [t.vt N ω]⟩ _
  rw [hexec, hexT, hvt, hκΔ, hord]
  simp only [linearStepκΔ, linearκ, List.map_cons, List.map_nil]
  set Y : ℝ → Ω → ℕ → ℝ := fun N ω => linearExec od t.dim kf (updateRows U p t.dim) N ω [t.v0 N ω]
  have hdm : ∀ N, dmom 2 ⟨od, fun N ω => linearExec od t.dim kf W N ω [t.v0 N ω], fun N ω => linearExec od t.dim kf
      (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) N ω [t.v0 N ω]⟩ N = fun ω => ms (od N) (Y N ω) :=
    fun N => funext fun ω => by
      simp only [dmom, ms, sq_abs, Y]
      congr 1
      refine Finset.sum_congr rfl fun i hi => ?_
      simp only [linearExec, Finset.mem_range.mp hi, dite_true, Ops.linear_apply, List.headD_cons, add_mul,
        Finset.sum_add_distrib]
      ring
  intro hasm
  obtain ⟨-, hxhold⟩ := h0 fun s hs => hasm s (by simp [List.mem_eraseDups, hs])
  refine ⟨fun N hN _ => by rw [hdm]; exact (linear_ems (hrows N hN)).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · split_ifs at hl with h1 h2
    obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    have := hxhold.1 l0 hl0
    positivity
  rw [max_le_iff] at hN0
  obtain ⟨hod, hnlo, hnhi, hslo, hshi, hklo, hkhi⟩ := hb N hN hN0.2
  obtain ⟨hxhi, hxlo⟩ := hxhold.2 N hN hN0.1
  have hNp : 0 < N := by linarith
  have hn : 0 < t.dim N := by
    have : (0 : ℝ) < t.dim N := lt_of_lt_of_le (by positivity) hnlo
    exact_mod_cast this
  have hE : ∫ ω, dmom 2 ⟨od, fun N ω => linearExec od t.dim kf W N ω [t.v0 N ω], fun N ω => linearExec od t.dim kf
      (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) N ω [t.v0 N ω]⟩ N ω ∂μ =
      kf N ^ 2 * u N ^ 2 * (t.dim N * ems μ t.dim t.v0 N) := by
    rw [hdm]
    exact (linear_ems (kf := kf) (hrows N hN)).2 hod hn
  rw [hE]
  set vf := val A r (fans n.op.op).1
  have hqx := ems_nonneg μ t.dim t.v0 N
  have hv0 : val A r e0 = val A r m + val A r gu + val A r k + val A r c0.1.exp := by simp [e0]; ring
  -- the executed change's scale `Q = N^(2k + 2m + f + 2x)`
  have hQ : N ^ (2 * val A r k) * N ^ (2 * val A r m) * N ^ vf * N ^ (2 * val A r c0.1.exp) =
      N ^ (2 * val A r k + 2 * val A r m + vf + 2 * val A r c0.1.exp) := by
    rw [Real.rpow_add hNp, Real.rpow_add hNp, Real.rpow_add hNp]
  have hQe : N ^ (2 * val A r k + 2 * val A r m + vf + 2 * val A r c0.1.exp) ≤ N ^ ((2 : ℕ) * val A r e0) :=
    Real.rpow_le_rpow_of_exponent_le hN (by push_cast; rw [hv0]; linarith)
  refine ⟨?_, fun l hl => ?_⟩
  · have h1 : kf N ^ 2 * u N ^ 2 ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.sHi * N ^ (2 * val A r m)) :=
      mul_le_mul hkhi hshi (sq_nonneg _) ((sq_nonneg _).trans hkhi)
    have h2 : (t.dim N : ℝ) * ems μ t.dim t.v0 N ≤ CΔ.b * N ^ vf * (c0.1.hi * N ^ (2 * val A r c0.1.exp)) :=
      mul_le_mul hnhi hxhi hqx ((Nat.cast_nonneg _).trans hnhi)
    have hup : kf N ^ 2 * u N ^ 2 * (t.dim N * ems μ t.dim t.v0 N) ≤ CΔ.b * CΔ.sHi * CΔ.kHi * c0.1.hi *
        N ^ (2 * val A r k + 2 * val A r m + vf + 2 * val A r c0.1.exp) := by
      rw [← hQ]
      calc _ ≤ CΔ.kHi * N ^ (2 * val A r k) * (CΔ.sHi * N ^ (2 * val A r m)) *
            (CΔ.b * N ^ vf * (c0.1.hi * N ^ (2 * val A r c0.1.exp))) :=
            mul_le_mul h1 h2 (mul_nonneg (Nat.cast_nonneg _) hqx)
              ((mul_nonneg (sq_nonneg _) (sq_nonneg _)).trans h1)
        _ = _ := by ring
    have hH : 0 ≤ CΔ.b * CΔ.sHi * CΔ.kHi * c0.1.hi :=
      nonneg_of_mul_nonneg_left ((by positivity : (0 : ℝ) ≤ kf N ^ 2 * u N ^ 2 * (t.dim N * ems μ t.dim t.v0 N)).trans
        hup) (Real.rpow_pos_of_pos hNp _)
    have hS : N ^ ((2 : ℕ) * val A r e0) ≤ N ^ ((2 : ℕ) * val A r eS) :=
      Real.rpow_le_rpow_of_exponent_le hN (mul_le_mul_of_nonneg_left (val_le_maxList A r hr heS e0 hmem)
        (by norm_num))
    refine hup.trans (mul_le_mul_of_nonneg_left (hQe.trans (hS.trans ?_)) hH)
    exact chanSum_ge_shared (A := A) (r := r) (c := ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, 0, none, 0,
      []⟩) heS hNp.le
  · split_ifs at hl with h1 h2
    obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    have hc0 := hun h1
    obtain ⟨hS, hL, hP, hG⟩ : c0.2.chans.1 = none ∧ c0.2.chans.2.1 = none ∧ c0.2.chans.2.2.1 = none ∧
        c0.2.chans.2.2.2 = none := by
      simpa [DCert.changed, and_assoc] using hc0
    obtain ⟨rfl, rfl, rfl, rfl⟩ := hzero hS hL hP hG
    have hcs : ∀ hi lo N0 st, chanSum A r ⟨(maxList [e0], maxList [], maxList [], maxList []), 2, hi, lo, N0, st⟩ N =
        N ^ (2 * val A r k + 2 * val A r m + vf + 2 * val A r c0.1.exp) := fun _ _ _ _ => by
      simp only [chanSum, maxList, List.foldl_nil, List.filterMap_cons, id, List.filterMap_nil, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      congr 1
      push_cast
      rw [hv0]
      linarith [hgu2 h2]
    rw [hcs, ← hQ]
    have hl0p := hxhold.1 l0 hl0
    have h1' : CΔ.kLo * N ^ (2 * val A r k) * (CΔ.sLo * N ^ (2 * val A r m)) ≤ kf N ^ 2 * u N ^ 2 :=
      mul_le_mul hklo hslo (by positivity) (sq_nonneg _)
    have h2' : CΔ.a * N ^ vf * (l0 * N ^ (2 * val A r c0.1.exp)) ≤ (t.dim N : ℝ) * ems μ t.dim t.v0 N :=
      mul_le_mul hnlo (hxlo l0 hl0) (by positivity) (Nat.cast_nonneg _)
    calc CΔ.a * CΔ.sLo * CΔ.kLo * l0 * (N ^ (2 * val A r k) * N ^ (2 * val A r m) * N ^ vf *
          N ^ (2 * val A r c0.1.exp))
        = CΔ.kLo * N ^ (2 * val A r k) * (CΔ.sLo * N ^ (2 * val A r m)) *
            (CΔ.a * N ^ vf * (l0 * N ^ (2 * val A r c0.1.exp))) := by ring
      _ ≤ _ := mul_le_mul h1' h2' (by positivity) (mul_nonneg (sq_nonneg _) (sq_nonneg _))

end TensorEngine.AbsInt
