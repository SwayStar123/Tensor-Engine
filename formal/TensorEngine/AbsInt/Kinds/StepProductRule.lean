/- The change rule's terms for the parameter-product kinds (`gain`, `lerp`, `shortconv`): in every channel the generated
   change rule (`GAIN_DELTA`, `LERP_DELTA`, `SHORTCONV_WINDOW`, `actingRoutes`) returns or emits a term at least each
   product term's scale (`Dom`), the facts `Kinds/StepProduct.lean` lands each term on. -/
import Mathlib.Data.List.Find
import Mathlib.Data.Nat.SuccPred
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Delta

namespace TensorEngine.AbsInt

open Rules Exp

/-! ### The change rule's terms -/

section rule

variable {A : Finset String} {r : String → ℝ} {op : OpInfo} {ctx : Ctx}

/-- A rule call that succeeds from any state, emitting only to `prop` / `prop_grown`, whose returned and emitted terms
    satisfy `D`. -/
def Lands (m : RuleM (List Exp)) (D : List Exp → Prop) : Prop :=
  ∀ s, ∃ L s' E, m.run s = .ok (L, s') ∧ s'.emits = s.emits ++ E ∧
      (∀ q ∈ E, q.1 = "prop" ∨ q.1 = "prop_grown") ∧
    D (L ++ E.map (·.2))

/-- Some term of `l` has scale at least `s + val z`. -/
def Dom (A : Finset String) (r : String → ℝ) (l : List Exp) (s : ℝ) (z : Exp) : Prop :=
  ∃ y ∈ l, s + val A r z ≤ val A r y

theorem Dom.mono {l l' : List Exp} (h : ∀ y ∈ l, y ∈ l') {s : ℝ} {z : Exp}
    (hd : Dom A r l s z) : Dom A r l' s z :=
  let ⟨y, hy, hle⟩ := hd
  ⟨y, h y hy, hle⟩

/-- Each channel's call `Lands` in its `D`: the four channels' terms together satisfy every `D`. -/
theorem deltaChannels_lands {xs : List Exp} {dS dL dP dG : List (Option Exp)} {p : Option ParamScales}
    {DS DL DP DG : List Exp → Prop}
        (hmono : ∀ D ∈ [DS, DL, DP, DG], ∀ l l', (∀ y ∈ l, y ∈ l') → D l → D l')
    (hS : Lands (delta op xs dS p { ctx with channel := "shared" }) DS)
    (hL : Lands (delta op xs dL (p.map fun q => { q with mu := none }) { ctx with channel := "local" }) DL)
    (hP : Lands (delta op xs dP (p.map fun q => { q with mu := none }) { ctx with channel := "prop" }) DP)
    (hG : Lands (delta op xs dG (p.map fun q => { q with mu := none }) { ctx with channel := "prop_grown" }) DG)
    {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op xs dS dL dP dG p ctx).run {} = .ok ((tS, tL, tP, tG), de)) :
    DS (tS ++ tL ++ tP ++ tG) ∧ DL (tS ++ tL ++ tP ++ tG) ∧ DP (tS ++ tL ++ tP ++ tG) ∧
      DG (tS ++ tL ++ tP ++ tG) := by
  obtain ⟨LS, s1, ES, hrS, h1, hES, hDS⟩ := hS {}
  obtain ⟨LL, s2, EL, hrL, h2, hEL, hDL⟩ := hL s1
  obtain ⟨LP, s3, EP, hrP, h3, hEP, hDP⟩ := hP s2
  obtain ⟨LG, s4, EG, hrG, h4, hEG, hDG⟩ := hG s3
  simp only [deltaChannels, StateT.run_bind, StateT.run_get, pure_bind] at h
  rw [hrS] at h
  simp only [bind, Except.bind] at h
  rw [hrL] at h
  simp only at h
  rw [hrP] at h
  simp only [hrG] at h
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := h
  rw [h4, h3, h2, h1]
  simp only [List.length_nil, List.drop_zero, List.nil_append]
  have hE : ∀ q ∈ ES ++ EL ++ EP ++ EG, q.1 = "prop" ∨ q.1 = "prop_grown" := by
    simp only [List.mem_append]
    rintro q ((((h | h) | h) | h))
    exacts [hES q h, hEL q h, hEP q h, hEG q h]
  have hF : ∀ q ∈ ES ++ EL ++ EP ++ EG, ∀ c, q.1 = c →
      q.2 ∈ ((ES ++ EL ++ EP ++ EG).filter (·.1 == c)).map (·.2) :=
    fun q hq c hc => List.mem_map.mpr ⟨q, List.mem_filter.mpr ⟨hq, by simp [hc]⟩, rfl⟩
  refine ⟨hmono DS (by simp) _ _ (fun y hy => ?_) hDS, hmono DL (by simp) _ _ (fun y hy => ?_) hDL,
    hmono DP (by simp) _ _ (fun y hy => ?_) hDP, hmono DG (by simp) _ _ (fun y hy => ?_) hDG⟩ <;>
  rcases List.mem_append.mp hy with hy | hy
  all_goals first
    | (simp [hy]; done)
    | obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy
      have hq' : q ∈ ES ++ EL ++ EP ++ EG := by simp [hq]
      rcases hE q hq' with h | h
      · exact List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (hF q hq' _ h)))
      · exact List.mem_append_right _ (List.mem_append_right _ (hF q hq' _ h))

/-- The update scale a channel's call sees: `m` in `shared`, none in the others (`deltaChannels` freezes them). -/
def chanMu (ch : String) (m : Exp) : Option Exp := if ch = "shared" then some m else none

/-- The terms a product by a parameter `(σ, m, m)` must have in a channel whose update is `mu` and input change `o`:
    the update on the input `x` (`mu + x`), and on a change `z` the init weights' `σ + z` and the grown weights'
    `m + z`. -/
def prodD (A : Finset String) (r : String → ℝ) (x σ m : Exp) (mu o : Option Exp) (l : List Exp) : Prop :=
  (∀ u ∈ mu.toList, Dom A r l (val A r u) x) ∧ ∀ z ∈ o.toList, Dom A r l (val A r σ) z ∧
      Dom A r l (val A r m) z

theorem prodD_mono {x σ m : Exp} {mu o : Option Exp} {l l' : List Exp} (h : ∀ y ∈ l, y ∈ l')
    (hd : prodD A r x σ m mu o l) : prodD A r x σ m mu o l' :=
  ⟨fun u hu => (hd.1 u hu).mono h, fun z hz => ⟨(hd.2 z hz).1.mono h, (hd.2 z hz).2.mono h⟩⟩

/-- A product's channels' terms (`prodD`) in each channel give them in the change rule's output. -/
theorem prod_dom {x σ m : Exp} (hl : ∀ ch, (ch = "shared" ∨ ch = "local" ∨ ch = "prop" ∨ ch = "prop_grown") →
      ∀ o, Lands (delta op [x] [o] (some ⟨some σ, chanMu ch m, some m⟩) { ctx with channel := ch })
        (prodD A r x σ m (chanMu ch m) o))
    {a b c e : Option Exp} {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op [x] [a] [b] [c] [e] (some ⟨some σ, some m, some m⟩) ctx).run {} =
      .ok ((tS, tL, tP, tG), de)) :
    Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) x ∧ ∀ z ∈ [a, b, c, e].filterMap id,
      Dom A r (tS ++ tL ++ tP ++ tG) (val A r σ) z ∧ Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) z := by
  obtain ⟨hS, hL, hP, hG⟩ := deltaChannels_lands (fun D hD l l' hl hDl => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hD
      rcases hD with rfl | rfl | rfl | rfl <;> exact prodD_mono hl hDl)
    (hl "shared" (by simp) a) (hl "local" (by simp) b) (hl "prop" (by simp) c) (hl "prop_grown" (by simp) e) h
  refine ⟨hS.1 m (by simp [chanMu]), fun z hz => ?_⟩
  simp only [List.mem_filterMap, List.mem_cons, List.not_mem_nil, or_false, id] at hz
  obtain ⟨o, ho | ho | ho | ho, rfl⟩ := hz <;> subst ho
  exacts [hS.2 _ (by simp), hL.2 _ (by simp), hP.2 _ (by simp), hG.2 _ (by simp)]

set_option maxHeartbeats 1000000 in
/-- `gain`'s change rule (`GAIN_DELTA`) in channel `ch`: the update on the input `μ + x` (shared), and for an input
    change `z` the init gain's `σ + z` and the grown gain's `m + z`, each a returned or emitted term. -/
theorem gain_lands (hk : op.kind = "gain") {ch : String}
    (hch : ch = "shared" ∨ ch = "local" ∨ ch = "prop" ∨ ch = "prop_grown") (x σ m : Exp) (o : Option Exp) :
    Lands (delta op [x] [o] (some ⟨some σ, chanMu ch m, some m⟩) { ctx with channel := ch })
      (prodD A r x σ m (chanMu ch m) o) := by
  intro s
  rcases hch with rfl | rfl | rfl | rfl <;> rcases o with _ | o <;>
  simp [prodD, chanMu, delta, hk, RuleSet.runDelta, eval, nth, need, evalArgs, claimComponents, presentEach,
    Claims.GAIN_DELTA, combinations, Claim.present, Claim.exponent, Claim.termValue, actOn, actingRoutes, route,
    emitAll, Env.var, emit, Dom]
  all_goals first
    | (refine ⟨_, _, rfl, [], ?_⟩; simp; done)
    | (refine ⟨_, _, rfl, _, rfl, ?_⟩; simp)

/-- `lerp`'s terms in a channel whose update is `mu` and input changes `oa`, `ob`: `mu + a`, `mu + b`; for a change
    `z` of `a` the terms `z`, `σ + z`, `m + z`, of `b` the terms `σ + z`, `m + z`. -/
def lerpD (A : Finset String) (r : String → ℝ) (xa xb σ m : Exp) (mu oa ob : Option Exp) (l : List Exp) : Prop :=
  (∀ u ∈ mu.toList, Dom A r l (val A r u) xa ∧ Dom A r l (val A r u) xb) ∧
    (∀ z ∈ oa.toList, Dom A r l 0 z ∧ Dom A r l (val A r σ) z ∧ Dom A r l (val A r m) z) ∧
    ∀ z ∈ ob.toList, Dom A r l (val A r σ) z ∧ Dom A r l (val A r m) z

theorem lerpD_mono {xa xb σ m : Exp} {mu oa ob : Option Exp} {l l' : List Exp} (h : ∀ y ∈ l, y ∈ l')
    (hd : lerpD A r xa xb σ m mu oa ob l) : lerpD A r xa xb σ m mu oa ob l' :=
  ⟨fun u hu => ⟨(hd.1 u hu).1.mono h, (hd.1 u hu).2.mono h⟩,
    fun z hz => ⟨(hd.2.1 z hz).1.mono h, (hd.2.1 z hz).2.1.mono h, (hd.2.1 z hz).2.2.mono h⟩,
    fun z hz => ⟨(hd.2.2 z hz).1.mono h, (hd.2.2 z hz).2.mono h⟩⟩

set_option maxHeartbeats 2000000 in
/-- `lerp`'s change rule (`LERP_DELTA`) in channel `ch`: the update on the inputs `μ + a`, `μ + b` (shared); for a
    change `z` of `a` the terms `z`, `σ + z`, `m + z`, of `b` the terms `σ + z`, `m + z`. -/
theorem lerp_lands (hk : op.kind = "lerp") {ch : String}
    (hch : ch = "shared" ∨ ch = "local" ∨ ch = "prop" ∨ ch = "prop_grown") (xa xb σ m : Exp)
        (oa ob : Option Exp) :
    Lands (delta op [xa, xb] [oa, ob] (some ⟨some σ, chanMu ch m, some m⟩) { ctx with channel := ch })
      (lerpD A r xa xb σ m (chanMu ch m) oa ob) := by
  intro s
  rcases hch with rfl | rfl | rfl | rfl <;> rcases oa with _ | oa <;> rcases ob with _ | ob <;>
  simp [lerpD, chanMu, delta, hk, RuleSet.runDelta, eval, nth, need, evalArgs, claimComponents, presentEach,
    Claims.LERP_DELTA, combinations, Claim.present, Claim.exponent, Claim.termValue, actOn, actingRoutes, route,
    emitAll, Env.var, emit, Dom]
  all_goals first
    | (refine ⟨_, _, rfl, [], ?_⟩; simp; done)
    | (refine ⟨_, _, rfl, _, rfl, ?_⟩; simp [or_and_right, exists_or]; try
        (rintro _ _ (⟨rfl, -⟩ | ⟨rfl, -⟩) <;> simp))

set_option maxHeartbeats 2000000 in
/-- `shortconv`'s change rule (`SHORTCONV_WINDOW` over the taps, `val kz ≥ 0`) in channel `ch`: the update on the
    input at least `μ + x` (shared), and for an input change `z` the init taps' at least `σ + z` and the grown taps'
    at least `m + z`, each a returned or emitted term. -/
theorem shortconv_lands (hk : op.kind = "shortconv") {kz : Exp} (hkz : op.kernel = some kz) (hkz0 : 0 ≤ val A r kz)
    {ch : String} (hch : ch = "shared" ∨ ch = "local" ∨ ch = "prop" ∨ ch = "prop_grown") (x σ m : Exp)
    (o : Option Exp) :
    Lands (delta op [x] [o] (some ⟨some σ, chanMu ch m, some m⟩) { ctx with channel := ch })
      (prodD A r x σ m (chanMu ch m) o) := by
  intro s
  have ho : ∀ o : Exp, optTerm [o] = pure (some o) := fun _ => rfl
  rcases hsh : o.bind (shareOf op ctx.assumptions) with _ | sh <;>
  by_cases hal : ctx.assumptions.activationAlignment = "aligned" <;>
  rcases hch with rfl | rfl | rfl | rfl <;> rcases o with _ | o <;>
  (try simp only [Option.bind_some] at hsh) <;>
  simp [prodD, chanMu, delta, hk, hkz, hsh, ho, hal, RuleSet.runDelta, eval, nth, need, evalArgs, claimTerms,
    Gen.shortconvDelta, Gen.shortconvInitOnChange, Gen.shortconvShare, Claims.SHORTCONV_WINDOW, combinations, Claim.exponent,
    Claim.termValue, actOn, actingRoutes, route, emitAll, Env.var, emit, Dom]
  all_goals first
    | (refine ⟨_, _, rfl, [], ?_⟩; simp [hkz0]; done)
    | (refine ⟨_, _, rfl, _, rfl, ?_⟩; simp [or_and_right, exists_or, hkz0]
       try (rintro _ _ (⟨rfl, -⟩ | ⟨rfl, -⟩) <;> simp))

/-- `gain`'s change rule's terms (`gain_lands`). -/
theorem gain_dom (hk : op.kind = "gain") {x σ m : Exp} {a b c e : Option Exp} {tS tL tP tG : List Exp}
    {de : Effects} (h : (deltaChannels op [x] [a] [b] [c] [e] (some ⟨some σ, some m, some m⟩) ctx).run {} =
      .ok ((tS, tL, tP, tG), de)) :
    Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) x ∧ ∀ z ∈ [a, b, c, e].filterMap id,
      Dom A r (tS ++ tL ++ tP ++ tG) (val A r σ) z ∧ Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) z :=
  prod_dom (fun _ hch o => gain_lands hk hch x σ m o) h

/-- `shortconv`'s change rule's terms (`shortconv_lands`). -/
theorem shortconv_dom (hk : op.kind = "shortconv") {kz : Exp} (hkz : op.kernel = some kz) (hkz0 : 0 ≤ val A r kz)
    {x σ m : Exp} {a b c e : Option Exp} {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op [x] [a] [b] [c] [e] (some ⟨some σ, some m, some m⟩) ctx).run {} =
      .ok ((tS, tL, tP, tG), de)) :
    Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) x ∧ ∀ z ∈ [a, b, c, e].filterMap id,
      Dom A r (tS ++ tL ++ tP ++ tG) (val A r σ) z ∧ Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) z :=
  prod_dom (fun _ hch o => shortconv_lands hk hkz hkz0 hch x σ m o) h

/-- `lerp`'s change rule's terms (`lerp_lands`). -/
theorem lerp_dom (hk : op.kind = "lerp") {xa xb σ m : Exp} {a1 a2 a3 a4 b1 b2 b3 b4 : Option Exp}
    {tS tL tP tG : List Exp} {de : Effects}
    (h : (deltaChannels op [xa, xb] [a1, b1] [a2, b2] [a3, b3] [a4, b4] (some ⟨some σ, some m, some m⟩) ctx).run
        {} =
      .ok ((tS, tL, tP, tG), de)) :
    (Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) xa ∧ Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) xb) ∧
      (∀ z ∈ [a1, a2, a3, a4].filterMap id, Dom A r (tS ++ tL ++ tP ++ tG) 0 z ∧
        Dom A r (tS ++ tL ++ tP ++ tG) (val A r σ) z ∧ Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) z) ∧
      ∀ z ∈ [b1, b2, b3, b4].filterMap id, Dom A r (tS ++ tL ++ tP ++ tG) (val A r σ) z ∧
        Dom A r (tS ++ tL ++ tP ++ tG) (val A r m) z := by
  obtain ⟨hS, hL, hP, hG⟩ := deltaChannels_lands (fun D hD l l' hl hDl => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hD
      rcases hD with rfl | rfl | rfl | rfl <;> exact lerpD_mono hl hDl)
    (lerp_lands (A := A) (r := r) hk (ch := "shared") (by simp) xa xb σ m a1 b1)
    (lerp_lands (A := A) (r := r) hk (ch := "local") (by simp) xa xb σ m a2 b2)
    (lerp_lands (A := A) (r := r) hk (ch := "prop") (by simp) xa xb σ m a3 b3)
    (lerp_lands (A := A) (r := r) hk (ch := "prop_grown") (by simp) xa xb σ m a4 b4) h
  refine ⟨hS.1 m (by simp [chanMu]), fun z hz => ?_, fun z hz => ?_⟩ <;>
  simp only [List.mem_filterMap, List.mem_cons, List.not_mem_nil, or_false, id] at hz <;>
  obtain ⟨o, ho | ho | ho | ho, rfl⟩ := hz <;> subst ho
  exacts [hS.2.1 _ (by simp), hL.2.1 _ (by simp), hP.2.1 _ (by simp), hG.2.1 _ (by simp), hS.2.2 _ (by simp),
    hL.2.2 _ (by simp), hP.2.2 _ (by simp), hG.2.2 _ (by simp)]

end rule

end TensorEngine.AbsInt
