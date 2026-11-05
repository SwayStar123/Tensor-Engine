/- Local soundness at step t of the parameter-product kinds (`gain`, `lerp`, `shortconv`) under `Pre/StepProduct.lean`:
   the init part from the kind's init transfer; the change is a sum of products of two factors (the init weights, the
   update, an input's init value or change), so per draw `ms(Σ_k a_k b_k) ≤ T Σ_k √ms4(a_k) √ms4(b_k)` (Cauchy–Schwarz
   over the T terms, then over the entries), and in expectation `≤ T Σ_k √E ms4(a_k) √E ms4(b_k)` (over the draw), each
   factor's fourth moment from the declaration (`U`), the precondition (`W0`), the input's change certificate at order
   4 or its init `m4e`. Each term's scale lands in a channel of the generated change rule (`GAIN_DELTA`, `LERP_DELTA`,
   `SHORTCONV_WINDOW`, routed by `actingRoutes`), the update-on-change terms `μ + Δ` under the rule's `grown + Δ`
   (grown = μ for a trainable parameter). -/
import TensorEngine.AbsInt.Kinds.StepAligned
import TensorEngine.AbsInt.Pre.StepProduct

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-! ### The change rule's terms -/

section rule

variable {A : Finset String} {r : String → ℝ} {op : OpInfo} {ctx : Ctx}

/-- A rule call that succeeds from any state, emitting only to `prop` / `prop_grown`, whose returned and emitted terms
    satisfy `D`. -/
def Lands (m : RuleM (List Exp)) (D : List Exp → Prop) : Prop :=
  ∀ s, ∃ L s' E, m.run s = .ok (L, s') ∧ s'.emits = s.emits ++ E ∧ (∀ q ∈ E, q.1 = "prop" ∨ q.1 = "prop_grown") ∧
    D (L ++ E.map (·.2))

/-- Some term of `l` has scale at least `s + val z`. -/
def Dom (A : Finset String) (r : String → ℝ) (l : List Exp) (s : ℝ) (z : Exp) : Prop :=
  ∃ y ∈ l, s + val A r z ≤ val A r y

theorem Dom.mono {l l' : List Exp} (h : ∀ y ∈ l, y ∈ l') {s : ℝ} {z : Exp} (hd : Dom A r l s z) : Dom A r l' s z :=
  let ⟨y, hy, hle⟩ := hd
  ⟨y, h y hy, hle⟩

/-- Each channel's call `Lands` in its `D`: the four channels' terms together satisfy every `D`. -/
theorem deltaChannels_lands {xs : List Exp} {dS dL dP dG : List (Option Exp)} {p : Option ParamScales}
    {DS DL DP DG : List Exp → Prop} (hmono : ∀ D ∈ [DS, DL, DP, DG], ∀ l l', (∀ y ∈ l, y ∈ l') → D l → D l')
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
  (∀ u ∈ mu.toList, Dom A r l (val A r u) x) ∧ ∀ z ∈ o.toList, Dom A r l (val A r σ) z ∧ Dom A r l (val A r m) z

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
    (hch : ch = "shared" ∨ ch = "local" ∨ ch = "prop" ∨ ch = "prop_grown") (xa xb σ m : Exp) (oa ob : Option Exp) :
    Lands (delta op [xa, xb] [oa, ob] (some ⟨some σ, chanMu ch m, some m⟩) { ctx with channel := ch })
      (lerpD A r xa xb σ m (chanMu ch m) oa ob) := by
  intro s
  rcases hch with rfl | rfl | rfl | rfl <;> rcases oa with _ | oa <;> rcases ob with _ | ob <;>
  simp [lerpD, chanMu, delta, hk, RuleSet.runDelta, eval, nth, need, evalArgs, claimComponents, presentEach,
    Claims.LERP_DELTA, combinations, Claim.present, Claim.exponent, Claim.termValue, actOn, actingRoutes, route,
    emitAll, Env.var, emit, Dom]
  all_goals first
    | (refine ⟨_, _, rfl, [], ?_⟩; simp; done)
    | (refine ⟨_, _, rfl, _, rfl, ?_⟩; simp [or_and_right, exists_or]; try (rintro _ _ (⟨rfl, -⟩ | ⟨rfl, -⟩) <;> simp))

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
  rcases hsh : shareOf op ctx.assumptions with _ | sh <;>
  by_cases hal : ctx.assumptions.activationAlignment = "aligned" <;>
  rcases hch with rfl | rfl | rfl | rfl <;> rcases o with _ | o <;>
  simp [prodD, chanMu, delta, hk, hkz, hsh, hal, RuleSet.runDelta, eval, nth, need, evalArgs, claimTerms,
    Gen.shortconvDelta, Gen.shortconvInitOnChange, Claims.SHORTCONV_WINDOW, combinations, Claim.exponent,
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
    (h : (deltaChannels op [xa, xb] [a1, b1] [a2, b2] [a3, b3] [a4, b4] (some ⟨some σ, some m, some m⟩) ctx).run {} =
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

/-! ### Products of factors -/

section analysis

/-- Cauchy–Schwarz over the entries: `ms(a ⊙ b) ≤ √ms4(a) √ms4(b)`. -/
theorem ms_mul_le (d : ℕ) (a b : ℕ → ℝ) : ms d (fun i => a i * b i) ≤ √(ms4 d a) * √(ms4 d b) := by
  have hA : 0 ≤ ∑ i ∈ Finset.range d, a i ^ 4 := Finset.sum_nonneg fun _ _ => by positivity
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range d) (fun i => a i ^ 2) (fun i => b i ^ 2)
  have h' : ∑ i ∈ Finset.range d, (a i * b i) ^ 2 ≤
      √(∑ i ∈ Finset.range d, a i ^ 4) * √(∑ i ∈ Finset.range d, b i ^ 4) := by
    rw [← Real.sqrt_mul hA]
    refine Real.le_sqrt_of_sq_le ?_
    simpa only [mul_pow, ← pow_mul] using h
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp only [ms, ms4, Nat.cast_zero, div_zero]
    positivity
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  rw [ms, ms4, ms4, Real.sqrt_div' _ hd'.le, Real.sqrt_div' _ hd'.le, div_mul_div_comm, Real.mul_self_sqrt hd'.le]
  exact div_le_div_of_nonneg_right h' hd'.le

/-- Cauchy–Schwarz over `T` terms: `ms(Σ_k f_k) ≤ T Σ_k ms(f_k)`. -/
theorem ms_sum_le {ι : Type*} (s : Finset ι) (d : ℕ) (f : ι → ℕ → ℝ) :
    ms d (fun i => ∑ k ∈ s, f k i) ≤ s.card * ∑ k ∈ s, ms d (f k) := by
  simp only [ms, ← Finset.sum_div]
  rw [Finset.sum_comm, ← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => sq_sum_le_card_mul_sum_sq) (Nat.cast_nonneg _)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Cauchy–Schwarz over the draw: `E[√X √Y] ≤ √(E X) √(E Y)`, the product integrable. -/
theorem integral_sqrt_mul_le {X Y : Ω → ℝ} (hX0 : ∀ ω, 0 ≤ X ω) (hY0 : ∀ ω, 0 ≤ Y ω) (hX : Integrable X μ)
    (hY : Integrable Y μ) :
    Integrable (fun ω => √(X ω) * √(Y ω)) μ ∧ ∫ ω, √(X ω) * √(Y ω) ∂μ ≤ √(∫ ω, X ω ∂μ) * √(∫ ω, Y ω ∂μ) := by
  have hm : ∀ {Z : Ω → ℝ}, Integrable Z μ → AEStronglyMeasurable (fun ω => √(Z ω)) μ := fun hZ =>
    Real.continuous_sqrt.comp_aestronglyMeasurable hZ.aestronglyMeasurable
  have hL : ∀ {Z : Ω → ℝ}, (∀ ω, 0 ≤ Z ω) → Integrable Z μ → MemLp (fun ω => √(Z ω)) 2 μ := fun hZ0 hZ =>
    (memLp_two_iff_integrable_sq (hm hZ)).mpr (hZ.congr (ae_of_all _ fun ω => (Real.sq_sqrt (hZ0 ω)).symm))
  refine ⟨((hX.add hY).div_const 2).mono' ((hm hX).mul (hm hY)) (ae_of_all _ fun ω => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), Pi.add_apply]
    nlinarith [sq_nonneg (√(X ω) - √(Y ω)), Real.sq_sqrt (hX0 ω), Real.sq_sqrt (hY0 ω)]
  have h := integral_mul_le_sqrt (fun ω => Real.sqrt_nonneg (X ω)) (fun ω => Real.sqrt_nonneg (Y ω)) (hL hX0 hX)
    (hL hY0 hY)
  simpa only [Real.sq_sqrt (hX0 _), Real.sq_sqrt (hY0 _)] using h

/-- A factor at one `N`: a draw-dependent vector of `d` entries, a.e.-measurable, with `ms4` integrable of
    expectation at most `F`. -/
def Fac (μ : Measure Ω) (d : ℕ) (a : Ω → ℕ → ℝ) (F : ℝ) : Prop :=
  (∀ i < d, AEStronglyMeasurable (fun ω => a ω i) μ) ∧ Integrable (fun ω => ms4 d (a ω)) μ ∧
    ∫ ω, ms4 d (a ω) ∂μ ≤ F

theorem aesm_sum_div {d : ℕ} {f : Ω → ℕ → ℝ} (h : ∀ i < d, AEStronglyMeasurable (fun ω => f ω i) μ) :
    AEStronglyMeasurable (fun ω => (∑ i ∈ Finset.range d, f ω i) / d) μ := by
  simp only [div_eq_mul_inv]
  exact (Finset.aestronglyMeasurable_fun_sum _ fun i hi => h i (Finset.mem_range.mp hi)).mul_const _

/-- **The product terms' bound.** A sum of `T` products of factors has
    `E ms(Σ_k a_k b_k) ≤ T Σ_k √F_ak √F_bk` (`ms_sum_le`, `ms_mul_le`, `integral_sqrt_mul_le`), integrable. -/
theorem terms_bound {ι : Type*} (s : Finset ι) {d : ℕ} {a b : ι → Ω → ℕ → ℝ} {Fa Fb : ι → ℝ}
    (h : ∀ k ∈ s, Fac μ d (a k) (Fa k) ∧ Fac μ d (b k) (Fb k)) :
    Integrable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ ∧
      ∫ ω, ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i) ∂μ ≤ s.card * ∑ k ∈ s, √(Fa k) * √(Fb k) := by
  have hc := fun k (hk : k ∈ s) => integral_sqrt_mul_le (fun ω => ms4_nonneg d (a k ω))
    (fun ω => ms4_nonneg d (b k ω)) (h k hk).1.2.1 (h k hk).2.2.1
  have hR : Integrable (fun ω => s.card * ∑ k ∈ s, √(ms4 d (a k ω)) * √(ms4 d (b k ω))) μ :=
    (integrable_finsetSum _ fun k hk => (hc k hk).1).const_mul _
  have hle : ∀ ω, ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i) ≤
      s.card * ∑ k ∈ s, √(ms4 d (a k ω)) * √(ms4 d (b k ω)) := fun ω =>
    (ms_sum_le s d fun k i => a k ω i * b k ω i).trans
      (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => ms_mul_le d _ _) (Nat.cast_nonneg _))
  have hm : AEStronglyMeasurable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ :=
    aesm_sum_div fun i hi => (Finset.aestronglyMeasurable_fun_sum _ fun k hk =>
      ((h k hk).1.1 i hi).mul ((h k hk).2.1 i hi)).pow 2
  have hI : Integrable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ :=
    hR.mono' hm (ae_of_all _ fun ω => by rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]; exact hle ω)
  refine ⟨hI, (integral_mono hI hR hle).trans ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun k hk => (hc k hk).1]
  refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k hk => (hc k hk).2.trans ?_) (Nat.cast_nonneg _)
  exact mul_le_mul (Real.sqrt_le_sqrt (h k hk).1.2.2) (Real.sqrt_le_sqrt (h k hk).2.2.2) (Real.sqrt_nonneg _)
    (Real.sqrt_nonneg _)

/-- A factor whose `ms4` is at most another's, entrywise a.e.-measurable. -/
theorem Fac.of_le {d d' : ℕ} {a b : Ω → ℕ → ℝ} {F : ℝ} (hb : Fac μ d' b F)
    (ha : ∀ i < d, AEStronglyMeasurable (fun ω => a ω i) μ) (hle : ∀ ω, ms4 d (a ω) ≤ ms4 d' (b ω)) :
    Fac μ d a F := by
  have hI : Integrable (fun ω => ms4 d (a ω)) μ := hb.2.1.mono' (aesm_sum_div fun i hi => (ha i hi).pow 4)
    (ae_of_all _ fun ω => by rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]; exact hle ω)
  exact ⟨ha, hI, (integral_mono hI hb.2.1 hle).trans hb.2.2⟩

omit [MeasurableSpace Ω] in
theorem ms4_neg (d : ℕ) (v : ℕ → ℝ) : ms4 d (fun i => -v i) = ms4 d v := by
  simp only [ms4, Even.neg_pow (by decide : Even 4)]

theorem Fac.neg {d : ℕ} {a : Ω → ℕ → ℝ} {F : ℝ} (h : Fac μ d a F) : Fac μ d (fun ω i => -a ω i) F :=
  ⟨fun i hi => (h.1 i hi).neg, by simpa only [ms4_neg] using h.2.1, by simpa only [ms4_neg] using h.2.2⟩

theorem fac_one [IsProbabilityMeasure μ] (d : ℕ) : Fac μ d (fun _ _ => 1) 1 := by
  have h : ms4 d (fun _ => (1 : ℝ)) ≤ 1 := by
    rcases Nat.eq_zero_or_pos d with rfl | hd
    · simp [ms4]
    · simp [ms4, (Nat.cast_pos.mpr hd).ne']
  refine ⟨fun _ _ => aestronglyMeasurable_const, integrable_const _, ?_⟩
  simpa using h

omit [MeasurableSpace Ω] in
/-- Weights of `m` entries broadcast over `P` copies keep their `ms4` (at most). -/
theorem ms4_bcast_le (P m : ℕ) (w : ℕ → ℝ) : ms4 (P * m) (fun i => w (i % m)) ≤ ms4 m w := by
  have key : ∑ i ∈ Finset.range (P * m), w (i % m) ^ 4 = P * ∑ l ∈ Finset.range m, w l ^ 4 := by
    rw [sum_range_mul, show (P : ℝ) * ∑ l ∈ Finset.range m, w l ^ 4 =
      ∑ _q ∈ Finset.range P, ∑ l ∈ Finset.range m, w l ^ 4 by simp]
    refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun l hl => ?_
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (Finset.mem_range.mp hl)]
  rcases Nat.eq_zero_or_pos P with rfl | hP
  · simpa [ms4] using ms4_nonneg m w
  rw [ms4, key, Nat.cast_mul, mul_div_mul_left _ _ (by positivity)]
  rfl

variable {A : Finset String} {r : String → ℝ} {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω}

/-- An input's init value as a factor: its certificate's effective entry fourth moment `M N^(4ξ)`. -/
theorem fac_init {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {c : Cert} (h : ConcF A r asm S μ d v c)
    (hasm : ∀ s ∈ c.stated, asm s) {M : ℝ} (hM : c.m4e = some M) {N : ℝ} (hN : 1 ≤ N) (hN0 : c.N0 ≤ N) :
    Fac μ (d N) (v N) (M * N ^ (4 * val A r c.exp)) := by
  obtain ⟨hint, hhold⟩ := h.1 hasm
  obtain ⟨hlaw, -, hmeas⟩ := h.2 hasm
  obtain ⟨hI, hle⟩ := (m4e_sound hint hhold hlaw).1 M hM N hN hN0
  exact ⟨fun i hi => ((measurable_pi_apply (⟨i, hi⟩ : Fin (d N))).comp (hmeas N hN)).aestronglyMeasurable, hI, hle⟩

omit [MeasurableSpace Ω] in
theorem dmom_four (t : Tensor Ω) (N : ℝ) (ω : Ω) : dmom 4 t N ω = ms4 (t.dim N) (fun i => t.vt N ω i - t.v0 N ω i) := by
  simp only [dmom, ms4, Even.pow_abs (by decide : Even 4)]

/-- An input's change as a factor: its change certificate at order 4 (`hi_Δ Σ_c N^(4 e_c)`), or zero beyond its
    threshold if unchanged. -/
theorem fac_change {t : Tensor Ω} {c : DCert} (h : DConc A r asm μ t c) (hord : c.changed → c.order = 4)
    (hasm : ∀ s ∈ c.stated, asm s) {N : ℝ} (hm : ∀ i < t.dim N, AEStronglyMeasurable (fun ω => t.vt N ω i) μ ∧
      AEStronglyMeasurable (fun ω => t.v0 N ω i) μ) (hN : 1 ≤ N) (hN0 : c.N0 ≤ N) :
    Fac μ (t.dim N) (fun ω i => t.vt N ω i - t.v0 N ω i)
      (c.hi * ((chanList c).map fun e => N ^ (4 * val A r e)).sum) := by
  obtain ⟨hint, -, hh⟩ := h hasm
  refine ⟨fun i hi => (hm i hi).1.sub (hm i hi).2, ?_⟩
  simp only [← dmom_four]
  cases hch : c.changed
  · have hle := (hh N hN hN0).1
    rw [chanSum_unchanged hch, mul_zero] at hle
    have h0 : dmom c.order t N =ᵐ[μ] 0 :=
      (integral_eq_zero_iff_of_nonneg (fun ω => dmom_nonneg _ _ _ ω) (hint N hN hN0)).mp
        (le_antisymm hle (integral_nonneg fun ω => dmom_nonneg _ _ _ ω))
    have h4 : dmom 4 t N =ᵐ[μ] 0 := by
      filter_upwards [h0] with ω hω using dmom_eq_zero hω four_pos
    have hnil : chanList c = [] := by
      rcases c with ⟨⟨a, b, c', e⟩, _, _, _, _, _⟩
      rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
        simp_all [DCert.changed, chanList]
    refine ⟨(integrable_zero _ _ μ).congr h4.symm, ?_⟩
    simp [integral_congr_ae h4, hnil]
  · have h4 := hord hch
    have hcs : chanSum A r c N = ((chanList c).map fun e => N ^ (4 * val A r e)).sum := by
      simp [chanSum, chanList, h4]
    rw [h4] at hint hh
    exact ⟨hint N hN hN0, hcs ▸ (hh N hN hN0).1⟩

/-- The square root of a sum of squares of nonnegative terms is at most their sum. -/
theorem sqrt_sum_sq_le : ∀ (L : List ℝ), (∀ x ∈ L, 0 ≤ x) → √((L.map (· ^ 2)).sum) ≤ L.sum
  | [], _ => by simp
  | x :: L, h => by
    have hx := h x (List.mem_cons_self ..)
    have hL : ∀ y ∈ L, 0 ≤ y := fun y hy => h y (List.mem_cons_of_mem _ hy)
    have hS : 0 ≤ L.sum := List.sum_nonneg hL
    have ih := (Real.sqrt_le_left hS).mp (sqrt_sum_sq_le L hL)
    simp only [List.map_cons, List.sum_cons]
    refine Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩

theorem rpow_four_eq {N : ℝ} (hN : 0 < N) (v : ℝ) : N ^ (4 * v) = (N ^ (2 * v)) ^ 2 := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
  ring_nf

/-- A factor of bound `C N^(4s)` times a change of bound `h Σ_e N^(4 e)`: `√·√· ≤ n √(C h) G` when every
    `N^(2(s + e)) ≤ G` (`n` the number of channels). -/
theorem sqrt_chan_le {C h s N G : ℝ} {L : List Exp} (hN : 1 ≤ N) (hC : 0 ≤ C)
    (hG : ∀ e ∈ L, N ^ (2 * (s + val A r e)) ≤ G) :
    √(C * N ^ (4 * s)) * √(h * (L.map fun e => N ^ (4 * val A r e)).sum) ≤ L.length * √(C * h) * G := by
  have hNp : 0 < N := by linarith
  have hsq : (L.map fun e => N ^ (4 * val A r e)) = (L.map fun e => N ^ (2 * val A r e)).map (· ^ 2) := by
    simp [Function.comp_def, rpow_four_eq hNp]
  have hs := sqrt_sum_sq_le (L.map fun e => N ^ (2 * val A r e)) fun x hx => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
    positivity
  have hsum : (L.map fun e => N ^ (2 * val A r e)).sum * N ^ (2 * s) ≤ L.length * G := by
    rw [← List.sum_map_mul_right]
    refine (List.sum_le_length_nsmul _ G fun x hx => ?_).trans (by simp)
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
    rw [← Real.rpow_add hNp]
    exact (le_of_eq (by ring_nf)).trans (hG e he)
  rw [hsq, Real.sqrt_mul' _ (List.sum_nonneg fun x hx => by
    obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
    positivity), rpow_four_eq hNp, Real.sqrt_mul hC, Real.sqrt_sq (by positivity), Real.sqrt_mul hC]
  calc √C * N ^ (2 * s) * (√h * √(((L.map fun e => N ^ (2 * val A r e)).map (· ^ 2)).sum))
      ≤ √C * N ^ (2 * s) * (√h * (L.map fun e => N ^ (2 * val A r e)).sum) := by gcongr
    _ = √C * √h * ((L.map fun e => N ^ (2 * val A r e)).sum * N ^ (2 * s)) := by ring
    _ ≤ √C * √h * (L.length * G) := by gcongr
    _ = _ := by ring

/-- Two factors of bounds `C N^(4s)`, `C' N^(4s')`: `√·√· ≤ √(C C') G` when `N^(2(s + s')) ≤ G`. -/
theorem sqrt_single_le {C C' s s' N G : ℝ} (hN : 1 ≤ N) (hC : 0 ≤ C) (hG : N ^ (2 * (s + s')) ≤ G) :
    √(C * N ^ (4 * s)) * √(C' * N ^ (4 * s')) ≤ √(C * C') * G := by
  have hNp : 0 < N := by linarith
  rw [rpow_four_eq hNp, rpow_four_eq hNp, Real.sqrt_mul hC, Real.sqrt_mul' _ (by positivity),
    Real.sqrt_sq (by positivity), Real.sqrt_sq (by positivity), Real.sqrt_mul hC]
  calc √C * N ^ (2 * s) * (√C' * N ^ (2 * s')) = √C * √C' * N ^ (2 * (s + s')) := by
        rw [mul_add, Real.rpow_add hNp]
        ring
    _ ≤ _ := by gcongr

theorem le_chanSum {c : DCert} {e : Exp} (he : e ∈ chanList c) {N : ℝ} (hN : 0 ≤ N) :
    N ^ ((c.order : ℝ) * val A r e) ≤ chanSum A r c N :=
  List.single_le_sum (fun x hx => by
    obtain ⟨e', -, rfl⟩ := List.mem_map.mp hx
    positivity) _ (List.mem_map_of_mem he)

/-- A term `y` of the change rule's channels has `N^(2y)` at most the order-2 certificate's channels' scale. -/
theorem rpow_le_chanSum_out (hr : ∀ a, 0 ≤ r a) {tS tL tP tG : List Exp} {y : Exp} (hy : y ∈ tS ++ tL ++ tP ++ tG)
    {N : ℝ} (hN : 1 ≤ N) (hi : ℝ) (lo : Option ℝ) (N0 : ℝ) (st : List String) :
    N ^ (2 * val A r y) ≤ chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N := by
  have key : ∀ t : List Exp, y ∈ t → (∀ mx, maxList t = some mx → mx ∈ chanList
      ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩) →
      N ^ (2 * val A r y) ≤ chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N :=
    fun t ht hmem => by
      obtain ⟨mx, hmx⟩ : ∃ mx, maxList t = some mx := by
        cases t with
        | nil => simp at ht
        | cons _ _ => exact ⟨_, rfl⟩
      refine (Real.rpow_le_rpow_of_exponent_le hN ?_).trans (by simpa using le_chanSum (hmem mx hmx) (by linarith))
      linarith [val_le_maxList A r hr hmx y ht]
  simp only [List.mem_append] at hy
  rcases hy with ((hy | hy) | hy) | hy <;> refine key _ hy fun mx hmx => ?_ <;> simp [chanList, hmx]

theorem Dom.le (hr : ∀ a, 0 ≤ r a) {tS tL tP tG : List Exp} {s : ℝ} {z : Exp} (hd : Dom A r (tS ++ tL ++ tP ++ tG) s z)
    {N : ℝ} (hN : 1 ≤ N) (hi : ℝ) (lo : Option ℝ) (N0 : ℝ) (st : List String) :
    N ^ (2 * (s + val A r z)) ≤
      chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N :=
  let ⟨_, hy, hle⟩ := hd
  (Real.rpow_le_rpow_of_exponent_le hN (by linarith)).trans (rpow_le_chanSum_out hr hy hN hi lo N0 st)

/-- The update's entries as a factor: their declared fourth moment `C4 N^(4m)`. -/
theorem fac_update {d : UpdateDecl} {U : Update Ω} (hU : d.MomentSat A r μ U) {p : String} {m : Exp} {C4 : ℝ}
    (hd4 : d.moment p 4 = some (m, C4)) {N : ℝ} (hN : 1 ≤ N)
    (hm : ∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ) :
    Fac μ (U.size p N) (U.val p N) (C4 * N ^ (4 * val A r m)) := by
  obtain ⟨hI, hle⟩ := hU p 4 m C4 hd4 N hN
  simp only [Even.pow_abs (by decide : Even 4), Nat.cast_ofNat] at hI hle
  exact ⟨fun j _ => hm j, hI, hle⟩

omit [MeasurableSpace Ω] in
/-- With no moment missing, a live parameter's update is declared at order `needs` with the engine's exponent. -/
theorem moment_of_missing {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} {p : String} {m : Exp}
    (hm : n.missing d cs = none) (hlive : n.live = some p) (hmu : n.op.p.bind (·.mu) = some m) :
    ∃ C, d.moment p n.needs = some (m, C) := by
  unfold StepNode.missing at hm
  split_ifs at hm
  rw [hlive] at hm
  simp only [Option.bind_some] at hm
  split at hm
  · rename_i e C he
    split_ifs at hm with h
    exact ⟨C, by rw [he, ← Option.some.inj (hmu.symm.trans h)]⟩
  · simp at hm

/-- An upper-only order-2 change certificate at the rule's channels, from the bound beyond its threshold. -/
theorem dconc_upper {t : Tensor Ω} {tS tL tP tG : List Exp} {hi N0 : ℝ} {st : List String}
    (h : (∀ s ∈ st, asm s) → ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Integrable (dmom 2 t N) μ ∧
      ∫ ω, dmom 2 t N ω ∂μ ≤
        hi * chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, none, N0, st⟩ N) :
    DConc A r asm μ t ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, none, N0, st⟩ := fun hasm =>
  ⟨fun N hN hN0 => (h hasm N hN hN0).1, fun _ hl => by simp at hl, fun N hN hN0 =>
    ⟨(h hasm N hN hN0).2, fun _ hl => by simp at hl⟩⟩

omit [MeasurableSpace Ω] in
theorem dmom_two (t : Tensor Ω) (N : ℝ) (ω : Ω) : dmom 2 t N ω = ms (t.dim N) (fun i => t.vt N ω i - t.v0 N ω i) := by
  simp only [dmom, ms, sq_abs]

/-- A factor's bound constant `C` in `C N^x` is nonnegative. -/
theorem Fac.const_nonneg {d : ℕ} {a : Ω → ℕ → ℝ} {C x N : ℝ} (h : Fac μ d a (C * N ^ x)) (hN : 0 < N) : 0 ≤ C :=
  nonneg_of_mul_nonneg_left ((integral_nonneg fun ω => ms4_nonneg d (a ω)).trans h.2.2) (Real.rpow_pos_of_pos hN _)

/-- Cauchy–Schwarz over `K` taps: `Σ_j √a_j ≤ K √F` when `Σ_j a_j ≤ K F`. -/
theorem sum_sqrt_le {K : ℕ} {a : ℕ → ℝ} (h0 : ∀ j, 0 ≤ a j) {F : ℝ}
    (hs : ∑ j ∈ Finset.range K, a j ≤ K * F) : ∑ j ∈ Finset.range K, √(a j) ≤ K * √F := by
  have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.range K) (f := fun j => √(a j))
  simp only [Finset.card_range, Real.sq_sqrt (h0 _)] at hcs
  calc ∑ j ∈ Finset.range K, √(a j) ≤ √(K * ∑ j ∈ Finset.range K, a j) :=
        Real.le_sqrt_of_sq_le hcs
    _ ≤ √(K * K * F) := Real.sqrt_le_sqrt (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left hs (Nat.cast_nonneg _))
    _ = K * √F := by rw [Real.sqrt_mul (by positivity), Real.sqrt_mul_self (Nat.cast_nonneg _)]

end analysis

/-! ### The short convolution's windows and taps (`shortconvWindowExec`'s layout) -/

section window

variable {B T Ch d : ℝ → ℕ} (ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)) (N : ℝ)

/-- A sum over the first `d N` entries read through the layout `ix` is the sum over the layout's index set. -/
theorem sum_range_ix (f : (Fin (B N) × Fin (T N)) × Fin (Ch N) → ℝ) :
    ∑ i ∈ Finset.range (d N), (if h : i < d N then f ((ix N).symm ⟨i, h⟩) else 0) = ∑ q, f q := by
  rw [Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta]
  exact (ix N).symm.sum_comp f

/-- Tap `j`'s weights `w (c K + j)` broadcast over the positions: the taps' `ms4`s sum to at most `K ms4(w)`. -/
theorem sum_ms4_taps_ix (K : ℕ) (w : ℕ → ℝ) :
    ∑ j ∈ Finset.range K, ms4 (d N) (fun i => if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j) else 0) ≤
      K * ms4 (Ch N * K) w := by
  have hd : d N = B N * T N * Ch N := by simpa [Fintype.card_prod] using (Fintype.card_congr (ix N)).symm
  have key : ∀ j, ∑ i ∈ Finset.range (d N), (if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j) else 0) ^ 4 =
      (B N * T N : ℕ) * ∑ c ∈ Finset.range (Ch N), w (c * K + j) ^ 4 := fun j => by
    have := sum_range_ix ix N fun q => w (q.2 * K + j) ^ 4
    simp only [apply_dite (· ^ 4), ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this ⊢
    rw [this, Fintype.sum_prod_type]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul,
      Fin.sum_univ_eq_sum_range (fun c => w (c * K + j) ^ 4)]
  have tot : ∑ j ∈ Finset.range K, ∑ c ∈ Finset.range (Ch N), w (c * K + j) ^ 4 =
      ∑ q ∈ Finset.range (Ch N * K), w q ^ 4 := by rw [Finset.sum_comm, sum_range_mul]
  have hL : ∑ j ∈ Finset.range K, ms4 (d N) (fun i => if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j)
      else 0) = (B N * T N : ℕ) * (∑ q ∈ Finset.range (Ch N * K), w q ^ 4) / d N := by
    simp only [ms4, ← Finset.sum_div, key, ← Finset.mul_sum, tot]
  have h0 : 0 ≤ K * ms4 (Ch N * K) w := mul_nonneg (Nat.cast_nonneg _) (ms4_nonneg _ _)
  rw [hL, hd]
  rcases Nat.eq_zero_or_pos (B N * T N) with hBT | hBT
  · simpa [hBT] using h0
  rcases Nat.eq_zero_or_pos (Ch N) with hC | hC
  · simp [hC, ms4]
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  apply le_of_eq
  have hBT' : (B N : ℝ) * T N ≠ 0 := by exact_mod_cast hBT.ne'
  have hK' : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  rw [ms4, Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, mul_div_mul_left _ _ hBT', mul_div_assoc',
    Nat.cast_mul, mul_comm (Ch N : ℝ), mul_div_mul_left _ _ hK']

/-- Tap `j`'s zero-padded window of `x` has `ms4` at most `x`'s (each position reads a distinct earlier one). -/
theorem ms4_window_le (j : ℕ) (x : ℕ → ℝ) :
    ms4 (d N) (fun i => if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 j
      else 0) ≤ ms4 (d N) x := by
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  have hx : ∑ l ∈ Finset.range (d N), x l ^ 4 =
      ∑ i ∈ Finset.range (d N), (if h : i < d N then x (ix N ((ix N).symm ⟨i, h⟩)) ^ 4 else 0) :=
    Finset.sum_congr rfl fun i hi => by simp [Finset.mem_range.mp hi]
  have hpow : ∀ i, (if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 j
      else 0) ^ 4 = if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 j ^ 4
      else 0 := fun i => by split_ifs <;> simp
  simp only [hpow]
  rw [hx, sum_range_ix ix N (fun q => shortconvWindow ix N x q.1 q.2 j ^ 4),
    sum_range_ix ix N (fun q => x (ix N q) ^ 4)]
  set φ : (Fin (B N) × Fin (T N)) × Fin (Ch N) → (Fin (B N) × Fin (T N)) × Fin (Ch N) := fun q =>
    ((q.1.1, ⟨q.1.2 - j, lt_of_le_of_lt (Nat.sub_le _ _) q.1.2.2⟩), q.2)
  have hw : ∀ q, shortconvWindow ix N x q.1 q.2 j ^ 4 = if j ≤ (q.1.2 : ℕ) then x (ix N (φ q)) ^ 4 else 0 := fun q => by
    simp only [shortconvWindow, φ]
    split_ifs <;> simp
  simp only [hw]
  rw [← Finset.sum_filter]
  calc _ = ∑ q ∈ (Finset.univ.filter fun q : (Fin (B N) × Fin (T N)) × Fin (Ch N) => j ≤ (q.1.2 : ℕ)).image φ,
        x (ix N q) ^ 4 := (Finset.sum_image (f := fun q => x (ix N q) ^ 4) fun q hq q' hq' h => by
          simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hq hq'
          simp only [φ, Prod.mk.injEq, Fin.mk.injEq] at h
          obtain ⟨⟨h1, h2⟩, h3⟩ := h
          exact Prod.ext (Prod.ext h1 (Fin.ext (by omega))) h3).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun q _ _ => by positivity

end window

/-! ### The kinds -/

section kinds

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-- A two-input step node's certificate (as `stepCertify_one`). -/
theorem stepCertify_two {d : UpdateDecl} {μ : Measure Ω} {n : StepNode Ω} {ja jb : ℕ} {ta tb : Tensor Ω}
    {cs : List StepCert} {c : StepCert}
    (hcs : List.Forall₂ (fun t c => StepConc A r asm S μ t.2 (.ok c)) [(ja, ta), (jb, tb)] cs)
    (hm : n.missing d cs = none) (hc : n.certify d cs = some c) :
    ∃ ca cb f ch k, cs = [ca, cb] ∧ StepConc A r asm S μ ta (.ok ca) ∧ StepConc A r asm S μ tb (.ok cb) ∧
      (ca.2.changed → ca.2.order = n.needs) ∧ (cb.2.changed → cb.2.order = n.needs) ∧
      n.rule.rule [ca.val, cb.val] = some (f, ch) ∧ n.fresh [ca.1, cb.1] = true ∧ n.κΔ d [ca, cb] = some k ∧
      c = (Cert.of f (n.κ [ca.1, cb.1]) (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
          (n.law [ca.1, cb.1]) (n.deps [ca.1, cb.1]),
        ⟨ch, n.order, k.1, if n.twoSided d [ca, cb] then k.2.1 else none, k.2.2,
          (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups⟩) := by
  obtain ⟨ca, cb, ha, hb, rfl⟩ : ∃ ca cb, StepConc A r asm S μ ta (.ok ca) ∧ StepConc A r asm S μ tb (.ok cb) ∧
      cs = [ca, cb] := by
    cases hcs with
    | cons h0 h1 => cases h1 with
      | cons h1 h2 => cases h2; exact ⟨_, _, h0, h1, rfl⟩
  have hord : ∀ c ∈ [ca, cb], c.2.changed → c.2.order = n.needs := fun c hc hch => by
    by_contra hne
    have : ([ca, cb].any fun c => c.2.changed && c.2.order != n.needs) = true :=
      List.any_eq_true.mpr ⟨c, hc, by simp [hch, hne]⟩
    simp [StepNode.missing, this] at hm
  unfold StepNode.certify at hc
  split at hc
  · rename_i hf
    obtain ⟨k, hk, hk'⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨⟨f, ch⟩, he, rfl⟩ := Option.map_eq_some_iff.mp hk'
    exact ⟨ca, cb, f, ch, k, rfl, ha, hb, hord ca (by simp), hord cb (by simp), he, hf, hk, rfl⟩
  · simp at hc

/-- Init part of a two-input step certificate from the kind's init transfer. -/
theorem step_init_two {n : StepNode Ω} {μ : Measure Ω} {ta tb : Tensor Ω} {od : ℝ → ℕ} {ca cb : StepCert} {f : Exp}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hloc : n.toNode.LocalSound A r asm S μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od)
    (ha : ConcF A r asm S μ ta.dim ta.v0 ca.1) (hb : ConcF A r asm S μ tb.dim tb.v0 cb.1)
    (hfr : n.fresh [ca.1, cb.1] = true) (he : n.rule.rule [ca.val, cb.val] = some (f, ch)) :
    ConcF A r asm S μ od (fun N ω => n.exec N ω [ta.v0 N ω, tb.v0 N ω])
      (Cert.of f (n.κ [ca.1, cb.1]) (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
        (n.law [ca.1, cb.1]) (n.deps [ca.1, cb.1])) := by
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule [ca.1.exp, cb.1.exp] = some f :=
    (changeNode_some he).1
  have h := hloc [ca.1, cb.1] _ (.cons ha (.cons hb .nil))
    (by simp only [Node.certify, Node.rule, List.map_cons, List.map_nil, hfr, ↓reduceIte]; rw [hf]; rfl)
  have hw : ∀ (hasm : ∀ s ∈ (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups, asm s),
      ∀ s ∈ (n.stated ++ [ca.1, cb.1].flatMap (·.stated)).eraseDups, asm s := fun hasm s hs => hasm s (by
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_eraseDups, List.mem_append] at hs ⊢
    tauto)
  exact ⟨fun hasm => h.1 (hw hasm), fun hasm => h.2 (hw hasm)⟩

/-- **`gain` at step t** (`Pre.gainStep`): the change `Δx w0 + x0 U + Δx U` (`GAIN_DELTA`'s three terms, the gain
    broadcast) has `E dmom₂ ≤ 3 (√(E ms4 w0) √(E dmom₄ Δx) + √(E ms4 U) √(E ms4 x0) + √(E ms4 U) √(E dmom₄ Δx))`,
    and each term's scale lies in a channel of the rule: `σ + Δ`, `μ + x`, `μ + Δ` under `grown + Δ` (grown = μ). Upper
    only: `3 (n √(Cw hi_Δ) + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem gain_step_kindSound (pre : Precond Ω) (Cw N0 : ℝ) : StepKindSound "gain" (Pre.gainStep pre Cw N0) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, msz, P, W0, rfl, hs, hpre, ⟨hprob, hp, hpn, hord, hneeds,
    hvt, hW⟩, rfl, hP, hexec, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  refine ⟨by simpa using step_init (hs A r hr asm S n.toNode μ _ _ hkind hpre) h0 hfr he, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 hord0
  rw [hκΔ] at hk
  obtain ⟨M, hM, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hdx, hdz⟩ := gain_dom (A := A) (r := r) hkind hdc
  have hlo : (if n.twoSided d [c0] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hasm0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  have hasmΔ : ∀ s ∈ c0.2.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_right _ _) s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨hNx, hNΔ⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm, hWm, hWi, hWb⟩ := hW N hN hNW
  have hNp : 0 < N := by linarith
  -- the four factors
  have FW : Fac μ (t.dim N) (fun ω i => W0 N ω (i % msz N)) (Cw * N ^ (4 * val A r σ)) :=
    Fac.of_le ⟨fun i _ => hWm i, hWi, hWb⟩ (fun i _ => hWm _) fun ω => hP N ▸ ms4_bcast_le _ _ _
  have FU : Fac μ (t.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have Fx := fac_init h0 hasm0 hM hN hNx
  have FΔ := fac_change hd0 hord0 hasmΔ (fun i hi => ⟨hvt _ (List.mem_singleton_self _) N i hi, Fx.1 i hi⟩) hN hNΔ
  have hid : dmom 2 ⟨t.dim, fun N ω => n.exec N ω ([(j, t)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(j, t)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (t.dim N) fun i =>
        ∑ k : Fin 3, (![fun ω i => W0 N ω (i % msz N), fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N)] k) ω i * (![fun ω i => t.vt N ω i - t.v0 N ω i, t.v0 N,
            fun ω i => t.vt N ω i - t.v0 N ω i] k) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, bcastGainExec, Ops.gainMul, List.map_cons, List.map_nil, List.headD_cons,
      Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
      Matrix.tail_cons]
    ring
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) Finset.univ (a := ![_, _, _]) (b := ![_, _, _])
    (Fa := ![Cw * N ^ (4 * val A r σ), C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m)])
    (Fb := ![_, M * N ^ (4 * val A r c0.1.exp), _]) fun k _ => by
      fin_cases k
      exacts [⟨FW, FΔ⟩, ⟨FU, Fx⟩, ⟨FU, FΔ⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    3 * (chanCount c0.2 * √(Cw * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
    max (max c0.1.N0 c0.2.N0) N0, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ N
  have hC4 := FU.const_nonneg hNp
  have b1 := sqrt_chan_le (h := c0.2.hi) (G := G) hN (FW.const_nonneg hNp) fun e he => (hdz e he).1.le hr hN _ _ _ _
  have b2 := sqrt_single_le (C' := M) (G := G) hN hC4 (hdx.le hr hN _ _ _ _)
  have b3 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hC4 fun e he => (hdz e he).2.le hr hN _ _ _ _
  simp only [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, chanCount, chanList]
  push_cast
  linarith [b1, b2, b3]

/-- **`lerp` at step t** (`Pre.lerpStep`): the change `Δa + w Δb − w Δa + U b − U a + U Δb − U Δa` (`LERP_DELTA`'s
    seven terms, `Ops.lerpMix` = `a + w (b − a)`) is bounded by `7 Σ_k √(E ms4 f_k) √(E ms4 g_k)` over its factors, each
    term's scale in a channel of the rule (`Δa`; `σ + Δ`; `μ + a`, `μ + b`; `μ + Δ` under `grown + Δ`). Upper only. -/
theorem lerp_step_kindSound (pre : Precond Ω) (Cw N0 : ℝ) : StepKindSound "lerp" (Pre.lerpStep pre Cw N0) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, σ, m, p, msz, P, W0, rfl, hs, hpre, ⟨hprob, hp, hpn,
    hord, hneeds, hvt, hW⟩, rfl, hdb, hP, hexec, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨ca, cb, f, ch, k, rfl, ha, hb, horda, hordb, he, hfr, hk, rfl⟩ := stepCertify_two hcs hm hc
  refine ⟨by simpa using step_init_two (hs A r hr asm S n.toNode μ _ _ hkind hpre) ha.1 hb.1 hfr he, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 horda hordb
  rw [hκΔ] at hk
  obtain ⟨Ma, hMa, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨Mb, hMb, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨⟨hxa, hxb⟩, hza, hzb⟩ := lerp_dom (A := A) (r := r) hkind hdc
  have hlo : (if n.twoSided d [ca, cb] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hsub : ∀ l ⊆ ([ca, cb].flatMap fun c => c.1.stated ++ c.2.stated), ∀ s ∈ l, asm s :=
    fun l hl s hs => hasm s (stated_sub hl s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨⟨hNxa, hNΔa⟩, hNxb, hNΔb⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm, hWm, hWi, hWb⟩ := hW N hN hNW
  have hNp : 0 < N := by linarith
  have hsa : ∀ s ∈ ca.1.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsΔa : ∀ s ∈ ca.2.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsb : ∀ s ∈ cb.1.stated, asm s := hsub _ fun s hs => by simp [hs]
  have hsΔb : ∀ s ∈ cb.2.stated, asm s := hsub _ fun s hs => by simp [hs]
  have Fa := fac_init ha.1 hsa hMa hN hNxa
  have Fb := fac_init hb.1 hsb hMb hN hNxb
  rw [hdb] at Fb
  have FΔa := fac_change ha.2 horda hsΔa (fun i hi => ⟨hvt (ja, ta) (by simp) N i hi, Fa.1 i hi⟩) hN hNΔa
  have FΔb := fac_change hb.2 hordb hsΔb (fun i hi => ⟨hvt (jb, tb) (by simp) N i hi,
    Fb.1 i (hdb ▸ hi)⟩) hN hNΔb
  rw [hdb] at FΔb
  have FW : Fac μ (ta.dim N) (fun ω i => W0 N ω (i % msz N)) (Cw * N ^ (4 * val A r σ)) :=
    Fac.of_le ⟨fun i _ => hWm i, hWi, hWb⟩ (fun i _ => hWm _) fun ω => hP N ▸ ms4_bcast_le _ _ _
  have FU : Fac μ (ta.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have F1 : Fac μ (ta.dim N) (fun _ _ => 1) (1 * N ^ (4 * (0 : ℝ))) := by simpa using fac_one (μ := μ) (ta.dim N)
  have hid : dmom 2 ⟨ta.dim, fun N ω => n.exec N ω ([(ja, ta), (jb, tb)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(ja, ta), (jb, tb)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (ta.dim N) fun i =>
        ∑ k : Fin 7, (![fun _ _ => 1, fun ω i => W0 N ω (i % msz N), fun ω i => W0 N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N), fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N), fun ω i => U.val p N ω (i % msz N)] k) ω i *
        (![fun ω i => ta.vt N ω i - ta.v0 N ω i, fun ω i => tb.vt N ω i - tb.v0 N ω i,
          fun ω i => -(ta.vt N ω i - ta.v0 N ω i), fun ω i => -ta.v0 N ω i, tb.v0 N,
          fun ω i => tb.vt N ω i - tb.v0 N ω i, fun ω i => -(ta.vt N ω i - ta.v0 N ω i)] k) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, lerpExec, bcast, Ops.lerpMix_real, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, Fin.sum_univ_seven, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.cons_val, Matrix.head_cons, Matrix.tail_cons]
    ring
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) Finset.univ (a := ![_, _, _, _, _, _, _]) (b := ![_, _, _, _, _, _, _])
    (Fa := ![1 * N ^ (4 * (0 : ℝ)), Cw * N ^ (4 * val A r σ), Cw * N ^ (4 * val A r σ), C4 * N ^ (4 * val A r m),
      C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m)])
    (Fb := ![_, _, _, Ma * N ^ (4 * val A r ca.1.exp), Mb * N ^ (4 * val A r cb.1.exp), _, _]) fun k _ => by
      fin_cases k
      exacts [⟨F1, FΔa⟩, ⟨FW, FΔb⟩, ⟨FW, FΔa.neg⟩, ⟨FU, Fa.neg⟩, ⟨FU, Fb⟩, ⟨FU, FΔb⟩, ⟨FU, FΔa.neg⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    7 * (chanCount ca.2 * √ca.2.hi + chanCount cb.2 * √(Cw * cb.2.hi) + chanCount ca.2 * √(Cw * ca.2.hi) +
      √(C4 * Ma) + √(C4 * Mb) + chanCount cb.2 * √(C4 * cb.2.hi) + chanCount ca.2 * √(C4 * ca.2.hi)), none,
    max (max (max ca.1.N0 ca.2.N0) (max cb.1.N0 cb.2.N0)) N0,
    (n.stated ++ [ca, cb].flatMap fun c => c.1.stated ++ c.2.stated).eraseDups⟩ N
  have hCw := FW.const_nonneg hNp
  have hC4 := FU.const_nonneg hNp
  have b1 := sqrt_chan_le (h := ca.2.hi) (G := G) hN zero_le_one fun e he => (hza e he).1.le hr hN _ _ _ _
  have b2 := sqrt_chan_le (h := cb.2.hi) (G := G) hN hCw fun e he => (hzb e he).1.le hr hN _ _ _ _
  have b3 := sqrt_chan_le (h := ca.2.hi) (G := G) hN hCw fun e he => (hza e he).2.1.le hr hN _ _ _ _
  have b4 := sqrt_single_le (C' := Ma) (G := G) hN hC4 (hxa.le hr hN _ _ _ _)
  have b5 := sqrt_single_le (C' := Mb) (G := G) hN hC4 (hxb.le hr hN _ _ _ _)
  have b6 := sqrt_chan_le (h := cb.2.hi) (G := G) hN hC4 fun e he => (hzb e he).2.le hr hN _ _ _ _
  have b7 := sqrt_chan_le (h := ca.2.hi) (G := G) hN hC4 fun e he => (hza e he).2.2.le hr hN _ _ _ _
  simp only [one_mul] at b1
  simp only [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_seven, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.cons_val, Matrix.head_cons, Matrix.tail_cons, chanCount, chanList, one_mul]
  push_cast
  linarith [b1, b2, b3, b4, b5, b6, b7]


/-- **`shortconv` at step t** (`Pre.shortconvStep`, `K ≤ CK` taps): the change `Σ_j (W0_j Δu_j + U_j u0_j +
    U_j Δu_j)` (`u_j` tap `j`'s zero-padded window of the input, `ms4` at most the input's) is bounded by `3K Σ_j` of
    the terms (Cauchy–Schwarz over the `3K` terms), then `Σ_j √E ms4(W0_j) ≤ K √(E ms4 W0)` (over the taps); each
    part's scale lies in a channel of the rule (`SHORTCONV_WINDOW`, `val kz ≥ 0`). Upper only:
    `3 CK² (n √(Cw hi_Δ) + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem shortconv_step_kindSound (pre : Precond Ω) (CK Cw N0 : ℝ) :
    StepKindSound "shortconv" (Pre.shortconvStep pre CK Cw N0) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, B, T, Ch, K, ix, kz, W0, rfl, hs, hpre, ⟨hprob, hp, hpn,
    hord, hneeds, hvt, hW⟩, rfl, hKC, hkz, hkz0, hexec, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  refine ⟨by simpa using step_init (hs A r hr asm S n.toNode μ _ _ hkind hpre) h0 hfr he, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 hord0
  rw [hκΔ] at hk
  obtain ⟨M, hM, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hdx, hdz⟩ := shortconv_dom (A := A) (r := r) hkind hkz hkz0 hdc
  have hlo : (if n.twoSided d [c0] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hasm0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  have hasmΔ : ∀ s ∈ c0.2.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_right _ _) s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨hNx, hNΔ⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm, hWm, hWi, hWb⟩ := hW N hN hNW
  have hNp : 0 < N := by linarith
  have Fx := fac_init h0 hasm0 hM hN hNx
  have FΔ := fac_change hd0 hord0 hasmΔ (fun i hi => ⟨hvt _ (List.mem_singleton_self _) N i hi, Fx.1 i hi⟩) hN hNΔ
  have FU := fac_update hU hd4 hN hUm
  rw [hsz] at FU
  set win : (Ω → ℕ → ℝ) → ℕ → Ω → ℕ → ℝ := fun x l ω i => if h : i < t.dim N then
    shortconvWindow ix N (x ω) ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 l else 0
  set tap : (Ω → ℕ → ℝ) → ℕ → Ω → ℕ → ℝ := fun w l ω i => if h : i < t.dim N then
    w ω (((ix N).symm ⟨i, h⟩).2 * K N + l) else 0
  -- a window keeps its input's bound; a tap's factor is bounded by its own `ms4`, the taps' sum by `K ms4`
  have Fwin : ∀ {x : Ω → ℕ → ℝ} {F : ℝ}, Fac μ (t.dim N) x F → ∀ l, Fac μ (t.dim N) (win x l) F := fun hx l =>
    Fac.of_le hx (fun i hi => by
      simp only [win, hi, dite_true, shortconvWindow]
      split_ifs
      · exact hx.1 _ (Fin.is_lt _)
      · exact aestronglyMeasurable_const) fun ω => ms4_window_le _ _ _ _
  have Ftap : ∀ (w : Ω → ℕ → ℝ) (F : ℝ), Fac μ (Ch N * K N) w F →
      (∀ l, AEStronglyMeasurable (fun ω => w ω l) μ) →
      (∀ l ∈ Finset.range (K N), Fac μ (t.dim N) (tap w l) (∫ ω, ms4 (t.dim N) (tap w l ω) ∂μ)) ∧
        ∑ l ∈ Finset.range (K N), ∫ ω, ms4 (t.dim N) (tap w l ω) ∂μ ≤ K N * F := fun w F hw hm => by
    have hsum : ∀ ω, ∑ l ∈ Finset.range (K N), ms4 (t.dim N) (tap w l ω) ≤ K N * ms4 (Ch N * K N) (w ω) :=
      fun ω => sum_ms4_taps_ix ix N _ _
    have hKI : Integrable (fun ω => K N * ms4 (Ch N * K N) (w ω)) μ := hw.2.1.const_mul _
    have htm : ∀ l, ∀ i < t.dim N, AEStronglyMeasurable (fun ω => tap w l ω i) μ := fun l i hi => by
      simpa only [tap, hi, dite_true] using hm _
    have hI : ∀ l ∈ Finset.range (K N), Integrable (fun ω => ms4 (t.dim N) (tap w l ω)) μ := fun l hl =>
      hKI.mono' (aesm_sum_div fun i hi => (htm l i hi).pow 4) (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]
        exact (Finset.single_le_sum (f := fun l => ms4 (t.dim N) (tap w l ω)) (fun l _ => ms4_nonneg _ _) hl).trans
          (hsum ω))
    refine ⟨fun l hl => ⟨htm l, hI l hl, le_rfl⟩, ?_⟩
    rw [← integral_finsetSum _ hI]
    refine (integral_mono (integrable_finsetSum _ hI) hKI hsum).trans ?_
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left hw.2.2 (Nat.cast_nonneg _)
  obtain ⟨FWt, hWs⟩ := Ftap (W0 N) _ ⟨fun i _ => hWm i, hWi, hWb⟩ hWm
  obtain ⟨FUt, hUs⟩ := Ftap (U.val p N) _ FU hUm
  set Δ : Ω → ℕ → ℝ := fun ω i => t.vt N ω i - t.v0 N ω i
  have hid : dmom 2 ⟨t.dim, fun N ω => n.exec N ω ([(j, t)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(j, t)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (t.dim N) fun i =>
        ∑ k ∈ (Finset.univ : Finset (Fin 3)) ×ˢ Finset.range (K N),
          (![tap (W0 N), tap (U.val p N), tap (U.val p N)] k.1 k.2) ω i *
            (![win Δ, win (t.v0 N), win Δ] k.1 k.2) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    by_cases hi : i < t.dim N
    · simp only [hexec, hexT, shortconvWindowExec, rows, List.map_cons, List.map_nil, List.headD_cons, hi,
        dite_true, Finset.sum_product, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, win, tap, Δ, ← Finset.sum_add_distrib]
      rw [Fin.sum_univ_eq_sum_range (fun l => (W0 N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l) +
          U.val p N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l)) * shortconvWindow ix N (t.vt N ω) ((ix N).symm ⟨i, hi⟩).1
            ((ix N).symm ⟨i, hi⟩).2 l),
        Fin.sum_univ_eq_sum_range (fun l => W0 N ω (↑((ix N).symm ⟨i, hi⟩).2 * K N + l) *
          shortconvWindow ix N (t.v0 N ω) ((ix N).symm ⟨i, hi⟩).1 ((ix N).symm ⟨i, hi⟩).2 l),
        ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [shortconvWindow]
      split_ifs <;> ring
    · simp only [hexec, hexT, shortconvWindowExec, hi, dite_false, sub_self]
      refine (Finset.sum_eq_zero fun k _ => ?_).symm
      obtain ⟨q, l⟩ := k
      fin_cases q <;> simp [win, tap, hi]
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) ((Finset.univ : Finset (Fin 3)) ×ˢ Finset.range (K N))
    (a := fun k => ![tap (W0 N), tap (U.val p N), tap (U.val p N)] k.1 k.2)
    (b := fun k => ![win Δ, win (t.v0 N), win Δ] k.1 k.2)
    (Fa := fun k => ![fun l => ∫ ω, ms4 (t.dim N) (tap (W0 N) l ω) ∂μ,
      fun l => ∫ ω, ms4 (t.dim N) (tap (U.val p N) l ω) ∂μ, fun l => ∫ ω, ms4 (t.dim N) (tap (U.val p N) l ω) ∂μ]
        k.1 k.2)
    (Fb := fun k => ![c0.2.hi * ((chanList c0.2).map fun e => N ^ (4 * val A r e)).sum,
      M * N ^ (4 * val A r c0.1.exp), c0.2.hi * ((chanList c0.2).map fun e => N ^ (4 * val A r e)).sum] k.1)
    fun k hk => by
      obtain ⟨q, l⟩ := k
      have hl := (Finset.mem_product.mp hk).2
      fin_cases q
      exacts [⟨FWt l hl, Fwin FΔ l⟩, ⟨FUt l hl, Fwin Fx l⟩, ⟨FUt l hl, Fwin FΔ l⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    3 * CK ^ 2 * (chanCount c0.2 * √(Cw * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
    max (max c0.1.N0 c0.2.N0) N0, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ N
  have hC4 := FU.const_nonneg hNp
  have hCw := Fac.const_nonneg ⟨fun i _ => hWm i, hWi, hWb⟩ hNp
  have b1 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hCw fun e he => (hdz e he).1.le hr hN _ _ _ _
  have b2 := sqrt_single_le (C' := M) (G := G) hN hC4 (hdx.le hr hN _ _ _ _)
  have b3 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hC4 fun e he => (hdz e he).2.le hr hN _ _ _ _
  have sW := sum_sqrt_le (fun l => integral_nonneg fun ω => ms4_nonneg _ _) hWs
  have sU := sum_sqrt_le (fun l => integral_nonneg fun ω => ms4_nonneg _ _) hUs
  simp only [Finset.card_product, Finset.card_univ, Fintype.card_fin, Finset.card_range, Finset.sum_product,
    Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons, ← Finset.sum_mul]
  have hK : (0 : ℝ) ≤ K N := Nat.cast_nonneg _
  have hG : 0 ≤ G := chanSum_nonneg _ hNp.le
  have hKK : (K N : ℝ) * K N ≤ CK ^ 2 := by nlinarith [hKC N]
  have e1 := mul_le_mul_of_nonneg_right sW (Real.sqrt_nonneg (c0.2.hi * ((chanList c0.2).map fun e =>
    N ^ (4 * val A r e)).sum))
  have e2 := mul_le_mul_of_nonneg_right sU (Real.sqrt_nonneg (M * N ^ (4 * val A r c0.1.exp)))
  have e3 := mul_le_mul_of_nonneg_right sU (Real.sqrt_nonneg (c0.2.hi * ((chanList c0.2).map fun e =>
    N ^ (4 * val A r e)).sum))
  simp only [chanCount, chanList] at b1 b3 e1 e3 ⊢
  push_cast
  have hX : 0 ≤ ((List.filterMap id [c0.2.chans.1, c0.2.chans.2.1, c0.2.chans.2.2.1, c0.2.chans.2.2.2]).length *
      √(Cw * c0.2.hi) + √(C4 * M) + (List.filterMap id [c0.2.chans.1, c0.2.chans.2.1, c0.2.chans.2.2.1,
        c0.2.chans.2.2.2]).length * √(C4 * c0.2.hi)) * G := by positivity
  have f1 := mul_le_mul_of_nonneg_left b1 hK
  have f2 := mul_le_mul_of_nonneg_left b2 hK
  have f3 := mul_le_mul_of_nonneg_left b3 hK
  nlinarith [f1, f2, f3, e1, e2, e3, mul_le_mul_of_nonneg_right hKK hX]

end kinds

/-! ### Non-vacuity -/

section witness

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-- A node whose executed op is zero on its inputs, with constants `(0, none, 1)` and no law, is locally sound. -/
theorem localSound_zero {μ : Measure Ω} {n : Node Ω} {ins : Inputs Ω} {od : ℝ → ℕ}
    (hκ : n.κ = fun _ => (0, none, 1)) (hlaw : n.law = fun _ => {})
    (h0 : ∀ N ω i, n.exec N ω (ins.vals.map (· N ω)) i = 0) :
    n.LocalSound A r asm S μ ins od := by
  intro cs c _ hc
  unfold Node.certify at hc
  split at hc
  · obtain ⟨e, -, rfl⟩ := Option.map_eq_some_iff.mp hc
    have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun _ _ _ => 0 := funext fun N => funext fun ω =>
      funext (h0 N ω)
    rw [hout]
    refine ⟨fun _ => ⟨fun N _ => by simp [ms], fun l hl => by simp [Cert.of, hκ] at hl, fun N _ _ =>
      ⟨by simp [ems, ms, Cert.of, hκ], fun l hl => by simp [Cert.of, hκ] at hl⟩⟩, fun _ => ⟨?_, ?_,
      fun _ _ => measurable_const⟩⟩
    · simpa [Cert.of, hlaw] using lawHolds_unknown μ od (fun _ _ _ => (0 : ℝ)) _ _
    · cases n.deps cs with
      | none => trivial
      | some D => exact depsHold_const S od D fun _ _ => 0
  · simp at hc

/-- The witness init precondition: the executed op zero on the inputs, constants `(0, none, 1)`, no law. -/
def zeroPre : Precond Ω := fun _ _ _ _ n _ ins _ => n.κ = (fun _ => (0, none, 1)) ∧ n.law = (fun _ => {}) ∧
  ∀ N ω i, n.exec N ω (ins.vals.map (· N ω)) i = 0

theorem zeroPre_kindSound (kind : String) : KindSound kind (zeroPre (Ω := Ω)) :=
  fun _ _ _ _ _ _ _ _ _ _ ⟨hκ, hlaw, h0⟩ => localSound_zero hκ hlaw h0

/-- The witness input: one entry, `0` at init, `1` at step t. -/
abbrev unitStep4 : Tensor Ω := ⟨fun _ => 1, fun _ _ _ => 0, fun _ _ _ => 1⟩

/-- Its certificate: init exponent `1` (upper `1`, entry fourth moment `0`), a function of no draw; a changed
    shared channel of exponent `1` at order 4. -/
def unitStepCert4 : StepCert :=
  (⟨one, 1, none, 1, [], { m4 := some 0 }, some []⟩, ⟨(some one, none, none, none), 4, 1, none, 1, []⟩)

theorem unitStep4_conc (μ : Measure Ω) [IsProbabilityMeasure μ] :
    StepConc A r asm S μ unitStep4 (.ok unitStepCert4) := by
  refine ⟨⟨fun _ => ⟨fun _ _ => by simp [ms], ⟨fun _ h => by simp [unitStepCert4] at h,
    fun N _ _ => ⟨by simp [ems, ms, unitStepCert4], fun _ h => by simp [unitStepCert4] at h⟩⟩⟩,
    fun _ => ⟨⟨fun M hM N _ _ => ?_, fun _ h => by simp [unitStepCert4] at h⟩, depsHold_const S _ [] fun _ _ => 0,
      fun _ _ => measurable_const (a := fun _ => (0 : ℝ))⟩⟩,
    fun _ => ⟨fun N _ _ => ?_, fun l h => by simp [unitStepCert4] at h, fun N _ _ => ⟨?_, fun l h => by
      simp [unitStepCert4] at h⟩⟩⟩
  · simp only [unitStepCert4, Option.some.injEq] at hM
    subst hM
    simp [ms4]
  · rw [show dmom unitStepCert4.2.order unitStep4 N = fun _ : Ω => (1 : ℝ) from funext fun _ => by
      simp [dmom, unitStepCert4]]
    exact integrable_const _
  · simp [dmom, unitStepCert4, chanSum]

/-- The witness declaration: parameter `w`'s update has fourth moment `N^(4 · (-1))` (exponent `width (-1)`). -/
def wDecl : UpdateDecl := ⟨fun p k => if p = "w" ∧ k = 4 then some (Mlp2.width (-1), 1) else none, fun _ _ => none⟩

/-- The witness update: one entry `N^(-1)` for each parameter. -/
noncomputable def wUpdate : Update Ω := ⟨fun _ _ => 1, fun _ N _ _ => N ^ (-1 : ℝ)⟩

theorem wUpdate_sat (μ : Measure Ω) [IsProbabilityMeasure μ] : wDecl.MomentSat wA wr μ (wUpdate (Ω := Ω)) := by
  intro p k e C h N hN
  simp only [wDecl] at h
  split_ifs at h with hp
  obtain ⟨rfl, rfl⟩ := hp
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  have hv : val wA wr (Mlp2.width (-1)) = -1 := by rw [val_width]; norm_num
  simp only [wUpdate, Finset.range_one, Finset.sum_singleton, Nat.cast_one, div_one, integral_const, hv,
    abs_of_nonneg (Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) _), smul_eq_mul, probReal_univ, one_mul]
  refine ⟨integrable_const _, ?_⟩
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

/-- The witness gain node: parameter `w` of scales `(1, width (-1), width (-1))`, one entry of init weight 1. -/
noncomputable def gainWNode : StepNode Ω where
  op := ⟨{ kind := "gain", paramName := some "w" }, [0], some ⟨some one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := bcastGainExec (fun _ => 1) fun _ _ _ => 1
  κ := fun _ => (0, none, 1)
  law := fun _ => {}
  execT := fun U => bcastGainExec (fun _ => 1) fun N ω l => 1 + U.val "w" N ω l
  order := 2
  needs := 4
  κΔ := gainκΔ "w" 1 1

/-- `gainStep` holds on the growing ray with a changed input and an update of exponent `width (-1)` with its
    declared moments, no moment missing and a certificate. -/
theorem gain_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω)
    [IsProbabilityMeasure μ] :
    Pre.gainStep zeroPre 1 1 wA wr asm S wDecl gainWNode μ wUpdate [(0, unitStep4)] (unitStep4 (Ω := Ω)).dim ∧
      wDecl.MomentSat wA wr μ (wUpdate (Ω := Ω)) ∧ unitStepCert4.2.changed ∧
      StepConc wA wr asm S μ unitStep4 (.ok unitStepCert4) ∧ (gainWNode (Ω := Ω)).missing wDecl [unitStepCert4] = none ∧
      ((gainWNode (Ω := Ω)).certify wDecl [unitStepCert4]).isSome := by
  refine ⟨⟨0, unitStep4, one, Mlp2.width (-1), "w", fun _ => 1, fun _ => 1, fun _ _ _ => 1, rfl,
    zeroPre_kindSound "gain", ⟨rfl, rfl, fun N ω i => by simp [gainWNode, bcastGainExec, Ops.gainMul]⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by simp at ht; subst ht; exact aestronglyMeasurable_const,
      fun N hN _ => ⟨rfl, fun _ => aestronglyMeasurable_const, fun _ => aestronglyMeasurable_const,
        integrable_const _, by simp [ms4]⟩⟩, rfl, fun _ => by simp, rfl, rfl, rfl⟩,
    wUpdate_sat μ, rfl, unitStep4_conc μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, gainWNode, unitStepCert4, DCert.changed, wDecl]
  · have hr : ((changeNode { kind := "gain", paramName := some "w" } [0] (some ⟨some one, some (Mlp2.width (-1)),
        some (Mlp2.width (-1))⟩) {}).rule [unitStepCert4.val]).isSome := by decide
    simp [StepNode.certify, StepNode.rule, gainWNode, gainκΔ, Cert.m4e, wDecl, unitStepCert4, Node.fresh,
      FOp.fresh, FOp.src, drawOf, drawTable]
    exact hr

/-- The witness lerp node: as `gainWNode`, two inputs. -/
noncomputable def lerpWNode : StepNode Ω where
  op := ⟨{ kind := "lerp", paramName := some "w" }, [0, 1], some ⟨some one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := lerpExec (bcast (fun _ => 1) fun _ _ _ => 1)
  κ := fun _ => (0, none, 1)
  law := fun _ => {}
  execT := fun U => lerpExec (bcast (fun _ => 1) fun N ω l => 1 + U.val "w" N ω l)
  order := 2
  needs := 4
  κΔ := lerpκΔ "w" 1 1

/-- `lerpStep` holds as `gain_step_witness`, both inputs changed. -/
theorem lerp_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω)
    [IsProbabilityMeasure μ] :
    Pre.lerpStep zeroPre 1 1 wA wr asm S wDecl lerpWNode μ wUpdate [(0, unitStep4), (1, unitStep4)]
        (unitStep4 (Ω := Ω)).dim ∧
      wDecl.MomentSat wA wr μ (wUpdate (Ω := Ω)) ∧ unitStepCert4.2.changed ∧
      StepConc wA wr asm S μ unitStep4 (.ok unitStepCert4) ∧
      (lerpWNode (Ω := Ω)).missing wDecl [unitStepCert4, unitStepCert4] = none ∧
      ((lerpWNode (Ω := Ω)).certify wDecl [unitStepCert4, unitStepCert4]).isSome := by
  refine ⟨⟨0, unitStep4, 1, unitStep4, one, Mlp2.width (-1), "w", fun _ => 1, fun _ => 1, fun _ _ _ => 1, rfl,
    zeroPre_kindSound "lerp", ⟨rfl, rfl, fun N ω i => by simp [lerpWNode, lerpExec, Ops.lerpMix_real]⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl <;> exact aestronglyMeasurable_const,
      fun N hN _ => ⟨rfl, fun _ => aestronglyMeasurable_const, fun _ => aestronglyMeasurable_const,
        integrable_const _, by simp [ms4]⟩⟩, rfl, rfl, fun _ => by simp, rfl, rfl, rfl⟩,
    wUpdate_sat μ, rfl, unitStep4_conc μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, lerpWNode, unitStepCert4, DCert.changed, wDecl]
  · have hr : ((changeNode { kind := "lerp", paramName := some "w" } [0, 1] (some ⟨some one, some (Mlp2.width (-1)),
        some (Mlp2.width (-1))⟩) {}).rule [unitStepCert4.val, unitStepCert4.val]).isSome := by decide
    simp [StepNode.certify, StepNode.rule, lerpWNode, lerpκΔ, Cert.m4e, wDecl, unitStepCert4, Node.fresh,
      FOp.fresh, FOp.src, drawOf, drawTable]
    exact hr


/-- The one-entry layout of one sequence, position and channel. -/
def unitLayout : ∀ _ : ℝ, (Fin 1 × Fin 1) × Fin 1 ≃ Fin 1 := fun _ =>
  (Equiv.prodUnique _ _).trans (Equiv.prodUnique _ _)

/-- The witness shortconv node: one tap, one channel, one position, kernel size exponent `1` (`val 0`). -/
noncomputable def shortconvWNode : StepNode Ω where
  op := ⟨{ kind := "shortconv", paramName := some "w", kernel := some one }, [0], some ⟨some one,
    some (Mlp2.width (-1)), some (Mlp2.width (-1))⟩, {}⟩
  exec := shortconvWindowExec (fun _ => 1) unitLayout (rows (fun _ _ _ => 1) fun _ => 1)
  κ := fun _ => (0, none, 1)
  law := fun _ => {}
  execT := fun U => shortconvWindowExec (fun _ => 1) unitLayout (rows (fun N ω l => 1 + U.val "w" N ω l) fun _ => 1)
  order := 2
  needs := 4
  κΔ := shortconvκΔ 1 "w" 1 1

/-- `shortconvStep` holds as `gain_step_witness`. -/
theorem shortconv_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω)
    [IsProbabilityMeasure μ] :
    Pre.shortconvStep zeroPre 1 1 1 wA wr asm S wDecl shortconvWNode μ wUpdate [(0, unitStep4)]
        (unitStep4 (Ω := Ω)).dim ∧
      wDecl.MomentSat wA wr μ (wUpdate (Ω := Ω)) ∧ unitStepCert4.2.changed ∧
      StepConc wA wr asm S μ unitStep4 (.ok unitStepCert4) ∧
      (shortconvWNode (Ω := Ω)).missing wDecl [unitStepCert4] = none ∧
      ((shortconvWNode (Ω := Ω)).certify wDecl [unitStepCert4]).isSome := by
  refine ⟨⟨0, unitStep4, one, Mlp2.width (-1), "w", fun _ => 1, fun _ => 1, fun _ => 1, fun _ => 1, unitLayout, one,
    fun _ _ _ => 1, rfl, zeroPre_kindSound "shortconv", ⟨rfl, rfl, fun N ω i => by
      simp [shortconvWNode, shortconvWindowExec, shortconvWindow]⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by simp at ht; subst ht; exact aestronglyMeasurable_const,
      fun N hN _ => ⟨rfl, fun _ => aestronglyMeasurable_const, fun _ => aestronglyMeasurable_const,
        integrable_const _, by simp [ms4]⟩⟩, rfl, fun _ => by simp, rfl, by simp, rfl, rfl, rfl⟩,
    wUpdate_sat μ, rfl, unitStep4_conc μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, shortconvWNode, unitStepCert4, DCert.changed, wDecl]
  · have hr : ((changeNode { kind := "shortconv", paramName := some "w", kernel := some one } [0]
        (some ⟨some one, some (Mlp2.width (-1)), some (Mlp2.width (-1))⟩) {}).rule [unitStepCert4.val]).isSome := by
      decide +kernel
    simp [StepNode.certify, StepNode.rule, shortconvWNode, shortconvκΔ, Cert.m4e, wDecl, unitStepCert4, Node.fresh,
      FOp.fresh, FOp.src, drawOf, drawTable]
    exact hr

end witness

end TensorEngine.AbsInt
