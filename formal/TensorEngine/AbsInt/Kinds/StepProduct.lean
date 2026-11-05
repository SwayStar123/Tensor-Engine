/- Local soundness at step t of the parameter-product kinds (`gain`, `lerp`, `shortconv`) under `Pre/StepProduct.lean`:
   the init part from the kind's init obligation (`gain_kindSound`, `lerp_kindSound`, `lerpDet_kindSound`,
   `shortconv_kindSound`); the change is a sum of products of two factors (the init weights, the
   update, an input's init value or change), so per draw `ms(Σ_k a_k b_k) ≤ T Σ_k √ms4(a_k) √ms4(b_k)` (Cauchy–Schwarz
   over the T terms, then over the entries), and in expectation `≤ T Σ_k √E ms4(a_k) √E ms4(b_k)` (over the draw), each
   factor's fourth moment from the declaration (`U`), the init weights' bound (`W0`), the input's change certificate at order
   4 or its init `m4e`. Each term's scale lands in a channel of the generated change rule (`GAIN_DELTA`, `LERP_DELTA`,
   `SHORTCONV_WINDOW`, routed by `actingRoutes`), the update-on-change terms `μ + Δ` under the rule's `grown + Δ`
   (grown = μ for a trainable parameter). -/
import TensorEngine.AbsInt.Kinds.Gain
import TensorEngine.AbsInt.Kinds.LinearMore
import TensorEngine.AbsInt.Kinds.OrthWitness
import TensorEngine.AbsInt.Kinds.StepShapeMore
import TensorEngine.AbsInt.StepWitnessHidden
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

/-- Deterministic weights with every `w_j² ≤ c` (`0 ≤ c`) as a factor of bound `c²`. -/
theorem fac_det [IsProbabilityMeasure μ] {d : ℕ} {w : ℕ → ℝ} {c : ℝ} (hw : ∀ j < d, w j ^ 2 ≤ c) (hc : 0 ≤ c) :
    Fac μ d (fun _ => w) (c ^ 2) := by
  have hs : ∑ j ∈ Finset.range d, w j ^ 4 ≤ d * c ^ 2 := by
    calc ∑ j ∈ Finset.range d, w j ^ 4 ≤ ∑ _j ∈ Finset.range d, c ^ 2 := Finset.sum_le_sum fun j hj => by
          have h := hw j (Finset.mem_range.mp hj)
          nlinarith [sq_nonneg (w j)]
      _ = d * c ^ 2 := by simp
  have h : ms4 d w ≤ c ^ 2 := by
    rcases Nat.eq_zero_or_pos d with rfl | hd
    · simp only [ms4, Nat.cast_zero, div_zero]
      positivity
    · exact (div_le_iff₀ (Nat.cast_pos.mpr hd)).mpr (by linarith)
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
  obtain ⟨-, hm⟩ := Option.or_eq_none_iff.mp hm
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
theorem sum_range_layout (f : (Fin (B N) × Fin (T N)) × Fin (Ch N) → ℝ) :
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
    have := sum_range_layout ix N fun q => w (q.2 * K + j) ^ 4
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
  rw [hx, sum_range_layout ix N (fun q => shortconvWindow ix N x q.1 q.2 j ^ 4),
    sum_range_layout ix N (fun q => x (ix N q) ^ 4)]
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

/-- **`gain` at step t** (`Pre.gainStep`): the init part from `gain_kindSound`; the change `Δx w + x0 U + Δx U`
    (`GAIN_DELTA`'s three terms, the update broadcast) has `E dmom₂ ≤ 3 (√(E ms4 w) √(E dmom₄ Δx) + √(E ms4 U)
    √(E ms4 x0) + √(E ms4 U) √(E dmom₄ Δx))`, `ms4(w) ≤ cHi² N^(4σ)` (`fac_det`), and each term's scale lies in a
    channel of the rule: `σ + Δ`, `μ + x`, `μ + Δ` under `grown + Δ` (grown = μ). Upper only:
    `3 (n cHi √hi_Δ + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem gain_step_kindSound (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) :
    StepKindSound "gain" (Pre.gainStep w cHi cLo N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, msz, P, rfl, hpre, ⟨hprob, hp, hpn, hord, hneeds,
    hvt, hUs⟩, hP, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨_, σ', _, _, hd, -, hp', -, hexec, -, -, -, hw⟩ := id hpre
  obtain rfl : od = t.dim := (List.cons.inj hd).1.symm
  obtain rfl : σ = σ' := by
    rw [hp] at hp'
    cases hp'
    rfl
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (gain_kindSound w cHi cLo N0 A r hr asm S n.toNode μ _ _ hkind hpre) h0
    (StepNode.missing_init hm) hfr he
  refine ⟨by simpa using hinit, ?_⟩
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
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
  have hNp : 0 < N := by linarith
  -- the four factors
  have FW : Fac μ (t.dim N) (fun _ => w N) (cHi ^ 2 * N ^ (4 * val A r σ)) := by
    obtain ⟨hpos, hb⟩ := hw N hN hNW
    rw [rpow_four_eq hNp, ← mul_pow]
    exact fac_det (fun i hi => (hb i hi).1) ((sq_nonneg _).trans (hb 0 hpos).1)
  have FU : Fac μ (t.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have Fx := fac_init h0 hasm0 hM hN hNx
  have FΔ := fac_change hd0 hord0 hasmΔ (fun i hi => ⟨hvt _ (List.mem_singleton_self _) N i hi, Fx.1 i hi⟩) hN hNΔ
  have hid : dmom 2 ⟨t.dim, fun N ω => n.exec N ω ([(j, t)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(j, t)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (t.dim N) fun i =>
        ∑ k : Fin 3, (![fun _ => w N, fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N)] k) ω i * (![fun ω i => t.vt N ω i - t.v0 N ω i, t.v0 N,
            fun ω i => t.vt N ω i - t.v0 N ω i] k) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, gainExec, Ops.gainMul, List.map_cons, List.map_nil, List.headD_cons,
      Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
      Matrix.tail_cons]
    ring
  rw [hid]
  obtain ⟨hI, hle⟩ := terms_bound (μ := μ) Finset.univ (a := ![_, _, _]) (b := ![_, _, _])
    (Fa := ![cHi ^ 2 * N ^ (4 * val A r σ), C4 * N ^ (4 * val A r m), C4 * N ^ (4 * val A r m)])
    (Fb := ![_, M * N ^ (4 * val A r c0.1.exp), _]) fun k _ => by
      fin_cases k
      exacts [⟨FW, FΔ⟩, ⟨FU, Fx⟩, ⟨FU, FΔ⟩]
  refine ⟨hI, hle.trans ?_⟩
  set G := chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2,
    3 * (chanCount c0.2 * √(cHi ^ 2 * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
    max (max c0.1.N0 c0.2.N0) N0, (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ N
  have hC4 := FU.const_nonneg hNp
  have b1 := sqrt_chan_le (h := c0.2.hi) (G := G) hN (FW.const_nonneg hNp) fun e he => (hdz e he).1.le hr hN _ _ _ _
  have b2 := sqrt_single_le (C' := M) (G := G) hN hC4 (hdx.le hr hN _ _ _ _)
  have b3 := sqrt_chan_le (h := c0.2.hi) (G := G) hN hC4 fun e he => (hdz e he).2.le hr hN _ _ _ _
  simp only [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, chanCount, chanList]
  push_cast
  linarith [b1, b2, b3]

/-- `lerp` at step t from its init obligation, executed as `lerpExec W0` at init and with `W0 + U` (the update
    broadcast) at step t, `W0` a factor of bound `Cw N^(4σ)` beyond `N0`: the change `Δa + W0 Δb − W0 Δa + U b − U a +
    U Δb − U Δa` (`LERP_DELTA`'s seven terms, `Ops.lerpMix` = `a + w (b − a)`) is bounded by
    `7 Σ_k √(E ms4 f_k) √(E ms4 g_k)` over its factors, each term's scale in a channel of the rule (`Δa`; `σ + Δ`;
    `μ + a`, `μ + b`; `μ + Δ` under `grown + Δ`). Upper only. -/
theorem lerp_step_of {d : UpdateDecl} {n : StepNode Ω} {μ : Measure Ω} {U : Update Ω} {ja jb : ℕ}
    {ta tb : Tensor Ω} {od : ℝ → ℕ} {σ m : Exp} {p : String} {msz P : ℝ → ℕ} {W0 : ℝ → Ω → ℕ → ℝ} {Cw N0 : ℝ}
    (hr : ∀ a, 0 ≤ r a) (hkind : n.op.op.kind = "lerp")
    (hinit : n.toNode.LocalSound A r asm S μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od) (hod : od = ta.dim)
    (hdb : tb.dim = ta.dim) (hps : Pre.ProductStep n μ U [(ja, ta), (jb, tb)] σ m p msz N0)
    (hFW : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Fac μ (ta.dim N) (W0 N) (Cw * N ^ (4 * val A r σ)))
    (hP : ∀ N, ta.dim N = P N * msz N) (hexec : n.exec = lerpExec W0)
    (hexT : n.execT U = lerpExec fun N ω i => W0 N ω i + U.val p N ω (i % msz N))
    (hκΔ : n.κΔ = Pre.lerpκΔ p Cw N0) :
    n.LocalSound A r asm S d μ U [(ja, ta), (jb, tb)] od := by
  obtain ⟨hprob, hp, hpn, hord, hneeds, hvt, hUs⟩ := hps
  subst hod
  rintro hU - cs c hcs hm hc
  obtain ⟨ca, cb, rfl, ha, hb⟩ : ∃ ca cb, cs = [ca, cb] ∧ StepConc A r asm S μ ta (.ok ca) ∧
      StepConc A r asm S μ tb (.ok cb) := by
    cases hcs with
    | cons h0 h1 => cases h1 with
      | cons h1 h2 => cases h2; exact ⟨_, _, rfl, h0, h1⟩
  obtain ⟨f, ch, k, he, hfr, hk, rfl⟩ := stepCertify_eq hc
  have horda := order_of_missing hm ca (by simp)
  have hordb := order_of_missing hm cb (by simp)
  refine ⟨by simpa using step_init_list hinit hcs (StepNode.missing_init hm) hfr he, ?_⟩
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
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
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
  have FW := hFW N hN hNW
  have FU : Fac μ (ta.dim N) (fun ω i => U.val p N ω (i % msz N)) (C4 * N ^ (4 * val A r m)) :=
    Fac.of_le (fac_update hU hd4 hN hUm) (fun i _ => hUm _) fun ω => by rw [hsz, hP N]; exact ms4_bcast_le _ _ _
  have F1 : Fac μ (ta.dim N) (fun _ _ => 1) (1 * N ^ (4 * (0 : ℝ))) := by
    simpa using fac_det (μ := μ) (d := ta.dim N) (w := fun _ => 1) (fun _ _ => by norm_num) zero_le_one
  have hid : dmom 2 ⟨ta.dim, fun N ω => n.exec N ω ([(ja, ta), (jb, tb)].map fun x => x.2.v0 N ω),
      fun N ω => n.execT U N ω ([(ja, ta), (jb, tb)].map fun x => x.2.vt N ω)⟩ N = fun ω => ms (ta.dim N) fun i =>
        ∑ k : Fin 7, (![fun _ _ => 1, W0 N, W0 N, fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N), fun ω i => U.val p N ω (i % msz N),
          fun ω i => U.val p N ω (i % msz N)] k) ω i *
        (![fun ω i => ta.vt N ω i - ta.v0 N ω i, fun ω i => tb.vt N ω i - tb.v0 N ω i,
          fun ω i => -(ta.vt N ω i - ta.v0 N ω i), fun ω i => -ta.v0 N ω i, tb.v0 N,
          fun ω i => tb.vt N ω i - tb.v0 N ω i, fun ω i => -(ta.vt N ω i - ta.v0 N ω i)] k) ω i := funext fun ω => by
    rw [dmom_two]
    congr 1
    funext i
    simp only [hexec, hexT, lerpExec, Ops.lerpMix_real, List.map_cons, List.map_nil, List.getD_cons_zero,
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

/-- **`lerp` at step t with a drawn init weight** (`Pre.lerpStep`): `lerp_step_of` with the init part from
    `lerp_kindSound` and `W0`'s declared bound (`WeightM4`). Upper only:
    `7 (n_a √hi_Δa + n_b √(Cw hi_Δb) + n_a √(Cw hi_Δa) + √(C4 M_a) + √(C4 M_b) + n_b √(C4 hi_Δb) + n_a √(C4 hi_Δa))`. -/
theorem lerp_step_kindSound (C : DrawConsts) (Cw N0 : ℝ) : StepKindSound "lerp" (Pre.lerpStep C Cw N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, σ, m, p, msz, P, W0, rfl, hpre, hps, hW, hP, hexec, hexT,
    hκΔ⟩
  obtain ⟨_, _, _, _, _, _, _, hd, -⟩ := id hpre
  obtain ⟨hda, hdb⟩ : ta.dim = od ∧ tb.dim = od := by simpa using hd
  exact lerp_step_of hr hkind (lerp_kindSound C A r hr asm S n.toNode μ _ _ hkind hpre) hda.symm (hdb.trans hda.symm)
    hps (fun N hN hN0 => ⟨fun i _ => (hW N hN hN0).1 i, (hW N hN hN0).2⟩) hP hexec hexT hκΔ

/-- **`lerp` at step t with a deterministic init weight** (`Pre.lerpDetStep`): `lerp_step_of` with the init part
    from `lerpDet_kindSound` and `ms4(w) ≤ sHi² N^(4σ)` (`fac_det`). Upper only, `lerp_step_kindSound`'s constant
    with `Cw = sHi²`. -/
theorem lerpDet_step_kindSound (w : ℝ → ℕ → ℝ) (sHi N0 : ℝ) :
    StepKindSound "lerp" (Pre.lerpDetStep w sHi N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, σ, m, p, msz, P, rfl, hpre, hps, hP, hexT, hκΔ⟩
  obtain ⟨_, _, σ', _, _, hd, -, hp', -, hexec, -, -, -, hsHi, hw⟩ := id hpre
  obtain ⟨hda, hdb⟩ : ta.dim = od ∧ tb.dim = od := by simpa using hd
  obtain rfl : σ = σ' := by
    rw [hps.2.1] at hp'
    cases hp'
    rfl
  have := hps.1
  refine lerp_step_of (W0 := fun N _ => w N) hr hkind (lerpDet_kindSound w sHi N0 A r hr asm S n.toNode μ _ _ hkind
    hpre) hda.symm (hdb.trans hda.symm) hps (fun N hN hN0 => ?_) hP hexec hexT hκΔ
  have hNp : 0 < N := by linarith
  rw [rpow_four_eq hNp, ← mul_pow]
  exact fac_det (fun i hi => hw N hN hN0 i (hda ▸ hi)) (mul_nonneg hsHi (Real.rpow_nonneg hNp.le _))

/-- **`shortconv` at step t** (`Pre.shortconvStep`, `K ≤ C.CK` taps): the init part from `shortconv_kindSound`; the
    change `Σ_j (W0_j Δu_j + U_j u0_j + U_j Δu_j)` (`u_j` tap `j`'s zero-padded window of the input, `ms4` at most the
    input's) is bounded by `3K Σ_j` of the terms (Cauchy–Schwarz over the `3K` terms), then
    `Σ_j √E ms4(W0_j) ≤ K √(E ms4 W0)` (over the taps); each part's scale lies in a channel of the rule
    (`SHORTCONV_WINDOW`, the init precondition's kernel size exponent 0). Upper only:
    `3 C.CK² (n √(Cw hi_Δ) + √(C4 M) + n √(C4 hi_Δ))`. -/
theorem shortconv_step_kindSound (C : ShortconvConsts) (Cw N0 : ℝ) :
    StepKindSound "shortconv" (Pre.shortconvStep C Cw N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, σ, m, p, B, T, Ch, K, ix, W0, rfl, hpre, ⟨hprob, hp, hpn,
    hord, hneeds, hvt, hUs⟩, hW, hKC, hexec, hexT, hκΔ⟩ hU - cs c hcs hm hc
  obtain ⟨_, _, _, kz, _, _, _, _, _, _, _, _, _, _, hd, -, hod, -, -, -, hkz, hkz0, -⟩ := id hpre
  obtain rfl : od = t.dim := hod.trans (List.cons.inj hd).1.symm
  obtain ⟨c0, f, ch, k, rfl, h0, hd0, hord0, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (shortconv_kindSound C A r hr asm S n.toNode μ _ _ hkind hpre) h0
    (StepNode.missing_init hm) hfr he
  refine ⟨by simpa using hinit, ?_⟩
  obtain ⟨C4, hd4⟩ := moment_of_missing (p := p) (m := m) hm (by simp [StepNode.live, hp, hpn]) (by simp [hp])
  rw [hneeds] at hd4 hord0
  rw [hκΔ] at hk
  obtain ⟨M, hM, hk⟩ := Option.bind_eq_some_iff.mp hk
  simp only [hd4, Option.map_some, Option.some.injEq] at hk
  subst hk
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  rw [hp] at hdc
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  obtain ⟨hdx, hdz⟩ := shortconv_dom (A := A) (r := r) hkind hkz hkz0.ge hdc
  have hlo : (if n.twoSided d [c0] then (none : Option ℝ) else none) = none := by split_ifs <;> rfl
  simp only [hord, hlo]
  refine dconc_upper fun hasm N hN hN0 => ?_
  have hasm0 : ∀ s ∈ c0.1.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_left _ _) s hs)
  have hasmΔ : ∀ s ∈ c0.2.stated, asm s := fun s hs => hasm s (stated_sub (List.subset_append_right _ _) s hs)
  simp only [max_le_iff] at hN0
  obtain ⟨⟨hNx, hNΔ⟩, hNW⟩ := hN0
  obtain ⟨hsz, hUm⟩ := hUs N hN hNW
  obtain ⟨hWm, hWi, hWb⟩ := hW N hN hNW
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
    3 * C.CK ^ 2 * (chanCount c0.2 * √(Cw * c0.2.hi) + √(C4 * M) + chanCount c0.2 * √(C4 * c0.2.hi)), none,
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
  have hKK : (K N : ℝ) * K N ≤ C.CK ^ 2 := by nlinarith [hKC N]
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

open ProbabilityTheory

/-- A step node certifies when its own draws are fresh, its change constants exist and the rule succeeds. -/
theorem certify_isSome {Ω : Type*} {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert}
    (hf : n.fresh (cs.map (·.1)) = true) (hk : (n.κΔ d cs).isSome) (hr : (n.rule.rule (cs.map StepCert.val)).isSome) :
    (n.certify d cs).isSome := by
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp hk
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp hr
  simp [StepNode.certify, hf, hk, he]

/-- `a` times coordinates `f l` of the standard Gaussian entries, `d > 0` of them: a factor of bound `3 a⁴`. -/
theorem fac_coords (a : ℝ) (f : ℕ → ℕ × ℕ) {d : ℕ} (hd : 0 < d) :
    Fac gaussianEntries d (fun ω l => a * ω (f l)) (3 * a ^ 4) := by
  have hq : ∀ l, Integrable (fun ω : WΩ => (a * ω (f l)) ^ 4) gaussianEntries ∧
      ∫ ω, (a * ω (f l)) ^ 4 ∂gaussianEntries = 3 * a ^ 4 := fun l => by
    have hi : Integrable (fun z => (a * z) ^ 4) (gaussianReal 0 1) :=
      ((Limits.integrable_abs_pow_gaussian 4 1).const_mul (a ^ 4)).congr
        (ae_of_all _ fun z => show a ^ 4 * |z| ^ 4 = (a * z) ^ 4 by rw [abs_pow_four, mul_pow])
    obtain ⟨h1, h2⟩ := coord_comp (f l) (by fun_prop) hi
    refine ⟨h1, h2.trans ?_⟩
    simp only [mul_pow, integral_const_mul, Limits.integral_pow_four_gaussianReal]
    norm_num [mul_comm]
  obtain ⟨hI, hE⟩ := avg_integral hd hq
  exact ⟨fun l _ => (show Measurable fun ω : WΩ => a * ω (f l) by fun_prop).aestronglyMeasurable, hI, hE.le⟩

/-- The witness input of `d N` entries: `1` at init, `2` at step t. -/
abbrev twoStep (d : ℝ → ℕ) : Tensor WΩ := ⟨d, fun _ _ _ => 1, fun _ _ _ => 2⟩

/-- Its certificate: init `constCert 1 1` (exactly Θ(1), entry fourth moment 1, deterministic); a changed shared
    Θ(1) channel at order 4. -/
def twoStepCert : StepCert := (constCert 1 1, ⟨(some Exp.one, none, none, none), 4, 1, none, 1, []⟩)

theorem twoStep_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    StepConc wA (fun _ => 1) asm S gaussianEntries (twoStep d) (.ok twoStepCert) := by
  have hd' : ∀ N : ℝ, 1 ≤ N → (d N : ℝ) ≠ 0 := fun N hN => Nat.cast_ne_zero.mpr (hd N hN).ne'
  have hdm : ∀ N : ℝ, 1 ≤ N → dmom 4 (twoStep d) N = fun _ => 1 := fun N hN => funext fun _ => by
    norm_num [dmom, hd' N hN]
  refine ⟨constCert_conc asm S one_pos (fun N hN => by simp [ms, hd' N hN]) (fun N hN => by simp [ms4, hd' N hN]),
    fun _ => ⟨fun N hN _ => ?_, fun l h => by simp [twoStepCert] at h, fun N hN _ => ⟨?_, fun l h => by
      simp [twoStepCert] at h⟩⟩⟩
  · simp only [twoStepCert, hdm N hN]
    exact integrable_const _
  · simp [twoStepCert, hdm N hN, chanSum, val_one]

/-- The witness declaration: parameter `p`'s update has fourth moment `N^(4 · (-1))` (exponent `width (-1)`). -/
def pDecl (p : String) : UpdateDecl :=
  ⟨fun q k => if q = p ∧ k = 4 then some (Mlp2.width (-1), 1) else none, fun _ _ => none⟩

/-- The witness update: `sz N` entries `N^(-1)` for each parameter. -/
noncomputable def cUpdate (sz : ℝ → ℕ) : Update WΩ := ⟨fun _ => sz, fun _ N _ _ => N ^ (-1 : ℝ)⟩

theorem cUpdate_sat (p : String) (sz : ℝ → ℕ) : (pDecl p).MomentSat wA (fun _ => 1) gaussianEntries (cUpdate sz) := by
  intro q k e C h N hN
  simp only [pDecl] at h
  split_ifs at h with hq
  obtain ⟨rfl, rfl⟩ := hq
  obtain ⟨rfl, rfl⟩ := Option.some.inj h |> Prod.mk.inj
  have hNp : 0 < N := by linarith
  have hk : |N ^ (-1 : ℝ)| ^ 4 = N ^ (((4 : ℕ) : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1))) := by
    rw [abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
    push_cast
    ring_nf
  simp only [cUpdate, Finset.sum_const, Finset.card_range, nsmul_eq_mul, integral_const, probReal_univ, smul_eq_mul,
    one_mul, hk]
  refine ⟨integrable_const _, ?_⟩
  rcases Nat.eq_zero_or_pos (sz N) with h0 | h0
  · simp only [h0, Nat.cast_zero, zero_mul, div_zero]
    positivity
  · rw [mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr h0.ne')]

/-- The witness gain node: parameter `w` of scales `(1, width (-1), width (-1))`, init gain `1`. -/
noncomputable def gainWNode : StepNode WΩ where
  op := ⟨{ kind := "gain", paramName := some "w" }, [0], some ⟨some Exp.one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := gainExec fun _ _ _ => 1
  κ := Pre.scaleκ 1 1 1
  law := Pre.scaleLaw 1
  execT := fun U => gainExec fun N ω i => 1 + U.val "w" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.gainκΔ "w" (1 ^ 2) 1

/-- `gainStep` holds on the growing ray (the init gain `1`, the input `1` changed to `2`, an update of exponent
    `width (-1)` with its declared moments), with no moment missing and a step certificate. -/
theorem gain_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) :
    Pre.gainStep (fun _ _ => 1) 1 1 1 wA (fun _ => 1) asm S (pDecl "w") gainWNode gaussianEntries
        (cUpdate fun _ => 1) [(0, twoStep wdim)] wdim ∧
      (pDecl "w").MomentSat wA (fun _ => 1) gaussianEntries (cUpdate fun _ => 1) ∧ twoStepCert.2.changed ∧
      StepConc wA (fun _ => 1) asm S gaussianEntries (twoStep wdim) (.ok twoStepCert) ∧
      gainWNode.missing (pDecl "w") [twoStepCert] = none ∧
      (gainWNode.certify (pDecl "w") [twoStepCert]).isSome := by
  refine ⟨⟨0, twoStep wdim, Exp.one, Mlp2.width (-1), "w", fun _ => 1, wdim, rfl,
    ⟨_, Exp.one, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos, fun N hN _ =>
      ⟨(ceil_bounds hN).1, fun _ _ => by simp [val_one]⟩⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by simp at ht; subst ht; exact aestronglyMeasurable_const,
      fun N _ _ => ⟨rfl, fun _ => aestronglyMeasurable_const⟩⟩, fun _ => by simp, rfl, rfl⟩,
    cUpdate_sat _ _, rfl, twoStep_conc asm S fun _ hN => (ceil_bounds hN).1, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, gainWNode, twoStepCert, DCert.changed, pDecl]
  · exact certify_isSome (by decide) (by simp [gainWNode, Pre.gainκΔ, Cert.m4e, pDecl, twoStepCert, constCert])
      (by decide)

/-- The witness deterministic-weight lerp node: as `gainWNode`, two inputs, init weight `1`. -/
noncomputable def lerpDetWNode : StepNode WΩ where
  op := ⟨{ kind := "lerp", paramName := some "w" }, [0, 1], some ⟨some Exp.one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := lerpExec fun _ _ _ => 1
  κ := lerpUpκ 1 1
  execT := fun U => lerpExec fun N ω i => 1 + U.val "w" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.lerpκΔ "w" (1 ^ 2) 1

/-- `lerpDetStep` holds as `gain_step_witness`, both inputs changed. -/
theorem lerpDet_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ) :
    Pre.lerpDetStep (fun _ _ => 1) 1 1 wA (fun _ => 1) asm S (pDecl "w") lerpDetWNode gaussianEntries
        (cUpdate fun _ => 1) [(0, twoStep wdim), (1, twoStep wdim)] wdim ∧
      (pDecl "w").MomentSat wA (fun _ => 1) gaussianEntries (cUpdate fun _ => 1) ∧ twoStepCert.2.changed ∧
      StepConc wA (fun _ => 1) asm S gaussianEntries (twoStep wdim) (.ok twoStepCert) ∧
      lerpDetWNode.missing (pDecl "w") [twoStepCert, twoStepCert] = none ∧
      (lerpDetWNode.certify (pDecl "w") [twoStepCert, twoStepCert]).isSome := by
  refine ⟨⟨0, twoStep wdim, 1, twoStep wdim, Exp.one, Mlp2.width (-1), "w", fun _ => 1, wdim, rfl,
    ⟨_, _, Exp.one, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, zero_le_one, fun N _ _ _ _ => by
      simp [val_one]⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl <;> exact aestronglyMeasurable_const,
      fun N _ _ => ⟨rfl, fun _ => aestronglyMeasurable_const⟩⟩, fun _ => by simp, rfl, rfl⟩,
    cUpdate_sat _ _, rfl, twoStep_conc asm S fun _ hN => (ceil_bounds hN).1, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, lerpDetWNode, twoStepCert, DCert.changed, pDecl]
  · exact certify_isSome (by decide)
      (by simp [lerpDetWNode, Pre.lerpκΔ, Cert.m4e, pDecl, twoStepCert, constCert]) (by decide)

/-- The witness drawn-weight lerp node: `W_h2` of scales `(width¹, width (-1), width (-1))`, the init weights row
    `⌈N⌉` of `W_h2`'s block (`rowDraw`, iid N(0, N²)). -/
noncomputable def lerpWNode : StepNode WΩ where
  op := ⟨{ kind := "lerp", paramName := some "W_h2" }, [0, 1], some ⟨some (Mlp2.width 1), some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := lerpExec (rowDraw fun N => ⌈N⌉₊)
  κ := lerpκ ⟨1, 1, 1⟩ (Mlp2.width 1)
  execT := fun U => lerpExec fun N ω i => rowDraw (fun N => ⌈N⌉₊) N ω i + U.val "W_h2" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.lerpκΔ "W_h2" 3 1

/-- `lerpStep` holds on the growing ray with Gaussian init weights of the node's own source (`E ms4 = 3 N⁴`), both
    inputs `1` changed to `2`, with no moment missing and a step certificate. -/
theorem lerp_step_witness (asm : String → Prop) :
    Pre.lerpStep ⟨1, 1, 1⟩ 3 1 wA (fun _ => 1) asm witnessSrc (pDecl "W_h2") lerpWNode gaussianEntries
        (cUpdate fun _ => 1) [(0, twoStep wdim), (1, twoStep wdim)] wdim ∧
      (pDecl "W_h2").MomentSat wA (fun _ => 1) gaussianEntries (cUpdate fun _ => 1) ∧ twoStepCert.2.changed ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (twoStep wdim) (.ok twoStepCert) ∧
      lerpWNode.missing (pDecl "W_h2") [twoStepCert, twoStepCert] = none ∧
      (lerpWNode.certify (pDecl "W_h2") [twoStepCert, twoStepCert]).isSome := by
  refine ⟨⟨0, twoStep wdim, 1, twoStep wdim, Mlp2.width 1, Mlp2.width (-1), "W_h2", fun _ => 1, wdim,
    rowDraw fun N => ⌈N⌉₊, rfl,
    ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, one_pos,
      rowDraw_meanZero fun N hN j => ceil_row_w2 N hN j, fun N hN _ => ⟨(ceil_bounds hN).1, fun j _ => ?_⟩⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl <;> exact aestronglyMeasurable_const,
      fun N _ _ => ⟨rfl, fun _ => aestronglyMeasurable_const⟩⟩, fun N hN _ => ?_, fun _ => by simp, rfl, rfl, rfl⟩,
    cUpdate_sat _ _, rfl, twoStep_conc asm _ fun _ hN => (ceil_bounds hN).1, ?_, ?_⟩
  · rw [(rowDraw_entry _ N j).2.2, val_wwidth, one_mul, ← Real.rpow_natCast]
    norm_num
  · have F := fac_coords N (fun l => (⌈N⌉₊, l)) ((ceil_bounds hN).1)
    refine ⟨fun l => (show Measurable fun ω : WΩ => N * ω (⌈N⌉₊, l) by fun_prop).aestronglyMeasurable, F.2.1, F.2.2.trans_eq ?_⟩
    rw [val_wwidth, ← Real.rpow_natCast]
    norm_num
  · simp [StepNode.missing, StepNode.live, lerpWNode, twoStepCert, DCert.changed, pDecl]
  · exact certify_isSome (by decide) (by simp [lerpWNode, Pre.lerpκΔ, Cert.m4e, pDecl, twoStepCert, constCert])
      (by decide +kernel)

/-- The flat init taps of `shortconvWitness`: `N^(-1/2)` times coordinate `(0, l)`. -/
noncomputable def scW0 : ℝ → WΩ → ℕ → ℝ := fun N ω l => N ^ (-1/2 : ℝ) * ω (0, l)

/-- The witness shortconv step node: `shortconvWitness` (its taps `rows scW0 2`), `W0 + U` at step t. -/
noncomputable def shortconvWNode : StepNode WΩ :=
  { shortconvWitness with
    execT := fun U => shortconvWindowExec (B := fun _ => 2) (T := fun _ => 2) (Ch := fun N => ⌈N⌉₊) (fun _ => 2)
      seqLayout (rows (fun N ω l => scW0 N ω l + U.val "W_h1" N ω l) fun _ => 2)
    order := 2
    needs := 4
    κΔ := Pre.shortconvκΔ 2 "W_h1" 3 1 }

/-- `shortconvStep` holds on the growing ray with `shortconvWitness`'s Gaussian taps (`E ms4 = 3 N^(-2)`), the
    input `1` changed to `2`, with no moment missing and a step certificate. -/
theorem shortconv_step_witness (asm : String → Prop) :
    Pre.shortconvStep ⟨1, 1, 2, 1⟩ 3 1 wA (fun _ => 1) asm witnessSrc (pDecl "W_h1") shortconvWNode gaussianEntries
        (cUpdate fun N => ⌈N⌉₊ * 2) [(0, twoStep fun N => 2 * 2 * ⌈N⌉₊)] (fun N => 2 * 2 * ⌈N⌉₊) ∧
      (pDecl "W_h1").MomentSat wA (fun _ => 1) gaussianEntries (cUpdate fun N => ⌈N⌉₊ * 2) ∧
      twoStepCert.2.changed ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (twoStep fun N => 2 * 2 * ⌈N⌉₊) (.ok twoStepCert) ∧
      shortconvWNode.missing (pDecl "W_h1") [twoStepCert] = none ∧
      (shortconvWNode.certify (pDecl "W_h1") [twoStepCert]).isSome := by
  refine ⟨⟨0, twoStep fun N => 2 * 2 * ⌈N⌉₊, Mlp2.width (-1/2), Mlp2.width (-1), "W_h1", fun _ => 2, fun _ => 2,
    fun N => ⌈N⌉₊, fun _ => 2, seqLayout, scW0, rfl, (shortconv_witness asm).1,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by simp at ht; subst ht; exact aestronglyMeasurable_const,
      fun N _ _ => ⟨rfl, fun _ => aestronglyMeasurable_const⟩⟩, fun N hN _ => ?_, fun _ => le_rfl, rfl, rfl, rfl⟩,
    cUpdate_sat _ _, rfl, twoStep_conc asm _ fun N hN => by have := (ceil_bounds hN).1; omega, ?_, ?_⟩
  · have hNp : 0 < N := by linarith
    have F := fac_coords (N ^ (-1/2 : ℝ)) (fun l => (0, l)) (show 0 < ⌈N⌉₊ * 2 by have := (ceil_bounds hN).1; omega)
    refine ⟨fun l => (show Measurable fun ω : WΩ => N ^ (-1/2 : ℝ) * ω (0, l) by fun_prop).aestronglyMeasurable, F.2.1, F.2.2.trans_eq ?_⟩
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
    norm_num
  · simp [StepNode.missing, StepNode.live, shortconvWNode, shortconvWitness, shortconvWitnessOp, twoStepCert,
      DCert.changed, pDecl]
  · exact certify_isSome rfl
      (by simp [shortconvWNode, Pre.shortconvκΔ, Cert.m4e, pDecl, twoStepCert, constCert]) (by decide +kernel)

end witness

end TensorEngine.AbsInt
