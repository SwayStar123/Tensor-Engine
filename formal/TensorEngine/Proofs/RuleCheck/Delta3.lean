/- Soundness of the model's delta rules, continued: gain, lerp, contract, attend, the shape ops. All through
   `present_sound_opt` (absent changes are zero quantities). -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.ConcreteAttnRule
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Proofs.RuleCheck.ScaleRule
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 1000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- Every coefficient of the claim is positive and names one of the inputs (a concrete check). -/
macro "terms_ok " c:ident : tactic => `(tactic| (simp only [$c:ident, List.map_cons, List.map_nil]; decide))

theorem productDelta_eq (a b da db : Option Exp) (g : Exp) :
    productDelta a da b db g
      = (fun ts => ts.map (·.add g)) <$> MUL_DELTA.present [("a", a), ("da", da), ("b", b), ("db", db)] := by
  unfold productDelta
  rw [map_eq_bind_pure_comp]
  rfl

/-- A claim term's value on present inputs (`Claim.termValue` from `1`, each unit coefficient added). -/
def termOf (inputs : List (Option Exp)) : Option Exp := sumOpt (some Exp.one :: inputs)

/-- A product of two inputs' quantities bounds the term of the two (none if either is absent). -/
theorem upperSum_termOf2 {a b : Option Exp} {qa qb : ℝ → ℝ} (ha : OptScale A r qa a) (hb : OptScale A r qb b)
    (na : Nonneg qa) (nb : Nonneg qb) : UpperSum A r (fun N => qa N * qb N) (keep [termOf [a, b]]) := by
  cases a with
  | none => exact upperSum_nil fun N hN => by simp [(ha : ∀ N : ℝ, 1 ≤ N → qa N = 0) N hN]
  | some a =>
    cases b with
    | none => exact upperSum_nil fun N hN => by simp [(hb : ∀ N : ℝ, 1 ≤ N → qb N = 0) N hN]
    | some b =>
      exact upperSum_single (upper_of_val_eq (upper_mul (ha : Upper A r qa a) (hb : Upper A r qb b) na nb)
        (by simp [termOf, sumOpt]))

/-- A quantity bounds the term of one input (none if it is absent). -/
theorem upperSum_termOf1 {a : Option Exp} {qa : ℝ → ℝ} (ha : OptScale A r qa a) :
    UpperSum A r qa (keep [termOf [a]]) := by
  cases a with
  | none => exact upperSum_nil fun N hN => by simp [(ha : ∀ N : ℝ, 1 ≤ N → qa N = 0) N hN]
  | some a => exact upperSum_single (upper_of_val_eq (ha : Upper A r qa a) (by simp [termOf, sumOpt]))

/-- The term of two inputs has the product of their quantities' scale (none if either is absent). -/
theorem optScale_termOf2 {a b : Option Exp} {qa qb : ℝ → ℝ} (ha : OptScale A r qa a) (hb : OptScale A r qb b)
    (na : Nonneg qa) (nb : Nonneg qb) : OptScale A r (fun N => qa N * qb N) (termOf [a, b]) := by
  cases a with
  | none => intro N hN; simp [termOf, sumOpt, (ha : ∀ N : ℝ, 1 ≤ N → qa N = 0) N hN]
  | some a =>
    cases b with
    | none => intro N hN; simp [termOf, sumOpt, (hb : ∀ N : ℝ, 1 ≤ N → qb N = 0) N hN]
    | some b =>
      exact upper_of_val_eq (upper_mul (ha : Upper A r qa a) (hb : Upper A r qb b) na nb) (by simp [termOf, sumOpt])

theorem optScale_termOf1 {a : Option Exp} {qa : ℝ → ℝ} (ha : OptScale A r qa a) : OptScale A r qa (termOf [a]) := by
  cases a with
  | none => exact ha
  | some a => exact upper_of_val_eq (ha : Upper A r qa a) (by simp [termOf, sumOpt])

/-- Terms each of a nonnegative quantity's scale (or absent with a zero quantity) bound any quantity at most a
    constant times the sum of theirs. -/
theorem upperSum_keep_of {q : ℝ → ℝ} : ∀ {qs : List (ℝ → ℝ)} {ts : List (Option Exp)},
    List.Forall₂ (fun q t => OptScale A r q t ∧ Nonneg q) qs ts → ∀ K : ℝ,
    (∀ N : ℝ, 1 ≤ N → q N ≤ K * (qs.map (· N)).sum) → UpperSum A r q (keep ts)
  | [], [], .nil, K, hq => upperSum_nil fun N hN => by simpa using hq N hN
  | q0 :: qs, t :: ts, .cons ⟨h0, nq0⟩ h, K, hq => by
    have nrest : Nonneg fun N => (qs.map (· N)).sum := fun N hN => by
      clear hq
      induction h with
      | nil => simp
      | cons hq' _ ih => simpa using add_nonneg (hq'.2 N hN) ih
    have u0 : UpperSum A r q0 (keep [t]) := by
      cases t with
      | none => exact upperSum_nil fun N hN => le_of_eq (h0 N hN)
      | some e => exact upperSum_single h0
    have ur := upperSum_keep_of h 1 (q := fun N => (qs.map (· N)).sum) fun N _ => by rw [one_mul]
    have e : keep (t :: ts) = keep [t] ++ keep ts := by cases t <;> rfl
    rw [e]
    refine upperSum_of_le (upperSum_append u0 ur (fun N _ => le_refl _)) K (fun N hN => ?_)
      (fun N hN => add_nonneg (nq0 N hN) (nrest N hN))
    simpa using hq N hN

/-- `delta` of a gain (claims.GAIN_DELTA's terms: the init part on dx, the step on x, the grown part on dx, the
    constant init part and grown part acting on dx): in the prop channel the grown part's term is routed to
    prop_grown (`actingRoutes`), everywhere else every term is kept. -/
theorem delta_gain_eq (op : OpInfo) (hk : op.kind = "gain") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (σ mu gr : Option Exp) (ctx : Ctx) :
    delta op (x :: xr) (dx :: dr) (some ⟨σ, mu, gr⟩) ctx = (do
      modify fun s => { s with emits := s.emits ++
        (if ctx.channel = "prop" then keep [termOf [gr, dx]] else []).map fun e => ("prop_grown", e) }
      pure (keep [termOf [σ, dx], termOf [mu, some x], if ctx.channel = "prop" then none else termOf [gr, dx]])) := by
  funext s
  by_cases hp : ctx.channel = "prop" <;>
  cases σ <;> cases mu <;> cases gr <;> cases dx <;>
    simp [delta, hk, hp, nth, need, Gen.gain, GAIN_DELTA, Claim.present, Claim.exponent, Claim.termValue, termOf,
      sumOpt, keep, emit_run, List.append_assoc] <;> rfl

/-- `delta` of a gain: claims.GAIN_DELTA, (x + dx)(w + dw) - x w = dx w + x dw + dx dw with w = w0 + G (init part
    sigma, grown part): ms ≤ K (qw qdx + qmu qx + qG qdx), the grown part's term routed away in the prop channel
    (the second-order dx dw is covered by the grown term). -/
theorem delta_gain_sound (op : OpInfo) (hk : op.kind = "gain") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (σ mu gr : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) (some ⟨σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qz qw qdx qmu qx qG : ℝ → ℝ) (hw : OptScale A r qw σ) (hdx : OptScale A r qdx dx) (hmu : OptScale A r qmu mu)
    (hx : Upper A r qx x) (hG : OptScale A r qG gr)
    (h0 : Nonneg qw ∧ Nonneg qdx ∧ Nonneg qmu ∧ Nonneg qx ∧ Nonneg qG) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qw N * qdx N + qmu N * qx N +
      (if ctx.channel = "prop" then 0 else qG N * qdx N))) : UpperSum A r qz ts := by
  rw [delta_gain_eq op hk x xr dx dr σ mu gr ctx] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨nw, ndx, nmu, nx, nG⟩ := h0
  have hz : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
  refine upperSum_keep_of (qs := [fun N => qw N * qdx N, fun N => qmu N * qx N,
    fun N => if ctx.channel = "prop" then 0 else qG N * qdx N])
    (.cons ⟨optScale_termOf2 hw hdx nw ndx, nonneg_mul nw ndx⟩
      (.cons ⟨optScale_termOf2 hmu (show OptScale A r qx (some x) from hx) nmu nx, nonneg_mul nmu nx⟩
      (.cons ⟨?_, fun N hN => ?_⟩ .nil))) K fun N hN => by simpa [add_assoc] using hid N hN
  · split_ifs
    · exact hz
    · exact optScale_termOf2 hG hdx nG ndx
  · split_ifs
    · exact le_refl 0
    · exact mul_nonneg (nG N hN) (ndx N hN)

set_option maxHeartbeats 16000000 in
/-- `delta` of `lerp` (claims.LERP_DELTA's terms: da; the init part on db and da; the step on a and b; the grown part
    on db and da): in prop the grown part's terms are routed to prop_grown, in prop_grown the (decorrelating) init
    part's to prop (`actingRoutes`), elsewhere every term is kept. -/
theorem delta_lerp_eq (op : OpInfo) (hk : op.kind = "lerp") (a b : Exp) (xr : List Exp) (da db : Option Exp)
    (dr : List (Option Exp)) (σ mu gr : Option Exp) (ctx : Ctx) :
    delta op (a :: b :: xr) (da :: db :: dr) (some ⟨σ, mu, gr⟩) ctx = (do
      modify fun s => { s with emits := s.emits ++
        (if ctx.channel = "prop_grown" then keep [termOf [σ, db], termOf [σ, da]] else []).map (fun e => ("prop", e)) ++
        (if ctx.channel = "prop" then keep [termOf [gr, db], termOf [gr, da]] else []).map fun e => ("prop_grown", e) }
      pure (keep [da, if ctx.channel = "prop_grown" then none else termOf [σ, db],
        if ctx.channel = "prop_grown" then none else termOf [σ, da], termOf [mu, some b], termOf [mu, some a],
        if ctx.channel = "prop" then none else termOf [gr, db], if ctx.channel = "prop" then none else termOf [gr, da]])) := by
  refine StateT.ext fun s => ?_
  by_cases hp : ctx.channel = "prop"
  · have hg : ctx.channel ≠ "prop_grown" := by rw [hp]; decide
    cases σ <;> cases mu <;> cases gr <;> cases da <;> cases db <;>
      simp [delta, hk, hp, hg, nth, need, Gen.lerp, GAIN_DELTA, Claim.present, Claim.exponent, Claim.termValue, termOf,
        sumOpt, keep, emit_run, List.append_assoc] <;>
      (try simp only [bind, Except.bind, pure, Except.pure, List.append_assoc]) <;> (try rfl)
  by_cases hg : ctx.channel = "prop_grown"
  · cases σ <;> cases mu <;> cases gr <;> cases da <;> cases db <;>
      simp [delta, hk, hp, hg, nth, need, Gen.lerp, GAIN_DELTA, Claim.present, Claim.exponent, Claim.termValue, termOf,
        sumOpt, keep, emit_run, List.append_assoc] <;>
      (try simp only [bind, Except.bind, pure, Except.pure, List.append_assoc]) <;> (try rfl)
  · cases σ <;> cases mu <;> cases gr <;> cases da <;> cases db <;>
      simp [delta, hk, hp, hg, nth, need, Gen.lerp, GAIN_DELTA, Claim.present, Claim.exponent, Claim.termValue, termOf,
        sumOpt, keep, emit_run, List.append_assoc] <;>
      (try simp only [bind, Except.bind, pure, Except.pure, List.append_assoc]) <;> (try rfl)

/-- `delta` of `lerp`: claims.LERP_DELTA, the change (1 - w) da + w db + dw (b - a) + dw (db - da): ms ≤ 7 Σ (…),
    the init part's terms routed away in prop_grown and the grown part's in prop. -/
theorem delta_lerp_sound (op : OpInfo) (hk : op.kind = "lerp") (a b : Exp) (xr : List Exp) (da db : Option Exp)
    (dr : List (Option Exp)) (σ mu gr : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (a :: b :: xr) (da :: db :: dr) (some ⟨σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qz qda qdb qw qmu qa qb qG : ℝ → ℝ) (hda : OptScale A r qda da) (hdb : OptScale A r qdb db)
    (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu) (ha : Upper A r qa a) (hb : Upper A r qb b)
    (hG : OptScale A r qG gr)
    (h0 : Nonneg qda ∧ Nonneg qdb ∧ Nonneg qw ∧ Nonneg qmu ∧ Nonneg qa ∧ Nonneg qb ∧ Nonneg qG) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qda N + (if ctx.channel = "prop_grown" then 0 else qw N * qdb N)
      + (if ctx.channel = "prop_grown" then 0 else qw N * qda N) + qmu N * qa N + qmu N * qb N
      + (if ctx.channel = "prop" then 0 else qG N * qdb N) + (if ctx.channel = "prop" then 0 else qG N * qda N))) :
    UpperSum A r qz ts := by
  rw [delta_lerp_eq op hk a b xr da db dr σ mu gr ctx] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨nda, ndb, nw, nmu, na, nb, nG⟩ := h0
  have hz : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
  -- a term kept or routed away
  have opt : ∀ (c : Prop) [Decidable c] {q : ℝ → ℝ} {t : Option Exp}, OptScale A r q t →
      OptScale A r (fun N => if c then 0 else q N) (if c then none else t) := by
    intro c _ q t ht
    split_ifs
    · exact hz
    · exact ht
  have nopt : ∀ (c : Prop) [Decidable c] {q : ℝ → ℝ}, Nonneg q → Nonneg (fun N => if c then 0 else q N) := by
    intro c _ q nq N hN
    split_ifs
    · exact le_refl 0
    · exact nq N hN
  refine upperSum_keep_of (.cons ⟨hda, nda⟩
    (.cons ⟨opt _ (optScale_termOf2 hw hdb nw ndb), nopt _ (nonneg_mul nw ndb)⟩
    (.cons ⟨opt _ (optScale_termOf2 hw hda nw nda), nopt _ (nonneg_mul nw nda)⟩
    (.cons ⟨optScale_termOf2 hmu (show OptScale A r qb (some b) from hb) nmu nb, nonneg_mul nmu nb⟩
    (.cons ⟨optScale_termOf2 hmu (show OptScale A r qa (some a) from ha) nmu na, nonneg_mul nmu na⟩
    (.cons ⟨opt _ (optScale_termOf2 hG hdb nG ndb), nopt _ (nonneg_mul nG ndb)⟩
    (.cons ⟨opt _ (optScale_termOf2 hG hda nG nda), nopt _ (nonneg_mul nG nda)⟩ .nil)))))))
    K fun N hN => by simpa [add_assoc, add_comm, add_left_comm] using hid N hN

/-- The bilinear change through `_product_delta` (claims.MUL_DELTA), each term shifted by the sum's gain `g`:
    ms ≤ K · G · (qda qb + qa qdb + qda qdb) with G of scale g (an absent factor is a zero quantity). -/
theorem productDelta_sound (a b da db : Option Exp) (g : Exp) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (productDelta a da b db g).run s = .ok (ts, s'))
    (qz qa qb qda qdb G : ℝ → ℝ) (ha : OptScale A r qa a) (hb : OptScale A r qb b) (hda : OptScale A r qda da)
    (hdb : OptScale A r qdb db) (hG : Upper A r G g)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qda ∧ Nonneg qdb ∧ Nonneg G) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (G N * (qda N * qb N + qa N * qdb N + qda N * qdb N))) :
    UpperSum A r qz ts := by
  rw [productDelta_eq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qa else if nm = "b" then qb else if nm = "da" then qda
    else if nm = "db" then qdb else fun _ => 0
  have hinner : UpperSum A r (fun N => qda N * qb N + qa N * qdb N + qda N * qdb N) ts0 := by
    refine present_sound_opt _ _ ts0 s s' h0' Q ?_ ?_ ?_ _ ⟨1, fun N hN => le_of_eq ?_⟩
    · intro n N hN
      have := h0.1 N hN; have := h0.2.1 N hN; have := h0.2.2.1 N hN; have := h0.2.2.2.1 N hN
      simp only [Q]; split_ifs <;> first | assumption | exact le_refl _
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] <;> first | exact ha | exact hda | exact hb | exact hdb
    · terms_ok MUL_DELTA
    · simp [claimSum, termProd, MUL_DELTA, Q]; ring
  have hn0 : Nonneg (fun N => qda N * qb N + qa N * qdb N + qda N * qdb N) := fun N hN => by
    have := h0.1 N hN; have := h0.2.1 N hN; have := h0.2.2.1 N hN; have := h0.2.2.2.1 N hN
    positivity
  exact upperSum_map_add hinner hG hn0 h0.2.2.2.2 K hid

/-- `delta` of a score contraction: the bilinear change (claims.MUL_DELTA) summed over the contracted coordinates
    with the sum's gain (`aligned_gain`, claims.EQUICORRELATED_SUM, `hag`) and the multiplier: ms ≤ K G kk (…) with
    G of the gain's scale. -/
theorem delta_contract_sound (op : OpInfo) (hk : op.kind = "contract") (o ag k : Exp) (ho : op.over = some o)
    (ctx : Ctx) (hf : ctx.factor = some k) (hag : alignedGain o ctx.assumptions.activationAlignment = pure ag)
    (a b : Exp) (xr : List Exp) (da db : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s = .ok (ts, s'))
    (qz qa qb qda qdb G kk : ℝ → ℝ) (ha : Upper A r qa a) (hb : Upper A r qb b) (hda : OptScale A r qda da)
    (hdb : OptScale A r qdb db) (hG : Upper A r G ag) (hkk : Upper A r kk k)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qda ∧ Nonneg qdb ∧ Nonneg G ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * ((G N * kk N) * (qda N * qb N + qa N * qdb N + qda N * qdb N))) :
    UpperSum A r qz ts := by
  have hsg := sumGains_of_alignedGain hag
  have heq : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s
      = ((fun ts => ts.map (·.add k)) <$> productDelta (some a) da (some b) db ag).run s := by
    rw [productDelta_eq]
    cases da <;> cases db <;>
      simp [delta, hk, ho, hf, hsg, maxList, nth, need, Claim.present, flatMap_singleton_map, List.map_map, Function.comp_def]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  have hinner := productDelta_sound (some a) (some b) da db ag s ts0 s' h0' (fun N => G N * (qda N * qb N + qa N * qdb N
    + qda N * qdb N)) qa qb qda qdb G ha hb hda hdb hG ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1⟩ 1
    (fun N hN => by simp)
  have hn0 : Nonneg (fun N => G N * (qda N * qb N + qa N * qdb N + qda N * qdb N)) := fun N hN => by
    have := h0.1 N hN; have := h0.2.1 N hN; have := h0.2.2.1 N hN; have := h0.2.2.2.1 N hN
    have := h0.2.2.2.2.1 N hN
    positivity
  exact upperSum_map_add hinner hkk hn0 h0.2.2.2.2.2 K fun N hN => (hid N hN).trans_eq (by ring)

/-- Changes of a list, each bounded by its own quantity: the rule's outputs per change, flattened, are bounded by the
    sum of the per-change bounds. -/
theorem mapM_flatten_upperSum {f : Option Exp → RuleM (List Exp)} {B : (ℝ → ℝ) → ℝ → ℝ}
    (hf : ∀ q dw s ms s', OptScale A r q dw → Nonneg q → (f dw).run s = .ok (ms, s') → UpperSum A r (B q) ms)
    {qs : List (ℝ → ℝ)} {dws : List (Option Exp)} (hq : List.Forall₂ (OptScale A r) qs dws) :
    (∀ q ∈ qs, Nonneg q) → ∀ {s ms s'}, (dws.mapM f).run s = .ok (ms, s') →
      UpperSum A r (fun N => (qs.map (B · N)).sum) ms.flatten := by
  induction hq with
  | nil =>
    intro _ s ms s' h
    rw [List.mapM_nil] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N _ => by simp
  | cons hd _ ih =>
    intro hn s ms s' h
    rw [List.mapM_cons] at h
    obtain ⟨m, s1, h1, h⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨ms', s2, h2, h⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    simp only [List.flatten_cons, List.map_cons, List.sum_cons]
    exact upperSum_append (hf _ _ _ _ _ hd (hn _ List.mem_cons_self) h1)
      (ih (fun q hq => hn q (List.mem_cons_of_mem _ hq)) h2) fun N _ => le_refl _

theorem sum_map_mul_mul (l : List (ℝ → ℝ)) (g c : ℝ → ℝ) (N : ℝ) :
    (l.map fun q => g N * (q N * c N)).sum = g N * ((l.map (· N)).sum * c N) := by
  induction l with
  | nil => simp
  | cons q l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- `averagedProductDelta`: claims.MUL_DELTA with the weights' changes `dws` (any number; each bounded by its own
    quantity in `qdas`, summed) at the alignment's gain `ag` (`G`), and the weights on the values' change at one of
    the value-change gains `u` (`G'`): the change it bounds is the one whose averaged values' change has the
    coherence of that gain (VALUE_CHANGE_COHERENCE's reading, a hypothesis here, not proved). -/
theorem averagedProductDelta_sound (hr : ∀ a, 0 ≤ r a) (w v kx ag u : Exp) (dws : List (Option Exp))
    (dv : Option Exp) (a : Assumptions) (gs : List Exp) (hag : alignedGain kx a.activationAlignment = pure ag)
    (hvg : valueChangeGains kx a = pure gs) (hu : u ∈ gs) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (averagedProductDelta w dws v dv kx a).run s = .ok (ts, s'))
    (qz qa qb qdb G G' : ℝ → ℝ) (qdas : List (ℝ → ℝ)) (ha : Upper A r qa w) (hb : Upper A r qb v)
    (hda : List.Forall₂ (OptScale A r) qdas dws) (hdb : OptScale A r qdb dv) (hG : Upper A r G ag)
    (hG' : Upper A r G' u)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ (∀ q ∈ qdas, Nonneg q) ∧ Nonneg qdb ∧ Nonneg G ∧ Nonneg G') (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N →
      qz N ≤ K * (G N * ((qdas.map (· N)).sum * (qb N + qdb N)) + G' N * (qa N * qdb N))) :
    UpperSum A r qz ts := by
  obtain ⟨na, nb, nda, ndb, nG, nG'⟩ := h0
  unfold averagedProductDelta at h
  simp only [hag, hvg, pure_bind] at h
  obtain ⟨moved, s3, h3, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨avg, s4, h4, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨second, s5, h5, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  have z : OptScale A r (fun _ => 0) none := fun _ _ => rfl
  have nz : Nonneg (fun _ : ℝ => (0 : ℝ)) := fun _ _ => le_refl _
  -- the weights' changes on the values, and on their change, with the alignment gain
  have hm0 : UpperSum A r (fun N => (qdas.map fun q => G N * (q N * qb N)).sum) moved.flatten :=
    mapM_flatten_upperSum (B := fun q N => G N * (q N * qb N))
      (fun q dw _ _ _ hq nq hrun => productDelta_sound none (some v) dw none ag _ _ _ hrun _ _ _ q _ G z hb hq z hG
        ⟨nz, nb, nq, nz, nG⟩ 1 fun N _ => by simp) hda nda h3
  have hm1 : UpperSum A r (fun N => (qdas.map fun q => G N * (q N * qdb N)).sum) second.flatten :=
    mapM_flatten_upperSum (B := fun q N => G N * (q N * qdb N))
      (fun q dw _ _ _ hq nq hrun => productDelta_sound none none dw dv ag _ _ _ hrun _ _ _ q _ G z z hq hdb hG
        ⟨nz, nz, nq, ndb, nG⟩ 1 fun N _ => by simp) hda nda h5
  -- the weights on the values' change: claims.MUL_DELTA's `a db` term, at the value-change gain `u`
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qa else if nm = "b" then qb else if nm = "db" then qdb
    else fun _ => 0
  have havg : UpperSum A r (fun N => qa N * qdb N) avg := by
    refine present_sound_opt _ _ avg s3 s4 h4 Q ?_ ?_ ?_ _ ⟨1, fun N hN => le_of_eq ?_⟩
    · intro n N hN
      have := na N hN; have := nb N hN; have := ndb N hN
      simp only [Q]; split_ifs <;> first | assumption | exact le_refl _
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> simp [Q] <;> first | exact ha | exact hb | exact hdb | exact z
    · terms_ok MUL_DELTA
    · simp [claimSum, termProd, MUL_DELTA, Q]
  have hval : UpperSum A r (fun N => G' N * (qa N * qdb N)) (avg.map (·.add u)) :=
    upperSum_map_add havg hG' (fun N hN => mul_nonneg (na N hN) (ndb N hN)) nG' 1 fun N _ => by simp
  have hval' : UpperSum A r (fun N => G' N * (qa N * qdb N)) (avg.flatMap fun t => gs.map t.add) :=
    upperSum_of_dominated hr hval fun t ht => by
      obtain ⟨t0, ht0, rfl⟩ := List.mem_map.mp ht
      exact ⟨t0.add u, List.mem_flatMap.mpr ⟨t0, ht0, List.mem_map.mpr ⟨u, hu, rfl⟩⟩, fun _ => le_refl _⟩
  have hall := upperSum_append (upperSum_append hm0 hval' (fun N _ => le_refl _)) hm1 (fun N _ => le_refl _)
  have hS : ∀ N : ℝ, 1 ≤ N → 0 ≤ (qdas.map (· N)).sum := fun N hN =>
    List.sum_nonneg fun x hx => by
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
      exact nda q hq N hN
  refine upperSum_of_le (by simpa using hall) K (fun N hN => (hid N hN).trans_eq ?_) fun N hN => ?_
  · simp only [sum_map_mul_mul]; ring
  · have := na N hN; have := nb N hN; have := hS N hN; have := ndb N hN; have := nG N hN; have := nG' N hN
    simp only [sum_map_mul_mul]
    positivity

/-- The alignment's gain is dominated by one of the value-change gains (`prune` keeps a dominating term), so the
    alignment's reading is the special case u ≥ ag of `averagedProductDelta_sound`. -/
theorem valueChangeGains_dominates {kx ag : Exp} {a : Assumptions} {gs : List Exp}
    (hag : alignedGain kx a.activationAlignment = pure ag) (hvg : valueChangeGains kx a = pure gs) :
    ∃ u ∈ gs, ∀ x, get ag x ≤ get u x := by
  have hagr : (alignedGain kx a.activationAlignment).run {} = .ok (ag, {}) := by rw [hag]; rfl
  have hsum : (sumGains kx a.activationAlignment).run {} = .ok ([ag], {}) := by
    unfold alignedGain at hagr
    obtain ⟨l, s1, hl, hm⟩ := run_bind_ok' _ _ _ _ _ hagr
    rcases l with _ | ⟨g, _ | ⟨g2, rest⟩⟩
    · cases hm
    · cases hm; exact hl
    · cases hm
  have h2 : (valueChangeGains kx a).run {} = .ok (gs, {}) := by rw [hvg]; rfl
  unfold valueChangeGains at h2
  obtain ⟨l1, s6, h6, h7⟩ := run_bind_ok' _ _ _ _ _ h2
  obtain ⟨l2, s7, -, h8⟩ := run_bind_ok' _ _ _ _ _ h7
  rw [hsum] at h6
  cases h6
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h8)
  exact prune_dominates _ ag (by simp)

/-- The `valueChangeGains` case the soundness theorem is about is reachable: independent alignment and
    `valueIndependence = 1/2` at `K = seq^1` give the gain `K^(3/4)`, strictly above the alignment's `K^(1/2)`
    (tests/test_coherence.py). -/
theorem valueChangeGains_beta_reachable :
    alignedGain [("seq", 1)] "independent"
        = pure (Exp.smul (1/2) [("seq", 1)]) ∧
    valueChangeGains [("seq", 1)] ({ activationAlignment := "independent", valueIndependence := "1/2" } : Assumptions)
        = pure [Exp.smul (3/4) [("seq", 1)]] :=
  ⟨eq_pure_of_run (pureLike_alignedGain _ _) (by decide +kernel),
   eq_pure_of_run (pureLike_valueChangeGains _ _) (by decide +kernel)⟩

/-- The alignment's bound `G` on the value term: a value-change gain `u` with `Upper G u` exists. -/
theorem upper_valueChangeGain (hr : ∀ a, 0 ≤ r a) {kx ag : Exp} {a : Assumptions} {gs : List Exp} {G : ℝ → ℝ}
    (hag : alignedGain kx a.activationAlignment = pure ag) (hvg : valueChangeGains kx a = pure gs)
    (hG : Upper A r G ag) : ∃ u ∈ gs, Upper A r G u := by
  obtain ⟨u, hu, hle⟩ := valueChangeGains_dominates hag hvg
  exact ⟨u, hu, upper_mono hr hG hle⟩

/-- `valueChangeGains` from its two sum gains: the alignment's single term `ag` and the values' own `gv`. -/
theorem sumGains_of_valueChangeGains {kx ag : Exp} {a : Assumptions} {gs : List Exp}
    (hsg : sumGains kx a.activationAlignment = pure [ag]) (hvg : valueChangeGains kx a = pure gs) :
    ∃ gv, sumGains kx a.valueIndependence = pure gv ∧ gs = prune (ag :: gv) := by
  obtain ⟨e, he⟩ := pureLike_sumGains kx a.valueIndependence Exp.one
  have hrun : (valueChangeGains kx a).run {} = .ok (gs, {}) := by rw [hvg]; rfl
  unfold valueChangeGains at hrun
  rw [hsg, he] at hrun
  cases e with
  | error x => cases hrun
  | ok gv =>
    refine ⟨gv, he, ?_⟩
    have := congrArg (fun r : Except String (List Exp × Effects) => match r with | .ok p => some p.1 | _ => none) hrun
    simpa using this.symm

/-- `delta` of the attention average (`averagedProductDelta_sound` with the probabilities' one change): the
    probabilities' change at the alignment's gain, the values' change at a value-change gain `u` (`G'`). -/
theorem delta_attend_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "attend") (kx ag u : Exp)
    (gs : List Exp) (hkeys : op.keys = some kx) (ctx : Ctx)
    (hag : alignedGain kx ctx.assumptions.activationAlignment = pure ag)
    (hvg : valueChangeGains kx ctx.assumptions = pure gs) (hu : u ∈ gs)
    (a b : Exp) (xr : List Exp) (da db : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s = .ok (ts, s'))
    (qz qa qb qda qdb G G' : ℝ → ℝ) (ha : Upper A r qa a) (hb : Upper A r qb b) (hda : OptScale A r qda da)
    (hdb : OptScale A r qdb db) (hG : Upper A r G ag) (hG' : Upper A r G' u)
    (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qda ∧ Nonneg qdb ∧ Nonneg G ∧ Nonneg G') (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (G N * (qda N * qb N + qda N * qdb N) + G' N * (qa N * qdb N))) :
    UpperSum A r qz ts := by
  have hsg := sumGains_of_alignedGain hag
  have heq : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s
      = (averagedProductDelta a [da] b db kx ctx.assumptions).run s := by
    obtain ⟨gv, hsv, rfl⟩ := sumGains_of_valueChangeGains hsg hvg
    cases da <;> cases db <;>
      simp [delta, hk, hkeys, hsg, maxList, hsv, hag, valueChangeGains, averagedProductDelta, productDelta, nth, need,
        Claim.present, Gen.softmaxVisible, flatMap_singleton_map]
  rw [heq] at h
  obtain ⟨na, nb, nda, ndb, nG, nG'⟩ := h0
  exact averagedProductDelta_sound hr a b kx ag u [da] db _ gs hag hvg hu s ts s' h qz qa qb qdb G G' [qda] ha hb
    (.cons hda .nil) hdb hG hG' ⟨na, nb, by simpa using nda, ndb, nG, nG'⟩ K
    fun N hN => (hid N hN).trans_eq (by
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]; ring)

/-! ### shape ops: a change passes through (up to a constant, or the fixed multiplier) -/

theorem upperSum_one_input {q qd : ℝ → ℝ} {d : Option Exp} {ts : List Exp} (hd : OptScale A r qd d)
    (hts : ts = (d.map (one.add ·)).toList) (h0 : Nonneg qd) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * qd N) :
    UpperSum A r q ts := by
  subst hts
  cases d with
  | none =>
    exact upperSum_nil fun N hN => by have := (hd : ∀ N : ℝ, 1 ≤ N → qd N = 0) N hN; simpa [this] using hid N hN
  | some e =>
    exact upperSum_single (upper_of_val_eq (upper_of_single (hd : Upper A r qd e) K hid h0) (by simp))

/-- `delta` of a reshape / slice: claims.RESHAPE_FORWARD / SELECT_FORWARD applied to the change. -/
theorem delta_reshape_sound (op : OpInfo) (hk : op.kind = "reshape") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ) (hdx : OptScale A r qdx dx)
    (h0 : Nonneg qdx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * qdx N) : UpperSum A r qz ts := by
  cases hse : op.selectsEntries <;> cases dx <;>
    simp [delta, hk, hse, nth, need, Claim.present, Claim.exponent, Claim.termValue, RESHAPE_FORWARD,
      SELECT_FORWARD] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> exact upperSum_one_input hdx rfl h0 K hid

/-- `delta` of `expand`: claims.EXPAND_FORWARD applied to the change. -/
theorem delta_expand_sound (op : OpInfo) (hk : op.kind = "expand") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ) (hdx : OptScale A r qdx dx)
    (h0 : Nonneg qdx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * qdx N) : UpperSum A r qz ts := by
  cases dx <;> simp [delta, hk, nth, need, Claim.present, Claim.exponent, Claim.termValue, EXPAND_FORWARD] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> exact upperSum_one_input hdx rfl h0 K hid

/-- `delta` of RoPE: claims.ROPE_ROTATION (linear and norm-preserving: the change rotates alike). -/
theorem delta_rope_sound (op : OpInfo) (hk : op.kind = "rope") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ) (hdx : OptScale A r qdx dx)
    (h0 : Nonneg qdx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * qdx N) : UpperSum A r qz ts := by
  cases dx <;> simp [delta, hk, nth, need, Claim.exponent, Claim.termValue, ROPE_ROTATION] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> exact upperSum_one_input hdx rfl h0 K hid

/-- `delta` of `offset` (x + c): claims.ADD_BOUND with the constant's change absent. -/
theorem delta_offset_sound (op : OpInfo) (hk : op.kind = "offset") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ) (hdx : OptScale A r qdx dx)
    (h0 : Nonneg qdx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * qdx N) : UpperSum A r qz ts := by
  cases dx <;> simp [delta, hk, nth, need, Claim.present, Claim.exponent, Claim.termValue, ADD_BOUND] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> exact upperSum_one_input hdx rfl h0 K hid

/-- `delta` of `stream` (the same tensor: its change). -/
theorem delta_stream_sound (op : OpInfo) (hk : op.kind = "stream") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ) (hdx : OptScale A r qdx dx)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ qdx N) : UpperSum A r qz ts := by
  cases dx with
  | none =>
    simp [delta, hk, nth, need, keep] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N hN => by have := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN; linarith [hid N hN]
  | some d =>
    simp [delta, hk, nth, need, keep] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨C, hC⟩ := (hdx : Upper A r qdx d)
    exact ⟨C, fun N hN => by simpa using (hid N hN).trans (hC N hN)⟩

/-- `delta` of `scale` (a fixed multiplier k, kk = k²): claims.GAIN_FORWARD applied to the change. -/
theorem delta_scale_sound (op : OpInfo) (hk : op.kind = "scale") (k : Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s'))
    (qz qdx kk : ℝ → ℝ) (hdx : OptScale A r qdx dx) (hkk : Upper A r kk k) (h0 : Nonneg qdx ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = kk N * qdx N) : UpperSum A r qz ts := by
  have heq : (delta op (x :: xr) (dx :: dr) p ctx).run s
      = (GAIN_FORWARD.present [("sigma", some k), ("x", dx)]).run s := by
    rw [← claimTerms_opts]
    simp [delta, hk, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then kk else if nm = "x" then qdx else fun _ => 0
  refine present_sound_opt _ _ ts s s' h Q ?_ ?_ ?_ qz ⟨1, fun N hN => le_of_eq ?_⟩
  · intro n N hN
    have := h0.1 N hN; have := h0.2 N hN
    simp only [Q]; split_ifs <;> first | assumption | exact le_refl _
  · intro p hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> simp [Q] <;> first | exact hkk | exact hdx
  · terms_ok GAIN_FORWARD
  · simp [claimSum, termProd, GAIN_FORWARD, Q, hid N hN]

end TensorEngine.Rules
