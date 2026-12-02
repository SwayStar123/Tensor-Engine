/- Bridges from the per-op delta theorems to the change graph: `DeltaHyp` packages, op kind by op kind, the
   hypotheses of the per-op delta theorem for every channel; `deltaHyp_sound` derives the node's channel soundness
   (`DeltaChannelsSound`), using that no op outside `emittingKinds` emits (`ke_delta`) so `deltaChannels` of any other op is
   its four channels' delta terms; `change_graph_sound_of_claims` instantiates the change graph theorem for whole
   graphs. The norm's delta reads its input's EXACT forward scale (a lower bound), which upper-bound propagation does
   not supply: it has no constructor here. -/
import TensorEngine.Proofs.RuleCheck.ChannelGraph
import TensorEngine.Proofs.RuleCheck.Delta
import TensorEngine.Proofs.RuleCheck.Delta2
import TensorEngine.Proofs.RuleCheck.Delta3
import TensorEngine.Proofs.RuleCheck.Delta4
import TensorEngine.Proofs.RuleCheck.NoEmit
import TensorEngine.Proofs.RuleCheck.PerOp6Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The terms each channel of `deltaChannels_of_eqs` reads: its own, then those routed to it, as one `keep`. -/
macro "chan_simp" : tactic => `(tactic| simp only [List.map_append, List.filter_append, filter_map_tag,
  String.reduceEq, ↓reduceIte, List.append_nil, List.nil_append, ← keep_append, List.cons_append])

/-- A routed map's hypothesis in a concrete channel, with its terms' quantities summed. -/
macro "acted_simp" : tactic => `(tactic| simp only [actedQ, muQ, chq, Bool.false_eq_true, ↓reduceIte, List.map_cons,
  List.map_nil, List.sum_cons, List.sum_nil])

/-- `deltaChannels` of an op that emits nothing: its four channels' delta terms, each run as solve runs it. -/
theorem deltaChannels_split (op : OpInfo) (hk : op.kind ∉ emittingKinds)
    (xs : List Exp) (dS dL dP dG : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (tS tL tP tG : List Exp) (s' : Effects)
    (h : (deltaChannels op xs dS dL dP dG p ctx).run s = .ok ((tS, tL, tP, tG), s')) :
    (∃ s1, (delta op xs dS (chParam p 0) { ctx with channel := chName 0 }).run s = .ok (tS, s1)) ∧
    (∃ s1 s2, (delta op xs dL (chParam p 1) { ctx with channel := chName 1 }).run s1 = .ok (tL, s2)) ∧
    (∃ s2 s3, (delta op xs dP (chParam p 2) { ctx with channel := chName 2 }).run s2 = .ok (tP, s3)) ∧
    (∃ s3 s4, (delta op xs dG (chParam p 3) { ctx with channel := chName 3 }).run s3 = .ok (tG, s4)) := by
  unfold deltaChannels at h
  obtain ⟨s0, s0', hget, h⟩ := run_bind_ok' _ _ _ _ _ h
  change Except.ok (s, s) = Except.ok (s0, s0') at hget
  cases hget
  dsimp only at h
  obtain ⟨a, s1, h1, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨b, s2, h2, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨c, s3, h3, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨d, s4, h4, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨s5, s5', hget2, h⟩ := run_bind_ok' _ _ _ _ _ h
  change Except.ok (s4, s4) = Except.ok (s5, s5') at hget2
  cases hget2
  have k1 := ke_delta op hk _ _ _ _ s a s1 h1
  have k2 := ke_delta op hk _ _ _ _ s1 b s2 h2
  have k3 := ke_delta op hk _ _ _ _ s2 c s3 h3
  have k4 := ke_delta op hk _ _ _ _ s3 d s4 h4
  have hdrop : s4.emits.drop s.emits.length = [] := by
    rw [k4, k3, k2, k1]; simp
  simp only [hdrop, List.filter_nil, List.map_nil, List.append_nil] at h
  obtain ⟨hts, -⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hts
  exact ⟨⟨s1, h1⟩, ⟨s1, s2, h2⟩, ⟨s2, s3, h3⟩, ⟨s3, s4, h4⟩⟩

/-- Channel soundness of a non-emitting op from the soundness of each channel's delta. -/
theorem deltaChannelsSound_of_channels {op : OpInfo} (hk : op.kind ∉ emittingKinds)
    {p : Option ParamScales} {ctx : Ctx}
    {qIn : List ChangeQ} {qOut : ChangeQ}
    (hch : ∀ c : Fin 4, ∀ vs : List ChangeVal, List.Forall₂ (ChangeR A r) qIn vs → ∀ s ts s',
      (delta op (vs.map (·.1)) (vs.map (chv · c)) (chParam p c) { ctx with channel := chName c }).run s = .ok (ts, s') →
      UpperSum A r (chq qOut c) ts) :
    DeltaChannelsSound A r op p ctx qIn qOut := by
  intro vs hvs tS tL tP tG de h
  obtain ⟨⟨s1, h1⟩, ⟨s1', s2, h2⟩, ⟨s2', s3, h3⟩, ⟨s3', s4, h4⟩⟩ :=
    deltaChannels_split op hk _ _ _ _ _ p ctx {} tS tL tP tG de h
  exact ⟨hch 0 vs hvs _ _ _ h1, hch 1 vs hvs _ _ _ h2, hch 2 vs hvs _ _ _ h3, hch 3 vs hvs _ _ _ h4⟩

/-- `deltaChannels` from each channel's delta as a computation: its emits, then its terms. -/
theorem deltaChannels_of_eqs (op : OpInfo) (xs : List Exp) (dS dL dP dG : List (Option Exp)) (p : Option ParamScales)
    (ctx : Ctx) (E0 E1 E2 E3 : List (String × Exp)) (T0 T1 T2 T3 : List Exp)
    (e0 : delta op xs dS p { ctx with channel := "shared" }
      = (do modify fun s => { s with emits := s.emits ++ E0 }; pure T0))
    (e1 : delta op xs dL (p.map fun q => ({ q with mu := none } : ParamScales)) { ctx with channel := "local" }
      = (do modify fun s => { s with emits := s.emits ++ E1 }; pure T1))
    (e2 : delta op xs dP (p.map fun q => ({ q with mu := none } : ParamScales)) { ctx with channel := "prop" }
      = (do modify fun s => { s with emits := s.emits ++ E2 }; pure T2))
    (e3 : delta op xs dG (p.map fun q => ({ q with mu := none } : ParamScales)) { ctx with channel := "prop_grown" }
      = (do modify fun s => { s with emits := s.emits ++ E3 }; pure T3))
    (s : Effects) (tS tL tP tG : List Exp) (s' : Effects)
    (h : (deltaChannels op xs dS dL dP dG p ctx).run s = .ok ((tS, tL, tP, tG), s')) :
    tS = T0 ++ ((E0 ++ E1 ++ E2 ++ E3).filter (·.1 == "shared")).map (·.2) ∧
    tL = T1 ++ ((E0 ++ E1 ++ E2 ++ E3).filter (·.1 == "local")).map (·.2) ∧
    tP = T2 ++ ((E0 ++ E1 ++ E2 ++ E3).filter (·.1 == "prop")).map (·.2) ∧
    tG = T3 ++ ((E0 ++ E1 ++ E2 ++ E3).filter (·.1 == "prop_grown")).map (·.2) := by
  simp [deltaChannels, e0, e1, e2, e3] at h
  obtain ⟨hts, -⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hts
  simp [List.append_assoc]

/-- The gain's node: per channel the constant init part and the grown part acting on the input change, routed by
    `actingRoutes` (the grown part of the prop change to prop_grown), plus the step on the input (shared). -/
theorem deltaHyp_gain_sound {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
    {qz : ChangeQ} {qw qmu qG : ℝ → ℝ} (hk : op.kind = "gain") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
    (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ ∀ c, Nonneg (chq q1 c)) (K : ℝ)
    (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (qw N * actedQ q1 false true c N + muQ qmu c N * q1.1 N +
      qG N * actedQ q1 false false c N)) :
    DeltaChannelsSound A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: rest) qz := by
  intro vs hvs tS tL tP tG de h
  cases hvs with
  | @cons _ v1 _ vs' h1 _ =>
    obtain ⟨x, dS, dL, dP, dG⟩ := v1
    obtain ⟨hx, hdS, hdL, hdP, hdG⟩ := h1
    simp only [List.map_cons] at h
    obtain ⟨nw, nmu, nG, nx, nc⟩ := hn
    have eq := fun (c : String) (m d : Option Exp) (dr : List (Option Exp)) =>
      delta_gain_eq op hk x (vs'.map (·.1)) d dr σ m gr { ctx with channel := c }
    obtain ⟨rfl, rfl, rfl, rfl⟩ := deltaChannels_of_eqs op _ _ _ _ _ _ ctx _ _ _ _ _ _ _ _
      (eq "shared" mu dS _) (eq "local" none dL _) (eq "prop" none dP _) (eq "prop_grown" none dG _) {} tS tL tP tG de h
    have hx' : OptScale A r q1.1 (some x) := hx
    have hz : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
    have n0 : Nonneg (fun _ => (0 : ℝ)) := fun _ _ => le_refl 0
    have t2 := fun {a b : Option Exp} {qa qb : ℝ → ℝ} (ha : OptScale A r qa a) (hb : OptScale A r qb b)
      (na : Nonneg qa) (nb : Nonneg qb) => (⟨optScale_termOf2 ha hb na nb, nonneg_mul na nb⟩ :
        OptScale A r (fun N => qa N * qb N) (termOf [a, b]) ∧ Nonneg fun N => qa N * qb N)
    refine ⟨?_, ?_, ?_, ?_⟩
    · chan_simp
      exact upperSum_keep_of (.cons (t2 hw hdS nw (nc 0)) (.cons (t2 hmu hx' nmu nx) (.cons (t2 hG hdS nG (nc 0)) .nil)))
        K fun N hN => (hid 0 N hN).trans_eq (by acted_simp; ring)
    · chan_simp
      exact upperSum_keep_of (.cons (t2 hw hdL nw (nc 1)) (.cons (t2 hz hx' n0 nx) (.cons (t2 hG hdL nG (nc 1)) .nil)))
        K fun N hN => (hid 1 N hN).trans_eq (by acted_simp; ring)
    · chan_simp
      exact upperSum_keep_of (.cons (t2 hw hdP nw (nc 2)) (.cons (t2 hz hx' n0 nx) (.cons ⟨hz, n0⟩ .nil)))
        K fun N hN => (hid 2 N hN).trans_eq (by acted_simp; ring)
    · -- prop_grown: its own terms, then the grown part on the prop change the prop call routed to it
      chan_simp
      exact upperSum_keep_of (.cons (t2 hw hdG nw (nc 3)) (.cons (t2 hz hx' n0 nx) (.cons (t2 hG hdG nG (nc 3))
        (.cons (t2 hG hdP nG (nc 2)) .nil))))
        K fun N hN => (hid 3 N hN).trans_eq (by acted_simp; ring)

/-- The lerp's node: per channel its own input change, the decorrelating init part and the grown part acting on both
    inputs' changes, routed by `actingRoutes` (prop's grown part to prop_grown, prop_grown's init part to prop), plus
    the step on both inputs (shared). -/
theorem deltaHyp_lerp_sound {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ}
    {qz : ChangeQ} {qw qmu qG : ℝ → ℝ} (hk : op.kind = "lerp") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
    (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧
      ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
    (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + qw N * actedQ q2 true true c N +
      qw N * actedQ q1 true true c N + muQ qmu c N * q1.1 N + muQ qmu c N * q2.1 N +
      qG N * actedQ q2 true false c N + qG N * actedQ q1 true false c N)) :
    DeltaChannelsSound A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: q2 :: rest) qz := by
  intro vs hvs tS tL tP tG de h
  cases hvs with
  | @cons _ v1 _ vs1 h1 hvs =>
  cases hvs with
  | @cons _ v2 _ vs' h2 _ =>
    obtain ⟨a, aS, aL, aP, aG⟩ := v1
    obtain ⟨b, bS, bL, bP, bG⟩ := v2
    obtain ⟨ha, haS, haL, haP, haG⟩ := h1
    obtain ⟨hb, hbS, hbL, hbP, hbG⟩ := h2
    simp only [List.map_cons] at h
    obtain ⟨nw, nmu, nG, na, nb, nc⟩ := hn
    have eq := fun (c : String) (m da db : Option Exp) (dr : List (Option Exp)) =>
      delta_lerp_eq op hk a b (vs'.map (·.1)) da db dr σ m gr { ctx with channel := c }
    obtain ⟨rfl, rfl, rfl, rfl⟩ := deltaChannels_of_eqs op _ _ _ _ _ _ ctx _ _ _ _ _ _ _ _
      (by simpa only [List.append_assoc] using eq "shared" mu aS bS (vs'.map (·.2.1)))
      (by simpa only [List.append_assoc, Option.map_some] using eq "local" none aL bL (vs'.map (·.2.2.1)))
      (by simpa only [List.append_assoc, Option.map_some] using eq "prop" none aP bP (vs'.map (·.2.2.2.1)))
      (by simpa only [List.append_assoc, Option.map_some] using eq "prop_grown" none aG bG (vs'.map (·.2.2.2.2))) {} tS tL tP tG de h
    have ha' : OptScale A r q1.1 (some a) := ha
    have hb' : OptScale A r q2.1 (some b) := hb
    have hz : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
    have n0 : Nonneg (fun _ => (0 : ℝ)) := fun _ _ => le_refl 0
    have t1 := fun {a : Option Exp} {qa : ℝ → ℝ} (ha : OptScale A r qa a) (na : Nonneg qa) =>
      (⟨optScale_termOf1 ha, na⟩ : OptScale A r qa (termOf [a]) ∧ Nonneg qa)
    have t2 := fun {a b : Option Exp} {qa qb : ℝ → ℝ} (ha : OptScale A r qa a) (hb : OptScale A r qb b)
      (na : Nonneg qa) (nb : Nonneg qb) => (⟨optScale_termOf2 ha hb na nb, nonneg_mul na nb⟩ :
        OptScale A r (fun N => qa N * qb N) (termOf [a, b]) ∧ Nonneg fun N => qa N * qb N)
    have z : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) ∧ Nonneg (fun _ => (0 : ℝ)) := ⟨hz, n0⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · chan_simp
      exact upperSum_keep_of (.cons (t1 haS (nc 0).1) (.cons (t2 hw hbS nw (nc 0).2) (.cons (t2 hw haS nw (nc 0).1)
        (.cons (t2 hmu ha' nmu na) (.cons (t2 hmu hb' nmu nb) (.cons (t2 hG hbS nG (nc 0).2)
        (.cons (t2 hG haS nG (nc 0).1) .nil))))))) K fun N hN => (hid 0 N hN).trans_eq (by acted_simp; ring)
    · chan_simp
      exact upperSum_keep_of (.cons (t1 haL (nc 1).1) (.cons (t2 hw hbL nw (nc 1).2) (.cons (t2 hw haL nw (nc 1).1)
        (.cons (t2 hz ha' n0 na) (.cons (t2 hz hb' n0 nb) (.cons (t2 hG hbL nG (nc 1).2)
        (.cons (t2 hG haL nG (nc 1).1) .nil))))))) K fun N hN => (hid 1 N hN).trans_eq (by acted_simp; ring)
    · -- prop: its own init part, then the init part on the prop_grown changes the prop_grown call routed to it
      chan_simp
      exact upperSum_keep_of (.cons (t1 haP (nc 2).1) (.cons (t2 hw hbP nw (nc 2).2) (.cons (t2 hw haP nw (nc 2).1)
        (.cons (t2 hz ha' n0 na) (.cons (t2 hz hb' n0 nb) (.cons z (.cons z
        (.cons (t2 hw hbG nw (nc 3).2) (.cons (t2 hw haG nw (nc 3).1) .nil)))))))))
        K fun N hN => (hid 2 N hN).trans_eq (by acted_simp; ring)
    · -- prop_grown: its own grown part, then the grown part on the prop changes the prop call routed to it
      chan_simp
      exact upperSum_keep_of (.cons (t1 haG (nc 3).1) (.cons z (.cons z
        (.cons (t2 hz ha' n0 na) (.cons (t2 hz hb' n0 nb) (.cons (t2 hG hbG nG (nc 3).2)
        (.cons (t2 hG haG nG (nc 3).1) (.cons (t2 hG hbP nG (nc 2).2) (.cons (t2 hG haP nG (nc 2).1) .nil)))))))))
        K fun N hN => (hid 3 N hN).trans_eq (by acted_simp; ring)

/-- The linear map's node: its channels from `deltaChannels_linear_sound`. -/
theorem deltaHyp_linear_sound {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ}
    {rest : List ChangeQ} {qz : ChangeQ} {st : String} {rk : Option RankSetting} {gs : List Exp} {pg k : Exp}
    {qmu qG s2 kk Gq P : ℝ → ℝ}
    (hk : op.kind = "linear") (hst : structureOf op ctx.assumptions = pure st)
    (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : linearUpdateGains op st rk = pure gs) (hf : ctx.factor = some k)
    (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg) (hmu : OptScale A r qmu mu)
    (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg)
    (hGq : UpperSum A r Gq gs)
    (hn : Nonneg q1.1 ∧ (∀ c, Nonneg (chq q1 c)) ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧ Nonneg Gq ∧
      Nonneg P) (K : ℝ)
    (hidS : ∀ N : ℝ, 1 ≤ N → chq qz 0 N ≤ K * (Gq N * (kk N * qmu N * q1.1 N) + Gq N * (kk N * qG N * chq q1 0 N)))
    (hidL : ∀ N : ℝ, 1 ≤ N → chq qz 1 N ≤ K * (kk N * s2 N * P N * chq q1 1 N + Gq N * (kk N * qG N * chq q1 1 N)
      + kk N * s2 N * P N * chq q1 0 N))
    (hidP : ∀ N : ℝ, 1 ≤ N → chq qz 2 N ≤ K * (kk N * s2 N * P N * (chq q1 2 N + chq q1 3 N)))
    (hidG : ∀ N : ℝ, 1 ≤ N → chq qz 3 N ≤ K * (Gq N * (kk N * qG N * (chq q1 2 N + chq q1 3 N))))
    (hplain : Plain op) :
    DeltaChannelsSound A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz := by
  intro vs hvs tS tL tP tG de h
  cases hvs with
  | @cons _ v1 _ vs' h1 _ =>
    obtain ⟨x, dS, dL, dP, dG⟩ := v1
    obtain ⟨hx, hdS, hdL, hdP, hdG⟩ := h1
    simp only [List.map_cons] at h
    obtain ⟨n1, nc, nmu, nG, ns2, nkk, nGq, nPP⟩ := hn
    exact deltaChannels_linear_sound op hk ctx _ hst _ hrank _ hug _ _ hf hpg x σ mu gr dS dL dP dG _ _ _ _ _ {} tS tL
      tP tG de h _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hx hdS hdL hdP hdG hmu hG hs2 hkk hP hGq
      ⟨n1, nc 0, nc 1, nc 2, nc 3, nmu, nG, ns2, nkk, nGq, nPP⟩ K hidS hidL hidP hidG hplain

theorem delta_concat_eval (op : OpInfo) (hk : op.kind = "concat") (xs : List Exp) (dxs : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) : delta op xs dxs p ctx = eval { op, xs, dxs, p, ctx } Gen.concat.delta := by
  simp [delta, hk]

/-- `delta` of `concat` is `concat` of the input changes, given the dominant size (`concat_delta_eq`); it fails if a
    change is missing. -/
theorem delta_concat_run (op : OpInfo) (hk : op.kind = "concat") (tot : Exp) (htot : dominantInputSize op = pure tot)
    (xs : List Exp) (dxs : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    delta op xs dxs p ctx = if op.inputSizes.length ≤ dxs.length then concat op dxs else throw "missing dxs[i]" := by
  rw [delta_concat_eval op hk]
  exact concat_delta_eq { op, xs, dxs, p, ctx } tot htot

/-- On the eps-free, non-L2 branch with no input change, a successful `delta` returns the gain step when present. -/
theorem delta_norm_none_terms (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2") (x : Exp) (xr : List Exp)
    (dr : List (Option Exp)) (σ : Exp) (mu gr : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (none :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s = .ok (ts, s')) : ts = mu.toList := by
  have hrun : delta op (x :: xr) (none :: dr) (some ⟨some σ, mu, gr⟩) ctx = pure mu.toList := by
    simp [delta, hk, hfb, hzg, nth, need, holds, Env.str, hl, normOutput_rms op hl σ mu gr] <;> cases mu <;> rfl
  rw [hrun] at h
  exact (Prod.mk.inj (ok_pure_inj h)).1.symm

/-- The norm's node: per channel, the relative change of its input (bounded below at `ctx.exact`) through the gain,
    or the saturated bound, plus the gain's own step. -/
theorem deltaHyp_normRms_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx}
    {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ} {xe : Exp} {qg qmu : ℝ → ℝ} {qrel : Fin 4 → ℝ → ℝ}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2")
    (hxe : ctx.exact = some xe)
    (hx : Lower A r q1.1 xe) (hg : Upper A r qg σ) (hmu : OptScale A r qmu mu)
    (h0 : Nonneg qg ∧ Nonneg qmu ∧ ∀ c, Nonneg (qrel c) ∧ Nonneg (chq q1 c))
    (K1 K2 : ℝ) (hrel1 : ∀ c (N : ℝ), 1 ≤ N → qrel c N * q1.1 N ≤ K1 * (qg N * chq q1 c N))
    (hrel2 : ∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2 * qg N)
    (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ qrel c N + muQ qmu c N) :
    DeltaChannelsSound A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz := by
  refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
  cases hvs with
  | @cons _ v1 _ vs' h1 _ =>
    simp only [List.map_cons] at h
    rw [chParam_some] at h
    have hch := h1.ch c
    revert h hch
    generalize chv v1 c = d
    intro h hch
    cases d with
    | some d =>
      exact delta_norm_rms_sound hr op hk hfb hzg hl _ _ d _ σ _ gr { ctx with channel := chName c } xe hxe s ts s' h
        (chq qz c) (qrel c) (muQ qmu c) qg (chq q1 c) q1.1 hg hch hx (muQ_scale' hmu c)
        ⟨h0.1, (h0.2.2 c).2, (h0.2.2 c).1, muQ_nonneg h0.2.1 c⟩ K1 K2 (hrel1 c) (hrel2 c) (hid c)
    | none =>
      rw [delta_norm_none_terms op hk hfb hzg hl _ _ _ σ _ gr _ s ts s' h]
      -- no input change: the relative part vanishes (the input is bounded below)
      have hrel0 : ∀ N : ℝ, 1 ≤ N → qrel c N ≤ 0 := fun N hN => by
        obtain ⟨cx, hcx, hCx⟩ := hx
        have hpos : 0 < q1.1 N := lt_of_lt_of_le (mul_pos hcx (Real.rpow_pos_of_pos (by linarith) _)) (hCx N hN)
        have h1 := hrel1 c N hN
        rw [(hch : ∀ N : ℝ, 1 ≤ N → chq q1 c N = 0) N hN, mul_zero, mul_zero] at h1
        nlinarith [(h0.2.2 c).1 N hN]
      have hmu' := muQ_scale' hmu c
      revert hmu'
      generalize (if c = 0 then mu else none) = m
      intro hmu'
      cases m with
      | none =>
        refine upperSum_nil fun N hN => ?_
        have := hid c N hN
        have := hrel0 N hN
        have := (hmu' : ∀ N : ℝ, 1 ≤ N → muQ qmu c N = 0) N hN
        linarith
      | some m =>
        simp only [Option.toList_some]
        refine upperSum_single (upper_of_single hmu' 1 (fun N hN => ?_) (muQ_nonneg h0.2.1 c))
        have := hid c N hN
        have := hrel0 N hN
        linarith

/-- Bounds the norm's change on its eps-free branch by the capped input change and the gain step on normalised entries.
    The input lower bound and both change bounds are hypotheses on the observed init or training endpoints.
    The gain term covers nonzero steps even at fixed input. -/
theorem delta_norm_gen_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hzg : op.zeroGain = false)
    (p : Option ParamScales) (g shift : Exp) (hno : normOutput op p = pure g) (hshift : l2Shift op = pure shift)
    (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp))
    (ctx : Ctx) (xe : Exp) (hxe : ctx.exact = some xe) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s'))
    (qdy qrel qmu qg qdx qx : ℝ → ℝ) (hg : Upper A r qg g) (hdx : OptScale A r qdx dx) (hx : Lower A r qx xe)
    (hmu : OptScale A r qmu (normGainUpdate op shift (p.bind (·.mu))))
    (h0 : Nonneg qg ∧ Nonneg qdx ∧ Nonneg qrel ∧ Nonneg qmu) (K1 K2 : ℝ)
    (hrel1 : ∀ N : ℝ, 1 ≤ N → qrel N * qx N ≤ K1 * (qg N * qdx N)) (hrel2 : ∀ N : ℝ, 1 ≤ N → qrel N ≤ K2 * qg N)
    (hid : ∀ N : ℝ, 1 ≤ N → qdy N ≤ qrel N + qmu N) : UpperSum A r qdy ts := by
  have hts : ts = keep [dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g),
      normGainUpdate op shift (p.bind (·.mu))] := by
    rw [delta_norm_run op hk hfb hzg p g shift hno hshift x xr dx dr ctx xe hxe] at h
    exact (Prod.mk.inj (ok_pure_inj h)).1.symm
  subst hts
  -- the change part: present iff the input changes
  have hpart : ∀ N : ℝ, 1 ≤ N → qdx N = 0 → qrel N ≤ 0 := fun N hN hz => by
    obtain ⟨cx, hcx, hCx⟩ := hx
    have hpos : 0 < qx N := lt_of_lt_of_le (mul_pos hcx (Real.rpow_pos_of_pos (by linarith) _)) (hCx N hN)
    have h1 := hrel1 N hN
    rw [hz, mul_zero, mul_zero] at h1
    nlinarith [h0.2.2.1 N hN]
  have hch : OptScale A r qrel (dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g)) ∨
      ((dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g) = none) ∧
        ∀ N : ℝ, 1 ≤ N → qrel N ≤ 0) := by
    cases dx with
    | none => exact Or.inr ⟨rfl, fun N hN => hpart N hN ((hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN)⟩
    | some d =>
      left
      show Upper A r qrel (if ((g.add d).sub xe).le g = true then (g.add d).sub xe else g)
      split_ifs
      · exact upper_of_val_eq (upper_relative hg hdx hx ⟨h0.1, h0.2.1, h0.2.2.1⟩ K1 hrel1) (by simp)
      · exact upper_of_single hg K2 hrel2 h0.1
  generalize normGainUpdate op shift (p.bind (·.mu)) = m at hmu ⊢
  generalize dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g) = ch at hch
  rcases hch with hch | ⟨rfl, hle⟩
  · cases ch with
    | none =>
      have hz : ∀ N : ℝ, 1 ≤ N → qrel N = 0 := hch
      cases m with
      | none =>
        refine upperSum_nil fun N hN => ?_
        have := hid N hN; have := hz N hN; have := (hmu : ∀ N : ℝ, 1 ≤ N → qmu N = 0) N hN
        linarith
      | some m =>
        simp only [keep, List.filterMap_cons, id, List.filterMap_nil]
        refine upperSum_single (upper_of_single (hmu : Upper A r qmu m) 1 (fun N hN => ?_) h0.2.2.2)
        have := hid N hN; have := hz N hN
        linarith
    | some c =>
      have hc : Upper A r qrel c := hch
      cases m with
      | none =>
        simp only [keep, List.filterMap_cons, id, List.filterMap_nil]
        refine upperSum_single (upper_of_single hc 1 (fun N hN => ?_) h0.2.2.1)
        have := hid N hN; have := (hmu : ∀ N : ℝ, 1 ≤ N → qmu N = 0) N hN
        linarith
      | some m =>
        simp only [keep, List.filterMap_cons, id, List.filterMap_nil]
        have hm : Upper A r qmu m := hmu
        obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const hc
        obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const hm
        refine ⟨C1 + C2, fun N hN => ?_⟩
        have hN0 : 0 < N := by linarith
        have p1 := Real.rpow_nonneg hN0.le (2 * val A r c)
        have p2 := Real.rpow_nonneg hN0.le (2 * val A r m)
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        nlinarith [hid N hN, hC1 N hN, hC2 N hN]
  · cases m with
    | none =>
      refine upperSum_nil fun N hN => ?_
      have := hid N hN; have := hle N hN; have := (hmu : ∀ N : ℝ, 1 ≤ N → qmu N = 0) N hN
      linarith
    | some m =>
      simp only [keep, List.filterMap_cons, id, List.filterMap_nil]
      refine upperSum_single (upper_of_single (hmu : Upper A r qmu m) 1 (fun N hN => ?_) h0.2.2.2)
      have := hid N hN; have := hle N hN
      linarith

/-- Bounds each channel's change by the capped input change and the weighted gain step in the shared channel.
    Both changes and the input lower bound are hypotheses and can fail at init or in training.
    The shared-channel bound covers a gain-only change. -/
theorem deltaHyp_norm_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ} {xe g shift : Exp}
    {qg qmu : ℝ → ℝ} {qrel : Fin 4 → ℝ → ℝ}
    (hk : op.kind = "norm") (hfb : op.floorBound = false) (hzg : op.zeroGain = false)
    (hno : normOutput op p = pure g) (hshift : l2Shift op = pure shift) (hxe : ctx.exact = some xe)
    (hx : Lower A r q1.1 xe)
    (hg : Upper A r qg g) (hmu : OptScale A r qmu (normGainUpdate op shift (p.bind (·.mu))))
    (h0 : Nonneg qg ∧ Nonneg qmu ∧ ∀ c, Nonneg (qrel c) ∧ Nonneg (chq q1 c))
    (K1 K2 : ℝ) (hrel1 : ∀ c (N : ℝ), 1 ≤ N → qrel c N * q1.1 N ≤ K1 * (qg N * chq q1 c N))
    (hrel2 : ∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2 * qg N)
    (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ qrel c N + muQ qmu c N) :
    DeltaChannelsSound A r op p ctx (q1 :: rest) qz := by
  refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
  cases hvs with
  | @cons _ v1 _ vs' h1 _ =>
    simp only [List.map_cons] at h
    have hmu' : OptScale A r (muQ qmu c) (normGainUpdate op shift ((chParam p c).bind (·.mu))) := by
      rw [chParam_mu]
      by_cases hc : c = 0 <;> simpa [hc, normGainUpdate] using muQ_scale' hmu c
    exact delta_norm_gen_sound hr op hk hfb hzg (chParam p c) g shift
      (by rw [normOutput_chParam]; exact hno) hshift _ _ _ _
      { ctx with channel := chName c } xe hxe s ts s' h (chq qz c) (qrel c) (muQ qmu c) qg (chq q1 c) q1.1 hg
      (h1.ch c) hx hmu' ⟨h0.1, (h0.2.2 c).2, (h0.2.2 c).1, muQ_nonneg h0.2.1 c⟩ K1 K2 (hrel1 c) (hrel2 c) (hid c)

/-- **Channel soundness of a change node from its per-op delta theorems.** -/
theorem deltaHyp_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List ChangeQ}
    {qOut : ChangeQ} (hyp : DeltaHyp A r op p ctx qIn qOut) : DeltaChannelsSound A r op p ctx qIn qOut := by
  cases hyp with
  | linear hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq hn K hidS hidL hidP hidG hplain =>
    exact deltaHyp_linear_sound hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq hn K hidS hidL hidP hidG hplain
  | concat hk htot ns hns hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    have hvs' := hvs
    cases hvs with | @cons _ v1 _ vs' h1 _ =>
    simp only [List.map_cons] at h
    rw [delta_concat_run op hk _ htot] at h
    split at h
    swap
    · cases h
    have hparts := forall₂_zip_concat_ch c hvs' hns (fun q hq => hn q hq c)
    simp only [List.map_cons] at hparts
    exact concat_sound hr op _ _ htot s ts s' h _ _ hparts K (by simpa using hid c)
  | stream hk hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_stream_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hid c)
  | residual hk hn hf hd hsg hkk hD h0 K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    rw [chParam_none] at h
    exact delta_residual_sound op hk hn { ctx with channel := chName c } _ _ one hf hd _ (chHow_spec op ctx c) _
      (hsg c) _ _ _ _ _ _ s ts s' h _ _ _ _ _ (h1.ch c) (h2.ch c) hkk (hD c)
      ⟨(h0.2 c).2.1, (h0.2 c).2.2, h0.1, (h0.2 c).1⟩ K (hid c)
  | residualNormalized hk hn hf hd hsg hmu hkk hqa hD h0 K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 hvs =>
    cases hvs
    simp only [List.map_cons, List.map_nil] at h
    rw [chParam_some] at h
    obtain ⟨n1, n2, n3, n4, n5, n6⟩ := h0
    exact delta_residual_normalized_sound op hk hn { ctx with channel := chName c } _ _ _ hf hd _ (chHow_spec op ctx c) _
      (hsg c) _ _ _ _ _ _ _ s ts s' h _ _ _ _ _ (muQ _ c) _ _ _ (h1.ch c) (h2.ch c) h1.fwd h2.fwd
      (muQ_scale' hmu c) hkk hqa (hD c)
      ⟨(n6 c).2.1, (n6 c).2.2, n4, n5, muQ_nonneg n3 c, n1, n2, (n6 c).1⟩ K (hid c)
  | normRms hk hfb hzg hl hxe hx hg hmu h0 K1 K2 hrel1 hrel2 hid =>
    exact deltaHyp_normRms_sound hr hk hfb hzg hl hxe hx hg hmu h0 K1 K2 hrel1 hrel2 hid
  | norm hk hfb hzg hno hshift hxe hx hg hmu h0 K1 K2 hrel1 hrel2 hid =>
    exact deltaHyp_norm_sound hr hk hfb hzg hno hshift hxe hx hg hmu h0 K1 K2 hrel1 hrel2 hid
  | add hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_add_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) (h2.ch c) (hn c) K (hid c)
  | act hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_act_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
  | passthrough hk hn K hid =>
    refine deltaChannelsSound_of_channels
      (by rcases hk with hk | hk | hk | hk <;> rw [hk] <;> decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    rcases hk with hk | hk | hk | hk
    · exact delta_reshape_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_expand_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_rope_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_offset_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
  | bias hk hmu hn nmu K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    rw [chParam_some] at h
    exact delta_bias_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ (muQ _ c) (h1.ch c) (muQ_scale' hmu c)
      ⟨hn c, muQ_nonneg nmu c⟩ K (hid c)
  | mul hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_mul_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c)
      ⟨hn.1, hn.2.1, (hn.2.2 c).1, (hn.2.2 c).2⟩ K (hid c)
  | scale hk hf hkk hn hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_scale_sound op hk _ { ctx with channel := chName c } hf _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) hkk ⟨hn.2 c, hn.1⟩ (hid c)
  | gain hk hw hmu hG hn K hid => exact deltaHyp_gain_sound hk hw hmu hG hn K hid
  | lerp hk hw hmu hG hn K hid => exact deltaHyp_lerp_sound hk hw hmu hG hn K hid
  | contract hk ho hf hag hG hkk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_contract_sound op hk _ _ _ ho { ctx with channel := chName c } hf hag _ _ _ _ _ _ _ s ts s' h
      _ _ _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c) hG hkk
      ⟨hn.2.2.1, hn.2.2.2.1, (hn.2.2.2.2 c).1, (hn.2.2.2.2 c).2, hn.1, hn.2.1⟩ K (hid c)
  | attend hk hkeys hag hvg hu hG hG' hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_attend_sound hr op hk _ _ _ _ hkeys { ctx with channel := chName c } hag hvg hu _ _ _ _ _ _ _ s ts
      s' h _ _ _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c) hG hG'
      ⟨hn.2.2.1, hn.2.2.2.1, (hn.2.2.2.2 c).1, (hn.2.2.2.2 c).2, hn.1, hn.2.1⟩ K (hid c)
  | softmax hk hkeys hnk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_softmax_sound op hk _ hkeys _ _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) hnk (hn c) K (hid c)

/-- **The change graph from the claims**: every op has its forward per-op hypotheses (`FwdHyp`) and its per-channel
    delta hypotheses (`DeltaHyp`), change quantities are nonnegative; then the forward scales and the four channels'
    changes the model propagates bound the real quantities. -/
theorem change_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List FOp)
    (env final : List ChangeVal)
    (h : propagateV env (ops.map fun o => changeNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), ChangeR A r (q i) env[i])
    (hfwd : ∀ k (hk : k < ops.length), FwdHyp A r ops[k].op ops[k].p ops[k].ctx
      ((ops[k].inputs.map q).map (·.1)) (q (env.length + k)).1)
    (hdel : ∀ k (hk : k < ops.length), DeltaHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
      (q (env.length + k)))
    (hnn : ∀ i, Nonneg (q i).2.1 ∧ Nonneg (q i).2.2.1 ∧ Nonneg (q i).2.2.2.1 ∧ Nonneg (q i).2.2.2.2) :
    ∀ i (hi : i < final.length), ChangeR A r (q i) final[i] :=
  change_graph_sound q ops env final h henv fun k hk =>
    changeNode_localSound hr (hfwd k hk) (deltaHyp_sound hr (hdel k hk)) (hnn _) _

end TensorEngine.Rules
