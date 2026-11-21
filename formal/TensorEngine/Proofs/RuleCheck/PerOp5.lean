/- Soundness of the linear map's delta in every channel and for every update structure. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRulesDelta
import TensorEngine.Proofs.RuleCheck.Present

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem keep_append (a b : List (Option Exp)) : keep (a ++ b) = keep a ++ keep b := List.filterMap_append

theorem keep_cons_none (l : List (Option Exp)) : keep (none :: l) = keep l := rfl

theorem sumOpt_some4 (a b c d : Exp) : sumOpt [some a, some b, some c, some d] = some (((a.add b).add c).add d) :=
  rfl

theorem sumOpt_none3 (a b d : Exp) : sumOpt [some a, some b, none, some d] = none := rfl

theorem keep_map_some3 (μ x k : Exp) (gs : List Exp) :
    keep (gs.map ((fun u => sumOpt [some μ, some u, some x]) ∘ fun x => x.add k))
      = gs.map fun g => (μ.add (g.add k)).add x := by
  induction gs with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons] at ih ⊢; rw [← ih]; rfl

/-- The terms o + gain + factor + y over the gains (absent o or y: no term), and their quantity Gq · kk · qo · qy. -/
theorem upperSum_keep_map (gs : List Exp) (k : Exp) (o y : Option Exp) (Gq kk qo qy : ℝ → ℝ)
    (hG : UpperSum A r Gq gs) (hk : Upper A r kk k) (ho : OptScale A r qo o) (hy : OptScale A r qy y)
    (nG : Nonneg Gq) (nk : Nonneg kk) (no : Nonneg qo) (ny : Nonneg qy) :
    UpperSum A r (fun N => Gq N * (kk N * qo N * qy N))
      (keep (gs.map ((fun u => sumOpt [o, some u, y]) ∘ fun x => x.add k))) := by
  cases o with
  | none =>
    have : keep (gs.map ((fun u => sumOpt [none, some u, y]) ∘ fun x => x.add k)) = [] := by
      simp [keep, List.filterMap_map, sumOpt]
    rw [this]
    exact upperSum_nil fun N hN => by simp [(ho : ∀ N : ℝ, 1 ≤ N → qo N = 0) N hN]
  | some μ =>
    cases y with
    | none =>
      have : keep (gs.map ((fun u => sumOpt [some μ, some u, none]) ∘ fun x => x.add k)) = [] := by
        simp [keep, List.filterMap_map, sumOpt]
      rw [this]
      exact upperSum_nil fun N hN => by simp [(hy : ∀ N : ℝ, 1 ≤ N → qy N = 0) N hN]
    | some x =>
      rw [keep_map_some3]
      have h2 : Upper A r (fun N => kk N * qo N * qy N) ((k.add μ).add x) :=
        upper_mul (upper_mul hk (ho : Upper A r qo μ) nk no) (hy : Upper A r qy x) (nonneg_mul nk no) ny
      have u := upperSum_map_add hG h2 nG (nonneg_mul (nonneg_mul nk no) ny) 1 (q := fun N =>
        Gq N * (kk N * qo N * qy N)) (fun N _ => le_of_eq (by ring))
      exact upperSum_congr u (by simp [List.map_map, Function.comp_def]; intros; ring)

/-- `delta` of a linear op in any channel and for any update structure (the gains `gs` of `linearUpdateGains`, with
    `hGq`: their squared quantity Gq has their scale, e.g. from `updateGains_*_sound`). The change of
    y = k (W0 + G) x: the step's action k dW x (scale mu + gain + factor + x), the grown part's k G dx
    (grown + gain + factor + dx), and the init part's k W0 dx (sigma + propagation gain + dx + factor), which the
    shared channel emits to the local one (`hloc`); prop_grown routes the init part to prop and prop the grown part
    to prop_grown (`actingRoutes`); the terms the channel keeps are bounded by `hid`. A use not under a route, or any
    valid routed use in prop or prop_grown (`Unsplit`), with the dense init action. -/
theorem delta_linear_sound (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : linearUpdateGains op st rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (x σ : Exp) (mu gr dx : Option Exp)
    (hpg : ∀ d ∈ dx, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hrows : dx = none ∨ st ≠ "flat" ∨ op.routedOutputSize = none)
    (xr : List Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (delta op (x :: xr) (dx :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (q qloc qx qdx qmu qG s2 kk Gq P : ℝ → ℝ) (hx : Upper A r qx x) (hdx : OptScale A r qdx dx)
    (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hP : Upper A r P pg) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qx ∧ Nonneg qdx ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧ Nonneg Gq ∧ Nonneg P) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (Gq N * (kk N * qmu N * qx N)
      + (if ctx.channel = "shared" ∨ ctx.channel = "prop_grown" then 0 else kk N * s2 N * P N * qdx N)
      + (if ctx.channel = "prop" then 0 else Gq N * (kk N * qG N * qdx N))))
    (hloc : ∀ N : ℝ, 1 ≤ N → qloc N ≤ K * (kk N * s2 N * P N * qdx N))
    (hun : Unsplit op ctx) :
    UpperSum A r q ts ∧
      (ctx.channel = "shared" → ∀ d, dx = some d → ∃ e, s'.emits = s.emits ++ [("local", e)] ∧ Upper A r qloc e) := by
  obtain ⟨nx, ndx, nmu, nG, ns2, nkk, nGq, nP⟩ := h0
  have uA : UpperSum A r (fun N => Gq N * (kk N * qmu N * qx N)) (keep (linearUpdates gs k x mu)) := by
    simpa [linearUpdates, List.map_map] using upperSum_keep_map gs k mu (some x) Gq kk qmu qx hGq hkk hmu hx nGq nkk
      nmu nx
  have uC : UpperSum A r (fun N => Gq N * (kk N * qG N * qdx N)) (keep (linearGrown gs k gr dx)) := by
    simpa [linearGrown, List.map_map] using upperSum_keep_map gs k gr dx Gq kk qG qdx hGq hkk hG hdx nGq nkk nG ndx
  have nL : Nonneg (fun N => kk N * s2 N * P N * qdx N) := fun N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (nP N hN)) (ndx N hN)
  -- the init part's term k W0 dx
  have hR : ∀ d, dx = some d →
      Upper A r (fun N => max K 0 * (kk N * s2 N * P N * qdx N)) (((σ.add pg).add d).add k) :=
    fun d hd => upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_mul hkk hs2 nkk ns2) hP
      (nonneg_mul nkk ns2) nP) (hdx.upper hd) (nonneg_mul (nonneg_mul nkk ns2) nP) ndx) K nL) (by simp; ring)
  have nA : Nonneg (fun N => Gq N * (kk N * qmu N * qx N)) := fun N hN =>
    mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (nx N hN))
  have nC : Nonneg (fun N => Gq N * (kk N * qG N * qdx N)) := fun N hN =>
    mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (nG N hN)) (ndx N hN))
  have uAC := upperSum_append uA uC (q := fun N => Gq N * (kk N * qmu N * qx N) +
    Gq N * (kk N * qG N * qdx N)) (fun N _ => le_refl _)
  rw [delta_linear_run op hk ctx st hst rk hrank gs hug pg k hf x σ mu gr dx hpg hrows xr dr s hun] at h
  by_cases hsh : ctx.channel = "shared"
  · cases dx with
    | none =>
      simp [hsh, sumOpt_none3] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨?_, fun _ d hd => absurd hd (by simp)⟩
      rw [keep_append, keep_cons_none]
      refine upperSum_of_le uAC K (fun N hN => ?_) (fun N hN => add_nonneg (nA N hN) (nC N hN))
      simpa [hsh] using hid N hN
    | some d =>
      simp [hsh, sumOpt_some4] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨?_, fun _ d2 hd2 => ?_⟩
      · rw [keep_append, keep_cons_none]
        refine upperSum_of_le uAC K (fun N hN => ?_) (fun N hN => add_nonneg (nA N hN) (nC N hN))
        simpa [hsh] using hid N hN
      · simp at hd2
        subst hd2
        refine ⟨_, rfl, ?_⟩
        obtain ⟨C, hC⟩ := hR d rfl
        exact ⟨C, fun N hN => le_trans (by
          have := hloc N hN; have := nL N hN; nlinarith [le_max_left K 0, le_max_right K 0]) (hC N hN)⟩
  · refine ⟨?_, fun hc => absurd hc hsh⟩
    have uR : UpperSum A r (fun N => max K 0 * (kk N * s2 N * P N * qdx N)) (keep [linearInit σ pg k dx]) := by
      cases dx with
      | none => exact upperSum_nil fun N hN => by simp [(hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN]
      | some d => exact upperSum_single (hR d rfl)
    by_cases hpg : ctx.channel = "prop_grown"
    · -- the init part is routed to prop: the step's and the grown part's terms
      have hp : ctx.channel ≠ "prop" := by rw [hpg]; decide
      simp [hsh, hpg] at h
      obtain ⟨rfl, -⟩ := h
      rw [keep_append]
      refine upperSum_of_le uAC K (fun N hN => ?_) (fun N hN => add_nonneg (nA N hN) (nC N hN))
      simpa [hsh, hpg, hp] using hid N hN
    by_cases hp : ctx.channel = "prop"
    · -- the grown part is routed to prop_grown: the step's and the init part's terms
      simp [hsh, hp] at h
      obtain ⟨rfl, -⟩ := h
      rw [keep_append]
      refine upperSum_of_le (upperSum_append uA uR (fun N _ => le_refl _)) (max K 0 + 1) (fun N hN => ?_)
        (fun N hN => add_nonneg (nA N hN) (mul_nonneg (le_max_right K 0) (nL N hN)))
      have e := hid N hN
      simp [hp] at e
      have a1 : 0 ≤ Gq N * (kk N * qmu N * qx N) := nA N hN
      have a3 : 0 ≤ kk N * s2 N * P N * qdx N := nL N hN
      nlinarith [le_max_left K 0, le_max_right K 0, mul_nonneg (le_max_right K 0) a3]
    simp [hsh, hp, hpg] at h
    obtain ⟨rfl, -⟩ := h
    have u := upperSum_append uA (upperSum_append uR uC (q := fun N => max K 0 * (kk N * s2 N * P N * qdx N)
      + Gq N * (kk N * qG N * qdx N)) (fun N _ => le_refl _)) (q := fun N => Gq N * (kk N * qmu N * qx N) +
      (max K 0 * (kk N * s2 N * P N * qdx N) + Gq N * (kk N * qG N * qdx N))) (fun N _ => le_refl _)
    rw [keep_append, show (linearInit σ pg k dx :: linearGrown gs k gr dx)
      = [linearInit σ pg k dx] ++ linearGrown gs k gr dx from rfl, keep_append]
    refine upperSum_of_le u (max K 0 + 1) (fun N hN => ?_) (fun N hN => add_nonneg (nA N hN) (add_nonneg
      (mul_nonneg (le_max_right K 0) (nL N hN)) (nC N hN)))
    have e := hid N hN
    simp only [hsh, hpg, hp, or_self, if_false] at e
    have a1 := nA N hN; have a2 := nC N hN; have a3 := nL N hN
    nlinarith [le_max_left K 0, le_max_right K 0, mul_nonneg (le_max_right K 0) a3]

end TensorEngine.Rules
